"""A11-08: nền VTK C++ (runtime Slicer) cho bước khoảng cách / dấu của SDF lưới (``mesh_offset``).

Không import ``vtk`` ở mức module: mọi hàm ``vtk_*`` chỉ chạy khi :func:`available` (nếu không -> ``SdfBackendError``).
Quy ước giống ``mesh_offset``: khoảng cách KHÔNG dấu chính xác tới tam giác (nút xa hơn ``w`` giữ ``w``), x nhanh nhất
trong thứ tự VTK (``order="F"``), mảng trả về (nx, ny, nz).

Các khối xây dựng (xem docs/research/A11-08_sdf_backends.md):
* :func:`refine_long_triangles` - chia đôi cạnh dài (giữ NGUYÊN tập điểm của mặt) để locator VTK không bị tam giác khổng lồ
  (mảnh vá đóng lỗ IOS, bán kính tới 26 mm) làm chậm mọi truy vấn gần đó (đo: 47 us/nút so với 16 us/nút).
* :func:`near_mask` - mặt nạ nút CÓ THỂ nằm trong dải ``w`` (siêu tập an toàn): lấy mẫu đỉnh + trọng tâm tam giác, đánh dấu nút
  lưới gần nhất, rồi EDT (``scipy.ndimage``) với biên dung sai chứng minh được; nút ngoài mặt nạ chắc chắn xa hơn ``w``.
* :func:`ipd_block_distance` - |d| chính xác bằng ``vtkImplicitPolyDataDistance`` + ``vtkSampleFunction`` (đa luồng vtkSMPTools)
  chỉ trên các KHỐI nút giao mặt nạ.
* :func:`ipd_full_distance` - như trên nhưng cả lưới trong MỘT lần ``vtkSampleFunction`` (đường 89 s của A11-05).
* :func:`stencil_inside` - dấu bằng ``vtkPolyDataToImageStencil`` (quét scanline C++).
* :func:`modeller_distance` - ``vtkImplicitModeller`` (lớp BSR kế thừa, K17 §2).
"""
from __future__ import annotations

import math
from typing import Any, Optional, Tuple

import numpy as np


class SdfBackendError(RuntimeError):
    """Backend SDF không dùng được (thiếu VTK / tham số sai). Người gọi (mesh_offset) đổi thành MeshOffsetError."""


def _mods():
    try:
        from vtkmodules.util import numpy_support as ns
        from vtkmodules.vtkCommonCore import vtkPoints
        from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
        from vtkmodules.vtkFiltersCore import vtkImplicitPolyDataDistance
        from vtkmodules.vtkImagingHybrid import vtkSampleFunction
    except Exception:  # noqa: BLE001 - thiếu gói / thư viện native = không có VTK
        return None
    return ns, vtkPoints, vtkCellArray, vtkPolyData, vtkImplicitPolyDataDistance, vtkSampleFunction


def available() -> bool:
    return _mods() is not None


def _need():
    m = _mods()
    if m is None:
        raise SdfBackendError("vtk không import được (chỉ có trong runtime Slicer)")
    return m


def build_polydata(V: np.ndarray, F: np.ndarray):
    ns, vtkPoints, vtkCellArray, vtkPolyData = _need()[:4]
    poly = vtkPolyData()
    pts = vtkPoints()
    pts.SetData(ns.numpy_to_vtk(np.ascontiguousarray(V, dtype=np.float64), deep=True))
    poly.SetPoints(pts)
    cells = np.hstack([np.full((F.shape[0], 1), 3, dtype=np.int64), np.asarray(F, dtype=np.int64)]).ravel()
    ca = vtkCellArray()
    ca.SetCells(int(F.shape[0]), ns.numpy_to_vtkIdTypeArray(cells, deep=True))
    poly.SetPolys(ca)
    return poly


def refine_long_triangles(V: np.ndarray, F: np.ndarray, max_edge: float, *, max_faces: int = 20_000_000) -> Tuple[np.ndarray, np.ndarray]:
    """Chia đôi cạnh dài nhất của mọi tam giác có cạnh > ``max_edge`` cho tới khi hết. Tập điểm của mặt KHÔNG đổi
    (khoảng cách tới mặt không đổi); chỉ làm các mảnh nhỏ hơn cho locator."""
    V = np.asarray(V, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64)
    for _ in range(64):
        a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
        e = np.stack([np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1), np.linalg.norm(a - c, axis=1)], axis=1)
        big = e.max(axis=1) > max_edge
        if not np.any(big):
            return V, F
        k = e[big].argmax(axis=1)
        Fb = F[big]
        r = np.arange(Fb.shape[0])
        i0, i1, i2 = Fb[r, k], Fb[r, (k + 1) % 3], Fb[r, (k + 2) % 3]
        mid = 0.5 * (V[i0] + V[i1])
        mi = np.arange(mid.shape[0], dtype=np.int64) + V.shape[0]
        V = np.vstack([V, mid])
        F = np.vstack([F[~big], np.stack([i0, mi, i2], axis=1), np.stack([mi, i1, i2], axis=1)])
        if F.shape[0] > max_faces:
            raise SdfBackendError(f"chia nhỏ tam giác vượt {max_faces} mặt")
    raise SdfBackendError("chia nhỏ tam giác không hội tụ")


def near_mask(V: np.ndarray, F: np.ndarray, origin: np.ndarray, s: float, shape, w: float) -> np.ndarray:
    """Mặt nạ bool (nx,ny,nz): True nếu nút CÓ THỂ cách mặt <= w (siêu tập; False => chắc chắn > w).

    Mẫu = đỉnh + trọng tâm mỗi tam giác. Mọi điểm q của mặt cách mẫu gần nhất <= h (h = cạnh dài nhất, an toàn). Mỗi mẫu gắn vào nút
    gần nhất (lệch <= s*sqrt(3)/2). Do đó d(p, mặt) >= EDT(p) * s - s*sqrt(3)/2 - h; nút có EDT*s > w + s*sqrt(3)/2 + h là xa."""
    from scipy import ndimage  # scipy luôn có (cKDTree đã dùng ở mesh_offset)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    h = float(max(np.linalg.norm(b - a, axis=1).max(), np.linalg.norm(c - b, axis=1).max(), np.linalg.norm(a - c, axis=1).max()))
    samples = np.vstack([V[np.unique(F)], (a + b + c) / 3.0])
    idx = np.rint((samples - origin) / s).astype(np.int64)
    sh = np.asarray(shape, dtype=np.int64)
    ok = np.all((idx >= 0) & (idx < sh), axis=1)
    occ = np.zeros(tuple(int(x) for x in shape), dtype=bool)
    occ[idx[ok, 0], idx[ok, 1], idx[ok, 2]] = True
    if not np.all(ok):
        # mẫu ngoài lưới: kẹp vào biên (siêu tập vẫn đúng vì khoảng cách tới biên <= khoảng cách tới mẫu ngoài)
        ic = np.clip(idx[~ok], 0, sh - 1)
        occ[ic[:, 0], ic[:, 1], ic[:, 2]] = True
    edt = ndimage.distance_transform_edt(~occ)
    thr = (w + 0.5 * s * math.sqrt(3.0) + h + 1e-9) / s
    return edt <= thr


def _sample_block(imp, lo_xyz: np.ndarray, n: Tuple[int, int, int], s: float, sf_cls, ns):
    sf = sf_cls()
    sf.SetImplicitFunction(imp)
    hi = lo_xyz + s * (np.asarray(n) - 1)
    sf.SetModelBounds(float(lo_xyz[0]), float(hi[0]), float(lo_xyz[1]), float(hi[1]), float(lo_xyz[2]), float(hi[2]))
    sf.SetSampleDimensions(int(n[0]), int(n[1]), int(n[2]))
    sf.ComputeNormalsOff()
    sf.CappingOff()
    sf.SetOutputScalarTypeToFloat()
    sf.Update()
    return ns.vtk_to_numpy(sf.GetOutput().GetPointData().GetScalars()).reshape((int(n[0]), int(n[1]), int(n[2])), order="F")


def _ipd(poly):
    _, _, _, _, ipd_cls, _ = _need()
    f = ipd_cls()
    f.SetInput(poly)
    f.SetTolerance(1e-12)
    return f


def ipd_full_distance(V: np.ndarray, F: np.ndarray, origin: np.ndarray, s: float, shape, w: float) -> np.ndarray:
    """|d| (float32, chặn ở w) trên TOÀN lưới bằng một ``vtkSampleFunction`` + ``vtkImplicitPolyDataDistance``."""
    m = _need()
    ns, sf_cls = m[0], m[5]
    d = _sample_block(_ipd(build_polydata(V, F)), np.asarray(origin, dtype=np.float64), tuple(int(x) for x in shape), s, sf_cls, ns)
    return np.minimum(np.abs(d), np.float32(w)).astype(np.float32)


def ipd_block_distance(V: np.ndarray, F: np.ndarray, origin: np.ndarray, s: float, shape, w: float, mask: np.ndarray,
                       *, block: int = 8) -> Tuple[np.ndarray, int]:
    """|d| (float32, chặn ở w) chỉ trên các khối ``block``^3 nút có nút nằm trong ``mask``; nút còn lại = w.
    Trả ``(d, số_nút_đã_đánh_giá)``."""
    m = _need()
    ns, sf_cls = m[0], m[5]
    imp = _ipd(build_polydata(V, F))
    sh = tuple(int(x) for x in shape)
    d = np.full(sh, np.float32(w), dtype=np.float32)
    nb = tuple((n + block - 1) // block for n in sh)
    pad = np.zeros(tuple(b * block for b in nb), dtype=bool)
    pad[: sh[0], : sh[1], : sh[2]] = mask
    blk = pad.reshape(nb[0], block, nb[1], block, nb[2], block).any(axis=(1, 3, 5))
    org = np.asarray(origin, dtype=np.float64)
    evaluated = 0
    for bi, bj, bk in np.argwhere(blk):
        i0, j0, k0 = bi * block, bj * block, bk * block
        i1, j1, k1 = min(i0 + block, sh[0]), min(j0 + block, sh[1]), min(k0 + block, sh[2])
        n = (i1 - i0, j1 - j0, k1 - k0)
        if min(n) < 2:  # vtkSampleFunction cần >= 2 mẫu/trục: lùi gốc khối để đủ mẫu
            i0, j0, k0 = min(i0, sh[0] - 2), min(j0, sh[1] - 2), min(k0, sh[2] - 2)
            n = (i1 - i0, j1 - j0, k1 - k0)
        lo = org + s * np.array([i0, j0, k0], dtype=np.float64)
        blkd = _sample_block(imp, lo, n, s, sf_cls, ns)
        d[i0:i1, j0:j1, k0:k1] = np.minimum(np.abs(blkd), np.float32(w))
        evaluated += int(np.prod(n))
    return d, evaluated


def stencil_inside(V: np.ndarray, F: np.ndarray, origin: np.ndarray, s: float, shape) -> np.ndarray:
    """Mặt nạ "trong" (bool) bằng ``vtkPolyDataToImageStencil`` (cần mesh kín, pháp tuyến hướng ra)."""
    from vtkmodules.vtkCommonDataModel import vtkImageData
    from vtkmodules.vtkImagingStencil import vtkImageStencilToImage, vtkPolyDataToImageStencil
    ns = _need()[0]
    poly = build_polydata(V, F)
    sh = tuple(int(x) for x in shape)
    st = vtkPolyDataToImageStencil()
    st.SetInputData(poly)
    st.SetOutputOrigin(float(origin[0]), float(origin[1]), float(origin[2]))
    st.SetOutputSpacing(float(s), float(s), float(s))
    st.SetOutputWholeExtent(0, sh[0] - 1, 0, sh[1] - 1, 0, sh[2] - 1)
    st.SetTolerance(1e-6)
    cv = vtkImageStencilToImage()
    cv.SetInputConnection(st.GetOutputPort())
    cv.SetInsideValue(1)
    cv.SetOutsideValue(0)
    cv.SetOutputScalarTypeToUnsignedChar()
    cv.Update()
    out = cv.GetOutput()
    arr = ns.vtk_to_numpy(out.GetPointData().GetScalars()).reshape(sh, order="F")
    return arr.astype(bool)


def modeller_distance(V: np.ndarray, F: np.ndarray, origin: np.ndarray, s: float, shape, w: float,
                      *, per_voxel: bool = False) -> np.ndarray:
    """|d| (float32, chặn ở w) bằng ``vtkImplicitModeller`` (lớp mà BSR kế thừa)."""
    import vtkmodules.all as vtk  # noqa: PLC0415 - hiếm dùng, chỉ để benchmark
    ns = _need()[0]
    sh = tuple(int(x) for x in shape)
    hi = np.asarray(origin) + s * (np.asarray(sh) - 1)
    mdl = vtk.vtkImplicitModeller()
    mdl.SetInputData(build_polydata(V, F))
    mdl.SetSampleDimensions(*sh)
    mdl.SetModelBounds(float(origin[0]), float(hi[0]), float(origin[1]), float(hi[1]), float(origin[2]), float(hi[2]))
    mdl.SetAdjustBounds(0)
    mdl.CappingOff()
    mdl.SetMaximumDistance(float(w) / float((hi - np.asarray(origin)).max()))
    mdl.SetOutputScalarTypeToFloat()
    if per_voxel:
        mdl.SetProcessModeToPerVoxel()
    else:
        mdl.SetProcessModeToPerCell()
    mdl.Update()
    d = ns.vtk_to_numpy(mdl.GetOutput().GetPointData().GetScalars()).reshape(sh, order="F")
    return np.minimum(d, np.float32(w)).astype(np.float32)
