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

from collections.abc import Iterable as _Iterable, Mapping as _Mapping
import math
from typing import Any, Optional, Tuple

import numpy as np

_SDF_FLOAT32_MAX: float = float(np.finfo(np.float32).max)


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


def _sdf_pos_float(
    val: Any,
    name: str,
    *,
    allow_zero: bool = False,
    require_float32: bool = False,
) -> float:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise SdfBackendError(f"{name}: cần số thực hữu hạn (không nhận bool)")
    try:
        out = float(val)
    except (TypeError, ValueError, OverflowError):
        raise SdfBackendError(f"{name}: vượt phạm vi float64") from None
    if not math.isfinite(out) or out < 0.0 or (out == 0.0 and not allow_zero):
        op = ">= 0" if allow_zero else "> 0"
        raise SdfBackendError(f"{name}: phải hữu hạn và {op}")
    if require_float32:
        with np.errstate(over="ignore"):
            f32 = np.float32(out)
        if out > _SDF_FLOAT32_MAX or not bool(np.isfinite(f32)):
            raise SdfBackendError(f"{name}: vượt phạm vi float32 hữu hạn")
    return out


def _sdf_pos_int(val: Any, name: str) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise SdfBackendError(f"{name}: cần số nguyên dương (không nhận bool)")
    iv = int(val)
    if iv < 1:
        raise SdfBackendError(f"{name}: cần số nguyên >= 1")
    return iv


def _sdf_seq_has_bool_or_bad(obj: Any, *, _depth: int = 0) -> bool:
    if _depth > 8:
        raise SdfBackendError("dữ liệu đầu vào SDF lồng quá sâu")
    if isinstance(obj, (bool, np.bool_)):
        return True
    if isinstance(obj, np.ndarray):
        if obj.dtype == bool or obj.dtype.kind == "b":
            return True
        if obj.dtype == object:
            return any(_sdf_seq_has_bool_or_bad(x, _depth=_depth + 1) for x in obj.flat)
        return False
    if isinstance(obj, (str, bytes, bytearray, memoryview, _Mapping, set, frozenset)):
        raise SdfBackendError("dữ liệu SDF không nhận chuỗi, dict hoặc tập hợp")
    if isinstance(obj, _Iterable):
        return any(_sdf_seq_has_bool_or_bad(x, _depth=_depth + 1) for x in obj)
    return False


def _sdf_materialize_non_array(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj
    if isinstance(obj, (bool, np.bool_, str, bytes, bytearray, memoryview, _Mapping, set, frozenset)):
        raise SdfBackendError("dữ liệu đầu vào SDF không hợp lệ")
    if isinstance(obj, (list, tuple)):
        return obj
    if isinstance(obj, _Iterable):
        return [
            list(r) if (isinstance(r, _Iterable) and not isinstance(r, (str, bytes, bytearray, np.ndarray, _Mapping, set, frozenset))) else r
            for r in obj
        ]
    raise SdfBackendError("dữ liệu đầu vào SDF không hợp lệ")


def _sdf_validate_origin(origin: Any) -> np.ndarray:
    mat = _sdf_materialize_non_array(origin)
    if _sdf_seq_has_bool_or_bad(mat):
        raise SdfBackendError("origin không được chứa bool")
    try:
        org_raw = np.asarray(mat)
        if org_raw.dtype == bool or org_raw.dtype.kind == "b":
            raise SdfBackendError("origin không nhận bool")
        org = np.asarray(org_raw, dtype=np.float64)
    except SdfBackendError:
        raise
    except (TypeError, ValueError, OverflowError):
        raise SdfBackendError("origin phải gồm 3 số thực hữu hạn") from None
    if org.shape != (3,) or not bool(np.all(np.isfinite(org))):
        raise SdfBackendError("origin phải gồm 3 số thực hữu hạn")
    return org


def _sdf_validate_mesh(V: Any, F: Any) -> Tuple[np.ndarray, np.ndarray]:
    v_mat = _sdf_materialize_non_array(V)
    f_mat = _sdf_materialize_non_array(F)
    if _sdf_seq_has_bool_or_bad(v_mat) or _sdf_seq_has_bool_or_bad(f_mat):
        raise SdfBackendError("V/F không được chứa giá trị bool")
    try:
        v_raw = np.asarray(v_mat)
        f_raw = np.asarray(f_mat)
    except (TypeError, ValueError, OverflowError):
        raise SdfBackendError("V/F không hợp lệ hoặc tràn số học") from None
    if v_raw.dtype == bool or v_raw.dtype.kind == "b" or f_raw.dtype == bool or f_raw.dtype.kind == "b":
        raise SdfBackendError("V/F không được có kiểu bool")
    if v_raw.dtype == object:
        for elem in v_raw.flat:
            if isinstance(elem, (bool, np.bool_)):
                raise SdfBackendError("V không được chứa bool")
    if f_raw.dtype == object:
        for elem in f_raw.flat:
            if isinstance(elem, (bool, np.bool_)) or not isinstance(elem, (int, np.integer)):
                raise SdfBackendError("F phải gồm các chỉ số nguyên (không nhận bool)")
    elif f_raw.dtype.kind not in "iu":
        raise SdfBackendError("F phải có kiểu số nguyên")
    try:
        v_arr = np.asarray(v_raw, dtype=np.float64)
        f_arr = np.asarray(f_raw, dtype=np.int64)
    except (TypeError, ValueError, OverflowError):
        raise SdfBackendError("V/F không chuyển được sang float64/int64") from None
    if v_arr.ndim != 2 or v_arr.shape[1] != 3 or not bool(np.all(np.isfinite(v_arr))):
        raise SdfBackendError("V phải có shape (N, 3) hữu hạn")
    if f_arr.ndim != 2 or f_arr.shape[1] != 3:
        raise SdfBackendError("F phải có shape (M, 3)")
    if f_arr.shape[0] > 0:
        if v_arr.shape[0] < 1 or int(f_arr.min()) < 0 or int(f_arr.max()) >= v_arr.shape[0]:
            raise SdfBackendError("Chỉ số đỉnh trong F nằm ngoài phạm vi V")
    return v_arr, f_arr


def _sdf_validate_shape(shape: Any) -> Tuple[int, int, int]:
    if isinstance(shape, (bool, np.bool_, str, bytes)):
        raise SdfBackendError("shape phải là bộ 3 số nguyên dương")
    try:
        items = list(shape)
    except TypeError:
        raise SdfBackendError("shape phải là bộ 3 số nguyên dương") from None
    if len(items) != 3:
        raise SdfBackendError("shape phải gồm đúng 3 chiều")
    return (
        _sdf_pos_int(items[0], "shape[0]"),
        _sdf_pos_int(items[1], "shape[1]"),
        _sdf_pos_int(items[2], "shape[2]"),
    )


def refine_long_triangles(V: np.ndarray, F: np.ndarray, max_edge: float, *, max_faces: int = 20_000_000) -> Tuple[np.ndarray, np.ndarray]:
    """Chia đôi cạnh dài nhất của mọi tam giác có cạnh > ``max_edge`` cho tới khi hết. Tập điểm của mặt KHÔNG đổi
    (khoảng cách tới mặt không đổi); chỉ làm các mảnh nhỏ hơn cho locator."""
    max_edge_f = _sdf_pos_float(max_edge, "max_edge", allow_zero=False)
    max_faces_i = _sdf_pos_int(max_faces, "max_faces")
    V, F = _sdf_validate_mesh(V, F)
    if F.shape[0] > max_faces_i:
        raise SdfBackendError(f"chia nhỏ tam giác vượt {max_faces_i} mặt")
    if F.shape[0] == 0:
        return V, F
    for _ in range(64):
        a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
        e = np.stack([np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1), np.linalg.norm(a - c, axis=1)], axis=1)
        if not bool(np.all(np.isfinite(e))):
            raise SdfBackendError("độ dài cạnh tam giác không hữu hạn")
        big = e.max(axis=1) > max_edge_f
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
        if F.shape[0] > max_faces_i:
            raise SdfBackendError(f"chia nhỏ tam giác vượt {max_faces_i} mặt")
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
    n0, n1, n2 = int(n[0]), int(n[1]), int(n[2])
    if min(n0, n1, n2) < 1:
        raise SdfBackendError("số mẫu trên mỗi trục phải >= 1")
    # vtkSampleFunction requires >= 2 samples per axis so sample spacing equals (hi - lo)/(n - 1) == s.
    # For 1-voxel axes (n_a == 1), sample 2 points [lo_a, lo_a + s] and slice index [:1].
    n_vtk = (max(n0, 2), max(n1, 2), max(n2, 2))
    sf = sf_cls()
    sf.SetImplicitFunction(imp)
    hi = lo_xyz + s * (np.asarray(n_vtk, dtype=np.float64) - 1.0)
    sf.SetModelBounds(float(lo_xyz[0]), float(hi[0]), float(lo_xyz[1]), float(hi[1]), float(lo_xyz[2]), float(hi[2]))
    sf.SetSampleDimensions(n_vtk[0], n_vtk[1], n_vtk[2])
    sf.ComputeNormalsOff()
    sf.CappingOff()
    sf.SetOutputScalarTypeToFloat()
    sf.Update()
    sampled = ns.vtk_to_numpy(sf.GetOutput().GetPointData().GetScalars()).reshape(n_vtk, order="F")
    return sampled[:n0, :n1, :n2]


def _ipd(poly):
    _, _, _, _, ipd_cls, _ = _need()
    f = ipd_cls()
    f.SetInput(poly)
    f.SetTolerance(1e-12)
    return f


def ipd_full_distance(V: np.ndarray, F: np.ndarray, origin: np.ndarray, s: float, shape, w: float) -> np.ndarray:
    """|d| (float32, chặn ở w) trên TOÀN lưới bằng một ``vtkSampleFunction`` + ``vtkImplicitPolyDataDistance``."""
    s_f = _sdf_pos_float(s, "s", allow_zero=False)
    w_f = _sdf_pos_float(w, "w", allow_zero=True, require_float32=True)
    sh = _sdf_validate_shape(shape)
    V_c, F_c = _sdf_validate_mesh(V, F)
    org = _sdf_validate_origin(origin)
    m = _need()
    ns, sf_cls = m[0], m[5]
    d = _sample_block(_ipd(build_polydata(V_c, F_c)), org, sh, s_f, sf_cls, ns)
    return np.minimum(np.abs(d), np.float32(w_f)).astype(np.float32)


def ipd_block_distance(V: np.ndarray, F: np.ndarray, origin: np.ndarray, s: float, shape, w: float, mask: np.ndarray,
                       *, block: int = 8) -> Tuple[np.ndarray, int]:
    """|d| (float32, chặn ở w) chỉ trên các khối ``block``^3 nút có nút nằm trong ``mask``; nút còn lại = w.
    Trả ``(d, số_nút_đã_đánh_giá)``."""
    block_i = _sdf_pos_int(block, "block")
    s_f = _sdf_pos_float(s, "s", allow_zero=False)
    w_f = _sdf_pos_float(w, "w", allow_zero=True, require_float32=True)
    sh = _sdf_validate_shape(shape)
    V_c, F_c = _sdf_validate_mesh(V, F)
    org = _sdf_validate_origin(origin)
    mask_arr = np.asarray(mask)
    if mask_arr.shape != sh:
        raise SdfBackendError("mask.shape phải khớp shape")
    mask_bool = mask_arr.astype(bool, copy=False)

    m = _need()
    ns, sf_cls = m[0], m[5]
    imp = _ipd(build_polydata(V_c, F_c))
    d = np.full(sh, np.float32(w_f), dtype=np.float32)
    nb = tuple((n + block_i - 1) // block_i for n in sh)
    pad = np.zeros(tuple(b * block_i for b in nb), dtype=bool)
    pad[: sh[0], : sh[1], : sh[2]] = mask_bool
    blk = pad.reshape(nb[0], block_i, nb[1], block_i, nb[2], block_i).any(axis=(1, 3, 5))
    evaluated = 0
    for bi, bj, bk in np.argwhere(blk):
        i0, j0, k0 = int(bi) * block_i, int(bj) * block_i, int(bk) * block_i
        i1, j1, k1 = min(i0 + block_i, sh[0]), min(j0 + block_i, sh[1]), min(k0 + block_i, sh[2])
        n = (i1 - i0, j1 - j0, k1 - k0)
        if min(n) < 2:
            # Back up by 1 node on axes with sh[a] >= 2; clamp at 0 on 1-voxel axes (handled in _sample_block).
            i0 = max(0, min(i0, sh[0] - 2))
            j0 = max(0, min(j0, sh[1] - 2))
            k0 = max(0, min(k0, sh[2] - 2))
            n = (i1 - i0, j1 - j0, k1 - k0)
        lo = org + s_f * np.array([i0, j0, k0], dtype=np.float64)
        blkd = _sample_block(imp, lo, n, s_f, sf_cls, ns)
        d[i0:i1, j0:j1, k0:k1] = np.minimum(np.abs(blkd), np.float32(w_f))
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
    w_f = _sdf_pos_float(w, "w", allow_zero=True, require_float32=True)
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
    mdl.SetMaximumDistance(float(w_f) / float((hi - np.asarray(origin)).max()))
    mdl.SetOutputScalarTypeToFloat()
    if per_voxel:
        mdl.SetProcessModeToPerVoxel()
    else:
        mdl.SetProcessModeToPerCell()
    mdl.Update()
    d = ns.vtk_to_numpy(mdl.GetOutput().GetPointData().GetScalars()).reshape(sh, order="F")
    return np.minimum(d, np.float32(w_f)).astype(np.float32)
