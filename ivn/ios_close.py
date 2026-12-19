"""A11-07: đóng lưới IOS (quét trong miệng) hở ở lớp CAD để offset/SDF/thân máng chạy được.

Nhãn: ``status = "ESTIMATED"``, ``requires_doctor_confirmation = True`` (AGENTS.md luật 5-6). Đây là tiền xử lý
CAD, KHÔNG phải số đo lâm sàng; kết quả là bản nháp, không bao giờ tự ``approved`` (ReviewGraph giữ cổng).

Nguồn phương pháp (``method_source``): bằng chứng BSR chỉ ở mức nhãn/luồng (L1-L2), CHƯA có công thức
(xem docs/research/A11-07_ios_close.md): BSR có "Holes Closing Tool" (đóng từng lỗ / tất cả, lỗ tính theo
"Hole Diameter" do người dùng nhập, bước "Clean and smooth boundary"; lỗi "Failed to close all holes").
Bản này làm sát luồng đó: lỗ có đường kính <= ``max_hole_diameter_mm`` được vá
(``vtkFillHolesFilter`` khi chọn VTK; NumPy dùng quạt nếu trọng tâm thấy toàn bộ biên, nếu không thì cắt tai), vòng biên lớn hơn (đáy cắt của
hàm quét) đóng bằng đùn đáy ``base_extrusion_depth_mm`` + nắp cắt tai. Phần đùn đáy là phương án IVN (không có
bằng chứng BSR).

Tham số: tất cả bắt buộc (:class:`IOSCloseParams`), không có ngưỡng lâm sàng ngầm. Fail closed
(:class:`IOSCloseError`) nếu kết quả không kín/đa tạp/định hướng nhất quán hoặc phần diện tích vá vượt giới hạn.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ivn.mesh_qc import MeshError
from ivn.mesh_offset import _signed_volume_closed
from ivn.mesh_ops import _CROSS_ROUNDOFF, _has_pinch
from ivn.mesh_selfint import _candidate_pairs, self_intersections

STATUS = "ESTIMATED"
BACKENDS = ("auto", "vtk", "numpy")


class IOSCloseError(MeshError):
    """Đầu vào/tham số không hợp lệ hoặc không đóng được lưới một cách an toàn."""


@dataclass(frozen=True)
class IOSCloseParams:
    max_hole_diameter_mm: float        # vòng biên có đường kính <= ngưỡng này = "lỗ" được vá phẳng
    base_extrusion_depth_mm: Optional[float]  # độ sâu đùn đáy cho vòng lớn hơn; None = không đùn (vòng lớn => lỗi)
    max_base_loops: int                # số vòng lớn tối đa được đùn đáy (vượt => lỗi)
    max_filled_area_fraction: float    # diện tích thêm / diện tích gốc tối đa; vượt => lỗi
    min_component_faces: int           # bỏ thành phần liên thông ít mặt hơn mức này (0 = giữ hết)
    backend: str                       # "auto" (= numpy, xem close_open_scan) | "vtk" | "numpy"
    preset_source: str                 # nhãn nguồn bắt buộc (vd "ivn_estimated")
    requires_doctor_confirmation: bool = True
    check_self_intersections: bool = True   # fail closed nếu phần vá cắt lưới (A11-10)


@dataclass(frozen=True)
class CropROI:
    """A11-10 (ESTIMATED): cắt lưới IOS theo mặt phẳng ngang qua vùng quan tâm của máng trước khi đóng.

    ``up_lps``: hướng nhai (từ chân răng lên mặt nhai); ``depth_mm``: mặt phẳng cắt nằm dưới điểm cao nhất của lưới
    trong cửa sổ ROI (hộp quanh ``points_lps`` + ``buffer_mm`` trong mặt phẳng ngang) ``depth_mm``; phần giữ lại là phía mặt nhai.
    Phần chân (nếp gấp vành tiền đình) bị loại, đường cắt phẳng được đóng bằng nắp phẳng (cắt tai, có lỗ).
    Chưa cắt theo cạnh bên của hộp (chỉ chiều cao)."""
    up_lps: Tuple[float, float, float]
    depth_mm: float
    points_lps: Optional[Any] = None
    buffer_mm: float = 12.0
    lateral_buffer_mm: Optional[float] = None   # A11-13: không None => cắt thêm 4 mặt bên quanh ``points_lps`` ± giá trị này


_REQUIRED = (
    "max_hole_diameter_mm", "base_extrusion_depth_mm", "max_base_loops", "max_filled_area_fraction",
    "min_component_faces", "backend", "preset_source",
)


def params_from_dict(d: Dict[str, Any]) -> IOSCloseParams:
    miss = [k for k in _REQUIRED if k not in d]
    if miss:
        raise IOSCloseError(f"thiếu tham số bắt buộc: {miss}")
    if d.get("requires_doctor_confirmation") is not True:
        raise IOSCloseError("preset phải có requires_doctor_confirmation = true")
    return IOSCloseParams(**{k: d[k] for k in _REQUIRED}, requires_doctor_confirmation=True)


def load_preset(path: Any) -> IOSCloseParams:
    with Path(path).open("r", encoding="utf-8") as fh:
        return params_from_dict(json.load(fh))


def default_preset_path() -> Path:
    return Path(__file__).resolve().parents[1] / "config" / "presets" / "ios_close_ivn.json"


@dataclass
class IOSCloseReport:
    status: str
    requires_doctor_confirmation: bool
    preset_source: str
    method: str
    method_source: str
    backend_used: str
    n_boundary_loops: int
    n_small_loops_filled: int
    n_base_loops_extruded: int
    filled_area_mm2: float
    filled_area_fraction: float
    max_hole_perimeter_mm: float
    max_hole_diameter_mm: float
    n_faces_in: int
    n_faces_out: int
    n_components_dropped: int
    n_degenerate_faces_removed: int
    euler_characteristic: int
    signed_volume_mm3: float
    flipped_orientation: bool
    is_closed: bool
    n_self_intersections_added: int = 0
    base_smooth_iterations: int = 0
    crop_applied: bool = False
    crop_plane_height_mm: float = 0.0
    crop_faces_removed_fraction: float = 0.0
    n_crop_loops_capped: int = 0

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
def vtk_available() -> bool:
    try:
        from vtkmodules.vtkFiltersModeling import vtkFillHolesFilter  # noqa: F401
        from vtkmodules.util import numpy_support  # noqa: F401
    except Exception:  # noqa: BLE001
        return False
    return True


def _check_params(p: IOSCloseParams) -> None:
    def num(x: Any, name: str, positive: bool = True) -> float:
        if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer, np.floating)):
            raise IOSCloseError(f"{name}: cần số thực")
        x = float(x)
        if not math.isfinite(x) or (positive and x <= 0.0):
            raise IOSCloseError(f"{name}: cần số hữu hạn > 0")
        return x

    num(p.max_hole_diameter_mm, "max_hole_diameter_mm")
    if p.base_extrusion_depth_mm is not None:
        num(p.base_extrusion_depth_mm, "base_extrusion_depth_mm")
    if isinstance(p.max_base_loops, (bool, np.bool_)) or int(p.max_base_loops) != p.max_base_loops or p.max_base_loops < 0:
        raise IOSCloseError("max_base_loops: cần số nguyên >= 0")
    if isinstance(p.min_component_faces, (bool, np.bool_)) or int(p.min_component_faces) != p.min_component_faces \
            or p.min_component_faces < 0:
        raise IOSCloseError("min_component_faces: cần số nguyên >= 0")
    fr = num(p.max_filled_area_fraction, "max_filled_area_fraction")
    if fr > 10.0:
        raise IOSCloseError("max_filled_area_fraction: > 10 vô nghĩa")
    if p.backend not in BACKENDS:
        raise IOSCloseError(f"backend: một trong {BACKENDS}")
    if not isinstance(p.preset_source, str) or not p.preset_source.strip():
        raise IOSCloseError("preset_source: nhãn nguồn bắt buộc")
    if p.requires_doctor_confirmation is not True:
        raise IOSCloseError("requires_doctor_confirmation phải là True")


def _check_input(V: Any, F: Any) -> Tuple[np.ndarray, np.ndarray]:
    v = np.asarray(V)
    f = np.asarray(F)
    if v.dtype.kind not in "fiu" or f.dtype.kind not in "iu" or v.ndim != 2 or v.shape[1] != 3 \
            or f.ndim != 2 or f.shape[1] != 3 or v.shape[0] < 3 or f.shape[0] < 1:
        raise IOSCloseError(f"V cần (n,3) số, F cần (m,3) nguyên; nhận {v.shape}, {f.shape}")
    v = np.ascontiguousarray(v, dtype=np.float64)
    f = np.ascontiguousarray(f, dtype=np.int64)
    if not np.all(np.isfinite(v)):
        raise IOSCloseError("vertices chứa NaN/Inf")
    if f.min() < 0 or f.max() >= v.shape[0]:
        raise IOSCloseError("faces chứa chỉ số ngoài phạm vi")
    return v, f


_INT32_MAX = 0x7FFFFFFF
_MAX_PACK_NV = 3_037_000_499  # floor(sqrt(2^63 - 1)): a * nv + b fits signed int64


def _used_vertices(f: np.ndarray, nv: int) -> np.ndarray:
    """Sorted unique vertex indices referenced by ``f`` (exact match to ``np.unique(f)`` for ``0 <= f < nv``)."""
    if f.size == 0 or nv <= 0:
        return np.empty(0, dtype=np.int64)
    mask = np.zeros(nv, dtype=bool)
    mask[f.ravel()] = True
    return np.flatnonzero(mask)


def _count_used_vertices(f: np.ndarray, nv: int) -> int:
    if f.size == 0 or nv <= 0:
        return 0
    mask = np.zeros(nv, dtype=bool)
    mask[f.ravel()] = True
    return int(mask.sum())


def _isin_sorted(query: np.ndarray, sorted_vals: np.ndarray) -> np.ndarray:
    if query.size == 0 or sorted_vals.size == 0:
        return np.zeros(query.shape, dtype=bool)
    pos = np.searchsorted(sorted_vals, query)
    idx = np.minimum(pos, sorted_vals.size - 1)
    return (pos < sorted_vals.size) & (sorted_vals[idx] == query)


def _count_unique_int64(arr: np.ndarray) -> int:
    if arr.size == 0:
        return 0
    s = np.sort(arr.ravel())
    return int(1 + np.count_nonzero(s[1:] != s[:-1]))


def _has_duplicate_directed_edges(f: np.ndarray, nv: int) -> bool:
    """Exact duplicate check for directed edges ``(f0,f1), (f1,f2), (f2,f0)`` without ``_unique_hash``."""
    nf = int(f.shape[0])
    if nf == 0:
        return False
    m = 3 * nf
    in_range = nv > 0 and int(f.min()) >= 0 and int(f.max()) < nv
    if in_range and nv < _INT32_MAX and m <= _INT32_MAX and nv <= max(65536, 4 * m):
        try:
            from scipy.sparse import csr_matrix
            u = np.empty(m, dtype=np.int32)
            v = np.empty(m, dtype=np.int32)
            u[:nf], v[:nf] = f[:, 0], f[:, 1]
            u[nf:2 * nf], v[nf:2 * nf] = f[:, 1], f[:, 2]
            u[2 * nf:], v[2 * nf:] = f[:, 2], f[:, 0]
            mat = csr_matrix((np.ones(m, dtype=np.int32), (u, v)), shape=(nv, nv))
            return bool(mat.nnz != m)
        except Exception:  # noqa: BLE001 - fall back to pure NumPy sort
            pass
    if in_range and nv <= _MAX_PACK_NV:
        ks = np.sort(_dir_edges(f, nv))
        return bool(np.any(ks[1:] == ks[:-1]))
    u = np.concatenate([f[:, 0], f[:, 1], f[:, 2]])
    v = np.concatenate([f[:, 1], f[:, 2], f[:, 0]])
    order = np.lexsort((v, u))
    us, vs = u[order], v[order]
    return bool(np.any((us[1:] == us[:-1]) & (vs[1:] == vs[:-1])))


def _weld_exact(v: np.ndarray, f: np.ndarray) -> Tuple[np.ndarray, np.ndarray, int]:
    """Gộp đỉnh trùng TỌA ĐỘ TUYỆT ĐỐI (không có dung sai) rồi bỏ mặt suy biến đỉnh lặp (cặp mặt sliver do đỉnh
    đôi trong file quét). Lỗ do bỏ mặt được vá bởi bước vá lỗ thường."""
    n = int(v.shape[0])
    if n > 0 and v.ndim == 2 and v.shape[1] == 3 and v.dtype == np.float64 and not np.any(np.isnan(v)):
        # Normalize -0.0 -> +0.0 only for comparison keys so -0.0 == +0.0,
        # and tie-break by original row index so the first occurrence's sign bits are kept.
        v2 = np.where(v == 0.0, 0.0, v)
        order = np.argsort(v2[:, 0])
        xs = v2[order, 0]
        ties = np.flatnonzero(xs[1:] == xs[:-1])
        if ties.size:
            tmask = np.zeros(n, dtype=bool)
            tmask[ties] = True
            tmask[ties + 1] = True
            t_idx = np.flatnonzero(tmask)
            brk = np.diff(t_idx) > 1
            starts = t_idx[np.concatenate(([True], brk))]
            ends = t_idx[np.concatenate((brk, [True]))] + 1
            for s0, s1 in zip(starts.tolist(), ends.tolist()):
                sub = order[s0:s1]
                # Include v2[sub, 0] in case adjacent equal-x runs share tmask; sub breaks exact ties stably.
                sub_o = np.lexsort((sub, v2[sub, 2], v2[sub, 1], v2[sub, 0]))
                order[s0:s1] = sub[sub_o]
        s = v2[order]
        diff = np.empty(n, dtype=bool)
        diff[0] = True
        diff[1:] = (s[1:, 0] != s[:-1, 0]) | (s[1:, 1] != s[:-1, 1]) | (s[1:, 2] != s[:-1, 2])
        if np.all(diff):
            bad = (f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]) | (f[:, 0] == f[:, 2])
            n_bad = int(bad.sum())
            if n_bad == 0:
                return v, f, 0
            return v, np.ascontiguousarray(f[~bad]), n_bad
        u = np.ascontiguousarray(v[order[diff]])
        inv = np.empty(n, dtype=np.int64)
        inv[order] = np.cumsum(diff) - 1
        w = inv[f]
        bad = (w[:, 0] == w[:, 1]) | (w[:, 1] == w[:, 2]) | (w[:, 0] == w[:, 2])
        n_bad = int(bad.sum())
        return u, np.ascontiguousarray(w[~bad]), n_bad
    u, inv = np.unique(v, axis=0, return_inverse=True)
    inv = np.asarray(inv).reshape(-1)
    if u.shape[0] == v.shape[0]:
        bad = (f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]) | (f[:, 0] == f[:, 2])
        n_bad = int(bad.sum())
        if n_bad == 0:
            return v, f, 0
        return v, np.ascontiguousarray(f[~bad]), n_bad
    if v.dtype.kind == "f" and np.any((v == 0.0) & np.signbit(v)):
        # Keep the first occurrence's sign bits deterministically across NumPy versions.
        _, first_occ = np.unique(inv, return_index=True)
        u = np.ascontiguousarray(v[first_occ])
    w = inv[f]
    bad = (w[:, 0] == w[:, 1]) | (w[:, 1] == w[:, 2]) | (w[:, 0] == w[:, 2])
    n_bad = int(bad.sum())
    return u, np.ascontiguousarray(w[~bad]), n_bad


def _dir_edges(f: np.ndarray, nv: int) -> np.ndarray:
    nf = int(f.shape[0])
    out = np.empty(3 * nf, dtype=np.int64)
    nv64 = np.int64(nv)
    f0 = f[:, 0].astype(np.int64, copy=False)
    f1 = f[:, 1].astype(np.int64, copy=False)
    f2 = f[:, 2].astype(np.int64, copy=False)
    out[:nf] = f0 * nv64 + f1
    out[nf:2 * nf] = f1 * nv64 + f2
    out[2 * nf:] = f2 * nv64 + f0
    return out


def _area(v: np.ndarray, f: np.ndarray) -> float:
    if len(f) == 0:
        return 0.0
    return float(0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1).sum())


def _drop_small_components(v: np.ndarray, f: np.ndarray, min_faces: int, labels: Optional[np.ndarray] = None):
    """Trả ``(f, số thành phần bỏ)``; có ``labels`` (một nhãn/mặt) thì trả thêm nhãn của các mặt được giữ."""
    if min_faces <= 0 or len(f) == 0:
        return (f, 0) if labels is None else (f, 0, labels)
    nv = v.shape[0]
    try:
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        g = coo_matrix((np.ones(3 * len(f)), (np.concatenate([f[:, 0], f[:, 1], f[:, 2]]),
                                              np.concatenate([f[:, 1], f[:, 2], f[:, 0]]))), shape=(nv, nv))
        _, lab = connected_components(g, directed=False)
    except Exception:  # noqa: BLE001 - numpy: lan nhãn nhỏ nhất
        lab = np.arange(nv)
        for _ in range(100000):
            m = lab[f].min(axis=1)
            new = lab.copy()
            for k in range(3):
                np.minimum.at(new, f[:, k], m)
            if np.array_equal(new, lab):
                break
            lab = new
    fl = lab[f[:, 0]]
    counts = np.bincount(fl, minlength=int(lab.max()) + 1)
    keep = counts[fl] >= min_faces
    if not np.any(keep):
        raise IOSCloseError("min_component_faces loại hết mọi thành phần")
    dropped = int(np.count_nonzero((counts > 0) & (counts < min_faces)))
    return (f[keep], dropped) if labels is None else (f[keep], dropped, labels[keep])


def _boundary_directed_edges(f: np.ndarray, nv: int) -> np.ndarray:
    """Directed edges ``(a, c)`` whose reverse ``(c, a)`` does not appear in ``f`` (exact match to ``~np.isin(k, rk)``)."""
    nf = int(f.shape[0])
    if nf == 0:
        return np.empty((0, 2), dtype=np.int64)
    m = 3 * nf
    in_range = nv > 0 and int(f.min()) >= 0 and int(f.max()) < nv
    if in_range and nv < _INT32_MAX and m <= _INT32_MAX and nv <= max(65536, 4 * m):
        try:
            from scipy.sparse import csr_matrix
            u = np.empty(m, dtype=np.int32)
            v = np.empty(m, dtype=np.int32)
            u[:nf], v[:nf] = f[:, 0], f[:, 1]
            u[nf:2 * nf], v[nf:2 * nf] = f[:, 1], f[:, 2]
            u[2 * nf:], v[2 * nf:] = f[:, 2], f[:, 0]
            # Build directed count CSR (m <= INT32_MAX guarantees int32 counts never overflow),
            # then filter in the exact original occurrence order of d (including duplicates).
            mat = csr_matrix((np.ones(m, dtype=np.int32), (u, v)), shape=(nv, nv))
            has_rev = np.asarray(mat[v, u]).ravel() != 0
            keep = ~has_rev
            if not np.any(keep):
                return np.empty((0, 2), dtype=np.int64)
            be = np.empty((int(np.count_nonzero(keep)), 2), dtype=np.int64)
            be[:, 0] = u[keep]
            be[:, 1] = v[keep]
            return be
        except Exception:  # noqa: BLE001 - fall back to pure NumPy sort
            pass
    d = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    if in_range and nv <= _MAX_PACK_NV:
        nv64 = np.int64(nv)
        d0 = d[:, 0].astype(np.int64, copy=False)
        d1 = d[:, 1].astype(np.int64, copy=False)
        k = d0 * nv64 + d1
        rk_s = np.sort(d1 * nv64 + d0)
        return d[~_isin_sorted(k, rk_s)]
    dt = np.uint64 if d.dtype == np.uint64 else np.int64
    pair_dt = [("a", dt), ("b", dt)]
    k_pair = np.ascontiguousarray(d, dtype=dt).view(pair_dt).ravel()
    rk_pair = np.sort(np.ascontiguousarray(d[:, ::-1], dtype=dt).view(pair_dt).ravel())
    return d[~_isin_sorted(k_pair, rk_pair)]


def boundary_loops(f: np.ndarray, nv: int) -> List[np.ndarray]:
    """Vòng biên theo CHIỀU CỦA MẢNG VÁ (ngược chiều cạnh có hướng của mesh). Đỉnh thắt (nhiều cạnh biên ra)
    được tách thành các vòng đơn bằng cách cắt khi lặp đỉnh trong đường đi hiện tại."""
    be = _boundary_directed_edges(f, nv)
    if be.shape[0] == 0:
        return []
    out: Dict[int, List[int]] = {}
    for a, c in be.tolist():  # cạnh mảng vá: c -> a
        out.setdefault(c, []).append(a)
    loops: List[np.ndarray] = []
    while out:
        s = next(iter(out))
        path = [s]
        pos = {s: 0}
        cur = s
        while True:
            lst = out.get(cur)
            if not lst:
                raise IOSCloseError("biên không khép kín được (cạnh biên cụt)")
            nxt = lst.pop()
            if not lst:
                del out[cur]
            if nxt in pos:
                i = pos[nxt]
                cyc = path[i:]
                loops.append(np.asarray(cyc, dtype=np.int64))
                for x in cyc[1:]:
                    pos.pop(x, None)
                path = path[:i + 1]
                cur = nxt
                if len(path) == 1 and cur not in out:
                    break
                continue
            pos[nxt] = len(path)
            path.append(nxt)
            cur = nxt
        # path còn lại chỉ chứa đỉnh bắt đầu
    return loops


def _loop_diameter(v: np.ndarray, loop: np.ndarray) -> float:
    p = v[loop]
    return float(2.0 * np.linalg.norm(p - p.mean(axis=0), axis=1).max())


def _loop_perimeter(v: np.ndarray, loop: np.ndarray) -> float:
    p = v[loop]
    return float(np.linalg.norm(p - np.roll(p, -1, axis=0), axis=1).sum())


def _fan_fill(v: np.ndarray, f: np.ndarray, loops: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """Vá phẳng bằng quạt trọng tâm (vòng 3 đỉnh = 1 tam giác). Dự phòng numpy."""
    nv = v.shape[0]
    new_v: List[np.ndarray] = []
    new_f: List[np.ndarray] = []
    for lp in loops:
        n = len(lp)
        if n == 3:
            new_f.append(lp.reshape(1, 3))
            continue
        c = nv + len(new_v)
        new_v.append(v[lp].mean(axis=0))
        nxt = np.roll(lp, -1)
        new_f.append(np.stack([lp, nxt, np.full(n, c, dtype=np.int64)], axis=1))
    if new_v:
        v = np.vstack([v, np.asarray(new_v)])
    if new_f:
        f = np.vstack([f] + new_f)
    return v, f


_NONPLANAR_DP_MAX_EDGES = 1024  # O(m^3) time / O(m^2) memory guard for non-planar 3D hole DP
_PLANAR_LOOP_REL_TOL = 1e-9     # loops flatter than this stay strictly on the fail-closed planar path


def _loop_forbidden_matrix(f: np.ndarray, loop: np.ndarray, nv: int, extra_edges: set) -> np.ndarray:
    """Validate simple rim orientation against ``f`` and mark existing undirected chords forbidden.

    Every directed patch rim edge ``loop[i] -> loop[(i+1)%m]`` must be opposed by an existing
    mesh directed edge ``loop[(i+1)%m] -> loop[i]``; matching direction fails closed.
    """
    m = int(loop.shape[0])
    if m < 3:
        raise IOSCloseError("vòng vá < 3 đỉnh")
    pos = np.full(nv, -1, dtype=np.int64)
    pos[loop] = np.arange(m, dtype=np.int64)
    if int(np.count_nonzero(pos >= 0)) != m:
        raise IOSCloseError("vòng vá có đỉnh lặp")
    in_lp = pos >= 0
    forb = np.zeros((m, m), dtype=bool)
    has_opp = np.zeros(m, dtype=bool)
    for c0, c1 in ((0, 1), (1, 2), (2, 0)):
        u, w = f[:, c0], f[:, c1]
        both = in_lp[u] & in_lp[w]
        if not np.any(both):
            continue
        iu, iw = pos[u[both]], pos[w[both]]
        forb[iu, iw] = True
        forb[iw, iu] = True
        opp = iu == (iw + 1) % m
        if np.any(opp):
            has_opp[iw[opp]] = True
        if np.any(iw == (iu + 1) % m):
            raise IOSCloseError("vòng vá không ngược chiều cạnh biên của lưới")
    if not np.all(has_opp):
        raise IOSCloseError("vòng vá thiếu cạnh biên đối hướng trên lưới")
    if extra_edges:
        for a, b in extra_edges:
            if 0 <= a < nv and 0 <= b < nv:
                ia, ib = int(pos[a]), int(pos[b])
                if ia >= 0 and ib >= 0:
                    forb[ia, ib] = True
                    forb[ib, ia] = True
    return forb


def _min_area_dp_triangulation(pts: np.ndarray, forb: np.ndarray) -> np.ndarray:
    """Clean-room 3D minimum-area dynamic programming hole triangulation (Barequet & Sharir 1995 / Liepa 2003).

    Uses two-pass centroid centering and unit-cube scaling so DP costs and degeneracy checks are
    SE(3) translation/rotation and scale invariant. Emits patch-wound local triples ``(i, k, j)``
    with ``0 <= i < k < j < m``, preserving exact rim edge order ``loop[r] -> loop[(r+1)%m]``.
    """
    n = int(pts.shape[0])
    if n < 3:
        raise IOSCloseError("vòng vá < 3 đỉnh")
    m1 = pts.mean(axis=0)
    pc = pts - (m1 + (pts - m1).mean(axis=0))
    if not np.all(np.isfinite(pc)):
        raise IOSCloseError("vòng vá suy biến (tọa độ không hữu hạn)")
    scale = float(np.max(np.abs(pc)))
    if not math.isfinite(scale) or scale <= 0.0:
        raise IOSCloseError("vòng vá suy biến (tọa độ trùng nhau)")
    ps = np.ascontiguousarray(pc / scale, dtype=np.float64)
    px, py, pz = ps[:, 0], ps[:, 1], ps[:, 2]
    dx = px[:, None] - px[None, :]
    dy = py[:, None] - py[None, :]
    dz = pz[:, None] - pz[None, :]
    d2 = dx * dx + dy * dy + dz * dz

    inf = math.inf
    eps = _CROSS_ROUNDOFF
    cost = np.full((n, n), inf, dtype=np.float64)
    min_a = np.full((n, n), inf, dtype=np.float64)
    split = np.full((n, n), -1, dtype=np.int64)
    idx = np.arange(n - 1, dtype=np.int64)
    cost[idx, idx + 1] = 0.0

    for span in range(2, n):
        last_i = n - span
        for i in range(last_i):
            j = i + span
            if span < n - 1 and forb[i, j]:
                continue
            xi, yi, zi = px[i], py[i], pz[i]
            wx, wy, wz = px[j] - xi, py[j] - yi, pz[j] - zi
            ux = px[i + 1:j] - xi
            uy = py[i + 1:j] - yi
            uz = pz[i + 1:j] - zi
            cx = uy * wz - uz * wy
            cy = uz * wx - ux * wz
            cz = ux * wy - uy * wx
            a2 = np.sqrt(cx * cx + cy * cy + cz * cz)
            s2 = np.maximum(np.maximum(d2[i, i + 1:j], d2[i + 1:j, j]), d2[i, j])
            tri = np.where((s2 > 0.0) & (a2 > eps * s2), 0.5 * a2, inf)
            tot = cost[i, i + 1:j] + cost[i + 1:j, j] + tri
            best_m = int(np.argmin(tot))
            tm = float(tot[best_m])
            if math.isfinite(tm):
                weakest = np.minimum(tri, np.minimum(min_a[i, i + 1:j], min_a[i + 1:j, j]))
                # Maximize minimum triangle area among numerical ties to avoid slivers.
                tied = tot <= tm * (1.0 + eps)
                if int(np.count_nonzero(tied)) > 1:
                    best_m = int(np.argmax(np.where(tied, weakest, -1.0)))
                cost[i, j] = tot[best_m]
                min_a[i, j] = weakest[best_m]
                split[i, j] = i + 1 + best_m

    if not math.isfinite(float(cost[0, n - 1])):
        raise IOSCloseError("không tìm được tam giác hóa 3D hợp lệ cho vòng vá không phẳng")
    tris = np.empty((n - 2, 3), dtype=np.int64)
    stack = [(0, n - 1)]
    t_idx = 0
    while stack:
        i, j = stack.pop()
        if j - i < 2:
            continue
        k = int(split[i, j])
        if k <= i or k >= j:
            raise IOSCloseError("tam giác hóa 3D lỗi chỉ số")
        tris[t_idx, 0] = i
        tris[t_idx, 1] = k
        tris[t_idx, 2] = j
        t_idx += 1
        stack.append((i, k))
        stack.append((k, j))
    if t_idx != n - 2:
        raise IOSCloseError("tam giác hóa 3D thiếu mặt")
    return tris


def _fill_small_loops(v, f, loops):
    """Use a centroid fan when the projected centroid sees every rim edge."""
    fans, ears, dp_patches = [], [], []
    extra_edges = set()
    ears_recorded = 0
    nv = int(v.shape[0])
    for loop in loops:
        pts = v[loop]
        p = pts - pts.mean(axis=0)
        edges = np.roll(p, -1, axis=0) - p
        fan_normals = np.cross(p, edges)
        area = fan_normals.sum(axis=0)
        length = np.linalg.norm(area)
        if not length:
            raise IOSCloseError("vòng vá suy biến hoặc tự cắt")
        normal = area / length
        xy = p @ np.column_stack(_plane_axes(normal))
        if _polygon_crossings(xy):
            # Keep genuinely planar self-intersecting loops fail-closed; fall back to
            # 3D minimum-area DP only when the rim truly leaves its mean-area plane.
            m1 = pts.mean(axis=0)
            pc = pts - (m1 + (pts - m1).mean(axis=0))
            extent = float(np.linalg.norm(pc, axis=1).max()) if np.all(np.isfinite(pc)) else 0.0
            max_dev = float(np.abs(pc @ normal).max()) if extent > 0.0 else 0.0
            if extent <= 0.0 or max_dev <= _PLANAR_LOOP_REL_TOL * extent:
                raise IOSCloseError("vòng vá tự cắt khi chiếu")
            if len(loop) > _NONPLANAR_DP_MAX_EDGES:
                raise IOSCloseError(
                    f"vòng vá tự cắt khi chiếu (vòng không phẳng {len(loop)} đỉnh > {_NONPLANAR_DP_MAX_EDGES})"
                )
            while ears_recorded < len(ears):
                for a_id, b_id, c_id in ears[ears_recorded].tolist():
                    for u_id, w_id in ((a_id, b_id), (b_id, c_id), (c_id, a_id)):
                        extra_edges.add((u_id, w_id) if u_id < w_id else (w_id, u_id))
                ears_recorded += 1
            forb = _loop_forbidden_matrix(f, loop, nv, extra_edges)
            patch = loop[_min_area_dp_triangulation(pts, forb)]
            pa, pb, pc3 = v[patch].transpose(1, 0, 2)
            if np.any(np.linalg.norm(np.cross(pb - pa, pc3 - pa), axis=1) <= 0.0):
                raise IOSCloseError("tam giác vá 3D suy biến")
            for a_id, b_id, c_id in patch.tolist():
                for u_id, w_id in ((a_id, b_id), (b_id, c_id), (c_id, a_id)):
                    extra_edges.add((u_id, w_id) if u_id < w_id else (w_id, u_id))
            dp_patches.append(patch)
            continue
        # A strictly positive signed area puts the centroid inside every
        # edge half-plane. Local turns on subdivided straight edges can
        # change sign under translation without invalidating this fan.
        if np.all(fan_normals @ normal > 0):
            fans.append(loop)
        else:
            patch = loop[triangulate_polygon(xy)]
            a, b, c = v[patch].transpose(1, 0, 2)
            if np.any(np.cross(b - a, c - a) @ area <= 0):
                raise IOSCloseError("tam giác vá suy biến hoặc đảo hướng")
            ears.append(patch)
    if ears or dp_patches:
        f = np.vstack([f] + ears + dp_patches)
    return _fan_fill(v, f, fans)


def _vtk_fill(v: np.ndarray, f: np.ndarray, hole_size_mm: float) -> Tuple[np.ndarray, np.ndarray]:
    from vtkmodules.vtkCommonCore import vtkPoints
    from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
    from vtkmodules.vtkFiltersModeling import vtkFillHolesFilter
    from vtkmodules.util import numpy_support as ns

    pd = vtkPolyData()
    pts = vtkPoints()
    pts.SetData(ns.numpy_to_vtk(np.ascontiguousarray(v, dtype=np.float64), deep=True))
    pd.SetPoints(pts)
    conn = np.empty((len(f), 4), dtype=np.int64)
    conn[:, 0] = 3
    conn[:, 1:] = f
    ca = vtkCellArray()
    offsets = np.arange(0, 3 * len(f) + 1, 3, dtype=np.int64)
    ca.SetData(ns.numpy_to_vtkIdTypeArray(offsets, deep=True), ns.numpy_to_vtkIdTypeArray(f.ravel().copy(), deep=True))
    pd.SetPolys(ca)
    flt = vtkFillHolesFilter()
    flt.SetInputData(pd)
    flt.SetHoleSize(float(hole_size_mm))  # bán kính cầu bao của lỗ (VTK) = đường kính/2
    flt.Update()
    out = flt.GetOutput()
    po = ns.vtk_to_numpy(out.GetPoints().GetData()).astype(np.float64)
    c = ns.vtk_to_numpy(out.GetPolys().GetConnectivityArray()).astype(np.int64)
    offs = ns.vtk_to_numpy(out.GetPolys().GetOffsetsArray())
    if c.shape[0] % 3 != 0 or not np.all(np.diff(offs) == 3):
        raise IOSCloseError("vtkFillHolesFilter trả đa giác không phải tam giác")
    return po, _orient_patches(c.reshape(-1, 3), int(f.shape[0]), po.shape[0])


def _orient_patches(f2: np.ndarray, n0: int, nv: int) -> np.ndarray:
    """vtkFillHolesFilter không đảm bảo chiều mặt vá: lật cả mảng vá (thành phần liên thông của mặt mới) khi đa số
    cạnh biên của nó trùng chiều với mặt gốc (đúng ra phải ngược chiều)."""
    n_new = f2.shape[0] - n0
    if n_new <= 0:
        return f2
    new = f2[n0:]
    old_keys = np.sort(_dir_edges(f2[:n0], nv))
    parent = list(range(n_new))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    seen: Dict[Tuple[int, int], int] = {}
    for i, (a, b, c) in enumerate(new.tolist()):
        for e in ((a, b), (b, c), (c, a)):
            key = (e[0], e[1]) if e[0] < e[1] else (e[1], e[0])
            if key in seen:
                parent[find(i)] = find(seen[key])
            else:
                seen[key] = i
    root = np.asarray([find(i) for i in range(n_new)])
    dn = np.concatenate([new[:, [0, 1]], new[:, [1, 2]], new[:, [2, 0]]])
    fid = np.tile(np.arange(n_new), 3)
    same = _isin_sorted(dn[:, 0] * np.int64(nv) + dn[:, 1], old_keys)       # chiều trùng cạnh gốc => sai
    opp = _isin_sorted(dn[:, 1] * np.int64(nv) + dn[:, 0], old_keys)        # ngược chiều cạnh gốc => đúng
    bad = np.bincount(root[fid[same]], minlength=n_new)
    good = np.bincount(root[fid[opp]], minlength=n_new)
    flip = (bad > good)[root]
    new = np.where(flip[:, None], new[:, ::-1], new)
    return np.vstack([f2[:n0], new])


def _polygon_crossings(xy: np.ndarray) -> int:
    """Số cặp cạnh không kề cắt nhau thật sự của đa giác 2D (0 = đơn giản)."""
    m = len(xy)
    A, B = xy, np.roll(xy, -1, axis=0)

    def orient(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> np.ndarray:
        return (q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1]) - (q[..., 1] - p[..., 1]) * (r[..., 0] - p[..., 0])

    cnt = 0
    for i in range(m - 2):
        j = np.arange(i + 2, m if i > 0 else m - 1)
        if len(j) == 0:
            continue
        a, b = A[i], B[i]
        c, d = A[j], B[j]
        cnt += int(np.count_nonzero((orient(a, b, c) * orient(a, b, d) < 0) & (orient(c, d, a) * orient(c, d, b) < 0)))
    return cnt


def _smooth_polygon(xy: np.ndarray, iters: int, lam: float = 0.5) -> np.ndarray:
    """Làm trơn Laplace đa giác kín (BSR "Clean and smooth boundary": chỉ nhãn, công thức là phương án IVN)."""
    q = xy.copy()
    for _ in range(iters):
        q = q + lam * (0.5 * (np.roll(q, 1, axis=0) + np.roll(q, -1, axis=0)) - q)
    return q


def triangulate_polygon(xy: np.ndarray) -> np.ndarray:
    """Cắt tai đa giác 2D đơn giản (hướng bất kỳ) -> (n-2,3) chỉ số THEO CHIỀU duyệt của đa giác.
    Raise IOSCloseError nếu không còn tai (đa giác không đơn giản/suy biến)."""
    n = len(xy)
    if n < 3:
        raise IOSCloseError("đa giác < 3 đỉnh")
    area2 = float(np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - np.roll(xy[:, 0], -1) * xy[:, 1]))
    if area2 == 0.0:
        raise IOSCloseError("đa giác nắp có diện tích 0")
    p = xy.copy() if area2 > 0 else xy * np.array([-1.0, 1.0])  # gương => CCW; thứ tự chỉ số giữ nguyên
    prv = (np.arange(n) - 1) % n
    nxt = (np.arange(n) + 1) % n
    alive = np.ones(n, dtype=bool)

    def nonconvex(a: int, b: int, c: int) -> bool:
        x, y = p[b, 0] - p[a, 0], p[b, 1] - p[a, 1]
        u, w = p[c, 0] - p[b, 0], p[c, 1] - p[b, 1]
        return x * w - y * u <= _CROSS_ROUNDOFF * max(x*x + y*y, u*u + w*w)

    refl = np.array([nonconvex(prv[i], i, nxt[i]) for i in range(n)])
    out: List[Tuple[int, int, int]] = []
    rem = n
    i = 0
    stall = 0
    while rem > 3:
        a, c = int(prv[i]), int(nxt[i])
        ear = False
        if not refl[i]:
            cand = np.flatnonzero(refl & alive)
            cand = cand[(cand != a) & (cand != i) & (cand != c)]
            if len(cand):   # đỉnh trùng TỌA ĐỘ với a/i/c (cầu nối lỗ) không tính là nằm trong tai
                same = np.zeros(len(cand), dtype=bool)
                for k in (a, i, c):
                    same |= np.all(p[cand] == p[k], axis=1)
                cand = cand[~same]
            ear = True
            if len(cand):
                q = p[cand]
                d1 = (p[i, 0] - p[a, 0]) * (q[:, 1] - p[a, 1]) - (p[i, 1] - p[a, 1]) * (q[:, 0] - p[a, 0])
                d2 = (p[c, 0] - p[i, 0]) * (q[:, 1] - p[i, 1]) - (p[c, 1] - p[i, 1]) * (q[:, 0] - p[i, 0])
                d3 = (p[a, 0] - p[c, 0]) * (q[:, 1] - p[c, 1]) - (p[a, 1] - p[c, 1]) * (q[:, 0] - p[c, 0])
                # A reflex vertex on the proposed diagonal also blocks the ear.
                # Coincident copies of bridge endpoints were excluded above.
                tol = _CROSS_ROUNDOFF * max(np.sum((p[j] - p[k])**2) for j, k in ((a, i), (i, c), (c, a)))
                if np.any((d1 >= -tol) & (d2 >= -tol) & (d3 >= -tol)):
                    ear = False
        if ear:
            out.append((a, i, c))
            alive[i] = False
            nxt[a], prv[c] = c, a
            rem -= 1
            for k in (a, c):
                refl[k] = nonconvex(int(prv[k]), k, int(nxt[k]))
            i = c
            stall = 0
        else:
            i = int(nxt[i])
            stall += 1
            if stall > rem + 1:
                raise IOSCloseError("cắt tai thất bại: đa giác nắp không đơn giản")
    a = int(np.flatnonzero(alive)[0])
    if nonconvex(a, int(nxt[a]), int(nxt[nxt[a]])):
        raise IOSCloseError("tam giác cuối của nắp suy biến hoặc đảo hướng")
    out.append((a, int(nxt[a]), int(nxt[nxt[a]])))
    return np.asarray(out, dtype=np.int64)


def _column_obstruction(v: np.ndarray, f: np.ndarray, loop: np.ndarray, axis: np.ndarray, a_: np.ndarray,
                        b_: np.ndarray) -> np.ndarray:
    """Với từng đỉnh vòng: t nhỏ nhất của mặt lưới nằm TRÊN đỉnh đó dọc ``axis`` (tia cột), +inf nếu không có.
    Bỏ mặt chứa chính đỉnh. Lưới băm 2D trên mặt phẳng (a_, b_)."""
    X = np.stack([v @ a_, v @ b_, v @ axis], axis=1)
    T = X[f]                                  # (m,3,3)
    lo, hi = T[:, :, :2].min(axis=1), T[:, :, :2].max(axis=1)
    h = float(max(2.0 * np.median((hi - lo).max(axis=1)), 1e-6))
    org = lo.min(axis=0)
    i0 = np.floor((lo - org) / h).astype(np.int64)
    i1 = np.floor((hi - org) / h).astype(np.int64)
    dim = i1.max(axis=0) + 2
    cnt = i1 - i0 + 1
    nc = cnt.prod(axis=1)
    pid = np.repeat(np.arange(len(f), dtype=np.int64), nc)
    st = np.cumsum(nc) - nc
    loc = np.arange(int(nc.sum()), dtype=np.int64) - np.repeat(st, nc)
    cx, cy = cnt[pid, 0], cnt[pid, 1]
    key = ((i0[pid, 0] + loc % cx) * dim[1] + (i0[pid, 1] + (loc // cx) % cy))
    order = np.argsort(key, kind="stable")
    key, pid = key[order], pid[order]
    P = X[loop]
    pk = np.floor((P[:, :2] - org) / h).astype(np.int64)
    pkey = pk[:, 0] * dim[1] + pk[:, 1]
    lo_i = np.searchsorted(key, pkey, side="left")
    hi_i = np.searchsorted(key, pkey, side="right")
    ln = hi_i - lo_i
    qi = np.repeat(np.arange(len(loop)), ln)
    ti = pid[np.repeat(lo_i - (np.cumsum(ln) - ln), ln) + np.arange(int(ln.sum()))]
    tri = T[ti]                               # (k,3,3)
    p = P[qi]
    (x0, y0, z0), (x1, y1, z1), (x2, y2, z2) = [(tri[:, j, 0], tri[:, j, 1], tri[:, j, 2]) for j in range(3)]
    den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
    ok = np.abs(den) > 1e-18
    den = np.where(ok, den, 1.0)
    l0 = ((y1 - y2) * (p[:, 0] - x2) + (x2 - x1) * (p[:, 1] - y2)) / den
    l1 = ((y2 - y0) * (p[:, 0] - x2) + (x0 - x2) * (p[:, 1] - y2)) / den
    l2 = 1.0 - l0 - l1
    tt = l0 * z0 + l1 * z1 + l2 * z2
    inside = ok & (l0 >= -1e-9) & (l1 >= -1e-9) & (l2 >= -1e-9)
    own = (f[ti] == loop[qi][:, None]).any(axis=1)
    good = inside & ~own & (tt > P[qi, 2] + 1e-6)
    out = np.full(len(loop), np.inf)
    np.minimum.at(out, qi[good], tt[good])
    return out


def _build_base(v: np.ndarray, f: np.ndarray, loop: np.ndarray, axis: np.ndarray, depth: float,
                smooth_iters: int) -> Tuple[np.ndarray, np.ndarray]:
    """Đáy: chiếu vòng lên mặt phẳng khớp nhất (pháp tuyến ``axis``) cách điểm xa nhất ``depth``, làm trơn 2D
    ``smooth_iters`` lần (đa giác chiếu phải đơn giản), tường nối vòng -> vòng đã chiếu, nắp = cắt tai
    (:func:`triangulate_polygon`, đa giác lõm vẫn đúng; quạt trọng tâm cũ bị đảo chiều trên hàm hình móng ngựa)."""
    p = v[loop]
    t = p @ axis
    t_plane = float(t.max()) + depth
    a_ = np.cross(axis, np.array([1.0, 0.0, 0.0]))
    if float(np.linalg.norm(a_)) < 1e-6:
        a_ = np.cross(axis, np.array([0.0, 1.0, 0.0]))
    a_ /= float(np.linalg.norm(a_))
    b_ = np.cross(axis, a_)
    xy = np.stack([p @ a_, p @ b_], axis=1)
    xs = _smooth_polygon(xy, smooth_iters)
    if _polygon_crossings(xs):
        raise IOSCloseError("vòng đáy chiếu vẫn tự cắt sau làm trơn")
    q = xs[:, 0:1] * a_[None, :] + xs[:, 1:2] * b_[None, :] + t_plane * axis[None, :]
    n = len(loop)
    nv = v.shape[0]
    qi = nv + np.arange(n, dtype=np.int64)
    u, w = loop, np.roll(loop, -1)
    qu, qw = qi, np.roll(qi, -1)
    cap = qi[triangulate_polygon(xs)]
    tri = [np.stack([u, w, qw], axis=1), np.stack([u, qw, qu], axis=1), cap]
    return np.vstack([v, q]), np.vstack([f] + tri)


SMOOTH_SCHEDULE = (0, 10, 30, 100, 300)


def _extrude_base(v: np.ndarray, f: np.ndarray, loop: np.ndarray, axis: np.ndarray, depth: float,
                  *, smooth_iters: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    return _build_base(v, f, loop, axis, depth, smooth_iters)


def clip_below_plane(v: np.ndarray, f: np.ndarray, normal: np.ndarray, level: float, labels: Optional[np.ndarray] = None):
    """Giữ phần ``v @ normal >= level`` (cắt chính xác tam giác theo mặt phẳng; đỉnh mới nằm đúng trên mặt phẳng).

    Trả ``(v, f)``; có ``labels`` (một nhãn/mặt) thì trả ``(v, f, labels)``: mảnh cắt ra mang nhãn của mặt cha."""
    h = v @ normal - level
    h = np.where(np.abs(h) < 1e-9, 0.0, h)     # đỉnh nằm đúng trên mặt phẳng: giữ nguyên, không sinh đỉnh trùng
    keep = h >= 0.0
    nin = keep[f].sum(axis=1)
    cache: Dict[Tuple[int, int], int] = {}
    pts: List[np.ndarray] = []
    nv = v.shape[0]

    def cut(a: int, b: int) -> int:
        k = (a, b) if a < b else (b, a)
        if h[a] == 0.0:
            return a
        if h[b] == 0.0:
            return b
        i = cache.get(k)
        if i is None:
            sp = h[a] / (h[a] - h[b])
            i = nv + len(pts)
            pts.append(v[a] + sp * (v[b] - v[a]))
            cache[k] = i
        return i

    new: List[List[int]] = []
    lab = np.zeros(f.shape[0], dtype=np.int64) if labels is None else np.asarray(labels, dtype=np.int64)
    for tri in f[nin == 1].tolist():        # một đỉnh trong
        j = [q for q in range(3) if keep[tri[q]]][0]
        a, b, c = tri[j], tri[(j + 1) % 3], tri[(j + 2) % 3]
        new.append([a, cut(a, b), cut(c, a)])
    for tri in f[nin == 2].tolist():        # một đỉnh ngoài
        j = [q for q in range(3) if not keep[tri[q]]][0]
        a, b, c = tri[j], tri[(j + 1) % 3], tri[(j + 2) % 3]
        ab, ca = cut(a, b), cut(c, a)
        new.append([ab, b, c])
        new.append([ab, c, ca])
    parts = [f[nin == 3]]
    lparts = [lab[nin == 3]]
    if new:
        nw = np.asarray(new, dtype=np.int64)
        ok = (nw[:, 0] != nw[:, 1]) & (nw[:, 1] != nw[:, 2]) & (nw[:, 0] != nw[:, 2])
        parts.append(nw[ok])
        lparts.append(np.concatenate([lab[nin == 1], np.repeat(lab[nin == 2], 2)])[ok])
    v2 = np.vstack([v, np.asarray(pts)]) if pts else v
    if labels is None:
        return v2, np.vstack(parts)
    return v2, np.vstack(parts), np.concatenate(lparts)


def _segments_cross_any(p: np.ndarray, q: np.ndarray, A: np.ndarray, B: np.ndarray) -> bool:
    """Đoạn p-q có cắt (chặt) cạnh A-B nào không (bỏ cạnh chạm đầu mút)."""
    def orient(a, b, c):
        return (b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1]) - (b[..., 1] - a[..., 1]) * (c[..., 0] - a[..., 0])
    o1, o2 = orient(p, q, A), orient(p, q, B)
    o3, o4 = orient(A, B, p), orient(A, B, q)
    return bool(np.any((o1 * o2 < 0) & (o3 * o4 < 0)))


def _merge_holes(outer_xy: np.ndarray, holes_xy: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """Nối lỗ vào đa giác ngoài bằng cầu (đỉnh phải nhất của lỗ -> đỉnh ngoài nhìn thấy). Trả (xy_gộp, chỉ số gốc);
    chỉ số gốc >= len(outer) thuộc lỗ k theo offset. Đa giác ngoài và lỗ cùng chiều quy ước: ngoài ngược chiều lỗ."""
    xy = outer_xy
    idx = np.arange(len(outer_xy))
    off = len(outer_xy)
    allx = [outer_xy] + holes_xy
    for hxy in sorted(holes_xy, key=lambda h: -float(h[:, 0].max())):
        base = off
        # tìm offset của lỗ này theo danh sách gốc
        k = [i for i, h in enumerate(holes_xy) if h is hxy][0]
        base = len(outer_xy) + sum(len(holes_xy[i]) for i in range(k))
        m = int(np.argmax(hxy[:, 0]))
        order = np.argsort(np.linalg.norm(xy - hxy[m], axis=1))
        A_all = np.vstack([np.roll(x, 0, axis=0) for x in allx])
        B_all = np.vstack([np.roll(x, -1, axis=0) for x in allx])
        done = False
        for cand in order[:400].tolist():
            if not _segments_cross_any(hxy[m], xy[cand], A_all, B_all):
                hi = np.roll(np.arange(len(hxy)), -m)       # bắt đầu từ m, đi hết vòng lỗ
                hx = hxy[hi]
                hidx = base + hi
                xy = np.vstack([xy[:cand + 1], hx, hxy[m][None, :], xy[cand:]])
                idx = np.concatenate([idx[:cand + 1], hidx, [base + m], idx[cand:]])
                done = True
                break
        if not done:
            raise IOSCloseError("không nối được lỗ vào đa giác nắp phẳng")
    return xy, idx


CROP_MIXED_MARKER = "mặt cắt chạm vành hở"
CROP_NONSIMPLE_MARKER = "vòng cắt không đơn giản"


def _plane_axes(normal: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Cùng cặp trục 2D với ``_cap_planar_loops`` (kiểm đơn giản trước khi cắt tai)."""
    a_ = np.cross(normal, np.array([1.0, 0.0, 0.0]))
    if float(np.linalg.norm(a_)) < 1e-6:
        a_ = np.cross(normal, np.array([0.0, 1.0, 0.0]))
    a_ /= float(np.linalg.norm(a_))
    return a_, np.cross(normal, a_)


def _cap_planar_loops(v: np.ndarray, f: np.ndarray, loops: List[np.ndarray], normal: np.ndarray) -> np.ndarray:
    """Nắp phẳng cho các vòng cùng nằm trên một mặt phẳng; vòng nằm trong vòng khác (ngược chiều) là lỗ."""
    a_ = np.cross(normal, np.array([1.0, 0.0, 0.0]))
    if float(np.linalg.norm(a_)) < 1e-6:
        a_ = np.cross(normal, np.array([0.0, 1.0, 0.0]))
    a_ /= float(np.linalg.norm(a_))
    b_ = np.cross(normal, a_)
    xys = [np.stack([v[lp] @ a_, v[lp] @ b_], axis=1) for lp in loops]
    ar = [0.5 * float(np.sum(x[:, 0] * np.roll(x[:, 1], -1) - np.roll(x[:, 0], -1) * x[:, 1])) for x in xys]
    big = int(np.argmax(np.abs(ar)))
    sgn = np.sign(ar[big])
    out: List[np.ndarray] = []
    outers = [i for i in range(len(loops)) if np.sign(ar[i]) == sgn]
    holes = [i for i in range(len(loops)) if np.sign(ar[i]) != sgn]

    def inside(pt: np.ndarray, poly: np.ndarray) -> bool:
        x, y = pt
        xa, ya = poly[:, 0], poly[:, 1]
        xb, yb = np.roll(xa, -1), np.roll(ya, -1)
        c = ((ya > y) != (yb > y)) & (x < (xb - xa) * (y - ya) / np.where(yb != ya, yb - ya, 1.0) + xa)
        return bool(np.count_nonzero(c) % 2)

    own: Dict[int, List[int]] = {i: [] for i in outers}
    for h in holes:
        cand = [o for o in outers if inside(xys[h][0], xys[o])]
        if not cand:
            raise IOSCloseError("vòng cắt ngược chiều nằm ngoài mọi vòng ngoài (lỗ mồ côi)")
        own[min(cand, key=lambda o: abs(ar[o]))].append(h)
    for o in outers:
        hs = own[o]
        if not hs:
            tri = triangulate_polygon(xys[o])
            out.append(loops[o][tri])
            continue
        xy, idx = _merge_holes(xys[o], [xys[h] for h in hs])
        gl = np.concatenate([loops[o]] + [loops[h] for h in hs])
        tri = triangulate_polygon(xy)
        out.append(gl[idx[tri]])
    return np.vstack(out)


def _roi_basis(up: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    a_ = np.cross(up, np.array([1.0, 0.0, 0.0]))
    if float(np.linalg.norm(a_)) < 1e-6:
        a_ = np.cross(up, np.array([0.0, 1.0, 0.0]))
    a_ /= float(np.linalg.norm(a_))
    return a_, np.cross(up, a_)


def _lateral_planes(roi: CropROI, up: np.ndarray) -> List[Tuple[np.ndarray, float]]:
    """4 mặt bên (pháp tuyến hướng vào trong, mức) của hộp quanh ``points_lps`` ± ``lateral_buffer_mm``."""
    x = roi.lateral_buffer_mm
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer, np.floating)) \
            or not math.isfinite(float(x)) or float(x) <= 0.0:
        raise IOSCloseError("crop_roi.lateral_buffer_mm: cần số hữu hạn > 0")
    if roi.points_lps is None:
        raise IOSCloseError("crop_roi.lateral_buffer_mm cần points_lps")
    rp = np.asarray(roi.points_lps, dtype=np.float64)
    a_, b_ = _roi_basis(up)
    out: List[Tuple[np.ndarray, float]] = []
    for ax in (a_, b_):
        out.append((ax, float((rp @ ax).min()) - float(x)))
        out.append((-ax, -(float((rp @ ax).max()) + float(x))))
    return out


def _roi_cut_level(v: np.ndarray, f: np.ndarray, roi: CropROI) -> Tuple[np.ndarray, float]:
    up = np.asarray(roi.up_lps, dtype=np.float64).reshape(-1)
    if up.shape != (3,) or not np.all(np.isfinite(up)) or float(np.linalg.norm(up)) <= 0.0:
        raise IOSCloseError("crop_roi.up_lps: cần vector 3 số khác 0")
    up = up / float(np.linalg.norm(up))
    for nm, x in (("depth_mm", roi.depth_mm), ("buffer_mm", roi.buffer_mm)):
        if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer, np.floating)) \
                or not math.isfinite(float(x)) or float(x) <= 0.0:
            raise IOSCloseError(f"crop_roi.{nm}: cần số hữu hạn > 0")
    used = _used_vertices(f, v.shape[0])
    pts = v[used]
    sel = np.ones(len(pts), dtype=bool)
    if roi.points_lps is not None:
        rp = np.asarray(roi.points_lps, dtype=np.float64)
        if rp.ndim != 2 or rp.shape[1] != 3 or len(rp) < 1 or not np.all(np.isfinite(rp)):
            raise IOSCloseError("crop_roi.points_lps: cần (n,3) số hữu hạn")
        a_, b_ = _roi_basis(up)
        lo = np.array([(rp @ a_).min(), (rp @ b_).min()]) - float(roi.buffer_mm)
        hi = np.array([(rp @ a_).max(), (rp @ b_).max()]) + float(roi.buffer_mm)
        xy = np.stack([pts @ a_, pts @ b_], axis=1)
        sel = np.all((xy >= lo) & (xy <= hi), axis=1)
        if not np.any(sel):
            raise IOSCloseError("ROI không chứa đỉnh nào của lưới")
    u_ref = float((pts[sel] @ up).max())
    return up, u_ref - float(roi.depth_mm)


CAP_MAX_EDGE_MM = 1.5   # A11-13: cạnh trong của mặt vá/nắp dài hơn mức này bị chia nhỏ (tam giác nắp khổng lồ làm hỏng kiểm khoảng cách KD-tree)


def refine_long_interior_edges(v: np.ndarray, f: np.ndarray, start: int, max_edge: float,
                               labels: Optional[np.ndarray] = None):
    """Chia nhỏ các cạnh dài > ``max_edge`` của tập mặt ``f[start:]`` mà cả hai mặt kề đều thuộc tập đó (cạnh trong); cạnh biên
    của tập (giáp lưới gốc) giữ nguyên nên lưới vẫn kín/đa tạp. Chia điểm giữa, 1/2/3 cạnh => 2/3/4 tam giác; lặp tới khi hết.
    ``labels`` (một nhãn cho mỗi mặt của ``f[start:]``): trả thêm nhãn của các mặt sau khi chia (theo mặt cha)."""
    head, tail = f[:start], np.asarray(f[start:], dtype=np.int64)
    n_orig = int(v.shape[0])
    n_now = n_orig
    vv = v
    cap_buf = n_orig
    for _ in range(40):
        m = int(tail.shape[0])
        if m == 0:
            break
        cur_v = vv[:n_now]
        if n_now <= _MAX_PACK_NV:
            nv64 = np.int64(n_now)
            k1 = np.empty(3 * m, dtype=np.int64)
            t0, t1, t2 = tail[:, 0], tail[:, 1], tail[:, 2]
            k1[:m] = np.minimum(t0, t1) * nv64 + np.maximum(t0, t1)
            k1[m:2 * m] = np.minimum(t1, t2) * nv64 + np.maximum(t1, t2)
            k1[2 * m:] = np.minimum(t2, t0) * nv64 + np.maximum(t2, t0)
            order = np.argsort(k1)
            ks = k1[order]
            is_start = np.empty(ks.size, dtype=bool)
            is_start[0] = True
            is_start[1:] = ks[1:] != ks[:-1]
            starts = np.flatnonzero(is_start)
            ends = np.empty_like(starts)
            ends[:-1] = starts[1:]
            ends[-1] = ks.size
            uk = ks[starts]
            cnt = ends - starts
            inv = np.empty(ks.size, dtype=np.int64)
            inv[order] = np.cumsum(is_start) - 1
            ua, ub = np.divmod(uk, nv64)
        else:
            e = np.empty((3 * m, 2), dtype=np.int64)
            e[:m, 0], e[:m, 1] = tail[:, 0], tail[:, 1]
            e[m:2 * m, 0], e[m:2 * m, 1] = tail[:, 1], tail[:, 2]
            e[2 * m:, 0], e[2 * m:, 1] = tail[:, 2], tail[:, 0]
            ea = np.minimum(e[:, 0], e[:, 1])
            eb = np.maximum(e[:, 0], e[:, 1])
            order = np.lexsort((eb, ea))
            sa, sb = ea[order], eb[order]
            is_start = np.empty(sa.size, dtype=bool)
            is_start[0] = True
            is_start[1:] = (sa[1:] != sa[:-1]) | (sb[1:] != sb[:-1])
            starts = np.flatnonzero(is_start)
            ends = np.empty_like(starts)
            ends[:-1] = starts[1:]
            ends[-1] = sa.size
            ua, ub = sa[starts], sb[starts]
            cnt = ends - starts
            inv = np.empty(sa.size, dtype=np.int64)
            inv[order] = np.cumsum(is_start) - 1

        edge_uid = inv.reshape(3, m).T
        # tam giác suy biến (3 đỉnh gần thẳng hàng): chia điểm giữa sẽ đẻ ra mặt diện tích 0 => không chia cạnh của chúng
        ta, tb, tc = cur_v[tail[:, 0]], cur_v[tail[:, 1]], cur_v[tail[:, 2]]
        e01 = tb - ta
        e12 = tc - tb
        e20 = ta - tc
        emax2 = np.maximum(
            np.maximum(np.einsum("ij,ij->i", e01, e01), np.einsum("ij,ij->i", e12, e12)),
            np.einsum("ij,ij->i", e20, e20),
        )
        deg = np.linalg.norm(np.cross(e01, tc - ta), axis=1) <= 1e-4 * np.maximum(emax2, 1e-30)
        is_bad_u = np.zeros(ua.size, dtype=bool)
        if np.any(deg):
            is_bad_u[edge_uid[deg]] = True
        cand = np.flatnonzero((cnt == 2) & (~is_bad_u))
        if cand.size == 0:
            break
        cln = np.linalg.norm(cur_v[ua[cand]] - cur_v[ub[cand]], axis=1)
        # Derive runtime scalar comparison dtype so vectorized > matches base's scalar l > max_edge
        # on both NumPy 1.26.x (value-based promotion) and NumPy 2.x (NEP 50).
        cmp_dt = np.asarray(cln.dtype.type(0) - max_edge).dtype
        split_ids = cand[cln.astype(cmp_dt, copy=False) > cmp_dt.type(max_edge)]
        if split_ids.size == 0:
            break
        newp = 0.5 * (vv[ua[split_ids]] + vv[ub[split_ids]])
        out_dt = np.result_type(vv.dtype, newp.dtype)
        n_new = int(split_ids.size)
        new_end = n_now + n_new
        if new_end > cap_buf or out_dt != vv.dtype:
            new_cap = max(new_end, 2 * cap_buf, 16)
            buf = np.empty((new_cap, 3), dtype=out_dt)
            buf[:n_now] = vv[:n_now]
            vv = buf
            cap_buf = new_cap
        # split_ids is strictly sorted by (a, b), matching sorted(long_keys) midpoint numbering identically.
        vv[n_now:new_end] = newp
        u_to_mid = np.full(ua.size, -1, dtype=np.int64)
        u_to_mid[split_ids] = n_now + np.arange(n_new, dtype=np.int64)
        n_now = new_end
        m_tri = u_to_mid[edge_uid]
        has = m_tri >= 0
        ns = has.sum(axis=1)
        counts = ns + 1
        offsets = np.empty(m, dtype=np.int64)
        offsets[0] = 0
        if m > 1:
            np.cumsum(counts[:-1], out=offsets[1:])
        total_out = int(offsets[-1] + counts[-1])
        out = np.empty((total_out, 3), dtype=np.int64)
        idx0 = np.flatnonzero(ns == 0)
        if idx0.size:
            out[offsets[idx0]] = tail[idx0]
        idx1 = np.flatnonzero(ns == 1)
        if idx1.size:
            j = np.argmax(has[idx1], axis=1)
            j1 = (j + 1) % 3
            j2 = (j + 2) % 3
            r1 = np.arange(idx1.size)
            t_s = tail[idx1]
            m_s = m_tri[idx1]
            p0, p1, p2 = t_s[r1, j], t_s[r1, j1], t_s[r1, j2]
            mj = m_s[r1, j]
            o1 = offsets[idx1]
            out[o1, 0], out[o1, 1], out[o1, 2] = p0, mj, p2
            out[o1 + 1, 0], out[o1 + 1, 1], out[o1 + 1, 2] = mj, p1, p2
        idx2 = np.flatnonzero(ns == 2)
        if idx2.size:
            j0 = np.argmin(has[idx2], axis=1)
            j1 = (j0 + 1) % 3
            j2 = (j0 + 2) % 3
            r2 = np.arange(idx2.size)
            t_s = tail[idx2]
            m_s = m_tri[idx2]
            p0, p1, p2 = t_s[r2, j0], t_s[r2, j1], t_s[r2, j2]
            m12, m20 = m_s[r2, j1], m_s[r2, j2]
            o2 = offsets[idx2]
            out[o2, 0], out[o2, 1], out[o2, 2] = m12, p2, m20
            out[o2 + 1, 0], out[o2 + 1, 1], out[o2 + 1, 2] = p0, p1, m12
            out[o2 + 2, 0], out[o2 + 2, 1], out[o2 + 2, 2] = p0, m12, m20
        idx3 = np.flatnonzero(ns == 3)
        if idx3.size:
            t_s = tail[idx3]
            m_s = m_tri[idx3]
            o3 = offsets[idx3]
            out[o3, 0], out[o3, 1], out[o3, 2] = t_s[:, 0], m_s[:, 0], m_s[:, 2]
            out[o3 + 1, 0], out[o3 + 1, 1], out[o3 + 1, 2] = m_s[:, 0], t_s[:, 1], m_s[:, 1]
            out[o3 + 2, 0], out[o3 + 2, 1], out[o3 + 2, 2] = m_s[:, 2], m_s[:, 1], t_s[:, 2]
            out[o3 + 3] = m_s
        tail = out
        if labels is not None:
            labels = np.repeat(labels, counts)
    if n_now > n_orig:
        vout = np.ascontiguousarray(vv[:n_now])
        if head.dtype == np.uint64 and head.size > 0 and int(head.max()) >= (1 << 63):
            fout = np.vstack([head, tail.astype(np.uint64)])
        else:
            fout = np.vstack([head.astype(np.int64, copy=False), tail.astype(np.int64, copy=False)])
    else:
        vout = v
        # Preserve exact original face dtype (never promote uint64 + int64 -> float64).
        fout = f.copy()
    if labels is None:
        return vout, fout
    return vout, fout, labels


CAP_NEAR_PLANE_MM = 0.05   # A11-26: chỉ còn là TRẦN của cận chạm đo từ dữ liệu; nắp lệch mặt phẳng hơn mức này => quét đầy đủ (không rút gọn)
CAP_FLAT_EPS = 4.0         # A11-26: mặt nắp lệch mặt phẳng <= 4*eps mới coi là đồng phẳng chính xác (được bỏ cặp nắp-nắp cùng mặt phẳng)
COPLANAR_BAND_MM = 1e-3    # A11-26 (R-07 S-3): lớp mặt nằm trọn trong dải này quanh mặt cắt và chồng diện tích lên nắp => fail closed
COPLANAR_COS = 0.996        # "lớp" = mặt gần song song mặt cắt (<= ~5°); mảnh cắt của thành dốc chỉ là nêm kề đường cắt, không phải lớp chồng
COPLANAR_MARKER = "chồng lớp đồng phẳng"


def _selfint_new_faces(v: np.ndarray, f: np.ndarray, n_keep: int, n_cap: int,
                       planes: List[Tuple[np.ndarray, float]], cap_slices: Optional[List[Tuple[int, int]]] = None) -> int:
    """Số cặp tam giác cắt nhau mà ít nhất một mặt thuộc phần THÊM (``f[n_keep:]`` = nắp phẳng + mặt vá/đáy đùn).

    ``cap_slices[k] = (s, e)``: mặt ``f[s:e]`` là nắp của ``planes[k]`` (chỉ số CẤU TRÚC, do ``close_open_scan`` theo dõi qua
    cắt/chia cạnh; không đoán bằng ngưỡng hình học). Không cho ``cap_slices`` thì mỗi mặt nắp gán vào mặt phẳng gần nhất.

    Có nắp (A11-21) thì quét rút gọn, tương đương quét đầy đủ: với mặt phẳng k, chỉ mặt có ``min n.v <= level + tau_k``
    (``tau_k = delta_k + 4*eps``, ``delta_k`` = độ lệch ĐO THẬT của nắp k) mới có thể chạm nắp k; ``tau_k`` vượt
    ``CAP_NEAR_PLANE_MM`` thì quay về quét đầy đủ. Chỉ bỏ cặp giữa hai mặt nắp k PHẲNG (lệch <= 4*eps): ``mesh_selfint``
    không bao giờ tính hai mặt đồng phẳng là cắt. Cặp gốc-gốc (khuyết tật có sẵn) không tính là lỗi mới."""
    nf = int(f.shape[0])

    def full_scan() -> int:
        return int(self_intersections(v, f, query=np.arange(n_keep, nf), check_patch=True)[0])

    if n_cap == 0 or not planes:
        return full_scan()
    eps = 1e-9 * float(max((v.max(axis=0) - v.min(axis=0)).max(), 1.0))     # cùng eps với quét toàn lưới
    nb = n_keep + n_cap
    tri = v[f[:nb]]
    cap_idx = np.arange(n_keep, nb)
    group = np.full(n_cap, -1, dtype=np.int64)
    if cap_slices is not None:
        for k, (s0, s1) in enumerate(cap_slices):
            group[s0 - n_keep:s1 - n_keep] = k
    else:
        dev = np.stack([np.abs(tri[n_keep:] @ np.asarray(n, dtype=np.float64) - float(lv)).max(axis=1) for n, lv in planes])
        group = dev.argmin(axis=0)
    if np.any(group < 0):
        return full_scan()
    pairs = []
    if nf > nb:
        pairs.append(self_intersections(v, f, query=np.arange(nb, nf), return_pairs=True, check_patch=True)[2])
    for k, (nrm, lev) in enumerate(planes):
        mine = cap_idx[group == k]
        if mine.size == 0:
            continue
        h = tri @ np.asarray(nrm, dtype=np.float64) - float(lev)
        dev_k = np.abs(h[mine]).max(axis=1)
        tau = float(dev_k.max()) + 4.0 * eps
        if tau > CAP_NEAR_PLANE_MM:
            return full_scan()
        flat = mine[dev_k <= CAP_FLAT_EPS * eps]
        touch = h.min(axis=1) <= tau
        touch[flat] = False
        q_idx = np.flatnonzero(touch)
        if q_idx.size == 0:
            continue
        keep = np.concatenate([q_idx, flat])
        fk = f[keep]
        used = _used_vertices(fk, v.shape[0])
        remap = np.empty(v.shape[0], dtype=np.int64)
        remap[used] = np.arange(used.size, dtype=np.int64)
        sub_f = remap[fk]
        _, _, hp = self_intersections(v[used], sub_f, query=np.arange(q_idx.size), eps=eps, return_pairs=True, check_patch=True)
        if len(hp):
            pairs.append(keep[hp])
    pairs = [p for p in pairs if len(p)]
    if not pairs:
        return 0
    allp = np.sort(np.concatenate(pairs), axis=1)
    allp = allp[allp[:, 1] >= n_keep]           # ít nhất một mặt MỚI
    if nf <= _MAX_PACK_NV:
        return _count_unique_int64(allp[:, 0] * np.int64(nf) + allp[:, 1])
    return int(len(np.unique(allp, axis=0)))


def _overlap_area_2d(a: np.ndarray, b: np.ndarray) -> float:
    """Diện tích giao của hai tam giác 2D (Sutherland-Hodgman)."""
    def area(p: List[Tuple[float, float]]) -> float:
        return 0.5 * sum(p[i][0] * p[(i + 1) % len(p)][1] - p[(i + 1) % len(p)][0] * p[i][1] for i in range(len(p)))

    o = a[0]                                    # dời gốc: giảm sai số triệt tiêu ở tọa độ lớn
    poly = [(float(x - o[0]), float(y - o[1])) for x, y in a]
    clip = [(float(x - o[0]), float(y - o[1])) for x, y in b]
    sign = 1.0 if area(clip) >= 0 else -1.0
    for i in range(3):
        (x0, y0), (x1, y1) = clip[i], clip[(i + 1) % 3]
        side = [sign * ((x1 - x0) * (y - y0) - (y1 - y0) * (x - x0)) for x, y in poly]
        out: List[Tuple[float, float]] = []
        for j, (cur, sc) in enumerate(zip(poly, side)):
            nxt, sn = poly[(j + 1) % len(poly)], side[(j + 1) % len(poly)]
            if sc >= 0.0:
                out.append(cur)
            if sc * sn < 0.0:
                t = sc / (sc - sn)
                out.append((cur[0] + t * (nxt[0] - cur[0]), cur[1] + t * (nxt[1] - cur[1])))
        poly = out
        if len(poly) < 3:
            return 0.0
    return abs(area(poly))


def _coplanar_cap_overlap(v: np.ndarray, f: np.ndarray, cap_slices: List[Tuple[int, int]],
                          planes: List[Tuple[np.ndarray, float]]) -> Optional[Tuple[int, int, float]]:
    """R-07 S-3: tìm cặp (mặt nắp, mặt khác KHÔNG chung đỉnh, gần song song) cùng nằm trong ``COPLANAR_BAND_MM`` quanh mặt cắt và có giao
    đa giác 2D diện tích > (8*eps)^2 (hai lớp chồng nhau mà phép kiểm cắt bỏ qua hoặc không thấy). Trả cặp đầu tiên
    ``(mặt nắp, mặt khác, diện tích)`` hoặc None. Cặp chung đỉnh (kề theo đường cắt) không xét, như ``mesh_selfint``."""
    eps = 1e-9 * float(max((v.max(axis=0) - v.min(axis=0)).max(), 1.0))
    min_area = (8.0 * eps) ** 2
    tri = v[f]
    for k, ((nrm, lev), (s0, s1)) in enumerate(zip(planes, cap_slices)):
        if s1 <= s0:
            continue
        nrm = np.asarray(nrm, dtype=np.float64)
        near = np.flatnonzero((np.abs(tri @ nrm - float(lev)) <= COPLANAR_BAND_MM).all(axis=1))
        other = near[(near < s0) | (near >= s1)]
        if other.size:
            fnrm = np.cross(tri[other, 1] - tri[other, 0], tri[other, 2] - tri[other, 0])
            ln = np.linalg.norm(fnrm, axis=1)
            other = other[np.abs(fnrm @ nrm) >= COPLANAR_COS * np.where(ln > 0.0, ln, np.inf)] if np.any(ln > 0.0) else other[:0]
        if other.size == 0:
            continue
        ids = np.concatenate([other, np.arange(s0, s1)])
        pr = _candidate_pairs(tri[ids], np.arange(other.size))
        if not len(pr):
            continue
        pr = pr[(pr[:, 0] < other.size) != (pr[:, 1] < other.size)]     # đúng một mặt nắp k, một mặt ngoài nắp k
        if not len(pr):
            continue
        g = ids[pr]                                                     # cột 0 = mặt ngoài (chỉ số con nhỏ hơn)
        share = (f[g[:, 0]][:, :, None] == f[g[:, 1]][:, None, :]).any(axis=(1, 2))
        g = g[~share]
        if not len(g):
            continue
        a_, b_ = _plane_axes(nrm)
        basis = np.stack([a_, b_], axis=1)
        A, B = tri[g[:, 0]] @ basis, tri[g[:, 1]] @ basis
        sep = np.zeros(len(g), dtype=bool)
        for T in (A, B):                                                # trục phân tách (SAT) loại nhanh
            for i in range(3):
                e = T[:, (i + 1) % 3] - T[:, i]
                ax = np.stack([-e[:, 1], e[:, 0]], axis=1)
                ax = ax / np.maximum(np.linalg.norm(ax, axis=1), 1e-300)[:, None]
                pa = np.einsum("mj,mij->mi", ax, A)
                pb = np.einsum("mj,mij->mi", ax, B)
                sep |= (pa.max(axis=1) <= pb.min(axis=1) + 8.0 * eps) | (pb.max(axis=1) <= pa.min(axis=1) + 8.0 * eps)
        for i in np.flatnonzero(~sep).tolist():
            ar = _overlap_area_2d(A[i], B[i])
            if ar > min_area:
                return int(g[i, 1]), int(g[i, 0]), float(ar)
    return None


def _validate_closed(v: np.ndarray, f: np.ndarray) -> Tuple[int, float]:
    nv = int(v.shape[0])
    nf = int(f.shape[0])
    m = 3 * nf
    if nf > 0 and (nv <= 0 or int(f.min()) < 0 or int(f.max()) >= nv):
        raise IOSCloseError("faces chứa chỉ số ngoài phạm vi")
    checked_csr = False
    if nf > 0 and nv < _INT32_MAX and m <= _INT32_MAX and nv <= max(65536, 4 * m):
        try:
            from scipy.sparse import csr_matrix
            u = np.empty(m, dtype=np.int32)
            vv = np.empty(m, dtype=np.int32)
            u[:nf], vv[:nf] = f[:, 0], f[:, 1]
            u[nf:2 * nf], vv[nf:2 * nf] = f[:, 1], f[:, 2]
            u[2 * nf:], vv[2 * nf:] = f[:, 2], f[:, 0]
            mat = csr_matrix((np.ones(m, dtype=np.int32), (u, vv)), shape=(nv, nv))
            if mat.nnz != m:
                raise IOSCloseError("kết quả không đa tạp/không định hướng nhất quán (cạnh có hướng lặp)")
            diff = mat - mat.T
            diff.eliminate_zeros()
            if diff.nnz != 0:
                raise IOSCloseError("kết quả vẫn còn cạnh biên (không kín)")
            checked_csr = True
        except IOSCloseError:
            raise
        except Exception:  # noqa: BLE001 - fall back to pure NumPy sort
            pass
    if not checked_csr and nf > 0:
        if nv <= _MAX_PACK_NV:
            nv64 = np.int64(nv)
            f0 = f[:, 0].astype(np.int64, copy=False)
            f1 = f[:, 1].astype(np.int64, copy=False)
            f2 = f[:, 2].astype(np.int64, copy=False)
            k = _dir_edges(f, nv)
            ks = np.sort(k)
            if ks.size > 1 and np.any(ks[1:] == ks[:-1]):
                raise IOSCloseError("kết quả không đa tạp/không định hướng nhất quán (cạnh có hướng lặp)")
            rk = np.empty(m, dtype=np.int64)
            rk[:nf] = f1 * nv64 + f0
            rk[nf:2 * nf] = f2 * nv64 + f1
            rk[2 * nf:] = f0 * nv64 + f2
            if not np.array_equal(ks, np.sort(rk)):
                raise IOSCloseError("kết quả vẫn còn cạnh biên (không kín)")
        else:
            u = np.concatenate([f[:, 0], f[:, 1], f[:, 2]])
            vv = np.concatenate([f[:, 1], f[:, 2], f[:, 0]])
            o1 = np.lexsort((vv, u))
            o2 = np.lexsort((u, vv))
            u1, v1 = u[o1], vv[o1]
            if np.any((u1[1:] == u1[:-1]) & (v1[1:] == v1[:-1])):
                raise IOSCloseError("kết quả không đa tạp/không định hướng nhất quán (cạnh có hướng lặp)")
            if not (np.array_equal(u1, vv[o2]) and np.array_equal(v1, u[o2])):
                raise IOSCloseError("kết quả vẫn còn cạnh biên (không kín)")
    if _has_pinch(f, nv):
        raise IOSCloseError("kết quả có đỉnh thắt (non-manifold vertex)")
    used = _count_used_vertices(f, nv)
    chi = int(used - m // 2 + nf)
    vol = _signed_volume_closed(v, f)
    return chi, vol


def close_open_scan(V: Any, F: Any, *, params: IOSCloseParams, crop_roi: Optional[CropROI] = None,
                    strict_cut: bool = False) -> Tuple[np.ndarray, np.ndarray, IOSCloseReport]:
    """Đóng mesh hở thành mesh kín đa tạp. Trả ``(V_out, F_out, report)``; ``report.status == "ESTIMATED"``.

    ``strict_cut`` (A11-20, chỉ có nghĩa khi có ``crop_roi``): mỗi vòng biên LỚN sau một nhát cắt phải nằm trọn trên mặt phẳng cắt
    (nếu không, mặt cắt chạm vành hở của scan: vòng hỗn hợp không nắp phẳng được => nắp/đùn đáy sinh hàng nghìn cặp tự cắt);
    vi phạm -> ``IOSCloseError`` chứa ``CROP_MIXED_MARKER`` ngay (~1 s) thay vì chạy tới kiểm tự cắt (10-40 s). Vòng phẳng không đơn giản
    trong mặt phẳng luôn bị từ chối (``CROP_NONSIMPLE_MARKER``) trước khi cắt tai."""
    if not isinstance(params, IOSCloseParams):
        raise IOSCloseError("params: cần IOSCloseParams")
    _check_params(params)
    v, f = _check_input(V, F)
    n_in = int(f.shape[0])
    v, f, n_degenerate_removed = _weld_exact(v, f)
    nv0 = v.shape[0]
    if _has_duplicate_directed_edges(f, nv0):
        raise IOSCloseError("đầu vào không đa tạp/định hướng nhất quán (cạnh có hướng lặp): không đóng được an toàn")
    f, n_drop = _drop_small_components(v, f, int(params.min_component_faces))
    crop_info = {"applied": False, "level": 0.0, "removed_fraction": 0.0, "n_capped": 0}
    n_cap_faces = 0
    cap_slices: List[Tuple[int, int]] = []     # A11-26: nắp của cut_planes[k] = f[s:e] (chỉ số cấu trúc)
    cut_planes: List[Tuple[np.ndarray, float]] = []
    n_pre_crop = int(f.shape[0])
    if crop_roi is not None:
        up, level = _roi_cut_level(v, f, crop_roi)
        planes = [(up, level)]
        v, f, lab = clip_below_plane(v, f, up, level, np.full(f.shape[0], -1, dtype=np.int64))   # -1 = mặt gốc
        if f.shape[0] == 0:
            raise IOSCloseError("crop_roi: mặt phẳng cắt loại hết lưới")
        f, n_drop2, lab = _drop_small_components(v, f, int(params.min_component_faces), lab)
        n_drop += n_drop2
        n_capped = 0

        def _cap_plane(v, f, lab, nrm, lev, k_plane):
            lps = []
            for lp in boundary_loops(f, v.shape[0]):
                if float(np.abs(v[lp] @ nrm - lev).max()) < 1e-6:
                    lps.append(lp)
                elif strict_cut and _loop_diameter(v, lp) > params.max_hole_diameter_mm:
                    raise IOSCloseError(
                        f"{CROP_MIXED_MARKER}: vòng biên {len(lp)} đỉnh (đường kính {_loop_diameter(v, lp):.1f} mm) không nằm trọn "
                        f"trên mặt phẳng cắt (lệch tới {float(np.abs(v[lp] @ nrm - lev).max()):.2f} mm)")
            if not lps:
                return f, lab, 0
            a2, b2 = _plane_axes(nrm)
            for lp in lps:
                nx = _polygon_crossings(np.stack([v[lp] @ a2, v[lp] @ b2], axis=1))
                if nx:
                    raise IOSCloseError(f"{CROP_NONSIMPLE_MARKER}: vòng cắt {len(lp)} đỉnh tự cắt {nx} chỗ trong mặt phẳng; không cắt tai được")
            cap = _cap_planar_loops(v, f, lps, nrm)
            return np.vstack([f, cap]), np.concatenate([lab, np.full(len(cap), k_plane, dtype=np.int64)]), len(lps)

        f, lab, k = _cap_plane(v, f, lab, up, level, 0)
        n_capped += k
        if crop_roi.lateral_buffer_mm is not None:
            for nrm, lev in _lateral_planes(crop_roi, up):
                planes.append((nrm, lev))
                v, f, lab = clip_below_plane(v, f, nrm, lev, lab)
                if f.shape[0] == 0:
                    raise IOSCloseError("crop_roi: hộp bên loại hết lưới")
                f, n_drop2, lab = _drop_small_components(v, f, int(params.min_component_faces), lab)
                n_drop += n_drop2
                f, lab, k = _cap_plane(v, f, lab, nrm, lev, len(planes) - 1)
                n_capped += k
        nv0 = v.shape[0]
        cut_planes = list(planes)
        # mặt nắp (theo nhãn cấu trúc, gom theo mặt phẳng) xếp cuối: phần "gốc" = mặt còn lại; dùng cho diện tích gốc và kiểm tự cắt
        order = np.argsort(lab, kind="stable")          # -1 (gốc, giữ thứ tự) trước, rồi nắp 0, 1, ...
        f, lab = f[order], lab[order]
        n_keep = int(np.count_nonzero(lab < 0))
        v, f, cap_lab = refine_long_interior_edges(v, f, n_keep, CAP_MAX_EDGE_MM, lab[n_keep:])
        cap_slices = [(n_keep + int(np.searchsorted(cap_lab, i)), n_keep + int(np.searchsorted(cap_lab, i, side="right")))
                      for i in range(len(planes))]
        nv0 = v.shape[0]
        n_cap_faces = int(f.shape[0]) - n_keep
        crop_info = {"applied": True, "level": float(level),
                     "removed_fraction": 1.0 - float(f.shape[0] - n_cap_faces) / max(n_pre_crop, 1),
                     "n_capped": n_capped}
    area0 = _area(v, f) if crop_roi is None else _area(v, f[:f.shape[0] - n_cap_faces])
    if area0 <= 0.0:
        raise IOSCloseError("diện tích mesh = 0")
    loops = boundary_loops(f, nv0)
    n_loops = len(loops)
    diam = [_loop_diameter(v, lp) for lp in loops]
    perim = [_loop_perimeter(v, lp) for lp in loops]
    max_perim = float(max(perim)) if perim else 0.0
    small = [lp for lp, dm in zip(loops, diam) if dm <= params.max_hole_diameter_mm]
    big = [(lp, dm) for lp, dm in zip(loops, diam) if dm > params.max_hole_diameter_mm]
    if len(big) > params.max_base_loops:
        raise IOSCloseError(
            f"{len(big)} vòng biên lớn hơn max_hole_diameter_mm={params.max_hole_diameter_mm} mm "
            f"(tối đa cho phép đùn đáy: {params.max_base_loops})")
    if big and params.base_extrusion_depth_mm is None:
        raise IOSCloseError("có vòng biên lớn nhưng base_extrusion_depth_mm = None: không đóng được")

    f_orig_count = int(f.shape[0]) - n_cap_faces
    backend_used = "numpy"
    # "auto" = numpy: đo thật trên 2 scan IOS (docs/research/A11-07_ios_close.md) VTK không nhanh hơn (chi phí chuyển
    # đổi mảng) và còn có ca vá sai chiều; theo luật BSR-floor chỉ dùng VTK khi chọn tường minh backend="vtk".
    use_vtk = params.backend == "vtk" and vtk_available()
    if params.backend == "vtk" and not use_vtk:
        raise IOSCloseError("backend='vtk' nhưng VTK không import được")
    if small:
        start_small = len(f)
        done = False
        if use_vtk:
            try:
                v2, f2 = _vtk_fill(v, f, params.max_hole_diameter_mm / 2.0)
                if v2.shape[0] == nv0 and not _has_duplicate_directed_edges(f2, nv0):
                    rest = [lp for lp in boundary_loops(f2, nv0) if _loop_diameter(v2, lp) <= params.max_hole_diameter_mm]
                    if rest:
                        v2, f2 = _fill_small_loops(v2, f2, rest)
                    v, f, done = v2, f2, True
                    backend_used = "vtk"
            except IOSCloseError:
                raise
            except Exception:  # noqa: BLE001
                done = False
            if not done and params.backend == "vtk":
                raise IOSCloseError("vtkFillHolesFilter không cho kết quả hợp lệ")
        if not done:
            v, f = _fill_small_loops(v, f, small)
            backend_used = "numpy"

        if params.check_self_intersections and len(f) > start_small:
            # Include the original faces incident on the rim. After float32
            # rounding two walls can intersect even when the cap is clear.
            # This local validity check is separate from counting new pairs.
            patch_vertices = np.zeros(len(v), dtype=bool)
            patch_vertices[f[start_small:]] = True
            ids = np.flatnonzero(patch_vertices[f].any(axis=1))
            if self_intersections(v, f, query=ids, check_patch=True)[0]:
                raise IOSCloseError("mặt vá lỗ nhỏ hoặc mặt sát biên tự cắt hoặc chồng đồng phẳng")

    n_extruded = 0
    smooth_used = 0
    if big:
        # các vòng lớn còn lại sau bước vá nhỏ (đỉnh gốc không đổi chỉ số)
        big_loops = [lp for lp in boundary_loops(f, v.shape[0]) if _loop_diameter(v, lp) > params.max_hole_diameter_mm]
        cen = v[_used_vertices(f, v.shape[0])].mean(axis=0)
        for lp in big_loops:
            pts = v[lp]
            lc = pts.mean(axis=0)
            ax = np.linalg.svd(pts - lc, full_matrices=False)[2][2]  # pháp tuyến mặt phẳng khớp nhất của vòng
            if float(ax @ (lc - cen)) < 0.0:
                ax = -ax  # hướng ra xa thân lưới
            if not np.all(np.isfinite(ax)) or float(np.linalg.norm(ax)) <= 0.0:
                raise IOSCloseError("không xác định được hướng đùn đáy")
            ax = ax / float(np.linalg.norm(ax))
            if params.check_self_intersections:
                # chẩn đoán sớm: cột đùn thẳng từ đỉnh vòng bị chính lưới chắn thì tường đáy chắc chắn xuyên lưới
                # (đo thật: làm trơn/loe/hạ đáy không cứu được) => bỏ vòng thử tốn ~10 s/lần
                fa = np.cross(ax, np.array([1.0, 0.0, 0.0]))
                if float(np.linalg.norm(fa)) < 1e-6:
                    fa = np.cross(ax, np.array([0.0, 1.0, 0.0]))
                fa /= float(np.linalg.norm(fa))
                blocked = int(np.isfinite(_column_obstruction(v, f, lp, ax, fa, np.cross(ax, fa))).sum())
                if blocked:
                    raise IOSCloseError(
                        f"đáy phẳng không khả thi: {blocked}/{len(lp)} cột đùn của vòng biên bị chính lưới chắn "
                        f"(nếp gấp/undercut); thử crop_roi để cắt bỏ phần chân trước khi đóng")
            last = ""
            for it in SMOOTH_SCHEDULE:
                try:
                    v_try, f_try = _build_base(v, f, lp, ax, float(params.base_extrusion_depth_mm), it)
                except IOSCloseError as exc:
                    last = str(exc)
                    continue
                if params.check_self_intersections:
                    nf = int(f.shape[0])
                    hits = int(self_intersections(v_try, f_try, query=np.arange(nf, f_try.shape[0]), check_patch=True)[0])
                    if hits:
                        last = f"đáy làm trơn {it} lần còn {hits} cặp tam giác cắt nhau"
                        continue
                v, f = v_try, f_try
                smooth_used = max(smooth_used, it)
                break
            else:
                raise IOSCloseError(f"không dựng được đáy không tự cắt (lần thử cuối: {last})")
            n_extruded += 1

    n_si_new = 0
    if params.check_self_intersections and f.shape[0] > f_orig_count:
        n_si_new = _selfint_new_faces(v, f, f_orig_count, n_cap_faces, cut_planes, cap_slices if n_cap_faces else None)
        if n_si_new:
            raise IOSCloseError(f"phần vá thêm {n_si_new} cặp tam giác cắt nhau (tự cắt): không đóng được an toàn")
        if n_cap_faces:
            lap = _coplanar_cap_overlap(v, f, cap_slices, cut_planes)
            if lap is not None:
                raise IOSCloseError(
                    f"{COPLANAR_MARKER}: mặt nắp {lap[0]} và mặt {lap[1]} lệch <= {COPLANAR_BAND_MM} mm, chồng {lap[2]:.3g} mm²: "
                    "không đóng được an toàn")

    chi, vol = _validate_closed(v, f)
    a_, b_, c_ = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    n_zero = int(np.count_nonzero(np.linalg.norm(np.cross(b_ - a_, c_ - a_), axis=1) <= 0.0))
    if n_zero:
        raise IOSCloseError(f"kết quả có {n_zero} mặt diện tích 0: CAD (offset) sẽ từ chối; cần làm sạch tay")
    if not math.isfinite(vol) or vol == 0.0:
        raise IOSCloseError(f"thể tích có dấu = {vol}: không hợp lệ")
    flipped = False
    if vol < 0.0:
        f = f[:, ::-1].copy()
        vol = -vol
        flipped = True
    if not math.isfinite(vol) or vol <= 0.0:
        raise IOSCloseError(f"thể tích có dấu = {vol}: không hợp lệ")
    filled = _area(v, f[f_orig_count:]) if not flipped else _area(v, f[f_orig_count:])
    frac = filled / area0
    if frac > params.max_filled_area_fraction:
        raise IOSCloseError(
            f"diện tích vá {filled:.1f} mm² = {frac:.3f} diện tích gốc > max_filled_area_fraction="
            f"{params.max_filled_area_fraction}")
    used = _used_vertices(f, v.shape[0])
    remap = -np.ones(v.shape[0], dtype=np.int64)
    remap[used] = np.arange(used.shape[0])
    v_out, f_out = v[used], remap[f]
    rep = IOSCloseReport(
        status=STATUS,
        requires_doctor_confirmation=True,
        preset_source=params.preset_source,
        method="fill_small_holes+base_extrusion_cap" if big else "fill_small_holes",
        method_source="BSR: Holes Closing Tool (nhãn/luồng, L1-L2, chưa có công thức); đùn đáy = phương án IVN",
        backend_used=backend_used,
        n_boundary_loops=n_loops,
        n_small_loops_filled=len(small),
        n_base_loops_extruded=n_extruded,
        filled_area_mm2=float(filled),
        filled_area_fraction=float(frac),
        max_hole_perimeter_mm=max_perim,
        max_hole_diameter_mm=float(max(diam)) if diam else 0.0,
        n_faces_in=n_in,
        n_faces_out=int(f_out.shape[0]),
        n_components_dropped=n_drop,
        n_degenerate_faces_removed=n_degenerate_removed,
        euler_characteristic=chi,
        signed_volume_mm3=vol,
        flipped_orientation=flipped,
        is_closed=True,
        n_self_intersections_added=n_si_new,
        base_smooth_iterations=smooth_used,
        crop_applied=bool(crop_info["applied"]),
        crop_plane_height_mm=float(crop_info["level"]),
        crop_faces_removed_fraction=float(crop_info["removed_fraction"]),
        n_crop_loops_capped=int(crop_info["n_capped"]),
    )
    return v_out, f_out, rep
