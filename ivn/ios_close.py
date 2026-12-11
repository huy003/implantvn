"""A11-07: đóng lưới IOS (quét trong miệng) hở ở lớp CAD để offset/SDF/thân máng chạy được.

Nhãn: ``status = "ESTIMATED"``, ``requires_doctor_confirmation = True`` (AGENTS.md luật 5-6). Đây là tiền xử lý
CAD, KHÔNG phải số đo lâm sàng; kết quả là bản nháp, không bao giờ tự ``approved`` (ReviewGraph giữ cổng).

Nguồn phương pháp (``method_source``): bằng chứng BSR chỉ ở mức nhãn/luồng (L1-L2), CHƯA có công thức
(xem docs/research/A11-07_ios_close.md): BSR có "Holes Closing Tool" (đóng từng lỗ / tất cả, lỗ tính theo
"Hole Diameter" do người dùng nhập, bước "Clean and smooth boundary"; lỗi "Failed to close all holes").
Bản này làm sát luồng đó: lỗ có đường kính <= ``max_hole_diameter_mm`` được vá
(``vtkFillHolesFilter`` khi có VTK; quạt đỉnh trọng tâm bằng numpy khi không), vòng biên lớn hơn (đáy cắt của
hàm quét) đóng bằng đùn đáy ``base_extrusion_depth_mm`` + nắp quạt. Phần đùn đáy là phương án IVN (không có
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


def _weld_exact(v: np.ndarray, f: np.ndarray) -> Tuple[np.ndarray, np.ndarray, int]:
    """Gộp đỉnh trùng TỌA ĐỘ TUYỆT ĐỐI (không có dung sai) rồi bỏ mặt suy biến đỉnh lặp (cặp mặt sliver do đỉnh
    đôi trong file quét). Lỗ do bỏ mặt được vá bởi bước vá lỗ thường."""
    u, inv = np.unique(v, axis=0, return_inverse=True)
    inv = np.asarray(inv).reshape(-1)
    if u.shape[0] == v.shape[0]:
        w = f
    else:
        w = inv[f]
    bad = (w[:, 0] == w[:, 1]) | (w[:, 1] == w[:, 2]) | (w[:, 0] == w[:, 2])
    n_bad = int(bad.sum())
    if u.shape[0] == v.shape[0] and n_bad == 0:
        return v, f, 0
    return u, np.ascontiguousarray(w[~bad]), n_bad


def _dir_edges(f: np.ndarray, nv: int) -> np.ndarray:
    d = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    return d[:, 0] * nv + d[:, 1]


def _area(v: np.ndarray, f: np.ndarray) -> float:
    if len(f) == 0:
        return 0.0
    return float(0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1).sum())


def _drop_small_components(v: np.ndarray, f: np.ndarray, min_faces: int) -> Tuple[np.ndarray, int]:
    if min_faces <= 0 or len(f) == 0:
        return f, 0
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
    dropped = int(np.unique(fl[~keep]).shape[0])
    return f[keep], dropped


def boundary_loops(f: np.ndarray, nv: int) -> List[np.ndarray]:
    """Vòng biên theo CHIỀU CỦA MẢNG VÁ (ngược chiều cạnh có hướng của mesh). Đỉnh thắt (nhiều cạnh biên ra)
    được tách thành các vòng đơn bằng cách cắt khi lặp đỉnh trong đường đi hiện tại."""
    k = _dir_edges(f, nv)
    d = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    rk = d[:, 1] * nv + d[:, 0]
    bmask = ~np.isin(k, rk)
    be = d[bmask]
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
    old_keys = np.unique(_dir_edges(f2[:n0], nv))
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
    same = np.isin(dn[:, 0] * nv + dn[:, 1], old_keys)       # chiều trùng cạnh gốc => sai
    opp = np.isin(dn[:, 1] * nv + dn[:, 0], old_keys)        # ngược chiều cạnh gốc => đúng
    bad = np.bincount(root[fid[same]], minlength=n_new)
    good = np.bincount(root[fid[opp]], minlength=n_new)
    flip = (bad > good)[root]
    new = np.where(flip[:, None], new[:, ::-1], new)
    return np.vstack([f2[:n0], new])


def _extrude_base(v: np.ndarray, f: np.ndarray, loop: np.ndarray, axis: np.ndarray, depth: float) -> Tuple[np.ndarray, np.ndarray]:
    """Đùn vòng lớn dọc ``axis`` (đơn vị) tới mặt phẳng cách điểm xa nhất ``depth``, rồi đóng bằng nắp quạt."""
    p = v[loop]
    t = p @ axis
    t_plane = float(t.max()) + depth
    q = p + (t_plane - t)[:, None] * axis[None, :]
    n = len(loop)
    nv = v.shape[0]
    qi = nv + np.arange(n, dtype=np.int64)
    cidx = nv + n
    c = q.mean(axis=0)
    u, w = loop, np.roll(loop, -1)
    qu, qw = qi, np.roll(qi, -1)
    tri = [np.stack([u, w, qw], axis=1), np.stack([u, qw, qu], axis=1),
           np.stack([qu, qw, np.full(n, cidx, dtype=np.int64)], axis=1)]
    return np.vstack([v, q, c[None, :]]), np.vstack([f] + tri)


def _validate_closed(v: np.ndarray, f: np.ndarray) -> Tuple[int, float]:
    nv = v.shape[0]
    k = _dir_edges(f, nv)
    if np.unique(k).shape[0] != k.shape[0]:
        raise IOSCloseError("kết quả không đa tạp/không định hướng nhất quán (cạnh có hướng lặp)")
    d = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    if not np.all(np.isin(d[:, 1] * nv + d[:, 0], k)):
        raise IOSCloseError("kết quả vẫn còn cạnh biên (không kín)")
    used = np.unique(f).shape[0]
    chi = int(used - k.shape[0] // 2 + f.shape[0])
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    vol = float(np.einsum("ij,ij->", a, np.cross(b, c)) / 6.0)
    return chi, vol


def close_open_scan(V: Any, F: Any, *, params: IOSCloseParams) -> Tuple[np.ndarray, np.ndarray, IOSCloseReport]:
    """Đóng mesh hở thành mesh kín đa tạp. Trả ``(V_out, F_out, report)``; ``report.status == "ESTIMATED"``."""
    if not isinstance(params, IOSCloseParams):
        raise IOSCloseError("params: cần IOSCloseParams")
    _check_params(params)
    v, f = _check_input(V, F)
    n_in = int(f.shape[0])
    v, f, n_degenerate_removed = _weld_exact(v, f)
    nv0 = v.shape[0]
    if np.unique(_dir_edges(f, nv0)).shape[0] != 3 * f.shape[0]:
        raise IOSCloseError("đầu vào không đa tạp/định hướng nhất quán (cạnh có hướng lặp): không đóng được an toàn")
    f, n_drop = _drop_small_components(v, f, int(params.min_component_faces))
    area0 = _area(v, f)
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

    f_orig_count = int(f.shape[0])
    backend_used = "numpy"
    # "auto" = numpy: đo thật trên 2 scan IOS (docs/research/A11-07_ios_close.md) VTK không nhanh hơn (chi phí chuyển
    # đổi mảng) và còn có ca vá sai chiều; theo luật BSR-floor chỉ dùng VTK khi chọn tường minh backend="vtk".
    use_vtk = params.backend == "vtk" and vtk_available()
    if params.backend == "vtk" and not use_vtk:
        raise IOSCloseError("backend='vtk' nhưng VTK không import được")
    if small:
        done = False
        if use_vtk:
            try:
                v2, f2 = _vtk_fill(v, f, params.max_hole_diameter_mm / 2.0)
                if v2.shape[0] == nv0 and np.unique(_dir_edges(f2, nv0)).shape[0] == 3 * f2.shape[0]:
                    rest = [lp for lp in boundary_loops(f2, nv0) if _loop_diameter(v2, lp) <= params.max_hole_diameter_mm]
                    if rest:
                        v2, f2 = _fan_fill(v2, f2, rest)
                    v, f, done = v2, f2, True
                    backend_used = "vtk"
            except IOSCloseError:
                raise
            except Exception:  # noqa: BLE001
                done = False
            if not done and params.backend == "vtk":
                raise IOSCloseError("vtkFillHolesFilter không cho kết quả hợp lệ")
        if not done:
            v, f = _fan_fill(v, f, small)
            backend_used = "numpy"

    n_extruded = 0
    if big:
        # các vòng lớn còn lại sau bước vá nhỏ (đỉnh gốc không đổi chỉ số)
        big_loops = [lp for lp in boundary_loops(f, v.shape[0]) if _loop_diameter(v, lp) > params.max_hole_diameter_mm]
        cen = v[np.unique(f)].mean(axis=0)
        for lp in big_loops:
            pts = v[lp]
            lc = pts.mean(axis=0)
            ax = np.linalg.svd(pts - lc, full_matrices=False)[2][2]  # pháp tuyến mặt phẳng khớp nhất của vòng
            if float(ax @ (lc - cen)) < 0.0:
                ax = -ax  # hướng ra xa thân lưới
            if not np.all(np.isfinite(ax)) or float(np.linalg.norm(ax)) <= 0.0:
                raise IOSCloseError("không xác định được hướng đùn đáy")
            v, f = _extrude_base(v, f, lp, ax / float(np.linalg.norm(ax)), float(params.base_extrusion_depth_mm))
            n_extruded += 1

    chi, vol = _validate_closed(v, f)
    a_, b_, c_ = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    n_zero = int(np.count_nonzero(np.linalg.norm(np.cross(b_ - a_, c_ - a_), axis=1) <= 0.0))
    if n_zero:
        raise IOSCloseError(f"kết quả có {n_zero} mặt diện tích 0: CAD (offset) sẽ từ chối; cần làm sạch tay")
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
    used = np.unique(f)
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
    )
    return v_out, f_out, rep
