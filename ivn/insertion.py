"""K22 - bản đồ undercut theo đỉnh + kiểm tra hướng lắp của máng (RESEARCH ONLY, opt-in).

NGHIÊN CỨU, KHÔNG DÙNG LÀM MÁNG PHẪU THUẬT. Mức kiểm chứng: SYNTHETIC.

QUY ƯỚC (khớp ``guide_body``: ``FootprintSpec.insertion_axis_lps`` = w):
- ``direction`` = d = hướng chuyển động của máng khi ĐẶT XUỐNG (phía miệng -> phía mô). Hướng THÁO = -d.
- Đỉnh p là UNDERCUT  <=>  tia từ p theo -d (hướng tháo) gặp lại chính mesh ở khoảng cách > eps: giải phẫu phía trên
  p (theo hướng tháo) chặn máng khi kéo ra. Cầu, d = (0,0,-1) (đặt từ trên xuống): nửa dưới là undercut.
- Tương đương block-out của ``guide_body`` (``D_sw(x) = min_{t>=0} D(x - t d)``, vật quét theo +d): đỉnh bị lấp
  <=> nằm TRONG vật quét S_sw <=> có điểm giải phẫu ở p - t d (t > 0).
- Mặt kín chặn chính nó: vật lồi đóng, mặt quay lưng khỏi hướng tháo (n . d > 0) bị tự che -> là undercut theo
  định nghĩa tia (cầu: một nửa; trụ đóng kéo ngang: nửa phía sau). Mesh dùng cho máng thường hở đáy; ca cần
  loại phần "lưng" thì truyền ``region_faces``.
- Tiếp tuyến/biên bóng: đỉnh trên đường viền bóng (tia sượt mặt) KHÔNG là undercut. Cài bằng 5 tia thăm dò
  (tâm + 4 lệch ±eps vuông góc hướng tháo): chỉ khi CẢ 5 tia đều trúng mới là undercut.

Mesh: (vertices, faces) hoặc đối tượng có ``.vertices``/``.faces``; phải kín, đa tạp, pháp tuyến hướng ra ngoài: mesh hở/hướng
vào trong bị TỪ CHỐI (``InsertionError``), không xử lý mặt hở (tự giao chưa kiểm). Độ sâu undercut (tùy chọn, ``depth_cap_mm``): khoảng dịch NGANG nhỏ nhất (dọc pháp tuyến đỉnh chiếu lên mặt
phẳng vuông góc d) để điểm thoát bóng, tìm bằng dò bậc + chia đôi tới ``depth_resolution_mm``; ``NaN`` khi không tính
được trong cận (không trả 0 thay cho "không biết"); 0.0 chỉ cho đỉnh không undercut (đúng định nghĩa).

Hiệu lực hướng lắp theo cung hàm (P-02 / E10, K22 §3, §8): ``insertion_direction_check`` kiểm DẤU thành phần z của hướng
theo hàm (hàm trên: z > 0; hàm dưới: z < 0; z = 0 luôn không hợp lệ), cộng tỉ lệ undercut như một kiểm tra bổ sung.
Không biết hàm -> UNKNOWN, không bao giờ PASS (``passed`` = False). Biến thể ImplantVN cũ (chỉ tỉ lệ undercut) vẫn gọi
được: ``insertion_direction_check_ratio_only``.

Mọi ngưỡng (eps, tỉ lệ tối đa, cận nghiêng, bước lưới) là tham số BẮT BUỘC, không mặc định lâm sàng.
Ý tưởng tham khảo (viết độc lập, không port): DentCraft ``axis.rs`` (MIT OR Apache-2.0: bản đồ khuất bằng tia +
độ sâu ngang + tìm trục trong nón); Slicer-FSP RegisterModule (chỉ đọc: lọc góc pháp tuyến theo trục cố định, không có
license -> không dùng code).

Python 3.9, numpy; không GPU.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np


class InsertionError(ValueError):
    """Tham số hoặc mesh không hợp lệ (fail closed)."""


# ------------------------------------------------------------------ input


def _has_bool_elem(obj: Any) -> bool:
    if isinstance(obj, (bool, np.bool_)):
        return True
    if isinstance(obj, np.ndarray):
        return obj.dtype == bool or (
            obj.dtype == object and any(isinstance(x, (bool, np.bool_)) for x in obj.flat)
        )
    try:
        arr = np.asarray(obj, dtype=object)
    except (TypeError, ValueError):
        return False
    return any(isinstance(x, (bool, np.bool_)) for x in arr.flat)


def _two_pass_mean(pts: np.ndarray) -> np.ndarray:
    m1 = pts.mean(axis=0)
    return m1 + (pts - m1).mean(axis=0)


def _mesh(mesh: Any) -> Tuple[np.ndarray, np.ndarray]:
    if hasattr(mesh, "vertices") and hasattr(mesh, "faces"):
        v, f = mesh.vertices, mesh.faces
    else:
        try:
            v, f = mesh
        except (TypeError, ValueError) as exc:
            raise InsertionError("mesh: cần (vertices, faces)") from exc
    if _has_bool_elem(v) or _has_bool_elem(f):
        raise InsertionError("mesh: không chấp nhận tọa độ hoặc chỉ số bool")
    try:
        v_raw = np.asarray(v)
        F = np.asarray(f)
    except (TypeError, ValueError) as exc:
        raise InsertionError("mesh: không đọc được mảng") from exc
    if v_raw.dtype == object or v_raw.dtype.kind not in "fiu":
        raise InsertionError("vertices: cần mảng số hữu hạn")
    V = np.asarray(v_raw, dtype=np.float64)
    if V.ndim != 2 or V.shape[1] != 3 or len(V) < 4 or not np.all(np.isfinite(V)):
        raise InsertionError("vertices: cần (N>=4, 3) số hữu hạn")
    if F.ndim != 2 or F.shape[1] != 3 or len(F) < 4 or F.dtype.kind not in "iu":
        raise InsertionError("faces: cần (M>=4, 3) số nguyên")
    if F.min() < 0 or F.max() >= len(V):
        raise InsertionError("faces: chỉ số ngoài phạm vi")
    return V, F.astype(np.int64)


def _unit(x: Any, name: str) -> np.ndarray:
    if _has_bool_elem(x):
        raise InsertionError(f"{name}: không chấp nhận bool")
    try:
        raw = np.asarray(x)
        if raw.dtype == object or raw.dtype.kind not in "fiu":
            raise InsertionError(f"{name}: cần 3 số")
        a = np.asarray(raw, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise InsertionError(f"{name}: cần 3 số") from exc
    if a.shape != (3,) or not np.all(np.isfinite(a)):
        raise InsertionError(f"{name}: cần 3 số hữu hạn")
    n = float(np.linalg.norm(a))
    if n <= 1e-12:
        raise InsertionError(f"{name}: vector 0")
    return a / n


def _pos(x: Any, name: str, *, allow_zero: bool = False) -> float:
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise InsertionError(f"{name}: {x!r} phải là số")
    v = float(x)
    if not math.isfinite(v) or v < 0 or (v == 0 and not allow_zero):
        raise InsertionError(f"{name}: phải hữu hạn và {'>= 0' if allow_zero else '> 0'}")
    return v


def _frame(r: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    ref = np.array([1.0, 0.0, 0.0]) if abs(r[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = ref - (ref @ r) * r
    u /= np.linalg.norm(u)
    return u, np.cross(r, u)


def _face_geom(V: np.ndarray, F: np.ndarray):
    o = _two_pass_mean(V)
    vc = V - o
    ac, bc, cc = vc[F[:, 0]], vc[F[:, 1]], vc[F[:, 2]]
    cr = np.cross(bc - ac, cc - ac)
    area = 0.5 * np.linalg.norm(cr, axis=1)
    return ((ac + bc + cc) / 3.0) + o, area, cr


def _check_closed_outward(V: np.ndarray, F: np.ndarray) -> None:
    ed = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    _, cnt = np.unique(ed, axis=0, return_counts=True)
    if np.any(cnt != 2):
        raise InsertionError("mesh phải kín và đa tạp (mỗi cạnh đúng 2 mặt)")
    vc = V - _two_pass_mean(V)
    a, b, c = vc[F[:, 0]], vc[F[:, 1]], vc[F[:, 2]]
    vol = float(np.einsum("ij,ij->", a, np.cross(b, c))) / 6.0
    if not math.isfinite(vol) or not vol > 0.0:
        raise InsertionError("mesh: thể tích có dấu <= 0 (pháp tuyến phải hướng ra ngoài)")


def check_prepared_surface(mesh: Any, *, previous_vertices: Any = None) -> dict:
    """Validate the actual closed guide independently of the IOS undercut map.

    previous_vertices is for moves with unchanged connectivity only. Also
    check STL precision, where nearby sheets can meet or faces can collapse.
    """
    from ivn.mesh_ops import _brush_intersection_count, mesh_topology_report

    v, f = _mesh(mesh)
    report = mesh_topology_report(v, f)
    if (not report.is_closed_manifold or report.n_components != 1
            or report.n_index_degenerate_faces or report.n_zero_area_faces
            or report.n_duplicate_vertices or report.n_unreferenced_vertices
            or report.signed_volume is None or not math.isfinite(report.signed_volume)
            or report.signed_volume <= 0):
        raise InsertionError(f"Cần một mặt kín đa tạp hướng ra ngoài, nhận {report.n_components} mảnh")
    normals = _face_geom(v, f)[2]
    if previous_vertices is not None:
        prev, _ = _mesh((previous_vertices, f))
        if prev.shape != v.shape:
            raise InsertionError("Không thể kiểm nếp gấp khi số đỉnh thay đổi")
        dots = np.einsum("ij,ij->i", normals, _face_geom(prev, f)[2])
        if not np.isfinite(dots).all() or np.any(dots <= 0):
            raise InsertionError("Mặt bị gập hoặc đảo hướng sau khi dịch đỉnh")
    rounded = v.astype(np.float32).astype(np.float64)
    if not np.isfinite(rounded).all() or len(np.unique(rounded, axis=0)) != len(v):
        raise InsertionError("Đỉnh trùng hoặc không hữu hạn ở độ chính xác STL")
    dots = np.einsum("ij,ij->i", normals, _face_geom(rounded, f)[2])
    if not np.isfinite(dots).all() or np.any(dots <= 0):
        raise InsertionError("Tam giác suy biến hoặc đảo hướng ở độ chính xác STL")
    hits = _brush_intersection_count(v, f)
    stl_hits = hits if np.array_equal(v, rounded) else _brush_intersection_count(rounded, f)
    if hits or stl_hits:
        raise InsertionError(f"Mặt tự cắt {hits} cặp tam giác, STL {stl_hits} cặp")
    return dict(faces=len(f), components=report.n_components, volume_mm3=float(report.signed_volume),
                self_intersections=hits, stl_self_intersections=stl_hits)


# ------------------------------------------------------------------ ray core


class _Occluder:
    """Tia từ điểm bất kỳ theo hướng tháo r; trúng tam giác nào ở khoảng cách > eps?"""

    def __init__(self, V: np.ndarray, F: np.ndarray, r: np.ndarray, eps: float, chunk_pairs: int = 6_000_000):
        self.r, self.eps = r, eps
        self.origin = _two_pass_mean(V)
        self.u, self.v = _frame(r)
        T = (V - self.origin)[F]                              # (M,3,3) khử tịnh tiến SE(3)
        self.tu = T @ self.u                                  # (M,3)
        self.tv = T @ self.v
        self.tz = T @ r                                       # độ cao dọc tia
        self.bu0, self.bu1 = self.tu.min(1), self.tu.max(1)
        self.bv0, self.bv1 = self.tv.min(1), self.tv.max(1)
        a, b, c = 0, 1, 2
        self.den = ((self.tv[:, b] - self.tv[:, c]) * (self.tu[:, a] - self.tu[:, c])
                    + (self.tu[:, c] - self.tu[:, b]) * (self.tv[:, a] - self.tv[:, c]))
        scale = float(max(np.ptp(self.tu), np.ptp(self.tv), 1e-12))
        self.ok = np.abs(self.den) > 1e-14 * scale * scale    # loại tam giác song song tia
        self.chunk_pairs = chunk_pairs
        self.M = len(F)

    def _hit(self, P: np.ndarray) -> np.ndarray:
        n = len(P)
        Pc = P - self.origin
        pu, pv, pz = Pc @ self.u, Pc @ self.v, Pc @ self.r
        out = np.zeros(n, bool)
        step = max(1, self.chunk_pairs // max(self.M, 1))
        tol = 1e-12
        for s in range(0, n, step):
            sl = slice(s, min(n, s + step))
            cu, cv = pu[sl, None], pv[sl, None]
            m = ((cu >= self.bu0 - 1e-12) & (cu <= self.bu1 + 1e-12) & (cv >= self.bv0 - 1e-12)
                 & (cv <= self.bv1 + 1e-12) & self.ok[None, :])
            ii, jj = np.nonzero(m)
            if ii.size == 0:
                continue
            tu, tv, tz, den = self.tu[jj], self.tv[jj], self.tz[jj], self.den[jj]
            x, y = pu[sl][ii], pv[sl][ii]
            l1 = ((tv[:, 1] - tv[:, 2]) * (x - tu[:, 2]) + (tu[:, 2] - tu[:, 1]) * (y - tv[:, 2])) / den
            l2 = ((tv[:, 2] - tv[:, 0]) * (x - tu[:, 2]) + (tu[:, 0] - tu[:, 2]) * (y - tv[:, 2])) / den
            l3 = 1.0 - l1 - l2
            inside = (l1 >= -tol) & (l2 >= -tol) & (l3 >= -tol)
            z = l1 * tz[:, 0] + l2 * tz[:, 1] + l3 * tz[:, 2]
            hit = inside & (z - pz[sl][ii] > self.eps)
            if np.any(hit):
                loc = np.zeros(sl.stop - sl.start, bool)
                loc[ii[hit]] = True
                out[sl] |= loc
        return out

    def occluded(self, P: np.ndarray) -> np.ndarray:
        """Undercut = CẢ 5 tia (tâm + 4 lệch eps vuông góc tia) đều trúng (loại bóng sượt)."""
        P = np.asarray(P, float)
        res = self._hit(P)
        for du, dv in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            idx = np.nonzero(res)[0]
            if idx.size == 0:
                break
            q = P[idx] + self.eps * (du * self.u + dv * self.v)
            res[idx] = self._hit(q)
        return res



# ------------------------------------------------------------------ VTK C++ backend (A11-18)

_BACKENDS = ("auto", "vtk", "numpy")


def vtk_available() -> bool:
    """VTK C++ (runtime Slicer) có import được không (``vtkStaticCellLocator`` + ``vtkPolyData``)."""
    try:
        from vtkmodules.vtkCommonDataModel import vtkStaticCellLocator  # noqa: F401
        from vtkmodules.vtkCommonDataModel import vtkPolyData  # noqa: F401
    except Exception:  # noqa: BLE001 - thiếu gói/thư viện native = không có VTK
        return False
    return True


def _resolve_backend(backend: str) -> str:
    if backend not in _BACKENDS:
        raise InsertionError("backend: một trong %s" % (_BACKENDS,))
    if backend == "numpy":
        return "numpy"
    if vtk_available():
        return "vtk"
    if backend == "vtk":
        raise InsertionError("backend='vtk' nhưng không import được vtk (chỉ có trong runtime Slicer)")
    return "numpy"


class _VtkLocator:
    """``vtkStaticCellLocator`` trên lưới (dựng MỘT lần, dùng lại cho mọi hướng/bước)."""

    def __init__(self, V: np.ndarray, F: np.ndarray):
        from vtkmodules.util import numpy_support as ns
        from vtkmodules.vtkCommonCore import vtkPoints
        from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData, vtkStaticCellLocator
        self.origin = _two_pass_mean(V)
        vc = np.ascontiguousarray(V - self.origin, dtype=np.float64)
        poly = vtkPolyData()
        pts = vtkPoints()
        pts.SetData(ns.numpy_to_vtk(vc, deep=True))
        poly.SetPoints(pts)
        conn = np.hstack([np.full((len(F), 1), 3, dtype=np.int64), np.asarray(F, dtype=np.int64)]).ravel()
        ca = vtkCellArray()
        ca.ImportLegacyFormat(ns.numpy_to_vtkIdTypeArray(conn, deep=True))
        poly.SetPolys(ca)
        self._poly = poly                         # giữ tham chiếu
        loc = vtkStaticCellLocator()
        loc.SetDataSet(poly)
        loc.AutomaticOn()
        loc.SetNumberOfCellsPerNode(8)
        loc.BuildLocator()
        self.loc = loc
        self.diag = float(np.linalg.norm(vc.max(axis=0) - vc.min(axis=0))) * 1.05 + 1.0


class _VtkOccluder:
    """Cùng giao diện :class:`_Occluder` (``occluded(P)``): tia theo r từ P + eps*r, có trúng tam giác nào không.

    Tương đương định nghĩa NumPy (trúng ở độ cao > eps phía trên P); khác biệt duy nhất là dung sai chạm cạnh/đỉnh
    của VTK (không làm thay đổi kết quả với lưới đa tạp kín vì 5 tia thăm dò đã loại bóng sượt)."""

    def __init__(self, vloc: _VtkLocator, r: np.ndarray, eps: float):
        self.vloc, self.r, self.eps = vloc, r, eps
        self.u, self.v = _frame(r)

    def _hit(self, P: np.ndarray) -> np.ndarray:
        loc = self.vloc.loc
        r, eps, L = self.r, self.eps, self.vloc.diag
        n = len(P)
        out = np.zeros(n, bool)
        pc_base = P - self.vloc.origin
        p1 = (pc_base + eps * r).tolist()
        p2 = (pc_base + L * r).tolist()
        tol = 1e-9
        from vtkmodules.vtkCommonCore import reference
        t, sub, cid = reference(0.0), reference(0), reference(0)
        x = [0.0, 0.0, 0.0]
        pc = [0.0, 0.0, 0.0]
        isect = loc.IntersectWithLine
        for i in range(n):
            if isect(p1[i], p2[i], tol, t, x, pc, sub, cid):
                out[i] = True
        return out

    def occluded(self, P: np.ndarray) -> np.ndarray:
        P = np.asarray(P, float)
        res = self._hit(P)
        for du, dv in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            idx = np.nonzero(res)[0]
            if idx.size == 0:
                break
            q = P[idx] + self.eps * (du * self.u + dv * self.v)
            res[idx] = self._hit(q)
        return res


def _make_occluder(V: np.ndarray, F: np.ndarray, r: np.ndarray, eps: float, backend: str, vloc=None):
    """Trả (occluder, tên backend thực dùng). ``vloc`` = ``_VtkLocator`` dùng lại (tùy chọn)."""
    be = _resolve_backend(backend)
    if be == "vtk":
        return _VtkOccluder(vloc if vloc is not None else _VtkLocator(V, F), r, eps), "vtk"
    return _Occluder(V, F, r, eps), "numpy"


# ------------------------------------------------------------------ public


@dataclass(frozen=True)
class UndercutMap:
    is_undercut: np.ndarray              # (nV,) bool
    depth_mm: Optional[np.ndarray]       # (nV,) float; 0 cho đỉnh không undercut, NaN = không tính được; None nếu không yêu cầu
    direction: Tuple[float, float, float]
    eps: float
    backend: str = "numpy"               # backend tia thực dùng: "vtk" (C++ Slicer) | "numpy"
    undercut_angle_deg: Optional[np.ndarray] = None       # (nV,) float64 in [0, 90]: góc lẹm từng đỉnh (0 khi không undercut)
    signed_draft_deg: Optional[np.ndarray] = None         # (nV,) float64 in [-90, 90]: góc thoát khuôn asin(-n·d)
    above_limit: Optional[np.ndarray] = None              # (nV,) bool (BSR SP!0x14087d8c0 p_isUndercutAboveLimitVertex)
    excess_depth_mm: Optional[np.ndarray] = None          # (nV,) float64: độ sâu vượt ngưỡng max(depth_mm - depth_limit_mm, 0)
    depth_limit_mm: Optional[float] = None                # ngưỡng độ sâu đối chiếu (mm), nếu được truyền
    region_vertices: Optional[np.ndarray] = None          # (nV,) bool: đỉnh thuộc vùng răng tựa (None = toàn lưới)
    region_faces: Optional[np.ndarray] = None             # (nF,) bool: mặt thuộc vùng răng tựa (None = toàn lưới)
    face_is_undercut: Optional[np.ndarray] = None         # (nF,) bool: mặt có tâm bị che khuất
    face_undercut_angle_deg: Optional[np.ndarray] = None  # (nF,) float64 in [0, 90]: góc lẹm từng mặt răng tựa


def _vertex_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    _, _, cr = _face_geom(V, F)
    n = np.zeros_like(V)
    for k in range(3):
        np.add.at(n, F[:, k], cr)
    nn = np.linalg.norm(n, axis=1)
    out = np.full_like(V, np.nan)
    valid = nn > 1e-15
    out[valid] = n[valid] / nn[valid, None]
    return out


def undercut_map(
    mesh: Any,
    direction: Any,
    eps: float,
    *,
    depth_cap_mm: Optional[float] = None,
    depth_resolution_mm: Optional[float] = None,
    depth_steps: int = 64,
    depth_limit_mm: Optional[float] = None,
    region_faces: Any = None,
    footprint: Any = None,
    include_faces: bool = False,
    backend: str = "auto",
) -> UndercutMap:
    """Bản đồ undercut theo đỉnh (+ mặt răng tựa tùy chọn) theo hướng lắp ``direction`` (bất biến ``SE(3)``).

    - ``eps`` (mm, > 0): bỏ qua tự trúng mặt kề gần hơn ``eps`` và là bán kính chùm 5 tia thăm dò.
    - ``undercut_angle_deg`` (``(nV,)`` float64, ``[0, 90]``): góc lẹm hình học ``arcsin(max(n_v · d, 0))`` trên các
      đỉnh bị che khuất (``0.0`` cho đỉnh không undercut hoặc nằm ngoài vùng răng tựa).
    - ``signed_draft_deg`` (``(nV,)`` float64, ``[-90, 90]``): góc thoát khuôn có dấu ``arcsin(-n_v · d)``.
    - ``depth_cap_mm`` / ``depth_resolution_mm`` (cùng có hoặc cùng không): đo độ sâu ngang ``depth_mm`` từng đỉnh.
    - ``depth_limit_mm`` (cần ``depth_cap_mm >= depth_limit_mm``): xuất ``above_limit`` (``p_isUndercutAboveLimitVertex``,
      fail-closed ``True`` cả khi đỉnh undercut vượt ``depth_cap_mm`` -> ``NaN``) và ``excess_depth_mm``.
    - ``region_faces`` hoặc ``footprint``: giới hạn kiểm tra đúng vùng răng tựa của máng (loại nắp cắt đáy nhân tạo).
    """
    if type(include_faces) is not bool:
        raise InsertionError("include_faces phải là bool")
    if isinstance(depth_steps, (bool, np.bool_)) or not isinstance(depth_steps, (int, np.integer)):
        raise InsertionError("depth_steps phải là số nguyên >= 2")
    V, F = _mesh(mesh)
    d = _unit(direction, "direction")
    e = _pos(eps, "eps")
    if (depth_cap_mm is None) != (depth_resolution_mm is None):
        raise InsertionError("depth_cap_mm và depth_resolution_mm phải cùng có hoặc cùng không")
    lim: Optional[float] = None
    if depth_limit_mm is not None:
        lim = _pos(depth_limit_mm, "depth_limit_mm", allow_zero=True)
        if depth_cap_mm is None:
            raise InsertionError("depth_limit_mm cần truyền kèm depth_cap_mm và depth_resolution_mm")
    cap_val: Optional[float] = None
    res_val: Optional[float] = None
    if depth_cap_mm is not None:
        cap_val = _pos(depth_cap_mm, "depth_cap_mm")
        res_val = _pos(depth_resolution_mm, "depth_resolution_mm")
        if int(depth_steps) < 2 or res_val > cap_val:
            raise InsertionError("depth_steps >= 2 và depth_resolution_mm <= depth_cap_mm")
        if lim is not None and lim > cap_val:
            raise InsertionError("depth_limit_mm phải <= depth_cap_mm để không phân loại sót đỉnh vượt cận")

    _check_closed_outward(V, F)
    f_mask: Optional[np.ndarray] = None
    v_mask: Optional[np.ndarray] = None
    if region_faces is not None or footprint is not None:
        f_mask = _mask(V, F, region_faces, footprint)
        if not np.any(f_mask):
            raise InsertionError("vùng phủ răng tựa rỗng")
        v_mask = np.zeros(len(V), dtype=bool)
        v_mask[F[f_mask]] = True

    occ, used = _make_occluder(V, F, -d, e, backend)
    if v_mask is None:
        under = occ.occluded(V)
    else:
        under = np.zeros(len(V), dtype=bool)
        v_idx = np.nonzero(v_mask)[0]
        if v_idx.size:
            under[v_idx] = occ.occluded(V[v_idx])

    vn = _vertex_normals(V, F)
    nd = np.clip(vn @ d, -1.0, 1.0)
    signed_draft = np.degrees(np.arcsin(-nd))
    raw_angle = np.degrees(np.arcsin(np.maximum(nd, 0.0)))
    undercut_angle = np.where(under, raw_angle, 0.0)
    if v_mask is not None:
        signed_draft = np.where(v_mask, signed_draft, 0.0)

    depth: Optional[np.ndarray] = None
    above_limit: Optional[np.ndarray] = None
    excess_depth: Optional[np.ndarray] = None
    if cap_val is not None and res_val is not None:
        depth = _depth(V, F, d, occ, under, cap_val, res_val, int(depth_steps))
        if lim is not None:
            above_limit = under & (np.isnan(depth) | (depth > lim))
            excess_depth = np.where(
                ~under,
                0.0,
                np.where(np.isnan(depth), np.nan, np.maximum(depth - lim, 0.0)),
            )

    face_under: Optional[np.ndarray] = None
    face_angle: Optional[np.ndarray] = None
    if include_faces or f_mask is not None:
        cen, area, cr = _face_geom(V, F)
        if not np.all(np.isfinite(area)):
            raise InsertionError("diện tích mặt không hữu hạn")
        sel_f = np.nonzero(f_mask)[0] if f_mask is not None else np.arange(len(F), dtype=np.int64)
        if float(area[sel_f].sum()) <= 0.0:
            raise InsertionError("vùng phủ rỗng hoặc diện tích 0 (không tính được góc lẹm mặt)")
        face_under = np.zeros(len(F), dtype=bool)
        face_under[sel_f] = occ.occluded(cen[sel_f])
        fn = np.full_like(cr, np.nan)
        ok_f = area > 1e-15
        fn[ok_f] = cr[ok_f] / (2.0 * area[ok_f, None])
        f_nd = np.clip(fn @ d, -1.0, 1.0)
        face_angle = np.where(face_under, np.degrees(np.arcsin(np.maximum(f_nd, 0.0))), 0.0)

    return UndercutMap(
        under,
        depth,
        (float(d[0]), float(d[1]), float(d[2])),
        e,
        used,
        undercut_angle_deg=undercut_angle,
        signed_draft_deg=signed_draft,
        above_limit=above_limit,
        excess_depth_mm=excess_depth,
        depth_limit_mm=lim,
        region_vertices=v_mask,
        region_faces=f_mask,
        face_is_undercut=face_under,
        face_undercut_angle_deg=face_angle,
    )


def undercut_scalar_map(
    mesh: Any,
    direction: Any,
    *,
    eps: float,
    depth_cap_mm: float = 2.0,
    depth_resolution_mm: Optional[float] = None,
    depth_steps: int = 64,
    depth_limit_mm: Optional[float] = None,
    region_faces: Any = None,
    footprint: Any = None,
    backend: str = "auto",
) -> UndercutMap:
    """Xuất trọn bộ trường vô hướng góc lẹm + độ sâu lẹm + cờ vượt ngưỡng trên từng đỉnh và mặt răng tựa."""
    e = _pos(eps, "eps")
    cap = _pos(depth_cap_mm, "depth_cap_mm")
    res = min(max(e, 0.005), cap) if depth_resolution_mm is None else _pos(depth_resolution_mm, "depth_resolution_mm")
    return undercut_map(
        mesh,
        direction,
        e,
        depth_cap_mm=cap,
        depth_resolution_mm=res,
        depth_steps=depth_steps,
        depth_limit_mm=depth_limit_mm,
        region_faces=region_faces,
        footprint=footprint,
        include_faces=True,
        backend=backend,
    )


def _depth(V, F, d, occ, under, cap, res, steps) -> np.ndarray:
    if steps < 2 or res > cap:
        raise InsertionError("depth_steps >= 2 và depth_resolution_mm <= depth_cap_mm")
    n = _vertex_normals(V, F)
    h = n - (n @ d)[:, None] * d
    hn = np.linalg.norm(h, axis=1)
    out = np.zeros(len(V))
    idx = np.nonzero(under)[0]
    is_good = np.isfinite(hn[idx]) & (hn[idx] > 1e-6)
    good = idx[is_good]
    out[idx[~is_good]] = np.nan              # pháp tuyến song song d hoặc suy biến: không có hướng ngang xác định
    if good.size == 0:
        return out
    hu = h[good] / hn[good][:, None]
    P0 = V[good]
    lo = np.zeros(good.size)
    hi = np.full(good.size, np.nan)
    ds = cap / steps
    for k in range(1, steps + 1):
        todo = np.nonzero(np.isnan(hi))[0]
        if todo.size == 0:
            break
        s = k * ds
        free = ~occ.occluded(P0[todo] + s * hu[todo])
        hi[todo[free]] = s
        lo[todo[~free]] = s
    found = ~np.isnan(hi)
    a, b = lo.copy(), hi.copy()
    for _ in range(60):
        act = np.nonzero(found & (b - a > res))[0]
        if act.size == 0:
            break
        mid = 0.5 * (a[act] + b[act])
        free = ~occ.occluded(P0[act] + mid[:, None] * hu[act])
        b[act[free]] = mid[free]
        a[act[~free]] = mid[~free]
    depth = np.where(found, b, np.nan)
    out[good] = depth
    return out


@dataclass(frozen=True)
class InsertionCheck:
    undercut_area_mm2: float
    region_area_mm2: float
    fraction: float
    max_fraction: float
    ratio_passed: bool              # kiểm tỉ lệ undercut (biến thể ImplantVN cũ): fraction <= max_fraction
    n_region_faces: int
    direction: Tuple[float, float, float]
    sign_status: str = "UNKNOWN"    # kiểm dấu z theo hàm: "PASS" | "FAIL" | "UNKNOWN"
    jaw: Optional[str] = None       # "upper" | "lower" | None (chưa biết)
    z_component: float = float("nan")
    status: str = "UNKNOWN"         # kết luận: "PASS" | "FAIL" | "UNKNOWN"
    passed: bool = False            # True <=> status == "PASS" (UNKNOWN không bao giờ là PASS)
    backend: str = "numpy"          # A11-18: backend tia thực dùng ("vtk" | "numpy")


@dataclass(frozen=True)
class SignCheck:
    status: str                     # "PASS" | "FAIL" | "UNKNOWN"
    jaw: Optional[str]
    z_component: float
    reason: str


_JAW_UPPER = ("upper", "maxilla", "maxillary")
_JAW_LOWER = ("lower", "mandible", "mandibular")


def _norm_jaw(jaw: Any) -> Optional[str]:
    if jaw is None:
        return None
    if not isinstance(jaw, str):
        raise InsertionError("jaw: chuỗi 'upper'|'lower' hoặc None")
    k = jaw.strip().lower()
    if k in _JAW_UPPER:
        return "upper"
    if k in _JAW_LOWER:
        return "lower"
    raise InsertionError("jaw không hợp lệ: %r (chấp nhận upper/maxilla, lower/mandible, hoặc None)" % (jaw,))


def insertion_direction_sign_check(direction: Any, jaw: Any = None) -> SignCheck:
    """Hiệu lực hướng lắp theo dấu thành phần z (K22 §3, §8, tái hiện kiểm tra đã giải mã của BSR, ``R_H_verification`` K7).

    ``direction`` = d của module này (hướng ĐẶT, miệng -> mô) trong hệ có +z là hướng lên của bệnh nhân (CBCT_LPS).
    Hàm trên: hợp lệ <=> d_z > 0 (nghiêm ngặt); hàm dưới: hợp lệ <=> d_z < 0 (nghiêm ngặt); d_z = 0 luôn FAIL. Không có
    kiểm tra độ lớn hay độ lệch so với trục đứng. ``jaw=None`` -> ``UNKNOWN`` (không phải PASS; BSR coi hàm không rõ là hàm
    trên, ImplantVN từ chối đoán). Hướng NaN/Inf/0-vector -> ``InsertionError``.
    """
    d = _unit(direction, "direction")
    j = _norm_jaw(jaw)
    z = float(d[2])
    if j is None:
        return SignCheck("UNKNOWN", None, z, "thiếu thông tin hàm (upper/lower): không kết luận được")
    ok = z > 0.0 if j == "upper" else z < 0.0
    return SignCheck("PASS" if ok else "FAIL", j, z,
                     "d_z=%+.6g, hàm %s cần d_z %s 0" % (z, j, ">" if j == "upper" else "<"))


def _point_in_polygon(pts: np.ndarray, poly: np.ndarray) -> np.ndarray:
    x, y = pts[:, 0], pts[:, 1]
    inside = np.zeros(len(pts), bool)
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi, xj, yj = poly[i, 0], poly[i, 1], poly[j, 0], poly[j, 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            cross = ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / (yj - yi) + xi)
        inside ^= cross
        j = i
    return inside


def _footprint_mask(V: np.ndarray, F: np.ndarray, footprint: Any) -> np.ndarray:
    from ivn.guide_body import FootprintSpec
    if not isinstance(footprint, FootprintSpec):
        raise InsertionError("footprint phải là guide_body.FootprintSpec")
    R = footprint.rotation()
    o = np.asarray(footprint.origin_lps, dtype=np.float64)
    cen_rel = ((V[F[:, 0]] - o) + (V[F[:, 1]] - o) + (V[F[:, 2]] - o)) / 3.0
    q = cen_rel @ R.T
    return _point_in_polygon(q[:, :2], np.asarray(footprint.polygon_uv_mm)) & \
        (q[:, 2] >= footprint.w_min_mm) & (q[:, 2] <= footprint.w_max_mm)


def _mask(V, F, region_faces, footprint) -> np.ndarray:
    if (region_faces is None) == (footprint is None):
        raise InsertionError("cần đúng một trong region_faces hoặc footprint (vùng phủ guide)")
    if footprint is not None:
        return _footprint_mask(V, F, footprint)
    a = np.asarray(region_faces)
    if a.dtype == bool:
        if a.shape != (len(F),):
            raise InsertionError("region_faces (bool) phải dài bằng số mặt")
        return a.copy()
    if a.ndim != 1 or a.dtype.kind not in "iu" or (a.size and (a.min() < 0 or a.max() >= len(F))):
        raise InsertionError("region_faces: chỉ số mặt không hợp lệ")
    m = np.zeros(len(F), bool)
    m[a] = True
    return m


def _face_undercut_area(V, F, d, eps, mask, backend: str = "auto", vloc=None) -> Tuple[float, float, str]:
    cen, area, _ = _face_geom(V, F)
    if not np.all(np.isfinite(area)):
        raise InsertionError("diện tích mặt không hữu hạn")
    sel = np.nonzero(mask)[0]
    tot = float(area[sel].sum())
    if tot <= 0.0:
        raise InsertionError("vùng phủ rỗng hoặc diện tích 0 (không tính được tỉ lệ)")
    occ, used = _make_occluder(V, F, -d, eps, backend, vloc)
    u = occ.occluded(cen[sel])
    return float(area[sel][u].sum()), tot, used


def _ratio_part(mesh, direction, eps, max_undercut_fraction, region_faces, footprint, backend="auto"):
    V, F = _mesh(mesh)
    d = _unit(direction, "direction")
    e = _pos(eps, "eps")
    mx = _pos(max_undercut_fraction, "max_undercut_fraction", allow_zero=True)
    if mx > 1.0:
        raise InsertionError("max_undercut_fraction phải trong [0, 1]")
    _check_closed_outward(V, F)
    mask = _mask(V, F, region_faces, footprint)
    ua, tot, used = _face_undercut_area(V, F, d, e, mask, backend)
    fr = ua / tot
    return d, ua, tot, fr, mx, int(mask.sum()), used


def insertion_direction_check_ratio_only(mesh: Any, direction: Any, *, eps: float, max_undercut_fraction: float,
                                         region_faces: Any = None, footprint: Any = None,
                                         backend: str = "auto") -> InsertionCheck:
    """Biến thể ImplantVN cũ (đo hình học, KHÔNG kiểm dấu theo hàm): ``passed`` <=> fraction <= ngưỡng.
    ``sign_status`` = "UNKNOWN" và ``status`` = "PASS"/"FAIL" chỉ theo tỉ lệ. Giữ để đối chứng với biến thể mặc định."""
    d, ua, tot, fr, mx, n, used = _ratio_part(mesh, direction, eps, max_undercut_fraction, region_faces, footprint,
                                              backend)
    ok = bool(fr <= mx)
    return InsertionCheck(ua, tot, fr, mx, ok, n, (float(d[0]), float(d[1]), float(d[2])),
                          "UNKNOWN", None, float(d[2]), "PASS" if ok else "FAIL", ok, used)


def insertion_direction_check(mesh: Any, direction: Any, *, eps: float, max_undercut_fraction: float,
                              jaw: Any = None, region_faces: Any = None, footprint: Any = None,
                              backend: str = "auto") -> InsertionCheck:
    """Hiệu lực hướng lắp = kiểm dấu z theo hàm (BSR, :func:`insertion_direction_sign_check`) VÀ tỉ lệ diện tích undercut
    (ImplantVN, bổ sung).

    Vùng phủ: ``region_faces`` (chỉ số hoặc mask bool) HOẶC ``footprint`` (``guide_body.FootprintSpec``). ``max_undercut_fraction``
    in [0, 1] bắt buộc. Kết luận (fail closed): dấu FAIL -> FAIL; dấu UNKNOWN (``jaw=None``) -> UNKNOWN, ``passed`` False;
    dấu PASS -> PASS <=> fraction <= ngưỡng. Vùng rỗng -> lỗi. Biến thể chỉ-tỉ-lệ cũ:
    :func:`insertion_direction_check_ratio_only`.
    """
    d, ua, tot, fr, mx, n, used = _ratio_part(mesh, direction, eps, max_undercut_fraction, region_faces, footprint,
                                              backend)
    sg = insertion_direction_sign_check(d, jaw)
    ratio_ok = bool(fr <= mx)
    if sg.status == "FAIL":
        status = "FAIL"
    elif sg.status == "UNKNOWN":
        status = "UNKNOWN"
    else:
        status = "PASS" if ratio_ok else "FAIL"
    return InsertionCheck(ua, tot, fr, mx, ratio_ok, n, (float(d[0]), float(d[1]), float(d[2])),
                          sg.status, sg.jaw, sg.z_component, status, status == "PASS", used)


@dataclass(frozen=True)
class DirectionSearchResult:
    direction: Tuple[float, float, float]
    fraction: float
    tilt_deg: float
    candidates: Tuple[Tuple[Tuple[float, float, float], float, float], ...]   # (hướng, tỉ lệ, góc nghiêng)


def search_insertion_direction(mesh: Any, center_direction: Any, *, eps: float, max_tilt_deg: float,
                               n_rings: int, n_azimuth: int, region_faces: Any = None,
                               footprint: Any = None, backend: str = "auto") -> DirectionSearchResult:
    """(Tùy chọn, mặc định KHÔNG gọi) Lưới nón quanh ``center_direction`` (vd. trục trung bình các implant):
    tâm + ``n_rings`` vòng nghiêng k*max/n_rings, mỗi vòng ``n_azimuth`` hướng. Chọn tỉ lệ undercut nhỏ nhất;
    hòa (<= 1e-12 tương đối) -> nghiêng nhỏ hơn. Tìm trên lưới rời rạc, KHÔNG bảo đảm tối ưu toàn cục."""
    V, F = _mesh(mesh)
    c = _unit(center_direction, "center_direction")
    e = _pos(eps, "eps")
    mt = _pos(max_tilt_deg, "max_tilt_deg", allow_zero=True)
    if mt > 90.0:
        raise InsertionError("max_tilt_deg trong [0, 90]")
    for nm, v in (("n_rings", n_rings), ("n_azimuth", n_azimuth)):
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or v < 1:
            raise InsertionError(f"{nm}: số nguyên >= 1")
    _check_closed_outward(V, F)
    mask = _mask(V, F, region_faces, footprint)
    u, v = _frame(c)
    cand: List[Tuple[np.ndarray, float]] = [(c, 0.0)]
    for k in range(1, int(n_rings) + 1):
        th = math.radians(mt) * k / n_rings
        for j in range(int(n_azimuth)):
            ph = 2.0 * math.pi * j / n_azimuth
            dd = math.cos(th) * c + math.sin(th) * (math.cos(ph) * u + math.sin(ph) * v)
            cand.append((dd / np.linalg.norm(dd), math.degrees(th)))
    rows = []
    vloc = _VtkLocator(V, F) if _resolve_backend(backend) == "vtk" else None   # dựng locator MỘT lần cho mọi hướng
    for dd, tilt in cand:
        ua, tot, _ = _face_undercut_area(V, F, dd, e, mask, backend, vloc)
        rows.append(((float(dd[0]), float(dd[1]), float(dd[2])), ua / tot, tilt))
    best = min(rows, key=lambda r: (round(r[1], 12), r[2]))
    return DirectionSearchResult(best[0], best[1], best[2], tuple(rows))
