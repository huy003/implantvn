"""K9 - xử lý mesh tam giác (IOS răng, mão ảo, mesh phẫu thuật): chẩn đoán, làm sạch, làm mịn, vá lỗ.

Chỉ dùng numpy + scipy.sparse. Tọa độ giữ nguyên đơn vị đầu vào (kỳ vọng mm); không tự đổi đơn vị.
Fail closed: đầu vào lỗi (NaN, chỉ số ngoài phạm vi, F không phải tam giác, tham số thiếu/không hợp lệ)
-> ``MeshOpsError`` (con của ``ivn.mesh_qc.MeshError``). Không hàm nào trả 0 / "ổn" khi không tính được.

KHÔNG có ngưỡng lâm sàng mặc định. Mọi tham số có ảnh hưởng hình học (``iterations``, ``lam``, ``mu``,
``min_faces`` / ``min_area_mm2``, ``max_boundary_edges``) là tham số bắt buộc của người gọi. Các hàm làm
thay đổi hình học (``taubin_smooth``, ``fill_small_holes``) luôn trả số đo mức thay đổi để người gọi
quyết định có dùng kết quả cho phép đo hay không; mặt do vá lỗ được đánh dấu để KHÔNG dùng làm dữ liệu đo.

Căn cứ khoa học (thiết kế độc lập, không sao chép mã nào):
- Taubin G., "A signal processing approach to fair surface design", SIGGRAPH 1995,
  https://doi.org/10.1145/218380.218473 : bước co (lam>0) rồi bước nở (mu<-lam), điều kiện 0<lam<-mu,
  tần số thông dải kpb = 1/lam + 1/mu > 0.
- Desbrun M., Meyer M., Schroder P., Barr A., "Implicit fairing of irregular meshes using diffusion and
  curvature flow", SIGGRAPH 1999, https://doi.org/10.1145/311535.311576 : Laplacian cotangent.
- Meyer M., Desbrun M., Schroder P., Barr A., "Discrete differential-geometry operators for triangulated
  2-manifolds", 2003, https://doi.org/10.1007/978-3-662-05105-4_2 (công thức trọng số cotangent).
- Liepa P., "Filling holes in meshes", Eurographics SGP 2003, https://doi.org/10.2312/SGP/SGP03/200-205 :
  tam giác hóa vòng biên bằng quy hoạch động (ở đây: tổng diện tích nhỏ nhất, không thêm đỉnh).
- Euler-Poincare: chi = V - E + F = 2 - 2g cho mặt kín định hướng được liên thông (genus g).
- Thể tích có dấu của mesh kín: V = (1/6) sum dot(a, cross(b, c)) (định lý phân kỳ, Zhang & Chen 2001,
  https://doi.org/10.1109/ICIP.2001.958278).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from ivn.mesh_qc import MeshError

__all__ = [
    "MeshOpsError",
    "BoundaryLoop",
    "TopologyReport",
    "ComponentRemovalResult",
    "SmoothResult",
    "HoleFillResult",
    "mesh_topology_report",
    "component_face_report",
    "remove_small_components",
    "taubin_smooth",
    "fill_small_holes",
    "BrushRegion",
    "brush_region",
    "local_brush_deform",
]

# Giới hạn thuật toán (không phải ngưỡng lâm sàng): quy hoạch động tam giác hóa O(n^3) theo độ dài vòng.
_HOLE_DP_MAX_EDGES = 256

# Relative roundoff budget for cross products after rotation, centering and
# projection. Multiply by local squared lengths, never by a fixed mm² cutoff.
_CROSS_ROUNDOFF = 64 * np.finfo(np.float64).eps


class MeshOpsError(MeshError):
    """Đầu vào/tham số không hợp lệ hoặc phép xử lý không thể thực hiện an toàn."""


# --------------------------------------------------------------------------------------------------
# Kiểm tra đầu vào
# --------------------------------------------------------------------------------------------------
def _check_mesh(V: Any, F: Any, *, allow_empty_faces: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    raw_v = np.asarray(V)
    if raw_v.dtype.kind not in "fiu":
        raise MeshOpsError("V phải có kiểu số thực hoặc nguyên")
    try:
        v = np.asarray(raw_v, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise MeshOpsError(f"V không chuyển được sang số thực: {exc}") from exc
    if v.ndim != 2 or v.shape[1] != 3:
        raise MeshOpsError(f"V phải có shape (N, 3), nhận {v.shape}")
    if len(v) == 0:
        raise MeshOpsError("V rỗng")
    if not np.all(np.isfinite(v)):
        raise MeshOpsError("V chứa NaN hoặc vô cực")
    f = np.asarray(F)
    if allow_empty_faces and f.shape in ((0,), (0, 3)):
        return v, np.empty((0, 3), dtype=np.int64)
    if f.ndim != 2 or f.shape[1] != 3:
        raise MeshOpsError(f"F phải là mặt tam giác, shape (M, 3), nhận {f.shape}")
    if len(f) == 0:
        raise MeshOpsError("F rỗng: không có tam giác")
    if f.dtype == bool or not np.issubdtype(f.dtype, np.integer):
        raise MeshOpsError(f"F phải có kiểu số nguyên, nhận dtype={f.dtype}")
    f = f.astype(np.int64, copy=False)
    if int(f.min()) < 0 or int(f.max()) >= len(v):
        raise MeshOpsError(f"Chỉ số đỉnh trong F nằm ngoài [0, {len(v) - 1}]")
    return v, f


def _require_pos_int(name: str, value: Any, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise MeshOpsError(f"{name} phải là số nguyên, nhận {value!r}")
    if int(value) < minimum:
        raise MeshOpsError(f"{name} phải >= {minimum}, nhận {value}")
    return int(value)


def _require_pos_float(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise MeshOpsError(f"{name} phải là số thực, nhận {value!r}")
    x = float(value)
    if not np.isfinite(x) or x <= 0.0:
        raise MeshOpsError(f"{name} phải hữu hạn và > 0, nhận {value!r}")
    return x


# --------------------------------------------------------------------------------------------------
# Bảng cạnh dùng chung
# --------------------------------------------------------------------------------------------------
@dataclass
class _EdgeTable:
    """Bảng nửa-cạnh của các mặt hợp lệ. Nửa-cạnh h = 3*f + k đi từ F[f,k] tới F[f,(k+1)%3]."""

    n_faces: int
    a: np.ndarray  # đỉnh đầu mỗi nửa-cạnh (3n,)
    b: np.ndarray  # đỉnh cuối
    order: np.ndarray  # chỉ số nửa-cạnh sắp theo khóa cạnh vô hướng
    sorted_key: np.ndarray
    group_start: np.ndarray  # vị trí bắt đầu mỗi cạnh duy nhất trong `order`
    group_count: np.ndarray  # số mặt chung mỗi cạnh duy nhất
    half_count: np.ndarray = field(default=None)  # số mặt chung của cạnh chứa nửa-cạnh h

    @property
    def n_edges(self) -> int:
        return int(len(self.group_start))

    def unique_edges(self) -> np.ndarray:
        h = self.order[self.group_start]
        return np.stack([np.minimum(self.a[h], self.b[h]), np.maximum(self.a[h], self.b[h])], axis=1)


def _build_edge_table(F: np.ndarray, n_vertices: int) -> _EdgeTable:
    n = len(F)
    a = F.reshape(-1)
    b = np.roll(F, -1, axis=1).reshape(-1)
    key = np.minimum(a, b) * np.int64(n_vertices) + np.maximum(a, b)
    order = np.argsort(key, kind="stable")
    ks = key[order]
    new = np.ones(len(ks), dtype=bool)
    new[1:] = ks[1:] != ks[:-1]
    starts = np.flatnonzero(new)
    counts = np.diff(np.append(starts, len(ks)))
    half_count = np.empty(len(ks), dtype=np.int64)
    half_count[order] = np.repeat(counts, counts)
    return _EdgeTable(n, a, b, order, ks, starts, counts, half_count)


def _face_labels(et: _EdgeTable) -> Tuple[int, np.ndarray]:
    """Thành phần liên thông theo mặt (hai mặt nối nhau khi chung một cạnh)."""
    same = et.sorted_key[1:] == et.sorted_key[:-1]
    h1 = et.order[:-1][same]
    h2 = et.order[1:][same]
    f1 = h1 // 3
    f2 = h2 // 3
    g = sparse.coo_matrix((np.ones(len(f1), dtype=np.int8), (f1, f2)), shape=(et.n_faces, et.n_faces))
    n, lab = connected_components(g, directed=False)
    return int(n), lab.astype(np.int64)


def component_face_report(vertices, faces, *, protected=None) -> Dict[str, Any]:
    """Compare EXE!140b585d0 by edge-connected face counts, never discard faces.

    Report all ties and all components incident to a protected vertex. The
    observed integer cutoff is diagnostic only. It cannot establish thickness
    or distinguish a sleeve from an island.
    """
    v, f = _check_mesh(vertices, faces)
    if np.any(_face_areas(v, f) <= 0):
        raise MeshOpsError("Thành phần chứa mặt suy biến")
    mask = np.zeros(len(v), dtype=bool) if protected is None else np.asarray(protected)
    if mask.shape != (len(v),) or mask.dtype.kind != "b":
        raise MeshOpsError("Cần mặt nạ bool bảo vệ từng đỉnh")
    n, labels = _face_labels(_build_edge_table(f, len(v)))
    sizes = np.bincount(labels, minlength=n)
    cutoff = int(np.float32(len(f)) * np.float32(0.5))
    return dict(n_components=n, face_counts=sizes.tolist(),
                largest_ids=np.flatnonzero(sizes == sizes.max()).tolist(),
                protected_ids=np.unique(labels[mask[f].any(axis=1)]).tolist(),
                bsr_cutoff_faces=cutoff, below_cutoff_ids=np.flatnonzero(sizes < cutoff).tolist(),
                removed_by_face_count=0)


def _pinch_vertices(F: np.ndarray, et: _EdgeTable, n_vertices: int) -> np.ndarray:
    """Đỉnh mà vành mặt quanh nó rời thành >1 quạt (đỉnh thắt/non-manifold)."""
    n = et.n_faces
    same = et.sorted_key[1:] == et.sorted_key[:-1]
    h1 = et.order[:-1][same]
    h2 = et.order[1:][same]
    s1, s2 = h1, h2
    e1 = 3 * (h1 // 3) + ((h1 % 3) + 1) % 3
    e2 = 3 * (h2 // 3) + ((h2 % 3) + 1) % 3
    aligned = et.a[h1] == et.a[h2]
    u = np.where(aligned, s2, e2)  # nối s1 với u
    w = np.where(aligned, e2, s2)  # nối e1 với w
    rows = np.concatenate([s1, e1])
    cols = np.concatenate([u, w])
    g = sparse.coo_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(3 * n, 3 * n))
    ncomp, lab = connected_components(g, directed=False)
    vert = F.reshape(-1)
    pair = np.unique(vert * np.int64(ncomp) + lab)
    fans = np.bincount(pair // np.int64(ncomp), minlength=n_vertices)
    return fans > 1


def _has_pinch(f: np.ndarray, nv: int) -> bool:
    """For closed-mesh gates after checking edge incidence and index ranges."""
    return bool(_pinch_vertices(f, _build_edge_table(f, nv), nv).any())


@dataclass(frozen=True)
class BrushRegion:
    """Original mesh IDs, including the rim of the selected vertex set."""

    vertex_ids: np.ndarray
    boundary_ids: np.ndarray
    weights: np.ndarray


def _brush_vector(value: Any, name: str) -> np.ndarray:
    a = np.asarray(value)
    if a.shape != (3,) or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise MeshOpsError(f"{name} must be a finite 3-vector")
    return a.astype(float)


def brush_region(V, F, *, face_id: int, center_lps, radius_mm: float, view_direction_lps) -> BrushRegion:
    """EXE!1402f15f0. BFS over shared half-edges from the picked front face.

    The view vector points from eye to surface. A fold or a second sheet
    cannot seed another flood merely by being close in Euclidean space.
    """
    v, f = _check_mesh(V, F)
    seed = _require_pos_int("face_id", face_id, minimum=0)
    center = _brush_vector(center_lps, "center_lps")
    view = _brush_vector(view_direction_lps, "view_direction_lps")
    radius = _require_pos_float("radius_mm", radius_mm)
    if seed >= len(f) or not np.any(view):
        raise MeshOpsError("invalid pick or zero viewing direction")
    delta = (v - center) / radius
    t = np.einsum("ij,ij->i", delta, delta)
    # Keep the full one-ring of every possible hit. Remote defects in an
    # open IOS scan cannot invalidate a separate, manifold picked patch.
    nearby = np.flatnonzero((t < 1)[f].any(axis=1))
    local = np.searchsorted(nearby, seed)
    if local == len(nearby) or nearby[local] != seed:
        return BrushRegion(np.empty(0, int), np.empty(0, int), np.empty(0, float))
    seed = int(local)
    f = f[nearby]
    et = _build_edge_table(f, len(v))
    first = et.order[et.group_start[et.group_count == 2]]
    second = et.order[et.group_start[et.group_count == 2] + 1]
    opposite = np.full(3 * len(f), -1, dtype=np.int64)
    opposite[first], opposite[second] = second, first
    inside = np.zeros(len(v), dtype=bool)
    seen = {seed}
    queue = deque([seed])
    while queue:
        face = queue.popleft()
        ids = f[face]
        a, b, c = v[ids]
        normal = np.cross(b - a, c - a)
        if not np.any(normal):
            raise MeshOpsError("degenerate brush face")
        if normal @ view > 0:
            continue
        inside[ids[t[ids] < 1]] = True
        for h in range(3 * face, 3 * face + 3):
            neighbor = int(opposite[h] // 3)
            if neighbor >= 0 and neighbor not in seen and (inside[et.a[h]] or inside[et.b[h]]):
                seen.add(neighbor)
                queue.append(neighbor)
    touches = inside[et.a] | inside[et.b]
    if np.any(touches & (et.half_count > 2)) or np.any(inside & _pinch_vertices(f, et, len(v))):
        raise MeshOpsError("ambiguous non-manifold brush patch")
    if np.any(touches[first] & (et.a[first] == et.a[second])):
        raise MeshOpsError("inconsistent face winding")
    rim = (inside[et.a] != inside[et.b]) | (et.half_count == 1)
    boundary = np.unique(np.r_[et.a[rim], et.b[rim]])
    ids = np.flatnonzero(inside)
    return BrushRegion(ids, boundary[inside[boundary]], np.cos((np.pi / 2) * t[ids]) ** 2)


def _separated_projection(points, first, second, common):
    """Prove separation outside the shared simplex in a coordinate plane.

    Near-parallel triangles can produce an ill-conditioned line of intersection.
    Compute signs exactly for the few narrow-phase candidates. Only shared
    vertex IDs may lie on the separating line. By convexity, any contact
    must then belong to their convex hull, even for non-coplanar triangles.
    """
    for tri, other in ((first, second), (second, first)):
        for i in range(3):
            p, q, tip = points[tri[i]], points[tri[i - 2]], points[tri[i - 1]]
            for x, y in ((0, 1), (1, 2), (2, 0)):
                def side(t):
                    return (q[x] - p[x]) * (t[y] - p[y]) - (q[y] - p[y]) * (t[x] - p[x])

                sign = side(tip)
                if sign and all(side(points[k]) == 0 if k in common else sign * side(points[k]) < 0
                                for k in other):
                    return True
    return False


def _brush_intersection_count(vertices, faces, *, query=None) -> int:
    """Recheck apparent overlaps using exact signs and input precision."""
    from fractions import Fraction
    from ivn.mesh_selfint import self_intersections

    count, _, pairs = self_intersections(vertices, faces, query=query, check_patch=True, return_pairs=True)
    if not count:
        return 0

    def same_side(a, b, c, d, ulp):
        normal = np.cross(a, b)
        dc, dd = normal @ c, normal @ d
        if dc * dd <= 0:
            return False
        # Rigid motion can round both tips of a coplanar overlap to
        # the same side. Account for one ulp per edge coordinate in
        # each of the three first-order terms of the triple product.
        def resolved(tip, distance):
            sensitivity = abs(normal) + abs(np.cross(b, tip)) + abs(np.cross(tip, a))
            return abs(distance) > sensitivity @ ulp

        return resolved(c, dc) and resolved(d, dd)

    # Nearly coplanar faces may overlap in projection. If the two remaining
    # vertices lie strictly on one side of the other plane, convexity proves
    # the common vertex is the only contact. Convert before subtracting.
    v, f = np.asarray(vertices, dtype=float), np.asarray(faces)
    for i, j in pairs:
        common = set(f[i]).intersection(f[j])
        ids = (*f[i], *f[j])
        points = {k: np.array([Fraction(float(x)) for x in v[k]]) for k in ids}
        if len(common) == 1:
            origin = next(iter(common))
            a, b, c, d = (points[k] - points[origin] for k in ids if k != origin)
            ulp = np.spacing(np.max(np.abs(v[list(ids)]), axis=0))
            if same_side(a, b, c, d, ulp) or same_side(c, d, a, b, ulp):
                count -= 1
                continue
        if _separated_projection(points, f[i], f[j], common):
            count -= 1
    return count


def local_brush_deform(V, F, *, displacement_mm: float, locked_ids=(), **pick) -> Tuple[np.ndarray, BrushRegion]:
    """SP!1406c6b20 preview. Explicit signed mm replace the unknown UI scale.

    Recompute selection from this mesh. A stale ID list cannot expand the
    editable region. For guide bodies use guide_hug.preview_guide_brush.
    """
    v, f = _check_mesh(V, F)
    region = brush_region(v, f, **pick)
    if isinstance(displacement_mm, (bool, np.bool_)) or not isinstance(
        displacement_mm, (int, float, np.integer, np.floating)
    ) or not np.isfinite(displacement_mm):
        raise MeshOpsError("displacement_mm must be finite")
    if any(isinstance(i, (bool, np.bool_)) for i in np.asarray(locked_ids, dtype=object).flat):
        raise MeshOpsError("invalid locked vertex IDs")
    locked = np.asarray(locked_ids)
    if locked.ndim != 1 or (locked.size and (locked.dtype.kind not in "iu"
                                           or locked.min() < 0 or locked.max() >= len(v))):
        raise MeshOpsError("invalid locked vertex IDs")
    movable = ~np.isin(region.vertex_ids, locked)
    ids, w = region.vertex_ids[movable], region.weights[movable]
    if not len(ids):
        raise MeshOpsError("empty front-facing region")
    affected = np.isin(f, ids).any(axis=1)
    faces = f[affected]
    a, b, c = v[faces].transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    vn = np.zeros_like(v)
    for col in faces.T:
        np.add.at(vn, col, normals)
    lengths = np.linalg.norm(vn[ids], axis=1)
    if np.any(lengths == 0):
        raise MeshOpsError("undefined vertex normal")
    common = (w / lengths) @ vn[ids]
    length = np.linalg.norm(common)
    if not np.isfinite(length) or length <= _CROSS_ROUNDOFF * w.sum():
        raise MeshOpsError("ambiguous brush direction")
    trial = v.copy()
    trial[ids] += displacement_mm * w[:, None] * (common / length)
    a, b, c = trial[faces].transpose(1, 0, 2)
    if not np.isfinite(trial).all() or np.any(np.einsum("ij,ij->i", normals, np.cross(b-a, c-a)) <= 0):
        raise MeshOpsError("folded or degenerate brush patch")
    if _brush_intersection_count(trial, f, query=np.flatnonzero(affected)):
        raise MeshOpsError("brush patch self-intersects")
    return trial, region


# --------------------------------------------------------------------------------------------------
# 1. Báo cáo topology
# --------------------------------------------------------------------------------------------------
@dataclass
class BoundaryLoop:
    """Vòng biên theo chiều nửa-cạnh của mặt hiện có (mặt kề ở bên trái khi đi theo vòng)."""

    vertices: np.ndarray  # chỉ số đỉnh theo thứ tự đi
    n_edges: int
    perimeter: float  # tổng độ dài cạnh (đơn vị của V)
    closed: bool  # chuỗi quay lại điểm đầu
    simple: bool  # không đỉnh lặp, không đỉnh thắt -> an toàn để vá

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_edges": self.n_edges,
            "perimeter": self.perimeter,
            "closed": self.closed,
            "simple": self.simple,
        }


@dataclass
class TopologyReport:
    n_vertices: int
    n_faces: int
    n_referenced_vertices: int
    n_unreferenced_vertices: int
    n_duplicate_vertices: int  # số đỉnh trùng tọa độ chính xác với một đỉnh có chỉ số nhỏ hơn
    n_index_degenerate_faces: int  # mặt lặp chỉ số đỉnh (bị loại khỏi phân tích cạnh)
    n_zero_area_faces: int  # mặt (chỉ số phân biệt) có diện tích <= area_tol_mm2
    n_edges: int
    n_boundary_edges: int
    n_nonmanifold_edges: int  # cạnh có > 2 mặt
    n_inconsistent_edges: int  # cạnh 2 mặt nhưng hai mặt đi cùng chiều (định hướng mâu thuẫn)
    n_pinch_vertices: int  # nhiều quạt mặt rời nhau tại cùng một đỉnh
    n_nonmanifold_vertices: int  # đỉnh thắt hoặc nằm trên cạnh non-manifold
    n_components: int  # theo mặt chung cạnh
    component_face_counts: np.ndarray
    component_areas: np.ndarray
    boundary_loops: List[BoundaryLoop]
    surface_area: float
    euler_characteristic: int  # V_ref - E + F_hợp_lệ
    genus: Optional[int]  # chỉ khi kín, manifold, định hướng nhất quán; tổng genus các thành phần
    is_watertight: bool  # mọi cạnh đúng 2 mặt
    is_oriented: bool  # không cạnh nào định hướng mâu thuẫn
    is_closed_manifold: bool  # watertight + không đỉnh thắt + định hướng nhất quán
    signed_volume: Optional[float]  # chỉ khi watertight và định hướng nhất quán; đơn vị^3

    def to_dict(self) -> Dict[str, Any]:
        d = {k: v for k, v in self.__dict__.items() if not isinstance(v, (np.ndarray, list))}
        d["component_face_counts"] = [int(x) for x in self.component_face_counts]
        d["component_areas"] = [float(x) for x in self.component_areas]
        d["boundary_loops"] = [lp.to_dict() for lp in self.boundary_loops]
        return d


def _unit_face_normals(v: np.ndarray, f: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Scale-safe unit face normals and non-degenerate mask (immune to norm under/overflow)."""
    with np.errstate(over="ignore", invalid="ignore"):
        e1 = v[f[:, 1]] - v[f[:, 0]]
        e2 = v[f[:, 2]] - v[f[:, 0]]
        if not (np.all(np.isfinite(e1)) and np.all(np.isfinite(e2))):
            raise MeshOpsError("Cạnh tam giác tràn giới hạn float64 (không hữu hạn)")
        s = np.maximum(np.abs(e1).max(axis=1), np.abs(e2).max(axis=1))
        nz_s = s > 0.0
        e1_s = np.zeros_like(e1)
        e2_s = np.zeros_like(e2)
        e1_s[nz_s] = e1[nz_s] / s[nz_s, None]
        e2_s[nz_s] = e2[nz_s] / s[nz_s, None]
        cross = np.cross(e1_s, e2_s)
        ln = np.linalg.norm(cross, axis=1)
    if not (np.all(np.isfinite(cross)) and np.all(np.isfinite(ln))):
        raise MeshOpsError("Diện tích/pháp tuyến tràn giới hạn float64")
    nondeg = ln > 0.0
    nrm = np.zeros_like(cross)
    nrm[nondeg] = cross[nondeg] / ln[nondeg, None]
    return nrm, nondeg


def _face_areas(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore", invalid="ignore"):
        e1 = V[F[:, 1]] - V[F[:, 0]]
        e2 = V[F[:, 2]] - V[F[:, 0]]
        if not (np.all(np.isfinite(e1)) and np.all(np.isfinite(e2))):
            raise MeshOpsError("Cạnh tam giác tràn giới hạn float64 (không hữu hạn)")
        scale = float(max(np.abs(e1).max(initial=0.0), np.abs(e2).max(initial=0.0)))
        if scale == 0.0:
            return np.zeros(len(F), dtype=np.float64)
        if scale > 1e140 or scale < 1e-140:
            e1_s = e1 / scale
            e2_s = e2 / scale
            areas = 0.5 * np.linalg.norm(np.cross(e1_s, e2_s), axis=1) * (scale * scale)
        else:
            areas = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)
    if not np.all(np.isfinite(areas)):
        raise MeshOpsError("Diện tích mặt tràn giới hạn float64 (không hữu hạn)")
    return areas


def _signed_volume(V: np.ndarray, F: np.ndarray) -> float:
    with np.errstate(over="ignore", invalid="ignore"):
        ref_v = V[np.unique(F)]
        scale = float(np.abs(ref_v).max(initial=0.0))
        if scale == 0.0:
            return 0.0
        if scale > 1e90 or scale < 1e-90:
            vs = ref_v / scale
            c0 = vs.mean(axis=0, dtype=np.float64)
            c = c0 + (vs - c0).mean(axis=0, dtype=np.float64)
            p0 = (V[F[:, 0]] / scale) - c
            p1 = (V[F[:, 1]] / scale) - c
            p2 = (V[F[:, 2]] / scale) - c
            terms = np.einsum("ij,ij->i", p0, np.cross(p1, p2))
            if not np.all(np.isfinite(terms)):
                raise MeshOpsError("Thể tích có dấu tràn giới hạn float64 (không hữu hạn)")
            vol_u = math.fsum(float(t) for t in terms) / 6.0
            vol = vol_u * (scale ** 3)
        else:
            c0 = ref_v.mean(axis=0, dtype=np.float64)
            c = c0 + (ref_v - c0).mean(axis=0, dtype=np.float64)  # dời gốc bù 2 bước giảm sai số 1000 mm
            p0, p1, p2 = V[F[:, 0]] - c, V[F[:, 1]] - c, V[F[:, 2]] - c
            terms = np.einsum("ij,ij->i", p0, np.cross(p1, p2))
            if not np.all(np.isfinite(terms)):
                raise MeshOpsError("Thể tích có dấu tràn giới hạn float64 (không hữu hạn)")
            vol = math.fsum(float(t) for t in terms) / 6.0
    if not math.isfinite(vol):
        raise MeshOpsError("Thể tích có dấu tràn giới hạn float64 (không hữu hạn)")
    return vol


def _trace_boundary_loops(V: np.ndarray, et: _EdgeTable) -> List[BoundaryLoop]:
    bh = np.flatnonzero(et.half_count == 1)
    if len(bh) == 0:
        return []
    starts = et.a[bh].tolist()
    ends = et.b[bh].tolist()
    out_edges: Dict[int, List[int]] = {}
    for s, e in zip(starts, ends):
        out_edges.setdefault(s, []).append(e)
    pinched = {s for s, lst in out_edges.items() if len(lst) > 1}
    loops: List[BoundaryLoop] = []
    while out_edges:
        s0 = next(iter(out_edges))
        verts = [s0]
        cur = s0
        closed = False
        while True:
            lst = out_edges.get(cur)
            if not lst:
                break
            nxt = lst.pop()
            if not lst:
                del out_edges[cur]
            if nxt == s0:
                closed = True
                break
            verts.append(nxt)
            cur = nxt
        arr = np.asarray(verts, dtype=np.int64)
        n_e = len(arr) if closed else len(arr) - 1
        ring = np.concatenate([arr, arr[:1]]) if closed else arr
        per = float(np.linalg.norm(np.diff(V[ring], axis=0), axis=1).sum()) if len(ring) > 1 else 0.0
        simple = closed and len(set(verts)) == len(verts) and not any(v in pinched for v in verts)
        loops.append(BoundaryLoop(arr, int(n_e), per, closed, simple))
    return loops


def mesh_topology_report(V: Any, F: Any, *, area_tol_mm2: float = 0.0) -> TopologyReport:
    """Chẩn đoán topology/hình học cơ bản của mesh tam giác.

    ``area_tol_mm2``: mặt có diện tích <= giá trị này bị đếm là suy biến (mặc định 0 = diện tích đúng bằng 0;
    đây là dung sai số học, không phải ngưỡng lâm sàng). Mặt lặp chỉ số đỉnh được đếm riêng và bị
    loại khỏi phân tích cạnh/thành phần/Euler.
    """
    v, f = _check_mesh(V, F)
    if (
        isinstance(area_tol_mm2, (bool, np.bool_))
        or not isinstance(area_tol_mm2, (int, float, np.integer, np.floating))
    ):
        raise MeshOpsError(f"area_tol_mm2 phải là số thực hữu hạn >= 0, nhận {area_tol_mm2!r}")
    area_tol_f = float(area_tol_mm2)
    if not np.isfinite(area_tol_f) or area_tol_f < 0.0:
        raise MeshOpsError("area_tol_mm2 phải hữu hạn và >= 0")
    nv = len(v)
    idx_deg = (f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]) | (f[:, 0] == f[:, 2])
    n_idx_deg = int(idx_deg.sum())
    fv = f[~idx_deg]
    n_unref = nv - len(np.unique(f))
    n_dup = nv - len(np.unique(v, axis=0))
    if len(fv) == 0:
        raise MeshOpsError("Mọi mặt đều suy biến theo chỉ số; không có tam giác hợp lệ")

    areas = _face_areas(v, fv)
    n_zero = int((areas <= area_tol_f).sum())
    et = _build_edge_table(fv, nv)
    gc = et.group_count
    n_boundary = int((gc == 1).sum())
    nm_edge = gc > 2
    n_nm_edges = int(nm_edge.sum())

    # Định hướng mâu thuẫn: cạnh đúng 2 mặt mà hai nửa-cạnh cùng hướng.
    two = np.flatnonzero(gc == 2)
    if len(two):
        h1 = et.order[et.group_start[two]]
        h2 = et.order[et.group_start[two] + 1]
        n_incons = int((et.a[h1] == et.a[h2]).sum())
    else:
        n_incons = 0

    pinch = _pinch_vertices(fv, et, nv)
    nm_vert_mask = pinch.copy()
    if n_nm_edges:
        hs = et.order[et.group_start[nm_edge]]
        nm_vert_mask[et.a[hs]] = True
        nm_vert_mask[et.b[hs]] = True
    n_nm_verts = int(nm_vert_mask.sum())

    ncomp, lab = _face_labels(et)
    comp_faces = np.bincount(lab, minlength=ncomp)
    comp_area = np.bincount(lab, weights=areas, minlength=ncomp)
    surface_area = float(areas.sum())
    if not (math.isfinite(surface_area) and np.all(np.isfinite(comp_area))):
        raise MeshOpsError("Tổng diện tích bề mặt tràn giới hạn float64 (không hữu hạn)")

    loops = _trace_boundary_loops(v, et)
    if not all(math.isfinite(lp.perimeter) for lp in loops):
        raise MeshOpsError("Chu vi biên tràn giới hạn float64 (không hữu hạn)")
    n_ref = len(np.unique(fv))
    n_edges = et.n_edges
    chi = int(n_ref - n_edges + len(fv))
    watertight = n_boundary == 0 and n_nm_edges == 0
    oriented = n_incons == 0
    closed_manifold = watertight and oriented and n_nm_verts == 0
    genus: Optional[int] = None
    if closed_manifold:
        twice = 2 * ncomp - chi
        genus = int(twice // 2) if twice % 2 == 0 else None
    volume = _signed_volume(v, fv) if (watertight and oriented) else None
    if volume is not None and not math.isfinite(volume):
        raise MeshOpsError("Thể tích có dấu không hữu hạn")

    return TopologyReport(
        n_vertices=nv,
        n_faces=len(f),
        n_referenced_vertices=int(n_ref),
        n_unreferenced_vertices=int(n_unref),
        n_duplicate_vertices=int(n_dup),
        n_index_degenerate_faces=n_idx_deg,
        n_zero_area_faces=n_zero,
        n_edges=int(n_edges),
        n_boundary_edges=n_boundary,
        n_nonmanifold_edges=n_nm_edges,
        n_inconsistent_edges=n_incons,
        n_pinch_vertices=int(pinch.sum()),
        n_nonmanifold_vertices=n_nm_verts,
        n_components=ncomp,
        component_face_counts=comp_faces,
        component_areas=comp_area,
        boundary_loops=loops,
        surface_area=surface_area,
        euler_characteristic=chi,
        genus=genus,
        is_watertight=bool(watertight),
        is_oriented=bool(oriented),
        is_closed_manifold=bool(closed_manifold),
        signed_volume=volume,
    )


# --------------------------------------------------------------------------------------------------
# 2. Loại thành phần nhỏ
# --------------------------------------------------------------------------------------------------
@dataclass
class ComponentRemovalResult:
    vertices: np.ndarray
    faces: np.ndarray
    kept_face_indices: np.ndarray  # chỉ số mặt cũ của từng mặt mới
    kept_vertex_indices: np.ndarray  # chỉ số đỉnh cũ của từng đỉnh mới
    vertex_old_to_new: np.ndarray  # -1 nếu đỉnh bị bỏ
    n_components_before: int
    n_components_after: int
    removed_components: List[Dict[str, Any]]  # mỗi mục: n_faces, area, centroid
    n_index_degenerate_faces_dropped: int
    n_unreferenced_vertices_dropped: int
    criteria: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_components_before": self.n_components_before,
            "n_components_after": self.n_components_after,
            "removed_components": self.removed_components,
            "n_faces_removed": int(sum(c["n_faces"] for c in self.removed_components)),
            "n_index_degenerate_faces_dropped": self.n_index_degenerate_faces_dropped,
            "n_unreferenced_vertices_dropped": self.n_unreferenced_vertices_dropped,
            "criteria": dict(self.criteria),
        }


def remove_small_components(
    V: Any,
    F: Any,
    *,
    min_faces: Optional[int] = None,
    min_area_mm2: Optional[float] = None,
) -> ComponentRemovalResult:
    """Bỏ các thành phần liên thông (theo mặt chung cạnh) nhỏ hơn ngưỡng của người gọi.

    Phải truyền ít nhất một trong ``min_faces`` / ``min_area_mm2``. Thành phần được GIỮ khi thỏa mọi tiêu
    chí đã truyền (số mặt >= min_faces VÀ diện tích >= min_area_mm2). Nếu không còn thành phần nào -> raise.
    Mặt lặp chỉ số đỉnh và đỉnh không dùng bị loại và được báo cáo. Hai thành phần chỉ chạm nhau ở một
    đỉnh được coi là hai thành phần.
    """
    if min_faces is None and min_area_mm2 is None:
        raise MeshOpsError("Phải truyền min_faces hoặc min_area_mm2 (không có ngưỡng mặc định)")
    mf = _require_pos_int("min_faces", min_faces) if min_faces is not None else None
    ma = _require_pos_float("min_area_mm2", min_area_mm2) if min_area_mm2 is not None else None
    v, f = _check_mesh(V, F)
    nv = len(v)
    idx_deg = (f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]) | (f[:, 0] == f[:, 2])
    valid_idx = np.flatnonzero(~idx_deg)
    fv = f[valid_idx]
    if len(fv) == 0:
        raise MeshOpsError("Mọi mặt đều suy biến theo chỉ số")
    areas = _face_areas(v, fv)
    et = _build_edge_table(fv, nv)
    ncomp, lab = _face_labels(et)
    cf = np.bincount(lab, minlength=ncomp)
    ca = np.bincount(lab, weights=areas, minlength=ncomp)
    keep_c = np.ones(ncomp, dtype=bool)
    if mf is not None:
        keep_c &= cf >= mf
    if ma is not None:
        keep_c &= ca >= ma
    if not keep_c.any():
        raise MeshOpsError(
            f"Không còn thành phần nào sau khi lọc (min_faces={mf}, min_area_mm2={ma}); "
            f"lớn nhất có {int(cf.max())} mặt, diện tích {float(ca.max()):.6g}"
        )
    keep_f = keep_c[lab]
    kept_face_idx = valid_idx[keep_f]
    f_kept = fv[keep_f]
    used = np.unique(f_kept)
    old_to_new = np.full(nv, -1, dtype=np.int64)
    old_to_new[used] = np.arange(len(used))
    f_new = old_to_new[f_kept]

    removed: List[Dict[str, Any]] = []
    for c in np.flatnonzero(~keep_c):
        sel = fv[lab == c]
        removed.append(
            {
                "n_faces": int(cf[c]),
                "area": float(ca[c]),
                "centroid": [float(x) for x in v[np.unique(sel)].mean(axis=0)],
            }
        )
    referenced_orig = len(np.unique(f))
    return ComponentRemovalResult(
        vertices=v[used],
        faces=f_new,
        kept_face_indices=kept_face_idx,
        kept_vertex_indices=used,
        vertex_old_to_new=old_to_new,
        n_components_before=int(ncomp),
        n_components_after=int(keep_c.sum()),
        removed_components=removed,
        n_index_degenerate_faces_dropped=int(idx_deg.sum()),
        n_unreferenced_vertices_dropped=int(nv - referenced_orig),
        criteria={"min_faces": mf, "min_area_mm2": ma},
    )


# --------------------------------------------------------------------------------------------------
# 3. Làm mịn Taubin
# --------------------------------------------------------------------------------------------------
@dataclass
class SmoothResult:
    vertices: np.ndarray
    iterations: int
    lam: float
    mu: float
    kpb: float  # tần số thông dải 1/lam + 1/mu
    weights: str
    n_fixed_vertices: int
    max_displacement: float  # đơn vị của V (mm): độ dịch đỉnh lớn nhất so với đầu vào
    mean_displacement: float
    rms_displacement: float
    volume_before: Optional[float]  # chỉ khi mesh kín + định hướng nhất quán
    volume_after: Optional[float]
    relative_volume_change: Optional[float]
    area_before: float
    area_after: float
    relative_area_change: float
    notes: str = "Làm mịn làm thay đổi hình học: số đo lấy từ mesh đã làm mịn phải kèm max_displacement."

    def to_dict(self) -> Dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if k != "vertices"}


def _cotangent_weights(v: np.ndarray, f: np.ndarray, clamp_negative: bool) -> sparse.csr_matrix:
    n = len(v)
    rows: List[np.ndarray] = []
    cols: List[np.ndarray] = []
    vals: List[np.ndarray] = []
    for k in range(3):
        i, j, l = f[:, k], f[:, (k + 1) % 3], f[:, (k + 2) % 3]
        e1 = v[j] - v[i]
        e2 = v[l] - v[i]
        cr = np.linalg.norm(np.cross(e1, e2), axis=1)
        if np.any(cr <= 0.0):
            raise MeshOpsError("Trọng số cotangent cần mặt không suy biến; có mặt diện tích 0 (làm sạch trước)")
        cot = np.einsum("ij,ij->i", e1, e2) / cr
        rows += [j, l]
        cols += [l, j]
        vals += [0.5 * cot, 0.5 * cot]
    w = sparse.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsr()
    if clamp_negative:
        w.data = np.maximum(w.data, 0.0)
        w.eliminate_zeros()
    return w


def _uniform_weights(f: np.ndarray, n: int) -> sparse.csr_matrix:
    et = _build_edge_table(f, n)
    e = et.unique_edges()
    r = np.concatenate([e[:, 0], e[:, 1]])
    c = np.concatenate([e[:, 1], e[:, 0]])
    return sparse.coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n)).tocsr()


def taubin_smooth(
    V: Any,
    F: Any,
    *,
    iterations: int,
    lam: float,
    mu: float,
    weights: str = "uniform",
    fix_boundary: bool = False,
    fixed_vertices: Optional[Any] = None,
    clamp_negative_weights: bool = True,
) -> SmoothResult:
    """Làm mịn Taubin (không co): mỗi vòng = bước co ``x += lam*L x`` rồi bước nở ``x += mu*L x``.

    ``L x_i = sum_j w_ij (x_j - x_i) / sum_j w_ij``; ``weights`` = ``"uniform"`` (umbrella, w=1) hoặc
    ``"cotangent"`` (w = (cot a + cot b)/2 tính một lần trên mesh gốc, nên toán tử tuyến tính cố định và
    đáp ứng tần số (1-lam k)(1-mu k) của Taubin đúng chính xác; ``clamp_negative_weights`` cắt w<0 ở tam giác
    tù để toán tử không đổi dấu). Bắt buộc: ``iterations`` (>=1), ``lam``, ``mu`` thỏa 0 < lam < -mu
    (khi đó kpb = 1/lam + 1/mu > 0). Không có mặc định - giá trị trong tài liệu (ví dụ lam~0.5, mu~-0.53)
    chỉ là gợi ý của Taubin, không phải ngưỡng lâm sàng.

    Đỉnh cố định: ``fix_boundary=True`` giữ nguyên đỉnh nằm trên cạnh biên (1 mặt); ``fixed_vertices`` thêm
    chỉ số tùy ý. Đỉnh không thuộc mặt nào không bị đụng. Kết quả báo độ dịch đỉnh (max/mean/rms) và
    thay đổi thể tích/diện tích để người gọi thấy hình học đã đổi bao nhiêu.
    """
    it = _require_pos_int("iterations", iterations)
    for name, val in (("lam", lam), ("mu", mu)):
        if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
            raise MeshOpsError(f"{name} phải là số thực, nhận {val!r}")
        if not np.isfinite(float(val)):
            raise MeshOpsError(f"{name} phải hữu hạn")
    lam_f, mu_f = float(lam), float(mu)
    if not (lam_f > 0.0 and mu_f < 0.0 and lam_f < -mu_f):
        raise MeshOpsError(f"Cần 0 < lam < -mu (Taubin 1995); nhận lam={lam_f}, mu={mu_f}")
    kpb = 1.0 / lam_f + 1.0 / mu_f
    if not kpb > 0.0:
        raise MeshOpsError(f"kpb = 1/lam + 1/mu phải > 0, nhận {kpb}")
    if weights not in ("uniform", "cotangent"):
        raise MeshOpsError("weights phải là 'uniform' hoặc 'cotangent'")

    v, f = _check_mesh(V, F)
    nv = len(v)
    if np.any((f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]) | (f[:, 0] == f[:, 2])):
        raise MeshOpsError("Có mặt lặp chỉ số đỉnh; làm sạch trước khi làm mịn")
    w = _uniform_weights(f, nv) if weights == "uniform" else _cotangent_weights(v, f, bool(clamp_negative_weights))
    deg = np.asarray(w.sum(axis=1)).ravel()
    referenced = np.zeros(nv, dtype=bool)
    referenced[np.unique(f)] = True
    if np.any(referenced & (deg <= 0.0)):
        raise MeshOpsError("Có đỉnh có tổng trọng số <= 0 (cotangent suy biến); dùng weights='uniform' hoặc làm sạch")
    has = deg > 0.0
    inv = np.zeros(nv)
    inv[has] = 1.0 / deg[has]

    fixed = np.zeros(nv, dtype=bool)
    if fix_boundary:
        et = _build_edge_table(f, nv)
        be = et.group_count == 1
        hs = et.order[et.group_start[be]]
        fixed[et.a[hs]] = True
        fixed[et.b[hs]] = True
    if fixed_vertices is not None:
        fv_idx = np.asarray(fixed_vertices)
        if fv_idx.size:
            if fv_idx.dtype == bool or not np.issubdtype(fv_idx.dtype, np.integer):
                raise MeshOpsError("fixed_vertices phải là mảng chỉ số nguyên")
            if int(fv_idx.min()) < 0 or int(fv_idx.max()) >= nv:
                raise MeshOpsError("fixed_vertices có chỉ số ngoài phạm vi")
            fixed[fv_idx] = True
    free = (~fixed) & has

    rep0 = _quick_volume_area(v, f)
    vb = rep0[0]
    closed_comps = _closed_oriented_components(v, f)
    nrm0, nondeg0 = _unit_face_normals(v, f)

    x = v.copy()

    def lap(p: np.ndarray) -> np.ndarray:
        return inv[:, None] * (w @ p) - has[:, None] * p

    for _ in range(it):
        for step in (lam_f, mu_f):
            d = lap(x)
            x[free] += step * d[free]
        if not np.all(np.isfinite(x)):
            raise MeshOpsError("Làm mịn cho kết quả không hữu hạn (toán tử mất ổn định)")
        nrm_cur, nondeg_cur = _unit_face_normals(x, f)
        if np.any(nondeg0 & (~nondeg_cur)):
            raise MeshOpsError("Làm mịn làm sập tam giác thành suy biến (diện tích = 0)")
        if np.any(nondeg0 & (np.einsum("ij,ij->i", nrm0, nrm_cur) <= 0.0)):
            raise MeshOpsError("Làm mịn làm đảo chiều/gấp ngược tam giác (foldover)")
        for fc_comp, vol0_comp in closed_comps:
            v_comp = _signed_volume(x, fc_comp)
            if (
                not math.isfinite(v_comp)
                or (vol0_comp > 0.0 and v_comp <= 0.0)
                or (vol0_comp < 0.0 and v_comp >= 0.0)
            ):
                raise MeshOpsError("Làm mịn làm đảo chiều hoặc sập thể tích thành phần mesh kín")
        if vb is not None and vb != 0.0:
            v_cur = _signed_volume(x, f)
            if not math.isfinite(v_cur) or (vb > 0.0 and v_cur <= 0.0) or (vb < 0.0 and v_cur >= 0.0):
                raise MeshOpsError("Làm mịn làm đảo chiều hoặc sập thể tích mesh kín")

    disp = np.linalg.norm(x - v, axis=1)
    ref = np.flatnonzero(referenced)
    rep1 = _quick_volume_area(x, f)
    va = rep1[0]
    if not (math.isfinite(rep0[1]) and math.isfinite(rep1[1])):
        raise MeshOpsError("Diện tích sau làm mịn không hữu hạn")
    if vb is not None and (
        va is None
        or not math.isfinite(va)
        or (vb > 0.0 and va <= 0.0)
        or (vb < 0.0 and va >= 0.0)
    ):
        raise MeshOpsError("Làm mịn làm đảo chiều hoặc sập thể tích mesh kín")
    rel_vol = (va - vb) / vb if (vb is not None and va is not None and vb != 0.0) else None
    rel_area = (rep1[1] - rep0[1]) / rep0[1] if rep0[1] > 0 else float("nan")
    return SmoothResult(
        vertices=x,
        iterations=it,
        lam=lam_f,
        mu=mu_f,
        kpb=float(kpb),
        weights=weights,
        n_fixed_vertices=int((fixed & referenced).sum()),
        max_displacement=float(disp[ref].max()),
        mean_displacement=float(disp[ref].mean()),
        rms_displacement=float(np.sqrt((disp[ref] ** 2).mean())),
        volume_before=vb,
        volume_after=va,
        relative_volume_change=None if rel_vol is None else float(rel_vol),
        area_before=float(rep0[1]),
        area_after=float(rep1[1]),
        relative_area_change=float(rel_area),
    )


def _closed_oriented_components(v: np.ndarray, f: np.ndarray) -> List[Tuple[np.ndarray, float]]:
    """Trích mọi thành phần liên thông theo cạnh kín, định hướng nhất quán và thể tích có dấu ban đầu."""
    idx_deg = (f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]) | (f[:, 0] == f[:, 2])
    fv = f[~idx_deg]
    if len(fv) < 4:
        return []
    nv = len(v)
    et = _build_edge_table(fv, nv)
    n_comp, labels = _face_labels(et)
    sizes = np.bincount(labels, minlength=n_comp)
    out: List[Tuple[np.ndarray, float]] = []
    for cid in np.flatnonzero(sizes >= 4).tolist():
        fc = fv[labels == int(cid)]
        et_c = _build_edge_table(fc, nv)
        if np.any(et_c.group_count != 2):
            continue
        h1 = et_c.order[et_c.group_start]
        h2 = et_c.order[et_c.group_start + 1]
        if np.any(et_c.a[h1] == et_c.a[h2]):
            continue
        vol0 = _signed_volume(v, fc)
        if vol0 != 0.0:
            out.append((fc, vol0))
    return out


def _quick_volume_area(v: np.ndarray, f: np.ndarray) -> Tuple[Optional[float], float]:
    """(thể tích có dấu nếu mesh kín + định hướng nhất quán else None, diện tích)."""
    et = _build_edge_table(f, len(v))
    area = float(_face_areas(v, f).sum())
    gc = et.group_count
    if np.any(gc != 2):
        return None, area
    two = np.arange(len(gc))
    h1 = et.order[et.group_start[two]]
    h2 = et.order[et.group_start[two] + 1]
    if np.any(et.a[h1] == et.a[h2]):
        return None, area
    return _signed_volume(v, f), area


# --------------------------------------------------------------------------------------------------
# 4. Vá lỗ nhỏ
# --------------------------------------------------------------------------------------------------
@dataclass
class HoleFillResult:
    vertices: np.ndarray  # không đổi (không thêm đỉnh)
    faces: np.ndarray  # mặt gốc rồi tới mặt vá
    new_face_mask: np.ndarray  # True với mặt do vá lỗ sinh ra: KHÔNG dùng làm dữ liệu đo
    new_face_indices: np.ndarray
    filled: List[Dict[str, Any]]  # n_edges, perimeter, n_new_faces, patch_area, loop_vertices
    skipped: List[Dict[str, Any]]  # n_edges, perimeter, reason
    max_boundary_edges: int
    notes: str = "Mặt vá là nội suy hình học, không phải dữ liệu quét: loại khỏi mọi phép đo (new_face_mask)."

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_filled": len(self.filled),
            "n_skipped": len(self.skipped),
            "n_new_faces": int(len(self.new_face_indices)),
            "filled": [{k: v for k, v in d.items() if k != "loop_vertices"} for d in self.filled],
            "skipped": list(self.skipped),
            "max_boundary_edges": self.max_boundary_edges,
            "notes": self.notes,
        }


def _min_area_triangulation(
    pts: np.ndarray, loop: np.ndarray, forbidden: set
) -> Optional[List[Tuple[int, int, int]]]:
    """Quy hoạch động tổng diện tích nhỏ nhất (Barequet-Sharir/Liepa, không thêm đỉnh).

    Trả danh sách (i, j, k) chỉ số vị trí trong vòng, i<k<j, theo hướng đã định hướng cho mặt vá
    (tam giác (i, j, k)). None nếu không có tam giác hóa hợp lệ. ``forbidden`` chứa khóa cạnh vô hướng
    (min,max theo đỉnh toàn cục) đã tồn tại trong mesh -> không được tạo đường chéo trùng cạnh có sẵn.
    """
    n = len(loop)
    inf = np.inf
    cost = np.full((n, n), inf)
    min_area = np.full_like(cost, inf)
    split = np.full((n, n), -1, dtype=np.int64)
    for i in range(n - 1):
        cost[i, i + 1] = 0.0
    for span in range(2, n):
        for i in range(0, n - span):
            j = i + span
            if span < n - 1:  # (i, j) là đường chéo (không phải cạnh vòng i=0,j=n-1)
                a, b = int(loop[i]), int(loop[j])
                if (min(a, b), max(a, b)) in forbidden:
                    continue
            ks = np.arange(i + 1, j)
            u, w = pts[ks] - pts[i], pts[j] - pts[i]
            tri = 0.5 * np.linalg.norm(np.cross(u, w), axis=1)
            scale2 = np.maximum(np.sum(u*u, axis=1), np.sum((u-w)**2, axis=1))
            scale2 = np.maximum(scale2, w @ w)
            tri = np.where(2 * tri > _CROSS_ROUNDOFF * scale2, tri, inf)
            tot = cost[i, ks] + cost[ks, j] + tri
            m = int(np.argmin(tot))
            if np.isfinite(tot[m]):
                # Planar triangulations tie in total area. Avoid slivers by
                # maximizing the smallest triangle among numerical ties.
                weakest = np.minimum(tri, np.minimum(min_area[i, ks], min_area[ks, j]))
                tied = tot <= tot[m] * (1 + _CROSS_ROUNDOFF)
                m = int(np.argmax(np.where(tied, weakest, -1.0)))
                min_area[i, j] = weakest[m]
                cost[i, j] = tot[m]
                split[i, j] = ks[m]
    if not np.isfinite(cost[0, n - 1]):
        return None
    tris: List[Tuple[int, int, int]] = []
    stack = [(0, n - 1)]
    while stack:
        i, j = stack.pop()
        if j - i < 2:
            continue
        k = int(split[i, j])
        tris.append((i, j, k))
        stack.append((i, k))
        stack.append((k, j))
    return tris


def fill_small_holes(V: Any, F: Any, *, max_boundary_edges: int) -> HoleFillResult:
    """Vá các vòng biên có số cạnh <= ``max_boundary_edges`` (bắt buộc; không phải ngưỡng lâm sàng).

    Mỗi vòng đơn giản được tam giác hóa 3D bằng quy hoạch động tổng diện tích nhỏ nhất (Liepa 2003,
    không thêm đỉnh, không làm trơn theo độ cong - phù hợp lỗ nhỏ). Hướng mặt vá nghịch chiều nửa-cạnh
    biên nên mesh kết quả giữ định hướng nhất quán. Vòng không vá được (lớn hơn ngưỡng, đỉnh thắt/lặp,
    mesh định hướng mâu thuẫn, không có tam giác hóa hợp lệ) được giữ nguyên và ghi vào ``skipped`` kèm lý do.
    Mặt vá nằm cuối ``faces`` và được đánh dấu trong ``new_face_mask``.
    """
    from ivn.mesh_selfint import self_intersections

    mb = _require_pos_int("max_boundary_edges", max_boundary_edges, minimum=3)
    if mb > _HOLE_DP_MAX_EDGES:
        raise MeshOpsError(f"max_boundary_edges tối đa {_HOLE_DP_MAX_EDGES} (giới hạn quy hoạch động O(n^3))")
    v, f = _check_mesh(V, F)
    nv = len(v)
    if np.any((f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]) | (f[:, 0] == f[:, 2])):
        raise MeshOpsError("Có mặt lặp chỉ số đỉnh; làm sạch trước khi vá lỗ")
    et = _build_edge_table(f, nv)
    forbidden = {(int(a), int(b)) for a, b in et.unique_edges()}
    loops = _trace_boundary_loops(v, et)
    pinch = _pinch_vertices(f, et, nv)
    filled: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []
    new_faces: List[Tuple[int, int, int]] = []
    inconsistent = False
    if len(et.group_count):
        two = np.flatnonzero(et.group_count == 2)
        if len(two):
            h1 = et.order[et.group_start[two]]
            h2 = et.order[et.group_start[two] + 1]
            inconsistent = bool(np.any(et.a[h1] == et.a[h2]))
    for lp in loops:
        info = {"n_edges": lp.n_edges, "perimeter": lp.perimeter}
        if not lp.closed:
            skipped.append({**info, "reason": "vòng biên không khép kín (định hướng mâu thuẫn hoặc non-manifold)"})
            continue
        if not lp.simple or pinch[lp.vertices].any():
            skipped.append({**info, "reason": "vòng biên có đỉnh lặp/thắt (không xác định duy nhất)"})
            continue
        if inconsistent:
            skipped.append({**info, "reason": "mesh có cạnh định hướng mâu thuẫn; không thể định hướng mặt vá"})
            continue
        if lp.n_edges > mb:
            skipped.append({**info, "reason": f"vòng có {lp.n_edges} cạnh > max_boundary_edges={mb}"})
            continue
        loop = lp.vertices
        tris = _min_area_triangulation(v[loop], loop, forbidden)
        if tris is None:
            skipped.append({**info, "reason": "không có tam giác hóa hợp lệ (đường chéo trùng cạnh có sẵn hoặc suy biến)"})
            continue
        patch = [(int(loop[i]), int(loop[j]), int(loop[k])) for (i, j, k) in tris]
        trial = np.vstack((f, new_faces + patch))
        ids = np.arange(len(trial) - len(patch), len(trial))
        if self_intersections(v, trial, query=ids, check_patch=True)[0]:
            skipped.append({**info, "reason": "mặt vá tự cắt hoặc chồng đồng phẳng"})
            continue
        for a, b, c in patch:
            for p, q in ((a, b), (b, c), (c, a)):
                forbidden.add((min(p, q), max(p, q)))
        pa = float(_face_areas(v, np.asarray(patch, dtype=np.int64)).sum())
        new_faces.extend(patch)
        filled.append({**info, "n_new_faces": len(patch), "patch_area": pa, "loop_vertices": loop.copy()})

    if new_faces:
        nf = np.asarray(new_faces, dtype=np.int64)
        f_out = np.concatenate([f, nf], axis=0)
    else:
        f_out = f.copy()
    mask = np.zeros(len(f_out), dtype=bool)
    mask[len(f):] = True
    return HoleFillResult(
        vertices=v.copy(),
        faces=f_out,
        new_face_mask=mask,
        new_face_indices=np.flatnonzero(mask),
        filled=filled,
        skipped=skipped,
        max_boundary_edges=mb,
    )
