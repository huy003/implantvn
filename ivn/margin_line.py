"""K21 - đường biên hoàn tất (margin line) trên mesh trụ răng / abutment.

Đầu vào: mesh tam giác (đỉnh, mặt), điểm điều khiển do người dùng đặt (>= 1), tham số bắt buộc.
Đầu ra: đường khép kín trên mesh (chuỗi đỉnh), chiều dài, provenance.

Thuần numpy + scipy.sparse (Python 3.9, không GPU, không dependency mới). Fail closed: mesh hở hoặc
không đa tạp ở thành phần chứa điểm điều khiển, điểm điều khiển ngoài mesh, không có đường đi, đường
tự cắt, NaN -> ``MarginLineError`` (con của ``MeshError``); không bao giờ trả đường rỗng/0 thay cho
"không tính được".

KHÔNG có ngưỡng mặc định: bán kính snap, các hệ số c, phạt cạnh đã dùng, ngưỡng subdivision, quy ước
độ cong, chế độ diện tích, mô hình chi phí, khoảng cách tối đa điểm-mặt, trần số mặt đều là tham số bắt buộc
(``MarginParams`` không có giá trị mặc định). Đây là tham số thuật toán, không phải ngưỡng lâm sàng.

Hai mô hình chi phí (cùng giao diện, chọn bằng ``MarginParams.cost_model``):

``"bsr"`` - mô phỏng lại công thức margin line của BlueSkyResearch đã xác minh (mô tả bằng lời/toán học,
  không chép mã): độ cong trung bình Meyer H = 0.5|K| dấu(K.n); trọng số cạnh
  0.5(1/(1+|Ha|) + 1/(1+|Hb|)) + c.|e|; c khác nhau theo số điểm điều khiển (chuỗi >= 3 điểm / cặp 2
  điểm / 1 điểm hoặc nhánh bế tắc); snap điểm điều khiển về đỉnh có |H trung bình 1-ring| lớn nhất trong
  bán kính; phạt x(hệ số) cạnh đã dùng; Dijkstra; subdivision trung điểm cạnh dài hơn ngưỡng.
  KHÁC BSR có chủ ý: diện tích đỉnh dùng Meyer mixed-area ĐÚNG (``area_mode="meyer_mixed"``). BSR có
  nhánh mixed-area nhưng hàm diện tích tam giác của nó luôn trả 0 nên nhánh bị chết và BSR luôn dùng
  diện tích Voronoi thuần (cot âm với tam giác tù) - ``area_mode="bsr_voronoi_only"`` mô phỏng hành vi
  quan sát đó để so sánh, KHÔNG nên dùng khi chạy thật.

``"dentcraft"`` - port sang numpy từ DentCraft ``dentcraft-design/src/margin.rs`` (+ ``dentcraft-mesh``
  curvature/smooth/path), MIT OR Apache-2.0, commit 70882f9 (xem THIRD_PARTY.md): chi phí theo độ cong chính
  lồi k1 đã khử nhiễu (Laplacian 2 vòng) nhân bình phương hỗ trợ ngang gờ, làm mịn 2 vòng 1-ring, chuẩn hóa
  theo phân vị 95 cục bộ, chi phí cạnh = độ dài x (c + 0.5(cv + cw)); đỉnh các đoạn trước bị chặn.
  Đề xuất waypoint từ một click mặt trên theo 36 sector. Phần KHÔNG port: hành lang góc/chiều-rộng theo trục,
  làm mịn polyline, region.

Căn cứ khoa học: Meyer, Desbrun, Schroder, Barr 2003 (https://doi.org/10.1007/978-3-662-05105-4_2)
cho độ cong và mixed-area; Dijkstra 1959; Rusinkiewicz 2004 (độ cong chính theo cạnh).
"""
from __future__ import annotations

import hashlib
import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph
from scipy.spatial import cKDTree

from ivn.mesh_ops import _build_edge_table, _check_mesh, _face_labels, _pinch_vertices
from ivn.mesh_qc import MeshError

__all__ = [
    "MarginLineError",
    "MarginParams",
    "MarginLineResult",
    "mean_curvature_meyer",
    "subdivide_long_edges",
    "trace_margin_line",
    "inside_cell_ids",
    "intersection_loop",
    "project_selection_loop",
    "waxup_opposites",
    "compare_gw_seeds",
    "MarginPairs",
    "filter_margin_pairs",
]

MODULE_VERSION = "K21-2"
_DENTCRAFT_COMMIT = "70882f966a453d9d0ecd60ba3981f9c4897b5555"

# Hằng số port nguyên từ DentCraft margin.rs (không phải ngưỡng lâm sàng): chỉ dùng khi cost_model="dentcraft".
_DC_DENOISE_ITERS = 2
_DC_DENOISE_LAMBDA = 0.25
_DC_SUPPORT_CAP_MM = 0.1
_DC_RIDGE_SMOOTH_ROUNDS = 2
_DC_SHARPNESS_TARGET = 8.0
_DC_COST_FLOOR = 1e-6
_DC_DETOUR_FACTOR = 1.4
_DC_DETOUR_SLACK_MM = 0.3
_BSR_CHAIN_DEFER_FACTOR = 2  # dừng vòng ghép đoạn khi bộ đếm >= 2 x số đoạn còn trong hàng (BSR, đã xác minh)
# CAD 1800badc0, float 180e2c4b8. Selection weights, independent of ridge curvature.
_SELECTION_SIGMA2_MM2 = float(np.float32(0.05) ** np.float32(2))
_MAX_SUBDIVISION_PASSES = 16


class MarginLineError(MeshError):
    """Đầu vào/tham số không hợp lệ hoặc không dò được đường biên một cách an toàn."""


@dataclass(frozen=True)
class MarginPairs:
    points: np.ndarray
    vectors: np.ndarray
    point_ids: np.ndarray
    bsr_vector_ids: np.ndarray  # comparison only, NOT the indices for vertex data


def filter_margin_pairs(points: Any, vectors: Any, *, preserve_endpoints: bool = False) -> MarginPairs:
    """EXE!140c527e0 → 140b09d30. Keep a single index stream for vertex pairs.

    The observed second cursor starts one record behind the point cursor.
    Expose that trace for comparisons without applying it to vertex normals.
    The 0.3f sampling step and its square are both binary32, distances binary64.
    For an open guide flank the end cap is fixed. Replace nearby interior
    samples with its endpoint, keeping the same index for point and vector.
    """
    p, v = np.asarray(points), np.asarray(vectors)
    if (p.ndim != 2 or p.shape[1] != 3 or not len(p) or v.shape != p.shape
            or any(a.dtype.kind not in "fiu" or not np.isfinite(a).all() for a in (p, v))):
        raise MarginLineError("Cần các cặp điểm và vector hữu hạn, cùng kích thước (N,3)")
    p, v = p.astype(np.float64, copy=False), v.astype(np.float64, copy=False)
    step = np.float32(0.3)
    limit2 = float(step * step)

    def spaced(i, j):
        delta = p[i] - p[j]
        distance2 = float(delta @ delta)
        if not math.isfinite(distance2):
            raise MarginLineError("Khoảng cách giữa hai điểm không hữu hạn")
        return distance2 > limit2

    keep = [0]
    for i in range(1, len(p)):
        if spaced(i, keep[-1]) or len(p) <= 2:
            keep.append(i)
    observed = np.asarray(keep, dtype=np.int64)
    if len(p) > 2:
        observed[1:] -= 1
    if preserve_endpoints and keep[-1] != len(p) - 1:
        while len(keep) > 1 and not spaced(len(p) - 1, keep[-1]):
            keep.pop()
        keep.append(len(p) - 1)
    ids = np.asarray(keep, dtype=np.int64)
    return MarginPairs(p[ids], v[ids], ids, observed)


# --------------------------------------------------------------------------------------------------
# Tham số / kết quả
# --------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class MarginParams:
    """Tham số bắt buộc (không giá trị mặc định). Giá trị BSR quan sát: snap 0.25, c_chain 2.875, c_pair 1/128,
    c_single 0.001, phạt 100, subdivision 0.1 mm; giá trị DentCraft: snap 0.45, c_chain 0.02. Chỉ là giá trị
    tham khảo, người gọi phải tự đặt."""

    snap_radius_mm: float
    c_chain: float  # bsr: chuỗi >= 3 điểm; dentcraft: sàn chiều dài trong chi phí cạnh
    c_pair: float  # bsr: nhánh 2 điểm
    c_single: float  # bsr: nhánh 1 điểm và nhánh bế tắc
    used_edge_penalty: float  # bsr: nhân trọng số cạnh đã nằm trong đường chấp nhận (>= 1)
    subdivision_max_edge_mm: Optional[float]  # None = không subdivision (phải chọn tường minh)
    h_convention: str  # "mean" (H = 1/R trên cầu) hoặc "sum" (kappa1+kappa2 = 2/R; đúng như phiên âm BSR)
    area_mode: str  # "meyer_mixed" (đúng) hoặc "bsr_voronoi_only" (mô phỏng lỗi BSR)
    cost_model: str  # "bsr" hoặc "dentcraft"
    max_control_distance_mm: float  # điểm điều khiển cách mặt mesh quá giá trị này -> "ngoài mesh"
    max_faces: int  # trần số mặt sau subdivision (an toàn bộ nhớ)
    min_perimeter_mm: float  # chu vi vòng phải nằm trong [min, max] (do người duyệt đặt, không mặc định lâm sàng)
    max_perimeter_mm: float
    max_angle_excess: float  # tổng |dtheta| quanh trục <= 2*pi*(1 + giá trị này): chặn zigzag/quay lui (>= 0)
    ridge_dev_flag_mm: float  # cờ chất lượng: đỉnh vòng cách vùng |H| cao hơn giá trị này -> flag (không làm hỏng kết quả)
    max_axial_range_mm: float  # độ cao (dọc trục) tối đa của vòng: chặn leo lên mặt nhai/dao động z (raise nếu vượt)
    ridge_sign: str  # "abs" (BSR: |H|, bám cả góc lõm) hoặc "convex" (chỉ phần lồi max(H,0); cần pháp tuyến ngoài đã biết)

    def validate(self) -> None:
        def pos(name: str, value: Any, allow_zero: bool = False) -> float:
            if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
                raise MarginLineError(f"{name} phải là số thực, nhận {value!r}")
            x = float(value)
            if not math.isfinite(x) or x < 0 or (x == 0 and not allow_zero):
                raise MarginLineError(f"{name} phải hữu hạn và {'>= 0' if allow_zero else '> 0'}, nhận {value!r}")
            return x

        pos("snap_radius_mm", self.snap_radius_mm)
        pos("c_chain", self.c_chain, allow_zero=True)
        pos("c_pair", self.c_pair, allow_zero=True)
        pos("c_single", self.c_single, allow_zero=True)
        if pos("used_edge_penalty", self.used_edge_penalty) < 1.0:
            raise MarginLineError("used_edge_penalty phải >= 1")
        if self.subdivision_max_edge_mm is not None:
            pos("subdivision_max_edge_mm", self.subdivision_max_edge_mm)
        pos("max_control_distance_mm", self.max_control_distance_mm)
        if self.h_convention not in ("mean", "sum"):
            raise MarginLineError("h_convention phải là 'mean' hoặc 'sum'")
        if self.area_mode not in ("meyer_mixed", "bsr_voronoi_only"):
            raise MarginLineError("area_mode phải là 'meyer_mixed' hoặc 'bsr_voronoi_only'")
        if self.cost_model not in ("bsr", "dentcraft"):
            raise MarginLineError("cost_model phải là 'bsr' hoặc 'dentcraft'")
        if isinstance(self.max_faces, bool) or not isinstance(self.max_faces, (int, np.integer)) or self.max_faces < 1:
            raise MarginLineError("max_faces phải là số nguyên >= 1")
        lo = pos("min_perimeter_mm", self.min_perimeter_mm)
        hi = pos("max_perimeter_mm", self.max_perimeter_mm)
        if hi <= lo:
            raise MarginLineError("max_perimeter_mm phải > min_perimeter_mm")
        pos("max_angle_excess", self.max_angle_excess, allow_zero=True)
        pos("ridge_dev_flag_mm", self.ridge_dev_flag_mm)
        pos("max_axial_range_mm", self.max_axial_range_mm)
        if self.ridge_sign not in ("abs", "convex"):
            raise MarginLineError("ridge_sign phải là 'abs' hoặc 'convex'")

    def to_dict(self) -> Dict[str, Any]:
        return {k: (None if v is None else (v if isinstance(v, str) else float(v))) for k, v in self.__dict__.items()}


@dataclass
class MarginLineResult:
    vertex_ids: np.ndarray  # (N,) chỉ số đỉnh của đường khép kín (không lặp đỉnh đầu ở cuối)
    points: np.ndarray  # (N, 3) tọa độ các đỉnh đó
    length_mm: float  # chu vi, gồm cạnh đóng vòng
    closed: bool
    V: np.ndarray  # mesh đã dùng (sau subdivision); đỉnh gốc giữ nguyên chỉ số, đỉnh mới nối ở cuối
    F: np.ndarray
    n_original_vertices: int
    snapped_vertex_ids: np.ndarray  # đỉnh điều khiển sau snap
    provenance: Dict[str, Any] = field(default_factory=dict)
    quality: Dict[str, Any] = field(default_factory=dict)  # cờ chất lượng (không phải ngưỡng chấp nhận)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "vertex_ids": [int(i) for i in self.vertex_ids],
            "points": self.points.tolist(),
            "length_mm": self.length_mm,
            "closed": self.closed,
            "snapped_vertex_ids": [int(i) for i in self.snapped_vertex_ids],
            "provenance": self.provenance,
            "quality": self.quality,
        }


# --------------------------------------------------------------------------------------------------
# Hình học cơ bản
# --------------------------------------------------------------------------------------------------
def _corner_geometry(V: np.ndarray, F: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """cot (M,3) tại từng góc, 2*diện tích (M,), góc (M,3)."""
    p = V[F]  # (M,3,3)
    e01 = p[:, 1] - p[:, 0]
    e02 = p[:, 2] - p[:, 0]
    e12 = p[:, 2] - p[:, 1]
    cross = np.linalg.norm(np.cross(e01, e02), axis=1)
    d0 = np.einsum("ij,ij->i", e01, e02)
    d1 = np.einsum("ij,ij->i", -e01, e12)
    d2 = np.einsum("ij,ij->i", -e02, -e12)
    with np.errstate(divide="ignore", invalid="ignore"):
        cot = np.stack([d0 / cross, d1 / cross, d2 / cross], axis=1)
    ang = np.stack([np.arctan2(cross, d0), np.arctan2(cross, d1), np.arctan2(cross, d2)], axis=1)
    return cot, cross, ang


def _vertex_normals(V: np.ndarray, F: np.ndarray, ang: np.ndarray) -> np.ndarray:
    """Pháp tuyến đỉnh TRỌNG SỐ DIỆN TÍCH (tổng tích có hướng của mặt kề, như ``TriMesh::vertex_normals`` của DentCraft).
    Tổng bằng 0 -> vector 0 (người gọi phải xử lý; không trả hướng giả như DentCraft trả +Z). ``ang`` giữ cho tương thích."""
    p = V[F]
    fn = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    n = np.zeros_like(V)
    for k in range(3):
        for c in range(3):
            n[:, c] += np.bincount(F[:, k], weights=fn[:, c], minlength=len(V))
    ln = np.linalg.norm(n, axis=1)
    ok = ln > 0
    n[ok] = n[ok] / ln[ok][:, None]
    return n


def _vertex_areas(V: np.ndarray, F: np.ndarray, cot: np.ndarray, cross: np.ndarray, area_mode: str) -> np.ndarray:
    p = V[F]
    l01 = np.einsum("ij,ij->i", p[:, 1] - p[:, 0], p[:, 1] - p[:, 0])
    l02 = np.einsum("ij,ij->i", p[:, 2] - p[:, 0], p[:, 2] - p[:, 0])
    l12 = np.einsum("ij,ij->i", p[:, 2] - p[:, 1], p[:, 2] - p[:, 1])
    # Voronoi: góc 0 kề cạnh 01 (đối góc 2) và 02 (đối góc 1), ...
    vor = np.stack(
        [
            (l02 * cot[:, 1] + l01 * cot[:, 2]) / 8.0,
            (l12 * cot[:, 0] + l01 * cot[:, 2]) / 8.0,
            (l12 * cot[:, 0] + l02 * cot[:, 1]) / 8.0,
        ],
        axis=1,
    )
    if area_mode == "bsr_voronoi_only":
        corner = vor
    else:
        tri = cross / 2.0
        obtuse = cot < 0.0
        any_ob = obtuse.any(axis=1)
        mixed = np.where(obtuse, tri[:, None] / 2.0, tri[:, None] / 4.0)
        corner = np.where(any_ob[:, None], mixed, vor)
    area = np.zeros(len(V))
    for k in range(3):
        area += np.bincount(F[:, k], weights=corner[:, k], minlength=len(V))
    return area


def _boundary_vertex_mask(F: np.ndarray, n: int) -> np.ndarray:
    et = _build_edge_table(F, n)
    ue = et.unique_edges()
    bnd = et.group_count == 1
    mask = np.zeros(n, dtype=bool)
    mask[ue[bnd].ravel()] = True
    return mask


def mean_curvature_meyer(
    V: Any, F: Any, *, area_mode: str = "meyer_mixed", convention: str = "mean"
) -> Tuple[np.ndarray, np.ndarray]:
    """Độ cong trung bình có dấu theo đỉnh (Meyer 2003) và diện tích đỉnh.

    ``S_i = sum_j (cot a + cot b)(x_i - x_j)``; ``K_i = S_i / (2 A_i)`` (= 2 H n, Laplace-Beltrami);
    ``H = 0.5 |K| dấu(K.n)`` với convention "mean" (cầu bán kính R có H = 1/R) và ``H = |K| dấu`` với "sum"
    (kappa1 + kappa2 = 2/R; đây là cách đọc nguyên văn công thức BSR, đơn vị chưa xác minh). Dấu +1 khi
    K.n >= 0: đỉnh lồi dương nếu pháp tuyến hướng ra ngoài. Đỉnh biên hoặc cô lập: H = 0. Diện tích <= 0 hoặc
    không hữu hạn trên đỉnh trong (chỉ xảy ra với ``bsr_voronoi_only``): H = NaN (không tính được).

    Trả ``(H, A)``, mỗi mảng độ dài N.
    """
    v, f = _check_mesh(V, F)
    if area_mode not in ("meyer_mixed", "bsr_voronoi_only"):
        raise MarginLineError("area_mode phải là 'meyer_mixed' hoặc 'bsr_voronoi_only'")
    if convention not in ("mean", "sum"):
        raise MarginLineError("convention phải là 'mean' hoặc 'sum'")
    n = len(v)
    cot, cross, ang = _corner_geometry(v, f)
    if not np.all(np.isfinite(cot)) or np.any(cross <= 0.0):
        raise MarginLineError("mesh có mặt suy biến (diện tích 0): cotangent không xác định")
    et0 = _build_edge_table(f, n)
    if np.any(et0.group_count > 2):
        raise MarginLineError("mesh có cạnh non-manifold (> 2 mặt): độ cong không xác định")
    two0 = np.flatnonzero(et0.group_count == 2)
    if len(two0):
        h1 = et0.order[et0.group_start[two0]]
        h2 = et0.order[et0.group_start[two0] + 1]
        if np.any(et0.a[h1] == et0.a[h2]):
            raise MarginLineError("mesh có định hướng mặt mâu thuẫn: dấu độ cong không xác định")
    p = v[f]
    s = np.zeros((n, 3))
    contrib = [
        (0, 1, cot[:, 2]),
        (0, 2, cot[:, 1]),
        (1, 0, cot[:, 2]),
        (1, 2, cot[:, 0]),
        (2, 0, cot[:, 1]),
        (2, 1, cot[:, 0]),
    ]
    for i, j, w in contrib:
        d = (p[:, i] - p[:, j]) * w[:, None]
        for c in range(3):
            s[:, c] += np.bincount(f[:, i], weights=d[:, c], minlength=n)
    area = _vertex_areas(v, f, cot, cross, area_mode)
    boundary = _boundary_vertex_mask(f, n)
    referenced = np.zeros(n, dtype=bool)
    referenced[f.ravel()] = True
    normals = _vertex_normals(v, f, ang)
    h = np.zeros(n)
    inner = referenced & ~boundary
    bad = inner & ~(area > 0.0)
    good = inner & (area > 0.0)
    k = np.zeros_like(s)
    k[good] = s[good] / (2.0 * area[good])[:, None]
    mag = np.linalg.norm(k, axis=1)
    sign = np.where(np.einsum("ij,ij->i", k, normals) >= 0.0, 1.0, -1.0)
    scale = 0.5 if convention == "mean" else 1.0
    h[good] = scale * mag[good] * sign[good]
    no_normal = good & ~(np.linalg.norm(normals, axis=1) > 0.0)  # pháp tuyến triệt tiêu: không có dấu
    h[bad] = np.nan
    h[no_normal] = np.nan
    return h, area


# --------------------------------------------------------------------------------------------------
# Subdivision trung điểm cho cạnh dài hơn ngưỡng
# --------------------------------------------------------------------------------------------------
def subdivide_long_edges(
    V: Any, F: Any, max_edge: float, *, max_faces: int
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Chia trung điểm mọi cạnh có độ dài > ``max_edge`` (nghiêm ngặt), lặp tới khi không còn.

    Mỗi tam giác có 1/2/3 cạnh bị chia được tam giác hóa 2/3/4 mặt (2 cạnh: chọn đường chéo ngắn hơn, hòa
    -> đường chéo đầu); hình học không đổi (đỉnh mới nằm trên cạnh), hướng mặt giữ nguyên, đỉnh gốc giữ chỉ
    số. Vượt ``max_faces`` hoặc quá số vòng -> lỗi (không cắt cụt âm thầm). Trả ``(V2, F2, n_added)``.
    """
    v, f = _check_mesh(V, F)
    if not (isinstance(max_edge, (int, float, np.floating)) and math.isfinite(max_edge) and max_edge > 0):
        raise MarginLineError("max_edge phải hữu hạn và > 0")
    n0 = len(v)
    for _ in range(_MAX_SUBDIVISION_PASSES):
        nv = len(v)
        a = f
        b = np.roll(f, -1, axis=1)
        lo = np.minimum(a, b)
        hi = np.maximum(a, b)
        key = (lo * np.int64(nv) + hi).ravel()
        ukey, inv = np.unique(key, return_inverse=True)
        elo = ukey // nv
        ehi = ukey % nv
        elen = np.linalg.norm(v[elo] - v[ehi], axis=1)
        split_e = elen > max_edge
        if not split_e.any():
            return v, f, len(v) - n0
        mid_id = np.full(len(ukey), -1, dtype=np.int64)
        mid_id[split_e] = nv + np.arange(int(split_e.sum()))
        v = np.vstack([v, 0.5 * (v[elo[split_e]] + v[ehi[split_e]])])
        inv = inv.reshape(-1, 3)
        sp = split_e[inv]  # (M,3) cạnh k của mặt có bị chia
        mid = mid_id[inv]  # (M,3)
        bits = sp[:, 0].astype(np.int64) | (sp[:, 1].astype(np.int64) << 1) | (sp[:, 2].astype(np.int64) << 2)
        out: List[np.ndarray] = []
        out.append(f[bits == 0])
        # 1 cạnh: xoay để cạnh bị chia là cạnh 0
        for pat, r in ((1, 0), (2, 1), (4, 2)):
            sel = np.flatnonzero(bits == pat)
            if len(sel):
                fa, fb, fc = f[sel, r % 3], f[sel, (r + 1) % 3], f[sel, (r + 2) % 3]
                m0 = mid[sel, r]
                out.append(np.stack([fa, m0, fc], axis=1))
                out.append(np.stack([m0, fb, fc], axis=1))
        # 2 cạnh: xoay để cạnh không bị chia là cạnh 2 (c-a); chia cạnh 0 (a-b), 1 (b-c)
        for pat, r in ((3, 0), (6, 1), (5, 2)):
            sel = np.flatnonzero(bits == pat)
            if len(sel):
                fa, fb, fc = f[sel, r % 3], f[sel, (r + 1) % 3], f[sel, (r + 2) % 3]
                m0 = mid[sel, r]
                m1 = mid[sel, (r + 1) % 3]
                out.append(np.stack([m0, fb, m1], axis=1))
                d_a_m1 = np.linalg.norm(v[fa] - v[m1], axis=1)
                d_m0_c = np.linalg.norm(v[m0] - v[fc], axis=1)
                use_a = d_a_m1 <= d_m0_c
                t1 = np.where(use_a[:, None], np.stack([fa, m0, m1], axis=1), np.stack([fa, m0, fc], axis=1))
                t2 = np.where(use_a[:, None], np.stack([fa, m1, fc], axis=1), np.stack([m0, m1, fc], axis=1))
                out.append(t1)
                out.append(t2)
        sel = np.flatnonzero(bits == 7)
        if len(sel):
            fa, fb, fc = f[sel, 0], f[sel, 1], f[sel, 2]
            m0, m1, m2 = mid[sel, 0], mid[sel, 1], mid[sel, 2]
            out.append(np.stack([fa, m0, m2], axis=1))
            out.append(np.stack([m0, fb, m1], axis=1))
            out.append(np.stack([m2, m1, fc], axis=1))
            out.append(np.stack([m0, m1, m2], axis=1))
        f = np.vstack(out).astype(np.int64)
        if len(f) > max_faces:
            raise MarginLineError(f"subdivision vượt max_faces: {len(f)} > {max_faces}")
    raise MarginLineError("subdivision không hội tụ trong số vòng cho phép")


# --------------------------------------------------------------------------------------------------
# Đồ thị, đường đi ngắn nhất
# --------------------------------------------------------------------------------------------------
@dataclass
class _Graph:
    n: int
    eu: np.ndarray  # (E,) đỉnh nhỏ
    ev: np.ndarray  # (E,) đỉnh lớn
    elen: np.ndarray
    ekey: np.ndarray  # khóa cạnh đã sắp
    indptr: np.ndarray  # kề (CSR, chỉ số sắp tăng)
    indices: np.ndarray


def _build_graph(V: np.ndarray, F: np.ndarray) -> _Graph:
    n = len(V)
    et = _build_edge_table(F, n)
    ue = et.unique_edges()
    key = ue[:, 0] * np.int64(n) + ue[:, 1]
    order = np.argsort(key, kind="stable")
    ue = ue[order]
    key = key[order]
    elen = np.linalg.norm(V[ue[:, 0]] - V[ue[:, 1]], axis=1)
    adj = sparse.coo_matrix(
        (np.ones(2 * len(ue), dtype=np.int8), (np.concatenate([ue[:, 0], ue[:, 1]]), np.concatenate([ue[:, 1], ue[:, 0]]))),
        shape=(n, n),
    ).tocsr()
    adj.sort_indices()
    return _Graph(n, ue[:, 0].copy(), ue[:, 1].copy(), elen, key, adj.indptr, adj.indices)


def _edge_index(g: _Graph, a: int, b: int) -> int:
    lo, hi = (a, b) if a < b else (b, a)
    k = np.int64(lo) * g.n + np.int64(hi)
    i = int(np.searchsorted(g.ekey, k))
    if i >= len(g.ekey) or g.ekey[i] != k:
        raise MarginLineError("đường đi chứa cặp đỉnh không phải cạnh mesh")
    return i


def _shortest_path(g: _Graph, w: np.ndarray, edge_ok: np.ndarray, src: int, dst: int,
                   *, destination_weight: Optional[np.ndarray] = None) -> Optional[List[int]]:
    """Dijkstra (scipy) trên các cạnh edge_ok với trọng số w > 0. Trả None nếu không có đường."""
    if src == dst:
        return [src]
    sel = np.flatnonzero(edge_ok)
    if len(sel) == 0:
        return None
    ww = w[sel]
    r = np.concatenate([g.eu[sel], g.ev[sel]])
    c = np.concatenate([g.ev[sel], g.eu[sel]])
    cost = np.concatenate([ww, ww])
    if destination_weight is not None:
        # CAD 180167720. Reversing an edge changes the denominator.
        cost /= destination_weight[c] ** 2
    gm = sparse.csr_matrix((cost, (r, c)), shape=(g.n, g.n))
    dist, pred = csgraph.dijkstra(gm, directed=True, indices=src, return_predecessors=True)
    if not math.isfinite(float(dist[dst])):
        return None
    path = [dst]
    while path[-1] != src:
        p = int(pred[path[-1]])
        if p < 0:
            return None
        path.append(p)
    path.reverse()
    return path


def _selection_mask(scalars: Any) -> np.ndarray:
    """CAD 18004c3e0 and 1800fc800 share this sign test. Preserve subnormal positives."""
    s = np.asarray(scalars)
    if s.ndim != 1 or not s.size or s.dtype.kind not in "fiu" or not np.isfinite(s).all():
        raise MarginLineError("selection scalars must be a finite real vector")
    return s <= 0


def inside_cell_ids(faces: Any, scalars: Any) -> np.ndarray:
    """Original cell IDs with all three vertices selected. No clipping or inference of closure."""
    mask = _selection_mask(scalars)
    f = np.asarray(faces)
    if (f.ndim != 2 or f.shape[1] != 3 or f.dtype.kind not in "iu"
            or np.any(f < 0) or np.any(f >= len(mask))):
        raise MarginLineError("invalid selection triangle IDs")
    return np.flatnonzero(mask[f].all(axis=1))


def compare_gw_seeds(eligible: Any, draws: Any) -> Dict[str, Any]:
    """Replay CAD 18009fe10 with caller-supplied rand() results and audit skipped IDs.

    Eligibility includes presence, incident face and state. Production K23 uses
    every supplied source and never draws random seeds from this mesh helper.
    """
    valid = np.asarray(eligible)
    if valid.ndim != 1 or valid.dtype.kind != "b" or not valid.any():
        raise MarginLineError("no eligible GW seed")
    n = len(valid)
    budget = n // 10
    r = np.asarray(draws)
    if (r.ndim != 1 or len(r) < budget
            or (r.size and (r.dtype.kind not in "iu" or np.any(r < 0)))):
        raise MarginLineError("invalid GW replay draws")
    levels = r[:budget].astype(np.uint64, copy=False) % 10000
    tried = np.floor((levels / 10000.0) * n).astype(np.int64)
    hits = np.flatnonzero(valid[tried])
    if hits.size:
        tried = tried[:hits[0] + 1]
    all_ids = np.flatnonzero(valid)
    return {"budget": budget, "tried": tried, "sampled_id": int(tried[-1]) if hits.size else None,
            "exhaustive_ids": all_ids, "missed_ids": np.setdiff1d(all_ids, tried)}


def _axis_unit(axis: Any) -> np.ndarray:
    a = np.asarray(axis, dtype=float)
    if a.shape != (3,) or not np.isfinite(a).all() or not np.any(a):
        raise MarginLineError("axis phải là vector 3 hữu hạn, khác 0")
    a = a / np.abs(a).max()
    return a / np.linalg.norm(a)


def intersection_loop(vertices: Any, edges: Any, *, axis: Any) -> np.ndarray:
    """Order a single undirected intersection by original ID. Never weld a narrow gap.

    The caller supplies the actual segments after intersection or cleaning. Separate
    degree, connectivity and projected simplicity checks also reject nested contours.
    """
    v, e = np.asarray(vertices, dtype=float), np.asarray(edges)
    if v.ndim != 2 or v.shape[1] != 3 or not np.isfinite(v).all():
        raise MarginLineError("invalid intersection vertices")
    if not e.size:
        raise MarginLineError("empty intersection")
    if (e.ndim != 2 or e.shape[1] != 2 or e.dtype.kind not in "iu"
            or np.any(e < 0) or np.any(e >= len(v))):
        raise MarginLineError("invalid intersection edge IDs")
    adj: Dict[int, List[int]] = {}
    for a, b in e.tolist():
        if a == b or b in adj.get(a, ()):
            raise MarginLineError("degenerate or repeated intersection edge")
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    if any(len(nb) != 2 for nb in adj.values()):
        raise MarginLineError("open or branched intersection")
    first = int(e[0, 0])
    loop = [first]
    prev, cur = first, int(e[0, 1])
    while cur != first:
        loop.append(cur)
        a, b = adj[cur]
        prev, cur = cur, b if a == prev else a
    if len(loop) != len(adj):
        raise MarginLineError("multiple intersection components")
    _check_simple_projection(v[loop], _axis_unit(axis))
    return np.asarray(loop, dtype=np.int64)


def _partition_margin(v: np.ndarray, f: np.ndarray, loop: np.ndarray) -> Dict[str, int]:
    """Cut dual adjacency on exactly the supplied mesh edges, preserving thin faces.

    Report whole-cell selection on the smaller patch separately. A triangle with
    three boundary vertices satisfies the scalar predicate on either side, so
    whole-cell selection cannot establish that the contour separates the mesh.
    """
    n = len(v)
    et = _build_edge_table(f, n)
    nxt = np.roll(loop, -1)
    keys = np.minimum(loop, nxt) * n + np.maximum(loop, nxt)
    cut = np.isin(et.sorted_key[et.group_start], keys)
    if cut.sum() != len(loop) or np.any(et.group_count[cut] != 2):
        raise MarginLineError("margin must follow interior mesh edges")
    shared = et.group_start[(et.group_count == 2) & ~cut]
    left, right = et.order[shared] // 3, et.order[shared + 1] // 3
    dual = sparse.coo_matrix((np.ones(len(left), np.int8), (left, right)), shape=(len(f), len(f)))
    count, labels = csgraph.connected_components(dual, directed=False)
    seam = et.group_start[cut]
    if count != 2 or np.any(labels[et.order[seam] // 3] == labels[et.order[seam + 1] // 3]):
        raise MarginLineError("margin does not separate two face components")
    smaller = labels == np.argmin(np.bincount(labels))
    signs = np.ones(n, dtype=np.int8)
    signs[f[smaller]] = -1
    signs[loop] = 0
    return {"face_components_after_cut": int(count), "smaller_patch_cells": int(smaller.sum()),
            "whole_cells_nonpositive": int(len(inside_cell_ids(f, signs)))}


def _margin_digest(v: np.ndarray, f: np.ndarray, loop: np.ndarray) -> str:
    """Bind vertex IDs to the actual post-subdivision mesh, including face order."""
    h = hashlib.sha256()
    for values in (v, f, loop):
        data = np.ascontiguousarray(values)
        h.update(str((data.shape, data.dtype.str)).encode("ascii"))
        h.update(data)
    return h.hexdigest()


# --------------------------------------------------------------------------------------------------
# Kiểm tra mesh ở vùng cần dùng
# --------------------------------------------------------------------------------------------------
@dataclass
class _Region:
    F: np.ndarray  # chỉ các mặt của thành phần chứa điểm điều khiển (đã định hướng)
    in_comp: np.ndarray  # đỉnh thuộc thành phần đó
    boundary: np.ndarray  # đỉnh biên của thành phần
    orientation: str
    orientation_verified: bool  # True khi suy ra từ thể tích có dấu (thành phần kín) hoặc người gọi xác nhận


def _analyse_region(
    V: np.ndarray, F: np.ndarray, control_vertices: np.ndarray, normals_outward: Optional[bool]
) -> _Region:
    n = len(V)
    idx_deg = (F[:, 0] == F[:, 1]) | (F[:, 1] == F[:, 2]) | (F[:, 0] == F[:, 2])
    fv = F[~idx_deg]
    if len(fv) == 0:
        raise MarginLineError("mọi mặt đều suy biến theo chỉ số")
    et = _build_edge_table(fv, n)
    ncomp, lab = _face_labels(et)
    vert_comp = np.full(n, -1, dtype=np.int64)
    for k in range(3):
        vert_comp[fv[:, k]] = lab
    pinch = _pinch_vertices(fv, et, n)
    if np.any(pinch[control_vertices]):
        raise MarginLineError("điểm điều khiển nằm trên đỉnh thắt/non-manifold")
    comps = set(int(vert_comp[v]) for v in control_vertices)
    if -1 in comps:
        raise MarginLineError("điểm điều khiển không thuộc mặt nào của mesh")
    if len(comps) != 1:
        raise MarginLineError("các điểm điều khiển nằm trên các thành phần liên thông khác nhau")
    comp = comps.pop()
    face_in = lab == comp
    # thành viên đỉnh theo MẶT (không theo vert_comp: đỉnh thắt chung nhiều thành phần bị ghi đè)
    in_comp = np.zeros(n, dtype=bool)
    in_comp[fv[face_in].ravel()] = True
    if np.any(pinch & in_comp):
        raise MarginLineError("thành phần chứa điểm điều khiển có đỉnh thắt/non-manifold")
    if idx_deg.any() and in_comp[F[idx_deg].ravel()].any():
        raise MarginLineError("thành phần chứa điểm điều khiển có mặt suy biến theo chỉ số")
    # thành viên cạnh theo mặt của nửa-cạnh đầu (mọi mặt chung một cạnh cùng thành phần)
    edge_face = et.order[et.group_start] // 3
    in_edge = lab[edge_face] == comp
    ue = et.unique_edges()
    if np.any(in_edge & (et.group_count > 2)):
        raise MarginLineError("thành phần chứa điểm điều khiển có cạnh non-manifold (> 2 mặt)")
    two = np.flatnonzero((et.group_count == 2) & in_edge)
    if len(two):
        h1 = et.order[et.group_start[two]]
        h2 = et.order[et.group_start[two] + 1]
        if np.any(et.a[h1] == et.a[h2]):
            raise MarginLineError("thành phần chứa điểm điều khiển có định hướng mặt mâu thuẫn")
    boundary = np.zeros(n, dtype=bool)
    boundary[ue[(et.group_count == 1) & in_edge].ravel()] = True
    fc = fv[face_in]
    p = V[fc]
    area2 = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
    if np.any(~(area2 > 0.0)):
        raise MarginLineError("thành phần chứa điểm điều khiển có mặt diện tích 0")
    is_open = bool(boundary.any())
    if not is_open:
        c = V[np.unique(fc)].mean(axis=0)
        q = p - c
        vol = float(np.einsum("ij,ij->i", q[:, 0], np.cross(q[:, 1], q[:, 2])).sum() / 6.0)
        if not math.isfinite(vol) or vol == 0.0:
            raise MarginLineError("thể tích có dấu bằng 0/NaN: không xác định hướng pháp tuyến")
        outward = vol > 0
        if normals_outward is not None and bool(normals_outward) != outward:
            raise MarginLineError("normals_outward mâu thuẫn với thể tích có dấu của thành phần kín")
        flipped = not outward
        orient = "outward:signed_volume" + ("+flipped" if flipped else "")
        verified = True
    elif normals_outward is None:
        # mesh hở (2.5D, viền nướu dốc...): KHÔNG suy hướng từ hình học (heuristic thông lượng sai trên viền dốc)
        flipped = False
        orient = "unverified_open"
        verified = False
    else:
        flipped = not bool(normals_outward)
        orient = "outward:caller_asserted" + ("+flipped" if flipped else "")
        verified = True
    if flipped:
        fc = fc[:, ::-1].copy()
    return _Region(fc, in_comp, boundary, orient, verified)


# --------------------------------------------------------------------------------------------------
# Điểm điều khiển -> đỉnh
# --------------------------------------------------------------------------------------------------
def _closest_face_vertex(
    V: np.ndarray, F: np.ndarray, tree: cKDTree, vert_faces: Tuple[np.ndarray, np.ndarray], pt: np.ndarray
) -> Tuple[int, float]:
    """Khoảng cách chính xác từ pt tới mesh và đỉnh gần nhất của mặt gần nhất. Cận trên d0 từ các mặt kề 16 đỉnh gần nhất;
    sau đó xét MỌI mặt có tâm trong d0 + bán kính mặt lớn nhất (đúng cả với tam giác lớn thưa đỉnh)."""
    k = min(16, len(V))
    _, nn = tree.query(pt, k=k)
    nn = np.atleast_1d(nn)
    if not len(nn) or np.any(nn < 0) or np.any(nn >= len(V)):
        raise MarginLineError("invalid nearest vertex ID")
    indptr, flist = vert_faces
    faces = np.unique(np.concatenate([flist[indptr[i] : indptr[i + 1]] for i in nn]))
    if len(faces) == 0:
        raise MarginLineError("điểm điều khiển không có mặt kề")
    d0 = min(_point_triangle_distance(pt, *V[F[fi]]) for fi in faces)
    cen = V[F].mean(axis=1)
    rad = float(np.linalg.norm(V[F] - cen[:, None, :], axis=2).max())
    cand = np.flatnonzero(np.linalg.norm(cen - pt, axis=1) <= d0 + rad + 1e-12)
    best_d = np.inf
    best_id = -1
    best_d2 = np.inf
    for fi in cand:
        t = V[F[fi]]
        d = _point_triangle_distance(pt, t[0], t[1], t[2])
        if d <= best_d:
            # Preserve the nearest-face constraint on sparse scans. Among tied
            # corners use the last original vertex ID (CAD 1800d3180, d² <= best).
            d2 = np.einsum("ij,ij->i", t - pt, t - pt)
            minimum = float(d2.min())
            vid = int(F[fi][d2 == minimum].max())
            if (d, minimum, -vid) < (best_d, best_d2, -best_id):
                best_d, best_d2, best_id = d, minimum, vid
    if best_id < 0 or not math.isfinite(best_d2) or not math.isfinite(best_d):
        raise MarginLineError("no valid nearest face vertex")
    return best_id, float(best_d)


def _point_triangle_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Khoảng cách điểm-tam giác (Ericson, Real-Time Collision Detection 5.1.5)."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = ab @ ap, ac @ ap
    if d1 <= 0 and d2 <= 0:
        return float(np.linalg.norm(ap))
    bp = p - b
    d3, d4 = ab @ bp, ac @ bp
    if d3 >= 0 and d4 <= d3:
        return float(np.linalg.norm(bp))
    vc = d1 * d4 - d3 * d2
    if vc <= 0 and d1 >= 0 and d3 <= 0:
        return float(np.linalg.norm(p - (a + ab * (d1 / (d1 - d3)))))
    cp = p - c
    d5, d6 = ab @ cp, ac @ cp
    if d6 >= 0 and d5 <= d6:
        return float(np.linalg.norm(cp))
    vb = d5 * d2 - d1 * d6
    if vb <= 0 and d2 >= 0 and d6 <= 0:
        return float(np.linalg.norm(p - (a + ac * (d2 / (d2 - d6)))))
    va = d3 * d6 - d5 * d4
    if va <= 0 and (d4 - d3) >= 0 and (d5 - d6) >= 0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return float(np.linalg.norm(p - (b + (c - b) * w)))
    denom = 1.0 / (va + vb + vc)
    return float(np.linalg.norm(p - (a + ab * (vb * denom) + ac * (vc * denom))))


def _vertex_face_lists(F: np.ndarray, n: int) -> Tuple[np.ndarray, np.ndarray]:
    vv = F.ravel()
    ff = np.repeat(np.arange(len(F)), 3)
    order = np.argsort(vv, kind="stable")
    counts = np.bincount(vv, minlength=n)
    indptr = np.concatenate([[0], np.cumsum(counts)])
    return indptr, ff[order]


# --------------------------------------------------------------------------------------------------
# Mô hình chi phí DentCraft (port numpy)
# --------------------------------------------------------------------------------------------------
def _uniform_laplacian_smooth(V: np.ndarray, g: _Graph, iterations: int, lam: float) -> np.ndarray:
    """Jacobi: mỗi vòng x += lam (mean_1ring - x); đỉnh không có láng giềng đứng yên (DentCraft laplacian_smooth)."""
    n = g.n
    deg = np.diff(g.indptr).astype(float)
    adj = sparse.csr_matrix((np.ones(len(g.indices)), g.indices, g.indptr), shape=(n, n))
    x = V.copy()
    has = deg > 0
    for _ in range(iterations):
        mean = np.zeros_like(x)
        mean[has] = (adj @ x)[has] / deg[has][:, None]
        x = np.where(has[:, None], x + lam * (mean - x), x)
    return x


def _principal_k1(V: np.ndarray, F: np.ndarray, g: _Graph, h_mean: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """k1 lớn nhất và hướng của nó theo khớp bình phương tối thiểu trên 1-ring (Rusinkiewicz 2004, như DentCraft).
    Đỉnh khớp suy biến -> đẳng hướng k1 = k2 = H."""
    n = g.n
    cot, cross, ang = _corner_geometry(V, F)
    normals = _vertex_normals(V, F, ang)
    ax = np.abs(normals)
    pick = np.where((ax[:, 0] <= ax[:, 1]) & (ax[:, 0] <= ax[:, 2]), 0, np.where(ax[:, 1] <= ax[:, 2], 1, 2))
    axis = np.zeros_like(normals)
    axis[np.arange(n), pick] = 1.0
    u = axis - normals * np.einsum("ij,ij->i", axis, normals)[:, None]
    un = np.linalg.norm(u, axis=1)
    u = np.where(un[:, None] > 0, u / np.where(un > 0, un, 1.0)[:, None], 0.0)
    w = np.cross(normals, u)
    src = np.concatenate([g.eu, g.ev])
    dst = np.concatenate([g.ev, g.eu])
    e = V[dst] - V[src]
    e2 = np.einsum("ij,ij->i", e, e)
    ni = normals[src]
    tang = e - ni * np.einsum("ij,ij->i", e, ni)[:, None]
    t2 = np.einsum("ij,ij->i", tang, tang)
    ok = (e2 > 0) & (t2 > 0)
    curv = np.zeros(len(src))
    curv[ok] = np.einsum("ij,ij->i", e[ok], normals[dst[ok]] - ni[ok]) / e2[ok]
    d = np.zeros_like(tang)
    d[ok] = tang[ok] / np.sqrt(t2[ok])[:, None]
    x = np.einsum("ij,ij->i", d, u[src])
    y = np.einsum("ij,ij->i", d, w[src])
    basis = np.stack([x * x, x * y, y * y], axis=1) * ok[:, None]
    ata = np.zeros((n, 3, 3))
    atb = np.zeros((n, 3))
    for r in range(3):
        atb[:, r] = np.bincount(src, weights=basis[:, r] * curv, minlength=n)
        for c in range(3):
            ata[:, r, c] = np.bincount(src, weights=basis[:, r] * basis[:, c], minlength=n)
    samples = np.bincount(src, weights=ok.astype(float), minlength=n)
    k1 = h_mean.copy()
    dir1 = u.copy()
    tr = ata[:, 0, 0] + ata[:, 1, 1] + ata[:, 2, 2]
    det = np.linalg.det(ata)
    fit_ok = (samples >= 3) & (tr > 0) & (np.abs(det) > 1e-14 * np.where(tr > 0, tr, 1.0) ** 3)
    idx = np.flatnonzero(fit_ok)
    if len(idx):
        coef = np.linalg.solve(ata[idx], atb[idx][:, :, None])[:, :, 0]
        a, b, c = coef[:, 0], coef[:, 1], coef[:, 2]
        good = np.all(np.isfinite(coef), axis=1) & np.all(np.abs(coef) < 1e12, axis=1)
        mean = 0.5 * (a + c)
        r = np.hypot(0.5 * (a - c), 0.5 * b)
        phi = 0.5 * np.arctan2(b, a - c)
        sel = idx[good]
        k1[sel] = (mean + r)[good]
        dir1[sel] = np.cos(phi)[good][:, None] * u[sel] + np.sin(phi)[good][:, None] * w[sel]
    return k1, dir1


def _dentcraft_ridge_strength(V: np.ndarray, F: np.ndarray, g: _Graph, h_mean: np.ndarray) -> np.ndarray:
    den = _uniform_laplacian_smooth(V, g, _DC_DENOISE_ITERS, _DC_DENOISE_LAMBDA)
    k1, dir1 = _principal_k1(den, F, g, h_mean)
    src = np.concatenate([g.eu, g.ev])
    dst = np.concatenate([g.ev, g.eu])
    proj = np.minimum(np.abs(np.einsum("ij,ij->i", den[dst] - den[src], dir1[src])), _DC_SUPPORT_CAP_MM)
    deg = np.diff(g.indptr).astype(float)
    sup_sum = np.bincount(src, weights=proj, minlength=g.n)
    ridge = np.zeros(g.n)
    has = deg > 0
    ridge[has] = k1[has] * (sup_sum[has] / deg[has]) ** 2
    adj = sparse.csr_matrix((np.ones(len(g.indices)), g.indices, g.indptr), shape=(g.n, g.n))
    for _ in range(_DC_RIDGE_SMOOTH_ROUNDS):
        prev = ridge.copy()
        mean = np.zeros(g.n)
        mean[has] = (adj @ prev)[has] / deg[has]
        ridge = np.where(has, 0.5 * prev + 0.5 * mean, ridge)
    return ridge


# --------------------------------------------------------------------------------------------------
# Snap
# --------------------------------------------------------------------------------------------------
def _ball_patch(V: np.ndarray, g: _Graph, start: int, radius: float) -> List[int]:
    """Mảng mặt LIÊN THÔNG quanh ``start``: BFS 1-ring chỉ mở rộng qua đỉnh cách start < radius (như DentCraft, không dùng
    cầu Euclid: đỉnh ở mặt đối diện/răng bên cạnh trong cầu nhưng không nối qua đường trong bán kính bị loại)."""
    r2 = radius * radius
    c0 = V[start]
    seen = {start}
    out = [start]
    queue = deque([start])
    while queue:
        a = queue.popleft()
        for b in g.indices[g.indptr[a] : g.indptr[a + 1]]:
            b = int(b)
            if b in seen:
                continue
            seen.add(b)
            d = V[b] - c0
            if float(d @ d) < r2:
                queue.append(b)
                out.append(b)
    return out


def _snap(
    V: np.ndarray, g: _Graph, start: int, radius: float, score: np.ndarray, usable: np.ndarray, signed: bool
) -> int:
    """Đỉnh có điểm số lớn nhất (so sánh nghiêm ngặt, hòa giữ cái cũ) trên mảng liên thông trong bán kính nghiêm ngặt
    ``radius`` quanh ``start``; chỉ xét đỉnh không biên. ``signed=True``: so sánh điểm CÓ DẤU (chỉ gờ lồi thắng, như
    DentCraft); False: so |điểm| (BSR)."""
    f = (lambda x: x) if signed else abs
    best = start
    best_s = f(score[start]) if usable[start] else -np.inf
    for b in _ball_patch(V, g, start, radius)[1:]:
        if usable[b] and f(score[b]) > best_s:
            best = b
            best_s = f(score[b])
    return best


# --------------------------------------------------------------------------------------------------
# Dò đường
# --------------------------------------------------------------------------------------------------
def _bsr_edge_weights(g: _Graph, h: np.ndarray, c: float) -> np.ndarray:
    """h: độ cong đã dùng làm trọng số (|H| của BSR, hoặc max(H,0) khi ridge_sign='convex' - truyền sẵn)."""
    ew = 0.5 * (1.0 / (1.0 + np.abs(h[g.eu])) + 1.0 / (1.0 + np.abs(h[g.ev])))
    return ew + c * g.elen


def _selection_distance2(v: np.ndarray, samples: np.ndarray) -> np.ndarray:
    """CAD 1800badc0 uses only the two segments incident on the nearest sample."""
    nxt = np.roll(samples, -1, axis=0)
    delta = nxt - samples
    length2 = np.einsum("ij,ij->i", delta, delta)
    if np.any(length2 <= 0) or not np.isfinite(length2).all():
        raise MarginLineError("degenerate selection segment")
    near = cKDTree(samples).query(v)[1]
    best = np.full(len(v), np.inf)
    for j in (near, near - 1):
        q = v - samples[j]
        t = np.clip(np.einsum("ij,ij->i", q, delta[j]) / length2[j], 0, 1)
        q -= t[:, None] * delta[j]
        best = np.minimum(best, np.einsum("ij,ij->i", q, q))
    return best


def _selection_weights(v: np.ndarray, samples: np.ndarray) -> np.ndarray:
    return 1.0 + 10.0 * np.exp(-_selection_distance2(v, samples) / (2.0 * _SELECTION_SIGMA2_MM2))


def _greedy_leg(v: np.ndarray, g: _Graph, allowed: np.ndarray, src: int, dst: int) -> Optional[List[int]]:
    """Advance along the chord. A dead end invalidates the entire tentative leg."""
    direction = v[dst] - v[src]
    path = [src]
    visited = {src}
    while path[-1] != dst:
        a = path[-1]
        nb = g.indices[g.indptr[a]:g.indptr[a + 1]]
        if dst in nb:
            return path + [dst]
        nb = nb[allowed[nb] & (((v[nb] - v[a]) @ direction) > 0)]
        if not len(nb):
            return None
        distance = np.linalg.norm(np.cross(v[nb] - v[src], direction), axis=1)
        b = int(nb[distance.argmin()])
        if b in visited:
            return None
        path.append(b)
        visited.add(b)
    return path


def _selection_path(v: np.ndarray, g: _Graph, ids: List[int], allowed: np.ndarray,
                    *, mode: str) -> Tuple[List[int], List[int]]:
    # CAD 1800bc070 has two distinct branches. The greedy retry uses ordinary
    # edge lengths and restarts at the original source, never at the dead end.
    if mode not in ("gaussian", "greedy"):
        raise MarginLineError("selection mode must be gaussian or greedy")
    if not allowed[ids].all():
        raise MarginLineError("selection sample outside permitted region")
    weights = _selection_weights(v, v[ids]) if mode == "gaussian" else None
    free = allowed.copy()
    free[ids] = False
    loop: List[int] = []
    retries = []
    for i, a in enumerate(ids):
        b = ids[(i + 1) % len(ids)]
        free[a] = free[b] = True
        path = _greedy_leg(v, g, free, a, b) if mode == "greedy" else None
        if path is None:
            if mode == "greedy":
                retries.append(i)
            path = _shortest_path(g, g.elen, free[g.eu] & free[g.ev], a, b, destination_weight=weights)
        if path is None:
            raise MarginLineError(f"unreachable selection leg {i}")
        free[path] = False
        loop.extend(path[:-1])
    return loop, retries


def project_selection_loop(vertices: Any, faces: Any, sample_ids: Any, *, axis: Any,
                           mode: str) -> Tuple[np.ndarray, List[int]]:
    """Follow an ordered sparse loop on one sheet. Return vertex IDs and retried leg indices."""
    v, f = _check_mesh(vertices, faces)
    ids = np.asarray(sample_ids)
    if (ids.ndim != 1 or ids.dtype.kind not in "iu" or len(ids) < 3 or ids.min() < 0
            or ids.max() >= len(v) or len(np.unique(ids)) != len(ids)):
        raise MarginLineError("invalid or repeated selection sample IDs")
    ax = _axis_unit(axis)
    _check_simple_projection(v[ids], ax)
    region = _analyse_region(v, f, ids, None)
    loop, retries = _selection_path(v, _build_graph(v, region.F), ids.tolist(), region.in_comp, mode=mode)
    edges = np.column_stack((loop, np.roll(loop, -1)))
    return intersection_loop(v, edges, axis=ax), retries


def _axis_eps(V: np.ndarray) -> float:
    return 1e-9 * max(float(np.linalg.norm(V.max(axis=0) - V.min(axis=0))), 1e-12)


def _route_bsr(
    g: _Graph,
    h: np.ndarray,
    waypoints: List[int],
    allowed: np.ndarray,
    params: MarginParams,
    axis: np.ndarray,
    origin: np.ndarray,
    V: np.ndarray,
    notes: List[str],
) -> List[int]:
    n_pts = len(waypoints)
    edge_ok = allowed[g.eu] & allowed[g.ev]
    penalty = float(params.used_edge_penalty)
    used = np.zeros(len(g.eu), dtype=bool)

    def weights(c: float) -> np.ndarray:
        w = _bsr_edge_weights(g, h, c)
        w[used] *= penalty
        return w

    def add_used(path: List[int]) -> None:
        for a, b in zip(path[:-1], path[1:]):
            used[_edge_index(g, a, b)] = True

    if n_pts >= 3:
        # mỗi đoạn mang chỉ số k (waypoints[k] -> waypoints[k+1]); đoạn bị hoãn giữ NGUYÊN chỉ số, ghép theo k (không theo thứ tự pop)
        legs: List[Optional[List[int]]] = [None] * n_pts
        queue = deque((k, waypoints[k], waypoints[(k + 1) % n_pts]) for k in range(n_pts))
        counter = 0
        deadlocks = 0
        ctrl = set(waypoints)
        while queue:
            if counter >= _BSR_CHAIN_DEFER_FACTOR * len(queue):
                raise MarginLineError("ghép đoạn không hội tụ (đoạn bị hoãn quá giới hạn)")
            k, a, b = queue.popleft()
            deadlock = counter >= len(queue) + 1
            w = weights(params.c_single if deadlock else params.c_chain)
            path = _shortest_path(g, w, edge_ok, a, b)
            if path is None:
                raise MarginLineError("không có đường đi giữa hai điểm điều khiển liên tiếp")
            third = [v for v in path[1:-1] if v in ctrl and v != a and v != b]
            if third and not deadlock:
                queue.append((k, a, b))
                counter += 1
                continue
            if third:
                # A third anchor would be visited twice. Reproject the chain
                # with the other anchors blocked, then run all normal loop gates.
                notes.append("bsr_selection_gaussian_retry=ESTIMATED")
                return _selection_path(V, g, waypoints, allowed, mode="gaussian")[0]
            if deadlock:
                deadlocks += 1
            legs[k] = path
            add_used(path)
            counter = 0
        if deadlocks:
            notes.append("bsr_deadlock_segments=%d" % deadlocks)
        loop: List[int] = [waypoints[0]]
        for lp in legs:
            assert lp is not None
            loop.extend(lp[1:])
        return loop[:-1]
    if n_pts == 2:
        a, b = waypoints
        p1 = _shortest_path(g, weights(params.c_pair), edge_ok, a, b)
        if p1 is None:
            raise MarginLineError("không có đường đi giữa hai điểm điều khiển")
        add_used(p1)
        # ImplantVN: đoạn về không được chạm đỉnh trong của đoạn đi (BSR chỉ phạt cạnh; trên lưới sạch hai đoạn hay chạm đỉnh)
        blocked = np.zeros(g.n, dtype=bool)
        blocked[p1[1:-1]] = True
        ok2 = edge_ok & ~blocked[g.eu] & ~blocked[g.ev]
        p2 = _shortest_path(g, weights(params.c_pair), ok2, b, a)
        if p2 is None:
            raise MarginLineError("không có đường quay về (nhánh 2 điểm)")
        return p1 + p2[1:-1]
    # n_pts == 1: đường khép từ một điểm. Thân hàm BSR chưa xác minh -> dùng phủ kép theo số vòng quanh trục.
    # A legal loop through the snapped point cannot leave its axial range.
    # Prune before Dijkstra so a cheap detour around a channel or pole cannot
    # displace the valid cycle and return down the same chain of vertices.
    in_range = np.abs((V - V[waypoints[0]]) @ axis) <= params.max_axial_range_mm
    edge_ok &= in_range[g.eu] & in_range[g.ev]
    return _route_single_point(g, _bsr_edge_weights(g, h, params.c_single), edge_ok, waypoints[0], axis, origin, V)


def _route_single_point(
    g: _Graph, w: np.ndarray, edge_ok: np.ndarray, v0: int, axis: np.ndarray, origin: np.ndarray, V: np.ndarray
) -> List[int]:
    """Chu trình rẻ nhất qua v0 có số vòng quấn quanh trục = +1 (đồ thị phủ 2 lớp, mặt cắt ở nửa mặt phẳng
    đối diện v0). Không dùng mẹo 'chu trình ngắn nhất' vì nó luôn suy biến thành tam giác quanh v0."""
    rel = V - origin
    rel_ax = rel - np.outer(rel @ axis, axis)
    r0 = rel_ax[v0]
    if np.linalg.norm(r0) <= 0:
        raise MarginLineError("điểm điều khiển nằm trên trục: không xác định góc")
    on_axis = np.linalg.norm(rel_ax, axis=1) <= _axis_eps(V)
    edge_ok = edge_ok & ~on_axis[g.eu] & ~on_axis[g.ev]  # góc không xác định tại trục
    e1 = r0 / np.linalg.norm(r0)
    e2 = np.cross(axis, e1)
    theta = np.arctan2(rel_ax @ e2, rel_ax @ e1)
    sel = np.flatnonzero(edge_ok)
    a, b = g.eu[sel], g.ev[sel]
    d = theta[b] - theta[a]
    cross_ab = np.where(d > math.pi, -1, np.where(d < -math.pi, 1, 0))  # a->b
    n = g.n
    rows: List[np.ndarray] = []
    cols: List[np.ndarray] = []
    vals: List[np.ndarray] = []
    ww = w[sel]
    for (s, t, delta) in ((a, b, cross_ab), (b, a, -cross_ab)):
        for lay in (0, 1):
            nxt = lay + delta
            ok = (nxt >= 0) & (nxt <= 1)
            rows.append(lay * n + s[ok])
            cols.append(nxt[ok] * n + t[ok])
            vals.append(ww[ok])
    gm = sparse.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(2 * n, 2 * n)
    )
    dist, pred = csgraph.dijkstra(gm, directed=True, indices=v0, return_predecessors=True)
    target = n + v0
    if not math.isfinite(float(dist[target])):
        raise MarginLineError("không có chu trình quấn quanh trục qua điểm điều khiển")
    path = [target]
    while path[-1] != v0:
        p = int(pred[path[-1]])
        if p < 0:
            raise MarginLineError("không dựng lại được chu trình")
        path.append(p)
    path.reverse()
    verts = [p % n for p in path]
    return verts[:-1]


def _join_ring(choices, radius, depth, strength):
    """DentCraft 70882f9 margin.rs, cyclic ridge costs including the closing seam."""
    sectors = np.array([s for s, ids in enumerate(choices) if ids])
    if len(sectors) < 24 or np.diff(np.r_[sectors, sectors[0] + 36]).max() > 7:
        raise MarginLineError("insufficient shoulder coverage around top click")
    ids = np.array([i for group in choices for i in group])
    sector = np.repeat(np.arange(36), [len(group) for group in choices])
    reward = np.concatenate([strength[group] / strength[group].max() for group in choices if group])
    unary = -reward - 0.6 * depth[ids]
    # Unroll one turn as a DAG. Try each possible first peak, keeping the
    # cheapest chain ending at each peak and charging skipped non-empty sectors.
    rank = np.searchsorted(sectors, sector)
    best, ring = math.inf, None
    for first in np.flatnonzero(sector < 7):
        nodes = np.r_[first, np.flatnonzero(sector > sector[first]), first]
        s = sector[nodes].copy()
        s[-1] += 36
        ranks = rank[nodes].copy()
        ranks[-1] += len(sectors)
        peaks = ids[nodes]
        score = np.full(len(nodes), np.inf)
        score[0] = 0.0
        pred = np.full(len(nodes), -1)
        for j in range(1, len(nodes)):
            prev = np.flatnonzero((s[:j] < s[j]) & (s[:j] >= s[j] - 7))
            steps = s[j] - s[prev]
            dr = radius[peaks[j]] - radius[peaks[prev]]
            dz = depth[peaks[j]] - depth[peaks[prev]]
            cost = score[prev] + 3 * (dr**2 + dz**2) / steps + 4 * (ranks[j] - ranks[prev] - 1)
            cost[(abs(dr) > 1 + 0.3 * (steps - 1)) | (abs(dz) > steps)] = np.inf
            if len(prev):
                k = int(cost.argmin())
                pred[j], score[j] = prev[k], cost[k] + unary[nodes[j]]
        if score[-1] < best:
            chain = []
            j = len(nodes) - 1
            while j > 0:
                j = pred[j]
                chain.append(int(peaks[j]))
            if len(chain) >= 24:
                best, ring = score[-1], chain[::-1]
    if ring is None:
        raise MarginLineError("no continuous ring of shoulder ridges")
    return ring


def _wall_profile(tri, axis, radial, limit):
    """Nearest radial intersection at each DentCraft 0.25 mm axial sample."""
    a, b, c = tri.transpose(1, 0, 2)
    ab, ac = b - a, c - a
    normal = np.cross(ab, ac)
    denom = normal @ radial
    keep = denom != 0
    normal = normal[keep]
    depths = np.arange(1, int(limit / 0.25) + 1) * 0.25
    delta = -depths[:, None, None] * axis - a[keep]
    cross = np.cross(radial, delta)
    u = (cross * ac[keep]).sum(axis=2) / denom[keep]
    v = -(cross * ab[keep]).sum(axis=2) / denom[keep]
    # Use the same nonzero determinant as the barycentric tests. Recomputing
    # it after normalization can round a grazing intersection to zero.
    t = -(delta * normal).sum(axis=2) / denom[keep]
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    t[(u < 0) | (v < 0) | (u + v > 1) | (t <= 0)] = np.inf
    if not t.shape[1]:
        return np.empty((0, 4))
    hit = t.argmin(axis=1)
    r = t.min(axis=1)
    return np.column_stack((depths, r, normal[hit] @ axis, normal[hit] @ radial))[(r >= 0.3) & (r < 8)]


def _wall_band(profile, max_axial, min_radial, limit):
    good = (abs(profile[:, 2]) < max_axial) & (profile[:, 3] > min_radial)
    for i in range(3, len(profile)):
        if good[i - 3:i + 1].all():
            top = profile[i, 0] + 0.5
            for j in range(i + 1, len(profile)):
                dz, dr = profile[j - 2, :2] - profile[j - 4, :2]
                slope = np.clip(dr / dz, -0.6, 0.6)
                z, r = profile[j - 2, :2]
                if profile[j, 1] > r + slope * (profile[j, 0] - z) + 0.3:
                    return top, profile[j, 0] + 0.5, r + 1.1
            return top, limit, profile[-1, 1] + 1.1
    return None


_WALL_BANDS = ((0.65, 0.5), (0.9, 0.3))  # DentCraft STEEP_WALL, TAPERED_WALL


def _is_cap_click(v, in_comp, start, axis, origin, snap):
    """Look for a rise steeper than the shallowest wall above the click.

    Search the whole disk out to the click, including its snap neighbourhood.
    The axis may pass through a screw channel or through a gap in the sampling.
    For a wall whose normal has axial component c, rise/run = sqrt(1-c²)/c.
    A tilted cap can rise across the disk without any such wall.
    """
    radius = np.linalg.norm(np.cross(v - origin, axis), axis=1)
    # A central click can see the steep sides of a fossa within the snap
    # patch. It cannot anchor a peripheral ridge around this axis.
    if radius[start] <= snap:
        return True
    disk = in_comp & (radius <= radius[start] + snap)
    delta = v[disk] - v[start]
    run = np.linalg.norm(np.cross(delta, axis), axis=1)
    c = _WALL_BANDS[-1][0]
    # Height above snap noise and wall slope are independent requirements.
    # Adding the noise allowance to the rise hides short walls across a ledge.
    return not np.any(delta @ axis > np.maximum(snap, run * (math.sqrt(1 - c * c) / c)))


def _check_single_ridge(points, axis, origin, snap, loop, adj, curvature):
    """Reject local excursions even if the *mean* curvature looks convex."""
    # DentCraft margin_smooth.rs PEAK_REACH_MM. Compare in radius and
    # height at equal arc distances, independent of mesh subdivision.
    reach = 0.75
    arc = np.cumsum(np.linalg.norm(points - np.roll(points, 1, axis=0), axis=1))
    rel = points - origin
    profile = (np.linalg.norm(np.cross(rel, axis), axis=1), rel @ axis)
    offsets = arc[:, None] + np.array([-reach, reach])
    residual = [x - np.interp(offsets, arc, x, period=arc[-1]).mean(axis=1) for x in profile]
    if not np.any(np.hypot(*residual) > snap):
        return
    # A corner or step can bend a real ridge away from its chord. Require
    # a strictly convex crest above the off-loop one-ring all the way round.
    neighbors = adj[loop].tocoo()
    outside = ~np.isin(neighbors.col, loop)
    peaks = np.full(len(loop), -np.inf)
    np.maximum.at(peaks, neighbors.row[outside], curvature[neighbors.col[outside]])
    if not np.all(np.isfinite(peaks) & (curvature[loop] > np.maximum(peaks, 0))):
        raise MarginLineError("single-point loop deviates from the local ridge")


def _propose_pass(v, f, allowed, ridge, axis, center):
    """DentCraft margin.rs first pass, anchored to the supplied abutment axis."""
    rel = v - center
    depth = -(rel @ axis)
    radius = np.linalg.norm(np.cross(rel, axis), axis=1)
    u = np.cross(axis, np.eye(3)[np.argmin(abs(axis))])
    u /= np.linalg.norm(u)
    w = np.cross(axis, u)
    step = math.tau / 36
    sector = np.floor(np.arctan2(rel @ w, rel @ u) / step).astype(int) % 36
    local = allowed & (radius <= 8)
    limit = np.clip(0.75 * depth[local].max(initial=0), 6, 12)
    eligible = local & (radius >= 0.5) & (depth >= 0.3) & (depth <= limit) & (ridge > 0)
    profiles = []
    for s in range(36):
        angle = (s + 0.5) * step
        radial = u * math.cos(angle) + w * math.sin(angle)
        side = (rel @ np.cross(axis, radial))[f]
        cut = (side.min(axis=1) <= 0) & (side.max(axis=1) >= 0)
        profiles.append(_wall_profile(rel[f[cut]], axis, radial, limit))
    for wall in _WALL_BANDS:
        choices = [[] for _ in profiles]
        for s, profile in enumerate(profiles):
            band = _wall_band(profile, *wall, limit)
            if band is None:
                continue
            top, bottom, outer = band
            ids = np.flatnonzero(eligible & (sector == s) & (depth >= top)
                                 & (depth <= bottom) & (radius <= outer))
            peaks = choices[s]
            for i in ids[np.argsort(-ridge[ids], kind="stable")]:
                if peaks and (ridge[i] < 0.05 * ridge[peaks[0]] or len(peaks) == 24):
                    break
                if all(math.hypot(radius[i] - radius[j], depth[i] - depth[j]) > 0.35 for j in peaks):
                    peaks.append(i)
        try:
            return _join_ring(choices, radius, depth, ridge)
        except MarginLineError:
            if wall == _WALL_BANDS[-1]:
                raise


def _route_dentcraft(
    V: np.ndarray,
    g: _Graph,
    ridge: np.ndarray,
    waypoints: List[int],
    allowed: np.ndarray,
    boundary: np.ndarray,
    neighborhood: np.ndarray,
    params: MarginParams,
    notes: List[str],
) -> List[int]:
    if len(waypoints) < 3:
        raise MarginLineError("cost_model='dentcraft' cần >= 3 điểm điều khiển (như DentCraft)")
    strengths = np.sort(np.maximum(ridge[neighborhood], 0.0))
    scale = float(strengths[len(strengths) * 95 // 100]) if len(strengths) else 0.0
    sharp = _DC_SHARPNESS_TARGET / scale if scale > 1e-9 else 0.0
    cost = np.maximum(np.exp(-sharp * np.maximum(ridge, 0.0)), _DC_COST_FLOOR)
    cost[boundary] = 1.0
    w_ridge = g.elen * (params.c_chain + 0.5 * (cost[g.eu] + cost[g.ev]))
    w_geo = g.elen * (params.c_chain + 1.0)
    blocked = np.zeros(g.n, dtype=bool)
    blocked[waypoints] = True
    base_ok = allowed[g.eu] & allowed[g.ev]
    loop: List[int] = []
    n_pts = len(waypoints)

    def length(p: List[int]) -> float:
        return float(sum(np.linalg.norm(V[a] - V[b]) for a, b in zip(p[:-1], p[1:])))

    for leg in range(n_pts):
        a, b = waypoints[leg], waypoints[(leg + 1) % n_pts]
        keep = base_ok & ~((blocked[g.eu] & (g.eu != a) & (g.eu != b)) | (blocked[g.ev] & (g.ev != a) & (g.ev != b)))
        path = _shortest_path(g, w_ridge, keep, a, b)
        if path is None:
            raise MarginLineError("không có đường đi cho đoạn %d (điểm điều khiển bị chặn)" % (leg + 1))
        short = _shortest_path(g, w_geo, keep, a, b)
        if short is not None and length(path) > _DC_DETOUR_FACTOR * length(short) + _DC_DETOUR_SLACK_MM:
            path = short
            notes.append("dentcraft_geodesic_fallback_leg=%d" % (leg + 1))
        blocked[path[:-1]] = True
        loop.extend(path[:-1])
    return loop


# --------------------------------------------------------------------------------------------------
# Kiểm tra đường và API chính
# --------------------------------------------------------------------------------------------------
def _loop_angles(V: np.ndarray, loop: List[int], axis: np.ndarray, origin: np.ndarray) -> np.ndarray:
    rel = V[loop] - origin
    rel = rel - np.outer(rel @ axis, axis)
    if np.any(np.linalg.norm(rel, axis=1) <= _axis_eps(V)):
        raise MarginLineError("đường biên đi qua trục: góc quanh trục không xác định")
    helper = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = helper - axis * (helper @ axis)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    th = np.arctan2(rel @ e2, rel @ e1)
    dth = np.diff(np.concatenate([th, th[:1]]))
    return (dth + math.pi) % (2 * math.pi) - math.pi


def _polygon_self_intersects(P3: np.ndarray, axis: np.ndarray) -> bool:
    """Kiểm tự cắt/chạm của đa giác chiếu lên mặt phẳng vuông góc ``axis`` (cặp cạnh không kề; chạm = cắt; như
    ``validate_trace_curve``/``Polygon::new`` của DentCraft, epsilon theo kích thước)."""
    helper = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = helper - axis * (helper @ axis)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    P = np.stack([P3 @ e1, P3 @ e2], axis=1)
    n = len(P)
    A, B = P, np.roll(P, -1, axis=0)
    scale = float(np.linalg.norm(P.max(axis=0) - P.min(axis=0)))
    eps = scale * scale * 1e-12

    def perp(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]

    for i in range(n):
        j = np.arange(i + 2, n)
        j = j[(j + 1) % n != i]
        if len(j) == 0:
            continue
        a, b, c, d = A[i], B[i], A[j], B[j]
        ab = [perp(b - a, c - a), perp(b - a, d - a)]
        cd = [perp(d - c, a - c), perp(d - c, b - c)]
        box = ~(
            (np.maximum(a[0], b[0]) < np.minimum(c[:, 0], d[:, 0]))
            | (np.maximum(c[:, 0], d[:, 0]) < min(a[0], b[0]))
            | (np.maximum(a[1], b[1]) < np.minimum(c[:, 1], d[:, 1]))
            | (np.maximum(c[:, 1], d[:, 1]) < min(a[1], b[1]))
        )
        s1 = ((ab[0] <= eps) & (ab[1] >= -eps)) | ((ab[1] <= eps) & (ab[0] >= -eps))
        s2 = ((cd[0] <= eps) & (cd[1] >= -eps)) | ((cd[1] <= eps) & (cd[0] >= -eps))
        if np.any(box & s1 & s2):
            return True
    return False


def _check_simple_projection(points: np.ndarray, axis: np.ndarray) -> None:
    rel = points - points[0]
    projected = rel - np.outer(rel @ axis, axis)
    edges = np.roll(projected, -1, axis=0) - projected
    if (np.any(np.linalg.norm(edges, axis=1) == 0)
            or not np.any(np.cross(edges, np.roll(edges, 1, axis=0)) @ axis)
            or _polygon_self_intersects(projected, axis)):
        raise MarginLineError("đường biên tự cắt trên hình chiếu 2D dọc trục (cung ngược/đè lên nhau)")


def waxup_opposites(points: Any, *, axis: Any) -> Tuple[np.ndarray, int]:
    """Sample a cyclic waxup at phase i/n + 1/2 and find its lowest pair midpoint.

    As in CAD 1800caf10 the phase is the sample parameter. Odd counts need
    interpolation between two samples, including across the seam. Dotting with
    the directed local axis avoids an undefined rotation axis at antiparallel.

    Heights are evaluated after centering at the loop centroid with tie band
    ``tol = 2**-53 * (16384 + 64 * max|p - centroid| + 16 * |centroid|)`` in
    ``CBCT_LPS`` mm; pair height sums ``H_i`` within ``min(H) + tol`` tie-break
    to the smallest index ``i`` (CAD 1800cab60 first-minimum rule). Verified
    SE(3) invariance domain matching ``prosthetic_bsr_observed.json``
    (``min_perimeter_mm = 1.0`` to ``max_perimeter_mm = 45.0``, loop radii
    ``R = 0.16..7.2 mm``, loop centers ``|centroid| <= 300 mm``, rigid
    translations ``||t|| <= 1000 mm`` including axis-parallel translations, and
    ``SO(3)`` rotation roundtrips): preserves exact height ties while separating
    height-sum differences ``> tol`` (including ``z[1] = -1e-11 mm`` across
    ``n >= 3`` at ``R = 3 mm``); height-sum differences inside ``[0, tol]`` are
    treated as ties, and ``||t|| >> 1e3 mm`` is bounded by IEEE-754 float64.
    """
    p = np.asarray(points, dtype=float)
    if p.ndim != 2 or p.shape[1] != 3 or len(p) < 3 or not np.isfinite(p).all():
        raise MarginLineError("invalid waxup samples")
    ax = _axis_unit(axis)
    _check_simple_projection(p, ax)
    return _opposite_pairs(p, ax)


def _opposite_pairs(p: np.ndarray, axis: np.ndarray) -> Tuple[np.ndarray, int]:
    half = len(p) // 2
    opposite = np.roll(p, -half, axis=0)
    if len(p) % 2:
        opposite = 0.5 * opposite + 0.5 * np.roll(opposite, -1, axis=0)
    # Decompose the IEEE-754 float64 tie band in CBCT_LPS (mm) into the
    # ||t|| <= 1000 mm roundtrip floor (16384 * u ~ 1.82e-12 mm), intrinsic
    # loop radius rounding (64 * u * r), and current world-offset rounding
    # (16 * u * |centroid|), preserving exact ties across off-origin loops and
    # small K21 perimeters (>= 1.0 mm) while separating 1e-11 mm non-ties.
    centroid = p.mean(axis=0)
    rel = p - centroid
    opp_rel = np.roll(rel, -half, axis=0)
    if len(p) % 2:
        opp_rel = 0.5 * (opp_rel + np.roll(opp_rel, -1, axis=0))
    heights = (rel + opp_rel) @ axis
    low = int(np.argmin(heights))
    u = np.finfo(float).eps / 2.0
    radius = float(np.linalg.norm(rel, axis=1).max())
    centroid_norm = float(np.linalg.norm(centroid))
    tol = u * (16384.0 + 64.0 * radius + 16.0 * centroid_norm)
    low = int(np.flatnonzero(heights <= heights[low] + tol)[0])
    return opposite, low


def _validate_loop(
    loop: List[int],
    g: _Graph,
    V: np.ndarray,
    boundary: np.ndarray,
    axis: np.ndarray,
    origin: np.ndarray,
    params: MarginParams,
) -> float:
    if len(loop) < 3:
        raise MarginLineError("đường khép kín có < 3 đỉnh")
    if len(set(loop)) != len(loop):
        raise MarginLineError("đường biên tự cắt/chạm chính nó (đỉnh lặp)")
    if boundary[loop].any():
        raise MarginLineError("đường biên đi qua đỉnh biên của mesh hở")
    total = 0.0
    n = len(loop)
    for i in range(n):
        a, b = loop[i], loop[(i + 1) % n]
        _edge_index(g, a, b)  # ném lỗi nếu không phải cạnh
        total += float(np.linalg.norm(V[a] - V[b]))
    if not math.isfinite(total) or total <= 0:
        raise MarginLineError("chiều dài đường biên không hợp lệ")
    if not (params.min_perimeter_mm <= total <= params.max_perimeter_mm):
        raise MarginLineError(
            "chu vi %.4g mm ngoài [%g, %g]" % (total, params.min_perimeter_mm, params.max_perimeter_mm)
        )
    rel = V[loop] - origin
    axial = rel @ axis
    if float(axial.max() - axial.min()) > params.max_axial_range_mm:
        raise MarginLineError(
            "đường biên dao động/leo dọc trục %.4g mm > max_axial_range_mm=%g (leo mặt nhai/góc lõm?)"
            % (float(axial.max() - axial.min()), params.max_axial_range_mm)
        )
    _check_simple_projection(V[loop], axis)
    dth = _loop_angles(V, loop, axis, origin)  # trục + tâm do người dùng/abutment cung cấp, không phải tâm của vòng
    if abs(abs(float(dth.sum())) - 2 * math.pi) > 1e-6:
        raise MarginLineError("đường không quấn đúng một vòng quanh trục đã cho")
    if float(np.abs(dth).sum()) > 2 * math.pi * (1.0 + params.max_angle_excess) + 1e-6:
        raise MarginLineError("đường zigzag/quay lui quanh trục (tổng |dtheta| vượt 2pi(1+max_angle_excess))")
    return total


def _quality(
    V: np.ndarray, g: _Graph, loop: List[int], h: np.ndarray, allowed: np.ndarray, boundary: np.ndarray,
    params: MarginParams,
) -> Dict[str, Any]:
    """Cờ chất lượng (không phải ngưỡng chấp nhận lâm sàng): độ lệch tới vùng |H| cao và đường vòng quanh lỗ."""
    habs = np.abs(h)
    cand = np.flatnonzero(allowed)
    thr = float(np.quantile(habs[cand], 0.9))
    high = cand[habs[cand] >= thr]
    d, _ = cKDTree(V[high]).query(V[loop])
    q: Dict[str, Any] = {
        "high_curvature_quantile": 0.9,
        "max_dist_to_high_curvature_mm": float(d.max()),
        "mean_dist_to_high_curvature_mm": float(d.mean()),
        "flag_far_from_high_curvature": bool(d.max() > params.ridge_dev_flag_mm),
        "loop_mean_signed_h": float(h[loop].mean()),
        "flag_loop_mostly_concave": bool(float(h[loop].mean()) < 0.0),
    }
    adj = sparse.csr_matrix((np.ones(len(g.indices)), g.indices, g.indptr), shape=(g.n, g.n))
    if boundary.any():
        near = (adj @ boundary.astype(float))[loop] > 0
        bd, _ = cKDTree(V[boundary]).query(V[loop])
        el = np.linalg.norm(V[loop] - V[np.roll(loop, -1)], axis=1)
        # gần lỗ: có đỉnh vòng kề đỉnh biên, hoặc cách biên <= 2 x max(cạnh vòng trung vị, ridge_dev_flag_mm) (vòng có thể đã đi vòng quanh lỗ; không lâm sàng)
        q["flag_loop_touches_hole_ring"] = bool(near.any() or bd.min() <= 2.0 * max(float(np.median(el)), params.ridge_dev_flag_mm))
        q["min_dist_to_boundary_mm"] = float(bd.min())
    else:
        q["flag_loop_touches_hole_ring"] = False
        q["min_dist_to_boundary_mm"] = None
    return q


def trace_margin_line(
    V: Any,
    F: Any,
    control_points: Any,
    params: MarginParams,
    *,
    axis: Any,
    axis_origin: Any,
    control_vertex_ids: Any = None,
    normals_outward: Optional[bool] = None,
) -> MarginLineResult:
    """Dò đường margin khép kín qua các điểm điều khiển (tọa độ 3D trên/gần mesh, hoặc chỉ số đỉnh).

    ``control_points``: (n,3) hoặc None khi dùng ``control_vertex_ids`` (chỉ số đỉnh của mesh gốc, như BSR).
    ``axis`` + ``axis_origin``: BẮT BUỘC, do người dùng/abutment cung cấp (không suy từ vòng). Vòng phải quấn đúng một
    lần quanh trục, tổng |dtheta| <= 2pi(1+max_angle_excess), chu vi trong [min_perimeter_mm, max_perimeter_mm]; vi phạm
    -> lỗi. Nhánh 1 điểm (BSR chưa xác minh) định nghĩa vòng khép là chu trình rẻ nhất quấn một lần quanh trục này;
    Với 1 click trên mặt nhai, axis hướng về mặt nhai, đề xuất waypoint theo DentCraft trước khi nối.
    Với cost_model="dentcraft" và click trực tiếp lên bờ, n >= 3.
    Thứ tự điểm điều khiển là thứ tự đi quanh vòng. Pháp tuyến: thành phần KÍN tự định hướng ra ngoài bằng thể tích có dấu
    (lật mặt nếu cần; ``result.F`` là bản đã lật). Thành phần HỞ: không suy hướng từ hình học (viền nướu dốc làm
    heuristic thông lượng sai) -> BẮT BUỘC ``normals_outward`` (True: mặt đã hướng ra ngoài; False: lật), nếu không lỗi.
    """
    if not isinstance(params, MarginParams):
        raise MarginLineError("params phải là MarginParams")
    params.validate()
    v0, f0 = _check_mesh(V, F)
    n_orig = len(v0)
    if (control_points is None) == (control_vertex_ids is None):
        raise MarginLineError("chỉ định đúng một trong control_points hoặc control_vertex_ids")
    pts: Optional[np.ndarray] = None
    ids: Optional[np.ndarray] = None
    if control_points is not None:
        try:
            pts = np.asarray(control_points, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise MarginLineError(f"control_points không chuyển được sang số thực: {exc}") from exc
        if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 1:
            raise MarginLineError("control_points phải có shape (n, 3), n >= 1")
        if not np.all(np.isfinite(pts)):
            raise MarginLineError("control_points chứa NaN hoặc vô cực")
        n_ctrl = len(pts)
    else:
        raw = np.asarray(control_vertex_ids)
        if raw.ndim != 1 or len(raw) < 1 or raw.dtype == bool or not np.issubdtype(raw.dtype, np.integer):
            raise MarginLineError("control_vertex_ids phải là mảng 1 chiều số nguyên, >= 1 phần tử")
        if int(raw.min()) < 0 or int(raw.max()) >= n_orig:
            raise MarginLineError("control_vertex_ids ngoài phạm vi đỉnh")
        ids = raw.astype(np.int64)
        n_ctrl = len(ids)
    if len(set((ids if ids is not None else np.arange(n_ctrl)).tolist())) != n_ctrl:
        raise MarginLineError("điểm điều khiển trùng nhau")
    try:
        ax = np.asarray(axis, dtype=np.float64)
        org = np.asarray(axis_origin, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise MarginLineError(f"axis/axis_origin không chuyển được sang số thực: {exc}") from exc
    ax = _axis_unit(ax)
    if org.shape != (3,) or not np.all(np.isfinite(org)):
        raise MarginLineError("axis_origin phải là điểm 3 hữu hạn")
    if params.cost_model == "dentcraft" and n_ctrl == 2:
        raise MarginLineError("cost_model='dentcraft' cần >= 3 điểm điều khiển")

    # subdivision (hình học không đổi)
    n_sub = 0
    if params.subdivision_max_edge_mm is not None:
        if len(f0) > params.max_faces:
            raise MarginLineError("mesh đã vượt max_faces trước subdivision")
        v, f, n_sub = subdivide_long_edges(v0, f0, float(params.subdivision_max_edge_mm), max_faces=params.max_faces)
    else:
        v, f = v0, f0
        if len(f) > params.max_faces:
            raise MarginLineError("số mặt vượt max_faces")
    n = len(v)

    # điểm điều khiển -> đỉnh khởi đầu
    tree = cKDTree(v)
    vf = _vertex_face_lists(f, n)
    start: List[int] = []
    if pts is not None:
        for p in pts:
            vid, dist = _closest_face_vertex(v, f, tree, vf, p)
            if not 0 <= vid < n or not math.isfinite(dist) or dist < 0:
                raise MarginLineError("invalid nearest vertex or distance")
            if dist > params.max_control_distance_mm:
                raise MarginLineError(
                    f"điểm điều khiển ngoài mesh: cách mặt {dist:.4g} mm > {params.max_control_distance_mm:g}"
                )
            start.append(vid)
    else:
        start = [int(i) for i in ids]  # type: ignore[union-attr]
    start_arr = np.asarray(start, dtype=np.int64)
    region = _analyse_region(v, f, start_arr, normals_outward)
    if not region.orientation_verified:
        raise MarginLineError(
            "mesh hở: hướng pháp tuyến không xác minh được từ hình học; truyền normals_outward=True/False (dấu độ cong và "
            "gờ lồi/lõm phụ thuộc hướng)"
        )
    f = region.F  # chỉ mặt thành phần chứa điểm điều khiển, đã định hướng ra ngoài
    boundary = region.boundary
    in_comp = region.in_comp
    allowed = in_comp & ~boundary
    rel0 = v - org
    allowed &= np.linalg.norm(rel0 - np.outer(rel0 @ ax, ax), axis=1) > _axis_eps(v)  # đỉnh trên trục: góc không xác định
    # nếu đỉnh gần nhất là đỉnh biên: thử đỉnh không biên gần nhất trong cùng mặt; nếu vẫn không -> lỗi
    for i, s in enumerate(start):
        if boundary[s]:
            raise MarginLineError(f"điểm điều khiển {i + 1} rơi vào đỉnh biên của mesh hở")

    g = _build_graph(v, region.F)
    notes: List[str] = []
    h_vals, areas = mean_curvature_meyer(v, region.F, area_mode=params.area_mode, convention=params.h_convention)
    h_mean = h_vals if params.h_convention == "mean" else 0.5 * h_vals  # k1 dự phòng DentCraft luôn theo H = (k1+k2)/2
    comp_nan = np.isnan(h_vals) & in_comp
    if comp_nan.any():
        raise MarginLineError(
            "độ cong không xác định tại %d đỉnh (diện tích đỉnh <= 0; area_mode=%s)" % (int(comp_nan.sum()), params.area_mode)
        )
    if not np.all(np.isfinite(h_vals[in_comp])):
        raise MarginLineError("độ cong chứa giá trị không hữu hạn")

    adj = sparse.csr_matrix((np.ones(len(g.indices)), g.indices, g.indptr), shape=(n, n))
    deg = np.diff(g.indptr).astype(float)
    proposal = n_ctrl == 1 and _is_cap_click(v, in_comp, start[0], ax, org, params.snap_radius_mm)
    if proposal:
        ridge = _dentcraft_ridge_strength(v, f, g, h_mean)
        center = org + ax * ((v[start[0]] - org) @ ax)
        waypoints = _propose_pass(v, f, allowed, ridge, ax, center)
        notes.append("dentcraft_propose_pass=ESTIMATED")
        neighborhood = np.flatnonzero(allowed & (cKDTree(v[waypoints]).query(v)[0] <= 0.5))
    elif params.cost_model == "bsr":
        score = (h_vals + adj @ h_vals) / (1.0 + deg)  # H trung bình đỉnh + 1-ring
        convex = params.ridge_sign == "convex"
        waypoints = [_snap(v, g, s, params.snap_radius_mm, score, allowed, convex) for s in start]
        ridge = None
        neighborhood = None
    else:
        ridge = _dentcraft_ridge_strength(v, region.F, g, h_mean)
        waypoints = [_snap(v, g, s, params.snap_radius_mm, ridge, allowed, True) for s in start]  # có dấu: chỉ gờ lồi
        # vùng lân cận để chuẩn hóa phân vị 95: mảng liên thông trong bán kính snap quanh các điểm (không cầu Euclid)
        nb = np.zeros(n, dtype=bool)
        for s in start:
            nb[_ball_patch(v, g, s, params.snap_radius_mm)] = True
        neighborhood = np.flatnonzero(nb & allowed)
    if len(set(waypoints)) != len(waypoints):
        raise MarginLineError("hai điểm điều khiển snap về cùng một đỉnh")

    if params.cost_model == "bsr":
        hw = np.maximum(h_vals, 0.0) if params.ridge_sign == "convex" else h_vals
        loop = _route_bsr(g, hw, waypoints, allowed, params, ax, org, v, notes)
        if n_ctrl == 1 and not proposal and params.ridge_sign == "abs":
            # |H| can reward a shortcut from the snapped shoulder to the
            # opposite (concave) ridge after subdivision. In a one-click trace
            # the snapped one-ring is the only indication of the intended sign.
            sign = np.sign(score[waypoints[0]])
            if sign * h_vals[loop].mean() < 0:
                notes.append("single_point_retry_snap_sign=ESTIMATED")
                signed = np.maximum(sign * h_vals, 0.0)
                loop = _route_bsr(g, signed, waypoints, allowed, params, ax, org, v, notes)
                if sign * h_vals[loop].mean() <= 0:
                    raise MarginLineError("single-point loop left the selected ridge")
    else:
        loop = _route_dentcraft(v, g, ridge, waypoints, allowed, boundary, neighborhood, params, notes)  # type: ignore[arg-type]
    length = _validate_loop(loop, g, v, boundary, ax, org, params)
    if n_ctrl == 1:
        if h_vals[loop].mean() <= 0:
            raise MarginLineError("single-point margin requires a convex ridge")
        _check_single_ridge(v[loop], ax, org, params.snap_radius_mm, loop, adj, h_vals)
    if proposal:
        _validate_loop(loop, g, v, boundary, ax, v[start[0]], params)
        # Removing the loop must isolate the clicked cap from the rest of the scan.
        remaining = in_comp.copy()
        remaining[loop] = False
        count, labels = csgraph.connected_components(adj[remaining][:, remaining], directed=False)
        if count != 2 or not remaining[start[0]]:
            raise MarginLineError("proposed margin does not separate two regions")
        cap = labels == labels[np.count_nonzero(remaining[:start[0]])]
        if boundary[remaining][cap].any():
            raise MarginLineError("proposed cap touches an open scan boundary")
    quality = _quality(v, g, loop, h_vals, allowed, boundary, params)
    pts_out = v[np.asarray(loop, dtype=np.int64)]
    if not np.all(np.isfinite(pts_out)):
        raise MarginLineError("đường biên chứa NaN")

    prov = _provenance(params, v0, f0, n_sub, n_ctrl, region.orientation, notes)
    ring = np.asarray(loop, dtype=np.int64)
    quality.update(_partition_margin(v, f, ring))
    _, low = _opposite_pairs(pts_out, ax)
    quality["lowest_phase_pair_vertex_id"] = int(ring[low])
    prov["control_vertex_ids_before_snap"] = start
    prov["margin_mesh_sha256"] = _margin_digest(v, f, ring)
    return MarginLineResult(
        vertex_ids=ring,
        points=pts_out,
        length_mm=length,
        closed=True,
        V=v,
        F=f,
        n_original_vertices=n_orig,
        snapped_vertex_ids=np.asarray(waypoints, dtype=np.int64),
        provenance=prov,
        quality=quality,
    )


def _provenance(
    params: MarginParams, v: np.ndarray, f: np.ndarray, n_sub: int, n_ctrl: int, orientation: str, notes: List[str]
) -> Dict[str, Any]:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(v).tobytes())
    h.update(np.ascontiguousarray(f).tobytes())
    prov: Dict[str, Any] = {
        "module": "ivn.margin_line",
        "version": MODULE_VERSION,
        "wp": "K21",
        "cost_model": params.cost_model,
        "params": params.to_dict(),
        "n_control_points": n_ctrl,
        "n_subdivision_vertices_added": n_sub,
        "input_mesh_sha256": h.hexdigest(),
        "normal_orientation": orientation,
        "run_notes": notes,
        "verification_level": "synthetic (phantom); chưa chạy trên IOS thật hoặc máy trạm",
        "not_for_clinical_use": True,
    }
    if params.cost_model == "bsr":
        prov["method"] = (
            "mô phỏng công thức margin line BSR (độ cong Meyer, trọng số cạnh, snap, phạt cạnh đã dùng, Dijkstra); "
            "KHÔNG phải chạy BlueSky"
        )
        prov["bsr_sources"] = [
            "BSP_CAD!0x180ca7df0 (operator)",
            "BSP_CAD!0x180cac6c0 (độ cong)",
            "BSP_CAD!0x180cac380 (trọng số cạnh)",
            "BSP_CAD!0x180cb0fb0 (snap)",
            "BSP_CAD!0x180cafcf0 (Dijkstra)",
        ]
        prov["deviations_from_bsr"] = [
            "area_mode=meyer_mixed dùng diện tích đỉnh Meyer đúng; BSR thực tế luôn Voronoi thuần do lỗi hàm diện tích",
            "nhánh 1 điểm: BSR chưa xác minh thân hàm; ImplantVN dùng phủ kép theo số vòng quanh trục",
            "ghép đoạn >= 3 điểm: trọng số dựng lại mỗi lần thử (BSR chỉ dựng lại ở lượt đầu và khi bế tắc)",
            "n == 2: hai đoạn dùng c_pair, đoạn thứ hai bị phạt cạnh đoạn thứ nhất; nhánh half-path của BSR chưa xác minh",
        ]
        prov["h_convention_note"] = "sum = đọc nguyên văn công thức BSR (kappa1+kappa2); mean = H giải tích 1/R"
    else:
        prov["method"] = "port numpy của DentCraft margin.rs / dentcraft-mesh (MIT OR Apache-2.0)"
        prov["dentcraft_commit"] = _DENTCRAFT_COMMIT
        prov["dentcraft_files"] = [
            "crates/dentcraft-design/src/margin.rs",
            "crates/dentcraft-mesh/src/curvature.rs",
            "crates/dentcraft-mesh/src/path.rs",
            "crates/dentcraft-mesh/src/smooth.rs",
        ]
        prov["not_ported"] = [
            "hành lang góc/chiều rộng quanh trục vòng (corridor_path allowed/monotone)",
            "propose refinement, follow/region, làm mịn và lấy mẫu lại polyline",
        ]
    return prov


# ==================================================================================================
# V2-100 (BSP-M7): Margin-Line Continuity & Discrete Menger Curvature QC
# ==================================================================================================
from collections.abc import Iterable as _Iterable_ml, Mapping as _Mapping_ml
from fractions import Fraction as _Fraction_ml

from ivn.phi_f06_guard import (
    PhiF06GuardError as _PhiF06GuardError_ml,
    validate_closed_failure_reasons as _validate_closed_failure_reasons_ml,
    validate_strict_dataclass_dict as _validate_strict_dataclass_dict_ml,
)

_ML_MAX_FINITE_MAGNITUDE = 1e30
_ML_MAX_CONTAINER_NODES = 2_000_000
_ML_MAX_CONTAINER_DEPTH = 8
_ML_F64_EPS = float(np.finfo(np.float64).eps)


def _ml_is_forbidden_uint64_dtype(dt: np.dtype) -> bool:
    return dt.kind == "u" and dt.itemsize == 8


_ML_ALLOWED_NUMPY_REAL_TYPES: Tuple[type, ...] = tuple(
    dict.fromkeys(
        t
        for t in (
            np.int8,
            np.int16,
            np.int32,
            np.int64,
            np.intc,
            np.int_,
            np.longlong,
            np.uint8,
            np.uint16,
            np.uint32,
            np.uintc,
            np.float16,
            np.float32,
            np.float64,
        )
        if not _ml_is_forbidden_uint64_dtype(np.dtype(t))
    )
)
_ML_ALLOWED_REAL_TYPES: Tuple[type, ...] = (int, float) + _ML_ALLOWED_NUMPY_REAL_TYPES
_ML_CONTINUITY_FAILURE_REASON_ALLOWLIST: Tuple[str, ...] = (
    "segment_length_exceeds_max",
    "curvature_exceeds_max",
    "loop_perimeter_below_min",
    "vertical_step_exceeds_max",
)
_ML_CONTINUITY_FAILURE_REASON_SET = frozenset(_ML_CONTINUITY_FAILURE_REASON_ALLOWLIST)
_ML_CONTINUITY_QC_FIELDS = frozenset(
    {
        "n_points",
        "perimeter_mm",
        "max_segment_length_mm_measured",
        "max_segment_length_mm_threshold",
        "max_curvature_inv_mm_measured",
        "mean_curvature_inv_mm_measured",
        "max_curvature_inv_mm_threshold",
        "min_loop_perimeter_mm_threshold",
        "max_vertical_step_mm_measured",
        "max_vertical_step_mm_threshold",
        "status",
        "passed",
        "failure_reasons",
        "measurement_label",
        "review_status",
        "requires_doctor_confirmation",
    }
)


def _ml_safe_fsum(values: Any) -> float:
    arr = np.asarray(values, dtype=np.float64).ravel()
    if arr.size == 0:
        return 0.0
    if not np.all(np.isfinite(arr)):
        raise MarginLineError("Phát hiện giá trị không hữu hạn khi cộng tổng hình học margin")
    if float(np.max(np.abs(arr))) > _ML_MAX_FINITE_MAGNITUDE * _ML_MAX_FINITE_MAGNITUDE:
        raise MarginLineError("Giá trị hình học margin vượt ngưỡng an toàn hữu hạn")
    try:
        total = float(math.fsum(arr.tolist()))
    except (OverflowError, ValueError) as exc:
        raise MarginLineError("Tràn số khi cộng tổng hình học margin") from exc
    if not math.isfinite(total):
        raise MarginLineError("Tổng hình học margin không hữu hạn")
    return total


def _ml_coerce_real_scalar(val: Any, name: str, *, allow_zero: bool = True, allow_negative: bool = True) -> float:
    if type(val) not in _ML_ALLOWED_REAL_TYPES:
        raise MarginLineError(f"{name}: yêu cầu số thực hợp lệ (từ chối bool/uint64/lớp con)")
    try:
        out = float(val)
    except (OverflowError, ValueError, TypeError) as exc:
        raise MarginLineError(f"{name}: tràn số hoặc không chuyển được sang float hữu hạn") from exc
    if not math.isfinite(out) or abs(out) > _ML_MAX_FINITE_MAGNITUDE:
        raise MarginLineError(f"{name}: giá trị phải hữu hạn trong phạm vi an toàn")
    if not allow_negative and out < 0.0:
        raise MarginLineError(f"{name}: giá trị phải >= 0")
    if not allow_zero and out <= 0.0:
        raise MarginLineError(f"{name}: giá trị phải > 0")
    return out


def _ml_materialize_real_nested(obj: Any, name: str, *, depth: int, counter: List[int]) -> Any:
    counter[0] += 1
    if counter[0] > _ML_MAX_CONTAINER_NODES:
        raise MarginLineError(f"{name}: số nút vùng chứa vượt giới hạn xử lý an toàn")
    if depth > _ML_MAX_CONTAINER_DEPTH:
        raise MarginLineError(f"{name}: độ sâu lồng nhau vượt giới hạn")
    if isinstance(obj, (str, bytes, bytearray, _Mapping_ml, set, frozenset)) or obj is None:
        raise MarginLineError(f"{name}: kiểu vùng chứa không hợp lệ")
    if type(obj) in _ML_ALLOWED_REAL_TYPES:
        return _ml_coerce_real_scalar(obj, name)
    if isinstance(obj, np.ndarray):
        if type(obj) is not np.ndarray:
            raise MarginLineError(f"{name}: không chấp nhận lớp con của ndarray")
        if (
            obj.dtype == np.dtype(bool)
            or _ml_is_forbidden_uint64_dtype(obj.dtype)
            or np.iscomplexobj(obj)
            or obj.dtype.kind not in "fiu"
        ):
            raise MarginLineError(f"{name}: dtype mảng không hợp lệ (từ chối bool/uint64/object/complex)")
        counter[0] += int(obj.size)
        if counter[0] > _ML_MAX_CONTAINER_NODES:
            raise MarginLineError(f"{name}: số phần tử vượt giới hạn xử lý an toàn")
        arr = obj.astype(np.float64, copy=True)
        if not np.all(np.isfinite(arr)) or (arr.size > 0 and float(np.max(np.abs(arr))) > _ML_MAX_FINITE_MAGNITUDE):
            raise MarginLineError(f"{name}: chứa NaN/Inf hoặc biên độ vượt ngưỡng an toàn")
        return arr.tolist()
    if isinstance(obj, _Iterable_ml):
        out_list: List[Any] = []
        for item in obj:
            out_list.append(_ml_materialize_real_nested(item, name, depth=depth + 1, counter=counter))
        return out_list
    raise MarginLineError(f"{name}: phần tử không phải số thực hợp lệ")


def _ml_coerce_vec3(vec: Any, name: str) -> np.ndarray:
    if type(vec) is np.ndarray:
        if (
            vec.dtype == np.dtype(bool)
            or _ml_is_forbidden_uint64_dtype(vec.dtype)
            or np.iscomplexobj(vec)
            or vec.dtype.kind not in "fiu"
        ):
            raise MarginLineError(f"{name}: dtype vector 3D không hợp lệ")
        arr = vec.astype(np.float64, copy=True)
    else:
        raw = _ml_materialize_real_nested(vec, name, depth=0, counter=[0])
        try:
            arr = np.asarray(raw, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise MarginLineError(f"{name}: không chuyển được sang vector 3D") from exc
    if arr.shape != (3,) or not np.all(np.isfinite(arr)) or float(np.max(np.abs(arr))) > _ML_MAX_FINITE_MAGNITUDE:
        raise MarginLineError(f"{name}: cần vector 3D hữu hạn có shape (3,)")
    return arr


def _ml_coerce_points_n3(pts: Any, name: str, *, min_rows: int = 3) -> np.ndarray:
    if type(pts) is np.ndarray:
        if (
            pts.dtype == np.dtype(bool)
            or _ml_is_forbidden_uint64_dtype(pts.dtype)
            or np.iscomplexobj(pts)
            or pts.dtype.kind not in "fiu"
        ):
            raise MarginLineError(f"{name}: dtype mảng điểm không hợp lệ (từ chối bool/uint64/object/complex)")
        if pts.size > _ML_MAX_CONTAINER_NODES:
            raise MarginLineError(f"{name}: số phần tử vượt giới hạn xử lý an toàn")
        arr = pts.astype(np.float64, copy=True)
    else:
        raw = _ml_materialize_real_nested(pts, name, depth=0, counter=[0])
        try:
            arr = np.asarray(raw, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise MarginLineError(f"{name}: mảng điểm không đồng đều hoặc không phải (N,3)") from exc
    if arr.ndim != 2 or arr.shape[1] != 3 or arr.shape[0] < min_rows:
        raise MarginLineError(f"{name}: cần mảng điểm shape (N, 3) với N >= {min_rows}")
    if not np.all(np.isfinite(arr)) or float(np.max(np.abs(arr))) > _ML_MAX_FINITE_MAGNITUDE:
        raise MarginLineError(f"{name}: tọa độ chứa NaN/Inf hoặc biên độ vượt ngưỡng an toàn")
    return arr


def _ml_unit_axis(axis_raw: np.ndarray, name: str) -> np.ndarray:
    nrm = math.hypot(float(axis_raw[0]), float(axis_raw[1]), float(axis_raw[2]))
    if not math.isfinite(nrm) or nrm <= 1e-12:
        raise MarginLineError(f"{name}: trục không được có độ dài ~0")
    u = np.array(
        [float(axis_raw[0]) / nrm, float(axis_raw[1]) / nrm, float(axis_raw[2]) / nrm],
        dtype=np.float64,
    )
    if not np.all(np.isfinite(u)):
        raise MarginLineError(f"{name}: chuẩn hóa trục không hữu hạn")
    return u


def _ml_orient2d_exact_sign(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> int:
    ax, ay = float(a[0]), float(a[1])
    bx, by = float(b[0]), float(b[1])
    cx, cy = float(c[0]), float(c[1])
    ux, uy = bx - ax, by - ay
    vx, vy = cx - ax, cy - ay
    det = ux * vy - uy * vx
    err_bound = 16.0 * np.finfo(np.float64).eps * (abs(ux * vy) + abs(uy * vx))
    if abs(det) > err_bound:
        return 1 if det > 0.0 else -1
    exact = (_Fraction_ml(bx) - _Fraction_ml(ax)) * (_Fraction_ml(cy) - _Fraction_ml(ay)) - (
        _Fraction_ml(by) - _Fraction_ml(ay)
    ) * (_Fraction_ml(cx) - _Fraction_ml(ax))
    if exact > 0:
        return 1
    if exact < 0:
        return -1
    return 0


def _ml_on_segment_exact_2d(a: np.ndarray, p: np.ndarray, b: np.ndarray) -> bool:
    ax, ay = _Fraction_ml(float(a[0])), _Fraction_ml(float(a[1]))
    bx, by = _Fraction_ml(float(b[0])), _Fraction_ml(float(b[1]))
    px, py = _Fraction_ml(float(p[0])), _Fraction_ml(float(p[1]))
    return min(ax, bx) <= px <= max(ax, bx) and min(ay, by) <= py <= max(ay, by)


def _ml_pt_seg_dist2_2d(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab0 = float(b[0] - a[0])
    ab1 = float(b[1] - a[1])
    ap0 = float(p[0] - a[0])
    ap1 = float(p[1] - a[1])
    denom = ab0 * ab0 + ab1 * ab1
    if denom <= 0.0:
        return ap0 * ap0 + ap1 * ap1
    t = (ap0 * ab0 + ap1 * ab1) / denom
    if t < 0.0:
        t = 0.0
    elif t > 1.0:
        t = 1.0
    dx = ap0 - t * ab0
    dy = ap1 - t * ab1
    return dx * dx + dy * dy


def _ml_segments_intersect_2d_exact(
    p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, p4: np.ndarray, touch_tol: float
) -> bool:
    s1 = _ml_orient2d_exact_sign(p1, p2, p3)
    s2 = _ml_orient2d_exact_sign(p1, p2, p4)
    s3 = _ml_orient2d_exact_sign(p3, p4, p1)
    s4 = _ml_orient2d_exact_sign(p3, p4, p2)
    if (s1 * s2 < 0) and (s3 * s4 < 0):
        return True
    if s1 == 0 and _ml_on_segment_exact_2d(p1, p3, p2):
        return True
    if s2 == 0 and _ml_on_segment_exact_2d(p1, p4, p2):
        return True
    if s3 == 0 and _ml_on_segment_exact_2d(p3, p1, p4):
        return True
    if s4 == 0 and _ml_on_segment_exact_2d(p3, p2, p4):
        return True
    tol2 = touch_tol * touch_tol
    return (
        _ml_pt_seg_dist2_2d(p3, p1, p2) <= tol2
        or _ml_pt_seg_dist2_2d(p4, p1, p2) <= tol2
        or _ml_pt_seg_dist2_2d(p1, p3, p4) <= tol2
        or _ml_pt_seg_dist2_2d(p2, p3, p4) <= tol2
    )


def _ml_closed_polygon_has_self_intersection_2d(uv: np.ndarray) -> bool:
    m = len(uv)
    if m < 4:
        return False
    p1 = uv
    p2 = np.roll(uv, -1, axis=0)
    min_x = np.minimum(p1[:, 0], p2[:, 0])
    max_x = np.maximum(p1[:, 0], p2[:, 0])
    min_y = np.minimum(p1[:, 1], p2[:, 1])
    max_y = np.maximum(p1[:, 1], p2[:, 1])
    scale = max(1.0, float(np.max(np.hypot(uv[:, 0], uv[:, 1]))))
    touch_tol = max(1e-12, 64.0 * np.finfo(np.float64).eps * scale)
    order = np.argsort(min_x, kind="mergesort")
    for pos_a in range(m):
        i = int(order[pos_a])
        hi_x = float(max_x[i]) + touch_tol
        lo_y = float(min_y[i]) - touch_tol
        hi_y = float(max_y[i]) + touch_tol
        for pos_b in range(pos_a + 1, m):
            j = int(order[pos_b])
            if float(min_x[j]) > hi_x:
                break
            diff = abs(i - j)
            if diff <= 1 or diff == m - 1:
                continue
            if float(max_y[j]) < lo_y or float(min_y[j]) > hi_y:
                continue
            if _ml_segments_intersect_2d_exact(p1[i], p2[i], p1[j], p2[j], touch_tol):
                return True
    return False


def _ml_record_boundary_err(threshold: float) -> float:
    return 64.0 * _ML_F64_EPS * max(1.0, abs(threshold))


def _ml_eval_margin_decision(
    *,
    max_seg: float,
    max_seg_thr: float,
    max_kap: float,
    max_kap_thr: float,
    perim: float,
    min_perim_thr: float,
    max_vstep: float,
    max_vstep_thr: float,
    err_seg: Optional[float] = None,
    err_kap: Optional[float] = None,
    err_perim: Optional[float] = None,
    err_vstep: Optional[float] = None,
) -> Tuple[Tuple[str, ...], bool, str]:
    """Quy tắc quyết định ngưỡng có biên sai số tiến (G08), dùng chung cho evaluator, record và UI."""
    e_seg = _ml_record_boundary_err(max_seg_thr) if err_seg is None else max(float(err_seg), _ml_record_boundary_err(max_seg_thr))
    e_kap = _ml_record_boundary_err(max_kap_thr) if err_kap is None else max(float(err_kap), _ml_record_boundary_err(max_kap_thr))
    e_per = _ml_record_boundary_err(min_perim_thr) if err_perim is None else max(float(err_perim), _ml_record_boundary_err(min_perim_thr))
    e_vst = _ml_record_boundary_err(max_vstep_thr) if err_vstep is None else max(float(err_vstep), _ml_record_boundary_err(max_vstep_thr))

    if abs(max_seg - max_seg_thr) <= e_seg:
        raise MarginLineError("max_segment_length_mm_measured nằm trong vùng bất định làm tròn tại đúng ngưỡng")
    if abs(max_kap - max_kap_thr) <= e_kap:
        raise MarginLineError("max_curvature_inv_mm_measured nằm trong vùng bất định làm tròn tại đúng ngưỡng")
    if abs(perim - min_perim_thr) <= e_per:
        raise MarginLineError("perimeter_mm nằm trong vùng bất định làm tròn tại đúng ngưỡng")
    if abs(max_vstep - max_vstep_thr) <= e_vst:
        raise MarginLineError("max_vertical_step_mm_measured nằm trong vùng bất định làm tròn tại đúng ngưỡng")

    reasons: List[str] = []
    if max_seg > max_seg_thr + e_seg:
        reasons.append("segment_length_exceeds_max")
    if max_kap > max_kap_thr + e_kap:
        reasons.append("curvature_exceeds_max")
    if perim < min_perim_thr - e_per:
        reasons.append("loop_perimeter_below_min")
    if max_vstep > max_vstep_thr + e_vst:
        reasons.append("vertical_step_exceeds_max")
    r_tuple = tuple(reasons)
    passed = len(r_tuple) == 0
    return r_tuple, passed, ("PASS" if passed else "FAIL")


@dataclass(frozen=True)
class MarginLineContinuityQC:
    """Báo cáo QC tính liên tục và độ cong Menger rời rạc của đường hoàn tất margin (BSP-M7 / V2-100)."""

    n_points: int
    perimeter_mm: float
    max_segment_length_mm_measured: float
    max_segment_length_mm_threshold: float
    max_curvature_inv_mm_measured: float
    mean_curvature_inv_mm_measured: float
    max_curvature_inv_mm_threshold: float
    min_loop_perimeter_mm_threshold: float
    max_vertical_step_mm_measured: float
    max_vertical_step_mm_threshold: float
    status: str
    passed: bool
    failure_reasons: Tuple[str, ...]
    measurement_label: str = "ESTIMATED"
    review_status: str = "draft_ai"
    requires_doctor_confirmation: bool = True

    def __post_init__(self) -> None:
        MarginLineContinuityQC.validate(self)

    def validate(self) -> None:
        try:
            snap = _validate_strict_dataclass_dict_ml(
                self,
                _ML_CONTINUITY_QC_FIELDS,
                label="margin_qc",
                expected_type=MarginLineContinuityQC,
            )
        except _PhiF06GuardError_ml:
            raise MarginLineError(
                "MarginLineContinuityQC không chấp nhận lớp con, lớp con dict, thuộc tính lạ hoặc descriptor giả mạo"
            ) from None

        def _req_float(val: Any, name: str) -> float:
            if type(val) is not float or not math.isfinite(val) or abs(val) > _ML_MAX_FINITE_MAGNITUDE:
                raise MarginLineError(f"{name}: phải là float hữu hạn thuần")
            return val

        n_pts = snap["n_points"]
        if type(n_pts) is not int or n_pts < 3 or n_pts > 10_000_000:
            raise MarginLineError("n_points phải là int thuộc [3, 10000000]")
        perim = _req_float(snap["perimeter_mm"], "perimeter_mm")
        max_seg = _req_float(snap["max_segment_length_mm_measured"], "max_segment_length_mm_measured")
        max_seg_thr = _req_float(snap["max_segment_length_mm_threshold"], "max_segment_length_mm_threshold")
        max_kap = _req_float(snap["max_curvature_inv_mm_measured"], "max_curvature_inv_mm_measured")
        mean_kap = _req_float(snap["mean_curvature_inv_mm_measured"], "mean_curvature_inv_mm_measured")
        max_kap_thr = _req_float(snap["max_curvature_inv_mm_threshold"], "max_curvature_inv_mm_threshold")
        min_perim_thr = _req_float(snap["min_loop_perimeter_mm_threshold"], "min_loop_perimeter_mm_threshold")
        max_vstep = _req_float(snap["max_vertical_step_mm_measured"], "max_vertical_step_mm_measured")
        max_vstep_thr = _req_float(snap["max_vertical_step_mm_threshold"], "max_vertical_step_mm_threshold")

        if perim <= 0.0 or max_seg <= 0.0:
            raise MarginLineError("perimeter_mm và max_segment_length_mm_measured phải > 0")
        if max_seg > 0.5 * perim + max(1e-9, 1e-9 * perim):
            raise MarginLineError("max_segment_length_mm_measured vi phạm bất đẳng thức tam giác vòng kín (> 0.5 * perimeter_mm)")
        if perim > float(n_pts) * max_seg + max(1e-9, 1e-9 * perim):
            raise MarginLineError("perimeter_mm vượt quá n_points * max_segment_length_mm_measured")
        if max_vstep < 0.0 or max_vstep > max_seg + max(1e-9, 1e-9 * max_seg):
            raise MarginLineError("max_vertical_step_mm_measured không hợp lệ so với độ dài đoạn lớn nhất")
        if max_kap < 0.0 or mean_kap < 0.0:
            raise MarginLineError("Độ cong Menger không được âm")
        if mean_kap > max_kap + max(1e-9, 1e-9 * max_kap):
            raise MarginLineError("mean_curvature_inv_mm_measured không được lớn hơn max_curvature_inv_mm_measured")
        min_mean_kap = max_kap / float(n_pts)
        if mean_kap < min_mean_kap - max(1e-12, 1e-9 * max_kap):
            raise MarginLineError("mean_curvature_inv_mm_measured nhỏ hơn cận dưới đại số max_curvature / n_points")
        if max_seg_thr <= 0.0 or max_kap_thr <= 0.0 or min_perim_thr <= 0.0 or max_vstep_thr < 0.0:
            raise MarginLineError("Ngưỡng đánh giá margin không hợp lệ")

        status_val = snap["status"]
        passed_val = snap["passed"]
        if type(status_val) is not str or type(passed_val) is not bool:
            raise MarginLineError("status/passed không đúng kiểu thuần")
        try:
            reasons_val = _validate_closed_failure_reasons_ml(
                snap["failure_reasons"],
                _ML_CONTINUITY_FAILURE_REASON_SET,
                field_name="failure_reasons",
            )
        except _PhiF06GuardError_ml:
            raise MarginLineError("failure_reasons chứa kiểu hoặc mã không nằm trong danh sách cho phép") from None

        expected_tuple, expected_passed, expected_status = _ml_eval_margin_decision(
            max_seg=max_seg,
            max_seg_thr=max_seg_thr,
            max_kap=max_kap,
            max_kap_thr=max_kap_thr,
            perim=perim,
            min_perim_thr=min_perim_thr,
            max_vstep=max_vstep,
            max_vstep_thr=max_vstep_thr,
        )
        if reasons_val != expected_tuple or passed_val is not expected_passed or status_val != expected_status:
            raise MarginLineError("Trạng thái PASS/FAIL hoặc failure_reasons không khớp ngưỡng đo")

        if type(snap["measurement_label"]) is not str or snap["measurement_label"] != "ESTIMATED":
            raise MarginLineError("measurement_label phải là 'ESTIMATED'")
        if type(snap["review_status"]) is not str or snap["review_status"] != "draft_ai":
            raise MarginLineError("review_status phải là 'draft_ai'")
        if snap["requires_doctor_confirmation"] is not True:
            raise MarginLineError("requires_doctor_confirmation phải là True")


def evaluate_margin_line_continuity_and_curvature(
    margin_loop_lps: Any,
    *,
    occlusal_axis_lps: Any,
    max_segment_length_mm: float,
    max_curvature_inv_mm: float,
    min_loop_perimeter_mm: float,
    max_vertical_step_mm: float,
) -> MarginLineContinuityQC:
    """Đánh giá tính liên tục, tự cắt 2D, bước nhảy trục và độ cong Menger rời rạc (bất biến SE(3) 1000 mm).

    Độ cong Menger tại mỗi đỉnh ``i``: ``kappa_i = 4 * Area(p_{i-1}, p_i, p_{i+1}) / (a * b * c)`` (``1/mm``),
    bằng chính xác ``1/R`` trên đường tròn bán kính ``R``. Mọi ngưỡng là tham số bắt buộc (0 mặc định).
    """
    max_seg_thr = _ml_coerce_real_scalar(max_segment_length_mm, "max_segment_length_mm", allow_zero=False, allow_negative=False)
    max_kap_thr = _ml_coerce_real_scalar(max_curvature_inv_mm, "max_curvature_inv_mm", allow_zero=False, allow_negative=False)
    min_perim_thr = _ml_coerce_real_scalar(min_loop_perimeter_mm, "min_loop_perimeter_mm", allow_zero=False, allow_negative=False)
    max_vstep_thr = _ml_coerce_real_scalar(max_vertical_step_mm, "max_vertical_step_mm", allow_zero=True, allow_negative=False)

    u_occ = _ml_unit_axis(_ml_coerce_vec3(occlusal_axis_lps, "occlusal_axis_lps"), "occlusal_axis_lps")
    pts = _ml_coerce_points_n3(margin_loop_lps, "margin_loop_lps", min_rows=3)
    n = int(pts.shape[0])

    # Khử trung bình hai lượt để bất biến tịnh tiến SE(3) 1000 mm
    q = pts - pts.mean(axis=0)
    q = q - q.mean(axis=0)
    if not np.all(np.isfinite(q)):
        raise MarginLineError("Tọa độ quy tâm vòng margin không hữu hạn")

    seg_vecs = np.roll(q, -1, axis=0) - q
    seg_lens = np.linalg.norm(seg_vecs, axis=1)
    if not np.all(np.isfinite(seg_lens)):
        raise MarginLineError("Độ dài đoạn vòng margin không hữu hạn")
    perimeter_mm = _ml_safe_fsum(seg_lens)
    if perimeter_mm <= 1e-9:
        raise MarginLineError("Chu vi vòng margin suy biến ~0")

    min_seg_tol = max(1e-9, 1e-7 * (perimeter_mm / float(n)))
    if np.any(seg_lens <= min_seg_tol):
        raise MarginLineError("Vòng margin có cạnh độ dài ~0 hoặc hai điểm liên tiếp trùng nhau")

    pair_dists, _ = cKDTree(q).query(q, k=2)
    if float(np.min(pair_dists[:, 1])) <= min_seg_tol:
        raise MarginLineError("Vòng margin có hai đỉnh không kề trùng tọa độ 3D")

    seg_dirs = seg_vecs / seg_lens[:, None]
    prev_dirs = np.roll(seg_dirs, 1, axis=0)
    turn_dots = np.sum(prev_dirs * seg_dirs, axis=1)
    if not np.all(np.isfinite(turn_dots)) or np.any(turn_dots <= -0.985):
        raise MarginLineError("Vòng margin có gấp khúc đảo chiều (180° foldback / hairpin)")

    # Kiểm tự cắt / hình nơ / figure-8 chính xác trên mặt phẳng chiếu vuông góc trục nhai
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(u_occ, ref))) > 0.9:
        ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    e1 = ref - float(np.dot(ref, u_occ)) * u_occ
    e1 = e1 / math.hypot(float(e1[0]), float(e1[1]), float(e1[2]))
    e2 = np.cross(u_occ, e1)
    e2 = e2 / math.hypot(float(e2[0]), float(e2[1]), float(e2[2]))
    uv_occ = np.column_stack((q @ e1, q @ e2))
    if _ml_closed_polygon_has_self_intersection_2d(uv_occ):
        raise MarginLineError("Vòng margin tự cắt hoặc chéo hình nơ (bowtie/figure-8) trên mặt chiếu trục nhai")
    area2d = 0.5 * _ml_safe_fsum(uv_occ[:, 0] * np.roll(uv_occ[:, 1], -1) - uv_occ[:, 1] * np.roll(uv_occ[:, 0], -1))
    if abs(area2d) <= 1e-12:
        raise MarginLineError("Vòng margin đồng tuyến hoặc suy biến diện tích chiếu ~0")

    # Kiểm bổ sung trên mặt phẳng PCA chính khi vòng gần phẳng để chặn hình nơ 3D nghiêng
    cov = (q.T @ q) / float(n)
    eig_w, eig_v = np.linalg.eigh(cov)
    if not np.all(np.isfinite(eig_w)) or float(eig_w[2]) <= 1e-18 or float(eig_w[1]) <= 1e-6 * float(eig_w[2]):
        raise MarginLineError("Vòng margin suy biến đồng tuyến trong không gian 3D")
    if float(eig_w[0]) <= 0.15 * float(eig_w[1]):
        uv_pca = np.column_stack((q @ eig_v[:, 2], q @ eig_v[:, 1]))
        if _ml_closed_polygon_has_self_intersection_2d(uv_pca):
            raise MarginLineError("Vòng margin gần phẳng tự cắt trên mặt phẳng PCA chính")

    # Độ cong Menger rời rạc: kappa_i = 4 * Area(p_{i-1}, p_i, p_{i+1}) / (a * b * c)
    p_prev = np.roll(q, 1, axis=0)
    p_next = np.roll(q, -1, axis=0)
    v_a = q - p_prev
    v_b = p_next - q
    v_c = p_next - p_prev
    len_a = np.linalg.norm(v_a, axis=1)
    len_b = np.linalg.norm(v_b, axis=1)
    len_c = np.linalg.norm(v_c, axis=1)
    if not (np.all(np.isfinite(len_a)) and np.all(np.isfinite(len_b)) and np.all(np.isfinite(len_c))):
        raise MarginLineError("Chiều dài dây cung tính độ cong Menger không hữu hạn")
    if np.any(len_c <= min_seg_tol):
        raise MarginLineError("Vòng margin có đỉnh lân cận trùng nhau (gập ngược 180°)")
    two_area = np.linalg.norm(np.cross(v_a, v_b), axis=1)
    denom = len_a * len_b * len_c
    if not np.all(np.isfinite(two_area)) or not np.all(np.isfinite(denom)) or np.any(denom <= 0.0):
        raise MarginLineError("Phép tính độ cong Menger suy biến hoặc tràn số")
    kappa = (2.0 * two_area) / denom
    if not np.all(np.isfinite(kappa)):
        raise MarginLineError("Độ cong Menger không hữu hạn")

    # G09: Chặn bộ ba đỉnh gần trùng nhau gây bất định độ cong Menger vượt ngưỡng từ sai số tọa độ gốc
    raw_scale = max(1.0, float(np.max(np.abs(pts))))
    sigma_v = 8.0 * _ML_F64_EPS * raw_scale
    err_kappa_arr = (
        (2.0 * sigma_v * (len_a + len_b)) / denom
        + kappa * (sigma_v * (1.0 / len_a + 1.0 / len_b + 1.0 / len_c) + 64.0 * _ML_F64_EPS)
        + 64.0 * _ML_F64_EPS * np.maximum(1.0, kappa)
    )
    if not np.all(np.isfinite(err_kappa_arr)):
        raise MarginLineError("Sai số độ cong Menger không hữu hạn")
    max_err_kappa = float(np.max(err_kappa_arr))
    if max_err_kappa > 1e-3:
        raise MarginLineError(
            "Bộ ba đỉnh vòng margin quá gần nhau gây bất định độ cong Menger vượt ngưỡng an toàn (ill-conditioned triplet)"
        )

    max_seg = float(np.max(seg_lens))
    max_kappa = float(np.max(kappa))
    mean_kappa = float(_ml_safe_fsum(kappa) / float(n))
    if mean_kappa > max_kappa and mean_kappa <= max_kappa + 1e-12:
        mean_kappa = max_kappa

    dz_steps = np.abs(seg_vecs @ u_occ)
    if not np.all(np.isfinite(dz_steps)):
        raise MarginLineError("Bước nhảy theo trục nhai không hữu hạn")
    max_vstep = float(np.max(dz_steps))
    if max_vstep > max_seg and max_vstep <= max_seg + 1e-12:
        max_vstep = max_seg

    # G08: Quyết định ngưỡng dùng chung có biên sai số tiến từ thang tọa độ gốc
    err_seg = 64.0 * _ML_F64_EPS * raw_scale
    err_perim = 64.0 * _ML_F64_EPS * raw_scale * math.sqrt(float(n))
    err_vstep = 64.0 * _ML_F64_EPS * raw_scale
    reasons_tuple, passed, status_str = _ml_eval_margin_decision(
        max_seg=max_seg,
        max_seg_thr=max_seg_thr,
        max_kap=max_kappa,
        max_kap_thr=max_kap_thr,
        perim=perimeter_mm,
        min_perim_thr=min_perim_thr,
        max_vstep=max_vstep,
        max_vstep_thr=max_vstep_thr,
        err_seg=err_seg,
        err_kap=max_err_kappa,
        err_perim=err_perim,
        err_vstep=err_vstep,
    )

    return MarginLineContinuityQC(
        n_points=n,
        perimeter_mm=float(perimeter_mm),
        max_segment_length_mm_measured=float(max_seg),
        max_segment_length_mm_threshold=float(max_seg_thr),
        max_curvature_inv_mm_measured=float(max_kappa),
        mean_curvature_inv_mm_measured=float(mean_kappa),
        max_curvature_inv_mm_threshold=float(max_kap_thr),
        min_loop_perimeter_mm_threshold=float(min_perim_thr),
        max_vertical_step_mm_measured=float(max_vstep),
        max_vertical_step_mm_threshold=float(max_vstep_thr),
        status=status_str,
        passed=bool(passed),
        failure_reasons=reasons_tuple,
        measurement_label="ESTIMATED",
        review_status="draft_ai",
        requires_doctor_confirmation=True,
    )


__all__.extend(
    [
        "MarginLineContinuityQC",
        "evaluate_margin_line_continuity_and_curvature",
    ]
)
