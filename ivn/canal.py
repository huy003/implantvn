"""Mô hình đường ống thần kinh xương ổ răng dưới (IAN canal): đường cong + bán kính.

Thay vì chỉ giữ mask nhãn + EDT, module này biểu diễn ống bằng ``CanalPath``:
điểm điều khiển (LPS mm) + bán kính từng điểm + spline Catmull-Rom. Ba nhóm chức năng:

1. ``CanalPath.sample`` / ``length_mm`` / ``transport_frames``: lấy mẫu theo độ dài cung đều.
2. ``canal_to_labelmap``: rasterize ống (quả cầu quét bán kính nội suy) lên lưới LabelMap.
3. ``implant_canal_clearance_mm``: khoảng cách bề mặt implant ↔ ống (mô hình "swept sphere").
4. ``centerline_from_mask``: trục giữa + bán kính từ mask (Dijkstra trên EDT).

Căn cứ khoa học:
- Catmull & Rom (1974), "A class of local interpolating splines".
- Yuksel, Schaefer, Keyser (2011), "Parameterization and applications of Catmull-Rom curves",
  Computer-Aided Design 43(7): tham số centripetal (alpha=0.5) không sinh cusp/tự cắt trong đoạn.
  Công thức dựng bằng kim tự tháp Barry-Goldman (1988).
- Bishop (1975), "There is more than one way to frame a curve" (parallel transport frame).
- Deschamps & Cohen (2001), "Fast extraction of minimal paths in 3D images" (đường đi chi phí
  nhỏ nhất làm trục mạch/ống); EDT: Maurer et al. (2003), qua ``scipy.ndimage``.

Luật dự án: mọi giá trị đo không tính được thì raise ``GeometryError`` (fail closed); không có
ngưỡng lâm sàng nào trong module này. Các tham số số học (bước lấy mẫu, sigma làm trơn) là tham số
thuật toán, không phải ngưỡng an toàn. Đường ống sinh từ mask (``source="from_mask"``) CHƯA được
bác sĩ xác nhận — tầng gọi phải đưa qua quy trình duyệt (``ivn.review``).

Chỉ dùng numpy + scipy, tương thích Python 3.9 / numpy 1.26.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, fields as dc_fields
from typing import Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from .geom.geometry import CanalContinuity, Implant, _validate_non_negative_float
from .geom.grid import GeometryError, LabelMap, validate_voxel_affine
from .pano import ArchCurve, PanoError, _validate_arch_curve

VALID_SOURCES = ("manual", "from_mask", "imported")
_MAX_POLYLINE_POINTS = 5_000_000
_MIN_SEGMENT_MM = 1e-6
_MAX_COORD_ABS_MM = 1e12
_DEFAULT_RESOLUTION_MM = 0.05
# Dung sai lệch giữa spline và polyline dùng cho đo khoảng cách / rasterize (mm). Đây là tham số
# thuật toán (độ mịn), KHÔNG phải ngưỡng lâm sàng; cận sai số được trừ vào kết quả.
POLYLINE_TOL_MM = 0.01


class CanalError(GeometryError, ValueError):
    """Fail-closed error for mandibular canal and mental-foramen anterior-loop safety QC."""


# ---------------------------------------------------------------------------
# Kiểm tra đầu vào
# ---------------------------------------------------------------------------
def _contains_bool(value: object) -> bool:
    """Phát hiện bool/np.bool_ kể cả khi lồng trong tuple/list/iterable hỗn hợp số thực."""
    if isinstance(value, (bool, np.bool_)):
        return True
    if isinstance(value, np.ndarray):
        if value.dtype == np.bool_:
            return True
        if value.dtype == object:
            return any(_contains_bool(x) for x in value.flat)
        return False
    if isinstance(value, (str, bytes, bytearray, Mapping)):
        return False
    if isinstance(value, Iterable) and hasattr(value, "__len__"):
        return any(_contains_bool(x) for x in value)
    return False


def _num_array(value: object, name: str) -> np.ndarray:
    """Mảng float64 từ đầu vào SỐ THỰC/NGUYÊN; từ chối bool, chuỗi, object, số phức."""
    if _contains_bool(value):
        raise GeometryError(f"{name}: không nhận giá trị bool/np.bool_")
    try:
        raw = np.asarray(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise GeometryError(f"{name}: không chuyển được thành mảng số: {exc}") from exc
    if raw.dtype.kind not in "iuf":
        raise GeometryError(f"{name}: chỉ nhận số thực/nguyên (không bool, chuỗi, phức), nhận dtype {raw.dtype}")
    try:
        return np.array(raw, dtype=np.float64, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise GeometryError(f"{name}: tràn số hoặc không chuyển được thành float64: {exc}") from exc


def _finite_vec3(value: object, name: str) -> np.ndarray:
    arr = _num_array(value, name).reshape(-1)
    if arr.shape != (3,) or not np.all(np.isfinite(arr)):
        raise GeometryError(f"{name}: cần 3 số hữu hạn, nhận {value!r}")
    return arr


def _safe_unit_vec3(vec: np.ndarray, name: str) -> Tuple[np.ndarray, float]:
    """Chuẩn hóa vector 3D an toàn không tràn số bằng chia trước theo max(|v|)."""
    if vec.shape != (3,) or not np.all(np.isfinite(vec)):
        raise GeometryError(f"{name}: cần 3 số hữu hạn")
    scale = float(np.max(np.abs(vec)))
    if not math.isfinite(scale) or scale <= 1e-12:
        raise GeometryError(f"{name}: vector không (không có hướng)")
    scaled = vec / scale
    sn = float(math.hypot(float(scaled[0]), float(scaled[1]), float(scaled[2])))
    if not math.isfinite(sn) or sn <= 0.0:
        raise GeometryError(f"{name}: chuẩn vector không hữu hạn")
    unit = scaled / sn
    if not np.all(np.isfinite(unit)):
        raise GeometryError(f"{name}: vector đơn vị không hữu hạn")
    unorm = float(math.hypot(float(unit[0]), float(unit[1]), float(unit[2])))
    if not math.isfinite(unorm) or abs(unorm - 1.0) > 1e-9:
        raise GeometryError(f"{name}: không chuẩn hóa được về vector đơn vị")
    with np.errstate(over="ignore", invalid="ignore"):
        raw_norm = float(scale * sn)
    return unit, raw_norm


def _voxel_half_diagonal_mm(linear_3x3: np.ndarray) -> float:
    """Nửa đường chéo vật lý lớn nhất của một ô voxel theo ma trận tuyến tính 3×3 (SE(3)-bất biến)."""
    lin = np.asarray(linear_3x3, dtype=np.float64)
    v0, v1, v2 = lin[:, 0], lin[:, 1], lin[:, 2]
    diags = (
        v0 + v1 + v2,
        v0 + v1 - v2,
        v0 - v1 + v2,
        v0 - v1 - v2,
    )
    max_d = max(float(math.hypot(float(d[0]), float(d[1]), float(d[2]))) for d in diags)
    if not math.isfinite(max_d) or max_d <= 0.0:
        raise GeometryError("nửa đường chéo voxel không hữu hạn hoặc <= 0")
    return 0.5 * max_d


def _point_to_segments_nearest(
    pts: np.ndarray, qa: np.ndarray, qb: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Khoảng cách Euclid chính xác từ từng điểm ``pts`` (N,3) tới tập đoạn [qa[q], qb[q]] (Q,3).

    Trả ``(min_dist, nearest_seg_idx)`` chính xác 100% (dùng cắt nhánh tam giác bảo thủ với
    ``cKDTree`` khi số đoạn lớn).
    """
    pts_arr = np.asarray(pts, dtype=np.float64)
    qa_arr = np.asarray(qa, dtype=np.float64)
    qb_arr = np.asarray(qb, dtype=np.float64)
    n_pts = int(pts_arr.shape[0])
    n_seg = int(qa_arr.shape[0])
    if n_pts == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.int64)
    if n_seg == 0:
        raise GeometryError("tập đoạn rỗng — không đo được khoảng cách")
    ab = qb_arr - qa_arr
    ab_len2 = np.sum(ab * ab, axis=1)

    def _chunk_exact(p_sub: np.ndarray, seg_ids: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        a_s = qa_arr if seg_ids is None else qa_arr[seg_ids]
        d_s = ab if seg_ids is None else ab[seg_ids]
        l2_s = ab_len2 if seg_ids is None else ab_len2[seg_ids]
        m_p = int(p_sub.shape[0])
        m_s = int(a_s.shape[0])
        out_d = np.empty(m_p, dtype=np.float64)
        out_q = np.empty(m_p, dtype=np.int64)
        # Giữ bộ nhớ tạm <= ~8 MB mỗi khối
        step_p = max(1, min(m_p, max(1, 250_000 // max(1, m_s))))
        safe_l2 = np.where(l2_s > 0.0, l2_s, 1.0)
        for s0 in range(0, m_p, step_p):
            s1 = min(m_p, s0 + step_p)
            w = p_sub[s0:s1, None, :] - a_s[None, :, :]
            proj = np.sum(w * d_s[None, :, :], axis=2)
            t = np.where(l2_s[None, :] > 0.0, np.clip(proj / safe_l2[None, :], 0.0, 1.0), 0.0)
            diff = w - t[:, :, None] * d_s[None, :, :]
            d2 = np.sum(diff * diff, axis=2)
            q_loc = np.argmin(d2, axis=1)
            row_idx = np.arange(s1 - s0)
            out_d[s0:s1] = np.sqrt(np.maximum(d2[row_idx, q_loc], 0.0))
            out_q[s0:s1] = q_loc if seg_ids is None else seg_ids[q_loc]
        return out_d, out_q

    if n_seg <= 192:
        return _chunk_exact(pts_arr)

    mids = 0.5 * (qa_arr + qb_arr)
    half_lens = 0.5 * np.sqrt(np.maximum(ab_len2, 0.0))
    max_half = float(np.max(half_lens))
    tree = cKDTree(mids)
    k_init = min(n_seg, 16)
    d_mid, q_cand = tree.query(pts_arr, k=k_init)
    if k_init == 1:
        d_mid = d_mid[:, None]
        q_cand = q_cand[:, None]
    # Đánh giá chính xác trên k_init đoạn gần nhất
    safe_l2 = np.where(ab_len2 > 0.0, ab_len2, 1.0)
    a_c = qa_arr[q_cand]
    d_c = ab[q_cand]
    l2_c = ab_len2[q_cand]
    sl2_c = safe_l2[q_cand]
    w_c = pts_arr[:, None, :] - a_c
    proj_c = np.sum(w_c * d_c, axis=2)
    t_c = np.where(l2_c > 0.0, np.clip(proj_c / sl2_c, 0.0, 1.0), 0.0)
    diff_c = w_c - t_c[:, :, None] * d_c
    d2_c = np.sum(diff_c * diff_c, axis=2)
    best_loc = np.argmin(d2_c, axis=1)
    rows = np.arange(n_pts)
    best_d = np.sqrt(np.maximum(d2_c[rows, best_loc], 0.0))
    best_q = q_cand[rows, best_loc].astype(np.int64)

    # Cắt nhánh tam giác chính xác: đoạn q ngoài top-k chỉ có thể gần hơn nếu
    # ||p - mid_q|| <= best_d + half_len_q <= best_d + max_half.
    need_refine = np.flatnonzero(d_mid[:, -1] <= best_d + max_half + 1e-9)
    if need_refine.size > 0:
        r_ref, q_ref = _chunk_exact(pts_arr[need_refine])
        best_d[need_refine] = r_ref
        best_q[need_refine] = q_ref
    return best_d, best_q


def _positive(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_, str, bytes)):
        raise GeometryError(f"{name}: không nhận bool/chuỗi, nhận {value!r}")
    arr = _num_array(value, name)
    if arr.ndim != 0:
        raise GeometryError(f"{name}: cần số vô hướng, nhận {value!r}")
    v = float(arr)
    if not math.isfinite(v) or v <= 0.0:
        raise GeometryError(f"{name}: phải là số hữu hạn > 0, nhận {value!r}")
    return v


VALID_END_GHOSTS = ("linear", "reflect_index")


def _padded_control_points(pts: np.ndarray, end_ghost: str) -> np.ndarray:
    """Điểm điều khiển kèm hai điểm ảo đầu/cuối: [ghost đầu, P0..P(n-1), ghost cuối].

    - ``"linear"`` (mặc định, hành vi cũ, bit-identical): ghost = 2P0-P1 và 2P(n-1)-P(n-2)
      (phản xạ điểm; đường 2 điểm cho đoạn thẳng chính xác).
    - ``"reflect_index"``: ghost đầu = P1, ghost cuối = P(n-2) (phản xạ theo CHỈ SỐ; đạo hàm
      đầu mút bằng 0). Chỉ để tái hiện công thức spline BSR đã giải mã (BSP!0x140a97ae0,
      0x140a4caf0; xem docs/knowledge/K17.md); KHÔNG phải mặc định.
    """
    if end_ghost == "linear":
        return np.vstack([2.0 * pts[0] - pts[1], pts, 2.0 * pts[-1] - pts[-2]])
    return np.vstack([pts[1], pts, pts[-2]])


# ---------------------------------------------------------------------------
# Spline Catmull-Rom (Barry-Goldman), tham số alpha (0 đều, 0.5 centripetal, 1 chordal)
# ---------------------------------------------------------------------------
def _catmull_rom_segments(
    padded: np.ndarray, alpha: float, seg: np.ndarray, u: np.ndarray
) -> np.ndarray:
    """Giá trị spline tại đoạn ``seg`` (chỉ số đoạn) với tham số cục bộ ``u`` ∈ [0, 1].

    ``padded`` = [ghost đầu, P0..P(n-1), ghost cuối]; đoạn i dùng padded[i..i+3].
    Dựng bằng kim tự tháp nội suy tuyến tính Barry-Goldman với vector nút
    t_{k+1} = t_k + |P_{k+1} - P_k|^alpha (Yuksel 2011). Mọi đầu vào là mảng cùng độ dài.
    """
    p0, p1, p2, p3 = padded[seg], padded[seg + 1], padded[seg + 2], padded[seg + 3]
    d01 = np.linalg.norm(p1 - p0, axis=1) ** alpha
    d12 = np.linalg.norm(p2 - p1, axis=1) ** alpha
    d23 = np.linalg.norm(p3 - p2, axis=1) ** alpha
    t0 = np.zeros_like(d01)
    t1 = t0 + d01
    t2 = t1 + d12
    t3 = t2 + d23
    t = t1 + u * (t2 - t1)

    def lerp(a, b, ta, tb):
        w = ((t - ta) / (tb - ta))[:, None]
        return (1.0 - w) * a + w * b

    a1 = lerp(p0, p1, t0, t1)
    a2 = lerp(p1, p2, t1, t2)
    a3 = lerp(p2, p3, t2, t3)
    b1 = lerp(a1, a2, t0, t2)
    b2 = lerp(a2, a3, t1, t3)
    return lerp(b1, b2, t1, t2)


@dataclass(frozen=True)
class CanalSamples:
    """Kết quả lấy mẫu theo độ dài cung: điểm, tiếp tuyến đơn vị, bán kính, arc (mm)."""

    points: np.ndarray       # (m, 3) LPS mm
    tangents: np.ndarray     # (m, 3) vector đơn vị
    radii: np.ndarray        # (m,) mm
    arc_mm: np.ndarray       # (m,) độ dài cung từ điểm đầu
    total_length_mm: float


@dataclass(frozen=True)
class CanalPath:
    """Đường ống: điểm điều khiển LPS (mm), bán kính từng điểm, spline Catmull-Rom.

    - ``points``: (n >= 2, 3), hữu hạn, hai điểm liên tiếp cách nhau > 1e-6 mm.
    - ``radii_mm``: bắt buộc, vô hướng (hằng) hoặc (n,) > 0 (ƯỚC LƯỢNG TỐT NHẤT). Bán kính nội
      suy tuyến tính theo tham số cục bộ u của từng đoạn spline (định nghĩa độc lập số mẫu).
    - ``radii_upper_mm`` (tùy chọn): cận TRÊN có căn cứ của bán kính (từ mask: xem
      ``centerline_from_mask``); ``axis_error_mm``: sai lệch vị trí trục ước lượng (cộng vào bán
      kính). Mọi phép đo khoảng cách / rasterize dùng ``conservative_radii_mm`` =
      (radii_upper hoặc radii) + axis_error để ống mô hình KHÔNG nhỏ hơn ống thật.
    - ``alpha``: 0.5 = centripetal (mặc định; Yuksel 2011: không cusp / tự cắt trong đoạn),
      0 = đều (giống "cardinal spline tension 0.5" kinh điển của Catmull-Rom 1974, như BSR được
      suy ra từ cấu trúc hệ số — xem docs/knowledge/K2.md), 1 = chordal.
    - ``end_ghost``: "linear" (mặc định, 2P0-P1) | "reflect_index" (P1 / P(n-2), tái hiện BSR; xem
      ``CanalPath.bsr_reproduction``). Mặc định không đổi hành vi (bit-identical).
    - ``source``: "manual" | "from_mask" | "imported". Chỉ "manual" do người dùng đặt tay;
      "from_mask" là đề xuất chưa duyệt.
    """

    points: np.ndarray
    radii_mm: np.ndarray
    alpha: float = 0.5
    source: str = "manual"
    provenance: dict = field(default_factory=dict)
    radii_upper_mm: Optional[np.ndarray] = None
    axis_error_mm: float = 0.0
    end_ghost: str = "linear"

    def __post_init__(self) -> None:
        pts = _num_array(self.points, "CanalPath.points")
        if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] < 2:
            raise GeometryError(f"CanalPath.points: cần shape (n>=2, 3), nhận {pts.shape}")
        if not np.all(np.isfinite(pts)):
            raise GeometryError("CanalPath.points: chứa NaN/Inf")
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        if np.any(seg <= _MIN_SEGMENT_MM):
            raise GeometryError("CanalPath.points: có hai điểm liên tiếp trùng nhau")
        rad = _num_array(self.radii_mm, "CanalPath.radii_mm")
        if rad.ndim == 0:
            rad = np.full(pts.shape[0], float(rad))
        if rad.shape != (pts.shape[0],):
            raise GeometryError(
                f"CanalPath.radii_mm: cần vô hướng hoặc ({pts.shape[0]},), nhận {rad.shape}"
            )
        if not np.all(np.isfinite(rad)) or np.any(rad <= 0.0):
            raise GeometryError("CanalPath.radii_mm: mọi bán kính phải hữu hạn và > 0")
        al = _num_array(self.alpha, "CanalPath.alpha")
        if al.ndim != 0:
            raise GeometryError("CanalPath.alpha: cần số vô hướng")
        alpha = float(al)
        if not (math.isfinite(alpha) and 0.0 <= alpha <= 1.0):
            raise GeometryError(f"CanalPath.alpha: phải trong [0, 1], nhận {self.alpha!r}")
        if self.source not in VALID_SOURCES:
            raise GeometryError(f"CanalPath.source: phải thuộc {VALID_SOURCES}, nhận {self.source!r}")
        if self.end_ghost not in VALID_END_GHOSTS:
            raise GeometryError(
                f"CanalPath.end_ghost: phải thuộc {VALID_END_GHOSTS}, nhận {self.end_ghost!r}"
            )
        up = None
        if self.radii_upper_mm is not None:
            up = _num_array(self.radii_upper_mm, "CanalPath.radii_upper_mm")
            if up.ndim == 0:
                up = np.full(pts.shape[0], float(up))
            if up.shape != rad.shape or not np.all(np.isfinite(up)) or np.any(up < rad - 1e-12):
                raise GeometryError("CanalPath.radii_upper_mm: cần (n,) hữu hạn và >= radii_mm")
            up.setflags(write=False)
        ae = _num_array(self.axis_error_mm, "CanalPath.axis_error_mm")
        if ae.ndim != 0 or not math.isfinite(float(ae)) or float(ae) < 0.0:
            raise GeometryError("CanalPath.axis_error_mm: cần số hữu hạn >= 0")
        object.__setattr__(self, "radii_upper_mm", up)
        object.__setattr__(self, "axis_error_mm", float(ae))
        pts.setflags(write=False)
        rad.setflags(write=False)
        object.__setattr__(self, "points", pts)
        object.__setattr__(self, "radii_mm", rad)
        object.__setattr__(self, "alpha", alpha)
        object.__setattr__(self, "provenance", dict(self.provenance))

    @classmethod
    def bsr_reproduction(cls, points, radii_mm, **kwargs) -> "CanalPath":
        """Cấu hình tái hiện spline BSR (opt-in): alpha=0 (đều), ghost phản xạ theo chỉ số.

        Là Catmull-Rom đều hệ số cardinal 0.5 với P(-1)=P1, P(n)=P(n-2). Chỉ dùng để đối chiếu /
        benchmark; mặc định của ImplantVN vẫn là centripetal + ghost tuyến tính.
        """
        for k in ("alpha", "end_ghost"):
            if k in kwargs:
                raise GeometryError(f"bsr_reproduction: không nhận tham số {k!r}")
        return cls(points=points, radii_mm=radii_mm, alpha=0.0, end_ghost="reflect_index", **kwargs)

    def bsr_sampled_points(self, steps_per_segment: int = 64) -> np.ndarray:
        """Lấy mẫu kiểu BSR: ``steps_per_segment`` bước mỗi đoạn (BSR: 64), t = i/(m·steps) kẹp
        [0.0001, 0.9999], k = int(m·t) (k >= m thì m-1), u = m·t - k (BSP!0x140aa2fc0, 0x140aa34c0).

        Chỉ hợp lệ cho cấu hình BSR (alpha=0, end_ghost="reflect_index"); khác -> GeometryError.
        Trả (m·steps + 1, 3). Dùng để đối chiếu; ImplantVN vẫn lấy mẫu theo độ dài cung.
        """
        if self.alpha != 0.0 or self.end_ghost != "reflect_index":
            raise GeometryError("bsr_sampled_points: cần alpha=0 và end_ghost='reflect_index'")
        if isinstance(steps_per_segment, (bool, np.bool_)) or int(steps_per_segment) != steps_per_segment \
                or int(steps_per_segment) < 1:
            raise GeometryError("steps_per_segment: cần số nguyên >= 1")
        m = self.n_points - 1
        steps = int(steps_per_segment)
        t = np.clip(np.linspace(0.0, 1.0, m * steps + 1), 1e-4, 1.0 - 1e-4)
        k = np.floor(m * t).astype(np.int64)
        k = np.where((k > 0) & (k >= m), m - 1, k)
        k = np.minimum(k, m - 1)
        u = m * t - k
        padded = _padded_control_points(np.asarray(self.points), self.end_ghost)
        return _catmull_rom_segments(padded, self.alpha, k, u)

    @property
    def n_points(self) -> int:
        return int(self.points.shape[0])

    @property
    def conservative_radii_mm(self) -> np.ndarray:
        """Bán kính dùng cho mọi phép đo an toàn: (cận trên hoặc ước lượng) + sai lệch trục."""
        base = self.radii_upper_mm if self.radii_upper_mm is not None else self.radii_mm
        return np.asarray(base) + float(self.axis_error_mm)

    # -- spline dày ---------------------------------------------------------
    def _dense(self, resolution_mm: float):
        """Điểm dày, arc tích lũy, chỉ số điểm điều khiển, chỉ số đoạn, tham số u cục bộ."""
        res = _positive(resolution_mm, "resolution_mm")
        pts = np.asarray(self.points)
        n = pts.shape[0]
        padded = _padded_control_points(pts, self.end_ghost)
        chords = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        counts = np.maximum(16, np.ceil(chords / res).astype(np.int64))
        if int(counts.sum()) > _MAX_POLYLINE_POINTS:
            raise GeometryError(
                f"resolution_mm={res} tạo quá {_MAX_POLYLINE_POINTS} điểm — tăng resolution_mm"
            )
        seg_ids = []
        us = []
        ctrl_idx = np.zeros(n, dtype=np.int64)
        pos = 0
        for i in range(n - 1):
            m = int(counts[i])
            last = i == n - 2
            u = np.linspace(0.0, 1.0, m + (1 if last else 0), endpoint=last)
            seg_ids.append(np.full(u.shape[0], i, dtype=np.int64))
            us.append(u)
            ctrl_idx[i] = pos
            pos += u.shape[0]
        ctrl_idx[n - 1] = pos - 1
        seg_all = np.concatenate(seg_ids)
        u_all = np.concatenate(us)
        dense = _catmull_rom_segments(padded, self.alpha, seg_all, u_all)
        dense[ctrl_idx] = pts  # khử sai số làm tròn: đi qua đúng điểm điều khiển
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(dense, axis=0), axis=1))])
        return dense, arc, ctrl_idx, seg_all, u_all

    def evaluate(self, segment: int, u: float) -> np.ndarray:
        """Điểm spline tại đoạn ``segment`` (0..n-2), tham số cục bộ ``u`` ∈ [0, 1]."""
        n = self.n_points
        if not (0 <= int(segment) <= n - 2):
            raise GeometryError(f"segment={segment} ngoài [0, {n - 2}]")
        if not (0.0 <= float(u) <= 1.0):
            raise GeometryError(f"u={u} ngoài [0, 1]")
        pts = np.asarray(self.points)
        padded = _padded_control_points(pts, self.end_ghost)
        return _catmull_rom_segments(
            padded, self.alpha, np.array([int(segment)]), np.array([float(u)])
        )[0]

    def length_mm(self, resolution_mm: float = _DEFAULT_RESOLUTION_MM) -> float:
        """Độ dài cung (mm) = độ dài polyline nội tiếp bước ~``resolution_mm``.

        Polyline nội tiếp luôn ngắn hơn cung thật; sai số tương đối ~ (h·κ)²/24.
        Đường thẳng (2 điểm) cho kết quả chính xác (ghost point cộng tuyến).
        """
        _, arc, _, _, _ = self._dense(resolution_mm)
        return float(arc[-1])

    def sample(
        self, step_mm: float, *, resolution_mm: float = _DEFAULT_RESOLUTION_MM
    ) -> CanalSamples:
        """Lấy mẫu đều theo độ dài cung: s = 0, step, 2·step, … và luôn có điểm cuối.

        ``step_mm`` bắt buộc (không mặc định). Khoảng cách điểm cuối cùng ≤ ``step_mm``.
        Tiếp tuyến lấy từ sai phân của spline dày. Bán kính nội suy tuyến tính theo arc giữa
        các điểm điều khiển; nếu độ dốc bán kính ≥ 1 (bán kính đổi nhanh hơn quãng đường) thì
        raise vì mô hình ống quả cầu quét không còn hợp lệ.
        """
        step = _positive(step_mm, "step_mm")
        dense, arc, ctrl_idx, seg_all, u_all = self._dense(resolution_mm)
        total = float(arc[-1])
        n_steps = int(math.floor(total / step + 1e-9))
        if n_steps + 2 > _MAX_POLYLINE_POINTS:
            raise GeometryError(f"step_mm={step} tạo quá nhiều mẫu — tăng step_mm")
        s = np.arange(n_steps + 1, dtype=np.float64) * step
        if total - s[-1] > 1e-9:
            s = np.append(s, total)
        else:
            s[-1] = total
        pts = np.column_stack([np.interp(s, arc, dense[:, c]) for c in range(3)])
        grad = np.gradient(dense, arc, axis=0)
        tan = np.column_stack([np.interp(s, arc, grad[:, c]) for c in range(3)])
        tn = np.linalg.norm(tan, axis=1)
        if np.any(tn <= 1e-12):
            raise GeometryError("tiếp tuyến suy biến — đường ống có điểm kỳ dị")
        tan = tan / tn[:, None]
        rr = np.asarray(self.radii_mm)
        rad_dense = rr[seg_all] + u_all * (rr[seg_all + 1] - rr[seg_all])
        rad = np.interp(s, arc, rad_dense)
        dr = np.abs(np.diff(rad_dense)) / np.maximum(np.diff(arc), 1e-300)
        if np.any(dr >= 1.0):
            raise GeometryError(
                "bán kính đổi nhanh hơn quãng đường dọc ống (độ dốc >= 1) — kiểm tra bán kính"
            )
        return CanalSamples(points=pts, tangents=tan, radii=rad, arc_mm=s, total_length_mm=total)

    def _bounded_polyline_with_segs(
        self, tol_mm: float = POLYLINE_TOL_MM, *, conservative: bool = True
    ):
        tol = _positive(tol_mm, "tol_mm")
        pts = np.asarray(self.points)
        n = pts.shape[0]
        padded = _padded_control_points(pts, self.end_ghost)
        ns = n - 1
        seg = np.arange(ns)
        h = 1.0 / 3.0
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            f = [
                _catmull_rom_segments(padded, self.alpha, seg, np.full(ns, uu))
                for uu in (0.0, h, 2.0 * h, 1.0)
            ]
            d2_0 = (2.0 * f[0] - 5.0 * f[1] + 4.0 * f[2] - f[3]) / (h * h)
            d2_1 = (-f[0] + 4.0 * f[1] - 5.0 * f[2] + 2.0 * f[3]) / (h * h)
            m2 = np.maximum(np.linalg.norm(d2_0, axis=1), np.linalg.norm(d2_1, axis=1)) * (1.0 + 1e-9)
            m_float = np.ceil(np.sqrt(m2 / (8.0 * tol)) * (1.0 + 1e-9))
        if (
            not np.all(np.isfinite(m2))
            or not np.all(np.isfinite(m_float))
            or bool(np.any(m_float > float(_MAX_POLYLINE_POINTS)))
        ):
            raise GeometryError("tol_mm quá nhỏ hoặc tọa độ vượt phạm vi — quá nhiều mẫu; tăng tol_mm")
        m_list = [max(1, int(v)) for v in m_float]
        if sum(m_list) + 1 > _MAX_POLYLINE_POINTS:
            raise GeometryError("tol_mm quá nhỏ — quá nhiều mẫu; tăng tol_mm")
        m = np.asarray(m_list, dtype=np.int64)
        bound = float(np.max(m2 / (8.0 * m.astype(np.float64) ** 2))) + 1e-12
        if not math.isfinite(bound):
            raise GeometryError("cận sai số polyline không hữu hạn")
        rr = np.asarray(self.conservative_radii_mm if conservative else self.radii_mm)
        seg_ids, us = [], []
        for i in range(ns):
            last = i == ns - 1
            u = np.arange(int(m[i]) + (1 if last else 0), dtype=np.float64) / float(m[i])
            seg_ids.append(np.full(u.shape[0], i, dtype=np.int64))
            us.append(u)
        seg_all = np.concatenate(seg_ids)
        u_all = np.concatenate(us)
        poly = _catmull_rom_segments(padded, self.alpha, seg_all, u_all)
        first = np.concatenate([[0], np.cumsum(m)])
        poly[first] = pts  # đúng điểm điều khiển
        rad = rr[seg_all] + u_all * (rr[seg_all + 1] - rr[seg_all])
        rad[first[-1]] = rr[-1]
        piece_r = np.maximum(rad[:-1], rad[1:])
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(poly, axis=0), axis=1))])
        return poly, piece_r, bound, arc, seg_all[:-1]

    def bounded_polyline(self, tol_mm: float = POLYLINE_TOL_MM, *, conservative: bool = True):
        """Polyline nội tiếp của spline kèm CẬN SAI SỐ CHỨNG MINH ĐƯỢC.

        Mỗi đoạn Catmull-Rom là đa thức bậc 3 theo u ∈ [0,1] ⇒ C''(u) tuyến tính ⇒
        max‖C''‖ đạt tại u=0 hoặc u=1 (chuẩn là hàm lồi). Hai giá trị này tính chính xác từ 4
        giá trị C(0), C(1/3), C(2/3), C(1) bằng sai phân bậc 3 (chính xác cho đa thức bậc 3).
        Với lưới u đều bước Δu, độ lệch của cung so với dây cung ≤ max‖C''‖·Δu²/8
        (sai số nội suy tuyến tính). Chọn số mẫu m mỗi đoạn để cận ≤ ``tol_mm``.

        Trả ``(points, piece_radius, bound_mm, arc_mm)``: ``points`` (K,3); ``piece_radius``
        (K-1,) = max bán kính hai đầu mẫu (bán kính tuyến tính theo u nên lớn nhất ở đầu mút) —
        bán kính bảo thủ (``conservative_radii_mm``) nếu ``conservative`` else ``radii_mm``;
        ``bound_mm`` = cận lớn nhất thực tế (≤ tol); ``arc_mm`` = arc theo polyline (≤ arc thật).
        Mọi điểm trên cung cách polyline ≤ bound_mm, nên ống thật ⊆ hợp các capsule
        (đoạn mẫu, bán kính piece_radius + bound_mm).
        """
        poly, piece_r, bound, arc, _ = self._bounded_polyline_with_segs(
            tol_mm, conservative=conservative
        )
        return poly, piece_r, bound, arc

    def transport_frames(
        self, step_mm: float, *, resolution_mm: float = _DEFAULT_RESOLUTION_MM
    ) -> Tuple[CanalSamples, np.ndarray, np.ndarray]:
        """Khung parallel transport (Bishop 1975): trả (mẫu, pháp tuyến N, song pháp tuyến B).

        Không xoắn nhân tạo như khung Frenet và xác định kể cả đoạn thẳng. Khung đầu chọn
        tùy ý vuông góc tiếp tuyến đầu; mỗi bước quay khung quanh trục (t_i × t_{i+1}).
        """
        smp = self.sample(step_mm, resolution_mm=resolution_mm)
        t = smp.tangents
        helper = np.array([1.0, 0.0, 0.0]) if abs(t[0, 0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        n0 = np.cross(t[0], helper)
        n0 /= np.linalg.norm(n0)
        normals = np.zeros_like(t)
        normals[0] = n0
        for i in range(1, t.shape[0]):
            axis = np.cross(t[i - 1], t[i])
            sn = float(np.linalg.norm(axis))
            cs = float(np.clip(np.dot(t[i - 1], t[i]), -1.0, 1.0))
            nprev = normals[i - 1]
            if sn < 1e-12:
                nn = nprev
            else:
                k = axis / sn
                ang = math.atan2(sn, cs)
                nn = (
                    nprev * math.cos(ang)
                    + np.cross(k, nprev) * math.sin(ang)
                    + k * float(np.dot(k, nprev)) * (1.0 - math.cos(ang))
                )
            nn = nn - float(np.dot(nn, t[i])) * t[i]
            normals[i] = nn / np.linalg.norm(nn)
        binormals = np.cross(t, normals)
        return smp, normals, binormals


# ---------------------------------------------------------------------------
# Rasterize ống lên lưới
# ---------------------------------------------------------------------------
def _reference_grid(reference: object) -> Tuple[np.ndarray, Tuple[int, int, int]]:
    if isinstance(reference, tuple) and len(reference) == 2:
        affine = validate_voxel_affine(reference[0], name="reference.affine")
        shape = tuple(int(x) for x in reference[1])  # type: ignore[arg-type]
    elif hasattr(reference, "affine") and hasattr(reference, "data"):
        affine = validate_voxel_affine(reference.affine, name="reference.affine")  # type: ignore[attr-defined]
        shape = tuple(int(x) for x in reference.data.shape)  # type: ignore[attr-defined]
    else:
        raise GeometryError("reference: cần LabelMap/Volume hoặc (affine, shape)")
    if len(shape) != 3 or any(s <= 0 for s in shape):
        raise GeometryError(f"reference: shape [k, j, i] không hợp lệ: {shape}")
    return affine, (shape[0], shape[1], shape[2])


def _require_certified_mask_coverage(path: CanalPath, *, error_cls: type = GeometryError) -> None:
    """Fail closed whenever ``mask_coverage_certified`` is present and not exact ``True``."""
    prov = getattr(path, "provenance", None)
    if isinstance(prov, Mapping) and "mask_coverage_certified" in prov:
        if prov["mask_coverage_certified"] is not True:
            raise error_cls(
                "path: đường ống từ mask chưa được chứng nhận phủ kín nguồn "
                "(mask coverage certification: mask_coverage_certified != True, fail closed)"
            )


def _scaled_norm_rows(v: np.ndarray) -> np.ndarray:
    """Overflow-safe row-wise Euclidean norm using max-abs scaling."""
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        m = np.max(np.abs(v), axis=1)
        safe_m = np.where(m > 0.0, m, 1.0)
        u = v / safe_m[:, None]
        return m * np.sqrt(np.sum(u * u, axis=1))


def canal_to_labelmap(
    path: CanalPath,
    reference: object,
    *,
    allow_clip: bool = False,
    stamp_fraction: float = 0.2,
    polyline_tol_mm: float = POLYLINE_TOL_MM,
) -> LabelMap:
    """Rasterize ống thành ``LabelMap`` trên lưới ``reference`` (LabelMap, Volume hoặc (affine, shape)).

    Ống MÔ HÌNH ⊇ ống thật (không bao giờ nhỏ hơn, tới mức tâm-voxel): hợp các capsule quanh
    polyline có cận sai số chứng minh được (``CanalPath.bounded_polyline``), bán kính =
    ``conservative_radii_mm`` + cận. Capsule được lát bằng quả cầu cách nhau ≤ h dọc dây cung với
    bán kính sqrt(R² + (h/2)²) — phủ chính xác capsule (điểm cách trục R, lệch dọc ≤ h/2); phần dư
    ≤ (h/2)²/(2R). h = ``stamp_fraction`` × spacing nhỏ nhất. Hai đầu là bán cầu (thể tích thẳng ≈
    πR²L + 4/3·πR³). Đúng với affine xoay. Raise nếu ống (kể cả bán kính) ra ngoài lưới trừ khi
    ``allow_clip=True``; kết quả rỗng → raise.
    """
    if not isinstance(path, CanalPath):
        raise GeometryError("path: cần CanalPath")
    _require_certified_mask_coverage(path, error_cls=GeometryError)
    affine, shape = _reference_grid(reference)
    frac = _positive(stamp_fraction, "stamp_fraction")
    if frac > 1.0:
        raise GeometryError("stamp_fraction phải trong (0, 1]")
    lin = affine[:3, :3]
    spacing = np.linalg.norm(lin, axis=0)
    h = frac * float(spacing.min())
    poly, piece_r, bound, _ = path.bounded_polyline(polyline_tol_mm)
    inv = np.linalg.inv(affine)
    row_norm = np.linalg.norm(inv[:3, :3], axis=1)
    nk, nj, ni = shape
    maxidx = np.array([ni - 1, nj - 1, nk - 1])
    out = np.zeros(shape, dtype=bool)
    for q in range(poly.shape[0] - 1):
        a, b = poly[q], poly[q + 1]
        big_r = float(piece_r[q]) + bound
        r_st = math.sqrt(big_r * big_r + (0.5 * h) ** 2)
        length = float(np.linalg.norm(b - a))
        n_st = max(2, int(math.ceil(length / h)) + 1)
        centers = a[None, :] + np.linspace(0.0, 1.0, n_st)[:, None] * (b - a)[None, :]
        for p in centers:
            c = (inv @ np.append(p, 1.0))[:3]
            half = r_st * row_norm + 1.0
            lo = np.floor(c - half).astype(np.int64)
            hi = np.ceil(c + half).astype(np.int64)
            if (np.any(lo < 0) or np.any(hi > maxidx)) and not allow_clip:
                raise GeometryError(
                    "ống (kèm bán kính) vượt ngoài lưới tham chiếu — không rasterize "
                    "(đặt allow_clip=True nếu chấp nhận cắt tại biên FOV)"
                )
            lo = np.maximum(lo, 0)
            hi = np.minimum(hi, maxidx)
            if np.any(hi < lo):
                continue
            ii, jj, kk = np.meshgrid(
                np.arange(lo[0], hi[0] + 1),
                np.arange(lo[1], hi[1] + 1),
                np.arange(lo[2], hi[2] + 1),
                indexing="ij",
            )
            world = (
                lin[:, 0][None, :] * ii.reshape(-1, 1)
                + lin[:, 1][None, :] * jj.reshape(-1, 1)
                + lin[:, 2][None, :] * kk.reshape(-1, 1)
                + affine[:3, 3][None, :]
            )
            d2 = np.sum((world - p[None, :]) ** 2, axis=1)
            hit = (d2 <= r_st * r_st).reshape(ii.shape)
            sub = out[lo[2]: hi[2] + 1, lo[1]: hi[1] + 1, lo[0]: hi[0] + 1]
            sub |= np.transpose(hit, (2, 1, 0))
    if not bool(out.any()):
        raise GeometryError("rasterize cho mask rỗng — ống nhỏ hơn voxel hoặc nằm ngoài lưới")
    return LabelMap(out, affine)


# ---------------------------------------------------------------------------
# Khoảng cách implant <-> ống
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CanalClearance:
    """Khoảng cách bề mặt implant ↔ ống: CẬN DƯỚI BẢO THỦ (mm, âm khi xuyên) + điểm gần nhất.

    ``clearance_mm`` và ``collides`` là giá trị DÙNG ĐỂ QUYẾT ĐỊNH: đã trừ cận sai số polyline
    và dùng bán kính bảo thủ của ống. ``clearance_estimate_mm`` (bán kính ước lượng, không trừ cận)
    chỉ để tham khảo/hiển thị — KHÔNG dùng cho quyết định an toàn (có thể cao hơn thật).
    """

    clearance_mm: float
    collides: bool
    clearance_estimate_mm: float
    centerline_distance_mm: float
    implant_point_lps: Tuple[float, float, float]
    canal_point_lps: Tuple[float, float, float]
    implant_param: float                 # 0 = platform, 1 = apex
    canal_arc_mm: float                  # vị trí dọc ống (arc polyline, ≤ arc thật)
    canal_radius_mm: float               # bán kính bảo thủ tại điểm gần nhất (đã cộng cận)
    implant_radius_mm: float
    polyline_error_bound_mm: float
    model: str                           # "swept_sphere_lower_bound"
    exactness: str                       # "exact_lateral" | "lower_bound_end_cap" | "lower_bound"


def _min_gap(
    qa: np.ndarray, qb: np.ndarray, rq: np.ndarray, p0: np.ndarray, p1: np.ndarray,
    r0i: float, r1i: float,
):
    """min trên (λ, đoạn, s) của |A(λ) − C(s)| − r_i(λ) − rq (rq hằng theo đoạn).

    Theo s: nghiệm đóng (chiếu lên đoạn) dùng chuẩn hóa max-abs chống tràn số và chống triệt
    tiêu ``w*w - wpar*wpar``; theo λ: hàm lồi một biến ⇒ chia ba 100 vòng từng đoạn kèm các ứng
    viên nghiệm đóng ``λ=0, 1, λ_proj, s_end0, s_end1``. Fail closed ``GeometryError`` khi bất kỳ
    giá trị trung gian nào không hữu hạn.
    """
    if not (
        np.all(np.isfinite(qa))
        and np.all(np.isfinite(qb))
        and np.all(np.isfinite(rq))
        and np.all(np.isfinite(p0))
        and np.all(np.isfinite(p1))
        and math.isfinite(r0i)
        and math.isfinite(r1i)
    ):
        raise GeometryError("đầu vào khoảng cách đoạn-đoạn không hữu hạn")

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        d = qb - qa
        d1 = p1 - p0
    if not (np.all(np.isfinite(d)) and np.all(np.isfinite(d1))):
        raise GeometryError("vector đoạn ống hoặc implant bị tràn số (không hữu hạn)")

    seg_len = _scaled_norm_rows(d)
    if not np.all(np.isfinite(seg_len)) or np.any(seg_len <= 1e-12):
        raise GeometryError("đoạn ống suy biến hoặc không hữu hạn")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        dh = d / seg_len[:, None]
    if not np.all(np.isfinite(dh)):
        raise GeometryError("hướng đơn vị đoạn ống không hữu hạn")

    def inner(lam):
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            a_pt = p0[None, :] + lam[:, None] * d1[None, :]
            w = a_pt - qa
            wpar = np.sum(w * dh, axis=1)
            a = np.clip(wpar, 0.0, seg_len)
            diff = w - a[:, None] * dh
            dist = _scaled_norm_rows(diff)
        if not (
            np.all(np.isfinite(a_pt))
            and np.all(np.isfinite(w))
            and np.all(np.isfinite(wpar))
            and np.all(np.isfinite(a))
            and np.all(np.isfinite(dist))
        ):
            raise GeometryError("khoảng cách đoạn-đoạn không hữu hạn (overflow)")
        return dist, a

    def objective(lam):
        dist, _ = inner(lam)
        with np.errstate(over="ignore", invalid="ignore"):
            val = dist - rq - (r0i + lam * (r1i - r0i))
        if not np.all(np.isfinite(val)):
            raise GeometryError("hàm mục tiêu khoảng cách không hữu hạn (overflow)")
        return val

    nseg = qa.shape[0]
    lo, hi = np.zeros(nseg), np.ones(nseg)
    for _ in range(100):
        m1 = lo + (hi - lo) / 3.0
        m2 = hi - (hi - lo) / 3.0
        left = objective(m1) <= objective(m2)
        hi = np.where(left, m2, hi)
        lo = np.where(left, lo, m1)

    # Scale-invariant analytical closest-point candidates along [p0, p1] (overflow-safe).
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        r0 = p0[None, :] - qa
        d1_max = float(np.max(np.abs(d1)))
        if d1_max > 0.0:
            u1_dir = d1 / d1_max
            d1_len_scaled = float(np.sqrt(np.sum(u1_dir * u1_dir)))
            d1_unit = u1_dir / d1_len_scaled
            d1_norm = d1_max * d1_len_scaled
            s_end0 = np.clip(np.sum((qa - p0[None, :]) * d1_unit[None, :], axis=1) / d1_norm, 0.0, 1.0)
            s_end1 = np.clip(np.sum((qb - p0[None, :]) * d1_unit[None, :], axis=1) / d1_norm, 0.0, 1.0)
        else:
            s_end0 = np.zeros(nseg)
            s_end1 = np.zeros(nseg)
        sc = np.maximum(
            np.maximum(d1_max, np.max(np.abs(d), axis=1)),
            np.max(np.abs(r0), axis=1),
        )
        sc = np.where(sc > 0.0, sc, 1.0)
        u1 = d1[None, :] / sc[:, None]
        u2 = d / sc[:, None]
        ur = r0 / sc[:, None]
        aa = np.sum(u1 * u1, axis=1)
        ee = np.sum(u2 * u2, axis=1)
        bb = np.sum(u2 * u1, axis=1)
        cc = np.sum(ur * u1, axis=1)
        ff = np.sum(u2 * ur, axis=1)
        denom = aa * ee - bb * bb
        safe_den = np.where(denom > 1e-24 * aa * np.maximum(ee, 1.0), denom, 1.0)
        s_par = np.where(
            denom > 1e-24 * aa * np.maximum(ee, 1.0),
            np.clip((bb * ff - cc * ee) / safe_den, 0.0, 1.0),
            s_end0,
        )
        t_nom = bb * s_par + ff
        lam_proj = np.where(t_nom < 0.0, s_end0, np.where(t_nom > ee, s_end1, s_par))
        s_end0 = np.where(np.isfinite(s_end0), np.clip(s_end0, 0.0, 1.0), 0.0)
        s_end1 = np.where(np.isfinite(s_end1), np.clip(s_end1, 0.0, 1.0), 0.0)
        lam_proj = np.where(np.isfinite(lam_proj), np.clip(lam_proj, 0.0, 1.0), 0.0)

    cand = [0.5 * (lo + hi), np.zeros(nseg), np.ones(nseg), lam_proj, s_end0, s_end1]
    stack = np.vstack([objective(c) for c in cand])
    if not np.all(np.isfinite(stack)):
        raise GeometryError("kết quả tối ưu khoảng cách không hữu hạn")
    which = np.argmin(stack, axis=0)
    lam_best = np.choose(which, cand)
    f_best = np.min(stack, axis=0)
    j = int(np.argmin(f_best))
    dist, a = inner(lam_best)
    if not (math.isfinite(float(f_best[j])) and math.isfinite(float(dist[j])) and math.isfinite(float(a[j]))):
        raise GeometryError("kết quả khoảng cách không hữu hạn")
    return float(f_best[j]), j, float(lam_best[j]), float(dist[j]), float(a[j]), dh[j]


def implant_canal_clearance_from_implant(
    path: CanalPath,
    imp: Implant,
    *,
    apex_diameter_mm: Optional[float] = None,
    polyline_tol_mm: float = POLYLINE_TOL_MM,
) -> CanalClearance:
    """Như ``implant_canal_clearance_mm`` nhưng nhận ``ivn.geom.geometry.Implant``.

    ``Implant.diameter_mm`` là đường kính tại platform; ``apex_diameter_mm`` (tùy chọn) cho
    thân nón cụt (đường kính tại đáy).
    """
    entry = _finite_vec3(imp.entry_lps, "imp.entry_lps")
    apex = _finite_vec3(imp.apex_lps, "imp.apex_lps")
    with np.errstate(over="ignore", invalid="ignore"):
        axis = apex - entry
    if not np.all(np.isfinite(axis)):
        raise GeometryError("implant: hiệu apex - entry không hữu hạn")
    unit_axis, length = _safe_unit_vec3(axis, "implant.axis")
    if not math.isfinite(length) or length <= 1e-9:
        raise GeometryError("implant: chiều dài phải > 0 và hữu hạn")
    return implant_canal_clearance_mm(
        path,
        platform_lps=entry,
        axis=unit_axis,
        length_mm=length,
        radius_mm=_positive(imp.diameter_mm, "imp.diameter_mm") / 2.0,
        apex_radius_mm=None
        if apex_diameter_mm is None
        else _positive(apex_diameter_mm, "apex_diameter_mm") / 2.0,
        polyline_tol_mm=polyline_tol_mm,
    )


def implant_canal_clearance_mm(
    path: CanalPath,
    *,
    platform_lps: Sequence[float],
    axis: Sequence[float],
    length_mm: float,
    radius_mm: float,
    apex_radius_mm: Optional[float] = None,
    polyline_tol_mm: float = POLYLINE_TOL_MM,
) -> CanalClearance:
    """CẬN DƯỚI BẢO THỦ của khoảng cách bề mặt implant ↔ ống (fail closed).

    Implant = bao lồi của hai quả cầu (platform bán kính ``radius_mm``, đáy bán kính
    ``apex_radius_mm`` hoặc bằng ``radius_mm`` nếu trụ) dọc ``axis`` dài ``length_mm``; bao này
    chứa implant thật (trụ đầu phẳng hoặc nón cụt) nên khoảng cách đo ≤ thật.
    Ống = spline được lấy mẫu DÀY NỘI BỘ (không phụ thuộc người gọi) với cận sai số chứng minh
    được (``CanalPath.bounded_polyline``: max‖C''‖·Δu²/8 ≤ ``polyline_tol_mm``); mỗi đoạn mẫu là
    capsule bán kính (max bán kính hai đầu, bảo thủ) + cận. Do ống thật ⊆ hợp các capsule này,
        clearance_mm = min_{λ,đoạn,s} |A(λ) − C(s)| − r_i(λ) − (r_ống_bảo_thủ + cận) ≤ khoảng cách thật.
    ``collides = clearance_mm < 0``. ``exactness``: "exact_lateral" = trụ, điểm gần nhất ở thân
    (chính xác với mô hình capsule, sai lệch thật ≤ cận); "lower_bound_end_cap" = trụ đầu phẳng,
    điểm gần nhất ở đầu (thật có thể lớn hơn); "lower_bound" = nón cụt (bao lồi hai cầu chứa nón cụt).
    Khi ống từ mask (``source="from_mask"``), bán kính bảo thủ gồm cận trên bán kính + sai lệch trục.
    Âm: độ sâu xuyên ≈ r_i + r_c − khoảng cách trục (hai trục cắt nhau ⇒ −(r_i + r_c)).
    Không có ngưỡng lâm sàng nào ở đây.
    """
    p0 = _finite_vec3(platform_lps, "platform_lps")
    ax_raw = _finite_vec3(axis, "axis")
    ax, _ = _safe_unit_vec3(ax_raw, "axis")
    length = _positive(length_mm, "length_mm")
    r0i = _positive(radius_mm, "radius_mm")
    r1i = r0i if apex_radius_mm is None else _positive(apex_radius_mm, "apex_radius_mm")
    if not isinstance(path, CanalPath):
        raise GeometryError("path: cần CanalPath")
    _require_certified_mask_coverage(path, error_cls=GeometryError)
    with np.errstate(over="ignore", invalid="ignore"):
        p1 = p0 + ax * length
        seg_vec = p1 - p0
    if not np.all(np.isfinite(p1)) or not np.all(np.isfinite(seg_vec)):
        raise GeometryError("implant: tọa độ đoạn trục không hữu hạn (overflow)")
    seg_len = float(math.hypot(float(seg_vec[0]), float(seg_vec[1]), float(seg_vec[2])))
    if not math.isfinite(seg_len) or seg_len <= 0.0:
        raise GeometryError("implant: đoạn trục bị suy biến (chiều dài thực bằng 0)")
    if abs(seg_len - length) > max(1e-6 * length, 1e-9):
        raise GeometryError(
            "implant: đoạn trục mất chính xác số học (chiều dài thực lệch so với length_mm)"
        )
    if (
        float(np.max(np.abs(p0))) > _MAX_COORD_ABS_MM
        or float(np.max(np.abs(p1))) > _MAX_COORD_ABS_MM
        or max(length, r0i, r1i) > _MAX_COORD_ABS_MM
    ):
        raise GeometryError(
            "implant: tọa độ hoặc kích thước vượt giới hạn an toàn số học (chính xác > 1e12 mm)"
        )

    poly, piece_r, bound, arc = path.bounded_polyline(polyline_tol_mm, conservative=True)
    if not (np.all(np.isfinite(poly)) and np.all(np.isfinite(piece_r)) and math.isfinite(bound)):
        raise GeometryError("path: polyline chứa giá trị không hữu hạn")
    if float(np.max(np.abs(poly))) > _MAX_COORD_ABS_MM or float(np.max(np.abs(piece_r))) > _MAX_COORD_ABS_MM:
        raise GeometryError("path: tọa độ hoặc bán kính vượt giới hạn an toàn số học (> 1e12 mm)")
    qa, qb = poly[:-1], poly[1:]
    gap, j, lam_s, dist_j, a_j, dh_j = _min_gap(qa, qb, piece_r + bound, p0, p1, r0i, r1i)
    if not math.isfinite(gap):
        raise GeometryError("khoảng cách không hữu hạn — không đo")
    # tham khảo: bán kính ước lượng, không trừ cận (KHÔNG dùng quyết định)
    _, piece_est, _, _ = path.bounded_polyline(polyline_tol_mm, conservative=False)
    est, *_ = _min_gap(qa, qb, piece_est, p0, p1, r0i, r1i)

    imp_pt = p0 + lam_s * (p1 - p0)
    canal_pt = qa[j] + a_j * dh_j
    r_imp = r0i + lam_s * (r1i - r0i)
    end_tol = 1e-6
    tapered = abs(r1i - r0i) > 1e-12
    if tapered:
        exactness = "lower_bound"
    elif end_tol < lam_s < 1.0 - end_tol:
        exactness = "exact_lateral"
    else:
        exactness = "lower_bound_end_cap"
    return CanalClearance(
        clearance_mm=float(gap),
        collides=bool(gap < 0.0),
        clearance_estimate_mm=float(est),
        centerline_distance_mm=dist_j,
        implant_point_lps=(float(imp_pt[0]), float(imp_pt[1]), float(imp_pt[2])),
        canal_point_lps=(float(canal_pt[0]), float(canal_pt[1]), float(canal_pt[2])),
        implant_param=lam_s,
        canal_arc_mm=float(arc[j] + a_j),
        canal_radius_mm=float(piece_r[j] + bound),
        implant_radius_mm=float(r_imp),
        polyline_error_bound_mm=bound,
        model="swept_sphere_lower_bound",
        exactness=exactness,
    )


# ---------------------------------------------------------------------------
# Trục giữa từ mask
# ---------------------------------------------------------------------------
_HALF_NEIGHBORS = [
    (dk, dj, di)
    for dk in (-1, 0, 1)
    for dj in (-1, 0, 1)
    for di in (-1, 0, 1)
    if (dk, dj, di) > (0, 0, 0)
]  # 13 hướng (nửa 26-lân cận)


def _slice_pair(n: int, d: int) -> Tuple[slice, slice]:
    if d >= 0:
        return slice(0, n - d), slice(d, n)
    return slice(-d, n), slice(0, n + d)


def _min_transverse_dist_2d(pts_a: np.ndarray, pts_b: np.ndarray) -> float:
    """Khoảng cách Euclid 2D nhỏ nhất giữa hai tập điểm mặt cắt ngang (buccal, vertical)."""
    if pts_a.shape[0] == 0 or pts_b.shape[0] == 0:
        return math.inf
    if pts_a.shape[0] * pts_b.shape[0] <= 4096:
        diff = pts_a[:, None, :] - pts_b[None, :, :]
        return float(np.sqrt(np.min(np.sum(diff * diff, axis=2))))
    d, _ = cKDTree(pts_b).query(pts_a, k=1)
    return float(np.min(d))


def _transverse_jump_2d(pts_a: np.ndarray, pts_b: np.ndarray) -> float:
    """Khoảng lệch ngang 2D giữa hai mặt cắt (max khoảng cách trọng tâm, trung vị, và biên gần nhất)."""
    if pts_a.shape[0] == 0 or pts_b.shape[0] == 0:
        return math.inf
    mean_a = np.mean(pts_a, axis=0)
    mean_b = np.mean(pts_b, axis=0)
    d_mean = float(np.linalg.norm(mean_a - mean_b))
    med_a = np.median(pts_a, axis=0)
    med_b = np.median(pts_b, axis=0)
    d_med = float(np.linalg.norm(med_a - med_b))
    d_edge = _min_transverse_dist_2d(pts_a, pts_b)
    return max(d_mean, d_med, d_edge)


def _max_pairwise_dist(pts: np.ndarray) -> float:
    """Đường kính Euclid lớn nhất giữa mọi cặp điểm trong ``pts`` (M, D)."""
    if pts.shape[0] <= 1:
        return 0.0
    diff = pts[:, None, :] - pts[None, :, :]
    return float(np.sqrt(np.max(np.sum(diff * diff, axis=2))))


def canal_continuity_from_mask(
    mask: LabelMap,
    arch: ArchCurve,
    *,
    site_s_mm: float,
    window_mm: float,
    max_gap_mm: float,
    path: Optional[CanalPath] = None,
    corridor_mm: Optional[float] = None,
) -> CanalContinuity:
    """Chiếu tâm voxel ống gốc lên các trạm cách đều của cung pano (phải → trái) theo chuỗi 3D.

    Gắn bằng chứng trạm theo thành phần liên thông 26-lân cận và hành lang mặt cắt 3D
    (hoặc quanh ``path`` nếu caller truyền vào). Không gom mảnh rời rạc xa khỏi chuỗi 3D để che
    đoạn đứt cục bộ; fail closed khi nhiều chuỗi 3D không tương thích cạnh tranh tại cửa sổ kiểm.
    """
    if not isinstance(mask, LabelMap):
        raise GeometryError("mask: cần LabelMap")
    if path is not None:
        if not isinstance(path, CanalPath):
            raise GeometryError("path: cần CanalPath hoặc None")
        _require_certified_mask_coverage(path, error_cls=GeometryError)
    corr_opt = None if corridor_mm is None else _positive(corridor_mm, "corridor_mm")
    try:
        _validate_arch_curve(arch, allow_collinear=True, require_uniform_s=True)
    except PanoError as exc:
        raise GeometryError(str(exc)) from exc
    if arch.arch_jaw == "upper":
        raise GeometryError("canal: cần cung hàm dưới hoặc cung chung")
    site = _validate_non_negative_float(site_s_mm, "site_s_mm")
    s = arch.sample_s_mm
    step = float(arch.arc_length_mm) / (len(s) - 1)
    if not np.allclose(s, np.linspace(0.0, arch.arc_length_mm, len(s)), rtol=0, atol=math.ulp(float(arch.arc_length_mm))):
        raise GeometryError("canal: cần các trạm cách đều theo độ dài cung")
    if site == arch.midline_s_mm or site > arch.arc_length_mm:
        raise GeometryError("canal_terminal: vị trí nằm trên đường giữa hoặc ngoài cung")

    site_side = -1 if site < arch.midline_s_mm else 1
    sides = np.zeros(len(s), dtype=np.int8)
    data = mask.data
    if not bool(data.any()):
        return CanalContinuity(
            sides=tuple(map(int, sides)), step_mm=step, site_index=site / step,
            site_side=site_side, window_mm=window_mm, max_gap_mm=max_gap_mm,
        )

    # Cắt bbox sát mask, lọc hành lang path (nếu có) TRƯỚC khi gán nhãn 26-liên thông (P1-05)
    kk_any = np.where(data.any(axis=(1, 2)))[0]
    jj_any = np.where(data.any(axis=(0, 2)))[0]
    ii_any = np.where(data.any(axis=(0, 1)))[0]
    k0, k1 = int(kk_any[0]), int(kk_any[-1]) + 1
    j0, j1 = int(jj_any[0]), int(jj_any[-1]) + 1
    i0, i1 = int(ii_any[0]), int(ii_any[-1]) + 1
    sub = data[k0:k1, j0:j1, i0:i1]
    kk, jj, ii = np.nonzero(sub)
    ijk = np.column_stack([ii + i0, jj + j0, kk + k0]).astype(np.float64)
    affine = np.asarray(mask.affine, dtype=np.float64)
    xyz = ijk @ affine[:3, :3].T + affine[:3, 3]
    sp_max = max(mask.spacing)
    half_diag = _voxel_half_diagonal_mm(affine[:3, :3])

    # Nếu caller cung cấp path đã chọn, chỉ giữ voxel trong hành lang 3D quanh path
    path_poly: Optional[np.ndarray] = None
    path_center_tol: float = math.inf
    if path is not None:
        poly, piece_r, bound, _ = path.bounded_polyline(POLYLINE_TOL_MM, conservative=True)
        d_path, q_path = _point_to_segments_nearest(xyz, poly[:-1], poly[1:])
        extra = corr_opt if corr_opt is not None else max(half_diag, 2.0 * sp_max)
        keep = d_path <= (piece_r[q_path] + bound + extra)
        if not bool(keep.any()):
            return CanalContinuity(
                sides=tuple(map(int, sides)), step_mm=step, site_index=site / step,
                site_side=site_side, window_mm=window_mm, max_gap_mm=max_gap_mm,
            )
        kk = kk[keep]
        jj = jj[keep]
        ii = ii[keep]
        xyz = xyz[keep]
        path_poly = poly
        path_center_tol = (
            (corr_opt if corr_opt is not None else max(half_diag, 1.5 * sp_max))
            + float(bound)
            + float(np.max(path.axis_error_mm))
        )

    d_xy, indices = cKDTree(arch.sample_points_lps[:, :2]).query(xyz[:, :2])
    vox_side = np.sign(s[indices] - arch.midline_s_mm).astype(np.int8)

    # Tọa độ mặt cắt ngang SE(3)-bất biến (buccal, vertical) tại trạm gần nhất trên cung
    t_hat = arch.sample_tangents_lps[indices]
    b_hat = arch.sample_buccal_normals_lps[indices]
    u_hat = np.cross(t_hat, b_hat)
    u_norm = np.linalg.norm(u_hat, axis=1, keepdims=True)
    u_hat = np.where(u_norm > 1e-12, u_hat / np.maximum(u_norm, 1e-12), np.array([[0.0, 0.0, 1.0]]))
    rel = xyz - arch.sample_points_lps[indices]
    trans_2d = np.column_stack([np.sum(rel * b_hat, axis=1), np.sum(rel * u_hat, axis=1)])

    tol_trans = corr_opt if corr_opt is not None else max(2.5 * sp_max, 3.0)
    try:
        w_val = float(window_mm)
        w_eff = (w_val if math.isfinite(w_val) and w_val >= 0.0 else 0.0) + 0.5 * step
    except (TypeError, ValueError):
        w_eff = 0.5 * step

    cids = np.zeros(len(xyz), dtype=np.int32)
    label_struct = np.ones((3, 3, 3), dtype=np.int8)
    for side_val in (-1, 1):
        side_mask = vox_side == side_val
        if not bool(side_mask.any()):
            continue
        kk_s = kk[side_mask]
        jj_s = jj[side_mask]
        ii_s = ii[side_mask]
        ks0, js0, is0 = int(kk_s.min()), int(jj_s.min()), int(ii_s.min())
        sub_side = np.zeros(
            (int(kk_s.max()) - ks0 + 1, int(jj_s.max()) - js0 + 1, int(ii_s.max()) - is0 + 1),
            dtype=bool,
        )
        sub_side[kk_s - ks0, jj_s - js0, ii_s - is0] = True
        comp_side, n_comp_side = ndimage.label(sub_side, structure=label_struct)
        cids[side_mask] = comp_side[kk_s - ks0, jj_s - js0, ii_s - is0]
        if n_comp_side == 1:
            sides[indices[side_mask]] = side_val
            continue
        u_cids = np.arange(1, n_comp_side + 1, dtype=np.int32)

        # Tóm tắt từng thành phần 26-liên thông trên cùng bên
        comps = []
        for cid in u_cids:
            m_c = side_mask & (cids == cid)
            idx_c = indices[m_c]
            st_c = np.unique(idx_c)
            s_lo, s_hi = int(st_c[0]), int(st_c[-1])
            t_c = trans_2d[m_c]
            xyz_c = xyz[m_c]
            comps.append({
                "st": st_c,
                "s_lo": s_lo,
                "s_hi": s_hi,
                "lo_pts": t_c[idx_c == s_lo],
                "hi_pts": t_c[idx_c == s_hi],
                "t_all": t_c,
                "xyz_all": xyz_c,
                "t_centroid": np.mean(t_c, axis=0),
                "t_median": np.median(t_c, axis=0),
                "xyz_centroid": np.mean(xyz_c, axis=0),
                "xyz_median": np.median(xyz_c, axis=0),
                "idx_all": idx_c,
                "n_vox": int(np.count_nonzero(m_c)),
                "med_dxy": float(np.median(d_xy[m_c])),
            })
        comps.sort(key=lambda c: (c["s_lo"], c["s_hi"], -c["n_vox"], round(c["med_dxy"], 6)))
        overlap_tol = min(tol_trans, 1.5 * sp_max)

        def _step_limit_for_gap(gap_s_mm: float) -> float:
            if corr_opt is not None:
                return tol_trans
            return min(tol_trans, max(1.5 * sp_max, 0.35 * max(0.0, gap_s_mm)))

        def _stations_trans_map(comp_list: list) -> dict:
            st_map: dict = {}
            for c_item in comp_list:
                idx_a = c_item["idx_all"]
                t_a = c_item["t_all"]
                for st_i in c_item["st"]:
                    st_int = int(st_i)
                    pts_i = t_a[idx_a == st_int]
                    if st_int in st_map:
                        st_map[st_int] = np.vstack([st_map[st_int], pts_i])
                    else:
                        st_map[st_int] = pts_i
            return st_map

        def _stations_xyz_map(comp_list: list) -> dict:
            xyz_map: dict = {}
            for c_item in comp_list:
                idx_a = c_item["idx_all"]
                x_a = c_item["xyz_all"]
                for st_i in c_item["st"]:
                    st_int = int(st_i)
                    pts_i = x_a[idx_a == st_int]
                    if st_int in xyz_map:
                        xyz_map[st_int] = np.vstack([xyz_map[st_int], pts_i])
                    else:
                        xyz_map[st_int] = pts_i
            return xyz_map

        def _chain_consec_ok(comp_list: list) -> bool:
            st_map = _stations_trans_map(comp_list)
            st_owners: dict = {}
            for c_pos, c_item in enumerate(comp_list):
                for st_i in c_item["st"]:
                    st_owners.setdefault(int(st_i), set()).add(c_pos)
            st_sorted = sorted(st_map.keys())
            for k_i in range(len(st_sorted) - 1):
                sa_i, sb_i = st_sorted[k_i], st_sorted[k_i + 1]
                ds_mm = max(0.0, float(s[sb_i] - s[sa_i]))
                lim_i = _step_limit_for_gap(ds_mm)
                own_a, own_b = st_owners[sa_i], st_owners[sb_i]
                if own_a != own_b or len(own_a) > 1 or len(own_b) > 1:
                    if _transverse_jump_2d(st_map[sa_i], st_map[sb_i]) > lim_i:
                        return False
                elif _min_transverse_dist_2d(st_map[sa_i], st_map[sb_i]) > lim_i:
                    return False
            # Enforce total chain transverse drift & corridor containment across components
            # and inter-component endpoints (prevents thick-tube or tilted-island staircases).
            if len(comp_list) >= 2:
                comp_means = np.array([c_item["t_centroid"] for c_item in comp_list], dtype=np.float64)
                comp_meds = np.array([c_item["t_median"] for c_item in comp_list], dtype=np.float64)
                if _max_pairwise_dist(comp_means) > tol_trans + 1e-9:
                    return False
                if _max_pairwise_dist(comp_meds) > tol_trans + 1e-9:
                    return False
                hop_ends = [np.mean(comp_list[0]["hi_pts"], axis=0), np.mean(comp_list[-1]["lo_pts"], axis=0)]
                for c_mid in comp_list[1:-1]:
                    hop_ends.append(np.mean(c_mid["lo_pts"], axis=0))
                    hop_ends.append(np.mean(c_mid["hi_pts"], axis=0))
                if _max_pairwise_dist(np.array(hop_ends, dtype=np.float64)) > tol_trans + 1e-9:
                    return False
                if path_poly is not None:
                    check_pts = np.vstack([
                        np.array([c_item["xyz_centroid"] for c_item in comp_list], dtype=np.float64),
                        np.array([c_item["xyz_median"] for c_item in comp_list], dtype=np.float64),
                    ])
                    d_cent, _ = _point_to_segments_nearest(check_pts, path_poly[:-1], path_poly[1:])
                    if float(np.max(d_cent)) > path_center_tol + 1e-9:
                        return False
            return True

        # Station-ordered, non-transitive 3D chain builder:
        # Each component attaches to at most one compatible chain (never transitive all-pairs
        # chain-to-chain union), enforcing direct neighbor center-to-center transverse continuity,
        # cumulative inter-component transverse corridor <= tol_trans, start-to-end / all-pairs
        # transverse drift containment, and consecutive-station continuity.
        chain_groups: list = []
        for cb in comps:
            best_g: Optional[int] = None
            best_key: Optional[Tuple[float, float]] = None
            best_d_tr: float = 0.0
            for gi, grp_info in enumerate(chain_groups):
                grp_comps = grp_info["comps"]
                if grp_info["s_hi"] >= cb["s_lo"]:
                    all_st = grp_info["st_union"]
                    shared = np.intersect1d(all_st, cb["st"])
                    st_map = grp_info["st_map"]
                    if shared.size > 0:
                        d_shared = [
                            _transverse_jump_2d(st_map[int(si)], cb["t_all"][cb["idx_all"] == int(si)])
                            for si in shared
                        ]
                        d_tr = max(d_shared)
                    else:
                        d_checks = []
                        prev_sts = all_st[all_st < cb["s_lo"]]
                        if prev_sts.size > 0:
                            p_st = int(prev_sts[-1])
                            gap_p = max(0.0, float(s[cb["s_lo"]] - s[p_st]))
                            dp = _transverse_jump_2d(st_map[p_st], cb["lo_pts"])
                            if dp > _step_limit_for_gap(gap_p):
                                continue
                            d_checks.append(dp)
                        next_sts = all_st[all_st > cb["s_hi"]]
                        if next_sts.size > 0:
                            n_st = int(next_sts[0])
                            gap_n = max(0.0, float(s[n_st] - s[cb["s_hi"]]))
                            dn = _transverse_jump_2d(cb["hi_pts"], st_map[n_st])
                            if dn > _step_limit_for_gap(gap_n):
                                continue
                            d_checks.append(dn)
                        if not d_checks:
                            continue
                        d_tr = max(d_checks)
                    if d_tr > overlap_tol:
                        continue
                    gap_s = 0.0
                else:
                    gap_s = max(0.0, float(s[cb["s_lo"]] - s[grp_info["s_hi"]]))
                    step_lim = _step_limit_for_gap(gap_s)
                    d_tr = _transverse_jump_2d(grp_info["hi_pts"], cb["lo_pts"])
                    if d_tr > step_lim:
                        continue

                if grp_info["cum_jump_tr"] + d_tr > tol_trans + 1e-9:
                    continue

                cand_comps = grp_comps + [cb]
                if not _chain_consec_ok(cand_comps):
                    continue

                cand_key = (d_tr, gap_s)
                if best_key is None or cand_key < best_key:
                    best_key = cand_key
                    best_g = gi
                    best_d_tr = d_tr

            if best_g is None:
                st_m = _stations_trans_map([cb])
                chain_groups.append({
                    "comps": [cb],
                    "s_hi": cb["s_hi"],
                    "hi_pts": cb["hi_pts"],
                    "st_union": cb["st"].copy(),
                    "st_map": st_m,
                    "cum_jump_tr": 0.0,
                })
            else:
                gi_info = chain_groups[best_g]
                gi_info["comps"].append(cb)
                gi_info["cum_jump_tr"] += best_d_tr
                gi_info["st_union"] = np.unique(np.concatenate([gi_info["st_union"], cb["st"]]))
                gi_info["st_map"] = _stations_trans_map(gi_info["comps"])
                new_hi = int(gi_info["st_union"][-1])
                gi_info["s_hi"] = new_hi
                gi_info["hi_pts"] = gi_info["st_map"][new_hi]

        chains = []
        for grp_info in chain_groups:
            grp = grp_info["comps"]
            st_h = grp_info["st_union"]
            span_h = float(s[int(st_h[-1])] - s[int(st_h[0])])
            n_vox_h = sum(c["n_vox"] for c in grp)
            med_dxy_h = float(np.median([c["med_dxy"] for c in grp]))
            chains.append({
                "st": st_h,
                "n_st": int(st_h.size),
                "span": span_h,
                "n_vox": n_vox_h,
                "med_dxy": med_dxy_h,
                "s_start": float(s[int(st_h[0])]),
                "s_end": float(s[int(st_h[-1])]),
            })

        if len(chains) == 1:
            sides[chains[0]["st"]] = side_val
            continue

        if side_val != site_side:
            best = max(chains, key=lambda h: (h["n_st"], h["span"], h["n_vox"], -round(h["med_dxy"], 6)))
            sides[best["st"]] = side_val
            continue

        # Bên mục tiêu (site_side) có >= 2 chuỗi 3D không tương thích
        win_lo = site - w_eff
        win_hi = site + w_eff
        competing = [
            h for h in chains if h["s_start"] <= win_hi and h["s_end"] >= win_lo
        ]
        # Mở rộng phát hiện chuỗi cạnh tranh sát biên chuỗi phủ site (vd window_mm=0
        # khi kênh thật cụt ở s=7 còn mảnh nhiễu xa phủ s=8..15).
        if len(competing) == 1:
            c0 = competing[0]
            adj_lo = min(win_lo, c0["s_start"] - 1.5 * step)
            adj_hi = max(win_hi, c0["s_end"] + 1.5 * step)
            competing = [
                h for h in chains if h["s_start"] <= adj_hi and h["s_end"] >= adj_lo
            ]
        if len(competing) == 0:
            best = max(chains, key=lambda h: (h["n_st"], h["span"], h["n_vox"], -round(h["med_dxy"], 6)))
            sides[best["st"]] = side_val
            continue
        if len(competing) == 1:
            sides[competing[0]["st"]] = side_val
            continue

        # >= 2 chuỗi 3D không tương thích cạnh tranh trong cửa sổ kiểm (mập mờ / mảnh nhiễu xa)
        def _chain_fails(chain_dict: dict) -> bool:
            trial_sides = np.zeros(len(s), dtype=np.int8)
            trial_sides[chain_dict["st"]] = side_val
            trial = CanalContinuity(
                sides=tuple(map(int, trial_sides)),
                step_mm=step,
                site_index=site / step,
                site_side=site_side,
                window_mm=window_mm,
                max_gap_mm=max_gap_mm,
            )
            try:
                trial.require_continuous()
                return False
            except GeometryError:
                return True

        primary = max(
            competing, key=lambda h: (h["n_st"], h["span"], -round(h["med_dxy"], 6), h["n_vox"])
        )
        if _chain_fails(primary):
            # Giữ đúng chuỗi chính bị đứt để bảo toàn chẩn đoán canal_gap / canal_terminal thật
            sides[primary["st"]] = side_val
        else:
            failing = [h for h in competing if _chain_fails(h)]
            if failing:
                # Một chuỗi cạnh tranh (thường gần cung hơn) bị đứt — giữ chuỗi bị đứt (fail closed)
                chosen = min(failing, key=lambda h: (round(h["med_dxy"], 6), -h["n_st"], -h["span"]))
                sides[chosen["st"]] = side_val
            # Nếu tất cả chuỗi cạnh tranh đều đạt riêng lẻ -> mập mờ (ambiguous association),
            # để trống sides[site_side] = 0 để require_continuous() fail closed.

    return CanalContinuity(
        sides=tuple(map(int, sides)), step_mm=step, site_index=site / step,
        site_side=site_side, window_mm=window_mm, max_gap_mm=max_gap_mm,
    )


def centerline_from_mask(
    mask: LabelMap,
    start_lps: Sequence[float],
    end_lps: Sequence[float],
    *,
    center_bias: float = 2.0,
    smooth_sigma_mm: Optional[float] = None,
    control_spacing_mm: Optional[float] = None,
    max_voxels: int = 2_000_000,
    canal_continuity: Optional[CanalContinuity] = None,
) -> CanalPath:
    """Trục giữa + bán kính của ống từ mask (đường đi chi phí nhỏ nhất, Deschamps-Cohen 2001).

    Các bước: (1) EDT (mm, theo spacing dị hướng) trong mask; (2) đồ thị 26-lân cận trên voxel
    mask, độ dài cạnh Euclid theo mm, chi phí cạnh = độ dài × trung bình (edt_max/edt)^center_bias
    (nghịch với khoảng cách tới biên ⇒ đường đi bị hút về trục); (3) Dijkstra từ ``start`` tới
    ``end``; (4) làm trơn Gaussian theo độ dài cung (phản xạ lẻ ở hai đầu để không co đầu mút),
    giữ nguyên ``start``/``end``; (5) chọn điểm điều khiển cách đều ``control_spacing_mm``;
    (6) bán kính ước lượng từng điểm = EDT − 0.5·spacing_max (cùng quy ước nửa voxel với
    ``clearance_to_structure``), làm trơn cùng sigma, sàn 0.5·spacing_min (mask mỏng cỡ một
    voxel không phân giải được bán kính — số điểm bị sàn ghi vào ``provenance``).

    Bán kính ước lượng ``radii_mm`` THẤP HƠN thật hệ thống (tới ~1 voxel, nặng nhất khi spacing dị
    hướng) nên đường trả về còn mang ``radii_upper_mm`` (cận trên: max EDT cửa sổ 5³ + max(spacing))
    và ``axis_error_mm`` (dịch do làm trơn + max(spacing)); mọi phép đo khoảng cách / rasterize dùng
    ``conservative_radii_mm`` = cận trên + sai lệch trục ⇒ ống mô hình không nhỏ hơn ống thật.

    Mặc định: sigma = 2·spacing_max, khoảng điều khiển = 6·spacing_max (tham số thuật toán, ghi
    vào ``provenance``). Raise (fail closed) nếu: mask rỗng / start hoặc end ngoài lưới hay ngoài
    mask / hai đầu không liên thông / mask quá lớn (``max_voxels`` voxel trong bbox của mask — bộ
    nhớ ~ 16 B × 13 cạnh/voxel). Kết quả mang ``source="from_mask"``: ĐỀ XUẤT CHƯA ĐƯỢC DUYỆT.
    """
    if not isinstance(mask, LabelMap):
        raise GeometryError("mask: cần LabelMap")
    if canal_continuity is not None:
        if not isinstance(canal_continuity, CanalContinuity):
            raise GeometryError("canal_continuity: cần CanalContinuity")
        canal_continuity.require_continuous()
    s_lps = _finite_vec3(start_lps, "start_lps")
    e_lps = _finite_vec3(end_lps, "end_lps")
    if isinstance(center_bias, (bool, np.bool_, str, bytes)):
        raise GeometryError("center_bias: không nhận bool/chuỗi")
    cb = _num_array(center_bias, "center_bias")
    if cb.ndim != 0 or not (math.isfinite(float(cb)) and float(cb) >= 0.0):
        raise GeometryError("center_bias phải là số hữu hạn >= 0")
    bias = float(cb)
    if isinstance(max_voxels, (bool, np.bool_)) or not isinstance(max_voxels, (int, np.integer)):
        raise GeometryError("max_voxels phải là số nguyên")
    data = mask.data
    if not bool(data.any()):
        raise GeometryError("mask rỗng — không có ống để lấy trục giữa")
    sx, sy, sz = mask.spacing
    sp_max = max(sx, sy, sz)
    sp_min = min(sx, sy, sz)
    sigma = 2.0 * sp_max if smooth_sigma_mm is None else _positive(smooth_sigma_mm, "smooth_sigma_mm")
    cspace = (
        6.0 * sp_max if control_spacing_mm is None else _positive(control_spacing_mm, "control_spacing_mm")
    )
    affine = np.asarray(mask.affine)
    inv = np.linalg.inv(affine)

    def to_voxel(p: np.ndarray, name: str) -> Tuple[int, int, int]:
        ijk = inv @ np.append(p, 1.0)
        i, j, k = (int(round(float(x))) for x in ijk[:3])
        nk, nj, ni = data.shape
        if not (0 <= i < ni and 0 <= j < nj and 0 <= k < nk):
            raise GeometryError(f"{name} nằm ngoài lưới mask")
        if not bool(data[k, j, i]):
            raise GeometryError(f"{name} nằm ngoài mask (voxel gần nhất không thuộc ống)")
        return k, j, i

    sv = to_voxel(s_lps, "start_lps")
    ev = to_voxel(e_lps, "end_lps")
    if sv == ev:
        raise GeometryError("start và end rơi vào cùng một voxel")

    kk_any = np.where(data.any(axis=(1, 2)))[0]
    jj_any = np.where(data.any(axis=(0, 2)))[0]
    ii_any = np.where(data.any(axis=(0, 1)))[0]
    k0, k1 = int(kk_any[0]), int(kk_any[-1]) + 1
    j0, j1 = int(jj_any[0]), int(jj_any[-1]) + 1
    i0, i1 = int(ii_any[0]), int(ii_any[-1]) + 1
    bbox_vox = (k1 - k0) * (j1 - j0) * (i1 - i0)
    if bbox_vox > int(max_voxels):
        raise GeometryError(
            f"bbox mask có {bbox_vox} voxel > max_voxels={max_voxels} — cắt ROI quanh ống trước"
        )
    # đệm 1 voxel để EDT thấy nền ở biên bbox
    pad = 1
    sub = np.pad(data[k0:k1, j0:j1, i0:i1], pad, mode="constant", constant_values=False)
    nk, nj, ni = sub.shape
    off = np.array([k0 - pad, j0 - pad, i0 - pad])
    edt = ndimage.distance_transform_edt(sub, sampling=(sz, sy, sx))
    edt_max = float(edt.max())
    n = int(sub.sum())
    ids = np.full(sub.shape, -1, dtype=np.int32)
    ids[sub] = np.arange(n, dtype=np.int32)
    wvox = np.zeros(n)
    wvox[:] = (edt_max / edt[sub]) ** bias

    rows, cols, cost = [], [], []
    for dk, dj, di in _HALF_NEIGHBORS:
        ka, kb = _slice_pair(nk, dk)
        ja, jb = _slice_pair(nj, dj)
        ia, ib = _slice_pair(ni, di)
        m = sub[ka, ja, ia] & sub[kb, jb, ib]
        if not m.any():
            continue
        ra = ids[ka, ja, ia][m]
        rb = ids[kb, jb, ib][m]
        length = math.sqrt((dk * sz) ** 2 + (dj * sy) ** 2 + (di * sx) ** 2)
        rows.append(ra)
        cols.append(rb)
        cost.append(length * 0.5 * (wvox[ra] + wvox[rb]))
    if not rows:
        raise GeometryError("mask không có hai voxel kề nhau — không có đường đi")
    graph = coo_matrix(
        (np.concatenate(cost), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)
    ).tocsr()
    src = int(ids[sv[0] - int(off[0]), sv[1] - int(off[1]), sv[2] - int(off[2])])
    dst = int(ids[ev[0] - int(off[0]), ev[1] - int(off[1]), ev[2] - int(off[2])])
    dist, pred = dijkstra(graph, directed=False, indices=src, return_predecessors=True)
    if not np.isfinite(dist[dst]):
        raise GeometryError("start và end không liên thông trong mask (26-lân cận)")

    chain = [dst]
    while chain[-1] != src:
        nxt = int(pred[chain[-1]])
        if nxt < 0:
            raise GeometryError("không dựng lại được đường đi (predecessor lỗi)")
        chain.append(nxt)
    chain.reverse()
    chain_arr = np.array(chain, dtype=np.int64)
    kk, jj, ii = np.nonzero(sub)  # thứ tự trùng với ids (C-order)
    # Toàn bộ thành phần 26-liên thông nguồn chứa start & end (chính là tập đỉnh có dist hữu hạn)
    comp_ids = np.flatnonzero(np.isfinite(dist))
    ck, cj, ci = kk[comp_ids], jj[comp_ids], ii[comp_ids]
    comp_ijk = np.column_stack([ci + off[2], cj + off[1], ck + off[0]]).astype(np.float64)
    comp_lps = (affine[:3, :3] @ comp_ijk.T).T + affine[:3, 3]
    half_diag = _voxel_half_diagonal_mm(affine[:3, :3])

    vk, vj, vi = kk[chain_arr], jj[chain_arr], ii[chain_arr]
    ijk_full = np.column_stack([vi + off[2], vj + off[1], vk + off[0]]).astype(np.float64)
    path_lps = (affine[:3, :3] @ ijk_full.T).T + affine[:3, 3]
    edt_path = edt[vk, vj, vi]

    # tham số hóa theo arc rồi làm trơn
    seg = np.linalg.norm(np.diff(path_lps, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(arc[-1])
    if total <= 1e-9:
        raise GeometryError("đường đi suy biến")
    ds = 0.5 * sp_min
    m_samp = max(2, int(math.ceil(total / ds)) + 1)
    s_u = np.linspace(0.0, total, m_samp)
    pts_u = np.column_stack([np.interp(s_u, arc, path_lps[:, c]) for c in range(3)])
    edt_u = np.interp(s_u, arc, edt_path)
    sig = sigma / (total / (m_samp - 1))
    # Gaussian với phản xạ lẻ (đầu mút đứng yên); nếu cửa sổ dài hơn đường thì co sigma
    sig = min(sig, 0.25 * (m_samp - 1))
    pad_n = int(min(m_samp - 1, math.ceil(4.0 * sig) + 1))
    sm = np.empty_like(pts_u)
    for c in range(3):
        padded = np.pad(pts_u[:, c], pad_n, mode="reflect", reflect_type="odd")
        sm[:, c] = ndimage.gaussian_filter1d(padded, sig, mode="nearest")[pad_n: pad_n + m_samp]
    smooth_disp = float(np.max(np.linalg.norm(sm - pts_u, axis=1)))
    sm[0] = s_lps
    sm[-1] = e_lps
    pad_r = np.pad(edt_u, pad_n, mode="reflect")
    rad_u = ndimage.gaussian_filter1d(pad_r, sig, mode="nearest")[pad_n: pad_n + m_samp]
    rad_raw = rad_u - 0.5 * sp_max
    floor = 0.5 * sp_min
    n_floor = int(np.sum(rad_raw < floor))
    rad_u = np.maximum(rad_raw, floor)

    # --- cận trên bán kính + sai lệch trục (căn cứ trong docstring) ---
    # Voxel tâm nằm NGOÀI ống thật cách trục thật ≥ r. Với điểm trục a và voxel v chứa a:
    # r ≤ |a−o*| ≤ EDT(v) + |a−v| ≤ max_{lân cận} EDT + nửa đường chéo voxel. Lấy cực đại EDT
    # trên cửa sổ 5³ quanh trục và cộng max(spacing) (≥ nửa đường chéo) cho dư.
    edt_loc = ndimage.maximum_filter(edt, size=5, mode="nearest")
    ijk_s = (inv @ np.c_[sm, np.ones(len(sm))].T)[:3].T
    vi_s = np.clip(np.rint(ijk_s[:, 0]).astype(int) - int(off[2]), 0, ni - 1)
    vj_s = np.clip(np.rint(ijk_s[:, 1]).astype(int) - int(off[1]), 0, nj - 1)
    vk_s = np.clip(np.rint(ijk_s[:, 2]).astype(int) - int(off[0]), 0, nk - 1)
    loc = edt_loc[vk_s, vj_s, vi_s]
    win = max(3, 2 * int(math.ceil(2.0 * sig)) + 1)
    loc = ndimage.maximum_filter1d(loc, size=win, mode="nearest")
    up_u = np.maximum(loc + sp_max, rad_u)
    # sai lệch trục: dịch do làm trơn + một voxel lượng tử hóa biên mask
    axis_err = smooth_disp + sp_max

    sarc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(sm, axis=0), axis=1))])
    total_sarc = float(sarc[-1])
    if not math.isfinite(total_sarc) or total_sarc <= _MIN_SEGMENT_MM:
        raise GeometryError("đường đi làm trơn suy biến")
    m_ctrl = max(2, int(round(total_sarc / cspace)) + 1)
    s_c = np.linspace(0.0, total_sarc, m_ctrl)
    n_initial_ctrl = int(s_c.size)

    def _interp_controls(s_knots: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        c_pts = np.column_stack([np.interp(s_knots, sarc, sm[:, c]) for c in range(3)])
        c_rad = np.interp(s_knots, sarc, rad_u)
        c_up = np.maximum(np.interp(s_knots, sarc, up_u), c_rad)
        c_up = np.maximum(c_up, np.maximum(np.r_[c_up[1:], c_up[-1]], np.r_[c_up[0], c_up[:-1]]))
        return c_pts, c_rad, c_up

    # Bước 1: Chèn điểm điều khiển thích nghi nếu spline lệch khỏi trục đã làm trơn (vd control_spacing lớn)
    dev_tol = max(0.5 * sp_max, 0.25 * float(np.min(rad_u)))
    min_ctrl_sep = max(2.0 * sp_min, 1e-3)
    max_ctrl_count = min(max(m_ctrl * 8, 256), 512)
    ctrl, rad_c, up_c = _interp_controls(s_c)
    for _ in range(12):
        trial = CanalPath(
            points=ctrl,
            radii_mm=rad_c,
            radii_upper_mm=up_c,
            axis_error_mm=axis_err,
            alpha=0.5,
            source="from_mask",
        )
        poly_t, _, _, _, _ = trial._bounded_polyline_with_segs(POLYLINE_TOL_MM, conservative=True)
        d_sm, _ = _point_to_segments_nearest(sm, poly_t[:-1], poly_t[1:])
        if float(np.max(d_sm)) <= dev_tol or int(s_c.size) >= max_ctrl_count:
            break
        to_add = []
        for idx_int in range(int(s_c.size) - 1):
            a_s = float(s_c[idx_int])
            b_s = float(s_c[idx_int + 1])
            if b_s - a_s < 2.0 * min_ctrl_sep:
                continue
            in_int = np.flatnonzero((sarc > a_s + 1e-9) & (sarc < b_s - 1e-9))
            if in_int.size == 0:
                continue
            d_sub = d_sm[in_int]
            worst_loc = int(np.argmax(d_sub))
            if float(d_sub[worst_loc]) <= dev_tol:
                continue
            s_cand = float(sarc[in_int[worst_loc]])
            s_cand = min(max(s_cand, a_s + min_ctrl_sep), b_s - min_ctrl_sep)
            p_cand = np.array([float(np.interp(s_cand, sarc, sm[:, c])) for c in range(3)])
            if (
                float(np.linalg.norm(p_cand - ctrl[idx_int])) > max(1e-3, 10.0 * _MIN_SEGMENT_MM)
                and float(np.linalg.norm(p_cand - ctrl[idx_int + 1])) > max(1e-3, 10.0 * _MIN_SEGMENT_MM)
            ):
                to_add.append(s_cand)
        if not to_add:
            break
        remaining = max_ctrl_count - int(s_c.size)
        if len(to_add) > remaining:
            to_add = to_add[:remaining]
        s_c = np.sort(np.concatenate([s_c, np.asarray(to_add, dtype=np.float64)]))
        ctrl, rad_c, up_c = _interp_controls(s_c)

    # Bước 2: Chứng nhận phủ kín 100% thành phần nguồn trên spline cuối cùng
    # Gán từng tâm voxel thuộc thành phần nguồn về đoạn polyline gần nhất và nâng cận trên
    # hai đầu đoạn điều khiển tương ứng sao cho hợp các capsule phủ trọn ô voxel vật lý
    # (kể cả nửa đường chéo voxel và sai số dây cung bound cho mọi polyline_tol_mm > 0).
    base_path = CanalPath(
        points=ctrl,
        radii_mm=rad_c,
        radii_upper_mm=up_c,
        axis_error_mm=axis_err,
        alpha=0.5,
        source="from_mask",
    )
    poly_b, _, bound_b, _, poly_ctrl_seg = base_path._bounded_polyline_with_segs(
        POLYLINE_TOL_MM, conservative=True
    )
    d_vox, q_vox = _point_to_segments_nearest(comp_lps, poly_b[:-1], poly_b[1:])
    req_vox = d_vox + half_diag + bound_b + 1e-9
    c_seg = poly_ctrl_seg[q_vox]
    req_seg = np.zeros(int(ctrl.shape[0]) - 1, dtype=np.float64)
    np.maximum.at(req_seg, c_seg, req_vox)
    needed_up = np.maximum(req_seg - axis_err, 0.0)
    up_c = up_c.copy()
    up_c[:-1] = np.maximum(up_c[:-1], needed_up)
    up_c[1:] = np.maximum(up_c[1:], needed_up)
    up_c = np.maximum(up_c, rad_c)

    # Bước 3: Kiểm chứng độc lập phủ kín sau khi khớp (fail closed nếu còn bất kỳ voxel nào sót)
    final_path = CanalPath(
        points=ctrl,
        radii_mm=rad_c,
        radii_upper_mm=up_c,
        axis_error_mm=axis_err,
        alpha=0.5,
        source="from_mask",
        provenance={
            "method": "min_cost_path_edt_dijkstra_26",
            "center_bias": bias,
            "smooth_sigma_mm": sigma,
            "control_spacing_mm": cspace,
            "mask_voxels_in_graph": n,
            "source_component_voxels": int(comp_lps.shape[0]),
            "adaptive_controls_added": int(s_c.size) - n_initial_ctrl,
            "voxel_half_diagonal_mm": half_diag,
            "radius_floor_applied_samples": n_floor,
            "confirmed": False,
            "radius_upper_rule": "max(EDT 5^3 + max(spacing), certified_source_component_coverage)",
            "axis_error_mm": axis_err,
            "radius_estimate_note": "radii_mm thấp hơn thật tới ~1 voxel; dùng conservative_radii_mm",
            "mask_coverage_certified": True,
            "missed_source_voxels": 0,
            "max_voxel_coverage_residual_mm": 0.0,
        },
    )
    v_poly, v_piece_r, v_bound, _ = final_path.bounded_polyline(POLYLINE_TOL_MM, conservative=True)
    v_dist, v_q = _point_to_segments_nearest(comp_lps, v_poly[:-1], v_poly[1:])
    cell_residuals = (v_dist + half_diag) - (v_piece_r[v_q] + v_bound)
    center_residuals = v_dist - (v_piece_r[v_q] + v_bound)
    n_missed_cells = int(np.count_nonzero(cell_residuals > 1e-9))
    n_missed_centers = int(np.count_nonzero(center_residuals > 1e-9))
    max_cell_res = float(np.max(cell_residuals))
    max_center_res = float(np.max(center_residuals))
    if (
        not math.isfinite(max_cell_res)
        or not math.isfinite(max_center_res)
        or n_missed_cells > 0
        or n_missed_centers > 0
    ):
        raise GeometryError(
            f"centerline_from_mask: không chứng nhận được phủ kín nguồn "
            f"(sót {n_missed_cells} ô voxel / {n_missed_centers} tâm voxel)"
        )
    final_path.provenance["max_voxel_coverage_residual_mm"] = max_cell_res
    final_path.provenance["max_center_coverage_residual_mm"] = max_center_res
    return final_path


# ---------------------------------------------------------------------------
# Mental-foramen anterior-loop safety zone QC (V2-94)
# ---------------------------------------------------------------------------

_ANTERIOR_LOOP_ALLOWED_ENDS = frozenset({"start", "end"})
_ANTERIOR_LOOP_ALLOWED_STATUSES = frozenset({"PASS", "BELOW_MARGIN", "COLLISION"})
_ANTERIOR_LOOP_VEC_TOL = 1e-6
_ANTERIOR_LOOP_MAX_COORD_ABS = _MAX_COORD_ABS_MM
_CANAL_ALLOWED_SCALAR_TYPES = frozenset(
    {
        int,
        float,
        np.int8,
        np.int16,
        np.int32,
        np.int64,
        np.intc,
        np.intp,
        np.uint8,
        np.uint16,
        np.uint32,
        np.uint64,
        np.uintc,
        np.uintp,
        np.float16,
        np.float32,
        np.float64,
        np.longdouble,
    }
)


def _strict_canal_float(value: object, name: str) -> float:
    """Validate a finite non-boolean plain real scalar (rejecting numeric subclasses)."""
    if isinstance(value, (bool, np.bool_)):
        raise CanalError(f"{name}: boolean value is not allowed")
    if type(value) not in _CANAL_ALLOWED_SCALAR_TYPES:
        raise CanalError(f"{name}: expected plain finite real number, got {type(value).__name__}")
    try:
        out = float(value)
    except (OverflowError, ValueError, TypeError) as exc:
        raise CanalError(f"{name}: numeric value cannot be converted to finite float") from exc
    if type(out) is not float or not math.isfinite(out):
        raise CanalError(f"{name}: value must be finite")
    return out


def _strict_canal_positive_float(value: object, name: str) -> float:
    out = _strict_canal_float(value, name)
    if out <= 0.0:
        raise CanalError(f"{name}: expected strictly > 0, got {out}")
    return out


def _strict_canal_non_negative_float(value: object, name: str) -> float:
    out = _strict_canal_float(value, name)
    if out < 0.0:
        raise CanalError(f"{name}: expected >= 0, got {out}")
    return out


def _strict_canal_vec3(value: object, name: str) -> np.ndarray:
    """Recursively validate a finite non-boolean 3-vector BEFORE ``np.asarray``."""
    if value is None or isinstance(value, (str, bytes, bytearray, Mapping)):
        raise CanalError(f"{name}: expected 3-element numeric vector, got {type(value).__name__}")
    if isinstance(value, np.ndarray):
        if value.ndim != 1 or value.shape != (3,):
            raise CanalError(f"{name}: expected shape (3,), got {value.shape}")
        if value.dtype == np.dtype(bool) or np.iscomplexobj(value):
            raise CanalError(f"{name}: boolean or complex array is not allowed")
        items = [value[0], value[1], value[2]]
    elif isinstance(value, Iterable):
        items = []
        for elem in value:
            if len(items) >= 3:
                raise CanalError(f"{name}: expected exactly 3 elements")
            items.append(elem)
        if len(items) != 3:
            raise CanalError(f"{name}: expected 3 elements, got {len(items)}")
    else:
        raise CanalError(f"{name}: expected 3-element numeric vector, got {type(value).__name__}")

    return np.array(
        [
            _strict_canal_float(items[0], f"{name}[0]"),
            _strict_canal_float(items[1], f"{name}[1]"),
            _strict_canal_float(items[2], f"{name}[2]"),
        ],
        dtype=np.float64,
    )


def _strict_canal_tuple3(value: object, name: str) -> Tuple[float, float, float]:
    if type(value) is not tuple or len(value) != 3:
        raise CanalError(f"{name}: expected 3-tuple of finite floats")
    return (
        _strict_canal_float(value[0], f"{name}[0]"),
        _strict_canal_float(value[1], f"{name}[1]"),
        _strict_canal_float(value[2], f"{name}[2]"),
    )


def _validate_exact_canal_path(canal_path: object) -> CanalPath:
    """Verify exact runtime ``CanalPath`` type, attributes, and internal array integrity."""
    if type(canal_path) is not CanalPath:
        raise CanalError(f"canal_path: expected exact CanalPath, got {type(canal_path).__name__}")
    expected_keys = {f.name for f in dc_fields(CanalPath)}
    if set(object.__getattribute__(canal_path, "__dict__").keys()) != expected_keys:
        raise CanalError("canal_path: unexpected or shadowed attributes on CanalPath")
    pts = canal_path.points
    rad = canal_path.radii_mm
    if (
        not isinstance(pts, np.ndarray)
        or pts.ndim != 2
        or pts.shape[1] != 3
        or pts.shape[0] < 2
        or pts.dtype == np.dtype(bool)
        or np.iscomplexobj(pts)
        or not (np.issubdtype(pts.dtype, np.floating) or np.issubdtype(pts.dtype, np.integer))
        or not np.all(np.isfinite(pts))
    ):
        raise CanalError("canal_path.points: invalid or non-finite control points")
    with np.errstate(over="ignore", invalid="ignore"):
        seg = np.linalg.norm(np.diff(pts.astype(np.float64, copy=False), axis=0), axis=1)
    if not np.all(np.isfinite(seg)) or np.any(seg <= _MIN_SEGMENT_MM):
        raise CanalError("canal_path.points: degenerate or overflow segment")
    if float(np.max(np.abs(pts))) > _ANTERIOR_LOOP_MAX_COORD_ABS:
        raise CanalError("canal_path.points: coordinate magnitude exceeds safe bound")
    if (
        not isinstance(rad, np.ndarray)
        or rad.shape != (pts.shape[0],)
        or rad.dtype == np.dtype(bool)
        or np.iscomplexobj(rad)
        or not (np.issubdtype(rad.dtype, np.floating) or np.issubdtype(rad.dtype, np.integer))
        or not np.all(np.isfinite(rad))
        or np.any(rad <= 0.0)
    ):
        raise CanalError("canal_path.radii_mm: invalid or non-positive radii")
    if canal_path.radii_upper_mm is not None:
        up = canal_path.radii_upper_mm
        if (
            not isinstance(up, np.ndarray)
            or up.shape != rad.shape
            or up.dtype == np.dtype(bool)
            or np.iscomplexobj(up)
            or not (np.issubdtype(up.dtype, np.floating) or np.issubdtype(up.dtype, np.integer))
            or not np.all(np.isfinite(up))
            or np.any(up < rad - 1e-12)
        ):
            raise CanalError("canal_path.radii_upper_mm: invalid upper radius bound")
    _strict_canal_non_negative_float(canal_path.axis_error_mm, "canal_path.axis_error_mm")
    alpha = _strict_canal_float(canal_path.alpha, "canal_path.alpha")
    if not (0.0 <= alpha <= 1.0):
        raise CanalError("canal_path.alpha must lie in [0, 1]")
    if type(canal_path.source) is not str or canal_path.source not in VALID_SOURCES:
        raise CanalError("canal_path.source: invalid source")
    if type(canal_path.end_ghost) is not str or canal_path.end_ghost not in VALID_END_GHOSTS:
        raise CanalError("canal_path.end_ghost: invalid end_ghost")
    return canal_path


def _segment_to_segments_distance_mm(
    p0: np.ndarray,
    p1: np.ndarray,
    qa: np.ndarray,
    qb: np.ndarray,
) -> np.ndarray:
    """Exact closed-form 3D distance from segment ``[p0, p1]`` to each ``[qa[j], qb[j]]``.

    Uses translation-canceling relative vectors ``r = p0 - qa``, ``d1 = p1 - p0``,
    ``d2 = qb - qa`` for ``SE(3)``-1000mm invariance and fails closed on overflow.
    """
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        d1 = p1 - p0
        d2 = qb - qa
        r = p0[None, :] - qa
        if not (np.all(np.isfinite(d1)) and np.all(np.isfinite(d2)) and np.all(np.isfinite(r))):
            raise CanalError("segment vectors contain non-finite values")
        a = float(np.dot(d1, d1))
        e = np.sum(d2 * d2, axis=1)
        b = d2 @ d1
        c = r @ d1
        f = np.sum(d2 * r, axis=1)
        if not (
            math.isfinite(a)
            and a > 0.0
            and np.all(np.isfinite(e))
            and np.all(np.isfinite(b))
            and np.all(np.isfinite(c))
            and np.all(np.isfinite(f))
        ):
            raise CanalError("segment-to-segment distance computation overflowed or is non-finite")

        eps = 1e-18
        cross = np.cross(d1[None, :], d2)
        denom = np.sum(cross * cross, axis=1)
        s_num = np.sum(np.cross(cross, d2) * r, axis=1)
        if not (np.all(np.isfinite(denom)) and np.all(np.isfinite(s_num))):
            raise CanalError("segment-to-segment discriminant overflowed")

        non_deg = e > eps
        non_par = non_deg & (denom > 1e-24 * a * np.maximum(e, 1.0))

        s = np.zeros_like(e)
        t = np.zeros_like(e)

        s_deg = np.clip(-c / a, 0.0, 1.0)
        safe_denom = np.where(non_par, denom, 1.0)
        s_init = np.where(non_par, np.clip(s_num / safe_denom, 0.0, 1.0), 0.0)
        t_nom = b * s_init + f

        t_lt_0 = non_deg & (t_nom < 0.0)
        t_gt_e = non_deg & (t_nom > e)
        t_in = non_deg & (~t_lt_0) & (~t_gt_e)

        safe_e = np.where(non_deg, e, 1.0)
        s = np.where(~non_deg, s_deg, s_init)
        s = np.where(t_lt_0, np.clip(-c / a, 0.0, 1.0), s)
        s = np.where(t_gt_e, np.clip((b - c) / a, 0.0, 1.0), s)

        t = np.where(t_gt_e, 1.0, t)
        t = np.where(t_in, t_nom / safe_e, t)

        diff = r + s[:, None] * d1[None, :] - t[:, None] * d2
        dist2 = np.sum(diff * diff, axis=1)
        if not np.all(np.isfinite(dist2)):
            raise CanalError("segment-to-segment squared distance overflowed")
        dists = np.sqrt(np.maximum(dist2, 0.0))
        if not np.all(np.isfinite(dists)):
            raise CanalError("segment-to-segment distance is non-finite")
        return dists


def _canal_outward_exit_tangent(
    canal_path: CanalPath,
    foramen_end: str,
    poly: np.ndarray,
) -> np.ndarray:
    """Compute ``SE(3)``-equivariant unit outward exit tangent past ``foramen_end``."""
    pts = np.asarray(canal_path.points, dtype=np.float64)
    # Subtract anchor control point before spline evaluation to eliminate 1000mm shift loss:
    pts_rel = pts - pts[0][None, :]
    padded_rel = _padded_control_points(pts_rel, canal_path.end_ghost)
    seg_idx = 0 if foramen_end == "start" else (canal_path.n_points - 2)
    h = 1.0 / 3.0
    seg_arr = np.array([seg_idx], dtype=np.int64)
    f0 = _catmull_rom_segments(padded_rel, canal_path.alpha, seg_arr, np.array([0.0]))[0]
    f1 = _catmull_rom_segments(padded_rel, canal_path.alpha, seg_arr, np.array([h]))[0]
    f2 = _catmull_rom_segments(padded_rel, canal_path.alpha, seg_arr, np.array([2.0 * h]))[0]
    f3 = _catmull_rom_segments(padded_rel, canal_path.alpha, seg_arr, np.array([1.0]))[0]

    if foramen_end == "start":
        d_inward = 0.5 * (18.0 * (f1 - f0) - 9.0 * (f2 - f0) + 2.0 * (f3 - f0))
        d_out = -d_inward
    else:
        d_out = 0.5 * (-2.0 * (f0 - f3) + 9.0 * (f1 - f3) - 18.0 * (f2 - f3))

    with np.errstate(over="ignore", invalid="ignore"):
        dn = float(math.hypot(float(d_out[0]), float(d_out[1]), float(d_out[2])))
    if not math.isfinite(dn) or dn <= 1e-9:
        chord = (poly[0] - poly[1]) if foramen_end == "start" else (poly[-1] - poly[-2])
        with np.errstate(over="ignore", invalid="ignore"):
            cn = float(math.hypot(float(chord[0]), float(chord[1]), float(chord[2])))
        if not math.isfinite(cn) or cn <= 1e-12:
            raise CanalError("canal_path: degenerate exit tangent at foramen_end")
        return chord / cn
    return d_out / dn


@dataclass(frozen=True)
class AnteriorLoopSafetyQC:
    """Conservative 3D IAN canal + mental-foramen anterior-loop safety clearance QC in ``CBCT_LPS``."""

    foramen_end: str
    foramen_point_lps: Tuple[float, float, float]
    exit_tangent_lps: Tuple[float, float, float]
    anterior_loop_end_lps: Tuple[float, float, float]
    anterior_loop_extension_mm: float
    end_conservative_radius_mm: float
    foramen_radius_mm: float
    loop_capsule_radius_mm: float
    implant_radius_mm: float
    min_safety_margin_mm: float
    canal_clearance_mm: float
    anterior_loop_clearance_mm: float
    min_combined_clearance_mm: float
    polyline_error_bound_mm: float
    collides: bool
    status: str
    frame: str = "CBCT_LPS"
    measurement_grade: str = "ESTIMATED"
    review_status: str = "draft_ai"
    requires_doctor_confirmation: bool = True

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Strictly verify runtime types, geometry consistency, clearances, and status."""
        if type(self) is not AnteriorLoopSafetyQC:
            raise CanalError("AnteriorLoopSafetyQC subclass is not allowed")
        expected_keys = {f.name for f in dc_fields(AnteriorLoopSafetyQC)}
        if set(object.__getattribute__(self, "__dict__").keys()) != expected_keys:
            raise CanalError("AnteriorLoopSafetyQC contains unexpected or shadowed attributes")

        if type(self.foramen_end) is not str or self.foramen_end not in _ANTERIOR_LOOP_ALLOWED_ENDS:
            raise CanalError("foramen_end must be plain str 'start' or 'end'")
        if type(self.status) is not str or self.status not in _ANTERIOR_LOOP_ALLOWED_STATUSES:
            raise CanalError("status must be one of 'PASS', 'BELOW_MARGIN', 'COLLISION'")
        if type(self.collides) is not bool:
            raise CanalError("collides must be bool")
        if type(self.frame) is not str or self.frame != "CBCT_LPS":
            raise CanalError("frame must be 'CBCT_LPS'")
        if type(self.measurement_grade) is not str or self.measurement_grade != "ESTIMATED":
            raise CanalError("measurement_grade must be 'ESTIMATED'")
        if type(self.review_status) is not str or self.review_status != "draft_ai":
            raise CanalError("review_status must be 'draft_ai'")
        if self.requires_doctor_confirmation is not True:
            raise CanalError("requires_doctor_confirmation must be True")

        f_pt = np.array(_strict_canal_tuple3(self.foramen_point_lps, "foramen_point_lps"), dtype=np.float64)
        e_tan = np.array(_strict_canal_tuple3(self.exit_tangent_lps, "exit_tangent_lps"), dtype=np.float64)
        l_end = np.array(_strict_canal_tuple3(self.anterior_loop_end_lps, "anterior_loop_end_lps"), dtype=np.float64)

        ext = _strict_canal_non_negative_float(self.anterior_loop_extension_mm, "anterior_loop_extension_mm")
        end_r = _strict_canal_positive_float(self.end_conservative_radius_mm, "end_conservative_radius_mm")
        for_r = _strict_canal_non_negative_float(self.foramen_radius_mm, "foramen_radius_mm")
        cap_r = _strict_canal_positive_float(self.loop_capsule_radius_mm, "loop_capsule_radius_mm")
        _strict_canal_positive_float(self.implant_radius_mm, "implant_radius_mm")
        margin = _strict_canal_non_negative_float(self.min_safety_margin_mm, "min_safety_margin_mm")
        canal_c = _strict_canal_float(self.canal_clearance_mm, "canal_clearance_mm")
        loop_c = _strict_canal_float(self.anterior_loop_clearance_mm, "anterior_loop_clearance_mm")
        comb_c = _strict_canal_float(self.min_combined_clearance_mm, "min_combined_clearance_mm")
        _strict_canal_non_negative_float(self.polyline_error_bound_mm, "polyline_error_bound_mm")

        with np.errstate(over="ignore", invalid="ignore"):
            tan_norm = float(np.linalg.norm(e_tan))
            expected_end = f_pt + ext * e_tan
            end_err = float(np.linalg.norm(l_end - expected_end)) if np.all(np.isfinite(expected_end)) else float("inf")
        if not math.isfinite(tan_norm) or abs(tan_norm - 1.0) > _ANTERIOR_LOOP_VEC_TOL:
            raise CanalError("exit_tangent_lps must be a unit vector")
        if not math.isfinite(end_err) or end_err > _ANTERIOR_LOOP_VEC_TOL * max(1.0, ext):
            raise CanalError("anterior_loop_end_lps inconsistent with foramen_point_lps + extension * exit_tangent_lps")

        expected_cap_r = max(end_r, for_r)
        if cap_r != expected_cap_r:
            raise CanalError("loop_capsule_radius_mm must equal max(end_conservative_radius_mm, foramen_radius_mm)")

        expected_comb = min(canal_c, loop_c)
        if comb_c != expected_comb:
            raise CanalError("min_combined_clearance_mm must equal min(canal_clearance_mm, anterior_loop_clearance_mm)")

        expected_collides = bool(expected_comb < 0.0)
        if self.collides is not expected_collides:
            raise CanalError("collides flag disagrees with min_combined_clearance_mm")

        if expected_comb < 0.0:
            expected_status = "COLLISION"
        elif expected_comb < margin:
            expected_status = "BELOW_MARGIN"
        else:
            expected_status = "PASS"
        if self.status != expected_status:
            raise CanalError(f"status {self.status!r} disagrees with expected {expected_status!r}")


def evaluate_anterior_loop_safety_zone(
    implant_platform_lps: Sequence[float] | np.ndarray,
    implant_apex_lps: Sequence[float] | np.ndarray,
    implant_radius_mm: float,
    canal_path: CanalPath,
    *,
    foramen_end: str,
    anterior_loop_extension_mm: float,
    foramen_radius_mm: float,
    min_safety_margin_mm: float,
) -> AnteriorLoopSafetyQC:
    """Evaluate conservative 3D clearance to both curved IAN canal and mesial anterior-loop zone.

    Measures exact 3D surface clearance from the implant swept-sphere cylinder
    ``[implant_platform_lps, implant_apex_lps]`` (radius ``implant_radius_mm``) to BOTH:
    1. ``canal_path.bounded_polyline(conservative=True)`` (full curved Catmull-Rom spline with
       provable polyline error bound ``bound`` + ``conservative_radii_mm``), and
    2. The conservative mesial anterior-loop safety capsule extending
       ``anterior_loop_extension_mm`` past the mental-foramen endpoint (``"start"`` or ``"end"``)
       along the canal's outward exit tangent with radius
       ``max(end_conservative_radius, foramen_radius_mm)``.

    All clinical parameters are mandatory (zero hardcoded clinical defaults). Fails closed with
    :class:`CanalError` on invalid types, booleans, ``NaN``/``Inf``, numeric overflow, or
    degenerate geometry.
    """
    p0 = _strict_canal_vec3(implant_platform_lps, "implant_platform_lps")
    p1 = _strict_canal_vec3(implant_apex_lps, "implant_apex_lps")
    with np.errstate(over="ignore", invalid="ignore"):
        delta_imp = p1 - p0
        if not np.all(np.isfinite(delta_imp)):
            raise CanalError("implant axis vector overflowed / non-finite")
        imp_len = float(
            math.hypot(float(delta_imp[0]), float(delta_imp[1]), float(delta_imp[2]))
        )
    if not math.isfinite(imp_len) or imp_len <= _MIN_SEGMENT_MM:
        raise CanalError("implant_platform_lps and implant_apex_lps must define length > 1e-6 mm")

    r_imp = _strict_canal_positive_float(implant_radius_mm, "implant_radius_mm")
    valid_path = _validate_exact_canal_path(canal_path)
    _require_certified_mask_coverage(valid_path, error_cls=CanalError)

    if type(foramen_end) is not str or foramen_end not in _ANTERIOR_LOOP_ALLOWED_ENDS:
        raise CanalError("foramen_end: must be plain str 'start' or 'end'")
    ext_mm = _strict_canal_non_negative_float(
        anterior_loop_extension_mm, "anterior_loop_extension_mm"
    )
    for_r = _strict_canal_non_negative_float(foramen_radius_mm, "foramen_radius_mm")
    margin_mm = _strict_canal_non_negative_float(min_safety_margin_mm, "min_safety_margin_mm")
    if (
        float(np.max(np.abs(p0))) > _ANTERIOR_LOOP_MAX_COORD_ABS
        or float(np.max(np.abs(p1))) > _ANTERIOR_LOOP_MAX_COORD_ABS
        or max(r_imp, ext_mm, for_r, margin_mm) > _ANTERIOR_LOOP_MAX_COORD_ABS
    ):
        raise CanalError("anterior-loop safety zone coordinates/dimensions exceed safe bound")

    try:
        poly, piece_r, bound, _ = valid_path.bounded_polyline(POLYLINE_TOL_MM, conservative=True)
    except (GeometryError, OverflowError, ValueError) as exc:
        raise CanalError(str(exc)) from exc

    if not (np.all(np.isfinite(poly)) and np.all(np.isfinite(piece_r)) and math.isfinite(bound)):
        raise CanalError("canal_path.bounded_polyline returned non-finite values")

    qa = poly[:-1]
    qb = poly[1:]
    canal_dists = _segment_to_segments_distance_mm(p0, p1, qa, qb)
    with np.errstate(over="ignore", invalid="ignore"):
        canal_gaps = canal_dists - r_imp - (piece_r + bound)
    if not np.all(np.isfinite(canal_gaps)):
        raise CanalError("canal clearance computation produced non-finite values")
    canal_clearance_mm = float(np.min(canal_gaps))

    cons_radii = np.asarray(valid_path.conservative_radii_mm, dtype=np.float64)
    end_idx = 0 if foramen_end == "start" else -1
    end_cons_r = _strict_canal_positive_float(float(cons_radii[end_idx]), "end_conservative_radius_mm")
    loop_cap_r = max(end_cons_r, for_r)

    foramen_pt = np.asarray(poly[end_idx], dtype=np.float64)
    exit_tan = _canal_outward_exit_tangent(valid_path, foramen_end, poly)
    with np.errstate(over="ignore", invalid="ignore"):
        loop_end_pt = foramen_pt + ext_mm * exit_tan
    if not np.all(np.isfinite(loop_end_pt)):
        raise CanalError("anterior-loop endpoint overflowed / non-finite")

    loop_dist = float(
        _segment_to_segments_distance_mm(
            p0,
            p1,
            foramen_pt[None, :],
            loop_end_pt[None, :],
        )[0]
    )
    with np.errstate(over="ignore", invalid="ignore"):
        anterior_loop_clearance_mm = float(loop_dist - r_imp - loop_cap_r)

    if not (math.isfinite(canal_clearance_mm) and math.isfinite(anterior_loop_clearance_mm)):
        raise CanalError("computed canal or anterior-loop clearance is non-finite")

    min_combined = min(canal_clearance_mm, anterior_loop_clearance_mm)
    if not math.isfinite(min_combined):
        raise CanalError("min_combined_clearance_mm is non-finite")

    collides = bool(min_combined < 0.0)
    if min_combined < 0.0:
        status = "COLLISION"
    elif min_combined < margin_mm:
        status = "BELOW_MARGIN"
    else:
        status = "PASS"

    return AnteriorLoopSafetyQC(
        foramen_end=foramen_end,
        foramen_point_lps=(float(foramen_pt[0]), float(foramen_pt[1]), float(foramen_pt[2])),
        exit_tangent_lps=(float(exit_tan[0]), float(exit_tan[1]), float(exit_tan[2])),
        anterior_loop_end_lps=(float(loop_end_pt[0]), float(loop_end_pt[1]), float(loop_end_pt[2])),
        anterior_loop_extension_mm=ext_mm,
        end_conservative_radius_mm=end_cons_r,
        foramen_radius_mm=for_r,
        loop_capsule_radius_mm=loop_cap_r,
        implant_radius_mm=r_imp,
        min_safety_margin_mm=margin_mm,
        canal_clearance_mm=canal_clearance_mm,
        anterior_loop_clearance_mm=anterior_loop_clearance_mm,
        min_combined_clearance_mm=min_combined,
        polyline_error_bound_mm=float(bound),
        collides=collides,
        status=status,
    )
