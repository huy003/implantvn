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

import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, fields as dc_fields
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage
from scipy.interpolate import CubicSpline
from scipy.signal import savgol_filter
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from .geom.geometry import CanalContinuity, Implant, _validate_non_negative_float
from .frames import FrameError, assert_rigid
from .geom.grid import GeometryError, LabelMap, assert_affine_matches, validate_voxel_affine
from .phi_f06_guard import PhiF06GuardError, validate_clean_identifier, validate_clean_nested_payload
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


def simplify_control_points_bsr(
    points_lps, *, max_chord_mm=10.0, max_dev_mm=1.0, preserve_indices=(),
) -> np.ndarray:
    """BP!140dcceb0 / 140dcd930, ordered float64 control points in LPS mm.

    Keep the first strict distance crossing, otherwise the first maximal
    cross-product deviation above tolerance. Partition at protected loop
    landmarks. The BSR crossing can exceed the chord limit by one sample.
    Split that chord again at the preceding sample to bound the UI draft.
    Reject undersampled input rather than inventing new mask observations.
    Unlike BP!140dcceb0, reject closed IAN paths: the editor requires distinct
    controls and the two foramina must remain distinguishable.
    """
    pts = _num_array(points_lps, "points_lps")
    if (pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 3
            or not np.all(np.isfinite(pts)) or np.any(np.abs(pts) > _MAX_COORD_ABS_MM)):
        raise CanalError("RDP cần ít nhất 3 điểm LPS hữu hạn.")
    if np.linalg.norm(pts[-1] - pts[0]) <= _MIN_SEGMENT_MM:
        raise CanalError("Đường tâm ống thần kinh không được khép kín.")
    chord = _positive(max_chord_mm, "max_chord_mm")
    dev = _positive(max_dev_mm, "max_dev_mm")
    keep = {0, len(pts) - 1}
    for index in preserve_indices:
        if (isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer))
                or not 0 <= index < len(pts)):
            raise CanalError("Chỉ số điểm cần giữ không hợp lệ.")
        keep.add(int(index))
    anchors = sorted(keep)
    stack = list(zip(anchors, anchors[1:]))
    while stack:
        lo, hi = stack.pop()
        delta = pts[hi] - pts[lo]
        length = np.linalg.norm(delta)
        if hi == lo + 1:
            if length > chord or length <= _MIN_SEGMENT_MM:
                raise CanalError("Dây cung không thể rút gọn từ các điểm đã cấp.")
            continue
        inner = pts[lo + 1:hi] - pts[lo]
        if length <= _MIN_SEGMENT_MM:
            # Back up the splitting endpoint for a closed loop.
            distinct = np.flatnonzero(np.linalg.norm(inner, axis=1) > _MIN_SEGMENT_MM)
            if not len(distinct):
                raise CanalError("Đoạn ống trùng toàn bộ điểm.")
            split = lo + 1 + int(distinct[-1])
        else:
            crossing = np.flatnonzero(np.linalg.norm(inner, axis=1) > chord)
            if len(crossing):
                split = lo + 1 + int(crossing[0])
            else:
                distances = np.linalg.norm(np.cross(delta, inner), axis=1) / length
                farthest = int(np.argmax(distances))
                if distances[farthest] > dev:
                    split = lo + 1 + farthest
                elif length > chord:
                    split = hi - 1
                else:
                    continue
        keep.add(split)
        stack.extend(((split, hi), (lo, split)))
    return pts[sorted(keep)]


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

        BP!140a97ae0, 140730e80, 1401f57a0. Với 2–3 điểm, bsr_sample và
        bsr_derivative dùng bộ đệm ngắn trước bước phản xạ. Các hàm hình học
        chung giữ K17 để không thay đổi cận khoảng cách. Đường chính vẫn là
        centripetal + ghost tuyến tính nhằm hạn chế overshoot.
        """
        for k in ("alpha", "end_ghost"):
            if k in kwargs:
                raise GeometryError(f"bsr_reproduction: không nhận tham số {k!r}")
        return cls(points=points, radii_mm=radii_mm, alpha=0.0, end_ghost="reflect_index", **kwargs)

    def _bsr_controls(self) -> np.ndarray:
        """BP!140a97ae0 (+0x60), temporary four-control buffer before reflection.

        Only bsr_* probes use the short branch. Generic evaluate/dense/bounded
        retain the K17 endpoint convention for existing clearance callers.
        """
        if self.alpha != 0.0 or self.end_ghost != "reflect_index":
            raise GeometryError("Cần CanalPath.bsr_reproduction.")
        pts = self.points
        if len(pts) < 4:
            pts = np.vstack((pts, np.repeat(pts[-1:], 4 - len(pts), axis=0)))
        return _padded_control_points(pts, self.end_ghost)

    def bsr_derivative(self, seg: int, u: float) -> np.ndarray:
        """BP!140aa4300, local dP/du before slot 13 normalization."""
        if (isinstance(seg, (bool, np.bool_)) or not isinstance(seg, (int, np.integer))
                or not 0 <= seg < self.n_points - 1):
            raise GeometryError("Chỉ số đoạn không hợp lệ.")
        x = _num_array(u, "u")
        if x.ndim or not 0 <= float(x) <= 1:
            raise GeometryError("u phải thuộc [0, 1].")
        a, b, c, d = self._bsr_controls()[int(seg):int(seg) + 4]
        return ((c - a) + 2*x*(2*a - 5*b + 4*c - d) + 3*x*x*(-a + 3*b - 3*c + d)) / 2

    @staticmethod
    def bsr_tube_resolution(q: int = 1) -> Tuple[int, int]:
        """BP!140a913b0 / 140a93020 / 140a951b0, intervals and vertices per ring."""
        if isinstance(q, (bool, np.bool_)) or not isinstance(q, (int, np.integer)) or not 0 <= q <= 3:
            raise GeometryError("Mức chất lượng ống phải thuộc 0..3.")
        return (64, 128, 256, 512)[q], (12, 16, 64, 360)[q]

    def bsr_sample(self, mode: str = "cache", *, n: int = 64, q: int = 1, t=None) -> np.ndarray:
        """Return LPS centers. Optional t supplies explicit global probe parameters.

        BP!140aa2fc0 cache accumulates n points. BP!14071c5c0 length uses
        64 chords/segment. BP!140b2eb30 validator and BP!140a913b0 tube
        use n or N intervals with BP!140aa34c0 endpoint substitution.
        K2/K17 clearance still uses the bounded centripetal polyline. These
        samples lack its conservative error bound and are for parity only.
        """
        padded = self._bsr_controls()
        m = self.n_points - 1
        if mode == "tube":
            count = self.bsr_tube_resolution(q)[0] + 1
        elif mode == "length":
            count = 64 * m + 1
        elif mode in ("cache", "validator"):
            if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)):
                raise GeometryError("n phải là số nguyên.")
            count = int(n) + (mode == "validator")
        else:
            raise GeometryError("Chế độ lấy mẫu không hợp lệ.")
        if not 2 <= count <= _MAX_POLYLINE_POINTS:
            raise GeometryError("Số điểm lấy mẫu ngoài giới hạn.")
        if t is not None:
            params = _num_array(t, "t")
            if params.ndim != 1 or not 1 <= len(params) <= _MAX_POLYLINE_POINTS or not np.isfinite(params).all():
                raise GeometryError("Cần dãy tham số t hữu hạn.")
        elif mode == "cache":
            params = np.r_[0., np.cumsum(np.full(count - 1, 1. / (count - 1)))]
        else:
            params = np.arange(count, dtype=float) / (count - 1)
        if mode in ("validator", "tube"):
            params = np.where(params <= 0, 0.0001, np.where(params >= 1, 0.9999, params))
        else:
            params = np.clip(params, 0, 1)
        scaled = m * params
        k = np.minimum(scaled.astype(np.int64), m - 1)
        return _catmull_rom_segments(padded, 0., k, scaled - k)

    def bsr_sampled_points(self, steps_per_segment: int = 64) -> np.ndarray:
        """Legacy K17 comparison grid for reproducing the V2-11 clipping error.

        The R31-01 audit measures this historical baseline against BP!140aa34c0.
        Its clip changes interior parameters on long curves. Use
        ``bsr_sample("validator")`` for slot 12 and its endpoint-only substitution.
        """
        if (isinstance(steps_per_segment, (bool, np.bool_))
                or not isinstance(steps_per_segment, (int, np.integer))):
            raise GeometryError("steps_per_segment phải là số nguyên.")
        if self.alpha != 0.0 or self.end_ghost != "reflect_index":
            raise GeometryError("Cần CanalPath.bsr_reproduction.")
        m = self.n_points - 1
        count = m * int(steps_per_segment) + 1
        if not 2 <= count <= _MAX_POLYLINE_POINTS:
            raise GeometryError("Số điểm lấy mẫu ngoài giới hạn.")
        scaled = m * np.clip(np.linspace(0., 1., count), 1e-4, 0.9999)
        k = np.minimum(scaled.astype(np.int64), m - 1)
        return _catmull_rom_segments(_padded_control_points(self.points, self.end_ghost), 0., k, scaled - k)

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


# Bilateral IAN draft extraction and shared mask validation.
# Legacy export only. Detection defaults to the largest voxel spacing, never a clinical cutoff.
IAN_STEP_MM = 1.0
ANTERIOR_LOOP_THRESHOLD_MM = IAN_STEP_MM
BSR_OBSERVED_CANAL_RADIUS_MM: float = 1.25  # config/presets/canal_bsr_observed.json
BSR_SAFETY_MARGIN_MM: float = 2.0  # BSR CImplantValidator (!0x140b2ade0) & plan_safety.py
OSS_IAN_INWARD_P95_MM: float = 0.46  # dentistry-implant-planner (MIT) 20-case IAC p95
OSS_CANAL_GAP_DISQUALIFIES_MM: float = 3.0  # dentistry-implant-planner (MIT) interior gap
_BOUNDARY_EPS_MM: float = 1e-9
_AXIS_SNAP_EPS: float = 1e-12
_METRIC_QUANT_DECIMALS: int = 10
_MASK_MAX_COORD_ABS_MM: float = 1e9
_MAX_MULTI_LABELS: int = 64
_ALLOWED_SIDES: FrozenSet[str] = frozenset({"left", "right", "midline"})
_NO_SOURCE: object = object()

_HALF_NEIGHBORS_26: Tuple[Tuple[int, int, int], ...] = tuple(
    (dk, dj, di)
    for dk in (-1, 0, 1)
    for dj in (-1, 0, 1)
    for di in (-1, 0, 1)
    if (dk, dj, di) > (0, 0, 0)
)


class AnatomyExtractionError(ValueError):
    """Fail-closed error raised by IAN canal or maxillary sinus floor extractors."""


# ---------------------------------------------------------------------------
# Validation helpers (fail closed)
# ---------------------------------------------------------------------------


def _mask_contains_bool(value: object, *, _depth: int = 0) -> bool:
    if _depth > 12:
        raise AnatomyExtractionError("cấu trúc đầu vào lồng quá sâu")
    if isinstance(value, (bool, np.bool_)):
        return True
    if isinstance(value, np.ndarray):
        if value.dtype == np.dtype(bool) or value.dtype.kind == "b":
            return True
        if value.dtype == np.dtype(object):
            return any(_mask_contains_bool(item, _depth=_depth + 1) for item in value.flat)
        return False
    if isinstance(value, (str, bytes, bytearray, Mapping)):
        return False
    if isinstance(value, Iterable):
        return any(_mask_contains_bool(item, _depth=_depth + 1) for item in value)
    return False


def _validate_positive_float(value: object, name: str, *, allow_zero: bool = False) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise AnatomyExtractionError(f"{name}: phải là số thực hữu hạn")
    try:
        out = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise AnatomyExtractionError(f"{name}: không chuyển được sang float64") from exc
    if not math.isfinite(out) or out < 0.0 or (out == 0.0 and not allow_zero):
        op = ">= 0" if allow_zero else "> 0"
        raise AnatomyExtractionError(f"{name}: phải hữu hạn và {op}")
    return out


def _validate_positive_int(value: object, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise AnatomyExtractionError(f"{name}: phải là số nguyên >= 1")
    out = int(value)
    if out < 1:
        raise AnatomyExtractionError(f"{name}: phải >= 1")
    return out


def _validate_unit_vec3(value: object, name: str) -> np.ndarray:
    if value is None or isinstance(value, (str, bytes, bytearray, Mapping)):
        raise AnatomyExtractionError(f"{name}: cần vector 3 phần tử hữu hạn")
    if _mask_contains_bool(value):
        raise AnatomyExtractionError(f"{name}: không nhận giá trị bool")
    try:
        raw = np.asarray(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise AnatomyExtractionError(f"{name}: không chuyển được thành mảng số") from exc
    if raw.dtype.kind not in "iuf" or raw.shape != (3,):
        raise AnatomyExtractionError(f"{name}: cần mảng số thực shape (3,)")
    arr = np.array(raw, dtype=np.float64, copy=True)
    if not np.all(np.isfinite(arr)):
        raise AnatomyExtractionError(f"{name}: chứa giá trị NaN/Inf")
    scale = float(np.max(np.abs(arr)))
    if not math.isfinite(scale) or scale <= 1e-12:
        raise AnatomyExtractionError(f"{name}: vector không hợp lệ (chuẩn bằng 0)")
    scaled = arr / scale
    sn = float(math.hypot(float(scaled[0]), float(scaled[1]), float(scaled[2])))
    if not math.isfinite(sn) or sn <= 0.0:
        raise AnatomyExtractionError(f"{name}: không chuẩn hóa được vector")
    unit = scaled / sn
    if not np.all(np.isfinite(unit)):
        raise AnatomyExtractionError(f"{name}: vector đơn vị không hữu hạn")
    return unit


def _validate_affine_lps(affine_lps: object, name: str = "affine_lps") -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate right-handed orthogonal voxel-to-LPS 4x4 affine.

    Returns ``(affine_4x4, inv_affine_4x4, spacing_xyz_mm)``.
    """
    try:
        aff = validate_voxel_affine(affine_lps, name=name)
    except GeometryError:
        raise AnatomyExtractionError(f"{name}: ma trận affine 4x4 không hợp lệ") from None
    lin = aff[:3, :3]
    spacing = np.linalg.norm(lin, axis=0)
    if not np.all(np.isfinite(spacing)) or np.any(spacing <= 1e-6):
        raise AnatomyExtractionError(f"{name}: spacing voxel phải hữu hạn và > 1e-6 mm")
    if float(np.max(np.abs(aff[:3, 3]))) > _MASK_MAX_COORD_ABS_MM:
        raise AnatomyExtractionError(f"{name}: origin vượt giới hạn an toàn số học")
    rot4 = np.eye(4, dtype=np.float64)
    rot4[:3, :3] = lin / spacing[None, :]
    try:
        assert_rigid(rot4, tol=1e-3, name=f"{name}.rotation")
    except FrameError:
        raise AnatomyExtractionError(
            f"{name}: phép xoay affine không trực chuẩn thuận tay phải"
        ) from None
    try:
        inv_aff = np.linalg.inv(aff)
    except np.linalg.LinAlgError:
        raise AnatomyExtractionError(f"{name}: ma trận không khả nghịch") from None
    if not np.all(np.isfinite(inv_aff)):
        raise AnatomyExtractionError(f"{name}: ma trận nghịch đảo không hữu hạn")
    return aff, inv_aff, spacing


def _unpack_mask_3d(
    mask: object,
    affine_lps: np.ndarray,
    name: str,
    *,
    allow_empty: bool = False,
    preserve_int_labels: bool = False,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Validate a 3D binary/integer mask ``[k, j, i]`` (or ``LabelMap``).

    Returns ``(bool_mask, int_labels_or_None)``. Negative integer labels fail closed.
    """
    if isinstance(mask, LabelMap):
        try:
            assert_affine_matches(mask.affine, affine_lps, name)
        except GeometryError:
            raise AnatomyExtractionError(f"{name}: affine lưới không khớp volume") from None
        raw = mask.data
    elif isinstance(mask, np.ndarray):
        raw = mask
    else:
        raise AnatomyExtractionError(f"{name}: phải là numpy.ndarray 3D hoặc LabelMap")

    if raw.ndim != 3 or any(int(dim) <= 0 for dim in raw.shape):
        raise AnatomyExtractionError(f"{name}: cần mảng 3D [k, j, i] có kích thước > 0, nhận {raw.shape}")
    if np.iscomplexobj(raw) or raw.dtype.kind not in "biu":
        raise AnatomyExtractionError(
            f"{name}: chỉ nhận mask nhị phân hoặc số nguyên (bool, int, uint)"
        )
    if raw.dtype.kind == "i" and bool(np.any(raw < 0)):
        raise AnatomyExtractionError(f"{name}: mask chứa nhãn số nguyên âm không hợp lệ")

    if raw.dtype == np.dtype(bool):
        bool_mask = np.array(raw, dtype=bool, copy=False)
        int_labels = None
    else:
        bool_mask = raw > 0
        int_labels = raw if preserve_int_labels else None

    if not allow_empty and not bool(bool_mask.any()):
        raise AnatomyExtractionError(f"{name}: mask rỗng — fail closed")
    return bool_mask, int_labels


def _lps_to_ijk(points_lps: np.ndarray, inv_aff: np.ndarray) -> np.ndarray:
    """Convert ``(N, 3)`` LPS coordinates to continuous voxel ``(i, j, k)``."""
    return points_lps @ inv_aff[:3, :3].T + inv_aff[:3, 3]


def _snap_axis_vec3(vec: np.ndarray) -> np.ndarray:
    """Zero float64 rotation-noise components of a unit vector in intrinsic voxel axes."""
    arr = np.where(np.abs(vec) <= _AXIS_SNAP_EPS, 0.0, vec)
    norm = float(np.linalg.norm(arr))
    if not math.isfinite(norm) or norm <= 1e-12:
        raise AnatomyExtractionError("trục nội tại voxel suy biến")
    return arr / norm


def _canonical_metric_spacing(spacing_xyz: np.ndarray) -> Tuple[np.ndarray, float]:
    """Return SE(3)-invariant normalized voxel spacings and physical scale (mm).

    Quantizes ratios relative to ``max(spacing_xyz)`` and clusters near-equal
    components so float64 rotation drift (~1e-15) never breaks EDT or Dijkstra ties.
    """
    sp = np.asarray(spacing_xyz, dtype=np.float64)
    scale = float(np.max(sp))
    ratios = sp / scale
    out = np.empty(3, dtype=np.float64)
    order = np.argsort(-ratios)
    reps: List[float] = []
    for idx in order:
        val = float(ratios[idx])
        matched: Optional[float] = None
        for rep in reps:
            if abs(val - rep) <= 1e-10 * max(1.0, abs(rep)):
                matched = rep
                break
        if matched is None:
            qval = 1.0 if abs(val - 1.0) <= 1e-10 else round(val, _METRIC_QUANT_DECIMALS)
            if qval <= 0.0:
                qval = val
            reps.append(qval)
            out[idx] = qval
        else:
            out[idx] = matched
    return out, scale


def _ijk_to_lps(ijk: np.ndarray, aff: np.ndarray) -> np.ndarray:
    """Convert ``(N, 3)`` continuous voxel ``(i, j, k)`` to ``CBCT_LPS`` mm."""
    return ijk @ aff[:3, :3].T + aff[:3, 3]


def _volume_center_lps(shape_kji: Tuple[int, int, int], aff: np.ndarray) -> np.ndarray:
    nk, nj, ni = shape_kji
    center_ijk = np.array([[0.5 * (ni - 1), 0.5 * (nj - 1), 0.5 * (nk - 1)]], dtype=np.float64)
    return _ijk_to_lps(center_ijk, aff)[0]


def _resolve_anatomical_axes(
    affine_lps: np.ndarray,
    occlusal_up_lps: Optional[Sequence[float]],
    anterior_dir_lps: Optional[Sequence[float]],
    right_to_left_lps: Optional[Sequence[float]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resolve right-handed anatomical ``(up_hat, anterior_hat, left_hat)`` in ``CBCT_LPS``.

    Zero world-axis fallbacks: any omitted axis is derived strictly from the validated
    voxel-to-LPS affine's orthonormal basis columns ``(col_i=+L, -col_j=+A, col_k=+S)``
    or cross products, guaranteeing strict SE(3) equivariance under arbitrary 3D rotations
    and translations. Collinear, coplanar, or left-handed axis triples fail closed.
    """
    lin = affine_lps[:3, :3]
    spacing = np.linalg.norm(lin, axis=0)
    col_i = lin[:, 0] / float(spacing[0])
    col_j = lin[:, 1] / float(spacing[1])
    col_k = lin[:, 2] / float(spacing[2])

    up_hat = (
        col_k.copy()
        if occlusal_up_lps is None
        else _validate_unit_vec3(occlusal_up_lps, "occlusal_up_lps")
    )

    if anterior_dir_lps is not None:
        ant_hat = _validate_unit_vec3(anterior_dir_lps, "anterior_dir_lps")
        cross_rl = np.cross(up_hat, ant_hat)
        cn = float(np.linalg.norm(cross_rl))
        if not math.isfinite(cn) or cn <= 1e-6:
            raise AnatomyExtractionError(
                "anterior_dir_lps và occlusal_up_lps cộng tuyến — không xác định được hướng trái/phải"
            )
        left_from_cross = cross_rl / cn
        if right_to_left_lps is not None:
            left_hat = _validate_unit_vec3(right_to_left_lps, "right_to_left_lps")
            if float(np.dot(left_from_cross, left_hat)) <= 1e-6:
                raise AnatomyExtractionError(
                    "bộ trục (occlusal_up_lps, anterior_dir_lps, right_to_left_lps) đồng phẳng hoặc nghịch tay trái"
                )
        else:
            left_hat = left_from_cross
    elif right_to_left_lps is not None:
        left_hat = _validate_unit_vec3(right_to_left_lps, "right_to_left_lps")
        # In CBCT_LPS: (+L) x (+S) = (+A).
        cross_ant = np.cross(left_hat, up_hat)
        cn = float(np.linalg.norm(cross_ant))
        if not math.isfinite(cn) or cn <= 1e-6:
            raise AnatomyExtractionError(
                "right_to_left_lps và occlusal_up_lps cộng tuyến — không xác định được hướng trước/sau"
            )
        ant_hat = cross_ant / cn
    else:
        ant_hat = None
        for cand in (-col_j, col_i, col_k):
            proj = cand - float(np.dot(cand, up_hat)) * up_hat
            pn = float(np.linalg.norm(proj))
            if pn > 1e-6:
                ant_hat = proj / pn
                break
        if ant_hat is None:
            raise AnatomyExtractionError("không dựng được trục trước/sau trực giao với occlusal_up_lps")
        cross_rl = np.cross(up_hat, ant_hat)
        cn = float(np.linalg.norm(cross_rl))
        if not math.isfinite(cn) or cn <= 1e-6:
            raise AnatomyExtractionError("không dựng được trục trái/phải trực giao")
        left_hat = cross_rl / cn

    return up_hat, ant_hat, left_hat


def _validate_draft_ai_invariants(
    *,
    draft_ai: bool,
    clinician_approval_required: bool,
    frame: str,
    source: object = _NO_SOURCE,
    require_source: bool = False,
) -> None:
    if type(draft_ai) is not bool or not draft_ai:
        raise AnatomyExtractionError("draft_ai phải luôn là True (chưa duyệt lâm sàng)")
    if type(clinician_approval_required) is not bool or not clinician_approval_required:
        raise AnatomyExtractionError("clinician_approval_required phải luôn là True")
    if type(frame) is not str or frame != "CBCT_LPS":
        raise AnatomyExtractionError("frame phải luôn là 'CBCT_LPS'")
    if require_source or source is not _NO_SOURCE:
        if type(source) is not str or source != "from_mask":
            raise AnatomyExtractionError("source phải luôn là 'from_mask'")


def _validate_enum_str(value: object, allowed: FrozenSet[str], field_name: str) -> None:
    if type(value) is not str or value not in allowed:
        raise AnatomyExtractionError(f"{field_name}: giá trị không thuộc tập hợp lệ")


def _validate_warnings_tuple(warnings: object) -> None:
    if type(warnings) is not tuple:
        raise AnatomyExtractionError("warnings: phải là tuple chuỗi")
    for item in warnings:
        try:
            validate_clean_identifier(
                item,
                field_name="warning",
                ascii_only=False,
                max_len=128,
                allow_iso_utc=False,
                allow_dicom_geometry_keys=False,
            )
        except PhiF06GuardError as exc:
            raise AnatomyExtractionError(str(exc)) from None


def _json_safe_check(payload: Dict[str, Any]) -> Dict[str, Any]:
    try:
        json.dumps(payload, allow_nan=False, ensure_ascii=False)
    except (TypeError, ValueError):
        raise AnatomyExtractionError("không tuần tự hóa được JSON sạch") from None
    return payload


def _guard_payload(payload: Dict[str, Any], *, max_nodes: int = 10_000) -> Dict[str, Any]:
    _json_safe_check(payload)
    try:
        validate_clean_nested_payload(
            payload,
            max_nodes=max_nodes,
            allow_dicom_geometry_keys=False,
            allow_iso_utc=False,
        )
    except PhiF06GuardError as exc:
        raise AnatomyExtractionError(str(exc)) from None
    return payload


def _tight_bbox_kji(mask: np.ndarray) -> Optional[Tuple[int, int, int, int, int, int]]:
    nk, _nj, _ni = mask.shape
    k_lo = -1
    k_hi = -1
    for k in range(nk):
        if bool(mask[k].any()):
            if k_lo < 0:
                k_lo = k
            k_hi = k + 1
    if k_lo < 0:
        return None
    sub = mask[k_lo:k_hi]
    j_idx = np.flatnonzero(sub.any(axis=(0, 2)))
    j_lo, j_hi = int(j_idx[0]), int(j_idx[-1]) + 1
    i_idx = np.flatnonzero(sub[:, j_lo:j_hi, :].any(axis=(0, 1)))
    i_lo, i_hi = int(i_idx[0]), int(i_idx[-1]) + 1
    return k_lo, k_hi, j_lo, j_hi, i_lo, i_hi


def _assign_side(centroid_lps: np.ndarray, midline_lps: np.ndarray, left_hat: np.ndarray) -> str:
    signed = float(np.dot(centroid_lps - midline_lps, left_hat))
    if signed > 1e-3:
        return "left"
    if signed < -1e-3:
        return "right"
    return "midline"


def _tuple3(vec: np.ndarray) -> Tuple[float, float, float]:
    return (0.0 if vec[0] == 0.0 else float(vec[0]),
            0.0 if vec[1] == 0.0 else float(vec[1]),
            0.0 if vec[2] == 0.0 else float(vec[2]))


def _clean_float(val: float) -> float:
    out = float(val)
    if not math.isfinite(out):
        raise AnatomyExtractionError("kết quả hình học không hữu hạn")
    return 0.0 if out == 0.0 else out


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IANCanalResult:
    """Extracted mandibular canal (IAN) centerline and mental-foramen anterior loop."""

    side: str
    component_id: int
    voxel_count: int
    centerline_lps: Tuple[Tuple[float, float, float], ...]
    radii_mm: Tuple[float, ...]
    arc_length_mm: Tuple[float, ...]
    total_length_mm: float
    posterior_foramen_lps: Tuple[float, float, float]
    mental_foramen_lps: Tuple[float, float, float]
    mental_foramen_exit_tangent_lps: Tuple[float, float, float]
    anterior_loop_apex_lps: Optional[Tuple[float, float, float]]
    anterior_loop_length_mm: float
    anterior_loop_present: bool
    warnings: Tuple[str, ...] = ()
    bsr_observed_radius_mm: float = BSR_OBSERVED_CANAL_RADIUS_MM
    safety_margin_ref_mm: float = BSR_SAFETY_MARGIN_MM
    inward_p95_ref_mm: float = OSS_IAN_INWARD_P95_MM
    frame: str = "CBCT_LPS"
    source: str = "from_mask"
    draft_ai: bool = True
    clinician_approval_required: bool = True

    def _validate_self(self) -> None:
        _validate_draft_ai_invariants(
            draft_ai=self.draft_ai,
            clinician_approval_required=self.clinician_approval_required,
            frame=self.frame,
            source=self.source,
            require_source=True,
        )
        _validate_enum_str(self.side, _ALLOWED_SIDES, "side")
        _validate_warnings_tuple(self.warnings)

    def __post_init__(self) -> None:
        self._validate_self()

    def to_canal_path(self) -> Any:
        """Convert directly into ``ivn.canal.CanalPath`` (``source='from_mask'``)."""

        self._validate_self()
        provenance: Dict[str, Any] = {
            "extractor": "s3_ai_10_extract_ian_canals_from_mask",
            "side": self.side,
            "confirmed": False,
            "draft_ai": True,
            "clinician_approval_required": True,
            "anterior_loop_length_mm": self.anterior_loop_length_mm,
            "anterior_loop_present": self.anterior_loop_present,
            "bsr_observed_radius_mm": self.bsr_observed_radius_mm,
            "safety_margin_ref_mm": self.safety_margin_ref_mm,
            "inward_p95_ref_mm": self.inward_p95_ref_mm,
        }
        _guard_payload(provenance)
        return CanalPath(
            points=np.asarray(self.centerline_lps, dtype=np.float64),
            radii_mm=np.asarray(self.radii_mm, dtype=np.float64),
            alpha=0.5,
            source="from_mask",
            provenance=provenance,
        )

    def to_dict(self) -> Dict[str, Any]:
        self._validate_self()
        payload: Dict[str, Any] = {
            "side": self.side,
            "component_id": int(self.component_id),
            "voxel_count": int(self.voxel_count),
            "centerline_lps": [list(p) for p in self.centerline_lps],
            "radii_mm": [float(r) for r in self.radii_mm],
            "arc_length_mm": [float(s) for s in self.arc_length_mm],
            "total_length_mm": float(self.total_length_mm),
            "posterior_foramen_lps": list(self.posterior_foramen_lps),
            "mental_foramen_lps": list(self.mental_foramen_lps),
            "mental_foramen_exit_tangent_lps": list(self.mental_foramen_exit_tangent_lps),
            "anterior_loop_apex_lps": (
                None if self.anterior_loop_apex_lps is None else list(self.anterior_loop_apex_lps)
            ),
            "anterior_loop_length_mm": float(self.anterior_loop_length_mm),
            "anterior_loop_present": bool(self.anterior_loop_present),
            "warnings": list(self.warnings),
            "bsr_observed_radius_mm": float(self.bsr_observed_radius_mm),
            "safety_margin_ref_mm": float(self.safety_margin_ref_mm),
            "inward_p95_ref_mm": float(self.inward_p95_ref_mm),
            "frame": self.frame,
            "source": self.source,
            "draft_ai": bool(self.draft_ai),
            "clinician_approval_required": bool(self.clinician_approval_required),
        }
        max_nodes = max(10_000, 16 * len(self.centerline_lps) + 512)
        return _guard_payload(payload, max_nodes=max_nodes)


@dataclass(frozen=True)
class IANExtractionReport:
    """Bilateral mandibular canal extraction report (draft AI, requires clinician confirmation)."""

    canals: Tuple[IANCanalResult, ...]
    left_canal: Optional[IANCanalResult]
    right_canal: Optional[IANCanalResult]
    rejected_components: int
    rejected_voxels: int
    voxel_spacing_mm: Tuple[float, float, float]
    step_mm: float
    anterior_loop_threshold_mm: float
    min_voxels: int
    left_interior_gap_mm: float = 0.0
    right_interior_gap_mm: float = 0.0
    warnings: Tuple[str, ...] = ()
    frame: str = "CBCT_LPS"
    source: str = "from_mask"
    draft_ai: bool = True
    clinician_approval_required: bool = True

    def _validate_self(self) -> None:
        _validate_draft_ai_invariants(
            draft_ai=self.draft_ai,
            clinician_approval_required=self.clinician_approval_required,
            frame=self.frame,
            source=self.source,
            require_source=True,
        )
        if type(self.canals) is not tuple or any(type(c) is not IANCanalResult for c in self.canals):
            raise AnatomyExtractionError("canals: phải là tuple IANCanalResult")
        if self.left_canal is not None and type(self.left_canal) is not IANCanalResult:
            raise AnatomyExtractionError("left_canal: phải là IANCanalResult hoặc None")
        if self.right_canal is not None and type(self.right_canal) is not IANCanalResult:
            raise AnatomyExtractionError("right_canal: phải là IANCanalResult hoặc None")
        _validate_warnings_tuple(self.warnings)

    def __post_init__(self) -> None:
        self._validate_self()

    def to_dict(self) -> Dict[str, Any]:
        self._validate_self()
        payload: Dict[str, Any] = {
            "canals": [c.to_dict() for c in self.canals],
            "left_side_present": self.left_canal is not None,
            "right_side_present": self.right_canal is not None,
            "rejected_components": int(self.rejected_components),
            "rejected_voxels": int(self.rejected_voxels),
            "voxel_spacing_mm": list(self.voxel_spacing_mm),
            "step_mm": float(self.step_mm),
            "anterior_loop_threshold_mm": float(self.anterior_loop_threshold_mm),
            "min_voxels": int(self.min_voxels),
            "left_interior_gap_mm": float(self.left_interior_gap_mm),
            "right_interior_gap_mm": float(self.right_interior_gap_mm),
            "warnings": list(self.warnings),
            "frame": self.frame,
            "source": self.source,
            "draft_ai": bool(self.draft_ai),
            "clinician_approval_required": bool(self.clinician_approval_required),
        }
        total_pts = sum(len(c.centerline_lps) for c in self.canals)
        max_nodes = max(10_000, 16 * total_pts + 64 * len(self.canals) + 512)
        return _guard_payload(payload, max_nodes=max_nodes)


# ---------------------------------------------------------------------------
# 1. Mandibular Canal (IAN) Centerline & Mental Foramen Anterior Loop
# ---------------------------------------------------------------------------


def _build_weighted_graph_26(
    sub_mask: np.ndarray,
    edt_sub: np.ndarray,
    spacing_xyz: np.ndarray,
    *,
    center_bias: float,
) -> Tuple[Any, Any, np.ndarray, np.ndarray]:
    """Build 26-neighbor pure-Euclidean and EDT-ridge-weighted CSR graphs on ``sub_mask``."""
    sx, sy, sz = float(spacing_xyz[0]), float(spacing_xyz[1]), float(spacing_xyz[2])
    nk, nj, ni = sub_mask.shape
    kk, jj, ii = np.nonzero(sub_mask)
    n_vox = int(kk.shape[0])
    ids = np.full(sub_mask.shape, -1, dtype=np.int32)
    ids[kk, jj, ii] = np.arange(n_vox, dtype=np.int32)
    edt_fg = np.maximum(edt_sub[kk, jj, ii], 1e-12)
    edt_max = float(edt_fg.max())
    weights = (edt_max / edt_fg) ** float(center_bias)

    rows_list: List[np.ndarray] = []
    cols_list: List[np.ndarray] = []
    len_list: List[np.ndarray] = []
    wcost_list: List[np.ndarray] = []

    for dk, dj, di in _HALF_NEIGHBORS_26:
        ka, kb = _slice_pair(nk, dk)
        ja, jb = _slice_pair(nj, dj)
        ia, ib = _slice_pair(ni, di)
        pair_mask = sub_mask[ka, ja, ia] & sub_mask[kb, jb, ib]
        if not bool(pair_mask.any()):
            continue
        ra = ids[ka, ja, ia][pair_mask]
        rb = ids[kb, jb, ib][pair_mask]
        edge_len = math.sqrt((dk * sz) ** 2 + (dj * sy) ** 2 + (di * sx) ** 2)
        rows_list.append(ra)
        cols_list.append(rb)
        len_list.append(np.full(ra.shape[0], edge_len, dtype=np.float64))
        wcost_list.append(edge_len * 0.5 * (weights[ra] + weights[rb]))

    if not rows_list:
        raise AnatomyExtractionError("thành phần ống thần kinh không có hai voxel kề nhau")

    rows = np.concatenate(rows_list)
    cols = np.concatenate(cols_list)
    g_euclid = coo_matrix((np.concatenate(len_list), (rows, cols)), shape=(n_vox, n_vox)).tocsr()
    g_ridge = coo_matrix((np.concatenate(wcost_list), (rows, cols)), shape=(n_vox, n_vox)).tocsr()
    kji_fg = np.column_stack((kk, jj, ii))
    return g_euclid, g_ridge, kji_fg, edt_fg


def _center_cap_endpoint(
    raw_path_lps: np.ndarray,
    raw_edt: np.ndarray,
    fg_lps: np.ndarray,
    dist_from_end: np.ndarray,
    local_radius_mm: float,
    sp_max: float,
    *,
    is_start: bool,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Center an endpoint transversely on its terminal cap slab using the interior ridge axis.

    Returns ``(centered_point_lps, inward_axis_unit_or_None)``.
    """
    if raw_path_lps.shape[0] < 3:
        return raw_path_lps[0 if is_start else -1].copy(), None
    pts = raw_path_lps if is_start else raw_path_lps[::-1]
    edts = raw_edt if is_start else raw_edt[::-1]
    p_end = pts[0]
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    arc = np.concatenate(([0.0], np.cumsum(seg)))
    total = float(arc[-1])
    if total <= 1e-6:
        return p_end.copy(), None
    # Anchor axis strictly on the interior EDT ridge so end-cap rim wobble cannot tilt the slab.
    hit = np.flatnonzero(edts >= 0.85 * local_radius_mm)
    if hit.size >= 2 and float(arc[int(hit[0])]) <= 0.6 * total:
        s_near = float(arc[int(hit[0])])
    else:
        s_near = min(0.4 * total, max(sp_max, local_radius_mm))
    s_far = min(total, s_near + max(1.5 * sp_max, 0.75 * local_radius_mm))
    if s_far <= s_near + 1e-6:
        s_near, s_far = 0.0, total
    p_near = np.array([float(np.interp(s_near, arc, pts[:, c])) for c in range(3)])
    p_far = np.array([float(np.interp(s_far, arc, pts[:, c])) for c in range(3)])
    inward = p_far - p_near
    in_norm = float(np.linalg.norm(inward))
    if in_norm <= 1e-6:
        return p_end.copy(), None
    axis_hat = inward / in_norm
    geo_lim = max(3.0 * local_radius_mm, 2.5 * sp_max)
    near_mask = np.isfinite(dist_from_end) & (dist_from_end <= geo_lim)
    if not bool(near_mask.any()):
        return p_end.copy(), axis_hat
    near_pts = fg_lps[near_mask]
    proj = (near_pts - p_end[None, :]) @ axis_hat
    slab_mask = np.abs(proj) <= 0.75 * sp_max
    if int(np.count_nonzero(slab_mask)) < 2:
        return p_end.copy(), axis_hat
    slab_pts = near_pts[slab_mask]
    centroid = np.mean(slab_pts, axis=0)
    # Keep longitudinal coordinate locked to p_end so tube length is never shrunk.
    shift = centroid - p_end
    trans_shift = shift - float(np.dot(shift, axis_hat)) * axis_hat
    return p_end + trans_shift, axis_hat


def _snap_cap_endpoint_in_mask(
    cand_lps: np.ndarray,
    inward_axis: Optional[np.ndarray],
    inv_aff: np.ndarray,
    sub_mask: np.ndarray,
    edt_sub: np.ndarray,
    offset_kji: np.ndarray,
    sp_max: float,
) -> Optional[np.ndarray]:
    """Keep centered cap endpoint inside mask, stepping inward along ``inward_axis`` on slanted caps."""
    if _is_point_inside_mask(cand_lps, inv_aff, sub_mask, edt_sub, offset_kji, 1e-6):
        return cand_lps
    if inward_axis is None:
        return None
    step = 0.25 * sp_max
    for k in range(1, 9):
        stepped = cand_lps + (k * step) * inward_axis
        if _is_point_inside_mask(stepped, inv_aff, sub_mask, edt_sub, offset_kji, 1e-6):
            return stepped
    return None


def _straighten_cap_lead(
    raw_pts: np.ndarray,
    raw_edt: np.ndarray,
    r_interior_med: float,
    inv_aff: np.ndarray,
    sub_mask: np.ndarray,
    edt_sub: np.ndarray,
    offset_kji: np.ndarray,
    *,
    is_start: bool,
) -> None:
    """Replace flat-cap rim wobble between centered endpoint and first interior ridge point."""
    n_pts = raw_pts.shape[0]
    if n_pts < 4:
        return
    thr = 0.8 * r_interior_med
    if is_start:
        hit = np.flatnonzero(raw_edt >= thr)
        if hit.size == 0 or int(hit[0]) <= 1:
            return
        k_int = min(int(hit[0]), n_pts - 2)
        p0, p1 = raw_pts[0], raw_pts[k_int]
        cands = [p0 + (idx / float(k_int)) * (p1 - p0) for idx in range(1, k_int)]
        if all(_is_point_inside_mask(c, inv_aff, sub_mask, edt_sub, offset_kji, 1e-6) for c in cands):
            for idx, cand in enumerate(cands, start=1):
                raw_pts[idx] = cand
    else:
        hit = np.flatnonzero(raw_edt >= thr)
        if hit.size == 0 or int(hit[-1]) >= n_pts - 2:
            return
        k_int = max(int(hit[-1]), 1)
        span = (n_pts - 1) - k_int
        p0, p1 = raw_pts[k_int], raw_pts[-1]
        cands = [p0 + (idx / float(span)) * (p1 - p0) for idx in range(1, span)]
        if all(_is_point_inside_mask(c, inv_aff, sub_mask, edt_sub, offset_kji, 1e-6) for c in cands):
            for idx, cand in enumerate(cands, start=1):
                raw_pts[k_int + idx] = cand


def _is_point_inside_mask(
    pt_lps: np.ndarray,
    inv_aff: np.ndarray,
    sub_mask: np.ndarray,
    edt_sub: np.ndarray,
    offset_kji: np.ndarray,
    min_edt_mm: float,
) -> bool:
    ijk = _lps_to_ijk(pt_lps[None, :], inv_aff)[0]
    local_kji = np.array(
        [ijk[2] - float(offset_kji[0]), ijk[1] - float(offset_kji[1]), ijk[0] - float(offset_kji[2])],
        dtype=np.float64,
    )
    nk, nj, ni = sub_mask.shape
    rk, rj, ri = int(round(local_kji[0])), int(round(local_kji[1])), int(round(local_kji[2]))
    if not (0 <= rk < nk and 0 <= rj < nj and 0 <= ri < ni):
        return False
    if not bool(sub_mask[rk, rj, ri]):
        return False
    edt_val = float(
        ndimage.map_coordinates(
            edt_sub,
            local_kji[:, None],
            order=1,
            mode="constant",
            cval=0.0,
        )[0]
    )
    return edt_val >= min_edt_mm


def _sample_edt_at_lps(
    pts_lps: np.ndarray,
    inv_aff: np.ndarray,
    edt_sub: np.ndarray,
    offset_kji: np.ndarray,
) -> np.ndarray:
    ijk = _lps_to_ijk(pts_lps, inv_aff)
    coords = np.vstack(
        [
            ijk[:, 2] - float(offset_kji[0]),
            ijk[:, 1] - float(offset_kji[1]),
            ijk[:, 0] - float(offset_kji[2]),
        ]
    )
    return np.asarray(
        ndimage.map_coordinates(edt_sub, coords, order=1, mode="constant", cval=0.0),
        dtype=np.float64,
    )


def _cubic_smooth_in_mask(
    raw_pts_lps: np.ndarray,
    raw_edt: np.ndarray,
    inv_aff: np.ndarray,
    sub_mask: np.ndarray,
    edt_sub: np.ndarray,
    offset_kji: np.ndarray,
    spacing_xyz: np.ndarray,
    step_mm: float,
    smooth_sigma_mm: Optional[float],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cubic-smooth centerline and resample uniformly by arc length without exiting the mask.

    Returns ``(pts_out, arc_out, pts_dense, arc_dense)`` so anterior-loop and exit-tangent
    measurements run on the dense smoothed curve regardless of output decimation ``step_mm``.
    Use arc-length knots here because mask pullback changes knot spacing.
    Uniform BP!140a97ae0 with reflected ends can reverse a short terminal
    span even inside the mask. Keep it for explicit BSR comparisons.
    """
    sp_min = float(spacing_xyz.min())
    sp_max = float(spacing_xyz.max())
    seg_raw = np.linalg.norm(np.diff(raw_pts_lps, axis=0), axis=1)
    arc_raw = np.concatenate(([0.0], np.cumsum(seg_raw)))
    total_raw = float(arc_raw[-1])
    if not math.isfinite(total_raw) or total_raw <= _MIN_SEGMENT_MM:
        raise AnatomyExtractionError("đường trục giữa ống thần kinh suy biến")

    ds_fine = max(0.1, min(0.5 * sp_min, 0.5 * step_mm))
    m_fine = max(2, int(math.ceil(total_raw / ds_fine)) + 1)
    if m_fine > 200_000:
        raise AnatomyExtractionError("chiều dài ống quá lớn vượt giới hạn lấy mẫu")
    s_fine = np.linspace(0.0, total_raw, m_fine)
    pts_fine = np.column_stack([np.interp(s_fine, arc_raw, raw_pts_lps[:, c]) for c in range(3)])
    edt_fine = np.interp(s_fine, arc_raw, raw_edt)

    win_mm = (2.5 * smooth_sigma_mm) if smooth_sigma_mm is not None else (3.5 * sp_max)
    win = int(round(win_mm / (total_raw / max(1, m_fine - 1))))
    if win % 2 == 0:
        win += 1
    win = min(win, m_fine if m_fine % 2 == 1 else m_fine - 1)

    if win >= 5:
        pts_sm = np.column_stack(
            [savgol_filter(pts_fine[:, c], window_length=win, polyorder=3, mode="interp") for c in range(3)]
        )
        pts_sm[0] = raw_pts_lps[0]
        pts_sm[-1] = raw_pts_lps[-1]
    else:
        pts_sm = pts_fine.copy()

    # Guaranteed in-mask pullback: pull any sample drifting toward/outside mask boundary back toward raw ridge.
    for idx in range(1, m_fine - 1):
        min_edt = max(1e-6, min(0.35 * float(edt_fine[idx]), 0.5 * sp_min))
        if _is_point_inside_mask(pts_sm[idx], inv_aff, sub_mask, edt_sub, offset_kji, min_edt):
            continue
        p_raw = pts_fine[idx]
        p_try = pts_sm[idx]
        accepted = p_raw
        for alpha in (0.75, 0.5, 0.25, 0.1):
            cand = (1.0 - alpha) * p_raw + alpha * p_try
            if _is_point_inside_mask(cand, inv_aff, sub_mask, edt_sub, offset_kji, min_edt):
                accepted = cand
                break
        pts_sm[idx] = accepted

    # Also verify segment midpoints stay strictly inside mask (prevents cutting across sharp U-turn gap).
    for _pass in range(4):
        adjusted = False
        for idx in range(m_fine - 1):
            mid = 0.5 * (pts_sm[idx] + pts_sm[idx + 1])
            min_edt_mid = max(1e-6, min(0.25 * float(min(edt_fine[idx], edt_fine[idx + 1])), 0.4 * sp_min))
            if _is_point_inside_mask(mid, inv_aff, sub_mask, edt_sub, offset_kji, min_edt_mid):
                continue
            if 0 < idx < m_fine - 1:
                pts_sm[idx] = 0.5 * (pts_sm[idx] + pts_fine[idx])
                adjusted = True
            if 0 < idx + 1 < m_fine - 1:
                pts_sm[idx + 1] = 0.5 * (pts_sm[idx + 1] + pts_fine[idx + 1])
                adjusted = True
        if not adjusted:
            break

    # Remove near-duplicate consecutive knots before cubic spline arc-length parameterization.
    keep_idx = [0]
    for idx in range(1, pts_sm.shape[0]):
        if float(np.linalg.norm(pts_sm[idx] - pts_sm[keep_idx[-1]])) > _MIN_SEGMENT_MM:
            keep_idx.append(idx)
    if keep_idx[-1] != pts_sm.shape[0] - 1:
        if len(keep_idx) >= 2:
            keep_idx[-1] = pts_sm.shape[0] - 1
        else:
            keep_idx.append(pts_sm.shape[0] - 1)
    pts_knots = pts_sm[keep_idx]
    seg_sm = np.linalg.norm(np.diff(pts_knots, axis=0), axis=1)
    arc_sm = np.concatenate(([0.0], np.cumsum(seg_sm)))
    total_sm = float(arc_sm[-1])
    if not math.isfinite(total_sm) or total_sm <= _MIN_SEGMENT_MM:
        raise AnatomyExtractionError("đường trục giữa sau làm trơn suy biến")

    n_steps = int(math.floor(total_sm / step_mm + 1e-9))
    if n_steps + 2 > 200_000:
        raise AnatomyExtractionError(f"step_mm={step_mm} tạo quá nhiều điểm lấy mẫu")
    s_out = np.arange(n_steps + 1, dtype=np.float64) * step_mm
    if total_sm - float(s_out[-1]) > max(1e-6, 1e-6 * step_mm):
        s_out = np.append(s_out, total_sm)
    else:
        s_out[-1] = total_sm

    if pts_knots.shape[0] >= 4:
        curve = CubicSpline(arc_sm, pts_knots, axis=0, bc_type="natural")
        pts_out = curve(s_out)
        pts_out[0] = pts_knots[0]
        pts_out[-1] = pts_knots[-1]
        # Verify cubic-interpolated samples remain inside mask; pull back to linear interp if needed.
        pts_lin = np.column_stack([np.interp(s_out, arc_sm, pts_knots[:, c]) for c in range(3)])
        for idx in range(1, pts_out.shape[0] - 1):
            # Keep distinct stations using the in-mask chord.
            if (np.linalg.norm(pts_out[idx] - pts_out[idx + 1]) <= _MIN_SEGMENT_MM
                    or np.linalg.norm(pts_out[idx] - pts_out[idx - 1]) <= _MIN_SEGMENT_MM
                    or not _is_point_inside_mask(pts_out[idx], inv_aff, sub_mask, edt_sub, offset_kji, 1e-6)):
                pts_out[idx] = pts_lin[idx]
    else:
        pts_out = np.column_stack([np.interp(s_out, arc_sm, pts_knots[:, c]) for c in range(3)])

    # Recompute exact cumulative polyline arc length on output stations.
    seg_out = np.linalg.norm(np.diff(pts_out, axis=0), axis=1)
    if np.any(seg_out <= _MIN_SEGMENT_MM):
        raise AnatomyExtractionError("tồn tại hai trạm trục giữa trùng nhau")
    arc_out = np.concatenate(([0.0], np.cumsum(seg_out)))
    return pts_out, arc_out, pts_knots, arc_sm


def _detect_anterior_loop(
    pts_lps: np.ndarray,
    arc_mm: np.ndarray,
    *,
    up_hat: np.ndarray,
    ant_hat: np.ndarray,
    anterior_dir_explicit: Optional[np.ndarray],
    threshold_mm: float,
) -> Tuple[float, bool, Optional[Tuple[float, float, float]], Tuple[float, float, float], bool]:
    """Measure mesial overhang of the IAN anterior loop past the mental foramen exit.

    Returns ``(loop_length_mm, loop_present, apex_lps_or_None, exit_tangent_unit, used_affine_fallback)``.
    """
    n_pts = pts_lps.shape[0]
    total_len = float(arc_mm[-1])

    # Outward exit tangent at the mental foramen endpoint (pointing away from lumen).
    # Step back at least min(0.5 * total_len, 0.5 mm) so tiny trailing spline segments do not amplify noise.
    min_exit_span = min(0.5 * total_len, 0.5)
    ref_idx = n_pts - 2
    while ref_idx > 0 and (float(arc_mm[-1]) - float(arc_mm[ref_idx])) < min_exit_span - 1e-9:
        ref_idx -= 1
    exit_vec = pts_lps[-1] - pts_lps[ref_idx]
    exit_norm = float(np.linalg.norm(exit_vec))
    if exit_norm <= 1e-12:
        raise AnatomyExtractionError("tiếp tuyến lỗ cằm suy biến")
    exit_tan = exit_vec / exit_norm

    if n_pts < 3 or total_len <= _MIN_SEGMENT_MM:
        return 0.0, False, None, _tuple3(exit_tan), False

    used_affine_fallback = False
    if anterior_dir_explicit is not None:
        d_mesial = anterior_dir_explicit
    else:
        # Intrinsic pre-foramen horizontal body direction (SE(3)-invariant; NEVER unprojected 3D ramus).
        d_mesial = None
        if total_len >= 30.0:
            s_a, s_b = 0.45 * total_len, 0.70 * total_len
            p_a = np.array([float(np.interp(s_a, arc_mm, pts_lps[:, c])) for c in range(3)])
            p_b = np.array([float(np.interp(s_b, arc_mm, pts_lps[:, c])) for c in range(3)])
            body_vec = p_b - p_a
            body_norm = float(np.linalg.norm(body_vec))
            if body_norm > 1e-6:
                d_body = body_vec / body_norm
                d_horiz = d_body - float(np.dot(d_body, up_hat)) * up_hat
                h_norm = float(np.linalg.norm(d_horiz))
                if h_norm > 0.2:
                    d_mesial = d_horiz / h_norm

        if d_mesial is None:
            # Accumulate predominantly horizontal pre-foramen body segments so descending ramus
            # and upward exit displacement contribute zero vertical bias.
            s_body_end = max(0.0, total_len - min(4.0, 0.25 * total_len))
            body_h_sum = np.zeros(3, dtype=np.float64)
            for idx in range(n_pts - 1):
                if float(arc_mm[idx]) >= s_body_end:
                    break
                dv = pts_lps[idx + 1] - pts_lps[idx]
                dv_norm = float(np.linalg.norm(dv))
                if dv_norm <= 1e-9:
                    continue
                dv_h = dv - float(np.dot(dv, up_hat)) * up_hat
                dv_h_norm = float(np.linalg.norm(dv_h))
                if dv_h_norm >= 0.5 * dv_norm:
                    body_h_sum += dv_h
            bh_norm = float(np.linalg.norm(body_h_sum))
            if bh_norm >= max(1.0, 0.1 * total_len):
                d_mesial = body_h_sum / bh_norm

        if d_mesial is None:
            # In-plane fallback from validated affine/explicit anterior axis (guaranteed non-collinear with up_hat).
            ant_h = ant_hat - float(np.dot(ant_hat, up_hat)) * up_hat
            ah_norm = float(np.linalg.norm(ant_h))
            if not math.isfinite(ah_norm) or ah_norm <= 1e-6:
                raise AnatomyExtractionError("không xác định được hướng trước trong mặt phẳng khớp cắn")
            d_mesial = ant_h / ah_norm
            used_affine_fallback = True

    s_search_min = max(0.0, total_len - 18.0)
    cand_mask = arc_mm >= s_search_min - 1e-9
    cand_indices = np.flatnonzero(cand_mask)
    if cand_indices.size < 2:
        return 0.0, False, None, _tuple3(exit_tan), used_affine_fallback

    foramen_pt = pts_lps[-1]
    projs = (pts_lps[cand_indices] - foramen_pt[None, :]) @ d_mesial
    best_loc = int(np.argmax(projs))
    max_proj = float(projs[best_loc])
    apex_idx = int(cand_indices[best_loc])
    if max_proj <= 1e-9 or apex_idx >= n_pts - 1:
        return 0.0, False, None, _tuple3(exit_tan), used_affine_fallback

    loop_len = _clean_float(max_proj)
    loop_present = bool(loop_len >= threshold_mm - _BOUNDARY_EPS_MM)
    apex_pt = pts_lps[apex_idx]
    if float(np.dot(apex_pt - foramen_pt, d_mesial)) <= 1e-9:
        return 0.0, False, None, _tuple3(exit_tan), used_affine_fallback
    apex_lps = _tuple3(apex_pt)
    return loop_len, loop_present, apex_lps, _tuple3(exit_tan), used_affine_fallback


def _label_canal_components(
    bool_mask: np.ndarray,
    int_labels: Optional[np.ndarray],
) -> Tuple[List[Tuple[int, Tuple[int, int, int, int, int, int, np.ndarray], int]], int, bool]:
    """Return ``(components, count, merged_multilabel_fallback)`` per 26-connected region."""
    struct26 = np.ones((3, 3, 3), dtype=np.int8)
    components: List[Tuple[int, Tuple[int, int, int, int, int, int, np.ndarray], int]] = []
    next_id = 1

    def _collect_from_binary(src: np.ndarray) -> None:
        nonlocal next_id
        bb = _tight_bbox_kji(src)
        if bb is None:
            return
        k0, k1, j0, j1, i0, i1 = bb
        sub = src[k0:k1, j0:j1, i0:i1]
        labeled, n_comp = ndimage.label(sub, structure=struct26)
        if n_comp == 0:
            return
        counts = np.bincount(labeled.ravel())[1:]
        objs = ndimage.find_objects(labeled)
        for lbl_idx in range(n_comp):
            cnt = int(counts[lbl_idx])
            sl = objs[lbl_idx]
            if sl is None:
                continue
            sk, sj, si = sl
            comp_sub = labeled[sk, sj, si] == (lbl_idx + 1)
            gk0, gk1 = k0 + sk.start, k0 + sk.stop
            gj0, gj1 = j0 + sj.start, j0 + sj.stop
            gi0, gi1 = i0 + si.start, i0 + si.stop
            components.append((next_id, (gk0, gk1, gj0, gj1, gi0, gi1, comp_sub), cnt))
            next_id += 1

    merged_fallback = False
    if int_labels is not None:
        uniq = np.unique(int_labels[bool_mask])
        if 1 < int(uniq.size) <= _MAX_MULTI_LABELS:
            for val in uniq:
                _collect_from_binary(int_labels == val)
            return components, next_id - 1, False
        if int(uniq.size) > _MAX_MULTI_LABELS:
            merged_fallback = True

    _collect_from_binary(bool_mask)
    return components, next_id - 1, merged_fallback


def _extract_single_canal_component(
    comp_id: int,
    gk0: int,
    gk1: int,
    gj0: int,
    gj1: int,
    gi0: int,
    gi1: int,
    comp_sub: np.ndarray,
    voxel_count: int,
    aff: np.ndarray,
    inv_aff: np.ndarray,
    spacing_xyz: np.ndarray,
    *,
    up_hat: np.ndarray,
    ant_hat: np.ndarray,
    ant_explicit: Optional[np.ndarray],
    step_mm: float,
    anterior_loop_threshold_mm: float,
    smooth_sigma_mm: Optional[float],
    max_bbox_voxels: int,
) -> Tuple[IANCanalResult, np.ndarray]:
    if voxel_count < 2:
        raise AnatomyExtractionError("thành phần ống thần kinh có < 2 voxel — không dựng được trục")
    pad = 1
    bbox_voxels = (gk1 - gk0 + 2 * pad) * (gj1 - gj0 + 2 * pad) * (gi1 - gi0 + 2 * pad)
    if bbox_voxels > max_bbox_voxels:
        raise AnatomyExtractionError(
            f"hộp bao ống thần kinh có {bbox_voxels} voxel > max_bbox_voxels={max_bbox_voxels}"
        )

    sub_pad = np.pad(comp_sub, pad, mode="constant", constant_values=False)
    offset_kji = np.array([gk0 - pad, gj0 - pad, gi0 - pad], dtype=np.int64)
    sp_min = float(spacing_xyz.min())
    sp_max = float(spacing_xyz.max())

    # Canonical normalized voxel metric guarantees bit-identical EDT and Dijkstra predecessor
    # chains across arbitrary SE(3) rotations/translations (prevents ~1e-16 spacing drift flips).
    metric_spacing, metric_scale = _canonical_metric_spacing(spacing_xyz)
    mx, my, mz = float(metric_spacing[0]), float(metric_spacing[1]), float(metric_spacing[2])
    edt_metric = ndimage.distance_transform_edt(sub_pad, sampling=(mz, my, mx))
    g_euclid, g_ridge, kji_fg, edt_fg_metric = _build_weighted_graph_26(
        sub_pad, edt_metric, metric_spacing, center_bias=2.0
    )
    edt_sub = edt_metric * metric_scale
    edt_fg = edt_fg_metric * metric_scale

    fg_ijk = np.column_stack(
        (kji_fg[:, 2] + offset_kji[2], kji_fg[:, 1] + offset_kji[1], kji_fg[:, 0] + offset_kji[0])
    ).astype(np.float64)
    fg_lps = _ijk_to_lps(fg_ijk, aff)
    centroid_ijk = np.mean(fg_ijk, axis=0)
    centroid_lps = _ijk_to_lps(centroid_ijk[None, :], aff)[0]

    # Double-sweep pure-Euclidean geodesic diameter: finds true topological endpoints (SE(3)-invariant).
    seed_idx = int(np.argmax(edt_fg_metric))
    d0 = dijkstra(g_euclid, directed=False, indices=seed_idx, return_predecessors=False)
    if not np.all(np.isfinite(d0)):
        raise AnatomyExtractionError("thành phần ống thần kinh không liên thông 26-lân cận")
    end_a_idx = int(np.argmax(d0))
    d_from_a = dijkstra(g_euclid, directed=False, indices=end_a_idx, return_predecessors=False)
    end_b_idx = int(np.argmax(d_from_a))
    if end_a_idx == end_b_idx:
        raise AnatomyExtractionError("không tìm được hai đầu mút phân biệt cho ống thần kinh")

    # Ridge-weighted minimal path between endpoints pulls centerline cleanly to EDT axis.
    dist_ridge, pred = dijkstra(g_ridge, directed=False, indices=end_a_idx, return_predecessors=True)
    if not math.isfinite(float(dist_ridge[end_b_idx])):
        raise AnatomyExtractionError("không dựng được đường trục giữa nối hai đầu ống thần kinh")

    chain = [end_b_idx]
    while chain[-1] != end_a_idx:
        prev = int(pred[chain[-1]])
        if prev < 0:
            raise AnatomyExtractionError("predecessor lỗi khi truy vết trục giữa ống thần kinh")
        chain.append(prev)
    chain.reverse()
    chain_arr = np.asarray(chain, dtype=np.int64)
    raw_pts = fg_lps[chain_arr].copy()
    raw_edt = edt_fg[chain_arr].copy()

    # Order posterior mandibular foramen -> anterior mental foramen in intrinsic voxel frame.
    rot_cols = aff[:3, :3] / spacing_xyz[None, :]
    ant_ijk = _snap_axis_vec3(rot_cols.T @ ant_hat)
    d_end_metric = (fg_ijk[chain_arr[0]] - fg_ijk[chain_arr[-1]]) * metric_spacing
    if float(np.dot(d_end_metric, ant_ijk)) > 0.0:
        raw_pts = raw_pts[::-1].copy()
        raw_edt = raw_edt[::-1].copy()
        post_idx, ment_idx = end_b_idx, end_a_idx
    else:
        post_idx, ment_idx = end_a_idx, end_b_idx

    # Center endpoints transversely on their terminal cap slabs (preserves total length).
    d_from_post_m = (
        d_from_a
        if post_idx == end_a_idx
        else dijkstra(g_euclid, directed=False, indices=post_idx, return_predecessors=False)
    )
    d_from_ment_m = (
        d_from_a
        if ment_idx == end_a_idx
        else dijkstra(g_euclid, directed=False, indices=ment_idx, return_predecessors=False)
    )
    d_from_post = d_from_post_m * metric_scale
    d_from_ment = d_from_ment_m * metric_scale
    r_interior_med = float(np.median(raw_edt))
    post_center, post_axis = _center_cap_endpoint(
        raw_pts, raw_edt, fg_lps, d_from_post, r_interior_med, sp_max, is_start=True
    )
    ment_center, ment_axis = _center_cap_endpoint(
        raw_pts, raw_edt, fg_lps, d_from_ment, r_interior_med, sp_max, is_start=False
    )
    post_snapped = _snap_cap_endpoint_in_mask(
        post_center, post_axis, inv_aff, sub_pad, edt_sub, offset_kji, sp_max
    )
    if post_snapped is not None:
        raw_pts[0] = post_snapped
        _straighten_cap_lead(raw_pts, raw_edt, r_interior_med, inv_aff, sub_pad, edt_sub, offset_kji, is_start=True)
    ment_snapped = _snap_cap_endpoint_in_mask(
        ment_center, ment_axis, inv_aff, sub_pad, edt_sub, offset_kji, sp_max
    )
    if ment_snapped is not None:
        raw_pts[-1] = ment_snapped
        _straighten_cap_lead(raw_pts, raw_edt, r_interior_med, inv_aff, sub_pad, edt_sub, offset_kji, is_start=False)

    pts_out, arc_out, pts_dense, arc_dense = _cubic_smooth_in_mask(
        raw_pts,
        raw_edt,
        inv_aff,
        sub_pad,
        edt_sub,
        offset_kji,
        spacing_xyz,
        step_mm,
        smooth_sigma_mm,
    )

    edt_samples = _sample_edt_at_lps(pts_out, inv_aff, edt_sub, offset_kji)
    rad_floor = 0.5 * sp_min
    radii_arr = np.maximum(edt_samples - 0.5 * sp_max, rad_floor)

    loop_len, loop_present, apex_lps, exit_tan, used_affine_fallback = _detect_anterior_loop(
        pts_dense,
        arc_dense,
        up_hat=up_hat,
        ant_hat=ant_hat,
        anterior_dir_explicit=ant_explicit,
        threshold_mm=anterior_loop_threshold_mm,
    )

    canal_warnings: List[str] = []
    if used_affine_fallback:
        canal_warnings.append(
            "Không đủ đoạn thân ngang trước lỗ cằm; đã dùng hướng trước theo affine, cần bác sĩ duyệt."
        )
    if loop_present:
        canal_warnings.append(
            f"Quai trước lỗ cằm {loop_len:.1f} mm, cảnh báo All-on-4 implant nghiêng sau; cần bác sĩ duyệt CBCT."
        )
    if float(np.median(radii_arr)) < BSR_OBSERVED_CANAL_RADIUS_MM - _BOUNDARY_EPS_MM:
        canal_warnings.append(
            "Bán kính EDT thấp hơn mức tham khảo quan sát BSR 1.25 mm; cần bác sĩ kiểm tra độ dày ống."
        )

    res = IANCanalResult(
        side="midline",
        component_id=int(comp_id),
        voxel_count=int(voxel_count),
        centerline_lps=tuple(_tuple3(p) for p in pts_out),
        radii_mm=tuple(_clean_float(r) for r in radii_arr),
        arc_length_mm=tuple(_clean_float(s) for s in arc_out),
        total_length_mm=_clean_float(float(arc_out[-1])),
        posterior_foramen_lps=_tuple3(pts_out[0]),
        mental_foramen_lps=_tuple3(pts_out[-1]),
        mental_foramen_exit_tangent_lps=exit_tan,
        anterior_loop_apex_lps=apex_lps,
        anterior_loop_length_mm=_clean_float(loop_len),
        anterior_loop_present=bool(loop_present),
        warnings=tuple(canal_warnings),
    )
    return res, centroid_lps


def extract_ian_canals_from_mask(
    ian_mask: np.ndarray,
    affine_lps: np.ndarray,
    mandible_mask: Optional[np.ndarray] = None,
    occlusal_up_lps: Optional[Sequence[float]] = None,
    *,
    step_mm: float = IAN_STEP_MM,
    min_voxels: int = 20,
    anterior_loop_threshold_mm: Optional[float] = None,
    anterior_dir_lps: Optional[Sequence[float]] = None,
    right_to_left_lps: Optional[Sequence[float]] = None,
    smooth_sigma_mm: Optional[float] = None,
    max_bbox_voxels: int = 4_000_000,
) -> IANExtractionReport:
    """Extract bilateral IAN mandibular canal centerlines and mental-foramen anterior loops.

    BP!140dcf9a0 uses proprietary models. Here EDT/Dijkstra consumes the
    available segmentation. Detection resolution is a geometric draft hint.
    Measured-loop reference only, LIT_THRESHOLDS #1b, DOI 10.1902/jop.2006.060197
    and 10.1111/j.1600-0501.2011.02261.x. No automated clinical clearance.

    Parameters:
        ian_mask: 3D binary or non-negative integer mask ``[k, j, i]`` (or ``LabelMap``).
        affine_lps: Right-handed orthogonal ``4x4`` voxel ``(i, j, k)`` -> ``CBCT_LPS`` (mm).
        mandible_mask: Optional matching 3D mandible mask used to anchor midsagittal side assignment.
        occlusal_up_lps: Optional superior/occlusal unit vector in ``CBCT_LPS``
            (default: normalized affine ``+k`` column; no world-axis fallback).
        step_mm: Uniform arc-length resampling interval in mm (default ``1.0``).
        min_voxels: Minimum foreground voxel count to retain a canal component (default ``20``).
        anterior_loop_threshold_mm: Geometric detection resolution (largest voxel spacing by default).
        anterior_dir_lps: Optional explicit patient-anterior unit vector in ``CBCT_LPS``.
        right_to_left_lps: Optional explicit patient-right-to-left unit vector in ``CBCT_LPS``.
        smooth_sigma_mm: Optional smoothing window scale in mm.
        max_bbox_voxels: Safety ceiling on per-component cropped bounding-box voxel count.
    """
    aff, inv_aff, spacing_xyz = _validate_affine_lps(affine_lps, "affine_lps")
    step = _validate_positive_float(step_mm, "step_mm")
    min_vox = _validate_positive_int(min_voxels, "min_voxels")
    loop_thr = _validate_positive_float(
        float(spacing_xyz.max()) if anterior_loop_threshold_mm is None else anterior_loop_threshold_mm,
        "anterior_loop_threshold_mm", allow_zero=True
    )
    sigma_opt = (
        None if smooth_sigma_mm is None else _validate_positive_float(smooth_sigma_mm, "smooth_sigma_mm")
    )
    max_bb = _validate_positive_int(max_bbox_voxels, "max_bbox_voxels")

    bool_ian, int_ian = _unpack_mask_3d(
        ian_mask, aff, "ian_mask", allow_empty=False, preserve_int_labels=True
    )

    mandible_centroid: Optional[np.ndarray] = None
    if mandible_mask is not None:
        bool_mand, _ = _unpack_mask_3d(mandible_mask, aff, "mandible_mask", allow_empty=False)
        if bool_mand.shape != bool_ian.shape:
            raise AnatomyExtractionError(
                f"mandible_mask: shape {bool_mand.shape} khác ian_mask {bool_ian.shape}"
            )
        mk, mj, mi = np.nonzero(bool_mand)
        mand_ijk = np.column_stack((mi, mj, mk)).astype(np.float64)
        mandible_centroid = np.mean(_ijk_to_lps(mand_ijk, aff), axis=0)

    ant_explicit = (
        None if anterior_dir_lps is None else _validate_unit_vec3(anterior_dir_lps, "anterior_dir_lps")
    )
    up_hat, ant_hat, left_hat = _resolve_anatomical_axes(
        aff, occlusal_up_lps, anterior_dir_lps, right_to_left_lps
    )

    raw_components, _, merged_multilabel_fallback = _label_canal_components(bool_ian, int_ian)
    kept_components: List[Tuple[int, Tuple[int, int, int, int, int, int, np.ndarray], int]] = []
    rejected_components = 0
    rejected_voxels = 0
    for cid, payload, cnt in raw_components:
        if cnt < min_vox:
            rejected_components += 1
            rejected_voxels += cnt
        else:
            kept_components.append((cid, payload, cnt))

    if not kept_components:
        raise AnatomyExtractionError(
            f"không còn thành phần ống thần kinh nào đạt min_voxels={min_vox} — fail closed"
        )

    extracted: List[Tuple[IANCanalResult, np.ndarray]] = []
    for cid, (gk0, gk1, gj0, gj1, gi0, gi1, comp_sub), cnt in kept_components:
        res, centroid_lps = _extract_single_canal_component(
            cid,
            gk0,
            gk1,
            gj0,
            gj1,
            gi0,
            gi1,
            comp_sub,
            cnt,
            aff,
            inv_aff,
            spacing_xyz,
            up_hat=up_hat,
            ant_hat=ant_hat,
            ant_explicit=ant_explicit,
            step_mm=step,
            anterior_loop_threshold_mm=loop_thr,
            smooth_sigma_mm=sigma_opt,
            max_bbox_voxels=max_bb,
        )
        extracted.append((res, centroid_lps))

    if mandible_centroid is not None:
        midline_lps = mandible_centroid
    elif len(extracted) >= 2:
        # Use midpoint of the two largest components along left_hat.
        top2 = sorted(extracted, key=lambda item: -item[0].voxel_count)[:2]
        midline_lps = 0.5 * (top2[0][1] + top2[1][1])
    else:
        midline_lps = _volume_center_lps(bool_ian.shape, aff)

    final_canals: List[IANCanalResult] = []
    for res, centroid_lps in extracted:
        side = _assign_side(centroid_lps, midline_lps, left_hat)
        final_canals.append(
            IANCanalResult(
                side=side,
                component_id=res.component_id,
                voxel_count=res.voxel_count,
                centerline_lps=res.centerline_lps,
                radii_mm=res.radii_mm,
                arc_length_mm=res.arc_length_mm,
                total_length_mm=res.total_length_mm,
                posterior_foramen_lps=res.posterior_foramen_lps,
                mental_foramen_lps=res.mental_foramen_lps,
                mental_foramen_exit_tangent_lps=res.mental_foramen_exit_tangent_lps,
                anterior_loop_apex_lps=res.anterior_loop_apex_lps,
                anterior_loop_length_mm=res.anterior_loop_length_mm,
                anterior_loop_present=res.anterior_loop_present,
                warnings=res.warnings,
            )
        )

    side_rank = {"right": 0, "left": 1, "midline": 2}
    final_canals.sort(key=lambda c: (side_rank.get(c.side, 3), -c.voxel_count, -c.total_length_mm, c.component_id))

    left_list = [c for c in final_canals if c.side == "left"]
    right_list = [c for c in final_canals if c.side == "right"]
    left_canal = left_list[0] if left_list else None
    right_canal = right_list[0] if right_list else None

    def _max_interior_gap_mm(side_canals: List[IANCanalResult]) -> float:
        """Largest nearest-neighbor gap between fragmented segments on the same side (mm)."""
        if len(side_canals) < 2:
            return 0.0
        # Minimum spanning gap across same-side centerlines using cKDTree (O(N log N), SE(3)-invariant).
        max_edge = 0.0
        best_pts = [np.asarray(c.centerline_lps, dtype=np.float64) for c in side_canals]
        trees = [cKDTree(pts) for pts in best_pts]
        visited = {0}
        while len(visited) < len(best_pts):
            best_d = math.inf
            best_j = -1
            for i_vis in visited:
                tree_i = trees[i_vis]
                for j_cand in range(len(best_pts)):
                    if j_cand in visited:
                        continue
                    dists, _ = tree_i.query(best_pts[j_cand], k=1)
                    d_ij = float(np.min(dists))
                    if d_ij < best_d:
                        best_d = d_ij
                        best_j = j_cand
            if best_j < 0 or not math.isfinite(best_d):
                break
            visited.add(best_j)
            if best_d > max_edge:
                max_edge = best_d
        return _clean_float(max_edge)

    left_gap_mm = _max_interior_gap_mm(left_list)
    right_gap_mm = _max_interior_gap_mm(right_list)

    report_warnings: List[str] = []
    if merged_multilabel_fallback:
        report_warnings.append(
            f"Số nhãn số nguyên trong mask ống thần kinh vượt {_MAX_MULTI_LABELS}; đã gộp theo vùng liên thông 26-lân cận, cần bác sĩ kiểm tra."
        )
    if len(left_list) > 1:
        report_warnings.append(
            f"Phát hiện {len(left_list)} mảnh ống thần kinh bên trái; cần bác sĩ kiểm tra gián đoạn."
        )
        if left_gap_mm > OSS_CANAL_GAP_DISQUALIFIES_MM:
            report_warnings.append(
                f"Phát hiện hở {left_gap_mm:.1f} mm giữa các mảnh ống thần kinh bên trái; cần bác sĩ duyệt CBCT."
            )
    if len(right_list) > 1:
        report_warnings.append(
            f"Phát hiện {len(right_list)} mảnh ống thần kinh bên phải; cần bác sĩ kiểm tra gián đoạn."
        )
        if right_gap_mm > OSS_CANAL_GAP_DISQUALIFIES_MM:
            report_warnings.append(
                f"Phát hiện hở {right_gap_mm:.1f} mm giữa các mảnh ống thần kinh bên phải; cần bác sĩ duyệt CBCT."
            )
    for canal in final_canals:
        report_warnings.extend(canal.warnings)

    return IANExtractionReport(
        canals=tuple(final_canals),
        left_canal=left_canal,
        right_canal=right_canal,
        rejected_components=rejected_components,
        rejected_voxels=rejected_voxels,
        voxel_spacing_mm=_tuple3(spacing_xyz),
        step_mm=step,
        anterior_loop_threshold_mm=loop_thr,
        min_voxels=min_vox,
        left_interior_gap_mm=left_gap_mm,
        right_interior_gap_mm=right_gap_mm,
        warnings=tuple(report_warnings),
    )
