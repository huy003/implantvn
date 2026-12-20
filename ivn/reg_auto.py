"""Đề xuất đăng ký IOS -> CBCT TỰ ĐỘNG, không cần bác sĩ đặt cặp mốc (WP A11-16).

Đầu vào: lưới IOS (hệ IOS bất kỳ) và bề mặt răng của CBCT (điểm + pháp tuyến, ``CBCT_LPS`` mm) lấy từ phân đoạn
AI (``seg.npz``; marching cubes/flying edges của VTK ở Slicer hoặc :func:`teeth_surface_from_mask` thuần NumPy).
Đầu ra: MỘT ĐỀ XUẤT tư thế nhãn ``ESTIMATED`` / ``draft_ai`` hoặc ``UNKNOWN`` (fail-closed); KHÔNG BAO GIỜ
``passed``/``approved``. Duyệt Bước 4 vẫn đi qua cổng ``ivn.reg`` / ``ReviewGraph`` (bác sĩ đặt mốc kiểm định).

Luồng (nguồn từng bước, chi tiết đối chiếu ở ``docs/knowledge/K25.md``):

1. Khởi tạo thô, hai nhánh chạy song song rồi hợp ứng viên:
   * ``"bsr_triplet"``: khớp bộ ba BSR (``ivn.reg_init_triplet``, ``bsr_d2_perm``: |d2A-d2B| < tol^2, mọi hoán vị
     đỉnh, góc pháp tuyến <= 45 độ; ``BlueSkyPlan.exe!0x140b888c0/0x141a2cf60``, L3) — tái hiện BSR.
   * ``"pca_yaw"``: trục chính của hai đám điểm + quét MỌI phép xoay (3 trục pháp x 2 chiều x yaw theo bước độ)
     + chấm điểm trimmed chamfer. Gần AREG (``SlicerAutomatedDentalTools@ceebe4e:AREG_IOSCBCT``: chỉ khớp theo
     landmark rồi ICP; ý tưởng "đăng ký trên thân răng, gingiva không có đối ứng" ở ``_crown_points``) nhưng AREG
     KHÔNG có khởi tạo tự động nên phần quét xoay là của ImplantVN, được đo benchmark.
2. Tinh chỉnh: ICP point-to-plane IRLS đa mức 4/2/1 mm, thử cả hai dấu pháp tuyến (``ivn.reg._icp_single_sign`` —
   BSR CPlanePlaneICP 2 chiều + AREG ``MIN_NORMAL_AGREEMENT`` 0.5). Lọc ngoại lai là cắt ngưỡng theo bán kính + Tukey
   (IOS ~60% là nướu mà CBCT không có đối ứng, nên điểm xa tự bị loại: trimmed ICP).
3. Số đo: RMS và fitness theo định nghĩa cổng ``ivn.reg`` (bán kính 1 mm), overlap trên vùng IOS có đối ứng, độ phủ
   mặt răng CBCT, độ ổn định (nhiễu loạn tư thế rồi ICP lại; cùng ``StabilityConfig``), mơ hồ (ứng viên khác xa có
   điểm gần ngang) và kiểm tra gương.
4. ``UNKNOWN`` khi: dưới ngưỡng RMS/fitness/overlap/độ phủ, mơ hồ, nghi gương, hoặc không ổn định.

Mọi ngưỡng là THAM SỐ MỞ do caller đưa (``AutoRegConfig`` + ``RegistrationConfig`` + ``StabilityConfig``), không đặt
mặc định lâm sàng trong code. 100% nghiên cứu, không dùng điều trị.
"""
from __future__ import annotations

import math
import time
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from itertools import combinations, islice, permutations
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from . import reg, reg_init_triplet
from .reg import RegistrationConfig, RegistrationError
from .reg_stability import StabilityConfig, _validate_stability_config
from .frames import assert_rigid

STATUS_ESTIMATED = "ESTIMATED"
STATUS_UNKNOWN = "UNKNOWN"
REVIEW_STATUS = "draft_ai"


class AutoRegError(RegistrationError):
    """Đầu vào không hợp lệ (fail-closed)."""


@dataclass(frozen=True)
class AutoRegConfig:
    """Tham số thuật toán đề xuất tự động. TẤT CẢ bắt buộc (không mặc định lâm sàng).

    Không phải ngưỡng lâm sàng của cổng duyệt: ngưỡng RMS/fitness/ổn định lấy từ ``RegistrationConfig``/``StabilityConfig``.
    """

    coarse_ios_points: int            # số điểm IOS cho bước thô
    coarse_target_points: int         # số điểm đích cho bước thô
    yaw_step_deg: float               # bước quét xoay quanh trục pháp (độ)
    coarse_trim_fraction: float       # phần điểm IOS tốt nhất dùng chấm điểm thô (nướu bị loại)
    n_stage_b: int                    # số ứng viên giữ sau chấm điểm thô (vào ICP ngắn)
    n_stage_c: int                    # số ứng viên vào ICP đầy đủ
    final_ios_points: int             # số điểm IOS cho ICP đầy đủ / số đo
    roi_margin_mm: float              # điểm IOS cách răng CBCT <= giá trị này tính là "có đối ứng" (overlap)
    min_overlap_fraction: float       # overlap tối thiểu (phần IOS nằm trong vùng đối ứng)
    min_target_coverage: float        # độ phủ mặt răng CBCT tối thiểu bởi IOS (trong vùng thân răng)
    ambiguity_score_ratio: float      # ứng viên khác xa có điểm >= tỉ lệ * hạng 1 -> mơ hồ
    distinct_angle_deg: float         # hai tư thế khác nhau khi lệch xoay >= giá trị này...
    distinct_shift_mm: float          # ...hoặc lệch dịch (RMS dời điểm IOS) >= giá trị này
    mirror_score_ratio: float         # IOS phản chiếu đạt >= tỉ lệ * hạng 1 -> nghi gương/đối xứng
    use_bsr_triplet: bool             # chạy nhánh khớp bộ ba BSR
    use_pca_yaw: bool                 # chạy nhánh quét PCA+yaw
    check_mirror: bool                # chạy kiểm gương
    seed: int


@dataclass(frozen=True)
class AutoRegProposal:
    """Đề xuất tư thế (không phải kết quả đã duyệt)."""

    status: str                                  # ESTIMATED | UNKNOWN
    review_status: str                           # luôn "draft_ai"
    transform_ios_to_cbct: Optional[np.ndarray]  # 4x4 hoặc None khi UNKNOWN
    best_candidate: Optional[np.ndarray]         # tư thế tốt nhất kể cả khi UNKNOWN (để chẩn đoán, KHÔNG áp dụng)
    reasons: Tuple[str, ...]
    metrics: Dict[str, Any]
    seconds: Dict[str, float]
    method: str
    notes: Tuple[str, ...] = ()
    frame: str = "CBCT_LPS"


@dataclass(frozen=True)
class DualScanMarkerProposal:
    """Đề xuất đăng ký Dual-Scan (tâm hạt cản quang hàm giả -> CBCT_LPS) cho hàm mất răng toàn bộ.

    Luôn mang nhãn ``ESTIMATED`` / ``draft_ai`` (hoặc ``UNKNOWN`` fail-closed khi suy biến/mơ hồ),
    yêu cầu bác sĩ xác nhận trước khi duyệt Bước 4.
    """

    status: str                                      # ESTIMATED | UNKNOWN
    review_status: str                               # luôn "draft_ai"
    transform_denture_to_cbct: Optional[np.ndarray]  # 4x4 SE(3) hoặc None khi UNKNOWN
    best_candidate: Optional[np.ndarray]             # tư thế 4x4 chẩn đoán, KHÔNG dùng lâm sàng khi UNKNOWN
    matched_cbct_indices: Tuple[int, ...]
    matched_denture_indices: Tuple[int, ...]
    rms_mm: Optional[float]
    max_error_mm: Optional[float]
    reasons: Tuple[str, ...]
    metrics: Dict[str, Any]
    seconds: Dict[str, float]
    method: str = "dual_scan_markers"
    requires_doctor_confirmation: bool = True
    frame: str = "CBCT_LPS"

    @property
    def transform_ios_to_cbct(self) -> Optional[np.ndarray]:
        """Bí danh tương thích ngược với AutoRegProposal / RegistrationResult."""
        return self.transform_denture_to_cbct


# ---------------------------------------------------------------------------
# Bề mặt răng từ nhãn phân đoạn (thuần NumPy/SciPy; ở Slicer dùng flying edges nếu cần lưới)
# ---------------------------------------------------------------------------

def _materialize_iterators(obj: Any) -> Any:
    """Hiện thực hóa một lượt mọi Iterator/generator đơn lẻ hoặc lồng nhau để không tiêu thụ phá hủy khi dùng lại."""
    if isinstance(obj, (np.ndarray, str, bytes, bytearray)) or not isinstance(obj, Iterable):
        return obj
    if isinstance(obj, Mapping):
        return obj
    if isinstance(obj, Iterator):
        return [_materialize_iterators(x) for x in obj]
    items = list(obj)
    if any(isinstance(x, Iterable) and not isinstance(x, (np.ndarray, str, bytes, bytearray, Mapping)) for x in items):
        return [_materialize_iterators(x) for x in items]
    return obj


def _contains_bool(obj: Any) -> bool:
    """Đệ quy phát hiện phần tử kiểu bool trong mọi Iterable (list, tuple, deque, UserList, generator, ndarray...)."""
    if isinstance(obj, (bool, np.bool_)):
        return True
    if isinstance(obj, np.ndarray):
        if obj.dtype == bool:
            return True
        if obj.dtype == object:
            return any(_contains_bool(x) for x in obj.flat)
        return False
    if isinstance(obj, (str, bytes, bytearray)):
        return False
    if isinstance(obj, Mapping):
        return any(_contains_bool(k) or _contains_bool(v) for k, v in obj.items())
    if isinstance(obj, Iterable):
        return any(_contains_bool(x) for x in obj)
    return False


def _aff(affine_lps: Any) -> np.ndarray:
    if isinstance(affine_lps, np.ndarray):
        if affine_lps.dtype == bool:
            raise AutoRegError("affine IJK->LPS không được chứa phần tử kiểu bool")
        if affine_lps.dtype == object:
            if affine_lps.shape != (4, 4):
                raise AutoRegError("affine IJK->LPS phải là 4x4 hữu hạn")
            rows_num: List[List[float]] = []
            for row in affine_lps:
                row_vals: List[float] = []
                for val in row:
                    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.integer, np.floating)):
                        raise AutoRegError("affine IJK->LPS phải là ma trận số thực 4x4 (không chấp nhận bool)")
                    row_vals.append(float(val))
                rows_num.append(row_vals)
            a = np.asarray(rows_num, dtype=np.float64)
        else:
            if affine_lps.dtype.kind not in "iuf":
                raise AutoRegError("affine IJK->LPS phải là ma trận số thực 4x4")
            a = np.asarray(affine_lps, dtype=np.float64)
    else:
        if isinstance(affine_lps, (str, bytes, bytearray, dict, set)) or not isinstance(affine_lps, Iterable):
            raise AutoRegError("affine IJK->LPS phải là ma trận số thực 4x4")
        raw_rows = list(affine_lps)
        if len(raw_rows) != 4:
            raise AutoRegError("affine IJK->LPS phải là 4x4 hữu hạn")
        parsed_rows: List[List[float]] = []
        for row in raw_rows:
            if isinstance(row, (str, bytes, bytearray, dict, set)) or not isinstance(row, Iterable):
                raise AutoRegError("affine IJK->LPS phải là ma trận số thực 4x4")
            cols = list(row)
            if len(cols) != 4:
                raise AutoRegError("affine IJK->LPS phải là 4x4 hữu hạn")
            parsed_cols: List[float] = []
            for val in cols:
                if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.integer, np.floating)):
                    raise AutoRegError("affine IJK->LPS phải là ma trận số thực 4x4 (không chấp nhận bool)")
                parsed_cols.append(float(val))
            parsed_rows.append(parsed_cols)
        a = np.asarray(parsed_rows, dtype=np.float64)
    if a.shape != (4, 4) or not np.all(np.isfinite(a)):
        raise AutoRegError("affine IJK->LPS phải là 4x4 hữu hạn")
    if not np.allclose(a[3], [0.0, 0.0, 0.0, 1.0], atol=1e-9, rtol=0.0):
        raise AutoRegError("affine IJK->LPS phải có hàng đồng nhất cuối [0, 0, 0, 1]")
    lin = a[:3, :3]
    det = float(np.linalg.det(lin))
    if not math.isfinite(det) or det <= 1e-12:
        raise AutoRegError(f"affine IJK->LPS suy biến hoặc phản chiếu gương (det={det:.6g} <= 0)")
    sv = np.linalg.svd(lin, compute_uv=False)
    if sv[-1] <= 1e-9 * max(float(sv[0]), 1.0):
        raise AutoRegError("affine IJK->LPS suy biến (không khả nghịch)")
    return a


def _extract_iso_crossings(
    field_: np.ndarray,
    level: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Trích các điểm giao mặt đẳng trị ``level`` dọc 3 trục lưới và gradient chỉ số ``(gi, gj, gk)``.

    Dùng đạo hàm dọc trực tiếp trên cạnh cắt ``b - a`` (không bị triệt tiêu đối xứng trên bản mỏng 1 lát)
    và nội suy tuyến tính 2 thành phần đạo hàm ngang. Trả ``(kji_local, g_ijk)``.
    """
    gk, gj, gi = np.gradient(field_)
    coords_list: List[np.ndarray] = []
    grad_list: List[np.ndarray] = []

    # Trục k (axis 0)
    a0, b0 = field_[:-1, :, :], field_[1:, :, :]
    c0 = (a0 >= level) != (b0 >= level)
    if c0.any():
        kk, jj, ii = np.nonzero(c0)
        av = a0[kk, jj, ii].astype(np.float64)
        bv = b0[kk, jj, ii].astype(np.float64)
        t = (level - av) / (bv - av)
        coords_list.append(np.column_stack((kk + t, jj.astype(np.float64), ii.astype(np.float64))))
        gi_c = (1.0 - t) * gi[kk, jj, ii] + t * gi[kk + 1, jj, ii]
        gj_c = (1.0 - t) * gj[kk, jj, ii] + t * gj[kk + 1, jj, ii]
        grad_list.append(np.column_stack((gi_c, gj_c, bv - av)))

    # Trục j (axis 1)
    a1, b1 = field_[:, :-1, :], field_[:, 1:, :]
    c1 = (a1 >= level) != (b1 >= level)
    if c1.any():
        kk, jj, ii = np.nonzero(c1)
        av = a1[kk, jj, ii].astype(np.float64)
        bv = b1[kk, jj, ii].astype(np.float64)
        t = (level - av) / (bv - av)
        coords_list.append(np.column_stack((kk.astype(np.float64), jj + t, ii.astype(np.float64))))
        gi_c = (1.0 - t) * gi[kk, jj, ii] + t * gi[kk, jj + 1, ii]
        gk_c = (1.0 - t) * gk[kk, jj, ii] + t * gk[kk, jj + 1, ii]
        grad_list.append(np.column_stack((gi_c, bv - av, gk_c)))

    # Trục i (axis 2)
    a2, b2 = field_[:, :, :-1], field_[:, :, 1:]
    c2 = (a2 >= level) != (b2 >= level)
    if c2.any():
        kk, jj, ii = np.nonzero(c2)
        av = a2[kk, jj, ii].astype(np.float64)
        bv = b2[kk, jj, ii].astype(np.float64)
        t = (level - av) / (bv - av)
        coords_list.append(np.column_stack((kk.astype(np.float64), jj.astype(np.float64), ii + t)))
        gj_c = (1.0 - t) * gj[kk, jj, ii] + t * gj[kk, jj, ii + 1]
        gk_c = (1.0 - t) * gk[kk, jj, ii] + t * gk[kk, jj, ii + 1]
        grad_list.append(np.column_stack((bv - av, gj_c, gk_c)))

    if not coords_list:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64)
    return np.vstack(coords_list), np.vstack(grad_list)


_CROWN_ARCH_AXIS_MIN_RET = 0.85
_CROWN_ARCH_MINOR_AXIS_MIN_RET = 0.85
_CROWN_FOOTPRINT_MIN_RET = 0.85
_CROWN_PCA_FOOTPRINT_MIN_RET = 0.88
_CROWN_PCA_PROX_RADIUS_MM = 4.0
_CROWN_PCA_PROX_MIN_RET = 0.90
_CROWN_PCA_EXTENT_MIN_RET = 0.90
_CROWN_PCA_MAX_CENTROID_SHIFT = 0.18


def _sample_dilated_mask(bone: np.ndarray, structure: np.ndarray, kji: np.ndarray) -> np.ndarray:
    """Evaluate dilation only at the eight clamped corners read by linear interpolation."""
    limit = np.asarray(bone.shape) - 1
    base = np.floor(kji).astype(np.intp)
    # At integer coordinates the upper corner has exactly zero weight.
    low, high = np.clip(base, 0, limit), np.clip(np.ceil(kji).astype(np.intp), 0, limit)
    needed = np.zeros(bone.shape, dtype=bool)
    for k in (low[:, 0], high[:, 0]):
        for j in (low[:, 1], high[:, 1]):
            for i in (low[:, 2], high[:, 2]):
                needed[k, j, i] = True

    # One iteration: only the OUTPUT is masked. Each slab still reads every
    # source voxel in the original (possibly sheared) footprint, including
    # the halo across slab boundaries. The global border stays zero.
    # Drop empty outer planes in symmetric pairs before SciPy constructs
    # its border offsets. The center (origin) and all active offsets remain.
    center = np.asarray(structure.shape) // 2
    radius = np.abs(np.argwhere(structure) - center).max(axis=0)
    structure = structure[tuple(slice(c - r, c + r + 1) for c, r in zip(center, radius))]
    halo = int(radius[0])
    depth = len(bone)
    slabs = min(reg._reg_workers(), 4, max(1, depth // max(2 * halo, 1)))
    dilated = np.empty_like(needed)

    def dilate(s):
        start, stop = s * depth // slabs, (s + 1) * depth // slabs
        lo, hi = max(0, start - halo), min(depth, stop + halo)
        mask = np.zeros_like(needed[lo:hi])
        mask[start - lo:stop - lo] = needed[start:stop]
        block = ndimage.binary_dilation(bone[lo:hi], structure=structure, mask=mask)
        dilated[start:stop] = block[start - lo:stop - lo]

    reg._ordered_map(dilate, range(slabs))
    return ndimage.map_coordinates(dilated, kji.T, order=1, mode="nearest", output=np.float32)


def _unique_cells(key: np.ndarray, **kwargs):
    """Lexicographic integer rows as scalar keys, preserving first indices and tie order."""
    # ravel_multi_index rejects extents whose product exceeds np.intp.
    # Fall back to the row comparison for very sparse or extreme grids.
    try:
        sizes = tuple(int(v) + 1 for v in key.max(axis=0))
        flat = np.ravel_multi_index(key.T, sizes)
    except (ValueError, OverflowError):
        return np.unique(key, axis=0, **kwargs)
    return np.unique(flat, **kwargs)


def _filter_exposed_crown_mask(
    kji_sel: np.ndarray,
    pts_int_sel: np.ndarray,
    bone_mask: np.ndarray,
    gram: np.ndarray,
    bone_clearance_mm: float,
) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
    """Lọc điểm bề mặt thân răng lộ ngoài xương ổ trong hệ metric nội tại ``gram = A^T A`` (bất biến tuyệt đối SE(3)).

    Chỉ giữ các điểm giao bề mặt răng không chạm vùng giãn nở vật lý ``bone_clearance_mm`` của ``bone_mask`` và kiểm
    tra bảo toàn chu vi cung hàm để không làm co mẫu số độ phủ toàn cung (cổng ``V2-57 R-1``).
    """
    n_full = len(kji_sel)
    if not bone_mask.any() or n_full < 100:
        return None, {
            "n_full_points": int(n_full),
            "exposed_crown_filtered": False,
            "exposed_crown_reason": "empty_bone_mask",
        }
    gram_inv = np.linalg.inv(gram)
    r_eff = float(bone_clearance_mm) * (1.0 + 1e-6)
    rad_ijk = np.maximum(np.ceil(r_eff * np.sqrt(np.maximum(np.diag(gram_inv), 0.0))).astype(int), 1)
    ri, rj, rk = int(rad_ijk[0]), int(rad_ijk[1]), int(rad_ijk[2])
    pad_kji = np.array([rk + 2, rj + 2, ri + 2], dtype=int)
    lo_b = np.maximum(np.floor(kji_sel.min(axis=0)).astype(int) - pad_kji, 0)
    hi_b = np.minimum(np.ceil(kji_sel.max(axis=0)).astype(int) + pad_kji + 1, np.array(bone_mask.shape, dtype=int))
    b_sub = bone_mask[lo_b[0]:hi_b[0], lo_b[1]:hi_b[1], lo_b[2]:hi_b[2]]
    if not b_sub.any():
        return None, {
            "n_full_points": int(n_full),
            "exposed_crown_filtered": False,
            "exposed_crown_reason": "no_bone_near_teeth",
        }
    dk, dj, di = np.ogrid[-rk:rk + 1, -rj:rj + 1, -ri:ri + 1]
    d_mm2 = (
        gram[0, 0] * (di * di)
        + gram[1, 1] * (dj * dj)
        + gram[2, 2] * (dk * dk)
        + 2.0 * gram[0, 1] * (di * dj)
        + 2.0 * gram[0, 2] * (di * dk)
        + 2.0 * gram[1, 2] * (dj * dk)
    )
    struct_kji = d_mm2 <= (r_eff * r_eff)
    kji_local = kji_sel - lo_b.astype(np.float64)
    occ = _sample_dilated_mask(b_sub, struct_kji, kji_local)
    keep = occ <= 0.1
    n_keep = int(keep.sum())
    min_pts = max(100, int(0.10 * n_full))
    if n_keep < min_pts:
        return None, {
            "n_full_points": int(n_full),
            "exposed_crown_filtered": False,
            "exposed_crown_reason": "insufficient_exposed_points",
            "n_exposed_candidate": n_keep,
        }
    if n_keep == n_full:
        return None, {
            "n_full_points": int(n_full),
            "exposed_crown_filtered": False,
            "exposed_crown_reason": "all_points_exposed",
        }

    # Bảo toàn chu vi/hình học cung hàm đa lớp (bất biến tuyệt đối SE(3), hệ metric nội tại Cholesky):
    # kiểm cả hai trục chính cung hàm, cả footprint trực giao e_occ lẫn mặt phẳng PCA nội tại vt_int[:2]
    # (kháng lệch hướng e_occ khi mặt nạ xương xấu ăn cục bộ ~20% cung), độ phủ lân cận 2D và độ ổn định
    # bán kính/tâm cung để không bao giờ làm co mẫu số độ phủ R-1.
    c_int, vt_int = _canonical_pca_frame(pts_int_sel)
    s_arch = (pts_int_sel - c_int) @ vt_int[0]
    arch_bins = np.floor((s_arch - float(s_arch.min())) / 6.0 + 0.137921).astype(np.int64)
    arch_axis_ret = float(len(np.unique(arch_bins[keep]))) / float(max(len(np.unique(arch_bins)), 1))

    s_minor = (pts_int_sel - c_int) @ vt_int[1]
    minor_bins = np.floor((s_minor - float(s_minor.min())) / 6.0 + 0.137921).astype(np.int64)
    arch_minor_axis_ret = float(len(np.unique(minor_bins[keep]))) / float(max(len(np.unique(minor_bins)), 1))

    u_occ = pts_int_sel[keep].mean(axis=0) - pts_int_sel[~keep].mean(axis=0)
    u_norm = float(np.linalg.norm(u_occ))
    if u_norm > 1e-6:
        e_occ = u_occ / u_norm
        v_ref = vt_int[int(np.argmin(np.abs(vt_int @ e_occ)))]
        b1 = v_ref - float(np.dot(v_ref, e_occ)) * e_occ
        b1 /= max(float(np.linalg.norm(b1)), 1e-30)
        b2 = np.cross(e_occ, b1)
        b2 /= max(float(np.linalg.norm(b2)), 1e-30)
        basis_2d = np.stack((b1, b2))
    else:
        basis_2d = vt_int[:2]
    uv = (pts_int_sel - c_int) @ basis_2d.T
    uv_bins = np.floor((uv - uv.min(axis=0)) / 6.0 + 0.137921).astype(np.int64)
    footprint_ret = float(len(_unique_cells(uv_bins[keep]))) / float(max(len(_unique_cells(uv_bins)), 1))

    uv_pca = (pts_int_sel - c_int) @ vt_int[:2].T
    pca_bins = np.floor((uv_pca - uv_pca.min(axis=0)) / 6.0 + 0.137921).astype(np.int64)
    pca_footprint_ret = float(len(_unique_cells(pca_bins[keep]))) / float(max(len(_unique_cells(pca_bins)), 1))
    d_pca_2d = reg._kd_query(cKDTree(uv_pca[keep]), uv_pca, workers=reg._reg_workers())[0]
    pca_proximity_ret = float((d_pca_2d <= _CROWN_PCA_PROX_RADIUS_MM).mean())
    uv_mean_all = uv_pca.mean(axis=0)
    uv_mean_keep = uv_pca[keep].mean(axis=0)
    r_pca_all = float(np.sqrt(np.mean(np.sum((uv_pca - uv_mean_all) ** 2, axis=1))))
    if r_pca_all > 1e-9:
        r_pca_keep = float(np.sqrt(np.mean(np.sum((uv_pca[keep] - uv_mean_keep) ** 2, axis=1))))
        pca_extent_ret = r_pca_keep / r_pca_all
        pca_centroid_shift = float(np.linalg.norm(uv_mean_keep - uv_mean_all)) / r_pca_all
    else:
        pca_extent_ret = 0.0
        pca_centroid_shift = 1.0

    retention_diag: Dict[str, Any] = {
        "arch_axis_retention": arch_axis_ret,
        "arch_minor_axis_retention": arch_minor_axis_ret,
        "arch_footprint_retention": footprint_ret,
        "arch_pca_footprint_retention": pca_footprint_ret,
        "arch_pca_proximity_retention": pca_proximity_ret,
        "arch_pca_extent_retention": pca_extent_ret,
        "arch_pca_centroid_shift": pca_centroid_shift,
    }
    if (
        arch_axis_ret < _CROWN_ARCH_AXIS_MIN_RET
        or arch_minor_axis_ret < _CROWN_ARCH_MINOR_AXIS_MIN_RET
        or footprint_ret < _CROWN_FOOTPRINT_MIN_RET
        or pca_footprint_ret < _CROWN_PCA_FOOTPRINT_MIN_RET
        or pca_proximity_ret < _CROWN_PCA_PROX_MIN_RET
        or pca_extent_ret < _CROWN_PCA_EXTENT_MIN_RET
        or pca_centroid_shift > _CROWN_PCA_MAX_CENTROID_SHIFT
    ):
        return None, {
            "n_full_points": int(n_full),
            "exposed_crown_filtered": False,
            "exposed_crown_reason": "arch_perimeter_truncated",
            **retention_diag,
        }
    return keep, {
        "n_full_points": int(n_full),
        "exposed_crown_filtered": True,
        "bone_clearance_mm": float(bone_clearance_mm),
        **retention_diag,
    }


def teeth_surface_from_mask(
    mask: np.ndarray,
    affine_lps: np.ndarray,
    *,
    min_component_fraction: float,
    smooth_sigma_vox: float,
    cell_mm: float,
    bone_mask: Optional[np.ndarray] = None,
    bone_clearance_mm: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Điểm + pháp tuyến ngoài của bề mặt mặt nạ răng (dưới voxel), trong ``CBCT_LPS`` (mm).

    ``mask`` có dạng ``[k, j, i]`` (cùng quy ước ``Volume``), ``affine_lps`` là IJK->LPS. Chỉ giữ các thành phần liên
    thông có thể tích >= ``min_component_fraction`` * thành phần lớn nhất (loại đảo phân đoạn nhiễu). Làm mượt đẳng
    hướng theo đơn vị mm vật lý (quy đổi từ ``smooth_sigma_vox * min_spacing``), trích mặt đẳng trị 0,5 trực tiếp
    trên cạnh cắt 3 trục (bảo toàn mặt nhai trên bản mỏng 1 lát), và lấy mẫu ``cell_mm`` trong hệ metric nội tại
    (bất biến ``SE(3)``). Khi truyền ``bone_mask`` + ``bone_clearance_mm``, loại bỏ phần bề mặt chân răng chìm trong
    xương ổ mà vẫn giữ trọn vẹn chu vi cung hàm và bất biến ``SE(3)`` tuyệt đối.
    """
    m = np.asarray(mask)
    if m.ndim != 3 or m.dtype != bool:
        raise AutoRegError("mask phải là mảng bool 3D [k, j, i]")
    if not m.any():
        raise AutoRegError("Mặt nạ răng rỗng")
    for nm, v in (("min_component_fraction", min_component_fraction), ("smooth_sigma_vox", smooth_sigma_vox),
                  ("cell_mm", cell_mm)):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or float(v) <= 0:
            raise AutoRegError(f"{nm}: cần số hữu hạn > 0")
    b_arr: Optional[np.ndarray] = None
    if bone_mask is not None:
        b_arr = np.asarray(bone_mask)
        if b_arr.ndim != 3 or b_arr.dtype != bool or b_arr.shape != m.shape:
            raise AutoRegError("bone_mask phải là mảng bool 3D [k, j, i] cùng shape với mask")
        if (
            bone_clearance_mm is None
            or isinstance(bone_clearance_mm, bool)
            or not isinstance(bone_clearance_mm, (int, float))
            or not math.isfinite(float(bone_clearance_mm))
            or float(bone_clearance_mm) <= 0.0
        ):
            raise AutoRegError("bone_clearance_mm: cần số hữu hạn > 0 khi truyền bone_mask")
    elif bone_clearance_mm is not None:
        if (
            isinstance(bone_clearance_mm, bool)
            or not isinstance(bone_clearance_mm, (int, float))
            or not math.isfinite(float(bone_clearance_mm))
            or float(bone_clearance_mm) <= 0.0
        ):
            raise AutoRegError("bone_clearance_mm: cần số hữu hạn > 0")
    aff = _aff(affine_lps)
    lin = aff[:3, :3]
    try:
        lin_inv = np.linalg.inv(lin)
    except np.linalg.LinAlgError as exc:
        raise AutoRegError(f"affine IJK->LPS suy biến: {exc}") from exc
    vox_ijk = np.linalg.norm(lin, axis=0)
    min_sp = float(vox_ijk.min())
    sigma_mm = float(smooth_sigma_vox) * min_sp
    sigma_kji = (sigma_mm / float(vox_ijk[2]), sigma_mm / float(vox_ijk[1]), sigma_mm / float(vox_ijk[0]))
    pad_kji = np.maximum(np.ceil(3.0 * np.asarray(sigma_kji)).astype(int), 2)

    # Only the bounding box is needed. Avoid materializing all voxel triples.
    occupied = [np.flatnonzero(m.any(axis=axes)) for axes in ((1, 2), (0, 2), (0, 1))]
    lo = np.maximum([v[0] for v in occupied] - pad_kji, 0)
    hi = np.minimum([v[-1] for v in occupied] + pad_kji + 1, np.array(m.shape))
    sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    sub = m[sl]
    lab, n = ndimage.label(sub, structure=np.ones((3, 3, 3), dtype=bool))
    sizes = np.bincount(lab.ravel())[1:]
    keep_ids = 1 + np.flatnonzero(sizes >= float(min_component_fraction) * sizes.max())
    sub = np.isin(lab, keep_ids)
    dropped = int(n - len(keep_ids))
    # Đệm 1 lớp False mọi phía để không mất mặt biên khi mặt nạ chạm rìa volume.
    sub_pad = np.pad(sub, 1, mode="constant", constant_values=False)
    origin_kji = lo - 1
    field_ = ndimage.gaussian_filter(sub_pad.astype(np.float32), sigma=sigma_kji, mode="constant", cval=0.0)
    kji_loc, g_idx = _extract_iso_crossings(field_, 0.5)
    if len(kji_loc) == 0:
        # Bản mỏng 1 voxel trên lưới đẳng hướng có cực đại < 0,5 sau làm mượt: trích trực tiếp từ mặt nạ gốc.
        raw_field = sub_pad.astype(np.float32)
        kji_loc, g_idx = _extract_iso_crossings(raw_field, 0.5)
    g_w = g_idx @ lin_inv                                              # = (A^-T g)^T
    norm = np.linalg.norm(g_w, axis=1)
    ok = norm > 1e-6
    if not ok.any():
        raise AutoRegError("Không trích xuất được điểm bề mặt hợp lệ từ mặt nạ răng")
    kji_loc, g_w, norm = kji_loc[ok], g_w[ok], norm[ok]
    n_out = -g_w / norm[:, None]
    kji_world = (kji_loc + origin_kji).astype(np.float64)
    ijk = kji_world[:, ::-1]
    pts = ijk @ lin.T + aff[:3, 3]
    # Lấy mẫu ô theo hệ metric nội tại Cholesky(A^T A) -> bất biến tuyệt đối dưới SE(3).
    gram = lin.T @ lin
    gram = 0.5 * (gram + gram.T)
    try:
        u_chol = np.linalg.cholesky(gram).T
    except np.linalg.LinAlgError as exc:
        raise AutoRegError(f"affine IJK->LPS suy biến: {exc}") from exc
    pts_int = ijk @ u_chol.T
    lo_int = pts_int.min(axis=0)
    cell = np.floor((pts_int - lo_int) / float(cell_mm) + 0.137921).astype(np.int64)
    # Bao gồm hướng bán cầu pháp tuyến nội tại để không gộp mất một mặt của bản mỏng < cell_mm (vẫn bất biến SE(3)).
    u_chol_inv = np.linalg.inv(u_chol)
    g_int = g_idx[ok] @ u_chol_inv
    gn_int = np.linalg.norm(g_int, axis=1)
    n_int = -g_int / np.where(gn_int > 0.0, gn_int, 1.0)[:, None]
    n_bucket = np.where(n_int > 0.35, 1, np.where(n_int < -0.35, -1, 0)).astype(np.int64)
    cell_key = np.hstack((cell, n_bucket + 1))
    _, first = _unique_cells(cell_key, return_index=True)
    first.sort()
    pts_sel = pts[first]
    nrm_sel = n_out[first]
    info: Dict[str, Any] = {
        "n_edge_voxels": int(len(kji_loc)),
        "n_points": int(len(pts_sel)),
        "components_kept": int(len(keep_ids)),
        "components_dropped": dropped,
        "voxels_kept": int(sub.sum()),
        "sigma_mm": float(sigma_mm),
    }
    if b_arr is not None:
        keep_exp, exp_info = _filter_exposed_crown_mask(
            kji_world[first], pts_int[first], b_arr, gram, float(bone_clearance_mm)
        )
        info.update(exp_info)
        if keep_exp is not None:
            pts_sel = pts_sel[keep_exp]
            nrm_sel = nrm_sel[keep_exp]
            info["n_points"] = int(len(pts_sel))
    return pts_sel, nrm_sel, info


# ---------------------------------------------------------------------------
# Tiện ích
# ---------------------------------------------------------------------------

def _validate_cfg(cfg: AutoRegConfig, *, supplied_features: bool = False) -> None:
    ints = ("coarse_ios_points", "coarse_target_points", "n_stage_b", "n_stage_c", "final_ios_points", "seed")
    pos = ("yaw_step_deg", "roi_margin_mm", "distinct_angle_deg", "distinct_shift_mm")
    frac = ("coarse_trim_fraction", "min_overlap_fraction", "min_target_coverage", "ambiguity_score_ratio",
            "mirror_score_ratio")
    for n in ints:
        v = getattr(cfg, n)
        if isinstance(v, bool) or not isinstance(v, int) or v < (0 if n == "seed" else 1):
            raise AutoRegError(f"{n}: cần số nguyên >= 1")
    for n in pos:
        v = getattr(cfg, n)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or float(v) <= 0:
            raise AutoRegError(f"{n}: cần số hữu hạn > 0")
    for n in frac:
        v = getattr(cfg, n)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not (0.0 < float(v) <= 1.0):
            raise AutoRegError(f"{n}: cần số trong (0, 1]")
    if cfg.yaw_step_deg > 45:
        raise AutoRegError("yaw_step_deg phải <= 45")
    for n in ("use_bsr_triplet", "use_pca_yaw", "check_mirror"):
        if not isinstance(getattr(cfg, n), bool):
            raise AutoRegError(f"{n}: cần bool")
    if not (cfg.use_bsr_triplet or cfg.use_pca_yaw or supplied_features):
        raise AutoRegError("Cần bật ít nhất một nhánh khởi tạo")


def _pts_nrm(pts: Any, nrm: Any, name: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Xác thực (pts, nrm); giữ NGUYÊN toàn bộ điểm đích và trả thêm mặt nạ pháp tuyến hợp lệ.

    Các điểm thiếu hướng (||n|| <= 1e-9) được đặt pháp tuyến [0, 0, 0] và KHÔNG bị xóa khỏi mẫu số QC
    để tránh phóng đại độ phủ ``target_coverage``.
    """
    if isinstance(pts, (str, bytes, bytearray, Mapping, set, frozenset)) or isinstance(
        nrm, (str, bytes, bytearray, Mapping, set, frozenset)
    ):
        raise AutoRegError(f"{name}: cần điểm/pháp tuyến dạng mảng số thực (N>=100, 3)")
    pts = _materialize_iterators(pts)
    nrm = _materialize_iterators(nrm)
    if _contains_bool(pts) or _contains_bool(nrm):
        raise AutoRegError(f"{name}: không được chứa phần tử kiểu bool")
    try:
        p = np.asarray(pts, dtype=np.float64)
        n = np.asarray(nrm, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise AutoRegError(f"{name}: cần điểm/pháp tuyến số thực (N>=100, 3) cùng shape") from exc
    if p.ndim != 2 or p.shape[1] != 3 or n.shape != p.shape or len(p) < 100:
        raise AutoRegError(f"{name}: cần điểm/pháp tuyến (N>=100, 3) cùng shape")
    if not (np.all(np.isfinite(p)) and np.all(np.isfinite(n))):
        raise AutoRegError(f"{name}: chứa NaN/Inf")
    ln = np.linalg.norm(n, axis=1)
    ok = ln > 1e-9
    if int(ok.sum()) < 100 or not np.isfinite(ln).all():
        raise AutoRegError(f"{name}: insufficient valid normals")
    n_unit = np.zeros_like(n, dtype=np.float64)
    n_unit[ok] = n[ok] / ln[ok, None]
    return p, n_unit, ok


def _orient_axis_invariant_status(q: np.ndarray, axis: np.ndarray, r2: np.ndarray) -> Tuple[np.ndarray, bool]:
    """Khử dấu trục đơn vị theo tiêu chí bất biến SE(3)/tỉ lệ/hoán vị; trả ``(axis, uniquely_oriented)``."""
    ax = np.asarray(axis, dtype=np.float64)
    an = float(np.linalg.norm(ax))
    if an <= 0.0 or len(q) == 0:
        return ax, False
    ax = ax / an
    r_scale = math.sqrt(max(float(np.max(r2)), 0.0))
    if r_scale <= 0.0:
        return ax, False
    proj = q @ ax
    abs_proj = np.abs(proj)
    p_scale = float(np.max(abs_proj))
    if p_scale <= 1e-5 * r_scale:
        return ax, False
    n_q = float(len(proj))
    r_ref = 1e-3 * r_scale
    cube_floor = max(float(np.sum(abs_proj ** 3)), n_q * (r_ref ** 3))
    m3 = float(np.sum(proj ** 3))
    if abs(m3) > 1e-5 * cube_floor:
        return (-ax if m3 < 0.0 else ax), True
    r2_floor = max(float(np.sum(r2 * abs_proj)), n_q * (r_ref ** 3))
    r2_proj = float(np.sum(r2 * proj))
    if abs(r2_proj) > 1e-5 * r2_floor:
        return (-ax if r2_proj < 0.0 else ax), True
    p_max = float(np.max(proj))
    p_min = float(np.min(proj))
    if abs(p_max + p_min) > 1e-5 * max(p_scale, r_scale):
        return (-ax if (p_max + p_min) < 0.0 else ax), True
    p5_floor = max(float(np.sum(abs_proj ** 5)), n_q * (r_ref ** 5))
    m5 = float(np.sum(proj ** 5))
    if abs(m5) > 1e-5 * p5_floor:
        return (-ax if m5 < 0.0 else ax), True
    return ax, False


def _orient_axis_invariant(q: np.ndarray, axis: np.ndarray, r2: np.ndarray) -> np.ndarray:
    """Khử dấu một trục đơn vị theo tiêu chí bất biến SE(3), tỉ lệ và hoán vị thứ tự điểm."""
    return _orient_axis_invariant_status(q, axis, r2)[0]


def _resolve_2d_subspace_axis(
    q: np.ndarray,
    basis_2: np.ndarray,
    r2: np.ndarray,
    z_coord: np.ndarray,
    z_oriented: bool,
) -> Tuple[np.ndarray, bool]:
    """Chọn trục đơn vị bất biến SE(3)/tỉ lệ/hoán vị trong mặt phẳng riêng suy biến 2D ``basis_2 (2, 3)``.

    Dùng các mô-men hài góc phức đồng biến SO(2) bậc ``m=1`` (không mơ hồ nhánh góc) và bậc ``m=2``.
    Không dùng ``argmax`` trên đỉnh đồng bán kính; trả ``resolved=False`` khi mặt phẳng đối xứng quay ``C_m/SO(2)``.
    """
    if len(q) == 0:
        return basis_2[0].copy(), False
    r_scale = math.sqrt(max(float(np.max(r2)), 0.0))
    if r_scale <= 0.0:
        return basis_2[0].copy(), False
    q2 = q @ basis_2.T
    u = q2[:, 0]
    v = q2[:, 1]
    w = u + 1j * v
    w_abs = np.hypot(u, v)
    if float(np.max(w_abs)) <= 1e-5 * r_scale:
        return basis_2[0].copy(), False

    n_q = float(len(q))
    r_ref = 1e-3 * r_scale
    z_has_span = float(np.max(np.abs(z_coord))) > 1e-5 * r_scale
    z2 = z_coord * z_coord
    weights_m1: List[Tuple[np.ndarray, int]] = [(r2, 3), (r2 * r2, 5)]
    if z_has_span:
        weights_m1.extend([(z2, 3), (z2 * r2, 5)])
        if z_oriented:
            weights_m1.extend([(z_coord, 2), (z_coord * r2, 4), (z_coord * z2, 4)])
    for wt, deg_p in weights_m1:
        scale_w = max(float(np.sum(np.abs(wt) * w_abs)), n_q * (r_ref ** deg_p))
        mom = complex(np.sum(wt * w))
        if abs(mom) > 1e-5 * scale_w:
            ang = math.atan2(mom.imag, mom.real)
            return math.cos(ang) * basis_2[0] + math.sin(ang) * basis_2[1], True

    wt_m4 = (r2, z2) if z_has_span else (r2,)
    m4_floor = n_q * ((1e-4 * r_scale) ** 4)
    for wt in wt_m4:
        m4_2 = (q2 * wt[:, None]).T @ q2
        w4, v4 = np.linalg.eigh(0.5 * (m4_2 + m4_2.T))
        if w4[1] > m4_floor and (w4[1] - w4[0]) > 1e-5 * w4[1]:
            u2 = v4[:, 1]
            ax = u2[0] * basis_2[0] + u2[1] * basis_2[1]
            ax_or, ok_sign = _orient_axis_invariant_status(q, ax, r2)
            if ok_sign:
                return ax_or, True
    return basis_2[0].copy(), False


def _frame_from_tensor(
    q: np.ndarray, r2: np.ndarray, tensor: np.ndarray
) -> Tuple[np.ndarray, bool, Optional[Tuple[np.ndarray, bool]]]:
    """Dựng khung trực chuẩn thuận tay phải bất biến SE(3)/tỉ lệ/hoán vị từ tensor đối xứng 3x3.

    Trả ``(frame, resolved, sym_axis_info)`` trong đó ``sym_axis_info = (unique_axis, axis_oriented)`` khi
    đám điểm còn đối xứng quay ``C_m/SO(2)`` trong ``SO(3)`` (không có khung 3 trục định hướng duy nhất).
    """
    w, vecs = np.linalg.eigh(0.5 * (tensor + tensor.T))
    eig = w[::-1]
    vt = vecs[:, ::-1].T.copy()
    scale = max(float(eig[0]), 1e-30)
    rel_tol = 1e-4
    deg01 = (float(eig[0]) - float(eig[1])) <= rel_tol * scale
    deg12 = (float(eig[1]) - float(eig[2])) <= rel_tol * scale
    if not deg01 and not deg12:
        e0, ok0 = _orient_axis_invariant_status(q, vt[0], r2)
        e1, ok1 = _orient_axis_invariant_status(q, vt[1], r2)
        if ok0 and ok1:
            e2 = np.cross(e0, e1)
            e2 /= max(float(np.linalg.norm(e2)), 1e-30)
            return np.stack((e0, e1, e2)), True, None
        e2_raw, ok2 = _orient_axis_invariant_status(q, vt[2], r2)
        if ok1 and ok2:
            e0 = np.cross(e1, e2_raw)
            e0 /= max(float(np.linalg.norm(e0)), 1e-30)
            return np.stack((e0, e1, e2_raw)), True, None
        if ok0 and ok2:
            e1 = np.cross(e2_raw, e0)
            e1 /= max(float(np.linalg.norm(e1)), 1e-30)
            return np.stack((e0, e1, e2_raw)), True, None
        if ok2:
            e1 = np.cross(e2_raw, e0)
            e1 /= max(float(np.linalg.norm(e1)), 1e-30)
            return np.stack((e0, e1, e2_raw)), True, (e2_raw, True)
        e2 = np.cross(e0, e1)
        e2 /= max(float(np.linalg.norm(e2)), 1e-30)
        sym_nondeg = (e0, True) if ok0 else ((e1, True) if ok1 else (e0, False))
        return np.stack((e0, e1, e2)), True, sym_nondeg
    if deg01 and not deg12:
        e2, e2_or = _orient_axis_invariant_status(q, vt[2], r2)
        z_c = q @ e2
        e0, ok_2d = _resolve_2d_subspace_axis(q, vt[:2], r2, z_c, e2_or)
        e0 = e0 - float(np.dot(e0, e2)) * e2
        e0 /= max(float(np.linalg.norm(e0)), 1e-30)
        e1 = np.cross(e2, e0)
        e1 /= max(float(np.linalg.norm(e1)), 1e-30)
        if not ok_2d:
            return np.stack((e0, e1, e2)), True, (e2, e2_or)
        if not e2_or:
            e1, e1_or = _orient_axis_invariant_status(q, e1, r2)
            if not e1_or:
                e2 = np.cross(e0, e1)
                e2 /= max(float(np.linalg.norm(e2)), 1e-30)
                return np.stack((e0, e1, e2)), True, (e0, True)
            e2 = np.cross(e0, e1)
            e2 /= max(float(np.linalg.norm(e2)), 1e-30)
        return np.stack((e0, e1, e2)), True, None
    if deg12 and not deg01:
        e0, e0_or = _orient_axis_invariant_status(q, vt[0], r2)
        z_c = q @ e0
        e1, ok_2d = _resolve_2d_subspace_axis(q, vt[1:], r2, z_c, e0_or)
        e1 = e1 - float(np.dot(e1, e0)) * e0
        e1 /= max(float(np.linalg.norm(e1)), 1e-30)
        e2 = np.cross(e0, e1)
        e2 /= max(float(np.linalg.norm(e2)), 1e-30)
        if not ok_2d:
            return np.stack((e0, e1, e2)), True, (e0, e0_or)
        if not e0_or:
            e2, e2_or = _orient_axis_invariant_status(q, e2, r2)
            if not e2_or:
                e0 = np.cross(e1, e2)
                e0 /= max(float(np.linalg.norm(e0)), 1e-30)
                return np.stack((e0, e1, e2)), True, (e1, True)
            e0 = np.cross(e1, e2)
            e0 /= max(float(np.linalg.norm(e0)), 1e-30)
        return np.stack((e0, e1, e2)), True, None
    return vt, False, None


def _canonical_pca_frame_info(p: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Optional[Tuple[np.ndarray, bool]]]:
    """Khung chính thuận tay phải kèm thông tin đối xứng trục (nếu mặt phẳng 2D suy biến có đối xứng C_m/SO(2))."""
    c = p.mean(axis=0)
    q = p - c
    n = max(len(q), 1)
    r2 = np.sum(q * q, axis=1)
    cov = (q.T @ q) / float(n)
    frame, resolved, sym_info = _frame_from_tensor(q, r2, cov)
    if resolved:
        return c, frame, sym_info
    # Toàn bộ 3 trị riêng gần bằng nhau: tách bằng tensor bậc 4 sum ||q||^2 q q^T
    m4 = ((q * r2[:, None]).T @ q) / float(n)
    frame4, resolved4, sym_info4 = _frame_from_tensor(q, r2, m4)
    if resolved4:
        return c, frame4, sym_info4
    # Dự phòng toàn cục: lưỡng cực bán kính 3D -> mặt phẳng trực giao -> 2D stabilizer
    dip = (r2[:, None] * q).sum(axis=0)
    dn = float(np.linalg.norm(dip))
    if dn > 1e-6 * max(float(np.sum(r2 * np.sqrt(np.maximum(r2, 0.0)))), 1e-30):
        e0 = dip / dn
        e0_or = True
    else:
        e0, e0_or = _orient_axis_invariant_status(q, frame[0], r2)
    ref = np.eye(3, dtype=np.float64)[int(np.argmin(np.abs(e0)))]
    b1 = np.cross(e0, ref)
    b1 /= max(float(np.linalg.norm(b1)), 1e-30)
    b2 = np.cross(e0, b1)
    z_c = q @ e0
    e1, ok_2d = _resolve_2d_subspace_axis(q, np.stack((b1, b2)), r2, z_c, e0_or)
    e1 = e1 - float(np.dot(e1, e0)) * e0
    e1 /= max(float(np.linalg.norm(e1)), 1e-30)
    e2 = np.cross(e0, e1)
    e2 /= max(float(np.linalg.norm(e2)), 1e-30)
    if not ok_2d:
        return c, np.stack((e0, e1, e2)), (e0, e0_or)
    if not e0_or:
        e2, e2_or = _orient_axis_invariant_status(q, e2, r2)
        if not e2_or:
            e0 = np.cross(e1, e2)
            e0 /= max(float(np.linalg.norm(e0)), 1e-30)
            return c, np.stack((e0, e1, e2)), (e1, True)
        e0 = np.cross(e1, e2)
        e0 /= max(float(np.linalg.norm(e0)), 1e-30)
    return c, np.stack((e0, e1, e2)), None


def _canonical_pca_frame(p: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Khung chính thuận tay phải ổn định cả khi trị riêng gần suy biến (bất biến SE(3), tỉ lệ, hoán vị)."""
    c, frame, _ = _canonical_pca_frame_info(p)
    return c, frame


def _axisymmetric_orbit_sample(
    pts: np.ndarray,
    c: np.ndarray,
    axis: np.ndarray,
    axis_oriented: bool,
    n_target: int,
    rng: np.random.Generator,
) -> Optional[np.ndarray]:
    """Lấy mẫu bảo toàn quỹ đạo đối xứng trụ ``(z, r_perp)`` bất biến tuyệt đối SE(3)/tỉ lệ/hoán vị."""
    q = pts - c
    z_raw = q @ axis
    z_feat = z_raw if axis_oriented else np.abs(z_raw)
    r_perp = np.linalg.norm(q - np.outer(z_raw, axis), axis=1)
    span = max(
        float(z_feat.max() - z_feat.min()),
        float(r_perp.max() - r_perp.min()),
        float(r_perp.max()),
        1e-9,
    )
    tol = 1e-4 * span

    # Phân cụm theo khoảng hở (không có biên làm tròn lượng tử hóa) -> bảo toàn tuyệt đối các vòng quỹ đạo C_m/D_m.
    z_ord = np.argsort(z_feat, kind="mergesort")
    z_sorted = z_feat[z_ord]
    z_splits = np.flatnonzero(np.diff(z_sorted) > tol) + 1
    z_groups = np.split(z_ord, z_splits)

    orbits: List[np.ndarray] = []
    for grp in z_groups:
        r_ord_loc = np.argsort(r_perp[grp], kind="mergesort")
        grp_r = grp[r_ord_loc]
        r_sorted = r_perp[grp_r]
        r_splits = np.flatnonzero(np.diff(r_sorted) > tol) + 1
        for orb in np.split(grp_r, r_splits):
            if len(orb) > 0:
                orbits.append(orb)

    if not orbits:
        return None
    # Các quỹ đạo đã ở đúng thứ tự chính tắc (z_feat tăng dần, r_perp tăng dần) -> hoàn toàn bất biến hoán vị/SE(3).
    perm_orb = rng.permutation(len(orbits))
    picked: List[np.ndarray] = []
    total = 0
    for oi in perm_orb:
        orb = orbits[int(oi)]
        if total + len(orb) <= n_target:
            picked.append(orb)
            total += len(orb)
            if total == n_target:
                break
    if total < max(1, n_target // 2):
        return None
    return np.sort(np.concatenate(picked))


def _grid_sample(pts: np.ndarray, n_target: int, rng: np.random.Generator) -> np.ndarray:
    """Chỉ số lấy mẫu gần đều theo ô lưới (số điểm ~ n_target), bất biến SE(3), tỉ lệ và hoán vị thứ tự điểm."""
    if len(pts) <= n_target:
        return np.arange(len(pts))
    c, vt, sym_info = _canonical_pca_frame_info(pts)
    if sym_info is not None:
        orb_idx = _axisymmetric_orbit_sample(pts, c, sym_info[0], sym_info[1], n_target, rng)
        if orb_idx is not None:
            return orb_idx
    q_local = (pts - c) @ vt.T
    lo, hi = q_local.min(axis=0), q_local.max(axis=0)
    ext = np.maximum(hi - lo, 1e-9)
    # Ước lượng diện tích bề mặt theo mm^2 -> cạnh ô đúng thứ nguyên mm.
    area_mm2 = float(ext[0] * ext[1] + ext[1] * ext[2] + ext[2] * ext[0])
    cell = float(math.sqrt(area_mm2 / max(n_target, 1)))
    if not math.isfinite(cell) or cell <= 0.0:
        cell = 1e-6
    rep = np.arange(len(pts))
    for _ in range(12):
        key = np.floor((q_local - lo) / cell + 0.137921).astype(np.int64)
        uniq_keys, inv = _unique_cells(key, return_inverse=True)
        if len(uniq_keys) >= n_target or cell <= 1e-9:
            cell_center = lo + (key.astype(np.float64) + 0.5 - 0.137921) * cell
            d2 = np.sum((q_local - cell_center) ** 2, axis=1)
            # Chọn đại diện hình học gần tâm ô nhất (hòa phá bằng tọa độ nội tại), KHÔNG phụ thuộc thứ tự mảng.
            # Only exact minima can win. Preserve every tied index for the
            # same lexicographic tie-break (including coincident vertices).
            minima = np.full(len(uniq_keys), np.inf)
            np.minimum.at(minima, inv, d2)
            ties = np.flatnonzero(d2 == minima[inv])
            if not np.isfinite(minima).all():
                ties = np.arange(len(d2))
            x, y, z = q_local[ties].T
            order = ties[np.lexsort((z, y, x, d2[ties], inv[ties]))]
            inv_s = inv[order]
            first_mask = np.empty(len(inv_s), dtype=bool)
            first_mask[0] = True
            first_mask[1:] = inv_s[1:] != inv_s[:-1]
            rep = order[first_mask]
            if len(rep) >= n_target:
                break
        cell *= 0.7
    else:
        key = np.floor((q_local - lo) / cell + 0.137921).astype(np.int64)
        _, inv = _unique_cells(key, return_inverse=True)
        cell_center = lo + (key.astype(np.float64) + 0.5 - 0.137921) * cell
        d2 = np.sum((q_local - cell_center) ** 2, axis=1)
        order = np.lexsort((q_local[:, 2], q_local[:, 1], q_local[:, 0], d2, inv))
        inv_s = inv[order]
        first_mask = np.empty(len(inv_s), dtype=bool)
        first_mask[0] = True
        first_mask[1:] = inv_s[1:] != inv_s[:-1]
        rep = order[first_mask]
    # Giữ thứ tự ô hình học chính tắc (kx, ky, kz) trước khi rút mẫu ngẫu nhiên -> bất biến hoàn toàn dưới hoán vị.
    if len(rep) > n_target:
        pick = rng.choice(len(rep), size=n_target, replace=False)
        rep = rep[pick]
    return np.sort(rep)


def _apply(t: np.ndarray, p: np.ndarray) -> np.ndarray:
    return p @ t[:3, :3].T + t[:3, 3]


def _compose_delta(delta: np.ndarray, t: np.ndarray) -> np.ndarray:
    assert_rigid(delta, name="auto_delta")
    assert_rigid(t, name="auto_seed")
    return reg._orthonormalize_se3(delta @ t, name="auto_pose")


def _pose_angle(t1, t2):
    return float(np.degrees(Rotation.from_matrix(t1[:3, :3] @ t2[:3, :3].T).magnitude()))


def _pose_shift(t1, t2, pts):
    d = _apply(t1, pts) - _apply(t2, pts)
    return float(np.sqrt(np.mean(np.sum(d * d, axis=1))))


def _pose_separation(t1: np.ndarray, t2: np.ndarray, pts: np.ndarray) -> Tuple[float, float]:
    return _pose_angle(t1, t2), _pose_shift(t1, t2, pts)


def _pca_frame(p: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    c = p.mean(axis=0)
    _, _, vt = np.linalg.svd(p - c, full_matrices=False)
    if np.linalg.det(vt) < 0:
        vt = vt.copy()
        vt[2] *= -1.0
    return c, vt


def _frames_for_normal_axis(vt: np.ndarray) -> List[np.ndarray]:
    """Sáu khung phải (3x3, hàng = trục u, v, n) cho mỗi lựa chọn trục pháp (3 trục x 2 chiều)."""
    out = []
    for a in range(3):
        for s in (1.0, -1.0):
            n = s * vt[a]
            others = [vt[b] for b in range(3) if b != a]
            u = others[0]
            v = np.cross(n, u)
            out.append(np.stack((u, v, n)))
    return out


def _rot_z(theta_deg: float) -> np.ndarray:
    return Rotation.from_euler("z", theta_deg, degrees=True).as_matrix()


def _trimmed_score(p: np.ndarray, n: np.ndarray, tree: cKDTree, dst_n: np.ndarray, trim: float,
                   sign: float = 1.0) -> float:
    d, idx = reg._kd_query(tree, p, workers=reg._reg_workers() if len(p) >= 2048 else 1)
    return _trimmed_mean(d, n, dst_n[idx], trim, sign)


def _trimmed_mean(d, n, matched_normals, trim, sign):
    cos = np.einsum("ij,ij->i", n, sign * matched_normals)
    d = np.where(cos >= reg._MIN_NORMAL_AGREEMENT, d, 25.0)
    k = max(int(trim * len(d)), 1)
    return float(np.partition(d, k - 1)[:k].mean())


def _short_icp(p0: np.ndarray, n0: np.ndarray, t0: np.ndarray, tree: cKDTree, dst: np.ndarray,
               dst_n: np.ndarray, sign: float, stages: Tuple[Tuple[float, int], ...],
               trim_cap: float) -> Optional[np.ndarray]:
    """ICP ngắn nhiều mức bán kính (point-to-plane IRLS) bắt đầu từ ``t0``; trả tư thế tích lũy."""
    assert_rigid(t0, name="short_icp_seed")
    t = t0.copy()
    workers = reg._reg_workers() if len(p0) >= 2048 else 1
    for si, (rad, iters) in enumerate(stages):
        for _ in range(iters):
            p = _apply(t, p0)
            n = n0 @ t[:3, :3].T
            d, idx = reg._nearest_within(tree, p, rad, workers=workers)
            nm = sign * dst_n[idx]
            cos = np.einsum("ij,ij->i", n, nm)
            valid = (d < rad) & (cos >= reg._MIN_NORMAL_AGREEMENT)
            if int(valid.sum()) < 20:
                return None
            if trim_cap < 1.0:
                dv = d[valid]
                cut = np.quantile(dv, trim_cap)
                sel = np.flatnonzero(valid)[dv <= cut]
            else:
                sel = np.flatnonzero(valid)
            pi, qi, ni = p[sel], dst[idx[sel]], nm[sel]
            r = np.einsum("ij,ij->i", qi - pi, ni)
            w = reg._compute_irls_weights(r, use_tukey=si >= 1)
            try:
                delta = reg._point_to_plane_step(pi, qi, ni, w, max_trans_mm=2.0 * rad)
            except reg._UnobservableStep:
                return None
            t = _compose_delta(delta, t)
            if float(np.max(np.abs(delta - np.eye(4)))) < 1e-5:
                break
    return t


# ---------------------------------------------------------------------------
# Khởi tạo thô
# ---------------------------------------------------------------------------

def _yaw_scores(ios_p, ios_n, dst_p, dst_n, tree, cfg, signs):
    """One exact NN lookup per pose for all normal signs, in the original grid order."""
    c_s, e_s = _pca_frame(ios_p)
    c_t, e_t = _pca_frame(dst_p)
    src_frames = _frames_for_normal_axis(e_s)
    dst_frames = _frames_for_normal_axis(e_t)[::2]       # đích: chỉ cần mỗi trục một chiều (chiều đảo nằm ở nguồn)
    yaws = [_rot_z(float(th)) for th in np.arange(0.0, 360.0, cfg.yaw_step_deg)]
    poses = []
    for fs in src_frames:
        for ft in dst_frames:
            for yaw in yaws:
                r = ft.T @ yaw @ fs
                t = np.eye(4)
                t[:3, :3] = r
                t[:3, 3] = c_t - r @ c_s
                poses.append(t)

    def score(t):
        d, idx = tree.query(_apply(t, ios_p), k=1)
        n = ios_n @ t[:3, :3].T
        matched = dst_n[idx]
        return [_trimmed_mean(d, n, matched, cfg.coarse_trim_fraction, sign) for sign in signs]

    scores = reg._ordered_map(score, poses)
    return {sign: [(row[i], t) for row, t in zip(scores, poses)] for i, sign in enumerate(signs)}


def _pca_yaw_candidates(
    ios_p: np.ndarray, ios_n: np.ndarray, dst_p: np.ndarray, dst_n: np.ndarray, tree: cKDTree,
    cfg: AutoRegConfig, sign: float, *, coarse=None,
) -> List[Tuple[float, np.ndarray]]:
    """Quét xoay: trả [(điểm thô (nhỏ = tốt), T)] sắp tăng dần; đã gồm ICP ngắn cho nhóm đầu."""
    cand = coarse if coarse is not None else _yaw_scores(ios_p, ios_n, dst_p, dst_n, tree, cfg, (sign,))[sign]
    cand.sort(key=lambda x: x[0])
    # loại ứng viên gần trùng, giữ n_stage_b đầu
    chosen: List[Tuple[float, np.ndarray]] = []
    probe = ios_p[:: max(len(ios_p) // 300, 1)]
    for sc, t in cand:
        if all(_pose_angle(t, c[1]) >= cfg.yaw_step_deg * 0.9 or
               _pose_shift(t, c[1], probe) >= 4.0 for c in chosen):
            chosen.append((sc, t))
        if len(chosen) >= cfg.n_stage_b:
            break
    stages = ((12.0, 8), (6.0, 8), (3.0, 8))

    def refine(item):
        _, t = item
        t2 = _short_icp(ios_p, ios_n, t, tree, dst_p, dst_n, sign, stages, trim_cap=cfg.coarse_trim_fraction)
        if t2 is None:
            return None
        s2 = _trimmed_score(_apply(t2, ios_p), ios_n @ t2[:3, :3].T, tree, dst_n, cfg.coarse_trim_fraction, sign)
        return s2, t2

    out = [result for result in reg._ordered_map(refine, chosen) if result is not None]
    out.sort(key=lambda x: x[0])
    return out


def _triplet_candidates(
    ios_v: np.ndarray, ios_f: np.ndarray, dst_p: np.ndarray, dst_n: np.ndarray, preset_triplet: Dict[str, Any],
    ios_sub_p: np.ndarray, ios_sub_n: np.ndarray,
) -> Tuple[List[np.ndarray], Dict[str, Any]]:
    res = reg_init_triplet.triplet_initial_pose(ios_sub_p, ios_sub_n, dst_p, dst_n, **preset_triplet)
    info = {"ok": bool(res.ok), "reason": res.reason, "inlier_fraction": float(res.inlier_fraction),
            "n_matched_triplets": int(res.n_matched_triplets), "ambiguous": bool(res.ambiguous),
            "mirror_competes": bool(res.mirror_competes)}
    if not res.ok or res.ambiguous or res.mirror_competes or res.n_inliers < 3:
        info["ok"] = False
        return [], info
    return list(res.candidates), info


@dataclass(frozen=True)
class ScanbodyFeatures:
    """Worker-style input. Each row holds 352 SHOT bins and 9 frame entries.

    Rows MUST correspond to original mesh vertices, before any filtering.
    When ``source_shot`` and ``target_shot`` are omitted (``None``), intrinsic
    ``SE(3)``-invariant ``SHOT352`` descriptors are computed directly from the
    source and target meshes via :func:`compute_shot352`.
    Descriptor distances are dimensionless, separate from mm consensus errors.
    """

    target_faces: np.ndarray
    source_shot: Optional[np.ndarray] = None
    target_shot: Optional[np.ndarray] = None
    descriptor_radius: float = 0.65
    support_radius_mm: Optional[float] = None


def _shot_disambiguate_axis(
    q: np.ndarray,
    axis: np.ndarray,
    d2: np.ndarray,
    rad: float,
) -> Tuple[np.ndarray, bool]:
    """Khử dấu trục LRF theo Tombari-Salti-Di Stefano (2010) làm trơn quanh 0 để bất biến SE(3) ở ||t||=1000 mm."""
    ax = np.asarray(axis, dtype=np.float64)
    an = float(np.linalg.norm(ax))
    if an <= 0.0 or len(q) == 0 or rad <= 0.0:
        return ax, False
    ax = ax / an
    proj = q @ ax
    if float(np.max(np.abs(proj))) <= 1e-5 * rad:
        return ax, False
    s_tombari = float(np.sum(np.tanh(proj / max(1e-3 * rad, 1e-12))))
    if abs(s_tombari) > 1e-3 * max(len(proj), 1):
        return (-ax if s_tombari < 0.0 else ax), True
    w_rad = np.maximum(rad - np.sqrt(np.maximum(d2, 0.0)), 0.0)
    w_total = float(np.sum(w_rad))
    w_abs = float(np.sum(w_rad * np.abs(proj)))
    w_sum = float(np.sum(w_rad * proj))
    if w_total > 0.0 and w_abs > 1e-5 * rad * w_total and abs(w_sum) > 1e-5 * max(w_abs, rad * w_total):
        return (-ax if w_sum < 0.0 else ax), True
    return _orient_axis_invariant_status(q, ax, d2)


def _estimate_intrinsic_normals(
    v: np.ndarray,
    tree: cKDTree,
    rad: float,
) -> np.ndarray:
    """Pháp tuyến đám mây điểm nội tại bất biến tuyệt đối SE(3) và hoán vị đỉnh khi caller không truyền normals_lps."""
    n_pts = len(v)
    k_fb = min(max(5, 12), n_pts)
    _, idx_knn = tree.query(v, k=k_fb)
    raw_balls = tree.query_ball_point(v, rad * (1.0 + 1e-9))
    normals = np.zeros((n_pts, 3), dtype=np.float64)
    min_nbrs = 3 if n_pts == 4 else 4
    for i in range(n_pts):
        cand = np.asarray(raw_balls[i], dtype=np.int64)
        q = v[cand] - v[i]
        d = np.linalg.norm(q, axis=1)
        keep = (d > 1e-12) & (d < rad)
        r_loc = rad
        if int(keep.sum()) < min_nbrs:
            cand = np.asarray(idx_knn[i], dtype=np.int64)
            q = v[cand] - v[i]
            d = np.linalg.norm(q, axis=1)
            keep = d > 1e-12
            if int(keep.sum()) < min(3, n_pts - 1):
                continue
            r_loc = float(d[keep].max()) * 1.05
        q = q[keep]
        d = d[keep]
        ord_d = np.argsort(d, kind="mergesort")
        q = q[ord_d]
        d = d[ord_d]
        w = np.maximum(r_loc - d, 1e-12)
        cov = (q * w[:, None]).T @ q / float(np.sum(w))
        eigvals, eigvecs = np.linalg.eigh(0.5 * (cov + cov.T))
        if float(eigvals[0]) <= 1e-7 * max(float(eigvals[2]), 1e-30):
            continue
        if (float(eigvals[1]) - float(eigvals[0])) <= 1e-4 * max(float(eigvals[2]), 1e-30):
            frame, resolved, sym_n = _frame_from_tensor(q, d * d, cov)
            if not resolved or sym_n is not None:
                continue
            vz_or = frame[2]
        else:
            vz_or, ok_nz = _shot_disambiguate_axis(q, eigvecs[:, 0], d * d, r_loc)
            if not ok_nz:
                continue
        vn = float(np.linalg.norm(vz_or))
        if vn > 1e-12:
            normals[i] = vz_or / vn
    return normals


def compute_shot352(
    vertices_lps: Any,
    normals_lps: Any = None,
    *,
    faces: Any = None,
    support_radius_mm: Optional[float] = None,
    keypoint_indices: Any = None,
) -> np.ndarray:
    """Tính đặc trưng SHOT352 nội tại + khung LRF 3x3 ``det = +1`` (Tombari-Salti-Di Stefano 2010, ``(K, 361)``).

    * ``out[:, :352]``: 32 thể tích không gian (2 radial x 2 elevation x 8 azimuth) x 11 bin cosine pháp tuyến,
      nội suy bốn chiều (quadrilinear) kèm vuốt biên ngoài ``d -> R`` và khử suy biến cực ``r_xy -> 0``, chuẩn hóa L2.
    * ``out[:, 352:]``: 9 phần tử khung trực chuẩn thuận tay phải ``R_lrf = [x+, y+, z+]`` (``det = +1``).
    * Bất biến tuyệt đối dưới ``SE(3)`` (kể cả ``||t|| = 1000 mm``) và hoán vị thứ tự đỉnh; fail-closed (``AutoRegError``)
      trên dữ liệu suy biến (``NaN/Inf``, ``bool``, ``< 4`` điểm, đồng phẳng/thẳng hàng, bán kính không hợp lệ).
    """
    if isinstance(vertices_lps, (str, bytes, bytearray, Mapping, set, frozenset)):
        raise AutoRegError("SHOT352: vertices_lps phải là mảng số thực (N>=4, 3)")
    v_obj = _materialize_iterators(vertices_lps)
    if _contains_bool(v_obj):
        raise AutoRegError("SHOT352: vertices_lps không được chứa bool")
    try:
        v = np.asarray(v_obj, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise AutoRegError("SHOT352: vertices_lps phải là mảng số thực (N>=4, 3)") from exc
    if v.ndim != 2 or v.shape[1] != 3 or len(v) < 4:
        raise AutoRegError("SHOT352: cần ít nhất 4 điểm 3D (N>=4, 3)")
    if not np.all(np.isfinite(v)):
        raise AutoRegError("SHOT352: vertices_lps chứa NaN hoặc Inf")

    v_centered = v - v.mean(axis=0)
    sv_global = np.linalg.svd(v_centered, compute_uv=False)
    if len(sv_global) < 3 or float(sv_global[0]) <= 1e-9 or float(sv_global[2]) <= 1e-6 * float(sv_global[0]):
        raise AutoRegError("SHOT352: đám mây điểm suy biến, thẳng hàng hoặc đồng phẳng")

    tree = cKDTree(v)
    if support_radius_mm is None:
        d_nn, _ = tree.query(v, k=2)
        pos_nn = np.sort(d_nn[:, 1][d_nn[:, 1] > 1e-9])
        if len(pos_nn) < 4:
            raise AutoRegError("SHOT352: không đủ điểm phân biệt")
        rad = 5.0 * float(np.median(pos_nn))
    else:
        if isinstance(support_radius_mm, (bool, np.bool_)) or not isinstance(
            support_radius_mm, (int, float, np.integer, np.floating)
        ):
            raise AutoRegError("SHOT352: support_radius_mm phải là số thực hữu hạn > 0")
        try:
            rad = float(support_radius_mm)
        except (TypeError, ValueError, OverflowError) as exc:
            raise AutoRegError("SHOT352: support_radius_mm phải là số thực hữu hạn > 0") from exc
        if not math.isfinite(rad) or rad <= 0.0:
            raise AutoRegError("SHOT352: support_radius_mm phải > 0 và hữu hạn")

    if keypoint_indices is None:
        kp_idx = np.arange(len(v), dtype=np.int64)
    else:
        if isinstance(keypoint_indices, (str, bytes, bytearray, Mapping, set, frozenset)):
            raise AutoRegError("SHOT352: keypoint_indices không hợp lệ")
        kp_obj = _materialize_iterators(keypoint_indices)
        if _contains_bool(kp_obj):
            raise AutoRegError("SHOT352: keypoint_indices không được chứa bool")
        try:
            kp_arr = np.asarray(kp_obj)
        except (TypeError, ValueError, OverflowError) as exc:
            raise AutoRegError("SHOT352: keypoint_indices phải là mảng chỉ số nguyên 1D khác rỗng") from exc
        if kp_arr.ndim != 1 or kp_arr.size == 0 or kp_arr.dtype.kind not in "iu":
            raise AutoRegError("SHOT352: keypoint_indices phải là mảng chỉ số nguyên 1D khác rỗng")
        try:
            if int(kp_arr.min()) < 0 or int(kp_arr.max()) >= len(v):
                raise AutoRegError("SHOT352: keypoint_indices vượt phạm vi đỉnh")
            kp_idx = np.ascontiguousarray(kp_arr, dtype=np.int64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise AutoRegError("SHOT352: keypoint_indices vượt phạm vi đỉnh") from exc

    if normals_lps is not None:
        if isinstance(normals_lps, (str, bytes, bytearray, Mapping, set, frozenset)):
            raise AutoRegError("SHOT352: normals_lps phải là mảng số thực cùng shape với vertices_lps")
        n_obj = _materialize_iterators(normals_lps)
        if _contains_bool(n_obj):
            raise AutoRegError("SHOT352: normals_lps không được chứa bool")
        try:
            n_raw = np.asarray(n_obj, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise AutoRegError("SHOT352: normals_lps không hợp lệ") from exc
        if n_raw.shape != v.shape or not np.all(np.isfinite(n_raw)):
            raise AutoRegError("SHOT352: normals_lps phải hữu hạn và cùng shape với vertices_lps")
        n_len = np.linalg.norm(n_raw, axis=1)
        valid_n = n_len > 1e-9
        if int(valid_n.sum()) < 4:
            raise AutoRegError("SHOT352: không đủ pháp tuyến khác không")
        n_unit = np.zeros_like(n_raw, dtype=np.float64)
        n_unit[valid_n] = n_raw[valid_n] / n_len[valid_n, None]
    elif faces is not None:
        try:
            _, f_arr = reg._validate_mesh(v, faces, "shot352")
        except (RegistrationError, TypeError, ValueError, OverflowError) as exc:
            raise AutoRegError(f"SHOT352: faces không hợp lệ ({exc})") from exc
        n_raw = reg._compute_vertex_normals(v, f_arr)
        n_len = np.linalg.norm(n_raw, axis=1)
        valid_n = n_len > 1e-9
        if int(valid_n.sum()) < 4:
            raise AutoRegError("SHOT352: lưới suy biến, thiếu pháp tuyến hợp lệ")
        n_unit = np.zeros_like(n_raw, dtype=np.float64)
        n_unit[valid_n] = n_raw[valid_n] / n_len[valid_n, None]
    else:
        n_unit = _estimate_intrinsic_normals(v, tree, rad)
        valid_n = np.linalg.norm(n_unit, axis=1) > 1e-9
        if int(valid_n.sum()) < 4:
            raise AutoRegError("SHOT352: không ước lượng được pháp tuyến nội tại")

    n_kp = len(kp_idx)
    out = np.full((n_kp, 361), np.nan, dtype=np.float64)
    min_nbrs = 3 if len(v) == 4 else 4
    batch_size = 2048
    any_valid = False

    for b_start in range(0, n_kp, batch_size):
        b_end = min(n_kp, b_start + batch_size)
        kp_batch = kp_idx[b_start:b_end]
        k_b = len(kp_batch)
        balls = tree.query_ball_point(v[kp_batch], rad * (1.0 + 1e-9))
        lengths = np.array([len(nb) for nb in balls], dtype=np.int64)
        if int(lengths.sum()) == 0:
            continue
        slots = np.repeat(np.arange(k_b, dtype=np.int64), lengths)
        nbrs = np.concatenate([np.asarray(nb, dtype=np.int64) for nb in balls if len(nb)])
        q_all = v[nbrs] - v[kp_batch[slots]]
        d_all = np.linalg.norm(q_all, axis=1)
        keep = (d_all > 1e-12) & (d_all < rad) & valid_n[nbrs]
        if not keep.any():
            continue
        slots = slots[keep]
        nbrs = nbrs[keep]
        q_all = q_all[keep]
        d_all = d_all[keep]

        # Sắp xếp láng giềng theo khoảng cách Euclid nội tại -> khử sai số thứ tự cộng dấu phẩy động dưới hoán vị.
        ord_pairs = np.lexsort((d_all, slots))
        slots = slots[ord_pairs]
        nbrs = nbrs[ord_pairs]
        q_all = q_all[ord_pairs]
        d_all = d_all[ord_pairs]

        counts = np.bincount(slots, minlength=k_b)
        w_all = rad - d_all
        w_sum = np.bincount(slots, weights=w_all, minlength=k_b)
        inv_w = 1.0 / np.maximum(w_sum, 1e-30)

        m_cov = np.zeros((k_b, 3, 3), dtype=np.float64)
        for a_i in range(3):
            for b_i in range(a_i, 3):
                val = np.bincount(slots, weights=w_all * q_all[:, a_i] * q_all[:, b_i], minlength=k_b) * inv_w
                m_cov[:, a_i, b_i] = val
                m_cov[:, b_i, a_i] = val

        eigvals, eigvecs = np.linalg.eigh(m_cov)
        valid_kp = (
            (counts >= min_nbrs)
            & (eigvals[:, 2] > 1e-12)
            & (eigvals[:, 1] > 1e-9 * eigvals[:, 2])
            & (eigvals[:, 0] > 1e-7 * eigvals[:, 2])
        )
        if not valid_kp.any():
            continue

        vx = eigvecs[:, :, 2].copy()
        vz = eigvecs[:, :, 0].copy()

        px = np.einsum("ij,ij->i", q_all, vx[slots])
        pz = np.einsum("ij,ij->i", q_all, vz[slots])
        t_scale = max(1e-3 * rad, 1e-12)
        sx = np.bincount(slots, weights=np.tanh(px / t_scale), minlength=k_b)
        sz = np.bincount(slots, weights=np.tanh(pz / t_scale), minlength=k_b)
        vx[sx < 0.0] *= -1.0
        vz[sz < 0.0] *= -1.0

        # Xử lý riêng các keypoint có trị riêng gần suy biến hoặc hòa dấu Tombari để bảo toàn bất biến SO(3).
        deg_mask = valid_kp & (
            ((eigvals[:, 2] - eigvals[:, 1]) <= 1e-4 * eigvals[:, 2])
            | ((eigvals[:, 1] - eigvals[:, 0]) <= 1e-4 * eigvals[:, 2])
            | (np.abs(sx) <= 1e-3 * np.maximum(counts, 1))
            | (np.abs(sz) <= 1e-3 * np.maximum(counts, 1))
        )
        if deg_mask.any():
            starts = np.searchsorted(slots, np.arange(k_b))
            ends = np.searchsorted(slots, np.arange(k_b), side="right")
            for ki in np.flatnonzero(deg_mask):
                q_k = q_all[starts[ki]:ends[ki]]
                d2_k = d_all[starts[ki]:ends[ki]] ** 2
                if ((eigvals[ki, 2] - eigvals[ki, 1]) <= 1e-4 * eigvals[ki, 2]) or (
                    (eigvals[ki, 1] - eigvals[ki, 0]) <= 1e-4 * eigvals[ki, 2]
                ):
                    fr_k, resolved_k, sym_k = _frame_from_tensor(q_k, d2_k, m_cov[ki])
                    if not resolved_k or sym_k is not None:
                        valid_kp[ki] = False
                        continue
                    vx[ki], vz[ki] = fr_k[0], fr_k[2]
                else:
                    vx_k, ok_x = _shot_disambiguate_axis(q_k, eigvecs[ki, :, 2], d2_k, rad)
                    vz_k, ok_z = _shot_disambiguate_axis(q_k, eigvecs[ki, :, 0], d2_k, rad)
                    if ok_x and ok_z:
                        vx[ki], vz[ki] = vx_k, vz_k
                    elif ok_x or ok_z:
                        vy_k, ok_y = _shot_disambiguate_axis(q_k, eigvecs[ki, :, 1], d2_k, rad)
                        if not ok_y:
                            valid_kp[ki] = False
                            continue
                        if ok_x:
                            vx[ki] = vx_k
                            vz[ki] = np.cross(vx_k, vy_k)
                        else:
                            vz[ki] = vz_k
                            vx[ki] = np.cross(vy_k, vz_k)
                    else:
                        valid_kp[ki] = False
                        continue

        if not valid_kp.any():
            continue

        vz_norm = np.linalg.norm(vz, axis=1)
        valid_kp &= vz_norm > 1e-12
        vz[valid_kp] /= vz_norm[valid_kp, None]
        vx -= np.einsum("ij,ij->i", vx, vz)[:, None] * vz
        vx_norm = np.linalg.norm(vx, axis=1)
        valid_kp &= vx_norm > 1e-12
        if not valid_kp.any():
            continue
        vx[valid_kp] /= vx_norm[valid_kp, None]
        vy = np.cross(vz, vx)
        vy_norm = np.linalg.norm(vy, axis=1)
        valid_kp &= vy_norm > 1e-12
        if not valid_kp.any():
            continue
        vy[valid_kp] /= vy_norm[valid_kp, None]
        lrf = np.stack((vx, vy, vz), axis=1)  # (k_b, 3, 3), det == +1

        use_e = valid_kp[slots]
        if not use_e.any():
            continue
        s_v = slots[use_e]
        nb_v = nbrs[use_e]
        q_v = q_all[use_e]
        d_v = d_all[use_e]

        q_loc = np.einsum("eab,eb->ea", lrf[s_v], q_v)
        # Sắp xếp lại trong hệ trục LRF nội tại -> cộng histogram bất biến từng bit dưới hoán vị đỉnh.
        ord_lrf = np.lexsort((q_loc[:, 2], q_loc[:, 1], q_loc[:, 0], d_v, s_v))
        s_v = s_v[ord_lrf]
        nb_v = nb_v[ord_lrf]
        q_loc = q_loc[ord_lrf]
        d_v = d_v[ord_lrf]

        u_r = d_v / (0.5 * rad) - 0.5
        w_r1 = np.clip(u_r, 0.0, 1.0)
        w_r0 = 1.0 - w_r1
        taper_outer = np.clip((rad - d_v) / (0.25 * rad), 0.0, 1.0)

        psi = np.arcsin(np.clip(q_loc[:, 2] / d_v, -1.0, 1.0))
        u_e = psi / (0.5 * math.pi) + 0.5
        w_e1 = np.clip(u_e, 0.0, 1.0)
        w_e0 = 1.0 - w_e1

        r_xy = np.hypot(q_loc[:, 0], q_loc[:, 1])
        phi = np.arctan2(q_loc[:, 1], q_loc[:, 0])
        u_a = ((phi + math.pi) / (2.0 * math.pi)) * 8.0 - 0.5
        a_fl = np.floor(u_a)
        f_a = u_a - a_fl
        a0 = np.mod(a_fl.astype(np.int64), 8)
        a1 = (a0 + 1) % 8
        alpha_pole = np.clip(r_xy / max(1e-4 * rad, 1e-12), 0.0, 1.0)
        w_az = np.broadcast_to(((1.0 - alpha_pole) * 0.125)[:, None], (len(d_v), 8)).copy()
        row_e = np.arange(len(d_v))
        w_az[row_e, a0] += alpha_pole * (1.0 - f_a)
        w_az[row_e, a1] += alpha_pole * f_a

        cos_t = np.clip(np.einsum("ij,ij->i", n_unit[nb_v], lrf[s_v, 2]), -1.0, 1.0)
        u_c = 0.5 * (cos_t + 1.0) * 11.0 - 0.5
        c_fl = np.floor(u_c)
        f_c = u_c - c_fl
        c_int = c_fl.astype(np.int64)
        c0 = np.clip(c_int, 0, 10)
        c1 = np.clip(c_int + 1, 0, 10)
        wc0 = 1.0 - f_c
        wc1 = f_c

        w_re = (
            taper_outer[:, None, None]
            * np.stack((w_r0, w_r1), axis=1)[:, :, None]
            * np.stack((w_e0, w_e1), axis=1)[:, None, :]
        )
        w_sp32 = (w_re[:, :, :, None] * w_az[:, None, None, :]).reshape(-1, 32)
        sp_offsets = np.arange(32, dtype=np.int64)[None, :] * 11
        base_slot = (s_v * 352)[:, None]

        idx0 = (base_slot + sp_offsets + c0[:, None]).ravel()
        idx1 = (base_slot + sp_offsets + c1[:, None]).ravel()
        hist = (
            np.bincount(idx0, weights=(w_sp32 * wc0[:, None]).ravel(), minlength=k_b * 352)
            + np.bincount(idx1, weights=(w_sp32 * wc1[:, None]).ravel(), minlength=k_b * 352)
        ).reshape(k_b, 352)

        h_norm = np.linalg.norm(hist, axis=1)
        good_h = valid_kp & (h_norm > 1e-12)
        if not good_h.any():
            continue
        any_valid = True
        out_slice = out[b_start:b_end]
        out_slice[good_h, :352] = hist[good_h] / h_norm[good_h, None]
        out_slice[good_h, 352:] = lrf[good_h].reshape(-1, 9)

    if not any_valid:
        raise AutoRegError("SHOT352: không có lân cận hợp lệ (>= 5 đỉnh, không suy biến) trong support_radius_mm")
    return out


def _shot_rows(xyz: np.ndarray, shot: np.ndarray) -> np.ndarray:
    if shot.shape != (len(xyz), 361):
        raise AutoRegError("SHOT352 requires 352 bins and a 3x3 frame per vertex")
    return np.isfinite(xyz).all(1) & np.isfinite(shot).all(1)


def _neighbors(query, reference, radius, k, *, reciprocal=False):
    """Worker 140239370 strict heap vs 1400621e0 inclusive reciprocal 1-NN.

    No arbitrary tie winner for reciprocal matches. Return row pairs,
    retaining the original IDs even when k exceeds the reference size.
    """
    radius = reg._require_finite_float(radius, "descriptor radius")
    k = reg._require_strict_int(k, "k")
    if not len(query) or not len(reference) or radius <= 0 or k < 1:
        raise AutoRegError("Invalid neighbor search")
    tree = cKDTree(reference)
    if reciprocal:
        d, j = tree.query(query, k=2)
        back, i = cKDTree(query).query(reference, k=2)
        hit = j[:, 0]
        keep = ((d[:, 0] <= radius) & (d[:, 0] < d[:, 1])
                & (back[hit, 0] <= radius) & (back[hit, 0] < back[hit, 1])
                & (i[hit, 0] == np.arange(len(query))))
        return np.column_stack((np.flatnonzero(keep), hit[keep]))
    d, j = tree.query(query, k=list(range(1, min(k, len(reference)) + 1)))
    row, col = np.nonzero(d < radius)
    return np.column_stack((row, j[row, col]))


def _box_translation(src, dst):
    t = np.eye(4)
    t[:3, 3] = (dst.min(0) + dst.max(0) - src.min(0) - src.max(0)) / 2
    assert_rigid(t, name="scanbody_box")
    return t


def _scanbody_consensus(src, dst, cfg, gates):
    """SAC over reciprocal descriptor matches. A box translation is never a result."""
    if len(src) < 3:
        raise AutoRegError("Insufficient reciprocal SHOT pairs")
    # Canonical pair order also fixes the order of floating-point reductions
    # in Kabsch and the final tie break when support and residual are identical.
    order = np.lexsort(np.column_stack((src, dst)).T[::-1])
    src, dst = src[order], dst[order]
    triples = combinations(range(len(src)), 3)
    candidates = []
    seen = set()
    tolerance = float(np.float32(0.6))
    for keep in _consensus_masks(src, dst, triples, gates, tolerance):
        n = int(keep.sum())
        if n < 3 or n < gates.min_icp_fitness * len(src):
            continue
        key = np.packbits(keep).tobytes()
        if key in seen:
            continue
        seen.add(key)
        det, scale, spread = reg._analyze_landmarks(src[keep], dst[keep])
        if (det <= 0 or scale is None or max(scale, 1 / scale) - 1 > gates.max_scale_deviation
                or spread < gates.min_landmark_spread_ratio):
            continue
        t = reg._kabsch_se3(src[keep], dst[keep])
        residual = _apply(t, src[keep]) - dst[keep]
        if np.any(np.linalg.norm(residual, axis=1) > tolerance):
            continue
        candidates.append((n, float(np.sum(residual ** 2)), t))
    if not candidates:
        raise AutoRegError("Scanbody SAC failed")

    # BSR B02 ranks support first, then total squared inlier error.
    # Only a rival of the global winner can make the result ambiguous.
    best_n, _, best_pose = min(candidates, key=lambda c: (-c[0], c[1]))
    for n, _, pose in candidates:
        if pose is best_pose or n < best_n * cfg.ambiguity_score_ratio:
            continue
        angle, shift = _pose_separation(pose, best_pose, src)
        if angle >= cfg.distinct_angle_deg or shift >= cfg.distinct_shift_mm:
            raise AutoRegError("Ambiguous scanbody SAC")
    return best_n, best_pose


def _consensus_masks(src, dst, triples, gates, tolerance):
    """Vectorized polygon rejection and Kabsch, with bounded working memory."""
    block = min(1024, max(1, 100000 // len(src)))
    while True:
        ids = np.asarray(list(islice(triples, block)))
        if not ids.size:
            return
        x, y = src[ids], dst[ids]
        a = np.linalg.norm(x - np.roll(x, 1, axis=1), axis=2)
        b = np.linalg.norm(y - np.roll(y, 1, axis=1), axis=2)
        good = (np.minimum(a, b) >= float(np.float32(.85)) * np.maximum(a, b)).all(1)
        if not good.any():
            continue
        x, y = x[good], y[good]
        valid = np.ones(len(x), bool)
        for triangle in (x, y):
            s = np.linalg.svd(triangle - triangle.mean(1, keepdims=True), compute_uv=False)
            valid &= (s[:, 0] > 0) & (s[:, 1] >= gates.min_landmark_spread_ratio * s[:, 0])
        if valid.any():
            r, t = reg_init_triplet._kabsch_batch(x[valid], y[valid])
            err = src @ r.transpose(0, 2, 1) + t[:, None, :] - dst
            yield from np.linalg.norm(err, axis=2) <= tolerance


def _intrinsic_voxel_reps(pts_all: np.ndarray, ids: np.ndarray, step_mm: float) -> np.ndarray:
    """Lọc tối đa 1 keypoint gốc mỗi ô ``step_mm`` trong hệ trục chính tắc nội tại (bất biến SE(3) và hoán vị)."""
    if len(ids) <= 1 or step_mm <= 1e-9:
        return ids
    c, vt = _canonical_pca_frame(pts_all)
    q_all = (pts_all - c) @ vt.T
    q = q_all[ids]
    lo = q_all.min(axis=0)
    key = np.floor((q - lo) / float(step_mm) + 0.137921).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    cell_center = lo + (key.astype(np.float64) + 0.5 - 0.137921) * float(step_mm)
    d2 = np.sum((q - cell_center) ** 2, axis=1)
    order = np.lexsort((q[:, 2], q[:, 1], q[:, 0], d2, inv))
    inv_s = inv[order]
    first_mask = np.empty(len(inv_s), dtype=bool)
    first_mask[0] = True
    first_mask[1:] = inv_s[1:] != inv_s[:-1]
    return np.sort(ids[order[first_mask]])


def _require_scanbody_positive_float(val: Any, name: str) -> float:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise AutoRegError(f"Scanbody {name}: expected positive finite real number")
    try:
        out = float(val)
    except (TypeError, ValueError, OverflowError) as exc:
        raise AutoRegError(f"Scanbody {name}: expected positive finite real number") from exc
    if not math.isfinite(out) or out <= 0.0:
        raise AutoRegError(f"Scanbody {name}: expected positive finite real number")
    return out


def _coerce_shot_matrix(raw: Any, name: str) -> np.ndarray:
    if isinstance(raw, (str, bytes, bytearray, Mapping, set, frozenset)):
        raise AutoRegError(f"Scanbody {name}: expected numeric (N, 361) array")
    obj = _materialize_iterators(raw)
    if _contains_bool(obj):
        raise AutoRegError(f"Scanbody {name}: boolean values are not allowed")
    try:
        arr = np.asarray(obj, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise AutoRegError(f"Scanbody {name}: expected numeric (N, 361) array") from exc
    if arr.ndim != 2 or arr.shape[1] != 361:
        raise AutoRegError("SHOT352 requires 352 bins and a 3x3 frame per vertex")
    return arr


def _scanbody_seed(v, f, dst, features, cfg, gates):
    """A is the target surface, B the moving scanbody. Preserve original IDs."""
    try:
        _, faces = reg._validate_mesh(dst, features.target_faces, "scanbody_target")
        b_edges, step = reg._scanbody_source_edges(v, f)
        scores = reg._scanbody_target_scores(dst, faces)
    except (RegistrationError, TypeError, ValueError, OverflowError) as exc:
        raise AutoRegError(str(exc)) from exc
    desc_radius = _require_scanbody_positive_float(features.descriptor_radius, "descriptor_radius")
    a_curv = np.flatnonzero(reg._scanbody_score_mask(scores))
    box = _box_translation(v, dst)
    if features.source_shot is None and features.target_shot is None:
        dst_edges, _ = reg._scanbody_source_edges(dst, faces)
        a_all = _intrinsic_voxel_reps(dst, np.unique(np.concatenate((a_curv, dst_edges))), step)
        if len(a_all) < 3:
            raise AutoRegError("Insufficient scanbody keypoints")
        rad_mm = (
            _require_scanbody_positive_float(features.support_radius_mm, "support_radius_mm")
            if features.support_radius_mm is not None
            else max(1.0, 6.0 * float(step))
        )
        dst_n = reg._compute_vertex_normals(dst, faces)
        ts_kp = compute_shot352(dst, dst_n, support_radius_mm=rad_mm, keypoint_indices=a_all)
        ok_a = np.isfinite(dst[a_all]).all(1) & np.isfinite(ts_kp).all(1)
        a, ts_sub = a_all[ok_a], ts_kp[ok_a, :352]
        if len(a) < 3:
            raise AutoRegError("Insufficient scanbody keypoints")

        # Hỗ trợ lưới nguồn đảo chiều tam giác (dual-winding giống _run_dual_winding_icp), không nuốt lỗi đối xứng.
        first_err: Optional[AutoRegError] = None
        for f_try in (f, f[:, ::-1]):
            try:
                src_curv = np.flatnonzero(reg._scanbody_score_mask(reg._scanbody_target_scores(v, f_try)))
                b_all = _intrinsic_voxel_reps(v, np.unique(np.concatenate((b_edges, src_curv))), step)
                if len(b_all) < 3:
                    raise AutoRegError("Insufficient scanbody keypoints")
                src_n = reg._compute_vertex_normals(v, f_try)
                bs_kp = compute_shot352(v, src_n, support_radius_mm=rad_mm, keypoint_indices=b_all)
                ok_b = np.isfinite(v[b_all]).all(1) & np.isfinite(bs_kp).all(1)
                b, bs_sub = b_all[ok_b], bs_kp[ok_b, :352]
                if len(b) < 3:
                    raise AutoRegError("Insufficient scanbody keypoints")
                pairs = _neighbors(bs_sub, ts_sub, desc_radius, 1, reciprocal=True)
                n, sac = _scanbody_consensus(_apply(box, v[b[pairs[:, 0]]]), dst[a[pairs[:, 1]]], cfg, gates)
                info = dict(
                    source_keypoints=len(b),
                    target_keypoints=len(a),
                    voxel_mm=step,
                    shot_support_radius_mm=rad_mm,
                    intrinsic_shot352=True,
                    reciprocal_pairs=len(pairs),
                    sac_inliers=n,
                )
                return _compose_delta(sac, box), info
            except AutoRegError as exc:
                if "Ambiguous" in str(exc):
                    raise
                if first_err is None:
                    first_err = exc
            except RegistrationError as exc:
                if first_err is None:
                    first_err = AutoRegError(str(exc))
        assert first_err is not None
        raise first_err

    if features.source_shot is None or features.target_shot is None:
        raise AutoRegError("Supply both source_shot and target_shot or omit both for intrinsic SHOT352")
    if features.support_radius_mm is not None:
        _require_scanbody_positive_float(features.support_radius_mm, "support_radius_mm")
    bs = _coerce_shot_matrix(features.source_shot, "source_shot")
    ts = _coerce_shot_matrix(features.target_shot, "target_shot")
    b = b_edges[_shot_rows(v, bs)[b_edges]]
    a = a_curv[_shot_rows(dst, ts)[a_curv]]
    # Precomputed descriptors cannot be averaged. Keep one original ID per cell.
    _, unique = np.unique(np.floor(dst[a] / step), axis=0, return_index=True)
    a = a[unique]
    info = dict(source_keypoints=len(b), target_keypoints=len(a), voxel_mm=step)
    if min(len(a), len(b)) < 3:
        raise AutoRegError("Insufficient scanbody keypoints")
    try:
        pairs = _neighbors(bs[b, :352], ts[a, :352], desc_radius, 1, reciprocal=True)
    except RegistrationError as exc:
        raise AutoRegError(str(exc)) from exc
    n, sac = _scanbody_consensus(_apply(box, v[b[pairs[:, 0]]]), dst[a[pairs[:, 1]]], cfg, gates)
    info.update(reciprocal_pairs=len(pairs), sac_inliers=n)
    return _compose_delta(sac, box), info


# ---------------------------------------------------------------------------
# Số đo
# ---------------------------------------------------------------------------

def _target_coverage_geometry(
    cov_p: np.ndarray,
    cache: Dict[str, Any],
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], np.ndarray]:
    """Chuẩn bị (bảng ô đa tỷ lệ 2R/4R/6R, trọng số diện tích k-NN d_6^2) cho ``cov_p`` (bất biến SE(3))."""
    cache_key = (id(cov_p), len(cov_p))
    cached = cache.get("cov_geom")
    if cached is not None and cached[0] == cache_key:
        return cached[1], cached[2]

    c_d, vt_d = _canonical_pca_frame(cov_p)
    q_d = (cov_p - c_d) @ vt_d.T
    q_min = q_d.min(axis=0)
    cell_tables: List[Tuple[np.ndarray, np.ndarray]] = []
    for mult in (2.0, 4.0, 6.0):
        cell_mm = mult * reg._ICP_FINAL_MAX_DIST_MM
        key = np.floor((q_d - q_min) / cell_mm + 0.137921).astype(np.int64)
        _, inv_c, counts_c = _unique_cells(key, return_inverse=True, return_counts=True)
        cell_tables.append((inv_c, counts_c.astype(np.float64)))

    # Trọng số diện tích bề mặt cục bộ d_6^2 (k=6 láng giềng trên bề mặt 2D -> w ~ 1/rho, bất biến SE(3)).
    # Kẹp trên tại 8*R (8 mm) để vài điểm ngoại lai đơn độc ở rất xa không lấn át toàn cung.
    n_pts = len(cov_p)
    if n_pts >= 2:
        k_nn = min(6, n_pts - 1)
        dists, _ = reg._kd_query(cKDTree(cov_p), cov_p, k=k_nn + 1, workers=reg._reg_workers())
        dk = np.asarray(dists[:, -1], dtype=np.float64)
        d_cap = 8.0 * reg._ICP_FINAL_MAX_DIST_MM
        area_w = np.minimum(dk, d_cap) ** 2
        if float(area_w.sum()) <= 1e-12:
            area_w = np.ones(n_pts, dtype=np.float64)
    else:
        area_w = np.ones(n_pts, dtype=np.float64)

    cache["cov_geom"] = (cache_key, cell_tables, area_w)
    return cell_tables, area_w


def _spatial_and_area_coverage(
    dst_p: np.ndarray,
    dst_inl: np.ndarray,
    cache: Dict[str, Any],
) -> Tuple[float, float]:
    """Trả ``(spatial_target_coverage đa tỷ lệ 2R/4R/6R, area_target_coverage trọng số k-NN d_6^2)``."""
    if len(dst_p) == 0:
        return 0.0, 0.0
    cell_tables, area_w = _target_coverage_geometry(dst_p, cache)
    inl_f = dst_inl.astype(np.float64)
    scale_covs = [
        float((np.bincount(inv_c, weights=inl_f, minlength=len(counts_c)) / counts_c).mean())
        for inv_c, counts_c in cell_tables
    ]
    spatial_cov = float(min(scale_covs))
    area_cov = float(np.dot(area_w, inl_f) / float(area_w.sum()))
    return spatial_cov, area_cov


def _measure(
    t: np.ndarray, ios_p: np.ndarray, ios_n: np.ndarray, tree: cKDTree, dst_p: np.ndarray, dst_n: np.ndarray,
    sign: float, cfg: AutoRegConfig, ios_tree_cache: Dict[str, Any],
    *, full_dst_p: Optional[np.ndarray] = None, full_dst_n: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    p = _apply(t, ios_p)
    n = ios_n @ t[:3, :3].T
    fitness, rms, n_in = reg._score_icp_pose(p, n, dst_n, tree, sign)
    d, idx = tree.query(p, k=1)
    roi = d <= cfg.roi_margin_mm
    roi_frac = float(roi.mean())
    cos = np.einsum("ij,ij->i", n, sign * dst_n[idx])
    inl = (d < reg._ICP_FINAL_MAX_DIST_MM) & (cos >= reg._MIN_NORMAL_AGREEMENT)
    roi_overlap = float(inl.sum()) / max(int(roi.sum()), 1)
    # Mẫu số toàn bộ IOS cho overlap_fraction để mảnh treo ngoài không khí không bị thổi phồng.
    overlap = float((inl & roi).sum()) / max(len(p), 1)
    # Độ phủ mặt răng CBCT: bắt buộc dùng mẫu số TOÀN BỘ cung hàm mục tiêu gốc len(cov_p)
    # (kể cả điểm đích có pháp tuyến 0), không dùng mẫu số ROI cục bộ roi_margin_mm.
    cov_p = dst_p if full_dst_p is None else full_dst_p
    cov_n = dst_n if full_dst_n is None else full_dst_n
    ios_tree = cKDTree(p)
    dd, d_idx = ios_tree.query(cov_p, k=1)
    d_cos = np.einsum("ij,ij->i", n[d_idx], sign * cov_n)
    dst_inl = (dd < reg._ICP_FINAL_MAX_DIST_MM) & (d_cos >= reg._MIN_NORMAL_AGREEMENT)
    coverage = float(dst_inl.mean()) if len(cov_p) else 0.0
    spatial_coverage, area_coverage = _spatial_and_area_coverage(cov_p, dst_inl, ios_tree_cache)
    near = dd <= cfg.roi_margin_mm
    local_coverage = float(dst_inl[near].mean()) if near.any() else 0.0
    r_all = reg._rms_radius(cov_p)
    if int(dst_inl.sum()) >= 3 and r_all > 1e-9:
        extent_ratio = float(min(1.0, max(0.0, reg._rms_radius(cov_p[dst_inl]) / r_all)))
    else:
        extent_ratio = 0.0
    effective_coverage = float(coverage * extent_ratio)
    crown_rms = float(np.sqrt(np.mean(d[inl] ** 2))) if inl.any() else None
    return {
        "fitness": float(fitness), "surface_rms_mm": None if rms is None else float(rms),
        "n_inliers": int(n_in), "roi_fraction": roi_frac, "overlap_fraction": overlap,
        "roi_overlap_fraction": roi_overlap,
        "target_coverage": coverage, "spatial_target_coverage": spatial_coverage,
        "area_target_coverage": area_coverage,
        "target_local_coverage": local_coverage,
        "target_extent_ratio": extent_ratio, "effective_target_coverage": effective_coverage,
        "crown_rms_mm": crown_rms,
        "median_roi_dist_mm": float(np.median(d[roi])) if roi.any() else None,
    }


def _energy(m: Dict[str, Any]) -> float:
    """Điểm ứng viên (lớn = tốt): số điểm khớp 1 mm ưu tiên, hòa thì RMS nhỏ hơn (như chấm điểm BSR)."""
    rms = m["surface_rms_mm"]
    return float(m["n_inliers"]) * (1.0 - 0.05 * min(float(rms) if rms is not None else 1.0, 1.0))


def _stability(
    t_star: np.ndarray, ios_p: np.ndarray, ios_n: np.ndarray, tree: cKDTree, dst_p: np.ndarray, dst_n: np.ndarray,
    sign: float, cfg: StabilityConfig,
) -> Dict[str, Any]:
    """Nhiễu loạn tư thế (dịch + xoay ngẫu nhiên có seed) rồi ICP lại; đo độ lệch so với T*."""
    rng = np.random.default_rng(cfg.seed)
    cen = _apply(t_star, ios_p).mean(axis=0)
    max_tr = max_rot = 0.0
    n_conv = 0
    starts = []
    for _ in range(cfg.n_starts):
        ax = rng.normal(size=3)
        ax /= np.linalg.norm(ax)
        ang = math.radians(cfg.max_perturb_rotation_deg) * rng.uniform(0.5, 1.0)
        v = rng.normal(size=3)
        v = v / np.linalg.norm(v) * cfg.max_perturb_translation_mm * rng.uniform(0.5, 1.0)
        r = Rotation.from_rotvec(ang * ax).as_matrix()
        d0 = np.eye(4)
        d0[:3, :3] = r
        d0[:3, 3] = cen - r @ cen + v
        starts.append(_compose_delta(d0, t_star))

    def restart(t0):
        t1, conv, *_ = reg._icp_single_sign(_apply(t0, ios_p), ios_n @ t0[:3, :3].T, dst_p, dst_n, tree, sign)
        return _compose_delta(t1, t0), conv

    for t_end, conv in reg._ordered_map(restart, starts):
        n_conv += int(conv)
        ang_dev = float(np.degrees(Rotation.from_matrix(t_end[:3, :3] @ t_star[:3, :3].T).magnitude()))
        tr_dev = float(np.linalg.norm(_apply(t_end, ios_p).mean(axis=0) - cen))
        max_tr, max_rot = max(max_tr, tr_dev), max(max_rot, ang_dev)
    return {"n_starts": int(cfg.n_starts), "n_converged": int(n_conv), "max_translation_dev_mm": max_tr,
            "max_rotation_dev_deg": max_rot}


_AUTO_SCALE_TIGHT_DIST_MM = 1.5
_AUTO_SCALE_MIN_OBS = 0.05
_AUTO_SCALE_ITERS = 6
_AUTO_SCALE_MAX_TRUST_RMS_MM = 0.50


def _mutual_scale_inliers(
    p_cur: np.ndarray,
    n_cur: np.ndarray,
    dst_pts: np.ndarray,
    dst_normals: np.ndarray,
    tree: cKDTree,
    normal_sign: float,
    max_dist_mm: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select mutually consistent forward/reverse normal-aligned inlier correspondences."""
    dists, idx = tree.query(p_cur, k=1)
    n_match = normal_sign * dst_normals[idx]
    cos_ang = np.einsum("ij,ij->i", n_cur, n_match)
    fwd = (dists < max_dist_mm) & (cos_ang >= reg._MIN_NORMAL_AGREEMENT)
    vidx = np.flatnonzero(fwd)
    valid = np.zeros(len(p_cur), dtype=bool)
    if len(vidx) < reg._SURFACE_SCALE_MIN_INLIERS:
        return valid, idx, n_match
    src_tree = cKDTree(p_cur)
    back_dists, back_idx = src_tree.query(dst_pts[idx[vidx]], k=1)
    back_cos = np.einsum("ij,ij->i", n_cur[back_idx], n_match[vidx])
    jump = np.linalg.norm(p_cur[back_idx] - p_cur[vidx], axis=1)
    ok_mutual = (
        (back_dists < max_dist_mm)
        & (back_cos >= reg._MIN_NORMAL_AGREEMENT)
        & (jump <= np.maximum(2.0 * dists[vidx], 1.0))
    )
    valid[vidx[ok_mutual]] = True
    return valid, idx, n_match


def _estimate_anisotropic_scales_mutual(
    pts_final: np.ndarray,
    normals_final: np.ndarray,
    dst_pts: np.ndarray,
    dst_normals: np.ndarray,
    tree: cKDTree,
    normal_sign: float,
    *,
    min_spread_ratio: float,
    max_dist_mm: float,
    max_trust_rms_mm: float,
) -> Optional[Tuple[float, ...]]:
    """Estimate all 3 principal anisotropic stretch/shear factors on mutually consistent inliers (full 6-DoF Schur, no 1.0 fabrication)."""
    if len(pts_final) < reg._SURFACE_SCALE_MIN_INLIERS or len(dst_pts) < reg._SURFACE_SCALE_MIN_INLIERS:
        return None

    def _mutual_inliers(pw: np.ndarray, nw: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        valid, idx, n_match = _mutual_scale_inliers(
            pw, nw, dst_pts, dst_normals, tree, normal_sign, max_dist_mm
        )
        if int(valid.sum()) < reg._SURFACE_SCALE_MIN_INLIERS:
            return None
        return pw[valid], dst_pts[idx[valid]], n_match[valid]

    return reg._solve_anisotropic_scales_core(
        pts_final.copy(),
        normals_final.copy(),
        dst_pts,
        tree,
        _mutual_inliers,
        min_spread_ratio=min_spread_ratio,
        max_dist_mm=max_dist_mm,
        max_trust_rms_mm=max_trust_rms_mm,
    )


def _estimate_auto_surface_scale(
    pts_final: np.ndarray,
    normals_final: np.ndarray,
    dst_pts: np.ndarray,
    dst_normals: np.ndarray,
    tree: cKDTree,
    normal_sign: float,
    *,
    gates: RegistrationConfig,
) -> Dict[str, Any]:
    """Estimate isotropic & anisotropic scale (d_cbct / d_ios) and observability without modifying pose."""
    info: Dict[str, Any] = {
        "scale_observable": False,
        "scale_observability": 0.0,
        "scale_condition_number": None,
        "scale_inliers": 0,
        "scale_spread_ratio": 0.0,
        "scale_post_plane_rms_mm": None,
        "isotropic_scale": None,
        "anisotropic_scale_min": None,
        "anisotropic_scale_max": None,
        "estimated_scale": None,
        "scale_deviation": None,
        "scale_reason": None,
    }
    min_spread = float(gates.min_landmark_spread_ratio)
    max_trust_rms = max(
        reg._SURFACE_SCALE_TRUST_MAX_RMS_MM,
        min(float(gates.max_surface_rms_mm), _AUTO_SCALE_MAX_TRUST_RMS_MM),
    )
    if len(pts_final) < reg._SURFACE_SCALE_MIN_INLIERS or len(dst_pts) < reg._SURFACE_SCALE_MIN_INLIERS:
        info["scale_reason"] = "insufficient_points"
        return info

    max_dist_mm = _AUTO_SCALE_TIGHT_DIST_MM
    v0, _, _ = _mutual_scale_inliers(
        pts_final, normals_final, dst_pts, dst_normals, tree, normal_sign, max_dist_mm
    )
    if int(v0.sum()) < reg._SURFACE_SCALE_MIN_INLIERS:
        max_dist_mm = reg._SURFACE_SCALE_MAX_DIST_MM

    p_cur = pts_final.copy()
    n_cur = normals_final.copy()
    s_acc = 1.0
    last_obs = 0.0
    last_cond: Optional[float] = None
    iso_failed_reason: Optional[str] = None

    for it in range(_AUTO_SCALE_ITERS):
        valid, idx, n_match = _mutual_scale_inliers(
            p_cur, n_cur, dst_pts, dst_normals, tree, normal_sign, max_dist_mm
        )
        n_valid = int(valid.sum())
        if n_valid < reg._SURFACE_SCALE_MIN_INLIERS:
            info["scale_inliers"] = n_valid
            iso_failed_reason = "insufficient_mutual_inliers"
            break
        p_in = p_cur[valid]
        q_in = dst_pts[idx[valid]]
        n_in = n_match[valid]
        spread = reg._landmark_spread_ratio(p_in)
        if it == 0 and spread < min_spread:
            info["scale_inliers"] = n_valid
            info["scale_spread_ratio"] = float(spread)
            iso_failed_reason = "insufficient_spatial_spread"
            break

        rhs = np.einsum("ij,ij->i", q_in - p_in, n_in)
        rhs_c = rhs - float(np.median(rhs))
        weights = reg._compute_irls_weights(rhs_c, use_tukey=(it >= 1))
        w_sum = float(np.sum(weights))
        if w_sum <= 1e-12 or int(np.sum(weights > 1e-6)) < reg._SURFACE_SCALE_MIN_INLIERS:
            info["scale_inliers"] = n_valid
            iso_failed_reason = "insufficient_inlier_weight"
            break

        centroid = np.sum(p_in * weights[:, None], axis=0) / w_sum
        dp = p_in - centroid[None, :]
        # Build the 8-DoF Jacobian in the intrinsic right-handed PCA frame for strict SE(3) invariance.
        _, _, vt_dp = np.linalg.svd(dp, full_matrices=False)
        v_basis = vt_dp.T.copy()
        if float(np.linalg.det(v_basis)) < 0.0:
            v_basis[:, -1] = -v_basis[:, -1]
        dp_loc = dp @ v_basis
        n_loc = n_in @ v_basis

        a_mat = np.hstack(
            (
                np.cross(dp_loc, n_loc),
                n_loc,
                np.einsum("ij,ij->i", dp_loc, n_loc)[:, None],
                np.ones((n_valid, 1), dtype=np.float64),
            )
        )
        sqrt_w = np.sqrt(np.maximum(weights, 0.0))
        aw = a_mat * sqrt_w[:, None]
        bw = rhs * sqrt_w
        col_norms = np.linalg.norm(aw, axis=0)
        if np.any(col_norms <= 1e-12):
            info["scale_inliers"] = n_valid
            info["scale_spread_ratio"] = float(spread)
            iso_failed_reason = "degenerate_jacobian"
            break
        u_norm = aw / col_norms[None, :]
        sv = np.linalg.svd(u_norm, compute_uv=False)
        if len(sv) < 8 or sv[-1] <= 1e-12:
            info["scale_inliers"] = n_valid
            info["scale_spread_ratio"] = float(spread)
            iso_failed_reason = "rank_deficient_jacobian"
            break
        cond = float(sv[0] / sv[-1])
        q_oth, _ = np.linalg.qr(u_norm[:, [0, 1, 2, 3, 4, 5, 7]])
        c_scale = u_norm[:, 6]
        obs = float(np.linalg.norm(c_scale - q_oth @ (q_oth.T @ c_scale)))
        last_obs = obs
        last_cond = cond
        if cond > reg._SURFACE_SCALE_MAX_COND or obs < _AUTO_SCALE_MIN_OBS:
            info["scale_inliers"] = n_valid
            info["scale_spread_ratio"] = float(spread)
            info["scale_condition_number"] = cond
            info["scale_observability"] = obs
            iso_failed_reason = "ill_conditioned_scale"
            break

        sol, _, rank, _ = np.linalg.lstsq(aw, bw, rcond=1e-6)
        if rank < 8 or not np.all(np.isfinite(sol)):
            iso_failed_reason = "lstsq_failed"
            break
        omega_loc = sol[:3]
        dt_loc = sol[3:6]
        if (
            float(np.linalg.norm(omega_loc)) > reg._ICP_MAX_ROT_STEP_RAD
            or float(np.linalg.norm(dt_loc)) > 2.0 * max_dist_mm
        ):
            iso_failed_reason = "unstable_step"
            break
        ds = float(np.clip(sol[6], -reg._SURFACE_SCALE_MAX_STEP, reg._SURFACE_SCALE_MAX_STEP))
        s_step = 1.0 + ds
        if s_step <= 0.1:
            iso_failed_reason = "invalid_scale_step"
            break
        omega = v_basis @ omega_loc
        dt = v_basis @ dt_loc
        r_delta = Rotation.from_rotvec(omega).as_matrix()
        p_cur = (s_step * ((p_cur - centroid[None, :]) @ r_delta.T)) + centroid[None, :] + dt[None, :]
        n_cur = n_cur @ r_delta.T
        s_acc *= s_step
        if abs(ds) < reg._SURFACE_SCALE_CONV_TOL:
            break

    iso_ok = False
    if iso_failed_reason is None and math.isfinite(s_acc) and s_acc > 0.0:
        valid_e, idx_e, n_em = _mutual_scale_inliers(
            p_cur, n_cur, dst_pts, dst_normals, tree, normal_sign, max_dist_mm
        )
        n_end = int(valid_e.sum())
        if n_end < reg._SURFACE_SCALE_MIN_INLIERS:
            info["scale_inliers"] = n_end
            iso_failed_reason = "insufficient_post_inliers"
        else:
            spread_end = reg._landmark_spread_ratio(p_cur[valid_e])
            info["scale_inliers"] = n_end
            info["scale_spread_ratio"] = float(spread_end)
            info["scale_observability"] = float(last_obs)
            info["scale_condition_number"] = last_cond
            if spread_end < min_spread:
                iso_failed_reason = "insufficient_post_spread"
            else:
                plane_res = np.einsum("ij,ij->i", dst_pts[idx_e[valid_e]] - p_cur[valid_e], n_em[valid_e])
                plane_res_c = plane_res - float(np.median(plane_res))
                w_end = reg._compute_irls_weights(plane_res_c, use_tukey=True)
                w_end_sum = float(np.sum(w_end))
                if w_end_sum <= 1e-12:
                    iso_failed_reason = "degenerate_post_weights"
                else:
                    post_rms = float(math.sqrt(float(np.sum(w_end * (plane_res_c ** 2)) / w_end_sum)))
                    info["scale_post_plane_rms_mm"] = post_rms
                    if math.isfinite(post_rms) and post_rms <= max_trust_rms:
                        iso_ok = True
                        info["isotropic_scale"] = float(s_acc)
                    else:
                        iso_failed_reason = "high_post_fit_residual"

    aniso_scales = _estimate_anisotropic_scales_mutual(
        pts_final,
        normals_final,
        dst_pts,
        dst_normals,
        tree,
        normal_sign,
        min_spread_ratio=min_spread,
        max_dist_mm=max_dist_mm,
        max_trust_rms_mm=max_trust_rms,
    )
    if aniso_scales is None and max_dist_mm < reg._SURFACE_SCALE_MAX_DIST_MM:
        aniso_scales = _estimate_anisotropic_scales_mutual(
            pts_final,
            normals_final,
            dst_pts,
            dst_normals,
            tree,
            normal_sign,
            min_spread_ratio=min_spread,
            max_dist_mm=reg._SURFACE_SCALE_MAX_DIST_MM,
            max_trust_rms_mm=max_trust_rms,
        )

    if aniso_scales is None:
        # Fail closed whenever 3D anisotropic scale cannot be certified:
        # only report an explicit scale_deviation violation if isotropic scale already exceeds the gate.
        if iso_ok:
            iso_only_dev = float(max(s_acc, 1.0 / s_acc) - 1.0)
            if iso_only_dev > float(gates.max_scale_deviation):
                info["scale_observable"] = True
                info["estimated_scale"] = float(s_acc)
                info["scale_deviation"] = iso_only_dev
                info["scale_reason"] = None
                return info
        info["scale_observable"] = False
        info["scale_reason"] = (
            (iso_failed_reason if not iso_ok else None) or "anisotropic_scale_unobservable"
        )
        return info

    info["anisotropic_scale_min"] = float(min(aniso_scales))
    info["anisotropic_scale_max"] = float(max(aniso_scales))

    est_scale: Optional[float] = float(s_acc) if iso_ok else None
    worst_aniso, aniso_dev = reg._worst_anisotropic_scale(aniso_scales)
    iso_dev = (max(est_scale, 1.0 / est_scale) - 1.0) if est_scale is not None else -1.0
    if aniso_dev > iso_dev + reg._ANISO_RECIPROCAL_TIE_TOL:
        est_scale = float(worst_aniso)

    assert est_scale is not None and est_scale > 0.0
    info["scale_observable"] = True
    info["estimated_scale"] = float(est_scale)
    info["scale_deviation"] = float(max(est_scale, 1.0 / est_scale) - 1.0)
    info["scale_reason"] = None
    return info


# ---------------------------------------------------------------------------
# Hàm chính
# ---------------------------------------------------------------------------

def _scanbody_symmetry_axes(
    v: np.ndarray, f: np.ndarray, pts: np.ndarray, nrm: np.ndarray
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Tập tâm & trục đối xứng ứng viên bất biến SO(3) và bất biến chia nhỏ lưới (tích phân bề mặt)."""
    c_vert = pts.mean(axis=0)
    centers: List[np.ndarray] = []
    raw_axes: List[np.ndarray] = []

    # 1) Tích phân bề mặt tam giác (bất biến tuyệt đối dưới mọi phép chia nhỏ mặt tam giác không đều)
    if len(f) > 0:
        tri = v[f]
        a_vec = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        areas = 0.5 * np.linalg.norm(a_vec, axis=1)
        tot_a = float(areas.sum())
        if tot_a > 1e-12:
            fc = tri.mean(axis=1)
            c_area = (areas[:, None] * fc).sum(axis=0) / tot_a
            centers.append(c_area)
            raw_axes.append(c_area - c_vert)

            # Tensor pháp tuyến mặt tích phân theo diện tích: sum A_f n_f n_f^T (bất biến chia lưới 100%)
            fn = a_vec / np.where(areas > 1e-12, 2.0 * areas, 1.0)[:, None]
            mat_fn = (fn * areas[:, None]).T @ fn
            _, vfn = np.linalg.eigh(0.5 * (mat_fn + mat_fn.T))
            for col in range(3):
                raw_axes.append(vfn[:, col])

            # Hiệp phương sai bề mặt liên tục chính xác trên từng tam giác:
            # int_T q q^T dA = (A_T / 12) * (q0 q0^T + q1 q1^T + q2 q2^T + 9 qc qc^T)
            q0 = tri[:, 0] - c_area
            q1 = tri[:, 1] - c_area
            q2 = tri[:, 2] - c_area
            qc = fc - c_area
            w12 = areas / 12.0
            mat_surf = (
                (q0 * w12[:, None]).T @ q0
                + (q1 * w12[:, None]).T @ q1
                + (q2 * w12[:, None]).T @ q2
                + (qc * (9.0 * w12)[:, None]).T @ qc
            )
            _, vsurf = np.linalg.eigh(0.5 * (mat_surf + mat_surf.T))
            for col in range(3):
                raw_axes.append(vsurf[:, col])

            # Cầu phương Dunavant 4 điểm bậc 3 chính xác cho lưỡng cực bề mặt int_S ||q||^2 q dA
            p_d1 = 0.6 * q0 + 0.2 * q1 + 0.2 * q2
            p_d2 = 0.2 * q0 + 0.6 * q1 + 0.2 * q2
            p_d3 = 0.2 * q0 + 0.2 * q1 + 0.6 * q2
            dip_surf = (
                (-27.0 / 48.0) * ((areas * np.sum(qc * qc, axis=1))[:, None] * qc).sum(axis=0)
                + (25.0 / 48.0) * ((areas * np.sum(p_d1 * p_d1, axis=1))[:, None] * p_d1).sum(axis=0)
                + (25.0 / 48.0) * ((areas * np.sum(p_d2 * p_d2, axis=1))[:, None] * p_d2).sum(axis=0)
                + (25.0 / 48.0) * ((areas * np.sum(p_d3 * p_d3, axis=1))[:, None] * p_d3).sum(axis=0)
            )
            raw_axes.append(dip_surf)

    if not centers or float(np.linalg.norm(c_vert - centers[0])) > 1e-6:
        centers.append(c_vert)

    # 2) Mô-men theo đỉnh (bổ trợ khi lưới đều hoặc không có mặt)
    q = pts - c_vert
    r2 = np.sum(q * q, axis=1)
    for mat in (
        q.T @ q,
        nrm.T @ nrm,
        (q * r2[:, None]).T @ q,
    ):
        _, vecs = np.linalg.eigh(0.5 * (mat + mat.T))
        for col in range(3):
            raw_axes.append(vecs[:, col])
    raw_axes.append((r2[:, None] * q).sum(axis=0))
    raw_axes.append(((r2 * r2)[:, None] * q).sum(axis=0))
    raw_axes.append((np.einsum("ij,ij->i", q, nrm)[:, None] * q).sum(axis=0))

    # Loại trùng lặp trục (đến dấu ±) trong ngưỡng 0.5 độ
    cos_dup = math.cos(math.radians(0.5))
    axes: List[np.ndarray] = []
    for vec in raw_axes:
        norm = float(np.linalg.norm(vec))
        if not math.isfinite(norm) or norm <= 1e-9:
            continue
        u = vec / norm
        if all(abs(float(np.dot(u, ex))) < cos_dup for ex in axes):
            axes.append(u)
    return centers, axes


def propose_ios_to_cbct(
    ios_vertices: np.ndarray,
    ios_faces: np.ndarray,
    target_points: np.ndarray,
    target_normals: np.ndarray,
    *,
    config: AutoRegConfig,
    gates: RegistrationConfig,
    stability: StabilityConfig,
    triplet_params: Optional[Dict[str, Any]] = None,
    teeth_ios: Optional[reg.ToothCenters] = None,
    teeth_cbct: Optional[reg.ToothCenters] = None,
    tooth_jaw: Optional[str] = None,
    scanbody: Optional[ScanbodyFeatures] = None,
) -> AutoRegProposal:
    """Đề xuất tư thế IOS->CBCT_LPS không cần landmark. Luôn ``draft_ai``; ``UNKNOWN`` khi không đủ tin cậy."""
    _validate_cfg(config, supplied_features=teeth_ios is not None or scanbody is not None)
    reg._validate_config(gates)
    _validate_stability_config(stability, has_poi=False)
    v, f = reg._validate_mesh(ios_vertices, ios_faces, "ios")
    dst_p_all, dst_n_all, dst_valid = _pts_nrm(target_points, target_normals, "target")
    dst_p = dst_p_all[dst_valid]
    dst_n = dst_n_all[dst_valid]
    tooth_seed = None
    scan_seed = None
    if scanbody is not None:
        if any(x is not None for x in (teeth_ios, teeth_cbct, tooth_jaw)):
            raise AutoRegError("Conflicting initialization modes")
        if not dst_valid.all():
            raise AutoRegError("Scanbody target normals lost vertex correspondence")
        try:
            scan_seed, scan_info = _scanbody_seed(v, f, dst_p, scanbody, config, gates)
        except RegistrationError as exc:
            return AutoRegProposal(STATUS_UNKNOWN, REVIEW_STATUS, None, None, (str(exc),), {}, {}, "scanbody")
    crop = None
    if teeth_ios is not None or teeth_cbct is not None or tooth_jaw is not None:
        if teeth_ios is None or teeth_cbct is None or tooth_jaw is None:
            raise AutoRegError("Missing tooth centers or expected jaw")
        try:
            tooth_seed, centers, target_centers = reg.tooth_initial_pose(
                teeth_ios, teeth_cbct, jaw=tooth_jaw, config=gates,
            )
        except reg._AmbiguousToothPose as exc:
            return AutoRegProposal(STATUS_UNKNOWN, REVIEW_STATUS, None, None, (str(exc),), {}, {}, "tooth_id")
        except RegistrationError as exc:
            raise AutoRegError(str(exc)) from exc
        # BSR 140b6f660: cắt hộp khởi tạo trong hệ trục cục bộ của mặt phẳng tâm răng (bất biến tuyệt đối SO(3)).
        # Crop only for initialization. Coverage and QC retain the whole target.
        below, above = (7.5, 30.0) if tooth_jaw == "upper" else (30.0, 7.5)
        c_tc, vt_tc = _canonical_pca_frame(target_centers)
        e_sup = vt_tc[2].copy()
        arch_order = (
            (18, 17, 16, 15, 14, 13, 12, 11, 21, 22, 23, 24, 25, 26, 27, 28)
            if tooth_jaw == "upper"
            else (48, 47, 46, 45, 44, 43, 42, 41, 31, 32, 33, 34, 35, 36, 37, 38)
        )
        rank_map = {fid: r for r, fid in enumerate(arch_order)}
        cbct_fdis = list(teeth_cbct.fdi)
        cbct_pts = np.asarray(teeth_cbct.points, dtype=np.float64)
        quads = {int(fid) // 10 for fid in cbct_fdis}
        oriented = False
        if len(quads) >= 2 and all(int(fid) in rank_map for fid in cbct_fdis):
            ord_idx = sorted(range(len(cbct_fdis)), key=lambda k: rank_map[int(cbct_fdis[k])])
            p_ord = cbct_pts[ord_idx]
            area_vec = np.zeros(3, dtype=np.float64)
            for k in range(len(p_ord) - 1):
                area_vec += np.cross(p_ord[k] - c_tc, p_ord[k + 1] - c_tc)
            a_norm = float(np.linalg.norm(area_vec))
            if a_norm > 1e-6 and abs(float(np.dot(area_vec, e_sup))) > 1e-3 * a_norm:
                if float(np.dot(area_vec, e_sup)) < 0.0:
                    e_sup = -e_sup
                oriented = True
        if not oriented:
            # Nhánh cung một bên: căn theo bất đối xứng biên / khối tâm / mô-men bậc 3 quanh target_centers (SO(3)).
            lat_tc = (target_centers - c_tc) @ vt_tc[:2].T
            lat_dst = (dst_p_all - c_tc) @ vt_tc[:2].T
            near_lat = ((lat_dst >= lat_tc.min(0) - 25.0) & (lat_dst <= lat_tc.max(0) + 25.0)).all(axis=1)
            if near_lat.any():
                z_rel = (dst_p_all[near_lat] - c_tc) @ e_sup
                want_pos = tooth_jaw == "upper"
                pos_ext = float(np.percentile(z_rel, 98.0))
                neg_ext = float(-np.percentile(z_rel, 2.0))
                if abs(pos_ext - neg_ext) > 1.0:
                    if (pos_ext < neg_ext) == want_pos:
                        e_sup = -e_sup
                    oriented = True
                else:
                    mean_z = float(np.mean(z_rel))
                    if abs(mean_z) > 0.25:
                        if (mean_z < 0.0) == want_pos:
                            e_sup = -e_sup
                        oriented = True
                    else:
                        abs_m3 = float(np.mean(np.abs(z_rel) ** 3))
                        m3_z = float(np.mean(z_rel ** 3))
                        if abs_m3 > 1e-6 and abs(m3_z) > 1e-3 * abs_m3:
                            if (m3_z < 0.0) == want_pos:
                                e_sup = -e_sup
                            oriented = True
        if not oriented:
            # Hai phía hoàn toàn đối xứng theo e_sup -> cắt đối xứng để giữ bất biến SO(3) tuyệt đối (không dùng Z thế giới).
            sym_pad = max(below, above)
            below, above = sym_pad, sym_pad
        e_u = vt_tc[0]
        e_v = np.cross(e_sup, e_u)
        e_v /= np.linalg.norm(e_v)
        arch_frame = np.stack((e_u, e_v, e_sup))
        loc_tc = (target_centers - c_tc) @ arch_frame.T
        loc_dst = (dst_p - c_tc) @ arch_frame.T
        lo = loc_tc.min(0) - [25.0, 25.0, below]
        hi = loc_tc.max(0) + [25.0, 25.0, above]
        crop = ((loc_dst >= lo) & (loc_dst <= hi)).all(axis=1)
        if crop.sum() < 100:
            raise AutoRegError("Insufficient target after tooth crop")
    secs: Dict[str, float] = {}
    notes: List[str] = []
    rng = np.random.default_rng(config.seed)

    t0 = time.perf_counter()
    nrm_all = reg._compute_vertex_normals(v, f)
    okn = np.linalg.norm(nrm_all, axis=1) > 1e-9
    if int(okn.sum()) < 100:
        raise AutoRegError("Lưới IOS suy biến")
    ios_p_all, ios_n_all = v[okn], nrm_all[okn] / np.linalg.norm(nrm_all[okn], axis=1)[:, None]
    ci = _grid_sample(ios_p_all, config.coarse_ios_points, rng)
    fi = _grid_sample(ios_p_all, config.final_ios_points, rng)
    coarse_p, coarse_n = (dst_p[crop], dst_n[crop]) if crop is not None else (dst_p, dst_n)
    cd = _grid_sample(coarse_p, config.coarse_target_points, rng)
    ios_c, ios_cn = ios_p_all[ci], ios_n_all[ci]
    ios_f_p, ios_f_n = ios_p_all[fi], ios_n_all[fi]
    dst_c, dst_cn = coarse_p[cd], coarse_n[cd]
    tree_c = cKDTree(dst_c)
    tree = cKDTree(dst_p)
    secs["prepare"] = time.perf_counter() - t0

    pool: List[Tuple[str, np.ndarray, float, float]] = []
    branch_info: Dict[str, Any] = {}
    if tooth_seed is not None or scan_seed is not None:
        if tooth_seed is not None:
            branch, seed = "tooth_id", tooth_seed
            branch_info[branch] = {"pairs": len(centers), "crop_points": len(coarse_p)}
        else:
            branch, seed = "scanbody", scan_seed
            branch_info[branch] = scan_info
        p = _apply(seed, ios_c)
        n = ios_cn @ seed[:3, :3].T
        sign = min((1.0, -1.0), key=lambda s: _trimmed_score(
            p, n, tree_c, dst_cn, config.coarse_trim_fraction, s))
        pool.append((branch, seed, sign, _trimmed_score(
            p, n, tree_c, dst_cn, config.coarse_trim_fraction, sign)))
    elif config.use_pca_yaw:
        t1 = time.perf_counter()
        best_signs = []
        scores = _yaw_scores(ios_c, ios_cn, dst_c, dst_cn, tree_c, config, (1.0, -1.0))
        for sign in (1.0, -1.0):
            cands = _pca_yaw_candidates(ios_c, ios_cn, dst_c, dst_cn, tree_c, config, sign, coarse=scores[sign])
            best_signs.append((cands[0][0] if cands else float("inf"), sign, cands))
        best_signs.sort(key=lambda x: x[0])
        for _, sign, cands in best_signs[:1]:
            pool.extend(("pca_yaw", c[1], sign, c[0]) for c in cands[: config.n_stage_c])
        branch_info["pca_yaw_sign"] = best_signs[0][1]
        branch_info["pca_yaw_best_trimmed_mm"] = float(best_signs[0][0])
        secs["coarse_pca_yaw"] = time.perf_counter() - t1
    if config.use_bsr_triplet and tooth_seed is None and scan_seed is None:
        if triplet_params is None:
            raise AutoRegError("use_bsr_triplet=True cần triplet_params (preset BSR)")
        t1 = time.perf_counter()
        try:
            cands, info = _triplet_candidates(v, f, dst_p, dst_n, triplet_params, ios_c, ios_cn)
            stages = ((12.0, 8), (6.0, 8), (3.0, 8))

            def refine_triplet(c):
                best_c = None
                for sg in (1.0, -1.0):
                    t2 = _short_icp(ios_c, ios_cn, c, tree_c, dst_c, dst_cn, sg, stages, trim_cap=config.coarse_trim_fraction)
                    if t2 is None:
                        continue
                    s2 = _trimmed_score(_apply(t2, ios_c), ios_cn @ t2[:3, :3].T, tree_c, dst_cn,
                                        config.coarse_trim_fraction, sg)
                    if best_c is None or s2 < best_c[0]:
                        best_c = (s2, t2, sg)
                return best_c

            for best_c in reg._ordered_map(refine_triplet, cands):
                if best_c is not None:
                    pool.append(("bsr_triplet", best_c[1], best_c[2], best_c[0]))
            branch_info["bsr_triplet"] = info
        except reg_init_triplet.TripletInitError as exc:
            branch_info["bsr_triplet"] = {"ok": False, "reason": str(exc)}
        secs["coarse_bsr_triplet"] = time.perf_counter() - t1

    refined: List[Tuple[float, str, np.ndarray, Dict[str, Any], float]] = []
    t1 = time.perf_counter()
    pool.sort(key=lambda x: x[3])
    chosen_pool: List[Tuple[str, np.ndarray, float, float]] = []
    probe0 = ios_c[:: max(len(ios_c) // 300, 1)]
    for item in pool:
        if all(_pose_angle(item[1], c[1]) >= 2.0 or _pose_shift(item[1], c[1], probe0) >= 1.0
               for c in chosen_pool):
            chosen_pool.append(item)
        if len(chosen_pool) >= config.n_stage_c:
            break

    def refine_pose(item):
        src, t_init, sign, _sc = item
        p0 = _apply(t_init, ios_f_p)
        n0 = ios_f_n @ t_init[:3, :3].T
        t_icp, conv, *_ = reg._icp_single_sign(p0, n0, dst_p, dst_n, tree, sign)
        return src, t_init, sign, _compose_delta(t_icp, t_init), conv

    # Keep the shared coverage cache and ranking serial.
    measure_cache: Dict[str, Any] = {}
    for src, t_init, sign, t_end, conv in reg._ordered_map(refine_pose, chosen_pool):
        m = _measure(
            t_end, ios_f_p, ios_f_n, tree, dst_p, dst_n, sign, config, measure_cache,
            full_dst_p=dst_p_all, full_dst_n=dst_n_all,
        )
        m["converged"] = bool(conv)
        m["rotation_weight_3deg"] = reg.rotation_penalty(t_init, t_end, threshold_deg=3)
        m["rotation_weight_15deg"] = reg.rotation_penalty(t_init, t_end, threshold_deg=15)
        refined.append((_energy(m), src, t_end, m, sign))
    secs["icp_refine"] = time.perf_counter() - t1
    refined.sort(key=lambda x: -x[0])
    if not refined:
        return AutoRegProposal(STATUS_UNKNOWN, REVIEW_STATUS, None, None, ("khong_co_ung_vien",), {"branches": branch_info}, secs, "none")
    best = refined[0]
    best_energy, best_src, t_best, m_best, sign_best = best

    reasons: List[str] = []
    if tooth_seed is not None:
        drift = np.linalg.norm(_apply(t_best, centers) - _apply(tooth_seed, centers), axis=1)
        residual = np.linalg.norm(_apply(t_best, centers) - target_centers, axis=1)
        m_best["tooth_max_drift_mm"] = float(drift.max())
        m_best["tooth_max_residual_mm"] = float(residual.max())
        if max(drift.max(), residual.max()) > gates.max_landmark_drift_mm:
            reasons.append("tooth_landmark_drift")
    if scan_seed is not None:
        # Even apparently unique descriptors can belong to a symmetric body, including
        # isotropic-covariance shapes (sigma_z == sigma_x) or unevenly subdivided meshes where
        # vertex average drifts off the symmetry axis. Probe C_k (k=2..6) around area-weighted
        # and vertex centers using subdivision-invariant surface-integral axes + ICP refinement.
        sym_centers, axes = _scanbody_symmetry_axes(v, f, ios_p_all, ios_n_all)
        sym_veto = None
        top_sym_cands: List[Tuple[float, int, np.ndarray]] = []
        for order_k in (2, 3, 4, 5, 6):
            angle_rad = 2.0 * math.pi / float(order_k)
            for cen_s in sym_centers:
                for axis in axes:
                    turn = np.eye(4)
                    turn[:3, :3] = Rotation.from_rotvec(angle_rad * axis).as_matrix()
                    turn[:3, 3] = cen_s - turn[:3, :3] @ cen_s
                    alt = _compose_delta(t_best, turn)
                    other = _measure(
                        alt, ios_f_p, ios_f_n, tree, dst_p, dst_n, sign_best, config, measure_cache,
                        full_dst_p=dst_p_all, full_dst_n=dst_n_all,
                    )
                    e_alt = _energy(other)
                    top_sym_cands.append((e_alt, order_k, alt))
                    if e_alt >= config.ambiguity_score_ratio * best_energy:
                        if order_k == 2:
                            sym_veto = "mo_ho: scanbody half-turn"
                        else:
                            sym_veto = "mo_ho: scanbody %d-fold symmetry (%d deg)" % (order_k, 360 // order_k)
                        break
                if sym_veto is not None:
                    break
            if sym_veto is not None:
                reasons.append(sym_veto)
                break
        if sym_veto is None:
            # Tinh chỉnh ICP ngắn trên các ứng viên đối xứng tốt nhất + quét bán cầu cục bộ quanh trọng tâm diện tích.
            cen_primary = sym_centers[0]
            probe_sb = ios_f_p[:: max(len(ios_f_p) // 300, 1)]
            top_sym_cands.sort(key=lambda item: -item[0])
            for _e0, order_k, alt0 in top_sym_cands[:3]:
                p0 = _apply(alt0, ios_f_p)
                n0 = ios_f_n @ alt0[:3, :3].T
                t_icp_s, _cv_s, _f_s, _r_s, _n_s = reg._icp_single_sign(p0, n0, dst_p, dst_n, tree, sign_best)
                alt_ref = _compose_delta(t_icp_s, alt0)
                ang_s, shift_s = _pose_separation(alt_ref, t_best, probe_sb)
                if ang_s < config.distinct_angle_deg and shift_s < config.distinct_shift_mm:
                    continue
                other = _measure(
                    alt_ref, ios_f_p, ios_f_n, tree, dst_p, dst_n, sign_best, config, measure_cache,
                    full_dst_p=dst_p_all, full_dst_n=dst_n_all,
                )
                if _energy(other) >= config.ambiguity_score_ratio * best_energy:
                    sym_veto = (
                        "mo_ho: scanbody half-turn"
                        if order_k == 2
                        else "mo_ho: scanbody %d-fold symmetry (%d deg)" % (order_k, 360 // order_k)
                    )
                    reasons.append(sym_veto)
                    break
        if sym_veto is None:
            _, base_fr = _canonical_pca_frame(ios_p_all)
            cen_primary = sym_centers[0]
            golden = (1.0 + math.sqrt(5.0)) * 0.5
            hemi_dirs = []
            n_hemi = 20
            for idx_h in range(n_hemi):
                z_h = (idx_h + 0.5) / float(n_hemi)
                r_h = math.sqrt(max(0.0, 1.0 - z_h * z_h))
                phi_h = 2.0 * math.pi * idx_h / golden
                u_loc = np.array([r_h * math.cos(phi_h), r_h * math.sin(phi_h), z_h], dtype=np.float64)
                hemi_dirs.append(base_fr.T @ u_loc)
            coarse_sym: List[Tuple[float, int, np.ndarray]] = []
            for order_k in (2, 3, 4, 5, 6):
                angle_rad = 2.0 * math.pi / float(order_k)
                for axis in hemi_dirs:
                    turn = np.eye(4)
                    turn[:3, :3] = Rotation.from_rotvec(angle_rad * axis).as_matrix()
                    turn[:3, 3] = cen_primary - turn[:3, :3] @ cen_primary
                    alt = _compose_delta(t_best, turn)
                    sc = _trimmed_score(
                        _apply(alt, ios_c), ios_cn @ alt[:3, :3].T, tree_c, dst_cn,
                        config.coarse_trim_fraction, sign_best,
                    )
                    coarse_sym.append((sc, order_k, alt))
            coarse_sym.sort(key=lambda item: item[0])
            probe_sb = ios_f_p[:: max(len(ios_f_p) // 300, 1)]
            for _sc, order_k, alt0 in coarse_sym[:3]:
                p0 = _apply(alt0, ios_f_p)
                n0 = ios_f_n @ alt0[:3, :3].T
                t_icp_s, _cv_s, _f_s, _r_s, _n_s = reg._icp_single_sign(p0, n0, dst_p, dst_n, tree, sign_best)
                alt_ref = _compose_delta(t_icp_s, alt0)
                ang_s, shift_s = _pose_separation(alt_ref, t_best, probe_sb)
                if ang_s < config.distinct_angle_deg and shift_s < config.distinct_shift_mm:
                    continue
                other = _measure(
                    alt_ref, ios_f_p, ios_f_n, tree, dst_p, dst_n, sign_best, config, measure_cache,
                    full_dst_p=dst_p_all, full_dst_n=dst_n_all,
                )
                if _energy(other) >= config.ambiguity_score_ratio * best_energy:
                    if order_k == 2:
                        reasons.append("mo_ho: scanbody half-turn")
                    else:
                        reasons.append("mo_ho: scanbody %d-fold symmetry (%d deg)" % (order_k, 360 // order_k))
                    break
    # mơ hồ: ứng viên khác xa có điểm gần ngang
    probe = ios_f_p[:: max(len(ios_f_p) // 400, 1)]
    second = None
    for e, s, t, m, sg in refined[1:]:
        ang, shift = _pose_separation(t, t_best, probe)
        if ang >= config.distinct_angle_deg or shift >= config.distinct_shift_mm:
            second = (e, s, ang, shift)
            break
    ratio2 = (second[0] / best_energy) if second and best_energy > 0 else 0.0
    if second is not None and ratio2 >= config.ambiguity_score_ratio:
        reasons.append("mo_ho: ung vien khac xa (%.1f do, %.1f mm) co diem %.2f x hang 1" % (second[2], second[3], ratio2))

    # kiểm gương (toàn cục + 3 mặt phẳng phản chiếu cục bộ tại tư thế t_best cho mảnh góc tư hàm)
    mirror_ratio = None
    if config.check_mirror:
        t1 = time.perf_counter()
        cen = ios_c.mean(axis=0)
        mir = np.diag([-1.0, 1.0, 1.0])
        mp = (ios_c - cen) @ mir.T + cen
        mn = ios_cn @ mir.T
        mc = _pca_yaw_candidates(mp, mn, dst_c, dst_cn, tree_c, config, sign_best)
        mf = (ios_f_p - cen) @ mir.T + cen
        mfn = ios_f_n @ mir.T
        c_ios, vt_ios = _pca_frame(ios_f_p)
        c_mir = (c_ios - cen) @ mir.T + cen
        mir_seeds: List[np.ndarray] = [tm for _, tm in mc[:3]]
        for ax_k in vt_ios:
            r_refl = np.eye(3) - 2.0 * np.outer(ax_k, ax_k)
            r_prop = r_refl @ mir  # det = (-1) * (-1) = +1
            t_loc = np.eye(4)
            t_loc[:3, :3] = r_prop
            t_loc[:3, 3] = c_ios - r_prop @ c_mir
            mir_seeds.append(_compose_delta(t_best, t_loc))

        def mirror_inliers(tm):
            p0 = _apply(tm, mf)
            n0 = mfn @ tm[:3, :3].T
            return int(reg._icp_single_sign(p0, n0, dst_p, dst_n, tree, sign_best)[-1])

        best_m = max(reg._ordered_map(mirror_inliers, mir_seeds), default=0)
        mirror_ratio = best_m / max(int(m_best["n_inliers"]), 1)
        if mirror_ratio >= config.mirror_score_ratio:
            reasons.append("nghi_guong: IOS phan chieu khop %.2f x hang 1" % mirror_ratio)
        secs["mirror_check"] = time.perf_counter() - t1

    # ngưỡng cổng
    if m_best["surface_rms_mm"] is None:
        reasons.append("rms_khong_tinh_duoc")
    else:
        # RMS đo trên điểm khớp (đúng định nghĩa cổng ivn.reg); ngưỡng cổng bề mặt
        if m_best["surface_rms_mm"] > gates.max_surface_rms_mm:
            reasons.append("surface_rms %.3f > %.3f mm" % (m_best["surface_rms_mm"], gates.max_surface_rms_mm))
    if m_best["overlap_fraction"] < config.min_overlap_fraction:
        reasons.append("overlap %.3f < %.3f" % (m_best["overlap_fraction"], config.min_overlap_fraction))
    if m_best["target_coverage"] < config.min_target_coverage:
        reasons.append("target_coverage %.3f < %.3f" % (m_best["target_coverage"], config.min_target_coverage))
    if m_best["spatial_target_coverage"] < config.min_target_coverage:
        reasons.append(
            "spatial_target_coverage %.3f < %.3f"
            % (m_best["spatial_target_coverage"], config.min_target_coverage)
        )
    if m_best["area_target_coverage"] < config.min_target_coverage:
        reasons.append(
            "area_target_coverage %.3f < %.3f"
            % (m_best["area_target_coverage"], config.min_target_coverage)
        )
    if m_best["effective_target_coverage"] < config.min_target_coverage:
        reasons.append(
            "effective_target_coverage %.3f < %.3f"
            % (m_best["effective_target_coverage"], config.min_target_coverage)
        )
    if m_best["fitness"] < gates.min_icp_fitness:
        reasons.append("fitness %.3f < min_icp_fitness %.3f" % (m_best["fitness"], gates.min_icp_fitness))
    if not m_best.get("converged", False):
        reasons.append("icp_khong_hoi_tu")

    t1 = time.perf_counter()
    scale_info = _estimate_auto_surface_scale(
        _apply(t_best, ios_f_p),
        ios_f_n @ t_best[:3, :3].T,
        dst_p,
        dst_n,
        tree,
        sign_best,
        gates=gates,
    )
    secs["scale_check"] = time.perf_counter() - t1
    if (
        not scale_info["scale_observable"]
        or scale_info["estimated_scale"] is None
        or scale_info["scale_deviation"] is None
    ):
        reasons.append(
            "scale_unobservable: %s" % (scale_info.get("scale_reason") or "insufficient_evidence")
        )
    elif scale_info["scale_deviation"] > float(gates.max_scale_deviation):
        reasons.append(
            "scale_deviation %.4f > %.4f (scale=%.5f)"
            % (scale_info["scale_deviation"], float(gates.max_scale_deviation), scale_info["estimated_scale"])
        )

    t1 = time.perf_counter()
    stab = _stability(t_best, ios_f_p, ios_f_n, tree, dst_p, dst_n, sign_best, stability)
    secs["stability"] = time.perf_counter() - t1
    if stab["max_translation_dev_mm"] > stability.max_dispersion_translation_mm:
        reasons.append("on_dinh: lech dich %.3f > %.3f mm" % (stab["max_translation_dev_mm"],
                                                             stability.max_dispersion_translation_mm))
    if stab["max_rotation_dev_deg"] > stability.max_dispersion_rotation_deg:
        reasons.append("on_dinh: lech xoay %.3f > %.3f do" % (stab["max_rotation_dev_deg"],
                                                             stability.max_dispersion_rotation_deg))
    if stab["n_converged"] != stab["n_starts"]:
        reasons.append("on_dinh: ICP nhieu loan khong hoi tu %d/%d" % (stab["n_converged"], stab["n_starts"]))

    metrics = dict(m_best)
    metrics.update(scale_info)
    metrics.update({
        "icp_normal_sign": sign_best, "chosen_branch": best_src, "second_energy_ratio": ratio2,
        "second_separation_deg": None if second is None else second[2],
        "second_separation_mm": None if second is None else second[3],
        "mirror_ratio": mirror_ratio, "n_pool": len(pool), "stability": stab, "branches": branch_info,
        "ios_points_final": int(len(ios_f_p)), "target_points": int(len(dst_p_all)),
        "target_valid_normal_points": int(len(dst_p)),
        "ios_extent_mm": (v.max(axis=0) - v.min(axis=0)).tolist(),
    })
    status = STATUS_UNKNOWN if reasons else STATUS_ESTIMATED
    secs["total"] = float(sum(val for key, val in secs.items() if key != "total"))
    return AutoRegProposal(
        status, REVIEW_STATUS, None if reasons else t_best, t_best, tuple(reasons), metrics, secs, best_src,
        tuple(notes),
    )


# ---------------------------------------------------------------------------
# V2-83: Đăng ký Dual-Scan bằng hạt cản quang cho hàm mất răng toàn bộ
# ---------------------------------------------------------------------------

_DUAL_SCAN_MAX_COORD_MM = 1e100
_DUAL_SCAN_COINCIDENT_MM = 1e-4
_DUAL_SCAN_MAX_TUPLE_MATCHES = 6000
_TETRA_PERMS_24 = tuple(permutations(range(4)))
_TETRA_PAIR_A = np.array([0, 0, 0, 1, 1, 2], dtype=np.int64)
_TETRA_PAIR_B = np.array([1, 2, 3, 2, 3, 3], dtype=np.int64)


def _require_dual_float(val: Any, name: str, *, allow_zero: bool = False) -> float:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise AutoRegError(f"{name}: cần số thực hữu hạn (không chấp nhận bool)")
    try:
        out = float(val)
    except (TypeError, ValueError, OverflowError) as exc:
        raise AutoRegError(f"{name}: số thực tràn hoặc không hợp lệ") from exc
    if not math.isfinite(out) or (out < 0.0 if allow_zero else out <= 0.0):
        op = ">=" if allow_zero else ">"
        raise AutoRegError(f"{name}: cần số thực hữu hạn {op} 0, nhận {out!r}")
    return out


def _require_dual_int(val: Any, name: str, *, minimum: int, maximum: Optional[int] = None) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise AutoRegError(f"{name}: cần số nguyên (không chấp nhận bool)")
    try:
        out = int(val)
    except (TypeError, ValueError, OverflowError) as exc:
        raise AutoRegError(f"{name}: số nguyên không hợp lệ") from exc
    if out < minimum or (maximum is not None and out > maximum):
        bound_desc = f">= {minimum}" if maximum is None else f"trong [{minimum}, {maximum}]"
        raise AutoRegError(f"{name}: cần số nguyên {bound_desc}, nhận {out}")
    return out


def _validate_dual_scan_cloud(arr: Any, name: str, *, min_count: int, max_count: int) -> np.ndarray:
    if (
        isinstance(arr, (str, bytes, bytearray, Mapping, set, frozenset))
        or np.ma.isMaskedArray(arr)
        or not isinstance(arr, Iterable)
    ):
        raise AutoRegError(f"{name}: phải là mảng tọa độ 3D số thực (N, 3)")
    obj = _materialize_iterators(arr)
    if _contains_bool(obj):
        raise AutoRegError(f"{name}: không được chứa phần tử kiểu bool")
    if isinstance(obj, np.ndarray):
        if obj.dtype == object:
            for elem in obj.flat:
                if isinstance(elem, (bool, np.bool_)) or not isinstance(elem, (int, float, np.integer, np.floating)):
                    raise AutoRegError(f"{name}: chứa phần tử không phải số thực")
        elif obj.dtype.kind not in "iuf":
            raise AutoRegError(f"{name}: kiểu dữ liệu phải là số thực")
    else:
        rows = list(obj)
        for row in rows:
            if (
                isinstance(row, (str, bytes, bytearray, Mapping, set, frozenset))
                or np.ma.isMaskedArray(row)
                or not isinstance(row, Iterable)
            ):
                raise AutoRegError(f"{name}: mỗi điểm phải là 3 tọa độ số thực")
            cols = list(row)
            if len(cols) != 3:
                raise AutoRegError(f"{name}: phải có shape (N, 3)")
            for elem in cols:
                if isinstance(elem, (bool, np.bool_)) or not isinstance(elem, (int, float, np.integer, np.floating)):
                    raise AutoRegError(f"{name}: chứa phần tử không phải số thực")
        obj = rows

    try:
        pts = np.ascontiguousarray(np.asarray(obj, dtype=np.float64), dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise AutoRegError(f"{name}: không chuyển được sang mảng float64 hữu hạn") from exc
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise AutoRegError(f"{name}: phải có shape (N, 3), nhận {pts.shape}")
    if len(pts) < min_count or len(pts) > max_count:
        raise AutoRegError(f"{name}: cần từ {min_count} đến {max_count} tâm hạt cản quang, nhận {len(pts)}")
    if not np.all(np.isfinite(pts)):
        raise AutoRegError(f"{name}: chứa NaN hoặc Inf")
    if float(np.max(np.abs(pts))) > _DUAL_SCAN_MAX_COORD_MM:
        raise AutoRegError(f"{name}: tọa độ tràn giới hạn an toàn số học float64")
    d_nn = cKDTree(pts).query(pts, k=2)[0][:, 1]
    if np.any(d_nn <= _DUAL_SCAN_COINCIDENT_MM):
        raise AutoRegError(f"{name}: có tâm hạt trùng nhau (<= {_DUAL_SCAN_COINCIDENT_MM} mm)")
    return pts


def _fit_o3_procrustes(src: np.ndarray, dst: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Khớp trực giao O(3) (cho phép det = ±1 để phát hiện phản xạ gương & đối xứng phi thủ tính)."""
    src_mean = np.mean(src, axis=0)
    dst_mean = np.mean(dst, axis=0)
    src_c = src - src_mean
    dst_c = dst - dst_mean
    u, sv, vt = np.linalg.svd(src_c.T @ dst_c)
    r_o3 = vt.T @ u.T
    det_o3 = float(np.linalg.det(r_o3))
    t_o3 = dst_mean - r_o3 @ src_mean
    return r_o3, t_o3, det_o3, sv


def _canonical_marker_pairs(
    denture_pts: np.ndarray,
    cbct_pts: np.ndarray,
    pairs: Sequence[Tuple[int, int]],
) -> Tuple[Tuple[int, ...], Tuple[int, ...], np.ndarray, np.ndarray]:
    """Sắp xếp cặp khớp theo chữ ký khoảng cách nội tại bất biến SE(3) & bất biến hoán vị."""
    idx_d = np.array([p[0] for p in pairs], dtype=np.int64)
    idx_c = np.array([p[1] for p in pairs], dtype=np.int64)
    p_sub = denture_pts[idx_d]
    q_sub = cbct_pts[idx_c]
    dp = np.linalg.norm(p_sub[:, None, :] - p_sub[None, :, :], axis=2)
    dq = np.linalg.norm(q_sub[:, None, :] - q_sub[None, :, :], axis=2)
    keys = []
    for m in range(len(idx_d)):
        kd = tuple(round(float(v), 8) for v in np.sort(dp[m]))
        kc = tuple(round(float(v), 8) for v in np.sort(dq[m]))
        keys.append((kd, kc, int(idx_d[m]), int(idx_c[m])))
    order = sorted(range(len(idx_d)), key=lambda i: keys[i])
    d_ord = tuple(int(idx_d[i]) for i in order)
    c_ord = tuple(int(idx_c[i]) for i in order)
    return d_ord, c_ord, denture_pts[list(d_ord)], cbct_pts[list(c_ord)]


@dataclass(frozen=True)
class _DualMarkerCand:
    k: int
    denture_idx: Tuple[int, ...]
    cbct_idx: Tuple[int, ...]
    det_o3: float
    rms_o3: float
    max_err_o3: float
    t_so3: np.ndarray
    rms_so3: float
    max_err_so3: float
    rms_sim: float
    max_err_sim: float
    max_pdiff_sim: float
    rms_aff: float
    max_err_aff: float
    aff_bounded: bool
    estimated_scale: float
    scale_dev: float
    aniso_dev: float
    spread_ratio: float
    planarity_sv_ratio: float
    out_of_plane_sep_mm: float
    max_pair_diff_mm: float
    is_coplanar: bool
    is_bad_scale: bool


def register_dual_scan_markers(
    cbct_markers_lps: Any,
    denture_markers_lps: Any,
    *,
    max_rms_mm: float = 0.5,
    max_marker_error_mm: Optional[float] = None,
    pair_distance_tol_mm: Optional[float] = None,
    min_matched_markers: int = 4,
    max_markers: int = 12,
    min_marker_separation_mm: float = 1.0,
    min_spread_ratio: float = 0.10,
    min_planarity_sv_ratio: float = 0.05,
    max_scale_deviation: float = 0.025,
    ambiguity_rms_ratio: float = 0.75,
    ambiguity_rms_margin_mm: float = 0.25,
    distinct_angle_deg: float = 5.0,
    distinct_shift_mm: float = 1.0,
) -> DualScanMarkerProposal:
    """Đăng ký cứng SE(3) tất định cho quy trình Dual-Scan hàm mất răng toàn bộ (4..12 hạt cản quang).

    Tìm tập ghép cặp 1-1 cực đại dựa trên đồ thị khoảng cách cặp bất biến cứng và giải Kabsch ``SE(3)``
    (``det = +1``) đưa điểm từ hệ hàm giả (``denture_markers_lps``) sang ``CBCT_LPS`` (``cbct_markers_lps``):
    ``p_cbct_lps = ivn.frames.apply(proposal.transform_denture_to_cbct, p_denture_lps)``.

    Fail-closed tuyệt đối:
    * Dữ liệu sai kiểu / ``bool`` / ``NaN`` / ``Inf`` / tọa độ tràn / ``< 4`` hoặc ``> max_markers`` hạt -> ``AutoRegError``.
    * ``< min_matched_markers`` hạt khớp, cấu hình đồng phẳng / gần đồng phẳng, phản xạ gương ``det = -1``,
      méo tỷ lệ ``scale != 1.0``, đối xứng xoay hoặc đối xứng gương mơ hồ, hoặc RMS vượt ngưỡng -> trả
      ``DualScanMarkerProposal(status="UNKNOWN", transform_denture_to_cbct=None, ...)``.
    * Khi hợp lệ -> trả ``status="ESTIMATED"``, ``review_status="draft_ai"``, ``requires_doctor_confirmation=True``.
    """
    t0 = time.perf_counter()
    rms_cap = _require_dual_float(max_rms_mm, "max_rms_mm")
    min_k = _require_dual_int(min_matched_markers, "min_matched_markers", minimum=4)
    max_n = _require_dual_int(max_markers, "max_markers", minimum=min_k, maximum=16)
    min_sep = _require_dual_float(min_marker_separation_mm, "min_marker_separation_mm")
    spread_min = _require_dual_float(min_spread_ratio, "min_spread_ratio")
    planar_min = _require_dual_float(min_planarity_sv_ratio, "min_planarity_sv_ratio")
    scale_max = _require_dual_float(max_scale_deviation, "max_scale_deviation")
    amb_ratio = _require_dual_float(ambiguity_rms_ratio, "ambiguity_rms_ratio")
    amb_margin = _require_dual_float(ambiguity_rms_margin_mm, "ambiguity_rms_margin_mm", allow_zero=True)
    dist_ang = _require_dual_float(distinct_angle_deg, "distinct_angle_deg")
    dist_shift = _require_dual_float(distinct_shift_mm, "distinct_shift_mm")
    if spread_min > 1.0 or planar_min > 1.0 or scale_max >= 1.0 or amb_ratio > 1.0:
        raise AutoRegError("Tham số tỷ lệ/độ trải/mơ hồ của dual-scan vượt miền (0, 1]")

    eff_max_err = (
        max(2.0 * rms_cap, 0.75)
        if max_marker_error_mm is None
        else _require_dual_float(max_marker_error_mm, "max_marker_error_mm")
    )
    eff_pair_tol = (
        2.0 * eff_max_err
        if pair_distance_tol_mm is None
        else _require_dual_float(pair_distance_tol_mm, "pair_distance_tol_mm")
    )

    cbct_pts = _validate_dual_scan_cloud(cbct_markers_lps, "cbct_markers_lps", min_count=min_k, max_count=max_n)
    dent_pts = _validate_dual_scan_cloud(denture_markers_lps, "denture_markers_lps", min_count=min_k, max_count=max_n)

    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            n_c = len(cbct_pts)
            n_d = len(dent_pts)
            d_mat_d = np.linalg.norm(dent_pts[:, None, :] - dent_pts[None, :, :], axis=2)
            d_mat_c = np.linalg.norm(cbct_pts[:, None, :] - cbct_pts[None, :, :], axis=2)

            base_metrics: Dict[str, Any] = {
                "n_cbct_markers": int(n_c),
                "n_denture_markers": int(n_d),
                "n_matched": 0,
                "rms_mm": None,
                "max_error_mm": None,
                "estimated_scale": None,
                "det_unconstrained": None,
                "spread_ratio": None,
                "planarity_sv_ratio": None,
                "second_best_rms_mm": None,
                "second_pose_angle_deg": None,
                "second_pose_shift_mm": None,
                "reflection_rms_mm": None,
                "n_candidate_sets": 0,
            }

            comb_d = np.asarray(list(combinations(range(n_d), 4)), dtype=np.int64)
            comb_c = np.asarray(list(combinations(range(n_c), 4)), dtype=np.int64)
            edges_d_all = d_mat_d[comb_d[:, _TETRA_PAIR_A], comb_d[:, _TETRA_PAIR_B]]
            edges_c_base = d_mat_c[comb_c[:, _TETRA_PAIR_A], comb_c[:, _TETRA_PAIR_B]]

            keep_d4 = np.min(edges_d_all, axis=1) >= min_sep
            keep_c4 = np.min(edges_c_base, axis=1) >= min_sep
            comb_d = comb_d[keep_d4]
            edges_d = edges_d_all[keep_d4]
            comb_c = comb_c[keep_c4]
            if len(comb_d) == 0 or len(comb_c) == 0:
                secs = {"total": float(time.perf_counter() - t0)}
                return DualScanMarkerProposal(
                    STATUS_UNKNOWN, REVIEW_STATUS, None, None, (), (), None, None,
                    ("cum_hat_qua_gan_hoac_suy_bien",), base_metrics, secs,
                )

            ord_c_list = [comb_c[:, list(perm)] for perm in _TETRA_PERMS_24]
            ord_c = np.vstack(ord_c_list)
            edges_c = d_mat_c[ord_c[:, _TETRA_PAIR_A], ord_c[:, _TETRA_PAIR_B]]

            tree_d4 = cKDTree(edges_d)
            tree_c4 = cKDTree(edges_c)
            hits = tree_d4.query_ball_tree(tree_c4, r=eff_pair_tol, p=np.inf)
            total_hits = sum(len(h) for h in hits)

            if total_hits > _DUAL_SCAN_MAX_TUPLE_MATCHES:
                secs = {"total": float(time.perf_counter() - t0)}
                return DualScanMarkerProposal(
                    STATUS_UNKNOWN, REVIEW_STATUS, None, None, (), (), None, None,
                    ("mo_ho_qua_nhieu_phep_gan",), base_metrics, secs,
                )

            candidate_sets: set[frozenset[Tuple[int, int]]] = set()
            expand_cutoff = max(2.5 * eff_max_err, 1.5 * eff_pair_tol)
            can_expand = min(n_d, n_c) > 4

            for i_d4, matched_c4 in enumerate(hits):
                if not matched_c4:
                    continue
                d4 = comb_d[i_d4]
                for j_c4 in matched_c4:
                    c4 = ord_c[j_c4]
                    pairs4 = [(int(d4[m]), int(c4[m])) for m in range(4)]
                    candidate_sets.add(frozenset(pairs4))
                    if not can_expand:
                        continue
                    r4, t4, _det4, _sv4 = _fit_o3_procrustes(dent_pts[d4], cbct_pts[c4])
                    p_tr = dent_pts @ r4.T + t4
                    err_mat = np.linalg.norm(p_tr[:, None, :] - cbct_pts[None, :, :], axis=2)
                    r_ind, c_ind = linear_sum_assignment(np.minimum(err_mat, expand_cutoff))
                    cur_pairs = [
                        (int(ri), int(ci))
                        for ri, ci in zip(r_ind, c_ind)
                        if float(err_mat[ri, ci]) < expand_cutoff
                    ]
                    while len(cur_pairs) > 4:
                        candidate_sets.add(frozenset(cur_pairs))
                        _do, _co, ps, qs = _canonical_marker_pairs(dent_pts, cbct_pts, cur_pairs)
                        ro, to, _det_o, _sv_o = _fit_o3_procrustes(ps, qs)
                        res_o = np.linalg.norm((ps @ ro.T + to) - qs, axis=1)
                        dp_s = np.linalg.norm(ps[:, None, :] - ps[None, :, :], axis=2)
                        dq_s = np.linalg.norm(qs[:, None, :] - qs[None, :, :], axis=2)
                        pair_viol = np.max(np.abs(dp_s - dq_s), axis=1)
                        if float(np.max(res_o)) <= eff_max_err and float(np.max(pair_viol)) <= eff_pair_tol:
                            break
                        score_drop = res_o + 0.5 * np.maximum(0.0, pair_viol - eff_pair_tol)
                        worst = int(np.argmax(score_drop))
                        drop_pair = (_do[worst], _co[worst])
                        cur_pairs = [pr for pr in cur_pairs if pr != drop_pair]
                    if len(cur_pairs) == 4:
                        candidate_sets.add(frozenset(cur_pairs))

            # Luôn chạy đối sánh bất biến tỷ lệ & biến dạng affine nhẹ cho mọi total_hits để phát hiện
            # cấu hình thật k_sim >= k_so3 bị giãn tỷ lệ (0.97x/1.03x/1.05x/dị hướng), chặn lọt tập con giả k=4.
            norm_d = np.linalg.norm(edges_d, axis=1, keepdims=True)
            norm_c = np.linalg.norm(edges_c, axis=1, keepdims=True)
            unit_d = edges_d / np.maximum(norm_d, 1e-12)
            unit_c = edges_c / np.maximum(norm_c, 1e-12)
            k_sim_nn = min(4, len(unit_c))
            d_u, idx_u = cKDTree(unit_c).query(unit_d, k=k_sim_nn, p=np.inf)
            if k_sim_nn == 1:
                d_u = d_u[:, None]
                idx_u = idx_u[:, None]

            for i_d4 in range(len(edges_d)):
                d4 = comb_d[i_d4]
                p4 = dent_pts[d4]
                p4_c = p4 - np.mean(p4, axis=0)
                p4_var = float(np.sum(p4_c ** 2))
                if p4_var <= 1e-18:
                    continue
                _, sv_p4, _ = np.linalg.svd(p4_c, full_matrices=False)
                p4_is_3d = len(sv_p4) >= 3 and float(sv_p4[0]) > 1e-9 and float(sv_p4[2] / sv_p4[0]) >= 0.04
                d_u0 = float(d_u[i_d4, 0])
                if d_u0 > 0.085:
                    continue
                for m_nn in range(k_sim_nn):
                    du_cur = float(d_u[i_d4, m_nn])
                    if du_cur > 0.085 or du_cur > d_u0 + 0.025:
                        continue
                    j_c4 = int(idx_u[i_d4, m_nn])
                    c4 = ord_c[j_c4]
                    pairs4_s = [(int(d4[m]), int(c4[m])) for m in range(4)]
                    candidate_sets.add(frozenset(pairs4_s))
                    if not can_expand:
                        continue
                    q4 = cbct_pts[c4]
                    r4s, _t4s, _det4s, sv4s = _fit_o3_procrustes(p4, q4)
                    s4 = float(np.sum(sv4s) / p4_var)
                    if s4 > 1e-12:
                        s4_norm = math.sqrt(s4)
                        t4_sim = np.mean(q4, axis=0) - s4 * (np.mean(p4, axis=0) @ r4s.T)
                        p_tr_sim = s4 * (dent_pts @ r4s.T) + t4_sim
                        err_sim_mat = np.linalg.norm(p_tr_sim[:, None, :] - cbct_pts[None, :, :], axis=2) / s4_norm
                        rs_i, cs_i = linear_sum_assignment(np.minimum(err_sim_mat, expand_cutoff))
                        sim_pairs = [
                            (int(ri), int(ci))
                            for ri, ci in zip(rs_i, cs_i)
                            if float(err_sim_mat[ri, ci]) < expand_cutoff
                        ]
                        while len(sim_pairs) > 4:
                            candidate_sets.add(frozenset(sim_pairs))
                            _ds, _cs, pss, qss = _canonical_marker_pairs(dent_pts, cbct_pts, sim_pairs)
                            pss_c = pss - np.mean(pss, axis=0)
                            pss_var = float(np.sum(pss_c ** 2))
                            if pss_var <= 1e-18:
                                break
                            ros, _tos, _det_os, sv_os = _fit_o3_procrustes(pss, qss)
                            sos = float(np.sum(sv_os) / pss_var)
                            if sos <= 1e-12:
                                break
                            sos_norm = math.sqrt(sos)
                            tos_sim = np.mean(qss, axis=0) - sos * (np.mean(pss, axis=0) @ ros.T)
                            res_sim = np.linalg.norm((sos * (pss @ ros.T) + tos_sim) - qss, axis=1) / sos_norm
                            dp_ss = np.linalg.norm(pss[:, None, :] - pss[None, :, :], axis=2)
                            dq_ss = np.linalg.norm(qss[:, None, :] - qss[None, :, :], axis=2)
                            pviol_sim = np.max(np.abs(sos * dp_ss - dq_ss), axis=1) / sos_norm
                            if float(np.max(res_sim)) <= eff_max_err and float(np.max(pviol_sim)) <= eff_pair_tol:
                                break
                            score_s = res_sim + 0.5 * np.maximum(0.0, pviol_sim - eff_pair_tol)
                            worst_s = int(np.argmax(score_s))
                            drop_s = (_ds[worst_s], _cs[worst_s])
                            sim_pairs = [pr for pr in sim_pairs if pr != drop_s]
                        if len(sim_pairs) == 4:
                            candidate_sets.add(frozenset(sim_pairs))

                    if p4_is_3d and du_cur > 1e-4:
                        q4_c = q4 - np.mean(q4, axis=0)
                        a4_t = np.linalg.lstsq(p4_c, q4_c, rcond=None)[0]
                        sv_a4 = np.linalg.svd(a4_t, compute_uv=False)
                        if len(sv_a4) == 3 and float(sv_a4[-1]) >= 0.80 and float(sv_a4[0]) <= 1.25:
                            a4_norm = math.sqrt(max(float(sv_a4[0]), 1e-12))
                            p_tr_aff = (dent_pts - np.mean(p4, axis=0)) @ a4_t + np.mean(q4, axis=0)
                            err_aff_mat = np.linalg.norm(p_tr_aff[:, None, :] - cbct_pts[None, :, :], axis=2) / a4_norm
                            ra_i, ca_i = linear_sum_assignment(np.minimum(err_aff_mat, expand_cutoff))
                            aff_pairs = [
                                (int(ri), int(ci))
                                for ri, ci in zip(ra_i, ca_i)
                                if float(err_aff_mat[ri, ci]) < expand_cutoff
                            ]
                            while len(aff_pairs) >= 5:
                                candidate_sets.add(frozenset(aff_pairs))
                                _da, _ca, psa, qsa = _canonical_marker_pairs(dent_pts, cbct_pts, aff_pairs)
                                psa_c = psa - np.mean(psa, axis=0)
                                qsa_c = qsa - np.mean(qsa, axis=0)
                                ata = np.linalg.lstsq(psa_c, qsa_c, rcond=None)[0]
                                sv_ata = np.linalg.svd(ata, compute_uv=False)
                                if len(sv_ata) < 3 or float(sv_ata[-1]) < 0.80 or float(sv_ata[0]) > 1.25:
                                    break
                                res_a = np.linalg.norm(psa_c @ ata - qsa_c, axis=1) / math.sqrt(max(float(sv_ata[0]), 1e-12))
                                if float(np.max(res_a)) <= 0.5 * eff_max_err:
                                    break
                                worst_a = int(np.argmax(res_a))
                                drop_a = (_da[worst_a], _ca[worst_a])
                                aff_pairs = [pr for pr in aff_pairs if pr != drop_a]

            base_metrics["n_candidate_sets"] = int(len(candidate_sets))
            evaluated: List[_DualMarkerCand] = []
            for fset in candidate_sets:
                if len(fset) < min_k:
                    continue
                d_ord, c_ord, p_sub, q_sub = _canonical_marker_pairs(dent_pts, cbct_pts, list(fset))
                k = len(d_ord)
                dp_sub = d_mat_d[np.ix_(d_ord, d_ord)]
                dq_sub = d_mat_c[np.ix_(c_ord, c_ord)]
                max_pdiff = float(np.max(np.abs(dp_sub - dq_sub)))

                p_c = p_sub - np.mean(p_sub, axis=0)
                q_c = q_sub - np.mean(q_sub, axis=0)
                _, sv_p, _vt_p = np.linalg.svd(p_c, full_matrices=False)
                _, sv_q, _vt_q = np.linalg.svd(q_c, full_matrices=False)
                if sv_p[0] <= 1e-9 or sv_q[0] <= 1e-9:
                    continue

                spread = float(min(sv_p[1] / sv_p[0], sv_q[1] / sv_q[0]))
                s3_p = float(sv_p[2]) if len(sv_p) >= 3 else 0.0
                s3_q = float(sv_q[2]) if len(sv_q) >= 3 else 0.0
                planarity = float(min(s3_p / float(sv_p[0]), s3_q / float(sv_q[0])))
                out_plane_sep = 2.0 * min(s3_p, s3_q) / math.sqrt(float(k))
                is_coplanar = (
                    spread < spread_min
                    or planarity < planar_min
                    or out_plane_sep <= rms_cap
                )

                r_o3, t_o3, det_o3, sv_h = _fit_o3_procrustes(p_sub, q_sub)
                err_o3 = np.linalg.norm((p_sub @ r_o3.T + t_o3) - q_sub, axis=1)
                rms_o3 = float(np.sqrt(np.mean(err_o3 ** 2)))
                max_err_o3 = float(np.max(err_o3))

                t_so3 = reg._kabsch_se3(p_sub, q_sub)
                err_so3 = np.linalg.norm(_apply(t_so3, p_sub) - q_sub, axis=1)
                rms_so3 = float(np.sqrt(np.mean(err_so3 ** 2)))
                max_err_so3 = float(np.max(err_so3))

                p_var = float(np.sum(p_c ** 2))
                q_var = float(np.sum(q_c ** 2))
                s_rms = math.sqrt(q_var / max(p_var, 1e-24))
                # Dùng tổng giá trị kỳ dị không ràng buộc dấu O(3) để không loại nhầm ứng viên phản xạ gương det=-1
                s_umeyama = float(np.sum(sv_h) / max(p_var, 1e-24))
                if s_umeyama <= 1e-12:
                    s_umeyama = s_rms
                scale_dev = max(
                    max(s_rms, 1.0 / max(s_rms, 1e-12)) - 1.0,
                    max(s_umeyama, 1.0 / max(s_umeyama, 1e-12)) - 1.0,
                )

                s_norm = math.sqrt(max(s_umeyama, 1e-12))
                t_sim = np.mean(q_sub, axis=0) - s_umeyama * (np.mean(p_sub, axis=0) @ r_o3.T)
                err_sim = np.linalg.norm((s_umeyama * (p_sub @ r_o3.T) + t_sim) - q_sub, axis=1) / s_norm
                rms_sim = float(np.sqrt(np.mean(err_sim ** 2)))
                max_err_sim = float(np.max(err_sim))
                max_pdiff_sim = float(np.max(np.abs(s_umeyama * dp_sub - dq_sub))) / s_norm

                # Kiểm tra chặt giãn dị hướng qua tỷ số cạnh dài VÀ giá trị kỳ dị kéo giãn 3D của ánh xạ tuyến tính A
                edge_aniso_dev = 0.0
                max_dp = float(np.max(dp_sub))
                long_edges = dp_sub >= 0.40 * max_dp
                if np.any(long_edges):
                    ratios = dq_sub[long_edges] / np.maximum(dp_sub[long_edges], 1e-12)
                    edge_aniso_dev = float(np.max(np.maximum(ratios, 1.0 / np.maximum(ratios, 1e-12)) - 1.0))

                aff_aniso_dev = 0.0
                rms_aff = float("inf")
                max_err_aff = float("inf")
                aff_bounded = False
                if spread >= spread_min and planarity >= planar_min and s3_p > 1e-6:
                    a_t = np.linalg.lstsq(p_c, q_c, rcond=None)[0]
                    sv_a = np.linalg.svd(a_t, compute_uv=False)
                    if len(sv_a) == 3 and float(sv_a[-1]) > 1e-9:
                        aff_aniso_dev = float(np.max(np.maximum(sv_a, 1.0 / np.maximum(sv_a, 1e-12)) - 1.0))
                        aff_bounded = (float(sv_a[-1]) >= 0.80) and (float(sv_a[0]) <= 1.25)
                        a_norm = math.sqrt(max(float(sv_a[0]), 1e-12))
                        err_aff_vec = np.linalg.norm(p_c @ a_t - q_c, axis=1) / a_norm
                        rms_aff = float(np.sqrt(np.mean(err_aff_vec ** 2)))
                        max_err_aff = float(np.max(err_aff_vec))

                aniso_dev = max(edge_aniso_dev, aff_aniso_dev)
                aniso_cap = scale_max
                is_bad_scale = (scale_dev > scale_max) or (aniso_dev > aniso_cap)

                if (
                    max_pdiff > eff_pair_tol * 1.25
                    and max_pdiff_sim > eff_pair_tol * 1.25
                    and not (k >= 5 and aff_bounded and max_err_aff <= eff_max_err)
                ):
                    continue

                evaluated.append(
                    _DualMarkerCand(
                        k=k,
                        denture_idx=d_ord,
                        cbct_idx=c_ord,
                        det_o3=det_o3,
                        rms_o3=rms_o3,
                        max_err_o3=max_err_o3,
                        t_so3=t_so3,
                        rms_so3=rms_so3,
                        max_err_so3=max_err_so3,
                        rms_sim=rms_sim,
                        max_err_sim=max_err_sim,
                        max_pdiff_sim=max_pdiff_sim,
                        rms_aff=rms_aff,
                        max_err_aff=max_err_aff,
                        aff_bounded=aff_bounded,
                        estimated_scale=s_umeyama,
                        scale_dev=float(scale_dev),
                        aniso_dev=float(aniso_dev),
                        spread_ratio=spread,
                        planarity_sv_ratio=planarity,
                        out_of_plane_sep_mm=float(out_plane_sep),
                        max_pair_diff_mm=max_pdiff,
                        is_coplanar=is_coplanar,
                        is_bad_scale=is_bad_scale,
                    )
                )

            if not evaluated:
                secs = {"total": float(time.perf_counter() - t0)}
                return DualScanMarkerProposal(
                    STATUS_UNKNOWN, REVIEW_STATUS, None, None, (), (), None, None,
                    ("khong_du_hat_khop",), base_metrics, secs,
                )

            def _rigid_err_ok(c: _DualMarkerCand) -> bool:
                return (
                    c.max_pair_diff_mm <= eff_pair_tol
                    and c.rms_o3 <= rms_cap
                    and c.max_err_o3 <= eff_max_err
                )

            def _sim_err_ok(c: _DualMarkerCand) -> bool:
                return (
                    c.max_pdiff_sim <= eff_pair_tol
                    and c.rms_sim <= rms_cap
                    and c.max_err_sim <= eff_max_err
                )

            def _aff_err_ok(c: _DualMarkerCand) -> bool:
                return (
                    c.k >= 5
                    and c.aff_bounded
                    and c.rms_aff <= 0.5 * rms_cap
                    and c.max_err_aff <= 0.5 * eff_max_err
                )

            def _scaled_fit_rms(c: _DualMarkerCand) -> float:
                best_r = float("inf")
                if _rigid_err_ok(c):
                    best_r = min(best_r, c.rms_o3)
                if _sim_err_ok(c):
                    best_r = min(best_r, c.rms_sim)
                if _aff_err_ok(c):
                    best_r = min(best_r, c.rms_aff)
                return best_r

            geom_matched = [c for c in evaluated if _rigid_err_ok(c) or _sim_err_ok(c) or _aff_err_ok(c)]
            if not geom_matched:
                dist_near = [c for c in evaluated if c.max_pair_diff_mm <= eff_pair_tol]
                if not dist_near:
                    best_raw = min(evaluated, key=lambda c: (-c.k, c.rms_sim, c.rms_o3))
                    base_metrics.update({
                        "estimated_scale": best_raw.estimated_scale,
                        "det_unconstrained": best_raw.det_o3,
                        "spread_ratio": best_raw.spread_ratio,
                        "planarity_sv_ratio": best_raw.planarity_sv_ratio,
                        "rms_mm": best_raw.rms_so3,
                    })
                    reasons_raw: Tuple[str, ...] = (
                        ("dual_scan_scale_mismatch", "sai_ty_le_scale")
                        if (best_raw.is_bad_scale and best_raw.rms_sim <= max(rms_cap * 2.0, 0.5 * best_raw.rms_o3))
                        else ("khong_du_hat_khop",)
                    )
                    secs = {"total": float(time.perf_counter() - t0)}
                    return DualScanMarkerProposal(
                        STATUS_UNKNOWN, REVIEW_STATUS, None, None, (), (), None, None,
                        reasons_raw, base_metrics, secs,
                    )
                best_fail = min(dist_near, key=lambda c: (c.rms_o3, -c.k))
                base_metrics.update({
                    "n_matched": best_fail.k,
                    "rms_mm": best_fail.rms_so3,
                    "max_error_mm": best_fail.max_err_so3,
                    "estimated_scale": best_fail.estimated_scale,
                    "det_unconstrained": best_fail.det_o3,
                    "spread_ratio": best_fail.spread_ratio,
                    "planarity_sv_ratio": best_fail.planarity_sv_ratio,
                })
                if best_fail.is_bad_scale:
                    reasons_f: Tuple[str, ...] = ("dual_scan_scale_mismatch", "sai_ty_le_scale")
                elif best_fail.is_coplanar:
                    reasons_f = ("dong_phang",)
                elif best_fail.det_o3 < 0.0 and best_fail.rms_o3 < best_fail.rms_so3:
                    reasons_f = ("phan_xa_guong",)
                else:
                    reasons_f = ("rms_vuot_nguong",)
                secs = {"total": float(time.perf_counter() - t0)}
                return DualScanMarkerProposal(
                    STATUS_UNKNOWN, REVIEW_STATUS, None, best_fail.t_so3, (), (), None, None,
                    reasons_f, base_metrics, secs,
                )

            # Giữ nguyên is_coplanar trong rigid_pool và đối sánh trực tiếp với scaled_pool TRƯỚC KHI chốt k_max
            rigid_pool = [c for c in geom_matched if _rigid_err_ok(c) and not c.is_bad_scale]
            scaled_pool = [
                c for c in geom_matched
                if c.is_bad_scale and c.spread_ratio >= spread_min and c.planarity_sv_ratio >= planar_min
            ]
            if not rigid_pool:
                pool_sc = scaled_pool if scaled_pool else [c for c in geom_matched if c.is_bad_scale]
                best_sc = min(pool_sc, key=lambda c: (-c.k, _scaled_fit_rms(c), c.denture_idx, c.cbct_idx))
                base_metrics.update({
                    "estimated_scale": best_sc.estimated_scale,
                    "scale_deviation": best_sc.scale_dev,
                    "anisotropic_scale_deviation": best_sc.aniso_dev,
                    "det_unconstrained": best_sc.det_o3,
                    "spread_ratio": best_sc.spread_ratio,
                    "planarity_sv_ratio": best_sc.planarity_sv_ratio,
                    "rms_mm": best_sc.rms_so3,
                })
                secs = {"total": float(time.perf_counter() - t0)}
                return DualScanMarkerProposal(
                    STATUS_UNKNOWN, REVIEW_STATUS, None, best_sc.t_so3, (), (), None, None,
                    ("dual_scan_scale_mismatch", "sai_ty_le_scale"), base_metrics, secs,
                )

            k_max = max(c.k for c in rigid_pool)
            best_rigid_rms_k = min(c.rms_o3 for c in rigid_pool if c.k == k_max)
            veto_scaled = [
                c for c in scaled_pool
                if (c.k > k_max) or (c.k == k_max and _scaled_fit_rms(c) < 0.5 * max(best_rigid_rms_k, 1e-12))
            ]
            if veto_scaled:
                best_sc = min(veto_scaled, key=lambda c: (-c.k, _scaled_fit_rms(c), c.denture_idx, c.cbct_idx))
                base_metrics.update({
                    "estimated_scale": best_sc.estimated_scale,
                    "scale_deviation": best_sc.scale_dev,
                    "anisotropic_scale_deviation": best_sc.aniso_dev,
                    "det_unconstrained": best_sc.det_o3,
                    "spread_ratio": best_sc.spread_ratio,
                    "planarity_sv_ratio": best_sc.planarity_sv_ratio,
                    "rms_mm": best_sc.rms_so3,
                })
                secs = {"total": float(time.perf_counter() - t0)}
                return DualScanMarkerProposal(
                    STATUS_UNKNOWN, REVIEW_STATUS, None, best_sc.t_so3, (), (), None, None,
                    ("dual_scan_scale_mismatch", "sai_ty_le_scale"), base_metrics, secs,
                )

            rigid_at_k = [c for c in rigid_pool if c.k == k_max]
            valid_o3 = [c for c in rigid_at_k if not c.is_coplanar]
            if not valid_o3:
                best_cp = min(rigid_at_k, key=lambda c: (c.rms_o3, c.denture_idx, c.cbct_idx))
                base_metrics.update({
                    "n_matched": int(k_max),
                    "estimated_scale": best_cp.estimated_scale,
                    "det_unconstrained": best_cp.det_o3,
                    "spread_ratio": best_cp.spread_ratio,
                    "planarity_sv_ratio": best_cp.planarity_sv_ratio,
                })
                secs = {"total": float(time.perf_counter() - t0)}
                return DualScanMarkerProposal(
                    STATUS_UNKNOWN, REVIEW_STATUS, None, best_cp.t_so3, (), (), None, None,
                    ("dong_phang",), base_metrics, secs,
                )

            cands_at_k = [
                c for c in evaluated
                if c.k >= k_max and not c.is_bad_scale and not c.is_coplanar and c.max_pair_diff_mm <= eff_pair_tol
            ]
            so3_valid_k = sorted(
                [
                    c for c in cands_at_k
                    if c.det_o3 > 0.0 and c.rms_so3 <= rms_cap and c.max_err_so3 <= eff_max_err
                ],
                key=lambda c: (round(c.rms_so3, 12), c.denture_idx, c.cbct_idx),
            )
            refl_at_k = sorted(
                [c for c in cands_at_k if c.det_o3 <= 0.0],
                key=lambda c: (round(c.rms_o3, 12), c.denture_idx, c.cbct_idx),
            )
            best_refl_rms = refl_at_k[0].rms_o3 if refl_at_k else None

            if not so3_valid_k:
                best_r = refl_at_k[0] if refl_at_k else min(valid_o3, key=lambda c: c.rms_o3)
                base_metrics.update({
                    "n_matched": int(k_max),
                    "rms_mm": best_r.rms_so3,
                    "max_error_mm": best_r.max_err_so3,
                    "estimated_scale": best_r.estimated_scale,
                    "det_unconstrained": best_r.det_o3,
                    "spread_ratio": best_r.spread_ratio,
                    "planarity_sv_ratio": best_r.planarity_sv_ratio,
                    "reflection_rms_mm": best_refl_rms,
                })
                secs = {"total": float(time.perf_counter() - t0)}
                return DualScanMarkerProposal(
                    STATUS_UNKNOWN, REVIEW_STATUS, None, best_r.t_so3, (), (), None, None,
                    ("phan_xa_guong",), base_metrics, secs,
                )

            best = so3_valid_k[0]
            t_best = best.t_so3
            assert_rigid(t_best, name="dual_scan_transform")

            ambig_rms_cap = max(
                rms_cap,
                best.rms_so3 / amb_ratio,
                best.rms_so3 + amb_margin,
            )

            reasons_out: List[str] = []
            if best_refl_rms is not None and best_refl_rms <= ambig_rms_cap:
                reasons_out.append("mo_ho_doi_xung_guong")

            all_so3_k = sorted(
                [c for c in cands_at_k if c.det_o3 > 0.0],
                key=lambda c: (round(c.rms_so3, 12), c.denture_idx, c.cbct_idx),
            )
            second_rms: Optional[float] = None
            second_ang: Optional[float] = None
            second_shift: Optional[float] = None
            for other in all_so3_k:
                ang, shift = _pose_separation(other.t_so3, t_best, dent_pts)
                if ang >= dist_ang or shift >= dist_shift:
                    second_rms = other.rms_so3
                    second_ang = ang
                    second_shift = shift
                    if other.rms_so3 <= ambig_rms_cap:
                        reasons_out.append("mo_ho_doi_xung_xoay")
                    break

            # Xuất chỉ số cặp khớp theo thứ tự chỉ số denture tăng dần cho người dùng dễ tra cứu
            paired_sorted = sorted(zip(best.denture_idx, best.cbct_idx), key=lambda pr: pr[0])
            out_dent_idx = tuple(int(pr[0]) for pr in paired_sorted)
            out_cbct_idx = tuple(int(pr[1]) for pr in paired_sorted)

            base_metrics.update({
                "n_matched": int(best.k),
                "rms_mm": float(best.rms_so3),
                "max_error_mm": float(best.max_err_so3),
                "estimated_scale": float(best.estimated_scale),
                "scale_deviation": float(best.scale_dev),
                "anisotropic_scale_deviation": float(best.aniso_dev),
                "det_unconstrained": float(best.det_o3),
                "det_rotation": float(np.linalg.det(t_best[:3, :3])),
                "spread_ratio": float(best.spread_ratio),
                "planarity_sv_ratio": float(best.planarity_sv_ratio),
                "out_of_plane_sep_mm": float(best.out_of_plane_sep_mm),
                "max_pair_distance_diff_mm": float(best.max_pair_diff_mm),
                "second_best_rms_mm": second_rms,
                "second_pose_angle_deg": second_ang,
                "second_pose_shift_mm": second_shift,
                "reflection_rms_mm": best_refl_rms,
            })

            secs = {"total": float(time.perf_counter() - t0)}
            if reasons_out:
                return DualScanMarkerProposal(
                    STATUS_UNKNOWN, REVIEW_STATUS, None, t_best, (), (), None, None,
                    tuple(reasons_out), base_metrics, secs,
                )
            return DualScanMarkerProposal(
                STATUS_ESTIMATED,
                REVIEW_STATUS,
                t_best,
                t_best,
                out_cbct_idx,
                out_dent_idx,
                float(best.rms_so3),
                float(best.max_err_so3),
                (),
                base_metrics,
                secs,
            )
    except AutoRegError:
        raise
    except (RegistrationError, ValueError, TypeError, FloatingPointError, OverflowError, np.linalg.LinAlgError) as exc:
        raise AutoRegError(f"Đăng ký Dual-Scan thất bại (fail-closed): {exc}") from exc
