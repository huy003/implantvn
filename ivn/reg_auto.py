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
from dataclasses import dataclass, field
from itertools import combinations, islice
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import ndimage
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


# ---------------------------------------------------------------------------
# Bề mặt răng từ nhãn phân đoạn (thuần NumPy/SciPy; ở Slicer dùng flying edges nếu cần lưới)
# ---------------------------------------------------------------------------

def _aff(affine_lps: Any) -> np.ndarray:
    a = np.asarray(affine_lps, dtype=np.float64)
    if a.shape != (4, 4) or not np.all(np.isfinite(a)):
        raise AutoRegError("affine IJK->LPS phải là 4x4 hữu hạn")
    return a


def teeth_surface_from_mask(
    mask: np.ndarray,
    affine_lps: np.ndarray,
    *,
    min_component_fraction: float,
    smooth_sigma_vox: float,
    cell_mm: float,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Điểm + pháp tuyến ngoài của bề mặt mặt nạ răng (dưới voxel), trong ``CBCT_LPS`` (mm).

    ``mask`` có dạng ``[k, j, i]`` (cùng quy ước ``Volume``), ``affine_lps`` là IJK->LPS. Chỉ giữ các thành phần liên
    thông có thể tích >= ``min_component_fraction`` * thành phần lớn nhất (loại đảo phân đoạn nhiễu). Điểm đặt tại
    mặt đẳng trị 0,5 của mặt nạ đã làm mượt (một bước Newton dọc gradient), lấy mẫu một điểm/ô ``cell_mm``.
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
    aff = _aff(affine_lps)
    lin = aff[:3, :3]
    idx = np.argwhere(m)
    lo = np.maximum(idx.min(axis=0) - 3, 0)
    hi = np.minimum(idx.max(axis=0) + 4, np.array(m.shape))
    sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    sub = m[sl]
    lab, n = ndimage.label(sub, structure=np.ones((3, 3, 3), dtype=bool))
    sizes = np.bincount(lab.ravel())[1:]
    keep_ids = 1 + np.flatnonzero(sizes >= float(min_component_fraction) * sizes.max())
    sub = np.isin(lab, keep_ids)
    dropped = int(n - len(keep_ids))
    field_ = ndimage.gaussian_filter(sub.astype(np.float32), sigma=float(smooth_sigma_vox))
    edge = sub & ~ndimage.binary_erosion(sub)
    kji = np.argwhere(edge)
    # gradient theo chỉ số [k, j, i] -> đổi sang mm LPS qua nghịch đảo chuyển vị của phần tuyến tính (cột i, j, k)
    gk, gj, gi = np.gradient(field_)
    g_idx = np.stack((gi[edge], gj[edge], gk[edge]), axis=1)           # theo (i, j, k)
    g_w = g_idx @ np.linalg.inv(lin)                                  # = (A^-T g)^T
    norm = np.linalg.norm(g_w, axis=1)
    ok = norm > 1e-6
    kji, g_w, norm = kji[ok], g_w[ok], norm[ok]
    n_out = -g_w / norm[:, None]
    s_val = field_[edge][ok]
    ijk = (kji + lo)[:, ::-1].astype(np.float64)
    pts = ijk @ lin.T + aff[:3, 3] + n_out * ((s_val - 0.5) / norm)[:, None]
    cell = np.floor(pts / float(cell_mm)).astype(np.int64)
    _, first = np.unique(cell, axis=0, return_index=True)
    first.sort()
    info = {"n_edge_voxels": int(len(kji)), "n_points": int(len(first)), "components_kept": int(len(keep_ids)),
            "components_dropped": dropped, "voxels_kept": int(sub.sum())}
    return pts[first], n_out[first], info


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


def _pts_nrm(pts: Any, nrm: Any, name: str) -> Tuple[np.ndarray, np.ndarray]:
    p = np.asarray(pts, dtype=np.float64)
    n = np.asarray(nrm, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 3 or n.shape != p.shape or len(p) < 100:
        raise AutoRegError(f"{name}: cần điểm/pháp tuyến (N>=100, 3) cùng shape")
    if not (np.all(np.isfinite(p)) and np.all(np.isfinite(n))):
        raise AutoRegError(f"{name}: chứa NaN/Inf")
    ln = np.linalg.norm(n, axis=1)
    ok = ln > 1e-9
    if ok.sum() < 100 or not np.isfinite(ln).all():
        raise AutoRegError(f"{name}: insufficient valid normals")
    return p[ok], n[ok] / ln[ok, None]


def _grid_sample(pts: np.ndarray, n_target: int, rng: np.random.Generator) -> np.ndarray:
    """Chỉ số lấy mẫu gần đều theo ô lưới (số điểm ~ n_target), tất định theo seed."""
    if len(pts) <= n_target:
        return np.arange(len(pts))
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    ext = np.maximum(hi - lo, 1e-9)
    area_cells = n_target
    cell = float(np.sqrt(ext[0] * ext[1] * ext[2] / max(area_cells, 1)) ** 1.0)
    # bề mặt 2D: ước lượng ô sao cho ~ n_target điểm, lặp thu hẹp
    for _ in range(8):
        key = np.floor((pts - lo) / cell).astype(np.int64)
        _, first = np.unique(key, axis=0, return_index=True)
        if len(first) >= n_target * 0.8:
            break
        cell *= 0.7
    first = np.sort(first)
    if len(first) > n_target:
        first = np.sort(rng.choice(first, size=n_target, replace=False))
    return first


def _apply(t: np.ndarray, p: np.ndarray) -> np.ndarray:
    return p @ t[:3, :3].T + t[:3, 3]


def _compose_delta(delta: np.ndarray, t: np.ndarray) -> np.ndarray:
    assert_rigid(delta, name="auto_delta")
    assert_rigid(t, name="auto_seed")
    return reg._orthonormalize_se3(delta @ t, name="auto_pose")


def _pose_separation(t1: np.ndarray, t2: np.ndarray, pts: np.ndarray) -> Tuple[float, float]:
    ang = float(np.degrees(Rotation.from_matrix(t1[:3, :3] @ t2[:3, :3].T).magnitude()))
    d = _apply(t1, pts) - _apply(t2, pts)
    return ang, float(np.sqrt(np.mean(np.sum(d * d, axis=1))))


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
    d, idx = tree.query(p, k=1)
    cos = np.einsum("ij,ij->i", n, sign * dst_n[idx])
    d = np.where(cos >= reg._MIN_NORMAL_AGREEMENT, d, 25.0)
    k = max(int(trim * len(d)), 1)
    return float(np.partition(d, k - 1)[:k].mean())


def _short_icp(p0: np.ndarray, n0: np.ndarray, t0: np.ndarray, tree: cKDTree, dst: np.ndarray,
               dst_n: np.ndarray, sign: float, stages: Tuple[Tuple[float, int], ...],
               trim_cap: float) -> Optional[np.ndarray]:
    """ICP ngắn nhiều mức bán kính (point-to-plane IRLS) bắt đầu từ ``t0``; trả tư thế tích lũy."""
    assert_rigid(t0, name="short_icp_seed")
    t = t0.copy()
    for si, (rad, iters) in enumerate(stages):
        for _ in range(iters):
            p = _apply(t, p0)
            n = n0 @ t[:3, :3].T
            d, idx = tree.query(p, k=1)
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

def _pca_yaw_candidates(
    ios_p: np.ndarray, ios_n: np.ndarray, dst_p: np.ndarray, dst_n: np.ndarray, tree: cKDTree,
    cfg: AutoRegConfig, sign: float,
) -> List[Tuple[float, np.ndarray]]:
    """Quét xoay: trả [(điểm thô (nhỏ = tốt), T)] sắp tăng dần; đã gồm ICP ngắn cho nhóm đầu."""
    c_s, e_s = _pca_frame(ios_p)
    c_t, e_t = _pca_frame(dst_p)
    src_frames = _frames_for_normal_axis(e_s)
    dst_frames = _frames_for_normal_axis(e_t)[::2]       # đích: chỉ cần mỗi trục một chiều (chiều đảo nằm ở nguồn)
    yaws = np.arange(0.0, 360.0, cfg.yaw_step_deg)
    cand: List[Tuple[float, np.ndarray]] = []
    for fs in src_frames:
        for ft in dst_frames:
            base = ft.T @ fs                              # nguồn (trục u,v,n) -> đích
            for th in yaws:
                r = ft.T @ _rot_z(float(th)) @ fs
                t = np.eye(4)
                t[:3, :3] = r
                t[:3, 3] = c_t - r @ c_s
                sc = _trimmed_score(_apply(t, ios_p), ios_n @ r.T, tree, dst_n, cfg.coarse_trim_fraction, sign)
                cand.append((sc, t))
    cand.sort(key=lambda x: x[0])
    # loại ứng viên gần trùng, giữ n_stage_b đầu
    chosen: List[Tuple[float, np.ndarray]] = []
    probe = ios_p[:: max(len(ios_p) // 300, 1)]
    for sc, t in cand:
        if all(_pose_separation(t, c[1], probe)[0] >= cfg.yaw_step_deg * 0.9 or
               _pose_separation(t, c[1], probe)[1] >= 4.0 for c in chosen):
            chosen.append((sc, t))
        if len(chosen) >= cfg.n_stage_b:
            break
    stages = ((12.0, 8), (6.0, 8), (3.0, 8))
    out = []
    for sc, t in chosen:
        t2 = _short_icp(ios_p, ios_n, t, tree, dst_p, dst_n, sign, stages, trim_cap=cfg.coarse_trim_fraction)
        if t2 is None:
            continue
        s2 = _trimmed_score(_apply(t2, ios_p), ios_n @ t2[:3, :3].T, tree, dst_n, cfg.coarse_trim_fraction, sign)
        out.append((s2, t2))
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
    Descriptor distances are dimensionless, separate from mm consensus errors.
    """

    target_faces: np.ndarray
    source_shot: np.ndarray
    target_shot: np.ndarray
    descriptor_radius: float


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


def _scanbody_seed(v, f, dst, features, cfg, gates):
    """A is the target surface, B the moving scanbody. Preserve original IDs."""
    _, faces = reg._validate_mesh(dst, features.target_faces, "scanbody_target")
    b, step = reg._scanbody_source_edges(v, f)
    scores = reg._scanbody_target_scores(dst, faces)
    a = np.flatnonzero(reg._scanbody_score_mask(scores))
    bs, ts = np.asarray(features.source_shot, float), np.asarray(features.target_shot, float)
    b = b[_shot_rows(v, bs)[b]]
    a = a[_shot_rows(dst, ts)[a]]
    # Precomputed descriptors cannot be averaged. Keep one original ID per cell.
    _, unique = np.unique(np.floor(dst[a] / step), axis=0, return_index=True)
    a = a[unique]
    info = dict(source_keypoints=len(b), target_keypoints=len(a), voxel_mm=step)
    if min(len(a), len(b)) < 3:
        raise AutoRegError("Insufficient scanbody keypoints")
    pairs = _neighbors(bs[b, :352], ts[a, :352], features.descriptor_radius, 1, reciprocal=True)
    box = _box_translation(v, dst)
    n, sac = _scanbody_consensus(_apply(box, v[b[pairs[:, 0]]]), dst[a[pairs[:, 1]]], cfg, gates)
    info.update(reciprocal_pairs=len(pairs), sac_inliers=n)
    return _compose_delta(sac, box), info


# ---------------------------------------------------------------------------
# Số đo
# ---------------------------------------------------------------------------

def _measure(
    t: np.ndarray, ios_p: np.ndarray, ios_n: np.ndarray, tree: cKDTree, dst_p: np.ndarray, dst_n: np.ndarray,
    sign: float, cfg: AutoRegConfig, ios_tree_cache: Dict[str, Any],
) -> Dict[str, Any]:
    p = _apply(t, ios_p)
    n = ios_n @ t[:3, :3].T
    fitness, rms, n_in = reg._score_icp_pose(p, n, dst_n, tree, sign)
    d, idx = tree.query(p, k=1)
    roi = d <= cfg.roi_margin_mm
    roi_frac = float(roi.mean())
    cos = np.einsum("ij,ij->i", n, sign * dst_n[idx])
    inl = (d < reg._ICP_FINAL_MAX_DIST_MM) & (cos >= reg._MIN_NORMAL_AGREEMENT)
    overlap = float(inl.sum()) / max(int(roi.sum()), 1)       # trong vùng IOS nằm sát răng CBCT, bao nhiêu khớp 1 mm
    # độ phủ mặt răng CBCT bởi IOS: chỉ tính điểm đích nằm trong vùng thân răng (gần IOS <= roi_margin)
    ios_tree = cKDTree(p)
    dd, _ = ios_tree.query(dst_p, k=1)
    near = dd <= cfg.roi_margin_mm
    coverage = float((dd[near] < reg._ICP_FINAL_MAX_DIST_MM).mean()) if near.any() else 0.0
    crown_rms = float(np.sqrt(np.mean(d[inl] ** 2))) if inl.any() else None
    return {
        "fitness": float(fitness), "surface_rms_mm": None if rms is None else float(rms),
        "n_inliers": int(n_in), "roi_fraction": roi_frac, "overlap_fraction": overlap,
        "target_coverage": coverage, "crown_rms_mm": crown_rms,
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
        t0 = _compose_delta(d0, t_star)
        t1, conv, _f, _r, n_in = reg._icp_single_sign(_apply(t0, ios_p), ios_n @ t0[:3, :3].T, dst_p, dst_n, tree, sign)
        t_end = _compose_delta(t1, t0)
        n_conv += int(conv)
        ang_dev = float(np.degrees(Rotation.from_matrix(t_end[:3, :3] @ t_star[:3, :3].T).magnitude()))
        tr_dev = float(np.linalg.norm(_apply(t_end, ios_p).mean(axis=0) - _apply(t_star, ios_p).mean(axis=0)))
        max_tr, max_rot = max(max_tr, tr_dev), max(max_rot, ang_dev)
    return {"n_starts": int(cfg.n_starts), "n_converged": int(n_conv), "max_translation_dev_mm": max_tr,
            "max_rotation_dev_deg": max_rot}


# ---------------------------------------------------------------------------
# Hàm chính
# ---------------------------------------------------------------------------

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
    dst_p, dst_n = _pts_nrm(target_points, target_normals, "target")
    tooth_seed = None
    scan_seed = None
    if scanbody is not None:
        if any(x is not None for x in (teeth_ios, teeth_cbct, tooth_jaw)):
            raise AutoRegError("Conflicting initialization modes")
        if len(dst_p) != len(target_points):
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
        # BSR 140b6f660. LPS +Z points superiorly, towards maxillary roots.
        # Crop only for initialization. Coverage and QC retain the whole target.
        below, above = (7.5, 30.0) if tooth_jaw == "upper" else (30.0, 7.5)
        lo = target_centers.min(0) - [25.0, 25.0, below]
        hi = target_centers.max(0) + [25.0, 25.0, above]
        crop = ((dst_p >= lo) & (dst_p <= hi)).all(axis=1)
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
        for sign in (1.0, -1.0):
            cands = _pca_yaw_candidates(ios_c, ios_cn, dst_c, dst_cn, tree_c, config, sign)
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
            for c in cands:
                best_c = None
                for sg in (1.0, -1.0):
                    t2 = _short_icp(ios_c, ios_cn, c, tree_c, dst_c, dst_cn, sg, stages, trim_cap=config.coarse_trim_fraction)
                    if t2 is None:
                        continue
                    s2 = _trimmed_score(_apply(t2, ios_c), ios_cn @ t2[:3, :3].T, tree_c, dst_cn,
                                        config.coarse_trim_fraction, sg)
                    if best_c is None or s2 < best_c[0]:
                        best_c = (s2, t2, sg)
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
        if all(_pose_separation(item[1], c[1], probe0)[0] >= 2.0 or _pose_separation(item[1], c[1], probe0)[1] >= 1.0
               for c in chosen_pool):
            chosen_pool.append(item)
        if len(chosen_pool) >= config.n_stage_c:
            break
    for src, t_init, sign, _sc in chosen_pool:
        p0 = _apply(t_init, ios_f_p)
        n0 = ios_f_n @ t_init[:3, :3].T
        t_icp, conv, fit, rms, n_in = reg._icp_single_sign(p0, n0, dst_p, dst_n, tree, sign)
        t_end = _compose_delta(t_icp, t_init)
        m = _measure(t_end, ios_f_p, ios_f_n, tree, dst_p, dst_n, sign, config, {})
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
        # Even apparently unique descriptors can belong to a symmetric body.
        # Probe half turns about all principal axes. These may veto, never
        # replace, the SAC pose. No point-to-point or box fallback.
        center, axes = _pca_frame(ios_p_all)
        for axis in axes:
            turn = np.eye(4)
            turn[:3, :3] = Rotation.from_rotvec(np.pi * axis).as_matrix()
            turn[:3, 3] = center - turn[:3, :3] @ center
            alt = _compose_delta(t_best, turn)
            other = _measure(alt, ios_f_p, ios_f_n, tree, dst_p, dst_n, sign_best, config, {})
            if _energy(other) >= config.ambiguity_score_ratio * best_energy:
                reasons.append("mo_ho: scanbody half-turn")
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

    # kiểm gương
    mirror_ratio = None
    if config.check_mirror:
        t1 = time.perf_counter()
        cen = ios_c.mean(axis=0)
        mir = np.diag([-1.0, 1.0, 1.0])
        mp = (ios_c - cen) @ mir.T + cen
        mn = ios_cn @ mir.T
        mc = _pca_yaw_candidates(mp, mn, dst_c, dst_cn, tree_c, config, sign_best)
        if mc:
            mf = (ios_f_p - cen) @ mir.T + cen
            mfn = ios_f_n @ mir.T
            best_m = 0
            for _, tm in mc[:3]:
                p0 = _apply(tm, mf)
                n0 = mfn @ tm[:3, :3].T
                t_icp, _cv, _fit, _rms, n_in = reg._icp_single_sign(p0, n0, dst_p, dst_n, tree, sign_best)
                best_m = max(best_m, int(n_in))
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
    if m_best["fitness"] < gates.min_icp_fitness:
        reasons.append("fitness %.3f < min_icp_fitness %.3f" % (m_best["fitness"], gates.min_icp_fitness))
    if not m_best.get("converged", False):
        reasons.append("icp_khong_hoi_tu")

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
    metrics.update({
        "icp_normal_sign": sign_best, "chosen_branch": best_src, "second_energy_ratio": ratio2,
        "second_separation_deg": None if second is None else second[2],
        "second_separation_mm": None if second is None else second[3],
        "mirror_ratio": mirror_ratio, "n_pool": len(pool), "stability": stab, "branches": branch_info,
        "ios_points_final": int(len(ios_f_p)), "target_points": int(len(dst_p)),
        "ios_extent_mm": (v.max(axis=0) - v.min(axis=0)).tolist(),
    })
    status = STATUS_UNKNOWN if reasons else STATUS_ESTIMATED
    secs["total"] = float(sum(val for key, val in secs.items() if key != "total"))
    return AutoRegProposal(
        status, REVIEW_STATUS, None if reasons else t_best, t_best, tuple(reasons), metrics, secs, best_src,
        tuple(notes),
    )
