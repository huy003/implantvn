"""Khởi tạo registration KHÔNG cần landmark bằng khớp bộ ba điểm (opt-in, WP K16).

Bài toán: cho hai bề mặt có pháp tuyến (nguồn = IOS, đích = CBCT) chưa biết tư thế ban đầu
(xoay có thể tới 180 độ), tìm ứng viên biến đổi cứng đủ gần để ICP cục bộ hội tụ đúng.

Hai phương pháp khớp bộ ba (``method``):

* ``"bsr_d2_perm"`` (MẶC ĐỊNH; tái hiện lời giải BSR đã giải mã, ``docs/knowledge/K16.md`` §Sai lệch + P-01): so sánh BÌNH PHƯƠNG
  khoảng cách ``|d2_A - d2_B| < tau`` với ``tau = tol^2`` (``tol`` = ``match_tol_mm``, mm; giá trị quan sát trong BSR là
  30.0 mm nên ``tau`` = 900 mm^2 - rất lỏng, CHỈ là giá trị tham khảo, không mặc định), thử MỌI ánh xạ đỉnh (cả 6 hoán vị của
  bộ ba nguồn so với bộ ba đích), ba cạnh theo vòng (v0v1, v1v2, v2v0), và kiểm hai cặp pháp tuyến (v0,v1), (v1,v2) với
  ``|chênh góc| <= 45`` độ.
* ``"ivn_edge_1map"`` (biến thể ImplantVN cũ, giữ để benchmark đối chiếu): so cạnh tuyến tính (mm), một ánh xạ đỉnh mỗi tam
  giác, kiểm ba cặp pháp tuyến.

Phần còn lại (Kabsch ba điểm, kiểm pháp tuyến sau biến đổi, chấm điểm KD-tree, tinh chỉnh ngắn, cờ mơ hồ/gương) dùng chung
cho hai phương pháp và KHÔNG phải của BSR.

Phương pháp (mô tả bằng lời, viết độc lập):
1. Lấy ``n_keypoints`` điểm đặc trưng mỗi phía bằng farthest-point sampling (tất định).
2. Liệt kê MỌI bộ ba điểm (không ngẫu nhiên, không chọn thử), mô tả bằng ba cạnh sắp tăng dần;
   đỉnh được đánh thứ tự theo cạnh đối diện nên tương ứng đỉnh-đỉnh suy ra từ thứ tự cạnh.
3. Ghép bộ ba nguồn với bộ ba đích khi ba cạnh khớp trong ``edge_tol_mm`` (tìm láng giềng gần
   theo chuẩn max trên vector ba cạnh) và độ chênh góc giữa các cặp pháp tuyến <= ``normal_angle_tol_deg``.
4. Biến đổi cứng từ ba cặp đỉnh (Kabsch/Umeyama không co giãn, ép det=+1: không bao giờ sinh
   phép phản chiếu); loại ứng viên khi pháp tuyến sau biến đổi lệch quá ``normal_angle_tol_deg``.
5. Chấm điểm: đếm điểm nguồn có láng giềng đích gần hơn ``inlier_tol_mm`` (và pháp tuyến cùng phía),
   hòa thì tổng bình phương khoảng cách nhỏ hơn thắng.

Nguồn học (Integrated R&D, K16): BlueSkyPlan.exe!0x140b888c0 (liệt kê bộ ba) +
BlueSkyPlan.exe!0x141a2cf60 (khớp cạnh + hai kiểm tra góc pháp tuyến <= 45 độ, hằng 0x14279f940)
+ BlueSkyPlan.exe!0x140b88580 (chấm điểm: đếm inlier rồi tổng d^2); mức L3 theo dossier R_B.
Khác BSR (chỉ còn ở ``ivn_edge_1map``): so cạnh theo khoảng cách tuyến tính (mm) thay cho d^2; dùng KD-tree thay quét tuyến tính
cho bước chấm điểm; khung biến đổi lấy từ Kabsch ba điểm thay cho khung tâm+pháp tuyến.
Đối chiếu khoa học: Fischler & Bolles 1981 (DOI 10.1145/358669.358692); Besl & McKay 1992
(DOI 10.1109/34.121791) cho bước ICP tinh chỉnh sau đó.

Module KHÔNG sửa ``ivn.reg`` và KHÔNG tạo ``passed``: chỉ trả ứng viên tư thế. Tư thế phải đi qua
cổng fail-closed (ICP + ``evaluate_registration_gates``) như mọi tư thế khác.
"""
from __future__ import annotations

from collections.abc import Iterable as _Iterable, Mapping as _Mapping
import itertools
import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree

from .reg import _kd_query, _nearest_within, _reg_workers

# Hằng số thuật toán (không phải ngưỡng lâm sàng). Nguồn: BlueSkyPlan.exe!0x141a2cf60, DAT_14279f940 = 45.0 (độ).
DEFAULT_NORMAL_ANGLE_TOL_DEG = 45.0
# Hằng "tự đặt" (không có trong BSR, không có ý nghĩa lâm sàng), lý do ghi bên cạnh:
_TOP_K_PER_TRIPLET = 6          # chặn số ứng viên/bộ ba nguồn để bộ nhớ có cận; BSR duyệt hết
_SCORE_CHUNK = 256              # chỉ để giới hạn bộ nhớ khi chấm điểm
_MAX_KEYPOINTS = 120            # C(120,3)=280840 bộ ba/phía: cận trên bộ nhớ/thời gian
_MIN_SV_RATIO = 1e-3            # sigma_min/sigma_max của đám keypoint: dưới đây = đồng phẳng/thẳng hàng
_MIN_TRIPLET_HEIGHT_FRAC = 0.15  # chiều cao nhỏ nhất/cạnh dài nhất: loại bộ ba (gần) thẳng hàng
_MAX_TOL_FRAC_OF_MIN_EDGE = 0.5  # edge_tol, inlier_tol phải < nửa min_edge (chặn dung sai vô nghĩa)
_MAX_INLIER_TOL_FRAC_OF_DIAG = 0.1  # inlier_tol < 10% đường chéo bbox đích
_REFINE_TOP = 12                # số ứng viên khác nhau được tinh chỉnh ngắn trước khi chấm dung sai chặt
_REFINE_ITERS = 8               # vòng Kabsch điểm-điểm giảm dần bán kính từ edge_tol về inlier_tol


METHOD_BSR = "bsr_d2_perm"
METHOD_IVN = "ivn_edge_1map"
METHODS = (METHOD_BSR, METHOD_IVN)
_BSR_PERMS = tuple(itertools.permutations(range(3)))  # 6 ánh xạ đỉnh
_BSR_QUERY_CHUNK = 60000  # chỉ để giới hạn bộ nhớ khi khớp


class TripletInitError(Exception):
    """Đầu vào không hợp lệ (fail-closed)."""


@dataclass(frozen=True)
class TripletInitResult:
    """``ok`` chỉ True khi: đủ ``min_inlier_fraction``, KHÔNG mơ hồ, KHÔNG có ứng viên ảnh gương cạnh tranh.

    ``second_*``: ứng viên hạng 2 có tư thế KHÁC XA hạng 1 (``distinct_*``). ``mirror_inliers``: số inlier
    tốt nhất khi nguồn bị phản chiếu (phép phản chiếu cải = chẩn đoán chirality; không bao giờ trả làm tư thế).
    """
    ok: bool
    transform: np.ndarray            # 4x4 nguồn -> đích (ma trận đơn vị nếu not ok)
    n_inliers: int
    inlier_fraction: float
    sum_sq_mm2: float
    n_candidates_scored: int
    candidates: Tuple[np.ndarray, ...]  # tối đa ``top_k`` biến đổi KHÁC NHAU, xếp tốt -> kém
    reason: str
    second_inliers: int = 0
    second_fraction: float = 0.0
    ambiguous: bool = False
    mirror_inliers: int = 0
    mirror_competes: bool = False
    method: str = ""
    n_matched_triplets: int = 0      # số cặp (bộ ba nguồn có thứ tự, bộ ba đích) qua kiểm cạnh + góc, trước khi bốc bớt
    n_match_truncated: int = 0       # số truy vấn bị chặn bởi _TOP_K_PER_TRIPLET (BSR duyệt hết); >0 => có thể bỏ sót


def _cloud_has_bool_or_invalid(obj: object, *, _depth: int = 0) -> bool:
    if _depth > 8:
        raise TripletInitError("dữ liệu đám điểm lồng quá sâu")
    if isinstance(obj, (bool, np.bool_)):
        return True
    if isinstance(obj, np.ndarray):
        if obj.dtype == bool or obj.dtype.kind == "b":
            return True
        if obj.dtype == object:
            return any(_cloud_has_bool_or_invalid(x, _depth=_depth + 1) for x in obj.flat)
        return False
    if isinstance(obj, (str, bytes, bytearray, memoryview, _Mapping, set, frozenset)):
        raise TripletInitError("dữ liệu đám điểm không nhận chuỗi, dict hoặc tập hợp")
    if isinstance(obj, _Iterable):
        return any(_cloud_has_bool_or_invalid(x, _depth=_depth + 1) for x in obj)
    return False


def _materialize_cloud(arr: object, name: str) -> object:
    if isinstance(arr, np.ndarray):
        return arr
    if isinstance(arr, (bool, np.bool_, str, bytes, bytearray, memoryview, _Mapping, set, frozenset)):
        raise TripletInitError("%s: cần mảng (N>=3, 3) hữu hạn (không nhận bool/chuỗi)" % name)
    if isinstance(arr, (list, tuple)):
        return arr
    if isinstance(arr, _Iterable):
        return [list(r) if (isinstance(r, _Iterable) and not isinstance(r, (str, bytes, np.ndarray))) else r for r in arr]
    raise TripletInitError("%s: cần mảng (N>=3, 3) hữu hạn" % name)


def _require_pts(arr: object, name: str) -> np.ndarray:
    mat = _materialize_cloud(arr, name)
    if _cloud_has_bool_or_invalid(mat):
        raise TripletInitError("%s: không được chứa giá trị bool" % name)
    try:
        raw = np.asarray(mat)
    except (TypeError, ValueError, OverflowError):
        raise TripletInitError("%s: cần mảng (N>=3, 3) hữu hạn" % name) from None
    if raw.dtype == bool or raw.dtype.kind == "b":
        raise TripletInitError("%s: không được có kiểu bool" % name)
    try:
        a = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        raise TripletInitError("%s: cần mảng số thực float64 hữu hạn" % name) from None
    if a.ndim != 2 or a.shape[1] != 3 or len(a) < 3 or not bool(np.all(np.isfinite(a))):
        raise TripletInitError("%s: cần mảng (N>=3, 3) hữu hạn" % name)
    if float(np.max(np.abs(a))) > 1.0e150:
        raise TripletInitError("%s: biên độ tọa độ quá lớn gây tràn bình phương khoảng cách" % name)
    return a


def _require_pos(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise TripletInitError("%s: không nhận kiểu bool" % name)
    if isinstance(value, np.ndarray):
        if value.ndim != 0 or value.dtype == bool or value.dtype.kind == "b":
            raise TripletInitError("%s: cần số thực vô hướng > 0" % name)
        value = value.item()
        if isinstance(value, (bool, np.bool_)):
            raise TripletInitError("%s: không nhận kiểu bool" % name)
    if not isinstance(value, (int, float, np.integer, np.floating)):
        raise TripletInitError("%s: cần số hữu hạn > 0" % name)
    try:
        val = float(value)
    except (TypeError, ValueError, OverflowError):
        raise TripletInitError("%s: giá trị vượt phạm vi float64" % name) from None
    if not math.isfinite(val) or val <= 0.0:
        raise TripletInitError("%s: cần số hữu hạn > 0, nhận %r" % (name, val))
    return val


def _require_unit_normals(arr: object, name: str) -> np.ndarray:
    n = _require_pts(arr, name)
    row_max = np.max(np.abs(n), axis=1, keepdims=True)
    if not bool(np.all(np.isfinite(row_max))) or bool(np.any(row_max <= 1e-12)):
        raise TripletInitError("%s: chứa vector pháp tuyến độ dài 0 (suy biến)" % name)
    n_scaled = n / row_max
    nn = np.linalg.norm(n_scaled, axis=1, keepdims=True)
    if not bool(np.all(np.isfinite(nn))) or bool(np.any(nn <= 1e-12)):
        raise TripletInitError("%s: chứa vector pháp tuyến suy biến" % name)
    unit = n_scaled / nn
    if not bool(np.all(np.isfinite(unit))):
        raise TripletInitError("%s: chuẩn hóa pháp tuyến không hữu hạn" % name)
    return unit


def _unit_rows(n: np.ndarray) -> np.ndarray:
    return _require_unit_normals(n, "normals")


def farthest_point_indices(pts: np.ndarray, m: int) -> np.ndarray:
    """Farthest-point sampling tất định: bắt đầu từ điểm xa trọng tâm nhất."""
    n = len(pts)
    m = min(int(m), n)
    first = int(np.argmax(np.linalg.norm(pts - pts.mean(axis=0), axis=1)))
    idx = np.empty(m, dtype=np.int64)
    idx[0] = first
    dmin = np.linalg.norm(pts - pts[first], axis=1)
    for i in range(1, m):
        j = int(np.argmax(dmin))
        idx[i] = j
        dmin = np.minimum(dmin, np.linalg.norm(pts - pts[j], axis=1))
    return idx


def _triplet_descriptors(
    pts: np.ndarray, min_edge: float, max_edge: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Trả (verts[T,3] đã sắp theo cạnh đối diện tăng dần, sides[T,3] tăng dần)."""
    comb = _combinations3(len(pts))
    a, b, c = comb[:, 0], comb[:, 1], comb[:, 2]
    dab = np.linalg.norm(pts[a] - pts[b], axis=1)
    dbc = np.linalg.norm(pts[b] - pts[c], axis=1)
    dca = np.linalg.norm(pts[c] - pts[a], axis=1)
    # cạnh đối diện đỉnh a = dbc, đỉnh b = dca, đỉnh c = dab
    opp = np.stack([dbc, dca, dab], axis=1)
    verts = np.stack([a, b, c], axis=1)
    order = np.argsort(opp, axis=1, kind="stable")
    sides = np.take_along_axis(opp, order, axis=1)
    verts = np.take_along_axis(verts, order, axis=1)
    # chiều cao hạ từ đỉnh đối diện cạnh dài nhất / cạnh dài nhất = 2*Area_scaled (chặn tràn O(L^4) Heron)
    s_max = sides[:, 2]
    safe_max = np.where(s_max > 0.0, s_max, 1.0)
    u = sides / safe_max[:, None]
    sp_u = 0.5 * u.sum(axis=1)
    area_u = np.sqrt(np.maximum(sp_u * (sp_u - u[:, 0]) * (sp_u - u[:, 1]) * (sp_u - u[:, 2]), 0.0))
    height_ratio = np.where(s_max > 0.0, 2.0 * area_u, 0.0)
    keep = (sides[:, 0] >= min_edge) & (s_max <= max_edge) & (height_ratio >= _MIN_TRIPLET_HEIGHT_FRAC)
    return verts[keep], sides[keep]


def _combinations3(n: int) -> np.ndarray:
    idx = []
    for a in range(n - 2):
        rest = np.arange(a + 1, n)
        bi, ci = np.triu_indices(len(rest), 1)
        idx.append(np.stack([np.full(len(bi), a), rest[bi], rest[ci]], axis=1))
    return np.vstack(idx).astype(np.int64)


def _kabsch_batch(src: np.ndarray, dst: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """src,dst: (m,3,3) [ứng viên, đỉnh, xyz] -> R (m,3,3), t (m,3), det=+1."""
    cs = src.mean(axis=1, keepdims=True)
    cd = dst.mean(axis=1, keepdims=True)
    h = np.einsum("mki,mkj->mij", src - cs, dst - cd)
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(np.einsum("mji,mkj->mik", vt, u)))  # det(V U^T)
    d = np.where(d == 0.0, 1.0, d)
    diag = np.ones((len(h), 3))
    diag[:, 2] = d
    r = np.einsum("mji,mj,mkj->mik", vt, diag, u)
    t = cd[:, 0, :] - np.einsum("mij,mj->mi", r, cs[:, 0, :])
    return r, t


def _valid_combos(pts: np.ndarray, min_edge: float, max_edge: float) -> np.ndarray:
    """Mọi tổ hợp (a<b<c) có ba cạnh trong [min_edge, max_edge] và không (gần) thẳng hàng (bảo vệ của ImplantVN)."""
    comb = _combinations3(len(pts))
    a, b, c = comb[:, 0], comb[:, 1], comb[:, 2]
    e = np.stack([np.linalg.norm(pts[a] - pts[b], axis=1), np.linalg.norm(pts[b] - pts[c], axis=1),
                  np.linalg.norm(pts[c] - pts[a], axis=1)], axis=1)
    srt = np.sort(e, axis=1)
    s_max = srt[:, 2]
    safe_max = np.where(s_max > 0.0, s_max, 1.0)
    u = srt / safe_max[:, None]
    sp_u = 0.5 * u.sum(axis=1)
    area_u = np.sqrt(np.maximum(sp_u * (sp_u - u[:, 0]) * (sp_u - u[:, 1]) * (sp_u - u[:, 2]), 0.0))
    height_ratio = np.where(s_max > 0.0, 2.0 * area_u, 0.0)
    keep = (srt[:, 0] >= min_edge) & (s_max <= max_edge) & (height_ratio >= _MIN_TRIPLET_HEIGHT_FRAC)
    return comb[keep]


def _cyc_d2(pts: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Bình phương khoảng cách ba cạnh theo vòng (v0v1, v1v2, v2v0) cho các bộ ba có thứ tự ``v`` (m,3)."""
    p0, p1, p2 = pts[v[:, 0]], pts[v[:, 1]], pts[v[:, 2]]
    return np.stack([np.sum((p0 - p1) ** 2, axis=1), np.sum((p1 - p2) ** 2, axis=1),
                     np.sum((p2 - p0) ** 2, axis=1)], axis=1)


def _pair_ang(nrm: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Góc (độ) giữa pháp tuyến của hai cặp đỉnh (v0,v1) và (v1,v2); BSR chỉ kiểm hai cặp này."""
    n0, n1, n2 = nrm[v[:, 0]], nrm[v[:, 1]], nrm[v[:, 2]]
    c = np.stack([np.einsum("ti,ti->t", n0, n1), np.einsum("ti,ti->t", n1, n2)], axis=1)
    return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))


def _bsr_match(ksp, ksn, kdp, kdn, tau, min_e, max_e, ang_tol, k_cap):
    """Khớp bộ ba kiểu BSR: |d2_A - d2_B| < tau trên ba cạnh theo vòng, MỌI hoán vị đỉnh nguồn, hai cặp góc <= ang_tol.

    Trả (nguồn[m,3], đích[m,3] chỉ số keypoint theo đúng tương ứng đỉnh-đỉnh, n_khớp, n_truy_vấn_bị_chặn, lý do).
    """
    sc = _valid_combos(ksp, min_e, max_e)
    dc = _valid_combos(kdp, min_e, max_e)
    no = np.zeros((0, 3), dtype=np.int64)
    if len(sc) == 0 or len(dc) == 0:
        return no, no, 0, 0, "không có bộ ba hợp lệ trong dải cạnh"
    d_d2 = _cyc_d2(kdp, dc)
    d_ang = _pair_ang(kdn, dc)
    tree = cKDTree(d_d2)
    kq = min(k_cap, len(dc))
    out_a, out_b = [], []
    n_trunc = 0
    for perm in _BSR_PERMS:
        sv = sc[:, list(perm)]
        s_d2 = _cyc_d2(ksp, sv)
        s_ang = _pair_ang(ksn, sv)
        for c0 in range(0, len(sv), _BSR_QUERY_CHUNK):
            q = s_d2[c0:c0 + _BSR_QUERY_CHUNK]
            # Cận trên nới rất nhẹ rồi lọc '<' nghiêm ngặt bằng chính phép trừ, để không phụ thuộc quy ước biên của cKDTree.
            dist, nbr = _kd_query(tree, q, k=kq, p=np.inf, distance_upper_bound=tau * (1.0 + 1e-9),
                                  workers=_reg_workers() if len(q) >= 2048 else 1)
            dist = dist.reshape(len(q), -1)
            nbr = nbr.reshape(len(q), -1)
            ok = np.isfinite(dist) & (nbr < len(dc))
            ok &= np.all(np.abs(q[:, None, :] - d_d2[np.minimum(nbr, len(dc) - 1)]) < tau, axis=2)
            if kq == k_cap and kq < len(dc):
                n_trunc += int(np.sum(np.isfinite(dist).all(axis=1)))  # đủ k láng giềng trong tau: có thể còn nữa
            qi, ki = np.nonzero(ok)
            if len(qi) == 0:
                continue
            tj = nbr[qi, ki]
            gi = c0 + qi
            good = np.all(np.abs(s_ang[gi] - d_ang[tj]) <= ang_tol, axis=1)
            out_a.append(sv[gi[good]])
            out_b.append(dc[tj[good]])
    if not out_a:
        return no, no, 0, n_trunc, "không khớp được bộ ba nào (cạnh d^2 / góc pháp tuyến)"
    a = np.vstack(out_a)
    b = np.vstack(out_b)
    return a, b, int(len(a)), n_trunc, ""


def _rank_one_sign(
    sp: np.ndarray, sn: np.ndarray, dp: np.ndarray, dn: np.ndarray, *, edge_tol: float, in_tol: float,
    min_e: float, max_e: float, n_keypoints: int, n_score_points: int, ang_tol: float,
    max_candidates: int, normals_sign: float, seed: int, d_ang: float, d_shift: float,
    method: str = METHOD_IVN, match_tol_mm: float = 0.0, diag: Optional[dict] = None,
    k_cap: int = _TOP_K_PER_TRIPLET,
):
    """Trả (rot, trn, n_in, sums, order, n_scored, reason). rot rỗng nếu không có ứng viên."""
    s_sign = 1.0 if normals_sign == 0.0 else float(normals_sign)
    cos_tol = math.cos(math.radians(ang_tol))
    ks = farthest_point_indices(sp, n_keypoints)
    kd = farthest_point_indices(dp, n_keypoints)
    ksp, ksn = sp[ks], sn[ks]
    kdp, kdn = dp[kd], dn[kd]
    empty = (np.zeros((0, 3, 3)), np.zeros((0, 3)), np.zeros(0, dtype=np.int64), np.zeros(0), np.zeros(0, dtype=np.int64), 0)
    diag = diag if diag is not None else {}
    if method == METHOD_BSR:
        try:
            tau = match_tol_mm * match_tol_mm
            tau_ub = tau * (1.0 + 1e-9)
        except OverflowError:
            raise TripletInitError("match_tol_mm quá lớn gây tràn bình phương khoảng cách") from None
        if not (math.isfinite(tau) and math.isfinite(tau_ub) and tau > 0.0):
            raise TripletInitError("match_tol_mm^2 vượt miền số thực hữu hạn")
        ai, bi, n_matched, n_trunc, why = _bsr_match(ksp, ksn, kdp, kdn, tau, min_e, max_e, ang_tol, k_cap)
        diag["n_matched"] = diag.get("n_matched", 0) + n_matched
        diag["n_trunc"] = diag.get("n_trunc", 0) + n_trunc
        if len(ai) == 0:
            return empty + (why,)
    else:
        sv, ss = _triplet_descriptors(ksp, min_e, max_e)
        dv, ds = _triplet_descriptors(kdp, min_e, max_e)
        if len(sv) == 0 or len(dv) == 0:
            return empty + ("không có bộ ba hợp lệ trong dải cạnh",)
        tree = cKDTree(ds)
        kq = min(k_cap, len(ds))
        dist, nbr = _kd_query(tree, ss, k=kq, p=np.inf, distance_upper_bound=edge_tol,
                              workers=_reg_workers() if len(ss) >= 2048 else 1)
        ti = np.repeat(np.arange(len(ss)), kq)
        tj = nbr.reshape(-1)
        ok = np.isfinite(dist.reshape(-1)) & (tj < len(ds))
        ti, tj = ti[ok], tj[ok]
        if len(ti) == 0:
            return empty + ("không khớp được bộ ba nào",)

        def pair_angles(nrm, verts):
            nv = nrm[verts]
            c = np.stack([np.einsum("ti,ti->t", nv[:, 0], nv[:, 1]), np.einsum("ti,ti->t", nv[:, 1], nv[:, 2]),
                          np.einsum("ti,ti->t", nv[:, 2], nv[:, 0])], axis=1)
            return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))

        sa, da = pair_angles(ksn, sv), pair_angles(kdn, dv)
        good = np.all(np.abs(sa[ti] - da[tj]) <= ang_tol, axis=1)
        ti, tj = ti[good], tj[good]
        if len(ti) == 0:
            return empty + ("mọi ứng viên bị loại do góc pháp tuyến",)
        diag["n_matched"] = diag.get("n_matched", 0) + int(len(ti))
        ai, bi = sv[ti], dv[tj]
    if len(ai) > max_candidates:
        rng = np.random.default_rng(int(seed))
        sel = np.sort(rng.choice(len(ai), size=max_candidates, replace=False))
        ai, bi = ai[sel], bi[sel]
    rot, trn = _kabsch_batch(ksp[ai], kdp[bi])
    sn3 = np.einsum("mij,mkj->mki", rot, ksn[ai])
    cosv = np.einsum("mki,mki->mk", sn3 * s_sign, kdn[bi])
    if normals_sign == 0.0:
        cosv = np.abs(cosv)
    keep = np.all(cosv >= cos_tol, axis=1)
    rot, trn = rot[keep], trn[keep]
    if len(rot) == 0:
        return empty + ("mọi ứng viên bị loại do pháp tuyến sau biến đổi",)
    sc = farthest_point_indices(sp, n_score_points)
    scp, scn = sp[sc], sn[sc]
    dtree = cKDTree(dp)
    n_in = np.zeros(len(rot), dtype=np.int64)
    sums = np.zeros(len(rot))
    coarse_tol = edge_tol  # độ chính xác kỳ vọng của tư thế ba điểm cỡ dung sai cạnh
    for c0 in range(0, len(rot), _SCORE_CHUNK):
        r, t = rot[c0:c0 + _SCORE_CHUNK], trn[c0:c0 + _SCORE_CHUNK]
        p = np.einsum("mij,nj->mni", r, scp) + t[:, None, :]
        d, ix = _nearest_within(dtree, p, coarse_tol, workers=_reg_workers())
        nrm = np.einsum("mij,nj->mni", r, scn)
        cs = np.einsum("mni,mni->mn", nrm * s_sign, dn[ix])
        if normals_sign == 0.0:
            cs = np.abs(cs)
        inl = (d < coarse_tol) & (cs >= cos_tol)
        n_in[c0:c0 + len(r)] = inl.sum(axis=1)
        sums[c0:c0 + len(r)] = np.where(inl, d * d, 0.0).sum(axis=1)
    order = np.lexsort((sums, -n_in))  # nhiều inlier trước, hòa thì tổng d^2 nhỏ (như BSR 0x140b88580)
    n_scored = int(len(rot))
    # Tinh chỉnh ngắn top ứng viên KHÁC NHAU rồi chấm lại với dung sai CHẶT (in_tol): phân biệt được
    # gương/đối xứng/tịnh tiến theo chu kỳ mà dung sai thô không phân biệt được.
    pick: list = []
    for o in order:
        if all(_pose_far(rot[o], trn[o], rot[c], trn[c], d_ang, d_shift) for c in pick):
            pick.append(int(o))
        if len(pick) >= _REFINE_TOP:
            break
    rr = np.zeros((len(pick), 3, 3))
    tt = np.zeros((len(pick), 3))
    n2 = np.zeros(len(pick), dtype=np.int64)
    s2 = np.zeros(len(pick))
    for q, o in enumerate(pick):
        r, t = rot[o].copy(), trn[o].copy()
        for it in range(_REFINE_ITERS):
            rad = coarse_tol + (in_tol - coarse_tol) * min(1.0, it / max(1, _REFINE_ITERS - 2))
            p = scp @ r.T + t
            d, ix = _nearest_within(dtree, p, rad)
            cs = np.einsum("ni,ni->n", (scn @ r.T) * s_sign, dn[ix])
            if normals_sign == 0.0:
                cs = np.abs(cs)
            m = (d < rad) & (cs >= cos_tol)
            if int(m.sum()) < 6:
                break
            dr, dt = _kabsch_batch(p[m][None], dp[ix[m]][None])
            r, t = dr[0] @ r, dr[0] @ t + dt[0]
        rr[q], tt[q] = r, t
        p = scp @ r.T + t
        d, ix = _nearest_within(dtree, p, in_tol)
        cs = np.einsum("ni,ni->n", (scn @ r.T) * s_sign, dn[ix])
        if normals_sign == 0.0:
            cs = np.abs(cs)
        inl = (d < in_tol) & (cs >= cos_tol)
        n2[q] = int(inl.sum())
        s2[q] = float(np.where(inl, d * d, 0.0).sum())
    order2 = np.lexsort((s2, -n2))
    return rr, tt, n2, s2, order2, n_scored, ""


def _pose_far(r1, t1, r2, t2, ang_deg, shift_mm) -> bool:
    dr = r1 @ r2.T
    ang = math.degrees(math.acos(max(-1.0, min(1.0, (float(np.trace(dr)) - 1.0) / 2.0))))
    return ang >= ang_deg or float(np.linalg.norm(t1 - t2)) >= shift_mm


def _req_frac(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise TripletInitError("%s: không nhận kiểu bool" % name)
    if isinstance(value, np.ndarray):
        if value.ndim != 0 or value.dtype == bool or value.dtype.kind == "b":
            raise TripletInitError("%s: cần số thực trong (0, 1]" % name)
        value = value.item()
        if isinstance(value, (bool, np.bool_)):
            raise TripletInitError("%s: không nhận kiểu bool" % name)
    if not isinstance(value, (int, float, np.integer, np.floating)):
        raise TripletInitError("%s: cần số trong (0, 1]" % name)
    try:
        val = float(value)
    except (TypeError, ValueError, OverflowError):
        raise TripletInitError("%s: giá trị vượt phạm vi float64" % name) from None
    if not math.isfinite(val) or not (0.0 < val <= 1.0):
        raise TripletInitError("%s: cần số trong (0, 1], nhận %r" % (name, val))
    return val


def triplet_initial_pose(
    src_pts: np.ndarray,
    src_normals: np.ndarray,
    dst_pts: np.ndarray,
    dst_normals: np.ndarray,
    *,
    edge_tol_mm: float,
    inlier_tol_mm: float,
    min_edge_mm: float,
    max_edge_mm: float,
    min_inlier_fraction: float,
    ambiguity_score_ratio: float,
    distinct_angle_deg: float,
    distinct_shift_mm: float,
    mirror_score_ratio: float,
    n_keypoints: int = 60,
    n_score_points: int = 300,
    normal_angle_tol_deg: float = DEFAULT_NORMAL_ANGLE_TOL_DEG,
    max_candidates: int = 20000,
    top_k: int = 5,
    normals_sign: float = 1.0,
    seed: int = 0,
    method: str = METHOD_BSR,
    match_tol_mm: Optional[float] = None,
    max_matches_per_triplet: int = _TOP_K_PER_TRIPLET,
) -> TripletInitResult:
    """Tìm ứng viên biến đổi cứng nguồn -> đích không cần landmark; FAIL-CLOSED.

    BẮT BUỘC (không mặc định, do caller/người duyệt đặt): ``edge_tol_mm``, ``inlier_tol_mm``,
    ``min_edge_mm``, ``max_edge_mm``, ``min_inlier_fraction``, ``ambiguity_score_ratio`` (ứng viên khác tư thế
    có inlier >= tỉ lệ này * hạng 1 -> mơ hồ), ``distinct_angle_deg``/``distinct_shift_mm`` (hai tư thế coi là
    KHÁC khi lệch xoay hoặc dịch từ ngưỡng này), ``mirror_score_ratio`` (nguồn phản chiếu đạt >= tỉ lệ này *
    hạng 1 -> nghi gương/đối xứng cải). ``ok=False`` khi: dưới ``min_inlier_fraction``, mơ hồ, gương cạnh
    tranh, đám điểm đồng phẳng/thẳng hàng, hoặc dung sai vô nghĩa. ``seed`` chỉ dùng khi bốc bớt ứng viên.

    ``method="bsr_d2_perm"`` (mặc định) BẮT BUỘC ``match_tol_mm`` (tol, mm; ``tau = tol^2`` so trên d^2; BSR quan sát 30.0
    mm, KHÔNG phải mặc định). ``max_matches_per_triplet``: BSR duyệt HẾT mọi cặp khớp; ở đây chặn k láng giềng gần nhất cho mỗi bộ ba có thứ tự để bộ nhớ có cận
    (``n_match_truncated`` đếm truy vấn có thể bị cắt; tăng tham số này để tiến gần hơn BSR). ``edge_tol_mm`` khi đó chỉ còn là bán kính inlier thô của bước chấm điểm đầu.
    ``method="ivn_edge_1map"``: ``edge_tol_mm`` là dung sai cạnh tuyến tính (mm); ``match_tol_mm`` bị bỏ qua.
    ``ok=True`` chỉ nghĩa "đủ tin để làm khởi tạo ICP"; KHÔNG phải tư thế đã được chấp nhận (cổng reg vẫn bắt buộc).
    """
    if method not in METHODS:
        raise TripletInitError("method: phải là một trong %s, nhận %r" % (METHODS, method))
    if method == METHOD_BSR:
        if match_tol_mm is None:
            raise TripletInitError("method=bsr_d2_perm: match_tol_mm là bắt buộc (không có mặc định lâm sàng)")
        match_tol = _require_pos(match_tol_mm, "match_tol_mm")
        try:
            tau_check = match_tol * match_tol
            tau_ub_check = tau_check * (1.0 + 1e-9)
        except OverflowError:
            raise TripletInitError("match_tol_mm quá lớn gây tràn bình phương khoảng cách") from None
        if not (math.isfinite(tau_check) and math.isfinite(tau_ub_check) and tau_check > 0.0):
            raise TripletInitError("match_tol_mm^2 vượt miền số thực hữu hạn (hoặc suy biến về 0)")
    else:
        match_tol = 0.0
    sp = _require_pts(src_pts, "src_pts")
    dp = _require_pts(dst_pts, "dst_pts")
    sn = _require_unit_normals(src_normals, "src_normals")
    dn = _require_unit_normals(dst_normals, "dst_normals")
    if len(sn) != len(sp) or len(dn) != len(dp):
        raise TripletInitError("pháp tuyến phải cùng số hàng với điểm")
    edge_tol = _require_pos(edge_tol_mm, "edge_tol_mm")
    in_tol = _require_pos(inlier_tol_mm, "inlier_tol_mm")
    min_e = _require_pos(min_edge_mm, "min_edge_mm")
    max_e = _require_pos(max_edge_mm, "max_edge_mm")
    ang_tol = _require_pos(normal_angle_tol_deg, "normal_angle_tol_deg")
    min_frac = _req_frac(min_inlier_fraction, "min_inlier_fraction")
    amb_ratio = _req_frac(ambiguity_score_ratio, "ambiguity_score_ratio")
    mir_ratio = _req_frac(mirror_score_ratio, "mirror_score_ratio")
    d_ang = _require_pos(distinct_angle_deg, "distinct_angle_deg")
    d_shift = _require_pos(distinct_shift_mm, "distinct_shift_mm")
    if max_e <= min_e or ang_tol > 180.0:
        raise TripletInitError("cần max_edge_mm > min_edge_mm và normal_angle_tol_deg <= 180")
    if edge_tol >= _MAX_TOL_FRAC_OF_MIN_EDGE * min_e or in_tol >= _MAX_TOL_FRAC_OF_MIN_EDGE * min_e:
        raise TripletInitError("edge_tol_mm và inlier_tol_mm phải < %.2f * min_edge_mm" % _MAX_TOL_FRAC_OF_MIN_EDGE)
    if isinstance(normals_sign, (bool, np.bool_)) or not isinstance(
        normals_sign, (int, float, np.integer, np.floating)
    ):
        raise TripletInitError("normals_sign phải là +1, -1 hoặc 0 (không nhận bool)")
    try:
        normals_sign_f = float(normals_sign)
    except (TypeError, ValueError, OverflowError):
        raise TripletInitError("normals_sign phải là +1, -1 hoặc 0") from None
    if normals_sign_f not in (1.0, -1.0, 0.0):
        raise TripletInitError("normals_sign phải là +1, -1 hoặc 0")
    normals_sign = normals_sign_f
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise TripletInitError("seed: cần số nguyên không âm (không nhận bool)")
    seed = int(seed)
    if seed < 0:
        raise TripletInitError("seed: cần số nguyên >= 0")
    for nm, v in (("n_keypoints", n_keypoints), ("max_matches_per_triplet", max_matches_per_triplet), ("n_score_points", n_score_points),
                  ("max_candidates", max_candidates), ("top_k", top_k)):
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or int(v) < 1:
            raise TripletInitError("%s: cần số nguyên >= 1" % nm)
    n_keypoints = int(n_keypoints)
    max_matches_per_triplet = int(max_matches_per_triplet)
    n_score_points = int(n_score_points)
    max_candidates = int(max_candidates)
    top_k = int(top_k)
    if not 4 <= n_keypoints <= _MAX_KEYPOINTS:
        raise TripletInitError("n_keypoints phải trong [4, %d]" % _MAX_KEYPOINTS)
    diag = float(np.linalg.norm(dp.max(axis=0) - dp.min(axis=0)))
    if in_tol >= _MAX_INLIER_TOL_FRAC_OF_DIAG * diag:
        raise TripletInitError("inlier_tol_mm phải < %.2f * đường chéo bbox đích" % _MAX_INLIER_TOL_FRAC_OF_DIAG)

    fail = np.eye(4)
    diag: dict = {}

    def bad(reason: str) -> TripletInitResult:
        return TripletInitResult(False, fail, 0, 0.0, float("inf"), 0, (), reason, method=method,
                             n_matched_triplets=int(diag.get("n_matched", 0)),
                             n_match_truncated=int(diag.get("n_trunc", 0)))

    for nm, pts in (("nguồn", sp), ("đích", dp)):
        sv_ = np.linalg.svd(pts - pts.mean(axis=0), compute_uv=False)
        if sv_[0] <= 1e-12 or sv_[2] / sv_[0] < _MIN_SV_RATIO:
            return bad("đám điểm %s suy biến (đồng phẳng/thẳng hàng): tư thế không xác định" % nm)

    kw = dict(edge_tol=edge_tol, in_tol=in_tol, min_e=min_e, max_e=max_e, n_keypoints=n_keypoints,
              n_score_points=n_score_points, ang_tol=ang_tol, max_candidates=max_candidates,
              normals_sign=normals_sign, seed=seed, d_ang=d_ang, d_shift=d_shift, method=method,
              match_tol_mm=match_tol, k_cap=int(max_matches_per_triplet))
    rot, trn, n_in, sums, order, n_scored, reason = _rank_one_sign(sp, sn, dp, dn, diag=diag, **kw)
    if len(rot) == 0:
        return bad(reason)

    def mat_of(o):
        m = np.eye(4)
        m[:3, :3] = rot[o]
        m[:3, 3] = trn[o]
        return m

    chosen: list = []
    for o in order:
        if all(_pose_far(rot[o], trn[o], rot[c], trn[c], d_ang, d_shift) for c in chosen):
            chosen.append(int(o))
        if len(chosen) >= max(top_k, 2):
            break
    best = chosen[0]
    n_best = int(n_in[best])
    n_pts_score = min(n_score_points, len(sp))
    frac = float(n_best) / float(n_pts_score)
    second = int(n_in[chosen[1]]) if len(chosen) > 1 else 0
    ambiguous = second >= amb_ratio * n_best and second > 0

    # Chirality: phản chiếu nguồn qua một mặt phẳng bất kỳ (mọi phép cải = phản chiếu * phép xoay thuận,
    # mà bộ ba tìm được phép xoay) rồi chấm điểm lại; nếu khớp tốt ngang thuận => không thể tin tư thế.
    cen = sp.mean(axis=0)
    mirror = np.diag([-1.0, 1.0, 1.0])
    mp = (sp - cen) @ mirror.T + cen
    mn = sn @ mirror.T
    mrot, mtrn, mn_in, _, morder, _, _ = _rank_one_sign(mp, mn, dp, dn, **kw)
    mirror_best = int(mn_in[morder[0]]) if len(mrot) else 0
    mirror_competes = mirror_best >= mir_ratio * n_best and mirror_best > 0

    reasons = []
    if frac < min_frac:
        reasons.append("inlier_fraction %.3f < min_inlier_fraction" % frac)
    if ambiguous:
        reasons.append("mơ hồ: tư thế khác xa có %d vs %d inlier" % (second, n_best))
    if mirror_competes:
        reasons.append("nguồn phản chiếu khớp ngang (%d vs %d): nghi ảnh gương/đối xứng" % (mirror_best, n_best))
    return TripletInitResult(
        ok=not reasons,
        transform=mat_of(best) if not reasons else fail,
        n_inliers=n_best,
        inlier_fraction=frac,
        sum_sq_mm2=float(sums[best]),
        n_candidates_scored=n_scored,
        candidates=tuple(mat_of(c) for c in chosen[:top_k]) if not reasons else (),  # not ok => không có ứng viên để dùng nhầm
        reason="; ".join(reasons),
        second_inliers=second,
        second_fraction=float(second) / float(n_pts_score),
        ambiguous=ambiguous,
        mirror_inliers=mirror_best,
        mirror_competes=mirror_competes,
        method=method,
        n_matched_triplets=int(diag.get("n_matched", 0)),
        n_match_truncated=int(diag.get("n_trunc", 0)),
    )
