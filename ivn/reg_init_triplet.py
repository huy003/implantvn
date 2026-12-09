"""Khởi tạo registration KHÔNG cần landmark bằng khớp bộ ba điểm (opt-in, WP K16).

Bài toán: cho hai bề mặt có pháp tuyến (nguồn = IOS, đích = CBCT) chưa biết tư thế ban đầu
(xoay có thể tới 180 độ), tìm ứng viên biến đổi cứng đủ gần để ICP cục bộ hội tụ đúng.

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
Khác BSR: so cạnh theo khoảng cách tuyến tính (mm) thay cho d^2; dùng KD-tree thay quét tuyến tính
cho bước chấm điểm; khung biến đổi lấy từ Kabsch ba điểm thay cho khung tâm+pháp tuyến.
Đối chiếu khoa học: Fischler & Bolles 1981 (DOI 10.1145/358669.358692); Besl & McKay 1992
(DOI 10.1109/34.121791) cho bước ICP tinh chỉnh sau đó.

Module KHÔNG sửa ``ivn.reg`` và KHÔNG tạo ``passed``: chỉ trả ứng viên tư thế. Tư thế phải đi qua
cổng fail-closed (ICP + ``evaluate_registration_gates``) như mọi tư thế khác.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree

# Hằng số thuật toán (không phải ngưỡng lâm sàng). Nguồn: BlueSkyPlan.exe!0x141a2cf60, DAT_14279f940 = 45.0 (độ).
DEFAULT_NORMAL_ANGLE_TOL_DEG = 45.0
_TOP_K_PER_TRIPLET = 6
_SCORE_CHUNK = 256


class TripletInitError(Exception):
    """Đầu vào không hợp lệ (fail-closed)."""


@dataclass(frozen=True)
class TripletInitResult:
    ok: bool
    transform: np.ndarray            # 4x4 nguồn -> đích (đơn vị ma trận đơn vị nếu not ok)
    n_inliers: int
    inlier_fraction: float
    sum_sq_mm2: float
    n_candidates_scored: int
    candidates: Tuple[np.ndarray, ...]  # tối đa ``top_k`` biến đổi, xếp tốt -> kém
    reason: str


def _require_pts(arr: object, name: str) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != 3 or len(a) < 3 or not np.all(np.isfinite(a)):
        raise TripletInitError("%s: cần mảng (N>=3, 3) hữu hạn" % name)
    return a


def _require_pos(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or float(value) <= 0.0:
        raise TripletInitError("%s: cần số hữu hạn > 0, nhận %r" % (name, value))
    return float(value)


def _unit_rows(n: np.ndarray) -> np.ndarray:
    nn = np.linalg.norm(n, axis=1, keepdims=True)
    return n / np.maximum(nn, 1e-12)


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
    keep = (sides[:, 0] >= min_edge) & (sides[:, 2] <= max_edge)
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
    n_keypoints: int = 60,
    n_score_points: int = 300,
    normal_angle_tol_deg: float = DEFAULT_NORMAL_ANGLE_TOL_DEG,
    max_candidates: int = 20000,
    top_k: int = 5,
    normals_sign: float = 1.0,
    seed: int = 0,
) -> TripletInitResult:
    """Tìm ứng viên biến đổi cứng nguồn -> đích không cần landmark.

    Tham số dung sai (``edge_tol_mm``, ``inlier_tol_mm``, ``min_edge_mm``, ``max_edge_mm``) BẮT BUỘC,
    do người dùng đặt theo mật độ lấy mẫu của hai lưới (khuyến nghị edge_tol ~ khoảng cách keypoint).
    ``normals_sign``: ``+1`` pháp tuyến hai phía cùng quy ước hướng ra ngoài; ``-1`` ngược quy ước;
    ``0`` chấp nhận cả hai (dùng |cos|). ``seed`` chỉ dùng khi phải bốc ngẫu nhiên bớt ứng viên quá nhiều.
    """
    sp = _require_pts(src_pts, "src_pts")
    dp = _require_pts(dst_pts, "dst_pts")
    sn = _unit_rows(_require_pts(src_normals, "src_normals"))
    dn = _unit_rows(_require_pts(dst_normals, "dst_normals"))
    if len(sn) != len(sp) or len(dn) != len(dp):
        raise TripletInitError("pháp tuyến phải cùng số hàng với điểm")
    edge_tol = _require_pos(edge_tol_mm, "edge_tol_mm")
    in_tol = _require_pos(inlier_tol_mm, "inlier_tol_mm")
    min_e = _require_pos(min_edge_mm, "min_edge_mm")
    max_e = _require_pos(max_edge_mm, "max_edge_mm")
    ang_tol = _require_pos(normal_angle_tol_deg, "normal_angle_tol_deg")
    if max_e <= min_e or ang_tol > 180.0:
        raise TripletInitError("cần max_edge_mm > min_edge_mm và normal_angle_tol_deg <= 180")
    if normals_sign not in (1.0, -1.0, 0.0):
        raise TripletInitError("normals_sign phải là +1, -1 hoặc 0")
    for nm, v in (("n_keypoints", n_keypoints), ("n_score_points", n_score_points),
                  ("max_candidates", max_candidates), ("top_k", top_k)):
        if isinstance(v, bool) or not isinstance(v, int) or v < 1:
            raise TripletInitError("%s: cần số nguyên >= 1" % nm)
    if n_keypoints < 4:
        raise TripletInitError("n_keypoints >= 4")

    s_sign = 1.0 if normals_sign == 0.0 else float(normals_sign)
    cos_tol = math.cos(math.radians(ang_tol))

    ks = farthest_point_indices(sp, n_keypoints)
    kd = farthest_point_indices(dp, n_keypoints)
    ksp, ksn = sp[ks], sn[ks]
    kdp, kdn = dp[kd], dn[kd]
    sv, ss = _triplet_descriptors(ksp, min_e, max_e)
    dv, ds = _triplet_descriptors(kdp, min_e, max_e)
    fail = np.eye(4)
    if len(sv) == 0 or len(dv) == 0:
        return TripletInitResult(False, fail, 0, 0.0, float("inf"), 0, (), "không có bộ ba hợp lệ trong dải cạnh")

    tree = cKDTree(ds)
    kq = min(_TOP_K_PER_TRIPLET, len(ds))
    dist, nbr = tree.query(ss, k=kq, p=np.inf, distance_upper_bound=edge_tol)
    ti = np.repeat(np.arange(len(ss)), kq)
    tj = nbr.reshape(-1)
    ok = np.isfinite(dist.reshape(-1)) & (tj < len(ds))
    ti, tj = ti[ok], tj[ok]
    if len(ti) == 0:
        return TripletInitResult(False, fail, 0, 0.0, float("inf"), 0, (), "không khớp được bộ ba nào")

    # Kiểm tra góc pháp tuyến giữa các cặp đỉnh: chênh |Δ góc| <= ang_tol (như BSR) trên ba cặp.
    def pair_angles(nrm: np.ndarray, verts: np.ndarray) -> np.ndarray:
        nv = nrm[verts]  # (T,3,3)
        c01 = np.einsum("ti,ti->t", nv[:, 0], nv[:, 1])
        c12 = np.einsum("ti,ti->t", nv[:, 1], nv[:, 2])
        c20 = np.einsum("ti,ti->t", nv[:, 2], nv[:, 0])
        return np.degrees(np.arccos(np.clip(np.stack([c01, c12, c20], axis=1), -1.0, 1.0)))

    sa = pair_angles(ksn, sv)
    da = pair_angles(kdn, dv)
    good = np.all(np.abs(sa[ti] - da[tj]) <= ang_tol, axis=1)
    ti, tj = ti[good], tj[good]
    if len(ti) == 0:
        return TripletInitResult(False, fail, 0, 0.0, float("inf"), 0, (), "mọi ứng viên bị loại do góc pháp tuyến")

    if len(ti) > max_candidates:
        rng = np.random.default_rng(int(seed))
        sel = np.sort(rng.choice(len(ti), size=max_candidates, replace=False))
        ti, tj = ti[sel], tj[sel]

    src3 = ksp[sv[ti]]  # (m,3,3)
    dst3 = kdp[dv[tj]]
    rot, trn = _kabsch_batch(src3, dst3)

    # Pháp tuyến sau biến đổi phải cùng phía với pháp tuyến đích tương ứng.
    sn3 = np.einsum("mij,mkj->mki", rot, ksn[sv[ti]])
    dn3 = kdn[dv[tj]]
    cosv = np.einsum("mki,mki->mk", sn3 * s_sign, dn3)
    if normals_sign == 0.0:
        cosv = np.abs(cosv)
    keep = np.all(cosv >= cos_tol, axis=1)
    rot, trn = rot[keep], trn[keep]
    if len(rot) == 0:
        return TripletInitResult(False, fail, 0, 0.0, float("inf"), 0, (), "mọi ứng viên bị loại do pháp tuyến sau biến đổi")

    # Chấm điểm: đếm inlier trên tập điểm chấm (FPS) so với toàn bộ điểm đích.
    sc = farthest_point_indices(sp, n_score_points)
    scp, scn = sp[sc], sn[sc]
    dtree = cKDTree(dp)
    n_in = np.zeros(len(rot), dtype=np.int64)
    sums = np.zeros(len(rot))
    for c0 in range(0, len(rot), _SCORE_CHUNK):
        r = rot[c0:c0 + _SCORE_CHUNK]
        t = trn[c0:c0 + _SCORE_CHUNK]
        p = np.einsum("mij,nj->mni", r, scp) + t[:, None, :]
        d, ix = dtree.query(p.reshape(-1, 3), k=1)
        d = d.reshape(len(r), -1)
        ix = ix.reshape(len(r), -1)
        nrm = np.einsum("mij,nj->mni", r, scn)
        cs = np.einsum("mni,mni->mn", nrm * s_sign, dn[ix])
        if normals_sign == 0.0:
            cs = np.abs(cs)
        inl = (d < in_tol) & (cs >= cos_tol)
        n_in[c0:c0 + len(r)] = inl.sum(axis=1)
        sums[c0:c0 + len(r)] = np.where(inl, d * d, 0.0).sum(axis=1)

    order = np.lexsort((sums, -n_in))  # nhiều inlier trước, hòa thì tổng d^2 nhỏ
    # Khử trùng: bỏ ứng viên gần như trùng biến đổi đã chọn (cho danh sách top_k)
    chosen: list = []
    for o in order:
        mat = np.eye(4)
        mat[:3, :3] = rot[o]
        mat[:3, 3] = trn[o]
        dup = False
        for _, m2 in chosen:
            dr = rot[o] @ m2[:3, :3].T
            ang = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(dr) - 1.0) / 2.0))))
            if ang < 3.0 and np.linalg.norm(trn[o] - m2[:3, 3]) < 3.0 * in_tol:
                dup = True
                break
        if not dup:
            chosen.append((int(o), mat))
        if len(chosen) >= top_k:
            break
    best = chosen[0][0]
    n_best = int(n_in[best])
    return TripletInitResult(
        ok=n_best >= 3,
        transform=chosen[0][1],
        n_inliers=n_best,
        inlier_fraction=float(n_best) / float(len(scp)),
        sum_sq_mm2=float(sums[best]),
        n_candidates_scored=int(len(rot)),
        candidates=tuple(m for _, m in chosen),
        reason="" if n_best >= 3 else "số inlier tốt nhất < 3",
    )
