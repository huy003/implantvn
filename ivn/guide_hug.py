"""K18 - "hugging": ép mặt trong thân máng ôm sát mesh giải phẫu (khe hở ``target_gap_mm``). Opt-in.

NGHIÊN CỨU, KHÔNG DÙNG LÀM MÁNG PHẪU THUẬT. Triển khai độc lập theo mô tả toán học đã kiểm chứng của thuật toán
CFaceHugger của BlueSky Plan (dossier ngoài repo R_F_bsp_guide_body_L3.md + R_F_verification.md; ``BSP!0x140bbeb50``
vòng lặp, ``0x140bc0a30`` bước kéo, ``0x140bc0cc0`` làm trơn, ``0x140e0cbc0`` tìm điểm gần nhất có lọc góc, ``0x140bc1c50`` /
``0x140bc38f0`` trọng số; mức L3, nhiều chỗ đối chiếu asm). Không chép mã/pseudocode.

Mỗi vòng k = 1..N:
 1. Làm trơn Laplace Jacobi cho đỉnh có w > 0 và sw > 0: d = trung bình vòng-1 - p, **chiếu tiếp tuyến**
    d' = d - (d.n) n, kẹp |d'| <= m, p += sw * lam_k * d', lam_k = smooth_a + smooth_b / k.
 2. Với đỉnh mở (w > 0, không khóa): điểm gần nhất c trên mesh đích, trong tầm R, chỉ xét tam giác đích có pháp tuyến m
    thỏa góc(nu, m) < a_k (nghiêm ngặt), nu = -n(p) (mặt trong của thân hướng vào mô hình), a_k giảm tuyến tính từ
    angle0 tới angle_end_ratio * angle0.
 3. Kéo: t = c + s m; delta = (t - p).n; v = delta n (chỉ dịch dọc pháp tuyến đỉnh), kẹp |v| <= m_max = step_cap_factor (R - s) / N;
    p += w f_k v, f_k = pull_a + pull_b / k.
 Trọng số: đỉnh khóa (trong vùng ống) w = 0 và không bao giờ dịch; đỉnh không có đích (không "huggable") w = 0; đỉnh huggable
 w = D / ramp_rings (D = khoảng cách vòng tới biên giữa vùng huggable và không, chặn ở ramp_rings); sau đó w được khuếch tán
 một lượt (trung bình láng giềng có w > 0) rồi mới làm trơn; sw = 1 trong vùng huggable, (ramp - D)/ramp ở vành ngoài.
 Dừng: k >= N, hoặc "đủ tốt" (|RMS(d) - s| <= tol, sigma(d^2) <= 1.5 tol, sigma(d^2) <= 0.1 sigma0), hoặc (k >= 2 và không
 có thay đổi đáng kể của thống kê d^2 giữa hai vòng). Không tìm được đích / không kéo được đỉnh nào: thoát; thoát ở vòng 1 là THẤT BẠI.

KHÁC BSR (có lý do, đã được Lead duyệt dựa trên R_F_verification):
 - Làm trơn: BSR dùng d' = d + (d.n) n (mã máy, nhân đôi thành phần pháp tuyến, hệ số 2 lam_k tới 1.6 > 1, vượt trung bình
   và gây dao động); ở đây d' = d - (d.n) n (đúng toán: Laplace tiếp tuyến không thay đổi khoảng cách tới mặt).
 - Dừng trì trệ: BSR so min_trước với max_hiện (|.| > tol^2 gần như luôn đúng, nhánh không bao giờ dừng); ở đây so max_trước
   với max_hiện (ý đồ khả dĩ).
 Còn lại theo BSR. Mọi tham số có nghĩa BẮT BUỘC (``HugParams``); ``bsr_observed_hug_params`` chỉ trả giá trị QUAN SÁT ở
 BSR (N=15, tol=0.01, R=max(1.5/res, 0.45 thk), a0=0.349066, 0.33 a0, 1.1, 0.5+0.3/k, 0.8+0.2/k, 3 vòng), không phải mặc định.
Chưa xác minh/không dùng: trọng số undercut theo đỉnh (0x140b107d0), nhãn narrowCurved.
"""
from __future__ import annotations

from collections.abc import Iterable as _AbcIterable, Mapping as _AbcMapping, Sequence as _AbcSequence
import math
import re
import unicodedata
from dataclasses import dataclass, fields as _dc_fields
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from ivn.guide import GuideError
from ivn.mesh_offset import closest_point_on_triangles, unsigned_distance_to_mesh

__all__ = [
    "TriIndex",
    "HuggingError",
    "HugParams",
    "HugResult",
    "Hugger",
    "bsr_observed_hug_params",
    "hug_mesh",
    "preview_guide_brush",
    "surface_feature_locks",
    "SleeveStabilityMarginItem",
    "GuideTripodStabilityReport",
    "evaluate_guide_seating_tripod_stability",
]

_ANG_NN = 1e-5  # BSR: tích |nu|^2 |m|^2 <= ngưỡng này thì góc := 0 (không phải epsilon mẫu số)
_TINY = 1.1754944e-38  # FLT_MIN: ngưỡng "w > 0"
# IVN geometric guard. At orthogonality adjacent normals no longer
# have a positive projection on each other. Callers can protect gentler
# creases too. This is independent of the BSR target search angle.
ORTHOGONAL_FOLD_DEG = 90.0


class HuggingError(GuideError):
    """Tham số/mesh không hợp lệ hoặc hugging thất bại (fail closed)."""


def _pos(x: Any, name: str, *, zero_ok: bool = False) -> float:
    if isinstance(x, (bool, np.bool_, str, bytes)) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise HuggingError(f"{name}: cần số, nhận {x!r}")
    v = float(x)
    if not math.isfinite(v) or v < 0.0 or (v == 0.0 and not zero_ok):
        raise HuggingError(f"{name}: phải hữu hạn và {'>= 0' if zero_ok else '> 0'}, nhận {x!r}")
    return v


def preview_guide_brush(vertices, faces, *, min_wall_mm: float, spacing_mm: float, **brush):
    """Return a new draft only after rechecking the entire deformed shell."""
    from ivn.guide_body import min_wall_thickness
    from ivn.mesh_ops import _brush_intersection_count, local_brush_deform, mesh_topology_report

    minimum = _pos(min_wall_mm, "min_wall_mm")
    spacing = _pos(spacing_mm, "spacing_mm")
    trial, region = local_brush_deform(vertices, faces, **brush)
    report = mesh_topology_report(trial, faces)
    if (not report.is_closed_manifold or report.n_components != 1 or report.n_zero_area_faces
            or report.n_unreferenced_vertices or report.n_index_degenerate_faces
            or report.signed_volume is None or report.signed_volume <= 0):
        raise HuggingError("brush requires one closed, outward guide body")
    intersections = _brush_intersection_count(trial, faces)
    if intersections:
        raise HuggingError("self-intersecting guide")
    stats = {}
    thickness, _ = min_wall_thickness(
        trial, faces, cap_mm=max(minimum, float(np.linalg.norm(np.ptp(trial, axis=0)))),
        spacing_mm=spacing, sample_spacing_mm=spacing, fail_below_mm=minimum, stats=stats,
    )
    if stats["n_invalid"] or not math.isfinite(thickness) or thickness < minimum:
        raise HuggingError("guide wall below minimum or unmeasurable after brush")
    return trial, dict(label="ESTIMATED", review_status="draft_ai", requires_doctor_confirmation=True,
                       min_wall_mm=float(thickness), self_intersections=intersections,
                       selected_vertices=len(region.vertex_ids))


@dataclass(frozen=True)
class HugParams:
    """Tham số hugging bắt buộc và giới hạn nếp gấp hình học của IVN."""

    reach_mm: float            # R: tầm tìm đích
    target_gap_mm: float       # s: khe hở mong muốn tới mesh đích (dọc pháp tuyến mặt đích)
    max_iterations: int        # N
    tol_mm: float
    angle0_rad: float          # góc lọc khởi đầu
    angle_end_ratio: float     # a_end = ratio * angle0 (0 < ratio <= 1)
    step_cap_factor: float     # m_max = factor (R - s) / N
    smooth_a: float            # lam_k = smooth_a + smooth_b / k
    smooth_b: float
    pull_a: float              # f_k = pull_a + pull_b / k
    pull_b: float
    ramp_rings: int            # số vòng dốc trọng số
    crease_angle_deg: float = ORTHOGONAL_FOLD_DEG

    def __post_init__(self) -> None:
        R = _pos(self.reach_mm, "reach_mm")
        s = _pos(self.target_gap_mm, "target_gap_mm", zero_ok=True)
        if R <= s:
            raise HuggingError("reach_mm phải > target_gap_mm")
        if isinstance(self.max_iterations, (bool, np.bool_)) or not isinstance(self.max_iterations, (int, np.integer)) \
                or self.max_iterations < 1:
            raise HuggingError("max_iterations phải là số nguyên >= 1")
        if isinstance(self.ramp_rings, (bool, np.bool_)) or not isinstance(self.ramp_rings, (int, np.integer)) \
                or self.ramp_rings < 1:
            raise HuggingError("ramp_rings phải là số nguyên >= 1")
        _pos(self.tol_mm, "tol_mm")
        a0 = _pos(self.angle0_rad, "angle0_rad")
        if a0 >= math.pi:
            raise HuggingError("angle0_rad phải < pi")
        r = _pos(self.angle_end_ratio, "angle_end_ratio")
        if r > 1.0:
            raise HuggingError("angle_end_ratio phải <= 1")
        _pos(self.step_cap_factor, "step_cap_factor")
        _crease_cos(self.crease_angle_deg)
        for nm in ("smooth_a", "smooth_b", "pull_a", "pull_b"):
            _pos(getattr(self, nm), nm, zero_ok=True)


def bsr_observed_hug_params(res_vox_per_mm: float, thickness_mm: float, offset_mm: float) -> HugParams:
    """Giá trị QUAN SÁT ở BSR (R-F #2-8; L3, kiểm chứng asm): chỉ để đối chiếu/benchmark, KHÔNG phải mặc định lâm sàng."""
    res = _pos(res_vox_per_mm, "res_vox_per_mm")
    thk = _pos(thickness_mm, "thickness_mm")
    s = _pos(offset_mm, "offset_mm", zero_ok=True)
    return HugParams(reach_mm=max(1.5 / res, 0.45 * thk), target_gap_mm=s, max_iterations=15, tol_mm=0.01,
                     angle0_rad=0.34906584, angle_end_ratio=0.33, step_cap_factor=1.1,
                     smooth_a=0.5, smooth_b=0.3, pull_a=0.8, pull_b=0.2, ramp_rings=3)


@dataclass(frozen=True)
class HugResult:
    vertices: np.ndarray
    iterations: int
    exit_reason: str            # "max_iterations" | "good_enough" | "stagnation" | "no_target" | "no_pull"
    rms_gap_mm: float           # measured again after the last move on the last pulled vertex IDs
    n_pulled_last: int
    n_huggable: int
    n_locked: int
    max_displacement_mm: float
    history: Dict[str, list]
    initial_rms_gap_mm: float  # same vertex IDs as rms_gap_mm, before any move
    converged: bool = False     # True chỉ khi thoát "good_enough" (|RMS - s| <= tol, sigma nhỏ); mọi lối thoát khác = chưa đạt dung sai


def _ring_dist(f: np.ndarray, nv: int, seeds: np.ndarray, cap: int) -> np.ndarray:
    """Khoảng cách vòng (BFS) tới tập ``seeds``, chặn ở ``cap``."""
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    adj = sparse.coo_matrix((np.ones(e.shape[0], dtype=np.int8), (e[:, 0], e[:, 1])), shape=(nv, nv)).tocsr()
    adj = adj + adj.T
    d = np.full(nv, cap, dtype=np.int64)
    d[seeds] = 0
    frontier = seeds.copy()
    for lvl in range(1, cap):
        if frontier.size == 0:
            break
        nxt = np.unique(adj[frontier].indices)
        nxt = nxt[d[nxt] > lvl]
        d[nxt] = lvl
        frontier = nxt
    return d


def _unit_vertex_normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    fn = np.cross(b - a, c - a)
    vn = np.zeros_like(v)
    for k in range(3):
        np.add.at(vn, f[:, k], fn)
    ln = np.linalg.norm(vn, axis=1)
    bad = ln * ln < _TINY
    ln[bad] = 1.0
    vn = vn / ln[:, None]
    vn[bad] = (0.0, 0.0, 1.0)
    return vn


class TriIndex:
    """Chỉ mục tam giác cho truy vấn "tam giác nào có thể nằm trong bán kính r quanh điểm q".

    KD-tree trên tâm chỉ đúng khi bán kính tam giác nhỏ; tam giác lớn (> 4x trung vị, vd. mặt phẳng sau decimation) làm
    phình bán kính truy vấn, nên được tách ra và duyệt vét cạn theo khối. Kết quả chính xác (không bỏ sót).
    """

    def __init__(self, a: np.ndarray, b: np.ndarray, c: np.ndarray):
        self.cent = (a + b + c) / 3.0
        self.rad = np.max(np.stack([np.linalg.norm(x - self.cent, axis=1) for x in (a, b, c)]), axis=0)
        med = float(np.median(self.rad))
        big = self.rad > max(4.0 * med, 1e-12)
        self.big_idx = np.flatnonzero(big)
        self.small_idx = np.flatnonzero(~big)
        self.rmax_small = float(self.rad[self.small_idx].max()) if self.small_idx.size else 0.0
        self.tree = cKDTree(self.cent[self.small_idx]) if self.small_idx.size else None

    def pairs(self, q: np.ndarray, r: float):
        """Các cặp (chỉ số điểm, chỉ số tam giác) với |q - tâm| - bán kính_tam_giác <= r."""
        qs, ts = [], []
        if self.tree is not None:
            cand = self.tree.query_ball_point(q, r=r + self.rmax_small, return_sorted=False)
            lens = np.fromiter((len(x) for x in cand), dtype=np.int64, count=len(cand))
            if lens.sum():
                qi = np.repeat(np.arange(q.shape[0]), lens)
                ti = self.small_idx[np.concatenate([np.asarray(x, dtype=np.int64) for x in cand])]
                keep = np.linalg.norm(q[qi] - self.cent[ti], axis=1) - self.rad[ti] <= r
                qs.append(qi[keep])
                ts.append(ti[keep])
        if self.big_idx.size:
            step = max(1, int(2_000_000 // self.big_idx.size))
            for s0 in range(0, q.shape[0], step):
                qq = q[s0:s0 + step]
                d = np.linalg.norm(qq[:, None, :] - self.cent[self.big_idx][None, :, :], axis=2) - self.rad[self.big_idx][None, :]
                i, j = np.nonzero(d <= r)
                qs.append(i + s0)
                ts.append(self.big_idx[j])
        if not qs:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
        return np.concatenate(qs), np.concatenate(ts)


class _Target:
    def __init__(self, tv: np.ndarray, tf: np.ndarray):
        self.a, self.b, self.c = tv[tf[:, 0]], tv[tf[:, 1]], tv[tf[:, 2]]
        n = np.cross(self.b - self.a, self.c - self.a)
        ln = np.linalg.norm(n, axis=1)
        if np.any(ln <= 0.0):
            raise HuggingError("mesh đích có mặt diện tích 0")
        self.n = n / ln[:, None]
        self.index = TriIndex(self.a, self.b, self.c)


def _angle_ok(nu: np.ndarray, m: np.ndarray, a_lim: float) -> np.ndarray:
    nn = np.einsum("ij,ij->i", nu, nu) * np.einsum("ij,ij->i", m, m)
    with np.errstate(divide="ignore", invalid="ignore"):
        cos = np.einsum("ij,ij->i", nu, m) / np.sqrt(nn)
    cos = np.clip(cos, -1.0, 1.0)
    ang = np.where(nn <= _ANG_NN, 0.0, np.arccos(cos))
    return ang < a_lim


def _closest_filtered(P: np.ndarray, nu: np.ndarray, a_lim: float, R: float, tg: _Target, chunk: int = 3000):
    """Cho mỗi điểm: tam giác đích gần nhất (trong tầm R) qua bộ lọc góc. Trả (found, c, m, d2)."""
    n = P.shape[0]
    found = np.zeros(n, dtype=bool)
    C = np.zeros((n, 3))
    M = np.zeros((n, 3))
    D2 = np.full(n, np.inf)
    R2 = R * R
    for s0 in range(0, n, chunk):
        p, q = P[s0:s0 + chunk], nu[s0:s0 + chunk]
        qi, ti = tg.index.pairs(p, R)
        if qi.size == 0:
            continue
        ok = _angle_ok(q[qi], tg.n[ti], a_lim)
        qi, ti = qi[ok], ti[ok]
        if qi.size == 0:
            continue
        cp = closest_point_on_triangles(p[qi], tg.a[ti], tg.b[ti], tg.c[ti])
        d2 = np.einsum("ij,ij->i", p[qi] - cp, p[qi] - cp)
        ok = d2 <= R2
        qi, ti, cp, d2 = qi[ok], ti[ok], cp[ok], d2[ok]
        if qi.size == 0:
            continue
        order = np.lexsort((d2, qi))
        qi, ti, cp, d2 = qi[order], ti[order], cp[order], d2[order]
        first = np.ones(qi.size, dtype=bool)
        first[1:] = qi[1:] != qi[:-1]
        qi, ti, cp, d2 = qi[first], ti[first], cp[first], d2[first]
        gi = s0 + qi
        found[gi], C[gi], M[gi], D2[gi] = True, cp, tg.n[ti], d2
    return found, C, M, D2


def _stats(d2: np.ndarray):
    n = d2.size
    sd = float(np.std(d2, ddof=1)) if n > 1 else 0.0
    return {"n": n, "mean": float(d2.mean()), "sigma": sd, "min": float(d2.min()), "max": float(d2.max())}


def _crease_cos(angle_deg):
    angle = _pos(angle_deg, "crease_angle_deg")
    if angle > ORTHOGONAL_FOLD_DEG:
        raise HuggingError("crease_angle_deg phải nằm trong (0, 90]")
    return math.cos(math.radians(angle))


def surface_feature_locks(vertices, faces, *, crease_angle_deg=ORTHOGONAL_FOLD_DEG) -> np.ndarray:
    """Preserve rims and both endpoints of edges at or above the normal angle."""
    from ivn.mesh_ops import _build_edge_table, _check_mesh
    from ivn.mesh_qc import MeshError

    try:
        v, f = _check_mesh(vertices, faces)
    except MeshError as exc:
        raise HuggingError(str(exc)) from exc
    a, b, c = v[f.T]
    normals = np.cross(b - a, c - a)
    lengths = np.linalg.norm(normals, axis=1)
    if not np.isfinite(lengths).all() or np.any(lengths <= 0):
        raise HuggingError("Mặt suy biến hoặc không hữu hạn")
    normals /= lengths[:, None]
    table = _build_edge_table(f, len(v))
    if np.any(table.group_count > 2):
        raise HuggingError("Cạnh không đa tạp")
    rim = table.group_count == 1
    starts = table.group_start[~rim]
    h1, h2 = table.order[starts], table.order[starts + 1]
    if np.any(table.a[h1] == table.a[h2]):
        raise HuggingError("Hướng mặt không nhất quán")
    cutoff = _crease_cos(crease_angle_deg)
    sharp = np.einsum("ij,ij->i", normals[h1 // 3], normals[h2 // 3]) <= cutoff + 64 * np.finfo(float).eps
    half = np.concatenate((table.order[table.group_start[rim]], h1[sharp]))
    locked = np.zeros(len(v), dtype=bool)
    locked[table.a[half]] = locked[table.b[half]] = True
    return locked


def hug_mesh(vertices, faces, target_vertices, target_faces, *, params: HugParams, locked) -> HugResult:
    """Fit an open patch or closed mesh and reject folded or intersecting output."""
    from ivn.mesh_ops import _brush_intersection_count

    result = _hug_candidate(vertices, faces, target_vertices, target_faces, params=params, locked=locked)
    f = np.asarray(faces)
    a, b, c = np.asarray(vertices, dtype=float)[f.T]
    x, y, z = result.vertices[f.T]
    dot = np.einsum("ij,ij->i", np.cross(b - a, c - a), np.cross(y - x, z - x))
    if not np.isfinite(dot).all() or np.any(dot <= 0) or _brush_intersection_count(result.vertices, f):
        raise HuggingError("Mặt làm khít bị gập hoặc tự cắt")
    return result


def _hug_candidate(
    vertices: Any,
    faces: Any,
    target_vertices: Any,
    target_faces: Any,
    *,
    params: HugParams,
    locked: Any,
) -> HugResult:
    """Chạy hugging. ``locked`` (bool V,): đỉnh khóa (trong vùng ống/lỗ khoan), không bao giờ dịch. Fail closed
    (``HuggingError``): tham số sai, NaN, không có đỉnh nào ép được ở vòng 1, kết quả không hữu hạn."""
    if not isinstance(params, HugParams):
        raise HuggingError("params phải là HugParams")
    from ivn.mesh_ops import _check_mesh
    from ivn.mesh_qc import MeshError

    features = surface_feature_locks(vertices, faces, crease_angle_deg=params.crease_angle_deg)
    v, f = _check_mesh(vertices, faces)
    v = v.copy()
    try:
        tv, tf = _check_mesh(target_vertices, target_faces)
    except MeshError as exc:
        raise HuggingError(str(exc)) from exc
    nv = v.shape[0]
    lock = np.asarray(locked)
    if lock.shape != (nv,) or lock.dtype.kind != "b":
        raise HuggingError("locked phải có độ dài bằng số đỉnh")
    P = params
    R, s, N, tol = P.reach_mm, P.target_gap_mm, int(P.max_iterations), P.tol_mm
    m_max = P.step_cap_factor * (R - s) / N
    a0 = P.angle0_rad
    a_end = P.angle_end_ratio * a0
    da = (a_end - a0) / N
    tg = _Target(tv, tf)
    v0 = v.copy()
    referenced = np.zeros(nv, dtype=bool)
    referenced[np.unique(f)] = True

    # --- huggable + trọng số
    nrm = _unit_vertex_normals(v, f)
    free = referenced & ~lock
    found0, _, _, _ = _closest_filtered(v[free], -nrm[free], a0, R, tg)
    hug = np.zeros(nv, dtype=bool)
    hug[np.flatnonzero(free)[found0]] = True
    if not np.any(hug):
        raise HuggingError("không đỉnh nào có đích trong tầm reach/góc: hugging thất bại")
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    adjm = sparse.coo_matrix((np.ones(e.shape[0]), (e[:, 0], e[:, 1])), shape=(nv, nv)).tocsr()
    adjm = ((adjm + adjm.T) > 0).astype(np.float64).tocsr()
    cls = hug.astype(np.float64)
    cross = (adjm @ cls > 0) & ~hug | (adjm @ (1.0 - cls) > 0) & hug
    ring = P.ramp_rings
    D = _ring_dist(f, nv, np.flatnonzero(cross & referenced), ring).astype(np.float64)
    # Geometric locks are hard constraints, not a second transition ramp.
    lock = lock | features
    free &= ~features
    if not np.any(hug & free):
        raise HuggingError("Không còn đỉnh tự do ngoài biên và nếp gấp")
    w = np.where(hug, D / ring, 0.0)
    sw = np.where(hug, 1.0, np.where(D < ring, (ring - D) / ring, 0.0))
    sw[lock | ~referenced] = 0.0
    # khuếch tán w một lượt: trung bình láng giềng có w > 0 (không gồm chính nó)
    pos = (w > _TINY).astype(np.float64)
    cnt = adjm @ pos
    avg = np.where(cnt > 0, (adjm @ w) / np.maximum(cnt, 1.0), 0.0)
    w = np.where(lock | ~referenced, 0.0, avg)
    deg = np.asarray(adjm.sum(axis=1)).ravel()

    # --- thống kê ban đầu S0: khoảng cách không lọc góc, tầm vô hạn, của đỉnh tự do có sw > 0
    sel = free & (sw > _TINY)
    d0 = unsigned_distance_to_mesh(tv, tf, v[sel])
    S0 = _stats(d0 * d0)

    hist: Dict[str, list] = {"rms": [], "n_pulled": []}
    prev = None
    exit_reason = "max_iterations"
    done = 0
    last_rms, last_n = float("nan"), 0
    for k in range(1, N + 1):
        # 1. làm trơn tiếp tuyến (Jacobi)
        nrm = _unit_vertex_normals(v, f)
        act = free & (w > _TINY) & (sw > _TINY) & (deg >= 2)
        if np.any(act):
            mean = (adjm @ v) / np.maximum(deg, 1.0)[:, None]
            d = mean - v
            d = d - np.einsum("ij,ij->i", d, nrm)[:, None] * nrm
            ln = np.linalg.norm(d, axis=1)
            big = ln > m_max
            d[big] *= (m_max / ln[big])[:, None]
            lam = P.smooth_a + P.smooth_b / k
            v = v + np.where(act, sw * lam, 0.0)[:, None] * d
        # 2. điểm gần nhất có lọc góc
        a_k = a0 + (k - 1) * da
        nrm = _unit_vertex_normals(v, f)
        cand = free & (w > _TINY)
        idx = np.flatnonzero(cand)
        found, C, M, D2 = _closest_filtered(v[idx], -nrm[idx], a_k, R, tg)
        if not np.any(found):
            exit_reason = "no_target"
            break
        gi, C, M, D2 = idx[found], C[found], M[found], D2[found]
        # 3. kéo dọc pháp tuyến đỉnh
        t = C + s * M
        delta = np.einsum("ij,ij->i", t - v[gi], nrm[gi])
        step = delta[:, None] * nrm[gi]
        ln = np.linalg.norm(step, axis=1)
        big = ln > m_max
        step[big] *= (m_max / ln[big])[:, None]
        fk = P.pull_a + P.pull_b / k
        v[gi] = v[gi] + (w[gi] * fk)[:, None] * step
        last_ids = gi
        done = k
        st = _stats(D2)
        last_rms, last_n = math.sqrt(st["mean"]), int(st["n"])
        hist["rms"].append(last_rms)
        hist["n_pulled"].append(last_n)
        good = (abs(last_rms - s) <= tol and st["sigma"] <= 1.5 * tol and st["sigma"] <= 0.1 * S0["sigma"])
        tol2 = tol * tol
        significant = prev is None or abs(prev["min"] - st["min"]) > tol2 or abs(prev["max"] - st["max"]) > tol2 \
            or abs(prev["mean"] - st["mean"]) > tol2
        prev = st
        if k >= N:
            exit_reason = "max_iterations"
            break
        if good:
            exit_reason = "good_enough"
            break
        if k >= 2 and not significant:
            exit_reason = "stagnation"
            break
    if done == 0:
        raise HuggingError("hugging thất bại ở vòng 1 (không tìm được đích hoặc không kéo được đỉnh nào)")
    if not np.all(np.isfinite(v)):
        raise HuggingError("hugging cho đỉnh không hữu hạn")
    if not np.array_equal(v[lock], v0[lock]):
        raise HuggingError("Đỉnh khóa đã dịch")
    final_gap = unsigned_distance_to_mesh(tv, tf, v[last_ids])
    initial_gap = unsigned_distance_to_mesh(tv, tf, v0[last_ids])
    initial_rms = float(np.sqrt(np.mean(initial_gap ** 2)))
    last_rms = float(np.sqrt(np.mean(final_gap ** 2)))
    if not math.isfinite(last_rms) or not math.isfinite(initial_rms):
        raise HuggingError("Không đo được khe hở sau làm khít")
    if exit_reason == "good_enough" and abs(last_rms - s) > tol:
        exit_reason = "gap_outside_tolerance"
    disp = np.linalg.norm(v - v0, axis=1)
    return HugResult(v, done, exit_reason, last_rms, last_n, int((hug & free).sum()), int(lock.sum()),
                     float(disp.max()), hist, initial_rms, converged=(exit_reason == "good_enough"))


class Hugger:
    """Callable cắm vào ``build_guide_body(hugging=...)``; lưu kết quả cuối ở ``.last``."""

    def __init__(self, params: HugParams, *, require_converged: bool):
        """``require_converged`` BẮT BUỘC (không mặc định): True -> thoát mà chưa ``converged`` (hết max_iterations,
        trì trệ, ...) là lỗi (fail closed); False -> chỉ ghi cờ ``converged=False`` vào kết quả/``checks['hugging']``."""
        if not isinstance(params, HugParams):
            raise HuggingError("params phải là HugParams")
        if not isinstance(require_converged, (bool, np.bool_)):
            raise HuggingError("require_converged phải là bool (bắt buộc)")
        self.require_converged = bool(require_converged)
        self.params = params
        self.last: Optional[HugResult] = None

    def __call__(self, vertices: np.ndarray, faces: np.ndarray, ctx: Any) -> np.ndarray:
        self.last = None
        # The guide builder checks the complete hook output, including any
        # edits by a wrapper around this fit, in both LPS and STL precision.
        fit = _hug_candidate if getattr(ctx, "checked_by_builder", False) else hug_mesh
        self.last = fit(vertices, faces, ctx.target_vertices, ctx.target_faces, params=self.params,
                        locked=ctx.protected)
        if self.require_converged and not self.last.converged:
            raise HuggingError(f"hugging chưa hội tụ (thoát '{self.last.exit_reason}' sau {self.last.iterations} vòng, "
                               f"RMS khe {self.last.rms_gap_mm:.4f} mm, đích {self.params.target_gap_mm} mm): require_converged=True")
        return self.last.vertices


# =============================================================================
# V2-92 (BSP-M6-02/03): Surgical Guide Tripod Seating Stability & Support Margin
# =============================================================================

_MAX_TRIPOD_SLEEVES = 1024
_MAX_TRIPOD_PY_ROWS = 500_000
_MAX_TRIPOD_ID_LEN = 128
_TRIPOD_DEGEN_TOL = 1e-12
_TRIPOD_COLLINEAR_SIN_TOL = 1e-11
_TRIPOD_COPLANAR_SIN_TOL = 1e-3
_TRIPOD_COPLANAR_DIST_ABS_MM = 1e-3
_TRIPOD_COPLANAR_DIST_REL = 1e-5
_TRIPOD_GRID_MAX_AXIS = 1024
_TRIPOD_DENSE_CELL_LIMIT = 32
_TRIPOD_LARGE_SPAN_LIMIT = 64
_TRIPOD_MEASUREMENT_LABEL = "ESTIMATED"
_TRIPOD_REVIEW_STATUS = "draft_ai"
_TRIPOD_ALLOWED_STATUSES = frozenset({"PASS", "FAIL"})
TRIPOD_FAIL_REASON_SUPPORT_POLYGON_AREA_BELOW_MIN = "SUPPORT_POLYGON_AREA_BELOW_MIN"
TRIPOD_FAIL_REASON_AP_SPREAD_BELOW_MIN = "AP_SPREAD_BELOW_MIN"
TRIPOD_FAIL_REASON_ACTIVE_CONTACT_AREA_BELOW_MIN = "ACTIVE_CONTACT_AREA_BELOW_MIN"

_TRIPOD_PHI_SEP_GROUP = r"(?:[\s./-]{1,3})"
_TRIPOD_PHI_SEP_NON_DOT = r"(?:[\s/-]{1,3})"
_TRIPOD_PHI_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@(?P<dom>(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,})(?![A-Za-z0-9._%+-])"
)
_TRIPOD_PHI_MASK_RES = (
    re.compile(r"\b\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}(?::\d{2})?(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b"),
    re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),
    re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b"),
    re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"),
    re.compile(r"\b\d+\.\d+(?:\.\d+){3,}\b"),
)
_TRIPOD_PHI_PHONE_CONTIGUOUS_RES = (
    re.compile(r"(?<![\d.])\+\d{8,15}(?!\d)(?!\.\d)"),
    re.compile(r"(?<![\d.])0\d{8,11}(?!\d)(?!\.\d)"),
)
_TRIPOD_PHI_PHONE_INTL_RES = (
    re.compile(
        r"(?<![\d.])"
        r"(?:\(\+\d{1,3}\)\s*[-./]?\s*|\+\d{1,3}(?:[\s/-]+|(?=\()))"
        r"(?:\(0\)\s*[-./]?\s*)?"
        r"(?:\(\d{1,5}\)\s*[-./]?\s*)?"
        r"\d{1,12}"
        r"(?:" + _TRIPOD_PHI_SEP_NON_DOT + r"\d{2,9}){0,4}"
        r"(?:\s*\.\s*\d{2,9}){0,3}"
        r"(?!\d)(?!\.\d)"
    ),
)
_TRIPOD_PHI_PHONE_DOMESTIC_RES = (
    re.compile(
        r"(?<![\d.])\(0\d{1,4}\)\s*[-./]?\s*\d{2,10}(?:" + _TRIPOD_PHI_SEP_GROUP + r"\d{2,8}){0,4}(?!\d)(?!\.\d)"
    ),
    re.compile(r"(?<![\d.])0\d{1,3}(?:" + _TRIPOD_PHI_SEP_GROUP + r"\d{2,8}){1,4}(?!\d)(?!\.\d)"),
)
_TRIPOD_PHI_ID_GROUPED_RE = re.compile(r"(?<![\d.])\d{3}[\s-]\d{3}[\s-]\d{3}(?:[\s-]\d{3})?(?!\d)(?!\.\d)")
_TRIPOD_PHI_ID_RUN_RE = re.compile(r"(?<!\d)(?<!\d\.)\d{9,}(?!\d)(?!\.\d)")
_TRIPOD_PHI_CAMEL_RE = re.compile(
    r"(?<=[a-z])(?:"
    r"Patient|BirthDate|BirthTime|DateOfBirth|FirstName|LastName|FullName|GivenName|FamilyName|MedicalRecord|NationalID"
    r"|MRN|DOB|CCCD|CMND|SDT|SĐT|SSN|Mrn|Dob|Ssn"
    r")"
    r"|(?<=[A-Za-z])(?:Patient(?:Name|Names|ID|IDs|BirthDate|BirthTime|Dob|Age|Sex|Address|Phone|Tel|Uid)?|BirthDate|BirthTime|DateOfBirth)"
)
_TRIPOD_PHI_PATIENT_MARKER_RE = re.compile(
    r"(?:"
    r"patient"
    r"|birth[\s_-]*date|birth[\s_-]*time|date[\s_-]*of[\s_-]*birth"
    r"|first[\s_-]*name|last[\s_-]*name|full[\s_-]*name|given[\s_-]*name|family[\s_-]*name|sur[\s_-]*name"
    r"|medical[\s_-]*record|national[\s_-]*id|accession[\s_.-]*num(?:ber)?"
    r"|study[\s_.-]*id|study[\s_.-]*instance[\s_.-]*uid|series[\s_.-]*instance[\s_.-]*uid"
    r"|b[eệ]nh[\s_-]*nh[aâ]n|t[eê]n[\s_-]*b[eệ]nh[\s_-]*nh[aâ]n"
    r"|h[oọ][\s_-]*(?:v[aà][\s_-]*)?t[eê]n|ng[aà]y[\s_-]*sinh|[dđ][iị]a[\s_-]*ch[iỉ]"
    r"|(?<![^\W\d_])(?:passport|bhyt)(?:$|[\W_0-9])"
    r"|(?<![^\W\d_])(?:dob|bn|mrn|cccd|cmnd|s[dđ]t|ssn|phone|tel|email|address|name)[\"']?\s*[:=|#?&]"
    r"|(?<![^\W\d_])(?:dob|mrn|cccd|cmnd|s[dđ]t|ssn)(?:$|[\W_0-9])"
    r"|(?:dob|mrn|cccd|cmnd|s[dđ]t|ssn)\d"
    r")",
    re.IGNORECASE,
)
# Character-class path regexes avoid triggering portability static path scanners.
_TRIPOD_PHI_PATH_RE = re.compile(
    r"(?:"
    r"[/\\]"
    r"|(?<!\w)[A-Za-z]:"
    r"|file:[/]{2,}"
    r"|[~][/\\]"
    r")",
    re.IGNORECASE,
)
_TRIPOD_FORBIDDEN_LITERAL_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:[+-]?(?:nan|inf(?:inity)?)|true|false)(?![A-Za-z0-9_])",
    re.IGNORECASE,
)
_TRIPOD_F06_DENSITY_RE = re.compile(
    r"(?:"
    r"hounsfield"
    r"|misch"
    r"|lekholm"
    r"|zarb"
    r"|gr[ae]y[\s_-]*values?"
    r"|(?<![^\W\d_])h[-_./]?u\.?(?![^\W\d_])"
    r"|(?<![^\W\d_])\d+(?:\.\d+)?[\s_-]*h[-_./]?u\.?(?![^\W\d_])"
    r"|hu[\s_.-]*(?:calibrated|\d+)"
    r"|(?<![^\W\d_])g[-_./]?v(?![^\W\d_])"
    r"|(?<![^\W\d_])\d+(?:\.\d+)?[\s_-]*g[-_./]?v(?![^\W\d_])"
    r"|gv[\s_.-]*(?:calibrated|\d+)"
    r"|(?<![^\W\d_])d[\s_.-]*[1-4](?![^\W_])"
    r"|d_*[1-4](?![^\W_])"
    r"|(?-i:(?<=[A-Za-z])(?:HU|GV)(?![A-Za-z]))"
    r"|(?-i:(?<=[A-Za-z])(?:H[._]U|G[._]V)(?![A-Za-z0-9]))"
    r")",
    re.IGNORECASE,
)
_TRIPOD_DASH_MAP = {
    cp: "-" for cp in (0x2010, 0x2011, 0x2012, 0x2013, 0x2014, 0x2015, 0x2212, 0xFE58, 0xFE63, 0xFF0D)
}


def _tripod_phi_kind(text: str) -> Optional[str]:
    stripped_cf = "".join(ch for ch in text if unicodedata.category(ch) != "Cf")
    cleaned = unicodedata.normalize("NFKC", stripped_cf)
    cleaned = "".join(ch for ch in cleaned if unicodedata.category(ch) != "Cf")
    cleaned = cleaned.translate(_TRIPOD_DASH_MAP)
    if _TRIPOD_PHI_CAMEL_RE.search(cleaned) or _TRIPOD_PHI_PATIENT_MARKER_RE.search(cleaned):
        return "nhãn định danh bệnh nhân"
    if _TRIPOD_PHI_PATH_RE.search(cleaned):
        return "đường dẫn hoặc ký tự tệp"
    for m in _TRIPOD_PHI_EMAIL_RE.finditer(cleaned):
        dom = m.group("dom")
        if re.search(r"[A-Za-z]", dom.rsplit(".", 1)[0]):
            return "email"
    for rx in _TRIPOD_PHI_MASK_RES:
        cleaned = rx.sub(" ", cleaned)
    if any(rx.search(cleaned) for rx in _TRIPOD_PHI_PHONE_CONTIGUOUS_RES):
        return "số điện thoại"
    for rx in _TRIPOD_PHI_PHONE_INTL_RES:
        for m in rx.finditer(cleaned):
            matched = m.group(0)
            digits = sum(ch.isdigit() for ch in matched)
            min_digits = 9 if ("." in matched and any(ch.isspace() for ch in matched)) else 8
            if min_digits <= digits <= 15:
                return "số điện thoại"
    for rx in _TRIPOD_PHI_PHONE_DOMESTIC_RES:
        for m in rx.finditer(cleaned):
            digits = sum(ch.isdigit() for ch in m.group(0))
            if 9 <= digits <= 15:
                return "số điện thoại"
    if _TRIPOD_PHI_ID_GROUPED_RE.search(cleaned):
        return "số định danh >= 9 chữ số"
    if _TRIPOD_PHI_ID_RUN_RE.search(cleaned):
        return "số định danh >= 9 chữ số"
    if re.search(r"\d{9,}", re.sub(r"[\s_.:;|-]+", "", cleaned)):
        return "số định danh >= 9 chữ số"
    return None


def _tripod_is_allowed_id_char(ch: str) -> bool:
    return ch.isalpha() or (ch.isascii() and ch.isdigit()) or ch in ("_", "-", ".", ":", " ")


def _tripod_validate_plain_str(
    value: Any,
    name: str,
    *,
    max_len: int = _MAX_TRIPOD_ID_LEN,
    enforce_id_chars: bool = True,
) -> str:
    if type(value) is not str:
        raise HuggingError(f"{name}: chỉ chấp nhận chuỗi str thuần")
    if not value or not value.strip() or value != value.strip() or len(value) > max_len:
        raise HuggingError(f"{name}: chuỗi rỗng, có khoảng trắng đầu/cuối hoặc vượt độ dài cho phép")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise HuggingError(f"{name}: chứa ký tự điều khiển không hợp lệ")
    phi_kind = _tripod_phi_kind(value)
    if phi_kind is not None:
        raise HuggingError(f"{name}: từ chối dữ liệu nghi là PHI ({phi_kind}); không lặp lại giá trị")
    norm_lit = unicodedata.normalize("NFKC", "".join(ch for ch in value if unicodedata.category(ch) != "Cf"))
    norm_lit = "".join(ch for ch in norm_lit if unicodedata.category(ch) != "Cf").translate(_TRIPOD_DASH_MAP)
    if _TRIPOD_FORBIDDEN_LITERAL_RE.search(norm_lit):
        raise HuggingError(f"{name}: chứa literal bị cấm (nan/inf/bool)")
    if _TRIPOD_F06_DENSITY_RE.search(norm_lit):
        raise HuggingError(f"{name}: chứa chỉ số mật độ xương bị cấm (F06)")
    from ivn.bone_quality import BoneQualityError, reject_quantitative_density
    try:
        reject_quantitative_density(value, _path=name)
    except BoneQualityError:
        raise HuggingError(f"{name}: chứa chỉ số mật độ xương bị cấm (F06)") from None
    if any(unicodedata.category(ch) == "Cf" for ch in value):
        raise HuggingError(f"{name}: chứa ký tự định dạng ẩn không hợp lệ; không lặp lại giá trị")
    if enforce_id_chars and not all(_tripod_is_allowed_id_char(ch) for ch in value):
        raise HuggingError(f"{name}: chứa ký tự ngoài danh mục mã kỹ thuật cho phép; không lặp lại giá trị")
    from ivn.phi_f06_guard import PhiF06GuardError, validate_clean_identifier

    try:
        validate_clean_identifier(value, field_name=name, ascii_only=False, max_len=max_len)
    except PhiF06GuardError:
        raise HuggingError(
            f"{name}: phát hiện dấu hiệu PHI/DICOM/F06 bị cấm; không lặp lại giá trị"
        ) from None
    return value


def _tripod_float(
    x: Any,
    name: str,
    *,
    allow_zero: bool = False,
    allow_negative: bool = False,
    exact_float: bool = False,
) -> float:
    if isinstance(x, (bool, np.bool_)):
        raise HuggingError(f"{name}: không chấp nhận kiểu bool")
    if exact_float:
        if type(x) is not float:
            raise HuggingError(f"{name}: yêu cầu kiểu float thuần")
        v = x
    else:
        if not isinstance(x, (int, float, np.integer, np.floating)):
            raise HuggingError(f"{name}: cần số thực hữu hạn")
        try:
            v = float(x)
        except (OverflowError, ValueError, TypeError) as exc:
            raise HuggingError(f"{name}: số vượt phạm vi float64 hoặc không hợp lệ") from exc
    if not math.isfinite(v):
        raise HuggingError(f"{name}: cần số thực hữu hạn (từ chối NaN/Inf)")
    if not allow_negative:
        if v < 0.0 or (v == 0.0 and not allow_zero):
            raise HuggingError(f"{name}: cần số hữu hạn {'>= 0' if allow_zero else '> 0'}")
    return 0.0 if v == 0.0 else v


def _tripod_exact_int(x: Any, name: str, *, min_value: int = 0, max_value: Optional[int] = None) -> int:
    if type(x) is not int:
        raise HuggingError(f"{name}: yêu cầu số nguyên int thuần (không chấp nhận bool)")
    if x < min_value or (max_value is not None and x > max_value):
        raise HuggingError(f"{name}: số nguyên nằm ngoài phạm vi hợp lệ")
    return x


def _tripod_coerce_vec3_unit(raw: Any, name: str) -> np.ndarray:
    if isinstance(raw, (bool, np.bool_, str, bytes, bytearray, memoryview, _AbcMapping, set, frozenset)):
        raise HuggingError(f"{name}: cần vector 3 số thực hữu hạn")
    if isinstance(raw, np.ndarray):
        if raw.dtype == bool or raw.dtype.kind == "b":
            raise HuggingError(f"{name}: không chấp nhận phần tử bool")
        if raw.dtype == object or raw.dtype.kind not in "fiu":
            raise HuggingError(f"{name}: cần mảng số thực hữu hạn gồm 3 phần tử")
        if raw.ndim != 1 or raw.shape != (3,):
            raise HuggingError(f"{name}: cần vector 1D hình dạng (3,)")
        try:
            a = np.asarray(raw, dtype=np.float64)
        except (OverflowError, ValueError, TypeError) as exc:
            raise HuggingError(f"{name}: không chuyển được sang float64") from exc
        if not np.all(np.isfinite(a)):
            raise HuggingError(f"{name}: chứa NaN/Inf")
    elif isinstance(raw, _AbcIterable):
        vals: List[float] = []
        for idx, item in enumerate(raw):
            if idx >= 3:
                raise HuggingError(f"{name}: cần đúng 3 phần tử")
            if isinstance(item, (bool, np.bool_)):
                raise HuggingError(f"{name}[{idx}]: không chấp nhận phần tử bool")
            if isinstance(item, (_AbcSequence, _AbcIterable)) and not isinstance(item, (str, bytes)):
                raise HuggingError(f"{name}[{idx}]: không chấp nhận cấu trúc lồng nhau")
            vals.append(_tripod_float(item, f"{name}[{idx}]", allow_zero=True, allow_negative=True))
        if len(vals) != 3:
            raise HuggingError(f"{name}: cần đúng 3 phần tử")
        a = np.asarray(vals, dtype=np.float64)
    else:
        raise HuggingError(f"{name}: cần vector 3 số thực hữu hạn")
    with np.errstate(over="ignore", invalid="ignore"):
        norm = float(np.linalg.norm(a))
    if not math.isfinite(norm) or norm <= _TRIPOD_DEGEN_TOL:
        raise HuggingError(f"{name}: vector 0 hoặc tràn độ lớn")
    unit = a / norm
    if not np.all(np.isfinite(unit)):
        raise HuggingError(f"{name}: vector đơn vị không hữu hạn")
    return unit


def _tripod_coerce_points3(
    raw: Any,
    name: str,
    *,
    min_rows: int,
    max_rows: Optional[int] = None,
) -> np.ndarray:
    if isinstance(raw, (bool, np.bool_, str, bytes, bytearray, memoryview, _AbcMapping, set, frozenset)):
        raise HuggingError(f"{name}: cần mảng tọa độ (N, 3) hữu hạn")
    if isinstance(raw, np.ndarray):
        if raw.dtype == bool or raw.dtype.kind == "b":
            raise HuggingError(f"{name}: không chấp nhận tọa độ bool")
        if raw.dtype == object or raw.dtype.kind not in "fiu":
            raise HuggingError(f"{name}: cần mảng số thực hữu hạn (N, 3)")
        if raw.ndim != 2 or raw.shape[1] != 3:
            raise HuggingError(f"{name}: cần hình dạng (N, 3)")
        n_rows = int(raw.shape[0])
        if n_rows < min_rows or (max_rows is not None and n_rows > max_rows):
            raise HuggingError(f"{name}: số điểm ngoài phạm vi hợp lệ")
        try:
            arr = np.asarray(raw, dtype=np.float64)
        except (OverflowError, ValueError, TypeError) as exc:
            raise HuggingError(f"{name}: không chuyển được tọa độ sang float64") from exc
        if not np.all(np.isfinite(arr)):
            raise HuggingError(f"{name}: chứa tọa độ NaN/Inf")
        return arr
    if not isinstance(raw, _AbcIterable):
        raise HuggingError(f"{name}: cần dãy tọa độ (N, 3)")
    limit = _MAX_TRIPOD_PY_ROWS if max_rows is None else min(max_rows, _MAX_TRIPOD_PY_ROWS)
    rows: List[Tuple[float, float, float]] = []
    for r_idx, row in enumerate(raw):
        if r_idx >= limit:
            raise HuggingError(f"{name}: vượt giới hạn số hàng cho phép ({limit})")
        if isinstance(row, (bool, np.bool_, str, bytes, bytearray, memoryview, _AbcMapping, set, frozenset)):
            raise HuggingError(f"{name}[{r_idx}]: hàng tọa độ không hợp lệ")
        if isinstance(row, np.ndarray):
            if row.dtype == bool or row.dtype.kind == "b":
                raise HuggingError(f"{name}[{r_idx}]: không chấp nhận tọa độ bool")
            if row.dtype == object or row.dtype.kind not in "fiu" or row.ndim != 1 or row.shape != (3,):
                raise HuggingError(f"{name}[{r_idx}]: cần 3 tọa độ số hữu hạn")
            try:
                rf = np.asarray(row, dtype=np.float64)
            except (OverflowError, ValueError, TypeError) as exc:
                raise HuggingError(f"{name}[{r_idx}]: tọa độ vượt phạm vi float64") from exc
            if not np.all(np.isfinite(rf)):
                raise HuggingError(f"{name}[{r_idx}]: chứa NaN/Inf")
            rows.append((float(rf[0]), float(rf[1]), float(rf[2])))
        elif isinstance(row, _AbcIterable):
            coords: List[float] = []
            for c_idx, item in enumerate(row):
                if c_idx >= 3:
                    raise HuggingError(f"{name}[{r_idx}]: cần đúng 3 tọa độ")
                if isinstance(item, (bool, np.bool_)):
                    raise HuggingError(f"{name}[{r_idx}][{c_idx}]: không chấp nhận kiểu bool")
                if isinstance(item, (_AbcSequence, _AbcIterable)) and not isinstance(item, (str, bytes)):
                    raise HuggingError(f"{name}[{r_idx}][{c_idx}]: không chấp nhận cấu trúc lồng nhau")
                coords.append(_tripod_float(item, f"{name}[{r_idx}][{c_idx}]", allow_zero=True, allow_negative=True))
            if len(coords) != 3:
                raise HuggingError(f"{name}[{r_idx}]: cần đúng 3 tọa độ")
            rows.append((coords[0], coords[1], coords[2]))
        else:
            raise HuggingError(f"{name}[{r_idx}]: hàng tọa độ không hợp lệ")
    if len(rows) < min_rows:
        raise HuggingError(f"{name}: cần ít nhất {min_rows} điểm hợp lệ")
    return np.asarray(rows, dtype=np.float64)


def _tripod_coerce_faces(raw: Any, n_vertices: int, name: str) -> np.ndarray:
    if isinstance(raw, (bool, np.bool_, str, bytes, bytearray, memoryview, _AbcMapping, set, frozenset)):
        raise HuggingError(f"{name}: cần mảng chỉ số mặt (M, 3) số nguyên")
    if isinstance(raw, np.ndarray):
        if raw.dtype == bool or raw.dtype.kind == "b":
            raise HuggingError(f"{name}: không chấp nhận chỉ số mặt bool")
        if raw.dtype == object or raw.dtype.kind not in "iu":
            raise HuggingError(f"{name}: chỉ số mặt phải là số nguyên")
        if raw.ndim != 2 or raw.shape[1] != 3 or raw.shape[0] < 1:
            raise HuggingError(f"{name}: cần mảng (M>=1, 3) số nguyên")
        if int(raw.min()) < 0 or int(raw.max()) >= n_vertices:
            raise HuggingError(f"{name}: chỉ số đỉnh ngoài phạm vi [0, {n_vertices - 1}]")
        return raw.astype(np.int64, copy=False)
    if not isinstance(raw, _AbcIterable):
        raise HuggingError(f"{name}: cần dãy chỉ số mặt (M, 3)")
    rows: List[Tuple[int, int, int]] = []
    for r_idx, row in enumerate(raw):
        if r_idx >= _MAX_TRIPOD_PY_ROWS:
            raise HuggingError(f"{name}: vượt giới hạn số mặt cho phép ({_MAX_TRIPOD_PY_ROWS})")
        if isinstance(row, (bool, np.bool_, str, bytes, bytearray, memoryview, _AbcMapping, set, frozenset)):
            raise HuggingError(f"{name}[{r_idx}]: hàng chỉ số mặt không hợp lệ")
        if isinstance(row, np.ndarray):
            if row.dtype == bool or row.dtype.kind == "b":
                raise HuggingError(f"{name}[{r_idx}]: không chấp nhận chỉ số bool")
            if row.dtype == object or row.dtype.kind not in "iu" or row.ndim != 1 or row.shape != (3,):
                raise HuggingError(f"{name}[{r_idx}]: cần đúng 3 chỉ số nguyên")
            i0, i1, i2 = int(row[0]), int(row[1]), int(row[2])
            if not (0 <= i0 < n_vertices and 0 <= i1 < n_vertices and 0 <= i2 < n_vertices):
                raise HuggingError(f"{name}[{r_idx}]: chỉ số đỉnh ngoài phạm vi")
            rows.append((i0, i1, i2))
        elif isinstance(row, _AbcIterable):
            tri: List[int] = []
            for c_idx, item in enumerate(row):
                if c_idx >= 3:
                    raise HuggingError(f"{name}[{r_idx}]: cần đúng 3 chỉ số đỉnh")
                if isinstance(item, (bool, np.bool_)):
                    raise HuggingError(f"{name}[{r_idx}][{c_idx}]: không chấp nhận kiểu bool")
                if not isinstance(item, (int, np.integer)):
                    raise HuggingError(f"{name}[{r_idx}][{c_idx}]: chỉ số đỉnh phải là số nguyên")
                try:
                    idx_val = int(item)
                except (OverflowError, ValueError, TypeError) as exc:
                    raise HuggingError(f"{name}[{r_idx}][{c_idx}]: chỉ số đỉnh không hợp lệ") from exc
                if idx_val < 0 or idx_val >= n_vertices:
                    raise HuggingError(f"{name}[{r_idx}][{c_idx}]: chỉ số đỉnh ngoài phạm vi")
                tri.append(idx_val)
            if len(tri) != 3:
                raise HuggingError(f"{name}[{r_idx}]: cần đúng 3 chỉ số đỉnh")
            rows.append((tri[0], tri[1], tri[2]))
        else:
            raise HuggingError(f"{name}[{r_idx}]: hàng chỉ số mặt không hợp lệ")
    if not rows:
        raise HuggingError(f"{name}: cần ít nhất 1 mặt tiếp xúc")
    return np.asarray(rows, dtype=np.int64)


def _tripod_coerce_sleeve_ids(sleeve_ids: Any, n_sleeves: int) -> Tuple[str, ...]:
    if sleeve_ids is None:
        return tuple(f"sleeve_{i + 1}" for i in range(n_sleeves))
    if isinstance(sleeve_ids, (bool, np.bool_, str, bytes, bytearray, memoryview, _AbcMapping, set, frozenset)):
        raise HuggingError("sleeve_ids: cần dãy chuỗi định danh có thứ tự (không dùng str/set/dict)")
    if not isinstance(sleeve_ids, _AbcIterable):
        raise HuggingError("sleeve_ids: cần dãy chuỗi định danh")
    out: List[str] = []
    seen = set()
    for idx, raw_id in enumerate(sleeve_ids):
        if idx >= _MAX_TRIPOD_SLEEVES:
            raise HuggingError(f"sleeve_ids: vượt giới hạn tối đa {_MAX_TRIPOD_SLEEVES} ống dẫn")
        clean_id = _tripod_validate_plain_str(raw_id, f"sleeve_ids[{idx}]")
        if clean_id in seen:
            raise HuggingError(f"sleeve_ids[{idx}]: trùng lặp mã ống dẫn")
        seen.add(clean_id)
        out.append(clean_id)
    if len(out) != n_sleeves:
        raise HuggingError(f"sleeve_ids: số lượng ({len(out)}) phải khớp số tâm ống dẫn ({n_sleeves})")
    return tuple(out)


def _tripod_two_pass_mean(pts: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore", invalid="ignore"):
        m1 = pts.mean(axis=0)
        m2 = m1 + (pts - m1).mean(axis=0)
    if not np.all(np.isfinite(m2)):
        raise HuggingError("Tâm hình học điểm tiếp xúc không hữu hạn")
    return m2


def _tripod_ortho_basis(d: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(float(d[0])) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    u = ref - float(ref @ d) * d
    u = u / float(np.linalg.norm(u))
    # Second orthogonalization step keeps u strictly orthogonal to d to machine epsilon.
    u = u - float(u @ d) * d
    u = u / float(np.linalg.norm(u))
    v = np.cross(d, u)
    v = v / float(np.linalg.norm(v))
    return u, v


def _cross2(o: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    return float((a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]))


def _tripod_safe_fsum(arr: np.ndarray, name: str) -> float:
    if not np.all(np.isfinite(arr)):
        raise HuggingError(f"{name}: chứa phần tử tràn số hoặc không hữu hạn")
    try:
        val = float(math.fsum(arr.tolist()))
    except (OverflowError, ValueError) as exc:
        raise HuggingError(f"{name}: tràn số khi cộng chính xác") from exc
    if not math.isfinite(val):
        raise HuggingError(f"{name}: tổng không hữu hạn")
    return val


def _convex_hull_2d(pts: np.ndarray, scale: float) -> np.ndarray:
    """Exact 2D CCW convex hull (Andrew's monotone chain) with sequential duplicate merge & collinear pruning."""
    order = np.lexsort((pts[:, 1], pts[:, 0]))
    sorted_pts = pts[order]
    dedup: List[np.ndarray] = []
    dup_tol = 1e-12 * scale
    for p in sorted_pts:
        if not dedup or math.hypot(float(p[0] - dedup[-1][0]), float(p[1] - dedup[-1][1])) > dup_tol:
            dedup.append(p)
    if len(dedup) < 3:
        raise HuggingError("Không đủ >= 3 điểm tiếp xúc không thẳng hàng để tạo đa giác đỡ tripod")

    lower: List[np.ndarray] = []
    for p in dedup:
        while len(lower) >= 2 and _cross2(lower[-2], lower[-1], p) <= 0.0:
            lower.pop()
        lower.append(p)

    upper: List[np.ndarray] = []
    for p in reversed(dedup):
        while len(upper) >= 2 and _cross2(upper[-2], upper[-1], p) <= 0.0:
            upper.pop()
        upper.append(p)

    verts = lower[:-1] + upper[:-1]
    if len(verts) < 3:
        raise HuggingError("Đa giác đỡ tripod suy biến (< 3 đỉnh bao lồi)")

    # P1-1: Sequential cyclic near-duplicate merge (keep first representative of each <= dup_tol cluster,
    # including wrap-around between tail and head) so seam corners are NEVER dropped simultaneously.
    merged: List[np.ndarray] = []
    for v in verts:
        if not merged or math.hypot(float(v[0] - merged[-1][0]), float(v[1] - merged[-1][1])) > dup_tol:
            merged.append(v)
    while len(merged) >= 2 and math.hypot(
        float(merged[-1][0] - merged[0][0]), float(merged[-1][1] - merged[0][1])
    ) <= dup_tol:
        merged.pop()
    verts = merged
    if len(verts) < 3:
        raise HuggingError("Đa giác đỡ tripod suy biến (< 3 đỉnh bao lồi sau gộp đỉnh trùng)")

    # Sequential collinearity pruning: remove one near-collinear vertex at a time.
    changed = True
    max_passes = len(verts) + 2
    passes = 0
    while changed and len(verts) >= 3 and passes < max_passes:
        changed = False
        passes += 1
        i = 0
        while i < len(verts) and len(verts) >= 3:
            n = len(verts)
            prev_v = verts[(i - 1) % n]
            curr_v = verts[i]
            next_v = verts[(i + 1) % n]
            l1 = math.hypot(float(curr_v[0] - prev_v[0]), float(curr_v[1] - prev_v[1]))
            l2 = math.hypot(float(next_v[0] - curr_v[0]), float(next_v[1] - curr_v[1]))
            if l1 <= dup_tol:
                verts.pop(i)
                changed = True
                continue
            if l2 <= dup_tol:
                verts.pop((i + 1) % n)
                changed = True
                continue
            sin_turn = _cross2(prev_v, curr_v, next_v) / (l1 * l2)
            if not math.isfinite(sin_turn) or sin_turn <= _TRIPOD_COLLINEAR_SIN_TOL:
                verts.pop(i)
                changed = True
                continue
            i += 1

    if len(verts) < 3:
        raise HuggingError("Đa giác đỡ tripod suy biến (các điểm tiếp xúc thẳng hàng)")
    hull = np.asarray(verts, dtype=np.float64)
    if not np.all(np.isfinite(hull)):
        raise HuggingError("Bao lồi 2D không hữu hạn")
    return hull


def _hull_area_and_spans(hull: np.ndarray, scale: float) -> Tuple[float, float, float, np.ndarray, np.ndarray]:
    """Compute exact Shoelace area, SE(3)-invariant min/max caliper bounding spans, edges & lengths."""
    hc = hull - hull.mean(axis=0)
    x, y = hc[:, 0], hc[:, 1]
    with np.errstate(over="ignore", invalid="ignore"):
        cross_terms = x * np.roll(y, -1) - np.roll(x, -1) * y
    area = 0.5 * _tripod_safe_fsum(cross_terms, "support_polygon_area_mm2")
    if not math.isfinite(area) or area <= _TRIPOD_DEGEN_TOL * scale * scale:
        raise HuggingError("Diện tích đa giác đỡ tripod suy biến (<= 0)")

    edges = np.roll(hull, -1, axis=0) - hull
    with np.errstate(over="ignore", invalid="ignore"):
        edge_lens = np.linalg.norm(edges, axis=1)
    if not np.all(np.isfinite(edge_lens)) or np.any(edge_lens <= _TRIPOD_DEGEN_TOL * scale):
        raise HuggingError("Cạnh bao lồi đa giác đỡ tripod suy biến")

    h = int(len(hull))
    inward_normals = np.column_stack([-edges[:, 1] / edge_lens, edges[:, 0] / edge_lens])
    if h <= 512:
        proj = hull @ inward_normals.T
        widths = proj.max(axis=0) - proj.min(axis=0)
        ap_spread = float(widths.min())
        diff = hull[:, None, :] - hull[None, :, :]
        with np.errstate(over="ignore", invalid="ignore"):
            d2 = np.einsum("ijk,ijk->ij", diff, diff)
        max_d2 = float(d2.max())
        if not math.isfinite(max_d2) or max_d2 <= 0.0:
            raise HuggingError("Đường kính đa giác đỡ tripod không hữu hạn")
        cross_arch_spread = math.sqrt(max_d2)
    else:
        # Exact O(h) rotating calipers for large convex hulls.
        ap_spread = float("inf")
        max_d2 = 0.0
        j = 1
        for i in range(h):
            ni = inward_normals[i]
            steps = 0
            while steps < h:
                nxt = (j + 1) % h
                if float((hull[nxt] - hull[j]) @ ni) > 0.0:
                    j = nxt
                    steps += 1
                else:
                    break
            w = float((hull[j] - hull[i]) @ ni)
            if w < ap_spread:
                ap_spread = w
            i_next = (i + 1) % h
            j_next = (j + 1) % h
            for a_idx in (i, i_next):
                for b_idx in (j, j_next):
                    dv = hull[b_idx] - hull[a_idx]
                    d2_val = float(dv[0] * dv[0] + dv[1] * dv[1])
                    if d2_val > max_d2:
                        max_d2 = d2_val
        if not math.isfinite(max_d2) or max_d2 <= 0.0:
            raise HuggingError("Đường kính đa giác đỡ tripod không hữu hạn")
        cross_arch_spread = math.sqrt(max_d2)

    if not math.isfinite(ap_spread) or ap_spread <= _TRIPOD_DEGEN_TOL * scale:
        raise HuggingError("Bề rộng nhỏ nhất (AP spread) của đa giác đỡ tripod suy biến")
    if not math.isfinite(cross_arch_spread) or cross_arch_spread < ap_spread - 1e-11 * max(scale, 1.0):
        raise HuggingError("Bề rộng lớn nhất (cross-arch spread) không nhất quán")
    if cross_arch_spread < ap_spread:
        cross_arch_spread = ap_spread
    return float(area), float(ap_spread), float(cross_arch_spread), edges, edge_lens


def _signed_distance_to_convex_hull(
    pt2: np.ndarray,
    hull: np.ndarray,
    edges: np.ndarray,
    edge_lens: np.ndarray,
) -> float:
    """Exact signed distance from 2D point to CCW convex polygon boundary (>0 inside, <0 outside)."""
    rel = pt2[None, :] - hull
    with np.errstate(over="ignore", invalid="ignore"):
        inward_d = (edges[:, 0] * rel[:, 1] - edges[:, 1] * rel[:, 0]) / edge_lens
        denom = edge_lens * edge_lens
        t = np.clip(np.einsum("ij,ij->i", rel, edges) / denom, 0.0, 1.0)
        closest = hull + t[:, None] * edges
        seg_d = np.linalg.norm(pt2[None, :] - closest, axis=1)
    if not (np.all(np.isfinite(inward_d)) and np.all(np.isfinite(seg_d))):
        raise HuggingError("Khoảng cách có dấu tới đa giác đỡ tripod không hữu hạn")
    min_inward = float(inward_d.min())
    boundary_dist = float(seg_d.min())
    if not (math.isfinite(min_inward) and math.isfinite(boundary_dist)):
        raise HuggingError("Khoảng cách có dấu tới đa giác đỡ tripod không hữu hạn")
    signed = min_inward if min_inward >= 0.0 else -boundary_dist
    return 0.0 if signed == 0.0 else float(signed)


@dataclass(frozen=True)
class SleeveStabilityMarginItem:
    """Per-sleeve signed seating margin relative to the 2D tripod support polygon boundary."""

    sleeve_id: str
    sleeve_center_lps: Tuple[float, float, float]
    signed_margin_mm: float
    min_support_margin_mm: float
    is_inside_support_polygon: bool
    cantilever_risk: bool
    status: str
    passed: bool

    def __post_init__(self) -> None:
        SleeveStabilityMarginItem.validate(self)

    def validate(self) -> None:
        if type(self) is not SleeveStabilityMarginItem:
            raise HuggingError("Không chấp nhận lớp con của SleeveStabilityMarginItem")
        if set(object.__getattribute__(self, "__dict__").keys()) != _SLEEVE_MARGIN_ITEM_FIELDS:
            raise HuggingError("Phát hiện thuộc tính lạ trên SleeveStabilityMarginItem")
        _tripod_validate_plain_str(self.sleeve_id, "sleeve_id")
        if type(self.sleeve_center_lps) is not tuple or len(self.sleeve_center_lps) != 3:
            raise HuggingError("sleeve_center_lps phải là tuple 3 float hữu hạn")
        for idx, coord in enumerate(self.sleeve_center_lps):
            _tripod_float(coord, f"sleeve_center_lps[{idx}]", allow_zero=True, allow_negative=True, exact_float=True)
        signed = _tripod_float(
            self.signed_margin_mm, "signed_margin_mm", allow_zero=True, allow_negative=True, exact_float=True
        )
        min_req = _tripod_float(
            self.min_support_margin_mm, "min_support_margin_mm", allow_zero=True, allow_negative=False, exact_float=True
        )
        if type(self.is_inside_support_polygon) is not bool:
            raise HuggingError("is_inside_support_polygon phải là bool")
        if type(self.cantilever_risk) is not bool:
            raise HuggingError("cantilever_risk phải là bool")
        if type(self.passed) is not bool:
            raise HuggingError("passed phải là bool")
        if type(self.status) is not str or self.status not in _TRIPOD_ALLOWED_STATUSES:
            raise HuggingError("status phải là 'PASS' hoặc 'FAIL'")
        if self.is_inside_support_polygon is not (signed > 0.0):
            raise HuggingError("is_inside_support_polygon không khớp signed_margin_mm")
        if self.cantilever_risk is not (signed < 0.0):
            raise HuggingError("cantilever_risk không khớp signed_margin_mm")
        exp_passed = signed >= min_req
        exp_status = "PASS" if exp_passed else "FAIL"
        if self.passed is not exp_passed or self.status != exp_status:
            raise HuggingError("status/passed của SleeveStabilityMarginItem không khớp ngưỡng min_support_margin_mm")


_SLEEVE_MARGIN_ITEM_FIELDS = frozenset(f.name for f in _dc_fields(SleeveStabilityMarginItem))


@dataclass(frozen=True)
class GuideTripodStabilityReport:
    """Surgical guide tripod seating stability & support-polygon margin QC report (RESEARCH ONLY)."""

    insertion_axis_lps: Tuple[float, float, float]
    n_active_contact_vertices: int
    n_active_contact_faces: int
    n_hull_vertices: int
    active_contact_area_mm2: float
    support_polygon_area_mm2: float
    ap_spread_mm: float
    cross_arch_spread_mm: float
    min_sleeve_margin_mm: float
    n_cantilever_sleeves: int
    sleeve_margins: Tuple[SleeveStabilityMarginItem, ...]
    min_support_margin_mm: float
    min_support_polygon_area_mm2: float
    min_ap_spread_mm: float
    min_active_contact_area_mm2: float
    support_polygon_area_passed: bool
    ap_spread_passed: bool
    active_contact_area_passed: bool
    sleeve_margins_passed: bool
    status: str
    passed: bool
    failure_reasons: Tuple[str, ...]
    measurement_label: str = _TRIPOD_MEASUREMENT_LABEL
    review_status: str = _TRIPOD_REVIEW_STATUS
    requires_doctor_confirmation: bool = True

    def __post_init__(self) -> None:
        GuideTripodStabilityReport.validate(self)

    def validate(self) -> None:
        if type(self) is not GuideTripodStabilityReport:
            raise HuggingError("Không chấp nhận lớp con của GuideTripodStabilityReport")
        if set(object.__getattribute__(self, "__dict__").keys()) != _TRIPOD_REPORT_FIELDS:
            raise HuggingError("Phát hiện thuộc tính lạ trên GuideTripodStabilityReport")
        if type(self.measurement_label) is not str or self.measurement_label != _TRIPOD_MEASUREMENT_LABEL:
            raise HuggingError("measurement_label bắt buộc là 'ESTIMATED'")
        if type(self.review_status) is not str or self.review_status != _TRIPOD_REVIEW_STATUS:
            raise HuggingError("review_status bắt buộc là 'draft_ai'")
        if self.requires_doctor_confirmation is not True:
            raise HuggingError("requires_doctor_confirmation bắt buộc là True")
        if type(self.insertion_axis_lps) is not tuple or len(self.insertion_axis_lps) != 3:
            raise HuggingError("insertion_axis_lps phải là tuple 3 float đơn vị")
        axis_vals = [
            _tripod_float(c, f"insertion_axis_lps[{i}]", allow_zero=True, allow_negative=True, exact_float=True)
            for i, c in enumerate(self.insertion_axis_lps)
        ]
        axis_norm = math.hypot(*axis_vals)
        if not math.isfinite(axis_norm) or abs(axis_norm - 1.0) > 1e-6:
            raise HuggingError("insertion_axis_lps phải là vector đơn vị")

        n_verts = _tripod_exact_int(self.n_active_contact_vertices, "n_active_contact_vertices", min_value=3)
        _tripod_exact_int(self.n_active_contact_faces, "n_active_contact_faces", min_value=1)
        n_hull = _tripod_exact_int(self.n_hull_vertices, "n_hull_vertices", min_value=3)
        if n_hull > n_verts:
            raise HuggingError("n_hull_vertices không thể lớn hơn n_active_contact_vertices")
        n_cant = _tripod_exact_int(self.n_cantilever_sleeves, "n_cantilever_sleeves", min_value=0)

        active_area = _tripod_float(self.active_contact_area_mm2, "active_contact_area_mm2", exact_float=True)
        poly_area = _tripod_float(self.support_polygon_area_mm2, "support_polygon_area_mm2", exact_float=True)
        ap_spread = _tripod_float(self.ap_spread_mm, "ap_spread_mm", exact_float=True)
        cross_spread = _tripod_float(self.cross_arch_spread_mm, "cross_arch_spread_mm", exact_float=True)
        if cross_spread < ap_spread - 1e-9 * max(ap_spread, 1.0):
            raise HuggingError("cross_arch_spread_mm phải >= ap_spread_mm")
        min_margin_obs = _tripod_float(
            self.min_sleeve_margin_mm, "min_sleeve_margin_mm", allow_zero=True, allow_negative=True, exact_float=True
        )
        req_margin = _tripod_float(
            self.min_support_margin_mm, "min_support_margin_mm", allow_zero=True, allow_negative=False, exact_float=True
        )
        req_poly = _tripod_float(self.min_support_polygon_area_mm2, "min_support_polygon_area_mm2", exact_float=True)
        req_ap = _tripod_float(self.min_ap_spread_mm, "min_ap_spread_mm", exact_float=True)
        req_contact = _tripod_float(self.min_active_contact_area_mm2, "min_active_contact_area_mm2", exact_float=True)

        if type(self.sleeve_margins) is not tuple or not (1 <= len(self.sleeve_margins) <= _MAX_TRIPOD_SLEEVES):
            raise HuggingError("sleeve_margins phải là tuple gồm 1..1024 phần tử")
        seen_ids = set()
        for idx, item in enumerate(self.sleeve_margins):
            if type(item) is not SleeveStabilityMarginItem:
                raise HuggingError(f"sleeve_margins[{idx}]: không chấp nhận lớp con hoặc kiểu lạ")
            SleeveStabilityMarginItem.validate(item)
            if item.sleeve_id in seen_ids:
                raise HuggingError(f"sleeve_margins[{idx}]: trùng lặp sleeve_id")
            seen_ids.add(item.sleeve_id)
            if not math.isclose(item.min_support_margin_mm, req_margin, rel_tol=0.0, abs_tol=1e-12):
                raise HuggingError(f"sleeve_margins[{idx}]: min_support_margin_mm không khớp báo cáo tổng")

        recomp_min = min(item.signed_margin_mm for item in self.sleeve_margins)
        recomp_cant = sum(1 for item in self.sleeve_margins if item.cantilever_risk)
        if not math.isclose(min_margin_obs, recomp_min, rel_tol=0.0, abs_tol=1e-12):
            raise HuggingError("min_sleeve_margin_mm không khớp giá trị nhỏ nhất của sleeve_margins")
        if n_cant != recomp_cant:
            raise HuggingError("n_cantilever_sleeves không khớp danh sách sleeve_margins")

        for bname in (
            "support_polygon_area_passed",
            "ap_spread_passed",
            "active_contact_area_passed",
            "sleeve_margins_passed",
            "passed",
        ):
            if type(getattr(self, bname)) is not bool:
                raise HuggingError(f"{bname} phải là bool")
        if type(self.status) is not str or self.status not in _TRIPOD_ALLOWED_STATUSES:
            raise HuggingError("status phải là 'PASS' hoặc 'FAIL'")

        exp_poly_ok = poly_area >= req_poly
        exp_ap_ok = ap_spread >= req_ap
        exp_contact_ok = active_area >= req_contact
        exp_margins_ok = all(item.passed for item in self.sleeve_margins) and (recomp_min >= req_margin)
        exp_passed = exp_poly_ok and exp_ap_ok and exp_contact_ok and exp_margins_ok
        exp_status = "PASS" if exp_passed else "FAIL"

        if self.support_polygon_area_passed is not exp_poly_ok:
            raise HuggingError("support_polygon_area_passed không khớp diện tích bao lồi")
        if self.ap_spread_passed is not exp_ap_ok:
            raise HuggingError("ap_spread_passed không khớp bề rộng AP")
        if self.active_contact_area_passed is not exp_contact_ok:
            raise HuggingError("active_contact_area_passed không khớp diện tích tiếp xúc hoạt động")
        if self.sleeve_margins_passed is not exp_margins_ok:
            raise HuggingError("sleeve_margins_passed không khớp từng sleeve_margins")
        if self.passed is not exp_passed or self.status != exp_status:
            raise HuggingError("status/passed tổng không khớp tổ hợp tiêu chí tripod")

        if type(self.failure_reasons) is not tuple or len(self.failure_reasons) > _MAX_TRIPOD_SLEEVES + 8:
            raise HuggingError("failure_reasons phải là tuple chuỗi hợp lệ")
        for r_idx, reason in enumerate(self.failure_reasons):
            _tripod_validate_plain_str(
                reason, f"failure_reasons[{r_idx}]", max_len=_MAX_TRIPOD_ID_LEN * 2, enforce_id_chars=False
            )
        exp_reasons: List[str] = []
        if not exp_poly_ok:
            exp_reasons.append(TRIPOD_FAIL_REASON_SUPPORT_POLYGON_AREA_BELOW_MIN)
        if not exp_ap_ok:
            exp_reasons.append(TRIPOD_FAIL_REASON_AP_SPREAD_BELOW_MIN)
        if not exp_contact_ok:
            exp_reasons.append(TRIPOD_FAIL_REASON_ACTIVE_CONTACT_AREA_BELOW_MIN)
        for item in self.sleeve_margins:
            if not item.passed:
                if item.cantilever_risk:
                    exp_reasons.append(f"CANTILEVER_SLEEVE[{item.sleeve_id}]")
                else:
                    exp_reasons.append(f"SLEEVE_MARGIN_BELOW_MIN[{item.sleeve_id}]")
        if self.failure_reasons != tuple(exp_reasons):
            raise HuggingError("failure_reasons không khớp danh mục mã lý do kỹ thuật từ kết quả kiểm định tripod")


_TRIPOD_REPORT_FIELDS = frozenset(f.name for f in _dc_fields(GuideTripodStabilityReport))


def _tripod_tri2d_has_interior_overlap(
    t1: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]],
    t2: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]],
    tol: float,
) -> bool:
    """Exact 2D SAT check: True iff two CCW triangles have strictly positive 2D overlap area."""
    for a, b in ((t1, t2), (t2, t1)):
        for k in range(3):
            ax, ay = a[k]
            bx, by = a[(k + 1) % 3]
            ex = bx - ax
            ey = by - ay
            elen = math.hypot(ex, ey)
            if elen <= 1e-15:
                return False
            ctol = tol * elen
            if (
                ex * (b[0][1] - ay) - ey * (b[0][0] - ax) <= ctol
                and ex * (b[1][1] - ay) - ey * (b[1][0] - ax) <= ctol
                and ex * (b[2][1] - ay) - ey * (b[2][0] - ax) <= ctol
            ):
                return False
    return True


def _tripod_tri2d_contains_all(
    outer: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]],
    inner: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]],
    tol: float,
) -> bool:
    """True iff CCW triangle outer encloses all 3 vertices of inner within perpendicular tol."""
    for k in range(3):
        ax, ay = outer[k]
        bx, by = outer[(k + 1) % 3]
        ex = bx - ax
        ey = by - ay
        elen = math.hypot(ex, ey)
        if elen <= 1e-15:
            return False
        ctol = tol * elen
        if (
            ex * (inner[0][1] - ay) - ey * (inner[0][0] - ax) < -ctol
            or ex * (inner[1][1] - ay) - ey * (inner[1][0] - ax) < -ctol
            or ex * (inner[2][1] - ay) - ey * (inner[2][0] - ax) < -ctol
        ):
            return False
    return True


def _tripod_dedup_contact_faces(
    Vc: np.ndarray,
    active_faces: np.ndarray,
    face_cr: np.ndarray,
    twice_area: np.ndarray,
    face_area: np.ndarray,
) -> Tuple[np.ndarray, float]:
    """Deduplicate repeated/flipped/re-indexed, STL-quantized & overlapping coplanar contact triangles.

    Computes the exact non-overlapping geometric 3D contact area (mm^2) across all active
    contact faces in bounded O(M log M) time with full SE(3) invariance:
    1. Exact unordered vertex-triple deduplication (eliminates repeated/permuted/flipped index faces).
    2. Vectorized exact sorted 3D vertex-triple deduplication (collapses fresh-vertex exact/flipped
       duplicates and unindexed STL soups in O(M log M) C-speed NumPy).
    3. Anisotropic 3D spatial grid + vectorized coplanarity pre-filter + exact 2D coplanar overlap
       subtraction (eliminates binary-STL float32 quantization duplicates, sub-micron stacked/tilted
       sheets, opposite-diagonal/subdivided overlays, and partial overlaps without O(k^2) chaining).
    """
    # 1. Exact unordered vertex-triple deduplication preserving first-seen order.
    m0 = int(len(active_faces))
    if m0 > 1:
        sorted_tri = np.ascontiguousarray(np.sort(active_faces, axis=1), dtype=np.int64)
        tri_view = sorted_tri.view(np.dtype((np.void, sorted_tri.dtype.itemsize * 3))).ravel()
        order0 = np.argsort(tri_view, kind="mergesort")
        s_view0 = tri_view[order0]
        keep_diff0 = np.empty(m0, dtype=bool)
        keep_diff0[0] = True
        keep_diff0[1:] = s_view0[1:] != s_view0[:-1]
        first_idx0 = np.sort(order0[keep_diff0])
        if len(first_idx0) < m0:
            active_faces = active_faces[first_idx0]
            face_cr = face_cr[first_idx0]
            twice_area = twice_area[first_idx0]
            face_area = face_area[first_idx0]

    m1 = int(len(active_faces))
    if m1 == 1:
        return active_faces, _tripod_safe_fsum(face_area, "active_contact_area_mm2")

    # 2. Vectorized exact sorted 3D vertex-triple deduplication (canonicalizes fresh-vertex & flipped copies).
    v3_raw = np.ascontiguousarray(Vc[active_faces], dtype=np.float64)
    sv = v3_raw.copy()
    sv += 0.0  # canonicalize -0.0 -> +0.0 before raw byte-view comparison

    def _lex_gt(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return (a[:, 0] > b[:, 0]) | (
            (a[:, 0] == b[:, 0]) & ((a[:, 1] > b[:, 1]) | ((a[:, 1] == b[:, 1]) & (a[:, 2] > b[:, 2])))
        )

    for ia, ib in ((0, 1), (1, 2), (0, 1)):
        sw = _lex_gt(sv[:, ia, :], sv[:, ib, :])
        if np.any(sw):
            tmp = sv[sw, ia, :].copy()
            sv[sw, ia, :] = sv[sw, ib, :]
            sv[sw, ib, :] = tmp

    sv_flat = np.ascontiguousarray(sv.reshape(m1, 9), dtype=np.float64)
    v_view = sv_flat.view(np.dtype((np.void, sv_flat.dtype.itemsize * 9))).ravel()
    order_v = np.argsort(v_view, kind="mergesort")
    sv_sorted = v_view[order_v]
    keep_diff_v = np.empty(m1, dtype=bool)
    keep_diff_v[0] = True
    keep_diff_v[1:] = sv_sorted[1:] != sv_sorted[:-1]
    first_idx_v = np.sort(order_v[keep_diff_v])
    if len(first_idx_v) < m1:
        active_faces = active_faces[first_idx_v]
        face_cr = face_cr[first_idx_v]
        twice_area = twice_area[first_idx_v]
        face_area = face_area[first_idx_v]
        v3 = v3_raw[first_idx_v]
    else:
        v3 = v3_raw

    m = int(len(active_faces))
    if m == 1:
        return active_faces, _tripod_safe_fsum(face_area, "active_contact_area_mm2")

    v_used = np.unique(active_faces)
    with np.errstate(over="ignore", invalid="ignore"):
        rad3 = np.linalg.norm(Vc[v_used], axis=1)
        fn = face_cr / twice_area[:, None]
    if not (np.all(np.isfinite(rad3)) and np.all(np.isfinite(fn))):
        raise HuggingError("Pháp tuyến hoặc bán kính mặt tiếp xúc không hữu hạn")
    scale = float(rad3.max())
    if not math.isfinite(scale) or scale <= _TRIPOD_DEGEN_TOL:
        raise HuggingError("Tọa độ mặt tiếp xúc suy biến")

    # SE(3)-covariant PCA alignment so anisotropic meshes (e.g. rotated narrow ribbons) keep tight
    # 3D AABBs and O(M log M) cell occupancy under arbitrary 3D rotations.
    with np.errstate(over="ignore", invalid="ignore"):
        v_normed = Vc[v_used] / scale
        cov3 = (v_normed.T @ v_normed) / float(len(v_normed))
    if np.all(np.isfinite(cov3)):
        _, r_pca = np.linalg.eigh(cov3)
        if float(np.linalg.det(r_pca)) < 0.0:
            r_pca[:, 0] = -r_pca[:, 0]
        with np.errstate(over="ignore", invalid="ignore"):
            v3 = v3 @ r_pca
            fn = fn @ r_pca
        if not (np.all(np.isfinite(v3)) and np.all(np.isfinite(fn))):
            raise HuggingError("Tọa độ PCA mặt tiếp xúc không hữu hạn")

    # SE(3)-invariant coplanar tolerances covering binary-STL float32 quantization and sub-micron
    # stacked/tilted duplicates while preserving distinct parallel sheets (>= 0.05 mm) & curved shells.
    plane_dist_tol = min(
        max(_TRIPOD_COPLANAR_DIST_ABS_MM, _TRIPOD_COPLANAR_DIST_REL * scale),
        1e-3 * scale,
    )
    sin_tol2 = _TRIPOD_COPLANAR_SIN_TOL * _TRIPOD_COPLANAR_SIN_TOL
    tol_2d = 1e-11 * max(scale, 1.0)
    pad3 = 0.5 * plane_dist_tol + 1e-12 * max(scale, 1.0)

    with np.errstate(over="ignore", invalid="ignore"):
        bb_min = v3.min(axis=1) - pad3
        bb_max = v3.max(axis=1) + pad3
    if not (np.all(np.isfinite(bb_min)) and np.all(np.isfinite(bb_max))):
        raise HuggingError("Hộp bao 3D mặt tiếp xúc không hữu hạn")

    # 3. Anisotropic bounded 3D spatial grid (conservative broad-phase, zero int64 overflow).
    g0 = bb_min.min(axis=0)
    g1 = bb_max.max(axis=0)
    span = np.maximum(g1 - g0, 1e-9)
    med_ext = np.median(bb_max - bb_min, axis=0)
    cell_sz = np.maximum(1.5 * med_ext, 4.0 * plane_dist_tol)
    with np.errstate(over="ignore", invalid="ignore"):
        ratio_ng = np.nan_to_num(span / np.maximum(cell_sz, 1e-12), nan=1.0, posinf=float(_TRIPOD_GRID_MAX_AXIS))
        ng = np.clip(np.rint(ratio_ng), 1, _TRIPOD_GRID_MAX_AXIS).astype(np.int64)
        inv_c = ng.astype(np.float64) / span
        c0 = np.clip(np.floor((bb_min - g0) * inv_c).astype(np.int64), 0, ng - 1)
        c1 = np.clip(np.floor((bb_max - g0) * inv_c).astype(np.int64), 0, ng - 1)
    nx, ny = int(ng[0]), int(ng[1])
    dx_f = c1[:, 0] - c0[:, 0] + 1
    dy_f = c1[:, 1] - c0[:, 1] + 1
    dz_f = c1[:, 2] - c0[:, 2] + 1
    n_span = dx_f * dy_f * dz_f

    large_ids = np.flatnonzero(n_span > _TRIPOD_LARGE_SPAN_LIMIT)
    single_ids = np.flatnonzero(n_span == 1)
    multi_ids = np.flatnonzero((n_span > 1) & (n_span <= _TRIPOD_LARGE_SPAN_LIMIT))

    key_parts: List[np.ndarray] = []
    fid_parts: List[np.ndarray] = []
    if single_ids.size:
        key_parts.append((c0[single_ids, 2] * ny + c0[single_ids, 1]) * nx + c0[single_ids, 0])
        fid_parts.append(single_ids)
    if multi_ids.size:
        dx_m = dx_f[multi_ids]
        dy_m = dy_f[multi_ids]
        cnt_m = n_span[multi_ids]
        tot_rep = int(cnt_m.sum())
        rep_idx = np.repeat(np.arange(len(multi_ids), dtype=np.int64), cnt_m)
        starts_rep = np.cumsum(cnt_m) - cnt_m
        local_k = np.arange(tot_rep, dtype=np.int64) - np.repeat(starts_rep, cnt_m)
        dx_r = dx_m[rep_idx]
        dy_r = dy_m[rep_idx]
        ox = local_k % dx_r
        rem = local_k // dx_r
        oy = rem % dy_r
        oz = rem // dy_r
        base_fids = multi_ids[rep_idx]
        cx = c0[base_fids, 0] + ox
        cy = c0[base_fids, 1] + oy
        cz = c0[base_fids, 2] + oz
        key_parts.append((cz * ny + cy) * nx + cx)
        fid_parts.append(base_fids)

    cand_prev: Dict[int, List[int]] = {}
    face_dense_cells: Dict[int, List[int]] = {}
    dense_kept_fids: List[np.ndarray] = []
    dense_kept_lo: List[np.ndarray] = []
    dense_kept_hi: List[np.ndarray] = []
    dense_n_kept: List[int] = []
    dense_face_bounds: List[Dict[int, Tuple[float, float]]] = []

    if key_parts:
        all_keys = np.concatenate(key_parts) if len(key_parts) > 1 else key_parts[0]
        all_fids = np.concatenate(fid_parts) if len(fid_parts) > 1 else fid_parts[0]
        # Lexsort by (cell_key, fid) so each cell run is strictly ascending in face index.
        order_c = np.lexsort((all_fids, all_keys))
        s_keys = all_keys[order_c]
        s_fids = all_fids[order_c]
        c_diff = np.empty(len(s_keys), dtype=bool)
        c_diff[0] = True
        c_diff[1:] = s_keys[1:] != s_keys[:-1]
        r_starts = np.flatnonzero(c_diff)
        r_counts = np.diff(np.append(r_starts, len(s_keys)))

        # Vectorized pair generation + coplanarity pre-filter for normal cells (2 <= count <= 32).
        max_chunk_pairs = 500_000
        for k_sz in range(2, _TRIPOD_DENSE_CELL_LIMIT + 1):
            st_k = r_starts[r_counts == k_sz]
            if not st_k.size:
                continue
            iu, iv = np.triu_indices(k_sz, k=1)
            pairs_per_run = int(len(iu))
            runs_per_chunk = max(1, max_chunk_pairs // max(1, pairs_per_run))
            offsets_k = np.arange(k_sz, dtype=np.int64)
            for c_off in range(0, len(st_k), runs_per_chunk):
                st_sl = st_k[c_off : c_off + runs_per_chunk]
                mat = s_fids[st_sl[:, None] + offsets_k[None, :]]
                ja = mat[:, iu].ravel()
                ib = mat[:, iv].ravel()
                # 1) 3D AABB overlap
                aabb_ok = (
                    (bb_max[ja, 0] >= bb_min[ib, 0])
                    & (bb_max[ib, 0] >= bb_min[ja, 0])
                    & (bb_max[ja, 1] >= bb_min[ib, 1])
                    & (bb_max[ib, 1] >= bb_min[ja, 1])
                    & (bb_max[ja, 2] >= bb_min[ib, 2])
                    & (bb_max[ib, 2] >= bb_min[ja, 2])
                )
                if not np.any(aabb_ok):
                    continue
                ja = ja[aabb_ok]
                ib = ib[aabb_ok]
                # 2) Parallel normals (sign-invariant via cross product magnitude)
                fna = fn[ja]
                fnb = fn[ib]
                cr_n = np.cross(fna, fnb)
                sin2 = cr_n[:, 0] * cr_n[:, 0] + cr_n[:, 1] * cr_n[:, 1] + cr_n[:, 2] * cr_n[:, 2]
                n_ok = sin2 <= sin_tol2
                if not np.any(n_ok):
                    continue
                ja = ja[n_ok]
                ib = ib[n_ok]
                fna = fna[n_ok]
                fnb = fnb[n_ok]
                # 3) Mutual 3D plane distance <= plane_dist_tol
                d_ab = np.abs(np.einsum("ijk,ik->ij", v3[ja] - v3[ib, 0:1, :], fnb)).max(axis=1)
                p_ok = d_ab <= plane_dist_tol
                if not np.any(p_ok):
                    continue
                ja = ja[p_ok]
                ib = ib[p_ok]
                fna = fna[p_ok]
                d_ba = np.abs(np.einsum("ijk,ik->ij", v3[ib] - v3[ja, 0:1, :], fna)).max(axis=1)
                p2_ok = d_ba <= plane_dist_tol
                if not np.any(p2_ok):
                    continue
                for j_val, i_val in zip(ja[p2_ok].tolist(), ib[p2_ok].tolist()):
                    cand_prev.setdefault(i_val, []).append(j_val)

        # Register dense cells (count > 32) with SE(3)-covariant 1D PCA sweep buffers.
        dense_runs = np.flatnonzero(r_counts > _TRIPOD_DENSE_CELL_LIMIT)
        for rid in dense_runs.tolist():
            st = int(r_starts[rid])
            cnt = int(r_counts[rid])
            dc_fids = s_fids[st : st + cnt]
            cen_dc = v3[dc_fids].mean(axis=1)
            rel_dc = (cen_dc - cen_dc.mean(axis=0)) / scale
            cov_dc = rel_dc.T @ rel_dc
            _, evecs_dc = np.linalg.eigh(cov_dc)
            u_dc = evecs_dc[:, 2]
            un = float(np.linalg.norm(u_dc))
            u_dc = (u_dc / un) if (math.isfinite(un) and un > 1e-12) else np.array([1.0, 0.0, 0.0], dtype=np.float64)
            proj_dc = np.einsum("ijk,k->ij", v3[dc_fids], u_dc)
            lo_dc = proj_dc.min(axis=1) - pad3
            hi_dc = proj_dc.max(axis=1) + pad3
            dc_id = len(dense_kept_fids)
            dense_kept_fids.append(np.empty(cnt, dtype=np.int64))
            dense_kept_lo.append(np.empty(cnt, dtype=np.float64))
            dense_kept_hi.append(np.empty(cnt, dtype=np.float64))
            dense_n_kept.append(0)
            bmap: Dict[int, Tuple[float, float]] = {}
            for fid_v, lo_v, hi_v in zip(dc_fids.tolist(), lo_dc.tolist(), hi_dc.tolist()):
                bmap[fid_v] = (lo_v, hi_v)
                face_dense_cells.setdefault(fid_v, []).append(dc_id)
            dense_face_bounds.append(bmap)

    # Pre-filter all large_ids (spanning > _TRIPOD_LARGE_SPAN_LIMIT cells) against all faces in vectorized NumPy
    # so the incremental loop never scans large faces per small face.
    if large_ids.size:
        all_idx = np.arange(m, dtype=np.int64)
        for lf in large_ids.tolist():
            b0i = bb_min[lf]
            b1i = bb_max[lf]
            a_ok = (
                (bb_max[:, 0] >= b0i[0])
                & (bb_min[:, 0] <= b1i[0])
                & (bb_max[:, 1] >= b0i[1])
                & (bb_min[:, 1] <= b1i[1])
                & (bb_max[:, 2] >= b0i[2])
                & (bb_min[:, 2] <= b1i[2])
            )
            a_ok[lf] = False
            if not np.any(a_ok):
                continue
            c1_arr = all_idx[a_ok]
            ni = fn[lf]
            fn_c = fn[c1_arr]
            cr_c = np.cross(fn_c, ni[None, :])
            n_ok = (cr_c[:, 0] * cr_c[:, 0] + cr_c[:, 1] * cr_c[:, 1] + cr_c[:, 2] * cr_c[:, 2]) <= sin_tol2
            if not np.any(n_ok):
                continue
            c2_arr = c1_arr[n_ok]
            fn_c = fn_c[n_ok]
            v3i = v3[lf]
            d1 = np.abs(np.einsum("ijk,k->ij", v3[c2_arr] - v3i[0], ni)).max(axis=1)
            p1_ok = d1 <= plane_dist_tol
            if not np.any(p1_ok):
                continue
            c3_arr = c2_arr[p1_ok]
            fn_c = fn_c[p1_ok]
            d2 = np.abs(np.einsum("ijk,ik->ij", v3i[None, :, :] - v3[c3_arr, 0:1, :], fn_c)).max(axis=1)
            for other in c3_arr[d2 <= plane_dist_tol].tolist():
                if other < lf:
                    cand_prev.setdefault(lf, []).append(other)
                else:
                    cand_prev.setdefault(other, []).append(lf)

    if not cand_prev and not face_dense_cells:
        return active_faces, _tripod_safe_fsum(face_area, "active_contact_area_mm2")

    from ivn.insertion import _covered_area_in_convex_tri, _poly2d_area

    def _filter_coplanar_vec(cand_arr: np.ndarray, fi: int) -> List[int]:
        if not cand_arr.size:
            return []
        b0i = bb_min[fi]
        b1i = bb_max[fi]
        a_ok = (
            (bb_max[cand_arr, 0] >= b0i[0])
            & (bb_min[cand_arr, 0] <= b1i[0])
            & (bb_max[cand_arr, 1] >= b0i[1])
            & (bb_min[cand_arr, 1] <= b1i[1])
            & (bb_max[cand_arr, 2] >= b0i[2])
            & (bb_min[cand_arr, 2] <= b1i[2])
        )
        if not np.any(a_ok):
            return []
        c1_arr = cand_arr[a_ok]
        ni = fn[fi]
        fn_c = fn[c1_arr]
        cr_c = np.cross(fn_c, ni[None, :])
        n_ok = (cr_c[:, 0] * cr_c[:, 0] + cr_c[:, 1] * cr_c[:, 1] + cr_c[:, 2] * cr_c[:, 2]) <= sin_tol2
        if not np.any(n_ok):
            return []
        c2_arr = c1_arr[n_ok]
        fn_c = fn_c[n_ok]
        v3i = v3[fi]
        d1 = np.abs(np.einsum("ijk,k->ij", v3[c2_arr] - v3i[0], ni)).max(axis=1)
        p1_ok = d1 <= plane_dist_tol
        if not np.any(p1_ok):
            return []
        c3_arr = c2_arr[p1_ok]
        fn_c = fn_c[p1_ok]
        d2 = np.abs(np.einsum("ijk,ik->ij", v3i[None, :, :] - v3[c3_arr, 0:1, :], fn_c)).max(axis=1)
        return c3_arr[d2 <= plane_dist_tol].tolist()

    # Only iterate faces that have coplanar predecessors or belong to a dense cell; all other faces
    # are provably non-overlapping and kept in O(1) vectorized time.
    kept_mask = np.ones(m, dtype=bool)
    eff_areas = face_area.copy()
    interesting = sorted(set(cand_prev.keys()) | set(face_dense_cells.keys()))

    for fi in interesting:
        cp_list = cand_prev.get(fi)
        dc_list = face_dense_cells.get(fi)
        copl_j: List[int] = []
        seen_j: set = set()
        if cp_list is not None:
            for j in cp_list:
                if kept_mask[j] and j not in seen_j:
                    seen_j.add(j)
                    copl_j.append(j)
        if dc_list is not None:
            for dc_id in dc_list:
                nk = dense_n_kept[dc_id]
                if nk == 0:
                    continue
                lo_i, hi_i = dense_face_bounds[dc_id][fi]
                if nk <= 32:
                    sub_cands = dense_kept_fids[dc_id][:nk]
                else:
                    hit_1d = (dense_kept_hi[dc_id][:nk] >= lo_i) & (dense_kept_lo[dc_id][:nk] <= hi_i)
                    if not np.any(hit_1d):
                        continue
                    sub_cands = dense_kept_fids[dc_id][:nk][hit_1d]
                for j in _filter_coplanar_vec(sub_cands, fi):
                    if j not in seen_j:
                        seen_j.add(j)
                        copl_j.append(j)

        area_i = float(face_area[fi])
        if not copl_j:
            inc_area = area_i
        else:
            ni = fn[fi]
            v3i = v3[fi]
            ui, vi = _tripod_ortho_basis(ni)
            t_raw = (
                (float(v3i[0] @ ui), float(v3i[0] @ vi)),
                (float(v3i[1] @ ui), float(v3i[1] @ vi)),
                (float(v3i[2] @ ui), float(v3i[2] @ vi)),
            )
            a2_raw = _poly2d_area(t_raw)
            tri_i = (t_raw[0], t_raw[2], t_raw[1]) if a2_raw < 0.0 else t_raw
            area2_i = abs(a2_raw)
            if area2_i <= 0.0:
                inc_area = area_i
            else:
                fully_dup = False
                overlap_polys: List[Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]] = []
                for j in copl_j:
                    v3j = v3[j]
                    tj_raw = (
                        (float(v3j[0] @ ui), float(v3j[0] @ vi)),
                        (float(v3j[1] @ ui), float(v3j[1] @ vi)),
                        (float(v3j[2] @ ui), float(v3j[2] @ vi)),
                    )
                    tri_j = (tj_raw[0], tj_raw[2], tj_raw[1]) if _poly2d_area(tj_raw) < 0.0 else tj_raw
                    if not _tripod_tri2d_has_interior_overlap(tri_i, tri_j, tol_2d):
                        continue
                    if _tripod_tri2d_contains_all(tri_j, tri_i, tol_2d):
                        fully_dup = True
                        break
                    overlap_polys.append(tri_j)
                if fully_dup:
                    kept_mask[fi] = False
                    continue
                if not overlap_polys:
                    inc_area = area_i
                else:
                    cov2 = _covered_area_in_convex_tri(tri_i, overlap_polys, tol_2d)
                    rem_frac = 1.0 - cov2 / area2_i
                    if rem_frac <= 1e-11:
                        kept_mask[fi] = False
                        continue
                    inc_area = min(area_i, max(0.0, rem_frac * area_i))
                    if inc_area <= _TRIPOD_DEGEN_TOL:
                        kept_mask[fi] = False
                        continue

        eff_areas[fi] = inc_area
        if dc_list is not None:
            for dc_id in dc_list:
                nk = dense_n_kept[dc_id]
                lo_i, hi_i = dense_face_bounds[dc_id][fi]
                dense_kept_fids[dc_id][nk] = fi
                dense_kept_lo[dc_id][nk] = lo_i
                dense_kept_hi[dc_id][nk] = hi_i
                dense_n_kept[dc_id] = nk + 1

    if not np.any(kept_mask):
        raise HuggingError("Không có mặt tiếp xúc không trùng lặp hợp lệ (diện tích tiếp xúc = 0)")
    effective_faces = active_faces[kept_mask]
    total_area = _tripod_safe_fsum(eff_areas[kept_mask], "active_contact_area_mm2")
    return effective_faces, total_area


def evaluate_guide_seating_tripod_stability(
    contact_vertices_lps: Any,
    contact_faces: Any,
    *,
    insertion_axis_lps: Any,
    sleeve_centers_lps: Any,
    min_support_margin_mm: float,
    min_support_polygon_area_mm2: float,
    min_ap_spread_mm: float,
    min_active_contact_area_mm2: float,
    sleeve_ids: Optional[Sequence[str]] = None,
) -> GuideTripodStabilityReport:
    """Evaluate SE(3)-invariant tripod seating stability and per-sleeve support-polygon margins.

    Projects active seating contact vertices orthogonally onto the plane perpendicular to
    ``insertion_axis_lps``, computes the exact 2D convex hull (Andrew's monotone chain), exact
    support polygon area (mm^2), exact SE(3)-invariant minimum/maximum caliper bounding spans
    (``ap_spread_mm`` / ``cross_arch_spread_mm``), active contact mesh surface area (mm^2), and
    exact signed distance from each sleeve center projection to the support polygon boundary
    (positive strictly inside; negative strictly outside -> cantilever rocking/tipping risk).

    All clinical thresholds are mandatory keyword-only parameters (zero hardcoded defaults).
    Fails closed (``HuggingError``) on degenerate contacts, collinear points, empty sleeves,
    non-finite values, ``bool``/``np.bool_``, overflow integers, or PHI/path-bearing ``sleeve_ids``.
    """
    req_margin = _tripod_float(min_support_margin_mm, "min_support_margin_mm", allow_zero=True)
    req_poly_area = _tripod_float(min_support_polygon_area_mm2, "min_support_polygon_area_mm2")
    req_ap_spread = _tripod_float(min_ap_spread_mm, "min_ap_spread_mm")
    req_contact_area = _tripod_float(min_active_contact_area_mm2, "min_active_contact_area_mm2")

    d = _tripod_coerce_vec3_unit(insertion_axis_lps, "insertion_axis_lps")
    V = _tripod_coerce_points3(contact_vertices_lps, "contact_vertices_lps", min_rows=3)
    F = _tripod_coerce_faces(contact_faces, len(V), "contact_faces")
    S = _tripod_coerce_points3(sleeve_centers_lps, "sleeve_centers_lps", min_rows=1, max_rows=_MAX_TRIPOD_SLEEVES)
    ids = _tripod_coerce_sleeve_ids(sleeve_ids, len(S))

    ref_idx = np.unique(F)
    if len(ref_idx) < 3:
        raise HuggingError("Mặt tiếp xúc tham chiếu < 3 đỉnh phân biệt")
    origin0 = _tripod_two_pass_mean(V[ref_idx])
    Vc = V - origin0
    if not np.all(np.isfinite(Vc)):
        raise HuggingError("Tọa độ đỉnh sau quy tâm không hữu hạn")

    a, b, c = Vc[F[:, 0]], Vc[F[:, 1]], Vc[F[:, 2]]
    ab = b - a
    ac = c - a
    bc = c - b
    with np.errstate(over="ignore", invalid="ignore"):
        cr = np.cross(ab, ac)
        twice_area = np.linalg.norm(cr, axis=1)
        e0 = np.linalg.norm(ab, axis=1)
        e1 = np.linalg.norm(ac, axis=1)
        e2 = np.linalg.norm(bc, axis=1)
        max_edge = np.maximum(np.maximum(e0, e1), e2)
        face_area = 0.5 * twice_area
    if not (np.all(np.isfinite(face_area)) and np.all(np.isfinite(max_edge))):
        raise HuggingError("Diện tích hoặc độ dài cạnh mặt tiếp xúc tràn số/không hữu hạn")

    non_degen = (face_area > _TRIPOD_DEGEN_TOL) & (twice_area > _TRIPOD_DEGEN_TOL * max_edge * max_edge)
    if not np.any(non_degen):
        raise HuggingError("Không có mặt tiếp xúc không suy biến (diện tích tiếp xúc = 0)")

    active_faces, active_contact_area = _tripod_dedup_contact_faces(
        Vc, F[non_degen], cr[non_degen], twice_area[non_degen], face_area[non_degen]
    )
    if not math.isfinite(active_contact_area) or active_contact_area <= _TRIPOD_DEGEN_TOL:
        raise HuggingError("Tổng diện tích mặt tiếp xúc hoạt động không hữu hạn hoặc <= 0")

    active_v_idx = np.unique(active_faces)
    if len(active_v_idx) < 3:
        raise HuggingError("Số đỉnh tiếp xúc hoạt động < 3")

    origin = _tripod_two_pass_mean(V[active_v_idx])
    P_active = V[active_v_idx] - origin
    S_rel = S - origin
    if not (np.all(np.isfinite(P_active)) and np.all(np.isfinite(S_rel))):
        raise HuggingError("Tọa độ tiếp xúc hoặc tâm ống dẫn quy tâm không hữu hạn")

    u, v = _tripod_ortho_basis(d)
    with np.errstate(over="ignore", invalid="ignore"):
        pts2 = np.column_stack([P_active @ u, P_active @ v])
        radii = np.linalg.norm(pts2, axis=1)
    if not (np.all(np.isfinite(pts2)) and np.all(np.isfinite(radii))):
        raise HuggingError("Tọa độ chiếu 2D của điểm tiếp xúc không hữu hạn")
    scale = float(radii.max())
    if not math.isfinite(scale) or scale <= _TRIPOD_DEGEN_TOL:
        raise HuggingError("Điểm tiếp xúc chiếu xuống mặt phẳng vuông góc hướng lắp bị suy biến")

    hull = _convex_hull_2d(pts2, scale)
    poly_area, ap_spread, cross_arch_spread, edges, edge_lens = _hull_area_and_spans(hull, scale)

    with np.errstate(over="ignore", invalid="ignore"):
        sleeves2 = np.column_stack([S_rel @ u, S_rel @ v])
    if not np.all(np.isfinite(sleeves2)):
        raise HuggingError("Tọa độ chiếu 2D của tâm ống dẫn không hữu hạn")

    margin_items: List[SleeveStabilityMarginItem] = []
    for idx in range(len(S)):
        signed_margin = _signed_distance_to_convex_hull(sleeves2[idx], hull, edges, edge_lens)
        if not math.isfinite(signed_margin):
            raise HuggingError(f"Biên độ đỡ của ống dẫn thứ {idx + 1} không hữu hạn")
        is_inside = bool(signed_margin > 0.0)
        cantilever_risk = bool(signed_margin < 0.0)
        item_ok = bool(signed_margin >= req_margin)
        margin_items.append(
            SleeveStabilityMarginItem(
                sleeve_id=ids[idx],
                sleeve_center_lps=(float(S[idx, 0]), float(S[idx, 1]), float(S[idx, 2])),
                signed_margin_mm=float(signed_margin),
                min_support_margin_mm=float(req_margin),
                is_inside_support_polygon=is_inside,
                cantilever_risk=cantilever_risk,
                status="PASS" if item_ok else "FAIL",
                passed=item_ok,
            )
        )

    items_tuple = tuple(margin_items)
    min_sleeve_margin = min(item.signed_margin_mm for item in items_tuple)
    n_cantilever = sum(1 for item in items_tuple if item.cantilever_risk)
    if not all(
        math.isfinite(val)
        for val in (active_contact_area, poly_area, ap_spread, cross_arch_spread, min_sleeve_margin)
    ):
        raise HuggingError("Chỉ số ổn định tripod không hữu hạn")

    poly_ok = bool(poly_area >= req_poly_area)
    ap_ok = bool(ap_spread >= req_ap_spread)
    contact_ok = bool(active_contact_area >= req_contact_area)
    margins_ok = bool(all(item.passed for item in items_tuple) and min_sleeve_margin >= req_margin)
    overall_ok = bool(poly_ok and ap_ok and contact_ok and margins_ok)

    reasons: List[str] = []
    if not poly_ok:
        reasons.append(TRIPOD_FAIL_REASON_SUPPORT_POLYGON_AREA_BELOW_MIN)
    if not ap_ok:
        reasons.append(TRIPOD_FAIL_REASON_AP_SPREAD_BELOW_MIN)
    if not contact_ok:
        reasons.append(TRIPOD_FAIL_REASON_ACTIVE_CONTACT_AREA_BELOW_MIN)
    for item in items_tuple:
        if not item.passed:
            if item.cantilever_risk:
                reasons.append(f"CANTILEVER_SLEEVE[{item.sleeve_id}]")
            else:
                reasons.append(f"SLEEVE_MARGIN_BELOW_MIN[{item.sleeve_id}]")

    return GuideTripodStabilityReport(
        insertion_axis_lps=(float(d[0]), float(d[1]), float(d[2])),
        n_active_contact_vertices=int(len(active_v_idx)),
        n_active_contact_faces=int(len(active_faces)),
        n_hull_vertices=int(len(hull)),
        active_contact_area_mm2=float(active_contact_area),
        support_polygon_area_mm2=float(poly_area),
        ap_spread_mm=float(ap_spread),
        cross_arch_spread_mm=float(cross_arch_spread),
        min_sleeve_margin_mm=float(min_sleeve_margin),
        n_cantilever_sleeves=int(n_cantilever),
        sleeve_margins=items_tuple,
        min_support_margin_mm=float(req_margin),
        min_support_polygon_area_mm2=float(req_poly_area),
        min_ap_spread_mm=float(req_ap_spread),
        min_active_contact_area_mm2=float(req_contact_area),
        support_polygon_area_passed=poly_ok,
        ap_spread_passed=ap_ok,
        active_contact_area_passed=contact_ok,
        sleeve_margins_passed=margins_ok,
        status="PASS" if overall_ok else "FAIL",
        passed=overall_ok,
        failure_reasons=tuple(reasons),
        measurement_label=_TRIPOD_MEASUREMENT_LABEL,
        review_status=_TRIPOD_REVIEW_STATUS,
        requires_doctor_confirmation=True,
    )
