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

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from ivn.guide import GuideError
from ivn.mesh_offset import closest_point_on_triangles, unsigned_distance_to_mesh

__all__ = ["TriIndex", "HuggingError", "HugParams", "HugResult", "Hugger", "bsr_observed_hug_params", "hug_mesh",
           "preview_guide_brush", "surface_feature_locks"]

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
