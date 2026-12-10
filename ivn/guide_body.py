"""K18 - thân (vỏ) máng hướng dẫn phẫu thuật từ mesh răng/niêm mạc: SDF lưới + iso-surface (opt-in).

NGHIÊN CỨU, KHÔNG DÙNG LÀM MÁNG PHẪU THUẬT. Đầu ra STL luôn gắn nhãn RESEARCH ONLY (``write_guide_body_stl``).
Mức kiểm chứng: SYNTHETIC. Không tuyên bố an toàn/dùng được lâm sàng.

Pipeline (độc lập; đối chiếu BSR/DenCT/Slicer-FSP ở docs/knowledge/K18.md):
1. Khung (u, v, w): w = hướng chèn của máng (từ phía miệng về phía mô), footprint = đa giác trong mặt phẳng (u, v)
   chiếu dọc w, cắt theo [w_min, w_max]. Lưới đều bước ``spacing_mm`` bao footprint + các ống + lề.
2. D = SDF có dấu chính xác tới mesh giải phẫu (``mesh_offset.signed_distance_grid``; âm = trong).
3. Vỏ: {offset <= D <= offset + thickness} giao footprint. Trường F = max(offset - D, D - offset - thickness, F_footprint)
   (âm = trong vật liệu; mọi toán tử là min/max của hàm 1-Lipschitz nên iso F = 0 giữ cận sai số lưới).
4. Loại undercut (``undercut="block"``): thay D bằng D_sw(x) = min_{t>=0} D(x - t w) = khoảng cách chính xác tới vật S_sw =
   giải phẫu quét theo hướng chèn (khoảng cách tới hợp = min khoảng cách; = min chạy theo cột lưới). Vỏ ôm S_sw (như
   đắp sáp chặn undercut) nên độ dày vỏ không bị cắt mỏng.
5. Hợp ống: F = min(F, F_ống) với F_ống là SDF chính xác của vật tròn xoay đặc (``guide._signed_distance``: thân sleeve +
   lip); trừ lỗ khoan: F = max(F, r_bore - rho), rho = khoảng cách tới trục sleeve (trụ vô hạn, đồng trục implant),
   r_bore = (inner_diameter + bore_gap) / 2.
6. Iso-surface (marching tetrahedra, ``mesh_offset.iso_surface_closed``), Taubin tùy chọn (``mesh_ops``), decimation
   quadric tùy chọn (``mesh_decimate``), chỗ gắn hugging (chưa triển khai: chờ kiểm chứng R-F).
7. Kiểm in trên mesh CUỐI: kín/đa tạp/một thành phần/thể tích dương, khe hở thực đo >= offset - cận, lỗ khoan sạch,
   độ dày tối thiểu đo bằng tia pháp tuyến vào trong >= thickness - cận. Sai -> ``GuideBodyError`` (fail closed).

Mọi tham số hình học là BẮT BUỘC (không mặc định lâm sàng): thickness, offset (khe hở), spacing, footprint, sleeve,
bore_gap, undercut. Cận số: dung sai lưới sqrt(3)/2 * spacing + độ lệch hậu xử lý ĐO THẬT (Taubin/decimation/hugging).
Giá trị BSR (Taubin 15 vòng, lambda = 0.35 + 0.0333 res, mu = -lambda - 0.01; decimation 75%) chỉ là "giá trị quan sát":
``bsr_observed_taubin`` trả chúng để so sánh, KHÔNG phải mặc định.

Python 3.9, numpy, scipy; không GPU.
"""
from __future__ import annotations

import dataclasses
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ivn.guide import GuideError, SleevePlacement, _signed_distance
from ivn.guide_hug import TriIndex
from ivn.mesh_decimate import decimate_quadric
from ivn.mesh_io import write_stl_binary
from ivn.mesh_offset import (MAX_PAIR_EVALS_DEFAULT, MAX_VOXELS_DEFAULT, iso_surface_closed,
                             signed_distance_grid, unsigned_distance_to_mesh, validate_closed_mesh)
from ivn.mesh_ops import mesh_topology_report, taubin_smooth
from ivn.mesh_qc import MeshError

__all__ = [
    "GuideBodyError", "FootprintSpec", "SmoothSpec", "DecimateSpec", "HuggingContext", "GuideBodyResult",
    "build_guide_body", "write_guide_body_stl", "bsr_observed_taubin", "min_wall_thickness",
]

_BOUND = math.sqrt(3.0) / 2.0     # cận sai số phi tại đỉnh theo spacing (K17)
_MIN_RES_SHELL = 2.0              # độ phân giải số: thickness >= 2*spacing, r_bore >= 2*spacing
_PROTECT_BAND = math.sqrt(3.0)    # (theo spacing) đỉnh gần thành lỗ khoan hơn mức này được bảo vệ khỏi Taubin/decimation
_ISO_SHIFT = 1e-3                 # (theo spacing) dời iso vào trong để tách đỉnh khỏi nút lưới khi hình học thẳng hàng lưới
_RAY_EPS = 0.05
_CONE_DEG = 20.0                   # (theo spacing) bỏ giao điểm tia quá gần điểm xuất phát (tự chạm mặt kề)


class GuideBodyError(GuideError):
    """Đầu vào không hợp lệ hoặc thân không đạt kiểm tra (fail closed)."""


# ---------------------------------------------------------------------------- thông số


def _num(x: Any, name: str, *, positive: bool = True) -> float:
    if isinstance(x, (bool, np.bool_, str, bytes)) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise GuideBodyError(f"{name}: {x!r} phải là số hữu hạn")
    v = float(x)
    if not math.isfinite(v):
        raise GuideBodyError(f"{name}: {x!r} không hữu hạn")
    if positive and v <= 0.0:
        raise GuideBodyError(f"{name}: {v} phải > 0")
    if not positive and v < 0.0:
        raise GuideBodyError(f"{name}: {v} phải >= 0")
    return v


def _vec3(x: Any, name: str) -> np.ndarray:
    try:
        a = np.asarray(x, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise GuideBodyError(f"{name}: cần 3 số") from exc
    if a.shape != (3,) or not np.all(np.isfinite(a)):
        raise GuideBodyError(f"{name}: cần 3 số hữu hạn")
    return a


@dataclass(frozen=True)
class FootprintSpec:
    """Vùng phủ của máng. Mọi trường bắt buộc.

    ``polygon_uv_mm`` (N>=3, 2): đa giác đơn (không tự cắt) trong mặt phẳng (u, v) của khung gốc ``origin_lps``.
    ``insertion_axis_lps``: hướng w (vector khác 0, được chuẩn hóa) = hướng máng chuyển động khi đặt xuống (phía miệng
    -> phía mô); ``u_axis_lps`` (tùy chọn): hướng u (được chiếu vuông góc w); v = w x u (khung thuận).
    ``w_min_mm``/``w_max_mm``: giới hạn vỏ theo w (w tăng = về phía mô); giải phẫu phía miệng w_min vẫn được tính
    cho bóng undercut (lưới mở rộng tới đó).
    """

    polygon_uv_mm: Any
    origin_lps: Any
    insertion_axis_lps: Any
    w_min_mm: float
    w_max_mm: float
    u_axis_lps: Any = None

    def __post_init__(self) -> None:
        try:
            poly = np.asarray(self.polygon_uv_mm, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise GuideBodyError("polygon_uv_mm: cần mảng (N,2) số") from exc
        if poly.ndim != 2 or poly.shape[1] != 2 or poly.shape[0] < 3 or not np.all(np.isfinite(poly)):
            raise GuideBodyError("polygon_uv_mm: cần (N>=3, 2) số hữu hạn")
        a2 = 0.5 * float(np.sum(poly[:, 0] * np.roll(poly[:, 1], -1) - np.roll(poly[:, 0], -1) * poly[:, 1]))
        if abs(a2) <= 1e-12:
            raise GuideBodyError("polygon_uv_mm: diện tích 0")
        if not _simple_polygon(poly):
            raise GuideBodyError("polygon_uv_mm: đa giác tự cắt")
        o = _vec3(self.origin_lps, "origin_lps")
        w = _vec3(self.insertion_axis_lps, "insertion_axis_lps")
        nw = float(np.linalg.norm(w))
        if nw <= 1e-12:
            raise GuideBodyError("insertion_axis_lps: vector 0")
        w = w / nw
        if self.u_axis_lps is None:
            ref = np.array([1.0, 0.0, 0.0]) if abs(w[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        else:
            ref = _vec3(self.u_axis_lps, "u_axis_lps")
        u = ref - (ref @ w) * w
        nu = float(np.linalg.norm(u))
        if nu <= 1e-9:
            raise GuideBodyError("u_axis_lps song song insertion_axis_lps")
        u = u / nu
        wmin = _num(self.w_min_mm, "w_min_mm", positive=False) if self.w_min_mm >= 0 else _num_any(self.w_min_mm, "w_min_mm")
        wmax = _num_any(self.w_max_mm, "w_max_mm")
        wmin = _num_any(self.w_min_mm, "w_min_mm")
        if wmax <= wmin:
            raise GuideBodyError("w_max_mm phải > w_min_mm")
        object.__setattr__(self, "polygon_uv_mm", poly)
        object.__setattr__(self, "origin_lps", o)
        object.__setattr__(self, "insertion_axis_lps", w)
        object.__setattr__(self, "u_axis_lps", u)
        object.__setattr__(self, "w_min_mm", wmin)
        object.__setattr__(self, "w_max_mm", wmax)

    def rotation(self) -> np.ndarray:
        """Ma trận 3x3, hàng = (u, v, w): x_khung = R (x_lps - origin)."""
        w, u = self.insertion_axis_lps, self.u_axis_lps
        v = np.cross(w, u)
        return np.stack([u, v / np.linalg.norm(v), w])


def _num_any(x: Any, name: str) -> float:
    if isinstance(x, (bool, np.bool_, str, bytes)) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise GuideBodyError(f"{name}: {x!r} phải là số hữu hạn")
    v = float(x)
    if not math.isfinite(v):
        raise GuideBodyError(f"{name}: {x!r} không hữu hạn")
    return v


def _simple_polygon(p: np.ndarray) -> bool:
    n = p.shape[0]
    a, b = p, np.roll(p, -1, axis=0)

    def orient(p1, p2, p3):
        return (p2[0] - p1[0]) * (p3[1] - p1[1]) - (p2[1] - p1[1]) * (p3[0] - p1[0])

    for i in range(n):
        for j in range(i + 1, n):
            if j == i + 1 or (i == 0 and j == n - 1):
                continue
            d1, d2 = orient(a[i], b[i], a[j]), orient(a[i], b[i], b[j])
            d3, d4 = orient(a[j], b[j], a[i]), orient(a[j], b[j], b[i])
            if d1 * d2 <= 0.0 and d3 * d4 <= 0.0:
                return False
    return True


@dataclass(frozen=True)
class SmoothSpec:
    """Taubin: cả ba trường bắt buộc (0 < lam < -mu)."""

    iterations: int
    lam: float
    mu: float


@dataclass(frozen=True)
class DecimateSpec:
    """Decimation quadric: giữ ``keep_fraction`` số mặt, không vượt ``max_error_mm`` (cận theo mặt phẳng)."""

    keep_fraction: float
    max_error_mm: float


def bsr_observed_taubin(res_vox_per_mm: float) -> SmoothSpec:
    """Lịch Taubin QUAN SÁT ở BSR (R-E #10-12): lam = 0.35 + 0.0333 res, mu = -lam - 0.01, 15 vòng.

    Chỉ để đối chiếu/benchmark. ``res`` = voxel/mm theo giả thuyết [S] (9/12/15 ở BSR); KHÔNG phải mặc định.
    """
    r = _num(res_vox_per_mm, "res_vox_per_mm")
    lam = 0.35 + 0.0333 * r
    return SmoothSpec(15, lam, -lam - 0.01)


@dataclass(frozen=True)
class HuggingContext:
    """Dữ liệu cho bước hugging cắm thêm (chưa có thuật toán mặc định; chờ kiểm chứng R-F)."""

    target_vertices: np.ndarray     # mesh giải phẫu (LPS)
    target_faces: np.ndarray
    offset_mm: float
    thickness_mm: float
    spacing_mm: float
    protected: np.ndarray           # bool (V,): đỉnh trong vùng ống/lỗ khoan, không được dịch


@dataclass(frozen=True)
class GuideBodyResult:
    vertices: np.ndarray            # (V,3) LPS mm, pháp tuyến hướng ra ngoài
    faces: np.ndarray               # (F,3) int64
    label: str
    params: Dict[str, Any]
    grid_shape: Tuple[int, int, int]
    n_vertices_iso: int
    n_faces_iso: int
    checks: Dict[str, Any]
    timings_s: Dict[str, float] = field(default_factory=dict)


LABEL = "RESEARCH ONLY - NOT FOR CLINICAL USE"


# ---------------------------------------------------------------------------- hình học phụ


def _polygon_sd(px: np.ndarray, py: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """SDF 2D chính xác tới đa giác (âm = trong) tại lưới (px[:,None], py[None,:]) -> (nx, ny) float32."""
    X, Y = np.meshgrid(px, py, indexing="ij")
    best = np.full(X.shape, np.inf)
    inside = np.zeros(X.shape, dtype=bool)
    n = poly.shape[0]
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        dx, dy = x1 - x0, y1 - y0
        L2 = dx * dx + dy * dy
        t = np.clip(((X - x0) * dx + (Y - y0) * dy) / L2, 0.0, 1.0) if L2 > 0 else np.zeros_like(X)
        np.minimum(best, np.hypot(X - (x0 + t * dx), Y - (y0 + t * dy)), out=best)
        cond = ((y0 > Y) != (y1 > Y)) & (X < (x1 - x0) * (Y - y0) / ((y1 - y0) if y1 != y0 else 1.0) + x0)
        inside ^= cond
    return np.where(inside, -best, best).astype(np.float32)


def _rho(pts: np.ndarray, p: np.ndarray, a: np.ndarray) -> np.ndarray:
    d = pts - p
    t = d @ a
    return np.sqrt(np.maximum(np.einsum("ij,ij->i", d, d) - t * t, 0.0))


def _vertex_normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    fn = np.cross(b - a, c - a)           # diện tích x 2, hướng ra
    vn = np.zeros_like(v)
    for k in range(3):
        np.add.at(vn, f[:, k], fn)
    ln = np.linalg.norm(vn, axis=1)
    ln[ln == 0.0] = 1.0
    return vn / ln[:, None]


def _surface_samples(v: np.ndarray, f: np.ndarray, h_mm: float, max_order: int = 4) -> Tuple[np.ndarray, np.ndarray]:
    """Mẫu dày đặc TRONG mặt tam giác (không tính đỉnh): lưới trọng tâm bậc n = ceil(cạnh dài nhất / h) (1..max_order);
    n=1 -> trọng tâm. Trả (điểm, chỉ số mặt). Tất định, không ngẫu nhiên."""
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    lmax = np.max(np.stack([np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1),
                            np.linalg.norm(a - c, axis=1)]), axis=0)
    order = np.clip(np.ceil(lmax / h_mm - 1e-9).astype(np.int64), 1, int(max_order))
    pts, idx = [], []
    for n in np.unique(order):
        fi = np.flatnonzero(order == n)
        if n == 1:
            bary = [(1.0 / 3, 1.0 / 3, 1.0 / 3)]
        else:
            bary = [(i / n, j / n, (n - i - j) / n) for i in range(n + 1) for j in range(n + 1 - i) if i + j <= n]
            bary = [w for w in bary if max(w) < 1.0 - 1e-12]   # bỏ đỉnh; giữ điểm cạnh + trong
        for (wa, wb, wc) in bary:
            pts.append(wa * a[fi] + wb * b[fi] + wc * c[fi])
            idx.append(fi)
    if not pts:
        return np.empty((0, 3)), np.empty(0, dtype=np.int64)
    return np.concatenate(pts), np.concatenate(idx)


def _winding_numbers(points: np.ndarray, v: np.ndarray, f: np.ndarray, budget: int = 3_000_000) -> np.ndarray:
    """Số quấn tổng quát (Van Oosterom-Strackee) của mesh quanh từng điểm: ~1 trong vật rắn, ~0 ngoài.
    Độc lập hoàn toàn với ``_rho``/SDF lưới (dùng làm phép đo lỗ khoan độc lập)."""
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    out = np.empty(points.shape[0])
    step = max(1, budget // max(1, f.shape[0]))
    for s0 in range(0, points.shape[0], step):
        p = points[s0:s0 + step]
        A, B, C = a[None] - p[:, None], b[None] - p[:, None], c[None] - p[:, None]
        la, lb, lc = (np.linalg.norm(x, axis=2) for x in (A, B, C))
        num = np.einsum("pfi,pfi->pf", A, np.cross(B, C))
        den = la * lb * lc + np.einsum("pfi,pfi->pf", A, B) * lc + np.einsum("pfi,pfi->pf", B, C) * la \
            + np.einsum("pfi,pfi->pf", C, A) * lb
        out[s0:s0 + step] = np.arctan2(num, den).sum(axis=1) / (2.0 * math.pi)
    return out


def _seg_min_dist0_2d(a: np.ndarray, b: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Khoảng cách nhỏ nhất từ gốc 2D tới đoạn a + lam*(b-a), lam trong [lo, hi] (vector hóa; lo>hi -> +inf)."""
    valid = lo <= hi
    lo = np.where(valid, lo, 0.0)
    hi = np.where(valid, hi, 0.0)
    d = b - a
    dd = np.einsum("ij,ij->i", d, d)
    lam = np.where(dd > 0, -np.einsum("ij,ij->i", a, d) / np.where(dd > 0, dd, 1.0), 0.0)
    lam = np.clip(lam, lo, hi)
    pt = a + lam[:, None] * d
    out = np.linalg.norm(pt, axis=1)
    return np.where(valid, out, np.inf)


def min_rho_clipped(vertices: np.ndarray, faces: np.ndarray, p0: np.ndarray, u: np.ndarray, t0: float, t1: float) -> float:
    """Khoảng cách NHỎ NHẤT CHÍNH XÁC (liên tục, không lấy mẫu) từ trục (p0, u) tới phần bề mặt mesh nằm trong lát t0 <= t <= t1.

    rho (khoảng cách tới đường thẳng) là hàm lồi nên cực tiểu trên đa giác (tam giác ∩ lát) nằm trên biên hoặc bằng 0 nếu trục
    xuyên qua nó: xét (i) 3 cạnh tam giác cắt lát (khoảng đóng, kể cả cạnh song song mặt lát/nằm trong mặt lát), (ii) các điểm
    cạnh cắt mặt t=t0, t=t1 (đỉnh nằm đúng trên mặt lát coi là điểm cắt; tam giác đồng phẳng với mặt lát được phủ bởi (i) và
    (iii)), (iii) đường thẳng trục đâm tam giác tại t trong [t0, t1] (kiểm tra bao hàm đóng, dung sai tương đối 1e-12).
    Mọi so sánh dùng bất đẳng thức ĐÓNG với dung sai ε (thiên về báo gần hơn: lệch an toàn, không bỏ sót). Trả +inf nếu không có gì
    trong lát.
    """
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    u = np.asarray(u, dtype=np.float64) / np.linalg.norm(u)
    e1 = np.cross(u, [1.0, 0.0, 0.0] if abs(u[0]) < 0.9 else [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    d = v - np.asarray(p0, dtype=np.float64)
    t = d @ u
    x2 = np.stack([d @ e1, d @ e2], axis=1)
    ext = max(1.0, abs(float(t0)), abs(float(t1)), float(np.abs(t).max()) if t.size else 1.0)
    eps = 1e-12 * ext
    tt = t[f]
    keep = (tt.max(axis=1) >= t0 - eps) & (tt.min(axis=1) <= t1 + eps)
    if not np.any(keep):
        return float("inf")
    fk = f[keep]
    tk = t[fk]                                  # (m,3)
    pk = x2[fk]                                 # (m,3,2)
    best = np.inf
    # (i) cạnh tam giác ∩ lát (khoảng đóng)
    for i in range(3):
        j = (i + 1) % 3
        ta, tb = tk[:, i], tk[:, j]
        a, b = pk[:, i], pk[:, j]
        dt = tb - ta
        par = np.abs(dt) <= eps
        with np.errstate(divide="ignore", invalid="ignore"):
            l0 = np.where(par, 0.0, (t0 - ta) / np.where(par, 1.0, dt))
            l1 = np.where(par, 0.0, (t1 - ta) / np.where(par, 1.0, dt))
        in_par = (ta >= t0 - eps) & (ta <= t1 + eps)
        lo = np.where(par, np.where(in_par, 0.0, np.inf), np.maximum(np.minimum(l0, l1), 0.0))
        hi = np.where(par, np.where(in_par, 1.0, -np.inf), np.minimum(np.maximum(l0, l1), 1.0))
        touch = np.isfinite(lo) & np.isfinite(hi) & (lo > hi) & (lo - hi <= 1e-12)
        hi = np.where(touch, lo, hi)
        best = min(best, float(_seg_min_dist0_2d(a, b, lo, hi).min()))
    # (ii) điểm cạnh cắt mặt t=c (đóng): đỉnh trên mặt cũng là điểm cắt; nối mọi cặp điểm + từng điểm riêng
    for c in (t0, t1):
        pts = []
        for i in range(3):
            j = (i + 1) % 3
            ra, rb = tk[:, i] - c, tk[:, j] - c
            flag = ((ra <= eps) & (rb >= -eps)) | ((ra >= -eps) & (rb <= eps))
            den = ra - rb
            with np.errstate(divide="ignore", invalid="ignore"):
                lam = np.where(np.abs(den) > 0, ra / np.where(np.abs(den) > 0, den, 1.0), 0.0)
            lam = np.clip(lam, 0.0, 1.0)
            pt = pk[:, i] + lam[:, None] * (pk[:, j] - pk[:, i])
            pts.append((flag, pt))
            if np.any(flag):
                best = min(best, float(np.linalg.norm(pt[flag], axis=1).min()))
        for (ia, ib) in ((0, 1), (1, 2), (0, 2)):
            both = pts[ia][0] & pts[ib][0]
            if np.any(both):
                n_b = int(both.sum())
                best = min(best, float(_seg_min_dist0_2d(pts[ia][1][both], pts[ib][1][both],
                                                         np.zeros(n_b), np.ones(n_b)).min()))
    # (iii) trục (gốc 2D) nằm trong hình chiếu tam giác, giao điểm có t trong lát (bao hàm đóng)
    a, b, c = pk[:, 0], pk[:, 1], pk[:, 2]

    def cr(p, q):
        return p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]
    o = np.zeros_like(a)
    area = cr(b - a, c - a)
    scale2 = max(1.0, float(np.abs(pk).max())) ** 2
    ok = np.abs(area) > 1e-18 * scale2
    if np.any(ok):
        idx = np.flatnonzero(ok)
        ar = area[idx]
        w0 = cr(b[idx] - o[idx], c[idx] - o[idx]) / ar          # tọa độ trọng tâm của gốc
        w1 = cr(c[idx] - o[idx], a[idx] - o[idx]) / ar
        w2 = 1.0 - w0 - w1
        ins = (w0 >= -1e-12) & (w1 >= -1e-12) & (w2 >= -1e-12)
        if np.any(ins):
            ii = idx[ins]
            tc = w0[ins] * tk[ii, 0] + w1[ins] * tk[ii, 1] + w2[ins] * tk[ii, 2]
            if np.any((tc >= t0 - eps) & (tc <= t1 + eps)):
                return 0.0
    return best


def _axis_probe_points(sp: SleevePlacement, vw: np.ndarray, r_ring: float, spacing_mm: float,
                       max_axis_samples: int = 120) -> np.ndarray:
    """Điểm kiểm lỗ khoan độc lập: dọc TRỤC (và vòng bán kính ``r_ring``, 4 hướng) trên đoạn trục phủ bbox mesh."""
    a = np.asarray(sp.axis_lps, dtype=np.float64)
    p0 = np.asarray(sp.bottom_center_lps, dtype=np.float64)
    t = (vw - p0) @ a
    t0, t1 = float(t.min()), float(t.max())
    n = int(min(max_axis_samples, max(2, math.ceil((t1 - t0) / spacing_mm))))
    ts = np.linspace(t0, t1, n)
    e1 = np.cross(a, [1.0, 0.0, 0.0] if abs(a[0]) < 0.9 else [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(a, e1)
    base = p0[None, :] + ts[:, None] * a[None, :]
    pts = [base]
    for ang in (0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi):
        pts.append(base + r_ring * (math.cos(ang) * e1 + math.sin(ang) * e2)[None, :])
    return np.concatenate(pts)


def min_wall_thickness(
    vertices: np.ndarray, faces: np.ndarray, *, cap_mm: float, spacing_mm: float,
    fail_below_mm: Optional[float] = None, chunk: int = 4000, sample_spacing_mm: Optional[float] = None,
) -> Tuple[float, np.ndarray]:
    """Độ dày cục bộ tại MỌI đỉnh: khoảng cách tia từ đỉnh theo -pháp tuyến tới mặt thoát đầu tiên (tối đa ``cap_mm``).

    Trả ``(min, per_vertex)``; đỉnh không gặp mặt thoát trong ``cap_mm`` nhận ``cap_mm`` (đủ dày so với cap).
    Giao điểm: Moller-Trumbore, chỉ tính mặt hướng cùng chiều tia (thoát khỏi vật rắn), bỏ t < 0.05*spacing.
    Cạnh lồi/đỉnh góc: pháp tuyến đỉnh là trung bình nên có thể trùng hướng một mặt kề và cho tia ngắn giả (nêm thực sự
    nhọn ở mép). Nếu ``fail_below_mm`` được cho, đỉnh có kết quả < ngưỡng được đo lại theo pháp tuyến TỪNG mặt kề và lấy
    GIÁ TRỊ LỚN NHẤT: đỉnh trên tấm mỏng thật (mọi hướng đều ngắn) vẫn bị báo, đỉnh ở mép nêm không bị báo giả.
    """
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    n_v = _vertex_normals(v, f)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    fn = np.cross(b - a, c - a)
    area2 = np.linalg.norm(fn, axis=1)
    fn_u = fn / np.where(area2 > 0, area2, 1.0)[:, None]
    index = TriIndex(a, b, c)
    e1, e2 = b - a, c - a
    t_eps = _RAY_EPS * spacing_mm

    def rays(p_all: np.ndarray, d_all: np.ndarray) -> np.ndarray:
        out = np.full(p_all.shape[0], float(cap_mm))
        for s0 in range(0, p_all.shape[0], chunk):
            p, d = p_all[s0:s0 + chunk], d_all[s0:s0 + chunk]
            mid = p + d * (cap_mm / 2.0)
            qi, ti = index.pairs(mid, cap_mm / 2.0)
            if qi.size == 0:
                continue
            dd = d[qi]
            pvec = np.cross(dd, e2[ti])
            det = np.einsum("ij,ij->i", e1[ti], pvec)
            ok = (np.einsum("ij,ij->i", dd, fn_u[ti]) > 0.0) & (np.abs(det) > 1e-14)
            qi, ti, dd, pvec, det = qi[ok], ti[ok], dd[ok], pvec[ok], det[ok]
            inv = 1.0 / det
            tvec = p[qi] - a[ti]
            u = np.einsum("ij,ij->i", tvec, pvec) * inv
            qv = np.cross(tvec, e1[ti])
            w = np.einsum("ij,ij->i", dd, qv) * inv
            tt = np.einsum("ij,ij->i", e2[ti], qv) * inv
            hit = (u >= -1e-9) & (w >= -1e-9) & (u + w <= 1.0 + 1e-9) & (tt > t_eps) & (tt <= cap_mm)
            if np.any(hit):
                res = np.full(p.shape[0], float(cap_mm))
                np.minimum.at(res, qi[hit], tt[hit])
                out[s0:s0 + chunk] = res
        return out

    per = rays(v, -n_v)
    if fail_below_mm is not None:
        sus = np.flatnonzero(per < fail_below_mm)
        if sus.size:
            best = per.copy()
            is_sus = np.zeros(v.shape[0], dtype=bool)
            is_sus[sus] = True
            fm = is_sus[f[:, 0]] | is_sus[f[:, 1]] | is_sus[f[:, 2]]
            fi = np.flatnonzero(fm)
            for k in range(3):
                vi = f[fi, k]
                sel = is_sus[vi]
                if not np.any(sel):
                    continue
                r = rays(v[vi[sel]], -fn_u[fi[sel]])
                np.maximum.at(best, vi[sel], r)
            per = best
    if sample_spacing_mm is not None:
        # mẫu dày đặc trong mặt/cạnh: tia theo -pháp tuyến MẶT (không có mép nêm giả vì dùng pháp tuyến mặt)
        sp_, sf_ = _surface_samples(v, f, float(sample_spacing_mm))
        if sp_.shape[0]:
            per_s = rays(sp_, -fn_u[sf_])
            if fail_below_mm is not None:
                # mẫu nghi mỏng (thường ở nếp gấp: mặt nhỏ nghiêng làm tia theo pháp tuyến MẶT sượt qua mặt kề): đo lại theo
                # pháp tuyến 3 đỉnh của mặt và lấy GIÁ TRỊ LỚN NHẤT; tấm mỏng thật thì mọi hướng đều ngắn
                sus_s = np.flatnonzero(per_s < fail_below_mm)
                if sus_s.size:
                    for k in range(3):
                        r = rays(sp_[sus_s], -n_v[f[sf_[sus_s], k]])
                        per_s[sus_s] = np.maximum(per_s[sus_s], r)
                    # nón _CONE_DEG quanh -pháp tuyến mặt: ở mép cắt phẳng, tia thẳng đứng sượt qua mặt cong kề (kết quả ngắn
                    # giả); tấm mỏng thật có độ dày t cho tia nghiêng góc a dài t/cos(a) nên nhân cos(a) để KHÔNG đánh giá cao
                    nf = -fn_u[sf_[sus_s]]
                    e1_ = np.cross(nf, np.where(np.abs(nf[:, :1]) < 0.9, np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]])))
                    e1_ /= np.linalg.norm(e1_, axis=1)[:, None]
                    e2_ = np.cross(nf, e1_)
                    ca, sa = math.cos(math.radians(_CONE_DEG)), math.sin(math.radians(_CONE_DEG))
                    cone = np.zeros(sus_s.size)
                    for ph in (0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi):
                        d = ca * nf + sa * (math.cos(ph) * e1_ + math.sin(ph) * e2_)
                        cone = np.maximum(cone, rays(sp_[sus_s], d))
                    per_s[sus_s] = np.maximum(per_s[sus_s], ca * cone)
            per = np.concatenate([per, per_s])
    return float(per.min()), per


# ---------------------------------------------------------------------------- pipeline


def build_guide_body(
    vertices: Any,
    faces: Any,
    *,
    footprint: FootprintSpec,
    sleeves: Sequence[SleevePlacement],
    thickness_mm: float,
    offset_mm: float,
    spacing_mm: float,
    bore_gap_mm: float,
    undercut: str,
    axis_unit_tol: float,
    max_grid_bound_fraction: float,
    smooth: Optional[SmoothSpec] = None,
    decimate: Optional[DecimateSpec] = None,
    hugging: Optional[Callable[[np.ndarray, np.ndarray, HuggingContext], np.ndarray]] = None,
    max_voxels: int = MAX_VOXELS_DEFAULT,
    max_pair_evals: int = MAX_PAIR_EVALS_DEFAULT,
) -> GuideBodyResult:
    """Dựng thân máng (xem docstring module). Mọi tham số hình học bắt buộc; fail closed bằng ``GuideBodyError``.

    ``axis_unit_tol`` (BẮT BUỘC): sai lệch tối đa của |axis_lps| so với 1 (axis ngoài dung sai -> lỗi; trong dung sai -> chuẩn hóa).
    ``max_grid_bound_fraction`` (BẮT BUỘC, 0 < f <= 1): lỗi nếu cận đo (lưới + lệch hậu xử lý) > f*offset hoặc > f*thickness;
    giá trị là lựa chọn của người gọi, KHÔNG phải mặc định hay ngưỡng lâm sàng.
    ``undercut``: ``"block"`` (loại vật liệu trong bóng giải phẫu theo hướng chèn; ống trong bóng -> lỗi) hoặc ``"none"``
    (không xử lý; máng có thể không đặt được nếu giải phẫu có undercut theo hướng chèn). ``hugging``: callable
    ``(V, F, HuggingContext) -> V'`` gắn sau decimation (mặc định không có); kết quả vẫn qua mọi kiểm tra cuối.
    """
    t_all = time.perf_counter()
    tm: Dict[str, float] = {}
    try:
        return _build(vertices, faces, footprint, sleeves, thickness_mm, offset_mm, spacing_mm, bore_gap_mm,
                      undercut, axis_unit_tol, max_grid_bound_fraction, smooth, decimate, hugging, max_voxels,
                      max_pair_evals, tm, t_all)
    except GuideBodyError:
        raise
    except MeshError as exc:
        raise GuideBodyError(f"{type(exc).__name__}: {exc}") from exc


def _build(vertices, faces, footprint, sleeves, thickness_mm, offset_mm, spacing_mm, bore_gap_mm, undercut,
           axis_unit_tol, max_grid_bound_fraction, smooth, decimate, hugging, max_voxels, max_pair_evals, tm, t_all):
    if not isinstance(footprint, FootprintSpec):
        raise GuideBodyError("footprint phải là FootprintSpec")
    if isinstance(sleeves, (str, bytes)) or not hasattr(sleeves, "__len__") or len(sleeves) == 0:
        raise GuideBodyError("sleeves: cần dãy SleevePlacement không rỗng")
    for sp in sleeves:
        if not isinstance(sp, SleevePlacement):
            raise GuideBodyError("sleeves: phần tử phải là SleevePlacement")
    aut = _num(axis_unit_tol, "axis_unit_tol")
    if aut >= 1.0:
        raise GuideBodyError("axis_unit_tol phải < 1")
    frac = _num(max_grid_bound_fraction, "max_grid_bound_fraction")
    if frac > 1.0:
        raise GuideBodyError("max_grid_bound_fraction phải trong (0, 1]")
    fixed = []
    for i, sp in enumerate(sleeves):
        ax = np.asarray(sp.axis_lps, dtype=np.float64)
        if ax.shape != (3,) or not np.all(np.isfinite(ax)):
            raise GuideBodyError(f"ống {i}: axis_lps phải là vector 3 hữu hạn")
        for nm in ("bottom_center_lps", "reference_point_lps"):
            q = np.asarray(getattr(sp, nm), dtype=np.float64)
            if q.shape != (3,) or not np.all(np.isfinite(q)):
                raise GuideBodyError(f"ống {i}: {nm} phải là vector 3 hữu hạn")
        nrm = float(np.linalg.norm(ax))
        if abs(nrm - 1.0) > aut:
            raise GuideBodyError(f"ống {i}: |axis_lps| = {nrm:.6g} lệch 1 quá axis_unit_tol {aut} (không tự sửa vector không đơn vị)")
        fixed.append(dataclasses.replace(sp, axis_lps=tuple(float(x) for x in ax / nrm)))
    sleeves = fixed
    T = _num(thickness_mm, "thickness_mm")
    off = _num(offset_mm, "offset_mm", positive=False)
    s = _num(spacing_mm, "spacing_mm")
    gap = _num(bore_gap_mm, "bore_gap_mm", positive=False)
    if undercut not in ("block", "none"):
        raise GuideBodyError("undercut phải là 'block' hoặc 'none' (bắt buộc, không mặc định)")
    if smooth is not None and not isinstance(smooth, SmoothSpec):
        raise GuideBodyError("smooth phải là SmoothSpec hoặc None")
    if decimate is not None and not isinstance(decimate, DecimateSpec):
        raise GuideBodyError("decimate phải là DecimateSpec hoặc None")
    if T < _MIN_RES_SHELL * s:
        raise GuideBodyError(f"thickness_mm {T} < {_MIN_RES_SHELL}*spacing_mm: lưới quá thô để phân giải vỏ (giảm spacing)")
    bore_r = [0.5 * (sp.sleeve.inner_diameter_mm + gap) for sp in sleeves]
    for i, r in enumerate(bore_r):
        if r < _MIN_RES_SHELL * s:
            raise GuideBodyError(f"lỗ khoan {i}: bán kính {r:.4g} < {_MIN_RES_SHELL}*spacing_mm: lưới quá thô")
        if r >= 0.5 * sleeves[i].sleeve.outer_diameter_mm:
            raise GuideBodyError(f"lỗ khoan {i}: bán kính >= bán kính ngoài sleeve (bore_gap_mm quá lớn)")

    bound0 = _BOUND * s * (1.0 + 1e-6) + _ISO_SHIFT * s
    if off > 0.0 and bound0 > frac * off:
        raise GuideBodyError(f"cận lưới {bound0:.4f} mm > max_grid_bound_fraction {frac} * offset {off} mm: giảm spacing_mm")
    if bound0 > frac * T:
        raise GuideBodyError(f"cận lưới {bound0:.4f} mm > max_grid_bound_fraction {frac} * thickness {T} mm: giảm spacing_mm")

    t0 = time.perf_counter()
    V, F, _ = validate_closed_mesh(vertices, faces)
    R = footprint.rotation()
    org = footprint.origin_lps
    Vr = (V - org) @ R.T
    poly = footprint.polygon_uv_mm
    margin = off + T + 3.0 * s
    band = off + T + 2.0 * s

    # --- hộp lưới trong khung (u, v, w)
    lo = np.array([poly[:, 0].min() - margin, poly[:, 1].min() - margin, footprint.w_min_mm - margin])
    hi = np.array([poly[:, 0].max() + margin, poly[:, 1].max() + margin, footprint.w_max_mm + margin])
    tube_geo = []
    for sp in sleeves:
        a_w = np.asarray(sp.axis_lps, dtype=np.float64)
        pb = R @ (np.asarray(sp.bottom_center_lps) - org)
        pr = R @ (np.asarray(sp.reference_point_lps) - org)
        rr = 0.5 * (sp.sleeve.lip.diameter_mm if sp.sleeve.lip is not None else sp.sleeve.outer_diameter_mm)
        tlo = np.minimum(pb, pr) - rr - 2.0 * s
        thi = np.maximum(pb, pr) + rr + 2.0 * s
        tube_geo.append((pb, R @ a_w, tlo, thi))
        lo = np.minimum(lo, tlo)
        hi = np.maximum(hi, thi)
    if undercut == "block":
        tri = Vr[F]
        tmin, tmax = tri.min(axis=1), tri.max(axis=1)
        inter = (tmax[:, 0] >= lo[0]) & (tmin[:, 0] <= hi[0]) & (tmax[:, 1] >= lo[1]) & (tmin[:, 1] <= hi[1])
        if np.any(inter):
            lo[2] = min(lo[2], float(tmin[inter, 2].min()) - margin)
    shape_f = np.ceil((hi - lo) / s) + 1.0
    n_vox_f = float(np.prod(shape_f))
    if not math.isfinite(n_vox_f) or n_vox_f > float(max_voxels):
        raise GuideBodyError(f"lưới {n_vox_f:.3g} nút vượt giới hạn bộ nhớ {int(max_voxels)}: tăng spacing_mm hoặc thu nhỏ footprint")
    shape = (int(shape_f[0]), int(shape_f[1]), int(shape_f[2]))
    xs = lo[0] + s * np.arange(shape[0])
    ys = lo[1] + s * np.arange(shape[1])
    zs = lo[2] + s * np.arange(shape[2])

    sdg = signed_distance_grid(Vr, F, origin=lo, shape=shape, spacing_mm=s, band_mm=band,
                               max_voxels=max_voxels, max_pair_evals=max_pair_evals)
    D = sdg.phi
    tm["sdf"] = time.perf_counter() - t0

    # --- vỏ ∩ footprint; block: vỏ của vật "đã chặn undercut" S_sw (giải phẫu quét theo +w)
    t0 = time.perf_counter()
    Dsh = D
    if undercut == "block":
        # khoảng cách tới S_sw = min_{t>=0} D(x - t w) (khoảng cách tới hợp = min khoảng cách) = min chạy theo cột
        Dsh = np.minimum.accumulate(D, axis=2)
    Fld = np.maximum(np.float32(off) - Dsh, Dsh - np.float32(off + T))
    np.maximum(Fld, _polygon_sd(xs, ys, poly)[:, :, None], out=Fld)
    np.maximum(Fld, (np.float32(footprint.w_min_mm) - zs.astype(np.float32))[None, None, :], out=Fld)
    np.maximum(Fld, (zs.astype(np.float32) - np.float32(footprint.w_max_mm))[None, None, :], out=Fld)
    tm["shell"] = time.perf_counter() - t0

    # --- ống: trường, kiểm va chạm trên hộp con
    t0 = time.perf_counter()
    cap = np.float32(2.0 * s)
    tubes: List[Tuple[Tuple[slice, slice, slice], np.ndarray, np.ndarray]] = []
    for sp, (pb, a_r, tlo, thi) in zip(sleeves, tube_geo):
        i0 = np.maximum(np.floor((tlo - lo) / s).astype(int), 0)
        i1 = np.minimum(np.ceil((thi - lo) / s).astype(int) + 1, np.asarray(shape))
        sl = (slice(i0[0], i1[0]), slice(i0[1], i1[1]), slice(i0[2], i1[2]))
        gx, gy, gz = np.meshgrid(xs[sl[0]], ys[sl[1]], zs[sl[2]], indexing="ij")
        pr_pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
        pw = pr_pts @ R + org
        ft = np.minimum(_signed_distance(pw, sp), float(cap)).astype(np.float32).reshape(gx.shape)
        tubes.append((sl, ft, pr_pts))
    for i, (sp, (pb, a_r, _, _)) in enumerate(zip(sleeves, tube_geo)):
        sl, ft, pts = tubes[i]
        solid = (ft < 0).ravel()
        if not np.any(solid):
            raise GuideBodyError(f"ống {i}: nằm ngoài lưới/không có thể tích (spacing quá thô?)")
        rho_i = _rho(pts, pb, a_r)
        in_bore = rho_i < bore_r[i]
        Dsub = D[sl].ravel()
        ann = solid & ~in_bore
        if np.any(ann & (Dsh[sl].ravel() < np.float32(off))):
            raise GuideBodyError(f"ống {i} chạm giải phẫu (hoặc nằm trong bóng undercut khi block): "
                                 f"có điểm thân ống cách mesh < khe hở {off} mm")
        if np.any(solid & in_bore & (Dsub < 0)):
            raise GuideBodyError(f"lỗ khoan {i} bị chặn: giải phẫu nằm trong đường khoan tại vùng sleeve")
        for j, (spj, (pbj, aj, _, _)) in enumerate(zip(sleeves, tube_geo)):
            if j == i:
                continue
            if np.any(solid & (_rho(pts, pbj, aj) < bore_r[j])):
                raise GuideBodyError(f"lỗ khoan {j} bị ống {i} chặn")
            slj, ftj, _ = tubes[j]
            lo_i = [max(sl[k].start, slj[k].start) for k in range(3)]
            hi_i = [min(sl[k].stop, slj[k].stop) for k in range(3)]
            if all(hi_i[k] > lo_i[k] for k in range(3)):
                a_ = ft[lo_i[0] - sl[0].start:hi_i[0] - sl[0].start, lo_i[1] - sl[1].start:hi_i[1] - sl[1].start,
                        lo_i[2] - sl[2].start:hi_i[2] - sl[2].start]
                b_ = ftj[lo_i[0] - slj[0].start:hi_i[0] - slj[0].start, lo_i[1] - slj[1].start:hi_i[1] - slj[1].start,
                         lo_i[2] - slj[2].start:hi_i[2] - slj[2].start]
                if j > i and np.any((a_ < 0) & (b_ < 0)):
                    raise GuideBodyError(f"ống {i} và {j} chồng lấn")
    # đường khoan vs giải phẫu: đo LIÊN TỤC (chính xác, không lấy mẫu lưới) trên mesh răng đầu vào dọc đoạn sleeve; bắt vật mỏng
    # hơn bước lưới nằm lọt giữa hai lớp nút trong lòng lỗ (lưới chỉ thấy nút có D<0)
    for i, sp in enumerate(sleeves):
        pb_w = np.asarray(sp.bottom_center_lps, dtype=np.float64)
        up = np.asarray(sp.reference_point_lps, dtype=np.float64) - pb_w
        L_i = float(np.linalg.norm(up))
        rm = min_rho_clipped(V, F, pb_w, up, 0.0, L_i)
        if rm < bore_r[i]:
            raise GuideBodyError(f"lỗ khoan {i} bị giải phẫu chặn (đo liên tục trên mesh răng): khoảng cách tối thiểu "
                                 f"từ trục tới mesh trong đoạn sleeve {rm:.4f} mm < bán kính lỗ {bore_r[i]:.4f} mm")
    # hợp ống rồi trừ lỗ khoan
    for sl, ft, _ in tubes:
        np.minimum(Fld[sl], ft, out=Fld[sl])
    for i, (pb, a_r, _, _) in enumerate(tube_geo):
        r = np.float32(bore_r[i])
        for ix in range(shape[0]):
            dx = xs[ix] - pb[0]
            DY, DZ = np.meshgrid(ys - pb[1], zs - pb[2], indexing="ij")
            tt = dx * a_r[0] + DY * a_r[1] + DZ * a_r[2]
            rho = np.sqrt(np.maximum(dx * dx + DY * DY + DZ * DZ - tt * tt, 0.0)).astype(np.float32)
            np.maximum(Fld[ix], r - rho, out=Fld[ix])
    tm["tubes_bores"] = time.perf_counter() - t0

    edge_neg = (Fld[0] < 0).any() or (Fld[-1] < 0).any() or (Fld[:, 0] < 0).any() or (Fld[:, -1] < 0).any() \
        or (Fld[:, :, 0] < 0).any() or (Fld[:, :, -1] < 0).any()
    if edge_neg:
        raise GuideBodyError("vật liệu chạm biên lưới (bất thường): từ chối")
    if not np.any(Fld < 0):
        raise GuideBodyError("thân rỗng: footprint/w-range không giao với vùng cách mesh [offset, offset+thickness]")

    t0 = time.perf_counter()
    vi, fi, _, _ = iso_surface_closed(Fld, s, lo, empty_msg="iso-surface rỗng", iso_shift=_ISO_SHIFT)
    del Fld, D, Dsh
    tm["iso"] = time.perf_counter() - t0
    n_iso_v, n_iso_f = int(vi.shape[0]), int(fi.shape[0])
    vw = vi @ R + org                      # về LPS
    v_iso, f_iso = vw.copy(), fi.copy()

    # --- bảo vệ đỉnh gần lỗ khoan
    def protected_mask(vv: np.ndarray) -> np.ndarray:
        m = np.zeros(vv.shape[0], dtype=bool)
        for i, sp in enumerate(sleeves):
            m |= _rho(vv, np.asarray(sp.bottom_center_lps), np.asarray(sp.axis_lps)) <= bore_r[i] + _PROTECT_BAND * s
        return m

    smooth_disp = 0.0
    t0 = time.perf_counter()
    if smooth is not None:
        sr = taubin_smooth(vw, fi, iterations=smooth.iterations, lam=smooth.lam, mu=smooth.mu,
                           fixed_vertices=np.flatnonzero(protected_mask(vw)))
        vw = sr.vertices
        smooth_disp = float(sr.max_displacement)
    tm["smooth"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    dec_info: Dict[str, Any] = {}
    if decimate is not None:
        dr = decimate_quadric(vw, fi, keep_fraction=decimate.keep_fraction, max_error_mm=decimate.max_error_mm,
                              protected_vertices=np.flatnonzero(protected_mask(vw)))
        vw, fi = dr.vertices, dr.faces
        dec_info = {"faces_before": dr.faces_before, "faces_after": dr.faces_after, "stopped_by": dr.stopped_by,
                    "max_collapse_error_mm": dr.max_collapse_error_mm}
    tm["decimate"] = time.perf_counter() - t0
    if hugging is not None:
        ctx = HuggingContext(V, F, off, T, s, protected_mask(vw))
        try:
            vh = np.asarray(hugging(vw.copy(), fi.copy(), ctx), dtype=np.float64)
        except GuideBodyError:
            raise
        except GuideError as exc:
            raise GuideBodyError(f"hugging thất bại: {exc}") from exc
        if vh.shape != vw.shape or not np.all(np.isfinite(vh)):
            raise GuideBodyError("hugging trả về đỉnh sai hình dạng hoặc không hữu hạn")
        vw = vh
    if not np.all(np.isfinite(vw)):
        raise GuideBodyError("đỉnh không hữu hạn sau hậu xử lý")

    # --- kiểm tra cuối trên mesh cuối
    t0 = time.perf_counter()
    dev = 0.0
    sp_pts, _sp_idx = _surface_samples(vw, fi, s)         # điểm trong mặt/cạnh (dày đặc), ngoài các đỉnh
    if smooth is not None or decimate is not None or hugging is not None:
        dev = float(max(unsigned_distance_to_mesh(v_iso, f_iso, vw).max(),
                        unsigned_distance_to_mesh(v_iso, f_iso, sp_pts).max() if sp_pts.shape[0] else 0.0))
    tol = _BOUND * s * (1.0 + 1e-6) + _ISO_SHIFT * s + dev
    rep = mesh_topology_report(vw, fi)
    if not rep.is_closed_manifold or rep.signed_volume is None or rep.signed_volume <= 0.0:
        raise GuideBodyError("mesh cuối không phải đa tạp kín định hướng ra ngoài (kiểm in thất bại)")
    if rep.n_components != 1:
        raise GuideBodyError(f"thân gồm {rep.n_components} mảnh rời (ống không nối thân hoặc vỏ bị tách)")
    if rep.n_zero_area_faces:
        raise GuideBodyError(f"mesh cuối có {rep.n_zero_area_faces} mặt diện tích 0")
    if off > 0.0 and tol >= off:
        raise GuideBodyError(f"cận {tol:.4f} mm >= khe hở {off} mm: không kiểm được khe hở (giảm spacing_mm hoặc hậu xử lý)")
    if off > 0.0 and tol > frac * off:
        raise GuideBodyError(f"cận {tol:.4f} mm > max_grid_bound_fraction {frac} * offset {off} mm")
    if tol > frac * T:
        raise GuideBodyError(f"cận {tol:.4f} mm > max_grid_bound_fraction {frac} * thickness {T} mm")
    # khe hở: đỉnh + mẫu dày đặc trong mặt/cạnh
    dist_v = unsigned_distance_to_mesh(V, F, vw)
    dist_s = unsigned_distance_to_mesh(V, F, sp_pts) if sp_pts.shape[0] else np.empty(0)
    min_gap_vertices = float(dist_v.min())
    min_gap = float(min(dist_v.min(), dist_s.min() if dist_s.size else np.inf))
    if min_gap < off - tol:
        raise GuideBodyError(f"khe hở đo được {min_gap:.4f} mm < offset {off} mm - cận {tol:.4f} mm")
    # lỗ khoan: (a) bán kính theo công thức trụ trên đỉnh + mẫu dày đặc; (b) ĐỘC LẬP: số quấn của mesh cuối dọc trục + vòng
    bore_min = []
    bore_axis_wn = []
    bore_exact = []
    all_pts = np.concatenate([vw, sp_pts]) if sp_pts.shape[0] else vw
    for i, sp in enumerate(sleeves):
        rho = _rho(all_pts, np.asarray(sp.bottom_center_lps), np.asarray(sp.axis_lps))
        rmin = float(rho.min())
        bore_min.append(rmin)
        if rmin < bore_r[i] - tol:
            raise GuideBodyError(f"lỗ khoan {i} bị chặn/hẹp: bán kính đo {rmin:.4f} < {bore_r[i]:.4f} - cận {tol:.4f}")
        a_u = np.asarray(sp.axis_lps, dtype=np.float64)
        tproj = (vw - np.asarray(sp.bottom_center_lps)) @ a_u
        rho_exact = min_rho_clipped(vw, fi, np.asarray(sp.bottom_center_lps), a_u, float(tproj.min()) - 1.0, float(tproj.max()) + 1.0)
        bore_exact.append(float(rho_exact))
        if rho_exact < bore_r[i] - tol:
            raise GuideBodyError(f"lỗ khoan {i} bị chặn (đo liên tục theo trục trên mesh guide): rho min {rho_exact:.4f} < "
                                 f"{bore_r[i]:.4f} - cận {tol:.4f}")
        probe = _axis_probe_points(sp, vw, 0.5 * max(bore_r[i] - tol, 0.0), s)
        wn = _winding_numbers(probe, vw, fi)
        wmax = float(np.abs(wn).max())
        bore_axis_wn.append(wmax)
        if wmax > 0.5:
            raise GuideBodyError(f"lỗ khoan {i} không thông theo phép đo độc lập: có vật liệu trên trục/trong lòng lỗ "
                                 f"(số quấn {wmax:.2f} > 0.5)")
    tol_t = 2.0 * tol
    if tol_t >= T:
        raise GuideBodyError(f"cận đo độ dày {tol_t:.4f} mm >= thickness {T}: giảm spacing_mm để kiểm được")
    tmin, _ = min_wall_thickness(vw, fi, cap_mm=T, spacing_mm=s, fail_below_mm=T - tol_t, sample_spacing_mm=s)
    if tmin < T - tol_t:
        raise GuideBodyError(f"thân mỏng hơn thickness: đo {tmin:.4f} mm < {T} mm - cận {tol_t:.4f} mm")
    tm["final_checks"] = time.perf_counter() - t0
    tm["total"] = time.perf_counter() - t_all

    checks: Dict[str, Any] = {
        "closed_manifold": True, "n_components": 1, "genus": rep.genus, "signed_volume_mm3": float(rep.signed_volume),
        "surface_area_mm2": float(rep.surface_area),
        "min_gap_mm": min_gap, "min_gap_vertices_only_mm": min_gap_vertices, "gap_required_mm": off,
        "n_dense_samples": int(sp_pts.shape[0]), "bore_axis_winding_max": bore_axis_wn,
        "max_grid_bound_fraction": frac, "axis_unit_tol": aut,
        "tolerance_mm": tol, "grid_bound_mm": _BOUND * s, "post_process_dev_mm": dev, "taubin_max_displacement_mm": smooth_disp,
        "bore_radius_min_mm": bore_min, "bore_rho_exact_min_mm": bore_exact, "bore_radius_nominal_mm": list(bore_r),
        "min_thickness_mm": tmin, "thickness_required_mm": T, "thickness_tolerance_mm": tol_t,
        "undercut_mode": undercut, "decimation": dec_info, "hugging": _hug_summary(hugging),
        "bore_scope": "trụ vô hạn đồng trục sleeve",
    }
    params = {"thickness_mm": T, "offset_mm": off, "spacing_mm": s, "bore_gap_mm": gap, "undercut": undercut,
              "n_sleeves": len(sleeves)}
    return GuideBodyResult(vw, fi, LABEL, params, shape, n_iso_v, n_iso_f, checks, tm)


def _hug_summary(h: Any) -> Any:
    last = getattr(h, "last", None)
    if h is None:
        return False
    if last is None:
        return True
    return {"iterations": last.iterations, "exit_reason": last.exit_reason, "converged": last.converged, "rms_gap_mm": last.rms_gap_mm,
            "max_displacement_mm": last.max_displacement_mm, "n_huggable": last.n_huggable}


def write_guide_body_stl(path: "str | Path", result: GuideBodyResult) -> int:
    """Ghi STL nhị phân của thân máng; header gắn nhãn RESEARCH ONLY - NOT FOR CLINICAL USE."""
    if not isinstance(result, GuideBodyResult):
        raise GuideBodyError("result phải là GuideBodyResult")
    return write_stl_binary(path, result.vertices, result.faces, note="K18 guide body")
