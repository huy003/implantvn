"""K18 - giảm số mặt bằng quadric edge collapse (Garland & Heckbert 1997) cho mesh kín đa tạp.

Thiết kế độc lập (không dùng thư viện ngoài, chỉ numpy). Giữ topology: điều kiện liên kết (link condition) cho
mỗi cạnh co (Dey, Edelsbrunner, Guha, Nekhayev 1999: co cạnh giữ đa tạp khi giao hai vòng láng giềng đúng bằng
hai đỉnh đối diện), chặn đảo mặt (pháp tuyến mới phải cùng phía pháp tuyến cũ). Vị trí đỉnh mới chọn trong
{a, b, trung điểm} theo sai số quadric nhỏ nhất (không giải hệ nên không có ca suy biến).

Sai số: mỗi mặt gốc đóng góp quadric của mặt phẳng đơn vị (trọng số 1, đơn vị mm^2), nên sqrt(cost) >= khoảng
cách từ đỉnh mới tới mặt phẳng mỗi mặt gốc đã gộp vào nó. ``max_error_mm`` BẮT BUỘC: dừng khi cạnh rẻ nhất có
sqrt(cost) > max_error_mm. Đây là cận theo MẶT PHẲNG, không phải Hausdorff tới tam giác: người gọi vẫn phải đo
(``guide_body`` đo khoảng cách đỉnh -> mesh gốc chính xác). Không có giá trị mặc định cho ``keep_fraction`` và
``max_error_mm``; hằng số 0.75 của BSR chỉ là giá trị quan sát.

Chỉ cho mesh kín: mọi cạnh đúng 2 mặt (fail closed nếu không).
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from ivn.mesh_qc import MeshError
from ivn.mesh_ops import mesh_topology_report

__all__ = ["MeshDecimateError", "DecimateResult", "decimate_quadric"]

_MIN_NORMAL_COS = 0.0      # pháp tuyến mới . pháp tuyến cũ phải > ngưỡng này (không đảo mặt)
_MIN_AREA_FRACTION = 1e-6  # mặt mới có diện tích < tỉ lệ này so với mặt cũ coi như suy biến -> không co


class MeshDecimateError(MeshError):
    """Đầu vào không hợp lệ hoặc mesh không đủ điều kiện (fail closed)."""


@dataclass(frozen=True)
class DecimateResult:
    vertices: np.ndarray
    faces: np.ndarray
    faces_before: int
    faces_after: int
    n_collapses: int
    max_collapse_error_mm: float   # sqrt(quadric cost) lớn nhất đã chấp nhận
    euler: int
    volume_mm3: float
    stopped_by: str                # "target" | "error_bound" | "no_valid_collapse"


def _positive(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_, str, bytes)):
        raise MeshDecimateError(f"{name}: cần số thực")
    try:
        x = float(value)
    except (TypeError, ValueError) as exc:
        raise MeshDecimateError(f"{name}: không phải số thực ({value!r})") from exc
    if not math.isfinite(x) or x <= 0.0:
        raise MeshDecimateError(f"{name}: phải hữu hạn và > 0, nhận {value!r}")
    return x


def _plane_quadrics(v: np.ndarray, f: np.ndarray):
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    n = np.cross(b - a, c - a)
    ln = np.linalg.norm(n, axis=1)
    if np.any(ln <= 0.0):
        raise MeshDecimateError("mesh có mặt diện tích 0: làm sạch trước")
    n /= ln[:, None]
    d = -np.einsum("ij,ij->i", n, a)
    p = np.concatenate([n, d[:, None]], axis=1)                  # (F, 4)
    return np.einsum("fi,fj->fij", p, p), n, ln * 0.5            # (F,4,4)


def _cross3(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _sub3(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _err(Q: np.ndarray, p: np.ndarray) -> float:
    h = np.empty(4)
    h[:3] = p
    h[3] = 1.0
    return float(h @ Q @ h)


def _pre_boolean_angles(cosine: float, direction_dot: float, minimum: float) -> bool:
    """CAD!1801e3920. Equality is allowed at both angular limits."""
    return math.isfinite(cosine) and cosine >= minimum and abs(direction_dot) <= 0.999


def decimate_quadric(
    vertices: Any,
    faces: Any,
    *,
    keep_fraction: float,
    max_error_mm: float,
    protected_vertices: Optional[Any] = None,
    preserve_stl: bool = False,
    pre_boolean_min_cosine: Optional[float] = None,
) -> DecimateResult:
    """Giảm còn khoảng ``keep_fraction`` số mặt (0 < keep_fraction < 1), không vượt ``max_error_mm`` (xem docstring module).

    ``protected_vertices``: chỉ số đỉnh không được dời/gộp (cạnh có đầu mút được bảo vệ chỉ co vào đỉnh đó nếu đầu
    kia không được bảo vệ). Trả ``stopped_by`` cho biết có đạt mục tiêu hay không (không đạt = không lỗi).
    ``preserve_stl`` kiểm thêm cận làm tròn float32 trên từng mặt thay đổi ở mỗi lần co.
    ``pre_boolean_min_cosine`` chỉ để đối chiếu bộ lọc góc CAD!1801e3920 trước Boolean.
    Khi chỉ định, kiểm thêm cả hai quạt mặt sau các điều kiện gốc. Không thay cận sai số.
    """
    kf = _positive(keep_fraction, "keep_fraction")
    if kf >= 1.0:
        raise MeshDecimateError("keep_fraction phải < 1")
    tol = _positive(max_error_mm, "max_error_mm")
    if pre_boolean_min_cosine is not None:
        pre_boolean_min_cosine = _positive(pre_boolean_min_cosine, "pre_boolean_min_cosine")
        if pre_boolean_min_cosine > 1.0:
            raise MeshDecimateError("pre_boolean_min_cosine phải <= 1")
    v = np.array(vertices, dtype=np.float64)
    f = np.array(faces)
    if v.ndim != 2 or v.shape[1] != 3 or f.ndim != 2 or f.shape[1] != 3 or f.shape[0] < 8:
        raise MeshDecimateError("cần vertices (N,3) và faces (M>=8,3)")
    if f.dtype.kind not in "iu":
        raise MeshDecimateError("faces phải là số nguyên")
    f = f.astype(np.int64)
    if not np.all(np.isfinite(v)):
        raise MeshDecimateError("vertices chứa NaN/Inf")
    if f.min() < 0 or f.max() >= v.shape[0]:
        raise MeshDecimateError("chỉ số mặt ngoài phạm vi")
    # Stabilize floating-point accumulation and heap tie breaks under
    # vertex, face and cyclic corner permutations. Remap protected IDs too.
    order = np.lexsort(v.T[::-1])
    v = v[order]
    f = np.argsort(order)[f]
    f = np.take_along_axis(f, (np.argmin(f, axis=1)[:, None] + np.arange(3)) % 3, axis=1)
    f = f[np.lexsort(f.T[::-1])]
    before = mesh_topology_report(v, f)
    if (not before.is_closed_manifold or before.n_zero_area_faces or before.n_duplicate_vertices
            or not np.isfinite(before.signed_volume) or before.signed_volume == 0):
        raise MeshDecimateError("Decimate input: expected a closed oriented manifold")
    nv, nf0 = v.shape[0], f.shape[0]
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    prot = np.zeros(nv, dtype=bool)
    if protected_vertices is not None:
        pv = np.asarray(protected_vertices)
        if pv.size:
            if pv.dtype == bool or pv.dtype.kind not in "iu" or pv.min() < 0 or pv.max() >= nv:
                raise MeshDecimateError("protected_vertices: chỉ số nguyên trong phạm vi")
            prot[pv.astype(np.int64)] = True

    prot = prot[order]
    K, _, _ = _plane_quadrics(v, f)
    Q = np.zeros((nv, 4, 4))
    for k in range(3):
        np.add.at(Q, f[:, k], K)
    del K

    tri = [tuple(int(x) for x in row) for row in f]
    alive = [True] * nf0
    vf = [set() for _ in range(nv)]
    for i, t in enumerate(tri):
        for x in t:
            vf[x].add(i)
    valive = np.ones(nv, dtype=bool)
    ver = np.zeros(nv, dtype=np.int64)

    vl = [(float(r[0]), float(r[1]), float(r[2])) for r in v]
    # All candidates stay inside the original bounding box. One float32
    # ulp per coordinate bounds the rounding errors of both edge endpoints.
    edge_error = 0.0
    if preserve_stl:
        ulp = np.spacing(np.max(np.abs(v), axis=0).astype(np.float32))
        edge_error = float(np.linalg.norm(ulp.astype(float)))
        if not math.isfinite(edge_error):
            raise MeshDecimateError("Không thể biểu diễn lưới ở độ chính xác STL")

    def nbrs(x):
        return {y for fi in vf[x] for y in tri[fi] if y != x}

    def edge_entry(a, b):
        Qs = Q[a] + Q[b]
        if prot[a] and prot[b]:
            return None
        if prot[a]:
            cands = (v[a],)
        elif prot[b]:
            cands = (v[b],)
        else:
            cands = (v[a], v[b], 0.5 * (v[a] + v[b]))
        best, bp = None, None
        for p in cands:
            c = _err(Qs, p)
            if best is None or c < best:
                best, bp = c, p
        return (max(best, 0.0), a, b, int(ver[a]), int(ver[b]), bp.copy())

    # khởi tạo hàng đợi (vector hóa cho 3 ứng viên)
    ue = np.unique(np.sort(e, axis=1), axis=0)
    Qs = Q[ue[:, 0]] + Q[ue[:, 1]]
    pa, pb = v[ue[:, 0]], v[ue[:, 1]]
    cand = np.stack([pa, pb, 0.5 * (pa + pb)], axis=1)                       # (E,3,3)
    h = np.concatenate([cand, np.ones(cand.shape[:2] + (1,))], axis=2)       # (E,3,4)
    cost = np.einsum("eci,eij,ecj->ec", h, Qs, h)
    pa_p, pb_p = prot[ue[:, 0]], prot[ue[:, 1]]
    cost[pa_p & ~pb_p, 1:] = np.inf
    cost[pb_p & ~pa_p, 0] = np.inf
    cost[pb_p & ~pa_p, 2] = np.inf
    cost[pa_p & pb_p, :] = np.inf
    ci = np.argmin(cost, axis=1)
    cmin = np.maximum(cost[np.arange(ue.shape[0]), ci], 0.0)
    heap = []
    for k in np.flatnonzero(np.isfinite(cmin)):
        heap.append((float(cmin[k]), int(ue[k, 0]), int(ue[k, 1]), 0, 0, cand[k, ci[k]].copy()))
    heapq.heapify(heap)

    n_faces = nf0
    target = max(4, int(math.ceil(kf * nf0)))
    tol2 = tol * tol
    max_cost = 0.0
    n_col = 0
    stopped = "no_valid_collapse"
    while heap:
        if n_faces <= target:
            stopped = "target"
            break
        cst, a, b, va, vb, pos = heapq.heappop(heap)
        if not (valive[a] and valive[b]) or ver[a] != va or ver[b] != vb:
            continue
        if cst > tol2:
            stopped = "error_bound"
            break
        fa, fb = vf[a], vf[b]
        both = fa & fb
        if len(both) != 2:
            continue
        opp = set()
        for fi in both:
            opp.update(y for y in tri[fi] if y != a and y != b)
        na, nb = nbrs(a), nbrs(b)
        # In a tetrahedron the opposite edge is also shared by both
        # links. Collapsing would leave two coincident triangles.
        if (na & nb) != opp:
            continue
        if all(any(opp.issubset(tri[fi]) for fi in fan - both) for fan in (fa, fb)):
            continue
        ok = True
        pa, pb_, pp = vl[a], vl[b], (float(pos[0]), float(pos[1]), float(pos[2]))
        for x in (a, b):
            for fi in vf[x]:
                if fi in both:
                    continue
                t = tri[fi]
                p_old = [vl[i] for i in t]
                p_new = [pp if i == x else vl[i] for i in t]
                n_old = _cross3(_sub3(p_old[1], p_old[0]), _sub3(p_old[2], p_old[0]))
                u, w = _sub3(p_new[1], p_new[0]), _sub3(p_new[2], p_new[0])
                n_new = _cross3(u, w)
                lo = math.sqrt(n_old[0] * n_old[0] + n_old[1] * n_old[1] + n_old[2] * n_old[2])
                ln_ = math.sqrt(n_new[0] * n_new[0] + n_new[1] * n_new[1] + n_new[2] * n_new[2])
                dot = n_old[0] * n_new[0] + n_old[1] * n_new[1] + n_old[2] * n_new[2]
                if ln_ <= _MIN_AREA_FRACTION * lo or dot <= _MIN_NORMAL_COS * lo * ln_:
                    ok = False
                    break
                if pre_boolean_min_cosine is not None:
                    # Measure the two rays *from the collapse point*, which
                    # need not be corner 0 of this surviving triangle.
                    r, s = (_sub3(vl[i], pp) for i in t if i != x)
                    denom = math.hypot(*r) * math.hypot(*s)
                    if not denom or not _pre_boolean_angles(
                        dot / (lo * ln_), sum(a1 * b1 for a1, b1 in zip(r, s)) / denom,
                        pre_boolean_min_cosine,
                    ):
                        ok = False
                        break
                if preserve_stl and pp != vl[x]:
                    # Bound |(u+du) x (w+dw) - u x w| on the current
                    # one-ring, including previously collapsed neighbours.
                    error = edge_error * (math.hypot(*u) + math.hypot(*w) + edge_error)
                    if dot <= lo * error:
                        ok = False
                        break
            if not ok:
                break
        if not ok:
            continue
        # co b -> a
        v[a] = pos
        vl[a] = pp
        Q[a] = Q[a] + Q[b]
        for fi in list(fb):
            if fi in both:
                for y in tri[fi]:
                    if y != b:
                        vf[y].discard(fi)
                alive[fi] = False
                n_faces -= 1
            else:
                t = tri[fi]
                tri[fi] = tuple(a if y == b else y for y in t)
                vf[a].add(fi)
        for fi in both:
            vf[a].discard(fi)
        fb.clear()
        valive[b] = False
        ver[a] += 1
        prot[a] = prot[a] or prot[b]
        max_cost = max(max_cost, cst)
        n_col += 1
        for y in nbrs(a):
            ent = edge_entry(min(a, y), max(a, y))
            if ent is not None:
                heapq.heappush(heap, ent)
    else:
        stopped = "target" if n_faces <= target else "no_valid_collapse"

    keep_f = [i for i in range(nf0) if alive[i]]
    nf = np.asarray([tri[i] for i in keep_f], dtype=np.int64).reshape(-1, 3)
    used = np.unique(nf)
    remap = np.full(nv, -1, dtype=np.int64)
    remap[used] = np.arange(used.shape[0])
    after = mesh_topology_report(v[used], remap[nf])
    if (not after.is_closed_manifold or after.n_zero_area_faces or after.n_duplicate_vertices
            or after.euler_characteristic != before.euler_characteristic
            or after.n_components != before.n_components or not np.isfinite(after.signed_volume)
            or before.signed_volume * after.signed_volume <= 0):
        raise MeshDecimateError("Decimate output: invalid topology or volume")
    return DecimateResult(
        euler=after.euler_characteristic,
        volume_mm3=after.signed_volume,
        vertices=v[used].copy(),
        faces=remap[nf],
        faces_before=nf0,
        faces_after=int(nf.shape[0]),
        n_collapses=n_col,
        max_collapse_error_mm=math.sqrt(max_cost),
        stopped_by=stopped,
    )
