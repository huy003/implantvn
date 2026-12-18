"""Giao tia và tự cắt lưới tam giác trong CBCT_LPS (mm).

``TriangleBVH`` dùng hộp bao phân cấp cho đường thẳng, tia và đoạn. Để tìm cặp mặt,
``self_intersections`` dùng lưới băm NumPy, BVH hoặc vtkStaticCellLocator, sau đó
kiểm tam giác-tam giác theo Möller (1997). Lưới băm chia đôi tam giác dài nên có
thể loại thêm ứng viên đồng phẳng có hộp bao gốc giao nhau. Số ứng viên là chỉ
báo hiệu năng. Dùng ``check_patch`` để kiểm chồng có diện tích trên mặt vá.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

MAX_CELLS_PER_PIECE = 64
BACKENDS = ("auto", "vtk", "numpy", "bvh")


def vtk_available() -> bool:
    try:
        from vtkmodules.vtkCommonDataModel import vtkStaticCellLocator, vtkPolyData  # noqa: F401
    except Exception:  # noqa: BLE001 - thiếu gói/thư viện native
        return False
    return True


def resolve_backend(backend: str = "auto") -> str:
    """Backend thực dùng cho broadphase, gồm VTK, lưới băm NumPy hoặc BVH."""
    if backend not in BACKENDS:
        raise ValueError("backend: một trong %s" % (BACKENDS,))
    if backend in ("numpy", "bvh"):
        return backend
    if vtk_available():
        return "vtk"
    if backend == "vtk":
        raise ValueError("backend='vtk' nhưng không import được vtk (chỉ có trong runtime Slicer)")
    return "numpy"


def _exact_nondegenerate(t) -> bool:
    from fractions import Fraction

    a, b, c = [[Fraction(float(x)) for x in row] for row in t]
    e1 = [b[k] - a[k] for k in range(3)]
    e2 = [c[k] - a[k] for k in range(3)]
    return bool(
        (e1[1] * e2[2] - e1[2] * e2[1])
        or (e1[2] * e2[0] - e1[0] * e2[2])
        or (e1[0] * e2[1] - e1[1] * e2[0])
    )


def _triangles(v, f, *, allow_degenerate=False):
    from ivn.mesh_ops import MeshOpsError, _check_mesh
    try:
        v, f = _check_mesh(v, f, allow_empty_faces=allow_degenerate)
    except MeshOpsError as exc:
        raise ValueError(str(exc)) from exc
    tri = v[f]
    if not allow_degenerate and len(tri):
        eps64 = float(np.finfo(np.float64).eps)
        tiny64 = float(np.finfo(np.float64).tiny)
        with np.errstate(over="ignore", invalid="ignore"):
            e1 = tri[:, 1] - tri[:, 0]
            e2 = tri[:, 2] - tri[:, 0]
            normals = np.cross(e1, e2)
            em = np.abs(e1).max(axis=1) * np.abs(e2).max(axis=1)
            bnd = 16.0 * eps64 * em + 16.0 * tiny64
            unc = ~np.isfinite(normals).all(axis=1) | ~np.isfinite(bnd) | (np.abs(normals).max(axis=1) <= bnd)
        for idx in np.flatnonzero(unc).tolist():
            if not _exact_nondegenerate(tri[idx]):
                raise ValueError("tam giác suy biến hoặc pháp tuyến không hữu hạn")
    return v, f, tri


def _vector(x):
    a = np.asarray(x)
    if a.shape != (3,) or a.dtype.kind not in "fiu" or not np.isfinite(a).all():
        raise ValueError("cần vector 3D hữu hạn")
    return a.astype(np.float64)


def _exact_hit(tri, origin, direction, tmin, tmax):
    """Resolve uncertain boundary signs on the actual binary input, without widening [tmin,tmax]."""
    from fractions import Fraction

    a, b, c, o, d = [[Fraction(float(x)) for x in row] for row in (*tri, origin, direction)]

    def subtract(x, y):
        return [u - v for u, v in zip(x, y)]

    def det(x, y, z):
        return (x[0] * (y[1] * z[2] - y[2] * z[1])
                + x[1] * (y[2] * z[0] - y[0] * z[2])
                + x[2] * (y[0] * z[1] - y[1] * z[0]))

    e, g, h = subtract(b, a), subtract(c, a), subtract(o, a)
    denom = det(e, g, d)
    if not denom:
        return None
    u, v = det(h, g, d) / denom, det(e, h, d) / denom
    t = -det(e, g, h) / denom
    if u >= 0 and v >= 0 and u + v <= 1 and tmin <= t <= tmax:
        try:
            return float(t)
        except OverflowError:
            return float(np.inf if t > 0 else -np.inf)
    return None


class _BoundsTree:
    """Median split on the longest axis of triangle box centres."""

    def __init__(self, tri):
        self._tri = tri
        lo, hi = self._tri.min(axis=1), self._tri.max(axis=1)
        centres = 0.5 * lo + 0.5 * hi

        def build(ids):
            bounds = (lo[ids].min(axis=0), hi[ids].max(axis=0))
            if len(ids) <= 16:
                return bounds, ids, ()
            c_sub = centres[ids]
            span = 0.5 * c_sub.max(axis=0) - 0.5 * c_sub.min(axis=0)
            axis = span.argmax()
            mid = len(ids) // 2
            ids = ids[np.argpartition(centres[ids, axis], mid)]
            return bounds, None, (build(ids[:mid]), build(ids[mid:]))

        self._root = build(np.arange(len(tri)))

    def _candidates(self, intersects):
        stack = [self._root]
        while stack:
            bounds, ids, children = stack.pop()
            if intersects(*bounds):
                if children:
                    stack.extend(children)
                else:
                    yield ids

    def _pairs(self, query, pad):
        n = len(self._tri)
        keys = []
        for i in range(n) if query is None else np.unique(query):
            a = self._tri[i].min(axis=0) - pad
            b = self._tri[i].max(axis=0) + pad
            leaves = list(self._candidates(lambda lo, hi: (lo <= b).all() and (hi >= a).all()))
            ids = np.concatenate(leaves)
            j = ids[ids > i] if query is None else ids[ids != i]
            keys.append(np.minimum(i, j) * n + np.maximum(i, j))
        key = np.unique(np.concatenate(keys)) if keys else np.empty(0, np.int64)
        return np.column_stack((key // n, key % n))


class TriangleBVH(_BoundsTree):
    """Reusable line, ray and segment queries on a snapshot of a triangle mesh."""

    def __init__(self, vertices, faces):
        _, _, tri = _triangles(vertices, faces)
        super().__init__(tri)

    def intersections(self, origin, direction, *, mode="ray"):
        """Return (face IDs, t), sorted by t then ID, for origin + t * direction.

        line uses all t, ray uses t >= 0 and segment uses 0 <= t <= 1.
        Shared edges and vertices retain all incident hits. A coplanar line
        has no unique transverse hit and is excluded. Direction need not be unit.
        """
        o, d = _vector(origin), _vector(direction)
        if not d.any() or mode not in ("line", "ray", "segment"):
            raise ValueError("cần hướng khác 0 và mode line/ray/segment")
        tmin = -np.inf if mode == "line" else 0.
        tmax = 1. if mode == "segment" else np.inf

        def slab(lo, hi):
            near, far = tmin, tmax
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                for k in range(3):
                    if d[k] == 0:
                        if not lo[k] <= o[k] <= hi[k]:
                            return False
                        continue
                    dl = lo[k] - o[k]
                    dh = hi[k] - o[k]
                    dk = d[k]
                    if not (np.isfinite(dl) and np.isfinite(dh)):
                        dl = 0.5 * lo[k] - 0.5 * o[k]
                        dh = 0.5 * hi[k] - 0.5 * o[k]
                        dk = 0.5 * dk
                        if dk == 0.0:
                            continue
                    a, b = dl / dk, dh / dk
                    if np.isnan(a) or np.isnan(b):
                        continue
                    near = max(near, np.nextafter(min(a, b), -np.inf))
                    far = min(far, np.nextafter(max(a, b), np.inf))
                    if near > far:
                        return False
            return True

        leaves = list(self._candidates(slab))
        if not leaves:
            return np.empty(0, np.int64), np.empty(0)
        ids = np.concatenate(leaves)
        # Woop et al. (2013), as in DentCraft bvh.rs. Project shared endpoints
        # identically in the ray frame, even when an edge reverses winding.
        z = np.abs(d).argmax()
        x, y = (z + 1) % 3, (z + 2) % 3
        eps64 = float(np.finfo(np.float64).eps)
        tiny64 = float(np.finfo(np.float64).tiny)
        sub_floor = 16.0 * tiny64
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            p = self._tri[ids] - o
            # Keep the common d[z] factor to avoid rounding d[x]/d[z] on oblique rays.
            u = p[:, :, x] * d[z] - p[:, :, z] * d[x]
            v = p[:, :, y] * d[z] - p[:, :, z] * d[y]
            w = u[:, [1, 2, 0]] * v[:, [2, 0, 1]] - v[:, [1, 2, 0]] * u[:, [2, 0, 1]]
            det = w.sum(axis=1)
            num = np.einsum("ij,ij->i", w, p[:, :, z])
            denom = det * d[z]
            # Roundoff only selects a slower arithmetic path. It never admits a hit.
            extent = np.abs(p).max(axis=(1, 2))
            bound = 64.0 * eps64 * (extent * d[z]) ** 2 + sub_floor
            uncertain = (
                (np.abs(w).min(axis=1) <= bound)
                | (np.abs(det) <= bound)
                | (np.abs(denom) <= bound * abs(d[z]) + sub_floor)
                | ~np.isfinite(w).all(axis=1)
                | ~np.isfinite(det)
                | ~np.isfinite(num)
                | ~np.isfinite(denom)
                | ~np.isfinite(bound)
            )
            uncertain |= np.abs(num) <= bound * extent + sub_floor
            if mode == "segment":
                uncertain |= np.abs(num - denom) <= bound * (extent + abs(d[z])) + sub_floor
            keep = ~uncertain & ((w >= 0).all(axis=1) | (w <= 0).all(axis=1))
            t = np.divide(num, denom, out=np.zeros_like(num), where=keep)
            bad_t = keep & ~np.isfinite(t)
            if bad_t.any():
                uncertain |= bad_t
                keep[bad_t] = False
                t[bad_t] = 0.0
            keep &= (t >= tmin) & (t <= tmax)
        for i in np.flatnonzero(uncertain):
            exact = _exact_hit(self._tri[ids[i]], o, d, tmin, tmax)
            if exact is not None:
                keep[i], t[i] = True, exact
        if not np.isfinite(t).all():
            raise ValueError("tham số giao không hữu hạn")
        ids, t = ids[keep], t[keep]
        order = np.lexsort((ids, t))
        return ids[order], t[order]


def _pieces(tri: np.ndarray, owner: np.ndarray, h: float):
    """Chia đôi theo cạnh dài nhất đệ quy tam giác có hộp bao > 2h (chỉ để broadphase; số mảnh ~ chiều dài/h)."""
    while True:
        ext = (tri.max(axis=1) - tri.min(axis=1)).max(axis=1)
        big = ext > 2.0 * h
        if not np.any(big):
            return tri, owner
        t = tri[big]
        e = np.stack([np.linalg.norm(t[:, 1] - t[:, 0], axis=1), np.linalg.norm(t[:, 2] - t[:, 1], axis=1),
                      np.linalg.norm(t[:, 0] - t[:, 2], axis=1)], axis=1)
        k = e.argmax(axis=1)
        r = np.arange(len(t))
        # đỉnh đối diện cạnh dài nhất (k: cạnh i->i+1), đỉnh p,q của cạnh, o đối diện
        p_ = t[r, k]
        q_ = t[r, (k + 1) % 3]
        o_ = t[r, (k + 2) % 3]
        m = (p_ + q_) / 2
        kids = np.concatenate([np.stack([p_, m, o_], 1), np.stack([m, q_, o_], 1)])
        tri = np.concatenate([tri[~big], kids])
        owner = np.concatenate([owner[~big], np.tile(owner[big], 2)])


def _candidate_pairs(tri: np.ndarray, query: Optional[np.ndarray], pad: float = 0.) -> np.ndarray:
    n = tri.shape[0]
    ext = (tri.max(axis=1) - tri.min(axis=1)).max(axis=1)
    h = float(max(np.median(ext) * 2.0, 1e-6))
    # A few giant faces among tiny ones can force quadratic subdivision
    # in the grid. Use unsplit bounds when even one face exceeds the budget.
    if np.max(ext) / h > max(128, np.sqrt(n)) or pad > 0.25 * h:
        return _BoundsTree(tri)._pairs(query, pad)
    ptri, owner = _pieces(tri, np.arange(n, dtype=np.int64), h)
    coord_scale = float(np.max(np.abs(ptri))) if len(ptri) else 1.0
    grid_pad = max(float(pad), 4.0 * float(np.finfo(np.float64).eps) * max(coord_scale, 1.0))
    if grid_pad > 0.25 * h:
        return _BoundsTree(tri)._pairs(query, pad)
    lo = ptri.min(axis=1) - grid_pad
    hi = ptri.max(axis=1) + grid_pad
    org = lo.min(axis=0)
    i0 = np.floor((lo - org) / h).astype(np.int64)
    i1 = np.floor((hi - org) / h).astype(np.int64)
    dim = (i1.max(axis=0) + 2).astype(np.int64)
    cnt = i1 - i0 + 1
    nc = cnt.prod(axis=1)
    # mảnh vẫn bao > MAX_CELLS ô (hiếm): giới hạn bằng cách nới h là không cần vì đã chia nhỏ
    tot = int(nc.sum())
    pid = np.repeat(np.arange(len(ptri), dtype=np.int64), nc)
    start = np.cumsum(nc) - nc
    loc = np.arange(tot, dtype=np.int64) - np.repeat(start, nc)
    cx = cnt[pid, 0]
    cy = cnt[pid, 1]
    ix = i0[pid, 0] + loc % cx
    iy = i0[pid, 1] + (loc // cx) % cy
    iz = i0[pid, 2] + loc // (cx * cy)
    key = (ix * dim[1] + iy) * dim[2] + iz
    own = owner[pid]
    if query is not None:   # chỉ giữ ô có ít nhất một mảnh của mặt truy vấn
        qm = np.zeros(n, dtype=bool)
        qm[query] = True
        keep_cells = np.unique(key[qm[own]])
        sel = np.isin(key, keep_cells)
        key, own = key[sel], own[sel]
    order = np.lexsort((own, key))
    key, own = key[order], own[order]
    # bỏ trùng (cell, tam giác)
    keep = np.ones(len(key), dtype=bool)
    keep[1:] = (key[1:] != key[:-1]) | (own[1:] != own[:-1])
    key, own = key[keep], own[keep]
    brk = np.flatnonzero(np.r_[True, key[1:] != key[:-1], True])
    sizes = np.diff(brk)
    pairs = []
    qmask = None
    if query is not None:
        qmask = np.zeros(n, dtype=bool)
        qmask[query] = True
    for s in np.unique(sizes):
        if s < 2:
            continue
        st = brk[:-1][sizes == s]
        # nhóm ô có đúng s tam giác: ma trận (g, s)
        for chunk in np.array_split(st, max(1, int(len(st) * s * s // 4_000_000) + 1)):
            m = own[chunk[:, None] + np.arange(s)[None, :]]
            ii, jj = np.triu_indices(s, 1)
            a, b = m[:, ii].ravel(), m[:, jj].ravel()
            if qmask is not None:
                k = qmask[a] | qmask[b]
                a, b = a[k], b[k]
            pairs.append(np.stack([np.minimum(a, b), np.maximum(a, b)], axis=1))
    if not pairs:
        return np.zeros((0, 2), dtype=np.int64)
    p = np.concatenate(pairs)
    p = np.unique(p[:, 0] * n + p[:, 1])
    return np.stack([p // n, p % n], axis=1)


def _candidate_pairs_vtk(v: np.ndarray, f: np.ndarray, query: Optional[np.ndarray], pad: float) -> np.ndarray:
    """Cặp (a<b) có hộp bao giao nhau (đệm ``pad``), ít nhất một mặt trong ``query`` (None = mọi mặt), bằng VTK C++."""
    from vtkmodules.util import numpy_support as ns
    from vtkmodules.vtkCommonCore import vtkIdList, vtkPoints
    from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData, vtkStaticCellLocator
    n = f.shape[0]
    poly = vtkPolyData()
    pts = vtkPoints()
    pts.SetData(ns.numpy_to_vtk(np.ascontiguousarray(v, dtype=np.float64), deep=True))
    poly.SetPoints(pts)
    conn = np.hstack([np.full((n, 1), 3, dtype=np.int64), f]).ravel()
    ca = vtkCellArray()
    ca.ImportLegacyFormat(ns.numpy_to_vtkIdTypeArray(conn, deep=True))
    poly.SetPolys(ca)
    loc = vtkStaticCellLocator()
    loc.SetDataSet(poly)
    loc.AutomaticOn()
    loc.SetNumberOfCellsPerNode(8)
    loc.BuildLocator()
    tri = v[f]
    lo = (tri.min(axis=1) - pad)
    hi = (tri.max(axis=1) + pad)
    qs = np.arange(n, dtype=np.int64) if query is None else np.unique(query)
    ids = vtkIdList()
    boxes = np.column_stack([lo[qs, 0], hi[qs, 0], lo[qs, 1], hi[qs, 1], lo[qs, 2], hi[qs, 2]]).tolist()
    find = loc.FindCellsWithinBounds
    get = ids.GetId
    out_a, out_b = [], []
    for k, i in enumerate(qs.tolist()):
        find(boxes[k], ids)
        m = ids.GetNumberOfIds()
        if m <= 1:
            continue
        js = [get(t) for t in range(m)]
        for j in js:
            if j != i:
                out_a.append(i)
                out_b.append(j)
    if not out_a:
        return np.zeros((0, 2), dtype=np.int64)
    a = np.asarray(out_a, dtype=np.int64)
    b = np.asarray(out_b, dtype=np.int64)
    key = np.unique(np.minimum(a, b) * n + np.maximum(a, b))
    return np.stack([key // n, key % n], axis=1)


def _exact_tri_tri_pair(t1: np.ndarray, t2: np.ndarray) -> Tuple[bool, bool]:
    """Exact rational triangle-triangle predicate (transverse_hit, coplanar) on binary float64 inputs."""
    from fractions import Fraction

    a0 = (Fraction(float(t1[0, 0])), Fraction(float(t1[0, 1])), Fraction(float(t1[0, 2])))
    a1 = (Fraction(float(t1[1, 0])), Fraction(float(t1[1, 1])), Fraction(float(t1[1, 2])))
    a2 = (Fraction(float(t1[2, 0])), Fraction(float(t1[2, 1])), Fraction(float(t1[2, 2])))
    b0 = (Fraction(float(t2[0, 0])), Fraction(float(t2[0, 1])), Fraction(float(t2[0, 2])))
    b1 = (Fraction(float(t2[1, 0])), Fraction(float(t2[1, 1])), Fraction(float(t2[1, 2])))
    b2 = (Fraction(float(t2[2, 0])), Fraction(float(t2[2, 1])), Fraction(float(t2[2, 2])))

    def sub(p, q):
        return (p[0] - q[0], p[1] - q[1], p[2] - q[2])

    def cross(u, v):
        return (
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        )

    def dot(u, v):
        return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]

    n1 = cross(sub(a1, a0), sub(a2, a0))
    if not (n1[0] or n1[1] or n1[2]):
        return False, False
    n2 = cross(sub(b1, b0), sub(b2, b0))
    if not (n2[0] or n2[1] or n2[2]):
        return False, False

    o2 = (dot(n1, sub(b0, a0)), dot(n1, sub(b1, a0)), dot(n1, sub(b2, a0)))
    if (o2[0] > 0 and o2[1] > 0 and o2[2] > 0) or (o2[0] < 0 and o2[1] < 0 and o2[2] < 0):
        return False, False
    if o2[0] == 0 and o2[1] == 0 and o2[2] == 0:
        return False, True

    o1 = (dot(n2, sub(a0, b0)), dot(n2, sub(a1, b0)), dot(n2, sub(a2, b0)))
    if (o1[0] > 0 and o1[1] > 0 and o1[2] > 0) or (o1[0] < 0 and o1[1] < 0 and o1[2] < 0):
        return False, False
    if o1[0] == 0 and o1[1] == 0 and o1[2] == 0:
        return False, True

    if (o2[0] >= 0 and o2[1] >= 0 and o2[2] >= 0) or (o2[0] <= 0 and o2[1] <= 0 and o2[2] <= 0):
        if (o2[0] == 0) + (o2[1] == 0) + (o2[2] == 0) == 1:
            return False, False
    if (o1[0] >= 0 and o1[1] >= 0 and o1[2] >= 0) or (o1[0] <= 0 and o1[1] <= 0 and o1[2] <= 0):
        if (o1[0] == 0) + (o1[1] == 0) + (o1[2] == 0) == 1:
            return False, False

    D = cross(n1, n2)
    ax = 0
    best_d = abs(D[0])
    if abs(D[1]) > best_d:
        ax, best_d = 1, abs(D[1])
    if abs(D[2]) > best_d:
        ax = 2

    def exact_interval(pts, o):
        vals = []
        for i in range(3):
            if o[i] == 0:
                vals.append(pts[i][ax])
            j = (i + 1) % 3
            if (o[i] > 0 and o[j] < 0) or (o[i] < 0 and o[j] > 0):
                oi, oj = o[i], o[j]
                pi, pj = pts[i][ax], pts[j][ax]
                vals.append(pi + (pj - pi) * oi / (oi - oj))
        return min(vals), max(vals)

    lo1, hi1 = exact_interval((a0, a1, a2), o1)
    lo2, hi2 = exact_interval((b0, b1, b2), o2)
    return (lo1 if lo1 > lo2 else lo2) < (hi1 if hi1 < hi2 else hi2), False


def _exact_coplanar_overlap_pair(t1: np.ndarray, t2: np.ndarray) -> bool:
    """Exact rational positive-area 2D overlap test for genuinely coplanar non-degenerate triangles."""
    from fractions import Fraction

    a = tuple((Fraction(float(r[0])), Fraction(float(r[1])), Fraction(float(r[2]))) for r in t1)
    b = tuple((Fraction(float(r[0])), Fraction(float(r[1])), Fraction(float(r[2]))) for r in t2)
    u = (a[1][0] - a[0][0], a[1][1] - a[0][1], a[1][2] - a[0][2])
    v = (a[2][0] - a[0][0], a[2][1] - a[0][1], a[2][2] - a[0][2])
    n = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])
    if not (n[0] or n[1] or n[2]):
        return False
    drop = 0
    best = abs(n[0])
    if abs(n[1]) > best:
        drop, best = 1, abs(n[1])
    if abs(n[2]) > best:
        drop = 2
    ax0, ax1 = (drop + 1) % 3, (drop + 2) % 3
    a2 = tuple((p[ax0], p[ax1]) for p in a)
    b2 = tuple((p[ax0], p[ax1]) for p in b)

    def orient2d(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    for tri, other in ((a2, b2), (b2, a2)):
        area2 = orient2d(tri[0], tri[1], tri[2])
        if area2 == 0:
            return False
        sgn = 1 if area2 > 0 else -1
        for i in range(3):
            p, q = tri[i], tri[(i + 1) % 3]
            if not any(orient2d(p, q, w) * sgn > 0 for w in other):
                return False
    return True


def _tri_tri(t1: np.ndarray, t2: np.ndarray, eps: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    """Filtered Möller predicate with exact rational orient3d/interval fallback: trả (cắt, đồng phẳng)."""
    _ = eps  # eps pads broad-phase AABBs only; narrow-phase predicates resolve exact binary geometry.
    m = len(t1)
    if m == 0:
        return np.zeros(0, dtype=bool), np.zeros(0, dtype=bool)
    eps64 = float(np.finfo(np.float64).eps)
    tiny64 = float(np.finfo(np.float64).tiny)
    hit = np.zeros(m, dtype=bool)
    cop = np.zeros(m, dtype=bool)
    with np.errstate(over="ignore", invalid="ignore"):
        a0, a1, a2 = t1[:, 0], t1[:, 1], t1[:, 2]
        b0, b1, b2 = t2[:, 0], t2[:, 1], t2[:, 2]
        u1, v1 = a1 - a0, a2 - a0
        u2, v2 = b1 - b0, b2 - b0
        n1 = np.cross(u1, v1)
        n2 = np.cross(u2, v2)
        um1, vm1 = np.abs(u1).max(axis=1), np.abs(v1).max(axis=1)
        um2, vm2 = np.abs(u2).max(axis=1), np.abs(v2).max(axis=1)
        n1_max = np.abs(n1).max(axis=1)
        n2_max = np.abs(n2).max(axis=1)
        n1_bnd = 16.0 * eps64 * um1 * vm1 + 16.0 * tiny64
        n2_bnd = 16.0 * eps64 * um2 * vm2 + 16.0 * tiny64
        degen_certain = (um1 == 0.0) | (vm1 == 0.0) | (um2 == 0.0) | (vm2 == 0.0)
        normal_unc = (~degen_certain) & (
            (n1_max <= n1_bnd) | (n2_max <= n2_bnd)
            | ~np.isfinite(n1_max) | ~np.isfinite(n2_max)
            | ~np.isfinite(n1_bnd) | ~np.isfinite(n2_bnd)
        )

        w2 = t2 - a0[:, None, :]
        w1 = t1 - b0[:, None, :]
        o2 = np.einsum("mj,mkj->mk", n1, w2)
        o1 = np.einsum("mj,mkj->mk", n2, w1)
        eq2 = (t2[:, :, None, :] == t1[:, None, :, :]).all(axis=3).any(axis=2)
        eq1 = (t1[:, :, None, :] == t2[:, None, :, :]).all(axis=3).any(axis=2)
        wm2 = np.abs(w2).max(axis=2)
        wm1 = np.abs(w1).max(axis=2)
        ob2 = 64.0 * eps64 * (um1 * vm1)[:, None] * wm2 + 16.0 * tiny64 * np.maximum(wm2, 1.0)
        ob1 = 64.0 * eps64 * (um2 * vm2)[:, None] * wm1 + 16.0 * tiny64 * np.maximum(wm1, 1.0)
        o2 = np.where(eq2, 0.0, o2)
        o1 = np.where(eq1, 0.0, o1)
        unc2 = (~eq2) & ((np.abs(o2) <= ob2) | ~np.isfinite(o2) | ~np.isfinite(ob2))
        unc1 = (~eq1) & ((np.abs(o1) <= ob1) | ~np.isfinite(o1) | ~np.isfinite(ob1))
        s2 = np.where(eq2 | unc2, 0, np.where(o2 > ob2, 1, np.where(o2 < -ob2, -1, 0)))
        s1 = np.where(eq1 | unc1, 0, np.where(o1 > ob1, 1, np.where(o1 < -ob1, -1, 0)))

        all_same_axis = (
            (t1 == a0[:, None, :]).all(axis=1) & (t2 == a0[:, None, :]).all(axis=1)
        ).any(axis=1)
        cop_certain = (~degen_certain) & (~normal_unc) & (
            all_same_axis | eq2.all(axis=1) | eq1.all(axis=1)
        )
        cop[cop_certain] = True

        sep2 = (s2 > 0).all(axis=1) | (s2 < 0).all(axis=1)
        sep1 = (s1 > 0).all(axis=1) | (s1 < 0).all(axis=1)
        certain2 = ~unc2.any(axis=1)
        certain1 = ~unc1.any(axis=1)
        one2 = certain2 & ((s2 >= 0).all(axis=1) | (s2 <= 0).all(axis=1)) & ((s2 == 0).sum(axis=1) == 1)
        one1 = certain1 & ((s1 >= 0).all(axis=1) | (s1 <= 0).all(axis=1)) & ((s1 == 0).sum(axis=1) == 1)
        resolved = degen_certain | cop_certain | ((~normal_unc) & (sep2 | sep1 | one2 | one1))

        rem = ~resolved
        need_exact = rem & (normal_unc | ~certain2 | ~certain1)
        cand_idx = np.flatnonzero(rem & ~need_exact)
        if cand_idx.size:
            tc1, tc2 = t1[cand_idx], t2[cand_idx]
            bl1, bh1 = tc1.min(axis=1), tc1.max(axis=1)
            bl2, bh2 = tc2.min(axis=1), tc2.max(axis=1)
            aabb_ok = (bl1 <= bh2).all(axis=1) & (bl2 <= bh1).all(axis=1)
            sub = cand_idx[aabb_ok]
            if sub.size:
                D = np.cross(n1[sub], n2[sub])
                ax = np.abs(D).argmax(axis=1)
                d_max = np.abs(D[np.arange(len(sub)), ax])
                d_bnd = 128.0 * eps64 * (um1[sub] * vm1[sub]) * (um2[sub] * vm2[sub]) + 16.0 * tiny64
                d_unc = (d_max <= d_bnd) | ~np.isfinite(d_max) | ~np.isfinite(d_bnd)
                if d_unc.any():
                    need_exact[sub[d_unc]] = True
                ok_d = ~d_unc
                if ok_d.any():
                    ss = sub[ok_d]
                    ax_s = ax[ok_d]
                    rr = np.arange(len(ss))

                    def interval_bounds(t_arr, o_arr, ob_arr, s_arr):
                        p = t_arr[rr[:, None], np.arange(3)[None, :], ax_s[:, None]]
                        lo_min_list, lo_max_list, hi_min_list, hi_max_list = [], [], [], []
                        for i in range(3):
                            j = (i + 1) % 3
                            on_plane = s_arr[:, i] == 0
                            cross = (s_arr[:, i] * s_arr[:, j]) < 0
                            oi, oj = o_arr[:, i], o_arr[:, j]
                            obi, obj = ob_arr[:, i], ob_arr[:, j]
                            den = np.where(cross, oi - oj, 1.0)
                            den_min = np.where(cross, (np.abs(oi) - obi) + (np.abs(oj) - obj), 1.0)
                            safe_den = cross & (den_min > 0.0) & np.isfinite(den) & np.isfinite(den_min)
                            tt = np.where(safe_den, oi / np.where(safe_den, den, 1.0), 0.0)
                            dt = np.where(safe_den, (obi + obj) / np.where(safe_den, den_min, 1.0) + 4.0 * eps64, 0.0)
                            pi, pj = p[:, i], p[:, j]
                            pt_c = pi + (pj - pi) * tt
                            err_c = np.where(safe_den, np.abs(pj - pi) * dt + 8.0 * eps64 * (np.abs(pi) + np.abs(pj)), np.inf)

                            lo_min_list.append(np.where(on_plane, pi, np.inf))
                            lo_max_list.append(np.where(on_plane, pi, np.inf))
                            hi_min_list.append(np.where(on_plane, pi, -np.inf))
                            hi_max_list.append(np.where(on_plane, pi, -np.inf))

                            lo_min_list.append(np.where(cross, pt_c - err_c, np.inf))
                            lo_max_list.append(np.where(cross, pt_c + err_c, np.inf))
                            hi_min_list.append(np.where(cross, pt_c - err_c, -np.inf))
                            hi_max_list.append(np.where(cross, pt_c + err_c, -np.inf))

                        return (
                            np.min(np.stack(lo_min_list, axis=1), axis=1),
                            np.min(np.stack(lo_max_list, axis=1), axis=1),
                            np.max(np.stack(hi_min_list, axis=1), axis=1),
                            np.max(np.stack(hi_max_list, axis=1), axis=1),
                        )

                    lo1_min, lo1_max, hi1_min, hi1_max = interval_bounds(t1[ss], o1[ss], ob1[ss], s1[ss])
                    lo2_min, lo2_max, hi2_min, hi2_max = interval_bounds(t2[ss], o2[ss], ob2[ss], s2[ss])
                    finite_ok = (
                        np.isfinite(lo1_min) & np.isfinite(lo1_max) & np.isfinite(hi1_min) & np.isfinite(hi1_max)
                        & np.isfinite(lo2_min) & np.isfinite(lo2_max) & np.isfinite(hi2_min) & np.isfinite(hi2_max)
                    )
                    def_hit = finite_ok & (np.maximum(lo1_max, lo2_max) < np.minimum(hi1_min, hi2_min))
                    def_miss = finite_ok & (np.maximum(lo1_min, lo2_min) >= np.minimum(hi1_max, hi2_max))
                    int_unc = ~(def_hit | def_miss)
                    hit[ss[def_hit]] = True
                    if int_unc.any():
                        need_exact[ss[int_unc]] = True

    for idx in np.flatnonzero(need_exact).tolist():
        h_ex, c_ex = _exact_tri_tri_pair(t1[idx], t2[idx])
        hit[idx] = h_ex
        cop[idx] = c_ex

    return hit, cop


def _coplanar_overlap(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Strict positive-area overlap via filtered six separating axes with exact rational fallback."""
    m = len(a)
    if m == 0:
        return np.zeros(0, dtype=bool)
    eps64 = float(np.finfo(np.float64).eps)
    tiny64 = float(np.finfo(np.float64).tiny)
    with np.errstate(over="ignore", invalid="ignore"):
        u = a[:, 1] - a[:, 0]
        v = a[:, 2] - a[:, 0]
        normal = np.cross(u, v)
        um = np.abs(u).max(axis=1)
        vm = np.abs(v).max(axis=1)
        drop = np.abs(normal).argmax(axis=1)
        n_max = np.abs(normal[np.arange(m), drop])
        n_bnd = 16.0 * eps64 * um * vm + 16.0 * tiny64
        proj_unc = (n_max <= n_bnd) | ~np.isfinite(n_max) | ~np.isfinite(n_bnd)
        axes = (drop[:, None, None] + np.array([1, 2])) % 3
        a2 = np.take_along_axis(a, axes, axis=2)
        b2 = np.take_along_axis(b, axes, axis=2)
        def_sep = np.zeros(m, dtype=bool)
        unc = proj_unc.copy()
        for tri, other in ((a2, b2), (b2, a2)):
            e01 = tri[:, 1] - tri[:, 0]
            e02 = tri[:, 2] - tri[:, 0]
            area2 = e01[:, 0] * e02[:, 1] - e01[:, 1] * e02[:, 0]
            area_bnd = 16.0 * eps64 * np.abs(e01).max(axis=1) * np.abs(e02).max(axis=1) + 16.0 * tiny64
            tri_unc = (np.abs(area2) <= area_bnd) | ~np.isfinite(area2) | ~np.isfinite(area_bnd)
            unc |= tri_unc
            sgn = np.where(tri_unc, 0.0, np.where(area2 > area_bnd, 1.0, np.where(area2 < -area_bnd, -1.0, 0.0)))
            valid = (~proj_unc) & (~tri_unc) & (sgn != 0.0)
            for i in range(3):
                start = tri[:, i]
                end = tri[:, (i + 1) % 3]
                edge = end - start
                delta = other - start[:, None, :]
                on_end = (other == start[:, None, :]).all(axis=2) | (other == end[:, None, :]).all(axis=2)
                side = edge[:, None, 0] * delta[:, :, 1] - edge[:, None, 1] * delta[:, :, 0]
                side = np.where(on_end, 0.0, side)
                em = np.abs(edge).max(axis=1)[:, None]
                dm = np.abs(delta).max(axis=2)
                tol = 16.0 * eps64 * em * dm + 16.0 * tiny64
                val = side * sgn[:, None]
                finite_v = np.isfinite(val) & np.isfinite(tol)
                def_in = (~on_end) & finite_v & (val > tol)
                def_out = on_end | (finite_v & (val < -tol))
                edge_sep = valid & def_out.all(axis=1)
                edge_not_sep = valid & def_in.any(axis=1)
                def_sep |= edge_sep
                unc |= (~edge_sep) & (~edge_not_sep)
        overlap = ~def_sep
        need_exact = unc & (~def_sep)
    for idx in np.flatnonzero(need_exact).tolist():
        overlap[idx] = _exact_coplanar_overlap_pair(a[idx], b[idx])
    return overlap


# Rigid motion rounds every coordinate by a few ulps. An ideally coplanar
# shared-simplex fold then becomes a hair-thin wedge whose tips sit on one
# side of the other plane, so exact orient3d alone sees only the shared
# vertex/edge and misses the overlap (AUDIT-V208R probes; ratio <= 0.34 on
# rotated folds vs >= 1e9 for 5e-5 mm off-plane tips). Tips within this many
# first-order one-ulp sensitivities count as coplanar for the 2D overlap test.
# Wave19-Geom P1-1: the same rounding also lifts a coplanar overlap between
# faces that share NO vertex (zero-thickness double sheet / face-to-face
# self-contact) off exact coplanarity, so the fallback covers shared == 0 too.
_SHARED_COPLANAR_ULPS = 4.0


def _exact_tip_near_plane(tri: np.ndarray, tip: np.ndarray, ulp: float) -> bool:
    """Exact-rational ``|det| <= _SHARED_COPLANAR_ULPS * sens`` for one tip (no rounding at all).

    ``det = (e1 x e2) . rel`` and ``sens = (|n|_1 + |e2 x rel|_1 + |rel x e1|_1) * ulp`` are
    evaluated over ``Fraction`` of the exact float coordinates. A zero exact normal has no plane
    (returns False), same as the float fast path.
    """
    from fractions import Fraction

    a = [Fraction(float(x)) for x in tri[0]]
    e1 = [Fraction(float(x)) - a[i] for i, x in enumerate(tri[1])]
    e2 = [Fraction(float(x)) - a[i] for i, x in enumerate(tri[2])]
    rel = [Fraction(float(x)) - a[i] for i, x in enumerate(tip)]

    def cross(u, w):
        return [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]]

    n = cross(e1, e2)
    if not any(n):
        return False
    det = n[0] * rel[0] + n[1] * rel[1] + n[2] * rel[2]
    sens = (sum(abs(x) for x in n) + sum(abs(x) for x in cross(e2, rel))
            + sum(abs(x) for x in cross(rel, e1))) * Fraction(float(ulp))
    return abs(det) <= Fraction(_SHARED_COPLANAR_ULPS) * sens


def _near_coplanar_shared(t1: np.ndarray, t2: np.ndarray, fa: np.ndarray, fb: np.ndarray) -> np.ndarray:
    """Pairs whose non-shared tips lie within input precision of the other face plane.

    Covers both shared-simplex folds (shared vertex/edge) and disjoint-vertex
    pairs (every one of the six tips must be near the other plane). Only selects
    pairs for the strict positive-area 2D overlap test; it never reports a hit by
    itself, so a clean flat fan, flat edge neighbour or separated sheet stays clean.
    Tips are tested one at a time on the shrinking survivor set (same verdict as
    testing all six, but most broad-phase pairs are rejected by the first tip).

    Wave19-Geom R2 (P1-1): ``n`` and ``det`` are float64 expressions that cancel
    catastrophically on rotated slivers (error ~ eps*L^3 vs a 1-ulp sensitivity
    ~ ulp*L*h). Like ``_tri_tri``/``_coplanar_overlap`` the verdict is filtered:
    a rigorous float error bound decides clear accept/reject vectorised, and only
    pairs inside the uncertain band (or with an uncertain normal) are re-decided
    with exact ``Fraction`` arithmetic - ~0 pairs on ordinary meshes.
    """
    m = len(t1)
    near = np.zeros(m, dtype=bool)
    if m == 0:
        return near
    eps64 = float(np.finfo(np.float64).eps)
    tiny64 = float(np.finfo(np.float64).tiny)
    match = fa[:, :, None] == fb[:, None, :]
    shared_a = match.any(axis=2)
    shared_b = match.any(axis=1)
    with np.errstate(over="ignore", invalid="ignore"):
        scale = np.maximum(np.abs(t1).max(axis=(1, 2)), np.abs(t2).max(axis=(1, 2)))
        idx = np.flatnonzero(np.isfinite(scale))
        for side in (0, 1):
            if not idx.size:
                break
            tri_all, other_all, osh_all = (t1, t2, shared_b) if side == 0 else (t2, t1, shared_a)
            tri = tri_all[idx]
            e1 = tri[:, 1] - tri[:, 0]
            e2 = tri[:, 2] - tri[:, 0]
            n = np.cross(e1, e2)
            n_l1 = np.abs(n).sum(axis=1)
            e1m = np.abs(e1).max(axis=1)
            e2m = np.abs(e2).max(axis=1)
            n_bnd = 16.0 * eps64 * e1m * e2m + 16.0 * tiny64
            # exactly degenerate (an edge is exactly zero) -> exact normal is zero -> no plane
            keep = (e1m > 0.0) & (e2m > 0.0)
            # float normal not distinguishable from rounding noise (or non-finite): exact decides
            n_unc = ~(n_l1 > 3.0 * n_bnd) | ~np.isfinite(n_l1) | ~np.isfinite(n_bnd)
            ulp_all = np.spacing(scale[idx])
            for k in range(3):
                sub = np.flatnonzero(keep)
                if not sub.size:
                    break
                rows = idx[sub]
                osh = osh_all[rows, k]
                chk = sub[~osh]
                if not chk.size:
                    continue
                rows = idx[chk]
                t0 = tri[chk, 0]
                rel = other_all[rows, k] - t0
                nn = n[chk]
                det = np.einsum("ij,ij->i", nn, rel)
                c2 = np.cross(e2[chk], rel)
                c3 = np.cross(rel, e1[chk])
                ulp = ulp_all[chk]
                sens = (n_l1[chk] + np.abs(c2).sum(axis=1) + np.abs(c3).sum(axis=1)) * ulp
                wm = np.abs(rel).max(axis=1)
                um, vm = e1m[chk], e2m[chk]
                det_err = 64.0 * eps64 * (um * vm) * wm + 16.0 * tiny64 * np.maximum(wm, 1.0)
                c2_bnd = 16.0 * eps64 * vm * wm + 16.0 * tiny64
                c3_bnd = 16.0 * eps64 * wm * um + 16.0 * tiny64
                sens_err = (3.0 * (n_bnd[chk] + c2_bnd + c3_bnd)) * ulp + 8.0 * eps64 * sens + 16.0 * tiny64
                ad = np.abs(det)
                lim_hi = _SHARED_COPLANAR_ULPS * (sens + sens_err)
                lim_lo = _SHARED_COPLANAR_ULPS * (sens - sens_err)
                finite = np.isfinite(det) & np.isfinite(sens) & np.isfinite(det_err) & np.isfinite(sens_err)
                clear_rej = finite & ~n_unc[chk] & (ad - det_err > lim_hi)
                clear_acc = finite & ~n_unc[chk] & (ad + det_err <= lim_lo)
                tip_ok = clear_acc.copy()
                for j in np.flatnonzero(~clear_rej & ~clear_acc).tolist():
                    tip_ok[j] = _exact_tip_near_plane(tri[chk[j]], other_all[rows[j], k], float(ulp[j]))
                keep[chk[~tip_ok]] = False
            idx = idx[keep]
        near[idx] = True
    return near


def self_intersections(v: np.ndarray, f: np.ndarray, *, query: Optional[np.ndarray] = None,
                       eps: Optional[float] = None, return_pairs: bool = False, backend: str = "auto",
                       check_patch: bool = False):
    """Số cặp tam giác không kề nhau cắt nhau (``query`` = chỉ số mặt; chỉ xét cặp có ít nhất 1 mặt trong đó).

    Trả ``(n_hits, n_coplanar_overlaps_candidate)`` hoặc thêm mảng cặp khi ``return_pairs``. ``backend``: ``"auto"`` (VTK C++
    nếu có VÀ ``query`` chỉ là phần nhỏ (<= 25 %) của lưới; quét toàn lưới dùng lưới băm NumPy vì nhanh hơn - đo A11-18),
    ``"vtk"``, ``"numpy"``, ``"bvh"``. Với ``check_patch=True``, kiểm cả cặp chung đỉnh và tính cả
    chồng đồng phẳng có diện tích dương. Cạnh chung đơn thuần không phải tự giao."""
    # _tri_tri masks zero normals, including faces collapsed by STL float32
    # rounding. Keep the original face IDs for query and return_pairs.
    v, f, tri = _triangles(v, f, allow_degenerate=True)
    if eps is None:
        eps = 1e-9 * float(max((v.max(axis=0) - v.min(axis=0)).max(), 1.0))
    if not isinstance(eps, (float, int, np.floating, np.integer)) or isinstance(eps, bool) or not np.isfinite(eps) or eps < 0:
        raise ValueError("eps phải hữu hạn và không âm")
    q = None if query is None else np.asarray(query)
    if q is not None:
        if q.ndim != 1 or (q.size and (q.dtype.kind not in "iu" or q.min() < 0 or q.max() >= len(f))):
            raise ValueError("query phải là dãy chỉ số mặt hợp lệ")
        q = q.astype(np.int64, copy=False)
    use_vtk = resolve_backend(backend) == "vtk"
    if not len(f):
        return (0, 0, np.empty((0, 2), dtype=np.int64)) if return_pairs else (0, 0)
    if backend == "auto" and use_vtk and (q is None or len(q) > 0.25 * len(f)):
        use_vtk = False        # đo thật (A11-18): vòng Python theo từng mặt chỉ có lợi khi truy vấn là phần nhỏ của lưới
    if backend == "auto" and use_vtk and q is not None and len(q) > 0:
        # A11-20: nắp phẳng cắt tai sinh tam giác dài mảnh (hộp bao khổng lồ): VTK ``FindCellsWithinBounds`` trả hàng chục triệu ứng viên giả
        # (đo ca thật: 184 s so với 1,8 s lưới băm NumPy, cùng kết quả). Truy vấn có mặt dài hơn 8 lần cạnh trung vị của lưới -> NumPy.
        step = max(1, len(f) // 20000)
        smp = tri[::step]
        med = float(np.median(np.linalg.norm(smp - smp[:, [1, 2, 0]], axis=2)))
        qe = np.linalg.norm(tri[q] - tri[q][:, [1, 2, 0]], axis=2).max(axis=1)
        if med > 0.0 and float(np.quantile(qe, 0.99)) > 8.0 * med:
            use_vtk = False
    if backend == "bvh":
        pairs = _BoundsTree(tri)._pairs(q, eps)
    elif use_vtk:
        pairs = _candidate_pairs_vtk(v, f, q, eps)
    else:
        pairs = _candidate_pairs(tri, q, eps)
    if len(pairs) and not check_patch:
        fa, fb = f[pairs[:, 0]], f[pairs[:, 1]]
        share = (fa[:, :, None] == fb[:, None, :]).any(axis=(1, 2))
        pairs = pairs[~share]
    if len(pairs):
        # A11-21: loại sớm cặp có hộp bao rời nhau (đệm eps): ``_tri_tri`` cũng loại các cặp này ở bước cuối (không cắt, không đồng phẳng được tính),
        # nên kết quả không đổi; nhưng lưới băm với tam giác dài mảnh sinh hàng triệu ứng viên giả (đo: 6 triệu cặp -> ~10 s Möller).
        tlo, thi = tri.min(axis=1), tri.max(axis=1)
        keep = np.zeros(len(pairs), dtype=bool)
        for s in range(0, len(pairs), 2_000_000):
            pp = pairs[s:s + 2_000_000]
            keep[s:s + 2_000_000] = (tlo[pp[:, 0]] <= thi[pp[:, 1]] + eps).all(axis=1) & (tlo[pp[:, 1]] <= thi[pp[:, 0]] + eps).all(axis=1)
        pairs = pairs[keep]
    hits, cops = [], 0
    for s in range(0, len(pairs), 500_000):
        pp = pairs[s:s + 500_000]
        h, c = _tri_tri(tri[pp[:, 0]], tri[pp[:, 1]], eps)
        if check_patch:
            fa, fb = f[pp[:, 0]], f[pp[:, 1]]
            shared = (fa[:, :, None] == fb[:, None, :]).sum(axis=(1, 2))
            h &= shared < 2  # planes intersect only on the shared edge
            if c.any():
                h[c] = _coplanar_overlap(tri[pp[c, 0]], tri[pp[c, 1]])
            # Fail closed on coplanar overlaps that rigid rounding lifted off exact
            # coplanarity: shared-simplex folds (shared 1..2) AND disjoint-vertex
            # double sheets / face-to-face contact (shared == 0, Wave19-Geom P1-1).
            cand = np.flatnonzero((shared < 3) & ~h & ~c)
            if cand.size:
                near = _near_coplanar_shared(tri[pp[cand, 0]], tri[pp[cand, 1]], fa[cand], fb[cand])
                sel = cand[near]
                if sel.size:
                    h[sel] = _coplanar_overlap(tri[pp[sel, 0]], tri[pp[sel, 1]])
        hits.append(pp[h])
        cops += int(c.sum())
    hp = np.concatenate(hits) if hits else np.zeros((0, 2), dtype=np.int64)
    if return_pairs:
        return int(len(hp)), cops, hp
    return int(len(hp)), cops
