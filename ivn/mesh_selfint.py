"""Giao tia và tự cắt lưới tam giác trong CBCT_LPS (mm).

``TriangleBVH`` dùng hộp bao phân cấp cho đường thẳng, tia và đoạn. Để tìm cặp mặt,
``self_intersections`` dùng lưới băm NumPy, BVH hoặc vtkStaticCellLocator, sau đó
kiểm tam giác-tam giác theo Möller (1997). Lưới băm chia đôi tam giác dài nên có
thể loại thêm ứng viên đồng phẳng có hộp bao gốc giao nhau. Số ứng viên là chỉ
báo hiệu năng. Dùng ``check_patch`` để kiểm chồng có diện tích trên mặt vá.
"""
from __future__ import annotations

import logging
import os
from typing import Dict, Optional, Set, Tuple

import numpy as np

MAX_CELLS_PER_PIECE = 64
BACKENDS = ("auto", "cpp", "vtk", "numpy", "bvh")
_LOG = logging.getLogger("ivn.mesh_selfint")
_NATIVE_DISABLE_VALUES = ("0", "false", "off")
_SELFINT_PROBE_CACHE: Dict[Tuple[Optional[str], Optional[str]], Tuple[bool, Optional[str]]] = {}
_LOGGED_SELFINT_BACKENDS: Set[str] = set()
_WARNED_SELFINT_DEFAULT_ERRORS: Set[Tuple[Optional[str], Optional[str]]] = set()


def _native_cpp_disabled() -> bool:
    return os.environ.get("IVN_USE_NATIVE_CPP", "").strip().lower() in _NATIVE_DISABLE_VALUES


def _probe_selfint_backend(*, strict: bool = False) -> Tuple[bool, Optional[str]]:
    """Return ``(available, explicit_lib_path)`` for the optional C++17 self-intersection kernel.

    - ``IVN_USE_NATIVE_CPP`` in ``{"0", "false", "off"}`` disables native unconditionally
      (or raises ``ValueError`` when ``strict=True`` via ``backend="cpp"``).
    - Non-empty ``IVN_SELFINT_LIB`` is an explicit override: missing, symlink, or corrupt
      targets always fail closed (never cached and never fall back, so cwd changes
      or in-place file replacement/removal are caught immediately).
    - When ``IVN_SELFINT_LIB`` is unset/empty and ``strict=False``, missing default binaries
      fall back cleanly to Python/VTK; corrupt/symlink default binaries warn once and fall back.
    """
    if _native_cpp_disabled():
        if strict:
            raise ValueError("backend='cpp' nhưng IVN_USE_NATIVE_CPP đang tắt")
        return False, None
    raw_use = os.environ.get("IVN_USE_NATIVE_CPP")
    env_path = os.environ.get("IVN_SELFINT_LIB")
    if env_path:
        from ivn import _selfint_native

        _selfint_native.load_selfint_library(lib_path=env_path)
        return True, env_path
    cache_key = (raw_use, env_path)
    if strict:
        from ivn import _selfint_native

        _selfint_native.load_selfint_library()
        result = (True, None)
        _SELFINT_PROBE_CACHE[cache_key] = result
        return result
    cached = _SELFINT_PROBE_CACHE.get(cache_key)
    if cached is not None:
        return cached
    from ivn import _selfint_native

    try:
        _selfint_native.load_selfint_library()
    except (_selfint_native.SelfIntUnavailableError, OSError) as exc:
        if "not found (searched:" not in str(exc) and cache_key not in _WARNED_SELFINT_DEFAULT_ERRORS:
            _WARNED_SELFINT_DEFAULT_ERRORS.add(cache_key)
            _LOG.warning("native ivn_selfint load failed at default path (%s); falling back to Python/VTK", exc)
        result = (False, None)
    else:
        result = (True, None)
    _SELFINT_PROBE_CACHE[cache_key] = result
    return result


def active_selfint_backend() -> str:
    """Return the active self-intersection backend for ``backend='auto'`` (``'cpp_selfint'``, ``'vtk'``, or ``'numpy'``)."""
    avail, _ = _probe_selfint_backend(strict=False)
    if avail:
        return "cpp_selfint"
    return "vtk" if vtk_available() else "numpy"


def _log_selfint_backend(backend: str) -> None:
    if backend not in _LOGGED_SELFINT_BACKENDS:
        _LOGGED_SELFINT_BACKENDS.add(backend)
        _LOG.debug("self-intersection backend: %s", backend)


def _run_native_selfint(
    v: np.ndarray,
    f: np.ndarray,
    eps: float,
    check_patch: bool,
    return_pairs: bool,
    lib_path: Optional[str],
    *,
    query: Optional[np.ndarray] = None,
    strict: bool,
):
    from ivn import _selfint_native

    def _invoke(max_w: int):
        if query is not None:
            q_arg = (
                np.empty((0,), dtype=np.int32)
                if query.size == 0
                else query
            )
            return _selfint_native.detect_self_intersections_subset(
                v,
                f,
                q_arg,
                eps=eps,
                check_patch=bool(check_patch),
                max_witnesses=max_w,
                n_threads=0,
                lib_path=lib_path,
            )
        return _selfint_native.detect_self_intersections(
            v,
            f,
            eps=eps,
            check_patch=bool(check_patch),
            max_witnesses=max_w,
            n_threads=0,
            lib_path=lib_path,
        )

    fn_label = "ivn_selfint_detect_subset" if query is not None else "ivn_selfint_detect"
    if query is not None and not _selfint_native.selfint_subset_available(lib_path=lib_path):
        if strict or lib_path is not None:
            raise _selfint_native.SelfIntUnavailableError(
                "Loaded library does not export 'ivn_selfint_detect_subset'"
            )
        warn_key = (os.environ.get("IVN_USE_NATIVE_CPP"), "subset_missing")
        if warn_key not in _WARNED_SELFINT_DEFAULT_ERRORS:
            _WARNED_SELFINT_DEFAULT_ERRORS.add(warn_key)
            _LOG.warning(
                "native ivn_selfint lacks ivn_selfint_detect_subset; falling back to Python/VTK for subset query"
            )
        return None

    if not return_pairs:
        res = _invoke(0)
        return int(res.n_hits), int(res.n_coplanar)

    cap = _selfint_native._MAX_WITNESSES_CAP
    init_w = min(256, cap)
    res = _invoke(init_w)
    if res.n_hits > res.witness_pairs.shape[0]:
        if res.n_hits <= cap:
            res = _invoke(int(res.n_hits))
            if res.witness_pairs.shape[0] != res.n_hits:
                raise RuntimeError(
                    f"{fn_label} returned truncated witnesses after retry: "
                    f"{res.witness_pairs.shape[0]} != {res.n_hits}"
                )
        elif strict:
            raise ValueError(
                f"backend='cpp': {res.n_hits} cặp tự cắt vượt giới hạn witness {cap}"
            )
        else:
            return None
    pairs_out = np.ascontiguousarray(res.witness_pairs, dtype=np.int64)
    return int(res.n_hits), int(res.n_coplanar), pairs_out


def vtk_available() -> bool:
    try:
        from vtkmodules.vtkCommonDataModel import vtkStaticCellLocator, vtkPolyData  # noqa: F401
    except Exception:  # noqa: BLE001 - thiếu gói/thư viện native
        return False
    return True


def resolve_backend(backend: str = "auto") -> str:
    """Backend thực dùng cho broadphase Python/VTK (``'auto'`` trả ``'vtk' | 'numpy'``; xem ``active_selfint_backend()`` cho C++17 native)."""
    if backend not in BACKENDS:
        raise ValueError("backend: một trong %s" % (BACKENDS,))
    if backend in ("numpy", "bvh"):
        return backend
    if backend == "cpp":
        _probe_selfint_backend(strict=True)
        return "cpp"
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


def _unique_sorted_int64(arr: np.ndarray) -> np.ndarray:
    """Sorted unique values of a 1D int64 array (bit-exact vs ``np.unique``, faster on NumPy 2.x)."""
    if arr.size <= 1:
        return np.ascontiguousarray(arr, dtype=np.int64)
    s = np.sort(arr, kind="quicksort")
    keep = np.empty(s.size, dtype=bool)
    keep[0] = True
    np.not_equal(s[1:], s[:-1], out=keep[1:])
    out = s[keep]
    return out if out.dtype == np.int64 else out.astype(np.int64, copy=False)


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
        keep_cells = _unique_sorted_int64(key[qm[own]])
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
    p = _unique_sorted_int64(p[:, 0] * n + p[:, 1])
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


_DD_SPLIT = 134217729.0  # 2**27 + 1 (Veltkamp-Dekker float64 split constant)
_DD_COMP_MIN = float(2.0 ** -400)
_DD_COMP_MAX = float(2.0 ** 400)
_DD_PROD_MIN = float(2.0 ** -800)
_DD_PROD_MAX = float(2.0 ** 800)
_I64_M16 = np.int64(0xFFFF)
_I64_ONE = np.int64(1)
_I64_16 = np.int64(16)
_I64_32 = np.int64(32)
_I64_48 = np.int64(48)
_I64_INF = np.int64(10 ** 9)


def _vec_to_exact_i64(
    vec_h: np.ndarray, vec_l: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scale exact zero-tail vectors ``vec_h`` (``vec_l == 0``) to exact ``int64`` with ``|V| < 2**62``.

    Requires all TwoDiff tails ``vec_l == 0.0`` and excludes zero components from the
    exponent min/max calculation (A-4) so ``frexp(0) == (0.0, 0)`` never corrupts ``spread``.
    For every row with ``ok == True``, ``vec_h == V_i64 * 2**(e_min - 53)`` exactly over Q.
    """
    k, d = vec_h.shape
    if k == 0:
        return np.zeros((0, d), dtype=np.int64), np.zeros(0, dtype=bool), np.zeros(0, dtype=bool)
    tails_zero = (vec_l == 0.0).all(axis=1) & np.isfinite(vec_h).all(axis=1)
    nz = vec_h != 0.0
    is_zero = ~nz.any(axis=1)
    mant, exp_i = np.frexp(np.where(tails_zero[:, None], vec_h, 0.0))
    m_i64 = np.ldexp(mant, 53).astype(np.int64)
    e_i64 = exp_i.astype(np.int64)
    e_min = np.where(nz, e_i64, _I64_INF).min(axis=1)
    e_max = np.where(nz, e_i64, -_I64_INF).max(axis=1)
    spread = np.where(is_zero, np.int64(0), e_max - e_min)
    ok = tails_zero & (is_zero | (spread <= np.int64(9)))
    active = nz & ok[:, None]
    sh = np.where(active, e_i64 - e_min[:, None], np.int64(0))
    v_i64 = np.where(active, m_i64 * (_I64_ONE << sh), np.int64(0))
    return v_i64, is_zero, ok


def _split4(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split signed int64 (``|x| < 2**62``) into 4 base-2^16 limbs (L0..L2 in [0,65535], L3 signed)."""
    return (
        x & _I64_M16,
        (x >> _I64_16) & _I64_M16,
        (x >> _I64_32) & _I64_M16,
        x >> _I64_48,
    )


def _minor2_limbs(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> list:
    """Exact 7-limb base-2^16 representation of ``a*b - c*d`` for ``|a|,|b|,|c|,|d| < 2**62``."""
    al = _split4(a)
    bl = _split4(b)
    cl = _split4(c)
    dl = _split4(d)
    out = [np.zeros_like(a) for _ in range(7)]
    for i in range(4):
        for j in range(4):
            out[i + j] += al[i] * bl[j] - cl[i] * dl[j]
    return out


def _limbs_sign(limbs: list) -> np.ndarray:
    """Exact sign ``{-1, 0, +1}`` (int8) of a base-2^16 signed limb list via carry propagation."""
    n = len(limbs[0])
    carry = np.zeros(n, dtype=np.int64)
    low_nz = np.zeros(n, dtype=bool)
    for limb in limbs:
        tot = limb + carry
        rem = tot & _I64_M16
        carry = tot >> _I64_16
        low_nz |= rem != 0
    return np.where(carry < 0, -1, np.where((carry > 0) | low_nz, 1, 0)).astype(np.int8)


def _limbs_abs(limbs: list) -> Tuple[list, np.ndarray]:
    """Exact magnitude limbs (signed-digit, value ``>= 0``) and sign ``{-1, 0, +1}`` (requires ``|limb| < 2**63``)."""
    sgn = _limbs_sign(limbs)
    neg = sgn < 0
    return [np.where(neg, -limb, limb) for limb in limbs], sgn


def _limbs_cmp_abs(abs_a: list, abs_b: list) -> np.ndarray:
    """Exact sign of ``|A| - |B|`` for signed-digit base-2^16 limb lists representing ``|A|, |B| >= 0`` (``|limb| < 2**35``)."""
    return _limbs_sign([la - lb for la, lb in zip(abs_a, abs_b)])


def _two_sum(a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Knuth error-free sum: exact s + e == a + b over R when non-overflowing."""
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return s, e


def _two_diff(a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Shewchuk/Knuth error-free difference: exact s + e == a - b over R when non-overflowing."""
    s = a - b
    bv = a - s
    av = s + bv
    e = (a - av) + (bv - b)
    return s, e


def _two_prod(a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Veltkamp-Dekker error-free product: exact p + e == a * b when normal and non-overflowing."""
    p = a * b
    ca = _DD_SPLIT * a
    ah = ca - (ca - a)
    al = a - ah
    cb = _DD_SPLIT * b
    bh = cb - (cb - b)
    bl = b - bh
    e = ((ah * bh - p) + ah * bl + al * bh) + al * bl
    return p, e


def _dd_minor2(
    a_h: np.ndarray, a_l: np.ndarray,
    b_h: np.ndarray, b_l: np.ndarray,
    c_h: np.ndarray, c_l: np.ndarray,
    d_h: np.ndarray, d_l: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Double-double 2x2 determinant (a_h+a_l)*(b_h+b_l) - (c_h+c_l)*(d_h+d_l)."""
    p1h, p1l = _two_prod(a_h, b_h)
    p1e = p1l + (a_h * b_l + a_l * b_h)
    p2h, p2l = _two_prod(c_h, d_h)
    p2e = p2l + (c_h * d_l + c_l * d_h)
    dh, dl = _two_diff(p1h, p2h)
    return _two_sum(dh, dl + (p1e - p2e))


def _cross_dd(
    a: np.ndarray, b: np.ndarray, c: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Double-double cross product ``(b - a) x (c - a)`` with rigorous bound and product gate.

    Per-row product gate requires ``coord_max < 2**400``, ``um, vm`` (computed from
    ``|hi| + |lo|``) in ``[2**-400, 2**400]``, and ``scale2 = um * vm`` in
    ``[2**-800, 2**800]``. Each 2x2 minor has error ``<= 9 * eps64**2 * scale2``
    (2 products with cross-tail/dropped ``lo*lo`` ``<= 2.25*eps^2`` each + exact
    ``_two_diff`` + tail sum ``<= 4.5*eps^2``), bounded by ``256.0 * eps64**2 * scale2``.
    """
    k = len(a)
    if k == 0:
        z3 = np.zeros((0, 3), dtype=np.float64)
        z1 = np.zeros(0, dtype=np.float64)
        return z3, z3, z1, np.zeros(0, dtype=bool)
    eps64 = float(np.finfo(np.float64).eps)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        coord_max = np.maximum(
            np.abs(a).max(axis=1),
            np.maximum(np.abs(b).max(axis=1), np.abs(c).max(axis=1)),
        )
        uh, ul = _two_diff(b, a)
        vh, vl = _two_diff(c, a)
        um = (np.abs(uh) + np.abs(ul)).max(axis=1)
        vm = (np.abs(vh) + np.abs(vl)).max(axis=1)
        scale2 = um * vm
        gate = (
            np.isfinite(coord_max) & (coord_max < _DD_COMP_MAX)
            & np.isfinite(um) & (um >= _DD_COMP_MIN) & (um <= _DD_COMP_MAX)
            & np.isfinite(vm) & (vm >= _DD_COMP_MIN) & (vm <= _DD_COMP_MAX)
            & np.isfinite(scale2) & (scale2 >= _DD_PROD_MIN) & (scale2 <= _DD_PROD_MAX)
        )
        n_h = np.zeros((k, 3), dtype=np.float64)
        n_l = np.zeros((k, 3), dtype=np.float64)
        err_n = np.full(k, np.inf, dtype=np.float64)
        if gate.any():
            g = np.flatnonzero(gate)
            ug_h, ug_l = uh[g], ul[g]
            vg_h, vg_l = vh[g], vl[g]
            cxh, cxl = _dd_minor2(
                ug_h[:, 1], ug_l[:, 1], vg_h[:, 2], vg_l[:, 2],
                ug_h[:, 2], ug_l[:, 2], vg_h[:, 1], vg_l[:, 1],
            )
            cyh, cyl = _dd_minor2(
                ug_h[:, 2], ug_l[:, 2], vg_h[:, 0], vg_l[:, 0],
                ug_h[:, 0], ug_l[:, 0], vg_h[:, 2], vg_l[:, 2],
            )
            czh, czl = _dd_minor2(
                ug_h[:, 0], ug_l[:, 0], vg_h[:, 1], vg_l[:, 1],
                ug_h[:, 1], ug_l[:, 1], vg_h[:, 0], vg_l[:, 0],
            )
            n_h[g, 0], n_h[g, 1], n_h[g, 2] = cxh, cyh, czh
            n_l[g, 0], n_l[g, 1], n_l[g, 2] = cxl, cyl, czl
            err_n[g] = (256.0 * (eps64 * eps64)) * scale2[g]
            fin = (
                np.isfinite(n_h[g]).all(axis=1)
                & np.isfinite(n_l[g]).all(axis=1)
                & np.isfinite(err_n[g])
                & (err_n[g] > 0.0)
            )
            if not fin.all():
                gate[g[~fin]] = False
                err_n[g[~fin]] = np.inf
    return n_h, n_l, err_n, gate


def _cross_nonzero_stage_bc(
    a: np.ndarray, b: np.ndarray, c: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact Stage-B/C non-degeneracy oracle for ``(b - a) x (c - a) != 0``.

    Returns ``(is_nonzero: bool, decided: bool)``. Rows with ``decided == True`` and
    ``is_nonzero == False`` are certified exact collinear zero-area triangles.
    """
    k = len(a)
    if k == 0:
        return np.zeros(0, dtype=bool), np.zeros(0, dtype=bool)
    n_h, _, err_n, gate = _cross_dd(a, b, c)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        dec_b = gate & (np.abs(n_h).max(axis=1) > err_n)
    is_nz = dec_b.copy()
    decided = dec_b.copy()
    surv = np.flatnonzero(~decided)
    if surv.size:
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            uh, ul = _two_diff(b[surv], a[surv])
            vh, vl = _two_diff(c[surv], a[surv])
            u_i, zu, oku = _vec_to_exact_i64(uh, ul)
            v_i, zv, okv = _vec_to_exact_i64(vh, vl)
            ok_c = oku & okv
            if ok_c.any():
                sc = surv[ok_c]
                zero_any = zu[ok_c] | zv[ok_c]
                if zero_any.any():
                    decided[sc[zero_any]] = True
                    is_nz[sc[zero_any]] = False
                nz_m = ~zero_any
                if nz_m.any():
                    sc_nz = sc[nz_m]
                    U = u_i[ok_c][nz_m]
                    V = v_i[ok_c][nz_m]
                    sx = _limbs_sign(_minor2_limbs(U[:, 1], V[:, 2], U[:, 2], V[:, 1]))
                    sy = _limbs_sign(_minor2_limbs(U[:, 2], V[:, 0], U[:, 0], V[:, 2]))
                    sz = _limbs_sign(_minor2_limbs(U[:, 0], V[:, 1], U[:, 1], V[:, 0]))
                    decided[sc_nz] = True
                    is_nz[sc_nz] = (sx != 0) | (sy != 0) | (sz != 0)
    return is_nz, decided


def _orient3d_stage_b(
    a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray, *, stage_c: bool = False
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Double-double ``orient3d = ((b - a) x (c - a)) . (d - a)`` with optional Stage-C int64 limbs.

    Bound derivation:
      Edge vectors ``u = b - a``, ``v = c - a``, ``w = d - a`` are formed via exact
      ``_two_diff`` (``|lo| <= 0.5*eps*|hi|``), and ``um, vm, wm`` are max ``|hi| + |lo|``.
      Under the per-row product gate (``coord_max < 2**400``, ``um, vm, wm`` in
      ``[2**-400, 2**400]``, ``scale3 = um * vm * wm`` in ``[2**-800, 2**800]``),
      Veltkamp split stays below ``2**829 << 2**1024`` and subnormal error is
      ``<= 2**-1072 * max(1, wm) << 2**-892 * max(1, wm) <= err_B``.
      Across the 6 triple-product terms (3 DD 2x2 minors, 3 DD products with ``w``,
      and 2 DD sums: ~20 DD ops, each <= 4*eps64**2 relative error summed over the
      6 triple-product terms), total error is ``<= 96 * eps64**2 * scale3``.
      We certify signs against ``err_B = 4096.0 * (eps64 * eps64) * scale3`` (>40x margin).
      When ``stage_c=True``, Stage-B survivors with all 9 TwoDiff tails ``== 0`` and
      per-vector nonzero exponent spread ``<= 9`` (A-4) are decided exactly in 10-limb
      base-2^16 signed ``int64`` arithmetic (max limb ``< 2**55 << 2**63 - 1``).
    """
    k = len(a)
    if k == 0:
        z = np.zeros(0, dtype=np.float64)
        return z, z, z, np.zeros(0, dtype=np.int8), np.zeros(0, dtype=bool)
    eps64 = float(np.finfo(np.float64).eps)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        coord_max = np.maximum(
            np.maximum(np.abs(a).max(axis=1), np.abs(b).max(axis=1)),
            np.maximum(np.abs(c).max(axis=1), np.abs(d).max(axis=1)),
        )
        uh, ul = _two_diff(b, a)
        vh, vl = _two_diff(c, a)
        wh, wl = _two_diff(d, a)
        um = (np.abs(uh) + np.abs(ul)).max(axis=1)
        vm = (np.abs(vh) + np.abs(vl)).max(axis=1)
        wm = (np.abs(wh) + np.abs(wl)).max(axis=1)
        scale3 = um * vm * wm
        gate = (
            np.isfinite(coord_max) & (coord_max < _DD_COMP_MAX)
            & np.isfinite(um) & (um >= _DD_COMP_MIN) & (um <= _DD_COMP_MAX)
            & np.isfinite(vm) & (vm >= _DD_COMP_MIN) & (vm <= _DD_COMP_MAX)
            & np.isfinite(wm) & (wm >= _DD_COMP_MIN) & (wm <= _DD_COMP_MAX)
            & np.isfinite(scale3) & (scale3 >= _DD_PROD_MIN) & (scale3 <= _DD_PROD_MAX)
        )
        det_h = np.zeros(k, dtype=np.float64)
        det_l = np.zeros(k, dtype=np.float64)
        err_b = np.full(k, np.inf, dtype=np.float64)
        decided = np.zeros(k, dtype=bool)
        sgn = np.zeros(k, dtype=np.int8)
        if gate.any():
            g = np.flatnonzero(gate)
            ug_h, ug_l = uh[g], ul[g]
            vg_h, vg_l = vh[g], vl[g]
            wg_h, wg_l = wh[g], wl[g]
            cxh, cxl = _dd_minor2(
                ug_h[:, 1], ug_l[:, 1], vg_h[:, 2], vg_l[:, 2],
                ug_h[:, 2], ug_l[:, 2], vg_h[:, 1], vg_l[:, 1],
            )
            cyh, cyl = _dd_minor2(
                ug_h[:, 2], ug_l[:, 2], vg_h[:, 0], vg_l[:, 0],
                ug_h[:, 0], ug_l[:, 0], vg_h[:, 2], vg_l[:, 2],
            )
            czh, czl = _dd_minor2(
                ug_h[:, 0], ug_l[:, 0], vg_h[:, 1], vg_l[:, 1],
                ug_h[:, 1], ug_l[:, 1], vg_h[:, 0], vg_l[:, 0],
            )

            qxh, qxl = _two_prod(cxh, wg_h[:, 0])
            txh, txl = _two_sum(qxh, qxl + (cxh * wg_l[:, 0] + cxl * wg_h[:, 0]))
            qyh, qyl = _two_prod(cyh, wg_h[:, 1])
            tyh, tyl = _two_sum(qyh, qyl + (cyh * wg_l[:, 1] + cyl * wg_h[:, 1]))
            qzh, qzl = _two_prod(czh, wg_h[:, 2])
            tzh, tzl = _two_sum(qzh, qzl + (czh * wg_l[:, 2] + czl * wg_h[:, 2]))

            s01h, s01e = _two_sum(txh, tyh)
            s01h, s01l = _two_sum(s01h, s01e + (txl + tyl))
            sh, se = _two_sum(s01h, tzh)
            dh, dl = _two_sum(sh, se + (s01l + tzl))

            eb = (4096.0 * (eps64 * eps64)) * scale3[g]
            det_h[g] = dh
            det_l[g] = dl
            err_b[g] = eb
            dec_g = (
                np.isfinite(dh) & np.isfinite(dl) & np.isfinite(eb)
                & (eb > 0.0) & (np.abs(dh) > eb)
            )
            decided[g] = dec_g
            sgn[g] = np.where(dec_g, np.where(dh > 0.0, 1, -1), 0).astype(np.int8)

        if stage_c:
            surv = np.flatnonzero(~decided)
            if surv.size:
                u_i, zu, oku = _vec_to_exact_i64(uh[surv], ul[surv])
                v_i, zv, okv = _vec_to_exact_i64(vh[surv], vl[surv])
                w_i, zw, okw = _vec_to_exact_i64(wh[surv], wl[surv])
                ok_c = oku & okv & okw
                if ok_c.any():
                    sc = surv[ok_c]
                    zero_any = zu[ok_c] | zv[ok_c] | zw[ok_c]
                    if zero_any.any():
                        decided[sc[zero_any]] = True
                        sgn[sc[zero_any]] = 0
                    nz_m = ~zero_any
                    if nz_m.any():
                        sc_nz = sc[nz_m]
                        U = u_i[ok_c][nz_m]
                        V = v_i[ok_c][nz_m]
                        W = w_i[ok_c][nz_m]
                        cx = _minor2_limbs(U[:, 1], V[:, 2], U[:, 2], V[:, 1])
                        cy = _minor2_limbs(U[:, 2], V[:, 0], U[:, 0], V[:, 2])
                        cz = _minor2_limbs(U[:, 0], V[:, 1], U[:, 1], V[:, 0])
                        wx = _split4(W[:, 0])
                        wy = _split4(W[:, 1])
                        wz = _split4(W[:, 2])
                        det_limbs = [np.zeros(len(sc_nz), dtype=np.int64) for _ in range(10)]
                        for p_i in range(7):
                            cxp, cyp, czp = cx[p_i], cy[p_i], cz[p_i]
                            for q_i in range(4):
                                det_limbs[p_i + q_i] += cxp * wx[q_i] + cyp * wy[q_i] + czp * wz[q_i]
                        sgn[sc_nz] = _limbs_sign(det_limbs)
                        decided[sc_nz] = True
    return det_h, det_l, err_b, sgn, decided


def _orient2d_stage_b(
    p: np.ndarray, q: np.ndarray, r: np.ndarray, *, stage_c: bool = True
) -> Tuple[np.ndarray, np.ndarray]:
    """Double-double 2D orientation ``(q - p) x (r - p)`` with optional Stage-C int64 limbs."""
    k = len(p)
    if k == 0:
        return np.zeros(0, dtype=np.int8), np.zeros(0, dtype=bool)
    eps64 = float(np.finfo(np.float64).eps)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        coord_max = np.maximum(
            np.abs(p).max(axis=1),
            np.maximum(np.abs(q).max(axis=1), np.abs(r).max(axis=1)),
        )
        uh, ul = _two_diff(q, p)
        vh, vl = _two_diff(r, p)
        um = (np.abs(uh) + np.abs(ul)).max(axis=1)
        vm = (np.abs(vh) + np.abs(vl)).max(axis=1)
        scale2 = um * vm
        gate = (
            np.isfinite(coord_max) & (coord_max < _DD_COMP_MAX)
            & np.isfinite(um) & (um >= _DD_COMP_MIN) & (um <= _DD_COMP_MAX)
            & np.isfinite(vm) & (vm >= _DD_COMP_MIN) & (vm <= _DD_COMP_MAX)
            & np.isfinite(scale2) & (scale2 >= _DD_PROD_MIN) & (scale2 <= _DD_PROD_MAX)
        )
        decided = np.zeros(k, dtype=bool)
        sgn = np.zeros(k, dtype=np.int8)
        if gate.any():
            g = np.flatnonzero(gate)
            ug_h, ug_l = uh[g], ul[g]
            vg_h, vg_l = vh[g], vl[g]
            dh, dl = _dd_minor2(
                ug_h[:, 0], ug_l[:, 0], vg_h[:, 1], vg_l[:, 1],
                ug_h[:, 1], ug_l[:, 1], vg_h[:, 0], vg_l[:, 0],
            )
            eb = (256.0 * (eps64 * eps64)) * scale2[g]
            dec_g = (
                np.isfinite(dh) & np.isfinite(dl) & np.isfinite(eb)
                & (eb > 0.0) & (np.abs(dh) > eb)
            )
            decided[g] = dec_g
            sgn[g] = np.where(dec_g, np.where(dh > 0.0, 1, -1), 0).astype(np.int8)

        if stage_c:
            surv = np.flatnonzero(~decided)
            if surv.size:
                u_i, zu, oku = _vec_to_exact_i64(uh[surv], ul[surv])
                v_i, zv, okv = _vec_to_exact_i64(vh[surv], vl[surv])
                ok_c = oku & okv
                if ok_c.any():
                    sc = surv[ok_c]
                    zero_any = zu[ok_c] | zv[ok_c]
                    if zero_any.any():
                        decided[sc[zero_any]] = True
                        sgn[sc[zero_any]] = 0
                    nz_m = ~zero_any
                    if nz_m.any():
                        sc_nz = sc[nz_m]
                        U = u_i[ok_c][nz_m]
                        V = v_i[ok_c][nz_m]
                        sgn[sc_nz] = _limbs_sign(_minor2_limbs(U[:, 0], V[:, 1], U[:, 1], V[:, 0]))
                        decided[sc_nz] = True
    return sgn, decided


def _interval_bounds(
    t_arr: np.ndarray,
    o_arr: np.ndarray,
    ob_arr: np.ndarray,
    s_arr: np.ndarray,
    ax_s: np.ndarray,
    eps64: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Conservative interval bounds for triangle-plane intersection along projection axis ``ax_s``."""
    rr = np.arange(len(t_arr))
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
        safe_den = (
            cross
            & (np.abs(oi) > obi)
            & (np.abs(oj) > obj)
            & (den_min > 0.0)
            & np.isfinite(den)
            & np.isfinite(den_min)
        )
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


def _tri_tri(t1: np.ndarray, t2: np.ndarray, eps: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    """Filtered Möller predicate with Stage-B double-double & exact rational fallback: trả (cắt, đồng phẳng)."""
    _ = eps  # eps pads broad-phase AABBs only; narrow-phase predicates resolve exact binary geometry.
    m = len(t1)
    if m == 0:
        return np.zeros(0, dtype=bool), np.zeros(0, dtype=bool)
    eps64 = float(np.finfo(np.float64).eps)
    tiny64 = float(np.finfo(np.float64).tiny)
    hit = np.zeros(m, dtype=bool)
    cop = np.zeros(m, dtype=bool)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        a0, a1, a2 = t1[:, 0], t1[:, 1], t1[:, 2]
        b0, b1, b2 = t2[:, 0], t2[:, 1], t2[:, 2]
        u1, v1 = a1 - a0, a2 - a0
        u2, v2 = b1 - b0, b2 - b0
        n1 = np.cross(u1, v1)
        n2 = np.cross(u2, v2)
        um1 = np.maximum(np.maximum(np.abs(u1[:, 0]), np.abs(u1[:, 1])), np.abs(u1[:, 2]))
        vm1 = np.maximum(np.maximum(np.abs(v1[:, 0]), np.abs(v1[:, 1])), np.abs(v1[:, 2]))
        um2 = np.maximum(np.maximum(np.abs(u2[:, 0]), np.abs(u2[:, 1])), np.abs(u2[:, 2]))
        vm2 = np.maximum(np.maximum(np.abs(v2[:, 0]), np.abs(v2[:, 1])), np.abs(v2[:, 2]))
        n1_max = np.maximum(np.maximum(np.abs(n1[:, 0]), np.abs(n1[:, 1])), np.abs(n1[:, 2]))
        n2_max = np.maximum(np.maximum(np.abs(n2[:, 0]), np.abs(n2[:, 1])), np.abs(n2[:, 2]))
        n1_bnd = 16.0 * eps64 * um1 * vm1 + 16.0 * tiny64
        n2_bnd = 16.0 * eps64 * um2 * vm2 + 16.0 * tiny64
        degen_certain = (um1 == 0.0) | (vm1 == 0.0) | (um2 == 0.0) | (vm2 == 0.0)
        n1_unc = (~degen_certain) & ((n1_max <= n1_bnd) | ~np.isfinite(n1_max) | ~np.isfinite(n1_bnd))
        n2_unc = (~degen_certain) & ((n2_max <= n2_bnd) | ~np.isfinite(n2_max) | ~np.isfinite(n2_bnd))
        normal_unc = n1_unc | n2_unc

        w2 = t2 - a0[:, None, :]
        w1 = t1 - b0[:, None, :]
        o2 = np.einsum("mj,mkj->mk", n1, w2)
        o1 = np.einsum("mj,mkj->mk", n2, w1)
        eq2 = np.empty((m, 3), dtype=bool)
        eq1 = np.empty((m, 3), dtype=bool)
        for _k in range(3):
            _bk = t2[:, _k]
            eq2[:, _k] = (
                ((_bk[:, 0] == a0[:, 0]) & (_bk[:, 1] == a0[:, 1]) & (_bk[:, 2] == a0[:, 2]))
                | ((_bk[:, 0] == a1[:, 0]) & (_bk[:, 1] == a1[:, 1]) & (_bk[:, 2] == a1[:, 2]))
                | ((_bk[:, 0] == a2[:, 0]) & (_bk[:, 1] == a2[:, 1]) & (_bk[:, 2] == a2[:, 2]))
            )
            _ak = t1[:, _k]
            eq1[:, _k] = (
                ((_ak[:, 0] == b0[:, 0]) & (_ak[:, 1] == b0[:, 1]) & (_ak[:, 2] == b0[:, 2]))
                | ((_ak[:, 0] == b1[:, 0]) & (_ak[:, 1] == b1[:, 1]) & (_ak[:, 2] == b1[:, 2]))
                | ((_ak[:, 0] == b2[:, 0]) & (_ak[:, 1] == b2[:, 1]) & (_ak[:, 2] == b2[:, 2]))
            )
        wm2 = np.maximum(np.maximum(np.abs(w2[:, :, 0]), np.abs(w2[:, :, 1])), np.abs(w2[:, :, 2]))
        wm1 = np.maximum(np.maximum(np.abs(w1[:, :, 0]), np.abs(w1[:, :, 1])), np.abs(w1[:, :, 2]))
        ob2 = 64.0 * eps64 * (um1 * vm1)[:, None] * wm2 + 16.0 * tiny64 * np.maximum(wm2, 1.0)
        ob1 = 64.0 * eps64 * (um2 * vm2)[:, None] * wm1 + 16.0 * tiny64 * np.maximum(wm1, 1.0)
        o2 = np.where(eq2, 0.0, o2)
        o1 = np.where(eq1, 0.0, o1)
        unc2 = (~eq2) & (n1_unc[:, None] | (np.abs(o2) <= ob2) | ~np.isfinite(o2) | ~np.isfinite(ob2))
        unc1 = (~eq1) & (n2_unc[:, None] | (np.abs(o1) <= ob1) | ~np.isfinite(o1) | ~np.isfinite(ob1))
        s2 = np.where(eq2 | unc2, 0, np.where(o2 > ob2, 1, np.where(o2 < -ob2, -1, 0))).astype(np.int8)
        s1 = np.where(eq1 | unc1, 0, np.where(o1 > ob1, 1, np.where(o1 < -ob1, -1, 0))).astype(np.int8)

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
        stage_a_cand = rem & (~normal_unc) & certain2 & certain1
        stage_b_idx = np.flatnonzero(rem & (normal_unc | ~certain2 | ~certain1))
        need_exact = np.zeros(m, dtype=bool)
        stage_b_cand = np.zeros(m, dtype=bool)

        # Stage B/C: vectorized double-double + int64 multi-limb sign refinement (A-1, A-2, A-4, A-6).
        if stage_b_idx.size:
            degen_b = np.zeros(m, dtype=bool)
            u_n1 = stage_b_idx[n1_unc[stage_b_idx]]
            if u_n1.size:
                nz1, dec_n1 = _cross_nonzero_stage_bc(t1[u_n1, 0], t1[u_n1, 1], t1[u_n1, 2])
                n1_unc[u_n1[dec_n1 & nz1]] = False
                degen_b[u_n1[dec_n1 & (~nz1)]] = True
            u_n2 = stage_b_idx[n2_unc[stage_b_idx] & (~degen_b[stage_b_idx])]
            if u_n2.size:
                nz2, dec_n2 = _cross_nonzero_stage_bc(t2[u_n2, 0], t2[u_n2, 1], t2[u_n2, 2])
                n2_unc[u_n2[dec_n2 & nz2]] = False
                degen_b[u_n2[dec_n2 & (~nz2)]] = True
            # Exact-zero normal -> (hit=False, cop=False) resolved; remaining n_unc -> Fraction.
            still_n_unc = (~degen_b[stage_b_idx]) & (n1_unc[stage_b_idx] | n2_unc[stage_b_idx])
            if still_n_unc.any():
                need_exact[stage_b_idx[still_n_unc]] = True
            act = stage_b_idx[(~degen_b[stage_b_idx]) & (~still_n_unc)]
            if act.size:
                # Re-evaluate coplanarity on rows whose normals are now certified nonzero (A-6).
                cop_act = all_same_axis[act] | eq2[act].all(axis=1) | eq1[act].all(axis=1)
                if cop_act.any():
                    cop[act[cop_act]] = True
                    act = act[~cop_act]
            if act.size:
                r2, k2 = np.nonzero(unc2[act])
                if r2.size:
                    rows2 = act[r2]
                    _, _, _, sg2, dec2 = _orient3d_stage_b(
                        t1[rows2, 0], t1[rows2, 1], t1[rows2, 2], t2[rows2, k2], stage_c=True
                    )
                    if dec2.any():
                        s2[rows2[dec2], k2[dec2]] = sg2[dec2]
                        unc2[rows2[dec2], k2[dec2]] = False
                s2_a = s2[act]
                cert2_a = ~unc2[act].any(axis=1)
                sep2_a = (s2_a > 0).all(axis=1) | (s2_a < 0).all(axis=1)
                cop2_a = (~sep2_a) & cert2_a & (s2_a == 0).all(axis=1)
                if cop2_a.any():
                    cop[act[cop2_a]] = True
                act = act[~(sep2_a | cop2_a)]
            if act.size:
                r1, k1 = np.nonzero(unc1[act])
                if r1.size:
                    rows1 = act[r1]
                    _, _, _, sg1, dec1 = _orient3d_stage_b(
                        t2[rows1, 0], t2[rows1, 1], t2[rows1, 2], t1[rows1, k1], stage_c=True
                    )
                    if dec1.any():
                        s1[rows1[dec1], k1[dec1]] = sg1[dec1]
                        unc1[rows1[dec1], k1[dec1]] = False
                s1_a = s1[act]
                s2_a = s2[act]
                cert1_a = ~unc1[act].any(axis=1)
                cert2_a = ~unc2[act].any(axis=1)
                sep1_a = (s1_a > 0).all(axis=1) | (s1_a < 0).all(axis=1)
                cop1_a = (~sep1_a) & cert1_a & (s1_a == 0).all(axis=1)
                if cop1_a.any():
                    cop[act[cop1_a]] = True
                one2_a = cert2_a & ((s2_a >= 0).all(axis=1) | (s2_a <= 0).all(axis=1)) & ((s2_a == 0).sum(axis=1) == 1)
                one1_a = cert1_a & ((s1_a >= 0).all(axis=1) | (s1_a <= 0).all(axis=1)) & ((s1_a == 0).sum(axis=1) == 1)
                rem_a = act[~(sep1_a | cop1_a | one2_a | one1_a)]
                if rem_a.size:
                    both_cert = (~unc2[rem_a].any(axis=1)) & (~unc1[rem_a].any(axis=1))
                    if (~both_cert).any():
                        need_exact[rem_a[~both_cert]] = True
                    if both_cert.any():
                        stage_b_cand[rem_a[both_cert]] = True

        # Only pairs certified non-degenerate and non-coplanar enter AABB pruning (preserves cop on disjoint AABBs).
        cand_idx = np.flatnonzero(stage_a_cand | stage_b_cand)
        if cand_idx.size:
            tc1, tc2 = t1[cand_idx], t2[cand_idx]
            bl1, bh1 = tc1.min(axis=1), tc1.max(axis=1)
            bl2, bh2 = tc2.min(axis=1), tc2.max(axis=1)
            aabb_ok = (bl1 <= bh2).all(axis=1) & (bl2 <= bh1).all(axis=1)
            sub = cand_idx[aabb_ok]
            if sub.size:
                # Exact shared-edge theorem (A-7): non-degenerate, non-coplanar triangles sharing
                # 2 distinct vertices have identical exact intersection interval [p_ax, q_ax] -> hit=True.
                shared_edge = (
                    (eq2[sub].sum(axis=1) == 2)
                    & (eq1[sub].sum(axis=1) == 2)
                    & ((s2[sub] != 0).sum(axis=1) == 1)
                    & ((s1[sub] != 0).sum(axis=1) == 1)
                )
                if shared_edge.any():
                    hit[sub[shared_edge]] = True
                sub = sub[~shared_edge]
            if sub.size:
                sub_a = sub[stage_a_cand[sub]]
                sub_b = sub[stage_b_cand[sub]]
                dd_int_parts = [sub_b] if sub_b.size else []
                if sub_a.size:
                    D = np.cross(n1[sub_a], n2[sub_a])
                    ax = np.abs(D).argmax(axis=1)
                    d_max = np.abs(D[np.arange(len(sub_a)), ax])
                    d_bnd = 128.0 * eps64 * (um1[sub_a] * vm1[sub_a]) * (um2[sub_a] * vm2[sub_a]) + 16.0 * tiny64
                    d_unc = (d_max <= d_bnd) | ~np.isfinite(d_max) | ~np.isfinite(d_bnd)
                    if d_unc.any():
                        dd_int_parts.append(sub_a[d_unc])
                    ok_d = ~d_unc
                    if ok_d.any():
                        ss = sub_a[ok_d]
                        ax_s = ax[ok_d]
                        lo1_min, lo1_max, hi1_min, hi1_max = _interval_bounds(
                            t1[ss], o1[ss], ob1[ss], s1[ss], ax_s, eps64
                        )
                        lo2_min, lo2_max, hi2_min, hi2_max = _interval_bounds(
                            t2[ss], o2[ss], ob2[ss], s2[ss], ax_s, eps64
                        )
                        finite_ok = (
                            np.isfinite(lo1_min) & np.isfinite(lo1_max) & np.isfinite(hi1_min) & np.isfinite(hi1_max)
                            & np.isfinite(lo2_min) & np.isfinite(lo2_max) & np.isfinite(hi2_min) & np.isfinite(hi2_max)
                        )
                        def_hit = finite_ok & (np.maximum(lo1_max, lo2_max) < np.minimum(hi1_min, hi2_min))
                        def_miss = finite_ok & (np.maximum(lo1_min, lo2_min) >= np.minimum(hi1_max, hi2_max))
                        int_unc = ~(def_hit | def_miss)
                        hit[ss[def_hit]] = True
                        if int_unc.any():
                            dd_int_parts.append(ss[int_unc])

                # Stage B double-double interval refinement (A-3 & T-3).
                if dd_int_parts:
                    dd_int_idx = np.concatenate(dd_int_parts) if len(dd_int_parts) > 1 else dd_int_parts[0]
                    n1_h, n1_l, n1_err, g1 = _cross_dd(t1[dd_int_idx, 0], t1[dd_int_idx, 1], t1[dd_int_idx, 2])
                    n2_h, n2_l, n2_err, g2 = _cross_dd(t2[dd_int_idx, 0], t2[dd_int_idx, 1], t2[dd_int_idx, 2])
                    D_dd = np.cross(n1_h, n2_h)
                    ax_dd = np.abs(D_dd).argmax(axis=1)
                    d_max_dd = np.abs(D_dd[np.arange(len(dd_int_idx)), ax_dd])
                    n1_m = np.abs(n1_h).max(axis=1)
                    n2_m = np.abs(n2_h).max(axis=1)
                    dn1 = np.abs(n1_l).max(axis=1) + n1_err
                    dn2 = np.abs(n2_l).max(axis=1) + n2_err
                    d_bnd_dd = (
                        8.0 * eps64 * n1_m * n2_m
                        + 2.0 * (n1_m * dn2 + n2_m * dn1 + dn1 * dn2)
                        + 16.0 * tiny64
                    )
                    d_ok_dd = g1 & g2 & np.isfinite(d_max_dd) & np.isfinite(d_bnd_dd) & (d_max_dd > d_bnd_dd)
                    if (~d_ok_dd).any():
                        need_exact[dd_int_idx[~d_ok_dd]] = True
                    if d_ok_dd.any():
                        idx_ok = dd_int_idx[d_ok_dd]
                        ax_ok = ax_dd[d_ok_dd]
                        k_ok = len(idx_ok)
                        o1_h = np.zeros((k_ok, 3), dtype=np.float64)
                        ob1_dd = np.zeros((k_ok, 3), dtype=np.float64)
                        o2_h = np.zeros((k_ok, 3), dtype=np.float64)
                        ob2_dd = np.zeros((k_ok, 3), dtype=np.float64)
                        all_o_ok = np.ones(k_ok, dtype=bool)
                        s1_ok = s1[idx_ok]
                        s2_ok = s2[idx_ok]
                        for k_v in range(3):
                            mask1 = s1_ok[:, k_v] != 0
                            if mask1.any():
                                r_m = idx_ok[mask1]
                                dh, dl, eb, sg, dec = _orient3d_stage_b(
                                    t2[r_m, 0], t2[r_m, 1], t2[r_m, 2], t1[r_m, k_v]
                                )
                                ob_v = np.abs(dl) + eb
                                good = dec & (sg == s1_ok[mask1, k_v]) & np.isfinite(ob_v) & (np.abs(dh) > ob_v)
                                o1_h[mask1, k_v] = dh
                                ob1_dd[mask1, k_v] = ob_v
                                all_o_ok[mask1] &= good
                            mask2 = s2_ok[:, k_v] != 0
                            if mask2.any():
                                r_m = idx_ok[mask2]
                                dh, dl, eb, sg, dec = _orient3d_stage_b(
                                    t1[r_m, 0], t1[r_m, 1], t1[r_m, 2], t2[r_m, k_v]
                                )
                                ob_v = np.abs(dl) + eb
                                good = dec & (sg == s2_ok[mask2, k_v]) & np.isfinite(ob_v) & (np.abs(dh) > ob_v)
                                o2_h[mask2, k_v] = dh
                                ob2_dd[mask2, k_v] = ob_v
                                all_o_ok[mask2] &= good
                        if (~all_o_ok).any():
                            need_exact[idx_ok[~all_o_ok]] = True
                        if all_o_ok.any():
                            ss_dd = idx_ok[all_o_ok]
                            lo1_min, lo1_max, hi1_min, hi1_max = _interval_bounds(
                                t1[ss_dd], o1_h[all_o_ok], ob1_dd[all_o_ok], s1_ok[all_o_ok], ax_ok[all_o_ok], eps64
                            )
                            lo2_min, lo2_max, hi2_min, hi2_max = _interval_bounds(
                                t2[ss_dd], o2_h[all_o_ok], ob2_dd[all_o_ok], s2_ok[all_o_ok], ax_ok[all_o_ok], eps64
                            )
                            fin_dd = (
                                np.isfinite(lo1_min) & np.isfinite(lo1_max) & np.isfinite(hi1_min) & np.isfinite(hi1_max)
                                & np.isfinite(lo2_min) & np.isfinite(lo2_max) & np.isfinite(hi2_min) & np.isfinite(hi2_max)
                            )
                            def_hit_dd = fin_dd & (np.maximum(lo1_max, lo2_max) < np.minimum(hi1_min, hi2_min))
                            def_miss_dd = fin_dd & (np.maximum(lo1_min, lo2_min) >= np.minimum(hi1_max, hi2_max))
                            int_unc_dd = ~(def_hit_dd | def_miss_dd)
                            hit[ss_dd[def_hit_dd]] = True
                            if int_unc_dd.any():
                                need_exact[ss_dd[int_unc_dd]] = True

    for idx in np.flatnonzero(need_exact).tolist():
        h_ex, c_ex = _exact_tri_tri_pair(t1[idx], t2[idx])
        hit[idx] = h_ex
        cop[idx] = c_ex

    return hit, cop


def _coplanar_overlap(
    a: np.ndarray,
    b: np.ndarray,
    *,
    exact_coplanar_rows: bool = False,
) -> np.ndarray:
    """Strict positive-area overlap via filtered six separating axes with DD & exact rational fallback.

    When ``exact_coplanar_rows=True`` (only for rows certified exact coplanar by ``_tri_tri``),
    projecting along any axis with certified nonzero ``n[drop]`` is an exact affine bijection so
    Stage A only requires ``n_max > n_bnd``. When ``exact_coplanar_rows=False`` (near-coplanar
    rows and direct calls), Stage A and Stage B (``_cross_dd``) certify strict ``argmax(|n(a)|)``
    separation and route uncertified ties to ``_exact_coplanar_overlap_pair`` for first-index
    tie-break parity.
    """
    m = len(a)
    if m == 0:
        return np.zeros(0, dtype=bool)
    eps64 = float(np.finfo(np.float64).eps)
    tiny64 = float(np.finfo(np.float64).tiny)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        u = a[:, 1] - a[:, 0]
        v = a[:, 2] - a[:, 0]
        normal = np.cross(u, v)
        um = np.abs(u).max(axis=1)
        vm = np.abs(v).max(axis=1)
        an = np.abs(normal)
        drop = an.argmax(axis=1)
        rr_m = np.arange(m)
        n_max = an[rr_m, drop]
        n_bnd = 16.0 * eps64 * um * vm + 16.0 * tiny64
        if exact_coplanar_rows:
            proj_unc = (n_max <= n_bnd) | ~np.isfinite(n_max) | ~np.isfinite(n_bnd)
            drop_cert = ~proj_unc
        else:
            drop_cert = (
                (n_max > n_bnd)
                & np.isfinite(an).all(axis=1)
                & np.isfinite(n_bnd)
                & (n_max - n_bnd > an[rr_m, (drop + 1) % 3] + n_bnd)
                & (n_max - n_bnd > an[rr_m, (drop + 2) % 3] + n_bnd)
            )
            proj_unc = ~drop_cert
        axes = (drop[:, None, None] + np.array([1, 2])) % 3
        a2 = np.take_along_axis(a, axes, axis=2)
        b2 = np.take_along_axis(b, axes, axis=2)
        def_sep = np.zeros(m, dtype=bool)
        unc = proj_unc.copy()
        for tri, other in ((a2, b2), (b2, a2)):
            e01 = tri[:, 1] - tri[:, 0]
            e02 = tri[:, 2] - tri[:, 0]
            area2 = e01[:, 0] * e02[:, 1] - e01[:, 1] * e02[:, 0]
            e01m = np.maximum(np.abs(e01[:, 0]), np.abs(e01[:, 1]))
            e02m = np.maximum(np.abs(e02[:, 0]), np.abs(e02[:, 1]))
            area_bnd = 16.0 * eps64 * e01m * e02m + 16.0 * tiny64
            tri_unc = (np.abs(area2) <= area_bnd) | ~np.isfinite(area2) | ~np.isfinite(area_bnd)
            unc |= tri_unc
            sgn = np.where(tri_unc, 0.0, np.where(area2 > area_bnd, 1.0, np.where(area2 < -area_bnd, -1.0, 0.0)))
            valid = (~proj_unc) & (~tri_unc) & (sgn != 0.0)
            for i in range(3):
                act = np.flatnonzero(valid & (~def_sep))
                if not act.size:
                    break
                tri_a = tri[act]
                other_a = other[act]
                start = tri_a[:, i]
                end = tri_a[:, (i + 1) % 3]
                edge = end - start
                delta = other_a - start[:, None, :]
                on_end = (
                    ((other_a[:, :, 0] == start[:, None, 0]) & (other_a[:, :, 1] == start[:, None, 1]))
                    | ((other_a[:, :, 0] == end[:, None, 0]) & (other_a[:, :, 1] == end[:, None, 1]))
                )
                side = edge[:, None, 0] * delta[:, :, 1] - edge[:, None, 1] * delta[:, :, 0]
                side = np.where(on_end, 0.0, side)
                em = np.maximum(np.abs(edge[:, 0]), np.abs(edge[:, 1]))[:, None]
                dm = np.maximum(np.abs(delta[:, :, 0]), np.abs(delta[:, :, 1]))
                tol = 16.0 * eps64 * em * dm + 16.0 * tiny64
                val = side * sgn[act, None]
                finite_v = np.isfinite(val) & np.isfinite(tol)
                def_in = (~on_end) & finite_v & (val > tol)
                def_out = on_end | (finite_v & (val < -tol))
                edge_sep = def_out.all(axis=1)
                edge_not_sep = def_in.any(axis=1)
                if edge_sep.any():
                    def_sep[act[edge_sep]] = True
                amb = (~edge_sep) & (~edge_not_sep)
                if amb.any():
                    unc[act[amb]] = True
        overlap = ~def_sep
        need_exact = unc & (~def_sep)

        # Stage B vectorized 2D exact orient2d on unc rows with certified drop axis.
        idx_u = np.flatnonzero(need_exact)
        if idx_u.size:
            cert_u = drop_cert[idx_u]
            idx_c_parts = []
            a2_parts = []
            b2_parts = []
            idx_a = idx_u[cert_u]
            if idx_a.size:
                idx_c_parts.append(idx_a)
                a2_parts.append(a2[idx_a])
                b2_parts.append(b2[idx_a])
            if not exact_coplanar_rows:
                idx_nc = idx_u[~cert_u]
                if idx_nc.size:
                    # Tier B: certify strict argmax(|n(a)|) via double-double _cross_dd.
                    n_h, n_l, err_n, gate = _cross_dd(a[idx_nc, 0], a[idx_nc, 1], a[idx_nc, 2])
                    if gate.any():
                        ah = np.abs(n_h)
                        al = np.where(n_h > 0.0, n_l, np.where(n_h < 0.0, -n_l, np.abs(n_l)))
                        gt10 = (ah[:, 1] > ah[:, 0]) | ((ah[:, 1] == ah[:, 0]) & (al[:, 1] > al[:, 0]))
                        dr_b = np.where(gt10, 1, 0)
                        bh = np.where(gt10, ah[:, 1], ah[:, 0])
                        bl = np.where(gt10, al[:, 1], al[:, 0])
                        gt2b = (ah[:, 2] > bh) | ((ah[:, 2] == bh) & (al[:, 2] > bl))
                        dr_b = np.where(gt2b, 2, dr_b)
                        rr_b = np.arange(len(idx_nc))
                        max_h = ah[rr_b, dr_b]
                        max_l = al[rr_b, dr_b]
                        o1 = (dr_b + 1) % 3
                        o2 = (dr_b + 2) % 3
                        d1h, d1l = _two_diff(max_h, ah[rr_b, o1])
                        d2h, d2l = _two_diff(max_h, ah[rr_b, o2])
                        gap1 = d1h + (d1l + (max_l - al[rr_b, o1]))
                        gap2 = d2h + (d2l + (max_l - al[rr_b, o2]))
                        m1 = 4.0 * err_n + 4.0 * eps64 * np.abs(d1h)
                        m2 = 4.0 * err_n + 4.0 * eps64 * np.abs(d2h)
                        cert_b = (
                            gate
                            & (np.abs(n_l) <= ah).all(axis=1)
                            & (max_h > 4.0 * err_n)
                            & np.isfinite(gap1) & np.isfinite(m1) & (gap1 > m1)
                            & np.isfinite(gap2) & np.isfinite(m2) & (gap2 > m2)
                        )
                        if cert_b.any():
                            idx_b = idx_nc[cert_b]
                            axes_b = (dr_b[cert_b, None, None] + np.array([1, 2])) % 3
                            idx_c_parts.append(idx_b)
                            a2_parts.append(np.take_along_axis(a[idx_b], axes_b, axis=2))
                            b2_parts.append(np.take_along_axis(b[idx_b], axes_b, axis=2))
                        rem_b = ~cert_b
                        if rem_b.any():
                            # Tier C: exact first-index argmax(|n(a)|) in 7-limb int64 so 45-degree
                            # voxel-normal ties (e.g. |n_y| == |n_z|) avoid exact Fraction fallback.
                            idx_rem = idx_nc[rem_b]
                            uh_r, ul_r = _two_diff(a[idx_rem, 1], a[idx_rem, 0])
                            vh_r, vl_r = _two_diff(a[idx_rem, 2], a[idx_rem, 0])
                            u_ir, zu_r, oku_r = _vec_to_exact_i64(uh_r, ul_r)
                            v_ir, zv_r, okv_r = _vec_to_exact_i64(vh_r, vl_r)
                            ok_cr = oku_r & okv_r
                            if ok_cr.any():
                                sc_r = idx_rem[ok_cr]
                                zero_uv = zu_r[ok_cr] | zv_r[ok_cr]
                                if zero_uv.any():
                                    z_rows = sc_r[zero_uv]
                                    overlap[z_rows] = False
                                    need_exact[z_rows] = False
                                nz_uv = ~zero_uv
                                if nz_uv.any():
                                    sc_nz = sc_r[nz_uv]
                                    U_r = u_ir[ok_cr][nz_uv]
                                    V_r = v_ir[ok_cr][nz_uv]
                                    abs_nx, sx_r = _limbs_abs(
                                        _minor2_limbs(U_r[:, 1], V_r[:, 2], U_r[:, 2], V_r[:, 1])
                                    )
                                    abs_ny, sy_r = _limbs_abs(
                                        _minor2_limbs(U_r[:, 2], V_r[:, 0], U_r[:, 0], V_r[:, 2])
                                    )
                                    abs_nz, sz_r = _limbs_abs(
                                        _minor2_limbs(U_r[:, 0], V_r[:, 1], U_r[:, 1], V_r[:, 0])
                                    )
                                    n_zero = (sx_r == 0) & (sy_r == 0) & (sz_r == 0)
                                    if n_zero.any():
                                        nz_rows = sc_nz[n_zero]
                                        overlap[nz_rows] = False
                                        need_exact[nz_rows] = False
                                    n_nz = ~n_zero
                                    if n_nz.any():
                                        sc_ok = sc_nz[n_nz]
                                        gt10_c = _limbs_cmp_abs(abs_ny, abs_nx) > 0
                                        dr_c = np.where(gt10_c, 1, 0)
                                        best_c = [
                                            np.where(gt10_c, abs_ny[k_l], abs_nx[k_l]) for k_l in range(7)
                                        ]
                                        gt2b_c = _limbs_cmp_abs(abs_nz, best_c) > 0
                                        dr_c = np.where(gt2b_c, 2, dr_c)[n_nz]
                                        axes_c = (dr_c[:, None, None] + np.array([1, 2])) % 3
                                        idx_c_parts.append(sc_ok)
                                        a2_parts.append(np.take_along_axis(a[sc_ok], axes_c, axis=2))
                                        b2_parts.append(np.take_along_axis(b[sc_ok], axes_c, axis=2))
            if idx_c_parts:
                if len(idx_c_parts) == 1:
                    idx_c = idx_c_parts[0]
                    a2_c = a2_parts[0]
                    b2_c = b2_parts[0]
                else:
                    idx_c = np.concatenate(idx_c_parts)
                    a2_c = np.concatenate(a2_parts, axis=0)
                    b2_c = np.concatenate(b2_parts, axis=0)
                k = len(idx_c)
                c_sep = np.zeros(k, dtype=bool)
                c_unc = np.zeros(k, dtype=bool)
                for tri, other in ((a2_c, b2_c), (b2_c, a2_c)):
                    area_sgn, area_dec = _orient2d_stage_b(tri[:, 0], tri[:, 1], tri[:, 2], stage_c=True)
                    c_sep |= area_dec & (area_sgn == 0)
                    c_unc |= ~area_dec
                    valid_tri = area_dec & (area_sgn != 0) & (~c_sep)
                    for i in range(3):
                        p = tri[:, i]
                        q = tri[:, (i + 1) % 3]
                        def_in = np.zeros(k, dtype=bool)
                        all_out = np.ones(k, dtype=bool)
                        for j in range(3):
                            w = other[:, j]
                            on_end = (w == p).all(axis=1) | (w == q).all(axis=1)
                            sgn_w, dec_w = _orient2d_stage_b(p, q, w, stage_c=True)
                            prod_s = sgn_w * area_sgn
                            def_in |= (~on_end) & dec_w & (prod_s > 0)
                            all_out &= on_end | (dec_w & (prod_s <= 0))
                        edge_sep = valid_tri & all_out
                        edge_not_sep = valid_tri & def_in
                        c_sep |= edge_sep
                        c_unc |= valid_tri & (~edge_sep) & (~edge_not_sep)
                if c_sep.any():
                    overlap[idx_c[c_sep]] = False
                    need_exact[idx_c[c_sep]] = False
                def_ov = (~c_sep) & (~c_unc)
                if def_ov.any():
                    overlap[idx_c[def_ov]] = True
                    need_exact[idx_c[def_ov]] = False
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
_NEAR_COPLANAR_CHUNK = 65_536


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


def _near_coplanar_tip_stage_b(
    tri_u: np.ndarray,
    tip_u: np.ndarray,
    ulp_u: np.ndarray,
    n_h: np.ndarray,
    n_l: np.ndarray,
    err_n: np.ndarray,
    gate_n: np.ndarray,
    n_cert_nz: np.ndarray,
    n_cert_zero: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized Stage-B double-double interval filter for ``_exact_tip_near_plane``.

    Returns ``(clear_rej_b, clear_acc_b)`` boolean arrays certifying exact verdicts
    matching ``_exact_tip_near_plane`` bit-for-bit; unresolved rows (both False) fall
    back to ``_exact_tip_near_plane``.

    Interval bound summary (``u = 2**-53``, ``eps64 = 2*u``, ``tiny64 = 2**-1022``):
      - Normal float64 results satisfy ``s / (1 + u) <= fl(s) <= s * (1 + u)``;
        sums/differences of non-negatives landing in the subnormal range are exact
        (Hauser's theorem), so monotone rounding preserves lower/upper bounds.
      - Under ``ok_dd`` (``_cross_dd`` gates + finite positive ``err_det``),
        ``_cross_dd`` bounds componentwise error by ``err = 256 * eps64**2 * scale2``
        (actual ``<= 9 * eps64**2 * scale2``) and ``_orient3d_stage_b`` bounds
        ``|det* - (det_h + det_l)|`` by ``err_det = 4096 * eps64**2 * scale3``
        (actual ``<= 96 * eps64**2 * scale3``). All error floors are strictly normal
        (``>= 2**-896 >> tiny64``).
      - ``[ad_lo, ad_hi]`` encloses ``|det*|`` and ``[sens_lo, sens_hi]`` encloses
        ``sens* = (|n*|_1 + |c2*|_1 + |c3*|_1) * ulp`` (addition tree depth 4 for
        ``H_f``, ``L_f``; ``tiny64`` slack absorbs subnormal product quantization
        ``<= 2**-1075``).
      - ``_SHARED_COPLANAR_ULPS == 4.0 == 2**2`` scales binary64 values with zero
        rounding error when finite, so ``fin_b & (ad_lo > lim_hi_dd)`` certifies
        ``|det*| > 4 * sens*`` and ``fin_b & n_cert_nz & (ad_hi <= lim_lo_dd)``
        certifies ``n* != 0`` and ``|det*| <= 4 * sens*``.
    """
    m = len(tri_u)
    clear_rej_b = np.zeros(m, dtype=bool)
    clear_acc_b = np.zeros(m, dtype=bool)
    if m == 0:
        return clear_rej_b, clear_acc_b
    assert _SHARED_COPLANAR_ULPS == 4.0
    eps64 = float(np.finfo(np.float64).eps)
    tiny64 = float(np.finfo(np.float64).tiny)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        # Fast exit 1: certified exact zero normal -> no plane -> False.
        clear_rej_b |= n_cert_zero

        # Fast exit 2: tip has coincident float64 coordinates with a triangle vertex
        # (distinct vertex ID, where wm == 0 fails _DD_COMP_MIN). Over Q, det* == 0
        # and sens* >= |n*|_1 * ulp > 0 whenever n* != 0 and ulp > 0 is finite.
        ok_ulp = np.isfinite(ulp_u) & (ulp_u > 0.0)
        eq_tip = (
            (tip_u == tri_u[:, 0]).all(axis=1)
            | (tip_u == tri_u[:, 1]).all(axis=1)
            | (tip_u == tri_u[:, 2]).all(axis=1)
        )
        act_eq = (~n_cert_zero) & n_cert_nz & ok_ulp & eq_tip
        clear_acc_b |= act_eq

        sub = np.flatnonzero((~n_cert_zero) & n_cert_nz & ok_ulp & (~eq_tip))
        if sub.size:
            a = tri_u[sub, 0]
            b = tri_u[sub, 1]
            c = tri_u[sub, 2]
            d = tip_u[sub]
            det_h, det_l, err_det, _, _ = _orient3d_stage_b(a, b, c, d, stage_c=False)
            c2_h, c2_l, err_c2, gate_c2 = _cross_dd(a, c, d)
            c3_h, c3_l, err_c3, gate_c3 = _cross_dd(a, d, b)

            gate_n_s = gate_n[sub]
            ok_dd = (
                gate_n_s & gate_c2 & gate_c3
                & np.isfinite(det_h) & np.isfinite(det_l)
                & np.isfinite(err_det) & (err_det > 0.0)
            )
            ah = np.abs(det_h)
            al = np.abs(det_l)
            rad_det = (1.0 + 2.0 * eps64) * (al + err_det)
            ad_hi = (1.0 + 2.0 * eps64) * (ah + rad_det)
            ad_lo = np.where(ah > rad_det, (1.0 - eps64) * (ah - rad_det), 0.0)

            nh_s = n_h[sub]
            nl_s = n_l[sub]
            en_s = err_n[sub]
            ulp_s = ulp_u[sub]

            def _l1_3(v: np.ndarray) -> np.ndarray:
                return (np.abs(v[:, 0]) + np.abs(v[:, 1])) + np.abs(v[:, 2])

            H_f = (_l1_3(nh_s) + _l1_3(c2_h)) + _l1_3(c3_h)
            L_f = (_l1_3(nl_s) + _l1_3(c2_l)) + _l1_3(c3_l)
            E_f = 3.0 * ((en_s + err_c2) + err_c3)
            rad_S = (1.0 + 4.0 * eps64) * (L_f + E_f)
            S_hi = (1.0 + 4.0 * eps64) * (H_f + rad_S)
            H_lo = (1.0 - 3.0 * eps64) * H_f
            S_lo = np.where(H_lo > rad_S, (1.0 - eps64) * (H_lo - rad_S), 0.0)

            sens_hi = (1.0 + 2.0 * eps64) * (S_hi * ulp_s) + tiny64
            sens_lo = np.maximum(0.0, (1.0 - eps64) * (S_lo * ulp_s) - tiny64)

            lim_lo_dd = _SHARED_COPLANAR_ULPS * sens_lo
            lim_hi_dd = _SHARED_COPLANAR_ULPS * sens_hi
            fin_b = ok_dd & np.isfinite(ad_hi) & np.isfinite(lim_hi_dd)

            clear_rej_b[sub] = fin_b & (ad_lo > lim_hi_dd)
            clear_acc_b[sub] = fin_b & n_cert_nz[sub] & (ad_hi <= lim_lo_dd)
    return clear_rej_b, clear_acc_b


def _near_coplanar_shared(t1: np.ndarray, t2: np.ndarray, fa: np.ndarray, fb: np.ndarray) -> np.ndarray:
    """Pairs whose non-shared tips lie within input precision of the other face plane.

    Covers both shared-simplex folds (shared vertex/edge) and disjoint-vertex
    pairs (every one of the six tips must be near the other plane). Only selects
    pairs for the strict positive-area 2D overlap test; it never reports a hit by
    itself, so a clean flat fan, flat edge neighbour or separated sheet stays clean.
    Tips are tested one at a time on the shrinking survivor set (same verdict as
    testing all six, but most broad-phase pairs are rejected by the first tip).

    Wave19-Geom R2 (P1-1) & S2-5: ``n`` and ``det`` are float64 expressions that
    cancel catastrophically on rotated slivers and tilted flat caps (error ~
    eps*L^3 vs a 1-ulp sensitivity ~ ulp*L*h). Like ``_tri_tri``/``_coplanar_overlap``
    the verdict uses a staged filter: Stage-A float64 error bounds decide clear
    accept/reject vectorized, Stage-B double-double interval bounds with a lazy
    per-(chunk, side) normal cache decide nearly all remaining tips, and only
    residual boundary/out-of-gate tips fall back to exact ``Fraction`` arithmetic.
    """
    m = len(t1)
    near = np.zeros(m, dtype=bool)
    if m == 0:
        return near
    eps64 = float(np.finfo(np.float64).eps)
    tiny64 = float(np.finfo(np.float64).tiny)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        for start in range(0, m, _NEAR_COPLANAR_CHUNK):
            stop = min(start + _NEAR_COPLANAR_CHUNK, m)
            t1_c = t1[start:stop]
            t2_c = t2[start:stop]
            fa_c = fa[start:stop]
            fb_c = fb[start:stop]
            match = fa_c[:, :, None] == fb_c[:, None, :]
            shared_a = match.any(axis=2)
            shared_b = match.any(axis=1)
            scale = np.maximum(np.abs(t1_c).max(axis=(1, 2)), np.abs(t2_c).max(axis=(1, 2)))
            idx = np.flatnonzero(np.isfinite(scale))
            for side in (0, 1):
                if not idx.size:
                    break
                tri_all, other_all, osh_all = (t1_c, t2_c, shared_b) if side == 0 else (t2_c, t1_c, shared_a)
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
                nh_c = nl_c = en_c = gn_c = nz_c = zero_c = ready_c = None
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
                    tip_chk = other_all[rows, k]
                    rel = tip_chk - t0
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
                    unc = np.flatnonzero(~clear_rej & ~clear_acc)
                    if unc.size:
                        u_rows = chk[unc]
                        if ready_c is None:
                            n_tri = len(tri)
                            nh_c = np.zeros((n_tri, 3), dtype=np.float64)
                            nl_c = np.zeros((n_tri, 3), dtype=np.float64)
                            en_c = np.full(n_tri, np.inf, dtype=np.float64)
                            gn_c = np.zeros(n_tri, dtype=bool)
                            nz_c = np.zeros(n_tri, dtype=bool)
                            zero_c = np.zeros(n_tri, dtype=bool)
                            ready_c = np.zeros(n_tri, dtype=bool)
                        need = u_rows[~ready_c[u_rows]]
                        if need.size:
                            nh, nl, en, gn = _cross_dd(tri[need, 0], tri[need, 1], tri[need, 2])
                            nz = (~n_unc[need]) | (gn & (np.abs(nh).max(axis=1) > en))
                            zero = np.zeros(len(need), dtype=bool)
                            rem_n = np.flatnonzero(~nz)
                            if rem_n.size:
                                rn = need[rem_n]
                                is_nz_bc, dec_bc = _cross_nonzero_stage_bc(
                                    tri[rn, 0], tri[rn, 1], tri[rn, 2],
                                )
                                nz[rem_n] = dec_bc & is_nz_bc
                                zero[rem_n] = dec_bc & (~is_nz_bc)
                            nh_c[need] = nh
                            nl_c[need] = nl
                            en_c[need] = en
                            gn_c[need] = gn
                            nz_c[need] = nz
                            zero_c[need] = zero
                            ready_c[need] = True
                            if zero.any():
                                keep[need[zero]] = False
                        clear_rej_b, clear_acc_b = _near_coplanar_tip_stage_b(
                            tri[u_rows],
                            tip_chk[unc],
                            ulp[unc],
                            nh_c[u_rows],
                            nl_c[u_rows],
                            en_c[u_rows],
                            gn_c[u_rows],
                            nz_c[u_rows],
                            zero_c[u_rows],
                        )
                        tip_ok[unc[clear_acc_b]] = True
                        rem = unc[(~clear_rej_b) & (~clear_acc_b)]
                        for j in rem.tolist():
                            tip_ok[j] = _exact_tip_near_plane(tri[chk[j]], tip_chk[j], float(ulp[j]))
                    keep[chk[~tip_ok]] = False
                idx = idx[keep]
            if idx.size:
                near[start + idx] = True
    return near


def self_intersections(v: np.ndarray, f: np.ndarray, *, query: Optional[np.ndarray] = None,
                       eps: Optional[float] = None, return_pairs: bool = False, backend: str = "auto",
                       check_patch: bool = False):
    """Số cặp tam giác không kề nhau cắt nhau (``query`` = chỉ số mặt; chỉ xét cặp có ít nhất 1 mặt trong đó).

    Trả ``(n_hits, n_coplanar_overlaps_candidate)`` hoặc thêm mảng cặp khi ``return_pairs``. ``backend``: ``"auto"`` (ưu tiên
    C++17 native ``ivn_selfint`` khi sẵn có và ``IVN_USE_NATIVE_CPP`` không bị tắt, gồm cả truy vấn ``query`` subset khi
    thư viện xuất ``ivn_selfint_detect_subset``; nếu không thì VTK C++
    nếu có VÀ ``query`` chỉ là phần nhỏ (<= 25 %) của lưới; quét toàn lưới dùng lưới băm NumPy vì nhanh hơn - đo A11-18),
    ``"cpp"``, ``"vtk"``, ``"numpy"``, ``"bvh"``. Với ``check_patch=True``, kiểm cả cặp chung đỉnh và tính cả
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
    resolved = resolve_backend(backend)
    native_avail = False
    native_lib_path: Optional[str] = None
    if backend == "cpp":
        native_avail, native_lib_path = _probe_selfint_backend(strict=True)
    elif backend == "auto":
        native_avail, native_lib_path = _probe_selfint_backend(strict=False)
    if not len(f):
        return (0, 0, np.empty((0, 2), dtype=np.int64)) if return_pairs else (0, 0)
    if native_avail and backend in ("cpp", "auto"):
        native_res = _run_native_selfint(
            v,
            f,
            float(eps),
            bool(check_patch),
            bool(return_pairs),
            native_lib_path,
            query=q,
            strict=(backend == "cpp"),
        )
        if native_res is not None:
            _log_selfint_backend("cpp_selfint_subset" if q is not None else "cpp_selfint")
            return native_res
    use_vtk = resolved == "vtk"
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
        _log_selfint_backend("bvh")
        pairs = _BoundsTree(tri)._pairs(q, eps)
    elif use_vtk:
        _log_selfint_backend("vtk")
        pairs = _candidate_pairs_vtk(v, f, q, eps)
    else:
        _log_selfint_backend("numpy")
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
                h[c] = _coplanar_overlap(tri[pp[c, 0]], tri[pp[c, 1]], exact_coplanar_rows=True)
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
