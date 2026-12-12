"""A11-10: phát hiện tự cắt của lưới tam giác (numpy thuần, không phụ thuộc VTK).

Broadphase = lưới đều băm hộp bao (tam giác quá lớn được chia 4 chỉ để băm); narrowphase = Möller (1997)
tam giác-tam giác, vector hóa. Cặp chung đỉnh (kề nhau) bị bỏ qua; cặp đồng phẳng không tính là cắt
(``n_coplanar`` báo riêng). Dùng cho :func:`ivn.ios_close.close_open_scan` (fail closed) và chẩn đoán.

A11-18: broadphase thứ hai bằng VTK C++ (``vtkStaticCellLocator.FindCellsWithinBounds``: hộp bao của TỪNG mặt truy vấn so với
cây ô tĩnh của toàn lưới, kể cả tam giác khổng lồ của mảnh vá) rồi cùng narrowphase Möller. Khi có ``query`` (cách dùng của
``close_open_scan``: chỉ mặt vá) việc quét lưới băm toàn bộ lưới bị bỏ -> nhanh hơn nhiều; narrowphase giữ nguyên nên kết quả
(số cắt, đồng phẳng, cặp) trùng backend NumPy (zero false-negative: mọi cặp có hộp bao giao nhau đều là ứng viên). Không có VTK
-> rơi về NumPy (``backend="auto"``).
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

MAX_CELLS_PER_PIECE = 64
BACKENDS = ("auto", "vtk", "numpy")


def vtk_available() -> bool:
    try:
        from vtkmodules.vtkCommonDataModel import vtkStaticCellLocator, vtkPolyData  # noqa: F401
    except Exception:  # noqa: BLE001 - thiếu gói/thư viện native
        return False
    return True


def resolve_backend(backend: str = "auto") -> str:
    """Backend thực dùng cho broadphase: ``"vtk"`` hoặc ``"numpy"``."""
    if backend not in BACKENDS:
        raise ValueError("backend: một trong %s" % (BACKENDS,))
    if backend == "numpy":
        return "numpy"
    if vtk_available():
        return "vtk"
    if backend == "vtk":
        raise ValueError("backend='vtk' nhưng không import được vtk (chỉ có trong runtime Slicer)")
    return "numpy"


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


def _candidate_pairs(tri: np.ndarray, query: Optional[np.ndarray]) -> np.ndarray:
    n = tri.shape[0]
    ext = (tri.max(axis=1) - tri.min(axis=1)).max(axis=1)
    h = float(max(np.median(ext) * 2.0, 1e-6))
    ptri, owner = _pieces(tri, np.arange(n, dtype=np.int64), h)
    lo = ptri.min(axis=1)
    hi = ptri.max(axis=1)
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
    order = np.argsort(key, kind="stable")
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


def _tri_tri(t1: np.ndarray, t2: np.ndarray, eps: float) -> Tuple[np.ndarray, np.ndarray]:
    """Möller: trả (cắt, đồng phẳng) cho từng cặp (m,3,3)."""
    a0, a1, a2 = t1[:, 0], t1[:, 1], t1[:, 2]
    b0, b1, b2 = t2[:, 0], t2[:, 1], t2[:, 2]
    n1 = np.cross(a1 - a0, a2 - a0)
    n2 = np.cross(b1 - b0, b2 - b0)
    l1 = np.linalg.norm(n1, axis=1)
    l2 = np.linalg.norm(n2, axis=1)
    ok = (l1 > 0) & (l2 > 0)
    l1 = np.where(ok, l1, 1.0)
    l2 = np.where(ok, l2, 1.0)
    d2 = np.einsum("mj,mkj->mk", n1, t2 - a0[:, None, :]) / l1[:, None]   # t2 tới mặt phẳng t1
    d1 = np.einsum("mj,mkj->mk", n2, t1 - b0[:, None, :]) / l2[:, None]
    d2 = np.where(np.abs(d2) <= eps, 0.0, d2)
    d1 = np.where(np.abs(d1) <= eps, 0.0, d1)
    sep = ((d2 > 0).all(1) | (d2 < 0).all(1) | (d1 > 0).all(1) | (d1 < 0).all(1))
    cop = (d2 == 0).all(1) | (d1 == 0).all(1)
    D = np.cross(n1, n2)
    ax = np.abs(D).argmax(axis=1)
    r = np.arange(len(t1))

    def interval(t, d):
        # chiếu lên ax; cạnh cắt mặt phẳng (tọa độ giao tuyến)
        p = t[r[:, None], np.arange(3)[None, :], ax[:, None]]
        vals = []
        for i in range(3):
            j = (i + 1) % 3
            den = d[:, i] - d[:, j]
            cross = (d[:, i] * d[:, j] < 0) | (d[:, i] == 0)
            tt = np.where(den != 0, d[:, i] / np.where(den == 0, 1.0, den), 0.0)
            pt = p[:, i] + (p[:, j] - p[:, i]) * tt
            vals.append(np.where(cross, pt, np.nan))
        v = np.stack(vals, axis=1)
        return np.nanmin(np.where(np.isnan(v), np.inf, v), axis=1), np.nanmax(np.where(np.isnan(v), -np.inf, v), axis=1)

    lo1, hi1 = interval(t1, d1)
    lo2, hi2 = interval(t2, d2)
    hit = (~sep) & (~cop) & ok & (np.maximum(lo1, lo2) < np.minimum(hi1, hi2) - eps)
    # hai tam giác gần đồng phẳng (làm tròn float32 trên mặt phẳng lưới) cho giao tuyến D = n1 x n2 suy biến: khoảng chiếu rác có thể trùng nhau dù hai hộp bao rời hẳn.
    # Hộp bao không giao (đệm eps) thì KHÔNG thể cắt nhau: loại các "trúng" giả đó (không bao giờ loại cắt thật).
    bl1, bh1 = t1.min(axis=1), t1.max(axis=1)
    bl2, bh2 = t2.min(axis=1), t2.max(axis=1)
    hit &= (bl1 <= bh2 + eps).all(axis=1) & (bl2 <= bh1 + eps).all(axis=1)
    return hit, cop & ~sep & ok


def self_intersections(v: np.ndarray, f: np.ndarray, *, query: Optional[np.ndarray] = None,
                       eps: Optional[float] = None, return_pairs: bool = False, backend: str = "auto"):
    """Số cặp tam giác không kề nhau cắt nhau (``query`` = chỉ số mặt; chỉ xét cặp có ít nhất 1 mặt trong đó).

    Trả ``(n_hits, n_coplanar_overlaps_candidate)`` hoặc thêm mảng cặp khi ``return_pairs``. ``backend``: ``"auto"`` (VTK C++
    nếu có VÀ ``query`` chỉ là phần nhỏ (<= 25 %) của lưới; quét toàn lưới dùng lưới băm NumPy vì nhanh hơn - đo A11-18),
    ``"vtk"``, ``"numpy"`` (ép; xem :func:`resolve_backend`)."""
    f = np.asarray(f, dtype=np.int64)
    v = np.asarray(v, dtype=np.float64)
    tri = v[f]
    if eps is None:
        eps = 1e-9 * float(max((v.max(axis=0) - v.min(axis=0)).max(), 1.0))
    q = None if query is None else np.asarray(query, dtype=np.int64)
    use_vtk = resolve_backend(backend) == "vtk"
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
    if use_vtk:
        pairs = _candidate_pairs_vtk(v, f, q, 1e-9 * float(max((v.max(axis=0) - v.min(axis=0)).max(), 1.0)))
    else:
        pairs = _candidate_pairs(tri, q)
    if len(pairs):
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
        hits.append(pp[h])
        cops += int(c.sum())
    hp = np.concatenate(hits) if hits else np.zeros((0, 2), dtype=np.int64)
    if return_pairs:
        return int(len(hp)), cops, hp
    return int(len(hp)), cops
