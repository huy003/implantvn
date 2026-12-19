"""Differential parity, edge-case, and SE(3) invariance tests for S3-PERF-12.

Covers exact (bit-exact / <=1e-12) speedups in ``ivn.ios_close`` and
``ivn.guide_pipeline._undirected_boundary_edges``.
"""
from __future__ import annotations

import math
import os
from typing import List, Optional, Tuple

import numpy as np
import pytest

from ivn import guide_pipeline as gp
from ivn import ios_close as ic


# ---------------------------------------------------------------------------
# Reference implementations (pre-S3-PERF-12 semantics)
# ---------------------------------------------------------------------------
def _ref_weld_exact(v: np.ndarray, f: np.ndarray) -> Tuple[np.ndarray, np.ndarray, int]:
    u, inv = np.unique(v, axis=0, return_inverse=True)
    inv = np.asarray(inv).reshape(-1)
    w = f if u.shape[0] == v.shape[0] else inv[f]
    bad = (w[:, 0] == w[:, 1]) | (w[:, 1] == w[:, 2]) | (w[:, 0] == w[:, 2])
    n_bad = int(bad.sum())
    if u.shape[0] == v.shape[0] and n_bad == 0:
        return v, f, 0
    return u, np.ascontiguousarray(w[~bad]), n_bad


def _ref_refine_long_interior_edges(
    v: np.ndarray,
    f: np.ndarray,
    start: int,
    max_edge: float,
    labels: Optional[np.ndarray] = None,
):
    head, tail = f[:start], f[start:]
    pts = [v]
    for _ in range(40):
        if tail.shape[0] == 0:
            break
        vv = np.vstack(pts) if len(pts) > 1 else pts[0]
        e = np.concatenate([tail[:, [0, 1]], tail[:, [1, 2]], tail[:, [2, 0]]])
        key = np.sort(e, axis=1)
        k1 = key[:, 0].astype(np.int64) * vv.shape[0] + key[:, 1].astype(np.int64)
        uk, cnt = np.unique(k1, return_counts=True)
        interior = {int(k) for k in uk[cnt == 2]}
        ln = np.linalg.norm(vv[key[:, 0]] - vv[key[:, 1]], axis=1)
        ta, tb, tc = vv[tail[:, 0]], vv[tail[:, 1]], vv[tail[:, 2]]
        emax2 = np.max(np.stack([np.einsum("ij,ij->i", x, x) for x in (tb - ta, tc - tb, ta - tc)]), axis=0)
        deg = np.linalg.norm(np.cross(tb - ta, tc - ta), axis=1) <= 1e-4 * np.maximum(emax2, 1e-30)
        bad_keys = {int(k) for k in k1[np.tile(deg, 3)]}
        long_keys = {int(k) for k, l in zip(k1, ln) if l > max_edge and int(k) in interior and int(k) not in bad_keys}
        if not long_keys:
            break
        mid = {}
        newp: List[np.ndarray] = []
        n_now = vv.shape[0]
        for k in sorted(long_keys):
            a, b = divmod(k, n_now)
            mid[k] = n_now + len(newp)
            newp.append(0.5 * (vv[a] + vv[b]))
        pts.append(np.asarray(newp))
        out = []
        counts = []
        for tri in tail.tolist():
            before = len(out)
            m = []
            for j in range(3):
                a, b = tri[j], tri[(j + 1) % 3]
                m.append(mid.get(min(a, b) * n_now + max(a, b)))
            ns = [j for j in range(3) if m[j] is not None]
            if not ns:
                out.append(tri)
            elif len(ns) == 3:
                a, b, c = tri
                out += [[a, m[0], m[2]], [m[0], b, m[1]], [m[2], m[1], c], [m[0], m[1], m[2]]]
            elif len(ns) == 2:
                j0 = [j for j in range(3) if m[j] is None][0]
                p0, p1, p2 = tri[j0], tri[(j0 + 1) % 3], tri[(j0 + 2) % 3]
                m12, m20 = m[(j0 + 1) % 3], m[(j0 + 2) % 3]
                out += [[m12, p2, m20], [p0, p1, m12], [p0, m12, m20]]
            else:
                j = ns[0]
                p0, p1, p2 = tri[j], tri[(j + 1) % 3], tri[(j + 2) % 3]
                out += [[p0, m[j], p2], [m[j], p1, p2]]
            counts.append(len(out) - before)
        tail = np.asarray(out, dtype=np.int64)
        if labels is not None:
            labels = np.repeat(labels, counts)
    vout = np.vstack(pts) if len(pts) > 1 else v
    if labels is None:
        return vout, np.vstack([head, tail])
    return vout, np.vstack([head, tail]), labels


def _ref_boundary_directed_edges(f: np.ndarray, nv: int) -> List[Tuple[int, int]]:
    if len(f) == 0:
        return []
    d = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    k = d[:, 0].astype(np.int64) * nv + d[:, 1].astype(np.int64)
    rk = d[:, 1].astype(np.int64) * nv + d[:, 0].astype(np.int64)
    return [(int(a), int(b)) for a, b in d[~np.isin(k, rk)].tolist()]


def _ref_undirected_boundary_edges(f: np.ndarray) -> List[Tuple[int, int]]:
    if len(f) == 0:
        return []
    edges = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    undir = np.sort(edges, axis=1)
    _, idx, counts = np.unique(undir, axis=0, return_index=True, return_counts=True)
    return sorted((int(a), int(b)) for a, b in edges[idx[counts == 1]].tolist())


def _random_rotation(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def _octahedron() -> Tuple[np.ndarray, np.ndarray]:
    v = np.array(
        [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],
        dtype=np.float64,
    )
    f = np.array(
        [
            [0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4],
            [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5],
        ],
        dtype=np.int64,
    )
    return v, f


def _open_hemisphere(r: float = 10.0, n_lat: int = 8, n_lon: int = 16) -> Tuple[np.ndarray, np.ndarray]:
    pts = [[0.0, 0.0, r]]
    for i in range(1, n_lat + 1):
        phi = 0.5 * math.pi * i / n_lat
        sp, cp = math.sin(phi), math.cos(phi)
        for j in range(n_lon):
            th = 2.0 * math.pi * j / n_lon
            pts.append([r * sp * math.cos(th), r * sp * math.sin(th), r * cp])
    v = np.asarray(pts, dtype=np.float64)
    faces = []
    for j in range(n_lon):
        faces.append([0, 1 + j, 1 + (j + 1) % n_lon])
    for i in range(n_lat - 1):
        r0 = 1 + i * n_lon
        r1 = 1 + (i + 1) * n_lon
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            faces.append([r0 + j, r1 + j, r1 + jn])
            faces.append([r0 + j, r1 + jn, r0 + jn])
    return v, np.asarray(faces, dtype=np.int64)


# ---------------------------------------------------------------------------
# 1. _weld_exact differential & edge-case tests
# ---------------------------------------------------------------------------
def test_weld_exact_bit_exact_ties_and_signed_zeros():
    rng = np.random.default_rng(123)
    # Build vertices with adjacent equal-x tie runs, triple duplicates, and +/-0.0.
    base = np.array(
        [
            [-0.0, 1.0, 2.0],
            [0.0, 1.0, 2.0],
            [0.0, -0.0, 0.0],
            [-0.0, 0.0, -0.0],
            [1.0, 3.0, -5.0],
            [1.0, 2.0, 9.0],
            [1.0, 2.0, 9.0],
            [1.0, 2.0, -1.0],
            [1.0 + 1e-15, -10.0, 0.0],
            [1.0 + 1e-15, -10.0, -0.0],
            [1.0 + 1e-15, -10.0, 0.0],
            [np.inf, 0.0, 0.0],
            [-np.inf, 0.0, 0.0],
            [1.0, 2.0, 9.0],
        ],
        dtype=np.float64,
    )
    extra = rng.choice([0.0, 1.0, 2.0, 3.0], size=(80, 3)).astype(np.float64)
    v = np.vstack([base, extra])
    f = rng.integers(0, v.shape[0], size=(120, 3), dtype=np.int64)
    v_copy, f_copy = v.copy(), f.copy()

    u_ref, w_ref, bad_ref = _ref_weld_exact(v, f)
    u_got, w_got, bad_got = ic._weld_exact(v, f)

    assert bad_got == bad_ref
    assert np.array_equal(u_got, u_ref)
    assert np.array_equal(w_got, w_ref)
    # Signed-zero ties keep the first occurrence's sign bits deterministically (np.unique uses unstable sort).
    v_norm = np.where(v == 0.0, 0.0, v)
    for row_i in range(u_got.shape[0]):
        first = int(np.flatnonzero(np.all(v_norm == np.where(u_got[row_i] == 0.0, 0.0, u_got[row_i]), axis=1))[0])
        assert np.array_equal(np.signbit(u_got[row_i]), np.signbit(v[first]))
    assert np.array_equal(v, v_copy) and np.signbit(v).tolist() == np.signbit(v_copy).tolist()
    assert np.array_equal(f, f_copy)


@pytest.mark.parametrize(
    "rows",
    [
        [[0.0, 1.0, 2.0], [-0.0, 1.0, 2.0], [0.0, 1.0, 3.0]],
        [[-0.0, 1.0, 2.0], [0.0, 1.0, 2.0], [0.0, 1.0, 3.0]],
        [[1.0, 0.0, -0.0], [1.0, -0.0, 0.0], [2.0, 0.0, 0.0]],
        [[1.0, -0.0, 0.0], [1.0, 0.0, -0.0], [2.0, 0.0, 0.0]],
        [[np.nan, 0.0, 0.0], [np.nan, 0.0, 0.0], [0.0, 1.0, 2.0]],
        [[np.nan, 0.0, 0.0], [0.0, 1.0, 2.0], [0.0, 1.0, 2.0]],
        [[1.0, 2.0, 3.0]],
    ],
)
def test_weld_exact_special_floats_match_reference(rows):
    v = np.asarray(rows, dtype=np.float64)
    f = np.array([[0, min(1, len(v) - 1), min(2, len(v) - 1)]], dtype=np.int64)
    u_ref, w_ref, bad_ref = _ref_weld_exact(v, f)
    u_got, w_got, bad_got = ic._weld_exact(v, f)
    assert bad_got == bad_ref
    assert u_got.shape == u_ref.shape
    assert np.array_equal(np.isnan(u_got), np.isnan(u_ref))
    fin = ~np.isnan(u_ref)
    assert np.array_equal(u_got[fin], u_ref[fin])
    assert np.array_equal(np.signbit(u_got[fin]), np.signbit(u_ref[fin]))
    assert np.array_equal(w_got, w_ref)


def test_weld_exact_non_float64_empty_faces_and_degenerate_unique_verts():
    v_f32 = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 0]], dtype=np.float32)
    f = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    u_ref, w_ref, b_ref = _ref_weld_exact(v_f32, f)
    u_got, w_got, b_got = ic._weld_exact(v_f32, f)
    assert b_got == b_ref and np.array_equal(u_got, u_ref) and np.array_equal(w_got, w_ref)

    # Empty faces
    v_ok = np.array([[2.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
    f_empty = np.empty((0, 3), dtype=np.int64)
    u_ref, w_ref, b_ref = _ref_weld_exact(v_ok, f_empty)
    u_got, w_got, b_got = ic._weld_exact(v_ok, f_empty)
    assert b_got == b_ref == 0 and np.array_equal(u_got, u_ref) and w_got.shape == (0, 3)

    # Unique vertices (unsorted) with pre-existing degenerate face: keep v unscrambled!
    v_uniq = np.array([[5.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 1.0, 0.0]], dtype=np.float64)
    f_deg = np.array([[0, 1, 2], [0, 0, 2]], dtype=np.int64)
    u_got, w_got, b_got = ic._weld_exact(v_uniq, f_deg)
    assert b_got == 1
    assert np.array_equal(u_got, v_uniq)
    assert np.array_equal(w_got, np.array([[0, 1, 2]], dtype=np.int64))


def test_weld_exact_se3_1500mm_invariance():
    rng = np.random.default_rng(7)
    base = rng.uniform(-20.0, 20.0, size=(300, 3))
    dup_idx = rng.integers(0, 300, size=40)
    v = np.vstack([base, base[dup_idx]])
    f = rng.integers(0, v.shape[0], size=(500, 3), dtype=np.int64)
    u0, w0, b0 = ic._weld_exact(v, f)

    R = _random_rotation(99)
    t = np.array([1500.0, -800.0, 600.0], dtype=np.float64)
    v_moved = v @ R.T + t
    u1, w1, b1 = ic._weld_exact(v_moved, f)
    assert u1.shape[0] == u0.shape[0]
    assert b1 == b0
    assert w1.shape == w0.shape
    # Verify mapped edge lengths are preserved to <=1e-12 after SE(3) + 1500mm shift.
    l0 = np.linalg.norm(u0[w0[:, 1]] - u0[w0[:, 0]], axis=1)
    l1 = np.linalg.norm(u1[w1[:, 1]] - u1[w1[:, 0]], axis=1)
    assert np.allclose(np.sort(l0), np.sort(l1), atol=1e-11, rtol=0.0)


# ---------------------------------------------------------------------------
# 2. refine_long_interior_edges differential & invariant tests
# ---------------------------------------------------------------------------
def test_refine_long_interior_edges_bit_exact_all_split_cases():
    # Planar grid with mixed short/long edges + degenerate triangle + non-manifold edge + head faces.
    v = np.array(
        [
            [0.0, 0.0, 0.0],   # 0
            [4.0, 0.0, 0.0],   # 1
            [0.0, 4.0, 0.0],   # 2
            [4.0, 4.0, 0.0],   # 3
            [8.0, 0.0, 0.0],   # 4
            [8.0, 4.0, 0.0],   # 5
            [1.0, 0.0, 0.0],   # 6 (near-collinear degenerate triangle with 0-1)
            [0.0, 0.0, 1.0],   # 7 (head tetra apex)
            [4.0, 0.0, 2.0],   # 8 (third fin on non-manifold edge)
        ],
        dtype=np.float64,
    )
    f = np.array(
        [
            [0, 7, 1],  # head (start=1)
            [0, 1, 2],  # tail: 3-edge/2-edge splits
            [1, 3, 2],
            [1, 4, 3],
            [4, 5, 3],
            [0, 6, 1],  # degenerate (collinear) blocks edge (0,1)
            [2, 3, 8],  # non-manifold triple on edge (2,3)
            [3, 2, 8],
        ],
        dtype=np.int64,
    )
    labels = np.array([10, 11, 12, 13, 14, 15, 16], dtype=np.int64)
    v_copy, f_copy, l_copy = v.copy(), f.copy(), labels.copy()

    vr, fr, lr = _ref_refine_long_interior_edges(v, f, 1, 1.5, labels)
    vg, fg, lg = ic.refine_long_interior_edges(v, f, 1, 1.5, labels)
    assert np.array_equal(vg, vr)
    assert np.array_equal(fg, fr)
    assert np.array_equal(lg, lr)
    assert np.array_equal(v, v_copy) and np.array_equal(f, f_copy) and np.array_equal(labels, l_copy)

    # Pure 1/2/3-edge split without degenerate/non-manifold faces.
    v_clean = np.array(
        [[0, 0, 0], [5, 0, 0], [0, 5, 0], [5, 5, 0], [1.2, 2.5, 0], [1.6, 2.5, 0]],
        dtype=np.float64,
    )
    f_clean = np.array([[0, 1, 2], [1, 3, 2], [0, 4, 2], [4, 5, 2]], dtype=np.int64)
    vr2, fr2 = _ref_refine_long_interior_edges(v_clean, f_clean, 0, 1.5)
    vg2, fg2 = ic.refine_long_interior_edges(v_clean, f_clean, 0, 1.5)
    assert np.array_equal(vg2, vr2)
    assert np.array_equal(fg2, fr2)


def test_refine_long_interior_edges_fallback_and_edge_dtypes(monkeypatch):
    v0 = np.array([[0, 0, 0], [10, 0, 0], [0, 10, 0], [10, 10, 0.0]], dtype=np.float64)
    f0 = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int32)
    lab0 = np.array([1, 2], dtype=np.int64)
    vr, fr, lr = _ref_refine_long_interior_edges(v0, f0, 0, 1.5, lab0)

    # Test int64-packed path with int32 faces
    vg, fg, lg = ic.refine_long_interior_edges(v0, f0, 0, 1.5, lab0)
    assert np.array_equal(vg, vr) and np.array_equal(fg, fr) and np.array_equal(lg, lr)

    # Test lexsort fallback path (no packing)
    monkeypatch.setattr(ic, "_MAX_PACK_NV", 0)
    vf, ff, lf = ic.refine_long_interior_edges(v0, f0, 0, 1.5, lab0)
    assert np.array_equal(vf, vr) and np.array_equal(ff, fr) and np.array_equal(lf, lr)
    monkeypatch.undo()

    # Exact max_edge boundary, NaN max_edge, start == len(f), integer vertices, float32 vertices
    v_eq = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0], [2, 2, 0]], dtype=np.int64)
    f_eq = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int64)
    diag = math.sqrt(8.0)
    v_nan, f_nan = ic.refine_long_interior_edges(v_eq, f_eq, 0, float("nan"))
    assert v_nan is v_eq and np.array_equal(f_nan, f_eq)
    v_b, f_b = ic.refine_long_interior_edges(v_eq, f_eq, 0, diag)
    assert v_b is v_eq and np.array_equal(f_b, f_eq)
    vr_int, fr_int = _ref_refine_long_interior_edges(v_eq, f_eq, 0, 1.5)
    vg_int, fg_int = ic.refine_long_interior_edges(v_eq, f_eq, 0, 1.5)
    assert vg_int.dtype == np.float64 and np.array_equal(vg_int, vr_int) and np.array_equal(fg_int, fr_int)

    v_s, f_s, l_s = ic.refine_long_interior_edges(v0, f0, len(f0), 0.1, np.empty(0, dtype=np.int64))
    assert v_s is v0 and np.array_equal(f_s, f0) and l_s.size == 0

    v_f32 = v0.astype(np.float32)
    vr32, fr32 = _ref_refine_long_interior_edges(v_f32, f0, 0, 1.5)
    vg32, fg32 = ic.refine_long_interior_edges(v_f32, f0, 0, 1.5)
    assert vg32.dtype == vr32.dtype
    assert np.array_equal(vg32, vr32) and np.array_equal(fg32, fr32)


def test_refine_long_interior_edges_se3_1500mm_and_area_conservation():
    # Use max_edge=1.6 so 12/8=1.5 is not sitting right on the strict > threshold after 1500mm SE(3) roundoff.
    v0 = np.array([[0, 0, 0], [16, 0, 0], [0, 12, 0], [16, 12, 0.0]], dtype=np.float64)
    f0 = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int64)
    R = _random_rotation(2026)
    t = np.array([-1500.0, 1200.0, -900.0], dtype=np.float64)
    v_mov = v0 @ R.T + t

    v_ref, f_ref = ic.refine_long_interior_edges(v0, f0, 0, 1.6)
    v_got, f_got = ic.refine_long_interior_edges(v_mov, f0, 0, 1.6)
    assert f_got.shape == f_ref.shape
    area = 0.5 * np.linalg.norm(
        np.cross(v_got[f_got[:, 1]] - v_got[f_got[:, 0]], v_got[f_got[:, 2]] - v_got[f_got[:, 0]]),
        axis=1,
    ).sum()
    assert abs(area - 192.0) <= 1e-10
    assert np.allclose(v_got, v_ref @ R.T + t, atol=1e-11, rtol=0.0)


# ---------------------------------------------------------------------------
# 3. Directed/undirected edge & used-vertex helper differential tests
# ---------------------------------------------------------------------------
def test_edge_and_used_vertex_helpers_match_reference(monkeypatch):
    vo, fo = _octahedron()
    vh, fh = _open_hemisphere(r=10.0)
    # Include duplicate edges (>128 copies to catch int8 overflow!), self-loops, and unreferenced vertices.
    f_dup = np.vstack([fh, np.tile(np.array([[0, 1, 2]], dtype=np.int64), (200, 1))])
    f_self = np.vstack([fh, np.array([[0, 0, 1], [2, 2, 2]], dtype=np.int64)])
    f_empty = np.empty((0, 3), dtype=np.int64)

    for mode in ("csr", "sort", "lex"):
        with pytest.MonkeyPatch.context() as mp:
            if mode == "sort":
                mp.setattr(ic, "_INT32_MAX", 0)
            elif mode == "lex":
                mp.setattr(ic, "_INT32_MAX", 0)
                mp.setattr(ic, "_MAX_PACK_NV", 0)

            assert not ic._has_duplicate_directed_edges(fo, len(vo))
            assert not ic._has_duplicate_directed_edges(fh, len(vh))
            assert not ic._has_duplicate_directed_edges(f_empty, 0)
            assert ic._has_duplicate_directed_edges(f_dup, len(vh))
            assert ic._has_duplicate_directed_edges(np.vstack([fo, fo[:1]]), len(vo))
            assert ic._has_duplicate_directed_edges(np.array([[0, 1, 2], [0, 1, 3]], dtype=np.int64), 4)

            for ff, nv in ((fo, len(vo)), (fh, len(vh)), (f_dup, len(vh)), (f_self, len(vh)), (f_empty, 0)):
                got_be = [(int(a), int(b)) for a, b in ic._boundary_directed_edges(ff, nv).tolist()]
                ref_be = _ref_boundary_directed_edges(ff, nv)
                assert got_be == ref_be, f"mode={mode}"

            chi, vol = ic._validate_closed(vo, fo)
            assert chi == 2 and vol == pytest.approx(4.0 / 3.0, abs=1e-12)
            # Extra unreferenced vertex keeps Euler characteristic == 2
            vo_ext = np.vstack([vo, [[99.0, 99.0, 99.0]]])
            chi_ext, vol_ext = ic._validate_closed(vo_ext, fo)
            assert chi_ext == 2 and vol_ext == pytest.approx(4.0 / 3.0, abs=1e-12)
            with pytest.raises(ic.IOSCloseError):
                ic._validate_closed(vh, fh)
            with pytest.raises(ic.IOSCloseError):
                ic._validate_closed(vo, np.vstack([fo, fo[:1]]))
            with pytest.raises(ic.IOSCloseError):
                ic._validate_closed(vo, np.vstack([fo[:-1], fo[-1:, ::-1]]))

    # guide_pipeline._undirected_boundary_edges (CSR + sort fallback)
    for ff, nv in ((fo, len(vo)), (fh, len(vh)), (f_dup, len(vh)), (f_self, len(vh)), (f_empty, 0)):
        ref_u = _ref_undirected_boundary_edges(ff)
        got_csr = sorted((int(a), int(b)) for a, b in gp._undirected_boundary_edges(ff, nv).tolist())
        assert got_csr == ref_u
        got_int32 = sorted((int(a), int(b)) for a, b in gp._undirected_boundary_edges(ff.astype(np.int32), nv).tolist())
        assert got_int32 == ref_u
        # Trigger pure-NumPy fallback via nv == 0 check bypass using huge dummy nv > INT32_MAX
        if nv > 0:
            got_fb = sorted((int(a), int(b)) for a, b in gp._undirected_boundary_edges(ff, 0x80000000).tolist())
            assert got_fb == ref_u

    # Scalar & mask helpers
    assert np.array_equal(ic._used_vertices(fo, len(vo) + 5), np.unique(fo))
    assert ic._count_used_vertices(fo, len(vo) + 5) == int(np.unique(fo).size)
    assert ic._used_vertices(f_empty, 10).size == 0
    assert ic._count_used_vertices(f_empty, 10) == 0
    q = np.array([5, 1, 9, 1, 3], dtype=np.int64)
    s = np.array([1, 2, 3, 4], dtype=np.int64)
    assert np.array_equal(ic._isin_sorted(q, s), np.isin(q, s))
    assert ic._isin_sorted(q, np.empty(0, dtype=np.int64)).sum() == 0
    assert ic._count_unique_int64(np.array([7, 1, 7, 3, 1, 9], dtype=np.int64)) == 4
    assert ic._count_unique_int64(np.empty(0, dtype=np.int64)) == 0

    # _drop_small_components dropped count matches
    v_two = np.vstack([vo, vo + np.array([10.0, 0.0, 0.0])])
    f_two = np.vstack([fo, fo[:2] + len(vo)])
    f_kept, n_drop = ic._drop_small_components(v_two, f_two, 4)
    assert n_drop == 1 and f_kept.shape == fo.shape


def test_open_mesh_outward_check_se3_1500mm():
    vh, fh = _open_hemisphere(r=12.0, n_lat=10, n_lon=24)
    R = _random_rotation(314)
    t = np.array([1500.0, -1500.0, 1500.0], dtype=np.float64)
    vm = vh @ R.T + t
    a, b, c = vm[fh[:, 0]], vm[fh[:, 1]], vm[fh[:, 2]]
    cr = np.cross(b - a, c - a)
    area2 = np.linalg.norm(cr, axis=1)
    n = cr.sum(axis=0)
    n = n / np.linalg.norm(n)
    gp._open_mesh_outward_check(vm, fh, a, cr, area2, float(area2.sum()), n)

    fh_rev = fh[:, ::-1].copy()
    ar, br, cr_v = vm[fh_rev[:, 0]], vm[fh_rev[:, 1]], vm[fh_rev[:, 2]]
    crr = np.cross(br - ar, cr_v - ar)
    area2r = np.linalg.norm(crr, axis=1)
    nr = crr.sum(axis=0)
    nr = nr / np.linalg.norm(nr)
    with pytest.raises(gp.GuidePipelineError):
        gp._open_mesh_outward_check(vm, fh_rev, ar, crr, area2r, float(area2r.sum()), nr)


def test_adversarial_s3_perf_12_regressions(monkeypatch):
    """Regressions for separate-session adversarial audit findings."""
    # 1. _weld_exact fallback (float32, int32, float64 with NaN) must keep unsorted unique v unscrambled.
    for v_bad in (
        np.array([[5.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 1.0, 0.0]], dtype=np.float32),
        np.array([[5, 0, 0], [0, 0, 0], [1, 1, 0]], dtype=np.int32),
        np.array([[np.nan, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 1.0, 0.0]], dtype=np.float64),
    ):
        f_deg = np.array([[0, 1, 2], [0, 0, 2]], dtype=np.int64)
        u_got, w_got, b_got = ic._weld_exact(v_bad, f_deg)
        assert b_got == 1
        assert np.array_equal(w_got, np.array([[0, 1, 2]], dtype=np.int64))
        assert np.array_equal(np.isnan(u_got), np.isnan(v_bad))
        fin = ~np.isnan(v_bad)
        assert np.array_equal(u_got[fin], v_bad[fin])

    # 2. Out-of-range int64 (>= 2^32), uint32 (>= 2^31), and negative indices must never silently truncate to int32.
    f_oob = np.array([[0, 1, 1 << 32]], dtype=np.int64)
    assert ic._has_duplicate_directed_edges(f_oob, 10) is False
    assert sorted(ic._boundary_directed_edges(f_oob, 10).tolist()) == [[0, 1], [1, 1 << 32], [1 << 32, 0]]
    assert sorted(gp._undirected_boundary_edges(f_oob, 10).tolist()) == [[0, 1], [1, 1 << 32], [1 << 32, 0]]

    f_oob_dup = np.array([[0, 1, 1 << 32], [0, 1, 0]], dtype=np.int64)
    assert ic._has_duplicate_directed_edges(f_oob_dup, 10) is True
    f_oob_nodup = np.array([[0, 1, 1 << 32], [1, 0, 1 << 32]], dtype=np.int64)
    assert ic._has_duplicate_directed_edges(f_oob_nodup, 10) is False
    with pytest.raises(ic.IOSCloseError):
        ic._validate_closed(np.zeros((10, 3), dtype=np.float64), f_oob_nodup)

    f_neg = np.array([[-1, 0, 1], [2, 0, 3]], dtype=np.int64)
    assert sorted(ic._boundary_directed_edges(f_neg, 4).tolist()) == [[-1, 0], [0, 1], [0, 3], [1, -1], [2, 0], [3, 2]]
    assert sorted(gp._undirected_boundary_edges(f_neg, 4).tolist()) == [[-1, 0], [0, 1], [0, 3], [1, -1], [2, 0], [3, 2]]
    with pytest.raises(ic.IOSCloseError):
        ic._validate_closed(np.zeros((4, 3), dtype=np.float64), f_neg)

    f_u32_oob = np.array([[0, 1, 0x80000000]], dtype=np.uint32)
    assert sorted(ic._boundary_directed_edges(f_u32_oob, 10).tolist()) == [[0, 1], [1, 0x80000000], [0x80000000, 0]]
    assert sorted(gp._undirected_boundary_edges(f_u32_oob, 10).tolist()) == [[0, 1], [1, 0x80000000], [0x80000000, 0]]

    # 3. uint64 faces with nv = 2^28 must not promote to float64 and collide above 2^53.
    nv_big = 1 << 28
    f_u64 = np.array([[nv_big - 2, nv_big - 1, nv_big - 3], [nv_big - 2, nv_big - 1, nv_big - 4]], dtype=np.uint64)
    de = ic._dir_edges(f_u64, nv_big)
    assert de.dtype == np.int64
    assert de[0] == np.int64(nv_big - 2) * np.int64(nv_big) + np.int64(nv_big - 1)
    assert de[0] != np.int64(nv_big - 2) * np.int64(nv_big) + np.int64(nv_big - 2)
    monkeypatch.setattr(ic, "_INT32_MAX", 0)
    assert ic._has_duplicate_directed_edges(f_u64, nv_big) is True
    be_u64 = ic._boundary_directed_edges(np.array([[nv_big - 2, nv_big - 1, nv_big - 3]], dtype=np.uint64), nv_big)
    assert len(be_u64) == 3
    monkeypatch.undo()
    ue_u64 = gp._undirected_boundary_edges(f_u64, nv_big)
    assert len(ue_u64) == 4

    # 4. _boundary_directed_edges fallback for nv > _MAX_PACK_NV must not wrap int64 or raise OverflowError.
    monkeypatch.setattr(ic, "_INT32_MAX", 0)
    assert sorted(ic._boundary_directed_edges(f_oob, 1 << 32).tolist()) == [[0, 1], [1, 1 << 32], [1 << 32, 0]]
    f_open = np.array([[0, 1, 2]], dtype=np.int64)
    assert sorted(ic._boundary_directed_edges(f_open, 1 << 63).tolist()) == [[0, 1], [1, 2], [2, 0]]
    f_u64_hi = np.array([[0, 1, (1 << 64) - 1]], dtype=np.uint64)
    assert len(ic._boundary_directed_edges(f_u64_hi, 1 << 64)) == 3
    monkeypatch.undo()

    # 5. Huge sparse nv (0x7FFFFFFE with 1 face) and nv == 0 with non-empty faces avoid O(nv) indptr OOM and key collapse.
    assert ic._has_duplicate_directed_edges(f_open, 0x7FFFFFFE) is False
    assert len(ic._boundary_directed_edges(f_open, 0x7FFFFFFE)) == 3
    assert len(gp._undirected_boundary_edges(f_open, 0x7FFFFFFE)) == 3
    assert sorted(ic._boundary_directed_edges(f_open, 0).tolist()) == [[0, 1], [1, 2], [2, 0]]
    assert sorted(gp._undirected_boundary_edges(f_open, 0).tolist()) == [[0, 1], [1, 2], [2, 0]]
    with pytest.raises(ic.IOSCloseError):
        ic._validate_closed(np.empty((0, 3), dtype=np.float64), f_open)


def test_astra_r2_boundary_order_two_fans_and_pyramid():
    """R2 [P1-1]: _boundary_directed_edges must preserve exact stream order of d."""
    # (a) Two disjoint 20-triangle equal-rim fans placed orthogonally (equal rim length tie!).
    n = 20
    ang = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    r = 5.0
    # Fan A lies in XY plane (normal +Z), shifted to x=0; Fan B lies in YZ plane (normal +X), shifted to x=20.
    ring_a = np.column_stack([r * np.cos(ang), r * np.sin(ang), np.zeros(n)])
    ring_b = np.column_stack([np.full(n, 20.0), r * np.cos(ang), r * np.sin(ang)])
    v_fans = np.vstack([[[0.0, 0.0, 0.5]], ring_a, [[20.5, 0.0, 0.0]], ring_b])
    fa = [[0, 1 + i, 1 + (i + 1) % n] for i in range(n)]
    fb = [[n + 1, n + 2 + i, n + 2 + (i + 1) % n] for i in range(n)]
    # Place Fan B faces BEFORE Fan A faces so original stream order selects Fan B first.
    f_fans = np.asarray(fb + fa, dtype=np.int64)
    got_be = [(int(a), int(b)) for a, b in ic._boundary_directed_edges(f_fans, len(v_fans)).tolist()]
    ref_be = _ref_boundary_directed_edges(f_fans, len(v_fans))
    assert got_be == ref_be

    # Verify loop order and dominant rim normal match the reference stream order exactly.
    loops_got = [lp.tolist() for lp in ic.boundary_loops(f_fans, len(v_fans))]
    orig_bde = ic._boundary_directed_edges
    try:
        ic._boundary_directed_edges = lambda ff, nv: np.asarray(_ref_boundary_directed_edges(ff, nv), dtype=np.int64)
        loops_ref = [lp.tolist() for lp in ic.boundary_loops(f_fans, len(v_fans))]
    finally:
        ic._boundary_directed_edges = orig_bde
    assert loops_got == loops_ref
    # Verify SVD normal of the first selected loop matches (no 90 deg flip).
    p_got = v_fans[loops_got[0]]
    p_ref = v_fans[loops_ref[0]]
    n_got = np.linalg.svd(p_got - p_got.mean(axis=0), full_matrices=False)[2][2]
    n_ref = np.linalg.svd(p_ref - p_ref.mean(axis=0), full_matrices=False)[2][2]
    assert abs(float(n_got @ n_ref)) == pytest.approx(1.0, abs=1e-12)

    # (b) 4-triangle planar pyramid: loop [2, 1, 0, 3] and cap diagonal (1, 3).
    vp = np.array([[0.0, 0.0, 0.0], [0.8, 0.0, 0.0], [0.8, 0.6, 0.0], [0.0, 0.6, 0.0], [0.4, 0.2, 2.0]], dtype=np.float64)
    fp = np.array([[1, 2, 4], [2, 3, 4], [3, 0, 4], [0, 1, 4]], dtype=np.int64)
    loops_p = [lp.tolist() for lp in ic.boundary_loops(fp, len(vp))]
    assert loops_p == [[2, 1, 0, 3]]
    params = ic.IOSCloseParams(
        max_hole_diameter_mm=10.0,
        base_extrusion_depth_mm=None,
        max_base_loops=0,
        max_filled_area_fraction=10.0,
        min_component_faces=0,
        backend="numpy",
        preset_source="test_r2",
    )
    v_out, f_out, rep = ic.close_open_scan(vp, fp, params=params, crop_roi=ic.CropROI((0.0, 0.0, 1.0), 2.0))
    assert rep.is_closed
    cap_faces = f_out[len(fp):]
    assert cap_faces.shape == (2, 3)
    assert cap_faces.tolist() == [[3, 2, 1], [1, 0, 3]]
    # Check cap diagonal is (1, 3) (both new cap triangles contain vertices 1 and 3).
    for tri in cap_faces.tolist():
        assert 1 in tri and 3 in tri
    assert np.array_equal(v_out, vp)


def test_astra_r2_refine_face_dtypes_and_float32_threshold():
    """R2 [P2-1, P2-2]: preserve integer face dtypes on no-split/split and float64 threshold compare."""
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0.0]], dtype=np.float64)
    # No-split across all integer face dtypes (including uint64 which previously promoted to float64!).
    for dt in (np.uint64, np.int32, np.uint32, np.int64):
        f_dt = np.array([[0, 1, 2], [1, 3, 2]], dtype=dt)
        v_o, f_o = ic.refine_long_interior_edges(v, f_dt, 1, 10.0)
        assert f_o.dtype == dt
        assert np.array_equal(f_o, f_dt)
        assert v[f_o].shape == (2, 3, 3)

    # Split case with uint64/int32/uint32/int64 head must stay integer and indexable.
    v_big = np.array([[0, 0, 0], [10, 0, 0], [0, 10, 0], [10, 10, 0.0], [0, 0, 5.0]], dtype=np.float64)
    for dt in (np.uint64, np.int32, np.uint32, np.int64):
        f_dt = np.array([[0, 4, 1], [0, 1, 2], [1, 3, 2]], dtype=dt)
        v_o, f_o = ic.refine_long_interior_edges(v_big, f_dt, 1, 1.5)
        assert f_o.dtype.kind in "iu"
        assert v_o[f_o].shape[1:] == (3, 3)

    # [P2-2] Exact parity with base scalar semantics (l > max_edge) across float32/float64 and threshold types.
    f_q = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int64)
    v_f32_a = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.05, 0.0], [0.1, 0.05, 0.0]], dtype=np.float32)
    v_f32_b = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.5, 0.0], [1.0, 0.5, 0.0]], dtype=np.float32)
    v_f64_a = v_f32_a.astype(np.float64)
    v_f64_b = v_f32_b.astype(np.float64)
    for strip, base_thresh in (
        (v_f32_a, 0.1),
        (v_f32_b, float(np.nextafter(1.0, 0.0))),
        (v_f64_a, 0.1),
        (v_f64_b, float(np.nextafter(1.0, 0.0))),
    ):
        for ctor in (float, np.float32, np.float64):
            thr = ctor(base_thresh)
            vr, fr = _ref_refine_long_interior_edges(strip, f_q, 0, thr)
            vg, fg = ic.refine_long_interior_edges(strip, f_q, 0, thr)
            assert np.array_equal(fg, fr), f"dtype={strip.dtype}, thr={ctor.__name__}({thr!r})"
            assert np.array_equal(vg, vr), f"dtype={strip.dtype}, thr={ctor.__name__}({thr!r})"


def test_astra_r2_weld_exact_fallback_preserves_first_signed_zero():
    """R2 [P3-1]: _weld_exact fallback preserves first occurrence sign bits for -0.0/+0.0."""
    for dt in (np.float32, np.float64):
        base = np.array(
            [
                [-0.0, 1.0, 2.0],
                [0.0, 1.0, 2.0],
                [0.0, 2.0, 3.0],
                [-0.0, 2.0, 3.0],
                [1.0, 0.0, -0.0],
                [1.0, -0.0, 0.0],
            ],
            dtype=dt,
        )
        if dt == np.float64:
            base = np.vstack([base, [[np.nan, 0.0, 0.0]]])
        # Repeat rows to push into unsorted tie territory.
        v = np.vstack([base, base[:2], base[2:4], base[4:6]])
        f = np.array([[0, 1, 2], [2, 3, 4], [4, 5, 0]], dtype=np.int64)
        u_got, _, _ = ic._weld_exact(v, f)
        v_norm = np.where(v == 0.0, 0.0, v)
        for i in range(u_got.shape[0]):
            if np.any(np.isnan(u_got[i])):
                continue
            target = np.where(u_got[i] == 0.0, 0.0, u_got[i])
            first = int(np.flatnonzero(np.all(v_norm == target, axis=1))[0])
            assert np.array_equal(np.signbit(u_got[i]), np.signbit(v[first]))


def test_prepare_pose_real_bundles_smoke_when_available():
    bundle_dir = os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR")
    if not bundle_dir:
        pytest.skip("IMPLANTVN_DEMO_BUNDLE_DIR not set")
    import sys
    from pathlib import Path
    slicer_dir = str(Path(__file__).resolve().parents[1] / "slicer" / "ImplantVN")
    if slicer_dir not in sys.path:
        sys.path.insert(0, slicer_dir)
    from ivn.decision.model import ImplantPlan
    from ivn.guide_window import load_guide_preset
    from ImplantVNLib.logic import guide_export_step as ges, real_sample, reg_step

    gpreset = load_guide_preset()
    for key in ("real_lower", "real_upper"):
        bundle = real_sample.get_real_bundle(key)
        jaw = "lower" if bundle.pathway == "mandible" else "upper"
        idx = reg_step.auto_mesh_index(bundle)
        rpreset = reg_step.load_registration_preset()
        prop = reg_step.propose_auto_registration(bundle, idx, rpreset)
        pose = prop.transform_ios_to_cbct if prop.transform_ios_to_cbct is not None else prop.best_candidate
        mesh = bundle.meshes[idx]
        v = np.asarray(mesh.vertices_lps, dtype=np.float64) @ pose[:3, :3].T + pose[:3, 3]
        f = np.asarray(mesh.faces, dtype=np.int64)
        teeth, _, _ = reg_step.teeth_target_from_bundle(bundle, rpreset)
        prm = gp.default_arch_site_params()
        up = gp.occlusal_axis(teeth, jaw)
        site = gp.find_arch_site(teeth, prm, up)
        bone = bundle.masks["mandible" if jaw == "lower" else "maxilla_skull"]
        crest = gp.bone_crest_height(
            np.asarray(getattr(bone, "data", bone)).astype(bool),
            bundle.volume_affine_lps,
            site,
            prm.bone_window_mm,
        )
        platform = site.center_lps + crest * site.up_lps
        plan = ImplantPlan("standard", 4.0, 10.0, tuple(float(x) for x in platform), tuple(float(x) for x in -site.up_lps), "none")
        closed = ges.prepare_pose((v, f), plan, teeth, jaw, gpreset, preview=True)
        assert closed.report["is_closed"] is True
        assert closed.report["n_boundary_loops"] == 0
        # Real cropped IOS scans can have handles (genus g >= 0 -> even Euler characteristic <= 2).
        chi = closed.report["euler_characteristic"]
        assert chi <= 2 and chi % 2 == 0
        assert closed.report["signed_volume_mm3"] > 0.0
