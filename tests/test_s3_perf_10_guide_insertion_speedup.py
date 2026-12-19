"""S3-PERF-10: Differential parity, SE(3) 1500 mm invariance, edge-case & speed tests for ivn/insertion.py.

Pure clean-room synthetic reference oracles (no BSR/GPL code, zero tracked binaries).
Python 3.9+ compatible; optional real-bundle smoke test runs only when IMPLANTVN_DEMO_BUNDLE_DIR is set.
"""
from __future__ import annotations

from collections import Counter
import inspect
import math
import os
from pathlib import Path
import time

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ivn import insertion as ins
from ivn.guide_body import FootprintSpec
from tests.test_mesh_offset import box, icosphere


# ---------------------------------------------------------------------------
# Clean-room brute-force reference oracles
# ---------------------------------------------------------------------------


def _se3_pose(seed: int, t_norm: float = 1500.0):
    rng = np.random.default_rng(seed)
    rot = Rotation.random(random_state=rng).as_matrix()
    t = rng.normal(size=3)
    t = (t / np.linalg.norm(t)) * float(t_norm)
    return rot, t


def _revolve(profile, nseg: int = 48):
    verts = []
    rings = []
    for rho, z in profile:
        if rho == 0.0:
            verts.append((0.0, 0.0, float(z)))
            rings.append([len(verts) - 1])
        else:
            base = len(verts)
            for k in range(nseg):
                a = 2.0 * math.pi * k / nseg
                verts.append((rho * math.cos(a), rho * math.sin(a), float(z)))
            rings.append([base + k for k in range(nseg)])
    faces = []
    for a, b in zip(rings[:-1], rings[1:]):
        for k in range(nseg):
            k2 = (k + 1) % nseg
            if len(a) == 1:
                faces.append((a[0], b[k], b[k2]))
            elif len(b) == 1:
                faces.append((a[k], b[0], a[k2]))
            else:
                faces.append((a[k], b[k], b[k2]))
                faces.append((a[k], b[k2], a[k2]))
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    vol = float(np.einsum("ij,ij->", v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])))
    if vol < 0.0:
        f = f[:, ::-1].copy()
    return v, f


def _ref_is_closed_outward(v: np.ndarray, f: np.ndarray) -> bool:
    counts = Counter()
    for a, b, c in f.tolist():
        counts[(a, b) if a < b else (b, a)] += 1
        counts[(b, c) if b < c else (c, b)] += 1
        counts[(c, a) if c < a else (a, c)] += 1
    if any(cnt != 2 for cnt in counts.values()):
        return False
    m = v.mean(axis=0)
    vc = v - m
    vol = 0.0
    for a, b, c in f.tolist():
        vol += float(np.dot(vc[a], np.cross(vc[b], vc[c])))
    return math.isfinite(vol) and (vol / 6.0) > 0.0


def _ref_vertex_normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    n = np.zeros_like(v, dtype=np.float64)
    m = v.mean(axis=0)
    vc = v - m
    for a, b, c in f.tolist():
        cr = np.cross(vc[b] - vc[a], vc[c] - vc[a])
        n[a] += cr
        n[b] += cr
        n[c] += cr
    out = np.full_like(v, np.nan, dtype=np.float64)
    for i in range(len(v)):
        ln = float(np.linalg.norm(n[i]))
        if ln > 1e-15:
            out[i] = n[i] / ln
    return out


def _ref_point_hit_bruteforce(v: np.ndarray, f: np.ndarray, pts: np.ndarray, r: np.ndarray, eps: float) -> np.ndarray:
    """Brute-force ray-vs-triangle test along +r at height strictly > pz + eps + tol_z."""
    r = np.asarray(r, dtype=np.float64)
    r = r / np.linalg.norm(r)
    u, w = ins._frame(r)
    origin = ins._two_pass_mean(v)
    vc = v - origin
    vu, vv, vz = vc @ u, vc @ w, vc @ r
    scale = float(max(np.ptp(vu), np.ptp(vv), np.ptp(vz), 1e-12))
    v_abs_max = float(np.abs(v).max())
    z_fp_tol = max(1e-12 * max(scale, eps, 1.0), 128.0 * float(np.finfo(np.float64).eps) * max(v_abs_max, scale, 1.0))
    tol_z = min(z_fp_tol, 1e-3 * eps) if eps > 0.0 else z_fp_tol
    tol_box = 1e-12 * max(scale, 1.0)

    a, b, c = vc[f[:, 0]], vc[f[:, 1]], vc[f[:, 2]]
    cr = np.cross(b - a, c - a)
    twice_area = np.linalg.norm(cr, axis=1)
    max_edge = np.maximum(
        np.maximum(np.linalg.norm(b - a, axis=1), np.linalg.norm(c - a, axis=1)),
        np.linalg.norm(c - b, axis=1),
    )
    non_degen = (twice_area > 0.0) & (twice_area > 1e-14 * max_edge * max_edge)
    fn_r = np.zeros(len(f), dtype=np.float64)
    fn_r[non_degen] = (cr[non_degen] / twice_area[non_degen, None]) @ r
    occ_ids = np.nonzero(non_degen & (np.abs(fn_r) > 1e-7))[0]

    pc = pts - origin
    pu, pv, pz = pc @ u, pc @ w, pc @ r
    out = np.zeros(len(pts), dtype=bool)
    for i in range(len(pts)):
        x, y, z_thr = float(pu[i]), float(pv[i]), float(pz[i]) + eps + tol_z
        for fid in occ_ids.tolist():
            i0, i1, i2 = int(f[fid, 0]), int(f[fid, 1]), int(f[fid, 2])
            u0, v0, z0 = float(vu[i0]), float(vv[i0]), float(vz[i0])
            u1, v1, z1 = float(vu[i1]), float(vv[i1]), float(vz[i1])
            u2, v2, z2 = float(vu[i2]), float(vv[i2]), float(vz[i2])
            if max(z0, z1, z2) <= z_thr:
                continue
            if x < min(u0, u1, u2) - tol_box or x > max(u0, u1, u2) + tol_box:
                continue
            if y < min(v0, v1, v2) - tol_box or y > max(v0, v1, v2) + tol_box:
                continue
            det = (u1 - u0) * (v2 - v0) - (v1 - v0) * (u2 - u0)
            if det < 0.0:
                u1, u2 = u2, u1
                v1, v2 = v2, v1
                z1, z2 = z2, z1
                det = -det
            c0 = (u1 - u0) * (y - v0) - (v1 - v0) * (x - u0)
            c1 = (u2 - u1) * (y - v1) - (v2 - v1) * (x - u1)
            c2 = (u0 - u2) * (y - v2) - (v0 - v2) * (x - u2)
            ctol = 1e-12 * det
            if c0 >= -ctol and c1 >= -ctol and c2 >= -ctol:
                lam1 = ((v2 - v0) * (x - u0) - (u2 - u0) * (y - v0)) / det
                lam2 = ((u1 - u0) * (y - v0) - (v1 - v0) * (x - u0)) / det
                z_val = z0 + lam1 * (z1 - z0) + lam2 * (z2 - z0)
                if z_val > z_thr:
                    out[i] = True
                    break
    return out


def _make_overhang_box_with_floor(
    overhang_a: float,
    *,
    roof_z_low: float = 1.0,
    roof_z_high: float = 2.0,
    floor_nx: int = 1,
    floor_ny: int = 1,
):
    """Closed manifold box [-5,5]^2 x [0,1] topped by an overhanging block over x in [-5, -5+overhang_a]."""
    xs = np.linspace(-5.0, 5.0, floor_nx + 1)
    ys = np.linspace(-5.0, 5.0, floor_ny + 1)
    # Use simple analytic closed floor-plus-shelf mesh with floor faces tagged.
    def _closed_box_verts_faces(x0, x1, y0, y1, z0, z1):
        bv = np.array(
            [
                [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
                [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
            ],
            dtype=np.float64,
        )
        bf = np.array(
            [
                [0, 2, 1], [0, 3, 2],
                [4, 5, 6], [4, 6, 7],
                [0, 1, 5], [0, 5, 4],
                [1, 2, 6], [1, 6, 5],
                [2, 3, 7], [2, 7, 6],
                [3, 0, 4], [3, 4, 7],
            ],
            dtype=np.int64,
        )
        return bv, bf

    # Base slab [-5, 5]^2 x [-1, 0] with subdivided top floor z=0
    verts = []
    vmap = {}

    def _vid(x, y, z):
        key = (round(float(x), 12), round(float(y), 12), round(float(z), 12))
        if key not in vmap:
            vmap[key] = len(verts)
            verts.append([float(x), float(y), float(z)])
        return vmap[key]

    faces = []
    floor_ids = []
    # Top face z=0 grid
    for ix in range(floor_nx):
        for iy in range(floor_ny):
            x0, x1 = xs[ix], xs[ix + 1]
            y0, y1 = ys[iy], ys[iy + 1]
            a, b, c, d = _vid(x0, y0, 0), _vid(x1, y0, 0), _vid(x1, y1, 0), _vid(x0, y1, 0)
            floor_ids.extend([len(faces), len(faces) + 1])
            faces.append([a, b, c])
            faces.append([a, c, d])
    # Bottom face z=-1 grid (opposite orientation)
    for ix in range(floor_nx):
        for iy in range(floor_ny):
            x0, x1 = xs[ix], xs[ix + 1]
            y0, y1 = ys[iy], ys[iy + 1]
            a, b, c, d = _vid(x0, y0, -1), _vid(x1, y0, -1), _vid(x1, y1, -1), _vid(x0, y1, -1)
            faces.append([a, c, b])
            faces.append([a, d, c])
    # Side walls
    for ix in range(floor_nx):
        x0, x1 = xs[ix], xs[ix + 1]
        # y = -5
        a, b, c, d = _vid(x0, -5, -1), _vid(x1, -5, -1), _vid(x1, -5, 0), _vid(x0, -5, 0)
        faces.extend([[a, b, c], [a, c, d]])
        # y = +5
        a, b, c, d = _vid(x1, 5, -1), _vid(x0, 5, -1), _vid(x0, 5, 0), _vid(x1, 5, 0)
        faces.extend([[a, b, c], [a, c, d]])
    for iy in range(floor_ny):
        y0, y1 = ys[iy], ys[iy + 1]
        # x = +5
        a, b, c, d = _vid(5, y0, -1), _vid(5, y1, -1), _vid(5, y1, 0), _vid(5, y0, 0)
        faces.extend([[a, b, c], [a, c, d]])
        # x = -5
        a, b, c, d = _vid(-5, y1, -1), _vid(-5, y0, -1), _vid(-5, y0, 0), _vid(-5, y1, 0)
        faces.extend([[a, b, c], [a, c, d]])

    v_base = np.asarray(verts, dtype=np.float64)
    f_base = np.asarray(faces, dtype=np.int64)
    assert _ref_is_closed_outward(v_base, f_base)

    # Disjoint overhanging shelf box above z=0 (two separate closed shells both outward).
    v_roof, f_roof = _closed_box_verts_faces(
        -5.0, -5.0 + float(overhang_a), -5.0, 5.0, float(roof_z_low), float(roof_z_high)
    )
    assert _ref_is_closed_outward(v_roof, f_roof)
    v = np.vstack([v_base, v_roof])
    f = np.vstack([f_base, f_roof + len(v_base)])
    assert _ref_is_closed_outward(v, f)
    return v, f, np.asarray(floor_ids, dtype=np.int64)


def _make_multi_tooth_arch():
    """Synthetic closed multi-cusp arch-like mesh with undercuts & multi-polygon shadows."""
    # Closed U-bent bar with protruding upper crowns (guaranteed closed outward manifold).
    prof = [(0.0, 0.0), (2.0, 0.0), (1.4, 2.0), (1.4, 4.0), (3.0, 4.5), (3.2, 6.0), (2.2, 7.5), (0.0, 7.8)]
    return _revolve(prof, nseg=36)


# ---------------------------------------------------------------------------
# 1. Closed-manifold & outward-volume validation parity
# ---------------------------------------------------------------------------


def test_check_closed_outward_matches_reference():
    v_s, f_s = icosphere(5.0, 3)
    assert _ref_is_closed_outward(v_s, f_s)
    ins._check_closed_outward(v_s, f_s)

    v_b, f_b = box((3.0, 4.0, 5.0))
    assert _ref_is_closed_outward(v_b, f_b)
    ins._check_closed_outward(v_b, f_b)

    # Missing face (open shell)
    assert not _ref_is_closed_outward(v_s, f_s[:-1])
    with pytest.raises(ins.InsertionError):
        ins._check_closed_outward(v_s, f_s[:-1])

    # Odd total edges (missing 2? no, missing 1 face gives odd 3*(M-1))
    if (3 * (len(f_s) - 1)) & 1:
        with pytest.raises(ins.InsertionError):
            ins._check_closed_outward(v_s, f_s[:-1])

    # Even total edges but non-manifold (duplicated face on box minus 2 faces)
    f_bad = np.vstack([f_b[:-2], f_b[0:1], f_b[0:1]])
    assert not _ref_is_closed_outward(v_b, f_bad)
    with pytest.raises(ins.InsertionError):
        ins._check_closed_outward(v_b, f_bad)

    # Inverted normals (negative signed volume)
    f_inv = f_s[:, ::-1].copy()
    assert not _ref_is_closed_outward(v_s, f_inv)
    with pytest.raises(ins.InsertionError):
        ins._check_closed_outward(v_s, f_inv)


# ---------------------------------------------------------------------------
# 2. _Grid2D CSR + zmax-DESC exact broad-phase tests
# ---------------------------------------------------------------------------


def test_grid2d_csr_zmax_desc_and_query_parity():
    rng = np.random.default_rng(101)
    k = 400
    x0 = rng.uniform(-10.0, 10.0, k)
    y0 = rng.uniform(-10.0, 10.0, k)
    # Include some huge spanning triangles (counts > 64) + tiny local triangles
    w = rng.uniform(0.05, 1.5, k)
    h = rng.uniform(0.05, 1.5, k)
    w[:5] = 18.0
    h[:5] = 18.0
    x1 = x0 + w
    y1 = y0 + h
    zmax = rng.uniform(-5.0, 15.0, k)
    zmax_l = zmax.tolist()

    grid = ins._Grid2D(x0, x1, y0, y1, sort_zmax=zmax)
    assert len(grid.large_arr) >= 1

    # Verify every cell is sorted by zmax descending
    offsets, items, cell_zmax = grid._ensure_py_lists()
    for cid in range(grid.nx * grid.ny):
        sl = items[offsets[cid]:offsets[cid + 1]]
        if sl:
            zs = [zmax_l[idx] for idx in sl]
            assert zs == sorted(zs, reverse=True)
            assert cell_zmax[cid] == zs[0]
        else:
            assert cell_zmax[cid] == -math.inf

    # Verify query_box & query_box_above_z are exact supersets of brute-force overlap
    for _ in range(50):
        qx0 = float(rng.uniform(-12.0, 12.0))
        qy0 = float(rng.uniform(-12.0, 12.0))
        qx1 = qx0 + float(rng.uniform(0.0, 5.0))
        qy1 = qy0 + float(rng.uniform(0.0, 5.0))
        zt = float(rng.uniform(-6.0, 16.0))
        bf_all = set(
            np.nonzero((x1 >= qx0) & (x0 <= qx1) & (y1 >= qy0) & (y0 <= qy1))[0].tolist()
        )
        bf_z = set(
            np.nonzero((x1 >= qx0) & (x0 <= qx1) & (y1 >= qy0) & (y0 <= qy1) & (zmax > zt))[0].tolist()
        )
        got_all = set(grid.query_box(qx0, qx1, qy0, qy1))
        got_z = set(grid.query_box_above_z(qx0, qx1, qy0, qy1, zt, zmax_l))
        assert bf_all.issubset(got_all)
        assert bf_z.issubset(got_z)
        assert all(zmax_l[idx] > zt for idx in got_z)

    # Empty grid edge case
    emp = np.empty(0, dtype=np.float64)
    g_empty = ins._Grid2D(emp, emp, emp, emp, sort_zmax=emp)
    assert g_empty.query_box(-1.0, 1.0, -1.0, 1.0) == []
    assert g_empty.query_box_above_z(-1.0, 1.0, -1.0, 1.0, 0.0, []) == []

    # Epoch wraparound safety
    g2 = ins._Grid2D(x0[:20], x1[:20], y0[:20], y1[:20], sort_zmax=zmax[:20])
    g2._ensure_py_lists()
    g2._stamp = np.full(g2.k, 1, dtype=np.int32)
    g2._epoch = 2_000_000_000
    got_wrap = g2.query_box(-10.0, 10.0, -10.0, 10.0)
    assert len(got_wrap) == 20


# ---------------------------------------------------------------------------
# 3. Differential parity: point_hit, vertex_normals, disk_covered, depth
# ---------------------------------------------------------------------------


def test_point_hit_and_vertex_normals_match_bruteforce():
    v, f = _make_multi_tooth_arch()
    rng = np.random.default_rng(7)
    eps = 0.05

    vn_opt = ins._vertex_normals(v, f)
    vn_ref = _ref_vertex_normals(v, f)
    np.testing.assert_allclose(vn_opt, vn_ref, atol=1e-13, rtol=1e-13, equal_nan=True)

    # Test axial and tilted withdrawal rays + points sitting right on grid cell walls
    for d in [(0.0, 0.0, -1.0), (0.3, -0.2, -0.9327379053), (-0.6, 0.4, -0.6928203230)]:
        d_u = np.asarray(d, dtype=np.float64)
        d_u /= np.linalg.norm(d_u)
        r = -d_u
        sh = ins._ShadowMesh2D(v, f, r, eps)
        # Construct test points: mesh vertices + random interior points + exact cell-boundary points
        extra = rng.uniform(-3.5, 3.5, size=(120, 3))
        extra[:, 2] = rng.uniform(-1.0, 8.0, size=120)
        pts = np.vstack([v, extra])
        if sh.grid.nx > 1:
            bx = sh.grid.gx0 + np.arange(1, min(6, sh.grid.nx)) / sh.grid.inv_cx
            by = sh.grid.gy0 + np.arange(1, min(6, sh.grid.ny)) / sh.grid.inv_cy
            wall_pts = np.array(
                [sh.origin + float(x) * sh.u + float(y) * sh.v + 1.0 * sh.r for x in bx for y in by],
                dtype=np.float64,
            )
            pts = np.vstack([pts, wall_pts])

        got = sh.point_hit(pts)
        exp = _ref_point_hit_bruteforce(v, f, pts, r, eps)
        assert np.array_equal(got, exp), f"Mismatch count: {int(np.sum(got != exp))}"


def test_multi_polygon_disk_covered_depth_and_above_limit():
    # Two-shell overhang with finely subdivided floor + multi-face roof triggers multi-polygon disk_covered
    v, f = _make_multi_tooth_arch()
    eps = 0.05
    d = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    um_full = ins.undercut_map(
        (v, f),
        d,
        eps,
        depth_cap_mm=4.0,
        depth_resolution_mm=0.02,
        depth_limit_mm=0.5,
        include_faces=True,
        backend="numpy",
    )
    assert um_full.is_undercut.sum() > 50
    assert um_full.face_is_undercut.sum() > 50
    assert not np.any(np.isinf(um_full.depth_mm))
    assert np.all(um_full.depth_mm[~um_full.is_undercut] == 0.0)
    assert np.all(um_full.undercut_angle_deg[~um_full.is_undercut] == 0.0)
    assert np.all((um_full.undercut_angle_deg >= 0.0) & (um_full.undercut_angle_deg <= 90.0))
    assert np.all((um_full.signed_draft_deg >= -90.0) & (um_full.signed_draft_deg <= 90.0))
    assert np.array_equal(
        um_full.above_limit,
        um_full.is_undercut & (np.isnan(um_full.depth_mm) | (um_full.depth_mm > 0.5)),
    )

    # Region-restricted ROI culling MUST produce identical outputs on region vertices & faces
    # as evaluating the whole mesh!
    cen = v[f].mean(axis=1)
    reg_mask = cen[:, 0] > -0.5
    reg_v = np.zeros(len(v), dtype=bool)
    reg_v[f[reg_mask]] = True
    um_reg = ins.undercut_map(
        (v, f),
        d,
        eps,
        depth_cap_mm=4.0,
        depth_resolution_mm=0.02,
        depth_limit_mm=0.5,
        region_faces=reg_mask,
        include_faces=True,
        backend="numpy",
    )
    assert np.array_equal(um_reg.is_undercut[reg_v], um_full.is_undercut[reg_v])
    assert np.array_equal(um_reg.face_is_undercut[reg_mask], um_full.face_is_undercut[reg_mask])
    assert np.array_equal(um_reg.above_limit[reg_v], um_full.above_limit[reg_v])
    np.testing.assert_allclose(um_reg.depth_mm[reg_v], um_full.depth_mm[reg_v], equal_nan=True, atol=0.0, rtol=0.0)
    np.testing.assert_allclose(
        um_reg.excess_depth_mm[reg_v], um_full.excess_depth_mm[reg_v], equal_nan=True, atol=0.0, rtol=0.0
    )
    assert not np.any(um_reg.is_undercut[~reg_v])
    assert not np.any(um_reg.face_is_undercut[~reg_mask])

    # Confirm _depth matches with or without passed _vertex_n
    occ, _ = ins._make_occluder(v, f, -d, eps, "numpy")
    vn = ins._vertex_normals(v, f)
    d_a = ins._depth(v, f, d, occ, um_full.is_undercut, 4.0, 0.02, 64)
    d_b = ins._depth(v, f, d, occ, um_full.is_undercut, 4.0, 0.02, 64, _vertex_n=vn)
    np.testing.assert_allclose(d_a, d_b, equal_nan=True, atol=0.0, rtol=0.0)


# ---------------------------------------------------------------------------
# 4. Differential parity: area fraction, giant subjects, concave footprint, search
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("nx,ny", [(1, 1), (3, 2), (10, 10)])
def test_overhang_area_exact_and_giant_triangle_fallback(nx: int, ny: int):
    # Analytical undercut on [-5, 5]^2 under roof [-5, -5+a]: area = 10 * a, total = 100
    a = 3.25
    v, f, fl = _make_overhang_box_with_floor(a, floor_nx=nx, floor_ny=ny)
    chk = ins.insertion_direction_check(
        (v, f),
        (0.0, 0.0, -1.0),
        eps=0.05,
        max_undercut_fraction=0.5,
        jaw="lower",
        region_faces=fl,
        backend="numpy",
    )
    assert chk.status == "PASS" and chk.passed
    assert chk.region_area_mm2 == pytest.approx(100.0, abs=1e-12)
    assert chk.undercut_area_mm2 == pytest.approx(10.0 * a, abs=1e-12)
    assert chk.fraction == pytest.approx(a / 10.0, abs=1e-12)


def test_search_insertion_direction_matches_uncached_per_direction():
    v, f = _make_multi_tooth_arch()
    # Non-convex L-shaped footprint exercising concave decomposition, clipping, and vertical/non-vertical faces
    l_poly = [(-4.0, -4.0), (4.0, -4.0), (4.0, 0.0), (0.0, 0.0), (0.0, 4.0), (-4.0, 4.0)]
    fp = FootprintSpec(l_poly, (0.0, 0.0, 4.0), (0.0, 0.0, -1.0), -5.0, 5.0)
    sr = ins.search_insertion_direction(
        (v, f),
        (0.0, 0.0, -1.0),
        eps=0.05,
        max_tilt_deg=25.0,
        n_rings=3,
        n_azimuth=8,
        footprint=fp,
        backend="numpy",
    )
    assert len(sr.candidates) == 1 + 3 * 8
    for cand_dir, cand_frac, cand_tilt in sr.candidates:
        chk = ins.insertion_direction_check_ratio_only(
            (v, f), cand_dir, eps=0.05, max_undercut_fraction=1.0, footprint=fp, backend="numpy"
        )
        assert math.isfinite(cand_frac) and 0.0 <= cand_frac <= 1.0
        assert cand_frac == pytest.approx(chk.fraction, abs=1e-13), (cand_dir, cand_tilt)
    expected_best = min(sr.candidates, key=lambda r: (round(r[1], 12), r[2]))
    assert sr.direction == expected_best[0]
    assert sr.fraction == expected_best[1]
    assert sr.tilt_deg == expected_best[2]


def test_search_insertion_direction_tilted_cylinder_and_region_faces():
    v, f = _revolve([(0.0, 0.0), (3.0, 0.0), (3.0, 4.0), (3.0, 8.0), (0.0, 8.0)], nseg=40)
    rot = Rotation.from_euler("y", 20.0, degrees=True).as_matrix()
    v2 = v @ rot.T
    axis_true = -rot @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
    mask = v[f].mean(axis=1)[:, 2] > 1e-6
    sr = ins.search_insertion_direction(
        (v2, f),
        (0.0, 0.0, -1.0),
        eps=1e-5,
        max_tilt_deg=30.0,
        n_rings=6,
        n_azimuth=24,
        region_faces=mask,
        backend="numpy",
    )
    assert sr.fraction == pytest.approx(0.0, abs=1e-12)
    assert float(np.dot(sr.direction, axis_true)) > math.cos(math.radians(6.0))


# ---------------------------------------------------------------------------
# 5. SE(3) invariance at 1500 mm offsets + edge cases + fail-closed checks
# ---------------------------------------------------------------------------


def test_se3_1500mm_invariance_check_map_and_search():
    v, f, fl = _make_overhang_box_with_floor(2.75, floor_nx=3, floor_ny=2)
    d0 = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    fp0_poly = [(-4.0, -4.0), (4.0, -4.0), (4.0, 2.0), (0.0, 2.0), (0.0, 4.0), (-4.0, 4.0)]

    ref_chk = ins.insertion_direction_check_ratio_only(
        (v, f), d0, eps=0.05, max_undercut_fraction=0.5, region_faces=fl, backend="numpy"
    )
    assert ref_chk.fraction == pytest.approx(0.275, abs=1e-12)

    fp0 = FootprintSpec(fp0_poly, (0.0, 0.0, 0.0), d0, -0.5, 0.5)
    u0 = fp0.rotation()[0]
    ref_fp = ins.insertion_direction_check_ratio_only(
        (v, f), d0, eps=0.05, max_undercut_fraction=1.0, footprint=fp0, backend="numpy"
    )
    ref_map = ins.undercut_map(
        (v, f), d0, 0.05, depth_cap_mm=3.0, depth_resolution_mm=0.05, depth_limit_mm=0.2,
        region_faces=fl, include_faces=True, backend="numpy",
    )
    ref_sr = ins.search_insertion_direction(
        (v, f), d0, eps=0.05, max_tilt_deg=15.0, n_rings=2, n_azimuth=6, region_faces=fl, backend="numpy"
    )

    for seed in range(6):
        rot, trans = _se3_pose(500 + seed, t_norm=1500.0)
        vt = v @ rot.T + trans
        dt = rot @ d0
        # Rotate footprint frame (both w and u) coherently with SE(3) pose
        fp_rot = FootprintSpec(
            fp0_poly, tuple(trans.tolist()), tuple(dt.tolist()), -0.5, 0.5,
            u_axis_lps=tuple((rot @ u0).tolist()),
        )

        chk_t = ins.insertion_direction_check_ratio_only(
            (vt, f), dt, eps=0.05, max_undercut_fraction=0.5, region_faces=fl, backend="numpy"
        )
        assert chk_t.fraction == pytest.approx(ref_chk.fraction, abs=1e-10), seed
        assert chk_t.undercut_area_mm2 == pytest.approx(ref_chk.undercut_area_mm2, abs=1e-9), seed

        chk_fp_t = ins.insertion_direction_check_ratio_only(
            (vt, f), dt, eps=0.05, max_undercut_fraction=1.0, footprint=fp_rot, backend="numpy"
        )
        assert chk_fp_t.fraction == pytest.approx(ref_fp.fraction, abs=1e-10), seed
        assert chk_fp_t.region_area_mm2 == pytest.approx(ref_fp.region_area_mm2, abs=1e-9), seed

        map_t = ins.undercut_map(
            (vt, f), dt, 0.05, depth_cap_mm=3.0, depth_resolution_mm=0.05, depth_limit_mm=0.2,
            region_faces=fl, include_faces=True, backend="numpy",
        )
        assert np.array_equal(map_t.is_undercut, ref_map.is_undercut), seed
        assert np.array_equal(map_t.face_is_undercut, ref_map.face_is_undercut), seed
        assert np.array_equal(map_t.above_limit, ref_map.above_limit), seed
        np.testing.assert_allclose(map_t.depth_mm, ref_map.depth_mm, equal_nan=True, atol=1e-9)

        sr_t = ins.search_insertion_direction(
            (vt, f), dt, eps=0.05, max_tilt_deg=15.0, n_rings=2, n_azimuth=6, region_faces=fl, backend="numpy"
        )
        # Note: _frame(dt) sets an arbitrary azimuth phase for the discrete 6-azimuth ring;
        # verify exact SE(3) invariance of every candidate direction mapped back via rot.T.
        for c_dir, c_frac, c_tilt in sr_t.candidates:
            c_back = ins.insertion_direction_check_ratio_only(
                (v, f), rot.T @ np.asarray(c_dir, dtype=np.float64), eps=0.05, max_undercut_fraction=1.0,
                region_faces=fl, backend="numpy",
            )
            assert c_frac == pytest.approx(c_back.fraction, abs=1e-10), (seed, c_tilt)
        # Pure 1500 mm translation preserves exact discrete cone grid and winner.
        sr_tr = ins.search_insertion_direction(
            (v + trans, f), d0, eps=0.05, max_tilt_deg=15.0, n_rings=2, n_azimuth=6, region_faces=fl, backend="numpy"
        )
        assert sr_tr.fraction == pytest.approx(ref_sr.fraction, abs=1e-10), seed
        assert sr_tr.tilt_deg == pytest.approx(ref_sr.tilt_deg, abs=1e-10), seed


def test_deadband_z_eq_eps_se3_1500mm_and_fail_closed():
    v_eq, f_eq, fl_eq = _make_overhang_box_with_floor(2.0, roof_z_low=0.02, roof_z_high=0.05)
    v_hi, f_hi, fl_hi = _make_overhang_box_with_floor(2.0, roof_z_low=0.02, roof_z_high=0.0501)
    d0 = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    for seed in range(5):
        rot, trans = _se3_pose(900 + seed, t_norm=1500.0)
        c_eq = ins.insertion_direction_check_ratio_only(
            (v_eq @ rot.T + trans, f_eq), rot @ d0, eps=0.05, max_undercut_fraction=0.1, region_faces=fl_eq
        )
        c_hi = ins.insertion_direction_check_ratio_only(
            (v_hi @ rot.T + trans, f_hi), rot @ d0, eps=0.05, max_undercut_fraction=0.1, region_faces=fl_hi
        )
        assert c_eq.fraction == pytest.approx(0.0, abs=1e-12) and c_eq.passed is True
        assert c_hi.fraction == pytest.approx(0.20, abs=1e-10) and c_hi.passed is False

    # Fail-closed parameter guards + P3-1 contract guard
    v_s, f_s = icosphere(4.0, 1)
    for bad_dir in ((0.0, 0.0, 0.0), (math.nan, 0.0, -1.0), (math.inf, 0.0, 0.0), (True, False, False)):
        with pytest.raises(ins.InsertionError):
            ins.undercut_map((v_s, f_s), bad_dir, 0.05)
    with pytest.raises(ins.InsertionError):
        ins.undercut_map((v_s, f_s), (0.0, 0.0, -1.0), 0.05, depth_cap_mm=0.1, depth_resolution_mm=0.01, depth_limit_mm=0.2)
    with pytest.raises(ins.InsertionError):
        ins.insertion_direction_check((v_s, f_s), (0.0, 0.0, -1.0), eps=0.05, max_undercut_fraction=0.5, region_faces=[])
    with pytest.raises(ins.InsertionError):
        ins.undercut_map((v_s, f_s), (0.0, 0.0, -1.0), 0.05, backend="invalid")
    assert "_VtkLocator" not in inspect.getsource(ins.search_insertion_direction)
    assert "vloc" not in inspect.signature(ins._face_undercut_area).parameters


def test_preaudit_hardening_nonfinite_huge_coords_uint64_and_star_grid():
    import warnings

    v_b, f_b = box((4.0, 4.0, 2.0))
    # Direct uint64 faces (incl. empty array guard and out-of-range uint64)
    ins._check_closed_outward(v_b, f_b.astype(np.uint64))
    with pytest.raises(ins.InsertionError):
        ins._check_closed_outward(v_b, np.empty((0, 3), dtype=np.uint64))
    f_bad_u64 = f_b.astype(np.uint64)
    f_bad_u64[0, 0] = np.uint64(2**63 + 1)
    with pytest.raises(ins.InsertionError):
        ins._check_closed_outward(v_b, f_bad_u64)

    # _Grid2D rejects non-finite bounds/sort_zmax and overflowed span
    with pytest.raises(ins.InsertionError):
        ins._Grid2D(
            np.array([0.0, math.nan]), np.array([1.0, 1.0]),
            np.array([0.0, 0.0]), np.array([1.0, 1.0]),
        )
    with pytest.raises(ins.InsertionError):
        ins._Grid2D(
            np.array([0.0, 1.0]), np.array([0.5, 2.0]),
            np.array([0.0, 0.0]), np.array([1.0, 1.0]),
            sort_zmax=np.array([1.0, math.inf]),
        )
    with pytest.raises(ins.InsertionError):
        ins._Grid2D(
            np.array([-1e308, 1e308]), np.array([-1e308, 1e308]),
            np.array([0.0, 0.0]), np.array([1.0, 1.0]),
        )

    # _Grid2D ULP > 1e-9*span regression: item at x=1e9+1e-3 must still be returned
    g_far = ins._Grid2D(
        np.array([1e9, 1e9 + 1e-3]), np.array([1e9, 1e9 + 1e-3]),
        np.array([0.0, 0.0]), np.array([1.0, 1.0]),
    )
    assert 1 in g_far.query_box(1e9 + 1e-3, 1e9 + 1e-3, 0.5, 0.5)

    # _Grid2D all-large branch (every box spans > 64 cells; cell_items empty)
    k_all = 100
    zm = np.linspace(1.0, 10.0, k_all)
    g_all = ins._Grid2D(
        np.full(k_all, -100.0), np.full(k_all, 100.0),
        np.full(k_all, -100.0), np.full(k_all, 100.0),
        sort_zmax=zm,
    )
    assert g_all.cell_items.size == 0 and len(g_all.large) == k_all
    assert set(g_all.query_box_above_z(0.0, 1.0, 0.0, 1.0, 5.0, zm.tolist())) == {
        i for i in range(k_all) if zm[i] > 5.0
    }

    # point_hit fails closed on NaN/Inf and handles huge finite ±1e30 without int64 cast warnings
    sh = ins._ShadowMesh2D(v_b, f_b, np.array([0.0, 0.0, 1.0]), 0.05)
    for bad_pt in (
        [[math.nan, 0.0, 0.0]],
        [[0.0, math.inf, 0.0]],
        [[0.0, 0.0, -math.inf]],
    ):
        with pytest.raises(ins.InsertionError):
            sh.point_hit(np.asarray(bad_pt, dtype=np.float64))
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always", RuntimeWarning)
        huge_hits = sh.point_hit(np.array([[1e30, 0.0, 0.0], [-1e30, -1e30, 0.0]], dtype=np.float64))
    assert not np.any(huge_hits)
    assert not [w for w in rec if issubclass(w.category, RuntimeWarning)]

    # Concave >16-piece star footprint exercises fp_grid use_grid=True cleanly
    v_arch, f_arch = _make_multi_tooth_arch()
    star = [
        ((4.5 if i % 2 == 0 else 1.5) * math.cos(2.0 * math.pi * i / 28),
         (4.5 if i % 2 == 0 else 1.5) * math.sin(2.0 * math.pi * i / 28))
        for i in range(28)
    ]
    fp_star = FootprintSpec(star, (0.0, 0.0, 2.0), (0.0, 0.0, -1.0), -3.0, 6.0)
    chk_star = ins.insertion_direction_check_ratio_only(
        (v_arch, f_arch), (0.0, 0.0, -1.0), eps=0.05, max_undercut_fraction=1.0, footprint=fp_star, backend="numpy"
    )
    assert math.isfinite(chk_star.fraction) and 0.0 <= chk_star.fraction <= 1.0


# ---------------------------------------------------------------------------
# 6. Optional real-bundle parity & speed guard (skipped if env unset)
# ---------------------------------------------------------------------------


def _demo_bundles_dir():
    raw = os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR", "").strip()
    if not raw:
        return None
    p = Path(raw)
    if all((p / k / "manifest.json").is_file() for k in ("real_lower", "real_upper")):
        return p
    return None


@pytest.mark.parametrize("case_key", ["real_lower", "real_upper"])
def test_real_bundle_speed_and_finiteness(case_key: str):
    if _demo_bundles_dir() is None:
        pytest.skip("IMPLANTVN_DEMO_BUNDLE_DIR not configured")
    from bench_a11_21_guide_speed import prepare
    from ivn.decision.model import ImplantPlan
    from ImplantVNLib.logic import guide_export_step as step

    data = prepare(case_key)
    teeth, jaw = data["teeth"], data["jaw"]
    plan = ImplantPlan("standard", 4, 10, data["platform"], data["axis"], "none")
    preset = step.load_guide_preset()
    closed = step.prepare_pose((data["V"], data["F"]), plan, teeth, jaw, preset, preview=True, direction=None)
    cv, cf = closed.vertices, closed.faces
    options = step.GuideOptions()
    direction, rim = step._pose_footprint(closed, options)
    if rim is None:
        rim, _ = step.suggest_guide_curve(options.gingival_curve, insertion_direction=direction)
    fp = step.gp._footprint(step.gp._footprint_points(rim), direction, closed.extension_mm)
    eps = 0.05
    limit_mm = float(preset.value("guide.offset_mm"))
    cap_mm = max(2.0, 2.0 * limit_mm)
    res_mm = min(max(eps, 0.005), cap_mm)

    t0 = time.perf_counter()
    chk = ins.insertion_direction_check(
        (cv, cf), fp.insertion_axis_lps, jaw=jaw, footprint=fp, max_undercut_fraction=0.5, eps=eps, backend="numpy"
    )
    dt_chk = time.perf_counter() - t0
    assert math.isfinite(chk.fraction) and 0.0 <= chk.fraction <= 1.0
    assert math.isfinite(chk.region_area_mm2) and chk.region_area_mm2 > 0.0
    assert dt_chk < 2.0, f"{case_key} check took {dt_chk:.3f}s"

    t0 = time.perf_counter()
    um = ins.undercut_map(
        (cv, cf), fp.insertion_axis_lps, eps, depth_cap_mm=cap_mm, depth_resolution_mm=res_mm,
        depth_limit_mm=limit_mm, footprint=fp, include_faces=True, backend="numpy",
    )
    dt_um = time.perf_counter() - t0
    assert not np.any(np.isinf(um.depth_mm))
    assert dt_um < 2.0, f"{case_key} undercut_map took {dt_um:.3f}s"

    t0 = time.perf_counter()
    sr = ins.search_insertion_direction(
        (cv, cf), fp.insertion_axis_lps, eps=eps, max_tilt_deg=20.0,
        n_rings=2, n_azimuth=8, footprint=fp, backend="numpy",
    )
    dt_sr = time.perf_counter() - t0
    assert math.isfinite(sr.fraction) and 0.0 <= sr.fraction <= 1.0
    assert dt_sr < 5.0, f"{case_key} search17 took {dt_sr:.3f}s"
