"""V2-194 regression & parity suite for fast exact Stage-B/C coplanar mesh self-intersection.

Covers:
- Stage-B double-double primitives (TwoSum/TwoDiff/TwoProd, 4096*eps^2 bound, |hi|+|lo| norms,
  per-row product gate [2^-800, 2^800] / [2^-400, 2^400]) and Stage-C exact 10-limb / 7-limb int64
  arithmetic with zero-component exponent masking (A-1, A-2, A-4).
- Bit-identical parity (0 mismatches) vs ``_exact_tri_tri_pair`` & ``_exact_coplanar_overlap_pair``
  on tilted grids (shared 0/1/2, ||t|| = 1000 mm), 1,500 rotated slivers (aspect = 1e6, #182),
  near-coplanar drop-axis tie-break parity (A-5), exact check order & disjoint-AABB coplanarity
  (A-6), shared-edge theorem (A-7), extreme scales 1e-300..1e290 with 0 RuntimeWarnings (A-2),
  and Wave19-Geom P1-1 double sheets (check_patch=True/False).
- Counter-based fallback gate + lenient wall-clock check on a >=20,000-face tilted flat-base
  closed hollow shell (A-8) and Python 3.9 AST compatibility.
"""
from __future__ import annotations

import ast
from fractions import Fraction
from pathlib import Path
import time
import warnings
from typing import List, Tuple

import numpy as np
import pytest

from ivn import mesh_selfint

_REPO_ROOT = Path(__file__).resolve().parents[1]
_T_1000 = np.array([612.345, -531.876, 489.123], dtype=np.float64)


def _rot(rng: np.random.Generator) -> np.ndarray:
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def _exact_orient3d_sign(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> int:
    fa = [Fraction(float(x)) for x in a]
    fb = [Fraction(float(x)) for x in b]
    fc = [Fraction(float(x)) for x in c]
    fd = [Fraction(float(x)) for x in d]
    u = [fb[i] - fa[i] for i in range(3)]
    v = [fc[i] - fa[i] for i in range(3)]
    w = [fd[i] - fa[i] for i in range(3)]
    det = (
        (u[1] * v[2] - u[2] * v[1]) * w[0]
        + (u[2] * v[0] - u[0] * v[2]) * w[1]
        + (u[0] * v[1] - u[1] * v[0]) * w[2]
    )
    return 1 if det > 0 else (-1 if det < 0 else 0)


def _exact_orient2d_sign(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> int:
    fp = [Fraction(float(x)) for x in p]
    fq = [Fraction(float(x)) for x in q]
    fr = [Fraction(float(x)) for x in r]
    det = (fq[0] - fp[0]) * (fr[1] - fp[1]) - (fq[1] - fp[1]) * (fr[0] - fp[0])
    return 1 if det > 0 else (-1 if det < 0 else 0)


def _make_flat_grid(nx: int, ny: int, extent: float = 20.0) -> Tuple[np.ndarray, np.ndarray]:
    xs = np.linspace(-0.5 * extent, 0.5 * extent, nx)
    ys = np.linspace(-0.5 * extent, 0.5 * extent, ny)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    v = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(nx * ny, dtype=np.float64)])
    idx = np.arange(nx * ny, dtype=np.int64).reshape(nx, ny)
    a = idx[:-1, :-1].ravel()
    b = idx[1:, :-1].ravel()
    c = idx[:-1, 1:].ravel()
    d = idx[1:, 1:].ravel()
    f = np.vstack([np.column_stack([a, b, d]), np.column_stack([a, d, c])]).astype(np.int64)
    return v, f


def _make_closed_box_grid(nx: int, ny: int, nz: int, size: Tuple[float, float, float]) -> Tuple[np.ndarray, np.ndarray]:
    """Closed manifold hollow-style rectangular block with dense triangulated flat base (>= 20k faces)."""
    lx, ly, lz = size
    # Build 6 faces sharing exact grid vertices on a (nx+1) x (ny+1) x (nz+1) boundary shell.
    vert_map = {}
    verts: List[Tuple[float, float, float]] = []

    def vid(ix: int, iy: int, iz: int) -> int:
        key = (ix, iy, iz)
        idx = vert_map.get(key)
        if idx is None:
            idx = len(verts)
            vert_map[key] = idx
            verts.append((
                lx * (ix / nx - 0.5),
                ly * (iy / ny - 0.5),
                lz * (iz / nz),
            ))
        return idx

    faces: List[Tuple[int, int, int]] = []
    # Bottom (z = 0, outward -z) & Top (z = lz, outward +z)
    for ix in range(nx):
        for iy in range(ny):
            v00 = vid(ix, iy, 0)
            v10 = vid(ix + 1, iy, 0)
            v01 = vid(ix, iy + 1, 0)
            v11 = vid(ix + 1, iy + 1, 0)
            faces.append((v00, v11, v10))
            faces.append((v00, v01, v11))
            t00 = vid(ix, iy, nz)
            t10 = vid(ix + 1, iy, nz)
            t01 = vid(ix, iy + 1, nz)
            t11 = vid(ix + 1, iy + 1, nz)
            faces.append((t00, t10, t11))
            faces.append((t00, t11, t01))
    # Front (y = 0, -y) & Back (y = ly, +y)
    for ix in range(nx):
        for iz in range(nz):
            f00 = vid(ix, 0, iz)
            f10 = vid(ix + 1, 0, iz)
            f01 = vid(ix, 0, iz + 1)
            f11 = vid(ix + 1, 0, iz + 1)
            faces.append((f00, f10, f11))
            faces.append((f00, f11, f01))
            b00 = vid(ix, ny, iz)
            b10 = vid(ix + 1, ny, iz)
            b01 = vid(ix, ny, iz + 1)
            b11 = vid(ix + 1, ny, iz + 1)
            faces.append((b00, b11, b10))
            faces.append((b00, b01, b11))
    # Left (x = 0, -x) & Right (x = lx, +x)
    for iy in range(ny):
        for iz in range(nz):
            l00 = vid(0, iy, iz)
            l10 = vid(0, iy + 1, iz)
            l01 = vid(0, iy, iz + 1)
            l11 = vid(0, iy + 1, iz + 1)
            faces.append((l00, l11, l10))
            faces.append((l00, l01, l11))
            r00 = vid(nx, iy, iz)
            r10 = vid(nx, iy + 1, iz)
            r01 = vid(nx, iy, iz + 1)
            r11 = vid(nx, iy + 1, iz + 1)
            faces.append((r00, r10, r11))
            faces.append((r00, r11, r01))
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


# ===========================================================================
# 1. Stage-B / Stage-C Primitive Exactness (A-1, A-2, A-4)
# ===========================================================================

def test_stage_bc_primitives_two_diff_split4_and_zero_component_exponent_mask() -> None:
    """Verify TwoDiff exactness, signed int64 4-limb reconstruction, and A-4 zero-component mask."""
    rng = np.random.default_rng(19401)
    a = rng.uniform(-1e4, 1e4, size=500)
    b = rng.uniform(-1e4, 1e4, size=500)
    s, e = mesh_selfint._two_diff(a, b)
    for i in range(500):
        assert Fraction(float(s[i])) + Fraction(float(e[i])) == Fraction(float(a[i])) - Fraction(float(b[i]))

    # Signed int64 limb split exact reconstruction including negative & boundary edges |U| < 2^62.
    edge_vals = np.array([
        0, 1, -1, 65535, 65536, -65536,
        (1 << 48) - 1, -(1 << 48), (1 << 62) - 512, -((1 << 62) - 512),
    ], dtype=np.int64)
    rand_vals = rng.integers(-((1 << 62) - 1024), (1 << 62) - 1024, size=2000, dtype=np.int64)
    vals = np.concatenate([edge_vals, rand_vals])
    l0, l1, l2, l3 = mesh_selfint._split4(vals)
    assert ((l0 >= 0) & (l0 <= 65535)).all()
    assert ((l1 >= 0) & (l1 <= 65535)).all()
    assert ((l2 >= 0) & (l2 <= 65535)).all()
    for i in range(len(vals)):
        recon = int(l0[i]) + (int(l1[i]) << 16) + (int(l2[i]) << 32) + (int(l3[i]) << 48)
        assert recon == int(vals[i])

    # A-4: zero components must be excluded from min/max exponent spread; nonzero tail must fail ok.
    vh = np.array([
        [0.0, 1.0, 2.0],              # zero in col 0, spread = 1 <= 9 -> ok=True
        [0.0, 2.0 ** -100, 0.0],      # 2 zeros, single tiny nonzero -> spread = 0 -> ok=True
        [0.0, 0.0, 0.0],              # all zero -> is_zero=True, ok=True
        [1.0, 2.0 ** 20, 0.0],        # spread = 20 > 9 -> ok=False
        [1.0, 2.0, 3.0],              # nonzero tail -> ok=False
    ], dtype=np.float64)
    vl = np.zeros_like(vh)
    vl[4, 0] = 1e-20
    vi, is_z, ok = mesh_selfint._vec_to_exact_i64(vh, vl)
    assert is_z.tolist() == [False, False, True, False, False]
    assert ok.tolist() == [True, True, True, False, False]
    assert vi[0, 0] == 0 and vi[0, 2] == 2 * vi[0, 1]
    assert vi[1, 0] == 0 and vi[1, 2] == 0 and vi[1, 1] == (1 << 52)


def test_stage_bc_orient_oracles_match_fraction_on_adversarial_zero_and_subnormal_cases() -> None:
    """Every decided sign from _orient3d_stage_b / _orient2d_stage_b matches Fraction; 0 warnings."""
    rng = np.random.default_rng(19402)
    n = 400
    a = rng.normal(size=(n, 3)) + _T_1000
    b = a + rng.normal(size=(n, 3))
    c = a + rng.normal(size=(n, 3))
    d = np.empty_like(a)
    # 1/4 exact coplanar parallelogram (d = a + (b-a) + (c-a)), 1/4 1-ulp off, 1/4 tiny subnormal scale, 1/4 generic
    d[:100] = b[:100] + (c[:100] - a[:100])
    d[100:200] = np.nextafter(b[100:200] + (c[100:200] - a[100:200]), np.inf)
    # Opus A-2 underflow counterexample: coords ~ 1e-89 with diffs ~ 1e-105 -> scale3 ~ 1e-315 (subnormal)
    a[200:300] = 1e-89 + rng.uniform(-1e-105, 1e-105, size=(100, 3))
    b[200:300] = 1e-89 + rng.uniform(-1e-105, 1e-105, size=(100, 3))
    c[200:300] = 1e-89 + rng.uniform(-1e-105, 1e-105, size=(100, 3))
    d[200:300] = 1e-89 + rng.uniform(-1e-105, 1e-105, size=(100, 3))
    d[300:] = a[300:] + rng.normal(size=(100, 3)) * 1e-12

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _, _, _, sgn3, dec3 = mesh_selfint._orient3d_stage_b(a, b, c, d, stage_c=True)
        sgn2, dec2 = mesh_selfint._orient2d_stage_b(a[:, :2], b[:, :2], d[:, :2], stage_c=True)
    assert [w for w in caught if issubclass(w.category, RuntimeWarning)] == []

    # Every decided row MUST match Fraction identically; A-2 subnormal rows must NOT certify a wrong sign.
    for i in range(n):
        if dec3[i]:
            assert int(sgn3[i]) == _exact_orient3d_sign(a[i], b[i], c[i], d[i]), f"3d mismatch row {i}"
        if dec2[i]:
            assert int(sgn2[i]) == _exact_orient2d_sign(a[i, :2], b[i, :2], d[i, :2]), f"2d mismatch row {i}"
    assert int(dec3[:200].sum()) >= 195


# ===========================================================================
# 2. Tilted Flat Grid Bit-Identical Oracle Parity (shared 0/1/2, ||t|| = 1000 mm)
# ===========================================================================

def test_tilted_grid_tri_tri_and_coplanar_overlap_zero_mismatches_and_low_fallback(monkeypatch) -> None:
    """Tilted 14x14 grid at ||t||=1000 mm: 0 mismatches vs Fraction on _tri_tri & _coplanar_overlap."""
    rng = np.random.default_rng(19403)
    v0, f = _make_flat_grid(14, 14, extent=26.0)
    v = v0 @ _rot(rng).T + _T_1000
    tri = v[f]
    eps = 1e-9 * float(max((v.max(axis=0) - v.min(axis=0)).max(), 1.0))
    pairs = mesh_selfint._candidate_pairs(tri, None, eps)
    tlo, thi = tri.min(axis=1), tri.max(axis=1)
    keep = (tlo[pairs[:, 0]] <= thi[pairs[:, 1]] + eps).all(axis=1) & (tlo[pairs[:, 1]] <= thi[pairs[:, 0]] + eps).all(axis=1)
    pairs = pairs[keep]
    t1, t2 = tri[pairs[:, 0]], tri[pairs[:, 1]]
    assert len(pairs) > 1000

    orig_tt = mesh_selfint._exact_tri_tri_pair
    orig_cop = mesh_selfint._exact_coplanar_overlap_pair
    counts = {"tt": 0, "cop": 0}

    def count_tt(a, b):
        counts["tt"] += 1
        return orig_tt(a, b)

    def count_cop(a, b):
        counts["cop"] += 1
        return orig_cop(a, b)

    monkeypatch.setattr(mesh_selfint, "_exact_tri_tri_pair", count_tt)
    monkeypatch.setattr(mesh_selfint, "_exact_coplanar_overlap_pair", count_cop)

    hit, cop = mesh_selfint._tri_tri(t1, t2, eps)
    cop_idx = np.flatnonzero(cop)
    ov_cop = mesh_selfint._coplanar_overlap(t1[cop_idx], t2[cop_idx])

    # Also test near-coplanar pairs routed through _coplanar_overlap
    fa, fb = f[pairs[:, 0]], f[pairs[:, 1]]
    shared = (fa[:, :, None] == fb[:, None, :]).sum(axis=(1, 2))
    h_masked = hit & (shared < 2)
    cand = np.flatnonzero((shared < 3) & (~h_masked) & (~cop))
    near = mesh_selfint._near_coplanar_shared(t1[cand], t2[cand], fa[cand], fb[cand])
    sel = cand[near]
    ov_near = mesh_selfint._coplanar_overlap(t1[sel], t2[sel])

    # Verify 0 mismatches against exact Fraction oracles on ALL candidate pairs.
    tt_mismatches = 0
    for i in range(len(pairs)):
        eh, ec = orig_tt(t1[i], t2[i])
        if bool(hit[i]) != eh or bool(cop[i]) != ec:
            tt_mismatches += 1
    assert tt_mismatches == 0

    cop_mismatches = 0
    for j, idx in enumerate(cop_idx.tolist()):
        if bool(ov_cop[j]) != orig_cop(t1[idx], t2[idx]):
            cop_mismatches += 1
    for j, idx in enumerate(sel.tolist()):
        if bool(ov_near[j]) != orig_cop(t1[idx], t2[idx]):
            cop_mismatches += 1
    assert cop_mismatches == 0
    assert counts["cop"] == 0
    # T-3 allows rare parallel-normal float D ties to fall back to Fraction, but >=98% must resolve fast.
    assert counts["tt"] <= max(20, int(0.02 * len(pairs))), f"too many exact_tt fallbacks: {counts['tt']}/{len(pairs)}"


# ===========================================================================
# 3. #182 1,500 Random Rotated Slivers (aspect=1e6, ||t||=0 & 1000 mm, axis-straddling)
# ===========================================================================

def test_1500_random_rotated_slivers_and_axis_straddling_zero_mismatches() -> None:
    """1,500 adversarial slivers (aspect=1e6, shared 0/1/2, vertex/edge-on-plane, axis-straddling): 0 mismatches."""
    rng = np.random.default_rng(19404)
    n = 1500
    t1_list = np.empty((n, 3, 3), dtype=np.float64)
    t2_list = np.empty((n, 3, 3), dtype=np.float64)
    L = 10.0
    h = L / 1e6

    for i in range(n):
        mode = i % 6
        a = np.array([[0.0, 0.0, 0.0], [L, 0.0, 0.0], [0.7 * L, h, 0.0]], dtype=np.float64)
        if mode == 0:  # shared-edge near-coplanar fold
            z_off = rng.choice([-1e-13, 0.0, 1e-13, 1e-6])
            b = np.array([[0.0, 0.0, 0.0], [L, 0.0, 0.0], [0.5 * L, rng.uniform(-h, h), z_off]], dtype=np.float64)
        elif mode == 1:  # shared-vertex sliver
            b = np.array([
                [0.0, 0.0, 0.0],
                [0.8 * L, rng.uniform(-h, h), rng.uniform(-1e-12, 1e-12)],
                [0.4 * L, rng.uniform(-h, h), rng.uniform(-1e-12, 1e-12)],
            ], dtype=np.float64)
        elif mode == 2:  # vertex-on-plane / edge-on-plane touching sliver
            b = np.array([
                [0.3 * L, 0.2 * h, 0.0],
                [0.6 * L, 0.2 * h, rng.choice([0.0, 1e-12, -1e-12])],
                [0.5 * L, 0.5 * h, rng.uniform(-1e-8, 1e-8)],
            ], dtype=np.float64)
        elif mode == 3:  # disjoint-vertex coplanar / near-coplanar sliver
            b = np.array([
                [0.2 * L, 0.05 * h, 0.0],
                [0.6 * L, 0.05 * h, 0.0],
                [0.5 * L, 0.3 * h, 0.0],
            ], dtype=np.float64)
            if rng.random() < 0.5:
                b[:, 2] += rng.uniform(-1e-13, 1e-13, size=3)
        elif mode == 4:  # axis-straddling across x=0, y=0, z=0 (forces nonzero TwoDiff tails!)
            a = np.array([[-1e-3, -1e-3, 0.0], [1e4, 1e-3, 0.0], [5e3, 1e-2, 0.0]], dtype=np.float64)
            b = np.array([[-2e-3, 1e-3, -1e-13], [1e4, -2e-3, 1e-13], [4e3, 5e-3, 0.0]], dtype=np.float64)
        else:  # piercing vs barely-missing oblique sliver
            dz = rng.choice([-1e-12, 1e-12])
            b = np.array([
                [0.5 * L, 0.2 * h, -1e-6],
                [0.5 * L, 0.2 * h, 1e-6],
                [0.5 * L + 1e-3, 0.2 * h + dz, 0.0],
            ], dtype=np.float64)

        R = _rot(rng)
        if mode == 4:
            # Keep straddling origin so TwoDiff tails are genuinely nonzero
            t = rng.uniform(-1e-4, 1e-4, size=3)
        elif i % 2 == 0:
            t = np.zeros(3, dtype=np.float64)
        else:
            d_dir = rng.normal(size=3)
            t = d_dir * (1000.0 / np.linalg.norm(d_dir))
        t1_list[i] = a @ R.T + t
        t2_list[i] = b @ R.T + t

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        hit, cop = mesh_selfint._tri_tri(t1_list, t2_list)
        cop_idx = np.flatnonzero(cop)
        ov = mesh_selfint._coplanar_overlap(t1_list[cop_idx], t2_list[cop_idx])
    assert [w for w in caught if issubclass(w.category, RuntimeWarning)] == []

    mismatches = 0
    for i in range(n):
        eh, ec = mesh_selfint._exact_tri_tri_pair(t1_list[i], t2_list[i])
        if bool(hit[i]) != eh or bool(cop[i]) != ec:
            mismatches += 1
    assert mismatches == 0

    cop_mismatches = 0
    for j, idx in enumerate(cop_idx.tolist()):
        if bool(ov[j]) != mesh_selfint._exact_coplanar_overlap_pair(t1_list[idx], t2_list[idx]):
            cop_mismatches += 1
    assert cop_mismatches == 0


# ===========================================================================
# 4. Near-Coplanar Drop-Axis Tie-Break Parity (A-5)
# ===========================================================================

def test_near_coplanar_drop_axis_tie_break_parity_a5() -> None:
    """A-5: near-coplanar pairs with |n_x| == |n_y| or +/-1 ulp ties match _exact_coplanar_overlap_pair 100%."""
    rng = np.random.default_rng(19405)
    t1_rows: List[np.ndarray] = []
    t2_rows: List[np.ndarray] = []

    # Plane x + y = 0 has exact normal n = (1, 1, 0), so |n_x| == |n_y| (tie broken to drop=0).
    # Perturb triangle A by 0, +1..3 ulp, -1..3 ulp so float argmax vs exact argmax is stressed,
    # and lift triangle B slightly off-plane so dropping x vs dropping y gives DIFFERENT 2D overlaps!
    base_a = np.array([[0.0, 0.0, 0.0], [1.0, -1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    for k in range(120):
        a = base_a.copy()
        if k % 3 == 1:
            a[1, 0] = np.nextafter(a[1, 0], np.inf)
        elif k % 3 == 2:
            a[1, 1] = np.nextafter(a[1, 1], -np.inf)
        # Rotate slightly or translate to 1000 mm to make float n uncertain around |n_x| == |n_y|
        if k >= 60:
            a = a + np.array([1000.0, -1000.0, 500.0], dtype=np.float64)
            if k % 2 == 0:
                a[1, 0] = np.nextafter(a[1, 0], -np.inf)
        # Non-coplanar B touching edge x+y=0 in one projection and slightly separated in the other!
        off = float(rng.choice([-1e-7, -1e-13, 1e-13, 1e-7]))
        b = a.copy()
        # Shift B along (1, -1, 0) to touch edge z=0, then perturb off plane along (1, 1, 0)
        b[:, 0] += 0.5 + off
        b[:, 1] += -0.5 + off
        b[:, 2] += rng.choice([0.0, 1e-14, -1e-14, 0.25])
        t1_rows.append(a)
        t2_rows.append(b)

    t1 = np.asarray(t1_rows, dtype=np.float64)
    t2 = np.asarray(t2_rows, dtype=np.float64)
    got = mesh_selfint._coplanar_overlap(t1, t2)
    mismatches = 0
    for i in range(len(t1)):
        exp = mesh_selfint._exact_coplanar_overlap_pair(t1[i], t2[i])
        if bool(got[i]) != exp:
            mismatches += 1
    assert mismatches == 0


# ===========================================================================
# 5. Disjoint-AABB Coplanarity, Exact Check Order (A-6), & Shared-Edge Theorem (A-7)
# ===========================================================================

def test_disjoint_aabb_coplanar_exact_degen_order_a6_and_shared_edge_a7() -> None:
    """Verify disjoint-AABB cop==True, exact collinear n==0 -> (False, False) (A-6), and A-7 shared edge."""
    rng = np.random.default_rng(19406)
    R = _rot(rng)

    # 1) Disjoint-AABB coplanar triangles (axis-aligned & tilted + 1000 mm): MUST return (False, True)
    a_disj = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    b_disj = np.array([[10.0, 10.0, 0.0], [11.0, 10.0, 0.0], [10.0, 11.0, 0.0]], dtype=np.float64)
    # 2) Exact-collinear degenerate triangle (n1 == 0, non-zero edges!) sharing all vertices with same plane -> (False, False)
    a_col = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=np.float64)
    b_ok = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    # 3) Tilted exact-collinear triangle (a2 = a0 + 2*(a1-a0) in binary exact) -> (False, False)
    p0 = np.array([100.0, -200.0, 300.0], dtype=np.float64)
    d1 = np.array([0.5, 0.25, -0.125], dtype=np.float64)
    a_col_t = np.array([p0, p0 + d1, p0 + 2.0 * d1], dtype=np.float64)
    b_ok_t = np.array([p0, p0 + d1, p0 + np.array([0.0, 1.0, 0.0])], dtype=np.float64)
    # 4) Shared-edge non-coplanar pair (A-7): direct _tri_tri -> (True, False)
    a_se = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 1.0, 0.0]], dtype=np.float64) @ R.T + _T_1000
    b_se = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 0.0, 1e-12]], dtype=np.float64) @ R.T + _T_1000

    t1 = np.stack([a_disj, a_disj @ R.T + _T_1000, a_col, b_ok, a_col_t, b_ok_t, a_se], axis=0)
    t2 = np.stack([b_disj, b_disj @ R.T + _T_1000, b_ok, a_col, b_ok_t, a_col_t, b_se], axis=0)
    hit, cop = mesh_selfint._tri_tri(t1, t2)
    for i in range(len(t1)):
        eh, ec = mesh_selfint._exact_tri_tri_pair(t1[i], t2[i])
        assert (bool(hit[i]), bool(cop[i])) == (eh, ec), f"case {i} mismatch"
    assert (bool(hit[0]), bool(cop[0])) == (False, True)
    assert (bool(hit[2]), bool(cop[2])) == (False, False)
    assert (bool(hit[3]), bool(cop[3])) == (False, False)
    assert (bool(hit[4]), bool(cop[4])) == (False, False)
    assert (bool(hit[5]), bool(cop[5])) == (False, False)
    assert (bool(hit[6]), bool(cop[6])) == (True, False)


# ===========================================================================
# 6. Extreme Scales 1e-300..1e290 with 0 RuntimeWarnings (A-2)
# ===========================================================================

def test_extreme_scales_1e_minus_300_to_1e290_zero_runtime_warnings_and_parity() -> None:
    """Subnormals (1e-300), product-underflow (1e-89 +/- 1e-105), mixed scales, and 1e290: 0 warnings & 0 mismatches."""
    rng = np.random.default_rng(19407)
    t1_rows: List[np.ndarray] = []
    t2_rows: List[np.ndarray] = []

    scales = [1e-300, 1e-200, 1e-150, 2.0 ** -401, 2.0 ** -399, 1e-89, 1.0, 1e100, 2.0 ** 399, 2.0 ** 401, 1e155, 1e290]
    for sc in scales:
        for _ in range(15):
            a = rng.uniform(-2.0, 2.0, size=(3, 3)) * sc
            b = rng.uniform(-2.0, 2.0, size=(3, 3)) * sc
            t1_rows.append(a)
            t2_rows.append(b)
        # Coplanar overlapping & disjoint at every scale
        t1_rows.append(np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]], dtype=np.float64) * sc)
        t2_rows.append(np.array([[0.5, 0.5, 0.0], [2.5, 0.5, 0.0], [0.5, 2.5, 0.0]], dtype=np.float64) * sc)
        t1_rows.append(np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64) * sc)
        t2_rows.append(np.array([[2.0, 2.0, 0.0], [3.0, 2.0, 0.0], [2.0, 3.0, 0.0]], dtype=np.float64) * sc)

    # Mixed scale: tiny triangle (2^-500) + huge offset vertex (2^300) -> scale3 = 2^-700 passes naive scale3 gate
    # but fails per-factor gate [2^-400, 2^400] (falls back cleanly to Fraction with 0 warnings!).
    tiny_s = float(2.0 ** -500)
    huge_s = float(2.0 ** 300)
    for _ in range(20):
        a = np.array([[0.0, 0.0, 0.0], [tiny_s, 0.0, 0.0], [0.0, tiny_s, 0.0]], dtype=np.float64)
        b = np.array([[0.0, 0.0, -huge_s], [0.0, 0.0, huge_s], [tiny_s * 0.25, tiny_s * 0.25, 0.0]], dtype=np.float64)
        t1_rows.append(a)
        t2_rows.append(b)

    t1 = np.asarray(t1_rows, dtype=np.float64)
    t2 = np.asarray(t2_rows, dtype=np.float64)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        hit, cop = mesh_selfint._tri_tri(t1, t2)
        cop_idx = np.flatnonzero(cop)
        ov = mesh_selfint._coplanar_overlap(t1[cop_idx], t2[cop_idx])

    runtime_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert runtime_warns == [], f"Emitted RuntimeWarnings: {[str(w.message) for w in runtime_warns]}"

    for i in range(len(t1)):
        eh, ec = mesh_selfint._exact_tri_tri_pair(t1[i], t2[i])
        assert (bool(hit[i]), bool(cop[i])) == (eh, ec), f"extreme scale mismatch at {i}"
    for j, idx in enumerate(cop_idx.tolist()):
        assert bool(ov[j]) == mesh_selfint._exact_coplanar_overlap_pair(t1[idx], t2[idx])


# ===========================================================================
# 7. Wave19-Geom P1-1 Double Sheet & check_patch=True/False Preservation
# ===========================================================================

def test_wave19_p1_1_double_sheet_folds_and_check_patch_parity() -> None:
    """Rotated disjoint-vertex double sheet, shared-edge/vertex folds, and clean fan preserve check_patch semantics."""
    rng = np.random.default_rng(19408)
    # 1) Disjoint-vertex zero-thickness double sheet
    v_ds = np.array([[0, 0, 0], [4, 0, 0], [0, 4, 0], [1, 1, 0], [5, 1, 0], [1, 5, 0]], dtype=np.float64)
    f_ds = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)
    # 2) Shared-edge 180-deg fold
    v_ef = np.array([[0, 0, 0], [4, 0, 0], [2, 2, 0], [2, 1, 0]], dtype=np.float64)
    f_ef = np.array([[0, 1, 2], [1, 0, 3]], dtype=np.int64)
    # 3) Shared-vertex overlapping coplanar fold
    v_vf = np.array([[0, 0, 0], [4, 0, 0], [0, 4, 0], [3, 1, 0], [1, 3, 0]], dtype=np.float64)
    f_vf = np.array([[0, 1, 2], [0, 3, 4]], dtype=np.int64)
    # 4) Clean flat fan
    v_fn, f_fn = _make_flat_grid(6, 6, extent=10.0)

    # Identity exact checks: check_patch=False vs check_patch=True
    assert mesh_selfint.self_intersections(v_ds, f_ds, check_patch=False) == (0, 1)
    assert mesh_selfint.self_intersections(v_ds, f_ds, check_patch=True) == (1, 1)
    assert mesh_selfint.self_intersections(v_ef, f_ef, check_patch=False) == (0, 0)
    assert mesh_selfint.self_intersections(v_ef, f_ef, check_patch=True) == (1, 1)
    assert mesh_selfint.self_intersections(v_vf, f_vf, check_patch=False) == (0, 0)
    assert mesh_selfint.self_intersections(v_vf, f_vf, check_patch=True) == (1, 1)
    assert mesh_selfint.self_intersections(v_fn, f_fn, check_patch=False)[0] == 0
    assert mesh_selfint.self_intersections(v_fn, f_fn, check_patch=True)[0] == 0

    for _ in range(15):
        R = _rot(rng)
        t = rng.normal(size=3)
        t = t * (1000.0 / np.linalg.norm(t))

        # Under SE(3), rounding may lift v_ds into a tiny transverse crossing or a separated near-coplanar
        # sheet: check_patch=False must match exact _exact_tri_tri_pair, while check_patch=True always hits.
        v_ds_t = v_ds @ R.T + t
        eh, ec = mesh_selfint._exact_tri_tri_pair(v_ds_t[f_ds[0]], v_ds_t[f_ds[1]])
        h_nc, c_nc, p_nc = mesh_selfint.self_intersections(v_ds_t, f_ds, check_patch=False, return_pairs=True)
        assert (h_nc, c_nc) == (int(eh), int(ec))
        assert len(p_nc) == h_nc
        h_cp, _, p_cp = mesh_selfint.self_intersections(v_ds_t, f_ds, check_patch=True, return_pairs=True)
        assert h_cp == 1 and p_cp.tolist() == [[0, 1]]

        assert mesh_selfint.self_intersections(v_ef @ R.T + t, f_ef, check_patch=False) == (0, 0)
        assert mesh_selfint.self_intersections(v_ef @ R.T + t, f_ef, check_patch=True)[0] == 1

        assert mesh_selfint.self_intersections(v_vf @ R.T + t, f_vf, check_patch=False) == (0, 0)
        assert mesh_selfint.self_intersections(v_vf @ R.T + t, f_vf, check_patch=True)[0] == 1

        assert mesh_selfint.self_intersections(v_fn @ R.T + t, f_fn, check_patch=False)[0] == 0
        assert mesh_selfint.self_intersections(v_fn @ R.T + t, f_fn, check_patch=True)[0] == 0


# ===========================================================================
# 8. Counter-Based Regression Gate + Lenient Timing Check on >=20k-Face Tilted Hollow Shell (A-8)
# ===========================================================================

def test_tilted_20k_hollow_shell_counter_gate_and_lenient_timing(monkeypatch) -> None:
    """A-8: >=20,000-face tilted closed shell at ||t||~1000 mm resolves with near-zero Fraction calls & clean speed."""
    rng = np.random.default_rng(19409)
    # 50x50 bottom + 50x50 top + 4 side walls of 50x25 = 20,000 triangles!
    v0, f = _make_closed_box_grid(50, 50, 25, (40.0, 40.0, 20.0))
    assert len(f) == 20000
    v = v0 @ _rot(rng).T + _T_1000

    orig_tt = mesh_selfint._exact_tri_tri_pair
    orig_cop = mesh_selfint._exact_coplanar_overlap_pair
    counts = {"tt": 0, "cop": 0}

    def count_tt(a, b):
        counts["tt"] += 1
        return orig_tt(a, b)

    def count_cop(a, b):
        counts["cop"] += 1
        return orig_cop(a, b)

    monkeypatch.setattr(mesh_selfint, "_exact_tri_tri_pair", count_tt)
    monkeypatch.setattr(mesh_selfint, "_exact_coplanar_overlap_pair", count_cop)

    t0 = time.perf_counter()
    hits, cops = mesh_selfint.self_intersections(v, f, check_patch=True)
    elapsed = time.perf_counter() - t0

    assert hits == 0
    assert cops >= 0
    # Counter-based gate (deterministic across CPU speeds / Windows / CI):
    assert counts["cop"] == 0, f"unexpected _exact_coplanar_overlap_pair calls: {counts['cop']}"
    assert counts["tt"] <= 500, f"too many _exact_tri_tri_pair calls on 20k tilted shell: {counts['tt']}"
    # Lenient wall-clock sanity bound (A-8: avoid flaky <1.0s absolute threshold).
    assert elapsed < 10.0, f"20k tilted shell self_intersections took {elapsed:.2f}s (expected << 10s)"


# ===========================================================================
# 9. Python 3.9 AST & Governance Hygiene
# ===========================================================================

def test_py39_ast_clean_on_owned_files() -> None:
    """Both owned files parse cleanly under Python 3.9 AST and use future annotations."""
    for rel in ("ivn/mesh_selfint.py", "tests/test_v2_194_fast_coplanar_selfint.py"):
        src = (_REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "from __future__ import annotations" in src
        ast.parse(src, filename=rel, feature_version=(3, 9))
