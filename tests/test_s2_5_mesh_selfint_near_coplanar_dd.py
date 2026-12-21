"""S2-5 adversarial parity, boundary, extreme-scale & real-case suite for Stage-B DD `_near_coplanar_shared`.

Covers:
- >= 50,000 adversarial pairs verified bit-for-bit against exact-rational ``_exact_tip_near_plane``
  with ``warnings.simplefilter("error", RuntimeWarning)``:
  1) 15,000 tilted / SE(3)-rotated flat-cap pairs (``||T|| = 1000 mm``, shared 0/1/2 vertices
     plus duplicate-coord distinct-ID ``eq_tip``): 0 mismatches & 0 ``_exact_tip_near_plane`` fallbacks.
  2) 15,000 boundary-straddling pairs engineered around ``|det_*| = 4 * sens_* * (1 +- delta)``
     for ``delta in (1e-12, 1e-14, 1e-15, 0.0)``: 0 mismatches across all deltas & 0 fallbacks
     for ``delta >= 1e-12`` (including exact rational equality ``|det_*| == 4 * sens_*``).
  3) 10,000 rotated hair-thin folds & near-collinear slivers (aspect ``1e6..1e12``, nonzero
     ``TwoDiff`` tails) + 5,000 exact-zero collinear triangles: 0 mismatches & 0 ``Fraction``
     calls on exact-zero Stage-C normals.
  4) 5,000 extreme-exponent & non-finite pairs (``1e-300``, ``1e-200``, ``2**-265``,
     ``1e+200``, ``NaN``/``+-Inf``): 0 mismatches & 0 ``RuntimeWarning``s.
- R1 ``finfo.max`` / ``2**1023`` parity: ``np.spacing(scale) == inf`` raises ``OverflowError``
  identically on both ``_exact_tip_near_plane`` and ``_near_coplanar_shared``.
- R2/R4 direct ``_near_coplanar_tip_stage_b`` contracts (self-contained ``errstate`` with
  ``under="ignore"`` and explicit ``n_cert_nz`` guard).
- R3 chunking invariance (``_NEAR_COPLANAR_CHUNK + 137`` vs smaller chunks -> bit-identical)
  and lazy DD allocation (zero DD calls when Stage A resolves 100%).
- Real-case parity & measured speedup on ``real_lower`` and ``real_upper`` (0.38 mm Preview
  and ``real_lower`` 0.23 mm Package when ``IMPLANTVN_DEMO_BUNDLE_DIR`` is available).
- Python 3.9 AST cleanliness on both owned files.
"""
from __future__ import annotations

import ast
import os
from pathlib import Path
import sys
import tempfile
import time
import warnings
from typing import Dict, Optional, Tuple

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


def _exact_near_coplanar_shared_ref(
    t1: np.ndarray, t2: np.ndarray, fa: np.ndarray, fb: np.ndarray
) -> np.ndarray:
    """Pure exact-rational oracle for ``_near_coplanar_shared`` (exact pre-S2-5 semantics)."""
    m = len(t1)
    out = np.zeros(m, dtype=bool)
    if m == 0:
        return out
    match = fa[:, :, None] == fb[:, None, :]
    shared_a = match.any(axis=2)
    shared_b = match.any(axis=1)
    exact_fn = mesh_selfint._exact_tip_near_plane
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        scale = np.maximum(np.abs(t1).max(axis=(1, 2)), np.abs(t2).max(axis=(1, 2)))
        valid = np.flatnonzero(np.isfinite(scale))
    for i in valid.tolist():
        ulp = float(np.spacing(scale[i]))
        ok = True
        for side in (0, 1):
            tri = t1[i] if side == 0 else t2[i]
            other = t2[i] if side == 0 else t1[i]
            osh = shared_b[i] if side == 0 else shared_a[i]
            if (tri[1] == tri[0]).all() or (tri[2] == tri[0]).all():
                ok = False
                break
            for k in range(3):
                if osh[k]:
                    continue
                if not exact_fn(tri, other[k], ulp):
                    ok = False
                    break
            if not ok:
                break
        out[i] = ok
    return out


def _install_counters(monkeypatch) -> Dict[str, int]:
    orig_exact = mesh_selfint._exact_tip_near_plane
    orig_stageb = mesh_selfint._near_coplanar_tip_stage_b
    counts = {"exact": 0, "stageb_calls": 0, "stageb_rows": 0}

    def wrap_exact(tri, tip, ulp):
        counts["exact"] += 1
        return orig_exact(tri, tip, ulp)

    def wrap_stageb(*args, **kwargs):
        counts["stageb_calls"] += 1
        counts["stageb_rows"] += len(args[0])
        return orig_stageb(*args, **kwargs)

    monkeypatch.setattr(mesh_selfint, "_exact_tip_near_plane", wrap_exact)
    monkeypatch.setattr(mesh_selfint, "_near_coplanar_tip_stage_b", wrap_stageb)
    return counts


# ===========================================================================
# 1. 15,000 Tilted / SE(3)-Rotated Flat-Cap Pairs (shared 0/1/2 + eq_tip)
# ===========================================================================

def test_01_tilted_flat_cap_15k_zero_mismatch_zero_fallback(monkeypatch) -> None:
    """15,000 SE(3)-rotated flat-cap pairs (||T||=1000 mm, shared 0/1/2 + eq_tip): 0 mismatches & 0 fallbacks."""
    rng = np.random.default_rng(20260501)
    n_tot = 15_000
    t1 = np.empty((n_tot, 3, 3), dtype=np.float64)
    t2 = np.empty((n_tot, 3, 3), dtype=np.float64)
    fa = np.empty((n_tot, 3), dtype=np.int64)
    fb = np.empty((n_tot, 3), dtype=np.int64)

    # Generate slender flat-cap fan triangles (e1 ~ 15..55 mm, shallow angle / narrow base
    # similar to ios_close flat caps) in 20 random SE(3) frames at ||T||=1000 mm so Stage A
    # det_err exceeds 4*sens on thousands of pairs and Stage B genuinely resolves them.
    n_groups = 20
    per_group = n_tot // n_groups
    offset = 0
    for g in range(n_groups):
        R = _rot(rng)
        tr = rng.normal(size=3)
        tr = tr * (1000.0 / np.linalg.norm(tr))
        base_xy = rng.uniform(-15.0, 15.0, size=(per_group, 2))
        ang = rng.uniform(0.0, 2.0 * np.pi, size=per_group)
        L1 = rng.uniform(20.0, 55.0, size=per_group)
        u_dir = np.column_stack([np.cos(ang), np.sin(ang)])
        v_dir = np.column_stack([-np.sin(ang), np.cos(ang)])
        e1_xy = u_dir * L1[:, None]
        # Slender fan-cap triangles: longitudinal 10..40 mm, transverse 0.3..1.5 mm
        e2_xy = (
            u_dir * rng.uniform(10.0, 40.0, size=(per_group, 1))
            + v_dir * rng.uniform(0.3, 1.5, size=(per_group, 1)) * rng.choice([-1.0, 1.0], size=(per_group, 1))
        )

        p0 = np.column_stack([base_xy, np.zeros(per_group)])
        p1 = np.column_stack([base_xy + e1_xy, np.zeros(per_group)])
        p2 = np.column_stack([base_xy + e2_xy, np.zeros(per_group)])

        # Split each group of 750 into:
        # 200 shared==2 (edge), 200 shared==1 (vertex), 200 shared==0 (disjoint), 150 eq_tip (distinct IDs)
        s0, s1, s2, s3 = 200, 400, 600, 750
        q0 = np.empty_like(p0)
        q1 = np.empty_like(p1)
        q2 = np.empty_like(p2)

        # shared==2: share (p0, p1), tip q2 in plane or offset by 0 / 1e-13 / 1e-11 / 1e-6 mm
        q0[:s0] = p0[:s0]
        q1[:s0] = p1[:s0]
        z_off_0 = rng.choice([0.0, 0.0, 0.0, 1e-14, 1e-11, -1e-9, 1e-5], size=s0)
        q2[:s0] = np.column_stack([base_xy[:s0] + 0.5 * e1_xy[:s0] - 0.8 * e2_xy[:s0], z_off_0])

        # shared==1: share p0, tips q1, q2 in plane or slightly separated
        q0[s0:s1] = p0[s0:s1]
        z_off_1 = rng.choice([0.0, 0.0, 0.0, 1e-14, 5e-11, -1e-7], size=s1 - s0)
        q1[s0:s1] = np.column_stack([base_xy[s0:s1] - 0.9 * e1_xy[s0:s1], z_off_1])
        q2[s0:s1] = np.column_stack([base_xy[s0:s1] + 0.7 * e2_xy[s0:s1], z_off_1 * 0.5])

        # shared==0: disjoint vertices, mix of coplanar double sheets and separated sheets
        shift = rng.uniform(-0.4, 0.4, size=(s2 - s1, 2))
        z_off_2 = rng.choice([0.0, 0.0, 0.0, 1e-14, 1e-10, 1e-5], size=s2 - s1)
        q0[s1:s2] = np.column_stack([base_xy[s1:s2] + shift, z_off_2])
        q1[s1:s2] = np.column_stack([base_xy[s1:s2] + shift + e1_xy[s1:s2], z_off_2])
        q2[s1:s2] = np.column_stack([base_xy[s1:s2] + shift + e2_xy[s1:s2], z_off_2])

        # eq_tip: distinct vertex IDs, yet 1, 2, or 3 vertices have bit-identical coords
        q0[s2:s3] = p0[s2:s3]
        q1[s2:s3] = p1[s2:s3]
        q2[s2:s3] = p2[s2:s3]
        # Half have 1 vertex moved in-plane, half have all 3 coincident
        half_eq = (s3 - s2) // 2
        q2[s2:s2 + half_eq] = np.column_stack([
            base_xy[s2:s2 + half_eq] + 0.3 * e1_xy[s2:s2 + half_eq] + 0.4 * e2_xy[s2:s2 + half_eq],
            np.zeros(half_eq),
        ])

        # Apply rigid transform SE(3) at ||T|| = 1000 mm
        P = np.stack([p0, p1, p2], axis=1) @ R.T + tr
        Q = np.stack([q0, q1, q2], axis=1) @ R.T + tr
        # Ensure exact bit-identity for shared vertices & eq_tip vertices after SE(3)
        Q[:s0, 0] = P[:s0, 0]
        Q[:s0, 1] = P[:s0, 1]
        Q[s0:s1, 0] = P[s0:s1, 0]
        Q[s2:s3, 0] = P[s2:s3, 0]
        Q[s2:s3, 1] = P[s2:s3, 1]
        Q[s2 + half_eq:s3, 2] = P[s2 + half_eq:s3, 2]
        # Inject -0.0 vs +0.0 on a slice of eq_tip (at origin for exact zero coord)
        if g == 0:
            P[s2:s2 + 20, :, 2] = 0.0
            Q[s2:s2 + 20, :, 2] = -0.0

        sl = slice(offset, offset + per_group)
        t1[sl] = P
        t2[sl] = Q
        fa[sl] = np.array([0, 1, 2], dtype=np.int64)
        fb[offset:offset + s0] = np.array([0, 1, 3], dtype=np.int64)
        fb[offset + s0:offset + s1] = np.array([0, 3, 4], dtype=np.int64)
        fb[offset + s1:offset + s3] = np.array([3, 4, 5], dtype=np.int64)
        offset += per_group

    ref = _exact_near_coplanar_shared_ref(t1, t2, fa, fb)
    counts = _install_counters(monkeypatch)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        got = mesh_selfint._near_coplanar_shared(t1, t2, fa, fb)

    mismatches = int(np.count_nonzero(got != ref))
    assert mismatches == 0, f"tilted flat-cap mismatches={mismatches}"
    assert counts["exact"] == 0, f"expected 0 Fraction fallbacks on tilted flat caps, got {counts['exact']}"
    assert counts["stageb_rows"] >= 5_000, f"Stage B barely exercised: {counts['stageb_rows']} rows"


# ===========================================================================
# 2. 15,000 Boundary-Straddling Pairs Around |det_*| = 4 * sens_* * (1 +- delta)
# ===========================================================================

def _build_boundary_pairs(
    rng: np.random.Generator, count: int, delta: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct shared-edge pairs with |det_*| = 4 * sens_* * (1 +- delta) across scales & axes."""
    t1 = np.empty((count, 3, 3), dtype=np.float64)
    t2 = np.empty((count, 3, 3), dtype=np.float64)
    fa = np.broadcast_to(np.array([0, 1, 2], dtype=np.int64), (count, 3)).copy()
    fb = np.broadcast_to(np.array([0, 1, 3], dtype=np.int64), (count, 3)).copy()

    # Exact rational equality construction for delta == 0.0 on first 1000 rows:
    # With scale = 2^p (p in 4..14), ulp = 2^(p-52), L = 1.0 + 8.0 * ulp is exact,
    # and z = 4.0 * L * ulp = 4*ulp + 32*ulp^2 is exact in float64 -> |det_*| == 4 * sens_* over Q!
    n_exact_eq = 1000 if delta == 0.0 else 0
    for i in range(n_exact_eq):
        p = int(4 + (i % 11))
        S = float(2.0 ** p)
        ulp = float(np.spacing(S))
        L = 1.0 + 8.0 * ulp
        z0 = 4.0 * L * ulp  # exact: |det_*| == 4 * sens_*
        mode = i % 3
        if mode == 0:
            z = z0
        elif mode == 1:
            z = float(np.nextafter(z0, np.inf))
        else:
            z = float(np.nextafter(z0, -np.inf))
        if (i // 3) % 2 == 1:
            z = -z
        # Permute axes so x, y, z all serve as plane normal
        ax = i % 3
        a = np.array([S, 0.0, 0.0], dtype=np.float64)
        b = np.array([S + L, 0.0, 0.0], dtype=np.float64)
        c = np.array([S, L, 0.0], dtype=np.float64)
        d = np.array([S, 0.0, z], dtype=np.float64)
        if ax:
            a = np.roll(a, ax)
            b = np.roll(b, ax)
            c = np.roll(c, ax)
            d = np.roll(d, ax)
        t1[i] = [a, b, c]
        t2[i] = [a, b, d]

    # General 2D-rotated in-plane triangles at scale S in {1, 16, 256, 1024, 8192},
    # solving |nz|*|z| = 4 * (A0 + A1*|z|) * ulp * (1 + sgn * delta) with z centered at 0
    # so float64 has full 53-bit precision on z!
    rem = count - n_exact_eq
    if rem > 0:
        exps = rng.choice([0, 4, 8, 10, 13], size=rem)
        S_arr = (2.0 ** exps).astype(np.float64)
        theta = rng.uniform(0.0, 2.0 * np.pi, size=rem)
        ct, st = np.cos(theta), np.sin(theta)
        L1 = rng.uniform(0.25, 1.5, size=rem)
        L2 = rng.uniform(0.25, 1.5, size=rem)
        e1x = L1 * ct
        e1y = L1 * st
        e2x = -L2 * st + 0.15 * L2 * ct
        e2y = L2 * ct + 0.15 * L2 * st

        # Place base vertex so max(|t1|, |t2|) stays in [S, 1.8*S) -> constant ulp = spacing(S)
        ax_v = S_arr * (1.0 + rng.uniform(0.05, 0.35, size=rem))
        ay_v = S_arr * rng.uniform(-0.35, 0.35, size=rem)
        bx_v = ax_v + e1x
        by_v = ay_v + e1y
        cx_v = ax_v + e2x
        cy_v = ay_v + e2y
        # Tip projection (rx, ry) well away from edge e1 so side-1 normal is also well-conditioned
        u_coef = rng.uniform(0.2, 0.8, size=rem)
        v_coef = rng.uniform(-1.2, -0.4, size=rem)
        dx_v = ax_v + u_coef * e1x + v_coef * e2x
        dy_v = ay_v + u_coef * e1y + v_coef * e2y

        # Exact float64 edge deltas
        re1x, re1y = bx_v - ax_v, by_v - ay_v
        re2x, re2y = cx_v - ax_v, cy_v - ay_v
        rrx, rry = dx_v - ax_v, dy_v - ay_v

        nz = np.abs(re1x * re2y - re1y * re2x)
        c2z = np.abs(re2x * rry - re2y * rrx)
        c3z = np.abs(rrx * re1y - rry * re1x)
        A0 = nz + c2z + c3z
        A1 = np.abs(re1x) + np.abs(re1y) + np.abs(re2x) + np.abs(re2y)

        scale_xy = np.maximum.reduce([
            np.abs(ax_v), np.abs(ay_v),
            np.abs(bx_v), np.abs(by_v),
            np.abs(cx_v), np.abs(cy_v),
            np.abs(dx_v), np.abs(dy_v),
        ])
        ulp_arr = np.spacing(scale_xy)
        sgn = np.where((np.arange(rem) % 2) == 0, 1.0, -1.0)
        fac = 4.0 * ulp_arr * (1.0 + sgn * delta)
        z_val = (fac * A0) / (nz - fac * A1)
        z_val *= np.where((np.arange(rem) // 2) % 2 == 0, 1.0, -1.0)

        p0 = np.column_stack([ax_v, ay_v, np.zeros(rem)])
        p1 = np.column_stack([bx_v, by_v, np.zeros(rem)])
        p2 = np.column_stack([cx_v, cy_v, np.zeros(rem)])
        pd = np.column_stack([dx_v, dy_v, z_val])

        # Rotate axes in thirds (z-normal, x-normal, y-normal)
        for ax in (1, 2):
            m_ax = (np.arange(rem) % 3) == ax
            p0[m_ax] = np.roll(p0[m_ax], ax, axis=1)
            p1[m_ax] = np.roll(p1[m_ax], ax, axis=1)
            p2[m_ax] = np.roll(p2[m_ax], ax, axis=1)
            pd[m_ax] = np.roll(pd[m_ax], ax, axis=1)

        t1[n_exact_eq:] = np.stack([p0, p1, p2], axis=1)
        t2[n_exact_eq:] = np.stack([p0, p1, pd], axis=1)

    return t1, t2, fa, fb


def test_02_boundary_straddling_15k_deltas(monkeypatch) -> None:
    """15,000 boundary pairs across delta in (1e-12, 1e-14, 1e-15, 0.0): 0 mismatches; 0 fallbacks for 1e-12."""
    rng = np.random.default_rng(20260502)
    plan = [
        (1e-12, 5_000, True),
        (1e-14, 4_000, False),
        (1e-15, 3_000, False),
        (0.0, 3_000, False),
    ]
    total = 0
    for delta, count, expect_zero_fallback in plan:
        t1, t2, fa, fb = _build_boundary_pairs(rng, count, delta)
        ref = _exact_near_coplanar_shared_ref(t1, t2, fa, fb)
        # Sanity: both accepts and rejects present at every delta
        assert int(ref.sum()) > 0 and int((~ref).sum()) > 0, f"degenerate split at delta={delta}"
        counts = _install_counters(monkeypatch)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            got = mesh_selfint._near_coplanar_shared(t1, t2, fa, fb)
        mismatches = int(np.count_nonzero(got != ref))
        assert mismatches == 0, f"boundary delta={delta}: mismatches={mismatches}"
        assert counts["stageb_rows"] >= count, f"Stage B not hit at delta={delta}: {counts['stageb_rows']}"
        if expect_zero_fallback:
            assert counts["exact"] == 0, f"delta={delta}: expected 0 fallbacks, got {counts['exact']}"
        total += count
    assert total == 15_000


# ===========================================================================
# 3. 10,000 Rotated Hair-Thin Slivers + 5,000 Exact-Zero Collinear Triangles
# ===========================================================================

def test_03_rotated_slivers_10k_and_exact_zero_collinear_5k(monkeypatch) -> None:
    """10,000 hair-thin folds/slivers (aspect 1e6..1e12) + 5,000 exact-zero Stage-C collinear triangles."""
    rng = np.random.default_rng(20260503)

    # Part A: 10,000 rotated hair-thin folds & near-collinear slivers at ||T||=1000 mm
    n_sliv = 10_000
    t1_s = np.empty((n_sliv, 3, 3), dtype=np.float64)
    t2_s = np.empty((n_sliv, 3, 3), dtype=np.float64)
    fa_s = np.empty((n_sliv, 3), dtype=np.int64)
    fb_s = np.empty((n_sliv, 3), dtype=np.int64)

    n_rot = 20
    pg = n_sliv // n_rot
    for g in range(n_rot):
        R = _rot(rng)
        tr = rng.normal(size=3)
        tr = tr * (1000.0 / np.linalg.norm(tr))
        L = rng.uniform(1.0, 20.0, size=pg)
        aspect = 10.0 ** rng.uniform(6.0, 12.0, size=pg)
        h = L / aspect
        z_tip = h * rng.choice([0.0, 0.0, 1e-6, 1e-3, 1.0, 1e3], size=pg)

        # Axis-straddling local coords before SE(3) so TwoDiff tails are non-zero
        x0 = rng.uniform(-5.0, 5.0, size=pg)
        y0 = rng.uniform(-5.0, 5.0, size=pg)
        p0 = np.column_stack([x0, y0, np.zeros(pg)])
        p1 = np.column_stack([x0 + L, y0, np.zeros(pg)])
        p2 = np.column_stack([x0 + 0.5 * L, y0 + h, np.zeros(pg)])
        # Hair-thin fold / neighbour sharing edge (p0, p1) or vertex p0 or disjoint
        pd = np.column_stack([x0 + rng.uniform(0.1, 0.9, size=pg) * L, y0 - 0.5 * h, z_tip])

        P = np.stack([p0, p1, p2], axis=1) @ R.T + tr
        Q = np.stack([p0, p1, pd], axis=1) @ R.T + tr
        # Half share edge (0,1), quarter share vertex 0, quarter disjoint
        half = pg // 2
        qtr = (pg * 3) // 4
        Q[:half, 0] = P[:half, 0]
        Q[:half, 1] = P[:half, 1]
        Q[half:qtr, 0] = P[half:qtr, 0]

        sl = slice(g * pg, (g + 1) * pg)
        t1_s[sl] = P
        t2_s[sl] = Q
        fa_s[sl] = [0, 1, 2]
        fb_s[g * pg:g * pg + half] = [0, 1, 3]
        fb_s[g * pg + half:g * pg + qtr] = [0, 3, 4]
        fb_s[g * pg + qtr:(g + 1) * pg] = [3, 4, 5]

    ref_s = _exact_near_coplanar_shared_ref(t1_s, t2_s, fa_s, fb_s)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        got_s = mesh_selfint._near_coplanar_shared(t1_s, t2_s, fa_s, fb_s)
    assert int(np.count_nonzero(got_s != ref_s)) == 0, "rotated sliver mismatch"

    # Part B: 5,000 exact-zero Stage-C collinear triangles (a2 = a0 + k * (a1 - a0))
    # Choose small exact binary floats (integer / quarter-integer in [-64, 64]) so
    # TwoDiff tails are 0 and exponent spread <= 9 -> Stage C certifies n* == 0 with 0 Fraction calls.
    n_col = 5_000
    a0 = rng.integers(-32, 33, size=(n_col, 3)).astype(np.float64)
    d = rng.integers(-16, 17, size=(n_col, 3)).astype(np.float64)
    # Guarantee d != 0 so keep = (e1m > 0) & (e2m > 0) is True and Stage B/C actually runs
    d[:, 0] = np.where((d == 0).all(axis=1), 1.0, d[:, 0])
    k_mul = rng.choice([-2.0, -1.0, -0.5, 0.5, 1.5, 2.0, 3.0, 4.0], size=(n_col, 1))
    a1 = a0 + d
    a2 = a0 + k_mul * d
    # Second triangle non-degenerate, sharing 0/1/2 vertices
    b0 = a0.copy()
    b1 = a1.copy()
    b2 = a0 + rng.integers(-16, 17, size=(n_col, 3)).astype(np.float64) + np.array([0.0, 0.0, 3.0])

    t1_c = np.stack([a0, a1, a2], axis=1)
    t2_c = np.stack([b0, b1, b2], axis=1)
    fa_c = np.broadcast_to(np.array([0, 1, 2], dtype=np.int64), (n_col, 3)).copy()
    fb_c = np.empty((n_col, 3), dtype=np.int64)
    fb_c[:2000] = [0, 1, 3]
    fb_c[2000:3500] = [0, 3, 4]
    fb_c[3500:] = [3, 4, 5]

    ref_c = _exact_near_coplanar_shared_ref(t1_c, t2_c, fa_c, fb_c)
    assert not ref_c.any(), "exact-zero collinear triangles must all be False"

    counts = _install_counters(monkeypatch)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        got_c = mesh_selfint._near_coplanar_shared(t1_c, t2_c, fa_c, fb_c)
    assert int(np.count_nonzero(got_c != ref_c)) == 0
    assert counts["exact"] == 0, f"expected 0 Fraction calls on exact-zero Stage-C normals, got {counts['exact']}"


# ===========================================================================
# 4. 5,000 Extreme-Exponent & Non-Finite Pairs + R1 finfo.max Parity
# ===========================================================================

def test_04_extreme_exponents_5k_and_r1_finfo_max_parity() -> None:
    """5,000 extreme-scale/non-finite pairs (0 mismatches, 0 warnings) + R1 finfo.max OverflowError parity."""
    rng = np.random.default_rng(20260504)
    scales = [1e-300, 1e-200, 2.0 ** -265, 1e200]
    per_sc = 1_000
    n_nf = 1_000
    n_tot = len(scales) * per_sc + n_nf
    t1 = np.empty((n_tot, 3, 3), dtype=np.float64)
    t2 = np.empty((n_tot, 3, 3), dtype=np.float64)
    fa = np.broadcast_to(np.array([0, 1, 2], dtype=np.int64), (n_tot, 3)).copy()
    fb = np.empty((n_tot, 3), dtype=np.int64)

    off = 0
    for sc in scales:
        R = _rot(rng)
        a = rng.uniform(-1.0, 1.0, size=(per_sc, 3)) * sc
        b = a + rng.uniform(0.2, 1.0, size=(per_sc, 3)) * sc
        c = a + (rng.uniform(-1.0, 1.0, size=(per_sc, 3)) @ R.T) * sc
        # Mix coplanar tips (0 offset) and off-plane tips
        d = a + 0.5 * (b - a) + 0.5 * (c - a)
        sep = (np.arange(per_sc) % 2) == 1
        d[sep] += rng.uniform(0.1, 0.5, size=(int(sep.sum()), 3)) * sc
        t1[off:off + per_sc] = np.stack([a, b, c], axis=1)
        t2[off:off + per_sc] = np.stack([a, b, d], axis=1)
        fb[off:off + per_sc // 2] = [0, 1, 3]
        fb[off + per_sc // 2:off + per_sc] = [3, 4, 5]
        off += per_sc

    # 1,000 non-finite pairs (NaN, +Inf, -Inf in various slots)
    base_nf = rng.uniform(-10.0, 10.0, size=(n_nf, 3, 3))
    t1[off:] = base_nf
    t2[off:] = base_nf.copy()
    bad_vals = [np.nan, np.inf, -np.inf]
    for i in range(n_nf):
        val = bad_vals[i % 3]
        if i % 2 == 0:
            t1[off + i, i % 3, (i // 3) % 3] = val
        else:
            t2[off + i, i % 3, (i // 3) % 3] = val
    fb[off:] = [0, 1, 3]

    ref = _exact_near_coplanar_shared_ref(t1, t2, fa, fb)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        got = mesh_selfint._near_coplanar_shared(t1, t2, fa, fb)
    assert int(np.count_nonzero(got != ref)) == 0, "extreme-exponent/non-finite mismatch"
    assert not got[off:].any(), "non-finite rows must all return False"

    # R1: scale == 2**1023 has finite spacing (2**971) -> bit-identical parity with 0 warnings;
    # scale == finfo.max has np.spacing(finfo.max) == inf -> OverflowError parity with _exact_tip_near_plane!
    big_fin = 2.0 ** 1023
    assert np.isfinite(np.spacing(big_fin))
    t1_bf = np.array([[[0.0, 0.0, 0.0], [big_fin, 0.0, 0.0], [0.0, 1.0, 0.0]]], dtype=np.float64)
    t2_bf = np.array([[[0.0, 0.0, 0.0], [big_fin, 0.0, 0.0], [1.0, 1.0, 0.0]]], dtype=np.float64)
    fa_big = np.array([[0, 1, 2]], dtype=np.int64)
    fb_big = np.array([[0, 1, 3]], dtype=np.int64)
    ref_bf = _exact_near_coplanar_shared_ref(t1_bf, t2_bf, fa_big, fb_big)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        got_bf = mesh_selfint._near_coplanar_shared(t1_bf, t2_bf, fa_big, fb_big)
    assert np.array_equal(got_bf, ref_bf)

    fmax = float(np.finfo(np.float64).max)
    with np.errstate(over="ignore"):
        sp_fmax = float(np.spacing(fmax))
    assert np.isinf(sp_fmax)
    # Non-degenerate triangle at scale == finfo.max: both exact and _near_coplanar_shared raise OverflowError
    t1_big = np.array([[[0.0, 0.0, 0.0], [fmax, 0.0, 0.0], [0.0, 1.0, 0.0]]], dtype=np.float64)
    t2_big = np.array([[[0.0, 0.0, 0.0], [fmax, 0.0, 0.0], [1.0, 1.0, 0.0]]], dtype=np.float64)
    with pytest.raises(OverflowError):
        mesh_selfint._exact_tip_near_plane(t1_big[0], t2_big[0, 2], sp_fmax)
    with pytest.raises(OverflowError):
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            mesh_selfint._near_coplanar_shared(t1_big, t2_big, fa_big, fb_big)

    # Degenerate collinear triangle at scale == finfo.max: both return False without raising
    t1_deg = np.array([[[0.0, 0.0, 0.0], [fmax, 0.0, 0.0], [0.5 * fmax, 0.0, 0.0]]], dtype=np.float64)
    assert mesh_selfint._exact_tip_near_plane(t1_deg[0], t2_big[0, 2], sp_fmax) is False
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        res_deg = mesh_selfint._near_coplanar_shared(t1_deg, t2_big, fa_big, fb_big)
    assert res_deg.tolist() == [False]


# ===========================================================================
# 5. Direct Stage-B Helper Contracts (R2 errstate, R4 n_cert_nz guard, empty)
# ===========================================================================

def test_05_stage_b_helper_r2_errstate_and_r4_n_cert_nz_guard() -> None:
    """Direct _near_coplanar_tip_stage_b checks: empty, R2 zero warnings on non-finite, R4 n_cert_nz guard."""
    # Empty input
    z33 = np.zeros((0, 3, 3), dtype=np.float64)
    z3 = np.zeros((0, 3), dtype=np.float64)
    z1 = np.zeros(0, dtype=np.float64)
    zb = np.zeros(0, dtype=bool)
    rj, ac = mesh_selfint._near_coplanar_tip_stage_b(z33, z3, z1, z3, z3, z1, zb, zb, zb)
    assert rj.shape == (0,) and ac.shape == (0,)

    # R2: non-finite det_h / tri / tip / ulp / n_h under warnings->error (even if caller sets no errstate)
    tri_u = np.array([
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        [[np.inf, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        [[0.0, 0.0, 0.0], [1e-200, 0.0, 0.0], [0.0, 1e-200, 0.0]],
    ], dtype=np.float64)
    tip_u = np.array([
        [0.5, 0.5, 0.0],
        [0.5, 0.5, 0.0],
        [np.nan, 0.5, 0.0],
        [0.0, 0.0, 1e-200],
    ], dtype=np.float64)
    ulp_u = np.array([np.inf, 1e-16, 1e-16, np.spacing(1e-200)], dtype=np.float64)
    nh, nl, en, gn = mesh_selfint._cross_dd(tri_u[:, 0], tri_u[:, 1], tri_u[:, 2])
    nz = np.array([True, True, True, True], dtype=bool)
    zz = np.zeros(4, dtype=bool)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        rj2, ac2 = mesh_selfint._near_coplanar_tip_stage_b(tri_u, tip_u, ulp_u, nh, nl, en, gn, nz, zz)
    assert not rj2[:3].any() and not ac2[:3].any()

    # R4: when n_cert_nz is False, clear_acc_b MUST remain False even if tip lies in plane or eq_tip
    tri_ok = np.array([
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
    ], dtype=np.float64)
    tip_ok = np.array([
        [0.25, 0.25, 0.0],  # coplanar interior
        [0.0, 0.0, 0.0],    # eq_tip
    ], dtype=np.float64)
    ulp_ok = np.array([np.spacing(1.0), np.spacing(1.0)], dtype=np.float64)
    nh_ok, nl_ok, en_ok, gn_ok = mesh_selfint._cross_dd(tri_ok[:, 0], tri_ok[:, 1], tri_ok[:, 2])
    rj4, ac4 = mesh_selfint._near_coplanar_tip_stage_b(
        tri_ok, tip_ok, ulp_ok, nh_ok, nl_ok, en_ok, gn_ok,
        n_cert_nz=np.array([False, False], dtype=bool),
        n_cert_zero=np.array([False, False], dtype=bool),
    )
    assert rj4.tolist() == [False, False]
    assert ac4.tolist() == [False, False]


# ===========================================================================
# 6. R3 Chunking Invariance (_NEAR_COPLANAR_CHUNK + 137) & Zero Lazy Allocation
# ===========================================================================

def test_06_chunking_invariance_and_lazy_zero_dd_allocation(monkeypatch) -> None:
    """Chunking across _NEAR_COPLANAR_CHUNK + 137 is bit-identical; Stage-A-only pairs do 0 DD calls."""
    rng = np.random.default_rng(20260506)
    m = mesh_selfint._NEAR_COPLANAR_CHUNK + 137
    R = _rot(rng)
    p0 = rng.uniform(-10.0, 10.0, size=(m, 3))
    p0[:, 2] = 0.0
    p1 = p0 + np.array([0.4, 0.0, 0.0])
    p2 = p0 + np.array([0.0, 0.4, 0.0])
    z_off = np.where((np.arange(m) % 3) == 0, 0.0, np.where((np.arange(m) % 3) == 1, 1e-13, 1.0))
    pd = p0 + np.column_stack([np.full(m, 0.2), np.full(m, -0.3), z_off])

    t1 = np.stack([p0, p1, p2], axis=1) @ R.T + _T_1000
    t2 = np.stack([p0, p1, pd], axis=1) @ R.T + _T_1000
    t2[:, 0] = t1[:, 0]
    t2[:, 1] = t1[:, 1]
    fa = np.broadcast_to(np.array([0, 1, 2], dtype=np.int64), (m, 3)).copy()
    fb = np.broadcast_to(np.array([0, 1, 3], dtype=np.int64), (m, 3)).copy()

    got_default = mesh_selfint._near_coplanar_shared(t1, t2, fa, fb)
    for chunk_sz in (1_024, 4_096, m + 50):
        monkeypatch.setattr(mesh_selfint, "_NEAR_COPLANAR_CHUNK", chunk_sz)
        got_other = mesh_selfint._near_coplanar_shared(t1, t2, fa, fb)
        assert np.array_equal(got_other, got_default), f"chunk mismatch for chunk_sz={chunk_sz}"

    # Well-separated triangles resolved 100% by Stage A -> 0 calls to _cross_dd, Stage B, or Fraction
    monkeypatch.setattr(mesh_selfint, "_NEAR_COPLANAR_CHUNK", 65_536)
    n_easy = 2_000
    e1 = np.broadcast_to(np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), (n_easy, 3, 3)).copy()
    e2 = e1 + np.array([0.0, 0.0, 5.0])
    ef_a = np.broadcast_to(np.array([0, 1, 2], dtype=np.int64), (n_easy, 3)).copy()
    ef_b = np.broadcast_to(np.array([3, 4, 5], dtype=np.int64), (n_easy, 3)).copy()

    dd_calls = {"cross_dd": 0, "stageb": 0, "exact": 0}
    orig_cross = mesh_selfint._cross_dd
    orig_sb = mesh_selfint._near_coplanar_tip_stage_b
    orig_ex = mesh_selfint._exact_tip_near_plane
    monkeypatch.setattr(
        mesh_selfint, "_cross_dd",
        lambda *a, **kw: (dd_calls.__setitem__("cross_dd", dd_calls["cross_dd"] + 1) or orig_cross(*a, **kw)),
    )
    monkeypatch.setattr(
        mesh_selfint, "_near_coplanar_tip_stage_b",
        lambda *a, **kw: (dd_calls.__setitem__("stageb", dd_calls["stageb"] + 1) or orig_sb(*a, **kw)),
    )
    monkeypatch.setattr(
        mesh_selfint, "_exact_tip_near_plane",
        lambda *a, **kw: (dd_calls.__setitem__("exact", dd_calls["exact"] + 1) or orig_ex(*a, **kw)),
    )
    got_easy = mesh_selfint._near_coplanar_shared(e1, e2, ef_a, ef_b)
    assert not got_easy.any()
    assert dd_calls == {"cross_dd": 0, "stageb": 0, "exact": 0}


# ===========================================================================
# 7. Real-Case Parity & Measured Speedup (real_lower & real_upper)
# ===========================================================================

def _resolve_demo_bundle_dir() -> Optional[Path]:
    env_dir = os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR")
    if env_dir:
        p = Path(env_dir)
        if (p / "real_lower" / "manifest.json").is_file() and (p / "real_upper" / "manifest.json").is_file():
            return p
    local = _REPO_ROOT / "outputs" / "demo_bundles"
    if (local / "real_lower" / "manifest.json").is_file() and (local / "real_upper" / "manifest.json").is_file():
        return local
    return None


def _prepare_real_case(key: str):
    slicer_mod = str(_REPO_ROOT / "slicer" / "ImplantVN")
    if slicer_mod not in sys.path:
        sys.path.insert(0, slicer_mod)
    from ImplantVNLib.logic import real_sample, reg_step
    from ivn import guide_pipeline as gp

    bundle = real_sample.get_real_bundle(key)
    jaw = "lower" if bundle.pathway == "mandible" else "upper"
    ref_up = (0.0, 0.0, 1.0 if jaw == "lower" else -1.0)
    idx = reg_step.auto_mesh_index(bundle)
    preset = reg_step.load_registration_preset()
    prop = reg_step.propose_auto_registration(bundle, idx, preset)
    pose = prop.transform_ios_to_cbct if prop.transform_ios_to_cbct is not None else prop.best_candidate
    mesh = bundle.meshes[idx]
    V = np.asarray(mesh.vertices_lps, dtype=np.float64) @ pose[:3, :3].T + pose[:3, 3]
    F = np.asarray(mesh.faces, dtype=np.int64)
    teeth, _, _ = reg_step.teeth_target_from_bundle(bundle, preset)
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
    sleeve = gp.research_sleeve_input(site, crest, gp.occlusal_level_h(V, site, prm), prm)
    return dict(
        key=key,
        jaw=jaw,
        ref_up=ref_up,
        V=V,
        F=F,
        teeth=teeth,
        plan=sleeve.plan,
        prm=prm,
    )


def _write_preview_preset(folder: Path) -> Path:
    import json
    from ivn import guide_pipeline as gp
    from ivn.guide_window import PRESET_PATH

    preset = json.loads(PRESET_PATH.read_text(encoding="utf-8"))
    preset["values"]["guide.offset_mm"].update(
        value=gp.PREVIEW_SPACING_MM,
        source="ImplantVN preview only: one voxel, not a BSR offset",
    )
    out = folder / "guide_preview_draft.json"
    out.write_text(json.dumps(preset, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return out


def _stage_b_noop(tri_u, *_args, **_kwargs):
    m = len(tri_u)
    return np.zeros(m, dtype=bool), np.zeros(m, dtype=bool)


@pytest.fixture
def _python_selfint_backend():
    # The Stage-B counters and exact fallback live in the Python narrow phase.
    # Keep this setting active when the test resets its counter patches.
    with pytest.MonkeyPatch.context() as backend:
        backend.setenv("IVN_USE_NATIVE_CPP", "0")
        yield


@pytest.mark.usefixtures("_python_selfint_backend")
def test_07_real_cases_selfint_and_guide_pipeline_parity(monkeypatch) -> None:
    """Real-case parity on real_lower & real_upper: closed IOS flat-cap parity in all runtimes + VTK guide builds."""
    bundle_dir = _resolve_demo_bundle_dir()
    if bundle_dir is None:
        pytest.skip("IMPLANTVN_DEMO_BUNDLE_DIR not available in this environment")
    monkeypatch.setenv("IMPLANTVN_DEMO_BUNDLE_DIR", str(bundle_dir))

    from ivn import guide_pipeline as gp, mesh_io
    from ivn.guide_window import load_guide_preset

    has_vtk = mesh_selfint.vtk_available()
    preset = load_guide_preset()
    shell_mm = float(preset.value("guide.thickness_mm")) + float(preset.value("guide.offset_mm"))

    for key in ("real_lower", "real_upper"):
        c = _prepare_real_case(key)
        plan = c["plan"]
        prm = c["prm"]

        # 1) Raw IOS mesh self_intersections(check_patch=True) parity (S2-5 vs Stage-B disabled)
        counts_ios = _install_counters(monkeypatch)
        t0 = time.perf_counter()
        h_dd, c_dd, p_dd = mesh_selfint.self_intersections(c["V"], c["F"], check_patch=True, return_pairs=True)
        dt_ios_dd = time.perf_counter() - t0
        assert counts_ios["exact"] < 50, f"{key} raw IOS fallback={counts_ios['exact']}"

        monkeypatch.setattr(mesh_selfint, "_near_coplanar_tip_stage_b", _stage_b_noop)
        h_ref, c_ref, p_ref = mesh_selfint.self_intersections(c["V"], c["F"], check_patch=True, return_pairs=True)
        assert (h_dd, c_dd) == (h_ref, c_ref), f"{key} raw IOS (hits,cops) mismatch"
        assert np.array_equal(p_dd, p_ref), f"{key} raw IOS pairs mismatch"

        # 2) Closed IOS scan (ios_close flat cap where the 1.53M real_lower pairs live!):
        #    works in BOTH .venv (pure NumPy) and PythonSlicer (VTK).
        monkeypatch.undo()
        monkeypatch.setenv("IMPLANTVN_DEMO_BUNDLE_DIR", str(bundle_dir))
        counts_cl = _install_counters(monkeypatch)
        up = gp.occlusal_axis(c["teeth"], c["jaw"])
        q_surf = gp.axis_point_at_surface(plan.platform_lps, plan.axis_lps, c["V"], prm)
        t0 = time.perf_counter()
        cl = gp.close_research_scan(
            lambda u: gp.site_from_pose(c["teeth"], prm, u, q_surf),
            up,
            c["V"],
            c["F"],
            shell_mm,
            prm,
        )
        dt_cl = time.perf_counter() - t0
        assert counts_cl["exact"] < 50, f"{key} close_research_scan fallback={counts_cl['exact']}"
        if key == "real_lower":
            assert counts_cl["stageb_rows"] > 1_000_000, f"expected >1M Stage-B rows, got {counts_cl['stageb_rows']}"

        # Direct self_intersections(closed_V, closed_F, query=cap_faces, check_patch=True, return_pairs=True):
        # full flat-cap query (~2000 tail faces) verifies < 50 fallbacks; 120-face cap slice verifies exact 0 delta vs Fraction.
        n_cl_f = len(cl.faces)
        cap_q = np.arange(max(0, n_cl_f - 2000), n_cl_f, dtype=np.int64)
        monkeypatch.undo()
        monkeypatch.setenv("IMPLANTVN_DEMO_BUNDLE_DIR", str(bundle_dir))
        counts_cap = _install_counters(monkeypatch)
        t0 = time.perf_counter()
        ch_dd, cc_dd, cp_dd = mesh_selfint.self_intersections(
            cl.vertices, cl.faces, query=cap_q, check_patch=True, return_pairs=True,
        )
        dt_cap_dd = time.perf_counter() - t0
        assert counts_cap["exact"] < 50, f"{key} closed IOS cap fallback={counts_cap['exact']}"

        cap_sub = np.arange(max(0, n_cl_f - 120), n_cl_f, dtype=np.int64)
        monkeypatch.undo()
        monkeypatch.setenv("IMPLANTVN_DEMO_BUNDLE_DIR", str(bundle_dir))
        counts_sub = _install_counters(monkeypatch)
        sh_dd, sc_dd, sp_dd = mesh_selfint.self_intersections(
            cl.vertices, cl.faces, query=cap_sub, check_patch=True, return_pairs=True,
        )
        assert counts_sub["exact"] < 50, f"{key} closed IOS cap-slice fallback={counts_sub['exact']}"
        monkeypatch.setattr(mesh_selfint, "_near_coplanar_tip_stage_b", _stage_b_noop)
        sh_ref, sc_ref, sp_ref = mesh_selfint.self_intersections(
            cl.vertices, cl.faces, query=cap_sub, check_patch=True, return_pairs=True,
        )
        assert (sh_dd, sc_dd) == (sh_ref, sc_ref), f"{key} closed IOS cap-slice (hits,cops) mismatch"
        assert np.array_equal(sp_dd, sp_ref), f"{key} closed IOS cap-slice pairs mismatch"
        print(
            f"\nREAL_CASES: {key} closed_ios vtk={has_vtk} ios_si={dt_ios_dd:.2f}s "
            f"close={dt_cl:.2f}s close_sb={counts_cl['stageb_rows']} close_ex={counts_cl['exact']} "
            f"cap_si={dt_cap_dd:.2f}s cap_sb={counts_cap['stageb_rows']} cap_ex={counts_cap['exact']} "
            f"cap_hits={ch_dd} cap_cops={cc_dd} slice_sb={counts_sub['stageb_rows']} slice_delta=0",
            flush=True,
        )

        # 3) Full VTK guide builds (0.38 mm Preview on real_lower & real_upper, plus 0.23 mm Package on real_upper).
        #    Gated on VTK availability because pure-Python marching_tets on coarse 0.38 mm fails thickness by 0.07 mm.
        if not has_vtk:
            continue

        monkeypatch.undo()
        monkeypatch.setenv("IMPLANTVN_DEMO_BUNDLE_DIR", str(bundle_dir))
        counts_p = _install_counters(monkeypatch)
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            preview_preset = _write_preview_preset(td_path)
            t0 = time.perf_counter()
            r_dd = gp.run_guide_from_pose(
                c["V"], c["F"],
                platform_lps=plan.platform_lps, axis_lps=plan.axis_lps,
                diameter_mm=plan.diameter_mm, length_mm=plan.length_mm,
                teeth_points_lps=c["teeth"], jaw=c["jaw"],
                output_dir=td_path / f"{key}_dd",
                spacing_mm=gp.PREVIEW_SPACING_MM,
                site_params=prm,
                guide_preset_path=preview_preset,
                reference_up_lps=c["ref_up"],
            )
            dt_dd = time.perf_counter() - t0
            v_dd, f_dd = mesh_io.load_mesh(r_dd.stl_path)
            gh_dd, gc_dd, gp_dd = mesh_selfint.self_intersections(v_dd, f_dd, check_patch=True, return_pairs=True)
            assert counts_p["exact"] < 50, f"{key} 0.38mm fallback={counts_p['exact']}"
            assert gh_dd == 0, f"{key} 0.38mm guide has self-intersections: {gh_dd}"

            # Parity check on exported 0.38 mm guide mesh self_intersections (S2-5 vs Stage-B disabled)
            monkeypatch.setattr(mesh_selfint, "_near_coplanar_tip_stage_b", _stage_b_noop)
            gh_ref, gc_ref, gp_ref = mesh_selfint.self_intersections(v_dd, f_dd, check_patch=True, return_pairs=True)
            assert (gh_dd, gc_dd) == (gh_ref, gc_ref), f"{key} 0.38mm guide selfint mismatch"
            assert np.array_equal(gp_dd, gp_ref), f"{key} 0.38mm guide selfint pairs mismatch"

            # Full pipeline baseline parity on real_upper 0.38 mm (103k tips ~10-15s baseline)
            dt_ref_str = "n/a"
            if key == "real_upper":
                t0 = time.perf_counter()
                r_ref = gp.run_guide_from_pose(
                    c["V"], c["F"],
                    platform_lps=plan.platform_lps, axis_lps=plan.axis_lps,
                    diameter_mm=plan.diameter_mm, length_mm=plan.length_mm,
                    teeth_points_lps=c["teeth"], jaw=c["jaw"],
                    output_dir=td_path / f"{key}_ref",
                    spacing_mm=gp.PREVIEW_SPACING_MM,
                    site_params=prm,
                    guide_preset_path=preview_preset,
                    reference_up_lps=c["ref_up"],
                )
                dt_ref = time.perf_counter() - t0
                dt_ref_str = f"{dt_ref:.2f}s"
                v_ref, f_ref = mesh_io.load_mesh(r_ref.stl_path)
                assert np.array_equal(v_dd, v_ref), f"{key} 0.38mm guide vertices mismatch"
                assert np.array_equal(f_dd, f_ref), f"{key} 0.38mm guide faces mismatch"

            print(
                f"\nREAL_CASES: {key} sp=0.38mm guide_dd={dt_dd:.2f}s guide_ref={dt_ref_str} "
                f"timings={r_dd.metadata.get('timings_s')} "
                f"stageb_rows={counts_p['stageb_rows']} exact_fallback={counts_p['exact']} "
                f"tris={len(f_dd)} hits={gh_dd} cops={gc_dd}",
                flush=True,
            )

        # 4) real_upper 0.23 mm Package with VTK: verify < 50 fallbacks & guide mesh selfint parity
        if key == "real_upper":
            monkeypatch.undo()
            monkeypatch.setenv("IMPLANTVN_DEMO_BUNDLE_DIR", str(bundle_dir))
            counts_23 = _install_counters(monkeypatch)
            with tempfile.TemporaryDirectory() as td_23:
                t0 = time.perf_counter()
                r_23 = gp.run_guide_from_pose(
                    c["V"], c["F"],
                    platform_lps=plan.platform_lps, axis_lps=plan.axis_lps,
                    diameter_mm=plan.diameter_mm, length_mm=plan.length_mm,
                    teeth_points_lps=c["teeth"], jaw=c["jaw"],
                    output_dir=Path(td_23) / key,
                    spacing_mm=0.23,
                    site_params=prm,
                    reference_up_lps=c["ref_up"],
                )
                dt_23 = time.perf_counter() - t0
                v_23, f_23 = mesh_io.load_mesh(r_23.stl_path)
                gh_23, gc_23, gp_23 = mesh_selfint.self_intersections(v_23, f_23, check_patch=True, return_pairs=True)
                assert counts_23["exact"] < 50, f"real_upper 0.23mm fallback={counts_23['exact']}"
                assert gh_23 == 0, f"real_upper 0.23mm guide has self-intersections: {gh_23}"

                monkeypatch.setattr(mesh_selfint, "_near_coplanar_tip_stage_b", _stage_b_noop)
                gh_23r, gc_23r, gp_23r = mesh_selfint.self_intersections(
                    v_23, f_23, check_patch=True, return_pairs=True,
                )
                assert (gh_23, gc_23) == (gh_23r, gc_23r)
                assert np.array_equal(gp_23, gp_23r)
                print(
                    f"\nREAL_CASES: real_upper sp=0.23mm guide_dd={dt_23:.2f}s "
                    f"timings={r_23.metadata.get('timings_s')} "
                    f"stageb_rows={counts_23['stageb_rows']} exact_fallback={counts_23['exact']} "
                    f"tris={len(f_23)} hits={gh_23} cops={gc_23}",
                    flush=True,
                )


# ===========================================================================
# 8. Python 3.9 AST Cleanliness on Owned Files
# ===========================================================================

def test_08_py39_ast_clean_on_owned_files() -> None:
    """Both S2-5 owned files parse cleanly under Python 3.9 AST and use future annotations."""
    for rel in ("ivn/mesh_selfint.py", "tests/test_s2_5_mesh_selfint_near_coplanar_dd.py"):
        src = (_REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "from __future__ import annotations" in src
        ast.parse(src, filename=rel, feature_version=(3, 9))
