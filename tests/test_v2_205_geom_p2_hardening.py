"""Wave 25 Slice 8 (#205 GEOM-P2-HARDENING-BATCH) regression tests.

Covers:
1. #194 P3-1: Near-coplanar drop-axis tie-break parity in ``ivn.mesh_selfint._coplanar_overlap``
   (Opus exact ``X, Y`` hex reproducer, Tier-B ``_cross_dd`` near-tie resolution, module-global
   ``_exact_coplanar_overlap_pair`` dispatch, and zero extra ``_cross_dd`` / ``Fraction`` calls
   on the ``:1548`` ``exact_coplanar_rows=True`` path for 45-deg bevel meshes).
2. #192 P2-2: A1 leaf AABB pad widening in ``ivn.print_model._single_component_min_wall_thickness``
   (flat-base grazing fixture with ``m > 128`` verified against brute-force Moller-Trumbore,
   plus A2 default ``pad=1e-9`` isolation).
3. Python 3.9 AST cleanliness across all three touched files.
"""
from __future__ import annotations

import ast
import inspect
from pathlib import Path
from typing import Tuple

import numpy as np
import pytest

from ivn import mesh_selfint
from ivn import print_model as pm

_REPO_ROOT = Path(__file__).resolve().parents[1]


# ===========================================================================
# Helpers
# ===========================================================================

def _make_subdivided_box(
    lx: float, ly: float, lz: float, *, nx: int = 3, ny: int = 3, nz: int = 3
) -> Tuple[np.ndarray, np.ndarray]:
    """Build a closed, outward-oriented subdivided box in [0, lx] x [0, ly] x [0, lz]."""
    verts = []
    vmap = {}

    def vid(ix: int, iy: int, iz: int) -> int:
        key = (ix, iy, iz)
        idx = vmap.get(key)
        if idx is None:
            idx = len(verts)
            vmap[key] = idx
            verts.append((lx * ix / nx, ly * iy / ny, lz * iz / nz))
        return idx

    faces = []
    # Bottom (z=0, normal -Z) and Top (z=nz, normal +Z)
    for ix in range(nx):
        for iy in range(ny):
            a, b, c, d = vid(ix, iy, 0), vid(ix + 1, iy, 0), vid(ix + 1, iy + 1, 0), vid(ix, iy + 1, 0)
            faces.append((a, c, b))
            faces.append((a, d, c))
            a, b, c, d = vid(ix, iy, nz), vid(ix + 1, iy, nz), vid(ix + 1, iy + 1, nz), vid(ix, iy + 1, nz)
            faces.append((a, b, c))
            faces.append((a, c, d))
    # Front (y=0, normal -Y) and Back (y=ny, normal +Y)
    for ix in range(nx):
        for iz in range(nz):
            a, b, c, d = vid(ix, 0, iz), vid(ix + 1, 0, iz), vid(ix + 1, 0, iz + 1), vid(ix, 0, iz + 1)
            faces.append((a, b, c))
            faces.append((a, c, d))
            a, b, c, d = vid(ix, ny, iz), vid(ix + 1, ny, iz), vid(ix + 1, ny, iz + 1), vid(ix, ny, iz + 1)
            faces.append((a, c, b))
            faces.append((a, d, c))
    # Left (x=0, normal -X) and Right (x=nx, normal +X)
    for iy in range(ny):
        for iz in range(nz):
            a, b, c, d = vid(0, iy, iz), vid(0, iy + 1, iz), vid(0, iy + 1, iz + 1), vid(0, iy, iz + 1)
            faces.append((a, c, b))
            faces.append((a, d, c))
            a, b, c, d = vid(nx, iy, iz), vid(nx, iy + 1, iz), vid(nx, iy + 1, iz + 1), vid(nx, iy, iz + 1)
            faces.append((a, b, c))
            faces.append((a, c, d))

    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def _brute_force_a1_ray_min_thickness(
    v_rel: np.ndarray,
    faces: np.ndarray,
    face_normals: np.ndarray,
    cross_2a: np.ndarray,
) -> float:
    """In-test brute-force Moller-Trumbore reference for A1 ray-cast minimum wall thickness."""
    v0 = v_rel[faces[:, 0]]
    v1 = v_rel[faces[:, 1]]
    v2 = v_rel[faces[:, 2]]
    centroids = (v0 + v1 + v2) * (1.0 / 3.0)
    m = len(faces)
    e1 = v1 - v0
    e2 = v2 - v0

    v_norms = pm._vertex_area_normals(v_rel, faces, cross_2a)
    valid_v = np.flatnonzero(np.linalg.norm(v_norms, axis=1) > 0.5)
    ro = np.vstack([centroids, v_rel[valid_v]])
    rn = np.vstack([face_normals, v_norms[valid_v]])
    rd = -rn
    rskip = np.concatenate([np.arange(m, dtype=np.int64), -(valid_v + 1)])

    n_rays = len(ro)
    ray_local = np.repeat(np.arange(n_rays, dtype=np.int64), m)
    tri_ord = np.tile(np.arange(m, dtype=np.int64), n_rays)

    skip_r = rskip[ray_local]
    is_face_ray = skip_r >= 0
    tri_v = faces[tri_ord]
    src_v = faces[np.where(is_face_ray, skip_r, 0)]
    shares_face_v = np.any(tri_v[:, :, None] == src_v[:, None, :], axis=(1, 2))
    v_id = -skip_r - 1
    not_self = np.where(is_face_ray, ~shares_face_v, np.all(tri_v != v_id[:, None], axis=1))
    ray_local = ray_local[not_self]
    tri_ord = tri_ord[not_self]

    d_p = rd[ray_local]
    o_p = ro[ray_local]
    v0_p = v0[tri_ord]
    e1_p = e1[tri_ord]
    e2_p = e2[tri_ord]

    pvec = np.cross(d_p, e2_p)
    det = np.einsum("ij,ij->i", e1_p, pvec)
    non_par = np.abs(det) > 1e-15
    ray_local = ray_local[non_par]
    tri_ord = tri_ord[non_par]
    d_p = d_p[non_par]
    o_p = o_p[non_par]
    v0_p = v0_p[non_par]
    e1_p = e1_p[non_par]
    e2_p = e2_p[non_par]
    pvec = pvec[non_par]
    inv_det = 1.0 / det[non_par]

    tvec = o_p - v0_p
    u = np.einsum("ij,ij->i", tvec, pvec) * inv_det
    in_u = (u >= -pm._BARY_EPS) & (u <= 1.0 + pm._BARY_EPS)
    ray_local = ray_local[in_u]
    tri_ord = tri_ord[in_u]
    d_p = d_p[in_u]
    e1_p = e1_p[in_u]
    e2_p = e2_p[in_u]
    tvec = tvec[in_u]
    inv_det = inv_det[in_u]
    u = u[in_u]

    qvec = np.cross(tvec, e1_p)
    v_bary = np.einsum("ij,ij->i", d_p, qvec) * inv_det
    in_v = (v_bary >= -pm._BARY_EPS) & (u + v_bary <= 1.0 + pm._BARY_EPS)
    ray_local = ray_local[in_v]
    tri_ord = tri_ord[in_v]
    e2_p = e2_p[in_v]
    qvec = qvec[in_v]
    inv_det = inv_det[in_v]

    t_hit = np.einsum("ij,ij->i", e2_p, qvec) * inv_det
    valid_t = np.isfinite(t_hit) & (t_hit > pm._RAY_HIT_EPS_MM)
    ray_local = ray_local[valid_t]
    tri_ord = tri_ord[valid_t]
    t_hit = t_hit[valid_t]

    best_t = np.full(n_rays, np.inf, dtype=np.float64)
    np.minimum.at(best_t, ray_local, t_hit)
    is_first = t_hit <= best_t[ray_local] * (1.0 + 1e-12) + 1e-12
    first_rl = ray_local[is_first]
    first_tri = tri_ord[is_first]
    first_t = t_hit[is_first]
    ndot = np.einsum("ij,ij->i", rn[first_rl], face_normals[first_tri])
    opp = ndot < pm._OPPOSING_WALL_DOT_MAX
    return float(first_t[opp].min())


# ===========================================================================
# 1. #194 P3-1: Opus Exact X, Y Hex Reproducer & Tier-B Drop-Axis Parity
# ===========================================================================

def test_p3_1_opus_exact_hex_reproducer_matches_exact_oracle(monkeypatch: pytest.MonkeyPatch) -> None:
    """Opus's exact X, Y hex pair (exact |n_y| == |n_z|, float drop=2) must return False == oracle."""
    X = np.array(
        [
            [
                float.fromhex("0x1.e00000003f0fbp+19"),
                -float.fromhex("0x1.00000005e978cp+16"),
                float.fromhex("0x1.7ffffffe85a1dp+18"),
            ],
            [float.fromhex("0x1.8p+20"), float.fromhex("0x1p+19"), 0.0],
            [float.fromhex("0x1.8p+20"), float.fromhex("0x1p+17"), float.fromhex("0x1.8p+18")],
        ],
        dtype=np.float64,
    )
    Y = np.array(
        [
            [-393216.0, -393216.0, 262144.0],
            [2359296.0, 262144.0, 524288.0],
            [393216.0, -393216.0, 524288.0],
        ],
        dtype=np.float64,
    )

    orig_cop = mesh_selfint._exact_coplanar_overlap_pair
    exact_ans = orig_cop(X, Y)
    assert exact_ans is False

    # Verify module-global dispatch (Opus 205-2) and exact fallback routing on exact tie.
    calls = {"cop": 0}

    def count_cop(a: np.ndarray, b: np.ndarray) -> bool:
        calls["cop"] += 1
        return orig_cop(a, b)

    monkeypatch.setattr(mesh_selfint, "_exact_coplanar_overlap_pair", count_cop)

    fast_ans = mesh_selfint._coplanar_overlap(X[None], Y[None])
    assert fast_ans.shape == (1,)
    assert bool(fast_ans[0]) is False
    assert bool(fast_ans[0]) == exact_ans
    assert calls["cop"] == 1


def test_p3_1_tier_b_resolves_near_ties_without_fraction_and_matches_oracle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Near-tie normals (strictly separated at 1e-17..1e-22, inside float64 n_bnd) resolve in Tier B."""
    rng = np.random.default_rng(20501)
    n_rows = 60
    t1 = np.empty((n_rows, 3, 3), dtype=np.float64)
    t2 = np.empty((n_rows, 3, 3), dtype=np.float64)

    # Construct triangles with |n_y| and |n_z| differing by ~5e-16..3e-15 (strictly inside Stage-A
    # float64 separation margin 2*n_bnd ~= 7.1e-15, yet strictly separated in double-double _cross_dd).
    # Base u = (0, 1, -1), v = (1, 0, 0) -> n = u x v = (0, -1, -1).
    # With a0 = (0, 0, 0), adding delta = +/- k * 2^-51 (~4.44e-16) is exact in float64 at magnitude 1.
    for i in range(n_rows):
        delta = (1.0 if (i % 2 == 0) else -1.0) * ((i % 7) + 1) * (2.0 ** -51)
        a0 = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        u = np.array([0.0, 1.0, -(1.0 + delta)], dtype=np.float64)
        v = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        t1[i] = np.array([a0, a0 + u, a0 + v], dtype=np.float64)
        # Near-coplanar partner slightly offset off plane so drop axis matters.
        off_z = float(rng.uniform(-1e-6, 1e-6))
        t2[i] = np.array(
            [
                a0 + np.array([0.2, 0.2, -0.2 + off_z]),
                a0 + np.array([0.9, 0.1, -0.1 - off_z]),
                a0 + np.array([0.3, 0.8, -0.8 + off_z]),
            ],
            dtype=np.float64,
        )

    orig_cop = mesh_selfint._exact_coplanar_overlap_pair
    orig_cross_dd = mesh_selfint._cross_dd
    counts = {"cop": 0, "cross_dd": 0}

    def count_cop(a: np.ndarray, b: np.ndarray) -> bool:
        counts["cop"] += 1
        return orig_cop(a, b)

    def count_cross_dd(a: np.ndarray, b: np.ndarray, c: np.ndarray):
        counts["cross_dd"] += 1
        return orig_cross_dd(a, b, c)

    monkeypatch.setattr(mesh_selfint, "_exact_coplanar_overlap_pair", count_cop)
    monkeypatch.setattr(mesh_selfint, "_cross_dd", count_cross_dd)

    got = mesh_selfint._coplanar_overlap(t1, t2)
    expected = np.array([orig_cop(t1[i], t2[i]) for i in range(n_rows)], dtype=bool)
    np.testing.assert_array_equal(got, expected)
    assert counts["cross_dd"] == 1
    assert counts["cop"] == 0


def test_p3_1_exact_coplanar_path_1548_zero_extra_cross_dd_or_fraction_on_45_deg_bevel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Opus 205-3 (3): :1548 (exact_coplanar_rows=True) gets 0 _cross_dd and 0 Fraction calls on 45-deg bevels."""
    # Build a 45-deg bevel mesh: multiple coplanar grids on planes with exact normal ties
    # (1, 1, 0), (1, 0, 1), (0, 1, 1), and (1, 1, 1), including both non-overlapping shared-edge
    # neighbors and genuinely overlapping coplanar patches on the same bevel planes.
    verts = []
    faces = []

    def add_bevel_grid(origin, e1, e2, nx: int, ny: int) -> None:
        base = len(verts)
        for ix in range(nx + 1):
            for iy in range(ny + 1):
                p = origin + ix * e1 + iy * e2
                verts.append(p)
        for ix in range(nx):
            for iy in range(ny):
                i00 = base + ix * (ny + 1) + iy
                i10 = base + (ix + 1) * (ny + 1) + iy
                i11 = base + (ix + 1) * (ny + 1) + (iy + 1)
                i01 = base + ix * (ny + 1) + (iy + 1)
                faces.append((i00, i10, i11))
                faces.append((i00, i11, i01))

    # Plane x + y = 0 -> normal (1, 1, 0): exact |n_x| == |n_y|
    add_bevel_grid(np.array([0.0, 0.0, 0.0]), np.array([1.0, -1.0, 0.0]), np.array([0.0, 0.0, 1.0]), 5, 5)
    # Overlapping coplanar patch on same x + y = 0 plane (shifted by 0.5 in-plane)
    add_bevel_grid(np.array([0.5, -0.5, 0.5]), np.array([1.0, -1.0, 0.0]), np.array([0.0, 0.0, 1.0]), 2, 2)
    # Plane x + y + z = 10 -> normal (1, 1, 1): exact |n_x| == |n_y| == |n_z|
    add_bevel_grid(np.array([10.0, 0.0, 0.0]), np.array([-1.0, 1.0, 0.0]), np.array([-1.0, 0.0, 1.0]), 4, 4)
    # Overlapping coplanar patch on same x + y + z = 10 plane
    add_bevel_grid(np.array([9.0, 0.5, 0.5]), np.array([-1.0, 1.0, 0.0]), np.array([-1.0, 0.0, 1.0]), 2, 2)

    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)

    orig_cross_dd = mesh_selfint._cross_dd
    orig_cop = mesh_selfint._exact_coplanar_overlap_pair
    orig_coplanar_overlap = mesh_selfint._coplanar_overlap
    counts = {"cross_dd_in_1548": 0, "cop_in_1548": 0, "rows_1548": 0, "in_1548": False}

    def spy_cross_dd(a: np.ndarray, b: np.ndarray, c: np.ndarray):
        if counts["in_1548"]:
            counts["cross_dd_in_1548"] += 1
        return orig_cross_dd(a, b, c)

    def spy_cop(a: np.ndarray, b: np.ndarray) -> bool:
        if counts["in_1548"]:
            counts["cop_in_1548"] += 1
        return orig_cop(a, b)

    def spy_coplanar_overlap(a: np.ndarray, b: np.ndarray, *, exact_coplanar_rows: bool = False) -> np.ndarray:
        if exact_coplanar_rows:
            counts["rows_1548"] += len(a)
            counts["in_1548"] = True
            try:
                return orig_coplanar_overlap(a, b, exact_coplanar_rows=True)
            finally:
                counts["in_1548"] = False
        return orig_coplanar_overlap(a, b, exact_coplanar_rows=False)

    monkeypatch.setattr(mesh_selfint, "_cross_dd", spy_cross_dd)
    monkeypatch.setattr(mesh_selfint, "_exact_coplanar_overlap_pair", spy_cop)
    monkeypatch.setattr(mesh_selfint, "_coplanar_overlap", spy_coplanar_overlap)

    hits, cops = mesh_selfint.self_intersections(v, f, check_patch=True)
    assert cops > 50  # confirms many exact coplanar 45-deg bevel pairs reached :1548
    assert counts["rows_1548"] == cops
    assert hits > 0  # overlapping coplanar bevel patches detected
    assert counts["cross_dd_in_1548"] == 0, f"unexpected _cross_dd on :1548: {counts['cross_dd_in_1548']}"
    assert counts["cop_in_1548"] == 0, f"unexpected Fraction fallback on :1548: {counts['cop_in_1548']}"


# ===========================================================================
# 2. #192 P2-2: A1 Flat-Base Grazing Fixture (m > 128) & A2 Pad Isolation
# ===========================================================================

def test_p2_2_a1_flat_base_grazing_m_gt_128_matches_brute_force() -> None:
    """A1 grazing hit 5e-9 mm outside a 20 mm flat-base edge (m > 128) must match brute-force MT.

    On unmodified main @ ff86e5dd (pad=1e-9), the flat-base leaf had leaf_min[0] == -1e-9 > -5e-9,
    causing A1 to miss the t=2.0 grazing hit and erroneously return t=5.0 from the filler box.
    """
    verts = [
        # 20 mm x 20 mm flat base at z=0, x in [0, 20], y in [8, 28], outward normal -Z
        [0.0, 8.0, 0.0],     # 0
        [0.0, 28.0, 0.0],    # 1
        [20.0, 28.0, 0.0],   # 2
        [20.0, 8.0, 0.0],    # 3
        # Small horizontal top triangle at z=2.0 with centroid at (-5e-9, 10.0, 2.0), normal +Z
        # Inward ray (-Z) grazes 5e-9 mm outside x=0 edge of base tri 0:
        # barycentric v = -5e-9 / 20 = -2.5e-10 >= -_BARY_EPS (-1e-9) -> brute-force hits at t=2.0!
        [-11e-9, 9.9, 2.0],  # 4
        [-2e-9, 9.9, 2.0],   # 5
        [-2e-9, 10.2, 2.0],  # 6
        # Short surface bridge outside the ray path (detour ~3.06 <= 3*2.0) so opposing_sheet skips it
        [-0.5, 9.5, 1.0],    # 7
        [-0.5, 8.0, 0.0],    # 8
    ]
    faces = [
        [0, 1, 2],  # base tri 0 (x >= 0)
        [0, 2, 3],  # base tri 1 (x >= 0)
        [4, 5, 6],  # top grazing tri (centroid x = -5e-9 < 0)
        [4, 7, 5],  # bridge 1 (x < 0)
        [0, 7, 8],  # bridge 2 (centroid x < 0)
    ]

    # Pad with 126 far-away negative-x filler triangles -> 129 faces with centroid_x < 0
    for i in range(126):
        bx = -60.0 + 0.1 * i
        bv = len(verts)
        verts.extend([[bx, 0.0, 0.0], [bx + 0.01, 0.0, 0.0], [bx, 0.01, 0.0]])
        faces.append([bv, bv + 1, bv + 2])

    # Pad with a closed 10x10x5 box at x in [100, 110] (108 faces, thickness=5.0) + 19 right fillers
    # -> 129 faces with x >= 0, total m = 258 > 128 so base tri 0 sits in a leaf with x_min == 0.0.
    vb, fb = _make_subdivided_box(10.0, 10.0, 5.0, nx=3, ny=3, nz=3)
    vb = vb + np.array([100.0, 0.0, 0.0], dtype=np.float64)
    off = len(verts)
    verts.extend(vb.tolist())
    faces.extend((fb + off).tolist())
    for i in range(19):
        bx = 120.0 + 0.1 * i
        bv = len(verts)
        verts.extend([[bx, 0.0, 0.0], [bx + 0.01, 0.0, 0.0], [bx, 0.01, 0.0]])
        faces.append([bv, bv + 1, bv + 2])

    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    assert len(f) == 258 and len(f) > 128

    v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    cross_2a = np.cross(v1 - v0, v2 - v0)
    fn = cross_2a / np.linalg.norm(cross_2a, axis=1)[:, None]

    # Confirm the fixture actually triggers the old pad=1e-9 blind spot:
    tri_min = np.minimum(np.minimum(v0, v1), v2)
    tri_max = np.maximum(np.maximum(v0, v1), v2)
    centroids = (v0 + v1 + v2) * (1.0 / 3.0)
    order_old, bounds_old, lmin_old, _ = pm._build_leaf_clusters(
        tri_min, tri_max, centroids, leaf_size=64, pad=1e-9
    )
    pos0 = int(np.flatnonzero(order_old == 0)[0])
    leaf0 = next(li for li, (lo, hi) in enumerate(bounds_old) if lo <= pos0 < hi)
    assert lmin_old[leaf0, 0] == pytest.approx(-1e-9, abs=1e-18)
    assert -5e-9 < lmin_old[leaf0, 0]  # ray at x=-5e-9 is strictly outside the old 1e-9 leaf AABB

    t_bf = _brute_force_a1_ray_min_thickness(v, f, fn, cross_2a)
    t_a1 = pm._single_component_min_wall_thickness(v, f, fn, cross_2a)
    assert t_bf == pytest.approx(2.0, abs=1e-12)
    assert t_a1 == t_bf


def test_p2_2_build_leaf_clusters_default_pad_preserved_for_a2_isolation() -> None:
    """_build_leaf_clusters default pad must stay 1e-9 so A2 (:2482) is bitwise untouched."""
    sig = inspect.signature(pm._build_leaf_clusters)
    assert sig.parameters["pad"].default == 1e-9


# ===========================================================================
# 3. Python 3.9 AST Hygiene on All 3 Touched Files
# ===========================================================================

def test_py39_ast_clean_on_all_three_touched_files() -> None:
    """All three #205 files parse cleanly under Python 3.9 AST and use future annotations."""
    for rel in (
        "ivn/print_model.py",
        "ivn/mesh_selfint.py",
        "tests/test_v2_205_geom_p2_hardening.py",
    ):
        src = (_REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "from __future__ import annotations" in src
        ast.parse(src, filename=rel, feature_version=(3, 9))
