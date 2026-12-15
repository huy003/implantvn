"""V2-49 differential-geometry & SE(3)-invariance verification in CBCT_LPS (mm).

Covers AUDIT-V207R P2 (R-12-02, folded isometric geodesic accuracy & intrinsic
edge monotonicity) and P3 (R-17-07, absolute SE(3) translation/rotation
invariance of waxup_opposites / _opposite_pairs). RESEARCH ONLY.
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy.sparse.csgraph import dijkstra
from scipy.spatial.transform import Rotation

from ivn import crown_bottom as cb
from ivn import margin_line as ml
from ivn.frames import apply, assert_rigid
from tests.crown_bottom_meshes import stagger_cyl

AXES_6 = (
    np.array([1.0, 0.0, 0.0]),
    np.array([-1.0, 0.0, 0.0]),
    np.array([0.0, 1.0, 0.0]),
    np.array([0.0, -1.0, 0.0]),
    np.array([0.0, 0.0, 1.0]),
    np.array([0.0, 0.0, -1.0]),
)


def _rigid_se3(rng: np.random.Generator, translation_mm: float) -> tuple[np.ndarray, np.ndarray]:
    rot = Rotation.random(random_state=int(rng.integers(1 << 30))).as_matrix()
    direction = rng.normal(size=3)
    direction /= np.linalg.norm(direction)
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot
    mat[:3, 3] = direction * float(translation_mm)
    assert_rigid(mat)
    inv = np.linalg.inv(mat)
    assert_rigid(inv)
    return mat, inv


def _planar_ellipse_on_axis(n: int, axis: np.ndarray, rx: float = 2.2, ry: float = 3.1) -> np.ndarray:
    helper = np.array([0.0, 1.0, 0.0]) if abs(float(axis[0])) > 0.5 else np.array([1.0, 0.0, 0.0])
    u = helper - axis * float(helper @ axis)
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    theta = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    return rx * np.cos(theta)[:, None] * u + ry * np.sin(theta)[:, None] * v


def _make_folded_isometric_grid(
    nx: int,
    ny: int,
    h_mm: float,
    fold_row: int,
    fold_angle_deg: float,
    jitter_seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a 2D planar triangle grid and fold it isometrically along ``fold_row``."""
    jj, ii = np.mgrid[:ny, :nx]
    x = ii.astype(np.float64) * h_mm
    y = jj.astype(np.float64) * h_mm
    if jitter_seed is not None:
        rng = np.random.default_rng(jitter_seed)
        jx = rng.uniform(-0.22 * h_mm, 0.22 * h_mm, x.shape)
        jy = rng.uniform(-0.22 * h_mm, 0.22 * h_mm, y.shape)
        jy[fold_row, :] = 0.0
        x = x + jx
        y = y + jy
    v2d = np.column_stack((x.ravel(), y.ravel()))
    v3d = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size, dtype=np.float64)))
    y_hinge = float(fold_row) * h_mm
    ang = np.deg2rad(float(fold_angle_deg))
    above = v2d[:, 1] > y_hinge
    dy = v2d[above, 1] - y_hinge
    v3d[above, 1] = y_hinge + dy * np.cos(ang)
    v3d[above, 2] = dy * np.sin(ang)
    faces = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            a = nx * j + i
            faces.extend(((a, a + 1, a + nx + 1), (a, a + nx + 1, a + nx)))
    return v2d, v3d, np.asarray(faces, dtype=np.int64)


def _exact_planar_loop_distance(v2d: np.ndarray, loop: np.ndarray) -> np.ndarray:
    pts = v2d[loop]
    nxt = np.roll(pts, -1, axis=0)
    out = np.full(len(v2d), np.inf, dtype=np.float64)
    for a, b in zip(pts, nxt):
        ab = b - a
        t = np.clip((v2d - a) @ ab / float(ab @ ab), 0.0, 1.0)
        out = np.minimum(out, np.linalg.norm(v2d - (a + t[:, None] * ab), axis=1))
    return out


def _legacy_ks_with_3d_floor(
    v: np.ndarray, f: np.ndarray, loop: np.ndarray, cutoff_mm: float
) -> np.ndarray:
    """Reference V2-07 iterative _ks_updates bounded only by 3D _euclid_to_margin."""
    graph, _ = cb._edge_graph(v, f)
    d = np.asarray(
        dijkstra(graph, directed=False, indices=loop, min_only=True, limit=cutoff_mm * 1.5),
        dtype=np.float64,
    )
    margin_next = np.full(len(v), -1, dtype=np.int64)
    margin_next[loop] = np.roll(loop, -1)
    floor_3d = np.minimum(cb._euclid_to_margin(v, v[loop], cutoff_mm), cutoff_mm)
    changed = np.isfinite(d)
    for _ in range(cb._KS_MAX_ITERS):
        tri_mask = changed[f].any(axis=1)
        cand = cb._ks_updates(v, f, d, tri_mask, margin_next, floor_3d)
        better = cand < d - cb._KS_TOL
        better[loop] = False
        if not np.any(better):
            break
        d = np.where(better, cand, d)
        changed = better
    return np.where(d > cutoff_mm, np.inf, d)


def _assert_edge_monotone(v: np.ndarray, f: np.ndarray, w: np.ndarray, tol: float = 1e-11) -> None:
    _, edges = cb._edge_graph(v, f)
    u0, u1 = edges[:, 0], edges[:, 1]
    both_fin = np.isfinite(w[u0]) & np.isfinite(w[u1])
    if np.any(both_fin):
        elen = np.linalg.norm(v[u0[both_fin]] - v[u1[both_fin]], axis=1)
        diff = np.abs(w[u0[both_fin]] - w[u1[both_fin]])
        assert float(np.max(diff - elen)) <= tol


# --------------------------------------------------------------------------------------------------
# 1. AUDIT-V207R P2 (R-12-02): Folded isometric mesh (60°, 90°, 120°, 150°, 178° at h=1.0, 0.5, 0.25)
# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("h_mm,scale", [(1.0, 1), (0.5, 2), (0.25, 4)])
@pytest.mark.parametrize("fold_angle_deg", [60.0, 90.0, 120.0, 150.0, 178.0])
def test_folded_isometric_mesh_zero_deficit_and_edge_monotone(h_mm: float, scale: int, fold_angle_deg: float):
    nx = 8 * scale + 1
    ny = 8 * scale + 1
    i0, i1 = 1 * scale, 7 * scale
    j0, j1 = 1 * scale, 7 * scale
    loop = np.asarray(
        [nx * j0 + i for i in range(i0, i1)]
        + [nx * j + i1 for j in range(j0, j1)]
        + [nx * j1 + i for i in range(i1, i0, -1)]
        + [nx * j + i0 for j in range(j1, j0, -1)],
        dtype=np.int64,
    )
    rng = np.random.default_rng(int(round(fold_angle_deg * 100 + scale)))
    pose, _ = _rigid_se3(rng, 25.0)
    hinge_rows = (2 * scale, 4 * scale, 6 * scale)
    for fold_row in hinge_rows:
        for jitter_seed in (None, 1):
            v2d, v3d, faces = _make_folded_isometric_grid(nx, ny, h_mm, fold_row, fold_angle_deg, jitter_seed)
            v3d_posed = apply(pose, v3d)
            exact = _exact_planar_loop_distance(v2d, loop)
            w = cb.geodesic_from_margin(v3d_posed, faces, loop, cutoff_mm=20.0, method="dijkstra_ks")
            assert np.isfinite(w).all()
            max_deficit = float(np.max(exact - w))
            max_abs_err = float(np.max(np.abs(w - exact)))
            assert max_deficit <= 1e-12, f"h={h_mm}, ang={fold_angle_deg}: deficit={max_deficit}"
            assert max_abs_err <= 1e-12, f"h={h_mm}, ang={fold_angle_deg}: abs_err={max_abs_err}"
            _assert_edge_monotone(v3d_posed, faces, w)


def test_folded_isometric_before_vs_after_deficit_comparison():
    """Verify legacy KS+3D floor exhibits ~0.26–0.33 mm deficit at h=1 while V2-49 eliminates it."""
    before_deficits = {}
    after_deficits = {}
    for h_mm, scale in ((1.0, 1), (0.5, 2), (0.25, 4)):
        nx = 8 * scale + 1
        ny = 8 * scale + 1
        i0, i1 = 1 * scale, 7 * scale
        j0, j1 = 1 * scale, 7 * scale
        loop = np.asarray(
            [nx * j0 + i for i in range(i0, i1)]
            + [nx * j + i1 for j in range(j0, j1)]
            + [nx * j1 + i for i in range(i1, i0, -1)]
            + [nx * j + i0 for j in range(j1, j0, -1)],
            dtype=np.int64,
        )
        b_max = 0.0
        a_max = 0.0
        for ang in (60.0, 90.0, 120.0, 150.0, 178.0):
            for fold_row in (2 * scale, 4 * scale):
                for jseed in (None, 0):
                    v2d, v3d, faces = _make_folded_isometric_grid(nx, ny, h_mm, fold_row, ang, jseed)
                    exact = _exact_planar_loop_distance(v2d, loop)
                    w_old = _legacy_ks_with_3d_floor(v3d, faces, loop, 20.0)
                    w_new = cb.geodesic_from_margin(v3d, faces, loop, cutoff_mm=20.0, method="dijkstra_ks")
                    b_max = max(b_max, float(np.max(exact - w_old)))
                    a_max = max(a_max, float(np.max(exact - w_new)))
        before_deficits[h_mm] = b_max
        after_deficits[h_mm] = a_max

    assert before_deficits[1.0] > 0.25
    assert before_deficits[0.5] > 0.12
    assert before_deficits[0.25] > 0.06
    for h_mm in (1.0, 0.5, 0.25):
        assert after_deficits[h_mm] <= 1e-13


def test_folded_concave_l_loop_multi_hinge_and_loop_permutations():
    """Non-convex L-loop folded across two accordion hinges (+150° and -175°) under loop permutations."""
    nx, ny = 9, 9
    v2d, _, faces = _make_folded_isometric_grid(nx, ny, 1.0, 3, 0.0)
    # Non-convex L-shaped margin loop on the 9x9 grid
    coords_l = [
        (1, 1), (2, 1), (3, 1), (4, 1), (5, 1), (6, 1),
        (6, 2), (6, 3),
        (5, 3), (4, 3), (3, 3),
        (3, 4), (3, 5), (3, 6),
        (2, 6), (1, 6),
        (1, 5), (1, 4), (1, 3), (1, 2),
    ]
    loop = np.asarray([nx * y + x for x, y in coords_l], dtype=np.int64)
    # Two sharp accordion folds at y = 2 (150°) and y = 4 (-175°)
    v3d = np.column_stack((v2d[:, 0], v2d[:, 1], np.zeros(len(v2d), dtype=np.float64)))
    for y_h, deg in ((2.0, 150.0), (4.0, -165.0)):
        ang = np.deg2rad(deg)
        c, s = np.cos(ang), np.sin(ang)
        m = v2d[:, 1] > y_h
        dy = v3d[m, 1] - v3d[int(round(y_h)) * nx, 1]
        dz = v3d[m, 2] - v3d[int(round(y_h)) * nx, 2]
        y0 = v3d[int(round(y_h)) * nx, 1]
        z0 = v3d[int(round(y_h)) * nx, 2]
        v3d[m, 1] = y0 + c * dy - s * dz
        v3d[m, 2] = z0 + s * dy + c * dz

    exact = _exact_planar_loop_distance(v2d, loop)
    for variant in (loop, np.roll(loop, 5), loop[::-1], np.repeat(loop, 2)):
        w = cb.geodesic_from_margin(v3d, faces, variant, cutoff_mm=15.0, method="dijkstra_ks")
        assert float(np.max(exact - w)) <= 1e-12
        assert float(np.max(np.abs(w - exact))) <= 1e-12
        _assert_edge_monotone(v3d, faces, w)


# --------------------------------------------------------------------------------------------------
# 2. Smooth curved surfaces (cylinders R=1.5–3.0 mm) & overlapping sheets 1e-7 mm apart
# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("radius_mm", [1.5, 2.0, 3.0])
@pytest.mark.parametrize("h_mm", [0.1, 0.2, 0.3])
def test_smooth_staggered_cylinders_deficit_within_0_0011_mm(radius_mm: float, h_mm: float):
    zs = np.round(np.arange(0.0, 3.6 + 1e-9, h_mm), 9)
    mid = len(zs) // 2
    zm = float(zs[mid])
    nth = int(round(2.0 * np.pi * radius_mm / h_mm))
    verts, faces, rings = stagger_cyl(radius_mm, zs, nth, True)
    margin_ids = np.asarray(rings[mid], dtype=np.int64)
    pose, _ = _rigid_se3(np.random.default_rng(int(round(radius_mm * 100 + h_mm * 100))), 40.0)
    verts_p = apply(pose, verts)
    w = cb.geodesic_from_margin(verts_p, faces, margin_ids, cutoff_mm=1.5, method="dijkstra_ks")
    side = (np.hypot(verts[:, 0], verts[:, 1]) > 1e-6) & (np.abs(verts[:, 2] - zm) <= 1.49)
    exact = np.abs(verts[side, 2] - zm)
    deficit = float(np.max(exact - w[side]))
    max_err = float(np.max(np.abs(w[side] - exact)))
    assert deficit <= 0.0011
    assert max_err <= 0.0011
    _assert_edge_monotone(verts_p, faces, w)


@pytest.mark.parametrize("sheet_gap_mm", [0.5, 1e-3, 1e-7])
def test_two_overlapping_sheets_1e7_mm_connected_seam_no_3d_bleed(sheet_gap_mm: float):
    """Two overlapping sheets separated by down to 1e-7 mm joined along x=8 seam must not shortcut in 3D."""
    nx, ny = 9, 9
    v2d, v0, f0 = _make_folded_isometric_grid(nx, ny, 1.0, 4, 0.0)
    v1 = v0.copy()
    v1[:, 2] = sheet_gap_mm
    n0 = len(v0)
    stitch = []
    for j in range(ny - 1):
        a0, b0 = nx * j + (nx - 1), nx * (j + 1) + (nx - 1)
        a1, b1 = a0 + n0, b0 + n0
        stitch.extend(([a0, a1, b1], [a0, b1, b0]))
    vv = np.vstack((v0, v1))
    ff = np.vstack((f0, f0[:, ::-1] + n0, np.asarray(stitch, dtype=np.int64)))

    # Unfolded 2D coordinates of upper sheet reflected across seam x = 8 + sheet_gap_mm:
    v2d_upper = np.column_stack((16.0 + sheet_gap_mm - v2d[:, 0], v2d[:, 1]))
    v2d_all = np.vstack((v2d, v2d_upper))

    # Closed loop on lower sheet (x in [2..5], y in [2..5]); distance to upper sheet must go via x=8 seam!
    loop = np.asarray(
        [nx * 2 + 2, nx * 2 + 3, nx * 2 + 4, nx * 2 + 5,
         nx * 3 + 5, nx * 4 + 5, nx * 5 + 5,
         nx * 5 + 4, nx * 5 + 3, nx * 5 + 2,
         nx * 4 + 2, nx * 3 + 2],
        dtype=np.int64,
    )
    exact_intrinsic = _exact_planar_loop_distance(v2d_all, loop)
    w = cb.geodesic_from_margin(vv, ff, loop, cutoff_mm=20.0, method="dijkstra_ks")
    assert np.isfinite(w).all()
    # Upper-sheet vertex directly above loop vertex (2,2) is 1e-7 mm away in 3D, but > 9 mm intrinsically!
    above_seed = loop[0] + n0
    assert float(np.linalg.norm(vv[above_seed] - vv[loop[0]])) == pytest.approx(sheet_gap_mm, abs=1e-15)
    assert w[above_seed] >= 9.0 - 1e-12
    assert float(np.max(exact_intrinsic - w)) <= 1e-12
    assert float(np.max(np.abs(w - exact_intrinsic))) <= 1e-12
    _assert_edge_monotone(vv, ff, w)


# --------------------------------------------------------------------------------------------------
# 3. AUDIT-V207R P3 (R-17-07): Waxup SE(3) translation & rotation roundtrip invariance
# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("translation_mm", [0.0, 60.0, 150.0, 500.0, 1000.0])
def test_waxup_se3_roundtrip_zero_tie_loss_and_1e9_separation(translation_mm: float):
    rng = np.random.default_rng(20261215 + int(translation_mm))
    tie_failures = 0
    pert_failures = 0
    oneway_failures = 0

    for n in (5, 7, 8, 11, 32):
        for ax in AXES_6:
            pts_tie = _planar_ellipse_on_axis(n, ax)
            pts_pert = pts_tie.copy()
            pts_pert[1] = pts_pert[1] - 1e-9 * ax

            for _ in range(25):
                mat, inv = _rigid_se3(rng, translation_mm)
                rot_ax = mat[:3, :3] @ ax

                # One-way SE(3) invariance (tie -> 0, 1e-9 -> 1)
                _, low_ow_tie = ml.waxup_opposites(apply(mat, pts_tie), axis=rot_ax)
                _, low_ow_pert = ml.waxup_opposites(apply(mat, pts_pert), axis=rot_ax)
                if low_ow_tie != 0 or low_ow_pert != 1:
                    oneway_failures += 1

                # Roundtrip SE(3) invariance M^-1(M(p)) (tie -> 0, 1e-9 -> 1)
                pts_rt_tie = apply(inv, apply(mat, pts_tie))
                _, low_rt_tie = ml.waxup_opposites(pts_rt_tie, axis=ax)
                if low_rt_tie != 0:
                    tie_failures += 1

                pts_rt_pert = apply(inv, apply(mat, pts_pert))
                _, low_rt_pert = ml.waxup_opposites(pts_rt_pert, axis=ax)
                if low_rt_pert != 1:
                    pert_failures += 1

    assert oneway_failures == 0
    assert tie_failures == 0
    assert pert_failures == 0
