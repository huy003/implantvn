"""V2-49 differential-geometry & SE(3)-invariance verification in CBCT_LPS (mm).

Covers AUDIT-V207R P2 (R-12-02, folded isometric geodesic accuracy & intrinsic
edge monotonicity), P3 (R-17-07, centroid-normalized SE(3) translation/rotation
invariance of waxup_opposites / _opposite_pairs over ||t|| <= 1000 mm on K21
radii), and AUDIT-V249 P1 / P2-1 / P2-2 regressions. RESEARCH ONLY.
"""
from __future__ import annotations

import inspect

import numpy as np
import pytest
from scipy.sparse.csgraph import dijkstra
from scipy.spatial.transform import Rotation

from ivn import crown_bottom as cb
from ivn import margin_line as ml
from ivn.frames import apply, assert_rigid, inverse_rigid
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


# --------------------------------------------------------------------------------------------------
# 4. AUDIT-V249 Regressions: P1 (duplicated faces & non-manifold budget), P2-1 (thin cylinder), P2-2
# --------------------------------------------------------------------------------------------------
def _audit_v249_strip(n: int, h_mm: float) -> tuple[np.ndarray, np.ndarray]:
    verts = np.array([(i * h_mm, j * h_mm, 0.0) for j in range(2) for i in range(n)], dtype=np.float64)
    f1 = [(i, i + 1, i + n + 1) for i in range(n - 1)]
    f2 = [(i, i + n + 1, i + n) for i in range(n - 1)]
    return verts, np.asarray(f1 + f2, dtype=np.int64)


def test_audit_v249_p1_duplicated_faces_8_and_60_bounded_windows(monkeypatch):
    """Exact 8-face and 60-face duplicated strips from AUDIT_V249 finish in O(1) windows with base answers."""
    peak_rows = 0
    orig_expand = cb._expand_he_transitions

    def tracked_expand(*args, **kwargs):
        nonlocal peak_rows
        out = orig_expand(*args, **kwargs)
        peak_rows = max(peak_rows, int(len(out[0])))
        return out

    monkeypatch.setattr(cb, "_expand_he_transitions", tracked_expand)

    v8, f4 = _audit_v249_strip(3, 0.1)
    f8 = np.repeat(f4, 2, axis=0)
    f8_flip = np.vstack((f4, f4[:, ::-1]))
    peak_rows = 0
    w8 = cb.geodesic_from_margin(v8, f8, [0, 1, 4], cutoff_mm=1.5, method="dijkstra_ks")
    assert float(np.max(w8)) == pytest.approx(0.1, abs=1e-15)
    assert peak_rows <= 5

    w8_flip = cb.geodesic_from_margin(v8, f8_flip, [0, 1, 4], cutoff_mm=1.5, method="dijkstra_ks")
    assert float(np.max(w8_flip)) == pytest.approx(0.1, abs=1e-15)

    w8_single = cb.geodesic_from_margin(v8, f8, [0], cutoff_mm=1.5, method="dijkstra_ks")
    assert float(w8_single[5]) == pytest.approx(float(np.hypot(0.2, 0.1)), abs=1e-15)

    v60, f30 = _audit_v249_strip(16, 0.0625)
    peak_rows = 0
    w30 = cb.geodesic_from_margin(v60, f30, [0, 16], cutoff_mm=1.5, method="dijkstra_ks")
    peak_rows_30 = peak_rows
    f60 = np.repeat(f30, 2, axis=0)
    peak_rows = 0
    w60 = cb.geodesic_from_margin(v60, f60, [0, 16], cutoff_mm=1.5, method="dijkstra_ks")
    assert float(np.max(w60)) == pytest.approx(0.9375, abs=1e-15)
    np.testing.assert_array_equal(w60, w30)
    assert peak_rows == peak_rows_30 <= 2


def test_audit_v249_p1_nonmanifold_edge_and_window_budget_fail_closed(monkeypatch):
    """True >2-face non-manifold edges and active-window budget overflows fail closed with CrownBottomError."""
    v_nm = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 1.0, 0.0], [0.5, -1.0, 0.0], [0.5, 0.0, 1.0]],
        dtype=np.float64,
    )
    f_nm = np.array([[0, 1, 2], [1, 0, 3], [0, 1, 4]], dtype=np.int64)
    with pytest.raises(cb.CrownBottomError, match="không đa tạp"):
        cb.geodesic_from_margin(v_nm, f_nm, [0], cutoff_mm=2.0, method="dijkstra_ks")

    _, v3d, faces = _make_folded_isometric_grid(9, 9, 1.0, 4, 90.0)
    monkeypatch.setattr(cb, "_MAX_ACTIVE_WINDOWS", 3)
    with pytest.raises(cb.CrownBottomError, match="ngân sách"):
        cb.geodesic_from_margin(v3d, faces, [10, 11, 12, 21, 30, 29, 28, 19], cutoff_mm=10.0, method="dijkstra_ks")


def test_audit_v249_p2_1_thin_manifold_cylinder_converges_across_all_cutoffs():
    """256-vertex thin cylinder (open 512 faces & closed 1024 faces) converges for cutoff 0.25..5.0 mm."""
    n = 256
    radius = 0.05
    z_top = 0.499
    th = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    v_bot = np.column_stack((radius * np.cos(th), radius * np.sin(th), np.zeros(n)))
    v_top = np.column_stack((radius * np.cos(th), radius * np.sin(th), np.full(n, z_top)))
    v_open = np.vstack((v_bot, v_top))
    f_open_list = []
    for i in range(n):
        j = (i + 1) % n
        f_open_list.extend(((i, j, j + n), (i, j + n, i + n)))
    f_open = np.asarray(f_open_list, dtype=np.int64)

    v_closed = np.vstack((v_open, [[0.0, 0.0, 0.0], [0.0, 0.0, z_top]]))
    caps = []
    for i in range(n):
        j = (i + 1) % n
        caps.extend(((2 * n, j, i), (2 * n + 1, i + n, j + n)))
    f_closed = np.vstack((f_open, np.asarray(caps, dtype=np.int64)))
    cb.validate_closed_mesh(v_closed, f_closed)

    loop = np.asarray([0, 1, 2, 3, 259, 258, 257, 256], dtype=np.int64)
    analytic_open_max = 126.0 * 2.0 * radius * float(np.sin(np.pi / n))
    analytic_closed_max = 2.0 * radius * float(np.cos(np.pi / (n // 2)))

    w_open_ref = None
    w_closed_ref = None
    for cutoff in (0.25, 0.8, 1.4, 1.5, 5.0):
        wo = cb.geodesic_from_margin(v_open, f_open, loop, cutoff_mm=cutoff, method="dijkstra_ks")
        wc = cb.geodesic_from_margin(v_closed, f_closed, loop, cutoff_mm=cutoff, method="dijkstra_ks")
        assert np.isfinite(wo).all()
        assert np.isfinite(wc).all()
        assert float(np.max(wo)) == pytest.approx(analytic_open_max, abs=1e-13)
        assert float(np.max(wc)) == pytest.approx(analytic_closed_max, abs=1e-13)
        _assert_edge_monotone(v_open, f_open, wo)
        _assert_edge_monotone(v_closed, f_closed, wc)
        if w_open_ref is None:
            w_open_ref = wo
            w_closed_ref = wc
        else:
            np.testing.assert_allclose(wo, w_open_ref, rtol=0.0, atol=1e-15)
            np.testing.assert_allclose(wc, w_closed_ref, rtol=0.0, atol=1e-15)


def test_audit_v249_saddle_fan_slivers_and_partial_face_flip():
    """Hyperbolic saddle fan (>2*pi), 1e-6 mm^2 sliver triangles, and partially flipped face orientations."""
    # 1. Saddle fan with 12 rays and alternating +-1.0 mm z heights (cone angle > 2*pi at apex 0)
    n_rays = 12
    th = np.linspace(0.0, 2.0 * np.pi, n_rays, endpoint=False)
    z_alt = np.where(np.arange(n_rays) % 2 == 0, 1.0, -1.0)
    v_sad = np.vstack(([[0.0, 0.0, 0.0]], np.column_stack((np.cos(th), np.sin(th), z_alt))))
    f_sad = np.asarray([(0, 1 + i, 1 + (i + 1) % n_rays) for i in range(n_rays)], dtype=np.int64)
    r_ray = float(np.linalg.norm(v_sad[1] - v_sad[0]))
    e_chord = float(np.linalg.norm(v_sad[2] - v_sad[1]))
    sector_ang = float(np.arccos(np.clip((2.0 * r_ray * r_ray - e_chord * e_chord) / (2.0 * r_ray * r_ray), -1.0, 1.0)))
    w_sad = cb.geodesic_from_margin(v_sad, f_sad, [1], cutoff_mm=10.0, method="dijkstra_ks")
    for k in range(n_rays):
        steps = min(k, n_rays - k)
        eff_ang = min(steps * sector_ang, np.pi)
        exact_k = float(np.sqrt(max(0.0, 2.0 * r_ray * r_ray * (1.0 - np.cos(eff_ang)))))
        assert float(w_sad[1 + k]) == pytest.approx(exact_k, abs=1e-12)

    # 2. Sliver triangles with minimum area ~ 1e-6 mm^2
    v_sliv = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 1e-6, 0.0], [1.0, 0.5, 0.0]], dtype=np.float64)
    f_sliv = np.array([[0, 1, 2], [0, 2, 3], [2, 1, 3]], dtype=np.int64)
    w_sliv = cb.geodesic_from_margin(v_sliv, f_sliv, [0, 1], cutoff_mm=2.0, method="dijkstra_ks")
    assert float(w_sliv[2]) == pytest.approx(1e-6, abs=1e-13)
    assert float(w_sliv[3]) == pytest.approx(0.5, abs=1e-13)

    # 3. Folded isometric grid with half of its triangles orientation-flipped
    v2d, v3d, faces = _make_folded_isometric_grid(9, 9, 1.0, 4, 150.0, jitter_seed=3)
    faces_mixed = faces.copy()
    faces_mixed[::2] = faces_mixed[::2, ::-1]
    loop = np.asarray([10, 11, 12, 13, 22, 31, 40, 49, 48, 47, 46, 37, 28, 19], dtype=np.int64)
    exact = _exact_planar_loop_distance(v2d, loop)
    w_mixed = cb.geodesic_from_margin(v3d, faces_mixed, loop, cutoff_mm=20.0, method="dijkstra_ks")
    np.testing.assert_allclose(w_mixed, exact, rtol=0.0, atol=1e-12)


def test_audit_v249_p2_2_se3_domain_and_1e11_perturbation_separation():
    """Decomposed tie bound keeps 0 tie loss up to 1000 mm and separates 1e-11 mm at R=3 mm."""
    rng = np.random.default_rng(249)
    z_ax = np.array([0.0, 0.0, 1.0])
    for t_mm in (0.0, 60.0, 150.0, 500.0, 1000.0):
        for n in (3, 4, 5, 7, 8, 11, 32):
            th = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
            p_tie = np.column_stack((3.0 * np.cos(th), 3.0 * np.sin(th), np.zeros(n)))
            p_e11 = p_tie.copy()
            p_e11[1, 2] = -1e-11
            for _ in range(15):
                mat, inv = _rigid_se3(rng, t_mm)
                _, low_tie = ml.waxup_opposites(apply(inv, apply(mat, p_tie)), axis=z_ax)
                _, low_e11 = ml.waxup_opposites(apply(inv, apply(mat, p_e11)), axis=z_ax)
                assert low_tie == 0
                assert low_e11 == 1


def test_audit_v249r_p2_a_off_origin_loops_small_perimeters_and_1e11_separation():
    """AUDIT_V249R P2-A: 3000 axis-parallel t=999 roundtrips on off-origin R=1.01/0.25 ties and R=3 1e-11."""
    axis = np.array([0.0, 0.0, 1.0])
    a32 = np.arange(32) * 2.0 * np.pi / 32.0
    for radius, z_center in ((1.01, 250.0), (1.01, 100.0), (0.25, 0.0), (0.25, 250.0)):
        rng = np.random.default_rng(249)
        pts = np.c_[radius * np.cos(a32), radius * np.sin(a32), np.full(32, z_center)]
        for _ in range(3000):
            mat = np.eye(4, dtype=np.float64)
            rot = Rotation.random(random_state=rng).as_matrix()
            mat[:3, :3] = rot
            mat[:3, 3] = 999.0 * rot[:, 2]
            assert_rigid(mat)
            posed = apply(mat, pts)
            back = apply(inverse_rigid(mat), posed)
            assert ml.waxup_opposites(posed, axis=rot[:, 2])[1] == 0
            assert ml.waxup_opposites(back, axis=axis)[1] == 0

    for n in (3, 32):
        rng = np.random.default_rng(249)
        an = np.arange(n) * 2.0 * np.pi / n
        pts_e11 = np.c_[3.0 * np.cos(an), 3.0 * np.sin(an), np.full(n, 250.0)]
        pts_e11[1, 2] -= 1e-11
        for _ in range(3000):
            mat = np.eye(4, dtype=np.float64)
            rot = Rotation.random(random_state=rng).as_matrix()
            mat[:3, :3] = rot
            mat[:3, 3] = 999.0 * rot[:, 2]
            posed = apply(mat, pts_e11)
            back = apply(inverse_rigid(mat), posed)
            assert ml.waxup_opposites(posed, axis=rot[:, 2])[1] == 1
            assert ml.waxup_opposites(back, axis=axis)[1] == 1

    a8 = np.arange(8) * 2.0 * np.pi / 8.0
    p22 = np.c_[22.0 * np.cos(a8), 22.0 * np.sin(a8), np.zeros(8)]
    p22[1, 2] = -1e-11
    assert ml.waxup_opposites(p22, axis=axis)[1] == 1


def test_audit_v249r_p2_b_pre_allocation_budget_and_dense_scalar_boundary_only(monkeypatch):
    """AUDIT_V249R P2-B: 301x301 grid queues only 300 boundary beams on i-150 and never allocates >250000."""
    n = 301
    h_mm = 0.03125
    jj, ii = np.mgrid[:n, :n]
    verts = np.column_stack((ii.ravel() * h_mm, jj.ravel() * h_mm, np.zeros(n * n, dtype=np.float64)))
    a_idx = (np.arange(n - 1)[:, None] * n + np.arange(n - 1)[None, :]).ravel()
    faces = np.vstack(
        (
            np.column_stack((a_idx, a_idx + 1, a_idx + n + 1)),
            np.column_stack((a_idx, a_idx + n + 1, a_idx + n)),
        )
    ).astype(np.int64)

    orig_check = cb._check_window_budget
    max_queued_in_lists = 0
    init_beam_count = 0

    def spy_budget(n_win: int) -> None:
        nonlocal max_queued_in_lists, init_beam_count
        frame = inspect.currentframe()
        if frame is not None:
            frame = frame.f_back
        while frame is not None:
            loc = frame.f_locals
            if "next_hes" in loc:
                max_queued_in_lists = max(max_queued_in_lists, sum(int(len(x)) for x in loc["next_hes"]))
            if frame.f_code.co_name == "_propagate_intrinsic_beams" and "init_he" in loc and "cur_he" not in loc:
                init_beam_count = int(len(loc["init_he"]))
            frame = frame.f_back
        orig_check(n_win)

    monkeypatch.setattr(cb, "_check_window_budget", spy_budget)

    scalars = (ii.ravel() - 150).astype(np.float64)
    w_patch = cb.geodesic_from_margin(verts, faces, selection_scalars=scalars, cutoff_mm=1.5, method="dijkstra_ks")
    exact = np.maximum(0.0, (ii.ravel() - 150) * h_mm)
    exact = np.where(exact > 1.5, np.inf, exact)
    fin = np.isfinite(exact)
    assert init_beam_count == 300
    assert np.array_equal(np.isfinite(w_patch), fin)
    np.testing.assert_allclose(w_patch[fin], exact[fin], rtol=0.0, atol=1e-13)

    max_queued_in_lists = 0
    seeds_22k = np.arange(n * n, dtype=np.int64).reshape(n, n)[1::2, 1::2].ravel()
    with pytest.raises(cb.CrownBottomError, match="ngân sách"):
        cb.geodesic_from_margin(verts, faces, seeds_22k, cutoff_mm=1.5, method="dijkstra_ks")
    assert max_queued_in_lists <= cb._MAX_ACTIVE_WINDOWS
