"""Synthetic 0.23 mm guide rims, opposing sheets and local thin features."""
from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ivn import frames, guide_body as gb
from ivn.mesh_offset import iso_surface
from tests.test_mesh_offset import box


S = 0.23
T = 3.0
# Independent copy of the two-surface error bound, including the inward iso shift.
LIMIT = T - 2 * S * (math.sqrt(3) / 2 * (1 + 1e-6) + 1e-3)


def _measure(v, f, *, fast=False):
    stats = {}
    t, per = gb.min_wall_thickness(
        v, f, cap_mm=T, spacing_mm=S, fail_below_mm=LIMIT, sample_spacing_mm=S,
        stats=stats, fail_fast=fast,
    )
    assert t == np.min(per)
    if not fast:
        assert len(per) == len(v) + len(gb._surface_samples(v, f, S)[0])
    return t, per, stats


def _surface(field, origin):
    phi = (field + 1e-3 * S).astype(np.float32)
    gb._condition_iso_nodes(phi, S)
    mesh = iso_surface(phi, S, origin, method="marching_tets")
    assert mesh.is_closed and mesh.method == "marching_tets"
    return mesh.vertices, mesh.faces


def _sleeve(angles, wall, stepped):
    # Tilt the analytic solid BEFORE sampling, so tetrahedra cut the rim at
    # different phases. The shoulder leaves 3.4 mm of axial stock below it.
    grid = np.moveaxis(np.mgrid[-34:35, -34:35, -34:35], 0, -1) * S
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
    pose[:3, 3] = (0.042, 0.051, 0.018)
    frames.assert_rigid(pose)
    x, y, z = np.moveaxis((grid - pose[:3, 3]) @ pose[:3, :3], -1, 0)
    rho = np.hypot(x, y)
    bore, seat = 1.6, 3.1
    outside = (seat if stepped else bore) + wall
    field = np.maximum.reduce([rho - outside, np.abs(z) - 3.6, bore - rho])
    if stepped:
        field = np.maximum(field, np.minimum(seat - rho, z + 0.2))
    v, f = _surface(field, grid[0, 0, 0])
    return v, f, pose


@pytest.mark.parametrize("angles,stepped", [
    ((13, 24, 9), True), ((3, 8, 1), True), ((39.686, 49.513, 15.233), True), ((31, 42, 17), False),
])
def test_right_angle_rims_survive_tilt_and_rigid_placement(angles, stepped):
    v, f, _ = _sleeve(angles, T, stepped)
    move = np.eye(4)
    move[:3, :3] = Rotation.from_euler("xyz", [27, 18, 62], degrees=True).as_matrix()
    move[:3, 3] = 1000.0
    frames.assert_rigid(move)
    t, per, stats = _measure(frames.apply(move, v), f)
    assert stats["n_invalid"] == 0
    assert LIMIT <= t <= T
    assert np.all(per >= LIMIT)


@pytest.mark.parametrize("wall,stepped", [(1.0, False), (1.8, True)])
def test_thin_annulus_and_thin_stepped_seat_fail(wall, stepped):
    v, f, pose = _sleeve((13, 24, 9), wall, stepped)
    t, per, _ = _measure(v, f, fast=True)
    # Prove failure on the radial wall itself, independent of any invalid
    # or shorter hits on its rims. The shoulder is at z=-0.2.
    x, y, z = frames.apply(frames.inverse_rigid(pose), v).T
    inner = 3.1 if stepped else 1.6
    side = (np.abs(z - 2) < 0.5) & (np.abs(np.hypot(x, y) - inner) < S / 2)
    assert np.any(side)
    assert np.all(np.abs(per[:len(v)][side] - wall) <= T - LIMIT)
    assert t <= np.max(per[:len(v)][side]) < LIMIT


@pytest.mark.parametrize("width", [0.01, 1.5, LIMIT - 1e-6])
def test_parallel_sheet_never_replaced_by_long_diagonal(width):
    v, f = box((4.0, 4.0, width / 2))
    t, _, stats = _measure(v, f)
    assert t == pytest.approx(width, abs=1e-9)
    assert stats["n_invalid"] == 0
    if width < 0.05 * S:
        assert stats["n_sub_eps"] > 0


def test_nearest_opposing_sheet_on_retry_wins_over_longer_exits():
    # Extrude a ramp along y. From the top left corner the primary vertex
    # normal hits the slope. The face retries see lengths 5 and 6 along
    # the sides, but the opposing horizontal shelf is only 1.5 mm below.
    profile = [(0, 0), (0.1, 0), (1, 0.9), (5, 0.9), (5, 1.5), (0, 1.5)]
    n = len(profile)
    v = np.array([(x, y, z) for y in (0, 6) for x, z in profile], dtype=float)
    front = [(n - 1, i, i + 1) for i in range(n - 2)]
    faces = front + [(a + n, c + n, b + n) for a, b, c in front]
    for i in range(n):
        j = (i + 1) % n
        faces.extend([(i, i + n, j + n), (i, j + n, j)])
    _, per, stats = _measure(v, np.asarray(faces))
    assert stats["n_invalid"] == 0
    assert per[n - 1] == pytest.approx(1.5)


def test_knife_edge_protruding_from_thick_block_fails():
    x, y, z = np.mgrid[-15:16, -15:16, -21:22] * S
    block = np.maximum.reduce([np.abs(x) - 2, np.abs(y) - 2, np.abs(z + 2) - 2])
    # 0.5 mm wide at z=0, tapering to zero at z=3. The base overlaps the block.
    fin = np.maximum.reduce([np.abs(x) - 0.25 * (1 - z / 3), np.abs(y) - 1.5, -z - 1])
    v, f = _surface(np.minimum(block, fin), (x.min(), y.min(), z.min()))
    t, per, _ = _measure(v, f, fast=True)
    assert t < LIMIT
    assert np.min(per[:len(v)][v[:, 2] > 1.0]) < 0.5


def test_neck_between_two_cutouts_fails():
    x, y, z = np.mgrid[-24:25, -16:17, -12:13] * S
    # Two radius-1 holes centred at x=+/-1.9 leave a 1.8 mm web.
    block = np.maximum.reduce([np.abs(x) - 4.9, np.abs(y) - 3.0, np.abs(z) - 2])
    v, f = _surface(np.maximum(block, 1 - np.hypot(np.abs(x) - 1.9, y)), (x.min(), y.min(), z.min()))
    t, per, _ = _measure(v, f, fast=True)
    web = (np.abs(v[:, 0]) < 1.0) & (np.abs(v[:, 1]) < S) & (np.abs(v[:, 2]) < 1)
    assert t <= np.min(per[:len(v)][web]) <= 1.8 + (T - LIMIT) < LIMIT


def test_internal_cavity_is_a_boundary_even_inside_a_thick_block():
    v, f = box((4.0, 4.0, 4.0))
    inside, inner_faces = box((0.25, 0.25, 0.25))
    points = np.vstack((v, inside + [0, 0, 3.25]))
    faces = np.vstack((f, inner_faces[:, ::-1] + len(v)))
    t, per, _ = _measure(points, faces)
    assert t <= 0.5 + 1e-9
    assert per[len(points):].min() <= 0.5 + 1e-9


def test_no_exit_is_still_invalid():
    v, f = box((2.0, 2.0, 2.0))
    t, _, stats = _measure(v, f[:, ::-1])
    assert stats["n_invalid"] > 0 and t < LIMIT


def test_python39_syntax():
    for module in (gb.__file__, __file__):
        ast.parse(Path(module).read_text(encoding="utf-8"), feature_version=(3, 9))
