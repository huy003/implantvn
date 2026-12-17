"""V2-129 regression & generalization tests for all 5 XA-CORE-GEO3 Astra crown findings.

Closes XA_CORE_GEO3_ASTRA.md #14 (P1), #16 (P2), #17 (P2), #18 (P2), and #22 (P3)
in ``ivn/crown.py``. 100% SYNTHETIC — NOT patient data.
"""
from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import ivn.crown as crown_mod
from ivn.crown import (
    CollisionSettings,
    CrownError,
    VirtualCrownSpec,
    _MeshQueryAccel,
    _overlaps,
    _signed_volume_faces,
    analyze_crown_contacts,
    generate_virtual_crown,
    signed_distance_mesh_to_mesh,
)
from ivn.crown_eval import CrownEvalConfig
from ivn.frames import apply, assert_rigid
from ivn.mesh_selfint import self_intersections


def _box(
    lo: tuple[float, float, float],
    hi: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    x0, y0, z0 = float(lo[0]), float(lo[1]), float(lo[2])
    x1, y1, z1 = float(hi[0]), float(hi[1]), float(hi[2])
    v = np.array(
        [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ],
        dtype=np.float64,
    )
    f = np.array(
        [
            [0, 3, 2], [0, 2, 1],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [2, 3, 7], [2, 7, 6],
            [0, 4, 7], [0, 7, 3],
            [1, 2, 6], [1, 6, 5],
        ],
        dtype=np.int64,
    )
    return v, f


def _pose(
    euler_deg: tuple[float, float, float],
    shift: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> np.ndarray:
    t_mat = np.eye(4, dtype=np.float64)
    t_mat[:3, :3] = Rotation.from_euler("xyz", euler_deg, degrees=True).as_matrix()
    t_mat[:3, 3] = np.asarray(shift, dtype=np.float64)
    assert_rigid(t_mat, name="test_v2_129_pose")
    return t_mat


def _random_se3(seed: int, shift_scale: float = 1000.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t_mat = np.eye(4, dtype=np.float64)
    t_mat[:3, :3] = Rotation.random(random_state=rng).as_matrix()
    t_mat[:3, 3] = rng.uniform(-shift_scale, shift_scale, size=3)
    assert_rigid(t_mat, name=f"test_v2_129_seed_{seed}")
    return t_mat


def _outward_tet(verts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    v = np.asarray(verts, dtype=np.float64)
    f = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=np.int64)
    if _signed_volume_faces(v, f) < 0.0:
        f = f[:, [0, 2, 1]]
    return v, f


def _write_obj(path: Path, vertices: np.ndarray, faces: np.ndarray) -> Path:
    lines = [f"v {float(p[0]):.15g} {float(p[1]):.15g} {float(p[2]):.15g}" for p in vertices]
    lines += [f"f {int(t[0]) + 1} {int(t[1]) + 1} {int(t[2]) + 1}" for t in faces]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _box_with_grid_top(
    lo: tuple[float, float, float],
    hi: tuple[float, float, float],
    nx: int,
    ny: int,
    *,
    flip_diag: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Closed outward watertight box whose top face (+Z) is an ``nx x ny`` triangulated grid."""
    x0, y0, z0 = float(lo[0]), float(lo[1]), float(lo[2])
    x1, y1, z1 = float(hi[0]), float(hi[1]), float(hi[2])
    xs = np.linspace(x0, x1, nx + 1, dtype=np.float64)
    ys = np.linspace(y0, y1, ny + 1, dtype=np.float64)

    verts: list[list[float]] = []
    top_idx: dict[tuple[int, int], int] = {}
    for ix in range(nx + 1):
        for iy in range(ny + 1):
            top_idx[(ix, iy)] = len(verts)
            verts.append([float(xs[ix]), float(ys[iy]), z1])

    bot_idx: dict[tuple[int, int], int] = {}
    for ix in range(nx + 1):
        for iy in range(ny + 1):
            if ix in (0, nx) or iy in (0, ny):
                bot_idx[(ix, iy)] = len(verts)
                verts.append([float(xs[ix]), float(ys[iy]), z0])
    bot_center = len(verts)
    verts.append([0.5 * (x0 + x1), 0.5 * (y0 + y1), z0])

    faces: list[list[int]] = []
    # Top (+Z)
    for ix in range(nx):
        for iy in range(ny):
            a = top_idx[(ix, iy)]
            b = top_idx[(ix + 1, iy)]
            c = top_idx[(ix + 1, iy + 1)]
            d = top_idx[(ix, iy + 1)]
            if flip_diag:
                faces.append([a, b, d])
                faces.append([b, c, d])
            else:
                faces.append([a, b, c])
                faces.append([a, c, d])

    # Perimeter ring in CCW order around +Z: bottom edge -> right -> top -> left
    ring: list[tuple[int, int]] = []
    for ix in range(nx):
        ring.append((ix, 0))
    for iy in range(ny):
        ring.append((nx, iy))
    for ix in range(nx, 0, -1):
        ring.append((ix, ny))
    for iy in range(ny, 0, -1):
        ring.append((0, iy))

    n_ring = len(ring)
    for k in range(n_ring):
        u_xy = ring[k]
        v_xy = ring[(k + 1) % n_ring]
        bt_u, bt_v = bot_idx[u_xy], bot_idx[v_xy]
        tp_u, tp_v = top_idx[u_xy], top_idx[v_xy]
        # Side wall (outward)
        faces.append([bt_u, bt_v, tp_v])
        faces.append([bt_u, tp_v, tp_u])
        # Bottom cap (-Z outward)
        faces.append([bot_center, bt_v, bt_u])

    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def _octahedron_sphere(
    center: tuple[float, float, float],
    radius: float,
    subdivisions: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    verts = np.array(
        [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],
        dtype=np.float64,
    )
    faces = np.array(
        [[4, 0, 2], [4, 2, 1], [4, 1, 3], [4, 3, 0], [5, 2, 0], [5, 1, 2], [5, 3, 1], [5, 0, 3]],
        dtype=np.int64,
    )
    for _ in range(subdivisions):
        mid_map: dict[tuple[int, int], int] = {}
        new_v = verts.tolist()
        new_f: list[list[int]] = []

        def _mid(a: int, b: int) -> int:
            key = (a, b) if a < b else (b, a)
            if key not in mid_map:
                p = 0.5 * (verts[a] + verts[b])
                p = p / np.linalg.norm(p)
                mid_map[key] = len(new_v)
                new_v.append(p.tolist())
            return mid_map[key]

        for a, b, c in faces.tolist():
            ab, bc, ca = _mid(a, b), _mid(b, c), _mid(c, a)
            new_f.extend([[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]])
        verts = np.asarray(new_v, dtype=np.float64)
        faces = np.asarray(new_f, dtype=np.int64)
    return verts * float(radius) + np.asarray(center, dtype=np.float64)[None, :], faces


# ===========================================================================
# #14 (P1): Folded, self-intersecting closed shells with positive signed volume
# ===========================================================================


def test_f14_exact_astra_folded_box_rejected_both_roles_and_se3(tmp_path: Path) -> None:
    """Astra #14: Folded box (v[6]=[0.1,0.2,-1.5], signed_vol=+2.9333, 5 self-int pairs) must raise CrownError."""
    v_fold, f_fold = _box((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0))
    v_fold[6] = np.array([0.1, 0.2, -1.5], dtype=np.float64)
    assert _signed_volume_faces(v_fold, f_fold) == pytest.approx(2.9333333333333336, abs=1e-9)
    assert self_intersections(v_fold, f_fold, check_patch=True)[0] == 5

    v_ok, f_ok = _box((4.0, 0.0, 0.0), (5.0, 1.0, 1.0))

    for t_mat in (
        np.eye(4, dtype=np.float64),
        _pose((17.0, 31.0, 53.0)),
        _pose((17.0, 31.0, 53.0), (1000.0, -1000.0, 1000.0)),
    ):
        vf = apply(t_mat, v_fold)
        vo = apply(t_mat, v_ok)
        with pytest.raises(CrownError, match="self-intersecting"):
            signed_distance_mesh_to_mesh(vf, f_fold, vo, f_ok, contact_tolerance_mm=0.1)
        with pytest.raises(CrownError, match="self-intersecting"):
            signed_distance_mesh_to_mesh(vo, f_ok, vf, f_fold, contact_tolerance_mm=0.1)

    # Also rejected across every mesh role in analyze_crown_contacts.
    p_fold = _write_obj(tmp_path / "folded.obj", v_fold, f_fold)
    p_ok = _write_obj(tmp_path / "ok.obj", v_ok, f_ok)
    with pytest.raises(CrownError, match="self-intersecting"):
        analyze_crown_contacts(p_fold, p_ok, contact_tolerance_mm=0.1, min_size_mm=0.5, max_size_mm=20.0)
    with pytest.raises(CrownError, match="self-intersecting"):
        analyze_crown_contacts(p_ok, p_fold, contact_tolerance_mm=0.1, min_size_mm=0.5, max_size_mm=20.0)
    with pytest.raises(CrownError, match="self-intersecting"):
        analyze_crown_contacts(
            p_ok, p_ok, mesial_mesh_path=p_fold, contact_tolerance_mm=0.1, min_size_mm=0.5, max_size_mm=20.0
        )
    with pytest.raises(CrownError, match="self-intersecting"):
        analyze_crown_contacts(
            p_ok, p_ok, distal_mesh_path=p_fold, contact_tolerance_mm=0.1, min_size_mm=0.5, max_size_mm=20.0
        )


def test_f14_generalization_flat_fold_overlapping_shells_orphan_and_valid_pass() -> None:
    """Reject subtle/coplanar/multi-shell self-intersections; keep valid crowns & spheres passing."""
    v_ok, f_ok = _box((4.0, 0.0, 0.0), (5.0, 1.0, 1.0))

    # 1) Corner pulled flat onto bottom face (z = -1.0), net signed volume > 0.
    v_flat, f_flat = _box((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0))
    v_flat[6] = np.array([0.5, 0.5, -1.0], dtype=np.float64)
    assert _signed_volume_faces(v_flat, f_flat) > 0.0
    with pytest.raises(CrownError, match="self-intersecting"):
        signed_distance_mesh_to_mesh(v_flat, f_flat, v_ok, f_ok, contact_tolerance_mm=0.0)

    # 2) Sub-millimeter poke-through (0.0005 mm below bottom face) with orphan vertex at 1e9.
    v_sub, f_sub = _box((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0))
    v_sub[6] = np.array([0.1, 0.2, -1.0005], dtype=np.float64)
    v_sub_orphan = np.vstack((v_sub, np.array([[1e9, 0.0, 0.0]], dtype=np.float64)))
    with pytest.raises(CrownError, match="self-intersecting"):
        signed_distance_mesh_to_mesh(v_sub_orphan, f_sub, v_ok, f_ok, contact_tolerance_mm=0.0)

    # 3) Two overlapping outward closed boxes inside one mesh (both genus-0, vol > 0).
    v1, f1 = _box((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0))
    v2, f2 = _box((0.0, 0.0, 0.0), (2.0, 2.0, 2.0))
    v_multi = np.vstack((v1, v2))
    f_multi = np.vstack((f1, f2 + len(v1)))
    with pytest.raises(CrownError, match="self-intersecting"):
        signed_distance_mesh_to_mesh(v_multi, f_multi, v_ok, f_ok, contact_tolerance_mm=0.0)

    # 4) Valid 8x9x7 generated crown and dense sphere pass cleanly under SE(3) + 1000 mm.
    spec = VirtualCrownSpec(
        site_fdi=46,
        center_lps=(0.0, 0.0, -16.0),
        axis_lps=(0.0, 0.0, -1.0),
        buccolingual_mm=8.0,
        mesiodistal_mm=9.0,
        height_mm=7.0,
    )
    cv, cf = generate_virtual_crown(spec)
    ov, of = _box((-6.0, -6.0, -11.0), (6.0, 6.0, -3.0))
    t_se3 = _pose((17.0, 31.0, 53.0), (1000.0, -1000.0, 1000.0))
    res_crown = signed_distance_mesh_to_mesh(
        apply(t_se3, cv), cf, apply(t_se3, ov), of, contact_tolerance_mm=0.1
    )
    assert res_crown.penetrating is False
    assert res_crown.min_signed_distance_mm == pytest.approx(1.5, abs=1e-6)

    sv, sf = _octahedron_sphere((0.0, 0.0, 0.0), 4.0, subdivisions=3)
    res_sph = signed_distance_mesh_to_mesh(sv, sf, ov, of, contact_tolerance_mm=0.1)
    assert res_sph.penetrating is True


# ===========================================================================
# #16 (P2): Nearly-parallel touching edges across identity & SE(3) + 1000 mm
# ===========================================================================


def test_f16_exact_astra_near_parallel_edges_exact_zero_identity_and_se3_1000mm() -> None:
    """Astra #16: Nearly-parallel touching edges (slope 5e-7) report exact 0.0, non-penetrating across SE(3)."""
    va, fa = _outward_tet(np.array([[-5.0, 0.0, 0.0], [5.0, 0.0, 0.0], [0.0, 1.0, -1.0], [0.0, -1.0, -1.0]]))
    vb_raw = va.copy()
    vb_raw[:, 2] = np.abs(vb_raw[:, 2])
    vb_raw[:, 1] += 5e-7 * vb_raw[:, 0]
    vb, fb = _outward_tet(vb_raw)

    poses = [
        np.eye(4, dtype=np.float64),
        _pose((17.0, 31.0, 53.0)),
        _pose((17.0, 31.0, 53.0), (1000.0, -1000.0, 1000.0)),
    ] + [_random_se3(1600 + k, shift_scale=1000.0) for k in range(10)]

    for t_mat in poses:
        res = signed_distance_mesh_to_mesh(
            apply(t_mat, va), fa, apply(t_mat, vb), fb, contact_tolerance_mm=0.0
        )
        assert res.penetrating is False
        assert res.max_penetration_mm == 0.0
        assert res.min_signed_distance_mm == 0.0
        expected_pt = apply(t_mat, [[0.0, 0.0, 0.0]])[0]
        np.testing.assert_allclose(res.closest_crown_point_lps, expected_pt, atol=1e-8)
        np.testing.assert_allclose(res.closest_other_point_lps, expected_pt, atol=1e-8)


@pytest.mark.parametrize("slope", [0.0, 5e-11, 5e-9, 5e-7, 1e-4, 1e-3])
def test_f16_generalization_slope_sweep_and_asymmetric_shifted_se3(slope: float) -> None:
    """Slope sweep from exact parallel (0.0) to 1e-3 rad + asymmetric contact at +1000 mm."""
    va, fa = _outward_tet(np.array([[-3.0, 0.0, 0.0], [7.0, 0.0, 0.0], [0.3, 1.0, -1.0], [0.3, -1.0, -1.0]]))
    vb_raw = va.copy()
    vb_raw[:, 2] = np.abs(vb_raw[:, 2])
    vb_raw[:, 1] += slope * (vb_raw[:, 0] - 1.0)
    vb, fb = _outward_tet(vb_raw)

    for seed in (0, 1, 2, 3):
        t_mat = _pose((17.0, 31.0, 53.0), (1000.0, -1000.0, 1000.0)) if seed == 0 else _random_se3(1650 + seed)
        res = signed_distance_mesh_to_mesh(
            apply(t_mat, va), fa, apply(t_mat, vb), fb, contact_tolerance_mm=0.0
        )
        assert res.penetrating is False
        assert res.min_signed_distance_mm == 0.0
        assert res.max_penetration_mm == 0.0


def test_f16_generalization_tiny_gap_tiny_penetration_and_non_weakening() -> None:
    """Near-parallel edges preserve exact tiny gaps (+1e-6) and penetrations (-1e-6), without weakening 1e-10/5e-9."""
    va, fa = _outward_tet(np.array([[-5.0, 0.0, 0.0], [5.0, 0.0, 0.0], [0.0, 1.0, -1.0], [0.0, -1.0, -1.0]]))
    vb_base = va.copy()
    vb_base[:, 2] = np.abs(vb_base[:, 2])
    vb_base[:, 1] += 5e-7 * vb_base[:, 0]
    vb_base, fb = _outward_tet(vb_base)

    t_mat = _pose((17.0, 31.0, 53.0), (1000.0, -1000.0, 1000.0))

    # True gap +1e-6 mm along Z
    vb_gap = vb_base.copy()
    vb_gap[:, 2] += 1e-6
    r_gap = signed_distance_mesh_to_mesh(
        apply(t_mat, va), fa, apply(t_mat, vb_gap), fb, contact_tolerance_mm=0.0
    )
    assert r_gap.penetrating is False
    assert r_gap.min_signed_distance_mm == pytest.approx(1e-6, abs=1e-11)

    # True penetration -1e-6 mm along Z -> perpendicular face depth = 1e-6 / sqrt(2)
    vb_pen = vb_base.copy()
    vb_pen[:, 2] -= 1e-6
    r_pen = signed_distance_mesh_to_mesh(
        apply(t_mat, va), fa, apply(t_mat, vb_pen), fb, contact_tolerance_mm=0.0
    )
    assert r_pen.penetrating is True
    assert r_pen.max_penetration_mm == pytest.approx(1e-6 / math.sqrt(2.0), abs=1e-8)

    # Non-weakening: sub-1e-8 (1e-10 mm) penetration and 5e-9 rad shallow crossing remain detected.
    ba_v, ba_f = _box((-10.0, 0.0, 0.0), (0.0, 10.0, 10.0))
    bb_v, bb_f = _box((-1e-10, 2.0, 2.0), (10.0, 8.0, 8.0))
    r_sub = signed_distance_mesh_to_mesh(ba_v, ba_f, bb_v, bb_f, contact_tolerance_mm=0.0)
    assert r_sub.penetrating is True
    assert r_sub.max_penetration_mm == pytest.approx(1e-10, rel=1e-4, abs=1e-12)

    sa_v, sa_f = _box((0.0, 0.0, 0.0), (10.0, 10.0, 10.0))
    sb_v, sb_f = _box((2.0, 2.0, 10.0 - 2e-9), (8.0, 8.0, 20.0))
    th = 5e-9
    ry = np.array([[math.cos(th), 0.0, math.sin(th)], [0.0, 1.0, 0.0], [-math.sin(th), 0.0, math.cos(th)]])
    c_b = np.array([5.0, 5.0, 10.0])
    sb_tilt = (sb_v - c_b) @ ry.T + c_b
    assert _overlaps(_MeshQueryAccel(sa_v, sa_f), _MeshQueryAccel(sb_tilt, sb_f), ()) is True


# ===========================================================================
# #17 (P2): Tiny penetrating patch contact area independent of triangulation
# ===========================================================================


def test_f17_exact_astra_tiny_penetrating_patch_and_triangulation_invariance() -> None:
    """Astra #17: 4e-6 mm^2 penetrating patch reports exact area regardless of triangulation or SE(3)."""
    va_coarse, fa_coarse = _box((-5.0, -5.0, -1.0), (5.0, 5.0, 0.0))
    vb, fb = _box((0.00145 - 0.001, 1.0014 - 0.001, -0.2), (0.00145 + 0.001, 1.0014 + 0.001, 1.0))

    # 1) Exact tol = 0.0 across coarse, flipped-diagonal, 4x4, and 13x13 retriangulations.
    meshes_a = [
        (va_coarse, fa_coarse),
        _box_with_grid_top((-5.0, -5.0, -1.0), (5.0, 5.0, 0.0), 1, 1, flip_diag=True),
        _box_with_grid_top((-5.0, -5.0, -1.0), (5.0, 5.0, 0.0), 4, 4),
        _box_with_grid_top((-5.0, -5.0, -1.0), (5.0, 5.0, 0.0), 13, 13),
    ]
    areas_zero: list[float] = []
    for va, fa in meshes_a:
        res = signed_distance_mesh_to_mesh(va, fa, vb, fb, contact_tolerance_mm=0.0)
        assert res.penetrating is True
        assert res.min_signed_distance_mm == pytest.approx(-0.2, abs=1e-4)
        assert res.contact_area_mm2 is not None
        assert res.contact_area_mm2 == pytest.approx(4e-6, rel=1e-4, abs=1e-10)
        areas_zero.append(res.contact_area_mm2)
    assert max(areas_zero) - min(areas_zero) < 1e-10

    # 2) Rigid SE(3) + 1000 mm invariance at tol = 0.0, 0.001, and 0.01.
    t_se3 = _pose((17.0, 31.0, 53.0), (1000.0, -1000.0, 1000.0))
    for tol, rel_bound in ((0.0, 1e-4), (0.001, 0.02), (0.01, 0.02)):
        gt_area = 4e-6 + 8e-3 * tol + math.pi * tol * tol
        r_id = signed_distance_mesh_to_mesh(va_coarse, fa_coarse, vb, fb, contact_tolerance_mm=tol)
        r_rot = signed_distance_mesh_to_mesh(
            apply(t_se3, va_coarse), fa_coarse, apply(t_se3, vb), fb, contact_tolerance_mm=tol
        )
        assert r_id.contact_area_mm2 == pytest.approx(gt_area, rel=rel_bound, abs=1e-10)
        assert r_rot.contact_area_mm2 == pytest.approx(gt_area, rel=rel_bound, abs=1e-10)


def test_f17_generalization_ultra_tiny_needle_straddle_c_clamp_and_hover() -> None:
    """Generalization: 4e-8 mm^2 needle, needle+big-block, diagonal straddle, C-clamp union, and tiny hover."""
    va, fa = _box((-5.0, -5.0, -1.0), (5.0, 5.0, 0.0))

    # 1) 0.0002 x 0.0002 mm (4e-8 mm^2) post.
    v_ultra, f_ultra = _box((0.00145 - 0.0001, 1.0014 - 0.0001, -0.2), (0.00145 + 0.0001, 1.0014 + 0.0001, 1.0))
    r_ultra = signed_distance_mesh_to_mesh(va, fa, v_ultra, f_ultra, contact_tolerance_mm=0.0)
    assert r_ultra.penetrating is True
    assert r_ultra.contact_area_mm2 == pytest.approx(4e-8, rel=1e-3, abs=1e-11)

    # 2) Tiny 0.002 x 0.002 needle paired with a large 10 x 10 block (global OBB is large).
    v_big, f_big = _box((-5.0, -5.0, 0.5), (5.0, 5.0, 2.0))
    v_pin, f_pin = _box((0.00145 - 0.001, 1.0014 - 0.001, -0.2), (0.00145 + 0.001, 1.0014 + 0.001, 0.4))
    v_comb = np.vstack((v_big, v_pin))
    f_comb = np.vstack((f_big, f_pin + len(v_big)))
    r_c0 = signed_distance_mesh_to_mesh(va, fa, v_comb, f_comb, contact_tolerance_mm=0.0)
    assert r_c0.contact_area_mm2 == pytest.approx(4e-6, rel=1e-4, abs=1e-10)
    r_c1 = signed_distance_mesh_to_mesh(va, fa, v_comb, f_comb, contact_tolerance_mm=0.001)
    assert r_c1.contact_area_mm2 is not None and r_c1.contact_area_mm2 >= 4e-6

    # 3) Post straddling the diagonal x == y shared by the two top triangles.
    v_diag, f_diag = _box((1.0 - 0.001, 1.0 - 0.001, -0.2), (1.0 + 0.001, 1.0 + 0.001, 1.0))
    r_diag = signed_distance_mesh_to_mesh(va, fa, v_diag, f_diag, contact_tolerance_mm=0.0)
    assert r_diag.contact_area_mm2 == pytest.approx(4e-6, rel=1e-4, abs=1e-10)

    # 4) C-clamp touching z=0 from above ([0,1]^2) and from below ([2,3]^2, plus bottom z=-1 face) -> exact 3.0 mm^2.
    v_top, f_top = _box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    v_bot, f_bot = _box((2.0, 2.0, -1.0), (3.0, 3.0, 0.0))
    r_cc = signed_distance_mesh_to_mesh(
        va, fa, np.vstack((v_top, v_bot)), np.vstack((f_top, f_bot + len(v_top))), contact_tolerance_mm=0.0
    )
    assert r_cc.contact_area_mm2 == pytest.approx(3.0, abs=1e-6)

    # 5) Tiny hovering post 0.0005 mm above face with tol = 0.001 -> exact disk-rounded square area.
    v_hov, f_hov = _box((0.00145 - 0.001, 1.0014 - 0.001, 0.0005), (0.00145 + 0.001, 1.0014 + 0.001, 1.0))
    r_hov = signed_distance_mesh_to_mesh(va, fa, v_hov, f_hov, contact_tolerance_mm=0.001)
    r_eff = math.sqrt(0.001 * 0.001 - 0.0005 * 0.0005)
    gt_hov = 4e-6 + 4.0 * 0.002 * r_eff + math.pi * r_eff * r_eff
    assert r_hov.penetrating is False
    assert r_hov.contact_area_mm2 == pytest.approx(gt_hov, rel=0.03)


# ===========================================================================
# #18 (P2): Rotation-invariant size gate in analyze_crown_contacts
# ===========================================================================


def test_f18_exact_astra_45deg_z_rotation_never_flips_size_gate(tmp_path: Path) -> None:
    """Astra #18: 45-deg Z rotation + arbitrary SE(3) + 1000 mm never flips analyze_crown_contacts admission."""
    va, fa = _box((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0))
    vb, fb = _box((-1.0, -1.0, 2.0), (1.0, 1.0, 4.0))

    poses = [
        ("id", np.eye(4, dtype=np.float64)),
        ("rot45", _pose((0.0, 0.0, 45.0))),
        ("rot45_1000", _pose((0.0, 0.0, 45.0), (1000.0, -1000.0, 1000.0))),
        ("diag_z", _pose((45.0, math.degrees(math.atan(math.sqrt(0.5))), 0.0))),
    ] + [(f"rand_{k}", _random_se3(1800 + k, shift_scale=1000.0)) for k in range(6)]

    for tag, t_mat in poses:
        pa = _write_obj(tmp_path / f"a_{tag}.obj", apply(t_mat, va), fa)
        pb = _write_obj(tmp_path / f"b_{tag}.obj", apply(t_mat, vb), fb)

        # Invariant cube diameter = 2*sqrt(3) ~= 3.4641016 mm:
        # (0.1, 2.5) MUST reject identically at every pose (0 flips).
        with pytest.raises(CrownError):
            analyze_crown_contacts(pa, pb, contact_tolerance_mm=0.1, min_size_mm=0.1, max_size_mm=2.5)

        # (2.5, 4.0) and tight (3.46, 3.47) MUST admit identically at every pose (0 flips).
        for lo, hi in ((2.5, 4.0), (3.46, 3.47)):
            res = analyze_crown_contacts(pa, pb, contact_tolerance_mm=0.1, min_size_mm=lo, max_size_mm=hi)
            assert res.occlusal_contact is not None
            assert res.occlusal_contact.penetrating is False
            assert res.occlusal_contact.min_signed_distance_mm == pytest.approx(1.0, abs=1e-6)


def test_f18_generalization_elongated_prism_and_post_collision_size_gate(tmp_path: Path) -> None:
    """Elongated prism & post-collision size check remain strictly invariant under SE(3) + 1000 mm."""
    # Elongated 0.5 x 0.5 x 10.0 prism: exact diameter = sqrt(100.5) ~= 10.024969 mm.
    va, fa = _box((-0.25, -0.25, -5.0), (0.25, 0.25, 5.0))
    vb, fb = _box((-0.25, -0.25, 6.0), (0.25, 0.25, 16.0))
    for tag, t_mat in (
        ("id", np.eye(4, dtype=np.float64)),
        ("rot", _pose((29.0, -47.0, 73.0), (1000.0, -1000.0, 1000.0))),
    ):
        pa = _write_obj(tmp_path / f"p_a_{tag}.obj", apply(t_mat, va), fa)
        pb = _write_obj(tmp_path / f"p_b_{tag}.obj", apply(t_mat, vb), fb)
        res = analyze_crown_contacts(pa, pb, contact_tolerance_mm=0.1, min_size_mm=10.0, max_size_mm=10.05)
        assert res.occlusal_contact is not None
        assert res.occlusal_contact.min_signed_distance_mm == pytest.approx(1.0, abs=1e-6)
        with pytest.raises(CrownError):
            analyze_crown_contacts(pa, pb, contact_tolerance_mm=0.1, min_size_mm=1.0, max_size_mm=10.0)

    # Post-resolve_collisions_bsr size check in analyze_crown_contacts also remains SE(3)-invariant.
    vc, fc = _box((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0))
    vo, fo = _box((-1.0, -1.0, 0.99), (1.0, 1.0, 2.99))
    cfg = CrownEvalConfig(
        occlusal_band_mm=(-0.1, 0.1),
        proximal_band_mm=(-0.1, 0.1),
        occlusal_region_max_gap_mm=1.0,
        cluster_radius_mm=0.5,
        cluster_min_samples=1,
        max_penetration_mm=0.1,
        max_margin_gap_mm=0.5,
        min_wall_mm=0.2,
        surface_sample_count=64,
    )
    for tag, t_mat in (
        ("col_id", np.eye(4, dtype=np.float64)),
        ("col_rot45_1000", _pose((0.0, 0.0, 45.0), (1000.0, -1000.0, 1000.0))),
    ):
        pc = _write_obj(tmp_path / f"{tag}_c.obj", apply(t_mat, vc), fc)
        po = _write_obj(tmp_path / f"{tag}_o.obj", apply(t_mat, vo), fo)
        settings = CollisionSettings(
            direction_lps=tuple(t_mat[:3, 2]),
            inner_wall_lps=apply(t_mat, [[0.0, 0.0, 0.0]]),
            config=cfg,
            mesiodistal_lps=tuple(t_mat[:3, 0]),
            max_move_mm=0.2,
        )
        res = analyze_crown_contacts(
            pc, po, contact_tolerance_mm=0.0, min_size_mm=3.40, max_size_mm=3.55, collision_settings=settings
        )
        assert res.occlusal_contact is not None
        assert res.occlusal_contact.penetrating is False
        assert res.qc_reports["collision"]["modes"] == (0, 0)


# ===========================================================================
# #22 (P3): Deterministic SE(3)-equivariant closest-point witness under ties
# ===========================================================================


def test_f22_exact_astra_tied_box_witness_se3_equivariant() -> None:
    """Astra #22: Tied parallel box faces keep SE(3)-equivariant witness (< 1e-10 mm drift, not 2.83 mm)."""
    va, fa = _box((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0))
    vb, fb = _box((-1.0, -1.0, 1.1), (1.0, 1.0, 2.1))
    ref = signed_distance_mesh_to_mesh(va, fa, vb, fb, contact_tolerance_mm=0.0)
    assert ref.penetrating is False
    assert ref.min_signed_distance_mm == pytest.approx(0.1, abs=1e-12)

    poses = [
        _pose((17.0, 31.0, 53.0)),
        _pose((17.0, 31.0, 53.0), (1000.0, -1000.0, 1000.0)),
    ] + [_random_se3(2200 + k, shift_scale=1000.0) for k in range(10)]

    for t_mat in poses:
        res = signed_distance_mesh_to_mesh(
            apply(t_mat, va), fa, apply(t_mat, vb), fb, contact_tolerance_mm=0.0
        )
        assert res.min_signed_distance_mm == pytest.approx(0.1, abs=1e-11)
        exp_c = apply(t_mat, [ref.closest_crown_point_lps])[0]
        exp_o = apply(t_mat, [ref.closest_other_point_lps])[0]
        assert float(np.linalg.norm(np.asarray(res.closest_crown_point_lps) - exp_c)) < 1e-10
        assert float(np.linalg.norm(np.asarray(res.closest_other_point_lps) - exp_o)) < 1e-10
        assert float(
            np.linalg.norm(np.asarray(res.closest_crown_point_lps) - np.asarray(res.closest_other_point_lps))
        ) == pytest.approx(0.1, abs=1e-11)


def test_f22_generalization_flipped_flush_penetrating_and_parallel_edge_ties() -> None:
    """Tied V_B->F_A, flush 0.0, penetrating -0.2, and parallel E_A<->E_B witnesses stay SE(3)-equivariant."""
    # Parallel 45-deg roof ridges separated by 0.5 mm (pure edge-to-edge tie along the entire ridge).
    rx = Rotation.from_euler("x", 45.0, degrees=True).as_matrix()
    ra_v, ra_f = _box((-4.0, -1.0, -1.0), (4.0, 1.0, 1.0))
    ra_v = ra_v @ rx.T + np.array([0.0, 0.0, -math.sqrt(2.0)], dtype=np.float64)
    rb_v, rb_f = _box((-4.0, -1.0, -1.0), (4.0, 1.0, 1.0))
    rb_v = rb_v @ rx.T + np.array([0.0, 0.0, 0.5 + math.sqrt(2.0)], dtype=np.float64)

    cases = [
        ("small_b_over_big_a", _box((-3.0, -3.0, -1.0), (3.0, 3.0, 1.0)), _box((-1.0, -1.0, 1.1), (1.0, 1.0, 2.1))),
        ("flush_zero", _box((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0)), _box((-1.0, -1.0, 1.0), (1.0, 1.0, 2.0))),
        ("penetrating_0p2", _box((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0)), _box((-1.0, -1.0, 0.8), (1.0, 1.0, 2.8))),
        ("parallel_ridges", (ra_v, ra_f), (rb_v, rb_f)),
    ]
    poses = [
        _pose((17.0, 31.0, 53.0)),
        _pose((17.0, 31.0, 53.0), (1000.0, -1000.0, 1000.0)),
        _random_se3(2291, shift_scale=1000.0),
        _random_se3(2292, shift_scale=1000.0),
    ]
    for label, (va, fa), (vb, fb) in cases:
        ref = signed_distance_mesh_to_mesh(va, fa, vb, fb, contact_tolerance_mm=0.0)
        for t_mat in poses:
            res = signed_distance_mesh_to_mesh(
                apply(t_mat, va), fa, apply(t_mat, vb), fb, contact_tolerance_mm=0.0
            )
            assert res.penetrating is ref.penetrating, label
            assert res.min_signed_distance_mm == pytest.approx(ref.min_signed_distance_mm, abs=1e-9), label
            exp_c = apply(t_mat, [ref.closest_crown_point_lps])[0]
            exp_o = apply(t_mat, [ref.closest_other_point_lps])[0]
            assert float(np.linalg.norm(np.asarray(res.closest_crown_point_lps) - exp_c)) < 1e-9, label
            assert float(np.linalg.norm(np.asarray(res.closest_other_point_lps) - exp_o)) < 1e-9, label


# ===========================================================================
# Static hygiene: Python 3.9 AST & zero public numeric clinical defaults
# ===========================================================================


def test_v2_129_python39_ast_and_zero_public_numeric_constants() -> None:
    for path in (Path(crown_mod.__file__), Path(__file__)):
        source = path.read_text(encoding="utf-8")
        ast.parse(source, filename=str(path), feature_version=(3, 9))
    public_nums = [
        name
        for name, val in vars(crown_mod).items()
        if not name.startswith("_") and isinstance(val, (int, float))
    ]
    assert public_nums == []
