"""Wave 6 V2-53 regression & mathematical counterexample suite for P1 findings:
- T-1, T-2 in ivn/tooth_isolate.py
- P-1, P-2, P-3 in ivn/print_model.py
Includes SO(3)/SE(3) equivariance and dual-backend (marching_tets / flying_edges) checks.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import ndimage as ndi
from scipy.spatial.transform import Rotation

from ivn import frames, mesh_offset
from ivn.mesh_ops import mesh_topology_report
from ivn.mesh_selfint import self_intersections
from ivn.print_model import _frame, hollow_print_model
from ivn.tooth_isolate import ToothIsolationError, isolate_tooth


def _rigid(seed: int, translation=(70.0, -110.0, 95.0)) -> np.ndarray:
    t = np.eye(4)
    t[:3, :3] = Rotation.random(random_state=seed).as_matrix()
    t[:3, 3] = translation
    frames.assert_rigid(t)
    return t


def _make_grid_surface(nx: int, ny: int, lx: float, ly: float, z_fn=None):
    xs = np.linspace(0.0, lx, nx)
    ys = np.linspace(0.0, ly, ny)
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    zz = np.zeros_like(xx) if z_fn is None else z_fn(xx, yy)
    v = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])
    faces = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            a, b, c, d = i * ny + j, (i + 1) * ny + j, (i + 1) * ny + j + 1, i * ny + j + 1
            faces.extend([[a, b, c], [a, c, d]])
    return v, np.asarray(faces, dtype=np.int64)


# ---------------------------------------------------------------------------
# T-1: 6/26 background-connectivity & surface-extractor parity
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("dk", (-1, 1))
@pytest.mark.parametrize("dj", (-1, 1))
@pytest.mark.parametrize("di", (-1, 1))
def test_t1_all_8_corner_diagonal_26_only_cavities(dk: int, dj: int, di: int):
    m = np.zeros((21, 13, 13), dtype=np.uint8)
    m[2:19, 3:10, 3:10] = 4  # 17x7x7 solid tooth block
    k_wall = 2 if dk == -1 else 18
    j_wall = 3 if dj == -1 else 9
    i_wall = 3 if di == -1 else 9
    ck, cj, ci = k_wall - dk, j_wall - dj, i_wall - di
    m[ck, cj, ci] = 0
    m[k_wall, j_wall, i_wall] = 0

    ref = isolate_tooth(m, np.eye(4), [6.0, 6.0, 10.0], 46, jaw="lower")
    assert ref.n_components == 1
    assert ref.euler_characteristic == 2
    assert ref.self_intersections == 0
    assert ref.enclosed_void_mm3 == pytest.approx(1.0)
    assert ref.volume_mm3 == pytest.approx(17 * 49 - 2)
    assert not ref.mask.data[ck, cj, ci]

    pose = _rigid(100 + (dk + 1) * 4 + (dj + 1) * 2 + (di + 1), (35.0, -45.0, 60.0))
    moved = isolate_tooth(
        m,
        pose,
        frames.apply(pose, (6.0, 6.0, 10.0)),
        46,
        jaw="lower",
        occlusal_direction_lps=pose[:3, 2],
    )
    np.testing.assert_array_equal(moved.faces, ref.faces)
    np.testing.assert_allclose(moved.vertices_lps, frames.apply(pose, ref.vertices_lps), atol=1e-10)


@pytest.mark.parametrize("axis_fixed", (0, 1, 2))
@pytest.mark.parametrize("s1", (-1, 1))
@pytest.mark.parametrize("s2", (-1, 1))
def test_t1_all_12_edge_diagonal_18_only_cavities(axis_fixed: int, s1: int, s2: int):
    m = np.zeros((21, 13, 13), dtype=np.uint8)
    m[2:19, 3:10, 3:10] = 4
    lo_b = [2, 3, 3]
    hi_b = [18, 9, 9]
    wall = [10, 6, 6]
    cav = [10, 6, 6]
    axes = [a for a in (0, 1, 2) if a != axis_fixed]
    for ax, s in zip(axes, (s1, s2)):
        wall[ax] = lo_b[ax] if s == -1 else hi_b[ax]
        cav[ax] = wall[ax] - s
    m[tuple(cav)] = 0
    m[tuple(wall)] = 0

    res = isolate_tooth(m, np.eye(4), [6.0, 6.0, 10.0], 46, jaw="lower")
    assert res.n_components == 1
    assert res.euler_characteristic == 2
    assert res.self_intersections == 0
    assert res.enclosed_void_mm3 == pytest.approx(1.0)
    assert not res.mask.data[tuple(cav)]


@pytest.mark.parametrize("sj,si", [(1, 1), (1, -1), (-1, 1), (-1, -1)])
def test_t1_diagonal_1voxel_tunnels_consistent_across_octants_and_backends(sj: int, si: int):
    m = np.zeros((15, 11, 11), dtype=np.uint8)
    m[2:13, 3:8, 3:8] = 4  # 11x5x5 tooth block
    j0 = 3 if sj == 1 else 7
    i0 = 3 if si == 1 else 7
    for step in range(5):
        m[2 + step, j0 + sj * step, i0 + si * step] = 0

    res = isolate_tooth(m, np.eye(4), [5.0, 5.0, 10.0], 46, jaw="lower")
    assert res.n_components == 1
    assert res.euler_characteristic == 2
    assert res.self_intersections == 0
    assert res.enclosed_void_mm3 == pytest.approx(3.0)

    if mesh_offset.vtk_available():
        box = ndi.find_objects(res.mask.data, max_label=1)[0]
        ext = ndi.binary_fill_holes(res.mask.data[box], structure=ndi.generate_binary_structure(3, 1))
        padded = np.pad(ext.T, 1)
        phi = ndi.distance_transform_edt(~padded) - ndi.distance_transform_edt(padded)
        for backend in ("marching_tets", "flying_edges"):
            iso = mesh_offset.iso_surface(phi.copy(), 1.0, np.full(3, -1.0), method=backend)
            qc = mesh_topology_report(iso.vertices, iso.faces)
            assert qc.is_closed_manifold and qc.n_components == 1 and qc.euler_characteristic == 2
            assert self_intersections(iso.vertices, iso.faces, check_patch=True)[0] == 0


# ---------------------------------------------------------------------------
# T-2: Physical anisotropic EDT without axial shrinkage or apex landmark bias
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "width,spacing,min_vol_ratio",
    [
        (3, (0.2, 0.2, 1.0), 0.98),
        (3, (0.2, 0.2, 2.0), 0.98),
        (2, (0.2, 0.2, 1.0), 0.97),
        (2, (0.2, 0.2, 2.0), 0.97),
        (1, (0.2, 0.2, 2.0), 0.90),  # 1-voxel tapered apical root tip on 3x3 crown
        (2, (0.2, 0.31, 1.7), 0.97),
    ],
)
def test_t2_anisotropic_thin_root_preserves_exact_apex_tip_and_so3(width, spacing, min_vol_ratio):
    m = np.zeros((21, 11, 11), dtype=np.uint8)
    if width == 1:
        m[5:19, 4:7, 4:7] = 4
        m[2:5, 5:6, 5:6] = 4  # 1x1x3 sharp apical tip
        seed_ijk = (5.0, 5.0, 10.0)
    else:
        m[2:19, 4 : 4 + width, 4 : 4 + width] = 4
        seed_ijk = (4.0, 4.0, 10.0)

    aff = np.diag([*spacing, 1.0])
    ref = isolate_tooth(m, aff, frames.apply(aff, seed_ijk), 46, jaw="lower")
    true_apex_z = 1.5 * spacing[2]
    true_tip_z = 18.5 * spacing[2]
    assert ref.apex_lps[2] == pytest.approx(true_apex_z, abs=1e-11)
    assert ref.crown_tip_lps[2] == pytest.approx(true_tip_z, abs=1e-11)
    assert np.linalg.norm(ref.crown_tip_lps - ref.apex_lps) == pytest.approx(17.0 * spacing[2], abs=1e-11)
    assert ref.mesh_volume_mm3 / ref.volume_mm3 >= min_vol_ratio

    pose = _rigid(253, (120.0, -210.0, 85.0))
    grid = pose @ aff
    moved = isolate_tooth(
        m,
        grid,
        frames.apply(grid, seed_ijk),
        46,
        jaw="lower",
        occlusal_direction_lps=pose[:3, 2],
    )
    np.testing.assert_array_equal(moved.faces, ref.faces)
    np.testing.assert_allclose(moved.apex_lps, frames.apply(pose, ref.apex_lps)[0], atol=1e-10)
    np.testing.assert_allclose(moved.crown_tip_lps, frames.apply(pose, ref.crown_tip_lps)[0], atol=1e-10)
    np.testing.assert_allclose(moved.vertices_lps, frames.apply(pose, ref.vertices_lps), atol=1e-10)


@pytest.mark.parametrize("ratio", (1.0 + 2e-6, 1.008))
def test_t2_near_isotropic_jitter_keeps_1x_grid_without_face_explosion(ratio: float):
    m = np.zeros((17, 13, 13), dtype=np.uint8)
    m[3:14, 4:9, 4:9] = 4
    seed_ijk = (6.0, 6.0, 8.0)
    aff_iso = np.diag([0.2, 0.2, 0.2, 1.0])
    aff_jit = np.diag([0.2, 0.2, 0.2 * ratio, 1.0])
    iso = isolate_tooth(m, aff_iso, frames.apply(aff_iso, seed_ijk), 46, jaw="lower")
    jit = isolate_tooth(m, aff_jit, frames.apply(aff_jit, seed_ijk), 46, jaw="lower")
    assert len(jit.faces) == len(iso.faces)
    np.testing.assert_array_equal(jit.faces, iso.faces)


def test_t2_threshold_101_rounding_stability_under_se3():
    m = np.zeros((21, 11, 11), dtype=np.uint8)
    m[2:19, 4:6, 4:6] = 4
    seed_ijk = (4.0, 4.0, 10.0)
    counts_by_sz = {}
    for sz in (0.20199999, 0.202, 0.20200001):
        aff = np.diag([0.2, 0.2, sz, 1.0])
        ref = isolate_tooth(m, aff, frames.apply(aff, seed_ijk), 46, jaw="lower")
        counts = {len(ref.faces)}
        for seed in range(10):
            pose = _rigid(seed, (30.0, -40.0, 50.0))
            grid = pose @ aff
            mov = isolate_tooth(
                m, grid, frames.apply(grid, seed_ijk), 46, jaw="lower", occlusal_direction_lps=pose[:3, 2]
            )
            counts.add(len(mov.faces))
        assert len(counts) == 1, f"sz={sz} flipped across SE(3): {counts}"
        counts_by_sz[sz] = next(iter(counts))
    assert counts_by_sz[0.202] == counts_by_sz[0.20199999] < counts_by_sz[0.20200001]


# ---------------------------------------------------------------------------
# P-1: min_wall_mm excludes cylindrical drain bore wall from outside triangles
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "wall_mm,base_mm",
    [
        (0.9, 4.0),
        (1.5, 5.0),
        (2.5, 8.0),
    ],
)
def test_p1_min_wall_excludes_drain_bore_shortcut_and_is_so3_invariant(wall_mm: float, base_mm: float):
    v0 = np.array([[0.0, 0.0, 0.0], [9.0, 0.0, 0.0], [9.0, 9.0, 0.0], [0.0, 9.0, 0.0]])
    f0 = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    ref = hollow_print_model(v0, f0, wall_mm=wall_mm, base_offset_mm=base_mm)
    # Old drain-wall diagonal shortcut was hypot(s, wall - s) (~0.76 * wall).
    shortcut = math.hypot(ref.spacing_mm, wall_mm - ref.spacing_mm)
    assert ref.min_wall_mm > shortcut + 0.1 * wall_mm
    assert ref.min_wall_mm == pytest.approx(wall_mm, abs=0.05)

    pose = _rigid(51 + int(wall_mm * 10), (40.0, -65.0, 30.0))
    moved = hollow_print_model(frames.apply(pose, v0), f0, wall_mm=wall_mm, base_offset_mm=base_mm)
    assert moved.min_wall_mm == pytest.approx(ref.min_wall_mm, abs=1e-10)


# ---------------------------------------------------------------------------
# P-2: decimate_quadric SO(3)+SE(3) stability & smooth C^1 mesa iso_surface
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "smooth_iterations,seed",
    [(0, s) for s in (1, 7, 13, 21, 37, 42, 55, 88)] + [(2, s) for s in (1, 7, 37, 88)],
)
def test_p2_decimate_so3_se3_zero_self_intersections_and_equivariance(smooth_iterations: int, seed: int):
    v0 = np.array([[0.0, 0.0, 0.0], [9.0, 0.0, 0.0], [9.0, 9.0, 0.0], [0.0, 9.0, 0.0]])
    f0 = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    ref = hollow_print_model(
        v0,
        f0,
        wall_mm=1.5,
        base_offset_mm=5.0,
        smooth_iterations=smooth_iterations,
        decimate_fraction=0.3,
    )
    assert ref.self_intersections == 0
    assert self_intersections(ref.vertices_lps, ref.faces, check_patch=True)[0] == 0

    pose = _rigid(seed, (70.0, -110.0, 95.0))
    moved = hollow_print_model(
        frames.apply(pose, v0),
        f0,
        wall_mm=1.5,
        base_offset_mm=5.0,
        smooth_iterations=smooth_iterations,
        decimate_fraction=0.3,
    )
    assert moved.self_intersections == 0
    assert moved.topology.euler_characteristic == 2 and moved.topology.n_components == 1
    assert self_intersections(moved.vertices_lps, moved.faces, check_patch=True)[0] == 0
    ref_in_pose = frames.apply(pose, ref.vertices_lps)
    surf_hd = max(
        float(mesh_offset.unsigned_distance_to_mesh(ref_in_pose, ref.faces, moved.vertices_lps).max()),
        float(mesh_offset.unsigned_distance_to_mesh(moved.vertices_lps, moved.faces, ref_in_pose).max()),
    )
    hd_tol = 0.04 if mesh_offset.vtk_available() else 0.65 * ref.spacing_mm
    wall_tol = 0.02 if mesh_offset.vtk_available() else 0.15
    assert surf_hd <= hd_tol
    assert moved.min_wall_mm == pytest.approx(ref.min_wall_mm, abs=wall_tol)


@pytest.mark.parametrize("base_offset_mm", (4.0, 0.20))
def test_p2_smooth_c1_mesa_iso_surface_zero_self_intersections(base_offset_mm: float):
    def mesa_z(xx, yy):
        r = np.hypot(xx - 7.0, yy - 7.0)
        return np.where(r >= 4.5, 0.0, 6.0 * np.cos(0.5 * np.pi * r / 4.5) ** 2)

    vm, fm = _make_grid_surface(15, 15, 14.0, 14.0, mesa_z)
    ref = hollow_print_model(vm, fm, wall_mm=1.2, base_offset_mm=base_offset_mm)
    assert ref.self_intersections == 0
    assert ref.topology.is_closed_manifold
    assert ref.topology.euler_characteristic == 2
    assert ref.topology.n_components == 1
    assert self_intersections(ref.vertices_lps, ref.faces, check_patch=True)[0] == 0
    # Flat skirt must not be amputated even at shallow base_offset_mm = 0.20 mm.
    np.testing.assert_allclose(np.ptp(ref.vertices_lps[:, :2], axis=0), [14.0, 14.0], atol=ref.spacing_mm)

    if base_offset_mm == 4.0:
        pose = _rigid(77, (55.0, -85.0, 42.0))
        moved = hollow_print_model(frames.apply(pose, vm), fm, wall_mm=1.2, base_offset_mm=base_offset_mm)
        assert moved.self_intersections == 0
        assert self_intersections(moved.vertices_lps, moved.faces, check_patch=True)[0] == 0
        ref_in_pose = frames.apply(pose, ref.vertices_lps)
        surf_hd = max(
            float(mesh_offset.unsigned_distance_to_mesh(ref_in_pose, ref.faces, moved.vertices_lps).max()),
            float(mesh_offset.unsigned_distance_to_mesh(moved.vertices_lps, moved.faces, ref_in_pose).max()),
        )
        assert surf_hd <= (0.04 if mesh_offset.vtk_available() else 0.65 * ref.spacing_mm)


# ---------------------------------------------------------------------------
# P-3: _frame SO(3) orientation invariance on curved saddle rims & tied radii
# ---------------------------------------------------------------------------
def test_p3_deep_and_gentle_saddle_rims_so3_equivariant():
    v8, f8 = _make_grid_surface(9, 9, 8.0, 8.0, lambda x, y: 0.45 * ((x - 4.0) ** 2 - (y - 4.0) ** 2))
    fr_ref = _frame(v8, f8, None)
    assert np.linalg.det(fr_ref[:3, :3]) == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(fr_ref[:3, 2], [0.0, 0.0, 1.0], atol=1e-12)
    for seed in range(20):
        pose = _rigid(seed + 450, (10.0, -20.0, 30.0))
        fr_mov = _frame(frames.apply(pose, v8), f8, None)
        assert np.linalg.det(fr_mov[:3, :3]) == pytest.approx(1.0, abs=1e-12)
        rot_back = pose[:3, :3].T @ fr_mov[:3, :3]
        np.testing.assert_allclose(rot_back[:, 2], fr_ref[:3, 2], atol=1e-11)
        assert abs(float(rot_back[:, 0] @ fr_ref[:3, 0])) == pytest.approx(1.0, abs=1e-11)

    v12, f12 = _make_grid_surface(11, 11, 12.0, 12.0, lambda x, y: 0.20 * ((x - 6.0) ** 2 - (y - 6.0) ** 2))
    t0 = _rigid(450, (10.0, -20.0, 30.0))
    t4 = _rigid(454, (10.0, -20.0, 30.0))
    m0 = hollow_print_model(frames.apply(t0, v12), f12, wall_mm=1.2, base_offset_mm=6.0)
    m4 = hollow_print_model(frames.apply(t4, v12), f12, wall_mm=1.2, base_offset_mm=6.0)
    assert m0.self_intersections == m4.self_intersections == 0
    v0_back = frames.apply(frames.inverse_rigid(t0), m0.vertices_lps)
    v4_back = frames.apply(frames.inverse_rigid(t4), m4.vertices_lps)
    surf_hd = max(
        float(mesh_offset.unsigned_distance_to_mesh(v0_back, m0.faces, v4_back).max()),
        float(mesh_offset.unsigned_distance_to_mesh(v4_back, m4.faces, v0_back).max()),
    )
    assert surf_hd <= (0.04 if mesh_offset.vtk_available() else 0.65 * m0.spacing_mm)


@pytest.mark.parametrize("delta", (1e-12, 1e-15, 0.0))
def test_p3_near_tied_radii_zero_x_axis_flips_under_so3(delta: float):
    th = np.array([0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi])
    r_arr = np.array([7.0 * (1.0 - delta), 7.0, 7.0 * 0.99, 7.0 * 0.99])
    vt = np.column_stack([r_arr * np.cos(th), r_arr * np.sin(th), np.zeros(4)])
    for _ in range(10):
        c = vt.mean(axis=0)
        r0, r1 = np.linalg.norm(vt[0] - c), np.linalg.norm(vt[1] - c)
        vt[0] = c + (vt[0] - c) * (r1 * (1.0 - delta) / r0)
    ft = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)

    fr_ref = _frame(vt, ft, None)
    for seed in range(50):
        pose = _rigid(seed + 600, (100.0, -200.0, 300.0))
        fr_mov = _frame(frames.apply(pose, vt), ft, None)
        np.testing.assert_allclose(pose[:3, :3].T @ fr_mov[:3, :3], fr_ref[:3, :3], atol=1e-11)


def _angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    na = a / np.linalg.norm(a)
    nb = b / np.linalg.norm(b)
    return float(np.degrees(np.arccos(np.clip(float(na @ nb), -1.0, 1.0))))


def _surface_hausdorff_mm(v_a: np.ndarray, f_a: np.ndarray, v_b: np.ndarray, f_b: np.ndarray) -> float:
    return max(
        float(mesh_offset.unsigned_distance_to_mesh(v_a, f_a, v_b).max()),
        float(mesh_offset.unsigned_distance_to_mesh(v_b, f_b, v_a).max()),
    )


def _asymmetric_mesa_15x19():
    def mesa_z(xx, yy):
        r = np.hypot(xx - 7.0, yy - 7.0)
        return np.where(r >= 4.5, 0.0, 6.0 * np.cos(0.5 * np.pi * r / 4.5) ** 2)

    return _make_grid_surface(15, 19, 14.0, 18.0, mesa_z)


def test_p3r_vertex_and_face_permutation_invariance():
    vm, fm = _asymmetric_mesa_15x19()
    fr_ref = _frame(vm, fm, None)
    m_ref = hollow_print_model(vm, fm, wall_mm=1.5, base_offset_mm=4.0)

    for seed in (11, 29, 73):
        rng = np.random.default_rng(seed)
        perm_v = rng.permutation(len(vm))
        inv_v = np.empty_like(perm_v)
        inv_v[perm_v] = np.arange(len(vm))
        perm_f = rng.permutation(len(fm))
        v_p = vm[perm_v]
        f_p = inv_v[fm[perm_f]]
        shifts = rng.integers(0, 3, size=len(f_p))
        for k in (1, 2):
            sel = shifts == k
            f_p[sel] = np.roll(f_p[sel], k, axis=1)

        fr_p = _frame(v_p, f_p, None)
        assert _angle_deg(fr_ref[:3, 2], fr_p[:3, 2]) == pytest.approx(0.0, abs=1e-11)
        assert _angle_deg(fr_ref[:3, 0], fr_p[:3, 0]) == pytest.approx(0.0, abs=1e-11)
        np.testing.assert_allclose(fr_p, fr_ref, atol=1e-12)

        m_p = hollow_print_model(v_p, f_p, wall_mm=1.5, base_offset_mm=4.0)
        assert _surface_hausdorff_mm(m_ref.vertices_lps, m_ref.faces, m_p.vertices_lps, m_p.faces) == pytest.approx(
            0.0, abs=1e-11
        )
        assert m_p.min_wall_mm == pytest.approx(m_ref.min_wall_mm, abs=1e-12)


def test_p3r_prepare_open_ios_duplicate_vertices_se3_1000mm():
    vm, fm = _asymmetric_mesa_15x19()
    # Inject duplicate vertices so ios_close._weld_exact runs np.unique(v, axis=0)
    # and sorts vertices lexicographically by rotated+translated LPS coordinates.
    dup_ids = np.array([0, 17, 64, 142, 284], dtype=np.int64)
    v_dup = np.vstack([vm, vm[dup_ids]])
    f_dup = fm.copy()
    for new_idx, old_idx in enumerate(dup_ids, start=len(vm)):
        hits = np.argwhere(f_dup == old_idx)
        if len(hits):
            r0, c0 = hits[0]
            f_dup[r0, c0] = new_idx

    from ivn import ios_close

    v_welded_ref, f_welded_ref, _ = ios_close._weld_exact(v_dup, f_dup)
    fr_ref = _frame(v_welded_ref, f_welded_ref, None)
    m_ref = hollow_print_model(
        v_dup,
        f_dup,
        wall_mm=1.5,
        base_offset_mm=4.0,
        smooth_iterations=1,
        decimate_fraction=0.05,
        prepare_open_ios=True,
    )
    assert m_ref.self_intersections == 0

    for seed in (263, 301, 419, 577, 811):
        pose = _rigid(seed, (1000.0, -1000.0, 1000.0))
        v_pose = frames.apply(pose, v_dup)
        v_welded_mov, f_welded_mov, _ = ios_close._weld_exact(v_pose, f_dup)
        fr_mov = _frame(v_welded_mov, f_welded_mov, None)
        x_mov_back = pose[:3, :3].T @ fr_mov[:3, 0]
        z_mov_back = pose[:3, :3].T @ fr_mov[:3, 2]
        assert _angle_deg(fr_ref[:3, 2], z_mov_back) < 1e-4
        assert _angle_deg(fr_ref[:3, 0], x_mov_back) < 1e-4

        m_mov = hollow_print_model(
            v_pose,
            f_dup,
            wall_mm=1.5,
            base_offset_mm=4.0,
            smooth_iterations=1,
            decimate_fraction=0.05,
            prepare_open_ios=True,
        )
        assert m_mov.self_intersections == 0
        ref_in_pose = frames.apply(pose, m_ref.vertices_lps)
        surf_hd = _surface_hausdorff_mm(ref_in_pose, m_ref.faces, m_mov.vertices_lps, m_mov.faces)
        assert surf_hd <= 0.1


def _permute_vf(v: np.ndarray, f: np.ndarray, seed: int):
    rng = np.random.default_rng(seed)
    pv = rng.permutation(len(v))
    inv = np.empty_like(pv)
    inv[pv] = np.arange(len(v))
    vp = v[pv]
    fp = inv[f[rng.permutation(len(f))]]
    shifts = rng.integers(0, 3, size=len(fp))
    for k in (1, 2):
        sel = shifts == k
        fp[sel] = np.roll(fp[sel], -k, axis=1)
    return vp, fp


def _area_centroid(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    tri = v[f]
    w = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    return (w[:, None] * tri.mean(axis=1)).sum(axis=0) / float(w.sum())


def _fan_disk(r_fn, n: int = 48):
    ks = np.arange(n)
    th = 2.0 * np.pi * ks / n
    rs = r_fn(th, ks)
    v = np.vstack([[0.0, 0.0, 0.0], np.column_stack([rs * np.cos(th), rs * np.sin(th), np.zeros(n)])])
    f = np.array([[0, 1 + k, 1 + (k + 1) % n] for k in range(n)], dtype=np.int64)
    return v, f


@pytest.mark.parametrize("shape_kind", ("saddle_11x11", "flat_15x19"))
def test_p3r_symmetric_saddle_11x11_and_flat_15x19_perm_and_dup_se3(shape_kind: str):
    if shape_kind == "saddle_11x11":
        vs, fs = _make_grid_surface(11, 11, 12.0, 12.0, lambda x, y: 0.20 * ((x - 6.0) ** 2 - (y - 6.0) ** 2))
    else:
        vs, fs = _make_grid_surface(15, 19, 14.0, 18.0)

    fr0 = _frame(vs, fs, None)
    for seed in (2530, 2531, 2532):
        vp, fp = _permute_vf(vs, fs, seed)
        frp = _frame(vp, fp, None)
        assert _angle_deg(fr0[:3, 2], frp[:3, 2]) == pytest.approx(0.0, abs=1e-11)
        assert _angle_deg(fr0[:3, 0], frp[:3, 0]) == pytest.approx(0.0, abs=1e-11)

    v_dup = np.vstack([vs, vs[0:1]])
    f_dup = fs.copy()
    f_dup[0, 0] = len(vs)
    m_ref = hollow_print_model(
        v_dup,
        f_dup,
        wall_mm=1.5,
        base_offset_mm=4.0,
        smooth_iterations=1,
        decimate_fraction=0.05,
        prepare_open_ios=True,
    )
    assert m_ref.self_intersections == 0

    vp_dup, fp_dup = _permute_vf(v_dup, f_dup, 2531)
    m_perm = hollow_print_model(
        vp_dup,
        fp_dup,
        wall_mm=1.5,
        base_offset_mm=4.0,
        smooth_iterations=1,
        decimate_fraction=0.05,
        prepare_open_ios=True,
    )
    assert _surface_hausdorff_mm(m_ref.vertices_lps, m_ref.faces, m_perm.vertices_lps, m_perm.faces) < 1e-10

    for seed in (263, 419, 811):
        pose = _rigid(seed, (1000.0, -1000.0, 1000.0))
        m_mov = hollow_print_model(
            frames.apply(pose, v_dup),
            f_dup,
            wall_mm=1.5,
            base_offset_mm=4.0,
            smooth_iterations=1,
            decimate_fraction=0.05,
            prepare_open_ios=True,
        )
        assert m_mov.self_intersections == 0
        ref_in_pose = frames.apply(pose, m_ref.vertices_lps)
        surf_hd = _surface_hausdorff_mm(ref_in_pose, m_ref.faces, m_mov.vertices_lps, m_mov.faces)
        # vtkFlyingEdges3D is axis-symmetric (<= 0.06 mm even after 5% decimate);
        # pure-Python marching_tets uses Kuhn's (0,0,0)->(1,1,1) diagonal (<= 0.65 * spacing_mm).
        assert surf_hd <= (0.08 if mesh_offset.vtk_available() else 0.65 * m_ref.spacing_mm)
        # Drain position & area-weighted shell centroid stay symmetry-invariant in BOTH backends.
        c_ref = frames.apply(pose, _area_centroid(m_ref.vertices_lps, m_ref.faces))[0]
        c_mov = _area_centroid(m_mov.vertices_lps, m_mov.faces)
        assert np.linalg.norm(c_mov - c_ref) < 0.05
        assert m_mov.topology.signed_volume == pytest.approx(m_ref.topology.signed_volume, rel=0.01)


def test_p3r_cn_circle_near_c3_and_closed_octahedron_zero_index_bias():
    families = [
        ("C2", *_fan_disk(lambda th, ks: 9.0 + 1.5 * np.cos(2.0 * th))),
        ("C3", *_fan_disk(lambda th, ks: 9.0 + 1.5 * np.cos(3.0 * th))),
        ("C4", *_fan_disk(lambda th, ks: 9.0 + 1.5 * np.cos(4.0 * th))),
        ("circle", *_fan_disk(lambda th, ks: np.full_like(th, 9.0))),
        ("C3_eps", *_fan_disk(lambda th, ks: 9.0 + 1.5 * np.cos(3.0 * th) + np.where(ks == 3, 1e-4, 0.0))),
    ]
    for name, vf, ff in families:
        fr0 = _frame(vf, ff, None)
        for seed in range(2530, 2546):
            vp, fp = _permute_vf(vf, ff, seed)
            frp = _frame(vp, fp, None)
            assert _angle_deg(fr0[:3, 2], frp[:3, 2]) < 1e-10, name
            assert _angle_deg(fr0[:3, 0], frp[:3, 0]) < 1e-7, name
        if name == "C3_eps":
            for seed in (263, 419):
                pose = _rigid(seed, (1000.0, -1000.0, 1000.0))
                frm = _frame(frames.apply(pose, vf), ff, None)
                assert _angle_deg(fr0[:3, 0], pose[:3, :3].T @ frm[:3, 0]) < 1e-5

    v_oct = np.array([[8, 0, 0], [-8, 0, 0], [0, 8, 0], [0, -8, 0], [0, 0, 8], [0, 0, -8]], dtype=float)
    f_oct = np.array(
        [[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]],
        dtype=np.int64,
    )
    fr_oct = _frame(v_oct, f_oct, None)
    for seed in range(2530, 2562):
        vp, fp = _permute_vf(v_oct, f_oct, seed)
        frp = _frame(vp, fp, None)
        assert _angle_deg(fr_oct[:3, 2], frp[:3, 2]) == pytest.approx(0.0, abs=1e-11)
        assert _angle_deg(fr_oct[:3, 0], frp[:3, 0]) == pytest.approx(0.0, abs=1e-11)


def _make_bimodal_horseshoe(asym: bool):
    """U-arch with two tied posterior molar pads straddling an empty tongue space (len(near) == 2)."""
    nu, nt = 37, 9
    us = np.linspace(-1.9, 1.9, nu)
    ts = np.linspace(-1.0, 1.0, nt)
    uu, tt = np.meshgrid(us, ts, indexing="ij")
    hw = 3.2 + 2.3 * (np.sin(0.85 * uu) ** 4)
    cx = 13.5 * np.sin(uu) + (1.4 * (np.cos(0.8 * uu) ** 3) if asym else 0.0)
    cy = 15.0 * np.cos(uu)
    xx = cx + tt * hw * np.sin(uu)
    yy = cy + tt * hw * np.cos(uu)
    zz = 3.0 * (1.0 - tt * tt) + (1.5 * np.sin(uu) * (1.0 - tt * tt) if asym else 0.0)
    v = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])
    faces = []
    for i in range(nu - 1):
        for j in range(nt - 1):
            a = i * nt + j
            faces.extend([[a, a + nt, a + nt + 1], [a, a + nt + 1, a + 1]])
    return v, np.asarray(faces, dtype=np.int64)


@pytest.mark.parametrize("asym", (False, True))
def test_p3r2_bimodal_horseshoe_d1_and_asymmetric_se3_drain_stability(asym: bool):
    vh, fh = _make_bimodal_horseshoe(asym)
    v_dup = np.vstack([vh, vh[0:1]])
    f_dup = fh.copy()
    f_dup[0, 0] = len(vh)

    m_ref = hollow_print_model(
        v_dup,
        f_dup,
        wall_mm=1.5,
        base_offset_mm=4.0,
        smooth_iterations=1,
        decimate_fraction=0.05,
        prepare_open_ios=True,
    )
    assert m_ref.self_intersections == 0
    c_ref = _area_centroid(m_ref.vertices_lps, m_ref.faces)

    vp_dup, fp_dup = _permute_vf(v_dup, f_dup, 2531)
    m_perm = hollow_print_model(
        vp_dup,
        fp_dup,
        wall_mm=1.5,
        base_offset_mm=4.0,
        smooth_iterations=1,
        decimate_fraction=0.05,
        prepare_open_ios=True,
    )
    assert _surface_hausdorff_mm(m_ref.vertices_lps, m_ref.faces, m_perm.vertices_lps, m_perm.faces) < 1e-10

    for seed in (263, 301, 419, 577, 811):
        pose = _rigid(seed, (1000.0, -1000.0, 1000.0))
        m_mov = hollow_print_model(
            frames.apply(pose, v_dup),
            f_dup,
            wall_mm=1.5,
            base_offset_mm=4.0,
            smooth_iterations=1,
            decimate_fraction=0.05,
            prepare_open_ios=True,
        )
        assert m_mov.self_intersections == 0
        ref_in_pose = frames.apply(pose, m_ref.vertices_lps)
        surf_hd = _surface_hausdorff_mm(ref_in_pose, m_ref.faces, m_mov.vertices_lps, m_mov.faces)
        assert surf_hd <= 0.05
        c_mov = _area_centroid(m_mov.vertices_lps, m_mov.faces)
        assert np.linalg.norm(c_mov - frames.apply(pose, c_ref)[0]) < 0.02
