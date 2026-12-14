"""V2-02 analytic regressions in CBCT_LPS, mm."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ivn.crown import CollisionSettings, CrownError, resolve_collisions_bsr
from ivn.crown_bottom import CervicalJoin
from ivn.crown_eval import ThicknessProfile, measure_mesh_contacts
from ivn.crown_tibase import CrownTiBaseError, _clip_below, carve_meshes
from ivn.frames import apply, assert_rigid
from ivn.mesh_ops import mesh_topology_report
from tests.margin_line_meshes import revolve
from tests.test_crown_eval import box, config


def _pose(seed):
    pose = np.eye(4)
    pose[:3, :3] = Rotation.random(random_state=seed).as_matrix()
    pose[:3, 3] = [35, 21, -49]
    assert_rigid(pose)
    return pose


@pytest.mark.parametrize("seed", [3, 20, 63])
def test_label_state_offset_and_rotated_box_gap(seed):
    pose = _pose(seed)
    v, f = box((-1, -1, -1), (1, 1, 1))

    def placed(x):
        return apply(pose, v + [x, 0, 0]), f

    def measure(labels, shift=0):
        return measure_mesh_contacts(placed(shift), {1: placed(2.1), 2: placed(-2)},
                                     compute_contact=labels, offset_mm=0.2)

    a = measure({1: True})[1]
    assert a.half_offset_mm == 0.1
    assert a.surface_distance_mm == pytest.approx(0.1)
    assert a.offset_clearance_mm == pytest.approx(-0.1)
    assert a.max_penetration_mm == 0
    both = measure({1: True, 2: True})
    assert both == measure({2: True, 1: True})
    assert a == both[1] and both[2].signed_clearance_mm == 0
    off = measure({1: False, 9: True}, shift=0.2)
    assert off[1].status == "DISABLED" and off[9].status == "MISSING_ID"
    assert off[1].compute_contact is False and off[9].compute_contact is None
    assert all(m.max_penetration_mm is None and m.signed_clearance_mm is None for m in off.values())
    moved = measure({1: True}, shift=0.2)[1]
    assert moved.signed_clearance_mm == pytest.approx(-0.1)
    assert moved.max_penetration_mm == pytest.approx(0.1)
    assert moved.surface_distance_mm == 0


def test_open_triangles_face_interior_and_crossing_have_unsigned_distance_only():
    f = np.array([[0, 1, 2]])
    a = (np.array([[-3, -3, 0], [3, -3, 0], [0, 3, 0]]), f)
    b = np.array([[0, 0, 0.3], [0.1, 0, 1.2], [-0.1, 0, 1.2]])
    measured = measure_mesh_contacts(a, {1: (b, f), 2: (b - [0, 0, 0.5], f)},
                                     compute_contact={1: True, 2: True}, offset_mm=0)
    assert measured[1].surface_distance_mm == pytest.approx(0.3)
    assert measured[2].surface_distance_mm == 0
    for m in measured.values():
        assert m.status == "OPEN_SURFACE" and m.signed_clearance_mm is m.max_penetration_mm is None


def _carve(a, b, op):
    return carve_meshes(*a, *b, op=op, tolerance_mm=0.05, spacing_mm=0.1)


@pytest.mark.parametrize("backend", ["vtk_boolean", "vtk_loop"])
def test_hollow_operand_classifies_each_disconnected_shell(backend):
    outer, faces = box((-4,) * 3, (4,) * 3)
    cavity, _ = box((-2,) * 3, (2,) * 3)
    hollow = np.vstack((outer, cavity)), np.vstack((faces, faces[:, ::-1] + 8))
    cube, _ = box((2.5,) * 3, (3.5,) * 3)
    # One unit cube is in material and one is in the void.
    pair = np.vstack((cube, cube - 3)), np.vstack((faces, faces + 8))
    for op, count, volume in [(0, 3, 449), (1, 1, 1), (2, 3, 447), (3, 1, 1)]:
        result = carve_meshes(*hollow, *pair, op=op, backend=backend, tolerance_mm=0.05, spacing_mm=0.1)
        assert result.n_components == count
        assert result.volume_mm3 == pytest.approx(volume)


def test_intaglio_samples_keep_exact_occlusal_wall_and_material_limit():
    v, f = revolve([(0, 0), (3, 0), (3, 1), (3, 5), (0, 5)], 24)
    base, bf = revolve([(0, 0), (2, 0), (2, 2), (2.95, 3), (0, 3)], 24)
    dome = base[:-1].copy()
    dome[:, 2] = 4 - dome[:, 2]
    join = CervicalJoin(np.flatnonzero(v[f, 2].min(axis=1) >= 1), dome, bf[:120])
    profile = ThicknessProfile(dome[-24:], np.array([0, 0, 1]), 0.04, 0.04, 0.7, 1)
    settings = CollisionSettings([0, 0, 1], [[0, 0, 4], [0.25, 0, 4]], config(), profile, cervical_join=join)
    for height, expected in [(5.1, 1.0), (4.99, 0.99)]:
        opposing = box((-1, -1, height), (1, 1, 6))
        result = resolve_collisions_bsr((v, f), [], opposing_mesh=opposing, settings=settings)
        assert result.join_audit.min_sampled_wall_mm == pytest.approx(expected)
    with pytest.raises(CrownError, match="wall"):
        resolve_collisions_bsr((v, f), [], opposing_mesh=opposing,
                               settings=replace(settings, profile=replace(profile, occlusal_mm=1.0)))


@pytest.mark.parametrize("op,euler,volume", [(0, 2, 64), (1, 2, 8), (2, 4, 56)])
def test_meshcut_nested_orders_and_workers(op, euler, volume):
    a, b = box((-2,)*3, (2,)*3), box((-1,)*3, (1,)*3)
    ref = _carve(a, b, op)
    assert ref.euler == euler and ref.volume_mm3 == pytest.approx(volume)
    with ThreadPoolExecutor(2) as pool:
        for result in pool.map(lambda _: _carve(b, a, 3 if op == 2 else op), range(3)):
            np.testing.assert_array_equal(result.vertices, ref.vertices)
            np.testing.assert_array_equal(result.faces, ref.faces)
            assert (result.euler, result.volume_mm3) == (ref.euler, ref.volume_mm3)
    with pytest.raises(CrownTiBaseError, match="Boolean"):
        _carve(b, a, 2)


def test_disjoint_and_coplanar_and_edge_contacts():
    v, f = box((0,)*3, (2,)*3)
    a = v, f
    for shift in ([2, 0, 0], [2, 2, 0]):
        b = (v + shift, f)
        for first, second in ((a, b), (b, a)):
            with pytest.raises(CrownTiBaseError, match="MeshCut"):
                _carve(first, second, 0)
            assert _carve(first, second, 2).volume_mm3 == 8
    for b in ((v + 5, f), a):
        for first, second in ((a, b), (b, a)):
            out = _carve(first, second, 0)
            assert (out.euler, out.volume_mm3) == ((2, 8) if b is a else (4, 16))


def test_planecut_section_is_invariant_to_face_order():
    v, f = box((0,)*3, (2,)*3)
    for tri in (v[f], v[f[::-1]], v[np.roll(f, 1, axis=1)]):
        soup, segments = _clip_below(tri, 1)
        assert soup[:, :, 2].max() == 1
        assert np.linalg.norm(segments[:, 1] - segments[:, 0], axis=1).sum() == pytest.approx(8)
        assert len(_clip_below(tri, 0)[1]) == 4  # basal square is retained by z <= 0
    with pytest.raises(CrownTiBaseError, match="PlaneCut"):
        _clip_below(v[f], np.nan)


@pytest.mark.parametrize("seed", [12, 88])
def test_adjust_then_stitch_7_to_11_and_recheck(seed):
    pose = _pose(seed)
    axis = pose[:3, 2]
    v, f = revolve([(0, 0), (3, 0), (3, 1), (3, 5), (0, 5)], 11)
    base, bf = revolve([(0, 0), (2.5, 0), (2.5, 1), (0, 1)], 7)
    top = np.flatnonzero(v[f, 2].min(axis=1) >= 1)
    join = CervicalJoin(top, apply(pose, base[:8]), bf[:7])
    ring = apply(pose, base[1:8])
    profile = ThicknessProfile(ring, axis, 0.3, 0.5, 0.7, 1)
    settings = CollisionSettings(axis, apply(pose, [[0, 0, 3]]), config(), profile, pose[:3, 0],
                                 cervical_join=join)
    ov, of = box((-1, -1, 4.901), (1, 1, 6))
    crown, opposing = (apply(pose, v), f), (apply(pose, ov), of)
    result = resolve_collisions_bsr(crown, [], opposing_mesh=opposing, settings=settings)
    assert result.translation_mm == pytest.approx(0.1)
    assert_rigid(result.rigid_pose_lps)
    assert np.allclose(result.rigid_pose_lps[:3, 3], -0.1 * axis)
    assert np.allclose(result.local_deformation_lps[0], 0.1 * axis)
    np.testing.assert_array_equal(result.original_margin_lps, ring)
    assert not np.shares_memory(result.original_margin_lps, ring)
    audit = result.join_audit
    assert audit.strip_faces == 18 and audit.euler == 2
    assert mesh_topology_report(result.vertices_lps, result.faces).is_closed_manifold
    assert max(audit.reference_to_rim_mm, audit.rim_to_reference_mm) < 1e-12
    assert audit.min_sampled_wall_mm == pytest.approx(1.9)
    assert audit.max_penetration_mm == 0
    shifted = replace(join, bottom_vertices_lps=join.bottom_vertices_lps - 0.1 * axis)
    displaced = resolve_collisions_bsr(crown, [], opposing_mesh=opposing,
                                        settings=replace(settings, cervical_join=shifted))
    assert displaced.max_margin_displacement_mm == pytest.approx(0.1)
    assert displaced.join_audit.reference_to_rim_mm == pytest.approx(0.1)
    assert displaced.join_audit.rim_to_reference_mm == pytest.approx(0.1)
    bad = replace(join, bottom_vertices_lps=join.bottom_vertices_lps - 0.4 * axis)
    with pytest.raises(CrownError, match="seal limit"):
        resolve_collisions_bsr(crown, [], opposing_mesh=opposing, settings=replace(settings, cervical_join=bad))


def test_bilateral_shrink_does_not_enter_rigid_pose():
    pair = [box((-8, -5, -5), (-4.99, 5, 5)), box((4.99, -5, -5), (8, 5, 5))]
    v, f = box((-5,)*3, (5,)*3)
    for neighbours in (pair, pair[::-1]):
        result = resolve_collisions_bsr((v, f), neighbours, settings=CollisionSettings([0, 0, 1], [[0, 0, 0]], config()))
        np.testing.assert_array_equal(result.rigid_pose_lps, np.eye(4))
        assert result.shrink_fraction == pytest.approx(0.005)
        assert np.allclose(v + result.local_deformation_lps, result.vertices_lps)


@pytest.mark.parametrize("shift,error", [(0.2, "wall after join"), (-0.2, "Penetration after join")])
def test_join_alone_can_invalidate_an_initially_clear_envelope(shift, error):
    v, f = revolve([(0, 0), (3, 0), (3, 1), (3, 5), (0, 5)], 11)
    base, bf = revolve([(0, 0), (2.5, 0), (2.5, 1), (0, 1)], 7)
    top = np.flatnonzero(v[f, 2].min(axis=1) >= 1)
    profile = ThicknessProfile(base[1:8], np.array([0, 0, 1]), 0.3, 0.5, 0.7, 1)
    settings = CollisionSettings([0, 0, 1], [[0, 0, 0.8]], config(), profile)
    opposing = box((-0.5, -0.5, -1), (0.5, 0.5, -0.15))
    before = resolve_collisions_bsr((v, f), [], opposing_mesh=opposing, settings=settings)
    assert before.min_sampled_wall_mm == pytest.approx(0.8)
    join = CervicalJoin(top, base[:8] + [0, 0, shift], bf[:7])
    with pytest.raises(CrownError, match=error):
        resolve_collisions_bsr((v, f), [], opposing_mesh=opposing, settings=replace(settings, cervical_join=join))


@pytest.mark.parametrize("op,volume", [(0, 12), (1, 4), (2, 4)])
def test_coplanar_overlap_boolean_permutation(op, volume):
    v, f = box((0,)*3, (2,)*3)
    a, b = (v, f), (v + [1, 0, 0], f)
    out, swapped = _carve(a, b, op), _carve(b, a, 3 if op == 2 else op)
    assert out.euler == swapped.euler == 2
    assert out.volume_mm3 == pytest.approx(volume, abs=0.1)
    assert out.volume_mm3 == swapped.volume_mm3
    np.testing.assert_array_equal(out.faces, swapped.faces)
    np.testing.assert_array_equal(out.vertices, swapped.vertices)


@pytest.mark.parametrize("angle", [1e-5, np.pi / 4])
@pytest.mark.parametrize("gap", [0.1, 0.0, -0.1])
def test_relative_rotation_against_support_plane(angle, gap):
    a = box((-1, -3, -3), (1, 3, 3))
    v, f = box((-1,)*3, (1,)*3)
    extent = np.cos(angle) + np.sin(angle)
    b = v @ Rotation.from_euler("z", angle).as_matrix().T + [1 + extent + gap, 0, 0], f
    result = measure_mesh_contacts(a, {1: b}, compute_contact={1: True}, offset_mm=0)[1]
    assert result.signed_clearance_mm == pytest.approx(gap, abs=1e-12)
    assert result.surface_distance_mm == pytest.approx(max(0, gap), abs=1e-12)
