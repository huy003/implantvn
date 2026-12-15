"""Analytic print geometry and illustrative restoration probes for V2-37."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ivn import frames
from ivn.crown import CrownError, VirtualCrownSpec
from ivn.mesh_ops import mesh_topology_report
from ivn.mesh_qc import MeshError
from ivn.mesh_selfint import self_intersections
from ivn.print_model import clean_print_mesh, hollow_print_model
from tests.crown_tibase_meshes import z_cylinder

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "slicer" / "ImplantVN"))
from ImplantVNLib.logic.prosthetic_step import (  # noqa: E402
    ProstheticStepError, morphology_mesh, solve_draft_crown,
)


def _roof():
    return (np.array([[0., 0., 0.], [10., 0., 0.], [10., 10., 0.], [0., 10., 0.]]),
            np.array([[0, 1, 2], [0, 2, 3]]))


def _rigid(seed):
    t = np.eye(4)
    t[:3, :3] = Rotation.random(random_state=seed).as_matrix()
    t[:3, 3] = [7., -17., 31.]
    frames.assert_rigid(t)
    return t


def _verify(mesh):
    assert mesh.status == "ESTIMATED" and mesh.requires_doctor_confirmation
    v, f = mesh.vertices_lps, mesh.faces
    qc = mesh_topology_report(v, f)
    assert qc.is_closed_manifold and qc.euler_characteristic == 2 and qc.n_components == 1
    assert qc.signed_volume > 0 and qc.surface_area > 0
    assert self_intersections(v, f, check_patch=True)[0] == mesh.self_intersections == 0


def test_flat_roof_with_drain_is_hollow_in_any_pose():
    v, f = _roof()
    ref = hollow_print_model(v, f, wall_mm=1.5, base_offset_mm=6.)
    _verify(ref)
    assert np.min(ref.vertices_lps[:, 2]) == pytest.approx(-6., abs=1e-6)
    assert np.max(ref.vertices_lps[:, 2]) == pytest.approx(0., abs=1e-6)
    assert abs(ref.min_wall_mm - 1.5) < ref.spacing_mm
    # Analytic rectangular shell minus cylindrical drain in the floor.
    expected = 10**2 * 6 - 7**2 * 3 - np.pi * ref.drain_radius_mm**2 * 1.5
    assert abs(ref.topology.signed_volume - expected) < 10**2 * ref.spacing_mm
    assert ref.topology.signed_volume < 10**2 * 6 - 7**2 * 2
    t = _rigid(37)
    moved = hollow_print_model(frames.apply(t, v), f, wall_mm=1.5, base_offset_mm=6.)
    _verify(moved)
    np.testing.assert_array_equal(moved.faces, ref.faces)
    np.testing.assert_allclose(moved.vertices_lps, frames.apply(t, ref.vertices_lps), atol=1e-6, rtol=0)


@pytest.mark.parametrize("kwargs", [
    {"wall_mm": x} for x in (None, False, 0, -1, np.inf, np.nan, 30)
] + [dict(wall_mm=1., **kw) for kw in (dict(base_offset_mm=-1), dict(base_offset_mm=np.nan),
                                      dict(smooth_iterations=1.5), dict(smooth_iterations=True),
                                      dict(decimate_fraction=1.), dict(decimate_fraction=np.nan),
                                      dict(up_lps=(0, 0, 0)))])
def test_invalid_options(kwargs):
    with pytest.raises(MeshError):
        hollow_print_model(*_roof(), **kwargs)


def test_invalid_scan_and_crossing_fail_closed():
    v, f = _roof()
    for a, b in ((None, None), (v, f + 1), (v * np.nan, f), (v, np.array([[1, 1, 1]]))):
        with pytest.raises(MeshError):
            hollow_print_model(a, b, wall_mm=1.)
    crossed = np.vstack((v, [[5., 4., -1.], [5., 4., 1.], [6., 8., 1.]]))
    with pytest.raises(MeshError, match="tự giao"):
        hollow_print_model(crossed, np.vstack((f, [[4, 5, 6]])), wall_mm=1.)


def test_repair_hole_and_fragment_then_reduce_and_smooth():
    v, f = z_cylinder(4., 0., 6., sides=48)
    original = mesh_topology_report(v, f)
    dirty_v = np.vstack((v, v[f[0]] + 20))
    dirty_f = np.vstack((f[1:], np.arange(len(v), len(v) + 3)))
    fixed = clean_print_mesh(dirty_v, dirty_f, min_component_faces=2, max_boundary_edges=3,
                             smooth_iterations=1, decimate_fraction=.2)
    _verify(fixed)
    assert fixed.topology.n_faces < original.n_faces
    assert fixed.topology.signed_volume == pytest.approx(np.pi * 4**2 * 6, rel=.1)
    with pytest.raises(MeshError):
        clean_print_mesh(v, f[:5], max_boundary_edges=3)


@pytest.mark.parametrize("shape", ["square", "oval", "triangle"])
def test_morphology_dimensions_and_oriented_collision(shape):
    t = _rigid(8)
    bl, md, axis = t[:3, :3].T
    center = t[:3, 3]
    spec = VirtualCrownSpec(46, tuple(center), tuple(axis), 9., 10., 8., tuple(bl))
    v, f = morphology_mesh(spec, shape)
    local = (v - center) @ t[:3, :3]
    np.testing.assert_allclose(np.ptp(local, axis=0), [9., 10., 8.], atol=1e-10)
    assert mesh_topology_report(v, f).is_closed_manifold
    if shape == "oval":
        assert np.max((local[:, 0]/4.5)**2 + (local[:, 1]/5)**2) == pytest.approx(1.)
    else:
        span = np.ptp(local[np.isclose(local[:, 0], -4.5), 1])
        assert span == pytest.approx(10. if shape == "square" else 10./3)
    pose = SimpleNamespace(platform_lps=center + 4*axis, axis_lps=axis)
    result = solve_draft_crown(pose, np.array([center - bl, center - bl + md, center - bl - md]),
                               shape=shape, site_fdi=46, md_mm=10., bl_mm=9., height_mm=8.,
                               min_wall_mm=.5, opposing_gap_mm=-.02)
    audit = result.qc_reports["collision"]
    frames.assert_rigid(audit["rigid_pose_lps"])
    assert audit["status"] == "ESTIMATED" and audit["max_margin_displacement_mm"] == 0
    assert audit["translation_mm"] == pytest.approx(.02, abs=.005)
    assert not result.occlusal_contact.penetrating
    assert not result.mesial_contact.penetrating and not result.distal_contact.penetrating
    assert result.occlusal_contact.min_signed_distance_mm == pytest.approx(0., abs=.005)


def test_reject_invalid_template():
    with pytest.raises(ProstheticStepError):
        morphology_mesh(None, "unknown")
    bad = VirtualCrownSpec(46, (0., 0., 0.), (0., 0., -1.), 9., np.nan, 8.)
    with pytest.raises(CrownError):
        morphology_mesh(bad, "oval")


def test_two_sided_contact_shrinks_without_moving_the_collar():
    pose = SimpleNamespace(platform_lps=(1., 2., 3.), axis_lps=(0., 0., -1.))
    result = solve_draft_crown(pose, np.eye(3), site_fdi=16, shape="square", md_mm=10., bl_mm=9.,
                               height_mm=8., min_wall_mm=.5, opposing_gap_mm=.02, proximal_gap_mm=-.04)
    qc = result.qc_reports["collision"]
    assert qc["modes"] and set(qc["modes"]) == {2}
    assert qc["shrink_fraction"] == pytest.approx(1 - .995**len(qc["modes"]))
    assert qc["max_margin_displacement_mm"] == qc["translation_mm"] == 0.
    assert not result.mesial_contact.penetrating and not result.distal_contact.penetrating
