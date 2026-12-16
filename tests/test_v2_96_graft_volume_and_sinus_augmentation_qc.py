from __future__ import annotations

from collections import UserList, deque
from copy import deepcopy
from dataclasses import FrozenInstanceError, replace
import json
import math
import os
from pathlib import Path
import sys
import warnings

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT, ROOT / "slicer" / "ImplantVN"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import ivn
from ivn import frames
from ivn.geom.dicom_io import Volume
from ivn.geom.grid import LabelMap
from ivn.graft_region import (
    GraftRegionError, ParticulateGraftEstimate, estimate_particulate_graft_volume_and_mass,
)
from ivn.review import Artifact, ReviewGraph
from ivn.sinus_lift import (
    SinusLiftError, SinusLiftResult, SinusMembraneTentingQC, evaluate_sinus_membrane_tenting_qc,
)
from ImplantVNLib.logic.sinus_step import (
    SinusAugmentationQCError, plan_ridge_graft, sinus_and_graft_augmentation_summary as summary,
)


# Caller inputs for numerical tests only.
PACKING = dict(bulk_packing_fraction=0.65, overfill_factor=1.15, vial_unit_cc=0.5)
LIMITS = dict(grid_spacing_u_mm=0.5, grid_spacing_v_mm=0.75,
              max_lift_height_mm=4.0, max_membrane_slope_deg=50.0, max_tenting_aspect_ratio=0.5)


def _estimate(vertices, faces, **overrides):
    return estimate_particulate_graft_volume_and_mass(vertices, faces, **{**PACKING, **overrides})


def _qc(h, **overrides):
    return evaluate_sinus_membrane_tenting_qc(h, **{**LIMITS, "rbh_status": "CERTIFIED", **overrides})


def _real_smoke(key):
    """Run the draft ridge workflow on the local segmented CBCT, with no clinical RBH claim."""
    from ivn.mesh_offset import iso_surface_closed
    from ImplantVNLib.logic.implant_edit import estimated_view_pose
    from ImplantVNLib.logic.real_sample import get_real_bundle, real_bundle_dir

    assert (real_bundle_dir(key) / "manifest.json").is_file()
    bundle = get_real_bundle(key)
    affine = bundle.volume_affine_lps
    spacing = tuple(float(s) for s in np.linalg.norm(affine[:3, :3], axis=0))
    vol = Volume(bundle.volume_data, affine, spacing, key)
    bone = LabelMap(bundle.masks["mandible" if key == "real_lower" else "maxilla_skull"], affine)
    pose = estimated_view_pose(bundle)
    draft = plan_ridge_graft(vol, bone, pose, np.asarray(pose.platform_lps) + (6, 0, 0),
                             height_mm=3.0, thickness_mm=1.5, angle_deg=90.0)
    mask = draft.graft_mask
    assert mask.any() and not (bone.data[mask.bbox_slices] & mask.data).any()
    # Triangulate the entire cropped graft, including all disjoint components.
    phi = np.where(np.pad(mask.data.T, 1), -1.0, 1.0)
    ijk, faces, closed, chi = iso_surface_closed(
        phi, spacing_mm=1.0, origin=(0.0, 0.0, 0.0), method="marching_tets",
    )
    assert closed
    vertices = vol.index_to_lps(ijk + np.array(mask.offset_kji[::-1]) - 1)
    if np.linalg.det(affine[:3, :3]) < 0:
        faces = faces[:, ::-1]
    graft = _estimate(vertices, faces)
    assert graft.euler_characteristic == chi and graft.volume_mm3 > 0

    # Exercise the numerical grid path with ridge thickness, never certify it
    # as a sinus lift. Padding makes trapezoidal volume equal to voxel volume.
    thickness = np.pad(mask.data.sum(axis=0) * spacing[2], 1)
    args = dict(grid_spacing_u_mm=spacing[1], grid_spacing_v_mm=spacing[0], rbh_status="UNAVAILABLE")
    try:
        _qc(thickness, **args)
    except SinusLiftError:
        pass
    else:
        raise AssertionError("Uncertified RBH passed the default gate")
    probe = _qc(thickness, require_certified_rbh=False, **args)
    assert math.isclose(probe.lifted_volume_mm3, mask.sum() * math.prod(spacing), rel_tol=1e-12)
    report = summary(graft, probe)
    assert report["requires_doctor_confirmation"] and report["tenting_qc"]["rbh_status"] == "UNAVAILABLE"
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    print(key, "ridge mesh mm3", graft.volume_mm3, "voxel mm3", probe.lifted_volume_mm3,
          "RBH blocked, draft summary OK", flush=True)


if __name__ == "__main__":
    # Headless PythonSlicer has no pytest package.
    assert Path(ivn.__file__).resolve().parent == ROOT / "ivn"
    print(sys.version, ivn.__file__, flush=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for case in ("real_lower", "real_upper"):
            _real_smoke(case)
    raise SystemExit(0)


import pytest


@pytest.mark.parametrize("key", ["real_lower", "real_upper"])
def test_local_ridge_augmentation(key):
    if not os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR"):
        pytest.skip("Local demo bundles not configured")
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        _real_smoke(key)


def _frustum(base=2.0, top=2.0, height=2.0):
    xy = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    v = np.vstack((np.c_[xy * base, np.zeros(4)],
                   np.c_[xy * top + (base - top) / 2, np.full(4, height)]))
    f = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7)]
    for i in range(4):
        j = (i + 1) % 4
        f.extend(((i, j, j + 4), (i, j + 4, i + 4)))
    return v, np.array(f)


def _icosphere():
    golden = (1 + math.sqrt(5)) / 2
    points = np.array([np.roll([0, a, b * golden], shift)
                       for a in (-1, 1) for b in (-1, 1) for shift in range(3)])
    poly = ConvexHull(points)
    midpoints = points[poly.simplices[:, [0, 1, 2]]] + points[poly.simplices[:, [1, 2, 0]]]
    v = np.unique(np.vstack((points, midpoints.reshape(-1, 3))), axis=0)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    hull = ConvexHull(v)
    f = hull.simplices.copy()
    a, b, c = v[f].transpose(1, 0, 2)
    inverted = (np.cross(b - a, c - a) * a).sum(axis=1) < 0
    f[inverted] = f[inverted, ::-1]
    return v, f


def _torus(major=3.0, minor=0.75, nu=24, nv=16):
    u, v = np.meshgrid(np.arange(nu) * (2 * math.pi / nu),
                       np.arange(nv) * (2 * math.pi / nv), indexing="ij")
    radial = major + minor * np.cos(v)
    points = np.stack((radial * np.cos(u), radial * np.sin(u), minor * np.sin(v)), axis=-1)
    ids = np.arange(nu * nv).reshape(nu, nv)
    b, d = np.roll(ids, -1, axis=0), np.roll(ids, -1, axis=1)
    c = np.roll(b, -1, axis=1)
    faces = np.stack((ids, b, c, ids, c, d), axis=-1).reshape(-1, 3)
    return points.reshape(-1, 3), faces


def test_cube_solid_void_and_vials():
    estimate = _estimate(*_frustum(10.0, 10.0, 10.0), defect_id="SITE-R16.2")
    assert type(estimate) is ParticulateGraftEstimate
    assert estimate.volume_mm3 == 1000.0 and estimate.surface_area_mm2 == 600.0
    assert estimate.volume_cc == 1.0 and estimate.dispensed_graft_cc == 1.15
    assert estimate.particulate_solid_cc == 1.15 * 0.65
    assert estimate.void_space_cc == 1.15 - 1.15 * 0.65
    assert estimate.min_vials_required == 3
    assert (estimate.n_components, estimate.euler_characteristic) == (1, 2)
    estimate.validate()
    with pytest.raises(FrozenInstanceError):
        estimate.volume_cc = 0.0


def test_subdivided_icosphere_exact_polyhedral_volume():
    vertices, faces = _icosphere()
    assert (len(vertices), len(faces)) == (42, 80)
    # Each unit icosahedron face splits into three corners and one center.
    # Their determinants scale by 1/k² and 2/k³ after normalizing edge sums.
    t = 1 / math.sqrt(5)
    k = math.sqrt(2 + 2 * t)
    determinant = math.sqrt(1 - 3 * t ** 2 + 2 * t ** 3)
    expected = 20 * determinant * (3 / k ** 2 + 2 / k ** 3) / 6
    assert abs(_estimate(vertices, faces).volume_mm3 - expected) < 1e-11


def test_frustum_volume_and_area():
    result = _estimate(*_frustum(4, 2, 3))
    assert abs(result.volume_mm3 - 28.0) < 1e-11
    assert abs(result.surface_area_mm2 - (20 + 12 * math.sqrt(10))) < 1e-11


@pytest.mark.parametrize("nu,nv", [(7, 9), (24, 16), (64, 45)])
def test_genus_one_torus_exact_polygon_sweep(nu, nv):
    section = nv * 0.75 ** 2 * math.sin(math.tau / nv) / 2
    expected = section * nu * 3 * math.sin(math.tau / nu)
    estimate = _estimate(*_torus(nu=nu, nv=nv))
    assert (estimate.n_components, estimate.euler_characteristic) == (1, 0)
    assert abs(estimate.volume_mm3 - expected) < 1e-11


@pytest.mark.parametrize("factory", [_frustum, _torus, _icosphere])
def test_rigid_1000mm_and_face_permutations(factory):
    v, f = factory()
    original = _estimate(v, f)
    for seed in (7, 28, 104):
        rng = np.random.default_rng(seed)
        transform = np.eye(4)
        transform[:3, :3] = Rotation.random(random_state=rng).as_matrix()
        transform[:3, 3] = [600.0, 0.0, 800.0]
        frames.assert_rigid(transform)
        moved = _estimate(frames.apply(transform, v), rng.permutation(f))
        assert abs(moved.volume_mm3 - original.volume_mm3) < 1e-11
        assert abs(moved.surface_area_mm2 - original.surface_area_mm2) < 1e-11


def test_separated_components_use_their_own_centers():
    v, f = _frustum()
    v2, f2 = _frustum(1, 1, 1)
    joined = np.vstack((v, v2 + 1e9))
    both = _estimate(joined, np.vstack((f, f2 + len(v))))
    assert (both.volume_mm3, both.surface_area_mm2) == (9.0, 30.0)
    assert (both.n_components, both.euler_characteristic) == (2, 4)
    with pytest.raises(GraftRegionError):
        _estimate(joined, np.vstack((f, f2[:, ::-1] + len(v))))


def test_inverted_inner_cavity_cannot_cancel_outer_shell():
    v, f = _frustum()
    with pytest.raises(GraftRegionError):
        _estimate(np.vstack((v, v / 2 + 0.5)), np.vstack((f, f[:, ::-1] + len(v))))


def test_pinched_vertex_fails_with_paired_edges():
    v, f = _frustum()
    other = np.where(f == 0, 6, f + 7)
    with pytest.raises(GraftRegionError):
        _estimate(np.vstack((v, v[1:] + 2)), np.vstack((f, other)))


@pytest.mark.parametrize("defect", ["inverted", "boundary", "nonmanifold", "winding",
                                    "duplicate", "collinear", "unused", "out_of_bounds", "float_index"])
def test_invalid_mesh(defect):
    v, f = _frustum()
    if defect == "inverted":
        f = f[:, ::-1]
    elif defect == "boundary":
        f = f[:-2]
    elif defect == "nonmanifold":
        f = np.vstack((f, f[0], f[0, ::-1]))
    elif defect == "winding":
        f[0] = f[0, ::-1]
    elif defect == "duplicate":
        f[0, 1] = f[0, 0]
    elif defect == "collinear":
        v[1] = (v[0] + v[2]) / 2
    elif defect == "unused":
        v = np.vstack((v, [4, 4, 4]))
    elif defect == "out_of_bounds":
        f[0, 0] = len(v)
    else:
        f = f.astype(float)
    with pytest.raises(GraftRegionError):
        _estimate(v, f)


def test_vial_rounding_and_overflow():
    mesh = _frustum(10, 10, 10)
    for amount, count in ((1.0, 2), (1.0 + 2e-13, 2), (1.0 + 1e-12, 3), (5.0, 10)):
        result = _estimate(*mesh, bulk_packing_fraction=1.0, overfill_factor=amount)
        assert result.min_vials_required == count and result.void_space_cc == 0.0
    # Tiny positive ratio (1e-13) must require at least 1 vial, never 0!
    tiny_ratio = _estimate(*mesh, bulk_packing_fraction=1.0, overfill_factor=1.0, vial_unit_cc=1e13)
    assert tiny_ratio.min_vials_required == 1
    # P2-2: Cap min_vials_required <= 1_000_000; reject 200-309 digit vial counts.
    for tiny_unit in (5e-324, 1e-308, 1e-200, 1e-7):
        with pytest.raises(GraftRegionError):
            _estimate(*mesh, vial_unit_cc=tiny_unit)


def test_self_intersecting_overlapping_and_nested_shells_rejected():
    # P1-1a: Crossing hourglass / bow-tie (closed 2-manifold, chi=2, self-intersecting)
    v_h = np.array([
        [0, 0, 0], [4, 0, 0], [4, 4, 0], [0, 4, 0],
        [4, 4, 10], [0, 4, 10], [0, 0, 10], [4, 0, 10],
    ], dtype=float)
    f_h = np.array([
        (0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7),
        (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5),
        (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7),
    ], dtype=np.int64)
    # Orient outward so signed volume > 0 if negative
    a, b, c = v_h[f_h[:, 0]], v_h[f_h[:, 1]], v_h[f_h[:, 2]]
    if float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) < 0:
        f_h = f_h[:, ::-1]
    with pytest.raises(GraftRegionError):
        _estimate(v_h, f_h)

    # P1-1b: [0,10]^3 box with top [3,7]^2 shaft poked through z=0 to z=-50 (volume cancellation!)
    outer = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float)
    inner = np.array([[3, 3], [7, 3], [7, 7], [3, 7]], float)
    v_p = np.vstack([
        np.c_[outer, np.zeros(4)],       # 0..3 bottom outer
        np.c_[outer, np.full(4, 10.0)],  # 4..7 top outer
        np.c_[inner, np.full(4, 10.0)],  # 8..11 top inner rim
        np.c_[inner, np.full(4, -50.0)], # 12..15 poked shaft bottom
    ])
    f_p = [(0, 2, 1), (0, 3, 2), (12, 13, 14), (12, 14, 15)]
    for i in range(4):
        j = (i + 1) % 4
        f_p.extend([
            (i, j, j + 4), (i, j + 4, i + 4),          # outer walls
            (4 + i, 4 + j, 8 + j), (4 + i, 8 + j, 8 + i),  # top annulus
            (8 + i, 8 + j, 12 + j), (8 + i, 12 + j, 12 + i),  # shaft walls going down
        ])
    with pytest.raises(GraftRegionError):
        _estimate(v_p, np.array(f_p, dtype=np.int64))

    # P1-1c: Overlapping outward cubes [0,10]^3 + [5,15]x[0,10]^2 (double-count attack)
    v1, f1 = _frustum(10.0, 10.0, 10.0)
    v2 = v1 + np.array([5.0, 0.0, 0.0])
    with pytest.raises(GraftRegionError):
        _estimate(np.vstack((v1, v2)), np.vstack((f1, f1 + len(v1))))

    # P1-1d: Nested outward cube [2,8]^3 strictly inside [0,10]^3 (non-disjoint)
    v_in, f_in = _frustum(6.0, 6.0, 6.0)
    v_in = v_in + np.array([2.0, 2.0, 2.0])
    with pytest.raises(GraftRegionError):
        _estimate(np.vstack((v1, v_in)), np.vstack((f1, f_in + len(v1))))


def test_uint64_face_overflow_rejected():
    v, f = _frustum()
    for bad_idx in (2 ** 63 + 5, 2 ** 64 - 1):
        fu = f.astype(np.uint64)
        fu[0, 0] = np.uint64(bad_idx)
        with pytest.raises(GraftRegionError):
            _estimate(v, fu)


def _dome():
    u, v = np.mgrid[-10:11, -10:11]
    return 2.0 * np.maximum(0.0, 1.0 - (u * u + v * v) / 100)


def _spike(height=3.0):
    h = np.zeros((7, 9))
    h[3, 4] = height
    return h


def test_dome_pass_and_height_threshold_equality():
    h = _dome()
    qc = _qc(h)
    assert type(qc) is SinusMembraneTentingQC and qc.peak_lift_mm == 2.0
    assert qc.status == "PASS" and qc.failure_reasons == ()
    assert qc.lifted_footprint_area_mm2 == np.count_nonzero(h > max(1e-6, 1e-3 * 2.0)) * 0.375
    assert qc.effective_footprint_diameter_mm == 2 * math.sqrt(qc.lifted_footprint_area_mm2 / math.pi)
    assert qc.tenting_aspect_ratio == 2 / qc.effective_footprint_diameter_mm
    exact = _qc(h, max_lift_height_mm=2.0, max_membrane_slope_deg=qc.max_slope_deg,
                max_tenting_aspect_ratio=qc.tenting_aspect_ratio)
    assert exact.status == "PASS"
    assert _qc(h, max_lift_height_mm=math.nextafter(2.0, 0.0)).failure_reasons == ("excessive_lift_height",)
    with pytest.raises(FrozenInstanceError):
        qc.status = "FAIL"


def test_single_pixel_spike_uses_2d_corner_gradients():
    qc = _qc(_spike())
    expected_slope = math.degrees(math.atan(math.hypot(3.0 / 0.5, 3.0 / 0.75)))
    assert qc.status == "FAIL" and math.isclose(qc.max_slope_deg, expected_slope, rel_tol=1e-12)
    assert qc.failure_reasons == ("excessive_membrane_slope", "excessive_tenting_aspect_ratio")
    assert qc.n_lifted_cells == 1 and qc.lifted_volume_mm3 == 1.125
    assert qc.lifted_volume_cc == 1.125 / 1000.0
    high = _qc(_spike(6))
    assert high.failure_reasons == ("excessive_lift_height",) + qc.failure_reasons
    assert summary(tenting_qc=high)["overall_status"] == "FAIL"


def test_2d_cell_corner_slopes_on_steps_ridges_checkerboard_and_corner_spike():
    # P1-3: All 4 cases have true 2D corner gradient 1.1 * sqrt(2) -> 57.265 deg > 50.0 -> FAIL!
    i, j = np.indices((7, 7))
    step45 = np.where(i + j >= 6, 1.1, 0.0)
    ridge = np.eye(7, dtype=float) * 1.1
    checker = np.where((i + j) % 2 == 0, 1.1, 0.0)
    corner = np.zeros((7, 7), dtype=float)
    corner[0, 0] = 1.1
    expected_deg = math.degrees(math.atan(1.1 * math.sqrt(2.0)))
    for grid in (step45, ridge, checker, corner):
        ref = evaluate_sinus_membrane_tenting_qc(
            grid,
            grid_spacing_u_mm=1.0,
            grid_spacing_v_mm=1.0,
            max_lift_height_mm=4.0,
            max_membrane_slope_deg=50.0,
            max_tenting_aspect_ratio=5.0,
            rbh_status="CERTIFIED",
        )
        assert ref.status == "FAIL" and "excessive_membrane_slope" in ref.failure_reasons
        assert abs(ref.max_slope_deg - expected_deg) < 1e-12
        for rot in (grid.T, np.rot90(grid), grid[::-1], grid[:, ::-1]):
            r2 = evaluate_sinus_membrane_tenting_qc(
                rot,
                grid_spacing_u_mm=1.0,
                grid_spacing_v_mm=1.0,
                max_lift_height_mm=4.0,
                max_membrane_slope_deg=50.0,
                max_tenting_aspect_ratio=5.0,
                rbh_status="CERTIFIED",
            )
            assert r2.max_slope_deg == ref.max_slope_deg


def test_flat_zero_lift_noise_floor_and_trapezoidal_domain_area():
    flat = _qc(np.zeros((3, 5)))
    assert flat.status == "PASS" and flat.failure_reasons == ()
    assert flat.peak_lift_mm == flat.max_slope_deg == flat.lifted_volume_cc == 0
    assert flat.tenting_aspect_ratio == flat.effective_footprint_diameter_mm == 0
    h = np.full((3, 3), 1e-6)
    assert _qc(h).n_lifted_cells == 0
    h[0, 0] = math.nextafter(1e-6, 1.0)
    assert _qc(h).n_lifted_cells == 1
    # P2-1a: Unpadded 3x3 uniform lift has exact trapezoidal domain area 4.0 mm2 (not 9.0 mm2).
    unif = evaluate_sinus_membrane_tenting_qc(
        np.full((3, 3), 2.0),
        grid_spacing_u_mm=1.0,
        grid_spacing_v_mm=1.0,
        max_lift_height_mm=4.0,
        max_membrane_slope_deg=50.0,
        max_tenting_aspect_ratio=5.0,
        rbh_status="CERTIFIED",
    )
    assert unif.lifted_footprint_area_mm2 == 4.0 and unif.lifted_volume_mm3 == 8.0
    # P2-1b: 101x101 spike with 2e-9 or 1e-7 mm floor cannot dilute tenting_aspect_ratio into PASS!
    for eps_floor in (2e-9, 1e-7):
        noisy = np.full((101, 101), eps_floor, dtype=float)
        noisy[50, 50] = 3.0
        qc_n = _qc(noisy)
        assert qc_n.status == "FAIL"
        assert qc_n.n_lifted_cells == 1 and qc_n.lifted_footprint_area_mm2 == 0.375
        assert "excessive_tenting_aspect_ratio" in qc_n.failure_reasons


def test_anisotropic_ramp_central_gradient_and_trapezoids():
    i, j = np.indices((5, 8))
    h = 2 + i + 3 * j
    qc = _qc(h, grid_spacing_u_mm=2.0, grid_spacing_v_mm=3.0)
    assert abs(qc.max_slope_deg - math.degrees(math.atan(math.hypot(0.5, 1.0)))) < 1e-12
    assert qc.lifted_volume_mm3 == 4 * 7 * 2 * 3 * ((2 + 27) / 2)
    assert qc.lifted_footprint_area_mm2 == 4 * 7 * 2 * 3


def test_both_diagonal_slopes_can_dominate():
    h = np.array([[0, 1, 1], [1, 2, 1], [1, 1, 1]], float)
    for field in (h, h[::-1], h[:, ::-1], h.T):
        qc = _qc(field, grid_spacing_u_mm=1.0, grid_spacing_v_mm=1.0)
        assert abs(qc.max_slope_deg - math.degrees(math.atan(math.sqrt(2)))) < 1e-12
        assert qc.lifted_volume_mm3 == 4.75


@pytest.mark.parametrize("seed", [9, 53, 211])
def test_rotation_reflection_and_transpose_invariance(seed):
    h = np.random.default_rng(seed).uniform(0, 8, size=(23, 54))
    h[h < 3] = 0
    du, dv = 0.217, 0.619
    ref = _qc(h, grid_spacing_u_mm=du, grid_spacing_v_mm=dv)
    for rotated in (h.T, np.rot90(h), np.rot90(h, 3), h[::-1], h[:, ::-1], np.rot90(h, 2)):
        su, sv = (du, dv) if h.shape == rotated.shape else (dv, du)
        result = _qc(rotated, grid_spacing_u_mm=su, grid_spacing_v_mm=sv)
        assert result.status == ref.status and result.failure_reasons == ref.failure_reasons
        for attr in ("peak_lift_mm", "max_slope_deg", "lifted_footprint_area_mm2",
                     "effective_footprint_diameter_mm", "tenting_aspect_ratio",
                     "lifted_volume_mm3", "lifted_volume_cc"):
            assert abs(getattr(result, attr) - getattr(ref, attr)) < 1e-12


@pytest.mark.parametrize("status", [None, "ESTIMATED", "UNCERTIFIED", "UNAVAILABLE", "UNKNOWN"])
def test_default_certification_required_and_opt_out_explicit(status):
    with pytest.raises(SinusLiftError):
        evaluate_sinus_membrane_tenting_qc(_dome(), rbh_status=status, **LIMITS)
    result = _qc(_dome(), require_certified_rbh=False, rbh_status=status)
    assert result.rbh_status == (status or "UNAVAILABLE")
    assert summary(tenting_qc=result)["confidence_tier"] == "ESTIMATED"
    with pytest.raises(SinusLiftError):
        replace(result, require_certified_rbh=True)


def test_result_with_explicit_grid_and_strict_certification_guard():
    def _make_lifted(**overrides):
        base = dict(
            planned_volume_mm3=1.125, planned_volume_cm3=0.001125, discretization_uncertainty_mm3=0.1,
            elevation_height_mm=3.0, residual_bone_height_mm=3.0, rbh_after_budget_mm=2.5,
            error_budget_mm=0.5, approach="crestal", graft_mask=LabelMap(np.ones((3, 3, 3), bool), np.eye(4)),
            not_a_biological_prediction=True, note="synthetic", rbh_status="CERTIFIED",
            rbh_lower_bound_mm=3.0, rbh_lower_bound_after_budget_mm=2.5,
        )
        base.update(overrides)
        res = SinusLiftResult(**base)
        object.__setattr__(res, "lift_heights_mm", _dome())
        return res

    lifted_no_grid = SinusLiftResult(
        planned_volume_mm3=1.125, planned_volume_cm3=0.001125, discretization_uncertainty_mm3=0.1,
        elevation_height_mm=3.0, residual_bone_height_mm=3.0, rbh_after_budget_mm=2.5,
        error_budget_mm=0.5, approach="crestal", graft_mask=LabelMap(np.ones((3, 3, 3), bool), np.eye(4)),
        not_a_biological_prediction=True, note="synthetic", rbh_status="CERTIFIED",
        rbh_lower_bound_mm=3.0, rbh_lower_bound_after_budget_mm=2.5,
    )
    with pytest.raises(SinusLiftError):
        _qc(lifted_no_grid)
    lifted = _make_lifted()
    assert _qc(lifted) == _qc(_dome())
    assert evaluate_sinus_membrane_tenting_qc(lifted, **LIMITS) == _qc(_dome())

    # P1-2: All 11 tampered CERTIFIED SinusLiftResult payloads must fail closed!
    class SubSinusLiftResult(SinusLiftResult):
        pass

    tampered_cases = [
        _make_lifted(rbh_lower_bound_mm=-5.0, residual_bone_height_mm=-5.0),
        _make_lifted(residual_bone_height_mm=3.0, rbh_lower_bound_mm=-2.0),
        _make_lifted(rbh_lower_bound_mm=math.nan, residual_bone_height_mm=math.nan),
        _make_lifted(rbh_lower_bound_mm=math.inf, residual_bone_height_mm=math.inf),
        _make_lifted(rbh_lower_bound_mm=True, residual_bone_height_mm=True),
        _make_lifted(rbh_lower_bound_mm="3.0", residual_bone_height_mm="3.0"),
        _make_lifted(rbh_lower_bound_mm=EvilFloat(3.0), residual_bone_height_mm=EvilFloat(3.0)),
        _make_lifted(residual_bone_height_mm=5.0, rbh_lower_bound_mm=1.0),
        _make_lifted(frame="RAS"),
        _make_lifted(not_a_biological_prediction=False),
        _make_lifted(rbh_lower_bound_mm=None),
    ]
    sub = SubSinusLiftResult(**{k: v for k, v in vars(lifted).items() if k != "lift_heights_mm"})
    object.__setattr__(sub, "lift_heights_mm", _dome())
    tampered_cases.append(sub)
    for bad_res in tampered_cases:
        with pytest.raises(SinusLiftError):
            evaluate_sinus_membrane_tenting_qc(bad_res, **LIMITS)
        with pytest.raises(SinusLiftError):
            _qc(bad_res)

    # P3-2: simulate_sinus_lift UNKNOWN status rejected when required, accepted when require_certified_rbh=False
    unk = _make_lifted(rbh_status="UNKNOWN", residual_bone_height_mm=None, rbh_lower_bound_mm=None)
    with pytest.raises(SinusLiftError):
        evaluate_sinus_membrane_tenting_qc(unk, **LIMITS)
    with pytest.raises(SinusLiftError):
        _qc(unk)
    ok_unk = evaluate_sinus_membrane_tenting_qc(unk, require_certified_rbh=False, **LIMITS)
    assert ok_unk.rbh_status == "UNKNOWN" and summary(tenting_qc=ok_unk)["tenting_qc"]["rbh_status"] == "UNKNOWN"


class EvilFloat(float):
    pass


class EvilInt(int):
    pass


class EvilStr(str):
    pass


@pytest.mark.parametrize("status", [EvilStr("CERTIFIED"), True, ["CERTIFIED"], "BOGUS", "certified", ""])
def test_strict_rbh_enum_even_when_optional(status):
    for required in (True, False):
        with pytest.raises(SinusLiftError):
            _qc(_dome(), rbh_status=status, require_certified_rbh=required)


@pytest.mark.parametrize("bad", [None, 1, 0, np.bool_(True), "True"])
def test_strict_certification_flag(bad):
    with pytest.raises(SinusLiftError):
        _qc(_dome(), require_certified_rbh=bad)


@pytest.mark.parametrize("bad", [[], [[]], [1, 2, 3], np.ones((3, 2)), np.ones((3, 4, 5)),
                                 np.zeros((2049, 3)), np.zeros((4, 2049)), -np.ones((3, 3)),
                                 np.ones((3, 3), complex), np.ones((3, 3), bool)])
def test_bad_height_grid(bad):
    with pytest.raises(SinusLiftError):
        _qc(bad)


@pytest.mark.parametrize("key", list(LIMITS))
def test_threshold_runtime_types_and_bounds(key):
    for bad in (False, np.bool_(True), EvilFloat(1.0), EvilInt(2), 0, -0.5,
                10 ** 400, math.nan, math.inf, "1"):
        with pytest.raises(SinusLiftError):
            _qc(_dome(), **{key: bad})
    with pytest.raises(SinusLiftError):
        _qc(_dome(), max_membrane_slope_deg=90.0)


@pytest.mark.parametrize("key", list(PACKING))
def test_packing_runtime_types_and_bounds(key):
    for bad in (True, np.bool_(True), EvilFloat(1.0), EvilInt(1), -0.1, 0.0, 10 ** 400, math.nan, math.inf, "1"):
        with pytest.raises(GraftRegionError):
            _estimate(*_frustum(), **{key: bad})
    for overrides in (dict(bulk_packing_fraction=1.00001), dict(overfill_factor=0.99), dict(overfill_factor=5.01)):
        with pytest.raises(GraftRegionError):
            _estimate(*_frustum(), **overrides)


def test_standard_numpy_scalars_and_plain_ints_accepted():
    v, f = _frustum(10.0, 10.0, 10.0)
    est = estimate_particulate_graft_volume_and_mass(
        [tuple(r) for r in v],
        [tuple(r) for r in f],
        bulk_packing_fraction=np.float64(1.0),
        overfill_factor=np.int64(2),
        vial_unit_cc=np.float32(0.5),
    )
    assert type(est.bulk_packing_fraction) is float and est.min_vials_required == 4
    est_int = estimate_particulate_graft_volume_and_mass(
        v, f, bulk_packing_fraction=1, overfill_factor=2, vial_unit_cc=1
    )
    assert type(est_int.overfill_factor) is float and est_int.min_vials_required == 2
    qc_np = evaluate_sinus_membrane_tenting_qc(
        _dome(),
        grid_spacing_u_mm=np.float64(0.5),
        grid_spacing_v_mm=np.float32(0.75),
        max_lift_height_mm=np.int64(4),
        max_membrane_slope_deg=np.float64(50.0),
        max_tenting_aspect_ratio=np.float64(0.5),
        rbh_status="CERTIFIED",
    )
    assert qc_np.status == "PASS" and type(qc_np.grid_spacing_u_mm) is float
    # Valid UserList & deque numeric containers work cleanly on both NumPy 1.26 and 2.x
    for container in (UserList, deque):
        v_c = container(container(row) for row in v.tolist())
        f_c = container(container(row) for row in f.tolist())
        h_c = container(container(row) for row in _dome().tolist())
        assert abs(_estimate(v_c, f_c).volume_mm3 - 1000.0) < 1e-12
        assert _qc(h_c).status == "PASS"


@pytest.mark.parametrize("container", [list, UserList, deque])
@pytest.mark.parametrize("bad", [True, np.bool_(False), EvilFloat(0), EvilInt(0), 10 ** 400,
                                 1e200, math.inf, math.nan, "0"])
def test_nested_numeric_coercion_never_hides_invalid_entries(container, bad):
    v, f = _frustum()
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for data in (v, f, _spike()):
            rows = container(container(row) for row in data.tolist())
            rows[0][0] = bad
            if data is v:
                with pytest.raises(GraftRegionError):
                    _estimate(rows, f)
            elif data is f:
                with pytest.raises(GraftRegionError):
                    _estimate(v, rows)
            else:
                with pytest.raises(SinusLiftError):
                    _qc(rows)


def test_empty_graft_and_numeric_overflow_are_domain_errors():
    v, f = _frustum()
    for vertices, faces in (([], f), (v, []), (None, f), (v * 1e200, f), (v * 1e100, f)):
        with pytest.raises(GraftRegionError):
            _estimate(vertices, faces)
    for du, dv in ((1e200, 1e200), (5e-324, 1.0), (1e-250, 1e-250)):
        with pytest.raises(SinusLiftError):
            _qc(_spike(), grid_spacing_u_mm=du, grid_spacing_v_mm=dv)


@pytest.mark.parametrize("payload", [
    "SITE-PatientName:NguyenVanA", "SITE_PatientID_123", "SITE_MRN:88991", "SITE.BN123",
    "DOB:1985-04-12", "Ngày sinh:1985-04-12", "SITE_Ngay_Sinh_1994", "SITE-Ho_Ten-Example",
    "SITE_CCCD123", "SITE_SDT0923", "HU_calibrated", "SITE-HU_calibrated", "SITE.Hounsfield",
    "SITE-Misch", "SITE-Misch-D2", "SITE-Lekholm", "SITE-Lekholm-Zarb", "SITE-H.U.",
    "SITE-H.U.850", "SITE-D_2", "SITE-850HU", "SITE-bone_density_700", "SITE-nan", "SITE-true",
    "SITE-123_45_6789", "SITE-0912-345-678", "SITE-091-234-5678",
    # P1-4: CamelCase / prefix / 13+ digit / H_U / GV / D2 bypass payloads
    "SITEPatientName", "SITEPatientBirthDate", "R16MRN12345", "R16DOB19850412",
    "R16CCCD012345", "1234567890123", "0084912345678", "SITEHU_CALIBRATED",
    "SITEHU850", "SITEhu850", "SITE_H_U", "SITE-H-U", "SITEH_U", "SITED2",
    "SITEMISCH", "SITELEKHOLM", "SITEZARB", "SITE_GV_850", "SITEGV850", "SITEBN123",
    "SITE-patientNAME", "SITE_mRn", "SITE_DOB20240101",
    "SITE.pAtIeNt_iD", "SITE-Benh_Nhan", r"C:\patient", "../draft", "SITE/dir", "site..token",
    "SITE\u202eR16", "SITE\u2067R16", "SITE\u200bR16", "SITE\ufeffR16", "SITE\nR16",
    "X" * 65, EvilStr("R16"),
])
def test_identifier_rejections_never_echo_input(payload):
    clean = _estimate(*_frustum())
    with pytest.raises(GraftRegionError) as graft_error:
        _estimate(*_frustum(), defect_id=payload)
    with pytest.raises(SinusAugmentationQCError) as site_error:
        summary(clean, site_id=payload)
    mutated = _estimate(*_frustum())
    object.__setattr__(mutated, "defect_id", payload)
    with pytest.raises(SinusAugmentationQCError) as mutation_error:
        summary(mutated)
    for error in (graft_error, site_error, mutation_error):
        assert payload not in str(error.value) and payload not in repr(error.value)


def test_clean_technical_ids_accepted():
    for cid in ("SITE-16", "SINUS_R26", "GRAFT-01", "MAX_L26", "DEFECT_14", "SITE-R16.2", "REAL_LOWER"):
        est = _estimate(*_frustum(), defect_id=cid)
        assert est.defect_id == cid
        assert summary(est, site_id=cid)["site_id"] == cid


def test_p3_1_evilstr_dict_keys_and_physical_bounds_rejected():
    # EvilStr key in __dict__ rejected on direct .validate() and summary()
    g = _estimate(*_frustum())
    d_g = object.__getattribute__(g, "__dict__")
    val_cc = d_g.pop("volume_cc")
    d_g[EvilStr("volume_cc")] = val_cc
    with pytest.raises(GraftRegionError):
        g.validate()
    with pytest.raises(SinusAugmentationQCError):
        summary(g)

    q = _qc(_dome())
    d_q = object.__getattribute__(q, "__dict__")
    val_pk = d_q.pop("peak_lift_mm")
    d_q[EvilStr("peak_lift_mm")] = val_pk
    with pytest.raises(SinusLiftError):
        q.validate()
    with pytest.raises(SinusAugmentationQCError):
        summary(tenting_qc=q)

    # 3D isoperimetric bound violation (V=1e6, A=1e-6)
    g_iso = _estimate(*_frustum(100.0, 100.0, 100.0))
    object.__setattr__(g_iso, "surface_area_mm2", 1e-6)
    with pytest.raises(GraftRegionError):
        g_iso.validate()
    with pytest.raises(SinusAugmentationQCError):
        summary(g_iso)

    # Tenting physical bounds: single-cell peak=3.0 with slope=0.0, and volume=1e9 > peak * area
    q_bad = _qc(_spike())
    object.__setattr__(q_bad, "max_slope_deg", 0.0)
    object.__setattr__(q_bad, "status", "FAIL")
    object.__setattr__(q_bad, "failure_reasons", ("excessive_tenting_aspect_ratio",))
    with pytest.raises(SinusLiftError):
        q_bad.validate()
    with pytest.raises(SinusAugmentationQCError):
        summary(tenting_qc=q_bad)

    q_vol = _qc(_spike())
    object.__setattr__(q_vol, "lifted_volume_mm3", 1e9)
    object.__setattr__(q_vol, "lifted_volume_cc", 1e6)
    with pytest.raises(SinusLiftError):
        q_vol.validate()
    with pytest.raises(SinusAugmentationQCError):
        summary(tenting_qc=q_vol)


@pytest.mark.parametrize("key,value", [
    ("volume_mm3", 10.0), ("volume_cc", 0.1), ("surface_area_mm2", math.nan),
    ("overfill_factor", 1.0), ("bulk_packing_fraction", 0.1), ("vial_unit_cc", 5e-324),
    ("particulate_solid_cc", 0.0), ("dispensed_graft_cc", 1.0), ("void_space_cc", 0.0),
    ("min_vials_required", True), ("min_vials_required", 0), ("n_components", EvilInt(1)),
    ("euler_characteristic", 3), ("surface_area_mm2", EvilFloat(24)),
    ("defect_id", EvilStr("R16")), ("defect_id", ""),
    ("volume_mm3", 10 ** 400), ("min_vials_required", 2), ("min_vials_required", EvilInt(1)),
])
def test_forged_graft_validation_and_summary(key, value):
    base = _estimate(*_frustum())
    with pytest.raises(GraftRegionError):
        replace(base, **{key: value})
    graft = _estimate(*_frustum())
    object.__setattr__(graft, key, value)
    with pytest.raises(GraftRegionError):
        graft.validate()
    with pytest.raises(SinusAugmentationQCError):
        summary(graft, _qc(_dome()))


@pytest.mark.parametrize("key,value", [
    ("lifted_volume_mm3", 0.0), ("lifted_volume_cc", 0.0), ("lifted_footprint_area_mm2", 0.1),
    ("effective_footprint_diameter_mm", 0.0), ("tenting_aspect_ratio", 1.0),
    ("peak_lift_mm", EvilFloat(3.0)), ("max_slope_deg", math.nan), ("grid_spacing_v_mm", True),
    ("max_lift_height_mm", math.inf), ("max_membrane_slope_deg", 90.0),
    ("max_tenting_aspect_ratio", 0.0), ("rbh_status", EvilStr("CERTIFIED")),
    ("rbh_status", "UNCERTIFIED"), ("require_certified_rbh", 1), ("n_lifted_cells", EvilInt(1)),
    ("status", EvilStr("FAIL")), ("failure_reasons", ["excessive_membrane_slope"]),
    ("failure_reasons", ("excessive_tenting_aspect_ratio", "excessive_membrane_slope")),
    ("failure_reasons", (EvilStr("excessive_membrane_slope"), "excessive_tenting_aspect_ratio")),
    ("failure_reasons", ("arbitrary",)), ("failure_reasons", ()),
])
def test_forged_tenting_validation_and_summary(key, value):
    with pytest.raises(SinusLiftError):
        replace(_qc(_spike()), **{key: value})
    qc = _qc(_spike())
    object.__setattr__(qc, key, value)
    with pytest.raises(SinusLiftError):
        qc.validate()
    with pytest.raises(SinusAugmentationQCError):
        summary(_estimate(*_frustum()), qc)


def test_both_forged_outcomes_are_rejected_even_with_replaced_class_validator(monkeypatch):
    good, bad = _qc(_dome()), _qc(_spike())
    with pytest.raises(SinusLiftError):
        replace(bad, status="PASS", failure_reasons=())
    with pytest.raises(SinusLiftError):
        replace(good, status="FAIL", failure_reasons=("excessive_lift_height",))
    forged_pass = _qc(_spike())
    object.__setattr__(forged_pass, "status", "PASS")
    object.__setattr__(forged_pass, "failure_reasons", ())
    forged_fail = _qc(_dome())
    object.__setattr__(forged_fail, "status", "FAIL")
    object.__setattr__(forged_fail, "failure_reasons", ("excessive_lift_height",))
    for forged in (forged_pass, forged_fail):
        with pytest.raises(SinusLiftError):
            forged.validate()
    monkeypatch.setattr(SinusMembraneTentingQC, "validate", lambda self: None)
    forged_nan = _qc(_dome())
    object.__setattr__(forged_nan, "max_slope_deg", math.nan)
    forged_rbh = _qc(_dome())
    object.__setattr__(forged_rbh, "rbh_status", "UNCERTIFIED")
    for forged in (
        forged_pass,
        forged_fail,
        replace(good, lifted_volume_cc=0.0),
        replace(bad, tenting_aspect_ratio=0.0),
        forged_nan,
        forged_rbh,
    ):
        with pytest.raises(SinusAugmentationQCError):
            summary(tenting_qc=forged)


def test_independent_graft_identities_if_class_validator_is_replaced(monkeypatch):
    graft = _estimate(*_frustum())
    monkeypatch.setattr(ParticulateGraftEstimate, "validate", lambda self: None)
    for name in ("volume_cc", "dispensed_graft_cc", "particulate_solid_cc", "void_space_cc",
                 "min_vials_required"):
        with pytest.raises(SinusAugmentationQCError):
            summary(replace(graft, **{name: 42}))


def test_python39_ast_and_zero_legacy_branding():
    import ast
    banned = "".join(["ce", "ph", "vn"])
    for rel in (
        "ivn/graft_region.py",
        "ivn/sinus_lift.py",
        "slicer/ImplantVN/ImplantVNLib/logic/sinus_step.py",
        "tests/test_v2_96_graft_volume_and_sinus_augmentation_qc.py",
    ):
        src = (ROOT / rel).read_text(encoding="utf-8")
        ast.parse(src, filename=rel, feature_version=(3, 9))
        assert banned not in src.lower()


@pytest.mark.parametrize("kind", ["graft", "tenting"])
def test_reject_shadowed_validator_and_injected_fields(kind):
    graft, qc = _estimate(*_frustum()), _qc(_spike())
    obj = graft if kind == "graft" else qc
    object.__setattr__(obj, "validate", lambda: None)
    with pytest.raises(SinusAugmentationQCError):
        summary(graft, qc)
    object.__delattr__(obj, "validate")
    object.__setattr__(obj, "extra", "UNTRUSTED")
    with pytest.raises(SinusAugmentationQCError):
        summary(graft, qc)


def test_require_exact_summary_types_and_at_least_one_input():
    class NaiveGraft(ParticulateGraftEstimate):
        pass

    class NaiveQC(SinusMembraneTentingQC):
        pass

    class DerivedGraft(ParticulateGraftEstimate):
        def __post_init__(self) -> None:
            pass

        def validate(self) -> None:
            pass

    class DerivedQC(SinusMembraneTentingQC):
        def __post_init__(self) -> None:
            pass

        def validate(self) -> None:
            pass

    graft, qc = _estimate(*_frustum()), _qc(_spike())
    with pytest.raises(GraftRegionError):
        NaiveGraft(**vars(graft))
    with pytest.raises(SinusLiftError):
        NaiveQC(**vars(qc))
    for args in ((None, None), (qc, graft), (vars(graft), qc), (graft, vars(qc)),
                 (DerivedGraft(**vars(graft)), None), (None, DerivedQC(**vars(qc)))):
        with pytest.raises(SinusAugmentationQCError):
            summary(*args)


def test_detached_json_draft_and_review_graph_immutability(monkeypatch):
    graph = ReviewGraph()
    graph.add(Artifact("R16", "graft"))
    before = deepcopy(vars(graph))
    for method in ("add", "transition", "new_version"):
        monkeypatch.setattr(ReviewGraph, method, lambda *a, **kw: pytest.fail("Unexpected review write"))
    graft, qc = _estimate(*_frustum(), defect_id="X" * 64), _qc(_spike())
    for g, t, outcome in ((graft, None, "PASS"), (None, qc, "FAIL"), (graft, qc, "FAIL")):
        block = summary(g, t, site_id="R16")
        assert block["overall_status"] == outcome and block["site_id"] == "R16"
        assert block["phi_free"] is True and block["requires_doctor_confirmation"] is True
        assert block["confidence_tier"] == "ESTIMATED" and block["evidence_source"] == "draft_ai"
        assert json.loads(json.dumps(block, allow_nan=False)) == block
        if g is not None:
            block["graft_estimate"]["volume_cc"] = 0.0
        if t is not None:
            block["tenting_qc"]["failure_reasons"].clear()
    assert graft.volume_cc == 0.008 and len(qc.failure_reasons) == 2
    assert vars(graph) == before
