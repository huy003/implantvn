"""Analytic and adversarial unit probes for direct point-to-volume refinement."""
from __future__ import annotations

from dataclasses import FrozenInstanceError

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ivn import frames, reg_p2v
from ivn.reg import RegistrationError


def _pose(r, t):
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = r, t
    frames.assert_rigid(pose)
    return pose


def _problem(seed=23, sign=1):
    """A triaxial ellipsoid on an anisotropic lattice, in two independent frames."""
    rng = np.random.default_rng(seed)
    axes = np.array([12., 8.5, 5.5])
    spacing = np.array([.45, .52, .61])
    k, j, i = np.ogrid[-33:34, -38:39, -46:47]
    field = ((i * spacing[0] / axes[0])**2 + (j * spacing[1] / axes[1])**2
             + (k * spacing[2] / axes[2])**2)
    grid = np.diag([*spacing, 1.])
    grid[:3, 3] = -spacing * [46, 38, 33]
    basis = _pose(Rotation.random(random_state=rng).as_matrix(), rng.uniform(-100, 100, 3))
    truth = _pose(Rotation.random(random_state=rng).as_matrix(), rng.uniform(-50, 50, 3))
    p = rng.normal(size=(850, 3))
    p = p / np.linalg.norm(p, axis=1)[:, None] * axes
    p = np.vstack((p, rng.uniform(-20., 20., size=(150, 3))))
    ios = frames.apply(frames.inverse_rigid(truth), frames.apply(basis, p))
    axis = Rotation.random(random_state=rng).as_matrix()[0]
    perturb = _pose(Rotation.from_rotvec(sign * np.deg2rad(8) * axis).as_matrix(),
                    sign * np.array([3., -3., 3.]))
    initial = basis @ perturb @ frames.inverse_rigid(basis) @ truth
    frames.assert_rigid(initial)
    targets = frames.apply(basis, rng.uniform(-12., 12., (100, 3)))
    return dict(points_ios_mm=ios, volume_cbct=field, affine_lps_mm=basis @ grid,
                iso_value=1., init_T_lps_from_ios=initial,
                heldout_ios_mm=frames.apply(frames.inverse_rigid(truth), targets),
                heldout_lps_mm=targets)


@pytest.mark.parametrize("seed, sign", [(11, 1), (23, -1), (51, 1), (103, -1)])
def test_recovery_oblique_grid_15_percent_outliers(seed, sign):
    data = _problem(seed, sign)
    result = reg_p2v.register_points_to_volume(**data)
    frames.assert_rigid(result.T_lps_from_ios)
    np.testing.assert_allclose(np.linalg.det(result.T_lps_from_ios[:3, :3]), 1., atol=1e-12)
    assert result.status == "ESTIMATED" and result.requires_doctor_confirmation is True
    assert result.frame == "CBCT_LPS"
    assert result.heldout_tre_mm < .1 and result.rms_mm < .1
    assert .85 <= result.inlier_fraction < .90
    assert result.spread_ratio >= .1
    assert result.information_matrix.shape == (6, 6)
    assert np.linalg.eigvalsh(result.information_matrix)[0] > 0
    with pytest.raises(FrozenInstanceError):
        result.status = "approved"
    after = frames.apply(result.T_lps_from_ios, data["heldout_ios_mm"])
    error = np.linalg.norm(after - data["heldout_lps_mm"], axis=1)
    assert result.heldout_tre_mm == pytest.approx(np.sqrt(np.mean(error**2)))
    print(seed, sign, result.heldout_tre_mm, result.rms_mm, result.inlier_fraction)


def test_permutation_exact_and_heldout_cannot_steer_fit():
    data = _problem()
    first = reg_p2v.register_points_to_volume(**data)
    data["points_ios_mm"] = np.random.default_rng(6).permutation(data["points_ios_mm"])
    data["heldout_lps_mm"] += 100.
    other = reg_p2v.register_points_to_volume(**data)
    np.testing.assert_array_equal(other.T_lps_from_ios, first.T_lps_from_ios)
    np.testing.assert_array_equal(other.information_matrix, first.information_matrix)
    assert other.rms_mm == first.rms_mm and other.heldout_tre_mm > 100.


def test_world_frame_change_and_seed_landmarks():
    data = _problem()
    first = reg_p2v.register_points_to_volume(**data)
    change = _pose(Rotation.from_euler("xyz", [1., .7, -.4]).as_matrix(), [1e4, -2e4, 3e4])
    data["affine_lps_mm"] = change @ data["affine_lps_mm"]
    landmarks = data.pop("heldout_ios_mm")[:6]
    data.pop("heldout_lps_mm")
    pose = change @ data.pop("init_T_lps_from_ios")
    frames.assert_rigid(pose)
    other = reg_p2v.register_points_to_volume(**data, init_ios_mm=landmarks,
                                             init_lps_mm=frames.apply(pose, landmarks))
    assert other.heldout_tre_mm is None
    np.testing.assert_allclose(other.T_lps_from_ios, change @ first.T_lps_from_ios, atol=1e-8, rtol=0)
    assert other.rms_mm == pytest.approx(first.rms_mm, abs=1e-9)


def test_binary_volume_and_out_of_fov_count_towards_denominator():
    data = _problem()
    data["points_ios_mm"][850:] += 1000.
    data["volume_cbct"] = (data["volume_cbct"] < 1).astype(np.uint8)
    data["iso_value"] = .5
    result = reg_p2v.register_points_to_volume(**data)
    assert result.inlier_fraction == .85
    assert result.heldout_tre_mm < .1


def test_signed_distance_and_physical_gradient_of_an_oblique_plane():
    rotation = Rotation.from_euler("xyz", [.73, .1, 2.]).as_matrix()
    linear = rotation @ np.diag([.35, .53, .72])
    origin = np.array([14., -37., 29.])
    data = np.broadcast_to(np.arange(18), (11, 12, 18))
    field = reg_p2v._DistanceField(data, 8.25, origin, linear)
    ijk = np.array([[8.25, 6.2, 4.], [6.25, 4., 5.1], [9.25, 5.4, 6.]])
    distance, gradient = field.sample(ijk @ linear.T + origin, 1.)
    np.testing.assert_allclose(distance, [0., -.7, .35], atol=1e-12)
    np.testing.assert_allclose(gradient, np.tile(rotation[:, 0], (3, 1)), atol=1e-12)


def test_sphere_does_not_supply_rotation_constraints_through_discretization():
    k, j, i = np.ogrid[-16:17, -16:17, -16:17]
    volume = i*i + j*j + k*k
    points = np.random.default_rng(4).normal(size=(200, 3))
    points *= 9 / np.linalg.norm(points, axis=1)[:, None]
    with pytest.raises(RegistrationError, match="Unobservable"):
        reg_p2v.register_points_to_volume(
            points + 16, volume, np.eye(4), np.eye(4), iso_value=81.)


@pytest.mark.parametrize("winding", [1, -1])
def test_disconnected_spherical_surfaces_with_normals(winding):
    centers = np.array([[-13., 4., -1.], [-5., -6., 2.], [6., -5., 0.], [13., 6., 1.]])
    radii = np.array([4., 4.75, 3.5, 5.])
    k, j, i = np.ogrid[-30:31, -36:37, -52:53]
    field = np.minimum.reduce([
        np.sqrt((i*.5-x)**2 + (j*.5-y)**2 + (k*.5-z)**2) - r
        for (x, y, z), r in zip(centers, radii)])
    affine = np.diag([.5, .5, .5, 1.])
    affine[:3, 3] = [-26., -18., -15.]
    rng = np.random.default_rng(42)
    normals = rng.normal(size=(4, 255, 3))
    normals /= np.linalg.norm(normals, axis=2, keepdims=True)
    surface = centers[:, None, :] + radii[:, None, None] * normals
    points = np.vstack([surface.reshape(-1, 3), rng.uniform(-16, 16, (180, 3))])
    axis = Rotation.random(random_state=rng).as_matrix()[0]
    seed = _pose(Rotation.from_rotvec(np.deg2rad(8) * axis).as_matrix(), [3., -3., 3.])
    normals = np.vstack([normals.reshape(-1, 3), rng.normal(size=(180, 3))])
    result = reg_p2v.register_points_to_volume(
        points, field, affine, seed, iso_value=0., normals_ios=winding * normals,
        heldout_ios_mm=centers, heldout_lps_mm=centers)
    assert result.heldout_tre_mm < .1
    assert result.normal_agreement_fraction > .95


def test_support_and_spread_limits_cannot_be_evaded_by_dropped_points():
    data = _problem()
    data["points_ios_mm"][850:] += 1000.
    with pytest.raises(RegistrationError, match="overlap"):
        reg_p2v.register_points_to_volume(**data, min_inlier_fraction=.851)
    with pytest.raises(RegistrationError, match="spread"):
        reg_p2v.register_points_to_volume(**data, min_spread_ratio=.95)


@pytest.mark.parametrize("name, value", [
    ("normals_ios", np.zeros((1000, 3))), ("normals_ios", np.ones((999, 3))),
    ("min_spread_ratio", True), ("min_inlier_fraction", np.nan),
    ("max_iterations", 0), ("init_ios_mm", np.ones((5, 3))),
])
def test_invalid_options(name, value):
    with pytest.raises(RegistrationError):
        reg_p2v.register_points_to_volume(**_problem(), **{name: value})


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, True, np.bool_(False)])
@pytest.mark.parametrize("name", ["points_ios_mm", "affine_lps_mm", "init_T_lps_from_ios",
                                  "volume_cbct", "iso_value", "heldout_lps_mm"])
def test_invalid_numbers(name, bad):
    data = _problem()
    if name == "iso_value":
        data[name] = bad
    elif isinstance(bad, (np.bool_, bool)):
        if name == "volume_cbct":
            data[name] = data[name] > 1
        else:
            data[name] = data[name].tolist()
            data[name][0][0] = bad
    else:
        data[name].flat[0] = bad
    with pytest.raises(RegistrationError):
        reg_p2v.register_points_to_volume(**data)


@pytest.mark.parametrize("name", ["affine_lps_mm", "init_T_lps_from_ios"])
@pytest.mark.parametrize("defect", ["mirror", "singular", "shear", "projective"])
def test_invalid_coordinates(name, defect):
    data = _problem()
    m = data[name]
    if defect == "mirror":
        m[:3, 0] = -m[:3, 0]
    elif defect == "singular":
        m[:3, 0] = 0
    elif defect == "shear":
        m[:3, 1] += .1 * m[:3, 0]
    else:
        m[3, 0] = .1
    with pytest.raises(RegistrationError):
        reg_p2v.register_points_to_volume(**data)


@pytest.mark.parametrize("defect", ["too_few", "collinear", "tilted_plane", "thin", "empty",
                                    "outside", "rank", "missing_pair", "budget", "bool_budget"])
def test_unobservable_or_incomplete_fit_rejected(defect):
    data = _problem()
    p = data["points_ios_mm"]
    if defect == "too_few":
        data["points_ios_mm"] = p[:2]
    elif defect == "collinear":
        p[:, 1:] = 0
    elif defect in ("tilted_plane", "thin"):
        p[:, 2] = .3 * p[:, 0] + .7 * p[:, 1] + p[:, 2] * (1e-5 if defect == "thin" else 0.)
    elif defect == "empty":
        data["volume_cbct"][:] = 0
    elif defect == "outside":
        p += 10000
    elif defect == "rank":
        data["volume_cbct"][:] = np.arange(data["volume_cbct"].shape[0])[:, None, None]
        data["iso_value"] = 33.5
    elif defect == "missing_pair":
        data.pop("heldout_lps_mm")
    else:
        data["max_iterations"] = True if defect == "bool_budget" else 1
    with pytest.raises(RegistrationError):
        reg_p2v.register_points_to_volume(**data)
