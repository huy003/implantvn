"""V2-06 numerical probes. All dimensions and gate values here are synthetic."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ivn import bite, frames, reg, reg_auto as auto, reg_stability as stability
from ivn.geom import phantom_bite
from ivn.geom.phantom_ios import _build_icosphere, make_ios_cbct_phantom

GATES = reg.RegistrationConfig(.5, .5, .4, 2.5, 3, .1, .08, 4)
CFG = auto.AutoRegConfig(500, 4000, 15., .5, 20, 3, 1600, 3., .45, .5, .9, 10., 8., .9,
                         False, True, False, 0)
STAB = stability.StabilityConfig(3, 7, .2, 2., .1, .3, 1., .1, .2)
BITE = bite.BiteConfig(.35, .35, .65, .65, .12, .12, .8, .03, .5, 15., 200.)
POINTS = np.array([[0., 0, 0], [12., 0, 0], [3., 17, 0], [-8., 2, 4]])
IDS = (11, 13, 22, 24)


def _pose(deg):
    t = np.eye(4)
    t[:3, :3] = Rotation.from_euler("z", deg, degrees=True).as_matrix()
    t[:3, 3] = [19, -4, 8]
    return t


@pytest.mark.parametrize("n,angle", [(3, 145), (4, -37)])
def test_fdi_order_before_crop_and_chirality(n, angle):
    t = _pose(angle)
    ios = reg.ToothCenters(IDS[:n], POINTS[:n])
    dst = reg.ToothCenters(ios.fdi[::-1], frames.apply(t, ios.points)[::-1])
    fit, _, _ = reg.tooth_initial_pose(ios, dst, jaw="upper", config=GATES)
    np.testing.assert_allclose(fit, t, atol=1e-12)
    if n == 4:
        reflected = dst.points.copy()
        reflected[:, 2] = 16 - reflected[:, 2]
        with pytest.raises(reg.RegistrationError):
            reg.tooth_initial_pose(ios, replace(dst, points=reflected), jaw="upper", config=GATES)


@pytest.mark.parametrize("ids", [(11, 13, 22, 25), (11, 13, 22, 22), (11, 13, 22),
                                 (11, 13, 22, None), (11, 13, 22, 29), (31, 33, 42, 44),
                                 (13, 11, 22, 24)])
def test_wrong_or_missing_tooth_rejected(ids):
    with pytest.raises(reg.RegistrationError):
        reg.tooth_initial_pose(reg.ToothCenters(IDS, POINTS), reg.ToothCenters(ids, POINTS),
                               jaw="upper", config=GATES)


def test_collinear_tooth_and_unpaired_input():
    line = reg.ToothCenters(IDS[:3], np.arange(9.).reshape(3, 3))
    with pytest.raises(reg.RegistrationError):
        reg.tooth_initial_pose(line, line, jaw="upper", config=GATES)
    v, f = _build_icosphere(2)
    with pytest.raises(auto.AutoRegError):
        auto.propose_ios_to_cbct(v, f, v, v, gates=GATES, config=CFG, stability=STAB, teeth_ios=line)


def test_planar_fdi_half_turn_preserves_tilted_arch_normal():
    plane = POINTS.copy()
    plane[:, 2] = 0
    tilt = Rotation.from_euler("x", 55, degrees=True)
    ios = reg.ToothCenters(IDS, tilt.apply(plane))
    yaw = tilt * Rotation.from_euler("z", 180, degrees=True) * tilt.inv()
    dst = reg.ToothCenters(IDS, yaw.apply(ios.points))
    fit, _, _ = reg.tooth_initial_pose(ios, dst, jaw="upper", config=GATES)
    np.testing.assert_allclose(fit[:3, :3], yaw.as_matrix(), atol=1e-12)
    mirrored = tilt.apply(plane @ np.diag([1., -1., 1.]))
    with pytest.raises(reg.RegistrationError, match="planar"):
        reg.tooth_initial_pose(ios, replace(dst, points=mirrored), jaw="upper", config=GATES)


def test_both_public_paths_use_fdi_and_keep_full_qc():
    ph = make_ios_cbct_phantom(noise_sd_mm=0., seed=73)
    v, f = ph["ios_vertices"], ph["ios_faces"]
    dst, faces = ph["cbct_surface_vertices"], ph["cbct_surface_faces"]
    t = ph["gt_transform_ios_to_cbct"]
    centers = dst.reshape(ph["tooth_count"], -1, 3).mean(1)[[0, 3, 6, -1]]
    ios = reg.ToothCenters(IDS, frames.apply(np.linalg.inv(t), centers))
    target = reg.ToothCenters(IDS[::-1], centers[::-1])
    extra = np.full((5, 3), 190.)
    prop = auto.propose_ios_to_cbct(
        v, f, np.vstack([dst, extra]), np.vstack([ph["cbct_surface_normals"], extra]),
        teeth_ios=ios, teeth_cbct=target, tooth_jaw="upper", config=CFG, gates=GATES, stability=STAB)
    assert prop.status == "ESTIMATED" and prop.method == "tooth_id"
    assert prop.metrics["branches"]["tooth_id"]["crop_points"] < prop.metrics["target_points"]
    assert prop.metrics["tooth_max_drift_mm"] < 1e-8
    np.testing.assert_allclose(prop.transform_ios_to_cbct, t, atol=1e-8)
    result = reg.register_ios_to_cbct(
        v, f, (dst, faces), config=GATES, fit_landmarks_ios=ios.points, fit_landmarks_cbct=target.points,
        tooth_ids_ios=IDS, tooth_ids_cbct=target.fdi, tooth_jaw="upper", reference_tooth_count=ph["tooth_count"])
    np.testing.assert_allclose(result.transform_ios_to_cbct, t, atol=1e-8)


@pytest.mark.parametrize("limit", [3., 15.])
@pytest.mark.parametrize("fraction,expected", [(-.01, 1.), (0., 1.), (.5, 1.5), (1., 2.)])
def test_rotation_prior_can_favor_a_wrong_seed(limit, fraction, expected):
    angle = limit + fraction * (180. - limit)
    truth, candidate = _pose(0), _pose(angle)
    probes = np.array([[-20., 0, 0], [20., 0, 0]])
    errors = np.linalg.norm(frames.apply(candidate, probes) - frames.apply(truth, probes), axis=1)
    np.testing.assert_allclose(errors, 40 * np.sin(np.radians(angle / 2)), atol=1e-12)
    assert reg.rotation_penalty(truth, candidate, threshold_deg=limit) == pytest.approx(expected)
    assert reg.rotation_penalty(candidate, truth, threshold_deg=limit) == pytest.approx(expected)
    assert reg.rotation_penalty(candidate, candidate, threshold_deg=limit) == 1


def test_penalty_ablation_with_equal_support_on_each_side():
    # A synthetic competing local minimum. Raw surface RMS favors truth.
    # Multiplying by the angular cost risks selecting the wrong basin.
    poses = [_pose(0.), _pose(15.)]
    raw = np.array([.2, .202])
    probes = np.array([[-20., 0, 0], [20., 0, 0]])
    for seed, expected_choice in zip(poses, [0, 1]):
        weighted = raw * [reg.rotation_penalty(seed, p, threshold_deg=3) for p in poses]
        assert raw.argmin() == 0 and weighted.argmin() == expected_choice
        err = frames.apply(poses[weighted.argmin()], probes) - frames.apply(poses[0], probes)
        np.testing.assert_allclose(np.linalg.norm(err, axis=1), 40 * np.sin(np.pi / 24) * expected_choice)


def test_icp_no_fallback_insufficient_flat_zero_mse_or_exhaustion():
    rng = np.random.default_rng(33)
    v = rng.normal(size=(30, 3))
    n = rng.normal(size=v.shape)
    n /= np.linalg.norm(n, axis=1)[:, None]
    flat = v.copy()
    flat[:, 2] = 0
    for p, normal, iterations in ((flat, np.tile([0., 0., 1.], (30, 1)), 12),
                                   (v[:5], n[:5], 12), (v, n, 1)):
        result = reg._icp_single_sign(p, normal, p, normal, cKDTree(p), 1., stages=((1., iterations),))
        assert not result[1]  # even though the initial MSE is exactly zero
    assert reg._icp_single_sign(v, n, v, -n, cKDTree(v), -1.)[1]


def test_unconverged_restart_cannot_report_stable(monkeypatch):
    v, f = _build_icosphere(2)
    monkeypatch.setattr(stability, "_icp_single_sign", lambda *args: (np.eye(4), False, 1., 0., len(v)))
    report = stability.check_registration_stability(v, f, v, f, np.eye(4), config=STAB)
    assert report.n_failed == STAB.n_starts and not report.stable


def test_composition_and_reflection():
    a, b = _pose(35), _pose(-84)
    np.testing.assert_allclose(auto._compose_delta(a, b), a @ b, atol=1e-12)
    assert not np.allclose(a @ b, b @ a)
    with pytest.raises(frames.FrameError):
        auto._compose_delta(np.diag([-1., 1., 1., 1.]), b)


def test_rank_indices_clipping_and_closed_score_interval():
    h = np.arange(20., dtype=float)
    s = reg._scanbody_scores(h, np.array([19]))
    # Rank 1 is now 0, rank 19 is 18. Boundary contributes zero before sorting.
    np.testing.assert_allclose(s[:-1], h[:-1] / 9 - 1)
    assert s[-1] == 0
    scores = np.array([np.nextafter(.6, 0.), .6, .95, np.nextafter(.95, 1.)])
    assert reg._scanbody_score_mask(scores).tolist() == [False, True, True, False]
    for invalid in ([], [1.] * 20, [1., np.nan]):
        with pytest.raises(reg.RegistrationError):
            reg._scanbody_scores(invalid, np.array([], int))
    for n in range(2, 20):
        with pytest.raises(reg.RegistrationError):
            reg._scanbody_scores(np.linspace(-1, 1, n), np.array([], int))


def test_signed_projection_two_holes_and_reversal():
    v, f = _rough()
    # Remove one face and a disjoint vertex star. Compact to referenced IDs.
    star = np.where((f == 0).any(axis=1))[0]
    ring = np.setdiff1d(f[star].ravel(), [0])
    hole = np.flatnonzero(~np.isin(f, np.r_[0, ring]).any(1))[0]
    keep = np.delete(f, np.r_[star, hole], axis=0) - 1
    scores = reg._scanbody_target_scores(v[1:], keep)
    assert np.all(scores[ring - 1] == 0) and np.any(scores[f[hole] - 1] != 0)
    reverse = reg._scanbody_target_scores(v[1:], keep[:, ::-1])
    assert np.corrcoef(scores, reverse)[0, 1] < -.99


@pytest.mark.parametrize("angle,count", [(39.999, 0), (40., 0), (40.001, 2)])
def test_edge_and_voxel_depend_on_b(angle, count):
    theta = np.radians(angle)
    v = np.array([[0., 0, 0], [1., 0, 0], [0., 1, 0], [0., -np.cos(theta), np.sin(theta)]])
    f = np.array([[0, 1, 2], [1, 0, 3]])
    ids, step = reg._scanbody_source_edges(v, f)
    assert len(ids) == count
    assert step == pytest.approx(float(np.float32(.6)) * (3 + 2 * np.sqrt(2)) / 5)
    assert reg._scanbody_source_edges(2 * v, f)[1] == pytest.approx(2 * step)
    dense = np.vstack([v, np.repeat(v[:1], 50, axis=0)])
    assert not np.allclose(v.mean(0), dense.mean(0))
    np.testing.assert_allclose(auto._box_translation(dense, v + 2)[:3, 3], 2)


def test_each_bin_axis_coordinate_and_reciprocal_boundary():
    shot = np.ones((365, 361))
    np.fill_diagonal(shot, np.nan)
    xyz = np.zeros((365, 3))
    np.fill_diagonal(xyz[361:], np.nan)
    assert np.flatnonzero(auto._shot_rows(xyz, shot)).tolist() == [364]
    q, r = np.array([[0.]]), np.array([[1.], [2.]])
    assert auto._neighbors(q, r, 1., 15).size == 0
    assert auto._neighbors(q, r, 1., 1, reciprocal=True).tolist() == [[0, 0]]
    assert auto._neighbors(q, r, 3., 15).tolist() == [[0, 0], [0, 1]]
    for x, y in ((q, np.array([[-1.], [1.]])), (np.array([[-1.], [1.]]), q)):
        assert auto._neighbors(x, y, 1., 1, reciprocal=True).size == 0


def _rough():
    v, f = _build_icosphere(2)
    return v * [8., 6., 5.] * (1 + np.random.default_rng(72).uniform(-.12, .12, (len(v), 1))), f


@pytest.mark.parametrize("reverse", [False, True])
def test_scanbody_sac_to_icp_with_supplied_descriptors(reverse):
    v, f = _rough()
    t = _pose(65)
    dst = frames.apply(t, v)
    shot = np.zeros((len(v), 361))
    np.fill_diagonal(shot, 1.)
    shot[:, 352:] = np.eye(3).ravel()
    features = auto.ScanbodyFeatures(f, shot, shot, .25)
    prop = auto.propose_ios_to_cbct(v, f[:, ::-1] if reverse else f, dst, reg._compute_vertex_normals(dst, f),
                                    scanbody=features, config=CFG, gates=GATES, stability=STAB)
    assert prop.status == "ESTIMATED", prop.reasons
    assert prop.metrics["branches"]["scanbody"]["sac_inliers"] >= 3
    np.testing.assert_allclose(prop.transform_ios_to_cbct, t, atol=1e-9)


def test_symmetric_shot_and_missing_faces_never_start_icp(monkeypatch):
    v, f = _rough()
    shot = np.ones((len(v), 361))
    monkeypatch.setattr(reg, "_icp_single_sign", lambda *a, **kw: pytest.fail("ICP after SAC failure"))
    for faces in (f, f[:10]):
        prop = auto.propose_ios_to_cbct(v, faces, v, reg._compute_vertex_normals(v, f), config=CFG,
                                        scanbody=auto.ScanbodyFeatures(f, shot, shot, 1.), gates=GATES, stability=STAB)
        assert prop.status == "UNKNOWN" and prop.best_candidate is None


def test_symmetric_geometry_veto_even_with_unique_descriptor_ids():
    v, f = _build_icosphere(2)
    _, ids = np.unique(np.round(np.abs(v), 8), axis=0, return_inverse=True)
    radii = np.random.default_rng(3).uniform(-.15, .15, (len(v), 1))
    v = v * [8., 6., 5.] * (1 + radii[ids.ravel()])
    shot = np.zeros((len(v), 361))
    np.fill_diagonal(shot, 1.)
    shot[:, 352:] = np.eye(3).ravel()
    prop = auto.propose_ios_to_cbct(v, f, v, reg._compute_vertex_normals(v, f),
                                    scanbody=auto.ScanbodyFeatures(f, shot, shot, .1),
                                    config=replace(CFG, use_pca_yaw=False), gates=GATES, stability=STAB)
    assert prop.metrics["branches"]["scanbody"]["sac_inliers"] >= 3
    assert prop.status == "UNKNOWN" and prop.transform_ios_to_cbct is None
    assert "mo_ho: scanbody half-turn" in prop.reasons


def test_sac_outlier_and_degenerate_inputs():
    x = np.random.default_rng(134).normal(size=(18, 3)) * 10
    y = frames.apply(_pose(45), x)
    y[0] += 20
    count, pose = auto._scanbody_consensus(x, y, CFG, GATES)
    assert count == 17
    np.testing.assert_allclose(pose, _pose(45), atol=1e-12)
    line = np.arange(12.).reshape(4, 3)
    for p in (x[:2], line):
        with pytest.raises(auto.AutoRegError):
            auto._scanbody_consensus(p, p, CFG, GATES)


def test_sac_equal_support_uses_squared_error_and_vetoes_distinct_rival():
    tetra = np.array([[0., 0, 0], [4., 0, 0], [0., 4, 0], [0., 0, 4]])
    src = np.vstack([tetra - 10, tetra + 10])
    dst = src.copy()
    dst[:4, 0] += 3
    dst[0, 1] += .1  # First tetrahedron has a nonzero fit residual.
    rng = np.random.default_rng(71)
    for _ in range(8):
        order = rng.permutation(len(src))
        n, pose = auto._scanbody_consensus(src[order], dst[order], CFG, GATES)
        assert n == 4
        np.testing.assert_allclose(pose, np.eye(4), atol=1e-12)
    dst[:4, 0] += 9  # Same support, now beyond distinct_shift_mm.
    with pytest.raises(auto.AutoRegError, match="Ambiguous"):
        auto._scanbody_consensus(src, dst, CFG, GATES)


@pytest.mark.parametrize("mode", ["clean", "upper_only_bite", "lower_only_bite", "insufficient_overlap"])
def test_bite_plane_pair_both_arches(mode):
    ph = (phantom_bite.make_clean_bite_phantom(seed=13) if mode == "clean"
          else phantom_bite.make_adversarial_bite_phantom(mode, seed=13))
    result = bite.align_bite(ph["upper_cbct_vertices"], ph["upper_cbct_faces"], ph["lower_ios_vertices"],
                             ph["lower_ios_faces"], ph["bite_ios_vertices"], ph["bite_ios_faces"], config=BITE)
    if mode != "clean":
        assert not result.passed
        return
    assert result.passed, result.reasons
    for role in ("lower", "bite"):
        pose = getattr(result, f"T_{role}_to_cbct")
        pts = ph[f"eval_points_{role}_ios"]
        np.testing.assert_allclose(frames.apply(pose, pts), ph[f"eval_points_{role}_cbct"], atol=1e-6)
    assert max(result.provenance["plane_pair_step_rms_mm"].values()) < 1e-6
