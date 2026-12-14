"""Independent adversarial and analytical probes for V2-06 (AUDIT-V206).

All geometry, thresholds, and fixtures here are synthetic.
"""
from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pytest
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ivn import bite, frames, reg, reg_auto as auto, reg_stability as stability
from ivn.geom import phantom_bite
from ivn.geom.phantom_ios import _build_icosphere, make_ios_cbct_phantom

GATES = reg.RegistrationConfig(0.5, 0.5, 0.4, 2.5, 3, 0.1, 0.08, 4)
CFG = auto.AutoRegConfig(
    500, 4000, 15.0, 0.5, 20, 3, 1600, 3.0, 0.45, 0.5, 0.9, 10.0, 8.0, 0.9,
    False, True, False, 0,
)
STAB = stability.StabilityConfig(3, 7, 0.2, 2.0, 0.1, 0.3, 1.0, 0.1, 0.2)
BITE = bite.BiteConfig(0.35, 0.35, 0.65, 0.65, 0.12, 0.12, 0.8, 0.03, 0.5, 15.0, 200.0)


def _rigid(deg: tuple[float, float, float] | float, trans=(14.0, -7.0, 9.0)) -> np.ndarray:
    t = np.eye(4, dtype=np.float64)
    if isinstance(deg, (int, float)):
        t[:3, :3] = Rotation.from_euler("z", float(deg), degrees=True).as_matrix()
    else:
        t[:3, :3] = Rotation.from_euler("xyz", deg, degrees=True).as_matrix()
    t[:3, 3] = np.asarray(trans, dtype=np.float64)
    return t


def _rough_icosphere(seed: int = 72) -> tuple[np.ndarray, np.ndarray]:
    v, f = _build_icosphere(2)
    radii = 1.0 + np.random.default_rng(seed).uniform(-0.12, 0.12, (len(v), 1))
    return v * np.array([8.0, 6.0, 5.0]) * radii, f


# ---------------------------------------------------------------------------
# 1. FDI & Scanbody seed validation (reg.py, reg_auto.py)
# ---------------------------------------------------------------------------

def test_audit_fdi_asymmetric_partial_match_and_mirror_reject():
    # Non-mirror-symmetric non-coplanar FDI set (11, 13, 16, 24) must succeed when both arches agree.
    pts = np.array([[0.0, 0.0, 0.0], [10.0, 2.0, 1.0], [18.0, -6.0, 3.0], [-11.0, 5.0, 5.0]])
    fdi_asym = (11, 13, 16, 24)
    t = _rigid((12.0, -18.0, 132.0))
    ios = reg.ToothCenters(fdi_asym, pts)
    cbct = reg.ToothCenters(fdi_asym[::-1], frames.apply(t, pts)[::-1])
    fit, src, dst = reg.tooth_initial_pose(ios, cbct, jaw="upper", config=GATES)
    np.testing.assert_allclose(fit, t, atol=1e-12)
    np.testing.assert_allclose(src, pts, atol=1e-12)
    np.testing.assert_allclose(dst, frames.apply(t, pts), atol=1e-12)

    # Mirror-swapped labels (21, 23, 26, 14) must be rejected.
    with pytest.raises(reg.RegistrationError):
        reg.tooth_initial_pose(ios, reg.ToothCenters((21, 23, 26, 14), dst), jaw="upper", config=GATES)

    # 3D reflection (det == -1) must be blocked before Kabsch.
    reflected = dst.copy()
    reflected[:, 2] *= -1.0
    with pytest.raises(reg.RegistrationError):
        reg.tooth_initial_pose(ios, reg.ToothCenters(fdi_asym, reflected), jaw="upper", config=GATES)

    # Non-tuple/list FDI or boolean FDI elements must be rejected.
    with pytest.raises(reg.RegistrationError):
        reg.tooth_initial_pose(reg.ToothCenters(np.array(fdi_asym), pts), cbct, jaw="upper", config=GATES)  # type: ignore[arg-type]


def test_audit_coplanar_fdi_mirror_behavior_and_surface_fail_closed():
    # A proper 180-degree flip can fit this reflection with zero residual.
    # Reject the ambiguous planar seed before it reaches surface ICP.
    pts_planar = np.array([[0.0, 0.0, 0.0], [12.0, 0.0, 0.0], [15.0, 10.0, 0.0], [-5.0, 12.0, 0.0]])
    pts_mirror = pts_planar.copy()
    pts_mirror[:, 1] *= -1.0
    with pytest.raises(reg.RegistrationError):
        reg.tooth_initial_pose(
            reg.ToothCenters((11, 13, 22, 24), pts_planar),
            reg.ToothCenters((11, 13, 22, 24), pts_mirror),
            jaw="upper",
            config=GATES,
        )

    # End-to-end surface ICP in propose_ios_to_cbct still fails closed (STATUS_UNKNOWN)
    # when planar mirrored centers invert the 3D arch upside down onto the CBCT surface.
    ph = make_ios_cbct_phantom(noise_sd_mm=0.0, seed=73)
    v, f = ph["ios_vertices"], ph["ios_faces"]
    dst, nrm = ph["cbct_surface_vertices"], ph["cbct_surface_normals"]
    centers_3d = dst.reshape(ph["tooth_count"], -1, 3).mean(1)[[0, 3, 6, -1]]
    z_plane = float(np.mean(centers_3d[:, 2]))
    c_cbct_planar = centers_3d.copy()
    c_cbct_planar[:, 2] = z_plane
    c_ios_mir = c_cbct_planar.copy()
    c_ios_mir[:, 1] *= -1.0
    prop = auto.propose_ios_to_cbct(
        v, f, dst, nrm,
        teeth_ios=reg.ToothCenters((11, 13, 22, 24), c_ios_mir),
        teeth_cbct=reg.ToothCenters((11, 13, 22, 24), c_cbct_planar),
        tooth_jaw="upper",
        config=CFG,
        gates=GATES,
        stability=STAB,
    )
    assert prop.status == auto.STATUS_UNKNOWN
    assert prop.transform_ios_to_cbct is None


def test_audit_scanbody_consensus_order_independence():
    rng = np.random.default_rng(7)
    gates_low = replace(GATES, min_icp_fitness=0.1)
    src_true = rng.normal(size=(14, 3)) * 10.0
    t_true = _rigid((0.0, 0.0, 50.0), (10.0, -5.0, 3.0))
    dst_true = frames.apply(t_true, src_true)

    p1 = np.array([[0.0, 0.0, 0.0], [8.0, 0.0, 0.0], [0.0, 9.0, 0.0]])
    q1 = p1.copy()
    p2 = np.array([[1.0, 1.0, 1.0], [9.0, 1.0, 1.0], [1.0, 10.0, 1.0]])
    q2 = frames.apply(_rigid((0.0, 90.0, 0.0), (20.0, 20.0, 20.0)), p2)

    n_true, pose_true = auto._scanbody_consensus(
        np.vstack([src_true, p1, p2]),
        np.vstack([dst_true, q1, q2]),
        CFG,
        gates_low,
    )
    assert n_true == 14

    # Permuting the exact same point pairs so outliers appear first must return the same 14-inlier pose.
    n_perm, pose_perm = auto._scanbody_consensus(
        np.vstack([p1, p2, src_true]),
        np.vstack([q1, q2, dst_true]),
        CFG,
        gates_low,
    )
    assert n_perm == n_true
    np.testing.assert_allclose(pose_perm, pose_true, atol=1e-9)


def test_audit_scanbody_small_n_and_degenerate_geometry():
    # N = 1 -> a == b -> indeterminate ranks.
    with pytest.raises(reg.RegistrationError):
        reg._scanbody_scores(np.array([1.0]), np.array([], dtype=int))

    # P2 small-N rank observation (matches Worker 140046d60 int(0.05*N)=0 for N<=19):
    # single negative outlier pulls a=min(h), placing flat h=0 interior vertices into [0.60, 0.95].
    h_small = np.array([-10.0] + [0.0] * 17 + [2.0])
    with pytest.raises(reg.RegistrationError):
        reg._scanbody_scores(h_small, np.array([], dtype=int))

    # Flat planar open grid (all h == 0) -> indeterminate ranks.
    gx, gy = np.meshgrid(np.linspace(0.0, 5.0, 5), np.linspace(0.0, 5.0, 5))
    vp = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(25)])
    fp = []
    for i in range(4):
        for j in range(4):
            a = i * 5 + j
            fp.append([a, a + 1, a + 5])
            fp.append([a + 1, a + 6, a + 5])
    with pytest.raises(reg.RegistrationError):
        reg._scanbody_target_scores(vp, np.asarray(fp, dtype=np.int64))

    # Subnormal / zero-area sliver triangle must raise RegistrationError, never produce NaN/0/0.
    v_sliv = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.5, 1e-309, 0.0], [0.5, 0.5, 0.5]])
    f_sliv = np.array([[0, 1, 4], [1, 2, 4], [2, 0, 4], [0, 3, 1]], dtype=np.int64)
    with pytest.raises(reg.RegistrationError):
        reg._scanbody_target_scores(v_sliv, f_sliv)

    # Inconsistent winding on shared interior edge must be rejected.
    v_ico, f_ico = _rough_icosphere()
    f_bad = f_ico.copy()
    f_bad[0] = f_bad[0, ::-1]
    with pytest.raises(reg.RegistrationError):
        reg._scanbody_target_scores(v_ico, f_bad)
    with pytest.raises(reg.RegistrationError):
        reg._scanbody_source_edges(v_ico, f_bad)


def test_audit_scanbody_pinched_interior_vertex_observation():
    # Reject the shared vertex even though every edge has two incident faces.
    v1, f1 = _build_icosphere(1)
    v2, f2 = _build_icosphere(1)
    v2 = v2 - (v2[0] - v1[0]) + np.array([3.0, 0.0, 0.0]) - np.array([3.0, 0.0, 0.0])
    # Displace non-shared vertices so meshes don't coincide while sharing vertex 0
    v2[1:] += np.array([4.0, 0.0, 0.0])
    f2_m = np.where(f2 == 0, 0, f2 + len(v1) - 1)
    v_pinch = np.vstack([v1, v2[1:]])
    f_pinch = np.vstack([f1, f2_m])
    with pytest.raises(reg.RegistrationError):
        reg._scanbody_target_scores(v_pinch, f_pinch)


def test_audit_scanbody_kabsch_never_returns_reflection():
    # Reflected 3D non-coplanar correspondence set must fail SAC, never return det == -1.
    rng = np.random.default_rng(19)
    src = rng.normal(size=(16, 3)) * 10.0
    dst = src @ np.diag([-1.0, 1.0, 1.0])
    with pytest.raises(auto.AutoRegError):
        auto._scanbody_consensus(src, dst, CFG, GATES)


# ---------------------------------------------------------------------------
# 2. Unobservable ICP, SHOT NaN/Inf, Neighbors & Rotation Prior
# ---------------------------------------------------------------------------

def test_audit_unobservable_hinge_line_cylinder_and_nan_weights():
    rng = np.random.default_rng(42)
    # Hinge line: all points lie on X-axis (y=0, z=0) -> rotation about X-axis is unobservable.
    t_vals = np.linspace(-10.0, 10.0, 20)
    hinge_p = np.column_stack([t_vals, np.zeros(20), np.zeros(20)])
    hinge_n = rng.normal(size=(20, 3))
    hinge_n /= np.linalg.norm(hinge_n, axis=1, keepdims=True)
    with pytest.raises(reg._UnobservableStep):
        reg._point_to_plane_step(hinge_p, hinge_p, hinge_n, np.ones(20), max_trans_mm=2.0)

    # Cylinder around Z-axis: rotation about Z and translation along Z are unobservable.
    theta = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False)
    cyl_p = np.column_stack([5.0 * np.cos(theta), 5.0 * np.sin(theta), np.linspace(-3.0, 3.0, 24)])
    cyl_n = np.column_stack([np.cos(theta), np.sin(theta), np.zeros(24)])
    with pytest.raises(reg._UnobservableStep):
        reg._point_to_plane_step(cyl_p, cyl_p, cyl_n, np.ones(24), max_trans_mm=2.0)

    # NaN weight must raise _UnobservableStep.
    w_nan = np.ones(24)
    w_nan[0] = np.nan
    with pytest.raises(reg._UnobservableStep):
        reg._point_to_plane_step(cyl_p, cyl_p, cyl_n, w_nan, max_trans_mm=2.0)

    # _icp_single_sign on hinge line must return converged=False, n_inliers=0, rms=None (even at MSE=0).
    t_icp, conv, fit, rms, n_in = reg._icp_single_sign(
        hinge_p, hinge_n, hinge_p, hinge_n, cKDTree(hinge_p), 1.0, stages=((1.0, 12),),
    )
    assert not conv and fit == 0.0 and rms is None and n_in == 0
    frames.assert_rigid(t_icp)


def test_audit_short_icp_returns_none_on_unobservable_or_sparse():
    rng = np.random.default_rng(55)
    flat = rng.normal(size=(30, 3))
    flat[:, 2] = 0.0
    nrm = np.tile([0.0, 0.0, 1.0], (30, 1))
    assert auto._short_icp(flat, nrm, np.eye(4), cKDTree(flat), flat, nrm, 1.0, ((2.0, 5),), 0.8) is None
    assert auto._short_icp(flat[:15], nrm[:15], np.eye(4), cKDTree(flat), flat, nrm, 1.0, ((2.0, 5),), 0.8) is None


def test_audit_sac_failure_never_falls_back_to_icp(monkeypatch):
    v, f = _rough_icosphere()
    shot = np.zeros((len(v), 361))
    np.fill_diagonal(shot, 1.0)
    shot[:, 352:] = np.eye(3).ravel()
    # Corrupt every bin or frame on target so <3 keypoints remain -> SAC fails before ICP.
    shot_bad = shot.copy()
    shot_bad[:, 175] = np.inf
    monkeypatch.setattr(reg, "_icp_single_sign", lambda *a, **kw: pytest.fail("ICP called after SAC failure"))
    prop = auto.propose_ios_to_cbct(
        v, f, v, reg._compute_vertex_normals(v, f),
        scanbody=auto.ScanbodyFeatures(f, shot, shot_bad, 0.5),
        config=CFG, gates=GATES, stability=STAB,
    )
    assert prop.status == auto.STATUS_UNKNOWN and prop.best_candidate is None


def test_audit_shot_nan_inf_per_bin_axis_coord_and_neighbors():
    for bad_val in (np.nan, np.inf, -np.inf):
        shot = np.ones((10, 361))
        xyz = np.zeros((10, 3))
        shot[0, 0] = bad_val
        shot[1, 175] = bad_val
        shot[2, 351] = bad_val
        shot[3, 352] = bad_val
        shot[4, 360] = bad_val
        xyz[5, 0] = bad_val
        xyz[6, 1] = bad_val
        xyz[7, 2] = bad_val
        assert np.flatnonzero(auto._shot_rows(xyz, shot)).tolist() == [8, 9]

    # k > len(reference) and len(reference) == 1 must work without squeeze bugs.
    q1 = np.array([[0.0, 0.0]])
    r1 = np.array([[0.5, 0.0]])
    assert auto._neighbors(q1, r1, 1.0, 10, reciprocal=False).tolist() == [[0, 0]]
    assert auto._neighbors(q1, r1, 1.0, 1, reciprocal=True).tolist() == [[0, 0]]
    # Exact tie in reference distances rejected by reciprocal=True.
    r_tie = np.array([[0.5, 0.0], [-0.5, 0.0]])
    assert auto._neighbors(q1, r_tie, 1.0, 1, reciprocal=True).size == 0


def test_audit_rotation_penalty_smoothstep_and_reg_gates():
    with pytest.raises(reg.RegistrationError):
        reg.rotation_penalty(np.eye(4), np.eye(4), threshold_deg=10.0)
    angles = np.linspace(0.0, 180.0, 37)
    for limit in (3.0, 15.0):
        vals = [reg.rotation_penalty(np.eye(4), _rigid(float(a), trans=(0, 0, 0)), threshold_deg=limit) for a in angles]
        assert vals[0] == 1.0
        assert vals[-1] == pytest.approx(2.0, abs=1e-12)
        # Monotonically non-decreasing over [0, pi].
        assert all(vals[i] <= vals[i + 1] + 1e-15 for i in range(len(vals) - 1))

    # Thresholds & G1-G3 invariants untouched.
    assert reg._MIN_NORMAL_AGREEMENT == pytest.approx(0.5)
    assert reg._ICP_FINAL_MAX_DIST_MM == pytest.approx(1.0)


def test_audit_composition_order_delta_icp_tsac_tbox():
    t_box = _rigid(0.0, (5.0, -3.0, 2.0))
    t_sac = _rigid((25.0, -40.0, 70.0), (1.0, 2.0, -4.0))
    d_icp = _rigid((-10.0, 15.0, -35.0), (-0.5, 0.3, 0.8))
    composed = auto._compose_delta(d_icp, auto._compose_delta(t_sac, t_box))
    np.testing.assert_allclose(composed, d_icp @ t_sac @ t_box, atol=1e-12)
    assert not np.allclose(d_icp @ t_sac @ t_box, t_box @ t_sac @ d_icp)


def test_audit_stability_unconverged_and_rotation_weights(monkeypatch):
    v, f = _build_icosphere(2)
    # Partial failure: only 1 of 3 restarts fails to converge -> must fail stability.
    calls = {"n": 0}
    real_icp = stability._icp_single_sign

    def _fail_once(*args):
        calls["n"] += 1
        if calls["n"] == 2:
            return np.eye(4), False, 0.9, 0.0, len(v)
        return real_icp(*args)

    monkeypatch.setattr(stability, "_icp_single_sign", _fail_once)
    rep = stability.check_registration_stability(v, f, v, f, np.eye(4), config=STAB)
    assert rep.n_failed == 1
    assert not rep.stable
    assert rep.runs[1].rotation_weight_3deg is None
    assert rep.runs[1].rotation_weight_15deg is None


# ---------------------------------------------------------------------------
# 3. Bite / both arches (bite.py)
# ---------------------------------------------------------------------------

def test_audit_bite_large_pose_swapped_arches_and_degenerate_rejections():
    ph = phantom_bite.make_clean_bite_phantom(seed=13)
    # Large rotation (> 40 deg) and large translation.
    t_big = _rigid((45.0, -50.0, 65.0), (35.0, -40.0, 25.0))
    bite_v_big = frames.apply(t_big, ph["bite_ios_vertices"])
    res_big = bite.align_bite(
        ph["upper_cbct_vertices"], ph["upper_cbct_faces"],
        ph["lower_ios_vertices"], ph["lower_ios_faces"],
        bite_v_big, ph["bite_ios_faces"],
        config=BITE,
    )
    assert res_big.passed, res_big.reasons
    np.testing.assert_allclose(
        frames.apply(res_big.T_lower_to_cbct, ph["eval_points_lower_ios"]),
        ph["eval_points_lower_cbct"],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        frames.apply(res_big.T_bite_to_cbct, frames.apply(t_big, ph["eval_points_bite_ios"])),
        ph["eval_points_bite_cbct"],
        atol=1e-6,
    )
    assert max(res_big.provenance["plane_pair_step_rms_mm"].values()) < 1e-6

    # Swapped arch order (lower passed first, upper passed second): symmetric point-to-triangle check on both.
    res_swap = bite.align_bite(
        ph["lower_ios_vertices"], ph["lower_ios_faces"],
        ph["upper_cbct_vertices"], ph["upper_cbct_faces"],
        ph["bite_ios_vertices"], ph["bite_ios_faces"],
        config=BITE,
    )
    assert res_swap.passed, res_swap.reasons
    inv_lower = np.linalg.inv(res_swap.T_lower_to_cbct)
    np.testing.assert_allclose(
        frames.apply(inv_lower, ph["eval_points_lower_ios"]),
        ph["eval_points_lower_cbct"],
        atol=1e-6,
    )
    assert max(res_swap.provenance["plane_pair_step_rms_mm"].values()) < 1e-6

    # Empty mesh / zero-area flat mesh must raise BiteError.
    with pytest.raises(bite.BiteError):
        bite.align_bite(
            np.zeros((0, 3)), np.zeros((0, 3), dtype=int),
            ph["lower_ios_vertices"], ph["lower_ios_faces"],
            ph["bite_ios_vertices"], ph["bite_ios_faces"],
            config=BITE,
        )
    flat_v = ph["upper_cbct_vertices"].copy()
    flat_v[:, 2] = 0.0
    # Zero-area triangle (collinear points) fails QC.
    deg_v = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [20.0, 0.0, 0.0], [0.0, 20.0, 0.0]])
    deg_f = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    with pytest.raises(bite.BiteError):
        bite.align_bite(
            deg_v, deg_f,
            ph["lower_ios_vertices"], ph["lower_ios_faces"],
            ph["bite_ios_vertices"], ph["bite_ios_faces"],
            config=BITE,
        )

    # _plane_pair_probe on planar rank-deficient contact must return None, never 0.0.
    gx, gy = np.meshgrid(np.linspace(-2.0, 12.0, 5), np.linspace(-2.0, 12.0, 5))
    pv = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(25)])
    pf = np.asarray(
        [[i * 5 + j, i * 5 + j + 1, i * 5 + j + 5] for i in range(4) for j in range(4)]
        + [[i * 5 + j + 1, i * 5 + j + 6, i * 5 + j + 5] for i in range(4) for j in range(4)],
        dtype=np.int64,
    )
    arch_plane = bite._MeshQueryAccel(pv, pf)
    pts_plane = np.column_stack([np.linspace(0.0, 10.0, 20), np.linspace(0.0, 10.0, 20), np.zeros(20)])
    nrm_plane = np.tile([0.0, 0.0, 1.0], (20, 1))
    assert bite._plane_pair_probe(pts_plane, nrm_plane, arch_plane, 1.0) is None
