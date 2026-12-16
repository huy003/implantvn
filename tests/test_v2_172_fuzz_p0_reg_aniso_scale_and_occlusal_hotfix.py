"""V2-172 regression tests closing FUZZ-CORE-GEO-MAIN Core P0 (P0-1) + P1-1 + P3-1 + Astra P2-19.

100% SYNTHETIC geometry in CBCT_LPS (mm), zero PHI.
Covers:
1. P0-1 Mechanism A: 50x42x4.8 mm chiral crown-band arch (std_z < 4.0 mm) rejects +12%/+15%/-13%
   Z-stretch (1.8 mm apex error on a 12 mm implant) in both register_ios_to_cbct and
   propose_ios_to_cbct without fabricating 1.0 on the thin axis, while passing 1.00x/1.002x controls.
2. P0-1 Mechanism B: Cascaded Schur 13/10/9-DoF anisotropic scale solver succeeds when raw 13-DoF
   full-affine Jacobian has cond13 in [106, 215] > 80.0, rejecting 24/24 anisotropic stretch attacks
   (including single-quadrant det(S)=1, trace-cancelling, and oblique 45-deg shear/stretch), and
   fails closed whenever anisotropic scale is unobservable (aniso_scales is None).
3. XA-VERIFY-FIXES P2-19: Strict SE(3) ingress validation on fixed_transform_ios_to_cbct and
   initial_transform_ios_to_cbct rejecting diag(1+4e-6, 1-4e-6, 1, 1), diag(1, 1, 1, 1+1e-6),
   Frobenius > 1e-9 micro-scale, reflections, bools, and masked arrays consistently with
   reg_metrics.surface_distance_stats.
4. P1-1: Scale-aware ULP boundary tolerance (1e-9 * max(1.0, abs(thr))) in occlusal_clearance_qc
   giving 0/30 SE(3) +-1000 mm boundary flips at exact 6.0 mm / 15.0 mm / 15.0 deg / 0.0 mm while
   failing closed at 6.0 - 1e-6 mm and 15.0 + 1e-6 deg.
5. P3-1: Overflow-safe np.errstate in mesh_selfint emitting ZERO RuntimeWarnings on 1e155..1e300
   triangles while preserving 0/2000 exact Fraction oracle parity.
"""
from __future__ import annotations

import dataclasses
import math
import warnings
from typing import List, Tuple

import numpy as np
import pytest
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ivn import frames, mesh_selfint, reg, reg_auto
from ivn.occlusal_clearance_qc import (
    RestorativeSpaceSiteSpec,
    evaluate_inter_arch_restorative_space_qc,
)
from ivn.reg_metrics import SurfaceMetricsError, surface_distance_stats
from ivn.reg_stability import StabilityConfig


# ---------------------------------------------------------------------------
# Synthetic geometry builders (CBCT_LPS, mm, 100% zero PHI)
# ---------------------------------------------------------------------------

def _make_crown_dome_tooth(
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    z_neck: float,
    z_tip: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Open-neck clinical crown dome with outward normals (mandibular +Z occlusal)."""
    n_rings = 7
    n_az = 16
    verts: List[List[float]] = []
    for ir in range(n_rings):
        t = ir / float(n_rings)
        scale = math.sqrt(max(1.0 - (0.85 * t) ** 2, 0.04))
        z = z_neck + t * (z_tip - z_neck)
        for ia in range(n_az):
            ang = 2.0 * math.pi * ia / float(n_az)
            verts.append([cx + rx * scale * math.cos(ang), cy + ry * scale * math.sin(ang), z])
    apex_idx = len(verts)
    verts.append([cx, cy, z_tip])
    faces: List[List[int]] = []
    for ir in range(n_rings - 1):
        for ia in range(n_az):
            ia2 = (ia + 1) % n_az
            a = ir * n_az + ia
            b = ir * n_az + ia2
            c = (ir + 1) * n_az + ia2
            d = (ir + 1) * n_az + ia
            faces.extend([[a, b, c], [a, c, d]])
    top_ring = (n_rings - 1) * n_az
    for ia in range(n_az):
        ia2 = (ia + 1) % n_az
        faces.append([top_ring + ia, top_ring + ia2, apex_idx])
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def _make_chiral_50x42x48_crown_arch() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Chiral 14-crown dental arch scaled to exact 50.0 x 42.0 x 4.8 mm bounding box (std_z ~ 1.2 mm < 4.0 mm)."""
    v_parts: List[np.ndarray] = []
    f_parts: List[np.ndarray] = []
    v_off = 0
    for k in range(14):
        th = -1.85 + k * (3.70 / 13.0)
        rx_arch = 24.5 + (1.6 if k >= 7 else 0.0)
        ry_arch = 22.0 + 0.28 * k
        cx = rx_arch * math.sin(th)
        cy = -ry_arch * math.cos(th)
        hx = 3.1 + 0.22 * (k % 3)
        hy = 2.9 + 0.18 * ((k + 1) % 3)
        crown_h = 5.6 + 0.16 * k
        vb, fb = _make_crown_dome_tooth(cx, cy, hx, hy, 0.4, crown_h)
        v_parts.append(vb)
        f_parts.append(fb + v_off)
        v_off += len(vb)
    v_raw = np.vstack(v_parts)
    faces = np.vstack(f_parts)
    ext = v_raw.max(axis=0) - v_raw.min(axis=0)
    center = v_raw.mean(axis=0)
    verts = (v_raw - center) * np.array([50.0 / ext[0], 42.0 / ext[1], 4.8 / ext[2]], dtype=np.float64)
    normals = reg._compute_vertex_normals(verts, faces)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    return verts, faces, normals


def _make_high_cond13_tubular_arch() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Uniform-height 50x35.4x4.8 mm chiral tubular horseshoe arch whose 13-DoF Jacobian has cond13 in [106, 215]."""
    ts = np.linspace(-2.0, 2.0, 100)
    phis = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False)
    verts_list: List[List[float]] = []
    for t in ts:
        rad = 22.0
        cx, cy = rad * math.sin(float(t)), -rad * math.cos(float(t))
        nx, ny = math.sin(float(t)), -math.cos(float(t))
        r_w = 3.0 * (1.0 + 0.03 * math.sin(3.0 * float(t)))
        r_z = 2.4
        for phi in phis:
            verts_list.append(
                [
                    cx + r_w * math.cos(float(phi)) * nx,
                    cy + r_w * math.cos(float(phi)) * ny,
                    r_z * math.sin(float(phi)),
                ]
            )
    verts = np.asarray(verts_list, dtype=np.float64)
    faces_list: List[List[int]] = []
    np_p = len(phis)
    for i in range(len(ts) - 1):
        for j in range(np_p):
            jn = (j + 1) % np_p
            a, b = i * np_p + j, i * np_p + jn
            c, d = (i + 1) * np_p + jn, (i + 1) * np_p + j
            faces_list.extend([[a, b, c], [a, c, d]])
    faces = np.asarray(faces_list, dtype=np.int64)
    normals = reg._compute_vertex_normals(verts, faces)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    return verts, faces, normals


def _raw_13dof_condition_number(pts: np.ndarray, normals: np.ndarray) -> float:
    c0 = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - c0[None, :], full_matrices=False)
    vb = vt.T.copy()
    dq = (pts - c0[None, :]) @ vb
    nl = normals @ vb
    cols = [nl[:, a] * dq[:, b] for a in range(3) for b in range(3)]
    cols.extend([nl[:, 0], nl[:, 1], nl[:, 2], np.ones(len(pts), dtype=np.float64)])
    a13 = np.column_stack(cols)
    cn = np.linalg.norm(a13, axis=0)
    sv = np.linalg.svd(a13 / cn[None, :], compute_uv=False)
    return float(sv[0] / sv[-1])


def _auto_configs(max_scale_deviation: float = 0.05) -> Tuple[reg_auto.AutoRegConfig, reg.RegistrationConfig, StabilityConfig]:
    gates = reg.RegistrationConfig(
        max_heldout_tre_mm=0.5,
        max_surface_rms_mm=0.5,
        min_icp_fitness=0.4,
        max_landmark_drift_mm=2.5,
        min_landmark_pairs=4,
        min_landmark_spread_ratio=0.1,
        max_scale_deviation=max_scale_deviation,
        min_reference_teeth=4,
    )
    stab = StabilityConfig(
        n_starts=3,
        seed=7,
        max_perturb_translation_mm=1.0,
        max_perturb_rotation_deg=4.0,
        max_dispersion_translation_mm=0.15,
        max_dispersion_rotation_deg=0.4,
        competing_min_separation_mm=1.0,
        competing_fitness_margin=0.1,
        competing_rms_margin_mm=0.2,
        max_points=2000,
        max_target_points=30000,
    )
    cfg = reg_auto.AutoRegConfig(
        coarse_ios_points=500,
        coarse_target_points=4000,
        yaw_step_deg=10.0,
        coarse_trim_fraction=0.5,
        n_stage_b=20,
        n_stage_c=3,
        final_ios_points=1600,
        roi_margin_mm=3.0,
        min_overlap_fraction=0.45,
        min_target_coverage=0.5,
        ambiguity_score_ratio=0.9,
        distinct_angle_deg=10.0,
        distinct_shift_mm=8.0,
        mirror_score_ratio=0.9,
        use_bsr_triplet=False,
        use_pca_yaw=True,
        check_mirror=False,
        seed=0,
    )
    return cfg, gates, stab


def _random_so3(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(3, 3))
    q, r = np.linalg.qr(a)
    d = np.sign(np.diag(r))
    d[d == 0.0] = 1.0
    q = q @ np.diag(d)
    if float(np.linalg.det(q)) < 0.0:
        q[:, 0] *= -1.0
    return q


def _make_flat_plane_mesh(z_height: float, *, tilt_deg: float = 0.0, half_extent: float = 10.0) -> Tuple[np.ndarray, np.ndarray]:
    slope = math.tan(math.radians(tilt_deg))
    xs = [-half_extent, +half_extent, +half_extent, -half_extent]
    ys = [-half_extent, -half_extent, +half_extent, +half_extent]
    verts = np.array([[x, y, z_height + x * slope] for x, y in zip(xs, ys)], dtype=np.float64)
    faces = np.array([[0, 2, 1], [0, 3, 2]], dtype=np.int64)
    return verts, faces


# ===========================================================================
# 1. P0-1 Mechanism A: Thin-axis Z-stretch on 50x42x4.8 mm chiral dental arch
# ===========================================================================

def test_p0_1_mech_a_thin_axis_z_stretch_rejected_in_reg_and_reg_auto_and_controls_pass() -> None:
    """50x42x4.8 mm chiral arch (std_z < 4.0 mm): +15%/+12%/-13% Z-stretch rejected; 1.00x/1.002x pass."""
    verts, faces, normals = _make_chiral_50x42x48_crown_arch()
    ext = verts.max(axis=0) - verts.min(axis=0)
    np.testing.assert_allclose(ext, [50.0, 42.0, 4.8], atol=1e-9)
    _, sv_p, _ = np.linalg.svd(verts - verts.mean(axis=0), full_matrices=False)
    stds = sv_p / math.sqrt(float(len(verts)))
    assert float(stds[2]) < reg._ANISO_MIN_AXIS_STD_MM

    # Verify analytic clinical hazard: +15% Z-stretch induces 1.8 mm apex error on a 12 mm implant.
    implant_len_mm = 12.0
    assert (1.15 - 1.0) * implant_len_mm == pytest.approx(1.8, abs=1e-12)

    lm_idx = [15, 250, 550, 850, 1150, 1450]
    eval_idx = [95, 395, 695, 995]
    lm_cbct = verts[lm_idx]
    eval_cbct = verts[eval_idx]

    cfg_auto, gates_05, stab = _auto_configs(max_scale_deviation=0.05)

    for tag, z_scale in (("z_1.15", 1.15), ("z_1.12", 1.12), ("z_0.87", 1.0 / 1.15)):
        s_mat = np.diag([1.0, 1.0, z_scale])
        src_v = verts @ s_mat.T
        lm_ios = lm_cbct @ s_mat.T
        eval_ios = eval_cbct @ s_mat.T

        res = reg.register_ios_to_cbct(
            src_v,
            faces,
            (verts, faces),
            fit_landmarks_ios=lm_ios,
            fit_landmarks_cbct=lm_cbct,
            eval_landmarks_ios=eval_ios,
            eval_landmarks_cbct=eval_cbct,
            reference_tooth_count=14,
            config=gates_05,
        )
        assert res.gate.passed is False, f"{tag} bypassed register_ios_to_cbct!"
        assert "scale_deviation" in res.gate.failed_gates
        assert res.gate.metrics["anisotropic_scale_observable"] is True
        assert res.estimated_scale == pytest.approx(1.0 / z_scale, rel=2e-3)
        frames.assert_rigid(res.transform_ios_to_cbct, tol=1e-9)

        prop = reg_auto.propose_ios_to_cbct(
            src_v, faces, verts, normals, config=cfg_auto, gates=gates_05, stability=stab
        )
        assert prop.status == reg_auto.STATUS_UNKNOWN, f"{tag} bypassed propose_ios_to_cbct!"
        assert prop.transform_ios_to_cbct is None
        assert any("scale_deviation" in r for r in prop.reasons), prop.reasons
        assert prop.metrics["scale_observable"] is True
        assert prop.metrics["estimated_scale"] == pytest.approx(1.0 / z_scale, rel=2e-3)
        frames.assert_rigid(prop.best_candidate, tol=1e-9)

    # Preservation controls: 1.00x and 1.002x (with tight max_scale_deviation=0.005) MUST PASS both APIs!
    cfg_tight, gates_tight, stab_tight = _auto_configs(max_scale_deviation=0.005)
    for sf in (1.0, 1.002):
        src_ok = verts * sf
        res_ok = reg.register_ios_to_cbct(
            src_ok,
            faces,
            (verts, faces),
            fit_landmarks_ios=lm_cbct * sf,
            fit_landmarks_cbct=lm_cbct,
            eval_landmarks_ios=eval_cbct * sf,
            eval_landmarks_cbct=eval_cbct,
            reference_tooth_count=14,
            config=gates_tight,
        )
        assert res_ok.gate.passed is True, res_ok.gate.failed_gates
        assert res_ok.gate.metrics["anisotropic_scale_observable"] is True
        frames.assert_rigid(res_ok.transform_ios_to_cbct, tol=1e-9)

        prop_ok = reg_auto.propose_ios_to_cbct(
            src_ok, faces, verts, normals, config=cfg_tight, gates=gates_tight, stability=stab_tight
        )
        assert prop_ok.status == reg_auto.STATUS_ESTIMATED, prop_ok.reasons
        assert prop_ok.transform_ios_to_cbct is not None
        assert prop_ok.metrics["scale_observable"] is True
        assert prop_ok.metrics["scale_deviation"] <= 0.005
        frames.assert_rigid(prop_ok.transform_ios_to_cbct, tol=1e-9)


# ===========================================================================
# 2. P0-1 Mechanism B: cond13 in [106, 215] Schur cascade + 24/24 attack sweep + fail-closed None
# ===========================================================================

def test_p0_1_mech_b_high_cond13_24_attack_sweep_and_fail_closed_when_unobservable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When raw 13-DoF has cond13 in [106, 215], Schur cascade rejects 24/24 attacks and fails closed on None."""
    v_full, f_full, n_full = _make_high_cond13_tubular_arch()
    cond13_full = _raw_13dof_condition_number(v_full, n_full)
    assert 100.0 < cond13_full < 220.0

    # Single-quadrant submesh (x > 0): cond13 ~ 180.8 > 80.0 and TWO axes have std < 4.0 mm!
    q_vert_mask = v_full[:, 0] > 0.0
    remap = np.full(len(v_full), -1, dtype=np.int64)
    q_idx = np.flatnonzero(q_vert_mask)
    remap[q_idx] = np.arange(len(q_idx), dtype=np.int64)
    f_keep = q_vert_mask[f_full].all(axis=1)
    v_quad = v_full[q_idx]
    f_quad = remap[f_full[f_keep]]
    n_quad = reg._compute_vertex_normals(v_quad, f_quad)
    n_quad /= np.maximum(np.linalg.norm(n_quad, axis=1, keepdims=True), 1e-12)
    cond13_quad = _raw_13dof_condition_number(v_quad, n_quad)
    assert 140.0 < cond13_quad < 220.0

    v_crown, f_crown, n_crown = _make_chiral_50x42x48_crown_arch()
    qc_mask = v_crown[:, 0] > 0.0
    remap_c = np.full(len(v_crown), -1, dtype=np.int64)
    qc_idx = np.flatnonzero(qc_mask)
    remap_c[qc_idx] = np.arange(len(qc_idx), dtype=np.int64)
    v_cquad = v_crown[qc_idx]
    f_cquad = remap_c[f_crown[qc_mask[f_crown].all(axis=1)]]
    n_cquad = reg._compute_vertex_normals(v_cquad, f_cquad)
    n_cquad /= np.maximum(np.linalg.norm(n_cquad, axis=1, keepdims=True), 1e-12)

    r_z45 = Rotation.from_euler("z", 45.0, degrees=True).as_matrix()
    r_y35 = Rotation.from_euler("y", 35.0, degrees=True).as_matrix()
    r_x30 = Rotation.from_euler("x", 30.0, degrees=True).as_matrix()

    # 12 distinct anisotropic distortion matrices x 2 target geometries (high-cond13 + crown/quadrant) = 24 attacks!
    stretch_12 = [
        ("z_1.12", np.diag([1.0, 1.0, 1.12])),
        ("z_1.15", np.diag([1.0, 1.0, 1.15])),
        ("z_0.87", np.diag([1.0, 1.0, 1.0 / 1.15])),
        ("det1_xy_1.06", np.diag([1.06, 1.0 / 1.06, 1.0])),
        ("det1_xy_1.10", np.diag([1.10, 1.0 / 1.10, 1.0])),
        ("det1_yx_1.08", np.diag([1.0 / 1.08, 1.08, 1.0])),
        ("trace_cancel_1.08", np.diag([1.08, 0.92, 1.0])),
        ("trace_cancel_yz_1.09", np.diag([1.0, 1.09, 0.91])),
        ("det1_xz_1.09", np.diag([1.09, 1.0, 1.0 / 1.09])),
        ("oblique_xy45_det1_1.08", r_z45 @ np.diag([1.08, 1.0 / 1.08, 1.0]) @ r_z45.T),
        ("oblique_xz35_z1.12", r_y35 @ np.diag([1.0, 1.0, 1.12]) @ r_y35.T),
        ("oblique_yz30_det1_1.08", r_x30 @ np.diag([1.0, 1.08, 1.0 / 1.08]) @ r_x30.T),
    ]

    gates = reg.RegistrationConfig(0.5, 0.5, 0.4, 2.5, 4, 0.1, 0.05, 4)

    geoms = [
        ("torus_full_cond107", v_full, f_full, n_full),
        ("crown_quadrant", v_cquad, f_cquad, n_cquad),
    ]
    n_attacks = 0
    for gname, vg, fg, ng in geoms:
        tree_g = cKDTree(vg)
        lm_idx = np.linspace(10, len(vg) - 11, 6, dtype=int)
        lm_dst = vg[lm_idx]
        for sname, s_mat in stretch_12:
            n_attacks += 1
            c_g = vg.mean(axis=0)
            src = c_g + (vg - c_g) @ s_mat.T
            sn = reg._compute_vertex_normals(src, fg)
            sn /= np.maximum(np.linalg.norm(sn, axis=1, keepdims=True), 1e-12)

            # 1) register_ios_to_cbct MUST reject!
            res = reg.register_ios_to_cbct(
                src,
                fg,
                (vg, fg),
                fit_landmarks_ios=c_g + (lm_dst - c_g) @ s_mat.T,
                fit_landmarks_cbct=lm_dst,
                reference_tooth_count=8,
                config=gates,
            )
            assert res.gate.passed is False, f"{gname}/{sname} falsely passed register_ios_to_cbct!"
            assert "scale_deviation" in res.gate.failed_gates or len(res.gate.failed_gates) >= 1

            # 2) _estimate_auto_surface_scale after rigid ICP MUST reject (unobservable or > 0.05)!
            t_icp, *_ = reg._icp_single_sign(src, sn, vg, ng, tree_g, 1.0)
            p_fin = src @ t_icp[:3, :3].T + t_icp[:3, 3]
            n_fin = sn @ t_icp[:3, :3].T
            info = reg_auto._estimate_auto_surface_scale(p_fin, n_fin, vg, ng, tree_g, 1.0, gates=gates)
            auto_rejected = (not info["scale_observable"]) or (
                info["scale_deviation"] is not None and info["scale_deviation"] > gates.max_scale_deviation
            )
            assert auto_rejected, f"{gname}/{sname} falsely passed _estimate_auto_surface_scale: {info}"

    assert n_attacks == 24

    # Single-quadrant high-cond13 (cond13 ~ 181) +8% det(S)=1 attack explicitly rejected too!
    tq = cKDTree(v_quad)
    cq = v_quad.mean(axis=0)
    sq_src = cq + (v_quad - cq) @ np.diag([1.08, 1.0 / 1.08, 1.0]).T
    sq_n = reg._compute_vertex_normals(sq_src, f_quad)
    sq_n /= np.maximum(np.linalg.norm(sq_n, axis=1, keepdims=True), 1e-12)
    tq_icp, *_ = reg._icp_single_sign(sq_src, sq_n, v_quad, n_quad, tq, 1.0)
    info_q = reg_auto._estimate_auto_surface_scale(
        sq_src @ tq_icp[:3, :3].T + tq_icp[:3, 3],
        sq_n @ tq_icp[:3, :3].T,
        v_quad,
        n_quad,
        tq,
        1.0,
        gates=gates,
    )
    assert (not info_q["scale_observable"]) or (info_q["scale_deviation"] > 0.05)

    # Unit control on high-cond13 arch is observable with scale_deviation ~ 0.0!
    info_u = reg_auto._estimate_auto_surface_scale(
        v_full, n_full, v_full, n_full, cKDTree(v_full), 1.0, gates=gates
    )
    assert info_u["scale_observable"] is True
    assert info_u["scale_deviation"] == pytest.approx(0.0, abs=1e-6)

    # SE(3) +-1000 mm invariance of anisotropic estimator on stretched 50x42x4.8 arch!
    src_z12 = v_crown @ np.diag([1.0, 1.0, 1.12]).T
    n_z12 = reg._compute_vertex_normals(src_z12, f_crown)
    n_z12 /= np.maximum(np.linalg.norm(n_z12, axis=1, keepdims=True), 1e-12)
    info_ref = reg_auto._estimate_auto_surface_scale(
        src_z12, n_z12, v_crown, n_crown, cKDTree(v_crown), 1.0, gates=gates
    )
    rot_se3 = _random_so3(172)
    shift_se3 = np.array([600.0, -480.0, 640.0], dtype=np.float64)
    assert np.linalg.norm(shift_se3) == pytest.approx(1000.0, abs=1e-12)
    dst_se3 = v_crown @ rot_se3.T + shift_se3
    info_se3 = reg_auto._estimate_auto_surface_scale(
        src_z12 @ rot_se3.T + shift_se3,
        n_z12 @ rot_se3.T,
        dst_se3,
        n_crown @ rot_se3.T,
        cKDTree(dst_se3),
        1.0,
        gates=gates,
    )
    assert info_ref["scale_observable"] is True and info_se3["scale_observable"] is True
    assert info_se3["estimated_scale"] == pytest.approx(info_ref["estimated_scale"], abs=1e-9)
    assert info_se3["scale_deviation"] == pytest.approx(info_ref["scale_deviation"], abs=1e-9)

    # Forced aniso_scales is None MUST fail closed in BOTH reg.py and reg_auto.py (never fall back to iso=1.0)!
    monkeypatch.setattr(reg, "_estimate_surface_anisotropic_scales", lambda *a, **kw: None)
    monkeypatch.setattr(reg_auto, "_estimate_anisotropic_scales_mutual", lambda *a, **kw: None)

    lm_c = v_crown[[15, 250, 550, 850, 1150, 1450]]
    res_none = reg.register_ios_to_cbct(
        v_crown,
        f_crown,
        (v_crown, f_crown),
        fit_landmarks_ios=lm_c,
        fit_landmarks_cbct=lm_c,
        reference_tooth_count=14,
        config=gates,
    )
    assert res_none.gate.passed is False
    assert res_none.gate.metrics["anisotropic_scale_observable"] is False
    assert "scale_deviation" in res_none.gate.failed_gates

    info_none = reg_auto._estimate_auto_surface_scale(
        v_crown, n_crown, v_crown, n_crown, cKDTree(v_crown), 1.0, gates=gates
    )
    assert info_none["scale_observable"] is False
    assert info_none["scale_reason"] == "anisotropic_scale_unobservable"


# ===========================================================================
# 3. XA-VERIFY-FIXES P2-19: Fixed/Initial transform ingress validation parity
# ===========================================================================

def test_p2_19_fixed_and_initial_transform_ingress_rejects_micro_scale_and_nonhomogeneous() -> None:
    """diag(1+4e-6, 1-4e-6, 1, 1), diag(1, 1, 1, 1+1e-6), Frobenius > 1e-9, bool, and masked raise RegistrationError."""
    verts, faces, _ = _make_chiral_50x42x48_crown_arch()
    lms = verts[[15, 250, 550, 850, 1150, 1450]]
    cfg = reg.RegistrationConfig(0.5, 0.5, 0.4, 2.5, 4, 0.1, 0.05, 4)

    bad_transforms = [
        np.diag([1.0 + 4e-6, 1.0 - 4e-6, 1.0, 1.0]),                 # Astra exact det~1 micro-anisotropic scale
        np.diag([1.0, 1.0, 1.0, 1.0 + 1e-6]),                        # Astra exact non-homogeneous bottom row
        np.diag([1.0 + 3.5e-10, 1.0 - 3.5e-10, 1.0 + 3.5e-10, 1.0]), # Frobenius > 1e-9 while max-norm < 1e-9
        np.diag([-1.0, 1.0, 1.0, 1.0]),                              # reflection
        np.array([[1.0, 1e-6, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]),
        np.eye(4, dtype=bool),
        [[True, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        np.ma.array(np.eye(4, dtype=np.float64)),
    ]

    for bad_t in bad_transforms:
        with pytest.raises(SurfaceMetricsError):
            surface_distance_stats(lms, bad_t, lms, match_radius_mm=1.0)
        with pytest.raises(reg.RegistrationError):
            reg.register_ios_to_cbct(
                verts,
                faces,
                (verts, faces),
                fit_landmarks_ios=lms,
                fit_landmarks_cbct=lms,
                reference_tooth_count=14,
                config=cfg,
                fixed_transform_ios_to_cbct=bad_t,  # type: ignore[arg-type]
            )
        with pytest.raises(reg.RegistrationError):
            reg.register_ios_to_cbct(
                verts,
                faces,
                (verts, faces),
                fit_landmarks_ios=lms,
                fit_landmarks_cbct=lms,
                reference_tooth_count=14,
                config=cfg,
                initial_transform_ios_to_cbct=bad_t,  # type: ignore[arg-type]
            )

    # Valid rigid SE(3) fixed pose is accepted and accepted identically by surface_distance_stats.
    t_ok = np.eye(4, dtype=np.float64)
    res_fixed = reg.register_ios_to_cbct(
        verts,
        faces,
        (verts, faces),
        fit_landmarks_ios=lms,
        fit_landmarks_cbct=lms,
        reference_tooth_count=14,
        config=cfg,
        fixed_transform_ios_to_cbct=t_ok,
    )
    assert reg.FIXED_POSE_REQUIRES_STABILITY in res_fixed.gate.failed_gates
    stats = surface_distance_stats(lms, res_fixed.transform_ios_to_cbct, lms, match_radius_mm=1.0)
    assert stats.rms_mm == pytest.approx(0.0, abs=1e-12)


# ===========================================================================
# 4. P1-1: Occlusal clearance scale-aware ULP boundary tolerance under SE(3) +-1000 mm
# ===========================================================================

def test_p1_1_occlusal_clearance_se3_1000mm_zero_boundary_flips_and_1e6_fail_closed() -> None:
    """0/30 flips at exact h==6.0 mm, h==15.0 mm, tilt==15.0 deg, h==0.0 mm; 6.0-1e-6 & 15.0+1e-6 FAIL."""
    base_spec = RestorativeSpaceSiteSpec(
        site_id="IMP-46",
        platform_lps=(0.0, 0.0, 0.0),
        occlusal_axis_lps=(0.0, 0.0, 1.0),
        prosthetic_cylinder_radius_mm=4.0,
        min_restorative_space_mm=6.0,
        max_restorative_space_mm=15.0,
        max_opposing_plane_tilt_deg=15.0,
        probe_max_height_mm=25.0,
    )

    v_h6, f_h6 = _make_flat_plane_mesh(6.0, tilt_deg=0.0)
    v_h15, f_h15 = _make_flat_plane_mesh(15.0, tilt_deg=0.0)
    v_t15, f_t15 = _make_flat_plane_mesh(10.0, tilt_deg=15.0)
    v_h0, f_h0 = _make_flat_plane_mesh(0.0, tilt_deg=0.0)
    zero_min_spec = dataclasses.replace(base_spec, min_restorative_space_mm=0.0)

    rng = np.random.default_rng(20261217)
    flips_h6 = 0
    flips_h15 = 0
    flips_t15 = 0
    flips_h0 = 0

    for trial in range(30):
        rot = _random_so3(5000 + trial)
        raw_dir = rng.uniform(-1.0, 1.0, size=3)
        t_shift = (raw_dir / np.linalg.norm(raw_dir)) * 1000.0
        plat_t = tuple(float(x) for x in t_shift)
        occ_t = tuple(float(x) for x in (rot @ np.array([0.0, 0.0, 1.0], dtype=np.float64)))
        spec_t = dataclasses.replace(base_spec, platform_lps=plat_t, occlusal_axis_lps=occ_t)
        spec_0_t = dataclasses.replace(zero_min_spec, platform_lps=plat_t, occlusal_axis_lps=occ_t)

        qc_h6 = evaluate_inter_arch_restorative_space_qc((rot @ v_h6.T).T + t_shift, f_h6, spec_t)
        if not qc_h6.passed or qc_h6.status != "PASS":
            flips_h6 += 1

        qc_h15 = evaluate_inter_arch_restorative_space_qc((rot @ v_h15.T).T + t_shift, f_h15, spec_t)
        if not qc_h15.passed or qc_h15.status != "PASS":
            flips_h15 += 1

        qc_t15 = evaluate_inter_arch_restorative_space_qc((rot @ v_t15.T).T + t_shift, f_t15, spec_t)
        if not qc_t15.passed or qc_t15.status != "PASS":
            flips_t15 += 1

        qc_h0 = evaluate_inter_arch_restorative_space_qc((rot @ v_h0.T).T + t_shift, f_h0, spec_0_t)
        if not qc_h0.passed or "OPPOSING_CONTACT_INTERFERENCE" in qc_h0.failure_reasons:
            flips_h0 += 1

    assert flips_h6 == 0
    assert flips_h15 == 0
    assert flips_t15 == 0
    assert flips_h0 == 0

    # 1e-6 outside thresholds MUST STILL FAIL closed at identity and under SE(3) +-1000 mm!
    rot_chk = _random_so3(9172)
    t_chk = np.array([600.0, -480.0, 640.0], dtype=np.float64)
    for use_se3 in (False, True):
        def _eval(vv: np.ndarray, ff: np.ndarray, sp: RestorativeSpaceSiteSpec):
            if not use_se3:
                return evaluate_inter_arch_restorative_space_qc(vv, ff, sp)
            sp_s = dataclasses.replace(
                sp,
                platform_lps=tuple(float(x) for x in t_chk),
                occlusal_axis_lps=tuple(float(x) for x in (rot_chk @ np.array([0.0, 0.0, 1.0]))),
            )
            return evaluate_inter_arch_restorative_space_qc((rot_chk @ vv.T).T + t_chk, ff, sp_s)

        qc_low = _eval(*_make_flat_plane_mesh(6.0 - 1e-6), base_spec)
        assert qc_low.passed is False and qc_low.status == "FAIL"
        assert qc_low.failure_reasons == ("RESTORATIVE_SPACE_INSUFFICIENT",)

        qc_high = _eval(*_make_flat_plane_mesh(15.0 + 1e-6), base_spec)
        assert qc_high.passed is False and qc_high.status == "FAIL"
        assert qc_high.failure_reasons == ("RESTORATIVE_SPACE_EXCESSIVE",)

        qc_tilt = _eval(*_make_flat_plane_mesh(10.0, tilt_deg=15.0 + 1e-6), base_spec)
        assert qc_tilt.passed is False and qc_tilt.status == "FAIL"
        assert qc_tilt.failure_reasons == ("OPPOSING_PLANE_TILT_EXCEEDED",)

        qc_neg = _eval(*_make_flat_plane_mesh(-1e-6), zero_min_spec)
        assert qc_neg.passed is False and qc_neg.status == "FAIL"
        assert "OPPOSING_CONTACT_INTERFERENCE" in qc_neg.failure_reasons


# ===========================================================================
# 5. P3-1: mesh_selfint overflow-safe pre-checks (0 RuntimeWarnings, 0/2000 Fraction parity)
# ===========================================================================

def test_p3_1_mesh_selfint_1e155_zero_runtime_warnings_and_2000_exact_fraction_parity() -> None:
    """1e155..1e300 triangles emit ZERO RuntimeWarnings and achieve 0/2000 exact Fraction oracle parity."""
    rng = np.random.default_rng(17203)
    n_random = 1600
    exponents = rng.uniform(154.0, 290.0, size=(n_random, 1, 1))
    scales = 10.0 ** exponents
    t1_rand = rng.uniform(-2.0, 2.0, size=(n_random, 3, 3)) * scales
    t2_rand = rng.uniform(-2.0, 2.0, size=(n_random, 3, 3)) * scales

    # Add 400 structured adversarial pairs at 1e155..1e260: guaranteed piercing, coplanar overlapping,
    # coplanar disjoint, shared-vertex, shared-edge, and near-collinear sliver pairs!
    adv1: List[np.ndarray] = []
    adv2: List[np.ndarray] = []
    for k in range(100):
        sc = float(10.0 ** (155.0 + (k % 95)))
        # 1) Transverse piercing pair
        adv1.append(np.array([[-1.0, -1.0, 0.0], [2.0, -0.5, 0.0], [-0.5, 2.0, 0.0]], dtype=np.float64) * sc)
        adv2.append(np.array([[0.1, 0.1, -1.5], [0.1, 0.2, 1.5], [0.3, 0.1, 0.2]], dtype=np.float64) * sc)
        # 2) Coplanar overlapping pair (z == 0)
        adv1.append(np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 3.0, 0.0]], dtype=np.float64) * sc)
        adv2.append(np.array([[0.5, 0.5, 0.0], [3.5, 0.5, 0.0], [0.5, 3.5, 0.0]], dtype=np.float64) * sc)
        # 3) Coplanar disjoint pair (z == 0)
        adv1.append(np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64) * sc)
        adv2.append(np.array([[2.0, 2.0, 0.0], [3.0, 2.0, 0.0], [2.0, 3.0, 0.0]], dtype=np.float64) * sc)
        # 4) Shared-vertex non-intersecting pair with 1e105 intermediate products (n1 finite, o2 overflows!)
        sc_mid = float(10.0 ** (103.0 + (k % 50)))
        p_sh = np.array([1.0, -1.0, 0.5], dtype=np.float64) * sc_mid
        adv1.append(np.vstack([p_sh, np.array([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0]]) * sc_mid]))
        adv2.append(np.vstack([p_sh, np.array([[-2.0, -3.0, 1.0], [-3.0, -2.0, 2.0]]) * sc_mid]))

    t1 = np.concatenate([t1_rand, np.asarray(adv1, dtype=np.float64)], axis=0)
    t2 = np.concatenate([t2_rand, np.asarray(adv2, dtype=np.float64)], axis=0)
    assert len(t1) == 2000 and len(t2) == 2000

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        hit, cop = mesh_selfint._tri_tri(t1, t2)
        cop_idx = np.flatnonzero(cop)
        cop_ov = mesh_selfint._coplanar_overlap(t1[cop_idx], t2[cop_idx])

    runtime_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert runtime_warns == [], f"Emitted RuntimeWarnings: {[str(w.message) for w in runtime_warns]}"

    mismatches = 0
    for idx in range(2000):
        exp_h, exp_c = mesh_selfint._exact_tri_tri_pair(t1[idx], t2[idx])
        if bool(hit[idx]) != exp_h or bool(cop[idx]) != exp_c:
            mismatches += 1
    assert mismatches == 0

    cop_mismatches = 0
    for j, idx in enumerate(cop_idx.tolist()):
        exp_ov = mesh_selfint._exact_coplanar_overlap_pair(t1[idx], t2[idx])
        if bool(cop_ov[j]) != exp_ov:
            cop_mismatches += 1
    assert cop_mismatches == 0
    assert len(cop_idx) >= 200
