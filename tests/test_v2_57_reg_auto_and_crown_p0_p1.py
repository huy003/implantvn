"""V2-57: Adversarial geometric regression tests for ivn/reg_auto.py (R-1..R-6) & ivn/crown.py (C-1..C-6).

All geometry is 100% synthetic (CBCT_LPS, mm; RESEARCH ONLY, zero PHI).
"""
from __future__ import annotations

from collections import UserList, deque
import math

import numpy as np
import pytest
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.transform import Rotation

from ivn import crown, crown_eval, mesh_ops, mesh_selfint, reg, reg_auto
from ivn.frames import assert_rigid
from ivn.reg_stability import StabilityConfig


# ---------------------------------------------------------------------------
# Synthetic geometry helpers
# ---------------------------------------------------------------------------

def _make_box(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float):
    v = np.array(
        [
            [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
            [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
        ],
        dtype=np.float64,
    )
    f = np.array(
        [
            [0, 2, 1], [0, 3, 2],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [2, 3, 7], [2, 7, 6],
            [0, 4, 7], [0, 7, 3],
            [1, 2, 6], [1, 6, 5],
        ],
        dtype=np.int64,
    )
    return v, f


def _subdivide_mesh(v: np.ndarray, f: np.ndarray, levels: int = 2):
    for _ in range(levels):
        new_v = list(v)
        edge_mid = {}
        new_f = []

        def _mid(i: int, j: int) -> int:
            key = (min(i, j), max(i, j))
            if key not in edge_mid:
                edge_mid[key] = len(new_v)
                new_v.append(0.5 * (v[i] + v[j]))
            return edge_mid[key]

        for a, b, c in f:
            ab = _mid(int(a), int(b))
            bc = _mid(int(b), int(c))
            ca = _mid(int(c), int(a))
            new_f.extend([[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]])
        v = np.asarray(new_v, dtype=np.float64)
        f = np.asarray(new_f, dtype=np.int64)
    return v, f


def _unit_vertex_normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    n = reg._compute_vertex_normals(v, f)
    return n / np.linalg.norm(n, axis=1)[:, None]


def _default_reg_cfg(**overrides) -> reg_auto.AutoRegConfig:
    base = dict(
        coarse_ios_points=220,
        coarse_target_points=800,
        yaw_step_deg=15.0,
        coarse_trim_fraction=0.7,
        n_stage_b=8,
        n_stage_c=4,
        final_ios_points=300,
        roi_margin_mm=3.0,
        min_overlap_fraction=0.70,
        min_target_coverage=0.50,
        ambiguity_score_ratio=0.90,
        distinct_angle_deg=10.0,
        distinct_shift_mm=3.0,
        mirror_score_ratio=0.85,
        use_bsr_triplet=False,
        use_pca_yaw=True,
        check_mirror=False,
        seed=0,
    )
    base.update(overrides)
    return reg_auto.AutoRegConfig(**base)


def _default_gates() -> reg.RegistrationConfig:
    return reg.RegistrationConfig(
        max_heldout_tre_mm=0.5,
        max_surface_rms_mm=0.5,
        min_icp_fitness=0.4,
        max_landmark_drift_mm=2.5,
        min_landmark_pairs=3,
        min_landmark_spread_ratio=0.1,
        max_scale_deviation=0.08,
        min_reference_teeth=4,
    )


def _default_stability() -> StabilityConfig:
    return StabilityConfig(
        n_starts=3,
        seed=7,
        max_perturb_translation_mm=0.5,
        max_perturb_rotation_deg=2.0,
        max_dispersion_translation_mm=0.2,
        max_dispersion_rotation_deg=0.5,
        competing_min_separation_mm=1.0,
        competing_fitness_margin=0.1,
        competing_rms_margin_mm=0.2,
    )


def _default_crown_cfg() -> crown_eval.CrownEvalConfig:
    return crown_eval.CrownEvalConfig(
        occlusal_band_mm=(-0.05, 0.2),
        proximal_band_mm=(-0.05, 0.2),
        occlusal_region_max_gap_mm=1.5,
        cluster_radius_mm=0.5,
        cluster_min_samples=1,
        max_penetration_mm=0.1,
        max_margin_gap_mm=0.5,
        min_wall_mm=0.5,
        surface_sample_count=50,
    )


def _make_14_tooth_arch():
    arch_v, arch_f = [], []
    offset = 0
    for k in range(14):
        th = -1.9 + k * (3.8 / 13.0)
        cx, cy = 25.0 * math.sin(th), -25.0 * math.cos(th)
        vb, fb = _subdivide_mesh(
            *_make_box(cx - 3.2, cx + 3.2, cy - 3.2, cy + 3.2, 0.0, 5.5 + 0.15 * k),
            levels=2,
        )
        arch_f.append(fb + offset)
        arch_v.append(vb)
        offset += len(vb)
    dst_v = np.vstack(arch_v)
    dst_f = np.vstack(arch_f)
    dst_n = _unit_vertex_normals(dst_v, dst_f)
    return dst_v, dst_f, dst_n


def _make_torus(major_r: float = 5.0, minor_r: float = 1.5, n_u: int = 16, n_v: int = 12):
    verts = []
    for iu in range(n_u):
        u = 2.0 * math.pi * iu / n_u
        cu, su = math.cos(u), math.sin(u)
        for iv in range(n_v):
            v = 2.0 * math.pi * iv / n_v
            cv, sv = math.cos(v), math.sin(v)
            r = major_r + minor_r * cv
            verts.append([r * cu, r * su, minor_r * sv])
    faces = []
    for iu in range(n_u):
        iu2 = (iu + 1) % n_u
        for iv in range(n_v):
            iv2 = (iv + 1) % n_v
            a = iu * n_v + iv
            b = iu2 * n_v + iv
            c = iu2 * n_v + iv2
            d = iu * n_v + iv2
            # Outward normals: (+u) x (+v) points outward on outer equator.
            faces.append([a, b, c])
            faces.append([a, c, d])
    v_arr = np.asarray(verts, dtype=np.float64)
    f_arr = np.asarray(faces, dtype=np.int64)
    if crown._signed_volume_faces(v_arr, f_arr) < 0.0:
        f_arr = f_arr[:, ::-1]
    return v_arr, f_arr


# ===========================================================================
# ivn/reg_auto.py: R-1 .. R-6
# ===========================================================================

def test_r1_one_tooth_ios_reports_global_target_coverage_and_rejects():
    """R-1 (P0): 1-tooth IOS on 14-tooth CBCT must report global ~7-9% coverage, NOT ~85%."""
    dst_v, _, dst_n = _make_14_tooth_arch()
    th0 = -1.9
    cx0, cy0 = 25.0 * math.sin(th0), -25.0 * math.cos(th0)
    ios_v, ios_f = _subdivide_mesh(
        *_make_box(cx0 - 3.2, cx0 + 3.2, cy0 - 3.2, cy0 + 3.2, 0.0, 5.5),
        levels=3,
    )
    ios_n = _unit_vertex_normals(ios_v, ios_f)
    cfg = _default_reg_cfg(min_overlap_fraction=0.80, min_target_coverage=0.80)
    m = reg_auto._measure(np.eye(4), ios_v, ios_n, cKDTree(dst_v), dst_v, dst_n, 1.0, cfg, {})
    true_arch_cov = float((cKDTree(ios_v).query(dst_v, k=1)[0] < 1.0).mean())

    assert true_arch_cov < 0.10
    assert m["target_coverage"] <= true_arch_cov + 1e-9
    assert m["target_coverage"] < 0.09
    assert m["target_local_coverage"] > 0.70

    # End-to-end gate must reject 1-tooth fragment as UNKNOWN due to target_coverage.
    pts_3 = np.array([[cx0 - 2.0, cy0, 2.0], [cx0 + 2.0, cy0, 2.0], [cx0, cy0 + 2.0, 4.0]])
    tc = reg.ToothCenters(fdi=(47, 46, 45), points=pts_3)
    prop = reg_auto.propose_ios_to_cbct(
        ios_v, ios_f, dst_v, dst_n,
        config=_default_reg_cfg(min_overlap_fraction=0.50, min_target_coverage=0.50),
        gates=_default_gates(),
        stability=_default_stability(),
        teeth_ios=tc,
        teeth_cbct=tc,
        tooth_jaw="lower",
    )
    assert prop.status == reg_auto.STATUS_UNKNOWN
    assert prop.transform_ios_to_cbct is None
    assert any(r.startswith("target_coverage") for r in prop.reasons), prop.reasons
    assert prop.metrics["target_coverage"] < 0.10


def test_r1_hanging_off_ios_reports_true_overlap_and_coverage():
    """R-1 (P0): 90%-hanging-off IOS must NOT inflate overlap_fraction or target_coverage."""
    dst_v, _, dst_n = _make_14_tooth_arch()
    th13 = -1.9 + 3.8
    c13 = np.array([25.0 * math.sin(th13), -25.0 * math.cos(th13), 0.0])
    hang_v, hang_f = [], []
    offset = 0
    vb13, fb13 = _subdivide_mesh(
        *_make_box(c13[0] - 3.2, c13[0] + 3.2, c13[1] - 3.2, c13[1] + 3.2, 0.0, 5.5 + 0.15 * 13),
        levels=2,
    )
    hang_v.append(vb13)
    hang_f.append(fb13)
    offset += len(vb13)
    for k in range(1, 10):
        vbk, fbk = _subdivide_mesh(
            *_make_box(c13[0] - 3.0, c13[0] + 3.0, c13[1] + 8.0 * k - 3.0, c13[1] + 8.0 * k + 3.0, 0.0, 5.0),
            levels=2,
        )
        hang_v.append(vbk)
        hang_f.append(fbk + offset)
        offset += len(vbk)
    hv = np.vstack(hang_v)
    hf = np.vstack(hang_f)
    hn = _unit_vertex_normals(hv, hf)
    cfg = _default_reg_cfg(min_overlap_fraction=0.50, min_target_coverage=0.50)
    m = reg_auto._measure(np.eye(4), hv, hn, cKDTree(dst_v), dst_v, dst_n, 1.0, cfg, {})

    assert m["roi_fraction"] < 0.20
    assert m["overlap_fraction"] < 0.15
    assert m["target_coverage"] < 0.10


@pytest.mark.parametrize(
    "bad_aff",
    [
        np.diag([-0.2, 0.2, 0.2, 1.0]),                                    # R-2: reflected det < 0
        np.array([[0.2, 0, 0, 0], [0, 0.2, 0, 0], [0, 0, 0.2, 0], [9, 8, 7, 6]], dtype=float),
        np.array([[0.2, 0, 0, 0], [0, 0.2, 0, 0], [0, 0, 0.2, 0], [0, 0, 0, 2]], dtype=float),
        np.zeros((4, 4), dtype=float),                                      # R-6: all-zero singular
        np.diag([0.2, 0.2, 0.0, 1.0]),                                      # R-6: rank-2 singular
        np.diag([1.0, 1.0, 1e-12, 1.0]),                                    # R-6: ill-conditioned
        np.array([[0.2, np.nan, 0, 0], [0, 0.2, 0, 0], [0, 0, 0.2, 0], [0, 0, 0, 1]], dtype=float),
        np.eye(4, dtype=bool),                                              # bool matrix
    ],
)
def test_r2_r6_teeth_surface_rejects_reflected_singular_and_invalid_affines(bad_aff):
    """R-2 (P0) & R-6 (P2): _aff must fail-closed with AutoRegError (never LinAlgError or silent pass)."""
    mask = np.zeros((16, 16, 16), dtype=bool)
    mask[4:12, 4:12, 4:12] = True
    with pytest.raises(reg_auto.AutoRegError):
        reg_auto.teeth_surface_from_mask(
            mask, bad_aff, min_component_fraction=0.1, smooth_sigma_vox=1.0, cell_mm=0.5
        )


def test_r3_anisotropic_smoothing_and_one_slice_occlusal_preservation():
    """R-3 (P1): Anisotropic 0.2x0.2x2.0 mm must not blow out Z or drop 1-slice occlusal faces."""
    mask_iso = np.zeros((50, 60, 60), dtype=bool)
    mask_iso[10:41, 10:51, 10:51] = True
    aff_iso = np.array(
        [[0.2, 0.0, 0.0, -6.0], [0.0, 0.2, 0.0, -6.0], [0.0, 0.0, 0.2, -2.0], [0.0, 0.0, 0.0, 1.0]]
    )
    pts_iso, _, _ = reg_auto.teeth_surface_from_mask(
        mask_iso, aff_iso, min_component_fraction=0.1, smooth_sigma_vox=1.2, cell_mm=0.5
    )

    mask_aniso = np.zeros((10, 60, 60), dtype=bool)
    mask_aniso[1:5, 10:51, 10:51] = True
    aff_aniso = np.array(
        [[0.2, 0.0, 0.0, -6.0], [0.0, 0.2, 0.0, -6.0], [0.0, 0.0, 2.0, -2.0], [0.0, 0.0, 0.0, 1.0]]
    )
    pts_aniso, _, _ = reg_auto.teeth_surface_from_mask(
        mask_aniso, aff_aniso, min_component_fraction=0.1, smooth_sigma_vox=1.2, cell_mm=0.5
    )
    # Physical extent of 4 slices of 2.0 mm (k=1..4 -> z=0..6) has half-voxel outer faces at [-1, +7] mm.
    assert pts_aniso[:, 2].min() >= -1.05
    assert pts_aniso[:, 2].max() <= 7.05
    span_iso = float(pts_iso[:, 2].max() - pts_iso[:, 2].min())
    span_aniso = float(pts_aniso[:, 2].max() - pts_aniso[:, 2].min())
    assert abs(span_aniso - span_iso) < 1.9  # previously blown out by 2.55 mm to [-1.59, +7.20]!

    # 1-slice anisotropic lamina (2.0 mm thick at k=5 -> z=8.0 mm): top and bottom occlusal faces kept!
    mask_1s = np.zeros((12, 60, 60), dtype=bool)
    mask_1s[5, 15:45, 15:45] = True
    pts_1s, nrm_1s, _ = reg_auto.teeth_surface_from_mask(
        mask_1s, aff_aniso, min_component_fraction=0.1, smooth_sigma_vox=1.0, cell_mm=0.5
    )
    pos_z = int((nrm_1s[:, 2] > 0.5).sum())
    neg_z = int((nrm_1s[:, 2] < -0.5).sum())
    assert pos_z >= 100 and neg_z >= 100
    assert pts_1s[:, 2].min() >= 6.9 and pts_1s[:, 2].max() <= 9.1

    # 1-slice isotropic lamina (raw_field fallback when gaussian peak < 0.5): occlusal faces also kept!
    mask_1s_iso = np.zeros((12, 40, 40), dtype=bool)
    mask_1s_iso[5, 10:30, 10:30] = True
    pts_iso1, nrm_iso1, _ = reg_auto.teeth_surface_from_mask(
        mask_1s_iso, aff_iso, min_component_fraction=0.1, smooth_sigma_vox=1.2, cell_mm=0.4
    )
    assert int((nrm_iso1[:, 2] > 0.5).sum()) >= 30
    assert int((nrm_iso1[:, 2] < -0.5).sum()) >= 30


def test_r3_teeth_surface_from_mask_se3_invariance_1000mm():
    """R-3 (P1): teeth_surface_from_mask must be strictly SE(3)-equivariant at ||t|| = 1000 mm."""
    mask = np.zeros((40, 50, 50), dtype=bool)
    mask[8:32, 10:40, 10:40] = True
    aff0 = np.array(
        [[0.2, 0.0, 0.0, -5.0], [0.0, 0.25, 0.0, -6.0], [0.0, 0.0, 0.4, -4.0], [0.0, 0.0, 0.0, 1.0]]
    )
    pts0, nrm0, _ = reg_auto.teeth_surface_from_mask(
        mask, aff0, min_component_fraction=0.1, smooth_sigma_vox=1.2, cell_mm=0.5
    )

    r_mat = Rotation.from_euler("xyz", [23.0, -37.0, 51.0], degrees=True).as_matrix()
    t_vec = np.array([600.0, -500.0, 624.5], dtype=np.float64)
    assert math.isclose(float(np.linalg.norm(t_vec)), 1000.0, abs_tol=0.1)
    aff_se3 = np.eye(4)
    aff_se3[:3, :3] = r_mat @ aff0[:3, :3]
    aff_se3[:3, 3] = r_mat @ aff0[:3, 3] + t_vec

    pts1, nrm1, _ = reg_auto.teeth_surface_from_mask(
        mask, aff_se3, min_component_fraction=0.1, smooth_sigma_vox=1.2, cell_mm=0.5
    )
    assert len(pts1) == len(pts0)
    np.testing.assert_allclose(pts1, pts0 @ r_mat.T + t_vec, atol=1e-10, rtol=0.0)
    np.testing.assert_allclose(nrm1, nrm0 @ r_mat.T, atol=1e-10, rtol=0.0)


def _make_ck_scanbody_mesh(order_k: int, *, asymmetric: bool = False):
    """Build a closed tapered C_k-symmetric scanbody mesh with sharp ribs (>40 deg dihedral) & >=120 verts."""
    n_seg = 6 * order_k  # exact multiple of order_k -> exact C_k invariance & >=128 verts for k>=3
    n_rings = 7
    zs = np.linspace(0.0, 9.0, n_rings)
    verts = []
    for iz, z in enumerate(zs):
        taper = 4.2 - 1.9 * (z / 9.0)
        # Alternating axial rib undulation creates rich curvature + sharp >40 deg dihedral keypoints.
        z_mod = 1.0 + (0.18 if iz % 2 == 1 else -0.10)
        for it in range(n_seg):
            ang = 2.0 * math.pi * it / n_seg
            lobe = 1.0 + 0.34 * math.cos(order_k * ang) + 0.14 * math.sin(order_k * ang)
            if asymmetric:
                lobe += 0.32 * math.cos(ang)
            r = taper * z_mod * lobe
            verts.append([r * math.cos(ang), r * math.sin(ang), z])
    c_bot = len(verts)
    verts.append([0.0, 0.0, 0.0])
    c_top = len(verts)
    verts.append([0.0, 0.0, 9.0])
    faces = []
    for it in range(n_seg):
        it2 = (it + 1) % n_seg
        faces.append([c_bot, it2, it])
        top_off = (n_rings - 1) * n_seg
        faces.append([c_top, top_off + it, top_off + it2])
    for iz in range(n_rings - 1):
        r0 = iz * n_seg
        r1 = (iz + 1) * n_seg
        for it in range(n_seg):
            it2 = (it + 1) % n_seg
            faces.append([r0 + it, r0 + it2, r1 + it2])
            faces.append([r0 + it, r1 + it2, r1 + it])
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


@pytest.mark.parametrize(
    "order_k,expected_tags",
    [
        (3, ("3-fold symmetry (120 deg)",)),
        (5, ("5-fold symmetry (72 deg)",)),
        (4, ("scanbody half-turn", "4-fold symmetry (90 deg)")),
    ],
)
def test_r4_scanbody_cyclic_symmetry_vetoed(order_k, expected_tags):
    """R-4 (P1): C_3 (120 deg), C_5 (72 deg), and C_4 (90 deg) tapered scanbodies must be vetoed as UNKNOWN."""
    v_sb, f_sb = _make_ck_scanbody_mesh(order_k, asymmetric=False)
    n_sb = _unit_vertex_normals(v_sb, f_sb)

    # Unique per-vertex SHOT descriptors (like test_symmetric_geometry_veto_even_with_unique_descriptor_ids).
    rng = np.random.default_rng(100 + order_k)
    shot = np.zeros((len(v_sb), 361), dtype=np.float64)
    raw_desc = rng.normal(size=(len(v_sb), 352))
    shot[:, :352] = raw_desc / np.linalg.norm(raw_desc, axis=1, keepdims=True)
    shot[:, 352:] = np.eye(3).ravel()
    features = reg_auto.ScanbodyFeatures(f_sb, shot, shot, 0.1)

    cfg = _default_reg_cfg(use_pca_yaw=False, min_overlap_fraction=0.5, min_target_coverage=0.5)
    prop = reg_auto.propose_ios_to_cbct(
        v_sb, f_sb, v_sb, n_sb,
        scanbody=features,
        config=cfg,
        gates=_default_gates(),
        stability=_default_stability(),
    )
    assert prop.metrics["branches"]["scanbody"]["sac_inliers"] >= 3
    assert prop.status == reg_auto.STATUS_UNKNOWN
    assert prop.transform_ios_to_cbct is None
    assert any(any(tag in r for tag in expected_tags) for r in prop.reasons), prop.reasons


def test_r4_asymmetric_scanbody_not_falsely_vetoed():
    """R-4 (P1): Breaking C_3 symmetry with an asymmetric flat/lobe allows scanbody registration to succeed."""
    v_sb, f_sb = _make_ck_scanbody_mesh(3, asymmetric=True)
    n_sb = _unit_vertex_normals(v_sb, f_sb)
    rng = np.random.default_rng(203)
    shot = np.zeros((len(v_sb), 361), dtype=np.float64)
    raw_desc = rng.normal(size=(len(v_sb), 352))
    shot[:, :352] = raw_desc / np.linalg.norm(raw_desc, axis=1, keepdims=True)
    shot[:, 352:] = np.eye(3).ravel()
    features = reg_auto.ScanbodyFeatures(f_sb, shot, shot, 0.1)
    cfg = _default_reg_cfg(use_pca_yaw=False, min_overlap_fraction=0.5, min_target_coverage=0.5)
    prop = reg_auto.propose_ios_to_cbct(
        v_sb, f_sb, v_sb, n_sb,
        scanbody=features,
        config=cfg,
        gates=_default_gates(),
        stability=_default_stability(),
    )
    assert prop.status == reg_auto.STATUS_ESTIMATED, prop.reasons


def test_r4_tooth_id_crop_se3_invariance():
    """R-4 (P1): tooth_id initialization crop must be SO(3)/SE(3)-invariant (not world-Z AABB)."""
    dst_v, dst_f, dst_n = _make_14_tooth_arch()
    # Add distal/inferior clutter points outside the arch plane so crop genuinely filters.
    rng = np.random.default_rng(7)
    clutter = np.column_stack([rng.uniform(-6, 6, 120), rng.uniform(-6, 6, 120), rng.uniform(-46, -38, 120)])
    clutter_n = np.tile([0.0, 0.0, -1.0], (len(clutter), 1))
    tgt_v = np.vstack([dst_v, clutter])
    tgt_n = np.vstack([dst_n, clutter_n])

    # 4 bilateral lower teeth (47, 44, 34, 37)
    picks = [0, 3, 10, 13]
    fdis = (47, 44, 34, 37)
    centers = []
    for k in picks:
        th = -1.9 + k * (3.8 / 13.0)
        centers.append([25.0 * math.sin(th), -25.0 * math.cos(th), 3.0 + 0.075 * k])
    c_cbct = np.asarray(centers, dtype=np.float64)

    r_ios = Rotation.from_euler("xyz", [18.0, -25.0, 40.0], degrees=True).as_matrix()
    t_ios = np.array([15.0, -20.0, 10.0])
    ios_v = dst_v @ r_ios.T + t_ios
    tc_ios = reg.ToothCenters(fdi=fdis, points=c_cbct @ r_ios.T + t_ios)
    tc_cbct = reg.ToothCenters(fdi=fdis, points=c_cbct)

    cfg = _default_reg_cfg(
        coarse_target_points=2000,
        final_ios_points=1600,
        min_overlap_fraction=0.5,
        min_target_coverage=0.5,
    )
    prop0 = reg_auto.propose_ios_to_cbct(
        ios_v, dst_f, tgt_v, tgt_n,
        config=cfg, gates=_default_gates(), stability=_default_stability(),
        teeth_ios=tc_ios, teeth_cbct=tc_cbct, tooth_jaw="lower",
    )
    assert prop0.status == reg_auto.STATUS_ESTIMATED, prop0.reasons

    # Rotate CBCT frame 90 deg around X (Z -> -Y!) and translate by ||t|| = 1000 mm.
    r_w = Rotation.from_euler("xyz", [90.0, 27.0, -41.0], degrees=True).as_matrix()
    t_w = np.array([600.0, -500.0, 624.5])
    tgt_v_rot = tgt_v @ r_w.T + t_w
    tgt_n_rot = tgt_n @ r_w.T
    tc_cbct_rot = reg.ToothCenters(fdi=fdis, points=c_cbct @ r_w.T + t_w)

    prop1 = reg_auto.propose_ios_to_cbct(
        ios_v, dst_f, tgt_v_rot, tgt_n_rot,
        config=cfg, gates=_default_gates(), stability=_default_stability(),
        teeth_ios=tc_ios, teeth_cbct=tc_cbct_rot, tooth_jaw="lower",
    )
    assert prop1.status == reg_auto.STATUS_ESTIMATED, prop1.reasons
    assert prop1.metrics["branches"]["tooth_id"]["crop_points"] == prop0.metrics["branches"]["tooth_id"]["crop_points"]
    m_w = np.eye(4)
    m_w[:3, :3] = r_w
    m_w[:3, 3] = t_w
    np.testing.assert_allclose(prop1.transform_ios_to_cbct, m_w @ prop0.transform_ios_to_cbct, atol=1e-4)


def test_r4_check_mirror_detects_symmetric_quadrant_ios():
    """R-4 (P1): check_mirror=True must catch reflection-symmetric quadrant IOS on asymmetric full CBCT."""
    def _make_bevel_tooth(xc_off: float, yc: float, hz: float):
        vb, fb = _subdivide_mesh(*_make_box(-27.0, -21.0, yc - 2.5, yc + 2.5, 0.0, hz), levels=2)
        t = np.clip((-24.0 - vb[:, 0]) / 3.0, 0.0, 1.0)
        vb[:, 2] *= 1.0 - 0.35 * t
        vb[:, 0] += xc_off
        return vb, fb

    q_v, q_f = [], []
    off = 0
    for xc_off, yc, hz in ((0.0, -14.0, 6.0), (3.0, 0.0, 8.2), (0.0, 14.0, 6.0)):
        vb, fb = _make_bevel_tooth(xc_off, yc, hz)
        q_v.append(vb)
        q_f.append(fb + off)
        off += len(vb)
    quad_v = np.vstack(q_v)
    quad_f = np.vstack(q_f)

    cbct_v, cbct_f = [quad_v], [quad_f]
    off = len(quad_v)
    for xc, yc, hz in ((-8.0, -28.0, 5.0), (8.0, -28.0, 5.2), (24.0, -14.0, 5.5), (26.0, 4.0, 6.3), (26.0, 20.0, 6.8)):
        vb, fb = _subdivide_mesh(*_make_box(xc - 3.5, xc + 3.5, yc - 3.0, yc + 3.0, 0.0, hz), levels=2)
        cbct_v.append(vb)
        cbct_f.append(fb + off)
        off += len(vb)
    full_v = np.vstack(cbct_v)
    full_f = np.vstack(cbct_f)
    full_n = _unit_vertex_normals(full_v, full_f)

    pts_4 = np.array([[-24.0, -14.0, 3.0], [-21.0, -4.5, 4.3], [-21.0, 4.5, 4.3], [-24.0, 14.0, 3.0]])
    r_m = Rotation.from_euler("xyz", [12.0, -10.0, 35.0], degrees=True).as_matrix()
    t_m = np.array([40.0, -25.0, 12.0])
    tc_cbct = reg.ToothCenters(fdi=(47, 46, 45, 44), points=pts_4)
    tc_ios = reg.ToothCenters(fdi=(47, 46, 45, 44), points=pts_4 @ r_m.T + t_m)

    cfg = _default_reg_cfg(use_pca_yaw=False, check_mirror=True, min_target_coverage=0.1, min_overlap_fraction=0.5)
    prop = reg_auto.propose_ios_to_cbct(
        quad_v @ r_m.T + t_m, quad_f, full_v, full_n,
        config=cfg, gates=_default_gates(), stability=_default_stability(),
        teeth_ios=tc_ios, teeth_cbct=tc_cbct, tooth_jaw="lower",
    )
    assert prop.status == reg_auto.STATUS_UNKNOWN
    assert prop.transform_ios_to_cbct is None
    assert prop.metrics["mirror_ratio"] is not None
    assert prop.metrics["mirror_ratio"] >= 0.85
    assert any(r.startswith("nghi_guong") for r in prop.reasons), prop.reasons


def test_r5_grid_sample_se3_and_scale_invariance():
    """R-5 (P2): _grid_sample must be dimensionally homogeneous (mm) and SE(3)-invariant."""
    rng = np.random.default_rng(1)
    pts = np.column_stack(
        [rng.uniform(-40.0, 40.0, 2000), rng.uniform(-30.0, 30.0, 2000), rng.uniform(-0.05, 0.05, 2000)]
    )
    idx0 = reg_auto._grid_sample(pts, 500, np.random.default_rng(1))

    r_mat = Rotation.from_euler("xyz", [45.0, 35.0, -62.0], degrees=True).as_matrix()
    t_vec = np.array([600.0, -500.0, 624.5])
    idx_se3 = reg_auto._grid_sample(pts @ r_mat.T + t_vec, 500, np.random.default_rng(1))
    np.testing.assert_array_equal(idx0, idx_se3)

    idx_scaled = reg_auto._grid_sample(10.0 * pts, 500, np.random.default_rng(1))
    np.testing.assert_array_equal(idx0, idx_scaled)


# ===========================================================================
# ivn/crown.py: C-1 .. C-6
# ===========================================================================

def test_c1_resolve_collisions_bsr_blocks_induced_self_intersection():
    """C-1 (P0): resolve_collisions_bsr must fail-closed if deformation creates self-intersections."""
    prof_xz = [
        (-3.0, 0.0),
        (3.5, 0.0),
        (3.5, 1.00),
        (1.5, 1.35),
        (3.5, 1.80),
        (3.5, 5.00),
        (-3.0, 5.00),
    ]
    n_p = len(prof_xz)
    verts = np.asarray([[x, y, z] for y in (-3.0, 3.0) for x, z in prof_xz], dtype=np.float64)
    cap_tris = [(1, 2, 3), (4, 5, 6), (0, 1, 3), (0, 3, 6), (3, 4, 6)]
    faces = []
    for a, b, c in cap_tris:
        faces.append([a, b, c])
        faces.append([n_p + a, n_p + c, n_p + b])
    for k in range(n_p):
        k2 = (k + 1) % n_p
        faces.append([k, n_p + k, n_p + k2])
        faces.append([k, n_p + k2, k2])
    faces = np.asarray(faces, dtype=np.int64)

    crown._validate_closed_outward_mesh(verts, faces, role="grooved_crown")
    assert mesh_selfint.self_intersections(verts, faces)[0] == 0

    v_opp, f_opp = _make_box(-4.0, 4.0, -4.0, 4.0, 4.10, 8.0)
    inner_pts = np.array([[-1.0, 0.0, 2.0], [-1.0, -1.0, 2.0], [-1.0, 1.0, 2.5]])
    margin_ring = np.array([[-3.0, -3.0, 1.0], [3.5, -3.0, 1.0], [3.5, 3.0, 1.0], [-3.0, 3.0, 1.0]])
    prof = crown_eval.ThicknessProfile(
        margin_lps=margin_ring,
        occlusal_direction_lps=np.array([0.0, 0.0, 1.0]),
        margin_mm=0.3,
        wall_mm=0.5,
        occlusal_mm=0.5,
        ramp_mm=0.8,
    )
    settings = crown.CollisionSettings(
        direction_lps=(0.0, 0.0, 1.0),
        inner_wall_lps=inner_pts,
        config=_default_crown_cfg(),
        profile=prof,
        max_move_mm=1.0,
    )
    snapshot = verts.copy()
    # V2-129 (20c7091a) hardened _validate_closed_outward_mesh with a check_patch
    # self-intersection scan, so the wall-thickness audit now refuses the folded
    # envelope before the final _brush_intersection_count. Either gate must fire
    # and the root cause must still be the induced self-intersection.
    with pytest.raises(crown.CrownError, match="self-intersecting|closed outward mesh") as err:
        crown.resolve_collisions_bsr((verts, faces), [], opposing_mesh=(v_opp, f_opp), settings=settings)
    assert "self-intersecting" in str(err.value) or "self-intersecting" in str(err.value.__cause__)
    np.testing.assert_array_equal(verts, snapshot)


@pytest.mark.parametrize(
    "depth",
    [1e-10, 8e-9, float(np.nextafter(1e-8, 0.0)), 1e-8, float(np.nextafter(1e-8, 1.0))],
)
def test_c2_sub_1e8_penetration_detected_without_blind_band(depth):
    """C-2 (P0): Penetrating solids at <= 1e-8 mm must report penetrating=True and exact -depth."""
    va, fa = _make_box(-10.0, 0.0, 0.0, 10.0, 0.0, 10.0)
    vb, fb = _make_box(-depth, 10.0, 2.0, 8.0, 2.0, 8.0)
    res = crown.signed_distance_mesh_to_mesh(va, fa, vb, fb, contact_tolerance_mm=0.0)
    assert res.penetrating is True
    assert res.max_penetration_mm == pytest.approx(depth, rel=1e-4, abs=1e-12)
    assert res.min_signed_distance_mm == pytest.approx(-depth, rel=1e-4, abs=1e-12)


def test_c2_exact_flush_touching_remains_non_penetrating_under_se3():
    """C-2 (P0): Removing _SURFACE_EPS blind band must keep exact flush contact non-penetrating under SE(3)."""
    va, fa = _make_box(-10.0, 0.0, 0.0, 10.0, 0.0, 10.0)
    vb, fb = _make_box(0.0, 10.0, 2.0, 8.0, 2.0, 8.0)
    r_mat = Rotation.from_euler("xyz", [23.0, -37.0, 51.0], degrees=True).as_matrix()
    t_vec = np.array([600.0, -500.0, 624.5])
    for v1, v2 in ((va, vb), (va @ r_mat.T + t_vec, vb @ r_mat.T + t_vec)):
        res = crown.signed_distance_mesh_to_mesh(v1, fa, v2, fb, contact_tolerance_mm=0.0)
        assert res.penetrating is False
        assert res.max_penetration_mm == 0.0
        assert res.min_signed_distance_mm == 0.0


def test_c3_mode2_se3_invariance_1000mm_and_rejects_parallel_mesiodistal():
    """C-3 (P1): Default mesiodistal_lps=None must make Mode 2 SE(3)-invariant; parallel explicit axis rejected."""
    vc, fc = _make_box(-4.0, 4.0, -4.0, 4.0, 0.0, 6.0)
    vn1, fn1 = _make_box(-8.0, -3.90, -3.0, 3.0, 1.0, 5.0)
    vn2, fn2 = _make_box(3.90, 8.0, -3.0, 3.0, 1.0, 5.0)
    inner_pts = np.array([[0.0, 0.0, 2.0]])
    cfg = _default_crown_cfg()

    r0 = crown.resolve_collisions_bsr(
        (vc, fc),
        [(vn1, fn1), (vn2, fn2)],
        settings=crown.CollisionSettings(direction_lps=(0.0, 0.0, 1.0), inner_wall_lps=inner_pts, config=cfg),
    )
    assert r0.status == "ESTIMATED"
    assert r0.shrink_fraction > 0.0

    # Test both 90-deg Y rotation (maps occlusal axis to world +X!) and general 3D rotation at ||t|| = 1000 mm.
    t_vec = np.array([600.0, -500.0, 624.5])
    rotations = [
        np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]),
        Rotation.from_euler("xyz", [29.0, -47.0, 73.0], degrees=True).as_matrix(),
    ]
    for r_mat in rotations:
        tf = lambda p, rm=r_mat: p @ rm.T + t_vec
        s_rot = crown.CollisionSettings(
            direction_lps=tuple(r_mat @ np.array([0.0, 0.0, 1.0])),
            inner_wall_lps=tf(inner_pts),
            config=cfg,
        )
        r_rot = crown.resolve_collisions_bsr((tf(vc), fc), [(tf(vn1), fn1), (tf(vn2), fn2)], settings=s_rot)
        assert r_rot.status == "ESTIMATED"
        assert r_rot.modes == r0.modes
        assert r_rot.shrink_fraction == pytest.approx(r0.shrink_fraction, abs=1e-12)
        assert mesh_selfint.self_intersections(r_rot.vertices_lps, r_rot.faces)[0] == 0
        np.testing.assert_allclose(r_rot.vertices_lps, tf(r0.vertices_lps), atol=1e-9)

    # Explicit mesiodistal_lps parallel to direction_lps must fail-closed.
    s_bad = crown.CollisionSettings(
        direction_lps=(0.0, 0.0, 1.0),
        inner_wall_lps=inner_pts,
        config=cfg,
        mesiodistal_lps=(0.0, 0.0, 1.0),
    )
    with pytest.raises(crown.CrownError, match="parallel"):
        crown.resolve_collisions_bsr((vc, fc), [(vn1, fn1), (vn2, fn2)], settings=s_bad)


def test_c3_mode1_neighbour_with_deep_root_pushes_laterally_only():
    """C-3 (P1): Mode 1 push must be projected orthogonal to occlusal axis (zero axial Z drift)."""
    vc, fc = _make_box(-4.0, 4.0, -4.0, 4.0, 0.0, 6.0)
    vn_root, fn_root = _make_box(3.95, 8.0, -3.0, 3.0, -12.0, 5.0)
    v_opp, f_opp = _make_box(-3.0, 3.0, -3.0, 3.0, 6.02, 10.0)
    inner_pts = np.array([[0.0, 0.0, 2.0]])
    s0 = crown.CollisionSettings(direction_lps=(0.0, 0.0, 1.0), inner_wall_lps=inner_pts, config=_default_crown_cfg())

    res = crown.resolve_collisions_bsr((vc, fc), [(vn_root, fn_root)], opposing_mesh=(v_opp, f_opp), settings=s0)
    assert res.status == "ESTIMATED"
    assert 0 not in res.modes
    assert all(m == 1 for m in res.modes)
    assert abs(float(res.rigid_pose_lps[2, 3])) < 1e-12
    assert float(res.rigid_pose_lps[0, 3]) == pytest.approx(-0.05, abs=1e-12)


def test_c4_bnb_budget_exhaustion_is_fail_closed(monkeypatch):
    """C-4 (P1): _max_penetration_bnb must raise CrownError on budget exhaustion (never silently return 0.0)."""
    # 1. Exact 900-decoy-strip + localized 0.45 mm crossing ridge probe from audit report.
    xs_d = np.linspace(-1.8, 1.8, 901)
    vd_l, fd_l, idx_d = [], [], {}
    for ix, x in enumerate(xs_d):
        for iy, y in enumerate((1.0, 39.0)):
            for iz, z in enumerate((-8.0, 0.0)):
                idx_d[(ix, iy, iz)] = len(vd_l)
                vd_l.append([x, y, z])

    def _qd(a, b, c, d):
        fd_l.append([a, b, c])
        fd_l.append([a, c, d])

    nx_d = len(xs_d) - 1
    for ix in range(nx_d):
        _qd(idx_d[(ix, 0, 0)], idx_d[(ix, 1, 0)], idx_d[(ix + 1, 1, 0)], idx_d[(ix + 1, 0, 0)])
        _qd(idx_d[(ix, 0, 1)], idx_d[(ix + 1, 0, 1)], idx_d[(ix + 1, 1, 1)], idx_d[(ix, 1, 1)])
        _qd(idx_d[(ix, 0, 0)], idx_d[(ix + 1, 0, 0)], idx_d[(ix + 1, 0, 1)], idx_d[(ix, 0, 1)])
        _qd(idx_d[(ix, 1, 0)], idx_d[(ix, 1, 1)], idx_d[(ix + 1, 1, 1)], idx_d[(ix + 1, 1, 0)])
    _qd(idx_d[(0, 0, 0)], idx_d[(0, 0, 1)], idx_d[(0, 1, 1)], idx_d[(0, 1, 0)])
    _qd(idx_d[(nx_d, 0, 0)], idx_d[(nx_d, 1, 0)], idx_d[(nx_d, 1, 1)], idx_d[(nx_d, 0, 1)])
    vd, fd = np.asarray(vd_l, dtype=np.float64), np.asarray(fd_l, dtype=np.int64)
    vr, fr = _make_box(-2.4, 2.4, -0.15, 0.15, -5.0, 0.45)
    va_st = np.vstack([vd, vr])
    fa_st = np.vstack([fd, fr + len(vd)])
    vb_st, fb_st = _make_box(-2.0, 2.0, -40.0, 40.0, 0.0, 10.0)

    try:
        r_st = crown.signed_distance_mesh_to_mesh(va_st, fa_st, vb_st, fb_st, contact_tolerance_mm=0.05)
    except crown.CrownError:
        pass  # fail-closed on budget exhaustion is explicitly valid
    else:
        assert r_st.penetrating is True
        assert r_st.max_penetration_mm == pytest.approx(0.45, abs=1e-3)

    # 2. Forced BnB starvation (1 iteration) on non-vertex face-interior peak MUST raise CrownError.
    plate_v, plate_f = _make_box(-10.0, 10.0, -10.0, 10.0, -0.2, 0.2)
    tri_poly = [(1.0, 1.0), (5.0, 1.0), (1.0, 5.0)]
    tri_v = np.array([[x, y, -5.0] for x, y in tri_poly] + [[x, y, 5.0] for x, y in tri_poly], dtype=np.float64)
    tri_f = np.array(
        [[0, 2, 1], [3, 4, 5], [0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4], [2, 0, 3], [2, 3, 5]],
        dtype=np.int64,
    )
    monkeypatch.setattr(crown, "_BNB_MAX_ITERS", 1)
    with pytest.raises(crown.CrownError, match="Exhausted penetration branch-and-bound budget"):
        crown.signed_distance_mesh_to_mesh(plate_v, plate_f, tri_v, tri_f, contact_tolerance_mm=0.0)


def test_c5_rejects_pinched_nonmanifold_vertex_and_genus1_torus():
    """C-5 (P2): _validate_closed_outward_mesh must reject pinched vertices (Euler=3) and genus-1 tori (Euler=0)."""
    # 1. Pinched non-manifold vertex (two boxes sharing vertex 6)
    v1, f1 = _make_box(0.0, 2.0, 0.0, 2.0, 0.0, 2.0)
    v2, f2 = _make_box(2.0, 4.0, 2.0, 4.0, 2.0, 4.0)
    v_pinch = np.vstack([v1, v2[1:]])
    remap = np.array([6] + list(range(8, 15)), dtype=np.int64)
    f_pinch = np.vstack([f1, remap[f2]])
    topo = mesh_ops.mesh_topology_report(v_pinch, f_pinch)
    assert topo.n_nonmanifold_vertices == 1 and topo.euler_characteristic == 3
    with pytest.raises(crown.CrownError, match="non-manifold/pinched"):
        crown._validate_closed_outward_mesh(v_pinch, f_pinch, role="pinched_crown")

    # 2. Closed outward genus-1 torus (Euler == 0)
    v_tor, f_tor = _make_torus()
    topo_t = mesh_ops.mesh_topology_report(v_tor, f_tor)
    assert topo_t.is_closed_manifold and topo_t.euler_characteristic == 0
    with pytest.raises(crown.CrownError, match="Euler characteristic"):
        crown._validate_closed_outward_mesh(v_tor, f_tor, role="torus_crown")


def test_c6_shallow_angle_crossing_and_multipoint_concave_boundary_contact():
    """C-6 (P2): Shallow-angle (5e-9 rad) crossing & multi-point concave contact detected without false error."""
    # 1. Shallow-angle crossing in (1e-12, 1e-8] rad
    va, fa = _make_box(0.0, 10.0, 0.0, 10.0, 0.0, 10.0)
    vb, fb = _make_box(2.0, 8.0, 2.0, 8.0, 10.0 - 2e-9, 20.0)
    th = 5e-9
    ry = np.array([[math.cos(th), 0.0, math.sin(th)], [0.0, 1.0, 0.0], [-math.sin(th), 0.0, math.cos(th)]])
    c_b = np.array([5.0, 5.0, 10.0])
    vb_tilt = (vb - c_b) @ ry.T + c_b
    assert crown._overlaps(crown._MeshQueryAccel(va, fa), crown._MeshQueryAccel(vb_tilt, fb), ()) is True

    # 2. Multi-point contact: pillar 1 touches z=0 near global centroid; pillar 2 penetrates +0.05 mm at x=8.
    p1_v, p1_f = _make_box(-1.0, 1.0, -1.0, 1.0, -4.0, 0.0)
    p2_v, p2_f = _make_box(7.0, 9.0, -1.0, 1.0, -4.0, 0.05)
    va_m = np.vstack([p1_v, p2_v])
    fa_m = np.vstack([p1_f, p2_f + len(p1_v)])
    vb_m, fb_m = _make_box(-3.0, 11.0, -3.0, 3.0, 0.0, 4.0)
    assert crown._overlaps(crown._MeshQueryAccel(va_m, fa_m), crown._MeshQueryAccel(vb_m, fb_m), ()) is True
    res = crown.signed_distance_mesh_to_mesh(va_m, fa_m, vb_m, fb_m, contact_tolerance_mm=0.0)
    assert res.penetrating is True
    assert res.max_penetration_mm == pytest.approx(0.05, abs=1e-4)


# ===========================================================================
# AUDIT-V257 adversarial counterexamples (R-1, R-2, R-4, R-5)
# ===========================================================================

def _make_audit_ellipsoid(n_pts: int = 240, seed: int = 257):
    x = np.random.default_rng(seed).normal(size=(n_pts, 3))
    v = x / np.linalg.norm(x, axis=1)[:, None] * np.array([2.4, 1.8, 2.0])
    h = ConvexHull(v)
    f = h.simplices.copy()
    i, j, k = v[f].transpose(1, 0, 2)
    flip = (np.cross(j - i, k - i) * h.equations[:, :3]).sum(1) < 0
    f[flip] = f[flip, ::-1]
    return v, np.asarray(f, dtype=np.int64)


def _make_audit_14_arch(n_near: int = 240, n_far: int = 240, near_indices=(0, 1, 2, 3)):
    v_dense, f_dense = _make_audit_ellipsoid(n_near, seed=257)
    v_sparse, f_sparse = _make_audit_ellipsoid(n_far, seed=258) if n_far != n_near else (v_dense, f_dense)
    u = np.linspace(-1.4, 1.4, 14)
    centers = np.c_[40.0 * np.sin(u), 32.0 * np.cos(u), np.zeros(14)]
    centers[:4, 2] = [0.0, 2.0, -2.0, 1.0]
    near_set = set(near_indices)
    verts_list, faces_list = [], []
    ios_v_list, ios_f_list = [], []
    off_all = 0
    off_ios = 0
    for idx in range(14):
        vc, fc = (v_dense, f_dense) if idx in near_set else (v_sparse, f_sparse)
        shifted = vc + centers[idx]
        verts_list.append(shifted)
        faces_list.append(fc + off_all)
        off_all += len(shifted)
        if idx in near_set:
            ios_v_list.append(shifted)
            ios_f_list.append(fc + off_ios)
            off_ios += len(shifted)
    dst_v = np.vstack(verts_list)
    dst_f = np.vstack(faces_list)
    dst_n = reg._compute_vertex_normals(dst_v, dst_f)
    ios_v = np.vstack(ios_v_list)
    ios_f = np.vstack(ios_f_list)
    return ios_v, ios_f, dst_v, dst_n, centers


def test_r1_audit_zero_normal_far_teeth_never_shrink_denominator():
    """AUDIT-V257 R-1 (P0): Zeroing normals on 10 far teeth must keep target_points=3360 and reject as UNKNOWN."""
    ios_v, ios_f, dst_v, dst_n, centers = _make_audit_14_arch(240, 240, near_indices=(0, 1, 2, 3))
    n_zero_far = dst_n.copy()
    n_zero_far[960:] = 0.0
    tc = reg.ToothCenters((17, 16, 15, 14), centers[:4])
    cfg = _default_reg_cfg(
        coarse_ios_points=600,
        coarse_target_points=8000,
        final_ios_points=4000,
        min_overlap_fraction=0.45,
        min_target_coverage=0.50,
    )

    # 1. With tooth_id initialization
    prop_tid = reg_auto.propose_ios_to_cbct(
        ios_v, ios_f, dst_v, n_zero_far,
        config=cfg, gates=_default_gates(), stability=_default_stability(),
        teeth_ios=tc, teeth_cbct=tc, tooth_jaw="upper",
    )
    assert prop_tid.status == reg_auto.STATUS_UNKNOWN
    assert prop_tid.transform_ios_to_cbct is None
    assert prop_tid.metrics["target_points"] == 3360
    assert prop_tid.metrics["target_coverage"] == pytest.approx(960.0 / 3360.0, abs=1e-4)

    # 2. Without tooth_id initialization (pure pca_yaw)
    prop_pca = reg_auto.propose_ios_to_cbct(
        ios_v, ios_f, dst_v, n_zero_far,
        config=cfg, gates=_default_gates(), stability=_default_stability(),
    )
    assert prop_pca.status == reg_auto.STATUS_UNKNOWN
    assert prop_pca.transform_ios_to_cbct is None
    assert prop_pca.metrics["target_points"] == 3360
    assert prop_pca.metrics["target_coverage"] <= 960.0 / 3360.0 + 1e-4


@pytest.mark.parametrize("near_indices", [(0, 1, 2, 3), (0, 4, 9, 13)])
def test_r1_audit_sparse_far_teeth_blocked_by_density_and_spatial_coverage(near_indices):
    """AUDIT-V257 R-1 (P0): Oversampling 4 covered teeth (240 vs 48 pts/tooth) must NOT bypass coverage gate."""
    ios_v, ios_f, dst_v, dst_n, centers = _make_audit_14_arch(240, 48, near_indices=near_indices)
    fdi_map = (17, 16, 15, 14, 13, 12, 11, 21, 22, 23, 24, 25, 26, 27)
    tc = reg.ToothCenters(tuple(fdi_map[i] for i in near_indices), centers[list(near_indices)])
    cfg = _default_reg_cfg(
        coarse_ios_points=600,
        coarse_target_points=8000,
        final_ios_points=4000,
        min_overlap_fraction=0.45,
        min_target_coverage=0.50,
    )
    prop = reg_auto.propose_ios_to_cbct(
        ios_v, ios_f, dst_v, dst_n,
        config=cfg, gates=_default_gates(), stability=_default_stability(),
        teeth_ios=tc, teeth_cbct=tc, tooth_jaw="upper",
    )
    assert prop.metrics["target_coverage"] == pytest.approx(960.0 / 1440.0, abs=1e-4)
    assert prop.metrics["spatial_target_coverage"] < 0.45
    assert prop.status == reg_auto.STATUS_UNKNOWN
    assert prop.transform_ios_to_cbct is None


def test_r2_audit_mixed_bool_python_list_and_object_array_rejected():
    """AUDIT-V257 R-2 (P0): Mixed Python list/tuple/object arrays containing bool must fail-closed."""
    a_list = np.eye(4).tolist()
    a_list[0][3] = True
    a_list2 = np.eye(4).tolist()
    a_list2[0][3] = True
    a_list2[1][1] = True
    a_tuple = tuple(tuple(row) for row in a_list)
    a_obj = np.eye(4, dtype=object)
    a_obj[0, 3] = np.bool_(False)

    mask = np.zeros((5, 11, 11), dtype=bool)
    mask[2, 2:-2, 2:-2] = True
    for bad in (a_list, a_list2, a_tuple, a_obj):
        with pytest.raises(reg_auto.AutoRegError):
            reg_auto._aff(bad)
        with pytest.raises(reg_auto.AutoRegError):
            reg_auto.teeth_surface_from_mask(
                mask, bad, min_component_fraction=0.05, smooth_sigma_vox=1.0, cell_mm=0.4
            )


@pytest.mark.parametrize("order_k", [3, 4, 6])
@pytest.mark.parametrize("rotated", [False, True])
def test_r4_audit_isotropic_covariance_ck_scanbodies_vetoed(order_k, rotated):
    """AUDIT-V257 R-4 (P1): Twisted C_3/C_4/C_6 scanbodies with sigma_z == sigma_x must be vetoed at Q=I & Q=R."""
    radii = [4.0, 3.0, 4.2, 3.1, 3.9, 2.8, 3.4, 2.4, 2.6, 2.0]
    p = [
        [r * math.cos(a), r * math.sin(a), z]
        for z, b in zip(np.linspace(-4.0, 4.0, 10), radii)
        for a in np.arange(24) * 2.0 * math.pi / 24.0
        for r in [b * (1.0 + 0.32 * math.cos(order_k * a + 0.51 * z))]
    ]
    p = np.asarray(p + [[0.0, 0.0, -4.0], [0.0, 0.0, 4.0]], dtype=np.float64)
    p[:, 2] *= p[:, 0].std() / p[:, 2].std()
    f_list = []
    for j in range(216):
        l_idx = j + 1 if j % 24 != 23 else j - 23
        f_list.extend([[j, l_idx, l_idx + 24], [j, l_idx + 24, j + 24]])
    for j in range(24):
        l_idx = (j + 1) % 24
        f_list.extend([[240, l_idx, j], [241, 216 + j, 216 + l_idx]])
    f_arr = np.asarray(f_list, dtype=np.int64)
    shot = np.c_[np.eye(242, 352), np.tile(np.eye(3).ravel(), (242, 1))]

    q_mat = Rotation.from_rotvec([0.73, -0.46, 1.27]).as_matrix() if rotated else np.eye(3)
    v_sb = p @ q_mat.T
    n_sb = reg._compute_vertex_normals(v_sb, f_arr)
    alt = np.eye(4)
    alt[:3, :3] = q_mat @ Rotation.from_rotvec([0.0, 0.0, 2.0 * math.pi / order_k]).as_matrix() @ q_mat.T
    assert_rigid(alt)
    cfg = _default_reg_cfg(use_pca_yaw=False, check_mirror=True, min_overlap_fraction=0.45, min_target_coverage=0.50)
    m_alt = reg_auto._measure(alt, v_sb, n_sb, cKDTree(v_sb), v_sb, n_sb, 1.0, cfg, {})
    assert m_alt["target_coverage"] == 1.0 and m_alt["overlap_fraction"] == 1.0

    prop = reg_auto.propose_ios_to_cbct(
        v_sb, f_arr, v_sb, n_sb,
        scanbody=reg_auto.ScanbodyFeatures(f_arr, shot, shot, 0.1),
        config=cfg, gates=_default_gates(), stability=_default_stability(),
    )
    assert prop.status == reg_auto.STATUS_UNKNOWN
    assert prop.transform_ios_to_cbct is None
    assert any(r.startswith("mo_ho: scanbody") for r in prop.reasons), prop.reasons


def test_r4_audit_unilateral_crop_box_so3_invariant_under_rx_pi():
    """AUDIT-V257 R-4 (P1): Unilateral FDI 14-17 crop_points must stay 480->480 under Rx(pi) (no world-Z fallback)."""
    v, f = _make_audit_ellipsoid(240, seed=257)
    n_v = reg._compute_vertex_normals(v, f)
    z12 = np.array([0.0, 0.0, 12.0])
    dst_v = np.vstack([v, v + z12, v[:120] - z12])
    dst_n = np.vstack([n_v, n_v, n_v[:120]])
    c_pts = np.array([[-8.0, 1.0, 0.0], [-3.0, -2.0, 0.0], [3.0, -1.0, 0.0], [7.0, 2.0, 0.0]], dtype=np.float64)
    tc = reg.ToothCenters((14, 15, 16, 17), c_pts)
    cfg = _default_reg_cfg(use_pca_yaw=False, min_overlap_fraction=0.45, min_target_coverage=0.50)

    prop0 = reg_auto.propose_ios_to_cbct(
        v, f, dst_v, dst_n,
        teeth_ios=tc, teeth_cbct=tc, tooth_jaw="upper",
        config=cfg, gates=_default_gates(), stability=_default_stability(),
    )
    rx_pi = Rotation.from_euler("x", 180.0, degrees=True).as_matrix()
    tc_rot = reg.ToothCenters((14, 15, 16, 17), c_pts @ rx_pi.T)
    prop1 = reg_auto.propose_ios_to_cbct(
        v @ rx_pi.T, f, dst_v @ rx_pi.T, dst_n @ rx_pi.T,
        teeth_ios=tc_rot, teeth_cbct=tc_rot, tooth_jaw="upper",
        config=cfg, gates=_default_gates(), stability=_default_stability(),
    )
    assert prop0.metrics["branches"]["tooth_id"]["crop_points"] == 480
    assert prop1.metrics["branches"]["tooth_id"]["crop_points"] == 480
    assert prop0.metrics["target_points"] == 600 and prop1.metrics["target_points"] == 600
    assert prop0.status == reg_auto.STATUS_UNKNOWN and prop1.status == reg_auto.STATUS_UNKNOWN

    # Equal-count copies (slightly asymmetric z-skew from random v -> m3_z branch) stay strictly Rx(pi)-invariant.
    dst_eq_v = np.vstack([v, v + z12, v - z12])
    dst_eq_n = np.vstack([n_v, n_v, n_v])
    p_eq0 = reg_auto.propose_ios_to_cbct(
        v, f, dst_eq_v, dst_eq_n,
        teeth_ios=tc, teeth_cbct=tc, tooth_jaw="upper",
        config=cfg, gates=_default_gates(), stability=_default_stability(),
    )
    p_eq1 = reg_auto.propose_ios_to_cbct(
        v @ rx_pi.T, f, dst_eq_v @ rx_pi.T, dst_eq_n @ rx_pi.T,
        teeth_ios=tc_rot, teeth_cbct=tc_rot, tooth_jaw="upper",
        config=cfg, gates=_default_gates(), stability=_default_stability(),
    )
    assert p_eq0.metrics["branches"]["tooth_id"]["crop_points"] == p_eq1.metrics["branches"]["tooth_id"]["crop_points"]

    # Exact z <-> -z mirror-balanced target (mean_z == 0, m3_z == 0, pos_ext == neg_ext) uses symmetric crop (960->960).
    v_mir = v * np.array([1.0, 1.0, -1.0])
    n_mir = n_v * np.array([1.0, 1.0, -1.0])
    dst_sym_v = np.vstack([v, v_mir, v + z12, v_mir - z12])
    dst_sym_n = np.vstack([n_v, n_mir, n_v, n_mir])
    p_sym0 = reg_auto.propose_ios_to_cbct(
        v, f, dst_sym_v, dst_sym_n,
        teeth_ios=tc, teeth_cbct=tc, tooth_jaw="upper",
        config=cfg, gates=_default_gates(), stability=_default_stability(),
    )
    p_sym1 = reg_auto.propose_ios_to_cbct(
        v @ rx_pi.T, f, dst_sym_v @ rx_pi.T, dst_sym_n @ rx_pi.T,
        teeth_ios=tc_rot, teeth_cbct=tc_rot, tooth_jaw="upper",
        config=cfg, gates=_default_gates(), stability=_default_stability(),
    )
    assert p_sym0.metrics["branches"]["tooth_id"]["crop_points"] == 960
    assert p_sym1.metrics["branches"]["tooth_id"]["crop_points"] == 960


def test_r5_audit_grid_sample_se3_scale_permutation_and_near_degenerate_svd():
    """AUDIT-V257 R-5 (P2): _grid_sample must agree 500/500 under SE(3), scaling, permutation, & near-degenerate SVD."""
    x_raw = np.random.default_rng(257).normal(size=(2000, 3)) * np.array([4.0, 2.0, 1.0])
    u_svd = np.linalg.svd(x_raw - x_raw.mean(axis=0), full_matrices=False)[0]
    y_deg = u_svd * np.array([10.0, 10.0 + 1e-13, 3.0])

    r_mat = Rotation.from_rotvec([0.73, -0.46, 1.27]).as_matrix()
    t_vec = np.array([600.0, -500.0, 624.5], dtype=np.float64)
    perm = np.random.default_rng(258).permutation(len(x_raw))

    for pts in (x_raw, y_deg):
        idx_base = reg_auto._grid_sample(pts, 500, np.random.default_rng(257))
        idx_se3 = reg_auto._grid_sample(pts @ r_mat.T + t_vec, 500, np.random.default_rng(257))
        idx_scale = reg_auto._grid_sample(7.0 * pts, 500, np.random.default_rng(257))
        idx_perm = np.sort(perm[reg_auto._grid_sample(pts[perm], 500, np.random.default_rng(257))])

        assert len(idx_base) == 500
        np.testing.assert_array_equal(idx_se3, idx_base)
        np.testing.assert_array_equal(idx_scale, idx_base)
        np.testing.assert_array_equal(idx_perm, idx_base)


# ===========================================================================
# AUDIT-V257R adversarial counterexamples (R-1, R-2, R-4, R-5)
# ===========================================================================

@pytest.mark.parametrize("size,zero_far", [(240, False), (48, False), (48, True)])
def test_r1_audit_r_large_ellipsoids_4_corner_sparse_blocked(size, zero_far):
    """AUDIT-V257R R-1 (P0): 14 large [3.3,3.3,13] ellipsoids with 4 dense corners + 10 sparse teeth must be UNKNOWN."""
    x = np.random.default_rng(257).normal(size=(240, 3))
    v = x / np.linalg.norm(x, axis=1)[:, None] * np.array([3.3, 3.3, 13.0])
    h = ConvexHull(v)
    f = h.simplices.copy()
    i, j, k = v[f].transpose(1, 0, 2)
    flip = (np.cross(j - i, k - i) * h.equations[:, :3]).sum(1) < 0
    f[flip] = f[flip, ::-1]
    u = np.linspace(-1.4, 1.4, 14)
    p = np.c_[40.0 * np.sin(u), 32.0 * np.cos(u), np.zeros(14)]
    p[:4, 2] = [0.0, 2.0, -2.0, 1.0]
    p[:, :2] *= 1.15
    d = np.vstack([v + c for c in p])
    f_all = np.vstack([f + 240 * idx for idx in range(14)])
    n_all = reg._compute_vertex_normals(d, f_all)

    j_sel = [0, 4, 9, 13]
    tc = reg.ToothCenters((17, 13, 23, 27), p[j_sel])
    ids = np.arange(3360).reshape(14, 240)
    ix = ids[j_sel].ravel()
    t_idx = np.r_[ix, np.delete(ids, j_sel, axis=0)[:, :size].ravel()]
    nn = n_all[t_idx].copy()
    if zero_far:
        nn[960:] = 0.0

    cfg = _default_reg_cfg(
        coarse_ios_points=600,
        coarse_target_points=8000,
        final_ios_points=4000,
        min_overlap_fraction=0.45,
        min_target_coverage=0.50,
    )
    prop = reg_auto.propose_ios_to_cbct(
        d[ix], f_all[:4 * len(f)], d[t_idx], nn,
        teeth_ios=tc, teeth_cbct=tc, tooth_jaw="upper",
        config=cfg, gates=_default_gates(), stability=_default_stability(),
    )
    assert prop.status == reg_auto.STATUS_UNKNOWN
    assert prop.transform_ios_to_cbct is None
    assert prop.metrics["area_target_coverage"] < 0.38
    assert prop.metrics["spatial_target_coverage"] < 0.42


@pytest.mark.parametrize("flag", [True, np.bool_(True)])
def test_r2_audit_r_userlist_and_deque_mixed_bool_rejected(flag):
    """AUDIT-V257R R-2 (P0): UserList, deque, and nested deque sequences containing bool must raise AutoRegError."""
    a_mat = np.eye(4).tolist()
    a_mat[0][3] = flag
    a_mat[1][1] = flag
    mask = np.zeros((5, 11, 11), dtype=bool)
    mask[2, 2:-2, 2:-2] = True
    for bad in (UserList(a_mat), deque(a_mat), list(map(deque, a_mat)), deque(map(UserList, a_mat))):
        with pytest.raises(reg_auto.AutoRegError):
            reg_auto._aff(bad)
        with pytest.raises(reg_auto.AutoRegError):
            reg_auto.teeth_surface_from_mask(
                mask, bad, min_component_fraction=0.05, smooth_sigma_vox=1.0, cell_mm=0.4
            )


@pytest.mark.parametrize("rotated", [False, True])
def test_r4_audit_r_subdivided_c3_scanbody_vetoed_via_area_centroid(rotated):
    """AUDIT-V257R R-4 (P1): Subdividing 48 +X faces of C_3 scanbody must not evade symmetry veto."""
    radii = [4.0, 3.0, 4.2, 3.1, 3.9, 2.8, 3.4, 2.4, 2.6, 2.0]
    p = [
        [r * math.cos(a), r * math.sin(a), z]
        for z, b in zip(np.linspace(-4.0, 4.0, 10), radii)
        for a in np.arange(24) * 2.0 * math.pi / 24.0
        for r in [b * (1.0 + 0.32 * math.cos(3 * a + 0.51 * z))]
    ]
    p = np.asarray(p + [[0.0, 0.0, -4.0], [0.0, 0.0, 4.0]], dtype=np.float64)
    p[:, 2] *= p[:, 0].std() / p[:, 2].std()
    f_list = []
    for j in range(216):
        l_idx = j + 1 if j % 24 != 23 else j - 23
        f_list.extend([[j, l_idx, l_idx + 24], [j, l_idx + 24, j + 24]])
    for j in range(24):
        l_idx = (j + 1) % 24
        f_list.extend([[240, l_idx, j], [241, 216 + j, 216 + l_idx]])
    f_arr = np.asarray(f_list, dtype=np.int64)

    # Subdivide 48 +X faces at their centroids -> vertex mean shifts 0.631 mm off axis while surface stays C_3.
    sel = np.argsort(p[f_arr].mean(1)[:, 0])[-48:]
    i, j, l_v = f_arr[sel].T
    h_idx = np.arange(242, 290, dtype=np.int64)
    p = np.vstack([p, p[f_arr[sel]].mean(1)])
    f_arr = np.vstack([np.delete(f_arr, sel, axis=0), np.c_[i, j, h_idx], np.c_[j, l_v, h_idx], np.c_[l_v, i, h_idx]])
    shot = np.c_[np.eye(290, 352), np.tile(np.eye(3).ravel(), (290, 1))]

    q_mat = Rotation.from_rotvec([0.73, -0.46, 1.27]).as_matrix() if rotated else np.eye(3)
    v_sb = p @ q_mat.T
    n_sb = reg._compute_vertex_normals(v_sb, f_arr)
    cfg = _default_reg_cfg(use_pca_yaw=False, check_mirror=True, min_overlap_fraction=0.45, min_target_coverage=0.50)
    prop = reg_auto.propose_ios_to_cbct(
        v_sb, f_arr, v_sb, n_sb,
        scanbody=reg_auto.ScanbodyFeatures(f_arr, shot, shot, 0.1),
        config=cfg, gates=_default_gates(), stability=_default_stability(),
    )
    assert prop.status == reg_auto.STATUS_UNKNOWN
    assert prop.transform_ios_to_cbct is None
    assert any("3-fold symmetry (120 deg)" in r for r in prop.reasons), prop.reasons


def test_r5_audit_r_helical_rings_axisymmetric_and_c1_spiral_grid_sample():
    """AUDIT-V257R R-5 (P2): Exact 100% SE(3)/scale/permutation identity on D_40 helical rings & C_1 spiral."""
    r_mat = Rotation.from_rotvec([0.73, -0.46, 1.27]).as_matrix()
    t_vec = np.array([600.0, -500.0, 624.5], dtype=np.float64)
    perm = np.random.default_rng(258).permutation(2000)

    # 1. Exact D_40-symmetric 50x40 helical rings (every orbit has size 80 -> max invariant subset <= 500 is 480).
    a = np.arange(40)[:, None] * 2.0 * math.pi / 40.0
    z = np.arange(50)[None, :]
    p_sym = np.stack(
        np.broadcast_arrays(5.0 * np.cos(a + 0.31 * z), 5.0 * np.sin(a + 0.31 * z), z * 0.5),
        axis=-1,
    ).reshape(-1, 3)
    g0 = reg_auto._grid_sample(p_sym, 500, np.random.default_rng(257))
    assert len(g0) == 480
    np.testing.assert_array_equal(reg_auto._grid_sample(p_sym @ r_mat.T + t_vec, 500, np.random.default_rng(257)), g0)
    np.testing.assert_array_equal(reg_auto._grid_sample(7.0 * p_sym, 500, np.random.default_rng(257)), g0)
    np.testing.assert_array_equal(np.sort(perm[reg_auto._grid_sample(p_sym[perm], 500, np.random.default_rng(257))]), g0)

    # 2. Tapered C_1 helical cylinder (deg12=True, tiny 0.002 m=1 harmonic breaks C_40 -> exact 500/500/500).
    r_c1 = (5.0 - 0.5 * z / 50.0) * (1.0 + 0.002 * np.cos(a + 0.31 * z))
    p_c1 = np.stack(
        np.broadcast_arrays(r_c1 * np.cos(a + 0.31 * z), r_c1 * np.sin(a + 0.31 * z), z * 0.5),
        axis=-1,
    ).reshape(-1, 3)
    g1 = reg_auto._grid_sample(p_c1, 500, np.random.default_rng(257))
    assert len(g1) == 500
    np.testing.assert_array_equal(reg_auto._grid_sample(p_c1 @ r_mat.T + t_vec, 500, np.random.default_rng(257)), g1)
    np.testing.assert_array_equal(reg_auto._grid_sample(7.0 * p_c1, 500, np.random.default_rng(257)), g1)
    np.testing.assert_array_equal(np.sort(perm[reg_auto._grid_sample(p_c1[perm], 500, np.random.default_rng(257))]), g1)
