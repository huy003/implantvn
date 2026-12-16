"""WP V2-70: Intrinsic SE(3)-invariant SHOT352, external MRML Bite/Scanbody registration,
and spacing-adaptive sigma_vox in reg_p2v.

100% synthetic geometry (CBCT_LPS, mm; RESEARCH ONLY, zero PHI).
"""
from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parents[1]
SLICER_PKG = REPO_ROOT / "slicer" / "ImplantVN"
for _p in (str(SLICER_PKG), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ImplantVNLib  # noqa: E402
from ImplantVNLib.logic import mrml_bridge as mrml  # noqa: E402
from ImplantVNLib.logic import reg_step as step  # noqa: E402
from ImplantVNLib.logic.real_sample import REAL_DATA_KIND  # noqa: E402
from ImplantVNLib.logic.shell_logic import ShellSession  # noqa: E402
from ImplantVNLib.ui.reg_panel import RegistrationPanel  # noqa: E402
import ivn  # noqa: E402
from ivn import bite, frames, reg, reg_auto, reg_p2v  # noqa: E402
from ivn.geom.phantom_bite import make_adversarial_bite_phantom, make_clean_bite_phantom  # noqa: E402
from ivn.reg_stability import StabilityConfig  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers: synthetic scanbody, 3-tooth arch, degenerate solids, and MRML mocks
# ---------------------------------------------------------------------------

def _make_scanbody_mesh(order_k: int = 3, *, asymmetric: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Closed tapered scanbody mesh with sharp >40 deg dihedral ribs and optional C_1 bevel."""
    n_seg = 6 * order_k
    n_rings = 8
    zs = np.linspace(0.0, 9.5, n_rings)
    verts = []
    for iz, z in enumerate(zs):
        taper = 4.3 - 1.8 * (z / 9.5)
        z_mod = 1.0 + (0.19 if iz % 2 == 1 else -0.11)
        for it in range(n_seg):
            ang = 2.0 * math.pi * it / float(n_seg)
            lobe = 1.0 + 0.33 * math.cos(order_k * ang) + 0.13 * math.sin(order_k * ang)
            if asymmetric:
                lobe += 0.34 * math.cos(ang) - 0.11 * math.sin(2.0 * ang)
            r = taper * z_mod * lobe
            verts.append([r * math.cos(ang), r * math.sin(ang), z])
    c_bot = len(verts)
    verts.append([0.0, 0.0, 0.0])
    c_top = len(verts)
    verts.append([0.0, 0.0, 9.5])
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


def _auto_cfg(**overrides: object) -> reg_auto.AutoRegConfig:
    base = dict(
        coarse_ios_points=220,
        coarse_target_points=800,
        yaw_step_deg=15.0,
        coarse_trim_fraction=0.7,
        n_stage_b=8,
        n_stage_c=4,
        final_ios_points=300,
        roi_margin_mm=3.0,
        min_overlap_fraction=0.55,
        min_target_coverage=0.50,
        ambiguity_score_ratio=0.90,
        distinct_angle_deg=10.0,
        distinct_shift_mm=3.0,
        mirror_score_ratio=0.85,
        use_bsr_triplet=False,
        use_pca_yaw=False,
        check_mirror=False,
        seed=0,
    )
    base.update(overrides)
    return reg_auto.AutoRegConfig(**base)


def _reg_gates() -> reg.RegistrationConfig:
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


def _stab_cfg() -> StabilityConfig:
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


def _rigid_pose(euler_deg: tuple[float, float, float], trans_mm: tuple[float, float, float]) -> np.ndarray:
    t = np.eye(4, dtype=np.float64)
    t[:3, :3] = Rotation.from_euler("xyz", euler_deg, degrees=True).as_matrix()
    t[:3, 3] = trans_mm
    frames.assert_rigid(t)
    return t


# ===========================================================================
# 1. Intrinsic SE(3)-invariant SHOT352 & Scanbody alignment without meta.scanbody
# ===========================================================================

def test_worktree_import_isolation():
    assert Path(ivn.__file__).resolve().parents[1] == REPO_ROOT
    assert Path(ImplantVNLib.__file__).resolve().parents[3] == REPO_ROOT


def test_shot352_lrf_det_positive_and_keypoint_subset_consistency():
    v, f = _make_scanbody_mesh(3, asymmetric=True)
    n = reg._compute_vertex_normals(v, f)
    shot = reg_auto.compute_shot352(v, n, support_radius_mm=4.5)
    assert shot.shape == (len(v), 361)
    valid = np.isfinite(shot).all(axis=1)
    assert int(valid.sum()) == len(v)

    norms = np.linalg.norm(shot[valid, :352], axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-12)

    lrfs = shot[valid, 352:].reshape(-1, 3, 3)
    dets = np.linalg.det(lrfs)
    np.testing.assert_allclose(dets, 1.0, atol=1e-12)
    gram = np.einsum("nij,nkj->nik", lrfs, lrfs)
    np.testing.assert_allclose(gram, np.broadcast_to(np.eye(3), gram.shape), atol=1e-12)

    kp = np.array([0, 7, 19, 42, 85, 120], dtype=np.int64)
    sub = reg_auto.compute_shot352(v, n, support_radius_mm=4.5, keypoint_indices=kp)
    assert sub.shape == (len(kp), 361)
    np.testing.assert_allclose(sub, shot[kp], atol=1e-13)

    shot_from_faces = reg_auto.compute_shot352(v, faces=f, support_radius_mm=4.5)
    np.testing.assert_allclose(shot_from_faces, shot, atol=1e-13)


@pytest.mark.parametrize("with_normals", [True, False])
def test_shot352_strict_se3_1000mm_and_vertex_permutation_invariance(with_normals: bool):
    v, f = _make_scanbody_mesh(3, asymmetric=True)
    n = reg._compute_vertex_normals(v, f) if with_normals else None
    s0 = reg_auto.compute_shot352(v, n, support_radius_mm=4.5)
    valid0 = np.isfinite(s0).all(axis=1)
    assert int(valid0.sum()) >= 120

    r_mat = Rotation.from_euler("xyz", [47.0, -63.0, 128.0], degrees=True).as_matrix()
    t_vec = np.array([600.0, -500.0, 624.5], dtype=np.float64)
    assert math.isclose(float(np.linalg.norm(t_vec)), 1000.0, abs_tol=0.1)

    rng = np.random.default_rng(2070)
    perm = rng.permutation(len(v))
    inv_perm = np.argsort(perm)

    v_se3 = (v @ r_mat.T + t_vec)[perm]
    n_se3 = (n @ r_mat.T)[perm] if n is not None else None
    s_se3 = reg_auto.compute_shot352(v_se3, n_se3, support_radius_mm=4.5)[inv_perm]

    np.testing.assert_array_equal(np.isfinite(s_se3).all(axis=1), valid0)
    np.testing.assert_allclose(s_se3[valid0, :352], s0[valid0, :352], atol=1e-10, rtol=0.0)

    lrf_expected = s0[valid0, 352:].reshape(-1, 3, 3) @ r_mat.T
    lrf_actual = s_se3[valid0, 352:].reshape(-1, 3, 3)
    np.testing.assert_allclose(lrf_actual, lrf_expected, atol=1e-10, rtol=0.0)
    np.testing.assert_allclose(np.linalg.det(lrf_actual), 1.0, atol=1e-12)


def test_shot352_non_coplanar_tetrahedron_succeeds_and_degenerates_fail_closed():
    tetra = np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [0.5, 4.5, 0.0], [0.8, 0.9, 3.8]], dtype=np.float64)
    st = reg_auto.compute_shot352(tetra, support_radius_mm=10.0)
    assert st.shape == (4, 361) and np.isfinite(st).all()
    np.testing.assert_allclose(np.linalg.det(st[:, 352:].reshape(-1, 3, 3)), 1.0, atol=1e-12)

    # < 4 points or < 4 distinct points -> fail-closed AutoRegError
    for bad_pts in (
        np.empty((0, 3)),
        tetra[:1],
        tetra[:2],
        tetra[:3],
        np.vstack([tetra[:3], tetra[:3], tetra[:3]]),
    ):
        with pytest.raises(reg_auto.AutoRegError):
            reg_auto.compute_shot352(bad_pts, support_radius_mm=10.0)

    # Coplanar cloud (rotated 3D plane + 1000 mm shift) & collinear cloud -> fail-closed AutoRegError
    rng = np.random.default_rng(70)
    plane2d = np.column_stack([rng.uniform(-10.0, 10.0, 64), rng.uniform(-8.0, 8.0, 64), np.zeros(64)])
    r_pl = Rotation.from_euler("xyz", [31.0, -49.0, 77.0], degrees=True).as_matrix()
    coplanar = plane2d @ r_pl.T + np.array([600.0, -500.0, 624.5])
    collinear = np.outer(np.linspace(-10.0, 10.0, 32), np.array([0.6, -0.8, 0.2]))
    for deg_pts in (coplanar, collinear):
        with pytest.raises(reg_auto.AutoRegError):
            reg_auto.compute_shot352(deg_pts, support_radius_mm=6.0)

    # NaN / Inf / bool in vertices, normals, radius, or keypoint_indices -> fail-closed AutoRegError
    v, f = _make_scanbody_mesh(3, asymmetric=True)
    n = reg._compute_vertex_normals(v, f)
    for bad_scalar in (np.nan, np.inf, -np.inf):
        v_bad = v.copy()
        v_bad[5, 1] = bad_scalar
        with pytest.raises(reg_auto.AutoRegError):
            reg_auto.compute_shot352(v_bad, n, support_radius_mm=4.5)
        n_bad = n.copy()
        n_bad[3, 2] = bad_scalar
        with pytest.raises(reg_auto.AutoRegError):
            reg_auto.compute_shot352(v, n_bad, support_radius_mm=4.5)

    for bad_rad in (0.0, -1.5, np.nan, np.inf, True, 1e-6):
        with pytest.raises(reg_auto.AutoRegError):
            reg_auto.compute_shot352(v, n, support_radius_mm=bad_rad)

    for bad_kp in ([], [-1, 0], [0, len(v)], [True, False], [1.5, 2.5]):
        with pytest.raises(reg_auto.AutoRegError):
            reg_auto.compute_shot352(v, n, support_radius_mm=4.5, keypoint_indices=bad_kp)

    v_bool = v.astype(object)
    v_bool[0, 0] = True
    with pytest.raises(reg_auto.AutoRegError):
        reg_auto.compute_shot352(v_bool, n, support_radius_mm=4.5)


@pytest.mark.parametrize("noise_mm,reverse_faces", [(0.0, False), (0.0, True), (0.008, False)])
def test_intrinsic_shot352_recovers_scanbody_pose_under_0p05mm_and_vetoes_symmetry(
    noise_mm: float, reverse_faces: bool
):
    v, f = _make_scanbody_mesh(3, asymmetric=True)
    truth = _rigid_pose((58.0, -34.0, 141.0), (600.0, -500.0, 624.5))
    rng = np.random.default_rng(701)
    dst_v = frames.apply(truth, v)
    if noise_mm > 0.0:
        dst_v = dst_v + rng.normal(0.0, noise_mm, size=dst_v.shape)
    dst_n = reg._compute_vertex_normals(dst_v, f)

    features = reg_auto.ScanbodyFeatures(target_faces=f, descriptor_radius=0.65)
    src_f = f[:, ::-1] if reverse_faces else f
    prop = reg_auto.propose_ios_to_cbct(
        v, src_f, dst_v, dst_n,
        scanbody=features,
        config=_auto_cfg(),
        gates=_reg_gates(),
        stability=_stab_cfg(),
    )
    assert prop.status == reg_auto.STATUS_ESTIMATED, prop.reasons
    assert prop.review_status == "draft_ai"
    assert prop.metrics["branches"]["scanbody"]["intrinsic_shot352"] is True
    aligned = frames.apply(prop.transform_ios_to_cbct, v)
    gt_pts = frames.apply(truth, v)
    rms_err = float(np.sqrt(np.mean(np.sum((aligned - gt_pts) ** 2, axis=1))))
    assert rms_err < 0.05

    # Symmetric C_3 scanbody without precomputed SHOT must still be vetoed as UNKNOWN!
    v_sym, f_sym = _make_scanbody_mesh(3, asymmetric=False)
    n_sym = reg._compute_vertex_normals(v_sym, f_sym)
    prop_sym = reg_auto.propose_ios_to_cbct(
        v_sym, f_sym, v_sym, n_sym,
        scanbody=reg_auto.ScanbodyFeatures(target_faces=f_sym, descriptor_radius=0.65),
        config=_auto_cfg(),
        gates=_reg_gates(),
        stability=_stab_cfg(),
    )
    assert prop_sym.status == reg_auto.STATUS_UNKNOWN
    assert prop_sym.transform_ios_to_cbct is None
    assert any("3-fold symmetry" in r for r in prop_sym.reasons), prop_sym.reasons


# ===========================================================================
# 2. Spacing-adaptive sigma_vox in ivn/reg_p2v.py (AUDIT-V266 P2-2)
# ===========================================================================

def _build_narrow_3tooth_segment(spacing_mm: float, seed: int = 70):
    rng = np.random.default_rng(seed)
    xs = np.arange(-20.0, 20.0 + 0.5 * spacing_mm, spacing_mm)
    ys = np.arange(-16.0, 16.0 + 0.5 * spacing_mm, spacing_mm)
    zs = np.arange(-12.0, 15.0 + 0.5 * spacing_mm, spacing_mm)
    zz, yy, xx = np.meshgrid(zs, ys, xs, indexing="ij")
    teeth = (
        (-8.5, -1.5, 0.0, 4.2, 3.6, 5.5),
        (0.0, 1.8, 0.0, 4.0, 3.8, 6.2),
        (8.5, -1.2, 0.0, 4.4, 3.5, 5.8),
    )
    phi_fields = []
    pts_list = []
    for cx, cy, cz, rx, ry, rz in teeth:
        phi_fields.append(np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 + ((zz - cz) / rz) ** 2) - 1.0)
        u = rng.normal(size=(450, 3))
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        p = np.column_stack([cx + rx * u[:, 0], cy + ry * u[:, 1], cz + rz * u[:, 2]])
        pts_list.append(p[p[:, 2] >= -1.0])
    phi = np.minimum.reduce(phi_fields)
    vol = 500.0 - 500.0 * np.tanh(phi * 2.5)
    aff = np.diag([spacing_mm, spacing_mm, spacing_mm, 1.0])
    aff[:3, 3] = [float(xs[0]), float(ys[0]), float(zs[0])]
    return vol, aff, np.vstack(pts_list)


def test_p2v_adaptive_sigma_vox_boosts_1mm_narrow_3tooth_observability_and_se3_invariance():
    for sp, min_obs in ((0.3, 0.15), (0.5, 0.15), (1.0, 0.14)):
        vol, aff, pts = _build_narrow_3tooth_segment(sp)
        df = reg_p2v._DistanceField(vol, 500.0, aff[:3, 3], aff[:3, :3])
        df.check_observability(pts, None)
        assert df.last_observability_ratio > min_obs, (sp, df.last_observability_ratio)

    # Full register_points_to_volume recovery at coarse 1.0 mm spacing + strict SE(3) invariance at ||t||=1000 mm
    vol1, aff1, pts1 = _build_narrow_3tooth_segment(1.0)
    init = _rigid_pose((3.0, -2.5, 4.0), (0.8, -0.6, 0.7))
    inv_true = np.eye(4)
    res0 = reg_p2v.register_points_to_volume(pts1, vol1, aff1, init, iso_value=500.0, heldout_ios_mm=pts1[:8], heldout_lps_mm=pts1[:8])
    assert res0.heldout_tre_mm is not None and res0.heldout_tre_mm < 0.25

    df0 = reg_p2v._DistanceField(vol1, 500.0, aff1[:3, 3], aff1[:3, :3])
    df0.check_observability(pts1, None)
    base_obs = df0.last_observability_ratio
    assert base_obs > 0.14

    # Anisotropic + oblique rotated grid under 10 random SE(3) world transforms with ||t|| up to 1000 mm
    vol_aniso = vol1
    aff_aniso = np.diag([0.4, 0.65, 1.0, 1.0])
    aff_aniso[:3, 3] = [-8.0, -10.4, -12.0]
    pts_aniso = pts1 * np.array([0.4, 0.65, 1.0])
    df_a0 = reg_p2v._DistanceField(vol_aniso, 500.0, aff_aniso[:3, 3], aff_aniso[:3, :3])
    df_a0.check_observability(pts_aniso, None)
    obs_a0 = df_a0.last_observability_ratio

    rng = np.random.default_rng(266)
    max_delta = 0.0
    for _ in range(10):
        r_w = Rotation.random(random_state=rng).as_matrix()
        u_t = rng.normal(size=3)
        t_w = u_t / np.linalg.norm(u_t) * 1000.0
        w_pose = np.eye(4)
        w_pose[:3, :3] = r_w
        w_pose[:3, 3] = t_w
        aff_w = w_pose @ aff_aniso
        pts_w = frames.apply(w_pose, pts_aniso)
        df_w = reg_p2v._DistanceField(vol_aniso, 500.0, aff_w[:3, 3], aff_w[:3, :3])
        df_w.check_observability(pts_w, None)
        max_delta = max(max_delta, abs(df_w.last_observability_ratio - obs_a0))
    assert max_delta < 1e-13
    del inv_true


@pytest.mark.parametrize("spacing,radius,mode", [
    (0.3, 6.0, "blur1"),
    (0.3, 10.0, "sharp0"),
    (0.5, 16.0, "noisy"),
    (0.5, 25.0, "dome"),
    (1.0, 6.0, "blur1"),
    (1.0, 6.0, "sharp0"),
    (1.0, 10.0, "noisy"),
    (1.0, 16.0, "dome"),
    (1.0, 25.0, "blur1"),
])
def test_p2v_blocks_all_isotropic_spheres_zero_false_negatives(spacing: float, radius: float, mode: str):
    rng = np.random.default_rng(int(radius * 100 + spacing * 10))
    half = radius + 6.0 * spacing
    xs = np.arange(-half, half + 0.5 * spacing, spacing)
    zz, yy, xx = np.meshgrid(xs, xs, xs, indexing="ij")
    raw = ((xx * xx + yy * yy + zz * zz) <= radius * radius).astype(np.float64) * 1000.0
    if mode == "blur1":
        vol = gaussian_filter(raw, 1.0)
    elif mode == "sharp0":
        vol = raw
    else:
        vol = gaussian_filter(raw, 1.0) + rng.normal(0.0, 45.0, size=raw.shape)
    aff = np.diag([spacing, spacing, spacing, 1.0])
    aff[:3, 3] = [float(xs[0]), float(xs[0]), float(xs[0])]

    u = rng.normal(size=(1200, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    pts = radius * u
    if mode == "dome":
        pts = pts[pts[:, 2] >= 0.15 * radius]

    df = reg_p2v._DistanceField(vol, 500.0, aff[:3, 3], aff[:3, :3])
    with pytest.raises(reg.RegistrationError, match="Unobservable"):
        df.check_observability(pts, None)
    assert df.last_observability_ratio < 0.045


@pytest.mark.parametrize("sp_xyz,radius", [
    ((0.3, 0.3, 1.0), 6.0),
    ((0.3, 0.3, 1.0), 18.0),
    ((1.0, 0.3, 0.3), 10.0),
    ((0.25, 0.25, 1.2), 10.0),
    ((0.4, 0.4, 1.0), 10.0),
])
def test_p2v_blocks_all_anisotropic_spheres_zero_false_negatives(sp_xyz: tuple[float, float, float], radius: float):
    rng = np.random.default_rng(91)
    sx, sy, sz = sp_xyz
    xs = np.arange(-(radius + 5.0 * sx), radius + 5.5 * sx, sx)
    ys = np.arange(-(radius + 5.0 * sy), radius + 5.5 * sy, sy)
    zs = np.arange(-(radius + 5.0 * sz), radius + 5.5 * sz, sz)
    zz, yy, xx = np.meshgrid(zs, ys, xs, indexing="ij")
    vol = gaussian_filter(((xx * xx + yy * yy + zz * zz) <= radius * radius).astype(np.float64) * 1000.0, 1.0)
    aff = np.diag([sx, sy, sz, 1.0])
    aff[:3, 3] = [float(xs[0]), float(ys[0]), float(zs[0])]
    u = rng.normal(size=(900, 3))
    pts = radius * (u / np.linalg.norm(u, axis=1, keepdims=True))

    df = reg_p2v._DistanceField(vol, 500.0, aff[:3, 3], aff[:3, :3])
    with pytest.raises(reg.RegistrationError, match="Unobservable"):
        df.check_observability(pts, None)
    assert df.last_observability_ratio < 0.035


@pytest.mark.parametrize("spacing", [0.3, 0.5, 1.0])
@pytest.mark.parametrize("kind", ["open_oblique", "short_solid_wall", "hollow_tube", "partial_arc_150", "oblique_plane_slab"])
def test_p2v_blocks_all_cylinders_and_large_planes_zero_false_negatives(spacing: float, kind: str):
    rng = np.random.default_rng(int(spacing * 100) + len(kind))
    r_cyl = 8.0
    half = 16.0 + 4.0 * spacing
    xs = np.arange(-half, half + 0.5 * spacing, spacing)
    zz, yy, xx = np.meshgrid(xs, xs, xs, indexing="ij")
    grid_pts = np.stack([xx, yy, zz], axis=-1)

    if kind == "oblique_plane_slab":
        r_ob = Rotation.from_euler("xyz", [23.0, -19.0, 41.0], degrees=True).as_matrix()
        loc = grid_pts @ r_ob
        raw = (loc[..., 2] <= 0.0).astype(np.float64) * 1000.0
        vol = gaussian_filter(raw, 1.0)
        pts_loc = np.column_stack([
            rng.uniform(-10.0, 10.0, 600),
            rng.uniform(-10.0, 10.0, 600),
            rng.uniform(-0.75, 0.75, 600),
        ])
        pts = pts_loc @ r_ob.T
    else:
        r_ob = (
            Rotation.from_euler("xyz", [37.0, -28.0, 51.0], degrees=True).as_matrix()
            if kind in ("open_oblique", "partial_arc_150")
            else np.eye(3)
        )
        loc = grid_pts @ r_ob
        rad_xy = np.hypot(loc[..., 0], loc[..., 1])
        if kind == "short_solid_wall":
            inside = (rad_xy <= r_cyl) & (np.abs(loc[..., 2]) <= 6.0)
        elif kind == "hollow_tube":
            inside = (rad_xy <= r_cyl) & (rad_xy >= r_cyl - 2.5) & (np.abs(loc[..., 2]) <= 8.0)
        else:
            inside = rad_xy <= r_cyl
        vol = gaussian_filter(inside.astype(np.float64) * 1000.0, 1.0)

        if kind == "partial_arc_150":
            ang = rng.uniform(math.radians(-75.0), math.radians(75.0), 700)
        else:
            ang = rng.uniform(-math.pi, math.pi, 700)
        z_s = rng.uniform(-4.5, 4.5, 700)
        pts_loc = np.column_stack([r_cyl * np.cos(ang), r_cyl * np.sin(ang), z_s])
        pts = pts_loc @ r_ob.T

    aff = np.diag([spacing, spacing, spacing, 1.0])
    aff[:3, 3] = [float(xs[0]), float(xs[0]), float(xs[0])]
    df = reg_p2v._DistanceField(vol, 500.0, aff[:3, 3], aff[:3, :3])
    with pytest.raises(reg.RegistrationError, match="Unobservable|Insufficient"):
        df.check_observability(pts, None)
    assert getattr(df, "last_observability_ratio", 0.0) < 0.05


# ===========================================================================
# 3. bite_bsr_observed.json, external MRML Bite/Scanbody & ReviewGraph safety
# ===========================================================================

def test_load_bite_preset_valid_and_fail_closed_on_missing_or_corrupted_fields(tmp_path: Path):
    bp = step.load_bite_preset()
    assert bp.preset_source == "bsr_observed"
    assert bp.requires_doctor_confirmation is True
    assert bp.bsr_observations["buccal_bite"]["icp_class"] == "CPlanePlaneICP"
    assert bp.bsr_observations["buccal_bite"]["max_icp_iterations"] == 200
    assert bp.bsr_observations["scanbody"]["sac_max_iterations"] == 125000
    assert bp.bsr_observations["scanbody"]["shot_min_neighbors"] == 5

    raw_text = (REPO_ROOT / "config" / "presets" / "bite_bsr_observed.json").read_text(encoding="utf-8")
    raw_obj = json.loads(raw_text)

    def _write_bad(obj: object, name: str) -> Path:
        p = tmp_path / name
        p.write_text(json.dumps(obj), encoding="utf-8")
        return p

    # Missing fields, wrong preset_source, integer 1 instead of True, bool in numeric field, duplicate JSON key
    m1 = deepcopy(raw_obj)
    m1["preset_source"] = "custom"
    m2 = deepcopy(raw_obj)
    m2["requires_doctor_confirmation"] = 1
    m3 = deepcopy(raw_obj)
    del m3["ivn_parameters"]["bite_config"]["max_interpenetration_mm"]
    m4 = deepcopy(raw_obj)
    del m4["bsr_observations"]["scanbody"]["sac_edge_similarity"]
    m5 = deepcopy(raw_obj)
    m5["ivn_parameters"]["scanbody"]["descriptor_radius"] = True
    m6 = deepcopy(raw_obj)
    m6["ivn_parameters"]["scanbody"]["descriptor_radius"] = 2.0  # > sqrt(2)

    for idx, bad_obj in enumerate((m1, m2, m3, m4, m5, m6)):
        with pytest.raises(reg.RegistrationError):
            step.load_bite_preset(_write_bad(bad_obj, f"bad_{idx}.json"))

    dup_path = tmp_path / "dup.json"
    dup_path.write_text(raw_text.replace("{", '{"preset_source": "bsr_observed", ', 1), encoding="utf-8")
    with pytest.raises(reg.RegistrationError):
        step.load_bite_preset(dup_path)


@pytest.mark.parametrize("pathway", ["maxilla", "mandible"])
def test_external_bite_and_scanbody_qc_recover_cbct_lps_poses_both_pathways(pathway: str):
    preset = step.load_registration_preset()
    bite_preset = step.load_bite_preset()
    ph = make_clean_bite_phantom(seed=13)

    # Apply a non-trivial rigid world transform so primary IOS starts in its own local frame, NOT identity CBCT_LPS!
    t_world = _rigid_pose((24.0, -17.0, 52.0), (14.0, -22.0, 31.0))
    t_prim_local = _rigid_pose((-12.0, 19.0, -33.0), (-8.0, 11.0, -5.0))
    inv_prim_local = frames.inverse_rigid(t_prim_local)

    upper_cbct_v = frames.apply(t_world, ph["upper_cbct_vertices"])
    upper_f = ph["upper_cbct_faces"]
    lower_ios_v = ph["lower_ios_vertices"]
    lower_f = ph["lower_ios_faces"]
    bite_ios_v = ph["bite_ios_vertices"]
    bite_f = ph["bite_ios_faces"]

    # Ground-truth lower->CBCT in the t_world-shifted CBCT_LPS frame:
    gt_lower_to_cbct = t_world @ ph["gt_T_lower_to_cbct"]
    gt_bite_to_cbct = t_world @ ph["gt_T_bite_to_cbct"]

    if pathway == "maxilla":
        prim_v = frames.apply(inv_prim_local, upper_cbct_v)
        pose_prim_to_cbct = t_prim_local
        bundle = SimpleNamespace(
            pathway="maxilla",
            meshes=[SimpleNamespace(name="Maxilla_IOS", vertices_lps=prim_v, faces=upper_f)],
            meta={},
        )
        qc = step.external_bite_scan_qc(
            bundle, 0,
            reference_mesh=(lower_ios_v, lower_f),
            bite_mesh=(bite_ios_v, bite_f),
            scanbody=False,
            pose=pose_prim_to_cbct,
            preset=preset,
            bite_preset=bite_preset,
        )
        assert qc.status == "ESTIMATED" and qc.requires_doctor_confirmation is True, qc.reason
        assert qc.review_status == "draft_ai" and qc.preset_source == "bsr_observed"
        eval_low = frames.apply(qc.antagonist_transform_lps, ph["eval_points_lower_ios"])
        np.testing.assert_allclose(eval_low, frames.apply(t_world, ph["eval_points_lower_cbct"]), atol=1e-5)
    else:
        # Mandible case: primary is LOWER arch (with known pose_prim_to_cbct = gt_lower_to_cbct),
        # external antagonist is UPPER arch in its own local frame!
        upper_local_v = frames.apply(inv_prim_local, upper_cbct_v)
        gt_upper_to_cbct = t_prim_local
        bundle = SimpleNamespace(
            pathway="mandible",
            meshes=[SimpleNamespace(name="Mandible_IOS", vertices_lps=lower_ios_v, faces=lower_f)],
            meta={},
        )
        qc = step.external_bite_scan_qc(
            bundle, 0,
            reference_mesh=(upper_local_v, upper_f),
            bite_mesh=(bite_ios_v, bite_f),
            scanbody=False,
            pose=gt_lower_to_cbct,
            preset=preset,
            bite_preset=bite_preset,
        )
        assert qc.status == "ESTIMATED" and qc.requires_doctor_confirmation is True, qc.reason
        eval_up = frames.apply(qc.antagonist_transform_lps, frames.apply(inv_prim_local, upper_cbct_v[:30]))
        np.testing.assert_allclose(eval_up, upper_cbct_v[:30], atol=1e-5)

    eval_bt = frames.apply(qc.bite_transform_lps, ph["eval_points_bite_ios"])
    np.testing.assert_allclose(eval_bt, frames.apply(gt_bite_to_cbct, ph["eval_points_bite_ios"]), atol=1e-5)
    del gt_lower_to_cbct

    # Adversarial buccal bite (upper_only_bite) must return BLOCKED fail-closed
    adv = make_adversarial_bite_phantom("upper_only_bite", seed=13)
    qc_bad = step.external_bite_scan_qc(
        SimpleNamespace(
            pathway="maxilla",
            meshes=[SimpleNamespace(name="Maxilla_IOS", vertices_lps=adv["upper_cbct_vertices"], faces=adv["upper_cbct_faces"])],
            meta={},
        ),
        0,
        reference_mesh=(adv["lower_ios_vertices"], adv["lower_ios_faces"]),
        bite_mesh=(adv["bite_ios_vertices"], adv["bite_ios_faces"]),
        scanbody=False,
        pose=np.eye(4),
        preset=preset,
        bite_preset=bite_preset,
    )
    assert qc_bad.status == "BLOCKED"

    # External scanbody QC without meta.scanbody (intrinsic compute_shot352!)
    sb_v, sb_f = _make_scanbody_mesh(3, asymmetric=True)
    t_ios_to_cbct = _rigid_pose((19.0, -27.0, 64.0), (12.0, -15.0, 28.0))
    t_sb_to_ios = _rigid_pose((-41.0, 33.0, -112.0), (-25.0, 18.0, -9.0))
    ios_target_v = frames.apply(t_sb_to_ios, sb_v)
    sb_bundle = SimpleNamespace(
        pathway=pathway,
        meshes=[SimpleNamespace(name="IOS_With_Scanbody", vertices_lps=ios_target_v, faces=sb_f)],
        meta={},  # ZERO meta["scanbody"]!
    )
    qc_sb = step.external_bite_scan_qc(
        sb_bundle, 0,
        reference_mesh=(sb_v, sb_f),
        scanbody=True,
        pose=t_ios_to_cbct,
        preset=preset,
        bite_preset=bite_preset,
    )
    assert qc_sb.status == "ESTIMATED" and qc_sb.scanbody_rms_mm is not None
    gt_sb_to_cbct = t_ios_to_cbct @ t_sb_to_ios
    sb_err = float(np.sqrt(np.mean(np.sum((frames.apply(qc_sb.scanbody_transform_lps, sb_v) - frames.apply(gt_sb_to_cbct, sb_v)) ** 2, axis=1))))
    assert sb_err < 0.05


def test_reg_panel_mrml_external_selection_preview_dispose_and_immutable_review_graph(monkeypatch):
    """Exercise RegistrationPanel UI + MRML preview lifecycle + ReviewGraph immutability without Slicer GUI."""
    class _Signal:
        def __init__(self) -> None:
            self._cbs = []

        def connect(self, cb) -> None:
            self._cbs.append(cb)

        def emit(self, *args) -> None:
            for cb in list(self._cbs):
                cb(*args)

    class _Widget:
        def __init__(self, *_a, **_kw) -> None:
            self.destroyed = _Signal()
            self.clicked = _Signal()
            self.toggled = _Signal()
            self.valueChanged = _Signal()
            self.currentIndexChanged = _Signal()
            self.text = ""
            self.collapsed = False
            self.checked = False
            self.value = 0
            self.minimum = -1000.0
            self.maximum = 1000.0
            self.currentIndex = 0
            self._items: list[str] = []
            self._enabled = True
            self._visible = True
            self._blocked = False

        def setText(self, t: str) -> None:
            self.text = str(t)

        def setWordWrap(self, _w: bool) -> None:
            pass

        def setToolTip(self, _t: str) -> None:
            pass

        def setEnabled(self, e: bool) -> None:
            self._enabled = bool(e)

        def setVisible(self, v: bool) -> None:
            self._visible = bool(v)

        def blockSignals(self, b: bool) -> bool:
            prev = self._blocked
            self._blocked = bool(b)
            return prev

        def clear(self) -> None:
            self._items.clear()
            self.currentIndex = 0

        def addItem(self, s: str) -> None:
            self._items.append(str(s))

        def addItems(self, items) -> None:
            self._items.extend(str(x) for x in items)

        def setCurrentIndex(self, idx: int) -> None:
            self.currentIndex = int(idx)
            if not self._blocked:
                self.currentIndexChanged.emit(self.currentIndex)

        def setRange(self, lo: float, hi: float) -> None:
            self.minimum, self.maximum = float(lo), float(hi)

        def setSpecialValueText(self, _s: str) -> None:
            pass

        def setValue(self, val: float) -> None:
            self.value = val
            if not self._blocked:
                self.valueChanged.emit(val)

        def setDecimals(self, _d: int) -> None:
            pass

        def setSingleStep(self, _s: float) -> None:
            pass

        def setKeyboardTracking(self, _k: bool) -> None:
            pass

        def setChecked(self, c: bool) -> None:
            self.checked = bool(c)

        def addRow(self, *_a) -> None:
            pass

        def setRowWrapPolicy(self, _p: int) -> None:
            pass

        def addWidget(self, *_a) -> None:
            pass

        def addLayout(self, *_a) -> None:
            pass

    class _FakeNode:
        ModifiedEvent = 33
        PointModifiedEvent = 41
        PointAddedEvent = 42
        PointRemovedEvent = 43

        def __init__(self, cls_name: str, name: str, scene: Any) -> None:
            self._cls = cls_name
            self._name = name
            self._scene = scene
            self._id = f"{cls_name}_{id(self)}"
            self._attrs: dict[str, str] = {}
            self._parent_tf_id: str | None = None
            self._observers: dict[int, tuple[int, Any]] = {}
            self._next_tag = 1
            self._poly = None
            self._display: _FakeNode | None = None
            self.save_with_scene = True
            self.mat_ras = np.eye(4)

        def GetID(self) -> str:
            return self._id

        def GetName(self) -> str:
            return self._name

        def SetName(self, nm: str) -> None:
            self._name = str(nm)

        def GetScene(self) -> Any:
            return self._scene

        def SetSaveWithScene(self, flag: bool) -> None:
            self.save_with_scene = bool(flag)

        def SetAttribute(self, k: str, v: str) -> None:
            self._attrs[str(k)] = str(v)

        def GetAttribute(self, k: str) -> str | None:
            return self._attrs.get(str(k))

        def GetParentTransformNode(self) -> Any:
            if self._parent_tf_id is None or self._scene is None:
                return None
            return self._scene.nodes_by_id.get(self._parent_tf_id)

        def SetAndObserveTransformNodeID(self, tf_id: str | None) -> None:
            self._parent_tf_id = tf_id

        def CreateDefaultDisplayNodes(self) -> None:
            if self._display is None and self._scene is not None:
                self._display = self._scene.AddNewNodeByClass("vtkMRMLDisplayNode", f"{self._name}_disp")

        def GetDisplayNode(self) -> Any:
            return self._display

        def SetLocked(self, _l: bool) -> None:
            pass

        def SetVisibility(self, _v: int) -> None:
            pass

        def SetColor(self, *_rgb: float) -> None:
            pass

        def SetOpacity(self, _op: float) -> None:
            pass

        def SetControlPointLabelFormat(self, _fmt: str) -> None:
            pass

        def GetNumberOfControlPoints(self) -> int:
            return 0

        def SetMatrixTransformToParent(self, vtk_mat: Any) -> None:
            self.mat_ras = np.asarray(vtk_mat, dtype=np.float64)

        def GetPolyData(self) -> Any:
            return self._poly

        def AddObserver(self, ev: int, cb: Any) -> int:
            tag = self._next_tag
            self._next_tag += 1
            self._observers[tag] = (ev, cb)
            return tag

        def RemoveObserver(self, tag: int) -> None:
            self._observers.pop(tag, None)

        def fire(self, ev: int) -> None:
            for e_id, cb in list(self._observers.values()):
                if e_id == ev:
                    cb(self, ev)

    class _FakeScene:
        StartCloseEvent = 99

        def __init__(self) -> None:
            self.nodes_by_id: dict[str, _FakeNode] = {}
            self.observers: dict[int, Any] = {}
            self._next_tag = 1

        def AddNewNodeByClass(self, cls_name: str, name: str = "") -> _FakeNode:
            n = _FakeNode(cls_name, name, self)
            self.nodes_by_id[n.GetID()] = n
            return n

        def RemoveNode(self, node: _FakeNode) -> None:
            if node.GetID() in self.nodes_by_id:
                del self.nodes_by_id[node.GetID()]
                node._scene = None

        def AddObserver(self, _ev: int, cb: Any) -> int:
            t = self._next_tag
            self._next_tag += 1
            self.observers[t] = cb
            return t

        def RemoveObserver(self, tag: int) -> None:
            self.observers.pop(tag, None)

    class _FakeMRMLCombo(_Widget):
        def __init__(self) -> None:
            super().__init__()
            self.nodeTypes = []
            self.noneEnabled = True
            self.addEnabled = False
            self.removeEnabled = False
            self.selectNodeUponCreation = False
            self.scene = None
            self._current = None
            self._node_cbs = []

        def setMRMLScene(self, sc: Any) -> None:
            self.scene = sc

        def connect(self, _sig: str, cb: Any) -> None:
            self._node_cbs.append(cb)

        def currentNode(self) -> Any:
            return self._current

        def setCurrentNode(self, node: Any) -> None:
            self._current = node
            if not self._blocked:
                for cb in list(self._node_cbs):
                    cb(node)

    scene = _FakeScene()
    qt_mock = SimpleNamespace(
        QGroupBox=_Widget, QVBoxLayout=_Widget, QFormLayout=SimpleNamespace(WrapAllRows=2, __call__=_Widget),
        QComboBox=_Widget, QSpinBox=_Widget, QGridLayout=_Widget, QPushButton=_Widget, QLabel=_Widget,
        QDoubleSpinBox=_Widget, QCheckBox=_Widget, QTimer=_Widget,
    )
    # QFormLayout needs to be callable AND expose WrapAllRows
    class _QFormLayout(_Widget):
        WrapAllRows = 2
    qt_mock.QFormLayout = _QFormLayout
    ctk_mock = SimpleNamespace(ctkCollapsibleButton=_Widget)
    slicer_mock = SimpleNamespace(
        mrmlScene=scene,
        qMRMLNodeComboBox=_FakeMRMLCombo,
        app=SimpleNamespace(processEvents=lambda: None),
    )

    monkeypatch.setitem(sys.modules, "qt", qt_mock)
    monkeypatch.setitem(sys.modules, "ctk", ctk_mock)
    monkeypatch.setitem(sys.modules, "slicer", slicer_mock)
    monkeypatch.setattr(
        step,
        "_polydata_to_ras_mesh",
        lambda poly, _role: (poly["v_ras"], poly["faces"]) if isinstance(poly, dict) else (_ for _ in ()).throw(reg.RegistrationError("rỗng")),
    )
    monkeypatch.setattr(
        mrml,
        "set_linear_transform_from_lps",
        lambda tf_node, m_lps: tf_node.SetMatrixTransformToParent(mrml.transform_lps_to_ras(m_lps)),
    )
    monkeypatch.setattr(
        mrml,
        "model_node_from_mesh_lps",
        lambda v_lps, f_arr, *, name, color_rgb=(0.8, 0.8, 0.8), opacity=1.0: (
            lambda nd: (nd.CreateDefaultDisplayNodes(), nd)[1]
        )(scene.AddNewNodeByClass("vtkMRMLModelNode", name)),
    )

    ph = make_clean_bite_phantom(seed=13)
    t_pose = _rigid_pose((15.0, -10.0, 35.0), (5.0, -7.0, 9.0))
    inv_pose = frames.inverse_rigid(t_pose)
    prim_v_local = frames.apply(inv_pose, ph["upper_cbct_vertices"])

    bundle = SimpleNamespace(
        case_id="SYNTH_V270",
        pathway="maxilla",
        site_fdi=16,
        is_real=True,
        data_kind=REAL_DATA_KIND,
        meshes=[SimpleNamespace(name="Upper_Primary", vertices_lps=prim_v_local, faces=ph["upper_cbct_faces"])],
        volume_data=np.zeros((8, 8, 8), dtype=np.float32),
        volume_affine_lps=np.eye(4),
        masks={},
        meta={},
    )

    session = ShellSession(workflow_mode="demo")
    session.load_demo_bundle(bundle)
    session.current_step = 4
    vol_node = scene.AddNewNodeByClass("vtkMRMLScalarVolumeNode", "CBCT")
    ios_node = scene.AddNewNodeByClass("vtkMRMLModelNode", "Upper_Primary")
    session.demo_scene = SimpleNamespace(volume_node=vol_node, mesh_nodes=[ios_node])

    panel = RegistrationPanel(session, lambda: "BS. Trần Minh", lambda: None)
    panel.refresh()
    panel._select_mesh_impl(1, actor="BS. Trần Minh")
    panel._base_pose = panel._preview_pose = t_pose.copy()

    # Import two external MRML meshes (stored in Slicer RAS -> must convert cleanly via ivn.frames!)
    ext_low_node = scene.AddNewNodeByClass("vtkMRMLModelNode", "Imported_Lower_STL")
    ext_low_node._poly = {"v_ras": frames.lps_to_ras_points(ph["lower_ios_vertices"]), "faces": ph["lower_ios_faces"]}
    ext_bite_node = scene.AddNewNodeByClass("vtkMRMLModelNode", "Imported_BuccalBite_STL")
    ext_bite_node._poly = {"v_ras": frames.lps_to_ras_points(ph["bite_ios_vertices"]), "faces": ph["bite_ios_faces"]}

    # Verify RAS != LPS on asymmetric coordinates and exact round-trip via extract_mrml_mesh_lps
    extracted_low_v, _ = step.extract_mrml_mesh_lps(ext_low_node)
    np.testing.assert_allclose(extracted_low_v, ph["lower_ios_vertices"], atol=1e-12)
    assert not np.allclose(ext_low_node._poly["v_ras"][:, :2], extracted_low_v[:, :2])

    graph_before = deepcopy(vars(session.gate.graph))
    qc_before = session.registration_qc
    pose_before = panel._preview_pose.copy()

    # Duplicate external MRML node must be rejected fail-closed without mutating ReviewGraph
    panel.set_external_reference_node(ext_low_node)
    panel.set_external_bite_node(ext_low_node)
    panel._check_bite()
    assert panel.last_bite_qc.status == "BLOCKED"
    assert vars(session.gate.graph) == graph_before

    # Valid external MRML antagonist + bite -> ESTIMATED / draft + 3D preview nodes + ReviewGraph unchanged!
    panel.set_external_bite_node(ext_bite_node)
    panel._check_bite()
    assert panel.last_bite_qc.status == "ESTIMATED", panel.last_bite_qc.reason
    assert "ESTIMATED / draft" in panel._bite_status.text
    assert len(panel._bite_preview_nodes) == 4  # 2 preview models + 2 preview transforms
    for pnode in panel._bite_preview_nodes:
        assert pnode.GetAttribute("ImplantVN.Status") == "ESTIMATED"
        assert pnode.GetAttribute("ImplantVN.Draft") == "draft_ai"
        assert pnode.GetAttribute("ImplantVN.BitePreview") == "1"
        assert pnode.save_with_scene is False

    # ReviewGraph, registration_qc, and primary _preview_pose MUST remain 100% untouched!
    assert vars(session.gate.graph) == graph_before
    assert session.registration_qc is qc_before
    np.testing.assert_array_equal(panel._preview_pose, pose_before)

    # Reject selecting a preview node itself as input!
    preview_model = panel._bite_preview_nodes[0]
    with pytest.raises(reg.RegistrationError):
        step.extract_mrml_mesh_lps(preview_model)

    # Modifying external MRML node fires observer -> drops stale preview nodes & resets last_bite_qc!
    assert len(ext_low_node._observers) >= 1
    ext_low_node.fire(ext_low_node.ModifiedEvent)
    assert panel.last_bite_qc is None
    assert len(panel._bite_preview_nodes) == 0

    # Re-run preview, then test dispose() removes all preview nodes, markups, transforms & observers cleanly!
    panel._check_bite()
    assert panel.last_bite_qc.status == "ESTIMATED" and len(panel._bite_preview_nodes) == 4
    panel.dispose()
    assert len(panel._bite_preview_nodes) == 0
    assert len(ext_low_node._observers) == 0
    assert len(ext_bite_node._observers) == 0
    assert len(scene.observers) == 0
    # Original user-loaded nodes (vol_node, ios_node, ext_low_node, ext_bite_node) remain intact in scene!
    assert set(scene.nodes_by_id.values()) == {vol_node, ios_node, ext_low_node, ext_bite_node}
    assert panel._ext_reference_node.scene is None and panel._ext_bite_node.scene is None


# ===========================================================================
# 4. AUDIT-V270 R2 regressions: P1-1, P1-2, P1-3, P2-1, P2-2, P2-3
# ===========================================================================

def test_audit_v270_p1_1_and_p2_2_capped_cylinders_3axis_aniso_spheres_and_0p8mm_se3():
    """P1-1 + P2-2: 0 FN on capped cylinders (0.3..1.2 mm, R=6..25, H=8..16, blur/sharp + full P2V),
    3-axis anisotropic spheres (0.2, 0.6, 1.2) mm, and <1e-12 SE(3) drift at sp=0.8 mm."""
    rng = np.random.default_rng(2701)
    for sp in (0.3, 0.5, 0.8, 1.0, 1.2):
        for r, h in ((6.0, 8.0), (10.0, 12.0), (20.0, 12.0), (20.0, 16.0), (25.0, 12.0)):
            hz = 0.5 * h
            xs = np.arange(-(r + 6.0 * sp), (r + 6.5 * sp), sp)
            zs = np.arange(-(hz + 6.0 * sp), (hz + 6.5 * sp), sp)
            zz, yy, xx = np.meshgrid(zs, xs, xs, indexing="ij")
            raw = ((xx * xx + yy * yy <= r * r) & (np.abs(zz) <= hz)).astype(np.float64) * 1000.0
            aff = np.diag([sp, sp, sp, 1.0])
            aff[:3, 3] = [float(xs[0]), float(xs[0]), float(zs[0])]
            th = rng.uniform(-math.pi, math.pi, 900)
            zw = rng.uniform(-hz, hz, 900)
            pw = np.column_stack([r * np.cos(th), r * np.sin(th), zw])
            rc = r * np.sqrt(rng.uniform(0.0, 1.0, 120))
            tc = rng.uniform(-math.pi, math.pi, 120)
            pts = np.vstack([
                pw,
                np.column_stack([rc * np.cos(tc), rc * np.sin(tc), np.full(120, hz)]),
                np.column_stack([rc * np.cos(tc), rc * np.sin(tc), np.full(120, -hz)]),
            ])
            for bl in (True, False):
                vol = gaussian_filter(raw, 1.0) if bl else raw
                df = reg_p2v._DistanceField(vol, 500.0, aff[:3, 3], aff[:3, :3])
                with pytest.raises(reg.RegistrationError, match="Unobservable"):
                    df.check_observability(pts, None)
                assert df.last_observability_ratio < 0.08, (sp, r, h, bl, df.last_observability_ratio)

    # Full register_points_to_volume from an unobservable 35 deg axial rotation MUST fail closed 100%
    angs = np.linspace(-math.pi, math.pi, 72, endpoint=False)
    for sp, r, h, bl in (
        (1.0, 25.0, 12.0, True),
        (1.0, 25.0, 12.0, False),
        (1.0, 20.0, 12.0, False),
        (1.0, 20.0, 16.0, False),
        (1.2, 6.0, 8.0, False),
        (1.2, 10.0, 12.0, False),
    ):
        hz = 0.5 * h
        nx = int(math.ceil(2.0 * (r + 8.0 * sp) / sp))
        nz = int(math.ceil(2.0 * (hz + 8.0 * sp) / sp))
        ox, oz = -0.5 * (nx - 1) * sp, -0.5 * (nz - 1) * sp
        xs, zs = ox + np.arange(nx) * sp, oz + np.arange(nz) * sp
        zz, yy, xx = np.meshgrid(zs, xs, xs, indexing="ij")
        raw = ((xx * xx + yy * yy <= r * r) & (np.abs(zz) <= hz)).astype(np.float64) * 1000.0
        vol = gaussian_filter(raw, 1.0) if bl else raw
        aff = np.diag([sp, sp, sp, 1.0])
        aff[:3, 3] = [ox, ox, oz]
        wall = np.vstack([
            np.column_stack([r * np.cos(angs), r * np.sin(angs), np.full(72, z)])
            for z in np.linspace(-hz, hz, 15)
        ])
        caps = [
            np.column_stack([rf * r * np.cos(angs[::3]), rf * r * np.sin(angs[::3]), np.full(24, sgn * hz)])
            for sgn in (-1.0, 1.0)
            for rf in (0.35, 0.70, 0.96)
        ]
        pts = np.vstack([wall, *caps])
        init = np.eye(4)
        init[:3, :3] = Rotation.from_rotvec(np.radians([1.0, -1.0, 35.0])).as_matrix()
        init[:3, 3] = [0.3, -0.25, 0.2]
        with pytest.raises(reg.RegistrationError):
            reg_p2v.register_points_to_volume(pts, vol, aff, init, iso_value=500.0)

    # P2-2 part B: 3-axis anisotropic spheres (0.2, 0.6, 1.2) mm, R=4..6 mm, blur=True/False
    sx, sy, sz = (0.2, 0.6, 1.2)
    for r in (4.0, 5.0, 6.0):
        xs = np.arange(-(r + 6.0 * sx), r + 6.5 * sx, sx)
        ys = np.arange(-(r + 6.0 * sy), r + 6.5 * sy, sy)
        zs = np.arange(-(r + 6.0 * sz), r + 6.5 * sz, sz)
        zz, yy, xx = np.meshgrid(zs, ys, xs, indexing="ij")
        raw = ((xx * xx + yy * yy + zz * zz) <= r * r).astype(np.float64) * 1000.0
        aff = np.diag([sx, sy, sz, 1.0])
        aff[:3, 3] = [float(xs[0]), float(ys[0]), float(zs[0])]
        u = rng.normal(size=(900, 3))
        pts = r * (u / np.linalg.norm(u, axis=1, keepdims=True))
        for bl in (True, False):
            vol = gaussian_filter(raw, 1.0) if bl else raw
            df = reg_p2v._DistanceField(vol, 500.0, aff[:3, 3], aff[:3, :3])
            with pytest.raises(reg.RegistrationError, match="Unobservable"):
                df.check_observability(pts, None)
            assert df.last_observability_ratio < 0.03

    # P2-2 part A: sp = 0.8 mm (and exact half-integer truncate*sigma+0.5 boundary sp = 8.5*2.0/21.5) SE(3) < 1e-12
    for sp_test in (0.8, (8.5 * 2.0) / 21.5):
        v_sp, a_sp, p_sp = _build_narrow_3tooth_segment(sp_test)
        df0 = reg_p2v._DistanceField(v_sp, 500.0, a_sp[:3, 3], a_sp[:3, :3])
        df0.check_observability(p_sp, None)
        obs0 = df0.last_observability_ratio
        assert obs0 > 0.14
        max_delta = 0.0
        for k in range(12):
            rw = Rotation.random(random_state=np.random.default_rng(800 + k)).as_matrix()
            tw = np.array([600.0, -500.0, 624.5])
            wp = np.eye(4)
            wp[:3, :3] = rw
            wp[:3, 3] = tw
            aw = wp @ a_sp
            dfw = reg_p2v._DistanceField(v_sp, 500.0, aw[:3, 3], aw[:3, :3])
            dfw.check_observability(frames.apply(wp, p_sp), None)
            max_delta = max(max_delta, abs(dfw.last_observability_ratio - obs0))
        assert max_delta < 1e-12, (sp_test, max_delta)


@pytest.mark.parametrize("with_normals", [True, False])
def test_audit_v270_p1_2_flat_bevel_scanbody_so3_and_se3_1000mm_invariance(with_normals: bool):
    """P1-2: Coplanar flat bevel x=1.7, r=1.2 mm keeps identical finite mask & <1e-11 drift under SO(3) & SE(3) 1000mm."""
    ys = np.linspace(-1.4, 1.4, 7)
    zs = np.linspace(2.0, 7.5, 7)
    gy, gz = np.meshgrid(ys, zs, indexing="ij")
    bevel_pts = np.column_stack([np.full(49, 1.7), gy.ravel(), gz.ravel()])
    angs = np.linspace(0.68, 2.0 * math.pi - 0.68, 24)
    body = [
        [(2.6 - 0.08 * z) * math.cos(a), (2.6 - 0.08 * z) * (1.0 + 0.16 * math.sin(a)) * math.sin(a), z]
        for z in np.linspace(0.0, 9.0, 12)
        for a in angs
        if (2.6 - 0.08 * z) * math.cos(a) < 1.65
    ]
    v_sb = np.vstack([bevel_pts, np.asarray(body, dtype=np.float64)])
    n_sb = np.zeros_like(v_sb)
    n_sb[:49, 0] = 1.0
    n_sb[49:, :2] = v_sb[49:, :2]
    n_sb[49:] /= np.linalg.norm(n_sb[49:], axis=1, keepdims=True)
    kp_bevel = np.arange(49, dtype=np.int64)

    n_base = n_sb if with_normals else None
    s0 = reg_auto.compute_shot352(v_sb, n_base, support_radius_mm=1.2, keypoint_indices=kp_bevel)
    mask0 = np.isfinite(s0).all(axis=1)
    # Interior flat bevel keypoints are strictly planar (NaN), while rim bevel keypoints see curved body (finite)
    assert 0 < int(mask0.sum()) < 49

    for k in range(8):
        rm = Rotation.random(random_state=np.random.default_rng(1700 + k)).as_matrix()
        for t_scale in (0.0, 1.0):
            tv = np.array([600.0, -500.0, 624.5], dtype=np.float64) * t_scale
            vt = v_sb @ rm.T + tv
            nt = (n_sb @ rm.T) if with_normals else None
            st = reg_auto.compute_shot352(vt, nt, support_radius_mm=1.2, keypoint_indices=kp_bevel)
            mask_t = np.isfinite(st).all(axis=1)
            np.testing.assert_array_equal(mask_t, mask0)
            np.testing.assert_allclose(st[mask0, :352], s0[mask0, :352], atol=1e-11, rtol=0.0)
            lrf_exp = s0[mask0, 352:].reshape(-1, 3, 3) @ rm.T
            np.testing.assert_allclose(st[mask0, 352:].reshape(-1, 3, 3), lrf_exp, atol=1e-11, rtol=0.0)


def test_audit_v270_p1_3_deg01_and_deg12_so3_12_rotations_zero_sign_flips():
    """P1-3: deg01 & deg12 degenerate-eigenvalue neighborhoods never accept raw eigh sign across 12 SO(3) rotations."""
    pts2 = np.random.default_rng(703).normal(size=(18, 2))
    pts2[0] += [2.2, 0.4]
    pts2 = pts2 * (0.75 * 5.0 / np.linalg.norm(pts2, axis=1).max())
    for _ in range(15):
        d = np.linalg.norm(pts2, axis=1)
        w = 5.0 - d
        ew, ev = np.linalg.eigh((pts2 * w[:, None]).T @ pts2 / np.sum(w))
        pts2 = pts2 @ ev @ np.diag(1.0 / np.sqrt(ew)) @ ev.T * 1.4

    # 1. Planar asymmetric 2D deg01 (eig2 == eig1, eig0 == 0): fail-closed NaN 12/12 (AutoRegError if solo)
    v_deg01_planar = np.vstack([
        [[0.0, 0.0, 0.0]],
        np.column_stack([pts2, np.zeros(len(pts2))]),
        [[0.5, -0.3, 9.0]],
        [[-0.4, 0.7, 9.2]],
        [[0.8, 0.6, 8.8]],
        [[0.1, -0.8, 9.5]],
        [[-0.2, -0.1, 8.6]],
    ])
    n_deg01_planar = np.tile([0.0, 0.0, 1.0], (len(v_deg01_planar), 1))
    tv = np.array([600.0, -500.0, 624.5], dtype=np.float64)
    for k in range(12):
        rm = Rotation.random(random_state=np.random.default_rng(100 + k)).as_matrix()
        with pytest.raises(reg_auto.AutoRegError):
            reg_auto.compute_shot352(v_deg01_planar @ rm.T + tv, n_deg01_planar @ rm.T, support_radius_mm=5.0, keypoint_indices=[0])
        out_pair = reg_auto.compute_shot352(
            v_deg01_planar @ rm.T + tv,
            n_deg01_planar @ rm.T,
            support_radius_mm=5.0,
            keypoint_indices=[0, len(v_deg01_planar) - 1],
        )
        assert np.isnan(out_pair[0]).all() and np.isfinite(out_pair[1]).all()

    # 2. Non-planar 3D deg01 (z <-> -z symmetric, eig2 == eig1 > eig0 > 0, chiral 2D) -> 12/12 finite, 0 sign flips
    p3_pos = np.column_stack([pts2 * 0.85, np.full(len(pts2), 0.45)])
    p3_neg = np.column_stack([pts2 * 0.85, np.full(len(pts2), -0.45)])
    for _ in range(15):
        both = np.vstack([p3_pos, p3_neg])
        d = np.linalg.norm(both, axis=1)
        w = 5.0 - d
        ew, ev = np.linalg.eigh((both[:, :2] * w[:, None]).T @ both[:, :2] / np.sum(w))
        xy_new = p3_pos[:, :2] @ ev @ np.diag(1.0 / np.sqrt(ew)) @ ev.T * 1.25
        p3_pos[:, :2] = xy_new
        p3_neg[:, :2] = xy_new
    v_deg01_3d = np.vstack([[[0.0, 0.0, 0.0]], p3_pos, p3_neg])
    n_deg01_3d = np.tile([0.0, 0.0, 1.0], (len(v_deg01_3d), 1))

    # 3. deg12 (x <-> -x symmetric, eig1 == eig0, chiral y-z) -> 12/12 finite, 0 sign flips
    yz = pts2.copy() * 0.7
    xs_pos = np.linspace(1.6, 2.4, len(yz))
    half_pos = np.column_stack([xs_pos, yz])
    half_neg = np.column_stack([-xs_pos, yz])
    for _ in range(15):
        both = np.vstack([half_pos, half_neg])
        d = np.linalg.norm(both, axis=1)
        w = 6.0 - d
        ew, ev = np.linalg.eigh((both[:, 1:] * w[:, None]).T @ both[:, 1:] / np.sum(w))
        yz_new = half_pos[:, 1:] @ ev @ np.diag(1.0 / np.sqrt(ew)) @ ev.T * 0.85
        half_pos[:, 1:] = yz_new
        half_neg[:, 1:] = yz_new
    v_deg12 = np.vstack([[[0.0, 0.0, 0.0]], half_pos, half_neg])
    n_deg12 = np.tile([0.0, 0.0, 1.0], (len(v_deg12), 1))

    for vv, nn, rad_use in ((v_deg01_3d, n_deg01_3d, 5.0), (v_deg12, n_deg12, 6.0)):
        descs, lrfs = [], []
        for k in range(12):
            rm = Rotation.random(random_state=np.random.default_rng(200 + k)).as_matrix()
            out = reg_auto.compute_shot352(vv @ rm.T + tv, nn @ rm.T, support_radius_mm=rad_use, keypoint_indices=[0])
            assert np.isfinite(out).all()
            descs.append(out[0, :352])
            lrfs.append(out[0, 352:].reshape(3, 3) @ rm)
        np.testing.assert_allclose(np.asarray(descs), np.broadcast_to(descs[0], (12, 352)), atol=1e-11, rtol=0.0)
        np.testing.assert_allclose(np.asarray(lrfs), np.broadcast_to(lrfs[0], (12, 3, 3)), atol=1e-11, rtol=0.0)

    # 4. True C_2 proper SO(3)-symmetric deg12 (x <-> -x AND y <-> -y symmetric, asymmetric in +z) -> 12/12 fail-closed
    c2_pts = []
    for y_mag, z_val in ((0.7, 0.5), (1.1, -0.3), (0.5, 1.2), (1.3, 0.2)):
        for sx_i in (-1.9, 1.9):
            for sy_i in (-1.0, 1.0):
                c2_pts.append([sx_i, sy_i * y_mag, z_val])
    c2_arr = np.asarray(c2_pts, dtype=np.float64)
    for _ in range(15):
        d = np.linalg.norm(c2_arr, axis=1)
        w = 6.0 - d
        ew, ev = np.linalg.eigh((c2_arr[:, 1:] * w[:, None]).T @ c2_arr[:, 1:] / np.sum(w))
        c2_arr[:, 1:] = c2_arr[:, 1:] @ ev @ np.diag(1.0 / np.sqrt(ew)) @ ev.T * 0.9
    v_c2 = np.vstack([[[0.0, 0.0, 0.0]], c2_arr])
    n_c2 = np.tile([0.0, 0.0, 1.0], (len(v_c2), 1))
    for k in range(12):
        rm = Rotation.random(random_state=np.random.default_rng(300 + k)).as_matrix()
        with pytest.raises(reg_auto.AutoRegError):
            reg_auto.compute_shot352(v_c2 @ rm.T + tv, n_c2 @ rm.T, support_radius_mm=6.0, keypoint_indices=[0])


def test_audit_v270_p2_1_and_p2_3_overflow_bool_ragged_errors_and_preview_no_tf_leak(tmp_path: Path, monkeypatch):
    """P2-1 & P2-3: 10**400 / ragged / bool / bad faces map to exact domain errors, and _spawn leaks 0 tf nodes."""
    v, f = _make_scanbody_mesh(3, asymmetric=True)
    n = reg._compute_vertex_normals(v, f)
    huge = 10 ** 400

    # compute_shot352 domain error wrapping -> always AutoRegError
    v_huge = v.astype(object)
    v_huge[0, 0] = huge
    n_huge = n.astype(object)
    n_huge[0, 0] = huge
    with pytest.raises(reg_auto.AutoRegError):
        reg_auto.compute_shot352(v_huge, n, support_radius_mm=4.5)
    with pytest.raises(reg_auto.AutoRegError):
        reg_auto.compute_shot352(v, n_huge, support_radius_mm=4.5)
    with pytest.raises(reg_auto.AutoRegError):
        reg_auto.compute_shot352(v, n, support_radius_mm=huge)
    with pytest.raises(reg_auto.AutoRegError):
        reg_auto.compute_shot352(v, n, support_radius_mm="4.5")  # type: ignore[arg-type]
    for bad_kp in ([[0], [1, 2]], [huge], [2 ** 70]):
        with pytest.raises(reg_auto.AutoRegError):
            reg_auto.compute_shot352(v, n, support_radius_mm=4.5, keypoint_indices=bad_kp)
    for bad_faces in (np.array([[0, 1, 999999]]), [[0, 1, True]], [[0, 1, huge]], "bad_faces"):
        with pytest.raises(reg_auto.AutoRegError):
            reg_auto.compute_shot352(v, faces=bad_faces, support_radius_mm=4.5)

    # _scanbody_seed domain error wrapping -> always AutoRegError (rejects bool, str, 10**400, bad target_faces)
    cfg, gates = _auto_cfg(), _reg_gates()
    for bad_rad in (True, False, np.bool_(True), "2.0", huge, -1.0, 0.0, float("nan"), float("inf")):
        with pytest.raises(reg_auto.AutoRegError):
            reg_auto._scanbody_seed(
                v, f, v,
                reg_auto.ScanbodyFeatures(target_faces=f, support_radius_mm=bad_rad),  # type: ignore[arg-type]
                cfg, gates,
            )
        with pytest.raises(reg_auto.AutoRegError):
            reg_auto._scanbody_seed(
                v, f, v,
                reg_auto.ScanbodyFeatures(target_faces=f, descriptor_radius=bad_rad),  # type: ignore[arg-type]
                cfg, gates,
            )
    with pytest.raises(reg_auto.AutoRegError):
        reg_auto._scanbody_seed(
            v, f, v,
            reg_auto.ScanbodyFeatures(target_faces=np.array([[0, 1, 999999]])),
            cfg, gates,
        )
    shot_huge = np.ones((len(v), 361), dtype=object)
    shot_huge[0, 0] = huge
    shot_bool = np.ones((len(v), 361), dtype=object)
    shot_bool[0, 0] = True
    shot_ok = np.ones((len(v), 361), dtype=np.float64)
    for bad_s in (shot_huge, shot_bool, "not_an_array"):
        with pytest.raises(reg_auto.AutoRegError):
            reg_auto._scanbody_seed(
                v, f, v,
                reg_auto.ScanbodyFeatures(target_faces=f, source_shot=bad_s, target_shot=shot_ok),  # type: ignore[arg-type]
                cfg, gates,
            )

    # load_bite_preset with 400-digit integer (10**400 -> OverflowError in float()) -> always reg.RegistrationError
    raw_text = (REPO_ROOT / "config" / "presets" / "bite_bsr_observed.json").read_text(encoding="utf-8")
    huge_digits = "1" + ("0" * 400)
    for target_token in ('"sac_inlier_threshold_mm": 0.6', '"descriptor_radius": 0.65', '"max_interpenetration_mm": 0.5'):
        assert target_token in raw_text
        key_part = target_token.split(":")[0]
        p_huge = tmp_path / f"huge_{abs(hash(key_part))}.json"
        p_huge.write_text(raw_text.replace(target_token, f"{key_part}: {huge_digits}", 1), encoding="utf-8")
        with pytest.raises(reg.RegistrationError):
            step.load_bite_preset(p_huge)

    # P2-3: _show_bite_preview._spawn must leak ZERO vtkMRMLLinearTransformNode if model_node_from_mesh_lps raises
    # (either on the 1st spawn OR on the 2nd spawn after the 1st succeeded!)
    class _MiniNode:
        def __init__(self, nid: str, scene_obj: object = None) -> None:
            self._id = nid
            self._scene = scene_obj
            self.attrs: dict[str, str] = {}

        def GetID(self) -> str:
            return self._id

        def GetScene(self):
            return self._scene

        def GetDisplayNode(self):
            return None

        def SetSaveWithScene(self, _b: bool) -> None:
            pass

        def SetAttribute(self, k: str, val: str) -> None:
            self.attrs[k] = val

        def SetAndObserveTransformNodeID(self, _tid) -> None:
            pass

    class _MiniScene:
        def __init__(self) -> None:
            self.nodes: dict[str, _MiniNode] = {}
            self._seq = 0

        def AddNewNodeByClass(self, cls_name: str, _name: str = "") -> _MiniNode:
            self._seq += 1
            nd = _MiniNode(f"{cls_name}_{self._seq}", self)
            self.nodes[nd.GetID()] = nd
            return nd

        def RemoveNode(self, nd: _MiniNode) -> None:
            nd._scene = None
            self.nodes.pop(nd.GetID(), None)

    mini_scene = _MiniScene()
    monkeypatch.setitem(sys.modules, "slicer", SimpleNamespace(mrmlScene=mini_scene))
    monkeypatch.setattr(mrml, "set_linear_transform_from_lps", lambda *_a, **_kw: None)

    fake_panel = SimpleNamespace(
        _bite_preview_nodes=[],
        _ext_reference_node=None,
        _ext_bite_node=None,
    )
    fake_panel._clear_bite_preview = lambda: RegistrationPanel._clear_bite_preview(fake_panel)  # type: ignore[arg-type]
    qc_ok = step.BiteScanQC(
        upper_rms_mm=0.1,
        lower_rms_mm=0.1,
        antagonist_transform_lps=np.eye(4),
        bite_transform_lps=np.eye(4),
    )

    for fail_on_call in (1, 2):
        calls = [0]

        def _flaky_model(*_a, **_kw):
            calls[0] += 1
            if calls[0] == fail_on_call:
                raise RuntimeError("boom in model_node_from_mesh_lps")
            return mini_scene.AddNewNodeByClass("vtkMRMLModelNode", "ok")

        monkeypatch.setattr(mrml, "model_node_from_mesh_lps", _flaky_model)
        with pytest.raises(RuntimeError, match="boom"):
            RegistrationPanel._show_bite_preview(
                fake_panel,  # type: ignore[arg-type]
                qc_ok,
                ref_mesh=(v, f),
                bite_mesh=(v, f),
                scanbody=False,
            )
        assert len(fake_panel._bite_preview_nodes) == 0
        assert len(mini_scene.nodes) == 0
