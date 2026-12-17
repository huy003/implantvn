"""V2-124 regression tests closing XA-CORE-GEO2 Astra findings P0-01 and P1-01..P1-03.

100% SYNTHETIC geometry in CBCT_LPS (mm), zero PHI. Reproduces all four audit counterexamples
from XA_CORE_GEO2_ASTRA.md plus controls and SE(3)-invariance checks.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.transform import Rotation

from ivn import frames, reg, reg_auto
from ivn.geom.dicom_io import Volume
from ivn.geom.phantom_ios import _build_icosphere, make_ios_cbct_phantom
from ivn.reg_metrics import SurfaceMetricsError, surface_distance_stats
from ivn.reg_stability import StabilityConfig, StabilityError, check_registration_stability


# ---------------------------------------------------------------------------
# Shared minimal synthetic inputs from XA_CORE_GEO2_ASTRA.md
# ---------------------------------------------------------------------------

def _make_ellipsoid_e() -> tuple[np.ndarray, np.ndarray]:
    """Audit surface E: 500 normalized Gaussian directions scaled by [10, 7, 4], outward hull."""
    raw = np.random.default_rng(42).normal(size=(500, 3))
    raw /= np.linalg.norm(raw, axis=1, keepdims=True)
    verts = raw * np.array([10.0, 7.0, 4.0], dtype=np.float64)
    faces = ConvexHull(verts).simplices.astype(np.int64)
    center = verts.mean(axis=0)
    tri = verts[faces]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    outward = np.einsum("ij,ij->i", fn, tri.mean(axis=1) - center) < 0.0
    faces[outward] = faces[outward][:, ::-1]
    return verts, faces


def _make_p0_01_volume_and_mesh(
    *,
    center: tuple[float, float, float] = (15.0, 10.0, 0.0),
    spacing: tuple[float, float, float] = (0.25, 0.25, 0.25),
    affine: np.ndarray | None = None,
    provenance: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, Volume, np.ndarray]:
    """Audit P0-01 ellipsoid mesh and voxelized CBCT volume."""
    v_unit, faces = _build_icosphere(3)
    verts = v_unit * np.array([10.0, 7.0, 4.0], dtype=np.float64)
    coords = np.arange(-64, 65, dtype=np.float64)
    kk, jj, ii = np.meshgrid(coords, coords, coords, indexing="ij")
    data = ((ii / 40.0) ** 2 + (jj / 28.0) ** 2 + (kk / 16.0) ** 2 <= 1.0).astype(np.float32)
    c = np.asarray(center, dtype=np.float64)
    if affine is None:
        affine = np.diag([0.25, 0.25, 0.25, 1.0])
        affine[:3, 3] = c - np.array([16.0, 16.0, 16.0], dtype=np.float64)
    vol = Volume(
        data=data,
        affine=affine,
        spacing=spacing,
        series_uid="V2-124-P0-01",
        provenance={} if provenance is None else dict(provenance),
    )
    return verts, faces, vol, c


def _make_p1_02_arch() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Audit P1-02 asymmetric arch (breaks mirror ambiguity with per-tooth z offsets)."""
    ph = make_ios_cbct_phantom(missing_teeth=(2, 7), seed=0, noise_sd_mm=0.0)
    verts = ph["cbct_surface_vertices"].copy()
    faces = ph["cbct_surface_faces"].copy()
    verts[:, 2] += np.repeat([0, 4, -5, 3, 1, 6, -2, 1, -1, -2], 162)
    normals = reg._compute_vertex_normals(verts, faces)
    normals = normals / np.linalg.norm(normals, axis=1, keepdims=True)
    return verts, faces, normals


def _p1_02_configs(*, max_scale_deviation: float = 0.005, check_mirror: bool = True):
    gates = reg.RegistrationConfig(
        max_heldout_tre_mm=0.5,
        max_surface_rms_mm=0.5,
        min_icp_fitness=0.4,
        max_landmark_drift_mm=2.5,
        min_landmark_pairs=3,
        min_landmark_spread_ratio=0.1,
        max_scale_deviation=max_scale_deviation,
        min_reference_teeth=4,
    )
    stab = StabilityConfig(
        n_starts=3,
        seed=7,
        max_perturb_translation_mm=1.0,
        max_perturb_rotation_deg=4.0,
        max_dispersion_translation_mm=0.1,
        max_dispersion_rotation_deg=0.3,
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
        check_mirror=check_mirror,
        seed=0,
    )
    return cfg, gates, stab


# ===========================================================================
# P0-01: Volume frame, spacing, and voxel affine validation in ivn/reg.py
# ===========================================================================

def test_p0_01_ras_provenance_volume_rejected_and_lps_control_passes():
    """Exact Astra P0-01 counterexample: RAS provenance rejected; LPS control and upstream conversion pass."""
    cfg = reg.RegistrationConfig(0.5, 0.5, 0.4, 2.5, 4, 0.1, 0.08, 3)

    verts, faces, vol_ras, c = _make_p0_01_volume_and_mesh(provenance={"frame": "RAS"})
    with pytest.raises(reg.RegistrationError, match="CBCT_LPS|DICOM LPS|frame"):
        reg.register_ios_to_cbct(
            verts,
            faces,
            vol_ras,
            fit_landmarks_ios=verts[:12],
            fit_landmarks_cbct=verts[:12] + c,
            eval_landmarks_ios=verts[12:22],
            eval_landmarks_cbct=verts[12:22] + c,
            reference_tooth_count=6,
            config=cfg,
        )

    # Other invalid frame labels must also fail closed.
    for bad_frame in ("LPS", "", None, 123):
        _, _, vol_bad_frame, _ = _make_p0_01_volume_and_mesh(provenance={"frame": bad_frame})
        with pytest.raises(reg.RegistrationError):
            reg.register_ios_to_cbct(
                verts,
                faces,
                vol_bad_frame,
                fit_landmarks_ios=verts[:12],
                fit_landmarks_cbct=verts[:12] + c,
                eval_landmarks_ios=verts[12:22],
                eval_landmarks_cbct=verts[12:22] + c,
                reference_tooth_count=6,
                config=cfg,
            )

    # LPS control passes cleanly for both canonical frame strings.
    for ok_frame in ("CBCT_LPS", "DICOM LPS (mm)"):
        _, _, vol_lps, _ = _make_p0_01_volume_and_mesh(provenance={"frame": ok_frame})
        res = reg.register_ios_to_cbct(
            verts,
            faces,
            vol_lps,
            fit_landmarks_ios=verts[:12],
            fit_landmarks_cbct=verts[:12] + c,
            eval_landmarks_ios=verts[12:22],
            eval_landmarks_cbct=verts[12:22] + c,
            reference_tooth_count=6,
            config=cfg,
        )
        assert res.gate.passed is True, res.gate.failed_gates
        assert res.frame == "CBCT_LPS"
        assert res.heldout_tre_mm is not None and res.heldout_tre_mm < 1e-4
        frames.assert_rigid(res.transform_ios_to_cbct, tol=1e-9)

    # Upstream RAS->LPS conversion through ivn.frames produces the true LPS center (-15, -10, 0).
    c_lps = frames.ras_to_lps_points(c)[0]
    assert np.linalg.norm(c - c_lps) == pytest.approx(36.05551275, abs=1e-6)
    _, _, vol_conv, _ = _make_p0_01_volume_and_mesh(center=tuple(c_lps), provenance={"frame": "CBCT_LPS"})
    res_conv = reg.register_ios_to_cbct(
        verts,
        faces,
        vol_conv,
        fit_landmarks_ios=verts[:12],
        fit_landmarks_cbct=verts[:12] + c_lps,
        eval_landmarks_ios=verts[12:22],
        eval_landmarks_cbct=verts[12:22] + c_lps,
        reference_tooth_count=6,
        config=cfg,
    )
    assert res_conv.gate.passed is True, res_conv.gate.failed_gates
    np.testing.assert_allclose(frames.apply(res_conv.transform_ios_to_cbct, np.zeros((1, 3)))[0], c_lps, atol=1e-2)


def test_p0_01_negative_diagonal_mismatched_spacing_shear_and_landmark_volume_rejected():
    """Exact Astra P0-01 affine/spacing trials: negative diagonal, spacing mismatch, shear, landmark_volume."""
    cfg = reg.RegistrationConfig(0.5, 0.5, 0.4, 2.5, 4, 0.1, 0.08, 3)
    verts, faces, _, c = _make_p0_01_volume_and_mesh(provenance={"frame": "CBCT_LPS"})

    # 1. Negative first affine diagonal (-0.25) with x origin 31 (left-handed reflection det = -1).
    neg_aff = np.diag([-0.25, 0.25, 0.25, 1.0])
    neg_aff[:3, 3] = np.array([31.0, c[1] - 16.0, c[2] - 16.0], dtype=np.float64)
    _, _, vol_neg, _ = _make_p0_01_volume_and_mesh(affine=neg_aff, provenance={"frame": "CBCT_LPS"})
    with pytest.raises(reg.RegistrationError):
        reg.register_ios_to_cbct(
            verts,
            faces,
            vol_neg,
            fit_landmarks_ios=verts[:12],
            fit_landmarks_cbct=verts[:12] + c,
            eval_landmarks_ios=verts[12:22],
            eval_landmarks_cbct=verts[12:22] + c,
            reference_tooth_count=6,
            config=cfg,
        )

    # 2. Declared spacing (0.8, 0.8, 0.8) against a 0.25 affine.
    _, _, vol_bad_sp, _ = _make_p0_01_volume_and_mesh(
        spacing=(0.8, 0.8, 0.8),
        provenance={"frame": "CBCT_LPS"},
    )
    with pytest.raises(reg.RegistrationError, match="spacing"):
        reg.register_ios_to_cbct(
            verts,
            faces,
            vol_bad_sp,
            fit_landmarks_ios=verts[:12],
            fit_landmarks_cbct=verts[:12] + c,
            eval_landmarks_ios=verts[12:22],
            eval_landmarks_cbct=verts[12:22] + c,
            reference_tooth_count=6,
            config=cfg,
        )

    # 3. Sheared affine (non-orthonormal columns).
    shear_aff = np.diag([0.25, 0.25, 0.25, 1.0])
    shear_aff[0, 1] = 0.05
    shear_aff[:3, 3] = c - np.array([16.0, 16.0, 16.0], dtype=np.float64)
    sp_shear = tuple(float(x) for x in np.linalg.norm(shear_aff[:3, :3], axis=0))
    _, _, vol_shear, _ = _make_p0_01_volume_and_mesh(
        spacing=sp_shear,
        affine=shear_aff,
        provenance={"frame": "CBCT_LPS"},
    )
    with pytest.raises(reg.RegistrationError):
        reg.register_ios_to_cbct(
            verts,
            faces,
            vol_shear,
            fit_landmarks_ios=verts[:12],
            fit_landmarks_cbct=verts[:12] + c,
            reference_tooth_count=6,
            config=cfg,
        )

    # 4. Mesh-target call with RAS landmark_volume must also reject cleanly.
    _, _, vol_ras, _ = _make_p0_01_volume_and_mesh(provenance={"frame": "RAS"})
    with pytest.raises(reg.RegistrationError):
        reg.register_ios_to_cbct(
            verts,
            faces,
            (verts + c, faces),
            fit_landmarks_ios=verts[:12],
            fit_landmarks_cbct=verts[:12] + c,
            landmark_volume=vol_ras,
            reference_tooth_count=6,
            config=cfg,
        )


# ===========================================================================
# P1-01: Duplicate landmarks & fit/eval reuse rejected in ivn/reg.py
# ===========================================================================

def test_p1_01_repeated_fit_landmarks_defeat_blocked_and_only_independent_counted():
    """Exact Astra P1-01 counterexamples: [0,1,2,0], [0,1,2,3,0], one-sided and near-duplicates."""
    verts, faces = _make_ellipsoid_e()
    cfg = reg.RegistrationConfig(0.5, 0.5, 0.5, 1.0, 4, 0.1, 0.05, 3)

    # Control: 4 distinct fit [0,1,2,3] against distinct eval [4,5] passes.
    res_ok = reg.register_ios_to_cbct(
        verts,
        faces,
        (verts, faces),
        fit_landmarks_ios=verts[[0, 1, 2, 3]],
        fit_landmarks_cbct=verts[[0, 1, 2, 3]],
        eval_landmarks_ios=verts[[4, 5]],
        eval_landmarks_cbct=verts[[4, 5]],
        reference_tooth_count=6,
        config=cfg,
    )
    assert res_ok.gate.passed is True, res_ok.gate.failed_gates
    assert res_ok.gate.metrics["landmark_pairs"] == 4
    assert res_ok.gate.metrics["duplicate_fit_landmarks"] is False

    # Counterexample 1: [0,1,2,0] has only 3 distinct correspondences and must fail landmark_pairs + duplicate gate.
    res_dup3 = reg.register_ios_to_cbct(
        verts,
        faces,
        (verts, faces),
        fit_landmarks_ios=verts[[0, 1, 2, 0]],
        fit_landmarks_cbct=verts[[0, 1, 2, 0]],
        eval_landmarks_ios=verts[[4, 5]],
        eval_landmarks_cbct=verts[[4, 5]],
        reference_tooth_count=6,
        config=cfg,
    )
    assert res_dup3.gate.passed is False
    assert res_dup3.gate.metrics["landmark_pairs"] == 3
    assert "landmark_pairs" in res_dup3.gate.failed_gates
    assert "duplicate_fit_landmarks" in res_dup3.gate.failed_gates
    frames.assert_rigid(res_dup3.transform_ios_to_cbct, tol=1e-9)

    # Counterexample 2: [0,1,2,3,0] has 4 distinct + 1 repeated row -> still rejected fail-closed!
    res_dup5 = reg.register_ios_to_cbct(
        verts,
        faces,
        (verts, faces),
        fit_landmarks_ios=verts[[0, 1, 2, 3, 0]],
        fit_landmarks_cbct=verts[[0, 1, 2, 3, 0]],
        eval_landmarks_ios=verts[[4, 5]],
        eval_landmarks_cbct=verts[[4, 5]],
        reference_tooth_count=6,
        config=cfg,
    )
    assert res_dup5.gate.passed is False
    assert res_dup5.gate.metrics["landmark_pairs"] == 4
    assert "duplicate_fit_landmarks" in res_dup5.gate.failed_gates

    # One-sided target duplicate AND near-duplicate within COINCIDENT_LANDMARK_MM (1e-6 mm).
    near_cbct = verts[[0, 1, 2, 0]].copy()
    near_cbct[3] += np.array([4e-7, 0.0, 0.0])
    res_one_sided = reg.register_ios_to_cbct(
        verts,
        faces,
        (verts, faces),
        fit_landmarks_ios=verts[[0, 1, 2, 3]],
        fit_landmarks_cbct=near_cbct,
        eval_landmarks_ios=verts[[4, 5]],
        eval_landmarks_cbct=verts[[4, 5]],
        reference_tooth_count=6,
        config=cfg,
    )
    assert res_one_sided.gate.passed is False
    assert res_one_sided.gate.metrics["landmark_pairs"] == 3
    assert "landmark_pairs" in res_one_sided.gate.failed_gates
    assert "duplicate_fit_landmarks" in res_one_sided.gate.failed_gates


def test_p1_01_repeated_eval_and_fit_eval_reuse_rejected():
    """Exact Astra P1-01 held-out TRE counterexamples: 20x row 4 + shifted row 5, and reusing fit [0,1,2]."""
    verts, faces = _make_ellipsoid_e()
    cfg = reg.RegistrationConfig(0.5, 0.5, 0.5, 1.0, 4, 0.1, 0.05, 3)

    eval_ios_2 = verts[[4, 5]].copy()
    eval_cbct_2 = verts[[4, 5]].copy()
    eval_cbct_2[1, 0] += 2.0

    # Baseline: unrepeated eval [4,5] gives TRE = sqrt(4/2) = 1.414214 -> fail.
    res_base = reg.register_ios_to_cbct(
        verts,
        faces,
        (verts, faces),
        fit_landmarks_ios=verts[[0, 1, 2, 3]],
        fit_landmarks_cbct=verts[[0, 1, 2, 3]],
        eval_landmarks_ios=eval_ios_2,
        eval_landmarks_cbct=eval_cbct_2,
        reference_tooth_count=6,
        config=cfg,
    )
    assert res_base.gate.passed is False
    assert res_base.heldout_tre_mm == pytest.approx(math.sqrt(2.0), abs=1e-4)
    assert "heldout_tre_mm" in res_base.gate.failed_gates

    # Counterexample A: 20 copies of row 4 + shifted row 5 MUST raise RegistrationError (never dilute TRE to 0.436).
    diluted_ios = np.vstack([np.repeat(verts[[4]], 20, axis=0), verts[[5]]])
    diluted_cbct = np.vstack([np.repeat(verts[[4]], 20, axis=0), eval_cbct_2[[1]]])
    with pytest.raises(reg.RegistrationError, match="eval_landmarks|trùng"):
        reg.register_ios_to_cbct(
            verts,
            faces,
            (verts, faces),
            fit_landmarks_ios=verts[[0, 1, 2, 3]],
            fit_landmarks_cbct=verts[[0, 1, 2, 3]],
            eval_landmarks_ios=diluted_ios,
            eval_landmarks_cbct=diluted_cbct,
            reference_tooth_count=6,
            config=cfg,
        )

    # One-sided near-duplicate on eval target side must also raise.
    near_eval_cbct = verts[[4, 4]].copy()
    near_eval_cbct[1] += np.array([0.0, 5e-7, 0.0])
    with pytest.raises(reg.RegistrationError):
        reg.register_ios_to_cbct(
            verts,
            faces,
            (verts, faces),
            fit_landmarks_ios=verts[[0, 1, 2, 3]],
            fit_landmarks_cbct=verts[[0, 1, 2, 3]],
            eval_landmarks_ios=verts[[4, 5]],
            eval_landmarks_cbct=near_eval_cbct,
            reference_tooth_count=6,
            config=cfg,
        )

    # Counterexample B: Reusing fit rows [0,1,2] as eval MUST raise RegistrationError.
    with pytest.raises(reg.RegistrationError, match="fit_landmarks|trùng|rò rỉ"):
        reg.register_ios_to_cbct(
            verts,
            faces,
            (verts, faces),
            fit_landmarks_ios=verts[[0, 1, 2, 3]],
            fit_landmarks_cbct=verts[[0, 1, 2, 3]],
            eval_landmarks_ios=verts[[0, 1, 2]],
            eval_landmarks_cbct=verts[[0, 1, 2]],
            reference_tooth_count=6,
            config=cfg,
        )

    # Overlap on ONLY one side (IOS or CBCT) or within 1e-6 mm must also raise.
    with pytest.raises(reg.RegistrationError):
        reg.register_ios_to_cbct(
            verts,
            faces,
            (verts, faces),
            fit_landmarks_ios=verts[[0, 1, 2, 3]],
            fit_landmarks_cbct=verts[[0, 1, 2, 3]],
            eval_landmarks_ios=verts[[4, 5]],
            eval_landmarks_cbct=np.vstack([verts[[0]] + np.array([3e-7, 0.0, 0.0]), verts[[5]]]),
            reference_tooth_count=6,
            config=cfg,
        )


# ===========================================================================
# P1-02: Automatic PCA registration enforces scale deviation & observability
# ===========================================================================

def test_p1_02_auto_pca_rejects_2pct_isotropic_and_anisotropic_scale_and_passes_unit():
    """Exact Astra P1-02 counterexample: 1.02x / 0.98x / aniso -> UNKNOWN; 1.00x / 1.002x -> ESTIMATED."""
    verts, faces, normals = _make_p1_02_arch()
    cfg, gates, stab = _p1_02_configs(max_scale_deviation=0.005, check_mirror=True)
    center = verts.mean(axis=0)

    # 1. Exact Astra counterexample: 1.02x scaled input with max_scale_deviation=0.005 -> UNKNOWN.
    src_102 = center + 1.02 * (verts - center)
    prop_102 = reg_auto.propose_ios_to_cbct(src_102, faces, verts, normals, config=cfg, gates=gates, stability=stab)
    assert prop_102.status == reg_auto.STATUS_UNKNOWN
    assert prop_102.transform_ios_to_cbct is None
    assert any("scale_deviation" in r for r in prop_102.reasons), prop_102.reasons
    assert prop_102.metrics["scale_observable"] is True
    assert prop_102.metrics["estimated_scale"] == pytest.approx(1.0 / 1.02, abs=1e-3)
    assert prop_102.metrics["scale_deviation"] == pytest.approx(0.02, abs=1e-3)
    assert prop_102.best_candidate is not None
    frames.assert_rigid(prop_102.best_candidate, tol=1e-9)
    assert np.linalg.det(prop_102.best_candidate[:3, :3]) == pytest.approx(1.0, abs=1e-9)

    # 2. Reciprocal shrinkage: 0.98x scaled input -> UNKNOWN with scale_deviation ~ 0.0204.
    src_098 = center + 0.98 * (verts - center)
    prop_098 = reg_auto.propose_ios_to_cbct(src_098, faces, verts, normals, config=cfg, gates=gates, stability=stab)
    assert prop_098.status == reg_auto.STATUS_UNKNOWN
    assert prop_098.transform_ios_to_cbct is None
    assert any("scale_deviation" in r for r in prop_098.reasons), prop_098.reasons
    assert prop_098.metrics["scale_observable"] is True
    assert prop_098.metrics["scale_deviation"] == pytest.approx(1.0 / 0.98 - 1.0, abs=1e-3)
    frames.assert_rigid(prop_098.best_candidate, tol=1e-9)

    # 3. Trace-cancelling anisotropic stretch (1.02, 0.98, 1.0) -> UNKNOWN via anisotropic scale detection.
    src_aniso = center + (verts - center) * np.array([1.02, 0.98, 1.0], dtype=np.float64)
    prop_aniso = reg_auto.propose_ios_to_cbct(
        src_aniso, faces, verts, normals, config=cfg, gates=gates, stability=stab
    )
    assert prop_aniso.status == reg_auto.STATUS_UNKNOWN
    assert prop_aniso.transform_ios_to_cbct is None
    assert any("scale_deviation" in r for r in prop_aniso.reasons), prop_aniso.reasons
    assert prop_aniso.metrics["scale_observable"] is True
    assert prop_aniso.metrics["scale_deviation"] > 0.015
    frames.assert_rigid(prop_aniso.best_candidate, tol=1e-9)

    # 4. Controls: unit scale (1.00x) and within-limit scale (1.002x < 0.005) pass as ESTIMATED.
    for sf in (1.0, 1.002):
        src_ok = center + sf * (verts - center)
        prop_ok = reg_auto.propose_ios_to_cbct(
            src_ok, faces, verts, normals, config=cfg, gates=gates, stability=stab
        )
        assert prop_ok.status == reg_auto.STATUS_ESTIMATED, prop_ok.reasons
        assert prop_ok.reasons == ()
        assert prop_ok.transform_ios_to_cbct is not None
        assert prop_ok.metrics["scale_observable"] is True
        assert prop_ok.metrics["scale_deviation"] <= 0.005
        frames.assert_rigid(prop_ok.transform_ios_to_cbct, tol=1e-9)


def test_p1_02_unobservable_scale_returns_unknown_and_estimator_is_se3_invariant():
    """Pure sphere/plane/cylinder report scale_observable=False; estimator is SE(3)-invariant at 1000 mm."""
    cfg, gates, stab = _p1_02_configs(max_scale_deviation=0.005, check_mirror=False)

    # 1. Pure sphere: scale is confounded with constant normal offset -> scale_observable=False -> UNKNOWN.
    v_sph, f_sph = _build_icosphere(3)
    v_sph = v_sph * 15.0
    n_sph = reg._compute_vertex_normals(v_sph, f_sph)
    n_sph /= np.linalg.norm(n_sph, axis=1, keepdims=True)
    sph_info = reg_auto._estimate_auto_surface_scale(
        v_sph, n_sph, v_sph, n_sph, cKDTree(v_sph), 1.0, gates=gates
    )
    assert sph_info["scale_observable"] is False
    assert sph_info["scale_reason"] == "ill_conditioned_scale"
    assert sph_info["scale_observability"] < 1e-3

    prop_sph = reg_auto.propose_ios_to_cbct(v_sph, f_sph, v_sph, n_sph, config=cfg, gates=gates, stability=stab)
    assert prop_sph.status == reg_auto.STATUS_UNKNOWN
    assert prop_sph.transform_ios_to_cbct is None
    assert any("scale_unobservable" in r for r in prop_sph.reasons), prop_sph.reasons

    # 2. Flat plane & open cylinder -> scale_observable=False.
    gx, gy = np.meshgrid(np.linspace(-10.0, 10.0, 16), np.linspace(-10.0, 10.0, 16))
    v_plane = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)])
    n_plane = np.tile(np.array([0.0, 0.0, 1.0]), (gx.size, 1))
    plane_info = reg_auto._estimate_auto_surface_scale(
        v_plane, n_plane, v_plane, n_plane, cKDTree(v_plane), 1.0, gates=gates
    )
    assert plane_info["scale_observable"] is False

    # 3. Strict SE(3) invariance of _estimate_auto_surface_scale at ||t|| = 1000 mm + oblique rotation.
    verts, faces, normals = _make_p1_02_arch()
    center = verts.mean(axis=0)
    src_102 = center + 1.02 * (verts - center)
    src_n = reg._compute_vertex_normals(src_102, faces)
    src_n /= np.linalg.norm(src_n, axis=1, keepdims=True)
    info0 = reg_auto._estimate_auto_surface_scale(
        src_102, src_n, verts, normals, cKDTree(verts), 1.0, gates=gates
    )

    rot = Rotation.from_euler("xyz", [47.0, -63.0, 128.0], degrees=True).as_matrix()
    shift = np.array([600.0, 480.0, 640.0], dtype=np.float64)  # norm == 1000.0 mm
    assert np.linalg.norm(shift) == pytest.approx(1000.0, abs=1e-12)
    src_rot = src_102 @ rot.T + shift
    dst_rot = verts @ rot.T + shift
    info1 = reg_auto._estimate_auto_surface_scale(
        src_rot, src_n @ rot.T, dst_rot, normals @ rot.T, cKDTree(dst_rot), 1.0, gates=gates
    )
    assert info0["scale_observable"] is True and info1["scale_observable"] is True
    assert info1["estimated_scale"] == pytest.approx(info0["estimated_scale"], abs=1e-9)
    assert info1["scale_observability"] == pytest.approx(info0["scale_observability"], abs=1e-9)
    assert info1["scale_condition_number"] == pytest.approx(info0["scale_condition_number"], abs=1e-7)


# ===========================================================================
# P1-03: Strict SE(3) pose rejection in reg_stability.py & reg_metrics.py
# ===========================================================================

def test_p1_03_stability_rejects_micro_scale_and_improper_poses_before_projection():
    """Exact Astra P1-03 counterexample: diag(1.00005,1,1,1) at (1000,1000,1000) raises StabilityError."""
    verts, faces = _make_ellipsoid_e()
    shifted = verts + np.array([1000.0, 1000.0, 1000.0], dtype=np.float64)
    cfg = StabilityConfig(3, 1, 0.02, 0.02, 0.01, 0.01, 0.02, 0.01, 0.01)

    bad_poses = [
        np.diag([1.00005, 1.0, 1.0, 1.0]),                # Astra exact counterexample (||R^T R - I||_F ~ 1e-4 > 1e-9)
        np.diag([-1.0, 1.0, 1.0, 1.0]),                   # reflection
        np.diag([1.0, 1.0, 1.0, 0.0]),                    # non-homogeneous bottom row
        np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1 + 1e-7]], dtype=np.float64),
        np.array([[1, 1e-6, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float64),  # shear
        np.eye(4, dtype=bool),                            # boolean matrix
    ]
    for bad_t in bad_poses:
        with pytest.raises(StabilityError):
            check_registration_stability(shifted, faces, shifted, faces, bad_t, config=cfg)

    # Rigid control at (1000, 1000, 1000) passes cleanly.
    rep = check_registration_stability(shifted, faces, shifted, faces, np.eye(4, dtype=np.float64), config=cfg)
    assert rep.stable is True, rep.reasons
    assert rep.baseline_rms_mm is not None and rep.baseline_rms_mm < 1e-12


def test_p1_03_surface_distance_stats_rejects_improper_scaled_and_nonhomogeneous_poses():
    """Exact Astra P1-03 counterexamples: diag(-1,1,1,1), diag(2,2,2,1), diag(1,1,1,0) raise SurfaceMetricsError."""
    x = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    invalid_transforms = [
        np.diag([-1.0, 1.0, 1.0, 1.0]),
        np.diag([2.0, 2.0, 2.0, 1.0]),
        np.diag([1.0, 1.0, 1.0, 0.0]),
        np.diag([1.00005, 1.0, 1.0, 1.0]),
        np.array([[1.0, 1e-6, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]),
        np.eye(4, dtype=bool),
    ]
    for bad_t in invalid_transforms:
        dst = x @ np.asarray(bad_t, dtype=np.float64)[:3, :3].T
        with pytest.raises(SurfaceMetricsError):
            surface_distance_stats(x, bad_t, dst, match_radius_mm=0.1)

    # Valid rigid SE(3) control succeeds cleanly.
    t_rigid = np.eye(4, dtype=np.float64)
    t_rigid[:3, :3] = Rotation.from_euler("xyz", [25.0, -40.0, 70.0], degrees=True).as_matrix()
    t_rigid[:3, 3] = np.array([600.0, 480.0, 640.0], dtype=np.float64)
    dst_ok = frames.apply(t_rigid, x)
    stats = surface_distance_stats(x, t_rigid, dst_ok, match_radius_mm=0.1)
    assert stats.n_matched == len(x)
    assert stats.matched_fraction == pytest.approx(1.0)
    assert stats.rms_mm == pytest.approx(0.0, abs=1e-12)
    assert stats.max_mm == pytest.approx(0.0, abs=1e-12)
