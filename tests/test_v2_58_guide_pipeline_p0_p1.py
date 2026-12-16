"""Wave 7 — V2-58: Adversarial geometric regression tests for ivn/guide_pipeline.py (G-1..G-7).

Covers all 7 findings (2 P0 + 3 P1 + 2 P2) from the Round 2 Deep Geometric Audit:
- G-1 (P0): occlusal_axis anterior/proclined segment PCA axis swap (no 90 deg flip to labio-palatal),
  area-weighted Stokes normal integral (SO(3)-covariant), SE(3) invariance (||t|| = 1000 mm),
  and strict per-implant orientation checking.
- G-2 (P0): bone_crest_height fail-closed on zero/singular/reflected/non-homogeneous affines,
  exact voxel-cylinder intersection on anisotropic XY grids, and SE(3) invariance.
- G-3 (P1): _basis(up) singularity-free across all of S^2 (including up=[0,+-1,0]) and exact
  SE(3) equivalence of crop_cap_height (no 1.456 mm silent drop).
- G-4 (P1): site_from_pose and find_arch_site prevent >360 deg wrap and always emit simple polygons.
- G-5 (P1): AutoWindows supports BSR implant_fdi + ToothLandmarks.frame_lps without DeprecationWarning
  and passes +up = -check.direction (not inverted -up) into auto_window_specs.
- G-6 (P2): _basis(up) is strictly right-handed (det=+1) and band_half_width_mm <= 0 / negative
  arch_margin_mm / non-positive implant_diameter_mm fail closed with GuidePipelineError.
- G-7 (P2): NaN/Inf platform_lps raises GuidePipelineError (never raw ValueError) and
  run_guide_from_pose rejects saved_input with catalog_review=None explicitly.
"""
from __future__ import annotations

import itertools
import math
import warnings
from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ivn import guide_pipeline as gp, guide_window as gw, ios_close
from ivn.decision.model import ImplantPlan
from ivn.guide import SleeveSpec
from ivn.guide_body import _validate_polygon
from ivn.mesh_offset import validate_closed_mesh
from tests.test_guide_pipeline import guide_inputs  # noqa: F401 - pytest fixture


def _make_box(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float):
    v = np.array([
        [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
        [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
    ], dtype=np.float64)
    f = np.array([
        [0, 2, 1], [0, 3, 2],  # -z
        [4, 5, 6], [4, 6, 7],  # +z
        [0, 1, 5], [0, 5, 4],  # -y
        [2, 3, 7], [2, 7, 6],  # +y
        [0, 4, 7], [0, 7, 3],  # -x
        [1, 2, 6], [1, 6, 5],  # +x
    ], dtype=np.int64)
    return v, f


def _proclined_anterior_segment(tilt_deg: float = 32.0, jaw: str = "upper", seed: int = 42):
    """4 anterior teeth slab: MD=30mm, SI height=22mm, BL thickness=7.5mm (smallest PCA axis!)."""
    rng = np.random.default_rng(seed)
    th = math.radians(tilt_deg)
    if jaw == "upper":
        up_true = np.array([0.0, -math.sin(th), -math.cos(th)], dtype=np.float64)
        bl_axis = np.array([0.0, math.cos(th), -math.sin(th)], dtype=np.float64)
    else:
        up_true = np.array([0.0, -math.sin(th), math.cos(th)], dtype=np.float64)
        bl_axis = np.array([0.0, math.cos(th), math.sin(th)], dtype=np.float64)
    md_axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    u = rng.uniform(-15.0, 15.0, 2000)
    v = rng.uniform(-3.75, 3.75, 2000)
    w = rng.uniform(-11.0, 11.0, 2000)
    pts = u[:, None] * md_axis + v[:, None] * bl_axis + w[:, None] * up_true
    return pts, up_true


def _curved_anterior_arch(tilt_deg: float = 20.0, jaw: str = "upper", seed: int = 17):
    """Curved anterior 6-tooth arc (radius 24 mm, +-38 deg, height 20 mm, BL 7 mm)."""
    rng = np.random.default_rng(seed)
    th = np.radians(rng.uniform(-38.0, 38.0, 2400))
    rr = 24.0 + rng.uniform(-3.5, 3.5, len(th))
    z = rng.uniform(-10.0, 10.0, len(th))
    pts = np.column_stack([rr * np.sin(th), -rr * np.cos(th), z])
    sign = -1.0 if jaw == "upper" else 1.0
    ang = math.radians(tilt_deg) if jaw == "lower" else -math.radians(tilt_deg)
    rx = np.array([
        [1.0, 0.0, 0.0],
        [0.0, math.cos(ang), -math.sin(ang)],
        [0.0, math.sin(ang), math.cos(ang)],
    ], dtype=np.float64)
    return pts @ rx.T, rx @ np.array([0.0, 0.0, sign], dtype=np.float64)


# --------------------------------------------------------------------------- G-1 (P0)


@pytest.mark.parametrize("jaw,tilt_deg", [("upper", 32.0), ("upper", 22.0), ("lower", 25.0), ("lower", 34.0)])
def test_g1_anterior_proclined_segment_does_not_swap_pca_axis(jaw, tilt_deg):
    pts, up_true = _proclined_anterior_segment(tilt_deg=tilt_deg, jaw=jaw)
    up_est = gp.occlusal_axis(pts, jaw)
    ang_err = math.degrees(math.acos(np.clip(float(up_est @ up_true), -1.0, 1.0)))
    assert ang_err < 5.0, f"expected true occlusal axis, got angular error {ang_err:.2f} deg"

    # Exact Round-2 GP-1 counterexample check for maxillary anterior segment.
    if jaw == "upper" and tilt_deg == 32.0:
        tilt_pal = math.radians(38.0)
        imp_valid = np.array([0.0, math.sin(tilt_pal), math.cos(tilt_pal)])
        imp_inverted = np.array([0.0, -math.sqrt(1.0 - 0.15**2), 0.15])
        assert float(imp_valid @ up_true) < -0.95
        assert float(imp_inverted @ up_true) > 0.35
        chk_valid = gp.check_jaw_orientation("upper", [imp_valid], teeth_points_lps=pts)
        chk_inv = gp.check_jaw_orientation("upper", [imp_inverted], teeth_points_lps=pts)
        assert chk_valid.status == "CONSISTENT" and not chk_valid.warning
        assert chk_inv.status == "WARNING" and chk_inv.warning


@pytest.mark.parametrize("jaw", ["upper", "lower"])
def test_g1_curved_anterior_segment_and_single_tooth_height_dominant(jaw):
    pts_arc, up_arc = _curved_anterior_arch(tilt_deg=20.0, jaw=jaw)
    est_arc = gp.occlusal_axis(pts_arc, jaw)
    assert math.degrees(math.acos(np.clip(float(est_arc @ up_arc), -1.0, 1.0))) < 5.0

    # Single narrow incisor where SI height (22 mm) is the LARGEST PCA variance (eig[2]):
    # without independent reference_up_lps it is geometrically indistinguishable from a rolled 3-tooth bar -> fail closed;
    # with explicit reference_up_lps it recovers the exact occlusal axis.
    rng = np.random.default_rng(9)
    single = np.column_stack([
        rng.uniform(-4.0, 4.0, 1500),
        rng.uniform(-3.0, 3.0, 1500),
        rng.uniform(-11.0, 11.0, 1500),
    ])
    expect = np.array([0.0, 0.0, -1.0 if jaw == "upper" else 1.0])
    with pytest.raises(gp.GuidePipelineError):
        gp.occlusal_axis(single, jaw)
    est_single = gp.occlusal_axis(single, jaw, reference_up_lps=expect)
    assert float(est_single @ expect) > math.cos(math.radians(3.0))


def test_g1_open_mesh_stokes_area_normal_and_se3_invariance_1000mm():
    # Open lower-jaw-like box (missing -z bottom face -> outward area integral points strictly +Z).
    v, f = _make_box(-15.0, 15.0, -4.0, 4.0, -10.0, 10.0)
    f_open = f[2:]  # remove -z bottom cap; top +z cap (30*8=240 mm^2) gives exact Stokes normal +Z
    n0 = gp.occlusal_axis(v, "lower", faces=f_open)
    np.testing.assert_allclose(n0, [0.0, 0.0, 1.0], atol=1e-12)

    rng = np.random.default_rng(2026)
    for _ in range(8):
        rot = Rotation.random(random_state=rng).as_matrix()
        t = rng.normal(size=3)
        t = t / np.linalg.norm(t) * 1000.0
        v_se3 = v @ rot.T + t
        n_se3 = gp.occlusal_axis(v_se3, "lower", faces=f_open, reference_up_lps=rot @ n0)
        np.testing.assert_allclose(n_se3, rot @ n0, atol=1e-12)
    # Without reference_up_lps, rotating open mesh >35 deg (e.g. 180 deg) from jaw_z MUST fail closed.
    rx180 = Rotation.from_euler("x", 180.0, degrees=True).as_matrix()
    with pytest.raises(gp.GuidePipelineError):
        gp.occlusal_axis(v @ rx180.T, "lower", faces=f_open)

    # Point-cloud SE(3) invariance (||t|| = 1000 mm + arbitrary SO(3) rotation with reference_up_lps).
    pts, _ = _proclined_anterior_segment(tilt_deg=32.0, jaw="upper")
    base = gp.occlusal_axis(pts, "upper")
    rot = Rotation.from_euler("xyz", [47.0, -63.0, 128.0], degrees=True).as_matrix()
    t1000 = np.array([600.0, -500.0, 624.49979984])
    assert np.linalg.norm(t1000) == pytest.approx(1000.0, rel=1e-6)
    shifted_only = gp.occlusal_axis(pts + t1000, "upper")
    np.testing.assert_allclose(shifted_only, base, atol=1e-11)
    rotated = gp.occlusal_axis(pts @ rot.T + t1000, "upper", reference_up_lps=rot @ np.array([0.0, 0.0, -1.0]))
    np.testing.assert_allclose(rotated, rot @ base, atol=1e-11)


def test_g1_ambiguous_45deg_and_degenerate_clouds_fail_closed():
    # 45 deg tilted 3D slab: labio-palatal and occlusal axes tie at cos(45)=sin(45) -> fail closed.
    pts_45, _ = _proclined_anterior_segment(tilt_deg=45.0, jaw="upper")
    with pytest.raises(gp.GuidePipelineError):
        gp.occlusal_axis(pts_45, "upper")

    # Exact symmetric cube grid (all 3 eigenvalues identical) -> fail closed.
    g = np.linspace(-5.0, 5.0, 11)
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    cube = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    with pytest.raises(gp.GuidePipelineError):
        gp.occlusal_axis(cube, "lower")


def test_g1_strict_per_implant_catches_minority_reversed_implant():
    v_box, f_box = _make_box(-20.0, 20.0, -20.0, 20.0, -10.0, 0.0)
    f_open = f_box[2:]
    chk3 = gp.check_jaw_orientation(
        "lower", [[0, 0, -1], [0, 0, -1], [0, 0, 1]],
        model_vertices_lps=v_box, model_faces=f_open, strict_per_implant=True,
    )
    chk4 = gp.check_jaw_orientation(
        "lower", [[0, 0, -1], [0, 0, -1], [0, 0, -1], [0, 0, 1]],
        strict_per_implant=True,
    )
    assert chk3.status == "WARNING" and chk3.warning
    assert chk4.status == "WARNING" and chk4.warning
    # All-valid lower implants pass strict_per_implant=True.
    chk_ok = gp.check_jaw_orientation(
        "lower", [[0, 0, -1], [0, 0, -1], [0, 0, -1]], strict_per_implant=True,
    )
    assert chk_ok.status == "CONSISTENT" and not chk_ok.warning


def _four_tooth_blocks(tilt_deg: float, *, open_apical: bool):
    """4 separate 7 x 7.5 x 22 mm maxillary tooth blocks inclined by tilt_deg."""
    t = math.radians(tilt_deg)
    up = np.array([0.0, -math.sin(t), -math.cos(t)], dtype=np.float64)
    bl = np.array([0.0, math.cos(t), -math.sin(t)], dtype=np.float64)
    md = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    rot = np.column_stack([md, bl, up])
    if np.linalg.det(rot) < 0.0:
        bl = -bl
        rot = np.column_stack([md, bl, up])
    bv = np.array([
        [-3.5, -3.75, -11.0], [3.5, -3.75, -11.0], [3.5, 3.75, -11.0], [-3.5, 3.75, -11.0],
        [-3.5, -3.75, 11.0], [3.5, -3.75, 11.0], [3.5, 3.75, 11.0], [-3.5, 3.75, 11.0],
    ], dtype=np.float64)
    bf = np.array([
        [0, 2, 1], [0, 3, 2],  # -z apical cap
        [4, 5, 6], [4, 6, 7],  # +z occlusal cap
        [0, 1, 5], [0, 5, 4],
        [2, 3, 7], [2, 7, 6],
        [0, 4, 7], [0, 7, 3],
        [1, 2, 6], [1, 6, 5],
    ], dtype=np.int64)
    if open_apical:
        bf = bf[2:]
    vs, fs = [], []
    for idx, cx in enumerate((-11.25, -3.75, 3.75, 11.25)):
        vs.append(bv @ rot.T + cx * md)
        fs.append(bf + 8 * idx)
    return np.vstack(vs), np.vstack(fs), up


@pytest.mark.parametrize("tilt_deg,expect_no_ref", [
    (32.0, "WARNING"),
    (45.0, "UNKNOWN"),
    (48.0, "UNKNOWN"),
    (60.0, "UNKNOWN"),
])
def test_g1_steep_tilts_32_45_48_60_fail_closed_without_ref_and_recover_with_ref(
    tilt_deg, expect_no_ref, tmp_path
):
    bad = np.array([0.0, -math.sqrt(1.0 - 0.15**2), 0.15])
    for seed in range(25):
        pts, up_true = _proclined_anterior_segment(tilt_deg=tilt_deg, jaw="upper", seed=seed)
        chk = gp.check_jaw_orientation("upper", [bad], teeth_points_lps=pts, strict_per_implant=True)
        assert chk.status == expect_no_ref, (tilt_deg, seed, chk)
        assert chk.status != "CONSISTENT"
        # With explicit independent reference_up_lps=up_true, every angle recovers up_true and flags bad.
        if seed in (0, 7, 24):
            chk_bad_ref = gp.check_jaw_orientation("upper", [bad], teeth_points_lps=pts, reference_up_lps=up_true)
            chk_ok_ref = gp.check_jaw_orientation("upper", [-up_true], teeth_points_lps=pts, reference_up_lps=up_true)
            assert chk_bad_ref.status == "WARNING"
            assert chk_ok_ref.status == "CONSISTENT"
    if tilt_deg == 60.0:
        pts60, up60 = _proclined_anterior_segment(tilt_deg=60.0, jaw="upper", seed=42)
        with pytest.raises(gp.GuidePipelineError, match="UNKNOWN"):
            gp.run_guide_from_pose(
                [], [], platform_lps=(0.0, -10.0, 0.0), axis_lps=bad,
                diameter_mm=4.0, length_mm=10.0, teeth_points_lps=pts60,
                jaw="upper", output_dir=tmp_path / "no_ref_60",
            )
        with pytest.raises(gp.GuidePipelineError, match="xác nhận"):
            gp.run_guide_from_pose(
                [], [], platform_lps=(0.0, -10.0, 0.0), axis_lps=bad,
                diameter_mm=4.0, length_mm=10.0, teeth_points_lps=pts60,
                jaw="upper", output_dir=tmp_path / "with_ref_60", reference_up_lps=up60,
            )


def test_g1_four_tooth_blocks_open_closed_and_flipped_winding():
    bad = np.array([0.0, -math.sqrt(1.0 - 0.15**2), 0.15])
    for deg in (32.0, 45.0, 60.0, 75.0):
        v_o, f_o, up_o = _four_tooth_blocks(deg, open_apical=True)
        if deg <= 35.0:
            n_no_ref = gp.occlusal_axis(v_o, "upper", faces=f_o)
            assert float(np.linalg.norm(n_no_ref - up_o)) < 1e-12
        else:
            # Steep open mesh > 35 deg without independent reference_up_lps MUST fail closed.
            with pytest.raises(gp.GuidePipelineError):
                gp.occlusal_axis(v_o, "upper", faces=f_o)
        # With explicit independent reference_up_lps=up_o, recovers exact Stokes normal at every angle.
        n_o = gp.occlusal_axis(v_o, "upper", faces=f_o, reference_up_lps=up_o)
        assert float(np.linalg.norm(n_o - up_o)) < 1e-12
        # Inverted winding F[:, ::-1] MUST fail closed -> UNKNOWN (both with and without reference_up_lps).
        with pytest.raises(gp.GuidePipelineError):
            gp.occlusal_axis(v_o, "upper", faces=f_o[:, ::-1])
        chk_flip = gp.check_jaw_orientation("upper", [bad], teeth_points_lps=v_o, teeth_faces=f_o[:, ::-1])
        chk_flip_ref = gp.check_jaw_orientation(
            "upper", [bad], teeth_points_lps=v_o, teeth_faces=f_o[:, ::-1], reference_up_lps=up_o,
        )
        assert chk_flip.status == "UNKNOWN" and chk_flip_ref.status == "UNKNOWN"

    # Closed 4-tooth mesh at 60 deg: fail closed (UNKNOWN) without ref, recovers & flags bad with ref.
    v_c, f_c, up_c = _four_tooth_blocks(60.0, open_apical=False)
    chk_closed = gp.check_jaw_orientation("upper", [bad], teeth_points_lps=v_c, teeth_faces=f_c)
    assert chk_closed.status == "UNKNOWN"
    chk_closed_bad = gp.check_jaw_orientation(
        "upper", [bad], teeth_points_lps=v_c, teeth_faces=f_c, reference_up_lps=up_c,
    )
    chk_closed_ok = gp.check_jaw_orientation(
        "upper", [-up_c], teeth_points_lps=v_c, teeth_faces=f_c, reference_up_lps=up_c,
    )
    assert chk_closed_bad.status == "WARNING" and chk_closed_ok.status == "CONSISTENT"


# --------------------------------------------------------------------------- G-2 (P0)


@pytest.mark.parametrize("bad_affine", [
    np.zeros((4, 4)),
    np.diag([0.0, 0.0, 0.0, 1.0]),
    np.diag([1.0, 1.0, 0.0, 1.0]),
    np.diag([-1.0, 1.0, 1.0, 1.0]),
    np.diag([-0.2, 0.2, 0.2, 1.0]),
    np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [9.0, 8.0, 7.0, 1.0]]),
    np.array([[np.nan, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]),
])
def test_g2_bone_crest_height_rejects_degenerate_and_mirrored_affines(bad_affine):
    mask = np.zeros((10, 10, 10), dtype=bool)
    mask[4, 5, 5] = True
    poly = np.array([[-5.0, -5.0, 0.0], [5.0, -5.0, 0.0], [5.0, 5.0, 0.0], [-5.0, 5.0, 0.0]])
    site = gp.ArchSite(np.zeros(3), np.array([0.0, 0.0, 1.0]), 0.0, 20.0, 5.0, poly)
    with pytest.raises(gp.GuidePipelineError):
        gp.bone_crest_height(mask, bad_affine, site, window_mm=2.0)


def test_g2_bone_crest_height_anisotropic_solid_bone_and_se3_invariance():
    # Exact Round-2 GP-5 anisotropic counterexample: 2.0x2.0x0.2 mm solid bone, site at (1, 1, 0), window=1.3 mm.
    mask_dense = np.ones((10, 4, 4), dtype=bool)
    aff = np.array([
        [2.0, 0.0, 0.0, -2.0],
        [0.0, 2.0, 0.0, -2.0],
        [0.0, 0.0, 0.2, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)
    poly = np.array([[-5.0, -5.0, 0.0], [5.0, -5.0, 0.0], [5.0, 5.0, 0.0], [-5.0, 5.0, 0.0]])
    site = gp.ArchSite(np.array([1.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]), 0.0, 20.0, 5.0, poly)
    h_center = gp.bone_crest_height(mask_dense, aff, site, window_mm=1.3)
    assert h_center == pytest.approx(1.8, abs=1e-12)
    h_upper = gp.bone_crest_height(mask_dense, aff, site, window_mm=1.3, include_voxel_half_extent=True)
    assert h_upper == pytest.approx(1.9, abs=1e-12)

    # Thick-slice Z=2.0 mm half-extent test: center vs conservative surface crest.
    aff_thick_z = np.array([
        [0.2, 0.0, 0.0, 0.0],
        [0.0, 0.2, 0.0, 0.0],
        [0.0, 0.0, 2.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)
    site_z = gp.ArchSite(np.array([0.4, 0.4, 0.0]), np.array([0.0, 0.0, 1.0]), 0.0, 20.0, 5.0, poly)
    assert gp.bone_crest_height(mask_dense, aff_thick_z, site_z, window_mm=1.0) == pytest.approx(18.0, abs=1e-12)
    assert gp.bone_crest_height(mask_dense, aff_thick_z, site_z, window_mm=1.0, include_voxel_half_extent=True) == pytest.approx(19.0, abs=1e-12)

    # SE(3) invariance (arbitrary SO(3) rotation + ||t|| = 1000 mm) on anisotropic bone.
    rot = Rotation.from_euler("xyz", [37.0, -52.0, 114.0], degrees=True).as_matrix()
    t1000 = np.array([-500.0, 700.0, -509.90195136])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = rot, t1000
    aff_se3 = T @ aff
    site_se3 = gp.ArchSite(
        center_lps=rot @ site.center_lps + t1000,
        up_lps=rot @ site.up_lps,
        theta_deg=0.0, radius_mm=20.0, gap_width_mm=5.0,
        footprint_points_lps=poly @ rot.T + t1000,
    )
    h_se3 = gp.bone_crest_height(mask_dense, aff_se3, site_se3, window_mm=1.3)
    assert h_se3 == pytest.approx(h_center, abs=1e-11)
    h_se3_upper = gp.bone_crest_height(mask_dense, aff_se3, site_se3, window_mm=1.3, include_voxel_half_extent=True)
    assert h_se3_upper == pytest.approx(h_upper, abs=1e-11)

    for bad_w in (0.0, -1.0, float("nan"), float("inf"), True):
        with pytest.raises(gp.GuidePipelineError):
            gp.bone_crest_height(mask_dense, aff, site, window_mm=bad_w)


# --------------------------------------------------------------------------- G-3 (P1) & G-6 (P2)


def test_g3_g6_basis_singularity_free_right_handed_and_crop_cap_height_se3():
    cardinals = [
        [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0], [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0], [0.0, 0.0, -1.0],
        [0.0, -math.cos(1e-8), math.sin(1e-8)],
    ]
    rng = np.random.default_rng(58)
    random_dirs = rng.normal(size=(32, 3))
    random_dirs /= np.linalg.norm(random_dirs, axis=1, keepdims=True)
    for vec in [*cardinals, *random_dirs]:
        u = np.asarray(vec, dtype=np.float64)
        u /= np.linalg.norm(u)
        e1, e2 = gp._basis(u)
        assert np.all(np.isfinite(e1)) and np.all(np.isfinite(e2))
        assert np.linalg.norm(e1) == pytest.approx(1.0, abs=1e-12)
        assert np.linalg.norm(e2) == pytest.approx(1.0, abs=1e-12)
        assert abs(float(e1 @ u)) < 1e-12 and abs(float(e2 @ u)) < 1e-12 and abs(float(e1 @ e2)) < 1e-12
        det = float(np.linalg.det(np.column_stack([e1, e2, u])))
        assert det == pytest.approx(1.0, abs=1e-12)

    # Exact Round-2 GP-3 counterexample: crop_cap_height at up=[0,-1,0] vs rotated up=[0,0,1] + SE(3) ||t||=1000.
    u_y = np.array([0.0, -1.0, 0.0])
    poly = np.array([[-5.0, 0.0, -5.0], [5.0, 0.0, -5.0], [5.0, 0.0, 5.0], [-5.0, 0.0, 5.0]])
    site = gp.ArchSite(np.zeros(3), u_y, 0.0, 15.0, 5.0, poly)
    ang = math.radians(20.0)
    n_plane = np.array([0.0, -math.cos(ang), math.sin(ang)])
    v_dummy = np.array([
        [-4.0, 0.0, 0.0],
        [4.0, 0.0, 0.0],
        [0.0, -2.0 * math.cos(ang), 2.0 * math.sin(ang)],
        [0.0, 2.0 * math.cos(ang), -2.0 * math.sin(ang)],
    ], dtype=np.float64)
    f_dummy = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]], dtype=np.int64)
    roi = ios_close.CropROI(up_lps=tuple(n_plane), depth_mm=2.0)
    closed_v = np.vstack([v_dummy, [[0.0, -4.0 * math.tan(ang), -4.0]]])

    cap_y = gp.crop_cap_height(site, roi, v_dummy, f_dummy, closed_vertices_lps=closed_v)
    expect = 4.0 * math.tan(ang)
    assert cap_y == pytest.approx(expect, abs=1e-12)

    r90 = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
    t1000 = np.array([600.0, -800.0, 0.0])
    site_rot = gp.ArchSite(t1000, r90 @ u_y, 0.0, 15.0, 5.0, poly @ r90.T + t1000)
    roi_rot = ios_close.CropROI(up_lps=tuple(r90 @ n_plane), depth_mm=2.0)
    cap_rot = gp.crop_cap_height(site_rot, roi_rot, v_dummy @ r90.T + t1000, f_dummy,
                                 closed_vertices_lps=closed_v @ r90.T + t1000)
    assert cap_y == pytest.approx(cap_rot, abs=1e-12)


def test_g3_cap_height_and_footprint_levels_boundary_invariant_over_24_signed_rotations():
    signed_rots = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((-1.0, 1.0), repeat=3):
            mat = np.zeros((3, 3), dtype=np.float64)
            for row, col in enumerate(perm):
                mat[row, col] = signs[row]
            if round(float(np.linalg.det(mat))) == 1:
                signed_rots.append(mat)
    assert len(signed_rots) == 24

    ang = math.radians(20.0)
    n_plane = np.array([0.0, -math.cos(ang), math.sin(ang)], dtype=np.float64)
    u_y = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    poly = np.array([[-5.0, 0.0, -5.0], [5.0, 0.0, -5.0], [5.0, 0.0, 5.0], [-5.0, 0.0, 5.0]], dtype=np.float64)
    expect_h = 4.0 * math.tan(ang)
    rng = np.random.default_rng(258)
    rand_se3 = [
        (Rotation.random(random_state=rng).as_matrix(), rng.normal(size=3))
        for _ in range(16)
    ]
    rand_se3 = [(r, t / np.linalg.norm(t) * 1000.0) for r, t in rand_se3]

    for x_val, exp in ((4.99999999, expect_h), (5.0, expect_h), (5.00000001, 0.0)):
        vt = np.array([
            [-2.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [x_val, -4.0 * math.tan(ang), -4.0],
            2.0 * n_plane,
        ], dtype=np.float64)
        ft = np.array([[0, 1, 2], [0, 3, 1], [1, 3, 2], [2, 3, 0]], dtype=np.int64)
        vol = float(np.einsum("ij,ij->", vt[ft[:, 0]], np.cross(vt[ft[:, 1]], vt[ft[:, 2]])).sum() / 6.0)
        if vol < 0.0:
            ft = ft[:, ::-1].copy()
        validate_closed_mesh(vt, ft)
        for rot in signed_rots:
            site_r = gp.ArchSite(np.zeros(3), rot @ u_y, 0.0, 15.0, 5.0, poly @ rot.T)
            roi_r = ios_close.CropROI(up_lps=tuple(rot @ n_plane), depth_mm=2.0)
            got = gp.crop_cap_height(site_r, roi_r, vt @ rot.T, ft, closed_vertices_lps=vt @ rot.T)
            assert got == pytest.approx(exp, abs=1e-12), (x_val, got, exp)
        for rot, shift in rand_se3:
            site_s = gp.ArchSite(shift, rot @ u_y, 0.0, 15.0, 5.0, poly @ rot.T + shift)
            roi_s = ios_close.CropROI(up_lps=tuple(rot @ n_plane), depth_mm=2.0)
            got_s = gp.crop_cap_height(site_s, roi_s, vt @ rot.T + shift, ft, closed_vertices_lps=vt @ rot.T + shift)
            assert got_s == pytest.approx(exp, abs=1e-11), (x_val, got_s, exp)

    # Same closed-boundary convention in footprint_with_levels at x = 5.0 across all 24 signed rotations.
    prm = gp.default_arch_site_params()
    v_edge = np.array([[0.0, 0.0, 0.0], [5.0, -3.5, 0.0]], dtype=np.float64)  # height along u_y=[0,-1,0] is +3.5 mm
    for rot in signed_rots:
        site_r = gp.ArchSite(np.zeros(3), rot @ u_y, 0.0, 15.0, 5.0, poly @ rot.T)
        _, _, lv = gp.footprint_with_levels(site_r, v_edge @ rot.T, 3.2, prm)
        assert lv["occlusal_extreme_h"] == pytest.approx(3.5, abs=1e-12)


# --------------------------------------------------------------------------- G-4 (P1), G-6 (P2), G-7 (P2)


def test_g4_g6_g7_site_from_pose_and_find_arch_site_simple_ccw_and_fail_closed():
    rng = np.random.default_rng(7)
    ang = rng.uniform(-2.2, 2.2, 2000)
    rad = rng.uniform(18.0, 22.0, 2000)
    teeth = np.column_stack([rad * np.sin(ang), -rad * np.cos(ang), rng.uniform(-3.0, 3.0, 2000)])
    prm = gp.default_arch_site_params()

    # G-4: r_g=5.5 mm, implant_diameter=5.0, arch_margin=16.0 -> would sweep 385 deg without clamp.
    prm_wide = replace(prm, implant_diameter_mm=5.0, arch_margin_mm=16.0)
    plat_near = teeth.mean(axis=0) + np.array([0.0, -5.5, 0.0])
    site = gp.site_from_pose(teeth, prm_wide, [0.0, 0.0, 1.0], plat_near)
    e1, e2 = gp._basis(site.up_lps)
    uv = np.column_stack([(site.footprint_points_lps - site.center_lps) @ e1,
                          (site.footprint_points_lps - site.center_lps) @ e2])
    _validate_polygon(uv)
    signed_area = 0.5 * float(np.sum(uv[:, 0] * np.roll(uv[:, 1], -1) - np.roll(uv[:, 0], -1) * uv[:, 1]))
    assert signed_area > 0.0

    # G-4 on find_arch_site with huge arch_margin_mm (would also wrap >360 deg).
    keep = ~((np.degrees(ang) > 40.0) & (np.degrees(ang) < 55.0))
    teeth_gap = teeth[keep]
    prm_huge_margin = replace(prm, arch_margin_mm=120.0)
    site_gap = gp.find_arch_site(teeth_gap, prm_huge_margin, [0.0, 0.0, 1.0])
    uv_gap = np.column_stack([(site_gap.footprint_points_lps - site_gap.center_lps) @ e1,
                              (site_gap.footprint_points_lps - site_gap.center_lps) @ e2])
    _validate_polygon(uv_gap)
    area_gap = 0.5 * float(np.sum(uv_gap[:, 0] * np.roll(uv_gap[:, 1], -1) - np.roll(uv_gap[:, 0], -1) * uv_gap[:, 1]))
    assert area_gap > 0.0

    # G-6: negative / zero / NaN band_half_width_mm, arch_margin_mm, implant_diameter_mm fail closed.
    plat_ok = teeth.mean(axis=0) + np.array([0.0, -18.0, 0.0])
    for bad_kw in (
        {"band_half_width_mm": -4.0},
        {"band_half_width_mm": 0.0},
        {"band_half_width_mm": float("nan")},
        {"arch_margin_mm": -1.0},
        {"implant_diameter_mm": 0.0},
        {"implant_diameter_mm": -3.0},
        {"arc_step_deg": 0.0},
    ):
        with pytest.raises(gp.GuidePipelineError):
            gp.site_from_pose(teeth, replace(prm, **bad_kw), [0.0, 0.0, 1.0], plat_ok)
    for bad_find_kw in (
        {"band_half_width_mm": -4.0},
        {"implant_diameter_mm": -1.0},
        {"implant_diameter_mm": 0.0},
        {"implant_diameter_mm": float("nan")},
    ):
        with pytest.raises(gp.GuidePipelineError):
            gp.find_arch_site(teeth_gap, replace(prm, **bad_find_kw), [0.0, 0.0, 1.0])
    # research_sleeve_input also raises GuidePipelineError (never raw DecisionError) on bad diameter/length.
    for bad_sl_kw in ({"implant_diameter_mm": -1.0}, {"implant_diameter_mm": 0.0}, {"implant_length_mm": 0.0}):
        with pytest.raises(gp.GuidePipelineError):
            gp.research_sleeve_input(site_gap, 1.0, 5.0, replace(prm, **bad_sl_kw))

    # G-7: NaN / Inf platform_lps raises GuidePipelineError (never raw ValueError).
    for bad_plat in ([float("nan"), 0.0, 0.0], [0.0, float("inf"), 0.0]):
        with pytest.raises(gp.GuidePipelineError):
            gp.site_from_pose(teeth, prm, [0.0, 0.0, 1.0], bad_plat)


def test_g7_run_guide_from_pose_rejects_saved_input_without_catalog_review(tmp_path):
    plan = ImplantPlan("standard", 4.0, 10.0, (0.0, -18.0, 0.0), (0.0, 0.0, -1.0), "none")
    sleeve = gp.SleeveInput(plan, SleeveSpec(3.0, 8.0, 5.0, 2.0))
    with pytest.raises(gp.GuidePipelineError, match="catalog_review"):
        gp.run_guide_from_pose(
            [], [],
            platform_lps=plan.platform_lps, axis_lps=plan.axis_lps,
            diameter_mm=4.0, length_mm=10.0,
            teeth_points_lps=None, jaw="lower",
            output_dir=tmp_path / "out",
            saved_input=sleeve, catalog_review=None, kit=None,
        )
    assert not (tmp_path / "out").exists()


# --------------------------------------------------------------------------- G-5 (P1)


def test_g5_auto_windows_bsr_implant_fdi_frame_lps_and_positive_up_axis(guide_inputs):  # noqa: F811
    vertices, faces, _, params = guide_inputs
    params.pop("windows")

    # 1. Non-framed tooth: check that AutoWindows passes up_axis_lps = +up = -check.direction
    #    (upper jaw insertion = (0,0,+1) => occlusal +up = (0,0,-1), NOT inverted (0,0,+1)!),
    #    and uses BSR implant_fdi with ZERO DeprecationWarning.
    teeth_no_frame = (
        gw.ToothLandmarks(16, (-1.1, 0.0, -1.1), (1.1, 0.0, -1.1)),
        gw.ToothLandmarks(15, (1.5, 0.0, -1.1), (3.5, 0.0, -1.1)),
        gw.ToothLandmarks(14, (4.0, 0.0, -1.1), (6.0, 0.0, -1.1)),
        gw.ToothLandmarks(13, (6.5, 0.0, -1.1), (8.5, 0.0, -1.1)),
    )
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        prepared = gp.run_guide_pipeline(
            vertices, faces,
            auto_windows=gp.AutoWindows(teeth_no_frame, implant_fdi=(13,)),
            prepare_only=True,
            **params,
        )
    dep_warnings = [w for w in rec if issubclass(w.category, DeprecationWarning)]
    assert len(dep_warnings) == 0, f"unexpected DeprecationWarning: {dep_warnings}"
    assert prepared.metadata["auto_windows"]["implant_fdi"] == (13,)
    assert prepared.metadata["auto_windows"]["start_index"] is None
    assert prepared.metadata["auto_windows"]["selected_fdi"] == (16,)
    # Window matrix Y column must point along occlusal +up = -insertion = (0, 0, -1).
    win_m = prepared.guide.windows[0].matrix_lps
    np.testing.assert_allclose(win_m[:3, 0], [1.0, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(win_m[:3, 1], [0.0, 0.0, -1.0], atol=1e-12)
    np.testing.assert_allclose(win_m[:3, 2], [0.0, 1.0, 0.0], atol=1e-12)

    # 2. Framed tooth: BSR ToothLandmarks.frame_lps (BSP!0x140b53a30) is active via AutoWindows!
    #    For tooth 16 (ordinal=2, not in group {3,4,11,12}), delta=1.5, c=1.0, size=(1.98, 7.25, 4.5):
    #    local offset = (0, 1.5 - 3.625, 2.25 - 1.0) = (0, -2.125, +1.25).
    #    Orient frame with local X=[1,0,0], Y=[0,0,-1] (+up), Z=[0,1,0] (det=+1) so window Y spans lid Z
    #    and frame[:3,3] + frame[:3,:3] @ (0, -2.125, 1.25) lands at (0.0, 0.0, -1.1)!
    frame = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, -1.25],
        [0.0, -1.0, 0.0, -3.225],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)
    teeth_framed = (
        gw.ToothLandmarks(16, (-1.1, 0.0, -1.1), (1.1, 0.0, -1.1), frame_lps=frame),
        gw.ToothLandmarks(15, (1.5, 0.0, -1.1), (3.5, 0.0, -1.1)),
        gw.ToothLandmarks(14, (4.0, 0.0, -1.1), (6.0, 0.0, -1.1)),
        gw.ToothLandmarks(13, (6.5, 0.0, -1.1), (8.5, 0.0, -1.1)),
    )
    with warnings.catch_warnings(record=True) as rec2:
        warnings.simplefilter("always")
        prep_framed = gp.run_guide_pipeline(
            vertices, faces,
            auto_windows=gp.AutoWindows(teeth_framed, implant_fdi=(13,)),
            prepare_only=True,
            **params,
        )
    assert not [w for w in rec2 if issubclass(w.category, DeprecationWarning)]
    assert prep_framed.metadata["auto_windows"]["bsr_placed_fdi"] == (16,)
    np.testing.assert_allclose(prep_framed.guide.windows[0].matrix_lps[:3, 3], [0.0, 0.0, -1.1], atol=1e-12)


# --------------------------------------------------------------------------- AUDIT-V258R regressions


def _anterior_gap_cloud(
    tilt_deg: float, *, seed: int = 42, gap_lo: float = 4.2, gap_hi: float = 12.0, bl: float = 7.0, h: float = 17.0,
):
    rng = np.random.default_rng(seed)
    th = math.radians(tilt_deg)
    up = np.array([0.0, -math.sin(th), -math.cos(th)], dtype=np.float64)
    bl_v = np.array([0.0, math.cos(th), -math.sin(th)], dtype=np.float64)
    md = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    side = rng.choice([-1.0, 1.0], 2000)
    u = side * rng.uniform(gap_lo, gap_hi, 2000)
    v = rng.uniform(-0.5 * bl, 0.5 * bl, 2000)
    w = rng.uniform(-0.5 * h, 0.5 * h, 2000)
    return u[:, None] * md + v[:, None] * bl_v + w[:, None] * up, up


def _anterior_gap_closed_mesh(
    tilt_deg: float, *, gap_lo: float = 5.5, gap_hi: float = 13.5, bl: float = 7.5, h: float = 22.0,
):
    th = math.radians(tilt_deg)
    up = np.array([0.0, -math.sin(th), -math.cos(th)], dtype=np.float64)
    bl_v = np.array([0.0, math.cos(th), -math.sin(th)], dtype=np.float64)
    md = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    rot = np.column_stack([md, bl_v, up])
    if np.linalg.det(rot) < 0.0:
        bl_v = -bl_v
        rot = np.column_stack([md, bl_v, up])
    v1, f1 = _make_box(-gap_hi, -gap_lo, -0.5 * bl, 0.5 * bl, -0.5 * h, 0.5 * h)
    v2, f2 = _make_box(gap_lo, gap_hi, -0.5 * bl, 0.5 * bl, -0.5 * h, 0.5 * h)
    verts = np.vstack([v1, v2]) @ rot.T
    faces = np.vstack([f1, f2 + len(v1)])
    validate_closed_mesh(verts[:8], f1)
    validate_closed_mesh(verts[8:], f1)
    return verts, faces, up


def test_g1_anterior_gap_roi_32_to_75_cloud_and_closed_mesh_never_false_consistent(guide_inputs):  # noqa: F811
    """AUDIT-V258R P0-1a: single-tooth edentulous gap ROI must never spoof _is_hollow_dental_arch."""
    bad = np.array([0.0, -math.sqrt(1.0 - 0.15**2), 0.15], dtype=np.float64)
    for deg in (32.0, 45.0, 48.0, 60.0, 75.0):
        # 1. Point cloud gap 8.4 mm (|x| in [4.2, 12], BL=7, H=17) across 25 seeds.
        for seed in range(25):
            pts, up = _anterior_gap_cloud(deg, seed=seed)
            chk = gp.check_jaw_orientation("upper", [bad], teeth_points_lps=pts, strict_per_implant=True)
            assert chk.status == ("WARNING" if deg == 32.0 else "UNKNOWN"), (deg, seed, chk)
            assert chk.status != "CONSISTENT"
        chk_ref_bad = gp.check_jaw_orientation("upper", [bad], teeth_points_lps=pts, reference_up_lps=up)
        chk_ref_ok = gp.check_jaw_orientation("upper", [-up], teeth_points_lps=pts, reference_up_lps=up)
        assert chk_ref_bad.status == "WARNING" and chk_ref_ok.status == "CONSISTENT"

        # 2. Watertight closed mesh gap 11 mm (|x| in [5.5, 13.5], BL=7.5, H=22).
        v_g, f_g, up_g = _anterior_gap_closed_mesh(deg)
        chk_m = gp.check_jaw_orientation(
            "upper", [bad], teeth_points_lps=v_g, teeth_faces=f_g, strict_per_implant=True,
        )
        assert (chk_m.status in ("WARNING", "UNKNOWN")) if deg == 32.0 else (chk_m.status == "UNKNOWN"), (deg, chk_m)
        chk_m_ref_bad = gp.check_jaw_orientation(
            "upper", [bad], teeth_points_lps=v_g, teeth_faces=f_g, reference_up_lps=up_g,
        )
        chk_m_ref_ok = gp.check_jaw_orientation(
            "upper", [-up_g], teeth_points_lps=v_g, teeth_faces=f_g, reference_up_lps=up_g,
        )
        assert chk_m_ref_bad.status == "WARNING" and chk_m_ref_ok.status == "CONSISTENT"

    # 3. Oversized coronal gap ROI (38 x 50 mm, > 35 mm span) at 60 deg still fails closed (not a U-arch).
    pts_big, _ = _anterior_gap_cloud(60.0, seed=7, gap_lo=10.0, gap_hi=25.0, bl=7.0, h=38.0)
    assert gp.check_jaw_orientation("upper", [bad], teeth_points_lps=pts_big, strict_per_implant=True).status == "UNKNOWN"

    # 4. End-to-end run_guide_pipeline blocks reversed implant on 60 deg gap ROI and exports NO guide.stl.
    vertices, faces, _, params = guide_inputs
    pts_gap60, _ = _anterior_gap_cloud(60.0, seed=42)
    orig_sleeve = params["sleeves"][0]
    bad_plan = replace(orig_sleeve.plan, axis_lps=tuple(float(c) for c in bad))
    params["sleeves"] = (replace(orig_sleeve, plan=bad_plan),)
    params["catalog_review"] = None
    with pytest.raises(gp.GuidePipelineError, match="UNKNOWN"):
        gp.run_guide_pipeline(
            vertices, faces, teeth_points_lps=pts_gap60, prepare_only=False, **params,
        )
    assert not (params["output_dir"] / "guide.stl").exists()


def test_g1_stepped_disk_flipped_and_open_occlusal_fail_closed():
    """AUDIT-V258R P0-1b: flipped stepped single-patch open disk and open_occlusal=True fail closed -> UNKNOWN."""
    bad = np.array([0.0, -math.sqrt(1.0 - 0.15**2), 0.15], dtype=np.float64)

    # 1. Single-patch connected manifold disk (chi=1) with low posterior table + 5 raised anterior strips.
    nx, ny = 29, 25
    xs = np.linspace(-10.0, 10.0, nx)
    ys = np.linspace(-10.0, 10.0, ny)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    Z = 1.8 * np.exp(-((X / 12.0) ** 2 + (Y / 12.0) ** 2))
    for cx in (-8.0, -4.0, 0.0, 4.0, 8.0):
        Z[(Y < -4.0) & (np.abs(X - cx) < 0.9)] = 20.0
    v_loc = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    f_list = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            v00, v10, v11, v01 = i * ny + j, (i + 1) * ny + j, (i + 1) * ny + j + 1, i * ny + j + 1
            f_list.append([v00, v10, v11])
            f_list.append([v00, v11, v01])
    f_sd = np.asarray(f_list, dtype=np.int64)
    th = math.radians(32.0)
    up_sd = np.array([0.0, -math.sin(th), -math.cos(th)], dtype=np.float64)
    bl_sd = np.array([0.0, math.cos(th), -math.sin(th)], dtype=np.float64)
    md_sd = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    rot_sd = np.column_stack([md_sd, bl_sd, up_sd])
    if np.linalg.det(rot_sd) < 0.0:
        bl_sd = -bl_sd
        rot_sd = np.column_stack([md_sd, bl_sd, up_sd])
    v_sd = v_loc @ rot_sd.T
    assert gp.check_jaw_orientation("upper", [bad], teeth_points_lps=v_sd, teeth_faces=f_sd[:, ::-1]).status == "UNKNOWN"
    assert gp.check_jaw_orientation(
        "upper", [bad], teeth_points_lps=v_sd, teeth_faces=f_sd[:, ::-1], reference_up_lps=up_sd,
    ).status == "UNKNOWN"

    # 2. Four tooth blocks open at occlusal face (FOV truncation): BOTH normal and double-inverted flip fail closed!
    for deg in (32.0, 45.0, 60.0, 75.0):
        v_c, f_c, up_o = _four_tooth_blocks(deg, open_apical=False)
        keep = np.ones(len(f_c), dtype=bool)
        for k in range(4):
            keep[12 * k + 2] = False
            keep[12 * k + 3] = False
        f_oo = f_c[keep]
        for f_test in (f_oo, f_oo[:, ::-1]):
            with pytest.raises(gp.GuidePipelineError):
                gp.occlusal_axis(v_c, "upper", faces=f_test)
            with pytest.raises(gp.GuidePipelineError):
                gp.occlusal_axis(v_c, "upper", faces=f_test, reference_up_lps=up_o)
            assert gp.check_jaw_orientation("upper", [bad], teeth_points_lps=v_c, teeth_faces=f_test).status == "UNKNOWN"
            assert gp.check_jaw_orientation(
                "upper", [bad], teeth_points_lps=v_c, teeth_faces=f_test, reference_up_lps=up_o,
            ).status == "UNKNOWN"


def test_g6b_pose_diameter_and_length_reject_invalid_and_bool_with_guide_pipeline_error(tmp_path):
    """AUDIT-V258R P2 G-6b: sleeve_input_for_pose & run_guide_from_pose fail closed with GuidePipelineError."""
    prm = gp.default_arch_site_params()
    g = np.linspace(-10.0, 10.0, 21)
    X, Y = np.meshgrid(g, g)
    v_plane = np.column_stack([X.ravel(), Y.ravel(), np.full(X.size, 6.0)])
    f_dummy = np.array([[0, 1, 2]], dtype=np.int64)
    invalid_vals = (-1.0, 0.0, float("nan"), float("inf"), float("-inf"), True, False)
    for val in invalid_vals:
        for d_mm, l_mm in ((val, 10.0), (4.0, val)):
            with pytest.raises(gp.GuidePipelineError):
                gp.sleeve_input_for_pose((0.0, 0.0, 0.0), (0.0, 0.0, -1.0), d_mm, l_mm, v_plane, prm)
            with pytest.raises(gp.GuidePipelineError):
                gp.run_guide_from_pose(
                    v_plane, f_dummy, platform_lps=(0.0, 0.0, 0.0), axis_lps=(0.0, 0.0, -1.0),
                    diameter_mm=d_mm, length_mm=l_mm, teeth_points_lps=v_plane,
                    jaw="lower", output_dir=tmp_path / "invalid_pose_dim",
                )
    # Also ensure bool diameter_mm=True cannot match saved_input.plan.diameter_mm == 1.0.
    saved = gp.SleeveInput(
        ImplantPlan("standard", 1.0, 10.0, (0.0, 0.0, 0.0), (0.0, 0.0, -1.0), "none"),
        SleeveSpec(3.0, 5.0, 8.0, 4.0),
    )
    with pytest.raises(gp.GuidePipelineError):
        gp.run_guide_from_pose(
            v_plane, f_dummy, platform_lps=(0.0, 0.0, 0.0), axis_lps=(0.0, 0.0, -1.0),
            diameter_mm=True, length_mm=10.0, teeth_points_lps=v_plane,
            jaw="lower", output_dir=tmp_path / "bool_saved_dim", saved_input=saved,
        )


# --------------------------------------------------------------------------- AUDIT-V258R2 regressions


def _rot_x(deg: float) -> np.ndarray:
    t = math.radians(deg)
    return np.array([[1.0, 0.0, 0.0], [0.0, math.cos(t), -math.sin(t)], [0.0, math.sin(t), math.cos(t)]], dtype=np.float64)


def _rot_y(deg: float) -> np.ndarray:
    t = math.radians(deg)
    return np.array([[math.cos(t), 0.0, math.sin(t)], [0.0, 1.0, 0.0], [-math.sin(t), 0.0, math.cos(t)]], dtype=np.float64)


def test_g1_r2_p0_curved_gap_closed_6teeth_crown_bar3_coronal_u_fail_closed_and_block_stl(guide_inputs):  # noqa: F811
    """AUDIT-V258R2 P0: all 4 curved/short/bar/coronal-U 60-75 deg counterexamples fail closed with 0 guide.stl."""
    bad = np.array([0.0, -math.sqrt(1.0 - 0.15**2), 0.15], dtype=np.float64)
    bad_roll = np.array([-math.sqrt(1.0 - 0.15**2), 0.0, 0.15], dtype=np.float64)
    vertices, faces, _, base_params = guide_inputs
    orig_sleeve = base_params["sleeves"][0]

    def assert_blocks_stl(sub_name: str, teeth_pts, axis_vec, teeth_f=None):
        p = dict(base_params)
        p["output_dir"] = base_params["output_dir"].parent / f"r2_{sub_name}"
        p["sleeves"] = (replace(orig_sleeve, plan=replace(orig_sleeve.plan, axis_lps=tuple(float(c) for c in axis_vec))),)
        p["catalog_review"] = None
        with pytest.raises(gp.GuidePipelineError, match="UNKNOWN"):
            gp.run_guide_pipeline(
                vertices, faces, teeth_points_lps=teeth_pts, teeth_faces=teeth_f, prepare_only=False, **p,
            )
        assert not (p["output_dir"] / "guide.stl").exists()

    # 1. Curved partial arch cloud around anterior gap (R=22, phi in +- [12, 82] deg, BL=7, H=17) across 45..75 deg.
    for deg in (45.0, 48.0, 60.0, 75.0):
        rx = _rot_x(-deg)
        up_true = rx @ np.array([0.0, 0.0, -1.0])
        for seed in range(25):
            rng = np.random.default_rng(seed)
            side = rng.choice([-1.0, 1.0], 2000)
            th = np.radians(side * rng.uniform(12.0, 82.0, 2000))
            rr = 22.0 + rng.uniform(-3.5, 3.5, 2000)
            pts = np.column_stack([rr * np.sin(th), -rr * np.cos(th), rng.uniform(-8.5, 8.5, 2000)]) @ rx.T
            chk = gp.check_jaw_orientation("upper", [bad], teeth_points_lps=pts, strict_per_implant=True)
            assert chk.status == "UNKNOWN", (deg, seed, chk)
        assert gp.check_jaw_orientation("upper", [bad], teeth_points_lps=pts, reference_up_lps=up_true).status == "WARNING"
        assert gp.check_jaw_orientation("upper", [-up_true], teeth_points_lps=pts, reference_up_lps=up_true).status == "CONSISTENT"
        if deg == 60.0:
            assert_blocks_stl("curved_gap60", pts, bad)

    # 2. Watertight closed 6-tooth curved mesh (7x7x17 mm, R=22) at 60/75 deg.
    for deg in (60.0, 75.0):
        rx = _rot_x(-deg)
        up_true = rx @ np.array([0.0, 0.0, -1.0])
        vs, fs = [], []
        for idx, d in enumerate((-70.0, -48.0, -26.0, 26.0, 48.0, 70.0)):
            td = math.radians(d)
            bv, bf = _make_box(-3.5, 3.5, -3.5, 3.5, -8.5, 8.5)
            rz = np.array([[math.cos(td), -math.sin(td), 0.0], [math.sin(td), math.cos(td), 0.0], [0.0, 0.0, 1.0]])
            cen = np.array([22.0 * math.sin(td), -22.0 * math.cos(td), 0.0])
            vs.append((bv @ rz.T + cen) @ rx.T)
            fs.append(bf + 8 * idx)
        v6, f6 = np.vstack(vs), np.vstack(fs)
        validate_closed_mesh(v6[:8], f6[:12])
        assert gp.check_jaw_orientation("upper", [bad], teeth_points_lps=v6, teeth_faces=f6, strict_per_implant=True).status == "UNKNOWN"
        assert gp.check_jaw_orientation("upper", [bad], teeth_points_lps=v6, teeth_faces=f6, reference_up_lps=up_true).status == "WARNING"
        assert gp.check_jaw_orientation("upper", [-up_true], teeth_points_lps=v6, teeth_faces=f6, reference_up_lps=up_true).status == "CONSISTENT"
        if deg == 60.0:
            assert_blocks_stl("closed_6teeth60", v6, bad, teeth_f=f6)

    # 3. Short crown segment (30x11.5x7.5 & 30x15x7.5) and 3-tooth bars (25x8x10 & square 25x8x8) at 60/75 deg.
    for deg in (60.0, 75.0):
        rx, ry = _rot_x(-deg), _rot_y(deg)
        cases = (
            ("crown_11p5", (15.0, 5.75, 3.75), rx, bad),
            ("crown_15", (15.0, 7.5, 3.75), rx, bad),
            ("bar3_10", (12.5, 4.0, 5.0), ry, bad_roll),
            ("bar3_sq8", (12.5, 4.0, 4.0), ry, bad_roll),
        )
        for cname, dims, rot_m, b_ax in cases:
            for seed in range(20):
                rng = np.random.default_rng(seed)
                pts = np.column_stack([
                    rng.uniform(-dims[0], dims[0], 2000),
                    rng.uniform(-dims[1], dims[1], 2000),
                    rng.uniform(-dims[2], dims[2], 2000),
                ]) @ rot_m.T
                assert gp.check_jaw_orientation("upper", [b_ax], teeth_points_lps=pts, strict_per_implant=True).status == "UNKNOWN"
            if deg == 60.0:
                assert_blocks_stl(f"{cname}_60", pts, b_ax)

    # 4. Coronal U-shape with apical bone bridge (r in [16, 21], phi in [-0.78pi, 0.78pi], BL=7) at 60/75 deg.
    for deg in (60.0, 75.0):
        rx = _rot_x(-deg)
        up_true = rx @ np.array([0.0, 0.0, -1.0])
        for seed in range(25):
            rng = np.random.default_rng(seed)
            th = rng.uniform(-0.78 * math.pi, 0.78 * math.pi, 2500)
            rr = rng.uniform(16.0, 21.0, 2500)
            pts_u = np.column_stack([rr * np.sin(th), rng.uniform(-3.5, 3.5, 2500), -rr * np.cos(th)]) @ rx.T
            assert gp.check_jaw_orientation("upper", [bad], teeth_points_lps=pts_u, strict_per_implant=True).status == "UNKNOWN"
        assert gp.check_jaw_orientation("upper", [bad], teeth_points_lps=pts_u, reference_up_lps=up_true).status == "WARNING"
        assert gp.check_jaw_orientation("upper", [-up_true], teeth_points_lps=pts_u, reference_up_lps=up_true).status == "CONSISTENT"
        if deg == 60.0:
            assert_blocks_stl("coronal_u60", pts_u, bad)


def test_g1_r2_p1_upright_0deg_ap_gt_lr_kennedy_ii_and_front_half_consistent():
    """AUDIT-V258R2 P1: upright 0 deg AP>LR arch, Kennedy II arch, and front-half arch stay CONSISTENT."""
    rng = np.random.default_rng(2027)

    # 1. Narrow AP > LR horseshoe (44 x 54 x 14 mm) and deep (40 x 58 x 14 mm).
    n1, n2 = 1500, 1500
    th1 = rng.uniform(-0.5 * math.pi, 0.5 * math.pi, n1)
    s2 = rng.choice([-1.0, 1.0], n2)
    ap_lr = np.vstack([
        np.column_stack([rng.uniform(19.0, 22.0, n1) * np.sin(th1), -rng.uniform(19.0, 22.0, n1) * np.cos(th1) - 5.0, rng.uniform(-7.0, 7.0, n1)]),
        np.column_stack([s2 * rng.uniform(19.0, 22.0, n2), rng.uniform(-5.0, 27.0, n2), rng.uniform(-7.0, 7.0, n2)]),
    ])
    ap_deep = np.vstack([
        np.column_stack([rng.uniform(17.0, 20.0, n1) * np.sin(th1), -rng.uniform(17.0, 20.0, n1) * np.cos(th1) - 9.0, rng.uniform(-7.0, 7.0, n1)]),
        np.column_stack([s2 * rng.uniform(17.0, 20.0, n2), rng.uniform(-9.0, 29.0, n2), rng.uniform(-7.0, 7.0, n2)]),
    ])

    # 2. Kennedy Class II unilateral arch (phi in [-0.30*pi, +0.82*pi]).
    th_k2 = rng.uniform(-0.30 * math.pi, 0.82 * math.pi, 3000)
    r_k2 = 24.0 + rng.uniform(-3.0, 3.0, 3000)
    k2 = np.column_stack([r_k2 * np.sin(th_k2), -r_k2 * np.cos(th_k2), rng.uniform(-8.0, 8.0, 3000)])

    # 3. Front-half arch y <= P50(y) (bilateral posterior edentulous / moderate FOV).
    th_f = np.radians(rng.uniform(-120.0, 120.0, 4000))
    r_f = 25.0 + rng.uniform(-3.0, 3.0, 4000)
    full_arch = np.column_stack([r_f * np.sin(th_f), -r_f * np.cos(th_f), rng.uniform(-8.0, 8.0, 4000)])
    front50 = full_arch[full_arch[:, 1] <= np.percentile(full_arch[:, 1], 50.0)]

    for pts in (ap_lr, ap_deep, k2, front50):
        for jaw, good_ax, rev_ax, expect_up in (
            ("lower", (0.0, 0.0, -1.0), (0.0, 0.0, 1.0), np.array([0.0, 0.0, 1.0])),
            ("upper", (0.0, 0.0, 1.0), (0.0, 0.0, -1.0), np.array([0.0, 0.0, -1.0])),
        ):
            chk_ok = gp.check_jaw_orientation(jaw, [good_ax], teeth_points_lps=pts)
            chk_bad = gp.check_jaw_orientation(jaw, [rev_ax], teeth_points_lps=pts)
            assert chk_ok.status == "CONSISTENT" and not chk_ok.warning
            assert chk_bad.status == "WARNING" and chk_bad.warning
            assert float(np.asarray(chk_ok.occlusal_up_lps) @ expect_up) > math.cos(math.radians(3.0))

    # SE(3) invariance (||t|| = 1000 mm) on Kennedy II curved arch with reference_up_lps.
    rot = Rotation.from_euler("xyz", [55.0, -40.0, 110.0], degrees=True).as_matrix()
    t1000 = np.array([600.0, -700.0, 387.2983346207417])
    up0 = gp.occlusal_axis(k2, "lower")
    up_se3 = gp.occlusal_axis(k2 @ rot.T + t1000, "lower", reference_up_lps=rot @ up0)
    np.testing.assert_allclose(up_se3, rot @ up0, atol=1e-11)


def test_g1_r2_defense_in_depth_run_guide_pipeline_blocks_flipped_open_ios(guide_inputs):  # noqa: F811
    """run_guide_pipeline cross-checks open IOS Stokes normal & outward winding before exporting guide.stl."""
    vertices, faces, cap, params = guide_inputs
    open_flipped = faces[~cap][:, ::-1]
    with pytest.raises(gp.GuidePipelineError):
        gp.run_guide_pipeline(vertices, open_flipped, prepare_only=False, **params)
    assert not (params["output_dir"] / "guide.stl").exists()


# --------------------------------------------------------------------------- AUDIT-V258R3 regressions


def test_g1_r3_p0_bilateral_post_closed4_molar_palate_coronal_u_block_stl_closed_and_open_ios(guide_inputs):  # noqa: F811
    """AUDIT-V258R3 P0: all 4 new counterexamples fail closed (0 guide.stl on both closed model & open IOS),
    Layer 2 45-deg cone gate mathematically blocks bad even with refZ, and Layer 1 blocks >25-deg IOS/CBCT mismatch."""
    bad = np.array([0.0, -math.sqrt(1.0 - 0.15**2), 0.15], dtype=np.float64)
    vertices, faces, cap, base_params = guide_inputs
    open_faces = faces[~cap]
    orig_sleeve = base_params["sleeves"][0]

    def assert_blocks_both_modes(tag: str, teeth_pts, teeth_f=None, axis_vec=bad, ref_up=None):
        for mode_name, f_use in (("closed", faces), ("open_ios", open_faces)):
            p = dict(base_params)
            p["output_dir"] = base_params["output_dir"].parent / f"r3_{tag}_{mode_name}"
            p["sleeves"] = (replace(orig_sleeve, plan=replace(orig_sleeve.plan, axis_lps=tuple(float(c) for c in axis_vec))),)
            p["catalog_review"] = None
            with pytest.raises(gp.GuidePipelineError):
                gp.run_guide_pipeline(
                    vertices, f_use, teeth_points_lps=teeth_pts, teeth_faces=teeth_f,
                    reference_up_lps=ref_up, prepare_only=False, **p,
                )
            assert not (p["output_dir"] / "guide.stl").exists()

    # 1. Bilateral posterior teeth missing anterior (x in +-[14,21], y in [-10,10], H=10) at 60/75 deg.
    for deg in (60.0, 75.0):
        rx = _rot_x(-deg)
        for seed in range(25):
            rng = np.random.default_rng(seed)
            side = rng.choice([-1.0, 1.0], 2000)
            pts = np.column_stack([
                side * rng.uniform(14.0, 21.0, 2000),
                rng.uniform(-10.0, 10.0, 2000),
                rng.uniform(-5.0, 5.0, 2000),
            ]) @ rx.T
            assert gp.check_jaw_orientation("upper", [bad], teeth_points_lps=pts, strict_per_implant=True).status == "UNKNOWN"
        assert_blocks_both_modes(f"bilat_{int(deg)}", pts)

    # 2. Watertight closed 4 posterior blocks (7x8x10 mm at (+-17.5, +-6.0)) at 60/75 deg.
    for deg in (60.0, 75.0):
        rx = _rot_x(-deg)
        vs, fs = [], []
        for idx, (cx, cy) in enumerate(((-17.5, -6.0), (-17.5, 6.0), (17.5, -6.0), (17.5, 6.0))):
            bv, bf = _make_box(-3.5, 3.5, -4.0, 4.0, -5.0, 5.0)
            vs.append((bv + np.array([cx, cy, 0.0])) @ rx.T)
            fs.append(bf + 8 * idx)
        v4, f4 = np.vstack(vs), np.vstack(fs)
        validate_closed_mesh(v4[:8], f4[:12])
        assert gp.check_jaw_orientation("upper", [bad], teeth_points_lps=v4, teeth_faces=f4, strict_per_implant=True).status == "UNKNOWN"
        assert_blocks_both_modes(f"closed4_{int(deg)}", v4, teeth_f=f4)

    # 3. Molar crown + palate (32x17x9 mm) at 60/75 deg.
    for deg in (60.0, 75.0):
        rx = _rot_x(-deg)
        for seed in range(25):
            rng = np.random.default_rng(seed)
            pts_mp = np.column_stack([
                rng.uniform(-16.0, 16.0, 2000),
                rng.uniform(-8.5, 8.5, 2000),
                rng.uniform(-4.5, 4.5, 2000),
            ]) @ rx.T
            assert gp.check_jaw_orientation("upper", [bad], teeth_points_lps=pts_mp, strict_per_implant=True).status == "UNKNOWN"
        assert_blocks_both_modes(f"molar_palate_{int(deg)}", pts_mp)
        # Layer 2 cone gate: even with explicit CBCT_LPS refZ=(0,0,-1), bad MUST be WARNING/UNKNOWN (never CONSISTENT).
        chk_refz = gp.check_jaw_orientation("upper", [bad], teeth_points_lps=pts_mp, reference_up_lps=(0.0, 0.0, -1.0))
        assert chk_refz.status in ("WARNING", "UNKNOWN")

    # 4. Molar coronal U-shape (r in [16,21], phi in +-0.52pi, BL=12.5 mm) at 75 deg.
    rx75 = _rot_x(-75.0)
    for seed in range(25):
        rng = np.random.default_rng(seed)
        th = rng.uniform(-0.52 * math.pi, 0.52 * math.pi, 2500)
        rr = rng.uniform(16.0, 21.0, 2500)
        pts_mu = np.column_stack([rr * np.sin(th), rng.uniform(-6.25, 6.25, 2500), -rr * np.cos(th)]) @ rx75.T
        assert gp.check_jaw_orientation("upper", [bad], teeth_points_lps=pts_mu, strict_per_implant=True).status == "UNKNOWN"
    assert_blocks_both_modes("molar_coronal_u75", pts_mu)

    # 5. Layer 2 45-deg implant cone gate boundary check on flat upper plane (normal=(0,0,-1), apical=+Z).
    flat_teeth = np.array([(x, y, 0.0) for x in range(40) for y in range(30)], dtype=np.float64)
    a44 = math.radians(44.0)
    a46 = math.radians(46.0)
    assert gp.check_jaw_orientation("upper", [[math.sin(a44), 0.0, math.cos(a44)]], teeth_points_lps=flat_teeth).status == "CONSISTENT"
    assert gp.check_jaw_orientation("upper", [[math.sin(a46), 0.0, math.cos(a46)]], teeth_points_lps=flat_teeth).status == "WARNING"

    # 6. Layer 1 open IOS cross-check: 0-deg open IOS (ios_up=(0,0,-1)) rejects 32-deg tilted teeth (>25 deg mismatch!).
    pts_32, up_32 = _proclined_anterior_segment(tilt_deg=32.0, jaw="upper", seed=42)
    p_mis = dict(base_params)
    p_mis["output_dir"] = base_params["output_dir"].parent / "r3_open_ios_mismatch_32"
    p_mis["sleeves"] = (replace(orig_sleeve, plan=replace(orig_sleeve.plan, axis_lps=tuple(float(c) for c in -up_32))),)
    p_mis["catalog_review"] = None
    with pytest.raises(gp.GuidePipelineError, match="25°"):
        gp.run_guide_pipeline(vertices, open_faces, teeth_points_lps=pts_32, prepare_only=False, **p_mis)
    assert not (p_mis["output_dir"] / "guide.stl").exists()


def test_g1_r3_p1_upright_hemi_arch_and_slicer_callers_pass_reference_up_lps(monkeypatch, tmp_path):
    """AUDIT-V258R3 P1 & Layer 1: upright 0 deg hemi-arch (quad_right/quad_left) stays CONSISTENT
    (both without and with reference_up_lps), and Slicer pose callers forward CBCT_LPS reference_up_lps."""
    rng = np.random.default_rng(99)
    th = rng.uniform(0.0, 0.72 * math.pi, 3000)
    rr = 24.0 + rng.uniform(-3.5, 3.5, 3000)
    hemi_l = np.column_stack([rr * np.sin(th), -rr * np.cos(th), rng.uniform(-11.5, 11.5, 3000)])
    hemi_r = hemi_l.copy()
    hemi_r[:, 0] = -hemi_r[:, 0]
    for hpts in (hemi_l, hemi_r):
        for jaw, good_ax, rev_ax, ref_z in (
            ("lower", (0.0, 0.0, -1.0), (0.0, 0.0, 1.0), (0.0, 0.0, 1.0)),
            ("upper", (0.0, 0.0, 1.0), (0.0, 0.0, -1.0), (0.0, 0.0, -1.0)),
        ):
            assert gp.check_jaw_orientation(jaw, [good_ax], teeth_points_lps=hpts).status == "CONSISTENT"
            assert gp.check_jaw_orientation(jaw, [rev_ax], teeth_points_lps=hpts).status == "WARNING"
            assert gp.check_jaw_orientation(jaw, [good_ax], teeth_points_lps=hpts, reference_up_lps=ref_z).status == "CONSISTENT"
            assert gp.check_jaw_orientation(jaw, [rev_ax], teeth_points_lps=hpts, reference_up_lps=ref_z).status == "WARNING"

    # Verify Slicer callers forward canonical CBCT_LPS reference_up_lps=(0,0,+1/-1).
    from pathlib import Path
    import sys
    from types import SimpleNamespace as NS

    slicer_dir = str(Path(__file__).resolve().parents[1] / "slicer" / "ImplantVN")
    if slicer_dir not in sys.path:
        sys.path.insert(0, slicer_dir)
    from ImplantVNLib.ui import guide_export_panel as gep
    from ImplantVNLib.logic import guide_export_step as ges

    captured = {}
    monkeypatch.setattr(gep, "run_guide_from_pose", lambda *a, **kw: captured.update(kw) or "ok")
    monkeypatch.setattr(gep.GuideExportPanel, "_teeth_and_jaw", staticmethod(lambda _b, _p: (hemi_l, "lower")))
    plan_lo = ImplantPlan("standard", 4.0, 10.0, (0.0, 0.0, 0.0), (0.0, 0.0, -1.0), "none")
    gep.GuideExportPanel._run_from_pose(NS(), plan_lo, (np.zeros((4, 3)), np.zeros((2, 3), dtype=np.int64)), tmp_path / "p", 0.5, 0.05, 0.23)
    assert captured.get("reference_up_lps") == (0.0, 0.0, 1.0)

    seen_ref = {}
    def fake_check(jaw, axes, **kw):
        seen_ref["ref"] = kw.get("reference_up_lps")
        return NS(status="UNKNOWN", occlusal_up_lps=None, warning="stop")

    monkeypatch.setattr(ges.gp, "check_jaw_orientation", fake_check)
    with pytest.raises(gp.GuidePipelineError):
        ges.prepare_pose(None, ImplantPlan("standard", 4.0, 10.0, (0, 0, 0), (0, 0, 1), "none"), hemi_l, "upper", None)
    assert seen_ref["ref"] == (0.0, 0.0, -1.0)
    seen_ref.clear()
    with pytest.raises(gp.GuidePipelineError):
        ges.simulated_drill_inputs(plan_lo, hemi_l, "lower")
    assert seen_ref["ref"] == (0.0, 0.0, 1.0)
