"""V2-56 regression & SE(3)-invariance tests for ivn.sinus (S-1..S-5) and ivn.pano (PN-1..PN-7).

100% SYNTHETIC — NOT patient data.
Covers all counterexamples from Round-2 deep clinical geometry audit plus SE(3) rigid
transformations with ||t|| = 1000 mm and +-1 ULP boundary probes.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ivn import frames, pano, sinus
from ivn.bone_audit import audit_sinus_fov
from ivn.geom.dicom_io import Volume
from ivn.geom.grid import LabelMap


def _make_pano_cfg(
    *,
    slab_mm: float = 16.0,
    slab_step_mm: float = 0.5,
    z_min_mm: float = -10.0,
    z_max_mm: float = 20.0,
    mode: str = "mip",
) -> pano.PanoConfig:
    return pano.PanoConfig(
        min_control_points=3,
        curve_samples=200,
        pixel_spacing_s_mm=0.5,
        pixel_spacing_z_mm=0.5,
        slab_thickness_mm=slab_mm,
        slab_step_mm=slab_step_mm,
        z_min_mm=z_min_mm,
        z_max_mm=z_max_mm,
        projection_mode=mode,
        min_tooth_voxels=5,
        min_confidence_threshold=0.6,
        missing_gap_ratio_threshold=1.6,
        midline_tolerance_mm=1.5,
        max_arch_offset_mm=10.0,
    )


def _se3_transform(
    euler_xyz_deg: tuple[float, float, float],
    translation_mm: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    rot = Rotation.from_euler("xyz", list(euler_xyz_deg), degrees=True).as_matrix()
    t_vec = np.asarray(translation_mm, dtype=np.float64)
    return rot, t_vec


# ===========================================================================
# SINUS TESTS: S-1 .. S-5
# ===========================================================================


def test_s1_lateral_offset_sloping_floor_and_uncertified_unknown_fail_closed() -> None:
    """S-1 (P0): Reject lateral platform-vs-site offset / finite radius without 3D mask, and never return 0.0 on UNKNOWN RBH."""
    aff = np.diag([0.5, 0.5, 0.5, 1.0])
    data = np.zeros((50, 50, 50), dtype=np.float32)
    vol = Volume(data=data, affine=aff, spacing=(0.5, 0.5, 0.5), series_uid="synth_s1")

    # 45-deg sloping maxillary sinus floor: crest z=4.0; floor z_floor(x) = 16.0 - (x - 8.0)
    # At x=8.0 -> RBH = 12.0 mm; at x=13.0 (5 mm distal) -> true RBH = 7.0 mm!
    kk, jj, ii = np.meshgrid(np.arange(50), np.arange(50), np.arange(50), indexing="ij")
    x_mm, y_mm, z_mm = ii * 0.5, jj * 0.5, kk * 0.5
    z_floor = 16.0 - (x_mm - 8.0)
    bone = (x_mm >= 3.0) & (x_mm <= 20.0) & (y_mm >= 5.0) & (y_mm <= 18.0) & (z_mm >= 4.0) & (z_mm <= z_floor)
    air = (x_mm >= 3.0) & (x_mm <= 20.0) & (y_mm >= 5.0) & (y_mm <= 18.0) & (z_mm > z_floor) & (z_mm <= 23.0)
    bone_lm = LabelMap(bone, aff)
    air_lm = LabelMap(air, aff)

    rbh_at_8 = sinus.residual_bone_height(
        bone_lm,
        air_lm,
        vol,
        site_lps=(8.0, 11.0, 4.0),
        axis_lps=(0.0, 0.0, 1.0),
        error_budget_mm=0.5,
    )
    # 10 mm implant placed 5 mm distally at (13, 11, 4) perforates sinus floor by 3.0 mm center / 5.0 mm rim:
    # 1D ray at x=8 MUST fail closed instead of returning false-safe 0.0 mm!
    with pytest.raises(sinus.SinusError, match="laterally offset"):
        sinus.implant_sinus_protrusion_mm(
            rbh_at_8, (13.0, 11.0, 4.0), (0.0, 0.0, 1.0), 10.0
        )

    # Finite implant radius without 3D bone_mask + vol also fails closed:
    with pytest.raises(sinus.SinusError, match="radius_mm"):
        sinus.implant_sinus_protrusion_mm(
            rbh_at_8, (8.0, 11.0, 4.0), (0.0, 0.0, 1.0), 10.0, radius_mm=2.0
        )

    # Passing 3D bone_mask + vol + radius_mm=2.0 certifies full 3D cylinder protrusion (>= 5.0 mm rim perforation):
    prot_3d = sinus.implant_sinus_protrusion_mm(
        rbh_at_8,
        (13.0, 11.0, 4.0),
        (0.0, 0.0, 1.0),
        10.0,
        radius_mm=2.0,
        bone_mask=bone_lm,
        vol=vol,
    )
    ub_expected = sinus.implant_sinus_first_floor_protrusion_upper_bound_mm(
        bone_lm,
        vol,
        platform_lps=(13.0, 11.0, 4.0),
        axis_lps=(0.0, 0.0, 1.0),
        length_mm=10.0,
        radius_mm=2.0,
    )
    assert prot_3d is not None and prot_3d >= 5.0
    assert prot_3d == pytest.approx(ub_expected, abs=1e-12)

    # Anisotropic 0.2 x 0.2 x 2.0 mm volume with 1-slice uncertifiable bone (rbh_lower_bound_mm is None / UNKNOWN):
    aff_aniso = np.diag([0.2, 0.2, 2.0, 1.0])
    vol_a = Volume(
        data=np.zeros((12, 40, 40), dtype=np.float32),
        affine=aff_aniso,
        spacing=(0.2, 0.2, 2.0),
        series_uid="synth_aniso_s1",
    )
    bone_a = np.zeros((12, 40, 40), dtype=bool)
    bone_a[2, 5:35, 5:35] = True  # single Z slice -> zero certified 8-corner bone cells!
    air_a = np.zeros((12, 40, 40), dtype=bool)
    air_a[3:9, 5:35, 5:35] = True
    rbh_a = sinus.residual_bone_height(
        LabelMap(bone_a, aff_aniso),
        LabelMap(air_a, aff_aniso),
        vol_a,
        site_lps=(4.0, 4.0, 1.0),
        axis_lps=(0.0, 0.0, 1.0),
        error_budget_mm=0.5,
    )
    assert rbh_a.rbh_lower_bound_mm is None
    assert rbh_a.provenance["rbh_status"] == "UNKNOWN"
    assert sinus.implant_sinus_protrusion_mm(rbh_a, (4.0, 4.0, 3.0), (0.0, 0.0, 1.0), 2.0) is None
    assert sinus.implant_sinus_protrusion_mm(rbh_a, (4.0, 4.0, 3.0), (0.0, 0.0, 1.0), 1.5) is None

    # Multi-slice UNKNOWN RBH where apex enters uncertified floor boundary cell (t_floor_cert < L <= t_floor_display):
    bone_2s = np.zeros((12, 40, 40), dtype=bool)
    bone_2s[2:4, 5:35, 5:35] = True  # z in [4.0, 6.0], display exit ~7.0, certified interior ends at z=6.0
    air_2s = np.zeros((12, 40, 40), dtype=bool)
    air_2s[4:9, 5:35, 5:35] = True
    rbh_2s = sinus.residual_bone_height(
        LabelMap(bone_2s, aff_aniso),
        LabelMap(air_2s, aff_aniso),
        vol_a,
        site_lps=(4.0, 4.0, 1.0),
        axis_lps=(0.0, 0.0, 1.0),
        error_budget_mm=0.5,
    )
    # Platform at z=4.0: certified bone reaches z=6.0 (t_cert=2.0), display floor is z=7.0 (t_disp=3.0).
    # A 2.6 mm implant enters the uncertified [6.0, 7.0] floor cell -> MUST return None, never 0.0!
    assert sinus.implant_sinus_protrusion_mm(rbh_2s, (4.0, 4.0, 4.0), (0.0, 0.0, 1.0), 2.6) is None


def test_s2_segment_sinus_roi_rejects_oral_air_and_preserves_fov_truncation() -> None:
    """S-2 (P0): Select superior maxillary sinus air over larger inferior oral cavity air, and preserve truncated_sinus."""
    aff = np.diag([0.5, 0.5, 0.5, 1.0])
    kk, jj, ii = np.meshgrid(np.arange(40), np.arange(40), np.arange(40), indexing="ij")
    z_mm = kk * 0.5
    data = np.full((40, 40, 40), 100.0, dtype=np.float32)
    in_xy = (ii >= 6) & (ii <= 33) & (jj >= 6) & (jj <= 33)
    data[in_xy & (z_mm < 7.0)] = -900.0                   # oral air below alveolar crest
    data[in_xy & (z_mm >= 7.0) & (z_mm <= 11.0)] = 800.0  # maxillary alveolar bone
    data[in_xy & (z_mm > 11.0)] = -950.0                  # maxillary sinus air truncated at k=39 (z=19.5)
    vol = Volume(data=data, affine=aff, spacing=(0.5, 0.5, 0.5), series_uid="synth_s2")

    # Case A: ROI includes 6.0 mm of oral air [1.0..7.0) and 4.5 mm of sinus air (11.0..15.5]
    seg_oral = sinus.segment_sinus_roi(
        vol, ((3.5, 3.5, 1.0), (16.0, 16.0, 15.5)), bone_threshold=500.0, air_threshold=-500.0
    )
    air_z_mean = float(z_mm[seg_oral.air_mask].mean())
    assert air_z_mean > 11.0, f"Selected oral air instead of maxillary sinus: mean Z = {air_z_mean}"
    rbh_a = sinus.residual_bone_height(
        LabelMap(seg_oral.bone_mask, aff),
        LabelMap(seg_oral.air_mask, aff),
        vol,
        site_lps=(9.0, 9.0, 6.0),
        axis_lps=(0.0, 0.0, 1.0),
        error_budget_mm=0.5,
    )
    assert rbh_a.rbh_mm == pytest.approx(4.5, abs=0.3)

    # Case B: True sinus cavity is truncated at top FOV k=39 (z=19.5), ROI stops 1 voxel below at z=19.0
    full_sinus = in_xy & (z_mm > 11.0)
    assert audit_sinus_fov(LabelMap(full_sinus, aff)).truncated is True

    seg_trunc = sinus.segment_sinus_roi(
        vol, ((3.5, 3.5, 5.5), (16.0, 16.0, 19.0)), bone_threshold=500.0, air_threshold=-500.0
    )
    assert seg_trunc.provenance["truncated_sinus"] is True

    rbh_trunc = sinus.residual_bone_height(
        LabelMap(seg_trunc.bone_mask, aff),
        LabelMap(seg_trunc.air_mask, aff),
        vol,
        site_lps=(9.0, 9.0, 6.5),
        axis_lps=(0.0, 0.0, 1.0),
        error_budget_mm=1.0,
    )
    assert rbh_trunc.provenance["truncated_sinus"] is True
    assert rbh_trunc.provenance["rbh_status"] == "UNKNOWN"
    assert rbh_trunc.rbh_lower_bound_mm is None
    assert sinus.implant_sinus_protrusion_mm(rbh_trunc, (9.0, 9.0, 7.0), (0.0, 0.0, 1.0), 10.0) is None


def test_s3_cylinder_protrusion_bounds_se3_invariance_1000mm() -> None:
    """S-3 (P1): _cylinder_certified_runs & first-floor UB are invariant under SE(3) with ||t|| = 1000 mm."""
    aff = np.diag([1.0, 1.0, 1.0, 1.0])
    data = np.zeros((26, 13, 13), dtype=np.float32)
    vol0 = Volume(data=data, affine=aff, spacing=(1.0, 1.0, 1.0), series_uid="synth_s3")
    bone = np.zeros((26, 13, 13), dtype=bool)
    bone[4:13, 2:11, 2:11] = True
    p0 = np.array([6.0, 6.0, 5.0], dtype=np.float64)
    ax0 = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    ub0 = sinus.implant_sinus_protrusion_upper_bound_mm(
        LabelMap(bone, aff), vol0, platform_lps=p0, axis_lps=ax0, length_mm=10.0, radius_mm=1.5
    )
    ff0 = sinus.implant_sinus_first_floor_protrusion_upper_bound_mm(
        LabelMap(bone, aff), vol0, platform_lps=p0, axis_lps=ax0, length_mm=10.0, radius_mm=1.5
    )

    poses = [
        ((35.0, 45.0, 25.0), (600.0, -500.0, 624.4997998398398)),  # exact ||t|| = 1000.0 mm
        ((-62.0, 28.0, 137.0), (-800.0, 360.0, -480.0)),            # ||t|| = 1000.0 mm
    ]
    for euler_deg, trans in poses:
        rot, t_vec = _se3_transform(euler_deg, trans)
        assert math.isclose(float(np.linalg.norm(t_vec)), 1000.0, rel_tol=1e-6)
        aff_rot = np.eye(4, dtype=np.float64)
        aff_rot[:3, :3] = rot @ aff[:3, :3]
        aff_rot[:3, 3] = rot @ aff[:3, 3] + t_vec
        vol_rot = Volume(data=data, affine=aff_rot, spacing=(1.0, 1.0, 1.0), series_uid="synth_s3_rot")

        ub_rot = sinus.implant_sinus_protrusion_upper_bound_mm(
            LabelMap(bone, aff_rot),
            vol_rot,
            platform_lps=rot @ p0 + t_vec,
            axis_lps=rot @ ax0,
            length_mm=10.0,
            radius_mm=1.5,
        )
        ff_rot = sinus.implant_sinus_first_floor_protrusion_upper_bound_mm(
            LabelMap(bone, aff_rot),
            vol_rot,
            platform_lps=rot @ p0 + t_vec,
            axis_lps=rot @ ax0,
            length_mm=10.0,
            radius_mm=1.5,
        )
        assert ub_rot == pytest.approx(ub0, abs=1e-11)
        assert ff_rot == pytest.approx(ff0, abs=1e-11)


def test_s4_s5_anisotropic_directional_zonotope_and_physical_volume_noise_filter() -> None:
    """S-4 (P1) & S-5 (P2): Directional zonotope half-width 0.5*||A^T u||_1, physical mm^3 noise cutoff, and +-1 ULP unit-vector check."""
    aff_aniso = np.diag([0.2, 0.2, 2.0, 1.0])
    rho_iso = 0.5 * math.sqrt(0.2 ** 2 + 0.2 ** 2 + 2.0 ** 2)
    rho_x = sinus.directional_voxel_half_extent_mm(aff_aniso, (1.0, 0.0, 0.0))
    rho_z = sinus.directional_voxel_half_extent_mm(aff_aniso, (0.0, 0.0, 1.0))
    assert rho_x == pytest.approx(0.10, abs=1e-12)
    assert rho_z == pytest.approx(1.00, abs=1e-12)
    assert rho_x < 0.11 * rho_iso  # >9x tighter than isotropic circumsphere on lateral ray

    # SE(3) rotation invariance of directional_voxel_half_extent_mm:
    rot, t_vec = _se3_transform((27.0, -41.0, 63.0), (500.0, -700.0, 509.9019513592785))
    aff_rot = np.eye(4, dtype=np.float64)
    aff_rot[:3, :3] = rot @ aff_aniso[:3, :3]
    aff_rot[:3, 3] = t_vec
    u0 = np.array([0.6, 0.8, 0.0], dtype=np.float64)
    assert sinus.directional_voxel_half_extent_mm(aff_rot, rot @ u0) == pytest.approx(
        sinus.directional_voxel_half_extent_mm(aff_aniso, u0), abs=1e-12
    )

    # S-5: Physical mm^3 noise cutoff preserves a 5-voxel (5.0 mm^3) thin cortical island on a 1.0 mm grid
    # while rejecting a 1-voxel salt spike, instead of raw 8-voxel deletion!
    aff_1mm = np.diag([1.0, 1.0, 1.0, 1.0])
    data_1mm = np.zeros((16, 16, 16), dtype=np.float32)
    data_1mm[3:7, 3:12, 3:12] = 900.0    # main alveolar bone
    data_1mm[5, 2, 4:9] = 900.0          # 5-voxel (5.0 mm^3 > 0.25 mm^3) secondary cortical fragment
    data_1mm[2, 2, 2] = 900.0            # 1-voxel salt spike -> filtered out
    data_1mm[8:13, 3:12, 3:12] = -900.0  # sinus air above bone
    vol_1mm = Volume(data=data_1mm, affine=aff_1mm, spacing=(1.0, 1.0, 1.0), series_uid="synth_s5")
    seg_1mm = sinus.segment_sinus_roi(
        vol_1mm, ((1.0, 1.0, 1.0), (13.0, 13.0, 13.0)), bone_threshold=500.0, air_threshold=-500.0
    )
    assert seg_1mm.provenance["min_noise_filter_voxels"] == 2
    assert bool(seg_1mm.bone_mask[5, 2, 4:9].all()) is True
    assert bool(seg_1mm.bone_mask[2, 2, 2]) is False

    # +-1 ULP unit-vector boundary around 1 + _AXIS_UNIT_TOL:
    n_in = float(np.nextafter(1.0 + sinus._AXIS_UNIT_TOL, 0.0))
    n_out = float(np.nextafter(1.0 + sinus._AXIS_UNIT_TOL, 2.0))
    sinus._validate_unit_vector((n_in, 0.0, 0.0), "axis_lps")
    with pytest.raises(sinus.SinusError):
        sinus._validate_unit_vector((n_out, 0.0, 0.0), "axis_lps")


# ===========================================================================
# PANO TESTS: PN-1 .. PN-7
# ===========================================================================


def test_pn1_spline_overshoot_self_intersection_and_focal_trough_caustic_guard() -> None:
    """PN-1 (P0): Zero spline self-intersection/overshoot on 23:1 step polyline, and zero caustic ghost triplication."""
    cfg = _make_pano_cfg(slab_mm=16.0)
    pts_overshoot = np.array(
        [
            [-28.0, 22.0, 0.0],
            [-5.0, -18.0, 0.0],
            [-4.2, -19.8, 0.0],
            [4.2, -19.8, 0.0],
            [5.0, -18.0, 0.0],
            [28.0, 22.0, 0.0],
        ],
        dtype=np.float64,
    )
    arch_ov = pano.fit_arch_curve(pts_overshoot, config=cfg)
    sp = arch_ov.sample_points_lps[:, :2]
    y_min_ctrl = float(pts_overshoot[:, 1].min())
    y_min_spline = float(sp[:, 1].min())
    assert abs(y_min_ctrl - y_min_spline) <= 0.25, f"Runge overshoot remained: {y_min_ctrl} vs {y_min_spline}"
    assert pano._polyline_has_2d_self_intersection_or_foldback(sp) is False

    # High-curvature V-shaped arch (R_min ~ 2.54 mm < half_slab = 8.00 mm):
    pts_v = np.array(
        [
            [-22.0, 15.0, 5.0],
            [-12.0, -4.0, 5.0],
            [-4.0, -16.0, 5.0],
            [0.0, -18.5, 5.0],
            [4.0, -16.0, 5.0],
            [12.0, -4.0, 5.0],
            [22.0, 15.0, 5.0],
        ],
        dtype=np.float64,
    )
    arch_v = pano.fit_arch_curve(pts_v, config=cfg)
    aff = np.array(
        [
            [0.5, 0.0, 0.0, -40.0],
            [0.0, 0.5, 0.0, -40.0],
            [0.0, 0.0, 0.5, -15.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    kk, jj, ii = np.meshgrid(np.arange(81), np.arange(161), np.arange(161), indexing="ij")
    xm, ym, zm = -40.0 + ii * 0.5, -40.0 + jj * 0.5, -15.0 + kk * 0.5

    # 1. Single lingual calcification deep beyond center of curvature at (0, -11.5, 5) MUST NOT triplicate!
    data_caustic = np.zeros((81, 161, 161), dtype=np.float32)
    data_caustic[((xm - 0.0) ** 2 + (ym - (-11.5)) ** 2 + (zm - 5.0) ** 2) <= 0.8 ** 2] = 2000.0
    vol_caustic = Volume(data=data_caustic, affine=aff, spacing=(0.5, 0.5, 0.5), series_uid="synth_pn1_caustic")
    res_caustic = pano.render_panoramic(vol_caustic, arch_v, config=cfg)
    assert res_caustic.provenance["caustic_clamped"] is True
    row_5 = int(np.argmin(np.abs(res_caustic.z_mm_coords - 5.0)))
    bright_cols = np.flatnonzero(res_caustic.image[row_5] > 500.0)
    runs = np.split(bright_cols, np.flatnonzero(np.diff(bright_cols) > 2) + 1) if len(bright_cols) else []
    non_empty_runs = [r for r in runs if len(r) > 0]
    assert len(non_empty_runs) <= 1, f"Caustic ghost duplication remained: {len(non_empty_runs)} images"

    # 2. True dentoalveolar feature inside non-caustic trough at (0, -17.2, 5) renders as EXACTLY 1 image:
    data_true = np.zeros((81, 161, 161), dtype=np.float32)
    data_true[((xm - 0.0) ** 2 + (ym - (-17.2)) ** 2 + (zm - 5.0) ** 2) <= 0.8 ** 2] = 2000.0
    vol_true = Volume(data=data_true, affine=aff, spacing=(0.5, 0.5, 0.5), series_uid="synth_pn1_true")
    res_true = pano.render_panoramic(vol_true, arch_v, config=cfg)
    bc_true = np.flatnonzero(res_true.image[row_5] > 500.0)
    runs_true = [r for r in np.split(bc_true, np.flatnonzero(np.diff(bc_true) > 2) + 1) if len(r) > 0]
    assert len(runs_true) == 1


def test_pn2_so3_se3_invariant_midline_and_fdi_numbering_under_head_yaw() -> None:
    """PN-2 (P0): Intrinsic SO(3)/SE(3)-invariant midline shifts by 0.00 mm under 24-deg yaw + ||t||=1000 mm, preserving FDI."""
    cfg = _make_pano_cfg(slab_mm=8.0)
    thetas = np.linspace(-2.1, 2.1, 9)
    xy = np.column_stack([22.0 * np.sin(thetas), -22.0 * np.cos(thetas)])
    pts_flat = np.column_stack([xy, np.zeros(len(thetas), dtype=np.float64)])

    arch_0 = pano.fit_arch_curve(pts_flat, config=cfg, arch_jaw="upper")
    for yaw_deg in (-35.0, -22.0, 24.0, 42.0):
        rot, t_vec = _se3_transform((0.0, 0.0, yaw_deg), (600.0, -800.0, 0.0))  # ||t|| = 1000 mm
        arch_rot = pano.fit_arch_curve(pts_flat @ rot.T + t_vec[None, :], config=cfg, arch_jaw="upper")
        assert arch_rot.arc_length_mm == pytest.approx(arch_0.arc_length_mm, abs=1e-9)
        assert arch_rot.midline_s_mm == pytest.approx(arch_0.midline_s_mm, abs=1e-6)

    # Full 3D teeth mask FDI numbering invariance under 24-deg head yaw + ||t|| = 1000 mm translation:
    aff = np.array(
        [
            [0.5, 0.0, 0.0, -40.0],
            [0.0, 0.5, 0.0, -40.0],
            [0.0, 0.0, 0.5, -10.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    data = np.zeros((60, 161, 161), dtype=np.float32)
    vol_0 = Volume(data=data, affine=aff, spacing=(0.5, 0.5, 0.5), series_uid="synth_pn2_0")
    kk, jj, ii = np.meshgrid(np.arange(60), np.arange(161), np.arange(161), indexing="ij")
    xm, ym, zm = -40.0 + ii * 0.5, -40.0 + jj * 0.5, -10.0 + kk * 0.5

    mask_0 = np.zeros_like(data, dtype=bool)
    angs_present = [-68, -38, -26, -16, -10, -4, 4, 10, 16, 26, 38, 52, 68]  # 13 distinct upper teeth (R16 missing!)
    for adeg in angs_present:
        ar = math.radians(adeg)
        c0 = np.array([22.0 * math.sin(ar), -22.0 * math.cos(ar), 5.0])
        mask_0 |= ((xm - c0[0]) ** 2 + (ym - c0[1]) ** 2 + (zm - c0[2]) ** 2) <= 1.0 ** 2

    res_0 = pano.assign_fdi_numbers(LabelMap(mask_0, aff), vol_0, arch_0, config=cfg)

    # Transform volume affine + arch control points rigidly by 24-deg yaw + ||t|| = 1000 mm:
    rot24, t_1000 = _se3_transform((0.0, 0.0, 24.0), (600.0, -600.0, 529.1502622129182))
    aff_yaw = np.eye(4, dtype=np.float64)
    aff_yaw[:3, :3] = rot24 @ aff[:3, :3]
    aff_yaw[:3, 3] = rot24 @ aff[:3, 3] + t_1000
    vol_yaw = Volume(data=data, affine=aff_yaw, spacing=(0.5, 0.5, 0.5), series_uid="synth_pn2_yaw")
    arch_yaw = pano.fit_arch_curve(pts_flat @ rot24.T + t_1000[None, :], config=cfg, arch_jaw="upper")
    res_yaw = pano.assign_fdi_numbers(LabelMap(mask_0, aff_yaw), vol_yaw, arch_yaw, config=cfg)

    assert res_yaw.present_fdi == res_0.present_fdi
    assert res_yaw.target_site_fdi == res_0.target_site_fdi
    assert [c.fdi for c in res_yaw.missing_site_candidates] == [c.fdi for c in res_0.missing_site_candidates]


def test_pn3_pn4_bishop_frame_cross_sections_z_translation_and_fov_clipping() -> None:
    """PN-3 & PN-4 (P1): 3D Bishop frame + cross-sections, pure Z-translation ||t||=1000 mm, and minor labial FOV clipping."""
    cfg = _make_pano_cfg(slab_mm=6.0, z_min_mm=-10.0, z_max_mm=20.0)
    thetas = np.linspace(-2.1, 2.1, 9)
    xy = np.column_stack([22.0 * np.sin(thetas), -22.0 * np.cos(thetas)])
    pts_flat = np.column_stack([xy, np.zeros(len(thetas), dtype=np.float64)])
    pts_tilt = np.column_stack([xy, 0.60 * (xy[:, 1] + 22.0)])  # ~31-deg occlusal tilt

    arch_flat = pano.fit_arch_curve(pts_flat, config=cfg)
    arch_tilt = pano.fit_arch_curve(pts_tilt, config=cfg)
    # Planar projected length matches XY arch while 3D Bishop frame stays orthonormal everywhere:
    assert arch_tilt.planar_arc_length_mm == pytest.approx(arch_flat.arc_length_mm, abs=0.05)
    assert arch_tilt.sample_bishop_normals_lps is not None
    assert arch_tilt.sample_bishop_binormals_lps is not None
    t_b = arch_tilt.sample_tangents_lps
    n_b = arch_tilt.sample_bishop_normals_lps
    b_b = arch_tilt.sample_bishop_binormals_lps
    assert np.allclose(np.linalg.norm(n_b, axis=1), 1.0, atol=1e-12)
    assert np.allclose(np.linalg.norm(b_b, axis=1), 1.0, atol=1e-12)
    assert np.allclose(np.sum(t_b * n_b, axis=1), 0.0, atol=1e-12)
    assert np.allclose(np.sum(t_b * b_b, axis=1), 0.0, atol=1e-12)
    assert np.allclose(np.sum(n_b * b_b, axis=1), 0.0, atol=1e-12)

    # Pure Z-translation t = [0, 0, +1000 mm] with fixed PanoConfig(z_min_mm=-10, z_max_mm=20)
    # plus extract_cross_sections SE(3) invariance:
    pts_u = np.array(
        [[-20.0, 15.0, 0.0], [-14.0, -5.0, 0.0], [0.0, -18.0, 0.0], [14.0, -5.0, 0.0], [20.0, 15.0, 0.0]],
        dtype=np.float64,
    )
    aff0 = np.array(
        [[0.5, 0.0, 0.0, -30.0], [0.0, 0.5, 0.0, -30.0], [0.0, 0.0, 0.5, -15.0], [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    kk, jj, ii = np.meshgrid(np.arange(81), np.arange(121), np.arange(121), indexing="ij")
    xm, ym, zm = -30.0 + ii * 0.5, -30.0 + jj * 0.5, -15.0 + kk * 0.5
    data0 = (800.0 * np.exp(-((np.hypot(xm, ym) - 18.0) ** 2 + (zm - 2.0) ** 2) / 9.0)).astype(np.float32)
    vol0 = Volume(data=data0, affine=aff0, spacing=(0.5, 0.5, 0.5), series_uid="synth_pn4_0")
    arch0 = pano.fit_arch_curve(pts_u, volume=vol0, config=cfg)
    pano0 = pano.render_panoramic(vol0, arch0, config=cfg)
    cs0 = pano.extract_cross_sections(
        vol0, arch0, [10.0, arch0.midline_s_mm, arch0.arc_length_mm - 10.0],
        width_mm=12.0, height_mm=20.0, pixel_spacing_mm=0.5,
    )

    aff_tz = aff0.copy()
    aff_tz[2, 3] += 1000.0
    vol_tz = Volume(data=data0, affine=aff_tz, spacing=(0.5, 0.5, 0.5), series_uid="synth_pn4_tz1000")
    arch_tz = pano.fit_arch_curve(pts_u + np.array([[0.0, 0.0, 1000.0]]), volume=vol_tz, config=cfg)
    pano_tz = pano.render_panoramic(vol_tz, arch_tz, config=cfg)
    cs_tz = pano.extract_cross_sections(
        vol_tz, arch_tz, [10.0, arch_tz.midline_s_mm, arch_tz.arc_length_mm - 10.0],
        width_mm=12.0, height_mm=20.0, pixel_spacing_mm=0.5,
    )
    assert np.allclose(pano_tz.image, pano0.image, atol=1e-4)
    assert np.allclose(cs_tz.images, cs0.images, atol=1e-4)

    # Labial focal-trough tip stepping ~2.6 voxels (~0.93 mm) past anterior FOV boundary (reproducing real_upper):
    # Front FOV border at y_min = -22.07 mm; arch apex at y = -18.0 mm; slab=10 mm (half_slab=5.0 -> reaches -23.0 mm, 0.93 mm out!)
    aff_tight_front = np.array(
        [[0.35, 0.0, 0.0, -30.0], [0.0, 0.35, 0.0, -22.07], [0.0, 0.0, 0.35, -15.0], [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    vol_front = Volume(
        data=np.full((110, 140, 175), 250.0, dtype=np.float32),
        affine=aff_tight_front,
        spacing=(0.35, 0.35, 0.35),
        series_uid="synth_front_clip",
    )
    cfg_10 = _make_pano_cfg(slab_mm=10.0, slab_step_mm=1.0, z_min_mm=-8.0, z_max_mm=16.0, mode="mean")
    arch_front = pano.fit_arch_curve(pts_u, volume=vol_front, config=cfg_10)
    pano_front = pano.render_panoramic(vol_front, arch_front, config=cfg_10)
    assert pano_front.provenance["fov_clipped_slab"] is True
    assert pano_front.provenance["fov_clipped_samples"] > 0
    assert np.allclose(pano_front.image, 250.0, atol=1e-4)


def test_pn5_pn6_pn7_coronal_so3_compare_liang_barsky_int32_and_ulp_column_quantization() -> None:
    """PN-5 (P1), PN-6 (P2), PN-7 (P2): Coronal-vs-axial SO(3) invariance, float64 int32 ray clip, and +-1 ULP grid stability."""
    # PN-6: Collinear & +-1-px perturbed far off-image int32 endpoints (-2e9) match exact BSR EXE!140d4e2d0 near scanlines:
    img = np.zeros((120, 120), dtype=np.int16)
    for x_i in range(10, 110):
        img[60, x_i] = 600 + (x_i % 10) * 60
    m_on = pano.scan_arch_median(img, (100, 60), (0, 60))
    assert m_on == (57.0, 60.0)
    assert pano.scan_arch_median(img, (100, 60), (-2_000_000_000, 60)) == m_on
    assert pano.scan_arch_median(img, (100, 60), (-2_000_000_000, 61)) == pano.scan_arch_median(img, (100, 60), (-100, 61)) == m_on
    assert pano.scan_arch_median(img, (100, 60), (-2_000_000_000, 59)) == pano.scan_arch_median(img, (100, 60), (-100, 59))

    # PN-5: compare_arch_control & _mask_seed_lps on identical physical CBCT_LPS volume in Axial vs Coronal slice order:
    aff_ax = np.array(
        [[0.5, 0.0, 0.0, -20.0], [0.0, 0.5, 0.0, -20.0], [0.0, 0.0, 0.5, -10.0], [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    data_ax = np.zeros((40, 80, 80), dtype=np.int16)
    kk, jj, ii = np.meshgrid(np.arange(40), np.arange(80), np.arange(80), indexing="ij")
    xm, ym, zm = -20.0 + ii * 0.5, -20.0 + jj * 0.5, -10.0 + kk * 0.5
    rad = np.hypot(xm, ym)
    arch_band = (rad >= 10.5) & (rad <= 13.5) & (ym <= 5.0) & (np.abs(zm) <= 2.0)
    data_ax[arch_band] = (700 + 200 * np.sin(xm[arch_band])).astype(np.int16)
    vol_ax = Volume(data=data_ax, affine=aff_ax, spacing=(0.5, 0.5, 0.5), series_uid="synth_cmp_ax")
    ctrl = np.array([[-12.0, 0.0, 0.0], [0.0, -12.0, 0.0], [12.0, 0.0, 0.0]], dtype=np.float64)
    rep_ax = pano.compare_arch_control(vol_ax, ctrl)

    data_cor = np.transpose(data_ax[:, ::-1, :], (1, 0, 2)).copy()
    aff_cor = np.array(
        [[0.5, 0.0, 0.0, -20.0], [0.0, 0.0, -0.5, 19.5], [0.0, 0.5, 0.0, -10.0], [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    vol_cor = Volume(data=data_cor, affine=aff_cor, spacing=(0.5, 0.5, 0.5), series_uid="synth_cmp_cor")
    rep_cor = pano.compare_arch_control(vol_cor, ctrl)

    assert rep_ax["mip_lps"] is not None and rep_cor["mip_lps"] is not None
    assert np.allclose(rep_cor["mip_lps"], rep_ax["mip_lps"], atol=1e-12)
    assert rep_cor["median_lps"] == rep_ax["median_lps"]

    mask_ax = data_ax > 750
    mask_cor = data_cor > 750
    seed_ax = pano._mask_seed_lps(mask_ax, aff_ax)
    seed_cor = pano._mask_seed_lps(mask_cor, aff_cor)
    assert seed_ax is not None and seed_cor is not None
    assert np.allclose(seed_cor, seed_ax, atol=1e-12)

    # PN-7: +-1 ULP column count stability around integer ratio arc_length / pixel_spacing_s_mm = 100.0
    cfg_ulp = _make_pano_cfg(slab_mm=2.0, z_min_mm=-5.0, z_max_mm=5.0)
    base_arch = pano.fit_arch_curve(
        np.array([[-20.0, 10.0, 0.0], [0.0, -15.0, 0.0], [20.0, 10.0, 0.0]], dtype=np.float64),
        config=cfg_ulp,
    )
    aff_wide = np.array(
        [[0.5, 0.0, 0.0, -35.0], [0.0, 0.5, 0.0, -35.0], [0.0, 0.0, 0.5, -15.0], [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    vol_wide = Volume(
        data=np.zeros((61, 141, 141), dtype=np.float32),
        affine=aff_wide,
        spacing=(0.5, 0.5, 0.5),
        series_uid="synth_ulp",
    )
    target_len = 50.0  # 100 * 0.5 mm
    scale_0 = target_len / base_arch.arc_length_mm
    pts_scaled = base_arch.control_points_lps * scale_0
    arch_exact = pano.fit_arch_curve(pts_scaled, config=cfg_ulp)
    for ulp_target in (
        float(np.nextafter(50.0, 0.0)),
        50.0,
        float(np.nextafter(50.0, 100.0)),
    ):
        s_u = np.linspace(0.0, ulp_target, len(arch_exact.sample_s_mm), dtype=np.float64)
        arch_u = pano.ArchCurve(
            control_points_lps=arch_exact.control_points_lps,
            sample_s_mm=s_u,
            sample_points_lps=arch_exact.sample_points_lps,
            sample_tangents_lps=arch_exact.sample_tangents_lps,
            sample_buccal_normals_lps=arch_exact.sample_buccal_normals_lps,
            arc_length_mm=ulp_target,
            midline_s_mm=0.5 * ulp_target,
            arch_jaw="combined",
        )
        res_u = pano.render_panoramic(vol_wide, arch_u, config=cfg_ulp)
        assert res_u.image.shape[1] == 101
        diffs = np.diff(res_u.s_mm_coords)
        assert float(diffs.min()) >= 0.5 - 1e-5


# ===========================================================================
# AUDIT-V256 REGRESSION SUITE: ALL 4 P0 + 5 P1 + 2 P2 COUNTEREXAMPLES
# ===========================================================================


def _audit_vol(d: np.ndarray, aff: np.ndarray) -> Volume:
    return Volume(
        data=d,
        affine=aff,
        spacing=tuple(float(v) for v in np.linalg.norm(aff[:3, :3], axis=0)),
        series_uid="audit_v256",
    )


def test_audit_v256_p0_s1_s2_tilted_2p5deg_unknown_rbh_and_labelmap_fov_two_bone_plates() -> None:
    """AUDIT-V256 P0 S-1 & S-2: 2.5-deg tilted apex never returns false-safe 0.0; LabelMap preserves truncated_sinus across 6 SO(3) poses + 2 bone plates."""
    # 1. Exact AUDIT-V256 S-1 counterexample: sloping floor x + z = 24, RBH along +Z (UNKNOWN),
    # implant tilted 2.5 deg (dot = 0.999048 >= 0.999) perforates floor by 0.191059 mm -> MUST return None (never 0.0!)
    z_ax = (0.0, 0.0, 1.0)
    aff_s1 = np.diag([0.25, 0.25, 0.25, 1.0])
    k, j, i = np.ogrid[:100, :92, :100]
    inside = (i >= 8) & (i <= 80) & (j >= 8) & (j <= 80)
    bone = inside & (k >= 16) & (k + i <= 96)
    air = inside & (k + i > 96) & (k < 94)
    v_s1 = _audit_vol(np.where(bone, 900, np.where(air, -900, 0)).astype(np.int16), aff_s1)
    site, alpha = (8.0, 11.0, 4.0), math.radians(2.5)
    u_tilt = (math.sin(alpha), 0.0, math.cos(alpha))
    r_s1 = sinus.residual_bone_height(
        LabelMap(bone, aff_s1), LabelMap(air, aff_s1), v_s1, site_lps=site, axis_lps=z_ax, error_budget_mm=0.5
    )
    assert r_s1.provenance["rbh_status"] == "UNKNOWN"
    true_perf_mm = 11.7 - 12.0 / sum(u_tilt)
    assert true_perf_mm == pytest.approx(0.191059, abs=1e-5)
    assert sinus.implant_sinus_protrusion_mm(r_s1, site, u_tilt, 11.7) is None

    # Direct measurement along u_tilt finds floor at t_sinus_floor_mm ~11.632363 mm < 11.7 mm:
    r_direct = sinus.residual_bone_height(
        LabelMap(bone, aff_s1), LabelMap(air, aff_s1), v_s1, site_lps=site, axis_lps=u_tilt, error_budget_mm=0.5
    )
    assert float(r_direct.provenance["t_sinus_floor_mm"]) == pytest.approx(11.632363, abs=1e-4)
    assert float(r_direct.provenance["t_sinus_floor_mm"]) < 11.7
    prot_direct = sinus.implant_sinus_protrusion_mm(r_direct, site, u_tilt, 11.7)
    assert prot_direct is not None and prot_direct > 0.05

    # 2. Exact AUDIT-V256 S-2 counterexample A: -950 ROI air connected via -700 air (< -500) to scan top,
    # passed both as SinusSegmentationResult AND via LabelMap(g.air_mask, A) (as in sinus_step.py:297,311)
    aff_s2 = np.diag([0.5, 0.5, 0.5, 1.0])
    d_s2 = np.full((48, 48, 48), 100, np.int16)
    d_s2[:16, 6:42, 6:42], d_s2[16:25, 6:42, 6:42] = -900, 850
    d_s2[25:33, 6:42, 6:42], d_s2[33:, 6:42, 6:42] = -950, -700
    v_s2 = _audit_vol(d_s2, aff_s2)
    g_s2 = sinus.segment_sinus_roi(
        v_s2, ((4.0, 4.0, 1.0), (19.0, 19.0, 16.0)), bone_threshold=500.0, air_threshold=-500.0
    )
    for mask_arg in (g_s2, LabelMap(g_s2.air_mask, aff_s2)):
        r_s2 = sinus.residual_bone_height(
            LabelMap(g_s2.bone_mask, aff_s2), mask_arg, v_s2, site_lps=(12.0, 12.0, 7.0), axis_lps=z_ax, error_budget_mm=0.5
        )
        assert r_s2.provenance["truncated_sinus"] is True
        assert sinus.implant_sinus_protrusion_mm(r_s2, (12.0, 12.0, 8.0), z_ax, 3.0) is None

    # 3. AUDIT-V256 S-2 counterexample B: 6 SO(3) grid orientations on 65^3 volume with -950/-700 air
    for ang in [(0, 0, 0), (14, 8, 12), (31, -11, 42), (0, 90, 0), (0, -90, 0), (90, 0, 0)]:
        rot6 = Rotation.from_euler("xyz", ang, degrees=True).as_matrix()
        aff6 = np.eye(4, dtype=np.float64)
        aff6[:3, :3] = rot6 * 0.5
        aff6[:3, 3] = -rot6 @ np.array([16.0, 16.0, 16.0], dtype=np.float64)
        kk, jj, ii = np.meshgrid(np.arange(65), np.arange(65), np.arange(65), indexing="ij")
        xyz = (aff6[:3, :3] @ np.vstack([ii.ravel(), jj.ravel(), kk.ravel()])) + aff6[:3, 3:4]
        xw, yw, zw = xyz[0].reshape(65, 65, 65), xyz[1].reshape(65, 65, 65), xyz[2].reshape(65, 65, 65)
        in_xy = (np.abs(xw) <= 5.0) & (np.abs(yw) <= 5.0)
        d6 = np.full((65, 65, 65), 100, np.int16)
        d6[in_xy & (zw < -2.01)] = -900
        d6[in_xy & (zw >= -2.01) & (zw <= 2.01)] = 850
        d6[in_xy & (zw > 2.01) & (zw <= 6.01)] = -950
        d6[in_xy & (zw > 6.01)] = -700
        v6 = _audit_vol(d6, aff6)
        g6 = sinus.segment_sinus_roi(
            v6, ((-6.0, -6.0, -9.0), (6.0, 6.0, 6.0)), bone_threshold=500.0, air_threshold=-500.0
        )
        for mask6 in (g6, LabelMap(g6.air_mask, aff6)):
            r6 = sinus.residual_bone_height(
                LabelMap(g6.bone_mask, aff6), mask6, v6, site_lps=(0.0, 0.0, -3.0), axis_lps=z_ax, error_budget_mm=0.5
            )
            assert r6.provenance["truncated_sinus"] is True

    # 4. AUDIT-V256 S-2 counterexample C: Two bone plates (d[2:5]=850 below oral cavity + d[16:25]=850 maxillary floor)
    d_two = d_s2.copy()
    d_two[33:, 6:42, 6:42] = -950
    d_two[2:5, 6:42, 6:42] = 850
    v_two = _audit_vol(d_two, aff_s2)
    g_two = sinus.segment_sinus_roi(
        v_two, ((4.0, 4.0, 1.0), (19.0, 19.0, 16.0)), bone_threshold=500.0, air_threshold=-500.0
    )
    mean_z_selected = float((np.nonzero(g_two.air_mask)[0] * 0.5).mean())
    assert mean_z_selected == pytest.approx(14.25, abs=0.5)
    r_two = sinus.residual_bone_height(
        LabelMap(g_two.bone_mask, aff_s2), LabelMap(g_two.air_mask, aff_s2), v_two,
        site_lps=(12.0, 12.0, 7.0), axis_lps=z_ax, error_budget_mm=0.5,
    )
    assert r_two.provenance["truncated_sinus"] is True


def test_audit_v256_p0_pn1_pn2_continuous_pchip_jacobian_single_band_and_full_3d_so3_fdi() -> None:
    """AUDIT-V256 P0 PN-1 & PN-2: Continuous PCHIP Jacobian J>=0.5, <=1 band for sphere at (0,-16,0) and all Y, plus full 3D Euler (17,35,45) & +-90 yaw FDI."""
    # 1. Exact AUDIT-V256 PN-1 sphere test at (0, -16, 0), (0, -17.2, 0), (0, -11.5, 0) + sweep across Y
    cfg_pn1 = pano.PanoConfig(3, 200, 0.5, 0.5, 16.0, 0.5, -1.0, 1.0, "mip", 5, 0.6, 1.6, 1.5, 10.0)
    v_ctrl = np.array([[-22, 15], [-12, -4], [-4, -16], [0, -18.5], [4, -16], [12, -4], [22, 15]], dtype=float)
    arc = pano.fit_arch_curve(np.c_[v_ctrl, np.zeros(7)], config=cfg_pn1)
    aff_p = np.diag([0.5, 0.5, 0.5, 1.0])
    aff_p[:3, 3] = [-34.0, -34.0, -2.0]
    k, j, i = np.ogrid[:9, :137, :137]
    xw, yw, zw = 0.5 * i - 34.0, 0.5 * j - 34.0, 0.5 * k - 2.0

    for yc, exact_bands in ((-17.2, 1), (-11.5, 0)):
        dp = np.where((xw ** 2 + (yw - yc) ** 2 + zw ** 2) <= 0.8 ** 2, 2000, 0).astype(np.int16)
        im = pano.render_panoramic(_audit_vol(dp, aff_p), arc, config=cfg_pn1)
        assert im.provenance["caustic_clamped"] is True
        cols = np.flatnonzero(im.image[2] > 500)
        n_bands = 0 if len(cols) == 0 else int(1 + np.count_nonzero(np.diff(cols) > 2))
        assert n_bands == exact_bands

    for yc in (-16.0, -18.0, -17.6, -16.8, -16.4, -15.6, -14.5, -13.0):
        dp = np.where((xw ** 2 + (yw - yc) ** 2 + zw ** 2) <= 0.8 ** 2, 2000, 0).astype(np.int16)
        im = pano.render_panoramic(_audit_vol(dp, aff_p), arc, config=cfg_pn1)
        assert im.provenance["caustic_clamped"] is True
        cols = np.flatnonzero(im.image[2] > 500)
        n_bands = 0 if len(cols) == 0 else int(1 + np.count_nonzero(np.diff(cols) > 2))
        assert n_bands <= 1, f"Sphere at yc={yc} split into {n_bands} ghost bands (cols={cols.tolist()})"

    # Continuous Jacobian check on GV = y field (ds = 1, 201 samples): col 41 never samples folded d = -2 (J < 0.05)
    cfg_y = pano.PanoConfig(3, 201, 1.0, 0.5, 16.0, 0.5, -1.0, 1.0, "mip", 5, 0.6, 1.6, 1.5, 10.0)
    arc_y = pano.fit_arch_curve(np.c_[v_ctrl, np.zeros(7)], config=cfg_y)
    dy_field = np.broadcast_to((0.5 * j - 34.0).astype(np.float32), (9, 137, 137)).copy()
    im_y = pano.render_panoramic(_audit_vol(dy_field, aff_p), arc_y, config=cfg_y)
    # At s=41 (y_arch ~ -18.49), folded d=-2 gave -16.497 (J = -0.0217 < 0.05); clamped d stays <= -16.65 (J >= 0.05)
    assert float(im_y.image[2, 41]) < -16.60

    # 2. Exact AUDIT-V256 PN-2 3D SO(3)/SE(3) counterexample: Euler (17, 35, 45) + (600, 0, 800) AND +-90 deg yaw
    cfg_pn2 = pano.PanoConfig(3, 201, 0.5, 0.5, 10.0, 0.5, -10.0, 20.0, "mip", 5, 0.6, 1.6, 1.5, 10.0)
    aff_0 = np.diag([0.5, 0.5, 0.5, 1.0])
    aff_0[:3, 3] = [-32.0, -32.0, -12.0]
    q = np.linspace(-2.0, 2.0, 11)
    cp = np.c_[22.0 * np.sin(q), -22.0 * np.cos(q), 0.0 * q]
    mask_teeth = np.zeros((70, 129, 129), dtype=bool)
    for a_rad in 0.15 * np.arange(-11, 12, 2):
        ii_t, jj_t = np.rint(2.0 * (22.0 * np.array([np.sin(a_rad), -np.cos(a_rad)]) + 32.0)).astype(int)
        mask_teeth[38:43, jj_t - 2 : jj_t + 3, ii_t - 2 : ii_t + 3] = True

    expected_fdi = [16, 15, 14, 13, 12, 11, 21, 22, 23, 24, 25, 26]
    ref_mid = None
    for ang, t_vec in (
        ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        ((17.0, 35.0, 45.0), (600.0, 0.0, 800.0)),
        ((0.0, 0.0, 90.0), (300.0, -400.0, 500.0)),
        ((0.0, 0.0, -90.0), (-250.0, 350.0, -450.0)),
    ):
        mat = np.eye(4, dtype=np.float64)
        mat[:3, :3] = Rotation.from_euler("xyz", ang, degrees=True).as_matrix()
        mat[:3, 3] = t_vec
        frames.assert_rigid(mat)
        v_pose = _audit_vol(np.zeros(mask_teeth.shape, np.int16), mat @ aff_0)
        a_pose = pano.fit_arch_curve(
            cp @ mat[:3, :3].T + np.asarray(t_vec), config=cfg_pn2, arch_jaw="upper", volume=v_pose
        )
        if ref_mid is None:
            ref_mid = a_pose.midline_s_mm
        else:
            assert a_pose.midline_s_mm == pytest.approx(ref_mid, abs=1e-5)
        f_pose = pano.assign_fdi_numbers(LabelMap(mask_teeth, mat @ aff_0), v_pose, a_pose, config=cfg_pn2)
        assert f_pose.status == "ok"
        assert [det.fdi for det in f_pose.detections] == expected_fdi


def test_audit_v256_p1_p2_s3_s4_s5_and_pn3_pn4_pn5_pn6() -> None:
    """AUDIT-V256 P1 & P2: Grazing rd==R+rho SE(3), RBH discretization_mm, 0.25mm^3 island SO(3), exact CPR step, +1000Z z=5 invariance, 38-deg oblique compare, oblique int32 scanline."""
    # 1. S-3 (P1): Exact grazing boundary rd == R + rho invariance under Euler (35, 45, 25) + (360, -480, 800)
    aff_s3 = np.eye(4, dtype=np.float64)
    b_s3 = np.zeros((27, 15, 15), dtype=bool)
    b_s3[4:13, 1:14, 1:14] = True
    b_s3[8, 8, 11] = False
    plat_s3 = np.array([9.0 - math.sqrt(3.0) / 2.0, 7.5, 5.0], dtype=np.float64)
    ax_s3 = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    v_s3 = _audit_vol(np.zeros((27, 15, 15), np.int16), aff_s3)
    ub0 = sinus.implant_sinus_protrusion_upper_bound_mm(
        LabelMap(b_s3, aff_s3), v_s3, platform_lps=plat_s3, axis_lps=ax_s3, length_mm=10.0, radius_mm=1.5
    )
    ff0 = sinus.implant_sinus_first_floor_protrusion_upper_bound_mm(
        LabelMap(b_s3, aff_s3), v_s3, platform_lps=plat_s3, axis_lps=ax_s3, length_mm=10.0, radius_mm=1.5
    )
    mat_s3 = np.eye(4, dtype=np.float64)
    mat_s3[:3, :3] = Rotation.from_euler("xyz", (35.0, 45.0, 25.0), degrees=True).as_matrix()
    mat_s3[:3, 3] = [360.0, -480.0, 800.0]
    frames.assert_rigid(mat_s3)
    v_s3_r = _audit_vol(v_s3.data, mat_s3 @ aff_s3)
    ub1 = sinus.implant_sinus_protrusion_upper_bound_mm(
        LabelMap(b_s3, mat_s3 @ aff_s3), v_s3_r,
        platform_lps=mat_s3[:3, :3] @ plat_s3 + mat_s3[:3, 3],
        axis_lps=mat_s3[:3, :3] @ ax_s3, length_mm=10.0, radius_mm=1.5,
    )
    ff1 = sinus.implant_sinus_first_floor_protrusion_upper_bound_mm(
        LabelMap(b_s3, mat_s3 @ aff_s3), v_s3_r,
        platform_lps=mat_s3[:3, :3] @ plat_s3 + mat_s3[:3, 3],
        axis_lps=mat_s3[:3, :3] @ ax_s3, length_mm=10.0, radius_mm=1.5,
    )
    assert ub1 == pytest.approx(ub0, abs=1e-10)
    assert ff1 == pytest.approx(ff0, abs=1e-10)

    # 2. S-4 (P1): ResidualBoneHeightResult.discretization_mm reflects directional 0.10 mm along +X on (0.2, 0.2, 2.0) while keeping K11 UNKNOWN
    aff_s4 = np.diag([0.2, 0.2, 2.0, 1.0])
    d_s4 = np.zeros((15, 50, 80), dtype=np.int16)
    d_s4[2:-2, 6:-6, 10:55] = 900
    d_s4[2:-2, 6:-6, 55:70] = -950
    v_s4 = _audit_vol(d_s4, aff_s4)
    r_s4 = sinus.residual_bone_height(
        LabelMap(d_s4 > 500, aff_s4), LabelMap(d_s4 < -500, aff_s4), v_s4,
        site_lps=(1.0, 6.0, 10.0), axis_lps=(1.0, 0.0, 0.0), error_budget_mm=0.5,
    )
    assert r_s4.discretization_mm == pytest.approx(0.10, abs=1e-12)
    assert r_s4.provenance["rbh_status"] == "UNKNOWN"

    # 3. S-5 (P2): 2-voxel (0.25 mm^3) bone island on 0.5 mm grid is NOT deleted when det drifts to 0.12499999999999992 under SO(3)
    aff_s5 = np.diag([0.5, 0.5, 0.5, 1.0])
    aff_s5[:3, 3] = [-12.0, -12.0, -12.0]
    d_s5 = np.zeros((49, 49, 49), dtype=np.int16)
    d_s5[22:25, 20:29, 20:29] = 900
    d_s5[18, 24, 24:26] = 900  # exact 2-voxel = 0.25 mm^3 island
    d_s5[26:29, 20:29, 20:29] = -900
    rot_s5 = Rotation.from_euler("xyz", (35.0, 45.0, 25.0), degrees=True).as_matrix()
    aff_s5_r = np.eye(4, dtype=np.float64)
    aff_s5_r[:3, :3] = rot_s5 @ aff_s5[:3, :3]
    aff_s5_r[:3, 3] = rot_s5 @ aff_s5[:3, 3]
    assert sinus._min_noise_voxels_for_affine(aff_s5) == 2
    assert sinus._min_noise_voxels_for_affine(aff_s5_r) == 2
    seg_s5 = sinus.segment_sinus_roi(
        _audit_vol(d_s5, aff_s5), ((-6.0, -6.0, -6.0), (6.0, 6.0, 6.0)),
        bone_threshold=500.0, air_threshold=-500.0,
    )
    assert bool(seg_s5.bone_mask[18, 24, 24:26].all()) is True

    # 4. PN-3 (P1): extract_cross_sections non-divisible width=10.2, height=16.3, step=0.5 has exact 0.5 mm coordinate steps
    cfg_c = pano.PanoConfig(3, 201, 0.5, 0.5, 10.0, 0.5, -10.0, 20.0, "mip", 5, 0.6, 1.6, 1.5, 10.0)
    q = np.linspace(-2.0, 2.0, 11)
    cp3 = np.c_[22.0 * np.sin(q), -22.0 * np.cos(q), 3.0 * np.sin(2.0 * q) + 4.0 * np.cos(q)]
    aff_cs = np.diag([0.5, 0.5, 0.5, 1.0])
    aff_cs[:3, 3] = [-35.0, -35.0, -20.0]
    v_cs = _audit_vol(np.zeros((81, 141, 141), np.float32), aff_cs)
    arc_cs = pano.fit_arch_curve(cp3, config=cfg_c)
    cs_res = pano.extract_cross_sections(
        v_cs, arc_cs, [10.0, 45.0], width_mm=10.2, height_mm=16.3, pixel_spacing_mm=0.5
    )
    assert np.allclose(np.diff(cs_res.u_mm_coords), 0.5, atol=1e-12)
    assert np.allclose(np.diff(cs_res.v_mm_coords), -0.5, atol=1e-12)

    # 5. PN-4 (P1): Arch at z = 5 with window [-10, 20] translated +1000 Z gives exact 0.0 GV image difference
    aff_p4 = np.diag([0.5, 0.5, 0.5, 1.0])
    aff_p4[:3, 3] = [-32.0, -32.0, -15.0]
    z_grid = (-15.0 + 0.5 * np.arange(91, dtype=np.float32))[:, None, None]
    d_p4 = np.broadcast_to(z_grid, (91, 129, 129)).copy()
    cp4 = np.c_[22.0 * np.sin(q), -22.0 * np.cos(q), np.full_like(q, 5.0)]
    v_p4_0 = _audit_vol(d_p4, aff_p4)
    a_p4_0 = pano.fit_arch_curve(cp4, config=cfg_c, volume=v_p4_0)
    im_p4_0 = pano.render_panoramic(v_p4_0, a_p4_0, config=cfg_c)

    aff_p4_t = aff_p4.copy()
    aff_p4_t[2, 3] += 1000.0
    v_p4_t = _audit_vol(d_p4, aff_p4_t)
    a_p4_t = pano.fit_arch_curve(cp4 + np.array([0.0, 0.0, 1000.0]), config=cfg_c, volume=v_p4_t)
    im_p4_t = pano.render_panoramic(v_p4_t, a_p4_t, config=cfg_c)
    assert float(np.max(np.abs(im_p4_0.image - im_p4_t.image))) == 0.0

    # 6. PN-5 (P1): Oblique 38-deg X-rotated 129^3 grid in compare_arch_control & _mask_seed_lps
    rot38 = Rotation.from_euler("x", 38.0, degrees=True).as_matrix()
    aff_p5 = np.eye(4, dtype=np.float64)
    aff_p5[:3, :3] = rot38 * 0.5
    aff_p5[:3, 3] = -rot38 @ np.array([32.0, 32.0, 32.0], dtype=np.float64)
    kk5, jj5, ii5 = np.meshgrid(np.arange(129), np.arange(129), np.arange(129), indexing="ij")
    xyz5 = (aff_p5[:3, :3] @ np.vstack([ii5.ravel(), jj5.ravel(), kk5.ravel()])) + aff_p5[:3, 3:4]
    x5 = xyz5[0].reshape(129, 129, 129)
    y5 = xyz5[1].reshape(129, 129, 129)
    z5 = xyz5[2].reshape(129, 129, 129)
    blk5 = (np.abs(x5) <= 6.01) & (np.abs(y5 + 12.0) <= 2.01) & (np.abs(z5) <= 1.01)
    d_p5 = np.where(blk5, 800, 0).astype(np.int16)
    rep5 = pano.compare_arch_control(_audit_vol(d_p5, aff_p5), [(-15.0, 0.0, 0.0), (0.0, -20.0, 0.0), (15.0, 0.0, 0.0)])
    assert rep5["mip_lps"] is not None
    assert float(np.linalg.norm(np.asarray(rep5["mip_lps"]) - np.array([0.0, -12.0, 0.0]))) < 0.25
    seed5 = pano._mask_seed_lps(blk5, aff_p5)
    assert seed5 is not None and abs(seed5[2]) < 1.0

    # 7. PN-6 (P2): Oblique ray y = 20 + x // 5 near (0, 20) vs far (-2_000_000_000, -399_999_980) agree identically
    img6 = np.zeros((120, 120), dtype=np.int16)
    for xv in range(10, 100):
        if (xv < 30 and xv % 5 < 2) or (xv >= 80 and xv % 5 >= 3):
            img6[20 + xv // 5, xv] = 600 + 600 * ((xv // 5) % 2)
    assert pano.scan_arch_median(img6, (105, 41), (0, 20)) == (57.0, 31.0)
    assert pano.scan_arch_median(img6, (105, 41), (-2_000_000_000, -399_999_980)) == (57.0, 31.0)


def test_audit_v256r_p0_s2a_stateless_labelmap_and_s2b_maxillary_roof_ethmoid() -> None:
    """AUDIT-V256R P0 S-2a & S-2b: Stateless LabelMap FOV truncation (SE(3) +100Z, 1-vox edit, 35 calls, partial-volume -998 bone, bone=180) and maxillary sinus beneath bony roof + ethmoid air."""
    assert not hasattr(sinus, "_SEG_AIR_META_CACHE")
    aff = np.diag([0.5, 0.5, 0.5, 1.0])
    z_ax = (0.0, 0.0, 1.0)

    # 1. S-2a: -950 ROI air + -450 outside air (air_threshold=-400, bone=350) under SE(3) +100Z, 1-vox edit,
    # partial-volume -998 HU voxel inside bone_mask, and 35 consecutive calls:
    d = np.full((48, 48, 48), 100, np.int16)
    d[:16, 6:42, 6:42], d[16:25, 6:42, 6:42], d[25:33, 6:42, 6:42], d[33:, 6:42, 6:42] = -900, 350, -950, -450
    g = sinus.segment_sinus_roi(_audit_vol(d, aff), ((4.0, 4.0, 1.0), (19.0, 19.0, 16.0)), bone_threshold=300.0, air_threshold=-400.0)
    assert g.provenance["truncated_sinus"] is True

    aff_z = aff.copy()
    aff_z[2, 3] += 100.0
    r_se3 = sinus.residual_bone_height(
        LabelMap(g.bone_mask, aff_z), LabelMap(g.air_mask, aff_z), _audit_vol(d, aff_z),
        site_lps=(12.0, 12.0, 107.0), axis_lps=z_ax, error_budget_mm=0.5,
    )
    assert r_se3.provenance["truncated_sinus"] is True
    assert sinus.implant_sinus_protrusion_mm(r_se3, (12.0, 12.0, 108.0), z_ax, 3.0) is None

    air_edited = g.air_mask.copy()
    air_edited[28, 20, 20] = False
    d_pv = d.copy()
    d_pv[20, 20, 20] = -998  # partial-volume air voxel inside bone_mask (reproducing real_upper maxilla_skull)
    for _ in range(35):
        _ = sinus.segment_sinus_roi(_audit_vol(d, aff), ((4.0, 4.0, 1.0), (19.0, 19.0, 16.0)), bone_threshold=300.0, air_threshold=-400.0)
    r_edit = sinus.residual_bone_height(
        LabelMap(g.bone_mask, aff), LabelMap(air_edited, aff), _audit_vol(d_pv, aff),
        site_lps=(12.0, 12.0, 7.0), axis_lps=z_ax, error_budget_mm=0.5,
    )
    assert r_edit.provenance["truncated_sinus"] is True
    assert sinus.implant_sinus_protrusion_mm(r_edit, (12.0, 12.0, 8.0), z_ax, 3.0) is None

    # Low-bone (bone=180, -950/-700):
    d_lowb = np.full((48, 48, 48), 100, np.int16)
    d_lowb[:16, 6:42, 6:42], d_lowb[16:25, 6:42, 6:42], d_lowb[25:33, 6:42, 6:42], d_lowb[33:, 6:42, 6:42] = -900, 180, -950, -700
    g_lowb = sinus.segment_sinus_roi(_audit_vol(d_lowb, aff), ((4.0, 4.0, 1.0), (19.0, 19.0, 16.0)), bone_threshold=150.0, air_threshold=-500.0)
    r_lowb = sinus.residual_bone_height(
        LabelMap(g_lowb.bone_mask, aff), LabelMap(g_lowb.air_mask, aff), _audit_vol(d_lowb, aff),
        site_lps=(12.0, 12.0, 7.0), axis_lps=z_ax, error_budget_mm=0.5,
    )
    assert r_lowb.provenance["truncated_sinus"] is True
    assert sinus.implant_sinus_protrusion_mm(r_lowb, (12.0, 12.0, 8.0), z_ax, 3.0) is None

    # 2. S-2b: Oral (0..7.5) + alveolar floor (8..12) + maxillary sinus (12.5..20.0, i_max truncated) +
    # bony roof (20.5..21.5) + ethmoid air (22..24.5), both without and with bottom mandible cap (1..2):
    d2 = np.full((52, 48, 48), 100, np.int16)
    d2[:16, 6:42, 6:42], d2[16:25, 6:42, 6:42], d2[25:41, 6:42, 6:48] = -900, 850, -950
    d2[41:44, 6:42, 6:42], d2[44:50, 6:42, 6:42] = 850, -900
    for with_mandible, bridge_mandible in ((False, False), (True, False), (True, True)):
        d_work = d2.copy()
        if with_mandible:
            d_work[2:5, 6:42, 6:42] = 850
        if bridge_mandible:
            d_work[5:16, 6:9, 6:9] = 850  # 3D occlusal bridge connecting mandible & maxilla (n_b_comp == 1)
        g2 = sinus.segment_sinus_roi(_audit_vol(d_work, aff), ((4.0, 4.0, 1.0), (19.0, 19.0, 25.0)), bone_threshold=500.0, air_threshold=-500.0)
        mean_z = float(np.nonzero(g2.air_mask)[0].mean() * 0.5)
        assert mean_z == pytest.approx(16.25, abs=0.5)
        assert g2.provenance["truncated_sinus"] is True
        r2 = sinus.residual_bone_height(
            LabelMap(g2.bone_mask, aff), LabelMap(g2.air_mask, aff), _audit_vol(d_work, aff),
            site_lps=(12.0, 12.0, 7.0), axis_lps=z_ax, error_budget_mm=0.5,
        )
        assert r2.provenance["truncated_sinus"] is True
        assert r2.rbh_mm == pytest.approx(4.5, abs=0.3)


def test_audit_v256r_p1_p2_pn1_pn2_pn4_pn6() -> None:
    """AUDIT-V256R P1 & P2: Asymmetric +-90/-85 yaw, narrow horseshoe Voronoi & R=12 0-clamp, [0,20] & tight-Z +1000Z invariance, slope 3/7 int32 clip."""
    aff = np.diag([0.5, 0.5, 0.5, 1.0])
    cfg = pano.PanoConfig(3, 200, 0.5, 0.5, 16.0, 0.5, -1.0, 1.0, "mip", 5, 0.6, 1.6, 1.5, 10.0)

    # 1. PN-2 (P1): Asymmetric arch q in [-1.8, 2.0] passes at +-90 and +-85 deg yaw with invariant midline
    qa = np.linspace(-1.8, 2.0, 11)
    cpa = np.c_[22.0 * np.sin(qa), -22.0 * np.cos(qa), 0.0 * qa]
    arc_ref = pano.fit_arch_curve(cpa, config=cfg)
    for yaw_deg in (-90.0, -85.0, 85.0, 90.0):
        rot_y = Rotation.from_euler("z", yaw_deg, degrees=True).as_matrix()
        arc_y = pano.fit_arch_curve(cpa @ rot_y.T, config=cfg)
        assert arc_y.midline_s_mm == pytest.approx(arc_ref.midline_s_mm, abs=1e-6)

    # 2. PN-1 (P1): (a) Narrow horseshoe (r_min=9.247 > 8.0) off-center sphere (1, 20, 0) produces 1 single band;
    # (b) Non-caustic R=12 circle has caustic_clamped=False and 0 masked samples.
    tt = np.linspace(-math.pi, 0.0, 7)
    h_ctrl = np.vstack(
        [[[-5.5, 22.0, 0.0], [-8.5, 11.0, 0.0]], np.c_[10.5 * np.cos(tt), 10.5 * np.sin(tt), 0.0 * tt], [[8.5, 11.0, 0.0], [5.5, 22.0, 0.0]]]
    )
    ah = pano.fit_arch_curve(h_ctrl, config=cfg)
    assert ah.min_curvature_radius_mm > 8.0
    aff_p = aff.copy()
    aff_p[:3, 3] = [-34.0, -34.0, -2.0]
    k, j, i = np.ogrid[:9, :137, :137]
    d_hs = np.where((0.5 * i - 35.0) ** 2 + (0.5 * j - 54.0) ** 2 + (0.5 * k - 2.0) ** 2 <= 0.8 ** 2, 2000, 0).astype(np.int16)
    im_hs = pano.render_panoramic(_audit_vol(d_hs, aff_p), ah, config=cfg)
    cols_hs = np.flatnonzero(im_hs.image[2] > 500)
    n_bands_hs = 0 if len(cols_hs) == 0 else int(1 + np.count_nonzero(np.diff(cols_hs) > 2))
    assert n_bands_hs == 1

    qc = np.linspace(-1.6, 1.6, 13)
    ar12 = pano.fit_arch_curve(np.c_[12.0 * np.sin(qc), -12.0 * np.cos(qc), np.zeros_like(qc)], config=cfg)
    im_r12 = pano.render_panoramic(_audit_vol(np.zeros((9, 137, 137), np.int16), aff_p), ar12, config=cfg)
    assert im_r12.provenance["caustic_clamped"] is False
    assert im_r12.provenance["caustic_masked_samples"] == 0

    # 3. PN-4 (P1): Window [0, 20] at z=5 (+1000 Z -> 0.0 GV diff) AND tight-Z arch_z=10, vol Z in [-15, 25], cfg=[-10, 20] (+1000 Z -> 0.0 GV diff)
    q = np.linspace(-2.0, 2.0, 11)
    aff4 = aff.copy()
    aff4[:3, 3] = [-32.0, -32.0, -15.0]
    aff4_s = aff4.copy()
    aff4_s[2, 3] += 1000.0

    cfg4a = pano.PanoConfig(3, 201, 0.5, 0.5, 10.0, 0.5, 0.0, 20.0, "mip", 5, 0.6, 1.6, 1.5, 10.0)
    d4a = np.broadcast_to((0.5 * np.arange(91, dtype=np.float32) - 15.0)[:, None, None], (91, 129, 129)).copy()
    c4a = np.c_[22.0 * np.sin(q), -22.0 * np.cos(q), np.full_like(q, 5.0)]
    im0a = pano.render_panoramic(_audit_vol(d4a, aff4), pano.fit_arch_curve(c4a, config=cfg4a, volume=_audit_vol(d4a, aff4)), config=cfg4a)
    im1a = pano.render_panoramic(_audit_vol(d4a, aff4_s), pano.fit_arch_curve(c4a + [0.0, 0.0, 1000.0], config=cfg4a, volume=_audit_vol(d4a, aff4_s)), config=cfg4a)
    assert im0a.provenance["z_window_mode"] == im1a.provenance["z_window_mode"] == "arch_relative"
    assert float(np.max(np.abs(im0a.image - im1a.image))) == 0.0

    cfg4b = pano.PanoConfig(3, 201, 0.5, 0.5, 10.0, 0.5, -10.0, 20.0, "mip", 5, 0.6, 1.6, 1.5, 10.0)
    d4b = np.broadcast_to((0.5 * np.arange(81, dtype=np.float32) - 15.0)[:, None, None], (81, 129, 129)).copy()
    c4b = np.c_[22.0 * np.sin(q), -22.0 * np.cos(q), np.full_like(q, 10.0)]
    im0b = pano.render_panoramic(_audit_vol(d4b, aff4), pano.fit_arch_curve(c4b, config=cfg4b, volume=_audit_vol(d4b, aff4)), config=cfg4b)
    im1b = pano.render_panoramic(_audit_vol(d4b, aff4_s), pano.fit_arch_curve(c4b + [0.0, 0.0, 1000.0], config=cfg4b, volume=_audit_vol(d4b, aff4_s)), config=cfg4b)
    assert im0b.provenance["z_window_mode"] == im1b.provenance["z_window_mode"] == "arch_relative"
    assert float(np.max(np.abs(im0b.image - im1b.image))) == 0.0

    # 4. PN-6 (P2): Fractional border hit on slope 3/7 from (100, 31) to (-40, -29) vs (-1399999900, -599999969)
    img6 = np.zeros((120, 120), dtype=np.int16)
    for xv in range(28, 100):
        yv = -29 + ((xv + 40) * 3) // 7
        if 0 <= yv < 120:
            img6[yv, xv] = 600 + 400 * (xv % 3)
    assert pano.scan_arch_median(img6, (100, 31), (-40, -29)) == pano.scan_arch_median(
        img6, (100, 31), (-1_399_999_900, -599_999_969)
    )


def test_audit_v256r2_s2b_atrophic_offset_mandible_and_pn4_pn6() -> None:
    """AUDIT-V256R2 P0/P1/P2: Atrophic 2mm floor vs 4mm mandible, offset mandible bz_min=2mm, symmetric vol[-15,25] z=5 & tighter-Z vol[-15,22] z=13 +1000Z, steep negative slope -1/5 far ray."""
    aff = np.diag([0.5, 0.5, 0.5, 1.0])
    z_ax = (0.0, 0.0, 1.0)

    # 1. P0 S-2b (a): Atrophic 2.0 mm maxillary floor vs thicker 4.0 mm mandible (both disconnected and 3D-bridged)
    da = np.full((56, 48, 48), 100, np.int16)
    da[2:10, 6:42, 6:42], da[10:20, 6:42, 6:42], da[20:24, 6:42, 6:42], da[24:, 6:42, 6:42] = 850, -900, 850, -950
    for bridged in (False, True):
        da_w = da.copy()
        if bridged:
            da_w[10:20, 6:9, 6:9] = 850
        ga = sinus.segment_sinus_roi(_audit_vol(da_w, aff), ((4.0, 4.0, 1.0), (19.0, 19.0, 24.0)), bone_threshold=500.0, air_threshold=-500.0)
        assert float(np.nonzero(ga.air_mask)[0].mean() * 0.5) == pytest.approx(18.0, abs=0.25)
        assert ga.provenance["truncated_sinus"] is True
        ga_19 = sinus.segment_sinus_roi(_audit_vol(da_w[:40], aff), ((4.0, 4.0, 1.0), (19.0, 19.0, 19.0)), bone_threshold=500.0, air_threshold=-500.0)
        assert float(np.nonzero(ga_19.air_mask)[0].mean() * 0.5) == pytest.approx(15.5, abs=0.25)
        assert ga_19.provenance["truncated_sinus"] is True
        ra = sinus.residual_bone_height(
            LabelMap(ga.bone_mask, aff), LabelMap(ga.air_mask, aff), _audit_vol(da_w, aff),
            site_lps=(12.0, 12.0, 9.5), axis_lps=z_ax, error_budget_mm=0.5,
        )
        assert ra.provenance["truncated_sinus"] is True
        assert ra.rbh_mm == pytest.approx(2.0, abs=0.3)

    # 1. P0 S-2b (b): Offset mandible 2.0 mm above z0 (bz_min=2.0 > 1.25) with 3.5 mm maxillary floor (disconnected & bridged)
    db = np.full((56, 48, 48), 100, np.int16)
    db[4:8, 6:42, 6:42], db[8:20, 6:42, 6:42], db[20:27, 6:42, 6:42], db[27:, 6:42, 6:42] = 850, -900, 850, -950
    for bridged in (False, True):
        db_w = db.copy()
        if bridged:
            db_w[8:20, 6:9, 6:9] = 850
        gb = sinus.segment_sinus_roi(_audit_vol(db_w, aff), ((4.0, 4.0, 0.0), (19.0, 19.0, 24.0)), bone_threshold=500.0, air_threshold=-500.0)
        assert float(np.nonzero(gb.air_mask)[0].mean() * 0.5) == pytest.approx(18.75, abs=0.25)
        assert gb.provenance["truncated_sinus"] is True
        gb_19 = sinus.segment_sinus_roi(_audit_vol(db_w[:40], aff), ((4.0, 4.0, 0.0), (19.0, 19.0, 19.0)), bone_threshold=500.0, air_threshold=-500.0)
        assert float(np.nonzero(gb_19.air_mask)[0].mean() * 0.5) == pytest.approx(16.25, abs=0.25)
        assert gb_19.provenance["truncated_sinus"] is True

    # 2. P1 PN-4: Symmetric 81-slice vol Z in [-15, 25] at arch_z=5 AND tighter-Z 75-slice vol Z in [-15, 22] at arch_z=13 under +1000 Z
    cfg4 = pano.PanoConfig(3, 201, 0.5, 0.5, 10.0, 0.5, -10.0, 20.0, "mip", 5, 0.6, 1.6, 1.5, 10.0)
    aff4 = aff.copy()
    aff4[:3, 3] = [-32.0, -32.0, -15.0]
    aff4_s = aff4.copy()
    aff4_s[2, 3] += 1000.0
    q = np.linspace(-2.0, 2.0, 11)
    d81 = np.broadcast_to((0.5 * np.arange(81, dtype=np.float32) - 15.0)[:, None, None], (81, 129, 129)).copy()
    c5 = np.c_[22.0 * np.sin(q), -22.0 * np.cos(q), np.full_like(q, 5.0)]
    im0 = pano.render_panoramic(_audit_vol(d81, aff4), pano.fit_arch_curve(c5, config=cfg4, volume=_audit_vol(d81, aff4)), config=cfg4)
    im1 = pano.render_panoramic(_audit_vol(d81, aff4_s), pano.fit_arch_curve(c5 + [0.0, 0.0, 1000.0], config=cfg4, volume=_audit_vol(d81, aff4_s)), config=cfg4)
    assert im0.provenance["z_window_mode"] == im1.provenance["z_window_mode"] == "arch_relative"
    assert float(np.max(np.abs(im0.image - im1.image))) == 0.0

    d75 = d81[:75]
    c13 = np.c_[22.0 * np.sin(q), -22.0 * np.cos(q), np.full_like(q, 13.0)]
    im13_0 = pano.render_panoramic(_audit_vol(d75, aff4), pano.fit_arch_curve(c13, config=cfg4, volume=_audit_vol(d75, aff4)), config=cfg4)
    im13_1 = pano.render_panoramic(_audit_vol(d75, aff4_s), pano.fit_arch_curve(c13 + [0.0, 0.0, 1000.0], config=cfg4, volume=_audit_vol(d75, aff4_s)), config=cfg4)
    assert im13_0.provenance["z_window_mode"] == im13_1.provenance["z_window_mode"] == "arch_relative"
    assert float(np.max(np.abs(im13_0.image - im13_1.image))) == 0.0

    # 3. P2 PN-6: Steep negative slope -1/5 from (60, 10) to (38, 120) vs (60 - 2e8, 10 + 1e9)
    img_neg = np.zeros((120, 120), dtype=np.int16)
    for yv in range(10, 120):
        img_neg[yv, 60 + int((yv - 10) * (-22.0) / 110.0)] = 1600 if ((yv - 10) % 5 == 0 and yv > 10) else 900
    assert pano.scan_arch_median(img_neg, (60, 10), (38, 120)) == (49.0, 65.0)
    assert pano.scan_arch_median(img_neg, (60, 10), (60 - 200_000_000, 10 + 1_000_000_000)) == (49.0, 65.0)
