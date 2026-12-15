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

from ivn import pano, sinus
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
    # PN-6: Collinear far off-image int32 endpoint (-2e9, 59) matches on-image (0, 60) with 0.0 px shift:
    img = np.zeros((120, 120), dtype=np.int16)
    for x_i in range(10, 110):
        img[60, x_i] = 600 + (x_i % 10) * 60
    m_on = pano.scan_arch_median(img, (100, 60), (0, 60))
    m_far = pano.scan_arch_median(img, (100, 60), (-2_000_000_000, 59))
    assert m_on == (57.0, 60.0)
    assert m_far == m_on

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
