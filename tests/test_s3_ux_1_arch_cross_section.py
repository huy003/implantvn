"""Verification suite for S3-UX-1: panoramic arch spline & 1 mm cross-sectional slice engine."""
from __future__ import annotations

import ast
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ivn.arch_cross_section import (
    F06_INTENSITY_LABEL,
    F06_INTENSITY_NOTE,
    ArchCrossSectionError,
    extract_arch_control_points_from_teeth,
    fit_dental_arch_curve,
    generate_cross_section_planes,
    project_implant_to_cross_section,
    project_polyline_to_cross_section,
    project_polylines_to_cross_sections,
    sample_cross_section_volume,
)
from ivn.decision.model import ImplantPlan
from ivn.frames import assert_rigid

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "ivn" / "arch_cross_section.py"


def _make_circular_arc(radius: float = 25.0, sweep_deg: float = 120.0, n_pts: int = 25, z: float = 0.0) -> np.ndarray:
    half = math.radians(sweep_deg) * 0.5
    theta = np.linspace(-half, half, n_pts)
    return np.column_stack([radius * np.cos(theta), radius * np.sin(theta), np.full(n_pts, z)])


def _make_mandibular_arch(n_pts: int = 19, z: float = -10.0) -> np.ndarray:
    """Standard CBCT_LPS Right (-X) -> Anterior (-Y) -> Left (+X) parabolic dental arch."""
    t = np.linspace(-1.0, 1.0, n_pts)
    x = 26.0 * t
    y = -24.0 + 42.0 * (t * t)
    return np.column_stack([x, y, np.full(n_pts, z)])


def _make_rigid_matrix(seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    rot = Rotation.random(random_state=rng).as_matrix()
    trans = np.array([137.4, -284.9, 91.25], dtype=np.float64)
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot
    mat[:3, 3] = trans
    assert_rigid(mat, tol=1e-12)
    return mat


def _apply_rigid(mat: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return pts @ mat[:3, :3].T + mat[:3, 3][None, :]


def _assert_governance_fields(obj: object) -> None:
    assert getattr(obj, "frame") == "CBCT_LPS"
    assert getattr(obj, "status") == "ESTIMATED"
    assert getattr(obj, "requires_doctor_confirmation") is True
    assert getattr(obj, "f06_intensity_note") == F06_INTENSITY_NOTE
    assert F06_INTENSITY_NOTE == "GV chưa hiệu chuẩn — không quy đổi HU"


# ---------------------------------------------------------------------------
# 1. Exact Circular Arc Ground Truth & Right-Handed Orthonormal Frame
# ---------------------------------------------------------------------------


def test_circular_arc_ground_truth_and_frame_orthonormality() -> None:
    radius = 25.0
    sweep_deg = 120.0
    pts = _make_circular_arc(radius=radius, sweep_deg=sweep_deg, n_pts=25, z=5.0)
    arch = fit_dental_arch_curve(pts, occlusal_up_lps=(0.0, 0.0, 1.0))

    _assert_governance_fields(arch)
    exact_len = radius * (2.0 * math.pi / 3.0)
    assert abs(arch.total_arc_length_mm - exact_len) <= 1e-3

    # Exact chord ground truth: 2 R sin(theta/2) = 2 * 25 * sin(60 deg)
    exact_chord = 2.0 * radius * math.sin(math.radians(sweep_deg) * 0.5)
    assert abs(arch.total_chord_length_mm - exact_chord) <= 1e-12

    # Curvature near interior midpoint matches 1 / 25 mm^-1 closely
    mid_kappa = arch.evaluate_curvature_at(0.5 * arch.total_arc_length_mm)
    assert abs(mid_kappa - (1.0 / radius)) <= 1e-3
    assert abs(1.0 / mid_kappa - radius) <= 0.05
    # Natural cubic spline C''=0 endpoint clamping produces ~20% boundary curvature overshoot
    assert arch.min_curvature_radius_mm >= 19.0

    # Strict right-handed orthonormal triad (T, N, B) at every sample + continuous outward normal
    center = np.array([0.0, 0.0, 5.0])
    for i in range(len(arch.sample_s_mm)):
        p = arch.sample_points_lps[i]
        t_v = arch.sample_tangents_lps[i]
        n_v = arch.sample_normals_lps[i]
        b_v = arch.sample_binormals_lps[i]
        mat = np.column_stack([t_v, n_v, b_v])
        ortho_err = float(np.max(np.abs(mat.T @ mat - np.eye(3))))
        det_val = float(np.linalg.det(mat))
        assert ortho_err <= 1e-12
        assert abs(det_val - 1.0) <= 1e-12

        # Outward radial unit vector from circle center matches buccal normal N(s)
        radial_out = p - center
        radial_out /= np.linalg.norm(radial_out)
        assert float(np.dot(n_v, radial_out)) >= 0.999
        # Consistently outward relative to arch centroid
        to_curve = p - np.asarray(arch.centroid_lps)
        assert float(np.dot(n_v, to_curve)) > 0.0

        if i > 0:
            assert float(np.dot(arch.sample_normals_lps[i - 1], n_v)) > 0.0

    # Also verify arbitrary continuous evaluation s via evaluate_frame_at
    for frac in (0.0, 0.17, 0.5, 0.83, 1.0):
        s_q = frac * arch.total_arc_length_mm
        _, t_v, n_v, b_v = arch.evaluate_frame_at(s_q)
        mat = np.column_stack([t_v, n_v, b_v])
        assert float(np.max(np.abs(mat.T @ mat - np.eye(3)))) <= 1e-12
        assert abs(float(np.linalg.det(mat)) - 1.0) <= 1e-12


def test_mandibular_arch_right_to_left_buccal_and_occlusal_axes() -> None:
    pts = _make_mandibular_arch(n_pts=21, z=0.0)
    arch = fit_dental_arch_curve(pts, occlusal_up_lps=(0.0, 0.0, 1.0))
    mid_idx = len(arch.sample_s_mm) // 2

    # At anterior midline (0, -24, 0), Right->Left tangent is +X, outward labial normal is -Y
    assert arch.sample_tangents_lps[mid_idx, 0] > 0.99
    assert arch.sample_normals_lps[mid_idx, 1] < -0.99
    # Right-handed (T, N, B) => B = T x N = -Z on Right->Left arch
    assert arch.sample_binormals_lps[mid_idx, 2] < -0.99

    # Parabola x=26t, y=-24+42t^2 has analytic anterior vertex radius R = 26^2 / 84 = 8.05 mm
    xsec = generate_cross_section_planes(arch, step_mm=1.0, width_mm=12.0, height_mm=24.0)
    _assert_governance_fields(xsec)
    assert not xsec.caustic_foldover_risk
    xsec_fold = generate_cross_section_planes(arch, step_mm=1.0, width_mm=20.0, height_mm=24.0)
    assert xsec_fold.caustic_foldover_risk is True

    # Plane v_axis aligns with supplied occlusal_up_lps (+Z) while u_axis remains outward buccal (-Y)
    mid_plane = xsec.planes[len(xsec.planes) // 2]
    assert mid_plane.u_axis_lps[1] < -0.99
    assert mid_plane.v_axis_lps[2] > 0.99
    assert mid_plane.v_sign_vs_binormal == -1
    assert_rigid(mid_plane.plane_to_lps, tol=1e-12)
    assert_rigid(mid_plane.lps_to_plane, tol=1e-12)
    assert np.allclose(mid_plane.plane_to_lps @ mid_plane.lps_to_plane, np.eye(4), atol=1e-12)


# ---------------------------------------------------------------------------
# 2. Automatic Arch-Ridge Extraction from Segmented Teeth Points (N >= 500)
# ---------------------------------------------------------------------------


def test_fit_arch_from_segmented_teeth_cloud() -> None:
    rng = np.random.default_rng(7)
    n_teeth = 1200
    t = rng.uniform(-1.0, 1.0, size=n_teeth)
    x_c = 25.0 * t
    y_c = -22.0 + 38.0 * (t * t)
    # Add realistic buccolingual & occlusoapical tooth crown/root thickness
    radial_noise = rng.normal(0.0, 1.2, size=n_teeth)
    tx = np.full(n_teeth, 25.0)
    ty = 76.0 * t
    tnorm = np.hypot(tx, ty)
    nx = -ty / tnorm
    ny = tx / tnorm
    z = rng.uniform(-10.0, 4.0, size=n_teeth)
    teeth_pts = np.column_stack([x_c + radial_noise * nx, y_c + radial_noise * ny, z])

    extracted = extract_arch_control_points_from_teeth(teeth_pts, occlusal_up_lps=(0.0, 0.0, 1.0))
    assert extracted.shape == (13, 3)
    # Ordered Right (-X) -> Left (+X)
    assert extracted[0, 0] < extracted[-1, 0]

    arch = fit_dental_arch_curve(teeth_points_lps=teeth_pts, occlusal_up_lps=(0.0, 0.0, 1.0))
    _assert_governance_fields(arch)
    assert arch.source == "teeth_points"
    assert 60.0 <= arch.total_arc_length_mm <= 130.0
    # Every frame strictly right-handed orthonormal
    for i in range(len(arch.sample_s_mm)):
        mat = np.column_stack(
            [arch.sample_tangents_lps[i], arch.sample_normals_lps[i], arch.sample_binormals_lps[i]]
        )
        assert float(np.max(np.abs(mat.T @ mat - np.eye(3)))) <= 1e-12
        assert abs(float(np.linalg.det(mat)) - 1.0) <= 1e-12

    # SE(3) invariance for automatic teeth-cloud extraction too
    rigid = _make_rigid_matrix(123)
    teeth_rot = _apply_rigid(rigid, teeth_pts)
    up_rot = rigid[:3, :3] @ np.array([0.0, 0.0, 1.0])
    arch_rot = fit_dental_arch_curve(teeth_points_lps=teeth_rot, occlusal_up_lps=up_rot)
    assert abs(arch_rot.total_arc_length_mm - arch.total_arc_length_mm) <= 1e-9
    assert np.allclose(
        arch_rot.control_points_lps, _apply_rigid(rigid, arch.control_points_lps), atol=1e-9
    )


# ---------------------------------------------------------------------------
# 3. Synchronized Planes, Ruler Ticks, Curved-vs-Chord & Canal / Implant Projections
# ---------------------------------------------------------------------------


def test_cross_section_spacing_ruler_ticks_and_curved_vs_chord() -> None:
    pts = _make_circular_arc(radius=25.0, sweep_deg=120.0, n_pts=25)
    arch = fit_dental_arch_curve(pts, occlusal_up_lps=(0.0, 0.0, 1.0))
    xsec = generate_cross_section_planes(arch, step_mm=1.0, width_mm=20.0, height_mm=24.0, tick_step_mm=1.0)

    assert len(xsec.planes) == int(math.floor(arch.total_arc_length_mm)) + 1
    s_vals = np.array([p.s_mm for p in xsec.planes])
    assert np.allclose(np.diff(s_vals), 1.0, atol=1e-12)
    assert xsec.overall_chord_to_arc_ratio < 1.0
    assert abs(xsec.total_curved_arc_length_mm - arch.total_arc_length_mm) <= 1e-12
    assert abs(xsec.total_chord_length_mm - arch.total_chord_length_mm) <= 1e-12

    p0 = xsec.planes[0]
    p10 = xsec.planes[10]
    assert p0.ruler_u_ticks_mm[0] == -10.0 and p0.ruler_u_ticks_mm[-1] == 10.0
    assert 0.0 in p0.ruler_u_ticks_mm and 0.0 in p0.ruler_v_ticks_mm
    assert p0.ruler_v_ticks_mm[0] == -12.0 and p0.ruler_v_ticks_mm[-1] == 12.0
    assert p0.ruler_u_major_ticks_mm == (-10.0, -5.0, 0.0, 5.0, 10.0)
    assert p10.segment_curved_mm == pytest.approx(1.0, abs=1e-12)
    assert 0.0 < p10.segment_chord_mm < p10.segment_curved_mm
    assert p10.arc_minus_chord_mm > 0.0
    assert 0.99 < p10.chord_to_arc_ratio < 1.0

    # Configurable step sizes 0.5 mm and 5.0 mm
    xsec_fine = generate_cross_section_planes(arch, step_mm=0.5)
    xsec_coarse = generate_cross_section_planes(arch, step_mm=5.0)
    assert np.allclose(np.diff([p.s_mm for p in xsec_fine.planes]), 0.5, atol=1e-12)
    assert np.allclose(np.diff([p.s_mm for p in xsec_coarse.planes]), 5.0, atol=1e-12)

    # Tight curve width exceeding 2*R triggers caustic fold-over warning cleanly
    xsec_wide = generate_cross_section_planes(arch, step_mm=1.0, width_mm=60.0)
    assert xsec_wide.caustic_foldover_risk is True
    assert any("CAUSTIC_SLICE_FOLDOVER_RISK" in w for w in xsec_wide.cpr_distortion_warnings)


def test_exact_canal_polyline_piercing_and_implant_projection() -> None:
    pts = _make_circular_arc(radius=25.0, sweep_deg=120.0, n_pts=25, z=0.0)
    arch = fit_dental_arch_curve(pts, occlusal_up_lps=(0.0, 0.0, 1.0))
    xsec = generate_cross_section_planes(arch, step_mm=1.0, width_mm=20.0, height_mm=30.0)

    plane = xsec.planes[26]
    u_true = -2.35
    v_true = -9.40
    # Construct oblique canal segment piercing plane at exact (u_true, v_true, w=0) at 60 deg from plane
    angle_rad = math.radians(60.0)
    dir_loc = np.array([math.cos(angle_rad), 0.0, math.sin(angle_rad)])
    # Center crossing at t = 0.35 along segment length 10 mm
    p_hit_loc = np.array([u_true, v_true, 0.0])
    q0_loc = p_hit_loc - 3.5 * dir_loc
    q1_loc = p_hit_loc + 6.5 * dir_loc
    q_lps = np.vstack([q0_loc, q1_loc]) @ plane.plane_to_lps[:3, :3].T + plane.plane_to_lps[:3, 3]

    proj = project_polyline_to_cross_section(
        q_lps, plane, canal_radius_mm=1.5, safety_margin_mm=2.0, polyline_id="IAN_left"
    )
    _assert_governance_fields(proj)
    assert len(proj.hits) == 1
    hit = proj.hits[0]
    assert abs(hit.u_buccal_mm - u_true) <= 1e-10
    assert abs(hit.v_vertical_mm - v_true) <= 1e-10
    assert abs(hit.piercing_angle_deg - 60.0) <= 1e-10
    assert abs(hit.angle_from_normal_deg - 30.0) <= 1e-10
    assert hit.in_plane_bounds is True
    assert hit.is_coplanar_segment is False
    assert hit.canal_radius_mm == pytest.approx(1.5)
    assert hit.safety_radius_mm == pytest.approx(3.5)

    # Also test vertex exactly on plane deduplication (2 segments meeting at w=0 => 1 hit!)
    q_mid_loc = np.array([1.25, -5.5, 0.0])
    q_vtx_lps = (
        np.vstack([np.array([1.25, -5.5, -4.0]), q_mid_loc, np.array([1.25, -5.5, 4.0])])
        @ plane.plane_to_lps[:3, :3].T
        + plane.plane_to_lps[:3, 3]
    )
    proj_vtx = project_polyline_to_cross_section(q_vtx_lps, plane)
    assert len(proj_vtx.hits) == 1
    assert abs(proj_vtx.hits[0].u_buccal_mm - 1.25) <= 1e-10
    assert abs(proj_vtx.hits[0].v_vertical_mm + 5.5) <= 1e-10
    assert abs(proj_vtx.hits[0].piercing_angle_deg - 90.0) <= 1e-10

    # Test ImplantPlan projection onto nearest plane & explicit plane index
    plat_loc = np.array([0.0, 4.0, 0.0])
    axis_loc = np.array([0.0, -1.0, 0.0])  # straight down along -v (apical)
    plat_lps = tuple((plane.plane_to_lps[:3, :3] @ plat_loc + plane.plane_to_lps[:3, 3]).tolist())
    axis_lps = tuple((plane.plane_to_lps[:3, :3] @ axis_loc).tolist())
    implant = ImplantPlan(
        implant_kind="standard",
        diameter_mm=4.0,
        length_mm=10.0,
        platform_lps=plat_lps,
        axis_lps=axis_lps,
        graft_type="none",
        platform_diameter_mm=4.2,
        collar_height_mm=1.0,
        apex_diameter_mm=3.6,
    )
    imp_proj = project_implant_to_cross_section(implant, xsec, canal_projections=[proj])
    _assert_governance_fields(imp_proj)
    assert imp_proj.plane_index == 26
    assert imp_proj.selection_mode == "nearest"
    assert abs(imp_proj.platform_uv_mm[0] - 0.0) <= 1e-10
    assert abs(imp_proj.platform_uv_mm[1] - 4.0) <= 1e-10
    assert abs(imp_proj.apex_uv_mm[0] - 0.0) <= 1e-10
    assert abs(imp_proj.apex_uv_mm[1] + 6.0) <= 1e-10
    assert len(imp_proj.outline_uv_mm) == 4
    assert imp_proj.intersects_plane is True
    assert abs(imp_proj.out_of_plane_angle_deg) <= 1e-10
    assert imp_proj.canal_hit_count == 1
    assert imp_proj.canal_safety_ring_radius_mm == pytest.approx(3.5)
    # Closest point on axis (0, v in [-6, 4]) to canal (-2.35, -9.40) is apex (0, -6)
    expected_d = math.hypot(-2.35, -9.40 - (-6.0))
    assert abs(imp_proj.min_canal_center_distance_2d_mm - expected_d) <= 1e-10
    # Conservative surface clearance subtracts max radius (2.1) + canal radius (1.5)
    assert abs(imp_proj.min_canal_surface_clearance_2d_mm - (expected_d - 2.1 - 1.5)) <= 1e-10

    # Batch polyline projection across all planes
    batch = project_polylines_to_cross_sections([q_lps], xsec, canal_radius_mm=1.5)
    assert len(batch) == len(xsec.planes)
    assert len(batch[26][0].hits) == 1

    # Coplanar canal segment intersection test
    q_cop_lps = (
        np.vstack([np.array([-5.0, -2.0, 0.0]), np.array([5.0, -2.0, 0.0])])
        @ plane.plane_to_lps[:3, :3].T
        + plane.plane_to_lps[:3, 3]
    )
    proj_cop = project_polyline_to_cross_section(q_cop_lps, plane, canal_radius_mm=1.0)
    assert len(proj_cop.hits) == 1 and proj_cop.hits[0].is_coplanar_segment is True
    imp_cop = project_implant_to_cross_section(implant, plane, canal_projections=[proj_cop])
    assert imp_cop.min_canal_center_distance_2d_mm == pytest.approx(0.0, abs=1e-10)


# ---------------------------------------------------------------------------
# 4. Synthetic 3D CBCT Volume Slicing & Out-of-Bounds Masking (F06)
# ---------------------------------------------------------------------------


def test_synthetic_cbct_volume_slicing_and_oob_masking() -> None:
    pts = _make_circular_arc(radius=25.0, sweep_deg=120.0, n_pts=25, z=0.0)
    arch = fit_dental_arch_curve(pts, occlusal_up_lps=(0.0, 0.0, 1.0))
    xsec = generate_cross_section_planes(arch, step_mm=1.0, width_mm=20.0, height_mm=24.0)
    plane = xsec.planes[26]

    # Build a synthetic CBCT volume centered near plane origin with exact cortical slab
    # Slab occupies u in [1.5, 4.5], v in [-3.0, 5.0] in plane coordinates (bright GV = 1850)
    origin_lps = np.array([-30.0, -30.0, -15.0], dtype=np.float64)
    spacing = 0.5
    ijk_to_lps = np.eye(4, dtype=np.float64)
    ijk_to_lps[:3, :3] *= spacing
    ijk_to_lps[:3, 3] = origin_lps
    ni, nj, nk = 140, 120, 60  # covers x in [-30, 39.5], y in [-30, 29.5], z in [-15, 14.5]

    kk, jj, ii = np.meshgrid(
        np.arange(nk, dtype=np.float64),
        np.arange(nj, dtype=np.float64),
        np.arange(ni, dtype=np.float64),
        indexing="ij",
    )
    vox_lps = np.stack(
        [
            origin_lps[0] + spacing * ii,
            origin_lps[1] + spacing * jj,
            origin_lps[2] + spacing * kk,
        ],
        axis=-1,
    )
    vox_plane = vox_lps @ plane.lps_to_plane[:3, :3].T + plane.lps_to_plane[:3, 3]
    vol = np.full((nk, nj, ni), 250.0, dtype=np.float32)
    slab = (
        (vox_plane[..., 0] >= 1.5)
        & (vox_plane[..., 0] <= 4.5)
        & (vox_plane[..., 1] >= -3.0)
        & (vox_plane[..., 1] <= 5.0)
    )
    vol[slab] = 1850.0

    # Sample plane extending beyond volume Z bounds to trigger clean OOB masking (height=40 mm)
    slc = sample_cross_section_volume(plane, vol, ijk_to_lps, pixel_spacing_mm=0.5)
    _assert_governance_fields(slc)
    assert slc.intensity_label == F06_INTENSITY_LABEL
    assert F06_INTENSITY_LABEL == "GV chưa hiệu chuẩn (F06)"

    uu, vv = np.meshgrid(slc.u_coords_mm, slc.v_coords_mm)
    # Interior of cortical slab must be bright; deep background away from slab must be 250
    bright_core = slc.valid_mask & (uu >= 2.2) & (uu <= 3.8) & (vv >= -2.2) & (vv <= 4.2)
    dark_bg = slc.valid_mask & (uu <= 0.0) & (vv >= -6.0) & (vv <= 6.0)
    assert np.any(bright_core) and np.allclose(slc.image[bright_core], 1850.0, atol=1e-6)
    assert np.any(dark_bg) and np.allclose(slc.image[dark_bg], 250.0, atol=1e-6)

    # Now shift height past z_max/z_min using a wider/taller plane and verify clean NaN + valid_mask=False
    xsec_tall = generate_cross_section_planes(
        arch,
        step_mm=5.0,
        width_mm=20.0,
        height_mm=44.0,
        volume_kji=vol,
        ijk_to_lps_4x4=ijk_to_lps,
        pixel_spacing_mm=1.0,
    )
    assert xsec_tall.intensity_label == F06_INTENSITY_LABEL
    assert xsec_tall.slices is not None
    tall_slc = xsec_tall.slices[0]
    assert tall_slc.n_out_of_bounds > 0
    assert np.all(np.isnan(tall_slc.image[~tall_slc.valid_mask]))
    assert np.all(np.isfinite(tall_slc.image[tall_slc.valid_mask]))


# ---------------------------------------------------------------------------
# 5. Exact SE(3) Rotation + Translation Invariance (<= 1e-9 mm)
# ---------------------------------------------------------------------------


def test_se3_invariance_arch_canal_implant_and_volume() -> None:
    pts = _make_circular_arc(radius=25.0, sweep_deg=120.0, n_pts=25, z=0.0)
    up = np.array([0.0, 0.0, 1.0])
    rigid = _make_rigid_matrix(99)
    pts_t = _apply_rigid(rigid, pts)
    up_t = rigid[:3, :3] @ up

    arch1 = fit_dental_arch_curve(pts, occlusal_up_lps=up)
    arch2 = fit_dental_arch_curve(pts_t, occlusal_up_lps=up_t)

    assert abs(arch1.total_arc_length_mm - arch2.total_arc_length_mm) <= 1e-9
    assert abs(arch1.total_chord_length_mm - arch2.total_chord_length_mm) <= 1e-9
    assert abs(arch1.min_curvature_radius_mm - arch2.min_curvature_radius_mm) <= 1e-9
    assert np.allclose(arch1.sample_curvature_inv_mm, arch2.sample_curvature_inv_mm, atol=1e-9)

    xs1 = generate_cross_section_planes(arch1, step_mm=1.0, width_mm=20.0, height_mm=26.0)
    xs2 = generate_cross_section_planes(arch2, step_mm=1.0, width_mm=20.0, height_mm=26.0)
    assert len(xs1.planes) == len(xs2.planes)

    pl1 = xs1.planes[20]
    pl2 = xs2.planes[20]
    canal1 = np.array([[10.0, -25.0, -6.0], [30.0, 25.0, -4.0]], dtype=np.float64)
    canal2 = _apply_rigid(rigid, canal1)
    cp1 = project_polyline_to_cross_section(canal1, pl1, canal_radius_mm=1.5, safety_margin_mm=2.0)
    cp2 = project_polyline_to_cross_section(canal2, pl2, canal_radius_mm=1.5, safety_margin_mm=2.0)
    assert len(cp1.hits) == len(cp2.hits) == 1
    assert abs(cp1.hits[0].u_buccal_mm - cp2.hits[0].u_buccal_mm) <= 1e-9
    assert abs(cp1.hits[0].v_vertical_mm - cp2.hits[0].v_vertical_mm) <= 1e-9
    assert abs(cp1.hits[0].piercing_angle_deg - cp2.hits[0].piercing_angle_deg) <= 1e-9

    # SE(3) invariant implant projection
    plat1 = np.asarray(pl1.origin_lps) + 1.5 * np.asarray(pl1.u_axis_lps) + 3.0 * np.asarray(pl1.v_axis_lps)
    axis1 = -np.asarray(pl1.v_axis_lps) + 0.15 * np.asarray(pl1.w_axis_lps)
    axis1 /= np.linalg.norm(axis1)
    imp1 = ImplantPlan("standard", 4.0, 10.0, tuple(plat1.tolist()), tuple(axis1.tolist()), "none")
    plat2 = rigid[:3, :3] @ plat1 + rigid[:3, 3]
    axis2 = rigid[:3, :3] @ axis1
    imp2 = ImplantPlan("standard", 4.0, 10.0, tuple(plat2.tolist()), tuple(axis2.tolist()), "none")

    ip1 = project_implant_to_cross_section(imp1, xs1, plane_index=20, canal_projections=[cp1])
    ip2 = project_implant_to_cross_section(imp2, xs2, plane_index=20, canal_projections=[cp2])
    assert ip1.plane_index == ip2.plane_index == 20
    assert np.allclose(ip1.platform_uv_mm, ip2.platform_uv_mm, atol=1e-9)
    assert np.allclose(ip1.apex_uv_mm, ip2.apex_uv_mm, atol=1e-9)
    assert np.allclose(ip1.outline_uv_mm, ip2.outline_uv_mm, atol=1e-9)
    assert abs(ip1.out_of_plane_angle_deg - ip2.out_of_plane_angle_deg) <= 1e-9

    # Nearest-plane selection is also SE(3) invariant (tilted midpoint shifts toward plane 19)
    ip_near1 = project_implant_to_cross_section(imp1, xs1)
    ip_near2 = project_implant_to_cross_section(imp2, xs2)
    assert ip_near1.plane_index == ip_near2.plane_index == 19
    assert np.allclose(ip_near1.platform_uv_mm, ip_near2.platform_uv_mm, atol=1e-9)

    # SE(3) invariant volume slicing (linear ramp field for exact sensitivity)
    nk, nj, ni = 40, 48, 52
    kk, jj, ii = np.meshgrid(np.arange(nk), np.arange(nj), np.arange(ni), indexing="ij")
    vol = (10.0 * ii + 2.5 * jj - 3.7 * kk + 500.0).astype(np.float64)
    aff1 = np.eye(4, dtype=np.float64)
    aff1[:3, :3] *= 1.0
    aff1[:3, 3] = np.array([-5.0, -25.0, -20.0])
    aff2 = rigid @ aff1

    slc1 = sample_cross_section_volume(pl1, vol, aff1, pixel_spacing_mm=1.0)
    slc2 = sample_cross_section_volume(pl2, vol, aff2, pixel_spacing_mm=1.0)
    assert np.array_equal(slc1.valid_mask, slc2.valid_mask)
    assert np.any(slc1.valid_mask)
    assert np.max(np.abs(slc1.image[slc1.valid_mask] - slc2.image[slc2.valid_mask])) <= 1e-9


# ---------------------------------------------------------------------------
# 6. Fail-Closed Adversarial Tests + Python 3.9 AST & Purity Audit
# ---------------------------------------------------------------------------


def test_fail_closed_adversarial_inputs() -> None:
    valid_arc = _make_circular_arc(radius=25.0, sweep_deg=120.0, n_pts=15)

    # Fewer than 3 points
    with pytest.raises(ArchCrossSectionError):
        fit_dental_arch_curve([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]])

    # Duplicate points
    dup = valid_arc.copy()
    dup[5] = dup[4]
    with pytest.raises(ArchCrossSectionError):
        fit_dental_arch_curve(dup)

    # Collinear points
    col = np.column_stack([np.linspace(-20.0, 20.0, 10), np.zeros(10), np.zeros(10)])
    with pytest.raises(ArchCrossSectionError):
        fit_dental_arch_curve(col)

    # NaN / Inf inputs
    bad_nan = valid_arc.copy()
    bad_nan[3, 1] = float("nan")
    with pytest.raises(ArchCrossSectionError):
        fit_dental_arch_curve(bad_nan)
    bad_inf = valid_arc.copy()
    bad_inf[2, 0] = float("inf")
    with pytest.raises(ArchCrossSectionError):
        fit_dental_arch_curve(bad_inf)

    # Bool inputs rejected
    with pytest.raises(ArchCrossSectionError):
        fit_dental_arch_curve([[True, False, False], [1.0, 2.0, 0.0], [3.0, 0.0, 0.0]])

    # Self-intersecting figure-8 curve
    fig8 = np.array(
        [
            [-10.0, -10.0, 0.0],
            [10.0, 10.0, 0.0],
            [10.0, -10.0, 0.0],
            [-10.0, 10.0, 0.0],
        ]
    )
    with pytest.raises(ArchCrossSectionError, match="CPR_DISTORTION_WARNING"):
        fit_dental_arch_curve(fig8)

    # Sharp-kink curvature radius < min_radius_mm
    sharp = np.array(
        [
            [-20.0, 20.0, 0.0],
            [-10.0, 5.0, 0.0],
            [0.0, -5.0, 0.0],
            [10.0, 5.0, 0.0],
            [20.0, 20.0, 0.0],
        ]
    )
    with pytest.raises(ArchCrossSectionError, match="CPR_DISTORTION_WARNING"):
        fit_dental_arch_curve(sharp, min_radius_mm=15.0)

    # Teeth extraction requires >= 500 points + occlusal_up_lps
    with pytest.raises(ArchCrossSectionError):
        fit_dental_arch_curve(teeth_points_lps=np.zeros((499, 3)), occlusal_up_lps=(0.0, 0.0, 1.0))
    with pytest.raises(ArchCrossSectionError):
        fit_dental_arch_curve(teeth_points_lps=np.zeros((600, 3)))

    # Passing both or neither input
    with pytest.raises(ArchCrossSectionError):
        fit_dental_arch_curve()
    with pytest.raises(ArchCrossSectionError):
        fit_dental_arch_curve(valid_arc, teeth_points_lps=np.zeros((600, 3)), occlusal_up_lps=(0.0, 0.0, 1.0))

    # Invalid step_mm values
    arch = fit_dental_arch_curve(valid_arc, occlusal_up_lps=(0.0, 0.0, 1.0))
    for bad_step in (0.0, -1.0, 0.25, 6.0, float("nan"), float("inf"), True):
        with pytest.raises(ArchCrossSectionError):
            generate_cross_section_planes(arch, step_mm=bad_step)  # type: ignore[arg-type]

    # Volume without affine (or affine without volume)
    with pytest.raises(ArchCrossSectionError):
        generate_cross_section_planes(arch, volume_kji=np.zeros((4, 4, 4)))
    with pytest.raises(ArchCrossSectionError):
        generate_cross_section_planes(arch, ijk_to_lps_4x4=np.eye(4))

    # Left-handed volume affine rejected
    xsec = generate_cross_section_planes(arch, step_mm=1.0)
    flipped_aff = np.diag([-1.0, 1.0, 1.0, 1.0])
    with pytest.raises(ArchCrossSectionError):
        sample_cross_section_volume(xsec.planes[0], np.zeros((4, 4, 4)), flipped_aff)

    # Degenerate / invalid polyline & out-of-range plane index
    with pytest.raises(ArchCrossSectionError):
        project_polyline_to_cross_section([[0.0, 0.0, 0.0]], xsec.planes[0])
    with pytest.raises(ArchCrossSectionError):
        project_polyline_to_cross_section([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]], xsec.planes[0])
    implant = ImplantPlan("standard", 4.0, 10.0, (25.0, 0.0, 0.0), (0.0, 0.0, -1.0), "none")
    with pytest.raises(ArchCrossSectionError):
        project_implant_to_cross_section(implant, xsec, plane_index=-1)
    with pytest.raises(ArchCrossSectionError):
        project_implant_to_cross_section(implant, xsec, plane_index=len(xsec.planes))


def test_python39_ast_zero_bare_except_and_zero_gui_imports() -> None:
    src = MODULE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, feature_version=(3, 9))

    # Must start with from __future__ import annotations
    future_imports = [
        node
        for node in tree.body
        if isinstance(node, ast.ImportFrom) and node.module == "__future__"
    ]
    assert any(alias.name == "annotations" for imp in future_imports for alias in imp.names)

    forbidden_roots = {"qt", "pyqt5", "pyqt6", "pyside2", "pyside6", "slicer", "vtk", "pyvista"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0].lower() not in forbidden_roots
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0].lower() not in forbidden_roots
        elif isinstance(node, ast.ExceptHandler):
            # Zero bare except and zero except-pass
            assert node.type is not None, "Bare except clause is forbidden"
            assert not (len(node.body) == 1 and isinstance(node.body[0], ast.Pass)), (
                "except: pass is forbidden"
            )
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "dataclass":
            kw_names = {kw.arg for kw in node.keywords}
            assert "slots" not in kw_names and "kw_only" not in kw_names

    # Runtime import purity check in clean subprocess
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, ivn.arch_cross_section; "
                "bad=[m for m in sys.modules if any(k in m.lower() for k in ('qt','slicer','vtk','pyvista'))]; "
                "assert not bad, bad"
            ),
        ],
        cwd=str(REPO_ROOT),
        env={**os.environ, "PYTHONUTF8": "1"},
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


# ---------------------------------------------------------------------------
# 7. Adversarial Pre-Audit Regression Suite (D1-D10)
# ---------------------------------------------------------------------------


def test_arc_length_knot_consistency_and_large_translation_se3() -> None:
    # Asymmetric, strongly non-uniform control points that previously drifted knots_s vs spline.x
    pts_asym = np.array(
        [
            [-30.0, 25.0, 0.0],
            [-29.8, 24.5, 0.0],
            [-10.0, -20.0, 0.0],
            [0.0, -25.0, 0.0],
            [0.2, -24.9, 0.0],
            [0.4, -24.6, 0.0],
            [15.0, 5.0, 0.0],
            [30.0, 25.0, 0.0],
        ],
        dtype=np.float64,
    )
    arch = fit_dental_arch_curve(pts_asym, min_radius_mm=0.01)
    assert np.linalg.norm(arch.evaluate_point_at(0.0) - pts_asym[0]) <= 1e-12
    assert np.linalg.norm(arch.evaluate_point_at(arch.total_arc_length_mm) - pts_asym[-1]) <= 1e-12

    # Every control point must be recovered strictly at its recorded arc-length knot
    for k in range(len(pts_asym)):
        err_k = float(np.linalg.norm(arch.evaluate_point_at(float(arch.knots_s_mm[k])) - pts_asym[k]))
        assert err_k <= 1e-12, f"knot {k} error={err_k:.3e}"

    # Verify reported sample_s_mm matches independent 10,000-segment polyline arc-length closely
    s_dense = np.linspace(0.0, arch.total_arc_length_mm, 10001)
    p_dense = np.array([arch.evaluate_point_at(float(sv)) for sv in s_dense], dtype=np.float64)
    poly_len = float(np.sum(np.linalg.norm(np.diff(p_dense, axis=0), axis=1)))
    assert abs(arch.total_arc_length_mm - poly_len) <= 1e-4

    # Centroid-centered spline keeps SE(3) equivariance tight even at 1e6 mm translations
    pts_m = _make_mandibular_arch(n_pts=19, z=0.0)
    a0 = fit_dental_arch_curve(pts_m, occlusal_up_lps=(0.0, 0.0, 1.0))
    rigid_far = np.eye(4, dtype=np.float64)
    rigid_far[:3, :3] = Rotation.random(random_state=np.random.default_rng(77)).as_matrix()
    rigid_far[:3, 3] = np.array([1e6, -1e6, 5e5], dtype=np.float64)
    a_far = fit_dental_arch_curve(
        _apply_rigid(rigid_far, pts_m),
        occlusal_up_lps=rigid_far[:3, :3] @ np.array([0.0, 0.0, 1.0]),
    )
    # Centroid-centered spline keeps SE(3) equivariance near float64 eps(1e6) (~1.16e-10 mm) at 1e6 mm shifts
    assert np.max(np.abs(a_far.sample_points_lps - _apply_rigid(rigid_far, a0.sample_points_lps))) <= 1e-9
    assert abs(a_far.total_arc_length_mm - a0.total_arc_length_mm) <= 1e-9
    assert np.max(np.abs(a_far.sample_curvature_inv_mm - a0.sample_curvature_inv_mm)) <= 1e-10


def test_cross_contract_pano_upright_v_axis_and_right_to_left_canonicalization() -> None:
    pts_rl = _make_mandibular_arch(n_pts=21, z=0.0)
    pts_lr = pts_rl[::-1].copy()

    # Inferred occlusal_up_lps=None MUST match explicit +Z Superior (never upside-down -Z)
    arch_no_up = fit_dental_arch_curve(pts_rl, occlusal_up_lps=None)
    xsec_no_up = generate_cross_section_planes(arch_no_up, step_mm=1.0, width_mm=16.0, height_mm=20.0)
    mid_no_up = xsec_no_up.planes[len(xsec_no_up.planes) // 2]
    assert mid_no_up.v_axis_lps[2] > 0.99
    assert mid_no_up.u_axis_lps[1] < -0.99

    # Reversed Left->Right input with occlusal_up_lps supplied canonicalizes to Right->Left
    arch_rl = fit_dental_arch_curve(pts_rl, occlusal_up_lps=(0.0, 0.0, 1.0))
    arch_lr = fit_dental_arch_curve(pts_lr, occlusal_up_lps=(0.0, 0.0, 1.0))
    assert np.allclose(arch_lr.control_points_lps, arch_rl.control_points_lps, atol=1e-12)
    assert np.allclose(arch_lr.sample_points_lps, arch_rl.sample_points_lps, atol=1e-12)
    assert np.allclose(arch_lr.sample_normals_lps, arch_rl.sample_normals_lps, atol=1e-12)

    # Canonicalization remains strictly SE(3)-equivariant across 25 arbitrary rotations + 1000 mm shifts
    up_base = np.array([0.0, 0.0, 1.0])
    for seed in range(25):
        rng = np.random.default_rng(seed + 1000)
        mat = np.eye(4, dtype=np.float64)
        mat[:3, :3] = Rotation.random(random_state=rng).as_matrix()
        mat[:3, 3] = rng.uniform(-1000.0, 1000.0, size=3)
        a_r = fit_dental_arch_curve(_apply_rigid(mat, pts_rl), occlusal_up_lps=mat[:3, :3] @ up_base)
        a_l = fit_dental_arch_curve(_apply_rigid(mat, pts_lr), occlusal_up_lps=mat[:3, :3] @ up_base)
        assert np.allclose(a_r.sample_points_lps, _apply_rigid(mat, arch_rl.sample_points_lps), atol=1e-10)
        assert np.allclose(a_l.sample_points_lps, _apply_rigid(mat, arch_rl.sample_points_lps), atol=1e-10)
        assert np.allclose(a_r.sample_normals_lps, arch_rl.sample_normals_lps @ mat[:3, :3].T, atol=1e-10)

    # Slice image orientation matches ivn.pano.extract_cross_sections (row 0=Sup, col 0=Lingual, col W-1=Buccal)
    nk, nj, ni = 40, 80, 80
    origin = np.array([-40.0, -40.0, -20.0], dtype=np.float64)
    aff = np.eye(4, dtype=np.float64)
    aff[:3, 3] = origin
    kk, jj, ii = np.meshgrid(np.arange(nk), np.arange(nj), np.arange(ni), indexing="ij")
    vol_data = (100.0 * (origin[0] + ii) + 10.0 * (origin[1] + jj) + (origin[2] + kk)).astype(np.float32)
    slc_up = sample_cross_section_volume(
        generate_cross_section_planes(arch_rl, step_mm=1.0, width_mm=16.0, height_mm=20.0).planes[mid_no_up.index],
        vol_data,
        aff,
        pixel_spacing_mm=1.0,
    )
    slc_no = sample_cross_section_volume(mid_no_up, vol_data, aff, pixel_spacing_mm=1.0)
    assert np.allclose(slc_no.image, slc_up.image, atol=1e-10)
    assert slc_no.image[0, 8] > slc_no.image[-1, 8]  # top row is Superior (+Z)
    assert slc_no.image[10, 0] > slc_no.image[10, -1]  # col 0 is Lingual (+Y) > col W-1 Buccal (-Y)


def test_teeth_extraction_deep_horseshoe_pca_tie_and_non_arch_rejections() -> None:
    rng = np.random.default_rng(17)

    # Narrow deep horseshoe (AP=70 > ML=30) where PCA major axis points AP instead of ML
    th = rng.uniform(-math.radians(100.0), math.radians(100.0), 1500)
    noise = rng.normal(0.0, 0.5, 1500)
    deep = np.column_stack(
        [(15.0 + noise) * np.sin(th), -(35.0 + noise) * np.cos(th), rng.uniform(-4.0, 4.0, 1500)]
    )
    cp_deep = extract_arch_control_points_from_teeth(deep, (0.0, 0.0, 1.0))
    assert cp_deep[0, 0] < -10.0 and cp_deep[-1, 0] > 10.0
    assert cp_deep[len(cp_deep) // 2, 1] < -30.0

    # Long straight-arm U-arch past PCA eigenvalue crossover (arm=45 mm, slight 0.2 mm asymmetry)
    t_lin = np.linspace(0.0, 1.0, 500)
    ang = np.linspace(-math.pi, 0.0, 500)
    u_arch = np.vstack(
        [
            np.column_stack([np.full(500, -22.0), 45.0 * t_lin, np.zeros(500)]),
            np.column_stack([22.0 * np.cos(ang), 22.0 * np.sin(ang), np.zeros(500)]),
            np.column_stack([np.full(500, 22.2), 45.0 * t_lin, np.zeros(500)]),
        ]
    )
    cp_u = extract_arch_control_points_from_teeth(u_arch, (0.0, 0.0, 1.0))
    assert cp_u[0, 0] < -18.0 and cp_u[-1, 0] > 18.0
    assert cp_u[len(cp_u) // 2, 1] < -18.0
    for seed in range(20):
        mat = _make_rigid_matrix(seed + 400)
        cp_rot = extract_arch_control_points_from_teeth(
            _apply_rigid(mat, u_arch), mat[:3, :3] @ np.array([0.0, 0.0, 1.0])
        )
        assert np.allclose(cp_rot, _apply_rigid(mat, cp_u), atol=1e-10)

    # Non-arch clouds MUST fail closed
    th359 = np.linspace(0.0, math.radians(359.0), 1000)
    ring_359 = np.column_stack([25.0 * np.cos(th359), 25.0 * np.sin(th359), rng.uniform(-3.0, 3.0, 1000)])
    solid_disk = np.column_stack([rng.normal(0.0, 10.0, 1000), rng.normal(0.0, 10.0, 1000), np.zeros(1000)])
    flat_rect = np.column_stack([rng.uniform(-25.0, 25.0, 1000), rng.uniform(-10.0, 10.0, 1000), np.zeros(1000)])
    parallel_bars = np.vstack(
        [
            np.column_stack([np.full(500, -20.0) + rng.normal(0.0, 0.5, 500), rng.uniform(-20.0, 20.0, 500), np.zeros(500)]),
            np.column_stack([np.full(500, 20.0) + rng.normal(0.0, 0.5, 500), rng.uniform(-20.0, 20.0, 500), np.zeros(500)]),
        ]
    )
    for bad_cloud in (ring_359, solid_disk, flat_rect, parallel_bars):
        with pytest.raises(ArchCrossSectionError):
            extract_arch_control_points_from_teeth(bad_cloud, (0.0, 0.0, 1.0))


def test_canal_clipping_grazing_dedup_full_res_loop_and_strict_guards() -> None:
    pts = _make_mandibular_arch(n_pts=21, z=0.0)
    arch = fit_dental_arch_curve(pts, occlusal_up_lps=(0.0, 0.0, 1.0))
    xsec = generate_cross_section_planes(arch, step_mm=1.0, width_mm=20.0, height_mm=24.0)
    plane = xsec.planes[len(xsec.planes) // 2]

    def _to_lps(arr_loc: list[list[float]]) -> np.ndarray:
        return np.asarray(arr_loc, dtype=np.float64) @ plane.plane_to_lps[:3, :3].T + plane.plane_to_lps[:3, 3]

    # Coplanar segment crossing entire slice with BOTH endpoints & midpoint outside rectangle -> True
    pr_span = project_polyline_to_cross_section(_to_lps([[-20.0, -2.0, 0.0], [100.0, -2.0, 0.0]]), plane)
    assert len(pr_span.hits) == 1 and pr_span.hits[0].in_plane_bounds is True

    # Coplanar segment strictly missing corner outside rectangle -> False
    pr_miss = project_polyline_to_cross_section(_to_lps([[11.0, 20.0, 0.0], [20.0, 11.0, 0.0]]), plane)
    assert len(pr_miss.hits) == 1 and pr_miss.hits[0].in_plane_bounds is False

    # Grazing vertex just outside _PLANE_EPS_MM (w=+1.1e-10) must NOT emit a duplicate hit
    pr_graze = project_polyline_to_cross_section(
        _to_lps([[1.0, -5.0, -4.0], [1.0, -5.0, 1.1e-10], [1.0, -5.0, -4.0]]), plane
    )
    assert len(pr_graze.hits) == 1

    # Grazing vertex separated by a degenerate zero-length segment also emits 1 hit
    pr_deg_mid = project_polyline_to_cross_section(
        _to_lps([[1.0, -5.0, -4.0], [1.0, -5.0, -0.5e-10], [1.0, -5.0, 1.1e-10], [1.0, -5.0, -4.0]]), plane
    )
    assert len(pr_deg_mid.hits) == 1

    # Genuine 0.5 mm bounce across plane records BOTH crossings
    pr_bounce = project_polyline_to_cross_section(
        _to_lps([[1.0, -5.0, -4.0], [1.0, -5.0, 0.5], [1.0, -5.0, -4.0]]), plane
    )
    assert len(pr_bounce.hits) == 2

    # String polyline_ids rejected; control chars in polyline_id rejected
    with pytest.raises(ArchCrossSectionError):
        project_polylines_to_cross_sections([_to_lps([[0, 0, -5], [0, 0, 5]]), _to_lps([[1, 0, -5], [1, 0, 5]])], xsec, polyline_ids="ab")  # type: ignore[arg-type]
    with pytest.raises(ArchCrossSectionError):
        project_polyline_to_cross_section(_to_lps([[0, 0, -5], [0, 0, 5]]), plane, polyline_id="IAN\x00bad")

    # Mismatched s_mm with same plane_index rejected in project_implant_to_cross_section
    xsec_2mm = generate_cross_section_planes(arch, step_mm=2.0, width_mm=20.0, height_mm=24.0)
    pl_20 = xsec.planes[20]
    pl_other = xsec_2mm.planes[20]
    proj_wrong_s = project_polyline_to_cross_section(
        np.vstack([np.array(pl_other.origin_lps) - 5.0 * np.array(pl_other.w_axis_lps), np.array(pl_other.origin_lps) + 5.0 * np.array(pl_other.w_axis_lps)]),
        pl_other,
    )
    imp = ImplantPlan("standard", 4.0, 10.0, pl_20.origin_lps, tuple((-np.array(pl_20.v_axis_lps)).tolist()), "none")
    with pytest.raises(ArchCrossSectionError, match="s_mm"):
        project_implant_to_cross_section(imp, pl_20, canal_projections=[proj_wrong_s])

    # Full-resolution (> 1024 control points) localized self-intersection loop MUST fail closed
    t1100 = np.linspace(-1.0, 1.0, 1100)
    pts1100 = np.column_stack([26.0 * t1100, -24.0 + 42.0 * (t1100 * t1100), np.zeros(1100)])
    pts1100[550] = pts1100[549] + np.array([0.05, 0.25, 0.0])
    pts1100[551] = pts1100[549] + np.array([0.25, 0.05, 0.0])
    pts1100[552] = pts1100[549] + np.array([-0.20, -0.05, 0.0])
    with pytest.raises(ArchCrossSectionError, match="CPR_DISTORTION_WARNING"):
        fit_dental_arch_curve(pts1100, occlusal_up_lps=(0.0, 0.0, 1.0), min_radius_mm=0.01)

    # Huge coordinate overflow fails closed cleanly
    with pytest.raises(ArchCrossSectionError):
        fit_dental_arch_curve(pts * 1e160)

    # Localized tiny sharp V-kink on non-uniform arch is caught by knot-aware curvature sampling
    th_k = np.linspace(-1.0, 1.0, 11)
    pts_k = np.column_stack([26.0 * th_k, -20.0 + 30.0 * (th_k * th_k), np.zeros(11)])
    pts_kink = np.vstack([pts_k[:5], [[-0.04, -20.0, 0.0], [0.0, -20.08, 0.0], [0.04, -20.0, 0.0]], pts_k[6:]])
    with pytest.raises(ArchCrossSectionError, match="CPR_DISTORTION_WARNING"):
        fit_dental_arch_curve(pts_kink, occlusal_up_lps=(0.0, 0.0, 1.0), min_radius_mm=5.0)
