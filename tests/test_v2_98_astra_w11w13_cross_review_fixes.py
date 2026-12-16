from __future__ import annotations

import ast
import dataclasses
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parents[1]
SLICER_PKG = REPO_ROOT / "slicer" / "ImplantVN"
for _path in (str(SLICER_PKG), str(REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from ImplantVNLib.logic import reslice_measure_step as rm  # noqa: E402
from ivn import bite, canal, frames, guide_window, nav_export, pano, sinus  # noqa: E402
from tests import (  # noqa: E402
    test_v2_80_wave11_cad_geometry_p2_hardening as w80,
    test_v2_94_ridge_cross_section_profiler_and_anterior_loop_qc as r94,
    test_v2_95_nav_tre_prediction_and_scanbody_qc as s95,
)


def _make_parametric_hollow_scanbody(
    *,
    post_radius_mm: float = 3.0,
    collar_radius_mm: float = 2.23,
    bore_radius_mm: float = 1.30,
    flat_y_cut_mm: float = 2.26,
    n_seg: int = 96,
    filleted_collar_transition: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a watertight 2-manifold hollow scanbody CAD mesh (torus topology, signed_volume > 0).

    Reproduces key commercial scanbody geometry parametrically without external binaries:
    - Outer cylindrical post (R = post_radius_mm) with a vertical flat indexing bevel at y = -flat_y_cut_mm.
    - Coaxial internal screw bore (r = bore_radius_mm) with inward-facing lateral normals.
    - Stepped lower collar (r = collar_radius_mm), optionally blended to the flat bevel via a smooth
      low-dihedral fillet (which merges the flat bevel and 360-deg collar unless sub-clustered).
    """
    angles = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False, dtype=np.float64)
    cx = np.cos(angles)
    sy = np.sin(angles)

    # Outer post ring with exact planar indexing bevel at y = -flat_y_cut_mm
    post_x = post_radius_mm * cx
    post_y = np.maximum(post_radius_mm * sy, -flat_y_cut_mm)
    # Re-space x evenly along the chord where y is clipped to avoid slivers
    on_flat = (post_radius_mm * sy) <= -flat_y_cut_mm
    if int(np.sum(on_flat)) >= 3:
        half_chord = math.sqrt(max(post_radius_mm ** 2 - flat_y_cut_mm ** 2, 1e-6))
        flat_idx = np.flatnonzero(on_flat)
        post_x[flat_idx] = np.linspace(-half_chord, half_chord, len(flat_idx), dtype=np.float64)
        post_y[flat_idx] = -flat_y_cut_mm

    col_x = collar_radius_mm * cx
    col_y = collar_radius_mm * sy
    bore_x = bore_radius_mm * cx
    bore_y = bore_radius_mm * sy

    rings: list[tuple[np.ndarray, np.ndarray, float]] = []
    # Lower stepped collar (z = 0.0 .. 2.4 mm)
    for z in (0.0, 0.8, 1.6, 2.4):
        rings.append((col_x, col_y, z))

    if filleted_collar_transition:
        # Smooth 8-step curved fillet transitioning collar -> beveled post (small ~5 deg dihedrals)
        for k in range(1, 9):
            t = k / 9.0
            blend = 0.5 - 0.5 * math.cos(math.pi * t)
            rx = (1.0 - blend) * col_x + blend * post_x
            ry = (1.0 - blend) * col_y + blend * post_y
            rz = 2.4 + 1.2 * t
            rings.append((rx, ry, rz))
        post_z_levels = np.linspace(3.6, 12.6, 10, dtype=np.float64)
    else:
        # Sharp stepped shoulder from lower collar to outer beveled post
        post_z_levels = np.linspace(2.4, 12.6, 11, dtype=np.float64)

    for z in post_z_levels:
        rings.append((post_x, post_y, float(z)))

    # Top flat rim -> descend internal coaxial screw bore (inward normals) -> close back to bottom collar
    for z in (12.6, 9.5, 6.0, 3.0, 0.0):
        rings.append((bore_x, bore_y, z))

    n_rings = len(rings)
    verts = np.empty((n_rings * n_seg, 3), dtype=np.float64)
    for r_idx, (rx, ry, rz) in enumerate(rings):
        base = r_idx * n_seg
        verts[base : base + n_seg, 0] = rx
        verts[base : base + n_seg, 1] = ry
        verts[base : base + n_seg, 2] = rz

    faces_list: list[tuple[int, int, int]] = []
    for r_idx in range(n_rings):
        r_nxt = (r_idx + 1) % n_rings
        b0 = r_idx * n_seg
        b1 = r_nxt * n_seg
        for j in range(n_seg):
            jn = (j + 1) % n_seg
            v00 = b0 + j
            v01 = b0 + jn
            v10 = b1 + j
            v11 = b1 + jn
            # Outward orientation: (v01 - v00) x (v10 - v00) points along (+dtheta x +dz) = +r_hat on outer wall
            faces_list.append((v00, v01, v11))
            faces_list.append((v00, v11, v10))

    return verts, np.asarray(faces_list, dtype=np.int64)


# ===========================================================================
# Findings A & B (2 P1): DICOM Patient* tags rejected with 0 PHI echo
# ===========================================================================


def test_a_b_dicom_patient_tags_rejected_zero_echo_nav_and_reslice() -> None:
    """A & B: Reject PatientBirthDate and all Patient*/name/phone/DOB DICOM markers with 0 PHI echo."""
    fid = np.eye(3, dtype=np.float64) * 10.0
    plat = [0.0, 0.0, 0.0]
    apex = [0.0, 0.0, 9.0]
    ridge_pass, loop_pass = r94._sample_pass_ridge_and_loop()

    phi_cases = [
        ("PatientBirthDate=20000101", "20000101"),
        ("PatientBirthDate:20000101", "20000101"),
        ("IMP-PatientBirthDate=20000101", "20000101"),
        ('{"PatientBirthDate":"20000101"}', "20000101"),
        ("PatientSex=M", "PatientSex"),
        ("IMP_PatientAge=42Y", "42Y"),
        ("PatientAddress=123MainSt", "123MainSt"),
        ("PatientTelephoneNumbers=0901", "0901"),
        ("PatientComments=SensitiveNote", "SensitiveNote"),
        ("BirthDate=19850412", "19850412"),
        ("IMP-DateOfBirth:1985-04-12", "1985-04-12"),
        ("FirstName=Nguyen", "Nguyen"),
        ("LastName=VanA", "VanA"),
        ("Surname=Tran", "Tran"),
        ("PhoneNumber=5550199", "5550199"),
        ("NgaySinh=19900101", "19900101"),
        ("HoTen=NguyenVanA", "NguyenVanA"),
        ("BenhNhan=TranB", "TranB"),
        ('{"name":"Alice"}', "Alice"),
        ('{"bn":"PT99"}', "PT99"),
    ]

    for payload, secret in phi_cases:
        with pytest.raises(nav_export.NavExportError) as nav_exc:
            nav_export.verify_nav_fiducial_lever_arm_tre(
                fid,
                plat,
                apex,
                fle_rms_mm=0.2,
                max_allowed_apex_tre_mm=1.0,
                min_principal_radius_mm=1.0,
                implant_id=payload,
            )
        nav_msg = str(nav_exc.value)
        assert payload not in nav_msg, f"nav_export echoed raw payload: {nav_msg!r}"
        assert secret not in nav_msg, f"nav_export echoed secret token: {nav_msg!r}"

        with pytest.raises(rm.ResliceMeasureError) as rm_exc:
            rm.ridge_and_anterior_loop_diagnostics(ridge_pass, loop_pass, site_id=payload)
        rm_msg = str(rm_exc.value)
        assert payload not in rm_msg, f"reslice_measure_step echoed raw payload: {rm_msg!r}"
        assert secret not in rm_msg, f"reslice_measure_step echoed secret token: {rm_msg!r}"

    # Clean technical IDs remain accepted cleanly with phi_free=True
    for ok_id in ("IMP-46", "SITE_INFO_46", "REAL_LOWER-R45", "BLT_4.1x10", "MOLAR-36"):
        nav_ok = nav_export.verify_nav_fiducial_lever_arm_tre(
            fid,
            plat,
            apex,
            fle_rms_mm=0.2,
            max_allowed_apex_tre_mm=1.0,
            min_principal_radius_mm=1.0,
            implant_id=ok_id,
        )
        assert nav_ok["implant_id"] == ok_id
        assert nav_ok["phi_free"] is True

        diag_ok = rm.ridge_and_anterior_loop_diagnostics(ridge_pass, loop_pass, site_id=ok_id)
        assert diag_ok["site_id"] == ok_id
        assert diag_ok["phi_free"] is True


# ===========================================================================
# Findings C (P1), G (P2), H (P2): Scanbody Geometry QC
# ===========================================================================


def test_c_oval_and_skipped_vertex_cylinders_fail_bevel_qc() -> None:
    """C: Oval cylinders (incl. knife-edge tuned ovals) and skipped-vertex 16-gons MUST FAIL bevel QC."""
    # Exact Astra C repro cases
    for ry, n_seg, skip_idx in ((1.85, 64, None), (2.0, 16, 0)):
        for p_tol in (0.02, 0.05):
            mesh = s95._make_oval_or_skipped_cylinder(2.0, ry, 8.5, n_seg=n_seg, skip_idx=skip_idx, closed=True)
            qc = bite.evaluate_scanbody_mesh_geometry_qc(
                *mesh,
                expected_post_radius_mm=2.0,
                radius_tol_mm=0.15,
                min_post_height_mm=6.0,
                min_flat_facet_area_mm2=4.0,
                flat_planarity_tol_mm=p_tol,
            )
            assert qc.status == "FAIL", f"Falsely passed: ry={ry}, n_seg={n_seg}, skip={skip_idx}, p_tol={p_tol}"
            assert qc.passed is False
            assert qc.flat_facet_area_mm2 == 0.0
            assert "flat_bevel_not_detected" in qc.reasons

    # Adversarial knife-edge tuned tall ovals & coarser skipped-vertex polygons -> 0 false PASS
    for ry, n_seg, h in ((1.75, 64, 8.5), (1.868, 128, 30.0), (1.869, 128, 30.0), (1.88, 64, 20.0)):
        mesh = s95._make_oval_or_skipped_cylinder(2.0, ry, h, n_seg=n_seg, closed=True)
        qc = bite.evaluate_scanbody_mesh_geometry_qc(
            *mesh,
            expected_post_radius_mm=2.0,
            radius_tol_mm=0.30,
            min_post_height_mm=6.0,
            min_flat_facet_area_mm2=4.0,
            flat_planarity_tol_mm=0.05,
        )
        assert qc.status == "FAIL", f"Tuned oval falsely passed: ry={ry}, n_seg={n_seg}, h={h}"

    for n_seg in (12, 16, 20, 24, 48):
        mesh = s95._make_oval_or_skipped_cylinder(2.0, 2.0, 12.0, n_seg=n_seg, skip_idx=0, closed=True)
        qc = bite.evaluate_scanbody_mesh_geometry_qc(
            *mesh,
            expected_post_radius_mm=2.0,
            radius_tol_mm=0.15,
            min_post_height_mm=6.0,
            min_flat_facet_area_mm2=4.0,
            flat_planarity_tol_mm=0.05,
        )
        assert qc.status == "FAIL", f"Skipped-vertex {n_seg}-gon falsely passed"


def test_g_flat_planarity_tol_monotonicity_shallow_bevel() -> None:
    """G: Relaxing flat_planarity_tol_mm (0.005 -> 0.10 mm) MUST remain monotonic (PASS stays PASS)."""
    v, f = s95._make_cylinder_mesh(2.0, 8.5, n_seg=64, n_z=6, bevel_x_cut=1.9, closed=True)
    areas: list[float] = []
    for p_tol in (0.005, 0.01, 0.02, 0.05, 0.10):
        qc = bite.evaluate_scanbody_mesh_geometry_qc(
            v,
            f,
            expected_post_radius_mm=2.0,
            radius_tol_mm=0.10,
            min_post_height_mm=6.0,
            min_flat_facet_area_mm2=4.0,
            flat_planarity_tol_mm=p_tol,
        )
        assert qc.status == "PASS", f"Shallow planar bevel failed at p_tol={p_tol}: {qc.reasons}"
        assert qc.flat_facet_planarity_rms_mm is not None and qc.flat_facet_planarity_rms_mm < 1e-10
        areas.append(qc.flat_facet_area_mm2)
    assert max(areas) - min(areas) < 1e-12


def test_h_parametric_hollow_bore_and_filleted_collar_scanbody_pass_se3() -> None:
    """H: Hollow coaxial-bore + stepped-collar + filleted commercial-geometry scanbodies PASS under SE(3) 1000 mm."""
    for filleted in (False, True):
        v0, f0 = _make_parametric_hollow_scanbody(
            post_radius_mm=3.0,
            collar_radius_mm=2.23,
            bore_radius_mm=1.30,
            flat_y_cut_mm=2.26,
            n_seg=96,
            filleted_collar_transition=filleted,
        )
        base = bite.evaluate_scanbody_mesh_geometry_qc(
            v0,
            f0,
            expected_post_radius_mm=3.0,
            radius_tol_mm=0.10,
            min_post_height_mm=3.0,
            min_flat_facet_area_mm2=4.0,
            flat_planarity_tol_mm=0.02,
        )
        assert base.status == "PASS", f"filleted={filleted} failed: {base.reasons}"
        assert base.is_watertight is True
        assert base.estimated_post_radius_mm == pytest.approx(3.0, abs=0.02)
        assert base.flat_facet_area_mm2 > 20.0
        assert base.flat_facet_planarity_rms_mm is not None
        assert base.flat_facet_planarity_rms_mm < (0.02 if filleted else 1e-6)

        for seed in (1, 2, 7):
            t_mat = w80._rigid_1000mm(seed)
            vt = frames.apply(t_mat, v0)
            cur = bite.evaluate_scanbody_mesh_geometry_qc(
                vt,
                f0,
                expected_post_radius_mm=3.0,
                radius_tol_mm=0.10,
                min_post_height_mm=3.0,
                min_flat_facet_area_mm2=4.0,
                flat_planarity_tol_mm=0.02,
            )
            assert cur.status == "PASS"
            assert cur.estimated_post_radius_mm == pytest.approx(base.estimated_post_radius_mm, abs=1e-7)
            assert cur.estimated_post_height_mm == pytest.approx(base.estimated_post_height_mm, abs=1e-7)
            assert cur.flat_facet_area_mm2 == pytest.approx(base.flat_facet_area_mm2, rel=1e-9, abs=1e-9)
            assert cur.flat_facet_planarity_rms_mm == pytest.approx(base.flat_facet_planarity_rms_mm, abs=1e-9)

    # Kinked 12-deg V-bevel and warped bevel MUST still fail flat_bevel_planarity_exceeded
    v_kink, f_kink = s95._make_kinked_v_bevel_mesh(2.1, 9.0, 1.65, kink_deg=12.0, concave=True, closed=True)
    qc_kink = bite.evaluate_scanbody_mesh_geometry_qc(
        v_kink,
        f_kink,
        expected_post_radius_mm=2.1,
        radius_tol_mm=0.05,
        min_post_height_mm=7.5,
        min_flat_facet_area_mm2=10.0,
        flat_planarity_tol_mm=0.02,
    )
    assert qc_kink.status == "FAIL"
    assert "flat_bevel_planarity_exceeded" in qc_kink.reasons


# ===========================================================================
# Findings D (P1), E (P1), I (P2): Ridge Cross-Section Profiler & Validation
# ===========================================================================


def test_d_empty_target_centerline_never_falls_back_to_opposing_jaw() -> None:
    """D: When target jaw misses centerline, opposing maxilla across coronal gap MUST stay UNKNOWN."""
    z, y, x = np.mgrid[-20:21, -12:13, -8:9]
    aff = np.eye(4, dtype=np.float64)
    aff[:3, 3] = [-8.0, -12.0, -20.0]
    arch = r94._straight_arch()
    mandible_socket = (z <= -2) & (z >= -11) & (np.abs(y) <= 4) & (np.abs(x) >= 2)
    opposing_maxilla = (z >= 5) & (z <= 14) & (np.abs(y) <= 4)
    near_opposing = (z >= 3.5) & (z <= 12) & (np.abs(y) <= 4)

    for mask in (mandible_socket, mandible_socket | opposing_maxilla, mandible_socket | near_opposing):
        prof = pano.measure_arch_cross_section_ridge_profile(
            arch,
            10.0,
            bone_mask=mask,
            bone_affine=aff,
            occlusal_axis_lps=(0.0, 0.0, 1.0),
            depths_below_crest_mm=(1.0,),
            min_required_width_mm=4.0,
            min_required_height_mm=8.0,
            half_width_mm=9.0,
            half_height_mm=17.0,
            step_mm=0.25,
        )
        assert prof.status == "UNKNOWN"
        assert prof.bone_empty_at_station is True
        assert prof.ridge_height_mm is None

    # Local slight apical offset of arch (2.0 mm below bottom of mandible) MUST still anchor cleanly
    arch_below = r94._straight_arch(z0=-6.0)
    mandible_local = (z >= -4) & (z <= 0) & (np.abs(y) <= 4) & (np.abs(x) <= 5)
    prof_local = pano.measure_arch_cross_section_ridge_profile(
        arch_below,
        10.0,
        bone_mask=mandible_local,
        bone_affine=aff,
        occlusal_axis_lps=(0.0, 0.0, 1.0),
        depths_below_crest_mm=(1.0,),
        min_required_width_mm=4.0,
        min_required_height_mm=3.5,
        half_width_mm=9.0,
        half_height_mm=17.0,
        step_mm=0.25,
    )
    assert prof_local.status == "PASS"
    assert prof_local.ridge_height_mm == pytest.approx(5.0, abs=0.1)


def test_e_oblique_anisotropic_sub_step_air_gap_detected_and_se3_invariant() -> None:
    """E: Oblique anisotropic 1-voxel air gap MUST NOT be stepped over when step_mm > min voxel spacing."""
    k, j, _i = np.indices((49, 101, 31))
    aff = np.diag([0.4, 0.2, 0.5, 1.0])
    aff[:3, 3] = [-6.0, -10.0, -12.0]
    aff[:3] = Rotation.from_euler("x", 30.0, degrees=True).as_matrix() @ aff[:3]
    mask = (np.abs(k - 24) <= 10) & (np.abs(j - 50) <= 40) & (j != 70)
    arch = r94._straight_arch()

    widths: list[float] = []
    for step_mm in (0.5, 0.25, 0.1, 0.05):
        prof = pano.measure_arch_cross_section_ridge_profile(
            arch,
            10.0,
            bone_mask=mask,
            bone_affine=aff,
            occlusal_axis_lps=(0.0, 0.0, 1.0),
            depths_below_crest_mm=(0.0,),
            min_required_width_mm=4.0,
            min_required_height_mm=8.0,
            half_width_mm=9.0,
            half_height_mm=17.0,
            step_mm=step_mm,
        )
        assert prof.status == "INSUFFICIENT_BONE", f"step_mm={step_mm} stepped over 0.2mm air gap"
        assert prof.min_width_mm is not None
        assert prof.min_width_mm == pytest.approx(1.003332, abs=1e-3)
        widths.append(prof.min_width_mm)
    assert max(widths) - min(widths) < 1e-6

    # SE(3) 1000 mm invariance
    t_mat = w80._rigid_1000mm(5)
    rot_m = t_mat[:3, :3]
    aff_t = t_mat @ aff
    arch_t = pano.ArchCurve(
        control_points_lps=frames.apply(t_mat, arch.control_points_lps),
        sample_s_mm=arch.sample_s_mm.copy(),
        sample_points_lps=frames.apply(t_mat, arch.sample_points_lps),
        sample_tangents_lps=(arch.sample_tangents_lps @ rot_m.T),
        sample_buccal_normals_lps=(arch.sample_buccal_normals_lps @ rot_m.T),
        arc_length_mm=arch.arc_length_mm,
        midline_s_mm=arch.midline_s_mm,
        arch_jaw=arch.arch_jaw,
    )
    occ_t = tuple(float(c) for c in (rot_m @ np.array([0.0, 0.0, 1.0])))
    prof_t = pano.measure_arch_cross_section_ridge_profile(
        arch_t,
        10.0,
        bone_mask=mask,
        bone_affine=aff_t,
        occlusal_axis_lps=occ_t,
        depths_below_crest_mm=(0.0,),
        min_required_width_mm=4.0,
        min_required_height_mm=8.0,
        half_width_mm=9.0,
        half_height_mm=17.0,
        step_mm=0.25,
    )
    assert prof_t.status == "INSUFFICIENT_BONE"
    assert prof_t.min_width_mm == pytest.approx(widths[0], abs=1e-6)


def test_i_reject_forged_pass_touching_ridge_window_boundaries() -> None:
    """I: Reject forged PASS ridge profiles whose extents touch half_width_mm or half_height_mm."""
    ridge_pass, _ = r94._sample_pass_ridge_and_loop()
    for overrides in (
        {"half_width_mm": 4.0, "half_height_mm": 6.0},
        {"half_width_mm": 4.0},
        {"half_height_mm": 6.0},
    ):
        with pytest.raises(pano.PanoError):
            dataclasses.replace(ridge_pass, **overrides)

        # Also bypass __post_init__ via object.__setattr__ to verify independent diagnostic verifier
        forged = dataclasses.replace(ridge_pass)
        for k, v in overrides.items():
            object.__setattr__(forged, k, v)
        with pytest.raises(rm.ResliceMeasureError):
            rm.ridge_and_anterior_loop_diagnostics(forged)

    # Genuine fov_truncated=True, status='UNKNOWN' with window-touching extents remains valid
    trunc_depths = tuple(dataclasses.replace(d, meets_min_width=None) for d in ridge_pass.depth_widths)
    valid_trunc = dataclasses.replace(
        ridge_pass,
        half_width_mm=4.0,
        half_height_mm=6.0,
        fov_truncated=True,
        status="UNKNOWN",
        reason="fov_truncated",
        depth_widths=trunc_depths,
    )
    diag = rm.ridge_and_anterior_loop_diagnostics(valid_trunc)
    assert diag["overall_status"] == "UNKNOWN"


# ===========================================================================
# Findings F (P1) & K (P2): Sinus Readiness Metrics Validation
# ===========================================================================


def test_f_k_sinus_readiness_rejects_none_status_negative_lb_and_str_subclass() -> None:
    """F & K: Never promote rbh_status=None / missing / negative lb / str subclass to CERTIFIED."""
    vol, roi = w80._make_synthetic_sinus_case()
    seg = sinus.segment_sinus_roi(vol, roi, bone_threshold=500.0, air_threshold=-500.0)
    origin = (0.0, 0.0, 0.0)
    axis_z = (0.0, 0.0, 1.0)

    class _EvilStatusStr(str):
        def __str__(self) -> str:
            return "UNLISTED"

    # Finding F variants
    bad_rbh_cases = [
        sinus.ResidualBoneHeightResult(
            6.0, 5.0, 1.0, 0.5, origin, (0.0, 0.0, 6.0), origin, axis_z,
            provenance={"rbh_status": None}, rbh_lower_bound_mm=-1.0,
        ),
        sinus.ResidualBoneHeightResult(
            6.0, 5.0, 1.0, 0.5, origin, (0.0, 0.0, 6.0), origin, axis_z,
            provenance={"rbh_status": None}, rbh_lower_bound_mm=5.0,
        ),
        sinus.ResidualBoneHeightResult(
            6.0, 5.0, 1.0, 0.5, origin, (0.0, 0.0, 6.0), origin, axis_z,
            provenance={}, rbh_lower_bound_mm=5.0,
        ),
        sinus.ResidualBoneHeightResult(
            6.0, 5.0, 1.0, 0.5, origin, (0.0, 0.0, 6.0), origin, axis_z,
            provenance={"rbh_status": "CERTIFIED"}, rbh_lower_bound_mm=-0.01,
        ),
        sinus.ResidualBoneHeightResult(
            6.0, 5.0, 1.0, 0.5, origin, (0.0, 0.0, 6.0), origin, axis_z,
            provenance={"rbh_status": "CERTIFIED"}, rbh_lower_bound_mm=None,
        ),
        sinus.ResidualBoneHeightResult(
            6.0, 5.0, 1.0, 0.5, origin, (0.0, 0.0, 6.0), origin, axis_z,
            provenance={"rbh_status": "UNKNOWN"}, rbh_lower_bound_mm=5.0,
        ),
        sinus.ResidualBoneHeightResult(
            6.0, 5.0, 1.0, 0.5, origin, (0.0, 0.0, 6.0), origin, axis_z,
            provenance={"rbh_status": _EvilStatusStr("CERTIFIED")}, rbh_lower_bound_mm=5.0,
        ),
    ]
    for bad_rbh in bad_rbh_cases:
        with pytest.raises(sinus.SinusError):
            sinus.sinus_readiness_metrics(vol, segmentation=seg, rbh_result=bad_rbh)

    # Finding K: str subclass on dome_result.rbh_status rejected strictly
    dome = sinus.sinus_lift_dome(
        w80.LabelMap(seg.bone_mask, seg.affine),
        seg,
        vol,
        site_lps=(0.0, 0.0, 4.0),
        axis_lps=axis_z,
        elevation_height_mm=4.0,
        lift_radius_mm=3.5,
        error_budget_mm=0.5,
        require_certified_rbh=False,
    )
    evil_dome = dataclasses.replace(
        dome,
        rbh_status=_EvilStatusStr("CERTIFIED"),
        rbh_lower_bound_mm=5.0,
    )
    with pytest.raises(sinus.SinusError):
        sinus.sinus_readiness_metrics(vol, segmentation=seg, dome_result=evil_dome)

    # Legitimate CERTIFIED rbh_result still passes cleanly
    good_rbh = sinus.ResidualBoneHeightResult(
        6.0, 5.0, 1.0, 0.5, origin, (0.0, 0.0, 6.0), origin, axis_z,
        provenance={"rbh_status": "CERTIFIED"}, rbh_lower_bound_mm=5.0,
    )
    ready = sinus.sinus_readiness_metrics(vol, segmentation=seg, rbh_result=good_rbh)
    assert type(ready.rbh_status) is str and ready.rbh_status == "CERTIFIED"
    assert ready.l6_quant_ready is True


# ===========================================================================
# Finding J (P2): Strict exact combined clearance check (no 5e-13 status flip)
# ===========================================================================


def test_j_reject_sub_eps_forged_anterior_loop_combined_clearance() -> None:
    """J: Reject forged min_combined_clearance_mm = 2.0 when child clearance is 2.0 - 5e-13."""
    _, loop_pass = r94._sample_pass_ridge_and_loop()
    with pytest.raises(canal.CanalError):
        dataclasses.replace(
            loop_pass,
            anterior_loop_clearance_mm=2.0 - 5e-13,
            min_combined_clearance_mm=2.0,
        )

    # Bypass __post_init__ via object.__setattr__ to verify independent diagnostic verifier
    forged = dataclasses.replace(loop_pass)
    object.__setattr__(forged, "anterior_loop_clearance_mm", 2.0 - 5e-13)
    object.__setattr__(forged, "min_combined_clearance_mm", 2.0)
    with pytest.raises(rm.ResliceMeasureError):
        rm.ridge_and_anterior_loop_diagnostics(None, forged)

    # Exact boundary clearance == min_safety_margin_mm (2.0) remains valid PASS
    exact_pass = dataclasses.replace(
        loop_pass,
        canal_clearance_mm=2.5,
        anterior_loop_clearance_mm=2.0,
        min_combined_clearance_mm=2.0,
        collides=False,
        status="PASS",
    )
    diag = rm.ridge_and_anterior_loop_diagnostics(None, exact_pass)
    assert diag["overall_status"] == "PASS"


# ===========================================================================
# Findings L & M (2 P3): Guide Window degenerate triangles & SE(3) tol=0 rim
# ===========================================================================


def test_l_m_guide_window_degenerate_triangles_and_se3_zero_tol_rim() -> None:
    """L: Drop zero-area inside triangles; M: Exact rim passes at tol=0 under SE(3) 1000 mm."""
    corners = np.array(
        [[-2.0, -1.5, 0.0], [2.0, -1.5, 0.0], [2.0, 1.5, 0.0], [-2.0, 1.5, 0.0]],
        dtype=np.float64,
    )
    z_deg = np.array([[i, (i + 1) % 4, i] for i in range(4)], dtype=np.int64)
    t_mat = w80._rigid_1000mm(2)

    # Finding L: zero-area triangles dropped by _clip_aperture_z & rejected by _opening_profile
    assert len(guide_window._clip_aperture_z(corners[z_deg], 2.0)) == 0
    with pytest.raises(guide_window.GuideWindowError):
        guide_window._opening_profile(
            frames.apply(t_mat, corners),
            z_deg,
            guide_window.WindowSpec(t_mat, (4.0, 3.0, 4.0)),
            0.01,
        )

    # Finding M: exact rim passes at tol=0 at identity AND across 8 arbitrary SE(3) 1000 mm poses
    faces_rim = np.array(
        [row for i, j, _ in z_deg for row in ((i, j, i + 4), (i + 4, j, j + 4))],
        dtype=np.int64,
    )
    verts_rim = np.vstack((corners - [0.0, 0.0, 2.0], corners + [0.0, 0.0, 2.0]))

    prof_id = guide_window._opening_profile(
        verts_rim, faces_rim, guide_window.WindowSpec(np.eye(4, dtype=np.float64), (4.0, 3.0, 4.0)), 0.0
    )
    assert prof_id["through"] is True

    for seed in range(8):
        pose = w80._rigid_1000mm(seed)
        prof_se3 = guide_window._opening_profile(
            frames.apply(pose, verts_rim),
            faces_rim,
            guide_window.WindowSpec(pose, (4.0, 3.0, 4.0)),
            0.0,
        )
        assert prof_se3["through"] is True
        assert prof_se3["width_mm"] == pytest.approx(4.0, abs=1e-9)
        assert prof_se3["height_mm"] == pytest.approx(3.0, abs=1e-9)

    # Genuine sliver protruding 1e-4 mm inside the aperture at tol=0 MUST still fail
    sliver_v = np.vstack((verts_rim, [[1.9999, 0.0, 0.0], [2.0, 0.5, 0.0], [2.0, -0.5, 0.0]]))
    sliver_f = np.vstack((faces_rim, [[8, 9, 10]]))
    with pytest.raises(guide_window.GuideWindowError):
        guide_window._opening_profile(
            frames.apply(t_mat, sliver_v),
            sliver_f,
            guide_window.WindowSpec(t_mat, (4.0, 3.0, 4.0)),
            0.0,
        )


# ===========================================================================
# AUDIT-V298 R2 Regression Tests (P1-1, P1-2, P2-1, P2-2)
# ===========================================================================


def test_r2_p1_1_large_kink_v_bevels_never_split_and_zero_se3_normal_flips() -> None:
    """R2 P1-1: Concave/convex V-bevels (55/60/70/90 deg) MUST FAIL identically across SE(3) 1000 mm."""
    for kink_deg in (55.0, 60.0, 70.0, 90.0):
        for concave in (True, False):
            v_kink, f_kink = s95._make_kinked_v_bevel_mesh(
                2.1, 9.0, 1.65, kink_deg=kink_deg, concave=concave, closed=True
            )
            for min_area in (5.0, 8.0):
                base = bite.evaluate_scanbody_mesh_geometry_qc(
                    v_kink,
                    f_kink,
                    expected_post_radius_mm=2.1,
                    radius_tol_mm=0.05,
                    min_post_height_mm=7.5,
                    min_flat_facet_area_mm2=min_area,
                    flat_planarity_tol_mm=0.02,
                )
                assert base.status == "FAIL", f"V-bevel kink={kink_deg} concave={concave} falsely passed"
                assert base.passed is False
                assert base.flat_facet_normal_lps is None

                # Verify 0 branch flips across 6 random SE(3) 1000 mm transforms
                for seed in range(6):
                    pose = w80._rigid_1000mm(10 + seed)
                    cur = bite.evaluate_scanbody_mesh_geometry_qc(
                        frames.apply(pose, v_kink),
                        f_kink,
                        expected_post_radius_mm=2.1,
                        radius_tol_mm=0.05,
                        min_post_height_mm=7.5,
                        min_flat_facet_area_mm2=min_area,
                        flat_planarity_tol_mm=0.02,
                    )
                    assert cur.status == "FAIL"
                    assert cur.passed is False
                    assert cur.flat_facet_normal_lps is None
                    assert cur.reasons == base.reasons


def test_r2_p1_2_camelcase_phi_long_digit_underscore_ids_and_bidi_zwsp_zero_echo() -> None:
    """R2 P1-2: Reject CamelCase PHI, >=13-digit / underscore IDs, and Unicode Cf bidi/ZWSP with 0 echo."""
    fid = np.eye(3, dtype=np.float64) * 10.0
    plat = [0.0, 0.0, 0.0]
    apex = [0.0, 0.0, 9.0]
    ridge_pass, loop_pass = r94._sample_pass_ridge_and_loop()

    blocked_cases = [
        ("myPatientBirthDate=20000101", "20000101"),
        ("xnavPatientName=NguyenVanA", "NguyenVanA"),
        ("caseDOB=20000101", "20000101"),
        ("caseMRN=8899", "8899"),
        ("casePatientID=PT123", "PT123"),
        ("OtherPatientNames", "OtherPatientNames"),
        ("1234567890123", "1234567890123"),
        ("123_456_789_012", "123_456_789_012"),
        ("IMP-123:456:789", "123:456:789"),
        ("SITE\u202e46", "\u202e"),
        ("SITE\u200b46", "\u200b"),
        ("SITE\ufeff46", "\ufeff"),
        ("SITE\u202846", "\u2028"),
    ]
    for payload, secret in blocked_cases:
        with pytest.raises(nav_export.NavExportError) as nav_exc:
            nav_export.verify_nav_fiducial_lever_arm_tre(
                fid,
                plat,
                apex,
                fle_rms_mm=0.2,
                max_allowed_apex_tre_mm=1.0,
                min_principal_radius_mm=1.0,
                implant_id=payload,
            )
        assert payload not in str(nav_exc.value)
        assert secret not in str(nav_exc.value)

        with pytest.raises(rm.ResliceMeasureError) as rm_exc:
            rm.ridge_and_anterior_loop_diagnostics(ridge_pass, loop_pass, site_id=payload)
        assert payload not in str(rm_exc.value)
        assert secret not in str(rm_exc.value)

    # Legitimate technical IDs remain clean
    for ok_id in ("IMP-46", "site_16", "XNav_F1", "SITE_INFO_46", "BLT_4.1x10"):
        nav_ok = nav_export.verify_nav_fiducial_lever_arm_tre(
            fid,
            plat,
            apex,
            fle_rms_mm=0.2,
            max_allowed_apex_tre_mm=1.0,
            min_principal_radius_mm=1.0,
            implant_id=ok_id,
        )
        assert nav_ok["implant_id"] == ok_id and nav_ok["phi_free"] is True
        diag_ok = rm.ridge_and_anterior_loop_diagnostics(ridge_pass, loop_pass, site_id=ok_id)
        assert diag_ok["site_id"] == ok_id and diag_ok["phi_free"] is True


def test_r2_p2_1_reject_sub_eps_forged_ridge_width_and_min_width() -> None:
    """R2 P2-1: Reject forged (width=6.0, buccal=3.0, lingual=3.0-5e-10/5e-13) and min_width_mm=6.0 vs 6.0-5e-10."""
    ridge_pass, _ = r94._sample_pass_ridge_and_loop()

    # 1. Forged width_mm=6.0 vs buccal=3.0 + lingual=3.0-5e-10 (exceeds 1e-12 tol)
    with pytest.raises(pano.PanoError):
        pano.RidgeDepthWidthMeasurement(
            depth_below_crest_mm=1.0,
            width_mm=6.0,
            buccal_extent_mm=3.0,
            lingual_extent_mm=3.0 - 5e-10,
            has_bone=True,
            meets_min_width=True,
        )

    # 2. Sub-1e-12 forged buccal+lingual=6.0-5e-13 < req_w=6.0 claiming meets_min_width=True / PASS
    sub_child = pano.RidgeDepthWidthMeasurement(
        depth_below_crest_mm=1.0,
        width_mm=6.0,
        buccal_extent_mm=3.0,
        lingual_extent_mm=3.0 - 5e-13,
        has_bone=True,
        meets_min_width=True,
    )
    with pytest.raises(pano.PanoError):
        dataclasses.replace(
            ridge_pass,
            depth_widths=(sub_child,),
            min_width_mm=6.0,
            min_required_width_mm=6.0,
            status="PASS",
            reason=None,
        )
    # Bypass __post_init__ into diagnostics verifier
    forged_sub = dataclasses.replace(ridge_pass)
    object.__setattr__(forged_sub, "depth_widths", (sub_child,))
    object.__setattr__(forged_sub, "min_width_mm", 6.0)
    object.__setattr__(forged_sub, "min_required_width_mm", 6.0)
    with pytest.raises(rm.ResliceMeasureError):
        rm.ridge_and_anterior_loop_diagnostics(forged_sub)

    # 3. Forged min_width_mm=6.0 when depth_widths[0].width_mm = 6.0 - 5e-10
    short_child = pano.RidgeDepthWidthMeasurement(
        depth_below_crest_mm=1.0,
        width_mm=6.0 - 5e-10,
        buccal_extent_mm=3.0,
        lingual_extent_mm=3.0 - 5e-10,
        has_bone=True,
        meets_min_width=False,
    )
    with pytest.raises(pano.PanoError):
        dataclasses.replace(
            ridge_pass,
            depth_widths=(short_child,),
            min_width_mm=6.0,
            min_required_width_mm=6.0,
            status="INSUFFICIENT_BONE",
            reason="insufficient_width",
        )
    forged_min = dataclasses.replace(ridge_pass)
    object.__setattr__(forged_min, "depth_widths", (short_child,))
    object.__setattr__(forged_min, "min_width_mm", 6.0)
    object.__setattr__(forged_min, "min_required_width_mm", 6.0)
    object.__setattr__(forged_min, "status", "INSUFFICIENT_BONE")
    object.__setattr__(forged_min, "reason", "insufficient_width")
    with pytest.raises(rm.ResliceMeasureError):
        rm.ridge_and_anterior_loop_diagnostics(forged_min)


def test_r2_p2_2_f06_gv_variants_and_sinus_lb_exceeding_display() -> None:
    """R2 P2-2: Block 850GV/GV_850/H_U/D.2/D__2 F06 variants (0 echo) & sinus rbh_lower_bound_mm > rbh_display_mm."""
    fid = np.eye(3, dtype=np.float64) * 10.0
    plat = [0.0, 0.0, 0.0]
    apex = [0.0, 0.0, 9.0]
    ridge_pass, loop_pass = r94._sample_pass_ridge_and_loop()

    for bad_f06 in ("850GV", "GV_850", "850.5 GV", "H_U", "H.U", "D.2", "D__2", "IMP-D.3", "case850GV"):
        with pytest.raises(nav_export.NavExportError) as nav_exc:
            nav_export.verify_nav_fiducial_lever_arm_tre(
                fid,
                plat,
                apex,
                fle_rms_mm=0.2,
                max_allowed_apex_tre_mm=1.0,
                min_principal_radius_mm=1.0,
                implant_id=bad_f06,
            )
        assert bad_f06 not in str(nav_exc.value)

        with pytest.raises(rm.ResliceMeasureError) as rm_exc:
            rm.ridge_and_anterior_loop_diagnostics(ridge_pass, loop_pass, site_id=bad_f06)
        assert bad_f06 not in str(rm_exc.value)

    # Sinus: rbh_lower_bound_mm > rbh_display_mm MUST fail closed (SinusError)
    vol, roi = w80._make_synthetic_sinus_case()
    seg = sinus.segment_sinus_roi(vol, roi, bone_threshold=500.0, air_threshold=-500.0)
    with pytest.raises(sinus.SinusError):
        sinus._compose_readiness_metrics(
            vol.affine,
            bone_voxel_count=100,
            sinus_voxel_count=100,
            truncated_sinus=False,
            truncated_bone=False,
            fov_truncated_face_count=0,
            rbh_status="CERTIFIED",
            rbh_lower_bound_mm=9.0,
            rbh_display_mm=2.0,
        )
    origin = (0.0, 0.0, 0.0)
    axis_z = (0.0, 0.0, 1.0)
    bad_rbh = sinus.ResidualBoneHeightResult(
        2.0, 1.5, 0.5, 0.2, origin, (0.0, 0.0, 2.0), origin, axis_z,
        provenance={"rbh_status": "CERTIFIED"}, rbh_lower_bound_mm=9.0,
    )
    with pytest.raises(sinus.SinusError):
        sinus.sinus_readiness_metrics(vol, segmentation=seg, rbh_result=bad_rbh)


# ===========================================================================
# AUDIT-V298R R3 Regression Tests (P1-1R, P1-2R, P3-1)
# ===========================================================================


def _make_stepped_360_collar_v_bevel_scanbody(
    *,
    r_post: float = 3.0,
    r_collar: float = 2.2,
    h_collar: float = 3.0,
    h_post: float = 9.0,
    x_cut: float = 2.35,
    kink_deg: float = 30.0,
    asymmetry: float = 0.0,
    n_seg: int = 72,
) -> tuple[np.ndarray, np.ndarray]:
    """Build watertight closed stepped 360-deg collared scanbody with an upper kinked V-bevel."""
    half_ang = math.acos(x_cut / r_post)
    y_max = r_post * math.sin(half_ang)
    arc_thetas = np.linspace(half_ang, 2.0 * math.pi - half_ang, n_seg, endpoint=True)

    # Upper post profile: circular arc + 2-facet kinked V-bevel across [-y_max, +y_max]
    post_ring: list[tuple[float, float]] = [
        (r_post * math.cos(th), r_post * math.sin(th)) for th in arc_thetas
    ]
    y_apex = asymmetry * y_max
    tan_half = math.tan(math.radians(kink_deg / 2.0))
    x_apex = x_cut - (y_max - abs(y_apex)) * tan_half
    n_sub = 8
    for k in range(1, n_sub):
        t = k / n_sub
        post_ring.append((x_cut + t * (x_apex - x_cut), -y_max + t * (y_apex - (-y_max))))
    post_ring.append((x_apex, y_apex))
    for k in range(1, n_sub):
        t = k / n_sub
        post_ring.append((x_apex + t * (x_cut - x_apex), y_apex + t * (y_max - y_apex)))

    # Map every ring vertex angle onto the lower 360-deg collar circle r = r_collar
    post_xy = np.asarray(post_ring, dtype=np.float64)
    ring_ang = np.arctan2(post_xy[:, 1], post_xy[:, 0])
    collar_xy = np.column_stack((r_collar * np.cos(ring_ang), r_collar * np.sin(ring_ang)))
    m = len(post_xy)

    # Lower collar -> chamfered transition (joins recessed collar directly into V-bevel) -> upper post
    rings: list[tuple[np.ndarray, float]] = [
        (collar_xy, 0.0),
        (collar_xy, 0.5 * h_collar),
        (collar_xy, h_collar),
        (0.5 * (collar_xy + post_xy), h_collar + 0.35),
    ]
    for z in np.linspace(h_collar + 0.7, h_collar + h_post, 8, dtype=np.float64):
        rings.append((post_xy, float(z)))

    n_rings = len(rings)
    verts_list: list[np.ndarray] = []
    for xy_arr, z_val in rings:
        verts_list.append(np.column_stack((xy_arr, np.full(m, z_val, dtype=np.float64))))
    verts = np.vstack(verts_list)
    bot_c = len(verts)
    top_c = len(verts) + 1
    verts = np.vstack((verts, [[0.0, 0.0, 0.0], [0.0, 0.0, h_collar + h_post]]))

    faces_list: list[tuple[int, int, int]] = []
    for ri in range(n_rings - 1):
        b0 = ri * m
        b1 = (ri + 1) * m
        for j in range(m):
            jn = (j + 1) % m
            faces_list.append((b0 + j, b0 + jn, b1 + jn))
            faces_list.append((b0 + j, b1 + jn, b1 + j))
    top_base = (n_rings - 1) * m
    for j in range(m):
        jn = (j + 1) % m
        faces_list.append((bot_c, jn, j))
        faces_list.append((top_c, top_base + j, top_base + jn))

    return verts, np.asarray(faces_list, dtype=np.int64)


def test_r3_p1_1r_stepped_360_collar_kinked_v_bevels_fail_and_zero_se3_flips() -> None:
    """R3 P1-1R: Stepped 360-deg collared scanbody with 15/30/45/60/90-deg V-bevel MUST FAIL with 0 SE(3) flips."""
    for kink_deg in (15.0, 30.0, 45.0, 60.0, 90.0):
        for asym in (0.0, 0.25):
            v_sc, f_sc = _make_stepped_360_collar_v_bevel_scanbody(
                r_post=3.0,
                r_collar=2.2,
                h_collar=3.0,
                h_post=9.0,
                x_cut=2.35,
                kink_deg=kink_deg,
                asymmetry=asym,
            )
            base = bite.evaluate_scanbody_mesh_geometry_qc(
                v_sc,
                f_sc,
                expected_post_radius_mm=3.0,
                radius_tol_mm=0.10,
                min_post_height_mm=6.0,
                min_flat_facet_area_mm2=4.0,
                flat_planarity_tol_mm=0.02,
            )
            assert base.status == "FAIL", f"Collared V-bevel kink={kink_deg} asym={asym} falsely passed"
            assert base.passed is False
            assert base.flat_facet_normal_lps is None

            if asym == 0.0:
                for seed in range(6):
                    pose = w80._rigid_1000mm(30 + seed)
                    cur = bite.evaluate_scanbody_mesh_geometry_qc(
                        frames.apply(pose, v_sc),
                        f_sc,
                        expected_post_radius_mm=3.0,
                        radius_tol_mm=0.10,
                        min_post_height_mm=6.0,
                        min_flat_facet_area_mm2=4.0,
                        flat_planarity_tol_mm=0.02,
                    )
                    assert cur.status == "FAIL"
                    assert cur.passed is False
                    assert cur.flat_facet_normal_lps is None
                    assert cur.reasons == base.reasons


def test_r3_p1_2r_allcaps_lowercase_concat_phi_and_embedded_f06_zero_echo() -> None:
    """R3 P1-2R: Block ALL-CAPS/lowercase concatenated PHI & embedded F06 (0 echo) while keeping clean IDs."""
    fid = np.eye(3, dtype=np.float64) * 10.0
    plat = [0.0, 0.0, 0.0]
    apex = [0.0, 0.0, 9.0]
    ridge_pass, loop_pass = r94._sample_pass_ridge_and_loop()

    blocked = [
        ("SITEDOB=20000101", "20000101"),
        ("SITEMRN88991", "88991"),
        ("CASEDOB=20000101", "20000101"),
        ("casedob=20000101", "20000101"),
        ("casemrn=8899", "8899"),
        ("MYFULLNAME=NGUYEN", "NGUYEN"),
        ("MYNAME=NGUYEN", "NGUYEN"),
        ("SITECCCD=12345678", "12345678"),
        ("AccessionNumber-TEST", "AccessionNumber"),
        ("StudyID-SYN", "StudyID"),
        ("SITEhu_850", "850"),
        ("SITEd2", "SITEd2"),
    ]
    for payload, secret in blocked:
        with pytest.raises(nav_export.NavExportError) as nav_exc:
            nav_export.verify_nav_fiducial_lever_arm_tre(
                fid,
                plat,
                apex,
                fle_rms_mm=0.2,
                max_allowed_apex_tre_mm=1.0,
                min_principal_radius_mm=1.0,
                implant_id=payload,
            )
        assert payload not in str(nav_exc.value)
        assert secret not in str(nav_exc.value)

        with pytest.raises(rm.ResliceMeasureError) as rm_exc:
            rm.ridge_and_anterior_loop_diagnostics(ridge_pass, loop_pass, site_id=payload)
        assert payload not in str(rm_exc.value)
        assert secret not in str(rm_exc.value)

    # Clean ASCII IDs pass BOTH modules (including "adobe")
    for ok_ascii in ("IMP-46", "site_16", "XNav_F1", "adobe"):
        nav_ok = nav_export.verify_nav_fiducial_lever_arm_tre(
            fid,
            plat,
            apex,
            fle_rms_mm=0.2,
            max_allowed_apex_tre_mm=1.0,
            min_principal_radius_mm=1.0,
            implant_id=ok_ascii,
        )
        assert nav_ok["implant_id"] == ok_ascii and nav_ok["phi_free"] is True
        diag_ok = rm.ridge_and_anterior_loop_diagnostics(ridge_pass, loop_pass, site_id=ok_ascii)
        assert diag_ok["site_id"] == ok_ascii and diag_ok["phi_free"] is True

    # Clean Vietnamese technical string remains accepted on reslice_measure_step (not falsely flagged as HU)
    vn_ok = rm.ridge_and_anterior_loop_diagnostics(ridge_pass, loop_pass, site_id="huấn_luyện_mô_hình")
    assert vn_ok["site_id"] == "huấn_luyện_mô_hình" and vn_ok["phi_free"] is True


def test_python_39_ast_compatibility_for_all_v2_98_files() -> None:
    """All V2-98 modified production & test files parse cleanly under Python 3.9 AST."""
    root = Path(__file__).resolve().parents[1]
    targets = (
        "ivn/nav_export.py",
        "ivn/bite.py",
        "ivn/pano.py",
        "ivn/canal.py",
        "ivn/sinus.py",
        "ivn/guide_window.py",
        "slicer/ImplantVN/ImplantVNLib/logic/reslice_measure_step.py",
        "tests/test_v2_98_astra_w11w13_cross_review_fixes.py",
    )
    for rel in targets:
        src = (root / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel, feature_version=(3, 9))
        has_future = any(
            isinstance(node, ast.ImportFrom)
            and node.module == "__future__"
            and any(alias.name == "annotations" for alias in node.names)
            for node in tree.body[:4]
        )
        assert has_future, f"{rel} missing from __future__ import annotations"
