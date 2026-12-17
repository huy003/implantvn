"""V2-113 adversarial regression tests closing XA-W14B2 P0-1 and all #101/#103 findings.

Covers:
- P0-1: Bent exterior slot under roof classified as outer wall (ivn/crown_axis.py).
- P1-1: Sub-step air interval exact trilinear cubic ray crossing (ivn/pano.py).
- P1-2: Explicit rbh_lower_bound_certified=False denial & contradictory dome RBH (ivn/sinus.py).
- P1-3: Asymmetric stepped-collar V-bevel sustained axial crease veto (ivn/bite.py).
- P1-8, P1-9, P2-4, P2-5, P2-6: Open antagonist transverse cut, complete solid containment,
  immutable vertex distance arrays, pose-invariant clipped penetration area, and positive
  face-interior gap + bounded in-band integration (ivn/crown_eval.py + prosthetic_step.py).
- P1-4, P2-1, P3-2, stub_n1: DICOM PS3.15 keywords/8-hex tags, HUvalue850/GVscore400 F06
  blocking with 0 echo, and clean-ID preservation (QUAD_1/ID_1/CAD_2/SITE_ID_4/stub_n1)
  across ivn/phi_f06_guard.py and all 6 #101/#103 modules.
- P3-3: Portable ImplantVNLib.logic.* imports in tests/test_v2_102_*.py.
"""
from __future__ import annotations

import dataclasses
import math
import sys
from pathlib import Path
from typing import Tuple

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SLICER_MOD_DIR = str(_REPO_ROOT / "slicer" / "ImplantVN")
if _SLICER_MOD_DIR not in sys.path:
    sys.path.insert(0, _SLICER_MOD_DIR)

from ivn.bite import evaluate_scanbody_mesh_geometry_qc
from ivn.crown_axis import CrownAxisError, evaluate_screw_channel_emergence
from ivn.crown_eval import ProstheticContactMap, compute_prosthetic_contact_map
from ivn.crown_tibase import build_crown_on_tibase, load_crown_tibase_params
from ivn.guide_hug import HuggingError, evaluate_guide_seating_tripod_stability
from ivn.multi_implant import (
    ImplantParallelismInput,
    MultiImplantError,
    evaluate_multi_implant_parallelism_and_crestal_spacing,
)
from ivn.nav_export import NavExportError, verify_nav_fiducial_lever_arm_tre
from ivn.pano import ArchCurve, measure_arch_cross_section_ridge_profile
from ivn.phi_f06_guard import PhiF06GuardError, validate_clean_identifier
from ivn.sinus import (
    ResidualBoneHeightResult,
    SinusError,
    SinusLiftDomeResult,
    segment_sinus_roi,
    sinus_readiness_metrics,
)
from ImplantVNLib.logic.guide_window_step import (
    GuideWindowStepError,
    guide_seating_stability_diagnostics,
)
from ImplantVNLib.logic.prosthetic_step import (
    ProstheticStepError,
    prosthetic_contact_and_channel_qc,
)
from ImplantVNLib.logic.real_plan import multi_implant_parallelism_summary
from ImplantVNLib.logic.reslice_measure_step import (
    ResliceMeasureError,
    ridge_and_anterior_loop_diagnostics,
)
from tests.test_v2_80_wave11_cad_geometry_p2_hardening import _make_synthetic_sinus_case
from tests.test_v2_88_crown_contact_map_and_screw_channel_qc import (
    make_cylinder,
    make_hollow_box,
    make_hollow_cylinder,
)
from tests.test_v2_94_ridge_cross_section_profiler_and_anterior_loop_qc import _straight_arch
from tests.test_v2_98_astra_w11w13_cross_review_fixes import (
    _make_stepped_360_collar_v_bevel_scanbody,
)
from tests.test_v2_99_mesh_printability_and_decimation_fidelity_qc import (
    _extrude_2d_polygon_prism,
)
from tests.test_v2_102_astra_w12w13b2_cross_review_fixes import (
    _equilateral_tripod,
    _valid_pass_tripod,
    make_box,
    random_se3_1000mm,
    transform_mesh,
)


def _make_bent_exterior_slot_under_roof(*, bend_y: float = 1.1) -> Tuple[np.ndarray, np.ndarray]:
    """Exact XA-W14B2 P0-1 closed 26-vertex, 48-face mesh with bent exterior slot under roof."""
    poly = [
        (-5.0, -5.0),
        (5.0, -5.0),
        (5.0, bend_y),
        (3.0, bend_y),
        (3.0, -1.5),
        (0.8, -1.5),
        (0.8, 1.5),
        (5.0, 1.5),
        (5.0, 5.0),
        (-5.0, 5.0),
    ]
    v, f = _extrude_2d_polygon_prism(poly, z1=8.0)
    f = f[~np.all(f >= 10, axis=1)]
    underside = [(12, 13, 17), (13, 16, 17), (13, 14, 15), (13, 15, 16)]
    ring = [10 + idx for idx in (0, 1, 2, 7, 8, 9)]
    v_top = np.array([[v[idx, 0], v[idx, 1], 10.0] for idx in ring], dtype=np.float64)
    v = np.vstack([v, v_top])
    extra_f = list(underside)
    for k in range(len(ring)):
        a, b = ring[k], ring[(k + 1) % len(ring)]
        c, d = 20 + k, 20 + (k + 1) % len(ring)
        extra_f.append((a, b, d))
        extra_f.append((a, d, c))
    for k in range(1, len(ring) - 1):
        extra_f.append((20, 20 + k, 20 + k + 1))
    f = np.vstack([f, np.asarray(extra_f, dtype=np.int64)])
    return v, f


def _transform_arch(arch: ArchCurve, rot: np.ndarray, trans: np.ndarray) -> ArchCurve:
    kw = {}
    for fld in dataclasses.fields(arch):
        val = getattr(arch, fld.name)
        if isinstance(val, np.ndarray) and val.ndim == 2 and val.shape[1] == 3:
            kw[fld.name] = (val @ rot.T + trans) if "point" in fld.name else (val @ rot.T)
        elif isinstance(val, np.ndarray) and val.ndim == 1 and val.shape[0] == 3:
            kw[fld.name] = rot @ val
    return dataclasses.replace(arch, **kw)


def _make_stepped_collar_single_flat_scanbody(
    *,
    r_post: float = 3.0,
    r_collar: float = 2.2,
    h_collar: float = 3.0,
    h_post: float = 9.0,
    x_cut: float = 2.35,
    n_seg: int = 72,
) -> Tuple[np.ndarray, np.ndarray]:
    """Valid closed stepped-collar scanbody with ONE true planar lateral bevel flat."""
    half_ang = math.acos(x_cut / r_post)
    y_max = r_post * math.sin(half_ang)
    arc_thetas = np.linspace(half_ang, 2.0 * math.pi - half_ang, n_seg, endpoint=True)
    post_ring = [(r_post * math.cos(th), r_post * math.sin(th)) for th in arc_thetas]
    for k in range(1, 16):
        t = k / 16.0
        post_ring.append((x_cut, -y_max + t * (2.0 * y_max)))
    post_xy = np.asarray(post_ring, dtype=np.float64)
    ring_ang = np.arctan2(post_xy[:, 1], post_xy[:, 0])
    collar_xy = np.column_stack((r_collar * np.cos(ring_ang), r_collar * np.sin(ring_ang)))
    m = len(post_xy)
    rings = [
        (collar_xy, 0.0),
        (collar_xy, 0.5 * h_collar),
        (collar_xy, h_collar),
        (0.5 * (collar_xy + post_xy), h_collar + 0.35),
    ]
    for z_val in np.linspace(h_collar + 0.7, h_collar + h_post, 8, dtype=np.float64):
        rings.append((post_xy, float(z_val)))
    verts = np.vstack(
        [np.column_stack((xy, np.full(m, z_v, dtype=np.float64))) for xy, z_v in rings]
    )
    bot_c = len(verts)
    top_c = len(verts) + 1
    verts = np.vstack((verts, [[0.0, 0.0, 0.0], [0.0, 0.0, h_collar + h_post]]))
    faces_list = []
    for ri in range(len(rings) - 1):
        b0, b1 = ri * m, (ri + 1) * m
        for j in range(m):
            jn = (j + 1) % m
            faces_list.append((b0 + j, b0 + jn, b1 + jn))
            faces_list.append((b0 + j, b1 + jn, b1 + j))
    top_base = (len(rings) - 1) * m
    for j in range(m):
        jn = (j + 1) % m
        faces_list.append((bot_c, jn, j))
        faces_list.append((top_c, top_base + j, top_base + jn))
    return verts, np.asarray(faces_list, dtype=np.int64)


# =============================================================================
# 1. P0-1: Bent exterior slot under a roof (ivn/crown_axis.py)
# =============================================================================


@pytest.mark.parametrize("pose_seed", [None, 0, 2])
def test_01_p0_1_bent_exterior_slot_under_roof_fails_perforation(pose_seed: int | None) -> None:
    v, f = _make_bent_exterior_slot_under_roof(bend_y=1.1)
    assert v.shape == (26, 3) and f.shape == (48, 3)
    if pose_seed is None:
        vm, plat, ax = v, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)
    else:
        rot, trans = random_se3_1000mm(pose_seed)
        vm = transform_mesh((v, f), rot, trans)[0]
        plat = tuple(trans.tolist())
        ax = tuple((rot @ np.array([0.0, 0.0, 1.0], dtype=np.float64)).tolist())

    qc = evaluate_screw_channel_emergence(
        (vm, f),
        implant_platform_lps=plat,
        implant_axis_lps=ax,
        crown_occlusal_axis_lps=ax,
        channel_radius_mm=1.0,
        max_angulation_deg=20.0,
        min_wall_thickness_mm=0.5,
    )
    assert qc.outer_radial_clearance_mm == pytest.approx(0.8, abs=1e-7)
    assert qc.min_wall_thickness_mm == pytest.approx(-0.2, abs=1e-7)
    assert qc.lateral_wall_perforation is True
    assert qc.status == "FAIL"
    assert prosthetic_contact_and_channel_qc(None, qc)["status"] == "FAIL"


def test_02_p0_1_straight_slot_and_true_closed_cervical_socket_controls() -> None:
    v_str, f_str = _make_bent_exterior_slot_under_roof(bend_y=0.0)
    qc_str = evaluate_screw_channel_emergence(
        (v_str, f_str),
        implant_platform_lps=(0.0, 0.0, 0.0),
        implant_axis_lps=(0.0, 0.0, 1.0),
        crown_occlusal_axis_lps=(0.0, 0.0, 1.0),
        channel_radius_mm=1.0,
        max_angulation_deg=20.0,
        min_wall_thickness_mm=0.5,
    )
    assert qc_str.outer_radial_clearance_mm == pytest.approx(0.8, abs=1e-7)
    assert qc_str.min_wall_thickness_mm == pytest.approx(-0.2, abs=1e-7)
    assert qc_str.lateral_wall_perforation is True
    assert qc_str.status == "FAIL"

    # True closed cervical internal socket stays internal -> PASS with 4.0 outer clearance, 1.5 wall.
    hollow = make_hollow_box(outer_half_xy=4.0, inner_half_xy=2.5, z0=0.0, z_cavity_top=6.0, z_outer_top=8.0)
    rot, trans = random_se3_1000mm(7)
    z_rot = tuple((rot @ np.array([0.0, 0.0, 1.0], dtype=np.float64)).tolist())
    qc_sock = evaluate_screw_channel_emergence(
        transform_mesh(hollow, rot, trans),
        implant_platform_lps=tuple(trans.tolist()),
        implant_axis_lps=z_rot,
        crown_occlusal_axis_lps=z_rot,
        channel_radius_mm=1.0,
        max_angulation_deg=20.0,
        min_wall_thickness_mm=1.0,
    )
    assert qc_sock.outer_radial_clearance_mm == pytest.approx(4.0, abs=1e-7)
    assert qc_sock.min_wall_thickness_mm == pytest.approx(1.5, abs=1e-7)
    assert qc_sock.lateral_wall_perforation is False
    assert qc_sock.status == "PASS"


# =============================================================================
# 2. P1-1: Sub-step air interval exact trilinear cubic ray crossing (ivn/pano.py)
# =============================================================================


@pytest.mark.parametrize("pose_seed", [None, 0])
@pytest.mark.parametrize("step_mm", [0.25, 0.125])
def test_03_p1_1_substep_air_interval_exact_ridge_width_and_summary(
    pose_seed: int | None, step_mm: float
) -> None:
    z, y, x = np.mgrid[-20:21, -12:13, -8:9]
    mask = ((-10 <= z) & (z <= 0) & (-1 <= y) & (y <= 5) & ~((x == 0) & (y == 2))).astype(bool)
    aff = np.eye(4, dtype=np.float64)
    aff[:3, 3] = [-8.49, -11.875, -20.0]
    arch0 = _straight_arch()

    if pose_seed is None:
        arch_use, aff_use, occ = arch0, aff, (0.0, 0.0, 1.0)
    else:
        rot, trans = random_se3_1000mm(pose_seed)
        arch_use = _transform_arch(arch0, rot, trans)
        aff_use = aff.copy()
        aff_use[:3, :3] = rot @ aff[:3, :3]
        aff_use[:3, 3] = rot @ aff[:3, 3] + trans
        occ = tuple((rot @ np.array([0.0, 0.0, 1.0], dtype=np.float64)).tolist())

    prof = measure_arch_cross_section_ridge_profile(
        arch_use,
        10.0,
        bone_mask=mask,
        bone_affine=aff_use,
        occlusal_axis_lps=occ,
        depths_below_crest_mm=(1.0,),
        half_width_mm=9.0,
        half_height_mm=17.0,
        step_mm=step_mm,
        min_required_width_mm=4.0,
        min_required_height_mm=8.0,
        mask_certified=True,
    )
    expected_w = 2.125 - (1.0 / 51.0) + 1.375
    assert prof.min_width_mm == pytest.approx(expected_w, abs=1e-6)
    assert prof.ridge_height_mm == pytest.approx(11.0, abs=1e-6)
    assert prof.status == "INSUFFICIENT_BONE"

    diag = ridge_and_anterior_loop_diagnostics(ridge_profile=prof, site_id="QUAD_1")
    assert diag["overall_status"] == "FAIL"
    assert diag["ridge_status"] == "INSUFFICIENT_BONE"
    assert diag["site_id"] == "QUAD_1"
    assert diag["phi_free"] is True


# =============================================================================
# 3. P1-2: Explicit RBH certification denial & contradictory dome (ivn/sinus.py)
# =============================================================================


def test_04_p1_2_explicit_rbh_denial_and_contradictory_dome_rejected() -> None:
    vol, roi = _make_synthetic_sinus_case()
    seg = segment_sinus_roi(vol, roi, bone_threshold=500.0, air_threshold=-500.0)
    origin = (0.0, 0.0, 0.0)
    axis_z = (0.0, 0.0, 1.0)

    # Explicit rbh_lower_bound_certified=False or non-bool must NEVER certify!
    for bad_flag in (False, 0, 1, "true", "false", None):
        bad_rbh = ResidualBoneHeightResult(
            6.0, 5.0, 1.0, 0.5, origin, (0.0, 0.0, 6.0), origin, axis_z,
            provenance={"rbh_status": "CERTIFIED", "rbh_lower_bound_certified": bad_flag},
            rbh_lower_bound_mm=5.0,
            rbh_lower_bound_after_budget_mm=4.0,
        )
        with pytest.raises(SinusError):
            sinus_readiness_metrics(vol, segmentation=seg, rbh_result=bad_rbh)

    # Valid certified rbh_result passes alone.
    good_rbh = ResidualBoneHeightResult(
        6.0, 5.0, 1.0, 0.5, origin, (0.0, 0.0, 6.0), origin, axis_z,
        provenance={"rbh_status": "CERTIFIED", "rbh_lower_bound_certified": True},
        rbh_lower_bound_mm=5.0,
        rbh_lower_bound_after_budget_mm=4.0,
    )
    ok_ready = sinus_readiness_metrics(vol, segmentation=seg, rbh_result=good_rbh)
    assert ok_ready.rbh_status == "CERTIFIED"
    assert ok_ready.l6_quant_ready is True
    assert ok_ready.blocker_code == "NONE"

    # Contradictory dome (bound=50 > display=6) rejected even alongside valid rbh_result.
    bad_dome_impossible = SinusLiftDomeResult(
        analytic_volume_mm3=10.0, planned_volume_mm3=10.0, planned_volume_cm3=0.01,
        discretization_uncertainty_mm3=0.1, elevation_height_mm=4.0, lift_radius_mm=3.5,
        error_budget_mm=0.5, approach="crestal",
        rbh_lower_bound_mm=50.0, rbh_after_budget_mm=49.5, rbh_display_mm=6.0,
        rbh_status="CERTIFIED", graft_mask=seg.bone_mask,
    )
    with pytest.raises(SinusError):
        sinus_readiness_metrics(vol, segmentation=seg, rbh_result=good_rbh, dome_result=bad_dome_impossible)
    with pytest.raises(SinusError):
        sinus_readiness_metrics(vol, segmentation=seg, dome_result=bad_dome_impossible)

    # Contradictory simultaneous certified rbh_result (5.0) vs dome_result (4.0) rejected.
    bad_dome_conflict = dataclasses.replace(
        bad_dome_impossible, rbh_lower_bound_mm=4.0, rbh_after_budget_mm=3.5
    )
    with pytest.raises(SinusError):
        sinus_readiness_metrics(vol, segmentation=seg, rbh_result=good_rbh, dome_result=bad_dome_conflict)


# =============================================================================
# 4. P1-3: Asymmetric stepped-collar V-bevel veto (ivn/bite.py)
# =============================================================================


@pytest.mark.parametrize("asymmetry", [0.0, 0.25, 0.65, 0.75])
@pytest.mark.parametrize("kink_deg", [15.0, 30.0, 45.0, 60.0, 90.0])
def test_05_p1_3_asymmetric_stepped_collar_v_bevels_fail_zero_leaks(
    asymmetry: float, kink_deg: float
) -> None:
    v_sc, f_sc = _make_stepped_360_collar_v_bevel_scanbody(
        asymmetry=asymmetry, kink_deg=kink_deg
    )
    for seed in (None, 30, 33, 35):
        if seed is None:
            vm = v_sc
        else:
            rot, trans = random_se3_1000mm(seed)
            vm = transform_mesh((v_sc, f_sc), rot, trans)[0]
        qc = evaluate_scanbody_mesh_geometry_qc(
            vm,
            f_sc,
            expected_post_radius_mm=3.0,
            radius_tol_mm=0.10,
            min_post_height_mm=6.0,
            min_flat_facet_area_mm2=4.0,
            flat_planarity_tol_mm=0.02,
        )
        assert qc.status == "FAIL", f"Leaked asym={asymmetry}, kink={kink_deg}, seed={seed}"


def test_06_p1_3_valid_stepped_collar_single_flat_scanbody_passes() -> None:
    v_ok, f_ok = _make_stepped_collar_single_flat_scanbody()
    for seed in (None, 42):
        vm = v_ok if seed is None else transform_mesh((v_ok, f_ok), *random_se3_1000mm(seed))[0]
        qc = evaluate_scanbody_mesh_geometry_qc(
            vm,
            f_ok,
            expected_post_radius_mm=3.0,
            radius_tol_mm=0.10,
            min_post_height_mm=6.0,
            min_flat_facet_area_mm2=4.0,
            flat_planarity_tol_mm=0.02,
        )
        assert qc.status == "PASS"
        assert qc.flat_facet_area_mm2 >= 25.0


# =============================================================================
# 5. P1-8, P1-9, P2-4, P2-5, P2-6: Crown contact map & summary (ivn/crown_eval.py + prosthetic_step.py)
# =============================================================================


@pytest.mark.parametrize("pose_seed", [None, 0])
def test_07_p1_8_open_antagonist_transverse_crossing_fails_and_flush_passes(
    pose_seed: int | None,
) -> None:
    crown = make_box((-1.0, -1.0, -1.0), (1.0, 1.0, 0.0))
    b_v, b_f = make_box((-2.0, 0.93, -0.3), (2.0, 0.97, 0.3))
    bar_open = (b_v, b_f[:-2])
    flush_v, flush_f = make_box((-0.5, -0.5, 0.0), (0.5, 0.5, 1.0))
    flush_open = (flush_v, flush_f[:-2])

    if pose_seed is not None:
        rot, trans = random_se3_1000mm(pose_seed)
        crown = transform_mesh(crown, rot, trans)
        bar_open = transform_mesh(bar_open, rot, trans)
        flush_open = transform_mesh(flush_open, rot, trans)

    # Zero tolerance: strict transverse crossing MUST FAIL in both map and summary.
    cmap = compute_prosthetic_contact_map(
        crown,
        antagonist_mesh=bar_open,
        occlusal_contact_band_mm=(0.0, 0.15),
        interproximal_contact_band_mm=(0.0, 0.15),
        penetration_tol_mm=0.0,
    )
    assert cmap.min_occlusal_clearance_mm is not None and cmap.min_occlusal_clearance_mm < 0.0
    assert cmap.occlusal_penetration_area_mm2 == pytest.approx(0.104, abs=1e-6)
    assert cmap.status == "FAIL"
    assert prosthetic_contact_and_channel_qc(cmap, None)["status"] == "FAIL"

    # Positive tolerance > observed open depth: signed extent unbounded -> UNKNOWN.
    cmap_unk = compute_prosthetic_contact_map(
        crown,
        antagonist_mesh=bar_open,
        occlusal_contact_band_mm=(0.0, 0.15),
        interproximal_contact_band_mm=(0.0, 0.15),
        penetration_tol_mm=0.5,
    )
    assert cmap_unk.occlusal_status == "UNKNOWN"
    assert prosthetic_contact_and_channel_qc(cmap_unk, None)["status"] == "UNKNOWN"

    # Flush-touching open antagonist remains PASS!
    cmap_flush = compute_prosthetic_contact_map(
        crown,
        antagonist_mesh=flush_open,
        occlusal_contact_band_mm=(0.0, 0.15),
        interproximal_contact_band_mm=(0.0, 0.15),
        penetration_tol_mm=0.0,
    )
    assert cmap_flush.status == "PASS"
    assert prosthetic_contact_and_channel_qc(cmap_flush, None)["status"] == "PASS"


@pytest.mark.parametrize("pose_seed", [None, 0])
def test_08_p1_9_complete_containment_blocks_solid_overlap(pose_seed: int | None) -> None:
    crown = make_box((-1.0, -1.0, -1.0), (1.0, 1.0, 0.0))
    inside = make_box((-0.95, -0.95, -0.6), (0.95, 0.95, -0.05))
    if pose_seed is not None:
        rot, trans = random_se3_1000mm(pose_seed)
        crown = transform_mesh(crown, rot, trans)
        inside = transform_mesh(inside, rot, trans)

    cmap = compute_prosthetic_contact_map(
        crown,
        antagonist_mesh=inside,
        occlusal_contact_band_mm=(0.0, 0.15),
        interproximal_contact_band_mm=(0.0, 0.15),
        penetration_tol_mm=0.0,
    )
    assert cmap.occlusal_solid_containment is True
    assert cmap.min_occlusal_clearance_mm is not None and cmap.min_occlusal_clearance_mm < 0.0
    assert cmap.occlusal_signed_distances_mm is not None
    assert float(np.min(cmap.occlusal_signed_distances_mm)) == pytest.approx(
        math.sqrt(0.05**2 + 0.05**2 + 0.05**2), abs=1e-6
    )
    assert cmap.status == "FAIL"
    assert prosthetic_contact_and_channel_qc(cmap, None)["status"] == "FAIL"


def test_09_p2_4_immutable_vertex_arrays_and_anti_forgery_witnesses() -> None:
    crown = make_box((-1.0, -1.0, -1.0), (1.0, 1.0, 0.0))
    antag = make_box((-0.9, -0.9, -0.5), (0.9, 0.9, 1.0))
    cmap = compute_prosthetic_contact_map(
        crown,
        antagonist_mesh=antag,
        occlusal_contact_band_mm=(0.0, 0.15),
        interproximal_contact_band_mm=(0.0, 0.15),
        penetration_tol_mm=0.0,
    )
    assert cmap.occlusal_signed_distances_mm is not None
    assert cmap.occlusal_unsigned_distances_mm is not None
    assert float(np.min(cmap.occlusal_signed_distances_mm)) == pytest.approx(math.sqrt(0.02), abs=1e-9)
    assert float(np.min(cmap.occlusal_unsigned_distances_mm)) == pytest.approx(math.sqrt(0.02), abs=1e-9)
    assert cmap.min_occlusal_clearance_mm == pytest.approx(-0.5, abs=1e-9)
    assert cmap.occlusal_interior_min_clearance_mm == pytest.approx(-0.5, abs=1e-9)
    assert cmap.occlusal_penetration_area_mm2 == pytest.approx(3.24, abs=1e-9)
    assert cmap.status == "FAIL"
    assert prosthetic_contact_and_channel_qc(cmap, None)["status"] == "FAIL"

    # Forged witness checks in prosthetic_step.py remain fail-closed!
    for forged in (
        dataclasses.replace(cmap, occlusal_status="PASS", status="PASS"),
        dataclasses.replace(cmap, occlusal_interior_min_clearance_mm=0.2),
        dataclasses.replace(cmap, occlusal_solid_containment=True, min_occlusal_clearance_mm=0.05, occlusal_interior_min_clearance_mm=0.05, occlusal_penetration_area_mm2=0.0),
        dataclasses.replace(cmap, occlusal_penetration_area_mm2=0.0, occlusal_solid_containment=False),
    ):
        with pytest.raises(ProstheticStepError):
            prosthetic_contact_and_channel_qc(forged, None)


def test_10_p2_5_pose_invariant_exact_penetration_area_0104() -> None:
    crown = make_box((-1.0, -1.0, -1.0), (1.0, 1.0, 0.0))
    bar = make_box((-2.0, 0.93, -0.3), (2.0, 0.97, 0.3))
    areas = []
    for seed in (None, 0, 2):
        if seed is None:
            cm, bm = crown, bar
        else:
            rot, trans = random_se3_1000mm(seed)
            cm, bm = transform_mesh(crown, rot, trans), transform_mesh(bar, rot, trans)
        cmap = compute_prosthetic_contact_map(
            cm,
            antagonist_mesh=bm,
            occlusal_contact_band_mm=(0.0, 0.15),
            interproximal_contact_band_mm=(0.0, 0.15),
            penetration_tol_mm=0.0,
        )
        assert cmap.occlusal_penetration_area_mm2 == pytest.approx(0.104, abs=1e-9)
        assert cmap.status == "FAIL"
        assert prosthetic_contact_and_channel_qc(cmap, None)["status"] == "FAIL"
        areas.append(cmap.occlusal_penetration_area_mm2)
    assert max(areas) - min(areas) < 1e-9


@pytest.mark.parametrize("pose_seed", [None, 0])
def test_11_p2_6_positive_face_interior_gap_and_in_band_integration(
    pose_seed: int | None,
) -> None:
    crown = make_box((-1.0, -1.0, -1.0), (1.0, 1.0, 0.0))
    antag = make_box((-0.5, -0.5, 0.05), (0.5, 0.5, 1.0))
    if pose_seed is not None:
        rot, trans = random_se3_1000mm(pose_seed)
        crown = transform_mesh(crown, rot, trans)
        antag = transform_mesh(antag, rot, trans)

    cmap = compute_prosthetic_contact_map(
        crown,
        antagonist_mesh=antag,
        occlusal_contact_band_mm=(0.0, 0.15),
        interproximal_contact_band_mm=(0.0, 0.15),
        penetration_tol_mm=0.0,
    )
    assert cmap.min_occlusal_clearance_mm == pytest.approx(0.05, abs=1e-9)
    assert cmap.occlusal_signed_distances_mm is not None
    assert float(np.min(cmap.occlusal_signed_distances_mm)) == pytest.approx(
        math.sqrt(0.5**2 + 0.5**2 + 0.05**2), abs=1e-6
    )
    assert cmap.occlusal_contact_area_mm2 is not None and cmap.occlusal_contact_area_mm2 >= 1.0
    assert cmap.occlusal_penetration_area_mm2 == 0.0
    assert cmap.status == "PASS"
    assert prosthetic_contact_and_channel_qc(cmap, None)["status"] == "PASS"


# =============================================================================
# 6. P1-4, P2-1, P3-2, stub_n1: DICOM/F06 blocking (0 echo) & clean IDs across all 6 modules
# =============================================================================


@pytest.mark.parametrize(
    "bad_id",
    [
        "RequestedProcedureID-Q7",
        "AdmissionID-Q7",
        "00100010",
        "(0040,1001)",
        "00380010",
        "HUvalue850",
        "HUmean600",
        "GVscore400",
    ],
)
def test_12_p1_4_p2_1_dicom_and_hu_value_blocked_zero_echo_all_modules(bad_id: str) -> None:
    # 1. Canonical guard
    with pytest.raises(PhiF06GuardError) as exc_g:
        validate_clean_identifier(bad_id, field_name="test_id")
    assert bad_id not in str(exc_g.value)

    # 2. nav_export TRE
    fid = np.array([[0.0, 0.0, 0.0], [30.0, 0.0, 0.0], [0.0, 30.0, 0.0], [0.0, 0.0, 20.0]])
    with pytest.raises(NavExportError) as exc_nav:
        verify_nav_fiducial_lever_arm_tre(
            fid,
            implant_platform_lps=(5.0, 5.0, 0.0),
            implant_apex_lps=(5.0, 5.0, 10.0),
            fle_rms_mm=0.25,
            max_allowed_apex_tre_mm=1.0,
            min_principal_radius_mm=1.0,
            implant_id=bad_id,
        )
    assert bad_id not in str(exc_nav.value)

    # 3. reslice_measure_step ridge diagnostics
    with pytest.raises(ResliceMeasureError) as exc_res:
        ridge_and_anterior_loop_diagnostics(site_id=bad_id)
    assert bad_id not in str(exc_res.value)

    # 4. multi_implant parallelism
    with pytest.raises(MultiImplantError) as exc_mi:
        ImplantParallelismInput(bad_id, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0)
    assert bad_id not in str(exc_mi.value)

    # 5. real_plan summary (forged report carrying bad_id)
    rep_ok = evaluate_multi_implant_parallelism_and_crestal_spacing(
        [
            ImplantParallelismInput("IMP-45", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0),
            ImplantParallelismInput("IMP-46", (10.0, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0),
        ],
        max_straight_half_angle_deg=8.0,
        max_angled_half_angle_deg=17.0,
        min_inter_implant_edge_mm=3.0,
    )
    object.__setattr__(rep_ok.implants[0], "implant_id", bad_id)
    with pytest.raises(ValueError) as exc_rp:
        multi_implant_parallelism_summary(rep_ok)
    assert bad_id not in str(exc_rp.value)

    # 6. guide_hug tripod
    v_tri, f_tri = _equilateral_tripod()
    with pytest.raises(HuggingError) as exc_gh:
        evaluate_guide_seating_tripod_stability(
            v_tri,
            f_tri,
            insertion_axis_lps=(0.0, 0.0, -1.0),
            sleeve_centers_lps=[[15.0, 8.0, 0.0]],
            min_support_margin_mm=1.0,
            min_support_polygon_area_mm2=10.0,
            min_ap_spread_mm=5.0,
            min_active_contact_area_mm2=10.0,
            sleeve_ids=(bad_id,),
        )
    assert bad_id not in str(exc_gh.value)

    # 7. guide_window_step diagnostics (forged sleeve_id)
    t_mut = _valid_pass_tripod()
    object.__setattr__(t_mut.sleeve_margins[0], "sleeve_id", bad_id)
    with pytest.raises(GuideWindowStepError) as exc_gw:
        guide_seating_stability_diagnostics(tripod_report=t_mut)
    assert bad_id not in str(exc_gw.value)


@pytest.mark.parametrize("clean_id", ["QUAD_1", "ID_1", "CAD_2", "SITE_ID_4", "stub_n1", "IMP-46"])
def test_13_p3_2_and_stub_n1_clean_ids_pass_all_gates(clean_id: str) -> None:
    assert validate_clean_identifier(clean_id, field_name="id") == clean_id
    fid = np.array([[0.0, 0.0, 0.0], [30.0, 0.0, 0.0], [0.0, 30.0, 0.0], [0.0, 0.0, 20.0]])
    tre = verify_nav_fiducial_lever_arm_tre(
        fid,
        implant_platform_lps=(5.0, 5.0, 0.0),
        implant_apex_lps=(5.0, 5.0, 10.0),
        fle_rms_mm=0.25,
        max_allowed_apex_tre_mm=1.0,
        min_principal_radius_mm=1.0,
        implant_id=clean_id,
    )
    assert tre["implant_id"] == clean_id
    assert tre["phi_free"] is True
    diag = ridge_and_anterior_loop_diagnostics(site_id=clean_id)
    assert diag["site_id"] == clean_id
    assert diag["phi_free"] is True


# =============================================================================
# 7. P3-3: Portable ImplantVNLib.logic.* imports in tests/test_v2_102_*.py
# =============================================================================


def test_14_p3_3_test_v2_102_uses_portable_implantvnlib_imports() -> None:
    src = (_REPO_ROOT / "tests" / "test_v2_102_astra_w12w13b2_cross_review_fixes.py").read_text(
        encoding="utf-8"
    )
    assert "from slicer.ImplantVN.ImplantVNLib" not in src
    assert "from ImplantVNLib.logic.guide_window_step import" in src
    assert "from ImplantVNLib.logic.prosthetic_step import" in src
    assert "from ImplantVNLib.logic.real_plan import" in src


# =============================================================================
# 8. AUDIT-V2113 Regression Closures (1 P0 · 2 P1 · 2 P2 · 1 P3)
# =============================================================================


def _make_audit_v2113_repro_a_tall_wall_lateral_window() -> Tuple[np.ndarray, np.ndarray]:
    """Exact AUDIT-V2113 P0-1 Repro A: closed genus-0 solid (v=92, f=180, vol=944.5 mm3).

    Block [-5,5]^2 x [0,10] with pocket [0.8,3.0] x [-1.5,1.5] x [0.5,8.0] opening straight
    out +X through a 3.0 x 1.0 mm lateral window [3.0,5.0] x [-1.5,1.5] x [3.5,4.5], where
    the x=0.8 pocket wall is a single unsubdivided 2-triangle quad spanning z in [0.5, 8.0].
    """
    xs = [-5.0, 0.8, 3.0, 5.0]
    ys = [-5.0, -1.5, 1.5, 5.0]
    zs = [0.0, 0.5, 3.5, 4.5, 8.0, 10.0]
    nx, ny, nz = len(xs) - 1, len(ys) - 1, len(zs) - 1
    occ = np.zeros((nx, ny, nz), dtype=bool)
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                cx = 0.5 * (xs[i] + xs[i + 1])
                cy = 0.5 * (ys[j] + ys[j + 1])
                cz = 0.5 * (zs[k] + zs[k + 1])
                in_pocket = 0.8 < cx < 3.0 and -1.5 < cy < 1.5 and 0.5 < cz < 8.0
                in_window = 3.0 < cx < 5.0 and -1.5 < cy < 1.5 and 3.5 < cz < 4.5
                occ[i, j, k] = not (in_pocket or in_window)

    vmap = {}
    verts = []
    faces = []

    def gv(xv: float, yv: float, zv: float) -> int:
        key = (xv, yv, zv)
        if key not in vmap:
            vmap[key] = len(verts)
            verts.append([xv, yv, zv])
        return vmap[key]

    def add_quad(a: int, b: int, c: int, d: int) -> None:
        faces.append((a, b, c))
        faces.append((a, c, d))

    for i in range(nx + 1):
        for j in range(ny):
            for k in range(nz):
                sa = bool(occ[i - 1, j, k]) if i > 0 else False
                sb = bool(occ[i, j, k]) if i < nx else False
                if i == 1 and j == 1 and k in (1, 2, 3):
                    if k == 1:
                        add_quad(
                            gv(0.8, -1.5, 0.5),
                            gv(0.8, 1.5, 0.5),
                            gv(0.8, 1.5, 8.0),
                            gv(0.8, -1.5, 8.0),
                        )
                    continue
                if sa and not sb:
                    add_quad(
                        gv(xs[i], ys[j], zs[k]),
                        gv(xs[i], ys[j + 1], zs[k]),
                        gv(xs[i], ys[j + 1], zs[k + 1]),
                        gv(xs[i], ys[j], zs[k + 1]),
                    )
                elif sb and not sa:
                    add_quad(
                        gv(xs[i], ys[j], zs[k]),
                        gv(xs[i], ys[j], zs[k + 1]),
                        gv(xs[i], ys[j + 1], zs[k + 1]),
                        gv(xs[i], ys[j + 1], zs[k]),
                    )

    for i in range(nx):
        for j in range(ny + 1):
            for k in range(nz):
                sa = bool(occ[i, j - 1, k]) if j > 0 else False
                sb = bool(occ[i, j, k]) if j < ny else False
                if i == 1 and j in (1, 2) and k in (1, 2, 3):
                    if k == 1:
                        yv = ys[j]
                        p00, p03 = gv(0.8, yv, 0.5), gv(0.8, yv, 8.0)
                        q0 = gv(3.0, yv, 0.5)
                        q1 = gv(3.0, yv, 3.5)
                        q2 = gv(3.0, yv, 4.5)
                        q3 = gv(3.0, yv, 8.0)
                        if j == 1:
                            faces.extend([(p00, q1, q0), (p00, q2, q1), (p00, p03, q2), (p03, q3, q2)])
                        else:
                            faces.extend([(p00, q0, q1), (p00, q1, q2), (p00, q2, p03), (p03, q2, q3)])
                    continue
                if sa and not sb:
                    add_quad(
                        gv(xs[i], ys[j], zs[k]),
                        gv(xs[i], ys[j], zs[k + 1]),
                        gv(xs[i + 1], ys[j], zs[k + 1]),
                        gv(xs[i + 1], ys[j], zs[k]),
                    )
                elif sb and not sa:
                    add_quad(
                        gv(xs[i], ys[j], zs[k]),
                        gv(xs[i + 1], ys[j], zs[k]),
                        gv(xs[i + 1], ys[j], zs[k + 1]),
                        gv(xs[i], ys[j], zs[k + 1]),
                    )

    for i in range(nx):
        for j in range(ny):
            for k in range(nz + 1):
                sa = bool(occ[i, j, k - 1]) if k > 0 else False
                sb = bool(occ[i, j, k]) if k < nz else False
                if sa and not sb:
                    add_quad(
                        gv(xs[i], ys[j], zs[k]),
                        gv(xs[i + 1], ys[j], zs[k]),
                        gv(xs[i + 1], ys[j + 1], zs[k]),
                        gv(xs[i], ys[j + 1], zs[k]),
                    )
                elif sb and not sa:
                    add_quad(
                        gv(xs[i], ys[j], zs[k]),
                        gv(xs[i], ys[j + 1], zs[k]),
                        gv(xs[i + 1], ys[j + 1], zs[k]),
                        gv(xs[i + 1], ys[j], zs[k]),
                    )

    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def _make_audit_v2113_repro_b_zbent_lateral_slot(
    *, z_port_lo: float = 1.0, z_port_hi: float = 2.5, with_cervical_socket: bool = False
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact AUDIT-V2113 P0-1 Repro B: 3D Z-bent L-shaped lateral slot (v=98, f=192, vol=950.2 mm3)."""
    xs = sorted({-5.0, -3.5, -1.5, 0.8, 2.0, 3.0, 5.0} if with_cervical_socket else {-5.0, 0.8, 2.0, 3.0, 5.0})
    ys = [-5.0, -1.5, 1.5, 5.0]
    zs = sorted({0.0, z_port_lo, z_port_hi, 6.0, 8.0, 10.0} if with_cervical_socket else {0.0, z_port_lo, z_port_hi, 8.0, 10.0})
    nx, ny, nz = len(xs) - 1, len(ys) - 1, len(zs) - 1
    occ = np.zeros((nx, ny, nz), dtype=bool)
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                cx = 0.5 * (xs[i] + xs[i + 1])
                cy = 0.5 * (ys[j] + ys[j + 1])
                cz = 0.5 * (zs[k] + zs[k + 1])
                in_port = 2.0 < cx < 5.0 and -1.5 < cy < 1.5 and z_port_lo < cz < z_port_hi
                in_chimney = 0.8 < cx < 3.0 and -1.5 < cy < 1.5 and z_port_hi < cz < 8.0
                in_sock = with_cervical_socket and (-3.5 < cx < -1.5 and -1.5 < cy < 1.5 and 0.0 < cz < 6.0)
                occ[i, j, k] = not (in_port or in_chimney or in_sock)

    vmap = {}
    verts = []
    faces = []

    def gv(xv: float, yv: float, zv: float) -> int:
        key = (xv, yv, zv)
        if key not in vmap:
            vmap[key] = len(verts)
            verts.append([xv, yv, zv])
        return vmap[key]

    def add_quad(a: int, b: int, c: int, d: int) -> None:
        faces.append((a, b, c))
        faces.append((a, c, d))

    for i in range(nx + 1):
        for j in range(ny):
            for k in range(nz):
                sa = bool(occ[i - 1, j, k]) if i > 0 else False
                sb = bool(occ[i, j, k]) if i < nx else False
                if sa and not sb:
                    add_quad(
                        gv(xs[i], ys[j], zs[k]),
                        gv(xs[i], ys[j + 1], zs[k]),
                        gv(xs[i], ys[j + 1], zs[k + 1]),
                        gv(xs[i], ys[j], zs[k + 1]),
                    )
                elif sb and not sa:
                    add_quad(
                        gv(xs[i], ys[j], zs[k]),
                        gv(xs[i], ys[j], zs[k + 1]),
                        gv(xs[i], ys[j + 1], zs[k + 1]),
                        gv(xs[i], ys[j + 1], zs[k]),
                    )
    for i in range(nx):
        for j in range(ny + 1):
            for k in range(nz):
                sa = bool(occ[i, j - 1, k]) if j > 0 else False
                sb = bool(occ[i, j, k]) if j < ny else False
                if sa and not sb:
                    add_quad(
                        gv(xs[i], ys[j], zs[k]),
                        gv(xs[i], ys[j], zs[k + 1]),
                        gv(xs[i + 1], ys[j], zs[k + 1]),
                        gv(xs[i + 1], ys[j], zs[k]),
                    )
                elif sb and not sa:
                    add_quad(
                        gv(xs[i], ys[j], zs[k]),
                        gv(xs[i + 1], ys[j], zs[k]),
                        gv(xs[i + 1], ys[j], zs[k + 1]),
                        gv(xs[i], ys[j], zs[k + 1]),
                    )
    for i in range(nx):
        for j in range(ny):
            for k in range(nz + 1):
                sa = bool(occ[i, j, k - 1]) if k > 0 else False
                sb = bool(occ[i, j, k]) if k < nz else False
                if sa and not sb:
                    add_quad(
                        gv(xs[i], ys[j], zs[k]),
                        gv(xs[i + 1], ys[j], zs[k]),
                        gv(xs[i + 1], ys[j + 1], zs[k]),
                        gv(xs[i], ys[j + 1], zs[k]),
                    )
                elif sb and not sa:
                    add_quad(
                        gv(xs[i], ys[j], zs[k]),
                        gv(xs[i], ys[j + 1], zs[k]),
                        gv(xs[i + 1], ys[j + 1], zs[k]),
                        gv(xs[i + 1], ys[j], zs[k]),
                    )
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


@pytest.mark.parametrize("pose_seed", [None, 0, 2])
def test_15_audit_v2113_p0_1_repro_a_and_repro_b_lateral_window_and_3d_zbent_slot_fail(
    pose_seed: int | None,
) -> None:
    from ivn.mesh_ops import mesh_topology_report

    va, fa = _make_audit_v2113_repro_a_tall_wall_lateral_window()
    rep_a = mesh_topology_report(va, fa)
    assert va.shape == (92, 3) and fa.shape == (180, 3)
    assert rep_a.is_closed_manifold and rep_a.euler_characteristic == 2
    assert rep_a.signed_volume == pytest.approx(944.5, abs=1e-9)

    vb, fb = _make_audit_v2113_repro_b_zbent_lateral_slot()
    rep_b = mesh_topology_report(vb, fb)
    assert vb.shape == (98, 3) and fb.shape == (192, 3)
    assert rep_b.is_closed_manifold and rep_b.euler_characteristic == 2
    assert rep_b.signed_volume == pytest.approx(950.2, abs=1e-9)

    # Also verify hybrid crown having BOTH a true cervical socket AND a 3D Z-bent lateral slot,
    # plus a basal Z-bent lateral slot entering flush at z=0.0.
    vc, fc = _make_audit_v2113_repro_b_zbent_lateral_slot(with_cervical_socket=True)
    vd, fd = _make_audit_v2113_repro_b_zbent_lateral_slot(z_port_lo=0.0, z_port_hi=1.0)

    for v0, f0 in ((va, fa), (vb, fb), (vc, fc), (vd, fd)):
        if pose_seed is None:
            vm, plat, ax = v0, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)
        else:
            rot, trans = random_se3_1000mm(pose_seed)
            vm = transform_mesh((v0, f0), rot, trans)[0]
            plat = tuple(trans.tolist())
            ax = tuple((rot @ np.array([0.0, 0.0, 1.0], dtype=np.float64)).tolist())

        qc = evaluate_screw_channel_emergence(
            (vm, f0),
            implant_platform_lps=plat,
            implant_axis_lps=ax,
            crown_occlusal_axis_lps=ax,
            channel_radius_mm=1.0,
            max_angulation_deg=20.0,
            min_wall_thickness_mm=0.5,
        )
        assert qc.outer_radial_clearance_mm == pytest.approx(0.8, abs=1e-7)
        assert qc.min_wall_thickness_mm == pytest.approx(-0.2, abs=1e-7)
        assert qc.lateral_wall_perforation is True
        assert qc.status == "FAIL"
        assert prosthetic_contact_and_channel_qc(None, qc)["status"] == "FAIL"


@pytest.mark.parametrize("pose_seed", [None, 0, 2])
def test_16_audit_v2113_p1_1_open_antagonist_buried_inside_closed_crown_fails(
    pose_seed: int | None,
) -> None:
    crown = make_box((-1.0, -1.0, -1.0), (1.0, 1.0, 0.0))
    bv, bf = make_box((-0.95, -0.95, -0.6), (0.95, 0.95, -0.05))
    b_open = (bv, bf[:-2])
    if pose_seed is not None:
        rot, trans = random_se3_1000mm(pose_seed)
        crown = transform_mesh(crown, rot, trans)
        b_open = transform_mesh(b_open, rot, trans)

    # tol=0.0 and tol=0.2 (< 0.40 mm proven interior depth): solid_containment=True, FAIL.
    for tol in (0.0, 0.2):
        cmap = compute_prosthetic_contact_map(
            crown,
            antagonist_mesh=b_open,
            occlusal_contact_band_mm=(0.0, 0.15),
            interproximal_contact_band_mm=(0.0, 0.15),
            penetration_tol_mm=tol,
        )
        assert cmap.occlusal_solid_containment is True
        assert cmap.min_occlusal_clearance_mm == pytest.approx(-0.4, abs=1e-6)
        assert cmap.occlusal_interior_min_clearance_mm == pytest.approx(-0.4, abs=1e-6)
        assert cmap.occlusal_status == "FAIL"
        assert cmap.status == "FAIL"
        assert prosthetic_contact_and_channel_qc(cmap, None)["status"] == "FAIL"

    # tol=0.5 (> 0.40 mm shell depth on open mesh): unenclosed depth unbounded -> UNKNOWN.
    cmap_unk = compute_prosthetic_contact_map(
        crown,
        antagonist_mesh=b_open,
        occlusal_contact_band_mm=(0.0, 0.15),
        interproximal_contact_band_mm=(0.0, 0.15),
        penetration_tol_mm=0.5,
    )
    assert cmap_unk.occlusal_status == "UNKNOWN"
    assert cmap_unk.status == "UNKNOWN"
    assert prosthetic_contact_and_channel_qc(cmap_unk, None)["status"] == "UNKNOWN"


@pytest.mark.parametrize(
    "spaced_tag",
    [
        "(0010, 0010)",
        "(0040, 1001)",
        "(0038, 0010)",
        "0010, 0020",
        "0040, 1001",
        "0010  0010",
        "(0010 , 0020)",
    ],
)
def test_17_audit_v2113_p1_2_spaced_dicom_ps315_tags_blocked_zero_echo_all_gates(
    spaced_tag: str,
) -> None:
    with pytest.raises(PhiF06GuardError) as exc_g:
        validate_clean_identifier(spaced_tag, field_name="test_id")
    assert spaced_tag not in str(exc_g.value)
    assert "0010" not in str(exc_g.value) and "1001" not in str(exc_g.value)

    fid = np.array([[0.0, 0.0, 0.0], [30.0, 0.0, 0.0], [0.0, 30.0, 0.0], [0.0, 0.0, 20.0]])
    with pytest.raises(NavExportError) as exc_nav:
        verify_nav_fiducial_lever_arm_tre(
            fid,
            implant_platform_lps=(5.0, 5.0, 0.0),
            implant_apex_lps=(5.0, 5.0, 10.0),
            fle_rms_mm=0.25,
            max_allowed_apex_tre_mm=1.0,
            min_principal_radius_mm=1.0,
            implant_id=spaced_tag,
        )
    assert spaced_tag not in str(exc_nav.value)

    with pytest.raises(ResliceMeasureError) as exc_res:
        ridge_and_anterior_loop_diagnostics(site_id=spaced_tag)
    assert spaced_tag not in str(exc_res.value)

    with pytest.raises(MultiImplantError) as exc_mi:
        ImplantParallelismInput(spaced_tag, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0)
    assert spaced_tag not in str(exc_mi.value)

    rep_ok = evaluate_multi_implant_parallelism_and_crestal_spacing(
        [
            ImplantParallelismInput("IMP-45", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0),
            ImplantParallelismInput("IMP-46", (10.0, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0),
        ],
        max_straight_half_angle_deg=8.0,
        max_angled_half_angle_deg=17.0,
        min_inter_implant_edge_mm=3.0,
    )
    object.__setattr__(rep_ok.implants[0], "implant_id", spaced_tag)
    with pytest.raises(ValueError) as exc_rp:
        multi_implant_parallelism_summary(rep_ok)
    assert spaced_tag not in str(exc_rp.value)

    v_tri, f_tri = _equilateral_tripod()
    with pytest.raises(HuggingError) as exc_gh:
        evaluate_guide_seating_tripod_stability(
            v_tri,
            f_tri,
            insertion_axis_lps=(0.0, 0.0, -1.0),
            sleeve_centers_lps=[[15.0, 8.0, 0.0]],
            min_support_margin_mm=1.0,
            min_support_polygon_area_mm2=10.0,
            min_ap_spread_mm=5.0,
            min_active_contact_area_mm2=10.0,
            sleeve_ids=(spaced_tag,),
        )
    assert spaced_tag not in str(exc_gh.value)

    t_mut = _valid_pass_tripod()
    object.__setattr__(t_mut.sleeve_margins[0], "sleeve_id", spaced_tag)
    with pytest.raises(GuideWindowStepError) as exc_gw:
        guide_seating_stability_diagnostics(tripod_report=t_mut)
    assert spaced_tag not in str(exc_gw.value)

    # 64-hex SHA256 digest containing "00100010" substring remains boundary-safe and accepted.
    sha64 = "a" * 8 + "00100010" + "f" * 48
    assert validate_clean_identifier(sha64, field_name="sha256") == sha64


@pytest.mark.parametrize("asymmetry", [0.65, 0.75, 0.85])
@pytest.mark.parametrize("kink_deg", [105.0, 120.0, 135.0])
def test_18_audit_v2113_p2_1_steep_reentrant_v_bevel_neg_h_signed_fails(
    asymmetry: float, kink_deg: float
) -> None:
    v_sc, f_sc = _make_stepped_360_collar_v_bevel_scanbody(
        asymmetry=asymmetry, kink_deg=kink_deg
    )
    for seed in (None, 0, 30):
        vm = v_sc if seed is None else transform_mesh((v_sc, f_sc), *random_se3_1000mm(seed))[0]
        qc = evaluate_scanbody_mesh_geometry_qc(
            vm,
            f_sc,
            expected_post_radius_mm=3.0,
            radius_tol_mm=0.10,
            min_post_height_mm=6.0,
            min_flat_facet_area_mm2=4.0,
            flat_planarity_tol_mm=0.02,
        )
        assert qc.status == "FAIL", f"Leaked steep V-bevel asym={asymmetry}, kink={kink_deg}, seed={seed}"


def test_19_audit_v2113_p2_2_symmetric_rbh_vs_dome_contradiction_rejected() -> None:
    vol, roi = _make_synthetic_sinus_case()
    seg = segment_sinus_roi(vol, roi, bone_threshold=500.0, air_threshold=-500.0)
    origin = (0.0, 0.0, 0.0)
    axis_z = (0.0, 0.0, 1.0)
    cert_rbh = ResidualBoneHeightResult(
        6.0, 5.0, 1.0, 0.5, origin, (0.0, 0.0, 6.0), origin, axis_z,
        provenance={"rbh_status": "CERTIFIED", "rbh_lower_bound_certified": True},
        rbh_lower_bound_mm=5.0,
        rbh_lower_bound_after_budget_mm=4.0,
    )
    for dome_disp in (12.0, 6.0):
        unk_dome = SinusLiftDomeResult(
            analytic_volume_mm3=10.0, planned_volume_mm3=10.0, planned_volume_cm3=0.01,
            discretization_uncertainty_mm3=0.1, elevation_height_mm=4.0, lift_radius_mm=3.5,
            error_budget_mm=0.5, approach="crestal",
            rbh_lower_bound_mm=None, rbh_after_budget_mm=None, rbh_display_mm=dome_disp,
            rbh_status="UNKNOWN", graft_mask=seg.bone_mask,
        )
        with pytest.raises(SinusError):
            sinus_readiness_metrics(vol, segmentation=seg, rbh_result=cert_rbh, dome_result=unk_dome)


def test_20_audit_v2113_p3_1_clean_vietnamese_colon_accepted_drive_letter_blocked() -> None:
    for vn_label in ("Hàm dưới: răng 46", "Hàm trên: vùng 16", "Ghi chú: ca 36"):
        assert validate_clean_identifier(vn_label, field_name="site_id") == vn_label
        diag = ridge_and_anterior_loop_diagnostics(site_id=vn_label)
        assert diag["site_id"] == vn_label
        assert diag["phi_free"] is True

    for drive_probe in ("C" + ":", "D" + ":data", "dir=" + "C" + ":"):
        with pytest.raises(PhiF06GuardError):
            validate_clean_identifier(drive_probe, field_name="site_id")
        with pytest.raises(ResliceMeasureError) as exc_rm:
            ridge_and_anterior_loop_diagnostics(site_id=drive_probe)
        assert drive_probe not in str(exc_rm.value)


# =============================================================================
# 9. AUDIT-V2113R Regression Closures (2 P1 · 3 P2 · 1 P3)
# =============================================================================


def _make_closed_pointed_cusp_cone(
    *, radius: float = 0.5, z_base: float = 0.5, z_apex: float = -0.35, sides: int = 16
) -> Tuple[np.ndarray, np.ndarray]:
    ang = np.linspace(0.0, 2.0 * math.pi, sides, endpoint=False)
    ring = np.column_stack([radius * np.cos(ang), radius * np.sin(ang), np.full(sides, z_base)])
    v = np.vstack([ring, [[0.0, 0.0, z_base], [0.0, 0.0, z_apex]]])
    ib, ia = sides, sides + 1
    faces = []
    for k in range(sides):
        kn = (k + 1) % sides
        faces.append((ib, k, kn))
        faces.append((ia, kn, k))
    return v, np.asarray(faces, dtype=np.int64)


def _make_chamfered_stepped_collar_v_bevel_scanbody(
    *,
    asymmetry: float = 0.75,
    kink_deg: float = 45.0,
    chamfer_width_mm: float = 0.01,
    fillet_segs: int = 1,
    r_post: float = 3.0,
    r_collar: float = 2.2,
    h_collar: float = 3.0,
    h_post: float = 9.0,
    x_cut: float = 2.35,
    n_seg: int = 72,
) -> Tuple[np.ndarray, np.ndarray]:
    """Watertight genus-0 stepped-collar V-bevel scanbody with chamfer/micro-fillet along the apex."""
    half_ang = math.acos(x_cut / r_post)
    y_max = r_post * math.sin(half_ang)
    arc_thetas = np.linspace(half_ang, 2.0 * math.pi - half_ang, n_seg, endpoint=True)
    post_ring = [(r_post * math.cos(th), r_post * math.sin(th)) for th in arc_thetas]

    y_apex = asymmetry * y_max
    tan_half = math.tan(math.radians(kink_deg / 2.0))
    x_apex = x_cut - (y_max - abs(y_apex)) * tan_half
    p_lo = np.array([x_cut, -y_max], dtype=np.float64)
    p_hi = np.array([x_cut, y_max], dtype=np.float64)
    p_ap = np.array([x_apex, y_apex], dtype=np.float64)
    u1 = (p_lo - p_ap) / float(np.linalg.norm(p_lo - p_ap))
    u2 = (p_hi - p_ap) / float(np.linalg.norm(p_hi - p_ap))
    c1 = p_ap + chamfer_width_mm * u1
    c2 = p_ap + chamfer_width_mm * u2

    n_sub = 8
    for k in range(1, n_sub):
        pt = p_lo + (k / n_sub) * (c1 - p_lo)
        post_ring.append((float(pt[0]), float(pt[1])))
    post_ring.append((float(c1[0]), float(c1[1])))
    for s in range(1, fillet_segs):
        t = s / fillet_segs
        pt = (1.0 - t) ** 2 * c1 + 2.0 * (1.0 - t) * t * p_ap + t ** 2 * c2
        post_ring.append((float(pt[0]), float(pt[1])))
    post_ring.append((float(c2[0]), float(c2[1])))
    for k in range(1, n_sub):
        pt = c2 + (k / n_sub) * (p_hi - c2)
        post_ring.append((float(pt[0]), float(pt[1])))

    post_xy = np.asarray(post_ring, dtype=np.float64)
    ring_ang = np.arctan2(post_xy[:, 1], post_xy[:, 0])
    collar_xy = np.column_stack((r_collar * np.cos(ring_ang), r_collar * np.sin(ring_ang)))
    m = len(post_xy)
    rings = [
        (collar_xy, 0.0),
        (collar_xy, 0.5 * h_collar),
        (collar_xy, h_collar),
        (0.5 * (collar_xy + post_xy), h_collar + 0.35),
    ]
    for z_val in np.linspace(h_collar + 0.7, h_collar + h_post, 8, dtype=np.float64):
        rings.append((post_xy, float(z_val)))

    verts = np.vstack([np.column_stack((xy, np.full(m, zv, dtype=np.float64))) for xy, zv in rings])
    bot_c, top_c = len(verts), len(verts) + 1
    verts = np.vstack((verts, [[0.0, 0.0, 0.0], [0.0, 0.0, h_collar + h_post]]))
    faces = []
    for ri in range(len(rings) - 1):
        b0, b1 = ri * m, (ri + 1) * m
        for j in range(m):
            jn = (j + 1) % m
            faces.append((b0 + j, b0 + jn, b1 + jn))
            faces.append((b0 + j, b1 + jn, b1 + j))
    tb = (len(rings) - 1) * m
    for j in range(m):
        jn = (j + 1) % m
        faces.append((bot_c, jn, j))
        faces.append((top_c, tb + j, tb + jn))
    return verts, np.asarray(faces, dtype=np.int64)


@pytest.mark.parametrize("pose_seed", [None, 0, 2])
def test_21_audit_v2113r_p1_1_angulated_hollow_and_scalloped_crowns_pass(
    pose_seed: int | None,
) -> None:
    from ivn.mesh_ops import mesh_topology_report

    hb = make_hollow_box(outer_half_xy=4.0, inner_half_xy=2.5, z0=0.0, z_cavity_top=6.0, z_outer_top=8.0)
    hc = make_hollow_cylinder(r_outer=4.0, r_inner=2.5, z0=0.0, z_cavity_top=6.0, z_outer_top=8.0, sides=64)

    # Scalloped 0.5 mm CEJ margin on hollow_box (manifold=True, euler=2).
    v_sc, f_sc = hb[0].copy(), hb[1].copy()
    v_sc[(v_sc[:, 2] <= 1e-9) & (v_sc[:, 1] > 0.0), 2] += 0.5
    rep_sc = mesh_topology_report(v_sc, f_sc)
    assert rep_sc.is_closed_manifold and rep_sc.euler_characteristic == 2

    # Smooth sinusoidal scalloped CEJ margin on hollow_cylinder.
    v_hcs, f_hcs = hc[0].copy(), hc[1].copy()
    bot_m = v_hcs[:, 2] <= 1e-9
    ang_b = np.arctan2(v_hcs[bot_m, 1], v_hcs[bot_m, 0])
    v_hcs[bot_m, 2] += 0.25 * (1.0 - np.cos(2.0 * ang_b))

    rot, trans = (None, None) if pose_seed is None else random_se3_1000mm(pose_seed)

    def _eval_case(mesh0: Tuple[np.ndarray, np.ndarray], deg: float):
        rad = math.radians(deg)
        u_imp0 = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        u_occ0 = np.array([math.sin(rad), 0.0, math.cos(rad)], dtype=np.float64)
        if rot is None or trans is None:
            m_use, plat, u_imp, u_occ = mesh0, (0.0, 0.0, 0.0), tuple(u_imp0.tolist()), tuple(u_occ0.tolist())
        else:
            m_use = transform_mesh(mesh0, rot, trans)
            plat = tuple(trans.tolist())
            u_imp = tuple((rot @ u_imp0).tolist())
            u_occ = tuple((rot @ u_occ0).tolist())
        return evaluate_screw_channel_emergence(
            m_use,
            implant_platform_lps=plat,
            implant_axis_lps=u_imp,
            crown_occlusal_axis_lps=u_occ,
            channel_radius_mm=1.0,
            max_angulation_deg=20.0,
            min_wall_thickness_mm=1.0,
        )

    for deg in (0.0, 0.0001, 0.01, 1.0, 5.0):
        qc_b = _eval_case(hb, deg)
        assert qc_b.status == "PASS" and not qc_b.lateral_wall_perforation
        assert qc_b.outer_radial_clearance_mm == pytest.approx(4.0, abs=1e-6)
        assert qc_b.min_wall_thickness_mm == pytest.approx(1.5, abs=1e-6)
        assert prosthetic_contact_and_channel_qc(None, qc_b)["status"] == "PASS"

    for deg in (0.0, 0.001, 5.0):
        qc_c = _eval_case(hc, deg)
        assert qc_c.status == "PASS" and not qc_c.lateral_wall_perforation
        assert qc_c.outer_radial_clearance_mm == pytest.approx(4.0 * math.cos(math.pi / 64.0), abs=1e-5)

    for deg in (0.0, 5.0):
        qc_sc = _eval_case((v_sc, f_sc), deg)
        assert qc_sc.status == "PASS" and not qc_sc.lateral_wall_perforation
        assert qc_sc.outer_radial_clearance_mm == pytest.approx(4.0, abs=1e-6)
        assert qc_sc.min_wall_thickness_mm == pytest.approx(1.5, abs=1e-6)

    qc_hcs = _eval_case((v_hcs, f_hcs), 5.0)
    assert qc_hcs.status == "PASS" and not qc_hcs.lateral_wall_perforation


@pytest.mark.parametrize("pose_seed", [None, 0, 2])
def test_22_audit_v2113r_p1_1_angulated_real_tibase_and_angulated_p0_controls(
    pose_seed: int | None,
) -> None:
    crown_cyl = make_cylinder(radius=5.0, z0=0.0, z1=10.0, sides=48)
    tibase_cyl = make_cylinder(radius=1.8, z0=0.0, z1=4.5, sides=32)
    rot, trans = (None, None) if pose_seed is None else random_se3_1000mm(pose_seed)
    origin = (0.0, 0.0, 0.0)
    axis = (0.0, 0.0, 1.0)
    plat = origin if trans is None else tuple(trans.tolist())
    u_imp = axis if rot is None else tuple((rot @ axis).tolist())
    angles = (0.0, 0.5, 1.0, 5.0)
    fixtures = [(0.4, 2.2, angles), (0.7, 2.2, angles)]
    if pose_seed in (None, 0):
        fixtures.append((0.4, 1.25, (5.0,)))

    for spacing, thickness, degrees in fixtures:
        params = dataclasses.replace(
            load_crown_tibase_params(
                gap_mm=0.1, min_thickness_mm=thickness, chimney_reach="tibase_top", screw_channel_enabled=False
            ),
            spacing_mm=spacing,
        )
        result = build_crown_on_tibase(
            *crown_cyl, *tibase_cyl, axis_lps=axis, axis_origin_lps=origin, params=params
        )
        mesh = result if rot is None else transform_mesh((result.vertices_lps, result.faces), rot, trans)
        # FlyingEdges leaves a one-cell diagonal between the clipped
        # inner rim and outer wall on the coarse grid. It must fail 1 mm.
        thin_rim = spacing == 0.7 and result.iso_method == "flying_edges"
        expected_status = "FAIL" if thin_rim else "PASS"
        baseline = None
        for deg in degrees:
            rad = math.radians(deg)
            occ = (math.sin(rad), 0.0, math.cos(rad))
            qc = evaluate_screw_channel_emergence(
                mesh,
                implant_platform_lps=plat,
                implant_axis_lps=u_imp,
                crown_occlusal_axis_lps=occ if rot is None else tuple((rot @ occ).tolist()),
                channel_radius_mm=1.0,
                max_angulation_deg=20.0,
                min_wall_thickness_mm=1.0,
            )
            assert qc.angulation_ok and not qc.lateral_wall_perforation
            assert qc.outer_radial_clearance_mm > (4.0 if spacing == 0.4 else 3.5)
            if thin_rim:
                assert qc.min_wall_thickness_mm == pytest.approx(math.sqrt(2) * spacing, abs=1e-6)
            elif spacing == 0.4:
                assert qc.min_wall_thickness_mm >= 2.0 - 1e-6
            else:
                assert qc.min_wall_thickness_mm > 1.0
            assert qc.wall_thickness_ok == (not thin_rim)
            assert qc.status == expected_status
            assert prosthetic_contact_and_channel_qc(None, qc)["status"] == expected_status
            measurements = (qc.outer_radial_clearance_mm, qc.min_wall_thickness_mm)
            if baseline is None:
                baseline = measurements
            else:
                assert measurements == pytest.approx(baseline, abs=1e-6)

    # Angulated P0-1 negative controls MUST still fail closed!
    if pose_seed is None:
        rad3 = math.radians(3.0)
        for bad_m in (
            _make_audit_v2113_repro_a_tall_wall_lateral_window(),
            _make_audit_v2113_repro_b_zbent_lateral_slot(),
            _make_audit_v2113_repro_b_zbent_lateral_slot(z_port_lo=0.02, z_port_hi=0.07),
            _make_audit_v2113_repro_b_zbent_lateral_slot(z_port_lo=0.0, z_port_hi=0.08),
        ):
            qc_bad = evaluate_screw_channel_emergence(
                bad_m,
                implant_platform_lps=(0.0, 0.0, 0.0),
                implant_axis_lps=(0.0, 0.0, 1.0),
                crown_occlusal_axis_lps=(math.sin(rad3), 0.0, math.cos(rad3)),
                channel_radius_mm=1.0,
                max_angulation_deg=20.0,
                min_wall_thickness_mm=0.5,
            )
            assert qc_bad.status == "FAIL" and qc_bad.lateral_wall_perforation is True
            assert qc_bad.outer_radial_clearance_mm == pytest.approx(0.8, abs=1e-6)


@pytest.mark.parametrize("pose_seed", [None, 0, 2])
def test_23_audit_v2113r_p1_2_closed_pointed_cusp_and_narrow_rod_no_crash(
    pose_seed: int | None,
) -> None:
    from ivn.mesh_ops import mesh_topology_report

    crown = make_box((-5.0, -5.0, -8.0), (5.0, 5.0, 0.0))
    cusp = _make_closed_pointed_cusp_cone(radius=0.5, z_base=0.5, z_apex=-0.35, sides=16)
    rep_cusp = mesh_topology_report(*cusp)
    assert rep_cusp.is_closed_manifold and rep_cusp.signed_volume > 0.2
    rod = make_box((-0.05, -0.05, -0.45), (0.05, 0.05, 0.5))

    rot, trans = (None, None) if pose_seed is None else random_se3_1000mm(pose_seed)
    cm_use = crown if rot is None or trans is None else transform_mesh(crown, rot, trans)

    for ant, exp_clr in ((cusp, -0.35), (rod, -0.45)):
        am_use = ant if rot is None or trans is None else transform_mesh(ant, rot, trans)
        cmap = compute_prosthetic_contact_map(
            cm_use,
            antagonist_mesh=am_use,
            occlusal_contact_band_mm=(0.0, 0.15),
            interproximal_contact_band_mm=(0.0, 0.15),
            penetration_tol_mm=0.20,
        )
        assert cmap.status == "FAIL" and cmap.occlusal_status == "FAIL"
        assert cmap.min_occlusal_clearance_mm == pytest.approx(exp_clr, abs=1e-6)
        assert cmap.occlusal_interior_min_clearance_mm == pytest.approx(exp_clr, abs=1e-6)
        assert cmap.occlusal_penetration_area_mm2 is not None and cmap.occlusal_penetration_area_mm2 > 0.0
        assert prosthetic_contact_and_channel_qc(cmap, None)["status"] == "FAIL"

        # Anti-forgery contract in prosthetic_step.py remains intact!
        forged_zero = dataclasses.replace(cmap, occlusal_penetration_area_mm2=0.0, occlusal_solid_containment=False)
        with pytest.raises(ProstheticStepError):
            prosthetic_contact_and_channel_qc(forged_zero, None)


@pytest.mark.parametrize("chamfer_width_mm", [0.005, 0.010, 0.015])
@pytest.mark.parametrize("kink_deg", [30.0, 45.0, 60.0])
def test_24_audit_v2113r_p2_1_chamfered_and_filleted_stepped_v_bevel_fails(
    chamfer_width_mm: float, kink_deg: float
) -> None:
    from ivn.mesh_ops import mesh_topology_report

    for fillet_segs in (1, 3, 5, 7, 8):
        v_ch, f_ch = _make_chamfered_stepped_collar_v_bevel_scanbody(
            asymmetry=0.75, kink_deg=kink_deg, chamfer_width_mm=chamfer_width_mm, fillet_segs=fillet_segs
        )
        rep = mesh_topology_report(v_ch, f_ch)
        assert rep.is_closed_manifold and rep.euler_characteristic == 2
        for seed in (None, 0, 2):
            vm = v_ch if seed is None else transform_mesh((v_ch, f_ch), *random_se3_1000mm(seed))[0]
            qc = evaluate_scanbody_mesh_geometry_qc(
                vm,
                f_ch,
                expected_post_radius_mm=3.0,
                radius_tol_mm=0.10,
                min_post_height_mm=6.0,
                min_flat_facet_area_mm2=4.0,
                flat_planarity_tol_mm=0.02,
            )
            assert qc.status == "FAIL", (
                f"Chamfered V-bevel leaked fw={chamfer_width_mm}, kink={kink_deg}, segs={fillet_segs}, seed={seed}"
            )


@pytest.mark.parametrize("pose_seed", [None, 0, 2])
def test_25_audit_v2113r_p2_2_multicomponent_inverted_and_internal_void_rejected(
    pose_seed: int | None,
) -> None:
    v_main, f_main = make_box((-5.0, -5.0, 0.0), (5.0, 5.0, 10.0))
    rot, trans = (None, None) if pose_seed is None else random_se3_1000mm(pose_seed)

    def _pose(v_in: np.ndarray, f_in: np.ndarray):
        if rot is None or trans is None:
            return (v_in, f_in), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)
        return (
            transform_mesh((v_in, f_in), rot, trans),
            tuple(trans.tolist()),
            tuple((rot @ np.array([0.0, 0.0, 1.0], dtype=np.float64)).tolist()),
        )

    # 1. External unenclosed inverted box (aggregate vol = +996 > 0) -> MUST raise CrownAxisError.
    v_ext, f_ext = make_box((10.0, -1.0, 0.0), (12.0, 1.0, 2.0))
    m_ext, plat, ax = _pose(np.vstack([v_main, v_ext]), np.vstack([f_main, f_ext[:, [0, 2, 1]] + len(v_main)]))
    with pytest.raises(CrownAxisError):
        evaluate_screw_channel_emergence(
            m_ext, implant_platform_lps=plat, implant_axis_lps=ax, crown_occlusal_axis_lps=ax,
            channel_radius_mm=1.0, max_angulation_deg=20.0, min_wall_thickness_mm=0.5,
        )

    # 2. Internal z=0-touching inverted void (not strictly enclosed) -> MUST raise CrownAxisError.
    v_v0, f_v0 = make_box((0.8, -1.5, 0.0), (3.0, 1.5, 8.0))
    m_v0, plat, ax = _pose(np.vstack([v_main, v_v0]), np.vstack([f_main, f_v0[:, [0, 2, 1]] + len(v_main)]))
    with pytest.raises(CrownAxisError):
        evaluate_screw_channel_emergence(
            m_v0, implant_platform_lps=plat, implant_axis_lps=ax, crown_occlusal_axis_lps=ax,
            channel_radius_mm=1.0, max_angulation_deg=20.0, min_wall_thickness_mm=0.5,
        )

    # The box straddles r=5 despite fitting the outer AABB. Its first
    # vertex lies inside in one ordering and outside in the other.
    v_cyl, f_cyl = make_cylinder(5.0, 0.0, 10.0, 64)
    v_box, f_box = make_box((3.0, 3.0, 1.0), (4.5, 4.5, 3.0))
    inward = f_box[:, [0, 2, 1]]
    for vb, fb in ((v_box, inward), (v_box[::-1], len(v_box) - 1 - inward)):
        mesh, plat, ax = _pose(np.vstack([v_cyl, vb]), np.vstack([f_cyl, fb + len(v_cyl)]))
        with pytest.raises(CrownAxisError, match="intersecting shell"):
            evaluate_screw_channel_emergence(
                mesh, implant_platform_lps=plat, implant_axis_lps=ax, crown_occlusal_axis_lps=ax,
                channel_radius_mm=1.0, max_angulation_deg=20.0, min_wall_thickness_mm=0.5,
            )

    # 3. Strictly enclosed sealed internal void -> NOT absorbed into inner_wall_ids -> FAIL perforation.
    v_vi, f_vi = make_box((0.8, -1.5, 1.0), (3.0, 1.5, 8.0))
    m_vi, plat, ax = _pose(np.vstack([v_main, v_vi]), np.vstack([f_main, f_vi[:, [0, 2, 1]] + len(v_main)]))
    qc_vi = evaluate_screw_channel_emergence(
        m_vi, implant_platform_lps=plat, implant_axis_lps=ax, crown_occlusal_axis_lps=ax,
        channel_radius_mm=1.0, max_angulation_deg=20.0, min_wall_thickness_mm=0.5,
    )
    assert qc_vi.status == "FAIL" and qc_vi.lateral_wall_perforation is True
    assert qc_vi.outer_radial_clearance_mm == pytest.approx(0.8, abs=1e-6)


@pytest.mark.parametrize(
    "padded_tag",
    [
        "(0010,   0010)",
        "0010,   0020",
        "(0040,   1001)",
        "(0x0010, 0x0010)",
        "0x0010, 0x0020",
        "0x0010|0x0020",
        "(0x0010|0x0020)",
        "0x 0010|0x 0020",
        "0X_0010·|_0x-0020",
        "0X0040,   0X1001",
        "[0010,    0010]",
        "id0x0010, 0x0010",
        "box0010_0010",
    ],
)
def test_26_audit_v2113r_p2_3_padded_and_0x_dicom_tags_blocked_zero_echo(padded_tag: str) -> None:
    with pytest.raises(PhiF06GuardError) as exc_g:
        validate_clean_identifier(padded_tag, field_name="test_id")
    assert padded_tag not in str(exc_g.value)
    assert "0010" not in str(exc_g.value) and "1001" not in str(exc_g.value)

    with pytest.raises(ResliceMeasureError) as exc_res:
        ridge_and_anterior_loop_diagnostics(site_id=padded_tag)
    assert padded_tag not in str(exc_res.value)

    fid = np.array([[0.0, 0.0, 0.0], [30.0, 0.0, 0.0], [0.0, 30.0, 0.0], [0.0, 0.0, 20.0]])
    with pytest.raises(NavExportError) as exc_nav:
        verify_nav_fiducial_lever_arm_tre(
            fid,
            implant_platform_lps=(5.0, 5.0, 0.0),
            implant_apex_lps=(5.0, 5.0, 10.0),
            fle_rms_mm=0.25,
            max_allowed_apex_tre_mm=1.0,
            min_principal_radius_mm=1.0,
            implant_id=padded_tag,
        )
    assert padded_tag not in str(exc_nav.value)


def test_26_guard_boundaries_and_obfuscated_grey_values() -> None:
    for label in ("850x.a.m", "850-X.A.M"):
        with pytest.raises(PhiF06GuardError, match="F06") as exc:
            validate_clean_identifier(label, field_name="test_id")
        assert label not in str(exc.value)
    for label in ("độ_nghiêng_30", "exam_123"):
        assert validate_clean_identifier(label, field_name="test_id") == label

    # 64-hex SHA256 digests remain boundary-safe regardless of tag position.
    for sha64 in ("00100010" + "f" * 56, "a" * 8 + "00100010" + "f" * 48, "f" * 56 + "00100010"):
        assert validate_clean_identifier(sha64, field_name="sha256") == sha64


def test_27_audit_v2113r_p3_1_sinus_overflow_and_volume_truncation_symmetry() -> None:
    vol, roi = _make_synthetic_sinus_case()
    seg = segment_sinus_roi(vol, roi, bone_threshold=500.0, air_threshold=-500.0)
    origin = (0.0, 0.0, 0.0)
    axis_z = (0.0, 0.0, 1.0)
    good_rbh = ResidualBoneHeightResult(
        6.0, 5.0, 1.0, 0.5, origin, (0.0, 0.0, 6.0), origin, axis_z,
        provenance={"rbh_status": "CERTIFIED", "rbh_lower_bound_certified": True},
        rbh_lower_bound_mm=5.0,
        rbh_lower_bound_after_budget_mm=4.0,
    )
    good_dome = SinusLiftDomeResult(
        analytic_volume_mm3=10.0, planned_volume_mm3=10.0, planned_volume_cm3=0.01,
        discretization_uncertainty_mm3=0.1, elevation_height_mm=4.0, lift_radius_mm=3.5,
        error_budget_mm=0.5, approach="crestal",
        rbh_lower_bound_mm=5.0, rbh_after_budget_mm=4.0, rbh_display_mm=6.0,
        rbh_status="CERTIFIED", graft_mask=seg.bone_mask,
    )

    # 10**400 must raise SinusError (never raw OverflowError).
    for overflow_rbh in (
        dataclasses.replace(good_rbh, rbh_mm=10**400),
        dataclasses.replace(good_rbh, rbh_lower_bound_mm=10**400),
    ):
        with pytest.raises(SinusError):
            sinus_readiness_metrics(vol, segmentation=seg, rbh_result=overflow_rbh)

    # Volume-detected FOV truncation downgrades rbh_status & rbh_lower_bound_mm symmetrically across all call modes.
    trunc_air = seg.air_mask.copy()
    trunc_air[:, :, -1] = True
    seg_trunc = dataclasses.replace(seg, air_mask=trunc_air)
    for kw in (
        dict(dome_result=good_dome),
        dict(rbh_result=good_rbh),
        dict(rbh_result=good_rbh, dome_result=good_dome),
    ):
        metrics = sinus_readiness_metrics(vol, segmentation=seg_trunc, **kw)
        assert metrics.rbh_status == "UNKNOWN"
        assert metrics.rbh_lower_bound_mm is None
        assert metrics.l6_quant_ready is False
        assert metrics.blocker_code == "SINUS_FOV_TRUNCATED"
