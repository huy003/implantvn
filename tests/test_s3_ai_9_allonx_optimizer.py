"""Comprehensive unit, SE(3)-invariance, clinical-QC, and adversarial tests for S3-AI-9."""
from __future__ import annotations

import ast
import dataclasses
import json
import math
from pathlib import Path
from typing import Tuple

import numpy as np
import pytest

from ivn.ai_allonx_optimizer import (
    AllOnXOptimizerError,
    AllOnXRequest,
    AllOnXResult,
    build_intrinsic_arch_frame,
    point_to_cylinder_distance_mm,
    propose_allonx_plans,
    solve_optimal_mua,
)
from ivn.ap_spread_qc import (
    ApSpreadThresholds,
    ArchImplantSite,
    evaluate_full_arch_ap_spread_qc,
)
from ivn.mua_drawpath_qc import (
    MuaDrawPathThresholds,
    MuaSiteSpec,
    _rodrigues_rotate_axis,
    evaluate_mua_drawpath_qc,
)
from ivn.multi_implant import ImplantSolid, check_implant_pairs


# ---------------------------------------------------------------------------
# Synthetic anatomical arch builders (CBCT_LPS, mm)
# ---------------------------------------------------------------------------
def _make_horseshoe_arch(
    *,
    arch: str = "lower",
    n_pts: int = 33,
    half_width_mm: float = 27.0,
    depth_mm: float = 34.0,
    crest_z_mm: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build an ordered right-to-left edentulous alveolar crest in CBCT_LPS (+X=L, +Y=P, +Z=S).

    Right posterior starts at (-half_width, +depth/2), anterior apex at (0, -depth/2),
    left posterior ends at (+half_width, +depth/2).
    """
    thetas = np.linspace(-math.pi / 2.0, math.pi / 2.0, n_pts)
    x = half_width_mm * np.sin(thetas)  # -27 (right) -> 0 (mid) -> +27 (left)
    y = (0.5 * depth_mm) - depth_mm * np.cos(thetas)  # +17 (post) -> -17 (ant) -> +17 (post)
    z = np.full_like(x, crest_z_mm, dtype=np.float64)
    centerline = np.column_stack((x, y, z))
    occ_normal = np.array([0.0, 0.0, 1.0 if arch == "lower" else -1.0], dtype=np.float64)
    return centerline, occ_normal


def _make_mandible_hazards(
    *,
    right_y_mm: float = 2.0,
    left_y_mm: float = 2.0,
    foramen_x_mm: float = 22.0,
    foramen_z_mm: float = -7.5,
) -> np.ndarray:
    """Bilateral mental foramina + posterior IAN canal polylines in CBCT_LPS."""
    pts = []
    for side_sign, fy in ((-1.0, right_y_mm), (1.0, left_y_mm)):
        # Mental foramen cluster + posterior IAN canal running distally toward molar region
        ys = np.linspace(fy, 22.0, 16)
        for y in ys:
            x = side_sign * (foramen_x_mm + 0.12 * (y - fy))
            z = foramen_z_mm - 0.15 * max(0.0, y - fy)
            pts.append([x, y, z])
    return np.asarray(pts, dtype=np.float64)


def _make_maxilla_sinus_hazards(
    *,
    right_ant_wall_y: float = 1.5,
    left_ant_wall_y: float = 1.5,
    sinus_x_mm: float = 22.0,
    floor_z_mm: float = 6.5,
) -> np.ndarray:
    """Bilateral maxillary sinus anterior walls & floors (+Z is superior into maxilla)."""
    pts = []
    for side_sign, sy in ((-1.0, right_ant_wall_y), (1.0, left_ant_wall_y)):
        for y in np.linspace(sy, 22.0, 12):
            for z in np.linspace(floor_z_mm, 18.0, 4):
                x = side_sign * (sinus_x_mm + 0.08 * (y - sy))
                pts.append([x, y, z])
    return np.asarray(pts, dtype=np.float64)


def _rotation_matrix_so3(axis: Tuple[float, float, float], angle_deg: float) -> np.ndarray:
    k = np.asarray(axis, dtype=np.float64)
    k = k / np.linalg.norm(k)
    rad = math.radians(angle_deg)
    K = np.array(
        [
            [0.0, -k[2], k[1]],
            [k[2], 0.0, -k[0]],
            [-k[1], k[0], 0.0],
        ],
        dtype=np.float64,
    )
    R = np.eye(3) + math.sin(rad) * K + (1.0 - math.cos(rad)) * (K @ K)
    assert abs(float(np.linalg.det(R)) - 1.0) < 1e-12
    assert float(np.max(np.abs(R.T @ R - np.eye(3)))) < 1e-12
    return R


def _transform_request(req: AllOnXRequest, R: np.ndarray, t: np.ndarray) -> AllOnXRequest:
    cl_t = req.ridge_centerline_lps_mm @ R.T + t[None, :]
    occ_t = R @ req.occlusal_normal_lps
    haz_t = None if req.hazard_points_lps_mm is None else (req.hazard_points_lps_mm @ R.T + t[None, :])
    bone_t = None if req.bone_points_lps_mm is None else (req.bone_points_lps_mm @ R.T + t[None, :])
    ends_t = None
    if req.posterior_prosthesis_end_lps_mm is not None:
        ends_t = (
            R @ req.posterior_prosthesis_end_lps_mm[0] + t,
            R @ req.posterior_prosthesis_end_lps_mm[1] + t,
        )
    return AllOnXRequest(
        arch=req.arch,
        protocol=req.protocol,
        ridge_centerline_lps_mm=cl_t,
        occlusal_normal_lps=occ_t,
        ridge_bone_height_mm=req.ridge_bone_height_mm,
        ridge_bone_width_mm=req.ridge_bone_width_mm,
        bone_points_lps_mm=bone_t,
        hazard_points_lps_mm=haz_t,
        posterior_prosthesis_end_lps_mm=ends_t,
        candidate_lengths_mm=req.candidate_lengths_mm,
        candidate_diameters_mm=req.candidate_diameters_mm,
        allowed_mua_angles_deg=req.allowed_mua_angles_deg,
        min_hazard_clearance_mm=req.min_hazard_clearance_mm,
        min_inter_implant_mm=req.min_inter_implant_mm,
        max_mua_divergence_deg=req.max_mua_divergence_deg,
        max_cantilever_ap_ratio=req.max_cantilever_ap_ratio,
        min_buccolingual_bone_wall_mm=req.min_buccolingual_bone_wall_mm,
        max_cantilever_length_mm=req.max_cantilever_length_mm,
        min_ap_spread_mm=req.min_ap_spread_mm,
        min_support_polygon_area_mm2=req.min_support_polygon_area_mm2,
        min_posterior_tilt_deg=req.min_posterior_tilt_deg,
        max_posterior_tilt_deg=req.max_posterior_tilt_deg,
        max_anterior_tilt_deg=req.max_anterior_tilt_deg,
        mua_collar_height_mm=req.mua_collar_height_mm,
        mua_platform_radius_mm=req.mua_platform_radius_mm,
        prosthetic_screw_head_radius_mm=req.prosthetic_screw_head_radius_mm,
        driver_access_length_mm=req.driver_access_length_mm,
        case_tag=req.case_tag,
    )


# ---------------------------------------------------------------------------
# 1. Analytical geometric primitive tests
# ---------------------------------------------------------------------------
def test_point_to_cylinder_distance_analytical() -> None:
    platform = np.array([0.0, 0.0, 0.0])
    axis = np.array([0.0, 0.0, -1.0])
    length = 12.0
    radius = 2.0

    pts = np.array(
        [
            [5.0, 0.0, -6.0],    # radially outside wall: 5 - 2 = 3.0
            [0.0, 0.0, -15.0],   # axially past apex cap: 15 - 12 = 3.0
            [1.0, 0.0, 4.0],     # axially above platform cap: 4.0
            [5.0, 0.0, -16.0],   # diagonally outside apical rim: hypot(4, 3) = 5.0
            [0.5, 0.5, -5.0],    # strictly inside cylinder: 0.0
            [2.0, 0.0, -6.0],    # on cylinder wall: 0.0
        ],
        dtype=np.float64,
    )
    dists = point_to_cylinder_distance_mm(pts, platform, axis, length, radius)
    expected = np.array([3.0, 3.0, 4.0, 5.0, 0.0, 0.0], dtype=np.float64)
    np.testing.assert_allclose(dists, expected, atol=1e-12)


def test_intrinsic_arch_frame_upper_lower_and_se3_equivariance() -> None:
    for arch in ("lower", "upper"):
        cl, occ = _make_horseshoe_arch(arch=arch)
        f0 = build_intrinsic_arch_frame(cl, occ)
        # Standard LPS: right=(-1,0,0), ant=(0,-1,0), occ=(0,0,±1)
        np.testing.assert_allclose(f0.right_hat, [-1.0, 0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(f0.ant_hat, [0.0, -1.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(f0.occ_hat, occ, atol=1e-12)

        R = _rotation_matrix_so3((0.4, -0.7, 0.6), 123.4)
        t = np.array([1100.0, -850.0, 620.0], dtype=np.float64)
        f1 = build_intrinsic_arch_frame(cl @ R.T + t[None, :], R @ occ)
        np.testing.assert_allclose(f1.origin_lps_mm, R @ f0.origin_lps_mm + t, atol=1e-9)
        np.testing.assert_allclose(f1.right_hat, R @ f0.right_hat, atol=1e-11)
        np.testing.assert_allclose(f1.ant_hat, R @ f0.ant_hat, atol=1e-11)
        np.testing.assert_allclose(f1.occ_hat, R @ f0.occ_hat, atol=1e-11)
        assert f1.chord_span_mm == pytest.approx(f0.chord_span_mm, abs=1e-10)
        assert f1.arc_length_mm == pytest.approx(f0.arc_length_mm, abs=1e-10)
        assert f1.ap_depth_mm == pytest.approx(f0.ap_depth_mm, abs=1e-10)


def test_solve_optimal_mua_matches_rodrigues_and_exact_angles() -> None:
    occ = np.array([0.0, 0.0, 1.0])
    ant = np.array([0.0, -1.0, 0.0])
    left = np.array([1.0, 0.0, 0.0])
    allowed = (0.0, 17.0, 30.0, 45.0)

    # 30 deg distal tilt -> selects exact 30 deg MUA -> 0 deg divergence from occ!
    rad30 = math.radians(30.0)
    cor30 = np.array([0.0, math.sin(rad30), math.cos(rad30)])
    ang, az, mua_ax, div, clock = solve_optimal_mua(cor30, occ, allowed, ant, left)
    assert ang == 30.0
    assert div == pytest.approx(0.0, abs=1e-11)
    assert az is not None
    assert clock == pytest.approx(0.0, abs=1e-9)  # azimuth corrects anteriorly (12 o'clock)
    np.testing.assert_allclose(mua_ax, occ, atol=1e-12)

    # Exact cross-check against ivn.mua_drawpath_qc._rodrigues_rotate_axis
    mua_qc_ax = _rodrigues_rotate_axis(cor30, ang, az)
    np.testing.assert_allclose(mua_ax, mua_qc_ax, atol=1e-12)

    # 27 deg tilt -> closest is 30 deg MUA -> 3.0 deg residual divergence
    rad27 = math.radians(27.0)
    cor27 = np.array([0.0, math.sin(rad27), math.cos(rad27)])
    ang27, az27, _, div27, _ = solve_optimal_mua(cor27, occ, allowed, ant, left)
    assert ang27 == 30.0
    assert div27 == pytest.approx(3.0, abs=1e-9)
    assert az27 is not None

    # 0 deg axial -> 0 deg MUA, az=None, 0 deg divergence
    ang0, az0, mua_ax0, div0, clock0 = solve_optimal_mua(occ, occ, allowed, ant, left)
    assert ang0 == 0.0
    assert az0 is None
    assert div0 == pytest.approx(0.0, abs=1e-12)
    assert clock0 == 0.0
    np.testing.assert_allclose(mua_ax0, occ, atol=1e-12)


# ---------------------------------------------------------------------------
# 2. All-on-4 Mandible (Mental Foramen + IAN Canal) & Clinical QC Parity
# ---------------------------------------------------------------------------
def test_all_on_4_mandible_top3_anatomical_sign_and_qc_parity() -> None:
    cl, occ = _make_horseshoe_arch(arch="lower", n_pts=33)
    # Taller anterior bone (16 mm), moderate posterior bone above canal (11 mm)
    heights = np.where(cl[:, 1] < 0.0, 16.0, 12.0)
    widths = np.full(cl.shape[0], 7.0, dtype=np.float64)
    hazards = _make_mandible_hazards(right_y_mm=3.0, left_y_mm=3.0)
    # Bilateral first-molar terminal prosthesis points behind posterior ridge
    prosthesis_ends = (
        np.array([-26.5, 16.0, 0.0], dtype=np.float64),
        np.array([26.5, 16.0, 0.0], dtype=np.float64),
    )

    req = AllOnXRequest(
        arch="lower",
        protocol="all_on_4",
        ridge_centerline_lps_mm=cl,
        occlusal_normal_lps=occ,
        ridge_bone_height_mm=heights,
        ridge_bone_width_mm=widths,
        hazard_points_lps_mm=hazards,
        posterior_prosthesis_end_lps_mm=prosthesis_ends,
    )
    res = propose_allonx_plans(req)

    assert res.status == "FEASIBLE"
    assert res.arch == "lower"
    assert res.protocol == "all_on_4"
    assert res.draft_ai is True
    assert res.clinician_approval_required is True
    assert res.evidence_tier == "ESTIMATED"
    assert res.phi_free is True
    assert len(res.proposals) == 3
    assert [p.rank for p in res.proposals] == [1, 2, 3]
    assert {p.strategy for p in res.proposals} == {
        "balanced_biomechanics",
        "conservative_clearance",
        "max_ap_spread",
    }
    assert res.proposals[0].score >= res.proposals[1].score >= res.proposals[2].score

    by_strat = {p.strategy: p for p in res.proposals}
    # Strategy clinical differentiation: specialist strategies hold their global optima.
    for p in res.proposals:
        assert by_strat["max_ap_spread"].ap_spread_mm >= p.ap_spread_mm - 1e-6
        assert by_strat["conservative_clearance"].min_hazard_clearance_mm >= p.min_hazard_clearance_mm - 1e-6

    for prop in res.proposals:
        assert len(prop.implants) == 4
        assert prop.draft_ai is True
        assert prop.clinician_approval_required is True
        assert prop.ap_spread_qc_status == "PASS"
        assert prop.mua_drawpath_qc_status == "PASS"
        assert prop.multi_implant_qc_passed is True
        assert prop.min_hazard_clearance_mm is not None
        assert prop.min_hazard_clearance_mm >= req.min_hazard_clearance_mm - 1e-9
        assert prop.min_inter_implant_mm >= req.min_inter_implant_mm - 1e-9
        assert prop.max_mua_divergence_deg <= req.max_mua_divergence_deg + 1e-7
        assert prop.max_pairwise_mua_divergence_deg <= req.max_mua_divergence_deg + 1e-7
        assert prop.cantilever_ap_ratio <= req.max_cantilever_ap_ratio + 1e-7
        assert max(prop.cantilever_right_mm, prop.cantilever_left_mm) == pytest.approx(
            prop.max_cantilever_mm, abs=1e-9
        )
        assert prop.cantilever_ap_ratio == pytest.approx(
            prop.max_cantilever_mm / prop.ap_spread_mm, abs=1e-9
        )

        # Verify anatomical sign for tilted posterior implants:
        # Platform sits distally-crestally; apex points mesially (-Y) and apically (-Z)!
        post_imps = [imp for imp in prop.implants if imp.is_distal_tilted]
        ant_imps = [imp for imp in prop.implants if not imp.is_distal_tilted]
        assert len(post_imps) == 2
        assert len(ant_imps) == 2
        for pimp in post_imps:
            assert 15.0 - 1e-6 <= pimp.tilt_from_occlusal_deg <= 45.0 + 1e-6
            assert pimp.length_mm in req.candidate_lengths_mm
            assert pimp.diameter_mm in req.candidate_diameters_mm
            assert pimp.mua_angle_deg in req.allowed_mua_angles_deg
            # Apex must be MORE ANTERIOR (smaller Y in LPS) AND DEEPER (more negative Z) than platform!
            assert pimp.apex_lps_mm[1] < pimp.platform_lps_mm[1] - 1.0
            assert pimp.apex_lps_mm[2] < pimp.platform_lps_mm[2] - 5.0
            # Exact cylinder clearance check against raw hazards
            d_haz = point_to_cylinder_distance_mm(
                hazards,
                np.asarray(pimp.platform_lps_mm),
                np.asarray(pimp.axis_lps),
                pimp.length_mm,
                0.5 * pimp.diameter_mm,
            )
            assert float(np.min(d_haz)) == pytest.approx(pimp.hazard_clearance_mm, abs=1e-9)
            assert float(np.min(d_haz)) >= req.min_hazard_clearance_mm - 1e-9

        # Independent cross-check against DIBIX QC modules directly
        ap_qc = evaluate_full_arch_ap_spread_qc(
            [
                ArchImplantSite(imp.site_id, imp.platform_lps_mm, imp.axis_lps, imp.is_distal_tilted)
                for imp in prop.implants
            ],
            res.arch_frame_occlusal_lps,
            res.arch_frame_anterior_lps,
            cantilever_endpoints_lps=(tuple(prosthesis_ends[0].tolist()), tuple(prosthesis_ends[1].tolist())),
            thresholds=ApSpreadThresholds(
                min_ap_spread_mm=req.min_ap_spread_mm,
                max_cantilever_to_ap_ratio=req.max_cantilever_ap_ratio,
                max_cantilever_length_mm=req.max_cantilever_length_mm,
                min_support_polygon_area_mm2=req.min_support_polygon_area_mm2,
                max_distal_tilt_deg=req.max_posterior_tilt_deg,
                min_inter_implant_span_mm=req.min_inter_implant_mm,
            ),
            jaw="lower",
            case_tag=req.case_tag,
        )
        assert ap_qc.status == "PASS"
        assert ap_qc.ap_spread_mm == pytest.approx(prop.ap_spread_mm, abs=1e-9)
        assert ap_qc.max_cantilever_mm == pytest.approx(prop.max_cantilever_mm, abs=1e-9)

        mua_qc = evaluate_mua_drawpath_qc(
            [
                MuaSiteSpec(
                    site_id=imp.site_id,
                    implant_platform_lps=imp.platform_lps_mm,
                    implant_axis_lps=imp.coronal_axis_lps,
                    mua_nominal_angle_deg=imp.mua_angle_deg,
                    mua_azimuth_dir_lps=imp.mua_azimuth_dir_lps,
                    mua_collar_height_mm=req.mua_collar_height_mm,
                    mua_platform_radius_mm=req.mua_platform_radius_mm,
                    prosthetic_screw_head_radius_mm=req.prosthetic_screw_head_radius_mm,
                    driver_access_length_mm=req.driver_access_length_mm,
                )
                for imp in prop.implants
            ],
            thresholds=MuaDrawPathThresholds(
                max_site_divergence_from_draw_path_deg=req.max_mua_divergence_deg,
                max_pairwise_mua_divergence_deg=req.max_mua_divergence_deg,
                min_inter_mua_edge_clearance_mm=0.0,
                min_screw_driver_clearance_mm=0.0,
                max_platform_plane_step_mm=15.0,
                min_arch_span_mm=10.0,
            ),
            preferred_draw_path_lps=res.arch_frame_occlusal_lps,
            case_id=req.case_tag,
        )
        assert mua_qc.passed is True
        assert mua_qc.max_site_divergence_deg == pytest.approx(prop.max_mua_divergence_deg, abs=1e-7)
        assert mua_qc.max_pairwise_divergence_deg == pytest.approx(prop.max_pairwise_mua_divergence_deg, abs=1e-7)

        pair_qc = check_implant_pairs(
            [
                ImplantSolid.cylinder(imp.site_id, imp.platform_lps_mm, imp.axis_lps, imp.length_mm, imp.diameter_mm)
                for imp in prop.implants
            ],
            min_surface_distance_mm=req.min_inter_implant_mm,
            max_axis_angle_deg=180.0,
        )
        assert all(p.passed for p in pair_qc)

    # Strict JSON serializability (no NaN/Inf, no numpy types, zero vendor SKU fabrication)
    payload = res.to_dict()
    encoded = json.dumps(payload, allow_nan=False, ensure_ascii=False)
    decoded = json.loads(encoded)
    assert decoded["status"] == "FEASIBLE"
    assert len(decoded["proposals"]) == 3
    forbidden_vendor_words = ("nobel", "straumann", "osstem", "dentium", "zimmer", "biohorizons", "sku", "part_number")
    lower_json = encoded.lower()
    for word in forbidden_vendor_words:
        assert word not in lower_json


# ---------------------------------------------------------------------------
# 3. All-on-6 Maxilla (Sinus Wall Hazards) & Upper Arch Sign Verification
# ---------------------------------------------------------------------------
def test_all_on_6_maxilla_with_sinus_hazards() -> None:
    cl, occ = _make_horseshoe_arch(arch="upper", n_pts=35, half_width_mm=29.0, depth_mm=36.0)
    heights = np.where(cl[:, 1] < 4.0, 16.0, 12.0)
    widths = np.full(cl.shape[0], 7.5, dtype=np.float64)
    sinus_hazards = _make_maxilla_sinus_hazards(right_ant_wall_y=3.5, left_ant_wall_y=3.5, floor_z_mm=7.0)
    prosthesis_ends = (
        np.array([-28.5, 17.5, 0.0], dtype=np.float64),
        np.array([28.5, 17.5, 0.0], dtype=np.float64),
    )

    req = AllOnXRequest(
        arch="upper",
        protocol="all_on_6",
        ridge_centerline_lps_mm=cl,
        occlusal_normal_lps=occ,
        ridge_bone_height_mm=heights,
        ridge_bone_width_mm=widths,
        hazard_points_lps_mm=sinus_hazards,
        posterior_prosthesis_end_lps_mm=prosthesis_ends,
    )
    res = propose_allonx_plans(req)
    assert res.status == "FEASIBLE"
    assert res.arch == "upper"
    assert res.protocol == "all_on_6"
    assert len(res.proposals) == 3

    for prop in res.proposals:
        assert len(prop.implants) == 6
        post_imps = [imp for imp in prop.implants if imp.is_distal_tilted]
        ant_imps = [imp for imp in prop.implants if not imp.is_distal_tilted]
        assert len(post_imps) == 2
        assert len(ant_imps) == 4
        assert prop.min_hazard_clearance_mm is not None
        assert prop.min_hazard_clearance_mm >= 2.0 - 1e-9
        assert prop.min_inter_implant_mm >= 3.0 - 1e-9
        assert prop.max_mua_divergence_deg <= 15.0 + 1e-7
        assert prop.cantilever_ap_ratio <= 1.5 + 1e-7

        # Upper arch anatomical sign: occlusal is -Z, so apical is +Z (superior into maxilla),
        # and posterior tilted apex sits mesially (-Y) and superiorly (+Z)!
        for pimp in post_imps:
            assert pimp.apex_lps_mm[1] < pimp.platform_lps_mm[1] - 1.0
            assert pimp.apex_lps_mm[2] > pimp.platform_lps_mm[2] + 5.0
            # MUA corrected prosthetic axis converges toward occlusal (-Z)
            assert pimp.mua_axis_lps[2] < -0.9


# ---------------------------------------------------------------------------
# 4. Asymmetric Hazards, 3D Bone Cloud Input, Narrow Ridge, Determinism
# ---------------------------------------------------------------------------
def test_asymmetric_hazards_and_determinism() -> None:
    cl, occ = _make_horseshoe_arch(arch="lower", n_pts=33)
    heights = np.full(cl.shape[0], 15.0, dtype=np.float64)
    widths = np.full(cl.shape[0], 7.0, dtype=np.float64)
    # Left mental foramen is 8 mm more anterior than right mental foramen
    hazards = _make_mandible_hazards(right_y_mm=6.0, left_y_mm=-2.0)
    ends = (
        np.array([-26.0, 15.0, 0.0], dtype=np.float64),
        np.array([26.0, 15.0, 0.0], dtype=np.float64),
    )

    req = AllOnXRequest(
        arch="lower",
        protocol="all_on_4",
        ridge_centerline_lps_mm=cl,
        occlusal_normal_lps=occ,
        ridge_bone_height_mm=heights,
        ridge_bone_width_mm=widths,
        hazard_points_lps_mm=hazards,
        posterior_prosthesis_end_lps_mm=ends,
    )
    res1 = propose_allonx_plans(req)
    res2 = propose_allonx_plans(req)
    assert res1.status == "FEASIBLE"
    assert res1.to_dict() == res2.to_dict()  # 100% deterministic

    # On max_ap_spread, right posterior implant can safely emerge more distally than left
    max_ap = next(p for p in res1.proposals if p.strategy == "max_ap_spread")
    r_post = next(i for i in max_ap.implants if i.site_id == "R_POST")
    l_post = next(i for i in max_ap.implants if i.site_id == "L_POST")
    assert r_post.platform_lps_mm[1] > l_post.platform_lps_mm[1]
    assert r_post.hazard_clearance_mm is not None and r_post.hazard_clearance_mm >= 2.0 - 1e-9
    assert l_post.hazard_clearance_mm is not None and l_post.hazard_clearance_mm >= 2.0 - 1e-9


def test_bone_points_cloud_input_and_narrow_ridge_warning() -> None:
    cl, occ = _make_horseshoe_arch(arch="lower", n_pts=25)
    # Construct synthetic 3D bone point cloud around centerline: height=14 mm, width=5.0 mm (narrow!)
    bone_pts = []
    for i in range(cl.shape[0]):
        p = cl[i]
        t_vec = cl[min(i + 1, len(cl) - 1), :2] - cl[max(i - 1, 0), :2]
        t_hat = t_vec / np.linalg.norm(t_vec)
        bl_hat = np.array([-t_hat[1], t_hat[0]])
        for bl in (-2.5, 0.0, 2.5):
            for z in (0.0, -7.0, -14.0):
                bone_pts.append([p[0] + bl * bl_hat[0], p[1] + bl * bl_hat[1], p[2] + z])
    bone_cloud = np.asarray(bone_pts, dtype=np.float64)

    req = AllOnXRequest(
        arch="lower",
        protocol="all_on_4",
        ridge_centerline_lps_mm=cl,
        occlusal_normal_lps=occ,
        bone_points_lps_mm=bone_cloud,
        candidate_diameters_mm=(3.5, 4.0, 4.3),
    )
    res = propose_allonx_plans(req)
    assert res.status == "FEASIBLE"
    # Narrow 5.0 mm ridge with min_buccolingual_bone_wall_mm=1.0 prefers 3.5 mm and flags narrow warning
    top = res.proposals[0]
    assert all(imp.diameter_mm == 3.5 for imp in top.implants)
    assert any(imp.narrow_ridge_warning for imp in top.implants)
    assert len(top.warnings_vi) >= 1


# ---------------------------------------------------------------------------
# 5. Strict SE(3) Invariance Tests (Arbitrary 3D Rotation + 1000 mm Translation)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("arch", "protocol", "rot_axis", "rot_deg", "translation"),
    [
        ("lower", "all_on_4", (0.3, -0.8, 0.5), 73.5, (1150.0, -920.0, 740.0)),
        ("upper", "all_on_6", (-0.6, 0.4, -0.7), 141.2, (-1020.0, 880.0, -640.0)),
    ],
)
def test_strict_se3_invariance_1000mm(
    arch: str,
    protocol: str,
    rot_axis: Tuple[float, float, float],
    rot_deg: float,
    translation: Tuple[float, float, float],
) -> None:
    cl, occ = _make_horseshoe_arch(arch=arch, n_pts=33, half_width_mm=28.0, depth_mm=35.0)
    heights = np.where(cl[:, 1] < 3.0, 16.0, 12.5)
    widths = np.full(cl.shape[0], 7.2, dtype=np.float64)
    hazards = (
        _make_mandible_hazards(right_y_mm=3.5, left_y_mm=2.5)
        if arch == "lower"
        else _make_maxilla_sinus_hazards(right_ant_wall_y=3.5, left_ant_wall_y=3.5, floor_z_mm=7.0)
    )
    ends = (
        np.array([-27.5, 16.5, 0.0], dtype=np.float64),
        np.array([27.5, 16.5, 0.0], dtype=np.float64),
    )

    req0 = AllOnXRequest(
        arch=arch,
        protocol=protocol,
        ridge_centerline_lps_mm=cl,
        occlusal_normal_lps=occ,
        ridge_bone_height_mm=heights,
        ridge_bone_width_mm=widths,
        hazard_points_lps_mm=hazards,
        posterior_prosthesis_end_lps_mm=ends,
    )
    R = _rotation_matrix_so3(rot_axis, rot_deg)
    t = np.asarray(translation, dtype=np.float64)
    req1 = _transform_request(req0, R, t)

    res0 = propose_allonx_plans(req0)
    res1 = propose_allonx_plans(req1)

    assert res0.status == "FEASIBLE"
    assert res1.status == "FEASIBLE"
    assert len(res0.proposals) == len(res1.proposals) == 3

    for p0, p1 in zip(res0.proposals, res1.proposals):
        assert p1.rank == p0.rank
        assert p1.strategy == p0.strategy
        assert p1.ap_spread_mm == pytest.approx(p0.ap_spread_mm, abs=1e-7)
        assert p1.support_polygon_area_mm2 == pytest.approx(p0.support_polygon_area_mm2, abs=1e-6)
        assert p1.cantilever_right_mm == pytest.approx(p0.cantilever_right_mm, abs=1e-7)
        assert p1.cantilever_left_mm == pytest.approx(p0.cantilever_left_mm, abs=1e-7)
        assert p1.max_cantilever_mm == pytest.approx(p0.max_cantilever_mm, abs=1e-7)
        assert p1.cantilever_ap_ratio == pytest.approx(p0.cantilever_ap_ratio, abs=1e-7)
        assert p1.min_hazard_clearance_mm == pytest.approx(p0.min_hazard_clearance_mm, abs=1e-7)
        assert p1.min_inter_implant_mm == pytest.approx(p0.min_inter_implant_mm, abs=1e-7)
        assert p1.max_mua_divergence_deg == pytest.approx(p0.max_mua_divergence_deg, abs=1e-6)
        assert p1.max_pairwise_mua_divergence_deg == pytest.approx(p0.max_pairwise_mua_divergence_deg, abs=1e-6)
        assert p1.score == pytest.approx(p0.score, abs=1e-7)
        np.testing.assert_allclose(p1.prosthetic_draw_axis_lps, R @ np.asarray(p0.prosthetic_draw_axis_lps), atol=1e-9)

        for i0, i1 in zip(p0.implants, p1.implants):
            assert i1.site_id == i0.site_id
            assert i1.length_mm == i0.length_mm
            assert i1.diameter_mm == i0.diameter_mm
            assert i1.mua_angle_deg == i0.mua_angle_deg
            assert i1.mua_clock_deg == pytest.approx(i0.mua_clock_deg, abs=1e-6)
            assert i1.tilt_from_occlusal_deg == pytest.approx(i0.tilt_from_occlusal_deg, abs=1e-7)
            assert i1.hazard_clearance_mm == pytest.approx(i0.hazard_clearance_mm, abs=1e-7)
            np.testing.assert_allclose(i1.platform_lps_mm, R @ np.asarray(i0.platform_lps_mm) + t, atol=1e-7)
            np.testing.assert_allclose(i1.apex_lps_mm, R @ np.asarray(i0.apex_lps_mm) + t, atol=1e-7)
            np.testing.assert_allclose(i1.axis_lps, R @ np.asarray(i0.axis_lps), atol=1e-9)
            np.testing.assert_allclose(i1.coronal_axis_lps, R @ np.asarray(i0.coronal_axis_lps), atol=1e-9)
            np.testing.assert_allclose(i1.mua_axis_lps, R @ np.asarray(i0.mua_axis_lps), atol=1e-9)
            if i0.mua_azimuth_dir_lps is None:
                assert i1.mua_azimuth_dir_lps is None
            else:
                assert i1.mua_azimuth_dir_lps is not None
                np.testing.assert_allclose(
                    i1.mua_azimuth_dir_lps, R @ np.asarray(i0.mua_azimuth_dir_lps), atol=1e-9
                )


# ---------------------------------------------------------------------------
# 6. Fail-Closed Input Validation & Adversarial Infeasible Scenarios
# ---------------------------------------------------------------------------
def test_fail_closed_validation_errors() -> None:
    cl, occ = _make_horseshoe_arch(arch="lower", n_pts=20)
    h = np.full(20, 15.0)
    w = np.full(20, 7.0)

    # Invalid arch / protocol
    with pytest.raises(ValueError):
        AllOnXRequest("mandible", "all_on_4", cl, occ, h, w)
    with pytest.raises(ValueError):
        AllOnXRequest("lower", "all_on_8", cl, occ, h, w)

    # Too few centerline points (< 10)
    with pytest.raises(ValueError):
        AllOnXRequest("lower", "all_on_4", cl[:9], occ, h[:9], w[:9])

    # NaN / Inf in centerline, normal, bone heights, hazards
    cl_nan = cl.copy()
    cl_nan[3, 1] = np.nan
    with pytest.raises(ValueError):
        AllOnXRequest("lower", "all_on_4", cl_nan, occ, h, w)

    h_inf = h.copy()
    h_inf[0] = np.inf
    with pytest.raises(ValueError):
        AllOnXRequest("lower", "all_on_4", cl, occ, h_inf, w)

    with pytest.raises(ValueError):
        AllOnXRequest("lower", "all_on_4", cl, np.array([0.0, 0.0, 0.0]), h, w)

    with pytest.raises(ValueError):
        AllOnXRequest("lower", "all_on_4", cl, occ, h, w, hazard_points_lps_mm=np.array([[1.0, np.nan, 0.0]]))

    # Bool rejected in numeric parameters
    with pytest.raises(ValueError):
        AllOnXRequest("lower", "all_on_4", cl, occ, h, w, min_hazard_clearance_mm=True)  # type: ignore[arg-type]

    # Non-positive clearances / limits
    with pytest.raises(ValueError):
        AllOnXRequest("lower", "all_on_4", cl, occ, h, w, min_hazard_clearance_mm=0.0)
    with pytest.raises(ValueError):
        AllOnXRequest("lower", "all_on_4", cl, occ, h, w, min_inter_implant_mm=-1.0)
    with pytest.raises(ValueError):
        AllOnXRequest("lower", "all_on_4", cl, occ, h, w, max_mua_divergence_deg=0.0)
    with pytest.raises(ValueError):
        AllOnXRequest("lower", "all_on_4", cl, occ, h, w, max_cantilever_ap_ratio=0.0)

    # Insufficient ridge span (collapsed chord / collinear line with zero AP depth)
    short_cl = cl * 0.2
    with pytest.raises(ValueError):
        AllOnXRequest("lower", "all_on_4", short_cl, occ, h, w)

    flat_line = np.column_stack((np.linspace(-25.0, 25.0, 20), np.zeros(20), np.zeros(20)))
    with pytest.raises(ValueError):
        AllOnXRequest("lower", "all_on_4", flat_line, occ, h, w)

    # Missing bone geometry completely
    with pytest.raises(ValueError):
        AllOnXRequest("lower", "all_on_4", cl, occ)

    # PHI / F06 guard on case_tag (zero echo!)
    secret_phi = "PatientName_NguyenVanA_1980"
    with pytest.raises(AllOnXOptimizerError) as exc_phi:
        AllOnXRequest("lower", "all_on_4", cl, occ, h, w, case_tag=secret_phi)
    assert secret_phi not in str(exc_phi.value)
    assert "NguyenVanA" not in str(exc_phi.value)

    secret_f06 = "HU_950_D2_cortical"
    with pytest.raises(AllOnXOptimizerError) as exc_f06:
        AllOnXRequest("lower", "all_on_4", cl, occ, h, w, case_tag=secret_f06)
    assert secret_f06 not in str(exc_f06.value)


def test_infeasible_scenarios_fail_closed_never_return_unsafe() -> None:
    cl, occ = _make_horseshoe_arch(arch="lower", n_pts=25)
    h = np.full(25, 15.0)
    w = np.full(25, 7.0)

    # 1. Hazard cloud blanketing the entire ridge at depth -4 mm (< 2.0 mm clearance everywhere!)
    blanket_hazards = cl + np.array([0.0, 0.0, -4.0])
    res_haz = propose_allonx_plans(
        AllOnXRequest("lower", "all_on_4", cl, occ, h, w, hazard_points_lps_mm=blanket_hazards)
    )
    assert isinstance(res_haz, AllOnXResult)
    assert res_haz.status == "INFEASIBLE"
    assert res_haz.proposals == ()
    assert res_haz.draft_ai is True
    assert res_haz.clinician_approval_required is True
    assert "an toàn" in res_haz.reason_vi.lower() or "khả thi" in res_haz.reason_vi.lower()
    json.dumps(res_haz.to_dict(), allow_nan=False)

    # 2. Severely atrophic bone height (3.0 mm everywhere vs >= 10 mm implants)
    res_height = propose_allonx_plans(
        AllOnXRequest("lower", "all_on_4", cl, occ, np.full(25, 3.0), w)
    )
    assert res_height.status == "INFEASIBLE"
    assert res_height.proposals == ()

    # 3. Knife-edge narrow ridge (2.2 mm width everywhere vs >= 3.5 mm diameters)
    res_width = propose_allonx_plans(
        AllOnXRequest("lower", "all_on_4", cl, occ, h, np.full(25, 2.2))
    )
    assert res_width.status == "INFEASIBLE"
    assert res_width.proposals == ()

    # 4. Impossible cantilever ratio (prosthesis endpoints 45 mm behind arch)
    extreme_ends = (np.array([-27.0, 60.0, 0.0]), np.array([27.0, 60.0, 0.0]))
    res_cant = propose_allonx_plans(
        AllOnXRequest(
            "lower",
            "all_on_4",
            cl,
            occ,
            h,
            w,
            posterior_prosthesis_end_lps_mm=extreme_ends,
            max_cantilever_ap_ratio=0.5,
        )
    )
    assert res_cant.status == "INFEASIBLE"
    assert res_cant.proposals == ()

    # 5. Impossible MUA parallelism (only 0 deg MUA allowed, max 5 deg divergence, min 15 deg tilt)
    res_mua = propose_allonx_plans(
        AllOnXRequest(
            "lower",
            "all_on_4",
            cl,
            occ,
            h,
            w,
            allowed_mua_angles_deg=(0.0,),
            max_mua_divergence_deg=5.0,
            min_posterior_tilt_deg=15.0,
        )
    )
    assert res_mua.status == "INFEASIBLE"
    assert res_mua.proposals == ()


# ---------------------------------------------------------------------------
# 7. Python 3.9 AST & Static Hygiene Checks
# ---------------------------------------------------------------------------
def test_module_python39_ast_and_zero_bare_except() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    forbidden_import_roots = {"PyQt5", "PyQt6", "PySide2", "PySide6", "qt", "vtk", "slicer", "SimpleITK", "subprocess", "socket", "urllib", "requests"}
    for rel in (
        Path("ivn") / "ai_allonx_optimizer.py",
        Path("tests") / "test_s3_ai_9_allonx_optimizer.py",
    ):
        mod_path = repo_root / rel
        source = mod_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(mod_path), feature_version=(3, 9))

        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler):
                assert node.type is not None, f"Bare except found in {rel} at line {node.lineno}"
                is_broad_exc = isinstance(node.type, ast.Name) and node.type.id in ("Exception", "BaseException")
                if is_broad_exc:
                    is_pass_only = len(node.body) == 1 and isinstance(node.body[0], ast.Pass)
                    assert not is_pass_only, f"Broad except Exception: pass found in {rel} at line {node.lineno}"
            if rel.parts[0] == "ivn":
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        root = alias.name.split(".", 1)[0]
                        assert root not in forbidden_import_roots, f"Forbidden import {alias.name} in {rel}"
                elif isinstance(node, ast.ImportFrom) and node.module is not None:
                    root = node.module.split(".", 1)[0]
                    assert root not in forbidden_import_roots, f"Forbidden import {node.module} in {rel}"


# ---------------------------------------------------------------------------
# 8. Adversarial Regression Tests (Bone Edge, Crest Drop, Public API, Tampering)
# ---------------------------------------------------------------------------
def test_bone_points_asymmetric_one_sided_fails_closed() -> None:
    cl, occ = _make_horseshoe_arch(arch="lower", n_pts=25)
    bone_pts = []
    for i in range(cl.shape[0]):
        p = cl[i]
        t_vec = cl[min(i + 1, len(cl) - 1), :2] - cl[max(i - 1, 0), :2]
        t_hat = t_vec / np.linalg.norm(t_vec)
        bl_hat = np.array([-t_hat[1], t_hat[0]])
        # Bone lies strictly on [0.0, +6.0] on one side of centerline (0 mm contralateral wall!).
        for bl in (0.0, 2.0, 4.0, 6.0):
            for z in (0.0, -7.0, -14.0):
                bone_pts.append([p[0] + bl * bl_hat[0], p[1] + bl * bl_hat[1], p[2] + z])
    req = AllOnXRequest(
        arch="lower",
        protocol="all_on_4",
        ridge_centerline_lps_mm=cl,
        occlusal_normal_lps=occ,
        bone_points_lps_mm=np.asarray(bone_pts, dtype=np.float64),
    )
    res = propose_allonx_plans(req)
    assert res.status == "INFEASIBLE"
    assert res.proposals == ()


def test_steep_mesial_crest_drop_prevents_exposed_shaft() -> None:
    cl, occ = _make_horseshoe_arch(arch="lower", n_pts=33)
    cl_drop = cl.copy()
    cl_drop[:, 2] = np.where(cl_drop[:, 1] < 14.0, -8.0, 0.0)
    req = AllOnXRequest(
        arch="lower",
        protocol="all_on_4",
        ridge_centerline_lps_mm=cl_drop,
        occlusal_normal_lps=occ,
        ridge_bone_height_mm=np.full(cl_drop.shape[0], 18.0),
        ridge_bone_width_mm=np.full(cl_drop.shape[0], 7.0),
        min_posterior_tilt_deg=35.0,
        max_posterior_tilt_deg=45.0,
    )
    res = propose_allonx_plans(req)
    seg_a, seg_b = cl_drop[:-1, :2], cl_drop[1:, :2]
    ab = seg_b - seg_a
    ab_sq = np.sum(ab * ab, axis=1)
    for prop in res.proposals:
        for imp in prop.implants:
            taus = np.linspace(0.0, imp.length_mm, 17)
            pts = np.asarray(imp.platform_lps_mm) + taus[:, None] * np.asarray(imp.axis_lps)[None, :]
            for pt in pts:
                aq = pt[:2] - seg_a
                t = np.clip(np.sum(aq * ab, axis=1) / ab_sq, 0.0, 1.0)
                proj = seg_a + t[:, None] * ab
                j = int(np.argmin(np.sum((proj - pt[:2]) ** 2, axis=1)))
                crest_z = (1.0 - float(t[j])) * float(cl_drop[j, 2]) + float(t[j]) * float(cl_drop[j + 1, 2])
                assert pt[2] <= crest_z + 1e-6


def test_mua_cardinal_clock_angles_and_public_api_validation() -> None:
    occ = np.array([0.0, 0.0, 1.0])
    ant = np.array([0.0, -1.0, 0.0])
    left = np.array([1.0, 0.0, 0.0])
    s30, c30 = math.sin(math.radians(30.0)), math.cos(math.radians(30.0))
    for cor, exp_clk in (
        (np.array([0.0, s30, c30]), 0.0),     # tilted post -> corrects ant (0 deg)
        (np.array([-s30, 0.0, c30]), 90.0),   # tilted right -> corrects left (90 deg)
        (np.array([0.0, -s30, c30]), 180.0),  # tilted ant -> corrects post (180 deg)
        (np.array([s30, 0.0, c30]), 270.0),   # tilted left -> corrects right (270 deg)
    ):
        ang, az, mua_ax, div, clk = solve_optimal_mua(cor, occ, (0.0, 17.0, 30.0, 45.0), ant, left)
        assert ang == 30.0
        assert az is not None
        assert div == pytest.approx(0.0, abs=1e-10)
        assert clk == pytest.approx(exp_clk, abs=1e-9)
        np.testing.assert_allclose(mua_ax, occ, atol=1e-12)

    # Strict validation on point_to_cylinder_distance_mm
    p0 = np.array([0.0, 0.0, 0.0])
    ax = np.array([0.0, 0.0, -1.0])
    with pytest.raises(AllOnXOptimizerError):
        point_to_cylinder_distance_mm([[0.0, 0.0, 0.0]], p0, np.array([0.0, 0.0, -2.0]), 10.0, 2.0)
    with pytest.raises(AllOnXOptimizerError):
        point_to_cylinder_distance_mm([[0.0, 0.0, 0.0]], p0, np.array([0.0, 0.0, 0.0]), 10.0, 2.0)
    with pytest.raises(AllOnXOptimizerError):
        point_to_cylinder_distance_mm([[0.0, 0.0, 0.0]], p0, ax, -10.0, 2.0)
    with pytest.raises(AllOnXOptimizerError):
        point_to_cylinder_distance_mm([[0.0, 0.0, 0.0]], p0, ax, 10.0, -2.0)
    with pytest.raises(AllOnXOptimizerError):
        point_to_cylinder_distance_mm([[np.nan, 0.0, 0.0]], p0, ax, 10.0, 2.0)
    with pytest.raises(AllOnXOptimizerError):
        point_to_cylinder_distance_mm([[1.0 + 2.0j, 0.0, 0.0]], p0, ax, 10.0, 2.0)  # type: ignore[list-item]

    # Strict validation on solve_optimal_mua
    with pytest.raises(AllOnXOptimizerError):
        solve_optimal_mua(np.array([0.0, 0.0, 2.0]), occ, (0.0, 17.0), ant, left)
    with pytest.raises(AllOnXOptimizerError):
        solve_optimal_mua(occ, occ, (float("nan"), 17.0), ant, left)
    with pytest.raises(AllOnXOptimizerError):
        solve_optimal_mua(occ, occ, (-17.0, 0.0), ant, left)
    with pytest.raises(AllOnXOptimizerError):
        solve_optimal_mua(occ, occ, (True, 17.0), ant, left)  # type: ignore[arg-type]
    with pytest.raises(AllOnXOptimizerError):
        solve_optimal_mua(occ, occ, (90.0,), ant, left)


def test_exact_hazard_1999mm_boundary_and_converging_apices() -> None:
    cl, occ = _make_horseshoe_arch(arch="lower", n_pts=33)
    h = np.full(33, 16.0)
    w = np.full(33, 7.0)
    res_free = propose_allonx_plans(
        AllOnXRequest(
            "lower",
            "all_on_4",
            cl,
            occ,
            h,
            w,
            candidate_lengths_mm=(13.0,),
            candidate_diameters_mm=(4.0,),
            min_posterior_tilt_deg=30.0,
            max_posterior_tilt_deg=30.0,
        )
    )
    assert res_free.status == "FEASIBLE"
    rp = next(i for i in res_free.proposals[0].implants if i.site_id == "R_POST")
    plat = np.asarray(rp.platform_lps_mm)
    ax = np.asarray(rp.axis_lps)
    perp = np.cross(ax, np.array([0.0, 1.0, 0.0]))
    perp /= np.linalg.norm(perp)
    haz_1999 = (plat + 6.5 * ax + (2.0 + 1.999) * perp).reshape(1, 3)

    res_blocked = propose_allonx_plans(
        AllOnXRequest(
            "lower",
            "all_on_4",
            cl,
            occ,
            h,
            w,
            hazard_points_lps_mm=haz_1999,
            candidate_lengths_mm=(13.0,),
            candidate_diameters_mm=(4.0,),
            min_posterior_tilt_deg=30.0,
            max_posterior_tilt_deg=30.0,
        )
    )
    for prop in res_blocked.proposals:
        for imp in prop.implants:
            d = float(
                np.min(
                    point_to_cylinder_distance_mm(
                        haz_1999,
                        np.asarray(imp.platform_lps_mm),
                        np.asarray(imp.axis_lps),
                        imp.length_mm,
                        0.5 * imp.diameter_mm,
                    )
                )
            )
            assert d >= 2.0 - 1e-9
        solids = [
            ImplantSolid.cylinder(i.site_id, i.platform_lps_mm, i.axis_lps, i.length_mm, i.diameter_mm)
            for i in prop.implants
        ]
        pairs = check_implant_pairs(solids, min_surface_distance_mm=3.0, max_axis_angle_deg=180.0)
        assert all(p.passed and p.surface_distance_mm >= 3.0 - 1e-9 for p in pairs)


def test_strict_types_complex_readonly_and_safety_flag_tampering() -> None:
    cl, occ = _make_horseshoe_arch(arch="lower", n_pts=20)
    h = np.full(20, 15.0)
    w = np.full(20, 7.0)

    class EvilFloat(float):
        pass

    class EvilStr(str):
        pass

    with pytest.raises(AllOnXOptimizerError):
        AllOnXRequest("lower", "all_on_4", cl, occ, h, w, min_hazard_clearance_mm=EvilFloat(2.0))
    with pytest.raises(AllOnXOptimizerError):
        AllOnXRequest("lower", "all_on_4", cl, occ, h, w, case_tag=EvilStr("ok_tag"))
    with pytest.raises(AllOnXOptimizerError):
        AllOnXRequest("lower", "all_on_4", cl, occ, ridge_bone_height_mm=np.full(20, 1 + 2j), ridge_bone_width_mm=w)
    with pytest.raises(AllOnXOptimizerError):
        AllOnXRequest("lower", "all_on_4", cl, occ, h, w, bone_points_lps_mm=np.zeros((10, 3), dtype=np.complex128))
    with pytest.raises(AllOnXOptimizerError):
        AllOnXRequest("lower", "all_on_4", cl, occ, h, w, candidate_lengths_mm=(x for x in range(1, 500)))
    with pytest.raises(AllOnXOptimizerError):
        AllOnXRequest("lower", "all_on_4", cl, occ, h, w, hazard_points_lps_mm=np.array([[1, 2, "3"]], dtype=object))

    # Arrays inside validated request are immutable (read-only).
    req = AllOnXRequest("lower", "all_on_4", cl, occ, h, w)
    with pytest.raises(ValueError):
        req.ridge_centerline_lps_mm[0, 0] = 999.0

    # Tampered safety flags & inconsistent verdicts fail closed.
    res = propose_allonx_plans(req)
    assert res.status == "FEASIBLE"
    prop = res.proposals[0]
    with pytest.raises(AllOnXOptimizerError):
        dataclasses.replace(prop, draft_ai=False)
    with pytest.raises(AllOnXOptimizerError):
        dataclasses.replace(prop, clinician_approval_required=False)
    with pytest.raises(AllOnXOptimizerError):
        dataclasses.replace(prop, ap_spread_qc_status="FAIL")
    with pytest.raises(AllOnXOptimizerError):
        dataclasses.replace(res, draft_ai=False)
    with pytest.raises(AllOnXOptimizerError):
        dataclasses.replace(res, clinician_approval_required=False)
    with pytest.raises(AllOnXOptimizerError):
        AllOnXResult(
            "INFEASIBLE",
            "lower",
            "all_on_4",
            (prop,),
            "bad",
            res.arch_frame_origin_lps_mm,
            res.arch_frame_right_lps,
            res.arch_frame_anterior_lps,
            res.arch_frame_occlusal_lps,
            1,
            0,
        )
