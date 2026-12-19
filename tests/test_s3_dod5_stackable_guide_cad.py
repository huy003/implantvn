"""Comprehensive unit, geometry, SE(3), cross-contract QC, adversarial & zero-PHI tests
for S3-DOD5: ``ivn/stackable_guide_cad.py`` (Full-Arch Stackable Guide Multi-Tier CAD &
Fixation-Pin Planner).
"""
from __future__ import annotations

import ast
import json
import math
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pytest

import ivn
from ivn.decision.model import ImplantPlan
from ivn.fixation_pin_qc import (
    FixationPinThresholds,
    VitalPolylineObstacleSpec,
    _cylinder_to_segment_distance as fqc_cyl_seg_dist,
    _frustum_pair_distance as fqc_frustum_pair_dist,
    evaluate_fixation_pin_qc,
)
from ivn.frames import apply as frames_apply, assert_rigid
from ivn.guide import LipSpec, SleeveSpec, place_sleeve
from ivn.phi_f06_guard import validate_clean_nested_payload
from ivn.stackable_guide_cad import (
    FIXATION_PIN_PLAN_FAILURE_REASONS,
    STACKABLE_ASSEMBLY_FAILURE_REASONS,
    FixationPinPlanResult,
    ImplantSolidSpec,
    StackableGuideCADError,
    StackableGuideDesignConfig,
    cylinder_pair_distance_mm,
    cylinder_to_point_distance_mm,
    cylinder_to_segment_distance_mm,
    design_stackable_guide_assembly,
    plan_fixation_anchor_pins,
    verify_anti_rotation_key,
)
from ivn.stackable_guide_qc import (
    BoneReductionPlaneSpec,
    IndexingAnchorSpec,
    StackableGuideThresholds,
    evaluate_stackable_guide_assembly_qc,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "ivn" / "stackable_guide_cad.py"


# =============================================================================
# Synthetic Geometry Helpers (Zero PHI, Analytic U-Shaped Arch & Closed Mesh)
# =============================================================================


def _make_rigid_transform_1000mm(seed: int = 42) -> np.ndarray:
    """Build deterministic proper SE(3) rigid transform with ||t|| > 1000 mm."""
    rng = np.random.default_rng(seed)
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    theta = float(rng.uniform(0.35, 2.55))
    k = np.array(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ],
        dtype=np.float64,
    )
    rot = np.eye(3) + math.sin(theta) * k + (1.0 - math.cos(theta)) * (k @ k)
    t_vec = np.array([732.15, -618.42, 425.88], dtype=np.float64)
    assert float(np.linalg.norm(t_vec)) > 1000.0
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot
    mat[:3, 3] = t_vec
    assert_rigid(mat, name="test_se3_1000mm")
    return mat


def _transform_dir(mat: np.ndarray, vec: Tuple[float, float, float]) -> Tuple[float, float, float]:
    out = mat[:3, :3] @ np.asarray(vec, dtype=np.float64)
    out /= np.linalg.norm(out)
    return (float(out[0]), float(out[1]), float(out[2]))


def _transform_pt(mat: np.ndarray, pt: Tuple[float, float, float]) -> Tuple[float, float, float]:
    out = frames_apply(mat, np.asarray(pt, dtype=np.float64))[0]
    return (float(out[0]), float(out[1]), float(out[2]))


def _make_u_arch(
    *,
    radius_mm: float = 24.0,
    n_pts: int = 33,
    z_mm: float = -5.0,
    half_angle_deg: float = 85.0,
) -> Tuple[np.ndarray, np.ndarray, Tuple[float, float, float]]:
    """Mandibular U-shaped arch centered at origin in XY, anterior apex at (0, +R, z)."""
    angles = np.linspace(-math.radians(half_angle_deg), math.radians(half_angle_deg), n_pts)
    pts = np.column_stack([radius_mm * np.sin(angles), radius_mm * np.cos(angles), np.full(n_pts, z_mm)])
    buccal = np.column_stack([np.sin(angles), np.cos(angles), np.zeros(n_pts)])
    return pts, buccal, (0.0, 0.0, 1.0)


def _make_all_on_4_implants(
    *,
    radius_mm: float = 24.0,
    platform_z_mm: float = -1.5,
    tilted: bool = False,
) -> List[ImplantSolidSpec]:
    """4 mandibular implants spaced symmetrically at +/-22 deg and +/-68 deg."""
    specs = [
        ("IMP-46", -68.0, 0.0),
        ("IMP-42", -22.0, 0.0),
        ("IMP-32", 22.0, 0.0),
        ("IMP-36", 68.0, 0.0),
    ]
    out: List[ImplantSolidSpec] = []
    for sid, ang_deg, _ in specs:
        ang = math.radians(ang_deg)
        plat = (radius_mm * math.sin(ang), radius_mm * math.cos(ang), platform_z_mm)
        if tilted and abs(ang_deg) > 50.0:
            # Classic distal tilt: 20 deg posterior-apical tilt within ridge tangent plane.
            sgn = -1.0 if ang_deg < 0 else 1.0
            tangent = (math.cos(ang), -math.sin(ang), 0.0)
            tilt = math.radians(20.0)
            ax = (
                sgn * math.sin(tilt) * tangent[0],
                sgn * math.sin(tilt) * tangent[1],
                -math.cos(tilt),
            )
        else:
            ax = (0.0, 0.0, -1.0)
        out.append(ImplantSolidSpec(site_id=sid, platform_lps=plat, axis_lps=ax, diameter_mm=4.0, length_mm=10.0))
    return out


def _make_closed_arch_bone_mesh(
    *,
    radius_mm: float = 24.0,
    half_angle_deg: float = 95.0,
    half_thickness_mm: float = 5.0,
    z_bot_mm: float = -12.0,
    z_top_mm: float = 0.0,
    n_seg: int = 36,
) -> Tuple[np.ndarray, np.ndarray]:
    """Watertight, outward-oriented, self-intersection-free curved alveolar arch prism."""
    angles = np.linspace(-math.radians(half_angle_deg), math.radians(half_angle_deg), n_seg + 1)
    r_in = radius_mm - half_thickness_mm
    r_out = radius_mm + half_thickness_mm
    # 4 corners per cross-section: (in, bot), (out, bot), (out, top), (in, top)
    verts: List[Tuple[float, float, float]] = []
    for ang in angles:
        sx, cy = math.sin(ang), math.cos(ang)
        verts.extend(
            [
                (r_in * sx, r_in * cy, z_bot_mm),
                (r_out * sx, r_out * cy, z_bot_mm),
                (r_out * sx, r_out * cy, z_top_mm),
                (r_in * sx, r_in * cy, z_top_mm),
            ]
        )
    v_arr = np.asarray(verts, dtype=np.float64)
    faces: List[Tuple[int, int, int]] = []
    for i in range(n_seg):
        b0 = 4 * i
        b1 = 4 * (i + 1)
        for k in range(4):
            kn = (k + 1) % 4
            a, b, c, d = b0 + k, b0 + kn, b1 + kn, b1 + k
            faces.append((a, b, c))
            faces.append((a, c, d))
    # End caps at i=0 and i=n_seg
    faces.append((0, 2, 1))
    faces.append((0, 3, 2))
    eb = 4 * n_seg
    faces.append((eb + 0, eb + 1, eb + 2))
    faces.append((eb + 0, eb + 2, eb + 3))
    f_arr = np.asarray(faces, dtype=np.int64)
    # Orient strictly outward (positive signed volume).
    c_mean = v_arr.mean(axis=0)
    tri = v_arr[f_arr] - c_mean
    vol = float(np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6.0)
    if vol < 0.0:
        f_arr = f_arr[:, ::-1].copy()
    return v_arr, f_arr


def _make_mental_foramina_and_ians(radius_mm: float = 24.0) -> Tuple[np.ndarray, Tuple[VitalPolylineObstacleSpec, ...]]:
    """Bilateral mental foramina near +/-78 deg and inferior alveolar nerve canals below apexes."""
    pts = []
    polys = []
    for label, sgn in (("R", -1.0), ("L", 1.0)):
        ang = math.radians(sgn * 82.0)
        mf = (radius_mm * math.sin(ang), radius_mm * math.cos(ang), -5.0)
        pts.append(mf)
        p_post = (radius_mm * math.sin(math.radians(sgn * 95.0)), radius_mm * math.cos(math.radians(sgn * 95.0)), -11.5)
        p_mid = (radius_mm * math.sin(math.radians(sgn * 65.0)), radius_mm * math.cos(math.radians(sgn * 65.0)), -12.5)
        polys.append(
            VitalPolylineObstacleSpec(
                structure_id=f"IAN-{label}",
                structure_kind="ian_canal",
                points_lps=(p_post, p_mid),
                safety_radius_mm=1.0,
            )
        )
    return np.asarray(pts, dtype=np.float64), tuple(polys)


# =============================================================================
# 1. Exact 3D Cylinder Distance Oracle & Cross-Check vs fixation_pin_qc
# =============================================================================


class TestExactCylinderDistances:
    def test_parallel_and_antiparallel_analytic(self) -> None:
        d_side = cylinder_pair_distance_mm(
            (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 10.0, 1.0,
            (5.0, 0.0, 2.0), (0.0, 0.0, 1.0), 8.0, 2.0,
        )
        assert abs(d_side - 2.0) < 1e-12

        d_diag = cylinder_pair_distance_mm(
            (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 5.0, 1.0,
            (6.0, 0.0, 9.0), (0.0, 0.0, -1.0), 1.0, 2.0,
        )
        # Radial gap = 6 - (1 + 2) = 3; axial gap = 8 - 5 = 3; exact = 3*sqrt(2)
        assert abs(d_diag - 3.0 * math.sqrt(2.0)) < 1e-12

        d_hit = cylinder_pair_distance_mm(
            (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 10.0, 1.5,
            (2.9, 0.0, 5.0), (0.0, 0.0, 1.0), 5.0, 1.5,
        )
        assert d_hit == 0.0

    def test_skew_oblique_matches_fixation_pin_qc_and_se3(self) -> None:
        mat = _make_rigid_transform_1000mm(101)
        cases = [
            ((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 10.0, 2.0, (5.5, 0.0, 4.0), (0.0, 1.0, 0.0), 8.0, 1.0),
            ((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 10.0, 2.0, (4.2, 1.0, 12.0), (0.2, 0.9, -0.3), 12.0, 1.0),
            ((1.0, 2.0, -3.0), (0.0, 0.0, 1.0), 10.0, 1.5, (4.0, 2.0, -1.0), (0.01, 0.0, 1.0), 10.0, 1.0),
            ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 6.0, 1.0, (3.0, 2.5, 0.0), (0.0, 1.0, 0.0), 2.5, 1.0),
        ]
        for p1, u1, l1, r1, p2, u2, l2, r2 in cases:
            u1n = np.asarray(u1, dtype=np.float64)
            u1n /= np.linalg.norm(u1n)
            u2n = np.asarray(u2, dtype=np.float64)
            u2n /= np.linalg.norm(u2n)
            ours = cylinder_pair_distance_mm(p1, u1, l1, r1, p2, u2, l2, r2)
            ref, _ = fqc_frustum_pair_dist(
                np.asarray(p1, dtype=np.float64), u1n, l1, r1, r1,
                np.asarray(p2, dtype=np.float64), u2n, l2, r2, r2,
            )
            assert abs(ours - ref) < 1e-11
            ours_t = cylinder_pair_distance_mm(
                _transform_pt(mat, p1), _transform_dir(mat, u1), l1, r1,
                _transform_pt(mat, p2), _transform_dir(mat, u2), l2, r2,
            )
            assert abs(ours_t - ours) < 1e-10

    def test_point_and_segment_distances(self) -> None:
        # Point radially 4 mm outside cylinder of r=1 -> 3 mm; beyond cap by (3,4) -> 5 mm
        assert abs(cylinder_to_point_distance_mm((0, 0, 0), (0, 0, 1), 10.0, 1.0, (4, 0, 5)) - 3.0) < 1e-12
        assert abs(cylinder_to_point_distance_mm((0, 0, 0), (0, 0, 1), 10.0, 1.0, (5, 0, 13)) - 5.0) < 1e-12
        assert cylinder_to_point_distance_mm((0, 0, 0), (0, 0, 1), 10.0, 1.0, (0.5, 0, 5)) == 0.0
        assert abs(cylinder_to_point_distance_mm((0, 0, 0), (0, 0, 1), 10.0, 1.0, (4, 0, 5), point_radius_mm=1.0) - 2.0) < 1e-12

        # Segment vs cylinder agrees with fixation_pin_qc exact helper.
        seg_a = (4.0, -5.0, 5.0)
        seg_b = (4.0, 5.0, 5.0)
        d_ours = cylinder_to_segment_distance_mm((0, 0, 0), (0, 0, 1), 10.0, 1.0, seg_a, seg_b, safety_radius_mm=0.5)
        d_ref = fqc_cyl_seg_dist(
            np.zeros(3), np.array([0.0, 0.0, 1.0]), 10.0, 1.0,
            np.asarray(seg_a, dtype=np.float64), np.asarray(seg_b, dtype=np.float64),
        ) - 0.5
        assert abs(d_ours - 2.5) < 1e-12
        assert abs(d_ours - d_ref) < 1e-12


# =============================================================================
# 2. Fixation Anchor-Pin Placement Planner Tests
# =============================================================================


class TestFixationPinPlanner:
    def test_tripod_3_pin_all_on_4_with_hazards(self) -> None:
        arch, buccal, occ = _make_u_arch()
        implants = _make_all_on_4_implants()
        hazards, haz_polys = _make_mental_foramina_and_ians()

        res = plan_fixation_anchor_pins(
            arch, buccal, occ, implants, hazards,
            requested_pin_count=3,
            pin_diameter_mm=2.0,
            pin_length_mm=10.0,
            hazard_polylines=haz_polys,
        )
        assert res.feasible is True
        assert res.status == "FEASIBLE"
        assert res.n_pins == 3
        assert res.failure_reasons == ()
        assert res.min_implant_clearance_mm is not None and res.min_implant_clearance_mm >= 2.0 - 1e-9
        assert res.min_hazard_clearance_mm is not None and res.min_hazard_clearance_mm >= 2.0 - 1e-9
        assert res.min_inter_pin_clearance_mm is not None and res.min_inter_pin_clearance_mm >= 3.0 - 1e-9
        assert res.tripod_span_mm is not None and res.tripod_span_mm > 25.0
        assert res.tripod_area_mm2 is not None and res.tripod_area_mm2 > 150.0
        # Bilateral + anterior midline coverage
        us = [p.station_u for p in res.pins]
        assert us[0] < 0.40 and us[-1] > 0.60
        assert any(abs(u - 0.5) < 0.12 for u in us)
        # Governance metadata
        assert res.draft_ai is True
        assert res.clinician_approval_required is True
        assert res.requires_doctor_confirmation is True
        assert res.phi_free is True
        # Determinism & clean JSON roundtrip
        res2 = plan_fixation_anchor_pins(
            arch, buccal, occ, implants, hazards,
            requested_pin_count=3,
            pin_diameter_mm=2.0,
            pin_length_mm=10.0,
            hazard_polylines=haz_polys,
        )
        assert res.to_dict() == res2.to_dict()
        validate_clean_nested_payload(res.to_dict())

    def test_quadrilateral_4_pin_and_all_on_6(self) -> None:
        arch, buccal, occ = _make_u_arch(radius_mm=28.0)
        implants = [
            ImplantSolidSpec(
                site_id=f"IMP-{i + 1}",
                platform_lps=(28.0 * math.sin(math.radians(a)), 28.0 * math.cos(math.radians(a)), -1.5),
                axis_lps=(0.0, 0.0, -1.0),
                diameter_mm=4.0,
                length_mm=10.0,
            )
            for i, a in enumerate((-75.0, -45.0, -15.0, 15.0, 45.0, 75.0))
        ]
        res = plan_fixation_anchor_pins(
            arch, buccal, occ, implants,
            requested_pin_count=4,
            pin_diameter_mm=2.0,
            pin_length_mm=10.0,
        )
        assert res.feasible is True
        assert res.n_pins == 4
        assert res.min_implant_clearance_mm is not None and res.min_implant_clearance_mm >= 2.0 - 1e-9
        assert res.tripod_span_mm is not None and res.tripod_span_mm > 35.0
        assert res.tripod_area_mm2 is not None and res.tripod_area_mm2 > 200.0

    def test_infeasible_crowded_implants_and_hazards_fail_closed(self) -> None:
        arch, buccal, occ = _make_u_arch(radius_mm=18.0, half_angle_deg=60.0)
        # Pack implants tightly across the entire arch so zero 2 mm corridors remain.
        implants = [
            ImplantSolidSpec(
                site_id=f"CROWD-{i + 1}",
                platform_lps=(18.0 * math.sin(math.radians(a)), 18.0 * math.cos(math.radians(a)), 0.0),
                axis_lps=(0.0, 0.0, -1.0),
                diameter_mm=5.0,
                length_mm=12.0,
            )
            for i, a in enumerate(np.linspace(-55.0, 55.0, 12))
        ]
        res = plan_fixation_anchor_pins(arch, buccal, occ, implants, requested_pin_count=3)
        assert res.feasible is False
        assert res.status == "INFEASIBLE"
        assert res.n_pins == 0
        assert res.pins == ()
        assert "INFEASIBLE" in res.failure_reasons
        assert "IMPLANT_CLEARANCE_BLOCKED" in res.failure_reasons
        assert set(res.failure_reasons).issubset(FIXATION_PIN_PLAN_FAILURE_REASONS)

        # Now block all corridors solely via hazard points.
        res_haz = plan_fixation_anchor_pins(
            arch, buccal, occ, [], hazard_points_lps=arch, hazard_radii_mm=5.0, requested_pin_count=3
        )
        assert res_haz.feasible is False
        assert res_haz.status == "INFEASIBLE"
        assert "HAZARD_CLEARANCE_BLOCKED" in res_haz.failure_reasons

    def test_partial_reduction_from_4_to_3_and_invalid_count(self) -> None:
        # Leave exactly 3 narrow unblocked windows using large hazard spheres everywhere else.
        arch, buccal, occ = _make_u_arch(radius_mm=24.0, half_angle_deg=80.0)
        # Keep only angles near -65, 0, +65 open (block everything else with radius 6 mm).
        hazards = []
        for ang_deg in np.linspace(-80.0, 80.0, 33):
            if any(abs(ang_deg - keep) < 15.0 for keep in (-65.0, 0.0, 65.0)):
                continue
            rad = math.radians(float(ang_deg))
            hazards.append((24.0 * math.sin(rad), 24.0 * math.cos(rad), -5.0))
        res = plan_fixation_anchor_pins(
            arch, buccal, occ, [], hazard_points_lps=np.asarray(hazards), hazard_radii_mm=2.0,
            requested_pin_count=4,
        )
        assert res.feasible is True
        assert res.n_pins == 3
        assert "REQUESTED_PIN_COUNT_REDUCED" in res.warnings

        with pytest.raises(StackableGuideCADError):
            plan_fixation_anchor_pins(arch, buccal, occ, [], requested_pin_count=2)

    def test_arch_reversal_and_polymorphic_implant_specs(self) -> None:
        arch, buccal, occ = _make_u_arch()
        implants = _make_all_on_4_implants()
        dict_implants = [
            {
                "site_id": imp.site_id,
                "platform": imp.platform_lps,
                "axis": imp.axis_lps,
                "diameter": imp.diameter_mm,
                "length": imp.length_mm,
            }
            for imp in implants
        ]
        plan_objs = [
            ImplantPlan(
                implant_kind="standard",
                diameter_mm=imp.diameter_mm,
                length_mm=imp.length_mm,
                platform_lps=imp.platform_lps,
                axis_lps=imp.axis_lps,
                graft_type="none",
            )
            for imp in implants
        ]
        r_spec = plan_fixation_anchor_pins(arch, buccal, occ, implants, requested_pin_count=3)
        r_dict = plan_fixation_anchor_pins(arch, buccal, occ, dict_implants, requested_pin_count=3)
        r_plan = plan_fixation_anchor_pins(arch, buccal, occ, plan_objs, requested_pin_count=3)
        r_rev = plan_fixation_anchor_pins(arch[::-1], buccal[::-1], occ, implants, requested_pin_count=3)
        assert r_spec.tripod_span_mm is not None
        assert abs(r_dict.tripod_span_mm - r_spec.tripod_span_mm) < 1e-12
        assert abs(r_plan.tripod_span_mm - r_spec.tripod_span_mm) < 1e-12
        assert abs(r_rev.tripod_span_mm - r_spec.tripod_span_mm) < 1e-9
        assert abs(r_rev.tripod_area_mm2 - r_spec.tripod_area_mm2) < 1e-9

        # Conflicting duplicate keys must fail closed.
        with pytest.raises(StackableGuideCADError):
            plan_fixation_anchor_pins(
                arch, buccal, occ,
                [{"platform": (0, 24, 0), "platform_lps": (0, 24, 0), "axis": (0, 0, -1), "diameter": 4.0, "length": 10.0}],
            )


# =============================================================================
# 3. Anti-Rotation Key Proof Tests
# =============================================================================


class TestAntiRotationKeyProof:
    def test_asymmetric_keyed_blocks_180_and_all_symmetries(self) -> None:
        pts = [(28.0, 0.0, 0.0), (-8.0, 29.0, 0.0), (-28.0, 0.0, 0.0)]
        proof = verify_anti_rotation_key(
            pts, [4.2, 5.2, 4.2], [4.0, 5.0, 4.0], (0.0, 0.0, 1.0), tolerance_mm=0.10
        )
        assert proof.rotation_180_blocked is True
        assert proof.geometry_blocks_180 is True
        assert proof.size_key_blocks_180 is True
        assert proof.anti_rotation_verified is True
        assert proof.rotation_180_min_max_mismatch_mm > 10.0
        assert proof.mirror_reflection_blocked is True
        assert proof.unblocked_rotation_angles_deg == ()

    def test_symmetric_rectangle_fails_without_key_passes_with_key(self) -> None:
        rect = [(20.0, 10.0, 0.0), (-20.0, 10.0, 0.0), (-20.0, -10.0, 0.0), (20.0, -10.0, 0.0)]
        p_sym = verify_anti_rotation_key(
            rect, [4.2, 4.2, 4.2, 4.2], [4.0, 4.0, 4.0, 4.0], (0.0, 0.0, 1.0), tolerance_mm=0.10
        )
        assert p_sym.rotation_180_blocked is False
        assert p_sym.rotation_180_min_max_mismatch_mm < 1e-12
        assert p_sym.anti_rotation_verified is False

        p_keyed = verify_anti_rotation_key(
            rect, [5.2, 4.2, 4.2, 4.2], [5.0, 4.0, 4.0, 4.0], (0.0, 0.0, 1.0), tolerance_mm=0.10
        )
        assert p_keyed.geometry_blocks_180 is False
        assert p_keyed.size_key_blocks_180 is True
        assert p_keyed.rotation_180_blocked is True
        assert p_keyed.rotation_180_size_key_mismatch_mm is not None
        assert abs(p_keyed.rotation_180_size_key_mismatch_mm - math.hypot(40.0, 20.0)) < 1e-12
        assert p_keyed.anti_rotation_verified is True

    def test_equilateral_triangle_catches_120_240_symmetry(self) -> None:
        eq = [
            (20.0 * math.cos(math.radians(a)), 20.0 * math.sin(math.radians(a)), 0.0)
            for a in (0.0, 120.0, 240.0)
        ]
        p_eq = verify_anti_rotation_key(eq, [4.2, 4.2, 4.2], [4.0, 4.0, 4.0], (0.0, 0.0, 1.0), tolerance_mm=0.10)
        assert p_eq.rotation_180_blocked is True
        assert 120.0 in p_eq.unblocked_rotation_angles_deg
        assert 240.0 in p_eq.unblocked_rotation_angles_deg
        assert p_eq.anti_rotation_verified is False


# =============================================================================
# 4. Full 4-Tier Assembly & Cross-Contract QC Tests
# =============================================================================


class TestStackableGuideAssembly:
    def test_full_4_tier_assembly_with_cross_contract_qc(self) -> None:
        arch, buccal, occ = _make_u_arch()
        implants = _make_all_on_4_implants(platform_z_mm=-1.5, tilted=True)
        hazards, haz_polys = _make_mental_foramina_and_ians()
        bone_v, bone_f = _make_closed_arch_bone_mesh()

        cfg = StackableGuideDesignConfig(
            coupling_kind="magnet_socket",
            interlock_count=3,
            interlock_clearance_mm=0.10,
            buccal_surface_offset_mm=5.0,
            interlock_buccal_offset_mm=11.5,
            sleeve_lip_diameter_mm=7.95,
            sleeve_lip_height_mm=1.0,
        )
        asm = design_stackable_guide_assembly(
            arch, buccal, occ, implants, hazards,
            reduction_plane_z=0.0,
            include_prosthetic_pickup_tier=True,
            requested_pin_count=3,
            config=cfg,
            hazard_polylines=haz_polys,
            bone_vertices_lps=bone_v,
            bone_faces=bone_f,
            assembly_id="STK-TEST-4TIER",
        )
        assert asm.passed is True
        assert asm.status == "PASS"
        assert asm.failure_reasons == ()
        assert asm.preset_source == "bsr_observed"
        assert asm.draft_ai is True
        assert asm.clinician_approval_required is True
        assert asm.requires_doctor_confirmation is True
        assert asm.not_for_clinical_use is True
        assert asm.phi_free is True

        # Tier 1: foundation base
        t1 = asm.base_foundation_tier
        assert t1 is not None and t1.tier_index == 1
        assert len(t1.fixation_pins) == 3
        assert len(t1.pin_sleeves) == 3
        assert len(t1.interlock_sockets) == 3
        assert sum(1 for s in t1.interlock_sockets if s.is_index_key) == 1
        assert t1.min_socket_to_pin_sleeve_clearance_mm > 0.0

        # Tier 2: bone reduction cut window coplanar with z=0.0
        t2 = asm.bone_reduction_tier
        assert t2 is not None and t2.enabled is True and t2.tier_index == 2
        assert abs(t2.reduction_plane_z_mm - 0.0) < 1e-12
        for pt in t2.cut_window_inner_lps + t2.cut_window_outer_lps:
            assert abs(pt[2]) < 1e-12
        # Tilted platform (20 deg, r=2.0 mm): highest rim rises 2.0 * sin(20 deg) = 0.684040 mm
        expected_tilted_clr = 1.5 - 2.0 * math.sin(math.radians(20.0))
        assert abs(t2.min_platform_reduction_clearance_mm - expected_tilted_clr) < 1e-9

        # Tier 3: implant sleeves match ivn.guide.place_sleeve exactly & clear interlock lugs >= 2.0 mm
        t3 = asm.implant_drilling_tier
        assert t3 is not None and t3.tier_index == 3
        assert len(t3.implant_sleeves) == 4
        assert t3.min_sleeve_to_lug_clearance_mm >= 2.0 - 1e-9
        ref_sleeve_spec = SleeveSpec(
            inner_diameter_mm=cfg.sleeve_inner_diameter_mm,
            outer_diameter_mm=cfg.sleeve_outer_diameter_mm,
            height_mm=cfg.sleeve_height_mm,
            offset_mm=cfg.sleeve_offset_mm,
            lip=LipSpec(diameter_mm=7.95, height_mm=1.0),
        )
        for imp, slv in zip(implants, t3.implant_sleeves):
            placed = place_sleeve(
                ImplantPlan(
                    implant_kind="standard",
                    diameter_mm=imp.diameter_mm,
                    length_mm=imp.length_mm,
                    platform_lps=imp.platform_lps,
                    axis_lps=imp.axis_lps,
                    graft_type="none",
                ),
                ref_sleeve_spec,
            )
            assert np.allclose(slv.bottom_center_lps, placed.bottom_center_lps, atol=1e-12)
            assert np.allclose(slv.top_center_lps, placed.top_center_lps, atol=1e-12)
            assert np.allclose(slv.reference_point_lps, placed.reference_point_lps, atol=1e-12)

        # Tier 4: prosthetic pickup ports & vertical occlusal stop pins
        t4 = asm.prosthetic_pickup_tier
        assert t4 is not None and t4.enabled is True and t4.tier_index == 4
        assert len(t4.pickup_ports) == 4
        assert len(t4.occlusal_stop_pins) == 3

        # Anti-rotation key proof & interlock tolerance
        assert asm.interlock_clearance_in_spec is True
        assert 0.05 <= asm.interlock_seating_clearance_mm <= 0.15
        assert asm.anti_rotation_proof is not None and asm.anti_rotation_proof.anti_rotation_verified is True

        # Cross-contract checks
        assert asm.stackable_guide_qc_status == "PASS"
        assert asm.stackable_guide_qc_passed is True
        assert asm.stackable_guide_qc_summary["platform_rim_clearance_checked"] is True
        assert asm.fixation_pin_qc_status == "PASS"
        assert asm.fixation_pin_qc_passed is True

        # Direct independent cross-check against fixation_pin_qc
        fp_qc = evaluate_fixation_pin_qc(
            tuple(p.to_fixation_pin_qc_spec() for p in t1.fixation_pins),
            bone_vertices_lps=bone_v,
            bone_faces=bone_f,
            planned_implants=tuple(imp.to_implant_obstacle_spec() for imp in implants),
            vital_structures=haz_polys,
            thresholds=FixationPinThresholds(
                min_pin_count=3,
                min_bone_engagement_mm=2.0,
                max_lingual_protrusion_mm=2.0,
                max_entry_skive_angle_deg=45.0,
                min_implant_clearance_mm=2.0,
                min_vital_structure_clearance_mm=2.0,
                min_inter_pin_clearance_mm=3.0,
                min_pin_spread_span_mm=15.0,
            ),
            case_id="XCHK-PIN",
        )
        assert fp_qc.passed is True
        assert abs(fp_qc.min_implant_clearance_mm - asm.pin_plan.min_implant_clearance_mm) < 1e-9
        assert abs(fp_qc.min_inter_pin_clearance_mm - asm.pin_plan.min_inter_pin_clearance_mm) < 1e-9

        # Direct independent check: rotating carrier lugs 180 deg FAILS stackable_guide_qc!
        pts = np.asarray([s.socket_center_lps for s in t1.interlock_sockets])
        c = pts.mean(axis=0)
        rot180 = c + (pts - c) * np.array([-1.0, -1.0, 1.0])
        bad_anchors = [
            IndexingAnchorSpec(
                anchor_id=s.socket_id,
                base_point_lps=s.socket_center_lps,
                carrier_point_lps=tuple(float(v) for v in rot180[i]),
                axis_lps=s.axis_lps,
                nominal_radius_mm=s.lug_diameter_mm / 2.0,
                coupling_kind=s.coupling_kind,
            )
            for i, s in enumerate(t1.interlock_sockets)
        ]
        bad_sqc = evaluate_stackable_guide_assembly_qc(
            bad_anchors,
            reduction_plane=BoneReductionPlaneSpec(t2.reduction_plane_origin_lps, occ, cfg.target_restorative_space_mm),
            implant_platforms_lps=tuple(imp.platform_lps for imp in implants),
            total_stack_height_mm=asm.total_stack_height_mm,
            inter_tier_seating_gap_mm=cfg.interlock_clearance_mm,
            thresholds=StackableGuideThresholds(
                min_indexing_anchors=3,
                max_anchor_position_mismatch_mm=0.15,
                max_anchor_axis_divergence_deg=1.0,
                min_anchor_tripod_span_mm=15.0,
                min_anchor_tripod_area_mm2=25.0,
                min_reduction_plane_clearance_mm=0.0,
                max_total_stack_height_mm=cfg.max_total_stack_height_mm,
                max_seating_gap_mm=cfg.max_seating_gap_mm,
            ),
            assembly_id="STK-ROT180",
            implant_platform_axes_lps=tuple(imp.axis_lps for imp in implants),
            implant_platform_radii_mm=tuple(imp.radius_mm for imp in implants),
        )
        assert bad_sqc.passed is False
        assert "ANCHOR_MISMATCH_EXCEEDED" in bad_sqc.failure_reasons

        # Clean strict JSON payload validation
        payload = asm.to_dict()
        validate_clean_nested_payload(payload)
        encoded = json.dumps(payload, allow_nan=False)
        assert json.loads(encoded)["status"] == "PASS"

    @pytest.mark.parametrize("coupling", ("vertical_pin", "magnet_socket", "dovetail_slot"))
    def test_minimal_tiers_and_coupling_kinds(self, coupling: str) -> None:
        arch, buccal, occ = _make_u_arch()
        implants = _make_all_on_4_implants()
        cfg = StackableGuideDesignConfig(coupling_kind=coupling, interlock_count=4)
        asm = design_stackable_guide_assembly(
            arch, buccal, occ, implants,
            config=cfg,
            assembly_id=f"STK-{coupling.upper()[:4]}",
        )
        assert asm.passed is True
        assert asm.bone_reduction_tier is None
        assert asm.prosthetic_pickup_tier is None
        assert asm.fixation_pin_qc_status == "NOT_RUN_NO_BONE_MESH"
        assert asm.fixation_pin_qc_passed is None
        assert len(asm.base_foundation_tier.interlock_sockets) == 4
        assert all(s.coupling_kind == coupling for s in asm.base_foundation_tier.interlock_sockets)

    def test_se3_1000mm_full_assembly_invariance(self) -> None:
        arch, buccal, occ = _make_u_arch()
        implants = _make_all_on_4_implants(platform_z_mm=-1.5, tilted=True)
        hazards, haz_polys = _make_mental_foramina_and_ians()
        plane_origin = (0.0, 24.0, 0.0)
        bone_v, bone_f = _make_closed_arch_bone_mesh()

        cfg_se3 = StackableGuideDesignConfig(
            buccal_surface_offset_mm=5.0,
            interlock_buccal_offset_mm=11.5,
        )
        asm0 = design_stackable_guide_assembly(
            arch, buccal, occ, implants, hazards,
            reduction_plane_origin_lps=plane_origin,
            include_prosthetic_pickup_tier=True,
            config=cfg_se3,
            hazard_polylines=haz_polys,
            bone_vertices_lps=bone_v,
            bone_faces=bone_f,
            assembly_id="STK-SE3-BASE",
        )
        mat = _make_rigid_transform_1000mm(2026)
        arch_t = frames_apply(mat, arch)
        buccal_t = np.asarray([_transform_dir(mat, tuple(b)) for b in buccal], dtype=np.float64)
        occ_t = _transform_dir(mat, occ)
        implants_t = [
            ImplantSolidSpec(
                site_id=imp.site_id,
                platform_lps=_transform_pt(mat, imp.platform_lps),
                axis_lps=_transform_dir(mat, imp.axis_lps),
                diameter_mm=imp.diameter_mm,
                length_mm=imp.length_mm,
            )
            for imp in implants
        ]
        hazards_t = frames_apply(mat, hazards)
        polys_t = tuple(
            VitalPolylineObstacleSpec(
                structure_id=hp.structure_id,
                structure_kind=hp.structure_kind,
                points_lps=tuple(_transform_pt(mat, p) for p in hp.points_lps),
                safety_radius_mm=hp.safety_radius_mm,
            )
            for hp in haz_polys
        )
        bone_v_t = frames_apply(mat, bone_v)
        plane_t = _transform_pt(mat, plane_origin)

        asm1 = design_stackable_guide_assembly(
            arch_t, buccal_t, occ_t, implants_t, hazards_t,
            reduction_plane_origin_lps=plane_t,
            include_prosthetic_pickup_tier=True,
            config=cfg_se3,
            hazard_polylines=polys_t,
            bone_vertices_lps=bone_v_t,
            bone_faces=bone_f,
            assembly_id="STK-SE3-XFORM",
        )
        assert asm0.passed is True and asm1.passed is True
        assert abs(asm0.total_stack_height_mm - asm1.total_stack_height_mm) < 1e-9
        assert abs(asm0.pin_plan.tripod_span_mm - asm1.pin_plan.tripod_span_mm) < 1e-9
        assert abs(asm0.pin_plan.tripod_area_mm2 - asm1.pin_plan.tripod_area_mm2) < 1e-8
        assert abs(asm0.pin_plan.min_implant_clearance_mm - asm1.pin_plan.min_implant_clearance_mm) < 1e-9
        assert abs(asm0.pin_plan.min_hazard_clearance_mm - asm1.pin_plan.min_hazard_clearance_mm) < 1e-9
        assert abs(
            asm0.bone_reduction_tier.min_platform_reduction_clearance_mm
            - asm1.bone_reduction_tier.min_platform_reduction_clearance_mm
        ) < 1e-9
        assert abs(
            asm0.implant_drilling_tier.min_sleeve_to_lug_clearance_mm
            - asm1.implant_drilling_tier.min_sleeve_to_lug_clearance_mm
        ) < 1e-9
        assert abs(
            asm0.anti_rotation_proof.rotation_180_min_max_mismatch_mm
            - asm1.anti_rotation_proof.rotation_180_min_max_mismatch_mm
        ) < 1e-9

    def test_tilted_seating_axis_keeps_datum_and_cut_plane_coplanar(self) -> None:
        arch, buccal, occ = _make_u_arch()
        implants = _make_all_on_4_implants(platform_z_mm=-1.5)
        tilt_rad = math.radians(10.0)
        seat = (math.sin(tilt_rad), 0.0, math.cos(tilt_rad))

        # z=0.0 slices through the 10-deg tilted Tier 1 datum/sockets -> must fail closed.
        asm_cut_t1 = design_stackable_guide_assembly(
            arch, buccal, occ, implants,
            seating_axis_lps=seat,
            reduction_plane_origin_lps=(0.0, 24.0, 0.0),
            assembly_id="STK-TILT-CUT-T1",
        )
        assert asm_cut_t1.passed is False
        assert "BONE_REDUCTION_CLEARANCE_VIOLATION" in asm_cut_t1.failure_reasons
        assert "REDUCTION_PLANE_BELOW_TIER1_DATUM" in asm_cut_t1.warnings

        # Reduction plane at z=4.0 still slices below the 10-deg tilted Tier 1 datum and window
        # vertices regardless of tangential origin shift along Z=4.0.
        asm_z4_a = design_stackable_guide_assembly(
            arch, buccal, occ, implants,
            seating_axis_lps=seat,
            reduction_plane_origin_lps=(0.0, 24.0, 4.0),
            assembly_id="STK-TILT-Z4-A",
        )
        asm_z4_b = design_stackable_guide_assembly(
            arch, buccal, occ, implants,
            seating_axis_lps=seat,
            reduction_plane_origin_lps=(-30.0, 24.0, 4.0),
            assembly_id="STK-TILT-Z4-B",
        )
        assert asm_z4_a.passed is False and asm_z4_b.passed is False
        assert "BONE_REDUCTION_CLEARANCE_VIOLATION" in asm_z4_a.failure_reasons
        assert "BONE_REDUCTION_CLEARANCE_VIOLATION" in asm_z4_b.failure_reasons
        assert abs(
            asm_z4_a.bone_reduction_tier.cut_window_offset_from_datum_mm
            - asm_z4_b.bone_reduction_tier.cut_window_offset_from_datum_mm
        ) < 1e-12

        # Reduction plane truly above the tilted Tier 1 datum, window, and socket rims passes
        # with strict coplanarity and tangential origin-shift invariance.
        asm = design_stackable_guide_assembly(
            arch, buccal, occ, implants,
            seating_axis_lps=seat,
            reduction_plane_origin_lps=(0.0, 24.0, 12.0),
            assembly_id="STK-TILT-SEAT",
        )
        asm_shifted = design_stackable_guide_assembly(
            arch, buccal, occ, implants,
            seating_axis_lps=seat,
            reduction_plane_origin_lps=(-30.0, 24.0, 12.0),
            assembly_id="STK-TILT-SEAT",
        )
        assert asm.passed is True and asm_shifted.passed is True
        t1 = asm.base_foundation_tier
        datum = np.asarray(t1.mating_datum_origin_lps)
        s_vec = np.asarray(asm.seating_axis_lps)
        for sock in t1.interlock_sockets:
            off = abs(float((np.asarray(sock.socket_center_lps) - datum) @ s_vec))
            assert off < 1e-12
        band_in = np.asarray(t1.arch_band_inner_lps)
        band_out = np.asarray(t1.arch_band_outer_lps)
        assert float(np.ptp((band_in - band_in[0]) @ s_vec)) < 1e-12
        assert float(np.ptp((band_out - band_out[0]) @ s_vec)) < 1e-12
        t2 = asm.bone_reduction_tier
        p_orig = np.asarray(t2.reduction_plane_origin_lps)
        o_vec = np.asarray(occ)
        for pt in t2.cut_window_inner_lps + t2.cut_window_outer_lps:
            assert abs(float((np.asarray(pt) - p_orig) @ o_vec)) < 1e-12
            assert float((np.asarray(pt) - datum) @ s_vec) > 0.0
        assert abs(t2.cut_window_offset_from_datum_mm - asm_shifted.bone_reduction_tier.cut_window_offset_from_datum_mm) < 1e-12
        assert abs(t2.tier_height_mm - asm_shifted.bone_reduction_tier.tier_height_mm) < 1e-12
        assert abs(asm.total_stack_height_mm - asm_shifted.total_stack_height_mm) < 1e-12


# =============================================================================
# 5. Failure Modes, Adversarial Inputs, Zero-PHI & Governance/AST Hygiene
# =============================================================================


class TestFailureModesAndGovernance:
    def test_interlock_clearance_out_of_range_fails(self) -> None:
        arch, buccal, occ = _make_u_arch()
        implants = _make_all_on_4_implants()
        for bad_clr in (0.02, 0.25):
            cfg = StackableGuideDesignConfig(interlock_clearance_mm=bad_clr)
            asm = design_stackable_guide_assembly(arch, buccal, occ, implants, config=cfg)
            assert asm.passed is False
            assert asm.interlock_clearance_in_spec is False
            assert "INTERLOCK_CLEARANCE_OUT_OF_RANGE" in asm.failure_reasons

    def test_tilted_rim_protrusion_above_reduction_plane_caught(self) -> None:
        arch, buccal, occ = _make_u_arch()
        # Platform centre is 0.4 mm BELOW z=0, but tilted 20 deg with r=2.0 mm -> rim rises +0.684 mm -> +0.284 mm ABOVE plane!
        implants = _make_all_on_4_implants(platform_z_mm=-0.4, tilted=True)
        asm = design_stackable_guide_assembly(arch, buccal, occ, implants, reduction_plane_z=0.0)
        assert asm.passed is False
        assert "BONE_REDUCTION_CLEARANCE_VIOLATION" in asm.failure_reasons
        assert asm.bone_reduction_tier.min_platform_reduction_clearance_mm < 0.0

    def test_stack_height_and_sleeve_lug_collision_fail(self) -> None:
        arch, buccal, occ = _make_u_arch()
        implants = _make_all_on_4_implants()
        asm_tall = design_stackable_guide_assembly(
            arch, buccal, occ, implants,
            config=StackableGuideDesignConfig(max_total_stack_height_mm=10.0),
        )
        assert asm_tall.passed is False
        assert "STACK_HEIGHT_BUDGET_EXCEEDED" in asm_tall.failure_reasons

        asm_col = design_stackable_guide_assembly(
            arch, buccal, occ, implants,
            config=StackableGuideDesignConfig(interlock_buccal_offset_mm=3.5, interlock_max_buccal_offset_mm=4.0),
        )
        assert asm_col.passed is False
        assert "SLEEVE_TO_LUG_COLLISION" in asm_col.failure_reasons
        assert set(asm_col.failure_reasons).issubset(STACKABLE_ASSEMBLY_FAILURE_REASONS)

    def test_tampered_caller_pin_plan_colliding_with_implant_fails(self) -> None:
        arch, buccal, occ = _make_u_arch()
        implants = _make_all_on_4_implants()
        # Plan pins with ZERO implants so pins collide when passed against implants.
        empty_plan = plan_fixation_anchor_pins(arch, buccal, occ, [], requested_pin_count=3)
        assert empty_plan.feasible is True
        # Force a guaranteed collision by placing an implant right onto pin #1's bone entry.
        pin0 = empty_plan.pins[0]
        colliding_implants = [
            ImplantSolidSpec("IMP-HIT", pin0.bone_entry_lps, (0.0, 0.0, -1.0), 4.0, 10.0),
        ] + implants
        asm = design_stackable_guide_assembly(
            arch, buccal, occ, colliding_implants, fixation_pin_plan=empty_plan
        )
        assert asm.passed is False
        assert "PIN_PLAN_INFEASIBLE" in asm.failure_reasons

    def test_zero_echo_phi_and_malformed_inputs(self) -> None:
        arch, buccal, occ = _make_u_arch()
        implants = _make_all_on_4_implants()

        class EvilStr(str):
            pass

        for bad_id in ("PatientName", "0912345678", "image_position_patient_mm", EvilStr("OK-ID")):
            with pytest.raises(StackableGuideCADError) as exc_info:
                design_stackable_guide_assembly(arch, buccal, occ, implants, assembly_id=bad_id)
            if bad_id != "OK-ID":
                assert str(bad_id) not in str(exc_info.value)

        # Reject bool, NaN, Inf, 1e200 overflow, conflicting plane args, half bone mesh.
        with pytest.raises(StackableGuideCADError):
            ImplantSolidSpec("IMP-1", (True, 0.0, 0.0), (0.0, 0.0, -1.0), 4.0, 10.0)
        with pytest.raises(StackableGuideCADError):
            ImplantSolidSpec("IMP-1", (float("nan"), 0.0, 0.0), (0.0, 0.0, -1.0), 4.0, 10.0)
        with pytest.raises(StackableGuideCADError):
            cylinder_pair_distance_mm((1e200, 0, 0), (0, 0, 1), 10.0, 1.0, (0, 0, 0), (0, 0, 1), 10.0, 1.0)
        with pytest.raises(StackableGuideCADError):
            design_stackable_guide_assembly(
                arch, buccal, occ, implants,
                reduction_plane_z=0.0,
                reduction_plane_origin_lps=(0.0, 24.0, 0.0),
            )
        bone_v, _ = _make_closed_arch_bone_mesh()
        with pytest.raises(StackableGuideCADError):
            design_stackable_guide_assembly(arch, buccal, occ, implants, bone_vertices_lps=bone_v)

    def test_py39_ast_imports_and_no_bare_except(self) -> None:
        assert Path(ivn.__file__).resolve().parents[1] == REPO_ROOT
        source = MODULE_PATH.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(MODULE_PATH), feature_version=(3, 9))

        forbidden_prefixes = ("PyQt", "PySide", "qt", "vtk", "slicer", "urllib", "requests", "http", "socket")
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not any(alias.name.startswith(p) for p in forbidden_prefixes), alias.name
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not any(node.module.startswith(p) for p in forbidden_prefixes), node.module
            elif isinstance(node, ast.ExceptHandler):
                assert node.type is not None, "Bare except forbidden"
                assert not (len(node.body) == 1 and isinstance(node.body[0], ast.Pass)), "except: pass forbidden"

    def test_bsr_oss_parity_checks_and_references(self) -> None:
        arch, buccal, occ = _make_u_arch()
        implants = _make_all_on_4_implants()

        # 1. Default reference_alignment passes zero-PHI nested payload & JSON checks.
        asm_ok = design_stackable_guide_assembly(arch, buccal, occ, implants, assembly_id="STK-BSR-OSS")
        assert asm_ok.passed is True
        assert asm_ok.implant_drilling_tier.all_sleeves_connected_to_base is True
        payload = asm_ok.to_dict()
        refs = payload["reference_alignment"]
        assert "bsr_observed" in refs and "oss_clean_room" in refs and "ivn_presets" in refs
        validate_clean_nested_payload(payload)
        assert json.loads(json.dumps(payload, allow_nan=False))["assembly_id"] == "STK-BSR-OSS"

        # 2. Slicer-FSP Sleeveless.json pin sleeve geometry (ID=2.5, OD=6.0, H=6.0) + BSR drill tip 0.7 / DenCT overshoot 2.0.
        cfg_fsp = StackableGuideDesignConfig(
            pin_diameter_mm=2.0,
            pin_sleeve_clearance_mm=0.25,
            pin_sleeve_wall_mm=1.75,
            pin_sleeve_to_bone_offset_mm=6.0,
            pin_drill_tip_overextend_mm=2.0,
            buccal_surface_offset_mm=5.0,
        )
        asm_fsp = design_stackable_guide_assembly(arch, buccal, occ, implants, config=cfg_fsp)
        assert asm_fsp.passed is True
        ps0 = asm_fsp.base_foundation_tier.pin_sleeves[0]
        assert abs(ps0.inner_diameter_mm - 2.5) < 1e-12
        assert abs(ps0.outer_diameter_mm - 6.0) < 1e-12
        assert abs(ps0.height_mm - 6.0) < 1e-12
        assert asm_fsp.base_foundation_tier.fixation_pins[0].drill_tip_overextend_mm == 2.0

        # 3. Dental-CBCT-Viewer guideValidate.ts adjacent bore collision vs guide_bridge_strength_qc thin web warning.
        imp_collide = [
            ImplantSolidSpec("IMP-A", (-2.0, 24.0, -1.5), (0.0, 0.0, -1.0), 4.0, 10.0),
            ImplantSolidSpec("IMP-B", (2.0, 24.0, -1.5), (0.0, 0.0, -1.0), 4.0, 10.0),
        ]
        asm_ss_hit = design_stackable_guide_assembly(arch, buccal, occ, imp_collide)
        assert asm_ss_hit.passed is False
        assert "SLEEVE_TO_SLEEVE_COLLISION" in asm_ss_hit.failure_reasons

        # Gap = 7.75 - 6.95 = 0.80 mm (< 1.2 mm bridge web warning, > 0 mm non-colliding).
        imp_thin_web = [
            ImplantSolidSpec("IMP-A", (-3.875, 24.0, -1.5), (0.0, 0.0, -1.0), 4.0, 10.0),
            ImplantSolidSpec("IMP-B", (3.875, 24.0, -1.5), (0.0, 0.0, -1.0), 4.0, 10.0),
        ]
        asm_thin = design_stackable_guide_assembly(arch, buccal, occ, imp_thin_web)
        assert "INTER_SLEEVE_BRIDGE_THIN" in asm_thin.warnings
        assert "SLEEVE_TO_SLEEVE_COLLISION" not in asm_thin.failure_reasons

        # 4. Disconnected off-arch housing (guideBuilder.ts isHousingConnectedToBase) & printability warnings.
        imp_far = [ImplantSolidSpec("IMP-FAR", (0.0, 60.0, -1.5), (0.0, 0.0, -1.0), 4.0, 10.0)]
        asm_far = design_stackable_guide_assembly(arch, buccal, occ, imp_far)
        assert asm_far.implant_drilling_tier.all_sleeves_connected_to_base is False
        assert "DISCONNECTED_SLEEVE_HOUSING" in asm_far.warnings

        cfg_warn = StackableGuideDesignConfig(
            pin_diameter_mm=1.4,
            pin_sleeve_clearance_mm=0.1,
            pin_sleeve_wall_mm=0.8,
            base_wall_thickness_mm=0.8,
        )
        asm_warn = design_stackable_guide_assembly(arch, buccal, occ, implants, config=cfg_warn)
        assert "THIN_BASE_WALL" in asm_warn.warnings
        assert "THIN_PIN_SLEEVE_WALL" in asm_warn.warnings
        assert "NARROW_PIN_CHANNEL" in asm_warn.warnings

    def test_adversarial_preaudit_regressions(self) -> None:
        from ivn.stackable_guide_cad import (
            FixationPinPlanResult,
            PlannedFixationPin,
            _cylinder_support_local,
        )

        # 1. Anti-rotation catches 72-deg pentagon & 45-deg octagon; passes when keyed.
        pent = [(20.0 * math.cos(math.radians(72 * i)), 20.0 * math.sin(math.radians(72 * i)), 0.0) for i in range(5)]
        p_pent = verify_anti_rotation_key(pent, [4.2] * 5, [4.0] * 5, (0.0, 0.0, 1.0), tolerance_mm=0.10)
        assert p_pent.anti_rotation_verified is False
        assert any(abs(a - 72.0) < 1e-3 for a in p_pent.unblocked_rotation_angles_deg)
        # Single-keyed regular pentagon blocks all rotations but still has a mirror axis through the key.
        p_kpent = verify_anti_rotation_key(
            pent, [5.2, 4.2, 4.2, 4.2, 4.2], [5.0, 4.0, 4.0, 4.0, 4.0], (0.0, 0.0, 1.0), tolerance_mm=0.10
        )
        assert p_kpent.rotation_180_blocked is True
        assert p_kpent.unblocked_rotation_angles_deg == ()
        assert p_kpent.mirror_reflection_blocked is False
        assert p_kpent.anti_rotation_verified is False
        # Asymmetric double-keyed regular pentagon breaks both rotations and mirror reflections.
        p_dkpent = verify_anti_rotation_key(
            pent, [5.2, 5.7, 4.2, 4.2, 4.2], [5.0, 5.5, 4.0, 4.0, 4.0], (0.0, 0.0, 1.0), tolerance_mm=0.10
        )
        assert p_dkpent.mirror_reflection_blocked is True
        assert p_dkpent.anti_rotation_verified is True
        octa = [(20.0 * math.cos(math.radians(45 * i)), 20.0 * math.sin(math.radians(45 * i)), 0.0) for i in range(8)]
        p_octa = verify_anti_rotation_key(octa, [4.2] * 8, [4.0] * 8, (0.0, 0.0, 1.0), tolerance_mm=0.10)
        assert p_octa.anti_rotation_verified is False
        assert any(abs(a - 45.0) < 1e-3 for a in p_octa.unblocked_rotation_angles_deg)

        # 2. SE(3)-invariant exact mirror check (rotated rectangle stays mirror-unblocked at 7.5 deg & 3D SE(3)).
        rect = [(20.0, 10.0, 0.0), (-20.0, 10.0, 0.0), (-20.0, -10.0, 0.0), (20.0, -10.0, 0.0)]
        mat = _make_rigid_transform_1000mm(777)
        rect_se3 = [_transform_pt(mat, p) for p in rect]
        p_rect_se3 = verify_anti_rotation_key(rect_se3, [4.2] * 4, [4.0] * 4, _transform_dir(mat, (0, 0, 1)), tolerance_mm=0.10)
        assert p_rect_se3.mirror_reflection_blocked is False
        assert p_rect_se3.mirror_min_max_mismatch_mm < 1e-9

        # 3. Fake size key (4.15 <= 4.20) is NOT reported as a size index key; undersized socket & generator rejected.
        pts3 = [(28.0, 0.0, 0.0), (-8.0, 29.0, 0.0), (-28.0, 0.0, 0.0)]
        p_fake = verify_anti_rotation_key(pts3, [4.2, 4.35, 4.2], [4.0, 4.15, 4.0], (0, 0, 1), tolerance_mm=0.10)
        assert p_fake.has_size_index_key is False
        assert p_fake.size_key_blocks_180 is False
        with pytest.raises(StackableGuideCADError):
            verify_anti_rotation_key(pts3, [3.8, 4.2, 4.2], [4.0, 4.0, 4.0], (0, 0, 1), tolerance_mm=0.10)
        with pytest.raises(StackableGuideCADError):
            verify_anti_rotation_key(pts3, (d for d in [4.2, 5.2, 4.2]), [4.0, 5.0, 4.0], (0, 0, 1), tolerance_mm=0.10)

        # 4. Optimal 2D shift-seating caught at 180 deg.
        pts_shift = [(20.0, 0.0, 0.0), (-20.0, 0.0, 0.0), (0.0, 0.10, 0.0)]
        p_shift = verify_anti_rotation_key(pts_shift, [4.2] * 3, [4.0] * 3, (0, 0, 1), tolerance_mm=0.10)
        assert abs(p_shift.rotation_180_min_max_mismatch_mm - 0.10) < 1e-9
        assert p_shift.rotation_180_blocked is False

        # 5. Caller-supplied pin plan re-verified against hazards, IAN polylines, inter-pin spacing, and PHI.
        arch, buccal, occ = _make_u_arch()
        implants = _make_all_on_4_implants()
        clean_plan = plan_fixation_anchor_pins(arch, buccal, occ, implants, requested_pin_count=3)
        p0 = clean_plan.pins[0]
        assert design_stackable_guide_assembly(
            arch, buccal, occ, implants,
            hazard_points_lps=[p0.bone_entry_lps], hazard_radii_mm=1.0, fixation_pin_plan=clean_plan,
        ).passed is False
        poly_hit = VitalPolylineObstacleSpec("IAN-HIT", "ian_canal", (p0.bone_entry_lps, p0.tip_point_lps), 1.0)
        assert design_stackable_guide_assembly(
            arch, buccal, occ, implants, hazard_polylines=(poly_hit,), fixation_pin_plan=clean_plan,
        ).passed is False
        bad_phi = PlannedFixationPin(
            "PatientName", p0.station_label, p0.station_u, 0.0,
            p0.bone_entry_lps, p0.entry_point_lps, p0.tip_point_lps, p0.axis_entry_to_tip_lps,
            p0.pin_diameter_mm, p0.pin_length_mm, p0.sleeve_to_bone_offset_mm, p0.drill_tip_overextend_mm,
            p0.min_implant_clearance_mm, None,
        )
        forged_plan = FixationPinPlanResult(
            "FORGED", "FEASIBLE", True, 3, 3, (bad_phi, clean_plan.pins[1], clean_plan.pins[2]),
            5.0, None, 5.0, 35.0, 200.0, 2.0, 2.0, 3.0, 3, 3, (), (),
        )
        with pytest.raises(StackableGuideCADError) as exc_info:
            design_stackable_guide_assembly(arch, buccal, occ, implants, fixation_pin_plan=forged_plan)
        assert "PatientName" not in str(exc_info.value)

        # 6. Pin-sleeve overlap, interlock socket overlap, Tier 2 below datum, lingual disconnect, bone mesh fail-closed.
        tp1 = PlannedFixationPin("PIN-1", "anterior_midline", 0.465, 0.0, (-2.5, 24.0, -5.0), (-2.5, 26.0, -5.0), (-2.5, 14.0, -5.0), (0.0, -1.0, 0.0), 2.0, 10.0, 2.0, 0.0, 5.0, None)
        tp2 = PlannedFixationPin("PIN-2", "anterior_midline", 0.535, 0.0, (2.5, 24.0, -5.0), (2.5, 26.0, -5.0), (2.5, 14.0, -5.0), (0.0, -1.0, 0.0), 2.0, 10.0, 2.0, 0.0, 5.0, None)
        tp3 = clean_plan.pins[2]
        t_plan = FixationPinPlanResult("TIGHT", "FEASIBLE", True, 3, 3, (tp1, tp2, tp3), 5.0, None, 3.0, 36.0, 200.0, 2.0, 2.0, 3.0, 3, 3, (), ())
        asm_ps = design_stackable_guide_assembly(
            arch, buccal, occ, [ImplantSolidSpec("IMP-1", (0.0, 24.0, 6.0), (0, 0, -1), 4.0, 6.0)], fixation_pin_plan=t_plan
        )
        assert asm_ps.passed is False and "PIN_SLEEVE_OVERLAP" in asm_ps.warnings
        assert "PIN_DETACHED_FROM_ARCH_FOUNDATION" not in asm_ps.warnings

        asm_sock = design_stackable_guide_assembly(
            arch, buccal, occ, [ImplantSolidSpec("IMP-1", (0.0, 24.0, -1.5), (0, 0, -1), 4.0, 10.0)],
            config=StackableGuideDesignConfig(
                interlock_count=8, interlock_buccal_offset_mm=12.0, interlock_max_buccal_offset_mm=20.0,
                interlock_lug_diameter_mm=12.0,
            ),
        )
        assert asm_sock.passed is False and "INTERLOCK_SOCKET_OVERLAP" in asm_sock.warnings

        asm_ling = design_stackable_guide_assembly(
            arch, buccal, occ, [ImplantSolidSpec("IMP-LING", (0.0, 12.0, -1.5), (0, 0, -1), 4.0, 10.0)]
        )
        assert asm_ling.implant_drilling_tier.all_sleeves_connected_to_base is False
        assert "DISCONNECTED_SLEEVE_HOUSING" in asm_ling.warnings

        asm_ext = design_stackable_guide_assembly(
            arch, buccal, occ, implants,
            config=StackableGuideDesignConfig(pin_sleeve_to_bone_offset_mm=0.5, interlock_socket_wall_mm=0.5),
        )
        assert "PIN_SLEEVE_EXTENDS_PAST_ENTRY" in asm_ext.warnings
        assert "THIN_SOCKET_WALL" in asm_ext.warnings

        # Bone mesh topology fail-closed (open & inverted volume) + lingual overpenetration.
        bone_v, bone_f = _make_closed_arch_bone_mesh()
        asm_open = design_stackable_guide_assembly(
            arch, buccal, occ, implants,
            config=StackableGuideDesignConfig(buccal_surface_offset_mm=5.0),
            bone_vertices_lps=bone_v, bone_faces=bone_f[:-1],
        )
        assert asm_open.passed is False and "FIXATION_PIN_QC_FAILED" in asm_open.failure_reasons
        asm_inv = design_stackable_guide_assembly(
            arch, buccal, occ, implants,
            config=StackableGuideDesignConfig(buccal_surface_offset_mm=5.0),
            bone_vertices_lps=bone_v, bone_faces=bone_f[:, ::-1].copy(),
        )
        assert asm_inv.passed is False and "MESH_TOPOLOGY_INVALID" in asm_inv.fixation_pin_qc_reasons
        asm_over = design_stackable_guide_assembly(
            arch, buccal, occ, implants,
            config=StackableGuideDesignConfig(buccal_surface_offset_mm=5.0, pin_length_mm=15.0),
            bone_vertices_lps=bone_v, bone_faces=bone_f,
        )
        assert asm_over.passed is False and "LINGUAL_CORTEX_OVERPENETRATION" in asm_over.fixation_pin_qc_reasons

        # 7. Sweep DoS bound, subclass rejection, and near-parallel _cylinder_support_local accuracy.
        with pytest.raises(StackableGuideCADError):
            StackableGuideDesignConfig(interlock_buccal_step_mm=1e-4)

        class EvilImplant(ImplantSolidSpec):
            pass

        with pytest.raises(StackableGuideCADError):
            EvilImplant("IMP-E", (0, 24, 0), (0, 0, -1), 4.0, 10.0)

        u = np.array([0.72411104, 0.33380388, 0.60352147], dtype=np.float64)
        u /= np.linalg.norm(u)
        d_near = -u + np.array([3.0e-13, -4.0e-13, 1.0e-13], dtype=np.float64)
        d_near /= np.linalg.norm(d_near)
        sup = _cylinder_support_local(d_near, u, 19.8, 3.1)
        assert abs(float(sup @ u)) < 1e-12

        # 8. Test skew pair regression (disjoint cylinders; upstream fixation_pin_qc false-collides on this case).
        d_skew = cylinder_pair_distance_mm(
            (-3.81262553, 7.88852626, -2.11841014), (-0.62995642, -0.07852618, -0.77265034), 0.7945677336809849, 1.2241485860072279,
            (0.10323474, 7.54430539, 3.45521797), (0.34269, -0.66917604, -0.65936863), 3.6472586710522847, 0.6146756983334463,
        )
        assert abs(d_skew - 5.42633233321016) < 1e-10

        # 9. Verify mirror_min_max_mismatch_mm is strictly SE(3) invariant on full assembly.
        asm_base = design_stackable_guide_assembly(arch, buccal, occ, implants)
        asm_se3 = design_stackable_guide_assembly(
            frames_apply(mat, arch),
            np.asarray([_transform_dir(mat, tuple(b)) for b in buccal], dtype=np.float64),
            _transform_dir(mat, occ),
            [ImplantSolidSpec(i.site_id, _transform_pt(mat, i.platform_lps), _transform_dir(mat, i.axis_lps), i.diameter_mm, i.length_mm) for i in implants],
        )
        assert abs(
            asm_base.anti_rotation_proof.mirror_min_max_mismatch_mm
            - asm_se3.anti_rotation_proof.mirror_min_max_mismatch_mm
        ) < 1e-9

        # 10. Py3.9 AST & zero bare-except/except:pass check on the test file itself.
        test_tree = ast.parse(Path(__file__).read_text(encoding="utf-8"), filename=str(Path(__file__)), feature_version=(3, 9))
        for node in ast.walk(test_tree):
            if isinstance(node, ast.ExceptHandler):
                assert node.type is not None
                assert not (len(node.body) == 1 and isinstance(node.body[0], ast.Pass))


# =============================================================================
# 6. Codex R2 Independent Audit Counterexample Regressions (P1-01 .. P1-10)
# =============================================================================


class TestCodexR2Regressions:
    def test_p1_01_caller_plan_metadata_phi_and_stale_measurements(self) -> None:
        from dataclasses import replace

        arch, buccal, occ = _make_u_arch()
        implants = _make_all_on_4_implants()
        plan = plan_fixation_anchor_pins(arch, buccal, occ, implants)
        mid = plan.pins[1]

        bad_plans = [
            replace(plan, case_id="PatientName"),
            replace(plan, warnings=("HounsfieldUnit",)),
            replace(plan, warnings=("REQUESTED_PIN_COUNT_REDUCED",)),
            replace(plan, status="INFEASIBLE"),
            replace(plan, failure_reasons=("INFEASIBLE",)),
            replace(plan, frame="RAS"),
            replace(plan, units="cm"),
            replace(plan, evidence_tier="MEASURED"),
            replace(plan, review_mode="approved"),
            replace(plan, draft_ai=False),
            replace(plan, clinician_approval_required=False),
            replace(plan, requires_doctor_confirmation=False),
            replace(plan, not_for_clinical_use=False),
            replace(plan, phi_free=False),
            replace(plan, n_candidates_feasible=plan.n_candidates_evaluated + 1),
            replace(plan, pins=list(plan.pins)),  # type: ignore[arg-type]
        ]
        for bad_plan in bad_plans:
            with pytest.raises(StackableGuideCADError) as exc_info:
                design_stackable_guide_assembly(arch, buccal, occ, implants, fixation_pin_plan=bad_plan)
            msg = str(exc_info.value)
            assert "PatientName" not in msg
            assert "HounsfieldUnit" not in msg

        # Also rejected on the early failure path before any warnings escape.
        for bad_early in (replace(plan, case_id="PatientName"), replace(plan, warnings=("HounsfieldUnit",))):
            with pytest.raises(StackableGuideCADError) as exc_info:
                design_stackable_guide_assembly(
                    arch, buccal, occ, implants,
                    hazard_points_lps=[mid.bone_entry_lps],
                    fixation_pin_plan=bad_early,
                )
            assert "PatientName" not in str(exc_info.value)
            assert "HounsfieldUnit" not in str(exc_info.value)

        # Stale numeric measurement (999.0) is discarded and recomputed against actual geometry.
        stale_plan = replace(
            plan,
            min_implant_clearance_mm=999.0,
            pins=tuple(replace(pin, min_implant_clearance_mm=999.0, min_hazard_clearance_mm=888.0) for pin in plan.pins),
        )
        asm = design_stackable_guide_assembly(arch, buccal, occ, implants, fixation_pin_plan=stale_plan)
        assert asm.passed is True
        assert abs(asm.pin_plan.min_implant_clearance_mm - plan.min_implant_clearance_mm) < 1e-12
        assert asm.pin_plan.min_implant_clearance_mm < 10.0
        assert asm.pin_plan.min_hazard_clearance_mm is None
        assert all(pin.min_hazard_clearance_mm is None for pin in asm.pin_plan.pins)
        assert asm.to_dict()["pin_plan"]["min_implant_clearance_mm"] == asm.pin_plan.min_implant_clearance_mm

    def test_p1_02_caller_mutation_after_check_cannot_alter_snapshot(self) -> None:
        from dataclasses import replace

        arch, buccal, occ = _make_u_arch()
        implants = _make_all_on_4_implants()
        plan = plan_fixation_anchor_pins(arch, buccal, occ, implants)
        mid = plan.pins[1]
        entry = list(mid.entry_point_lps)
        bone_e = list(mid.bone_entry_lps)
        tip = list(mid.tip_point_lps)
        mut_plan = replace(
            plan,
            pins=(
                plan.pins[0],
                replace(mid, entry_point_lps=entry, bone_entry_lps=bone_e, tip_point_lps=tip),
                plan.pins[2],
            ),
        )
        hazard = (3.1, 21.0, -5.0)
        asm = design_stackable_guide_assembly(
            arch, buccal, occ, implants,
            hazard_points_lps=[hazard],
            fixation_pin_plan=mut_plan,
        )
        assert asm.passed is True
        before = asm.to_dict()
        entry[:] = [3.1, 21.0, -5.0]
        bone_e[:] = [3.1, 21.0, -5.0]
        tip[:] = [3.1, 21.0, -5.0]
        after = asm.to_dict()
        assert after == before
        assert asm.pin_plan.pins[1].entry_point_lps != hazard
        assert asm.base_foundation_tier.fixation_pins[1].entry_point_lps != hazard

    def test_p1_03_detached_fixation_plan_rejected_for_wrong_arch(self) -> None:
        from dataclasses import replace
        from ivn.stackable_guide_cad import FixationPinPlanResult, PlannedFixationPin

        arch, buccal, occ = _make_u_arch()
        implants = _make_all_on_4_implants()
        plan = plan_fixation_anchor_pins(arch, buccal, occ, implants)
        shift = np.array([100.0, 0.0, 0.0], dtype=np.float64)
        detached = replace(
            plan,
            pins=tuple(
                replace(
                    pin,
                    entry_point_lps=tuple(float(v) for v in np.asarray(pin.entry_point_lps) + shift),
                    bone_entry_lps=tuple(float(v) for v in np.asarray(pin.bone_entry_lps) + shift),
                    tip_point_lps=tuple(float(v) for v in np.asarray(pin.tip_point_lps) + shift),
                )
                for pin in plan.pins
            ),
        )
        asm_det = design_stackable_guide_assembly(arch, buccal, occ, implants, fixation_pin_plan=detached)
        assert asm_det.passed is False
        assert "PIN_PLAN_INFEASIBLE" in asm_det.failure_reasons
        assert "PIN_DETACHED_FROM_ARCH_FOUNDATION" in asm_det.warnings

        # Small vertical shift or outward-flipped axis also fails closed.
        z_shift = np.array([0.0, 0.0, 5.0], dtype=np.float64)
        z_plan = replace(
            plan,
            pins=tuple(
                replace(
                    pin,
                    entry_point_lps=tuple(float(v) for v in np.asarray(pin.entry_point_lps) + z_shift),
                    bone_entry_lps=tuple(float(v) for v in np.asarray(pin.bone_entry_lps) + z_shift),
                    tip_point_lps=tuple(float(v) for v in np.asarray(pin.tip_point_lps) + z_shift),
                )
                for pin in plan.pins
            ),
        )
        assert design_stackable_guide_assembly(arch, buccal, occ, implants, fixation_pin_plan=z_plan).passed is False

        # Control: parallel anterior pin sleeves OD 5.2 spaced 5.18 / 5.20 fail, 5.22 passes.
        for sp, exp_pass in ((5.18, False), (5.20, False), (5.22, True)):
            tp1 = PlannedFixationPin("PIN-1", "anterior_midline", 0.5, 0.0, (-sp / 2, 24.0, -5.0), (-sp / 2, 26.0, -5.0), (-sp / 2, 14.0, -5.0), (0.0, -1.0, 0.0), 2.0, 10.0, 2.0, 0.0, 5.0, None)
            tp2 = PlannedFixationPin("PIN-2", "anterior_midline", 0.5, 0.0, (sp / 2, 24.0, -5.0), (sp / 2, 26.0, -5.0), (sp / 2, 14.0, -5.0), (0.0, -1.0, 0.0), 2.0, 10.0, 2.0, 0.0, 5.0, None)
            tp_plan = FixationPinPlanResult("CTRL", "FEASIBLE", True, 3, 3, (tp1, tp2, plan.pins[2]), 5.0, None, 3.0, 30.0, 100.0, 2.0, 2.0, 3.0, 3, 3, (), ())
            asm_ctrl = design_stackable_guide_assembly(
                arch, buccal, occ, [ImplantSolidSpec("IMP-1", (0.0, 24.0, 6.0), (0.0, 0.0, -1.0), 4.0, 6.0)],
                fixation_pin_plan=tp_plan,
            )
            assert asm_ctrl.passed is exp_pass
            if not exp_pass:
                assert "PIN_SLEEVE_OVERLAP" in asm_ctrl.warnings

    def test_p1_04_zero_minimum_clearance_still_vetoes_penetration(self) -> None:
        arch, buccal, occ = _make_u_arch()
        implants = _make_all_on_4_implants()
        plan = plan_fixation_anchor_pins(arch, buccal, occ, implants)

        # Whole candidate region inside 40 mm hazard sphere with min_hazard_clearance_mm=0.0.
        r_sphere = plan_fixation_anchor_pins(
            arch, buccal, occ, implants, [(0.0, 0.0, -5.0)],
            hazard_radii_mm=40.0, min_hazard_clearance_mm=0.0, n_arch_samples=9,
        )
        assert r_sphere.feasible is False
        assert r_sphere.status == "INFEASIBLE"
        assert "HAZARD_CLEARANCE_BLOCKED" in r_sphere.failure_reasons

        # Point directly on middle pin axis (and exact contact on pin surface) vetoed at min=0.0.
        for pt in ((0.0, 21.0, -5.0), (1.0, 21.0, -5.0)):
            asm = design_stackable_guide_assembly(
                arch, buccal, occ, implants,
                hazard_points_lps=[pt],
                fixation_pin_plan=plan,
                config=StackableGuideDesignConfig(min_pin_hazard_clearance_mm=0.0),
            )
            assert asm.passed is False
            assert "PIN_PLAN_INFEASIBLE" in asm.failure_reasons

        # Positive-margin equality preserved (2.9999 fails, 3.0 passes, 3.0001 passes).
        for xv, exp_pass in ((2.9999, False), (3.0, True), (3.0001, True)):
            asm = design_stackable_guide_assembly(
                arch, buccal, occ, implants,
                hazard_points_lps=[(xv, 21.0, -5.0)],
                fixation_pin_plan=plan,
            )
            assert asm.passed is exp_pass

    def test_p1_05_point_hazards_enforce_stricter_caller_qc_threshold(self) -> None:
        arch, buccal, occ = _make_u_arch()
        implants = _make_all_on_4_implants(platform_z_mm=-1.5, tilted=True)
        bone_v, bone_f = _make_closed_arch_bone_mesh()
        plan = plan_fixation_anchor_pins(arch, buccal, occ, implants, buccal_surface_offset_mm=5.0)
        cfg = StackableGuideDesignConfig(
            coupling_kind="magnet_socket",
            interlock_count=3,
            interlock_clearance_mm=0.10,
            buccal_surface_offset_mm=5.0,
            interlock_buccal_offset_mm=11.5,
            sleeve_lip_diameter_mm=7.95,
            sleeve_lip_height_mm=1.0,
        )
        fp_th = FixationPinThresholds(3, 2.0, 2.0, 45.0, 2.0, 3.0, 3.0, 15.0)
        mid = plan.pins[1]
        u = np.asarray(mid.axis_entry_to_tip_lps, dtype=np.float64)
        h = np.asarray(mid.bone_entry_lps, dtype=np.float64) + 2.0 * u + 3.1 * np.asarray(occ, dtype=np.float64)
        seg = VitalPolylineObstacleSpec("SEG-1", "ian_canal", (tuple(h), tuple(h + u)), 0.0)

        asm_pt = design_stackable_guide_assembly(
            arch, buccal, occ, implants,
            hazard_points_lps=[tuple(h)],
            fixation_pin_plan=plan,
            config=cfg,
            bone_vertices_lps=bone_v,
            bone_faces=bone_f,
            fixation_pin_thresholds=fp_th,
        )
        asm_seg = design_stackable_guide_assembly(
            arch, buccal, occ, implants,
            hazard_polylines=(seg,),
            fixation_pin_plan=plan,
            config=cfg,
            bone_vertices_lps=bone_v,
            bone_faces=bone_f,
            fixation_pin_thresholds=fp_th,
        )
        assert asm_pt.passed is False and asm_seg.passed is False
        assert asm_pt.fixation_pin_qc_status == "FAIL"
        assert "FIXATION_PIN_QC_FAILED" in asm_pt.failure_reasons
        assert "VITAL_STRUCTURE_CLEARANCE_VIOLATION" in asm_pt.fixation_pin_qc_reasons
        assert abs(asm_pt.fixation_pin_qc_summary["min_vital_structure_clearance_mm"] - 2.1) < 1e-12
        assert abs(asm_seg.fixation_pin_qc_summary["min_vital_structure_clearance_mm"] - 2.1) < 1e-12

        # Combined minimum reflects the tighter of point and polyline hazards.
        h_far = np.asarray(mid.bone_entry_lps, dtype=np.float64) + 2.0 * u + 5.0 * np.asarray(occ, dtype=np.float64)
        seg_far = VitalPolylineObstacleSpec("SEG-FAR", "ian_canal", (tuple(h_far), tuple(h_far + u)), 0.0)
        asm_both = design_stackable_guide_assembly(
            arch, buccal, occ, implants,
            hazard_points_lps=[tuple(h)],
            hazard_polylines=(seg_far,),
            fixation_pin_plan=plan,
            config=cfg,
            bone_vertices_lps=bone_v,
            bone_faces=bone_f,
            fixation_pin_thresholds=fp_th,
        )
        assert asm_both.passed is False
        assert abs(asm_both.fixation_pin_qc_summary["min_vital_structure_clearance_mm"] - 2.1) < 1e-12

    def test_p1_06_eight_socket_translation_feasible_half_turn(self) -> None:
        occ = (0.0, 0.0, 1.0)
        mat = _make_rigid_transform_1000mm(606)
        pts8 = [
            (20.0, 0.0, 0.0), (-20.0, 0.0, 0.0),
            (4.0, 16.0, 0.0), (-4.0, -16.0, 0.0),
            (7.0, 8.0, 0.0), (-7.0, -8.0, 0.0),
            (12.0, -7.0, 0.0), (-12.0, 7.18, 0.0),
        ]
        for xf in (None, mat):
            p_use = pts8 if xf is None else [_transform_pt(xf, pt) for pt in pts8]
            ax_use = occ if xf is None else _transform_dir(xf, occ)
            pr = verify_anti_rotation_key(p_use, [4.2] * 8, [4.0] * 8, ax_use, tolerance_mm=0.10)
            assert abs(pr.rotation_180_min_max_mismatch_mm - 0.09) < 1e-6
            assert pr.rotation_180_blocked is False
            assert pr.anti_rotation_verified is False

        # Exact boundary (0.10) unblocked, just outside (0.11) blocked.
        pts8_eq = pts8[:-1] + [(-12.0, 7.20, 0.0)]
        pts8_out = pts8[:-1] + [(-12.0, 7.22, 0.0)]
        pr_eq = verify_anti_rotation_key(pts8_eq, [4.2] * 8, [4.0] * 8, occ, tolerance_mm=0.10)
        pr_out = verify_anti_rotation_key(pts8_out, [4.2] * 8, [4.0] * 8, occ, tolerance_mm=0.10)
        assert abs(pr_eq.rotation_180_min_max_mismatch_mm - 0.10) < 1e-6
        assert pr_eq.rotation_180_blocked is False
        assert abs(pr_out.rotation_180_min_max_mismatch_mm - 0.11) < 1e-6
        assert pr_out.rotation_180_blocked is True

    def test_p1_07_mirror_symmetry_blocks_anti_rotation_verification(self) -> None:
        occ = (0.0, 0.0, 1.0)
        mat = _make_rigid_transform_1000mm(707)
        sym_pts = [(20.0, 0.0, 0.0), (0.0, 25.0, 0.0), (-20.0, 0.0, 0.0)]
        for xf in (None, mat):
            p_use = sym_pts if xf is None else [_transform_pt(xf, pt) for pt in sym_pts]
            ax_use = occ if xf is None else _transform_dir(xf, occ)
            pr = verify_anti_rotation_key(p_use, [4.2, 5.2, 4.2], [4.0, 5.0, 4.0], ax_use, tolerance_mm=0.10)
            assert pr.mirror_min_max_mismatch_mm < 1e-9
            assert pr.mirror_reflection_blocked is False
            assert pr.anti_rotation_verified is False

        # Exact assembly-level mirror counterexample.
        arch, buccal, occ = _make_u_arch()
        implants = _make_all_on_4_implants()
        plan = plan_fixation_anchor_pins(arch, buccal, occ, implants)
        buccal_mir = buccal.copy()
        v = -(0.2 * arch[12, 0] + 0.8 * arch[13, 0]) / 14.0
        buccal_mir[12:14] = (v, math.sqrt(1.0 - v * v), 0.0)
        asm_mir = design_stackable_guide_assembly(
            arch, buccal_mir, occ, implants,
            fixation_pin_plan=plan,
            config=StackableGuideDesignConfig(interlock_buccal_offset_mm=14.0),
        )
        assert asm_mir.passed is False
        assert asm_mir.anti_rotation_proof.mirror_reflection_blocked is False
        assert asm_mir.anti_rotation_proof.anti_rotation_verified is False
        assert "ANTI_ROTATION_KEY_FAILED" in asm_mir.failure_reasons

    def test_p1_08_tilted_reduction_plane_datum_clearance_origin_invariant(self) -> None:
        arch, buccal, occ = _make_u_arch()
        implants = _make_all_on_4_implants()
        seat = (math.sin(math.radians(10.0)), 0.0, math.cos(math.radians(10.0)))
        s_vec = np.asarray(seat, dtype=np.float64)

        results_z4 = [
            design_stackable_guide_assembly(
                arch, buccal, occ, implants,
                seating_axis_lps=seat,
                reduction_plane_origin_lps=(x_orig, 24.0, 4.0),
            )
            for x_orig in (-30.0, 0.0, 30.0)
        ]
        offs_z4 = [r.bone_reduction_tier.cut_window_offset_from_datum_mm for r in results_z4]
        for r, off in zip(results_z4, offs_z4):
            assert r.passed is False
            assert "BONE_REDUCTION_CLEARANCE_VIOLATION" in r.failure_reasons
            datum = np.asarray(r.base_foundation_tier.mating_datum_origin_lps, dtype=np.float64)
            min_v = min(float((np.asarray(w) - datum) @ s_vec) for w in r.bone_reduction_tier.cut_window_inner_lps + r.bone_reduction_tier.cut_window_outer_lps)
            assert off <= min_v + 1e-12
            assert off <= -5.061669
        assert max(offs_z4) - min(offs_z4) < 1e-12

        results_z12 = [
            design_stackable_guide_assembly(
                arch, buccal, occ, implants,
                seating_axis_lps=seat,
                reduction_plane_origin_lps=(x_orig, 24.0, 12.0),
            )
            for x_orig in (-30.0, 0.0, 30.0)
        ]
        assert all(r.passed is True for r in results_z12)
        assert max(r.bone_reduction_tier.cut_window_offset_from_datum_mm for r in results_z12) - min(
            r.bone_reduction_tier.cut_window_offset_from_datum_mm for r in results_z12
        ) < 1e-12
        assert max(r.total_stack_height_mm for r in results_z12) - min(r.total_stack_height_mm for r in results_z12) < 1e-12

    def test_p1_09_vertical_envelope_includes_actual_cylinder_radii(self) -> None:
        from dataclasses import replace

        arch, buccal, occ = _make_u_arch()
        implants = _make_all_on_4_implants()
        implants_t = _make_all_on_4_implants(tilted=True)

        # Tilted 20-deg distal sleeve rim extends stack height to 21.004524 mm (> 20.8 mm budget).
        asm_t = design_stackable_guide_assembly(
            arch, buccal, occ, implants_t,
            reduction_plane_z=0.0,
            include_prosthetic_pickup_tier=True,
            config=StackableGuideDesignConfig(max_total_stack_height_mm=20.8),
        )
        expected_h = 9.1 - 1.5 + 13.0 * math.cos(math.radians(20.0)) + 3.475 * math.sin(math.radians(20.0))
        assert abs(asm_t.total_stack_height_mm - expected_h) < 1e-9
        assert asm_t.passed is False
        assert "STACK_HEIGHT_BUDGET_EXCEEDED" in asm_t.failure_reasons

        # With lip included, envelope expands to lip rim radius.
        asm_lip = design_stackable_guide_assembly(
            arch, buccal, occ, implants_t,
            config=StackableGuideDesignConfig(sleeve_lip_diameter_mm=7.95, sleeve_lip_height_mm=1.0, max_total_stack_height_mm=100.0),
        )
        expected_lip_h = 9.1 - 1.5 + 14.0 * math.cos(math.radians(20.0)) + 3.975 * math.sin(math.radians(20.0))
        assert abs(asm_lip.total_stack_height_mm - expected_lip_h) < 1e-9

        # Oversized 8 mm middle caller pin pushes sleeve upper rim to +0.6 mm and datum to +2.1 mm (> Z=0 cut).
        plan = plan_fixation_anchor_pins(arch, buccal, occ, implants)
        mid = plan.pins[1]
        plan_8 = replace(plan, pins=(plan.pins[0], replace(mid, pin_diameter_mm=8.0), plan.pins[2]))
        asm_8 = design_stackable_guide_assembly(
            arch, buccal, occ, implants,
            fixation_pin_plan=plan_8,
            reduction_plane_z=0.0,
        )
        assert asm_8.passed is False
        assert "BONE_REDUCTION_CLEARANCE_VIOLATION" in asm_8.failure_reasons
        assert asm_8.base_foundation_tier.mating_datum_origin_lps[2] >= 2.1 - 1e-12

    def test_p1_10_tier4_stops_and_ports_never_intersect(self) -> None:
        arch, buccal, occ = _make_u_arch()

        def _assert_t4_clear(asm: object) -> None:
            t1 = asm.base_foundation_tier  # type: ignore[attr-defined]
            t4 = asm.prosthetic_pickup_tier  # type: ignore[attr-defined]
            ports = t4.pickup_ports
            stops = t4.occlusal_stop_pins
            lugs = t4.mating_lugs
            pslvs = t1.pin_sleeves
            for p in ports:
                pb = np.asarray(p.port_center_lps) - 0.5 * p.port_height_mm * np.asarray(p.axis_lps)
                for s in stops:
                    assert cylinder_pair_distance_mm(
                        pb, p.axis_lps, p.port_height_mm, p.port_diameter_mm / 2.0,
                        s.base_lps, s.axis_lps, s.height_mm, s.diameter_mm / 2.0,
                    ) > 0.0
                for lg in lugs:
                    assert cylinder_pair_distance_mm(
                        pb, p.axis_lps, p.port_height_mm, p.port_diameter_mm / 2.0,
                        lg.lug_base_lps, lg.axis_lps, lg.insertion_depth_mm + lg.boss_height_mm, lg.lug_diameter_mm / 2.0,
                    ) > 0.0
                for ps in pslvs:
                    assert cylinder_pair_distance_mm(
                        pb, p.axis_lps, p.port_height_mm, p.port_diameter_mm / 2.0,
                        ps.entry_lps, ps.axis_entry_to_tip_lps, ps.height_mm, ps.outer_diameter_mm / 2.0,
                    ) > 0.0
            for i, s1 in enumerate(stops):
                for s2 in stops[i + 1:]:
                    assert cylinder_pair_distance_mm(
                        s1.base_lps, s1.axis_lps, s1.height_mm, s1.diameter_mm / 2.0,
                        s2.base_lps, s2.axis_lps, s2.height_mm, s2.diameter_mm / 2.0,
                    ) > 0.0
                for lg in lugs:
                    assert cylinder_pair_distance_mm(
                        s1.base_lps, s1.axis_lps, s1.height_mm, s1.diameter_mm / 2.0,
                        lg.lug_base_lps, lg.axis_lps, lg.insertion_depth_mm + lg.boss_height_mm, lg.lug_diameter_mm / 2.0,
                    ) > 0.0
                for ps in pslvs:
                    assert cylinder_pair_distance_mm(
                        s1.base_lps, s1.axis_lps, s1.height_mm, s1.diameter_mm / 2.0,
                        ps.entry_lps, ps.axis_entry_to_tip_lps, ps.height_mm, ps.outer_diameter_mm / 2.0,
                    ) > 0.0

        # Single anterior implant counterexample.
        asm_1 = design_stackable_guide_assembly(
            arch, buccal, occ,
            [ImplantSolidSpec("IMP-1", (0.0, 25.0, -1.5), (0.0, 0.0, -1.0), 4.0, 10.0)],
            reduction_plane_z=0.0,
            include_prosthetic_pickup_tier=True,
        )
        assert asm_1.passed is True
        _assert_t4_clear(asm_1)

        # Default tilted 4-implant fixture with lip & pickup enabled.
        implants_t = _make_all_on_4_implants(platform_z_mm=-1.5, tilted=True)
        cfg_4 = StackableGuideDesignConfig(
            coupling_kind="magnet_socket",
            interlock_count=3,
            interlock_clearance_mm=0.10,
            buccal_surface_offset_mm=5.0,
            interlock_buccal_offset_mm=11.5,
            sleeve_lip_diameter_mm=7.95,
            sleeve_lip_height_mm=1.0,
        )
        asm_4 = design_stackable_guide_assembly(
            arch, buccal, occ, implants_t,
            reduction_plane_z=0.0,
            include_prosthetic_pickup_tier=True,
            config=cfg_4,
        )
        assert asm_4.passed is True
        _assert_t4_clear(asm_4)

        # Impossible overlapping pickup ports fail closed.
        asm_bad = design_stackable_guide_assembly(
            arch, buccal, occ,
            [
                ImplantSolidSpec("IMP-A", (-1.0, 24.0, -1.5), (0.0, 0.0, -1.0), 4.0, 10.0),
                ImplantSolidSpec("IMP-B", (1.0, 24.0, -1.5), (0.0, 0.0, -1.0), 4.0, 10.0),
            ],
            include_prosthetic_pickup_tier=True,
        )
        assert asm_bad.passed is False
        assert "INTERLOCK_LAYOUT_INFEASIBLE" in asm_bad.failure_reasons
        assert "TIER4_PORT_PORT_COLLISION" in asm_bad.warnings
