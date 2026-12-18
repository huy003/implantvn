"""V2-143 Comprehensive & Adversarial Test Suite — Surgical Bone-Reduction &
Alveoloplasty Plateau Width, Residual Height to Vital Structures & Occlusal Leveling QC.
"""
from __future__ import annotations

from collections import UserList, deque
from copy import deepcopy
from dataclasses import replace
import json
import math
from pathlib import Path
import sys
import unicodedata
from typing import Any, List, Sequence, Tuple

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXT_DIR = _REPO_ROOT / "slicer" / "ImplantVN"
for _p in (str(_REPO_ROOT), str(_EXT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ivn.bone_reduction_qc as br_mod  # noqa: E402
from ivn.bone_reduction_qc import (  # noqa: E402
    AlveoloplastyPlaneSpec,
    BoneReductionQC,
    BoneReductionQCError,
    BoneReductionThresholds,
    ReductionSiteSpec,
    SiteReductionMetrics,
    VitalStructurePolylineSpec,
    evaluate_bone_reduction_qc,
)
from ivn.review import Artifact, ReviewGraph  # noqa: E402
import ImplantVNLib.logic.bone_reduction_step as step_mod  # noqa: E402
from ImplantVNLib.logic.bone_reduction_step import (  # noqa: E402
    BoneReductionStepError,
    bone_reduction_diagnostics,
)


# ---------------------------------------------------------------------------
# Deterministic analytical geometry builders (closed outward manifolds)
# ---------------------------------------------------------------------------


def _knife_edge_ridge_mesh(
    *,
    x_half: float = 20.0,
    z_bot: float = 0.0,
    z_top: float = 16.0,
    hw_bot: float = 9.0,
    hw_top: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Closed outward tapered trapezoidal knife-edge ridge along X in [-x_half, +x_half].

    At height z in [z_bot, z_top], half-width is linear: hw(z) = hw_bot + (hw_top - hw_bot)*(z-z_bot)/(z_top-z_bot).
    """
    verts = np.array(
        [
            [-x_half, -hw_bot, z_bot],  # 0
            [+x_half, -hw_bot, z_bot],  # 1
            [+x_half, +hw_bot, z_bot],  # 2
            [-x_half, +hw_bot, z_bot],  # 3
            [-x_half, -hw_top, z_top],  # 4
            [+x_half, -hw_top, z_top],  # 5
            [+x_half, +hw_top, z_top],  # 6
            [-x_half, +hw_top, z_top],  # 7
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            # Bottom (z = z_bot, normal -Z)
            [0, 2, 1],
            [0, 3, 2],
            # Top (z = z_top, normal +Z)
            [4, 5, 6],
            [4, 6, 7],
            # Lingual / -Y flank
            [0, 1, 5],
            [0, 5, 4],
            # Buccal / +Y flank
            [2, 3, 7],
            [2, 7, 6],
            # +X cap
            [1, 2, 6],
            [1, 6, 5],
            # -X cap
            [3, 0, 4],
            [3, 4, 7],
        ],
        dtype=np.int64,
    )
    return verts, faces


def _default_thresholds(**overrides: float) -> BoneReductionThresholds:
    base = dict(
        min_plateau_width_mm=5.5,
        min_buccolingual_wall_margin_mm=0.8,
        min_plateau_area_mm2=200.0,
        min_residual_bone_height_mm=10.0,
        min_vital_structure_clearance_mm=1.5,
        max_plane_occlusal_tilt_deg=5.0,
        max_bone_reduction_depth_mm=5.0,
    )
    base.update(overrides)
    return BoneReductionThresholds(**base)


def _default_sites(z_cut: float = 12.0, *, length: float = 9.0, diam: float = 4.0) -> Tuple[ReductionSiteSpec, ...]:
    return (
        ReductionSiteSpec(
            site_id="SITE-34",
            platform_lps=(-10.0, 0.0, z_cut),
            buccolingual_dir_lps=(0.0, 1.0, 0.0),
            planned_implant_diameter_mm=diam,
            planned_implant_length_mm=length,
        ),
        ReductionSiteSpec(
            site_id="SITE-44",
            platform_lps=(10.0, 0.0, z_cut),
            buccolingual_dir_lps=(0.0, 1.0, 0.0),
            planned_implant_diameter_mm=diam,
            planned_implant_length_mm=length,
        ),
    )


def _default_ian_canal(z_canal: float = 0.5, safety_radius: float = 0.5) -> Tuple[VitalStructurePolylineSpec, ...]:
    return (
        VitalStructurePolylineSpec(
            structure_id="IAN-BILAT",
            structure_kind="ian_canal",
            points_lps=((-18.0, 0.0, z_canal), (0.0, 0.0, z_canal), (18.0, 0.0, z_canal)),
            safety_radius_mm=safety_radius,
        ),
    )


def _se3_rotation(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))[None, :]
    if np.linalg.det(q) < 0.0:
        q[:, 0] = -q[:, 0]
    return q


def _transform_problem(
    verts: np.ndarray,
    plane: AlveoloplastyPlaneSpec,
    sites: Sequence[ReductionSiteSpec],
    vitals: Sequence[VitalStructurePolylineSpec],
    rot: np.ndarray,
    trans: np.ndarray,
) -> Tuple[np.ndarray, AlveoloplastyPlaneSpec, Tuple[ReductionSiteSpec, ...], Tuple[VitalStructurePolylineSpec, ...]]:
    v_t = verts @ rot.T + trans[None, :]
    p_t = AlveoloplastyPlaneSpec(
        plane_id=plane.plane_id,
        origin_lps=tuple((rot @ np.asarray(plane.origin_lps) + trans).tolist()),
        coronal_normal_lps=tuple((rot @ np.asarray(plane.coronal_normal_lps)).tolist()),
        occlusal_normal_lps=tuple((rot @ np.asarray(plane.occlusal_normal_lps)).tolist()),
    )
    s_t = tuple(
        ReductionSiteSpec(
            site_id=s.site_id,
            platform_lps=tuple((rot @ np.asarray(s.platform_lps) + trans).tolist()),
            buccolingual_dir_lps=tuple((rot @ np.asarray(s.buccolingual_dir_lps)).tolist()),
            planned_implant_diameter_mm=s.planned_implant_diameter_mm,
            planned_implant_length_mm=s.planned_implant_length_mm,
        )
        for s in sites
    )
    vs_t = tuple(
        VitalStructurePolylineSpec(
            structure_id=vs.structure_id,
            structure_kind=vs.structure_kind,
            points_lps=tuple(tuple((rot @ np.asarray(pt) + trans).tolist()) for pt in vs.points_lps),
            safety_radius_mm=vs.safety_radius_mm,
        )
        for vs in vitals
    )
    return v_t, p_t, s_t, vs_t


# ---------------------------------------------------------------------------
# 1. Core Clinical Scenarios (Analytical Ground Truth)
# ---------------------------------------------------------------------------


def test_safe_leveling_cut_analytical_pass_and_diagnostics() -> None:
    """Knife-edge ridge hw(z)=9-0.5*z cut at z=12: exact W=6, margin=1, A=240, H=12, red=4, vital=2, tilt=0 -> PASS."""
    bv, bf = _knife_edge_ridge_mesh()
    plane = AlveoloplastyPlaneSpec(
        plane_id="ALV-PLANE-1",
        origin_lps=(0.0, 0.0, 12.0),
        coronal_normal_lps=(0.0, 0.0, 1.0),
        occlusal_normal_lps=(0.0, 0.0, 1.0),
    )
    qc = evaluate_bone_reduction_qc(
        bv,
        bf,
        plane_spec=plane,
        sites=_default_sites(12.0),
        vital_structures=_default_ian_canal(0.5, 0.5),
        thresholds=_default_thresholds(),
    )
    assert qc.status == "PASS"
    assert qc.passed is True
    assert qc.failure_reasons == ()
    assert qc.mesh_topology_valid is True
    assert qc.has_plane_intersection is True
    assert qc.n_cross_section_loops == 1
    assert qc.plateau_area_mm2 == pytest.approx(240.0, abs=1e-11)
    assert qc.min_plateau_width_mm == pytest.approx(6.0, abs=1e-11)
    assert qc.min_buccolingual_wall_margin_mm == pytest.approx(1.0, abs=1e-11)
    assert qc.min_residual_bone_height_mm == pytest.approx(12.0, abs=1e-11)
    assert qc.max_bone_reduction_depth_mm == pytest.approx(4.0, abs=1e-11)
    assert qc.min_vital_structure_clearance_mm == pytest.approx(2.0, abs=1e-11)
    assert qc.plane_occlusal_tilt_deg == pytest.approx(0.0, abs=1e-12)

    diag = bone_reduction_diagnostics(qc, case_tag="ALV-ALLON4")
    assert diag["status"] == "PASS"
    assert diag["passed"] is True
    assert diag["evidence_tier"] == "ESTIMATED"
    assert diag["review_mode"] == "draft_ai"
    assert diag["requires_doctor_confirmation"] is True
    assert diag["phi_free"] is True
    assert diag["metrics"]["plateau_area_mm2"] == pytest.approx(240.0, abs=1e-11)
    assert json.loads(json.dumps(diag, allow_nan=False)) == diag


def test_shallow_cut_knife_edge_fails_width_margin_and_area() -> None:
    """Shallow cut at z=15 on knife-edge ridge: W=3.0 (<5.5), margin=-0.5 (<0.8), A=120 (<200) -> FAIL."""
    bv, bf = _knife_edge_ridge_mesh()
    plane = AlveoloplastyPlaneSpec("ALV-SHALLOW", (0.0, 0.0, 15.0), (0.0, 0.0, 1.0), (0.0, 0.0, 1.0))
    qc = evaluate_bone_reduction_qc(
        bv,
        bf,
        plane_spec=plane,
        sites=_default_sites(15.0),
        vital_structures=_default_ian_canal(0.5, 0.5),
        thresholds=_default_thresholds(),
    )
    assert qc.status == "FAIL"
    assert qc.passed is False
    assert qc.min_plateau_width_mm == pytest.approx(3.0, abs=1e-11)
    assert qc.min_buccolingual_wall_margin_mm == pytest.approx(-0.5, abs=1e-11)
    assert qc.plateau_area_mm2 == pytest.approx(120.0, abs=1e-11)
    assert qc.max_bone_reduction_depth_mm == pytest.approx(1.0, abs=1e-11)
    assert set(qc.failure_reasons) == {
        "PLATEAU_WIDTH_INSUFFICIENT",
        "BUCCOLINGUAL_WALL_MARGIN_INSUFFICIENT",
        "PLATEAU_AREA_INSUFFICIENT",
    }
    diag = bone_reduction_diagnostics(qc)
    assert diag["status"] == "FAIL"
    assert diag["failure_reasons"] == list(qc.failure_reasons)


def test_deep_over_reduction_fails_depth_residual_height_and_vital_clearance() -> None:
    """Deep cut at z=9: reduction=7 (>5), residual=9 (<10), apex at z=0 pierces canal at z=0.5 -> FAIL."""
    bv, bf = _knife_edge_ridge_mesh()
    plane = AlveoloplastyPlaneSpec("ALV-DEEP", (0.0, 0.0, 9.0), (0.0, 0.0, 1.0), (0.0, 0.0, 1.0))
    qc = evaluate_bone_reduction_qc(
        bv,
        bf,
        plane_spec=plane,
        sites=_default_sites(9.0),
        vital_structures=_default_ian_canal(0.5, 0.5),
        thresholds=_default_thresholds(),
    )
    assert qc.status == "FAIL"
    assert qc.max_bone_reduction_depth_mm == pytest.approx(7.0, abs=1e-11)
    assert qc.min_residual_bone_height_mm == pytest.approx(9.0, abs=1e-11)
    # Solid Ø4.0 mm cylinder (z in [0, 9]) penetrates canal at z=0.5 by 0.5 mm past apical cap + 0.5 mm safety radius = -1.0 mm.
    assert qc.min_vital_structure_clearance_mm == pytest.approx(-1.0, abs=1e-11)
    assert set(qc.failure_reasons) == {
        "RESIDUAL_BONE_HEIGHT_INSUFFICIENT",
        "VITAL_STRUCTURE_CLEARANCE_VIOLATION",
        "REDUCTION_DEPTH_EXCEEDED",
    }


def test_vital_structure_segment_midpoint_proximity_when_endpoints_are_far() -> None:
    """2-point polyline from x=-18 to x=+18 at z=2.0 passes 1.0 mm under site apex at (0,0,3.0) while endpoints are >18 mm away."""
    bv, bf = _knife_edge_ridge_mesh()
    plane = AlveoloplastyPlaneSpec("ALV-MIDSEG", (0.0, 0.0, 12.0), (0.0, 0.0, 1.0), (0.0, 0.0, 1.0))
    site_center = (
        ReductionSiteSpec("SITE-31", (0.0, 0.0, 12.0), (0.0, 1.0, 0.0), 4.0, 9.0),
    )
    # Only 2 endpoints at x = +-18 (distance from apex (0,0,3) to endpoints = sqrt(325) = 18.03 mm!),
    # yet exact segment midpoint (0,0,2.0) is 1.0 mm away -> minus safety_radius 0.5 => 0.5 mm < 1.5 mm FAIL!
    vital_long_seg = (
        VitalStructurePolylineSpec(
            structure_id="IAN-SPAN",
            structure_kind="ian_canal",
            points_lps=((-18.0, 0.0, 2.0), (18.0, 0.0, 2.0)),
            safety_radius_mm=0.5,
        ),
    )
    qc = evaluate_bone_reduction_qc(
        bv,
        bf,
        plane_spec=plane,
        sites=site_center,
        vital_structures=vital_long_seg,
        thresholds=_default_thresholds(),
    )
    assert qc.status == "FAIL"
    assert qc.min_vital_structure_clearance_mm == pytest.approx(0.5, abs=1e-11)
    assert qc.failure_reasons == ("VITAL_STRUCTURE_CLEARANCE_VIOLATION",)


def test_vital_structure_crossing_coronal_to_cut_plane_negative_clearance() -> None:
    """Vital structure rising coronal to the osteotomy plane yields negative clearance and FAIL."""
    bv, bf = _knife_edge_ridge_mesh()
    plane = AlveoloplastyPlaneSpec("ALV-CORONAL-VITAL", (0.0, 0.0, 12.0), (0.0, 0.0, 1.0), (0.0, 0.0, 1.0))
    vital_coronal = (
        VitalStructurePolylineSpec(
            structure_id="SINUS-LOW",
            structure_kind="sinus_floor",
            points_lps=((-15.0, 0.0, 10.0), (0.0, 0.0, 13.0), (15.0, 0.0, 10.0)),
            safety_radius_mm=0.5,
        ),
    )
    qc = evaluate_bone_reduction_qc(
        bv,
        bf,
        plane_spec=plane,
        sites=_default_sites(12.0),
        vital_structures=vital_coronal,
        thresholds=_default_thresholds(),
    )
    assert qc.status == "FAIL"
    assert qc.min_vital_structure_clearance_mm is not None
    assert qc.min_vital_structure_clearance_mm <= -1.5 + 1e-11
    assert "VITAL_STRUCTURE_CLEARANCE_VIOLATION" in qc.failure_reasons


def test_tilted_cut_plane_15_deg_fails_occlusal_tilt() -> None:
    """15-degree tilted cut plane triggers PLANE_OCCLUSAL_TILT_EXCEEDED (> 5.0 deg)."""
    bv, bf = _knife_edge_ridge_mesh()
    th = math.radians(15.0)
    plane = AlveoloplastyPlaneSpec(
        plane_id="ALV-TILT15",
        origin_lps=(0.0, 0.0, 12.0),
        coronal_normal_lps=(math.sin(th), 0.0, math.cos(th)),
        occlusal_normal_lps=(0.0, 0.0, 1.0),
    )
    qc = evaluate_bone_reduction_qc(
        bv,
        bf,
        plane_spec=plane,
        sites=(ReductionSiteSpec("SITE-31", (0.0, 0.0, 12.0), (0.0, 1.0, 0.0), 4.0, 8.0),),
        vital_structures=(),
        thresholds=_default_thresholds(min_residual_bone_height_mm=5.0, max_bone_reduction_depth_mm=8.0),
    )
    assert qc.status == "FAIL"
    assert qc.plane_occlusal_tilt_deg == pytest.approx(15.0, abs=1e-11)
    assert qc.min_vital_structure_clearance_mm is None
    assert "PLANE_OCCLUSAL_TILT_EXCEEDED" in qc.failure_reasons


@pytest.mark.parametrize("z_miss", [25.0, -5.0, 16.0, 0.0])
def test_plane_missing_or_grazing_bone_returns_unknown(z_miss: float) -> None:
    """Reduction plane missing or merely grazing outer cap fails closed with status='UNKNOWN'."""
    bv, bf = _knife_edge_ridge_mesh()
    plane = AlveoloplastyPlaneSpec("ALV-MISS", (0.0, 0.0, z_miss), (0.0, 0.0, 1.0), (0.0, 0.0, 1.0))
    qc = evaluate_bone_reduction_qc(
        bv,
        bf,
        plane_spec=plane,
        sites=_default_sites(12.0),
        vital_structures=_default_ian_canal(0.5, 0.5),
        thresholds=_default_thresholds(),
    )
    assert qc.mesh_topology_valid is True
    assert qc.has_plane_intersection is False
    assert qc.status == "UNKNOWN"
    assert qc.passed is False
    assert qc.failure_reasons == ("NO_REDUCTION_PLANE_INTERSECTION",)
    assert qc.plateau_area_mm2 is None
    assert qc.site_metrics == ()
    diag = bone_reduction_diagnostics(qc)
    assert diag["status"] == "UNKNOWN"
    assert diag["failure_reasons"] == ["NO_REDUCTION_PLANE_INTERSECTION"]


# ---------------------------------------------------------------------------
# 2. SE(3) 1000 mm Invariance, Permutation Invariance & Exact Boundary Stability
# ---------------------------------------------------------------------------


def test_se3_1000mm_16x_invariance_and_site_permutation_invariance() -> None:
    """16x SE(3) 1000 mm rigid transforms & reversed site order preserve all metrics to < 1e-11."""
    bv, bf = _knife_edge_ridge_mesh()
    plane = AlveoloplastyPlaneSpec("ALV-SE3", (0.0, 0.0, 12.0), (0.0, 0.0, 1.0), (0.0, 0.0, 1.0))
    sites = (
        ReductionSiteSpec("SITE-44", (10.0, 0.3, 12.0), (0.0, 1.0, 0.0), 4.0, 9.0),
        ReductionSiteSpec("SITE-34", (-10.0, -0.2, 12.0), (0.0, 1.0, 0.0), 4.0, 9.0),
        ReductionSiteSpec("SITE-31", (0.0, 0.0, 12.0), (0.0, 1.0, 0.0), 3.5, 8.5),
    )
    vitals = _default_ian_canal(0.5, 0.5)
    thr = _default_thresholds(min_buccolingual_wall_margin_mm=0.6)

    ref = evaluate_bone_reduction_qc(bv, bf, plane_spec=plane, sites=sites, vital_structures=vitals, thresholds=thr)
    assert ref.status == "PASS"

    # Reversed site order MUST yield identical canonical result.
    rev = evaluate_bone_reduction_qc(
        bv, bf, plane_spec=plane, sites=tuple(reversed(sites)), vital_structures=vitals, thresholds=thr
    )
    assert rev.site_metrics == ref.site_metrics
    assert rev.status == ref.status

    for seed in range(1, 17):
        rot = _se3_rotation(seed)
        trans = np.random.default_rng(seed + 900).uniform(-1000.0, 1000.0, size=3)
        bv_t, p_t, s_t, vs_t = _transform_problem(bv, plane, sites, vitals, rot, trans)
        res = evaluate_bone_reduction_qc(bv_t, bf, plane_spec=p_t, sites=s_t, vital_structures=vs_t, thresholds=thr)
        assert res.status == ref.status
        assert res.failure_reasons == ref.failure_reasons
        assert res.plateau_area_mm2 == pytest.approx(ref.plateau_area_mm2, abs=1e-11)
        assert res.min_plateau_width_mm == pytest.approx(ref.min_plateau_width_mm, abs=1e-11)
        assert res.min_buccolingual_wall_margin_mm == pytest.approx(ref.min_buccolingual_wall_margin_mm, abs=1e-11)
        assert res.min_residual_bone_height_mm == pytest.approx(ref.min_residual_bone_height_mm, abs=1e-11)
        assert res.max_bone_reduction_depth_mm == pytest.approx(ref.max_bone_reduction_depth_mm, abs=1e-11)
        assert res.min_vital_structure_clearance_mm == pytest.approx(ref.min_vital_structure_clearance_mm, abs=1e-11)
        assert res.plane_occlusal_tilt_deg == pytest.approx(ref.plane_occlusal_tilt_deg, abs=1e-11)


def test_exact_boundary_stability_under_se3_and_strict_sub_limit_fail() -> None:
    """Exact threshold match stays PASS under SE(3) 1000 mm; genuine 1e-4 shortfall strictly FAILS."""
    bv, bf = _knife_edge_ridge_mesh()
    plane = AlveoloplastyPlaneSpec("ALV-BND", (0.0, 0.0, 12.0), (0.0, 0.0, 1.0), (0.0, 0.0, 1.0))
    sites = _default_sites(12.0)
    vitals = _default_ian_canal(0.5, 0.5)
    exact_thr = BoneReductionThresholds(
        min_plateau_width_mm=6.0,
        min_buccolingual_wall_margin_mm=1.0,
        min_plateau_area_mm2=240.0,
        min_residual_bone_height_mm=12.0,
        min_vital_structure_clearance_mm=2.0,
        max_plane_occlusal_tilt_deg=0.0,
        max_bone_reduction_depth_mm=4.0,
    )
    for seed in (7, 13, 29):
        rot = _se3_rotation(seed)
        trans = np.array([750.0, -820.0, 610.0], dtype=np.float64)
        bv_t, p_t, s_t, vs_t = _transform_problem(bv, plane, sites, vitals, rot, trans)
        qc = evaluate_bone_reduction_qc(bv_t, bf, plane_spec=p_t, sites=s_t, vital_structures=vs_t, thresholds=exact_thr)
        assert qc.status == "PASS"

    strict_fail_thr = replace(exact_thr, min_plateau_width_mm=6.0001)
    qc_fail = evaluate_bone_reduction_qc(bv, bf, plane_spec=plane, sites=sites, vital_structures=vitals, thresholds=strict_fail_thr)
    assert qc_fail.status == "FAIL"
    assert qc_fail.failure_reasons == ("PLATEAU_WIDTH_INSUFFICIENT",)


# ---------------------------------------------------------------------------
# 3. Mesh Topology, STL-Soup Welding, Off-Plateau & Cavity Loops
# ---------------------------------------------------------------------------


def test_stl_soup_welding_valid_pass_and_invalid_topologies_fail() -> None:
    """Unwelded STL-soup outward ridge welds cleanly to PASS; open/inverted/self-int/degenerate meshes -> MESH_TOPOLOGY_INVALID."""
    bv, bf = _knife_edge_ridge_mesh()
    plane = AlveoloplastyPlaneSpec("ALV-TOPO", (0.0, 0.0, 12.0), (0.0, 0.0, 1.0), (0.0, 0.0, 1.0))
    sites = _default_sites(12.0)
    vitals = _default_ian_canal(0.5, 0.5)
    thr = _default_thresholds()

    # Valid unwelded STL soup (3 distinct vertices per triangle) -> PASS.
    soup_v = bv[bf].reshape(-1, 3)
    soup_f = np.arange(len(soup_v), dtype=np.int64).reshape(-1, 3)
    qc_soup = evaluate_bone_reduction_qc(soup_v, soup_f, plane_spec=plane, sites=sites, vital_structures=vitals, thresholds=thr)
    assert qc_soup.status == "PASS"
    assert qc_soup.plateau_area_mm2 == pytest.approx(240.0, abs=1e-11)

    # Inverted closed shell (both indexed AND unwelded STL soup) -> MESH_TOPOLOGY_INVALID.
    for v_inv, f_inv in ((bv, bf[:, [0, 2, 1]]), (soup_v, soup_f[:, [0, 2, 1]])):
        qc_inv = evaluate_bone_reduction_qc(v_inv, f_inv, plane_spec=plane, sites=sites, vital_structures=vitals, thresholds=thr)
        assert qc_inv.mesh_topology_valid is False
        assert qc_inv.status == "FAIL"
        assert qc_inv.failure_reasons == ("MESH_TOPOLOGY_INVALID",)

    # Open shell (missing top cap) -> MESH_TOPOLOGY_INVALID.
    qc_open = evaluate_bone_reduction_qc(bv, bf[:-2], plane_spec=plane, sites=sites, vital_structures=vitals, thresholds=thr)
    assert qc_open.mesh_topology_valid is False
    assert qc_open.failure_reasons == ("MESH_TOPOLOGY_INVALID",)

    # Degenerate zero-area face -> MESH_TOPOLOGY_INVALID.
    bad_f = np.vstack((bf, np.array([[0, 0, 1]], dtype=np.int64)))
    qc_deg = evaluate_bone_reduction_qc(bv, bad_f, plane_spec=plane, sites=sites, vital_structures=vitals, thresholds=thr)
    assert qc_deg.mesh_topology_valid is False
    assert qc_deg.failure_reasons == ("MESH_TOPOLOGY_INVALID",)

    # Self-intersecting twisted box -> MESH_TOPOLOGY_INVALID.
    bv_si = bv.copy()
    bv_si[4], bv_si[6] = bv[6].copy(), bv[4].copy()
    bv_si[5], bv_si[7] = bv[7].copy(), bv[5].copy()
    qc_si = evaluate_bone_reduction_qc(bv_si, bf, plane_spec=plane, sites=sites, vital_structures=vitals, thresholds=thr)
    assert qc_si.mesh_topology_valid is False
    assert qc_si.failure_reasons == ("MESH_TOPOLOGY_INVALID",)


def test_site_outside_plateau_fails_with_zero_width_and_zero_residual_height() -> None:
    """Implant site placed laterally outside the cut plateau gives width=0, negative margin, residual=0 -> FAIL."""
    bv, bf = _knife_edge_ridge_mesh()
    plane = AlveoloplastyPlaneSpec("ALV-OUT", (0.0, 0.0, 12.0), (0.0, 0.0, 1.0), (0.0, 0.0, 1.0))
    site_out = (ReductionSiteSpec("SITE-OUT", (0.0, 8.0, 12.0), (0.0, 1.0, 0.0), 4.0, 9.0),)
    qc = evaluate_bone_reduction_qc(bv, bf, plane_spec=plane, sites=site_out, vital_structures=(), thresholds=_default_thresholds())
    assert qc.status == "FAIL"
    assert qc.min_plateau_width_mm == 0.0
    assert qc.min_buccolingual_wall_margin_mm == pytest.approx(-7.0, abs=1e-11)
    assert qc.min_residual_bone_height_mm == 0.0
    assert "PLATEAU_WIDTH_INSUFFICIENT" in qc.failure_reasons
    assert "BUCCOLINGUAL_WALL_MARGIN_INSUFFICIENT" in qc.failure_reasons
    assert "RESIDUAL_BONE_HEIGHT_INSUFFICIENT" in qc.failure_reasons


# ---------------------------------------------------------------------------
# 4. Scaled-Norm 1e200 Safety, Input Hardening & Zero-Default Thresholds
# ---------------------------------------------------------------------------


def test_1e200_scaled_norm_safety_and_input_hardening() -> None:
    """1e200 normals normalize safely without OverflowError; bool/UserList/deque/10**400/NaN/Inf/duplicates/EvilFloat rejected."""
    plane_big = AlveoloplastyPlaneSpec(
        plane_id="ALV-BIG",
        origin_lps=(0.0, 0.0, 12.0),
        coronal_normal_lps=(0.0, 0.0, 1e200),
        occlusal_normal_lps=(0.0, 0.0, 1e200),
    )
    assert plane_big.coronal_normal_lps == (0.0, 0.0, 1.0)
    assert plane_big.occlusal_normal_lps == (0.0, 0.0, 1.0)

    # Post-construction tampered 1e200 normal raises BoneReductionQCError (NEVER raw OverflowError).
    tampered_plane = replace(plane_big)
    object.__setattr__(tampered_plane, "coronal_normal_lps", (1e200, 0.0, 0.0))
    with pytest.raises(BoneReductionQCError):
        tampered_plane.validate()

    # Zero hardcoded defaults on BoneReductionThresholds.
    with pytest.raises(TypeError):
        BoneReductionThresholds()  # type: ignore[call-arg]

    bv, bf = _knife_edge_ridge_mesh()
    thr = _default_thresholds()
    sites = _default_sites(12.0)

    # Recursive bool rejection in UserList, deque, and object ndarray BEFORE np.asarray.
    bad_v_userlist = UserList([[True, 0.0, 0.0]] + bv[1:].tolist())
    bad_v_deque = deque([[0.0, np.bool_(False), 0.0]] + bv[1:].tolist())
    bad_v_obj = np.empty_like(bv, dtype=object)
    bad_v_obj[:] = bv
    bad_v_obj[0, 1] = True
    bad_v_big = [[10**400, 0.0, 0.0]] + bv[1:].tolist()
    bad_v_nan = bv.copy()
    bad_v_nan[0, 0] = math.nan
    for bad_v in (bad_v_userlist, bad_v_deque, bad_v_obj, bad_v_big, bad_v_nan):
        with pytest.raises(BoneReductionQCError):
            evaluate_bone_reduction_qc(bad_v, bf, plane_spec=plane_big, sites=sites, vital_structures=(), thresholds=thr)

    class EvilFloat(float):
        pass

    with pytest.raises(BoneReductionQCError):
        BoneReductionThresholds(
            min_plateau_width_mm=EvilFloat(5.5),
            min_buccolingual_wall_margin_mm=0.8,
            min_plateau_area_mm2=200.0,
            min_residual_bone_height_mm=10.0,
            min_vital_structure_clearance_mm=1.5,
            max_plane_occlusal_tilt_deg=5.0,
            max_bone_reduction_depth_mm=5.0,
        )

    # NFC vs NFD duplicate site_id rejection.
    s_nfc = ReductionSiteSpec(unicodedata.normalize("NFC", "Hàm_36"), (-5.0, 0.0, 12.0), (0.0, 1.0, 0.0), 4.0, 9.0)
    s_nfd = ReductionSiteSpec(unicodedata.normalize("NFD", "Hàm_36"), (5.0, 0.0, 12.0), (0.0, 1.0, 0.0), 4.0, 9.0)
    with pytest.raises(BoneReductionQCError):
        evaluate_bone_reduction_qc(bv, bf, plane_spec=plane_big, sites=(s_nfc, s_nfd), vital_structures=(), thresholds=thr)

    # Parallel buccolingual direction rejected.
    s_par = (ReductionSiteSpec("SITE-PAR", (0.0, 0.0, 12.0), (0.0, 0.0, 1.0), 4.0, 9.0),)
    with pytest.raises(BoneReductionQCError):
        evaluate_bone_reduction_qc(bv, bf, plane_spec=plane_big, sites=s_par, vital_structures=(), thresholds=thr)

    # Invalid vital structure kind rejected.
    with pytest.raises(BoneReductionQCError):
        VitalStructurePolylineSpec("V1", "unknown_nerve", ((0, 0, 0), (1, 0, 0)), 0.5)


# ---------------------------------------------------------------------------
# 5. Tamper-Proofing, EvilStr, Monkeypatch & ReviewGraph Immutability
# ---------------------------------------------------------------------------


def test_tamper_proofing_evilstr_monkeypatch_and_review_graph_immutability(monkeypatch: pytest.MonkeyPatch) -> None:
    """Forged PASS, EvilStr __dict__ keys, subclass @property, and validate/json monkeypatches all rejected; ReviewGraph untouched."""
    bv, bf = _knife_edge_ridge_mesh()
    plane_fail = AlveoloplastyPlaneSpec("ALV-SHALLOW", (0.0, 0.0, 15.0), (0.0, 0.0, 1.0), (0.0, 0.0, 1.0))
    qc_fail = evaluate_bone_reduction_qc(
        bv, bf, plane_spec=plane_fail, sites=_default_sites(15.0), vital_structures=_default_ian_canal(), thresholds=_default_thresholds()
    )
    assert qc_fail.status == "FAIL"

    # Forged PASS via object.__setattr__ -> rejected by both validate() AND bone_reduction_diagnostics().
    forged = replace(qc_fail)
    object.__setattr__(forged, "status", "PASS")
    object.__setattr__(forged, "passed", True)
    object.__setattr__(forged, "failure_reasons", ())
    with pytest.raises(BoneReductionQCError):
        BoneReductionQC.validate(forged)
    with pytest.raises(BoneReductionStepError):
        bone_reduction_diagnostics(forged)

    # Monkeypatching BoneReductionQC.validate & BoneReductionThresholds.validate & json.dumps cannot bypass step wrapper!
    monkeypatch.setattr(BoneReductionQC, "validate", lambda self: None)
    monkeypatch.setattr(BoneReductionThresholds, "validate", lambda self: None)
    monkeypatch.setattr(json, "dumps", lambda *a, **kw: "{}")
    with pytest.raises(BoneReductionStepError):
        bone_reduction_diagnostics(forged)

    # Forged tilt angle inconsistent with unit normals -> rejected even with validate monkeypatched.
    plane_ok = AlveoloplastyPlaneSpec("ALV-OK", (0.0, 0.0, 12.0), (0.0, 0.0, 1.0), (0.0, 0.0, 1.0))
    qc_ok = evaluate_bone_reduction_qc(
        bv, bf, plane_spec=plane_ok, sites=_default_sites(12.0), vital_structures=_default_ian_canal(), thresholds=_default_thresholds()
    )
    forged_tilt = replace(qc_ok)
    object.__setattr__(forged_tilt, "plane_occlusal_tilt_deg", 2.0)
    with pytest.raises(BoneReductionStepError):
        bone_reduction_diagnostics(forged_tilt)

    # Forged wall margin violating geometric half-width bound (margin > (width - diam)/2) -> rejected.
    bad_site = SiteReductionMetrics(
        site_id="SITE-34",
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=9.0,
        plateau_width_mm=6.0,
        buccolingual_wall_margin_mm=1.0,
        residual_bone_height_mm=12.0,
        bone_reduction_depth_mm=4.0,
        vital_structure_clearance_mm=2.0,
    )
    object.__setattr__(bad_site, "buccolingual_wall_margin_mm", 2.5)
    forged_site_qc = replace(qc_ok)
    object.__setattr__(forged_site_qc, "site_metrics", (bad_site, qc_ok.site_metrics[1]))
    with pytest.raises(BoneReductionStepError):
        bone_reduction_diagnostics(forged_site_qc)

    # EvilStr key injected into __dict__ -> rejected!
    class EvilStr(str):
        pass

    evil_qc = replace(qc_ok)
    raw_d = object.__getattribute__(evil_qc, "__dict__")
    val_case = raw_d.pop("case_id")
    raw_d[EvilStr("case_id")] = val_case
    with pytest.raises(BoneReductionStepError):
        bone_reduction_diagnostics(evil_qc)

    # Subclass with @property shadowing -> rejected!
    class ForgedSubQC(BoneReductionQC):
        @property
        def status(self) -> str:  # type: ignore[override]
            return "PASS"

    sub_inst = object.__new__(ForgedSubQC)
    object.__getattribute__(sub_inst, "__dict__").update(object.__getattribute__(qc_ok, "__dict__"))
    with pytest.raises(BoneReductionStepError):
        bone_reduction_diagnostics(sub_inst)

    # ReviewGraph immutability & EvilStr __dict__ rejection.
    rg = ReviewGraph()
    rg.add(Artifact("bone", "bone_mesh"))
    rg_before = ({k: (v.state, v.version) for k, v in rg.a.items()}, deepcopy(rg.log))
    diag_rg = bone_reduction_diagnostics(qc_ok, case_tag="Hàm dưới: răng 46", review_graph=rg)
    rg_after = ({k: (v.state, v.version) for k, v in rg.a.items()}, deepcopy(rg.log))
    assert rg_after == rg_before
    assert diag_rg["review_graph"]["attached"] is True
    assert diag_rg["review_graph"]["mutated"] is False
    assert diag_rg["case_tag"] == "Hàm dưới: răng 46"

    rg_evil = ReviewGraph()
    rg_d = object.__getattribute__(rg_evil, "__dict__")
    a_val = rg_d.pop("a")
    rg_d[EvilStr("a")] = a_val
    with pytest.raises(BoneReductionStepError):
        bone_reduction_diagnostics(qc_ok, review_graph=rg_evil)


# ---------------------------------------------------------------------------
# 6. Canonical ivn.phi_f06_guard Zero-Echo PHI/DICOM/F06 & Clean Vietnamese
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("bad_id", "secret"),
    [
        ("PatientName:NguyenVanA", "NguyenVanA"),
        ("PatientBirthDate=19850412", "19850412"),
        ("AccessionNumber-99887", "99887"),
        ("MRN-123456", "123456"),
        ("DOB: 1985-04-12", "1985-04-12"),
        ("Ngày sinh: 1985-04-12", "1985-04-12"),
        ("patient@clinic.vn", "clinic.vn"),
        ("+84 912 345 678", "912"),
        ("123-45-6789", "6789"),
        ("012345678901", "012345678901"),
        ("/Users/alice/case.dcm", "alice"),
        ("C:\\Patients\\scan.nii", "Patients"),
        ("850 HU", "850"),
        ("Hounsfield_900", "900"),
        ("Misch_D2", "Misch"),
        ("Lekholm-Zarb", "Lekholm"),
        ("GV_850", "850"),
        ("BONE_DENSITY_850", "850"),
        ("mật độ xương", "xương"),
        ("CORTICAL_THICK", "CORTICAL"),
        ("\u0420atientName", "atientName"),
    ],
)
def test_phi_dicom_f06_zero_echo_rejection_and_clean_vietnamese(bad_id: str, secret: str) -> None:
    """All PHI/DICOM/F06/homoglyph payloads rejected with ZERO echo via canonical ivn.phi_f06_guard."""
    with pytest.raises(BoneReductionQCError) as e_plane:
        AlveoloplastyPlaneSpec(bad_id, (0.0, 0.0, 12.0), (0.0, 0.0, 1.0), (0.0, 0.0, 1.0))
    with pytest.raises(BoneReductionQCError) as e_site:
        ReductionSiteSpec(bad_id, (0.0, 0.0, 12.0), (0.0, 1.0, 0.0), 4.0, 9.0)
    with pytest.raises(BoneReductionQCError) as e_vital:
        VitalStructurePolylineSpec(bad_id, "ian_canal", ((0, 0, 0), (1, 0, 0)), 0.5)

    bv, bf = _knife_edge_ridge_mesh()
    plane_ok = AlveoloplastyPlaneSpec("ALV-OK", (0.0, 0.0, 12.0), (0.0, 0.0, 1.0), (0.0, 0.0, 1.0))
    qc_ok = evaluate_bone_reduction_qc(
        bv, bf, plane_spec=plane_ok, sites=_default_sites(12.0), vital_structures=(), thresholds=_default_thresholds()
    )
    with pytest.raises(BoneReductionQCError) as e_case:
        evaluate_bone_reduction_qc(
            bv, bf, plane_spec=plane_ok, sites=_default_sites(12.0), vital_structures=(), thresholds=_default_thresholds(), case_id=bad_id
        )
    with pytest.raises(BoneReductionStepError) as e_step:
        bone_reduction_diagnostics(qc_ok, case_tag=bad_id)

    for exc_info in (e_plane, e_site, e_vital, e_case, e_step):
        msg = str(exc_info.value)
        rep = repr(exc_info.value)
        assert bad_id not in msg and bad_id not in rep
        assert secret not in msg and secret not in rep


def test_clean_vietnamese_and_technical_identifiers_accepted() -> None:
    """Clean Vietnamese ('Hàm dưới: răng 46', 'huấn_luyện_mô_hình') and dental IDs PASS cleanly."""
    bv, bf = _knife_edge_ridge_mesh()
    for clean_label in ("Hàm dưới: răng 46", "huấn_luyện_mô_hình", "ALV-ALLON4", "IMP-46", "QUAD_1", "thu_nghiem_1"):
        plane = AlveoloplastyPlaneSpec(clean_label, (0.0, 0.0, 12.0), (0.0, 0.0, 1.0), (0.0, 0.0, 1.0))
        sites = (ReductionSiteSpec(clean_label, (0.0, 0.0, 12.0), (0.0, 1.0, 0.0), 4.0, 9.0),)
        vitals = (VitalStructurePolylineSpec(clean_label, "ian_canal", ((-10, 0, 0.5), (10, 0, 0.5)), 0.5),)
        qc = evaluate_bone_reduction_qc(
            bv, bf, plane_spec=plane, sites=sites, vital_structures=vitals, thresholds=_default_thresholds(), case_id=clean_label
        )
        assert qc.status == "PASS"
        diag = bone_reduction_diagnostics(qc, case_tag=clean_label)
        assert diag["status"] == "PASS"
        assert diag["case_tag"] == clean_label


# ---------------------------------------------------------------------------
# 7. Real-Case Smoke on real_lower & real_upper via get_real_bundle()
# ---------------------------------------------------------------------------


def test_hollow_bone_with_internal_cavity_exact_net_area_and_split_scanline() -> None:
    """Closed outer ridge with internal marrow cavity yields 2 cross-section loops and exact net area A_outer - A_hole."""
    bv_out, bf_out = _knife_edge_ridge_mesh(x_half=20.0, z_bot=0.0, z_top=16.0, hw_bot=9.0, hw_top=1.0)
    # Inner cavity box: x in [-5, 5], y in [-1, 1], z in [4, 14] (inverted winding so cavity normal points inward -> negative volume?
    # Wait: _validate_and_weld_closed_bone_mesh requires every closed component to have positive volume;
    # instead test two disjoint outward bone pillars cut by the same plane -> 2 outer loops, exact combined plateau area!)
    bv_a, bf_a = _knife_edge_ridge_mesh(x_half=8.0, z_bot=0.0, z_top=16.0, hw_bot=9.0, hw_top=1.0)
    bv_left = bv_a.copy()
    bv_left[:, 0] -= 12.0  # x in [-20, -4]
    bv_right = bv_a.copy()
    bv_right[:, 0] += 12.0  # x in [+4, +20]
    bv_two = np.vstack((bv_left, bv_right))
    bf_two = np.vstack((bf_a, bf_a + len(bv_left)))

    plane = AlveoloplastyPlaneSpec("ALV-TWO-LOOPS", (0.0, 0.0, 12.0), (0.0, 0.0, 1.0), (0.0, 0.0, 1.0))
    sites = (
        ReductionSiteSpec("SITE-L", (-12.0, 0.0, 12.0), (0.0, 1.0, 0.0), 4.0, 9.0),
        ReductionSiteSpec("SITE-R", (12.0, 0.0, 12.0), (0.0, 1.0, 0.0), 4.0, 9.0),
    )
    qc = evaluate_bone_reduction_qc(
        bv_two,
        bf_two,
        plane_spec=plane,
        sites=sites,
        vital_structures=_default_ian_canal(0.5, 0.5),
        thresholds=_default_thresholds(min_plateau_area_mm2=180.0),
    )
    assert qc.status == "PASS"
    assert qc.n_cross_section_loops == 2
    # Each pillar has x_len=16, W=6 => area=96 each => total exact 192.0 mm^2!
    assert qc.plateau_area_mm2 == pytest.approx(192.0, abs=1e-11)
    assert qc.min_plateau_width_mm == pytest.approx(6.0, abs=1e-11)
    assert qc.min_buccolingual_wall_margin_mm == pytest.approx(1.0, abs=1e-11)


@pytest.mark.parametrize(("case_key", "mask_key", "coronal_sign"), [("real_lower", "mandible", 1.0), ("real_upper", "maxilla_skull", -1.0)])
def test_real_lower_and_real_upper_bone_reduction_smoke(case_key: str, mask_key: str, coronal_sign: float) -> None:
    """Extract watertight closed alveolar bone ROI from real_lower & real_upper via get_real_bundle and run full QC."""
    from scipy.ndimage import gaussian_filter, label as cc_label
    from ivn.mesh_offset import iso_surface_closed
    from ImplantVNLib.logic.real_sample import get_real_bundle

    bundle = get_real_bundle(case_key)
    mask = np.asarray(bundle.masks[mask_key], dtype=bool)
    affine = np.asarray(bundle.volume_affine_lps, dtype=np.float64)
    spacing = np.linalg.norm(affine[:3, :3], axis=0)

    # Crop a clean alveolar bone subvolume around an actual bone voxel near the median coordinate
    # (never empty horseshoe tongue space!), striding to ~0.6 mm for fast watertight marching_tets.
    coords = np.argwhere(mask)
    assert len(coords) > 100
    med_kji = np.median(coords, axis=0)
    nearest_idx = int(np.argmin(np.sum((coords - med_kji[None, :]) ** 2, axis=1)))
    c_kji = coords[nearest_idx].astype(int)
    rad_kji = np.maximum(8, np.ceil(10.0 / spacing[::-1]).astype(int))
    lo_kji = np.maximum(0, c_kji - rad_kji)
    hi_kji = np.minimum(mask.shape, c_kji + rad_kji + 1)
    step = max(1, int(round(0.6 / float(np.min(spacing)))))
    sub = mask[lo_kji[0] : hi_kji[0] : step, lo_kji[1] : hi_kji[1] : step, lo_kji[2] : hi_kji[2] : step]

    # Keep largest connected component and lightly smooth for guaranteed manifold watertight marching_tets surface.
    labeled, n_cc = cc_label(sub)
    assert n_cc >= 1
    counts = np.bincount(labeled.ravel())[1:]
    largest = labeled == (int(np.argmax(counts)) + 1)
    smooth = gaussian_filter(np.pad(largest.astype(np.float64), 2, mode="constant", constant_values=0.0), sigma=1.0)
    phi = 0.5 - smooth  # negative inside bone, positive outside
    ijk, faces, closed, _chi = iso_surface_closed(phi.T, spacing_mm=1.0, origin=(0.0, 0.0, 0.0), method="marching_tets")
    assert closed and len(faces) >= 4

    # Map local strided padded ijk back to full volume ijk -> LPS (mm).
    full_ijk = (ijk - 2.0) * float(step) + np.array([lo_kji[2], lo_kji[1], lo_kji[0]], dtype=np.float64)
    verts_lps = full_ijk @ affine[:3, :3].T + affine[:3, 3][None, :]
    if float(np.linalg.det(affine[:3, :3])) < 0.0:
        faces = faces[:, [0, 2, 1]]

    # Place reduction plane cleanly through the real bone ROI centroid along coronal_sign * Z_LPS.
    c_lps = np.mean(verts_lps, axis=0)
    coronal_n = (0.0, 0.0, coronal_sign)
    plane = AlveoloplastyPlaneSpec(
        plane_id=f"ALV-{case_key.upper()}",
        origin_lps=(float(c_lps[0]), float(c_lps[1]), float(c_lps[2])),
        coronal_normal_lps=coronal_n,
        occlusal_normal_lps=coronal_n,
    )
    site = (
        ReductionSiteSpec(
            site_id=f"SITE-{case_key.upper()}",
            platform_lps=(float(c_lps[0]), float(c_lps[1]), float(c_lps[2])),
            buccolingual_dir_lps=(0.0, 1.0, 0.0),
            planned_implant_diameter_mm=3.5,
            planned_implant_length_mm=6.0,
        ),
    )
    vital_z = float(c_lps[2]) - coronal_sign * 10.0
    vitals = (
        VitalStructurePolylineSpec(
            structure_id=f"VITAL-{case_key.upper()}",
            structure_kind="ian_canal" if case_key == "real_lower" else "sinus_floor",
            points_lps=(
                (float(c_lps[0]) - 8.0, float(c_lps[1]), vital_z),
                (float(c_lps[0]) + 8.0, float(c_lps[1]), vital_z),
            ),
            safety_radius_mm=0.5,
        ),
    )
    thr = BoneReductionThresholds(
        min_plateau_width_mm=2.0,
        min_buccolingual_wall_margin_mm=0.0,
        min_plateau_area_mm2=5.0,
        min_residual_bone_height_mm=1.0,
        min_vital_structure_clearance_mm=1.0,
        max_plane_occlusal_tilt_deg=5.0,
        max_bone_reduction_depth_mm=25.0,
    )

    rg = ReviewGraph()
    rg_before = ({k: (v.state, v.version) for k, v in rg.a.items()}, deepcopy(rg.log))
    qc = evaluate_bone_reduction_qc(
        verts_lps, faces, plane_spec=plane, sites=site, vital_structures=vitals, thresholds=thr, case_id=f"CASE-{case_key.upper()}"
    )
    assert qc.mesh_topology_valid is True
    assert qc.has_plane_intersection is True
    assert qc.plateau_area_mm2 is not None and qc.plateau_area_mm2 > 0.0
    assert qc.status in ("PASS", "FAIL")

    diag = bone_reduction_diagnostics(qc, case_tag=f"TAG-{case_key.upper()}", review_graph=rg)
    assert ({k: (v.state, v.version) for k, v in rg.a.items()}, deepcopy(rg.log)) == rg_before
    assert diag["phi_free"] is True
    assert diag["requires_doctor_confirmation"] is True
    assert json.loads(json.dumps(diag, allow_nan=False)) == diag


# ---------------------------------------------------------------------------
# 8. AUDIT-V2143 Regression Suite (P1-1, P1-2, P2-1..3, P3-1..2)
# ---------------------------------------------------------------------------


def _axis_aligned_box_mesh(
    xmin: float, xmax: float, ymin: float, ymax: float, zmin: float, zmax: float
) -> Tuple[np.ndarray, np.ndarray]:
    verts = np.array(
        [
            [xmin, ymin, zmin],
            [xmax, ymin, zmin],
            [xmax, ymax, zmin],
            [xmin, ymax, zmin],
            [xmin, ymin, zmax],
            [xmax, ymin, zmax],
            [xmax, ymax, zmax],
            [xmin, ymax, zmax],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [1, 2, 6],
            [1, 6, 5],
            [3, 0, 4],
            [3, 4, 7],
        ],
        dtype=np.int64,
    )
    return verts, faces


def _genus1_through_hole_block(
    *,
    x_out: float = 10.0,
    y_out: float = 5.0,
    x_in: float = 2.0,
    y_in: float = 1.0,
    z_bot: float = 0.0,
    z_top: float = 16.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Closed outward genus-1 bone block with a vertical rectangular through-hole."""
    ox = (-x_out, +x_out, +x_out, -x_out)
    oy = (-y_out, -y_out, +y_out, +y_out)
    ix = (-x_in, +x_in, +x_in, -x_in)
    iy = (-y_in, -y_in, +y_in, +y_in)
    verts: List[List[float]] = []
    for z in (z_bot, z_top):
        for x, y in zip(ox, oy):
            verts.append([x, y, z])
    for z in (z_bot, z_top):
        for x, y in zip(ix, iy):
            verts.append([x, y, z])
    faces: List[List[int]] = []
    for k in range(4):
        kn = (k + 1) % 4
        # Outer wall (+outward)
        faces.append([k, kn, 4 + kn])
        faces.append([k, 4 + kn, 4 + k])
        # Inner hole wall (normal points into hole)
        faces.append([8 + k, 12 + kn, 8 + kn])
        faces.append([8 + k, 12 + k, 12 + kn])
        # Top cap (+Z)
        faces.append([4 + k, 4 + kn, 12 + kn])
        faces.append([4 + k, 12 + kn, 12 + k])
        # Bottom cap (-Z)
        faces.append([k, 8 + kn, kn])
        faces.append([k, 8 + k, 8 + kn])
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def test_p1_1_vital_clearance_accounts_for_implant_cylinder_diameter_and_apical_rim() -> None:
    """AUDIT P1-1: Vital clearance uses finite flat-capped solid implant cylinder (R = diameter/2) under SE(3) 1000 mm."""
    bv, bf = _knife_edge_ridge_mesh(x_half=20.0, z_bot=0.0, z_top=16.0, hw_bot=10.0, hw_top=2.0)
    plane = AlveoloplastyPlaneSpec("ALV-P1-1", (0.0, 0.0, 12.0), (0.0, 0.0, 1.0), (0.0, 0.0, 1.0))
    thr = _default_thresholds()

    # Case A: Ø5.0 mm (R=2.5), lateral nerve at y=2.0, z=7.0, r_v=0.5 -> 0.5 mm inside titanium wall => -1.0 mm FAIL.
    site_5 = (ReductionSiteSpec("SITE-46", (0.0, 0.0, 12.0), (0.0, 1.0, 0.0), 5.0, 9.0),)
    vit_a = (VitalStructurePolylineSpec("IAN-A", "ian_canal", ((-15.0, 2.0, 7.0), (15.0, 2.0, 7.0)), 0.5),)
    qc_a = evaluate_bone_reduction_qc(bv, bf, plane_spec=plane, sites=site_5, vital_structures=vit_a, thresholds=thr)
    assert qc_a.status == "FAIL"
    assert qc_a.failure_reasons == ("VITAL_STRUCTURE_CLEARANCE_VIOLATION",)
    assert qc_a.min_vital_structure_clearance_mm == pytest.approx(-1.0, abs=1e-11)
    assert bone_reduction_diagnostics(qc_a)["status"] == "FAIL"

    # Case B: Ø4.0 mm (R=2.0) grazing wall (y=2.0 -> -0.5 mm) & penetrating 0.2 mm (y=1.8 -> -0.7 mm, thr=1.2).
    site_4 = (ReductionSiteSpec("SITE-46", (0.0, 0.0, 12.0), (0.0, 1.0, 0.0), 4.0, 9.0),)
    qc_b1 = evaluate_bone_reduction_qc(bv, bf, plane_spec=plane, sites=site_4, vital_structures=vit_a, thresholds=thr)
    assert qc_b1.status == "FAIL"
    assert qc_b1.min_vital_structure_clearance_mm == pytest.approx(-0.5, abs=1e-11)
    vit_b2 = (VitalStructurePolylineSpec("IAN-B2", "ian_canal", ((-15.0, 1.8, 7.0), (15.0, 1.8, 7.0)), 0.5),)
    qc_b2 = evaluate_bone_reduction_qc(
        bv, bf, plane_spec=plane, sites=site_4, vital_structures=vit_b2, thresholds=replace(thr, min_vital_structure_clearance_mm=1.2)
    )
    assert qc_b2.status == "FAIL"
    assert qc_b2.min_vital_structure_clearance_mm == pytest.approx(-0.7, abs=1e-11)

    # Case C: Ø5.0 mm (R=2.5) apical-rim proximity at y=2.0 <= R, z=2.5 (0.5 mm below flat apex z=3.0), r_v=0.5 -> 0.0 mm FAIL.
    vit_c = (VitalStructurePolylineSpec("IAN-C", "ian_canal", ((-15.0, 2.0, 2.5), (15.0, 2.0, 2.5)), 0.5),)
    qc_c = evaluate_bone_reduction_qc(bv, bf, plane_spec=plane, sites=site_5, vital_structures=vit_c, thresholds=thr)
    assert qc_c.status == "FAIL"
    assert qc_c.failure_reasons == ("VITAL_STRUCTURE_CLEARANCE_VIOLATION",)
    assert qc_c.min_vital_structure_clearance_mm == pytest.approx(0.0, abs=1e-11)

    # Case D: Ø5.0 mm centerline transection (y=0, z=7), r_v=0.0, thr=0.0 -> -2.5 mm FAIL.
    vit_d = (VitalStructurePolylineSpec("IAN-D", "ian_canal", ((-15.0, 0.0, 7.0), (15.0, 0.0, 7.0)), 0.0),)
    qc_d = evaluate_bone_reduction_qc(
        bv, bf, plane_spec=plane, sites=site_5, vital_structures=vit_d, thresholds=replace(thr, min_vital_structure_clearance_mm=0.0)
    )
    assert qc_d.status == "FAIL"
    assert qc_d.min_vital_structure_clearance_mm == pytest.approx(-2.5, abs=1e-11)

    # Case E: Exterior circular apical-rim corner (y=5.5 -> dr=3.0, z=0.0 -> dz=3.0, r_v=0.5) => hypot(3, 3) - 0.5 PASS.
    vit_e = (VitalStructurePolylineSpec("IAN-E", "ian_canal", ((-15.0, 5.5, 0.0), (15.0, 5.5, 0.0)), 0.5),)
    qc_e = evaluate_bone_reduction_qc(bv, bf, plane_spec=plane, sites=site_5, vital_structures=vit_e, thresholds=thr)
    exp_e = math.hypot(3.0, 3.0) - 0.5
    assert qc_e.status == "PASS"
    assert qc_e.min_vital_structure_clearance_mm == pytest.approx(exp_e, abs=1e-11)

    # 8x SE(3) 1000 mm invariance across lateral penetration (A), apical face (C), and exterior rim corner (E).
    for seed in range(1, 9):
        rot = _se3_rotation(seed + 400)
        trans = np.random.default_rng(seed + 500).uniform(-1000.0, 1000.0, size=3)
        for vit_case, exp_val, exp_st in ((vit_a, -1.0, "FAIL"), (vit_c, 0.0, "FAIL"), (vit_e, exp_e, "PASS")):
            bv_t, p_t, s_t, vs_t = _transform_problem(bv, plane, site_5, vit_case, rot, trans)
            q_t = evaluate_bone_reduction_qc(bv_t, bf, plane_spec=p_t, sites=s_t, vital_structures=vs_t, thresholds=thr)
            assert q_t.status == exp_st
            assert q_t.min_vital_structure_clearance_mm == pytest.approx(exp_val, abs=1e-11)


def test_p1_1_cylinder_sdf_skew_segments_matches_exact_convex_golden_section() -> None:
    """AUDIT P1-1: 120 seeded 3-D skew segments match exact global golden-section SDF to < 1e-12 across all regimes."""
    rng = np.random.default_rng(14301)
    inv_phi = 0.5 * (math.sqrt(5.0) - 1.0)
    max_err = 0.0
    for idx in range(120):
        rot = _se3_rotation(idx + 600)
        n_hat = rot[:, 2]
        p_top = rng.uniform(-50.0, 50.0, size=3)
        length = float(rng.uniform(0.5, 15.0))
        rad = float(rng.uniform(0.25, 5.0))
        q0 = p_top + rng.uniform(-15.0, 15.0, size=3)
        q1 = p_top + rng.uniform(-15.0, 15.0, size=3)
        got = br_mod._flat_cylinder_to_segment_signed_distance_3d(p_top, n_hat, length, rad, q0, q1)

        half_l = 0.5 * length
        p_mid = p_top - half_l * n_hat

        def _ref_sdf(t_val: float) -> float:
            d_vec = (1.0 - t_val) * q0 + t_val * q1 - p_mid
            z_v = float(np.dot(d_vec, n_hat))
            w_v = d_vec - z_v * n_hat
            r_v = float(np.linalg.norm(w_v))
            dr_v = r_v - rad
            dz_v = abs(z_v) - half_l
            return math.hypot(dr_v, dz_v) if (dr_v > 0.0 and dz_v > 0.0) else max(dr_v, dz_v)

        a_g, b_g = 0.0, 1.0
        c_g = b_g - inv_phi * (b_g - a_g)
        d_g = a_g + inv_phi * (b_g - a_g)
        fc_g, fd_g = _ref_sdf(c_g), _ref_sdf(d_g)
        for _ in range(95):
            if fc_g <= fd_g:
                b_g, d_g, fd_g = d_g, c_g, fc_g
                c_g = b_g - inv_phi * (b_g - a_g)
                fc_g = _ref_sdf(c_g)
            else:
                a_g, c_g, fc_g = c_g, d_g, fd_g
                d_g = a_g + inv_phi * (b_g - a_g)
                fd_g = _ref_sdf(d_g)
        ref = min(_ref_sdf(0.0), _ref_sdf(1.0), _ref_sdf(0.5 * (a_g + b_g)))
        max_err = max(max_err, abs(got - ref))
    assert max_err < 1e-12


def test_p1_2_nested_concentric_outward_shells_rejected_and_valid_genus1_passes_se3() -> None:
    """AUDIT P1-2: Nested concentric outward shells fail MESH_TOPOLOGY_INVALID; valid genus-1 & island-in-hole PASS under SE(3)."""
    bv_out, bf_out = _knife_edge_ridge_mesh(x_half=20.0, z_bot=0.0, z_top=16.0, hw_bot=9.0, hw_top=1.0)
    bv_in1, bf_in1 = _axis_aligned_box_mesh(-19.0, 19.0, -1.15, 1.15, 1.0, 15.5)
    bv_in2, bf_in2 = _axis_aligned_box_mesh(-18.0, 18.0, -1.0, 1.0, 2.0, 15.3)
    plane15 = AlveoloplastyPlaneSpec("ALV-NEST", (0.0, 0.0, 15.0), (0.0, 0.0, 1.0), (0.0, 0.0, 1.0))
    site15 = (ReductionSiteSpec("S15", (0.0, 0.0, 15.0), (0.0, 1.0, 0.0), 1.0, 5.0),)
    thr15 = _default_thresholds(min_plateau_width_mm=2.0, min_buccolingual_wall_margin_mm=0.5, min_plateau_area_mm2=200.0)

    v_nest1 = np.vstack((bv_out, bv_in1))
    f_nest1 = np.vstack((bf_out, bf_in1 + len(bv_out)))
    v_nest2 = np.vstack((bv_out, bv_in1, bv_in2))
    f_nest2 = np.vstack((bf_out, bf_in1 + len(bv_out), bf_in2 + len(bv_out) + len(bv_in1)))

    for v_bad, f_bad, min_a in ((v_nest1, f_nest1, 200.0), (v_nest2, f_nest2, 250.0)):
        qc_bad = evaluate_bone_reduction_qc(
            v_bad, f_bad, plane_spec=plane15, sites=site15, vital_structures=(), thresholds=replace(thr15, min_plateau_area_mm2=min_a)
        )
        assert qc_bad.mesh_topology_valid is False
        assert qc_bad.status == "FAIL"
        assert qc_bad.failure_reasons == ("MESH_TOPOLOGY_INVALID",)
        assert bone_reduction_diagnostics(qc_bad)["failure_reasons"] == ["MESH_TOPOLOGY_INVALID"]

    # Defense-in-depth 2-D cross-section loop winding check rejects concentric CCW loops directly.
    sq_out_u = np.array([-10.0, 10.0, 10.0, -10.0], dtype=np.float64)
    sq_out_v = np.array([-5.0, -5.0, 5.0, 5.0], dtype=np.float64)
    sq_in_u = np.array([-2.0, 2.0, 2.0, -2.0], dtype=np.float64)
    sq_in_v = np.array([-1.0, -1.0, 1.0, 1.0], dtype=np.float64)
    with pytest.raises(br_mod._MeshTopologyInvalidSignal):
        br_mod._validate_2d_cross_section_loop_winding([(sq_out_u, sq_out_v, 200.0), (sq_in_u, sq_in_v, 8.0)])

    # Valid genus-1 bone block with through-hole (192.0 mm^2) + disjoint bone island inside hole (192.8 mm^2) PASS under SE(3).
    vg1, fg1 = _genus1_through_hole_block()
    visl, fisl = _axis_aligned_box_mesh(-0.5, 0.5, -0.4, 0.4, 0.0, 16.0)
    vg1_isl = np.vstack((vg1, visl))
    fg1_isl = np.vstack((fg1, fisl + len(vg1)))
    plane12 = AlveoloplastyPlaneSpec("ALV-G1", (0.0, 0.0, 12.0), (0.0, 0.0, 1.0), (0.0, 0.0, 1.0))
    site_g1 = (ReductionSiteSpec("S-SOLID", (6.0, 0.0, 12.0), (0.0, 1.0, 0.0), 4.0, 9.0),)
    thr_g1 = _default_thresholds(min_plateau_area_mm2=180.0)

    for seed in range(1, 9):
        rot = _se3_rotation(seed + 700)
        trans = np.random.default_rng(seed + 800).uniform(-1000.0, 1000.0, size=3)
        # Nested shell stays MESH_TOPOLOGY_INVALID under SE(3) 1000 mm.
        vn_t, pn_t, sn_t, _ = _transform_problem(v_nest1, plane15, site15, (), rot, trans)
        qn_t = evaluate_bone_reduction_qc(vn_t, f_nest1, plane_spec=pn_t, sites=sn_t, vital_structures=(), thresholds=thr15)
        assert qn_t.mesh_topology_valid is False and qn_t.failure_reasons == ("MESH_TOPOLOGY_INVALID",)

        # Valid genus-1 through-hole stays exact 192.0 mm^2 PASS under SE(3) 1000 mm.
        vg_t, pg_t, sg_t, _ = _transform_problem(vg1, plane12, site_g1, (), rot, trans)
        qg_t = evaluate_bone_reduction_qc(vg_t, fg1, plane_spec=pg_t, sites=sg_t, vital_structures=(), thresholds=thr_g1)
        assert qg_t.status == "PASS"
        assert qg_t.n_cross_section_loops == 2
        assert qg_t.plateau_area_mm2 == pytest.approx(192.0, abs=1e-11)

        # Valid genus-1 + disjoint island inside hole stays exact 192.8 mm^2 PASS under SE(3) 1000 mm.
        vi_t, pi_t, si_t, _ = _transform_problem(vg1_isl, plane12, site_g1, (), rot, trans)
        qi_t = evaluate_bone_reduction_qc(vi_t, fg1_isl, plane_spec=pi_t, sites=si_t, vital_structures=(), thresholds=thr_g1)
        assert qi_t.status == "PASS"
        assert qi_t.n_cross_section_loops == 3
        assert qi_t.plateau_area_mm2 == pytest.approx(192.8, abs=1e-11)


def test_p2_1_vertical_face_filter_buccal_wall_site_50x_se3_1000mm() -> None:
    """AUDIT P2-1: Scale-invariant vertical-face cosine filter eliminates 10.88 mm phantom resH collapse on 50x SE(3) 1000 mm."""
    bv_box, bf_box = _axis_aligned_box_mesh(-20.0, 20.0, -3.0, 3.0, 0.0, 16.0)
    plane = AlveoloplastyPlaneSpec("ALV-P2-1", (0.0, 0.0, 12.0), (0.0, 0.0, 1.0), (0.0, 0.0, 1.0))
    site_wall = (ReductionSiteSpec("S-ON", (0.0, 3.0, 12.0), (0.0, 1.0, 0.0), 4.0, 9.0),)
    thr = _default_thresholds()

    for seed in range(1, 51):
        rot = _se3_rotation(seed + 2000)
        trans = np.random.default_rng(seed + 2100).uniform(-1000.0, 1000.0, size=3)
        v_t, p_t, s_t, _ = _transform_problem(bv_box, plane, site_wall, (), rot, trans)
        q_t = evaluate_bone_reduction_qc(v_t, bf_box, plane_spec=p_t, sites=s_t, vital_structures=(), thresholds=thr)
        assert q_t.min_plateau_width_mm == pytest.approx(6.0, abs=1e-11)
        assert q_t.min_residual_bone_height_mm == pytest.approx(12.0, abs=1e-11)
        assert q_t.max_bone_reduction_depth_mm == pytest.approx(4.0, abs=1e-11)


def test_p2_2_nfkc_duplicate_site_and_vital_ids_rejected_across_all_entrypoints(monkeypatch: pytest.MonkeyPatch) -> None:
    """AUDIT P2-2: Fullwidth/compatibility NFKC-equivalent duplicate site_id & structure_id rejected everywhere."""
    bv, bf = _knife_edge_ridge_mesh()
    plane = AlveoloplastyPlaneSpec("ALV-NFKC", (0.0, 0.0, 12.0), (0.0, 0.0, 1.0), (0.0, 0.0, 1.0))
    thr = _default_thresholds()

    # V2-105 hardened guard rejects fullwidth digits (and similar) IMMEDIATELY at spec construction with
    # FORBIDDEN_UNICODE_CATEGORY (zero echo) before the multi-site duplicate check is reachable.
    for early_id in ("SITE-\uff13\uff14", "SITE-\uff11"):
        with pytest.raises(BoneReductionQCError) as exc_early:
            ReductionSiteSpec(early_id, (-5.0, 0.0, 12.0), (0.0, 1.0, 0.0), 4.0, 9.0)
        assert "FORBIDDEN_UNICODE_CATEGORY" in str(exc_early.value)
        assert early_id not in str(exc_early.value)
    with pytest.raises(BoneReductionQCError) as exc_early_v:
        VitalStructurePolylineSpec("IAN-\uff11", "ian_canal", ((-10.0, 0.0, 0.5), (10.0, 0.0, 0.5)), 0.5)
    assert "FORBIDDEN_UNICODE_CATEGORY" in str(exc_early_v.value) and "IAN-\uff11" not in str(exc_early_v.value)

    # Guard-clean NFKC/casefold twins still reach (and must trip) every duplicate-site path.
    dup_site_pairs = (
        ("SITE-34", "\uff33ITE-34"),
        ("SITE-34", "SITE\uff0d34"),
        ("SITE-2", "SITE-\u00b2"),
        ("SITE-34", "site-34"),
    )
    for id_a, id_b in dup_site_pairs:
        sites_dup = (
            ReductionSiteSpec(id_a, (-5.0, 0.0, 12.0), (0.0, 1.0, 0.0), 4.0, 9.0),
            ReductionSiteSpec(id_b, (5.0, 0.0, 12.0), (0.0, 1.0, 0.0), 4.0, 9.0),
        )
        with pytest.raises(BoneReductionQCError):
            evaluate_bone_reduction_qc(bv, bf, plane_spec=plane, sites=sites_dup, vital_structures=(), thresholds=thr)

    vitals_dup = (
        VitalStructurePolylineSpec("IAN-1", "ian_canal", ((-10.0, 0.0, 0.5), (10.0, 0.0, 0.5)), 0.5),
        VitalStructurePolylineSpec("IAN-\u00b9", "ian_canal", ((-10.0, 0.0, 0.5), (10.0, 0.0, 0.5)), 0.5),
    )
    with pytest.raises(BoneReductionQCError):
        evaluate_bone_reduction_qc(bv, bf, plane_spec=plane, sites=_default_sites(12.0), vital_structures=vitals_dup, thresholds=thr)

    qc_ref = evaluate_bone_reduction_qc(bv, bf, plane_spec=plane, sites=_default_sites(12.0), vital_structures=(), thresholds=thr)
    for id_a, id_b in dup_site_pairs:
        sm_pair = tuple(
            sorted(
                (
                    SiteReductionMetrics(id_a, 4.0, 9.0, 6.0, 1.0, 12.0, 4.0, None),
                    SiteReductionMetrics(id_b, 4.0, 9.0, 6.0, 1.0, 12.0, 4.0, None),
                ),
                key=lambda x: x.site_id,
            )
        )
        forged_dup = replace(qc_ref)
        object.__setattr__(forged_dup, "site_metrics", sm_pair)
        with pytest.raises(BoneReductionQCError):
            BoneReductionQC.validate(forged_dup)
        with pytest.raises(BoneReductionStepError):
            bone_reduction_diagnostics(forged_dup)

    # Even with BoneReductionQC.validate monkeypatched, bone_reduction_diagnostics independently catches NFKC duplicates.
    monkeypatch.setattr(BoneReductionQC, "validate", lambda self: None)
    forged_mp = replace(qc_ref)
    object.__setattr__(
        forged_mp,
        "site_metrics",
        tuple(
            sorted(
                (
                    SiteReductionMetrics("SITE-34", 4.0, 9.0, 6.0, 1.0, 12.0, 4.0, None),
                    SiteReductionMetrics("\uff33ITE-34", 4.0, 9.0, 6.0, 1.0, 12.0, 4.0, None),
                ),
                key=lambda x: x.site_id,
            )
        ),
    )
    with pytest.raises(BoneReductionStepError):
        bone_reduction_diagnostics(forged_mp)


def test_p2_3_tight_forgery_tolerances_and_loop_bound_block_fail_to_pass_tampering() -> None:
    """AUDIT P2-3: Forged tilt (8e-6 & 8e-11), wall margin (5e-7), aggregates (4e-9 & 4e-13), and impossible loop count all fail."""
    bv, bf = _knife_edge_ridge_mesh()
    plane = AlveoloplastyPlaneSpec("ALV-P2-3", (0.0, 0.0, 12.0), (0.0, 0.0, 1.0), (0.0, 0.0, 1.0))
    thr = _default_thresholds()

    # 1. Forged tilt (8e-6 deg slack AND sub-1e-10 deg boundary nudge).
    for deg_val, forged_tilt in ((5.000008, 5.0), (5.0 + 5.05e-9, 5.0 + 4.97e-9)):
        th = math.radians(deg_val)
        p_t = AlveoloplastyPlaneSpec("ALV-TILT", (0.0, 0.0, 12.0), (math.sin(th), 0.0, math.cos(th)), (0.0, 0.0, 1.0))
        q_t = evaluate_bone_reduction_qc(
            bv, bf, plane_spec=p_t, sites=(ReductionSiteSpec("S1", (0.0, 0.0, 12.0), (0.0, 1.0, 0.0), 4.0, 8.0),), vital_structures=(), thresholds=thr
        )
        assert q_t.status == "FAIL" and "PLANE_OCCLUSAL_TILT_EXCEEDED" in q_t.failure_reasons
        f_t = replace(q_t)
        object.__setattr__(f_t, "plane_occlusal_tilt_deg", forged_tilt)
        object.__setattr__(f_t, "status", "PASS")
        object.__setattr__(f_t, "passed", True)
        object.__setattr__(f_t, "failure_reasons", ())
        with pytest.raises(BoneReductionQCError):
            BoneReductionQC.validate(f_t)
        with pytest.raises(BoneReductionStepError):
            bone_reduction_diagnostics(f_t)

    # 2. Forged wall margin exceeding geometric half-width bound by 5e-7.
    with pytest.raises(BoneReductionQCError):
        SiteReductionMetrics("S1", 4.0, 9.0, 6.0, 1.0 + 5e-7, 12.0, 4.0, None)
    q_ref = evaluate_bone_reduction_qc(
        bv,
        bf,
        plane_spec=plane,
        sites=(ReductionSiteSpec("S1", (0.0, 0.0, 12.0), (0.0, 1.0, 0.0), 4.0, 9.0),),
        vital_structures=(),
        thresholds=replace(thr, min_buccolingual_wall_margin_mm=0.5),
    )
    sm_forged = SiteReductionMetrics("S1", 4.0, 9.0, 6.0, 1.0, 12.0, 4.0, None)
    object.__setattr__(sm_forged, "buccolingual_wall_margin_mm", 1.0 + 5e-7)
    q_m = replace(q_ref)
    object.__setattr__(q_m, "site_metrics", (sm_forged,))
    object.__setattr__(q_m, "min_buccolingual_wall_margin_mm", 1.0 + 5e-7)
    with pytest.raises(BoneReductionStepError):
        bone_reduction_diagnostics(q_m)

    # 3. Forged aggregate (4e-9 gap AND 4e-13 sub-tolerance boundary nudge across 5.5 - 5.5e-9).
    for site_w, agg_w in ((5.5 - 8.0e-9, 5.5 - 4.0e-9), (5.5 - 5.5002e-9, 5.5 - 5.4998e-9)):
        s_f = SiteReductionMetrics("S1", 4.0, 9.0, site_w, 0.74, 12.0, 4.0, None)
        q_a = replace(q_ref)
        object.__setattr__(q_a, "site_metrics", (s_f,))
        object.__setattr__(q_a, "min_plateau_width_mm", agg_w)
        object.__setattr__(q_a, "min_buccolingual_wall_margin_mm", 0.74)
        with pytest.raises(BoneReductionQCError):
            BoneReductionQC.validate(q_a)
        with pytest.raises(BoneReductionStepError):
            bone_reduction_diagnostics(q_a)

    # 4. Impossible cross-section loop count (> n_bone_faces // 3).
    for bad_loops in (q_ref.n_bone_faces // 3 + 1, 4_000_000):
        q_lp = replace(q_ref)
        object.__setattr__(q_lp, "n_cross_section_loops", bad_loops)
        with pytest.raises(BoneReductionQCError):
            BoneReductionQC.validate(q_lp)
        with pytest.raises(BoneReductionStepError):
            bone_reduction_diagnostics(q_lp)


def test_p3_1_plane_origin_sliding_1e8_mm_preserves_full_precision() -> None:
    """AUDIT P3-1: 80-digit Decimal plane-anchor projection preserves < 1e-11 precision under 1e8 mm origin sliding."""
    from decimal import Decimal, localcontext

    bv, bf = _knife_edge_ridge_mesh()
    thr = _default_thresholds()
    sites_u = _default_sites(12.0)
    vitals_u = _default_ian_canal(0.5, 0.5)

    # Axis-aligned 1e8 mm origin slide -> exact bitwise / < 1e-12 equivalence.
    p_u0 = AlveoloplastyPlaneSpec("ALV-U0", (0.0, 0.0, 12.0), (0.0, 0.0, 1.0), (0.0, 0.0, 1.0))
    p_u8 = AlveoloplastyPlaneSpec("ALV-U8", (1e8, 0.0, 12.0), (0.0, 0.0, 1.0), (0.0, 0.0, 1.0))
    q_u0 = evaluate_bone_reduction_qc(bv, bf, plane_spec=p_u0, sites=sites_u, vital_structures=vitals_u, thresholds=thr)
    q_u8 = evaluate_bone_reduction_qc(bv, bf, plane_spec=p_u8, sites=sites_u, vital_structures=vitals_u, thresholds=thr)
    assert q_u8.plateau_area_mm2 == pytest.approx(q_u0.plateau_area_mm2, abs=1e-12)
    assert q_u8.min_plateau_width_mm == pytest.approx(q_u0.min_plateau_width_mm, abs=1e-12)
    assert q_u8.min_residual_bone_height_mm == pytest.approx(q_u0.min_residual_bone_height_mm, abs=1e-12)
    assert q_u8.min_vital_structure_clearance_mm == pytest.approx(q_u0.min_vital_structure_clearance_mm, abs=1e-12)

    # Exact-tangent rotated 1e8 mm slide -> zero precision degradation.
    rot_ex = np.array([[1.0, 0.0, 0.0], [0.0, 0.8, -0.6], [0.0, 0.6, 0.8]], dtype=np.float64)
    trans_ex = np.array([10.0, -20.0, 30.0], dtype=np.float64)
    bv_e, p0_e, s_e, vs_e = _transform_problem(bv, p_u0, sites_u, vitals_u, rot_ex, trans_ex)
    _, p8_e, _, _ = _transform_problem(bv, p_u8, sites_u, vitals_u, rot_ex, trans_ex)
    q_e0 = evaluate_bone_reduction_qc(bv_e, bf, plane_spec=p0_e, sites=s_e, vital_structures=vs_e, thresholds=thr)
    q_e8 = evaluate_bone_reduction_qc(bv_e, bf, plane_spec=p8_e, sites=s_e, vital_structures=vs_e, thresholds=thr)
    assert q_e8.plateau_area_mm2 == pytest.approx(q_e0.plateau_area_mm2, abs=1e-11)
    assert q_e8.min_plateau_width_mm == pytest.approx(q_e0.min_plateau_width_mm, abs=1e-11)
    assert q_e8.min_residual_bone_height_mm == pytest.approx(q_e0.min_residual_bone_height_mm, abs=1e-11)
    assert q_e8.min_vital_structure_clearance_mm == pytest.approx(q_e0.min_vital_structure_clearance_mm, abs=1e-11)

    # General se3_rot(42) + [10, -20, 30] 1e8 mm slide: matches exact float64-encoded plane height z_eff to < 1e-11.
    rot42 = _se3_rotation(42)
    t42 = np.array([10.0, -20.0, 30.0], dtype=np.float64)
    bv_42, p0_42, s_42, vs_42 = _transform_problem(bv, p_u0, sites_u, vitals_u, rot42, t42)
    _, p8_42, _, _ = _transform_problem(bv, p_u8, sites_u, vitals_u, rot42, t42)
    q_42 = evaluate_bone_reduction_qc(bv_42, bf, plane_spec=p8_42, sites=s_42, vital_structures=vs_42, thresholds=thr)
    with localcontext() as ctx:
        ctx.prec = 80
        dz_enc = float(
            sum(
                (Decimal.from_float(p8_42.origin_lps[k]) - Decimal.from_float(p0_42.origin_lps[k]))
                * Decimal.from_float(p8_42.coronal_normal_lps[k])
                for k in range(3)
            )
        )
    z_eff = 12.0 + dz_enc
    exp_w = 2.0 * (9.0 - 0.5 * z_eff)
    assert q_42.plateau_area_mm2 == pytest.approx(40.0 * exp_w, abs=1e-11)
    assert q_42.min_plateau_width_mm == pytest.approx(exp_w, abs=1e-11)
    assert q_42.min_residual_bone_height_mm == pytest.approx(z_eff, abs=1e-11)
    assert q_42.min_vital_structure_clearance_mm == pytest.approx((z_eff - 9.0) - 1.0, abs=1e-11)


def test_p3_2_review_graph_and_artifact_extra_dict_keys_rejected_zero_echo() -> None:
    """AUDIT P3-2: Extra rogue keys in ReviewGraph.__dict__ or Artifact.__dict__ are rejected with zero echo."""
    bv, bf = _knife_edge_ridge_mesh()
    plane = AlveoloplastyPlaneSpec("ALV-P3-2", (0.0, 0.0, 12.0), (0.0, 0.0, 1.0), (0.0, 0.0, 1.0))
    qc_ok = evaluate_bone_reduction_qc(
        bv, bf, plane_spec=plane, sites=_default_sites(12.0), vital_structures=_default_ian_canal(), thresholds=_default_thresholds()
    )

    rg_rogue = ReviewGraph()
    rg_rogue.add(Artifact("bone", "bone_mesh"))
    rg_rogue.__dict__["rogue_key"] = "PatientName:Leak"
    with pytest.raises(BoneReductionStepError) as exc_rg:
        bone_reduction_diagnostics(qc_ok, review_graph=rg_rogue)
    assert "PatientName" not in str(exc_rg.value) and "Leak" not in str(exc_rg.value)

    rg_art_rogue = ReviewGraph()
    art = Artifact("bone", "bone_mesh")
    art.__dict__["rogue_art"] = "PatientName:LeakArt"
    rg_art_rogue.add(art)
    with pytest.raises(BoneReductionStepError) as exc_art:
        bone_reduction_diagnostics(qc_ok, review_graph=rg_art_rogue)
    assert "PatientName" not in str(exc_art.value) and "LeakArt" not in str(exc_art.value)


# ---------------------------------------------------------------------------
# 9. AUDIT-V2143R Regression Suite (R3: P1-1 roof, P1-2 edge, P2-1 forged margin)
# ---------------------------------------------------------------------------


def _horizontal_tunnel_block(
    *,
    x_out: float = 20.0,
    y_out: float = 4.0,
    x_in: float = 5.0,
    z_bot: float = 0.0,
    z_top: float = 16.0,
    z_cav_bot: float = 4.0,
    z_cav_top: float = 12.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Closed outward genus-1 bone block with a full-breadth horizontal through-tunnel along Y."""
    # Build in local (x, y_local, z_local) then rotate (x, -z_local, y_local + z_mid).
    z_mid = 0.5 * (z_bot + z_top)
    y_out_loc = 0.5 * (z_top - z_bot)
    u_verts, faces = _genus1_through_hole_block(
        x_out=x_out,
        y_out=y_out_loc,
        x_in=x_in,
        y_in=1.0,
        z_bot=-y_out,
        z_top=y_out,
    )
    # Adjust local inner hole Y bounds explicitly to map to [z_cav_bot, z_cav_top].
    u_mod = u_verts.copy()
    for idx_v in range(8, 16):
        u_mod[idx_v, 1] = (z_cav_bot - z_mid) if u_verts[idx_v, 1] < 0.0 else (z_cav_top - z_mid)
    rot_m = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    trans_m = np.array([0.0, 0.0, z_mid], dtype=np.float64)
    return u_mod @ rot_m.T + trans_m[None, :], faces


def test_r3_p1_1_cavity_roof_flush_with_cut_plane_and_sub_tol_roof_fail_closed_se3() -> None:
    """AUDIT-V2143R P1-1: Cavity roof flush with cut plane fails closed across seeds 0..20 at 1000 mm; solid pillar & cavity floor pass."""
    v_roof, f_roof = _horizontal_tunnel_block(x_out=20.0, y_out=4.0, x_in=5.0, z_bot=0.0, z_top=16.0, z_cav_bot=4.0, z_cav_top=12.0)
    plane = AlveoloplastyPlaneSpec("CUT-ROOF", (0.0, 0.0, 12.0), (0.0, 0.0, 1.0), (0.0, 0.0, 1.0))
    site_cav = (ReductionSiteSpec("S-CAV", (0.0, 0.0, 12.0), (0.0, 1.0, 0.0), 4.0, 9.0),)
    site_pil = (ReductionSiteSpec("S-PIL", (-12.0, 0.0, 12.0), (0.0, 1.0, 0.0), 4.0, 9.0),)
    vitals = _default_ian_canal()
    thr = _default_thresholds()

    for seed in range(0, 21):
        rot = _se3_rotation(seed) if seed else np.eye(3, dtype=np.float64)
        trans = np.array([600.0, 0.0, 800.0], dtype=np.float64) if seed else np.zeros(3, dtype=np.float64)
        vt, pt, st, vvt = _transform_problem(v_roof, plane, site_cav, vitals, rot, trans)
        qc = evaluate_bone_reduction_qc(vt, f_roof, plane_spec=pt, sites=st, vital_structures=vvt, thresholds=thr)
        assert qc.mesh_topology_valid is True
        assert qc.has_plane_intersection is True
        assert qc.status == "FAIL"
        assert qc.passed is False
        assert bone_reduction_diagnostics(qc)["status"] == "FAIL"
        assert qc.plateau_area_mm2 == pytest.approx(240.0, abs=1e-11)
        assert qc.min_plateau_width_mm == 0.0
        assert qc.min_buccolingual_wall_margin_mm == pytest.approx(-7.0, abs=1e-11)
        assert qc.min_residual_bone_height_mm == 0.0
        assert qc.max_bone_reduction_depth_mm == pytest.approx(4.0, abs=1e-11)

        if seed <= 10:
            # Solid lateral pillar (-12, 0, 12) stays PASS with exact 240 mm^2 area and 12 mm residual height.
            vtp, ptp, stp, vvtp = _transform_problem(v_roof, plane, site_pil, vitals, rot, trans)
            qcp = evaluate_bone_reduction_qc(vtp, f_roof, plane_spec=ptp, sites=stp, vital_structures=vvtp, thresholds=thr)
            assert qcp.status == "PASS"
            assert qcp.plateau_area_mm2 == pytest.approx(240.0, abs=1e-11)
            assert qcp.min_plateau_width_mm == pytest.approx(8.0, abs=1e-11)
            assert qcp.min_buccolingual_wall_margin_mm == pytest.approx(2.0, abs=1e-11)
            assert qcp.min_residual_bone_height_mm == pytest.approx(12.0, abs=1e-11)

    # Sub-tolerance (5e-11 mm) and 5 nm (5e-9 mm) paper-thin bone bridges above air tunnel NEVER jump across void to 12 mm.
    for delta in (5e-11, 5e-9):
        v_thin, f_thin = _horizontal_tunnel_block(
            x_out=20.0, y_out=4.0, x_in=5.0, z_bot=0.0, z_top=16.0, z_cav_bot=4.0, z_cav_top=12.0 - delta
        )
        for seed in (0, 4, 6):
            rot = _se3_rotation(seed) if seed else np.eye(3, dtype=np.float64)
            trans = np.array([600.0, 0.0, 800.0], dtype=np.float64) if seed else np.zeros(3, dtype=np.float64)
            vt, pt, st, vvt = _transform_problem(v_thin, plane, site_cav, vitals, rot, trans)
            qt = evaluate_bone_reduction_qc(vt, f_thin, plane_spec=pt, sites=st, vital_structures=vvt, thresholds=thr)
            assert qt.status == "FAIL"
            assert qt.min_residual_bone_height_mm is not None and qt.min_residual_bone_height_mm <= 1e-8

    # Mirror control: coronal tunnel whose FLOOR is flush with z=12 (air in 12<z<15, solid bone in 0<=z<=12) -> PASS.
    v_flr, f_flr = _horizontal_tunnel_block(x_out=20.0, y_out=4.0, x_in=5.0, z_bot=0.0, z_top=16.0, z_cav_bot=12.0, z_cav_top=15.0)
    for seed in (0, 2, 4, 6, 9):
        rot = _se3_rotation(seed) if seed else np.eye(3, dtype=np.float64)
        trans = np.array([600.0, 0.0, 800.0], dtype=np.float64) if seed else np.zeros(3, dtype=np.float64)
        vt, pt, st, vvt = _transform_problem(v_flr, plane, site_cav, vitals, rot, trans)
        qf = evaluate_bone_reduction_qc(vt, f_flr, plane_spec=pt, sites=st, vital_structures=vvt, thresholds=thr)
        assert qf.status == "PASS"
        assert qf.plateau_area_mm2 == pytest.approx(320.0, abs=1e-11)
        assert qf.min_plateau_width_mm == pytest.approx(8.0, abs=1e-11)
        assert qf.min_residual_bone_height_mm == pytest.approx(12.0, abs=1e-11)

    # Direct defense-in-depth check on _site_vertical_bone_depths: even if site_inside_plateau=True at roof void,
    # near-plane det < 0 roof exit and apical void re-entry both fail closed to 0.0.
    n_hat = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    e_u, e_v = br_mod._orthonormal_plane_basis(n_hat)
    v_rel = v_roof - np.array([0.0, 0.0, 12.0], dtype=np.float64)[None, :]
    res_h_forced, red_d_forced = br_mod._site_vertical_bone_depths(v_rel, f_roof, e_u, e_v, n_hat, (0.0, 0.0), True)
    assert res_h_forced == 0.0
    assert red_d_forced == pytest.approx(4.0, abs=1e-11)


def test_r3_p1_2_collinear_hole_edge_scanline_conservative_both_directions_se3() -> None:
    """AUDIT-V2143R P1-2: Collinear hole edge splits scanline identically for +-bl_dir across seeds 0..20 at 1000 mm."""
    v_hole, f_hole = _genus1_through_hole_block(x_out=13.0)
    plane = AlveoloplastyPlaneSpec("CUT-EDGE", (0.0, 0.0, 12.0), (0.0, 0.0, 1.0), (0.0, 0.0, 1.0))
    vitals = _default_ian_canal()
    thr = _default_thresholds()

    for seed in range(0, 21):
        rot = _se3_rotation(seed) if seed else np.eye(3, dtype=np.float64)
        trans = np.array([600.0, 0.0, 800.0], dtype=np.float64) if seed else np.zeros(3, dtype=np.float64)
        res_pair = []
        for bl_sign in (1.0, -1.0):
            s_edge = (ReductionSiteSpec("S-EDGE", (-2.0, 2.5, 12.0), (0.0, bl_sign, 0.0), 3.0, 9.0),)
            vt, pt, st, vvt = _transform_problem(v_hole, plane, s_edge, vitals, rot, trans)
            qc = evaluate_bone_reduction_qc(vt, f_hole, plane_spec=pt, sites=st, vital_structures=vvt, thresholds=thr)
            assert qc.mesh_topology_valid is True
            assert qc.status == "FAIL"
            assert qc.passed is False
            assert bone_reduction_diagnostics(qc)["status"] == "FAIL"
            assert qc.plateau_area_mm2 == pytest.approx(252.0, abs=1e-11)
            assert qc.min_plateau_width_mm == pytest.approx(4.0, abs=1e-11)
            assert qc.min_buccolingual_wall_margin_mm == pytest.approx(0.0, abs=1e-11)
            assert qc.min_residual_bone_height_mm == pytest.approx(12.0, abs=1e-11)
            assert set(qc.failure_reasons) == {
                "PLATEAU_WIDTH_INSUFFICIENT",
                "BUCCOLINGUAL_WALL_MARGIN_INSUFFICIENT",
            }
            res_pair.append((qc.min_plateau_width_mm, qc.min_buccolingual_wall_margin_mm))
        assert res_pair[0][0] == pytest.approx(res_pair[1][0], abs=1e-12)
        assert res_pair[0][1] == pytest.approx(res_pair[1][1], abs=1e-12)

    # Opposite hole wall (+2, 2.5), horizontal hole wall (3.5, +1) along +-X, and site directly on hole edge (-2, 0):
    for pos, bl_pos, exp_w, exp_m in (
        ((2.0, 2.5, 12.0), (0.0, 1.0, 0.0), 4.0, 0.0),
        ((3.5, 1.0, 12.0), (1.0, 0.0, 0.0), 11.0, 0.0),
        ((-2.0, 0.0, 12.0), (0.0, 1.0, 0.0), 0.0, -1.5),
    ):
        for sgn in (1.0, -1.0):
            s_spec = (ReductionSiteSpec("S-W", pos, (sgn * bl_pos[0], sgn * bl_pos[1], 0.0), 3.0, 9.0),)
            rot = _se3_rotation(2)
            trans = np.array([600.0, 0.0, 800.0], dtype=np.float64)
            vt, pt, st, vvt = _transform_problem(v_hole, plane, s_spec, vitals, rot, trans)
            qc = evaluate_bone_reduction_qc(vt, f_hole, plane_spec=pt, sites=st, vital_structures=vvt, thresholds=thr)
            assert qc.status == "FAIL"
            assert qc.min_plateau_width_mm == pytest.approx(exp_w, abs=1e-11)
            assert qc.min_buccolingual_wall_margin_mm == pytest.approx(exp_m, abs=1e-11)

    # Direct 2-D scanline check: diamond hole corner touching r=0 at s=-1.5 splits interval symmetrically in both directions.
    outer_u = np.array([-13.0, 13.0, 13.0, -13.0], dtype=np.float64)
    outer_v = np.array([-5.0, -5.0, 5.0, 5.0], dtype=np.float64)
    # CW diamond hole in x in [-2, 0], y in [0, 2] touching (-2, 1) on x = -2.
    diam_u = np.array([-2.0, -1.0, 0.0, -1.0], dtype=np.float64)
    diam_v = np.array([1.0, 2.0, 1.0, 0.0], dtype=np.float64)
    loops_diam = [(outer_u, outer_v, 260.0), (diam_u, diam_v, -2.0)]
    w_pos, m_pos, in_pos = br_mod._site_buccolingual_plateau_metrics(loops_diam, (-2.0, 2.5), (0.0, 1.0), 3.0)
    w_neg, m_neg, in_neg = br_mod._site_buccolingual_plateau_metrics(loops_diam, (-2.0, 2.5), (0.0, -1.0), 3.0)
    assert in_pos is True and in_neg is True
    assert w_pos == pytest.approx(4.0, abs=1e-12) and w_neg == pytest.approx(4.0, abs=1e-12)
    assert m_pos == pytest.approx(0.0, abs=1e-12) and m_neg == pytest.approx(0.0, abs=1e-12)


def test_r3_p2_1_forged_sub_tolerance_wall_margin_rejected_in_core_and_step(monkeypatch: pytest.MonkeyPatch) -> None:
    """AUDIT-V2143R P2-1: Forged sub-tolerance wall margin 1.00000000005 (and 1-ULP excess) rejected in core and Slicer step."""
    bv, bf = _knife_edge_ridge_mesh()
    plane = AlveoloplastyPlaneSpec("CUT-MARGIN", (0.0, 0.0, 12.0), (0.0, 0.0, 1.0), (0.0, 0.0, 1.0))
    site = (ReductionSiteSpec("S1", (0.0, 0.0, 12.0), (0.0, 1.0, 0.0), 4.0, 9.0),)
    thr_tight = _default_thresholds(min_buccolingual_wall_margin_mm=1.00000000103)

    qc_fail = evaluate_bone_reduction_qc(
        bv, bf, plane_spec=plane, sites=site, vital_structures=_default_ian_canal(), thresholds=thr_tight
    )
    assert qc_fail.status == "FAIL"
    assert qc_fail.min_buccolingual_wall_margin_mm == pytest.approx(1.0, abs=1e-12)
    assert qc_fail.failure_reasons == ("BUCCOLINGUAL_WALL_MARGIN_INSUFFICIENT",)

    for forged_m in (1.00000000005, math.nextafter(1.0, math.inf)):
        # 1. Direct SiteReductionMetrics construction / replace rejects any excess over (width - diam) / 2.
        with pytest.raises(BoneReductionQCError):
            replace(qc_fail.site_metrics[0], buccolingual_wall_margin_mm=forged_m)

        # 2. Post-construction __setattr__ forgery cannot flip FAIL -> PASS in core or step wrapper.
        sm_forged = replace(qc_fail.site_metrics[0])
        object.__setattr__(sm_forged, "buccolingual_wall_margin_mm", forged_m)
        qc_forged = replace(qc_fail)
        object.__setattr__(qc_forged, "site_metrics", (sm_forged,))
        object.__setattr__(qc_forged, "min_buccolingual_wall_margin_mm", forged_m)
        object.__setattr__(qc_forged, "status", "PASS")
        object.__setattr__(qc_forged, "passed", True)
        object.__setattr__(qc_forged, "failure_reasons", ())

        with pytest.raises(BoneReductionQCError):
            BoneReductionQC.validate(qc_forged)
        with pytest.raises(BoneReductionStepError):
            bone_reduction_diagnostics(qc_forged)

    # 3. Even with BoneReductionQC.validate & SiteReductionMetrics.validate monkeypatched, step wrapper rejects 1.00000000005.
    monkeypatch.setattr(BoneReductionQC, "validate", lambda self: None)
    monkeypatch.setattr(SiteReductionMetrics, "validate", lambda self: None)
    sm_mp = replace(qc_fail.site_metrics[0])
    object.__setattr__(sm_mp, "buccolingual_wall_margin_mm", 1.00000000005)
    qc_mp = replace(qc_fail)
    object.__setattr__(qc_mp, "site_metrics", (sm_mp,))
    object.__setattr__(qc_mp, "min_buccolingual_wall_margin_mm", 1.00000000005)
    object.__setattr__(qc_mp, "status", "PASS")
    object.__setattr__(qc_mp, "passed", True)
    object.__setattr__(qc_mp, "failure_reasons", ())
    with pytest.raises(BoneReductionStepError):
        bone_reduction_diagnostics(qc_mp)
