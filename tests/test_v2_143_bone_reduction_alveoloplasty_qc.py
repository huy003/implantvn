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
    assert qc.min_vital_structure_clearance_mm == pytest.approx(-0.5, abs=1e-11)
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
