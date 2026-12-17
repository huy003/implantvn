"""V2-141 tests: Multi-Unit Abutment (MUA) angle-correction, passive-fit draw-path & screw-clearance QC."""
from __future__ import annotations

from collections import UserList, deque
import copy
import dataclasses
import itertools
import json
import math
from pathlib import Path
import sys
from typing import List, Tuple
import unicodedata

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]
_SLICER_PKG = str(_ROOT / "slicer" / "ImplantVN")
if _SLICER_PKG not in sys.path:
    sys.path.insert(0, _SLICER_PKG)

from ivn.mua_drawpath_qc import (
    MUA_DRAWPATH_FAILURE_REASONS,
    MuaDrawPathError,
    MuaDrawPathQC,
    MuaDrawPathThresholds,
    MuaSiteSpec,
    evaluate_mua_drawpath_qc,
)
from ivn.review import Artifact, ReviewGraph
from ImplantVNLib.logic.mua_drawpath_step import MuaDrawPathStepError, mua_drawpath_diagnostics
from ImplantVNLib.logic.real_sample import get_real_bundle


def _default_thresholds() -> MuaDrawPathThresholds:
    """Explicit caller-supplied clinical evaluation thresholds (never hardcoded in library)."""
    return MuaDrawPathThresholds(
        max_site_divergence_from_draw_path_deg=10.0,
        max_pairwise_mua_divergence_deg=20.0,
        min_inter_mua_edge_clearance_mm=1.5,
        min_screw_driver_clearance_mm=1.0,
        max_platform_plane_step_mm=4.0,
        min_arch_span_mm=15.0,
    )


def _allon4_exact_parallel_sites() -> List[MuaSiteSpec]:
    """Analytical All-on-4: 0/0/30/30 deg tilted posterior implants corrected to exact +Z draw path."""
    s30 = math.sin(math.radians(30.0))
    c30 = math.cos(math.radians(30.0))
    return [
        MuaSiteSpec(
            site_id="IMP-32",
            implant_platform_lps=(-8.0, -14.0, 0.0),
            implant_axis_lps=(0.0, 0.0, 1.0),
            mua_nominal_angle_deg=0.0,
            mua_azimuth_dir_lps=None,
            mua_collar_height_mm=2.0,
            mua_platform_radius_mm=2.4,
            prosthetic_screw_head_radius_mm=1.1,
            driver_access_length_mm=20.0,
        ),
        MuaSiteSpec(
            site_id="IMP-42",
            implant_platform_lps=(8.0, -14.0, 0.0),
            implant_axis_lps=(0.0, 0.0, 1.0),
            mua_nominal_angle_deg=0.0,
            mua_azimuth_dir_lps=None,
            mua_collar_height_mm=2.0,
            mua_platform_radius_mm=2.4,
            prosthetic_screw_head_radius_mm=1.1,
            driver_access_length_mm=20.0,
        ),
        MuaSiteSpec(
            site_id="IMP-35",
            implant_platform_lps=(-18.0, 4.0, 0.0),
            implant_axis_lps=(0.0, s30, c30),
            mua_nominal_angle_deg=30.0,
            mua_azimuth_dir_lps=(0.0, 0.0, 1.0),
            mua_collar_height_mm=2.0,
            mua_platform_radius_mm=2.4,
            prosthetic_screw_head_radius_mm=1.1,
            driver_access_length_mm=20.0,
        ),
        MuaSiteSpec(
            site_id="IMP-45",
            implant_platform_lps=(18.0, 4.0, 0.0),
            implant_axis_lps=(0.0, s30, c30),
            mua_nominal_angle_deg=30.0,
            mua_azimuth_dir_lps=(0.0, 0.0, 1.0),
            mua_collar_height_mm=2.0,
            mua_platform_radius_mm=2.4,
            prosthetic_screw_head_radius_mm=1.1,
            driver_access_length_mm=20.0,
        ),
    ]


def _random_se3_transforms(count: int, *, radius_mm: float = 1000.0, seed: int = 2026141) -> List[Tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    out: List[Tuple[np.ndarray, np.ndarray]] = []
    for _ in range(count):
        q, r_mat = np.linalg.qr(rng.normal(size=(3, 3)))
        signs = np.sign(np.diag(r_mat))
        signs[signs == 0.0] = 1.0
        q = q * signs[None, :]
        if np.linalg.det(q) < 0.0:
            q[:, 0] = -q[:, 0]
        t_dir = rng.normal(size=3)
        t_dir = t_dir / np.linalg.norm(t_dir)
        out.append((q, t_dir * radius_mm))
    return out


def _transform_sites(sites: List[MuaSiteSpec], r_mat: np.ndarray, t_vec: np.ndarray) -> List[MuaSiteSpec]:
    out: List[MuaSiteSpec] = []
    for s in sites:
        p = r_mat @ np.asarray(s.implant_platform_lps, dtype=np.float64) + t_vec
        ax = r_mat @ np.asarray(s.implant_axis_lps, dtype=np.float64)
        az = None if s.mua_azimuth_dir_lps is None else tuple((r_mat @ np.asarray(s.mua_azimuth_dir_lps, dtype=np.float64)).tolist())
        out.append(
            MuaSiteSpec(
                site_id=s.site_id,
                implant_platform_lps=tuple(p.tolist()),
                implant_axis_lps=tuple(ax.tolist()),
                mua_nominal_angle_deg=s.mua_nominal_angle_deg,
                mua_azimuth_dir_lps=az,
                mua_collar_height_mm=s.mua_collar_height_mm,
                mua_platform_radius_mm=s.mua_platform_radius_mm,
                prosthetic_screw_head_radius_mm=s.prosthetic_screw_head_radius_mm,
                driver_access_length_mm=s.driver_access_length_mm,
            )
        )
    return out


def test_allon4_exact_parallel_pass_and_step_governance() -> None:
    sites = _allon4_exact_parallel_sites()
    thr = _default_thresholds()
    res = evaluate_mua_drawpath_qc(sites, thresholds=thr, case_id="ALLON4-MANDIBLE")

    assert res.status == "PASS"
    assert res.passed is True
    assert res.failure_reasons == ()
    assert res.evidence_tier == "ESTIMATED"
    assert res.review_mode == "draft_ai"
    assert res.requires_doctor_confirmation is True
    assert res.max_site_divergence_deg is not None and res.max_site_divergence_deg < 1.0e-12
    assert res.max_pairwise_divergence_deg is not None and res.max_pairwise_divergence_deg < 1.0e-12
    assert res.platform_plane_step_mm is not None and res.platform_plane_step_mm < 1.0e-12
    assert res.optimal_draw_path_lps is not None
    assert math.hypot(res.optimal_draw_path_lps[0], res.optimal_draw_path_lps[1], res.optimal_draw_path_lps[2] - 1.0) < 1.0e-12

    # Analytical edge clearance: anterior pair distance = 16.0 mm, radii = 2.4 + 2.4 = 4.8 -> 11.2 mm
    assert abs((res.min_inter_mua_edge_clearance_mm or 0.0) - (16.0 - 4.8)) < 1.0e-12
    # Analytical driver clearance: parallel shafts at 16.0 mm, radii 1.1 + 1.1 = 2.2 -> 13.8 mm
    assert abs((res.min_driver_cylinder_clearance_mm or 0.0) - (16.0 - 2.2)) < 1.0e-12
    # Analytical transverse arch span: (-18, 4) to (+18, 4) = 36.0 mm
    assert abs((res.arch_span_mm or 0.0) - 36.0) < 1.0e-12

    diag = mua_drawpath_diagnostics(res, case_tag="ALLON4-CASE")
    assert diag["status"] == "PASS"
    assert diag["passed"] is True
    assert diag["evidence_tier"] == "ESTIMATED"
    assert diag["review_mode"] == "draft_ai"
    assert diag["requires_doctor_confirmation"] is True
    assert diag["approval"] == "not_approved"
    assert diag["phi_free"] is True
    assert diag["n_sites"] == 4
    encoded = json.dumps(diag, allow_nan=False, ensure_ascii=False)
    assert "ALLON4-MANDIBLE" in encoded


def test_undercorrected_45deg_posterior_implant_fails_divergence() -> None:
    sites = _allon4_exact_parallel_sites()
    s45 = math.sin(math.radians(45.0))
    c45 = math.cos(math.radians(45.0))
    # Replace right posterior implant with 45 deg tilt corrected only by a 17 deg MUA -> 28 deg residual tilt
    sites[3] = MuaSiteSpec(
        site_id="IMP-45",
        implant_platform_lps=(18.0, 4.0, 0.0),
        implant_axis_lps=(0.0, s45, c45),
        mua_nominal_angle_deg=17.0,
        mua_azimuth_dir_lps=(0.0, 0.0, 1.0),
        mua_collar_height_mm=2.0,
        mua_platform_radius_mm=2.4,
        prosthetic_screw_head_radius_mm=1.1,
        driver_access_length_mm=20.0,
    )
    res = evaluate_mua_drawpath_qc(sites, thresholds=_default_thresholds(), case_id="UNDERCORRECTED-45")
    assert res.status == "FAIL"
    assert res.passed is False
    assert "DRAW_PATH_DIVERGENCE_EXCEEDED" in res.failure_reasons
    assert "PAIRWISE_MUA_DIVERGENCE_EXCEEDED" in res.failure_reasons
    assert abs((res.max_site_divergence_deg or 0.0) - 14.0) < 1.0e-11
    assert abs((res.max_pairwise_divergence_deg or 0.0) - 28.0) < 1.0e-11

    diag = mua_drawpath_diagnostics(res, case_tag="UNDER-45")
    assert diag["status"] == "FAIL"
    assert "DRAW_PATH_DIVERGENCE_EXCEEDED" in diag["failure_reasons"]


def test_converging_screwdriver_cylinders_cause_driver_access_conflict() -> None:
    # Platforms 10 mm apart (edge clearance = 5.2 mm PASS), inward 12 deg tilt each (div = 12/24 deg PASS),
    # shafts cross at height h = 5.0 / tan(12 deg) = 23.523 mm < driver_access_length_mm = 26.0 mm!
    s12 = math.sin(math.radians(12.0))
    c12 = math.cos(math.radians(12.0))
    sites = [
        MuaSiteSpec(
            site_id="IMP-31",
            implant_platform_lps=(-5.0, 0.0, 0.0),
            implant_axis_lps=(s12, 0.0, c12),
            mua_nominal_angle_deg=0.0,
            mua_azimuth_dir_lps=None,
            mua_collar_height_mm=0.0,
            mua_platform_radius_mm=2.4,
            prosthetic_screw_head_radius_mm=1.1,
            driver_access_length_mm=26.0,
        ),
        MuaSiteSpec(
            site_id="IMP-41",
            implant_platform_lps=(5.0, 0.0, 0.0),
            implant_axis_lps=(-s12, 0.0, c12),
            mua_nominal_angle_deg=0.0,
            mua_azimuth_dir_lps=None,
            mua_collar_height_mm=0.0,
            mua_platform_radius_mm=2.4,
            prosthetic_screw_head_radius_mm=1.1,
            driver_access_length_mm=26.0,
        ),
    ]
    thr = MuaDrawPathThresholds(
        max_site_divergence_from_draw_path_deg=15.0,
        max_pairwise_mua_divergence_deg=30.0,
        min_inter_mua_edge_clearance_mm=1.5,
        min_screw_driver_clearance_mm=0.5,
        max_platform_plane_step_mm=4.0,
        min_arch_span_mm=8.0,
    )
    res = evaluate_mua_drawpath_qc(sites, thresholds=thr, case_id="DRV-CONFLICT")
    assert res.status == "FAIL"
    assert res.passed is False
    assert res.failure_reasons == ("DRIVER_ACCESS_CONFLICT",)
    assert abs((res.min_driver_cylinder_clearance_mm or 0.0) - (-2.2)) < 1.0e-12
    diag_drv = mua_drawpath_diagnostics(res, case_tag="DRV-FAIL")
    assert diag_drv["failure_reasons"] == ["DRIVER_ACCESS_CONFLICT"]

    # Shortening driver length to 10 mm avoids intersection: exact horizontal gap at h=10 is 2*(5 - 10*sin(12))
    # Closest point between converging segments of length 10 lies at their top endpoints: dist = 10 - 20*sin(12)
    short_sites = [dataclasses.replace(s, driver_access_length_mm=10.0) for s in sites]
    res_ok = evaluate_mua_drawpath_qc(short_sites, thresholds=thr, case_id="DRV-CLEAR")
    expected_top_dist = 10.0 - 2.0 * 10.0 * s12
    assert res_ok.status == "PASS"
    assert abs((res_ok.min_driver_cylinder_clearance_mm or 0.0) - (expected_top_dist - 2.2)) < 1.0e-12


def test_colliding_collars_step_span_and_insufficient_sites() -> None:
    thr = _default_thresholds()

    # 1) Colliding MUA collars (4.0 mm center distance, radii 2.4+2.4 -> -0.8 mm edge clearance)
    colliding = [
        MuaSiteSpec("IMP-11", (-2.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.0, None, 2.0, 2.4, 1.0, 15.0),
        MuaSiteSpec("IMP-21", (2.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.0, None, 2.0, 2.4, 1.0, 15.0),
        MuaSiteSpec("IMP-15", (-18.0, 6.0, 0.0), (0.0, 0.0, 1.0), 0.0, None, 2.0, 2.4, 1.0, 15.0),
    ]
    res_col = evaluate_mua_drawpath_qc(colliding, thresholds=thr)
    assert res_col.status == "FAIL"
    assert "MUA_PLATFORM_COLLISION_OR_CROWDING" in res_col.failure_reasons
    assert abs((res_col.min_inter_mua_edge_clearance_mm or 0.0) - (-0.8)) < 1.0e-12
    assert "MUA_PLATFORM_COLLISION_OR_CROWDING" in mua_drawpath_diagnostics(res_col, case_tag="COL-FAIL")["failure_reasons"]

    # 2) Excessive vertical occlusal platform step (6.5 mm > 4.0 mm)
    step_sites = _allon4_exact_parallel_sites()
    step_sites[0] = dataclasses.replace(step_sites[0], implant_platform_lps=(-8.0, -14.0, 6.5))
    res_step = evaluate_mua_drawpath_qc(step_sites, thresholds=thr)
    assert res_step.status == "FAIL"
    assert res_step.failure_reasons == ("PLATFORM_HEIGHT_STEP_EXCEEDED",)
    assert abs((res_step.platform_plane_step_mm or 0.0) - 6.5) < 1.0e-12
    assert mua_drawpath_diagnostics(res_step, case_tag="STEP-FAIL")["failure_reasons"] == ["PLATFORM_HEIGHT_STEP_EXCEEDED"]

    # 3) Insufficient arch span (8.0 mm < 15.0 mm)
    narrow = [
        MuaSiteSpec("IMP-31", (-4.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.0, None, 2.0, 2.0, 1.0, 15.0),
        MuaSiteSpec("IMP-41", (4.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.0, None, 2.0, 2.0, 1.0, 15.0),
    ]
    res_span = evaluate_mua_drawpath_qc(narrow, thresholds=thr)
    assert res_span.status == "FAIL"
    assert res_span.failure_reasons == ("ARCH_SPAN_INSUFFICIENT",)
    assert abs((res_span.arch_span_mm or 0.0) - 8.0) < 1.0e-12
    assert mua_drawpath_diagnostics(res_span, case_tag="SPAN-FAIL")["failure_reasons"] == ["ARCH_SPAN_INSUFFICIENT"]

    # 4) < 2 sites (0 and 1 site) -> INSUFFICIENT_MUA_SITES
    for sub in ([], [narrow[0]]):
        res_ins = evaluate_mua_drawpath_qc(sub, thresholds=thr, case_id="INSUFF-TEST")
        assert res_ins.status == "FAIL"
        assert res_ins.passed is False
        assert res_ins.failure_reasons == ("INSUFFICIENT_MUA_SITES",)
        assert res_ins.optimal_draw_path_lps is None
        assert res_ins.per_site_divergence_deg == ()
        assert res_ins.max_site_divergence_deg is None
        diag_ins = mua_drawpath_diagnostics(res_ins, case_tag="INSUFF")
        assert diag_ins["failure_reasons"] == ["INSUFFICIENT_MUA_SITES"]
        assert diag_ins["optimal_draw_path_lps"] is None


def test_minimax_spherical_cap_3e9_cone_preferred_axis_and_antipodal_rejection() -> None:
    thr = _default_thresholds()

    # Sub-1e-8 rad equilateral 3-ring cone around +Z (radius = 3e-9 rad)
    r_rad = 3.0e-9
    ring_sites: List[MuaSiteSpec] = []
    for k in range(3):
        phi = 2.0 * math.pi * k / 3.0
        ax = (math.sin(r_rad) * math.cos(phi), math.sin(r_rad) * math.sin(phi), math.cos(r_rad))
        ring_sites.append(
            MuaSiteSpec(
                site_id=f"RING-{k}",
                implant_platform_lps=(15.0 * math.cos(phi), 15.0 * math.sin(phi), 0.0),
                implant_axis_lps=ax,
                mua_nominal_angle_deg=0.0,
                mua_azimuth_dir_lps=None,
                mua_collar_height_mm=2.0,
                mua_platform_radius_mm=2.2,
                prosthetic_screw_head_radius_mm=1.0,
                driver_access_length_mm=15.0,
            )
        )
    res_ring = evaluate_mua_drawpath_qc(ring_sites, thresholds=thr, case_id="RING-3E9")
    assert res_ring.status == "PASS"
    assert abs((res_ring.max_site_divergence_deg or 0.0) - math.degrees(r_rad)) < 1.0e-11
    assert res_ring.optimal_draw_path_lps is not None
    assert math.hypot(res_ring.optimal_draw_path_lps[0], res_ring.optimal_draw_path_lps[1], res_ring.optimal_draw_path_lps[2] - 1.0) < 1.0e-10

    # Preferred draw path override tilted 20 deg in X-Z from parallel All-on-4 -> exact 20 deg divergence
    # AND projected occlusal step 36 * sin(20 deg) = 12.313 mm > 4.0 mm
    sites = _allon4_exact_parallel_sites()
    pref_20 = (math.sin(math.radians(20.0)), 0.0, math.cos(math.radians(20.0)))
    res_pref = evaluate_mua_drawpath_qc(sites, thresholds=thr, preferred_draw_path_lps=pref_20)
    assert res_pref.status == "FAIL"
    assert res_pref.failure_reasons == ("DRAW_PATH_DIVERGENCE_EXCEEDED", "PLATFORM_HEIGHT_STEP_EXCEEDED")
    assert abs((res_pref.max_site_divergence_deg or 0.0) - 20.0) < 1.0e-11
    assert abs((res_pref.platform_plane_step_mm or 0.0) - 36.0 * math.sin(math.radians(20.0))) < 1.0e-11

    # Antipodal axes (180 deg apart) without preferred draw path -> fail closed
    antipodal = [
        MuaSiteSpec("A-1", (-10.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.0, None, 2.0, 2.0, 1.0, 15.0),
        MuaSiteSpec("A-2", (10.0, 0.0, 0.0), (0.0, 0.0, -1.0), 0.0, None, 2.0, 2.0, 1.0, 15.0),
    ]
    with pytest.raises(MuaDrawPathError):
        evaluate_mua_drawpath_qc(antipodal, thresholds=thr)


def test_se3_1000mm_16x_invariance_permutation_and_exact_boundary_stability() -> None:
    # Asymmetric 4-site MUA arch with non-zero divergence, collar heights, steps, and skewed angles
    s1 = math.sin(math.radians(22.0))
    c1 = math.cos(math.radians(22.0))
    s2 = math.sin(math.radians(35.0))
    c2 = math.cos(math.radians(35.0))
    base_sites = [
        MuaSiteSpec("S-1", (-10.0, -13.0, 0.2), (0.05, -0.03, 0.998), 0.0, None, 1.5, 2.4, 1.1, 18.0),
        MuaSiteSpec("S-2", (9.5, -12.5, 1.1), (-0.04, 0.06, 0.997), 0.0, None, 2.0, 2.4, 1.1, 18.0),
        MuaSiteSpec("S-3", (-19.0, 5.5, -0.4), (0.0, s1, c1), 17.0, (0.1, 0.0, 1.0), 2.5, 2.5, 1.15, 20.0),
        MuaSiteSpec("S-4", (20.5, 6.0, 0.7), (0.1, s2, c2), 30.0, (0.0, -0.1, 1.0), 3.0, 2.5, 1.15, 20.0),
    ]
    thr = _default_thresholds()
    ref = evaluate_mua_drawpath_qc(base_sites, thresholds=thr, case_id="SE3-REF")
    assert ref.status == "PASS"
    ref_draw = np.asarray(ref.optimal_draw_path_lps, dtype=np.float64)

    # 16x SE(3) 1000 mm invariance (< 1e-11 on all metrics & rotated optimal draw path)
    for r_mat, t_vec in _random_se3_transforms(16, radius_mm=1000.0):
        t_sites = _transform_sites(base_sites, r_mat, t_vec)
        got = evaluate_mua_drawpath_qc(t_sites, thresholds=thr, case_id="SE3-MOVED")
        assert got.status == ref.status
        assert got.failure_reasons == ref.failure_reasons
        assert abs((got.max_site_divergence_deg or 0.0) - (ref.max_site_divergence_deg or 0.0)) < 1.0e-11
        assert abs((got.max_pairwise_divergence_deg or 0.0) - (ref.max_pairwise_divergence_deg or 0.0)) < 1.0e-11
        assert abs((got.min_inter_mua_edge_clearance_mm or 0.0) - (ref.min_inter_mua_edge_clearance_mm or 0.0)) < 1.0e-11
        assert abs((got.min_driver_cylinder_clearance_mm or 0.0) - (ref.min_driver_cylinder_clearance_mm or 0.0)) < 1.0e-11
        assert abs((got.platform_plane_step_mm or 0.0) - (ref.platform_plane_step_mm or 0.0)) < 1.0e-11
        assert abs((got.arch_span_mm or 0.0) - (ref.arch_span_mm or 0.0)) < 1.0e-11
        got_draw = np.asarray(got.optimal_draw_path_lps, dtype=np.float64)
        exp_draw = r_mat @ ref_draw
        assert float(np.linalg.norm(got_draw - exp_draw)) < 1.0e-11

    # All 24 site permutations produce identical scalar metrics & draw path (< 1e-12)
    for perm in itertools.permutations(base_sites):
        p_res = evaluate_mua_drawpath_qc(list(perm), thresholds=thr, case_id="PERM")
        assert p_res.status == ref.status
        assert abs((p_res.max_site_divergence_deg or 0.0) - (ref.max_site_divergence_deg or 0.0)) < 1.0e-12
        assert abs((p_res.min_driver_cylinder_clearance_mm or 0.0) - (ref.min_driver_cylinder_clearance_mm or 0.0)) < 1.0e-12
        assert float(np.linalg.norm(np.asarray(p_res.optimal_draw_path_lps) - ref_draw)) < 1.0e-12

    # Exact-boundary SE(3) 1000 mm stability: thresholds set EXACTLY equal to measured metrics -> PASS in 16/16 poses!
    exact_thr = MuaDrawPathThresholds(
        max_site_divergence_from_draw_path_deg=float(ref.max_site_divergence_deg),
        max_pairwise_mua_divergence_deg=float(ref.max_pairwise_divergence_deg),
        min_inter_mua_edge_clearance_mm=float(ref.min_inter_mua_edge_clearance_mm),
        min_screw_driver_clearance_mm=float(ref.min_driver_cylinder_clearance_mm),
        max_platform_plane_step_mm=float(ref.platform_plane_step_mm),
        min_arch_span_mm=float(ref.arch_span_mm),
    )
    assert evaluate_mua_drawpath_qc(base_sites, thresholds=exact_thr).status == "PASS"
    for r_mat, t_vec in _random_se3_transforms(16, radius_mm=1000.0, seed=99141):
        res_bnd = evaluate_mua_drawpath_qc(_transform_sites(base_sites, r_mat, t_vec), thresholds=exact_thr)
        assert res_bnd.status == "PASS"


def test_1e200_axis_safety_and_strict_input_validation() -> None:
    # 1e200 and 1e-200 direction vectors normalize cleanly without overflow/underflow
    # Rotate both toward +Y (orthogonal to X-baseline) so coronal platforms remain coplanar along draw path.
    s_big = MuaSiteSpec(
        site_id="BIG-1",
        implant_platform_lps=(-10.0, 0.0, 0.0),
        implant_axis_lps=(0.0, 0.0, 1.0e200),
        mua_nominal_angle_deg=17.0,
        mua_azimuth_dir_lps=(0.0, 1.0e200, 0.0),
        mua_collar_height_mm=2.0,
        mua_platform_radius_mm=2.2,
        prosthetic_screw_head_radius_mm=1.0,
        driver_access_length_mm=15.0,
    )
    s_tiny = MuaSiteSpec(
        site_id="TINY-2",
        implant_platform_lps=(10.0, 0.0, 0.0),
        implant_axis_lps=(0.0, 0.0, 1.0e-200),
        mua_nominal_angle_deg=17.0,
        mua_azimuth_dir_lps=(0.0, 1.0e-200, 0.0),
        mua_collar_height_mm=2.0,
        mua_platform_radius_mm=2.2,
        prosthetic_screw_head_radius_mm=1.0,
        driver_access_length_mm=15.0,
    )
    res = evaluate_mua_drawpath_qc([s_big, s_tiny], thresholds=_default_thresholds())
    assert res.status == "PASS"
    assert res.max_site_divergence_deg is not None and res.max_site_divergence_deg < 1.0e-12
    assert res.platform_plane_step_mm is not None and res.platform_plane_step_mm < 1.0e-12

    # Reject bool, NaN, Inf, 10**400, zero axis, collinear azimuth, missing azimuth for angled MUA, angle >= 90
    with pytest.raises(MuaDrawPathError):
        MuaSiteSpec("B1", (True, 0.0, 0.0), (0.0, 0.0, 1.0), 0.0, None, 2.0, 2.0, 1.0, 15.0)
    with pytest.raises(MuaDrawPathError):
        MuaSiteSpec("B2", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), np.bool_(False), None, 2.0, 2.0, 1.0, 15.0)
    with pytest.raises(MuaDrawPathError):
        MuaSiteSpec("B3", (float("nan"), 0.0, 0.0), (0.0, 0.0, 1.0), 0.0, None, 2.0, 2.0, 1.0, 15.0)
    with pytest.raises(MuaDrawPathError):
        MuaSiteSpec("B4", (0.0, 0.0, 0.0), (0.0, 0.0, float("inf")), 0.0, None, 2.0, 2.0, 1.0, 15.0)
    with pytest.raises(MuaDrawPathError):
        MuaSiteSpec("B5", (10**400, 0.0, 0.0), (0.0, 0.0, 1.0), 0.0, None, 2.0, 2.0, 1.0, 15.0)
    with pytest.raises(MuaDrawPathError):
        MuaSiteSpec("B6", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0.0, None, 2.0, 2.0, 1.0, 15.0)
    with pytest.raises(MuaDrawPathError):
        MuaSiteSpec("B7", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 17.0, None, 2.0, 2.0, 1.0, 15.0)
    with pytest.raises(MuaDrawPathError):
        MuaSiteSpec("B8", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 17.0, (0.0, 0.0, -1.0), 2.0, 2.0, 1.0, 15.0)
    with pytest.raises(MuaDrawPathError):
        MuaSiteSpec("B9", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 90.0, (1.0, 0.0, 0.0), 2.0, 2.0, 1.0, 15.0)

    # Reject non-exact containers (UserList, deque, EvilList) & NFC/NFD duplicate site_id
    class EvilList(list):
        pass

    with pytest.raises(MuaDrawPathError):
        MuaSiteSpec("B10", UserList([0.0, 0.0, 0.0]), (0.0, 0.0, 1.0), 0.0, None, 2.0, 2.0, 1.0, 15.0)
    with pytest.raises(MuaDrawPathError):
        MuaSiteSpec("B11", deque([0.0, 0.0, 0.0]), (0.0, 0.0, 1.0), 0.0, None, 2.0, 2.0, 1.0, 15.0)
    with pytest.raises(MuaDrawPathError):
        evaluate_mua_drawpath_qc(EvilList([s_big, s_tiny]), thresholds=_default_thresholds())
    with pytest.raises(MuaDrawPathError):
        evaluate_mua_drawpath_qc(UserList([s_big, s_tiny]), thresholds=_default_thresholds())

    nfc_s = dataclasses.replace(s_big, site_id=unicodedata.normalize("NFC", "Răng-46"))
    nfd_s = dataclasses.replace(s_tiny, site_id=unicodedata.normalize("NFD", "Răng-46"))
    with pytest.raises(MuaDrawPathError):
        evaluate_mua_drawpath_qc([nfc_s, nfd_s], thresholds=_default_thresholds())


def test_tamper_forged_pass_evilstr_property_and_triple_monkeypatch(monkeypatch: pytest.MonkeyPatch) -> None:
    sites = _allon4_exact_parallel_sites()
    sites[0] = dataclasses.replace(sites[0], implant_platform_lps=(-8.0, -14.0, 7.5))
    thr = _default_thresholds()
    fail_res = evaluate_mua_drawpath_qc(sites, thresholds=thr, case_id="FAIL-ORIG")
    assert fail_res.status == "FAIL"

    # 1) dataclasses.replace forging PASS raises immediately in __post_init__/validate
    with pytest.raises(MuaDrawPathError):
        dataclasses.replace(fail_res, status="PASS", passed=True, failure_reasons=())

    # 2) Subtle cross-threshold forgery via object.__setattr__ rejected by validate & diagnostics
    forged_step = copy.copy(fail_res)
    object.__setattr__(forged_step, "platform_plane_step_mm", 4.0)
    with pytest.raises(MuaDrawPathError):
        forged_step.validate()
    with pytest.raises(MuaDrawPathStepError):
        mua_drawpath_diagnostics(forged_step)

    # 3) EvilStr injection in site_id / __dict__ key & @property subclass spoofing
    class EvilStr(str):
        def __str__(self) -> str:
            return "IMP-SAFE"

    with pytest.raises(MuaDrawPathError):
        MuaSiteSpec(EvilStr("IMP-1"), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.0, None, 2.0, 2.0, 1.0, 15.0)

    class SubQC(MuaDrawPathQC):
        @property
        def status(self) -> str:  # type: ignore[override]
            return "PASS"

    sub_obj = object.__new__(SubQC)
    sub_obj.__dict__.update(fail_res.__dict__)
    with pytest.raises(MuaDrawPathStepError):
        mua_drawpath_diagnostics(sub_obj)

    evil_dict_obj = copy.copy(fail_res)
    evil_dict_obj.__dict__[EvilStr("extra_key")] = 1
    with pytest.raises(MuaDrawPathError):
        evil_dict_obj.validate()
    with pytest.raises(MuaDrawPathStepError):
        mua_drawpath_diagnostics(evil_dict_obj)

    # 4) Triple-monkeypatch attack: disable ALL THREE .validate() methods and forge PASS -> step STILL blocks!
    forged_pass = copy.copy(fail_res)
    object.__setattr__(forged_pass, "status", "PASS")
    object.__setattr__(forged_pass, "passed", True)
    object.__setattr__(forged_pass, "failure_reasons", ())

    forged_axes = copy.copy(evaluate_mua_drawpath_qc(_allon4_exact_parallel_sites(), thresholds=thr))
    object.__setattr__(forged_axes, "mua_axes_lps", ((1.0, 0.0, 0.0),) * 4)

    monkeypatch.setattr(MuaDrawPathQC, "validate", lambda self: None)
    monkeypatch.setattr(MuaSiteSpec, "validate", lambda self: None)
    monkeypatch.setattr(MuaDrawPathThresholds, "validate", lambda self: None)

    with pytest.raises(MuaDrawPathStepError):
        mua_drawpath_diagnostics(forged_pass)
    with pytest.raises(MuaDrawPathStepError):
        mua_drawpath_diagnostics(forged_axes)


def test_phi_dicom_f06_zero_echo_and_clean_vietnamese_ids() -> None:
    thr = _default_thresholds()
    base = _allon4_exact_parallel_sites()

    bad_payloads = [
        "PatientName=NguyenVanA",
        "PatientBirthDate=20000101",
        "AccessionNumber-TEST",
        "StudyID-SYN",
        "D.O.B=19900101",
        "Số điện thoại: 0912345678",
        "1234567890123",
        "SITEhu_850",
        "SITEd2",
        "850GV",
        "mật độ xương",
    ]
    for bad in bad_payloads:
        with pytest.raises(MuaDrawPathError) as exc_info:
            evaluate_mua_drawpath_qc(base, thresholds=thr, case_id=bad)
        assert bad not in str(exc_info.value)
        assert exc_info.value.__cause__ is None

        with pytest.raises(MuaDrawPathError) as exc_site:
            MuaSiteSpec(bad, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.0, None, 2.0, 2.0, 1.0, 15.0)
        assert bad not in str(exc_site.value)
        assert exc_site.value.__cause__ is None

        ok_res = evaluate_mua_drawpath_qc(base, thresholds=thr, case_id="CLEAN-1")
        with pytest.raises(MuaDrawPathStepError) as exc_step:
            mua_drawpath_diagnostics(ok_res, case_tag=bad)
        assert bad not in str(exc_step.value)
        assert exc_step.value.__cause__ is None

    # Clean Vietnamese & technical IDs MUST pass cleanly!
    clean_ids = [
        "Hàm dưới: răng 46",
        "Hàm trên: răng 16",
        "QUAD_1",
        "SITE_ID_4",
    ]
    vn_sites = [dataclasses.replace(s, site_id=cid) for s, cid in zip(base, clean_ids)]
    res_vn = evaluate_mua_drawpath_qc(vn_sites, thresholds=thr, case_id="Hàm dưới: răng 46")
    assert res_vn.status == "PASS"
    diag_vn = mua_drawpath_diagnostics(res_vn, case_tag="huấn_luyện_mô_hình")
    assert diag_vn["status"] == "PASS"
    assert diag_vn["phi_free"] is True
    assert diag_vn["case_id"] == "Hàm dưới: răng 46"
    for tech in ("IMP-46", "CAD_2", "adobe"):
        d_t = mua_drawpath_diagnostics(res_vn, case_tag=tech)
        assert d_t["case_tag"] == tech


def test_review_graph_immutability_and_real_lower_upper_bundles() -> None:
    rg = ReviewGraph()
    rg.add(Artifact("case_root", "case", state="draft_ai"))
    rg.add(Artifact("mua_plan", "plan", state="draft_ai", depends_on=["case_root"]))
    snap_a = copy.deepcopy(rg.a)
    snap_log = copy.deepcopy(rg.log)

    thr = _default_thresholds()
    ok_res = evaluate_mua_drawpath_qc(_allon4_exact_parallel_sites(), thresholds=thr, case_id="RG-CHECK")
    diag = mua_drawpath_diagnostics(ok_res, case_tag="RG-PASS", review_graph=rg)
    assert diag["status"] == "PASS"
    assert rg.a == snap_a and rg.log == snap_log

    # Error path must also leave ReviewGraph untouched
    with pytest.raises(MuaDrawPathStepError):
        mua_drawpath_diagnostics(ok_res, case_tag="PatientName=Leak", review_graph=rg)
    assert rg.a == snap_a and rg.log == snap_log

    # Real clinical CBCT/IOS bundles: real_lower (mandible, +Z coronal) & real_upper (maxilla, -Z coronal)
    s30 = math.sin(math.radians(30.0))
    c30 = math.cos(math.radians(30.0))
    for case_key, coronal_sign in (("real_lower", 1.0), ("real_upper", -1.0)):
        bundle = get_real_bundle(case_key)
        assert len(bundle.meshes) >= 1
        verts = np.asarray(bundle.meshes[0].vertices_lps, dtype=np.float64)
        center = np.mean(verts, axis=0)
        z_dir = np.array([0.0, 0.0, coronal_sign], dtype=np.float64)
        tilt_axis = np.array([0.0, s30, coronal_sign * c30], dtype=np.float64)

        real_sites = [
            MuaSiteSpec(f"{case_key}-ANT-L", tuple((center + np.array([-8.0, -12.0, 0.0])).tolist()), tuple(z_dir.tolist()), 0.0, None, 2.0, 2.4, 1.1, 20.0),
            MuaSiteSpec(f"{case_key}-ANT-R", tuple((center + np.array([8.0, -12.0, 0.0])).tolist()), tuple(z_dir.tolist()), 0.0, None, 2.0, 2.4, 1.1, 20.0),
            MuaSiteSpec(f"{case_key}-POST-L", tuple((center + np.array([-18.0, 5.0, 0.0])).tolist()), tuple(tilt_axis.tolist()), 30.0, tuple(z_dir.tolist()), 2.0, 2.4, 1.1, 20.0),
            MuaSiteSpec(f"{case_key}-POST-R", tuple((center + np.array([18.0, 5.0, 0.0])).tolist()), tuple(tilt_axis.tolist()), 30.0, tuple(z_dir.tolist()), 2.0, 2.4, 1.1, 20.0),
        ]
        qc_real = evaluate_mua_drawpath_qc(real_sites, thresholds=thr, case_id=f"MUA-{case_key.upper()}")
        assert qc_real.status == "PASS"
        assert qc_real.max_site_divergence_deg is not None and qc_real.max_site_divergence_deg < 1.0e-12

        r_mat, t_vec = _random_se3_transforms(1, radius_mm=1000.0, seed=77)[0]
        qc_moved = evaluate_mua_drawpath_qc(_transform_sites(real_sites, r_mat, t_vec), thresholds=thr, case_id=f"MUA-{case_key.upper()}-SE3")
        assert qc_moved.status == "PASS"
        assert abs((qc_moved.arch_span_mm or 0.0) - (qc_real.arch_span_mm or 0.0)) < 1.0e-11
        assert abs((qc_moved.min_driver_cylinder_clearance_mm or 0.0) - (qc_real.min_driver_cylinder_clearance_mm or 0.0)) < 1.0e-11

        diag_real = mua_drawpath_diagnostics(qc_real, case_tag=case_key, review_graph=rg)
        assert diag_real["status"] == "PASS"
        assert diag_real["phi_free"] is True
        assert diag_real["evidence_tier"] == "ESTIMATED"
        assert diag_real["requires_doctor_confirmation"] is True
        assert rg.a == snap_a and rg.log == snap_log
        assert set(MUA_DRAWPATH_FAILURE_REASONS) == {
            "INSUFFICIENT_MUA_SITES",
            "DRAW_PATH_DIVERGENCE_EXCEEDED",
            "PAIRWISE_MUA_DIVERGENCE_EXCEEDED",
            "MUA_PLATFORM_COLLISION_OR_CROWDING",
            "DRIVER_ACCESS_CONFLICT",
            "PLATFORM_HEIGHT_STEP_EXCEEDED",
            "ARCH_SPAN_INSUFFICIENT",
        }


@pytest.mark.parametrize("step,limit", [(1.0000004, 1.0), (0.0, 0.0)])
def test_interior_axis_cannot_displace_farthest_pair_midpoint(step: float, limit: float) -> None:
    """The 60-degree pair forces +Z even if the interior axis ties its rounded score."""
    theta, delta = math.radians(30.0), 1.0e-8
    sites = [
        MuaSiteSpec("S0", (-18, -20, 0), (math.sin(theta), 0, math.cos(theta)), 0, None, 0, 2, 1, 15),
        MuaSiteSpec("S1", (18, -20, 0), (-math.sin(theta), 0, math.cos(theta)), 0, None, 0, 2, 1, 15),
        MuaSiteSpec("S2", (0, 20, -step), (0, math.sin(delta), math.cos(delta)), 0, None, 0, 2, 1, 15),
    ]
    thresholds = MuaDrawPathThresholds(30, 60, 1, 1, limit, 10)
    expected = ("PLATFORM_HEIGHT_STEP_EXCEEDED",) if step > limit else ()
    poses = [(np.eye(3), np.zeros(3))] + _random_se3_transforms(32, radius_mm=1000.0, seed=777)
    for index, (rotation, translation) in enumerate(poses):
        moved = _transform_sites(sites, rotation, translation) if index else sites
        qc = evaluate_mua_drawpath_qc(moved, thresholds=thresholds)
        diag = mua_drawpath_diagnostics(qc)
        assert qc.failure_reasons == tuple(diag["failure_reasons"]) == expected
        assert qc.status == diag["status"] == ("FAIL" if expected else "PASS")
        for axis in (qc.optimal_draw_path_lps, diag["optimal_draw_path_lps"]):
            np.testing.assert_allclose(axis, rotation[:, 2], atol=1.0e-14 if index else 0.0, rtol=0)
        for measured in (qc.platform_plane_step_mm, diag["platform_plane_step_mm"]):
            assert measured == pytest.approx(step, abs=1.0e-12 if index else 0.0, rel=0)


def test_near_duplicate_can_be_the_farthest_endpoint() -> None:
    sites = _allon4_exact_parallel_sites()[:3]
    angles = (0.5, -0.5, 0.5 + 5.0e-14)
    for i, angle in enumerate(angles):
        sites[i] = dataclasses.replace(
            sites[i], implant_axis_lps=(math.sin(angle), 0.0, math.cos(angle)),
            mua_nominal_angle_deg=0.0, mua_azimuth_dir_lps=None,
        )
    qc = evaluate_mua_drawpath_qc(sites, thresholds=_default_thresholds())
    diag = mua_drawpath_diagnostics(qc)
    for axis in (qc.optimal_draw_path_lps, diag["optimal_draw_path_lps"]):
        np.testing.assert_allclose(axis, [2.5e-14, 0.0, 1.0], rtol=0, atol=1.0e-15)


def test_only_boundary_triangle_can_support_a_three_point_cap() -> None:
    """A nearly right outer triangle needs three supports. Both inner triangles tie by rounding."""
    from ivn.mua_drawpath_qc import _solve_minimax_spherical_cap
    from ImplantVNLib.logic.mua_drawpath_step import _step_solve_minimax_spherical_cap

    def ring(radius: float, azimuths: Tuple[float, ...], tilt: float) -> List[np.ndarray]:
        c, s = math.cos(tilt), math.sin(tilt)
        axes = []
        for phi in azimuths:
            x, y, z = math.sin(radius) * math.cos(phi), math.sin(radius) * math.sin(phi), math.cos(radius)
            axes.append(np.array([x, c * y - s * z, s * y + c * z]))
        return axes

    theta = math.radians(30.0)
    outer = ring(theta, (0.0, math.pi - 1.0e-8, 1.5 * math.pi), 0.0)
    for radius in (0.1, 0.2):  # Exercise both circumcenter formulas.
        inner = ring(radius, (0.0, 2 * math.pi / 3, 4 * math.pi / 3), 4.0e-9)
        for solve in (_solve_minimax_spherical_cap, _step_solve_minimax_spherical_cap):
            axis, angle = solve(inner + outer)
            np.testing.assert_allclose(axis, [0, 0, 1], rtol=0, atol=1.0e-14)
            assert abs(angle - theta) < 1.0e-14


def test_p1_1_spherical_cap_tie_eps_and_small_cone_se3_invariance() -> None:
    """AUDIT P1-1 regression: zero SE(3) tie_eps jump/boundary flips & exact rotated small-cone accuracy."""
    # 1) Exact AUDIT_V2141 P1-1 repro 1: theta in (10, 15, 30) deg, 32x SE(3) 1000 mm, 0/32 boundary flips
    se3_32 = _random_se3_transforms(32, radius_mm=1000.0, seed=777)
    for th_deg in (10.0, 15.0, 30.0):
        th = math.radians(th_deg)
        tie_eps = max(1.0e-13, 1.0e-12 * th)
        d_crit = math.sqrt(2.0 * tie_eps * math.tan(th))
        r_ang = math.acos(math.cos(th) * math.cos(d_crit))
        u0 = (math.sin(th), 0.0, math.cos(th))
        u1 = (-math.sin(th), 0.0, math.cos(th))
        u2 = (0.0, math.sin(-(r_ang - d_crit)), math.cos(-(r_ang - d_crit)))
        sites = [
            MuaSiteSpec("S0", (-18.0, -20.0, 0.0), u0, 0.0, None, 0.0, 2.0, 1.0, 15.0),
            MuaSiteSpec("S1", (18.0, -20.0, 0.0), u1, 0.0, None, 0.0, 2.0, 1.0, 15.0),
            MuaSiteSpec("S2", (0.0, 20.0, 0.0), u2, 0.0, None, 0.0, 2.0, 1.0, 15.0),
        ]
        thr = MuaDrawPathThresholds(
            max_site_divergence_from_draw_path_deg=th_deg,
            max_pairwise_mua_divergence_deg=2.0 * th_deg,
            min_inter_mua_edge_clearance_mm=1.0,
            min_screw_driver_clearance_mm=1.0,
            max_platform_plane_step_mm=0.0,
            min_arch_span_mm=10.0,
        )
        ref = evaluate_mua_drawpath_qc(sites, thresholds=thr, case_id=f"P11-TH{int(th_deg)}")
        assert ref.status == "PASS"
        assert ref.platform_plane_step_mm is not None and ref.platform_plane_step_mm < 1.0e-12
        assert ref.optimal_draw_path_lps is not None
        ref_d = np.asarray(ref.optimal_draw_path_lps, dtype=np.float64)
        assert float(np.linalg.norm(ref_d - np.array([0.0, 0.0, 1.0]))) < 1.0e-12

        exact_thr = MuaDrawPathThresholds(
            max_site_divergence_from_draw_path_deg=float(ref.max_site_divergence_deg),
            max_pairwise_mua_divergence_deg=float(ref.max_pairwise_divergence_deg),
            min_inter_mua_edge_clearance_mm=float(ref.min_inter_mua_edge_clearance_mm),
            min_screw_driver_clearance_mm=float(ref.min_driver_cylinder_clearance_mm),
            max_platform_plane_step_mm=0.0,
            min_arch_span_mm=float(ref.arch_span_mm),
        )
        for r_mat, t_vec in se3_32:
            moved = evaluate_mua_drawpath_qc(_transform_sites(sites, r_mat, t_vec), thresholds=exact_thr)
            assert moved.status == "PASS"
            assert moved.failure_reasons == ()
            assert moved.optimal_draw_path_lps is not None
            got_d = np.asarray(moved.optimal_draw_path_lps, dtype=np.float64)
            assert float(np.linalg.norm(got_d - r_mat @ ref_d)) < 1.0e-11
            assert abs((moved.platform_plane_step_mm or 0.0) - (ref.platform_plane_step_mm or 0.0)) < 1.0e-11

    # 2) 6-site amplification at theta=30 deg (4 sites near circle boundary)
    th30 = math.radians(30.0)
    d_crit30 = math.sqrt(2.0 * max(1.0e-13, 1.0e-12 * th30) * math.tan(th30))
    r30 = math.acos(math.cos(th30) * math.cos(d_crit30))
    amp_sites = [
        MuaSiteSpec("A0", (-18.0, -20.0, 0.0), (math.sin(th30), 0.0, math.cos(th30)), 0.0, None, 0.0, 1.5, 0.8, 10.0),
        MuaSiteSpec("A1", (18.0, -20.0, 0.0), (-math.sin(th30), 0.0, math.cos(th30)), 0.0, None, 0.0, 1.5, 0.8, 10.0),
    ]
    for idx, frac in enumerate((0.9, 0.95, 0.98, 1.0)):
        ang_y = -(r30 - d_crit30 * frac)
        amp_sites.append(
            MuaSiteSpec(
                f"B{idx}",
                (-9.0 + 6.0 * idx, 20.0, 0.0),
                (0.0, math.sin(ang_y), math.cos(ang_y)),
                0.0,
                None,
                0.0,
                1.5,
                0.8,
                10.0,
            )
        )
    amp_thr = MuaDrawPathThresholds(35.0, 70.0, 0.5, 0.5, 1.0, 10.0)
    res_amp = evaluate_mua_drawpath_qc(amp_sites, thresholds=amp_thr, case_id="P11-AMP6")
    assert res_amp.status == "PASS"
    assert res_amp.optimal_draw_path_lps is not None
    assert float(np.linalg.norm(np.asarray(res_amp.optimal_draw_path_lps) - np.array([0.0, 0.0, 1.0]))) < 1.0e-12
    assert res_amp.platform_plane_step_mm is not None and res_amp.platform_plane_step_mm < 1.0e-12

    # 3) Asymmetric rotated acute small cones (phis=[0, 100, 210] deg, r in {1e-8, 1e-7, 1e-5}, 16x SE(3) 1000 mm)
    se3_16 = _random_se3_transforms(16, radius_mm=1000.0, seed=101)
    phis = [math.radians(p) for p in (0.0, 100.0, 210.0)]
    cone_thr = _default_thresholds()
    for r_rad in (1.0e-8, 1.0e-7, 1.0e-5):
        cone_sites = [
            MuaSiteSpec(
                f"C-{k}",
                (20.0 * math.cos(phi), 20.0 * math.sin(phi), 0.0),
                (math.sin(r_rad) * math.cos(phi), math.sin(r_rad) * math.sin(phi), math.cos(r_rad)),
                0.0,
                None,
                0.0,
                2.0,
                1.0,
                15.0,
            )
            for k, phi in enumerate(phis)
        ]
        ref_c = evaluate_mua_drawpath_qc(cone_sites, thresholds=cone_thr, case_id="P11-CONE")
        assert ref_c.status == "PASS"
        assert ref_c.optimal_draw_path_lps is not None
        assert float(np.linalg.norm(np.asarray(ref_c.optimal_draw_path_lps) - np.array([0.0, 0.0, 1.0]))) < 1.0e-12
        for r_mat, t_vec in se3_16:
            got_c = evaluate_mua_drawpath_qc(_transform_sites(cone_sites, r_mat, t_vec), thresholds=cone_thr)
            assert got_c.optimal_draw_path_lps is not None
            exp_axis = r_mat @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
            assert float(np.linalg.norm(np.asarray(got_c.optimal_draw_path_lps) - exp_axis)) < 1.0e-11
            assert abs((got_c.platform_plane_step_mm or 0.0) - (ref_c.platform_plane_step_mm or 0.0)) < 1.0e-11


def test_p1_2_segment_segment_cancellation_short_shaft_and_se3_drift() -> None:
    """AUDIT P1-2 regression: 90-deg short-shaft collision & L=40 mm near-parallel SE(3) invariance."""
    # 1) Non-conservative FALSE PASS repro: 90-deg orthogonal intersecting short shafts (len=3e-4 mm)
    short_sites = [
        MuaSiteSpec("P1", (-1.5e-4, 0.0, 0.0), (1.0, 0.0, 0.0), 0.0, None, 0.0, 1.0e-5, 5.0e-5, 3.0e-4),
        MuaSiteSpec("P2", (0.0, -1.5e-4, 0.0), (0.0, 1.0, 0.0), 0.0, None, 0.0, 1.0e-5, 5.0e-5, 3.0e-4),
    ]
    short_thr = MuaDrawPathThresholds(
        max_site_divergence_from_draw_path_deg=60.0,
        max_pairwise_mua_divergence_deg=120.0,
        min_inter_mua_edge_clearance_mm=0.0,
        min_screw_driver_clearance_mm=0.0,
        max_platform_plane_step_mm=1.0,
        min_arch_span_mm=0.0,
    )
    res_short = evaluate_mua_drawpath_qc(short_sites, thresholds=short_thr, case_id="P12-SHORT90")
    assert res_short.status == "FAIL"
    assert res_short.passed is False
    assert "DRIVER_ACCESS_CONFLICT" in res_short.failure_reasons
    assert abs((res_short.min_driver_cylinder_clearance_mm or 0.0) - (-1.0e-4)) < 1.0e-12
    diag_short = mua_drawpath_diagnostics(res_short, case_tag="P12-SHORT90")
    assert diag_short["status"] == "FAIL"
    assert "DRIVER_ACCESS_CONFLICT" in diag_short["failure_reasons"]
    assert abs(float(diag_short["min_driver_cylinder_clearance_mm"]) - (-1.0e-4)) < 1.0e-12

    # 2) Clinical L=40 mm near-parallel shafts (theta=4e-6 rad) intersecting at z=25 mm: 32x SE(3) 1000 mm drift < 1e-11
    r_base, _ = _random_se3_transforms(1, radius_mm=1.0, seed=7)[0]
    th = 4.0e-6
    d0_b = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    d1_b = np.array([math.sin(th), 0.0, math.cos(th)], dtype=np.float64)
    p0_b = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    p1_b = np.array([0.0, 0.0, 25.0], dtype=np.float64) - 15.0 * d1_b
    clinical_sites = [
        MuaSiteSpec("L1", tuple((r_base @ p0_b).tolist()), tuple((r_base @ d0_b).tolist()), 0.0, None, 0.0, 2.0, 1.0, 40.0),
        MuaSiteSpec("L2", tuple((r_base @ p1_b).tolist()), tuple((r_base @ d1_b).tolist()), 0.0, None, 0.0, 2.0, 1.0, 40.0),
    ]
    clin_thr = MuaDrawPathThresholds(15.0, 30.0, 0.0, 0.0, 20.0, 0.0)
    drv_vals: List[float] = []
    for sd in range(1000, 1032):
        r_mat, t_vec = _random_se3_transforms(1, radius_mm=1000.0, seed=sd)[0]
        got = evaluate_mua_drawpath_qc(_transform_sites(clinical_sites, r_mat, t_vec), thresholds=clin_thr)
        assert got.status == "FAIL"
        assert "DRIVER_ACCESS_CONFLICT" in got.failure_reasons
        assert got.min_driver_cylinder_clearance_mm is not None
        assert abs(got.min_driver_cylinder_clearance_mm - (-2.0)) < 1.0e-11
        drv_vals.append(got.min_driver_cylinder_clearance_mm)
    assert max(drv_vals) - min(drv_vals) < 1.0e-11

    # 3) Near-antiparallel shafts (preferred draw path supplied) intersecting cleanly at midpoint
    th_ap = 1.0e-5
    d_ap0 = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    d_ap1 = np.array([math.sin(th_ap), 0.0, -math.cos(th_ap)], dtype=np.float64)
    p_ap0 = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    p_ap1 = np.array([0.0, 0.0, 20.0], dtype=np.float64) - 20.0 * d_ap1
    ap_sites = [
        MuaSiteSpec("AP1", tuple((r_base @ p_ap0).tolist()), tuple((r_base @ d_ap0).tolist()), 0.0, None, 0.0, 1.5, 1.0, 40.0),
        MuaSiteSpec("AP2", tuple((r_base @ p_ap1).tolist()), tuple((r_base @ d_ap1).tolist()), 0.0, None, 0.0, 1.5, 1.0, 40.0),
    ]
    pref_ap = tuple((r_base @ np.array([1.0, 0.0, 0.0], dtype=np.float64)).tolist())
    res_ap = evaluate_mua_drawpath_qc(ap_sites, thresholds=MuaDrawPathThresholds(89.9, 179.999999, 0.0, 0.0, 100.0, 0.0), preferred_draw_path_lps=pref_ap)
    assert res_ap.min_driver_cylinder_clearance_mm is not None
    assert abs(res_ap.min_driver_cylinder_clearance_mm - (-2.0)) < 1.0e-11


def test_p1_3_nfkc_and_unicode_dash_duplicate_site_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    """AUDIT P1-3 regression: NFKC compatibility & Unicode dash duplicate site_ids fail closed everywhere."""
    thr = _default_thresholds()
    base = _allon4_exact_parallel_sites()[:2]
    dup_pairs = [
        ("IMP-2", "IMP-\u00b2"),
        ("fi-1", "\ufb01-1"),
        ("IMP-A", "\uff29\uff2d\uff30-\uff21"),
    ]
    for dash in "\u2010\u2011\u2012\u2013\u2014\u2015\u2212\ufe58\ufe63\uff0d":
        dup_pairs.append(("IMP-1", f"IMP{dash}1"))

    # Newer guards reject raw non-ASCII decimals before NFKC duplicate detection.
    try:
        dataclasses.replace(base[1], site_id="IMP-\uff11")
    except MuaDrawPathError as exc:
        assert str(exc) == "site_id: FORBIDDEN_UNICODE_CATEGORY"
    else:
        dup_pairs.append(("IMP-1", "IMP-\uff11"))
    valid_res = evaluate_mua_drawpath_qc(base, thresholds=thr, case_id="P13-REF")

    for sid_a, sid_b in dup_pairs:
        s_a = dataclasses.replace(base[0], site_id=sid_a)
        s_b = dataclasses.replace(base[1], site_id=sid_b)

        # 1) evaluate_mua_drawpath_qc rejects with zero echo
        with pytest.raises(MuaDrawPathError, match="Duplicate site_id") as exc_eval:
            evaluate_mua_drawpath_qc([s_a, s_b], thresholds=thr)
        assert sid_a not in str(exc_eval.value) and sid_b not in str(exc_eval.value)

        # 2) MuaDrawPathQC.validate rejects forged duplicate sites with zero echo
        forged = copy.copy(valid_res)
        object.__setattr__(forged, "sites", (s_a, s_b))
        with pytest.raises(MuaDrawPathError, match="Duplicate site_id") as exc_val:
            forged.validate()
        assert sid_a not in str(exc_val.value) and sid_b not in str(exc_val.value)

        # 3) mua_drawpath_diagnostics rejects even if class validate methods are monkeypatched
        with monkeypatch.context() as mp:
            mp.setattr(MuaDrawPathQC, "validate", lambda self: None)
            mp.setattr(MuaSiteSpec, "validate", lambda self: None)
            with pytest.raises(MuaDrawPathStepError, match="duplicate site_id") as exc_step:
                mua_drawpath_diagnostics(forged, case_tag="P13-DUP")
            assert sid_a not in str(exc_step.value) and sid_b not in str(exc_step.value)


def test_p2_1_p2_2_p2_3_numpy_scalars_extreme_bounds_and_evil_ndarray() -> None:
    """AUDIT P2-1/P2-2/P2-3 regressions: concrete NumPy scalars, derived bounds, and EvilArr rejection."""
    # P2-1: concrete NumPy real scalars & tuple(np.ndarray) accepted; timedelta64 & subclasses rejected
    np_sites = [
        MuaSiteSpec(
            site_id="NP-1",
            implant_platform_lps=tuple(np.array([-10.0, 0.0, 0.0], dtype=np.float64)),
            implant_axis_lps=(np.float32(0.0), np.int32(0), np.int64(1)),
            mua_nominal_angle_deg=np.uint16(0),
            mua_azimuth_dir_lps=None,
            mua_collar_height_mm=np.float64(2.0),
            mua_platform_radius_mm=np.float32(2.4),
            prosthetic_screw_head_radius_mm=np.asarray(1.1),
            driver_access_length_mm=np.int64(20),
        ),
        MuaSiteSpec(
            site_id="NP-2",
            implant_platform_lps=(np.float32(10.0), np.int16(0), np.uint8(0)),
            implant_axis_lps=tuple(np.array([0.0, 0.0, 1.0], dtype=np.float32)),
            mua_nominal_angle_deg=np.float64(0.0),
            mua_azimuth_dir_lps=None,
            mua_collar_height_mm=np.int32(2),
            mua_platform_radius_mm=np.float64(2.4),
            prosthetic_screw_head_radius_mm=np.float32(1.1),
            driver_access_length_mm=np.float64(20.0),
        ),
    ]
    np_thr = MuaDrawPathThresholds(
        max_site_divergence_from_draw_path_deg=np.float64(10.0),
        max_pairwise_mua_divergence_deg=np.int64(20),
        min_inter_mua_edge_clearance_mm=np.float32(1.5),
        min_screw_driver_clearance_mm=np.float64(1.0),
        max_platform_plane_step_mm=np.uint16(4),
        min_arch_span_mm=np.int32(15),
    )
    res_np = evaluate_mua_drawpath_qc(np_sites, thresholds=np_thr, case_id="P21-NP")
    assert res_np.status == "PASS"
    assert mua_drawpath_diagnostics(res_np, case_tag="P21-NP")["status"] == "PASS"

    with pytest.raises(MuaDrawPathError):
        MuaSiteSpec("TD-1", (np.timedelta64(1, "s"), 0.0, 0.0), (0.0, 0.0, 1.0), 0.0, None, 2.0, 2.0, 1.0, 15.0)

    class EvilNpFloat(np.float64):
        __module__ = "numpy"

    with pytest.raises(MuaDrawPathError):
        MuaSiteSpec("EV-NP", (EvilNpFloat(1.0), 0.0, 0.0), (0.0, 0.0, 1.0), 0.0, None, 2.0, 2.0, 1.0, 15.0)

    # P2-2: valid coordinates near _MAX_COORD_MM = 1e5 do not crash derived platform/metric validation
    edge_coord_sites = [
        MuaSiteSpec("EC-1", (1.0e5, 0.0, 0.0), (1.0, 0.0, 0.0), 0.0, None, 2.0, 2.0, 1.0, 15.0),
        MuaSiteSpec("EC-2", (1.0e5 - 20.0, 20.0, 0.0), (1.0, 0.0, 0.0), 0.0, None, 2.0, 2.0, 1.0, 15.0),
    ]
    res_ec = evaluate_mua_drawpath_qc(edge_coord_sites, thresholds=MuaDrawPathThresholds(10.0, 20.0, 1.0, 1.0, 50.0, 10.0))
    assert res_ec.mua_platforms_lps[0][0] == 100002.0
    assert mua_drawpath_diagnostics(res_ec, case_tag="P22-PLAT")["sites"][0]["mua_platform_lps"][0] == 100002.0

    wide_sites = [
        MuaSiteSpec("W-1", (-6.0e4, 0.0, 0.0), (0.0, 0.0, 1.0), 0.0, None, 2.0, 2.0, 1.0, 15.0),
        MuaSiteSpec("W-2", (6.0e4, 0.0, 0.0), (0.0, 0.0, 1.0), 0.0, None, 2.0, 2.0, 1.0, 15.0),
    ]
    res_wide = evaluate_mua_drawpath_qc(wide_sites, thresholds=_default_thresholds(), case_id="P22-WIDE")
    assert res_wide.status == "PASS"
    assert abs((res_wide.min_inter_mua_edge_clearance_mm or 0.0) - 119996.0) < 1.0e-9
    diag_wide = mua_drawpath_diagnostics(res_wide, case_tag="P22-WIDE")
    assert diag_wide["status"] == "PASS"
    assert abs(float(diag_wide["min_inter_mua_edge_clearance_mm"]) - 119996.0) < 1.0e-9

    # P2-3: 0-d np.ndarray subclass (EvilArr) must be rejected WITHOUT calling EvilArr.item()
    item_called = False

    class EvilArr(np.ndarray):
        def item(self, *args: object) -> float:
            nonlocal item_called
            item_called = True
            return 1.0

    evil_scalar = np.asarray(1.0).view(EvilArr)
    with pytest.raises(MuaDrawPathError):
        MuaSiteSpec("EA-1", (evil_scalar, 0.0, 0.0), (0.0, 0.0, 1.0), 0.0, None, 2.0, 2.0, 1.0, 15.0)
    assert item_called is False
    with pytest.raises(MuaDrawPathError):
        MuaSiteSpec("EA-2", (0.0, 0.0, 0.0), (0.0, 0.0, evil_scalar), 0.0, None, 2.0, 2.0, 1.0, 15.0)
    assert item_called is False


def test_p2_4_draw_path_tamper_tolerance_and_private_helper_monkeypatch(monkeypatch: pytest.MonkeyPatch) -> None:
    """AUDIT P2-4 regression: tight draw-path tamper tolerance & private-helper monkeypatch immunity."""
    import ivn.mua_drawpath_qc as core_mod

    thr = _default_thresholds()
    sites = _allon4_exact_parallel_sites()

    # P2-4a: 9e-8 (and 2e-12) draw-path tamper on preferred_draw_path_lps rejected in both validate & step
    res_pref = evaluate_mua_drawpath_qc(sites, thresholds=thr, preferred_draw_path_lps=(0.0, 0.0, 1.0))
    for eps in (9.0e-8, 2.0e-12):
        tampered = copy.copy(res_pref)
        object.__setattr__(tampered, "optimal_draw_path_lps", (eps, 0.0, math.sqrt(1.0 - eps * eps)))
        with pytest.raises(MuaDrawPathError):
            tampered.validate()
        with pytest.raises(MuaDrawPathStepError):
            mua_drawpath_diagnostics(tampered)

    # Sub-tolerance 5e-13 drift still emits canonical recomputed exp_d, not tampered got_d
    tiny_eps = 5.0e-13
    tiny_tamper = copy.copy(res_pref)
    object.__setattr__(tiny_tamper, "optimal_draw_path_lps", (tiny_eps, 0.0, math.sqrt(1.0 - tiny_eps * tiny_eps)))
    diag_canon = mua_drawpath_diagnostics(tiny_tamper, case_tag="P24-CANON")
    assert diag_canon["optimal_draw_path_lps"] == [0.0, 0.0, 1.0]

    # Unconstrained draw path rejects 2e-11 tamper
    res_opt = evaluate_mua_drawpath_qc(sites, thresholds=thr)
    tampered_opt = copy.copy(res_opt)
    eps_opt = 2.0e-11
    object.__setattr__(tampered_opt, "optimal_draw_path_lps", (eps_opt, 0.0, math.sqrt(1.0 - eps_opt * eps_opt)))
    with pytest.raises(MuaDrawPathError):
        tampered_opt.validate()
    with pytest.raises(MuaDrawPathStepError):
        mua_drawpath_diagnostics(tampered_opt)

    # P2-4b: monkeypatching MuaDrawPathQC.validate + private core geometry helpers cannot forge PASS
    s12 = math.sin(math.radians(12.0))
    c12 = math.cos(math.radians(12.0))
    drv_sites = [
        MuaSiteSpec("DRV-1", (-5.0, 0.0, 0.0), (s12, 0.0, c12), 0.0, None, 0.0, 2.4, 1.1, 26.0),
        MuaSiteSpec("DRV-2", (5.0, 0.0, 0.0), (-s12, 0.0, c12), 0.0, None, 0.0, 2.4, 1.1, 26.0),
    ]
    drv_thr = MuaDrawPathThresholds(15.0, 30.0, 1.5, 0.5, 4.0, 8.0)
    fail_drv = evaluate_mua_drawpath_qc(drv_sites, thresholds=drv_thr, case_id="P24-DRV")
    assert fail_drv.failure_reasons == ("DRIVER_ACCESS_CONFLICT",)

    forged_drv = copy.copy(fail_drv)
    object.__setattr__(forged_drv, "min_driver_cylinder_clearance_mm", 97.8)
    object.__setattr__(forged_drv, "status", "PASS")
    object.__setattr__(forged_drv, "passed", True)
    object.__setattr__(forged_drv, "failure_reasons", ())

    monkeypatch.setattr(MuaDrawPathQC, "validate", lambda self: None)
    monkeypatch.setattr(MuaSiteSpec, "validate", lambda self: None)
    monkeypatch.setattr(MuaDrawPathThresholds, "validate", lambda self: None)
    monkeypatch.setattr(core_mod, "_segment_segment_distance_3d", lambda *a, **kw: 100.0)
    monkeypatch.setattr(
        core_mod,
        "_compute_mua_geometry_and_verdict",
        lambda *a, **kw: {
            "mua_axes_lps": fail_drv.mua_axes_lps,
            "mua_platforms_lps": fail_drv.mua_platforms_lps,
            "optimal_draw_path_lps": fail_drv.optimal_draw_path_lps,
            "per_site_divergence_deg": fail_drv.per_site_divergence_deg,
            "max_site_divergence_deg": fail_drv.max_site_divergence_deg,
            "max_pairwise_divergence_deg": fail_drv.max_pairwise_divergence_deg,
            "min_inter_mua_edge_clearance_mm": fail_drv.min_inter_mua_edge_clearance_mm,
            "min_driver_cylinder_clearance_mm": 97.8,
            "platform_plane_step_mm": fail_drv.platform_plane_step_mm,
            "arch_span_mm": fail_drv.arch_span_mm,
            "status": "PASS",
            "passed": True,
            "failure_reasons": (),
        },
    )
    with pytest.raises(MuaDrawPathStepError):
        mua_drawpath_diagnostics(forged_drv, case_tag="P24-FORGE")


def test_p2_5_64_site_speed_and_p3_1_p3_2_hygiene() -> None:
    """AUDIT P2-5/P3-1/P3-2 regressions: fast 64-site cap, exact ReviewGraph type, allow_iso_utc=False parity."""
    import time

    # P2-5: 64 distinct sites complete evaluate + diagnostics well under 2.0s
    rng = np.random.default_rng(64)
    sites_64: List[MuaSiteSpec] = []
    for i in range(64):
        ang_pos = 2.0 * math.pi * i / 64.0
        tilt = np.array([float(rng.normal()) * 0.08, float(rng.normal()) * 0.08, 1.0], dtype=np.float64)
        tilt /= float(np.linalg.norm(tilt))
        sites_64.append(
            MuaSiteSpec(
                site_id=f"S-{i:02d}",
                implant_platform_lps=(60.0 * math.cos(ang_pos), 60.0 * math.sin(ang_pos), 0.0),
                implant_axis_lps=tuple(tilt.tolist()),
                mua_nominal_angle_deg=0.0,
                mua_azimuth_dir_lps=None,
                mua_collar_height_mm=2.0,
                mua_platform_radius_mm=1.0,
                prosthetic_screw_head_radius_mm=0.5,
                driver_access_length_mm=10.0,
            )
        )
    thr_64 = MuaDrawPathThresholds(30.0, 60.0, 0.5, 0.5, 25.0, 20.0)
    t0 = time.perf_counter()
    res_64 = evaluate_mua_drawpath_qc(sites_64, thresholds=thr_64, case_id="P25-64")
    diag_64 = mua_drawpath_diagnostics(res_64, case_tag="P25-64")
    elapsed = time.perf_counter() - t0
    assert res_64.status == "PASS"
    assert diag_64["status"] == "PASS"
    assert diag_64["n_sites"] == 64
    assert elapsed < 2.0

    # P3-1: ReviewGraph subclass rejected by exact type check
    class SubReviewGraph(ReviewGraph):
        pass

    base_ok = evaluate_mua_drawpath_qc(_allon4_exact_parallel_sites(), thresholds=_default_thresholds())
    with pytest.raises(MuaDrawPathStepError):
        mua_drawpath_diagnostics(base_ok, case_tag="P31-SUBRG", review_graph=SubReviewGraph())

    # P3-2: allow_iso_utc=False parity between core evaluate and step diagnostics
    for iso_like in ("2026-12-17T00:00:00+07:00", "2026-02-30T00:00:00Z"):
        res_iso = evaluate_mua_drawpath_qc(_allon4_exact_parallel_sites(), thresholds=_default_thresholds(), case_id=iso_like)
        diag_iso = mua_drawpath_diagnostics(res_iso, case_tag=iso_like)
        assert diag_iso["case_id"] == iso_like
        assert diag_iso["case_tag"] == iso_like
        assert diag_iso["phi_free"] is True
