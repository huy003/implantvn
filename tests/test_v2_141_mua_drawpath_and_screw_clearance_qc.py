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
