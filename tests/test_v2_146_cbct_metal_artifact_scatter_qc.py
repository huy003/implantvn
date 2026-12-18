"""V2-146 (BSP-M2-06) — CBCT Metal-Artifact / Beam-Hardening Scatter-Corridor &
Radiographic-Stent Fiducial Interference QC Test Suite.

Covers:
1. Analytical metal-free arch PASS (empty metal_sources -> 0.0 overlap, 0 contaminated fiducials,
   None clearance metrics).
2. Metal crown far superior to mandibular planned implant PASS (exact cone-beam flare math).
3. Adjacent metal crown projecting cone-beam scatter slab onto planned implant
   (PLANNED_IMPLANT_IN_SCATTER_SLAB + CORRIDOR_SCATTER_OVERLAP_EXCEEDED) FAIL, including cone-angle
   activation and concave mid-segment double-crossing.
4. Bilateral metallic crowns forming inter-metal photon-starvation streak bridge hitting midline
   planned implant (PLANNED_IMPLANT_IN_STREAK_BRIDGE) FAIL, plus span & axial-slab non-overlap gates.
5. Dual-scan radiographic-stent fiducial marker (point & sphere) sitting inside axial scatter band
   or streak bridge (FIDUCIAL_CONTAMINATED_BY_ARTIFACT) FAIL, plus nonzero allowance count.
6. IAN canal segment (vital_structure) crossing thin scatter slab with endpoints outside
   (VITAL_STRUCTURE_IN_SCATTER_ZONE, zero sampling blind spots) FAIL & guide_seating_zone overlap.
7. Overlapping double- & triple-slab exact interval union proving overlap fraction never exceeds
   1.0 and never double-counts.
8. Brute-force 20,000-point numerical oracle verification across 25 randomized 3D configurations.
9. 16x SE(3) 1000 mm invariance (< 1e-11), exact scale-aware ULP boundary stability
   (1e-9 * max(1.0, abs(thr))), axis sign-flip symmetry, and full permutation invariance.
10. 1e200 / 1e-200 / 1e-300 / 1e-320 axis norm safety, numeric/container hardening, and
    NFC/NFD/NFKC duplicate source_id / target_id / case_id rejection.
11. Tamper-proof & monkeypatch-proof diagnostics: forged PASS, dataclasses.replace, metric nudge,
    EvilStr values & __dict__ keys, subclass & class @property injection, and full validate /
    phi_f06_guard / json.dumps monkeypatch rejection.
12. Zero-echo PHI / DICOM / F06 / homoglyph rejection + clean ASCII & Vietnamese ("Hàm dưới: răng 46")
    allowlist + zero duplicated regex verification.
13. ReviewGraph immutability & chairside safety invariants (ESTIMATED / draft_ai /
    requires_doctor_confirmation=True / phi_free=True / allow_nan=False JSON).
14. Real anonymized BlueSky demo bundles smoke test via ImplantVNLib.logic.real_sample.get_real_bundle
    on BOTH real_lower and real_upper.
"""
from __future__ import annotations

from collections import UserList, deque
from copy import deepcopy
import dataclasses
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, List, Optional, Tuple

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SLICER_LIB_PARENT = _REPO_ROOT / "slicer" / "ImplantVN"
if str(_SLICER_LIB_PARENT) not in sys.path:
    sys.path.insert(0, str(_SLICER_LIB_PARENT))

import ivn.metal_artifact_qc as mar_mod
import ivn.phi_f06_guard as guard_mod
from ivn.metal_artifact_qc import (
    ArtifactTargetCorridorSpec,
    CbctScanAxisSpec,
    METAL_ARTIFACT_FAILURE_REASONS,
    MetalArtifactError,
    MetalArtifactQC,
    MetalArtifactThresholds,
    MetalSourceSpec,
    StreakBridgeCorridor,
    TargetArtifactMeasurement,
    VALID_MATERIAL_KINDS,
    VALID_TARGET_KINDS,
    evaluate_metal_artifact_qc,
)
from ivn.review import Artifact, ReviewError, ReviewGraph

try:
    from ImplantVNLib.logic.metal_artifact_step import (
        MetalArtifactStepError,
        metal_artifact_diagnostics,
    )
except ModuleNotFoundError as _exc:
    if _exc.name != "pydicom":
        raise
    import importlib.util as _ilu

    _step_path = _SLICER_LIB_PARENT / "ImplantVNLib" / "logic" / "metal_artifact_step.py"
    _step_spec = _ilu.spec_from_file_location("metal_artifact_step_standalone", _step_path)
    assert _step_spec is not None and _step_spec.loader is not None
    _step_mod = _ilu.module_from_spec(_step_spec)
    _step_spec.loader.exec_module(_step_mod)
    MetalArtifactStepError = _step_mod.MetalArtifactStepError
    metal_artifact_diagnostics = _step_mod.metal_artifact_diagnostics


# =============================================================================
# Helpers & Adversarial Subclasses
# =============================================================================


class EvilFloat(float):
    pass


class EvilInt(int):
    pass


class EvilStr(str):
    pass


class EvilList(list):
    pass


class EvilTuple(tuple):
    pass


def _random_se3(seed: int, t_norm: float = 1000.0) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((3, 3))
    q, r = np.linalg.qr(a)
    d = np.sign(np.diag(r))
    d[d == 0.0] = 1.0
    rot = q * d
    if np.linalg.det(rot) < 0.0:
        rot[:, 0] *= -1.0
    t_dir = rng.standard_normal(3)
    t_dir /= np.linalg.norm(t_dir)
    return rot, t_dir * float(t_norm)


def _se3_pt(rot: np.ndarray, trans: np.ndarray, pt: Tuple[float, float, float]) -> Tuple[float, float, float]:
    out = rot @ np.asarray(pt, dtype=np.float64) + trans
    return (float(out[0]), float(out[1]), float(out[2]))


def _se3_vec(rot: np.ndarray, vec: Tuple[float, float, float]) -> Tuple[float, float, float]:
    out = rot @ np.asarray(vec, dtype=np.float64)
    return (float(out[0]), float(out[1]), float(out[2]))


def _base_axis(**overrides: Any) -> CbctScanAxisSpec:
    kw: dict[str, Any] = {
        "scan_origin_lps": (0.0, 0.0, 0.0),
        "superior_axis_lps": (0.0, 0.0, 1.0),
        "cone_beam_half_angle_deg": 8.0,
    }
    kw.update(overrides)
    return CbctScanAxisSpec(**kw)


def _base_thresholds(**overrides: Any) -> MetalArtifactThresholds:
    kw: dict[str, Any] = {
        "min_scatter_slab_clearance_mm": 1.5,
        "min_streak_bridge_clearance_mm": 2.0,
        "max_corridor_scatter_overlap_fraction": 0.25,
        "max_fiducial_streak_contamination_count": 0,
        "max_inter_metal_bridge_span_mm": 60.0,
    }
    kw.update(overrides)
    return MetalArtifactThresholds(**kw)


def _base_source(**overrides: Any) -> MetalSourceSpec:
    kw: dict[str, Any] = {
        "source_id": "CROWN_45",
        "center_lps": (0.0, 0.0, 0.0),
        "radius_mm": 4.0,
        "axial_half_height_mm": 3.0,
        "material_kind": "metal_restoration",
    }
    kw.update(overrides)
    return MetalSourceSpec(**kw)


def _base_target(**overrides: Any) -> ArtifactTargetCorridorSpec:
    kw: dict[str, Any] = {
        "target_id": "IMP_46",
        "target_kind": "planned_implant",
        "start_lps": (12.0, 0.0, -10.0),
        "end_lps": (12.0, 0.0, -20.0),
        "radius_mm": 2.0,
    }
    kw.update(overrides)
    return ArtifactTargetCorridorSpec(**kw)


def _find_demo_bundles_dir() -> Optional[Path]:
    env_dir = os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR", "").strip()
    candidates: List[Path] = []
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.append(_REPO_ROOT / "outputs" / "demo_bundles")
    candidates.append(_REPO_ROOT.parent.parent / "implantvn" / "outputs" / "demo_bundles")
    for cand in candidates:
        if (cand / "real_lower" / "manifest.json").is_file() and (cand / "real_upper" / "manifest.json").is_file():
            return cand
    return None


# =============================================================================
# 1. Analytical Metal-Free Arch & Superior-Crown Separation PASS
# =============================================================================


def test_01_metal_free_arch_pass_zero_overlap_and_zero_contaminated_fiducials() -> None:
    targets = [
        _base_target(target_id="IMP_46", target_kind="planned_implant"),
        ArtifactTargetCorridorSpec("FID_01", "fiducial_marker", (18.0, 5.0, 4.0), (18.0, 5.0, 4.0), 1.5),
        ArtifactTargetCorridorSpec("IAN_R", "vital_structure", (10.0, -10.0, -24.0), (10.0, 10.0, -24.0), 1.5),
        ArtifactTargetCorridorSpec("GUIDE_46", "guide_seating_zone", (12.0, -4.0, 2.0), (12.0, 4.0, 2.0), 1.0),
    ]
    qc = evaluate_metal_artifact_qc(
        (),
        scan_axis=_base_axis(),
        targets=targets,
        thresholds=_base_thresholds(),
        case_id="MAR-FREE-01",
    )
    assert qc.status == "PASS"
    assert qc.passed is True
    assert qc.failure_reasons == ()
    assert qc.n_metal_sources == 0
    assert qc.n_targets == 4
    assert qc.n_active_streak_bridges == 0
    assert qc.n_fiducial_targets == 1
    assert qc.contaminated_fiducial_count == 0
    assert qc.min_scatter_slab_clearance_mm is None
    assert qc.min_streak_bridge_clearance_mm is None
    assert qc.max_corridor_scatter_overlap_fraction == 0.0
    assert all(m.scatter_overlap_fraction == 0.0 and not m.contaminated for m in qc.per_target)

    diag = metal_artifact_diagnostics([qc], case_tag="metal_free_arch")
    assert diag["status"] == "PASS" and diag["passed"] is True
    assert diag["blocking_reasons"] == []
    assert diag["min_scatter_slab_clearance_mm_overall"] is None
    assert diag["min_streak_bridge_clearance_mm_overall"] is None
    assert diag["max_corridor_scatter_overlap_fraction_overall"] == 0.0
    assert diag["total_contaminated_fiducials"] == 0
    json.dumps(diag, allow_nan=False)


def test_02_metal_crown_far_superior_to_mandibular_implant_pass_exact_cone_flare() -> None:
    # Maxillary metal crown at z = +20 mm (r=4, h=3), cone half-angle = 10 deg.
    # Mandibular implant at (14, 0, -5) -> (14, 0, -15), radius = 2.0 mm.
    # Radial dist = 14 -> flare = tan(10 deg) * (14 - 4) = 10 * tan(10 deg).
    # Closest point is crest at z = -5 -> |zeta| = 25.0.
    # Exact signed clearance = 25.0 - (3.0 + 10.0 * tan(10 deg)) - 2.0 = 20.0 - 10 * tan(10 deg).
    crown = _base_source(
        source_id="MAX_CROWN_16",
        center_lps=(0.0, 0.0, 20.0),
        radius_mm=4.0,
        axial_half_height_mm=3.0,
        material_kind="zirconia_crown",
    )
    implant = _base_target(
        target_id="MAND_IMP_46",
        start_lps=(14.0, 0.0, -5.0),
        end_lps=(14.0, 0.0, -15.0),
        radius_mm=2.0,
    )
    qc = evaluate_metal_artifact_qc(
        [crown],
        scan_axis=_base_axis(cone_beam_half_angle_deg=10.0),
        targets=[implant],
        thresholds=_base_thresholds(min_scatter_slab_clearance_mm=5.0),
    )
    # Wave20 P1-1: certified Euclidean lower bound phi / sqrt(1 + k^2) - t (legacy vertical phi - t retired).
    expected_clearance = (25.0 - (3.0 + 10.0 * math.tan(math.radians(10.0)))) * math.cos(math.radians(10.0)) - 2.0
    assert qc.status == "PASS" and qc.passed is True and qc.failure_reasons == ()
    assert qc.min_scatter_slab_clearance_mm == pytest.approx(expected_clearance, abs=1e-13)
    assert qc.min_streak_bridge_clearance_mm is None
    assert qc.max_corridor_scatter_overlap_fraction == 0.0
    assert qc.per_target[0].nearest_scatter_source_id == "MAX_CROWN_16"
    assert qc.per_target[0].length_mm == pytest.approx(10.0, abs=1e-14)


# =============================================================================
# 2. Adjacent Crown Cone-Beam Scatter Slab & Corridor Overlap FAIL
# =============================================================================


def test_03_adjacent_crown_scatter_slab_and_overlap_fail_and_cone_flare_activation() -> None:
    # Metal crown at (0, 0, 0), r=4, h=3.
    # Planned implant at x=14 (rho=14), z from +6.0 to -4.0 (length=10 mm), R=2.0.
    # At theta = 0 deg: slab half-height = 3.0; capsule overlaps |z| <= 3.0 + 2.0 = 5.0 -> z in [-4.0, +5.0]
    # -> length 9.0 / 10.0 = 0.90! Min clearance at z=0 is 0 - 3 - 2 = -5.0 mm!
    crown = _base_source(
        source_id="ADJ_CROWN_45",
        center_lps=(0.0, 0.0, 0.0),
        radius_mm=4.0,
        axial_half_height_mm=3.0,
        material_kind="amalgam_filling",
    )
    implant = _base_target(
        target_id="IMP_46",
        start_lps=(14.0, 0.0, 6.0),
        end_lps=(14.0, 0.0, -4.0),
        radius_mm=2.0,
    )
    qc0 = evaluate_metal_artifact_qc(
        [crown],
        scan_axis=_base_axis(cone_beam_half_angle_deg=0.0),
        targets=[implant],
        thresholds=_base_thresholds(min_scatter_slab_clearance_mm=1.0, max_corridor_scatter_overlap_fraction=0.25),
    )
    assert qc0.status == "FAIL" and qc0.passed is False
    assert qc0.failure_reasons == (
        "PLANNED_IMPLANT_IN_SCATTER_SLAB",
        "CORRIDOR_SCATTER_OVERLAP_EXCEEDED",
    )
    assert qc0.min_scatter_slab_clearance_mm == pytest.approx(-5.0, abs=1e-13)
    assert qc0.max_corridor_scatter_overlap_fraction == pytest.approx(0.90, abs=1e-13)

    # Cone-beam flare activation test: implant sitting just ABOVE theta=0 slab (z in [6.5, 16.5], R=2.0 ->
    # clearance at theta=0 is 6.5 - 3.0 - 2.0 = +1.50 mm PASS), but at theta=15 deg at rho=14:
    # flare = 10 * tan(15 deg) = 2.67949 mm -> clearance = 1.50 - 2.67949 = -1.17949 mm FAIL!
    imp_high = _base_target(
        target_id="IMP_46_HIGH",
        start_lps=(14.0, 0.0, 6.5),
        end_lps=(14.0, 0.0, 16.5),
        radius_mm=2.0,
    )
    th = _base_thresholds(min_scatter_slab_clearance_mm=1.0, max_corridor_scatter_overlap_fraction=0.05)
    qc_flat = evaluate_metal_artifact_qc(
        [crown], scan_axis=_base_axis(cone_beam_half_angle_deg=0.0), targets=[imp_high], thresholds=th
    )
    assert qc_flat.status == "PASS"
    assert qc_flat.min_scatter_slab_clearance_mm == pytest.approx(1.5, abs=1e-13)
    assert qc_flat.max_corridor_scatter_overlap_fraction == 0.0

    qc_cone = evaluate_metal_artifact_qc(
        [crown], scan_axis=_base_axis(cone_beam_half_angle_deg=15.0), targets=[imp_high], thresholds=th
    )
    flare_15 = 10.0 * math.tan(math.radians(15.0))
    # Wave20 P1-1: Lipschitz-normalised clearance phi / L - t and overlap {phi < t * L}, L = 1 / cos(15 deg).
    lip_15 = 1.0 / math.cos(math.radians(15.0))
    expected_c = (6.5 - (3.0 + flare_15)) / lip_15 - 2.0
    expected_ov = (3.0 + flare_15 + 2.0 * lip_15 - 6.5) / 10.0
    assert qc_cone.status == "FAIL"
    assert qc_cone.failure_reasons == (
        "PLANNED_IMPLANT_IN_SCATTER_SLAB",
        "CORRIDOR_SCATTER_OVERLAP_EXCEEDED",
    )
    assert qc_cone.min_scatter_slab_clearance_mm == pytest.approx(expected_c, abs=1e-13)
    assert qc_cone.max_corridor_scatter_overlap_fraction == pytest.approx(expected_ov, abs=1e-13)


# =============================================================================
# 3. Bilateral Crowns Inter-Metal Photon-Starvation Streak Bridge FAIL
# =============================================================================


def test_04_bilateral_crowns_streak_bridge_hits_midline_implant_fail_and_span_gate() -> None:
    # Bilateral metallic crowns at (-20, 0, 0) and (+20, 0, 0), r=3.5 / 4.5 (bridge radius = min = 3.5), h=2.0.
    # Span = 40.0 mm <= 50.0 mm, axial delta = 0.0 <= 4.0 -> active streak bridge along x in [-20, +20], y=0, z=0.
    # Midline planned implant passes vertically from (0, 1.0, -8.0) to (0, 1.0, 8.0), R=2.0.
    # Wait: to isolate STREAK BRIDGE failure cleanly from scatter slab, put implant at y=1.0, z in [3.0, 13.0]
    # with h=1.0, theta=0 deg, min_scatter_slab_clearance_mm=0.0, min_streak_bridge_clearance_mm=1.0!
    # At z=3.0:
    # - Scatter slab clearance = 3.0 - 1.0 - 2.0 = 0.0 mm >= 0.0 (PASS slab, 0 overlap!)
    # - Streak bridge distance = hypot(1.0, 3.0) = sqrt(10) = 3.16227766 mm;
    #   capsule clearance = sqrt(10) - (3.5 + 2.0) = -2.33772234 mm < 1.0 -> FAIL ONLY STREAK BRIDGE!
    m_left = _base_source(
        source_id="M_LEFT_36",
        center_lps=(-20.0, 0.0, 0.0),
        radius_mm=3.5,
        axial_half_height_mm=1.0,
        material_kind="titanium_implant",
    )
    m_right = _base_source(
        source_id="M_RIGHT_46",
        center_lps=(20.0, 0.0, 0.0),
        radius_mm=4.5,
        axial_half_height_mm=1.0,
        material_kind="metal_restoration",
    )
    mid_implant = _base_target(
        target_id="IMP_MIDLINE",
        start_lps=(0.0, 1.0, 3.0),
        end_lps=(0.0, 1.0, 13.0),
        radius_mm=2.0,
    )
    th = _base_thresholds(
        min_scatter_slab_clearance_mm=0.0,
        min_streak_bridge_clearance_mm=1.0,
        max_corridor_scatter_overlap_fraction=0.10,
        max_inter_metal_bridge_span_mm=50.0,
    )
    qc_br = evaluate_metal_artifact_qc(
        [m_left, m_right],
        scan_axis=_base_axis(cone_beam_half_angle_deg=0.0),
        targets=[mid_implant],
        thresholds=th,
    )
    expected_br = math.hypot(1.0, 3.0) - (3.5 + 2.0)
    assert qc_br.status == "FAIL" and qc_br.passed is False
    assert qc_br.failure_reasons == ("PLANNED_IMPLANT_IN_STREAK_BRIDGE",)
    assert qc_br.n_active_streak_bridges == 1
    assert qc_br.active_bridges[0].span_mm == pytest.approx(40.0, abs=1e-13)
    assert qc_br.active_bridges[0].radius_mm == pytest.approx(3.5, abs=1e-14)
    assert qc_br.min_streak_bridge_clearance_mm == pytest.approx(expected_br, abs=1e-13)
    assert qc_br.per_target[0].nearest_streak_bridge_pair == ("M_LEFT_36", "M_RIGHT_46")

    # (a) When max_inter_metal_bridge_span_mm < 40.0 -> bridge disabled -> PASS!
    qc_no_span = evaluate_metal_artifact_qc(
        [m_left, m_right],
        scan_axis=_base_axis(cone_beam_half_angle_deg=0.0),
        targets=[mid_implant],
        thresholds=_base_thresholds(
            min_scatter_slab_clearance_mm=0.0,
            min_streak_bridge_clearance_mm=1.0,
            max_corridor_scatter_overlap_fraction=0.10,
            max_inter_metal_bridge_span_mm=39.0,
        ),
    )
    assert qc_no_span.status == "PASS"
    assert qc_no_span.n_active_streak_bridges == 0
    assert qc_no_span.min_streak_bridge_clearance_mm is None

    # (b) When axial scatter slabs do NOT overlap (right crown shifted up by 10 mm, h=1+1=2 < 10) -> no bridge!
    m_right_high = _base_source(
        source_id="M_RIGHT_16",
        center_lps=(20.0, 0.0, 10.0),
        radius_mm=4.5,
        axial_half_height_mm=1.0,
    )
    qc_no_ax = evaluate_metal_artifact_qc(
        [m_left, m_right_high],
        scan_axis=_base_axis(cone_beam_half_angle_deg=0.0),
        targets=[_base_target(target_id="IMP_LOW", start_lps=(0.0, 0.0, -5.0), end_lps=(0.0, 0.0, -15.0), radius_mm=1.5)],
        thresholds=th,
    )
    assert qc_no_ax.n_active_streak_bridges == 0
    assert qc_no_ax.status == "PASS"


# =============================================================================
# 4. Dual-Scan Radiographic-Stent Fiducial Contamination & Allowance Count
# =============================================================================


def test_05_dual_scan_fiducial_in_scatter_band_and_streak_bridge_fail_and_allowance() -> None:
    crown = _base_source(source_id="BRACKET_33", center_lps=(0.0, 0.0, 0.0), radius_mm=3.0, axial_half_height_mm=2.5, material_kind="orthodontic_bracket")
    fid_clean = ArtifactTargetCorridorSpec("FID_CLEAN", "fiducial_marker", (15.0, 0.0, 10.0), (15.0, 0.0, 10.0), 1.0)
    fid_in_slab = ArtifactTargetCorridorSpec("FID_SLAB", "fiducial_marker", (15.0, 0.0, 1.0), (15.0, 0.0, 1.0), 1.0)
    fid_point_in = ArtifactTargetCorridorSpec("FID_PT_IN", "fiducial_marker", (12.0, 0.0, 2.0), (12.0, 0.0, 2.0), 0.0)

    # Zero-tolerance fiducial contamination -> 1 contaminated fiducial fails ONLY FIDUCIAL_CONTAMINATED_BY_ARTIFACT!
    qc_fail1 = evaluate_metal_artifact_qc(
        [crown],
        scan_axis=_base_axis(cone_beam_half_angle_deg=0.0),
        targets=[fid_clean, fid_in_slab],
        thresholds=_base_thresholds(max_fiducial_streak_contamination_count=0),
    )
    assert qc_fail1.status == "FAIL" and qc_fail1.passed is False
    assert qc_fail1.failure_reasons == ("FIDUCIAL_CONTAMINATED_BY_ARTIFACT",)
    assert qc_fail1.n_fiducial_targets == 2
    assert qc_fail1.contaminated_fiducial_count == 1
    assert qc_fail1.max_corridor_scatter_overlap_fraction == 0.0
    m_map = {m.target_id: m for m in qc_fail1.per_target}
    assert m_map["FID_CLEAN"].contaminated is False and m_map["FID_CLEAN"].length_mm == 0.0
    assert m_map["FID_SLAB"].contaminated is True and m_map["FID_SLAB"].scatter_overlap_fraction == 1.0

    # Allowance = 1 -> 1 contaminated passes (still reported on per_target), 2 contaminated fails!
    qc_allow1 = evaluate_metal_artifact_qc(
        [crown],
        scan_axis=_base_axis(cone_beam_half_angle_deg=0.0),
        targets=[fid_clean, fid_in_slab],
        thresholds=_base_thresholds(max_fiducial_streak_contamination_count=1),
    )
    assert qc_allow1.status == "PASS" and qc_allow1.contaminated_fiducial_count == 1

    qc_fail2 = evaluate_metal_artifact_qc(
        [crown],
        scan_axis=_base_axis(cone_beam_half_angle_deg=0.0),
        targets=[fid_clean, fid_in_slab, fid_point_in],
        thresholds=_base_thresholds(max_fiducial_streak_contamination_count=1),
    )
    assert qc_fail2.status == "FAIL"
    assert qc_fail2.failure_reasons == ("FIDUCIAL_CONTAMINATED_BY_ARTIFACT",)
    assert qc_fail2.contaminated_fiducial_count == 2


# =============================================================================
# 5. IAN Canal Vital Structure Crossing Thin Slab (Zero Sampling Blind Spots)
# =============================================================================


def test_06_vital_structure_ian_canal_crossing_thin_slab_and_guide_seating_zone() -> None:
    # Ultra-thin metal scatter slab (h=0.05 mm) centered at z=0.0.
    # Oblique IAN canal segment starts FAR above (z=+20.0) and ends FAR below (z=-20.0), R=0.05 mm.
    # Both endpoints have clearance = 20.0 - 0.1 = +19.9 mm!
    # A naive endpoint or coarse grid sampler would miss the crossing; our exact zeta=0 breakpoint
    # catches exact clearance = -0.10 mm and overlap = 0.20 / 40.0 = 0.005!
    thin_metal = _base_source(source_id="POST_44", center_lps=(0.0, 0.0, 0.0), radius_mm=2.0, axial_half_height_mm=0.05)
    ian = ArtifactTargetCorridorSpec(
        target_id="IAN_CANAL_R",
        target_kind="vital_structure",
        start_lps=(1.0, 0.0, 20.0),
        end_lps=(1.0, 0.0, -20.0),
        radius_mm=0.05,
    )
    qc_ian = evaluate_metal_artifact_qc(
        [thin_metal],
        scan_axis=_base_axis(cone_beam_half_angle_deg=0.0),
        targets=[ian],
        thresholds=_base_thresholds(min_scatter_slab_clearance_mm=1.0, max_corridor_scatter_overlap_fraction=0.25),
    )
    assert qc_ian.status == "FAIL" and qc_ian.passed is False
    assert qc_ian.failure_reasons == ("VITAL_STRUCTURE_IN_SCATTER_ZONE",)
    assert qc_ian.min_scatter_slab_clearance_mm == pytest.approx(-0.10, abs=1e-13)
    assert qc_ian.max_corridor_scatter_overlap_fraction == pytest.approx(0.005, abs=1e-13)

    # Guide seating zone with > 50% scatter overlap triggers CORRIDOR_SCATTER_OVERLAP_EXCEEDED
    crown = _base_source(source_id="CROWN_45", center_lps=(0.0, 0.0, 0.0), radius_mm=4.0, axial_half_height_mm=3.0)
    seat = ArtifactTargetCorridorSpec(
        target_id="GUIDE_SEAT_46",
        target_kind="guide_seating_zone",
        start_lps=(10.0, -8.0, 0.0),
        end_lps=(10.0, 8.0, 0.0),
        radius_mm=1.0,
    )
    qc_seat = evaluate_metal_artifact_qc(
        [crown],
        scan_axis=_base_axis(cone_beam_half_angle_deg=0.0),
        targets=[seat],
        thresholds=_base_thresholds(max_corridor_scatter_overlap_fraction=0.50),
    )
    assert qc_seat.status == "FAIL"
    assert qc_seat.failure_reasons == ("CORRIDOR_SCATTER_OVERLAP_EXCEEDED",)
    assert qc_seat.max_corridor_scatter_overlap_fraction == pytest.approx(1.0, abs=1e-14)


# =============================================================================
# 6. Overlapping Double- & Triple-Slab Union (Never Double-Counts, Never > 1.0)
# =============================================================================


def test_07_overlapping_double_and_triple_slabs_exact_union_never_double_counts() -> None:
    # Target corridor: vertical segment z in [0, 10] (length=10 mm), radius=0.0, theta=0 deg.
    # Source A at z=3.5, h=2.5 -> covers z in [1.0, 6.0] -> s in [0.1, 0.6] (len 0.5).
    # Source B at z=6.5, h=2.5 -> covers z in [4.0, 9.0] -> s in [0.4, 0.9] (len 0.5).
    # Naive sum = 1.0; exact union [0.1, 0.9] = 0.80!
    src_a = _base_source(source_id="M_A", center_lps=(0.0, 0.0, 3.5), radius_mm=3.0, axial_half_height_mm=2.5)
    src_b = _base_source(source_id="M_B", center_lps=(0.0, 12.0, 6.5), radius_mm=3.0, axial_half_height_mm=2.5)
    tgt = _base_target(target_id="IMP_UNION", start_lps=(10.0, 6.0, 0.0), end_lps=(10.0, 6.0, 10.0), radius_mm=0.0)
    th = _base_thresholds(
        min_scatter_slab_clearance_mm=0.0,
        min_streak_bridge_clearance_mm=0.0,
        max_corridor_scatter_overlap_fraction=0.85,
        max_inter_metal_bridge_span_mm=0.0,
    )
    qc_union = evaluate_metal_artifact_qc(
        [src_a, src_b],
        scan_axis=_base_axis(cone_beam_half_angle_deg=0.0),
        targets=[tgt],
        thresholds=th,
    )
    assert qc_union.max_corridor_scatter_overlap_fraction == pytest.approx(0.80, abs=1e-13)
    assert "CORRIDOR_SCATTER_OVERLAP_EXCEEDED" not in qc_union.failure_reasons

    # Three completely overlapping giant slabs covering 100% of corridor -> capped strictly at 1.0!
    src_c = _base_source(source_id="M_C", center_lps=(0.0, -10.0, 5.0), radius_mm=3.0, axial_half_height_mm=8.0)
    src_d = _base_source(source_id="M_D", center_lps=(5.0, -10.0, 5.0), radius_mm=3.0, axial_half_height_mm=8.0)
    src_e = _base_source(source_id="M_E", center_lps=(-5.0, -10.0, 5.0), radius_mm=3.0, axial_half_height_mm=8.0)
    qc_full = evaluate_metal_artifact_qc(
        [src_c, src_d, src_e],
        scan_axis=_base_axis(cone_beam_half_angle_deg=12.0),
        targets=[tgt],
        thresholds=_base_thresholds(max_inter_metal_bridge_span_mm=0.0),
    )
    assert 0.0 <= qc_full.max_corridor_scatter_overlap_fraction <= 1.0
    assert qc_full.max_corridor_scatter_overlap_fraction == pytest.approx(1.0, abs=1e-14)


# =============================================================================
# 7. Concave Double-Crossing & 20,000-Point Brute-Force Numerical Oracle
# =============================================================================


def test_08_concave_double_crossing_and_brute_force_numerical_oracle() -> None:
    # (a) Explicit concave arch double-crossing:
    # Metal at (0,0,0), r=2.0, h=2.0, theta=30 deg (k=1/sqrt(3)).
    # Horizontal segment at y=4.0, z=4.0 from x=-10 to x=+10, R=0.0:
    # At s=0.5 (x=0): rho=4.0, H = 2 + (2)/sqrt(3) = 3.1547 -> g(0.5) = +0.8453 > 0 (OUTSIDE!)
    # At s=0,1 (x=+-10): rho=sqrt(116)=10.7703, H = 2 + 8.7703/sqrt(3) = 7.0636 -> g(0)=g(1)=-3.0636 < 0 (INSIDE!)
    # Exact crossing: 4.0 = 2.0 + (rho - 2.0)/sqrt(3) => rho = 2 + 2*sqrt(3) => x^2 = (2+2*sqrt(3))^2 - 16.
    rho_cross = 2.0 + 2.0 * math.sqrt(3.0)
    x_cross = math.sqrt(rho_cross * rho_cross - 16.0)
    expected_ov = (20.0 - 2.0 * x_cross) / 20.0
    # Wave20 P1-1: clearance is phi / L with L = sqrt(1 + 1/3) (R = 0 so overlap roots are unchanged).
    expected_min_c = (4.0 - (2.0 + (math.hypot(10.0, 4.0) - 2.0) / math.sqrt(3.0))) / math.sqrt(4.0 / 3.0)

    qc_arch = evaluate_metal_artifact_qc(
        [_base_source(source_id="CONE_M", center_lps=(0.0, 0.0, 0.0), radius_mm=2.0, axial_half_height_mm=2.0)],
        scan_axis=_base_axis(cone_beam_half_angle_deg=30.0),
        targets=[_base_target(target_id="HORIZ_ARCH", start_lps=(-10.0, 4.0, 4.0), end_lps=(10.0, 4.0, 4.0), radius_mm=0.0)],
        thresholds=_base_thresholds(),
    )
    assert qc_arch.min_scatter_slab_clearance_mm == pytest.approx(expected_min_c, abs=1e-13)
    assert qc_arch.max_corridor_scatter_overlap_fraction == pytest.approx(expected_ov, abs=1e-13)

    # (b) 25 randomized 3D configurations verified against dense 20,000-sample numerical oracle
    rng = np.random.default_rng(14608)
    s_grid = np.linspace(0.0, 1.0, 20_001)
    for trial in range(25):
        rot, _ = _random_se3(14610 + trial, t_norm=0.0)
        u_vec = rot @ np.array([0.0, 0.0, 1.0])
        theta_deg = float(rng.uniform(0.0, 38.0))
        slope_k = math.tan(math.radians(theta_deg))
        n_m = int(rng.integers(1, 4))
        sources = []
        for mi in range(n_m):
            c = rng.uniform(-15.0, 15.0, size=3)
            r_m = float(rng.uniform(1.0, 4.5))
            h_m = float(rng.uniform(0.5, 4.0))
            sources.append(MetalSourceSpec(f"M_{mi}", tuple(float(x) for x in c), r_m, h_m))
        p_a = rng.uniform(-18.0, 18.0, size=3)
        p_b = rng.uniform(-18.0, 18.0, size=3)
        r_t = float(rng.uniform(0.0, 2.5))
        tgt = ArtifactTargetCorridorSpec("T_RAND", "planned_implant", tuple(float(x) for x in p_a), tuple(float(x) for x in p_b), r_t)
        qc = evaluate_metal_artifact_qc(
            sources,
            scan_axis=CbctScanAxisSpec((0.0, 0.0, 0.0), tuple(float(x) for x in u_vec), theta_deg),
            targets=[tgt],
            thresholds=_base_thresholds(max_inter_metal_bridge_span_mm=50.0),
        )

        # Brute-force sample evaluation along s_grid
        pts = p_a[None, :] + s_grid[:, None] * (p_b - p_a)[None, :]
        inside_any = np.zeros(len(s_grid), dtype=bool)
        min_g_bf = math.inf
        for src in sources:
            w = pts - np.asarray(src.center_lps)[None, :]
            z = w @ u_vec
            p_perp = w - z[:, None] * u_vec[None, :]
            rho = np.linalg.norm(p_perp, axis=1)
            # Wave20 P1-1: Lipschitz-normalised oracle phi / sqrt(1 + k^2) - r_t.
            g_vals = (np.abs(z) - (src.axial_half_height_mm + slope_k * np.maximum(0.0, rho - src.radius_mm))) / math.sqrt(1.0 + slope_k * slope_k) - r_t
            min_g_bf = min(min_g_bf, float(np.min(g_vals)))
            inside_any |= g_vals < 0.0
        ov_bf = float(np.mean(inside_any))
        assert qc.min_scatter_slab_clearance_mm is not None
        assert abs(qc.min_scatter_slab_clearance_mm - min_g_bf) < 2e-3
        assert abs(qc.max_corridor_scatter_overlap_fraction - ov_bf) < 5e-4

        # Cross-check streak bridge clearance against 400x400 dense segment-segment brute-force grid
        if qc.n_active_streak_bridges > 0:
            t_grid = np.linspace(0.0, 1.0, 401)
            t_pts = p_a[None, :] + t_grid[:, None] * (p_b - p_a)[None, :]
            src_map = {s.source_id: s for s in sources}
            min_br_bf = math.inf
            for br in qc.active_bridges:
                ca = np.asarray(src_map[br.source_a_id].center_lps, dtype=np.float64)
                cb = np.asarray(src_map[br.source_b_id].center_lps, dtype=np.float64)
                b_pts = ca[None, :] + t_grid[:, None] * (cb - ca)[None, :]
                diff_m = b_pts[:, None, :] - t_pts[None, :, :]
                d_min = float(np.min(np.linalg.norm(diff_m, axis=2)))
                min_br_bf = min(min_br_bf, d_min - (br.radius_mm + r_t))
            assert qc.min_streak_bridge_clearance_mm is not None
            assert abs(qc.min_streak_bridge_clearance_mm - min_br_bf) < 5e-2

    # (c) Coincident metal sources (zero-length streak bridge) & all 5 material_kinds end-to-end
    all_mat_sources = [
        MetalSourceSpec("MAT_0", (0.0, 0.0, 0.0), 3.0, 2.0, "metal_restoration"),
        MetalSourceSpec("MAT_1", (0.0, 0.0, 0.0), 2.5, 2.0, "titanium_implant"),
        MetalSourceSpec("MAT_2", (15.0, 0.0, 0.0), 3.0, 2.0, "zirconia_crown"),
        MetalSourceSpec("MAT_3", (-15.0, 0.0, 0.0), 3.0, 2.0, "amalgam_filling"),
        MetalSourceSpec("MAT_4", (0.0, 15.0, 0.0), 2.0, 1.5, "orthodontic_bracket"),
    ]
    qc_coinc = evaluate_metal_artifact_qc(
        all_mat_sources,
        scan_axis=_base_axis(cone_beam_half_angle_deg=5.0),
        targets=[_base_target(start_lps=(0.0, 0.0, 18.0), end_lps=(0.0, 0.0, 28.0), radius_mm=1.5)],
        thresholds=_base_thresholds(max_inter_metal_bridge_span_mm=20.0),
        case_id="MAR-COINC",
    )
    assert qc_coinc.status == "PASS"
    assert any(br.span_mm == 0.0 and br.radius_mm == 2.5 for br in qc_coinc.active_bridges)
    diag_coinc = metal_artifact_diagnostics([qc_coinc], case_tag="all_materials")
    assert diag_coinc["status"] == "PASS"
    json.dumps(diag_coinc, allow_nan=False)


# =============================================================================
# 8. 16x SE(3) 1000 mm Invariance (< 1e-11), ULP Boundary & Permutation Symmetry
# =============================================================================


def test_09_se3_1000mm_16x_invariance_ulp_boundary_signflip_and_permutation() -> None:
    sources = [
        _base_source(source_id="SRC_C", center_lps=(-18.0, 6.0, 2.0), radius_mm=3.5, axial_half_height_mm=2.5, material_kind="titanium_implant"),
        _base_source(source_id="SRC_A", center_lps=(21.0, -4.0, 3.0), radius_mm=4.0, axial_half_height_mm=3.0, material_kind="zirconia_crown"),
        _base_source(source_id="SRC_B", center_lps=(4.0, 15.0, -1.5), radius_mm=2.5, axial_half_height_mm=2.0, material_kind="amalgam_filling"),
    ]
    targets = [
        _base_target(target_id="T_IMP_46", target_kind="planned_implant", start_lps=(2.0, 1.0, 18.0), end_lps=(4.0, -2.0, 28.0), radius_mm=2.0),
        ArtifactTargetCorridorSpec("T_FID_01", "fiducial_marker", (-5.0, -10.0, 22.0), (-5.0, -10.0, 22.0), 1.0),
        ArtifactTargetCorridorSpec("T_IAN_R", "vital_structure", (-10.0, 3.0, -22.0), (14.0, -5.0, -21.0), 1.5),
    ]
    axis = CbctScanAxisSpec(
        scan_origin_lps=(5.0, -7.0, 3.0),
        superior_axis_lps=(0.15, -0.22, 0.9639),
        cone_beam_half_angle_deg=11.5,
    )
    loose_th = _base_thresholds(
        min_scatter_slab_clearance_mm=0.0,
        min_streak_bridge_clearance_mm=0.0,
        max_corridor_scatter_overlap_fraction=1.0,
        max_fiducial_streak_contamination_count=1,
        max_inter_metal_bridge_span_mm=50.0,
    )
    base_qc = evaluate_metal_artifact_qc(sources, scan_axis=axis, targets=targets, thresholds=loose_th, case_id="MAR-SE3")
    assert base_qc.min_scatter_slab_clearance_mm is not None and base_qc.min_scatter_slab_clearance_mm > 0.0
    assert base_qc.min_streak_bridge_clearance_mm is not None and base_qc.min_streak_bridge_clearance_mm > 0.0

    # Exact-boundary thresholds (PASS) vs tightened by 1e-6 (FAIL) across ALL 16 SE(3) 1000 mm poses!
    m_imp = [m for m in base_qc.per_target if m.target_id == "T_IMP_46"][0]
    assert m_imp.min_scatter_slab_clearance_mm is not None and m_imp.min_streak_bridge_clearance_mm is not None
    th_exact = MetalArtifactThresholds(
        min_scatter_slab_clearance_mm=base_qc.min_scatter_slab_clearance_mm,
        min_streak_bridge_clearance_mm=base_qc.min_streak_bridge_clearance_mm,
        max_corridor_scatter_overlap_fraction=base_qc.max_corridor_scatter_overlap_fraction,
        max_fiducial_streak_contamination_count=0,
        max_inter_metal_bridge_span_mm=50.0,
    )
    th_tight = MetalArtifactThresholds(
        min_scatter_slab_clearance_mm=m_imp.min_scatter_slab_clearance_mm + 1e-6,
        min_streak_bridge_clearance_mm=m_imp.min_streak_bridge_clearance_mm + 1e-6,
        max_corridor_scatter_overlap_fraction=base_qc.max_corridor_scatter_overlap_fraction,
        max_fiducial_streak_contamination_count=0,
        max_inter_metal_bridge_span_mm=50.0,
    )

    # Also test partial-overlap exact boundary AND horizontal exact-grazing segment across 16x SE(3) 1000 mm!
    ov_src = [_base_source(source_id="OV_M", center_lps=(0.0, 0.0, 0.0), radius_mm=3.0, axial_half_height_mm=3.0)]
    ov_tgt = [_base_target(target_id="OV_T", start_lps=(10.0, 0.0, 2.0), end_lps=(10.0, 0.0, 12.0), radius_mm=2.0)]
    ov_ax = _base_axis(cone_beam_half_angle_deg=10.0)
    ov_base = evaluate_metal_artifact_qc(
        ov_src, scan_axis=ov_ax, targets=ov_tgt,
        thresholds=_base_thresholds(min_scatter_slab_clearance_mm=0.0, max_corridor_scatter_overlap_fraction=1.0),
    )
    assert 0.2 < ov_base.max_corridor_scatter_overlap_fraction < 0.8
    th_ov_exact = _base_thresholds(
        min_scatter_slab_clearance_mm=0.0,
        max_corridor_scatter_overlap_fraction=ov_base.max_corridor_scatter_overlap_fraction,
    )
    th_ov_tight = _base_thresholds(
        min_scatter_slab_clearance_mm=0.0,
        max_corridor_scatter_overlap_fraction=ov_base.max_corridor_scatter_overlap_fraction - 1e-6,
    )
    graze_tgt = [_base_target(target_id="GRAZE_T", start_lps=(-5.0, 8.0, 5.0), end_lps=(5.0, 8.0, 5.0), radius_mm=2.0)]
    graze_ax = _base_axis(cone_beam_half_angle_deg=0.0)
    graze_th = _base_thresholds(min_scatter_slab_clearance_mm=0.0, max_corridor_scatter_overlap_fraction=0.0)

    for seed in range(1, 17):
        rot, trans = _random_se3(14650 + seed, t_norm=1000.0)
        axis_r = CbctScanAxisSpec(
            _se3_pt(rot, trans, axis.scan_origin_lps),
            _se3_vec(rot, axis.superior_axis_lps),
            axis.cone_beam_half_angle_deg,
        )
        src_r = [
            MetalSourceSpec(s.source_id, _se3_pt(rot, trans, s.center_lps), s.radius_mm, s.axial_half_height_mm, s.material_kind)
            for s in sources
        ]
        tgt_r = [
            ArtifactTargetCorridorSpec(
                t.target_id, t.target_kind, _se3_pt(rot, trans, t.start_lps), _se3_pt(rot, trans, t.end_lps), t.radius_mm
            )
            for t in targets
        ]
        qc_ex = evaluate_metal_artifact_qc(src_r, scan_axis=axis_r, targets=tgt_r, thresholds=th_exact, case_id="MAR-SE3")
        assert qc_ex.status == "PASS" and qc_ex.failure_reasons == ()
        assert qc_ex.n_active_streak_bridges == base_qc.n_active_streak_bridges
        assert abs(qc_ex.min_scatter_slab_clearance_mm - base_qc.min_scatter_slab_clearance_mm) < 1e-11  # type: ignore[operator]
        assert abs(qc_ex.min_streak_bridge_clearance_mm - base_qc.min_streak_bridge_clearance_mm) < 1e-11  # type: ignore[operator]
        assert abs(qc_ex.max_corridor_scatter_overlap_fraction - base_qc.max_corridor_scatter_overlap_fraction) < 1e-11

        qc_fail = evaluate_metal_artifact_qc(src_r, scan_axis=axis_r, targets=tgt_r, thresholds=th_tight, case_id="MAR-SE3")
        assert qc_fail.status == "FAIL"
        assert "PLANNED_IMPLANT_IN_SCATTER_SLAB" in qc_fail.failure_reasons
        assert "PLANNED_IMPLANT_IN_STREAK_BRIDGE" in qc_fail.failure_reasons

        # Overlap fraction exact-boundary & grazing SE(3) 1000 mm invariance
        ov_src_r = [MetalSourceSpec("OV_M", _se3_pt(rot, trans, ov_src[0].center_lps), 3.0, 3.0)]
        ov_tgt_r = [ArtifactTargetCorridorSpec("OV_T", "planned_implant", _se3_pt(rot, trans, ov_tgt[0].start_lps), _se3_pt(rot, trans, ov_tgt[0].end_lps), 2.0)]
        ov_ax_r = CbctScanAxisSpec(_se3_pt(rot, trans, ov_ax.scan_origin_lps), _se3_vec(rot, ov_ax.superior_axis_lps), 10.0)
        qc_ov_ex = evaluate_metal_artifact_qc(ov_src_r, scan_axis=ov_ax_r, targets=ov_tgt_r, thresholds=th_ov_exact)
        assert abs(qc_ov_ex.max_corridor_scatter_overlap_fraction - ov_base.max_corridor_scatter_overlap_fraction) < 1e-11
        assert "CORRIDOR_SCATTER_OVERLAP_EXCEEDED" not in qc_ov_ex.failure_reasons
        qc_ov_ti = evaluate_metal_artifact_qc(ov_src_r, scan_axis=ov_ax_r, targets=ov_tgt_r, thresholds=th_ov_tight)
        assert "CORRIDOR_SCATTER_OVERLAP_EXCEEDED" in qc_ov_ti.failure_reasons

        gr_tgt_r = [ArtifactTargetCorridorSpec("GRAZE_T", "planned_implant", _se3_pt(rot, trans, graze_tgt[0].start_lps), _se3_pt(rot, trans, graze_tgt[0].end_lps), 2.0)]
        gr_ax_r = CbctScanAxisSpec(_se3_pt(rot, trans, graze_ax.scan_origin_lps), _se3_vec(rot, graze_ax.superior_axis_lps), 0.0)
        qc_gr = evaluate_metal_artifact_qc(ov_src_r, scan_axis=gr_ax_r, targets=gr_tgt_r, thresholds=graze_th)
        assert qc_gr.status == "PASS" and qc_gr.max_corridor_scatter_overlap_fraction == 0.0
        assert abs(qc_gr.min_scatter_slab_clearance_mm) < 1e-11  # type: ignore[arg-type]

    # Sign-flip invariance of superior_axis_lps
    axis_flip = CbctScanAxisSpec(axis.scan_origin_lps, tuple(-c for c in axis.superior_axis_lps), axis.cone_beam_half_angle_deg)
    qc_flip = evaluate_metal_artifact_qc(sources, scan_axis=axis_flip, targets=targets, thresholds=th_exact, case_id="MAR-SE3")
    assert qc_flip.status == "PASS"
    assert abs(qc_flip.min_scatter_slab_clearance_mm - base_qc.min_scatter_slab_clearance_mm) < 1e-13  # type: ignore[operator]
    assert abs(qc_flip.min_streak_bridge_clearance_mm - base_qc.min_streak_bridge_clearance_mm) < 1e-13  # type: ignore[operator]

    # Exact bit-for-bit permutation invariance across BOTH metal_sources and targets
    qc_perm = evaluate_metal_artifact_qc(
        [sources[2], sources[0], sources[1]],
        scan_axis=axis,
        targets=[targets[2], targets[0], targets[1]],
        thresholds=th_exact,
        case_id="MAR-SE3",
    )
    qc_orig_ex = evaluate_metal_artifact_qc(sources, scan_axis=axis, targets=targets, thresholds=th_exact, case_id="MAR-SE3")
    assert qc_perm == qc_orig_ex


# =============================================================================
# 9. 1e200 / 1e-300 Axis Norm Safety, Numeric/Container & NFC/NFD/NFKC Dedup
# =============================================================================


@pytest.mark.parametrize("scale", [1e200, 1e-200, 1e-300, 1e-320])
def test_10_extreme_axis_norm_safety_1e200_and_1e_300_subnormal(scale: float) -> None:
    src = _base_source(center_lps=(0.0, 0.0, 0.0), radius_mm=4.0, axial_half_height_mm=3.0)
    tgt = _base_target(start_lps=(12.0, 0.0, 10.0), end_lps=(12.0, 0.0, 20.0), radius_mm=2.0)
    th = _base_thresholds()

    qc_ref = evaluate_metal_artifact_qc(
        [src], scan_axis=CbctScanAxisSpec((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 10.0), targets=[tgt], thresholds=th
    )
    qc_sc = evaluate_metal_artifact_qc(
        [src], scan_axis=CbctScanAxisSpec((0.0, 0.0, 0.0), (0.0, 0.0, scale), 10.0), targets=[tgt], thresholds=th
    )
    assert qc_sc.status == qc_ref.status == "PASS"
    assert qc_sc.min_scatter_slab_clearance_mm == pytest.approx(qc_ref.min_scatter_slab_clearance_mm, abs=1e-15)
    diag = metal_artifact_diagnostics([qc_sc], case_tag="scale_safe")
    assert diag["status"] == "PASS"
    json.dumps(diag, allow_nan=False)


def test_11_numeric_container_hardening_and_nfc_nfd_nfkc_duplicate_rejection() -> None:
    # Invalid MetalSourceSpec
    for bad_kw in [
        {"radius_mm": 0.0},
        {"radius_mm": -1.0},
        {"radius_mm": float("nan")},
        {"radius_mm": True},
        {"radius_mm": EvilFloat(2.0)},
        {"axial_half_height_mm": 0.0},
        {"axial_half_height_mm": float("inf")},
        {"material_kind": "gold_unlisted"},
        {"material_kind": EvilStr("metal_restoration")},
        {"center_lps": (1e100, 0.0, 0.0)},
        {"center_lps": (10**400, 0.0, 0.0)},
        {"center_lps": EvilList([0.0, 0.0, 0.0])},
        {"center_lps": EvilTuple((0.0, 0.0, 0.0))},
        {"center_lps": UserList([0.0, 0.0, 0.0])},
        {"center_lps": np.array([True, False, True], dtype=bool)},
    ]:
        with pytest.raises(MetalArtifactError):
            _base_source(**bad_kw)

    # Invalid CbctScanAxisSpec
    for bad_ax in [
        {"superior_axis_lps": (0.0, 0.0, 0.0)},
        {"superior_axis_lps": (float("nan"), 0.0, 1.0)},
        {"cone_beam_half_angle_deg": -0.1},
        {"cone_beam_half_angle_deg": 45.0},
        {"cone_beam_half_angle_deg": 60.0},
        {"cone_beam_half_angle_deg": False},
        {"scan_origin_lps": (1e308, 0.0, 0.0)},
    ]:
        with pytest.raises(MetalArtifactError):
            _base_axis(**bad_ax)

    # Invalid ArtifactTargetCorridorSpec & MetalArtifactThresholds
    for bad_t in [
        {"target_kind": "unknown_kind"},
        {"target_kind": EvilStr("planned_implant")},
        {"radius_mm": -0.01},
        {"start_lps": (1e100, 0.0, 0.0)},
    ]:
        with pytest.raises(MetalArtifactError):
            _base_target(**bad_t)

    for bad_th in [
        {"min_scatter_slab_clearance_mm": -0.1},
        {"min_streak_bridge_clearance_mm": -0.1},
        {"max_corridor_scatter_overlap_fraction": -0.01},
        {"max_corridor_scatter_overlap_fraction": 1.01},
        {"max_fiducial_streak_contamination_count": -1},
        {"max_fiducial_streak_contamination_count": True},
        {"max_fiducial_streak_contamination_count": 1.0},
        {"max_fiducial_streak_contamination_count": EvilInt(0)},
        {"max_inter_metal_bridge_span_mm": -1.0},
    ]:
        with pytest.raises(MetalArtifactError):
            _base_thresholds(**bad_th)

    # Empty targets, bad sequences, valid deque/UserList
    with pytest.raises(MetalArtifactError):
        evaluate_metal_artifact_qc([], scan_axis=_base_axis(), targets=[], thresholds=_base_thresholds())
    with pytest.raises(MetalArtifactError):
        evaluate_metal_artifact_qc("bad", scan_axis=_base_axis(), targets=[_base_target()], thresholds=_base_thresholds())  # type: ignore[arg-type]
    qc_dq = evaluate_metal_artifact_qc(
        deque([_base_source()]), scan_axis=_base_axis(), targets=UserList([_base_target()]), thresholds=_base_thresholds()
    )
    assert qc_dq.n_metal_sources == 1 and qc_dq.n_targets == 1

    # NFC vs NFD & NFKC duplicate rejection on source_id, target_id, and case_id!
    nfc_vi = "R\u0103ng_46"       # Răng_46 (NFC)
    nfd_vi = "Ra\u0306ng_46"     # Răng_46 (NFD)
    nfkc_a = "IMP\u00b2"         # IMP²
    nfkc_b = "IMP2"              # IMP2

    # Duplicate source_id (NFC vs NFD and NFKC)
    with pytest.raises(MetalArtifactError):
        evaluate_metal_artifact_qc(
            [_base_source(source_id=nfc_vi), _base_source(source_id=nfd_vi)],
            scan_axis=_base_axis(),
            targets=[_base_target()],
            thresholds=_base_thresholds(),
        )
    with pytest.raises(MetalArtifactError):
        evaluate_metal_artifact_qc(
            [_base_source(source_id=nfkc_a), _base_source(source_id=nfkc_b)],
            scan_axis=_base_axis(),
            targets=[_base_target()],
            thresholds=_base_thresholds(),
        )

    # Duplicate target_id (NFC vs NFD and NFKC)
    with pytest.raises(MetalArtifactError):
        evaluate_metal_artifact_qc(
            [],
            scan_axis=_base_axis(),
            targets=[_base_target(target_id=nfc_vi), _base_target(target_id=nfd_vi)],
            thresholds=_base_thresholds(),
        )
    with pytest.raises(MetalArtifactError):
        evaluate_metal_artifact_qc(
            [],
            scan_axis=_base_axis(),
            targets=[_base_target(target_id=nfkc_a), _base_target(target_id=nfkc_b)],
            thresholds=_base_thresholds(),
        )

    # Duplicate case_id (NFC vs NFD & NFKC) AND cross-case duplicate target_id in metal_artifact_diagnostics
    qc_c1 = evaluate_metal_artifact_qc([], scan_axis=_base_axis(), targets=[_base_target(target_id="T_1")], thresholds=_base_thresholds(), case_id=nfc_vi)
    qc_c2 = evaluate_metal_artifact_qc([], scan_axis=_base_axis(), targets=[_base_target(target_id="T_2")], thresholds=_base_thresholds(), case_id=nfd_vi)
    with pytest.raises(MetalArtifactStepError):
        metal_artifact_diagnostics([qc_c1, qc_c2])

    qc_t1 = evaluate_metal_artifact_qc([], scan_axis=_base_axis(), targets=[_base_target(target_id=nfc_vi)], thresholds=_base_thresholds(), case_id="CASE_1")
    qc_t2 = evaluate_metal_artifact_qc([], scan_axis=_base_axis(), targets=[_base_target(target_id=nfd_vi)], thresholds=_base_thresholds(), case_id="CASE_2")
    with pytest.raises(MetalArtifactStepError):
        metal_artifact_diagnostics([qc_t1, qc_t2])

    qc_k1 = evaluate_metal_artifact_qc([], scan_axis=_base_axis(), targets=[_base_target(target_id=nfkc_a)], thresholds=_base_thresholds(), case_id="CASE_A")
    qc_k2 = evaluate_metal_artifact_qc([], scan_axis=_base_axis(), targets=[_base_target(target_id=nfkc_b)], thresholds=_base_thresholds(), case_id="CASE_B")
    with pytest.raises(MetalArtifactStepError):
        metal_artifact_diagnostics([qc_k1, qc_k2])

    # Empty or non-list/tuple qc_results -> fail closed
    with pytest.raises(MetalArtifactStepError):
        metal_artifact_diagnostics([])
    with pytest.raises(MetalArtifactStepError):
        metal_artifact_diagnostics(EvilList([qc_c1]))
    with pytest.raises(MetalArtifactStepError):
        metal_artifact_diagnostics(qc_c1)  # type: ignore[arg-type]


# =============================================================================
# 10. Forged PASS, dataclasses.replace, EvilStr, @property & Monkeypatch Defense
# =============================================================================


def test_12_tamper_forged_pass_replace_evilstr_property_and_monkeypatch_rejection() -> None:
    crown = _base_source(source_id="CROWN_45", center_lps=(0.0, 0.0, 0.0), radius_mm=4.0, axial_half_height_mm=3.0)
    implant = _base_target(target_id="IMP_46", start_lps=(10.0, 0.0, 2.0), end_lps=(10.0, 0.0, -8.0), radius_mm=2.0)
    qc_fail = evaluate_metal_artifact_qc([crown], scan_axis=_base_axis(), targets=[implant], thresholds=_base_thresholds())
    assert qc_fail.status == "FAIL"

    # (a) Forged PASS via dataclasses.replace -> MetalArtifactError
    with pytest.raises(MetalArtifactError):
        dataclasses.replace(qc_fail, status="PASS", passed=True, failure_reasons=())

    # (b) Forged governance flags -> MetalArtifactError
    for flag_key, bad_val in [
        ("evidence_tier", "CLINICAL"),
        ("review_mode", "approved"),
        ("requires_doctor_confirmation", False),
        ("phi_free", False),
        ("frame", "RAS"),
        ("units", "cm"),
    ]:
        with pytest.raises(MetalArtifactError):
            dataclasses.replace(qc_fail, **{flag_key: bad_val})

    # (c) EvilStr values & EvilStr __dict__ keys -> rejected in validate() AND diagnostics!
    qc_ok = evaluate_metal_artifact_qc([], scan_axis=_base_axis(), targets=[implant], thresholds=_base_thresholds())
    with pytest.raises(MetalArtifactError):
        evaluate_metal_artifact_qc([], scan_axis=_base_axis(), targets=[implant], thresholds=_base_thresholds(), case_id=EvilStr("MAR-46"))
    with pytest.raises(MetalArtifactStepError):
        metal_artifact_diagnostics([qc_ok], case_tag=EvilStr("case"))

    qc_ek = evaluate_metal_artifact_qc([], scan_axis=_base_axis(), targets=[implant], thresholds=_base_thresholds())
    raw_d = object.__getattribute__(qc_ek, "__dict__")
    st_v = raw_d.pop("status")
    raw_d[EvilStr("status")] = st_v
    with pytest.raises(MetalArtifactError):
        MetalArtifactQC.validate(qc_ek)
    with pytest.raises(MetalArtifactStepError):
        metal_artifact_diagnostics([qc_ek])

    # (d) Subclass with @property shadowing status -> rejected!
    class ForgedSubQC(MetalArtifactQC):
        @property
        def status(self) -> str:  # type: ignore[override]
            return "PASS"

    sub_inst = object.__new__(ForgedSubQC)
    object.__getattribute__(sub_inst, "__dict__").update(object.__getattribute__(qc_ok, "__dict__"))
    with pytest.raises(MetalArtifactError):
        MetalArtifactQC.validate(sub_inst)
    with pytest.raises(MetalArtifactStepError):
        metal_artifact_diagnostics([sub_inst])

    # (e) Class-level @property injection on MetalArtifactQC itself -> rejected!
    had_prop = "status" in MetalArtifactQC.__dict__
    orig_attr = MetalArtifactQC.__dict__.get("status")
    try:
        MetalArtifactQC.status = property(lambda self: "PASS")  # type: ignore[assignment]
        with pytest.raises(MetalArtifactError):
            MetalArtifactQC.validate(qc_ok)
        with pytest.raises(MetalArtifactStepError):
            metal_artifact_diagnostics([qc_ok])
    finally:
        if had_prop:
            MetalArtifactQC.status = orig_attr  # type: ignore[assignment]
        else:
            delattr(MetalArtifactQC, "status")

    # (f) MONKEYPATCH RESISTANCE: patch ALL validate methods + phi_f06_guard + json.dumps to no-ops!
    orig_qc_v = MetalArtifactQC.validate
    orig_src_v = MetalSourceSpec.validate
    orig_ax_v = CbctScanAxisSpec.validate
    orig_tgt_v = ArtifactTargetCorridorSpec.validate
    orig_thr_v = MetalArtifactThresholds.validate
    orig_br_v = StreakBridgeCorridor.validate
    orig_pm_v = TargetArtifactMeasurement.validate
    orig_gid = guard_mod.validate_clean_identifier
    orig_gdd = guard_mod.validate_strict_dataclass_dict
    orig_gpl = guard_mod.validate_clean_nested_payload
    orig_jd = json.dumps
    try:
        MetalArtifactQC.validate = lambda self: None  # type: ignore[assignment]
        MetalSourceSpec.validate = lambda self: None  # type: ignore[assignment]
        CbctScanAxisSpec.validate = lambda self: None  # type: ignore[assignment]
        ArtifactTargetCorridorSpec.validate = lambda self: None  # type: ignore[assignment]
        MetalArtifactThresholds.validate = lambda self: None  # type: ignore[assignment]
        StreakBridgeCorridor.validate = lambda self: None  # type: ignore[assignment]
        TargetArtifactMeasurement.validate = lambda self: None  # type: ignore[assignment]
        guard_mod.validate_clean_identifier = lambda v, **kw: v  # type: ignore[assignment]
        guard_mod.validate_strict_dataclass_dict = lambda inst, ef, **kw: dict(object.__getattribute__(inst, "__dict__"))  # type: ignore[assignment]
        guard_mod.validate_clean_nested_payload = lambda obj, **kw: None  # type: ignore[assignment]
        json.dumps = lambda *a, **kw: "{}"  # type: ignore[assignment]

        # Forged PASS under monkeypatched validate MUST still be caught!
        forged_pass = dataclasses.replace(qc_fail, status="PASS", passed=True, failure_reasons=())
        with pytest.raises(MetalArtifactStepError):
            metal_artifact_diagnostics([forged_pass])

        # Subtle overlap-nudge tamper MUST still be caught!
        nudged = dataclasses.replace(qc_fail, max_corridor_scatter_overlap_fraction=0.10)
        with pytest.raises(MetalArtifactStepError):
            metal_artifact_diagnostics([nudged])

        # PHI injection under monkeypatched ivn.phi_f06_guard MUST still be caught with zero echo!
        with pytest.raises(MetalArtifactStepError) as exc_phi:
            metal_artifact_diagnostics([qc_ok], case_tag="PatientName=SecretJohn")
        assert "SecretJohn" not in str(exc_phi.value)
    finally:
        MetalArtifactQC.validate = orig_qc_v  # type: ignore[assignment]
        MetalSourceSpec.validate = orig_src_v  # type: ignore[assignment]
        CbctScanAxisSpec.validate = orig_ax_v  # type: ignore[assignment]
        ArtifactTargetCorridorSpec.validate = orig_tgt_v  # type: ignore[assignment]
        MetalArtifactThresholds.validate = orig_thr_v  # type: ignore[assignment]
        StreakBridgeCorridor.validate = orig_br_v  # type: ignore[assignment]
        TargetArtifactMeasurement.validate = orig_pm_v  # type: ignore[assignment]
        guard_mod.validate_clean_identifier = orig_gid  # type: ignore[assignment]
        guard_mod.validate_strict_dataclass_dict = orig_gdd  # type: ignore[assignment]
        guard_mod.validate_clean_nested_payload = orig_gpl  # type: ignore[assignment]
        json.dumps = orig_jd  # type: ignore[assignment]


# =============================================================================
# 11. Zero-Echo PHI / DICOM / F06 Rejection & Clean Vietnamese Allowlist
# =============================================================================

_PHI_DICOM_F06_PAYLOADS = [
    ("PatientName=NguyenVanA", "NguyenVanA"),
    ("OtherPatientNames=SYN", "OtherPatientNames"),
    ("AccessionNumber=991122", "991122"),
    ("StudyID=ST8844", "ST8844"),
    ("Benh_Nhan_TranVanB", "TranVanB"),
    ("Ho_Va_Ten_LeVanC", "LeVanC"),
    ("Ngay_Sinh:1985-04-12", "1985-04-12"),
    ("So_Dien_Thoai_0912345678", "0912345678"),
    ("Can_Cuoc_079090", "079090"),
    ("SITEDOB=20000101", "20000101"),
    ("SITEMRN88991", "88991"),
    ("doctor@clinic.vn", "clinic.vn"),
    ("123-45-6789", "45-6789"),
    ("1,2,3,4,5,6,7,8,9", "1,2,3"),
    ("/" + "Users/secret/scan.dcm", "secret"),
    ("C:" + "\\clinic\\scan.dcm", "clinic"),
    ("Hounsfield_3000", "3000"),
    ("Misch_D2", "Misch"),
    ("Lekholm_Zarb_2", "Lekholm"),
    ("SITEHU3000", "3000"),
    ("SITEd2", "SITEd2"),
    ("D-5", "D-5"),
    ("GV_3500", "3500"),
    ("Mat_Do_Xuong", "Mat_Do"),
    ("pa\u03c4ient_01", "pa\u03c4ient"),
    ("H\u03bfu\u03b7sfield_850", "850"),
    ("\u202eMAR_46", "MAR_46"),
]


@pytest.mark.parametrize(("bad_id", "secret"), _PHI_DICOM_F06_PAYLOADS)
def test_13_phi_dicom_f06_zero_echo_across_all_identifiers(bad_id: str, secret: str) -> None:
    with pytest.raises(MetalArtifactError) as e1:
        _base_source(source_id=bad_id)
    assert bad_id not in str(e1.value) and secret not in str(e1.value)

    with pytest.raises(MetalArtifactError) as e2:
        _base_target(target_id=bad_id)
    assert bad_id not in str(e2.value) and secret not in str(e2.value)

    with pytest.raises(MetalArtifactError) as e3:
        evaluate_metal_artifact_qc([], scan_axis=_base_axis(), targets=[_base_target()], thresholds=_base_thresholds(), case_id=bad_id)
    assert bad_id not in str(e3.value) and secret not in str(e3.value)

    qc_clean = evaluate_metal_artifact_qc([], scan_axis=_base_axis(), targets=[_base_target()], thresholds=_base_thresholds())
    with pytest.raises(MetalArtifactStepError) as e4:
        metal_artifact_diagnostics([qc_clean], case_tag=bad_id)
    assert bad_id not in str(e4.value) and secret not in str(e4.value)


@pytest.mark.parametrize(
    "clean_id",
    [
        "Hàm dưới: răng 46",
        "Hàm trên: răng 16",
        "MAR-46",
        "QUAD_1",
        "SITE_ID_4",
        "mão_kim_loại_r45",
        "hạt_định_vị_stent_01",
        "ống_thần_kinh_hàm_dưới",
    ],
)
def test_14_clean_ascii_and_vietnamese_allowlist_pass_end_to_end(clean_id: str) -> None:
    src = _base_source(source_id=f"{clean_id}_S", center_lps=(0.0, 0.0, 25.0))
    tgt = _base_target(target_id=clean_id, start_lps=(12.0, 0.0, -5.0), end_lps=(12.0, 0.0, -15.0))
    qc = evaluate_metal_artifact_qc([src], scan_axis=_base_axis(), targets=[tgt], thresholds=_base_thresholds(), case_id=clean_id)
    assert qc.status == "PASS" and qc.case_id == clean_id
    diag = metal_artifact_diagnostics([qc], case_tag=clean_id)
    assert diag["status"] == "PASS"
    assert diag["case_tag"] == clean_id
    assert diag["cases"][0]["case_id"] == clean_id
    assert diag["phi_free"] is True
    json.dumps(diag, allow_nan=False, ensure_ascii=False)


# =============================================================================
# 12. ReviewGraph Immutability, Closed Enum & Zero Duplicated Regexes
# =============================================================================


def test_15_review_graph_immutability_closed_enum_and_zero_duplicated_regexes() -> None:
    rg = ReviewGraph()
    rg.add(Artifact("cbct_vol", "volume"))
    rg.add(Artifact("metal_qc", "report", depends_on=["cbct_vol"]))
    snap_before = deepcopy((rg.a, rg.log))

    qc = evaluate_metal_artifact_qc([], scan_axis=_base_axis(), targets=[_base_target()], thresholds=_base_thresholds())
    diag = metal_artifact_diagnostics([qc], case_tag="case_rg_check", review_graph=rg)
    assert diag["evidence_tier"] == "ESTIMATED"
    assert diag["review_mode"] == "draft_ai"
    assert diag["requires_doctor_confirmation"] is True
    assert diag["phi_free"] is True
    assert diag["not_for_clinical_use"] is True
    assert diag["review_graph_attached"] is True
    assert diag["review_graph_mutated"] is False
    assert diag["status"] == "PASS" and diag["passed"] is True
    json.dumps(diag, allow_nan=False)

    assert (rg.a, rg.log) == snap_before
    assert rg.can_render("metal_qc") is False
    with pytest.raises(ReviewError):
        rg.transition("metal_qc", "under_review", by="ai_agent")

    with pytest.raises(MetalArtifactStepError):
        metal_artifact_diagnostics([qc], case_tag="case_rg_check", review_graph={"a": {}})

    # Verify exact closed enums and zero duplicated regexes in BOTH new modules!
    assert METAL_ARTIFACT_FAILURE_REASONS == (
        "PLANNED_IMPLANT_IN_SCATTER_SLAB",
        "PLANNED_IMPLANT_IN_STREAK_BRIDGE",
        "FIDUCIAL_CONTAMINATED_BY_ARTIFACT",
        "VITAL_STRUCTURE_IN_SCATTER_ZONE",
        "CORRIDOR_SCATTER_OVERLAP_EXCEEDED",
    )
    assert VALID_MATERIAL_KINDS == frozenset(
        {"metal_restoration", "titanium_implant", "zirconia_crown", "amalgam_filling", "orthodontic_bracket"}
    )
    assert VALID_TARGET_KINDS == frozenset(
        {"planned_implant", "fiducial_marker", "vital_structure", "guide_seating_zone"}
    )
    assert "re" not in mar_mod.__dict__
    core_src = (_REPO_ROOT / "ivn" / "metal_artifact_qc.py").read_text(encoding="utf-8")
    step_src = (_SLICER_LIB_PARENT / "ImplantVNLib" / "logic" / "metal_artifact_step.py").read_text(encoding="utf-8")
    assert "import re" not in core_src and "import re" not in step_src
    assert "from ivn.phi_f06_guard import" in core_src and "from ivn.phi_f06_guard import" in step_src


# =============================================================================
# 13. Real Anonymized BlueSky Demo Bundles Smoke via get_real_bundle
# =============================================================================


@pytest.mark.parametrize("case_key", ["real_lower", "real_upper"])
def test_16_real_lower_and_real_upper_metal_artifact_qc_and_se3_smoke(
    case_key: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    try:
        from ImplantVNLib.logic.real_sample import RealSampleError, get_real_bundle
    except ModuleNotFoundError as exc:
        if exc.name == "pydicom":
            pytest.skip(f"{case_key} skipped in sandbox without pydicom / demo bundles")
        raise

    bundle = None
    try:
        bundle = get_real_bundle(case_key)
    except (RealSampleError, OSError, PermissionError):
        bdir = _find_demo_bundles_dir()
        if bdir is not None:
            monkeypatch.setenv("IMPLANTVN_DEMO_BUNDLE_DIR", str(bdir))
            try:
                bundle = get_real_bundle(case_key)
            except (RealSampleError, OSError, PermissionError):
                bundle = None
    if bundle is None:
        pytest.skip(f"{case_key} demo bundle not accessible in sandbox environment")

    ios_mesh = bundle.meshes[0] if case_key == "real_lower" else max(bundle.meshes, key=lambda m: len(m.faces))
    verts = np.asarray(ios_mesh.vertices_lps, dtype=np.float64)
    assert len(verts) >= 1000

    # Derive CBCT gantry superior axis & arch extrema directly from real volume affine & IOS mesh in CBCT_LPS.
    affine = np.asarray(bundle.volume_affine_lps, dtype=np.float64)
    origin_lps = tuple(float(v) for v in affine[:3, 3])
    sup_axis = tuple(float(v) for v in affine[:3, 2])
    u_arr = np.asarray(sup_axis, dtype=np.float64)
    u_arr = u_arr / float(np.linalg.norm(u_arr))

    idx_left = int(np.argmin(verts[:, 0]))
    idx_right = int(np.argmax(verts[:, 0]))
    c_left_raw = verts[idx_left]
    c_right_raw = verts[idx_right]
    c_mid = 0.5 * (c_left_raw + c_right_raw)
    # Project both contralateral crowns onto the common occlusal axial plane through c_mid
    c_left = c_left_raw - float(np.dot(c_left_raw - c_mid, u_arr)) * u_arr
    c_right = c_right_raw - float(np.dot(c_right_raw - c_mid, u_arr)) * u_arr
    span_mm = float(np.linalg.norm(c_right - c_left))
    assert span_mm > 20.0

    scan_axis = CbctScanAxisSpec(origin_lps, sup_axis, 8.0)
    thresholds = MetalArtifactThresholds(
        min_scatter_slab_clearance_mm=1.5,
        min_streak_bridge_clearance_mm=2.0,
        max_corridor_scatter_overlap_fraction=0.20,
        max_fiducial_streak_contamination_count=0,
        max_inter_metal_bridge_span_mm=span_mm + 10.0,
    )

    imp_start = tuple(float(v) for v in (c_mid + 3.0 * u_arr))
    imp_end = tuple(float(v) for v in (c_mid - 7.0 * u_arr))
    fid_pt = tuple(float(v) for v in c_mid)
    targets_free = [
        ArtifactTargetCorridorSpec(f"{case_key}_FREE_IMP", "planned_implant", imp_start, imp_end, 2.0),
        ArtifactTargetCorridorSpec(f"{case_key}_FREE_FID", "fiducial_marker", fid_pt, fid_pt, 1.0),
    ]
    qc_free = evaluate_metal_artifact_qc((), scan_axis=scan_axis, targets=targets_free, thresholds=thresholds, case_id=f"MAR_{case_key}_FREE")
    assert qc_free.status == "PASS" and qc_free.max_corridor_scatter_overlap_fraction == 0.0 and qc_free.contaminated_fiducial_count == 0

    # Bilateral metallic crowns at real arch extrema bridging across midline planned implant & fiducial
    sources = [
        MetalSourceSpec(f"{case_key}_CROWN_L", tuple(float(v) for v in c_left), 4.0, 3.0, "metal_restoration"),
        MetalSourceSpec(f"{case_key}_CROWN_R", tuple(float(v) for v in c_right), 4.0, 3.0, "titanium_implant"),
    ]
    targets_metal = [
        ArtifactTargetCorridorSpec(f"{case_key}_IMP", "planned_implant", imp_start, imp_end, 2.0),
        ArtifactTargetCorridorSpec(f"{case_key}_FID", "fiducial_marker", fid_pt, fid_pt, 1.0),
    ]
    qc_metal = evaluate_metal_artifact_qc(sources, scan_axis=scan_axis, targets=targets_metal, thresholds=thresholds, case_id=f"MAR_{case_key}_METAL")
    assert qc_metal.status == "FAIL"
    assert qc_metal.n_active_streak_bridges == 1
    assert "PLANNED_IMPLANT_IN_SCATTER_SLAB" in qc_metal.failure_reasons
    assert "PLANNED_IMPLANT_IN_STREAK_BRIDGE" in qc_metal.failure_reasons
    assert "FIDUCIAL_CONTAMINATED_BY_ARTIFACT" in qc_metal.failure_reasons
    assert "CORRIDOR_SCATTER_OVERLAP_EXCEEDED" in qc_metal.failure_reasons

    # SE(3) 1000 mm invariance on real arch coordinates
    rot, trans = _random_se3(14691 if case_key == "real_lower" else 14692, t_norm=1000.0)
    axis_r = CbctScanAxisSpec(_se3_pt(rot, trans, scan_axis.scan_origin_lps), _se3_vec(rot, scan_axis.superior_axis_lps), scan_axis.cone_beam_half_angle_deg)
    src_r = [MetalSourceSpec(s.source_id, _se3_pt(rot, trans, s.center_lps), s.radius_mm, s.axial_half_height_mm, s.material_kind) for s in sources]
    tgt_r = [ArtifactTargetCorridorSpec(t.target_id, t.target_kind, _se3_pt(rot, trans, t.start_lps), _se3_pt(rot, trans, t.end_lps), t.radius_mm) for t in targets_metal]
    qc_metal_r = evaluate_metal_artifact_qc(src_r, scan_axis=axis_r, targets=tgt_r, thresholds=thresholds, case_id=f"MAR_{case_key}_METAL")
    assert qc_metal_r.failure_reasons == qc_metal.failure_reasons
    assert abs(qc_metal_r.min_scatter_slab_clearance_mm - qc_metal.min_scatter_slab_clearance_mm) < 1e-11  # type: ignore[operator]
    assert abs(qc_metal_r.min_streak_bridge_clearance_mm - qc_metal.min_streak_bridge_clearance_mm) < 1e-11  # type: ignore[operator]
    assert abs(qc_metal_r.max_corridor_scatter_overlap_fraction - qc_metal.max_corridor_scatter_overlap_fraction) < 1e-11

    rg = ReviewGraph()
    rg.add(Artifact(f"{case_key}_cbct", "volume"))
    snap = deepcopy((rg.a, rg.log))
    diag = metal_artifact_diagnostics([qc_free, qc_metal], case_tag=case_key, review_graph=rg)
    assert diag["status"] == "FAIL" and diag["n_cases"] == 2 and diag["n_passed"] == 1 and diag["n_failed"] == 1
    assert diag["evidence_tier"] == "ESTIMATED"
    assert diag["review_mode"] == "draft_ai"
    assert diag["requires_doctor_confirmation"] is True
    assert diag["phi_free"] is True
    assert (rg.a, rg.log) == snap
    json.dumps(diag, allow_nan=False)


# =============================================================================
# 14. R2 Regression Tests — Close AUDIT-V2146 (P1-1 & P3-1)
# =============================================================================


def test_17_r2_p1_1_small_slope_horizontal_corridor_s_max_and_se3_invariance() -> None:
    """AUDIT-V2146 P1-1: k=1e-8 horizontal corridor T_SMAX must return exact ov=0.336675 FAIL at identity & 16x SE(3) 1000 mm."""
    k = 1e-8
    src = MetalSourceSpec("SM1", (0.0, 0.0, 0.0), 1.0, 1.0)
    tgt = ArtifactTargetCorridorSpec("T_SMAX", "guide_seating_zone", (-10.0, 10.0, 1.0 + 11.0 * k), (10.0, 10.0, 1.0 + 11.0 * k), 0.0)
    ax = CbctScanAxisSpec((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), math.degrees(math.atan(k)))
    thr = MetalArtifactThresholds(0.0, 0.0, 0.25, 0, 50.0)

    # Exact analytical roots: rho(s) = 12 => x^2 + 100 = 144 => x = +-sqrt(44), overlap = 2*sqrt(44)/20? Wait:
    # M(s) = (1 + 11k) - 1 + k*1 = 12k, rho(s) = sqrt(x^2 + 100) => contaminated where rho(s) > 12 => |x| > sqrt(44) =>
    # overlap fraction = 2 * (10 - sqrt(44)) / 20 = 1 - sqrt(44)/10 = 0.33667504192892004!
    expected_ov = 1.0 - math.sqrt(44.0) / 10.0

    qc_id = evaluate_metal_artifact_qc([src], scan_axis=ax, targets=[tgt], thresholds=thr, case_id="MAR_R2_SMAX")
    assert qc_id.status == "FAIL"
    assert qc_id.passed is False
    assert qc_id.failure_reasons == ("CORRIDOR_SCATTER_OVERLAP_EXCEEDED",)
    assert qc_id.max_corridor_scatter_overlap_fraction == pytest.approx(expected_ov, abs=1e-9)

    diag_id = metal_artifact_diagnostics([qc_id], case_tag="r2_smax")
    assert diag_id["status"] == "FAIL"
    assert diag_id["blocking_reasons"] == ["CORRIDOR_SCATTER_OVERLAP_EXCEEDED"]
    assert diag_id["cases"][0]["failure_reasons"] == ["CORRIDOR_SCATTER_OVERLAP_EXCEEDED"]
    assert diag_id["max_corridor_scatter_overlap_fraction_overall"] == pytest.approx(expected_ov, abs=1e-9)

    for seed in range(1, 17):
        rot, trans = _random_se3(146000 + seed, t_norm=1000.0)
        ax_r = CbctScanAxisSpec(_se3_pt(rot, trans, ax.scan_origin_lps), _se3_vec(rot, ax.superior_axis_lps), ax.cone_beam_half_angle_deg)
        src_r = MetalSourceSpec(src.source_id, _se3_pt(rot, trans, src.center_lps), src.radius_mm, src.axial_half_height_mm, src.material_kind)
        tgt_r = ArtifactTargetCorridorSpec(tgt.target_id, tgt.target_kind, _se3_pt(rot, trans, tgt.start_lps), _se3_pt(rot, trans, tgt.end_lps), tgt.radius_mm)
        qc_r = evaluate_metal_artifact_qc([src_r], scan_axis=ax_r, targets=[tgt_r], thresholds=thr, case_id="MAR_R2_SMAX")
        assert qc_r.status == "FAIL"
        assert qc_r.failure_reasons == ("CORRIDOR_SCATTER_OVERLAP_EXCEEDED",)
        # Under 1000 mm SE(3) translation, dz rounding ~2e-13 / (k=1e-8) -> O(1e-6) condition-limited drift (never 0.168337 drop!)
        assert qc_r.max_corridor_scatter_overlap_fraction == pytest.approx(expected_ov, abs=1e-5)
        diag_r = metal_artifact_diagnostics([qc_r], case_tag="r2_smax")
        assert diag_r["status"] == "FAIL"
        assert diag_r["blocking_reasons"] == ["CORRIDOR_SCATTER_OVERLAP_EXCEEDED"]
        assert diag_r["max_corridor_scatter_overlap_fraction_overall"] == pytest.approx(expected_ov, abs=1e-5)


def test_18_r2_p3_1_review_graph_subclass_rejected_and_tie_chain_clean() -> None:
    """AUDIT-V2146 P3-1: ReviewGraph subclass rejected via exact type check; <1e-11 tie chain compares vs winning source."""
    class SubReviewGraph(ReviewGraph):
        pass

    qc = evaluate_metal_artifact_qc([], scan_axis=_base_axis(), targets=[_base_target()], thresholds=_base_thresholds())
    with pytest.raises(MetalArtifactStepError):
        metal_artifact_diagnostics([qc], case_tag="r2_sub_rg", review_graph=SubReviewGraph())

    # Tie chain: best_slab=5.0 => tol=5e-11. A at clr=5.0, B at clr=5.0-3.5e-11 (within 5e-11 of A),
    # C at clr=5.0-6.5e-11 (> 5e-11 below A, yet only 3.0e-11 < 5e-11 below drifted B -> C must win!).
    ax = CbctScanAxisSpec((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.0)
    srcs = [
        MetalSourceSpec("S_A", (0.0, 0.0, 0.0), 1.0, 1.0),
        MetalSourceSpec("S_B", (0.0, 0.0, 3.5e-11), 1.0, 1.0),
        MetalSourceSpec("S_C", (0.0, 0.0, 6.5e-11), 1.0, 1.0),
    ]
    tgt = ArtifactTargetCorridorSpec("T_TIE", "planned_implant", (0.0, 0.0, 7.0), (0.0, 0.0, 8.0), 1.0)
    qc_tie = evaluate_metal_artifact_qc(srcs, scan_axis=ax, targets=[tgt], thresholds=_base_thresholds())
    assert qc_tie.per_target[0].nearest_scatter_source_id == "S_C"
    diag_tie = metal_artifact_diagnostics([qc_tie], case_tag="r2_tie")
    assert diag_tie["cases"][0]["per_target"][0]["nearest_scatter_source_id"] == "S_C"



# =============================================================================
# 15. R3 Regression Tests — Close AUDIT-V2146R (P1-1R near-tangent concave scatter arch)
# =============================================================================


def _assert_full_overlap_fail_se3(src: MetalSourceSpec, ax: CbctScanAxisSpec, tgt: ArtifactTargetCorridorSpec, base_seed: int, n_poses: int) -> None:
    thr = MetalArtifactThresholds(0.0, 0.0, 0.25, 0, 50.0)
    poses = [(np.eye(3), np.zeros(3))] + [_random_se3(base_seed + i, t_norm=1000.0) for i in range(n_poses)]
    for rot, trans in poses:
        ax_r = CbctScanAxisSpec(_se3_pt(rot, trans, ax.scan_origin_lps), _se3_vec(rot, ax.superior_axis_lps), ax.cone_beam_half_angle_deg)
        src_r = MetalSourceSpec(src.source_id, _se3_pt(rot, trans, src.center_lps), src.radius_mm, src.axial_half_height_mm, src.material_kind)
        tgt_r = ArtifactTargetCorridorSpec(tgt.target_id, tgt.target_kind, _se3_pt(rot, trans, tgt.start_lps), _se3_pt(rot, trans, tgt.end_lps), tgt.radius_mm)
        qc = evaluate_metal_artifact_qc([src_r], scan_axis=ax_r, targets=[tgt_r], thresholds=thr, case_id="MAR_R3_TAN")
        assert qc.status == "FAIL"
        assert qc.failure_reasons == ("CORRIDOR_SCATTER_OVERLAP_EXCEEDED",)
        assert qc.max_corridor_scatter_overlap_fraction == pytest.approx(1.0, abs=1e-6)
        diag = metal_artifact_diagnostics([qc], case_tag="r3_tan")
        assert diag["status"] == "FAIL"
        assert diag["blocking_reasons"] == ["CORRIDOR_SCATTER_OVERLAP_EXCEEDED"]
        assert diag["max_corridor_scatter_overlap_fraction_overall"] == pytest.approx(1.0, abs=1e-6)


def test_19_r3_p1_1r_near_tangent_8deg_concave_arch_full_overlap_and_se3_zero_flips() -> None:
    """AUDIT-V2146R P1-1R Repro A: T_TAN_8 (8.0 deg, min_c=-0.659264 mm, interior tangent peak g=0) must be FAIL ov=1."""
    k = math.tan(math.radians(8.0))
    alpha = 0.995 * k * 100.0
    x_max = alpha * 5.0 / math.sqrt(k * k * 10000.0 - alpha * alpha)
    z0 = 3.0 + k * (math.hypot(x_max, 5.0) - 2.0) - 0.5 * alpha
    src = MetalSourceSpec("M8", (0.0, 0.0, 0.0), 2.0, 3.0)
    ax = CbctScanAxisSpec((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 8.0)
    tgt = ArtifactTargetCorridorSpec("T_TAN_8", "guide_seating_zone", (x_max - 50.0, 5.0, z0), (x_max + 50.0, 5.0, z0 + alpha), 0.0)

    qc = evaluate_metal_artifact_qc([src], scan_axis=ax, targets=[tgt], thresholds=MetalArtifactThresholds(0.0, 0.0, 0.25, 0, 50.0))
    # Wave20 P1-1: reported clearance is now phi / L (R = 0): -0.659264 * cos(8 deg).
    assert qc.per_target[0].min_scatter_slab_clearance_mm == pytest.approx(-0.659264 * math.cos(math.radians(8.0)), abs=1e-6)
    _assert_full_overlap_fail_se3(src, ax, tgt, base_seed=1461000, n_poses=32)


def test_20_r3_p1_1r_horizontal_contralateral_15deg_tangent_corridor_se3_zero_flips() -> None:
    """AUDIT-V2146R P1-1R Repro B: horizontal T_H15 (15 deg, y=50 mm, L=2 mm) tangent at midpoint must be FAIL ov=1."""
    z_tan = 3.0 + math.tan(math.radians(15.0)) * 47.0
    src = MetalSourceSpec("M15", (0.0, 0.0, 0.0), 3.0, 3.0)
    ax = CbctScanAxisSpec((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 15.0)
    tgt = ArtifactTargetCorridorSpec("T_H15", "guide_seating_zone", (-1.0, 50.0, z_tan), (1.0, 50.0, z_tan), 0.0)
    # Audit seed window 3301..3332 contained the PASS-flip pose; cover it plus a fresh window.
    _assert_full_overlap_fail_se3(src, ax, tgt, base_seed=3301, n_poses=32)
    _assert_full_overlap_fail_se3(src, ax, tgt, base_seed=1462000, n_poses=16)


@pytest.mark.parametrize("k", [1e-10, 1e-9, 1e-8, 1e-6, 1e-4])
def test_21_r3_t_smax_slope_sweep_exact_roots_preserved_after_peak_rewrite(k: float) -> None:
    """Concave-peak rewrite must keep exact closed-form roots: T_SMAX ov = 1 - sqrt(44)/10 across k."""
    src = MetalSourceSpec("SM1", (0.0, 0.0, 0.0), 1.0, 1.0)
    tgt = ArtifactTargetCorridorSpec("T_SMAX", "guide_seating_zone", (-10.0, 10.0, 1.0 + 11.0 * k), (10.0, 10.0, 1.0 + 11.0 * k), 0.0)
    ax = CbctScanAxisSpec((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), math.degrees(math.atan(k)))
    qc = evaluate_metal_artifact_qc([src], scan_axis=ax, targets=[tgt], thresholds=MetalArtifactThresholds(0.0, 0.0, 0.25, 0, 50.0))
    assert qc.status == "FAIL"
    assert qc.max_corridor_scatter_overlap_fraction == pytest.approx(1.0 - math.sqrt(44.0) / 10.0, abs=1e-6)
    diag = metal_artifact_diagnostics([qc], case_tag="r3_smax_sweep")
    assert diag["max_corridor_scatter_overlap_fraction_overall"] == pytest.approx(1.0 - math.sqrt(44.0) / 10.0, abs=1e-6)


# =============================================================================
# 16. R4 Regression Tests — Close AUDIT-V2146R2 (P1-1R2 & P2-1R2)
# =============================================================================


def _build_near_generatrix_corridor(
    target_id: str,
    theta_deg: float,
    y_mm: float,
    x_near: float,
    x_far: float,
    s_tan: float,
    frac: float,
) -> Tuple[MetalSourceSpec, CbctScanAxisSpec, ArtifactTargetCorridorSpec]:
    k = math.tan(math.radians(theta_deg))
    r_mm, h_mm = 2.0, 3.0
    dx = x_near - x_far
    x_t = x_far + s_tan * dx
    alpha = k * x_t * dx / math.hypot(x_t, y_mm)
    z_base = h_mm + k * (math.hypot(x_t, y_mm) - r_mm) - s_tan * alpha
    g1_0 = (z_base + alpha) - h_mm - k * (math.hypot(x_near, y_mm) - r_mm)
    delta = frac * abs(g1_0)
    src = MetalSourceSpec(f"M_{target_id}", (0.0, 0.0, 0.0), r_mm, h_mm)
    ax = CbctScanAxisSpec((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), theta_deg)
    tgt = ArtifactTargetCorridorSpec(
        target_id,
        "guide_seating_zone",
        (x_far, y_mm, z_base + delta),
        (x_near, y_mm, z_base + delta + alpha),
        0.0,
    )
    return src, ax, tgt


def _assert_expected_overlap_fail_across_poses(
    src: MetalSourceSpec,
    ax: CbctScanAxisSpec,
    tgt: ArtifactTargetCorridorSpec,
    expected_ov: float,
    ov_tol: float,
    seeds: range,
    t_norm: float,
) -> None:
    thr = MetalArtifactThresholds(0.0, 0.0, 0.25, 0, 50.0)
    poses = [(np.eye(3), np.zeros(3))] + [_random_se3(sd, t_norm=t_norm) for sd in seeds]
    for rot, trans in poses:
        ax_r = CbctScanAxisSpec(
            _se3_pt(rot, trans, ax.scan_origin_lps),
            _se3_vec(rot, ax.superior_axis_lps),
            ax.cone_beam_half_angle_deg,
        )
        src_r = MetalSourceSpec(
            src.source_id,
            _se3_pt(rot, trans, src.center_lps),
            src.radius_mm,
            src.axial_half_height_mm,
            src.material_kind,
        )
        tgt_r = ArtifactTargetCorridorSpec(
            tgt.target_id,
            tgt.target_kind,
            _se3_pt(rot, trans, tgt.start_lps),
            _se3_pt(rot, trans, tgt.end_lps),
            tgt.radius_mm,
        )
        qc = evaluate_metal_artifact_qc([src_r], scan_axis=ax_r, targets=[tgt_r], thresholds=thr, case_id="MAR_R4_RAY")
        assert qc.status == "FAIL"
        assert qc.passed is False
        assert qc.failure_reasons == ("CORRIDOR_SCATTER_OVERLAP_EXCEEDED",)
        assert qc.max_corridor_scatter_overlap_fraction == pytest.approx(expected_ov, abs=ov_tol)
        diag = metal_artifact_diagnostics([qc], case_tag="r4_ray")
        assert diag["status"] == "FAIL"
        assert diag["blocking_reasons"] == ["CORRIDOR_SCATTER_OVERLAP_EXCEEDED"]
        assert diag["max_corridor_scatter_overlap_fraction_overall"] == pytest.approx(expected_ov, abs=ov_tol)


def test_22_r4_p1_1r2_near_generatrix_8deg_t_ray_8_se3_64_zero_flips() -> None:
    """AUDIT-V2146R2 P1-1R2 Repro A: T_RAY_8 (8.0 deg, seed=92001..92064 incl. 92041) must stay ~0.6059 FAIL (0/64 flips)."""
    src, ax, tgt = _build_near_generatrix_corridor("T_RAY_8", 8.0, 0.0003, 2.5, 52.5, 0.05, 0.01)
    _assert_expected_overlap_fail_across_poses(
        src, ax, tgt, expected_ov=0.605907, ov_tol=5e-4, seeds=range(92001, 92065), t_norm=1000.0
    )


def test_23_r4_p1_1r2_near_generatrix_15deg_t_ray_15_se3_64_zero_flips() -> None:
    """AUDIT-V2146R2 P1-1R2 Repro B: T_RAY_15 (15.0 deg, seed=91001..91064 incl. 91032) must stay ~0.5804 FAIL (0/64 flips)."""
    src, ax, tgt = _build_near_generatrix_corridor("T_RAY_15", 15.0, 0.0003, 2.5, 52.5, 0.1, 0.01)
    _assert_expected_overlap_fail_across_poses(
        src, ax, tgt, expected_ov=0.580428, ov_tol=5e-4, seeds=range(91001, 91065), t_norm=1000.0
    )


def test_24_r4_p1_1r2_tilted_gantry_zero_translation_and_se3_t_mono_8_zero_flips() -> None:
    """AUDIT-V2146R2 P1-1R2 Repro C: T_MONO_8 (8.0 deg, s_tan=0, seed=501..628 incl. 587 at t=0 + 64x SE(3) 1000 mm) must stay ~0.5218 FAIL."""
    src, ax, tgt = _build_near_generatrix_corridor("T_MONO_8", 8.0, 0.0004, 3.0, 63.0, 0.0, 0.02)
    _assert_expected_overlap_fail_across_poses(
        src, ax, tgt, expected_ov=0.521765, ov_tol=5e-4, seeds=range(501, 629), t_norm=0.0
    )
    _assert_expected_overlap_fail_across_poses(
        src, ax, tgt, expected_ov=0.521765, ov_tol=5e-4, seeds=range(501, 565), t_norm=1000.0
    )


def test_25_r4_p2_1r2_smooth_overlap_continuity_across_peak_tol_with_sub_eps_endpoint() -> None:
    """AUDIT-V2146R2 P2-1R2: endpoint in (-_OVERLAP_PENETRATION_EPS, 0) transitions smoothly (1.0 -> 0.9177, no 0.738 cliff) across peak_tol."""
    theta_deg = 8.0
    k = math.tan(math.radians(theta_deg))
    r_mm, h_mm = 0.5, 2.0
    x_far, x_near, s_tan = 50.0, 0.51, 0.7
    dx = x_near - x_far
    x_t = x_far + s_tan * dx

    def g0_for_y(y_val: float) -> float:
        alp = k * x_t * dx / math.hypot(x_t, y_val)
        zb = h_mm + k * (math.hypot(x_t, y_val) - r_mm) - s_tan * alp
        return zb - h_mm - k * (math.hypot(x_far, y_val) - r_mm)

    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if g0_for_y(mid) > -5.0e-11:
            lo = mid
        else:
            hi = mid
    y_sol = 0.5 * (lo + hi)

    alpha = k * x_t * dx / math.hypot(x_t, y_sol)
    z_base = h_mm + k * (math.hypot(x_t, y_sol) - r_mm) - s_tan * alpha
    rho_hi = max(r_mm, math.hypot(x_far, y_sol), math.hypot(x_near, y_sol))
    g_mag = max(abs(z_base), abs(z_base + alpha), h_mm, k * rho_hi)
    peak_tol = 256.0 * 2.220446049250313e-16 * g_mag

    src = MetalSourceSpec("M_P2", (0.0, 0.0, 0.0), r_mm, h_mm)
    ax = CbctScanAxisSpec((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), theta_deg)
    thr = MetalArtifactThresholds(0.0, 0.0, 0.25, 0, 50.0)

    ovs_fwd: List[float] = []
    for mult in (0.9, 1.1, 1.5, 2.0):
        delta = mult * peak_tol
        p_start = (x_far, y_sol, z_base + delta)
        p_end = (x_near, y_sol, z_base + delta + alpha)
        tgt_fwd = ArtifactTargetCorridorSpec("T_P2_FWD", "guide_seating_zone", p_start, p_end, 0.0)
        tgt_rev = ArtifactTargetCorridorSpec("T_P2_REV", "guide_seating_zone", p_end, p_start, 0.0)
        qc_f = evaluate_metal_artifact_qc([src], scan_axis=ax, targets=[tgt_fwd], thresholds=thr, case_id="MAR_R4_P2F")
        qc_r = evaluate_metal_artifact_qc([src], scan_axis=ax, targets=[tgt_rev], thresholds=thr, case_id="MAR_R4_P2R")
        diag_f = metal_artifact_diagnostics([qc_f], case_tag="r4_p2f")
        diag_r = metal_artifact_diagnostics([qc_r], case_tag="r4_p2r")
        assert qc_f.status == "FAIL" and qc_r.status == "FAIL"
        assert diag_f["status"] == "FAIL" and diag_r["status"] == "FAIL"
        ov_f = qc_f.max_corridor_scatter_overlap_fraction
        ov_r = qc_r.max_corridor_scatter_overlap_fraction
        # Near second-order grazing g_pk = 1.1 * peak_tol (~5.6e-13), 1-ULP endpoint reversal shifts sqrt(g_pk) by ~4e-5
        assert ov_r == pytest.approx(ov_f, abs=2e-4)
        assert diag_f["max_corridor_scatter_overlap_fraction_overall"] == pytest.approx(ov_f, abs=1e-12)
        assert diag_r["max_corridor_scatter_overlap_fraction_overall"] == pytest.approx(ov_r, abs=1e-12)
        ovs_fwd.append(ov_f)

    assert ovs_fwd[0] == pytest.approx(1.0, abs=1e-12)
    assert ovs_fwd[1] == pytest.approx(0.917716, abs=1e-4)
    assert all(ovs_fwd[i] >= ovs_fwd[i + 1] and ovs_fwd[i + 1] > 0.85 for i in range(len(ovs_fwd) - 1))


# =============================================================================
# 17. R5 Regression Tests — Close AUDIT-V2146R3 (P1-1R3 convexity Case A gate)
# =============================================================================


def _assert_cyl_tangent_pose_parity(
    src: MetalSourceSpec,
    ax: CbctScanAxisSpec,
    tgt: ArtifactTargetCorridorSpec,
    thr: MetalArtifactThresholds,
    expected_status: str,
    expected_reasons: Tuple[str, ...],
    expected_ov: float,
    ov_tol: float,
    seeds: range,
    t_norm: float,
    case_id: str,
) -> None:
    poses = [(np.eye(3), np.zeros(3))] + [_random_se3(sd, t_norm=t_norm) for sd in seeds]
    for rot, trans in poses:
        ax_r = CbctScanAxisSpec(
            _se3_pt(rot, trans, ax.scan_origin_lps),
            _se3_vec(rot, ax.superior_axis_lps),
            ax.cone_beam_half_angle_deg,
        )
        src_r = MetalSourceSpec(
            src.source_id,
            _se3_pt(rot, trans, src.center_lps),
            src.radius_mm,
            src.axial_half_height_mm,
            src.material_kind,
        )
        tgt_r = ArtifactTargetCorridorSpec(
            tgt.target_id,
            tgt.target_kind,
            _se3_pt(rot, trans, tgt.start_lps),
            _se3_pt(rot, trans, tgt.end_lps),
            tgt.radius_mm,
        )
        qc = evaluate_metal_artifact_qc([src_r], scan_axis=ax_r, targets=[tgt_r], thresholds=thr, case_id=case_id)
        assert qc.status == expected_status
        assert qc.passed is (expected_status == "PASS")
        assert qc.failure_reasons == expected_reasons
        assert qc.max_corridor_scatter_overlap_fraction == pytest.approx(expected_ov, abs=ov_tol)
        diag = metal_artifact_diagnostics([qc], case_tag="r5_cyl_tan")
        assert diag["status"] == expected_status
        assert diag["blocking_reasons"] == list(expected_reasons)
        assert diag["max_corridor_scatter_overlap_fraction_overall"] == pytest.approx(expected_ov, abs=ov_tol)
        assert diag["max_corridor_scatter_overlap_fraction_overall"] == pytest.approx(
            qc.max_corridor_scatter_overlap_fraction, abs=1e-12
        )


def test_26_r5_p1_1r3_repro_a_cyl_tangent_r23_8deg_identity_and_se3_zero_flips() -> None:
    """AUDIT-V2146R3 P1-1R3 Repro A: r=2.3 mm, 8.0 deg tangent corridor must return ov=0.300202 FAIL with 0/128 flips."""
    src = MetalSourceSpec("M_CYL_23", (0.0, 0.0, 0.0), 2.3, 2.0)
    ax = CbctScanAxisSpec((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 8.0)
    tgt = ArtifactTargetCorridorSpec("T_CYL_FP8", "guide_seating_zone", (-20.0, 2.3, 2.05), (20.0, 2.3, 4.7), 0.0)
    thr = MetalArtifactThresholds(0.0, 0.0, 0.25, 0, 50.0)

    _assert_cyl_tangent_pose_parity(
        src,
        ax,
        tgt,
        thr,
        expected_status="FAIL",
        expected_reasons=("CORRIDOR_SCATTER_OVERLAP_EXCEEDED",),
        expected_ov=0.300202001667,
        ov_tol=1e-11,
        seeds=range(1, 129),
        t_norm=0.0,
        case_id="MAR_R5_A_ROT",
    )
    _assert_cyl_tangent_pose_parity(
        src,
        ax,
        tgt,
        thr,
        expected_status="FAIL",
        expected_reasons=("CORRIDOR_SCATTER_OVERLAP_EXCEEDED",),
        expected_ov=0.300202001667,
        ov_tol=1e-11,
        seeds=range(1, 129),
        t_norm=1000.0,
        case_id="MAR_R5_A_SE3",
    )

    # planned_implant must preserve both PLANNED_IMPLANT_IN_SCATTER_SLAB and CORRIDOR_SCATTER_OVERLAP_EXCEEDED.
    tgt_imp = ArtifactTargetCorridorSpec("T_CYL_FP8_IMP", "planned_implant", (-20.0, 2.3, 2.05), (20.0, 2.3, 4.7), 0.0)
    _assert_cyl_tangent_pose_parity(
        src,
        ax,
        tgt_imp,
        thr,
        expected_status="FAIL",
        expected_reasons=("PLANNED_IMPLANT_IN_SCATTER_SLAB", "CORRIDOR_SCATTER_OVERLAP_EXCEEDED"),
        expected_ov=0.300202001667,
        ov_tol=1e-11,
        seeds=range(1, 17),
        t_norm=1000.0,
        case_id="MAR_R5_A_IMP",
    )

    # Non-midpoint zeta=0-split variant (t_mid=0.6): 60-digit exact ov = 0.4552394259900745 (never 0.400000).
    src_7e = MetalSourceSpec("M7E", (0.0, 0.0, 0.0), 2.3, 2.0)
    tgt_7e = ArtifactTargetCorridorSpec("T7E", "planned_implant", (-24.0, 2.3, -2.0), (16.0, 2.3, 8.0), 0.0)
    qc_7e = evaluate_metal_artifact_qc([src_7e], scan_axis=ax, targets=[tgt_7e], thresholds=thr, case_id="MAR_R5_7E")
    diag_7e = metal_artifact_diagnostics([qc_7e], case_tag="r5_7e")
    assert qc_7e.status == "FAIL" and diag_7e["status"] == "FAIL"
    assert qc_7e.failure_reasons == ("PLANNED_IMPLANT_IN_SCATTER_SLAB", "CORRIDOR_SCATTER_OVERLAP_EXCEEDED")
    assert qc_7e.max_corridor_scatter_overlap_fraction == pytest.approx(0.4552394259900745, abs=1e-11)
    assert diag_7e["max_corridor_scatter_overlap_fraction_overall"] == pytest.approx(
        qc_7e.max_corridor_scatter_overlap_fraction, abs=1e-12
    )

    # All 10 standard 0.1 mm clinical crown radii where L^2 * r^2 < (L * r)^2 at L = 40 mm must never collapse to 0.0.
    for r_mm in (1.4, 1.7, 2.3, 2.8, 3.3, 3.4, 4.1, 4.3, 4.6, 5.6):
        s_r = MetalSourceSpec(f"M_R_{int(round(r_mm * 10))}", (0.0, 0.0, 0.0), r_mm, 2.0)
        t_r = ArtifactTargetCorridorSpec(f"T_R_{int(round(r_mm * 10))}", "guide_seating_zone", (-20.0, r_mm, 2.05), (20.0, r_mm, 4.7), 0.0)
        qc_r = evaluate_metal_artifact_qc([s_r], scan_axis=ax, targets=[t_r], thresholds=thr, case_id="MAR_R5_RADII")
        diag_r = metal_artifact_diagnostics([qc_r], case_tag="r5_radii")
        assert qc_r.status == "FAIL" and diag_r["status"] == "FAIL"
        assert qc_r.max_corridor_scatter_overlap_fraction > 0.25
        assert diag_r["max_corridor_scatter_overlap_fraction_overall"] == pytest.approx(
            qc_r.max_corridor_scatter_overlap_fraction, abs=1e-12
        )


def test_27_r5_p1_1r3_repro_b_integer_r40_8deg_and_15deg_zero_flips() -> None:
    """AUDIT-V2146R3 P1-1R3 Repro B: integer r=4.0 mm at 8.0 deg & 15.0 deg must stay FAIL with 0/128 flips."""
    src = MetalSourceSpec("M_CYL_40", (0.0, 0.0, 0.0), 4.0, 2.0)
    thr = MetalArtifactThresholds(0.0, 0.0, 0.25, 0, 50.0)

    ax8 = CbctScanAxisSpec((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 8.0)
    tgt8 = ArtifactTargetCorridorSpec("T_CYL_FP8_INT4", "guide_seating_zone", (-20.0, 4.0, 2.05), (20.0, 4.0, 4.5), 0.0)
    for t_norm, cid in ((0.0, "MAR_R5_B8_ROT"), (1000.0, "MAR_R5_B8_SE3")):
        _assert_cyl_tangent_pose_parity(
            src,
            ax8,
            tgt8,
            thr,
            expected_status="FAIL",
            expected_reasons=("CORRIDOR_SCATTER_OVERLAP_EXCEEDED",),
            expected_ov=0.287994054191,
            ov_tol=1e-11,
            seeds=range(1, 129),
            t_norm=t_norm,
            case_id=cid,
        )

    ax15 = CbctScanAxisSpec((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 15.0)
    tgt15 = ArtifactTargetCorridorSpec("T_CYL_FP15", "guide_seating_zone", (-20.0, 4.0, 2.1), (20.0, 4.0, 6.8), 0.0)
    for t_norm, cid in ((0.0, "MAR_R5_B15_ROT"), (1000.0, "MAR_R5_B15_SE3")):
        _assert_cyl_tangent_pose_parity(
            src,
            ax15,
            tgt15,
            thr,
            expected_status="FAIL",
            expected_reasons=("CORRIDOR_SCATTER_OVERLAP_EXCEEDED",),
            expected_ov=0.287090775118,
            ov_tol=1e-11,
            seeds=range(1, 129),
            t_norm=t_norm,
            case_id=cid,
        )


def test_28_r5_p1_1r3_repro_c_horizontal_r40_8deg_pass_and_interior_chord_parity() -> None:
    """AUDIT-V2146R3 P1-1R3 Repro C: horizontal r=4.0 mm at 8.0 deg must stay ov=0.481465 PASS with 0/128 flips."""
    src = MetalSourceSpec("M_CYL_40", (0.0, 0.0, 0.0), 4.0, 2.0)
    ax = CbctScanAxisSpec((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 8.0)
    tgt = ArtifactTargetCorridorSpec("T_CYL_FF8", "guide_seating_zone", (-20.0, 4.0, 3.0), (20.0, 4.0, 3.0), 0.0)
    thr = MetalArtifactThresholds(0.0, 0.0, 0.60, 0, 50.0)

    for t_norm, cid in ((0.0, "MAR_R5_C_ROT"), (1000.0, "MAR_R5_C_SE3")):
        _assert_cyl_tangent_pose_parity(
            src,
            ax,
            tgt,
            thr,
            expected_status="PASS",
            expected_reasons=(),
            expected_ov=0.481464938347,
            ov_tol=1e-11,
            seeds=range(1, 129),
            t_norm=t_norm,
            case_id=cid,
        )

    # Strictly interior core-cylinder chord (rho_0 <= r and rho_1 <= r) still resolves exactly via linear Case A.
    src_in = MetalSourceSpec("M_CYL_23", (0.0, 0.0, 0.0), 2.3, 2.0)
    tgt_in = ArtifactTargetCorridorSpec("T_CYL_IN", "guide_seating_zone", (-1.0, 1.0, -3.0), (1.0, 1.0, 5.0), 0.0)
    _assert_cyl_tangent_pose_parity(
        src_in,
        ax,
        tgt_in,
        thr,
        expected_status="PASS",
        expected_reasons=(),
        expected_ov=0.5,
        ov_tol=1e-11,
        seeds=range(1, 17),
        t_norm=1000.0,
        case_id="MAR_R5_IN",
    )
