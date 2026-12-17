"""V2-151 Comprehensive & Adversarial Test Suite — Planned-vs-Actual 3D Guided Implant
Placement Accuracy Deviation, Vertical Depth Error & Anti-Rotation Clocking-Roll QC.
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

from ivn.frames import assert_rigid  # noqa: E402
import ivn.phi_f06_guard as guard_mod  # noqa: E402
from ivn.placement_deviation_qc import (  # noqa: E402
    ImplantPlacementPairSpec,
    PlacementDeviationQC,
    PlacementDeviationQCError,
    PlacementDeviationThresholds,
    SitePlacementDeviation,
    evaluate_placement_deviation_qc,
)
from ivn.review import Artifact, ReviewGraph, _AuditLogList  # noqa: E402
from ImplantVNLib.logic.placement_deviation_step import (  # noqa: E402
    PlacementDeviationStepError,
    placement_deviation_diagnostics,
)


# ---------------------------------------------------------------------------
# Deterministic kinematics & SE(3) helpers
# ---------------------------------------------------------------------------


def _default_thresholds(**overrides: float) -> PlacementDeviationThresholds:
    base = dict(
        max_coronal_3d_mm=1.0,
        max_coronal_lateral_mm=0.8,
        max_apical_3d_mm=1.5,
        max_apical_lateral_mm=1.2,
        max_shallow_depth_mm=0.8,
        max_overdrill_depth_mm=0.5,
        max_angular_deviation_deg=4.0,
        max_clocking_roll_deg=10.0,
        max_length_discrepancy_mm=0.25,
    )
    base.update(overrides)
    return PlacementDeviationThresholds(**base)


def _indexed_pair() -> ImplantPlacementPairSpec:
    return ImplantPlacementPairSpec(
        "SITE-36", (0, 0, 0), (0, 0, 10), (0, 0, 0), (0, 0, 10), (1, 0, 0), (1, 0, 0), 6
    )


def _disable_core_validators(monkeypatch: pytest.MonkeyPatch) -> None:
    for cls in (PlacementDeviationQC, SitePlacementDeviation, ImplantPlacementPairSpec, PlacementDeviationThresholds):
        monkeypatch.setattr(cls, "validate", lambda self: None)


def _rot_axis_angle(axis: np.ndarray, deg: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    a = a / float(np.linalg.norm(a))
    th = math.radians(deg)
    c, s = math.cos(th), math.sin(th)
    kx, ky, kz = float(a[0]), float(a[1]), float(a[2])
    K = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=np.float64)
    return c * np.eye(3) + s * K + (1.0 - c) * np.outer(a, a)


def _se3_rotation(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))[None, :]
    if np.linalg.det(q) < 0.0:
        q[:, 0] = -q[:, 0]
    return q


def _transform_pair(pair: ImplantPlacementPairSpec, rot: np.ndarray, trans: np.ndarray) -> ImplantPlacementPairSpec:
    transform = np.eye(4)
    transform[:3, :3] = rot
    transform[:3, 3] = trans
    assert_rigid(transform)
    p_cor = tuple((rot @ np.asarray(pair.planned_coronal_lps) + trans).tolist())
    p_ap = tuple((rot @ np.asarray(pair.planned_apical_lps) + trans).tolist())
    a_cor = tuple((rot @ np.asarray(pair.actual_coronal_lps) + trans).tolist())
    a_ap = tuple((rot @ np.asarray(pair.actual_apical_lps) + trans).tolist())
    p_idx = None if pair.planned_index_dir_lps is None else tuple((rot @ np.asarray(pair.planned_index_dir_lps)).tolist())
    a_idx = None if pair.actual_index_dir_lps is None else tuple((rot @ np.asarray(pair.actual_index_dir_lps)).tolist())
    return ImplantPlacementPairSpec(
        site_id=pair.site_id,
        planned_coronal_lps=p_cor,
        planned_apical_lps=p_ap,
        actual_coronal_lps=a_cor,
        actual_apical_lps=a_ap,
        planned_index_dir_lps=p_idx,
        actual_index_dir_lps=a_idx,
        symmetry_fold=pair.symmetry_fold,
    )


# ---------------------------------------------------------------------------
# 1. Analytical Ground-Truth PASS & Every Failure Mode
# ---------------------------------------------------------------------------


def test_exact_zero_and_within_tolerance_multi_site_pass() -> None:
    """Exact-zero and within-tolerance multi-site guided placement passes with exact analytical stats."""
    p_exact = ImplantPlacementPairSpec(
        site_id="SITE-36",
        planned_coronal_lps=(0.0, 0.0, 10.0),
        planned_apical_lps=(0.0, 0.0, 0.0),
        actual_coronal_lps=(0.0, 0.0, 10.0),
        actual_apical_lps=(0.0, 0.0, 0.0),
        planned_index_dir_lps=(1.0, 0.0, 0.0),
        actual_index_dir_lps=(1.0, 0.0, 0.0),
        symmetry_fold=6,
    )
    # 0.3 mm lateral X + 0.4 mm shallow (+Z) => coronal_3d = 0.5 mm, lateral = 0.3 mm, depth = +0.4 mm.
    p_tol = ImplantPlacementPairSpec(
        site_id="SITE-46",
        planned_coronal_lps=(20.0, 0.0, 10.0),
        planned_apical_lps=(20.0, 0.0, 0.0),
        actual_coronal_lps=(20.3, 0.0, 10.4),
        actual_apical_lps=(20.3, 0.0, 0.4),
        planned_index_dir_lps=(1.0, 0.0, 0.0),
        actual_index_dir_lps=(math.cos(math.radians(4.0)), math.sin(math.radians(4.0)), 0.0),
        symmetry_fold=6,
    )
    qc = evaluate_placement_deviation_qc((p_exact, p_tol), thresholds=_default_thresholds(), case_id="DEV-46")
    assert qc.status == "PASS"
    assert qc.passed is True
    assert qc.failure_reasons == ()
    assert qc.n_sites == 2
    assert qc.n_clocking_evaluated_sites == 2
    assert qc.mean_coronal_3d_mm == pytest.approx(0.25, abs=1e-12)
    assert qc.rms_coronal_3d_mm == pytest.approx(math.sqrt(0.5**2 / 2.0), abs=1e-12)
    assert qc.max_coronal_3d_mm == pytest.approx(0.5, abs=1e-12)
    assert qc.max_coronal_lateral_mm == pytest.approx(0.3, abs=1e-12)
    assert qc.mean_signed_depth_error_mm == pytest.approx(0.2, abs=1e-12)
    assert qc.max_shallow_depth_mm == pytest.approx(0.4, abs=1e-12)
    assert qc.max_overdrill_depth_mm == 0.0
    assert qc.max_clocking_roll_deg == pytest.approx(4.0, abs=1e-12)
    assert qc.max_length_discrepancy_mm == pytest.approx(0.0, abs=1e-12)

    diag = placement_deviation_diagnostics(qc, case_tag="DEV-46")
    assert diag["status"] == "PASS"
    assert diag["evidence_tier"] == "ESTIMATED"
    assert diag["review_mode"] == "draft_ai"
    assert diag["requires_doctor_confirmation"] is True
    assert diag["phi_free"] is True
    assert json.loads(json.dumps(diag, allow_nan=False)) == diag


def test_coronal_and_apical_3d_and_lateral_deviation_failures() -> None:
    """Pure lateral shift of 1.6 mm triggers coronal & apical 3D + lateral failures."""
    pair = ImplantPlacementPairSpec(
        site_id="SITE-36",
        planned_coronal_lps=(0.0, 0.0, 10.0),
        planned_apical_lps=(0.0, 0.0, 0.0),
        actual_coronal_lps=(1.6, 0.0, 10.0),
        actual_apical_lps=(1.6, 0.0, 0.0),
    )
    qc = evaluate_placement_deviation_qc((pair,), thresholds=_default_thresholds())
    assert qc.status == "FAIL"
    assert qc.n_clocking_evaluated_sites == 0
    assert qc.max_clocking_roll_deg is None
    assert qc.max_coronal_3d_mm == pytest.approx(1.6, abs=1e-12)
    assert qc.max_coronal_lateral_mm == pytest.approx(1.6, abs=1e-12)
    assert qc.max_apical_3d_mm == pytest.approx(1.6, abs=1e-12)
    assert qc.max_apical_lateral_mm == pytest.approx(1.6, abs=1e-12)
    assert qc.failure_reasons == (
        "CORONAL_3D_DEVIATION_EXCEEDED",
        "CORONAL_LATERAL_DEVIATION_EXCEEDED",
        "APICAL_3D_DEVIATION_EXCEEDED",
        "APICAL_LATERAL_DEVIATION_EXCEEDED",
    )


def test_asymmetric_vertical_depth_shallow_vs_hazardous_overdrill() -> None:
    """Shallow proud seating (+1.2 mm) vs hazardous apical over-drilling (-0.8 mm) distinguished cleanly."""
    thr = _default_thresholds(max_coronal_3d_mm=2.0, max_apical_3d_mm=2.0, max_shallow_depth_mm=1.0, max_overdrill_depth_mm=0.5)

    # Shallow proud (+1.2 mm along -u_plan = +Z) -> VERTICAL_SHALLOW_SEATING_EXCEEDED only.
    p_shallow = ImplantPlacementPairSpec(
        site_id="SITE-SHALLOW",
        planned_coronal_lps=(0.0, 0.0, 10.0),
        planned_apical_lps=(0.0, 0.0, 0.0),
        actual_coronal_lps=(0.0, 0.0, 11.2),
        actual_apical_lps=(0.0, 0.0, 1.2),
    )
    qc_sh = evaluate_placement_deviation_qc((p_shallow,), thresholds=thr)
    assert qc_sh.status == "FAIL"
    assert qc_sh.site_results[0].signed_depth_error_mm == pytest.approx(1.2, abs=1e-12)
    assert qc_sh.max_shallow_depth_mm == pytest.approx(1.2, abs=1e-12)
    assert qc_sh.max_overdrill_depth_mm == 0.0
    assert qc_sh.failure_reasons == ("VERTICAL_SHALLOW_SEATING_EXCEEDED",)

    # Hazardous over-drill (-0.8 mm along -u_plan = -Z) -> VERTICAL_OVERDRILL_DEPTH_EXCEEDED only.
    p_deep = ImplantPlacementPairSpec(
        site_id="SITE-OVERDRILL",
        planned_coronal_lps=(0.0, 0.0, 10.0),
        planned_apical_lps=(0.0, 0.0, 0.0),
        actual_coronal_lps=(0.0, 0.0, 9.2),
        actual_apical_lps=(0.0, 0.0, -0.8),
    )
    qc_od = evaluate_placement_deviation_qc((p_deep,), thresholds=thr)
    assert qc_od.status == "FAIL"
    assert qc_od.site_results[0].signed_depth_error_mm == pytest.approx(-0.8, abs=1e-12)
    assert qc_od.max_shallow_depth_mm == 0.0
    assert qc_od.max_overdrill_depth_mm == pytest.approx(0.8, abs=1e-12)
    assert qc_od.failure_reasons == ("VERTICAL_OVERDRILL_DEPTH_EXCEEDED",)


def test_angular_tilt_and_180_deg_upside_down_flip_fail() -> None:
    """7.5° tilt and exact 180° inverted implant both caught accurately via atan2."""
    th = math.radians(7.5)
    p_tilt = ImplantPlacementPairSpec(
        site_id="SITE-TILT",
        planned_coronal_lps=(0.0, 0.0, 10.0),
        planned_apical_lps=(0.0, 0.0, 0.0),
        actual_coronal_lps=(0.0, 0.0, 10.0),
        actual_apical_lps=(10.0 * math.sin(th), 0.0, 10.0 - 10.0 * math.cos(th)),
    )
    qc_t = evaluate_placement_deviation_qc(
        (p_tilt,), thresholds=_default_thresholds(max_apical_3d_mm=5.0, max_apical_lateral_mm=5.0)
    )
    assert qc_t.status == "FAIL"
    assert qc_t.max_angular_deviation_deg == pytest.approx(7.5, abs=1e-11)
    assert qc_t.failure_reasons == ("ANGULAR_AXIS_DEVIATION_EXCEEDED",)

    # 180-degree flipped implant with index dirs -> angular == 180.0 deg and indeterminate clocking.
    p_flip = ImplantPlacementPairSpec(
        site_id="SITE-FLIP",
        planned_coronal_lps=(0.0, 0.0, 10.0),
        planned_apical_lps=(0.0, 0.0, 0.0),
        actual_coronal_lps=(0.0, 0.0, 0.0),
        actual_apical_lps=(0.0, 0.0, 10.0),
        planned_index_dir_lps=(1.0, 0.0, 0.0),
        actual_index_dir_lps=(math.cos(math.radians(20.0)), math.sin(math.radians(20.0)), 0.0),
        symmetry_fold=6,
    )
    qc_f = evaluate_placement_deviation_qc((p_flip,), thresholds=_default_thresholds())
    assert qc_f.max_angular_deviation_deg == pytest.approx(180.0, abs=1e-11)
    assert qc_f.status == "FAIL"
    assert qc_f.max_clocking_roll_deg is None
    assert "ANGULAR_AXIS_DEVIATION_EXCEEDED" in qc_f.failure_reasons
    assert "INDEX_CLOCKING_ROLL_EXCEEDED" not in qc_f.failure_reasons


def test_periodic_clocking_roll_internal_hex_60_deg_pass_and_25_deg_fail_under_3d_tilt() -> None:
    """Rodrigues parallel transport separates 3-D axis tilt from periodic internal-hex clocking roll."""
    u_plan = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    idx_plan = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    # Apply 3° 3D tilt around diagonal axis (1, 1, 0), then roll around actual axis by phi_roll!
    r_tilt = _rot_axis_angle(np.array([1.0, 1.0, 0.0]), 3.0)
    u_act = r_tilt @ u_plan
    idx_transported = r_tilt @ idx_plan
    p_cor = np.array([0.0, 0.0, 10.0], dtype=np.float64)
    p_ap = p_cor + 10.0 * u_plan
    a_ap = p_cor + 10.0 * u_act

    # 60° roll on 6-fold internal hex => exact 0.0° periodic clocking error -> PASS!
    idx_act_60 = _rot_axis_angle(u_act, 60.0) @ idx_transported
    pair_60 = ImplantPlacementPairSpec(
        site_id="HEX-60",
        planned_coronal_lps=tuple(p_cor.tolist()),
        planned_apical_lps=tuple(p_ap.tolist()),
        actual_coronal_lps=tuple(p_cor.tolist()),
        actual_apical_lps=tuple(a_ap.tolist()),
        planned_index_dir_lps=tuple(idx_plan.tolist()),
        actual_index_dir_lps=tuple(idx_act_60.tolist()),
        symmetry_fold=6,
    )
    qc_60 = evaluate_placement_deviation_qc((pair_60,), thresholds=_default_thresholds())
    assert qc_60.status == "PASS"
    assert qc_60.max_angular_deviation_deg == pytest.approx(3.0, abs=1e-11)
    assert qc_60.max_clocking_roll_deg == pytest.approx(0.0, abs=1e-11)

    # 25° roll (and 35° roll -> 60 - 35 = 25°) on 6-fold internal hex => 25.0° FAIL!
    for roll_deg in (25.0, 35.0, -25.0, 145.0):
        idx_act_r = _rot_axis_angle(u_act, roll_deg) @ idx_transported
        pair_r = ImplantPlacementPairSpec(
            site_id="HEX-25",
            planned_coronal_lps=tuple(p_cor.tolist()),
            planned_apical_lps=tuple(p_ap.tolist()),
            actual_coronal_lps=tuple(p_cor.tolist()),
            actual_apical_lps=tuple(a_ap.tolist()),
            planned_index_dir_lps=tuple(idx_plan.tolist()),
            actual_index_dir_lps=tuple(idx_act_r.tolist()),
            symmetry_fold=6,
        )
        qc_r = evaluate_placement_deviation_qc((pair_r,), thresholds=_default_thresholds())
        assert qc_r.status == "FAIL"
        assert qc_r.max_clocking_roll_deg == pytest.approx(25.0, abs=1e-11)
        assert qc_r.failure_reasons == ("INDEX_CLOCKING_ROLL_EXCEEDED",)

    # Trilobe (fold=3, period=120°): 180° roll => max 60° error; 120° roll => 0° error!
    pair_tri = ImplantPlacementPairSpec(
        site_id="TRI-180",
        planned_coronal_lps=(0, 0, 10),
        planned_apical_lps=(0, 0, 0),
        actual_coronal_lps=(0, 0, 10),
        actual_apical_lps=(0, 0, 0),
        planned_index_dir_lps=(1, 0, 0),
        actual_index_dir_lps=(-1, 0, 0),
        symmetry_fold=3,
    )
    qc_tri = evaluate_placement_deviation_qc((pair_tri,), thresholds=_default_thresholds())
    assert qc_tri.max_clocking_roll_deg == pytest.approx(60.0, abs=1e-11)


def test_wrong_implant_length_seated_triggers_length_discrepancy() -> None:
    """10.0 mm planned vs 11.5 mm seated detects 1.5 mm length discrepancy."""
    pair = ImplantPlacementPairSpec(
        site_id="SITE-LEN",
        planned_coronal_lps=(0.0, 0.0, 10.0),
        planned_apical_lps=(0.0, 0.0, 0.0),
        actual_coronal_lps=(0.0, 0.0, 10.0),
        actual_apical_lps=(0.0, 0.0, -1.5),
    )
    qc = evaluate_placement_deviation_qc(
        (pair,), thresholds=_default_thresholds(max_apical_3d_mm=2.0, max_length_discrepancy_mm=0.25)
    )
    assert qc.status == "FAIL"
    assert qc.site_results[0].planned_length_mm == pytest.approx(10.0, abs=1e-12)
    assert qc.site_results[0].actual_length_mm == pytest.approx(11.5, abs=1e-12)
    assert qc.max_length_discrepancy_mm == pytest.approx(1.5, abs=1e-12)
    assert qc.failure_reasons == ("IMPLANT_LENGTH_DISCREPANCY_EXCEEDED",)


def test_multi_site_cohort_mean_rms_max_and_signed_depth_cancellation() -> None:
    """Verify exact analytical mean, RMS, and max across a 3-site cohort including signed depth balance."""
    p1 = ImplantPlacementPairSpec("S-1", (0, 0, 10), (0, 0, 0), (0, 0, 10.6), (0, 0, 0.6))  # depth +0.6, cor3d 0.6
    p2 = ImplantPlacementPairSpec("S-2", (10, 0, 10), (10, 0, 0), (10, 0, 9.4), (10, 0, -0.6))  # depth -0.6, cor3d 0.6
    p3 = ImplantPlacementPairSpec("S-3", (20, 0, 10), (20, 0, 0), (20.9, 0, 10.0), (20.9, 0, 0.0))  # depth 0.0, cor3d 0.9
    qc = evaluate_placement_deviation_qc(
        (p3, p1, p2),  # intentionally unsorted to verify canonical ordering
        thresholds=_default_thresholds(max_overdrill_depth_mm=1.0, max_coronal_lateral_mm=1.0),
    )
    assert [s.site_id for s in qc.site_results] == ["S-1", "S-2", "S-3"]
    assert qc.mean_signed_depth_error_mm == pytest.approx(0.0, abs=1e-12)
    assert qc.rms_depth_error_mm == pytest.approx(math.sqrt((0.6**2 + 0.6**2) / 3.0), abs=1e-12)
    assert qc.max_shallow_depth_mm == pytest.approx(0.6, abs=1e-12)
    assert qc.max_overdrill_depth_mm == pytest.approx(0.6, abs=1e-12)
    assert qc.mean_coronal_3d_mm == pytest.approx((0.6 + 0.6 + 0.9) / 3.0, abs=1e-12)
    assert qc.rms_coronal_3d_mm == pytest.approx(math.sqrt((0.6**2 + 0.6**2 + 0.9**2) / 3.0), abs=1e-12)
    assert qc.max_coronal_3d_mm == pytest.approx(0.9, abs=1e-12)


# ---------------------------------------------------------------------------
# 2. 16x SE(3) 1000 mm Invariance, Permutation & Exact Boundary Stability
# ---------------------------------------------------------------------------


def test_se3_1000mm_16x_invariance_permutation_and_exact_boundary() -> None:
    """16x SE(3) 1000 mm rigid transforms preserve all metrics & tilted-hex clocking to < 1e-11."""
    r_tilt = _rot_axis_angle(np.array([0.3, -0.7, 0.0]), 3.5)
    u_plan = np.array([0.0, 0.0, -1.0])
    u_act = r_tilt @ u_plan
    idx_plan = np.array([1.0, 0.0, 0.0])
    idx_act = _rot_axis_angle(u_act, 68.0) @ (r_tilt @ idx_plan)  # 68 mod 60 => 8.0 deg

    p1 = ImplantPlacementPairSpec(
        site_id="SITE-44",
        planned_coronal_lps=(10.0, 2.0, 12.0),
        planned_apical_lps=(10.0, 2.0, 2.0),
        actual_coronal_lps=(10.3, 2.4, 12.2),
        actual_apical_lps=tuple((np.array([10.3, 2.4, 12.2]) + 10.0 * u_act).tolist()),
        planned_index_dir_lps=tuple(idx_plan.tolist()),
        actual_index_dir_lps=tuple(idx_act.tolist()),
        symmetry_fold=6,
    )
    p2 = ImplantPlacementPairSpec(
        site_id="SITE-34",
        planned_coronal_lps=(-10.0, -1.0, 12.0),
        planned_apical_lps=(-10.0, -1.0, 2.0),
        actual_coronal_lps=(-10.2, -1.0, 11.7),
        actual_apical_lps=(-10.2, -1.0, 1.7),
        planned_index_dir_lps=(1, 0, 0),
        actual_index_dir_lps=(1, 0, 0),
    )
    thr = _default_thresholds()
    ref = evaluate_placement_deviation_qc((p1, p2), thresholds=thr)
    assert ref.status == "PASS"
    assert ref.max_clocking_roll_deg == pytest.approx(8.0, abs=1e-11)

    # Permutation invariance.
    rev = evaluate_placement_deviation_qc((p2, p1), thresholds=thr)
    assert rev == ref

    # Exact-boundary thresholds under SE(3) 1000 mm stay PASS!
    exact_thr = PlacementDeviationThresholds(
        max_coronal_3d_mm=ref.max_coronal_3d_mm,
        max_coronal_lateral_mm=ref.max_coronal_lateral_mm,
        max_apical_3d_mm=ref.max_apical_3d_mm,
        max_apical_lateral_mm=ref.max_apical_lateral_mm,
        max_shallow_depth_mm=ref.max_shallow_depth_mm,
        max_overdrill_depth_mm=ref.max_overdrill_depth_mm,
        max_angular_deviation_deg=ref.max_angular_deviation_deg,
        max_clocking_roll_deg=float(ref.max_clocking_roll_deg),
        max_length_discrepancy_mm=ref.max_length_discrepancy_mm,
    )

    for seed in range(1, 17):
        rot = _se3_rotation(seed)
        trans = np.random.default_rng(seed + 500).uniform(-1000.0, 1000.0, size=3)
        t_pairs = (_transform_pair(p1, rot, trans), _transform_pair(p2, rot, trans))
        res = evaluate_placement_deviation_qc(t_pairs, thresholds=exact_thr)
        assert res.status == "PASS"
        assert res.mean_coronal_3d_mm == pytest.approx(ref.mean_coronal_3d_mm, abs=1e-11)
        assert res.rms_coronal_3d_mm == pytest.approx(ref.rms_coronal_3d_mm, abs=1e-11)
        assert res.max_apical_3d_mm == pytest.approx(ref.max_apical_3d_mm, abs=1e-11)
        assert res.max_angular_deviation_deg == pytest.approx(ref.max_angular_deviation_deg, abs=1e-11)
        assert res.max_clocking_roll_deg == pytest.approx(ref.max_clocking_roll_deg, abs=1e-11)
        assert res.mean_signed_depth_error_mm == pytest.approx(ref.mean_signed_depth_error_mm, abs=1e-11)

    # Genuine 1e-4 exceedance strictly FAILS!
    strict_fail_thr = replace(exact_thr, max_clocking_roll_deg=float(ref.max_clocking_roll_deg) - 1e-4)
    res_fail = evaluate_placement_deviation_qc((p1, p2), thresholds=strict_fail_thr)
    assert res_fail.status == "FAIL"
    assert res_fail.failure_reasons == ("INDEX_CLOCKING_ROLL_EXCEEDED",)


# ---------------------------------------------------------------------------
# 3. 1e200/1e-320 Norm Safety, Recursive Hardening & Duplicate Rejection
# ---------------------------------------------------------------------------


def test_1e200_1e_320_norm_safety_and_input_hardening() -> None:
    """1e200 and subnormal 1e-320 index dirs normalize cleanly; degenerate endpoints/bools/10**400/NFKC dups rejected."""
    # Scaled-norm safe on 1e200 AND subnormal 1e-320 direction vectors!
    p_extreme_dirs = ImplantPlacementPairSpec(
        site_id="SITE-EXT",
        planned_coronal_lps=(0.0, 0.0, 10.0),
        planned_apical_lps=(0.0, 0.0, 0.0),
        actual_coronal_lps=(0.0, 0.0, 10.0),
        actual_apical_lps=(0.0, 0.0, 0.0),
        planned_index_dir_lps=(1e200, 0.0, 0.0),
        actual_index_dir_lps=(1e-320, 0.0, 0.0),
        symmetry_fold=6,
    )
    assert p_extreme_dirs.planned_index_dir_lps == (1.0, 0.0, 0.0)
    assert p_extreme_dirs.actual_index_dir_lps == (1.0, 0.0, 0.0)
    qc_ext = evaluate_placement_deviation_qc((p_extreme_dirs,), thresholds=_default_thresholds())
    assert qc_ext.status == "PASS"
    assert qc_ext.max_clocking_roll_deg == 0.0

    # Degenerate 1e-320 length & 1e200 coordinates raise PlacementDeviationQCError (NEVER OverflowError / ZeroDivisionError).
    with pytest.raises(PlacementDeviationQCError):
        ImplantPlacementPairSpec("S1", (0, 0, 0), (0, 0, 1e-320), (0, 0, 0), (0, 0, 10))
    with pytest.raises(PlacementDeviationQCError):
        ImplantPlacementPairSpec("S1", (0, 0, 0), (0, 0, 1e200), (0, 0, 0), (0, 0, 10))

    # Zero defaults on PlacementDeviationThresholds.
    with pytest.raises(TypeError):
        PlacementDeviationThresholds()  # type: ignore[call-arg]

    # Recursive bool / UserList / deque / 10**400 / NaN / Inf / EvilFloat / invalid fold / mismatched index dirs.
    for bad_pt in (
        UserList([True, 0.0, 10.0]),
        deque([0.0, np.bool_(False), 10.0]),
        (10**400, 0.0, 10.0),
        (math.nan, 0.0, 10.0),
        (math.inf, 0.0, 10.0),
    ):
        with pytest.raises(PlacementDeviationQCError):
            ImplantPlacementPairSpec("S1", bad_pt, (0, 0, 0), (0, 0, 10), (0, 0, 0))  # type: ignore[arg-type]

    class EvilFloat(float):
        pass

    with pytest.raises(PlacementDeviationQCError):
        PlacementDeviationThresholds(EvilFloat(1.0), 0.8, 1.5, 1.2, 0.8, 0.5, 4.0, 10.0, 0.25)

    for bad_fold in (0, 5, 7, 12, -1, True):
        with pytest.raises(PlacementDeviationQCError):
            ImplantPlacementPairSpec("S1", (0, 0, 10), (0, 0, 0), (0, 0, 10), (0, 0, 0), symmetry_fold=bad_fold)  # type: ignore[arg-type]

    # Single index dir without pair -> error; parallel index dir -> error; empty pairs -> error.
    with pytest.raises(PlacementDeviationQCError):
        ImplantPlacementPairSpec("S1", (0, 0, 10), (0, 0, 0), (0, 0, 10), (0, 0, 0), planned_index_dir_lps=(1, 0, 0))
    with pytest.raises(PlacementDeviationQCError):
        ImplantPlacementPairSpec(
            "S1", (0, 0, 10), (0, 0, 0), (0, 0, 10), (0, 0, 0),
            planned_index_dir_lps=(0, 0, 1), actual_index_dir_lps=(1, 0, 0),
        )
    with pytest.raises(PlacementDeviationQCError):
        evaluate_placement_deviation_qc((), thresholds=_default_thresholds())

    # NFC vs NFD and NFKC duplicate site_id rejection.
    s_nfc = ImplantPlacementPairSpec(unicodedata.normalize("NFC", "Hàm_36"), (0, 0, 10), (0, 0, 0), (0, 0, 10), (0, 0, 0))
    s_nfd = ImplantPlacementPairSpec(unicodedata.normalize("NFD", "Hàm_36"), (10, 0, 10), (10, 0, 0), (10, 0, 10), (10, 0, 0))
    with pytest.raises(PlacementDeviationQCError):
        evaluate_placement_deviation_qc((s_nfc, s_nfd), thresholds=_default_thresholds())

    s_asc = ImplantPlacementPairSpec("SITE1", (0, 0, 10), (0, 0, 0), (0, 0, 10), (0, 0, 0))
    with pytest.raises(PlacementDeviationQCError, match="FORBIDDEN_UNICODE_CATEGORY") as exc:
        replace(s_asc, site_id="SITE\uff11")
    assert "SITE" not in repr(exc.value)
    for collision in ("ＳＩＴＥ1", "SITE¹"):
        s_nfkc = replace(s_asc, site_id=collision)
        with pytest.raises(PlacementDeviationQCError, match="duplicate site_id"):
            evaluate_placement_deviation_qc((s_asc, s_nfkc), thresholds=_default_thresholds())


# ---------------------------------------------------------------------------
# 4. Tamper-Proofing, Monkeypatch Resilience & ReviewGraph Immutability
# ---------------------------------------------------------------------------


def test_tamper_proofing_monkeypatch_evilstr_and_review_graph_immutability(monkeypatch: pytest.MonkeyPatch) -> None:
    """Forged PASS, tampered site metrics vs spec, EvilStr __dict__, @property & monkeypatches all blocked."""
    p_bad = ImplantPlacementPairSpec("SITE-36", (0, 0, 10), (0, 0, 0), (1.8, 0, 10), (1.8, 0, 0))
    qc_fail = evaluate_placement_deviation_qc((p_bad,), thresholds=_default_thresholds())
    assert qc_fail.status == "FAIL"

    # Forged PASS via object.__setattr__.
    forged_pass = replace(qc_fail)
    object.__setattr__(forged_pass, "status", "PASS")
    object.__setattr__(forged_pass, "passed", True)
    object.__setattr__(forged_pass, "failure_reasons", ())
    with pytest.raises(PlacementDeviationQCError):
        PlacementDeviationQC.validate(forged_pass)
    with pytest.raises(PlacementDeviationStepError):
        placement_deviation_diagnostics(forged_pass)

    # Forged site metric altered away from persisted spec (even if status & aggregates were also rewritten!).
    p_ok = _indexed_pair()
    qc_ok = evaluate_placement_deviation_qc((p_ok,), thresholds=_default_thresholds())
    tampered_site = replace(qc_ok.site_results[0])
    object.__setattr__(tampered_site, "coronal_3d_mm", 0.25)
    tampered_qc = replace(qc_ok)
    object.__setattr__(tampered_qc, "site_results", (tampered_site,))
    object.__setattr__(tampered_qc, "mean_coronal_3d_mm", 0.25)
    object.__setattr__(tampered_qc, "rms_coronal_3d_mm", 0.25)
    object.__setattr__(tampered_qc, "max_coronal_3d_mm", 0.25)
    with pytest.raises(PlacementDeviationQCError):
        PlacementDeviationQC.validate(tampered_qc)

    # Monkeypatching ALL .validate() methods, json.dumps, and ivn.phi_f06_guard cannot bypass step wrapper!
    _disable_core_validators(monkeypatch)
    monkeypatch.setattr(json, "dumps", lambda *a, **kw: "{}")
    monkeypatch.setattr(guard_mod, "validate_clean_identifier", lambda v, **kw: v)
    with pytest.raises(PlacementDeviationStepError):
        placement_deviation_diagnostics(forged_pass)
    with pytest.raises(PlacementDeviationStepError):
        placement_deviation_diagnostics(tampered_qc)
    with pytest.raises(PlacementDeviationStepError):
        placement_deviation_diagnostics(qc_ok, case_tag="PatientName:NguyenVanA")

    # EvilStr key in __dict__ and subclass @property shadowing rejected.
    class EvilStr(str):
        pass

    evil_qc = replace(qc_ok)
    raw_d = object.__getattribute__(evil_qc, "__dict__")
    cid_v = raw_d.pop("case_id")
    raw_d[EvilStr("case_id")] = cid_v
    with pytest.raises(PlacementDeviationStepError):
        placement_deviation_diagnostics(evil_qc)

    class SubQC(PlacementDeviationQC):
        @property
        def status(self) -> str:  # type: ignore[override]
            return "PASS"

    sub_inst = object.__new__(SubQC)
    object.__getattribute__(sub_inst, "__dict__").update(object.__getattribute__(qc_ok, "__dict__"))
    with pytest.raises(PlacementDeviationStepError):
        placement_deviation_diagnostics(sub_inst)

    # ReviewGraph immutability & EvilStr __dict__ rejection.
    rg = ReviewGraph()
    rg.add(Artifact("implant_36", "implant"))
    rg_before = ({k: (v.state, v.version) for k, v in rg.a.items()}, deepcopy(rg.log))
    diag = placement_deviation_diagnostics(qc_ok, case_tag="Hàm dưới: răng 46", review_graph=rg)
    assert ({k: (v.state, v.version) for k, v in rg.a.items()}, deepcopy(rg.log)) == rg_before
    assert diag["review_graph"]["attached"] is True
    assert diag["review_graph"]["mutated"] is False
    assert diag["case_tag"] == "Hàm dưới: răng 46"

    rg_evil = ReviewGraph()
    rg_d = object.__getattribute__(rg_evil, "__dict__")
    a_val = rg_d.pop("a")
    rg_d[EvilStr("a")] = a_val
    with pytest.raises(PlacementDeviationStepError):
        placement_deviation_diagnostics(qc_ok, review_graph=rg_evil)


# ---------------------------------------------------------------------------
# 5. Canonical ivn.phi_f06_guard Zero-Echo PHI/DICOM/F06 & Clean Vietnamese
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("bad_id", "secret"),
    [
        ("DICOM (0x0010,0x0020)=TEST", "TEST"),
        ("0X0010|0020=TEST", "TEST"),
        ("0010_0X0020=TEST", "TEST"),
        ("0x00100x0020=TEST", "TEST"),
        ("0x00100020=TEST", "TEST"),
        ("0-x0010 : 0-x0020=TEST", "TEST"),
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
def test_phi_dicom_f06_zero_echo_rejection(bad_id: str, secret: str) -> None:
    """All PHI/DICOM/F06/homoglyph payloads rejected with ZERO echo across site_id, case_id, and case_tag."""
    with pytest.raises(PlacementDeviationQCError) as e_site:
        ImplantPlacementPairSpec(bad_id, (0, 0, 10), (0, 0, 0), (0, 0, 10), (0, 0, 0))
    p_ok = _indexed_pair()
    with pytest.raises(PlacementDeviationQCError) as e_case:
        evaluate_placement_deviation_qc((p_ok,), thresholds=_default_thresholds(), case_id=bad_id)
    qc_ok = evaluate_placement_deviation_qc((p_ok,), thresholds=_default_thresholds())
    with pytest.raises(PlacementDeviationStepError) as e_step:
        placement_deviation_diagnostics(qc_ok, case_tag=bad_id)

    for exc_info in (e_site, e_case, e_step):
        msg = str(exc_info.value)
        rep = repr(exc_info.value)
        assert bad_id not in msg and bad_id not in rep
        assert secret not in msg and secret not in rep


def test_clean_vietnamese_and_dental_labels_pass() -> None:
    """Clean Vietnamese ('Hàm dưới: răng 46', 'huấn_luyện_mô_hình') and technical IDs PASS."""
    for clean_id in ("Hàm dưới: răng 46", "huấn_luyện_mô_hình", "DEV-46", "IMP-46", "QUAD_1", "thu_nghiem_1"):
        p = replace(_indexed_pair(), site_id=clean_id)
        qc = evaluate_placement_deviation_qc((p,), thresholds=_default_thresholds(), case_id=clean_id)
        assert qc.status == "PASS"
        diag = placement_deviation_diagnostics(qc, case_tag=clean_id)
        assert diag["status"] == "PASS"
        assert diag["case_tag"] == clean_id


# ---------------------------------------------------------------------------
# 6. Real-Case Smoke on real_lower & real_upper via get_real_bundle()
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case_key", ["real_lower", "real_upper"])
def test_real_lower_and_real_upper_placement_deviation_smoke(case_key: str) -> None:
    """Run planned-vs-actual placement deviation & 6-fold hex clocking QC in real_lower & real_upper CBCT_LPS frames."""
    from ImplantVNLib.logic.implant_edit import estimated_view_pose
    from ImplantVNLib.logic.real_sample import get_real_bundle

    bundle = get_real_bundle(case_key)
    pose = estimated_view_pose(bundle)
    p_cor = np.asarray(pose.platform_lps, dtype=np.float64)
    u_plan = np.asarray(pose.axis_lps, dtype=np.float64)
    u_plan = u_plan / float(np.linalg.norm(u_plan))
    length_mm = float(pose.length_mm)
    p_ap = p_cor + length_mm * u_plan

    # Build deterministic orthogonal index direction in the real case's LPS frame.
    idx_min = int(np.argmin(np.abs(u_plan)))
    ref = np.zeros(3, dtype=np.float64)
    ref[idx_min] = 1.0
    idx_plan = ref - float(np.dot(ref, u_plan)) * u_plan
    idx_plan = idx_plan / float(np.linalg.norm(idx_plan))
    perp2 = np.cross(u_plan, idx_plan)

    # Simulate realistic guided placement: 0.3 mm lateral + 0.2 mm shallow + 2.0 deg tilt + 65 deg hex roll (5 deg effective).
    r_tilt = _rot_axis_angle(perp2, 2.0)
    u_act = r_tilt @ u_plan
    a_cor = p_cor + 0.3 * idx_plan - 0.2 * u_plan
    a_ap = a_cor + length_mm * u_act
    idx_act = _rot_axis_angle(u_act, 65.0) @ (r_tilt @ idx_plan)

    pair = ImplantPlacementPairSpec(
        site_id=f"SITE-{case_key.upper()}",
        planned_coronal_lps=tuple(p_cor.tolist()),
        planned_apical_lps=tuple(p_ap.tolist()),
        actual_coronal_lps=tuple(a_cor.tolist()),
        actual_apical_lps=tuple(a_ap.tolist()),
        planned_index_dir_lps=tuple(idx_plan.tolist()),
        actual_index_dir_lps=tuple(idx_act.tolist()),
        symmetry_fold=6,
    )
    rg = ReviewGraph()
    rg.add(Artifact(f"implant_{case_key}", "implant"))
    rg_before = ({k: (v.state, v.version) for k, v in rg.a.items()}, deepcopy(rg.log))

    qc = evaluate_placement_deviation_qc((pair,), thresholds=_default_thresholds(), case_id=f"DEV-{case_key.upper()}")
    assert qc.status == "PASS"
    assert qc.max_coronal_lateral_mm == pytest.approx(0.3, abs=1e-11)
    assert qc.max_shallow_depth_mm == pytest.approx(0.2, abs=1e-11)
    assert qc.max_angular_deviation_deg == pytest.approx(2.0, abs=1e-11)
    assert qc.max_clocking_roll_deg == pytest.approx(5.0, abs=1e-11)

    diag = placement_deviation_diagnostics(qc, case_tag=f"TAG-{case_key.upper()}", review_graph=rg)
    assert ({k: (v.state, v.version) for k, v in rg.a.items()}, deepcopy(rg.log)) == rg_before
    assert diag["status"] == "PASS"
    assert diag["phi_free"] is True
    assert json.loads(json.dumps(diag, allow_nan=False)) == diag


@pytest.mark.parametrize("h", [0.0, 1e-6, 1e-5, 1.00005e-5])
@pytest.mark.parametrize("moved", [False, True])
def test_near_antiparallel_shortest_rotation(h, moved, monkeypatch):
    pair = replace(_indexed_pair(), actual_apical_lps=(h, h, -10))
    if moved:
        pair = _transform_pair(pair, _rot_axis_angle(np.array([1, 0, 0]), 7), np.array([1000, 0, 0]))
    limits = PlacementDeviationThresholds(30, 30, 30, 30, 30, 30, 180, 5, 30)
    qc = evaluate_placement_deviation_qc([pair], thresholds=limits)
    _disable_core_validators(monkeypatch)
    diag = placement_deviation_diagnostics(qc)
    assert diag["passed"] is qc.passed is False
    assert diag["failure_reasons"] == list(qc.failure_reasons)
    if h == 0:
        assert diag["status"] == qc.status == "UNKNOWN"
        assert qc.failure_reasons == ("CLOCKING_TRANSPORT_AMBIGUOUS",)
        assert diag["sites"][0]["clocking_roll_deg"] is qc.max_clocking_roll_deg is None
        assert diag["n_clocking_evaluated_sites"] == qc.n_clocking_evaluated_sites == 0
    else:
        length = math.sqrt(100 + 2 * h**2)
        cosine = h**2 / (length * (length + 10) * math.sqrt(1 - (h / length)**2))
        expected = math.degrees(math.acos(cosine)) - 60
        # The translated x coordinate loses a few digits of the small h offset.
        tol = 1e-5 if moved else 1e-11
        assert diag["status"] == qc.status == "FAIL"
        assert qc.failure_reasons == ("INDEX_CLOCKING_ROLL_EXCEEDED",)
        assert qc.max_clocking_roll_deg == pytest.approx(expected, abs=tol)
        assert diag["sites"][0]["clocking_roll_deg"] == pytest.approx(expected, abs=tol)


@pytest.mark.parametrize("fold", [1, 6])
@pytest.mark.parametrize("mixed", [False, True])
def test_incomplete_clocking_cannot_pass(fold, mixed, monkeypatch):
    measured = _indexed_pair()
    missing = replace(measured, site_id="S", symmetry_fold=fold, planned_index_dir_lps=None, actual_index_dir_lps=None)
    qc = evaluate_placement_deviation_qc([missing, measured] if mixed else [missing], thresholds=_default_thresholds())
    assert qc.n_clocking_evaluated_sites == int(mixed)
    assert qc.max_clocking_roll_deg == (0.0 if mixed else None)
    assert qc.status == "UNKNOWN" and qc.passed is False
    assert qc.failure_reasons == ("CLOCKING_INDEX_MISSING",)
    _disable_core_validators(monkeypatch)
    diag = placement_deviation_diagnostics(qc)
    assert diag["status"] == "UNKNOWN" and diag["passed"] is False
    assert diag["failure_reasons"] == ["CLOCKING_INDEX_MISSING"]
    vars(qc).update(status="PASS", passed=True, failure_reasons=())
    with pytest.raises(PlacementDeviationStepError):
        placement_deviation_diagnostics(qc)


def test_hard_failure_precedes_incomplete_clocking():
    missing = replace(_indexed_pair(), site_id="S", planned_index_dir_lps=None, actual_index_dir_lps=None)
    flipped = replace(_indexed_pair(), actual_apical_lps=(0, 0, -10))
    limits = _default_thresholds(max_angular_deviation_deg=180, max_apical_3d_mm=30)
    unknown = evaluate_placement_deviation_qc([missing, flipped], thresholds=limits)
    assert unknown.failure_reasons == ("CLOCKING_INDEX_MISSING", "CLOCKING_TRANSPORT_AMBIGUOUS")
    assert placement_deviation_diagnostics(unknown)["status"] == unknown.status == "UNKNOWN"
    failed = evaluate_placement_deviation_qc([missing, flipped], thresholds=replace(limits, max_angular_deviation_deg=4))
    assert failed.failure_reasons == ("ANGULAR_AXIS_DEVIATION_EXCEEDED",)
    assert placement_deviation_diagnostics(failed)["status"] == failed.status == "FAIL"


def test_recompute_cutoff_from_geometry(monkeypatch):
    x = 1.0000000015
    pair = replace(_indexed_pair(), actual_coronal_lps=(x, 0, 0), actual_apical_lps=(x, 0, 10))
    qc = evaluate_placement_deviation_qc([pair], thresholds=_default_thresholds(max_coronal_lateral_mm=2))
    assert qc.failure_reasons == ("CORONAL_3D_DEVIATION_EXCEEDED",)
    vars(qc.site_results[0])["coronal_3d_mm"] = 1.0000000008
    vars(qc).update(status="PASS", passed=True, failure_reasons=())
    with pytest.raises(PlacementDeviationQCError):
        qc.validate()
    _disable_core_validators(monkeypatch)
    with pytest.raises(PlacementDeviationStepError):
        placement_deviation_diagnostics(qc)


@pytest.mark.parametrize("dtype", ["datetime64[ns]", "timedelta64[ns]", "bool", "object", "complex128", "U", "S"])
def test_reject_nonnumeric_arrays_before_unboxing(dtype, monkeypatch):
    pair = _indexed_pair()
    value = np.array(6, dtype=dtype)
    with pytest.raises(PlacementDeviationQCError):
        replace(_default_thresholds(), max_clocking_roll_deg=np.array(30, dtype=dtype))
    with pytest.raises(PlacementDeviationQCError):
        replace(pair, symmetry_fold=value)
    with pytest.raises(PlacementDeviationQCError):
        replace(pair, actual_apical_lps=(0, 0, value))
    with pytest.raises(PlacementDeviationQCError):
        replace(pair, actual_index_dir_lps=np.array([1, 0, 0], dtype=dtype))
    qc = evaluate_placement_deviation_qc([pair], thresholds=_default_thresholds())
    _disable_core_validators(monkeypatch)
    for target, name, bad in (
        (qc.thresholds, "max_clocking_roll_deg", np.array(10, dtype=dtype)),
        (pair, "symmetry_fold", value),
        (pair, "actual_apical_lps", (0.0, 0.0, np.array(10, dtype=dtype))),
    ):
        with monkeypatch.context() as patch:
            patch.setitem(vars(target), name, bad)
            with pytest.raises(PlacementDeviationStepError):
                placement_deviation_diagnostics(qc)


def test_only_plain_vector_containers_and_zero_echo_extraction():
    class Broken:
        def __iter__(self):
            raise ValueError("PatientID:TEST")

    pair = _indexed_pair()
    for bad in (UserList([1, 0, 0]), deque([1, 0, 0]), Broken(), iter([1, 0, 0])):
        for field in ("actual_coronal_lps", "planned_index_dir_lps"):
            with pytest.raises(PlacementDeviationQCError) as exc:
                replace(pair, **{field: bad})
            assert "TEST" not in repr(exc.value)
    with pytest.raises(PlacementDeviationQCError) as exc:
        evaluate_placement_deviation_qc(Broken(), thresholds=_default_thresholds())
    assert "TEST" not in repr(exc.value) and exc.value.__suppress_context__
    assert replace(pair, actual_apical_lps=np.array([0, 0, 10]), symmetry_fold=np.array(6),
                   planned_index_dir_lps=[np.array(1.0), 0, 0]) == pair


def test_active_graph_schema_owner_and_descriptor_identity(monkeypatch):
    class EvilStr(str):
        pass

    class SubGraph(ReviewGraph):
        pass

    qc = evaluate_placement_deviation_qc([_indexed_pair()], thresholds=_default_thresholds())
    graph = ReviewGraph()
    log = graph.log
    events = graph._events
    assert placement_deviation_diagnostics(qc, review_graph=graph)["review_graph"]["attached"]
    assert graph.log is log and graph._events is events and not log and not events
    legacy = ReviewGraph()
    legacy.__dict__ = {"a": {}, "log": []}
    for bad in (legacy, SubGraph()):
        with pytest.raises(PlacementDeviationStepError):
            placement_deviation_diagnostics(qc, review_graph=bad)
    for key, value in (
        ("log", []), ("_events", ()), ("_events", [{EvilStr("op"): "x"}]),
        ("_log_entries", []), ("_log_entries", ReviewGraph().log),
        ("a", {EvilStr("implant"): Artifact("implant", "implant")}),
    ):
        with monkeypatch.context() as patch:
            patch.setitem(vars(graph), key, value)
            with pytest.raises(PlacementDeviationStepError):
                placement_deviation_diagnostics(qc, review_graph=graph)

    forged_owner = ReviewGraph()
    forged_owner.log.__dict__ = {EvilStr("_owner"): forged_owner}
    with pytest.raises(PlacementDeviationStepError):
        placement_deviation_diagnostics(qc, review_graph=forged_owner)

    def forbidden_getter(self):
        raise AssertionError("substituted property was called")

    for descriptor in (None, property(forbidden_getter)):
        with monkeypatch.context() as patch:
            if descriptor is None:
                patch.delattr(ReviewGraph, "log")
            else:
                patch.setattr(ReviewGraph, "log", descriptor)
            with pytest.raises(PlacementDeviationStepError):
                placement_deviation_diagnostics(qc, review_graph=graph)


@pytest.fixture
def graph_qc():
    return evaluate_placement_deviation_qc([_indexed_pair()], thresholds=_default_thresholds())


def _two_event_graph():
    graph = ReviewGraph()
    for key in ("implant_36", "implant_37"):
        graph.add(Artifact(key, "implant"))
    assert len(graph._events) == len(graph.log) == 2
    return graph


def test_graph_diagnostics_preserve_none_fresh_and_populated(graph_qc):
    assert placement_deviation_diagnostics(graph_qc, review_graph=None)["review_graph"] == {
        "attached": False, "mutated": False,
    }
    for graph, count in ((ReviewGraph(), 0), (_two_event_graph(), 2)):
        log, events = graph.log, graph._events
        before = deepcopy(vars(graph))
        info = placement_deviation_diagnostics(graph_qc, review_graph=graph)["review_graph"]
        assert info == {
            "attached": True, "mutated": False, "n_artifacts": count, "n_log_entries": count,
        }
        assert vars(graph) == before
        assert graph.log is log and graph._events is events and log._owner is graph


def test_foreign_log_cannot_forge_owner_property(graph_qc, monkeypatch):
    graph, foreign = ReviewGraph(), ReviewGraph()
    graph.__dict__["_log_entries"] = foreign.__dict__["_log_entries"]
    monkeypatch.setattr(_AuditLogList, "_owner", property(lambda self: graph), raising=False)
    with pytest.raises(PlacementDeviationStepError, match="review_graph"):
        placement_deviation_diagnostics(graph_qc, review_graph=graph)
    assert object.__getattribute__(graph.log, "__dict__")["_owner"] is foreign


def test_owner_property_cannot_clear_events(graph_qc, monkeypatch):
    graph = _two_event_graph()
    before = deepcopy(graph._events)

    def clear_events(self):
        graph.__dict__["_events"].clear()
        return graph

    monkeypatch.setattr(_AuditLogList, "_owner", property(clear_events), raising=False)
    with pytest.raises(PlacementDeviationStepError, match="review_graph"):
        placement_deviation_diagnostics(graph_qc, review_graph=graph)
    assert graph._events == before


def test_missing_log_owner_cannot_fall_back_to_class(graph_qc, monkeypatch):
    graph = ReviewGraph()
    del object.__getattribute__(graph.log, "__dict__")["_owner"]
    monkeypatch.setattr(_AuditLogList, "_owner", graph, raising=False)
    with pytest.raises(PlacementDeviationStepError, match="review_graph"):
        placement_deviation_diagnostics(graph_qc, review_graph=graph)


def test_log_iterator_cannot_hide_corrupt_record(graph_qc, monkeypatch):
    graph = ReviewGraph()
    list.append(graph.log, "CORRUPT_NON_DICT")
    monkeypatch.setattr(_AuditLogList, "__iter__", lambda self: iter([]))
    with pytest.raises(PlacementDeviationStepError, match="review_graph"):
        placement_deviation_diagnostics(graph_qc, review_graph=graph)


@pytest.mark.parametrize("field", [
    "a", "_events", "_log_entries", "_artifact_specs", "_chain_bindings",
    "_retired_decision_seals", "_version_bump_ns", "_graph_nonce",
])
def test_graph_class_cannot_shadow_storage(graph_qc, monkeypatch, field):
    graph = ReviewGraph()
    monkeypatch.setattr(ReviewGraph, field, property(lambda self: []), raising=False)
    with pytest.raises(PlacementDeviationStepError, match="review_graph"):
        placement_deviation_diagnostics(graph_qc, review_graph=graph)


@pytest.mark.parametrize("cls, name", [
    (ReviewGraph, "__getattribute__"), (_AuditLogList, "__getattribute__"),
    (_AuditLogList, "__len__"), (_AuditLogList, "__iter__"),
])
def test_graph_hooks_rejected_without_dispatch(graph_qc, monkeypatch, cls, name):
    graph = ReviewGraph()

    def forbidden(*args):
        raise AssertionError("unexpected call to substituted hook")

    monkeypatch.setattr(cls, name, forbidden)
    with pytest.raises(PlacementDeviationStepError, match="review_graph"):
        placement_deviation_diagnostics(graph_qc, review_graph=graph)


def test_audit_log_rejects_extra_instance_state(graph_qc):
    graph = ReviewGraph()
    graph.log.__dict__["extra"] = None
    with pytest.raises(PlacementDeviationStepError, match="review_graph"):
        placement_deviation_diagnostics(graph_qc, review_graph=graph)


def test_diagnostics_reject_forged_hex_tags_without_core_validators(monkeypatch):
    pair = _indexed_pair()
    qc = evaluate_placement_deviation_qc([pair], thresholds=_default_thresholds())
    _disable_core_validators(monkeypatch)
    for field in ("site_id", "case_id"):
        with monkeypatch.context() as patch:
            for obj in ((pair, qc.site_results[0]) if field == "site_id" else (qc,)):
                patch.setitem(vars(obj), field, "(0x0010,0x0020)=TEST")
            with pytest.raises(PlacementDeviationStepError) as exc:
                placement_deviation_diagnostics(qc)
            assert "TEST" not in repr(exc.value)
