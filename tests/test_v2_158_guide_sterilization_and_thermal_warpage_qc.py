"""V2-158 (BSP-M6-13): Tests for Surgical Guide Sterilization Thermal-Warpage,
Autoclave vs Cold-Disinfection Resin Compatibility & Dimensional Tolerance Budget QC.
"""
from __future__ import annotations

from collections import UserList, deque
import copy
import dataclasses
import itertools
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple
import unicodedata

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SLICER_ROOT = REPO_ROOT / "slicer" / "ImplantVN"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SLICER_ROOT) not in sys.path:
    sys.path.insert(0, str(SLICER_ROOT))

from ivn import frames
import ivn.guide_sterilization_qc as sterilization
import ivn.phi_f06_guard as pfg
from ivn.guide_sterilization_qc import (
    GUIDE_STERILIZATION_FAILURE_REASONS,
    GUIDE_STERILIZATION_FAILURE_REASON_SET,
    STERILIZATION_METHODS,
    GuideResinThermalProfileSpec,
    GuideSterilizationGeometrySpec,
    GuideSterilizationQC,
    GuideSterilizationQCError,
    GuideSterilizationThresholds,
    SterilizationCycleSpec,
    evaluate_guide_sterilization_qc,
)
from ivn.phi_f06_guard import DICOM_FORBIDDEN_IDENTIFIER_TAGS
from ivn.review import Artifact, ReviewGraph
from ImplantVNLib.logic.guide_sterilization_step import (
    GuideSterilizationStepError,
    guide_sterilization_diagnostics,
)


class _EvilInt(int):
    pass


class _EvilFloat(float):
    pass


class _EvilStr(str):
    def __new__(cls, raw: str, alt: str = "") -> "_EvilStr":
        obj = super().__new__(cls, raw)
        obj._alt = alt or raw
        return obj

    def __str__(self) -> str:
        return self._alt


def _random_so3(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(3, 3))
    q, r = np.linalg.qr(a)
    d = np.sign(np.diag(r))
    d[d == 0.0] = 1.0
    q = q @ np.diag(d)
    if np.linalg.det(q) < 0.0:
        q[:, 0] = -q[:, 0]
    return q


def _snapshot_review_graph(g: ReviewGraph) -> Tuple[Dict[str, Tuple[str, int, str]], List[Dict[str, Any]]]:
    arts = {k: (v.state, v.version, v.kind) for k, v in g.a.items()}
    return arts, copy.deepcopy(g.log)


def _autoclave_resin(**overrides: Any) -> GuideResinThermalProfileSpec:
    kw: Dict[str, Any] = dict(
        resin_code="SG-AUTO-HT",
        allowed_methods=("steam_121c", "steam_134c", "cold_chemical", "h2o2_plasma"),
        max_certified_temp_c=134.0,
        max_certified_exposure_min=20.0,
        max_certified_cycles=3,
        linear_thermal_warpage_pct_xy=0.15,
        linear_thermal_warpage_pct_z=0.30,
        min_autoclave_wall_mm=2.0,
    )
    kw.update(overrides)
    return GuideResinThermalProfileSpec(**kw)


def _cold_resin(**overrides: Any) -> GuideResinThermalProfileSpec:
    kw: Dict[str, Any] = dict(
        resin_code="SG-COLD-LT",
        allowed_methods=("cold_chemical", "h2o2_plasma"),
        max_certified_temp_c=55.0,
        max_certified_exposure_min=45.0,
        max_certified_cycles=1,
        linear_thermal_warpage_pct_xy=0.08,
        linear_thermal_warpage_pct_z=0.12,
        min_autoclave_wall_mm=1.8,
    )
    kw.update(overrides)
    return GuideResinThermalProfileSpec(**kw)


def _default_cycle(**overrides: Any) -> SterilizationCycleSpec:
    kw: Dict[str, Any] = dict(
        cycle_id="CYC-121-01",
        method="steam_121c",
        peak_temp_c=121.0,
        exposure_min=15.0,
        planned_cycles=1,
    )
    kw.update(overrides)
    return SterilizationCycleSpec(**kw)


def _default_geom(**overrides: Any) -> GuideSterilizationGeometrySpec:
    kw: Dict[str, Any] = dict(
        site_id="IMP-46",
        sleeve_points_lps=(
            (-20.0, 0.0, 0.0),
            (20.0, 0.0, 0.0),
            (0.0, 18.0, 6.0),
        ),
        build_up_axis_lps=(0.0, 0.0, 1.0),
        nominal_sleeve_bore_diameter_mm=5.0,
        nominal_intaglio_offset_mm=0.15,
        min_guide_wall_thickness_mm=2.6,
    )
    kw.update(overrides)
    return GuideSterilizationGeometrySpec(**kw)


def _default_thr(**overrides: Any) -> GuideSterilizationThresholds:
    kw: Dict[str, Any] = dict(
        max_arch_span_drift_mm=0.10,
        max_sleeve_bore_drift_mm=0.025,
        min_residual_intaglio_clearance_mm=0.05,
        max_residual_intaglio_clearance_mm=0.25,
        min_wall_safety_margin_mm=0.5,
    )
    kw.update(overrides)
    return GuideSterilizationThresholds(**kw)


# ---------------------------------------------------------------------------
# Section A: Analytical Sterilization Compatibility & Thermal-Warpage Budgets
# ---------------------------------------------------------------------------

def test_01_autoclavable_121c_and_cold_chemical_25c_pass() -> None:
    # 1. Autoclavable resin at 121°C / 15 min / 1 cycle -> exact analytical metrics PASS!
    resin = _autoclave_resin()
    cycle = _default_cycle()
    geom = _default_geom()
    thr = _default_thr()
    qc = evaluate_guide_sterilization_qc(resin, cycle, geom, thresholds=thr)

    # Pair (0,1): d_xy=40, d_z=0 -> drift = 40 * 0.0015 = 0.060 mm
    # Pair (0,2): d_xy=hypot(20,18)=sqrt(724), d_z=6 -> drift = hypot(sqrt(724)*0.0015, 6*0.003)
    exp_d01 = 40.0 * 0.0015
    exp_d02 = math.hypot(math.hypot(20.0, 18.0) * 0.0015, 6.0 * 0.003)
    exp_drift = max(exp_d01, exp_d02)
    exp_bore = 5.0 * 0.003

    assert qc.status == "PASS" and qc.passed is True
    assert qc.failure_reasons == ()
    assert qc.n_sleeves == 3
    assert qc.max_arch_span_mm == pytest.approx(40.0, abs=1e-12)
    assert qc.max_arch_span_drift_mm == pytest.approx(exp_drift, abs=1e-12)
    assert qc.sleeve_bore_drift_mm == pytest.approx(exp_bore, abs=1e-12)
    assert qc.residual_intaglio_clearance_min_mm == pytest.approx(0.15 - exp_drift, abs=1e-12)
    assert qc.residual_intaglio_clearance_max_mm == pytest.approx(0.15 + exp_drift, abs=1e-12)
    assert qc.required_min_wall_mm == pytest.approx(2.5, abs=1e-12)
    assert qc.evidence_tier == "ESTIMATED"
    assert qc.review_mode == "draft_ai"
    assert qc.requires_doctor_confirmation is True

    # 2. Cold-chemical heat-sensitive resin at 25°C / 30 min / 1 cycle -> PASS!
    qc_cold = evaluate_guide_sterilization_qc(
        _cold_resin(),
        SterilizationCycleSpec("CYC-COLD-25", "cold_chemical", 25.0, 30.0, 1),
        _default_geom(site_id="IMP-36", min_guide_wall_thickness_mm=2.3),
        thresholds=_default_thr(min_wall_safety_margin_mm=0.5),
    )
    assert qc_cold.status == "PASS" and qc_cold.passed is True
    assert qc_cold.max_arch_span_drift_mm == pytest.approx(40.0 * 0.0008, abs=1e-12)
    assert qc_cold.sleeve_bore_drift_mm == pytest.approx(5.0 * 0.0012, abs=1e-12)

    # 3. Single-sleeve guide -> arch span & arch drift are exact 0.0, bore drift still checked!
    qc_single = evaluate_guide_sterilization_qc(
        resin,
        cycle,
        _default_geom(site_id="IMP-11", sleeve_points_lps=((12.5, -4.0, 3.0),)),
        thresholds=thr,
    )
    assert qc_single.status == "PASS" and qc_single.n_sleeves == 1
    assert qc_single.max_arch_span_mm == 0.0
    assert qc_single.max_arch_span_drift_mm == 0.0
    assert qc_single.residual_intaglio_clearance_min_mm == pytest.approx(0.15, abs=1e-12)
    assert qc_single.residual_intaglio_clearance_max_mm == pytest.approx(0.15, abs=1e-12)


def test_02_non_autoclavable_resin_autoclaved_at_134c_fails() -> None:
    # Catastrophic clinical hazard: cold-chemical resin subjected to steam_134c at 134°C!
    qc = evaluate_guide_sterilization_qc(
        _cold_resin(max_certified_temp_c=55.0, max_certified_exposure_min=45.0, max_certified_cycles=1),
        SterilizationCycleSpec("CYC-STEAM-134", "steam_134c", 134.0, 18.0, 1),
        _default_geom(),
        thresholds=_default_thr(),
    )
    assert qc.status == "FAIL" and qc.passed is False
    assert qc.failure_reasons == (
        "STERILIZATION_METHOD_INCOMPATIBLE",
        "STERILIZATION_TEMP_EXCEEDED",
    )


def test_03_exposure_cycles_and_thin_wall_buckling_failures() -> None:
    resin = _autoclave_resin(max_certified_exposure_min=20.0, max_certified_cycles=2, min_autoclave_wall_mm=2.2)
    cycle = _default_cycle(exposure_min=30.0, planned_cycles=3)
    geom = _default_geom(min_guide_wall_thickness_mm=2.4)  # required = 2.2 + 0.5 = 2.7 > 2.4
    # Generous warpage thresholds isolate exposure, cycles, and wall thickness cleanly!
    thr = _default_thr(
        max_arch_span_drift_mm=1.0,
        max_sleeve_bore_drift_mm=1.0,
        min_residual_intaglio_clearance_mm=-1.0,
        max_residual_intaglio_clearance_mm=2.0,
        min_wall_safety_margin_mm=0.5,
    )
    qc = evaluate_guide_sterilization_qc(resin, cycle, geom, thresholds=thr)
    assert qc.status == "FAIL" and qc.passed is False
    assert qc.required_min_wall_mm == pytest.approx(2.7, abs=1e-12)
    assert qc.failure_reasons == (
        "STERILIZATION_EXPOSURE_EXCEEDED",
        "STERILIZATION_CYCLES_EXCEEDED",
        "GUIDE_WALL_TOO_THIN_FOR_STERILIZATION",
    )


def test_04_full_arch_anisotropic_warpage_bore_and_intaglio_clearance_failures() -> None:
    # Full-arch bilateral 54 mm XY span + 10 mm Z span under anisotropic warpage (0.20% XY, 0.60% Z) x 2 cycles:
    # Pair ((-27,0,0), (27,0,10)): d_xy=54, d_z=10 -> drift = hypot(54*0.004, 10*0.012) = hypot(0.216, 0.120) = 0.247095...
    # Bore drift = 5.0 * 0.012 = 0.060 mm > 0.040 mm!
    # Residual clearance = [0.15 - 0.2471, 0.15 + 0.2471] = [-0.0971, 0.3971] violates [0.02, 0.28]!
    resin = _autoclave_resin(
        max_certified_cycles=5,
        linear_thermal_warpage_pct_xy=0.20,
        linear_thermal_warpage_pct_z=0.60,
    )
    cycle = _default_cycle(planned_cycles=2)
    geom = _default_geom(
        sleeve_points_lps=((-27.0, 0.0, 0.0), (27.0, 0.0, 10.0), (0.0, 22.0, 4.0)),
        nominal_sleeve_bore_diameter_mm=5.0,
        nominal_intaglio_offset_mm=0.15,
        min_guide_wall_thickness_mm=3.0,
    )
    thr = _default_thr(
        max_arch_span_drift_mm=0.18,
        max_sleeve_bore_drift_mm=0.04,
        min_residual_intaglio_clearance_mm=0.02,
        max_residual_intaglio_clearance_mm=0.28,
        min_wall_safety_margin_mm=0.5,
    )
    qc = evaluate_guide_sterilization_qc(resin, cycle, geom, thresholds=thr)
    exp_drift = math.hypot(54.0 * 0.004, 10.0 * 0.012)
    assert qc.status == "FAIL" and qc.passed is False
    assert qc.max_arch_span_drift_mm == pytest.approx(exp_drift, abs=1e-12)
    assert qc.sleeve_bore_drift_mm == pytest.approx(0.060, abs=1e-12)
    assert qc.residual_intaglio_clearance_min_mm == pytest.approx(0.15 - exp_drift, abs=1e-12)
    assert qc.residual_intaglio_clearance_max_mm == pytest.approx(0.15 + exp_drift, abs=1e-12)
    assert qc.failure_reasons == (
        "ARCH_SPAN_WARPAGE_EXCEEDED",
        "SLEEVE_BORE_WARPAGE_EXCEEDED",
        "INTAGLIO_CLEARANCE_BUDGET_VIOLATION",
    )


# ---------------------------------------------------------------------------
# Section B: 16x SE(3) 1000 mm Invariance, Permutation Invariance & ULP Bounds
# ---------------------------------------------------------------------------

def test_05_16x_se3_1000mm_permutation_and_axis_sign_invariance() -> None:
    resin = _autoclave_resin(linear_thermal_warpage_pct_xy=0.18, linear_thermal_warpage_pct_z=0.45)
    cycle = _default_cycle(planned_cycles=2)
    pts0 = (
        (-22.5, -4.2, 1.3),
        (23.1, -3.7, 8.9),
        (-9.4, 19.6, 4.1),
        (10.8, 18.2, -2.5),
    )
    axis0 = np.array([0.24, -0.31, 0.92], dtype=np.float64)
    axis0 /= np.linalg.norm(axis0)
    geom0 = _default_geom(sleeve_points_lps=pts0, build_up_axis_lps=tuple(float(x) for x in axis0))
    thr = _default_thr(
        max_arch_span_drift_mm=0.25,
        max_sleeve_bore_drift_mm=0.06,
        min_residual_intaglio_clearance_mm=-0.10,
        max_residual_intaglio_clearance_mm=0.45,
    )
    ref = evaluate_guide_sterilization_qc(resin, cycle, geom0, thresholds=thr)

    # 1. Exact permutation invariance across all 24 permutations of the 4 sleeve anchors!
    for perm in itertools.permutations(pts0):
        qc_p = evaluate_guide_sterilization_qc(
            resin, cycle, dataclasses.replace(geom0, sleeve_points_lps=perm), thresholds=thr
        )
        assert qc_p.status == ref.status and qc_p.failure_reasons == ref.failure_reasons
        assert abs(qc_p.max_arch_span_mm - ref.max_arch_span_mm) < 1e-13
        assert abs(qc_p.max_arch_span_drift_mm - ref.max_arch_span_drift_mm) < 1e-13

    # 2. Axis sign flip invariance (b_hat vs -b_hat)!
    qc_neg = evaluate_guide_sterilization_qc(
        resin,
        cycle,
        GuideSterilizationGeometrySpec(
            geom0.site_id,
            geom0.sleeve_points_lps,
            tuple(float(-x) for x in axis0),
            geom0.nominal_sleeve_bore_diameter_mm,
            geom0.nominal_intaglio_offset_mm,
            geom0.min_guide_wall_thickness_mm,
        ),
        thresholds=thr,
    )
    assert abs(qc_neg.max_arch_span_drift_mm - ref.max_arch_span_drift_mm) < 1e-14

    # 3. 16x SE(3) 1000 mm invariance (< 1e-11)!
    arr0 = np.asarray(pts0, dtype=np.float64)
    rng = np.random.default_rng(15800)
    for trial in range(16):
        rot = _random_so3(15810 + trial)
        t_vec = rng.normal(size=3)
        t_vec = (t_vec / np.linalg.norm(t_vec)) * 1000.0
        pts_t = tuple(tuple(float(v) for v in row) for row in ((rot @ arr0.T).T + t_vec))
        ax_t = tuple(float(v) for v in (rot @ axis0))
        geom_t = GuideSterilizationGeometrySpec(
            geom0.site_id,
            pts_t,
            ax_t,
            geom0.nominal_sleeve_bore_diameter_mm,
            geom0.nominal_intaglio_offset_mm,
            geom0.min_guide_wall_thickness_mm,
        )
        qc_t = evaluate_guide_sterilization_qc(resin, cycle, geom_t, thresholds=thr)
        assert qc_t.status == ref.status and qc_t.failure_reasons == ref.failure_reasons
        assert abs(qc_t.max_arch_span_mm - ref.max_arch_span_mm) < 1e-11
        assert abs(qc_t.max_arch_span_drift_mm - ref.max_arch_span_drift_mm) < 1e-11
        assert abs(qc_t.sleeve_bore_drift_mm - ref.sleeve_bore_drift_mm) < 1e-15
        assert abs(qc_t.residual_intaglio_clearance_min_mm - ref.residual_intaglio_clearance_min_mm) < 1e-11
        assert abs(qc_t.residual_intaglio_clearance_max_mm - ref.residual_intaglio_clearance_max_mm) < 1e-11


def test_06_scale_aware_ulp_exact_boundary_under_16x_se3_1000mm() -> None:
    resin = _autoclave_resin(
        max_certified_temp_c=121.0,
        max_certified_exposure_min=15.0,
        max_certified_cycles=1,
        linear_thermal_warpage_pct_xy=0.20,
        linear_thermal_warpage_pct_z=0.50,
        min_autoclave_wall_mm=2.0,
    )
    cycle = _default_cycle(peak_temp_c=121.0, exposure_min=15.0, planned_cycles=1)
    pts0 = ((-20.0, 0.0, 0.0), (20.0, 0.0, 10.0))
    exact_drift = math.hypot(40.0 * 0.002, 10.0 * 0.005)
    exact_bore = 5.0 * 0.005
    thr_exact = GuideSterilizationThresholds(
        max_arch_span_drift_mm=exact_drift,
        max_sleeve_bore_drift_mm=exact_bore,
        min_residual_intaglio_clearance_mm=0.20 - exact_drift,
        max_residual_intaglio_clearance_mm=0.20 + exact_drift,
        min_wall_safety_margin_mm=0.5,
    )
    geom0 = _default_geom(
        sleeve_points_lps=pts0,
        build_up_axis_lps=(0.0, 0.0, 1.0),
        nominal_sleeve_bore_diameter_mm=5.0,
        nominal_intaglio_offset_mm=0.20,
        min_guide_wall_thickness_mm=2.5,
    )

    arr0 = np.asarray(pts0, dtype=np.float64)
    rng = np.random.default_rng(15899)
    for trial in range(16):
        rot = _random_so3(15900 + trial)
        t_vec = rng.normal(size=3)
        t_vec = (t_vec / np.linalg.norm(t_vec)) * 1000.0
        pts_t = tuple(tuple(float(v) for v in row) for row in ((rot @ arr0.T).T + t_vec))
        ax_t = tuple(float(v) for v in (rot @ np.array([0.0, 0.0, 1.0])))
        gt = GuideSterilizationGeometrySpec("IMP-46", pts_t, ax_t, 5.0, 0.20, 2.5)
        qc_t = evaluate_guide_sterilization_qc(resin, cycle, gt, thresholds=thr_exact)
        assert qc_t.status == "PASS" and qc_t.failure_reasons == ()

    # Genuine 1e-4 mm violation MUST fail!
    thr_tight = dataclasses.replace(thr_exact, max_arch_span_drift_mm=exact_drift - 1e-4)
    qc_sub = evaluate_guide_sterilization_qc(resin, cycle, geom0, thresholds=thr_tight)
    assert qc_sub.status == "FAIL" and qc_sub.failure_reasons == ("ARCH_SPAN_WARPAGE_EXCEEDED",)

    # Scale-aware ULP tolerance 1e-9 * max(1.0, abs(thr)) at large temperature thr = 134.0 C:
    tol_t = 1e-9 * max(1.0, 134.0)
    cycle_134 = _default_cycle(method="steam_134c", peak_temp_c=134.0)
    limits = _default_thr(
        max_arch_span_drift_mm=1.0, max_sleeve_bore_drift_mm=1.0,
        min_residual_intaglio_clearance_mm=-1.0, max_residual_intaglio_clearance_mm=2.0,
    )
    qc_in = evaluate_guide_sterilization_qc(
        _autoclave_resin(max_certified_temp_c=134.0 - 0.5 * tol_t), cycle_134, geom0, thresholds=limits
    )
    assert qc_in.status == "PASS"
    qc_out = evaluate_guide_sterilization_qc(
        _autoclave_resin(max_certified_temp_c=134.0 - 2.0 * tol_t), cycle_134, geom0, thresholds=limits
    )
    assert qc_out.status == "FAIL" and qc_out.failure_reasons == ("STERILIZATION_TEMP_EXCEEDED",)


# ---------------------------------------------------------------------------
# Section C: 1e200 / Subnormal 1e-320 Axis Safety & Adversarial Domain Validation
# ---------------------------------------------------------------------------

def test_07_1e200_and_subnormal_1e_320_axis_safety_and_domain_guards() -> None:
    # 1. Overflow & subnormal axis safety (1e200, 1e-320, 5e-324)!
    g_big = _default_geom(build_up_axis_lps=(3e200, 4e200, 0.0))
    assert g_big.build_up_axis_lps == pytest.approx((0.6, 0.8, 0.0), abs=1e-15)

    g_sub = _default_geom(build_up_axis_lps=(3e-320, 4e-320, 0.0))
    assert g_sub.build_up_axis_lps == pytest.approx((0.6, 0.8, 0.0), abs=1e-3)
    assert abs(math.hypot(*g_sub.build_up_axis_lps) - 1.0) < 1e-15

    g_min_sub = _default_geom(build_up_axis_lps=(0.0, 0.0, 5e-324))
    assert g_min_sub.build_up_axis_lps == (0.0, 0.0, 1.0)

    qc_sub = evaluate_guide_sterilization_qc(_autoclave_resin(), _default_cycle(), g_min_sub, thresholds=_default_thr())
    assert qc_sub.status == "PASS"

    # 2. Zero hardcoded clinical defaults -> TypeError when omitted!
    with pytest.raises(TypeError):
        GuideResinThermalProfileSpec()  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        SterilizationCycleSpec()  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        GuideSterilizationGeometrySpec()  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        GuideSterilizationThresholds()  # type: ignore[call-arg]

    def _inf_gen():
        while True:
            yield (0.0, 0.0, 0.0)

    # 3. Adversarial invalid inputs fail closed with GuideSterilizationQCError!
    for bad_fn in (
        lambda: _autoclave_resin(allowed_methods=()),
        lambda: _autoclave_resin(allowed_methods=("steam_121c", "steam_121c")),
        lambda: _autoclave_resin(allowed_methods=("microwave",)),
        lambda: _autoclave_resin(allowed_methods="steam_121c"),
        lambda: _autoclave_resin(allowed_methods=(_EvilStr("steam_121c"),)),
        lambda: _autoclave_resin(max_certified_temp_c=-273.15),
        lambda: _autoclave_resin(max_certified_temp_c=float("nan")),
        lambda: _autoclave_resin(max_certified_temp_c=True),
        lambda: _autoclave_resin(max_certified_cycles=0),
        lambda: _autoclave_resin(max_certified_cycles=True),
        lambda: _autoclave_resin(max_certified_cycles=_EvilInt(1)),
        lambda: _autoclave_resin(linear_thermal_warpage_pct_xy=-0.01),
        lambda: _autoclave_resin(linear_thermal_warpage_pct_z=101.0),
        lambda: _default_cycle(method="boiling_water"),
        lambda: _default_cycle(method=_EvilStr("steam_121c")),
        lambda: _default_cycle(peak_temp_c=10**400),
        lambda: _default_cycle(exposure_min=-1.0),
        lambda: _default_cycle(planned_cycles=0),
        lambda: _default_cycle(planned_cycles=np.bool_(True)),
        lambda: _default_cycle(planned_cycles=np.uint64(2**63)),
        lambda: _default_geom(sleeve_points_lps=()),
        lambda: _default_geom(sleeve_points_lps=_inf_gen()),
        lambda: _default_geom(sleeve_points_lps=UserList([UserList([True, 0.0, 0.0])])),
        lambda: _default_geom(sleeve_points_lps=deque([(0.0, 0.0, 0.0)])),
        lambda: _default_geom(sleeve_points_lps=np.array([[True, False, True]], dtype=bool)),
        lambda: _default_geom(sleeve_points_lps=((1e200, 0.0, 0.0),)),
        lambda: _default_geom(sleeve_points_lps=((10**400, 0.0, 0.0),)),
        lambda: _default_geom(sleeve_points_lps=((float("nan"), 0.0, 0.0),)),
        lambda: _default_geom(sleeve_points_lps=((float("inf"), 0.0, 0.0),)),
        lambda: _default_geom(sleeve_points_lps=((0.0, 0.0, 0.0),) * 513),
        lambda: _default_geom(build_up_axis_lps=(0.0, 0.0, 0.0)),
        lambda: _default_geom(build_up_axis_lps=deque([False, 0.0, 1.0])),
        lambda: _default_geom(build_up_axis_lps=(True, 0.0, 1.0)),
        lambda: _default_geom(nominal_sleeve_bore_diameter_mm=0.0),
        lambda: _default_geom(nominal_intaglio_offset_mm=-0.1),
        lambda: _default_geom(min_guide_wall_thickness_mm=-0.1),
        lambda: _default_geom(min_guide_wall_thickness_mm=_EvilFloat(2.5)),
        lambda: _default_thr(min_residual_intaglio_clearance_mm=0.3, max_residual_intaglio_clearance_mm=0.1),
        lambda: _default_thr(max_arch_span_drift_mm=-0.01),
        lambda: _default_thr(min_wall_safety_margin_mm=True),
    ):
        with pytest.raises(GuideSterilizationQCError):
            bad_fn()


# ---------------------------------------------------------------------------
# Section D: Tamper / Forgery / EvilStr / @property / Monkeypatch Rejection
# ---------------------------------------------------------------------------

def test_08_forged_pass_evilstr_property_subclass_and_monkeypatch_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    qc_pass = evaluate_guide_sterilization_qc(_autoclave_resin(), _default_cycle(), _default_geom(), thresholds=_default_thr())
    qc_fail = evaluate_guide_sterilization_qc(
        _cold_resin(), SterilizationCycleSpec("CYC-134", "steam_134c", 134.0, 18.0, 1), _default_geom(), thresholds=_default_thr()
    )
    assert qc_pass.status == "PASS" and qc_fail.status == "FAIL"

    # 1. Direct dataclasses.replace forgeries -> GuideSterilizationQCError!
    for overrides in (
        {"status": "FAIL", "passed": False, "failure_reasons": ("STERILIZATION_TEMP_EXCEEDED",)},
        {"max_arch_span_drift_mm": 0.001},
        {"sleeve_bore_drift_mm": 0.0},
        {"residual_intaglio_clearance_min_mm": 0.14},
        {"required_min_wall_mm": 1.0},
        {"evidence_tier": "CLINICAL"},
        {"review_mode": "approved"},
        {"requires_doctor_confirmation": False},
        {"site_id": "IMP-99"},
        {"status": _EvilStr("PASS", "PASS")},
        {"failure_reasons": ("INVENTED_CODE",)},
    ):
        with pytest.raises(GuideSterilizationQCError):
            dataclasses.replace(qc_pass, **overrides)

    with pytest.raises(GuideSterilizationQCError):
        dataclasses.replace(qc_fail, status="PASS", passed=True, failure_reasons=())

    # 2. Subclass & @property shadowing rejected by BOTH .validate() AND diagnostics!
    class _PropSub(GuideSterilizationQC):
        @property
        def status(self) -> str:  # type: ignore[override]
            return "PASS"

        def validate(self) -> None:
            pass

    sub = object.__new__(_PropSub)
    sub.__dict__.update(qc_fail.__dict__)
    with pytest.raises(GuideSterilizationQCError):
        GuideSterilizationQC.validate(sub)
    with pytest.raises(GuideSterilizationStepError):
        guide_sterilization_diagnostics([sub])

    # 3. Base-class @property injection rejected!
    orig_attr = GuideSterilizationQC.__dict__.get("status", None)
    try:
        GuideSterilizationQC.status = property(lambda self: "PASS")  # type: ignore[assignment]
        with pytest.raises(GuideSterilizationStepError):
            guide_sterilization_diagnostics([qc_fail])
    finally:
        if orig_attr is None:
            delattr(GuideSterilizationQC, "status")
        else:
            setattr(GuideSterilizationQC, "status", orig_attr)

    # 4. EvilStr key in __dict__ rejected!
    evil_k = copy.copy(qc_pass)
    d = object.__getattribute__(evil_k, "__dict__")
    st_val = d.pop("status")
    d[_EvilStr("status", "status")] = st_val
    with pytest.raises(GuideSterilizationQCError):
        GuideSterilizationQC.validate(evil_k)
    with pytest.raises(GuideSterilizationStepError):
        guide_sterilization_diagnostics([evil_k])

    # 5. Monkeypatching ALL .validate() methods & ivn.phi_f06_guard STILL blocked!
    monkeypatch.setattr(GuideSterilizationQC, "validate", lambda self: None)
    monkeypatch.setattr(GuideResinThermalProfileSpec, "validate", lambda self: None)
    monkeypatch.setattr(SterilizationCycleSpec, "validate", lambda self: None)
    monkeypatch.setattr(GuideSterilizationGeometrySpec, "validate", lambda self: None)
    monkeypatch.setattr(GuideSterilizationThresholds, "validate", lambda self: None)
    monkeypatch.setattr(pfg, "validate_clean_identifier", lambda v, **kw: v)

    # Forged PASS / metric / governance / EvilFloat caught by guide_sterilization_diagnostics!
    for muts in (
        {"status": "PASS", "passed": True, "failure_reasons": ()},
        {"max_arch_span_drift_mm": 0.0},
        {"sleeve_bore_drift_mm": _EvilFloat(qc_fail.sleeve_bore_drift_mm)},
        {"n_sleeves": _EvilInt(3)},
        {"review_mode": "approved"},
        {"evidence_tier": "CLINICAL"},
        {"requires_doctor_confirmation": False},
    ):
        forged = copy.copy(qc_fail)
        for k, v in muts.items():
            object.__setattr__(forged, k, v)
        with pytest.raises(GuideSterilizationStepError):
            guide_sterilization_diagnostics([forged])

    # Mutated thresholds caught by evaluate_guide_sterilization_qc even with patched .validate!
    bad_thr = copy.copy(_default_thr())
    object.__setattr__(bad_thr, "min_residual_intaglio_clearance_mm", 5.0)
    object.__setattr__(bad_thr, "max_residual_intaglio_clearance_mm", 1.0)
    with pytest.raises(GuideSterilizationQCError):
        evaluate_guide_sterilization_qc(_autoclave_resin(), _default_cycle(), _default_geom(), thresholds=bad_thr)

    # Post-import monkeypatching of ivn.phi_f06_guard cannot weaken identifier guards!
    with pytest.raises(GuideSterilizationQCError):
        _default_geom(site_id="PatientName:NguyenVanA")
    with pytest.raises(GuideSterilizationStepError):
        guide_sterilization_diagnostics([qc_pass], case_tag="PatientName:NguyenVanA")


# ---------------------------------------------------------------------------
# Section E: PHI / DICOM PS3.15 / F06 Zero-Echo & Clean Vietnamese Allowlist
# ---------------------------------------------------------------------------

def test_09_phi_dicom_f06_zero_echo_and_clean_vietnamese_allowlist() -> None:
    qc_clean = evaluate_guide_sterilization_qc(_autoclave_resin(), _default_cycle(), _default_geom(), thresholds=_default_thr())

    attacks = sorted(DICOM_FORBIDDEN_IDENTIFIER_TAGS) + [
        "PatientName:NguyenVanA",
        "PatientID=12345",
        "OtherPatientNames=SYN",
        "AccessionNumber-TEST",
        "StudyID-SYN",
        "D.O.B=20000101",
        "M.R.N=88991",
        "C.C.C.D=012345",
        "S.D.T=0912345",
        "123-45-6789",
        "(415) 555-1234",
        "1,2,3,4,5,6,7,8,9",
        "user@clinic.vn",
        "Be\u0323nh nha\u0302n: Tran A",
        "Số điện thoại",
        unicodedata.normalize("NFD", "Số điện thoại"),
        "\u0420atientName",
        "H\u03bfu\u03b7sfield",
        "HU:850",
        "H_U",
        "GV_850",
        "D2",
        "D/2",
        "Misch_D2",
        "Lekholm-Zarb",
        "d.e.n.s.i.t.y",
        "mật độ xương 850",
        "C:\\Patients\\Nguyen\\scan.dcm",
        "IMP\u202e46",
        "IMP\u200b46",
    ]
    assert len(attacks) >= 75
    for atk in attacks:
        with pytest.raises(GuideSterilizationQCError) as exc_r:
            _autoclave_resin(resin_code=atk)
        assert atk not in str(exc_r.value) and exc_r.value.__cause__ is None

        with pytest.raises(GuideSterilizationQCError) as exc_c:
            _default_cycle(cycle_id=atk)
        assert atk not in str(exc_c.value) and exc_c.value.__cause__ is None

        with pytest.raises(GuideSterilizationQCError) as exc_g:
            _default_geom(site_id=atk)
        assert atk not in str(exc_g.value) and exc_g.value.__cause__ is None

        with pytest.raises(GuideSterilizationStepError) as exc_d:
            guide_sterilization_diagnostics([qc_clean], case_tag=atk)
        assert atk not in str(exc_d.value) and exc_d.value.__cause__ is None

    clean_allowlist = [
        "Hàm dưới: răng 46",
        "IMP-46",
        "STR-46",
        "SG-AUTO-HT",
        "Site-11.A",
        "QUAD-1",
        "huấn_luyện_mô_hình",
        "thu_nghiem_1",
        "chu_vi_1",
        "adobe",
        "khu_1", "thu_2", "phu_1", "nhu_1",
        "khu1", "thu2", "phu1", "nhu1", "ARCH-U1", "exam_123",
    ]
    for cid in clean_allowlist:
        qc_ok = evaluate_guide_sterilization_qc(
            _autoclave_resin(resin_code=cid),
            _default_cycle(cycle_id=cid),
            _default_geom(site_id=cid),
            thresholds=_default_thr(),
            case_id=cid,
        )
        assert qc_ok.status == "PASS" and qc_ok.site_id == cid
        diag = guide_sterilization_diagnostics([qc_ok], case_tag=cid)
        assert diag["overall_status"] == "PASS" and diag["case_tag"] == cid and diag["phi_free"] is True
        row = diag["sites"][0]
        assert row["resin_code"] == row["cycle_id"] == row["site_id"] == row["case_id"] == cid
        json.dumps(diag, allow_nan=False)


# ---------------------------------------------------------------------------
# Section F: Diagnostics Aggregation, NFC/NFD/NFKC Duplicates & ReviewGraph Immutability
# ---------------------------------------------------------------------------

def test_10_diagnostics_aggregation_nfkc_duplicates_and_review_graph_immutability() -> None:
    assert STERILIZATION_METHODS == frozenset({"steam_134c", "steam_121c", "cold_chemical", "h2o2_plasma", "eto_gas"})
    assert GUIDE_STERILIZATION_FAILURE_REASONS == (
        "STERILIZATION_METHOD_INCOMPATIBLE",
        "STERILIZATION_TEMP_EXCEEDED",
        "STERILIZATION_EXPOSURE_EXCEEDED",
        "STERILIZATION_CYCLES_EXCEEDED",
        "GUIDE_WALL_TOO_THIN_FOR_STERILIZATION",
        "ARCH_SPAN_WARPAGE_EXCEEDED",
        "SLEEVE_BORE_WARPAGE_EXCEEDED",
        "INTAGLIO_CLEARANCE_BUDGET_VIOLATION",
    )
    assert GUIDE_STERILIZATION_FAILURE_REASON_SET == frozenset(GUIDE_STERILIZATION_FAILURE_REASONS)

    g = ReviewGraph()
    g.add(Artifact(id="seg", kind="segmentation"))
    g.add(Artifact(id="guide", kind="surgical_guide", depends_on=["seg"]))
    snap0 = _snapshot_review_graph(g)

    # 1. Empty list -> UNKNOWN fail-closed
    d_empty = guide_sterilization_diagnostics([], case_tag="SYNTH-EMPTY", review_graph=g)
    assert d_empty["overall_status"] == "UNKNOWN" and d_empty["passed"] is False
    assert d_empty["evidence_tier"] == "ESTIMATED" and d_empty["review_mode"] == "draft_ai"
    assert d_empty["requires_doctor_confirmation"] is True and d_empty["phi_free"] is True
    json.dumps(d_empty, allow_nan=False)

    # 2. Multi-site PASS & mixed FAIL aggregation
    q_p1 = evaluate_guide_sterilization_qc(_autoclave_resin(), _default_cycle(), _default_geom(site_id="IMP-46"), thresholds=_default_thr())
    q_p2 = evaluate_guide_sterilization_qc(_autoclave_resin(), _default_cycle(), _default_geom(site_id="IMP-36"), thresholds=_default_thr())
    q_fail = evaluate_guide_sterilization_qc(
        _cold_resin(), SterilizationCycleSpec("CYC-134", "steam_134c", 134.0, 18.0, 1), _default_geom(site_id="IMP-16"), thresholds=_default_thr()
    )
    d_pass = guide_sterilization_diagnostics([q_p1, q_p2], case_tag="QUAD-1", review_graph=g)
    assert d_pass["overall_status"] == "PASS" and d_pass["n_passed"] == 2 and d_pass["n_failed"] == 0
    d_fail = guide_sterilization_diagnostics((q_p1, q_fail), case_tag="QUAD-1", review_graph=g)
    assert d_fail["overall_status"] == "FAIL" and d_fail["n_passed"] == 1 and d_fail["n_failed"] == 1
    assert "STERILIZATION_METHOD_INCOMPATIBLE" in d_fail["blocking_reasons"]
    assert "STERILIZATION_TEMP_EXCEEDED" in d_fail["blocking_reasons"]
    json.dumps(d_fail, allow_nan=False)

    # 3. Exact, NFC/NFD, and NFKC fullwidth duplicate site_id rejected (0 echo)!
    q_nfc = evaluate_guide_sterilization_qc(
        _autoclave_resin(), _default_cycle(), _default_geom(site_id=unicodedata.normalize("NFC", "hồ_1")), thresholds=_default_thr()
    )
    q_nfd = evaluate_guide_sterilization_qc(
        _autoclave_resin(), _default_cycle(), _default_geom(site_id=unicodedata.normalize("NFD", "hồ_1")), thresholds=_default_thr()
    )
    with pytest.raises(GuideSterilizationQCError, match="FORBIDDEN_UNICODE_CATEGORY"):
        _default_geom(site_id="ＩＭＰ－４６")
    q_fw = evaluate_guide_sterilization_qc(
        _autoclave_resin(), _default_cycle(), _default_geom(site_id="ＩＭＰ－46"), thresholds=_default_thr()
    )
    for dup_pair in ([q_p1, q_p1], [q_nfc, q_nfd], [q_p1, q_fw]):
        with pytest.raises(GuideSterilizationStepError):
            guide_sterilization_diagnostics(dup_pair, review_graph=g)

    with pytest.raises(GuideSterilizationStepError):
        guide_sterilization_diagnostics(UserList([q_p1]))  # type: ignore[arg-type]
    with pytest.raises(GuideSterilizationStepError):
        guide_sterilization_diagnostics([q_p1], review_graph={"fake": True})

    # ReviewGraph 100% immutable!
    assert _snapshot_review_graph(g) == snap0


# ---------------------------------------------------------------------------
# Section G: Real Anonymized Demo Bundles (`real_lower` & `real_upper`) via get_real_bundle
# ---------------------------------------------------------------------------

def _real_bundles_available() -> bool:
    env_dir = os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR", "").strip()
    candidates = [Path(env_dir)] if env_dir else []
    candidates.extend([REPO_ROOT / "outputs" / "demo_bundles", REPO_ROOT.parent.parent / "implantvn" / "outputs" / "demo_bundles"])
    for c in candidates:
        if (c / "real_lower" / "manifest.json").is_file() and (c / "real_upper" / "manifest.json").is_file():
            os.environ["IMPLANTVN_DEMO_BUNDLE_DIR"] = str(c)
            return True
    return False


def test_11_real_lower_and_real_upper_smoke_se3_and_diagnostics() -> None:
    if not _real_bundles_available():
        pytest.skip("real_lower/real_upper demo bundles not available in environment")

    from ivn.guide_pipeline import occlusal_axis
    from ImplantVNLib.logic.real_sample import get_real_bundle

    g = ReviewGraph()
    g.add(Artifact(id="real_steril_seg", kind="segmentation"))
    snap0 = _snapshot_review_graph(g)

    resin_auto = _autoclave_resin()
    resin_cold = _cold_resin()
    cyc_121 = _default_cycle()
    cyc_134 = SterilizationCycleSpec("CYC-134", "steam_134c", 134.0, 18.0, 1)
    thr = _default_thr(
        max_arch_span_drift_mm=0.20,
        max_sleeve_bore_drift_mm=0.03,
        min_residual_intaglio_clearance_mm=0.02,
        max_residual_intaglio_clearance_mm=0.35,
        min_wall_safety_margin_mm=0.5,
    )

    for case_key, teeth_key, jaw, site_id in (
        ("real_lower", "lower_teeth", "lower", "Hàm dưới: răng 46"),
        ("real_upper", "upper_teeth", "upper", "Site-16"),
    ):
        bundle = get_real_bundle(case_key)
        aff = np.asarray(bundle.volume_affine_lps, dtype=np.float64)
        teeth_mask = np.asarray(bundle.masks[teeth_key], dtype=bool)
        tk, tj, ti = np.nonzero(teeth_mask)
        step = max(1, len(tk) // 5000)
        pts_t = (aff[:3, :3] @ np.column_stack((ti[::step], tj[::step], tk[::step])).astype(np.float64).T).T + aff[:3, 3]
        occ_ax = occlusal_axis(pts_t, jaw)

        # Derive 4 bilateral full-arch sleeve anchor points across the real teeth arch in CBCT_LPS.
        q_x = np.quantile(pts_t[:, 0], [0.15, 0.35, 0.65, 0.85])
        anchors: List[Tuple[float, float, float]] = []
        for xq in q_x:
            idx_near = int(np.argmin(np.abs(pts_t[:, 0] - xq)))
            anchors.append(tuple(float(v) for v in pts_t[idx_near]))

        geom = GuideSterilizationGeometrySpec(
            site_id=site_id,
            sleeve_points_lps=tuple(anchors),
            build_up_axis_lps=tuple(float(v) for v in occ_ax),
            nominal_sleeve_bore_diameter_mm=5.0,
            nominal_intaglio_offset_mm=0.18,
            min_guide_wall_thickness_mm=2.6,
        )
        qc_ok = evaluate_guide_sterilization_qc(resin_auto, cyc_121, geom, thresholds=thr, case_id=bundle.case_id)
        assert qc_ok.status == "PASS" and qc_ok.n_sleeves == 4 and qc_ok.max_arch_span_mm > 15.0

        qc_bad = evaluate_guide_sterilization_qc(resin_cold, cyc_134, geom, thresholds=thr, case_id=bundle.case_id)
        assert qc_bad.status == "FAIL"
        assert "STERILIZATION_METHOD_INCOMPATIBLE" in qc_bad.failure_reasons
        assert "STERILIZATION_TEMP_EXCEEDED" in qc_bad.failure_reasons

        # SE(3) 1000 mm invariance on real arch anchors (< 1e-11)!
        rot = _random_so3(1581 if jaw == "lower" else 1582)
        t_shift = np.array([620.0, -680.0, 391.4077158156185], dtype=np.float64)
        arr_a = np.asarray(anchors, dtype=np.float64)
        anchors_se3 = tuple(tuple(float(v) for v in row) for row in ((rot @ arr_a.T).T + t_shift))
        geom_se3 = GuideSterilizationGeometrySpec(
            site_id=site_id,
            sleeve_points_lps=anchors_se3,
            build_up_axis_lps=tuple(float(v) for v in (rot @ occ_ax)),
            nominal_sleeve_bore_diameter_mm=5.0,
            nominal_intaglio_offset_mm=0.18,
            min_guide_wall_thickness_mm=2.6,
        )
        qc_se3 = evaluate_guide_sterilization_qc(resin_auto, cyc_121, geom_se3, thresholds=thr, case_id=bundle.case_id)
        assert qc_se3.status == qc_ok.status and qc_se3.failure_reasons == qc_ok.failure_reasons
        assert abs(qc_se3.max_arch_span_mm - qc_ok.max_arch_span_mm) < 1e-11
        assert abs(qc_se3.max_arch_span_drift_mm - qc_ok.max_arch_span_drift_mm) < 1e-11

        diag = guide_sterilization_diagnostics([qc_ok], case_tag=bundle.case_id, review_graph=g)
        assert diag["overall_status"] == "PASS" and diag["phi_free"] is True
        assert diag["evidence_tier"] == "ESTIMATED" and diag["review_mode"] == "draft_ai"
        assert diag["requires_doctor_confirmation"] is True
        json.dumps(diag, allow_nan=False)

    assert _snapshot_review_graph(g) == snap0


# Audit V2-158 R2. Exercise the independent diagnostics path with all public
# validators disabled, including when a mutation leaves the metrics unchanged.
def _disable_validators(monkeypatch: pytest.MonkeyPatch) -> None:
    for cls in (GuideSterilizationQC, GuideResinThermalProfileSpec, SterilizationCycleSpec,
                GuideSterilizationGeometrySpec, GuideSterilizationThresholds):
        monkeypatch.setattr(cls, "validate", lambda self: None)


def _passing_qc(case_id: str = "CASE-A", site_id: str = "IMP-46") -> GuideSterilizationQC:
    return evaluate_guide_sterilization_qc(
        _autoclave_resin(), _default_cycle(), _default_geom(site_id=site_id),
        thresholds=_default_thr(), case_id=case_id,
    )


@pytest.mark.parametrize("method,peak,exposure", [
    ("steam_121c", 134.0, 15.0), ("steam_134c", 25.0, 15.0),
    ("steam_121c", 0.0, 15.0), ("steam_134c", 121.0, 15.0),
    ("steam_121c", math.nextafter(121.0, math.inf), 15.0),
    ("steam_121c", 121.0, 0.0), ("cold_chemical", 25.0, -0.0),
])
def test_12_inconsistent_cycle_rejected_even_when_forged(method, peak, exposure, monkeypatch):
    with pytest.raises(GuideSterilizationQCError):
        _default_cycle(method=method, peak_temp_c=peak, exposure_min=exposure)
    qc = _passing_qc()
    object.__setattr__(qc.cycle, "method", method)
    object.__setattr__(qc.cycle, "peak_temp_c", peak)
    object.__setattr__(qc.cycle, "exposure_min", exposure)
    with pytest.raises(GuideSterilizationQCError):
        qc.cycle.validate()
    with pytest.raises(GuideSterilizationQCError):
        qc.validate()
    _disable_validators(monkeypatch)
    with pytest.raises(GuideSterilizationStepError):
        guide_sterilization_diagnostics([qc])


def test_13_masked_inputs_never_unboxed():
    for value in (np.ma.masked, np.ma.array(121.0, mask=True), np.ma.array(121.0, mask=False)):
        with pytest.raises(GuideSterilizationQCError):
            _default_cycle(peak_temp_c=value)
    with pytest.raises(GuideSterilizationQCError):
        _default_cycle(method="cold_chemical", peak_temp_c=np.ma.masked)
    with pytest.raises(GuideSterilizationQCError):
        _default_cycle(planned_cycles=np.ma.array(1, mask=True))
    with pytest.raises(GuideSterilizationQCError):
        _default_geom(sleeve_points_lps=np.ma.array([[0., 1., 2.]], mask=True))
    assert _default_cycle(peak_temp_c=np.array(121.), planned_cycles=np.array(1)) == _default_cycle()


def test_14_coincident_anchors_preserving_single_sleeve(monkeypatch):
    origin = (0., 0., 0.)
    for pair in ((origin, origin), (origin, (1e-9, 0., 0.))):
        with pytest.raises(GuideSterilizationQCError, match="coincident"):
            _default_geom(sleeve_points_lps=pair)
    assert len(_default_geom(sleeve_points_lps=(origin, (2e-9, 0., 0.))).sleeve_points_lps) == 2
    single = evaluate_guide_sterilization_qc(
        _autoclave_resin(), _default_cycle(), _default_geom(sleeve_points_lps=[origin]), thresholds=_default_thr()
    )
    assert guide_sterilization_diagnostics([single])["overall_status"] == "PASS"
    qc = _passing_qc()
    a, b, _ = qc.geometry.sleeve_points_lps
    object.__setattr__(qc.geometry, "sleeve_points_lps", (a, b, a))  # Same max span, drift and count.
    with pytest.raises(GuideSterilizationQCError, match="coincident"):
        qc.validate()
    _disable_validators(monkeypatch)
    with pytest.raises(GuideSterilizationStepError, match="coincident"):
        guide_sterilization_diagnostics([qc])


def test_15_case_identity_is_separate_from_display_alias():
    a = _passing_qc()
    b = _passing_qc("CASE-B", "IMP-16")
    with pytest.raises(GuideSterilizationStepError, match="case_id") as err:
        guide_sterilization_diagnostics([a, b], case_tag="CASE-A")
    assert "CASE-A" not in str(err.value) and "CASE-B" not in str(err.value)
    diag = guide_sterilization_diagnostics([a, _passing_qc(site_id="IMP-16")], case_tag="QUAD-1")
    assert diag["case_tag"] == "QUAD-1" and diag["n_passed"] == 2


def test_16_exact_review_graph_storage_and_descriptors(monkeypatch):
    qc = _passing_qc()

    def reject(g):
        with pytest.raises(GuideSterilizationStepError):
            guide_sterilization_diagnostics([qc], review_graph=g)

    reject(type("Sub", (ReviewGraph,), {})())
    legacy = ReviewGraph()
    legacy.__dict__ = {"a": {}, "log": []}
    reject(legacy)
    for key in vars(ReviewGraph()):
        g = ReviewGraph()
        del vars(g)[key]
        reject(g)
    for key, value in (("_events", ()), ("_log_entries", []), ("_log_entries", ReviewGraph().log),
                       ("a", []), ("extra", True)):
        g = ReviewGraph()
        vars(g)[key] = value
        reject(g)
    g = ReviewGraph()
    vars(g.log)["_owner"] = ReviewGraph()
    reject(g)

    class TrapKey(str):
        def __eq__(self, other):
            raise AssertionError("must validate plain keys before comparison")

        def __hash__(self):
            return str.__hash__(self)

    for target_graph in (True, False):
        g = ReviewGraph()
        g.add(Artifact(id="seg", kind="segmentation"))
        # A fresh dict avoids CPython's shared instance keys comparing the
        # replacement to the original key during fixture setup.
        if target_graph:
            g.__dict__ = {TrapKey(k) if k == "a" else k: v for k, v in vars(g).items()}
        else:
            g.a = {TrapKey("seg"): g.a["seg"]}
        reject(g)

    g = ReviewGraph()
    log = g.log
    with monkeypatch.context() as patch:
        patch.delattr(ReviewGraph, "log")
        reject(g)
    for cls, name in ((ReviewGraph, "log"), (ReviewGraph, "a"), (type(log), "_owner")):
        with monkeypatch.context() as patch:
            patch.setattr(cls, name, property(lambda self: pytest.fail("descriptor invoked")), raising=False)
            reject(g)
    assert guide_sterilization_diagnostics([qc], review_graph=g)["passed"]
    assert g.log is log and log._owner is g and not g.a and not g._events


@pytest.mark.parametrize("label", [
    "sitehu", "sitehu850", "sitehu_850", "resin-sitehu850", *[f"d{i}bone" for i in range(1, 6)],
    "casehu", "casehu850", "guidehu", "guidehu850", "resinhu", "resinhu850",
    "toothhu850", "sleevehu850", "cyclehu850", "jawhu850", "zonehu850",
    "guidegv", "ridgegv-123", "CaseHu850", "ＡＢＣｈｕ850",
    "00020003", "(3006, A0f3)", "0X3006 : 0X00AF", "0002_0x0003",
    *[f"0x00{group}|0x00ab" for group in ("02", "08", "10", "12", "16", "18", "20", "28", "32", "38", "40", "42")],
])
def test_17_glued_f06_zero_echo_in_every_identifier(label, monkeypatch):
    qc = _passing_qc()
    for build in (lambda: _autoclave_resin(resin_code=label), lambda: _default_cycle(cycle_id=label),
                  lambda: _default_geom(site_id=label), lambda: _passing_qc(case_id=label)):
        with pytest.raises(GuideSterilizationQCError) as err:
            build()
        assert label not in str(err.value)
    with pytest.raises(GuideSterilizationStepError) as err:
        guide_sterilization_diagnostics([qc], case_tag=label)
    assert label not in str(err.value)
    _disable_validators(monkeypatch)
    for field in ("resin_code", "cycle_id", "site_id", "case_id"):
        forged = copy.deepcopy(qc)
        target = {"resin_code": forged.resin_profile, "cycle_id": forged.cycle}.get(field, forged)
        object.__setattr__(target, field, label)
        if field == "site_id":
            object.__setattr__(forged.geometry, field, label)
        with pytest.raises(GuideSterilizationStepError) as err:
            guide_sterilization_diagnostics([forged])
        assert label not in str(err.value)


def test_18_projection_noise_and_resolved_drift_at_zero_budget(monkeypatch):
    resin = _autoclave_resin(linear_thermal_warpage_pct_xy=100., linear_thermal_warpage_pct_z=0.,
                             max_certified_cycles=100000)
    cycle = _default_cycle(planned_cycles=100000)
    limits = _default_thr(max_arch_span_drift_mm=0., max_sleeve_bore_drift_mm=500000.)
    _disable_validators(monkeypatch)
    for seed in range(15800, 15816):
        rot = _random_so3(seed)
        for shift in (1000., 2500., 5000.):
            for dx in (0., 1e-9):
                points = np.array([[0., 0., 0.], [dx, 0., 40.]]) @ rot.T + shift * rot[:, 1]
                geom = _default_geom(sleeve_points_lps=points, build_up_axis_lps=rot[:, 2])
                qc = evaluate_guide_sterilization_qc(resin, cycle, geom, thresholds=limits)
                assert qc.max_arch_span_mm == pytest.approx(40., rel=0., abs=1e-11)
                assert qc.max_arch_span_drift_mm == pytest.approx(dx * 100000, abs=1e-7 if dx else 0.)
                assert qc.failure_reasons == (("ARCH_SPAN_WARPAGE_EXCEEDED",) if dx else ())
                assert guide_sterilization_diagnostics([qc])["passed"] == (dx == 0.)
    # Coordinate axes have no projection cancellation, even at sub-nanometre drift.
    geom = _default_geom(sleeve_points_lps=((0., 0., 0.), (1e-15, 0., 40.)))
    qc = evaluate_guide_sterilization_qc(resin, cycle, geom, thresholds=limits)
    assert qc.failure_reasons == ("ARCH_SPAN_WARPAGE_EXCEEDED",)
    assert not guide_sterilization_diagnostics([qc])["passed"]


def test_19_unsupported_containers_never_iterated():
    touched = []

    def bad():
        touched.append(True)
        raise RuntimeError("x.a.m_850")
        yield

    class TrapList(list):
        def __iter__(self):
            return bad()

    for raw in (bad(), TrapList(), np.array([0., 0., 1.]).view(type("SubArray", (np.ndarray,), {}))):
        for kw in ({"sleeve_points_lps": raw}, {"sleeve_points_lps": [raw]}, {"build_up_axis_lps": raw}):
            with pytest.raises(GuideSterilizationQCError) as err:
                _default_geom(**kw)
            assert "x.a.m_850" not in str(err.value)
    assert not touched


def test_20_review_graph_rejects_deleted_and_shadowed_class_members(monkeypatch):
    graph = ReviewGraph()
    graph.add(Artifact(id="seg", kind="segmentation"))
    qc = _passing_qc()
    log_type = type(graph.log)
    for cls, name in ((log_type, "__delitem__"), (ReviewGraph, "_topology_ok")):
        with monkeypatch.context() as patch:
            patch.delattr(cls, name)
            with pytest.raises(GuideSterilizationStepError):
                guide_sterilization_diagnostics([qc], review_graph=graph)
        with monkeypatch.context() as patch:
            patch.setattr(cls, name, None)
            with pytest.raises(GuideSterilizationStepError):
                guide_sterilization_diagnostics([qc], review_graph=graph)
    for cls, name in ((log_type, "_owner"), (log_type, "__iter__"), (ReviewGraph, "extra")):
        with monkeypatch.context() as patch:
            patch.setattr(cls, name, None, raising=False)
            with pytest.raises(GuideSterilizationStepError):
                guide_sterilization_diagnostics([qc], review_graph=graph)
    assert guide_sterilization_diagnostics([qc], review_graph=graph)["passed"]


def test_21_review_graph_raw_log_metadata_and_artifact_identity():
    qc = _passing_qc()

    def populated_graph():
        graph = ReviewGraph()
        graph.add(Artifact(id="seg", kind="segmentation"))
        return graph

    def reject(graph):
        with pytest.raises(GuideSterilizationStepError):
            guide_sterilization_diagnostics([qc], review_graph=graph)

    graph = populated_graph()
    graph.new_version("seg", by="system", state="draft_ai")
    assert guide_sterilization_diagnostics([qc], review_graph=copy.deepcopy(graph))["passed"]

    for key, bad in (
        ("_artifact_specs", None), ("_artifact_specs", {}), ("_artifact_specs", {"seg": None}),
        ("_chain_bindings", None), ("_chain_bindings", {"seg": {}}),
        ("_chain_bindings", {(("seg", True),): {}}), ("_chain_bindings", {(("seg", 1),): None}),
        ("_retired_decision_seals", None), ("_retired_decision_seals", {1}),
        ("_version_bump_ns", None), ("_version_bump_ns", {_EvilStr("seg"): 1}),
        ("_version_bump_ns", {"seg": True}), ("_graph_nonce", 123), ("_graph_nonce", ""),
        ("_graph_nonce", "f" * 31), ("_graph_nonce", "g" * 32), ("_graph_nonce", _EvilStr("f" * 32)),
        ("a", {"seg": "not_artifact"}), ("a", {"seg": Artifact(id="other", kind="segmentation")}),
    ):
        graph = populated_graph()
        vars(graph)[key] = bad
        reject(graph)

    for field, bad in (("id", _EvilStr("seg")), ("kind", "other"), ("version", True), ("state", None)):
        graph = populated_graph()
        vars(graph.a["seg"])[field] = bad
        reject(graph)

    graph = populated_graph()
    vars(graph.log)["extra"] = "x"
    reject(graph)
    graph = populated_graph()
    graph.log.__dict__ = {_EvilStr("_owner"): graph}
    reject(graph)
    graph = populated_graph()
    list.append(graph.log, {"t": "forged"})
    reject(graph)
    for field in ("_log_entries", "_events"):
        for item in (None, {_EvilStr("t"): "forged"}):
            graph = populated_graph()
            list.__setitem__(vars(graph)[field], 0, item)
            reject(graph)


def test_22_identifier_patterns_remain_bound_on_ingress_and_export(monkeypatch):
    qc = _passing_qc()
    monkeypatch.setattr(sterilization, "_STERILIZATION_ID_MARKER", None)
    monkeypatch.setattr(sterilization, "_STERILIZATION_COMPOUND_MARKER", None)
    for marker in ("0x0002|0x0003", "jawhu_850"):
        with pytest.raises(GuideSterilizationQCError) as ingress:
            _default_cycle(cycle_id=marker)
        with pytest.raises(GuideSterilizationStepError) as export:
            guide_sterilization_diagnostics([qc], case_tag=marker)
        assert marker not in str(ingress.value) and marker not in str(export.value)


def _posed_pair(endpoint, rotation, shift):
    pose = np.eye(4)
    pose[:3, :3] = rotation
    pose[:3, 3] = shift * rotation[:, 1]
    frames.assert_rigid(pose)
    return _default_geom(
        sleeve_points_lps=frames.apply(pose, [(0., 0., 0.), endpoint]),
        build_up_axis_lps=rotation[:, 2],
    )


@pytest.mark.parametrize("span", range(10, 71, 10))
def test_23_exact_arch_boundary_is_pose_independent(span, monkeypatch):
    resin = _autoclave_resin(linear_thermal_warpage_pct_xy=0.14)
    cycle = _default_cycle()
    # Use exact integer arithmetic before rounding the decimal limit, e.g. 0.056 at 40 mm.
    limit = span * 14 / 10000
    thresholds = _default_thr(max_arch_span_drift_mm=limit)
    _disable_validators(monkeypatch)
    rot = _random_so3(15800 + span)
    for rotation, shift in ((np.eye(3), 0.), (rot, 0.), (rot, 1000.)):
        geom = _posed_pair((span, 0., 0.), rotation, shift)
        qc = evaluate_guide_sterilization_qc(resin, cycle, geom, thresholds=thresholds)
        assert qc.max_arch_span_drift_mm == pytest.approx(limit, rel=0., abs=1e-14)
        assert qc.passed and qc.failure_reasons == ()
        assert guide_sterilization_diagnostics([qc])["passed"]
        tighter = _default_thr(max_arch_span_drift_mm=limit - 2e-9)
        fail = evaluate_guide_sterilization_qc(resin, cycle, geom, thresholds=tighter)
        assert fail.failure_reasons == ("ARCH_SPAN_WARPAGE_EXCEEDED",)
        assert not guide_sterilization_diagnostics([fail])["passed"]


@pytest.mark.parametrize("axial", [True, False])
def test_24_zero_budget_extreme_strain_up_to_million_mm(axial, monkeypatch):
    resin = _autoclave_resin(
        linear_thermal_warpage_pct_xy=100. if axial else 0.,
        linear_thermal_warpage_pct_z=0. if axial else 100.,
        max_certified_cycles=100000,
    )
    cycle = _default_cycle(planned_cycles=100000)
    thresholds = _default_thr(max_arch_span_drift_mm=0., max_sleeve_bore_drift_mm=500000.)
    _disable_validators(monkeypatch)
    for seed in range(15800, 15804):
        rot = _random_so3(seed)
        for shift in (1e4, 1e5, 1e6):
            for offset in (0., 1e-9):
                endpoint = (offset, 0., 40.) if axial else (40., 0., offset)
                geom = _posed_pair(endpoint, rot, shift)
                qc = evaluate_guide_sterilization_qc(resin, cycle, geom, thresholds=thresholds)
                assert (qc.max_arch_span_drift_mm == 0.) == (offset == 0.)
                assert qc.failure_reasons == (("ARCH_SPAN_WARPAGE_EXCEEDED",) if offset else ())
                assert guide_sterilization_diagnostics([qc])["passed"] == (offset == 0.)


def test_25_zero_certified_exposure_rejects_even_sub_tolerance_duration(monkeypatch):
    cycle = _default_cycle(exposure_min=5e-10)
    geom, thresholds = _default_geom(), _default_thr()
    resin = _autoclave_resin(max_certified_exposure_min=0.)
    qc = evaluate_guide_sterilization_qc(resin, cycle, geom, thresholds=thresholds)
    assert not qc.passed and qc.failure_reasons == ("STERILIZATION_EXPOSURE_EXCEEDED",)
    _disable_validators(monkeypatch)
    diag = guide_sterilization_diagnostics([qc])
    assert not diag["passed"] and diag["blocking_reasons"] == list(qc.failure_reasons)
    allowed = _autoclave_resin(max_certified_exposure_min=cycle.exposure_min)
    forged = evaluate_guide_sterilization_qc(allowed, cycle, geom, thresholds=thresholds)
    assert forged.passed and guide_sterilization_diagnostics([forged])["passed"]
    object.__setattr__(forged, "resin_profile", resin)
    with pytest.raises(GuideSterilizationStepError, match="independent algebraic cross-check"):
        guide_sterilization_diagnostics([forged])
