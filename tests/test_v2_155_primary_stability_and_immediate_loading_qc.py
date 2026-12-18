"""V2-155 (BSP-M5-12) — Immediate-Loading Primary Stability (Clinician-Entered Insertion
Torque & ISQ), Cross-Arch Splinting Gate & Loading-Protocol QC Test Suite.

Covers:
1. Single-tooth unsplinted PASS (both), UNKNOWN (torque-only, ISQ-only) & multi-site rejection.
2. Full-arch All-on-4 splinted PASS & partial-arch splinted PASS.
3. Low primary insertion torque FAIL, excessive over-torque compression necrosis FAIL,
   low ISQ FAIL, low splinted mean torque FAIL.
4. Unilateral full-arch MISSING_BILATERAL_SPLINT_SUPPORT FAIL, insufficient splinted
   implant count FAIL, narrow cross-arch span FAIL.
5. Parafunction & major simultaneous graft contraindications FAIL (and caller-allowed opt-in).
6. Incomplete clinician measurements (empty sites & missing required torque/ISQ) ->
   UNKNOWN / INCOMPLETE_PRIMARY_STABILITY_DATA, plus fail-closed priority when combined with hard FAIL.
7. Strict F06 compliance: zero-echo rejection of "cbct_hu", "cbct_gv", "estimated_from_cbct",
   contradictory measurement sources, zero hardcoded defaults on ImmediateLoadingThresholds,
   and zero duplicated regexes (direct ivn.phi_f06_guard reuse).
8. 16x SE(3) 1000 mm invariance (< 1e-11), scale-aware ULP boundary (1e-9 * max(1, |thr|)),
   exact site-permutation invariance, and 1e200 coordinate overflow safety.
9. Numeric/container hardening: NaN/Inf/10**400/bool/np.bool_/EvilFloat/EvilInt/UserList/
   deque/EvilList/EvilTuple + NFC/NFD/NFKC duplicate site_id & case_id rejection.
10. Tamper-proof & monkeypatch-proof validation: forged PASS, dataclasses.replace,
    object.__setattr__ mutation, EvilStr values & __dict__ keys, subclass & class @property
    descriptor shadowing, monkeypatched validate() and ivn.phi_f06_guard.
11. Zero-echo PHI / DICOM / F06 / homoglyph / path / digit-run rejection + clean Vietnamese
    ("Hàm dưới: răng 46") allowlist across identifiers & diagnostics payloads.
12. ReviewGraph immutability, multi-case aggregation, allow_nan=False JSON, and
    real_lower / real_upper demo bundle smoke tests via get_real_bundle(case_key).
"""
from __future__ import annotations

from collections import UserList, deque
from copy import deepcopy
import dataclasses
import itertools
import json
import math
from pathlib import Path
import sys
from typing import Any, List, Optional, Tuple
import unicodedata

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SLICER_LIB_PARENT = _REPO_ROOT / "slicer" / "ImplantVN"
if str(_SLICER_LIB_PARENT) not in sys.path:
    sys.path.insert(0, str(_SLICER_LIB_PARENT))

import ivn.phi_f06_guard as guard_mod
import ivn.primary_stability_loading_qc as psl_mod
from ivn.primary_stability_loading_qc import (
    ALLOWED_LOADING_MODES,
    ALLOWED_MEASUREMENT_SOURCES,
    ALLOWED_PROTOCOL_CLASSES,
    ALLOWED_SIDES,
    ImmediateLoadingThresholds,
    PRIMARY_STABILITY_FAILURE_REASONS,
    PrimaryStabilityLoadingError,
    PrimaryStabilityLoadingQC,
    SitePrimaryStabilityMeasurement,
    evaluate_primary_stability_loading_qc,
)
from ivn.review import Artifact, ReviewGraph, _AuditLogList
from ImplantVNLib.logic.primary_stability_loading_step import (
    PrimaryStabilityLoadingStepError,
    primary_stability_loading_diagnostics,
)
from ImplantVNLib.logic.real_sample import get_real_bundle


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


class EvilReviewGraph(ReviewGraph):
    pass


def _default_test_thresholds(
    *,
    allow_parafunction: bool = False,
    allow_major_graft: bool = False,
) -> ImmediateLoadingThresholds:
    """Explicit test-local protocol thresholds (never hardcoded inside production modules)."""
    return ImmediateLoadingThresholds(
        min_single_site_torque_ncm=35.0,
        max_safe_torque_ncm=50.0,
        min_single_site_isq=65.0,
        min_splinted_site_torque_ncm=25.0,
        min_splinted_mean_torque_ncm=35.0,
        min_splinted_site_isq=60.0,
        min_splinted_implant_count=4,
        min_splinted_cross_arch_span_mm=20.0,
        allow_immediate_load_with_parafunction=allow_parafunction,
        allow_immediate_load_with_major_graft=allow_major_graft,
    )


def _all_on_4_sites(
    *,
    torques: Tuple[float, float, float, float] = (38.0, 42.0, 40.0, 36.0),
    isqs: Tuple[float, float, float, float] = (68.0, 72.0, 70.0, 66.0),
    sides: Tuple[str, str, str, str] = ("right", "right", "left", "left"),
    coords: Optional[Tuple[Tuple[float, float, float], ...]] = None,
) -> List[SitePrimaryStabilityMeasurement]:
    pts = coords or (
        (-18.0, -10.0, 0.0),
        (-8.0, -22.0, 1.0),
        (8.0, -22.0, 1.0),
        (18.0, -10.0, 0.0),
    )
    return [
        SitePrimaryStabilityMeasurement(
            site_id=f"IMP-{idx + 1}",
            platform_lps=pts[idx],
            side=sides[idx],
            measurement_source="clinician_both",
            insertion_torque_ncm=torques[idx],
            isq_value=isqs[idx],
        )
        for idx in range(4)
    ]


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


def _apply_se3(rot: np.ndarray, trans: np.ndarray, pt: Tuple[float, float, float]) -> Tuple[float, float, float]:
    out = rot @ np.asarray(pt, dtype=np.float64) + trans
    return (float(out[0]), float(out[1]), float(out[2]))


# =============================================================================
# 1. Single-Tooth Unsplinted & Splinted Full-Arch / Partial-Arch PASS Cases
# =============================================================================


def test_01_single_tooth_unsplinted_pass_and_modalities() -> None:
    th = _default_test_thresholds()
    s_both = SitePrimaryStabilityMeasurement(
        site_id="SITE-46",
        platform_lps=(-14.5, -18.2, 3.0),
        side="right",
        measurement_source="clinician_both",
        insertion_torque_ncm=40.0,
        isq_value=71.0,
    )
    qc = evaluate_primary_stability_loading_qc(
        [s_both],
        loading_mode="single_unsplinted",
        thresholds=th,
        case_id="LOD-46",
    )
    qc.validate()
    assert qc.status == "PASS"
    assert qc.passed is True
    assert qc.recommended_protocol_class == "IMMEDIATE_LOADING_CANDIDATE"
    assert qc.failure_reasons == ()
    assert qc.n_sites == 1
    assert qc.n_torque_measured == 1
    assert qc.n_isq_measured == 1
    assert qc.min_torque_ncm == 40.0
    assert qc.mean_torque_ncm == 40.0
    assert qc.max_torque_ncm == 40.0
    assert qc.min_isq == 71.0
    assert qc.mean_isq == 71.0
    assert qc.cross_arch_span_mm == 0.0
    assert qc.has_right_support is True
    assert qc.has_left_support is False
    assert qc.evidence_tier == "ESTIMATED"
    assert qc.review_mode == "draft_ai"
    assert qc.requires_doctor_confirmation is True
    assert qc.phi_free is True
    assert qc.clinician_measured_only is True

    # Torque-only record lacks a required measurement
    s_torque_only = SitePrimaryStabilityMeasurement(
        site_id="SITE-36",
        platform_lps=(15.0, -18.0, 2.5),
        side="left",
        measurement_source="clinician_torque_wrench",
        insertion_torque_ncm=38.0,
        isq_value=None,
    )
    qc_t = evaluate_primary_stability_loading_qc(
        [s_torque_only], loading_mode="single_unsplinted", thresholds=th, case_id="LOD-36"
    )
    assert qc_t.status == "UNKNOWN" and qc_t.passed is False
    assert qc_t.failure_reasons == ("INCOMPLETE_PRIMARY_STABILITY_DATA",)
    assert primary_stability_loading_diagnostics(qc_t)["overall_status"] == "UNKNOWN"
    assert qc_t.min_isq is None and qc_t.mean_isq is None
    assert qc_t.n_torque_measured == 1 and qc_t.n_isq_measured == 0

    # ISQ-only record lacks a required measurement
    s_isq_only = SitePrimaryStabilityMeasurement(
        site_id="SITE-11",
        platform_lps=(0.0, -28.0, 4.0),
        side="midline",
        measurement_source="clinician_rfa_isq",
        insertion_torque_ncm=None,
        isq_value=74.0,
    )
    qc_q = evaluate_primary_stability_loading_qc(
        [s_isq_only], loading_mode="single_unsplinted", thresholds=th, case_id="LOD-11"
    )
    assert qc_q.status == "UNKNOWN" and qc_q.passed is False
    assert qc_q.failure_reasons == ("INCOMPLETE_PRIMARY_STABILITY_DATA",)
    assert primary_stability_loading_diagnostics(qc_q)["overall_status"] == "UNKNOWN"
    assert qc_q.min_torque_ncm is None and qc_q.mean_torque_ncm is None and qc_q.max_torque_ncm is None
    assert qc_q.n_torque_measured == 0 and qc_q.n_isq_measured == 1

    # Passing 2 sites under single_unsplinted fails closed with error
    with pytest.raises(PrimaryStabilityLoadingError, match="SINGLE_UNSPLINTED"):
        evaluate_primary_stability_loading_qc(
            [s_both, s_torque_only], loading_mode="single_unsplinted", thresholds=th
        )


def test_02_full_arch_all_on_4_and_partial_arch_splinted_pass() -> None:
    th = _default_test_thresholds()
    sites = _all_on_4_sites()
    qc = evaluate_primary_stability_loading_qc(
        sites,
        loading_mode="splinted_full_arch",
        thresholds=th,
        case_id="ALLON4-MAND",
    )
    qc.validate()
    assert qc.status == "PASS"
    assert qc.passed is True
    assert qc.recommended_protocol_class == "IMMEDIATE_LOADING_CANDIDATE"
    assert qc.failure_reasons == ()
    assert qc.n_sites == 4
    assert qc.min_torque_ncm == 36.0
    assert qc.max_torque_ncm == 42.0
    assert qc.mean_torque_ncm == pytest.approx(39.0, abs=1e-12)
    assert qc.min_isq == 66.0
    assert qc.mean_isq == pytest.approx(69.0, abs=1e-12)
    assert qc.cross_arch_span_mm == pytest.approx(36.0, abs=1e-12)
    assert qc.has_left_support is True
    assert qc.has_right_support is True

    # Unilateral partial-arch splinted bridge (does NOT require bilateral left+right support)
    th_partial = ImmediateLoadingThresholds(
        min_single_site_torque_ncm=35.0,
        max_safe_torque_ncm=50.0,
        min_single_site_isq=65.0,
        min_splinted_site_torque_ncm=25.0,
        min_splinted_mean_torque_ncm=35.0,
        min_splinted_site_isq=60.0,
        min_splinted_implant_count=2,
        min_splinted_cross_arch_span_mm=12.0,
        allow_immediate_load_with_parafunction=False,
        allow_immediate_load_with_major_graft=False,
    )
    partial_sites = [
        SitePrimaryStabilityMeasurement("S44", (-14.0, -10.0, 0.0), "right", "clinician_both", 36.0, 68.0),
        SitePrimaryStabilityMeasurement("S47", (-18.0, 6.0, 0.0), "right", "clinician_both", 40.0, 72.0),
    ]
    qc_p = evaluate_primary_stability_loading_qc(
        partial_sites, loading_mode="splinted_partial_arch", thresholds=th_partial, case_id="PARTIAL-R"
    )
    assert qc_p.status == "PASS"
    assert qc_p.cross_arch_span_mm == pytest.approx(math.hypot(4.0, 16.0), abs=1e-12)
    assert qc_p.has_right_support is True and qc_p.has_left_support is False


# =============================================================================
# 2. Biomechanical & Clinical Failure Gates
# =============================================================================


def test_03_torque_isq_mean_torque_and_overtorque_compression_fail() -> None:
    th = _default_test_thresholds()

    # Low primary torque (single)
    low_t = SitePrimaryStabilityMeasurement("S46", (-12.0, -14.0, 0.0), "right", "clinician_both", 28.0, 70.0)
    qc_low = evaluate_primary_stability_loading_qc([low_t], loading_mode="single_unsplinted", thresholds=th)
    assert qc_low.status == "FAIL"
    assert qc_low.passed is False
    assert qc_low.recommended_protocol_class == "DELAYED_TWO_STAGE_RECOMMENDED"
    assert qc_low.failure_reasons == ("INSUFFICIENT_PRIMARY_TORQUE",)

    # Excessive over-torque cortical compression necrosis
    high_t = SitePrimaryStabilityMeasurement("S46", (-12.0, -14.0, 0.0), "right", "clinician_both", 62.0, 75.0)
    qc_high = evaluate_primary_stability_loading_qc([high_t], loading_mode="single_unsplinted", thresholds=th)
    assert qc_high.status == "FAIL"
    assert qc_high.recommended_protocol_class == "DELAYED_TWO_STAGE_RECOMMENDED"
    assert qc_high.failure_reasons == ("EXCESSIVE_INSERTION_TORQUE_COMPRESSION",)

    # Low ISQ stability
    low_q = SitePrimaryStabilityMeasurement("S46", (-12.0, -14.0, 0.0), "right", "clinician_both", 40.0, 58.0)
    qc_isq = evaluate_primary_stability_loading_qc([low_q], loading_mode="single_unsplinted", thresholds=th)
    assert qc_isq.status == "FAIL"
    assert qc_isq.failure_reasons == ("INSUFFICIENT_ISQ_STABILITY",)

    # Splinted arch where every individual site meets min_splinted_site_torque (25)
    # YET arch mean torque (28.0) < min_splinted_mean_torque_ncm (35.0)
    low_mean_sites = _all_on_4_sites(torques=(26.0, 28.0, 28.0, 30.0), isqs=(66.0, 68.0, 67.0, 65.0))
    qc_mean = evaluate_primary_stability_loading_qc(
        low_mean_sites, loading_mode="splinted_full_arch", thresholds=th
    )
    assert qc_mean.status == "FAIL"
    assert qc_mean.mean_torque_ncm == pytest.approx(28.0, abs=1e-12)
    assert qc_mean.failure_reasons == ("SPLINTED_MEAN_TORQUE_INSUFFICIENT",)


def test_04_unilateral_full_arch_span_count_and_contraindications_fail() -> None:
    th = _default_test_thresholds()

    # Unilateral full-arch (4 right-side implants, wide span, adequate torque/ISQ) -> MISSING_BILATERAL_SPLINT_SUPPORT
    unilateral_sites = _all_on_4_sites(
        sides=("right", "right", "right", "midline"),
        coords=((-22.0, 0.0, 0.0), (-15.0, -12.0, 0.0), (-8.0, -20.0, 0.0), (0.0, -24.0, 0.0)),
    )
    qc_uni = evaluate_primary_stability_loading_qc(
        unilateral_sites, loading_mode="splinted_full_arch", thresholds=th
    )
    assert qc_uni.status == "FAIL"
    assert qc_uni.recommended_protocol_class == "DELAYED_TWO_STAGE_RECOMMENDED"
    assert qc_uni.failure_reasons == ("MISSING_BILATERAL_SPLINT_SUPPORT",)

    # Narrow cross-arch span (max pairwise distance = 14.0 mm < 20.0 mm)
    narrow_sites = _all_on_4_sites(
        coords=((-7.0, 0.0, 0.0), (-3.0, -4.0, 0.0), (3.0, -4.0, 0.0), (7.0, 0.0, 0.0))
    )
    qc_narrow = evaluate_primary_stability_loading_qc(
        narrow_sites, loading_mode="splinted_full_arch", thresholds=th
    )
    assert qc_narrow.status == "FAIL"
    assert qc_narrow.cross_arch_span_mm == pytest.approx(14.0, abs=1e-12)
    assert qc_narrow.failure_reasons == ("CROSS_ARCH_SPLINT_SPAN_INSUFFICIENT",)

    # Insufficient splinted implant count (3 < 4, even with bilateral 36 mm span)
    qc_cnt = evaluate_primary_stability_loading_qc(
        _all_on_4_sites()[:3], loading_mode="splinted_full_arch", thresholds=th
    )
    assert qc_cnt.status == "FAIL"
    assert qc_cnt.failure_reasons == ("INSUFFICIENT_SPLINTED_IMPLANT_COUNT",)

    # Parafunction & major simultaneous graft contraindications
    s_para = SitePrimaryStabilityMeasurement(
        "S46", (-12.0, -14.0, 0.0), "right", "clinician_both", 42.0, 72.0,
        has_uncontrolled_parafunction=True, requires_major_simultaneous_graft=False,
    )
    qc_para = evaluate_primary_stability_loading_qc([s_para], loading_mode="single_unsplinted", thresholds=th)
    assert qc_para.status == "FAIL"
    assert qc_para.failure_reasons == ("PARAFUNCTION_CONTRAINDICATION",)

    s_graft = SitePrimaryStabilityMeasurement(
        "S21", (2.0, -25.0, 0.0), "left", "clinician_both", 42.0, 72.0,
        has_uncontrolled_parafunction=False, requires_major_simultaneous_graft=True,
    )
    qc_graft = evaluate_primary_stability_loading_qc([s_graft], loading_mode="single_unsplinted", thresholds=th)
    assert qc_graft.status == "FAIL"
    assert qc_graft.failure_reasons == ("MAJOR_GRAFT_CONTRAINDICATION",)

    # Caller explicitly allowing parafunction & major graft permits PASS
    th_allow = _default_test_thresholds(allow_parafunction=True, allow_major_graft=True)
    s_both_flags = SitePrimaryStabilityMeasurement(
        "S14", (-10.0, -16.0, 0.0), "right", "clinician_both", 42.0, 72.0,
        has_uncontrolled_parafunction=True, requires_major_simultaneous_graft=True,
    )
    qc_ok = evaluate_primary_stability_loading_qc(
        [s_both_flags], loading_mode="single_unsplinted", thresholds=th_allow
    )
    assert qc_ok.status == "PASS" and qc_ok.failure_reasons == ()


def test_05_incomplete_measurements_unknown_and_fail_closed_priority() -> None:
    th = _default_test_thresholds()

    # Empty site list -> UNKNOWN / INCOMPLETE_PRIMARY_STABILITY_DATA
    qc_empty = evaluate_primary_stability_loading_qc([], loading_mode="splinted_full_arch", thresholds=th)
    qc_empty.validate()
    assert qc_empty.status == "UNKNOWN"
    assert qc_empty.passed is False
    assert qc_empty.recommended_protocol_class == "UNKNOWN"
    assert qc_empty.failure_reasons == ("INCOMPLETE_PRIMARY_STABILITY_DATA",)
    assert qc_empty.min_torque_ncm is None and qc_empty.min_isq is None
    assert qc_empty.cross_arch_span_mm == 0.0

    # Declared clinician_both with missing ISQ but acceptable torque -> UNKNOWN
    s_missing_isq = SitePrimaryStabilityMeasurement(
        "S46", (-12.0, -14.0, 0.0), "right", "clinician_both", 40.0, None
    )
    qc_unk = evaluate_primary_stability_loading_qc([s_missing_isq], loading_mode="single_unsplinted", thresholds=th)
    assert qc_unk.status == "UNKNOWN"
    assert qc_unk.recommended_protocol_class == "UNKNOWN"
    assert qc_unk.failure_reasons == ("INCOMPLETE_PRIMARY_STABILITY_DATA",)

    # Declared clinician_torque_wrench with missing torque -> UNKNOWN
    s_missing_t = SitePrimaryStabilityMeasurement(
        "S45", (-12.0, -14.0, 0.0), "right", "clinician_torque_wrench", None, None
    )
    qc_unk_t = evaluate_primary_stability_loading_qc([s_missing_t], loading_mode="single_unsplinted", thresholds=th)
    assert qc_unk_t.status == "UNKNOWN" and qc_unk_t.failure_reasons == ("INCOMPLETE_PRIMARY_STABILITY_DATA",)

    # Declared clinician_rfa_isq with missing ISQ -> UNKNOWN
    s_missing_q = SitePrimaryStabilityMeasurement(
        "S44", (-12.0, -14.0, 0.0), "right", "clinician_rfa_isq", None, None
    )
    qc_unk_q = evaluate_primary_stability_loading_qc([s_missing_q], loading_mode="single_unsplinted", thresholds=th)
    assert qc_unk_q.status == "UNKNOWN" and qc_unk_q.failure_reasons == ("INCOMPLETE_PRIMARY_STABILITY_DATA",)

    # Hard failure + incomplete measurement MUST stay FAIL / DELAYED_TWO_STAGE_RECOMMENDED (never downgraded to UNKNOWN)
    s_bad_and_missing = SitePrimaryStabilityMeasurement(
        "S46", (-12.0, -14.0, 0.0), "right", "clinician_both", 18.0, None
    )
    qc_fail = evaluate_primary_stability_loading_qc(
        [s_bad_and_missing], loading_mode="single_unsplinted", thresholds=th
    )
    assert qc_fail.status == "FAIL"
    assert qc_fail.recommended_protocol_class == "DELAYED_TWO_STAGE_RECOMMENDED"
    assert qc_fail.failure_reasons == ("INSUFFICIENT_PRIMARY_TORQUE", "INCOMPLETE_PRIMARY_STABILITY_DATA")


# =============================================================================
# 3. Strict F06 Compliance, Zero Hardcoded Defaults & Canonical Guard Reuse
# =============================================================================


@pytest.mark.parametrize(
    "bad_source",
    [
        "cbct_hu",
        "cbct_gv",
        "estimated_from_cbct",
        "CBCT_HOUNSFIELD",
        "misch_d2",
        "ai_predicted",
        "auto_bone_density",
        "",
        "PatientName=JohnDoe",
        EvilStr("clinician_both"),
    ],
)
def test_06_f06_rejects_cbct_or_non_clinician_sources_with_zero_echo(bad_source: Any) -> None:
    with pytest.raises(PrimaryStabilityLoadingError) as exc_info:
        SitePrimaryStabilityMeasurement(
            site_id="S46",
            platform_lps=(0.0, 0.0, 0.0),
            side="right",
            measurement_source=bad_source,
            insertion_torque_ncm=40.0,
            isq_value=70.0,
        )
    msg = str(exc_info.value)
    if str(bad_source):
        assert str(bad_source) not in msg


def test_07_contradictory_sources_zero_defaults_and_zero_duplicated_regexes() -> None:
    # Torque-only source cannot carry an ISQ value, and ISQ-only source cannot carry torque
    with pytest.raises(PrimaryStabilityLoadingError, match="CONTRADICTS_MEASUREMENT_SOURCE"):
        SitePrimaryStabilityMeasurement("S46", (0.0, 0.0, 0.0), "right", "clinician_torque_wrench", 40.0, 70.0)
    with pytest.raises(PrimaryStabilityLoadingError, match="CONTRADICTS_MEASUREMENT_SOURCE"):
        SitePrimaryStabilityMeasurement("S46", (0.0, 0.0, 0.0), "right", "clinician_rfa_isq", 40.0, 70.0)

    # Zero hardcoded clinical defaults on ImmediateLoadingThresholds
    for f in dataclasses.fields(ImmediateLoadingThresholds):
        assert f.default is dataclasses.MISSING
        assert f.default_factory is dataclasses.MISSING
    with pytest.raises(TypeError):
        ImmediateLoadingThresholds()  # type: ignore[call-arg]

    # Exact closed failure enum & zero duplicated regexes in both new modules
    assert PRIMARY_STABILITY_FAILURE_REASONS == (
        "INSUFFICIENT_PRIMARY_TORQUE",
        "EXCESSIVE_INSERTION_TORQUE_COMPRESSION",
        "INSUFFICIENT_ISQ_STABILITY",
        "SPLINTED_MEAN_TORQUE_INSUFFICIENT",
        "INSUFFICIENT_SPLINTED_IMPLANT_COUNT",
        "CROSS_ARCH_SPLINT_SPAN_INSUFFICIENT",
        "MISSING_BILATERAL_SPLINT_SUPPORT",
        "DEGENERATE_FULL_ARCH_SUPPORT",
        "PARAFUNCTION_CONTRAINDICATION",
        "MAJOR_GRAFT_CONTRAINDICATION",
        "INCOMPLETE_PRIMARY_STABILITY_DATA",
    )
    assert ALLOWED_SIDES == frozenset({"left", "right", "midline"})
    assert ALLOWED_MEASUREMENT_SOURCES == frozenset(
        {"clinician_torque_wrench", "clinician_rfa_isq", "clinician_both"}
    )
    assert ALLOWED_LOADING_MODES == frozenset(
        {"single_unsplinted", "splinted_partial_arch", "splinted_full_arch"}
    )
    assert ALLOWED_PROTOCOL_CLASSES == frozenset(
        {"IMMEDIATE_LOADING_CANDIDATE", "DELAYED_TWO_STAGE_RECOMMENDED", "UNKNOWN"}
    )
    assert "re" not in psl_mod.__dict__
    core_src = (_REPO_ROOT / "ivn" / "primary_stability_loading_qc.py").read_text(encoding="utf-8")
    step_src = (
        _SLICER_LIB_PARENT / "ImplantVNLib" / "logic" / "primary_stability_loading_step.py"
    ).read_text(encoding="utf-8")
    assert "import re" not in core_src and "import re" not in step_src
    assert "from ivn.phi_f06_guard import" in core_src and "from ivn.phi_f06_guard import" in step_src


# =============================================================================
# 4. 16x SE(3) 1000 mm Invariance, ULP Boundary, Permutation & 1e200 Safety
# =============================================================================


def test_08_se3_1000mm_16_seeds_permutation_ulp_boundary_and_1e200_safety() -> None:
    th = _default_test_thresholds()
    base_sites = _all_on_4_sites(
        torques=(35.1, 41.7, 37.3, 44.9),
        isqs=(65.3, 72.8, 68.1, 70.4),
    )
    base_qc = evaluate_primary_stability_loading_qc(
        base_sites, loading_mode="splinted_full_arch", thresholds=th, case_id="SE3-BASE"
    )
    assert base_qc.status == "PASS"

    # 16 independent random SE(3) transforms with 1000 mm translation
    for seed in range(16):
        rot, trans = _random_se3(15500 + seed, t_norm=1000.0)
        moved = [
            SitePrimaryStabilityMeasurement(
                site_id=s.site_id,
                platform_lps=_apply_se3(rot, trans, s.platform_lps),
                side=s.side,
                measurement_source=s.measurement_source,
                insertion_torque_ncm=s.insertion_torque_ncm,
                isq_value=s.isq_value,
            )
            for s in base_sites
        ]
        moved_qc = evaluate_primary_stability_loading_qc(
            moved, loading_mode="splinted_full_arch", thresholds=th, case_id="SE3-BASE"
        )
        assert moved_qc.status == base_qc.status
        assert moved_qc.failure_reasons == base_qc.failure_reasons
        assert abs(moved_qc.cross_arch_span_mm - base_qc.cross_arch_span_mm) < 1e-11
        assert moved_qc.mean_torque_ncm == base_qc.mean_torque_ncm
        assert moved_qc.mean_isq == base_qc.mean_isq

    # All 24 site permutations produce bit-for-bit identical aggregates and failure reasons
    for perm in itertools.permutations(base_sites):
        p_qc = evaluate_primary_stability_loading_qc(
            list(perm), loading_mode="splinted_full_arch", thresholds=th, case_id="PERM"
        )
        assert p_qc.cross_arch_span_mm == base_qc.cross_arch_span_mm
        assert p_qc.mean_torque_ncm == base_qc.mean_torque_ncm
        assert p_qc.mean_isq == base_qc.mean_isq
        assert p_qc.failure_reasons == base_qc.failure_reasons
        assert p_qc.status == base_qc.status

    # Scale-aware ULP boundary: 1e-9 * max(1.0, abs(thr))
    # Inside ULP tolerance at min_torque=35.0 (tol=3.5e-8) and max_torque=50.0 (tol=5.0e-8) -> PASS
    s_edge_pass = SitePrimaryStabilityMeasurement(
        "S-EDGE-P", (0.0, 0.0, 0.0), "right", "clinician_both", 35.0 - 1e-11, 65.0 - 1e-11
    )
    assert (
        evaluate_primary_stability_loading_qc([s_edge_pass], loading_mode="single_unsplinted", thresholds=th).status
        == "PASS"
    )
    s_edge_hi_pass = SitePrimaryStabilityMeasurement(
        "S-EDGE-HP", (0.0, 0.0, 0.0), "right", "clinician_both", 50.0 + 1e-11, 70.0
    )
    assert (
        evaluate_primary_stability_loading_qc([s_edge_hi_pass], loading_mode="single_unsplinted", thresholds=th).status
        == "PASS"
    )
    # Outside ULP tolerance -> FAIL
    s_edge_fail = SitePrimaryStabilityMeasurement(
        "S-EDGE-F", (0.0, 0.0, 0.0), "right", "clinician_both", 35.0 - 1e-6, 65.0 - 1e-6
    )
    qc_ef = evaluate_primary_stability_loading_qc([s_edge_fail], loading_mode="single_unsplinted", thresholds=th)
    assert qc_ef.status == "FAIL"
    assert qc_ef.failure_reasons == ("INSUFFICIENT_PRIMARY_TORQUE", "INSUFFICIENT_ISQ_STABILITY")

    s_edge_hi_fail = SitePrimaryStabilityMeasurement(
        "S-EDGE-HF", (0.0, 0.0, 0.0), "right", "clinician_both", 50.0 + 1e-6, 70.0
    )
    qc_ehf = evaluate_primary_stability_loading_qc([s_edge_hi_fail], loading_mode="single_unsplinted", thresholds=th)
    assert qc_ehf.status == "FAIL"
    assert qc_ehf.failure_reasons == ("EXCESSIVE_INSERTION_TORQUE_COMPRESSION",)

    # Exact cross-arch span threshold boundary (20.0 mm) stays PASS under 16x SE(3) 1000 mm
    edge_span_sites = _all_on_4_sites(
        coords=((-10.0, 0.0, 0.0), (-4.0, -6.0, 0.0), (4.0, -6.0, 0.0), (10.0, 0.0, 0.0))
    )
    for seed in range(16):
        rot, trans = _random_se3(15600 + seed, t_norm=1000.0)
        moved_edge = [
            SitePrimaryStabilityMeasurement(
                s.site_id, _apply_se3(rot, trans, s.platform_lps), s.side, s.measurement_source,
                s.insertion_torque_ncm, s.isq_value,
            )
            for s in edge_span_sites
        ]
        qc_me = evaluate_primary_stability_loading_qc(
            moved_edge, loading_mode="splinted_full_arch", thresholds=th, case_id="EDGE-SE3"
        )
        assert qc_me.status == "PASS"
        assert abs(qc_me.cross_arch_span_mm - 20.0) < 1e-11

    # 1e200 coordinate safety (scale-guarded norm never overflows to inf)
    big = 1e200
    huge_sites = _all_on_4_sites(
        coords=((0.0, 0.0, 0.0), (big, 0.0, 0.0), (big, big, 0.0), (big, big, big))
    )
    qc_huge = evaluate_primary_stability_loading_qc(
        huge_sites, loading_mode="splinted_full_arch", thresholds=th, case_id="HUGE-1E200"
    )
    assert qc_huge.status == "PASS"
    assert math.isfinite(qc_huge.cross_arch_span_mm)
    assert qc_huge.cross_arch_span_mm == pytest.approx(math.sqrt(3.0) * big, rel=1e-12)
    diag_huge = primary_stability_loading_diagnostics(qc_huge, case_tag="HUGE-1E200")
    json.dumps(diag_huge, allow_nan=False)

    # Pairwise difference overflow (-1e308 to +1e308) fails closed cleanly
    ov_sites = _all_on_4_sites(
        coords=((-1e308, 0.0, 0.0), (1e308, 0.0, 0.0), (0.0, 10.0, 0.0), (0.0, -10.0, 0.0))
    )
    with pytest.raises(PrimaryStabilityLoadingError, match="OVERFLOW"):
        evaluate_primary_stability_loading_qc(ov_sites, loading_mode="splinted_full_arch", thresholds=th)


# =============================================================================
# 5. Numeric, Container & NFC/NFD/NFKC Duplicate Hardening
# =============================================================================


def test_09_numeric_container_and_unicode_duplicate_hardening() -> None:
    th = _default_test_thresholds()

    # Reject NaN, Inf, 10**400, bool, np.bool_, EvilFloat, EvilInt, non-positive torque, out-of-range ISQ
    for bad_t in (float("nan"), float("inf"), float("-inf"), 0.0, -5.0, True, np.bool_(True), 10**400, EvilFloat(40.0), EvilInt(40)):
        with pytest.raises(PrimaryStabilityLoadingError):
            SitePrimaryStabilityMeasurement("S46", (0.0, 0.0, 0.0), "right", "clinician_torque_wrench", bad_t, None)  # type: ignore[arg-type]

    for bad_q in (float("nan"), float("inf"), 0.0, -1.0, 100.1, True, np.bool_(True), 10**400, EvilFloat(70.0)):
        with pytest.raises(PrimaryStabilityLoadingError):
            SitePrimaryStabilityMeasurement("S46", (0.0, 0.0, 0.0), "right", "clinician_rfa_isq", None, bad_q)  # type: ignore[arg-type]

    # Reject UserList, deque, EvilList, EvilTuple, bool array for platform_lps
    for bad_vec in (
        UserList([0.0, 0.0, 0.0]),
        deque([0.0, 0.0, 0.0]),
        EvilList([0.0, 0.0, 0.0]),
        EvilTuple((0.0, 0.0, 0.0)),
        np.array([True, False, True], dtype=np.bool_),
        (True, 0.0, 0.0),
        (10**400, 0.0, 0.0),
        (1.0, 2.0),
    ):
        with pytest.raises(PrimaryStabilityLoadingError):
            SitePrimaryStabilityMeasurement("S46", bad_vec, "right", "clinician_torque_wrench", 40.0, None)  # type: ignore[arg-type]

    # Accept concrete NumPy numeric scalars & 1D float64 ndarray
    s_np = SitePrimaryStabilityMeasurement(
        "S46",
        np.array([-12.0, -14.0, 1.0], dtype=np.float64),  # type: ignore[arg-type]
        "right",
        "clinician_both",
        np.float64(40.0),  # type: ignore[arg-type]
        np.float32(72.0),  # type: ignore[arg-type]
    )
    assert type(s_np.insertion_torque_ncm) is float and type(s_np.isq_value) is float
    assert type(s_np.platform_lps) is tuple and all(type(c) is float for c in s_np.platform_lps)

    # Reject bad sequence wrappers for sites
    for bad_seq in (UserList([s_np]), deque([s_np]), EvilList([s_np]), EvilTuple((s_np,)), "S46", {"a": s_np}):
        with pytest.raises(PrimaryStabilityLoadingError):
            evaluate_primary_stability_loading_qc(bad_seq, loading_mode="single_unsplinted", thresholds=th)  # type: ignore[arg-type]

    # Reject invalid threshold orderings & bool count
    with pytest.raises(PrimaryStabilityLoadingError):
        ImmediateLoadingThresholds(60.0, 50.0, 65.0, 25.0, 35.0, 60.0, 4, 20.0, False, False)
    with pytest.raises(PrimaryStabilityLoadingError):
        ImmediateLoadingThresholds(35.0, 50.0, 65.0, 40.0, 35.0, 60.0, 4, 20.0, False, False)
    with pytest.raises(PrimaryStabilityLoadingError):
        ImmediateLoadingThresholds(35.0, 50.0, 65.0, 25.0, 35.0, 60.0, True, 20.0, False, False)  # type: ignore[arg-type]
    with pytest.raises(PrimaryStabilityLoadingError):
        ImmediateLoadingThresholds(35.0, 50.0, 65.0, 25.0, 35.0, 60.0, 1, 20.0, False, False)

    # NFC vs NFD and NFKC duplicate site_id rejection
    nfc_id = unicodedata.normalize("NFC", "Hàm dưới: răng 46")
    nfd_id = unicodedata.normalize("NFD", "Hàm dưới: răng 46")
    assert nfc_id != nfd_id
    s_nfc = SitePrimaryStabilityMeasurement(nfc_id, (-15.0, 0.0, 0.0), "right", "clinician_both", 40.0, 70.0)
    s_nfd = SitePrimaryStabilityMeasurement(nfd_id, (15.0, 0.0, 0.0), "left", "clinician_both", 40.0, 70.0)
    with pytest.raises(PrimaryStabilityLoadingError, match="DUPLICATE_SITE_ID"):
        evaluate_primary_stability_loading_qc([s_nfc, s_nfd], loading_mode="splinted_partial_arch", thresholds=th)

    s_ascii = SitePrimaryStabilityMeasurement("SITE2", (-15.0, 0.0, 0.0), "right", "clinician_both", 40.0, 70.0)
    s_nfkc = SitePrimaryStabilityMeasurement("SITE\u00b2", (15.0, 0.0, 0.0), "left", "clinician_both", 40.0, 70.0)
    with pytest.raises(PrimaryStabilityLoadingError, match="DUPLICATE_SITE_ID"):
        evaluate_primary_stability_loading_qc([s_ascii, s_nfkc], loading_mode="splinted_partial_arch", thresholds=th)

    # NFC vs NFD duplicate case_id rejection in multi-case diagnostics
    qc_c1 = evaluate_primary_stability_loading_qc([s_nfc], loading_mode="single_unsplinted", thresholds=th, case_id=nfc_id)
    qc_c2 = evaluate_primary_stability_loading_qc([s_nfd], loading_mode="single_unsplinted", thresholds=th, case_id=nfd_id)
    with pytest.raises(PrimaryStabilityLoadingStepError, match="DUPLICATE_CASE_ID"):
        primary_stability_loading_diagnostics([qc_c1, qc_c2], case_tag="MULTI")


# =============================================================================
# 6. Tamper-Proof & Monkeypatch-Proof Validation
# =============================================================================


def test_10_forged_pass_replace_evilstr_property_subclass_and_monkeypatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    th = _default_test_thresholds()
    bad_site = SitePrimaryStabilityMeasurement("S46", (-12.0, -14.0, 0.0), "right", "clinician_both", 15.0, 52.0)
    qc_fail = evaluate_primary_stability_loading_qc([bad_site], loading_mode="single_unsplinted", thresholds=th)
    assert qc_fail.status == "FAIL"

    # 1. dataclasses.replace forged PASS rejected immediately in __post_init__
    with pytest.raises(PrimaryStabilityLoadingError):
        dataclasses.replace(
            qc_fail,
            status="PASS",
            passed=True,
            recommended_protocol_class="IMMEDIATE_LOADING_CANDIDATE",
            failure_reasons=(),
        )

    # 2. object.__setattr__ forged PASS rejected by BOTH .validate() AND diagnostics()
    forged = deepcopy(qc_fail)
    object.__setattr__(forged, "status", "PASS")
    object.__setattr__(forged, "passed", True)
    object.__setattr__(forged, "recommended_protocol_class", "IMMEDIATE_LOADING_CANDIDATE")
    object.__setattr__(forged, "failure_reasons", ())
    with pytest.raises(PrimaryStabilityLoadingError):
        forged.validate()
    with pytest.raises(PrimaryStabilityLoadingStepError):
        primary_stability_loading_diagnostics(forged)

    # 3. Monkeypatching PrimaryStabilityLoadingQC.validate to a no-op STILL cannot bypass diagnostics()
    monkeypatch.setattr(PrimaryStabilityLoadingQC, "validate", lambda self: None)
    with pytest.raises(PrimaryStabilityLoadingStepError):
        primary_stability_loading_diagnostics(forged)

    # 4. Monkeypatching ivn.phi_f06_guard.validate_clean_identifier STILL cannot sneak PHI through either module
    monkeypatch.setattr(guard_mod, "validate_clean_identifier", lambda v, **kw: v)
    with pytest.raises(PrimaryStabilityLoadingError):
        SitePrimaryStabilityMeasurement(
            "PatientName=NguyenVanA", (0.0, 0.0, 0.0), "right", "clinician_torque_wrench", 40.0, None
        )
    good_qc = evaluate_primary_stability_loading_qc(
        [SitePrimaryStabilityMeasurement("S46", (0.0, 0.0, 0.0), "right", "clinician_both", 40.0, 70.0)],
        loading_mode="single_unsplinted",
        thresholds=th,
    )
    with pytest.raises(PrimaryStabilityLoadingStepError):
        primary_stability_loading_diagnostics(good_qc, case_tag="PatientID=99999")

    # 5. Nested site/threshold/flag tampering & EvilStr values / __dict__ keys
    for attr_name, bad_val in (
        ("case_id", EvilStr("LOD-46")),
        ("status", EvilStr("PASS")),
        ("cross_arch_span_mm", 99.0),
        ("clinician_measured_only", False),
        ("requires_doctor_confirmation", False),
        ("evidence_tier", "VERIFIED"),
        ("review_mode", "approved"),
        ("phi_free", False),
    ):
        t_obj = deepcopy(good_qc)
        object.__setattr__(t_obj, attr_name, bad_val)
        with pytest.raises(PrimaryStabilityLoadingStepError):
            primary_stability_loading_diagnostics(t_obj)

    t_site_src = deepcopy(good_qc)
    object.__setattr__(t_site_src.sites[0], "measurement_source", "cbct_hu")
    with pytest.raises(PrimaryStabilityLoadingStepError):
        primary_stability_loading_diagnostics(t_site_src)

    t_site_tq = deepcopy(good_qc)
    object.__setattr__(t_site_tq.sites[0], "insertion_torque_ncm", 10.0)
    with pytest.raises(PrimaryStabilityLoadingStepError):
        primary_stability_loading_diagnostics(t_site_tq)

    t_thr = deepcopy(good_qc)
    object.__setattr__(t_thr.thresholds, "min_single_site_torque_ncm", 49.0)
    with pytest.raises(PrimaryStabilityLoadingStepError):
        primary_stability_loading_diagnostics(t_thr)

    tampered_dict = deepcopy(good_qc)
    raw_d = object.__getattribute__(tampered_dict, "__dict__")
    raw_d.pop("case_id")
    raw_d[EvilStr("case_id")] = "LOD-46"
    with pytest.raises(PrimaryStabilityLoadingStepError):
        primary_stability_loading_diagnostics(tampered_dict)

    # 6. Subclass & @property descriptor shadowing
    class SubQC(PrimaryStabilityLoadingQC):
        @property
        def status(self) -> str:  # type: ignore[override]
            return "PASS"

    sub_inst = object.__new__(SubQC)
    object.__getattribute__(sub_inst, "__dict__").update(object.__getattribute__(good_qc, "__dict__"))
    with pytest.raises(PrimaryStabilityLoadingStepError):
        primary_stability_loading_diagnostics(sub_inst)

    # Class-level @property attached directly on PrimaryStabilityLoadingQC
    monkeypatch.setattr(PrimaryStabilityLoadingQC, "status", property(lambda self: "PASS"), raising=False)
    with pytest.raises(PrimaryStabilityLoadingStepError):
        primary_stability_loading_diagnostics(good_qc)


# =============================================================================
# 7. Zero-Echo PHI / DICOM / F06 & Clean Vietnamese Allowlist
# =============================================================================


_LOADING_MARKERS = (
    "0x0002|0x0003", "0x3006,0x0024", "(0x0002,0x0003)", "(0002,0003)",
    "(3006,0024)", "0002|0003", "3006,0024", "0X3006 : 0X00AF", "0002_0x0003",
    "0x00020003", "0x0010|0x0020", "sitehu", "sitehu_850", "jawhu_850",
    "cresthu_850", "barhu_850", "archhu", "copinghu", "jawgv", "ridgegv-123",
    "x.a.m_850", "R46Xam850",
)


@pytest.mark.parametrize(
    "bad_id",
    [
        *_LOADING_MARKERS,
        *(f"0x00{group}|0x00ab" for group in ("08", "10", "12", "16", "18", "20", "28", "32", "38", "40", "42")),
        "PatientName:NguyenVanA",
        "PatientID=12345",
        "PatientBirthDate=19850412",
        "AccessionNumber-Q7",
        "StudyID-Q7",
        "OtherPatientNames=Anon",
        "Hounsfield_850",
        "HU_CALIBRATED",
        "SITEHU850",
        "sitehu=850",
        "D2Bone",
        "caseD5BONE",
        "(0002,0003)=X",
        "(3006,0024)=X",
        "(3006, A0f3)",
        "0002|abcd",
        "(7FE0,0010)",
        "H.U.",
        "Misch_D2",
        "Lekholm-Zarb",
        "bone_density_high",
        "GV_850",
        "doc@clinic.vn",
        "0912-345-678",
        "123-45-6789",
        "1234567890123",
        "C:\\Patients\\case1",
        "/Users/alice/case1",
        "SITE\u200b46",
        "SITE\u202e46",
        "\u0410BC-46",  # Cyrillic A homoglyph
        EvilStr("LOD-46"),
    ],
)
def test_11_phi_dicom_f06_zero_echo_rejection(bad_id: Any) -> None:
    th = _default_test_thresholds()
    with pytest.raises(PrimaryStabilityLoadingError) as exc_site:
        SitePrimaryStabilityMeasurement(bad_id, (0.0, 0.0, 0.0), "right", "clinician_torque_wrench", 40.0, None)
    if str(bad_id):
        assert str(bad_id) not in str(exc_site.value)

    good_site = SitePrimaryStabilityMeasurement("S46", (0.0, 0.0, 0.0), "right", "clinician_both", 40.0, 70.0)
    with pytest.raises(PrimaryStabilityLoadingError) as exc_case:
        evaluate_primary_stability_loading_qc([good_site], loading_mode="single_unsplinted", thresholds=th, case_id=bad_id)
    if str(bad_id):
        assert str(bad_id) not in str(exc_case.value)

    good_qc = evaluate_primary_stability_loading_qc([good_site], loading_mode="single_unsplinted", thresholds=th)
    with pytest.raises(PrimaryStabilityLoadingStepError) as exc_tag:
        primary_stability_loading_diagnostics(good_qc, case_tag=bad_id)
    if str(bad_id):
        assert str(bad_id) not in str(exc_tag.value)


@pytest.mark.parametrize("label", [
    "khu_1", "thu_2", "phu_1", "nhu_1", "chu_vi_1", "thu_nghiem_1", "Răng-11", "ARCH-U1", "exam_123",
])
def test_loading_clean_labels_survive_all_three_fields(label):
    site = dataclasses.replace(_all_on_4_sites()[0], site_id=label)
    qc = evaluate_primary_stability_loading_qc(
        [site], loading_mode="single_unsplinted", thresholds=_default_test_thresholds(), case_id=label
    )
    diag = primary_stability_loading_diagnostics(qc, case_tag=label)
    case = diag["cases"][0]
    assert diag["overall_status"] == "PASS"
    assert diag["case_tag"] == case["case_id"] == case["sites"][0]["site_id"] == label


def test_loading_markers_remain_bound_after_import(monkeypatch):
    qc = _full_arch(_all_on_4_sites())
    monkeypatch.setattr(psl_mod, "_LOADING_ID_MARKER", None)
    monkeypatch.setattr(psl_mod, "_LOADING_COMPOUND_MARKER", None)
    for marker in ("0x0002|0x0003", "jawhu_850"):
        with pytest.raises(PrimaryStabilityLoadingError) as ingress:
            dataclasses.replace(qc.sites[0], site_id=marker)
        with pytest.raises(PrimaryStabilityLoadingStepError) as export:
            primary_stability_loading_diagnostics(qc, case_tag=marker)
        assert marker not in str(ingress.value) and marker not in str(export.value)


def test_12_clean_vietnamese_identifiers_and_review_graph_immutability() -> None:
    th = _default_test_thresholds()
    s_vi = SitePrimaryStabilityMeasurement(
        site_id="Hàm dưới: răng 46",
        platform_lps=(-15.0, -18.0, 2.0),
        side="right",
        measurement_source="clinician_both",
        insertion_torque_ncm=42.0,
        isq_value=73.0,
    )
    qc_vi = evaluate_primary_stability_loading_qc(
        [s_vi],
        loading_mode="single_unsplinted",
        thresholds=th,
        case_id="Hàm dưới: răng 46",
    )

    rg = ReviewGraph()
    rg.add(Artifact("arch_lower_mesh", "mesh"))
    snap = deepcopy((rg.a, rg.log))

    diag = primary_stability_loading_diagnostics(
        qc_vi,
        case_tag="Hàm dưới: răng 46",
        review_graph=rg,
    )
    assert (rg.a, rg.log) == snap
    assert diag["overall_status"] == "PASS"
    assert diag["overall_protocol_class"] == "IMMEDIATE_LOADING_CANDIDATE"
    assert diag["evidence_tier"] == "ESTIMATED"
    assert diag["review_mode"] == "draft_ai"
    assert diag["requires_doctor_confirmation"] is True
    assert diag["phi_free"] is True
    assert diag["clinician_measured_only"] is True
    assert diag["review_graph_attached"] is True
    assert diag["review_graph_mutated"] is False
    assert diag["cases"][0]["sites"][0]["site_id"] == "Hàm dưới: răng 46"
    serialized = json.dumps(diag, allow_nan=False, ensure_ascii=False)
    assert "Hàm dưới: răng 46" in serialized

    # Reject forged ReviewGraph subclass & non-ReviewGraph object
    with pytest.raises(PrimaryStabilityLoadingStepError, match="INVALID_REVIEW_GRAPH_TYPE"):
        primary_stability_loading_diagnostics(qc_vi, review_graph=EvilReviewGraph())
    with pytest.raises(PrimaryStabilityLoadingStepError, match="INVALID_REVIEW_GRAPH_TYPE"):
        primary_stability_loading_diagnostics(qc_vi, review_graph={"fake": True})

    # Multi-case aggregation priority: FAIL > UNKNOWN > PASS
    qc_unk = evaluate_primary_stability_loading_qc([], loading_mode="splinted_full_arch", thresholds=th, case_id="CASE-UNK")
    qc_fail = evaluate_primary_stability_loading_qc(
        [SitePrimaryStabilityMeasurement("S36", (12.0, -14.0, 0.0), "left", "clinician_both", 20.0, 55.0)],
        loading_mode="single_unsplinted",
        thresholds=th,
        case_id="CASE-FAIL",
    )
    diag_unk = primary_stability_loading_diagnostics([qc_vi, qc_unk], case_tag="BATCH-UNK")
    assert diag_unk["overall_status"] == "UNKNOWN"
    assert diag_unk["overall_protocol_class"] == "UNKNOWN"
    assert diag_unk["n_pass"] == 1 and diag_unk["n_unknown"] == 1 and diag_unk["n_fail"] == 0

    diag_fail = primary_stability_loading_diagnostics([qc_vi, qc_unk, qc_fail], case_tag="BATCH-FAIL")
    assert diag_fail["overall_status"] == "FAIL"
    assert diag_fail["overall_protocol_class"] == "DELAYED_TWO_STAGE_RECOMMENDED"
    assert diag_fail["n_pass"] == 1 and diag_fail["n_unknown"] == 1 and diag_fail["n_fail"] == 1

    # Reject empty sequence / non-sequence / EvilList
    for bad_batch in ([], (), UserList([qc_vi]), EvilList([qc_vi]), "not-a-qc"):
        with pytest.raises(PrimaryStabilityLoadingStepError):
            primary_stability_loading_diagnostics(bad_batch)  # type: ignore[arg-type]


# =============================================================================
# 8. Real Anonymized Demo Bundles Smoke (real_lower & real_upper)
# =============================================================================


@pytest.mark.parametrize("case_key", ["real_lower", "real_upper"])
def test_13_real_lower_and_real_upper_primary_stability_loading_smoke(case_key: str) -> None:
    bundle = get_real_bundle(case_key)
    ios_mesh = bundle.meshes[0] if case_key == "real_lower" else max(bundle.meshes, key=lambda m: len(m.faces))
    verts = np.asarray(ios_mesh.vertices_lps, dtype=np.float64)
    assert len(verts) >= 1000

    # Derive 4 bilateral arch platform points directly from real CBCT_LPS mesh geometry
    x_min_idx = int(np.argmin(verts[:, 0]))
    x_max_idx = int(np.argmax(verts[:, 0]))
    y_min_idx = int(np.argmin(verts[:, 1]))
    x_mid = 0.5 * (float(verts[x_min_idx, 0]) + float(verts[x_max_idx, 0]))
    left_mask = verts[:, 0] > x_mid
    right_mask = verts[:, 0] < x_mid
    left_ant = verts[left_mask][int(np.argmin(verts[left_mask, 1]))]
    right_ant = verts[right_mask][int(np.argmin(verts[right_mask, 1]))]

    p_r_post = tuple(float(v) for v in verts[x_min_idx])
    p_r_ant = tuple(float(v) for v in right_ant)
    p_l_ant = tuple(float(v) for v in left_ant)
    p_l_post = tuple(float(v) for v in verts[x_max_idx])
    _ = verts[y_min_idx]

    th = _default_test_thresholds()
    real_sites = [
        SitePrimaryStabilityMeasurement(f"{case_key}_R_POST", p_r_post, "right", "clinician_both", 40.0, 71.0),
        SitePrimaryStabilityMeasurement(f"{case_key}_R_ANT", p_r_ant, "right", "clinician_both", 38.0, 69.0),
        SitePrimaryStabilityMeasurement(f"{case_key}_L_ANT", p_l_ant, "left", "clinician_both", 39.0, 70.0),
        SitePrimaryStabilityMeasurement(f"{case_key}_L_POST", p_l_post, "left", "clinician_both", 41.0, 72.0),
    ]
    qc_pass = evaluate_primary_stability_loading_qc(
        real_sites, loading_mode="splinted_full_arch", thresholds=th, case_id=f"LOD_{case_key}"
    )
    assert qc_pass.status == "PASS"
    assert qc_pass.recommended_protocol_class == "IMMEDIATE_LOADING_CANDIDATE"
    assert qc_pass.cross_arch_span_mm > 25.0

    # SE(3) 1000 mm invariance on real arch coordinates
    rot, trans = _random_se3(15590 if case_key == "real_lower" else 15591, t_norm=1000.0)
    moved_sites = [
        SitePrimaryStabilityMeasurement(
            s.site_id, _apply_se3(rot, trans, s.platform_lps), s.side, s.measurement_source,
            s.insertion_torque_ncm, s.isq_value,
        )
        for s in real_sites
    ]
    qc_moved = evaluate_primary_stability_loading_qc(
        moved_sites, loading_mode="splinted_full_arch", thresholds=th, case_id=f"LOD_{case_key}"
    )
    assert qc_moved.status == "PASS"
    assert abs(qc_moved.cross_arch_span_mm - qc_pass.cross_arch_span_mm) < 1e-11

    # Unilateral subset on real geometry fails bilateral full-arch support
    qc_uni = evaluate_primary_stability_loading_qc(
        real_sites[:2], loading_mode="splinted_full_arch", thresholds=th, case_id=f"LOD_{case_key}_UNI"
    )
    assert qc_uni.status == "FAIL"
    assert "MISSING_BILATERAL_SPLINT_SUPPORT" in qc_uni.failure_reasons
    assert "INSUFFICIENT_SPLINTED_IMPLANT_COUNT" in qc_uni.failure_reasons

    # Chairside diagnostics with ReviewGraph immutability & strict JSON
    rg = ReviewGraph()
    rg.add(Artifact(f"{case_key}_loading", "mesh"))
    snap = deepcopy((rg.a, rg.log))
    diag = primary_stability_loading_diagnostics(qc_pass, case_tag=case_key, review_graph=rg)
    assert (rg.a, rg.log) == snap
    assert diag["overall_status"] == "PASS"
    assert diag["evidence_tier"] == "ESTIMATED"
    assert diag["review_mode"] == "draft_ai"
    assert diag["requires_doctor_confirmation"] is True
    assert diag["phi_free"] is True
    assert diag["clinician_measured_only"] is True
    json.dumps(diag, allow_nan=False, ensure_ascii=False)


def _full_arch(sites):
    return evaluate_primary_stability_loading_qc(
        sites, loading_mode="splinted_full_arch", thresholds=_default_test_thresholds()
    )


@pytest.mark.parametrize("bad_id", [*_LOADING_MARKERS, "sitehu=850", "D2Bone", "(0002,0003)=X", "(3006,0024)=X"])
def test_identifier_export_rechecks_forged_raw_fields(bad_id, monkeypatch):
    monkeypatch.setattr(PrimaryStabilityLoadingQC, "validate", lambda self: None)
    for field in ("site_id", "case_id"):
        qc = _full_arch(_all_on_4_sites())
        object.__setattr__(qc.sites[0] if field == "site_id" else qc, field, bad_id)
        with pytest.raises(PrimaryStabilityLoadingStepError) as error:
            primary_stability_loading_diagnostics(qc)
        assert bad_id not in str(error.value)


@pytest.mark.parametrize("mode", ["splinted_partial_arch", "splinted_full_arch"])
@pytest.mark.parametrize("missing,source", [
    ("insertion_torque_ncm", "clinician_rfa_isq"),
    ("isq_value", "clinician_torque_wrench"),
])
@pytest.mark.parametrize("complete_count", [0, 1, 3])
def test_protocol_requires_site_coverage(mode, missing, source, complete_count, monkeypatch):
    sites = _all_on_4_sites()
    for i in range(complete_count, len(sites)):
        sites[i] = dataclasses.replace(sites[i], measurement_source=source, **{missing: None})
    qc = evaluate_primary_stability_loading_qc(sites, loading_mode=mode, thresholds=_default_test_thresholds())
    assert qc.status == qc.recommended_protocol_class == "UNKNOWN"
    assert qc.passed is False
    assert qc.failure_reasons == ("INCOMPLETE_PRIMARY_STABILITY_DATA",)
    monkeypatch.setattr(PrimaryStabilityLoadingQC, "validate", lambda self: None)
    diag = primary_stability_loading_diagnostics(qc)
    assert diag["overall_status"] == "UNKNOWN" and diag["overall_passed"] is False
    assert diag["failure_reasons"] == list(qc.failure_reasons)


@pytest.mark.parametrize("torque,expected", [(30.0, "UNKNOWN"), (20.0, "FAIL")])
def test_partial_torque_mean_cannot_decide_arch_but_low_site_still_fails(torque, expected):
    sites = _all_on_4_sites()
    sites[0] = dataclasses.replace(sites[0], insertion_torque_ncm=torque)
    for i in range(1, 4):
        sites[i] = dataclasses.replace(sites[i], measurement_source="clinician_rfa_isq", insertion_torque_ncm=None)
    qc = _full_arch(sites)
    assert qc.status == expected and qc.passed is False
    assert "SPLINTED_MEAN_TORQUE_INSUFFICIENT" not in qc.failure_reasons
    assert ("INSUFFICIENT_PRIMARY_TORQUE" in qc.failure_reasons) == (expected == "FAIL")
    assert primary_stability_loading_diagnostics(qc)["overall_status"] == expected


@pytest.mark.parametrize("coords", [
    tuple((x, 0, 0) for x in (-18, -18, 18, 18)),
    ((0, 0, 0), (1e-6, 0, 0), (8, 12, 0), (18, 0, 0)),
])
def test_coincident_sites_rejected_even_on_same_side(coords, monkeypatch):
    sites = _all_on_4_sites(coords=coords)
    with pytest.raises(PrimaryStabilityLoadingError, match="COINCIDENT_PLATFORMS"):
        _full_arch(sites)
    forged = _full_arch(_all_on_4_sites())
    object.__setattr__(forged, "sites", tuple(sites))
    monkeypatch.setattr(PrimaryStabilityLoadingQC, "validate", lambda self: None)
    with pytest.raises(PrimaryStabilityLoadingStepError, match="COINCIDENT_PLATFORMS"):
        primary_stability_loading_diagnostics(forged)


@pytest.mark.parametrize("coords", [
    tuple((x, 0, 0) for x in (-18, -8, 8, 18)),
    tuple((x, 2*x, 3*x) for x in (-18, -8, 8, 18)),
    # Wave19 P1-1: degeneracy is 3D collinearity (frame-independent, SE(3)-invariant).
    # The former row ((-18,0,0),(-8,0,1),(8,0,1),(18,0,0)) is 3D non-collinear and only
    # degenerate in the LPS X/Y projection, which flipped PASS->FAIL under rotation.
    tuple((x, 0, x / 18.0) for x in (-18, -8, 8, 18)),
])
def test_full_arch_requires_nonzero_support_area_and_ap_spread(coords, monkeypatch):
    qc = _full_arch(_all_on_4_sites(coords=coords))
    assert qc.status == "FAIL" and qc.passed is False
    assert qc.recommended_protocol_class != "IMMEDIATE_LOADING_CANDIDATE"
    assert qc.failure_reasons == ("DEGENERATE_FULL_ARCH_SUPPORT",)
    monkeypatch.setattr(PrimaryStabilityLoadingQC, "validate", lambda self: None)
    assert primary_stability_loading_diagnostics(qc)["overall_status"] == "FAIL"


def test_bilateral_span_excludes_longer_same_side_and_midline_pairs(monkeypatch):
    sites = _all_on_4_sites(coords=((-1, -14, 0), (-1, 14, 0), (1, 0, 0), (2, 0, 0)))
    midline = dataclasses.replace(sites[0], site_id="MID", side="midline", platform_lps=(0, 50, 0))
    monkeypatch.setattr(PrimaryStabilityLoadingQC, "validate", lambda self: None)
    for supports in (sites, [midline] + sites[::-1]):
        qc = _full_arch(supports)
        assert qc.cross_arch_span_mm == pytest.approx(math.sqrt(205), abs=1e-12)
        assert qc.failure_reasons == ("CROSS_ARCH_SPLINT_SPAN_INSUFFICIENT",)
        assert qc.status == "FAIL" and not qc.passed
        row = primary_stability_loading_diagnostics(qc)["cases"][0]
        assert row["metrics"]["cross_arch_span_mm"] == qc.cross_arch_span_mm
        assert row["status"] == "FAIL"


@pytest.mark.parametrize("field", ["isq_value", "min_single_site_isq", "min_splinted_site_isq"])
@pytest.mark.parametrize("value", [0.5, 1.0, 100.0, 100.00000001])
def test_isq_domain_on_ingress_and_reverification(field, value, monkeypatch):
    qc = _full_arch(_all_on_4_sites())
    obj = qc.sites[0] if field == "isq_value" else qc.thresholds
    if value in (1.0, 100.0):
        dataclasses.replace(obj, **{field: value}).validate()
        return
    with pytest.raises(PrimaryStabilityLoadingError):
        dataclasses.replace(obj, **{field: value})
    object.__setattr__(obj, field, value)
    with pytest.raises(PrimaryStabilityLoadingError, match="1_TO_100"):
        qc.validate()
    monkeypatch.setattr(PrimaryStabilityLoadingQC, "validate", lambda self: None)
    with pytest.raises(PrimaryStabilityLoadingStepError, match="1_TO_100|INVALID_ISQ_RANGE"):
        primary_stability_loading_diagnostics(qc)


def test_span_domain_precedes_tolerance_and_output_uses_recomputed_metrics(monkeypatch):
    qc = evaluate_primary_stability_loading_qc(
        _all_on_4_sites()[:1], loading_mode="single_unsplinted", thresholds=_default_test_thresholds()
    )
    expected = primary_stability_loading_diagnostics(qc)["cases"][0]["metrics"]
    object.__setattr__(qc, "cross_arch_span_mm", -1e-12)
    with pytest.raises(PrimaryStabilityLoadingError, match="cross_arch_span_mm"):
        qc.validate()
    monkeypatch.setattr(PrimaryStabilityLoadingQC, "validate", lambda self: None)
    with pytest.raises(PrimaryStabilityLoadingStepError, match="cross_arch_span_mm"):
        primary_stability_loading_diagnostics(qc)
    for key, value in expected.items():
        if type(value) is float:
            object.__setattr__(qc, key, value + 1e-12)
    assert primary_stability_loading_diagnostics(qc)["cases"][0]["metrics"] == expected


@pytest.mark.parametrize("corruption", [
    "legacy", "extra", "key", "nonce", "events", "plain_log", "log_subclass",
    "wrong_owner", "missing_owner", "owner_key", "shadowed_field", "deleted_descriptor", "replaced_descriptor",
])
def test_review_graph_rejects_corrupt_storage_without_mutation(corruption, monkeypatch):
    graph = ReviewGraph()
    graph.add(Artifact("arch", "mesh"))
    state = vars(graph)
    if corruption == "legacy":
        state.clear()
        state.update(a={}, log=[])
    elif corruption == "extra":
        state["log"] = []
    elif corruption == "key":
        state[EvilStr("a")] = state.pop("a")
    elif corruption == "nonce":
        state["_graph_nonce"] = EvilStr("spoof")
    elif corruption == "events":
        state["_events"] = EvilList()
    elif corruption == "plain_log":
        state["_log_entries"] = []
    elif corruption == "log_subclass":
        state["_log_entries"] = EvilList()
    elif corruption == "wrong_owner":
        state["_log_entries"] = ReviewGraph().log
    elif corruption == "missing_owner":
        del graph._log_entries._owner
    elif corruption == "owner_key":
        log_state = vars(graph._log_entries)
        log_state[EvilStr("_owner")] = log_state.pop("_owner")
    elif corruption == "shadowed_field":
        monkeypatch.setattr(ReviewGraph, "_events", property(lambda self: pytest.fail("unexpected access")), raising=False)
    elif corruption == "deleted_descriptor":
        monkeypatch.delattr(ReviewGraph, "log")
    elif corruption == "replaced_descriptor":
        monkeypatch.setattr(ReviewGraph, "log", property(lambda self: pytest.fail("unexpected log access")))

    before = [(id(k), id(v)) for k, v in state.items()]
    entries = state.get("_log_entries", [])
    owner = getattr(entries, "_owner", None)
    snapshot = deepcopy((state.get("a"), state.get("_events"), list(entries)))
    with pytest.raises(PrimaryStabilityLoadingStepError, match="review_graph"):
        primary_stability_loading_diagnostics(_full_arch(_all_on_4_sites()), review_graph=graph)
    assert [(id(k), id(v)) for k, v in state.items()] == before
    assert getattr(entries, "_owner", None) is owner
    assert (state.get("a"), state.get("_events"), list(entries)) == snapshot


@pytest.fixture
def loading_graph():
    graph = ReviewGraph()
    graph.add(Artifact("arch", "mesh"))
    return graph


def _reject_graph(graph):
    with pytest.raises(PrimaryStabilityLoadingStepError, match="^review_graph: [A-Z_]+$"):
        primary_stability_loading_diagnostics(_full_arch(_all_on_4_sites()), review_graph=graph)


@pytest.mark.parametrize("cls,names", [
    (ReviewGraph, ("a", "_events", "_log_entries", "_artifact_specs", "_chain_bindings",
                   "_retired_decision_seals", "_version_bump_ns", "_graph_nonce", "log",
                   "__getattribute__", "__getattr__", "add", "__deepcopy__")),
    (Artifact, ("id", "kind", "state", "version", "depends_on", "__getattribute__")),
    (_AuditLogList, ("_owner", "__getattribute__", "__getattr__", "__iter__", "__len__",
                     "__delitem__", "__setitem__", "pop", "clear", "remove", "sort",
                     "reverse", "append", "extend", "insert")),
])
def test_loading_graph_rejects_hooks_and_none_without_dispatch(loading_graph, monkeypatch, cls, names):
    def unexpected(*args):
        pytest.fail("diagnostics dispatched a replacement hook")

    before = deepcopy(vars(loading_graph))
    for name in names:
        for replacement in (None, unexpected if name.startswith("__") else property(unexpected)):
            with monkeypatch.context() as patch:
                patch.setattr(cls, name, replacement, raising=False)
                _reject_graph(loading_graph)
            assert vars(loading_graph) == before


@pytest.mark.parametrize("cls,name", [
    (ReviewGraph, "add"), (ReviewGraph, "__deepcopy__"), (_AuditLogList, "__delitem__"),
])
def test_loading_graph_rejects_deleted_methods(loading_graph, monkeypatch, cls, name):
    monkeypatch.delattr(cls, name)
    _reject_graph(loading_graph)


def test_loading_graph_rejects_inherited_owner(loading_graph):
    class BaseList(list):
        __slots__ = ()
        _owner = property(lambda self: pytest.fail("diagnostics read an inherited owner"))

    bases = _AuditLogList.__bases__
    try:
        _AuditLogList.__bases__ = (BaseList,)
        _reject_graph(loading_graph)
    finally:
        _AuditLogList.__bases__ = bases
    assert loading_graph.log._owner is loading_graph


@pytest.mark.parametrize("field", [
    "graph", "log", "artifact", "a", "_artifact_specs", "_version_bump_ns", "_retired_decision_seals",
    "chain_id", "binding_record", "event", "entry", "artifact_id", "event_value", "entry_value",
])
def test_loading_graph_never_compares_str_subclasses(loading_graph, field):
    graph = loading_graph
    events = list(graph._events)

    class Key(str):
        __hash__ = str.__hash__

        def __eq__(self, other):
            graph._events.clear()
            pytest.fail("diagnostics compared a hostile string")

        __ne__ = __eq__

    if field == "_retired_decision_seals":
        graph._retired_decision_seals.add(Key("seal"))
    elif field == "chain_id":
        graph._chain_bindings[((Key("arch"), 1),)] = {}
    elif field == "binding_record":
        graph._chain_bindings[(("arch", 1),)] = {Key("seal"): "test"}
    elif field == "artifact_id":
        graph.a["arch"].id = Key("arch")
    elif field in ("event_value", "entry_value"):
        rows = graph._events if field == "event_value" else graph.log
        rows[0]["note"] = Key("create")
    else:
        if field in ("graph", "artifact", "log"):
            owner = {"graph": graph, "artifact": graph.a["arch"], "log": graph.log}[field]
            # Detach shared instance keys before installing the equality trap.
            mapping = dict(vars(owner).items())
            owner.__dict__ = mapping
        else:
            mapping = {
                "a": graph.a, "_artifact_specs": graph._artifact_specs,
                "_version_bump_ns": graph._version_bump_ns,
                "event": graph._events[0], "entry": graph.log[0],
            }[field]
        key = next(iter(mapping), "arch")
        mapping[Key(key)] = mapping.pop(key, 1)
    _reject_graph(graph)
    assert len(graph._events) == 1 and graph._events[0] is events[0]


@pytest.mark.parametrize("corrupt", [
    pytest.param(lambda g: vars(g.log).update(extra=1), id="extra-log-attribute"),
    pytest.param(lambda g: g._events.clear(), id="cleared-events"),
    pytest.param(lambda g: list.append(g.log, dict(g.log[0])), id="appended-log"),
    pytest.param(lambda g: list.__setitem__(g.log, 0, object()), id="log-type"),
    pytest.param(lambda g: g._events.__setitem__(0, object()), id="event-type"),
    pytest.param(lambda g: g.log[0].update(note="forged"), id="log-note"),
    pytest.param(lambda g: g._events[0].update(artifact="forged"), id="event-artifact"),
    pytest.param(lambda g: g._events[0].update(version=True), id="event-version"),
    pytest.param(lambda g: g._events[0].update(depends_on=(EvilStr("forged"),)), id="event-dependency"),
    pytest.param(lambda g: g._events[0].pop("op"), id="missing-operation"),
    pytest.param(lambda g: g.log[0].pop("by"), id="missing-actor"),
    pytest.param(lambda g: setattr(g.a["arch"], "id", "forged"), id="artifact-id"),
    pytest.param(lambda g: g.a.update(arch=object()), id="artifact-type"),
    pytest.param(lambda g: g._artifact_specs.clear(), id="missing-spec"),
    pytest.param(lambda g: g._artifact_specs.update(arch=("other", ())), id="wrong-spec"),
    pytest.param(lambda g: g._version_bump_ns.update(arch=True), id="invalid-version-bump"),
    pytest.param(lambda g: g._chain_bindings.update({"arch": {}}), id="chain-type"),
    pytest.param(lambda g: g._chain_bindings.update({(("arch", True),): {}}), id="chain-version"),
    pytest.param(lambda g: g._chain_bindings.update({(EvilTuple(("arch", 1)),): {}}), id="chain-pair"),
    pytest.param(lambda g: g._chain_bindings.update({(("arch", 1),): []}), id="binding-type"),
    pytest.param(lambda g: setattr(g, "_graph_nonce", ""), id="empty-nonce"),
    pytest.param(lambda g: setattr(g, "_graph_nonce", "   "), id="blank-nonce"),
    pytest.param(lambda g: setattr(g, "_graph_nonce", "forged\x00nonce"), id="invalid-nonce"),
])
def test_loading_graph_rejects_invalid_metadata_or_desynchronized_records(loading_graph, corrupt):
    corrupt(loading_graph)
    _reject_graph(loading_graph)


def test_loading_graph_readonly_controls(loading_graph):
    qc = _full_arch(_all_on_4_sites())
    graph = loading_graph
    graph.add(Artifact("plan", "plan", depends_on=["arch"]))
    graph.transition("arch", "under_review", by="tester", note="create")
    graph.new_version("arch", by="tester")
    assert graph.bind_chain_decision(
        "arch", decision_kinds=frozenset({"mesh"}), payload_digest="token", approved_scope=None,
        decision_seal="seal", decided_ns=1, mode="clinician",
    )
    for current in (None, ReviewGraph(), graph, deepcopy(graph)):
        before = deepcopy(vars(current)) if current is not None else None
        diag = primary_stability_loading_diagnostics(qc, review_graph=current)
        assert diag["overall_status"] == "PASS"
        assert diag["review_graph_attached"] is (current is not None)
        assert diag["review_graph_mutated"] is False
        if current is not None:
            assert vars(current) == before
            assert vars(current.log) == {"_owner": current}
