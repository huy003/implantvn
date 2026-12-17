"""V2-159 Comprehensive & Adversarial Test Suite — All-on-X Implant-Supported Milled Bar /
Hybrid Framework Flexural Stiffness, Sheffield Passive-Fit Gap & Coping Wall QC.
"""
from __future__ import annotations

from collections import UserList, deque
from copy import deepcopy
from dataclasses import replace
import json
import math
from pathlib import Path
import re
import sys
import unicodedata
from typing import Sequence, Tuple

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXT_DIR = _REPO_ROOT / "slicer" / "ImplantVN"
for _p in (str(_REPO_ROOT), str(_EXT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ivn.bar_framework_qc as bar_mod  # noqa: E402
import ivn.phi_f06_guard as guard_mod  # noqa: E402
from ivn.bar_framework_qc import (  # noqa: E402
    BarCopingCheck,
    BarCopingNodeSpec,
    BarFrameworkQC,
    BarFrameworkQCError,
    BarFrameworkThresholds,
    BarMaterialSpec,
    BarSegmentMechanics,
    BarSpanSegmentSpec,
    evaluate_bar_framework_qc,
)
from ivn.review import Artifact, ReviewGraph, _AuditLogList  # noqa: E402
from ImplantVNLib.logic.bar_framework_step import (  # noqa: E402
    BarFrameworkStepError,
    bar_framework_diagnostics,
)


# ---------------------------------------------------------------------------
# Deterministic All-on-4 fixtures & SE(3) helpers
# ---------------------------------------------------------------------------


def _ti6al4v(shape: str = "rectangular") -> BarMaterialSpec:
    return BarMaterialSpec(
        material_code="TI-6AL-4V",
        elastic_modulus_gpa=110.0,
        yield_strength_mpa=880.0,
        cross_section_shape=shape,
    )


def _peek(shape: str = "rectangular") -> BarMaterialSpec:
    return BarMaterialSpec(
        material_code="PEEK-OPT",
        elastic_modulus_gpa=4.0,
        yield_strength_mpa=100.0,
        cross_section_shape=shape,
    )


def _default_thresholds(**overrides: float) -> BarFrameworkThresholds:
    base = dict(
        min_cross_section_area_mm2=14.0,
        min_section_modulus_mm3=9.0,
        max_inter_implant_span_mm=18.0,
        max_cantilever_span_mm=12.0,
        max_cantilever_to_ap_ratio=3.0,
        max_cantilever_bending_stress_ratio=0.50,
        max_sheffield_passive_gap_um=50.0,
        min_coping_collar_wall_mm=0.8,
        max_tip_deflection_um=100.0,
    )
    base.update(overrides)
    return BarFrameworkThresholds(**base)


def _allon4_copings(*, gap_um: float = 30.0, r_out: float = 2.5, r_sc: float = 1.3) -> Tuple[BarCopingNodeSpec, ...]:
    return (
        BarCopingNodeSpec("COP-35", (-16.0, 0.0, 0.0), (0.0, 0.0, 1.0), r_out, r_sc, gap_um),
        BarCopingNodeSpec("COP-32", (-6.0, 4.0, 0.0), (0.0, 0.0, 1.0), r_out, r_sc, gap_um),
        BarCopingNodeSpec("COP-42", (6.0, 4.0, 0.0), (0.0, 0.0, 1.0), r_out, r_sc, gap_um),
        BarCopingNodeSpec("COP-45", (16.0, 0.0, 0.0), (0.0, 0.0, 1.0), r_out, r_sc, gap_um),
    )


def _allon4_segments(
    *,
    width: float = 4.0,
    height: float = 5.0,
    cant_len: float = 10.0,
    load_n: float = 200.0,
) -> Tuple[BarSpanSegmentSpec, ...]:
    return (
        BarSpanSegmentSpec("SEG-CANT-L", (-16.0, 0.0, 0.0), (-16.0 - cant_len, 0.0, 0.0), True, width, height, load_n),
        BarSpanSegmentSpec("SEG-INT-L", (-16.0, 0.0, 0.0), (-6.0, 4.0, 0.0), False, width, height, load_n),
        BarSpanSegmentSpec("SEG-INT-ANT", (-6.0, 4.0, 0.0), (6.0, 4.0, 0.0), False, width, height, load_n),
        BarSpanSegmentSpec("SEG-INT-R", (6.0, 4.0, 0.0), (16.0, 0.0, 0.0), False, width, height, load_n),
        BarSpanSegmentSpec("SEG-CANT-R", (16.0, 0.0, 0.0), (16.0 + cant_len, 0.0, 0.0), True, width, height, load_n),
    )


def _se3_rotation(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))[None, :]
    if np.linalg.det(q) < 0.0:
        q[:, 0] = -q[:, 0]
    return q


def _transform_framework(
    copings: Sequence[BarCopingNodeSpec],
    segments: Sequence[BarSpanSegmentSpec],
    rot: np.ndarray,
    trans: np.ndarray,
) -> Tuple[Tuple[BarCopingNodeSpec, ...], Tuple[BarSpanSegmentSpec, ...]]:
    c_t = tuple(
        BarCopingNodeSpec(
            site_id=c.site_id,
            platform_lps=tuple((rot @ np.asarray(c.platform_lps) + trans).tolist()),
            axis_lps=tuple((rot @ np.asarray(c.axis_lps)).tolist()),
            coping_outer_radius_mm=c.coping_outer_radius_mm,
            screw_channel_radius_mm=c.screw_channel_radius_mm,
            sheffield_passive_gap_um=c.sheffield_passive_gap_um,
        )
        for c in copings
    )
    s_t = tuple(
        BarSpanSegmentSpec(
            segment_id=s.segment_id,
            start_lps=tuple((rot @ np.asarray(s.start_lps) + trans).tolist()),
            end_lps=tuple((rot @ np.asarray(s.end_lps) + trans).tolist()),
            is_cantilever=s.is_cantilever,
            width_mm=s.width_mm,
            height_mm=s.height_mm,
            design_load_n=s.design_load_n,
        )
        for s in segments
    )
    return c_t, s_t


# ---------------------------------------------------------------------------
# 1. Analytical Ti-6Al-4V PASS, Elliptical vs Rectangular & Every Failure Mode
# ---------------------------------------------------------------------------


def test_ti6al4v_allon4_milled_bar_analytical_pass_and_diagnostics() -> None:
    """Ti-6Al-4V milled All-on-4 bar (b=4, h=5, 10 mm cant, 200 N, 30 um Sheffield gap) -> exact PASS."""
    qc = evaluate_bar_framework_qc(
        _ti6al4v("rectangular"),
        _allon4_copings(gap_um=30.0),
        _allon4_segments(width=4.0, height=5.0, cant_len=10.0, load_n=200.0),
        thresholds=_default_thresholds(),
        case_id="BAR-ALLON4",
    )
    assert qc.status == "PASS"
    assert qc.passed is True
    assert qc.failure_reasons == ()
    assert qc.n_copings == 4
    assert qc.n_segments == 5
    assert qc.n_inter_implant_segments == 3
    assert qc.n_cantilever_segments == 2

    exp_i = (4.0 * 125.0) / 12.0
    exp_z = (4.0 * 25.0) / 6.0
    exp_stress = 2000.0 / exp_z  # 120.0 MPa
    exp_defl_um = ((200.0 * 1000.0) / (3.0 * 110_000.0 * exp_i)) * 1000.0
    assert qc.min_area_mm2 == pytest.approx(20.0, abs=1e-12)
    assert qc.min_section_modulus_mm3 == pytest.approx(exp_z, abs=1e-12)
    assert qc.max_inter_implant_span_mm == pytest.approx(12.0, abs=1e-12)
    assert qc.max_cantilever_span_mm == pytest.approx(10.0, abs=1e-12)
    assert qc.max_bending_stress_mpa == pytest.approx(exp_stress, abs=1e-12)
    assert qc.max_bending_stress_ratio == pytest.approx(120.0 / 880.0, abs=1e-12)
    assert qc.max_tip_deflection_um == pytest.approx(exp_defl_um, abs=1e-12)
    assert qc.max_sheffield_gap_um == pytest.approx(30.0, abs=1e-12)
    assert qc.min_coping_wall_mm == pytest.approx(1.2, abs=1e-12)

    # Single-framework and dual-arch sequence diagnostics both work cleanly.
    diag1 = bar_framework_diagnostics(qc, case_tag="BAR-ALLON4")
    assert diag1["status"] == "PASS"
    assert diag1["n_frameworks"] == 1
    assert diag1["evidence_tier"] == "ESTIMATED"
    assert diag1["review_mode"] == "draft_ai"
    assert diag1["requires_doctor_confirmation"] is True
    assert diag1["phi_free"] is True
    assert json.loads(json.dumps(diag1, allow_nan=False)) == diag1

    qc_upper = evaluate_bar_framework_qc(
        _ti6al4v("rectangular"),
        _allon4_copings(gap_um=25.0),
        _allon4_segments(width=4.0, height=5.0, cant_len=9.0, load_n=180.0),
        thresholds=_default_thresholds(),
        case_id="BAR-UPPER4",
    )
    diag2 = bar_framework_diagnostics((qc_upper, qc), case_tag="DUAL-ARCH")
    assert diag2["status"] == "PASS"
    assert diag2["n_frameworks"] == 2
    assert [f["case_id"] for f in diag2["frameworks"]] == ["BAR-ALLON4", "BAR-UPPER4"]


def test_elliptical_vs_rectangular_exact_euler_bernoulli_formulas() -> None:
    """Verify exact A, I_xx, Z_xx, slenderness, deflection index & fixed-fixed vs cantilever formulas to < 1e-12."""
    b, h, L_c, L_i, F, E_gpa = 4.0, 5.0, 10.0, 12.0, 200.0, 110.0
    cop = _allon4_copings()
    segs = _allon4_segments(width=b, height=h, cant_len=L_c, load_n=F)
    qc_el = evaluate_bar_framework_qc(_ti6al4v("elliptical"), cop, segs, thresholds=_default_thresholds())
    seg_map = {s.segment_id: s for s in qc_el.segment_results}

    a_exp = math.pi * b * h / 4.0
    i_exp = math.pi * b * (h**3) / 64.0
    z_exp = math.pi * b * (h**2) / 32.0

    sc = seg_map["SEG-CANT-L"]
    assert sc.cross_section_area_mm2 == pytest.approx(a_exp, abs=1e-12)
    assert sc.second_moment_mm4 == pytest.approx(i_exp, abs=1e-12)
    assert sc.section_modulus_mm3 == pytest.approx(z_exp, abs=1e-12)
    assert sc.slenderness_ratio == pytest.approx(L_c / h, abs=1e-12)
    assert sc.deflection_index_mm_per_gpa == pytest.approx((L_c**3) / (E_gpa * i_exp), abs=1e-12)
    assert sc.max_bending_moment_n_mm == pytest.approx(F * L_c, abs=1e-12)
    assert sc.max_deflection_um == pytest.approx(((F * L_c**3) / (3.0 * E_gpa * 1000.0 * i_exp)) * 1000.0, abs=1e-12)

    si = seg_map["SEG-INT-ANT"]
    assert si.max_bending_moment_n_mm == pytest.approx(F * L_i / 8.0, abs=1e-12)
    assert si.max_deflection_um == pytest.approx(((F * L_i**3) / (192.0 * E_gpa * 1000.0 * i_exp)) * 1000.0, abs=1e-12)


def test_undersized_area_modulus_and_excessive_spans_fail() -> None:
    """Thin 2.5x3.0 mm cross-section and excessive inter-implant (22 mm) / cantilever (15 mm) spans -> FAIL."""
    # Move the anterior pair symmetrically to make a supported 22 mm central span.
    left, right = (-11.0, 4.0, 0.0), (11.0, 4.0, 0.0)
    cop = list(_allon4_copings())
    cop[1], cop[2] = replace(cop[1], platform_lps=left), replace(cop[2], platform_lps=right)
    segs = list(_allon4_segments(width=2.5, height=3.0, cant_len=15.0, load_n=100.0))
    segs[1] = replace(segs[1], end_lps=left)
    segs[2] = replace(segs[2], start_lps=left, end_lps=right)
    segs[3] = replace(segs[3], start_lps=right)
    qc = evaluate_bar_framework_qc(_ti6al4v(), cop, segs, thresholds=_default_thresholds())
    assert qc.status == "FAIL"
    assert qc.min_area_mm2 == pytest.approx(7.5, abs=1e-12)
    assert qc.min_section_modulus_mm3 == pytest.approx(3.75, abs=1e-12)
    assert qc.max_inter_implant_span_mm == pytest.approx(22.0, abs=1e-12)
    assert qc.max_cantilever_span_mm == pytest.approx(15.0, abs=1e-12)
    assert {
        "CROSS_SECTION_AREA_TOO_SMALL",
        "SECTION_MODULUS_TOO_SMALL",
        "INTER_IMPLANT_SPAN_EXCEEDED",
        "CANTILEVER_SPAN_EXCEEDED",
    }.issubset(set(qc.failure_reasons))


def test_peek_low_modulus_cantilever_fails_stress_ratio_and_deflection() -> None:
    """PEEK (E=4 GPa, yield=100 MPa) cantilever (b=4, h=5, L=10, F=200 N) -> exact ratio=1.20, defl=400 um -> FAIL."""
    qc = evaluate_bar_framework_qc(
        _peek("rectangular"),
        _allon4_copings(gap_um=25.0),
        _allon4_segments(width=4.0, height=5.0, cant_len=10.0, load_n=200.0),
        thresholds=_default_thresholds(),
    )
    assert qc.status == "FAIL"
    assert qc.max_bending_stress_mpa == pytest.approx(120.0, abs=1e-12)
    assert qc.max_bending_stress_ratio == pytest.approx(1.20, abs=1e-12)
    assert qc.max_tip_deflection_um == pytest.approx(400.0, abs=1e-12)
    assert qc.failure_reasons == ("BENDING_STRESS_SAFETY_VIOLATION", "BEAM_DEFLECTION_EXCEEDED")


def test_sheffield_misfit_gap_and_thin_coping_wall_fail() -> None:
    """120 um Sheffield passive-fit lift gap & 0.4 mm coping screw-collar wall -> FAIL."""
    qc = evaluate_bar_framework_qc(
        _ti6al4v(),
        _allon4_copings(gap_um=120.0, r_out=2.1, r_sc=1.7),
        _allon4_segments(),
        thresholds=_default_thresholds(),
    )
    assert qc.status == "FAIL"
    assert qc.max_sheffield_gap_um == pytest.approx(120.0, abs=1e-12)
    assert qc.min_coping_wall_mm == pytest.approx(0.4, abs=1e-12)
    assert qc.failure_reasons == ("SHEFFIELD_PASSIVE_GAP_EXCEEDED", "COPING_COLLAR_WALL_TOO_THIN")


# ---------------------------------------------------------------------------
# 2. 16x SE(3) 1000 mm Invariance, Permutation & Exact Boundary Stability
# ---------------------------------------------------------------------------


def test_se3_1000mm_16x_invariance_permutation_and_exact_boundary() -> None:
    """16x SE(3) 1000 mm transforms & reversed coping/segment order preserve all metrics to < 1e-11."""
    mat = _ti6al4v("elliptical")
    cops = _allon4_copings(gap_um=35.0)
    segs = _allon4_segments(width=4.5, height=5.5, cant_len=10.5, load_n=190.0)
    thr = _default_thresholds()

    ref = evaluate_bar_framework_qc(mat, cops, segs, thresholds=thr)
    assert ref.status == "PASS"

    # Reversed ordering yields identical canonical dataclass.
    rev = evaluate_bar_framework_qc(mat, tuple(reversed(cops)), tuple(reversed(segs)), thresholds=thr)
    assert rev == ref

    exact_thr = BarFrameworkThresholds(
        min_cross_section_area_mm2=ref.min_area_mm2,
        min_section_modulus_mm3=ref.min_section_modulus_mm3,
        max_inter_implant_span_mm=float(ref.max_inter_implant_span_mm),
        max_cantilever_span_mm=float(ref.max_cantilever_span_mm),
        max_cantilever_to_ap_ratio=ref.cantilever_to_ap_ratio,
        max_cantilever_bending_stress_ratio=ref.max_bending_stress_ratio,
        max_sheffield_passive_gap_um=ref.max_sheffield_gap_um,
        min_coping_collar_wall_mm=ref.min_coping_wall_mm,
        max_tip_deflection_um=ref.max_tip_deflection_um,
    )

    for seed in range(1, 17):
        rot = _se3_rotation(seed)
        trans = np.random.default_rng(seed + 700).uniform(-1000.0, 1000.0, size=3)
        c_t, s_t = _transform_framework(cops, segs, rot, trans)
        res = evaluate_bar_framework_qc(mat, c_t, s_t, thresholds=exact_thr)
        assert res.status == "PASS"
        assert res.ap_spread_mm == pytest.approx(ref.ap_spread_mm, abs=1e-11)
        assert res.cantilever_to_ap_ratio == pytest.approx(ref.cantilever_to_ap_ratio, abs=1e-11)
        assert res.support_polygon_area_mm2 == pytest.approx(ref.support_polygon_area_mm2, abs=1e-11)
        assert res.min_area_mm2 == pytest.approx(ref.min_area_mm2, abs=1e-11)
        assert res.min_section_modulus_mm3 == pytest.approx(ref.min_section_modulus_mm3, abs=1e-11)
        assert res.max_cantilever_span_mm == pytest.approx(ref.max_cantilever_span_mm, abs=1e-11)
        assert res.max_bending_stress_ratio == pytest.approx(ref.max_bending_stress_ratio, abs=1e-11)
        assert res.max_tip_deflection_um == pytest.approx(ref.max_tip_deflection_um, abs=1e-11)

    strict_fail_thr = replace(exact_thr, max_tip_deflection_um=ref.max_tip_deflection_um - 1e-4)
    res_fail = evaluate_bar_framework_qc(mat, cops, segs, thresholds=strict_fail_thr)
    assert res_fail.status == "FAIL"
    assert res_fail.failure_reasons == ("BEAM_DEFLECTION_EXCEEDED",)


# ---------------------------------------------------------------------------
# 3. 1e200/1e-320 Safety, Input Hardening & NFC/NFD/NFKC Duplicate Rejection
# ---------------------------------------------------------------------------


def test_1e200_1e_320_axis_safety_and_input_hardening() -> None:
    """1e200 and subnormal 1e-320 coping axes normalize cleanly; bad shapes/bools/10**400/NFKC dups rejected."""
    c_big = BarCopingNodeSpec("COP-BIG", (0, 0, 0), (0.0, 0.0, 1e200), 2.5, 1.3, 20.0)
    c_sub = BarCopingNodeSpec("COP-SUB", (10, 0, 0), (0.0, 0.0, 1e-320), 2.5, 1.3, 20.0)
    assert c_big.axis_lps == (0.0, 0.0, 1.0)
    assert c_sub.axis_lps == (0.0, 0.0, 1.0)

    # Zero defaults on BarFrameworkThresholds.
    with pytest.raises(TypeError):
        BarFrameworkThresholds()  # type: ignore[call-arg]

    # Degenerate 1e-320 span & 1e200 endpoint raise BarFrameworkQCError (never OverflowError/ZeroDivisionError).
    with pytest.raises(BarFrameworkQCError):
        BarSpanSegmentSpec("S1", (0, 0, 0), (1e-320, 0, 0), True, 4.0, 5.0, 100.0)
    with pytest.raises(BarFrameworkQCError):
        BarSpanSegmentSpec("S1", (0, 0, 0), (1e200, 0, 0), True, 4.0, 5.0, 100.0)

    # Invalid material shape, screw >= outer radius, non-bool is_cantilever, recursive bool/10**400/NaN/EvilFloat.
    with pytest.raises(BarFrameworkQCError):
        BarMaterialSpec("TI-6AL-4V", 110.0, 880.0, "triangular")
    with pytest.raises(BarFrameworkQCError):
        BarCopingNodeSpec("C1", (0, 0, 0), (0, 0, 1), 2.0, 2.0, 10.0)
    with pytest.raises(BarFrameworkQCError):
        BarSpanSegmentSpec("S1", (0, 0, 0), (10, 0, 0), 1, 4.0, 5.0, 100.0)  # type: ignore[arg-type]

    for bad_pt in (UserList([True, 0.0, 0.0]), deque([0.0, np.bool_(False), 0.0]), (10**400, 0.0, 0.0), (math.nan, 0.0, 0.0)):
        with pytest.raises(BarFrameworkQCError):
            BarCopingNodeSpec("C1", bad_pt, (0, 0, 1), 2.5, 1.3, 10.0)  # type: ignore[arg-type]

    class EvilFloat(float):
        pass

    with pytest.raises(BarFrameworkQCError):
        BarMaterialSpec("TI-6AL-4V", EvilFloat(110.0), 880.0)

    # NFC/NFD/NFKC duplicate site_id & segment_id rejected.
    c_nfc = BarCopingNodeSpec(unicodedata.normalize("NFC", "Hàm_36"), (0, 0, 0), (0, 0, 1), 2.5, 1.3, 20.0)
    c_nfd = BarCopingNodeSpec(unicodedata.normalize("NFD", "Hàm_36"), (10, 0, 0), (0, 0, 1), 2.5, 1.3, 20.0)
    with pytest.raises(BarFrameworkQCError):
        evaluate_bar_framework_qc(_ti6al4v(), (c_nfc, c_nfd), _allon4_segments(), thresholds=_default_thresholds())

    segs = list(_allon4_segments())
    with pytest.raises(BarFrameworkQCError, match="FORBIDDEN_UNICODE_CATEGORY"):
        replace(segs[0], segment_id="SEG\uff11")
    segs[0] = replace(segs[0], segment_id="SEG1")
    segs[1] = replace(segs[1], segment_id="seg1")
    with pytest.raises(BarFrameworkQCError, match="duplicate segment_id"):
        evaluate_bar_framework_qc(_ti6al4v(), _allon4_copings(), segs, thresholds=_default_thresholds())


# ---------------------------------------------------------------------------
# 4. Tamper-Proofing, Monkeypatch Resilience & ReviewGraph Immutability
# ---------------------------------------------------------------------------


def test_tamper_proofing_monkeypatch_evilstr_and_review_graph_immutability(monkeypatch: pytest.MonkeyPatch) -> None:
    """Forged PASS, tampered beam/coping metrics, EvilStr __dict__, @property & monkeypatches all blocked."""
    qc_fail = evaluate_bar_framework_qc(_peek(), _allon4_copings(), _allon4_segments(), thresholds=_default_thresholds())
    assert qc_fail.status == "FAIL"

    forged_pass = replace(qc_fail)
    object.__setattr__(forged_pass, "status", "PASS")
    object.__setattr__(forged_pass, "passed", True)
    object.__setattr__(forged_pass, "failure_reasons", ())
    with pytest.raises(BarFrameworkQCError):
        BarFrameworkQC.validate(forged_pass)
    with pytest.raises(BarFrameworkStepError):
        bar_framework_diagnostics(forged_pass)

    qc_ok = evaluate_bar_framework_qc(_ti6al4v(), _allon4_copings(), _allon4_segments(), thresholds=_default_thresholds())
    tampered_seg = replace(qc_ok.segment_results[0])
    object.__setattr__(tampered_seg, "max_deflection_um", 1.0)
    tampered_qc = replace(qc_ok)
    object.__setattr__(tampered_qc, "segment_results", (tampered_seg, *qc_ok.segment_results[1:]))
    with pytest.raises(BarFrameworkQCError):
        BarFrameworkQC.validate(tampered_qc)

    # Monkeypatching ALL .validate() methods, json.dumps, and ivn.phi_f06_guard cannot bypass step wrapper!
    monkeypatch.setattr(BarFrameworkQC, "validate", lambda self: None)
    monkeypatch.setattr(BarSegmentMechanics, "validate_with_material", lambda self, m: None)
    monkeypatch.setattr(BarCopingCheck, "validate", lambda self: None)
    monkeypatch.setattr(BarFrameworkThresholds, "validate", lambda self: None)
    monkeypatch.setattr(json, "dumps", lambda *a, **kw: "{}")
    monkeypatch.setattr(guard_mod, "validate_clean_identifier", lambda v, **kw: v)
    with pytest.raises(BarFrameworkStepError):
        bar_framework_diagnostics(forged_pass)
    with pytest.raises(BarFrameworkStepError):
        bar_framework_diagnostics(tampered_qc)
    with pytest.raises(BarFrameworkStepError):
        bar_framework_diagnostics(qc_ok, case_tag="PatientName:NguyenVanA")

    with pytest.raises(BarFrameworkQCError, match="FORBIDDEN_UNICODE_CATEGORY"):
        evaluate_bar_framework_qc(
            _ti6al4v(), _allon4_copings(), _allon4_segments(), thresholds=_default_thresholds(), case_id="BAR-ALLON\uff14"
        )
    qc_dup = replace(qc_ok, case_id="bar-allon4")
    with pytest.raises(BarFrameworkStepError, match="duplicate case_id"):
        bar_framework_diagnostics((qc_ok, qc_dup))

    # EvilStr __dict__ key & subclass @property shadowing rejected.
    class EvilStr(str):
        pass

    evil_qc = replace(qc_ok)
    raw_d = object.__getattribute__(evil_qc, "__dict__")
    cid_v = raw_d.pop("case_id")
    raw_d[EvilStr("case_id")] = cid_v
    with pytest.raises(BarFrameworkStepError):
        bar_framework_diagnostics(evil_qc)

    class SubQC(BarFrameworkQC):
        @property
        def status(self) -> str:  # type: ignore[override]
            return "PASS"

    sub_inst = object.__new__(SubQC)
    object.__getattribute__(sub_inst, "__dict__").update(object.__getattribute__(qc_ok, "__dict__"))
    with pytest.raises(BarFrameworkStepError):
        bar_framework_diagnostics(sub_inst)

    # ReviewGraph immutability & EvilStr key rejection.
    rg = ReviewGraph()
    rg.add(Artifact("bar_framework", "prosthetic"))
    rg_before = ({k: (v.state, v.version) for k, v in rg.a.items()}, deepcopy(rg.log))
    diag = bar_framework_diagnostics(qc_ok, case_tag="Hàm dưới: răng 46", review_graph=rg)
    assert ({k: (v.state, v.version) for k, v in rg.a.items()}, deepcopy(rg.log)) == rg_before
    assert diag["review_graph"]["attached"] is True
    assert diag["review_graph"]["mutated"] is False
    assert diag["case_tag"] == "Hàm dưới: răng 46"

    rg_evil = ReviewGraph()
    rg_d = object.__getattribute__(rg_evil, "__dict__")
    a_val = rg_d.pop("a")
    rg_d[EvilStr("a")] = a_val
    with pytest.raises(BarFrameworkStepError):
        bar_framework_diagnostics(qc_ok, review_graph=rg_evil)


# ---------------------------------------------------------------------------
# 5. Canonical ivn.phi_f06_guard Zero-Echo PHI/DICOM/F06 & Clean Vietnamese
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
def test_phi_dicom_f06_zero_echo_rejection(bad_id: str, secret: str) -> None:
    _assert_zero_echo(bad_id, secret)


def _assert_zero_echo(bad_id: str, secret: str) -> None:
    """Reject PHI/DICOM/F06/homoglyph payloads without echo across all IDs."""
    with pytest.raises(BarFrameworkQCError) as e_mat:
        BarMaterialSpec(bad_id, 110.0, 880.0)
    with pytest.raises(BarFrameworkQCError) as e_cop:
        BarCopingNodeSpec(bad_id, (0, 0, 0), (0, 0, 1), 2.5, 1.3, 20.0)
    with pytest.raises(BarFrameworkQCError) as e_seg:
        BarSpanSegmentSpec(bad_id, (0, 0, 0), (10, 0, 0), True, 4.0, 5.0, 100.0)
    with pytest.raises(BarFrameworkQCError) as e_case:
        evaluate_bar_framework_qc(_ti6al4v(), _allon4_copings(), _allon4_segments(), thresholds=_default_thresholds(), case_id=bad_id)
    qc_ok = evaluate_bar_framework_qc(_ti6al4v(), _allon4_copings(), _allon4_segments(), thresholds=_default_thresholds())
    with pytest.raises(BarFrameworkStepError) as e_step:
        bar_framework_diagnostics(qc_ok, case_tag=bad_id)

    for exc_info in (e_mat, e_cop, e_seg, e_case, e_step):
        msg = str(exc_info.value)
        rep = repr(exc_info.value)
        assert bad_id not in msg and bad_id not in rep
        assert secret not in msg and secret not in rep


@pytest.mark.parametrize("clean_id", [
    "Hàm dưới: răng 46", "huấn_luyện_mô_hình", "BAR-ALLON4", "TI-6AL-4V", "QUAD_1",
    "khu_1", "thu_2", "phu_1", "nhu_1", "chu_vi_1", "thu_nghiem_1", "khung",
    "chuan", "Răng-11", "ARCH-U1", "exam_123",
])
def test_clean_vietnamese_and_dental_labels_pass(clean_id: str) -> None:
    """Clean identifiers survive construction and export in all five fields."""
    mat = BarMaterialSpec(clean_id, 110.0, 880.0)
    cop, seg = list(_allon4_copings()), list(_allon4_segments())
    cop[0] = replace(cop[0], site_id=clean_id)
    seg[0] = replace(seg[0], segment_id=clean_id)
    qc = evaluate_bar_framework_qc(mat, cop, seg, thresholds=_default_thresholds(), case_id=clean_id)
    assert qc.status == "PASS"
    diag = bar_framework_diagnostics(qc, case_tag=clean_id)
    assert diag["status"] == "PASS"
    row = diag["frameworks"][0]
    assert diag["case_tag"] == row["case_id"] == row["material"]["material_code"] == clean_id
    assert clean_id in {item["site_id"] for item in row["copings"]}
    assert clean_id in {item["segment_id"] for item in row["segments"]}


# ---------------------------------------------------------------------------
# 6. Real-Case Smoke on real_lower & real_upper via get_real_bundle()
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case_key", ["real_lower", "real_upper"])
def test_real_lower_and_real_upper_bar_framework_smoke(case_key: str) -> None:
    """Anchor an All-on-4 Ti-6Al-4V milled bar framework in real_lower & real_upper CBCT_LPS frames."""
    from ImplantVNLib.logic.implant_edit import estimated_view_pose
    from ImplantVNLib.logic.real_sample import get_real_bundle

    bundle = get_real_bundle(case_key)
    pose = estimated_view_pose(bundle)
    origin = np.asarray(pose.platform_lps, dtype=np.float64)
    axis = np.asarray(pose.axis_lps, dtype=np.float64)
    axis = axis / float(np.linalg.norm(axis))
    ref = np.zeros(3, dtype=np.float64)
    ref[int(np.argmin(np.abs(axis)))] = 1.0
    e_x = ref - float(np.dot(ref, axis)) * axis
    e_x = e_x / float(np.linalg.norm(e_x))
    e_y = np.cross(axis, e_x)
    rot_case = np.column_stack((e_x, e_y, axis))

    cops, segs = _transform_framework(_allon4_copings(), _allon4_segments(), rot_case, origin)
    rg = ReviewGraph()
    rg.add(Artifact(f"bar_{case_key}", "prosthetic"))
    rg_before = ({k: (v.state, v.version) for k, v in rg.a.items()}, deepcopy(rg.log))

    qc = evaluate_bar_framework_qc(_ti6al4v(), cops, segs, thresholds=_default_thresholds(), case_id=f"BAR-{case_key.upper()}")
    assert qc.status == "PASS"
    assert qc.min_area_mm2 == pytest.approx(20.0, abs=1e-11)
    assert qc.max_bending_stress_mpa == pytest.approx(120.0, abs=1e-11)
    assert qc.max_sheffield_gap_um == pytest.approx(30.0, abs=1e-11)
    assert qc.ap_spread_mm == pytest.approx(4.0, abs=1e-11)
    assert qc.cantilever_to_ap_ratio == pytest.approx(2.5, abs=1e-11)

    diag = bar_framework_diagnostics(qc, case_tag=f"TAG-{case_key.upper()}", review_graph=rg)
    assert ({k: (v.state, v.version) for k, v in rg.a.items()}, deepcopy(rg.log)) == rg_before
    assert diag["status"] == "PASS"
    assert diag["phi_free"] is True
    assert json.loads(json.dumps(diag, allow_nan=False)) == diag


# R2 audit regressions. Replay must stand on its own even with core validation disabled.
def _bar(**limits: float) -> BarFrameworkQC:
    return evaluate_bar_framework_qc(
        _ti6al4v(), _allon4_copings(), _allon4_segments(), thresholds=_default_thresholds(**limits)
    )


def _reject_replay(qc: BarFrameworkQC, monkeypatch: pytest.MonkeyPatch, match: str = "") -> None:
    with pytest.raises(BarFrameworkQCError):
        qc.validate()
    with monkeypatch.context() as patch:
        patch.setattr(BarFrameworkQC, "validate", lambda self: None)
        with pytest.raises(BarFrameworkStepError, match=match):
            bar_framework_diagnostics(qc)


def test_current_graph_schema_owner_and_read_only_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    qc = _bar()
    assert bar_framework_diagnostics(qc, review_graph=None)["review_graph"] == {"attached": False, "mutated": False}
    populated = ReviewGraph()
    populated.add(Artifact("bar", "prosthetic"))
    populated._chain_bindings[(("bar", 1),)] = {"seal": "test"}
    for graph in (ReviewGraph(), populated, deepcopy(populated)):
        before = deepcopy(vars(graph))
        identities = {key: id(value) for key, value in vars(graph).items()}
        assert bar_framework_diagnostics(qc, review_graph=graph)["review_graph"] == {
            "attached": True, "mutated": False, "n_artifacts": len(graph.a), "n_log_entries": len(graph.log),
        }
        assert vars(graph) == before
        assert {key: id(value) for key, value in vars(graph).items()} == identities
        assert graph.log._owner is graph

    class SubGraph(ReviewGraph):
        pass

    class SubArtifact(Artifact):
        pass

    class TrapKey(str):
        __hash__ = str.__hash__

        def __eq__(self, other):
            pytest.fail("untrusted key compared before type check")

    def reject(graph):
        with pytest.raises(BarFrameworkStepError, match=r"^review_graph: [A-Z_]+$"):
            bar_framework_diagnostics(qc, review_graph=graph)

    reject(SubGraph())
    legacy = ReviewGraph()
    vars(legacy).clear()
    vars(legacy).update(a={}, log=[])
    reject(legacy)
    for field, value in (
        ("log", []), ("_log_entries", []), ("_log_entries", ReviewGraph().log),
        ("_events", ()), ("a", {TrapKey("bar"): Artifact("bar", "prosthetic")}),
        ("a", {"bar": SubArtifact("bar", "prosthetic")}),
        ("_artifact_specs", "injected"), ("_chain_bindings", []),
        ("_retired_decision_seals", frozenset()), ("_version_bump_ns", 0),
        ("_graph_nonce", 12345),
    ):
        graph = ReviewGraph()
        vars(graph)[field] = value
        reject(graph)
    for field in tuple(vars(populated)):
        graph = ReviewGraph()
        value = vars(graph).pop(field)
        reject(graph)
        graph.__dict__ = {TrapKey(field): value, **vars(graph)}
        reject(graph)

        graph = ReviewGraph()
        subclass = type("Subclass", (type(value),), {})
        vars(graph)[field] = subclass(graph) if field == "_log_entries" else subclass(value)
        reject(graph)
    graph = ReviewGraph()
    del vars(graph.log)["_owner"]
    reject(graph)
    graph = ReviewGraph()
    vars(graph.log)["extra"] = "injected"
    reject(graph)
    assert vars(graph.log) == {"_owner": graph, "extra": "injected"}

    for target in ("log", "artifact", "a", "_artifact_specs", "_version_bump_ns",
                   "_retired_decision_seals", "chain", "binding", "event", "entry"):
        graph = deepcopy(populated)
        if target == "_retired_decision_seals":
            graph._retired_decision_seals.add(TrapKey("injected"))
        elif target == "chain":
            graph._chain_bindings = {((TrapKey("bar"), 1),): {}}
        elif target in ("log", "artifact"):
            # Build a fresh mapping so CPython's shared instance keys do not
            # invoke TrapKey.__eq__ during fixture construction.
            obj = graph.log if target == "log" else graph.a["bar"]
            obj.__dict__ = {TrapKey(k): v for k, v in vars(obj).items()}
        else:
            state = {
                "a": graph.a, "_artifact_specs": graph._artifact_specs, "_version_bump_ns": graph._version_bump_ns,
                "binding": graph._chain_bindings[(("bar", 1),)],
                "event": graph._events[0], "entry": graph.log[0],
            }[target]
            key = next(iter(state), "injected")
            state[TrapKey(key)] = state.pop(key, 1)
        reject(graph)

    graph = deepcopy(populated)
    graph._artifact_specs.clear()
    reject(graph)
    graph = deepcopy(populated)
    vars(graph.a["bar"])["extra"] = "injected"
    reject(graph)
    graph = deepcopy(populated)
    graph._events.clear()
    reject(graph)
    for chain in ((), ("bar",), (("bar", True),), (("bar", 0),)):
        graph = deepcopy(populated)
        graph._chain_bindings = {chain: {}}
        reject(graph)

    graph = ReviewGraph()
    log_cls = type(graph.log)
    with monkeypatch.context() as patch:
        patch.delattr(ReviewGraph, "log")
        reject(graph)
    for cls, field in [(ReviewGraph, k) for k in (*vars(graph), "log")] + [(log_cls, "_owner")]:
        with monkeypatch.context() as patch:
            patch.setattr(cls, field, property(lambda self: pytest.fail("injected descriptor invoked")), raising=False)
            reject(graph)


@pytest.mark.parametrize("cls,names", [
    (ReviewGraph, ("__getattribute__", "__getattr__", "add", "__deepcopy__")),
    (_AuditLogList, ("__len__", "__iter__", "__getattribute__", "__delitem__", "append", "_owner")),
    (Artifact, ("id", "__getattribute__")),
])
def test_graph_rejects_non_descriptor_and_none_overrides_without_dispatch(cls, names, monkeypatch):
    class Hook:
        def __call__(self, *args):
            pytest.fail("untrusted hook invoked")

    qc, graph = _bar(), ReviewGraph()
    graph.add(Artifact("bar", "prosthetic"))
    before = deepcopy(vars(graph))
    for name in names:
        for replacement in (None, Hook()):
            with monkeypatch.context() as patch:
                patch.setattr(cls, name, replacement, raising=False)
                with pytest.raises(BarFrameworkStepError, match=r"^review_graph: [A-Z_]+$"):
                    bar_framework_diagnostics(qc, review_graph=graph)
            assert vars(graph) == before
            assert graph.log._owner is graph


@pytest.mark.parametrize("cls,name", [
    (_AuditLogList, "__delitem__"), (ReviewGraph, "add"), (ReviewGraph, "__deepcopy__"),
])
def test_graph_rejects_deleted_methods(cls, name, monkeypatch):
    qc, graph = _bar(), ReviewGraph()
    monkeypatch.delattr(cls, name)
    with pytest.raises(BarFrameworkStepError, match=r"^review_graph: [A-Z_]+$"):
        bar_framework_diagnostics(qc, review_graph=graph)


def test_graph_rejects_inherited_owner_without_dispatch():
    class BaseList(list):
        __slots__ = ()
        _owner = property(lambda self: pytest.fail("inherited owner invoked"))

    qc, graph = _bar(), ReviewGraph()
    bases = _AuditLogList.__bases__
    try:
        _AuditLogList.__bases__ = (BaseList,)
        with pytest.raises(BarFrameworkStepError, match=r"^review_graph: [A-Z_]+$"):
            bar_framework_diagnostics(qc, review_graph=graph)
    finally:
        _AuditLogList.__bases__ = bases
    assert graph.log._owner is graph


def test_fixed_support_incidence_relabel_and_connectivity(monkeypatch: pytest.MonkeyPatch) -> None:
    copings, segments = _allon4_copings(), _allon4_segments(cant_len=15.0)
    thresholds = _default_thresholds()
    qc = evaluate_bar_framework_qc(_ti6al4v(), copings, segments, thresholds=thresholds)
    assert qc.status == "FAIL" and "CANTILEVER_SPAN_EXCEEDED" in qc.failure_reasons
    with pytest.raises(BarFrameworkQCError, match="endpoints"):
        evaluate_bar_framework_qc(
            _ti6al4v(), copings, [replace(s, is_cantilever=False) for s in segments], thresholds=thresholds
        )
    with pytest.raises(BarFrameworkQCError):
        evaluate_bar_framework_qc(_ti6al4v(), copings[:1], segments[2:3], thresholds=thresholds)
    qc = deepcopy(qc)
    for beam in qc.segment_results:
        object.__setattr__(beam.spec, "is_cantilever", False)
        object.__setattr__(beam, "is_cantilever", False)
    _reject_replay(qc, monkeypatch, "mislabeled")

    # Keep all mechanics intact by translating the entire beam off its support.
    for cantilever in (True, False):
        qc = _bar()
        span = next(s.spec for s in qc.segment_results if s.is_cantilever is cantilever)
        for field in ("start_lps", "end_lps"):
            x, y, z = getattr(span, field)
            object.__setattr__(span, field, (x, y, z + 1.0))
        _reject_replay(qc, monkeypatch, "unsupported")

    # Two components with all fixed endpoints individually supported.
    with pytest.raises(BarFrameworkQCError, match="disconnected"):
        evaluate_bar_framework_qc(_ti6al4v(), copings, segments[:2] + segments[3:], thresholds=thresholds)
    qc = _bar()
    remaining = tuple(s for s in qc.segment_results if s.segment_id != "SEG-INT-ANT")
    object.__setattr__(qc, "segment_results", remaining)
    object.__setattr__(qc, "n_segments", len(remaining))
    object.__setattr__(qc, "n_inter_implant_segments", 2)
    _reject_replay(qc, monkeypatch, "disconnected")


def _arch_depth(depth: float):
    def point(p):
        return (p[0], p[1] * depth / 4.0, p[2])
    copings = tuple(replace(c, platform_lps=point(c.platform_lps)) for c in _allon4_copings())
    segments = tuple(
        replace(s, start_lps=point(s.start_lps),
                end_lps=(s.start_lps[0], -10.0, 0.0) if s.is_cantilever else point(s.end_lps))
        for s in _allon4_segments()
    )
    return copings, segments


@pytest.mark.parametrize("depth,expected", [(4.0, "PASS"), (1.0, "FAIL")])
def test_bilateral_ap_geometry_and_mandatory_ratio(depth, expected, monkeypatch):
    limits = _default_thresholds()
    qc = evaluate_bar_framework_qc(_ti6al4v(), *_arch_depth(depth), thresholds=limits)
    diag = bar_framework_diagnostics(qc)
    assert diag["status"] == qc.status == expected
    assert diag["metrics"]["ap_spread_mm"] == qc.ap_spread_mm == depth
    assert diag["metrics"]["support_polygon_area_mm2"] == qc.support_polygon_area_mm2 == 22.0 * depth
    assert diag["metrics"]["cantilever_to_ap_ratio"] == qc.cantilever_to_ap_ratio == 10.0 / depth
    assert diag["frameworks"][0]["thresholds"]["max_cantilever_to_ap_ratio"] == 3.0
    if expected == "FAIL":
        assert qc.failure_reasons == ("CANTILEVER_RATIO_EXCEEDED",)
        object.__setattr__(qc, "status", "PASS")
        object.__setattr__(qc, "passed", True)
        object.__setattr__(qc, "failure_reasons", ())
        _reject_replay(qc, monkeypatch, "inconsistent with mechanics")
    else:
        object.__setattr__(qc, "ap_spread_mm", 40.0)
        _reject_replay(qc, monkeypatch, "ap_spread_mm")


def test_ratio_threshold_domain_and_fixed_only_bar(monkeypatch):
    limits = vars(_default_thresholds()).copy()
    del limits["max_cantilever_to_ap_ratio"]
    with pytest.raises(TypeError):
        BarFrameworkThresholds(**limits)
    for bad in (None, True, -1.0, math.inf, math.nan):
        with pytest.raises(BarFrameworkQCError):
            _default_thresholds(max_cantilever_to_ap_ratio=bad)
    assert _bar(max_cantilever_to_ap_ratio=2.5).status == "PASS"
    assert _bar(max_cantilever_to_ap_ratio=2.4999).failure_reasons == ("CANTILEVER_RATIO_EXCEEDED",)
    qc = evaluate_bar_framework_qc(
        _ti6al4v(), _allon4_copings(), _allon4_segments()[1:-1],
        thresholds=_default_thresholds(max_cantilever_to_ap_ratio=0.0),
    )
    assert qc.status == "PASS" and qc.cantilever_to_ap_ratio is None
    assert bar_framework_diagnostics(qc)["metrics"]["cantilever_to_ap_ratio"] is None
    object.__setattr__(qc.thresholds, "max_cantilever_to_ap_ratio", math.nan)
    _reject_replay(qc, monkeypatch, "max_cantilever_to_ap_ratio")


def test_degenerate_supports_and_collinear_replay(monkeypatch):
    collapsed = tuple(replace(c, platform_lps=(0.0, 0.0, 0.0)) for c in _allon4_copings())
    for copings, spans in ((collapsed, _allon4_segments()), _arch_depth(0.0)):
        with pytest.raises(BarFrameworkQCError):
            evaluate_bar_framework_qc(_ti6al4v(), copings, spans, thresholds=_default_thresholds())
    qc = _bar()
    for c in qc.coping_results:
        object.__setattr__(c.spec, "platform_lps", (0.0, 0.0, 0.0))
    _reject_replay(qc, monkeypatch, "coincident")
    # Unfold onto a line while preserving every span length and incidence.
    qc = _bar()
    offset = 6.0 + math.hypot(10.0, 4.0)

    def flatten(p):
        x = abs(p[0])
        return (math.copysign(x if x == 6.0 else offset + x - 16.0, p[0]), 0.0, 0.0)

    for c in qc.coping_results:
        object.__setattr__(c.spec, "platform_lps", flatten(c.spec.platform_lps))
    for s in qc.segment_results:
        object.__setattr__(s.spec, "start_lps", flatten(s.spec.start_lps))
        object.__setattr__(s.spec, "end_lps", flatten(s.spec.end_lps))
    _reject_replay(qc, monkeypatch, "invalid support geometry")


@pytest.mark.parametrize("marker", [
    "sitehu", "sitehu_850", "d1bone", "d2bone", "d3bone", "d4bone", "d5bone", "xSiteHu850",
    "jawhu_850", "barhu_850", "archhu", "copinghu", "cresthu_850", "jawgv", "ridgegv-123",
    "x.a.m_850", "R46Xam850", "0x0002|0x0003", "0x3006,0x0024", "(0002,0003)", "(3006,0024)",
    "0X3006 : 0X00AF", "0002_0x0003", "0x00020003", "0x0010|0x0020",
    *(f"0x00{group}|0x00ab" for group in ("08", "10", "12", "16", "18", "20", "28", "32", "38", "40", "42")),
])
def test_glued_f06_zero_echo_in_raw_replay(marker, monkeypatch):
    _assert_rejected_identifier(marker, monkeypatch)


@pytest.mark.parametrize("marker", ["sitehu", "d3bone", "jawhu_850", "0x0002|0x0003", "(3006,0024)"])
def test_identifier_guards_bound_before_regex_replacement(marker, monkeypatch):
    never_match = re.compile(r"$^")
    monkeypatch.setattr(bar_mod, "_GLUED_F06", never_match)
    monkeypatch.setattr(bar_mod, "_BAR_ID_MARKER", never_match, raising=False)
    monkeypatch.setattr(guard_mod, "validate_clean_identifier", lambda value, **kw: value)
    _assert_rejected_identifier(marker, monkeypatch)


def _assert_rejected_identifier(marker, monkeypatch):
    _assert_zero_echo(marker, marker)
    clean = _bar()
    for field in ("case_id", "material_code", "site_id", "segment_id"):
        qc = deepcopy(clean)
        targets = {
            "case_id": (qc,), "material_code": (qc.material,),
            "site_id": (qc.coping_results[-1], qc.coping_results[-1].spec),
            "segment_id": (qc.segment_results[-1], qc.segment_results[-1].spec),
        }
        for obj in targets[field]:
            object.__setattr__(obj, field, marker)
        with pytest.raises(BarFrameworkQCError) as core_error:
            qc.validate()
        with monkeypatch.context() as patch:
            patch.setattr(BarFrameworkQC, "validate", lambda self: None)
            with pytest.raises(BarFrameworkStepError) as step_error:
                bar_framework_diagnostics(qc)
        for error in (core_error, step_error):
            assert marker not in str(error.value) and marker not in repr(error.value)


@pytest.mark.parametrize("shape", ["rectangular", "elliptical"])
@pytest.mark.parametrize("field,bad", [("design_load_n", 5e-324), ("height_mm", 1e-120)])
def test_underflow_domain_errors_in_both_paths(shape, field, bad, monkeypatch):
    spans = _allon4_segments()
    with pytest.raises(BarFrameworkQCError, match="underflow"):
        evaluate_bar_framework_qc(
            _ti6al4v(shape), _allon4_copings(), [replace(s, **{field: bad}) for s in spans],
            thresholds=_default_thresholds(),
        )
    qc = evaluate_bar_framework_qc(_ti6al4v(shape), _allon4_copings(), spans, thresholds=_default_thresholds())
    object.__setattr__(qc.segment_results[0].spec, field, bad)
    _reject_replay(qc, monkeypatch, "underflow")


@pytest.mark.parametrize("metric", ["gap", "beam"])
def test_forged_boundary_pass_classified_from_specs_only(metric, monkeypatch):
    if metric == "gap":
        qc = evaluate_bar_framework_qc(
            _ti6al4v(), _allon4_copings(gap_um=50.00000008), _allon4_segments(), thresholds=_default_thresholds()
        )
        for c in qc.coping_results:
            object.__setattr__(c, "sheffield_passive_gap_um", 50.00000004)
        object.__setattr__(qc, "max_sheffield_gap_um", 50.00000004)
    else:
        qc = _bar(max_cantilever_span_mm=10.0 - 1.6e-8)
        for s in qc.segment_results:
            if s.is_cantilever:
                object.__setattr__(s, "span_length_mm", 10.0 - 8e-9)
        object.__setattr__(qc, "max_cantilever_span_mm", 10.0 - 8e-9)
    assert qc.status == "FAIL"
    object.__setattr__(qc, "passed", True)
    object.__setattr__(qc, "status", "PASS")
    object.__setattr__(qc, "failure_reasons", ())
    _reject_replay(qc, monkeypatch, "inconsistent with mechanics")
