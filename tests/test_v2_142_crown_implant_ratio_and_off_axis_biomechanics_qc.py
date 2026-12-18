"""V2-142 (BSP-M5-10 / BSP-M7-12): Comprehensive tests for anatomical & clinical
Crown-to-Implant (C/I) ratio, off-axis occlusal load eccentricity lever-arm,
load angulation, and crestal-fulcrum bending lever-index biomechanics QC.
"""
from __future__ import annotations

import ast
from collections import UserList, deque
import copy
from dataclasses import MISSING, fields as dc_fields, replace as dc_replace
import json
import math
from pathlib import Path
import sys
import unicodedata

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SLICER_PKG = _REPO_ROOT / "slicer" / "ImplantVN"
if str(_SLICER_PKG) not in sys.path:
    sys.path.insert(0, str(_SLICER_PKG))

import ivn.crown_implant_ratio_qc as cir_mod
from ivn.crown_implant_ratio_qc import (
    CROWN_IMPLANT_RATIO_FAILURE_REASONS,
    CrownImplantBiomechSpec,
    CrownImplantRatioError,
    CrownImplantRatioQC,
    CrownImplantRatioThresholds,
    evaluate_crown_implant_ratio_qc,
)
import ivn.phi_f06_guard as phi_guard_mod
from ivn.review import Artifact, ReviewGraph
from ImplantVNLib.logic import real_sample, reg_step
from ImplantVNLib.logic.crown_implant_ratio_step import (
    CrownImplantRatioStepError,
    crown_implant_ratio_diagnostics,
)

_METRIC_FIELDS = (
    "anatomical_crown_height_mm",
    "clinical_crown_height_mm",
    "engaged_intraosseous_length_mm",
    "anatomical_ci_ratio",
    "clinical_ci_ratio",
    "occlusal_eccentricity_mm",
    "eccentricity_to_diameter_ratio",
    "off_axis_load_angle_deg",
    "normalized_bending_lever_index",
)


def _standard_thresholds() -> CrownImplantRatioThresholds:
    return CrownImplantRatioThresholds(
        max_anatomical_ci_ratio=1.25,
        max_clinical_ci_ratio=1.50,
        max_occlusal_eccentricity_mm=2.50,
        max_occlusal_eccentricity_to_diameter_ratio=0.65,
        max_off_axis_load_angle_deg=20.0,
        max_normalized_bending_lever_index=2.50,
        min_engaged_intraosseous_length_mm=7.0,
    )


def _balanced_spec(
    *,
    site_id: str = "IMP-46",
    crestal_bone_loss_mm: float = 0.0,
    crown_vertices_lps=None,
) -> CrownImplantBiomechSpec:
    alpha = math.radians(5.0)
    return CrownImplantBiomechSpec(
        site_id=site_id,
        platform_center_lps=(0.0, 0.0, 0.0),
        axis_apical_to_coronal_lps=(0.0, 0.0, 1.0),
        implant_length_mm=10.0,
        implant_radius_mm=2.0,
        occlusal_contact_point_lps=(0.5, 0.0, 9.0),
        occlusal_force_dir_lps=(-math.sin(alpha), 0.0, -math.cos(alpha)),
        crestal_bone_loss_mm=crestal_bone_loss_mm,
        crown_vertices_lps=crown_vertices_lps,
    )


def _se3_transforms_16() -> list:
    rng = np.random.default_rng(20260142)
    out = []
    for _ in range(16):
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(q) < 0.0:
            q[:, 0] *= -1.0
        t = rng.uniform(-1000.0, 1000.0, size=3)
        t = t / np.linalg.norm(t) * 1000.0
        out.append((q, t))
    return out


def _transform_spec(spec: CrownImplantBiomechSpec, rot: np.ndarray, trans: np.ndarray) -> CrownImplantBiomechSpec:
    plat = tuple(float(v) for v in (rot @ np.asarray(spec.platform_center_lps, dtype=np.float64) + trans))
    axis = tuple(float(v) for v in (rot @ np.asarray(spec.axis_apical_to_coronal_lps, dtype=np.float64)))
    contact = tuple(float(v) for v in (rot @ np.asarray(spec.occlusal_contact_point_lps, dtype=np.float64) + trans))
    force = tuple(float(v) for v in (rot @ np.asarray(spec.occlusal_force_dir_lps, dtype=np.float64)))
    verts = None
    if spec.crown_vertices_lps is not None:
        arr = np.asarray(spec.crown_vertices_lps, dtype=np.float64)
        verts = tuple(tuple(float(c) for c in row) for row in (arr @ rot.T + trans))
    return CrownImplantBiomechSpec(
        site_id=spec.site_id,
        platform_center_lps=plat,
        axis_apical_to_coronal_lps=axis,
        implant_length_mm=spec.implant_length_mm,
        implant_radius_mm=spec.implant_radius_mm,
        occlusal_contact_point_lps=contact,
        occlusal_force_dir_lps=force,
        crestal_bone_loss_mm=spec.crestal_bone_loss_mm,
        crown_vertices_lps=verts,
    )


# ---------------------------------------------------------------------------
# 1. Analytical Biomechanics Scenarios (PASS + All 7 Failure Modes)
# ---------------------------------------------------------------------------


def test_analytical_balanced_pass_and_optional_crown_vertices() -> None:
    th = _standard_thresholds()
    spec = _balanced_spec()
    qc = evaluate_crown_implant_ratio_qc(spec, thresholds=th, case_id="CIR-46-PASS")

    alpha = math.radians(5.0)
    expected_m_norm = (0.5 * math.cos(alpha) + 9.0 * math.sin(alpha)) / 2.0

    assert qc.status == "PASS"
    assert qc.passed is True
    assert qc.failure_reasons == ()
    assert qc.frame == "CBCT_LPS"
    assert qc.units == "mm"
    assert qc.evidence_tier == "ESTIMATED"
    assert qc.review_mode == "draft_ai"
    assert qc.requires_doctor_confirmation is True
    assert qc.crown_vertex_count == 0
    assert math.isclose(qc.anatomical_crown_height_mm, 9.0, abs_tol=1e-12)
    assert math.isclose(qc.clinical_crown_height_mm, 9.0, abs_tol=1e-12)
    assert math.isclose(qc.engaged_intraosseous_length_mm, 10.0, abs_tol=1e-12)
    assert math.isclose(qc.anatomical_ci_ratio, 0.9, abs_tol=1e-12)
    assert math.isclose(qc.clinical_ci_ratio, 0.9, abs_tol=1e-12)
    assert math.isclose(qc.occlusal_eccentricity_mm, 0.5, abs_tol=1e-12)
    assert math.isclose(qc.eccentricity_to_diameter_ratio, 0.125, abs_tol=1e-12)
    assert math.isclose(qc.off_axis_load_angle_deg, 5.0, abs_tol=1e-12)
    assert math.isclose(qc.normalized_bending_lever_index, expected_m_norm, abs_tol=1e-12)

    # Optional crown_vertices_lps (NumPy array + collar vertex below platform + taller cusp tip at z=11.0)
    verts_np = np.array(
        [
            [0.0, 0.0, -0.5],  # sub-platform gingival collar margin
            [1.2, 0.4, 11.0],  # tallest occlusal cusp tip
            [-1.0, -0.8, 8.5],
        ],
        dtype=np.float64,
    )
    spec_verts = _balanced_spec(crown_vertices_lps=verts_np)
    qc_verts = evaluate_crown_implant_ratio_qc(spec_verts, thresholds=th, case_id="CIR-46-VERTS")
    expected_m_verts = (0.5 * math.cos(alpha) + 11.0 * math.sin(alpha)) / 2.0

    assert qc_verts.status == "PASS"
    assert qc_verts.crown_vertex_count == 3
    assert math.isclose(qc_verts.anatomical_crown_height_mm, 11.0, abs_tol=1e-12)
    assert math.isclose(qc_verts.clinical_crown_height_mm, 11.0, abs_tol=1e-12)
    assert math.isclose(qc_verts.anatomical_ci_ratio, 1.1, abs_tol=1e-12)
    assert math.isclose(qc_verts.clinical_ci_ratio, 1.1, abs_tol=1e-12)
    assert math.isclose(qc_verts.occlusal_eccentricity_mm, 0.5, abs_tol=1e-12)
    assert math.isclose(qc_verts.normalized_bending_lever_index, expected_m_verts, abs_tol=1e-12)


def test_short_implant_high_anatomical_ci_and_anchorage_fail() -> None:
    th = _standard_thresholds()
    spec = CrownImplantBiomechSpec(
        site_id="IMP-SHORT-47",
        platform_center_lps=(0.0, 0.0, 0.0),
        axis_apical_to_coronal_lps=(0.0, 0.0, 1.0),
        implant_length_mm=6.0,
        implant_radius_mm=2.0,
        occlusal_contact_point_lps=(0.0, 0.0, 10.0),
        occlusal_force_dir_lps=(0.0, 0.0, -1.0),
        crestal_bone_loss_mm=0.0,
    )
    qc = evaluate_crown_implant_ratio_qc(spec, thresholds=th)
    assert qc.status == "FAIL"
    assert qc.passed is False
    assert math.isclose(qc.anatomical_ci_ratio, 10.0 / 6.0, abs_tol=1e-12)
    assert math.isclose(qc.clinical_ci_ratio, 10.0 / 6.0, abs_tol=1e-12)
    assert qc.failure_reasons == (
        "ANATOMICAL_CI_RATIO_EXCEEDED",
        "CLINICAL_CI_RATIO_EXCEEDED",
        "INSUFFICIENT_INTRAOSSEOUS_ANCHORAGE",
    )


def test_crestal_bone_loss_fails_clinical_ci_while_anatomical_ci_passes() -> None:
    # Anatomical C/I = 10/10 = 1.00 <= 1.25 (PASS), but 3 mm crestal bone loss ->
    # clinical crown height = 13 mm, engaged intraosseous length = 7 mm, clinical C/I = 13/7 = 1.857 > 1.50 (FAIL).
    spec = CrownImplantBiomechSpec(
        site_id="IMP-CRESTAL-36",
        platform_center_lps=(10.0, -5.0, 2.0),
        axis_apical_to_coronal_lps=(0.0, 0.0, 1.0),
        implant_length_mm=10.0,
        implant_radius_mm=2.0,
        occlusal_contact_point_lps=(10.0, -5.0, 12.0),
        occlusal_force_dir_lps=(0.0, 0.0, -1.0),
        crestal_bone_loss_mm=3.0,
    )
    th_only_clin = _standard_thresholds()  # min_engaged_intraosseous_length_mm = 7.0 == l_clin
    qc = evaluate_crown_implant_ratio_qc(spec, thresholds=th_only_clin)
    assert qc.status == "FAIL"
    assert math.isclose(qc.anatomical_ci_ratio, 1.0, abs_tol=1e-12)
    assert math.isclose(qc.clinical_ci_ratio, 13.0 / 7.0, abs_tol=1e-12)
    assert math.isclose(qc.engaged_intraosseous_length_mm, 7.0, abs_tol=1e-12)
    assert "ANATOMICAL_CI_RATIO_EXCEEDED" not in qc.failure_reasons
    assert qc.failure_reasons == ("CLINICAL_CI_RATIO_EXCEEDED",)

    # With min_engaged_intraosseous_length_mm = 7.5, anchorage also fails
    th_strict_anch = dc_replace(th_only_clin, min_engaged_intraosseous_length_mm=7.5)
    qc2 = evaluate_crown_implant_ratio_qc(spec, thresholds=th_strict_anch)
    assert qc2.failure_reasons == (
        "CLINICAL_CI_RATIO_EXCEEDED",
        "INSUFFICIENT_INTRAOSSEOUS_ANCHORAGE",
    )


def test_cantilevered_buccal_cusp_high_eccentricity_fail() -> None:
    th = _standard_thresholds()
    spec = CrownImplantBiomechSpec(
        site_id="IMP-CANTILEVER-46",
        platform_center_lps=(0.0, 0.0, 0.0),
        axis_apical_to_coronal_lps=(0.0, 0.0, 1.0),
        implant_length_mm=10.0,
        implant_radius_mm=2.0,  # diameter = 4.0 mm
        occlusal_contact_point_lps=(3.2, 0.0, 8.0),
        occlusal_force_dir_lps=(0.0, 0.0, -1.0),
    )
    qc = evaluate_crown_implant_ratio_qc(spec, thresholds=th)
    assert qc.status == "FAIL"
    assert math.isclose(qc.occlusal_eccentricity_mm, 3.2, abs_tol=1e-12)
    assert math.isclose(qc.eccentricity_to_diameter_ratio, 0.8, abs_tol=1e-12)
    assert math.isclose(qc.normalized_bending_lever_index, 1.6, abs_tol=1e-12)
    assert qc.failure_reasons == (
        "OCCLUSAL_ECCENTRICITY_EXCEEDED",
        "ECCENTRICITY_TO_DIAMETER_EXCEEDED",
    )


def test_steep_off_axis_bruxism_and_tensile_load_fail() -> None:
    th = _standard_thresholds()
    ang_35 = math.radians(35.0)
    spec_brux = CrownImplantBiomechSpec(
        site_id="IMP-BRUX-16",
        platform_center_lps=(0.0, 0.0, 0.0),
        axis_apical_to_coronal_lps=(0.0, 0.0, 1.0),
        implant_length_mm=10.0,
        implant_radius_mm=2.0,
        occlusal_contact_point_lps=(0.2, 0.0, 10.0),
        occlusal_force_dir_lps=(-math.sin(ang_35), 0.0, -math.cos(ang_35)),
    )
    qc_brux = evaluate_crown_implant_ratio_qc(spec_brux, thresholds=th)
    expected_m = (0.2 * math.cos(ang_35) + 10.0 * math.sin(ang_35)) / 2.0
    assert qc_brux.status == "FAIL"
    assert math.isclose(qc_brux.off_axis_load_angle_deg, 35.0, abs_tol=1e-12)
    assert math.isclose(qc_brux.normalized_bending_lever_index, expected_m, abs_tol=1e-12)
    assert qc_brux.failure_reasons == (
        "OFF_AXIS_LOAD_ANGLE_EXCEEDED",
        "BENDING_LEVER_INDEX_EXCEEDED",
    )

    # Non-compressive tensile upward vector (120 deg from compressive axis):
    # M_norm remains strictly non-negative & conservative, angle fails closed.
    ang_120 = math.radians(120.0)
    spec_tensile = CrownImplantBiomechSpec(
        site_id="IMP-TENSILE-16",
        platform_center_lps=(0.0, 0.0, 0.0),
        axis_apical_to_coronal_lps=(0.0, 0.0, 1.0),
        implant_length_mm=10.0,
        implant_radius_mm=2.0,
        occlusal_contact_point_lps=(1.0, 0.0, 8.0),
        occlusal_force_dir_lps=(-math.sin(ang_120), 0.0, -math.cos(ang_120)),
    )
    qc_tensile = evaluate_crown_implant_ratio_qc(spec_tensile, thresholds=th)
    assert math.isclose(qc_tensile.off_axis_load_angle_deg, 120.0, abs_tol=1e-12)
    assert qc_tensile.normalized_bending_lever_index > 0.0
    assert "OFF_AXIS_LOAD_ANGLE_EXCEEDED" in qc_tensile.failure_reasons


def test_combined_bending_lever_index_isolated_fail() -> None:
    # Every individual limit passes, yet combined moment arm M_norm exceeds 2.20.
    th = dc_replace(_standard_thresholds(), max_normalized_bending_lever_index=2.20)
    ang_18 = math.radians(18.0)
    spec = CrownImplantBiomechSpec(
        site_id="IMP-MOMENT-26",
        platform_center_lps=(0.0, 0.0, 0.0),
        axis_apical_to_coronal_lps=(0.0, 0.0, 1.0),
        implant_length_mm=10.0,
        implant_radius_mm=2.0,
        occlusal_contact_point_lps=(2.0, 0.0, 11.0),
        occlusal_force_dir_lps=(-math.sin(ang_18), 0.0, -math.cos(ang_18)),
        crestal_bone_loss_mm=1.0,  # L_clin=9.0 >= 7.0, h_clin=12.0, clin_ci=1.333 <= 1.50
    )
    qc = evaluate_crown_implant_ratio_qc(spec, thresholds=th)
    assert qc.status == "FAIL"
    assert qc.failure_reasons == ("BENDING_LEVER_INDEX_EXCEEDED",)
    assert qc.normalized_bending_lever_index > 2.20


# ---------------------------------------------------------------------------
# 2. SE(3) 1000 mm Invariance (< 1e-11) & Scale-Aware ULP Boundary Stability
# ---------------------------------------------------------------------------


def test_16x_se3_1000mm_invariance_and_exact_ulp_boundary_stability() -> None:
    crown_verts = ((1.2, -0.3, 10.5), (-0.8, 0.9, 9.2), (0.3, 0.1, 8.0))
    base_spec = _balanced_spec(
        site_id="IMP-SE3-46",
        crestal_bone_loss_mm=1.25,
        crown_vertices_lps=crown_verts,
    )
    th_open = _standard_thresholds()
    ref_qc = evaluate_crown_implant_ratio_qc(base_spec, thresholds=th_open, case_id="SE3-BASE")

    # Set EVERY threshold equal to the exact analytical metric value -> boundary PASS!
    th_exact_boundary = CrownImplantRatioThresholds(
        max_anatomical_ci_ratio=ref_qc.anatomical_ci_ratio,
        max_clinical_ci_ratio=ref_qc.clinical_ci_ratio,
        max_occlusal_eccentricity_mm=ref_qc.occlusal_eccentricity_mm,
        max_occlusal_eccentricity_to_diameter_ratio=ref_qc.eccentricity_to_diameter_ratio,
        max_off_axis_load_angle_deg=ref_qc.off_axis_load_angle_deg,
        max_normalized_bending_lever_index=ref_qc.normalized_bending_lever_index,
        min_engaged_intraosseous_length_mm=ref_qc.engaged_intraosseous_length_mm,
    )
    ref_boundary = evaluate_crown_implant_ratio_qc(base_spec, thresholds=th_exact_boundary, case_id="SE3-BND")
    assert ref_boundary.status == "PASS"
    assert ref_boundary.failure_reasons == ()

    # Tighten clinical C/I and bending lever thresholds by 1e-4 -> deterministic FAIL
    th_tight_fail = dc_replace(
        th_exact_boundary,
        max_clinical_ci_ratio=ref_qc.clinical_ci_ratio - 1e-4,
        max_normalized_bending_lever_index=ref_qc.normalized_bending_lever_index - 1e-4,
    )

    max_abs_diff = 0.0
    for idx, (rot, trans) in enumerate(_se3_transforms_16()):
        t_spec = _transform_spec(base_spec, rot, trans)
        t_qc = evaluate_crown_implant_ratio_qc(t_spec, thresholds=th_exact_boundary, case_id=f"SE3-T{idx}")
        assert t_qc.status == "PASS"
        assert t_qc.passed is True
        assert t_qc.failure_reasons == ()
        for field_name in _METRIC_FIELDS:
            diff = abs(getattr(t_qc, field_name) - getattr(ref_qc, field_name))
            max_abs_diff = max(max_abs_diff, diff)
            assert diff < 1e-11, f"{field_name} drifted by {diff}"

        t_fail = evaluate_crown_implant_ratio_qc(t_spec, thresholds=th_tight_fail, case_id=f"SE3-F{idx}")
        assert t_fail.status == "FAIL"
        assert t_fail.failure_reasons == (
            "CLINICAL_CI_RATIO_EXCEEDED",
            "BENDING_LEVER_INDEX_EXCEEDED",
        )

    assert max_abs_diff < 1e-11


# ---------------------------------------------------------------------------
# 3. Scale-Safe 1e200 / 1e-300 Direction Norms, Zero Defaults & Strict Typing
# ---------------------------------------------------------------------------


def test_1e200_and_1e_minus_300_direction_norms_safe() -> None:
    th = _standard_thresholds()
    ref = evaluate_crown_implant_ratio_qc(_balanced_spec(), thresholds=th)
    alpha = math.radians(5.0)

    for scale in (1e200, 1e-300):
        spec_scaled = CrownImplantBiomechSpec(
            site_id="IMP-SCALE",
            platform_center_lps=(0.0, 0.0, 0.0),
            axis_apical_to_coronal_lps=(0.0, 0.0, scale),
            implant_length_mm=10.0,
            implant_radius_mm=2.0,
            occlusal_contact_point_lps=(0.5, 0.0, 9.0),
            occlusal_force_dir_lps=(-scale * math.sin(alpha), 0.0, -scale * math.cos(alpha)),
        )
        qc_s = evaluate_crown_implant_ratio_qc(spec_scaled, thresholds=th)
        assert qc_s.status == ref.status
        for field_name in _METRIC_FIELDS:
            assert math.isclose(getattr(qc_s, field_name), getattr(ref, field_name), abs_tol=1e-12)


def test_zero_hardcoded_threshold_defaults_and_strict_input_validation() -> None:
    # ZERO hardcoded defaults on CrownImplantRatioThresholds
    for f in dc_fields(CrownImplantRatioThresholds):
        assert f.default is MISSING
        assert f.default_factory is MISSING
    with pytest.raises(TypeError):
        CrownImplantRatioThresholds()  # type: ignore[call-arg]

    class EvilFloat(float):
        pass

    class EvilInt(int):
        pass

    base_kwargs = dict(
        site_id="IMP-46",
        platform_center_lps=(0.0, 0.0, 0.0),
        axis_apical_to_coronal_lps=(0.0, 0.0, 1.0),
        implant_length_mm=10.0,
        implant_radius_mm=2.0,
        occlusal_contact_point_lps=(0.5, 0.0, 9.0),
        occlusal_force_dir_lps=(0.0, 0.0, -1.0),
    )

    bad_overrides = [
        {"axis_apical_to_coronal_lps": (0.0, 0.0, 0.0)},
        {"occlusal_force_dir_lps": (0.0, 0.0, 0.0)},
        {"occlusal_contact_point_lps": (0.0, 0.0, 0.0)},  # coplanar
        {"occlusal_contact_point_lps": (0.0, 0.0, -2.0)},  # apical
        {"crestal_bone_loss_mm": -0.1},
        {"crestal_bone_loss_mm": 10.0},  # == implant_length_mm
        {"crestal_bone_loss_mm": 12.0},  # > implant_length_mm
        {"implant_length_mm": 0.0},
        {"implant_radius_mm": -1.0},
        {"implant_length_mm": float("nan")},
        {"implant_length_mm": float("inf")},
        {"implant_length_mm": True},
        {"implant_length_mm": np.bool_(True)},
        {"implant_length_mm": 10**400},
        {"implant_length_mm": EvilFloat(10.0)},
        {"implant_length_mm": EvilInt(10)},
        {"platform_center_lps": (2e6, 0.0, 0.0)},
        {"platform_center_lps": UserList([0.0, 0.0, 0.0])},
        {"crown_vertices_lps": ()},
        {"crown_vertices_lps": np.ma.array([[0.0, 0.0, 9.0]], mask=[[False, False, True]])},
        {"crown_vertices_lps": np.array([[0.0, 0.0, 9.0]], dtype=object)},
        {"crown_vertices_lps": deque([(0.0, 0.0, 9.0)])},
    ]
    for override in bad_overrides:
        kw = dict(base_kwargs)
        kw.update(override)
        with pytest.raises(CrownImplantRatioError):
            CrownImplantBiomechSpec(**kw)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 4. Multi-Site Diagnostics, NFC/NFD/NFKC Dup Rejection & Permutation Invariance
# ---------------------------------------------------------------------------


def test_diagnostics_multisite_permutation_invariance_and_unicode_dup_rejection() -> None:
    th = _standard_thresholds()
    qc_a = evaluate_crown_implant_ratio_qc(_balanced_spec(site_id="Răng-46"), thresholds=th, case_id="CASE-A")
    qc_b = evaluate_crown_implant_ratio_qc(
        _balanced_spec(site_id="Răng-36", crestal_bone_loss_mm=3.5), thresholds=th, case_id="CASE-B"
    )

    # Single QC works cleanly
    single_diag = crown_implant_ratio_diagnostics(qc_a, case_tag="Hàm dưới: răng 46")
    assert single_diag["status"] == "PASS"
    assert single_diag["passed"] is True
    assert single_diag["n_sites"] == 1
    assert single_diag["evidence_tier"] == "ESTIMATED"
    assert single_diag["review_mode"] == "draft_ai"
    assert single_diag["requires_doctor_confirmation"] is True
    assert single_diag["phi_free"] is True
    assert single_diag["not_for_clinical_use"] is True
    json.dumps(single_diag, allow_nan=False, ensure_ascii=False)

    # Multi-site permutation invariance (byte-for-byte JSON equality)
    d1 = crown_implant_ratio_diagnostics([qc_a, qc_b], case_tag="Hàm dưới: răng 46")
    d2 = crown_implant_ratio_diagnostics((qc_b, qc_a), case_tag="Hàm dưới: răng 46")
    assert json.dumps(d1, allow_nan=False, ensure_ascii=False) == json.dumps(
        d2, allow_nan=False, ensure_ascii=False
    )
    assert d1["status"] == "FAIL"
    assert d1["passed"] is False
    assert d1["n_sites"] == 2
    assert d1["passed_site_count"] == 1
    assert d1["failed_site_count"] == 1
    assert "CLINICAL_CI_RATIO_EXCEEDED" in d1["failure_reasons"]
    assert "INSUFFICIENT_INTRAOSSEOUS_ANCHORAGE" in d1["failure_reasons"]

    # NFC vs NFD duplicate site_id rejection
    sid_nfc = unicodedata.normalize("NFC", "Răng-46")
    sid_nfd = unicodedata.normalize("NFD", "Răng-46")
    assert sid_nfc != sid_nfd
    qc_nfc = evaluate_crown_implant_ratio_qc(_balanced_spec(site_id=sid_nfc), thresholds=th)
    qc_nfd = evaluate_crown_implant_ratio_qc(_balanced_spec(site_id=sid_nfd), thresholds=th)
    with pytest.raises(CrownImplantRatioStepError):
        crown_implant_ratio_diagnostics([qc_nfc, qc_nfd], case_tag="dup-nfc")

    # NFKC compatibility twin ("IMP46" vs "IMP４６"): V2-105 hardened guard rejects the fullwidth form
    # IMMEDIATELY at spec construction (FORBIDDEN_UNICODE_CATEGORY, zero echo), before any duplicate check.
    qc_ascii = evaluate_crown_implant_ratio_qc(_balanced_spec(site_id="IMP46"), thresholds=th)
    with pytest.raises(CrownImplantRatioError) as exc_fw:
        _balanced_spec(site_id="IMP\uff14\uff16")
    assert "FORBIDDEN_UNICODE_CATEGORY" in str(exc_fw.value)
    assert "IMP46" not in str(exc_fw.value) and "\uff14\uff16" not in str(exc_fw.value)
    # Same-site duplicate (guard-clean) is still rejected by the multi-site duplicate path.
    with pytest.raises(CrownImplantRatioStepError):
        crown_implant_ratio_diagnostics([qc_ascii, qc_ascii], case_tag="dup-nfkc")

    # Reject empty & non-exact containers
    for bad_container in ([], (), UserList([qc_a]), deque([qc_a]), (x for x in [qc_a]), {qc_a}, None):
        with pytest.raises(CrownImplantRatioStepError):
            crown_implant_ratio_diagnostics(bad_container)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 5. Tamper, EvilStr, @property Subclass & Monkeypatch Resistance
# ---------------------------------------------------------------------------


def test_forged_pass_evilstr_property_and_monkeypatch_resistance(monkeypatch: pytest.MonkeyPatch) -> None:
    th = _standard_thresholds()
    fail_spec = _balanced_spec(site_id="IMP-FAIL", crestal_bone_loss_mm=3.5)
    fail_qc = evaluate_crown_implant_ratio_qc(fail_spec, thresholds=th)
    assert fail_qc.status == "FAIL"

    # 1) dataclasses.replace forged PASS fails immediately in __post_init__
    with pytest.raises(CrownImplantRatioError):
        dc_replace(fail_qc, status="PASS", passed=True, failure_reasons=())

    # 2) object.__new__ + raw __dict__ forgery
    def _make_forged_pass() -> CrownImplantRatioQC:
        forged = object.__new__(CrownImplantRatioQC)
        d = dict(object.__getattribute__(fail_qc, "__dict__"))
        d["status"] = "PASS"
        d["passed"] = True
        d["failure_reasons"] = ()
        for k, v in d.items():
            object.__setattr__(forged, k, v)
        return forged

    forged_pass = _make_forged_pass()
    with pytest.raises(CrownImplantRatioError):
        forged_pass.validate()
    with pytest.raises(CrownImplantRatioStepError):
        crown_implant_ratio_diagnostics(forged_pass)

    # 3) Forged float metric (tamper clinical_ci_ratio by 0.01)
    forged_metric = object.__new__(CrownImplantRatioQC)
    for k, v in object.__getattribute__(fail_qc, "__dict__").items():
        object.__setattr__(forged_metric, k, v)
    object.__setattr__(forged_metric, "clinical_ci_ratio", fail_qc.clinical_ci_ratio - 0.01)
    with pytest.raises(CrownImplantRatioStepError):
        crown_implant_ratio_diagnostics(forged_metric)

    # 4) Forged safety tier / clinical approval flag
    pass_qc = evaluate_crown_implant_ratio_qc(_balanced_spec(), thresholds=th)
    for field_name, bad_val in (
        ("evidence_tier", "VERIFIED"),
        ("review_mode", "approved"),
        ("requires_doctor_confirmation", False),
        ("frame", "RAS"),
        ("units", "cm"),
    ):
        forged_flag = object.__new__(CrownImplantRatioQC)
        for k, v in object.__getattribute__(pass_qc, "__dict__").items():
            object.__setattr__(forged_flag, k, v)
        object.__setattr__(forged_flag, field_name, bad_val)
        with pytest.raises(CrownImplantRatioStepError):
            crown_implant_ratio_diagnostics(forged_flag)

    # 5) EvilStr subclass value and __dict__ key
    class EvilStr(str):
        pass

    with pytest.raises(CrownImplantRatioError):
        _balanced_spec(site_id=EvilStr("IMP-46"))
    with pytest.raises(CrownImplantRatioStepError):
        crown_implant_ratio_diagnostics(pass_qc, case_tag=EvilStr("clean-tag"))

    forged_evil_key = object.__new__(CrownImplantRatioQC)
    raw_d = object.__getattribute__(forged_evil_key, "__dict__")
    for k, v in object.__getattribute__(pass_qc, "__dict__").items():
        raw_d[EvilStr(k) if k == "status" else k] = v
    with pytest.raises(CrownImplantRatioStepError):
        crown_implant_ratio_diagnostics(forged_evil_key)

    # 6) Subclass with @property spoofing
    class SpoofQC(CrownImplantRatioQC):
        @property
        def status(self) -> str:  # type: ignore[override]
            return "PASS"

    spoof_obj = object.__new__(SpoofQC)
    spoof_dict = object.__getattribute__(spoof_obj, "__dict__")
    for k, v in object.__getattribute__(pass_qc, "__dict__").items():
        spoof_dict[k] = v
    with pytest.raises(CrownImplantRatioStepError):
        crown_implant_ratio_diagnostics(spoof_obj)

    # 7) Post-import monkeypatching of validate + phi_f06_guard MUST NOT weaken step diagnostics!
    monkeypatch.setattr(CrownImplantRatioQC, "validate", lambda self: None)
    monkeypatch.setattr(cir_mod, "_validate_qc_result_direct", lambda obj: None)
    monkeypatch.setattr(phi_guard_mod, "validate_clean_identifier", lambda v, **kw: str(v))
    monkeypatch.setattr(phi_guard_mod, "validate_clean_nested_payload", lambda v, **kw: None)

    with pytest.raises(CrownImplantRatioStepError):
        crown_implant_ratio_diagnostics(forged_pass)
    with pytest.raises(CrownImplantRatioStepError):
        crown_implant_ratio_diagnostics(pass_qc, case_tag="850 HU")
    with pytest.raises(CrownImplantRatioStepError):
        crown_implant_ratio_diagnostics(pass_qc, case_tag="PatientName_John_Doe")


# ---------------------------------------------------------------------------
# 6. Canonical ivn.phi_f06_guard Reuse, Zero-Echo PHI/F06 & Clean Vietnamese
# ---------------------------------------------------------------------------


def test_zero_duplicated_regexes_zero_slicer_imports_and_clean_vietnamese() -> None:
    core_path = _REPO_ROOT / "ivn" / "crown_implant_ratio_qc.py"
    step_path = _REPO_ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "logic" / "crown_implant_ratio_step.py"

    for p in (core_path, step_path):
        src = p.read_text(encoding="utf-8")
        assert "re.compile" not in src
        tree = ast.parse(src, filename=str(p))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        assert "re" not in imported
        assert "ivn" in imported
        if p == step_path:
            assert imported.isdisjoint({"slicer", "vtk", "qt", "PyQt5", "PyQt6", "PySide2", "PySide6"})

    th = _standard_thresholds()
    # Clean Vietnamese passes
    for vn_label in ("Hàm dưới: răng 46", "Răng-36", "Trụ hàm trên: vùng 26"):
        qc_vn = evaluate_crown_implant_ratio_qc(_balanced_spec(site_id=vn_label), thresholds=th, case_id=vn_label)
        diag_vn = crown_implant_ratio_diagnostics(qc_vn, case_tag=vn_label)
        assert diag_vn["status"] == "PASS"
        assert diag_vn["case_tag"] == vn_label

    # Zero-echo PHI / DICOM / F06 rejection with __cause__ is None
    qc_clean = evaluate_crown_implant_ratio_qc(_balanced_spec(), thresholds=th)
    poison_labels = (
        "PatientName_Nguyen_Van_A",
        "dob_1985_01_01",
        "doctor@clinic.vn",
        "+84-912-345-678",
        "StudyInstanceUID_12345",
        "AccessionNumber_42",
        "/Users/secret/case.dcm",
        "850 HU",
        "H.U_850",
        "D2 bone",
        "Misch_D3",
        "mat_do_xuong",
        "gray_value_800",
        "Hounsfield_900",
        "bmd_score",
        "H\u0423_850",
    )
    for bad in poison_labels:
        with pytest.raises(CrownImplantRatioError) as e_spec:
            _balanced_spec(site_id=bad)
        assert bad not in str(e_spec.value)
        assert e_spec.value.__cause__ is None

        with pytest.raises(CrownImplantRatioStepError) as e_step:
            crown_implant_ratio_diagnostics(qc_clean, case_tag=bad)
        assert bad not in str(e_step.value)
        assert e_step.value.__cause__ is None


# ---------------------------------------------------------------------------
# 7. ReviewGraph 100% Immutability
# ---------------------------------------------------------------------------


def test_review_graph_strict_immutability_and_type_check() -> None:
    rg = ReviewGraph()
    rg.add(Artifact(id="cir-46", kind="implant_plan", version=1, state="draft_ai"))
    before_a = copy.deepcopy(rg.a)
    before_log = copy.deepcopy(rg.log)

    qc = evaluate_crown_implant_ratio_qc(_balanced_spec(), thresholds=_standard_thresholds())
    diag = crown_implant_ratio_diagnostics(qc, case_tag="rg-check", review_graph=rg)

    assert diag["review_graph_attached"] is True
    assert diag["review_graph_mutated"] is False
    assert rg.a == before_a
    assert rg.log == before_log

    class FakeRG(ReviewGraph):
        pass

    for bogus_rg in ({"a": {}}, FakeRG(), "not-a-graph"):
        with pytest.raises(CrownImplantRatioStepError):
            crown_implant_ratio_diagnostics(qc, case_tag="rg-bad", review_graph=bogus_rg)


# ---------------------------------------------------------------------------
# 8. Real CBCT Clinical Demo Bundles (real_lower & real_upper)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case_key", ["real_lower", "real_upper"])
def test_real_clinical_bundle_smoke_pass_fail_se3_and_review_graph(case_key: str) -> None:
    bundle = real_sample.get_real_bundle(case_key)
    midx = reg_step.auto_mesh_index(bundle)
    verts = np.asarray(bundle.meshes[midx].vertices_lps, dtype=np.float64)
    assert verts.ndim == 2 and verts.shape[1] == 3 and verts.shape[0] > 100

    centroid = np.mean(verts, axis=0)
    # Coronal axis: +S (+Z) for lower arch, -S (-Z) for upper arch in CBCT_LPS
    axis_vec = (0.0, 0.0, 1.0) if case_key == "real_lower" else (0.0, 0.0, -1.0)
    u = np.asarray(axis_vec, dtype=np.float64)
    # Build an orthogonal radial buccal-lingual unit vector
    rad = np.array([1.0, 0.0, 0.0], dtype=np.float64)

    th = _standard_thresholds()
    ang_6 = math.radians(6.0)
    force_pass = -(math.cos(ang_6) * u + math.sin(ang_6) * rad)

    # Balanced molar crown anchored on real arch centroid -> PASS
    contact_pass = centroid + 9.0 * u + 0.6 * rad
    crown_sample = tuple(
        tuple(float(c) for c in (centroid + dz * u + dx * rad))
        for dx, dz in ((-1.5, 8.8), (0.6, 9.0), (1.5, 9.4))
    )
    spec_pass = CrownImplantBiomechSpec(
        site_id=f"{case_key}-site-46",
        platform_center_lps=tuple(float(c) for c in centroid),
        axis_apical_to_coronal_lps=axis_vec,
        implant_length_mm=10.0,
        implant_radius_mm=2.0,
        occlusal_contact_point_lps=tuple(float(c) for c in contact_pass),
        occlusal_force_dir_lps=tuple(float(c) for c in force_pass),
        crestal_bone_loss_mm=0.5,
        crown_vertices_lps=crown_sample,
    )
    qc_pass = evaluate_crown_implant_ratio_qc(spec_pass, thresholds=th, case_id=f"V2-142-{case_key}-pass")
    assert qc_pass.status == "PASS"
    assert qc_pass.passed is True
    assert qc_pass.failure_reasons == ()

    # Crestal-loss + cantilevered buccal cusp + steep bruxism load on same real arch -> FAIL
    ang_28 = math.radians(28.0)
    force_fail = -(math.cos(ang_28) * u + math.sin(ang_28) * rad)
    contact_fail = centroid + 10.5 * u + 3.0 * rad
    spec_fail = CrownImplantBiomechSpec(
        site_id=f"{case_key}-site-47",
        platform_center_lps=tuple(float(c) for c in centroid),
        axis_apical_to_coronal_lps=axis_vec,
        implant_length_mm=10.0,
        implant_radius_mm=2.0,
        occlusal_contact_point_lps=tuple(float(c) for c in contact_fail),
        occlusal_force_dir_lps=tuple(float(c) for c in force_fail),
        crestal_bone_loss_mm=3.5,
    )
    qc_fail = evaluate_crown_implant_ratio_qc(spec_fail, thresholds=th, case_id=f"V2-142-{case_key}-fail")
    assert qc_fail.status == "FAIL"
    assert set(qc_fail.failure_reasons) == {
        "CLINICAL_CI_RATIO_EXCEEDED",
        "OCCLUSAL_ECCENTRICITY_EXCEEDED",
        "ECCENTRICITY_TO_DIAMETER_EXCEEDED",
        "OFF_AXIS_LOAD_ANGLE_EXCEEDED",
        "BENDING_LEVER_INDEX_EXCEEDED",
        "INSUFFICIENT_INTRAOSSEOUS_ANCHORAGE",
    }

    # 16x SE(3) 1000 mm invariance on real-bundle geometry
    for rot, trans in _se3_transforms_16():
        t_qc = evaluate_crown_implant_ratio_qc(
            _transform_spec(spec_pass, rot, trans),
            thresholds=th,
            case_id=f"V2-142-{case_key}-se3",
        )
        assert t_qc.status == "PASS"
        for field_name in _METRIC_FIELDS:
            assert abs(getattr(t_qc, field_name) - getattr(qc_pass, field_name)) < 1e-11

    # Chairside diagnostics + ReviewGraph immutability + allow_nan=False JSON
    rg = ReviewGraph()
    rg.add(Artifact(id=f"{case_key}-plan", kind="implant_plan", version=1, state="draft_ai"))
    before_a = copy.deepcopy(rg.a)
    before_log = copy.deepcopy(rg.log)

    diag = crown_implant_ratio_diagnostics(
        [qc_pass, qc_fail],
        case_tag=f"Hàm lâm sàng: {case_key}",
        review_graph=rg,
    )
    assert diag["status"] == "FAIL"
    assert diag["n_sites"] == 2
    assert diag["passed_site_count"] == 1
    assert diag["failed_site_count"] == 1
    assert diag["evidence_tier"] == "ESTIMATED"
    assert diag["review_mode"] == "draft_ai"
    assert diag["requires_doctor_confirmation"] is True
    assert diag["phi_free"] is True
    assert diag["not_for_clinical_use"] is True
    assert diag["review_graph_attached"] is True
    assert diag["review_graph_mutated"] is False
    assert rg.a == before_a
    assert rg.log == before_log
    json.dumps(diag, allow_nan=False, ensure_ascii=False)
