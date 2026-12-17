"""V2-163 (BSP-M7-16): Comprehensive & adversarial test suite for All-on-X provisional pick-up cylinder QC."""
from __future__ import annotations

import collections
import copy
import dataclasses
import itertools
import json
import math
import os
import sys
import unicodedata
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SLICER_PKG_ROOT = _REPO_ROOT / "slicer" / "ImplantVN"
if str(_SLICER_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_SLICER_PKG_ROOT))

import ivn.phi_f06_guard as phi_guard
import ivn.provisional_pickup_qc as ppqc
from ivn.provisional_pickup_qc import (
    PROVISIONAL_PICKUP_FAILURE_REASONS,
    ConversionProsthesisEnvelopeSpec,
    PickupCylinderSpec,
    ProvisionalPickupQC,
    ProvisionalPickupQCError,
    ProvisionalPickupThresholds,
    evaluate_provisional_pickup_qc,
)
from ivn.review import Artifact, ReviewGraph
from ImplantVNLib.logic.provisional_pickup_step import (
    ProvisionalPickupStepError,
    provisional_pickup_diagnostics,
)


def _baseline_thresholds() -> ProvisionalPickupThresholds:
    return ProvisionalPickupThresholds(
        min_trimmed_retention_height_mm=4.0,
        min_retention_grooves=2,
        min_opposing_occlusal_clearance_mm=2.0,
        min_surrounding_acrylic_wall_mm=1.5,
        min_inter_cylinder_clearance_mm=2.0,
        max_labial_flare_component_cos=0.35,
    )


def _baseline_envelope() -> ConversionProsthesisEnvelopeSpec:
    return ConversionProsthesisEnvelopeSpec(
        opposing_plane_point_lps=(0.0, 0.0, 9.0),
        occlusal_up_normal_lps=(0.0, 0.0, 1.0),
        provisional_buccolingual_half_width_mm=4.5,
        labial_emergence_margin_deg=15.0,
    )


def _baseline_allon4_cylinders() -> Tuple[PickupCylinderSpec, ...]:
    """Analytical 4-cylinder All-on-4 mandibular denture conversion."""
    tilt_distal = math.radians(15.0)
    s15, c15 = math.sin(tilt_distal), math.cos(tilt_distal)
    return (
        PickupCylinderSpec(
            site_id="MUA-35",
            base_center_lps=(-16.0, 4.0, 0.0),
            axis_apical_to_coronal_lps=(s15, 0.0, c15),
            outer_radius_mm=1.8,
            trimmed_height_mm=5.5,
            retention_groove_count=3,
            labial_dir_lps=(-0.7071067811865476, -0.7071067811865476, 0.0),
        ),
        PickupCylinderSpec(
            site_id="MUA-32",
            base_center_lps=(-6.0, -4.0, 0.0),
            axis_apical_to_coronal_lps=(0.0, 0.0, 1.0),
            outer_radius_mm=1.8,
            trimmed_height_mm=5.5,
            retention_groove_count=3,
            labial_dir_lps=(0.0, -1.0, 0.0),
        ),
        PickupCylinderSpec(
            site_id="MUA-42",
            base_center_lps=(6.0, -4.0, 0.0),
            axis_apical_to_coronal_lps=(0.0, 0.0, 1.0),
            outer_radius_mm=1.8,
            trimmed_height_mm=5.5,
            retention_groove_count=3,
            labial_dir_lps=(0.0, -1.0, 0.0),
        ),
        PickupCylinderSpec(
            site_id="MUA-45",
            base_center_lps=(16.0, 4.0, 0.0),
            axis_apical_to_coronal_lps=(-s15, 0.0, c15),
            outer_radius_mm=1.8,
            trimmed_height_mm=5.5,
            retention_groove_count=3,
            labial_dir_lps=(0.7071067811865476, -0.7071067811865476, 0.0),
        ),
    )


def _random_rotation_matrix(rng: np.random.Generator) -> np.ndarray:
    """Haar-uniform proper rotation R in SO(3) via QR decomposition."""
    mat = rng.normal(size=(3, 3))
    q, r = np.linalg.qr(mat)
    d = np.sign(np.diag(r))
    d[d == 0.0] = 1.0
    q = q @ np.diag(d)
    if np.linalg.det(q) < 0.0:
        q[:, 0] = -q[:, 0]
    return q


def _transform_se3(
    cylinders: Tuple[PickupCylinderSpec, ...],
    envelope: ConversionProsthesisEnvelopeSpec,
    rot: np.ndarray,
    trans: np.ndarray,
) -> Tuple[Tuple[PickupCylinderSpec, ...], ConversionProsthesisEnvelopeSpec]:
    def _rp(p: Tuple[float, float, float]) -> Tuple[float, float, float]:
        v = rot @ np.asarray(p, dtype=np.float64) + trans
        return (float(v[0]), float(v[1]), float(v[2]))

    def _rv(d: Tuple[float, float, float]) -> Tuple[float, float, float]:
        v = rot @ np.asarray(d, dtype=np.float64)
        return (float(v[0]), float(v[1]), float(v[2]))

    t_cyls = tuple(
        PickupCylinderSpec(
            site_id=c.site_id,
            base_center_lps=_rp(c.base_center_lps),
            axis_apical_to_coronal_lps=_rv(c.axis_apical_to_coronal_lps),
            outer_radius_mm=c.outer_radius_mm,
            trimmed_height_mm=c.trimmed_height_mm,
            retention_groove_count=c.retention_groove_count,
            labial_dir_lps=_rv(c.labial_dir_lps),
        )
        for c in cylinders
    )
    t_env = ConversionProsthesisEnvelopeSpec(
        opposing_plane_point_lps=_rp(envelope.opposing_plane_point_lps),
        occlusal_up_normal_lps=_rv(envelope.occlusal_up_normal_lps),
        provisional_buccolingual_half_width_mm=envelope.provisional_buccolingual_half_width_mm,
        labial_emergence_margin_deg=envelope.labial_emergence_margin_deg,
    )
    return t_cyls, t_env


def test_analytical_allon4_conversion_pass_and_wrapper() -> None:
    cyls = _baseline_allon4_cylinders()
    env = _baseline_envelope()
    thr = _baseline_thresholds()
    qc = evaluate_provisional_pickup_qc(cyls, envelope=env, thresholds=thr, case_id="PKP-ALLON4")

    assert qc.status == "PASS"
    assert qc.passed is True
    assert qc.failure_reasons == ()
    assert qc.n_cylinders == 4
    assert qc.evidence_tier == "ESTIMATED"
    assert qc.review_mode == "draft_ai"
    assert qc.requires_doctor_confirmation is True
    assert qc.phi_free is True
    assert qc.not_for_clinical_use is True

    # Analytical verification of distal tilted cylinder (15 deg mesially, labial at 45 deg):
    # top_z = 5.5 * cos(15) = 5.31259...; rim overhang = 1.8 * sin(15) = 0.46587...
    # distal opp_clr = 9.0 - 5.31259 - 0.46587 = 3.22153 < anterior opp_clr = 3.5.
    exp_opp = 9.0 - 5.5 * math.cos(math.radians(15.0)) - 1.8 * math.sin(math.radians(15.0))
    # distal |dot(axis, labial_perp)| = sin(15) * cos(45) -> wall = 4.5 - 1.8 - 5.5*sin(15)*sqrt(0.5)
    exp_wall = 4.5 - 1.8 - 5.5 * math.sin(math.radians(15.0)) * math.sqrt(0.5)
    # Closest pair: MUA-35 (-16,4,0) tilted 15 deg mesially -> top x = -16 + 5.5*sin(15) = -14.5765,
    # to vertical MUA-32 (-6,-4,0) at same height -> hypot(-14.5765 - (-6), 4 - (-4)) - 3.6 = 8.12843855 mm
    # (tighter than anterior pair MUA-32/MUA-42 at 12.0 - 3.6 = 8.4 mm!).
    exp_inter = math.hypot((-16.0 + 5.5 * math.sin(math.radians(15.0))) - (-6.0), 4.0 - (-4.0)) - 3.6
    assert math.isclose(qc.min_trimmed_height_mm, 5.5, abs_tol=1e-12)
    assert qc.min_retention_grooves_observed == 3
    assert math.isclose(qc.min_opposing_clearance_mm, exp_opp, abs_tol=1e-12)
    assert math.isclose(qc.min_acrylic_wall_mm, exp_wall, abs_tol=1e-12)
    assert qc.min_inter_cylinder_clearance_mm is not None
    assert math.isclose(qc.min_inter_cylinder_clearance_mm, exp_inter, abs_tol=1e-12)
    assert math.isclose(qc.max_labial_alignment_cos, 0.0, abs_tol=1e-12)
    assert math.isclose(qc.min_labial_emergence_angle_deg, 90.0, abs_tol=1e-12)

    diag = provisional_pickup_diagnostics(qc, case_tag="Hàm dưới: răng 46")
    assert diag["overall_status"] == "PASS"
    assert diag["status"] == "PASS"
    assert diag["passed"] is True
    assert diag["evidence_tier"] == "ESTIMATED"
    assert diag["review_mode"] == "draft_ai"
    assert diag["requires_doctor_confirmation"] is True
    assert diag["approval"] == "not_approved"
    assert diag["phi_free"] is True
    assert diag["not_for_clinical_use"] is True
    assert diag["n_cases"] == 1
    assert diag["n_cylinders_total"] == 4
    assert diag["blocking_reasons"] == []
    encoded = json.dumps(diag, allow_nan=False, ensure_ascii=False)
    assert "PKP-ALLON4" in encoded


def test_short_trimmed_height_and_zero_grooves_fail() -> None:
    env = _baseline_envelope()
    thr = _baseline_thresholds()

    short_cyl = PickupCylinderSpec(
        site_id="MUA-32",
        base_center_lps=(0.0, 0.0, 0.0),
        axis_apical_to_coronal_lps=(0.0, 0.0, 1.0),
        outer_radius_mm=1.8,
        trimmed_height_mm=3.2,
        retention_groove_count=3,
        labial_dir_lps=(0.0, -1.0, 0.0),
    )
    qc_short = evaluate_provisional_pickup_qc([short_cyl], envelope=env, thresholds=thr)
    assert qc_short.status == "FAIL"
    assert qc_short.passed is False
    assert qc_short.failure_reasons == ("CYLINDER_RETENTION_HEIGHT_TOO_SHORT",)
    assert qc_short.min_inter_cylinder_clearance_mm is None

    no_groove_cyl = PickupCylinderSpec(
        site_id="MUA-32",
        base_center_lps=(0.0, 0.0, 0.0),
        axis_apical_to_coronal_lps=(0.0, 0.0, 1.0),
        outer_radius_mm=1.8,
        trimmed_height_mm=5.0,
        retention_groove_count=0,
        labial_dir_lps=(0.0, -1.0, 0.0),
    )
    qc_grooves = evaluate_provisional_pickup_qc([no_groove_cyl], envelope=env, thresholds=thr)
    assert qc_grooves.status == "FAIL"
    assert qc_grooves.failure_reasons == ("INSUFFICIENT_RETENTION_GROOVES",)


def test_tilted_cylinder_rim_poking_into_opposing_occlusion_fails_even_when_center_clears() -> None:
    """Rim overhang outer_radius * sin(tilt) must catch interference even when cylinder top center clears."""
    tilt = math.radians(30.0)
    # Cylinder tilted 30 deg mesially (+X) so labial_cos = 0 and acrylic wall stays thick.
    # center_top_z = 5.0 * cos(30) = 4.330127 mm; plane at z = 6.60 mm -> center clearance = +2.269873 mm (> 2.0!).
    # Rim overhang = 2.0 * sin(30) = 1.000 mm -> true rim clearance = +1.269873 mm (< 2.0 FAIL!).
    cyl = PickupCylinderSpec(
        site_id="MUA-35",
        base_center_lps=(0.0, 0.0, 0.0),
        axis_apical_to_coronal_lps=(math.sin(tilt), 0.0, math.cos(tilt)),
        outer_radius_mm=2.0,
        trimmed_height_mm=5.0,
        retention_groove_count=3,
        labial_dir_lps=(0.0, -1.0, 0.0),
    )
    env = ConversionProsthesisEnvelopeSpec(
        opposing_plane_point_lps=(0.0, 0.0, 6.60),
        occlusal_up_normal_lps=(0.0, 0.0, 1.0),
        provisional_buccolingual_half_width_mm=5.0,
        labial_emergence_margin_deg=15.0,
    )
    thr = _baseline_thresholds()

    center_top_clr = 6.60 - 5.0 * math.cos(tilt)
    assert center_top_clr > thr.min_opposing_occlusal_clearance_mm

    qc = evaluate_provisional_pickup_qc([cyl], envelope=env, thresholds=thr)
    exp_rim_clr = center_top_clr - 2.0 * math.sin(tilt)
    assert math.isclose(qc.min_opposing_clearance_mm, exp_rim_clr, abs_tol=1e-12)
    assert qc.status == "FAIL"
    assert qc.failure_reasons == ("OPPOSING_OCCLUSAL_INTERFERENCE",)

    # Coronal cylinder whose base already protrudes above the opposing plane must FAIL with negative clearance.
    high_base_cyl = PickupCylinderSpec(
        site_id="MUA-HIGH-BASE",
        base_center_lps=(0.0, 0.0, 7.5),
        axis_apical_to_coronal_lps=(0.0, 0.0, 1.0),
        outer_radius_mm=1.5,
        trimmed_height_mm=5.0,
        retention_groove_count=3,
        labial_dir_lps=(0.0, -1.0, 0.0),
    )
    qc_high = evaluate_provisional_pickup_qc([high_base_cyl], envelope=env, thresholds=thr)
    assert qc_high.min_opposing_clearance_mm == pytest.approx(-5.9, abs=1e-12)
    assert qc_high.status == "FAIL"
    assert "OPPOSING_OCCLUSAL_INTERFERENCE" in qc_high.failure_reasons

    # Inverted (apically-directed) cylinder MUST fail closed rather than silently ignoring trimmed height.
    inv_cyl = PickupCylinderSpec(
        site_id="MUA-INV",
        base_center_lps=(0.0, 0.0, 7.5),
        axis_apical_to_coronal_lps=(0.0, 0.0, -1.0),
        outer_radius_mm=1.5,
        trimmed_height_mm=5.0,
        retention_groove_count=3,
        labial_dir_lps=(0.0, -1.0, 0.0),
    )
    with pytest.raises(ProvisionalPickupQCError, match="MUST_POINT_CORONALLY"):
        evaluate_provisional_pickup_qc([inv_cyl], envelope=env, thresholds=thr)


def test_tilted_cylinder_thins_buccal_and_lingual_acrylic_wall_fail() -> None:
    """Tilting buccally or lingually thins surrounding acrylic wall via trimmed_height * |dot(axis, labial_perp)|."""
    env = ConversionProsthesisEnvelopeSpec(
        opposing_plane_point_lps=(0.0, 0.0, 12.0),
        occlusal_up_normal_lps=(0.0, 0.0, 1.0),
        provisional_buccolingual_half_width_mm=4.2,
        labial_emergence_margin_deg=15.0,
    )
    thr = ProvisionalPickupThresholds(
        min_trimmed_retention_height_mm=4.0,
        min_retention_grooves=2,
        min_opposing_occlusal_clearance_mm=2.0,
        min_surrounding_acrylic_wall_mm=1.5,
        min_inter_cylinder_clearance_mm=2.0,
        max_labial_flare_component_cos=0.50,
    )
    # 18 deg tilt toward labial: sin(18) = 0.309017 <= 0.50 (labial angle OK),
    # acrylic_wall = 4.2 - 1.8 - 6.0 * sin(18) = 2.4 - 1.854102 = 0.545898 mm (< 1.5 -> FAIL!).
    ang = math.radians(18.0)
    buccal_cyl = PickupCylinderSpec(
        site_id="MUA-B",
        base_center_lps=(0.0, 0.0, 0.0),
        axis_apical_to_coronal_lps=(0.0, -math.sin(ang), math.cos(ang)),
        outer_radius_mm=1.8,
        trimmed_height_mm=6.0,
        retention_groove_count=3,
        labial_dir_lps=(0.0, -1.0, 0.0),
    )
    qc_b = evaluate_provisional_pickup_qc([buccal_cyl], envelope=env, thresholds=thr)
    exp_wall = 4.2 - 1.8 - 6.0 * math.sin(ang)
    assert math.isclose(qc_b.min_acrylic_wall_mm, exp_wall, abs_tol=1e-12)
    assert qc_b.status == "FAIL"
    assert qc_b.failure_reasons == ("PROVISIONAL_ACRYLIC_WALL_TOO_THIN",)

    # Symmetric lingual tilt (+Y) also thins the lingual acrylic wall without labial emergence violation!
    lingual_cyl = PickupCylinderSpec(
        site_id="MUA-L",
        base_center_lps=(0.0, 0.0, 0.0),
        axis_apical_to_coronal_lps=(0.0, math.sin(ang), math.cos(ang)),
        outer_radius_mm=1.8,
        trimmed_height_mm=6.0,
        retention_groove_count=3,
        labial_dir_lps=(0.0, -1.0, 0.0),
    )
    qc_l = evaluate_provisional_pickup_qc([lingual_cyl], envelope=env, thresholds=thr)
    assert math.isclose(qc_l.min_acrylic_wall_mm, exp_wall, abs_tol=1e-12)
    assert qc_l.max_labial_alignment_cos < 0.0
    assert qc_l.status == "FAIL"
    assert qc_l.failure_reasons == ("PROVISIONAL_ACRYLIC_WALL_TOO_THIN",)


def test_converging_and_skew_adjacent_cylinders_collision_fail() -> None:
    """Adjacent cylinders clear at bases (8 mm) but converging coronally must be caught via 3D segment distance."""
    env = ConversionProsthesisEnvelopeSpec(
        opposing_plane_point_lps=(0.0, 0.0, 14.0),
        occlusal_up_normal_lps=(0.0, 0.0, 1.0),
        provisional_buccolingual_half_width_mm=5.0,
        labial_emergence_margin_deg=15.0,
    )
    thr = _baseline_thresholds()
    ang = math.radians(30.0)
    # Bases at x = -4.0 and x = +4.0 (8 mm apart), height 6 mm, tilted 30 deg toward each other:
    # top centers at x = -4 + 3 = -1.0 and x = +4 - 3 = +1.0 -> top centerline separation = 2.0 mm!
    # With r = 1.8 mm each -> clearance = 2.0 - 3.6 = -1.6 mm (physical collision!).
    c1 = PickupCylinderSpec(
        site_id="MUA-31",
        base_center_lps=(-4.0, 0.0, 0.0),
        axis_apical_to_coronal_lps=(math.sin(ang), 0.0, math.cos(ang)),
        outer_radius_mm=1.8,
        trimmed_height_mm=6.0,
        retention_groove_count=3,
        labial_dir_lps=(0.0, -1.0, 0.0),
    )
    c2 = PickupCylinderSpec(
        site_id="MUA-41",
        base_center_lps=(4.0, 0.0, 0.0),
        axis_apical_to_coronal_lps=(-math.sin(ang), 0.0, math.cos(ang)),
        outer_radius_mm=1.8,
        trimmed_height_mm=6.0,
        retention_groove_count=3,
        labial_dir_lps=(0.0, -1.0, 0.0),
    )
    qc = evaluate_provisional_pickup_qc([c1, c2], envelope=env, thresholds=thr)
    assert qc.min_inter_cylinder_clearance_mm is not None
    assert math.isclose(qc.min_inter_cylinder_clearance_mm, 2.0 - 3.6, abs_tol=1e-12)
    assert qc.status == "FAIL"
    assert qc.failure_reasons == ("INTER_CYLINDER_COLLISION_OR_CROWDING",)

    # Skew crossing segments whose closest approach is strictly in the interior (s=0.5, t=0.5),
    # separated only along Y by 3.0 mm -> clearance = 3.0 - 3.6 = -0.6 mm!
    d_skew = math.sqrt(0.5)
    s1 = PickupCylinderSpec(
        site_id="MUA-S1",
        base_center_lps=(-2.0, 0.0, 0.0),
        axis_apical_to_coronal_lps=(d_skew, 0.0, d_skew),
        outer_radius_mm=1.8,
        trimmed_height_mm=4.0 * math.sqrt(2.0),
        retention_groove_count=3,
        labial_dir_lps=(0.0, -1.0, 0.0),
    )
    s2 = PickupCylinderSpec(
        site_id="MUA-S2",
        base_center_lps=(2.0, 3.0, 0.0),
        axis_apical_to_coronal_lps=(-d_skew, 0.0, d_skew),
        outer_radius_mm=1.8,
        trimmed_height_mm=4.0 * math.sqrt(2.0),
        retention_groove_count=3,
        labial_dir_lps=(0.0, -1.0, 0.0),
    )
    qc_skew = evaluate_provisional_pickup_qc([s1, s2], envelope=env, thresholds=thr)
    assert qc_skew.min_inter_cylinder_clearance_mm is not None
    assert math.isclose(qc_skew.min_inter_cylinder_clearance_mm, 3.0 - 3.6, abs_tol=1e-12)
    assert qc_skew.status == "FAIL"
    assert "INTER_CYLINDER_COLLISION_OR_CROWDING" in qc_skew.failure_reasons


def test_labial_esthetic_emergence_violation_both_cos_and_margin_deg() -> None:
    env = ConversionProsthesisEnvelopeSpec(
        opposing_plane_point_lps=(0.0, 0.0, 15.0),
        occlusal_up_normal_lps=(0.0, 0.0, 1.0),
        provisional_buccolingual_half_width_mm=8.0,
        labial_emergence_margin_deg=15.0,
    )
    thr = _baseline_thresholds()
    # 30 deg facial flare -> dot(axis, labial) = sin(30) = 0.50 > 0.35 -> FAIL!
    ang = math.radians(30.0)
    cyl = PickupCylinderSpec(
        site_id="MUA-11",
        base_center_lps=(0.0, 0.0, 0.0),
        axis_apical_to_coronal_lps=(0.0, -math.sin(ang), math.cos(ang)),
        outer_radius_mm=1.8,
        trimmed_height_mm=5.0,
        retention_groove_count=3,
        labial_dir_lps=(0.0, -1.0, 0.0),
    )
    qc = evaluate_provisional_pickup_qc([cyl], envelope=env, thresholds=thr)
    assert math.isclose(qc.max_labial_alignment_cos, 0.5, abs_tol=1e-12)
    assert math.isclose(qc.min_labial_emergence_angle_deg, 60.0, abs_tol=1e-12)
    assert qc.status == "FAIL"
    assert qc.failure_reasons == ("LABIAL_ESTHETIC_EMERGENCE_VIOLATION",)

    # Envelope labial_emergence_margin_deg actively enforces angle(axis, labial) >= margin_deg
    # even if max_labial_flare_component_cos is set permissively high.
    env_strict_margin = ConversionProsthesisEnvelopeSpec(
        opposing_plane_point_lps=(0.0, 0.0, 15.0),
        occlusal_up_normal_lps=(0.0, 0.0, 1.0),
        provisional_buccolingual_half_width_mm=8.0,
        labial_emergence_margin_deg=65.0,
    )
    thr_lax_cos = ProvisionalPickupThresholds(
        min_trimmed_retention_height_mm=4.0,
        min_retention_grooves=2,
        min_opposing_occlusal_clearance_mm=2.0,
        min_surrounding_acrylic_wall_mm=1.5,
        min_inter_cylinder_clearance_mm=2.0,
        max_labial_flare_component_cos=0.90,
    )
    qc_margin = evaluate_provisional_pickup_qc([cyl], envelope=env_strict_margin, thresholds=thr_lax_cos)
    assert qc_margin.status == "FAIL"
    assert qc_margin.failure_reasons == ("LABIAL_ESTHETIC_EMERGENCE_VIOLATION",)


def test_all_six_failure_reasons_simultaneous_canonical_order() -> None:
    env = ConversionProsthesisEnvelopeSpec(
        opposing_plane_point_lps=(0.0, 0.0, 3.0),
        occlusal_up_normal_lps=(0.0, 0.0, 1.0),
        provisional_buccolingual_half_width_mm=3.0,
        labial_emergence_margin_deg=15.0,
    )
    thr = _baseline_thresholds()
    ang = math.radians(35.0)
    c1 = PickupCylinderSpec(
        site_id="MUA-1",
        base_center_lps=(0.0, 0.0, 0.0),
        axis_apical_to_coronal_lps=(0.0, -math.sin(ang), math.cos(ang)),
        outer_radius_mm=1.8,
        trimmed_height_mm=3.0,
        retention_groove_count=1,
        labial_dir_lps=(0.0, -1.0, 0.0),
    )
    c2 = PickupCylinderSpec(
        site_id="MUA-2",
        base_center_lps=(2.5, 0.0, 0.0),
        axis_apical_to_coronal_lps=(0.0, 0.0, 1.0),
        outer_radius_mm=1.8,
        trimmed_height_mm=3.0,
        retention_groove_count=1,
        labial_dir_lps=(0.0, -1.0, 0.0),
    )
    qc = evaluate_provisional_pickup_qc([c1, c2], envelope=env, thresholds=thr)
    assert qc.status == "FAIL"
    assert qc.failure_reasons == PROVISIONAL_PICKUP_FAILURE_REASONS


def test_se3_1000mm_invariance_ulp_boundary_and_permutation_invariance() -> None:
    """16x SE(3) 1000 mm invariance (< 1e-11), exact ULP boundary stability, and 24x permutation invariance."""
    cyls = _baseline_allon4_cylinders()
    env = _baseline_envelope()
    thr = _baseline_thresholds()
    ref = evaluate_provisional_pickup_qc(cyls, envelope=env, thresholds=thr)

    # All 4! = 24 permutations must be bit-identical.
    for perm in itertools.permutations(cyls):
        q_perm = evaluate_provisional_pickup_qc(list(perm), envelope=env, thresholds=thr)
        assert q_perm.status == ref.status
        assert q_perm.failure_reasons == ref.failure_reasons
        assert q_perm.min_trimmed_height_mm == ref.min_trimmed_height_mm
        assert q_perm.min_opposing_clearance_mm == ref.min_opposing_clearance_mm
        assert q_perm.min_acrylic_wall_mm == ref.min_acrylic_wall_mm
        assert q_perm.min_inter_cylinder_clearance_mm == ref.min_inter_cylinder_clearance_mm
        assert q_perm.max_labial_alignment_cos == ref.max_labial_alignment_cos
        assert q_perm.min_labial_emergence_angle_deg == ref.min_labial_emergence_angle_deg

    # 16 random SO(3) + ||t|| = 1000 mm transforms must agree to < 1e-11.
    rng = np.random.default_rng(20260163)
    for _ in range(16):
        rot = _random_rotation_matrix(rng)
        t_dir = rng.normal(size=3)
        t_dir = t_dir / np.linalg.norm(t_dir)
        trans = t_dir * 1000.0
        t_cyls, t_env = _transform_se3(cyls, env, rot, trans)
        q_t = evaluate_provisional_pickup_qc(t_cyls, envelope=t_env, thresholds=thr)
        assert q_t.status == ref.status
        assert q_t.failure_reasons == ref.failure_reasons
        assert abs(q_t.min_trimmed_height_mm - ref.min_trimmed_height_mm) < 1e-11
        assert abs(q_t.min_opposing_clearance_mm - ref.min_opposing_clearance_mm) < 1e-11
        assert abs(q_t.min_acrylic_wall_mm - ref.min_acrylic_wall_mm) < 1e-11
        assert q_t.min_inter_cylinder_clearance_mm is not None and ref.min_inter_cylinder_clearance_mm is not None
        assert abs(q_t.min_inter_cylinder_clearance_mm - ref.min_inter_cylinder_clearance_mm) < 1e-11
        assert abs(q_t.max_labial_alignment_cos - ref.max_labial_alignment_cos) < 1e-11
        assert abs(q_t.min_labial_emergence_angle_deg - ref.min_labial_emergence_angle_deg) < 1e-11

    # Exact ULP boundary stability: set thresholds EXACTLY equal to analytical metrics,
    # then verify PASS holds across all 16 SE(3) 1000 mm transforms!
    exact_thr = ProvisionalPickupThresholds(
        min_trimmed_retention_height_mm=ref.min_trimmed_height_mm,
        min_retention_grooves=ref.min_retention_grooves_observed,
        min_opposing_occlusal_clearance_mm=ref.min_opposing_clearance_mm,
        min_surrounding_acrylic_wall_mm=ref.min_acrylic_wall_mm,
        min_inter_cylinder_clearance_mm=float(ref.min_inter_cylinder_clearance_mm),
        max_labial_flare_component_cos=ref.max_labial_alignment_cos,
    )
    for _ in range(16):
        rot = _random_rotation_matrix(rng)
        t_dir = rng.normal(size=3)
        trans = (t_dir / np.linalg.norm(t_dir)) * 1000.0
        t_cyls, t_env = _transform_se3(cyls, env, rot, trans)
        q_b = evaluate_provisional_pickup_qc(t_cyls, envelope=t_env, thresholds=exact_thr)
        assert q_b.status == "PASS", f"ULP boundary drifted under SE(3) 1000 mm: {q_b.failure_reasons}"


def test_extreme_direction_scale_1e200_and_1e_minus_320_safety() -> None:
    """Overflow/underflow-safe unit normalization for 1e200 and subnormal 1e-320 direction vectors."""
    thr = _baseline_thresholds()
    for scale in (1.0e200, 1.0e-320):
        env = ConversionProsthesisEnvelopeSpec(
            opposing_plane_point_lps=(0.0, 0.0, 9.0),
            occlusal_up_normal_lps=(0.0, 0.0, scale),
            provisional_buccolingual_half_width_mm=4.5,
            labial_emergence_margin_deg=15.0,
        )
        cyl = PickupCylinderSpec(
            site_id="MUA-EXTREME",
            base_center_lps=(0.0, 0.0, 0.0),
            axis_apical_to_coronal_lps=(0.0, 0.0, scale),
            outer_radius_mm=1.8,
            trimmed_height_mm=5.5,
            retention_groove_count=3,
            labial_dir_lps=(0.0, -scale, 0.0),
        )
        qc = evaluate_provisional_pickup_qc([cyl], envelope=env, thresholds=thr)
        assert qc.status == "PASS"
        assert math.isclose(qc.min_opposing_clearance_mm, 3.5, abs_tol=1e-12)
        assert math.isclose(qc.min_acrylic_wall_mm, 2.7, abs_tol=1e-12)
        assert math.isclose(qc.max_labial_alignment_cos, 0.0, abs_tol=1e-12)
        assert math.isclose(qc.min_labial_emergence_angle_deg, 90.0, abs_tol=1e-12)
        diag = provisional_pickup_diagnostics(qc)
        assert diag["overall_status"] == "PASS"
        assert diag["cases"][0]["cylinders"][0]["axis_unit_lps"] == [0.0, 0.0, 1.0]


def test_hostile_scalars_containers_and_nfc_nfd_nfkc_duplicates_rejected() -> None:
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

    env = _baseline_envelope()
    thr = _baseline_thresholds()

    # Bool / np.bool_ / NaN / Inf / 10**400 / EvilFloat / EvilInt / EvilStr / UserList / deque
    bad_cyl_kwargs = [
        {"site_id": EvilStr("MUA-32")},
        {"base_center_lps": (True, 0.0, 0.0)},
        {"base_center_lps": (np.bool_(False), 0.0, 0.0)},
        {"base_center_lps": collections.UserList([0.0, 0.0, 0.0])},
        {"base_center_lps": collections.deque([0.0, 0.0, 0.0])},
        {"base_center_lps": EvilList([0.0, 0.0, 0.0])},
        {"base_center_lps": EvilTuple((0.0, 0.0, 0.0))},
        {"base_center_lps": (float("nan"), 0.0, 0.0)},
        {"base_center_lps": (float("inf"), 0.0, 0.0)},
        {"base_center_lps": (10**400, 0.0, 0.0)},
        {"axis_apical_to_coronal_lps": (0.0, 0.0, 0.0)},
        {"axis_apical_to_coronal_lps": (0.0, 0.0, float("nan"))},
        {"outer_radius_mm": EvilFloat(1.8)},
        {"outer_radius_mm": 0.0},
        {"outer_radius_mm": -1.0},
        {"outer_radius_mm": True},
        {"trimmed_height_mm": 10**400},
        {"retention_groove_count": True},
        {"retention_groove_count": np.bool_(True)},
        {"retention_groove_count": EvilInt(3)},
        {"retention_groove_count": -1},
        {"retention_groove_count": 3.0},
        {"labial_dir_lps": (0.0, 0.0, 0.0)},
    ]
    for override in bad_cyl_kwargs:
        kw = dict(
            site_id="MUA-32",
            base_center_lps=(0.0, 0.0, 0.0),
            axis_apical_to_coronal_lps=(0.0, 0.0, 1.0),
            outer_radius_mm=1.8,
            trimmed_height_mm=5.5,
            retention_groove_count=3,
            labial_dir_lps=(0.0, -1.0, 0.0),
        )
        kw.update(override)
        with pytest.raises(ProvisionalPickupQCError):
            PickupCylinderSpec(**kw)

    # labial_dir_lps parallel to occlusal_up_normal_lps must fail closed
    parallel_labial = PickupCylinderSpec(
        site_id="MUA-PAR",
        base_center_lps=(0.0, 0.0, 0.0),
        axis_apical_to_coronal_lps=(0.0, 0.0, 1.0),
        outer_radius_mm=1.8,
        trimmed_height_mm=5.5,
        retention_groove_count=3,
        labial_dir_lps=(0.0, 0.0, 1.0),
    )
    with pytest.raises(ProvisionalPickupQCError):
        evaluate_provisional_pickup_qc([parallel_labial], envelope=env, thresholds=thr)

    # Envelope & threshold invalid inputs
    with pytest.raises(ProvisionalPickupQCError):
        ConversionProsthesisEnvelopeSpec((0.0, 0.0, 9.0), (0.0, 0.0, 1.0), 4.5, 90.0)
    with pytest.raises(ProvisionalPickupQCError):
        ConversionProsthesisEnvelopeSpec((0.0, 0.0, 9.0), (0.0, 0.0, 0.0), 4.5, 15.0)
    with pytest.raises(ProvisionalPickupQCError):
        ProvisionalPickupThresholds(4.0, 2, 2.0, 1.5, 2.0, 1.01)
    with pytest.raises(ProvisionalPickupQCError):
        ProvisionalPickupThresholds(4.0, True, 2.0, 1.5, 2.0, 0.35)

    # Empty cylinders & hostile container types
    c_ok = _baseline_allon4_cylinders()[0]
    for bad_seq in ([], collections.UserList([c_ok]), collections.deque([c_ok]), EvilList([c_ok])):
        with pytest.raises(ProvisionalPickupQCError):
            evaluate_provisional_pickup_qc(bad_seq, envelope=env, thresholds=thr)  # type: ignore[arg-type]

    # NFC / NFD / NFKC / casefold duplicate site_id rejection
    nfc_id = unicodedata.normalize("NFC", "Răng-46")
    nfd_id = unicodedata.normalize("NFD", "Răng-46")
    assert nfc_id != nfd_id
    c_nfc = dataclasses.replace(c_ok, site_id=nfc_id, base_center_lps=(-8.0, 0.0, 0.0))
    c_nfd = dataclasses.replace(c_ok, site_id=nfd_id, base_center_lps=(8.0, 0.0, 0.0))
    with pytest.raises(ProvisionalPickupQCError):
        evaluate_provisional_pickup_qc([c_nfc, c_nfd], envelope=env, thresholds=thr)

    # Casefold / NFKC duplicate (fullwidth M vs ASCII M)
    c_fw = dataclasses.replace(c_ok, site_id="\uff2dUA-35", base_center_lps=(8.0, 0.0, 0.0))
    with pytest.raises(ProvisionalPickupQCError):
        evaluate_provisional_pickup_qc([c_ok, c_fw], envelope=env, thresholds=thr)


def test_tampering_property_shadowing_evil_keys_and_monkeypatch_blocked(monkeypatch: pytest.MonkeyPatch) -> None:
    class EvilStr(str):
        pass

    env = _baseline_envelope()
    thr = _baseline_thresholds()
    failing_cyl = PickupCylinderSpec(
        site_id="MUA-SHORT",
        base_center_lps=(0.0, 0.0, 0.0),
        axis_apical_to_coronal_lps=(0.0, 0.0, 1.0),
        outer_radius_mm=1.8,
        trimmed_height_mm=2.5,
        retention_groove_count=0,
        labial_dir_lps=(0.0, -1.0, 0.0),
    )
    qc_fail = evaluate_provisional_pickup_qc([failing_cyl], envelope=env, thresholds=thr)
    assert qc_fail.status == "FAIL"

    # 1. Forged PASS via dataclasses.replace must fail in __post_init__ / validate.
    with pytest.raises(ProvisionalPickupQCError):
        dataclasses.replace(qc_fail, status="PASS", passed=True, failure_reasons=())

    # 2. Forged PASS via object.__new__ + object.__setattr__ (bypassing __post_init__).
    forged = object.__new__(ProvisionalPickupQC)
    for k, v in object.__getattribute__(qc_fail, "__dict__").items():
        object.__setattr__(forged, k, v)
    object.__setattr__(forged, "status", "PASS")
    object.__setattr__(forged, "passed", True)
    object.__setattr__(forged, "failure_reasons", ())
    with pytest.raises(ProvisionalPickupQCError):
        forged.validate()
    with pytest.raises(ProvisionalPickupStepError):
        provisional_pickup_diagnostics(forged)

    # 3. EvilStr key injection in __dict__.
    qc_pass = evaluate_provisional_pickup_qc(_baseline_allon4_cylinders(), envelope=env, thresholds=thr)
    evil_key_qc = object.__new__(ProvisionalPickupQC)
    raw_d = object.__getattribute__(evil_key_qc, "__dict__")
    for k, v in object.__getattribute__(qc_pass, "__dict__").items():
        raw_d[EvilStr(k) if k == "status" else k] = v
    with pytest.raises(ProvisionalPickupQCError):
        evil_key_qc.validate()
    with pytest.raises(ProvisionalPickupStepError):
        provisional_pickup_diagnostics(evil_key_qc)

    # 4. Subclass with @property shadowing status/passed/failure_reasons.
    class ShadowQC(ProvisionalPickupQC):
        @property
        def status(self) -> str:  # type: ignore[override]
            return "PASS"

    shadow = object.__new__(ShadowQC)
    shadow_d = object.__getattribute__(shadow, "__dict__")
    for k, v in object.__getattribute__(qc_pass, "__dict__").items():
        shadow_d[k] = v
    with pytest.raises(ProvisionalPickupQCError):
        ProvisionalPickupQC.validate(shadow)
    with pytest.raises(ProvisionalPickupStepError):
        provisional_pickup_diagnostics(shadow)

    # 5. Monkeypatching validate(), _compute_pickup_metrics, AND phi_f06_guard post-import cannot bypass wrapper!
    monkeypatch.setattr(ProvisionalPickupQC, "validate", lambda self: None)
    monkeypatch.setattr(PickupCylinderSpec, "validate", lambda self: None)
    monkeypatch.setattr(ppqc, "_compute_pickup_metrics", lambda *a, **k: (5.5, 3, 3.5, 2.7, 8.4, 0.0, 90.0, "PASS", True, ()))
    monkeypatch.setattr(phi_guard, "validate_clean_identifier", lambda v, **k: v)

    with pytest.raises(ProvisionalPickupStepError):
        provisional_pickup_diagnostics(forged)

    # PHI payload still blocked by module-load-bound guard even after monkeypatching phi_guard!
    with pytest.raises(ProvisionalPickupStepError):
        provisional_pickup_diagnostics(qc_pass, case_tag="PatientName_NguyenVanA")


def test_phi_dicom_f06_zero_echo_and_clean_vietnamese() -> None:
    env = _baseline_envelope()
    thr = _baseline_thresholds()
    cyls = _baseline_allon4_cylinders()
    qc = evaluate_provisional_pickup_qc(cyls, envelope=env, thresholds=thr, case_id="Hàm dưới: răng 46")
    assert qc.status == "PASS"
    diag = provisional_pickup_diagnostics(qc, case_tag="Hàm dưới: răng 46")
    assert diag["case_tag"] == "Hàm dưới: răng 46"

    hostile_payloads = [
        "PatientName_Nguyen",
        "DOB_19850412",
        "SITEDOB=20000101",
        "MRN-998811",
        "AccessionNumber-Q7",
        "StudyID-Q7",
        "OtherPatientNames",
        "PatientBirthDate=19850412",
        "0912345678",
        "doctor@clinic.vn",
        "C:\\Users\\alice\\cbct.dcm",
        "HU_850",
        "H.U.",
        "GV850",
        "Misch_D2",
        "Lekholm_Zarb",
        "D__2",
        "mật độ xương",
        "\u0420atient_X",  # Cyrillic Р homoglyph
    ]
    for bad in hostile_payloads:
        with pytest.raises(ProvisionalPickupQCError) as exc_qc:
            evaluate_provisional_pickup_qc(cyls, envelope=env, thresholds=thr, case_id=bad)
        assert bad not in str(exc_qc.value), f"Zero-echo violated for {bad!r}"

        with pytest.raises(ProvisionalPickupStepError) as exc_step:
            provisional_pickup_diagnostics(qc, case_tag=bad)
        assert bad not in str(exc_step.value), f"Zero-echo violated in step for {bad!r}"


def test_review_graph_immutable_and_dual_arch_aggregation() -> None:
    rg = ReviewGraph()
    rg.add(Artifact("cbct", "cbct", version=1))
    rg.add(Artifact("prosthesis_plan", "prosthesis_plan", version=1, depends_on=["cbct"]))
    before_a = copy.deepcopy(rg.a)
    before_log = copy.deepcopy(rg.log)

    env = _baseline_envelope()
    thr = _baseline_thresholds()
    cyls = _baseline_allon4_cylinders()

    qc_lower = evaluate_provisional_pickup_qc(cyls, envelope=env, thresholds=thr, case_id="ARCH-LOWER")
    # Upper arch reflected across Z with opposing plane below at z = -9.0, occlusal_up = (0,0,-1).
    upper_cyls = tuple(
        PickupCylinderSpec(
            site_id=c.site_id.replace("3", "2").replace("4", "1"),
            base_center_lps=(c.base_center_lps[0], c.base_center_lps[1], 0.0),
            axis_apical_to_coronal_lps=(
                c.axis_apical_to_coronal_lps[0],
                c.axis_apical_to_coronal_lps[1],
                -c.axis_apical_to_coronal_lps[2],
            ),
            outer_radius_mm=c.outer_radius_mm,
            trimmed_height_mm=c.trimmed_height_mm,
            retention_groove_count=c.retention_groove_count,
            labial_dir_lps=c.labial_dir_lps,
        )
        for c in cyls
    )
    upper_env = ConversionProsthesisEnvelopeSpec(
        opposing_plane_point_lps=(0.0, 0.0, -9.0),
        occlusal_up_normal_lps=(0.0, 0.0, -1.0),
        provisional_buccolingual_half_width_mm=4.5,
        labial_emergence_margin_deg=15.0,
    )
    qc_upper = evaluate_provisional_pickup_qc(upper_cyls, envelope=upper_env, thresholds=thr, case_id="ARCH-UPPER")

    diag = provisional_pickup_diagnostics([qc_lower, qc_upper], case_tag="DUAL-ARCH-46", review_graph=rg)
    assert diag["overall_status"] == "PASS"
    assert diag["n_cases"] == 2
    assert diag["n_passed"] == 2
    assert diag["n_failed"] == 0
    assert diag["n_cylinders_total"] == 8

    # ReviewGraph MUST be 100% unchanged!
    assert rg.a == before_a
    assert rg.log == before_log

    # Non-ReviewGraph rejected fail-closed.
    with pytest.raises(ProvisionalPickupStepError):
        provisional_pickup_diagnostics(qc_lower, review_graph={"fake": True})

    # Duplicate case_id across NFC/NFD rejected fail-closed.
    qc_nfc = evaluate_provisional_pickup_qc(cyls, envelope=env, thresholds=thr, case_id=unicodedata.normalize("NFC", "Hàm-46"))
    qc_nfd = evaluate_provisional_pickup_qc(cyls, envelope=env, thresholds=thr, case_id=unicodedata.normalize("NFD", "Hàm-46"))
    with pytest.raises(ProvisionalPickupStepError):
        provisional_pickup_diagnostics([qc_nfc, qc_nfd])

    # Empty sequence rejected.
    with pytest.raises(ProvisionalPickupStepError):
        provisional_pickup_diagnostics([])


@pytest.mark.parametrize("case_key", ["real_lower", "real_upper"])
def test_real_sample_bundle_pickup_qc_smoke(case_key: str) -> None:
    """Smoke-test pick-up cylinder QC anchored in real CBCT/IOS LPS frames for real_lower & real_upper."""
    bundle_root = os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR")
    if not bundle_root:
        candidate = _REPO_ROOT.parent.parent / "implantvn" / "outputs" / "demo_bundles"
        if (candidate / case_key / "manifest.json").is_file():
            os.environ["IMPLANTVN_DEMO_BUNDLE_DIR"] = str(candidate)

    from ImplantVNLib.logic.real_sample import get_real_bundle

    bundle = get_real_bundle(case_key)
    assert bundle.meshes, f"{case_key} bundle must expose meshes"
    verts = np.asarray(bundle.meshes[0].vertices_lps, dtype=np.float64)
    center = np.mean(verts, axis=0)
    z_sign = 1.0 if bundle.pathway == "mandible" else -1.0
    occ_up = (0.0, 0.0, z_sign)
    opposing_pt = (float(center[0]), float(center[1]), float(center[2] + z_sign * 9.5))

    offsets = [(-14.0, 3.0), (-5.0, -3.5), (5.0, -3.5), (14.0, 3.0)]
    cyls: List[PickupCylinderSpec] = []
    for idx, (dx, dy) in enumerate(offsets, start=1):
        cyls.append(
            PickupCylinderSpec(
                site_id=f"SITE-{idx}",
                base_center_lps=(float(center[0] + dx), float(center[1] + dy), float(center[2])),
                axis_apical_to_coronal_lps=occ_up,
                outer_radius_mm=1.8,
                trimmed_height_mm=5.5,
                retention_groove_count=3,
                labial_dir_lps=(0.0, -1.0, 0.0),
            )
        )
    env = ConversionProsthesisEnvelopeSpec(
        opposing_plane_point_lps=opposing_pt,
        occlusal_up_normal_lps=occ_up,
        provisional_buccolingual_half_width_mm=4.5,
        labial_emergence_margin_deg=15.0,
    )
    thr = _baseline_thresholds()
    qc = evaluate_provisional_pickup_qc(cyls, envelope=env, thresholds=thr, case_id=f"REAL-{bundle.pathway.upper()}")
    assert qc.status == "PASS"
    assert qc.n_cylinders == 4
    assert math.isclose(qc.min_opposing_clearance_mm, 4.0, abs_tol=1e-10)
    diag = provisional_pickup_diagnostics(qc, case_tag=f"REAL-{bundle.pathway.upper()}")
    assert diag["overall_status"] == "PASS"
    assert diag["phi_free"] is True
    assert diag["not_for_clinical_use"] is True


def test_p1_1_non_coronal_inverted_and_horizontal_cylinders_fail_closed() -> None:
    """AUDIT_V2163 P1-1: Non-coronal, inverted, and 90-deg horizontal cylinders must fail closed in core & step."""
    thr = _baseline_thresholds()
    mand_env = _baseline_envelope()
    max_env = ConversionProsthesisEnvelopeSpec(
        opposing_plane_point_lps=(0.0, 0.0, -9.0),
        occlusal_up_normal_lps=(0.0, 0.0, -1.0),
        provisional_buccolingual_half_width_mm=4.5,
        labial_emergence_margin_deg=15.0,
    )

    # 1. Mandible inverted 20 mm cylinder in 9 mm space -> MUST_POINT_CORONALLY (never silent PASS).
    inv_mand = PickupCylinderSpec("INV-180", (0.0, 0.0, 0.0), (0.0, 0.0, -1.0), 1.8, 20.0, 3, (0.0, -1.0, 0.0))
    with pytest.raises(ProvisionalPickupQCError, match="MUST_POINT_CORONALLY"):
        evaluate_provisional_pickup_qc([inv_mand], envelope=mand_env, thresholds=thr)

    # 2. Maxilla forgotten-negation (+Z axis on -Z occlusal normal) -> MUST_POINT_CORONALLY.
    inv_max = PickupCylinderSpec("INV-MAX", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 1.8, 20.0, 3, (0.0, -1.0, 0.0))
    with pytest.raises(ProvisionalPickupQCError, match="MUST_POINT_CORONALLY"):
        evaluate_provisional_pickup_qc([inv_max], envelope=max_env, thresholds=thr)

    # 3. 90-degree horizontal and <= 1e-6 dot-product cylinders -> MUST_POINT_CORONALLY across SE(3) 1000 mm.
    horiz = PickupCylinderSpec("HORIZ-90", (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 1.8, 20.0, 3, (0.0, -1.0, 0.0))
    barely_non_coronal = PickupCylinderSpec(
        "BARELY-FLAT", (0.0, 0.0, 0.0), (1.0, 0.0, 5e-7), 1.8, 6.0, 3, (0.0, -1.0, 0.0)
    )
    for bad_c in (horiz, barely_non_coronal):
        with pytest.raises(ProvisionalPickupQCError, match="MUST_POINT_CORONALLY"):
            evaluate_provisional_pickup_qc([bad_c], envelope=mand_env, thresholds=thr)

    rng = np.random.default_rng(20261631)
    for _ in range(16):
        rot = _random_rotation_matrix(rng)
        t_dir = rng.normal(size=3)
        trans = (t_dir / np.linalg.norm(t_dir)) * 1000.0
        t_cyls, t_env = _transform_se3((horiz,), mand_env, rot, trans)
        with pytest.raises(ProvisionalPickupQCError, match="MUST_POINT_CORONALLY"):
            evaluate_provisional_pickup_qc(t_cyls, envelope=t_env, thresholds=thr)

    # 4. Simultaneous 3-way clinical failure: true coronal pair FAILS all 3 checks, negated pair fails closed!
    env_wide = ConversionProsthesisEnvelopeSpec((0.0, 0.0, 9.0), (0.0, 0.0, 1.0), 12.0, 15.0)
    p1 = PickupCylinderSpec("C-L", (-3.5, 0.0, 0.0), (0.4, -0.573576, 0.71485), 1.8, 10.0, 3, (0.0, -1.0, 0.0))
    p2 = PickupCylinderSpec("C-R", (3.5, 0.0, 0.0), (-0.4, -0.573576, 0.71485), 1.8, 10.0, 3, (0.0, -1.0, 0.0))
    qc_true = evaluate_provisional_pickup_qc([p1, p2], envelope=env_wide, thresholds=thr)
    assert qc_true.status == "FAIL"
    assert qc_true.failure_reasons == (
        "OPPOSING_OCCLUSAL_INTERFERENCE",
        "INTER_CYLINDER_COLLISION_OR_CROWDING",
        "LABIAL_ESTHETIC_EMERGENCE_VIOLATION",
    )

    p1_neg = dataclasses.replace(p1, axis_apical_to_coronal_lps=(-0.4, 0.573576, -0.71485))
    p2_neg = dataclasses.replace(p2, axis_apical_to_coronal_lps=(0.4, 0.573576, -0.71485))
    with pytest.raises(ProvisionalPickupQCError, match="MUST_POINT_CORONALLY"):
        evaluate_provisional_pickup_qc([p1_neg, p2_neg], envelope=env_wide, thresholds=thr)

    # 5. Independently verify step rejects forged QC containing an inverted cylinder.
    qc_valid = evaluate_provisional_pickup_qc([_baseline_allon4_cylinders()[1]], envelope=mand_env, thresholds=thr)
    forged_inv = object.__new__(ProvisionalPickupQC)
    for k, v in object.__getattribute__(qc_valid, "__dict__").items():
        object.__setattr__(forged_inv, k, v)
    object.__setattr__(forged_inv, "cylinders", (inv_mand,))
    with pytest.raises(ProvisionalPickupStepError, match="MUST_POINT_CORONALLY"):
        provisional_pickup_diagnostics(forged_inv)


def test_p1_2_lagrange_triple_product_near_parallel_intersection_and_se3_drift() -> None:
    """AUDIT_V2163 P1-2: Near-parallel intersecting cylinders report exact collision and < 1e-11 SE(3) drift."""
    # 1. Exact audit repro: L=1e6, th=1e-5, r=0.25 -> intersecting at s=0.8, t=0.2 -> clearance = -0.500 mm FAIL.
    th, length = 1e-5, 1.0e6
    u1 = (0.0, 0.0, 1.0)
    u2 = (math.sin(th), 0.0, math.cos(th))
    c1 = PickupCylinderSpec("C1", (0.0, 0.0, -0.8 * length), u1, 0.25, length, 3, (0.0, -1.0, 0.0))
    c2 = PickupCylinderSpec(
        "C2", (-0.2 * length * u2[0], 0.0, -0.2 * length * u2[2]), u2, 0.25, length, 3, (0.0, -1.0, 0.0)
    )
    env_big = ConversionProsthesisEnvelopeSpec((0.0, 0.0, 1.0e6), (0.0, 0.0, 1.0), 100.0, 15.0)
    thr_big = ProvisionalPickupThresholds(4.0, 2, 2.0, 1.5, 0.5, 0.35)
    qc_big = evaluate_provisional_pickup_qc([c1, c2], envelope=env_big, thresholds=thr_big)
    assert qc_big.status == "FAIL"
    assert "INTER_CYLINDER_COLLISION_OR_CROWDING" in qc_big.failure_reasons
    assert qc_big.min_inter_cylinder_clearance_mm is not None
    assert abs(qc_big.min_inter_cylinder_clearance_mm - (-0.5)) < 1e-9
    diag_big = provisional_pickup_diagnostics(qc_big)
    assert diag_big["overall_status"] == "FAIL"
    assert abs(diag_big["min_inter_cylinder_clearance_mm_overall"] - (-0.5)) < 1e-9

    # 2. Clinical L=5.5 mm, th=1e-5, r=1.8 -> exact -3.6 mm & < 1e-11 drift across 16x SE(3) 1000 mm.
    lc = 5.5
    cc1 = PickupCylinderSpec("CL1", (0.0, 0.0, -0.8 * lc), u1, 1.8, lc, 3, (0.0, -1.0, 0.0))
    cc2 = PickupCylinderSpec(
        "CL2", (-0.2 * lc * u2[0], 0.0, -0.2 * lc * u2[2]), u2, 1.8, lc, 3, (0.0, -1.0, 0.0)
    )
    env_clin = ConversionProsthesisEnvelopeSpec((0.0, 0.0, 10.0), (0.0, 0.0, 1.0), 10.0, 15.0)
    thr_clin = _baseline_thresholds()
    qc_clin = evaluate_provisional_pickup_qc([cc1, cc2], envelope=env_clin, thresholds=thr_clin)
    assert qc_clin.status == "FAIL"
    assert qc_clin.min_inter_cylinder_clearance_mm is not None
    assert abs(qc_clin.min_inter_cylinder_clearance_mm - (-3.6)) < 1e-12

    # Symmetry under cylinder order swap.
    qc_clin_sw = evaluate_provisional_pickup_qc([cc2, cc1], envelope=env_clin, thresholds=thr_clin)
    assert qc_clin_sw.min_inter_cylinder_clearance_mm == qc_clin.min_inter_cylinder_clearance_mm

    rng = np.random.default_rng(20261632)
    max_drift = 0.0
    for _ in range(16):
        rot = _random_rotation_matrix(rng)
        t_dir = rng.normal(size=3)
        trans = (t_dir / np.linalg.norm(t_dir)) * 1000.0
        t_cyls, t_env = _transform_se3((cc1, cc2), env_clin, rot, trans)
        q_t = evaluate_provisional_pickup_qc(t_cyls, envelope=t_env, thresholds=thr_clin)
        assert q_t.min_inter_cylinder_clearance_mm is not None
        max_drift = max(max_drift, abs(q_t.min_inter_cylinder_clearance_mm - (-3.6)))
        assert q_t.status == "FAIL"
        diag_t = provisional_pickup_diagnostics(q_t)
        assert abs(diag_t["min_inter_cylinder_clearance_mm_overall"] - (-3.6)) < 1e-11
    assert max_drift < 1e-11

    # 3. Exact boundary case: L=100 mm, gap=5.6 mm, th=1e-5, r=1.8 -> clearance == 2.0 mm -> 0/16 SE(3) flips.
    lm = 100.0
    m1 = PickupCylinderSpec("M1", (0.0, 0.0, -0.8 * lm), u1, 1.8, lm, 3, (0.0, -1.0, 0.0))
    m2 = PickupCylinderSpec(
        "M2", (-0.2 * lm * u2[0], 5.6, -0.2 * lm * u2[2]), u2, 1.8, lm, 3, (0.0, -1.0, 0.0)
    )
    env_m = ConversionProsthesisEnvelopeSpec((0.0, 0.0, 120.0), (0.0, 0.0, 1.0), 20.0, 15.0)
    qc_m = evaluate_provisional_pickup_qc([m1, m2], envelope=env_m, thresholds=thr_clin)
    assert qc_m.status == "PASS"
    assert qc_m.min_inter_cylinder_clearance_mm == pytest.approx(2.0, abs=1e-12)
    for _ in range(16):
        rot = _random_rotation_matrix(rng)
        t_dir = rng.normal(size=3)
        trans = (t_dir / np.linalg.norm(t_dir)) * 1000.0
        t_cyls, t_env = _transform_se3((m1, m2), env_m, rot, trans)
        q_mt = evaluate_provisional_pickup_qc(t_cyls, envelope=t_env, thresholds=thr_clin)
        assert q_mt.status == "PASS"
        assert q_mt.min_inter_cylinder_clearance_mm is not None
        assert abs(q_mt.min_inter_cylinder_clearance_mm - 2.0) < 1e-11


def test_p2_1_full_batch_capacity_32_cases_64_cylinders_payload_nodes() -> None:
    """AUDIT_V2163 P2-1: Declared 32 cases x 64 cylinders capacity must serialize without MAX_NODES_EXCEEDED."""
    env = _baseline_envelope()
    thr = _baseline_thresholds()
    cyls_64 = tuple(
        PickupCylinderSpec(
            site_id=f"CYL-{i:02d}",
            base_center_lps=(float(i * 10.0), 0.0, 0.0),
            axis_apical_to_coronal_lps=(0.0, 0.0, 1.0),
            outer_radius_mm=1.8,
            trimmed_height_mm=5.5,
            retention_groove_count=3,
            labial_dir_lps=(0.0, -1.0, 0.0),
        )
        for i in range(64)
    )
    base_qc = evaluate_provisional_pickup_qc(cyls_64, envelope=env, thresholds=thr, case_id="BATCH-00")

    # Full declared capacity: 32 cases x 64 cylinders = 2048 cylinders (~44.3k JSON nodes).
    cases_32 = [
        base_qc if idx == 0 else dataclasses.replace(base_qc, case_id=f"BATCH-{idx:02d}")
        for idx in range(32)
    ]
    diag = provisional_pickup_diagnostics(cases_32, case_tag="FULL-CAPACITY-32X64")
    assert diag["overall_status"] == "PASS"
    assert diag["n_cases"] == 32
    assert diag["n_cylinders_total"] == 2048

    # Exceeding _MAX_CASES (33) or _MAX_CYLINDERS (65) still fails closed.
    extra_case = dataclasses.replace(base_qc, case_id="BATCH-32")
    with pytest.raises(ProvisionalPickupStepError, match="EXCEEDS_MAX_CASES"):
        provisional_pickup_diagnostics(cases_32 + [extra_case])
    cyls_65 = cyls_64 + (
        PickupCylinderSpec("CYL-64", (640.0, 0.0, 0.0), (0.0, 0.0, 1.0), 1.8, 5.5, 3, (0.0, -1.0, 0.0)),
    )
    with pytest.raises(ProvisionalPickupQCError, match="EXCEEDS_MAX_CYLINDERS"):
        evaluate_provisional_pickup_qc(cyls_65, envelope=env, thresholds=thr)


def test_p2_2_core_step_identifier_parity_iso_and_dicom_keys() -> None:
    """AUDIT_V2163 P2-2: Core and step must have exact identifier parity for ISO-like IDs and DICOM keys."""
    env = _baseline_envelope()
    thr = _baseline_thresholds()
    base_cyl = _baseline_allon4_cylinders()[1]

    # ISO-like identifiers accepted by core (allow_iso_utc=False) must also be accepted by step!
    for iso_id in ("2026-01-01T00:00:00+07:00", "2026-02-30T00:00:00Z"):
        cyl_iso = dataclasses.replace(base_cyl, site_id=iso_id)
        qc_iso = evaluate_provisional_pickup_qc([cyl_iso], envelope=env, thresholds=thr, case_id=iso_id)
        assert qc_iso.status == "PASS"
        diag_iso = provisional_pickup_diagnostics(qc_iso, case_tag=iso_id)
        assert diag_iso["overall_status"] == "PASS"
        assert diag_iso["case_tag"] == iso_id
        assert diag_iso["cases"][0]["case_id"] == iso_id
        assert diag_iso["cases"][0]["cylinders"][0]["site_id"] == iso_id

    # DICOM geometry allowlist keys containing "patient" must be rejected consistently in BOTH core & step (zero echo).
    qc_clean = evaluate_provisional_pickup_qc([base_cyl], envelope=env, thresholds=thr, case_id="CLEAN-1")
    for dkey in ("image_position_patient_mm", "image_orientation_patient"):
        with pytest.raises(ProvisionalPickupQCError) as exc_qc:
            evaluate_provisional_pickup_qc([base_cyl], envelope=env, thresholds=thr, case_id=dkey)
        assert dkey not in str(exc_qc.value)
        with pytest.raises(ProvisionalPickupStepError) as exc_step:
            provisional_pickup_diagnostics(qc_clean, case_tag=dkey)
        assert dkey not in str(exc_step.value)


def test_p2_3_non_orthogonal_labial_dir_orthogonalized_in_check4_and_check6() -> None:
    """AUDIT_V2163 P2-3: Check #4 and Check #6 must both use orthogonalized u_labial_perp."""
    env = ConversionProsthesisEnvelopeSpec((0.0, 0.0, 15.0), (0.0, 0.0, 1.0), 12.0, 15.0)
    thr = _baseline_thresholds()
    s45 = math.sqrt(0.5)

    # Exact audit repro: 45-deg labially-flared cylinder with apically-slanted labial_dir_lps=(0, -0.5, -0.866...).
    cyl_slanted = PickupCylinderSpec(
        site_id="MUA-SLANT",
        base_center_lps=(0.0, 0.0, 0.0),
        axis_apical_to_coronal_lps=(0.0, -s45, s45),
        outer_radius_mm=1.8,
        trimmed_height_mm=5.5,
        retention_groove_count=3,
        labial_dir_lps=(0.0, -0.5, -math.sqrt(0.75)),
    )
    cyl_horiz = dataclasses.replace(cyl_slanted, labial_dir_lps=(0.0, -1.0, 0.0))

    qc_slanted = evaluate_provisional_pickup_qc([cyl_slanted], envelope=env, thresholds=thr)
    qc_horiz = evaluate_provisional_pickup_qc([cyl_horiz], envelope=env, thresholds=thr)

    assert qc_slanted.status == "FAIL"
    assert qc_slanted.failure_reasons == ("LABIAL_ESTHETIC_EMERGENCE_VIOLATION",)
    assert math.isclose(qc_slanted.max_labial_alignment_cos, s45, abs_tol=1e-12)
    assert math.isclose(qc_slanted.min_labial_emergence_angle_deg, 45.0, abs_tol=1e-12)
    assert math.isclose(qc_slanted.min_acrylic_wall_mm, qc_horiz.min_acrylic_wall_mm, abs_tol=1e-12)
    assert math.isclose(qc_slanted.max_labial_alignment_cos, qc_horiz.max_labial_alignment_cos, abs_tol=1e-12)
    assert math.isclose(
        qc_slanted.min_labial_emergence_angle_deg, qc_horiz.min_labial_emergence_angle_deg, abs_tol=1e-12
    )

    diag = provisional_pickup_diagnostics(qc_slanted)
    assert diag["overall_status"] == "FAIL"
    assert diag["blocking_reasons"] == ["LABIAL_ESTHETIC_EMERGENCE_VIOLATION"]
    lab_u = diag["cases"][0]["cylinders"][0]["labial_unit_lps"]
    assert math.isclose(lab_u[0], 0.0, abs_tol=1e-12)
    assert math.isclose(lab_u[1], -1.0, abs_tol=1e-12)
    assert math.isclose(lab_u[2], 0.0, abs_tol=1e-12)

    # Verify SE(3) 1000 mm invariance with non-orthogonal labial_dir_lps.
    rng = np.random.default_rng(20261633)
    for _ in range(8):
        rot = _random_rotation_matrix(rng)
        t_dir = rng.normal(size=3)
        trans = (t_dir / np.linalg.norm(t_dir)) * 1000.0
        t_cyls, t_env = _transform_se3((cyl_slanted,), env, rot, trans)
        q_t = evaluate_provisional_pickup_qc(t_cyls, envelope=t_env, thresholds=thr)
        assert q_t.status == "FAIL"
        assert abs(q_t.max_labial_alignment_cos - s45) < 1e-11
        assert abs(q_t.min_labial_emergence_angle_deg - 45.0) < 1e-11


def test_p3_canonical_blocking_reasons_research_only_and_type_hygiene() -> None:
    """AUDIT_V2163 P3-1..P3-3: Deterministic blocking_reasons order, RESEARCH ONLY governance, LP64 & strict ReviewGraph."""
    import ImplantVNLib.logic.provisional_pickup_step as pps

    # P3-2: Explicit RESEARCH ONLY docstring banners & tamper-proof not_for_clinical_use flag.
    assert ppqc.__doc__ is not None and "RESEARCH ONLY" in ppqc.__doc__
    assert pps.__doc__ is not None and "RESEARCH ONLY" in pps.__doc__

    env = _baseline_envelope()
    thr = _baseline_thresholds()
    c_short = PickupCylinderSpec("S-1", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 1.8, 3.0, 3, (0.0, -1.0, 0.0))
    ang = math.radians(30.0)
    c_lab = PickupCylinderSpec(
        "L-1", (0.0, 0.0, 0.0), (0.0, -math.sin(ang), math.cos(ang)), 1.8, 5.0, 3, (0.0, -1.0, 0.0)
    )
    env_wide = ConversionProsthesisEnvelopeSpec((0.0, 0.0, 15.0), (0.0, 0.0, 1.0), 10.0, 15.0)
    qc_short = evaluate_provisional_pickup_qc([c_short], envelope=env, thresholds=thr, case_id="CASE-SHORT")
    qc_lab = evaluate_provisional_pickup_qc([c_lab], envelope=env_wide, thresholds=thr, case_id="CASE-LAB")
    assert qc_short.failure_reasons == ("CYLINDER_RETENTION_HEIGHT_TOO_SHORT",)
    assert qc_lab.failure_reasons == ("LABIAL_ESTHETIC_EMERGENCE_VIOLATION",)

    # P3-1: Multi-case blocking_reasons must follow canonical PROVISIONAL_PICKUP_FAILURE_REASONS regardless of order.
    diag_ab = provisional_pickup_diagnostics([qc_lab, qc_short], case_tag="PERM-AB")
    diag_ba = provisional_pickup_diagnostics([qc_short, qc_lab], case_tag="PERM-BA")
    expected_canonical = [
        "CYLINDER_RETENTION_HEIGHT_TOO_SHORT",
        "LABIAL_ESTHETIC_EMERGENCE_VIOLATION",
    ]
    assert diag_ab["blocking_reasons"] == expected_canonical
    assert diag_ba["blocking_reasons"] == expected_canonical

    # P3-2: Tampering not_for_clinical_use=False blocked in BOTH core and step.
    with pytest.raises(ProvisionalPickupQCError, match="not_for_clinical_use"):
        dataclasses.replace(qc_short, not_for_clinical_use=False)
    forged_clinical = object.__new__(ProvisionalPickupQC)
    for k, v in object.__getattribute__(qc_short, "__dict__").items():
        object.__setattr__(forged_clinical, k, v)
    object.__setattr__(forged_clinical, "not_for_clinical_use", False)
    with pytest.raises(ProvisionalPickupQCError, match="not_for_clinical_use"):
        forged_clinical.validate()
    with pytest.raises(ProvisionalPickupStepError, match="not_for_clinical_use"):
        provisional_pickup_diagnostics(forged_clinical)

    # P3-3(c): np.longlong array accepted consistently on LP64/LLP64.
    c_ll = PickupCylinderSpec(
        site_id="LL-1",
        base_center_lps=np.array([0, 0, 0], dtype=np.longlong),
        axis_apical_to_coronal_lps=np.array([0, 0, 1], dtype=np.longlong),
        outer_radius_mm=1.8,
        trimmed_height_mm=5.5,
        retention_groove_count=np.longlong(3),
        labial_dir_lps=np.array([0, -1, 0], dtype=np.longlong),
    )
    qc_ll = evaluate_provisional_pickup_qc([c_ll], envelope=env, thresholds=thr)
    assert qc_ll.status == "PASS"

    # P3-3(d): ReviewGraph subclass rejected fail-closed.
    class EvilReviewGraph(ReviewGraph):
        pass

    with pytest.raises(ProvisionalPickupStepError, match="MUST_BE_REVIEW_GRAPH_OR_NONE"):
        provisional_pickup_diagnostics(qc_ll, review_graph=EvilReviewGraph())


def _rot_y_deg(deg: float) -> np.ndarray:
    a = math.radians(deg)
    s, c = math.sin(a), math.cos(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def test_r3_p1_coronal_boundary_exact_rational_no_pose_flip() -> None:
    """AUDIT_V2163R P1: Coronal cutoff boundary (1, 0, 1e-6) fails closed across identity and SO(3)+1000mm poses."""
    thr = _baseline_thresholds()
    env = _baseline_envelope()
    cyl_boundary = PickupCylinderSpec("A", (0.0, 0.0, 0.0), (1.0, 0.0, 1e-6), 1.8, 20.0, 3, (0.0, -1.0, 0.0))

    # Exact audit probe: identity, Ry(1 deg) + (1000, 0, 0), and wider Y rotations.
    for deg in (0.0, 1.0, 5.0, 15.0, 30.0, 45.0, 60.0):
        rot = _rot_y_deg(deg)
        trans = np.array([1000.0, 0.0, 0.0], dtype=np.float64) if deg else np.zeros(3, dtype=np.float64)
        t_cyls, t_env = _transform_se3((cyl_boundary,), env, rot, trans)
        with pytest.raises(ProvisionalPickupQCError, match="MUST_POINT_CORONALLY"):
            evaluate_provisional_pickup_qc(t_cyls, envelope=t_env, thresholds=thr)

    # 32 random SO(3) + 1000 mm poses must all fail closed consistently.
    rng = np.random.default_rng(20261634)
    for _ in range(32):
        rot = _random_rotation_matrix(rng)
        t_dir = rng.normal(size=3)
        trans = (t_dir / np.linalg.norm(t_dir)) * 1000.0
        t_cyls, t_env = _transform_se3((cyl_boundary,), env, rot, trans)
        with pytest.raises(ProvisionalPickupQCError, match="MUST_POINT_CORONALLY"):
            evaluate_provisional_pickup_qc(t_cyls, envelope=t_env, thresholds=thr)

    # Diagnostics wrapper must independently reject a forged QC holding the rotated deg=1 boundary axis.
    rot1 = _rot_y_deg(1.0)
    trans1 = np.array([1000.0, 0.0, 0.0], dtype=np.float64)
    t1_cyls, t1_env = _transform_se3((cyl_boundary,), env, rot1, trans1)
    qc_seed = evaluate_provisional_pickup_qc([_baseline_allon4_cylinders()[1]], envelope=env, thresholds=thr)
    forged = object.__new__(ProvisionalPickupQC)
    for k, v in object.__getattribute__(qc_seed, "__dict__").items():
        object.__setattr__(forged, k, v)
    object.__setattr__(forged, "cylinders", t1_cyls)
    object.__setattr__(forged, "envelope", t1_env)
    with pytest.raises(ProvisionalPickupStepError, match="MUST_POINT_CORONALLY"):
        provisional_pickup_diagnostics(forged)

    # Symmetric parallel-labial cutoff boundary (1e-6, 0, -1) must also fail closed across rotations.
    cyl_par_lab = PickupCylinderSpec("PL", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 1.8, 5.5, 3, (1e-6, 0.0, -1.0))
    for deg in (0.0, 1.0, 5.0, 45.0):
        rot = _rot_y_deg(deg)
        trans = np.array([1000.0, 0.0, 0.0], dtype=np.float64) if deg else np.zeros(3, dtype=np.float64)
        t_cyls, t_env = _transform_se3((cyl_par_lab,), env, rot, trans)
        with pytest.raises(ProvisionalPickupQCError, match="PARALLEL_TO_OCCLUSAL_NORMAL"):
            evaluate_provisional_pickup_qc(t_cyls, envelope=t_env, thresholds=thr)

    # Positive controls: clearly valid coronal axes remain PASS across identity and rotated/translated poses.
    for z_comp in (1.01e-6, 2.0e-6, 1.0e-4, 1.0):
        cyl_ok = PickupCylinderSpec("OK", (0.0, 0.0, 0.0), (1.0, 0.0, z_comp), 1.8, 5.5, 3, (0.0, -1.0, 0.0))
        for deg in (0.0, 1.0, 45.0):
            rot = _rot_y_deg(deg)
            trans = np.array([1000.0, 0.0, 0.0], dtype=np.float64) if deg else np.zeros(3, dtype=np.float64)
            t_cyls, t_env = _transform_se3((cyl_ok,), env, rot, trans)
            q_ok = evaluate_provisional_pickup_qc(t_cyls, envelope=t_env, thresholds=thr)
            assert q_ok.status == "PASS"
            d_ok = provisional_pickup_diagnostics(q_ok)
            assert d_ok["status"] == "PASS"


def test_r3_p2_degenerate_labial_direction_wall_decision_stable() -> None:
    """AUDIT_V2163R P2: Near-collinear valid labial (1.01e-6, 0, -1) preserves exact wall thickness and FAIL verdict."""
    thr = _baseline_thresholds()
    w_fail = 4.5 - 2.0e-9
    env_fail = ConversionProsthesisEnvelopeSpec((0.0, 0.0, 12.0), (0.0, 0.0, 1.0), w_fail, 15.0)
    axis_vec = (0.15, 0.0, math.sqrt(1.0 - 0.15 ** 2))
    cyl = PickupCylinderSpec("B", (0.0, 0.0, 0.0), axis_vec, 1.8, 8.0, 3, (1.01e-6, 0.0, -1.0))

    # Exact audit probe at deg=0, deg=1 (+1000 mm), and wider rotations: wall = 1.499999998 (< 1.5 - 1.5e-9 -> FAIL).
    for deg in (0.0, 1.0, 5.0, 15.0, 45.0):
        rot = _rot_y_deg(deg)
        trans = np.array([1000.0, 0.0, 0.0], dtype=np.float64) if deg else np.zeros(3, dtype=np.float64)
        t_cyls, t_env = _transform_se3((cyl,), env_fail, rot, trans)
        qc = evaluate_provisional_pickup_qc(t_cyls, envelope=t_env, thresholds=thr)
        assert qc.status == "FAIL"
        assert qc.failure_reasons == ("PROVISIONAL_ACRYLIC_WALL_TOO_THIN",)
        assert abs(qc.min_acrylic_wall_mm - 1.499999998) < 1e-12
        diag = provisional_pickup_diagnostics(qc)
        assert diag["status"] == "FAIL"
        assert diag["blocking_reasons"] == ["PROVISIONAL_ACRYLIC_WALL_TOO_THIN"]
        assert abs(diag["min_acrylic_wall_mm_overall"] - 1.499999998) < 1e-12
        lab_u = diag["cases"][0]["cylinders"][0]["labial_unit_lps"]
        occ_u = diag["cases"][0]["envelope"]["occlusal_up_unit_lps"]
        assert abs(sum(a * b for a, b in zip(lab_u, occ_u))) < 1e-14

    # 32 random 3D SO(3) + 1000 mm poses must all agree on FAIL and wall ~ 1.499999998.
    rng = np.random.default_rng(20261635)
    for _ in range(32):
        rot = _random_rotation_matrix(rng)
        t_dir = rng.normal(size=3)
        trans = (t_dir / np.linalg.norm(t_dir)) * 1000.0
        t_cyls, t_env = _transform_se3((cyl,), env_fail, rot, trans)
        qc = evaluate_provisional_pickup_qc(t_cyls, envelope=t_env, thresholds=thr)
        assert qc.status == "FAIL"
        assert qc.failure_reasons == ("PROVISIONAL_ACRYLIC_WALL_TOO_THIN",)
        assert abs(qc.min_acrylic_wall_mm - 1.499999998) < 1e-12

    # Positive controls preserving exact existing wall tolerance (_btol(1.5) == 1.5e-9):
    # w = 4.5 -> wall = 1.5 (PASS); w = 4.5 - 1e-9 -> wall = 1.499999999 (within 1.5e-9 btol -> PASS).
    for w_pass in (4.5, 4.5 - 1.0e-9):
        env_pass = ConversionProsthesisEnvelopeSpec((0.0, 0.0, 12.0), (0.0, 0.0, 1.0), w_pass, 15.0)
        for deg in (0.0, 1.0, 45.0):
            rot = _rot_y_deg(deg)
            trans = np.array([1000.0, 0.0, 0.0], dtype=np.float64) if deg else np.zeros(3, dtype=np.float64)
            t_cyls, t_env = _transform_se3((cyl,), env_pass, rot, trans)
            qc_p = evaluate_provisional_pickup_qc(t_cyls, envelope=t_env, thresholds=thr)
            assert qc_p.status == "PASS"
            diag_p = provisional_pickup_diagnostics(qc_p)
            assert diag_p["status"] == "PASS"


def test_r3_p3_near_parallel_4e_minus_11_high_precision_se3_invariance() -> None:
    """AUDIT_V2163R P3: Near-parallel 4e-11 rad pair stays strictly < 1e-11 mm error across Rz(9)Ry(19)+1000mm & 32 poses."""
    thr = _baseline_thresholds()
    x, y, z = np.eye(3)
    o = np.zeros(3)
    rot_audit = np.roll(_rot_y_deg(9.0), (1, 1), axis=(0, 1)) @ _rot_y_deg(19.0)
    rng = np.random.default_rng(20261636)
    poses = [(np.eye(3), o), (rot_audit, 1000.0 * x)] + [
        (_random_rotation_matrix(rng), np.array([600.0, 0.0, 800.0], dtype=np.float64))
        for _ in range(32)
    ]

    # Exact audit probe: L=5.5, r=1.8, theta=4e-11, gap=0 -> exact -3.6 mm FAIL, max error < 1e-11 mm!
    for length, radius, theta, gap, expect_pass in (
        (5.5, 1.8, 4.0e-11, 0.0, False),
        (5.5, 1.8, 1.0e-12, 0.0, False),
        (5.5, 1.8, 1.0e-15, 0.0, False),
        (5.5, 1.8, 0.0, 5.6, True),
        (100.0, 1.8, 4.0e-11, 5.6, True),
        (7.0, 1.8, 4.0e-11, 5.59, False),
    ):
        expected_clr = gap - 2.0 * radius
        max_err = 0.0
        for rot, trans in poses:
            u = rot @ z
            v = rot @ (math.cos(theta) * z + math.sin(theta) * x)
            c1 = PickupCylinderSpec(
                "A", tuple((trans - 0.8 * length * u).tolist()), tuple(u.tolist()), radius, length, 3, tuple((-rot @ y).tolist())
            )
            c2 = PickupCylinderSpec(
                "B",
                tuple((trans - 0.2 * length * v + gap * (rot @ y)).tolist()),
                tuple(v.tolist()),
                radius,
                length,
                3,
                tuple((-rot @ y).tolist()),
            )
            env = ConversionProsthesisEnvelopeSpec(
                tuple((trans + max(length, 12.0) * u).tolist()), tuple(u.tolist()), 100.0, 15.0
            )
            qc = evaluate_provisional_pickup_qc([c1, c2], envelope=env, thresholds=thr)
            assert qc.passed is expect_pass
            assert qc.min_inter_cylinder_clearance_mm is not None
            err = abs(qc.min_inter_cylinder_clearance_mm - expected_clr)
            max_err = max(max_err, err)
            diag = provisional_pickup_diagnostics(qc)
            assert diag["status"] == qc.status
            assert abs(diag["min_inter_cylinder_clearance_mm_overall"] - expected_clr) < 1e-11
        assert max_err < 1e-11, f"L={length} theta={theta} gap={gap} drifted by {max_err:.3e}"
