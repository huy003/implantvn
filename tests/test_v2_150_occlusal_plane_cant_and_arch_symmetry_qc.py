"""V2-150 (BSP-M5-11 / BSP-M7-14): Comprehensive dual-runtime test suite for
prosthetic occlusal-plane cant, sagittal pitch, dental midline shift/cant,
bilateral Curve-of-Spee depth, and contralateral arch-symmetry RMS QC.
"""
from __future__ import annotations

import copy
import dataclasses
import inspect
import json
import math
from pathlib import Path
import random
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SLICER_LIB_PARENT = str(_REPO_ROOT / "slicer" / "ImplantVN")
if _SLICER_LIB_PARENT not in sys.path:
    sys.path.insert(0, _SLICER_LIB_PARENT)

import ivn.occlusal_plane_symmetry_qc as ops_mod
import ivn.phi_f06_guard as guard_mod
from ivn.occlusal_plane_symmetry_qc import (
    ArchLandmarkPointSpec,
    BilateralPairSymmetryMeasurement,
    CranialReferenceFrameSpec,
    DentalMidlineSpec,
    OCCLUSAL_PLANE_SYMMETRY_FAILURE_REASONS,
    OCCLUSAL_PLANE_SYMMETRY_FAILURE_REASON_SET,
    OcclusalPlaneSymmetryError,
    OcclusalPlaneSymmetryQC,
    OcclusalPlaneSymmetryThresholds,
    evaluate_occlusal_plane_symmetry_qc,
)
from ivn.review import Artifact, ReviewGraph, _AuditLogList
from ImplantVNLib.logic.occlusal_plane_symmetry_step import (
    OcclusalPlaneSymmetryStepError,
    occlusal_plane_symmetry_diagnostics,
)


# =============================================================================
# Helpers
# =============================================================================


def _default_lps_cranial_frame(
    origin: Tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> CranialReferenceFrameSpec:
    """Canonical right-handed CBCT_LPS anatomical cranial frame (+X=L, -Y=A, +Z=S)."""
    return CranialReferenceFrameSpec(
        facial_midline_origin_lps=origin,
        right_to_left_dir_lps=(1.0, 0.0, 0.0),
        posterior_to_anterior_dir_lps=(0.0, -1.0, 0.0),
        inferior_to_superior_dir_lps=(0.0, 0.0, 1.0),
    )


def _standard_thresholds(
    *,
    max_cant: float = 2.0,
    max_pitch: float = 5.0,
    max_shift: float = 1.5,
    max_mcant: float = 3.0,
    min_spee: float = 0.0,
    max_spee: float = 3.0,
    max_sym: float = 1.5,
    max_res: float = 2.0,
) -> OcclusalPlaneSymmetryThresholds:
    return OcclusalPlaneSymmetryThresholds(
        max_occlusal_cant_deg=max_cant,
        max_occlusal_pitch_deg=max_pitch,
        max_midline_shift_mm=max_shift,
        max_midline_cant_deg=max_mcant,
        min_curve_of_spee_depth_mm=min_spee,
        max_curve_of_spee_depth_mm=max_spee,
        max_bilateral_symmetry_rms_mm=max_sym,
        max_plane_residual_rms_mm=max_res,
    )


def _las_to_lps(l_val: float, a_val: float, s_val: float) -> Tuple[float, float, float]:
    """Convert canonical cranial (L, A, S) coordinates to CBCT_LPS (+X=L, +Y=-A, +Z=S)."""
    return (l_val, -a_val, s_val)


def _build_symmetric_arch(
    *,
    arch: str = "maxilla",
    spee_depth_mm: float = 1.5,
    cant_deg: float = 0.0,
    pitch_deg: float = 0.0,
    left_quadrant_collapse_mm: float = 0.0,
    right_spee_override_mm: Optional[float] = None,
    extrusion_mm_by_fdi: Optional[Dict[int, float]] = None,
) -> Tuple[List[ArchLandmarkPointSpec], DentalMidlineSpec]:
    """Construct exact analytical symmetric maxillary or mandibular arch landmarks in CBCT_LPS."""
    if arch == "maxilla":
        right_fdis = (11, 13, 14, 15, 16)
        left_fdis = (21, 23, 24, 25, 26)
        gin_s = 10.0
    elif arch == "mandible":
        right_fdis = (41, 43, 44, 45, 46)
        left_fdis = (31, 33, 34, 35, 36)
        gin_s = -10.0
    else:
        raise ValueError(arch)

    # Symmetric AP arch profile in cranial (L, A, S) so Cov(a, s) == 0 exactly:
    # Central incisor (+20, 0), canine (+10, -0.5*d), 1st premolar (0, -d),
    # 2nd premolar (-10, -0.5*d), 1st molar (-20, 0).
    base_profile = [
        (4.0, 20.0, 0.0),
        (16.0, 10.0, -0.5),
        (22.0, 0.0, -1.0),
        (25.0, -10.0, -0.5),
        (28.0, -20.0, 0.0),
    ]

    # Pure rotations in cranial (L, A, S):
    # Roll cant around A axis: tilts plane normal toward +L by cant_deg -> n_las = (sin(cant), 0, cos(cant))
    # Pitch around L axis: tilts plane normal toward +A by pitch_deg -> n_las = (0, sin(pitch), cos(pitch))
    c_rad = math.radians(cant_deg)
    p_rad = math.radians(pitch_deg)
    rot_cant = np.array(
        [
            [math.cos(c_rad), 0.0, math.sin(c_rad)],
            [0.0, 1.0, 0.0],
            [-math.sin(c_rad), 0.0, math.cos(c_rad)],
        ],
        dtype=np.float64,
    )
    rot_pitch = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, math.cos(p_rad), math.sin(p_rad)],
            [0.0, -math.sin(p_rad), math.cos(p_rad)],
        ],
        dtype=np.float64,
    )
    rot_las = rot_pitch @ rot_cant

    extrusion = extrusion_mm_by_fdi or {}
    r_spee = spee_depth_mm if right_spee_override_mm is None else right_spee_override_mm
    l_spee = spee_depth_mm

    landmarks: List[ArchLandmarkPointSpec] = []
    for (half_w, a_val, spee_frac), r_fdi, l_fdi in zip(base_profile, right_fdis, left_fdis):
        # Right tooth (l = -half_w)
        r_vec = rot_las @ np.array([-half_w, a_val, spee_frac * r_spee + extrusion.get(r_fdi, 0.0)], dtype=np.float64)
        landmarks.append(
            ArchLandmarkPointSpec(
                landmark_id=f"LM_{r_fdi}",
                side="right",
                fdi_tooth=r_fdi,
                cusp_point_lps=_las_to_lps(float(r_vec[0]), float(r_vec[1]), float(r_vec[2])),
            )
        )
        # Left tooth (l = +half_w, optionally collapsed lingually for posterior teeth)
        collapse = left_quadrant_collapse_mm if l_fdi % 10 >= 4 else 0.0
        l_vec = rot_las @ np.array([half_w - collapse, a_val, spee_frac * l_spee + extrusion.get(l_fdi, 0.0)], dtype=np.float64)
        landmarks.append(
            ArchLandmarkPointSpec(
                landmark_id=f"LM_{l_fdi}",
                side="left",
                fdi_tooth=l_fdi,
                cusp_point_lps=_las_to_lps(float(l_vec[0]), float(l_vec[1]), float(l_vec[2])),
            )
        )

    midline = DentalMidlineSpec(
        incisal_contact_lps=_las_to_lps(0.0, 20.0, 0.0),
        gingival_zenith_mid_lps=_las_to_lps(0.0, 20.0, gin_s),
    )
    return landmarks, midline


def _random_se3(seed: int, t_norm: float = 1000.0) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    a_mat = rng.normal(size=(3, 3))
    q_mat, r_mat = np.linalg.qr(a_mat)
    diag = np.sign(np.diag(r_mat))
    diag[diag == 0.0] = 1.0
    q_mat = q_mat @ np.diag(diag)
    if np.linalg.det(q_mat) < 0.0:
        q_mat[:, 0] = -q_mat[:, 0]
    t_dir = rng.normal(size=3)
    t_vec = t_dir / np.linalg.norm(t_dir) * float(t_norm)
    return q_mat, t_vec


def _apply_se3_pt(rot: np.ndarray, trans: np.ndarray, pt: Tuple[float, float, float]) -> Tuple[float, float, float]:
    out = rot @ np.asarray(pt, dtype=np.float64) + trans
    return (float(out[0]), float(out[1]), float(out[2]))


def _apply_se3_vec(rot: np.ndarray, vec: Tuple[float, float, float]) -> Tuple[float, float, float]:
    out = rot @ np.asarray(vec, dtype=np.float64)
    return (float(out[0]), float(out[1]), float(out[2]))


def _transform_inputs_se3(
    landmarks: List[ArchLandmarkPointSpec],
    frame: CranialReferenceFrameSpec,
    midline: DentalMidlineSpec,
    rot: np.ndarray,
    trans: np.ndarray,
) -> Tuple[List[ArchLandmarkPointSpec], CranialReferenceFrameSpec, DentalMidlineSpec]:
    frame_t = CranialReferenceFrameSpec(
        facial_midline_origin_lps=_apply_se3_pt(rot, trans, frame.facial_midline_origin_lps),
        right_to_left_dir_lps=_apply_se3_vec(rot, frame.right_to_left_dir_lps),
        posterior_to_anterior_dir_lps=_apply_se3_vec(rot, frame.posterior_to_anterior_dir_lps),
        inferior_to_superior_dir_lps=_apply_se3_vec(rot, frame.inferior_to_superior_dir_lps),
    )
    midline_t = DentalMidlineSpec(
        incisal_contact_lps=_apply_se3_pt(rot, trans, midline.incisal_contact_lps),
        gingival_zenith_mid_lps=_apply_se3_pt(rot, trans, midline.gingival_zenith_mid_lps),
    )
    landmarks_t = [
        ArchLandmarkPointSpec(
            landmark_id=lm.landmark_id,
            side=lm.side,
            fdi_tooth=lm.fdi_tooth,
            cusp_point_lps=_apply_se3_pt(rot, trans, lm.cusp_point_lps),
        )
        for lm in landmarks
    ]
    return landmarks_t, frame_t, midline_t


# =============================================================================
# 1. Analytical Symmetric Maxillary & Mandibular Arches (PASS)
# =============================================================================


def test_01_analytic_symmetric_maxillary_and_mandibular_arches_with_1_5mm_spee_pass() -> None:
    frame = _default_lps_cranial_frame()
    thr = _standard_thresholds()

    max_lms, max_mid = _build_symmetric_arch(arch="maxilla", spee_depth_mm=1.5)
    qc_max = evaluate_occlusal_plane_symmetry_qc(
        max_lms, cranial_frame=frame, dental_midline=max_mid, thresholds=thr, case_id="OPS-MAX1"
    )
    assert qc_max.status == "PASS" and qc_max.passed is True
    assert qc_max.failure_reasons == ()
    assert qc_max.arch == "maxilla"
    assert qc_max.n_landmarks == 10 and qc_max.n_bilateral_pairs == 5
    assert qc_max.occlusal_cant_deg == pytest.approx(0.0, abs=1e-12)
    assert qc_max.occlusal_pitch_deg == pytest.approx(0.0, abs=1e-12)
    assert qc_max.dental_midline_shift_mm == pytest.approx(0.0, abs=1e-12)
    assert qc_max.dental_midline_cant_deg == pytest.approx(0.0, abs=1e-12)
    assert qc_max.left_curve_of_spee_depth_mm == pytest.approx(1.5, abs=1e-12)
    assert qc_max.right_curve_of_spee_depth_mm == pytest.approx(1.5, abs=1e-12)
    assert qc_max.bilateral_symmetry_rms_mm == pytest.approx(0.0, abs=1e-12)
    assert qc_max.max_bilateral_pair_asymmetry_mm == pytest.approx(0.0, abs=1e-12)
    assert qc_max.plane_residual_rms_mm is not None and 0.0 < qc_max.plane_residual_rms_mm < 1.0

    mand_lms, mand_mid = _build_symmetric_arch(arch="mandible", spee_depth_mm=1.5)
    qc_mand = evaluate_occlusal_plane_symmetry_qc(
        mand_lms, cranial_frame=frame, dental_midline=mand_mid, thresholds=thr, case_id="OPS-LOWER1"
    )
    assert qc_mand.status == "PASS" and qc_mand.passed is True
    assert qc_mand.failure_reasons == ()
    assert qc_mand.arch == "mandible"
    assert qc_mand.n_landmarks == 10 and qc_mand.n_bilateral_pairs == 5
    assert qc_mand.occlusal_cant_deg == pytest.approx(0.0, abs=1e-12)
    assert qc_mand.occlusal_pitch_deg == pytest.approx(0.0, abs=1e-12)
    assert qc_mand.dental_midline_shift_mm == pytest.approx(0.0, abs=1e-12)
    assert qc_mand.dental_midline_cant_deg == pytest.approx(0.0, abs=1e-12)
    assert qc_mand.left_curve_of_spee_depth_mm == pytest.approx(1.5, abs=1e-12)
    assert qc_mand.right_curve_of_spee_depth_mm == pytest.approx(1.5, abs=1e-12)
    assert qc_mand.bilateral_symmetry_rms_mm == pytest.approx(0.0, abs=1e-12)

    diag = occlusal_plane_symmetry_diagnostics([qc_max, qc_mand], case_tag="OPS-FULL-ARCH")
    assert diag["overall_status"] == "PASS" and diag["passed"] is True
    assert diag["n_cases"] == 2 and diag["n_passed"] == 2 and diag["n_failed"] == 0
    assert diag["blocking_reasons"] == []
    json.dumps(diag, allow_nan=False, ensure_ascii=False)


# =============================================================================
# 2. Occlusal Cant (5 deg) & Sagittal Pitch (12 deg) Failures
# =============================================================================


def test_02_occlusal_cant_5deg_and_sagittal_pitch_12deg_fail() -> None:
    frame = _default_lps_cranial_frame()

    # 5 deg frontal cant (roll) on normal 1.5 mm Spee arch: exact cant = 5.0 deg, pitch = 0.0 deg.
    cant_lms, cant_mid = _build_symmetric_arch(arch="maxilla", spee_depth_mm=1.5, cant_deg=5.0)
    qc_cant = evaluate_occlusal_plane_symmetry_qc(
        cant_lms,
        cranial_frame=frame,
        dental_midline=cant_mid,
        thresholds=_standard_thresholds(max_cant=2.0, max_sym=10.0),
        case_id="OPS-CANT5",
    )
    assert qc_cant.status == "FAIL" and qc_cant.passed is False
    assert qc_cant.occlusal_cant_deg == pytest.approx(5.0, abs=1e-11)
    assert qc_cant.occlusal_pitch_deg == pytest.approx(0.0, abs=1e-11)
    assert qc_cant.failure_reasons == ("OCCLUSAL_CANT_EXCEEDED",)

    # With tight bilateral symmetry threshold, 5 deg cant also triggers vertical bilateral asymmetry.
    qc_cant_strict = evaluate_occlusal_plane_symmetry_qc(
        cant_lms,
        cranial_frame=frame,
        dental_midline=cant_mid,
        thresholds=_standard_thresholds(max_cant=2.0, max_sym=1.5),
        case_id="OPS-CANT5-STRICT",
    )
    assert "OCCLUSAL_CANT_EXCEEDED" in qc_cant_strict.failure_reasons
    assert "BILATERAL_ARCH_ASYMMETRY_EXCEEDED" in qc_cant_strict.failure_reasons

    # 12 deg sagittal pitch: exact pitch = 12.0 deg, cant = 0.0 deg, Spee preserved at 1.5 mm, sym = 0.0 mm.
    pitch_lms, pitch_mid = _build_symmetric_arch(arch="mandible", spee_depth_mm=1.5, pitch_deg=12.0)
    qc_pitch = evaluate_occlusal_plane_symmetry_qc(
        pitch_lms,
        cranial_frame=frame,
        dental_midline=pitch_mid,
        thresholds=_standard_thresholds(max_pitch=5.0),
        case_id="OPS-PITCH12",
    )
    assert qc_pitch.status == "FAIL" and qc_pitch.passed is False
    assert qc_pitch.occlusal_pitch_deg == pytest.approx(12.0, abs=1e-11)
    assert qc_pitch.occlusal_cant_deg == pytest.approx(0.0, abs=1e-11)
    assert qc_pitch.left_curve_of_spee_depth_mm == pytest.approx(1.5, abs=1e-11)
    assert qc_pitch.right_curve_of_spee_depth_mm == pytest.approx(1.5, abs=1e-11)
    assert qc_pitch.bilateral_symmetry_rms_mm == pytest.approx(0.0, abs=1e-11)
    assert qc_pitch.failure_reasons == ("OCCLUSAL_PITCH_EXCEEDED",)


# =============================================================================
# 3. Dental Midline Shift (3.0 mm) & Midline Cant (6 deg) Failures
# =============================================================================


def test_03_dental_midline_shift_3mm_and_cant_6deg_fail() -> None:
    frame = _default_lps_cranial_frame()
    thr = _standard_thresholds(max_shift=1.5, max_mcant=3.0)
    lms, _ = _build_symmetric_arch(arch="maxilla", spee_depth_mm=1.5)

    # 3.0 mm horizontal shift toward patient left (+L) and right (-L)
    for signed_shift in (3.0, -3.0):
        shifted_mid = DentalMidlineSpec(
            incisal_contact_lps=_las_to_lps(signed_shift, 20.0, 0.0),
            gingival_zenith_mid_lps=_las_to_lps(signed_shift, 20.0, 10.0),
        )
        qc_shift = evaluate_occlusal_plane_symmetry_qc(
            lms, cranial_frame=frame, dental_midline=shifted_mid, thresholds=thr, case_id="OPS-SHIFT3"
        )
        assert qc_shift.status == "FAIL"
        assert qc_shift.dental_midline_shift_mm == pytest.approx(3.0, abs=1e-12)
        assert qc_shift.signed_dental_midline_shift_mm == pytest.approx(signed_shift, abs=1e-12)
        assert qc_shift.dental_midline_cant_deg == pytest.approx(0.0, abs=1e-12)
        assert qc_shift.failure_reasons == ("DENTAL_MIDLINE_SHIFT_EXCEEDED",)

    # 6.0 deg frontal midline cant (both maxillary +S and mandibular -S gingival zenith)
    ang = math.radians(6.0)
    for arch, s_sign in (("maxilla", 1.0), ("mandible", -1.0)):
        arch_lms, _ = _build_symmetric_arch(arch=arch)
        canted_mid = DentalMidlineSpec(
            incisal_contact_lps=_las_to_lps(0.0, 20.0, 0.0),
            gingival_zenith_mid_lps=_las_to_lps(10.0 * math.sin(ang), 20.0, s_sign * 10.0 * math.cos(ang)),
        )
        qc_mcant = evaluate_occlusal_plane_symmetry_qc(
            arch_lms, cranial_frame=frame, dental_midline=canted_mid, thresholds=thr, case_id="OPS-MCANT6"
        )
        assert qc_mcant.status == "FAIL"
        assert qc_mcant.dental_midline_shift_mm == pytest.approx(0.0, abs=1e-12)
        assert qc_mcant.dental_midline_cant_deg == pytest.approx(6.0, abs=1e-12)
        assert qc_mcant.failure_reasons == ("DENTAL_MIDLINE_CANT_EXCEEDED",)

    # Purely anteroposterior midline segment has zero frontal (L, S) projection -> fail closed.
    ap_only_mid = DentalMidlineSpec(
        incisal_contact_lps=_las_to_lps(0.0, 20.0, 0.0),
        gingival_zenith_mid_lps=_las_to_lps(0.0, 10.0, 0.0),
    )
    with pytest.raises(OcclusalPlaneSymmetryError, match="ZERO_FRONTAL_PROJECTION"):
        evaluate_occlusal_plane_symmetry_qc(
            lms, cranial_frame=frame, dental_midline=ap_only_mid, thresholds=thr, case_id="OPS-AP"
        )


# =============================================================================
# 4. Curve of Spee: Deep (4.5 mm) & Reversed (-1.0 mm) Failures
# =============================================================================


def test_04_curve_of_spee_deep_4_5mm_and_reversed_neg1mm_fail() -> None:
    frame = _default_lps_cranial_frame()
    thr = _standard_thresholds(min_spee=0.0, max_spee=3.0, max_res=5.0)

    # Deep Curve of Spee (4.5 mm)
    deep_lms, deep_mid = _build_symmetric_arch(arch="mandible", spee_depth_mm=4.5)
    qc_deep = evaluate_occlusal_plane_symmetry_qc(
        deep_lms, cranial_frame=frame, dental_midline=deep_mid, thresholds=thr, case_id="OPS-SPEE-DEEP"
    )
    assert qc_deep.status == "FAIL"
    assert qc_deep.left_curve_of_spee_depth_mm == pytest.approx(4.5, abs=1e-12)
    assert qc_deep.right_curve_of_spee_depth_mm == pytest.approx(4.5, abs=1e-12)
    assert qc_deep.failure_reasons == ("CURVE_OF_SPEE_OUT_OF_RANGE",)

    # Reversed Curve of Spee (-1.0 mm)
    rev_lms, rev_mid = _build_symmetric_arch(arch="maxilla", spee_depth_mm=-1.0)
    qc_rev = evaluate_occlusal_plane_symmetry_qc(
        rev_lms, cranial_frame=frame, dental_midline=rev_mid, thresholds=thr, case_id="OPS-SPEE-REV"
    )
    assert qc_rev.status == "FAIL"
    assert qc_rev.left_curve_of_spee_depth_mm == pytest.approx(-1.0, abs=1e-12)
    assert qc_rev.right_curve_of_spee_depth_mm == pytest.approx(-1.0, abs=1e-12)
    assert qc_rev.failure_reasons == ("CURVE_OF_SPEE_OUT_OF_RANGE",)

    # Unilateral deep Curve of Spee (left 4.5 mm, right 1.5 mm) still triggers CURVE_OF_SPEE_OUT_OF_RANGE.
    uni_lms, uni_mid = _build_symmetric_arch(
        arch="mandible", spee_depth_mm=4.5, right_spee_override_mm=1.5
    )
    qc_uni = evaluate_occlusal_plane_symmetry_qc(
        uni_lms,
        cranial_frame=frame,
        dental_midline=uni_mid,
        thresholds=_standard_thresholds(min_spee=0.0, max_spee=3.0, max_sym=10.0, max_res=5.0, max_cant=10.0),
        case_id="OPS-SPEE-UNI",
    )
    assert qc_uni.left_curve_of_spee_depth_mm == pytest.approx(4.5, abs=1e-12)
    assert qc_uni.right_curve_of_spee_depth_mm == pytest.approx(1.5, abs=1e-12)
    assert qc_uni.failure_reasons == ("CURVE_OF_SPEE_OUT_OF_RANGE",)


# =============================================================================
# 5. Collapsed Asymmetric Left Quadrant & Non-Planarity Outlier Failures
# =============================================================================


def test_05_collapsed_asymmetric_left_quadrant_and_nonplanar_outlier_fail() -> None:
    frame = _default_lps_cranial_frame()

    # Left premolars & molar (24, 25, 26) collapsed lingually by 4.0 mm -> RMS = sqrt((0+0+16+16+16)/5) = sqrt(9.6).
    asym_lms, asym_mid = _build_symmetric_arch(
        arch="maxilla", spee_depth_mm=1.5, left_quadrant_collapse_mm=4.0
    )
    qc_asym = evaluate_occlusal_plane_symmetry_qc(
        asym_lms, cranial_frame=frame, dental_midline=asym_mid, thresholds=_standard_thresholds(max_sym=1.5), case_id="OPS-ASYM"
    )
    assert qc_asym.status == "FAIL"
    assert qc_asym.bilateral_symmetry_rms_mm == pytest.approx(math.sqrt(48.0 / 5.0), abs=1e-12)
    assert qc_asym.max_bilateral_pair_asymmetry_mm == pytest.approx(4.0, abs=1e-12)
    assert qc_asym.failure_reasons == ("BILATERAL_ARCH_ASYMMETRY_EXCEEDED",)

    # Bilateral symmetric extrusion on 14 & 24 causes non-planarity > 2.0 mm while symmetry remains 0.0 mm.
    np_lms, np_mid = _build_symmetric_arch(
        arch="maxilla", spee_depth_mm=0.0, extrusion_mm_by_fdi={14: 6.0, 24: 6.0}
    )
    qc_np = evaluate_occlusal_plane_symmetry_qc(
        np_lms,
        cranial_frame=frame,
        dental_midline=np_mid,
        thresholds=_standard_thresholds(min_spee=-10.0, max_spee=10.0, max_res=2.0),
        case_id="OPS-NONPLANAR",
    )
    assert qc_np.status == "FAIL"
    assert qc_np.bilateral_symmetry_rms_mm == pytest.approx(0.0, abs=1e-12)
    assert qc_np.plane_residual_rms_mm is not None and qc_np.plane_residual_rms_mm > 2.0
    assert qc_np.failure_reasons == ("OCCLUSAL_PLANE_NONPLANARITY_EXCEEDED",)


# =============================================================================
# 6. Insufficient Landmarks, Collinear Points & Missing Bilateral Pairs
# =============================================================================


def test_06_insufficient_landmarks_collinear_and_missing_bilateral_pairs_fail() -> None:
    frame = _default_lps_cranial_frame()
    thr = _standard_thresholds()
    mid = DentalMidlineSpec(
        incisal_contact_lps=_las_to_lps(0.0, 20.0, 0.0),
        gingival_zenith_mid_lps=_las_to_lps(0.0, 20.0, 10.0),
    )

    # Empty landmarks
    qc_empty = evaluate_occlusal_plane_symmetry_qc(
        [], cranial_frame=frame, dental_midline=mid, thresholds=thr, case_id="OPS-EMPTY"
    )
    assert qc_empty.status == "FAIL"
    assert qc_empty.arch is None
    assert qc_empty.occlusal_plane_normal_lps is None
    assert qc_empty.occlusal_cant_deg is None
    assert qc_empty.bilateral_symmetry_rms_mm is None
    assert qc_empty.failure_reasons == ("INSUFFICIENT_ARCH_LANDMARKS", "MISSING_BILATERAL_PAIRS")

    # 2 landmarks (1 bilateral pair, still insufficient for plane)
    two_lms = [
        ArchLandmarkPointSpec("R16", "right", 16, _las_to_lps(-25.0, -20.0, 0.0)),
        ArchLandmarkPointSpec("L26", "left", 26, _las_to_lps(25.0, -20.0, 0.0)),
    ]
    qc_two = evaluate_occlusal_plane_symmetry_qc(
        two_lms, cranial_frame=frame, dental_midline=mid, thresholds=thr, case_id="OPS-TWO"
    )
    assert qc_two.status == "FAIL"
    assert qc_two.n_bilateral_pairs == 1 and qc_two.bilateral_symmetry_rms_mm == pytest.approx(0.0, abs=1e-12)
    assert qc_two.failure_reasons == ("INSUFFICIENT_ARCH_LANDMARKS",)

    # 4 collinear landmarks along L axis
    collinear = [
        ArchLandmarkPointSpec("R16", "right", 16, _las_to_lps(-25.0, 0.0, 0.0)),
        ArchLandmarkPointSpec("R14", "right", 14, _las_to_lps(-10.0, 0.0, 0.0)),
        ArchLandmarkPointSpec("L24", "left", 24, _las_to_lps(10.0, 0.0, 0.0)),
        ArchLandmarkPointSpec("L26", "left", 26, _las_to_lps(25.0, 0.0, 0.0)),
    ]
    qc_col = evaluate_occlusal_plane_symmetry_qc(
        collinear, cranial_frame=frame, dental_midline=mid, thresholds=thr, case_id="OPS-COLLINEAR"
    )
    assert qc_col.status == "FAIL"
    assert qc_col.occlusal_plane_normal_lps is None
    assert qc_col.failure_reasons == ("INSUFFICIENT_ARCH_LANDMARKS",)

    # Unilateral right-only arch (4 coplanar non-collinear landmarks, 0 bilateral pairs)
    unilateral = [
        ArchLandmarkPointSpec("R11", "right", 11, _las_to_lps(-4.0, 20.0, 0.0)),
        ArchLandmarkPointSpec("R13", "right", 13, _las_to_lps(-16.0, 10.0, 0.0)),
        ArchLandmarkPointSpec("R14", "right", 14, _las_to_lps(-22.0, 0.0, 0.0)),
        ArchLandmarkPointSpec("R16", "right", 16, _las_to_lps(-28.0, -20.0, 0.0)),
    ]
    qc_uni = evaluate_occlusal_plane_symmetry_qc(
        unilateral, cranial_frame=frame, dental_midline=mid, thresholds=thr, case_id="OPS-UNILAT"
    )
    assert qc_uni.status == "FAIL"
    assert qc_uni.n_bilateral_pairs == 0
    assert qc_uni.bilateral_symmetry_rms_mm is None
    assert qc_uni.left_curve_of_spee_depth_mm is None
    assert qc_uni.right_curve_of_spee_depth_mm == pytest.approx(0.0, abs=1e-12)
    assert qc_uni.failure_reasons == ("MISSING_BILATERAL_PAIRS",)


# =============================================================================
# 7. 16x SE(3) 1000 mm Invariance, Permutation Invariance & ULP Boundaries
# =============================================================================


def test_07_se3_1000mm_invariance_16_seeds_permutation_and_ulp_boundary() -> None:
    frame = _default_lps_cranial_frame(origin=(12.3, -45.6, 78.9))
    base_lms, _ = _build_symmetric_arch(
        arch="maxilla",
        spee_depth_mm=1.8,
        cant_deg=3.2,
        pitch_deg=4.7,
        left_quadrant_collapse_mm=2.1,
        right_spee_override_mm=1.2,
    )
    # Shift points relative to non-zero cranial origin so they remain clinically positioned.
    ox, oy, oz = frame.facial_midline_origin_lps
    lms = [
        ArchLandmarkPointSpec(
            lm.landmark_id,
            lm.side,
            lm.fdi_tooth,
            (lm.cusp_point_lps[0] + ox, lm.cusp_point_lps[1] + oy, lm.cusp_point_lps[2] + oz),
        )
        for lm in base_lms
    ]
    ang = math.radians(2.4)
    mid = DentalMidlineSpec(
        incisal_contact_lps=(ox + 1.1, oy - 20.0, oz + 0.0),
        gingival_zenith_mid_lps=(ox + 1.1 + 10.0 * math.sin(ang), oy - 20.0, oz + 10.0 * math.cos(ang)),
    )
    thr = _standard_thresholds()
    ref = evaluate_occlusal_plane_symmetry_qc(
        lms, cranial_frame=frame, dental_midline=mid, thresholds=thr, case_id="OPS-SE3-REF"
    )
    assert ref.occlusal_plane_normal_lps is not None

    # 16 independent random SE(3) transforms at 1000 mm translation norm
    for seed in range(15000, 15016):
        rot, trans = _random_se3(seed, t_norm=1000.0)
        lms_t, frame_t, mid_t = _transform_inputs_se3(lms, frame, mid, rot, trans)
        cur = evaluate_occlusal_plane_symmetry_qc(
            lms_t, cranial_frame=frame_t, dental_midline=mid_t, thresholds=thr, case_id="OPS-SE3-REF"
        )
        assert cur.status == ref.status and cur.passed is ref.passed
        assert cur.failure_reasons == ref.failure_reasons
        assert cur.occlusal_plane_normal_lps is not None
        expected_n = rot @ np.asarray(ref.occlusal_plane_normal_lps, dtype=np.float64)
        assert np.linalg.norm(np.asarray(cur.occlusal_plane_normal_lps) - expected_n) < 1e-11
        for field_name in (
            "occlusal_cant_deg",
            "signed_occlusal_cant_deg",
            "occlusal_pitch_deg",
            "signed_occlusal_pitch_deg",
            "plane_residual_rms_mm",
            "dental_midline_shift_mm",
            "signed_dental_midline_shift_mm",
            "dental_midline_cant_deg",
            "signed_dental_midline_cant_deg",
            "left_curve_of_spee_depth_mm",
            "right_curve_of_spee_depth_mm",
            "bilateral_symmetry_rms_mm",
            "max_bilateral_pair_asymmetry_mm",
        ):
            v_ref = getattr(ref, field_name)
            v_cur = getattr(cur, field_name)
            assert v_ref is not None and v_cur is not None
            assert abs(v_cur - v_ref) < 1e-11, f"SE(3) drift on {field_name} seed={seed}"

    # Landmark permutation invariance (12 random permutations -> bit-for-bit identical metrics)
    rng = random.Random(15099)
    for _ in range(12):
        perm = list(lms)
        rng.shuffle(perm)
        cur_p = evaluate_occlusal_plane_symmetry_qc(
            perm, cranial_frame=frame, dental_midline=mid, thresholds=thr, case_id="OPS-SE3-REF"
        )
        assert cur_p.status == ref.status and cur_p.failure_reasons == ref.failure_reasons
        assert cur_p.occlusal_cant_deg == ref.occlusal_cant_deg
        assert cur_p.occlusal_pitch_deg == ref.occlusal_pitch_deg
        assert cur_p.plane_residual_rms_mm == ref.plane_residual_rms_mm
        assert cur_p.left_curve_of_spee_depth_mm == ref.left_curve_of_spee_depth_mm
        assert cur_p.right_curve_of_spee_depth_mm == ref.right_curve_of_spee_depth_mm
        assert cur_p.bilateral_symmetry_rms_mm == ref.bilateral_symmetry_rms_mm
        assert cur_p.bilateral_pairs == ref.bilateral_pairs

    # Scale-aware ULP boundary consistency: tol = 1e-9 * max(1.0, abs(thr))
    clean_lms, _ = _build_symmetric_arch(arch="maxilla", spee_depth_mm=1.5)
    for thr_shift in (1.0, 10.0):
        tol = 1e-9 * max(1.0, abs(thr_shift))
        mid_pass = DentalMidlineSpec(
            incisal_contact_lps=_las_to_lps(thr_shift + 0.5 * tol, 20.0, 0.0),
            gingival_zenith_mid_lps=_las_to_lps(thr_shift + 0.5 * tol, 20.0, 10.0),
        )
        qc_ok = evaluate_occlusal_plane_symmetry_qc(
            clean_lms,
            cranial_frame=_default_lps_cranial_frame(),
            dental_midline=mid_pass,
            thresholds=_standard_thresholds(max_shift=thr_shift),
            case_id="OPS-ULP-OK",
        )
        assert qc_ok.status == "PASS"

        mid_fail = DentalMidlineSpec(
            incisal_contact_lps=_las_to_lps(thr_shift + 10.0 * tol, 20.0, 0.0),
            gingival_zenith_mid_lps=_las_to_lps(thr_shift + 10.0 * tol, 20.0, 10.0),
        )
        qc_bad = evaluate_occlusal_plane_symmetry_qc(
            clean_lms,
            cranial_frame=_default_lps_cranial_frame(),
            dental_midline=mid_fail,
            thresholds=_standard_thresholds(max_shift=thr_shift),
            case_id="OPS-ULP-FAIL",
        )
        assert qc_bad.status == "FAIL"
        assert qc_bad.failure_reasons == ("DENTAL_MIDLINE_SHIFT_EXCEEDED",)


# =============================================================================
# 8. Extreme Frame Scale Safety (1e200 / 1e-320) & Input Hardening
# =============================================================================


@pytest.mark.parametrize("scale", [1e200, 1e-320])
def test_08_extreme_frame_norm_safety_1e200_and_1e_320(scale: float) -> None:
    lms, mid = _build_symmetric_arch(arch="maxilla", spee_depth_mm=1.5, cant_deg=1.2)
    thr = _standard_thresholds()
    ref = evaluate_occlusal_plane_symmetry_qc(
        lms, cranial_frame=_default_lps_cranial_frame(), dental_midline=mid, thresholds=thr, case_id="OPS-SCALE"
    )
    scaled_frame = CranialReferenceFrameSpec(
        facial_midline_origin_lps=(0.0, 0.0, 0.0),
        right_to_left_dir_lps=(scale, 0.0, 0.0),
        posterior_to_anterior_dir_lps=(0.0, -scale, 0.0),
        inferior_to_superior_dir_lps=(0.0, 0.0, scale),
    )
    cur = evaluate_occlusal_plane_symmetry_qc(
        lms, cranial_frame=scaled_frame, dental_midline=mid, thresholds=thr, case_id="OPS-SCALE"
    )
    assert cur.status == ref.status
    assert cur.occlusal_cant_deg == pytest.approx(ref.occlusal_cant_deg, abs=1e-12)
    assert cur.left_curve_of_spee_depth_mm == pytest.approx(ref.left_curve_of_spee_depth_mm, abs=1e-12)
    diag = occlusal_plane_symmetry_diagnostics([cur], case_tag="OPS-SCALE")
    assert diag["status"] == ref.status


def test_09_invalid_frames_fdi_thresholds_and_zero_defaults_fail_closed() -> None:
    # Zero hardcoded defaults on every input spec & threshold dataclass.
    for cls in (
        CranialReferenceFrameSpec,
        ArchLandmarkPointSpec,
        DentalMidlineSpec,
        OcclusalPlaneSymmetryThresholds,
    ):
        sig = inspect.signature(cls)
        for param in sig.parameters.values():
            assert param.default is inspect.Parameter.empty, f"Hardcoded default found on {cls.__name__}.{param.name}"

    # Left-handed / reflected frame (det = -1) rejected.
    with pytest.raises(OcclusalPlaneSymmetryError, match="NOT_RIGHT_HANDED_LPS_FRAME"):
        CranialReferenceFrameSpec(
            facial_midline_origin_lps=(0.0, 0.0, 0.0),
            right_to_left_dir_lps=(1.0, 0.0, 0.0),
            posterior_to_anterior_dir_lps=(0.0, 1.0, 0.0),  # +Y = Posterior, NOT Anterior -> det = -1!
            inferior_to_superior_dir_lps=(0.0, 0.0, 1.0),
        )

    # Non-orthogonal frame rejected.
    with pytest.raises(OcclusalPlaneSymmetryError, match="AXES_NOT_ORTHOGONAL"):
        CranialReferenceFrameSpec(
            facial_midline_origin_lps=(0.0, 0.0, 0.0),
            right_to_left_dir_lps=(1.0, 0.2, 0.0),
            posterior_to_anterior_dir_lps=(0.0, -1.0, 0.0),
            inferior_to_superior_dir_lps=(0.0, 0.0, 1.0),
        )

    # Zero vector & NaN/Inf rejected.
    with pytest.raises(OcclusalPlaneSymmetryError):
        CranialReferenceFrameSpec((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0))
    with pytest.raises(OcclusalPlaneSymmetryError):
        CranialReferenceFrameSpec((float("nan"), 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0))

    # Invalid FDI, bool FDI, side/FDI quadrant mismatch, invalid side.
    with pytest.raises(OcclusalPlaneSymmetryError):
        ArchLandmarkPointSpec("LM_ERR_A", "right", 19, (0.0, 0.0, 0.0))
    with pytest.raises(OcclusalPlaneSymmetryError):
        ArchLandmarkPointSpec("LM_ERR_B", "right", True, (0.0, 0.0, 0.0))  # type: ignore[arg-type]
    with pytest.raises(OcclusalPlaneSymmetryError, match="SIDE_FDI_QUADRANT_MISMATCH"):
        ArchLandmarkPointSpec("LM_ERR_C", "right", 26, (0.0, 0.0, 0.0))
    with pytest.raises(OcclusalPlaneSymmetryError, match="SIDE_FDI_QUADRANT_MISMATCH"):
        ArchLandmarkPointSpec("LM_ERR_D", "left", 46, (0.0, 0.0, 0.0))
    with pytest.raises(OcclusalPlaneSymmetryError, match="INVALID_ARCH_SIDE"):
        ArchLandmarkPointSpec("LM_ERR_E", "buccal", 16, (0.0, 0.0, 0.0))

    # Coincident dental midline points rejected.
    with pytest.raises(OcclusalPlaneSymmetryError, match="COINCIDENT_MIDLINE_POINTS"):
        DentalMidlineSpec((0.0, -20.0, 0.0), (0.0, -20.0, 0.0))

    # Invalid thresholds (min > max Spee, negative shift, cant > 90, bool).
    with pytest.raises(OcclusalPlaneSymmetryError, match="MIN_EXCEEDS_MAX"):
        _standard_thresholds(min_spee=3.5, max_spee=2.0)
    with pytest.raises(OcclusalPlaneSymmetryError):
        _standard_thresholds(max_shift=-0.1)
    with pytest.raises(OcclusalPlaneSymmetryError):
        _standard_thresholds(max_cant=95.0)
    with pytest.raises(OcclusalPlaneSymmetryError):
        OcclusalPlaneSymmetryThresholds(True, 5.0, 1.5, 3.0, 0.0, 3.0, 1.5, 2.0)  # type: ignore[arg-type]

    # Mixed maxillary & mandibular landmarks rejected; duplicate (side, fdi) rejected.
    frame = _default_lps_cranial_frame()
    mid = DentalMidlineSpec((0.0, -20.0, 0.0), (0.0, -20.0, 10.0))
    thr = _standard_thresholds()
    with pytest.raises(OcclusalPlaneSymmetryError, match="MIXED_MAXILLARY_AND_MANDIBULAR_FDI"):
        evaluate_occlusal_plane_symmetry_qc(
            [
                ArchLandmarkPointSpec("U16", "right", 16, _las_to_lps(-25.0, -20.0, 0.0)),
                ArchLandmarkPointSpec("L46", "right", 46, _las_to_lps(-25.0, -20.0, -2.0)),
            ],
            cranial_frame=frame,
            dental_midline=mid,
            thresholds=thr,
        )
    with pytest.raises(OcclusalPlaneSymmetryError, match="DUPLICATE_SIDE_FDI_TOOTH"):
        evaluate_occlusal_plane_symmetry_qc(
            [
                ArchLandmarkPointSpec("U16_MB", "right", 16, _las_to_lps(-25.0, -18.0, 0.0)),
                ArchLandmarkPointSpec("U16_DB", "right", 16, _las_to_lps(-25.0, -22.0, 0.0)),
            ],
            cranial_frame=frame,
            dental_midline=mid,
            thresholds=thr,
        )


# =============================================================================
# 10. Tamper, Forged PASS, EvilStr, Class @property, Monkeypatch & NFC/NFD/NFKC Dups
# =============================================================================


def test_10_tamper_forged_pass_evilstr_property_monkeypatch_and_unicode_dups(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = _default_lps_cranial_frame()
    thr = _standard_thresholds()
    bad_lms, bad_mid = _build_symmetric_arch(arch="maxilla", spee_depth_mm=1.5, cant_deg=5.0)
    fail_qc = evaluate_occlusal_plane_symmetry_qc(
        bad_lms, cranial_frame=frame, dental_midline=bad_mid, thresholds=thr, case_id="OPS-FORGE"
    )
    assert fail_qc.status == "FAIL"

    # 1. Forged PASS via dataclasses.replace rejected at construction.
    with pytest.raises(OcclusalPlaneSymmetryError):
        dataclasses.replace(fail_qc, status="PASS", passed=True, failure_reasons=())

    # 2. Forged PASS bypassing __init__ via object.__new__ + object.__setattr__.
    def _forge_qc(**overrides: object) -> OcclusalPlaneSymmetryQC:
        forged = object.__new__(OcclusalPlaneSymmetryQC)
        for k, v in object.__getattribute__(fail_qc, "__dict__").items():
            object.__setattr__(forged, k, overrides.get(k, v))
        return forged

    forged_pass = _forge_qc(status="PASS", passed=True, failure_reasons=())
    with pytest.raises(OcclusalPlaneSymmetryError):
        forged_pass.validate()
    with pytest.raises(OcclusalPlaneSymmetryStepError):
        occlusal_plane_symmetry_diagnostics([forged_pass])

    # Tampered metric (cant nudged from 5.0 -> 0.5) rejected.
    forged_metric = _forge_qc(occlusal_cant_deg=0.5)
    with pytest.raises(OcclusalPlaneSymmetryError):
        forged_metric.validate()
    with pytest.raises(OcclusalPlaneSymmetryStepError):
        occlusal_plane_symmetry_diagnostics([forged_metric])

    # Tampered governance flag rejected.
    forged_gov = _forge_qc(requires_doctor_confirmation=False)
    with pytest.raises(OcclusalPlaneSymmetryError):
        forged_gov.validate()
    with pytest.raises(OcclusalPlaneSymmetryStepError):
        occlusal_plane_symmetry_diagnostics([forged_gov])

    # 3. EvilStr subclass rejected in core & step.
    class EvilStr(str):
        pass

    with pytest.raises(OcclusalPlaneSymmetryError):
        ArchLandmarkPointSpec(EvilStr("LM_11"), "right", 11, _las_to_lps(-4.0, 20.0, 0.0))
    with pytest.raises(OcclusalPlaneSymmetryError):
        evaluate_occlusal_plane_symmetry_qc(
            bad_lms, cranial_frame=frame, dental_midline=bad_mid, thresholds=thr, case_id=EvilStr("OPS-EVIL")
        )
    with pytest.raises(OcclusalPlaneSymmetryStepError):
        occlusal_plane_symmetry_diagnostics([fail_qc], case_tag=EvilStr("OPS-EVIL"))
    forged_evil_status = _forge_qc(status=EvilStr("FAIL"))
    with pytest.raises(OcclusalPlaneSymmetryError):
        forged_evil_status.validate()
    with pytest.raises(OcclusalPlaneSymmetryStepError):
        occlusal_plane_symmetry_diagnostics([forged_evil_status])

    # 4. Subclass & EvilList container rejection.
    class SubQC(OcclusalPlaneSymmetryQC):
        pass

    sub_qc = object.__new__(SubQC)
    for k, v in object.__getattribute__(fail_qc, "__dict__").items():
        object.__setattr__(sub_qc, k, v)
    with pytest.raises(OcclusalPlaneSymmetryError):
        sub_qc.validate()
    with pytest.raises(OcclusalPlaneSymmetryStepError):
        occlusal_plane_symmetry_diagnostics([sub_qc])

    class EvilList(list):
        pass

    with pytest.raises(OcclusalPlaneSymmetryError):
        evaluate_occlusal_plane_symmetry_qc(
            EvilList(bad_lms), cranial_frame=frame, dental_midline=bad_mid, thresholds=thr
        )
    with pytest.raises(OcclusalPlaneSymmetryStepError):
        occlusal_plane_symmetry_diagnostics(EvilList([fail_qc]))
    with pytest.raises(OcclusalPlaneSymmetryStepError):
        occlusal_plane_symmetry_diagnostics([])

    # 5. Class-level @property shadowing rejected in both core and step.
    with monkeypatch.context() as mp:
        mp.setattr(OcclusalPlaneSymmetryQC, "status", property(lambda self: "PASS"), raising=False)
        with pytest.raises(OcclusalPlaneSymmetryError):
            fail_qc.validate()
        with pytest.raises(OcclusalPlaneSymmetryStepError):
            occlusal_plane_symmetry_diagnostics([fail_qc])

    # 6. Post-import monkeypatch of OcclusalPlaneSymmetryQC.validate AND ivn.phi_f06_guard
    #    MUST NOT allow forged PASS or PHI to pass occlusal_plane_symmetry_diagnostics!
    with monkeypatch.context() as mp:
        mp.setattr(OcclusalPlaneSymmetryQC, "validate", lambda self: None)
        mp.setattr(ops_mod, "_compute_occlusal_plane_symmetry_core", lambda *a, **kw: {})
        mp.setattr(guard_mod, "validate_clean_identifier", lambda v, **kw: str(v))
        mp.setattr(guard_mod, "validate_clean_nested_payload", lambda *a, **kw: None)
        with pytest.raises(OcclusalPlaneSymmetryStepError):
            occlusal_plane_symmetry_diagnostics([forged_pass])
        with pytest.raises(OcclusalPlaneSymmetryStepError):
            occlusal_plane_symmetry_diagnostics([fail_qc], case_tag="PatientName: John Doe")

    # 7. NFC / NFD / NFKC duplicate landmark_id and duplicate case_id rejection.
    good_lms, good_mid = _build_symmetric_arch(arch="maxilla", spee_depth_mm=1.5)
    dup_nfd = list(good_lms)
    dup_nfd[0] = ArchLandmarkPointSpec("R\u00e0ng_11", "right", 11, good_lms[0].cusp_point_lps)
    dup_nfd[1] = ArchLandmarkPointSpec("Ra\u0300ng_11", "left", 21, good_lms[1].cusp_point_lps)
    with pytest.raises(OcclusalPlaneSymmetryError, match="DUPLICATE_LANDMARK_ID"):
        evaluate_occlusal_plane_symmetry_qc(dup_nfd, cranial_frame=frame, dental_midline=good_mid, thresholds=thr)

    dup_nfkc = list(good_lms)
    dup_nfkc[0] = ArchLandmarkPointSpec("R\u00b2_11", "right", 11, good_lms[0].cusp_point_lps)
    dup_nfkc[1] = ArchLandmarkPointSpec("R2_11", "left", 21, good_lms[1].cusp_point_lps)
    with pytest.raises(OcclusalPlaneSymmetryError, match="DUPLICATE_LANDMARK_ID"):
        evaluate_occlusal_plane_symmetry_qc(dup_nfkc, cranial_frame=frame, dental_midline=good_mid, thresholds=thr)

    qc_nfc = evaluate_occlusal_plane_symmetry_qc(
        good_lms, cranial_frame=frame, dental_midline=good_mid, thresholds=thr, case_id="H\u00e0m_1"
    )
    qc_nfd = evaluate_occlusal_plane_symmetry_qc(
        good_lms, cranial_frame=frame, dental_midline=good_mid, thresholds=thr, case_id="Ha\u0300m_1"
    )
    with pytest.raises(OcclusalPlaneSymmetryStepError, match="DUPLICATE_CASE_ID"):
        occlusal_plane_symmetry_diagnostics([qc_nfc, qc_nfd])

    qc_sup = evaluate_occlusal_plane_symmetry_qc(
        good_lms, cranial_frame=frame, dental_midline=good_mid, thresholds=thr, case_id="OPS\u00b2"
    )
    qc_ascii = evaluate_occlusal_plane_symmetry_qc(
        good_lms, cranial_frame=frame, dental_midline=good_mid, thresholds=thr, case_id="OPS2"
    )
    with pytest.raises(OcclusalPlaneSymmetryStepError, match="DUPLICATE_CASE_ID"):
        occlusal_plane_symmetry_diagnostics([qc_sup, qc_ascii])


# =============================================================================
# 11. Zero-Echo PHI / DICOM / F06 Guard, Clean Vietnamese & Zero Duplicated Regexes
# =============================================================================


_DICOM_MARKERS = (
    "0x0002|0x0003", "0x3006,0x0024", "(0002,0003)", "(3006,0024)",
    "0002_0x0003", "0X3006 : 0X00AF", "0x00020003", "3006,0024",
    *(f"0x00{group}|0x00ab" for group in ("08", "10", "12", "16", "18", "20", "28", "32", "38", "40", "42")),
)
_DENSITY_MARKERS = (
    "sitehu", "sitehu_850", "Sitehu", "Sitehu_850", "R46sitehu850", "regionhu_850",
    "jawhu", "jawhu_850", "Jawhu", "Jawhu_850", "jawhu_mean", "cresthu",
    "barhu_850", "archhu", "jawgv", "ridgegv-123",
    *(f"d{grade}bone" for grade in "12345"),
)


@pytest.mark.parametrize(
    ("bad_id", "secret"),
    [
        ("PatientName: Nguyen Van A", "Nguyen Van A"),
        ("benh_nhan_tran_van_b", "tran_van_b"),
        ("ho_ten_le_thi_c", "le_thi_c"),
        ("sdt_0912345678", "0912345678"),
        ("doctor@clinic-vn.org", "clinic-vn.org"),
        ("ssn_123-45-6789", "123-45-6789"),
        ("AccessionNumber_99", "AccessionNumber"),
        ("bone_850_HU_dense", "850"),
        ("Misch_D2_secret", "Misch"),
        ("trabecular_density_zone", "trabecular"),
        ("cortical_bmd_check", "cortical"),
        *((marker, marker) for marker in _DICOM_MARKERS + _DENSITY_MARKERS),
        ("/Users/alice/case01.dcm", "alice"),
    ],
)
def test_11_phi_dicom_f06_zero_echo_across_all_identifiers(bad_id: str, secret: str) -> None:
    frame = _default_lps_cranial_frame()
    thr = _standard_thresholds()
    good_lms, good_mid = _build_symmetric_arch(arch="maxilla", spee_depth_mm=1.5)

    with pytest.raises(OcclusalPlaneSymmetryError) as exc1:
        ArchLandmarkPointSpec(bad_id, "right", 11, _las_to_lps(-4.0, 20.0, 0.0))
    assert secret not in str(exc1.value)

    with pytest.raises(OcclusalPlaneSymmetryError) as exc2:
        evaluate_occlusal_plane_symmetry_qc(
            good_lms, cranial_frame=frame, dental_midline=good_mid, thresholds=thr, case_id=bad_id
        )
    assert secret not in str(exc2.value)

    qc = evaluate_occlusal_plane_symmetry_qc(
        good_lms, cranial_frame=frame, dental_midline=good_mid, thresholds=thr, case_id="OPS-CLEAN"
    )
    with pytest.raises(OcclusalPlaneSymmetryStepError) as exc3:
        occlusal_plane_symmetry_diagnostics([qc], case_tag=bad_id)
    assert secret not in str(exc3.value)


@pytest.mark.parametrize(
    "clean_id",
    [
        "OPS-MAX1",
        "Hàm dưới: răng 46",
        "Hàm trên: cung răng thẩm mỹ 16",
        "Cung_hàm_dưới_V2",
        "khu_1", "thu_2", "phu_1", "nhu_1", "chu_vi_1", "thu_nghiem_1",
        "Răng_16_đỉnh_múi", "ARCH-U1", "exam_123",
    ],
)
def test_12_clean_ascii_and_vietnamese_allowlist_and_zero_duplicated_regexes(clean_id: str) -> None:
    frame = _default_lps_cranial_frame()
    thr = _standard_thresholds()
    lms, mid = _build_symmetric_arch(arch="mandible", spee_depth_mm=1.5)
    lms_vn = [
        ArchLandmarkPointSpec(
            landmark_id=clean_id if i == 0 else lm.landmark_id,
            side=lm.side,
            fdi_tooth=lm.fdi_tooth,
            cusp_point_lps=lm.cusp_point_lps,
        )
        for i, lm in enumerate(lms)
    ]
    qc = evaluate_occlusal_plane_symmetry_qc(
        lms_vn, cranial_frame=frame, dental_midline=mid, thresholds=thr, case_id=clean_id
    )
    assert qc.status == "PASS"
    diag = occlusal_plane_symmetry_diagnostics([qc], case_tag=clean_id)
    assert diag["status"] == "PASS"
    assert diag["case_tag"] == diag["cases"][0]["case_id"] == clean_id
    assert diag["cases"][0]["bilateral_pairs"][0]["right_landmark_id"] == clean_id
    encoded = json.dumps(diag, allow_nan=False, ensure_ascii=False)
    assert clean_id in encoded

    # Both modules reuse the canonical guard without duplicating its regexes.
    core_src = (_REPO_ROOT / "ivn" / "occlusal_plane_symmetry_qc.py").read_text(encoding="utf-8")
    step_src = (
        _REPO_ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "logic" / "occlusal_plane_symmetry_step.py"
    ).read_text(encoding="utf-8")
    assert "import re" not in core_src and "import re" not in step_src
    assert "from ivn.phi_f06_guard import" in core_src
    assert "from ivn.phi_f06_guard import" in step_src


# =============================================================================
# 12. ReviewGraph Immutability & Governance Invariants
# =============================================================================


def test_13_review_graph_immutability_and_governance_flags() -> None:
    graph = ReviewGraph()
    graph.add(Artifact(id="cbct_input", kind="cbct", state="draft_ai"))
    graph.add(Artifact(id="waxup_plan", kind="prosthesis", state="draft_ai", depends_on=["cbct_input"]))
    snap_artifacts = {k: dataclasses.asdict(v) for k, v in graph.a.items()}
    snap_log = list(graph.log)

    frame = _default_lps_cranial_frame()
    thr = _standard_thresholds()
    lms, mid = _build_symmetric_arch(arch="maxilla", spee_depth_mm=1.5)
    qc = evaluate_occlusal_plane_symmetry_qc(
        lms, cranial_frame=frame, dental_midline=mid, thresholds=thr, case_id="OPS-GOV"
    )
    diag = occlusal_plane_symmetry_diagnostics([qc], case_tag="Hàm dưới: răng 46", review_graph=graph)

    assert {k: dataclasses.asdict(v) for k, v in graph.a.items()} == snap_artifacts
    assert list(graph.log) == snap_log
    assert diag["evidence_tier"] == "ESTIMATED"
    assert diag["review_mode"] == "draft_ai"
    assert diag["requires_doctor_confirmation"] is True
    assert diag["approval"] == "not_approved"
    assert diag["phi_free"] is True
    assert diag["not_for_clinical_use"] is True
    assert diag["review_graph_attached"] is True
    assert diag["review_graph_mutated"] is False
    assert set(OCCLUSAL_PLANE_SYMMETRY_FAILURE_REASONS) == OCCLUSAL_PLANE_SYMMETRY_FAILURE_REASON_SET
    assert len(OCCLUSAL_PLANE_SYMMETRY_FAILURE_REASONS) == 9

    # Invalid review_graph type rejected cleanly without side effects.
    with pytest.raises(OcclusalPlaneSymmetryStepError, match="MUST_BE_REVIEW_GRAPH_OR_NONE"):
        occlusal_plane_symmetry_diagnostics([qc], review_graph={"not": "a_graph"})


# =============================================================================
# 13. Real Anonymized BlueSky Demo Bundles Smoke (real_lower & real_upper)
# =============================================================================


@pytest.mark.parametrize("case_key", ["real_lower", "real_upper"])
def test_14_real_lower_and_real_upper_bundle_smoke_and_se3_invariance(case_key: str) -> None:
    from ImplantVNLib.logic.real_sample import get_real_bundle

    bundle = get_real_bundle(case_key)
    ios_mesh = bundle.meshes[0] if case_key == "real_lower" else max(bundle.meshes, key=lambda m: len(m.faces))
    verts = np.asarray(ios_mesh.vertices_lps, dtype=np.float64)
    assert verts.ndim == 2 and verts.shape[1] == 3 and len(verts) >= 1000

    # Build cranial LPS frame anchored at the real IOS arch centroid (CBCT_LPS: +X=L, -Y=A, +Z=S).
    x_mid = float(0.5 * (np.min(verts[:, 0]) + np.max(verts[:, 0])))
    y_mid = float(0.5 * (np.min(verts[:, 1]) + np.max(verts[:, 1])))
    z_mid = float(np.median(verts[:, 2]))
    frame = _default_lps_cranial_frame(origin=(x_mid, y_mid, z_mid))

    # Extract 4 anteroposterior occlusal-envelope landmarks per side directly from real CBCT_LPS mesh vertices.
    # In CBCT_LPS: smaller Y is more anterior (+A = -Y), X < x_mid is patient right, X > x_mid is patient left.
    if case_key == "real_lower":
        right_fdis = (41, 43, 44, 46)
        left_fdis = (31, 33, 34, 36)
        pick_occlusal = np.argmax  # mandibular occlusal cusps face superiorly (+Z)
        gin_z_offset = -8.0
    else:
        right_fdis = (11, 13, 14, 16)
        left_fdis = (21, 23, 24, 26)
        pick_occlusal = np.argmin  # maxillary occlusal cusps face inferiorly (-Z)
        gin_z_offset = 8.0

    y_edges = np.quantile(verts[:, 1], [0.05, 0.28, 0.52, 0.76, 0.95])
    landmarks: List[ArchLandmarkPointSpec] = []
    for side_name, fdi_seq, side_mask in (
        ("right", right_fdis, verts[:, 0] < x_mid),
        ("left", left_fdis, verts[:, 0] >= x_mid),
    ):
        for band_idx, fdi in enumerate(fdi_seq):
            y_lo = float(y_edges[band_idx])
            y_hi = float(y_edges[band_idx + 1])
            band = verts[side_mask & (verts[:, 1] >= y_lo) & (verts[:, 1] <= y_hi)]
            assert len(band) >= 10
            pt = band[int(pick_occlusal(band[:, 2]))]
            landmarks.append(
                ArchLandmarkPointSpec(
                    landmark_id=f"{case_key}_FDI_{fdi}",
                    side=side_name,
                    fdi_tooth=fdi,
                    cusp_point_lps=(float(pt[0]), float(pt[1]), float(pt[2])),
                )
            )

    ant_band = verts[verts[:, 1] <= float(y_edges[1])]
    inc_pt = ant_band[int(pick_occlusal(ant_band[:, 2]))]
    midline = DentalMidlineSpec(
        incisal_contact_lps=(float(inc_pt[0]), float(inc_pt[1]), float(inc_pt[2])),
        gingival_zenith_mid_lps=(float(inc_pt[0]), float(inc_pt[1]), float(inc_pt[2]) + gin_z_offset),
    )

    thr = _standard_thresholds()
    qc = evaluate_occlusal_plane_symmetry_qc(
        landmarks, cranial_frame=frame, dental_midline=midline, thresholds=thr, case_id=f"OPS-{case_key}"
    )
    assert qc.n_landmarks == 8 and qc.n_bilateral_pairs == 4
    assert qc.arch == ("mandible" if case_key == "real_lower" else "maxilla")
    assert qc.occlusal_cant_deg is not None and math.isfinite(qc.occlusal_cant_deg)
    assert qc.occlusal_pitch_deg is not None and math.isfinite(qc.occlusal_pitch_deg)
    assert qc.plane_residual_rms_mm is not None and math.isfinite(qc.plane_residual_rms_mm)
    assert qc.left_curve_of_spee_depth_mm is not None and math.isfinite(qc.left_curve_of_spee_depth_mm)
    assert qc.right_curve_of_spee_depth_mm is not None and math.isfinite(qc.right_curve_of_spee_depth_mm)
    assert qc.bilateral_symmetry_rms_mm is not None and math.isfinite(qc.bilateral_symmetry_rms_mm)
    assert qc.status in ("PASS", "FAIL")

    diag = occlusal_plane_symmetry_diagnostics([qc], case_tag=f"Hàm_{case_key}")
    assert diag["status"] == qc.status
    assert diag["evidence_tier"] == "ESTIMATED"
    assert diag["review_mode"] == "draft_ai"
    assert diag["requires_doctor_confirmation"] is True
    assert diag["phi_free"] is True
    json.dumps(diag, allow_nan=False, ensure_ascii=False)

    # SE(3) 1000 mm invariance on real patient arch geometry
    rot, trans = _random_se3(15014 if case_key == "real_lower" else 15015, t_norm=1000.0)
    lms_t, frame_t, mid_t = _transform_inputs_se3(landmarks, frame, midline, rot, trans)
    qc_t = evaluate_occlusal_plane_symmetry_qc(
        lms_t, cranial_frame=frame_t, dental_midline=mid_t, thresholds=thr, case_id=f"OPS-{case_key}"
    )
    assert qc_t.status == qc.status and qc_t.failure_reasons == qc.failure_reasons
    assert abs(qc_t.occlusal_cant_deg - qc.occlusal_cant_deg) < 1e-11  # type: ignore[operator]
    assert abs(qc_t.occlusal_pitch_deg - qc.occlusal_pitch_deg) < 1e-11  # type: ignore[operator]
    assert abs(qc_t.plane_residual_rms_mm - qc.plane_residual_rms_mm) < 1e-11  # type: ignore[operator]
    assert abs(qc_t.dental_midline_shift_mm - qc.dental_midline_shift_mm) < 1e-11
    assert abs(qc_t.dental_midline_cant_deg - qc.dental_midline_cant_deg) < 1e-11
    assert abs(qc_t.left_curve_of_spee_depth_mm - qc.left_curve_of_spee_depth_mm) < 1e-11  # type: ignore[operator]
    assert abs(qc_t.right_curve_of_spee_depth_mm - qc.right_curve_of_spee_depth_mm) < 1e-11  # type: ignore[operator]
    assert abs(qc_t.bilateral_symmetry_rms_mm - qc.bilateral_symmetry_rms_mm) < 1e-11  # type: ignore[operator]


# R2 independent audit reproductions
def _audit_run(points, mid, frame=None, **limits):
    qc = evaluate_occlusal_plane_symmetry_qc(
        points, cranial_frame=frame or _default_lps_cranial_frame(), dental_midline=mid,
        thresholds=_standard_thresholds(**limits), case_id="OPS",
    )
    qc.validate()
    diag = occlusal_plane_symmetry_diagnostics([qc])
    assert diag["status"] == qc.status
    assert diag["review_graph_attached"] is False
    assert diag["review_graph_mutated"] is False
    return qc


def _audit_profile(rows):
    points, mid = _build_symmetric_arch(spee_depth_mm=0.0)
    coords = [(sign * w, y, z) for w, y, z in rows for sign in (-1, 1)]
    return [dataclasses.replace(lm, cusp_point_lps=p) for lm, p in zip(points, coords)], mid


def test_15_review_graph_raw_storage_and_descriptor_rejection(monkeypatch):
    qc = _audit_run(*_build_symmetric_arch())

    def reject(g):
        with pytest.raises(OcclusalPlaneSymmetryStepError, match="review_graph"):
            occlusal_plane_symmetry_diagnostics([qc], review_graph=g)

    class Subgraph(ReviewGraph):
        pass

    class Spoof:
        @property
        def __class__(self):
            pytest.fail("executed __class__ getter")

    class EvilStr(str):
        __hash__ = str.__hash__

        def __eq__(self, other):
            pytest.fail("compared untrusted key")

    reject(Subgraph())
    reject(Spoof())
    graph = ReviewGraph()
    graph.__dict__ = {"a": {}, "log": []}
    reject(graph)
    for field, value in (("_log_entries", []), ("_log_entries", ReviewGraph().log),
                         ("_events", ()), ("extra", True)):
        graph = ReviewGraph()
        vars(graph)[field] = value
        reject(graph)
    for key in ("a", "cbct_input"):
        graph = ReviewGraph()
        graph.add(Artifact(id="cbct_input", kind="cbct"))
        # Rebuild the map so CPython's shared instance keys cannot compare
        # the hostile key during fixture setup.
        target = vars(graph) if key == "a" else graph.a
        forged = {EvilStr(k) if k == key else k: v for k, v in target.items()}
        if key == "a":
            graph.__dict__ = forged
        else:
            graph.a = forged
        reject(graph)

    graph = ReviewGraph()
    log = graph.log
    with monkeypatch.context() as patch:
        patch.delattr(ReviewGraph, "log")
        reject(graph)
    for cls, key in [(ReviewGraph, "log"), (type(log), "_owner"),
                     *((ReviewGraph, key) for key in vars(graph))]:
        with monkeypatch.context() as patch:
            patch.setattr(cls, key, property(lambda self: pytest.fail("executed descriptor")), raising=False)
            reject(graph)
    assert graph.log is log and log._owner is graph


@pytest.mark.parametrize("bad", ["sitehu", "sitehu_850", "Sitehu", "Sitehu_850", "d1bone",
                                 "R46d5bone", "jawhu", "Jawhu", "Jawhu_850", "cresthu",
                                 "jawhu_mean", "0x0002|0x0003", "(3006,0024)"])
@pytest.mark.parametrize("field", ["case_id", "landmark_id"])
def test_16_f06_persisted_identifiers_zero_echo(monkeypatch, bad, field):
    qc = _audit_run(*_build_symmetric_arch())
    target = qc if field == "case_id" else qc.landmarks[0]
    object.__setattr__(target, field, bad)
    with pytest.raises(OcclusalPlaneSymmetryError) as core_error:
        qc.validate()
    monkeypatch.setattr(OcclusalPlaneSymmetryQC, "validate", lambda self: None)
    with pytest.raises(OcclusalPlaneSymmetryStepError) as step_error:
        occlusal_plane_symmetry_diagnostics([qc])
    for error in (core_error, step_error):
        assert bad not in str(error.value)
        assert ("PHI" if bad in _DICOM_MARKERS else "F06") in str(error.value)


@pytest.mark.parametrize("rows", [
    [(2, -1, 0), (2, 0, 1), (2, 0, -1), (2, 1, 0)],  # scatter diag(32, 4, 4)
    [(0, -1, 0), (0, 0, 1), (0, 1, 0)],  # normal along L
    [(2, 0, 0), (3, 0, 1), (4, 0, 0)],  # normal along A
])
def test_17_undefined_plane_never_reports_zero_angles(rows):
    points, mid = _audit_profile(rows)
    frame = _default_lps_cranial_frame()
    for seed in (None, 0, 4):
        args = (points, frame, mid)
        if seed is not None:
            args = _transform_inputs_se3(*args, *_random_se3(seed, 1000.0))
        qc = _audit_run(args[0], args[2], args[1], max_cant=90, max_pitch=90, min_spee=-3)
        assert qc.status == "FAIL"
        assert qc.occlusal_plane_normal_lps is None and qc.plane_residual_rms_mm is None
        assert qc.occlusal_pitch_deg is None and qc.signed_occlusal_pitch_deg is None
        assert qc.occlusal_cant_deg is None and qc.signed_occlusal_cant_deg is None


def test_18_bilateral_spee_requires_distinct_interior_support():
    points, mid = _build_symmetric_arch(spee_depth_mm=0.0)
    duplicate, _ = _audit_profile([(4, -20, 0), (4, -20, 0), (22, 0, 0)])
    for arch, minimum in ((points[:4], 1), (duplicate, 0)):
        qc = _audit_run(arch, mid, min_spee=minimum)
        assert qc.status == "FAIL" and qc.occlusal_cant_deg == 0
        assert qc.left_curve_of_spee_depth_mm is None and qc.right_curve_of_spee_depth_mm is None
    for idx in (0, 1):
        # Duplicate an interior cusp under another FDI, keeping valid endpoints.
        arch = points.copy()
        arch[idx + 4] = dataclasses.replace(arch[idx + 4], cusp_point_lps=arch[idx + 2].cusp_point_lps)
        qc = _audit_run(arch, mid, max_sym=100)
        assert qc.failure_reasons == ("INSUFFICIENT_ARCH_LANDMARKS",)
        assert (qc.right_curve_of_spee_depth_mm, qc.left_curve_of_spee_depth_mm)[idx] is None
    # One physical cusp cannot support the corresponding FDI on both sides.
    points[0] = dataclasses.replace(points[0], cusp_point_lps=points[1].cusp_point_lps)
    qc = _audit_run(points, mid, max_sym=100)
    assert qc.failure_reasons == ("INSUFFICIENT_ARCH_LANDMARKS",)
    assert qc.left_curve_of_spee_depth_mm is None and qc.right_curve_of_spee_depth_mm is None


@pytest.mark.parametrize("rows", [
    [(5, -10, 0), (10, -5, 1), (15, 0, -1), (20, 5, 1), (25, 10, 0)],
    [(5, -10, 0), (10, -10, 1), (15, 0, 0), (20, 5, 0), (25, 10, 0)],
    [(5, -10, 0), (10, -5, 0), (15, 0, 0), (20, 10, 1), (25, 10, 0)],
])
def test_19_spee_ties_do_not_flip_under_rigid_motion(rows):
    points, mid = _audit_profile(rows)
    frame = _default_lps_cranial_frame()
    ref = _audit_run(points, mid)
    assert ref.status == "FAIL" and "INSUFFICIENT_ARCH_LANDMARKS" in ref.failure_reasons
    for distance in (1000, 3000, 5000):
        for seed in range(8):
            moved, basis, line = _transform_inputs_se3(points[::-1], frame, mid, *_random_se3(seed, distance))
            qc = _audit_run(moved, line, basis)
            assert qc.status == ref.status and qc.failure_reasons == ref.failure_reasons
            assert qc.left_curve_of_spee_depth_mm is ref.left_curve_of_spee_depth_mm is None
            assert qc.right_curve_of_spee_depth_mm is ref.right_curve_of_spee_depth_mm is None


def test_20_tooth_cannot_hide_as_midline(monkeypatch):
    points, mid = _build_symmetric_arch(spee_depth_mm=0.0)
    points[-1] = dataclasses.replace(points[-1], cusp_point_lps=(8, 20, 0))
    qc = _audit_run(points, mid)
    assert qc.status == "FAIL" and qc.n_bilateral_pairs == 5
    assert qc.bilateral_symmetry_rms_mm == pytest.approx(20 / math.sqrt(5))
    with pytest.raises(OcclusalPlaneSymmetryError):
        dataclasses.replace(points[-1], side="midline")
    object.__setattr__(qc.landmarks[-1], "side", "midline")
    monkeypatch.setattr(OcclusalPlaneSymmetryQC, "validate", lambda self: None)
    with pytest.raises(OcclusalPlaneSymmetryStepError, match="SIDE"):
        occlusal_plane_symmetry_diagnostics([qc])


@pytest.mark.parametrize("arch,z", [("maxilla", -10.0), ("mandible", 10.0)])
def test_21_zenith_direction_must_match_arch(monkeypatch, arch, z):
    points, mid = _build_symmetric_arch(arch=arch)
    reversed_mid = dataclasses.replace(mid, gingival_zenith_mid_lps=(0, -20, z))
    with pytest.raises(OcclusalPlaneSymmetryError, match="INCONSISTENT_ZENITH_DIRECTION"):
        _audit_run(points, reversed_mid)
    qc = _audit_run(points, mid)
    object.__setattr__(qc, "dental_midline", reversed_mid)
    monkeypatch.setattr(OcclusalPlaneSymmetryQC, "validate", lambda self: None)
    with pytest.raises(OcclusalPlaneSymmetryStepError, match="INCONSISTENT_ZENITH_DIRECTION"):
        occlusal_plane_symmetry_diagnostics([qc])


def test_22_spee_limits_are_caller_defined_and_finite():
    qc = _audit_run(*_build_symmetric_arch(), min_spee=-21, max_spee=21)
    assert qc.status == "PASS"
    for invalid in (math.nan, math.inf, -math.inf):
        with pytest.raises(OcclusalPlaneSymmetryError):
            _standard_thresholds(min_spee=invalid)
        with pytest.raises(OcclusalPlaneSymmetryError):
            _standard_thresholds(max_spee=invalid)


# R3 independent audit reproductions
def _reject_graph(qc, graph):
    with pytest.raises(OcclusalPlaneSymmetryStepError, match=r"^review_graph[.:]") as error:
        occlusal_plane_symmetry_diagnostics([qc], review_graph=graph)
    assert "poison" not in str(error.value)


def test_23_review_graph_pins_complete_class_namespaces(monkeypatch):
    class NonDescriptor:
        def __call__(self, *args):
            pytest.fail("called replacement method")

    qc = _audit_run(*_build_symmetric_arch())
    graph = ReviewGraph()
    graph.add(Artifact("arch", "mesh"))
    for cls, attr in ((_AuditLogList, "__delitem__"), (ReviewGraph, "add"),
                      (Artifact, "__post_init__")):
        with monkeypatch.context() as patch:
            patch.delattr(cls, attr)
            _reject_graph(qc, graph)
    for cls, attr in ((_AuditLogList, "__iter__"), (_AuditLogList, "__len__"),
                      (_AuditLogList, "__delitem__"), (_AuditLogList, "extra"),
                      (ReviewGraph, "extra"), (ReviewGraph, "add"), (Artifact, "id")):
        for value in (None, NonDescriptor()):
            with monkeypatch.context() as patch:
                patch.setattr(cls, attr, value, raising=False)
                _reject_graph(qc, graph)
    assert occlusal_plane_symmetry_diagnostics([qc], review_graph=graph)["review_graph_attached"]


@pytest.mark.parametrize("corrupt", [
    pytest.param(lambda g: setattr(g.log, "extra", "poison"), id="log-extra"),
    pytest.param(lambda g: setattr(g.log, "_owner", ReviewGraph()), id="log-owner"),
    pytest.param(lambda g: setattr(g, "_graph_nonce", ""), id="nonce-empty"),
    pytest.param(lambda g: setattr(g, "_graph_nonce", "poison"), id="nonce-text"),
    pytest.param(lambda g: setattr(g, "_graph_nonce", "a" * 31), id="nonce-short"),
    pytest.param(lambda g: setattr(g, "_graph_nonce", "A" * 32), id="nonce-uppercase"),
    pytest.param(lambda g: setattr(g, "_graph_nonce", "g" * 32), id="nonce-nonhex"),
    pytest.param(lambda g: g.log.append({}), id="log-longer"),
    pytest.param(lambda g: g._events.append({}), id="events-longer"),
    pytest.param(lambda g: g.log.__setitem__(0, "poison"), id="log-type"),
    pytest.param(lambda g: g._events.__setitem__(0, "poison"), id="event-type"),
    pytest.param(lambda g: g.log[0].update(note="poison"), id="log-event-parity"),
    pytest.param(lambda g: g._retired_decision_seals.add(123), id="seal"),
    pytest.param(lambda g: g._version_bump_ns.update({123: 1}), id="bump-key"),
    pytest.param(lambda g: g._version_bump_ns.update(arch=True), id="bump-bool"),
    pytest.param(lambda g: g._version_bump_ns.update(arch=-1), id="bump-negative"),
    pytest.param(lambda g: g._artifact_specs.update({123: "poison"}), id="spec-key"),
    pytest.param(lambda g: g._artifact_specs.update(arch="poison"), id="spec-type"),
    pytest.param(lambda g: g._artifact_specs.update(arch=("mesh", (123,))), id="spec-dependency"),
    pytest.param(lambda g: g._artifact_specs.update(arch=("poison", ())), id="spec-kind"),
    pytest.param(lambda g: g._chain_bindings.update({"poison": "poison"}), id="chain-key"),
    pytest.param(lambda g: g._chain_bindings.update({(("arch", True),): {}}), id="chain-version"),
    pytest.param(lambda g: g._chain_bindings.update({(("arch", 1),): "poison"}), id="chain-record"),
    pytest.param(lambda g: g.a.update(arch=Artifact("poison", "mesh")), id="artifact-id"),
])
def test_24_review_graph_invalid_contents_never_attach(corrupt):
    qc = _audit_run(*_build_symmetric_arch())
    graph = ReviewGraph()
    graph.add(Artifact("arch", "mesh"))
    corrupt(graph)
    _reject_graph(qc, graph)


def test_25_review_graph_never_compares_untrusted_keys_or_values():
    class Key(str):
        __hash__ = str.__hash__

        def __eq__(self, other):
            pytest.fail("compared untrusted value")

        __ne__ = __eq__

    qc = _audit_run(*_build_symmetric_arch())
    for corrupt in (
        lambda g: setattr(g.log, "__dict__", {Key("_owner"): g}),
        lambda g: setattr(g.a["arch"], "id", Key("arch")),
        lambda g: setattr(g, "_artifact_specs", {Key("arch"): ("mesh", ())}),
        lambda g: g._version_bump_ns.update({Key("arch"): 1}),
        lambda g: g._chain_bindings.update({((Key("arch"), 1),): {}}),
        lambda g: g._chain_bindings.update({(("arch", 1),): {Key("seals"): set()}}),
        lambda g: g._events[0].update({Key("extra"): "poison"}),
        lambda g: g.log[0].update(note=Key("create")),
    ):
        graph = ReviewGraph()
        graph.add(Artifact("arch", "mesh"))
        corrupt(graph)
        _reject_graph(qc, graph)


def test_26_review_graph_accepts_genuine_version_binding_and_escaped_note():
    qc = _audit_run(*_build_symmetric_arch())
    graph = ReviewGraph()
    graph.add(Artifact("arch", "mesh"))
    graph.new_version("arch", by="system", state="draft_ai")
    graph.transition("arch", "under_review", by="reviewer", note="create")
    assert graph.bind_chain_decision(
        "arch", decision_kinds=frozenset({"mesh"}), payload_digest="digest",
        approved_scope=None, decision_seal="seal", decided_ns=1, mode="clinician",
    )
    diag = occlusal_plane_symmetry_diagnostics([qc], review_graph=graph)
    assert diag["review_graph_attached"] and not diag["review_graph_mutated"]
    assert graph.log[-1]["note"] == "clinician_note: create"
    assert graph._events[-1]["note"] == "create"


def test_27_identifier_patterns_are_bound_at_import(monkeypatch):
    qc = _audit_run(*_build_symmetric_arch())
    monkeypatch.setattr(ops_mod, "_DICOM_TAG", None)
    monkeypatch.setattr(ops_mod, "_GLUED_F06", None)
    for marker in ("0x0002|0x0003", "jawhu_mean", "d3bone"):
        with pytest.raises(OcclusalPlaneSymmetryError) as ingress:
            dataclasses.replace(qc.landmarks[0], landmark_id=marker)
        with pytest.raises(OcclusalPlaneSymmetryStepError) as export:
            occlusal_plane_symmetry_diagnostics([qc], case_tag=marker)
        assert marker not in str(ingress.value) and marker not in str(export.value)


@pytest.mark.parametrize("tilt", [0.0, 0.5e-9, -0.5e-9, 2e-9, -2e-9])
def test_28_diagonal_vertical_plane_requires_resolved_superior_direction(tilt):
    # L + A + tilt*S = 0 on every cusp. Both projected normals are nonzero,
    # but a vertical plane supplies no sign for either projected angle.
    points, mid = _build_symmetric_arch()
    diagonal = []
    for lm in points:
        x, _, z = lm.cusp_point_lps
        diagonal.append(dataclasses.replace(lm, cusp_point_lps=(x, x + tilt * z, z)))
    frame = _default_lps_cranial_frame()
    for seed in (None, 0, 1, 4):
        args = (diagonal, frame, mid)
        if seed is not None:
            args = _transform_inputs_se3(*args, *_random_se3(seed))
        qc = _audit_run(args[0], args[2], args[1], max_cant=90, max_pitch=90,
                        max_sym=100, min_spee=-5, max_spee=5)
        if abs(tilt) / math.sqrt(2 + tilt * tilt) <= 1e-9:
            assert qc.status == "FAIL" and qc.failure_reasons == ("INSUFFICIENT_ARCH_LANDMARKS",)
            assert qc.occlusal_plane_normal_lps is qc.plane_residual_rms_mm is None
            assert qc.occlusal_cant_deg is qc.signed_occlusal_cant_deg is None
            assert qc.occlusal_pitch_deg is qc.signed_occlusal_pitch_deg is None
        else:
            expected = math.copysign(math.degrees(math.atan2(1.0, abs(tilt))), tilt)
            assert qc.status == "PASS"
            assert qc.signed_occlusal_cant_deg == pytest.approx(expected, abs=1e-10)
            assert qc.signed_occlusal_pitch_deg == pytest.approx(expected, abs=1e-10)


# R4 independent audit reproductions (AUDIT_V2150R2 P1-1 & P2-1)
def test_29_review_graph_deepcopy_preserves_pinned_class_layouts(monkeypatch):
    qc = _audit_run(*_build_symmetric_arch())
    graph = ReviewGraph()
    graph.add(Artifact("cbct_input", "cbct"))
    graph.add(Artifact("arch", "mesh", depends_on=["cbct_input"]))
    graph.new_version("arch", by="system", state="draft_ai")
    graph.transition("arch", "under_review", by="reviewer", note="create")
    assert graph.bind_chain_decision(
        "arch", decision_kinds=frozenset({"mesh"}), payload_digest="digest",
        approved_scope=None, decision_seal="seal", decided_ns=1, mode="clinician",
    )
    snap_artifacts = {k: dataclasses.asdict(v) for k, v in graph.a.items()}
    snap_log = list(graph.log)

    clone_1 = copy.deepcopy(graph)
    clone_2 = copy.deepcopy(graph)
    fresh = ReviewGraph()

    for candidate in (graph, clone_1, clone_2, fresh):
        diag = occlusal_plane_symmetry_diagnostics([qc], review_graph=candidate)
        assert diag["status"] == "PASS" and diag["passed"] is True
        assert diag["review_graph_attached"] is True
        assert diag["review_graph_mutated"] is False

    assert {k: dataclasses.asdict(v) for k, v in graph.a.items()} == snap_artifacts
    assert list(graph.log) == snap_log
    assert {k: dataclasses.asdict(v) for k, v in clone_1.a.items()} == snap_artifacts
    assert list(clone_1.log) == snap_log

    with monkeypatch.context() as patch:
        patch.setattr(Artifact, "__slotnames__", ["poison"])
        _reject_graph(qc, graph)
    with monkeypatch.context() as patch:
        patch.delattr(Artifact, "__slotnames__")
        _reject_graph(qc, graph)


def test_30_titlecase_glued_hu_zero_echo_and_clean_controls(monkeypatch):
    frame = _default_lps_cranial_frame()
    thr = _standard_thresholds()
    lms, mid = _build_symmetric_arch(arch="maxilla", spee_depth_mm=1.5)
    qc_clean = evaluate_occlusal_plane_symmetry_qc(
        lms, cranial_frame=frame, dental_midline=mid, thresholds=thr, case_id="OPS-CLEAN"
    )

    with monkeypatch.context() as patch:
        patch.setattr(ops_mod, "_GLUED_F06", None)
        for bad in ("Sitehu", "Sitehu_850", "Jawhu", "Jawhu_850"):
            with pytest.raises(OcclusalPlaneSymmetryError) as e_lm:
                ArchLandmarkPointSpec(bad, "right", 11, _las_to_lps(-4.0, 20.0, 0.0))
            with pytest.raises(OcclusalPlaneSymmetryError) as e_cid:
                evaluate_occlusal_plane_symmetry_qc(
                    lms, cranial_frame=frame, dental_midline=mid, thresholds=thr, case_id=bad
                )
            with pytest.raises(OcclusalPlaneSymmetryStepError) as e_tag:
                occlusal_plane_symmetry_diagnostics([qc_clean], case_tag=bad)
            for err in (e_lm, e_cid, e_tag):
                assert bad not in str(err.value)
                assert "F06" in str(err.value)

    for clean in (
        "khu_1", "thu_2", "phu_1", "nhu_1", "chu_vi_1", "thu_nghiem_1",
        "Răng_16_đỉnh_múi", "ARCH-U1", "exam_123",
    ):
        lms_ctrl = [dataclasses.replace(lms[0], landmark_id=clean), *lms[1:]]
        qc = evaluate_occlusal_plane_symmetry_qc(
            lms_ctrl, cranial_frame=frame, dental_midline=mid, thresholds=thr, case_id=clean
        )
        assert qc.status == "PASS"
        diag = occlusal_plane_symmetry_diagnostics([qc], case_tag=clean)
        assert diag["status"] == "PASS" and diag["case_tag"] == clean

    for exempt in ("Khu_1", "Thu_2", "Phu_1", "Nhu_1", "Chu_vi_1", "Archu"):
        assert ops_mod._GLUED_F06.search(exempt) is None
