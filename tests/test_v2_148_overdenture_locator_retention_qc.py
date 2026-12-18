"""V2-148 (BSP-M7-13) — Implant-Supported Overdenture Locator / Stud Attachment
Divergent-Matrix Wear, Insertion-Path Tolerance & Prosthetic Housing-Space QC Tests.

Covers:
1. Analytical 2-implant mandibular & 4-implant maxillary overdenture PASS (including
   ``locator_stud``, ``equator_stud``, ``ball_o_ring``, and exact right-handed arch basis).
2. Exact 2-point & 3-point minimax spherical-cap common insertion path on ``S^2`` +
   explicit ``preferred_insertion_axis_lps`` evaluation via cancellation-free ``atan2``.
3. Divergent attachments (``25 deg > 20 deg`` individual & ``45 deg > 40 deg`` pairwise) FAIL,
   plus anti-parallel / beyond-hemisphere fail-closed rejection.
4. Narrow & too-wide inter-attachment chord span FAIL (``INTER_ATTACHMENT_SPAN_OUT_OF_RANGE``).
5. Skewed bilateral hinge-line asymmetry (``22 deg``) & coincident horizontal centroids FAIL
   (``HINGE_LINE_ASYMMETRY_EXCEEDED``).
6. Uneven platform height step FAIL (``PLATFORM_HEIGHT_STEP_EXCEEDED``).
7. Insufficient vertical restorative space (including negative protrusion) FAIL
   (``INSUFFICIENT_HOUSING_VERTICAL_SPACE``).
8. Thin buccal-lingual flange acrylic wall (including negative perforation) FAIL
   (``HOUSING_FLANGE_WALL_TOO_THIN``).
9. Unilateral missing side (``MISSING_BILATERAL_RETENTION``), empty/insufficient count
   (``INSUFFICIENT_ATTACHMENTS``), and valid 1-implant midline protocol.
10. ``16x SE(3) 1000 mm`` invariance (``< 1e-11``), scale-aware ULP boundary consistency
    (``1e-9 * max(1.0, abs(thr))``), and exact ``24x`` permutation invariance.
11. ``1e200`` & ``1e-320`` norm safety, NFC/NFD/NFKC duplicate ID rejection, and
    strict numeric/container hardening.
12. Tamper-proof & monkeypatch-proof validation (forged ``PASS``, ``dataclasses.replace``,
    ``EvilStr``, subclass & class-level ``@property``, monkeypatched ``validate`` /
    ``ivn.phi_f06_guard`` / ``json.dumps``).
13. Zero-echo PHI / DICOM PS3.15 / F06 / homoglyph rejection + clean Vietnamese allowlist
    (including ``"Hàm dưới: răng 46"``).
14. ``ReviewGraph`` 100% immutability, chairside safety flags, zero duplicated regexes,
    and ``real_lower``/``real_upper`` smoke via ``ImplantVNLib.logic.real_sample.get_real_bundle``.
"""
from __future__ import annotations

from collections import UserList, deque
from copy import deepcopy
from dataclasses import replace as dc_replace
from itertools import permutations
import json
import math
from pathlib import Path
import sys
from typing import Any, List, Tuple
import unicodedata

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SLICER_LIB_PARENT = _REPO_ROOT / "slicer" / "ImplantVN"
if str(_SLICER_LIB_PARENT) not in sys.path:
    sys.path.insert(0, str(_SLICER_LIB_PARENT))

import ivn.overdenture_locator_qc as ovd_mod
import ivn.phi_f06_guard as guard_mod
from ivn.overdenture_locator_qc import (
    LocatorAttachmentMeasurement,
    LocatorAttachmentSpec,
    OVERDENTURE_LOCATOR_FAILURE_REASONS,
    OverdentureArchFrameSpec,
    OverdentureLocatorError,
    OverdentureLocatorQC,
    OverdentureLocatorThresholds,
    evaluate_overdenture_locator_qc,
)
from ivn.review import Artifact, ReviewError, ReviewGraph

try:
    from ImplantVNLib.logic.overdenture_locator_step import (
        OverdentureLocatorStepError,
        overdenture_locator_diagnostics,
    )
except ModuleNotFoundError as _exc:
    if _exc.name != "pydicom":
        raise
    import importlib.util as _ilu

    _step_path = _SLICER_LIB_PARENT / "ImplantVNLib" / "logic" / "overdenture_locator_step.py"
    _step_spec = _ilu.spec_from_file_location("overdenture_locator_step_standalone", _step_path)
    assert _step_spec is not None and _step_spec.loader is not None
    _step_mod = _ilu.module_from_spec(_step_spec)
    _step_spec.loader.exec_module(_step_mod)
    OverdentureLocatorStepError = _step_mod.OverdentureLocatorStepError
    overdenture_locator_diagnostics = _step_mod.overdenture_locator_diagnostics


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


def _apply_se3_pt(
    rot: np.ndarray, trans: np.ndarray, pt: Tuple[float, float, float]
) -> Tuple[float, float, float]:
    out = rot @ np.asarray(pt, dtype=np.float64) + trans
    return (float(out[0]), float(out[1]), float(out[2]))


def _apply_se3_vec(
    rot: np.ndarray, vec: Tuple[float, float, float]
) -> Tuple[float, float, float]:
    out = rot @ np.asarray(vec, dtype=np.float64)
    return (float(out[0]), float(out[1]), float(out[2]))


def _tilt_z_in_xz(deg: float, *, sign_z: float = 1.0) -> Tuple[float, float, float]:
    rad = math.radians(deg)
    return (math.sin(rad), 0.0, sign_z * math.cos(rad))


def _tilt_cone(theta_deg: float, phi_deg: float, *, sign_z: float = 1.0) -> Tuple[float, float, float]:
    th = math.radians(theta_deg)
    ph = math.radians(phi_deg)
    return (
        math.sin(th) * math.cos(ph),
        math.sin(th) * math.sin(ph),
        sign_z * math.cos(th),
    )


def _mand_frame(**overrides: Any) -> OverdentureArchFrameSpec:
    # CBCT_LPS mandible: +X=Left, -Y=Anterior, +Z=Superior(Occlusal) -> e_ant=(0,-1,0), e_lat=(1,0,0), e_occ=(0,0,1)
    kw: dict[str, Any] = {
        "origin_lps": (0.0, 0.0, 0.0),
        "anterior_dir_lps": (0.0, -1.0, 0.0),
        "occlusal_normal_lps": (0.0, 0.0, 1.0),
        "opposing_occlusal_plane_offset_mm": 10.0,
        # Wave20 P1-2: widened 4.5 -> 5.6 mm so the tilted (5-19 deg) PASS fixtures keep a physical
        # >= 1.5 mm wall under the tilt-aware worst-case housing reach (legacy 4.5 relied on the
        # vertical-stack bug that ignored stack * sin(tilt)).
        "available_flange_half_width_mm": 5.6,
    }
    kw.update(overrides)
    return OverdentureArchFrameSpec(**kw)


def _max_frame(**overrides: Any) -> OverdentureArchFrameSpec:
    # CBCT_LPS maxilla: -Y=Anterior, -Z=Inferior(Occlusal) -> e_lat = e_occ x e_ant = (-1, 0, 0)
    kw: dict[str, Any] = {
        "origin_lps": (0.0, 0.0, 20.0),
        "anterior_dir_lps": (0.0, -1.0, 0.0),
        "occlusal_normal_lps": (0.0, 0.0, -1.0),
        "opposing_occlusal_plane_offset_mm": 12.0,
        # Wave20 P1-2: widened 5.0 -> 5.5 mm for the tilt-aware 8 deg housing reach (>= 2.0 mm wall).
        "available_flange_half_width_mm": 5.5,
    }
    kw.update(overrides)
    return OverdentureArchFrameSpec(**kw)


def _base_thresholds(**overrides: Any) -> OverdentureLocatorThresholds:
    kw: dict[str, Any] = {
        "min_attachment_count": 2,
        "max_individual_divergence_deg": 20.0,
        "max_pairwise_divergence_deg": 40.0,
        "min_inter_attachment_span_mm": 12.0,
        "max_inter_attachment_span_mm": 35.0,
        "max_hinge_line_tilt_deg": 10.0,
        "max_platform_height_step_mm": 2.0,
        "min_acrylic_overhead_clearance_mm": 2.5,
        "min_housing_flange_wall_mm": 1.5,
    }
    kw.update(overrides)
    return OverdentureLocatorThresholds(**kw)


def _mand2_pass_attachments() -> List[LocatorAttachmentSpec]:
    # 2-implant mandibular canines (FDI 33 left, FDI 43 right), 22 mm symmetric span, +-5 deg tilt
    return [
        LocatorAttachmentSpec(
            site_id="LOC_33",
            platform_lps=(11.0, -10.0, 0.0),
            axis_apical_to_coronal_lps=_tilt_z_in_xz(5.0),
            side="left",
            cuff_height_mm=2.0,
            housing_height_mm=3.0,
            housing_outer_radius_mm=2.7,
            attachment_kind="locator_stud",
        ),
        LocatorAttachmentSpec(
            site_id="LOC_43",
            platform_lps=(-11.0, -10.0, 0.0),
            axis_apical_to_coronal_lps=_tilt_z_in_xz(-5.0),
            side="right",
            cuff_height_mm=2.0,
            housing_height_mm=3.0,
            housing_outer_radius_mm=2.7,
            attachment_kind="locator_stud",
        ),
    ]


def _max4_pass_attachments() -> List[LocatorAttachmentSpec]:
    # 4-implant maxillary unsplinted overdenture (FDI 15, 13 right; 23, 25 left)
    # Maxilla occlusal is -Z; axes point apical (+Z) -> coronal (-Z) tilted 8 deg radially.
    return [
        LocatorAttachmentSpec(
            site_id="EQ_15",
            platform_lps=(-20.0, 2.0, 20.0),
            axis_apical_to_coronal_lps=_tilt_cone(8.0, 180.0, sign_z=-1.0),
            side="right",
            cuff_height_mm=2.5,
            housing_height_mm=2.8,
            housing_outer_radius_mm=2.5,
            attachment_kind="equator_stud",
        ),
        LocatorAttachmentSpec(
            site_id="EQ_13",
            platform_lps=(-10.0, -12.0, 19.5),
            axis_apical_to_coronal_lps=_tilt_cone(8.0, 240.0, sign_z=-1.0),
            side="right",
            cuff_height_mm=2.0,
            housing_height_mm=2.8,
            housing_outer_radius_mm=2.5,
            attachment_kind="equator_stud",
        ),
        LocatorAttachmentSpec(
            site_id="BALL_23",
            platform_lps=(10.0, -12.0, 19.5),
            axis_apical_to_coronal_lps=_tilt_cone(8.0, 300.0, sign_z=-1.0),
            side="left",
            cuff_height_mm=2.0,
            housing_height_mm=3.2,
            housing_outer_radius_mm=2.6,
            attachment_kind="ball_o_ring",
        ),
        LocatorAttachmentSpec(
            site_id="BALL_25",
            platform_lps=(20.0, 2.0, 20.0),
            axis_apical_to_coronal_lps=_tilt_cone(8.0, 0.0, sign_z=-1.0),
            side="left",
            cuff_height_mm=2.5,
            housing_height_mm=3.2,
            housing_outer_radius_mm=2.6,
            attachment_kind="ball_o_ring",
        ),
    ]


# =============================================================================
# 1. Analytical 2-Implant Mandibular & 4-Implant Maxillary PASS + Exact Basis
# =============================================================================


def test_01_analytic_2_implant_mandibular_and_4_implant_maxillary_pass() -> None:
    frame_m = _mand_frame()
    e_ant, e_lat, e_occ = frame_m.orthonormal_basis()
    basis_mat = np.column_stack([e_ant, e_lat, e_occ])
    assert np.allclose(basis_mat.T @ basis_mat, np.eye(3), atol=1e-15)
    assert np.linalg.det(basis_mat) == pytest.approx(1.0, abs=1e-15)
    assert e_ant == (0.0, -1.0, 0.0)
    assert e_lat == (1.0, 0.0, 0.0)
    assert e_occ == (0.0, 0.0, 1.0)

    qc_m = evaluate_overdenture_locator_qc(
        _mand2_pass_attachments(),
        arch_frame=frame_m,
        thresholds=_base_thresholds(),
    )
    assert qc_m.case_id == "OVD-MAND-2"
    assert qc_m.status == "PASS" and qc_m.passed is True and qc_m.failure_reasons == ()
    assert qc_m.n_attachments == 2 and qc_m.n_pairs == 1
    assert qc_m.has_bilateral_retention is True
    assert qc_m.insertion_path_mode == "minimax_spherical_cap"
    assert qc_m.common_insertion_axis_lps is not None
    assert np.allclose(qc_m.common_insertion_axis_lps, (0.0, 0.0, 1.0), atol=1e-14)
    assert qc_m.max_individual_divergence_deg == pytest.approx(5.0, abs=1e-13)
    assert qc_m.max_pairwise_divergence_deg == pytest.approx(10.0, abs=1e-13)
    assert qc_m.min_pairwise_span_mm == pytest.approx(22.0, abs=1e-13)
    assert qc_m.max_pairwise_span_mm == pytest.approx(22.0, abs=1e-13)
    assert qc_m.hinge_line_tilt_deg == pytest.approx(0.0, abs=1e-14)
    assert qc_m.platform_height_step_mm == pytest.approx(0.0, abs=1e-14)
    # Wave20 P1-2 tilt-aware rim: 10.0 - (0.0 + 5.0 * cos(5) + 2.7 * sin(5)) mm
    t5 = math.radians(5.0)
    assert qc_m.min_acrylic_overhead_clearance_mm == pytest.approx(
        10.0 - (5.0 * math.cos(t5) + 2.7 * math.sin(t5)), abs=1e-13
    )
    # Worst-case horizontal reach: 5.6 - (5.0 * sin(5) + 2.7 * cos(5)) mm
    assert qc_m.min_housing_flange_wall_mm == pytest.approx(5.6 - (5.0 * math.sin(t5) + 2.7 * math.cos(t5)), abs=1e-13)

    # 4-implant maxillary unsplinted overdenture PASS
    frame_u = _max_frame()
    eu_ant, eu_lat, eu_occ = frame_u.orthonormal_basis()
    assert np.linalg.det(np.column_stack([eu_ant, eu_lat, eu_occ])) == pytest.approx(1.0, abs=1e-15)

    th_u = _base_thresholds(
        min_attachment_count=4,
        max_individual_divergence_deg=15.0,
        max_pairwise_divergence_deg=30.0,
        min_inter_attachment_span_mm=10.0,
        max_inter_attachment_span_mm=45.0,
        max_hinge_line_tilt_deg=5.0,
        max_platform_height_step_mm=1.0,
        min_acrylic_overhead_clearance_mm=3.0,
        min_housing_flange_wall_mm=2.0,
    )
    qc_u = evaluate_overdenture_locator_qc(
        _max4_pass_attachments(),
        arch_frame=frame_u,
        thresholds=th_u,
        case_id="OVD-MAX-4",
    )
    assert qc_u.status == "PASS" and qc_u.passed is True and qc_u.failure_reasons == ()
    assert qc_u.n_attachments == 4 and qc_u.n_pairs == 6
    assert qc_u.has_bilateral_retention is True
    # Pair (180 deg, 0 deg) at 8 deg tilt -> exact minimax axis (0, 0, -1), individual = 8 deg, pairwise = 16 deg
    assert qc_u.common_insertion_axis_lps is not None
    assert np.allclose(qc_u.common_insertion_axis_lps, (0.0, 0.0, -1.0), atol=1e-13)
    assert qc_u.max_individual_divergence_deg == pytest.approx(8.0, abs=1e-12)
    assert qc_u.max_pairwise_divergence_deg == pytest.approx(16.0, abs=1e-12)
    # Min span = dist((-20,2,20), (-10,-12,19.5)) = hypot(10, 14, 0.5)
    assert qc_u.min_pairwise_span_mm == pytest.approx(math.hypot(10.0, 14.0, 0.5), abs=1e-12)
    # Max span = dist((-20,2,20), (20,2,20)) = 40.0 mm
    assert qc_u.max_pairwise_span_mm == pytest.approx(40.0, abs=1e-12)
    assert qc_u.hinge_line_tilt_deg == pytest.approx(0.0, abs=1e-13)
    # Platform heights along e_occ=(0,0,-1) relative to z=20: 0.0 and +0.5 -> step = 0.5 mm
    assert qc_u.platform_height_step_mm == pytest.approx(0.5, abs=1e-13)
    # Wave20 P1-2 tilt-aware rim (8 deg): BALL_23 h=+0.5, stack=5.2, r=2.6 / BALL_25 h=0.0, stack=5.7, r=2.6
    t8 = math.radians(8.0)
    exp_over = min(
        12.0 - (h + st * math.cos(t8) + rr * math.sin(t8))
        for h, st, rr in ((0.0, 5.3, 2.5), (0.0, 4.8, 2.5), (0.5, 5.2, 2.6), (0.0, 5.7, 2.6))
    )
    assert qc_u.min_acrylic_overhead_clearance_mm == pytest.approx(exp_over, abs=1e-12)
    # Worst-case flange wall = 5.5 - (5.7 * sin(8) + 2.6 * cos(8)) mm (BALL_25)
    assert qc_u.min_housing_flange_wall_mm == pytest.approx(5.5 - (5.7 * math.sin(t8) + 2.6 * math.cos(t8)), abs=1e-12)


# =============================================================================
# 2. Exact 3-Point Spherical-Cap Minimax Solver & Preferred Axis Divergence FAIL
# =============================================================================


def test_02_exact_3point_spherical_cap_minimax_and_divergent_attachment_fail() -> None:
    # (a) 3 equilateral axes on a 15 deg cone around (0, 0, 1) -> unique 3-point circumcenter (0, 0, 1)
    th_cone = _base_thresholds(
        min_attachment_count=3,
        max_individual_divergence_deg=20.0,
        max_pairwise_divergence_deg=30.0,
        min_inter_attachment_span_mm=5.0,
        max_inter_attachment_span_mm=40.0,
        max_hinge_line_tilt_deg=15.0,
    )
    atts_tri = [
        LocatorAttachmentSpec("S_L", (12.0, -6.0, 0.0), _tilt_cone(15.0, 0.0), "left", 2.0, 3.0, 2.5),
        LocatorAttachmentSpec("S_R", (-12.0, -6.0, 0.0), _tilt_cone(15.0, 120.0), "right", 2.0, 3.0, 2.5),
        LocatorAttachmentSpec("S_M", (0.0, -14.0, 0.0), _tilt_cone(15.0, 240.0), "midline", 2.0, 3.0, 2.5),
    ]
    qc_tri = evaluate_overdenture_locator_qc(
        atts_tri, arch_frame=_mand_frame(), thresholds=th_cone, case_id="OVD-TRI-3"
    )
    assert qc_tri.status == "PASS"
    assert qc_tri.common_insertion_axis_lps is not None
    assert np.allclose(qc_tri.common_insertion_axis_lps, (0.0, 0.0, 1.0), atol=1e-13)
    assert qc_tri.max_individual_divergence_deg == pytest.approx(15.0, abs=1e-12)
    # Exact pairwise angle on equilateral 15-deg cone: cos(d) = cos^2(15) - 0.5*sin^2(15)
    exp_pair_deg = math.degrees(
        math.acos(math.cos(math.radians(15.0)) ** 2 - 0.5 * math.sin(math.radians(15.0)) ** 2)
    )
    assert qc_tri.max_pairwise_divergence_deg == pytest.approx(exp_pair_deg, abs=1e-12)

    # (b) Exact 25 deg > 20 deg individual AND 45 deg > 40 deg pairwise FAIL (preferred axis)
    atts_div = [
        LocatorAttachmentSpec("LOC_33", (11.0, -10.0, 0.0), _tilt_z_in_xz(25.0), "left", 2.0, 3.0, 2.7),
        LocatorAttachmentSpec("LOC_43", (-11.0, -10.0, 0.0), _tilt_z_in_xz(-20.0), "right", 2.0, 3.0, 2.7),
    ]
    qc_div_pref = evaluate_overdenture_locator_qc(
        atts_div,
        # Wave20 P1-2: wide flange isolates the divergence reasons from the tilt-aware 25 deg housing reach.
        arch_frame=_mand_frame(available_flange_half_width_mm=7.0),
        thresholds=_base_thresholds(max_individual_divergence_deg=20.0, max_pairwise_divergence_deg=40.0),
        preferred_insertion_axis_lps=(0.0, 0.0, 1.0),
        case_id="OVD-DIV-PREF",
    )
    assert qc_div_pref.status == "FAIL" and qc_div_pref.passed is False
    assert qc_div_pref.insertion_path_mode == "preferred_axis"
    assert qc_div_pref.max_individual_divergence_deg == pytest.approx(25.0, abs=1e-12)
    assert qc_div_pref.max_pairwise_divergence_deg == pytest.approx(45.0, abs=1e-12)
    assert qc_div_pref.failure_reasons == (
        "INDIVIDUAL_DIVERGENCE_EXCEEDED",
        "PAIRWISE_DIVERGENCE_EXCEEDED",
    )

    # (c) Same 45 deg pairwise under minimax common path -> exact 22.5 deg individual (>20) & 45 deg pairwise (>40)
    qc_div_mm = evaluate_overdenture_locator_qc(
        atts_div,
        arch_frame=_mand_frame(available_flange_half_width_mm=7.0),  # Wave20 P1-2: isolate divergence
        thresholds=_base_thresholds(max_individual_divergence_deg=20.0, max_pairwise_divergence_deg=40.0),
        case_id="OVD-DIV-MM",
    )
    assert qc_div_mm.status == "FAIL"
    assert qc_div_mm.max_individual_divergence_deg == pytest.approx(22.5, abs=1e-12)
    assert qc_div_mm.max_pairwise_divergence_deg == pytest.approx(45.0, abs=1e-12)
    assert qc_div_mm.failure_reasons == (
        "INDIVIDUAL_DIVERGENCE_EXCEEDED",
        "PAIRWISE_DIVERGENCE_EXCEEDED",
    )

    # (d) Isolated PAIRWISE_DIVERGENCE_EXCEEDED (22.5 <= 25 individual, 45 > 40 pairwise)
    qc_pair_only = evaluate_overdenture_locator_qc(
        atts_div,
        arch_frame=_mand_frame(available_flange_half_width_mm=7.0),  # Wave20 P1-2: isolate divergence
        thresholds=_base_thresholds(max_individual_divergence_deg=25.0, max_pairwise_divergence_deg=40.0),
        case_id="OVD-PAIR-ONLY",
    )
    assert qc_pair_only.status == "FAIL"
    assert qc_pair_only.failure_reasons == ("PAIRWISE_DIVERGENCE_EXCEEDED",)

    # (e) Anti-parallel axes (180 deg) fail closed in minimax mode (no unique open-hemisphere cap)
    atts_anti = [
        LocatorAttachmentSpec("LOC_33", (11.0, -10.0, 0.0), (0.0, 0.0, 1.0), "left", 2.0, 3.0, 2.7),
        LocatorAttachmentSpec("LOC_43", (-11.0, -10.0, 0.0), (0.0, 0.0, -1.0), "right", 2.0, 3.0, 2.7),
    ]
    with pytest.raises(OverdentureLocatorError):
        evaluate_overdenture_locator_qc(atts_anti, arch_frame=_mand_frame(), thresholds=_base_thresholds())

    # Under explicit preferred axis, anti-parallel evaluates exact 180 deg divergence -> FAIL
    qc_anti_pref = evaluate_overdenture_locator_qc(
        atts_anti,
        arch_frame=_mand_frame(),
        thresholds=_base_thresholds(),
        preferred_insertion_axis_lps=(0.0, 0.0, 1.0),
        case_id="OVD-ANTI-PREF",
    )
    assert qc_anti_pref.status == "FAIL"
    assert qc_anti_pref.max_individual_divergence_deg == pytest.approx(180.0, abs=1e-12)
    assert qc_anti_pref.max_pairwise_divergence_deg == pytest.approx(180.0, abs=1e-12)
    assert "INDIVIDUAL_DIVERGENCE_EXCEEDED" in qc_anti_pref.failure_reasons
    assert "PAIRWISE_DIVERGENCE_EXCEEDED" in qc_anti_pref.failure_reasons


# =============================================================================
# 3. Span, Hinge-Line Asymmetry, Platform Height Step, Vertical Space, Flange Wall
# =============================================================================


def test_03_narrow_and_wide_span_fail() -> None:
    th = _base_thresholds(min_inter_attachment_span_mm=12.0, max_inter_attachment_span_mm=30.0)

    # Too narrow: 8.0 mm < 12.0 mm
    narrow = [
        LocatorAttachmentSpec("LOC_33", (4.0, -10.0, 0.0), (0.0, 0.0, 1.0), "left", 2.0, 3.0, 2.7),
        LocatorAttachmentSpec("LOC_43", (-4.0, -10.0, 0.0), (0.0, 0.0, 1.0), "right", 2.0, 3.0, 2.7),
    ]
    qc_n = evaluate_overdenture_locator_qc(narrow, arch_frame=_mand_frame(), thresholds=th)
    assert qc_n.status == "FAIL"
    assert qc_n.min_pairwise_span_mm == pytest.approx(8.0, abs=1e-13)
    assert qc_n.failure_reasons == ("INTER_ATTACHMENT_SPAN_OUT_OF_RANGE",)

    # Too wide: 38.0 mm > 30.0 mm
    wide = [
        LocatorAttachmentSpec("LOC_36", (19.0, -10.0, 0.0), (0.0, 0.0, 1.0), "left", 2.0, 3.0, 2.7),
        LocatorAttachmentSpec("LOC_46", (-19.0, -10.0, 0.0), (0.0, 0.0, 1.0), "right", 2.0, 3.0, 2.7),
    ]
    qc_w = evaluate_overdenture_locator_qc(wide, arch_frame=_mand_frame(), thresholds=th)
    assert qc_w.status == "FAIL"
    assert qc_w.max_pairwise_span_mm == pytest.approx(38.0, abs=1e-13)
    assert qc_w.failure_reasons == ("INTER_ATTACHMENT_SPAN_OUT_OF_RANGE",)


def test_04_hinge_line_asymmetry_22_deg_and_degenerate_centroid_fail() -> None:
    # Exact 22 deg bilateral hinge-line skew: d_lat = 22.0 mm, d_ant = 22.0 * tan(22 deg)
    d_lat = 22.0
    d_ant = d_lat * math.tan(math.radians(22.0))
    skewed = [
        LocatorAttachmentSpec("LOC_33", (11.0, -10.0 - d_ant, 0.0), (0.0, 0.0, 1.0), "left", 2.0, 3.0, 2.7),
        LocatorAttachmentSpec("LOC_43", (-11.0, -10.0, 0.0), (0.0, 0.0, 1.0), "right", 2.0, 3.0, 2.7),
    ]
    qc_sk = evaluate_overdenture_locator_qc(
        skewed,
        arch_frame=_mand_frame(),
        thresholds=_base_thresholds(max_hinge_line_tilt_deg=10.0, max_inter_attachment_span_mm=40.0),
    )
    assert qc_sk.status == "FAIL"
    assert qc_sk.hinge_line_tilt_deg == pytest.approx(22.0, abs=1e-12)
    assert qc_sk.failure_reasons == ("HINGE_LINE_ASYMMETRY_EXCEEDED",)

    # Degenerate coincident left/right horizontal projection (separated only vertically) -> fail closed
    coincident_horiz = [
        LocatorAttachmentSpec("LOC_L", (0.0, -10.0, 0.0), (0.0, 0.0, 1.0), "left", 2.0, 3.0, 2.7),
        LocatorAttachmentSpec("LOC_R", (0.0, -10.0, 1.0), (0.0, 0.0, 1.0), "right", 2.0, 3.0, 2.7),
    ]
    qc_deg = evaluate_overdenture_locator_qc(
        coincident_horiz,
        arch_frame=_mand_frame(),
        thresholds=_base_thresholds(
            min_inter_attachment_span_mm=0.5,
            max_inter_attachment_span_mm=40.0,
            max_hinge_line_tilt_deg=90.0,
            max_platform_height_step_mm=2.0,
        ),
    )
    assert qc_deg.status == "FAIL"
    assert qc_deg.hinge_line_tilt_deg is None
    assert qc_deg.failure_reasons == ("HINGE_LINE_ASYMMETRY_EXCEEDED",)


def test_05_platform_height_step_vertical_space_and_flange_wall_fail() -> None:
    # (a) Uneven platform height step: 3.5 mm > 2.0 mm
    stepped = [
        LocatorAttachmentSpec("LOC_33", (11.0, -10.0, 0.0), (0.0, 0.0, 1.0), "left", 2.0, 3.0, 2.7),
        LocatorAttachmentSpec("LOC_43", (-11.0, -10.0, 3.5), (0.0, 0.0, 1.0), "right", 2.0, 3.0, 2.7),
    ]
    qc_step = evaluate_overdenture_locator_qc(
        stepped,
        arch_frame=_mand_frame(opposing_occlusal_plane_offset_mm=14.0),
        thresholds=_base_thresholds(max_platform_height_step_mm=2.0),
    )
    assert qc_step.status == "FAIL"
    assert qc_step.platform_height_step_mm == pytest.approx(3.5, abs=1e-13)
    assert qc_step.failure_reasons == ("PLATFORM_HEIGHT_STEP_EXCEEDED",)

    # (b) Insufficient vertical restorative space: 6.8 - (0 + 2.0 + 3.2) = 1.6 mm < 2.5 mm
    tight_v = [
        LocatorAttachmentSpec("LOC_33", (11.0, -10.0, 0.0), (0.0, 0.0, 1.0), "left", 2.0, 3.2, 2.7),
        LocatorAttachmentSpec("LOC_43", (-11.0, -10.0, 0.0), (0.0, 0.0, 1.0), "right", 2.0, 3.2, 2.7),
    ]
    qc_vspace = evaluate_overdenture_locator_qc(
        tight_v,
        arch_frame=_mand_frame(opposing_occlusal_plane_offset_mm=6.8),
        thresholds=_base_thresholds(min_acrylic_overhead_clearance_mm=2.5),
    )
    assert qc_vspace.status == "FAIL"
    assert qc_vspace.min_acrylic_overhead_clearance_mm == pytest.approx(1.6, abs=1e-13)
    assert qc_vspace.failure_reasons == ("INSUFFICIENT_HOUSING_VERTICAL_SPACE",)

    # Negative vertical clearance (housing protrudes past opposing plane) is never clamped to 0
    qc_vneg = evaluate_overdenture_locator_qc(
        tight_v,
        arch_frame=_mand_frame(opposing_occlusal_plane_offset_mm=4.5),
        thresholds=_base_thresholds(min_acrylic_overhead_clearance_mm=2.5),
    )
    assert qc_vneg.status == "FAIL"
    assert qc_vneg.min_acrylic_overhead_clearance_mm == pytest.approx(-0.7, abs=1e-13)
    assert qc_vneg.failure_reasons == ("INSUFFICIENT_HOUSING_VERTICAL_SPACE",)

    # (c) Thin buccal-lingual flange acrylic wall (Wave20 P1-2 tilt-aware, 5 deg):
    #     3.6 - (5.0 * sin(5) + 2.7 * cos(5)) = 0.4745 mm < 1.5 mm
    reach5 = 5.0 * math.sin(math.radians(5.0)) + 2.7 * math.cos(math.radians(5.0))
    qc_wall = evaluate_overdenture_locator_qc(
        _mand2_pass_attachments(),
        arch_frame=_mand_frame(available_flange_half_width_mm=3.6),
        thresholds=_base_thresholds(min_housing_flange_wall_mm=1.5),
    )
    assert qc_wall.status == "FAIL"
    assert qc_wall.min_housing_flange_wall_mm == pytest.approx(3.6 - reach5, abs=1e-13)
    assert qc_wall.failure_reasons == ("HOUSING_FLANGE_WALL_TOO_THIN",)

    # Negative flange wall (housing perforates flange) is never clamped to 0
    qc_wneg = evaluate_overdenture_locator_qc(
        _mand2_pass_attachments(),
        arch_frame=_mand_frame(available_flange_half_width_mm=2.4),
        thresholds=_base_thresholds(min_housing_flange_wall_mm=1.5),
    )
    assert qc_wneg.status == "FAIL"
    assert qc_wneg.min_housing_flange_wall_mm == pytest.approx(2.4 - reach5, abs=1e-13)
    assert qc_wneg.failure_reasons == ("HOUSING_FLANGE_WALL_TOO_THIN",)


def test_06_unilateral_missing_side_insufficient_count_and_single_midline_protocol() -> None:
    # (a) Unilateral: 2 left attachments, 0 right -> MISSING_BILATERAL_RETENTION
    unilat = [
        LocatorAttachmentSpec("LOC_33", (10.0, -10.0, 0.0), (0.0, 0.0, 1.0), "left", 2.0, 3.0, 2.7),
        LocatorAttachmentSpec("LOC_35", (22.0, 0.0, 0.0), (0.0, 0.0, 1.0), "left", 2.0, 3.0, 2.7),
    ]
    qc_uni = evaluate_overdenture_locator_qc(
        unilat, arch_frame=_mand_frame(), thresholds=_base_thresholds(min_attachment_count=2)
    )
    assert qc_uni.status == "FAIL"
    assert qc_uni.has_bilateral_retention is False
    assert qc_uni.hinge_line_tilt_deg is None
    assert qc_uni.failure_reasons == ("MISSING_BILATERAL_RETENTION",)

    # (b) Empty attachment set -> INSUFFICIENT_ATTACHMENTS + MISSING_BILATERAL_RETENTION, all metrics None
    qc_empty = evaluate_overdenture_locator_qc(
        [], arch_frame=_mand_frame(), thresholds=_base_thresholds(min_attachment_count=2)
    )
    assert qc_empty.status == "FAIL" and qc_empty.passed is False
    assert qc_empty.n_attachments == 0 and qc_empty.n_pairs == 0
    assert qc_empty.insertion_path_mode == "unavailable"
    assert qc_empty.common_insertion_axis_lps is None
    assert qc_empty.max_individual_divergence_deg is None
    assert qc_empty.max_pairwise_divergence_deg is None
    assert qc_empty.min_pairwise_span_mm is None
    assert qc_empty.max_pairwise_span_mm is None
    assert qc_empty.hinge_line_tilt_deg is None
    assert qc_empty.platform_height_step_mm is None
    assert qc_empty.min_acrylic_overhead_clearance_mm is None
    assert qc_empty.min_housing_flange_wall_mm is None
    assert qc_empty.failure_reasons == ("INSUFFICIENT_ATTACHMENTS", "MISSING_BILATERAL_RETENTION")

    # (c) Single attachment when min_attachment_count=2 -> INSUFFICIENT_ATTACHMENTS + MISSING_BILATERAL_RETENTION
    one_left = [
        LocatorAttachmentSpec("LOC_33", (11.0, -10.0, 0.0), (0.0, 0.0, 1.0), "left", 2.0, 3.0, 2.7)
    ]
    qc_one_fail = evaluate_overdenture_locator_qc(
        one_left, arch_frame=_mand_frame(), thresholds=_base_thresholds(min_attachment_count=2)
    )
    assert qc_one_fail.status == "FAIL"
    assert qc_one_fail.failure_reasons == ("INSUFFICIENT_ATTACHMENTS", "MISSING_BILATERAL_RETENTION")

    # (d) Valid 1-implant midline mandibular overdenture protocol (min_attachment_count=1) -> PASS
    one_mid = [
        LocatorAttachmentSpec("LOC_MID", (0.0, -12.0, 0.0), (0.0, 0.0, 1.0), "midline", 2.0, 3.0, 2.7)
    ]
    qc_mid = evaluate_overdenture_locator_qc(
        one_mid, arch_frame=_mand_frame(), thresholds=_base_thresholds(min_attachment_count=1)
    )
    assert qc_mid.status == "PASS" and qc_mid.passed is True and qc_mid.failure_reasons == ()
    assert qc_mid.n_attachments == 1 and qc_mid.n_pairs == 0
    assert qc_mid.max_individual_divergence_deg == 0.0
    assert qc_mid.max_pairwise_divergence_deg is None
    assert qc_mid.min_pairwise_span_mm is None
    assert qc_mid.hinge_line_tilt_deg is None
    assert qc_mid.platform_height_step_mm == 0.0


# =============================================================================
# 4. 16x SE(3) 1000 mm Invariance, ULP Boundary Consistency & Permutation Invariance
# =============================================================================


def test_07_se3_1000mm_16x_invariance_and_ulp_boundary_consistency() -> None:
    # Construct a 4-implant case with non-trivial tilted raw anterior vector & non-zero tilt/step
    raw_frame = OverdentureArchFrameSpec(
        origin_lps=(2.5, -3.5, 4.0),
        anterior_dir_lps=(0.0, -1.0, 0.25),  # non-orthogonal raw anterior -> exact orthonormalized basis
        occlusal_normal_lps=(0.0, 0.0, 1.0),
        opposing_occlusal_plane_offset_mm=11.0,
        available_flange_half_width_mm=5.6,  # Wave20 P1-2: 4.6 -> 5.6 for the tilt-aware 10-12 deg housing reach
    )
    atts = [
        LocatorAttachmentSpec("A_L1", (12.5, -13.5, 4.0), _tilt_cone(12.0, 20.0), "left", 2.0, 3.0, 2.7),
        LocatorAttachmentSpec("A_L2", (20.5, -1.5, 4.8), _tilt_cone(10.0, 80.0), "left", 2.5, 3.0, 2.7),
        LocatorAttachmentSpec("A_R1", (-7.5, -12.0, 4.2), _tilt_cone(12.0, 165.0), "right", 2.0, 3.0, 2.7),
        LocatorAttachmentSpec("A_R2", (-15.5, 0.5, 4.0), _tilt_cone(11.0, 260.0), "right", 2.5, 3.0, 2.7),
    ]
    th_base = _base_thresholds(
        min_attachment_count=4,
        max_individual_divergence_deg=15.0,
        max_pairwise_divergence_deg=30.0,
        min_inter_attachment_span_mm=10.0,
        max_inter_attachment_span_mm=45.0,
        max_hinge_line_tilt_deg=10.0,
        max_platform_height_step_mm=1.0,
        min_acrylic_overhead_clearance_mm=2.5,
        min_housing_flange_wall_mm=1.5,
    )
    ref = evaluate_overdenture_locator_qc(atts, arch_frame=raw_frame, thresholds=th_base, case_id="OVD-SE3-REF")
    assert ref.status == "PASS"

    # Exact ULP boundary thresholds set right on every measured value -> MUST PASS across all 16 SE(3) 1000 mm poses!
    assert ref.max_individual_divergence_deg is not None
    assert ref.max_pairwise_divergence_deg is not None
    assert ref.min_pairwise_span_mm is not None
    assert ref.max_pairwise_span_mm is not None
    assert ref.hinge_line_tilt_deg is not None
    assert ref.platform_height_step_mm is not None
    assert ref.min_acrylic_overhead_clearance_mm is not None
    assert ref.min_housing_flange_wall_mm is not None

    th_exact = OverdentureLocatorThresholds(
        min_attachment_count=4,
        max_individual_divergence_deg=ref.max_individual_divergence_deg,
        max_pairwise_divergence_deg=ref.max_pairwise_divergence_deg,
        min_inter_attachment_span_mm=ref.min_pairwise_span_mm,
        max_inter_attachment_span_mm=ref.max_pairwise_span_mm,
        max_hinge_line_tilt_deg=ref.hinge_line_tilt_deg,
        max_platform_height_step_mm=ref.platform_height_step_mm,
        min_acrylic_overhead_clearance_mm=ref.min_acrylic_overhead_clearance_mm,
        min_housing_flange_wall_mm=ref.min_housing_flange_wall_mm,
    )
    # Slightly tighter by 1e-5 -> MUST FAIL across all 16 SE(3) 1000 mm poses!
    th_tight = dc_replace(
        th_exact,
        max_individual_divergence_deg=ref.max_individual_divergence_deg - 1e-5,
    )

    for seed in range(14801, 14817):
        rot, trans = _random_se3(seed, t_norm=1000.0)
        frame_r = OverdentureArchFrameSpec(
            origin_lps=_apply_se3_pt(rot, trans, raw_frame.origin_lps),
            anterior_dir_lps=_apply_se3_vec(rot, (0.0, -1.0, 0.25)),
            occlusal_normal_lps=_apply_se3_vec(rot, raw_frame.occlusal_normal_lps),
            opposing_occlusal_plane_offset_mm=raw_frame.opposing_occlusal_plane_offset_mm,
            available_flange_half_width_mm=raw_frame.available_flange_half_width_mm,
        )
        atts_r = [
            LocatorAttachmentSpec(
                site_id=a.site_id,
                platform_lps=_apply_se3_pt(rot, trans, a.platform_lps),
                axis_apical_to_coronal_lps=_apply_se3_vec(rot, a.axis_apical_to_coronal_lps),
                side=a.side,
                cuff_height_mm=a.cuff_height_mm,
                housing_height_mm=a.housing_height_mm,
                housing_outer_radius_mm=a.housing_outer_radius_mm,
                attachment_kind=a.attachment_kind,
            )
            for a in atts
        ]
        qc_r = evaluate_overdenture_locator_qc(
            atts_r, arch_frame=frame_r, thresholds=th_exact, case_id="OVD-SE3-REF"
        )
        assert qc_r.status == "PASS" and qc_r.failure_reasons == ()
        assert qc_r.common_insertion_axis_lps is not None and ref.common_insertion_axis_lps is not None
        rot_ref_ax = rot @ np.asarray(ref.common_insertion_axis_lps, dtype=np.float64)
        assert float(np.linalg.norm(np.asarray(qc_r.common_insertion_axis_lps) - rot_ref_ax)) < 1e-11

        for key in (
            "max_individual_divergence_deg",
            "max_pairwise_divergence_deg",
            "min_pairwise_span_mm",
            "max_pairwise_span_mm",
            "hinge_line_tilt_deg",
            "platform_height_step_mm",
            "min_acrylic_overhead_clearance_mm",
            "min_housing_flange_wall_mm",
        ):
            assert abs(getattr(qc_r, key) - getattr(ref, key)) < 1e-11

        qc_t = evaluate_overdenture_locator_qc(
            atts_r, arch_frame=frame_r, thresholds=th_tight, case_id="OVD-SE3-REF"
        )
        assert qc_t.status == "FAIL" and "INDIVIDUAL_DIVERGENCE_EXCEEDED" in qc_t.failure_reasons


def test_08_exact_24x_permutation_invariance() -> None:
    frame = _max_frame()
    atts = _max4_pass_attachments()
    th = _base_thresholds(
        min_attachment_count=4,
        max_inter_attachment_span_mm=45.0,
    )
    ref = evaluate_overdenture_locator_qc(atts, arch_frame=frame, thresholds=th, case_id="OVD-PERM")
    for perm in permutations(atts):
        qc_p = evaluate_overdenture_locator_qc(list(perm), arch_frame=frame, thresholds=th, case_id="OVD-PERM")
        assert qc_p == ref


# =============================================================================
# 5. 1e200 / 1e-320 Norm Safety, NFC/NFD/NFKC Duplicates & Numeric/Container Hardening
# =============================================================================


def test_09_extreme_1e200_and_1e_320_norm_safety() -> None:
    # 1e200 and subnormal 1e-320 direction vectors across arch_frame, attachments, and preferred axis
    frame_hi = OverdentureArchFrameSpec(
        origin_lps=(0.0, 0.0, 0.0),
        anterior_dir_lps=(0.0, -3.0e200, 0.0),
        occlusal_normal_lps=(0.0, 0.0, 4.0e200),
        opposing_occlusal_plane_offset_mm=10.0,
        available_flange_half_width_mm=4.5,
    )
    frame_lo = OverdentureArchFrameSpec(
        origin_lps=(0.0, 0.0, 0.0),
        anterior_dir_lps=(0.0, -1.0e-320, 0.0),
        occlusal_normal_lps=(0.0, 0.0, 1.0e-320),
        opposing_occlusal_plane_offset_mm=10.0,
        available_flange_half_width_mm=4.5,
    )
    assert frame_hi.anterior_dir_lps == (0.0, -1.0, 0.0)
    assert frame_hi.occlusal_normal_lps == (0.0, 0.0, 1.0)
    assert frame_lo.anterior_dir_lps == (0.0, -1.0, 0.0)
    assert frame_lo.occlusal_normal_lps == (0.0, 0.0, 1.0)

    atts_ext = [
        LocatorAttachmentSpec("LOC_L", (11.0, -10.0, 0.0), (0.0, 0.0, 5.0e200), "left", 2.0, 3.0, 2.7),
        LocatorAttachmentSpec("LOC_R", (-11.0, -10.0, 0.0), (0.0, 0.0, 1.0e-320), "right", 2.0, 3.0, 2.7),
    ]
    qc = evaluate_overdenture_locator_qc(
        atts_ext,
        arch_frame=frame_hi,
        thresholds=_base_thresholds(),
        preferred_insertion_axis_lps=(0.0, 0.0, 2.0e200),
    )
    assert qc.status == "PASS"
    assert qc.max_individual_divergence_deg == 0.0
    assert qc.max_pairwise_divergence_deg == 0.0

    qc_sub = evaluate_overdenture_locator_qc(
        atts_ext,
        arch_frame=frame_lo,
        thresholds=_base_thresholds(),
        preferred_insertion_axis_lps=(0.0, 0.0, 1.0e-320),
    )
    assert qc_sub == qc


def test_10_nfc_nfd_nfkc_duplicate_id_rejection_and_numeric_container_hardening() -> None:
    # (a) NFC vs NFD duplicate Vietnamese site_id
    nfc_id = unicodedata.normalize("NFC", "Răng_33")
    nfd_id = unicodedata.normalize("NFD", "Răng_33")
    assert nfc_id != nfd_id
    with pytest.raises(OverdentureLocatorError):
        evaluate_overdenture_locator_qc(
            [
                LocatorAttachmentSpec(nfc_id, (11.0, -10.0, 0.0), (0.0, 0.0, 1.0), "left", 2.0, 3.0, 2.7),
                LocatorAttachmentSpec(nfd_id, (-11.0, -10.0, 0.0), (0.0, 0.0, 1.0), "right", 2.0, 3.0, 2.7),
            ],
            arch_frame=_mand_frame(),
            thresholds=_base_thresholds(),
        )

    # (b) NFKC compatibility duplicate site_id (fullwidth ASCII vs ASCII)
    with pytest.raises(OverdentureLocatorError):
        evaluate_overdenture_locator_qc(
            [
                LocatorAttachmentSpec("SITE_A", (11.0, -10.0, 0.0), (0.0, 0.0, 1.0), "left", 2.0, 3.0, 2.7),
                LocatorAttachmentSpec("\uff33\uff29\uff34\uff25_A", (-11.0, -10.0, 0.0), (0.0, 0.0, 1.0), "right", 2.0, 3.0, 2.7),
            ],
            arch_frame=_mand_frame(),
            thresholds=_base_thresholds(),
        )

    # (c) NFC vs NFD and NFKC duplicate case_id across qc_results in diagnostics wrapper
    qc_nfc = evaluate_overdenture_locator_qc(
        _mand2_pass_attachments(),
        arch_frame=_mand_frame(),
        thresholds=_base_thresholds(),
        case_id=unicodedata.normalize("NFC", "Hàm dưới: răng 46"),
    )
    qc_nfd = evaluate_overdenture_locator_qc(
        _mand2_pass_attachments(),
        arch_frame=_mand_frame(),
        thresholds=_base_thresholds(),
        case_id=unicodedata.normalize("NFD", "Hàm dưới: răng 46"),
    )
    with pytest.raises(OverdentureLocatorStepError):
        overdenture_locator_diagnostics([qc_nfc, qc_nfd])

    qc_ascii = evaluate_overdenture_locator_qc(
        _mand2_pass_attachments(), arch_frame=_mand_frame(), thresholds=_base_thresholds(), case_id="CASE_1"
    )
    qc_fullw = evaluate_overdenture_locator_qc(
        _mand2_pass_attachments(),
        arch_frame=_mand_frame(),
        thresholds=_base_thresholds(),
        case_id="\uff23\uff21\uff33\uff25_1",
    )
    with pytest.raises(OverdentureLocatorStepError):
        overdenture_locator_diagnostics([qc_ascii, qc_fullw])

    # (d) Numeric / type / container / domain rejections
    for bad_num in (float("nan"), float("inf"), float("-inf"), True, False, np.bool_(True), EvilFloat(2.0), EvilInt(2), 10**400, "2.0", None):
        with pytest.raises(OverdentureLocatorError):
            LocatorAttachmentSpec("S1", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), "left", bad_num, 3.0, 2.7)  # type: ignore[arg-type]

    for bad_int in (0, -1, 65, True, 2.0, EvilInt(2), "2"):
        with pytest.raises(OverdentureLocatorError):
            _base_thresholds(min_attachment_count=bad_int)

    # Collinear arch frame vectors, zero direction, negative/zero dims, invalid range, bad side/kind
    with pytest.raises(OverdentureLocatorError):
        _mand_frame(anterior_dir_lps=(0.0, 0.0, 1.0), occlusal_normal_lps=(0.0, 0.0, 1.0))
    with pytest.raises(OverdentureLocatorError):
        _mand_frame(opposing_occlusal_plane_offset_mm=0.0)
    with pytest.raises(OverdentureLocatorError):
        _mand_frame(available_flange_half_width_mm=-1.0)
    with pytest.raises(OverdentureLocatorError):
        LocatorAttachmentSpec("S1", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), "left", 2.0, 3.0, 2.7)
    with pytest.raises(OverdentureLocatorError):
        LocatorAttachmentSpec("S1", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), "upper", 2.0, 3.0, 2.7)
    with pytest.raises(OverdentureLocatorError):
        LocatorAttachmentSpec("S1", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), EvilStr("left"), 2.0, 3.0, 2.7)
    with pytest.raises(OverdentureLocatorError):
        LocatorAttachmentSpec("S1", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), "left", 2.0, 3.0, 2.7, "magnetic")
    with pytest.raises(OverdentureLocatorError):
        _base_thresholds(min_inter_attachment_span_mm=30.0, max_inter_attachment_span_mm=20.0)

    # Bad sequence containers
    atts = _mand2_pass_attachments()
    for bad_seq in (EvilList(atts), EvilTuple(atts), UserList(atts), deque(atts), (a for a in atts), "bad", {0: atts[0]}):
        with pytest.raises(OverdentureLocatorError):
            evaluate_overdenture_locator_qc(bad_seq, arch_frame=_mand_frame(), thresholds=_base_thresholds())  # type: ignore[arg-type]

    qc_ok = evaluate_overdenture_locator_qc(atts, arch_frame=_mand_frame(), thresholds=_base_thresholds())
    for bad_qcs in (qc_ok, EvilList([qc_ok]), EvilTuple([qc_ok]), UserList([qc_ok]), deque([qc_ok]), (x for x in [qc_ok])):
        with pytest.raises(OverdentureLocatorStepError):
            overdenture_locator_diagnostics(bad_qcs)  # type: ignore[arg-type]


# =============================================================================
# 6. Tamper-Proof & Monkeypatch-Proof Validation
# =============================================================================


def test_11_forged_pass_replace_evilstr_property_and_monkeypatch_rejection() -> None:
    atts_fail = [
        LocatorAttachmentSpec("LOC_33", (11.0, -10.0, 0.0), _tilt_z_in_xz(25.0), "left", 2.0, 3.0, 2.7),
        LocatorAttachmentSpec("LOC_43", (-11.0, -10.0, 0.0), _tilt_z_in_xz(-25.0), "right", 2.0, 3.0, 2.7),
    ]
    qc_fail = evaluate_overdenture_locator_qc(
        atts_fail, arch_frame=_mand_frame(), thresholds=_base_thresholds(), case_id="OVD-FAIL-1"
    )
    assert qc_fail.status == "FAIL"
    qc_ok = evaluate_overdenture_locator_qc(
        _mand2_pass_attachments(), arch_frame=_mand_frame(), thresholds=_base_thresholds(), case_id="OVD-OK-1"
    )

    # (a) dataclasses.replace forged PASS & metric nudge rejected in __post_init__/.validate()
    with pytest.raises(OverdentureLocatorError):
        dc_replace(qc_fail, status="PASS", passed=True, failure_reasons=())
    with pytest.raises(OverdentureLocatorError):
        dc_replace(qc_ok, max_individual_divergence_deg=4.999)
    with pytest.raises(OverdentureLocatorError):
        dc_replace(qc_ok, evidence_tier="CERTIFIED")
    with pytest.raises(OverdentureLocatorError):
        dc_replace(qc_ok, requires_doctor_confirmation=False)

    # (b) EvilStr __dict__ key spoofing & EvilStr value injection
    qc_evil_k = evaluate_overdenture_locator_qc(
        _mand2_pass_attachments(), arch_frame=_mand_frame(), thresholds=_base_thresholds(), case_id="OVD-EVK"
    )
    raw_d = object.__getattribute__(qc_evil_k, "__dict__")
    val_status = raw_d.pop("status")
    raw_d[EvilStr("status")] = val_status
    with pytest.raises(OverdentureLocatorError):
        qc_evil_k.validate()
    with pytest.raises(OverdentureLocatorStepError):
        overdenture_locator_diagnostics([qc_evil_k])

    # (c) Plain subclass constructor rejection + object.__new__ @property-shadowing attack
    class PlainSubQC(OverdentureLocatorQC):
        pass

    sub_kw = dict(object.__getattribute__(qc_ok, "__dict__"))
    with pytest.raises(OverdentureLocatorError):
        PlainSubQC(**sub_kw)

    class ForgedPropSubQC(OverdentureLocatorQC):
        @property
        def status(self) -> str:  # type: ignore[override]
            return "PASS"

    forged_sub = object.__new__(ForgedPropSubQC)
    object.__getattribute__(forged_sub, "__dict__").update(object.__getattribute__(qc_fail, "__dict__"))
    with pytest.raises(OverdentureLocatorError):
        OverdentureLocatorQC.validate(forged_sub)
    with pytest.raises(OverdentureLocatorStepError):
        overdenture_locator_diagnostics([forged_sub])

    # EvilStr value inside nested field (bypasses constructor via __dict__ mutation)
    qc_evil_v = evaluate_overdenture_locator_qc(
        _mand2_pass_attachments(), arch_frame=_mand_frame(), thresholds=_base_thresholds(), case_id="OVD-EVV"
    )
    object.__getattribute__(qc_evil_v, "__dict__")["status"] = EvilStr("PASS")
    with pytest.raises(OverdentureLocatorError):
        qc_evil_v.validate()
    with pytest.raises(OverdentureLocatorStepError):
        overdenture_locator_diagnostics([qc_evil_v])

    # Class-level @property attached directly on OverdentureLocatorQC class
    orig_attr = OverdentureLocatorQC.__dict__.get("status")
    try:
        OverdentureLocatorQC.status = property(lambda self: "PASS")  # type: ignore[assignment]
        with pytest.raises(OverdentureLocatorError):
            qc_ok.validate()
        with pytest.raises(OverdentureLocatorStepError):
            overdenture_locator_diagnostics([qc_ok])
    finally:
        if orig_attr is None:
            delattr(OverdentureLocatorQC, "status")
        else:
            setattr(OverdentureLocatorQC, "status", orig_attr)

    # (d) Simultaneous monkeypatching of ALL .validate() methods + ivn.phi_f06_guard + json.dumps
    orig_qc_v = OverdentureLocatorQC.validate
    orig_af_v = OverdentureArchFrameSpec.validate
    orig_th_v = OverdentureLocatorThresholds.validate
    orig_at_v = LocatorAttachmentSpec.validate
    orig_pm_v = LocatorAttachmentMeasurement.validate
    orig_g_id = guard_mod.validate_clean_identifier
    orig_g_dd = guard_mod.validate_strict_dataclass_dict
    orig_g_pl = guard_mod.validate_clean_nested_payload
    orig_g_fr = guard_mod.validate_closed_failure_reasons
    orig_json_dumps = json.dumps

    forged_kw = dict(object.__getattribute__(qc_fail, "__dict__"))
    forged_kw["status"] = "PASS"
    forged_kw["passed"] = True
    forged_kw["failure_reasons"] = ()
    forged_kw["max_individual_divergence_deg"] = 5.0
    forged_kw["max_pairwise_divergence_deg"] = 10.0

    try:
        OverdentureLocatorQC.validate = lambda self: None  # type: ignore[assignment]
        OverdentureArchFrameSpec.validate = lambda self: None  # type: ignore[assignment]
        OverdentureLocatorThresholds.validate = lambda self: None  # type: ignore[assignment]
        LocatorAttachmentSpec.validate = lambda self: None  # type: ignore[assignment]
        LocatorAttachmentMeasurement.validate = lambda self: None  # type: ignore[assignment]
        guard_mod.validate_clean_identifier = lambda v, **kw: v  # type: ignore[assignment]
        guard_mod.validate_strict_dataclass_dict = lambda inst, ef, **kw: dict(object.__getattribute__(inst, "__dict__"))  # type: ignore[assignment]
        guard_mod.validate_clean_nested_payload = lambda obj, **kw: None  # type: ignore[assignment]
        guard_mod.validate_closed_failure_reasons = lambda r, a, **kw: tuple(r)  # type: ignore[assignment]
        json.dumps = lambda *a, **kw: "{}"  # type: ignore[assignment]

        tampered_pass = OverdentureLocatorQC(**forged_kw)
        with pytest.raises(OverdentureLocatorStepError):
            overdenture_locator_diagnostics([tampered_pass])

        # Subtle threshold-nudge tamper on per-attachment measurement
        bad_pm = LocatorAttachmentMeasurement(
            **{
                **object.__getattribute__(qc_ok.per_attachment[0], "__dict__"),
                "acrylic_overhead_clearance_mm": 5.05,
            }
        )
        pm_kw = dict(object.__getattribute__(qc_ok, "__dict__"))
        pm_kw["per_attachment"] = (bad_pm, qc_ok.per_attachment[1])
        tampered_pm = OverdentureLocatorQC(**pm_kw)
        with pytest.raises(OverdentureLocatorStepError):
            overdenture_locator_diagnostics([tampered_pm])

        # PHI leak under monkeypatched phi_f06_guard MUST still fail closed with 0 echo!
        with pytest.raises(OverdentureLocatorStepError) as exc_phi:
            overdenture_locator_diagnostics([qc_ok], case_tag="PatientName=SecretHidden")
        assert "SecretHidden" not in str(exc_phi.value)
    finally:
        OverdentureLocatorQC.validate = orig_qc_v  # type: ignore[assignment]
        OverdentureArchFrameSpec.validate = orig_af_v  # type: ignore[assignment]
        OverdentureLocatorThresholds.validate = orig_th_v  # type: ignore[assignment]
        LocatorAttachmentSpec.validate = orig_at_v  # type: ignore[assignment]
        LocatorAttachmentMeasurement.validate = orig_pm_v  # type: ignore[assignment]
        guard_mod.validate_clean_identifier = orig_g_id  # type: ignore[assignment]
        guard_mod.validate_strict_dataclass_dict = orig_g_dd  # type: ignore[assignment]
        guard_mod.validate_clean_nested_payload = orig_g_pl  # type: ignore[assignment]
        guard_mod.validate_closed_failure_reasons = orig_g_fr  # type: ignore[assignment]
        json.dumps = orig_json_dumps  # type: ignore[assignment]


# =============================================================================
# 7. Zero-Echo PHI / DICOM PS3.15 / F06 Rejection & Clean Vietnamese Allowlist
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
    ("/" + "Users/secret/ovd.stl", "secret"),
    ("C:" + "\\clinic\\ovd.dcm", "clinic"),
    ("Hounsfield_850", "850"),
    ("Misch_D2", "Misch"),
    ("Lekholm_Zarb_2", "Lekholm"),
    ("SITEHU850", "850"),
    ("SITEd2", "SITEd2"),
    ("D-5", "D-5"),
    ("GV_700", "700"),
    ("Mat_Do_Xuong", "Mat_Do"),
    ("pa\u03c4ient_01", "pa\u03c4ient"),
    ("H\u03bfu\u03b7sfield_850", "850"),
    ("\u202eOVD_46", "OVD_46"),
]


@pytest.mark.parametrize(("bad_id", "secret"), _PHI_DICOM_F06_PAYLOADS)
def test_12_phi_dicom_f06_zero_echo_across_all_identifiers(bad_id: str, secret: str) -> None:
    with pytest.raises(OverdentureLocatorError) as e1:
        LocatorAttachmentSpec(bad_id, (11.0, -10.0, 0.0), (0.0, 0.0, 1.0), "left", 2.0, 3.0, 2.7)
    assert bad_id not in str(e1.value) and secret not in str(e1.value)

    with pytest.raises(OverdentureLocatorError) as e2:
        evaluate_overdenture_locator_qc(
            _mand2_pass_attachments(),
            arch_frame=_mand_frame(),
            thresholds=_base_thresholds(),
            case_id=bad_id,
        )
    assert bad_id not in str(e2.value) and secret not in str(e2.value)

    qc_clean = evaluate_overdenture_locator_qc(
        _mand2_pass_attachments(), arch_frame=_mand_frame(), thresholds=_base_thresholds()
    )
    with pytest.raises(OverdentureLocatorStepError) as e3:
        overdenture_locator_diagnostics([qc_clean], case_tag=bad_id)
    assert bad_id not in str(e3.value) and secret not in str(e3.value)


@pytest.mark.parametrize(
    "clean_id",
    [
        "Hàm dưới: răng 46",
        "Hàm trên: chốt giữ 13",
        "OVD-MAND-2",
        "OVD-MAX-4",
        "QUAD_1",
        "SITE_ID_4",
        "thu_nghiem_1",
        "hàm_phủ_implant_33",
    ],
)
def test_13_clean_ascii_and_vietnamese_allowlist_pass_end_to_end(clean_id: str) -> None:
    atts = [
        LocatorAttachmentSpec(clean_id, (11.0, -10.0, 0.0), (0.0, 0.0, 1.0), "left", 2.0, 3.0, 2.7),
        LocatorAttachmentSpec("LOC_43", (-11.0, -10.0, 0.0), (0.0, 0.0, 1.0), "right", 2.0, 3.0, 2.7),
    ]
    qc = evaluate_overdenture_locator_qc(
        atts, arch_frame=_mand_frame(), thresholds=_base_thresholds(), case_id=clean_id
    )
    assert qc.status == "PASS" and qc.case_id == clean_id
    diag = overdenture_locator_diagnostics([qc], case_tag=clean_id)
    assert diag["status"] == "PASS" and diag["passed"] is True
    assert diag["case_tag"] == clean_id
    assert diag["cases"][0]["case_id"] == clean_id
    assert diag["phi_free"] is True
    json.dumps(diag, allow_nan=False, ensure_ascii=False)


# =============================================================================
# 8. ReviewGraph Immutability, Chairside Safety Flags & Zero Duplicated Regexes
# =============================================================================


def test_14_review_graph_immutability_safety_flags_and_canonical_guard_reuse() -> None:
    rg = ReviewGraph()
    rg.add(Artifact("cbct_vol", "volume"))
    rg.add(Artifact("ovd_plan", "plan", depends_on=["cbct_vol"]))
    snap_before = deepcopy((rg.a, rg.log))

    qc_pass = evaluate_overdenture_locator_qc(
        _mand2_pass_attachments(),
        arch_frame=_mand_frame(),
        thresholds=_base_thresholds(),
        case_id="OVD-MAND-2",
    )
    qc_max = evaluate_overdenture_locator_qc(
        _max4_pass_attachments(),
        arch_frame=_max_frame(),
        thresholds=_base_thresholds(min_attachment_count=4, max_inter_attachment_span_mm=45.0),
        case_id="OVD-MAX-4",
    )
    diag = overdenture_locator_diagnostics([qc_pass, qc_max], case_tag="case_dual_ovd", review_graph=rg)
    assert diag["overall_status"] == "PASS" and diag["status"] == "PASS" and diag["passed"] is True
    assert diag["n_cases"] == 2 and diag["n_passed"] == 2 and diag["n_failed"] == 0
    assert diag["blocking_reasons"] == []
    assert diag["evidence_tier"] == "ESTIMATED"
    assert diag["review_mode"] == "draft_ai"
    assert diag["requires_doctor_confirmation"] is True
    assert diag["approval"] == "not_approved"
    assert diag["phi_free"] is True
    assert diag["not_for_clinical_use"] is True
    assert diag["review_graph_attached"] is True
    assert diag["review_graph_mutated"] is False
    json.dumps(diag, allow_nan=False, ensure_ascii=False)

    # Mixed [PASS, FAIL] aggregates worst-case metrics and returns FAIL with canonical blocking reasons
    qc_fail_wall = evaluate_overdenture_locator_qc(
        _mand2_pass_attachments(),
        arch_frame=_mand_frame(available_flange_half_width_mm=3.5),
        thresholds=_base_thresholds(min_housing_flange_wall_mm=1.5),
        case_id="OVD-MIX-FAIL",
    )
    diag_mix = overdenture_locator_diagnostics([qc_pass, qc_fail_wall], case_tag="case_mixed", review_graph=rg)
    assert diag_mix["overall_status"] == "FAIL" and diag_mix["passed"] is False
    assert diag_mix["n_cases"] == 2 and diag_mix["n_passed"] == 1 and diag_mix["n_failed"] == 1
    assert diag_mix["blocking_reasons"] == ["HOUSING_FLANGE_WALL_TOO_THIN"]
    # Wave20 P1-2 tilt-aware worst-case reach at 5 deg: 3.5 - (5.0 * sin(5) + 2.7 * cos(5)) mm
    assert diag_mix["summary"]["min_housing_flange_wall_mm"] == pytest.approx(
        3.5 - (5.0 * math.sin(math.radians(5.0)) + 2.7 * math.cos(math.radians(5.0))), abs=1e-13
    )
    json.dumps(diag_mix, allow_nan=False, ensure_ascii=False)

    # Empty qc_results fails closed (never PASS)
    diag_empty = overdenture_locator_diagnostics([], case_tag="case_empty", review_graph=rg)
    assert diag_empty["status"] == "FAIL" and diag_empty["passed"] is False
    assert diag_empty["blocking_reasons"] == ["INSUFFICIENT_ATTACHMENTS"]

    # ReviewGraph 100% untouched
    assert (rg.a, rg.log) == snap_before
    assert rg.can_render("ovd_plan") is False
    with pytest.raises(ReviewError):
        rg.transition("ovd_plan", "under_review", by="ai_agent")

    # Reject non-ReviewGraph object
    with pytest.raises(OverdentureLocatorStepError):
        overdenture_locator_diagnostics([qc_pass], review_graph={"fake": True})

    # Verify exact 9-code closed failure enum and zero duplicated regexes in both modules
    assert OVERDENTURE_LOCATOR_FAILURE_REASONS == (
        "INSUFFICIENT_ATTACHMENTS",
        "MISSING_BILATERAL_RETENTION",
        "INDIVIDUAL_DIVERGENCE_EXCEEDED",
        "PAIRWISE_DIVERGENCE_EXCEEDED",
        "INTER_ATTACHMENT_SPAN_OUT_OF_RANGE",
        "HINGE_LINE_ASYMMETRY_EXCEEDED",
        "PLATFORM_HEIGHT_STEP_EXCEEDED",
        "INSUFFICIENT_HOUSING_VERTICAL_SPACE",
        "HOUSING_FLANGE_WALL_TOO_THIN",
    )
    assert "re" not in ovd_mod.__dict__
    core_src = (_REPO_ROOT / "ivn" / "overdenture_locator_qc.py").read_text(encoding="utf-8")
    step_src = (_SLICER_LIB_PARENT / "ImplantVNLib" / "logic" / "overdenture_locator_step.py").read_text(
        encoding="utf-8"
    )
    assert "import re" not in core_src and "import re" not in step_src
    assert "from ivn.phi_f06_guard import" in core_src and "from ivn.phi_f06_guard import" in step_src


# =============================================================================
# 9. Real Anonymized BlueSky Demo Bundles Smoke (real_lower & real_upper)
# =============================================================================


@pytest.mark.parametrize("case_key", ["real_lower", "real_upper"])
def test_15_real_lower_and_real_upper_overdenture_locator_smoke(case_key: str) -> None:
    try:
        from ImplantVNLib.logic.real_sample import RealSampleError, get_real_bundle
    except ModuleNotFoundError as exc:
        if exc.name == "pydicom":
            pytest.skip("pydicom / real demo bundles unavailable in sandbox environment")
        raise

    try:
        bundle = get_real_bundle(case_key)
    except RealSampleError as exc:
        pytest.skip(f"real_lower/real_upper demo bundle unavailable in sandbox: {exc}")

    ios_mesh = bundle.meshes[0] if case_key == "real_lower" else max(bundle.meshes, key=lambda m: len(m.faces))
    verts = np.asarray(ios_mesh.vertices_lps, dtype=np.float64)
    assert len(verts) >= 1000

    # Derive real CBCT_LPS arch coordinates directly from the loaded IOS mesh
    cx, cy, cz = (float(v) for v in np.median(verts, axis=0))
    x_p15, x_p85 = (float(v) for v in np.percentile(verts[:, 0], [15.0, 85.0]))
    y_p20 = float(np.percentile(verts[:, 1], 20.0))
    half_span = min(14.0, max(7.0, 0.35 * (x_p85 - x_p15)))
    occ_sign = 1.0 if case_key == "real_lower" else -1.0

    frame = OverdentureArchFrameSpec(
        origin_lps=(cx, cy, cz),
        anterior_dir_lps=(0.0, -1.0, 0.0),
        occlusal_normal_lps=(0.0, 0.0, occ_sign),
        opposing_occlusal_plane_offset_mm=11.0,
        available_flange_half_width_mm=4.8,
    )
    thresholds = _base_thresholds(
        min_attachment_count=2,
        max_individual_divergence_deg=20.0,
        max_pairwise_divergence_deg=40.0,
        min_inter_attachment_span_mm=10.0,
        max_inter_attachment_span_mm=45.0,
        max_hinge_line_tilt_deg=10.0,
        max_platform_height_step_mm=2.0,
        min_acrylic_overhead_clearance_mm=2.5,
        min_housing_flange_wall_mm=1.5,
    )

    atts_pass = [
        LocatorAttachmentSpec(
            site_id=f"{case_key}_L",
            platform_lps=(cx + half_span, y_p20, cz),
            axis_apical_to_coronal_lps=_tilt_z_in_xz(6.0, sign_z=occ_sign),
            side="left",
            cuff_height_mm=2.0,
            housing_height_mm=3.0,
            housing_outer_radius_mm=2.7,
            attachment_kind="locator_stud",
        ),
        LocatorAttachmentSpec(
            site_id=f"{case_key}_R",
            platform_lps=(cx - half_span, y_p20, cz),
            axis_apical_to_coronal_lps=_tilt_z_in_xz(-6.0, sign_z=occ_sign),
            side="right",
            cuff_height_mm=2.0,
            housing_height_mm=3.0,
            housing_outer_radius_mm=2.7,
            attachment_kind="locator_stud",
        ),
    ]
    qc_pass = evaluate_overdenture_locator_qc(
        atts_pass, arch_frame=frame, thresholds=thresholds, case_id=f"OVD-{case_key.upper()}"
    )
    assert qc_pass.status == "PASS" and qc_pass.passed is True and qc_pass.failure_reasons == ()
    assert qc_pass.min_pairwise_span_mm == pytest.approx(2.0 * half_span, abs=1e-11)
    assert qc_pass.max_individual_divergence_deg == pytest.approx(6.0, abs=1e-11)

    # Divergent & skewed layout on the same real arch -> FAIL
    atts_fail = [
        LocatorAttachmentSpec(
            site_id=f"{case_key}_L",
            platform_lps=(cx + half_span, y_p20 - 12.0, cz),
            axis_apical_to_coronal_lps=_tilt_z_in_xz(24.0, sign_z=occ_sign),
            side="left",
            cuff_height_mm=2.0,
            housing_height_mm=3.0,
            housing_outer_radius_mm=2.7,
        ),
        LocatorAttachmentSpec(
            site_id=f"{case_key}_R",
            platform_lps=(cx - half_span, y_p20, cz),
            axis_apical_to_coronal_lps=_tilt_z_in_xz(-24.0, sign_z=occ_sign),
            side="right",
            cuff_height_mm=2.0,
            housing_height_mm=3.0,
            housing_outer_radius_mm=2.7,
        ),
    ]
    qc_fail = evaluate_overdenture_locator_qc(
        atts_fail, arch_frame=frame, thresholds=thresholds, case_id=f"OVD-{case_key.upper()}-FAIL"
    )
    assert qc_fail.status == "FAIL"
    assert "INDIVIDUAL_DIVERGENCE_EXCEEDED" in qc_fail.failure_reasons
    assert "PAIRWISE_DIVERGENCE_EXCEEDED" in qc_fail.failure_reasons
    assert "HINGE_LINE_ASYMMETRY_EXCEEDED" in qc_fail.failure_reasons

    # SE(3) 1000 mm invariance on real CBCT_LPS coordinates
    rot, trans = _random_se3(14850 if case_key == "real_lower" else 14851, t_norm=1000.0)
    frame_r = OverdentureArchFrameSpec(
        origin_lps=_apply_se3_pt(rot, trans, frame.origin_lps),
        anterior_dir_lps=_apply_se3_vec(rot, frame.anterior_dir_lps),
        occlusal_normal_lps=_apply_se3_vec(rot, frame.occlusal_normal_lps),
        opposing_occlusal_plane_offset_mm=frame.opposing_occlusal_plane_offset_mm,
        available_flange_half_width_mm=frame.available_flange_half_width_mm,
    )
    atts_pass_r = [
        LocatorAttachmentSpec(
            a.site_id,
            _apply_se3_pt(rot, trans, a.platform_lps),
            _apply_se3_vec(rot, a.axis_apical_to_coronal_lps),
            a.side,
            a.cuff_height_mm,
            a.housing_height_mm,
            a.housing_outer_radius_mm,
            a.attachment_kind,
        )
        for a in atts_pass
    ]
    qc_pass_r = evaluate_overdenture_locator_qc(
        atts_pass_r, arch_frame=frame_r, thresholds=thresholds, case_id=f"OVD-{case_key.upper()}"
    )
    assert qc_pass_r.status == "PASS"
    assert abs(qc_pass_r.max_individual_divergence_deg - qc_pass.max_individual_divergence_deg) < 1e-11  # type: ignore[operator]
    assert abs(qc_pass_r.min_pairwise_span_mm - qc_pass.min_pairwise_span_mm) < 1e-11  # type: ignore[operator]
    assert abs(qc_pass_r.hinge_line_tilt_deg - qc_pass.hinge_line_tilt_deg) < 1e-11  # type: ignore[operator]

    rg = ReviewGraph()
    rg.add(Artifact(f"{case_key}_ovd", "plan"))
    snap = deepcopy((rg.a, rg.log))
    diag = overdenture_locator_diagnostics([qc_pass], case_tag=case_key, review_graph=rg)
    assert diag["status"] == "PASS" and diag["passed"] is True
    assert diag["evidence_tier"] == "ESTIMATED"
    assert diag["review_mode"] == "draft_ai"
    assert diag["requires_doctor_confirmation"] is True
    assert diag["phi_free"] is True
    assert (rg.a, rg.log) == snap
    json.dumps(diag, allow_nan=False, ensure_ascii=False)


# =============================================================================
# 10. Brute-Force S^2 Optimality, Tiny-Angle Stability, Great-Circle & Multi-Failure Order
# =============================================================================


def test_16_minimax_fibonacci_optimality_great_circle_and_multi_failure_ordering() -> None:
    # (a) 4 asymmetric non-coplanar axes where 3 define the active cap and 1 is strictly interior.
    # Verify against 2500-point Fibonacci hemisphere search that solved minimax axis is globally optimal.
    axes_raw = [
        _tilt_cone(18.0, 15.0),
        _tilt_cone(16.0, 130.0),
        _tilt_cone(19.0, 255.0),
        _tilt_cone(4.0, 45.0),  # strictly interior
    ]
    atts = [
        LocatorAttachmentSpec("F_L1", (10.0, -12.0, 0.0), axes_raw[0], "left", 2.0, 3.0, 2.5),
        LocatorAttachmentSpec("F_L2", (18.0, 0.0, 0.0), axes_raw[1], "left", 2.0, 3.0, 2.5),
        LocatorAttachmentSpec("F_R1", (-10.0, -12.0, 0.0), axes_raw[2], "right", 2.0, 3.0, 2.5),
        LocatorAttachmentSpec("F_R2", (-18.0, 0.0, 0.0), axes_raw[3], "right", 2.0, 3.0, 2.5),
    ]
    th = _base_thresholds(min_attachment_count=4, max_inter_attachment_span_mm=45.0)
    qc = evaluate_overdenture_locator_qc(atts, arch_frame=_mand_frame(), thresholds=th, case_id="OVD-FIB")
    assert qc.status == "PASS" and qc.max_individual_divergence_deg is not None
    solved_deg = qc.max_individual_divergence_deg

    # Brute-force 2500-point Fibonacci lattice over upper hemisphere S^2_+
    u_arr = np.asarray([a.axis_apical_to_coronal_lps for a in qc.attachments], dtype=np.float64)
    n_pts = 2500
    golden = (1.0 + math.sqrt(5.0)) / 2.0
    idx = np.arange(n_pts, dtype=np.float64)
    z = (idx + 0.5) / n_pts  # in (0, 1) -> upper hemisphere
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    phi = 2.0 * math.pi * idx / golden
    grid = np.column_stack([r * np.cos(phi), r * np.sin(phi), z])
    dots = np.clip(grid @ u_arr.T, -1.0, 1.0)
    max_angles_deg = np.degrees(np.max(np.arccos(dots), axis=1))
    best_grid_deg = float(np.min(max_angles_deg))
    assert solved_deg <= best_grid_deg + 1e-12

    # (b) Tiny 1e-4 deg equilateral 3-point cap -> Newton refinement preserves < 1e-12 deg accuracy
    atts_tiny = [
        LocatorAttachmentSpec("T_L", (11.0, -10.0, 0.0), _tilt_cone(1e-4, 0.0), "left", 2.0, 3.0, 2.5),
        LocatorAttachmentSpec("T_R", (-11.0, -10.0, 0.0), _tilt_cone(1e-4, 120.0), "right", 2.0, 3.0, 2.5),
        LocatorAttachmentSpec("T_M", (0.0, -16.0, 0.0), _tilt_cone(1e-4, 240.0), "midline", 2.0, 3.0, 2.5),
    ]
    qc_tiny = evaluate_overdenture_locator_qc(
        atts_tiny,
        arch_frame=_mand_frame(),
        thresholds=_base_thresholds(min_inter_attachment_span_mm=5.0, max_inter_attachment_span_mm=40.0),
        case_id="OVD-TINY",
    )
    assert qc_tiny.status == "PASS"
    assert qc_tiny.max_individual_divergence_deg == pytest.approx(1e-4, abs=1e-12)

    # (c) 3 coplanar axes spaced 120 deg apart on a great circle (half-angle = 90 deg) -> fail closed
    atts_eq = [
        LocatorAttachmentSpec("E_1", (11.0, -10.0, 0.0), _tilt_cone(90.0, 0.0), "left", 2.0, 3.0, 2.5),
        LocatorAttachmentSpec("E_2", (-11.0, -10.0, 0.0), _tilt_cone(90.0, 120.0), "right", 2.0, 3.0, 2.5),
        LocatorAttachmentSpec("E_3", (0.0, -16.0, 0.0), _tilt_cone(90.0, 240.0), "midline", 2.0, 3.0, 2.5),
    ]
    with pytest.raises(OverdentureLocatorError):
        evaluate_overdenture_locator_qc(atts_eq, arch_frame=_mand_frame(), thresholds=_base_thresholds())

    # (d) Simultaneous multi-failure triggers canonical enum ordering without duplicates
    atts_all_bad = [
        LocatorAttachmentSpec("B_L", (2.0, -20.0, 0.0), _tilt_z_in_xz(30.0), "left", 3.0, 3.5, 3.5),
        LocatorAttachmentSpec("B_R", (-2.0, -10.0, 3.0), _tilt_z_in_xz(-30.0), "right", 3.0, 3.5, 3.5),
    ]
    qc_all = evaluate_overdenture_locator_qc(
        atts_all_bad,
        arch_frame=_mand_frame(opposing_occlusal_plane_offset_mm=7.0, available_flange_half_width_mm=4.0),
        thresholds=_base_thresholds(min_attachment_count=4, min_inter_attachment_span_mm=15.0),
        case_id="OVD-ALL-BAD",
    )
    assert qc_all.status == "FAIL" and qc_all.passed is False
    assert qc_all.failure_reasons == (
        "INSUFFICIENT_ATTACHMENTS",
        "INDIVIDUAL_DIVERGENCE_EXCEEDED",
        "PAIRWISE_DIVERGENCE_EXCEEDED",
        "INTER_ATTACHMENT_SPAN_OUT_OF_RANGE",
        "HINGE_LINE_ASYMMETRY_EXCEEDED",
        "PLATFORM_HEIGHT_STEP_EXCEEDED",
        "INSUFFICIENT_HOUSING_VERTICAL_SPACE",
        "HOUSING_FLANGE_WALL_TOO_THIN",
    )
    diag_all = overdenture_locator_diagnostics([qc_all], case_tag="OVD-ALL-BAD")
    assert diag_all["status"] == "FAIL" and diag_all["blocking_reasons"] == list(qc_all.failure_reasons)
