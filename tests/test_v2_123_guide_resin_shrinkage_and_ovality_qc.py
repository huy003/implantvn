"""V2-123 (BSP-M6-01 / BSP-M6-04) — SLA/DLP Surgical Guide Anisotropic Resin Shrinkage
Compensation, Sleeve-Fit Preservation & Cross-Arch Span Distortion QC Test Suite.

Covers:
1. Analytical isotropic & anisotropic XY/Z shrinkage PASS/FAIL (0 deg, 45 deg, 90 deg, general tilt),
   linear map F, analytical inverse F^{-1} (residual < 1e-12), volume conservation, and brute-force
   720-point numerical cross-section verification.
2. 45-degree tilted sleeve ovality & angular axis drift FAIL -> precompensated=True restores exact
   cross-arch span & zero shrinkage ovality/angle drift while preserving constant-mm cure-bleed check
   (both isotropic and anisotropic bleed, negative washout erosion, and occluded bore fail-closed).
3. Cross-arch 50 mm bilateral & multi-sleeve span shrinkage FAIL -> precompensated PASS.
4. Post-cure thin wall FAIL (shrinkage & two-sided washout erosion; positive over-cure flash never
   credited as structural thickness).
5. Empty sleeve set fail-closed (FAIL, EMPTY_SLEEVE_SET, None metrics, never 0.0 / safe).
6. ULP-safe boundary comparison & SE(3) 1000 mm invariance (< 1e-11 across 20 seeds) + sign-flip
   invariance of build normal and sleeve axis.
7. 1e200 & 1e-320 direction norm safety, numeric/container hardening (NaN/Inf/10**400/bool/EvilFloat/
   EvilInt/EvilList/UserList/duplicate site_id/overflow).
8. Tamper-proof & monkeypatch-proof diagnostics (forged PASS, threshold nudge, dropped sleeve, EvilStr
   values & __dict__ keys, @property subclass & class descriptor injection, monkeypatched validate &
   phi_f06_guard).
9. Zero-echo PHI / DICOM / F06 / homoglyph / path / digit-run rejection + clean ASCII & UTF-8
   Vietnamese allowlist across all identifiers & diagnostics payload.
10. ReviewGraph immutability & chairside safety invariants (ESTIMATED / draft_ai /
    requires_doctor_confirmation=True / printer_calibration_verified=False / allow_nan=False JSON).
11. Real anonymized BlueSky demo bundles smoke test (real_lower & real_upper).
"""
from __future__ import annotations

from collections import UserList, deque
from copy import deepcopy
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

import ivn.guide_shrinkage_qc as gs_mod
import ivn.phi_f06_guard as guard_mod
from ivn.guide_shrinkage_qc import (
    GuidePrintToleranceThresholds,
    GuideResinShrinkageQC,
    GuideShrinkageError,
    ResinShrinkageModelSpec,
    SHRINKAGE_QC_FAILURE_REASONS,
    SleeveBorePrintSpec,
    SleeveShrinkageMeasurement,
    compute_inverse_shrinkage_compensation_matrix,
    evaluate_guide_resin_shrinkage_qc,
    predict_cured_geometry_transform,
)
from ivn.review import Artifact, ReviewError, ReviewGraph

try:
    from ImplantVNLib.logic.guide_shrinkage_step import (
        GuideShrinkageStepError,
        guide_resin_shrinkage_diagnostics,
    )
except ModuleNotFoundError as _exc:
    if _exc.name != "pydicom":
        raise
    import importlib.util as _ilu

    _step_path = _SLICER_LIB_PARENT / "ImplantVNLib" / "logic" / "guide_shrinkage_step.py"
    _step_spec = _ilu.spec_from_file_location("guide_shrinkage_step_standalone", _step_path)
    assert _step_spec is not None and _step_spec.loader is not None
    _step_mod = _ilu.module_from_spec(_step_spec)
    _step_spec.loader.exec_module(_step_mod)
    GuideShrinkageStepError = _step_mod.GuideShrinkageStepError
    guide_resin_shrinkage_diagnostics = _step_mod.guide_resin_shrinkage_diagnostics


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


def _apply_se3_point(rot: np.ndarray, trans: np.ndarray, pt: Tuple[float, float, float]) -> Tuple[float, float, float]:
    out = rot @ np.asarray(pt, dtype=np.float64) + trans
    return (float(out[0]), float(out[1]), float(out[2]))


def _apply_se3_vec(rot: np.ndarray, vec: Tuple[float, float, float]) -> Tuple[float, float, float]:
    out = rot @ np.asarray(vec, dtype=np.float64)
    return (float(out[0]), float(out[1]), float(out[2]))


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


def _base_thresholds(**overrides: Any) -> GuidePrintToleranceThresholds:
    kw: dict[str, Any] = {
        "max_sleeve_bore_radial_error_mm": 0.08,
        "max_sleeve_bore_ovality_mm": 0.05,
        "max_cross_arch_span_drift_mm": 0.20,
        "min_post_cure_wall_thickness_mm": 1.50,
        "max_angular_axis_drift_deg": 0.50,
    }
    kw.update(overrides)
    return GuidePrintToleranceThresholds(**kw)


def _base_model(**overrides: Any) -> ResinShrinkageModelSpec:
    kw: dict[str, Any] = {
        "resin_profile_id": "SLA_GUIDE_TEST_01",
        "xy_shrinkage_percent": 0.5,
        "z_shrinkage_percent": 2.5,
        "xy_cure_bleed_mm": 0.02,
        "z_cure_bleed_mm": 0.02,
        "build_normal_lps": (0.0, 0.0, 1.0),
    }
    kw.update(overrides)
    return ResinShrinkageModelSpec(**kw)


def _base_sleeve(**overrides: Any) -> SleeveBorePrintSpec:
    kw: dict[str, Any] = {
        "site_id": "SITE_46",
        "center_lps": (0.0, 0.0, 0.0),
        "axis_lps": (0.0, 0.0, 1.0),
        "nominal_bore_radius_mm": 2.5,
        "nominal_wall_thickness_mm": 2.0,
    }
    kw.update(overrides)
    return SleeveBorePrintSpec(**kw)


# =============================================================================
# 1. Exact Linear Contraction Map F, Inverse F^{-1}, and Volume Conservation
# =============================================================================


def test_01_transform_and_inverse_exact_identity_and_se3_equivariance() -> None:
    spec = ResinShrinkageModelSpec(
        resin_profile_id="RESIN_ANISO_A1",
        xy_shrinkage_percent=0.8,
        z_shrinkage_percent=3.2,
        xy_cure_bleed_mm=0.03,
        z_cure_bleed_mm=0.05,
        build_normal_lps=(1.0, 2.0, 3.0),
    )
    anchor = (12.5, -34.0, 56.25)
    t_mat = predict_cured_geometry_transform(spec, anchor)
    f_mat = t_mat[:3, :3]
    f_inv = compute_inverse_shrinkage_compensation_matrix(spec)

    assert t_mat.shape == (4, 4) and t_mat.dtype == np.float64
    assert f_inv.shape == (3, 3) and f_inv.dtype == np.float64
    assert np.allclose(t_mat[3], [0.0, 0.0, 0.0, 1.0], atol=0.0)

    # Exact F @ F^{-1} = I and F^{-1} @ F = I (< 1e-12, actually ~1e-15)
    assert float(np.max(np.abs(f_mat @ f_inv - np.eye(3)))) < 1e-12
    assert float(np.max(np.abs(f_inv @ f_mat - np.eye(3)))) < 1e-12

    # Exact determinant = (1 - s_xy)^2 * (1 - s_z)
    lam_xy = 1.0 - 0.008
    lam_z = 1.0 - 0.032
    assert np.linalg.det(f_mat) == pytest.approx(lam_xy * lam_xy * lam_z, abs=1e-14)

    # Anchor is an exact fixed point of T
    anchor_h = np.array([anchor[0], anchor[1], anchor[2], 1.0], dtype=np.float64)
    assert np.allclose((t_mat @ anchor_h)[:3], anchor, atol=1e-13)

    # Inverse affine pre-compensation around anchor restores any 3D point identically
    t_pre = np.eye(4, dtype=np.float64)
    t_pre[:3, :3] = f_inv
    t_pre[:3, 3] = (np.eye(3) - f_inv) @ np.asarray(anchor, dtype=np.float64)
    assert float(np.max(np.abs(t_mat @ t_pre - np.eye(4)))) < 1e-12

    # SE(3) 1000 mm equivariance of both T and F^{-1}
    rot, trans = _random_se3(12301, t_norm=1000.0)
    spec_r = ResinShrinkageModelSpec(
        resin_profile_id=spec.resin_profile_id,
        xy_shrinkage_percent=spec.xy_shrinkage_percent,
        z_shrinkage_percent=spec.z_shrinkage_percent,
        xy_cure_bleed_mm=spec.xy_cure_bleed_mm,
        z_cure_bleed_mm=spec.z_cure_bleed_mm,
        build_normal_lps=_apply_se3_vec(rot, spec.build_normal_lps),
    )
    anchor_r = _apply_se3_point(rot, trans, anchor)
    t_r = predict_cured_geometry_transform(spec_r, anchor_r)
    f_inv_r = compute_inverse_shrinkage_compensation_matrix(spec_r)

    assert float(np.max(np.abs(t_r[:3, :3] - rot @ f_mat @ rot.T))) < 1e-14
    assert float(np.max(np.abs(f_inv_r - rot @ f_inv @ rot.T))) < 1e-14

    test_pt = np.array([42.0, -18.5, 9.25], dtype=np.float64)
    cured_world = rot @ (t_mat[:3, :3] @ test_pt + t_mat[:3, 3]) + trans
    pt_r = rot @ test_pt + trans
    cured_r = t_r[:3, :3] @ pt_r + t_r[:3, 3]
    assert float(np.linalg.norm(cured_world - cured_r)) < 1e-11


def test_02_analytic_zero_shrinkage_and_isotropic_shrinkage_pass_fail() -> None:
    # (a) Zero shrinkage & zero bleed -> exact zero errors, PASS
    m_zero = _base_model(xy_shrinkage_percent=0.0, z_shrinkage_percent=0.0, xy_cure_bleed_mm=0.0, z_cure_bleed_mm=0.0)
    s1 = _base_sleeve(site_id="SITE_36", center_lps=(-20.0, 0.0, 0.0), axis_lps=(0.6, 0.0, 0.8))
    s2 = _base_sleeve(site_id="SITE_46", center_lps=(20.0, 0.0, 0.0), axis_lps=(0.0, 0.6, 0.8))
    th_strict = _base_thresholds(
        max_sleeve_bore_radial_error_mm=0.0,
        max_sleeve_bore_ovality_mm=0.0,
        max_cross_arch_span_drift_mm=0.0,
        min_post_cure_wall_thickness_mm=2.0,
        max_angular_axis_drift_deg=0.0,
    )
    qc_zero = evaluate_guide_resin_shrinkage_qc([s1, s2], model_spec=m_zero, thresholds=th_strict)
    assert qc_zero.status == "PASS" and qc_zero.passed is True and qc_zero.failure_reasons == ()
    assert qc_zero.max_bore_radial_error_mm == 0.0
    assert qc_zero.max_bore_ovality_mm == 0.0
    assert qc_zero.max_cross_arch_span_drift_mm == 0.0
    assert qc_zero.min_post_cure_wall_thickness_mm == pytest.approx(2.0, abs=1e-15)
    assert qc_zero.max_angular_axis_drift_deg == 0.0
    assert qc_zero.max_nominal_cross_arch_span_mm == pytest.approx(40.0, abs=1e-14)
    assert qc_zero.n_sleeves == 2 and qc_zero.n_pairs == 1

    # (b) Isotropic 1.0% shrinkage at arbitrary 36.87 deg tilt: circular (ovality=0), zero axis drift
    m_iso = _base_model(xy_shrinkage_percent=1.0, z_shrinkage_percent=1.0, xy_cure_bleed_mm=0.0, z_cure_bleed_mm=0.0)
    qc_iso_pass = evaluate_guide_resin_shrinkage_qc(
        [s1],
        model_spec=m_iso,
        thresholds=_base_thresholds(
            max_sleeve_bore_radial_error_mm=0.03,  # exact = 2.5 * 0.01 = 0.025 mm <= 0.03
            max_sleeve_bore_ovality_mm=0.0,
            max_cross_arch_span_drift_mm=0.0,
            min_post_cure_wall_thickness_mm=1.95,  # exact = 2.0 * 0.99 = 1.98 mm >= 1.95
            max_angular_axis_drift_deg=0.0,
        ),
    )
    assert qc_iso_pass.status == "PASS" and qc_iso_pass.passed is True
    assert qc_iso_pass.max_bore_radial_error_mm == pytest.approx(0.025, abs=1e-14)
    assert qc_iso_pass.max_bore_ovality_mm == pytest.approx(0.0, abs=1e-15)
    assert qc_iso_pass.max_angular_axis_drift_deg == pytest.approx(0.0, abs=1e-15)
    assert qc_iso_pass.min_post_cure_wall_thickness_mm == pytest.approx(1.98, abs=1e-14)
    assert qc_iso_pass.n_pairs == 0 and qc_iso_pass.max_cross_arch_span_drift_mm == 0.0

    # Same isotropic shrinkage with tighter radial bore fit threshold -> FAIL
    qc_iso_fail = evaluate_guide_resin_shrinkage_qc(
        [s1],
        model_spec=m_iso,
        thresholds=_base_thresholds(max_sleeve_bore_radial_error_mm=0.02),
    )
    assert qc_iso_fail.status == "FAIL" and qc_iso_fail.passed is False
    assert qc_iso_fail.failure_reasons == ("SLEEVE_BORE_SHRINKAGE_OUT_OF_TOLERANCE",)


def test_03_brute_force_720_azimuth_cross_section_and_volume_conservation() -> None:
    """Independently transform a 720-point nominal cylinder by F, project onto cured normal plane,
    and verify exact analytical semi-axes, ovality, axis drift, and det(F) volume conservation."""
    spec = _base_model(
        xy_shrinkage_percent=1.2,
        z_shrinkage_percent=5.4,
        xy_cure_bleed_mm=0.0,
        z_cure_bleed_mm=0.0,
        build_normal_lps=(0.2, -0.3, 0.9327379053088815),
    )
    r0 = 2.6
    u_raw = np.array([0.7, 0.4, 0.5916079783099616], dtype=np.float64)
    u_hat = u_raw / np.linalg.norm(u_raw)
    sl = _base_sleeve(site_id="SITE_16", axis_lps=tuple(u_hat.tolist()), nominal_bore_radius_mm=r0)

    qc = evaluate_guide_resin_shrinkage_qc(
        [sl],
        model_spec=spec,
        thresholds=_base_thresholds(
            max_sleeve_bore_radial_error_mm=1.0,
            max_sleeve_bore_ovality_mm=1.0,
            max_angular_axis_drift_deg=10.0,
        ),
    )
    pm = qc.per_sleeve[0]
    f_mat = predict_cured_geometry_transform(spec, (0.0, 0.0, 0.0))[:3, :3]

    # Build arbitrary orthonormal frame (e1, e2, u_hat) for nominal cylinder cross-section
    ref = np.array([1.0, 0.0, 0.0]) if abs(u_hat[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(u_hat, ref)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u_hat, e1)

    cured_v = f_mat @ u_hat
    cured_u = cured_v / np.linalg.norm(cured_v)
    assert np.allclose(pm.cured_axis_lps, cured_u, atol=1e-14)

    # Transform 720 circumferential points on the nominal cylinder and project perpendicular to cured_u
    phis = np.linspace(0.0, 2.0 * math.pi, 720, endpoint=False)
    pts_nom = r0 * (np.outer(np.cos(phis), e1) + np.outer(np.sin(phis), e2))
    pts_cured = pts_nom @ f_mat.T
    proj_perp = pts_cured - np.outer(pts_cured @ cured_u, cured_u)
    radii = np.linalg.norm(proj_perp, axis=1)

    assert pm.cured_bore_min_radius_mm == pytest.approx(float(radii.min()), abs=1e-5)
    assert pm.cured_bore_max_radius_mm == pytest.approx(float(radii.max()), abs=1e-5)
    assert pm.bore_ovality_mm == pytest.approx(2.0 * (float(radii.max()) - float(radii.min())), abs=1e-5)

    # Exact volume conservation: pi * a_min * a_max * ||F u|| == det(F) * pi * r0^2
    vol_lhs = math.pi * pm.cured_bore_min_radius_mm * pm.cured_bore_max_radius_mm * float(np.linalg.norm(cured_v))
    vol_rhs = float(np.linalg.det(f_mat)) * math.pi * r0 * r0
    assert vol_lhs == pytest.approx(vol_rhs, rel=1e-13)


# =============================================================================
# 2. 45-Deg Tilted Sleeve Ovality & Angular Drift FAIL -> Precompensated Restore
# =============================================================================


def test_04_45deg_tilted_sleeve_ovality_and_angle_fail_then_precompensated_restores() -> None:
    """45-deg tilted sleeve under anisotropic XY/Z shrinkage turns oval & drifts in angle ->
    precompensated=True restores exact span & 0 ovality/angle drift while preserving cure-bleed check."""
    lam_xy = 1.0 - 0.005  # 0.5% XY shrinkage
    lam_z = 1.0 - 0.040   # 4.0% Z shrinkage
    r0 = 2.5
    bleed = 0.04  # isotropic constant-mm cure bleed

    model = ResinShrinkageModelSpec(
        resin_profile_id="SLA_ANISO_45DEG",
        xy_shrinkage_percent=0.5,
        z_shrinkage_percent=4.0,
        xy_cure_bleed_mm=bleed,
        z_cure_bleed_mm=bleed,
        build_normal_lps=(0.0, 0.0, 1.0),
    )
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    sleeves = [
        SleeveBorePrintSpec("SITE_36", (-25.0, 0.0, 0.0), (inv_sqrt2, 0.0, inv_sqrt2), r0, 2.0),
        SleeveBorePrintSpec("SITE_46", (25.0, 0.0, 0.0), (-inv_sqrt2, 0.0, inv_sqrt2), r0, 2.0),
    ]
    thresholds = GuidePrintToleranceThresholds(
        max_sleeve_bore_radial_error_mm=0.05,  # bleed=0.04 fits when precompensated, fails when uncompensated
        max_sleeve_bore_ovality_mm=0.03,
        max_cross_arch_span_drift_mm=0.10,     # 50 * 0.005 = 0.25 mm > 0.10 mm
        min_post_cure_wall_thickness_mm=1.80,
        max_angular_axis_drift_deg=0.50,
    )

    # Exact closed-form predictions at theta = 45 deg
    rho_45 = math.sqrt(0.5 * (lam_xy * lam_xy + lam_z * lam_z))
    a1_exp = r0 * lam_xy
    a2_exp = r0 * (lam_xy * lam_z) / rho_45
    ovality_exp = 2.0 * abs(a1_exp - a2_exp)
    ang_exp_deg = math.degrees(math.atan2(abs(lam_xy - lam_z), lam_xy + lam_z))
    rad_err_exp = max(abs((a1_exp - bleed) - r0), abs((a2_exp - bleed) - r0))
    span_drift_exp = 50.0 * 0.005  # 0.25 mm

    # Uncompensated: FAIL on bore fit, ovality, cross-arch span, AND angular axis drift!
    qc_raw = evaluate_guide_resin_shrinkage_qc(
        sleeves, model_spec=model, thresholds=thresholds, precompensated=False, guide_id="GDE-45-RAW"
    )
    assert qc_raw.status == "FAIL" and qc_raw.passed is False
    assert qc_raw.max_bore_ovality_mm == pytest.approx(ovality_exp, abs=1e-13)
    assert qc_raw.max_angular_axis_drift_deg == pytest.approx(ang_exp_deg, abs=1e-13)
    assert qc_raw.max_bore_radial_error_mm == pytest.approx(rad_err_exp, abs=1e-13)
    assert qc_raw.max_cross_arch_span_drift_mm == pytest.approx(span_drift_exp, abs=1e-13)
    assert qc_raw.per_sleeve[0].tilt_to_build_normal_deg == pytest.approx(45.0, abs=1e-12)
    assert qc_raw.failure_reasons == (
        "SLEEVE_BORE_SHRINKAGE_OUT_OF_TOLERANCE",
        "SLEEVE_BORE_OVALITY_EXCEEDED",
        "CROSS_ARCH_SPAN_DRIFT_EXCEEDED",
        "SLEEVE_AXIS_ANGULAR_DRIFT_EXCEEDED",
    )

    # Precompensated (F^{-1}): restores exact span=0, ovality=0, angle=0, while bore_radial_error == bleed=0.04 <= 0.05 -> PASS!
    qc_comp = evaluate_guide_resin_shrinkage_qc(
        sleeves, model_spec=model, thresholds=thresholds, precompensated=True, guide_id="GDE-45-COMP"
    )
    assert qc_comp.status == "PASS" and qc_comp.passed is True and qc_comp.failure_reasons == ()
    assert qc_comp.max_cross_arch_span_drift_mm == 0.0
    assert qc_comp.max_bore_ovality_mm == 0.0
    assert qc_comp.max_angular_axis_drift_deg == 0.0
    assert qc_comp.max_bore_radial_error_mm == pytest.approx(bleed, abs=1e-14)
    assert qc_comp.min_post_cure_wall_thickness_mm == pytest.approx(2.0, abs=1e-14)
    assert qc_comp.compensation_residual_norm < 1e-12

    # Precompensated with excessive constant-mm cure bleed (0.12 > 0.05): linear precompensation CANNOT hide cure bleed!
    model_heavy_bleed = ResinShrinkageModelSpec(
        resin_profile_id="SLA_HEAVY_BLEED",
        xy_shrinkage_percent=0.5,
        z_shrinkage_percent=4.0,
        xy_cure_bleed_mm=0.12,
        z_cure_bleed_mm=0.12,
        build_normal_lps=(0.0, 0.0, 1.0),
    )
    qc_bleed_fail = evaluate_guide_resin_shrinkage_qc(
        sleeves, model_spec=model_heavy_bleed, thresholds=thresholds, precompensated=True, guide_id="GDE-45-BLEED"
    )
    assert qc_bleed_fail.status == "FAIL" and qc_bleed_fail.passed is False
    assert qc_bleed_fail.max_cross_arch_span_drift_mm == 0.0
    assert qc_bleed_fail.max_bore_ovality_mm == 0.0
    assert qc_bleed_fail.max_angular_axis_drift_deg == 0.0
    assert qc_bleed_fail.max_bore_radial_error_mm == pytest.approx(0.12, abs=1e-14)
    assert qc_bleed_fail.failure_reasons == ("SLEEVE_BORE_SHRINKAGE_OUT_OF_TOLERANCE",)

    # Precompensated with ANISOTROPIC cure bleed (b_xy=0.02, b_z=0.14): residual ovality = 2*|0.14-0.02|*sin^2(45)=0.12
    model_aniso_bleed = ResinShrinkageModelSpec(
        resin_profile_id="SLA_ANISO_BLEED",
        xy_shrinkage_percent=0.5,
        z_shrinkage_percent=4.0,
        xy_cure_bleed_mm=0.02,
        z_cure_bleed_mm=0.14,
        build_normal_lps=(0.0, 0.0, 1.0),
    )
    qc_aniso_bleed = evaluate_guide_resin_shrinkage_qc(
        sleeves, model_spec=model_aniso_bleed, thresholds=thresholds, precompensated=True, guide_id="GDE-45-ABLEED"
    )
    assert qc_aniso_bleed.status == "FAIL"
    assert qc_aniso_bleed.max_bore_ovality_mm == pytest.approx(0.12, abs=1e-13)
    assert qc_aniso_bleed.max_bore_radial_error_mm == pytest.approx(0.08, abs=1e-13)
    assert qc_aniso_bleed.failure_reasons == (
        "SLEEVE_BORE_SHRINKAGE_OUT_OF_TOLERANCE",
        "SLEEVE_BORE_OVALITY_EXCEEDED",
    )


def test_05_vertical_vs_horizontal_anisotropic_and_occluded_bore_fail_closed() -> None:
    model = _base_model(xy_shrinkage_percent=0.5, z_shrinkage_percent=4.0, xy_cure_bleed_mm=0.0, z_cure_bleed_mm=0.0)
    th = _base_thresholds(max_sleeve_bore_radial_error_mm=0.5, max_sleeve_bore_ovality_mm=0.05)

    # Vertical (0 deg): Z shrinkage affects height only -> bore circular (ovality=0), axis drift=0
    qc_v = evaluate_guide_resin_shrinkage_qc(
        [_base_sleeve(axis_lps=(0.0, 0.0, 1.0), nominal_bore_radius_mm=2.0, nominal_wall_thickness_mm=2.0)],
        model_spec=model,
        thresholds=th,
    )
    assert qc_v.status == "PASS"
    assert qc_v.max_bore_ovality_mm == 0.0
    assert qc_v.max_angular_axis_drift_deg == 0.0
    assert qc_v.max_bore_radial_error_mm == pytest.approx(2.0 * 0.005, abs=1e-14)
    assert qc_v.min_post_cure_wall_thickness_mm == pytest.approx(2.0 * 0.995, abs=1e-14)

    # Horizontal (90 deg): max ovality = 2 * r0 * (0.995 - 0.96) = 0.14 mm -> FAIL ovality, axis drift=0
    qc_h = evaluate_guide_resin_shrinkage_qc(
        [_base_sleeve(axis_lps=(1.0, 0.0, 0.0), nominal_bore_radius_mm=2.0, nominal_wall_thickness_mm=2.0)],
        model_spec=model,
        thresholds=th,
    )
    assert qc_h.status == "FAIL"
    assert qc_h.max_bore_ovality_mm == pytest.approx(2.0 * 2.0 * 0.035, abs=1e-14)
    assert qc_h.max_angular_axis_drift_deg == 0.0
    assert qc_h.min_post_cure_wall_thickness_mm == pytest.approx(2.0 * 0.96, abs=1e-14)
    assert qc_h.failure_reasons == ("SLEEVE_BORE_OVALITY_EXCEEDED",)

    # Completely occluded tiny bore (r0=0.4, bleed=0.6) MUST fail even with giant radial tolerance!
    m_occ = _base_model(xy_shrinkage_percent=0.0, z_shrinkage_percent=0.0, xy_cure_bleed_mm=0.6, z_cure_bleed_mm=0.6)
    qc_occ = evaluate_guide_resin_shrinkage_qc(
        [_base_sleeve(nominal_bore_radius_mm=0.4, nominal_wall_thickness_mm=2.0)],
        model_spec=m_occ,
        thresholds=_base_thresholds(max_sleeve_bore_radial_error_mm=5.0),
    )
    assert qc_occ.status == "FAIL"
    assert qc_occ.per_sleeve[0].bore_occluded is True
    assert qc_occ.per_sleeve[0].cured_bore_min_radius_mm == 0.0
    assert qc_occ.max_bore_radial_error_mm == pytest.approx(0.6, abs=1e-14)
    assert "SLEEVE_BORE_SHRINKAGE_OUT_OF_TOLERANCE" in qc_occ.failure_reasons


# =============================================================================
# 3. Cross-Arch 50 mm Bilateral Span Shrinkage FAIL & Multi-Sleeve Arch
# =============================================================================


def test_06_cross_arch_50mm_bilateral_span_shrinkage_fail_and_precomp_pass() -> None:
    model = _base_model(
        xy_shrinkage_percent=1.0,
        z_shrinkage_percent=1.0,
        xy_cure_bleed_mm=0.0,
        z_cure_bleed_mm=0.0,
        build_normal_lps=(0.0, 0.0, 1.0),
    )
    # Bilateral molar sleeves separated by exactly 50.0 mm across the arch
    sleeves = [
        _base_sleeve(site_id="SITE_36", center_lps=(-25.0, 10.0, 5.0)),
        _base_sleeve(site_id="SITE_46", center_lps=(25.0, 10.0, 5.0)),
        _base_sleeve(site_id="SITE_31", center_lps=(0.0, -15.0, 5.0)),
    ]
    th = _base_thresholds(
        max_sleeve_bore_radial_error_mm=0.05,
        max_sleeve_bore_ovality_mm=0.02,
        max_cross_arch_span_drift_mm=0.20,  # 50 * 0.01 = 0.50 mm > 0.20 mm -> FAIL
        min_post_cure_wall_thickness_mm=1.80,
        max_angular_axis_drift_deg=0.50,
    )
    qc_fail = evaluate_guide_resin_shrinkage_qc(sleeves, model_spec=model, thresholds=th, precompensated=False)
    assert qc_fail.status == "FAIL" and qc_fail.passed is False
    assert qc_fail.n_sleeves == 3 and qc_fail.n_pairs == 3
    assert qc_fail.max_nominal_cross_arch_span_mm == pytest.approx(50.0, abs=1e-13)
    assert qc_fail.max_cross_arch_span_drift_mm == pytest.approx(0.50, abs=1e-13)
    assert qc_fail.failure_reasons == ("CROSS_ARCH_SPAN_DRIFT_EXCEEDED",)

    qc_pass = evaluate_guide_resin_shrinkage_qc(sleeves, model_spec=model, thresholds=th, precompensated=True)
    assert qc_pass.status == "PASS" and qc_pass.passed is True and qc_pass.failure_reasons == ()
    assert qc_pass.max_cross_arch_span_drift_mm == 0.0


# =============================================================================
# 4. Thin Post-Cure Wall FAIL (Shrinkage, Washout Erosion, Conservative Flash)
# =============================================================================


def test_07_thin_post_cure_wall_shrinkage_washout_and_conservative_overcure() -> None:
    # (a) Shrinkage reduces 1.52 mm horizontal sleeve wall under 4% Z shrinkage to 1.4592 < 1.50 -> FAIL
    m_sh = _base_model(xy_shrinkage_percent=0.5, z_shrinkage_percent=4.0, xy_cure_bleed_mm=0.0, z_cure_bleed_mm=0.0)
    sl_thin = _base_sleeve(axis_lps=(1.0, 0.0, 0.0), nominal_bore_radius_mm=2.0, nominal_wall_thickness_mm=1.52)
    th = _base_thresholds(
        max_sleeve_bore_radial_error_mm=0.5,
        max_sleeve_bore_ovality_mm=0.5,
        min_post_cure_wall_thickness_mm=1.50,
    )
    qc_sh = evaluate_guide_resin_shrinkage_qc([sl_thin], model_spec=m_sh, thresholds=th, precompensated=False)
    assert qc_sh.status == "FAIL"
    assert qc_sh.min_post_cure_wall_thickness_mm == pytest.approx(1.52 * 0.96, abs=1e-14)
    assert qc_sh.failure_reasons == ("POST_CURE_WALL_TOO_THIN",)

    # Precompensated restores nominal 1.52 >= 1.50 -> PASS
    qc_sh_ok = evaluate_guide_resin_shrinkage_qc([sl_thin], model_spec=m_sh, thresholds=th, precompensated=True)
    assert qc_sh_ok.status == "PASS" and qc_sh_ok.min_post_cure_wall_thickness_mm == pytest.approx(1.52, abs=1e-14)

    # (b) Under-cure / washout erosion (b = -0.15 mm -> 2*0.15 = 0.30 mm wall loss) FAILS even when precompensated!
    m_wash = _base_model(xy_shrinkage_percent=1.0, z_shrinkage_percent=2.0, xy_cure_bleed_mm=-0.15, z_cure_bleed_mm=-0.15)
    qc_wash = evaluate_guide_resin_shrinkage_qc(
        [_base_sleeve(nominal_bore_radius_mm=2.5, nominal_wall_thickness_mm=1.70)],
        model_spec=m_wash,
        thresholds=_base_thresholds(max_sleeve_bore_radial_error_mm=0.5, min_post_cure_wall_thickness_mm=1.50),
        precompensated=True,
    )
    assert qc_wash.status == "FAIL"
    assert qc_wash.min_post_cure_wall_thickness_mm == pytest.approx(1.40, abs=1e-14)
    assert qc_wash.failure_reasons == ("POST_CURE_WALL_TOO_THIN",)

    # (c) Positive over-cure flash (+0.20 mm) NEVER credited as structural wall thickness (stays 1.45 < 1.50 -> FAIL)
    m_flash = _base_model(xy_shrinkage_percent=0.0, z_shrinkage_percent=0.0, xy_cure_bleed_mm=0.20, z_cure_bleed_mm=0.20)
    qc_flash = evaluate_guide_resin_shrinkage_qc(
        [_base_sleeve(nominal_bore_radius_mm=2.5, nominal_wall_thickness_mm=1.45)],
        model_spec=m_flash,
        thresholds=_base_thresholds(max_sleeve_bore_radial_error_mm=0.5, min_post_cure_wall_thickness_mm=1.50),
    )
    assert qc_flash.status == "FAIL"
    assert qc_flash.min_post_cure_wall_thickness_mm == pytest.approx(1.45, abs=1e-14)
    assert qc_flash.failure_reasons == ("POST_CURE_WALL_TOO_THIN",)


# =============================================================================
# 5. Empty Sleeves Fail-Closed
# =============================================================================


def test_08_empty_sleeves_fail_closed_in_core_and_diagnostics() -> None:
    qc = evaluate_guide_resin_shrinkage_qc(
        [],
        model_spec=_base_model(),
        thresholds=_base_thresholds(),
        guide_id="GDE-EMPTY-01",
    )
    assert qc.status == "FAIL"
    assert qc.passed is False
    assert qc.failure_reasons == ("EMPTY_SLEEVE_SET",)
    assert qc.n_sleeves == 0 and qc.n_pairs == 0 and qc.per_sleeve == ()
    assert qc.max_bore_radial_error_mm is None
    assert qc.max_bore_ovality_mm is None
    assert qc.max_cross_arch_span_drift_mm is None
    assert qc.min_post_cure_wall_thickness_mm is None
    assert qc.max_angular_axis_drift_deg is None
    assert qc.max_nominal_cross_arch_span_mm is None

    diag = guide_resin_shrinkage_diagnostics(qc, case_tag="empty_case")
    assert diag["status"] == "FAIL" and diag["passed"] is False
    assert diag["failure_reasons"] == ["EMPTY_SLEEVE_SET"]
    assert all(v is None for v in diag["metrics"].values())
    assert diag["evidence_tier"] == "ESTIMATED"
    assert diag["review_mode"] == "draft_ai"
    assert diag["requires_doctor_confirmation"] is True
    assert diag["printer_calibration_verified"] is False
    assert diag["phi_free"] is True
    json.dumps(diag, allow_nan=False)


# =============================================================================
# 6. SE(3) 1000 mm Invariance (< 1e-11), ULP-Safe Boundary & Sign-Flip Symmetry
# =============================================================================


def test_09_se3_1000mm_invariance_20_seeds_and_ulp_safe_boundary() -> None:
    model = _base_model(
        xy_shrinkage_percent=0.75,
        z_shrinkage_percent=3.25,
        xy_cure_bleed_mm=0.025,
        z_cure_bleed_mm=0.045,
        build_normal_lps=(0.2, -0.1, 0.9746794344808963),
    )
    sleeves = [
        _base_sleeve(site_id="SITE_36", center_lps=(-24.0, 8.0, 2.0), axis_lps=(0.6, 0.2, 0.7745966692414834)),
        _base_sleeve(site_id="SITE_46", center_lps=(26.0, 12.0, -3.0), axis_lps=(-0.5, 0.3, 0.812403840463596)),
        _base_sleeve(site_id="SITE_41", center_lps=(1.0, -18.0, 4.0), axis_lps=(0.1, -0.7, 0.7071067811865476)),
    ]
    base_qc = evaluate_guide_resin_shrinkage_qc(
        sleeves,
        model_spec=model,
        thresholds=_base_thresholds(
            max_sleeve_bore_radial_error_mm=1.0,
            max_sleeve_bore_ovality_mm=1.0,
            max_cross_arch_span_drift_mm=1.0,
            min_post_cure_wall_thickness_mm=1.0,
            max_angular_axis_drift_deg=10.0,
        ),
    )
    # Build exact-boundary thresholds (PASS) and tightly-exceeded thresholds (-1e-6 -> FAIL)
    th_exact = GuidePrintToleranceThresholds(
        max_sleeve_bore_radial_error_mm=base_qc.max_bore_radial_error_mm,  # type: ignore[arg-type]
        max_sleeve_bore_ovality_mm=base_qc.max_bore_ovality_mm,            # type: ignore[arg-type]
        max_cross_arch_span_drift_mm=base_qc.max_cross_arch_span_drift_mm, # type: ignore[arg-type]
        min_post_cure_wall_thickness_mm=base_qc.min_post_cure_wall_thickness_mm,  # type: ignore[arg-type]
        max_angular_axis_drift_deg=base_qc.max_angular_axis_drift_deg,     # type: ignore[arg-type]
    )
    th_tight = GuidePrintToleranceThresholds(
        max_sleeve_bore_radial_error_mm=base_qc.max_bore_radial_error_mm - 1e-6,  # type: ignore[operator]
        max_sleeve_bore_ovality_mm=base_qc.max_bore_ovality_mm - 1e-6,            # type: ignore[operator]
        max_cross_arch_span_drift_mm=base_qc.max_cross_arch_span_drift_mm - 1e-6, # type: ignore[operator]
        min_post_cure_wall_thickness_mm=base_qc.min_post_cure_wall_thickness_mm + 1e-6,  # type: ignore[operator]
        max_angular_axis_drift_deg=base_qc.max_angular_axis_drift_deg - 1e-6,     # type: ignore[operator]
    )

    for seed in range(1, 21):
        rot, trans = _random_se3(seed + 900, t_norm=1000.0)
        m_r = ResinShrinkageModelSpec(
            resin_profile_id=model.resin_profile_id,
            xy_shrinkage_percent=model.xy_shrinkage_percent,
            z_shrinkage_percent=model.z_shrinkage_percent,
            xy_cure_bleed_mm=model.xy_cure_bleed_mm,
            z_cure_bleed_mm=model.z_cure_bleed_mm,
            build_normal_lps=_apply_se3_vec(rot, model.build_normal_lps),
        )
        s_r = [
            SleeveBorePrintSpec(
                site_id=sl.site_id,
                center_lps=_apply_se3_point(rot, trans, sl.center_lps),
                axis_lps=_apply_se3_vec(rot, sl.axis_lps),
                nominal_bore_radius_mm=sl.nominal_bore_radius_mm,
                nominal_wall_thickness_mm=sl.nominal_wall_thickness_mm,
            )
            for sl in sleeves
        ]
        qc_ex = evaluate_guide_resin_shrinkage_qc(s_r, model_spec=m_r, thresholds=th_exact)
        assert qc_ex.status == "PASS" and qc_ex.failure_reasons == ()
        assert abs(qc_ex.max_bore_radial_error_mm - base_qc.max_bore_radial_error_mm) < 1e-11  # type: ignore[operator]
        assert abs(qc_ex.max_bore_ovality_mm - base_qc.max_bore_ovality_mm) < 1e-11  # type: ignore[operator]
        assert abs(qc_ex.max_cross_arch_span_drift_mm - base_qc.max_cross_arch_span_drift_mm) < 1e-11  # type: ignore[operator]
        assert abs(qc_ex.min_post_cure_wall_thickness_mm - base_qc.min_post_cure_wall_thickness_mm) < 1e-11  # type: ignore[operator]
        assert abs(qc_ex.max_angular_axis_drift_deg - base_qc.max_angular_axis_drift_deg) < 1e-11  # type: ignore[operator]
        assert abs(qc_ex.max_nominal_cross_arch_span_mm - base_qc.max_nominal_cross_arch_span_mm) < 1e-11  # type: ignore[operator]

        qc_fail = evaluate_guide_resin_shrinkage_qc(s_r, model_spec=m_r, thresholds=th_tight)
        assert qc_fail.status == "FAIL"
        assert qc_fail.failure_reasons == (
            "SLEEVE_BORE_SHRINKAGE_OUT_OF_TOLERANCE",
            "SLEEVE_BORE_OVALITY_EXCEEDED",
            "CROSS_ARCH_SPAN_DRIFT_EXCEEDED",
            "POST_CURE_WALL_TOO_THIN",
            "SLEEVE_AXIS_ANGULAR_DRIFT_EXCEEDED",
        )

    # SE(3) 1000 mm invariance for precompensated=True with anisotropic cure bleed + cured_axis covariance
    m_ableed = _base_model(
        xy_shrinkage_percent=1.0,
        z_shrinkage_percent=4.0,
        xy_cure_bleed_mm=0.02,
        z_cure_bleed_mm=0.10,
        build_normal_lps=(0.2, -0.1, 0.9746794344808963),
    )
    qc_ab_base = evaluate_guide_resin_shrinkage_qc(
        sleeves,
        model_spec=m_ableed,
        thresholds=_base_thresholds(max_sleeve_bore_radial_error_mm=1.0, max_sleeve_bore_ovality_mm=1.0),
        precompensated=True,
    )
    rot_ab, trans_ab = _random_se3(999, t_norm=1000.0)
    m_ab_r = ResinShrinkageModelSpec(
        m_ableed.resin_profile_id,
        m_ableed.xy_shrinkage_percent,
        m_ableed.z_shrinkage_percent,
        m_ableed.xy_cure_bleed_mm,
        m_ableed.z_cure_bleed_mm,
        _apply_se3_vec(rot_ab, m_ableed.build_normal_lps),
    )
    s_ab_r = [
        SleeveBorePrintSpec(
            sl.site_id,
            _apply_se3_point(rot_ab, trans_ab, sl.center_lps),
            _apply_se3_vec(rot_ab, sl.axis_lps),
            sl.nominal_bore_radius_mm,
            sl.nominal_wall_thickness_mm,
        )
        for sl in sleeves
    ]
    qc_ab_r = evaluate_guide_resin_shrinkage_qc(
        s_ab_r,
        model_spec=m_ab_r,
        thresholds=_base_thresholds(max_sleeve_bore_radial_error_mm=1.0, max_sleeve_bore_ovality_mm=1.0),
        precompensated=True,
    )
    assert abs(qc_ab_r.max_bore_ovality_mm - qc_ab_base.max_bore_ovality_mm) < 1e-12  # type: ignore[operator]
    assert abs(qc_ab_r.max_bore_radial_error_mm - qc_ab_base.max_bore_radial_error_mm) < 1e-12  # type: ignore[operator]
    for pm_b, pm_r in zip(base_qc.per_sleeve, evaluate_guide_resin_shrinkage_qc(
        [
            SleeveBorePrintSpec(
                sl.site_id,
                _apply_se3_point(rot_ab, trans_ab, sl.center_lps),
                _apply_se3_vec(rot_ab, sl.axis_lps),
                sl.nominal_bore_radius_mm,
                sl.nominal_wall_thickness_mm,
            )
            for sl in sleeves
        ],
        model_spec=ResinShrinkageModelSpec(
            model.resin_profile_id,
            model.xy_shrinkage_percent,
            model.z_shrinkage_percent,
            model.xy_cure_bleed_mm,
            model.z_cure_bleed_mm,
            _apply_se3_vec(rot_ab, model.build_normal_lps),
        ),
        thresholds=th_exact,
    ).per_sleeve):
        assert np.allclose(rot_ab @ np.asarray(pm_b.cured_axis_lps), np.asarray(pm_r.cured_axis_lps), atol=1e-13)

    # Sign-flip invariance: flipping build_normal_lps and sleeve axis_lps preserves all scalar QC metrics
    m_flip = _base_model(
        xy_shrinkage_percent=model.xy_shrinkage_percent,
        z_shrinkage_percent=model.z_shrinkage_percent,
        xy_cure_bleed_mm=model.xy_cure_bleed_mm,
        z_cure_bleed_mm=model.z_cure_bleed_mm,
        build_normal_lps=tuple(-c for c in model.build_normal_lps),
    )
    s_flip = [
        SleeveBorePrintSpec(
            sl.site_id, sl.center_lps, tuple(-c for c in sl.axis_lps),
            sl.nominal_bore_radius_mm, sl.nominal_wall_thickness_mm,
        )
        for sl in sleeves
    ]
    qc_flip = evaluate_guide_resin_shrinkage_qc(s_flip, model_spec=m_flip, thresholds=th_exact)
    assert qc_flip.status == "PASS"
    assert abs(qc_flip.max_bore_ovality_mm - base_qc.max_bore_ovality_mm) < 1e-14  # type: ignore[operator]
    assert abs(qc_flip.max_angular_axis_drift_deg - base_qc.max_angular_axis_drift_deg) < 1e-14  # type: ignore[operator]


# =============================================================================
# 7. 1e200 Direction Norm Safety & Numeric / Container Hardening
# =============================================================================


@pytest.mark.parametrize("scale", [1e200, 1e-200, 1e-320])
def test_10_extreme_direction_norm_safety_1e200_and_subnormal(scale: float) -> None:
    model_ref = _base_model(build_normal_lps=(0.0, 0.0, 1.0))
    model_scaled = _base_model(build_normal_lps=(0.0, 0.0, scale))
    sl_ref = _base_sleeve(axis_lps=(1.0, 0.0, 1.0))
    sl_scaled = _base_sleeve(axis_lps=(scale, 0.0, scale))

    f_inv_ref = compute_inverse_shrinkage_compensation_matrix(model_ref)
    f_inv_sc = compute_inverse_shrinkage_compensation_matrix(model_scaled)
    assert float(np.max(np.abs(f_inv_ref - f_inv_sc))) < 1e-15

    th = _base_thresholds(max_sleeve_bore_radial_error_mm=1.0, max_sleeve_bore_ovality_mm=1.0, max_angular_axis_drift_deg=5.0)
    qc_ref = evaluate_guide_resin_shrinkage_qc([sl_ref], model_spec=model_ref, thresholds=th)
    qc_sc = evaluate_guide_resin_shrinkage_qc([sl_scaled], model_spec=model_scaled, thresholds=th)

    assert qc_sc.max_bore_ovality_mm == pytest.approx(qc_ref.max_bore_ovality_mm, abs=1e-15)
    assert qc_sc.max_angular_axis_drift_deg == pytest.approx(qc_ref.max_angular_axis_drift_deg, abs=1e-15)
    assert qc_sc.per_sleeve[0].tilt_to_build_normal_deg == pytest.approx(45.0, abs=1e-12)

    diag = guide_resin_shrinkage_diagnostics(qc_sc, case_tag="scale_safe")
    assert diag["status"] == "PASS"
    json.dumps(diag, allow_nan=False)


def test_11_numeric_range_and_container_hardening_fail_closed() -> None:
    # Model spec invalid ranges & types
    for bad_kw in [
        {"xy_shrinkage_percent": -0.001},
        {"xy_shrinkage_percent": 20.0},
        {"z_shrinkage_percent": 20.0},
        {"z_shrinkage_percent": float("nan")},
        {"xy_shrinkage_percent": float("inf")},
        {"xy_shrinkage_percent": True},
        {"xy_shrinkage_percent": EvilFloat(1.0)},
        {"xy_shrinkage_percent": EvilInt(1)},
        {"xy_shrinkage_percent": 10**400},
        {"xy_cure_bleed_mm": -0.5001},
        {"xy_cure_bleed_mm": 1.0001},
        {"z_cure_bleed_mm": -0.6},
        {"z_cure_bleed_mm": 1.1},
        {"build_normal_lps": (0.0, 0.0, 0.0)},
        {"build_normal_lps": (1.0, 0.0)},
        {"build_normal_lps": (float("nan"), 0.0, 1.0)},
        {"build_normal_lps": (True, 0.0, 1.0)},
        {"build_normal_lps": EvilList([0.0, 0.0, 1.0])},
        {"build_normal_lps": EvilTuple((0.0, 0.0, 1.0))},
        {"build_normal_lps": UserList([0.0, 0.0, 1.0])},
        {"build_normal_lps": np.array([True, False, True], dtype=bool)},
        {"build_normal_lps": np.array([True, 0.0, 1.0], dtype=object)},
    ]:
        with pytest.raises(GuideShrinkageError):
            _base_model(**bad_kw)

    # Thresholds invalid ranges & types
    for bad_th in [
        {"max_sleeve_bore_radial_error_mm": -1e-6},
        {"max_sleeve_bore_ovality_mm": -1e-6},
        {"max_cross_arch_span_drift_mm": -1e-6},
        {"min_post_cure_wall_thickness_mm": 0.0},
        {"min_post_cure_wall_thickness_mm": -1.0},
        {"max_angular_axis_drift_deg": -0.1},
        {"max_angular_axis_drift_deg": 90.001},
        {"max_angular_axis_drift_deg": False},
        {"max_sleeve_bore_ovality_mm": EvilFloat(0.1)},
    ]:
        with pytest.raises(GuideShrinkageError):
            _base_thresholds(**bad_th)

    # Sleeve spec invalid ranges & types
    for bad_sl in [
        {"axis_lps": (0.0, 0.0, 0.0)},
        {"nominal_bore_radius_mm": 0.0},
        {"nominal_bore_radius_mm": -2.0},
        {"nominal_wall_thickness_mm": 0.0},
        {"nominal_wall_thickness_mm": float("inf")},
        {"center_lps": (10**400, 0.0, 0.0)},
    ]:
        with pytest.raises(GuideShrinkageError):
            _base_sleeve(**bad_sl)

    # Duplicate site_id, non-sequence sleeves, non-bool precompensated, huge span overflow
    with pytest.raises(GuideShrinkageError):
        evaluate_guide_resin_shrinkage_qc(
            [_base_sleeve(site_id="DUP"), _base_sleeve(site_id="DUP")],
            model_spec=_base_model(),
            thresholds=_base_thresholds(),
        )
    with pytest.raises(GuideShrinkageError):
        evaluate_guide_resin_shrinkage_qc("not_a_list", model_spec=_base_model(), thresholds=_base_thresholds())  # type: ignore[arg-type]
    with pytest.raises(GuideShrinkageError):
        evaluate_guide_resin_shrinkage_qc([], model_spec=_base_model(), thresholds=_base_thresholds(), precompensated=1)  # type: ignore[arg-type]
    with pytest.raises(GuideShrinkageError):
        evaluate_guide_resin_shrinkage_qc(
            [
                _base_sleeve(site_id="A", center_lps=(1e308, 0.0, 0.0)),
                _base_sleeve(site_id="B", center_lps=(-1e308, 0.0, 0.0)),
            ],
            model_spec=_base_model(),
            thresholds=_base_thresholds(),
        )
    # Overflow in predict_cured_geometry_transform anchor
    with pytest.raises(GuideShrinkageError):
        predict_cured_geometry_transform(
            _base_model(build_normal_lps=(1.0, 1.0, 1.0)),
            (1.5e308, 1.5e308, 1.5e308),
        )

    # Near-upper shrinkage boundary (19.99%) still achieves F @ F^{-1} = I < 1e-12
    m_hi = _base_model(xy_shrinkage_percent=19.99, z_shrinkage_percent=0.0, xy_cure_bleed_mm=0.0, z_cure_bleed_mm=0.0)
    f_hi = predict_cured_geometry_transform(m_hi, (0.0, 0.0, 0.0))[:3, :3]
    fi_hi = compute_inverse_shrinkage_compensation_matrix(m_hi)
    assert float(np.max(np.abs(f_hi @ fi_hi - np.eye(3)))) < 1e-12

    # Valid deque / UserList of SleeveBorePrintSpec accepted; bogus item inside fails closed
    ok_dq = deque([_base_sleeve(site_id="DQ_1")])
    qc_dq = evaluate_guide_resin_shrinkage_qc(ok_dq, model_spec=_base_model(), thresholds=_base_thresholds())
    assert qc_dq.n_sleeves == 1
    with pytest.raises(GuideShrinkageError):
        evaluate_guide_resin_shrinkage_qc(UserList([True]), model_spec=_base_model(), thresholds=_base_thresholds())  # type: ignore[list-item]


# =============================================================================
# 8. Forged PASS, EvilStr, @property, Subclass & Monkeypatch Resistance
# =============================================================================


def test_12_tamper_forged_pass_evilstr_property_and_monkeypatch_rejection() -> None:
    model = _base_model(xy_shrinkage_percent=0.5, z_shrinkage_percent=4.0, xy_cure_bleed_mm=0.05, z_cure_bleed_mm=0.05)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    sleeves = [_base_sleeve(site_id="SITE_46", axis_lps=(inv_sqrt2, 0.0, inv_sqrt2))]
    th = _base_thresholds(max_sleeve_bore_ovality_mm=0.02, max_angular_axis_drift_deg=0.30)
    qc_fail = evaluate_guide_resin_shrinkage_qc(sleeves, model_spec=model, thresholds=th)
    assert qc_fail.status == "FAIL"

    # (a) Forged PASS directly in constructor -> GuideShrinkageError
    forged_kw = dict(object.__getattribute__(qc_fail, "__dict__"))
    forged_kw.update({"status": "PASS", "passed": True, "failure_reasons": ()})
    with pytest.raises(GuideShrinkageError):
        GuideResinShrinkageQC(**forged_kw)

    # (b) Forged calibration/approval flags -> GuideShrinkageError
    for flag_key, bad_val in [
        ("printer_calibration_verified", True),
        ("requires_doctor_confirmation", False),
        ("review_mode", "approved"),
        ("evidence_tier", "CLINICAL"),
        ("frame", "RAS"),
        ("units", "cm"),
    ]:
        bad_kw = dict(object.__getattribute__(qc_fail, "__dict__"))
        bad_kw[flag_key] = bad_val
        with pytest.raises(GuideShrinkageError):
            GuideResinShrinkageQC(**bad_kw)

    # (c) EvilStr values & EvilStr __dict__ key -> rejected in validate() AND diagnostics!
    qc_ok = evaluate_guide_resin_shrinkage_qc(
        [_base_sleeve()],
        model_spec=_base_model(xy_shrinkage_percent=0.1, z_shrinkage_percent=0.1, xy_cure_bleed_mm=0.0, z_cure_bleed_mm=0.0),
        thresholds=_base_thresholds(),
    )
    with pytest.raises(GuideShrinkageError):
        evaluate_guide_resin_shrinkage_qc([_base_sleeve()], model_spec=_base_model(), thresholds=_base_thresholds(), guide_id=EvilStr("GDE-46"))
    with pytest.raises(GuideShrinkageStepError):
        guide_resin_shrinkage_diagnostics(qc_ok, case_tag=EvilStr("case"))

    qc_evil_key = evaluate_guide_resin_shrinkage_qc(
        [_base_sleeve()],
        model_spec=_base_model(xy_shrinkage_percent=0.1, z_shrinkage_percent=0.1, xy_cure_bleed_mm=0.0, z_cure_bleed_mm=0.0),
        thresholds=_base_thresholds(),
    )
    raw_d = object.__getattribute__(qc_evil_key, "__dict__")
    st_v = raw_d.pop("status")
    raw_d[EvilStr("status")] = st_v
    with pytest.raises(GuideShrinkageError):
        GuideResinShrinkageQC.validate(qc_evil_key)
    with pytest.raises(GuideShrinkageStepError):
        guide_resin_shrinkage_diagnostics(qc_evil_key)

    # (d) Subclass with @property shadowing status -> rejected even if constructed via object.__new__!
    class ForgedSubQC(GuideResinShrinkageQC):
        @property
        def status(self) -> str:  # type: ignore[override]
            return "PASS"

    sub_inst = object.__new__(ForgedSubQC)
    object.__getattribute__(sub_inst, "__dict__").update(object.__getattribute__(qc_ok, "__dict__"))
    with pytest.raises(GuideShrinkageError):
        GuideResinShrinkageQC.validate(sub_inst)
    with pytest.raises(GuideShrinkageStepError):
        guide_resin_shrinkage_diagnostics(sub_inst)

    # (e) Extra attribute & validate-shadowing in __dict__
    qc_extra = evaluate_guide_resin_shrinkage_qc(
        [_base_sleeve()],
        model_spec=_base_model(xy_shrinkage_percent=0.1, z_shrinkage_percent=0.1, xy_cure_bleed_mm=0.0, z_cure_bleed_mm=0.0),
        thresholds=_base_thresholds(),
    )
    object.__getattribute__(qc_extra, "__dict__")["validate"] = lambda: None
    with pytest.raises(GuideShrinkageError):
        GuideResinShrinkageQC.validate(qc_extra)
    with pytest.raises(GuideShrinkageStepError):
        guide_resin_shrinkage_diagnostics(qc_extra)

    # (e2) Class-level @property descriptor injection on GuideResinShrinkageQC itself
    had_prop = "status" in GuideResinShrinkageQC.__dict__
    orig_attr = GuideResinShrinkageQC.__dict__.get("status")
    try:
        GuideResinShrinkageQC.status = property(lambda self: "PASS")  # type: ignore[assignment]
        with pytest.raises(GuideShrinkageError):
            GuideResinShrinkageQC.validate(qc_ok)
        with pytest.raises(GuideShrinkageStepError):
            guide_resin_shrinkage_diagnostics(qc_ok)
    finally:
        if had_prop:
            GuideResinShrinkageQC.status = orig_attr  # type: ignore[assignment]
        else:
            delattr(GuideResinShrinkageQC, "status")

    # (e3) Forged empty QC claiming PASS or 0.0 metrics -> rejected!
    qc_empty = evaluate_guide_resin_shrinkage_qc([], model_spec=_base_model(), thresholds=_base_thresholds())
    bad_empty_1 = dict(object.__getattribute__(qc_empty, "__dict__"))
    bad_empty_1.update({"status": "PASS", "passed": True, "failure_reasons": ()})
    with pytest.raises(GuideShrinkageError):
        GuideResinShrinkageQC(**bad_empty_1)
    bad_empty_2 = dict(object.__getattribute__(qc_empty, "__dict__"))
    bad_empty_2["max_bore_radial_error_mm"] = 0.0
    with pytest.raises(GuideShrinkageError):
        GuideResinShrinkageQC(**bad_empty_2)

    # (e4) Post-hoc nested __dict__ mutation on model_spec & per_sleeve[0] -> rejected!
    m_mut = _base_model()
    object.__getattribute__(m_mut, "__dict__")["xy_shrinkage_percent"] = 25.0
    with pytest.raises(GuideShrinkageError):
        predict_cured_geometry_transform(m_mut, (0.0, 0.0, 0.0))
    with pytest.raises(GuideShrinkageError):
        compute_inverse_shrinkage_compensation_matrix(m_mut)
    with pytest.raises(GuideShrinkageError):
        evaluate_guide_resin_shrinkage_qc([_base_sleeve()], model_spec=m_mut, thresholds=_base_thresholds())

    # (f) MONKEYPATCH RESISTANCE: patch ALL validate methods + phi_f06_guard module attributes to no-ops!
    orig_qc_v = GuideResinShrinkageQC.validate
    orig_ms_v = ResinShrinkageModelSpec.validate
    orig_th_v = GuidePrintToleranceThresholds.validate
    orig_sl_v = SleeveBorePrintSpec.validate
    orig_pm_v = SleeveShrinkageMeasurement.validate
    orig_guard_id = guard_mod.validate_clean_identifier
    orig_guard_dd = guard_mod.validate_strict_dataclass_dict
    try:
        GuideResinShrinkageQC.validate = lambda self: None  # type: ignore[assignment]
        ResinShrinkageModelSpec.validate = lambda self: None  # type: ignore[assignment]
        GuidePrintToleranceThresholds.validate = lambda self: None  # type: ignore[assignment]
        SleeveBorePrintSpec.validate = lambda self: None  # type: ignore[assignment]
        SleeveShrinkageMeasurement.validate = lambda self: None  # type: ignore[assignment]
        guard_mod.validate_clean_identifier = lambda v, **kw: v  # type: ignore[assignment]
        guard_mod.validate_strict_dataclass_dict = lambda inst, ef, **kw: dict(object.__getattribute__(inst, "__dict__"))  # type: ignore[assignment]

        # Forged PASS under monkeypatched validate MUST still be caught by guide_resin_shrinkage_diagnostics!
        tampered_pass = GuideResinShrinkageQC(**forged_kw)
        with pytest.raises(GuideShrinkageStepError):
            guide_resin_shrinkage_diagnostics(tampered_pass)

        # Subtle threshold-nudge tamper (ovality lowered from failing value to 0.01) MUST still be caught!
        nudge_kw = dict(object.__getattribute__(qc_fail, "__dict__"))
        nudge_kw["max_bore_ovality_mm"] = 0.01
        tampered_nudge = GuideResinShrinkageQC(**nudge_kw)
        with pytest.raises(GuideShrinkageStepError):
            guide_resin_shrinkage_diagnostics(tampered_nudge)

        # Forged printer_calibration_verified=True under monkeypatch MUST still be caught!
        cal_kw = dict(object.__getattribute__(qc_ok, "__dict__"))
        cal_kw["printer_calibration_verified"] = True
        tampered_cal = GuideResinShrinkageQC(**cal_kw)
        with pytest.raises(GuideShrinkageStepError):
            guide_resin_shrinkage_diagnostics(tampered_cal)

        # Per-sleeve forged measurement under monkeypatched validate MUST still be caught!
        bad_pm = SleeveShrinkageMeasurement(
            **{
                **object.__getattribute__(qc_ok.per_sleeve[0], "__dict__"),
                "bore_ovality_mm": 0.005,
            }
        )
        pm_kw = dict(object.__getattribute__(qc_ok, "__dict__"))
        pm_kw["per_sleeve"] = (bad_pm,)
        tampered_pm = GuideResinShrinkageQC(**pm_kw)
        with pytest.raises(GuideShrinkageStepError):
            guide_resin_shrinkage_diagnostics(tampered_pm)

        # PHI injection under monkeypatched ivn.phi_f06_guard MUST still be caught with 0 echo!
        with pytest.raises(GuideShrinkageStepError) as exc_phi:
            guide_resin_shrinkage_diagnostics(qc_ok, case_tag="PatientName=SecretJohn")
        assert "SecretJohn" not in str(exc_phi.value)
    finally:
        GuideResinShrinkageQC.validate = orig_qc_v  # type: ignore[assignment]
        ResinShrinkageModelSpec.validate = orig_ms_v  # type: ignore[assignment]
        GuidePrintToleranceThresholds.validate = orig_th_v  # type: ignore[assignment]
        SleeveBorePrintSpec.validate = orig_sl_v  # type: ignore[assignment]
        SleeveShrinkageMeasurement.validate = orig_pm_v  # type: ignore[assignment]
        guard_mod.validate_clean_identifier = orig_guard_id  # type: ignore[assignment]
        guard_mod.validate_strict_dataclass_dict = orig_guard_dd  # type: ignore[assignment]


# =============================================================================
# 9. Zero-Echo PHI / DICOM / F06 Rejection & Clean Vietnamese Allowlist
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
    ("/" + "Users/secret/guide.stl", "secret"),
    ("C:" + "\\clinic\\guide.dcm", "clinic"),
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
    ("\u202eGDE_46", "GDE_46"),
]


@pytest.mark.parametrize(("bad_id", "secret"), _PHI_DICOM_F06_PAYLOADS)
def test_13_phi_dicom_f06_zero_echo_across_all_identifiers(bad_id: str, secret: str) -> None:
    with pytest.raises(GuideShrinkageError) as e1:
        _base_model(resin_profile_id=bad_id)
    assert bad_id not in str(e1.value) and secret not in str(e1.value)

    with pytest.raises(GuideShrinkageError) as e2:
        _base_sleeve(site_id=bad_id)
    assert bad_id not in str(e2.value) and secret not in str(e2.value)

    with pytest.raises(GuideShrinkageError) as e3:
        evaluate_guide_resin_shrinkage_qc(
            [_base_sleeve()],
            model_spec=_base_model(),
            thresholds=_base_thresholds(),
            guide_id=bad_id,
        )
    assert bad_id not in str(e3.value) and secret not in str(e3.value)

    qc_clean = evaluate_guide_resin_shrinkage_qc(
        [_base_sleeve()],
        model_spec=_base_model(),
        thresholds=_base_thresholds(),
    )
    with pytest.raises(GuideShrinkageStepError) as e4:
        guide_resin_shrinkage_diagnostics(qc_clean, case_tag=bad_id)
    assert bad_id not in str(e4.value) and secret not in str(e4.value)


@pytest.mark.parametrize(
    "clean_id",
    [
        "GDE-46",
        "SLA_Guide_36",
        "QUAD_1",
        "SITE_ID_4",
        "BUILD_1",
        "thu_nghiem_1",
        "chu_vi_1",
        "huấn_luyện_mô_hình",
        "máng_hướng_dẫn_r46",
        "nhựa_in_3d_mẫu_1",
    ],
)
def test_14_clean_ascii_and_vietnamese_allowlist_pass_end_to_end(clean_id: str) -> None:
    model = _base_model(
        resin_profile_id=clean_id,
        xy_shrinkage_percent=0.2,
        z_shrinkage_percent=0.2,
        xy_cure_bleed_mm=0.0,
        z_cure_bleed_mm=0.0,
    )
    sl = _base_sleeve(site_id=clean_id)
    qc = evaluate_guide_resin_shrinkage_qc([sl], model_spec=model, thresholds=_base_thresholds(), guide_id=clean_id)
    assert qc.status == "PASS" and qc.guide_id == clean_id
    diag = guide_resin_shrinkage_diagnostics(qc, case_tag=clean_id)
    assert diag["status"] == "PASS"
    assert diag["case_tag"] == clean_id
    assert diag["guide_id"] == clean_id
    assert diag["resin_profile_id"] == clean_id
    assert diag["phi_free"] is True
    json.dumps(diag, allow_nan=False, ensure_ascii=False)


# =============================================================================
# 10. ReviewGraph Immutability & Chairside Diagnostics Safety Contract
# =============================================================================


def test_15_review_graph_immutability_and_diagnostics_safety_flags() -> None:
    rg = ReviewGraph()
    rg.add(Artifact("cbct_vol", "volume"))
    rg.add(Artifact("guide_stl", "mesh", depends_on=["cbct_vol"]))
    snap_before = deepcopy((rg.a, rg.log))

    qc = evaluate_guide_resin_shrinkage_qc(
        [_base_sleeve()],
        model_spec=_base_model(xy_shrinkage_percent=0.2, z_shrinkage_percent=0.2, xy_cure_bleed_mm=0.0, z_cure_bleed_mm=0.0),
        thresholds=_base_thresholds(),
    )
    diag = guide_resin_shrinkage_diagnostics(qc, case_tag="case_rg_check", review_graph=rg)
    assert diag["evidence_tier"] == "ESTIMATED"
    assert diag["review_mode"] == "draft_ai"
    assert diag["requires_doctor_confirmation"] is True
    assert diag["printer_calibration_verified"] is False
    assert diag["phi_free"] is True
    assert diag["not_for_clinical_use"] is True
    assert diag["review_graph_attached"] is True
    assert diag["review_graph_mutated"] is False
    assert diag["status"] == "PASS" and diag["passed"] is True
    json.dumps(diag, allow_nan=False)

    # ReviewGraph 100% untouched
    assert (rg.a, rg.log) == snap_before
    assert rg.can_render("guide_stl") is False
    with pytest.raises(ReviewError):
        rg.transition("guide_stl", "under_review", by="ai_agent")

    # Reject bogus non-ReviewGraph object
    with pytest.raises(GuideShrinkageStepError):
        guide_resin_shrinkage_diagnostics(qc, case_tag="case_rg_check", review_graph={"a": {}})

    # Verify closed enum exact membership & zero duplicated regexes in both new modules
    assert SHRINKAGE_QC_FAILURE_REASONS == (
        "SLEEVE_BORE_SHRINKAGE_OUT_OF_TOLERANCE",
        "SLEEVE_BORE_OVALITY_EXCEEDED",
        "CROSS_ARCH_SPAN_DRIFT_EXCEEDED",
        "POST_CURE_WALL_TOO_THIN",
        "SLEEVE_AXIS_ANGULAR_DRIFT_EXCEEDED",
        "EMPTY_SLEEVE_SET",
    )
    assert "re" not in gs_mod.__dict__
    step_src = (_SLICER_LIB_PARENT / "ImplantVNLib" / "logic" / "guide_shrinkage_step.py").read_text(encoding="utf-8")
    core_src = (_REPO_ROOT / "ivn" / "guide_shrinkage_qc.py").read_text(encoding="utf-8")
    assert "import re" not in core_src and "import re" not in step_src
    assert "from ivn.phi_f06_guard import" in core_src and "from ivn.phi_f06_guard import" in step_src


# =============================================================================
# 11. Real Anonymized BlueSky Demo Bundles Smoke (real_lower & real_upper)
# =============================================================================


@pytest.mark.parametrize("case_key", ["real_lower", "real_upper"])
def test_16_real_lower_and_real_upper_shrinkage_qc_and_se3_smoke(case_key: str) -> None:
    bundle_root = _find_demo_bundles_dir()
    if bundle_root is None:
        pytest.skip("real_lower/real_upper demo bundles not available in sandbox environment")

    from ImplantVNLib.logic.real_sample import load_real_bundle

    bundle = load_real_bundle(bundle_root / case_key)
    ios_mesh = bundle.meshes[0] if case_key == "real_lower" else max(bundle.meshes, key=lambda m: len(m.faces))
    verts = np.asarray(ios_mesh.vertices_lps, dtype=np.float64)
    assert len(verts) >= 1000

    # Derive bilateral posterior sleeve centers directly on the real CBCT_LPS arch extrema
    idx_left = int(np.argmin(verts[:, 0]))
    idx_right = int(np.argmax(verts[:, 0]))
    c_left = tuple(float(v) for v in verts[idx_left])
    c_right = tuple(float(v) for v in verts[idx_right])
    real_span_mm = math.hypot(c_right[0] - c_left[0], c_right[1] - c_left[1], c_right[2] - c_left[2])
    assert real_span_mm > 20.0

    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    sleeves = [
        SleeveBorePrintSpec(f"{case_key}_L", c_left, (inv_sqrt2, 0.0, inv_sqrt2), 2.5, 2.0),
        SleeveBorePrintSpec(f"{case_key}_R", c_right, (-inv_sqrt2, 0.0, inv_sqrt2), 2.5, 2.0),
    ]
    model = ResinShrinkageModelSpec(
        resin_profile_id=f"SLA_{case_key}_PROFILE",
        xy_shrinkage_percent=0.8,
        z_shrinkage_percent=3.5,
        xy_cure_bleed_mm=0.03,
        z_cure_bleed_mm=0.03,
        build_normal_lps=(0.0, 0.0, 1.0),
    )
    thresholds = GuidePrintToleranceThresholds(
        max_sleeve_bore_radial_error_mm=0.05,
        max_sleeve_bore_ovality_mm=0.04,
        max_cross_arch_span_drift_mm=0.15,
        min_post_cure_wall_thickness_mm=1.80,
        max_angular_axis_drift_deg=0.50,
    )

    qc_raw = evaluate_guide_resin_shrinkage_qc(
        sleeves, model_spec=model, thresholds=thresholds, precompensated=False, guide_id=f"GDE_{case_key}"
    )
    assert qc_raw.status == "FAIL"
    assert qc_raw.max_nominal_cross_arch_span_mm == pytest.approx(real_span_mm, abs=1e-11)
    assert "CROSS_ARCH_SPAN_DRIFT_EXCEEDED" in qc_raw.failure_reasons
    assert "SLEEVE_BORE_OVALITY_EXCEEDED" in qc_raw.failure_reasons
    assert "SLEEVE_AXIS_ANGULAR_DRIFT_EXCEEDED" in qc_raw.failure_reasons

    qc_comp = evaluate_guide_resin_shrinkage_qc(
        sleeves, model_spec=model, thresholds=thresholds, precompensated=True, guide_id=f"GDE_{case_key}_COMP"
    )
    assert qc_comp.status == "PASS" and qc_comp.failure_reasons == ()
    assert qc_comp.max_cross_arch_span_drift_mm == 0.0
    assert qc_comp.max_bore_ovality_mm == 0.0
    assert qc_comp.max_angular_axis_drift_deg == 0.0
    assert qc_comp.max_bore_radial_error_mm == pytest.approx(0.03, abs=1e-14)

    # SE(3) 1000 mm invariance on real arch coordinates
    rot, trans = _random_se3(12316 if case_key == "real_lower" else 12317, t_norm=1000.0)
    model_r = ResinShrinkageModelSpec(
        model.resin_profile_id,
        model.xy_shrinkage_percent,
        model.z_shrinkage_percent,
        model.xy_cure_bleed_mm,
        model.z_cure_bleed_mm,
        _apply_se3_vec(rot, model.build_normal_lps),
    )
    sleeves_r = [
        SleeveBorePrintSpec(
            sl.site_id,
            _apply_se3_point(rot, trans, sl.center_lps),
            _apply_se3_vec(rot, sl.axis_lps),
            sl.nominal_bore_radius_mm,
            sl.nominal_wall_thickness_mm,
        )
        for sl in sleeves
    ]
    qc_raw_r = evaluate_guide_resin_shrinkage_qc(
        sleeves_r, model_spec=model_r, thresholds=thresholds, precompensated=False, guide_id=f"GDE_{case_key}"
    )
    assert abs(qc_raw_r.max_cross_arch_span_drift_mm - qc_raw.max_cross_arch_span_drift_mm) < 1e-11  # type: ignore[operator]
    assert abs(qc_raw_r.max_bore_ovality_mm - qc_raw.max_bore_ovality_mm) < 1e-11  # type: ignore[operator]
    assert abs(qc_raw_r.max_angular_axis_drift_deg - qc_raw.max_angular_axis_drift_deg) < 1e-11  # type: ignore[operator]

    rg = ReviewGraph()
    rg.add(Artifact(f"{case_key}_guide", "mesh"))
    snap = deepcopy((rg.a, rg.log))
    diag = guide_resin_shrinkage_diagnostics(qc_comp, case_tag=case_key, review_graph=rg)
    assert diag["status"] == "PASS"
    assert diag["evidence_tier"] == "ESTIMATED"
    assert diag["review_mode"] == "draft_ai"
    assert diag["requires_doctor_confirmation"] is True
    assert diag["printer_calibration_verified"] is False
    assert diag["phi_free"] is True
    assert (rg.a, rg.log) == snap
    json.dumps(diag, allow_nan=False)
