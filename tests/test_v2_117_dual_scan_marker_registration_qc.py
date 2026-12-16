"""V2-117 (BSP-M4-02 / BSP-M4-04): Analytical, SE(3) 1000 mm, tamper/monkeypatch,
PHI/DICOM/F06 zero-echo, and ReviewGraph immutability regression suite for Dual-Scan
radiographic denture marker registration QC.
"""
from __future__ import annotations

import ast
import collections
import copy
import dataclasses
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest

import ivn.dual_scan_marker_qc as qc_mod
import ivn.frames as frames_mod
from ivn.dual_scan_marker_qc import (
    DUAL_SCAN_FAILURE_REASON_SET,
    DUAL_SCAN_FAILURE_REASONS,
    DualScanMarkerQCError,
    DualScanMarkerRegistrationQC,
    DualScanMarkerThresholds,
    evaluate_dual_scan_marker_registration_qc,
)
from ivn.phi_f06_guard import (
    DICOM_FORBIDDEN_IDENTIFIER_TAGS,
    PhiF06GuardError,
    validate_clean_nested_payload,
)
from ivn.review import Artifact, ReviewGraph

REPO_ROOT = Path(__file__).resolve().parents[1]
SLICER_ROOT = REPO_ROOT / "slicer" / "ImplantVN"
if str(SLICER_ROOT) not in sys.path:
    sys.path.insert(0, str(SLICER_ROOT))

try:
    import ImplantVNLib.logic.dual_scan_marker_step as step_mod  # noqa: E402
except ModuleNotFoundError:
    import importlib.util as _ilu  # noqa: E402

    _step_spec = _ilu.spec_from_file_location(
        "dual_scan_marker_step",
        SLICER_ROOT / "ImplantVNLib" / "logic" / "dual_scan_marker_step.py",
    )
    assert _step_spec is not None and _step_spec.loader is not None
    step_mod = _ilu.module_from_spec(_step_spec)
    sys.modules[_step_spec.name] = step_mod
    _step_spec.loader.exec_module(step_mod)

DualScanMarkerStepError = step_mod.DualScanMarkerStepError
dual_scan_marker_diagnostics = step_mod.dual_scan_marker_diagnostics


# =============================================================================
# Adversarial subclass helpers & analytical SE(3) geometry builders
# =============================================================================


class _EvilStr(str):
    def __str__(self) -> str:
        return "PatientName=NguyenVanA"

    def __repr__(self) -> str:
        return "'PatientName=NguyenVanA'"


class _EvilFloat(float):
    pass


class _EvilInt(int):
    pass


class _EvilList(list):
    pass


class _EvilTuple(tuple):
    pass


def _rodrigues_so3(axis: Tuple[float, float, float], angle_rad: float) -> np.ndarray:
    ax = np.asarray(axis, dtype=np.float64)
    ax = ax / float(np.linalg.norm(ax))
    kx, ky, kz = float(ax[0]), float(ax[1]), float(ax[2])
    k_mat = np.array(
        [[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]],
        dtype=np.float64,
    )
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    return np.eye(3, dtype=np.float64) + s * k_mat + (1.0 - c) * (k_mat @ k_mat)


def _apply_se3(pts: np.ndarray, rot: np.ndarray, trans: np.ndarray) -> np.ndarray:
    return np.asarray(pts, dtype=np.float64) @ rot.T + np.asarray(trans, dtype=np.float64)[None, :]


def _make_se3_4x4(rot: np.ndarray, trans: np.ndarray) -> np.ndarray:
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot
    mat[:3, 3] = trans
    return mat


def _asymmetric_6_marker_denture_lps() -> np.ndarray:
    """Asymmetric 3D non-coplanar 6-marker edentulous denture layout in LPS (mm).

    Markers alternate between occlusal/palatal shelf (+Z) and buccal/labial flange (-Z)
    around an edentulous arch so all 15 pairwise distances and all 3 PCA singular values
    are distinct (zero symmetry ambiguity).
    """
    return np.array(
        [
            [-22.0, 14.0, -3.5],   # right molar buccal flange
            [-14.5, -9.0, 3.8],    # right premolar palatal/occlusal
            [-3.5, -23.0, -3.2],   # right central labial flange
            [7.5, -21.5, 3.6],     # left lateral incisor occlusal
            [17.0, -6.5, -3.9],    # left premolar buccal flange
            [24.5, 16.5, 3.3],     # left molar occlusal
        ],
        dtype=np.float64,
    )


def _default_thresholds(
    *,
    min_marker_count: int = 6,
    min_pairwise_marker_spacing_mm: float = 8.0,
    max_pairwise_length_mismatch_mm: float = 0.40,
    max_fre_rms_mm: float = 0.35,
    max_predicted_tre_mm: float = 0.50,
    min_marker_convex_span_mm: float = 35.0,
    min_non_coplanar_thickness_mm: float = 4.0,
) -> DualScanMarkerThresholds:
    return DualScanMarkerThresholds(
        min_marker_count=min_marker_count,
        min_pairwise_marker_spacing_mm=min_pairwise_marker_spacing_mm,
        max_pairwise_length_mismatch_mm=max_pairwise_length_mismatch_mm,
        max_fre_rms_mm=max_fre_rms_mm,
        max_predicted_tre_mm=max_predicted_tre_mm,
        min_marker_convex_span_mm=min_marker_convex_span_mm,
        min_non_coplanar_thickness_mm=min_non_coplanar_thickness_mm,
    )


def _assert_zero_echo(exc_msg: str, payload: str, extra_secrets: Tuple[str, ...] = ()) -> None:
    assert payload not in exc_msg
    for tok in extra_secrets:
        assert tok not in exc_msg
    chunks = [
        part
        for part in (
            payload.replace("_", " ")
            .replace("-", " ")
            .replace(".", " ")
            .replace(":", " ")
            .replace("=", " ")
            .replace("/", " ")
            .replace("\\", " ")
            .replace("|", " ")
            .replace(";", " ")
            .split()
        )
        if len(part) >= 4 and part.lower() not in {"case", "code", "field", "payload"}
    ]
    for ch in chunks:
        assert ch not in exc_msg


# =============================================================================
# 1. Architecture, Zero Duplicated Regexes & Explicit Threshold Enforcement
# =============================================================================


def test_01_canonical_phi_guard_reuse_zero_regex_and_no_hardcoded_defaults() -> None:
    expected_reasons = (
        "INSUFFICIENT_MARKERS",
        "MARKER_COUNT_MISMATCH",
        "COINCIDENT_OR_TOO_CLOSE_MARKERS",
        "COLLINEAR_OR_COPLANAR_MARKERS",
        "CORRESPONDENCE_LENGTH_MISMATCH",
        "REFLECTION_DETECTED",
        "FRE_EXCEEDED",
        "PREDICTED_TRE_EXCEEDED",
        "MARKER_SPAN_INSUFFICIENT",
    )
    assert DUAL_SCAN_FAILURE_REASONS == expected_reasons
    assert DUAL_SCAN_FAILURE_REASON_SET == frozenset(expected_reasons)
    assert issubclass(DualScanMarkerQCError, PhiF06GuardError)
    assert issubclass(DualScanMarkerStepError, DualScanMarkerQCError)

    # Zero duplicated regexes: neither production file imports `re` or calls `compile`.
    for mod_path in (
        REPO_ROOT / "ivn" / "dual_scan_marker_qc.py",
        SLICER_ROOT / "ImplantVNLib" / "logic" / "dual_scan_marker_step.py",
    ):
        src = mod_path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(mod_path), feature_version=(3, 9))
        imported_modules = set()
        imported_from_guard = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported_modules.add(alias.name)
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    imported_modules.add(node.module)
                if node.module == "ivn.phi_f06_guard":
                    for alias in node.names:
                        imported_from_guard.add(alias.name)
        assert "re" not in imported_modules
        assert {
            "PhiF06GuardError",
            "validate_clean_identifier",
            "validate_clean_nested_payload",
            "validate_closed_failure_reasons",
            "validate_strict_dataclass_dict",
        }.issubset(imported_from_guard)

    # DualScanMarkerThresholds must have ZERO default values on any field.
    for f in dataclasses.fields(DualScanMarkerThresholds):
        assert f.default is dataclasses.MISSING
        assert f.default_factory is dataclasses.MISSING
    with pytest.raises(TypeError):
        DualScanMarkerThresholds()  # type: ignore[call-arg]


# =============================================================================
# 2. Analytical 6-Marker Rigid Transform PASS & Fitzpatrick Closed-Form / MC
# =============================================================================


def test_02_analytical_6_marker_rigid_transform_pass_and_closed_form_geometry() -> None:
    denture = _asymmetric_6_marker_denture_lps()
    rot_true = _rodrigues_so3((0.4, -0.7, 0.58), math.radians(37.5))
    trans_true = np.array([18.5, -31.25, 12.75], dtype=np.float64)
    patient = _apply_se3(denture, rot_true, trans_true)
    targets = np.array(
        [
            [5.0, -18.0, 2.0],   # implant platform in CBCT_LPS
            [5.0, -18.0, 12.0],  # implant apex in CBCT_LPS
        ],
        dtype=np.float64,
    )
    thr = _default_thresholds()

    qc = evaluate_dual_scan_marker_registration_qc(
        patient,
        denture,
        target_implant_points_lps=targets,
        thresholds=thr,
        case_id="DS-46",
    )
    qc.validate()

    assert qc.passed is True
    assert qc.status == "PASS"
    assert qc.failure_reasons == ()
    assert qc.reflection_detected is False
    assert qc.kabsch_unconstrained_det == pytest.approx(1.0, abs=1e-12)
    assert qc.frame == "CBCT_LPS"
    assert qc.evidence_tier == "ESTIMATED"
    assert qc.review_mode == "draft_ai"
    assert qc.requires_doctor_confirmation is True
    assert qc.phi_free is True

    # Exact recovered SE(3) matrix vs ground truth
    tf_meas = np.asarray(qc.transform_denture_to_cbct_lps, dtype=np.float64)
    tf_true = _make_se3_4x4(rot_true, trans_true)
    assert float(np.max(np.abs(tf_meas - tf_true))) < 1e-12
    frames_mod.assert_rigid(tf_meas)

    # Exact FRE / FLE / TRE == 0 on noiseless rigid motion
    assert qc.fre_rms_mm is not None and qc.fre_rms_mm < 1e-13
    assert qc.max_marker_residual_mm is not None and qc.max_marker_residual_mm < 1e-13
    assert qc.estimated_fle_rms_mm is not None and qc.estimated_fle_rms_mm < 1e-13
    assert qc.max_pairwise_length_mismatch_mm is not None and qc.max_pairwise_length_mismatch_mm < 1e-13
    assert qc.predicted_target_tre_mm is not None and len(qc.predicted_target_tre_mm) == 2
    assert qc.max_predicted_tre_mm is not None and qc.max_predicted_tre_mm < 1e-13

    # Independent NumPy pairwise distance & PCA thickness check
    diffs = patient[:, None, :] - patient[None, :, :]
    dmat = np.linalg.norm(diffs, axis=-1)
    upper_d = dmat[np.triu_indices(6, k=1)]
    assert qc.min_pairwise_marker_spacing_mm == pytest.approx(float(np.min(upper_d)), rel=1e-13, abs=1e-13)
    assert qc.marker_convex_span_mm == pytest.approx(float(np.max(upper_d)), rel=1e-13, abs=1e-13)
    _, sv_ref, _ = np.linalg.svd(patient - np.mean(patient, axis=0), full_matrices=False)
    assert qc.non_coplanar_thickness_mm == pytest.approx(
        2.0 * float(sv_ref[2]) / math.sqrt(6.0), rel=1e-13, abs=1e-13
    )

    # Diagnostics wrapper produces clean JSON summary
    rg = ReviewGraph()
    rg.add(Artifact("reg", "registration"))
    rg_before = copy.deepcopy(vars(rg))
    summary = dual_scan_marker_diagnostics(qc, case_tag="DS-46-chairside", review_graph=rg)
    assert summary["status"] == "PASS"
    assert summary["passed"] is True
    assert summary["evidence_tier"] == "ESTIMATED"
    assert summary["review_mode"] == "draft_ai"
    assert summary["requires_doctor_confirmation"] is True
    assert summary["phi_free"] is True
    assert summary["failure_reasons"] == []
    assert json.loads(json.dumps(summary, allow_nan=False)) == summary
    validate_clean_nested_payload(summary, allow_iso_utc=False)
    validate_clean_nested_payload(qc.to_dict(), allow_iso_utc=False)
    assert vars(rg) == rg_before


def test_03_analytical_octahedron_closed_form_fitzpatrick_tre_and_monte_carlo() -> None:
    """Verify exact closed-form Fitzpatrick (1998) formula on 6-marker regular octahedron
    AND 4,000-trial 3D Kabsch Monte-Carlo agreement on asymmetric 6-marker denture arch.
    """
    radius = 20.0
    octa = np.array(
        [
            [radius, 0.0, 0.0],
            [-radius, 0.0, 0.0],
            [0.0, radius, 0.0],
            [0.0, -radius, 0.0],
            [0.0, 0.0, radius],
            [0.0, 0.0, -radius],
        ],
        dtype=np.float64,
    )
    # Construct an exact zero-centroid, zero-angular-momentum residual perturbation
    # (pure radial breathing +-delta on opposite pairs gives R=I, t=0, exact FRE_rms = delta!).
    delta = 0.20
    denture_pert = np.array(
        [
            [radius + delta, 0.0, 0.0],
            [-(radius + delta), 0.0, 0.0],
            [0.0, radius - delta, 0.0],
            [0.0, -(radius - delta), 0.0],
            [0.0, 0.0, radius + delta],
            [0.0, 0.0, -(radius + delta)],
        ],
        dtype=np.float64,
    )
    targets = np.array(
        [
            [0.0, 0.0, 0.0],              # D = 0 -> TRE = FRE / 2
            [20.0, 0.0, 0.0],             # D = R -> TRE = (FRE / 2) * sqrt(2)
            [20.0, -20.0, 20.0],          # D = sqrt(3)*R -> TRE = (FRE / 2) * 2 = FRE
        ],
        dtype=np.float64,
    )
    thr = DualScanMarkerThresholds(
        min_marker_count=6,
        min_pairwise_marker_spacing_mm=20.0,
        max_pairwise_length_mismatch_mm=1.0,
        max_fre_rms_mm=0.50,
        max_predicted_tre_mm=0.50,
        min_marker_convex_span_mm=35.0,
        min_non_coplanar_thickness_mm=10.0,
    )
    qc = evaluate_dual_scan_marker_registration_qc(
        octa, denture_pert, target_implant_points_lps=targets, thresholds=thr
    )
    assert qc.passed is True
    # Analytical PCA singular values: s1 = s2 = s3 = sqrt(2) * R
    exp_s = math.sqrt(2.0) * radius
    assert qc.pca_singular_values_mm == pytest.approx((exp_s, exp_s, exp_s), rel=1e-12)
    # Analytical principal RMS radii: f_k = sqrt(4 * R^2 / 6) = R * sqrt(2/3)
    exp_f = radius * math.sqrt(2.0 / 3.0)
    assert qc.principal_radii_mm == pytest.approx((exp_f, exp_f, exp_f), rel=1e-12)
    # Analytical thickness: 2 * min(s3_pat, s3_den) / sqrt(6) = 2 * (R - delta) / sqrt(3)
    assert qc.non_coplanar_thickness_mm == pytest.approx(2.0 * (radius - delta) / math.sqrt(3.0), rel=1e-12)
    # Analytical FRE = delta, estimated FLE = delta * sqrt(6/4), TRE(D) = (delta / 2) * sqrt(1 + (D/R)^2)
    assert qc.fre_rms_mm == pytest.approx(delta, rel=1e-12)
    assert qc.estimated_fle_rms_mm == pytest.approx(delta * math.sqrt(1.5), rel=1e-12)
    assert qc.predicted_target_tre_mm == pytest.approx(
        (
            0.5 * delta,
            0.5 * delta * math.sqrt(2.0),
            delta,
        ),
        rel=1e-12,
    )

    # 1,200-trial 3D Kabsch Monte-Carlo verification on asymmetric 6-marker arch
    rng = np.random.default_rng(20261216)
    arch = _asymmetric_6_marker_denture_lps()
    mc_targets = np.array([[0.0, -20.0, 2.0], [22.0, 24.0, 14.0]], dtype=np.float64)
    sigma_1d = 0.12  # isotropic 3D FLE_rms = sqrt(3) * sigma_1d
    true_fle_rms = math.sqrt(3.0) * sigma_1d
    n_trials = 1200
    sq_fre_sum = 0.0
    sq_pred_tre = np.zeros(2, dtype=np.float64)
    sq_true_tre = np.zeros(2, dtype=np.float64)

    for _ in range(n_trials):
        noisy_den = arch + rng.normal(0.0, sigma_1d, size=arch.shape)
        res = evaluate_dual_scan_marker_registration_qc(
            arch,
            noisy_den,
            target_implant_points_lps=mc_targets,
            thresholds=_default_thresholds(
                max_pairwise_length_mismatch_mm=5.0,
                max_fre_rms_mm=5.0,
                max_predicted_tre_mm=5.0,
            ),
        )
        assert res.fre_rms_mm is not None and res.predicted_target_tre_mm is not None
        sq_fre_sum += res.fre_rms_mm ** 2
        sq_pred_tre += np.asarray(res.predicted_target_tre_mm, dtype=np.float64) ** 2
        tf = np.asarray(res.transform_denture_to_cbct_lps, dtype=np.float64)
        mapped_t = _apply_se3(mc_targets, tf[:3, :3], tf[:3, 3])
        sq_true_tre += np.sum((mapped_t - mc_targets) ** 2, axis=1)

    emp_fre_rms = math.sqrt(sq_fre_sum / n_trials)
    exp_fre_rms = true_fle_rms * math.sqrt(1.0 - 2.0 / 6.0)
    assert emp_fre_rms == pytest.approx(exp_fre_rms, rel=0.04)
    emp_tre_rms = np.sqrt(sq_true_tre / n_trials)
    pred_tre_rms = np.sqrt(sq_pred_tre / n_trials)
    assert pred_tre_rms[0] == pytest.approx(emp_tre_rms[0], rel=0.045)
    assert pred_tre_rms[1] == pytest.approx(emp_tre_rms[1], rel=0.045)


# =============================================================================
# 3. Closed Failure Modes: Reflection, Swapped Pair, Coplanar/Collinear, Lever-Arm TRE
# =============================================================================


@pytest.mark.parametrize(
    "mirror_normal",
    [
        (1.0, 0.0, 0.0),      # sagittal left-right DICOM mirror
        (0.0, 0.0, 1.0),      # axial slice-order flip
        (0.35, -0.61, 0.71),  # oblique reflection plane
    ],
)
def test_04_mirrored_reflected_denture_markers_flagged_reflection_detected(
    mirror_normal: Tuple[float, float, float]
) -> None:
    patient = _asymmetric_6_marker_denture_lps()
    n_vec = np.asarray(mirror_normal, dtype=np.float64)
    n_vec = n_vec / float(np.linalg.norm(n_vec))
    householder = np.eye(3, dtype=np.float64) - 2.0 * np.outer(n_vec, n_vec)
    assert float(np.linalg.det(householder)) == pytest.approx(-1.0, abs=1e-12)

    # Apply improper reflection PLUS proper rotation & 1000 mm translation
    rot = _rodrigues_so3((-0.5, 0.3, 0.8), 0.92)
    denture_mirrored = _apply_se3(patient @ householder.T, rot, np.array([-1000.0, 1000.0, -1000.0]))

    qc = evaluate_dual_scan_marker_registration_qc(
        patient,
        denture_mirrored,
        target_implant_points_lps=[(5.0, -15.0, 4.0)],
        thresholds=_default_thresholds(max_fre_rms_mm=100.0, max_predicted_tre_mm=100.0),
    )
    qc.validate()
    # Reflection is an isometry: pairwise distances match to < 1e-12, yet chirality fails!
    assert qc.max_pairwise_length_mismatch_mm is not None
    assert qc.max_pairwise_length_mismatch_mm < 1e-11
    assert qc.reflection_detected is True
    assert qc.kabsch_unconstrained_det == pytest.approx(-1.0, abs=1e-12)
    assert qc.passed is False
    assert qc.status == "FAIL"
    assert qc.failure_reasons == ("REFLECTION_DETECTED",)
    # Proper-rotation Kabsch output MUST still be in SO(3) (det = +1), never O(3)\SO(3).
    tf = np.asarray(qc.transform_denture_to_cbct_lps, dtype=np.float64)
    frames_mod.assert_rigid(tf)
    assert float(np.linalg.det(tf[:3, :3])) == pytest.approx(1.0, abs=1e-12)

    diag = dual_scan_marker_diagnostics(qc)
    assert diag["passed"] is False and "REFLECTION_DETECTED" in diag["failure_reasons"]  # type: ignore[operator]


@pytest.mark.parametrize("swap_pair", [(0, 1), (1, 2), (2, 4), (0, 5)])
def test_05_swapped_marker_pair_and_isolated_correspondence_length_mismatch_fail(
    swap_pair: Tuple[int, int]
) -> None:
    denture = _asymmetric_6_marker_denture_lps()
    rot = _rodrigues_so3((0.2, 0.9, -0.35), 0.77)
    patient = _apply_se3(denture, rot, np.array([15.0, -22.0, 9.0]))

    swapped = denture.copy()
    i, j = swap_pair
    swapped[[i, j]] = swapped[[j, i]]

    qc = evaluate_dual_scan_marker_registration_qc(
        patient,
        swapped,
        target_implant_points_lps=[(4.0, -16.0, 3.0)],
        thresholds=_default_thresholds(),
    )
    qc.validate()
    assert qc.passed is False
    assert qc.status == "FAIL"
    assert "CORRESPONDENCE_LENGTH_MISMATCH" in qc.failure_reasons
    assert qc.max_pairwise_length_mismatch_mm is not None
    assert qc.max_pairwise_length_mismatch_mm > 5.0

    # Isolated subtle length mismatch (0.55 mm > 0.40 mm mismatch limit while FRE < 0.35 mm!)
    subtle_den = denture.copy()
    subtle_den[0, 0] -= 0.55  # stretches d(0, 5) by ~0.50 mm while RMS FRE across 6 markers is ~0.20 mm
    qc_subtle = evaluate_dual_scan_marker_registration_qc(
        patient,
        subtle_den,
        thresholds=_default_thresholds(
            max_pairwise_length_mismatch_mm=0.40,
            max_fre_rms_mm=0.35,
            max_predicted_tre_mm=0.50,
        ),
    )
    qc_subtle.validate()
    assert qc_subtle.fre_rms_mm is not None and qc_subtle.fre_rms_mm <= 0.35
    assert qc_subtle.passed is False
    assert qc_subtle.failure_reasons == ("CORRESPONDENCE_LENGTH_MISMATCH",)


def test_06_coplanar_nearly_coplanar_and_collinear_markers_fail() -> None:
    # 1. Exact coplanar 6-marker arch (z = 0) under SE(3) 1000 mm
    coplanar_local = _asymmetric_6_marker_denture_lps()
    coplanar_local[:, 2] = 0.0
    r_p = _rodrigues_so3((0.6, -0.3, 0.74), 1.12)
    r_d = _rodrigues_so3((-0.4, 0.8, 0.42), 0.63)
    pat_cop = _apply_se3(coplanar_local, r_p, np.array([1000.0, -1000.0, 1000.0]))
    den_cop = _apply_se3(coplanar_local, r_d, np.array([-1000.0, 1000.0, -1000.0]))

    qc_cop = evaluate_dual_scan_marker_registration_qc(
        pat_cop,
        den_cop,
        target_implant_points_lps=_apply_se3(np.array([[0.0, -15.0, 8.0]]), r_p, np.array([1000.0, -1000.0, 1000.0])),
        thresholds=_default_thresholds(),
    )
    qc_cop.validate()
    assert qc_cop.passed is False
    assert qc_cop.status == "FAIL"
    assert qc_cop.non_coplanar_thickness_mm is not None and qc_cop.non_coplanar_thickness_mm < 1e-12
    assert qc_cop.reflection_detected is False
    assert qc_cop.failure_reasons == ("COLLINEAR_OR_COPLANAR_MARKERS",)

    # 2. Orthogonal 2-plane hexagon slab thickness = 1.0 mm (< min_non_coplanar_thickness_mm = 4.0 mm)
    angles6 = [k * math.pi / 3.0 for k in range(6)]
    shallow = np.array(
        [[22.0 * math.cos(a), 22.0 * math.sin(a), 0.5 if (i % 2 == 1) else -0.5] for i, a in enumerate(angles6)],
        dtype=np.float64,
    )
    qc_shallow = evaluate_dual_scan_marker_registration_qc(shallow, shallow, thresholds=_default_thresholds())
    qc_shallow.validate()
    assert qc_shallow.non_coplanar_thickness_mm == pytest.approx(1.0, abs=1e-12)
    assert qc_shallow.passed is False
    assert qc_shallow.failure_reasons == ("COLLINEAR_OR_COPLANAR_MARKERS",)

    # 3. 1D collinear 6-marker line (rank = 1 -> underdetermined 3D rotation -> transform/FRE/TRE are None)
    collinear = np.array([[float(k) * 10.0, 0.0, 0.0] for k in range(6)], dtype=np.float64)
    pat_col = _apply_se3(collinear, r_p, np.array([1000.0, -1000.0, 1000.0]))
    den_col = _apply_se3(collinear, r_d, np.array([-1000.0, 1000.0, -1000.0]))
    qc_col = evaluate_dual_scan_marker_registration_qc(
        pat_col,
        den_col,
        target_implant_points_lps=_apply_se3(np.array([[25.0, 5.0, 0.0]]), r_p, np.array([1000.0, -1000.0, 1000.0])),
        thresholds=_default_thresholds(),
    )
    qc_col.validate()
    assert qc_col.passed is False
    assert qc_col.failure_reasons == ("COLLINEAR_OR_COPLANAR_MARKERS",)
    assert qc_col.transform_denture_to_cbct_lps is None
    assert qc_col.fre_rms_mm is None
    assert qc_col.predicted_target_tre_mm is None
    assert qc_col.max_predicted_tre_mm is None
    diag_col = dual_scan_marker_diagnostics(qc_col)
    assert diag_col["passed"] is False and diag_col["fre_rms_mm"] is None


def test_07_high_lever_arm_fitzpatrick_tre_fail_while_fre_and_all_other_gates_pass() -> None:
    """Anterior-clustered 6 non-coplanar denture markers with modest 0.21 mm FRE:
    anterior implant target PASSES, while posterior molar implant apex FAILS purely
    on PREDICTED_TRE_EXCEEDED due to lever-arm amplification.
    """
    anterior_markers = np.array(
        [
            [-13.0, -15.0, -2.8],
            [-8.0, -21.0, 2.9],
            [-2.5, -24.5, -2.7],
            [3.0, -24.0, 2.8],
            [8.5, -20.5, -2.9],
            [13.5, -14.5, 2.7],
        ],
        dtype=np.float64,
    )
    # Modest marker localization perturbation (~0.21 mm FRE <= 0.35 mm max_fre_rms_mm)
    pert = np.array(
        [
            [0.14, -0.11, 0.12],
            [-0.13, 0.12, -0.10],
            [0.11, 0.10, -0.13],
            [-0.12, -0.11, 0.14],
            [0.13, -0.12, -0.11],
            [-0.13, 0.12, 0.08],
        ],
        dtype=np.float64,
    )
    denture_noisy = anterior_markers + pert
    thr = DualScanMarkerThresholds(
        min_marker_count=6,
        min_pairwise_marker_spacing_mm=5.0,
        max_pairwise_length_mismatch_mm=0.60,
        max_fre_rms_mm=0.35,
        max_predicted_tre_mm=0.45,
        min_marker_convex_span_mm=24.0,
        min_non_coplanar_thickness_mm=4.0,
    )

    # Anterior incisor target near marker centroid -> low lever arm -> PASS
    qc_ant = evaluate_dual_scan_marker_registration_qc(
        anterior_markers,
        denture_noisy,
        target_implant_points_lps=[(0.0, -20.0, 2.0)],
        thresholds=thr,
    )
    qc_ant.validate()
    assert qc_ant.passed is True
    assert qc_ant.fre_rms_mm is not None and 0.15 < qc_ant.fre_rms_mm <= 0.35
    assert qc_ant.max_predicted_tre_mm is not None and qc_ant.max_predicted_tre_mm <= 0.45

    # Posterior 2nd molar implant platform & apex (~48 mm posterior lever arm) -> FAIL
    qc_post = evaluate_dual_scan_marker_registration_qc(
        anterior_markers,
        denture_noisy,
        target_implant_points_lps=[
            (-24.0, 22.0, 2.0),   # FDI 47 platform
            (-24.0, 22.0, 13.5),  # FDI 47 apex near mandibular canal
        ],
        thresholds=thr,
    )
    qc_post.validate()
    assert qc_post.fre_rms_mm == pytest.approx(qc_ant.fre_rms_mm, abs=1e-15)
    assert qc_post.fre_rms_mm <= thr.max_fre_rms_mm
    assert qc_post.max_predicted_tre_mm is not None and qc_post.max_predicted_tre_mm > 0.60
    assert qc_post.passed is False
    assert qc_post.status == "FAIL"
    assert qc_post.failure_reasons == ("PREDICTED_TRE_EXCEEDED",)


def test_08_insufficient_count_mismatch_too_close_duplicate_span_and_fre_exceeded() -> None:
    base = _asymmetric_6_marker_denture_lps()
    thr = _default_thresholds()

    # 1. INSUFFICIENT_MARKERS (N=4 < min_marker_count=6, and N=2 < 3)
    qc_4 = evaluate_dual_scan_marker_registration_qc(base[:4], base[:4], thresholds=thr)
    qc_4.validate()
    assert qc_4.passed is False and "INSUFFICIENT_MARKERS" in qc_4.failure_reasons

    qc_2 = evaluate_dual_scan_marker_registration_qc(base[:2], base[:2], thresholds=thr)
    qc_2.validate()
    assert qc_2.passed is False and qc_2.failure_reasons == ("INSUFFICIENT_MARKERS",)
    assert qc_2.fre_rms_mm is None and qc_2.transform_denture_to_cbct_lps is None

    qc_0 = evaluate_dual_scan_marker_registration_qc([], [], thresholds=thr)
    qc_0.validate()
    assert qc_0.passed is False and qc_0.failure_reasons == ("INSUFFICIENT_MARKERS",)

    # 2. MARKER_COUNT_MISMATCH ((6, 5) and (6, 7))
    qc_65 = evaluate_dual_scan_marker_registration_qc(base, base[:5], target_implant_points_lps=[(0.0, 0.0, 0.0)], thresholds=thr)
    qc_65.validate()
    assert qc_65.passed is False
    assert qc_65.failure_reasons == ("INSUFFICIENT_MARKERS", "MARKER_COUNT_MISMATCH")
    assert qc_65.predicted_target_tre_mm is None
    assert dual_scan_marker_diagnostics(qc_65)["failure_reasons"] == [
        "INSUFFICIENT_MARKERS",
        "MARKER_COUNT_MISMATCH",
    ]

    ext7 = np.vstack([base, [[0.0, 18.0, -3.5]]])
    qc_67 = evaluate_dual_scan_marker_registration_qc(base, ext7, thresholds=thr)
    qc_67.validate()
    assert qc_67.failure_reasons == ("MARKER_COUNT_MISMATCH",)

    # 3. COINCIDENT_OR_TOO_CLOSE_MARKERS (including AUDIT-V295 P1-1 point-tiling attack!)
    tiled = np.vstack([base[:4], base[:2]])
    qc_tiled = evaluate_dual_scan_marker_registration_qc(tiled, tiled, thresholds=thr)
    qc_tiled.validate()
    assert qc_tiled.min_pairwise_marker_spacing_mm == 0.0
    assert qc_tiled.passed is False
    assert "COINCIDENT_OR_TOO_CLOSE_MARKERS" in qc_tiled.failure_reasons

    # 4. MARKER_SPAN_INSUFFICIENT (scaled down 0.5x -> span ~24.8 mm < 35.0 mm while spacing > 5.0 mm)
    compact = 0.5 * base
    qc_span = evaluate_dual_scan_marker_registration_qc(
        compact,
        compact,
        thresholds=_default_thresholds(
            min_pairwise_marker_spacing_mm=5.0,
            min_marker_convex_span_mm=35.0,
            min_non_coplanar_thickness_mm=2.0,
        ),
    )
    qc_span.validate()
    assert qc_span.failure_reasons == ("MARKER_SPAN_INSUFFICIENT",)

    # 5. FRE_EXCEEDED (isolated: FRE > 0.20 mm while centroid target TRE < 0.50 mm & mismatch <= 1.0 mm)
    den_fre = base.copy()
    den_fre[:, 2] += np.array([0.28, -0.28, 0.28, -0.28, 0.28, -0.28])
    qc_fre = evaluate_dual_scan_marker_registration_qc(
        base,
        den_fre,
        target_implant_points_lps=[tuple(np.mean(base, axis=0))],
        thresholds=_default_thresholds(
            max_pairwise_length_mismatch_mm=1.0,
            max_fre_rms_mm=0.20,
            max_predicted_tre_mm=0.50,
        ),
    )
    qc_fre.validate()
    assert qc_fre.failure_reasons == ("FRE_EXCEEDED",)


# =============================================================================
# 4. Independent SE(3) 1000 mm Invariance (< 1e-11) & 1-ULP Scale-Aware Boundaries
# =============================================================================


def test_09_independent_se3_1000mm_invariance_both_frames_and_equivariance() -> None:
    rng = np.random.default_rng(117015)
    base_pat = _asymmetric_6_marker_denture_lps()
    # Include deterministic realistic noise so FRE, FLE, and TRE are strictly non-zero!
    base_den = base_pat + np.array(
        [
            [0.09, -0.06, 0.08],
            [-0.08, 0.07, -0.05],
            [0.05, 0.08, -0.07],
            [-0.07, -0.05, 0.09],
            [0.08, -0.07, -0.06],
            [-0.07, 0.03, 0.01],
        ],
        dtype=np.float64,
    )
    base_targets = np.array(
        [
            [-18.0, 10.0, 2.0],
            [-18.0, 10.0, 13.0],
            [15.0, -12.0, 11.0],
        ],
        dtype=np.float64,
    )
    thr = _default_thresholds()
    qc0 = evaluate_dual_scan_marker_registration_qc(
        base_pat, base_den, target_implant_points_lps=base_targets, thresholds=thr
    )
    assert qc0.passed is True
    tf0 = np.asarray(qc0.transform_denture_to_cbct_lps, dtype=np.float64)

    for trial in range(12):
        ax_p = tuple(float(v) for v in rng.normal(size=3))
        ax_d = tuple(float(v) for v in rng.normal(size=3))
        ang_p = float(rng.uniform(0.2, 2.9))
        ang_d = float(rng.uniform(0.2, 2.9))
        r_pat = _rodrigues_so3(ax_p, ang_p)  # type: ignore[arg-type]
        r_den = _rodrigues_so3(ax_d, ang_d)  # type: ignore[arg-type]
        signs_p = np.where(rng.integers(0, 2, size=3) == 0, -1.0, 1.0)
        signs_d = np.where(rng.integers(0, 2, size=3) == 0, -1.0, 1.0)
        t_pat = signs_p * rng.uniform(1000.0, 2500.0, size=3)
        t_den = signs_d * rng.uniform(1000.0, 2500.0, size=3)

        pat_se3 = _apply_se3(base_pat, r_pat, t_pat)
        tgt_se3 = _apply_se3(base_targets, r_pat, t_pat)
        den_se3 = _apply_se3(base_den, r_den, t_den)

        qc_k = evaluate_dual_scan_marker_registration_qc(
            pat_se3, den_se3, target_implant_points_lps=tgt_se3, thresholds=thr
        )
        qc_k.validate()
        assert qc_k.passed == qc0.passed
        assert qc_k.status == qc0.status
        assert qc_k.failure_reasons == qc0.failure_reasons
        assert qc_k.reflection_detected is qc0.reflection_detected

        for attr in (
            "min_pairwise_marker_spacing_mm",
            "max_pairwise_length_mismatch_mm",
            "marker_convex_span_mm",
            "non_coplanar_thickness_mm",
            "fre_rms_mm",
            "max_marker_residual_mm",
            "estimated_fle_rms_mm",
            "max_predicted_tre_mm",
        ):
            v0 = getattr(qc0, attr)
            vk = getattr(qc_k, attr)
            assert abs(float(vk) - float(v0)) < 1e-11, f"trial={trial} {attr}: |{vk} - {v0}| >= 1e-11"

        for tup_attr in (
            "pca_singular_values_mm",
            "denture_pca_singular_values_mm",
            "principal_radii_mm",
            "marker_residuals_mm",
            "target_lever_arm_factors",
            "predicted_target_tre_mm",
        ):
            arr0 = np.asarray(getattr(qc0, tup_attr), dtype=np.float64)
            arrk = np.asarray(getattr(qc_k, tup_attr), dtype=np.float64)
            assert float(np.max(np.abs(arrk - arr0))) < 1e-11, f"trial={trial} {tup_attr}"

        # Equivariance: T_k == T_pat @ T_0 @ inv(T_den)
        tf_pat = _make_se3_4x4(r_pat, t_pat)
        tf_den = _make_se3_4x4(r_den, t_den)
        tf_expected = tf_pat @ tf0 @ frames_mod.inverse_rigid(tf_den)
        tf_k = np.asarray(qc_k.transform_denture_to_cbct_lps, dtype=np.float64)
        assert float(np.max(np.abs(tf_k[:3, :3] - tf_expected[:3, :3]))) < 1e-12
        mapped_k = frames_mod.apply(tf_k, den_se3)
        mapped_exp = frames_mod.apply(tf_pat, frames_mod.apply(tf0, base_den))
        assert float(np.max(np.abs(mapped_k - mapped_exp))) < 1e-11


@pytest.mark.parametrize("scale_factor", [0.05, 1.0, 20.0])
def test_10_scale_aware_exact_1_ulp_threshold_boundary_consistency(scale_factor: float) -> None:
    pat = scale_factor * _asymmetric_6_marker_denture_lps()
    den = pat + scale_factor * np.array(
        [
            [0.08, -0.05, 0.06],
            [-0.07, 0.06, -0.04],
            [0.04, 0.07, -0.06],
            [-0.06, -0.04, 0.08],
            [0.07, -0.06, -0.05],
            [-0.06, 0.02, 0.01],
        ],
        dtype=np.float64,
    )
    targets = scale_factor * np.array([[10.0, -14.0, 9.0]], dtype=np.float64)
    loose = DualScanMarkerThresholds(
        min_marker_count=6,
        min_pairwise_marker_spacing_mm=1e-6,
        max_pairwise_length_mismatch_mm=1e6,
        max_fre_rms_mm=1e6,
        max_predicted_tre_mm=1e6,
        min_marker_convex_span_mm=1e-6,
        min_non_coplanar_thickness_mm=1e-6,
    )
    ref = evaluate_dual_scan_marker_registration_qc(
        pat, den, target_implant_points_lps=targets, thresholds=loose
    )
    assert ref.passed is True

    # Exact equality at all 6 measured values -> PASS (and stays PASS across 20/20 SE(3) 1000 mm frames)
    exact_thr = DualScanMarkerThresholds(
        min_marker_count=6,
        min_pairwise_marker_spacing_mm=float(ref.min_pairwise_marker_spacing_mm),  # type: ignore[arg-type]
        max_pairwise_length_mismatch_mm=float(ref.max_pairwise_length_mismatch_mm),  # type: ignore[arg-type]
        max_fre_rms_mm=float(ref.fre_rms_mm),  # type: ignore[arg-type]
        max_predicted_tre_mm=float(ref.max_predicted_tre_mm),  # type: ignore[arg-type]
        min_marker_convex_span_mm=float(ref.marker_convex_span_mm),  # type: ignore[arg-type]
        min_non_coplanar_thickness_mm=float(ref.non_coplanar_thickness_mm),  # type: ignore[arg-type]
    )
    qc_exact = evaluate_dual_scan_marker_registration_qc(
        pat, den, target_implant_points_lps=targets, thresholds=exact_thr
    )
    assert qc_exact.passed is True and qc_exact.failure_reasons == ()

    rng = np.random.default_rng(11710 + int(round(scale_factor * 100)))
    for _ in range(20):
        ax_p = rng.normal(size=3)
        ax_d = rng.normal(size=3)
        r_p = _rodrigues_so3((float(ax_p[0]), float(ax_p[1]), float(ax_p[2])), float(rng.uniform(0.1, 3.0)))
        r_d = _rodrigues_so3((float(ax_d[0]), float(ax_d[1]), float(ax_d[2])), float(rng.uniform(0.1, 3.0)))
        t_p = rng.uniform(-1000.0, 1000.0, size=3)
        t_d = rng.uniform(-1000.0, 1000.0, size=3)
        qc_se3 = evaluate_dual_scan_marker_registration_qc(
            _apply_se3(pat, r_p, t_p),
            _apply_se3(den, r_d, t_d),
            target_implant_points_lps=_apply_se3(targets, r_p, t_p),
            thresholds=exact_thr,
        )
        assert qc_se3.passed is True and qc_se3.failure_reasons == ()
        diag_se3 = dual_scan_marker_diagnostics(qc_se3)
        assert diag_se3["status"] == "PASS"

    # Violate each threshold beyond scale-aware boundary tolerance (2*tol & 1e-4) -> exact single failure reason!
    def _tol(v: float) -> float:
        return 1.0e-9 * max(1.0, abs(v))

    boundary_cases = [
        (
            "min_pairwise_marker_spacing_mm",
            float(ref.min_pairwise_marker_spacing_mm),  # type: ignore[arg-type]
            +1.0,
            "COINCIDENT_OR_TOO_CLOSE_MARKERS",
        ),
        (
            "max_pairwise_length_mismatch_mm",
            float(ref.max_pairwise_length_mismatch_mm),  # type: ignore[arg-type]
            -1.0,
            "CORRESPONDENCE_LENGTH_MISMATCH",
        ),
        (
            "max_fre_rms_mm",
            float(ref.fre_rms_mm),  # type: ignore[arg-type]
            -1.0,
            "FRE_EXCEEDED",
        ),
        (
            "max_predicted_tre_mm",
            float(ref.max_predicted_tre_mm),  # type: ignore[arg-type]
            -1.0,
            "PREDICTED_TRE_EXCEEDED",
        ),
        (
            "min_marker_convex_span_mm",
            float(ref.marker_convex_span_mm),  # type: ignore[arg-type]
            +1.0,
            "MARKER_SPAN_INSUFFICIENT",
        ),
        (
            "min_non_coplanar_thickness_mm",
            float(ref.non_coplanar_thickness_mm),  # type: ignore[arg-type]
            +1.0,
            "COLLINEAR_OR_COPLANAR_MARKERS",
        ),
    ]
    for field_name, ref_val, direction, expected_code in boundary_cases:
        for delta in (2.0 * _tol(ref_val), 1.0e-4):
            bad_val = ref_val + direction * delta
            if bad_val <= 0.0:
                continue
            tight_thr = dataclasses.replace(loose, **{field_name: bad_val})
            qc_fail_b = evaluate_dual_scan_marker_registration_qc(
                pat, den, target_implant_points_lps=targets, thresholds=tight_thr
            )
            assert qc_fail_b.passed is False
            assert qc_fail_b.failure_reasons == (expected_code,)
            diag_b = dual_scan_marker_diagnostics(qc_fail_b)
            assert diag_b["failure_reasons"] == [expected_code]


# =============================================================================
# 5. Strict Input Type, Scalar & Container Guards
# =============================================================================


def test_11_rejects_bool_nan_inf_overflow_evilfloat_userlist_and_accepts_numpy_scalars() -> None:
    pts = _asymmetric_6_marker_denture_lps()
    thr = _default_thresholds()

    # Standard NumPy scalars & tuple/list of tuples ARE accepted cleanly.
    np_thr = DualScanMarkerThresholds(
        min_marker_count=np.int64(6),  # type: ignore[arg-type]
        min_pairwise_marker_spacing_mm=np.float64(8.0),  # type: ignore[arg-type]
        max_pairwise_length_mismatch_mm=np.float32(0.40),  # type: ignore[arg-type]
        max_fre_rms_mm=np.float64(0.35),  # type: ignore[arg-type]
        max_predicted_tre_mm=np.float64(0.50),  # type: ignore[arg-type]
        min_marker_convex_span_mm=np.float64(35.0),  # type: ignore[arg-type]
        min_non_coplanar_thickness_mm=np.float64(4.0),  # type: ignore[arg-type]
    )
    qc_np = evaluate_dual_scan_marker_registration_qc(
        [tuple(np.float64(c) for c in row) for row in pts],
        tuple(list(map(float, row)) for row in pts),
        target_implant_points_lps=(),
        thresholds=np_thr,
    )
    assert qc_np.passed is True and qc_np.max_predicted_tre_mm is None and qc_np.predicted_target_tre_mm == ()

    # Reject forbidden containers (UserList, deque, EvilList, EvilTuple, generator, dict, set, 1D, (N,2), (N,4))
    bad_arrays: List[Any] = [
        collections.UserList(pts.tolist()),
        [collections.UserList(row) for row in pts.tolist()],
        collections.deque(pts.tolist()),
        [collections.deque(row) for row in pts.tolist()],
        _EvilList(pts.tolist()),
        _EvilTuple(tuple(map(tuple, pts.tolist()))),
        (row for row in pts.tolist()),
        None,
        "markers",
        123,
        [1.0, 2.0, 3.0],
        pts[:, :2],
        np.hstack([pts, np.ones((6, 1))]),
        pts[:, :, None],
        np.ones((6, 3), dtype=bool),
    ]
    # Reject bool, np.bool_, NaN, +-Inf, 1e200, 10**400, EvilFloat, EvilInt inside coordinates
    for bad_scalar in (
        True,
        False,
        np.bool_(True),
        float("nan"),
        float("inf"),
        float("-inf"),
        1e200,
        -1e200,
        10**400,
        -(10**400),
        _EvilFloat(1.0),
        _EvilInt(1),
        "1.0",
        None,
    ):
        corrupted = pts.tolist()
        corrupted[0] = [bad_scalar, 0.0, 0.0]
        bad_arrays.append(corrupted)
        obj_arr = pts.astype(object)
        obj_arr[1, 2] = bad_scalar
        bad_arrays.append(obj_arr)

    for bad_in in bad_arrays:
        with pytest.raises(DualScanMarkerQCError):
            evaluate_dual_scan_marker_registration_qc(bad_in, pts, thresholds=thr)
        with pytest.raises(DualScanMarkerQCError):
            evaluate_dual_scan_marker_registration_qc(pts, bad_in, thresholds=thr)
        with pytest.raises(DualScanMarkerQCError):
            evaluate_dual_scan_marker_registration_qc(
                pts, pts, target_implant_points_lps=bad_in, thresholds=thr
            )

    # Reject invalid threshold values & types
    for bad_thr_kw in (
        {"min_marker_count": 2},
        {"min_marker_count": True},
        {"min_marker_count": 6.0},
        {"min_marker_count": _EvilInt(6)},
        {"min_marker_count": 10**400},
        {"min_pairwise_marker_spacing_mm": 0.0},
        {"min_pairwise_marker_spacing_mm": -1.0},
        {"max_pairwise_length_mismatch_mm": 0.0},
        {"max_fre_rms_mm": float("nan")},
        {"max_fre_rms_mm": float("inf")},
        {"max_fre_rms_mm": 1e200},
        {"max_fre_rms_mm": 10**400},
        {"max_fre_rms_mm": True},
        {"max_predicted_tre_mm": _EvilFloat(0.5)},
        {"min_marker_convex_span_mm": 0.0},
        {"min_non_coplanar_thickness_mm": -0.1},
    ):
        base_kw = thr.to_dict()
        base_kw.update(bad_thr_kw)
        with pytest.raises(DualScanMarkerQCError):
            DualScanMarkerThresholds(**base_kw)  # type: ignore[arg-type]


# =============================================================================
# 6. Forged PASS, EvilStr Keys, @property Descriptors & Monkeypatch Resistance
# =============================================================================


def test_12_forged_pass_evilstr_property_shadowing_and_monkeypatch_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pat = _asymmetric_6_marker_denture_lps()
    den_noisy = pat.copy()
    den_noisy[:, 2] += np.array([0.45, -0.45, 0.45, -0.45, 0.45, -0.45])
    thr = _default_thresholds(max_pairwise_length_mismatch_mm=2.0, max_fre_rms_mm=0.30, max_predicted_tre_mm=0.35)

    qc_fail = evaluate_dual_scan_marker_registration_qc(
        pat, den_noisy, target_implant_points_lps=[(30.0, -35.0, 20.0)], thresholds=thr
    )
    assert qc_fail.passed is False
    assert "FRE_EXCEEDED" in qc_fail.failure_reasons
    assert "PREDICTED_TRE_EXCEEDED" in qc_fail.failure_reasons

    qc_pass = evaluate_dual_scan_marker_registration_qc(
        pat, pat, target_implant_points_lps=[(5.0, -10.0, 4.0)], thresholds=thr
    )
    assert qc_pass.passed is True

    # Construct forged mutations via copy.copy + object.__setattr__
    tampered_cases: List[Any] = []

    def _forge(base_obj: DualScanMarkerRegistrationQC, **updates: Any) -> DualScanMarkerRegistrationQC:
        c = copy.copy(base_obj)
        for k, v in updates.items():
            object.__setattr__(c, k, v)
        return c

    tampered_cases.extend(
        [
            _forge(qc_fail, passed=True, status="PASS", failure_reasons=()),
            _forge(qc_fail, passed=True),
            _forge(qc_fail, status="PASS"),
            _forge(qc_fail, failure_reasons=()),
            _forge(qc_fail, failure_reasons=("PREDICTED_TRE_EXCEEDED", "FRE_EXCEEDED")),  # non-canonical order
            _forge(qc_fail, failure_reasons=("UNKNOWN_CUSTOM_REASON",)),
            _forge(qc_fail, failure_reasons=(_EvilStr("FRE_EXCEEDED"),)),
            _forge(qc_pass, evidence_tier="APPROVED"),
            _forge(qc_pass, review_mode="approved"),
            _forge(qc_pass, requires_doctor_confirmation=False),
            _forge(qc_pass, phi_free=False),
            _forge(qc_pass, frame="RAS"),
            _forge(qc_pass, case_id=_EvilStr("DS-46")),
            _forge(qc_pass, fre_rms_mm=0.10),  # contradicts residuals == 0
            _forge(qc_pass, non_coplanar_thickness_mm=99.0),  # contradicts PCA s3
            _forge(qc_pass, principal_radii_mm=(100.0, 100.0, 100.0)),  # contradicts PCA
            _forge(
                qc_pass,
                rotation_denture_to_cbct_lps=((-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
                transform_denture_to_cbct_lps=(
                    (-1.0, 0.0, 0.0, 0.0),
                    (0.0, 1.0, 0.0, 0.0),
                    (0.0, 0.0, 1.0, 0.0),
                    (0.0, 0.0, 0.0, 1.0),
                ),
            ),  # det = -1 reflection matrix forged as rotation
            _forge(
                qc_pass,
                translation_denture_to_cbct_mm=(10.0, 0.0, 0.0),
                transform_denture_to_cbct_lps=(
                    (1.0, 0.0, 0.0, 10.0),
                    (0.0, 1.0, 0.0, 0.0),
                    (0.0, 0.0, 1.0, 0.0),
                    (0.0, 0.0, 0.0, 1.0),
                ),
            ),  # breaks centroid mapping consistency!
        ]
    )

    # Extra attribute & instance-level `validate` shadowing & EvilStr __dict__ key spoofing
    c_extra = copy.copy(qc_pass)
    object.__setattr__(c_extra, "extra_field", 1)
    tampered_cases.append(c_extra)

    c_shadow_val = copy.copy(qc_fail)
    object.__getattribute__(c_shadow_val, "__dict__")["validate"] = lambda: None
    tampered_cases.append(c_shadow_val)

    c_evil_key = copy.copy(qc_pass)
    d_evil = object.__getattribute__(c_evil_key, "__dict__")
    del d_evil["status"]
    d_evil[_EvilStr("status")] = "PASS"
    tampered_cases.append(c_evil_key)

    for bad_qc in tampered_cases:
        with pytest.raises((DualScanMarkerQCError, PhiF06GuardError)):
            DualScanMarkerRegistrationQC.validate(bad_qc)
        with pytest.raises((DualScanMarkerStepError, PhiF06GuardError)):
            dual_scan_marker_diagnostics(bad_qc)

    # Subclass & @property descriptor shadowing attacks
    class _SubQC(DualScanMarkerRegistrationQC):
        @property
        def passed(self) -> bool:  # type: ignore[override]
            return True

    sub_inst = object.__new__(_SubQC)
    object.__getattribute__(sub_inst, "__dict__").update(object.__getattribute__(qc_pass, "__dict__"))
    with pytest.raises(DualScanMarkerQCError):
        DualScanMarkerRegistrationQC.validate(sub_inst)
    with pytest.raises(DualScanMarkerStepError):
        dual_scan_marker_diagnostics(sub_inst)

    # MONKEYPATCH ATTACK: disable DualScanMarkerRegistrationQC.validate, DualScanMarkerThresholds.validate,
    # qc_mod._verify_qc_instance, AND frames_mod.assert_rigid -> dual_scan_marker_diagnostics MUST STILL BLOCK!
    monkeypatch.setattr(DualScanMarkerRegistrationQC, "validate", lambda self: None)
    monkeypatch.setattr(DualScanMarkerThresholds, "validate", lambda self: None)
    monkeypatch.setattr(qc_mod, "_verify_qc_instance", lambda inst: None)
    monkeypatch.setattr(frames_mod, "assert_rigid", lambda *a, **kw: None)
    monkeypatch.setattr(step_mod, "validate_clean_identifier", lambda v, **kw: str(v))

    for bad_qc in tampered_cases:
        with pytest.raises((DualScanMarkerStepError, PhiF06GuardError)):
            dual_scan_marker_diagnostics(bad_qc)


# =============================================================================
# 7. PHI / DICOM PS3.15 / F06 Zero-Echo & Clean Vietnamese Allowlist
# =============================================================================


_HOSTILE_PHI_DICOM_F06_VECTORS: List[Tuple[str, Tuple[str, ...]]] = [
    ("PatientName=NguyenVanA", ("PatientName", "NguyenVanA")),
    ("SITEPatientID_9988", ("PatientID", "9988")),
    ("AccessionNumber-77881", ("AccessionNumber", "77881")),
    ("StudyID-SYN", ("StudyID",)),
    ("StudyDate:20261216", ("StudyDate", "20261216")),
    ("OperatorsName_DrTran", ("OperatorsName", "DrTran")),
    ("InstitutionName=ClinicA", ("InstitutionName", "ClinicA")),
    ("Bệnh nhân Nguyễn Văn A", ("Nguyễn",)),
    ("Be\u0323nh nha\u0302n Tran B", ("Tran",)),
    ("Họ và tên: Lê Thị C", ("Thị",)),
    ("Ngày sinh: 1985-04-12", ("1985",)),
    ("Địa chỉ: 123 Lê Lợi", ("Lợi",)),
    ("Số điện thoại: 0912345678", ("0912345678",)),
    ("Căn cước 079090001234", ("079090001234",)),
    ("CCCD012345", ("012345",)),
    ("CMND012345", ("012345",)),
    ("MRN12345", ("12345",)),
    ("DOB19850412", ("19850412",)),
    ("D.O.B=19900101", ("19900101",)),
    ("123-45-6789", ("6789",)),
    ("123:456:7890", ("7890",)),
    ("doctor@clinic.vn", ("doctor", "clinic")),
    ("+84 912 345 678", ("912",)),
    ("C:\\Patients\\Nguyen.dcm", ("Patients", "Nguyen")),
    ("file:///tmp/secret_scan.dcm", ("secret",)),
    ("DS\u202e46", ()),
    ("DS\u200b46", ()),
    ("SITE_\u03b146", ()),
    ("Hounsfield_850", ("Hounsfield", "850")),
    ("SITE_850HU", ("850HU",)),
    ("GV_850", ("850",)),
    ("Misch_D2", ("Misch",)),
    ("Lekholm_Zarb_2", ("Lekholm", "Zarb")),
    ("D2", ()),
    ("D/2", ()),
    ("SITEd2", ("SITEd2",)),
    ("D-5", ()),
    ("bone_density_high", ("density",)),
    ("cortical_thickness", ("cortical",)),
    ("mật độ xương", ("xương",)),
    ("BMD_calibrated", ("calibrated",)),
]


@pytest.mark.parametrize(("hostile_str", "secrets"), _HOSTILE_PHI_DICOM_F06_VECTORS)
def test_13_phi_dicom_f06_rejected_with_zero_echo(
    hostile_str: str, secrets: Tuple[str, ...]
) -> None:
    pts = _asymmetric_6_marker_denture_lps()
    thr = _default_thresholds()
    clean_qc = evaluate_dual_scan_marker_registration_qc(pts, pts, thresholds=thr)

    with pytest.raises(PhiF06GuardError) as exc1:
        evaluate_dual_scan_marker_registration_qc(pts, pts, thresholds=thr, case_id=hostile_str)
    _assert_zero_echo(str(exc1.value), hostile_str, secrets)

    with pytest.raises(PhiF06GuardError) as exc2:
        dual_scan_marker_diagnostics(clean_qc, case_tag=hostile_str)
    _assert_zero_echo(str(exc2.value), hostile_str, secrets)

    forged = copy.copy(clean_qc)
    object.__setattr__(forged, "case_id", hostile_str)
    with pytest.raises(PhiF06GuardError) as exc3:
        dual_scan_marker_diagnostics(forged, case_tag="DS-46")
    _assert_zero_echo(str(exc3.value), hostile_str, secrets)


def test_14_all_47_dicom_ps315_tags_blocked_and_clean_vietnamese_allowlist_passes() -> None:
    pts = _asymmetric_6_marker_denture_lps()
    thr = _default_thresholds()
    clean_qc = evaluate_dual_scan_marker_registration_qc(pts, pts, thresholds=thr)

    for tag in sorted(DICOM_FORBIDDEN_IDENTIFIER_TAGS):
        payload = f"TAG_{tag}_99"
        with pytest.raises(PhiF06GuardError) as exc:
            dual_scan_marker_diagnostics(clean_qc, case_tag=payload)
        assert tag not in str(exc.value)

    clean_allowlist = (
        "DS-46",
        "IMP-46",
        "ARCH-U1",
        "QUAD_1",
        "ID_1",
        "CAD_2",
        "SITE_ID_4",
        "MOD_1",
        "END_4",
        "SEED_2",
        "BUILD_1",
        "GRID_3",
        "FIELD_1",
        "record",
        "coord",
        "accord",
        "adobe",
        "3D",
        "thu_nghiem_1",
        "chu_vi_1",
        "huấn_luyện_mô_hình",
        "Ca mất răng toàn bộ: hàm dưới",
        "Máng hướng dẫn hai lần quét: hàm trên",
        "Kiểm đối xứng hai bên: đạt",
        "image_position_patient_mm",
    )
    for label in clean_allowlist:
        qc = evaluate_dual_scan_marker_registration_qc(pts, pts, thresholds=thr, case_id=label)
        summary = dual_scan_marker_diagnostics(qc, case_tag=label)
        assert summary["case_id"] == label
        assert summary["case_tag"] == label
        assert summary["phi_free"] is True
        raw_json = json.dumps(summary, allow_nan=False, ensure_ascii=False)
        assert json.loads(raw_json)["case_tag"] == label


# =============================================================================
# 8. ReviewGraph Immutability, Detached Draft & Real Bundles (real_lower / real_upper)
# =============================================================================


def test_15_review_graph_100pct_immutable_and_summary_detached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pts = _asymmetric_6_marker_denture_lps()
    thr = _default_thresholds()
    qc = evaluate_dual_scan_marker_registration_qc(
        pts, pts, target_implant_points_lps=[(2.0, -14.0, 5.0)], thresholds=thr
    )

    rg = ReviewGraph()
    rg.add(Artifact("cbct", "volume"))
    rg.add(Artifact("reg", "registration", depends_on=["cbct"]))
    snapshot_before = copy.deepcopy(vars(rg))

    for write_method in ("add", "transition", "new_version", "_log"):
        monkeypatch.setattr(
            ReviewGraph,
            write_method,
            lambda *a, **kw: pytest.fail(f"ReviewGraph.{write_method} must never be called"),
        )

    out = dual_scan_marker_diagnostics(qc, case_tag="DS-immutable", review_graph=rg)
    assert out["review_graph_mutated"] is False
    assert vars(rg) == snapshot_before

    # Mutating returned summary dict must NEVER affect frozen qc dataclass
    out["failure_reasons"].append("FRE_EXCEEDED")  # type: ignore[attr-defined]
    out["transform_denture_to_cbct_lps"][0][0] = 999.0  # type: ignore[index]
    assert qc.failure_reasons == ()
    assert qc.transform_denture_to_cbct_lps is not None and qc.transform_denture_to_cbct_lps[0][0] == pytest.approx(1.0)
    qc.validate()

    # Non-ReviewGraph object passed as review_graph fails closed with zero echo
    with pytest.raises(DualScanMarkerStepError) as exc:
        dual_scan_marker_diagnostics(qc, review_graph="PatientName=Secret")
    assert "Secret" not in str(exc.value) and "PatientName" not in str(exc.value)
    assert vars(rg) == snapshot_before


@pytest.mark.parametrize("case_key", ["real_lower", "real_upper"])
def test_16_real_demo_bundles_arch_derived_dual_scan_markers_and_se3_1000mm(case_key: str) -> None:
    try:
        from ImplantVNLib.logic.real_sample import get_real_bundle, real_bundle_dir
    except ImportError:
        pytest.skip("pydicom not installed in standalone python3; runs under .venv / PythonSlicer")
    try:
        available = (real_bundle_dir(case_key) / "manifest.json").is_file()
    except OSError:
        available = False
    if not available:
        pytest.skip(f"{case_key} demo bundle not mounted in sandbox")

    bundle = get_real_bundle(case_key)
    assert len(bundle.meshes) >= 1
    verts = np.asarray(bundle.meshes[0].vertices_lps, dtype=np.float64)
    assert verts.ndim == 2 and verts.shape[1] == 3 and len(verts) >= 100

    # Derive 6 well-separated non-coplanar arch-distributed marker positions from real mesh PCA frame
    c_mesh = np.mean(verts, axis=0)
    centered = verts - c_mesh[None, :]
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    proj = centered @ vt.T
    radii_xy = np.hypot(proj[:, 0], proj[:, 1])
    outer_mask = radii_xy >= float(np.percentile(radii_xy, 50.0))
    outer_idx = np.flatnonzero(outer_mask)
    outer_proj = proj[outer_idx]
    angles = np.arctan2(outer_proj[:, 1], outer_proj[:, 0])
    target_angles = np.linspace(-2.5, 2.5, 6)
    picked: List[np.ndarray] = []
    for s_idx, theta_c in enumerate(target_angles):
        ang_diff = np.abs(np.arctan2(np.sin(angles - theta_c), np.cos(angles - theta_c)))
        sector_local = np.flatnonzero(ang_diff <= 0.42)
        if len(sector_local) == 0:
            sector_local = np.argsort(ang_diff)[:16]
        z_vals = outer_proj[sector_local, 2]
        pick_in_sec = int(np.argmax(z_vals) if (s_idx % 2 == 0) else np.argmin(z_vals))
        picked.append(verts[outer_idx[sector_local[pick_in_sec]]])
    pat_markers = np.asarray(picked, dtype=np.float64)

    rot = _rodrigues_so3((0.31, -0.64, 0.70), 0.85)
    trans = np.array([1000.0, -1000.0, 1000.0], dtype=np.float64)
    den_markers = _apply_se3(pat_markers, rot, trans)
    implant_targets = np.vstack([c_mesh, c_mesh + np.array([0.0, 0.0, 10.0])])

    thr = DualScanMarkerThresholds(
        min_marker_count=6,
        min_pairwise_marker_spacing_mm=3.0,
        max_pairwise_length_mismatch_mm=0.25,
        max_fre_rms_mm=0.35,
        max_predicted_tre_mm=0.50,
        min_marker_convex_span_mm=20.0,
        min_non_coplanar_thickness_mm=1.0,
    )
    qc = evaluate_dual_scan_marker_registration_qc(
        pat_markers,
        den_markers,
        target_implant_points_lps=implant_targets,
        thresholds=thr,
        case_id=f"DS-{case_key}",
    )
    assert qc.passed is True and qc.fre_rms_mm is not None and qc.fre_rms_mm < 1e-11
    rg = ReviewGraph()
    rg.add(Artifact("reg", "registration"))
    rg_before = copy.deepcopy(vars(rg))
    diag = dual_scan_marker_diagnostics(qc, case_tag=f"tag-{case_key}", review_graph=rg)
    assert diag["status"] == "PASS" and diag["phi_free"] is True and vars(rg) == rg_before

    # Mirrored & swapped failure gates on real arch markers
    den_mirror = den_markers.copy()
    den_mirror[:, 0] = -den_mirror[:, 0]
    qc_mir = evaluate_dual_scan_marker_registration_qc(pat_markers, den_mirror, thresholds=thr, case_id=f"DS-{case_key}")
    assert qc_mir.passed is False and "REFLECTION_DETECTED" in qc_mir.failure_reasons

    den_swap = den_markers.copy()
    den_swap[[1, 2]] = den_swap[[2, 1]]
    qc_swp = evaluate_dual_scan_marker_registration_qc(pat_markers, den_swap, thresholds=thr, case_id=f"DS-{case_key}")
    assert qc_swp.passed is False and "CORRESPONDENCE_LENGTH_MISMATCH" in qc_swp.failure_reasons


# =============================================================================
# 9. V2-117 R2 · AUDIT-V2117 Closure Tests (P2-1, P2-2, P3-1)
# =============================================================================


def test_17_r2_p2_1_forged_self_consistent_residuals_and_tre_factors_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pat = _asymmetric_6_marker_denture_lps()
    den_noisy = pat.copy()
    den_noisy[:, 2] += np.array([0.45, -0.45, 0.45, -0.45, 0.45, -0.45])
    thr_tre = _default_thresholds(max_pairwise_length_mismatch_mm=2.0, max_fre_rms_mm=1.0, max_predicted_tre_mm=0.35)
    qc_tre_fail = evaluate_dual_scan_marker_registration_qc(
        pat, den_noisy, target_implant_points_lps=[(60.0, -70.0, 25.0)], thresholds=thr_tre
    )
    assert qc_tre_fail.failure_reasons == ("PREDICTED_TRE_EXCEEDED",)

    # Forgery #1 (Opus P2-1): lower target_lever_arm_factors to centroid bound 1/sqrt(N-2) & recompute TRE -> PASS
    g_min = 1.0 / math.sqrt(float(qc_tre_fail.n_cbct_markers - 2))
    tre_forged = float(qc_tre_fail.fre_rms_mm) * g_min  # type: ignore[arg-type]
    with pytest.raises(DualScanMarkerQCError):
        dataclasses.replace(
            qc_tre_fail,
            target_lever_arm_factors=(g_min,),
            predicted_target_tre_mm=(tre_forged,),
            max_predicted_tre_mm=tre_forged,
            failure_reasons=(),
            passed=True,
            status="PASS",
        )

    # Bypass __post_init__ via copy.copy + object.__setattr__ -> BOTH validate() & diagnostics MUST reject
    forged_tre_obj = copy.copy(qc_tre_fail)
    for k, v in (
        ("target_lever_arm_factors", (g_min,)),
        ("predicted_target_tre_mm", (tre_forged,)),
        ("max_predicted_tre_mm", tre_forged),
        ("failure_reasons", ()),
        ("passed", True),
        ("status", "PASS"),
    ):
        object.__setattr__(forged_tre_obj, k, v)

    # Forgery #2 (Opus P2-1): scale residuals*0.7 & recompute FRE/FLE/TRE -> PASS on FRE_EXCEEDED
    thr_fre = _default_thresholds(max_pairwise_length_mismatch_mm=2.0, max_fre_rms_mm=0.35, max_predicted_tre_mm=5.0)
    qc_fre_fail = evaluate_dual_scan_marker_registration_qc(
        pat, den_noisy, target_implant_points_lps=[(5.0, -10.0, 4.0)], thresholds=thr_fre
    )
    assert qc_fre_fail.failure_reasons == ("FRE_EXCEEDED",)
    scaled_res = tuple(r * 0.7 for r in qc_fre_fail.marker_residuals_mm)  # type: ignore[union-attr]
    scaled_fre = math.sqrt(sum(r * r for r in scaled_res) / len(scaled_res))
    scaled_fle = scaled_fre * math.sqrt(len(scaled_res) / (len(scaled_res) - 2))
    scaled_tre = tuple(scaled_fre * g for g in qc_fre_fail.target_lever_arm_factors)  # type: ignore[union-attr]
    with pytest.raises(DualScanMarkerQCError):
        dataclasses.replace(
            qc_fre_fail,
            marker_residuals_mm=scaled_res,
            fre_rms_mm=scaled_fre,
            max_marker_residual_mm=max(scaled_res),
            estimated_fle_rms_mm=scaled_fle,
            effective_fle_rms_mm=scaled_fle,
            predicted_target_tre_mm=scaled_tre,
            max_predicted_tre_mm=max(scaled_tre),
            failure_reasons=(),
            passed=True,
            status="PASS",
        )

    forged_fre_obj = copy.copy(qc_fre_fail)
    for k, v in (
        ("marker_residuals_mm", scaled_res),
        ("fre_rms_mm", scaled_fre),
        ("max_marker_residual_mm", max(scaled_res)),
        ("estimated_fle_rms_mm", scaled_fle),
        ("effective_fle_rms_mm", scaled_fle),
        ("predicted_target_tre_mm", scaled_tre),
        ("max_predicted_tre_mm", max(scaled_tre)),
        ("failure_reasons", ()),
        ("passed", True),
        ("status", "PASS"),
    ):
        object.__setattr__(forged_fre_obj, k, v)

    for bad_obj in (forged_tre_obj, forged_fre_obj):
        with pytest.raises(DualScanMarkerQCError):
            DualScanMarkerRegistrationQC.validate(bad_obj)
        with pytest.raises(DualScanMarkerStepError):
            dual_scan_marker_diagnostics(bad_obj)

    # Even under quadruple monkeypatch of validate() + _verify_qc_instance(), step MUST STILL REJECT!
    monkeypatch.setattr(DualScanMarkerRegistrationQC, "validate", lambda self: None)
    monkeypatch.setattr(DualScanMarkerThresholds, "validate", lambda self: None)
    monkeypatch.setattr(qc_mod, "_verify_qc_instance", lambda inst: None)
    monkeypatch.setattr(frames_mod, "assert_rigid", lambda *a, **kw: None)
    for bad_obj in (forged_tre_obj, forged_fre_obj):
        with pytest.raises(DualScanMarkerStepError):
            dual_scan_marker_diagnostics(bad_obj)


def test_18_r2_p2_2_caller_supplied_min_fle_rms_floor_and_validation() -> None:
    pat = _asymmetric_6_marker_denture_lps()
    rot = _rodrigues_so3((0.2, -0.7, 0.6), 0.9)
    den = _apply_se3(pat, rot, np.array([1000.0, -500.0, 750.0]))
    centroid = np.mean(pat, axis=0)
    far_target = centroid + np.array([700.0, 0.0, 0.0])
    thr = _default_thresholds(max_predicted_tre_mm=0.50)

    # Default min_fle_rms_mm=0.0 (no hardcoded clinical default): near-zero FRE yields tiny TRE -> PASS
    qc_no_floor = evaluate_dual_scan_marker_registration_qc(
        pat, den, target_implant_points_lps=[far_target], thresholds=thr
    )
    assert qc_no_floor.passed is True
    assert qc_no_floor.min_fle_rms_mm == 0.0
    assert qc_no_floor.effective_fle_rms_mm is not None and qc_no_floor.effective_fle_rms_mm < 1e-10
    assert qc_no_floor.max_predicted_tre_mm is not None and qc_no_floor.max_predicted_tre_mm < 1e-9

    # Caller-supplied min_fle_rms_mm=0.20 floor prevents optimistic 1.5e-12 mm TRE at 700 mm lever arm!
    qc_floored = evaluate_dual_scan_marker_registration_qc(
        pat,
        den,
        target_implant_points_lps=[centroid, far_target],
        thresholds=thr,
        min_fle_rms_mm=0.20,
    )
    assert qc_floored.passed is False
    assert qc_floored.failure_reasons == ("PREDICTED_TRE_EXCEEDED",)
    assert qc_floored.min_fle_rms_mm == pytest.approx(0.20, abs=1e-15)
    assert qc_floored.effective_fle_rms_mm == pytest.approx(0.20, abs=1e-15)
    # Centroid TRE equals exact Fitzpatrick (1998) Eq. 46: FLE_eff / sqrt(N)
    assert qc_floored.predicted_target_tre_mm is not None
    assert qc_floored.predicted_target_tre_mm[0] == pytest.approx(0.20 / math.sqrt(6.0), rel=1e-12)
    assert qc_floored.predicted_target_tre_mm[1] > 1.0
    diag = dual_scan_marker_diagnostics(qc_floored)
    assert diag["status"] == "FAIL"
    assert diag["min_fle_rms_mm"] == pytest.approx(0.20, abs=1e-15)
    assert diag["effective_fle_rms_mm"] == pytest.approx(0.20, abs=1e-15)

    # Tampering effective_fle_rms_mm below min_fle_rms_mm is rejected
    bad_eff = copy.copy(qc_floored)
    object.__setattr__(bad_eff, "effective_fle_rms_mm", qc_floored.estimated_fle_rms_mm)
    with pytest.raises(DualScanMarkerQCError):
        DualScanMarkerRegistrationQC.validate(bad_eff)
    with pytest.raises(DualScanMarkerStepError):
        dual_scan_marker_diagnostics(bad_eff)

    # Invalid min_fle_rms_mm inputs fail closed
    for bad_floor in (-0.01, float("nan"), float("inf"), True, np.bool_(False), 1e200, 10**400, _EvilFloat(0.2)):
        with pytest.raises(DualScanMarkerQCError):
            evaluate_dual_scan_marker_registration_qc(
                pat, den, target_implant_points_lps=[far_target], thresholds=thr, min_fle_rms_mm=bad_floor  # type: ignore[arg-type]
            )
