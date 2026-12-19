"""S3-AI-6 tests: Deterministic Multi-Start SO(3) Global + Trimmed-ICP CBCT-IOS Auto-Registration.

Covers:
1. Synthetic asymmetric dental arch (partial IOS scan + 15% outlier tissue/base + 0.1 mm noise)
   under large arbitrary 3D rotations (45 deg, 90 deg, 145 deg) + 25 mm translation.
2. Real demo bundle IOS tooth clouds (`real_lower` and `real_upper` when IMPLANTVN_DEMO_BUNDLE_DIR
   is available) under 60 deg and 120 deg perturbations.
3. Adversarial symmetric / ambiguous geometries (tall cylinder, flat cylinder, noiseless cylinder,
   3-axis ellipsoid) -> AMBIGUOUS_FAIL_CLOSED.
4. Adversarial mirrored / reflected arch -> det(R) == +1 enforced, never reflects.
5. NaN / Inf / small / degenerate / bool / bad-hint inputs -> FAILED (fail-closed).
6. Bitwise deterministic repeatability across repeated calls.
7. Python 3.9 AST compatibility, zero bare `except: pass`, zero `qt`/`slicer`/`vtk` imports,
   and frozen governance invariants (`draft_auto`, `requires_doctor_confirmation=True`,
   `approval_implied=False`).
"""
from __future__ import annotations

import ast
from dataclasses import FrozenInstanceError
import math
import os
from pathlib import Path
from typing import Tuple

import warnings

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ivn.frames import apply as frame_apply
from ivn.frames import assert_rigid
import ivn.reg_global_init as rgi


# ---------------------------------------------------------------------------
# Synthetic Geometry Builders (100% deterministic)
# ---------------------------------------------------------------------------


def _make_rigid(angle_deg: float, axis: Tuple[float, float, float], translation_mm: Tuple[float, float, float]) -> np.ndarray:
    ax = np.asarray(axis, dtype=np.float64)
    ax = ax / float(np.linalg.norm(ax))
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = Rotation.from_rotvec(math.radians(angle_deg) * ax).as_matrix()
    mat[:3, 3] = np.asarray(translation_mm, dtype=np.float64)
    assert_rigid(mat, tol=1e-9)
    return mat


def _make_asymmetric_dental_arch_cloud(
    seed: int = 42,
    *,
    keep_mask: Tuple[bool, ...] | None = None,
    outlier_frac: float = 0.15,
    noise_sd: float = 0.10,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build an asymmetric 3D dental arch (CBCT teeth target + partial noisy IOS with outliers).

    Returns ``(target_cbct_lps, source_ios_aligned_lps)`` before applying a test misalignment.
    """
    rng = np.random.default_rng(seed)

    # 11 distinct asymmetric tooth crowns along a parabolic arch (missing right 1st molar & unique cusp heights)
    tooth_specs = [
        # (theta_rad, rx_mm, ry_mm, height_mm, z_offset_mm, buccal_shift_mm, keep_in_ios)
        (-1.18, 4.6, 5.2, 8.2, 0.0, 0.8, False),  # omitted in partial IOS scan (posterior right molar)
        (-0.92, 4.2, 4.6, 7.6, 0.4, 0.3, True),
        (-0.66, 3.6, 3.9, 8.8, 0.6, -0.4, True),
        (-0.42, 3.1, 3.5, 10.6, 0.2, 0.5, True),  # tall right canine
        (-0.20, 2.7, 2.9, 9.2, 0.5, 0.0, True),
        (0.02, 3.4, 2.8, 9.8, 0.3, 0.2, True),
        (0.24, 3.2, 2.7, 9.4, 0.8, -0.2, True),
        (0.47, 3.0, 3.3, 11.4, -0.3, 0.9, True),  # extra-tall left canine (strong L/R asymmetry)
        (0.75, 3.8, 4.1, 7.9, 0.2, -0.5, True),   # wide gap after canine (missing premolar)
        (1.04, 4.8, 5.5, 8.6, 0.9, 1.1, True),    # bulky left molar
        (1.28, 4.4, 4.9, 7.2, 1.4, -0.7, True),   # posterior left molar
    ]

    target_chunks = []
    ios_inlier_chunks = []

    # Fibonacci-like deterministic grid on each asymmetric tooth dome
    u = np.linspace(0.0, 2.0 * math.pi, 18, endpoint=False)
    v = np.linspace(0.08, 0.96, 13)
    uu, vv = np.meshgrid(u, v)
    uu = uu.ravel()
    vv = vv.ravel()

    for idx, (theta, rx, ry, h, z0, b_shift, keep_default) in enumerate(tooth_specs):
        keep_in_ios = keep_default if keep_mask is None else keep_mask[idx]
        # Parabolic arch center in LPS (mm)
        cx = 26.0 * math.sin(theta) + b_shift
        cy = 24.0 * math.cos(theta) - 8.0 + 1.5 * math.sin(2.0 * theta)
        # Crown dome with asymmetric cusp modulation so every tooth is distinct
        r_lat = np.sqrt(np.maximum(1.0 - (vv ** 2), 0.04))
        cusp = 1.0 + 0.18 * np.sin(2.0 * uu + 0.7 * idx) + 0.12 * np.cos(3.0 * uu - 0.4 * idx)
        lx = rx * r_lat * np.cos(uu)
        ly = ry * r_lat * np.sin(uu)
        lz = z0 + h * vv * cusp

        # Rotate tooth crown slightly to follow arch tangent
        ct, st = math.cos(theta), math.sin(theta)
        wx = cx + ct * lx - st * ly
        wy = cy + st * lx + ct * ly
        wz = lz
        tooth_pts = np.column_stack((wx, wy, wz))
        target_chunks.append(tooth_pts)

        if keep_in_ios:
            # Take slightly shifted deterministic subset + Gaussian noise for IOS crown points
            noisy_pts = tooth_pts + rng.normal(0.0, noise_sd, size=tooth_pts.shape)
            ios_inlier_chunks.append(noisy_pts)

    target_pts = np.vstack(target_chunks)
    ios_inliers = np.vstack(ios_inlier_chunks)

    if outlier_frac > 0.0:
        # Add outlier tissue/base vertices (gingival flange & palatal base 9-18 mm away from teeth)
        n_outliers = int(round(len(ios_inliers) * (outlier_frac / (1.0 - outlier_frac))))
        ot = rng.uniform(-1.1, 1.1, size=n_outliers)
        out_x = 18.0 * np.sin(ot) + rng.normal(0.0, 2.5, size=n_outliers)
        out_y = 14.0 * np.cos(ot) - 10.0 + rng.normal(0.0, 2.5, size=n_outliers)
        out_z = rng.uniform(-16.0, -7.5, size=n_outliers)
        outliers = np.column_stack((out_x, out_y, out_z))
        source_aligned = np.vstack((ios_inliers, outliers))
    else:
        source_aligned = ios_inliers
    return target_pts, source_aligned


def _make_cylinder_cloud(radius_mm: float, height_mm: float, n_theta: int = 48, n_z: int = 24) -> np.ndarray:
    """Exact rotationally & end-to-end symmetric cylinder surface cloud."""
    theta = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False)
    z = np.linspace(-0.5 * height_mm, 0.5 * height_mm, n_z)
    tt, zz = np.meshgrid(theta, z)
    x = radius_mm * np.cos(tt.ravel())
    y = radius_mm * np.sin(tt.ravel())
    return np.column_stack((x, y, zz.ravel()))


def _make_ellipsoid_cloud(radii: Tuple[float, float, float], n_phi: int = 24, n_theta: int = 48) -> np.ndarray:
    """Exact 3-axis symmetric ellipsoid (4 proper 180-deg symmetries in SO(3))."""
    phi = np.linspace(0.12, math.pi - 0.12, n_phi)
    theta = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False)
    pp, tt = np.meshgrid(phi, theta)
    x = radii[0] * np.sin(pp.ravel()) * np.cos(tt.ravel())
    y = radii[1] * np.sin(pp.ravel()) * np.sin(tt.ravel())
    z = radii[2] * np.cos(pp.ravel())
    return np.column_stack((x, y, z))


def _make_symmetric_flat_u_arch_cloud() -> np.ndarray:
    """Bilaterally AND vertically symmetric U-arch (invariant under 180-deg SO(3) flip about Y)."""
    theta = np.linspace(-1.15, 1.15, 45)
    z = np.linspace(-5.0, 5.0, 11)
    r_offset = np.linspace(-2.5, 2.5, 5)
    tt, zz, rr = np.meshgrid(theta, z, r_offset)
    x = (24.0 + rr.ravel()) * np.sin(tt.ravel())
    y = (22.0 + rr.ravel()) * np.cos(tt.ravel())
    return np.column_stack((x, y, zz.ravel()))


def _pose_errors(est_4x4: np.ndarray, truth_4x4: np.ndarray) -> Tuple[float, float]:
    """Return ``(rotation_error_deg, translation_error_mm)``."""
    r_rel = est_4x4[:3, :3] @ truth_4x4[:3, :3].T
    rot_err_deg = math.degrees(Rotation.from_matrix(r_rel).magnitude())
    trans_err_mm = float(np.linalg.norm(est_4x4[:3, 3] - truth_4x4[:3, 3]))
    return rot_err_deg, trans_err_mm


# ---------------------------------------------------------------------------
# 1. Synthetic Asymmetric Dental Arch: Large Arbitrary Rotations (45 / 90 / 145 deg)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "angle_deg,axis,translation_mm,use_hint",
    [
        (45.0, (0.2, -0.3, 0.93), (18.0, -14.0, 10.5), False),
        (90.0, (0.7, -0.4, 0.59), (-15.0, 17.0, 10.5), False),
        (145.0, (-0.35, 0.55, 0.76), (16.0, 12.0, -15.0), False),
        (145.0, (0.4, -0.25, 0.88), (20.0, -10.0, 11.2), True),
    ],
)
def test_asymmetric_partial_noisy_arch_recovers_large_rotations(
    angle_deg: float,
    axis: Tuple[float, float, float],
    translation_mm: Tuple[float, float, float],
    use_hint: bool,
) -> None:
    target_cbct, source_aligned = _make_asymmetric_dental_arch_cloud(seed=42)
    truth_ios_to_cbct = _make_rigid(angle_deg, axis, translation_mm)
    assert float(np.linalg.norm(truth_ios_to_cbct[:3, 3])) >= 24.5

    inv_truth = np.linalg.inv(truth_ios_to_cbct)
    source_ios = source_aligned @ inv_truth[:3, :3].T + inv_truth[:3, 3]

    hint = (0.0, 0.0, 1.0) if use_hint else None
    proposal = rgi.global_init_rigid_icp(
        source_ios,
        target_cbct,
        occlusal_up_hint_lps=hint,
    )

    assert proposal.consensus_status == rgi.STATUS_ESTIMATED, proposal.reasons
    assert proposal.transform_4x4 is not None
    assert proposal.transform_ios_to_cbct is proposal.transform_4x4
    assert proposal.rotation_3x3 is not None
    assert proposal.translation_mm is not None
    assert proposal.frame == "CBCT_LPS"
    assert proposal.review_status == "draft_auto"
    assert proposal.requires_doctor_confirmation is True
    assert proposal.approval_implied is False

    # Hard SO(3) chirality & orthogonality check
    assert_rigid(proposal.transform_4x4, tol=1e-9)
    assert proposal.det_rotation is not None and abs(proposal.det_rotation - 1.0) < 1e-9
    assert proposal.orthogonality_error is not None and proposal.orthogonality_error < 1e-9
    assert abs(float(np.linalg.det(proposal.rotation_3x3)) - 1.0) < 1e-9

    # Accuracy vs analytical ground truth
    rot_err_deg, trans_err_mm = _pose_errors(proposal.transform_4x4, truth_ios_to_cbct)
    assert rot_err_deg <= 0.5, f"rot_err={rot_err_deg:.4f} deg > 0.5 deg"
    assert trans_err_mm <= 0.35, f"trans_err={trans_err_mm:.4f} mm > 0.35 mm"

    # Honest metrics check
    assert proposal.inlier_rms_mm is not None and proposal.inlier_rms_mm <= 0.30
    assert proposal.inlier_p95_mm is not None and proposal.inlier_p95_mm >= proposal.inlier_rms_mm
    assert proposal.inlier_fraction is not None and 0.78 <= proposal.inlier_fraction <= 0.90
    if proposal.ambiguity_ratio is not None:
        assert proposal.ambiguity_ratio >= 1.15

    # Immutability check (frozen dataclass + read-only numpy buffers)
    with pytest.raises((FrozenInstanceError, AttributeError)):
        proposal.consensus_status = "APPROVED"  # type: ignore[misc]
    with pytest.raises(ValueError):
        proposal.transform_4x4[0, 0] = 999.0


# ---------------------------------------------------------------------------
# 2. Real Demo Bundle IOS Tooth Clouds (real_lower & real_upper)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case_key", ["real_lower", "real_upper"])
@pytest.mark.parametrize(
    "angle_deg,axis,translation_mm",
    [
        (60.0, (0.35, -0.5, 0.79), (14.0, -18.0, 9.5)),
        (120.0, (-0.45, 0.3, 0.84), (-12.0, 15.0, -14.0)),
    ],
)
def test_real_demo_bundle_ios_tooth_cloud_recovery(
    case_key: str,
    angle_deg: float,
    axis: Tuple[float, float, float],
    translation_mm: Tuple[float, float, float],
) -> None:
    bundle_root_env = os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR", "").strip()
    if not bundle_root_env:
        pytest.skip("IMPLANTVN_DEMO_BUNDLE_DIR not set")
    arrays_path = Path(bundle_root_env) / case_key / "arrays.npz"
    if not arrays_path.is_file():
        pytest.skip(f"Demo bundle not found at {arrays_path}")

    with np.load(arrays_path, allow_pickle=False) as npz:
        target_pts = np.asarray(npz["mesh0_vertices"], dtype=np.float64)

    truth_ios_to_cbct = _make_rigid(angle_deg, axis, translation_mm)
    inv_truth = np.linalg.inv(truth_ios_to_cbct)
    source_pts = target_pts @ inv_truth[:3, :3].T + inv_truth[:3, 3]

    proposal = rgi.global_init_rigid_icp(source_pts, target_pts)

    assert proposal.consensus_status == rgi.STATUS_ESTIMATED, f"{case_key} {angle_deg}deg: {proposal.reasons}"
    assert proposal.transform_4x4 is not None
    assert_rigid(proposal.transform_4x4, tol=1e-9)
    assert proposal.det_rotation is not None and abs(proposal.det_rotation - 1.0) < 1e-9
    assert proposal.inlier_rms_mm is not None and proposal.inlier_rms_mm < 0.5
    assert proposal.inlier_fraction is not None and proposal.inlier_fraction >= 0.95

    # Verify recovered pose aligns real points accurately against analytical truth
    rot_err_deg, _ = _pose_errors(proposal.transform_4x4, truth_ios_to_cbct)
    assert rot_err_deg < 1.0, f"{case_key} rot_err={rot_err_deg:.3f} deg"
    sample_src = source_pts[:: max(1, len(source_pts) // 2000)]
    est_aligned = sample_src @ proposal.transform_4x4[:3, :3].T + proposal.transform_4x4[:3, 3]
    truth_aligned = sample_src @ truth_ios_to_cbct[:3, :3].T + truth_ios_to_cbct[:3, 3]
    pose_rms = float(np.sqrt(np.mean(np.sum((est_aligned - truth_aligned) ** 2, axis=1))))
    assert pose_rms < 0.5, f"{case_key} pose_rms={pose_rms:.4f} mm"


# ---------------------------------------------------------------------------
# 3. Adversarial Symmetric / Ambiguous Geometries -> AMBIGUOUS_FAIL_CLOSED
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "shape_name,pts,noise_sd",
    [
        ("tall_cylinder_noisy", _make_cylinder_cloud(radius_mm=12.0, height_mm=40.0), 0.05),
        ("flat_cylinder_noisy", _make_cylinder_cloud(radius_mm=22.0, height_mm=12.0), 0.05),
        ("cylinder_noiseless", _make_cylinder_cloud(radius_mm=15.0, height_mm=30.0), 0.0),
        ("symmetric_ellipsoid", _make_ellipsoid_cloud((28.0, 19.0, 11.0)), 0.04),
        ("symmetric_flippable_u_arch", _make_symmetric_flat_u_arch_cloud(), 0.04),
    ],
)
def test_adversarial_symmetric_shapes_return_ambiguous_fail_closed(
    shape_name: str,
    pts: np.ndarray,
    noise_sd: float,
) -> None:
    rng = np.random.default_rng(123)
    truth = _make_rigid(55.0, (0.3, 0.7, -0.64), (10.0, -8.0, 12.0))
    inv_truth = np.linalg.inv(truth)
    src = pts @ inv_truth[:3, :3].T + inv_truth[:3, 3]
    if noise_sd > 0.0:
        src = src + rng.normal(0.0, noise_sd, size=src.shape)

    proposal = rgi.global_init_rigid_icp(src, pts)

    assert proposal.consensus_status == rgi.STATUS_AMBIGUOUS_FAIL_CLOSED, (
        f"{shape_name}: expected AMBIGUOUS_FAIL_CLOSED, got {proposal.consensus_status} "
        f"(ratio={proposal.ambiguity_ratio}, reasons={proposal.reasons})"
    )
    assert proposal.transform_4x4 is None
    assert proposal.rotation_3x3 is None
    assert proposal.translation_mm is None
    assert proposal.second_best_basin_rms_mm is not None
    assert proposal.ambiguity_ratio is not None and proposal.ambiguity_ratio < 1.15
    assert proposal.n_distinct_basins >= 2
    assert proposal.review_status == "draft_auto"
    assert proposal.requires_doctor_confirmation is True
    assert proposal.approval_implied is False


# ---------------------------------------------------------------------------
# 4. Adversarial Mirrored / Reflection Check (det == +1 Strictly Enforced)
# ---------------------------------------------------------------------------


def test_adversarial_mirrored_arch_never_returns_reflection() -> None:
    target_cbct, source_aligned = _make_asymmetric_dental_arch_cloud(seed=77)
    # Mirror Left/Right across X=0 (det == -1) then apply a proper 70 deg rotation
    mirrored = source_aligned.copy()
    mirrored[:, 0] *= -1.0
    rot_70 = _make_rigid(70.0, (0.2, 0.6, 0.77), (-10.0, 15.0, 5.0))
    source_mirrored = mirrored @ rot_70[:3, :3].T + rot_70[:3, 3]

    proposal = rgi.global_init_rigid_icp(source_mirrored, target_cbct, max_rms_mm=0.8)

    assert proposal.consensus_status != rgi.STATUS_ESTIMATED
    assert proposal.transform_4x4 is None
    # Even the diagnostic best_candidate_4x4 MUST be a proper SO(3) rigid transform (det == +1)
    if proposal.best_candidate_4x4 is not None:
        assert_rigid(proposal.best_candidate_4x4, tol=1e-9)
        assert abs(float(np.linalg.det(proposal.best_candidate_4x4[:3, :3])) - 1.0) < 1e-9
    if proposal.det_rotation is not None:
        assert abs(proposal.det_rotation - 1.0) < 1e-9


def test_kabsch_so3_enforces_positive_determinant_on_reflected_pairs() -> None:
    rng = np.random.default_rng(9)
    src = rng.normal(0.0, 10.0, size=(50, 3))
    dst = src.copy()
    dst[:, 0] *= -1.0  # pure reflection
    fit = rgi._kabsch_so3(src, dst)
    assert fit is not None
    rot, _ = fit
    assert abs(float(np.linalg.det(rot)) - 1.0) < 1e-12
    assert float(np.max(np.abs(rot.T @ rot - np.eye(3)))) < 1e-12


# ---------------------------------------------------------------------------
# 5. NaN / Inf / Small / Degenerate / Invalid Input Fail-Closed Tests
# ---------------------------------------------------------------------------


def test_fail_closed_on_nan_inf_small_degenerate_and_invalid_inputs() -> None:
    target, source = _make_asymmetric_dental_arch_cloud(seed=11)

    # NaN in source
    src_nan = source.copy()
    src_nan[5, 1] = float("nan")
    p_nan = rgi.global_init_rigid_icp(src_nan, target)
    assert p_nan.consensus_status == rgi.STATUS_FAILED
    assert p_nan.transform_4x4 is None

    # Inf in target
    tgt_inf = target.copy()
    tgt_inf[10, 2] = float("inf")
    p_inf = rgi.global_init_rigid_icp(source, tgt_inf)
    assert p_inf.consensus_status == rgi.STATUS_FAILED
    assert p_inf.transform_4x4 is None

    # Too few points
    p_small = rgi.global_init_rigid_icp(source[:8], target)
    assert p_small.consensus_status == rgi.STATUS_FAILED
    assert p_small.transform_4x4 is None

    # Empty cloud
    p_empty = rgi.global_init_rigid_icp(np.empty((0, 3), dtype=np.float64), target)
    assert p_empty.consensus_status == rgi.STATUS_FAILED
    assert p_empty.transform_4x4 is None

    # Degenerate collinear 1D line cloud
    t_line = np.linspace(0.0, 50.0, 100)
    line_pts = np.column_stack((t_line, 2.0 * t_line, -t_line))
    p_line = rgi.global_init_rigid_icp(line_pts, target)
    assert p_line.consensus_status == rgi.STATUS_FAILED
    assert p_line.transform_4x4 is None

    # Degenerate collapsed point cloud
    p_zero = rgi.global_init_rigid_icp(np.zeros((60, 3), dtype=np.float64), target)
    assert p_zero.consensus_status == rgi.STATUS_FAILED
    assert p_zero.transform_4x4 is None

    # Bool dtype rejected
    p_bool = rgi.global_init_rigid_icp(np.ones((60, 3), dtype=bool), target)
    assert p_bool.consensus_status == rgi.STATUS_FAILED
    assert p_bool.transform_4x4 is None

    # Invalid occlusal hint (zero vector & NaN)
    p_bad_hint = rgi.global_init_rigid_icp(source, target, occlusal_up_hint_lps=(0.0, 0.0, 0.0))
    assert p_bad_hint.consensus_status == rgi.STATUS_FAILED
    assert p_bad_hint.transform_4x4 is None

    p_nan_hint = rgi.global_init_rigid_icp(source, target, occlusal_up_hint_lps=(float("nan"), 0.0, 1.0))
    assert p_nan_hint.consensus_status == rgi.STATUS_FAILED
    assert p_nan_hint.transform_4x4 is None


# ---------------------------------------------------------------------------
# 6. Bitwise Deterministic Repeatability Across 2 Calls
# ---------------------------------------------------------------------------


def test_bitwise_deterministic_repeatability() -> None:
    target, source_aligned = _make_asymmetric_dental_arch_cloud(seed=99)
    truth = _make_rigid(115.0, (0.5, -0.5, 0.707), (-22.0, 11.0, 8.0))
    inv_truth = np.linalg.inv(truth)
    source = source_aligned @ inv_truth[:3, :3].T + inv_truth[:3, 3]

    p1 = rgi.global_init_rigid_icp(source, target)
    p2 = rgi.global_init_rigid_icp(source, target)

    assert p1.consensus_status == rgi.STATUS_ESTIMATED
    assert p2.consensus_status == p1.consensus_status
    assert p1.transform_4x4 is not None and p2.transform_4x4 is not None
    assert np.array_equal(p1.transform_4x4, p2.transform_4x4)
    assert np.array_equal(p1.rotation_3x3, p2.rotation_3x3)
    assert np.array_equal(p1.translation_mm, p2.translation_mm)
    assert p1.inlier_rms_mm == p2.inlier_rms_mm
    assert p1.inlier_p95_mm == p2.inlier_p95_mm
    assert p1.inlier_fraction == p2.inlier_fraction
    assert p1.second_best_basin_rms_mm == p2.second_best_basin_rms_mm
    assert p1.ambiguity_ratio == p2.ambiguity_ratio
    assert p1.n_starts_evaluated == p2.n_starts_evaluated
    assert p1.n_distinct_basins == p2.n_distinct_basins
    assert p1.fine_iterations == p2.fine_iterations


# ---------------------------------------------------------------------------
# 7. Python 3.9 AST + Zero Bare `except: pass` + Zero `qt`/`slicer`/`vtk` Imports
# ---------------------------------------------------------------------------


def test_static_python39_ast_zero_bare_except_and_zero_gui_imports() -> None:
    module_path = Path(rgi.__file__).resolve()
    test_path = Path(__file__).resolve()
    forbidden_roots = {"qt", "pyqt5", "pyqt6", "pyside2", "pyside6", "pythonqt", "slicer", "vtk", "ctk"}
    forbidden_rng_roots = {"random", "secrets"}

    for path_obj, is_impl in ((module_path, True), (test_path, False)):
        source_text = path_obj.read_text(encoding="utf-8")
        tree = ast.parse(source_text, filename=str(path_obj), feature_version=(3, 9))

        has_future_annotations = any(
            isinstance(node, ast.ImportFrom)
            and node.module == "__future__"
            and any(alias.name == "annotations" for alias in node.names)
            for node in ast.walk(tree)
        )
        assert has_future_annotations, f"Missing `from __future__ import annotations` in {path_obj.name}"

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0].lower()
                    assert root not in forbidden_roots, f"Forbidden import in {path_obj.name}: {alias.name}"
                    if is_impl:
                        assert root not in forbidden_rng_roots, f"Forbidden RNG import: {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0].lower()
                assert root not in forbidden_roots, f"Forbidden from-import in {path_obj.name}: {node.module}"
                if is_impl:
                    assert root not in forbidden_rng_roots, f"Forbidden RNG from-import: {node.module}"
            elif isinstance(node, ast.ExceptHandler):
                assert node.type is not None, f"Bare except found in {path_obj.name}:{node.lineno}"
                is_only_pass = len(node.body) == 1 and isinstance(node.body[0], ast.Pass)
                assert not is_only_pass, f"Silent `except ...: pass` found in {path_obj.name}:{node.lineno}"
            elif is_impl and isinstance(node, ast.Attribute) and node.attr in ("random", "default_rng", "RandomState"):
                raise AssertionError(f"Forbidden RNG attribute `{node.attr}` at line {node.lineno}")


# ---------------------------------------------------------------------------
# 8. Adversarial Audit Hardening Tests (SE(3), Partial Crops, Planar, Mirror, Fuzz)
# ---------------------------------------------------------------------------


def _make_asym_flat_l_cloud(*, z_noise_sd: float = 0.0) -> np.ndarray:
    pts = [(x, y, 0.0) for x in np.linspace(0.0, 30.0, 30) for y in np.linspace(0.0, 6.0, 6)]
    pts.extend((x, y, 0.0) for x in np.linspace(0.0, 8.0, 8) for y in np.linspace(6.0, 20.0, 14))
    arr = np.asarray(pts, dtype=np.float64)
    if z_noise_sd > 0.0:
        arr[:, 2] += np.random.default_rng(7).normal(0.0, z_noise_sd, size=len(arr))
    return arr


def _make_ngon_prism(order_k: int, radius_mm: float = 15.0, height_mm: float = 12.0, n_z: int = 8) -> np.ndarray:
    theta = np.linspace(0.0, 2.0 * math.pi, order_k * 8, endpoint=False)
    zs = np.linspace(-0.5 * height_mm, 0.5 * height_mm, n_z)
    tt, zz = np.meshgrid(theta, zs)
    rr = radius_mm * (1.0 + 0.18 * np.cos(float(order_k) * tt))
    return np.column_stack((rr.ravel() * np.cos(tt.ravel()), rr.ravel() * np.sin(tt.ravel()), zz.ravel()))


def test_se3_covariance_permutation_and_cross_contract_compatibility() -> None:
    target, source_aligned = _make_asymmetric_dental_arch_cloud(seed=42)
    truth = _make_rigid(110.0, (0.4, -0.3, 0.8), (35.0, -25.0, 18.0))
    source = frame_apply(np.linalg.inv(truth), source_aligned)

    g_mat = _make_rigid(73.0, (-0.5, 0.2, 0.84), (150.0, -90.0, 60.0))
    h_mat = _make_rigid(137.0, (0.6, 0.5, -0.62), (-70.0, 120.0, -40.0))

    p0 = rgi.global_init_rigid_icp(source, target)
    p_g = rgi.global_init_rigid_icp(frame_apply(g_mat, source), frame_apply(g_mat, target))
    p_gh = rgi.global_init_rigid_icp(frame_apply(h_mat, source), frame_apply(g_mat, target))

    rng = np.random.default_rng(7)
    p_perm = rgi.global_init_rigid_icp(source[rng.permutation(len(source))], target[rng.permutation(len(target))])

    for prop in (p0, p_g, p_gh, p_perm):
        assert prop.consensus_status == rgi.STATUS_ESTIMATED
        assert prop.transform_ios_to_cbct is not None
        assert prop.frame == "CBCT_LPS"
        assert np.array_equal(prop.transform_ios_to_cbct[3], [0.0, 0.0, 0.0, 1.0])
        assert_rigid(prop.transform_ios_to_cbct, tol=1e-9)
        rot = prop.transform_ios_to_cbct[:3, :3]
        assert float(np.linalg.norm(rot.T @ rot - np.eye(3), ord="fro")) <= 1e-9
        # Verify forward transform convention matches ivn.frames.apply
        direct = source @ rot.T + prop.transform_ios_to_cbct[:3, 3]
        if prop is p0:
            assert np.allclose(frame_apply(prop.transform_ios_to_cbct, source), direct, rtol=0.0, atol=1e-12)

    assert p0.transform_4x4 is not None and p_g.transform_4x4 is not None
    assert p_gh.transform_4x4 is not None and p_perm.transform_4x4 is not None
    err_g_rot, err_g_t = _pose_errors(p_g.transform_4x4, g_mat @ p0.transform_4x4 @ np.linalg.inv(g_mat))
    err_gh_rot, err_gh_t = _pose_errors(p_gh.transform_4x4, g_mat @ p0.transform_4x4 @ np.linalg.inv(h_mat))
    assert err_g_rot < 1e-6 and err_g_t < 1e-6
    assert err_gh_rot < 1e-6 and err_gh_t < 1e-6
    assert np.array_equal(p_perm.transform_4x4, p0.transform_4x4)


def test_cross_contract_with_reg_and_reg_auto_when_deps_available() -> None:
    pytest.importorskip("pydicom")
    import ivn.reg as reg
    import ivn.reg_auto as reg_auto

    target, source_aligned = _make_asymmetric_dental_arch_cloud(seed=42)
    truth = _make_rigid(133.0, (0.2, -0.5, 0.84), (35.0, -28.0, 19.0))
    source = frame_apply(np.linalg.inv(truth), source_aligned)
    proposal = rgi.global_init_rigid_icp(source, target)
    assert proposal.consensus_status == reg_auto.STATUS_ESTIMATED == rgi.STATUS_ESTIMATED
    assert proposal.transform_ios_to_cbct is not None
    validated = reg._validate_supplied_pose(proposal.transform_ios_to_cbct, "s3_ai_6_proposal")
    assert np.array_equal(validated, proposal.transform_ios_to_cbct)


@pytest.mark.parametrize(
    "keep_mask,outlier_frac",
    [
        ((False, False, False, False, False, True, True, True, True, True, True), 0.15),  # 6/11 left half
        ((False, False, False, True, True, True, True, True, False, False, False), 0.15),  # 5/11 anterior
        ((False, False, False, False, False, False, False, True, True, True, True), 0.10),  # 4/11 quadrant
    ],
)
def test_partial_arch_half_and_quadrant_recovery_large_rotation(
    keep_mask: Tuple[bool, ...],
    outlier_frac: float,
) -> None:
    target, source_aligned = _make_asymmetric_dental_arch_cloud(
        seed=55,
        keep_mask=keep_mask,
        outlier_frac=outlier_frac,
        noise_sd=0.10,
    )
    truth = _make_rigid(125.0, (0.35, -0.6, 0.72), (30.0, -25.0, 18.0))
    source = frame_apply(np.linalg.inv(truth), source_aligned)
    proposal = rgi.global_init_rigid_icp(source, target)
    assert proposal.consensus_status == rgi.STATUS_ESTIMATED, proposal.reasons
    assert proposal.transform_4x4 is not None
    assert_rigid(proposal.transform_4x4, tol=1e-9)
    rot_err_deg, trans_err_mm = _pose_errors(proposal.transform_4x4, truth)
    assert rot_err_deg <= 0.5, f"rot_err={rot_err_deg:.4f} deg"
    assert trans_err_mm <= 0.35, f"trans_err={trans_err_mm:.4f} mm"


def test_flat_planar_and_noisy_planar_mirrored_fail_closed() -> None:
    truth = _make_rigid(125.0, (0.35, -0.6, 0.72), (30.0, -25.0, 18.0))

    # Exact 2D planar asymmetric L-shape (normal & mirrored) -> FAILED degenerate_planar_geometry
    flat_l = _make_asym_flat_l_cloud(z_noise_sd=0.0)
    for mirror in (False, True):
        src_in = flat_l.copy()
        if mirror:
            src_in[:, 0] *= -1.0
        prop = rgi.global_init_rigid_icp(frame_apply(np.linalg.inv(truth), src_in), flat_l)
        assert prop.consensus_status == rgi.STATUS_FAILED
        assert prop.transform_4x4 is None
        assert prop.transform_ios_to_cbct is None

    # Noisy near-flat asymmetric L-shape (normal & mirrored) -> AMBIGUOUS_FAIL_CLOSED via mirror veto
    noisy_l = _make_asym_flat_l_cloud(z_noise_sd=0.05)
    for mirror in (False, True):
        src_in = noisy_l.copy()
        if mirror:
            src_in[:, 0] *= -1.0
        prop = rgi.global_init_rigid_icp(frame_apply(np.linalg.inv(truth), src_in), noisy_l)
        assert prop.consensus_status == rgi.STATUS_AMBIGUOUS_FAIL_CLOSED, prop.reasons
        assert prop.transform_4x4 is None
        assert prop.best_candidate_4x4 is not None
        assert_rigid(prop.best_candidate_4x4, tol=1e-9)


@pytest.mark.parametrize("case_key", ["real_lower", "real_upper"])
def test_mirrored_real_demo_bundles_fail_closed(case_key: str) -> None:
    bundle_root_env = os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR", "").strip()
    if not bundle_root_env:
        pytest.skip("IMPLANTVN_DEMO_BUNDLE_DIR not set")
    arrays_path = Path(bundle_root_env) / case_key / "arrays.npz"
    if not arrays_path.is_file():
        pytest.skip(f"Demo bundle not found at {arrays_path}")

    with np.load(arrays_path, allow_pickle=False) as npz:
        target_pts = np.asarray(npz["mesh0_vertices"], dtype=np.float64)

    mirrored = target_pts.copy()
    mirrored[:, 0] *= -1.0
    rot = _make_rigid(95.0, (0.3, -0.7, 0.6), (15.0, -12.0, 8.0))
    source_mirrored = frame_apply(rot, mirrored)

    proposal = rgi.global_init_rigid_icp(source_mirrored, target_pts)
    assert proposal.consensus_status == rgi.STATUS_AMBIGUOUS_FAIL_CLOSED, proposal.reasons
    assert proposal.transform_4x4 is None
    assert proposal.best_candidate_4x4 is not None
    assert_rigid(proposal.best_candidate_4x4, tol=1e-9)
    assert proposal.det_rotation is not None and abs(proposal.det_rotation - 1.0) < 1e-9


def test_symmetry_fallback_probe_with_top_k_1_and_18fold_prism() -> None:
    truth = _make_rigid(125.0, (0.35, -0.6, 0.72), (30.0, -25.0, 18.0))
    for shape in (_make_symmetric_flat_u_arch_cloud(), _make_ngon_prism(18)):
        source = frame_apply(np.linalg.inv(truth), shape)
        prop = rgi.global_init_rigid_icp(source, shape, top_k_basins=1)
        assert prop.consensus_status == rgi.STATUS_AMBIGUOUS_FAIL_CLOSED, prop.reasons
        assert prop.transform_4x4 is None
        assert prop.n_distinct_basins >= 2
        assert prop.ambiguity_ratio is not None and prop.ambiguity_ratio < 1.15


def test_strict_input_validation_nested_bool_masked_yaw_and_overflow() -> None:
    target, source = _make_asymmetric_dental_arch_cloud(seed=11)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        p_nested_bool_src = rgi.global_init_rigid_icp([[True, 0.0, 0.0]] + target[:40].tolist(), target)
        p_nested_bool_hint = rgi.global_init_rigid_icp(source, target, occlusal_up_hint_lps=(True, 0.0, 1.0))  # type: ignore[arg-type]
        p_masked_src = rgi.global_init_rigid_icp(
            np.ma.masked_array(source, mask=np.zeros_like(source, dtype=bool)),
            target,
        )
        p_masked_hint = rgi.global_init_rigid_icp(
            source,
            target,
            occlusal_up_hint_lps=np.ma.masked_array([0.0, 0.0, 1.0], mask=[False, False, True]),
        )
        p_tiny_yaw = rgi.global_init_rigid_icp(source, target, yaw_step_deg=1e-6)
        p_huge_coords = rgi.global_init_rigid_icp(
            np.full((50, 3), 1e308, dtype=np.float64) + np.random.default_rng(0).normal(size=(50, 3)) * 1e305,
            target,
        )
        p_hint_3x3 = rgi.global_init_rigid_icp(source, target, occlusal_up_hint_lps=np.eye(3))  # type: ignore[arg-type]

        for prop in (
            p_nested_bool_src,
            p_nested_bool_hint,
            p_masked_src,
            p_masked_hint,
            p_tiny_yaw,
            p_huge_coords,
            p_hint_3x3,
        ):
            assert prop.consensus_status == rgi.STATUS_FAILED
            assert prop.transform_4x4 is None

        ov_cloud = np.vstack((target, np.array([[1e20, 0.0, 0.0]], dtype=np.float64)))
        centroids, weights = rgi.voxel_downsample_weighted(ov_cloud, 1.0)
        assert len(centroids) == len(ov_cloud)
        assert float(np.sum(weights)) == float(len(ov_cloud))
        assert np.all(np.isfinite(centroids))
