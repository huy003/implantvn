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

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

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


def _make_asymmetric_dental_arch_cloud(seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """Build an asymmetric 3D dental arch (CBCT teeth target + partial noisy IOS with 15% outliers).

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

    for idx, (theta, rx, ry, h, z0, b_shift, keep_in_ios) in enumerate(tooth_specs):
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
            # Take slightly shifted deterministic subset + 0.1 mm Gaussian noise for IOS crown points
            noisy_pts = tooth_pts + rng.normal(0.0, 0.10, size=tooth_pts.shape)
            ios_inlier_chunks.append(noisy_pts)

    target_pts = np.vstack(target_chunks)
    ios_inliers = np.vstack(ios_inlier_chunks)

    # Add 15% outlier tissue/base vertices (gingival flange & palatal base 9-18 mm away from teeth)
    n_outliers = int(round(len(ios_inliers) * (0.15 / 0.85)))
    ot = rng.uniform(-1.1, 1.1, size=n_outliers)
    out_x = 18.0 * np.sin(ot) + rng.normal(0.0, 2.5, size=n_outliers)
    out_y = 14.0 * np.cos(ot) - 10.0 + rng.normal(0.0, 2.5, size=n_outliers)
    out_z = rng.uniform(-16.0, -7.5, size=n_outliers)
    outliers = np.column_stack((out_x, out_y, out_z))

    source_aligned = np.vstack((ios_inliers, outliers))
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
    source_text = module_path.read_text(encoding="utf-8")

    # Python 3.9 syntax parse check
    tree = ast.parse(source_text, filename=str(module_path), feature_version=(3, 9))

    # Must include `from __future__ import annotations`
    has_future_annotations = any(
        isinstance(node, ast.ImportFrom)
        and node.module == "__future__"
        and any(alias.name == "annotations" for alias in node.names)
        for node in ast.walk(tree)
    )
    assert has_future_annotations, "Missing `from __future__ import annotations`"

    # Zero forbidden GUI / Slicer / VTK imports
    forbidden_roots = {"qt", "pyqt5", "pyqt6", "pyside2", "pyside6", "pythonqt", "slicer", "vtk", "ctk"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0].lower()
                assert root not in forbidden_roots, f"Forbidden import: {alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0].lower()
            assert root not in forbidden_roots, f"Forbidden from-import: {node.module}"

    # Zero bare `except:` and zero `except ...: pass`
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler):
            assert node.type is not None, f"Bare except found at line {node.lineno}"
            is_only_pass = len(node.body) == 1 and isinstance(node.body[0], ast.Pass)
            assert not is_only_pass, f"Silent `except ...: pass` found at line {node.lineno}"
