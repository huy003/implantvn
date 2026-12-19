"""S3-AI-6 — Deterministic Multi-Start Global + Trimmed-ICP CBCT-IOS Auto-Registration Engine.

Pure Python 3.9+ ``numpy`` / ``scipy.spatial.cKDTree`` implementation (zero ``qt``/``slicer``/``vtk``
imports). Recovers rigid ``SE(3)`` alignment (``R in SO(3)``, ``det(R) == +1``, ``t in R^3``) in
the canonical ``CBCT_LPS`` frame (mm) from large arbitrary initial misalignments (30 deg - 150 deg+
and large translations) without landmark clicks.

Safety & Governance Guarantees:
1. Hard anatomical chirality lock: ``det(R) == +1`` (``abs(det(R) - 1.0) < 1e-9``) and
   orthonormality ``max|R^T R - I| < 1e-9`` verified via :func:`ivn.frames.assert_rigid`.
   Reflections / Left-Right mirrors are mathematically impossible at every stage.
2. Fail-closed consensus gating:
   - ``"ESTIMATED"`` only when ``inlier_rms_mm <= max_rms_mm``,
     ``inlier_fraction >= min_inlier_fraction``, and unambiguous
     (single basin or ``ambiguity_ratio >= min_ambiguity_ratio``).
   - ``"AMBIGUOUS_FAIL_CLOSED"`` when a competing distinct basin (``> 10 deg`` or ``> 2 mm``)
     achieves within ``< 15%`` of the best RMS (forces manual clinician 3-landmark pick).
   - ``"FAILED"`` when residuals exceed threshold or input point clouds are invalid, too small,
     degenerate, or non-finite.
3. Frozen :class:`GlobalRegProposal` always carries ``review_status="draft_auto"``,
   ``requires_doctor_confirmation=True``, and ``approval_implied=False``.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree

from ivn.frames import FrameError, assert_rigid

STATUS_ESTIMATED = "ESTIMATED"
STATUS_AMBIGUOUS_FAIL_CLOSED = "AMBIGUOUS_FAIL_CLOSED"
STATUS_FAILED = "FAILED"
REVIEW_STATUS_DRAFT_AUTO = "draft_auto"
PRESET_SOURCE_BSR_OBSERVED = "bsr_observed"

_PRESET_DIR = Path(__file__).resolve().parents[1] / "config" / "presets"
_REGISTRATION_PRESET_PATH = _PRESET_DIR / "registration_bsr_observed.json"
_BITE_PRESET_PATH = _PRESET_DIR / "bite_bsr_observed.json"

_SE3_TOL = 1e-9
_AMBIGUITY_RMS_FLOOR_MM = 1e-3
_START_DEDUP_ANGLE_DEG = 5.0
_MIN_DEGENERATE_STD_MM = 1e-3


def load_registration_bsr_preset(
    registration_preset_path: Optional[Path] = None,
    bite_preset_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Load canonical registration/ICP parameters from ``config/presets/*_bsr_observed.json``.

    Fail-closed: requires ``preset_source == "bsr_observed"`` and
    ``requires_doctor_confirmation is True`` on both files. No silent fallbacks.
    """
    reg_path = _REGISTRATION_PRESET_PATH if registration_preset_path is None else Path(registration_preset_path)
    bite_path = _BITE_PRESET_PATH if bite_preset_path is None else Path(bite_preset_path)
    try:
        reg_data = json.loads(reg_path.read_text(encoding="utf-8"))
        bite_data = json.loads(bite_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Failed to load registration BSR preset: {exc}") from exc

    for label, data in (("registration_bsr_observed.json", reg_data), ("bite_bsr_observed.json", bite_data)):
        if (
            not isinstance(data, dict)
            or data.get("preset_source") != PRESET_SOURCE_BSR_OBSERVED
            or data.get("requires_doctor_confirmation") is not True
        ):
            raise ValueError(f"{label}: requires preset_source='bsr_observed' and requires_doctor_confirmation=true")

    ivn_params = reg_data["ivn_parameters"]
    reg_sec = ivn_params["registration"]
    stab_sec = ivn_params["stability"]
    auto_cfg = ivn_params["auto"]["config"]
    bsr_triplet = reg_data["bsr_observations"]["triplet"]
    bsr_scanbody = bite_data["bsr_observations"]["scanbody"]
    bsr_bite = bite_data["bsr_observations"]["buccal_bite"]

    return {
        "preset_source": PRESET_SOURCE_BSR_OBSERVED,
        "requires_doctor_confirmation": True,
        "default_mode": str(reg_data["default_mode"]),
        "bsr_triplet_method": str(bsr_triplet["method"]),
        "bsr_triplet_match_tol_mm": float(bsr_triplet["match_tol_mm"]),
        "bsr_triplet_normal_angle_tol_deg": float(bsr_triplet["normal_angle_tol_deg"]),
        "max_surface_rms_mm": float(reg_sec["max_surface_rms_mm"]),
        "min_icp_fitness": float(reg_sec["min_icp_fitness"]),
        "surface_match_radius_mm": float(ivn_params["surface_match_radius_mm"]),
        "crown_mask_match_radius_mm": float(ivn_params["crown_mask_match_radius_mm"]),
        "coarse_ios_points": int(auto_cfg["coarse_ios_points"]),
        "coarse_target_points": int(auto_cfg["coarse_target_points"]),
        "final_ios_points": int(auto_cfg["final_ios_points"]),
        "max_target_points": int(stab_sec["max_target_points"]),
        "auto_yaw_step_deg": float(auto_cfg["yaw_step_deg"]),
        "auto_coarse_trim_fraction": float(auto_cfg["coarse_trim_fraction"]),
        "auto_ambiguity_score_ratio": float(auto_cfg["ambiguity_score_ratio"]),
        "auto_mirror_score_ratio": float(auto_cfg["mirror_score_ratio"]),
        "distinct_angle_deg": float(auto_cfg["distinct_angle_deg"]),
        "auto_distinct_shift_mm": float(auto_cfg["distinct_shift_mm"]),
        "scanbody_icp_max_iterations": int(bsr_scanbody["icp_max_iterations"]),
        "scanbody_icp_max_correspondence_mm": float(bsr_scanbody["icp_max_correspondence_mm"]),
        "buccal_bite_max_icp_iterations": int(bsr_bite["max_icp_iterations"]),
    }


_REG_BSR_PRESET = load_registration_bsr_preset()
DEFAULT_MAX_RMS_MM = float(_REG_BSR_PRESET["max_surface_rms_mm"])
DEFAULT_INLIER_DISTANCE_THRESHOLD_MM = float(_REG_BSR_PRESET["surface_match_radius_mm"])
DEFAULT_MAX_COARSE_SOURCE_POINTS = int(_REG_BSR_PRESET["coarse_ios_points"])
DEFAULT_MAX_COARSE_TARGET_POINTS = int(_REG_BSR_PRESET["coarse_target_points"])
DEFAULT_MAX_FINE_SOURCE_POINTS = int(_REG_BSR_PRESET["final_ios_points"])
DEFAULT_MAX_FINE_TARGET_POINTS = int(_REG_BSR_PRESET["max_target_points"])
DEFAULT_DISTINCT_ANGLE_DEG = float(_REG_BSR_PRESET["distinct_angle_deg"])
DEFAULT_FINE_MAX_ITERS = int(_REG_BSR_PRESET["scanbody_icp_max_iterations"])
# Intentionally stricter than registration_bsr_observed.json (0.4 fitness, 1/0.9=1.111 ambiguity,
# 8.0 mm shift) so competing 1-tooth shifts and low-fitness overlaps stay fail-closed.
DEFAULT_MIN_INLIER_FRACTION = 0.55
DEFAULT_MIN_AMBIGUITY_RATIO = 1.15
DEFAULT_DISTINCT_TRANSLATION_MM = 2.0

_PROPER_PCA_SIGNS: Tuple[np.ndarray, ...] = (
    np.array([1.0, 1.0, 1.0], dtype=np.float64),
    np.array([1.0, -1.0, -1.0], dtype=np.float64),
    np.array([-1.0, 1.0, -1.0], dtype=np.float64),
    np.array([-1.0, -1.0, 1.0], dtype=np.float64),
)


@dataclass(frozen=True)
class GlobalRegProposal:
    """Immutable auto-registration proposal in ``CBCT_LPS`` (mm).

    Never implies clinical approval. When ``consensus_status != "ESTIMATED"``,
    ``transform_4x4``, ``rotation_3x3``, and ``translation_mm`` are ``None`` (fail-closed).
    """

    consensus_status: str
    transform_4x4: Optional[np.ndarray]
    rotation_3x3: Optional[np.ndarray]
    translation_mm: Optional[np.ndarray]
    best_candidate_4x4: Optional[np.ndarray]
    inlier_rms_mm: Optional[float]
    inlier_p95_mm: Optional[float]
    inlier_fraction: Optional[float]
    second_best_basin_rms_mm: Optional[float]
    ambiguity_ratio: Optional[float]
    det_rotation: Optional[float]
    orthogonality_error: Optional[float]
    n_starts_evaluated: int
    n_distinct_basins: int
    fine_iterations: int
    reasons: Tuple[str, ...]
    frame: str = "CBCT_LPS"
    preset_source: str = PRESET_SOURCE_BSR_OBSERVED
    review_status: str = REVIEW_STATUS_DRAFT_AUTO
    requires_doctor_confirmation: bool = True
    approval_implied: bool = False

    @property
    def transform_ios_to_cbct(self) -> Optional[np.ndarray]:
        """Compatibility alias matching ``ivn.reg`` / ``ivn.reg_auto`` naming."""
        return self.transform_4x4


# ---------------------------------------------------------------------------
# Strict Input & SE(3) Validation Helpers
# ---------------------------------------------------------------------------


def _readonly_copy(arr: np.ndarray) -> np.ndarray:
    out = np.array(arr, dtype=np.float64, copy=True)
    out.flags.writeable = False
    return out


def _is_bool_scalar(value: object) -> bool:
    return isinstance(value, (bool, np.bool_))


def _validate_positive_float(value: object, name: str) -> Optional[float]:
    if _is_bool_scalar(value) or not isinstance(value, (int, float, np.integer, np.floating)):
        return None
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        return None
    return val


def _validate_fraction(value: object) -> Optional[float]:
    if _is_bool_scalar(value) or not isinstance(value, (int, float, np.integer, np.floating)):
        return None
    val = float(value)
    if not math.isfinite(val) or not (0.0 < val <= 1.0):
        return None
    return val


def _validate_positive_int(value: object, *, minimum: int = 1) -> Optional[int]:
    if _is_bool_scalar(value) or not isinstance(value, (int, np.integer)):
        return None
    val = int(value)
    if val < minimum:
        return None
    return val


def _contains_bool_or_masked(obj: object, *, _depth: int = 0) -> bool:
    """Recursively reject bools and MaskedArrays before ``np.asarray`` strips/upcasts them."""
    if _depth > 16:
        return True
    if _is_bool_scalar(obj) or np.ma.isMaskedArray(obj):
        return True
    if isinstance(obj, np.ndarray):
        if obj.dtype == bool or obj.dtype.kind == "b":
            return True
        if obj.dtype == object:
            return any(_contains_bool_or_masked(item, _depth=_depth + 1) for item in obj.flat)
        return False
    if isinstance(obj, (list, tuple)):
        return any(_contains_bool_or_masked(item, _depth=_depth + 1) for item in obj)
    return False


def _validate_point_cloud(
    points: object,
    name: str,
    *,
    min_points: int,
) -> Tuple[Optional[np.ndarray], Optional[str]]:
    """Validate an ``(N, 3)`` finite numeric point cloud without raising on bad data."""
    if points is None or isinstance(points, (str, bytes, bytearray, dict, set, frozenset)):
        return None, f"{name}: invalid_type"
    if _contains_bool_or_masked(points):
        return None, f"{name}: non_numeric_or_bool_or_masked"
    try:
        raw = np.asarray(points)
    except (TypeError, ValueError, OverflowError) as exc:
        return None, f"{name}: conversion_failed ({type(exc).__name__})"
    if raw.dtype == bool or raw.dtype.kind not in "iuf":
        return None, f"{name}: non_numeric_or_bool_dtype"
    try:
        pts = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        return None, f"{name}: float64_cast_failed"
    if pts.ndim != 2 or pts.shape[1] != 3:
        return None, f"{name}: expected_shape_Nx3"
    if len(pts) < min_points:
        return None, f"{name}: insufficient_points ({len(pts)} < {min_points})"
    if not np.all(np.isfinite(pts)):
        return None, f"{name}: contains_nan_or_inf"
    with np.errstate(over="ignore", invalid="ignore"):
        mean = np.mean(pts, axis=0, keepdims=True)
        centered = pts - mean
        cov = (centered.T @ centered) / float(len(pts))
    if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(centered)) or not np.all(np.isfinite(cov)):
        return None, f"{name}: covariance_overflow"
    try:
        eigvals = np.linalg.eigvalsh(0.5 * (cov + cov.T))
    except np.linalg.LinAlgError:
        return None, f"{name}: covariance_eigen_failed"
    min_var = _MIN_DEGENERATE_STD_MM ** 2
    # Require 3 non-degenerate spatial dimensions: a collapsed point, 1D line, or flat 2D plane
    # cannot distinguish a Left/Right reflection from a proper 180-deg rotation in SO(3).
    if float(eigvals[2]) <= min_var or float(eigvals[1]) <= min_var:
        return None, f"{name}: degenerate_geometry"
    if float(eigvals[0]) <= min_var:
        return None, f"{name}: degenerate_planar_geometry"
    return pts, None


def _validate_axis_hint(hint: object) -> Tuple[Optional[np.ndarray], Optional[str]]:
    if hint is None:
        return None, None
    if isinstance(hint, (str, bytes, bytearray, dict, set, frozenset)):
        return None, "occlusal_up_hint_lps: invalid_type"
    if _contains_bool_or_masked(hint):
        return None, "occlusal_up_hint_lps: non_numeric_or_bool_or_masked"
    try:
        raw = np.asarray(hint)
    except (TypeError, ValueError, OverflowError):
        return None, "occlusal_up_hint_lps: conversion_failed"
    if raw.dtype == bool or raw.dtype.kind not in "iuf":
        return None, "occlusal_up_hint_lps: non_numeric_or_bool"
    if raw.shape not in ((3,), (1, 3), (3, 1)):
        return None, "occlusal_up_hint_lps: expected_finite_3_vector"
    try:
        vec = np.asarray(raw, dtype=np.float64).reshape(3)
    except (TypeError, ValueError, OverflowError):
        return None, "occlusal_up_hint_lps: float64_cast_failed"
    if not np.all(np.isfinite(vec)):
        return None, "occlusal_up_hint_lps: expected_finite_3_vector"
    norm = float(np.linalg.norm(vec))
    if not math.isfinite(norm) or norm <= 1e-12:
        return None, "occlusal_up_hint_lps: zero_norm"
    return vec / norm, None


def _failed_proposal(
    reasons: Sequence[str],
    *,
    n_starts_evaluated: int = 0,
    n_distinct_basins: int = 0,
    fine_iterations: int = 0,
    best_candidate_4x4: Optional[np.ndarray] = None,
    inlier_rms_mm: Optional[float] = None,
    inlier_p95_mm: Optional[float] = None,
    inlier_fraction: Optional[float] = None,
    second_best_basin_rms_mm: Optional[float] = None,
    ambiguity_ratio: Optional[float] = None,
    det_rotation: Optional[float] = None,
    orthogonality_error: Optional[float] = None,
) -> GlobalRegProposal:
    return GlobalRegProposal(
        consensus_status=STATUS_FAILED,
        transform_4x4=None,
        rotation_3x3=None,
        translation_mm=None,
        best_candidate_4x4=_readonly_copy(best_candidate_4x4) if best_candidate_4x4 is not None else None,
        inlier_rms_mm=inlier_rms_mm,
        inlier_p95_mm=inlier_p95_mm,
        inlier_fraction=inlier_fraction,
        second_best_basin_rms_mm=second_best_basin_rms_mm,
        ambiguity_ratio=ambiguity_ratio,
        det_rotation=det_rotation,
        orthogonality_error=orthogonality_error,
        n_starts_evaluated=n_starts_evaluated,
        n_distinct_basins=n_distinct_basins,
        fine_iterations=fine_iterations,
        reasons=tuple(reasons),
        frame="CBCT_LPS",
        review_status=REVIEW_STATUS_DRAFT_AUTO,
        requires_doctor_confirmation=True,
        approval_implied=False,
    )


# ---------------------------------------------------------------------------
# SO(3) / SE(3) Geometry Primitives (Hard det(R) == +1 Enforcement)
# ---------------------------------------------------------------------------


def _project_so3(rot: np.ndarray) -> np.ndarray:
    """Project a 3x3 matrix to nearest proper rotation in SO(3) (strictly det == +1)."""
    u, _, vt = np.linalg.svd(np.asarray(rot, dtype=np.float64))
    det_sign = 1.0 if float(np.linalg.det(u @ vt)) >= 0.0 else -1.0
    r_so3 = u @ np.diag(np.array([1.0, 1.0, det_sign], dtype=np.float64)) @ vt
    return r_so3


def _compose_se3(rot: np.ndarray, trans: np.ndarray) -> np.ndarray:
    """Build and strictly verify a 4x4 SE(3) matrix via ``ivn.frames.assert_rigid``."""
    r_clean = _project_so3(rot)
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = r_clean
    mat[:3, 3] = np.asarray(trans, dtype=np.float64).reshape(3)
    assert_rigid(mat, tol=_SE3_TOL, name="reg_global_init_se3")
    return mat


def _verify_se3_strict(mat: np.ndarray) -> Tuple[bool, float, float]:
    """Return ``(ok, det_r, ortho_err)`` enforcing ``det(R)==+1`` and orthogonality ``< 1e-9``."""
    if mat.shape != (4, 4) or not np.all(np.isfinite(mat)):
        return False, float("nan"), float("nan")
    rot = mat[:3, :3]
    det_r = float(np.linalg.det(rot))
    ortho_err = float(np.max(np.abs(rot.T @ rot - np.eye(3, dtype=np.float64))))
    if not (math.isfinite(det_r) and math.isfinite(ortho_err)):
        return False, det_r, ortho_err
    if abs(det_r - 1.0) >= _SE3_TOL or ortho_err >= _SE3_TOL:
        return False, det_r, ortho_err
    try:
        assert_rigid(mat, tol=_SE3_TOL, name="reg_global_init_verify")
    except FrameError:
        return False, det_r, ortho_err
    return True, det_r, ortho_err


def _rotation_angle_deg(rot_a: np.ndarray, rot_b: np.ndarray) -> float:
    """Geodesic angle in degrees between two SO(3) rotation matrices."""
    rel = rot_a @ rot_b.T
    cos_val = 0.5 * (float(np.trace(rel)) - 1.0)
    cos_clamped = max(-1.0, min(1.0, cos_val))
    return math.degrees(math.acos(cos_clamped))


def pose_separation(
    transform_a: np.ndarray,
    transform_b: np.ndarray,
    pivot_point: np.ndarray,
) -> Tuple[float, float]:
    """Measure ``(rotation_diff_deg, centroid_shift_mm)`` between two SE(3) poses.

    Evaluating translation shift at ``pivot_point`` (source centroid) decouples pure translation
    separation from rotation about the object center, keeping basin clustering invariant to
    coordinate origin offsets.
    """
    ang_deg = _rotation_angle_deg(transform_a[:3, :3], transform_b[:3, :3])
    p = np.asarray(pivot_point, dtype=np.float64).reshape(3)
    pa = transform_a[:3, :3] @ p + transform_a[:3, 3]
    pb = transform_b[:3, :3] @ p + transform_b[:3, 3]
    shift_mm = float(np.linalg.norm(pa - pb))
    return ang_deg, shift_mm


def _rotation_about_axis(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    """Proper SO(3) rotation matrix about unit ``axis`` by ``angle_rad`` (Rodrigues formula)."""
    k = np.asarray(axis, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(k))
    if norm <= 1e-12:
        return np.eye(3, dtype=np.float64)
    k = k / norm
    kx, ky, kz = float(k[0]), float(k[1]), float(k[2])
    skew = np.array(
        [
            [0.0, -kz, ky],
            [kz, 0.0, -kx],
            [-ky, kx, 0.0],
        ],
        dtype=np.float64,
    )
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    rot = np.eye(3, dtype=np.float64) + s * skew + (1.0 - c) * (skew @ skew)
    return _project_so3(rot)


def _rotation_align_vectors(src_axis: np.ndarray, dst_axis: np.ndarray) -> np.ndarray:
    """Deterministic proper SO(3) rotation mapping unit ``src_axis`` onto unit ``dst_axis``."""
    a = np.asarray(src_axis, dtype=np.float64).reshape(3)
    b = np.asarray(dst_axis, dtype=np.float64).reshape(3)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return np.eye(3, dtype=np.float64)
    a = a / na
    b = b / nb
    dot = max(-1.0, min(1.0, float(np.dot(a, b))))
    if dot >= 1.0 - 1e-12:
        return np.eye(3, dtype=np.float64)
    if dot <= -1.0 + 1e-12:
        # 180-degree proper rotation about a deterministic axis orthogonal to `a`
        basis_idx = int(np.argmin(np.abs(a)))
        ref = np.zeros(3, dtype=np.float64)
        ref[basis_idx] = 1.0
        ortho = np.cross(a, ref)
        ortho = ortho / float(np.linalg.norm(ortho))
        return _rotation_about_axis(ortho, math.pi)
    v = np.cross(a, b)
    s = float(np.linalg.norm(v))
    if s <= 1e-12:
        return np.eye(3, dtype=np.float64)
    vx, vy, vz = float(v[0]), float(v[1]), float(v[2])
    skew = np.array(
        [
            [0.0, -vz, vy],
            [vz, 0.0, -vx],
            [-vy, vx, 0.0],
        ],
        dtype=np.float64,
    )
    rot = np.eye(3, dtype=np.float64) + skew + (skew @ skew) * ((1.0 - dot) / (s * s))
    return _project_so3(rot)


def _pca_frame_so3(
    points: np.ndarray,
    weights: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return deterministic right-handed PCA basis ``U (3, 3)`` (columns) and descending eigenvalues."""
    if weights is None:
        mean = np.mean(points, axis=0, keepdims=True)
        centered = points - mean
        cov = (centered.T @ centered) / float(len(points))
    else:
        w = np.asarray(weights, dtype=np.float64)
        w_sum = float(np.sum(w))
        wn = w / max(w_sum, 1e-30)
        mean = np.sum(points * wn[:, None], axis=0, keepdims=True)
        centered = points - mean
        cov = (centered * wn[:, None]).T @ centered
    eigvals_asc, eigvecs_asc = np.linalg.eigh(0.5 * (cov + cov.T))
    eigvals = eigvals_asc[::-1].copy()
    basis = eigvecs_asc[:, ::-1].copy()
    # Deterministic column sign canonicalization (largest-magnitude entry positive)
    for col in range(3):
        v = basis[:, col]
        idx = int(np.argmax(np.abs(v)))
        if v[idx] < 0.0:
            basis[:, col] = -v
    # Enforce right-handed SO(3) frame: det(basis) == +1
    if float(np.linalg.det(basis)) < 0.0:
        basis[:, 2] = -basis[:, 2]
    basis = _project_so3(basis)
    return basis, eigvals


# ---------------------------------------------------------------------------
# Deterministic Voxel-Grid Downsampling (Mass-Preserving)
# ---------------------------------------------------------------------------


def voxel_downsample_weighted(
    points: np.ndarray,
    voxel_size_mm: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministically downsample ``(N, 3)`` points to ``(centroids, voxel_counts)``.

    Preserving exact per-voxel point counts ensures sparse outlier points cannot be amplified
    relative to dense tooth surfaces during coarse PCA, centroid alignment, or Trimmed-ICP.
    Zero randomness; output order is lexicographically sorted by voxel index ``(vx, vy, vz)``.
    """
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) == 0 or voxel_size_mm <= 0.0:
        return pts.copy(), np.ones(len(pts), dtype=np.float64)
    origin = np.min(pts, axis=0)
    with np.errstate(over="ignore", invalid="ignore"):
        scaled = np.floor((pts - origin) / float(voxel_size_mm))
    if not np.all(np.isfinite(scaled)) or float(np.max(scaled)) >= float(1 << 60):
        # Span exceeds safe int64 voxel indexing range; return uncorrupted original points
        return pts.copy(), np.ones(len(pts), dtype=np.float64)
    vox = scaled.astype(np.int64)
    spans = np.max(vox, axis=0) + 1
    max_s0, max_s1, max_s2 = int(spans[0]), int(spans[1]), int(spans[2])

    if max_s0 > 0 and max_s1 > 0 and max_s2 > 0 and (max_s0 * max_s1 * max_s2) < (1 << 61):
        key = (vox[:, 0] * max_s1 + vox[:, 1]) * max_s2 + vox[:, 2]
        order = np.argsort(key, kind="mergesort")
        key_sorted = key[order]
        pts_sorted = pts[order]
        change = np.empty(len(key_sorted), dtype=bool)
        change[0] = True
        change[1:] = key_sorted[1:] != key_sorted[:-1]
    else:
        order = np.lexsort((vox[:, 2], vox[:, 1], vox[:, 0]))
        vox_sorted = vox[order]
        pts_sorted = pts[order]
        change = np.empty(len(vox_sorted), dtype=bool)
        change[0] = True
        change[1:] = np.any(vox_sorted[1:] != vox_sorted[:-1], axis=1)

    starts = np.flatnonzero(change)
    sums = np.add.reduceat(pts_sorted, starts, axis=0)
    counts = np.diff(np.append(starts, len(pts_sorted))).astype(np.float64)
    return sums / counts[:, None], counts


def voxel_downsample_deterministic(points: np.ndarray, voxel_size_mm: float) -> np.ndarray:
    """Deterministically downsample ``(N, 3)`` points by averaging points within each voxel cell."""
    centroids, _ = voxel_downsample_weighted(points, voxel_size_mm)
    return centroids


def _prepare_coarse_cloud(
    points: np.ndarray,
    *,
    voxel_mm: float,
    max_points: int,
    min_target_points: int = 120,
) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministically voxel-downsample for coarse search, returning ``(points, weights)``."""
    step = float(voxel_mm)
    down, weights = voxel_downsample_weighted(points, step)
    target_min = min(len(points), min_target_points)
    # If coarse voxel is too large for a small/sparse cloud, refine deterministically
    for _ in range(6):
        if len(down) >= target_min:
            break
        step *= 0.5
        down, weights = voxel_downsample_weighted(points, step)
    if len(down) < target_min:
        down = points.copy()
        weights = np.ones(len(points), dtype=np.float64)
    # If still above coarse point budget (e.g., very large scan), coarsen smoothly
    for _ in range(10):
        if len(down) <= max_points:
            break
        scale = max(1.25, math.sqrt(float(len(down)) / float(max_points)))
        step *= scale
        down, weights = voxel_downsample_weighted(points, step)
    if len(down) > max_points:
        idx = np.round(np.linspace(0, len(down) - 1, max_points)).astype(np.int64)
        down = down[idx]
        weights = weights[idx]
    return down, weights


def _prepare_fine_cloud(
    points: np.ndarray,
    *,
    max_points: int,
    initial_voxel_mm: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Use full cloud when within budget; otherwise deterministically voxel-downsample with weights."""
    if len(points) <= max_points:
        return points, np.ones(len(points), dtype=np.float64)
    step = float(initial_voxel_mm)
    down, weights = voxel_downsample_weighted(points, step)
    for _ in range(10):
        if len(down) <= max_points:
            break
        scale = max(1.2, math.sqrt(float(len(down)) / float(max_points)))
        step *= scale
        down, weights = voxel_downsample_weighted(points, step)
    if len(down) > max_points:
        idx = np.round(np.linspace(0, len(down) - 1, max_points)).astype(np.int64)
        down = down[idx]
        weights = weights[idx]
    return down, weights


# ---------------------------------------------------------------------------
# Multi-Start SO(3) Rotation Bank
# ---------------------------------------------------------------------------


def _build_multistart_rotations(
    src_coarse: np.ndarray,
    tgt_coarse: np.ndarray,
    *,
    src_weights: Optional[np.ndarray] = None,
    tgt_weights: Optional[np.ndarray] = None,
    occlusal_up_hint_lps: Optional[np.ndarray],
    yaw_step_deg: float,
) -> List[np.ndarray]:
    """Generate deterministic proper SO(3) starts (zero reflections)."""
    u_src, _ = _pca_frame_so3(src_coarse, weights=src_weights)
    u_tgt, _ = _pca_frame_so3(tgt_coarse, weights=tgt_weights)

    candidates: List[np.ndarray] = []

    # 1. All 4 proper (det == +1) PCA eigenvector sign combinations
    for signs in _PROPER_PCA_SIGNS:
        r_pca = (u_tgt * signs[None, :]) @ u_src.T
        candidates.append(_project_so3(r_pca))

    # 2. Deterministic yaw sweep around primary occlusal axis (-150 deg .. +180 deg)
    n_yaw = max(4, int(round(360.0 / float(yaw_step_deg))))
    actual_step = 360.0 / float(n_yaw)
    yaw_angles_deg = [(-180.0 + actual_step * (i + 1)) for i in range(n_yaw)]

    primary_tgt_axis = occlusal_up_hint_lps if occlusal_up_hint_lps is not None else u_tgt[:, 2]
    # Align both minor (u_2) and middle (u_1) source PCA axes to +/- occlusal axis so heavy
    # gingival/palatal base outliers that swap u_1/u_2 still land inside the yaw sweep.
    base_aligns = [
        _rotation_align_vectors(u_src[:, 2], primary_tgt_axis),
        _rotation_align_vectors(u_src[:, 2], -primary_tgt_axis),
        _rotation_align_vectors(u_src[:, 1], primary_tgt_axis),
        _rotation_align_vectors(u_src[:, 1], -primary_tgt_axis),
        np.eye(3, dtype=np.float64),
    ]
    for r_base in base_aligns:
        for deg in yaw_angles_deg:
            r_yaw = _rotation_about_axis(primary_tgt_axis, math.radians(deg)) @ r_base
            candidates.append(_project_so3(r_yaw))

    # 3. Roll sweep around target major arch axis (u_0 -> +/- v_0): handles both asymmetric
    # gingival/palate tilts mixing (u_1, u_2) around the arch span and axisymmetric tall cylinders.
    major_tgt = u_tgt[:, 0]
    major_src = u_src[:, 0]
    for r_base in (
        _rotation_align_vectors(major_src, major_tgt),
        _rotation_align_vectors(major_src, -major_tgt),
    ):
        for deg in yaw_angles_deg:
            r_roll = _rotation_about_axis(major_tgt, math.radians(deg)) @ r_base
            candidates.append(_project_so3(r_roll))

    # Deduplicate in SO(3) while preserving deterministic order
    unique: List[np.ndarray] = []
    for r_cand in candidates:
        if all(_rotation_angle_deg(r_cand, r_prev) >= _START_DEDUP_ANGLE_DEG for r_prev in unique):
            unique.append(r_cand)
    return unique


# ---------------------------------------------------------------------------
# Deterministic Trimmed-ICP (Hard det(R) == +1 Kabsch Updates)
# ---------------------------------------------------------------------------


def _kabsch_so3(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    weights: Optional[np.ndarray] = None,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Closed-form Kabsch rigid fit (optionally weighted) with strict ``det(R) == +1``."""
    if len(src_pts) < 3:
        return None
    if weights is None:
        mu_s = np.mean(src_pts, axis=0)
        mu_d = np.mean(dst_pts, axis=0)
        cov = (src_pts - mu_s).T @ (dst_pts - mu_d)
    else:
        w = np.asarray(weights, dtype=np.float64)
        w_sum = float(np.sum(w))
        if not math.isfinite(w_sum) or w_sum <= 1e-15:
            return None
        wn = w / w_sum
        mu_s = np.sum(src_pts * wn[:, None], axis=0)
        mu_d = np.sum(dst_pts * wn[:, None], axis=0)
        cov = ((src_pts - mu_s) * wn[:, None]).T @ (dst_pts - mu_d)
    if not np.all(np.isfinite(cov)):
        return None
    try:
        u, _, vt = np.linalg.svd(cov)
    except np.linalg.LinAlgError:
        return None
    det_sign = 1.0 if float(np.linalg.det(vt.T @ u.T)) >= 0.0 else -1.0
    rot = vt.T @ np.diag(np.array([1.0, 1.0, det_sign], dtype=np.float64)) @ u.T
    trans = mu_d - rot @ mu_s
    if not (np.all(np.isfinite(rot)) and np.all(np.isfinite(trans))):
        return None
    return rot, trans


def _select_trimmed_indices(
    dists: np.ndarray,
    trim_fraction: float,
    weights: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Select smallest-distance indices covering ``trim_fraction`` of total point mass."""
    n = len(dists)
    order = np.argsort(dists, kind="mergesort")
    if weights is None:
        k_trim = max(3, min(n, int(math.floor(float(trim_fraction) * float(n)))))
        return order[:k_trim]
    w_ord = weights[order]
    total_w = float(np.sum(w_ord))
    target_w = float(trim_fraction) * total_w
    cum_w = np.cumsum(w_ord)
    k_trim = int(np.searchsorted(cum_w, target_w, side="left")) + 1
    k_trim = max(3, min(n, k_trim))
    return order[:k_trim]


def trimmed_icp_se3(
    source_points: np.ndarray,
    target_tree: cKDTree,
    target_points: np.ndarray,
    init_transform_4x4: np.ndarray,
    *,
    trim_fraction: float,
    max_iters: int,
    tol_mm: float,
    source_weights: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float, int]:
    """Deterministic Trimmed-ICP in SE(3) with guaranteed ``det(R) == +1``.

    Uses stable mergesort tie-breaking and optional voxel mass weights so outputs are
    bitwise repeatable across runs and immune to sparse-outlier amplification.
    """
    rot = _project_so3(init_transform_4x4[:3, :3])
    trans = np.array(init_transform_4x4[:3, 3], dtype=np.float64, copy=True)

    iters_run = 0
    transformed = source_points @ rot.T + trans
    for it in range(1, max_iters + 1):
        iters_run = it
        dists, nn_idx = target_tree.query(transformed, k=1)
        inlier_idx = _select_trimmed_indices(dists, trim_fraction, weights=source_weights)
        w_in = source_weights[inlier_idx] if source_weights is not None else None
        fit = _kabsch_so3(source_points[inlier_idx], target_points[nn_idx[inlier_idx]], weights=w_in)
        if fit is None:
            break
        r_new, t_new = fit
        transformed_new = source_points @ r_new.T + t_new
        step_rms = float(np.sqrt(np.mean(np.sum((transformed_new - transformed) ** 2, axis=1))))
        rot, trans, transformed = r_new, t_new, transformed_new
        if step_rms < tol_mm:
            break

    # Final trimmed RMS at converged pose
    final_dists, _ = target_tree.query(transformed, k=1)
    final_idx = _select_trimmed_indices(final_dists, trim_fraction, weights=source_weights)
    if source_weights is None:
        trimmed_rms = float(np.sqrt(np.mean(final_dists[final_idx] ** 2)))
    else:
        w_fin = source_weights[final_idx]
        trimmed_rms = float(np.sqrt(np.sum(w_fin * (final_dists[final_idx] ** 2)) / max(float(np.sum(w_fin)), 1e-30)))
    final_mat = _compose_se3(rot, trans)
    return final_mat, trimmed_rms, iters_run


def _evaluate_basin_metrics(
    source_points: np.ndarray,
    target_tree: cKDTree,
    transform_4x4: np.ndarray,
    *,
    trim_fraction: float,
    inlier_distance_threshold_mm: float,
    source_weights: Optional[np.ndarray] = None,
) -> Tuple[float, float, float]:
    """Compute honest ``(inlier_rms_mm, inlier_p95_mm, inlier_fraction)`` for a converged pose."""
    transformed = source_points @ transform_4x4[:3, :3].T + transform_4x4[:3, 3]
    dists, _ = target_tree.query(transformed, k=1)
    inlier_idx = _select_trimmed_indices(dists, trim_fraction, weights=source_weights)
    trimmed_dists = dists[inlier_idx]
    if source_weights is None:
        inlier_rms = float(np.sqrt(np.mean(trimmed_dists ** 2)))
        inlier_p95 = float(np.percentile(trimmed_dists, 95.0))
        inlier_fraction = float(np.mean(dists <= float(inlier_distance_threshold_mm)))
    else:
        w_in = source_weights[inlier_idx]
        w_in_sum = max(float(np.sum(w_in)), 1e-30)
        inlier_rms = float(np.sqrt(np.sum(w_in * (trimmed_dists ** 2)) / w_in_sum))
        cum_w = np.cumsum(w_in) / w_in_sum
        p95_pos = int(np.searchsorted(cum_w, 0.95, side="left"))
        p95_pos = min(p95_pos, len(trimmed_dists) - 1)
        inlier_p95 = float(trimmed_dists[p95_pos])
        total_w = max(float(np.sum(source_weights)), 1e-30)
        inlier_fraction = float(np.sum(source_weights[dists <= float(inlier_distance_threshold_mm)]) / total_w)
    return inlier_rms, inlier_p95, inlier_fraction


# ---------------------------------------------------------------------------
# Main Public Entry Point
# ---------------------------------------------------------------------------


def global_init_rigid_icp(
    source_points_lps: np.ndarray,
    target_points_lps: np.ndarray,
    *,
    occlusal_up_hint_lps: Optional[Sequence[float]] = None,
    coarse_voxel_mm: float = 1.5,
    yaw_step_deg: float = 30.0,
    coarse_trim_fraction: float = 0.75,
    coarse_max_iters: int = 15,
    top_k_basins: int = 3,
    fine_trim_fraction: float = 0.80,
    fine_max_iters: int = DEFAULT_FINE_MAX_ITERS,
    fine_convergence_tol_mm: float = 1e-5,
    inlier_distance_threshold_mm: float = DEFAULT_INLIER_DISTANCE_THRESHOLD_MM,
    max_rms_mm: float = DEFAULT_MAX_RMS_MM,
    min_inlier_fraction: float = DEFAULT_MIN_INLIER_FRACTION,
    min_ambiguity_ratio: float = DEFAULT_MIN_AMBIGUITY_RATIO,
    distinct_angle_deg: float = DEFAULT_DISTINCT_ANGLE_DEG,
    distinct_translation_mm: float = DEFAULT_DISTINCT_TRANSLATION_MM,
    min_points: int = 30,
    max_coarse_source_points: int = DEFAULT_MAX_COARSE_SOURCE_POINTS,
    max_coarse_target_points: int = DEFAULT_MAX_COARSE_TARGET_POINTS,
    max_fine_source_points: int = DEFAULT_MAX_FINE_SOURCE_POINTS,
    max_fine_target_points: int = DEFAULT_MAX_FINE_TARGET_POINTS,
) -> GlobalRegProposal:
    """Multi-start deterministic SO(3) global initializer + fine Trimmed-ICP in ``CBCT_LPS`` (mm).

    Defaults are loaded from ``config/presets/registration_bsr_observed.json`` and
    ``config/presets/bite_bsr_observed.json`` (``max_rms_mm=0.5``,
    ``inlier_distance_threshold_mm=1.0``, ``fine_max_iters=150``,
    ``max_coarse_source_points=600``, ``max_coarse_target_points=8000``,
    ``max_fine_source_points=4000``, ``max_fine_target_points=30000``,
    ``distinct_angle_deg=10.0``), while keeping strictly tighter IVN consensus gates
    (``min_inlier_fraction=0.55`` vs 0.4, ``min_ambiguity_ratio=1.15`` vs 1/0.9,
    ``distinct_translation_mm=2.0`` vs 8.0). Unlike BSR Worker's unweighted bbox-center
    pre-shift (``R-17 §2`` ``0x140049420``), coarse alignment uses mass-preserving
    voxel-weighted centroids so sparse outliers cannot skew initialization. Normal-based
    ``bsr_d2_perm`` triplet matching remains available in ``ivn.reg_init_triplet``.

    Parameters
    ----------
    source_points_lps:
        IOS tooth crown point cloud ``(N, 3)`` (mm).
    target_points_lps:
        CBCT teeth point cloud ``(M, 3)`` in ``CBCT_LPS`` (mm).
    occlusal_up_hint_lps:
        Optional 3D occlusal axis unit hint in ``CBCT_LPS``; defaults to target's smallest-variance
        PCA axis when omitted.
    """
    # 0. Fail-closed parameter & input validation
    min_pts = _validate_positive_int(min_points, minimum=10)
    top_k = _validate_positive_int(top_k_basins, minimum=1)
    c_iters = _validate_positive_int(coarse_max_iters, minimum=1)
    f_iters = _validate_positive_int(fine_max_iters, minimum=1)
    max_c_src = _validate_positive_int(max_coarse_source_points, minimum=30)
    max_c_tgt = _validate_positive_int(max_coarse_target_points, minimum=30)
    max_f_src = _validate_positive_int(max_fine_source_points, minimum=30)
    max_f_tgt = _validate_positive_int(max_fine_target_points, minimum=30)
    c_vox = _validate_positive_float(coarse_voxel_mm, "coarse_voxel_mm")
    y_step = _validate_positive_float(yaw_step_deg, "yaw_step_deg")
    c_trim = _validate_fraction(coarse_trim_fraction)
    f_trim = _validate_fraction(fine_trim_fraction)
    f_tol = _validate_positive_float(fine_convergence_tol_mm, "fine_convergence_tol_mm")
    inlier_thresh = _validate_positive_float(inlier_distance_threshold_mm, "inlier_distance_threshold_mm")
    rms_lim = _validate_positive_float(max_rms_mm, "max_rms_mm")
    min_inlier_frac = _validate_fraction(min_inlier_fraction)
    min_ambig = _validate_positive_float(min_ambiguity_ratio, "min_ambiguity_ratio")
    dist_ang = _validate_positive_float(distinct_angle_deg, "distinct_angle_deg")
    dist_trans = _validate_positive_float(distinct_translation_mm, "distinct_translation_mm")

    if any(
        x is None
        for x in (
            min_pts,
            top_k,
            c_iters,
            f_iters,
            max_c_src,
            max_c_tgt,
            max_f_src,
            max_f_tgt,
            c_vox,
            y_step,
            c_trim,
            f_trim,
            f_tol,
            inlier_thresh,
            rms_lim,
            min_inlier_frac,
            min_ambig,
            dist_ang,
            dist_trans,
        )
    ):
        return _failed_proposal(["invalid_configuration_parameters"])

    assert min_pts is not None and top_k is not None and c_iters is not None and f_iters is not None
    assert max_c_src is not None and max_c_tgt is not None and max_f_src is not None and max_f_tgt is not None
    assert c_vox is not None and y_step is not None and c_trim is not None and f_trim is not None
    assert f_tol is not None and inlier_thresh is not None and rms_lim is not None
    assert min_inlier_frac is not None and min_ambig is not None
    assert dist_ang is not None and dist_trans is not None

    if y_step < _START_DEDUP_ANGLE_DEG or y_step > 90.0 or min_ambig < 1.0:
        return _failed_proposal(["invalid_yaw_step_or_ambiguity_ratio"])

    src, src_err = _validate_point_cloud(source_points_lps, "source_points_lps", min_points=min_pts)
    if src_err is not None or src is None:
        return _failed_proposal([src_err or "source_points_lps: invalid"])

    tgt, tgt_err = _validate_point_cloud(target_points_lps, "target_points_lps", min_points=min_pts)
    if tgt_err is not None or tgt is None:
        return _failed_proposal([tgt_err or "target_points_lps: invalid"])

    hint_vec, hint_err = _validate_axis_hint(occlusal_up_hint_lps)
    if hint_err is not None:
        return _failed_proposal([hint_err])

    # 1. Deterministic mass-preserving voxel-grid downsampling for coarse search
    src_coarse, src_coarse_w = _prepare_coarse_cloud(src, voxel_mm=c_vox, max_points=max_c_src)
    tgt_coarse, tgt_coarse_w = _prepare_coarse_cloud(tgt, voxel_mm=c_vox, max_points=max_c_tgt)
    c_src_mean = np.sum(src_coarse * src_coarse_w[:, None], axis=0) / float(np.sum(src_coarse_w))
    c_tgt_mean = np.sum(tgt_coarse * tgt_coarse_w[:, None], axis=0) / float(np.sum(tgt_coarse_w))
    tgt_coarse_tree = cKDTree(tgt_coarse)

    # 2. Deterministic multi-start SO(3) bank (4 proper PCA + yaw/roll sweeps, ZERO reflections)
    try:
        start_rotations = _build_multistart_rotations(
            src_coarse,
            tgt_coarse,
            src_weights=src_coarse_w,
            tgt_weights=tgt_coarse_w,
            occlusal_up_hint_lps=hint_vec,
            yaw_step_deg=y_step,
        )

        # Deterministic target anchors: always align source centroid to full target centroid;
        # when source spans substantially less than target (half-arch / quadrant partial IOS scan),
        # also evaluate the two symmetric target-half centroids along target's major arch axis
        # (SE(3)-invariant pair: flipping u_tgt[:, 0] sign merely swaps the two anchors).
        u_src_c, eig_src_c = _pca_frame_so3(src_coarse, weights=src_coarse_w)
        u_tgt_c, eig_tgt_c = _pca_frame_so3(tgt_coarse, weights=tgt_coarse_w)
        src_major_std = math.sqrt(max(float(eig_src_c[0]), 0.0))
        tgt_major_std = math.sqrt(max(float(eig_tgt_c[0]), 0.0))
        target_anchors: List[np.ndarray] = [c_tgt_mean]
        if tgt_major_std > 0.0 and src_major_std < 0.90 * tgt_major_std:
            proj_t = (tgt_coarse - c_tgt_mean) @ u_tgt_c[:, 0]
            masks: List[np.ndarray] = [proj_t <= 0.0, proj_t >= 0.0]
            if src_major_std < 0.70 * tgt_major_std:
                # Single-quadrant scan: also probe outer-third centroids along the major arch axis
                masks.extend([proj_t <= -0.5 * tgt_major_std, proj_t >= 0.5 * tgt_major_std])
            for mask in masks:
                if int(np.sum(mask)) >= 3:
                    w_half = tgt_coarse_w[mask]
                    w_half_sum = float(np.sum(w_half))
                    if w_half_sum > 1e-30:
                        cand_anchor = np.sum(tgt_coarse[mask] * w_half[:, None], axis=0) / w_half_sum
                        if all(float(np.linalg.norm(cand_anchor - prev)) >= 1.0 for prev in target_anchors):
                            target_anchors.append(cand_anchor)

        coarse_results: List[Tuple[float, int, np.ndarray]] = []
        n_starts_evaluated = 0
        for anchor_idx, anchor_pt in enumerate(target_anchors):
            if anchor_idx == 0:
                rots_for_anchor = start_rotations
            else:
                # Compact rotation subset covering occlusal-up/down yaw sweep + 4 proper PCA starts
                # for partial half-arch / quadrant scans centered off the full-arch midline.
                n_yaw_p = max(4, int(round(360.0 / float(y_step))))
                step_p = 360.0 / float(n_yaw_p)
                yaw_p = [(-180.0 + step_p * (i + 1)) for i in range(n_yaw_p)]
                prim_ax = hint_vec if hint_vec is not None else u_tgt_c[:, 2]
                raw_p: List[np.ndarray] = [
                    _project_so3((u_tgt_c * signs[None, :]) @ u_src_c.T) for signs in _PROPER_PCA_SIGNS
                ]
                for r_base in (
                    _rotation_align_vectors(u_src_c[:, 2], prim_ax),
                    _rotation_align_vectors(u_src_c[:, 2], -prim_ax),
                ):
                    for deg in yaw_p:
                        raw_p.append(_project_so3(_rotation_about_axis(prim_ax, math.radians(deg)) @ r_base))
                rots_for_anchor = []
                for r_cand in raw_p:
                    if all(_rotation_angle_deg(r_cand, r_prev) >= _START_DEDUP_ANGLE_DEG for r_prev in rots_for_anchor):
                        rots_for_anchor.append(r_cand)
            for rot0 in rots_for_anchor:
                idx = n_starts_evaluated
                n_starts_evaluated += 1
                trans0 = anchor_pt - rot0 @ c_src_mean
                init_mat = _compose_se3(rot0, trans0)
                mat_c, rms_c, _ = trimmed_icp_se3(
                    src_coarse,
                    tgt_coarse_tree,
                    tgt_coarse,
                    init_mat,
                    trim_fraction=c_trim,
                    max_iters=c_iters,
                    tol_mm=1e-3,
                    source_weights=src_coarse_w,
                )
                coarse_results.append((rms_c, idx, mat_c))

        coarse_results.sort(key=lambda item: (item[0], item[1]))

        # 3. Select Top-K distinct coarse basins (> distinct_angle_deg OR > distinct_translation_mm)
        coarse_basins: List[Tuple[float, int, np.ndarray]] = []
        for rms_c, idx, mat_c in coarse_results:
            is_distinct = True
            for _, _, kept_mat in coarse_basins:
                ang_d, shift_d = pose_separation(mat_c, kept_mat, c_src_mean)
                if ang_d <= dist_ang and shift_d <= dist_trans:
                    is_distinct = False
                    break
            if is_distinct:
                coarse_basins.append((rms_c, idx, mat_c))
                if len(coarse_basins) >= top_k:
                    break

        if not coarse_basins:
            return _failed_proposal(
                ["no_coarse_basins_found"],
                n_starts_evaluated=n_starts_evaluated,
            )

        # 4. Fine Trimmed-ICP on full / fine clouds for Top-K distinct coarse basins
        src_fine, src_fine_w = _prepare_fine_cloud(src, max_points=max_f_src, initial_voxel_mm=0.40)
        tgt_fine, _ = _prepare_fine_cloud(tgt, max_points=max_f_tgt, initial_voxel_mm=0.25)
        fine_w_arg: Optional[np.ndarray] = None if len(src_fine) == len(src) else src_fine_w
        src_fine_mean = (
            np.mean(src_fine, axis=0)
            if fine_w_arg is None
            else np.sum(src_fine * fine_w_arg[:, None], axis=0) / float(np.sum(fine_w_arg))
        )
        tgt_fine_tree = cKDTree(tgt_fine)

        # Tuple: (inlier_rms_mm, inlier_p95_mm, inlier_fraction, start_idx, fine_iters, transform_4x4)
        fine_results: List[Tuple[float, float, float, int, int, np.ndarray]] = []
        for _, start_idx, mat_c in coarse_basins:
            mat_f, _, iters_f = trimmed_icp_se3(
                src_fine,
                tgt_fine_tree,
                tgt_fine,
                mat_c,
                trim_fraction=f_trim,
                max_iters=f_iters,
                tol_mm=f_tol,
                source_weights=fine_w_arg,
            )
            rms_f, p95_f, frac_f = _evaluate_basin_metrics(
                src_fine,
                tgt_fine_tree,
                mat_f,
                trim_fraction=f_trim,
                inlier_distance_threshold_mm=inlier_thresh,
                source_weights=fine_w_arg,
            )
            fine_results.append((rms_f, p95_f, frac_f, start_idx, iters_f, mat_f))

        fine_results.sort(key=lambda item: (item[0], -item[2], item[3]))

        # Deduplicate fine basins in case multiple coarse starts converged to the same global minimum
        distinct_fine: List[Tuple[float, float, float, int, int, np.ndarray]] = []
        for entry in fine_results:
            mat_f = entry[5]
            is_distinct = True
            for kept in distinct_fine:
                ang_d, shift_d = pose_separation(mat_f, kept[5], src_fine_mean)
                if ang_d <= dist_ang and shift_d <= dist_trans:
                    is_distinct = False
                    break
            if is_distinct:
                distinct_fine.append(entry)

        # If all Top-K coarse starts collapsed into a single fine basin, probe up to 3 distinct
        # remaining coarse basins (separated by > distinct_angle_deg or > distinct_translation_mm)
        # so funnel neighbors or one mediocre far candidate cannot hide a true symmetry basin.
        if len(distinct_fine) == 1:
            best_mat_so_far = distinct_fine[0][5]
            tried_starts = {entry[3] for entry in fine_results}
            probed_far_mats: List[np.ndarray] = []
            max_fallback_probes = 3
            for _, start_idx, mat_c in coarse_results:
                if start_idx in tried_starts:
                    continue
                ang_d, shift_d = pose_separation(mat_c, best_mat_so_far, c_src_mean)
                if ang_d <= dist_ang and shift_d <= dist_trans:
                    continue
                if any(
                    all(v <= th for v, th in zip(pose_separation(mat_c, prev_m, c_src_mean), (dist_ang, dist_trans)))
                    for prev_m in probed_far_mats
                ):
                    continue
                probed_far_mats.append(mat_c)
                mat_f, _, iters_f = trimmed_icp_se3(
                    src_fine,
                    tgt_fine_tree,
                    tgt_fine,
                    mat_c,
                    trim_fraction=f_trim,
                    max_iters=f_iters,
                    tol_mm=f_tol,
                    source_weights=fine_w_arg,
                )
                rms_f, p95_f, frac_f = _evaluate_basin_metrics(
                    src_fine,
                    tgt_fine_tree,
                    mat_f,
                    trim_fraction=f_trim,
                    inlier_distance_threshold_mm=inlier_thresh,
                    source_weights=fine_w_arg,
                )
                ang_fin, shift_fin = pose_separation(mat_f, best_mat_so_far, src_fine_mean)
                if ang_fin > dist_ang or shift_fin > dist_trans:
                    distinct_fine.append((rms_f, p95_f, frac_f, start_idx, iters_f, mat_f))
                    distinct_fine.sort(key=lambda item: (item[0], -item[2], item[3]))
                    best_mat_so_far = distinct_fine[0][5]
                    eff_b = max(float(distinct_fine[0][0]), _AMBIGUITY_RMS_FLOOR_MM)
                    eff_s = max(float(distinct_fine[1][0]), _AMBIGUITY_RMS_FLOOR_MM)
                    if (eff_s / eff_b) < min_ambig:
                        break
                if len(probed_far_mats) >= max_fallback_probes:
                    break
    except (np.linalg.LinAlgError, FrameError, ValueError, OverflowError) as exc:
        return _failed_proposal([f"registration_numerical_error ({type(exc).__name__})"])

    best_rms, best_p95, best_frac, _, best_iters, best_mat = distinct_fine[0]

    # 5. Strict SE(3) / det(R) == +1 & orthogonality guard
    se3_ok, det_r, ortho_err = _verify_se3_strict(best_mat)
    if not se3_ok:
        return _failed_proposal(
            [f"se3_guard_violation (det={det_r:.9g}, ortho_err={ortho_err:.3e})"],
            n_starts_evaluated=n_starts_evaluated,
            n_distinct_basins=len(distinct_fine),
            fine_iterations=best_iters,
            inlier_rms_mm=best_rms,
            inlier_p95_mm=best_p95,
            inlier_fraction=best_frac,
            det_rotation=det_r,
            orthogonality_error=ortho_err,
        )

    # 6. Compute ambiguity ratio against competing distinct basin
    second_rms: Optional[float] = None
    ambiguity_ratio: Optional[float] = None
    if len(distinct_fine) >= 2:
        second_rms = float(distinct_fine[1][0])
        eff_best = max(float(best_rms), _AMBIGUITY_RMS_FLOOR_MM)
        eff_second = max(float(second_rms), _AMBIGUITY_RMS_FLOOR_MM)
        ambiguity_ratio = float(eff_second / eff_best)

    # 7. Fail-closed consensus gating
    reasons: List[str] = []
    quality_ok = True
    if not math.isfinite(best_rms) or best_rms > rms_lim:
        quality_ok = False
        reasons.append(f"inlier_rms_exceeds_limit ({best_rms:.4f} mm > {rms_lim:.4f} mm)")
    if not math.isfinite(best_frac) or best_frac < min_inlier_frac:
        quality_ok = False
        reasons.append(f"inlier_fraction_below_limit ({best_frac:.3f} < {min_inlier_frac:.3f})")

    if not quality_ok:
        return _failed_proposal(
            reasons,
            n_starts_evaluated=n_starts_evaluated,
            n_distinct_basins=len(distinct_fine),
            fine_iterations=best_iters,
            best_candidate_4x4=best_mat,
            inlier_rms_mm=best_rms,
            inlier_p95_mm=best_p95,
            inlier_fraction=best_frac,
            second_best_basin_rms_mm=second_rms,
            ambiguity_ratio=ambiguity_ratio,
            det_rotation=det_r,
            orthogonality_error=ortho_err,
        )

    if ambiguity_ratio is not None and ambiguity_ratio < min_ambig:
        return GlobalRegProposal(
            consensus_status=STATUS_AMBIGUOUS_FAIL_CLOSED,
            transform_4x4=None,
            rotation_3x3=None,
            translation_mm=None,
            best_candidate_4x4=_readonly_copy(best_mat),
            inlier_rms_mm=best_rms,
            inlier_p95_mm=best_p95,
            inlier_fraction=best_frac,
            second_best_basin_rms_mm=second_rms,
            ambiguity_ratio=ambiguity_ratio,
            det_rotation=det_r,
            orthogonality_error=ortho_err,
            n_starts_evaluated=n_starts_evaluated,
            n_distinct_basins=len(distinct_fine),
            fine_iterations=best_iters,
            reasons=(
                f"ambiguous_competing_basin (ratio={ambiguity_ratio:.3f} < {min_ambig:.3f}; "
                f"best_rms={best_rms:.4f} mm, second_rms={second_rms:.4f} mm)",
            ),
            frame="CBCT_LPS",
            review_status=REVIEW_STATUS_DRAFT_AUTO,
            requires_doctor_confirmation=True,
            approval_implied=False,
        )

    # 8. Deterministic mirror/chirality ambiguity veto (internal probe ONLY — output stays SO(3)):
    #    Catches bilaterally near-symmetric arches where an L/R-mirrored IOS scan achieves a
    #    competitive (or lower) RMS under reflection than the best proper rotation.
    try:
        u_src_f, _ = _pca_frame_so3(src_fine, weights=fine_w_arg)
        best_mir_rms = float("inf")
        for axis_idx in range(3):
            ax = u_src_f[:, axis_idx]
            refl = np.eye(3, dtype=np.float64) - 2.0 * np.outer(ax, ax)
            src_mir = (src_fine - src_fine_mean) @ refl.T + src_fine_mean
            mat_mir, _, _ = trimmed_icp_se3(
                src_mir,
                tgt_fine_tree,
                tgt_fine,
                best_mat,
                trim_fraction=f_trim,
                max_iters=min(f_iters, 25),
                tol_mm=max(f_tol, 1e-4),
                source_weights=fine_w_arg,
            )
            rms_mir, _, _ = _evaluate_basin_metrics(
                src_mir,
                tgt_fine_tree,
                mat_mir,
                trim_fraction=f_trim,
                inlier_distance_threshold_mm=inlier_thresh,
                source_weights=fine_w_arg,
            )
            if math.isfinite(rms_mir) and rms_mir < best_mir_rms:
                best_mir_rms = rms_mir
    except (np.linalg.LinAlgError, FrameError, ValueError, OverflowError) as exc:
        return _failed_proposal(
            [f"mirror_check_numerical_error ({type(exc).__name__})"],
            n_starts_evaluated=n_starts_evaluated,
            n_distinct_basins=len(distinct_fine),
            fine_iterations=best_iters,
            best_candidate_4x4=best_mat,
            inlier_rms_mm=best_rms,
            inlier_p95_mm=best_p95,
            inlier_fraction=best_frac,
            second_best_basin_rms_mm=second_rms,
            ambiguity_ratio=ambiguity_ratio,
            det_rotation=det_r,
            orthogonality_error=ortho_err,
        )

    if math.isfinite(best_mir_rms):
        eff_best_m = max(float(best_rms), _AMBIGUITY_RMS_FLOOR_MM)
        eff_mir = max(float(best_mir_rms), _AMBIGUITY_RMS_FLOOR_MM)
        mirror_ratio = float(eff_mir / eff_best_m)
        if mirror_ratio < min_ambig:
            return GlobalRegProposal(
                consensus_status=STATUS_AMBIGUOUS_FAIL_CLOSED,
                transform_4x4=None,
                rotation_3x3=None,
                translation_mm=None,
                best_candidate_4x4=_readonly_copy(best_mat),
                inlier_rms_mm=best_rms,
                inlier_p95_mm=best_p95,
                inlier_fraction=best_frac,
                second_best_basin_rms_mm=second_rms,
                ambiguity_ratio=ambiguity_ratio,
                det_rotation=det_r,
                orthogonality_error=ortho_err,
                n_starts_evaluated=n_starts_evaluated,
                n_distinct_basins=len(distinct_fine),
                fine_iterations=best_iters,
                reasons=(
                    f"ambiguous_mirror_symmetry (mirror_ratio={mirror_ratio:.3f} < {min_ambig:.3f}; "
                    f"best_rms={best_rms:.4f} mm, mirror_rms={best_mir_rms:.4f} mm)",
                ),
                frame="CBCT_LPS",
                review_status=REVIEW_STATUS_DRAFT_AUTO,
                requires_doctor_confirmation=True,
                approval_implied=False,
            )

    # All quality, chirality, and uniqueness gates satisfied -> ESTIMATED (still draft_auto)
    best_mat_ro = _readonly_copy(best_mat)
    rot_ro = _readonly_copy(best_mat[:3, :3])
    trans_ro = _readonly_copy(best_mat[:3, 3])
    return GlobalRegProposal(
        consensus_status=STATUS_ESTIMATED,
        transform_4x4=best_mat_ro,
        rotation_3x3=rot_ro,
        translation_mm=trans_ro,
        best_candidate_4x4=best_mat_ro,
        inlier_rms_mm=best_rms,
        inlier_p95_mm=best_p95,
        inlier_fraction=best_frac,
        second_best_basin_rms_mm=second_rms,
        ambiguity_ratio=ambiguity_ratio,
        det_rotation=det_r,
        orthogonality_error=ortho_err,
        n_starts_evaluated=n_starts_evaluated,
        n_distinct_basins=len(distinct_fine),
        fine_iterations=best_iters,
        reasons=("consensus_estimated_requires_doctor_confirmation",),
        frame="CBCT_LPS",
        review_status=REVIEW_STATUS_DRAFT_AUTO,
        requires_doctor_confirmation=True,
        approval_implied=False,
    )
