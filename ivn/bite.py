"""F07 — Bite-scan upper-lower jaw rigid SE(3) alignment in CBCT_LPS (mm).

Pure ``numpy`` + ``scipy`` implementation (WP A3-05) compatible with Python 3.9+
and NumPy 1.26+ (3D Slicer >= 5.8 on Windows x64 and macOS ARM64).

Core geometric, frame-algebra, and clinical-safety invariants:
1. **Canonical Coordinate Frame (``CBCT_LPS``, mm):**
   - All output transforms and geometric metrics are strictly in ``CBCT_LPS``
     (``+X = Left``, ``+Y = Posterior``, ``+Z = Superior``, units ``mm``).
   - LPS <-> RAS conversions belong exclusively in ``ivn.frames``; NEVER negate
     coordinates (``* -1``) or embed ``diag(-1, -1, 1, 1)`` outside ``ivn.frames``.
   - Every returned 4x4 transform satisfies ``ivn.frames.assert_rigid``
     (proper orthogonal rotation ``det(R) = +1``, ``||R^T R - I|| <= tol``,
     bottom row ``[0, 0, 0, 1]``).

2. **Exact Frame Algebra:**
   - Upper arch input ``(upper_vertices, upper_faces)``:
     - When ``T_upper_to_cbct is None``, ``upper_vertices`` are already in
       ``CBCT_LPS`` (equivalent to ``I_4``).
     - When ``T_upper_to_cbct`` is supplied, it maps ``IOS_UPPER -> CBCT_LPS``
       (e.g. from ``ivn.reg.register_ios_to_cbct``) and MUST pass
       ``ivn.frames.assert_rigid`` (else raise ``BiteError``).
   - Lower arch input ``(lower_vertices, lower_faces)`` starts in ``IOS_LOWER``;
     ``T_lower_to_cbct`` maps ``IOS_LOWER -> CBCT_LPS``.
   - Buccal bite scan input ``(bite_vertices, bite_faces)`` starts in ``IOS_BITE``;
     ``T_bite_to_cbct`` maps ``IOS_BITE -> CBCT_LPS``.
   - Optional buccal anchor pairs ``bite_anchors_upper`` / ``bite_anchors_lower``
     use order ``(pts_bite_ios, pts_arch_in_arch_input_frame)`` and initialize
     SE(3) via Kabsch before local point-to-plane / point-to-triangle ICP.
   - Anchor-free mode solves globally via deterministic SE(3)-invariant
     farthest-point-sampled oriented Point-Pair Features (PPF) voting followed by
     multi-stage IRLS point-to-plane and exact point-to-triangle ICP.

3. **Zero Hardcoded Clinical Thresholds (``THAM_SO_MO``):**
   All acceptance tolerances, unit bounds, overlap cutoffs, scale bounds, and
   interpenetration limits MUST be supplied explicitly in :class:`BiteConfig`
   (NO default values in code).

4. **Fail-Closed Validation & Safety Gates:**
   - Reuses ``ivn.mesh_qc.check_mesh`` and ``ivn.mesh_qc.check_units`` for mesh
     and unit QC, ``ivn.reg`` primitives for Kabsch / point-to-plane / IRLS /
     scale / chirality analysis, and ``ivn.crown.signed_distance_mesh_to_mesh``
     for exact occlusal clearance & interpenetration on closed watertight arches
     (with an opposing-normal surface fallback for open IOS shells).
   - ``review_status`` is strictly ``"draft_ai"`` (never ``"approved"``) and
     ``frame`` is strictly ``"CBCT_LPS"``.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, fields
import math
from typing import Any

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ivn.crown import CrownError, _MeshQueryAccel, signed_distance_mesh_to_mesh
from ivn.frames import FrameError, apply as apply_transform, assert_rigid
from ivn.mesh_qc import MeshError, check_mesh, check_units
from ivn.reg import (
    RegistrationError,
    _UnobservableStep,
    _analyze_landmarks,
    _compute_irls_weights,
    _compute_vertex_normals,
    _estimate_surface_scale,
    _kabsch_se3,
    _landmark_spread_ratio,
    _orthonormalize_se3,
    _point_to_plane_step,
    _try_finite_float,
)


# ---------------------------------------------------------------------------
# Internal numerical / algorithmic parameters (NOT clinical thresholds;
# underscore-prefixed per zero-public-numeric-constants contract).
# ---------------------------------------------------------------------------
_DET_TOL = 1e-4
_MIN_NORMAL_AGREEMENT = 0.5  # cos(60 deg)
_MIN_ANCHOR_SPREAD_RATIO = 1e-3
_PRE_ICP_GROSS_SCALE_DEV = 0.35
_MIN_EVAL_INLIERS = 6
_MIN_LOWER_REMAINING_PTS = 25
_MIN_ARCH_OVERLAP_FOR_OCCLUSAL = 0.01
_MIN_SCALE_INLIERS = 30
_MIN_SCALE_SPREAD_RATIO = 0.05
_SURFACE_SCALE_TRUST_MAX_RMS_MM = 0.35
_SURFACE_SCALE_MIN_FULL_INLIER_FRAC = 0.85
_AFFINE_SUBSAMPLE_PTS = 360
_AFFINE_STRATIFIED_POOL_PTS = 480
_AFFINE_MAX_DIST_MM = 4.0
_AFFINE_MIN_COS = 0.40
_AFFINE_KD_ITERS = 8
_AFFINE_TRI_ITERS = 6
_AFFINE_MAX_COND = 200.0
_AFFINE_MAX_STEP_NORM = 0.25
_AFFINE_MIN_DET = 0.10
_AFFINE_IMPROVEMENT_RATIO = 0.90
_AFFINE_MIN_RMS_DROP_MM = 0.01
_AFFINE_MIN_F_STAT = 6.0
_AFFINE_MIN_SIG_DROP_MM = 0.003
_SIM3_STAGES: tuple[tuple[float, float, int], ...] = (
    (15.0, 0.0, 8),
    (8.0, 0.2, 8),
    (4.0, 0.4, 8),
    (2.0, 0.5, 6),
)
_SIM3_SEEDS: tuple[float, ...] = (1.0, 1.08, 0.92)

# Normal smoothing (for noisy high-density buccal patches during PPF & normal gating)
_SMOOTH_K_BITE = 16
_SMOOTH_K_ARCH = 10
_SMOOTH_SIGMA_MM = 1.2
_SMOOTH_MIN_DOT = 0.2

# PPF global voting parameters
_PPF_N_MODEL = 260
_PPF_N_SCENE = 180
_PPF_N_REF = 65
_PPF_D_STEP_MM = 2.0
_PPF_D_MIN_MM = 4.0
_PPF_D_MAX_MM = 48.0
_PPF_ANGLE_BINS = 12
_PPF_ALPHA_BINS = 30
_PPF_MAX_ABS_DOT1 = 0.985
_PPF_MIN_VOTE_SCORE = 4.0
_PPF_MIN_IMPROPER_VOTE_SCORE = 6.0
_PPF_TOP_PEAKS_PER_REF = 3
_PPF_IMPROPER_PEAKS_PER_REF = 2
_PPF_SCORE_CANDS = 180
_PPF_SCORE_PTS = 160
_PPF_SCORE_TAU_FINE_MM = 2.0
_PPF_SCORE_TAU_COARSE_MM = 4.5
_PPF_DEDUP_ROT_RAD = 0.20
_PPF_DEDUP_TRANS_MM = 3.5
_PPF_COARSE_BASIN_ROT_RAD = 0.08
_PPF_COARSE_BASIN_TRANS_MM = 1.0
_PPF_BASIN_DEDUP_ROT_RAD = 0.03
_PPF_BASIN_DEDUP_TRANS_MM = 0.30
_PPF_POOL_CANDS = 26
_PPF_MAX_COARSE_REFINE_CANDS = 14
_PPF_MAX_FINE_REFINE_CANDS = 3
_PPF_MAX_COMPETITIVE_FINE_CANDS = 6
_PPF_COARSE_COMPETITIVE_FRAC = 0.88
_PPF_FALLBACK_COARSE_CANDS = 10
_PPF_MAX_TRI_PROBES = 2
_PPF_MAX_COMPETITIVE_TRI_PROBES = 5
_PPF_FINE_COMPETITIVE_FRAC = 0.75
_PPF_AMBIG_MIN_TOP_SCORE_FRAC = 0.25
_PPF_FALLBACK_MIN_INLIER_FRAC = 0.32
_PPF_FALLBACK_MAX_RMS_MM = 0.35

# Pose ambiguity separation & competitiveness parameters (thresholds come from BiteConfig)
_AMBIG_MIN_SHIFT_FACTOR = 4.0
_AMBIG_MIN_SHIFT_MM = 3.0
_AMBIG_MIN_ROT_RAD = math.radians(20.0)
_AMBIG_MIN_INLIER_RATIO = 0.85
_AMBIG_MAX_RMS_GAP_FRAC = 0.70

# Local ICP refinement parameters
_ICP_DENSE_MAX_PTS = 20000
_ICP_COARSE_SUBSAMPLE_PTS = 240
_ICP_KD_SUBSAMPLE_PTS = 400
_ICP_KD_COARSE_STAGES: tuple[tuple[float, int], ...] = (
    (8.0, 6),
    (4.0, 8),
)
_ICP_KD_FINE_STAGES: tuple[tuple[float, int], ...] = (
    (2.0, 10),
    (1.0, 10),
)
_ICP_KD_STAGES: tuple[tuple[float, int], ...] = (
    (8.0, 6),
    (4.0, 8),
    (2.0, 10),
    (1.0, 10),
)
_ICP_ANCHOR_KD_STAGES: tuple[tuple[float, int], ...] = (
    (6.0, 15),
    (3.0, 15),
    (1.5, 15),
    (0.8, 12),
)
_ICP_KD_COARSE_SHIFT_TOL_MM = 5e-3
_ICP_KD_SHIFT_TOL_MM = 1e-3
_ICP_TRI_PROBE_MAX_D_MM = 1.2
_ICP_TRI_PROBE_ITERS = 7
_ICP_TRI_PROBE_TOL_MM = 5e-4
_ICP_TRI_POLISH_MAX_D_MM = 1.0
_ICP_TRI_POLISH_ITERS = 14
_ICP_TRI_POLISH_TOL_MM = 1e-5
_ICP_TRI_NEAR_MARGIN_MM = 2.5
_ICP_TRI_MIN_INLIERS = 8

# Chirality diagnostic (zero coordinate sign flips)
_CHIRALITY_TRIGGER_RMS_MM = 0.20
_CHIRALITY_TRIGGER_P95_MM = 0.40
_CHIRALITY_RATIO_THRESH = 0.60
_CHIRALITY_MAX_REFL_RMS_MM = 0.25
_CHIRALITY_SCORE_CANDS = 120
_CHIRALITY_MAX_REFINE = 4
_CHIRALITY_TRI_ITERS = 12

# Open-shell opposing-normal fallback parameters
_OPEN_SHELL_OPPOSING_DOT = -0.25
_OPEN_SHELL_PEN_EPS_MM = 1e-6


class BiteError(Exception):
    """Raised fail-closed when bite-alignment inputs, meshes, transforms, or config are invalid."""


@dataclass(frozen=True)
class BiteConfig:
    """Mandatory quality-gate and unit-QC thresholds for :func:`align_bite` (NO defaults).

    Every attribute is a ``THAM_SO_MO`` clinical/operational threshold that MUST
    be explicitly provided by the caller or clinician-approved configuration.

    Attributes:
        max_upper_residual_mm: Maximum allowed RMS residual (mm) between the
            upper arch and aligned bite scan across overlapping inliers (``>= 0``).
        max_lower_residual_mm: Maximum allowed RMS residual (mm) between the
            aligned lower arch and aligned bite scan across overlapping inliers (``>= 0``).
        max_upper_p95_residual_mm: Maximum allowed 95th-percentile residual (mm)
            on the upper arch overlap region (``>= 0``).
        max_lower_p95_residual_mm: Maximum allowed 95th-percentile residual (mm)
            on the lower arch overlap region (``>= 0``).
        min_overlap_ratio_upper: Minimum required fraction ``(0, 1]`` of the
            upper arch surface covered by the aligned bite scan within
            ``inlier_distance_mm``.
        min_overlap_ratio_lower: Minimum required fraction ``(0, 1]`` of the
            lower arch surface covered by the aligned bite scan within
            ``inlier_distance_mm``.
        inlier_distance_mm: Distance threshold (mm, ``> 0``) defining surface
            correspondence overlap between bite scan and each dental arch.
        max_scale_deviation: Maximum allowed symmetric isotropic scale deviation
            ``max(s, 1 / s) - 1.0`` from ``1.0`` (``>= 0``) for both upper-to-bite
            and lower-to-bite surface checks.
        max_interpenetration_mm: Maximum allowed upper-lower occlusal
            interpenetration depth (mm, ``>= 0``) after alignment in ``CBCT_LPS``.
        min_unit_extent_mm: Minimum valid bounding-box max extent (mm, ``> 0``)
            passed to ``ivn.mesh_qc.check_units`` for all input meshes.
        max_unit_extent_mm: Maximum valid bounding-box max extent (mm,
            ``> min_unit_extent_mm``) passed to ``ivn.mesh_qc.check_units``.
    """

    max_upper_residual_mm: float
    max_lower_residual_mm: float
    max_upper_p95_residual_mm: float
    max_lower_p95_residual_mm: float
    min_overlap_ratio_upper: float
    min_overlap_ratio_lower: float
    inlier_distance_mm: float
    max_scale_deviation: float
    max_interpenetration_mm: float
    min_unit_extent_mm: float
    max_unit_extent_mm: float


@dataclass(frozen=True)
class BiteAlignmentResult:
    """Output of rigid upper-lower bite alignment in ``CBCT_LPS`` (mm).

    Attributes:
        T_lower_to_cbct: Verified 4x4 rigid SE(3) matrix (``det == +1``) mapping
            ``IOS_LOWER`` points to ``CBCT_LPS`` (mm).
        T_bite_to_cbct: Verified 4x4 rigid SE(3) matrix (``det == +1``) mapping
            ``IOS_BITE`` points to ``CBCT_LPS`` (mm).
        upper_residual_mm: RMS point-to-surface residual (mm) measured from
            aligned bite inliers (points within ``config.inlier_distance_mm``
            and agreeing outward normal) to the upper arch surface in ``CBCT_LPS``,
            or ``None``.
        lower_residual_mm: RMS point-to-surface residual (mm) measured from
            aligned bite inliers (points within ``config.inlier_distance_mm``
            and agreeing outward normal) to the aligned lower arch surface in
            ``CBCT_LPS``, or ``None``.
        upper_p95_residual_mm: 95th-percentile point-to-surface residual (mm) from
            aligned bite inliers to the upper arch surface, or ``None``.
        lower_p95_residual_mm: 95th-percentile point-to-surface residual (mm) from
            aligned bite inliers to the aligned lower arch surface, or ``None``.
        upper_overlap_ratio: Fraction ``[0, 1]`` of the upper arch surface
            covered by the aligned bite scan within ``config.inlier_distance_mm``
            (with agreeing outward normal), or ``None``.
        lower_overlap_ratio: Fraction ``[0, 1]`` of the lower arch surface
            covered by the aligned bite scan within ``config.inlier_distance_mm``
            (with agreeing outward normal), or ``None``.
        estimated_scale_upper: Estimated isotropic scale ratio ``d_upper / d_bite_upper``,
            or ``None``.
        estimated_scale_lower: Estimated isotropic scale ratio ``d_lower / d_bite_lower``,
            or ``None``.
        det_rotation_lower: Unconstrained orthogonal determinant from lower
            alignment correspondence check (expected ``+1.0``; negative on reflection).
        det_rotation_bite: Unconstrained orthogonal determinant from bite-to-upper
            correspondence check (expected ``+1.0``; negative on reflection).
        interpenetration_mm: Maximum occlusal interpenetration depth (mm, ``>= 0``)
            between aligned upper and lower arches in ``CBCT_LPS``, or ``None``.
        occlusal_clearance_mm: Minimum signed occlusal distance (mm) between
            aligned upper and lower arches (``> 0`` gap, ``0`` contact,
            ``< 0`` penetration), or ``None``.
        passed: ``True`` iff ALL alignment quality, scale, chirality, overlap,
            and occlusal sanity gates passed; ``False`` otherwise (fail closed).
        reasons: Structured tuple of machine-readable failure gate identifiers
            (empty ``()`` iff ``passed is True``).
        provenance: Deterministic metadata dictionary (algorithm name/version,
            vertex/face counts, input frame mode, never containing PHI).
        review_status: Governance state — MUST be ``"draft_ai"`` (never ``"approved"``).
        frame: Output canonical coordinate frame — MUST be ``"CBCT_LPS"``.
    """

    T_lower_to_cbct: np.ndarray
    T_bite_to_cbct: np.ndarray
    upper_residual_mm: float | None
    lower_residual_mm: float | None
    upper_p95_residual_mm: float | None
    lower_p95_residual_mm: float | None
    upper_overlap_ratio: float | None
    lower_overlap_ratio: float | None
    estimated_scale_upper: float | None
    estimated_scale_lower: float | None
    det_rotation_lower: float
    det_rotation_bite: float
    interpenetration_mm: float | None
    occlusal_clearance_mm: float | None
    passed: bool
    reasons: tuple[str, ...]
    provenance: dict[str, Any]
    review_status: str = "draft_ai"
    frame: str = "CBCT_LPS"


# ---------------------------------------------------------------------------
# Strict fail-closed validation helpers
# ---------------------------------------------------------------------------


def _is_bool_like(value: object) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return True
    if isinstance(value, np.ndarray):
        if value.dtype == bool:
            return True
        if value.ndim == 0 and isinstance(value.item(), (bool, np.bool_)):
            return True
    return False


def _require_finite_float(value: object, name: str) -> float:
    if _is_bool_like(value):
        raise BiteError(f"{name} must be a finite real number (not bool), got {value!r}")
    if isinstance(value, np.ndarray):
        if value.ndim != 0:
            raise BiteError(f"{name} must be a scalar float, got ndarray of shape {value.shape}")
        value = value.item()
        if _is_bool_like(value):
            raise BiteError(f"{name} must be a finite real number (not bool), got {value!r}")
    if not isinstance(value, (int, float, np.integer, np.floating)):
        raise BiteError(f"{name} must be a finite real number, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise BiteError(f"{name} must be finite, got {value!r}")
    return out


def _validate_config(config: BiteConfig) -> None:
    if not isinstance(config, BiteConfig):
        raise BiteError(f"config must be a BiteConfig instance, got {type(config).__name__}")

    max_u_res = _require_finite_float(config.max_upper_residual_mm, "config.max_upper_residual_mm")
    max_l_res = _require_finite_float(config.max_lower_residual_mm, "config.max_lower_residual_mm")
    max_u_p95 = _require_finite_float(config.max_upper_p95_residual_mm, "config.max_upper_p95_residual_mm")
    max_l_p95 = _require_finite_float(config.max_lower_p95_residual_mm, "config.max_lower_p95_residual_mm")
    min_ov_u = _require_finite_float(config.min_overlap_ratio_upper, "config.min_overlap_ratio_upper")
    min_ov_l = _require_finite_float(config.min_overlap_ratio_lower, "config.min_overlap_ratio_lower")
    inlier_d = _require_finite_float(config.inlier_distance_mm, "config.inlier_distance_mm")
    max_scale = _require_finite_float(config.max_scale_deviation, "config.max_scale_deviation")
    max_pen = _require_finite_float(config.max_interpenetration_mm, "config.max_interpenetration_mm")
    min_unit = _require_finite_float(config.min_unit_extent_mm, "config.min_unit_extent_mm")
    max_unit = _require_finite_float(config.max_unit_extent_mm, "config.max_unit_extent_mm")

    if max_u_res < 0.0:
        raise BiteError(f"config.max_upper_residual_mm must be >= 0, got {max_u_res}")
    if max_l_res < 0.0:
        raise BiteError(f"config.max_lower_residual_mm must be >= 0, got {max_l_res}")
    if max_u_p95 < 0.0:
        raise BiteError(f"config.max_upper_p95_residual_mm must be >= 0, got {max_u_p95}")
    if max_l_p95 < 0.0:
        raise BiteError(f"config.max_lower_p95_residual_mm must be >= 0, got {max_l_p95}")
    if not (0.0 < min_ov_u <= 1.0):
        raise BiteError(f"config.min_overlap_ratio_upper must be in (0, 1], got {min_ov_u}")
    if not (0.0 < min_ov_l <= 1.0):
        raise BiteError(f"config.min_overlap_ratio_lower must be in (0, 1], got {min_ov_l}")
    if inlier_d <= 0.0:
        raise BiteError(f"config.inlier_distance_mm must be > 0, got {inlier_d}")
    if max_scale < 0.0:
        raise BiteError(f"config.max_scale_deviation must be >= 0, got {max_scale}")
    if max_pen < 0.0:
        raise BiteError(f"config.max_interpenetration_mm must be >= 0, got {max_pen}")
    if min_unit <= 0.0:
        raise BiteError(f"config.min_unit_extent_mm must be > 0, got {min_unit}")
    if not (max_unit > min_unit):
        raise BiteError(
            f"config.max_unit_extent_mm ({max_unit}) must be strictly greater than "
            f"config.min_unit_extent_mm ({min_unit})"
        )


def _reject_nested_bool(obj: object, name: str) -> None:
    """Reject bool scalars, bool arrays, object arrays with bools, or nested lists containing bools."""
    if _is_bool_like(obj):
        raise BiteError(f"{name} must not contain bool values")
    if isinstance(obj, np.ndarray):
        if obj.dtype == bool:
            raise BiteError(f"{name} must not have bool dtype")
        if obj.dtype == object:
            for item in obj.ravel().tolist():
                _reject_nested_bool(item, name)
        return
    if isinstance(obj, (list, tuple)):
        for item in obj:
            _reject_nested_bool(item, name)


def _validate_upper_transform(T_upper_to_cbct: np.ndarray | None) -> tuple[np.ndarray, str]:
    if T_upper_to_cbct is None:
        return np.eye(4, dtype=np.float64), "cbct_lps"

    _reject_nested_bool(T_upper_to_cbct, "T_upper_to_cbct")
    raw = np.asarray(T_upper_to_cbct)
    if raw.dtype == bool:
        raise BiteError("T_upper_to_cbct must not have bool dtype")
    try:
        mat = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise BiteError(f"T_upper_to_cbct could not be converted to float64: {exc}") from exc
    if mat.shape != (4, 4) or not np.all(np.isfinite(mat)):
        raise BiteError(f"T_upper_to_cbct must be a finite 4x4 matrix, got shape={mat.shape}")
    try:
        assert_rigid(mat, tol=1e-6, name="T_upper_to_cbct")
    except (FrameError, TypeError, ValueError) as exc:
        raise BiteError(f"T_upper_to_cbct failed rigid SE(3) validation: {exc}") from exc
    return np.ascontiguousarray(mat, dtype=np.float64), "ios_upper"


def _validate_input_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    role: str,
    config: BiteConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if vertices is None or faces is None:
        raise BiteError(f"{role} mesh vertices and faces must not be None")
    _reject_nested_bool(vertices, f"{role}_vertices")
    _reject_nested_bool(faces, f"{role}_faces")
    try:
        qc = check_mesh(vertices, faces)
    except (MeshError, TypeError, ValueError) as exc:
        raise BiteError(f"{role} mesh failed QC validation: {exc}") from exc
    if not qc["ok"]:
        raise BiteError(
            f"{role} mesh failed QC: degenerate_faces={qc['degenerate_faces']}, "
            f"non_manifold_edges={qc['non_manifold_edges']}"
        )

    v = np.ascontiguousarray(vertices, dtype=np.float64)
    f = np.ascontiguousarray(faces, dtype=np.int64)

    try:
        unit = check_units(
            v,
            min_extent_mm=float(config.min_unit_extent_mm),
            max_extent_mm=float(config.max_unit_extent_mm),
        )
    except (MeshError, TypeError, ValueError) as exc:
        raise BiteError(
            f"{role} mesh failed unit check [{config.min_unit_extent_mm}, {config.max_unit_extent_mm}] mm: {exc}"
        ) from exc
    if unit != "mm":
        raise BiteError(f"{role} mesh expected units 'mm', got {unit!r}")

    normals = _compute_vertex_normals(v, f)
    valid_n = np.linalg.norm(normals, axis=1) > 1e-9
    if int(np.sum(valid_n)) < 3:
        raise BiteError(f"{role} mesh has fewer than 3 vertices with valid surface normals")
    return v, f, normals


def _validate_anchor_points(arr: object, name: str) -> np.ndarray:
    if arr is None or isinstance(arr, (str, bytes, dict)):
        raise BiteError(f"{name} must be a finite (K, 3) float array with K >= 3, got {type(arr).__name__}")
    _reject_nested_bool(arr, name)
    raw = np.asarray(arr)
    if raw.dtype == bool:
        raise BiteError(f"{name} must not have bool dtype")
    try:
        pts = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise BiteError(f"{name} could not be converted to float64: {exc}") from exc
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise BiteError(f"{name} must have shape (K, 3), got {pts.shape}")
    if len(pts) < 3:
        raise BiteError(f"{name} requires at least 3 points, got {len(pts)}")
    if not np.all(np.isfinite(pts)):
        raise BiteError(f"{name} contains NaN or Inf coordinates")
    if _landmark_spread_ratio(pts) < _MIN_ANCHOR_SPREAD_RATIO:
        raise BiteError(f"{name} points are degenerate / collinear (spread ratio < {_MIN_ANCHOR_SPREAD_RATIO})")
    return np.ascontiguousarray(pts, dtype=np.float64)


def _validate_anchor_pair(
    anchors: tuple[np.ndarray, np.ndarray] | None,
    name: str,
) -> tuple[np.ndarray, np.ndarray] | None:
    if anchors is None:
        return None
    if not isinstance(anchors, tuple) or len(anchors) != 2:
        raise BiteError(f"{name} must be a 2-tuple (pts_bite_ios, pts_arch_input), got {type(anchors).__name__}")
    pts_bite = _validate_anchor_points(anchors[0], f"{name}[0]")
    pts_arch = _validate_anchor_points(anchors[1], f"{name}[1]")
    if pts_bite.shape != pts_arch.shape:
        raise BiteError(
            f"{name} anchor pair shapes must match: bite={pts_bite.shape} vs arch={pts_arch.shape}"
        )
    return pts_bite, pts_arch


def _invert_rigid(mat: np.ndarray) -> np.ndarray:
    """Exact inverse of a verified 4x4 SE(3) rigid matrix."""
    inv = np.eye(4, dtype=np.float64)
    r_t = mat[:3, :3].T
    inv[:3, :3] = r_t
    inv[:3, 3] = -r_t @ mat[:3, 3]
    return inv


def _fast_project_se3(mat: np.ndarray) -> np.ndarray:
    """Fast polar projection onto SO(3) for intermediate ICP iterations (final output calls assert_rigid)."""
    u_m, _, vt_m = np.linalg.svd(mat[:3, :3])
    r_m = u_m @ vt_m
    if float(np.linalg.det(r_m)) < 0.0:
        u_m[:, 2] = -u_m[:, 2]
        r_m = u_m @ vt_m
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = r_m
    out[:3, 3] = mat[:3, 3]
    return out


def _safe_orthonormalize_se3(mat: np.ndarray, *, name: str) -> np.ndarray:
    try:
        return _orthonormalize_se3(mat, name=name)
    except (RegistrationError, FrameError, ValueError) as exc:
        raise BiteError(f"Failed to orthonormalize SE(3) transform {name}: {exc}") from exc


# ---------------------------------------------------------------------------
# Deterministic SE(3)-invariant sampling, normal smoothing, and PPF voting
# ---------------------------------------------------------------------------


def _fps_indices(pts: np.ndarray, k: int) -> np.ndarray:
    """Canonical SE(3)-invariant farthest point sampling with geometric tie-breaking."""
    n = len(pts)
    if k <= 0 or n == 0:
        return np.empty((0,), dtype=np.int64)
    centroid = np.mean(pts, axis=0)
    d0 = np.sum((pts - centroid[None, :]) ** 2, axis=1)
    if k >= n:
        # Canonical descending-radius order so full selection is also vertex-order invariant
        return np.argsort(-d0, kind="stable").astype(np.int64)

    first = int(np.argmax(d0))
    max_d0 = float(d0[first])
    tol0 = 1e-12 * max(max_d0, 1.0)
    d0_check = d0.copy()
    d0_check[first] = -1.0
    if float(np.max(d0_check)) >= max_d0 - tol0:
        ties = np.flatnonzero(d0 >= max_d0 - tol0)
        best_sc = -1.0
        for t in ties:
            sc = float(np.mean(np.linalg.norm(pts - pts[int(t) : int(t) + 1], axis=1)))
            if sc > best_sc:
                best_sc = sc
                first = int(t)

    sel = np.empty(k, dtype=np.int64)
    sel[0] = first
    min_d2 = np.sum((pts - pts[first : first + 1]) ** 2, axis=1)
    for i in range(1, k):
        nxt = int(np.argmax(min_d2))
        max_m = float(min_d2[nxt])
        tol_m = 1e-12 * max(max_m, 1.0)
        min_d2[nxt] = -1.0
        if float(np.max(min_d2)) >= max_m - tol_m:
            min_d2[nxt] = max_m
            ties = np.flatnonzero(min_d2 >= max_m - tol_m)
            sub_d0 = d0[ties]
            sel_pts = pts[sel[:i]]
            sub_sel_d = np.mean(np.linalg.norm(pts[ties, None, :] - sel_pts[None, :, :], axis=2), axis=1)
            ord_t = np.lexsort((-sub_sel_d, -sub_d0))
            nxt = int(ties[int(ord_t[0])])
        else:
            min_d2[nxt] = max_m
        sel[i] = nxt
        d2 = np.sum((pts - pts[nxt : nxt + 1]) ** 2, axis=1)
        np.minimum(min_d2, d2, out=min_d2)
    return sel


def _smooth_normals(
    pts: np.ndarray,
    raw_normals: np.ndarray,
    *,
    k: int,
    sigma_mm: float = _SMOOTH_SIGMA_MM,
) -> np.ndarray:
    """Gaussian neighborhood outward normal smoothing to stabilize PPF under scan noise."""
    n = len(pts)
    if n <= 3:
        return raw_normals.copy()
    k_eff = min(int(k), n)
    if k_eff <= 1:
        return raw_normals.copy()
    tree = cKDTree(pts)
    dists, idxs = tree.query(pts, k=k_eff)
    nbr_n = raw_normals[idxs]  # (N, k_eff, 3)
    dots = np.einsum("ij,ikj->ik", raw_normals, nbr_n)
    weights = np.exp(-0.5 * (dists / sigma_mm) ** 2) * (dots > _SMOOTH_MIN_DOT)
    sm = np.einsum("ik,ikj->ij", weights, nbr_n)
    norms = np.linalg.norm(sm, axis=1, keepdims=True)
    ok = norms[:, 0] > 1e-12
    out = raw_normals.copy()
    out[ok] = sm[ok] / norms[ok]
    return out


def _dense_surface_samples(
    vertices: np.ndarray,
    faces: np.ndarray,
    vertex_normals: np.ndarray,
    accel: _MeshQueryAccel,
) -> tuple[np.ndarray, np.ndarray]:
    """Build unique, face/vertex-order-invariant on-surface oriented samples for KD-tree ICP.

    Shared mesh edges are deduplicated with area-weighted averaged incident triangle normals
    so ``cKDTree.query(..., k=1)`` never suffers normal-tie ambiguity across platforms or
    face/vertex permutations.
    """
    n_v = len(vertices)
    if n_v > _ICP_DENSE_MAX_PTS:
        centroid = np.mean(vertices, axis=0)
        d0 = np.sum((vertices - centroid[None, :]) ** 2, axis=1)
        order = np.argsort(d0, kind="stable")
        pick = order[np.linspace(0, n_v - 1, _ICP_DENSE_MAX_PTS, dtype=np.int64)]
        return vertices[pick], vertex_normals[pick]

    n_f = len(faces)
    if n_f == 0:
        return vertices, vertex_normals

    e01 = faces[:, [0, 1]]
    e12 = faces[:, [1, 2]]
    e20 = faces[:, [2, 0]]
    all_e = np.sort(np.concatenate((e01, e12, e20), axis=0), axis=1)
    tri_ids = np.tile(np.arange(n_f, dtype=np.int64), 3)
    if n_v < (1 << 32):
        ekeys = (all_e[:, 0].astype(np.uint64) << np.uint64(32)) | all_e[:, 1].astype(np.uint64)
        _, uniq_first, inv = np.unique(ekeys, return_index=True, return_inverse=True)
        uniq_e = all_e[uniq_first]
    else:
        uniq_e, uniq_first, inv = np.unique(all_e, axis=0, return_index=True, return_inverse=True)

    n_edges = len(uniq_e)
    if n_v + n_f + n_edges <= _ICP_DENSE_MAX_PTS:
        edge_mid = 0.5 * (vertices[uniq_e[:, 0]] + vertices[uniq_e[:, 1]])
        face_an = accel.unit_normals * accel.areas[:, None]
        edge_n = np.zeros((n_edges, 3), dtype=np.float64)
        np.add.at(edge_n, inv, face_an[tri_ids])
        en_norm = np.linalg.norm(edge_n, axis=1, keepdims=True)
        ok = en_norm[:, 0] > 1e-12
        edge_n[ok] /= en_norm[ok]
        if not np.all(ok):
            edge_n[~ok] = accel.unit_normals[tri_ids[uniq_first[~ok]]]
        pts = np.vstack((vertices, accel.centroids, edge_mid))
        nrms = np.vstack((vertex_normals, accel.unit_normals, edge_n))
        return pts, nrms

    if n_v + n_f <= _ICP_DENSE_MAX_PTS:
        return (
            np.vstack((vertices, accel.centroids)),
            np.vstack((vertex_normals, accel.unit_normals)),
        )

    return vertices, vertex_normals


def _align_normals_to_x(normals: np.ndarray) -> np.ndarray:
    """Closed-form proper SO(3) rotations (det=+1) mapping each unit normal onto ``(1, 0, 0)``."""
    n = len(normals)
    nx = normals[:, 0]
    ny = normals[:, 1]
    nz = normals[:, 2]
    rot = np.zeros((n, 3, 3), dtype=np.float64)

    reg = (1.0 + nx) > 1e-12
    k = np.zeros(n, dtype=np.float64)
    k[reg] = 1.0 / (1.0 + nx[reg])

    rot[reg, 0, 0] = nx[reg]
    rot[reg, 0, 1] = ny[reg]
    rot[reg, 0, 2] = nz[reg]
    rot[reg, 1, 0] = -ny[reg]
    rot[reg, 1, 1] = 1.0 - k[reg] * ny[reg] * ny[reg]
    rot[reg, 1, 2] = -k[reg] * ny[reg] * nz[reg]
    rot[reg, 2, 0] = -nz[reg]
    rot[reg, 2, 1] = -k[reg] * ny[reg] * nz[reg]
    rot[reg, 2, 2] = 1.0 - k[reg] * nz[reg] * nz[reg]

    # Anti-parallel case n ≈ (-1, 0, 0): 180-deg proper rotation around Z (det == +1)
    anti = ~reg
    if np.any(anti):
        rot[anti, 0, 0] = -1.0
        rot[anti, 1, 1] = -1.0
        rot[anti, 2, 2] = 1.0
    return rot


def _ppf_propose_candidates(
    scene_pts: np.ndarray,
    scene_normals: np.ndarray,
    model_pts: np.ndarray,
    model_normals: np.ndarray,
    *,
    bin_offset: float = 0.0,
    collect_improper: bool = False,
) -> tuple[list[tuple[float, np.ndarray]], list[tuple[float, np.ndarray, np.ndarray]]]:
    """Global deterministic oriented PPF voting in pure NumPy.

    Uses canonical SE(3)-invariant FPS subsampling, circular non-maximum suppression
    along the rotation angle ``alpha``, and stable deterministic tie-breaking (zero
    ``np.argpartition`` instability across BLAS/NumPy platforms).

    Returns:
        ``(proper_candidates, improper_diagnostics)`` where ``proper_candidates`` are
        verified SE(3) ``(vote_score, T_4x4)`` proposals (``det(R) == +1``) and
        ``improper_diagnostics`` are ``(vote_score, Q_3x3, t_3)`` unconstrained
        orthogonal SVD proposals (``det(Q) < 0``) reconstructed solely from PPF
        pair correspondences for chirality detection (zero coordinate sign flips).
    """
    m_idx = _fps_indices(model_pts, min(_PPF_N_MODEL, len(model_pts)))
    s_idx = _fps_indices(scene_pts, min(_PPF_N_SCENE, len(scene_pts)))
    mp, mn = model_pts[m_idx], model_normals[m_idx]
    sp, sn = scene_pts[s_idx], scene_normals[s_idx]

    n_m, n_s = len(mp), len(sp)
    if n_m < 6 or n_s < 6:
        return [], []

    a_bins = _PPF_ANGLE_BINS
    alpha_bins = _PPF_ALPHA_BINS
    a_step = math.pi / float(a_bins)
    alpha_step = (2.0 * math.pi) / float(alpha_bins)
    max_a_bin = a_bins if bin_offset > 0.0 else (a_bins - 1)
    a_stride = max_a_bin + 1

    rot_m = _align_normals_to_x(mn)
    rot_s = _align_normals_to_x(sn)

    ii, jj = np.nonzero(~np.eye(n_m, dtype=bool))
    diff = mp[jj] - mp[ii]
    dist = np.linalg.norm(diff, axis=1)
    mask = (dist >= _PPF_D_MIN_MM) & (dist <= _PPF_D_MAX_MM)
    ii, jj, diff, dist = ii[mask], jj[mask], diff[mask], dist[mask]
    if len(ii) == 0:
        return [], []

    d_hat = diff / dist[:, None]
    dot1 = np.clip(np.einsum("ij,ij->i", mn[ii], d_hat), -1.0, 1.0)
    m2 = np.abs(dot1) <= _PPF_MAX_ABS_DOT1
    ii, jj, diff, dist, d_hat, dot1 = ii[m2], jj[m2], diff[m2], dist[m2], d_hat[m2], dot1[m2]
    if len(ii) == 0:
        return [], []

    dot2 = np.clip(np.einsum("ij,ij->i", mn[jj], d_hat), -1.0, 1.0)
    dot3 = np.clip(np.einsum("ij,ij->i", mn[ii], mn[jj]), -1.0, 1.0)

    kd = np.floor(dist / _PPF_D_STEP_MM + bin_offset).astype(np.int64)
    ka1 = np.clip(np.floor(np.arccos(dot1) / a_step + bin_offset).astype(np.int64), 0, max_a_bin)
    ka2 = np.clip(np.floor(np.arccos(dot2) / a_step + bin_offset).astype(np.int64), 0, max_a_bin)
    ka3 = np.clip(np.floor(np.arccos(dot3) / a_step + bin_offset).astype(np.int64), 0, max_a_bin)
    keys = ((kd * a_stride + ka1) * a_stride + ka2) * a_stride + ka3

    q_m = np.einsum("nij,nj->ni", rot_m[ii], diff)
    gamma_m = np.arctan2(-q_m[:, 2], q_m[:, 1])

    order = np.argsort(keys, kind="stable")
    keys_s = keys[order]
    mi_s = ii[order]
    mj_s = jj[order]
    gm_s = gamma_m[order]
    ukeys, ustarts, ucounts = np.unique(keys_s, return_index=True, return_counts=True)

    ref_indices = _fps_indices(sp, min(_PPF_N_REF, n_s))
    proper_raw: list[tuple[float, float, int, int, int, np.ndarray]] = []
    improper_raw: list[tuple[float, float, int, int, int, np.ndarray, np.ndarray]] = []

    all_s = np.arange(n_s, dtype=np.int64)
    n_bins_total = n_m * alpha_bins

    for r_pos, r_val in enumerate(ref_indices):
        r = int(r_val)
        other = all_s[all_s != r]
        sdiff = sp[other] - sp[r]
        sdist = np.linalg.norm(sdiff, axis=1)
        sm = (sdist >= _PPF_D_MIN_MM) & (sdist <= _PPF_D_MAX_MM)
        if not np.any(sm):
            continue
        other, sdiff, sdist = other[sm], sdiff[sm], sdist[sm]
        sd_hat = sdiff / sdist[:, None]
        sdot1 = np.clip(sd_hat @ sn[r], -1.0, 1.0)
        sm2 = np.abs(sdot1) <= _PPF_MAX_ABS_DOT1
        if not np.any(sm2):
            continue
        other, sdiff, sdist, sd_hat, sdot1 = (
            other[sm2],
            sdiff[sm2],
            sdist[sm2],
            sd_hat[sm2],
            sdot1[sm2],
        )
        sdot2 = np.clip(np.einsum("ij,ij->i", sn[other], sd_hat), -1.0, 1.0)
        sdot3 = np.clip(sn[other] @ sn[r], -1.0, 1.0)

        skd = np.floor(sdist / _PPF_D_STEP_MM + bin_offset).astype(np.int64)
        ska1 = np.clip(np.floor(np.arccos(sdot1) / a_step + bin_offset).astype(np.int64), 0, max_a_bin)
        ska2 = np.clip(np.floor(np.arccos(sdot2) / a_step + bin_offset).astype(np.int64), 0, max_a_bin)
        ska3 = np.clip(np.floor(np.arccos(sdot3) / a_step + bin_offset).astype(np.int64), 0, max_a_bin)
        skeys = ((skd * a_stride + ska1) * a_stride + ska2) * a_stride + ska3

        qs = sdiff @ rot_s[r].T
        gamma_s = np.arctan2(-qs[:, 2], qs[:, 1])

        pos = np.searchsorted(ukeys, skeys)
        valid_pos = pos < len(ukeys)
        valid_pos[valid_pos] &= ukeys[pos[valid_pos]] == skeys[valid_pos]
        if not np.any(valid_pos):
            continue

        v_pos = pos[valid_pos]
        v_gs = gamma_s[valid_pos]
        v_other = other[valid_pos]
        starts = ustarts[v_pos]
        counts = ucounts[v_pos]
        total = int(np.sum(counts))
        if total == 0:
            continue

        rep_gs = np.repeat(v_gs, counts)
        rep_s_other = np.repeat(v_other, counts)
        offsets = np.arange(total, dtype=np.int64) - np.repeat(np.cumsum(counts) - counts, counts)
        flat_idx = np.repeat(starts, counts) + offsets
        m_hits = mi_s[flat_idx]
        m_other_hits = mj_s[flat_idx]
        gm_hits = gm_s[flat_idx]

        # 1. Proper SO(3) voting: alpha = (gamma_s - gamma_m) mod 2pi
        alpha = (rep_gs - gm_hits) % (2.0 * math.pi)
        ab = np.floor(alpha / alpha_step).astype(np.int64) % alpha_bins
        votes = np.bincount(m_hits * alpha_bins + ab, minlength=n_bins_total)
        v2d = votes.reshape(n_m, alpha_bins).astype(np.float64)
        v_sm = v2d + 0.5 * np.roll(v2d, 1, axis=1) + 0.5 * np.roll(v2d, -1, axis=1)
        is_peak = (
            (v_sm >= _PPF_MIN_VOTE_SCORE)
            & (v_sm >= np.roll(v_sm, 1, axis=1))
            & (v_sm >= np.roll(v_sm, -1, axis=1))
        )
        peak_flat = np.flatnonzero(is_peak.ravel())
        if len(peak_flat) > 0:
            flat_sm = v_sm.ravel()
            flat_raw = v2d.ravel()
            p_scores = flat_sm[peak_flat]
            p_raw = flat_raw[peak_flat]
            ord_p = np.lexsort((peak_flat, -p_raw, -p_scores))
            for fb_val in peak_flat[ord_p[:_PPF_TOP_PEAKS_PER_REF]]:
                fb = int(fb_val)
                vscore = float(flat_sm[fb])
                raw_v = float(flat_raw[fb])
                m_best = fb // alpha_bins
                ab_best = fb % alpha_bins
                ang = (float(ab_best) + 0.5) * alpha_step
                ca, sa = math.cos(ang), math.sin(ang)
                rx = np.array([[1.0, 0.0, 0.0], [0.0, ca, -sa], [0.0, sa, ca]], dtype=np.float64)
                r_mat = rot_m[m_best].T @ rx @ rot_s[r]
                t_vec = mp[m_best] - r_mat @ sp[r]
                t_mat = np.eye(4, dtype=np.float64)
                t_mat[:3, :3] = r_mat
                t_mat[:3, 3] = t_vec
                proper_raw.append(
                    (vscore, raw_v, r_pos, m_best, ab_best, _fast_project_se3(t_mat))
                )

        # 2. Improper O(3)\SO(3) diagnostic voting (only computed when chirality check needs it)
        if not collect_improper:
            continue
        beta = (rep_gs + gm_hits) % (2.0 * math.pi)
        bb = np.floor(beta / alpha_step).astype(np.int64) % alpha_bins
        ivotes = np.bincount(m_hits * alpha_bins + bb, minlength=n_bins_total)
        iv2d = ivotes.reshape(n_m, alpha_bins).astype(np.float64)
        iv_sm = iv2d + 0.5 * np.roll(iv2d, 1, axis=1) + 0.5 * np.roll(iv2d, -1, axis=1)
        is_ipeak = (
            (iv_sm >= _PPF_MIN_IMPROPER_VOTE_SCORE)
            & (iv_sm >= np.roll(iv_sm, 1, axis=1))
            & (iv_sm >= np.roll(iv_sm, -1, axis=1))
        )
        ipeak_flat = np.flatnonzero(is_ipeak.ravel())
        if len(ipeak_flat) > 0:
            iflat_sm = iv_sm.ravel()
            iflat_raw = iv2d.ravel()
            ip_scores = iflat_sm[ipeak_flat]
            ip_raw = iflat_raw[ipeak_flat]
            ord_ip = np.lexsort((ipeak_flat, -ip_raw, -ip_scores))
            for ib_val in ipeak_flat[ord_ip[:_PPF_IMPROPER_PEAKS_PER_REF]]:
                ibest = int(ib_val)
                iscore = float(iflat_sm[ibest])
                iraw = float(iflat_raw[ibest])
                im_best = ibest // alpha_bins
                ib_best = ibest % alpha_bins
                d_bin = np.abs(bb - ib_best)
                in_bin = (m_hits == im_best) & ((d_bin <= 1) | (d_bin >= alpha_bins - 1))
                if int(np.sum(in_bin)) >= 4:
                    src_pair = np.vstack((sp[r : r + 1], sp[rep_s_other[in_bin]]))
                    dst_pair = np.vstack((mp[im_best : im_best + 1], mp[m_other_hits[in_bin]]))
                    src_mean = np.mean(src_pair, axis=0)
                    dst_mean = np.mean(dst_pair, axis=0)
                    u_mat, _, vt_mat = np.linalg.svd((src_pair - src_mean).T @ (dst_pair - dst_mean))
                    q_orth = vt_mat.T @ u_mat.T
                    if float(np.linalg.det(q_orth)) < -0.99:
                        t_orth = dst_mean - q_orth @ src_mean
                        improper_raw.append((iscore, iraw, r_pos, im_best, ib_best, q_orth, t_orth))

    proper_raw.sort(key=lambda item: (-item[0], -item[1], item[2], item[3], item[4]))
    improper_raw.sort(key=lambda item: (-item[0], -item[1], item[2], item[3], item[4]))
    proper_cands = [(item[0], item[5]) for item in proper_raw]
    improper_cands = [(item[0], item[5], item[6]) for item in improper_raw]
    return proper_cands, improper_cands


# ---------------------------------------------------------------------------
# Local point-to-plane KD-tree ICP & exact point-to-triangle ICP (reusing ivn.reg)
# ---------------------------------------------------------------------------


def _centered_point_to_plane_step(
    p_in: np.ndarray,
    q_in: np.ndarray,
    n_in: np.ndarray,
    weights: np.ndarray,
    max_trans_mm: float,
) -> np.ndarray:
    """Translation-invariant wrapper around ivn.reg._point_to_plane_step for arbitrary world offsets."""
    origin = np.mean(p_in, axis=0)
    delta_c = _point_to_plane_step(
        p_in - origin[None, :],
        q_in - origin[None, :],
        n_in,
        weights,
        max_trans_mm=max_trans_mm,
    )
    r_d = delta_c[:3, :3]
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = r_d
    out[:3, 3] = (origin - r_d @ origin) + delta_c[:3, 3]
    return out


def _icp_kd_refine(
    src_pts: np.ndarray,
    src_normals: np.ndarray,
    dst_pts: np.ndarray,
    dst_normals: np.ndarray,
    tree: cKDTree,
    t_init: np.ndarray,
    *,
    stages: tuple[tuple[float, int], ...] = _ICP_KD_STAGES,
    shift_tol_mm: float = _ICP_KD_SHIFT_TOL_MM,
) -> np.ndarray:
    """Multi-stage IRLS point-to-plane ICP on dense surface points (reuses ivn.reg)."""
    t_cur = t_init.copy()
    for max_d, max_iters in stages:
        use_tukey = max_d <= 2.0
        for _ in range(max_iters):
            r_cur = t_cur[:3, :3]
            tr_cur = t_cur[:3, 3]
            p_cur = src_pts @ r_cur.T + tr_cur[None, :]
            n_cur = src_normals @ r_cur.T

            dists, idx = tree.query(p_cur, k=1)
            q_pts = dst_pts[idx]
            q_nrm = dst_normals[idx]
            cos_ang = np.einsum("ij,ij->i", n_cur, q_nrm)
            valid = (dists < max_d) & (cos_ang >= _MIN_NORMAL_AGREEMENT)
            if int(np.sum(valid)) < _ICP_TRI_MIN_INLIERS:
                break

            p_in = p_cur[valid]
            q_in = q_pts[valid]
            n_in = q_nrm[valid]
            r_plane = np.einsum("ij,ij->i", q_in - p_in, n_in)
            weights = _compute_irls_weights(r_plane, use_tukey=use_tukey)
            try:
                delta = _centered_point_to_plane_step(p_in, q_in, n_in, weights, max_trans_mm=2.0 * max_d)
            except _UnobservableStep:
                break
            t_next = _fast_project_se3(delta @ t_cur)

            p_next = src_pts @ t_next[:3, :3].T + t_next[:3, 3][None, :]
            max_shift = float(np.max(np.linalg.norm(p_next - p_cur, axis=1)))
            t_cur = t_next
            if max_shift < shift_tol_mm:
                break
    return _safe_orthonormalize_se3(t_cur, name="icp_kd")


def _surface_tangent_normals(
    p_cur: np.ndarray,
    q_pts: np.ndarray,
    dists: np.ndarray,
    tri_normals: np.ndarray,
) -> np.ndarray:
    """Continuous outward surface-distance normals eliminating flat-triangle edge limit cycles.

    At face-interior closest points, ``(q - p) / ||q - p||`` is exact parallel to
    ``tri_normals`` (preserving zero chordal bias and ``1e-14 mm`` clean convergence).
    At shared mesh edges/vertices, it equals the exact continuous gradient direction of
    ``dist(p, mesh)``, independent of face ordering and free of crease normal jumps.
    """
    n_eff = tri_normals.copy()
    far = dists >= 1e-6
    if np.any(far):
        v_dir = (q_pts[far] - p_cur[far]) / dists[far, None]
        proj = np.einsum("ij,ij->i", v_dir, tri_normals[far])
        use_grad = np.abs(proj) >= 0.30
        if np.any(use_grad):
            sgn = np.where(proj[use_grad] >= 0.0, 1.0, -1.0)
            far_idx = np.flatnonzero(far)[use_grad]
            n_eff[far_idx] = sgn[:, None] * v_dir[use_grad]
    return n_eff


def _icp_tri_refine(
    src_pts: np.ndarray,
    src_normals: np.ndarray,
    arch_accel: _MeshQueryAccel,
    t_init: np.ndarray,
    *,
    max_dist_mm: float,
    max_iters: int,
    shift_tol_mm: float,
) -> np.ndarray:
    """Monotone damped exact point-to-triangle IRLS ICP (zero chordal bias, zero limit cycles)."""
    t_cur = t_init.copy()
    r_cur = t_cur[:3, :3]
    tr_cur = t_cur[:3, 3]
    p_cur = src_pts @ r_cur.T + tr_cur[None, :]
    n_cur = src_normals @ r_cur.T
    dists, q_pts, tri_ids = arch_accel.closest_points_with_tri(p_cur)
    q_nrm = _surface_tangent_normals(p_cur, q_pts, dists, arch_accel.unit_normals[tri_ids])
    cos_ang = np.einsum("ij,ij->i", n_cur, q_nrm)
    max_d2 = max_dist_mm * max_dist_mm
    cur_loss = float(np.mean(np.where(cos_ang >= _MIN_NORMAL_AGREEMENT, np.minimum(dists * dists, max_d2), max_d2)))

    for _ in range(max_iters):
        valid = (dists < max_dist_mm) & (cos_ang >= _MIN_NORMAL_AGREEMENT)
        if int(np.sum(valid)) < _ICP_TRI_MIN_INLIERS:
            break

        p_in = p_cur[valid]
        q_in = q_pts[valid]
        n_in = q_nrm[valid]
        r_plane = np.einsum("ij,ij->i", q_in - p_in, n_in)
        weights = _compute_irls_weights(r_plane, use_tukey=True)
        origin = np.mean(p_in, axis=0)
        try:
            delta_c = _point_to_plane_step(
                p_in - origin[None, :], q_in - origin[None, :], n_in,
                weights, max_trans_mm=2.0 * max_dist_mm,
            )
        except _UnobservableStep:
            break
        r_full = delta_c[:3, :3]
        rotvec_full = Rotation.from_matrix(r_full).as_rotvec()
        t_full = delta_c[:3, 3]

        # Monotone backtracking line search prevents noisy edge-flip oscillations
        accepted = False
        step_scale = 1.0
        for _bt in range(2):
            if step_scale == 1.0:
                r_d = r_full
                dt_c = t_full
            else:
                r_d = Rotation.from_rotvec(step_scale * rotvec_full).as_matrix()
                dt_c = step_scale * t_full
            delta = np.eye(4, dtype=np.float64)
            delta[:3, :3] = r_d
            delta[:3, 3] = (origin - r_d @ origin) + dt_c
            t_cand = _fast_project_se3(delta @ t_cur)

            p_cand = src_pts @ t_cand[:3, :3].T + t_cand[:3, 3][None, :]
            n_cand = src_normals @ t_cand[:3, :3].T
            d_cand, q_cand, tid_cand = arch_accel.closest_points_with_tri(p_cand)
            qn_cand = _surface_tangent_normals(p_cand, q_cand, d_cand, arch_accel.unit_normals[tid_cand])
            ca_cand = np.einsum("ij,ij->i", n_cand, qn_cand)
            cand_loss = float(
                np.mean(np.where(ca_cand >= _MIN_NORMAL_AGREEMENT, np.minimum(d_cand * d_cand, max_d2), max_d2))
            )
            if cand_loss <= cur_loss + 1e-12:
                max_shift = float(np.max(np.linalg.norm(p_cand - p_cur, axis=1)))
                loss_drop = cur_loss - cand_loss
                t_cur = t_cand
                p_cur = p_cand
                n_cur = n_cand
                dists = d_cand
                q_pts = q_cand
                q_nrm = qn_cand
                cos_ang = ca_cand
                cur_loss = cand_loss
                accepted = True
                if max_shift < shift_tol_mm or (
                    cur_loss > 1e-10 and loss_drop < 1e-7 * cur_loss and max_shift < 1e-4
                ):
                    return _safe_orthonormalize_se3(t_cur, name="icp_tri")
                break
            step_scale *= 0.5

        if not accepted:
            break
    return _safe_orthonormalize_se3(t_cur, name="icp_tri")


def _score_coarse_candidates(
    proper_cands: list[tuple[float, np.ndarray]],
    ep: np.ndarray,
    en: np.ndarray,
    arch_dense_normals: np.ndarray,
    arch_tree: cKDTree,
    *,
    max_cands: int = _PPF_SCORE_CANDS,
) -> list[tuple[float, int, np.ndarray]]:
    """Vectorized dual-scale coarse surface scoring so globally aligned PPF poses outrank 1-tooth shifts."""
    batch = proper_cands[:max_cands]
    if not batch:
        return []
    m_cands = len(batch)
    n_pts = len(ep)
    rots = np.stack([t_c[:3, :3] for _, t_c in batch], axis=0)  # (M, 3, 3)
    trans = np.stack([t_c[:3, 3] for _, t_c in batch], axis=0)  # (M, 3)
    all_pc = np.einsum("nj,mij->mni", ep, rots) + trans[:, None, :]
    all_nc = np.einsum("nj,mij->mni", en, rots)

    dists_flat, idx_flat = arch_tree.query(all_pc.reshape(-1, 3), k=1)
    dists = dists_flat.reshape(m_cands, n_pts)
    q_nrm = arch_dense_normals[idx_flat].reshape(m_cands, n_pts, 3)
    cos_ang = np.einsum("mni,mni->mn", all_nc, q_nrm)
    ang_ok = cos_ang >= _MIN_NORMAL_AGREEMENT

    tau_f = _PPF_SCORE_TAU_FINE_MM
    tau_c = _PPF_SCORE_TAU_COARSE_MM
    v_f = (dists < tau_f) & ang_ok
    v_c = (dists < tau_c) & ang_ok
    sc_f = np.sum(np.where(v_f, 1.0 - (dists / tau_f) ** 2, 0.0), axis=1)
    sc_c = np.sum(np.where(v_c, 1.0 - (dists / tau_c) ** 2, 0.0), axis=1)
    totals = 0.5 * sc_f + 0.5 * sc_c

    scored: list[tuple[float, int, np.ndarray]] = [
        (float(totals[cand_i]), cand_i, batch[cand_i][1]) for cand_i in range(m_cands)
    ]
    scored.sort(key=lambda item: (-item[0], item[1]))
    return scored


def _dedup_se3_poses(
    scored: list[tuple[float, int, np.ndarray]],
    bite_centroid: np.ndarray,
    *,
    max_cands: int,
    rot_rad: float,
    trans_mm: float,
    existing_poses: list[np.ndarray] | None = None,
    existing_centroids: list[np.ndarray] | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Deduplicate SE(3) poses using exact trace rotation threshold & bite-centroid shift."""
    chosen: list[np.ndarray] = []
    chosen_centroids: list[np.ndarray] = []
    ref_rots = [t_p[:3, :3] for t_p in existing_poses] if existing_poses is not None else []
    ref_centroids = list(existing_centroids) if existing_centroids is not None else []
    # For proper rotations R1, R2 in SO(3): tr(R1 R2^T) = 1 + 2 cos(theta)
    trace_thresh = 1.0 + 2.0 * math.cos(rot_rad)
    trans_thresh_sq = trans_mm * trans_mm
    for _, _, t_cand in scored:
        if len(chosen) >= max_cands:
            break
        r_cand = t_cand[:3, :3]
        c_cand = r_cand @ bite_centroid + t_cand[:3, 3]
        is_dup = False
        for r_prev, c_prev in zip(ref_rots, ref_centroids):
            dc = c_cand - c_prev
            if float(dc[0] * dc[0] + dc[1] * dc[1] + dc[2] * dc[2]) < trans_thresh_sq:
                tr_val = float(np.einsum("ij,ij->", r_cand, r_prev))
                if tr_val > trace_thresh:
                    is_dup = True
                    break
        if not is_dup:
            chosen.append(t_cand)
            chosen_centroids.append(c_cand)
            ref_rots.append(r_cand)
            ref_centroids.append(c_cand)
    return chosen, chosen_centroids


def _refine_and_probe_batch(
    cand_poses: list[np.ndarray],
    cp: np.ndarray,
    cnr: np.ndarray,
    ip: np.ndarray,
    inr: np.ndarray,
    bite_centroid: np.ndarray,
    arch_accel: _MeshQueryAccel,
    arch_dense_pts: np.ndarray,
    arch_dense_normals: np.ndarray,
    arch_tree: cKDTree,
    *,
    inlier_dist_mm: float,
) -> tuple[float, np.ndarray, float, float, list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Two-stage KD-ICP funnel (coarse capture -> deduplicated fine refine -> Tri-ICP probe)."""
    kd_tau = max(1.2, 1.5 * inlier_dist_mm)
    coarse_tau = max(2.5, 3.0 * inlier_dist_mm)

    # Stage A: fast wide-capture KD-ICP across all diverse candidates on coarse subsample
    coarse_refined: list[tuple[float, int, np.ndarray]] = []
    for idx_c, t_cand in enumerate(cand_poses):
        t_c = _icp_kd_refine(
            cp,
            cnr,
            arch_dense_pts,
            arch_dense_normals,
            arch_tree,
            t_cand,
            stages=_ICP_KD_COARSE_STAGES,
            shift_tol_mm=_ICP_KD_COARSE_SHIFT_TOL_MM,
        )
        pc = cp @ t_c[:3, :3].T + t_c[:3, 3][None, :]
        nc = cnr @ t_c[:3, :3].T
        dists, q_idx = arch_tree.query(pc, k=1)
        cos_ang = np.einsum("ij,ij->i", nc, arch_dense_normals[q_idx])
        valid = (dists < coarse_tau) & (cos_ang >= _MIN_NORMAL_AGREEMENT)
        score = float(np.sum(1.0 - (dists[valid] / coarse_tau) ** 2)) if np.any(valid) else 0.0
        coarse_refined.append((score, idx_c, t_c))
    coarse_refined.sort(key=lambda item: (-item[0], item[1]))

    # Deduplicate Stage-A basins before fine KD-ICP; expand up to _PPF_MAX_COMPETITIVE_FINE_CANDS
    # when multiple distinct basins tie closely (e.g. symmetric small buccal crops).
    top_coarse_sc = coarse_refined[0][0]
    if top_coarse_sc > 0.0:
        competitive_coarse = [
            item for item in coarse_refined if item[0] >= _PPF_COARSE_COMPETITIVE_FRAC * top_coarse_sc
        ]
        fine_seeds, fine_centroids = _dedup_se3_poses(
            competitive_coarse,
            bite_centroid,
            max_cands=_PPF_MAX_COMPETITIVE_FINE_CANDS,
            rot_rad=_PPF_COARSE_BASIN_ROT_RAD,
            trans_mm=_PPF_COARSE_BASIN_TRANS_MM,
        )
        if len(fine_seeds) < _PPF_MAX_FINE_REFINE_CANDS:
            extra_seeds, _ = _dedup_se3_poses(
                coarse_refined,
                bite_centroid,
                max_cands=_PPF_MAX_FINE_REFINE_CANDS - len(fine_seeds),
                rot_rad=_PPF_COARSE_BASIN_ROT_RAD,
                trans_mm=_PPF_COARSE_BASIN_TRANS_MM,
                existing_poses=fine_seeds,
                existing_centroids=fine_centroids,
            )
            fine_seeds.extend(extra_seeds)
    else:
        fine_seeds, _ = _dedup_se3_poses(
            coarse_refined,
            bite_centroid,
            max_cands=_PPF_MAX_FINE_REFINE_CANDS,
            rot_rad=_PPF_COARSE_BASIN_ROT_RAD,
            trans_mm=_PPF_COARSE_BASIN_TRANS_MM,
        )
    if not fine_seeds:
        fine_seeds = [coarse_refined[0][2]]

    # Stage B: fine IRLS Tukey KD-ICP on top distinct Stage-A basins
    refined: list[tuple[float, int, np.ndarray]] = []
    for idx_f, t_seed in enumerate(fine_seeds):
        t_ref = _icp_kd_refine(
            ip,
            inr,
            arch_dense_pts,
            arch_dense_normals,
            arch_tree,
            t_seed,
            stages=_ICP_KD_FINE_STAGES,
            shift_tol_mm=_ICP_KD_SHIFT_TOL_MM,
        )
        pc = ip @ t_ref[:3, :3].T + t_ref[:3, 3][None, :]
        nc = inr @ t_ref[:3, :3].T
        dists, q_idx = arch_tree.query(pc, k=1)
        cos_ang = np.einsum("ij,ij->i", nc, arch_dense_normals[q_idx])
        valid = (dists < kd_tau) & (cos_ang >= _MIN_NORMAL_AGREEMENT)
        score = float(np.sum(1.0 - (dists[valid] / kd_tau) ** 2)) if np.any(valid) else 0.0
        refined.append((score, idx_f, t_ref))
    refined.sort(key=lambda item: (-item[0], item[1]))

    # Deduplicate Stage-B converged basins before exact point-to-triangle probe;
    # only expand tri-probes beyond _PPF_MAX_TRI_PROBES when the top basin has
    # credible surface support (avoids wasting tri-probes on noisy/mismatched fits).
    top_kd_score = refined[0][0]
    expand_probes = top_kd_score >= _PPF_AMBIG_MIN_TOP_SCORE_FRAC * float(len(ip))
    fine_frac = _PPF_FINE_COMPETITIVE_FRAC if expand_probes else 0.85
    max_probes = (
        max(_PPF_MAX_TRI_PROBES, _PPF_MAX_COMPETITIVE_TRI_PROBES)
        if expand_probes
        else _PPF_MAX_TRI_PROBES
    )
    competitive_refined = (
        [item for item in refined if item[0] >= fine_frac * top_kd_score]
        if top_kd_score > 0.0
        else refined[:1]
    ) or refined[:1]
    distinct_basins, distinct_centroids = _dedup_se3_poses(
        competitive_refined,
        bite_centroid,
        max_cands=max_probes,
        rot_rad=_PPF_BASIN_DEDUP_ROT_RAD,
        trans_mm=_PPF_BASIN_DEDUP_TRANS_MM,
    )
    if not distinct_basins:
        distinct_basins = [refined[0][2]]
        distinct_centroids = [refined[0][2][:3, :3] @ bite_centroid + refined[0][2][:3, 3]]

    # Stage C: exact point-to-triangle probe & post-ICP winner selection
    probe_tau = max(inlier_dist_mm, 0.8)
    best_sc = -1.0
    best_t = distinct_basins[0]
    best_frac = 0.0
    best_rms = float("inf")
    probed_basins: list[np.ndarray] = []
    for t_ref in distinct_basins:
        t_p = _icp_tri_refine(
            ip,
            inr,
            arch_accel,
            t_ref,
            max_dist_mm=max(_ICP_TRI_PROBE_MAX_D_MM, 1.5 * inlier_dist_mm),
            max_iters=_ICP_TRI_PROBE_ITERS,
            shift_tol_mm=_ICP_TRI_PROBE_TOL_MM,
        )
        probed_basins.append(t_p)
        pc = ip @ t_p[:3, :3].T + t_p[:3, 3][None, :]
        nc = inr @ t_p[:3, :3].T
        dists, _, tri_ids = arch_accel.closest_points_with_tri(pc)
        cos_ang = np.einsum("ij,ij->i", nc, arch_accel.unit_normals[tri_ids])
        valid = (dists < probe_tau) & (cos_ang >= _MIN_NORMAL_AGREEMENT)
        sc = float(np.sum(1.0 - (dists[valid] / probe_tau) ** 2)) if np.any(valid) else 0.0
        if sc > best_sc:
            best_sc = sc
            best_t = t_p
            strict_in = (dists <= inlier_dist_mm) & (cos_ang >= _MIN_NORMAL_AGREEMENT)
            best_frac = float(np.mean(strict_in))
            best_rms = float(np.sqrt(np.mean(dists[strict_in] ** 2))) if np.any(strict_in) else float("inf")

    return best_sc, best_t, best_frac, best_rms, distinct_basins, distinct_centroids, probed_basins


def _align_bite_subset_to_arch(
    bite_pts: np.ndarray,
    bite_normals_sm: np.ndarray,
    arch_accel: _MeshQueryAccel,
    arch_dense_pts: np.ndarray,
    arch_dense_normals: np.ndarray,
    arch_tree: cKDTree,
    *,
    inlier_dist_mm: float,
    t_init_anchor: np.ndarray | None = None,
) -> tuple[np.ndarray, list[tuple[float, np.ndarray, np.ndarray]], list[np.ndarray]]:
    """Align a bite point cloud onto an arch surface globally (PPF) or from anchors, then refine."""
    if len(bite_pts) < _ICP_TRI_MIN_INLIERS:
        return np.eye(4, dtype=np.float64), [], []

    if t_init_anchor is not None:
        icp_idx = _fps_indices(bite_pts, min(_ICP_KD_SUBSAMPLE_PTS, len(bite_pts)))
        t_kd = _icp_kd_refine(
            bite_pts[icp_idx],
            bite_normals_sm[icp_idx],
            arch_dense_pts,
            arch_dense_normals,
            arch_tree,
            t_init_anchor,
            stages=_ICP_ANCHOR_KD_STAGES,
        )
        p_init = bite_pts @ t_kd[:3, :3].T + t_kd[:3, 3][None, :]
        d_init, _ = arch_tree.query(p_init, k=1)
        near = d_init < max(_ICP_TRI_NEAR_MARGIN_MM, 2.5 * inlier_dist_mm)
        if int(np.sum(near)) >= _ICP_TRI_MIN_INLIERS:
            t_pol = _icp_tri_refine(
                bite_pts[near],
                bite_normals_sm[near],
                arch_accel,
                t_kd,
                max_dist_mm=max(_ICP_TRI_POLISH_MAX_D_MM, 1.25 * inlier_dist_mm),
                max_iters=_ICP_TRI_POLISH_ITERS,
                shift_tol_mm=_ICP_TRI_POLISH_TOL_MM,
            )
            return t_pol, [], []
        return t_kd, [], []

    arch_cent_n_sm = _smooth_normals(
        arch_accel.centroids,
        arch_accel.unit_normals,
        k=_SMOOTH_K_ARCH,
        sigma_mm=_SMOOTH_SIGMA_MM,
    )
    proper_cands, improper_cands = _ppf_propose_candidates(
        bite_pts,
        bite_normals_sm,
        arch_accel.centroids,
        arch_cent_n_sm,
        bin_offset=0.0,
    )
    if not proper_cands:
        proper_cands, improper_cands = _ppf_propose_candidates(
            bite_pts,
            bite_normals_sm,
            arch_accel.centroids,
            arch_cent_n_sm,
            bin_offset=0.5,
        )
        if not proper_cands:
            return np.eye(4, dtype=np.float64), improper_cands, []

    eval_idx = _fps_indices(bite_pts, min(_PPF_SCORE_PTS, len(bite_pts)))
    ep, en = bite_pts[eval_idx], bite_normals_sm[eval_idx]
    scored = _score_coarse_candidates(proper_cands, ep, en, arch_dense_normals, arch_tree)

    bite_centroid = np.mean(bite_pts, axis=0)
    pool, pool_centroids = _dedup_se3_poses(
        scored,
        bite_centroid,
        max_cands=_PPF_POOL_CANDS,
        rot_rad=_PPF_DEDUP_ROT_RAD,
        trans_mm=_PPF_DEDUP_TRANS_MM,
    )
    if not pool:
        return np.eye(4, dtype=np.float64), improper_cands, []

    icp_idx = _fps_indices(bite_pts, min(_ICP_KD_SUBSAMPLE_PTS, len(bite_pts)))
    ip, inr = bite_pts[icp_idx], bite_normals_sm[icp_idx]
    c_n = min(_ICP_COARSE_SUBSAMPLE_PTS, len(ip))
    cp, cnr = ip[:c_n], inr[:c_n]

    # Pass 1: two-stage funnel across top distinct PPF candidates
    batch1 = pool[:_PPF_MAX_COARSE_REFINE_CANDS]
    batch1_centroids = pool_centroids[:_PPF_MAX_COARSE_REFINE_CANDS]
    best_sc, best_t, best_frac, best_rms, basins1, basin_c1, probed_all = _refine_and_probe_batch(
        batch1,
        cp,
        cnr,
        ip,
        inr,
        bite_centroid,
        arch_accel,
        arch_dense_pts,
        arch_dense_normals,
        arch_tree,
        inlier_dist_mm=inlier_dist_mm,
    )

    # Pass 2 safety net: if Pass 1 landed in a weak/suspicious fit, automatically expand
    # refinement with remaining Pass-1 pool + half-bin-shifted PPF hash grid.
    if best_frac < _PPF_FALLBACK_MIN_INLIER_FRAC or best_rms > _PPF_FALLBACK_MAX_RMS_MM:
        proper_shift, improper_shift = _ppf_propose_candidates(
            bite_pts,
            bite_normals_sm,
            arch_accel.centroids,
            arch_cent_n_sm,
            bin_offset=0.5,
            collect_improper=False,
        )
        if improper_shift:
            improper_cands = sorted(improper_cands + improper_shift, key=lambda item: -item[0])

        extra_scored: list[tuple[float, int, np.ndarray]] = []
        if proper_shift:
            extra_scored = _score_coarse_candidates(proper_shift, ep, en, arch_dense_normals, arch_tree)

        batch2: list[np.ndarray] = list(pool[_PPF_MAX_COARSE_REFINE_CANDS:])
        tried_poses = list(batch1) + batch2 + basins1
        tried_centroids = list(batch1_centroids) + list(pool_centroids[_PPF_MAX_COARSE_REFINE_CANDS:]) + basin_c1
        rem_slots = max(0, _PPF_FALLBACK_COARSE_CANDS - len(batch2))
        if extra_scored and rem_slots > 0:
            extra_chosen, _ = _dedup_se3_poses(
                extra_scored,
                bite_centroid,
                max_cands=rem_slots,
                rot_rad=_PPF_DEDUP_ROT_RAD,
                trans_mm=_PPF_DEDUP_TRANS_MM,
                existing_poses=tried_poses,
                existing_centroids=tried_centroids,
            )
            batch2.extend(extra_chosen)

        if batch2:
            sc2, t2, _, _, _, _, probed2 = _refine_and_probe_batch(
                batch2,
                cp,
                cnr,
                ip,
                inr,
                bite_centroid,
                arch_accel,
                arch_dense_pts,
                arch_dense_normals,
                arch_tree,
                inlier_dist_mm=inlier_dist_mm,
            )
            probed_all = list(probed_all) + list(probed2)
            if sc2 > best_sc:
                best_sc = sc2
                best_t = t2

    # Final exact point-to-triangle polish on all near-surface bite vertices
    p_near_check = bite_pts @ best_t[:3, :3].T + best_t[:3, 3][None, :]
    d_near, _ = arch_tree.query(p_near_check, k=1)
    near_mask = d_near < max(_ICP_TRI_NEAR_MARGIN_MM, 2.5 * inlier_dist_mm)
    if int(np.sum(near_mask)) >= _ICP_TRI_MIN_INLIERS:
        best_t = _icp_tri_refine(
            bite_pts[near_mask],
            bite_normals_sm[near_mask],
            arch_accel,
            best_t,
            max_dist_mm=max(_ICP_TRI_POLISH_MAX_D_MM, 1.25 * inlier_dist_mm),
            max_iters=_ICP_TRI_POLISH_ITERS,
            shift_tol_mm=_ICP_TRI_POLISH_TOL_MM,
        )
    return best_t, improper_cands, probed_all


def _has_ambiguous_competing_pose(
    bite_v_ios: np.ndarray,
    bite_faces: np.ndarray,
    bite_normals_sm: np.ndarray,
    arch_accel: _MeshQueryAccel,
    t_win: np.ndarray,
    alt_basins: list[np.ndarray],
    assign_arch: np.ndarray,
    *,
    allow_complement: bool,
    win_rms_mm: float | None,
    win_inlier_count: int,
    max_residual_mm: float,
    max_p95_residual_mm: float,
    min_overlap_ratio: float,
    inlier_dist_mm: float,
) -> bool:
    """Return True iff a geometrically distinct refined basin also passes the caller's arch gates."""
    if not alt_basins or win_rms_mm is None or win_inlier_count < _MIN_EVAL_INLIERS:
        return False
    if win_rms_mm > max_residual_mm:
        return False
    if int(np.sum(assign_arch)) < _MIN_EVAL_INLIERS:
        return False

    c_ref = np.mean(bite_v_ios[assign_arch], axis=0)
    r_win = t_win[:3, :3]
    c_win = r_win @ c_ref + t_win[:3, 3]
    min_shift_mm = max(_AMBIG_MIN_SHIFT_FACTOR * inlier_dist_mm, _AMBIG_MIN_SHIFT_MM)
    min_shift_sq = min_shift_mm * min_shift_mm
    rot_trace_thresh = 1.0 + 2.0 * math.cos(_AMBIG_MIN_ROT_RAD)
    min_alt_inliers = _AMBIG_MIN_INLIER_RATIO * float(win_inlier_count)
    max_rms_gap = _AMBIG_MAX_RMS_GAP_FRAC * max_residual_mm

    comp_mask = ~assign_arch
    can_check_comp = allow_complement and int(np.sum(comp_mask)) >= _MIN_EVAL_INLIERS
    arch_pts_ios = bite_v_ios[assign_arch]
    arch_nrm_ios = bite_normals_sm[assign_arch]
    comp_pts_ios = bite_v_ios[comp_mask] if can_check_comp else np.empty((0, 3), dtype=np.float64)
    comp_nrm_ios = bite_normals_sm[comp_mask] if can_check_comp else np.empty((0, 3), dtype=np.float64)

    # Deduplicate candidate basins (e.g. Pass 1 + Pass 2) before triangle queries
    seen_rots: list[np.ndarray] = [r_win]
    seen_centroids: list[np.ndarray] = [c_win]
    dup_trace_thresh = 1.0 + 2.0 * math.cos(_PPF_BASIN_DEDUP_ROT_RAD)
    dup_shift_sq = _PPF_BASIN_DEDUP_TRANS_MM * _PPF_BASIN_DEDUP_TRANS_MM

    for t_alt in alt_basins:
        r_alt = t_alt[:3, :3]
        c_alt = r_alt @ c_ref + t_alt[:3, 3]
        dc = c_alt - c_win
        shift_sq = float(dc[0] * dc[0] + dc[1] * dc[1] + dc[2] * dc[2])
        tr_val = float(np.einsum("ij,ij->", r_alt, r_win))
        if shift_sq <= min_shift_sq and tr_val >= rot_trace_thresh:
            continue
        is_dup = False
        for r_prev, c_prev in zip(seen_rots, seen_centroids):
            dp = c_alt - c_prev
            if float(dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2]) < dup_shift_sq:
                if float(np.einsum("ij,ij->", r_alt, r_prev)) > dup_trace_thresh:
                    is_dup = True
                    break
        if is_dup:
            continue
        seen_rots.append(r_alt)
        seen_centroids.append(c_alt)

        p_same = arch_pts_ios @ r_alt.T + t_alt[:3, 3][None, :]
        n_same = arch_nrm_ios @ r_alt.T
        d_same, _, tid_same = arch_accel.closest_points_with_tri(p_same)
        cos_same = np.einsum("ij,ij->i", n_same, arch_accel.unit_normals[tid_same])
        rms_same = float(np.sqrt(np.mean(d_same ** 2)))
        best_mask = assign_arch
        best_rms = rms_same
        best_p95 = float(np.percentile(d_same, 95))
        best_n_in = int(np.sum((d_same <= inlier_dist_mm) & (cos_same >= _MIN_NORMAL_AGREEMENT)))

        if can_check_comp:
            p_comp = comp_pts_ios @ r_alt.T + t_alt[:3, 3][None, :]
            n_comp = comp_nrm_ios @ r_alt.T
            d_comp, _, tid_comp = arch_accel.closest_points_with_tri(p_comp)
            rms_comp = float(np.sqrt(np.mean(d_comp ** 2)))
            if rms_comp < best_rms:
                cos_comp = np.einsum("ij,ij->i", n_comp, arch_accel.unit_normals[tid_comp])
                best_mask = comp_mask
                best_rms = rms_comp
                best_p95 = float(np.percentile(d_comp, 95))
                best_n_in = int(np.sum((d_comp <= inlier_dist_mm) & (cos_comp >= _MIN_NORMAL_AGREEMENT)))

        if (
            best_rms <= max_residual_mm
            and best_p95 <= max_p95_residual_mm
            and float(best_n_in) >= min_alt_inliers
            and (best_rms - win_rms_mm) <= max_rms_gap
        ):
            p_alt = bite_v_ios @ r_alt.T + t_alt[:3, 3][None, :]
            alt_ov = _compute_arch_overlap_ratio(
                arch_accel, p_alt, bite_faces, best_mask, inlier_dist_mm=inlier_dist_mm
            )
            if alt_ov >= min_overlap_ratio:
                return True
    return False


# ---------------------------------------------------------------------------
# Chirality, surface metrics, and occlusal clearance / interpenetration
# ---------------------------------------------------------------------------


def _check_improper_chirality(
    src_pts: np.ndarray,
    src_normals_sm: np.ndarray,
    arch_accel: _MeshQueryAccel,
    arch_dense_pts: np.ndarray,
    arch_dense_normals: np.ndarray,
    arch_tree: cKDTree,
    improper_cands: list[tuple[float, np.ndarray, np.ndarray]],
    *,
    proper_rms_mm: float | None,
    proper_p95_mm: float | None,
    inlier_dist_mm: float,
    anchor_pair: tuple[np.ndarray, np.ndarray] | None = None,
) -> bool:
    """Detect whether an improper orthogonal map (det=-1) fits dramatically better than SE(3).

    Uses ONLY unconstrained orthogonal SVD from PPF pair votes and/or anchor-plane Householder
    reflection (zero ad-hoc LPS coordinate sign flips), refined via SE(3) point-to-plane and
    point-to-triangle ICP on the already-reflected candidate frame. Triggered solely when the
    proper SE(3) residual is elevated, so valid alignments incur 0 ms overhead.
    """
    if len(src_pts) < _MIN_EVAL_INLIERS:
        return False
    if proper_rms_mm is None or proper_p95_mm is None:
        return False
    if proper_rms_mm <= _CHIRALITY_TRIGGER_RMS_MM and proper_p95_mm <= _CHIRALITY_TRIGGER_P95_MM:
        return False

    cands: list[tuple[float, np.ndarray, np.ndarray]] = list(improper_cands)

    # When anchors were used (or PPF produced no improper votes), construct anchor-plane
    # Householder reflection + run focused PPF on the assigned surface subset.
    if anchor_pair is not None:
        anc_src, anc_dst = anchor_pair
        t_kab = _kabsch_se3(anc_src, anc_dst)
        dst_mean = np.mean(anc_dst, axis=0)
        src_mean = np.mean(anc_src, axis=0)
        _, _, vt_anc = np.linalg.svd(anc_dst - dst_mean[None, :], full_matrices=True)
        n_plane = vt_anc[-1]
        h_refl = np.eye(3, dtype=np.float64) - 2.0 * np.outer(n_plane, n_plane)
        q_anc = h_refl @ t_kab[:3, :3]
        if float(np.linalg.det(q_anc)) < -0.99:
            t_anc = dst_mean - q_anc @ src_mean
            cands.insert(0, (1e6, q_anc, t_anc))

    if not improper_cands:
        arch_cent_n_sm = _smooth_normals(
            arch_accel.centroids,
            arch_accel.unit_normals,
            k=_SMOOTH_K_ARCH,
            sigma_mm=_SMOOTH_SIGMA_MM,
        )
        _, extra_imp = _ppf_propose_candidates(
            src_pts,
            src_normals_sm,
            arch_accel.centroids,
            arch_cent_n_sm,
            bin_offset=0.0,
            collect_improper=True,
        )
        cands.extend(extra_imp)

    if not cands:
        return False

    sub_idx = _fps_indices(src_pts, min(300, len(src_pts)))
    sub_pts = src_pts[sub_idx]
    sub_nrm = src_normals_sm[sub_idx]
    src_centroid = np.mean(src_pts, axis=0)

    # Coarsely score improper proposals with normal agreement on src_pts before deduplicating top K
    scored_imp: list[tuple[float, int, np.ndarray, np.ndarray]] = []
    for idx_i, (_, q_mat, t_vec) in enumerate(cands[:_CHIRALITY_SCORE_CANDS]):
        p_c = sub_pts @ q_mat.T + t_vec[None, :]
        n_c = sub_nrm @ q_mat.T
        dists, q_idx = arch_tree.query(p_c, k=1)
        cos_ang = np.einsum("ij,ij->i", n_c, arch_dense_normals[q_idx])
        valid = (dists < _PPF_SCORE_TAU_FINE_MM) & (cos_ang >= _MIN_NORMAL_AGREEMENT)
        sc = float(np.sum(1.0 - (dists[valid] / _PPF_SCORE_TAU_FINE_MM) ** 2)) if np.any(valid) else 0.0
        scored_imp.append((sc, idx_i, q_mat, t_vec))
    scored_imp.sort(key=lambda item: (-item[0], item[1]))

    unique_imp: list[tuple[np.ndarray, np.ndarray]] = []
    unique_centroids: list[np.ndarray] = []
    for _, _, q_mat, t_vec in scored_imp:
        if len(unique_imp) >= _CHIRALITY_MAX_REFINE:
            break
        c_cur = q_mat @ src_centroid + t_vec
        if all(
            float(np.linalg.norm(q_mat - q0)) >= 0.35 or float(np.linalg.norm(c_cur - c0)) >= 4.0
            for (q0, _), c0 in zip(unique_imp, unique_centroids)
        ):
            unique_imp.append((q_mat, t_vec))
            unique_centroids.append(c_cur)

    best_refl_rms = float("inf")
    eye4 = np.eye(4, dtype=np.float64)
    tri_max_d = max(_ICP_TRI_PROBE_MAX_D_MM, 1.5 * inlier_dist_mm)

    for q_init, t_init in unique_imp:
        if float(np.linalg.det(q_init)) > -0.99:
            continue
        # Map into improper candidate frame once (det(q_init) == -1), then refine strictly in SE(3)
        # so left-composed R_se3 @ q_init preserves det == -1 while achieving exact P2Pl/Tri convergence.
        p_mir_sub = sub_pts @ q_init.T + t_init[None, :]
        n_mir_sub = sub_nrm @ q_init.T
        t_kd = _icp_kd_refine(
            p_mir_sub,
            n_mir_sub,
            arch_dense_pts,
            arch_dense_normals,
            arch_tree,
            eye4,
        )
        t_pol = _icp_tri_refine(
            p_mir_sub,
            n_mir_sub,
            arch_accel,
            t_kd,
            max_dist_mm=tri_max_d,
            max_iters=_CHIRALITY_TRI_ITERS,
            shift_tol_mm=_ICP_TRI_PROBE_TOL_MM,
        )
        r_se3 = t_pol[:3, :3]
        q_final = r_se3 @ q_init
        if float(np.linalg.det(q_final)) > -0.99:
            continue
        t_final = r_se3 @ t_init + t_pol[:3, 3]
        p_eval = src_pts @ q_final.T + t_final[None, :]
        d_surf, _ = arch_accel.closest_points(p_eval)
        refl_rms = float(np.sqrt(np.mean(d_surf ** 2)))
        if refl_rms < best_refl_rms:
            best_refl_rms = refl_rms
            if (
                best_refl_rms <= _CHIRALITY_MAX_REFL_RMS_MM
                and best_refl_rms < _CHIRALITY_RATIO_THRESH * proper_rms_mm
            ):
                return True

    return bool(
        best_refl_rms <= _CHIRALITY_MAX_REFL_RMS_MM
        and best_refl_rms < _CHIRALITY_RATIO_THRESH * proper_rms_mm
    )


def _sim3_arch_wide_fit(
    pts_aligned: np.ndarray,
    nrm_aligned: np.ndarray,
    arch_accel: _MeshQueryAccel,
    arch_dense_pts: np.ndarray,
    arch_dense_nrm: np.ndarray,
    arch_tree: cKDTree,
    *,
    init_scale: float,
    inlier_dist_mm: float,
) -> tuple[float | None, float, float]:
    """Centered, wide-capture non-Tukey Huber Sim(3) point-to-plane fit across full assigned arch."""
    c_init = np.mean(pts_aligned, axis=0)
    p_cur = init_scale * (pts_aligned - c_init[None, :]) + c_init[None, :]
    n_cur = nrm_aligned.copy()
    s_acc = float(init_scale)

    for max_d, min_cos, n_iters in _SIM3_STAGES:
        for _ in range(n_iters):
            dists, idx = arch_tree.query(p_cur, k=1)
            q_pts = arch_dense_pts[idx]
            q_nrm = arch_dense_nrm[idx]
            cos_ang = np.einsum("ij,ij->i", n_cur, q_nrm)
            valid = (dists < max_d) & (cos_ang >= min_cos)
            if int(np.sum(valid)) < _MIN_SCALE_INLIERS:
                return None, float("inf"), 0.0

            p_in = p_cur[valid]
            q_in = q_pts[valid]
            n_in = q_nrm[valid]
            rhs = np.einsum("ij,ij->i", q_in - p_in, n_in)
            abs_r = np.abs(rhs)
            sigma = max(1.4826 * float(np.median(abs_r)), 0.10)
            k_huber = 2.0 * sigma
            weights = np.where(abs_r <= k_huber, 1.0, k_huber / np.maximum(abs_r, 1e-12))
            w_sum = float(np.sum(weights))
            if w_sum <= 1e-12:
                return None, float("inf"), 0.0

            c0 = np.sum(p_in * weights[:, None], axis=0) / w_sum
            dp = p_in - c0[None, :]
            a_mat = np.hstack((np.cross(dp, n_in), n_in, np.einsum("ij,ij->i", dp, n_in)[:, None]))
            sqrt_w = np.sqrt(weights)
            aw = a_mat * sqrt_w[:, None]
            bw = rhs * sqrt_w

            sol, _, rank, _ = np.linalg.lstsq(aw, bw, rcond=1e-6)
            if rank < 7 or not np.all(np.isfinite(sol)):
                return None, float("inf"), 0.0

            omega = sol[:3]
            dt = sol[3:6]
            ds = float(np.clip(sol[6], -0.25, 0.25))
            om_norm = float(np.linalg.norm(omega))
            if om_norm > 0.35:
                omega = omega * (0.35 / om_norm)
            dt_norm = float(np.linalg.norm(dt))
            if dt_norm > 2.0 * max_d:
                dt = dt * (2.0 * max_d / dt_norm)
            s_step = 1.0 + ds
            if s_step <= 0.2:
                return None, float("inf"), 0.0

            r_d = Rotation.from_rotvec(omega).as_matrix()
            p_cur = (s_step * ((p_cur - c0[None, :]) @ r_d.T)) + c0[None, :] + dt[None, :]
            n_cur = n_cur @ r_d.T
            s_acc *= s_step
            if abs(ds) < 1e-5 and om_norm < 1e-5 and dt_norm < 1e-4:
                break

    if not math.isfinite(s_acc) or s_acc <= 0.0:
        return None, float("inf"), 0.0

    d_end, _, tid_end = arch_accel.closest_points_with_tri(p_cur)
    cos_end = np.einsum("ij,ij->i", n_cur, arch_accel.unit_normals[tid_end])
    sim_rms = float(np.sqrt(np.mean(d_end ** 2)))
    in_thresh = max(inlier_dist_mm, 0.8)
    sim_inlier_frac = float(np.mean((d_end <= in_thresh) & (cos_end >= _MIN_NORMAL_AGREEMENT)))
    return float(s_acc), sim_rms, sim_inlier_frac


def _affine_p2pl_step(
    c0: np.ndarray,
    a_mat: np.ndarray,
    t_vec: np.ndarray,
    q_pts: np.ndarray,
    q_nrm: np.ndarray,
    dists: np.ndarray,
    p_cur: np.ndarray,
    n_cur: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float] | None:
    """One Huber-weighted 12-DOF point-to-plane affine update; returns (A_new, t_new, step_dA, step_dt) or None."""
    cos_ang = np.einsum("ij,ij->i", n_cur, q_nrm)
    valid = (dists < _AFFINE_MAX_DIST_MM) & (cos_ang >= _AFFINE_MIN_COS)
    if int(np.sum(valid)) < _MIN_SCALE_INLIERS:
        return None

    p_in = p_cur[valid]
    q_in = q_pts[valid]
    n_in = q_nrm[valid]
    dp_in = p_in - c0[None, :]
    rhs = np.einsum("ij,ij->i", q_in - p_in, n_in)
    if not np.all(np.isfinite(dp_in)) or not np.all(np.isfinite(rhs)) or not np.all(np.isfinite(n_in)):
        return None
    abs_r = np.abs(rhs)
    sigma = max(1.4826 * float(np.median(abs_r)), 0.05)
    k_huber = 2.0 * sigma
    weights = np.where(abs_r <= k_huber, 1.0, k_huber / np.maximum(abs_r, 1e-12))
    sqrt_w = np.sqrt(weights)

    jac = np.empty((len(p_in), 12), dtype=np.float64)
    jac[:, 0:3] = n_in[:, 0:1] * dp_in
    jac[:, 3:6] = n_in[:, 1:2] * dp_in
    jac[:, 6:9] = n_in[:, 2:3] * dp_in
    jac[:, 9:12] = n_in

    jw = jac * sqrt_w[:, None]
    bw = rhs * sqrt_w
    if not np.all(np.isfinite(jw)) or not np.all(np.isfinite(bw)):
        return None
    col_norms = np.linalg.norm(jw, axis=0)
    if np.any(col_norms <= 1e-12):
        return None
    sv_j = np.linalg.svd(jw / col_norms[None, :], compute_uv=False)
    if len(sv_j) < 12 or sv_j[-1] <= 1e-12 or float(sv_j[0] / sv_j[-1]) > _AFFINE_MAX_COND:
        return None

    sol, _, rank, _ = np.linalg.lstsq(jw, bw, rcond=1e-6)
    if rank < 12 or not np.all(np.isfinite(sol)):
        return None

    da = sol[:9].reshape(3, 3)
    dt = sol[9:12]
    step_da = float(np.linalg.norm(da))
    if step_da > _AFFINE_MAX_STEP_NORM:
        scale_d = _AFFINE_MAX_STEP_NORM / step_da
        da = da * scale_d
        dt = dt * scale_d
    eye3 = np.eye(3, dtype=np.float64)
    upd = eye3 + da
    a_new = upd @ a_mat
    if not np.all(np.isfinite(a_new)) or float(np.linalg.det(a_new)) <= _AFFINE_MIN_DET:
        return None
    t_new = upd @ t_vec + dt
    if not np.all(np.isfinite(t_new)):
        return None
    return a_new, t_new, step_da, float(np.linalg.norm(dt))


def _estimate_affine_principal_scales(
    pts_aligned: np.ndarray,
    nrm_aligned: np.ndarray,
    arch_accel: _MeshQueryAccel,
    arch_dense_pts: np.ndarray,
    arch_dense_nrm: np.ndarray,
    arch_tree: cKDTree,
    *,
    max_scale_deviation: float,
    d_rig_all: np.ndarray | None = None,
) -> tuple[float, float, float, float, float, float, bool] | None:
    """Estimate 3-axis principal stretch factors via well-conditioned point-to-plane affine ICP.

    Detects trace-preserving anisotropic distortion (e.g. ``(1.03, 0.97, 1.0)``), out-of-plane
    Z-stretch, and shear that cancel or hide in scalar isotropic scale estimators. Uses a fast
    KD-tree pre-check followed by exact point-to-triangle polish only when any principal axis
    approaches ``max_scale_deviation``, then evaluates full-cloud nested-model F-statistic and
    held-out generalization to separate true deformation from scan noise added in quadrature.

    Returns:
        ``(s_worst, dev_worst, aniso_ratio, rig_rms_all, aff_rms_all, f_all, ho_improved)``
        when well-conditioned and exact triangle polish ran, or ``None`` if rigid fit is
        already sub-tolerance or geometry is insufficiently 3D-conditioned.
    """
    n_all = len(pts_aligned)
    if n_all < _MIN_SCALE_INLIERS:
        return None

    # Use a spatially stratified 3/4-train / 1/4-held-out split of canonical SE(3)-invariant FPS order
    # so both training and held-out sets cover rim extremes and interior uniformly.
    if n_all > _AFFINE_SUBSAMPLE_PTS:
        k_ord = min(_AFFINE_STRATIFIED_POOL_PTS, n_all)
        order = _fps_indices(pts_aligned, k_ord)
        sub_idx = order[(np.arange(k_ord) % 4) != 3][:_AFFINE_SUBSAMPLE_PTS]
    else:
        sub_idx = _fps_indices(pts_aligned, n_all)
    work_pts = pts_aligned[sub_idx]
    work_nrm = nrm_aligned[sub_idx]
    if _landmark_spread_ratio(work_pts) < _MIN_SCALE_SPREAD_RATIO:
        return None

    if d_rig_all is None:
        d_rig_all, _ = arch_accel.closest_points(pts_aligned)
    rig_rms_all = float(np.sqrt(np.mean(d_rig_all ** 2)))
    if rig_rms_all < _AFFINE_MIN_SIG_DROP_MM:
        return None

    c0 = np.mean(work_pts, axis=0)
    dp0 = work_pts - c0[None, :]
    a_mat = np.eye(3, dtype=np.float64)
    t_vec = np.zeros(3, dtype=np.float64)

    # Phase 1: fast KD-tree Huber affine fit
    for _ in range(_AFFINE_KD_ITERS):
        p_cur = dp0 @ a_mat.T + c0[None, :] + t_vec[None, :]
        try:
            a_inv = np.linalg.inv(a_mat)
        except np.linalg.LinAlgError:
            return None
        n_cur = work_nrm @ a_inv
        n_cur /= np.maximum(np.linalg.norm(n_cur, axis=1, keepdims=True), 1e-12)
        dists, idx = arch_tree.query(p_cur, k=1)
        step = _affine_p2pl_step(
            c0,
            a_mat,
            t_vec,
            arch_dense_pts[idx],
            arch_dense_nrm[idx],
            dists,
            p_cur,
            n_cur,
        )
        if step is None:
            return None
        a_mat, t_vec, step_da, step_dt = step
        if step_da < 1e-5 and step_dt < 1e-4:
            break

    sv_kd = np.linalg.svd(a_mat, compute_uv=False)
    if len(sv_kd) < 3 or sv_kd[-1] <= 1e-6 or not np.all(np.isfinite(sv_kd)):
        return None
    dev_kd = max(max(float(s), 1.0 / float(s)) - 1.0 for s in sv_kd)
    aniso_kd = float(sv_kd[0] / sv_kd[-1]) - 1.0
    trigger = 0.5 * max_scale_deviation
    if dev_kd <= trigger and aniso_kd <= trigger:
        return None

    # Phase 2: exact point-to-triangle polish eliminates KD discretization bias
    for _ in range(_AFFINE_TRI_ITERS):
        p_cur = dp0 @ a_mat.T + c0[None, :] + t_vec[None, :]
        try:
            a_inv = np.linalg.inv(a_mat)
        except np.linalg.LinAlgError:
            return None
        n_cur = work_nrm @ a_inv
        n_cur /= np.maximum(np.linalg.norm(n_cur, axis=1, keepdims=True), 1e-12)
        dists, q_pts, tri_ids = arch_accel.closest_points_with_tri(p_cur)
        q_nrm = _surface_tangent_normals(p_cur, q_pts, dists, arch_accel.unit_normals[tri_ids])
        step = _affine_p2pl_step(
            c0,
            a_mat,
            t_vec,
            q_pts,
            q_nrm,
            dists,
            p_cur,
            n_cur,
        )
        if step is None:
            return None
        a_mat, t_vec, step_da, step_dt = step
        if step_da < 1e-5 and step_dt < 1e-4:
            break

    # Evaluate converged affine map on the FULL assigned surface cloud & held-out subset
    p_end_all = (pts_aligned - c0[None, :]) @ a_mat.T + c0[None, :] + t_vec[None, :]
    d_aff_all, _ = arch_accel.closest_points(p_end_all)
    aff_rms_all = float(np.sqrt(np.mean(d_aff_all ** 2)))

    # Nested-model full-cloud F-statistic (6 extra affine DOF over rigid SE(3))
    rig_var = rig_rms_all * rig_rms_all
    aff_var = aff_rms_all * aff_rms_all
    dof_den = max(n_all - 12, 1)
    f_all = ((rig_var - aff_var) / 6.0) / max(aff_var / float(dof_den), 1e-18)

    # Held-out generalization check on points outside the FPS training subsample
    ho_mask = np.ones(n_all, dtype=bool)
    ho_mask[sub_idx] = False
    if int(np.sum(ho_mask)) >= _MIN_SCALE_INLIERS:
        rig_rms_ho = float(np.sqrt(np.mean(d_rig_all[ho_mask] ** 2)))
        aff_rms_ho = float(np.sqrt(np.mean(d_aff_all[ho_mask] ** 2)))
        ho_improved = bool(aff_rms_ho < rig_rms_ho)
    else:
        ho_improved = True

    svals = np.linalg.svd(a_mat, compute_uv=False)
    if len(svals) < 3 or svals[-1] <= 1e-6 or not np.all(np.isfinite(svals)):
        return None

    s_worst = float(svals[0])
    dev_worst = -1.0
    for s_val in svals:
        sf = float(s_val)
        dev = max(sf, 1.0 / sf) - 1.0
        if dev > dev_worst:
            dev_worst = dev
            s_worst = sf
    aniso_ratio = float(svals[0] / svals[-1]) - 1.0
    return s_worst, dev_worst, aniso_ratio, rig_rms_all, aff_rms_all, float(f_all), ho_improved


def _estimate_verified_surface_scale(
    pts_aligned: np.ndarray,
    nrm_aligned: np.ndarray,
    arch_accel: _MeshQueryAccel,
    arch_dense_pts: np.ndarray,
    arch_dense_nrm: np.ndarray,
    arch_tree: cKDTree,
    *,
    rigid_rms_mm: float | None,
    inlier_dist_mm: float,
    max_scale_deviation: float,
) -> float | None:
    """Estimate arch-wide isotropic and 3-axis anisotropic scale fail-closed.

    Rejects local Tukey-clipped scale illusions on subtly scaled (1.06x/0.94x) and
    trace-preserving anisotropically distorted meshes (e.g. ``(1.03, 0.97, 1.0)``) by
    verifying full assigned-surface consistency and 3-axis principal stretch factors.
    """
    if len(pts_aligned) < _MIN_SCALE_INLIERS:
        return None

    s_reg = _estimate_surface_scale(
        pts_aligned,
        nrm_aligned,
        arch_dense_pts,
        arch_dense_nrm,
        arch_tree,
        1.0,
        min_spread_ratio=_MIN_SCALE_SPREAD_RATIO,
    )

    d_rig, _, tid_rig = arch_accel.closest_points_with_tri(pts_aligned)
    cos_rig = np.einsum("ij,ij->i", nrm_aligned, arch_accel.unit_normals[tid_rig])
    in_thresh = max(inlier_dist_mm, 0.8)
    full_inlier_frac = float(np.mean((d_rig <= in_thresh) & (cos_rig >= _MIN_NORMAL_AGREEMENT)))
    full_rigid_rms = (
        float(rigid_rms_mm) if rigid_rms_mm is not None else float(np.sqrt(np.mean(d_rig ** 2)))
    )

    iso_scale: float | None = None
    # When rigid alignment covers the entire assigned arch tightly, ivn.reg's dense surface scale is valid.
    if (
        s_reg is not None
        and full_inlier_frac >= _SURFACE_SCALE_MIN_FULL_INLIER_FRAC
        and full_rigid_rms <= _SURFACE_SCALE_TRUST_MAX_RMS_MM
    ):
        iso_scale = float(s_reg)
    else:
        # Rigid alignment did not reconcile the entire assigned surface (e.g. subtle isotropic scale locked
        # onto one side, or anisotropic distortion). Test arch-wide non-Tukey isotropic Sim(3) fit:
        best_s: float | None = None
        best_rms = float("inf")
        best_frac = 0.0
        for s_seed in _SIM3_SEEDS:
            s_cand, rms_cand, frac_cand = _sim3_arch_wide_fit(
                pts_aligned,
                nrm_aligned,
                arch_accel,
                arch_dense_pts,
                arch_dense_nrm,
                arch_tree,
                init_scale=s_seed,
                inlier_dist_mm=inlier_dist_mm,
            )
            if s_cand is not None and rms_cand < best_rms:
                best_s = s_cand
                best_rms = rms_cand
                best_frac = frac_cand
                if best_rms <= 0.15 and best_frac >= 0.95:
                    break

        if (
            best_s is not None
            and best_rms <= _SURFACE_SCALE_TRUST_MAX_RMS_MM
            and best_frac >= _SURFACE_SCALE_MIN_FULL_INLIER_FRAC
        ):
            iso_scale = float(best_s)

    if iso_scale is None:
        # Neither rigid SE(3) nor arch-wide isotropic Sim(3) reconciles the full assigned surface -> fail closed.
        return None

    # If the isotropic estimate already violates max_scale_deviation, return it immediately.
    if (max(iso_scale, 1.0 / iso_scale) - 1.0) > max_scale_deviation:
        return iso_scale

    # Verify all 3 principal axes against anisotropic (including trace-preserving) & shear distortion.
    aff_check = _estimate_affine_principal_scales(
        pts_aligned,
        nrm_aligned,
        arch_accel,
        arch_dense_pts,
        arch_dense_nrm,
        arch_tree,
        max_scale_deviation=max_scale_deviation,
        d_rig_all=d_rig,
    )
    if aff_check is not None:
        s_worst, dev_worst, aniso_ratio, rig_rms_all, aff_rms_all, f_all, ho_improved = aff_check
        rms_drop = rig_rms_all - aff_rms_all
        strong_drop = aff_rms_all < _AFFINE_IMPROVEMENT_RATIO * rig_rms_all and rms_drop >= _AFFINE_MIN_RMS_DROP_MM
        stat_sig_drop = (
            ho_improved and f_all >= _AFFINE_MIN_F_STAT and rms_drop >= _AFFINE_MIN_SIG_DROP_MM
        )
        if strong_drop or stat_sig_drop:
            if dev_worst > max_scale_deviation:
                return float(s_worst)
            if aniso_ratio > max_scale_deviation:
                return None

    return iso_scale


def _compute_arch_overlap_ratio(
    arch_accel: _MeshQueryAccel,
    bite_cbct_v: np.ndarray,
    bite_faces: np.ndarray,
    assigned_vert_mask: np.ndarray,
    *,
    inlier_dist_mm: float,
) -> float:
    """Area-weighted fraction of arch surface covered by arch-assigned bite triangles."""
    total_area = float(np.sum(arch_accel.areas))
    if total_area <= 0.0:
        return 0.0
    face_assigned = np.sum(assigned_vert_mask[bite_faces], axis=1) >= 2
    if not np.any(face_assigned):
        return 0.0
    sub_faces = bite_faces[face_assigned]
    bite_sub_accel = _MeshQueryAccel(bite_cbct_v, sub_faces)
    dists, _, tri_ids = bite_sub_accel.closest_points_with_tri(arch_accel.centroids)
    cos_ang = np.einsum("ij,ij->i", arch_accel.unit_normals, bite_sub_accel.unit_normals[tri_ids])
    covered = (dists <= inlier_dist_mm) & (cos_ang >= _MIN_NORMAL_AGREEMENT)
    ratio = float(np.sum(arch_accel.areas[covered]) / total_area)
    return float(min(max(ratio, 0.0), 1.0))


def _compute_open_shell_occlusal_distance(
    lower_v: np.ndarray,
    lower_f: np.ndarray,
    upper_v: np.ndarray,
    upper_f: np.ndarray,
) -> tuple[float, float]:
    """Opposing-normal signed distance fallback when caller supplies open (non-watertight) IOS shells."""
    al = _MeshQueryAccel(lower_v, lower_f)
    au = _MeshQueryAccel(upper_v, upper_f)
    ln = _compute_vertex_normals(lower_v, lower_f)
    un = _compute_vertex_normals(upper_v, upper_f)

    # Lower vertices -> Upper faces
    d_lu, q_lu, tid_u = au.closest_points_with_tri(lower_v)
    n_u_at_q = au.unit_normals[tid_u]
    s_lu = np.einsum("ij,ij->i", lower_v - q_lu, n_u_at_q)
    opp_lu = np.einsum("ij,ij->i", ln, n_u_at_q) < _OPEN_SHELL_OPPOSING_DOT
    pen_lu = opp_lu & (s_lu < -_OPEN_SHELL_PEN_EPS_MM)

    # Upper vertices -> Lower faces
    d_ul, q_ul, tid_l = al.closest_points_with_tri(upper_v)
    n_l_at_q = al.unit_normals[tid_l]
    s_ul = np.einsum("ij,ij->i", upper_v - q_ul, n_l_at_q)
    opp_ul = np.einsum("ij,ij->i", un, n_l_at_q) < _OPEN_SHELL_OPPOSING_DOT
    pen_ul = opp_ul & (s_ul < -_OPEN_SHELL_PEN_EPS_MM)

    max_pen = 0.0
    if np.any(pen_lu):
        max_pen = max(max_pen, float(np.max(-s_lu[pen_lu])))
    if np.any(pen_ul):
        max_pen = max(max_pen, float(np.max(-s_ul[pen_ul])))

    if max_pen > _OPEN_SHELL_PEN_EPS_MM:
        return max_pen, -max_pen

    min_unsigned = min(float(np.min(d_lu)), float(np.min(d_ul)))
    return 0.0, max(0.0, min_unsigned)


def _has_boundary_edges(faces: np.ndarray, n_vertices: int) -> bool:
    """Return True iff the triangle mesh has >= 1 boundary edge (open shell)."""
    e01 = faces[:, [0, 1]]
    e12 = faces[:, [1, 2]]
    e20 = faces[:, [2, 0]]
    undirected = np.sort(np.concatenate((e01, e12, e20), axis=0), axis=1)
    if n_vertices < (1 << 32):
        keys = (undirected[:, 0].astype(np.uint64) << np.uint64(32)) | undirected[:, 1].astype(np.uint64)
        _, counts = np.unique(keys, return_counts=True)
    else:
        _, counts = np.unique(undirected, axis=0, return_counts=True)
    return bool(np.any(counts == 1))


def _compute_occlusal_sanity(
    lower_v_cbct: np.ndarray,
    lower_f: np.ndarray,
    upper_v_cbct: np.ndarray,
    upper_f: np.ndarray,
) -> tuple[float | None, float | None, str]:
    """Compute (interpenetration_mm, occlusal_clearance_mm, method) via canonical ivn.crown SDF."""
    try:
        contact = signed_distance_mesh_to_mesh(
            lower_v_cbct,
            lower_f,
            upper_v_cbct,
            upper_f,
            contact_tolerance_mm=0.0,
        )
        return float(contact.max_penetration_mm), float(contact.min_signed_distance_mm), "crown_sdf"
    except CrownError:
        if _has_boundary_edges(lower_f, len(lower_v_cbct)) or _has_boundary_edges(upper_f, len(upper_v_cbct)):
            pen_mm, clr_mm = _compute_open_shell_occlusal_distance(
                lower_v_cbct,
                lower_f,
                upper_v_cbct,
                upper_f,
            )
            return float(pen_mm), float(clr_mm), "open_shell_normal"
        # Closed mesh with invalid winding/orientation -> fail closed (never guess)
        return None, None, "unavailable"


def _combine_scale_estimates(
    lm_scale: float | None,
    surf_scale: float | None,
    *,
    surf_attempted: bool,
    fit_clean: bool,
) -> float | None:
    """Combine optional anchor Umeyama scale and verified arch-wide surface scale fail-closed.

    Never allows local/planar anchor scale to mask a failed (None) dense surface-scale check.
    """
    if surf_attempted and surf_scale is None:
        return None
    if lm_scale is None:
        return surf_scale
    if surf_scale is None:
        return lm_scale
    if fit_clean:
        rel_diff = abs(surf_scale - lm_scale) / max(lm_scale, 1e-9)
        if rel_diff <= 0.20:
            return surf_scale
    dev_lm = max(lm_scale, 1.0 / lm_scale) - 1.0
    dev_sf = max(surf_scale, 1.0 / surf_scale) - 1.0
    return surf_scale if dev_sf >= dev_lm else lm_scale


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def evaluate_bite_gates(
    *,
    config: BiteConfig,
    upper_residual_mm: float | None,
    lower_residual_mm: float | None,
    upper_p95_residual_mm: float | None,
    lower_p95_residual_mm: float | None,
    upper_overlap_ratio: float | None,
    lower_overlap_ratio: float | None,
    estimated_scale_upper: float | None,
    estimated_scale_lower: float | None,
    det_rotation_lower: float,
    det_rotation_bite: float,
    interpenetration_mm: float | None,
) -> tuple[bool, tuple[str, ...]]:
    """Evaluate all bite-alignment safety and quality gates fail-closed.

    Validates ``config`` strictly (raises :class:`BiteError` on invalid config).
    Returns ``(passed, reasons)`` where ``passed is True`` iff EVERY metric is
    finite (non-None, non-bool) and satisfies its caller-supplied threshold in
    ``config``.
    """
    _validate_config(config)

    reasons: list[str] = []

    u_res = _try_finite_float(upper_residual_mm)
    if u_res is None or u_res < 0.0 or u_res > float(config.max_upper_residual_mm):
        reasons.append("upper_residual_mm")

    l_res = _try_finite_float(lower_residual_mm)
    if l_res is None or l_res < 0.0 or l_res > float(config.max_lower_residual_mm):
        reasons.append("lower_residual_mm")

    u_p95 = _try_finite_float(upper_p95_residual_mm)
    if u_p95 is None or u_p95 < 0.0 or u_p95 > float(config.max_upper_p95_residual_mm):
        reasons.append("upper_p95_residual_mm")

    l_p95 = _try_finite_float(lower_p95_residual_mm)
    if l_p95 is None or l_p95 < 0.0 or l_p95 > float(config.max_lower_p95_residual_mm):
        reasons.append("lower_p95_residual_mm")

    u_ov = _try_finite_float(upper_overlap_ratio)
    if u_ov is None or u_ov < 0.0 or u_ov > 1.0 or u_ov < float(config.min_overlap_ratio_upper):
        reasons.append("upper_overlap_ratio")

    l_ov = _try_finite_float(lower_overlap_ratio)
    if l_ov is None or l_ov < 0.0 or l_ov > 1.0 or l_ov < float(config.min_overlap_ratio_lower):
        reasons.append("lower_overlap_ratio")

    s_u = _try_finite_float(estimated_scale_upper)
    if s_u is None or s_u <= 0.0 or (max(s_u, 1.0 / s_u) - 1.0) > float(config.max_scale_deviation):
        reasons.append("estimated_scale_upper")

    s_l = _try_finite_float(estimated_scale_lower)
    if s_l is None or s_l <= 0.0 or (max(s_l, 1.0 / s_l) - 1.0) > float(config.max_scale_deviation):
        reasons.append("estimated_scale_lower")

    det_b = _try_finite_float(det_rotation_bite)
    if det_b is None or det_b <= 0.0 or abs(det_b - 1.0) > _DET_TOL:
        reasons.append("det_rotation_bite")

    det_l = _try_finite_float(det_rotation_lower)
    if det_l is None or det_l <= 0.0 or abs(det_l - 1.0) > _DET_TOL:
        reasons.append("det_rotation_lower")

    pen = _try_finite_float(interpenetration_mm)
    if pen is None or pen < 0.0 or pen > float(config.max_interpenetration_mm):
        reasons.append("interpenetration_mm")

    return (len(reasons) == 0), tuple(reasons)


def _plane_pair_probe(
    points: np.ndarray, normals: np.ndarray, arch: _MeshQueryAccel, radius: float,
) -> float | None:
    """Independent symmetric plane ICP check at the final pose, per disjoint arch.

    Project both tangent planes onto their common bisector. Keep the exact
    triangle fit for QC. Report the RMS displacement of the proposed update
    (mm), never a fabricated zero for an unobservable bite patch.
    """
    if len(points) < max(6, _MIN_EVAL_INLIERS):
        return None
    d, q, ids = arch.closest_points_with_tri(points)
    target = arch.unit_normals[ids]
    valid = (d <= radius) & (np.einsum("ij,ij->i", normals, target) >= _MIN_NORMAL_AGREEMENT)
    if np.count_nonzero(valid) < max(6, _MIN_EVAL_INLIERS):
        return None
    p, q = points[valid], q[valid]
    bisector = normals[valid] + target[valid]
    bisector /= np.linalg.norm(bisector, axis=1)[:, None]
    residual = np.einsum("ij,ij->i", q - p, bisector)
    try:
        delta = _centered_point_to_plane_step(
            p, q, bisector, _compute_irls_weights(residual, use_tukey=True), 2 * radius,
        )
    except _UnobservableStep:
        return None
    assert_rigid(delta, name="plane_pair_delta")
    return float(np.sqrt(np.mean(np.sum((apply_transform(delta, p) - p) ** 2, axis=1))))


def align_bite(
    upper_vertices: np.ndarray,
    upper_faces: np.ndarray,
    lower_vertices: np.ndarray,
    lower_faces: np.ndarray,
    bite_vertices: np.ndarray,
    bite_faces: np.ndarray,
    *,
    config: BiteConfig,
    T_upper_to_cbct: np.ndarray | None = None,
    bite_anchors_upper: tuple[np.ndarray, np.ndarray] | None = None,
    bite_anchors_lower: tuple[np.ndarray, np.ndarray] | None = None,
) -> BiteAlignmentResult:
    """Align lower IOS arch into occlusion with upper IOS arch using a buccal bite scan."""
    # 1. Fail-closed input, config, transform, mesh QC, unit QC, and anchor validation
    _validate_config(config)
    t_upper, upper_frame_mode = _validate_upper_transform(T_upper_to_cbct)

    upper_v_in, upper_f, upper_n_in = _validate_input_mesh(
        upper_vertices, upper_faces, role="upper", config=config
    )
    lower_v_ios, lower_f, lower_n_ios = _validate_input_mesh(
        lower_vertices, lower_faces, role="lower", config=config
    )
    bite_v_ios, bite_f, bite_n_ios = _validate_input_mesh(
        bite_vertices, bite_faces, role="bite", config=config
    )

    anc_upper = _validate_anchor_pair(bite_anchors_upper, "bite_anchors_upper")
    anc_lower = _validate_anchor_pair(bite_anchors_lower, "bite_anchors_lower")

    # Map upper arch (and optional upper anchors) into canonical CBCT_LPS
    if upper_frame_mode == "ios_upper":
        upper_v_cbct = np.ascontiguousarray(apply_transform(t_upper, upper_v_in), dtype=np.float64)
        upper_n_cbct = np.ascontiguousarray(upper_n_in @ t_upper[:3, :3].T, dtype=np.float64)
    else:
        upper_v_cbct = upper_v_in
        upper_n_cbct = upper_n_in

    inlier_dist = float(config.inlier_distance_mm)
    bite_n_sm = _smooth_normals(bite_v_ios, bite_n_ios, k=_SMOOTH_K_BITE, sigma_mm=_SMOOTH_SIGMA_MM)

    upper_accel = _MeshQueryAccel(upper_v_cbct, upper_f)
    lower_ios_accel = _MeshQueryAccel(lower_v_ios, lower_f)

    upper_dense_pts, upper_dense_nrm = _dense_surface_samples(upper_v_cbct, upper_f, upper_n_cbct, upper_accel)
    upper_tree = cKDTree(upper_dense_pts)

    lower_dense_pts, lower_dense_nrm = _dense_surface_samples(lower_v_ios, lower_f, lower_n_ios, lower_ios_accel)
    lower_tree = cKDTree(lower_dense_pts)

    # 2. Align bite (IOS_BITE) -> upper (CBCT_LPS)
    det_bite = 1.0
    lm_scale_u: float | None = None
    pre_upper_blocked = False
    t_bite_init: np.ndarray | None = None
    anc_upper_cbct_pair: tuple[np.ndarray, np.ndarray] | None = None

    if anc_upper is not None:
        anc_b_u, anc_u_in = anc_upper
        anc_u_cbct = (
            np.ascontiguousarray(apply_transform(t_upper, anc_u_in), dtype=np.float64)
            if upper_frame_mode == "ios_upper"
            else anc_u_in
        )
        anc_upper_cbct_pair = (anc_b_u, anc_u_cbct)
        det_u_lm, lm_scale_u, _ = _analyze_landmarks(anc_b_u, anc_u_cbct)
        det_bite = float(det_u_lm)
        t_bite_init = _kabsch_se3(anc_b_u, anc_u_cbct)
        gross_limit = max(_PRE_ICP_GROSS_SCALE_DEV, float(config.max_scale_deviation))
        pre_scale_u_bad = (
            lm_scale_u is None
            or lm_scale_u <= 0.0
            or (max(lm_scale_u, 1.0 / lm_scale_u) - 1.0) > gross_limit
        )
        pre_det_u_bad = (not math.isfinite(det_bite)) or det_bite <= 0.0 or abs(det_bite - 1.0) > _DET_TOL
        if pre_scale_u_bad or pre_det_u_bad:
            pre_upper_blocked = True

    alt_basins_u: list[np.ndarray] = []
    if pre_upper_blocked:
        assert t_bite_init is not None
        t_bite_to_cbct = _safe_orthonormalize_se3(t_bite_init, name="T_bite_to_cbct")
        improper_u: list[tuple[float, np.ndarray, np.ndarray]] = []
    else:
        t_bite_to_cbct, improper_u, alt_basins_u = _align_bite_subset_to_arch(
            bite_v_ios,
            bite_n_sm,
            upper_accel,
            upper_dense_pts,
            upper_dense_nrm,
            upper_tree,
            inlier_dist_mm=inlier_dist,
            t_init_anchor=t_bite_init,
        )
        t_bite_to_cbct = _safe_orthonormalize_se3(t_bite_to_cbct, name="T_bite_to_cbct")

    # Identify upper-matched bite vertices to isolate lower buccal surface for Step 3
    bite_v_cbct = np.ascontiguousarray(apply_transform(t_bite_to_cbct, bite_v_ios), dtype=np.float64)
    bite_n_cbct = np.ascontiguousarray(bite_n_sm @ t_bite_to_cbct[:3, :3].T, dtype=np.float64)
    du_all, _, tid_u_all = upper_accel.closest_points_with_tri(bite_v_cbct)
    cu_all = np.einsum("ij,ij->i", bite_n_cbct, upper_accel.unit_normals[tid_u_all])
    upper_initial_inliers = (du_all <= inlier_dist) & (cu_all >= _MIN_NORMAL_AGREEMENT)
    rem_mask = ~upper_initial_inliers

    # 3. Align bite (IOS_BITE) -> lower (IOS_LOWER), then compose T_lower_to_cbct
    det_lower = 1.0
    lm_scale_l: float | None = None
    pre_lower_blocked = False
    t_b2l_init: np.ndarray | None = None

    if anc_lower is not None:
        anc_b_l, anc_l_ios = anc_lower
        det_l_lm, lm_scale_l, _ = _analyze_landmarks(anc_b_l, anc_l_ios)
        det_lower = float(det_l_lm)
        t_b2l_init = _kabsch_se3(anc_b_l, anc_l_ios)
        gross_limit = max(_PRE_ICP_GROSS_SCALE_DEV, float(config.max_scale_deviation))
        pre_scale_l_bad = (
            lm_scale_l is None
            or lm_scale_l <= 0.0
            or (max(lm_scale_l, 1.0 / lm_scale_l) - 1.0) > gross_limit
        )
        pre_det_l_bad = (not math.isfinite(det_lower)) or det_lower <= 0.0 or abs(det_lower - 1.0) > _DET_TOL
        if pre_scale_l_bad or pre_det_l_bad:
            pre_lower_blocked = True

    lower_attempted = False
    improper_l: list[tuple[float, np.ndarray, np.ndarray]] = []
    alt_basins_l: list[np.ndarray] = []
    if pre_lower_blocked:
        assert t_b2l_init is not None
        t_bite_to_lower = _safe_orthonormalize_se3(t_b2l_init, name="T_bite_to_lower")
        t_lower_to_cbct = _safe_orthonormalize_se3(
            t_bite_to_cbct @ _invert_rigid(t_bite_to_lower), name="T_lower_to_cbct"
        )
        lower_attempted = True
    elif t_b2l_init is not None:
        lower_pts_src = bite_v_ios[rem_mask] if int(np.sum(rem_mask)) >= _MIN_LOWER_REMAINING_PTS else bite_v_ios
        lower_nrm_src = bite_n_sm[rem_mask] if int(np.sum(rem_mask)) >= _MIN_LOWER_REMAINING_PTS else bite_n_sm
        t_bite_to_lower, improper_l, alt_basins_l = _align_bite_subset_to_arch(
            lower_pts_src,
            lower_nrm_src,
            lower_ios_accel,
            lower_dense_pts,
            lower_dense_nrm,
            lower_tree,
            inlier_dist_mm=inlier_dist,
            t_init_anchor=t_b2l_init,
        )
        t_lower_to_cbct = _safe_orthonormalize_se3(
            t_bite_to_cbct @ _invert_rigid(t_bite_to_lower), name="T_lower_to_cbct"
        )
        lower_attempted = True
    elif int(np.sum(rem_mask)) >= _MIN_LOWER_REMAINING_PTS:
        t_bite_to_lower, improper_l, alt_basins_l = _align_bite_subset_to_arch(
            bite_v_ios[rem_mask],
            bite_n_sm[rem_mask],
            lower_ios_accel,
            lower_dense_pts,
            lower_dense_nrm,
            lower_tree,
            inlier_dist_mm=inlier_dist,
            t_init_anchor=None,
        )
        t_lower_to_cbct = _safe_orthonormalize_se3(
            t_bite_to_cbct @ _invert_rigid(t_bite_to_lower), name="T_lower_to_cbct"
        )
        lower_attempted = True
    else:
        t_bite_to_lower = np.eye(4, dtype=np.float64)
        t_lower_to_cbct = np.eye(4, dtype=np.float64)

    # 4. Disjoint arch assignment & final lower polish (ensures clean separation even on colliding arches)
    lower_v_cbct = np.ascontiguousarray(apply_transform(t_lower_to_cbct, lower_v_ios), dtype=np.float64)
    lower_cbct_accel = _MeshQueryAccel(lower_v_cbct, lower_f)
    dl_all, _, tid_l_all = lower_cbct_accel.closest_points_with_tri(bite_v_cbct)
    cl_all = np.einsum("ij,ij->i", bite_n_cbct, lower_cbct_accel.unit_normals[tid_l_all])

    if lower_attempted and not pre_lower_blocked:
        du_eff0 = np.where(cu_all >= _MIN_NORMAL_AGREEMENT, du_all, np.inf)
        dl_eff0 = np.where(cl_all >= _MIN_NORMAL_AGREEMENT, dl_all, np.inf)
        assign_l0 = (dl_eff0 < du_eff0) & np.isfinite(dl_eff0)
        if int(np.sum(assign_l0)) >= _ICP_TRI_MIN_INLIERS and not np.array_equal(assign_l0, rem_mask):
            t_bite_to_lower = _icp_tri_refine(
                bite_v_ios[assign_l0],
                bite_n_sm[assign_l0],
                lower_ios_accel,
                t_bite_to_lower,
                max_dist_mm=max(_ICP_TRI_POLISH_MAX_D_MM, 1.25 * inlier_dist),
                max_iters=8,
                shift_tol_mm=_ICP_TRI_POLISH_TOL_MM,
            )
            t_lower_to_cbct = _safe_orthonormalize_se3(
                t_bite_to_cbct @ _invert_rigid(t_bite_to_lower), name="T_lower_to_cbct"
            )
            lower_v_cbct = np.ascontiguousarray(apply_transform(t_lower_to_cbct, lower_v_ios), dtype=np.float64)
            lower_cbct_accel = _MeshQueryAccel(lower_v_cbct, lower_f)
            dl_all, _, tid_l_all = lower_cbct_accel.closest_points_with_tri(bite_v_cbct)
            cl_all = np.einsum("ij,ij->i", bite_n_cbct, lower_cbct_accel.unit_normals[tid_l_all])

    # Final strict rigidity verification via ivn.frames.assert_rigid
    assert_rigid(t_bite_to_cbct, tol=1e-6, name="T_bite_to_cbct")
    assert_rigid(t_lower_to_cbct, tol=1e-6, name="T_lower_to_cbct")

    # 5. Disjoint arch-partitioned residuals & arch surface coverage ratios
    if lower_attempted:
        du_eff = np.where(cu_all >= _MIN_NORMAL_AGREEMENT, du_all, np.inf)
        dl_eff = np.where(cl_all >= _MIN_NORMAL_AGREEMENT, dl_all, np.inf)
        both_inf = (~np.isfinite(du_eff)) & (~np.isfinite(dl_eff))
        assign_u = np.where(both_inf, du_all <= dl_all, du_eff <= dl_eff)
        assign_l = ~assign_u
    else:
        assign_u = np.ones(len(bite_v_cbct), dtype=bool)
        assign_l = np.zeros(len(bite_v_cbct), dtype=bool)

    in_u = assign_u & (du_all <= inlier_dist) & (cu_all >= _MIN_NORMAL_AGREEMENT)
    in_l = assign_l & (dl_all <= inlier_dist) & (cl_all >= _MIN_NORMAL_AGREEMENT)
    n_in_u = int(np.sum(in_u))
    n_in_l = int(np.sum(in_l))

    upper_residual_mm: float | None = None
    upper_p95_residual_mm: float | None = None
    if n_in_u >= _MIN_EVAL_INLIERS and int(np.sum(assign_u)) >= _MIN_EVAL_INLIERS:
        d_u_eval = du_all[assign_u]
        upper_residual_mm = float(np.sqrt(np.mean(d_u_eval ** 2)))
        upper_p95_residual_mm = float(np.percentile(d_u_eval, 95))

    lower_residual_mm: float | None = None
    lower_p95_residual_mm: float | None = None
    if lower_attempted and n_in_l >= _MIN_EVAL_INLIERS and int(np.sum(assign_l)) >= _MIN_EVAL_INLIERS:
        d_l_eval = dl_all[assign_l]
        lower_residual_mm = float(np.sqrt(np.mean(d_l_eval ** 2)))
        lower_p95_residual_mm = float(np.percentile(d_l_eval, 95))

    upper_overlap_ratio = _compute_arch_overlap_ratio(
        upper_accel, bite_v_cbct, bite_f, assign_u, inlier_dist_mm=inlier_dist
    )
    lower_overlap_ratio = (
        _compute_arch_overlap_ratio(
            lower_cbct_accel, bite_v_cbct, bite_f, assign_l, inlier_dist_mm=inlier_dist
        )
        if lower_attempted
        else 0.0
    )

    # 5b. Pose ambiguity check across distinct refined PPF basins (fail closed when
    #     two geometrically distinct poses both satisfy the caller's BiteConfig gates)
    upper_pose_ambiguous = _has_ambiguous_competing_pose(
        bite_v_ios,
        bite_f,
        bite_n_sm,
        upper_accel,
        t_bite_to_cbct,
        alt_basins_u,
        assign_u,
        allow_complement=True,
        win_rms_mm=upper_residual_mm,
        win_inlier_count=n_in_u,
        max_residual_mm=float(config.max_upper_residual_mm),
        max_p95_residual_mm=float(config.max_upper_p95_residual_mm),
        min_overlap_ratio=float(config.min_overlap_ratio_upper),
        inlier_dist_mm=inlier_dist,
    )
    lower_pose_ambiguous = (
        _has_ambiguous_competing_pose(
            bite_v_ios,
            bite_f,
            bite_n_sm,
            lower_ios_accel,
            t_bite_to_lower,
            alt_basins_l,
            assign_l,
            allow_complement=False,
            win_rms_mm=lower_residual_mm,
            win_inlier_count=n_in_l,
            max_residual_mm=float(config.max_lower_residual_mm),
            max_p95_residual_mm=float(config.max_lower_p95_residual_mm),
            min_overlap_ratio=float(config.min_overlap_ratio_lower),
            inlier_dist_mm=inlier_dist,
        )
        if lower_attempted
        else False
    )
    pose_ambiguous = upper_pose_ambiguous or lower_pose_ambiguous

    # 6. Arch-wide verified post-ICP isotropic scale ratios (reusing ivn.reg._estimate_surface_scale)
    surf_u_attempted = (
        not pre_upper_blocked and n_in_u >= _MIN_SCALE_INLIERS and int(np.sum(assign_u)) >= _MIN_SCALE_INLIERS
    )
    surf_scale_u: float | None = None
    if surf_u_attempted:
        surf_scale_u = _estimate_verified_surface_scale(
            bite_v_cbct[assign_u],
            bite_n_cbct[assign_u],
            upper_accel,
            upper_dense_pts,
            upper_dense_nrm,
            upper_tree,
            rigid_rms_mm=upper_residual_mm,
            inlier_dist_mm=inlier_dist,
            max_scale_deviation=float(config.max_scale_deviation),
        )
    u_fit_clean = (
        upper_residual_mm is not None
        and upper_residual_mm <= float(config.max_upper_residual_mm)
        and upper_overlap_ratio >= float(config.min_overlap_ratio_upper)
    )
    estimated_scale_upper = _combine_scale_estimates(
        lm_scale_u, surf_scale_u, surf_attempted=surf_u_attempted, fit_clean=u_fit_clean
    )

    surf_l_attempted = (
        lower_attempted
        and not pre_lower_blocked
        and n_in_l >= _MIN_SCALE_INLIERS
        and int(np.sum(assign_l)) >= _MIN_SCALE_INLIERS
    )
    surf_scale_l: float | None = None
    if surf_l_attempted:
        bite_l_in_ios = np.ascontiguousarray(
            apply_transform(t_bite_to_lower, bite_v_ios[assign_l]), dtype=np.float64
        )
        bite_ln_in_ios = np.ascontiguousarray(
            bite_n_sm[assign_l] @ t_bite_to_lower[:3, :3].T, dtype=np.float64
        )
        surf_scale_l = _estimate_verified_surface_scale(
            bite_l_in_ios,
            bite_ln_in_ios,
            lower_ios_accel,
            lower_dense_pts,
            lower_dense_nrm,
            lower_tree,
            rigid_rms_mm=lower_residual_mm,
            inlier_dist_mm=inlier_dist,
            max_scale_deviation=float(config.max_scale_deviation),
        )
    l_fit_clean = (
        lower_residual_mm is not None
        and lower_residual_mm <= float(config.max_lower_residual_mm)
        and lower_overlap_ratio >= float(config.min_overlap_ratio_lower)
    )
    estimated_scale_lower = _combine_scale_estimates(
        lm_scale_l, surf_scale_l, surf_attempted=surf_l_attempted, fit_clean=l_fit_clean
    )

    # 7. Chirality diagnostic (surface reflection check for both anchor-free and anchored modes)
    if det_bite > 0.0 and int(np.sum(assign_u)) >= _MIN_EVAL_INLIERS:
        if _check_improper_chirality(
            bite_v_ios[assign_u],
            bite_n_sm[assign_u],
            upper_accel,
            upper_dense_pts,
            upper_dense_nrm,
            upper_tree,
            improper_u,
            proper_rms_mm=upper_residual_mm,
            proper_p95_mm=upper_p95_residual_mm,
            inlier_dist_mm=inlier_dist,
            anchor_pair=anc_upper_cbct_pair,
        ):
            det_bite = -1.0

    if det_lower > 0.0 and lower_attempted and int(np.sum(assign_l)) >= _MIN_EVAL_INLIERS:
        if _check_improper_chirality(
            bite_v_ios[assign_l],
            bite_n_sm[assign_l],
            lower_ios_accel,
            lower_dense_pts,
            lower_dense_nrm,
            lower_tree,
            improper_l,
            proper_rms_mm=lower_residual_mm,
            proper_p95_mm=lower_p95_residual_mm,
            inlier_dist_mm=inlier_dist,
            anchor_pair=anc_lower,
        ):
            det_lower = -1.0

    # 8. Exact upper-lower occlusal sanity (interpenetration & clearance in CBCT_LPS)
    interpenetration_mm: float | None = None
    occlusal_clearance_mm: float | None = None
    occ_method = "unavailable"
    both_arches_located = (
        lower_attempted
        and upper_residual_mm is not None
        and lower_residual_mm is not None
        and estimated_scale_upper is not None
        and estimated_scale_lower is not None
        and det_bite > 0.0
        and det_lower > 0.0
        and upper_residual_mm <= max(float(config.max_upper_residual_mm), inlier_dist)
        and lower_residual_mm <= max(float(config.max_lower_residual_mm), inlier_dist)
        and upper_overlap_ratio >= _MIN_ARCH_OVERLAP_FOR_OCCLUSAL
        and lower_overlap_ratio >= _MIN_ARCH_OVERLAP_FOR_OCCLUSAL
    )
    if both_arches_located:
        interpenetration_mm, occlusal_clearance_mm, occ_method = _compute_occlusal_sanity(
            lower_v_cbct,
            lower_f,
            upper_v_cbct,
            upper_f,
        )

    # 9. Fail-closed gate evaluation
    passed, reasons = evaluate_bite_gates(
        config=config,
        upper_residual_mm=upper_residual_mm,
        lower_residual_mm=lower_residual_mm,
        upper_p95_residual_mm=upper_p95_residual_mm,
        lower_p95_residual_mm=lower_p95_residual_mm,
        upper_overlap_ratio=upper_overlap_ratio,
        lower_overlap_ratio=lower_overlap_ratio,
        estimated_scale_upper=estimated_scale_upper,
        estimated_scale_lower=estimated_scale_lower,
        det_rotation_lower=det_lower,
        det_rotation_bite=det_bite,
        interpenetration_mm=interpenetration_mm,
    )
    if pose_ambiguous:
        passed = False
        reasons = reasons + ("ambiguous_pose",)

    plane_steps = {}
    for role, mask, arch in (("upper", in_u, upper_accel), ("lower", in_l, lower_cbct_accel)):
        step = _plane_pair_probe(bite_v_cbct[mask], bite_n_cbct[mask], arch, inlier_dist)
        plane_steps[role] = step
        if step is None:
            passed = False
            reasons += (f"{role}_plane_pair_unobservable",)

    provenance: dict[str, Any] = {
        "plane_pair_step_rms_mm": plane_steps,
        "algorithm": "ppf_p2pl_tri_icp_se3",
        "version": "1.0",
        "frame": "CBCT_LPS",
        "upper_input_frame": upper_frame_mode,
        "init_mode_upper": "anchors_kabsch" if anc_upper is not None else "ppf_global",
        "init_mode_lower": "anchors_kabsch" if anc_lower is not None else "ppf_global",
        "occlusal_distance_method": occ_method,
        "pose_ambiguous": bool(pose_ambiguous),
        "upper_vertices": int(len(upper_v_cbct)),
        "upper_faces": int(len(upper_f)),
        "lower_vertices": int(len(lower_v_ios)),
        "lower_faces": int(len(lower_f)),
        "bite_vertices": int(len(bite_v_ios)),
        "bite_faces": int(len(bite_f)),
        "upper_inlier_count": n_in_u,
        "lower_inlier_count": n_in_l,
    }

    return BiteAlignmentResult(
        T_lower_to_cbct=t_lower_to_cbct,
        T_bite_to_cbct=t_bite_to_cbct,
        upper_residual_mm=upper_residual_mm,
        lower_residual_mm=lower_residual_mm,
        upper_p95_residual_mm=upper_p95_residual_mm,
        lower_p95_residual_mm=lower_p95_residual_mm,
        upper_overlap_ratio=upper_overlap_ratio,
        lower_overlap_ratio=lower_overlap_ratio,
        estimated_scale_upper=estimated_scale_upper,
        estimated_scale_lower=estimated_scale_lower,
        det_rotation_lower=float(det_lower),
        det_rotation_bite=float(det_bite),
        interpenetration_mm=interpenetration_mm,
        occlusal_clearance_mm=occlusal_clearance_mm,
        passed=passed,
        reasons=reasons,
        provenance=provenance,
        review_status="draft_ai",
        frame="CBCT_LPS",
    )


# ---------------------------------------------------------------------------
# V2-95 / BSP-M4-05: Deterministic SE(3)-invariant Scanbody Mesh Geometry QC
# ---------------------------------------------------------------------------
# Internal numerical/algorithmic caps (underscore-prefixed per zero-public-
# numeric-constants contract; NOT clinical thresholds).
_SCANBODY_MAX_COORD_MM = 1.0e100
_SCANBODY_MAX_VERTICES = 2_000_000
_SCANBODY_MAX_FACES = 4_000_000
_SCANBODY_CAP_COS = math.cos(math.radians(15.0))
_SCANBODY_LAT_SIN = math.sin(math.radians(15.0))
_SCANBODY_FLAT_EDGE_COS = math.cos(math.radians(2.0))
_SCANBODY_FLAT_CONE_COS = math.cos(math.radians(5.0))
_SCANBODY_OFFCYL_EDGE_COS = math.cos(math.radians(25.0))
_SCANBODY_OFFCYL_MEAN_COS = math.cos(math.radians(25.0))
_SCANBODY_RADIAL_NORMAL_COS = math.cos(math.radians(15.0))
_SCANBODY_OFFCYL_NORMAL_COS = math.cos(math.radians(12.0))
_SCANBODY_CYL_AXIS_ORTHO_MAX_RMS = math.sin(math.radians(6.0))
_SCANBODY_CYL_MAX_SECOND_NORMAL_GAP_DEG = 32.0
_SCANBODY_BEVEL_CROSS_EDGE_COS = math.cos(math.radians(35.0))
_SCANBODY_BEVEL_MIN_RECESS_FRAC = 0.03
_SCANBODY_BEVEL_OVAL_MAX_NRMS_DEG = 4.0
_SCANBODY_BEVEL_SMOOTH_BND_MIN_DEG = 12.0
_SCANBODY_MAX_CYL_RMS_FRAC = 0.08
_SCANBODY_MAX_CYL_RMS_FLOOR_MM = 0.05
_SCANBODY_STATUS_VALUES = frozenset({"PASS", "FAIL"})
_SCANBODY_INT_SCALAR_TYPES = frozenset(
    {
        int,
        np.int8,
        np.int16,
        np.int32,
        np.int64,
        np.uint8,
        np.uint16,
        np.uint32,
        np.uint64,
        np.intc,
        np.uintc,
        np.longlong,
        np.ulonglong,
    }
)
_SCANBODY_REAL_SCALAR_TYPES = _SCANBODY_INT_SCALAR_TYPES | frozenset(
    {
        float,
        np.float16,
        np.float32,
        np.float64,
    }
)


def _scanbody_strict_float(
    value: Any,
    name: str,
    *,
    allow_zero: bool = False,
    allow_negative: bool = False,
) -> float:
    if isinstance(value, (bool, np.bool_)) or value is None:
        raise BiteError(f"{name} must be a finite real number (not bool)")
    if isinstance(value, np.ndarray):
        if value.ndim != 0 or value.dtype == bool or value.dtype.kind == "b":
            raise BiteError(f"{name} must be a scalar finite real number")
        value = value.item()
        if isinstance(value, (bool, np.bool_)):
            raise BiteError(f"{name} must be a finite real number (not bool)")
    if type(value) not in _SCANBODY_REAL_SCALAR_TYPES:
        raise BiteError(f"{name} must be a plain int/float or standard numpy numeric scalar")
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        raise BiteError(f"{name} overflow or invalid real number") from None
    if type(out) is not float or not math.isfinite(out) or abs(out) > _SCANBODY_MAX_COORD_MM:
        raise BiteError(f"{name} must be finite and within numeric range")
    if not allow_negative and out < 0.0:
        raise BiteError(f"{name} must be >= 0")
    if not allow_negative and not allow_zero and out <= 0.0:
        raise BiteError(f"{name} must be > 0")
    return out


def _scanbody_strict_int(
    value: Any,
    name: str,
    *,
    min_val: int = 0,
    max_val: int | None = None,
) -> int:
    if isinstance(value, (bool, np.bool_)) or value is None:
        raise BiteError(f"{name} must be an integer (not bool)")
    if isinstance(value, np.ndarray):
        if value.ndim != 0 or value.dtype == bool or value.dtype.kind == "b":
            raise BiteError(f"{name} must be a scalar integer")
        value = value.item()
        if isinstance(value, (bool, np.bool_)):
            raise BiteError(f"{name} must be an integer (not bool)")
    if type(value) not in _SCANBODY_INT_SCALAR_TYPES:
        raise BiteError(f"{name} must be a plain int or standard numpy integer")
    try:
        out = int(value)
    except (TypeError, ValueError, OverflowError):
        raise BiteError(f"{name} invalid or overflowing integer") from None
    if out < min_val:
        raise BiteError(f"{name} must be >= {min_val}")
    if max_val is not None and out > max_val:
        raise BiteError(f"{name} index out of range [{min_val}, {max_val}]")
    return out


def _scanbody_coerce_vertices(raw: Any) -> np.ndarray:
    """Recursively reject bool/np.bool_/overflow across ndarray/UserList/deque/Iterable."""
    if raw is None or isinstance(raw, (bool, np.bool_, str, bytes, bytearray, Mapping, set)):
        raise BiteError("vertices_lps must be an (N, 3) array/sequence of finite 3D coordinates")
    if isinstance(raw, np.ndarray):
        if raw.dtype == bool or raw.dtype.kind == "b":
            raise BiteError("vertices_lps must not have bool dtype")
        if raw.ndim != 2 or raw.shape[1] != 3:
            raise BiteError(f"vertices_lps must have shape (N, 3), got {raw.shape}")
        n = int(raw.shape[0])
        if n < 4 or n > _SCANBODY_MAX_VERTICES:
            raise BiteError(f"vertices_lps count {n} out of range [4, {_SCANBODY_MAX_VERTICES}]")
        if raw.dtype == object:
            rows = [
                [
                    _scanbody_strict_float(c, "vertices_lps", allow_zero=True, allow_negative=True)
                    for c in row
                ]
                for row in raw
            ]
            arr = np.asarray(rows, dtype=np.float64)
        else:
            if raw.dtype.kind not in "iuf":
                raise BiteError(f"vertices_lps must have real numeric dtype, got {raw.dtype}")
            try:
                arr = np.asarray(raw, dtype=np.float64)
            except (TypeError, ValueError, OverflowError) as exc:
                raise BiteError(f"vertices_lps float64 conversion failed: {exc}") from exc
            if not np.all(np.isfinite(arr)) or float(np.max(np.abs(arr))) > _SCANBODY_MAX_COORD_MM:
                raise BiteError("vertices_lps contains NaN, Inf, or overflowing coordinates")
        return np.ascontiguousarray(arr, dtype=np.float64)

    if not isinstance(raw, Iterable):
        raise BiteError("vertices_lps must be an iterable of 3D points")

    rows_list: list[list[float]] = []
    for idx, row in enumerate(raw):
        if idx >= _SCANBODY_MAX_VERTICES:
            raise BiteError(f"vertices_lps exceeds maximum vertex count {_SCANBODY_MAX_VERTICES}")
        if row is None or isinstance(row, (bool, np.bool_, str, bytes, bytearray, Mapping, set)):
            raise BiteError(f"vertices_lps[{idx}] must be a 3-element numeric point")
        if isinstance(row, np.ndarray):
            if row.dtype == bool or row.dtype.kind == "b" or row.ndim != 1 or row.shape[0] != 3:
                raise BiteError(f"vertices_lps[{idx}] must be a 3-element non-bool point")
            src = row if row.dtype == object else (row.tolist() if row.dtype.kind in "iuf" else None)
            if src is None:
                raise BiteError(f"vertices_lps[{idx}] must have numeric dtype")
            coords = [
                _scanbody_strict_float(c, f"vertices_lps[{idx}]", allow_zero=True, allow_negative=True)
                for c in src
            ]
        elif isinstance(row, Iterable):
            coords = []
            for c_idx, c in enumerate(row):
                if c_idx >= 3:
                    raise BiteError(f"vertices_lps[{idx}] must have exactly 3 coordinates")
                coords.append(
                    _scanbody_strict_float(c, f"vertices_lps[{idx}]", allow_zero=True, allow_negative=True)
                )
            if len(coords) != 3:
                raise BiteError(f"vertices_lps[{idx}] must have exactly 3 coordinates")
        else:
            raise BiteError(f"vertices_lps[{idx}] must be iterable")
        rows_list.append(coords)

    if len(rows_list) < 4:
        raise BiteError(f"vertices_lps requires at least 4 vertices, got {len(rows_list)}")
    return np.ascontiguousarray(np.asarray(rows_list, dtype=np.float64), dtype=np.float64)


def _scanbody_coerce_faces(raw: Any, n_vertices: int) -> np.ndarray:
    """Recursively reject bool/np.bool_/non-integer/overflow/out-of-range faces before np.asarray."""
    if raw is None or isinstance(raw, (bool, np.bool_, str, bytes, bytearray, Mapping, set)):
        raise BiteError("faces must be an (M, 3) integer triangle array/sequence")
    max_idx = n_vertices - 1
    if isinstance(raw, np.ndarray):
        if raw.dtype == bool or raw.dtype.kind == "b":
            raise BiteError("faces must not have bool dtype")
        if raw.ndim != 2 or raw.shape[1] != 3:
            raise BiteError(f"faces must have shape (M, 3), got {raw.shape}")
        m = int(raw.shape[0])
        if m < 4 or m > _SCANBODY_MAX_FACES:
            raise BiteError(f"faces count {m} out of range [4, {_SCANBODY_MAX_FACES}]")
        if raw.dtype == object:
            rows = [[_scanbody_strict_int(c, "faces", min_val=0, max_val=max_idx) for c in row] for row in raw]
            try:
                arr = np.asarray(rows, dtype=np.int64)
            except (TypeError, ValueError, OverflowError) as exc:
                raise BiteError(f"faces int64 conversion failed: {exc}") from exc
        else:
            if raw.dtype.kind not in "iu":
                raise BiteError(f"faces must have integer dtype, got {raw.dtype}")
            if raw.dtype.kind == "u" and int(raw.max()) > max_idx:
                raise BiteError(f"faces vertex indices out of range [0, {max_idx}]")
            try:
                arr = np.asarray(raw, dtype=np.int64)
            except (TypeError, ValueError, OverflowError) as exc:
                raise BiteError(f"faces int64 conversion failed: {exc}") from exc
    elif isinstance(raw, Iterable):
        rows_list: list[list[int]] = []
        for idx, row in enumerate(raw):
            if idx >= _SCANBODY_MAX_FACES:
                raise BiteError(f"faces exceeds maximum face count {_SCANBODY_MAX_FACES}")
            if row is None or isinstance(row, (bool, np.bool_, str, bytes, bytearray, Mapping, set)):
                raise BiteError(f"faces[{idx}] must be a 3-integer triangle")
            if isinstance(row, np.ndarray):
                if row.dtype == bool or row.dtype.kind == "b" or row.ndim != 1 or row.shape[0] != 3:
                    raise BiteError(f"faces[{idx}] must be a 3-integer non-bool triangle")
                src = row if row.dtype == object else (row.tolist() if row.dtype.kind in "iu" else None)
                if src is None:
                    raise BiteError(f"faces[{idx}] must have integer dtype")
                tri = [_scanbody_strict_int(c, f"faces[{idx}]", min_val=0, max_val=max_idx) for c in src]
            elif isinstance(row, Iterable):
                tri = []
                for c_idx, c in enumerate(row):
                    if c_idx >= 3:
                        raise BiteError(f"faces[{idx}] must have exactly 3 vertex indices")
                    tri.append(_scanbody_strict_int(c, f"faces[{idx}]", min_val=0, max_val=max_idx))
                if len(tri) != 3:
                    raise BiteError(f"faces[{idx}] must have exactly 3 vertex indices")
            else:
                raise BiteError(f"faces[{idx}] must be iterable")
            rows_list.append(tri)
        if len(rows_list) < 4:
            raise BiteError(f"faces requires at least 4 triangles, got {len(rows_list)}")
        try:
            arr = np.asarray(rows_list, dtype=np.int64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise BiteError(f"faces int64 conversion failed: {exc}") from exc
    else:
        raise BiteError("faces must be an iterable of 3-integer triangles")

    if int(arr.min()) < 0 or int(arr.max()) >= n_vertices:
        raise BiteError(f"faces vertex indices out of range [0, {max_idx}]")
    return np.ascontiguousarray(arr, dtype=np.int64)


def _scanbody_validate_unit_vec3(vec: Any, name: str) -> tuple[float, float, float]:
    if type(vec) is not tuple or len(vec) != 3:
        raise BiteError(f"{name} must be a 3-tuple of finite floats")
    v = (
        _scanbody_strict_float(vec[0], f"{name}[0]", allow_zero=True, allow_negative=True),
        _scanbody_strict_float(vec[1], f"{name}[1]", allow_zero=True, allow_negative=True),
        _scanbody_strict_float(vec[2], f"{name}[2]", allow_zero=True, allow_negative=True),
    )
    nrm = math.hypot(v[0], math.hypot(v[1], v[2]))
    if not math.isfinite(nrm) or abs(nrm - 1.0) > 1e-6:
        raise BiteError(f"{name} must be a unit vector")
    return v


@dataclass(frozen=True)
class ScanbodyGeometryQC:
    """Deterministic SE(3)-invariant scanbody mesh geometry QC result in ``CBCT_LPS`` (mm).

    All acceptance tolerances are caller-supplied (zero hardcoded clinical defaults).
    ``review_status`` is strictly ``"draft_ai"`` and ``requires_doctor_confirmation`` is
    strictly ``True`` (never auto-approved).
    """

    n_vertices: int
    n_faces: int
    is_manifold: bool
    is_watertight: bool
    post_axis_lps: tuple[float, float, float] | None
    post_center_lps: tuple[float, float, float] | None
    estimated_post_radius_mm: float | None
    radius_error_mm: float | None
    estimated_post_height_mm: float | None
    cylindrical_radial_rms_mm: float | None
    flat_facet_normal_lps: tuple[float, float, float] | None
    flat_facet_area_mm2: float
    flat_facet_planarity_rms_mm: float | None
    expected_post_radius_mm: float
    radius_tol_mm: float
    min_post_height_mm: float
    min_flat_facet_area_mm2: float
    flat_planarity_tol_mm: float
    status: str
    passed: bool
    reasons: tuple[str, ...]
    review_status: str = "draft_ai"
    requires_doctor_confirmation: bool = True
    frame: str = "CBCT_LPS"

    def __post_init__(self) -> None:
        ScanbodyGeometryQC.validate(self)

    def validate(self) -> None:
        """Independently cross-verify exact runtime type, attributes, geometry metrics, and status."""
        if type(self) is not ScanbodyGeometryQC:
            raise BiteError("Subclasses of ScanbodyGeometryQC are not permitted")
        inst_dict = object.__getattribute__(self, "__dict__")
        if set(inst_dict.keys()) != _SCANBODY_QC_DC_FIELD_NAMES:
            raise BiteError("Unexpected or shadowed attributes on ScanbodyGeometryQC")
        if type(self.requires_doctor_confirmation) is not bool or self.requires_doctor_confirmation is not True:
            raise BiteError("requires_doctor_confirmation must be True")
        if type(self.review_status) is not str or self.review_status != "draft_ai":
            raise BiteError("review_status must be 'draft_ai'")
        if type(self.frame) is not str or self.frame != "CBCT_LPS":
            raise BiteError("frame must be 'CBCT_LPS'")
        if type(self.status) is not str or self.status not in _SCANBODY_STATUS_VALUES:
            raise BiteError("status must be 'PASS' or 'FAIL'")
        if type(self.passed) is not bool:
            raise BiteError("passed must be bool")
        if type(self.is_manifold) is not bool or type(self.is_watertight) is not bool:
            raise BiteError("is_manifold and is_watertight must be bool")
        if type(self.reasons) is not tuple or any(type(r) is not str or not r for r in self.reasons):
            raise BiteError("reasons must be a tuple of non-empty str")

        if type(self.n_vertices) is not int or self.n_vertices < 4:
            raise BiteError("n_vertices must be int >= 4")
        if type(self.n_faces) is not int or self.n_faces < 4:
            raise BiteError("n_faces must be int >= 4")

        exp_r = _scanbody_strict_float(self.expected_post_radius_mm, "expected_post_radius_mm")
        r_tol = _scanbody_strict_float(self.radius_tol_mm, "radius_tol_mm", allow_zero=True)
        min_h = _scanbody_strict_float(self.min_post_height_mm, "min_post_height_mm")
        min_a = _scanbody_strict_float(self.min_flat_facet_area_mm2, "min_flat_facet_area_mm2")
        p_tol = _scanbody_strict_float(self.flat_planarity_tol_mm, "flat_planarity_tol_mm", allow_zero=True)

        axis_vec: tuple[float, float, float] | None = None
        if self.post_axis_lps is not None:
            axis_vec = _scanbody_validate_unit_vec3(self.post_axis_lps, "post_axis_lps")
        if self.post_center_lps is not None:
            if type(self.post_center_lps) is not tuple or len(self.post_center_lps) != 3:
                raise BiteError("post_center_lps must be a 3-tuple of finite floats")
            for idx, c in enumerate(self.post_center_lps):
                _scanbody_strict_float(c, f"post_center_lps[{idx}]", allow_zero=True, allow_negative=True)
        flat_n_vec: tuple[float, float, float] | None = None
        if self.flat_facet_normal_lps is not None:
            flat_n_vec = _scanbody_validate_unit_vec3(self.flat_facet_normal_lps, "flat_facet_normal_lps")

        if axis_vec is not None and flat_n_vec is not None:
            axis_bevel_dot = abs(
                axis_vec[0] * flat_n_vec[0] + axis_vec[1] * flat_n_vec[1] + axis_vec[2] * flat_n_vec[2]
            )
            if not math.isfinite(axis_bevel_dot) or axis_bevel_dot >= _SCANBODY_CAP_COS:
                raise BiteError("flat_facet_normal_lps cannot be aligned with post_axis_lps (end-cap rejected)")

        est_r = (
            None
            if self.estimated_post_radius_mm is None
            else _scanbody_strict_float(self.estimated_post_radius_mm, "estimated_post_radius_mm")
        )
        r_err = (
            None
            if self.radius_error_mm is None
            else _scanbody_strict_float(self.radius_error_mm, "radius_error_mm", allow_zero=True)
        )
        if est_r is None:
            if r_err is not None:
                raise BiteError("radius_error_mm must be None when estimated_post_radius_mm is None")
        else:
            if r_err is None or not math.isclose(r_err, abs(est_r - exp_r), rel_tol=1e-9, abs_tol=1e-12):
                raise BiteError("radius_error_mm does not match |estimated_post_radius_mm - expected_post_radius_mm|")

        est_h = (
            None
            if self.estimated_post_height_mm is None
            else _scanbody_strict_float(self.estimated_post_height_mm, "estimated_post_height_mm")
        )
        cyl_rms = (
            None
            if self.cylindrical_radial_rms_mm is None
            else _scanbody_strict_float(self.cylindrical_radial_rms_mm, "cylindrical_radial_rms_mm", allow_zero=True)
        )
        max_cyl_rms = (
            min(max(r_tol, 1e-9), max(_SCANBODY_MAX_CYL_RMS_FRAC * est_r, _SCANBODY_MAX_CYL_RMS_FLOOR_MM))
            if est_r is not None
            else None
        )

        flat_area = _scanbody_strict_float(self.flat_facet_area_mm2, "flat_facet_area_mm2", allow_zero=True)
        flat_rms = (
            None
            if self.flat_facet_planarity_rms_mm is None
            else _scanbody_strict_float(self.flat_facet_planarity_rms_mm, "flat_facet_planarity_rms_mm", allow_zero=True)
        )

        # Independently verify PASS/FAIL gates with strict math.isfinite guards.
        bevel_non_cap = (
            axis_vec is not None
            and flat_n_vec is not None
            and abs(axis_vec[0] * flat_n_vec[0] + axis_vec[1] * flat_n_vec[1] + axis_vec[2] * flat_n_vec[2])
            < _SCANBODY_CAP_COS
        )
        all_ok = (
            self.is_manifold is True
            and axis_vec is not None
            and self.post_center_lps is not None
            and flat_n_vec is not None
            and bevel_non_cap
            and est_r is not None
            and math.isfinite(est_r)
            and r_err is not None
            and math.isfinite(r_err)
            and r_err <= r_tol
            and cyl_rms is not None
            and max_cyl_rms is not None
            and math.isfinite(cyl_rms)
            and cyl_rms <= max_cyl_rms
            and est_h is not None
            and math.isfinite(est_h)
            and est_h >= min_h
            and math.isfinite(flat_area)
            and flat_area >= min_a
            and flat_rms is not None
            and math.isfinite(flat_rms)
            and flat_rms <= p_tol
        )
        expected_status = "PASS" if all_ok else "FAIL"
        if self.status != expected_status or self.passed is not all_ok:
            raise BiteError("ScanbodyGeometryQC status/passed inconsistent with geometry metrics and tolerances")
        if all_ok and len(self.reasons) != 0:
            raise BiteError("ScanbodyGeometryQC reasons must be empty when status is PASS")
        if not all_ok and len(self.reasons) == 0:
            raise BiteError("ScanbodyGeometryQC reasons must be non-empty when status is FAIL")


_SCANBODY_QC_DC_FIELD_NAMES = frozenset(f.name for f in fields(ScanbodyGeometryQC))


def _scanbody_orthonormal_basis(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic right-handed orthonormal basis (e1, e2) perpendicular to unit axis."""
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(float(axis[0])) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    e1 = ref - float(np.dot(ref, axis)) * axis
    e1 = e1 / float(np.linalg.norm(e1))
    e2 = np.cross(axis, e1)
    e2 = e2 / float(np.linalg.norm(e2))
    return e1, e2


def _scanbody_fit_circle_irls(pts_2d: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, float] | None:
    """Deterministic weighted Kasa + Tukey-biweight IRLS 2D circle fit (RANSAC-free)."""
    if len(pts_2d) < 3 or float(np.sum(weights)) <= 0.0:
        return None
    w = weights / float(np.sum(weights))

    def _kasa(w_cur: np.ndarray) -> tuple[np.ndarray, float] | None:
        if float(np.sum(w_cur)) <= 1e-15:
            return None
        mu = np.sum(w_cur[:, None] * pts_2d, axis=0) / float(np.sum(w_cur))
        q = pts_2d - mu[None, :]
        a_mat = np.column_stack((2.0 * q[:, 0], 2.0 * q[:, 1], np.ones(len(q), dtype=np.float64)))
        b_vec = q[:, 0] ** 2 + q[:, 1] ** 2
        sw = np.sqrt(np.maximum(w_cur, 0.0))
        aw = a_mat * sw[:, None]
        bw = b_vec * sw
        try:
            sol, _, rank, _ = np.linalg.lstsq(aw, bw, rcond=None)
        except np.linalg.LinAlgError:
            return None
        if rank < 3 or not np.all(np.isfinite(sol)):
            return None
        r2 = float(sol[0] ** 2 + sol[1] ** 2 + sol[2])
        if not math.isfinite(r2) or r2 <= 1e-18:
            return None
        center = mu + np.array([float(sol[0]), float(sol[1])], dtype=np.float64)
        return center, math.sqrt(r2)

    init = _kasa(w)
    if init is None:
        return None
    center, radius = init

    # Deterministic IRLS (Tukey biweight) rejects depressed flat bevel vertices cleanly.
    for _ in range(10):
        diff = pts_2d - center[None, :]
        dist = np.linalg.norm(diff, axis=1)
        res = dist - radius
        med = float(np.median(res))
        mad = float(np.median(np.abs(res - med)))
        scale = max(1.4826 * mad, 1e-3 * max(radius, 1e-6), 1e-5)
        u = res / (4.685 * scale)
        w_tukey = np.where(np.abs(u) < 1.0, (1.0 - u * u) ** 2, 0.0)
        w_eff = w * w_tukey
        if int(np.sum(w_eff > 0.0)) < 3 or float(np.sum(w_eff)) <= 1e-15:
            break
        nxt = _kasa(w_eff)
        if nxt is None:
            break
        n_center, n_radius = nxt
        shift = float(np.linalg.norm(n_center - center)) + abs(n_radius - radius)
        center, radius = n_center, n_radius
        if shift <= 1e-10 * max(radius, 1.0):
            break

    if not (np.all(np.isfinite(center)) and math.isfinite(radius) and radius > 0.0):
        return None
    return center, float(radius)


def _scanbody_face_adjacency(faces: np.ndarray, n_vertices: int) -> tuple[np.ndarray, np.ndarray]:
    """Build undirected adjacent face pairs (f_a, f_b) for every shared interior mesh edge."""
    n_f = len(faces)
    e01 = faces[:, [0, 1]]
    e12 = faces[:, [1, 2]]
    e20 = faces[:, [2, 0]]
    all_e = np.sort(np.concatenate((e01, e12, e20), axis=0), axis=1)
    tri_ids = np.tile(np.arange(n_f, dtype=np.int64), 3)
    if n_vertices < (1 << 32):
        keys = (all_e[:, 0].astype(np.uint64) << np.uint64(32)) | all_e[:, 1].astype(np.uint64)
        order = np.argsort(keys, kind="stable")
        keys_s = keys[order]
        tris_s = tri_ids[order]
        same = keys_s[1:] == keys_s[:-1]
    else:
        order = np.lexsort((all_e[:, 1], all_e[:, 0]))
        e_s = all_e[order]
        tris_s = tri_ids[order]
        same = (e_s[1:, 0] == e_s[:-1, 0]) & (e_s[1:, 1] == e_s[:-1, 1])
    idx = np.flatnonzero(same)
    if len(idx) == 0:
        return np.empty((0,), dtype=np.int64), np.empty((0,), dtype=np.int64)
    fa = tris_s[idx]
    fb = tris_s[idx + 1]
    diff_f = fa != fb
    return fa[diff_f], fb[diff_f]


def _scanbody_connected_components(n_faces: int, mask: np.ndarray, fa: np.ndarray, fb: np.ndarray, edge_keep: np.ndarray) -> list[np.ndarray]:
    """Deterministic Union-Find connected components over masked faces."""
    parent = np.arange(n_faces, dtype=np.int64)

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x

    valid_edges = np.flatnonzero(edge_keep & mask[fa] & mask[fb])
    for ei in valid_edges:
        ra = _find(int(fa[ei]))
        rb = _find(int(fb[ei]))
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    groups: dict[int, list[int]] = {}
    for fi in np.flatnonzero(mask):
        r = _find(int(fi))
        groups.setdefault(r, []).append(int(fi))
    return [np.asarray(g, dtype=np.int64) for g in groups.values()]


def _scanbody_fit_plane_cluster(
    comp_faces: np.ndarray,
    vertices_c: np.ndarray,
    faces: np.ndarray,
    face_normals: np.ndarray,
    face_areas: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float] | None:
    """Fit exact least-squares plane to cluster vertices; return (centroid, unit_normal, area_mm2, rms_mm)."""
    area_mm2 = float(np.sum(face_areas[comp_faces]))
    if not math.isfinite(area_mm2) or area_mm2 <= 0.0:
        return None
    u_verts = np.unique(faces[comp_faces].ravel())
    if len(u_verts) < 3:
        return None
    pts = vertices_c[u_verts]
    mean_p = np.mean(pts, axis=0)
    q = pts - mean_p[None, :]
    mean_n = np.sum(face_areas[comp_faces, None] * face_normals[comp_faces], axis=0)
    mn_norm = float(np.linalg.norm(mean_n))
    if not math.isfinite(mn_norm) or mn_norm <= 1e-12:
        return None
    mean_n = mean_n / mn_norm

    try:
        _, s_vals, vt = np.linalg.svd(q, full_matrices=False)
    except np.linalg.LinAlgError:
        return None
    if vt.shape != (3, 3) or not (np.all(np.isfinite(s_vals)) and np.all(np.isfinite(vt))):
        return None
    normal = vt[2].copy()
    if float(np.dot(normal, mean_n)) < 0.0:
        normal = -normal
    n_len = float(np.linalg.norm(normal))
    if not math.isfinite(n_len) or n_len <= 1e-12:
        return None
    normal = normal / n_len
    dists = q @ normal
    rms_mm = float(np.sqrt(np.mean(dists * dists)))
    if not math.isfinite(rms_mm):
        return None
    return mean_p, normal, area_mm2, rms_mm


def _scanbody_max_azimuth_gap_deg(angles_rad: np.ndarray) -> float:
    """Exact SO(2)-invariant maximum angular gap (deg) on the unit circle."""
    if len(angles_rad) < 2:
        return 360.0
    ang = np.sort(np.mod(angles_rad, 2.0 * math.pi))
    diffs = np.diff(ang)
    wrap = (2.0 * math.pi) - float(ang[-1] - ang[0])
    max_gap = max(float(np.max(diffs)), wrap)
    return math.degrees(max_gap)


def _scanbody_second_largest_gap_deg(angles_rad: np.ndarray) -> float:
    """Exact SO(2)-invariant second-largest angular gap (deg) on the unit circle.

    On a circular cylinder with one flat bevel cut, the largest gap spans the bevel
    while the second-largest gap equals the facet step (<= 30 deg for >= 12 segments).
    On boxes (90 deg), hexagons (60 deg), and octagons (45 deg), the second-largest
    gap stays >= 45 deg.
    """
    if len(angles_rad) < 3:
        return 360.0
    ang = np.sort(np.mod(angles_rad, 2.0 * math.pi))
    diffs = np.diff(ang)
    wrap = (2.0 * math.pi) - float(ang[-1] - ang[0])
    all_gaps = np.append(diffs, wrap)
    all_gaps.sort()
    return math.degrees(float(all_gaps[-2]))


def _scanbody_evaluate_axis_candidate(
    init_axis: np.ndarray,
    vertices_c: np.ndarray,
    faces: np.ndarray,
    face_centroids_c: np.ndarray,
    face_normals: np.ndarray,
    face_areas: np.ndarray,
    total_area: float,
) -> dict[str, Any] | None:
    """Refine a candidate cylinder axis via lateral normal eigen-fit and fit circle/height."""
    a_nrm = float(np.linalg.norm(init_axis))
    if not math.isfinite(a_nrm) or a_nrm <= 1e-12:
        return None
    axis = init_axis / a_nrm

    # Deterministic lateral-normal eigen refinement (up to 4 iterations)
    for _ in range(4):
        abs_dot = np.abs(face_normals @ axis)
        lat_mask = abs_dot <= _SCANBODY_LAT_SIN
        lat_area = float(np.sum(face_areas[lat_mask]))
        if int(np.sum(lat_mask)) < 6 or lat_area < 0.10 * total_area:
            return None
        lat_n = face_normals[lat_mask]
        lat_w = face_areas[lat_mask]
        m_lat = (lat_n.T * lat_w[None, :]) @ lat_n / lat_area
        try:
            evals, evecs = np.linalg.eigh(m_lat)
        except np.linalg.LinAlgError:
            return None
        if not (np.all(np.isfinite(evals)) and np.all(np.isfinite(evecs))):
            return None
        # Lateral normals on a cylinder span a 2D circle perpendicular to the axis:
        # smallest eigenvalue ~ 0, middle and largest eigenvalues both strictly positive.
        if float(evals[2]) <= 1e-12 or float(evals[1]) < 0.05 * float(evals[2]):
            return None
        new_axis = evecs[:, 0]
        if float(np.dot(new_axis, axis)) < 0.0:
            new_axis = -new_axis
        new_axis = new_axis / float(np.linalg.norm(new_axis))
        if abs(float(np.dot(new_axis, axis))) >= 1.0 - 1e-12:
            axis = new_axis
            break
        axis = new_axis

    abs_dot = np.abs(face_normals @ axis)
    lat_mask = abs_dot <= _SCANBODY_LAT_SIN
    lat_idx = np.flatnonzero(lat_mask)
    if len(lat_idx) < 6:
        return None

    e1, e2 = _scanbody_orthonormal_basis(axis)

    lat_faces = faces[lat_idx]
    lat_areas = face_areas[lat_idx]
    fc_lat = face_centroids_c[lat_idx]
    fc_2d = np.column_stack((fc_lat @ e1, fc_lat @ e2))
    fn_lat = face_normals[lat_idx]
    fn_2d = np.column_stack((fn_lat @ e1, fn_lat @ e2))
    fn_2d_norm = np.linalg.norm(fn_2d, axis=1)
    ok_n = fn_2d_norm > 1e-9
    all_v_2d = np.column_stack((vertices_c @ e1, vertices_c @ e2))

    def _fit_circle_for_face_subset(sub_face_idx: np.ndarray) -> tuple[np.ndarray, float] | None:
        if len(sub_face_idx) < 6:
            return None
        vw = np.zeros(len(vertices_c), dtype=np.float64)
        sf = faces[sub_face_idx]
        ta = face_areas[sub_face_idx] / 3.0
        np.add.at(vw, sf[:, 0], ta)
        np.add.at(vw, sf[:, 1], ta)
        np.add.at(vw, sf[:, 2], ta)
        uv = np.flatnonzero(vw > 0.0)
        if len(uv) < 6:
            return None
        circ_sub = _scanbody_fit_circle_irls(all_v_2d[uv], vw[uv])
        if circ_sub is None:
            return None
        c_s, r_s = circ_sub
        if not (np.all(np.isfinite(c_s)) and math.isfinite(r_s) and r_s > 1e-6):
            return None
        return c_s, float(r_s)

    # Separate outward lateral faces from internal coaxial bores (e.g. hollow screw channels)
    # so an internal bore never biases the outer cylindrical post circle fit.
    lat_area_tot = float(np.sum(lat_areas))
    if not math.isfinite(lat_area_tot) or lat_area_tot <= 0.0:
        return None
    c2d_0 = np.sum(lat_areas[:, None] * fc_2d, axis=0) / lat_area_tot
    rel_0 = fc_2d - c2d_0[None, :]
    r_0 = np.linalg.norm(rel_0, axis=1)
    ok_0 = (r_0 > 1e-9) & ok_n
    sra_0 = np.zeros(len(lat_idx), dtype=np.float64)
    if np.any(ok_0):
        sra_0[ok_0] = np.einsum(
            "ij,ij->i", fn_2d[ok_0] / fn_2d_norm[ok_0, None], rel_0[ok_0] / r_0[ok_0, None]
        )
    out_lat_mask = sra_0 >= 0.3

    circle_hyps: list[tuple[np.ndarray, float]] = []

    def _add_hyp(hyp: tuple[np.ndarray, float] | None) -> None:
        if hyp is None:
            return
        ch, rh = hyp
        for prev_c, prev_r in circle_hyps:
            if float(np.linalg.norm(ch - prev_c)) <= 1e-4 * max(rh, 1.0) and abs(rh - prev_r) <= 1e-4 * max(rh, 1.0):
                return
        circle_hyps.append((ch, rh))

    if int(np.sum(out_lat_mask)) >= 6:
        _add_hyp(_fit_circle_for_face_subset(lat_idx[out_lat_mask]))
        # Also test outer radial band in case a scanbody has a stepped lower collar + wider upper post
        r_out = r_0[out_lat_mask]
        w_out = lat_areas[out_lat_mask]
        ord_ro = np.argsort(r_out, kind="stable")
        sr_out = r_out[ord_ro]
        sw_out = w_out[ord_ro]
        cdf_out = np.cumsum(sw_out) / float(np.sum(sw_out))
        r75 = float(sr_out[min(int(np.searchsorted(cdf_out, 0.75)), len(sr_out) - 1)])
        outer_band = out_lat_mask & (r_0 >= 0.85 * r75)
        if int(np.sum(outer_band)) >= 6 and int(np.sum(outer_band)) < int(np.sum(out_lat_mask)):
            _add_hyp(_fit_circle_for_face_subset(lat_idx[outer_band]))
    _add_hyp(_fit_circle_for_face_subset(lat_idx))

    if not circle_hyps:
        return None

    best_outward: dict[str, Any] | None = None
    found_inverted_open = False

    for c2d_h, radius_h in circle_hyps:
        c2d = c2d_h
        radius = radius_h

        # Evaluate true cylindrical-wall inliers using both radial distance and radial normal alignment
        rel_fc = fc_2d - c2d[None, :]
        r_fc = np.linalg.norm(rel_fc, axis=1)
        ok_r = r_fc > 1e-9
        if int(np.sum(ok_r)) < 6:
            continue

        r_hat = np.zeros_like(rel_fc)
        r_hat[ok_r] = rel_fc[ok_r] / r_fc[ok_r, None]
        signed_radial_align = np.zeros(len(lat_idx), dtype=np.float64)
        both_ok = ok_r & ok_n
        signed_radial_align[both_ok] = np.einsum(
            "ij,ij->i", fn_2d[both_ok] / fn_2d_norm[both_ok, None], r_hat[both_ok]
        )

        rad_tol = max(0.05 * radius, 0.05)
        # Every vertex of a true cylindrical-wall triangle must also lie near the cylinder radius
        # (excludes end-cap fan triangles whose center vertex lies on the axis when testing orthogonal axes).
        all_v_r = np.linalg.norm(all_v_2d - c2d[None, :], axis=1)
        lat_f_vr = all_v_r[lat_faces]
        verts_on_cyl = np.all(np.abs(lat_f_vr - radius) <= rad_tol, axis=1)

        geom_cyl = both_ok & verts_on_cyl & (np.abs(r_fc - radius) <= rad_tol)
        cyl_sub = geom_cyl & (signed_radial_align >= _SCANBODY_RADIAL_NORMAL_COS)
        cyl_inward = geom_cyl & (signed_radial_align <= -_SCANBODY_RADIAL_NORMAL_COS)

        outward_area = float(np.sum(face_areas[lat_idx[cyl_sub]])) if np.any(cyl_sub) else 0.0
        inward_area = float(np.sum(face_areas[lat_idx[cyl_inward]])) if np.any(cyl_inward) else 0.0
        if int(np.sum(cyl_inward)) >= 6 and inward_area >= 0.15 * total_area and inward_area > outward_area:
            inward_idx = lat_idx[cyl_inward]
            inward_axis_dots = face_normals[inward_idx] @ axis
            inward_ortho_rms = float(np.sqrt(np.average(inward_axis_dots ** 2, weights=face_areas[inward_idx])))
            inward_angles = np.arctan2(rel_fc[cyl_inward, 1], rel_fc[cyl_inward, 0])
            inward_n_angles = np.arctan2(fn_2d[cyl_inward, 1], fn_2d[cyl_inward, 0])
            if (
                math.isfinite(inward_ortho_rms)
                and inward_ortho_rms <= _SCANBODY_CYL_AXIS_ORTHO_MAX_RMS
                and _scanbody_max_azimuth_gap_deg(inward_angles) < 180.0
                and _scanbody_second_largest_gap_deg(inward_n_angles) <= _SCANBODY_CYL_MAX_SECOND_NORMAL_GAP_DEG
            ):
                found_inverted_open = True
                continue

        if int(np.sum(cyl_sub)) < 6:
            continue

        cyl_faces_idx = lat_idx[cyl_sub]
        cyl_area = float(np.sum(face_areas[cyl_faces_idx]))
        if cyl_area < 0.15 * total_area:
            continue
        # Reject spheres/ellipsoids whose equatorial belt normals tilt monotonically along the axis
        axis_dots_cyl = face_normals[cyl_faces_idx] @ axis
        axis_ortho_rms = float(np.sqrt(np.average(axis_dots_cyl ** 2, weights=face_areas[cyl_faces_idx])))
        if not math.isfinite(axis_ortho_rms) or axis_ortho_rms > _SCANBODY_CYL_AXIS_ORTHO_MAX_RMS:
            continue

        # Require > 180 deg circular azimuthal span AND smooth cylindrical normal sampling
        # (SO(2)-invariant 2nd-largest normal gap <= 32 deg rejects boxes, hexagons, octagons).
        angles = np.arctan2(rel_fc[cyl_sub, 1], rel_fc[cyl_sub, 0])
        max_gap_deg = _scanbody_max_azimuth_gap_deg(angles)
        if max_gap_deg >= 180.0:
            continue
        cyl_n_angles = np.arctan2(fn_2d[cyl_sub, 1], fn_2d[cyl_sub, 0])
        if _scanbody_second_largest_gap_deg(cyl_n_angles) > _SCANBODY_CYL_MAX_SECOND_NORMAL_GAP_DEG:
            continue

        # Re-fit circle strictly on vertices of verified cylindrical-wall faces for exact radius
        cyl_v_w = np.zeros(len(vertices_c), dtype=np.float64)
        cyl_f_arr = faces[cyl_faces_idx]
        cyl_third = face_areas[cyl_faces_idx] / 3.0
        np.add.at(cyl_v_w, cyl_f_arr[:, 0], cyl_third)
        np.add.at(cyl_v_w, cyl_f_arr[:, 1], cyl_third)
        np.add.at(cyl_v_w, cyl_f_arr[:, 2], cyl_third)
        u_cyl_v = np.flatnonzero(cyl_v_w > 0.0)
        if len(u_cyl_v) >= 6:
            vc_2d = np.column_stack((vertices_c[u_cyl_v] @ e1, vertices_c[u_cyl_v] @ e2))
            refined = _scanbody_fit_circle_irls(vc_2d, cyl_v_w[u_cyl_v])
            if refined is not None:
                c2d, radius = refined

        vc_all = vertices_c[u_cyl_v]
        vc_2d_fin = np.column_stack((vc_all @ e1, vc_all @ e2))
        r_verts = np.linalg.norm(vc_2d_fin - c2d[None, :], axis=1)
        cyl_rms = float(np.sqrt(np.average((r_verts - radius) ** 2, weights=cyl_v_w[u_cyl_v])))
        # Reject square/triangular prisms whose vertices match a circle but whose face centroids sag deeply
        fc_rel_fin = fc_2d[cyl_sub] - c2d[None, :]
        r_fc_fin = np.linalg.norm(fc_rel_fin, axis=1)
        fc_rms = float(np.sqrt(np.average((r_fc_fin - radius) ** 2, weights=face_areas[cyl_faces_idx])))
        if not (math.isfinite(cyl_rms) and math.isfinite(fc_rms)) or fc_rms > 0.08 * radius + 0.05:
            continue

        axial_proj = vc_all @ axis
        z_min = float(np.min(axial_proj))
        z_max = float(np.max(axial_proj))
        height = z_max - z_min
        if not math.isfinite(height) or height <= 1e-6:
            continue
        z_mid = 0.5 * (z_min + z_max)
        center_c = float(c2d[0]) * e1 + float(c2d[1]) * e2 + z_mid * axis

        cand_dict = {
            "axis": axis,
            "e1": e1,
            "e2": e2,
            "c2d": c2d,
            "center_c": center_c,
            "radius": float(radius),
            "height": float(height),
            "cyl_rms": float(cyl_rms),
            "cyl_area": float(cyl_area),
            "max_gap_deg": float(max_gap_deg),
            "cyl_faces_idx": cyl_faces_idx,
        }
        if best_outward is None or (
            cand_dict["cyl_area"],
            -cand_dict["cyl_rms"] / max(cand_dict["radius"], 1e-9),
        ) > (
            best_outward["cyl_area"],
            -best_outward["cyl_rms"] / max(best_outward["radius"], 1e-9),
        ):
            best_outward = cand_dict

    if best_outward is not None:
        return best_outward
    if found_inverted_open:
        return {"inverted_open_shell": True}
    return None


def evaluate_scanbody_mesh_geometry_qc(
    vertices_lps: Any,
    faces: Any,
    *,
    expected_post_radius_mm: float,
    radius_tol_mm: float,
    min_post_height_mm: float,
    min_flat_facet_area_mm2: float,
    flat_planarity_tol_mm: float,
) -> ScanbodyGeometryQC:
    """Deterministic SE(3)-invariant scanbody mesh geometry QC in ``CBCT_LPS`` (mm).

    Verifies a finite, non-degenerate, oriented 2-manifold triangle mesh, fits the
    primary cylindrical post axis/center/radius/height via deterministic PCA +
    normal-covariance eigen-refinement and Tukey IRLS circle fitting (RANSAC-free),
    detects the flat indexing-bevel planar face cluster (total area mm^2 and vertex
    planarity RMS mm, strictly excluding cylinder end-caps and regular-polygon wall
    facets), and returns ``"PASS"`` or ``"FAIL"`` strictly against caller-supplied
    tolerances (zero hardcoded clinical thresholds).

    Fails closed (:class:`BiteError`) on degenerate, empty, non-manifold, unoriented,
    inverted-closed, ``bool``/``np.bool_``, ``NaN``/``Inf``, or overflowing inputs.
    """
    from ivn.mesh_ops import MeshOpsError, mesh_topology_report

    exp_r = _scanbody_strict_float(expected_post_radius_mm, "expected_post_radius_mm")
    r_tol = _scanbody_strict_float(radius_tol_mm, "radius_tol_mm", allow_zero=True)
    min_h = _scanbody_strict_float(min_post_height_mm, "min_post_height_mm")
    min_a = _scanbody_strict_float(min_flat_facet_area_mm2, "min_flat_facet_area_mm2")
    p_tol = _scanbody_strict_float(flat_planarity_tol_mm, "flat_planarity_tol_mm", allow_zero=True)

    v = _scanbody_coerce_vertices(vertices_lps)
    f = _scanbody_coerce_faces(faces, len(v))

    try:
        qc = check_mesh(v, f)
    except (MeshError, TypeError, ValueError, OverflowError) as exc:
        raise BiteError(f"Scanbody mesh failed QC validation: {exc}") from exc
    if not qc["ok"]:
        raise BiteError(
            f"Scanbody mesh is degenerate or non-manifold: "
            f"degenerate_faces={qc['degenerate_faces']}, non_manifold_edges={qc['non_manifold_edges']}"
        )

    try:
        topo = mesh_topology_report(v, f)
    except (MeshOpsError, MeshError, TypeError, ValueError, OverflowError) as exc:
        raise BiteError(f"Scanbody mesh topology check failed: {exc}") from exc
    if topo.n_unreferenced_vertices > 0:
        raise BiteError(
            f"Scanbody mesh contains {topo.n_unreferenced_vertices} orphan unreferenced vertices"
        )
    if topo.n_nonmanifold_edges > 0 or topo.n_nonmanifold_vertices > 0 or not topo.is_oriented:
        raise BiteError(
            f"Scanbody mesh failed 2-manifold orientation check: "
            f"nonmanifold_edges={topo.n_nonmanifold_edges}, "
            f"nonmanifold_vertices={topo.n_nonmanifold_vertices}, oriented={topo.is_oriented}"
        )
    if topo.is_watertight and (topo.signed_volume is None or not math.isfinite(topo.signed_volume) or topo.signed_volume <= 0.0):
        raise BiteError("Closed scanbody mesh has non-positive signed volume (inverted winding)")

    fa, fb = _scanbody_face_adjacency(f, len(v))
    all_f_mask = np.ones(len(f), dtype=bool)
    mesh_comps = _scanbody_connected_components(len(f), all_f_mask, fa, fb, np.ones(len(fa), dtype=bool))
    for comp_f in mesh_comps:
        cf = f[comp_f]
        ce01 = cf[:, [0, 1]]
        ce12 = cf[:, [1, 2]]
        ce20 = cf[:, [2, 0]]
        c_edges = np.sort(np.concatenate((ce01, ce12, ce20), axis=0), axis=1)
        if len(v) < (1 << 32):
            c_keys = (c_edges[:, 0].astype(np.uint64) << np.uint64(32)) | c_edges[:, 1].astype(np.uint64)
            _, c_counts = np.unique(c_keys, return_counts=True)
        else:
            _, c_counts = np.unique(c_edges, axis=0, return_counts=True)
        if bool(np.all(c_counts == 2)):
            c_pts = v[np.unique(cf.ravel())]
            c_mean = np.mean(c_pts, axis=0)
            cp0 = v[cf[:, 0]] - c_mean
            cp1 = v[cf[:, 1]] - c_mean
            cp2 = v[cf[:, 2]] - c_mean
            comp_vol = float(np.einsum("ij,ij->i", cp0, np.cross(cp1, cp2)).sum() / 6.0)
            if not math.isfinite(comp_vol) or comp_vol <= 0.0:
                raise BiteError("Closed scanbody mesh component has non-positive signed volume (inverted winding)")
    if topo.n_components != 1 or len(mesh_comps) != 1:
        raise BiteError(
            f"Scanbody mesh must be a single connected component, got {topo.n_components}"
        )

    # Center coordinates immediately for SE(3) 1000 mm translation invariance.
    with np.errstate(over="ignore", invalid="ignore"):
        v0 = v[f[:, 0]]
        v1 = v[f[:, 1]]
        v2 = v[f[:, 2]]
        cr = np.cross(v1 - v0, v2 - v0)
        cr_norm = np.linalg.norm(cr, axis=1)
        if not np.all(np.isfinite(cr_norm)) or float(np.min(cr_norm)) <= 1e-12:
            raise BiteError("Scanbody mesh contains zero-area or overflowing triangles")
        face_areas = 0.5 * cr_norm
        face_normals = cr / cr_norm[:, None]
        total_area = float(np.sum(face_areas))
        if not math.isfinite(total_area) or total_area <= 0.0:
            raise BiteError("Scanbody mesh has non-positive or non-finite surface area")

        fc = (v0 + v1 + v2) / 3.0
        origin = np.sum(face_areas[:, None] * fc, axis=0) / total_area
        if not np.all(np.isfinite(origin)):
            raise BiteError("Scanbody mesh centroid overflowed")
        v_c = v - origin[None, :]
        fc_c = fc - origin[None, :]
        # Second compensated pass
        resid = np.sum(face_areas[:, None] * fc_c, axis=0) / total_area
        if np.all(np.isfinite(resid)):
            origin = origin + resid
            v_c = v - origin[None, :]
            fc_c = fc - origin[None, :]
        if not (np.all(np.isfinite(v_c)) and np.all(np.isfinite(fc_c))):
            raise BiteError("Scanbody centered coordinates overflowed")

        # Build deterministic SE(3)-equivariant candidate axes:
        # (1) PCA of area-weighted face centroids, (2) eigen of normal covariance,
        # (3) dominant sharp-dihedral planar cluster normals & their cross products.
        cov_p = (fc_c.T * face_areas[None, :]) @ fc_c / total_area
        cov_n = (face_normals.T * face_areas[None, :]) @ face_normals / total_area
        try:
            evals_p, evecs_p = np.linalg.eigh(cov_p)
            _, evecs_n = np.linalg.eigh(cov_n)
        except np.linalg.LinAlgError as exc:
            raise BiteError(f"PCA eigen decomposition failed on scanbody mesh: {exc}") from exc

        if not np.all(np.isfinite(evals_p)) or float(evals_p[2]) <= 1e-12:
            raise BiteError("Scanbody mesh is degenerate (zero 3D extent)")
        if float(evals_p[0]) <= 1e-12 * max(float(evals_p[2]), 1.0):
            raise BiteError("Scanbody mesh is degenerate/flat (zero thickness)")

    edge_dot = np.einsum("ij,ij->i", face_normals[fa], face_normals[fb]) if len(fa) > 0 else np.empty((0,), dtype=np.float64)

    cand_axes: list[np.ndarray] = [
        evecs_p[:, 2],
        evecs_p[:, 1],
        evecs_p[:, 0],
        evecs_n[:, 0],
        evecs_n[:, 1],
        evecs_n[:, 2],
    ]

    all_mask = np.ones(len(f), dtype=bool)
    seed_comps = _scanbody_connected_components(len(f), all_mask, fa, fb, edge_dot >= _SCANBODY_FLAT_EDGE_COS)
    seed_planes: list[tuple[float, np.ndarray]] = []
    for comp in seed_comps:
        fit = _scanbody_fit_plane_cluster(comp, v_c, f, face_normals, face_areas)
        if fit is None:
            continue
        _, n_u, a_u, _ = fit
        if float(np.min(face_normals[comp] @ n_u)) >= _SCANBODY_FLAT_CONE_COS:
            seed_planes.append((a_u, n_u))
    seed_planes.sort(key=lambda item: -item[0])
    top_plane_normals = [item[1] for item in seed_planes[:6]]
    cand_axes.extend(top_plane_normals)
    for i in range(min(4, len(top_plane_normals))):
        for j in range(i + 1, min(4, len(top_plane_normals))):
            cp = np.cross(top_plane_normals[i], top_plane_normals[j])
            cp_n = float(np.linalg.norm(cp))
            if cp_n > 0.1:
                cand_axes.append(cp / cp_n)

    # Deduplicate candidate axes up to sign (deterministic, SE(3)-invariant)
    unique_axes: list[np.ndarray] = []
    for ax in cand_axes:
        nrm = float(np.linalg.norm(ax))
        if not math.isfinite(nrm) or nrm <= 1e-12:
            continue
        u = ax / nrm
        if not any(abs(float(np.dot(u, prev))) > 0.9999 for prev in unique_axes):
            unique_axes.append(u)

    best_cyl: dict[str, Any] | None = None
    inverted_open_detected = False
    for ax in unique_axes:
        res = _scanbody_evaluate_axis_candidate(ax, v_c, f, fc_c, face_normals, face_areas, total_area)
        if res is None:
            continue
        if res.get("inverted_open_shell"):
            inverted_open_detected = True
            continue
        if best_cyl is None:
            best_cyl = res
        else:
            # Prefer larger cylindrical inlier area; tie-break by lower relative radial RMS
            cur_score = (res["cyl_area"], -res["cyl_rms"] / max(res["radius"], 1e-9))
            best_score = (best_cyl["cyl_area"], -best_cyl["cyl_rms"] / max(best_cyl["radius"], 1e-9))
            if cur_score > best_score:
                best_cyl = res

    if best_cyl is None:
        if inverted_open_detected:
            raise BiteError("Open scanbody mesh has inward-facing inverted normals")
        return ScanbodyGeometryQC(
            n_vertices=int(len(v)),
            n_faces=int(len(f)),
            is_manifold=True,
            is_watertight=bool(topo.is_watertight),
            post_axis_lps=None,
            post_center_lps=None,
            estimated_post_radius_mm=None,
            radius_error_mm=None,
            estimated_post_height_mm=None,
            cylindrical_radial_rms_mm=None,
            flat_facet_normal_lps=None,
            flat_facet_area_mm2=0.0,
            flat_facet_planarity_rms_mm=None,
            expected_post_radius_mm=exp_r,
            radius_tol_mm=r_tol,
            min_post_height_mm=min_h,
            min_flat_facet_area_mm2=min_a,
            flat_planarity_tol_mm=p_tol,
            status="FAIL",
            passed=False,
            reasons=("cylindrical_post_not_detected",),
            review_status="draft_ai",
            requires_doctor_confirmation=True,
            frame="CBCT_LPS",
        )

    axis = best_cyl["axis"]
    e1 = best_cyl["e1"]
    e2 = best_cyl["e2"]
    c2d = best_cyl["c2d"]
    est_r = float(best_cyl["radius"])
    est_h = float(best_cyl["height"])
    cyl_rms = float(best_cyl["cyl_rms"])
    center_c = best_cyl["center_c"]
    cyl_faces_idx = best_cyl["cyl_faces_idx"]
    center_lps = center_c + origin

    # Detect flat indexing-bevel planar face cluster (strictly excluding end-caps, cylinder strips,
    # regular N-gon chords, skipped ring vertices, oval walls, and kinked non-planar V-bevels).
    abs_dot_axis = np.abs(face_normals @ axis)
    non_cap_mask = abs_dot_axis < _SCANBODY_CAP_COS

    # Compute signed per-face radial alignment & signed apothemal plane distance h_signed from axis.
    fc_2d_all = np.column_stack((fc_c @ e1, fc_c @ e2))
    rel_all = fc_2d_all - c2d[None, :]
    r_all = np.linalg.norm(rel_all, axis=1)
    fn_2d_all = np.column_stack((face_normals @ e1, face_normals @ e2))
    fn_2d_nrm = np.linalg.norm(fn_2d_all, axis=1)
    ok_ra = (r_all > 1e-9) & (fn_2d_nrm > 1e-9)
    h_signed = np.full(len(f), np.inf, dtype=np.float64)
    rad_align_all = np.zeros(len(f), dtype=np.float64)
    if np.any(ok_ra):
        fn_2d_unit = fn_2d_all[ok_ra] / fn_2d_nrm[ok_ra, None]
        h_signed[ok_ra] = np.einsum("ij,ij->i", rel_all[ok_ra], fn_2d_unit)
        rad_align_all[ok_ra] = np.einsum("ij,ij->i", fn_2d_unit, rel_all[ok_ra] / r_all[ok_ra, None])

    outer_lat_ra_mask = (abs_dot_axis <= _SCANBODY_LAT_SIN) & ok_ra & (r_all >= est_r - max(0.10 * est_r, 0.10))
    if np.any(outer_lat_ra_mask):
        lat_area_sum = float(np.sum(face_areas[outer_lat_ra_mask]))
        if lat_area_sum > 0.0:
            lat_align_mean = float(
                np.sum(face_areas[outer_lat_ra_mask] * rad_align_all[outer_lat_ra_mask]) / lat_area_sum
            )
            if not math.isfinite(lat_align_mean) or lat_align_mean <= 0.0:
                raise BiteError("Scanbody mesh lateral normals point inward (inverted orientation)")

    # Baseline cylinder wall apothem (accounts for polygonal chord sagitta R*cos(pi/N) on N-gons).
    cyl_h_vals = h_signed[cyl_faces_idx]
    cyl_h_w = face_areas[cyl_faces_idx]
    valid_cyl_h = np.isfinite(cyl_h_vals) & (cyl_h_vals > 0.0)
    if np.any(valid_cyl_h):
        order_h = np.argsort(cyl_h_vals[valid_cyl_h], kind="stable")
        sh = cyl_h_vals[valid_cyl_h][order_h]
        sw = cyl_h_w[valid_cyl_h][order_h]
        cdf = np.cumsum(sw) / float(np.sum(sw))
        h_cyl = float(sh[min(int(np.searchsorted(cdf, 0.5)), len(sh) - 1)])
    else:
        h_cyl = est_r

    # Decouple recess threshold from flat_planarity_tol_mm so loosening p_tol is strictly monotonic.
    recess_tol = _SCANBODY_BEVEL_MIN_RECESS_FRAC * est_r
    recess_limit = min(est_r, h_cyl) - recess_tol
    axis_pt_c = float(c2d[0]) * e1 + float(c2d[1]) * e2
    all_v_2d_post = np.column_stack((v_c @ e1, v_c @ e2))
    all_v_r_post = np.linalg.norm(all_v_2d_post - c2d[None, :], axis=1)
    cyl_step_rad = 2.0 * math.acos(min(max(h_cyl / max(est_r, 1e-12), 0.0), 1.0))
    cyl_step_deg = math.degrees(cyl_step_rad)
    skip_chord_min_d = est_r * math.cos(min(1.5 * cyl_step_rad, math.pi / 3.0)) - 0.02 * est_r

    # Collect the ENTIRE contiguous recessed lateral or oblique non-cap bevel region and fit ONE single plane
    # per contiguous region (never splitting a kinked V-bevel into isolated half-facets). When a recessed
    # component wraps around a full filleted stepped collar (mean_align < cos(25 deg)), extract its strictly
    # planar coplanar facets (edge_dot >= cos(2 deg)) so real commercial remeshed scanbodies recover their flat.
    is_oblique_face = non_cap_mask & (abs_dot_axis > _SCANBODY_LAT_SIN)
    is_recessed_lat_face = (
        non_cap_mask
        & (abs_dot_axis <= _SCANBODY_LAT_SIN)
        & ok_ra
        & (h_signed > 0.0)
        & (h_signed < recess_limit)
    )
    # Include non-cap lateral faces with h_signed <= 0 (steep kink >= 105 deg re-entrant V-bevel flanks)
    # when checking sharp axial planar neighbor creases against candidate recessed lateral flats.
    is_crease_lat_face = (
        non_cap_mask
        & (abs_dot_axis <= _SCANBODY_LAT_SIN)
        & ok_ra
        & (h_signed < recess_limit)
    )
    bevel_region_mask = is_oblique_face | is_recessed_lat_face
    if len(fa) > 0:
        both_lat = is_recessed_lat_face[fa] & is_recessed_lat_face[fb]
        both_obl = is_oblique_face[fa] & is_oblique_face[fb]
        edge_keep_bevel = both_lat | both_obl | (edge_dot >= _SCANBODY_BEVEL_CROSS_EDGE_COS)
    else:
        edge_keep_bevel = np.empty((0,), dtype=bool)
    bevel_comps = _scanbody_connected_components(len(f), bevel_region_mask, fa, fb, edge_keep_bevel)

    v_axis_proj = v_c @ axis
    lat_sub_id = np.full(len(f), -1, dtype=np.int64)
    lat_sub_raw_area = np.empty((0,), dtype=np.float64)
    lat_sub_planar_area = np.empty((0,), dtype=np.float64)
    lat_sub_planar_rms = np.empty((0,), dtype=np.float64)
    lat_sub_planar_normal: list[np.ndarray | None] = []
    lat_sub_adj: dict[int, dict[int, tuple[float, float, float]]] = {}
    if len(fa) > 0 and bool(np.any(is_crease_lat_face)):
        crease_lat_subs = _scanbody_connected_components(
            len(f), is_crease_lat_face, fa, fb, edge_dot >= _SCANBODY_FLAT_EDGE_COS
        )
        lat_sub_raw_area = np.zeros(len(crease_lat_subs), dtype=np.float64)
        lat_sub_planar_area = np.zeros(len(crease_lat_subs), dtype=np.float64)
        lat_sub_planar_rms = np.full(len(crease_lat_subs), np.inf, dtype=np.float64)
        lat_sub_planar_normal = [None] * len(crease_lat_subs)
        for s_idx, sc in enumerate(crease_lat_subs):
            lat_sub_id[sc] = s_idx
            lat_sub_raw_area[s_idx] = float(np.sum(face_areas[sc]))
            s_fit = _scanbody_fit_plane_cluster(sc, v_c, f, face_normals, face_areas)
            if s_fit is None:
                continue
            _, sn_u, sa_u, s_rms_u = s_fit
            s_ma = float(np.sum(face_areas[sc] * (face_normals[sc] @ sn_u)) / sa_u)
            if not math.isfinite(s_ma) or s_ma < _SCANBODY_OFFCYL_MEAN_COS:
                continue
            s_ang = np.degrees(np.arccos(np.clip(face_normals[sc] @ sn_u, -1.0, 1.0)))
            s_nrms = float(np.sqrt(np.average(s_ang ** 2, weights=face_areas[sc])))
            if math.isfinite(s_nrms) and s_nrms <= _SCANBODY_BEVEL_OVAL_MAX_NRMS_DEG:
                lat_sub_planar_area[s_idx] = sa_u
                lat_sub_planar_rms[s_idx] = s_rms_u
                lat_sub_planar_normal[s_idx] = sn_u

        # Build shared axial edge-span adjacency across crease_lat_subs so narrow chamfer/fillet strips
        # along a stepped-collar V-bevel apex cannot hide the opposing planar V-flank (P2-1).
        cross_sub_e = (lat_sub_id[fa] >= 0) & (lat_sub_id[fb] >= 0) & (lat_sub_id[fa] != lat_sub_id[fb])
        for ei in np.flatnonzero(cross_sub_e):
            fa_i = int(fa[ei])
            fb_i = int(fb[ei])
            sa_i = int(lat_sub_id[fa_i])
            sb_i = int(lat_sub_id[fb_i])
            fa_vs = f[fa_i]
            fb_vs = f[fb_i]
            shared_v = [
                int(v_id)
                for v_id in (int(fa_vs[0]), int(fa_vs[1]), int(fa_vs[2]))
                if v_id == int(fb_vs[0]) or v_id == int(fb_vs[1]) or v_id == int(fb_vs[2])
            ]
            if len(shared_v) < 2:
                continue
            za = float(v_axis_proj[shared_v[0]])
            zb = float(v_axis_proj[shared_v[1]])
            zlo_e = za if za <= zb else zb
            zhi_e = zb if za <= zb else za
            zlen_e = abs(zb - za)
            for s_u, s_v in ((sa_i, sb_i), (sb_i, sa_i)):
                m_u = lat_sub_adj.setdefault(s_u, {})
                prev_t = m_u.get(s_v)
                if prev_t is None:
                    m_u[s_v] = (zlo_e, zhi_e, zlen_e)
                else:
                    m_u[s_v] = (
                        zlo_e if zlo_e < prev_t[0] else prev_t[0],
                        zhi_e if zhi_e > prev_t[1] else prev_t[1],
                        prev_t[2] + zlen_e,
                    )

    def _is_vetoed_by_sharp_axial_lat_flank(
        cand_comp: np.ndarray, n_cand: np.ndarray, a_cand: float
    ) -> bool:
        if len(fa) == 0 or len(lat_sub_planar_area) == 0:
            return False
        in_cand = np.zeros(len(f), dtype=bool)
        in_cand[cand_comp] = True
        bnd_sharp = (in_cand[fa] ^ in_cand[fb]) & (edge_dot < _SCANBODY_FLAT_EDGE_COS)
        if not bool(np.any(bnd_sharp)):
            return False
        cand_verts = np.unique(f[cand_comp].ravel())
        if len(cand_verts) == 0:
            return False
        cand_z = v_axis_proj[cand_verts]
        cand_z_s = float(np.max(cand_z) - np.min(cand_z))
        cand_subs = {int(s_id) for s_id in lat_sub_id[cand_comp].tolist() if int(s_id) >= 0}
        nb_z_min: dict[int, float] = {}
        nb_z_max: dict[int, float] = {}
        nb_z_len: dict[int, float] = {}
        for ei in np.flatnonzero(bnd_sharp):
            fa_i = int(fa[ei])
            fb_i = int(fb[ei])
            nb_f = fb_i if bool(in_cand[fa_i]) else fa_i
            nb_s = int(lat_sub_id[nb_f])
            if nb_s < 0:
                continue
            fa_vs = f[fa_i]
            fb_vs = f[fb_i]
            shared_v = [
                int(v_id)
                for v_id in (int(fa_vs[0]), int(fa_vs[1]), int(fa_vs[2]))
                if v_id == int(fb_vs[0]) or v_id == int(fb_vs[1]) or v_id == int(fb_vs[2])
            ]
            if len(shared_v) >= 2:
                za = float(v_axis_proj[shared_v[0]])
                zb = float(v_axis_proj[shared_v[1]])
                zlo_e = za if za <= zb else zb
                zhi_e = zb if za <= zb else za
                prev_lo = nb_z_min.get(nb_s)
                if prev_lo is None or zlo_e < prev_lo:
                    nb_z_min[nb_s] = zlo_e
                prev_hi = nb_z_max.get(nb_s)
                if prev_hi is None or zhi_e > prev_hi:
                    nb_z_max[nb_s] = zhi_e
                nb_z_len[nb_s] = nb_z_len.get(nb_s, 0.0) + abs(zb - za)
            else:
                nb_z_len.setdefault(nb_s, 0.0)

        nb_thresh = 0.25 * a_cand
        sustained_area_floor = min(0.25, 0.01 * a_cand)
        for nb_s, c_len in nb_z_len.items():
            if lat_sub_planar_area[nb_s] <= 0.0:
                continue
            if lat_sub_planar_area[nb_s] >= nb_thresh:
                return True
            nb_n = lat_sub_planar_normal[nb_s]
            if (
                nb_n is not None
                and float(np.dot(n_cand, nb_n)) < _SCANBODY_FLAT_EDGE_COS
                and cand_z_s > 1e-6
                and lat_sub_planar_area[nb_s] >= sustained_area_floor
                and lat_sub_planar_rms[nb_s] <= max(p_tol, 0.02)
            ):
                c_lo = nb_z_min.get(nb_s)
                c_hi = nb_z_max.get(nb_s)
                if (
                    c_lo is not None
                    and c_hi is not None
                    and (c_hi - c_lo) >= 0.30 * cand_z_s
                    and c_len >= 0.30 * cand_z_s
                ):
                    return True

        # Bound the transition by cumulative surface area over a sustained
        # axial span, so subdividing a narrow fillet cannot hide a V-flank.
        if cand_z_s > 1e-6 and lat_sub_adj:
            # Preserve the former four 5%-area patches' physical envelope.
            # A short flank can have a fillet larger than one patch budget.
            patch_area_cap = max(sustained_area_floor, 0.05 * a_cand)
            strip_area_cap = 0.20 * a_cand
            min_ax_span = 0.30 * cand_z_s
            reached: dict[int, list[tuple[float, float, float]]] = {}
            bfs_q: list[tuple[int, float, float, float]] = []

            def enqueue_strip(sub: int, lo: float, hi: float, area: float) -> None:
                # A cycle can only shrink the interval and increase cost.
                # Keep distinct intervals for paths reaching different flanks.
                patch_area = float(lat_sub_raw_area[sub])
                total = area + patch_area
                if patch_area >= patch_area_cap or total >= strip_area_cap:
                    return
                spans = reached.setdefault(sub, [])
                if any(prev_lo <= lo and prev_hi >= hi and cost <= total for prev_lo, prev_hi, cost in spans):
                    return
                spans.append((lo, hi, total))
                bfs_q.append((sub, lo, hi, total))

            for nb_s, c_len in nb_z_len.items():
                c_lo = nb_z_min.get(nb_s)
                c_hi = nb_z_max.get(nb_s)
                if (
                    c_lo is not None
                    and c_hi is not None
                    and (c_hi - c_lo) >= min_ax_span
                    and c_len >= min_ax_span
                ):
                    enqueue_strip(nb_s, c_lo, c_hi, 0.0)

            q_head = 0
            while q_head < len(bfs_q):
                cur_s, z_lo, z_hi, area = bfs_q[q_head]
                q_head += 1
                for nxt_s, (p_lo, p_hi, p_len) in lat_sub_adj.get(cur_s, {}).items():
                    if nxt_s in cand_subs:
                        continue
                    ov_lo = z_lo if z_lo >= p_lo else p_lo
                    ov_hi = z_hi if z_hi <= p_hi else p_hi
                    if (ov_hi - ov_lo) < min_ax_span or p_len < min_ax_span:
                        continue
                    nxt_n = lat_sub_planar_normal[nxt_s]
                    if (
                        nxt_n is not None
                        and float(np.dot(n_cand, nxt_n)) < _SCANBODY_FLAT_EDGE_COS
                        and float(lat_sub_planar_area[nxt_s]) >= sustained_area_floor
                        and float(lat_sub_planar_rms[nxt_s]) <= max(p_tol, 0.02)
                    ):
                        return True
                    enqueue_strip(nxt_s, ov_lo, ov_hi, area)
        return False

    def _eval_bevel_comp(comp: np.ndarray) -> tuple[np.ndarray, float, float] | None:
        fit = _scanbody_fit_plane_cluster(comp, v_c, f, face_normals, face_areas)
        if fit is None:
            return None
        p_c, n_u, a_u, rms_u = fit
        # Enforce strict non-cap orientation and outward normal relative to post_center.
        if abs(float(np.dot(n_u, axis))) >= _SCANBODY_CAP_COS:
            return None
        if float(np.dot(n_u, p_c - center_c)) <= 0.0:
            return None
        mean_align = float(np.sum(face_areas[comp] * (face_normals[comp] @ n_u)) / a_u)
        if not math.isfinite(mean_align) or mean_align < _SCANBODY_OFFCYL_MEAN_COS:
            return None
        if abs(float(np.dot(n_u, axis))) <= _SCANBODY_LAT_SIN:
            n_perp = n_u - float(np.dot(n_u, axis)) * axis
            n_perp_nrm = float(np.linalg.norm(n_perp))
            if n_perp_nrm <= 1e-9:
                return None
            d_plane = float(np.dot(p_c - axis_pt_c, n_perp / n_perp_nrm))
            if not math.isfinite(d_plane) or d_plane <= 0.0 or d_plane >= recess_limit:
                return None
            # Reject coarse skipped-vertex cylinder chords whose vertices all sit on the outer cylinder rim.
            u_verts_c = np.unique(f[comp].ravel())
            vr_c = all_v_r_post[u_verts_c]
            if not bool(np.any(vr_c < recess_limit)) and d_plane >= skip_chord_min_d:
                return None
            # Reject smoothly curved oval cylinder walls: a lateral bevel without a sharp
            # lateral boundary crease (e.g. a filleted remeshed flat) must still have tightly
            # concentrated normals (n_rms <= 4 deg) AND genuine chord radial rise across the flat.
            comp_ang_deg = np.degrees(np.arccos(np.clip(face_normals[comp] @ n_u, -1.0, 1.0)))
            n_rms_deg = float(np.sqrt(np.average(comp_ang_deg ** 2, weights=face_areas[comp])))
            if not math.isfinite(n_rms_deg):
                return None
            if len(fa) > 0:
                in_c = np.zeros(len(f), dtype=bool)
                in_c[comp] = True
                bnd_e = in_c[fa] ^ in_c[fb]
                if bool(np.any(bnd_e)):
                    nb_faces = np.where(in_c[fa], fb, fa)[bnd_e]
                    lat_bnd_mask = non_cap_mask[nb_faces]
                    if bool(np.any(lat_bnd_mask)):
                        lat_bnd_dots = edge_dot[bnd_e][lat_bnd_mask]
                        lat_bnd_deg = np.degrees(np.arccos(np.clip(lat_bnd_dots, -1.0, 1.0)))
                        bnd_p90_deg = float(np.percentile(lat_bnd_deg, 90.0))
                        smooth_lim = max(_SCANBODY_BEVEL_SMOOTH_BND_MIN_DEG, 1.5 * cyl_step_deg)
                        if bnd_p90_deg < smooth_lim:
                            vr_span = float(np.max(vr_c) - np.min(vr_c))
                            min_chord_span = 0.40 * max(est_r - d_plane, recess_tol)
                            if n_rms_deg > _SCANBODY_BEVEL_OVAL_MAX_NRMS_DEG or vr_span < min_chord_span:
                                return None
                if _is_vetoed_by_sharp_axial_lat_flank(comp, n_u, a_u):
                    return None
        return n_u, a_u, rms_u

    bevel_candidates: list[tuple[np.ndarray, float, float]] = []
    for comp in bevel_comps:
        fit = _scanbody_fit_plane_cluster(comp, v_c, f, face_normals, face_areas)
        if fit is None:
            continue
        _, n_u, a_u, _ = fit
        mean_align = float(np.sum(face_areas[comp] * (face_normals[comp] @ n_u)) / a_u)
        if math.isfinite(mean_align) and mean_align >= _SCANBODY_OFFCYL_MEAN_COS:
            cand_res = _eval_bevel_comp(comp)
            if cand_res is not None:
                bevel_candidates.append(cand_res)
        elif len(fa) > 0:
            # Restrict <=2 deg sub-facet splitting strictly to coaxial wrap-around collar regions
            # (azimuthal span > 180 deg around post axis, e.g. commercial filleted scanbodies);
            # never split localized kinked V-bevel / wedge recesses (span <= 180 deg).
            comp_r_ok = r_all[comp] > 1e-9
            if int(np.sum(comp_r_ok)) >= 3:
                comp_rel = rel_all[comp][comp_r_ok]
                comp_angles = np.arctan2(comp_rel[:, 1], comp_rel[:, 0])
                comp_az_span_deg = 360.0 - _scanbody_max_azimuth_gap_deg(comp_angles)
            else:
                comp_az_span_deg = 0.0
            if comp_az_span_deg > 180.0:
                comp_mask = np.zeros(len(f), dtype=bool)
                comp_mask[comp] = True
                for is_lat_sub, sub_mask in (
                    (True, comp_mask & is_recessed_lat_face),
                    (False, comp_mask & is_oblique_face),
                ):
                    if not bool(np.any(sub_mask)):
                        continue
                    sub_comps = _scanbody_connected_components(
                        len(f), sub_mask, fa, fb, edge_dot >= _SCANBODY_FLAT_EDGE_COS
                    )
                    for sub_comp in sub_comps:
                        cand_res = _eval_bevel_comp(sub_comp)
                        if cand_res is not None:
                            bevel_candidates.append(cand_res)

    # Select winning bevel candidate deterministically (prefer largest passing; else largest overall),
    # and fail closed on ambiguous multi-flat ties (prevents SE(3) normal branch flips).
    passing_bevels = [
        c for c in bevel_candidates if math.isfinite(c[1]) and c[1] >= min_a and math.isfinite(c[2]) and c[2] <= p_tol
    ]
    chosen_bevel: tuple[np.ndarray, float, float] | None = None
    if passing_bevels:
        passing_bevels.sort(key=lambda c: (-c[1], c[2]))
        n_top, a_top, _ = passing_bevels[0]
        ambiguous_tie = any(
            math.isfinite(c[1])
            and math.isfinite(c[2])
            and c[2] <= p_tol
            and float(np.dot(n_top, c[0])) < _SCANBODY_FLAT_CONE_COS
            and c[1] >= 0.70 * a_top
            for c in bevel_candidates
        )
        if not ambiguous_tie:
            chosen_bevel = passing_bevels[0]
    elif bevel_candidates:
        bevel_candidates.sort(key=lambda c: (-c[1], c[2]))
        n_top, a_top, _ = bevel_candidates[0]
        ambiguous_tie = any(
            math.isfinite(c[1])
            and float(np.dot(n_top, c[0])) < _SCANBODY_FLAT_CONE_COS
            and c[1] >= 0.70 * a_top
            for c in bevel_candidates[1:]
        )
        if not ambiguous_tie:
            chosen_bevel = bevel_candidates[0]

    if chosen_bevel is None:
        flat_normal: tuple[float, float, float] | None = None
        flat_area = 0.0
        flat_rms: float | None = None
    else:
        n_b, flat_area, flat_rms = chosen_bevel
        flat_normal = (float(n_b[0]), float(n_b[1]), float(n_b[2]))

    radius_err = abs(est_r - exp_r)
    max_cyl_rms = min(max(r_tol, 1e-9), max(_SCANBODY_MAX_CYL_RMS_FRAC * est_r, _SCANBODY_MAX_CYL_RMS_FLOOR_MM))
    reasons_list: list[str] = []
    if not (math.isfinite(radius_err) and radius_err <= r_tol):
        reasons_list.append("post_radius_out_of_tolerance")
    if not (math.isfinite(cyl_rms) and cyl_rms <= max_cyl_rms):
        reasons_list.append("cylindrical_radial_rms_exceeded")
    if not (math.isfinite(est_h) and est_h >= min_h):
        reasons_list.append("post_height_below_minimum")
    if flat_rms is None:
        reasons_list.append("flat_bevel_not_detected")
    else:
        if not (math.isfinite(flat_area) and flat_area >= min_a):
            reasons_list.append("flat_bevel_area_below_minimum")
        if not (math.isfinite(flat_rms) and flat_rms <= p_tol):
            reasons_list.append("flat_bevel_planarity_exceeded")

    passed = len(reasons_list) == 0
    status = "PASS" if passed else "FAIL"

    return ScanbodyGeometryQC(
        n_vertices=int(len(v)),
        n_faces=int(len(f)),
        is_manifold=True,
        is_watertight=bool(topo.is_watertight),
        post_axis_lps=(float(axis[0]), float(axis[1]), float(axis[2])),
        post_center_lps=(float(center_lps[0]), float(center_lps[1]), float(center_lps[2])),
        estimated_post_radius_mm=est_r,
        radius_error_mm=radius_err,
        estimated_post_height_mm=est_h,
        cylindrical_radial_rms_mm=cyl_rms,
        flat_facet_normal_lps=flat_normal,
        flat_facet_area_mm2=float(flat_area),
        flat_facet_planarity_rms_mm=None if flat_rms is None else float(flat_rms),
        expected_post_radius_mm=exp_r,
        radius_tol_mm=r_tol,
        min_post_height_mm=min_h,
        min_flat_facet_area_mm2=min_a,
        flat_planarity_tol_mm=p_tol,
        status=status,
        passed=passed,
        reasons=tuple(reasons_list),
        review_status="draft_ai",
        requires_doctor_confirmation=True,
        frame="CBCT_LPS",
    )
