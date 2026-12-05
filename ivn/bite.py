"""F07 — Bite-scan upper-lower jaw rigid SE(3) alignment in CBCT_LPS (mm).

CURRENT STATUS: STUB ONLY for WP A3-04 (contract & phantom author role).
Implementation belongs to WP A3-05 after Neon cross-review (A3-04R) and Technical
Lead approval of this contract and ``tests/contracts/test_wp07c_bite.py``.

Core geometric, frame-algebra, and clinical-safety invariants:
1. **Canonical Coordinate Frame (``CBCT_LPS``, mm):**
   - All output transforms and geometric metrics are strictly in ``CBCT_LPS``
     (``+X = Left``, ``+Y = Posterior``, ``+Z = Superior``, units ``mm``).
   - LPS <-> RAS conversions belong exclusively in ``ivn.frames``; NEVER negate
     coordinates (``* -1``) or embed ``diag(-1, -1, 1, 1)`` outside ``ivn.frames``.
   - Every returned 4x4 transform MUST satisfy ``ivn.frames.assert_rigid``
     (proper orthogonal rotation ``det(R) = +1``, ``||R^T R - I|| <= tol``,
     bottom row ``[0, 0, 0, 1]``).

2. **Exact Frame Algebra:**
   - Upper arch input ``(upper_vertices, upper_faces)``:
     - When ``T_upper_to_cbct is None``, ``upper_vertices`` are already in
       ``CBCT_LPS`` (equivalent to ``I_4``).
     - When ``T_upper_to_cbct`` is supplied, it maps ``IOS_UPPER -> CBCT_LPS``
       (e.g. from ``ivn.reg.register_ios_to_cbct``) and MUST pass
       ``ivn.frames.assert_rigid`` (else raise ``BiteError``). Upper vertices in
       ``CBCT_LPS`` are ``p_upper_cbct = ivn.frames.apply(T_upper_to_cbct, upper_vertices)``.
   - Lower arch input ``(lower_vertices, lower_faces)`` starts in an arbitrary
     independent ``IOS_LOWER`` frame; ``T_lower_to_cbct`` maps
     ``IOS_LOWER -> CBCT_LPS``:
     ``p_lower_cbct = ivn.frames.apply(T_lower_to_cbct, lower_vertices)``.
   - Buccal bite scan input ``(bite_vertices, bite_faces)`` starts in an
     arbitrary independent ``IOS_BITE`` frame; ``T_bite_to_cbct`` maps
     ``IOS_BITE -> CBCT_LPS``:
     ``p_bite_cbct = ivn.frames.apply(T_bite_to_cbct, bite_vertices)``.
   - **Optional Buccal Anchor Pairs (``bite_anchors_upper``, ``bite_anchors_lower``):**
     - ``bite_anchors_upper``: optional 2-tuple
       ``(pts_bite_ios, pts_upper_in_upper_input_frame)`` where element 0 is a
       ``(K, 3)`` array in ``IOS_BITE`` (frame of ``bite_vertices``) and element 1
       is the corresponding ``(K, 3)`` array in the input frame of
       ``upper_vertices`` (``CBCT_LPS`` when ``T_upper_to_cbct is None``, or
       ``IOS_UPPER`` when ``T_upper_to_cbct`` is supplied).
     - ``bite_anchors_lower``: optional 2-tuple
       ``(pts_bite_ios, pts_lower_in_lower_input_frame)`` where element 0 is a
       ``(K, 3)`` array in ``IOS_BITE`` (frame of ``bite_vertices``) and element 1
       is the corresponding ``(K, 3)`` array in ``IOS_LOWER`` (frame of
       ``lower_vertices``).
   - **Equivariance:** Premultiplying ``lower_vertices`` by rigid ``M`` shifts
     ``T_lower_to_cbct`` to ``T_lower_to_cbct @ inv(M)``, leaving transformed
     points in ``CBCT_LPS`` invariant. Premultiplying ``bite_vertices`` by
     rigid ``B`` shifts ``T_bite_to_cbct`` to ``T_bite_to_cbct @ inv(B)``,
     leaving ``T_lower_to_cbct`` invariant.

3. **Zero Hardcoded Clinical Thresholds (``THAM_SO_MO``):**
   All acceptance tolerances, unit bounds, overlap cutoffs, scale bounds, and
   interpenetration limits MUST be supplied explicitly in :class:`BiteConfig`
   (NO default values in code). WP A3-05 MUST validate every field of
   ``BiteConfig`` fail-closed (rejecting ``bool``, ``NaN``, ``Inf``, negative, or
   out-of-range thresholds with :class:`BiteError`).

4. **Fail-Closed Validation & Safety Gates:**
   - **Input & Mesh QC validation (raise :class:`BiteError`):**
     - Non-``BiteConfig`` or invalid threshold values in ``config``.
     - Invalid or non-rigid ``T_upper_to_cbct``.
     - Corrupt, empty, non-finite (``NaN``/``Inf``), wrong-dtype (``bool``),
       out-of-bounds-index, degenerate-face, non-manifold, or wrong-unit meshes
       via ``ivn.mesh_qc.check_mesh`` and ``ivn.mesh_qc.check_units`` with
       caller-supplied ``config.min_unit_extent_mm`` and
       ``config.max_unit_extent_mm`` (applied to ``upper``, ``lower``, and ``bite``).
     - Malformed optional ``bite_anchors_upper`` / ``bite_anchors_lower`` pairs
       (non-2-tuple, ``bool`` dtype, non-finite, ``< 3`` points, or shape mismatch).
   - **Alignment Quality Gates (``passed=False`` with non-empty ``reasons``,
     or :class:`BiteError` when unrecoverable; NEVER ``passed=True``):**
     1. **Single-arch-only bite scan:** Bite overlaps only upper or only lower ->
        ``upper_overlap_ratio`` or ``lower_overlap_ratio`` fails minimum threshold.
     2. **Scale / unit mismatch (e.g. ``1.15x`` or ``0.85x``):** SE(3) only (no
        scaling permitted); isotropic scale deviation ``max(s, 1/s) - 1`` above
        ``config.max_scale_deviation`` or elevated residuals MUST fail closed.
     3. **Chiral mirror reflection (``det = -1``):** Negative unconstrained
        orthogonal determinant or non-fitting reflected geometry MUST fail closed;
        returned 4x4 matrices (if returned) MUST still satisfy ``assert_rigid``.
     4. **Insufficient overlap / tiny patch:** Low ``upper_overlap_ratio`` or
        ``lower_overlap_ratio`` fails closed.
     5. **Severe interpenetration / impossible collision or swapped patient bite:**
        After aligning upper and lower in ``CBCT_LPS``, ``interpenetration_mm``
        and ``occlusal_clearance_mm`` MUST be measured between the aligned upper
        and lower arches (delegating to ``ivn.crown.signed_distance_mesh_to_mesh``
        for closed watertight arches so clinical distance logic has a single
        canonical implementation, with explicit surface-normal check fallback if
        open IOS shells are passed). ``interpenetration_mm > config.max_interpenetration_mm``
        MUST fail closed even when both arch-to-bite residuals are near zero.
     6. **Missing / uncomputable metrics:** Any ``None``, ``NaN``, or ``Inf``
        required metric MUST fail the gate (``passed=False``), never defaulting
        to ``0.0`` or ``"safe"``.

5. **Non-Approval Governance:**
   - ``review_status`` MUST be ``"draft_ai"`` (matching ``ivn.review.ALLOWED``)
     and NEVER ``"approved"``.

6. **Python 3.9+ & Cross-Platform Compatibility:**
   - Uses ``from __future__ import annotations`` and standard frozen dataclasses
     without ``slots=True`` or ``kw_only=True`` (compatible with Python 3.9 /
     3D Slicer 5.8 and Windows x64 / macOS ARM64).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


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
        lower_overlap_ratio: Fraction ``[0, 1]`` of the aligned lower arch surface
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

    Contract for WP A3-05:
    - Validate ``config`` strictly (raise :class:`BiteError` on invalid thresholds).
    - Fail closed (``passed=False`` with descriptive ``reasons``) if ANY metric
      is ``None``, non-finite (``NaN``/``Inf``), ``bool``, or outside its
      caller-supplied threshold in ``config``:
      - ``upper_residual_mm > config.max_upper_residual_mm`` (or ``< 0``)
      - ``lower_residual_mm > config.max_lower_residual_mm`` (or ``< 0``)
      - ``upper_p95_residual_mm > config.max_upper_p95_residual_mm`` (or ``< 0``)
      - ``lower_p95_residual_mm > config.max_lower_p95_residual_mm`` (or ``< 0``)
      - ``upper_overlap_ratio < config.min_overlap_ratio_upper`` (or outside ``[0, 1]``)
      - ``lower_overlap_ratio < config.min_overlap_ratio_lower`` (or outside ``[0, 1]``)
      - symmetric scale deviation ``max(s, 1 / s) - 1.0 > config.max_scale_deviation``
        for either ``estimated_scale_upper`` or ``estimated_scale_lower`` (or ``<= 0``)
      - ``det_rotation_lower`` or ``det_rotation_bite`` not close to ``+1.0``
      - ``interpenetration_mm > config.max_interpenetration_mm`` (or ``< 0``)
    """
    raise NotImplementedError("WP A3-05 not implemented yet")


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
    """Align lower IOS arch into occlusion with upper IOS arch using a buccal bite scan.

    Contract for WP A3-05:
    - Validate ``config`` (strict :class:`BiteConfig`, zero defaults) and
      optional ``T_upper_to_cbct`` (``ivn.frames.assert_rigid``; ``None`` means
      ``upper_vertices`` are already in ``CBCT_LPS``).
    - Validate ``upper``, ``lower``, and ``bite`` meshes via
      ``ivn.mesh_qc.check_mesh`` and ``ivn.mesh_qc.check_units`` (using
      ``config.min_unit_extent_mm`` / ``config.max_unit_extent_mm``); raise
      :class:`BiteError` on any corrupt, empty, non-finite, degenerate,
      non-manifold, or wrong-unit mesh.
    - Validate optional ``bite_anchors_upper`` as
      ``(pts_bite_ios, pts_upper_in_upper_input_frame)`` and
      ``bite_anchors_lower`` as ``(pts_bite_ios, pts_lower_in_lower_input_frame)``
      when supplied (2-tuple of non-bool finite ``(K, 3)`` arrays, matching
      shapes, ``K >= 3`` -> else :class:`BiteError`); when ``None``, solve
      globally from surface geometry alone (must succeed across arbitrary
      non-axis-aligned SE(3) rotations and translations).
    - Estimate rigid SE(3) transforms ``T_bite_to_cbct`` and ``T_lower_to_cbct``
      (verified via ``ivn.frames.assert_rigid``) in ``CBCT_LPS`` (mm).
    - Compute per-arch residuals from aligned bite inliers to each closed arch
      surface (``upper_residual_mm``, ``lower_residual_mm``,
      ``upper_p95_residual_mm``, ``lower_p95_residual_mm``), arch overlap ratios
      (``upper_overlap_ratio``, ``lower_overlap_ratio``), isotropic surface scale
      ratios, chirality determinants, and upper-lower occlusal sanity
      (``interpenetration_mm``, ``occlusal_clearance_mm`` via
      ``ivn.crown.signed_distance_mesh_to_mesh`` on watertight arches or
      documented opposing-normal check on open IOS shells).
    - Evaluate all quality gates via :func:`evaluate_bite_gates` and return a
      :class:`BiteAlignmentResult` with ``review_status="draft_ai"`` and
      ``frame="CBCT_LPS"`` (never ``"approved"``).
    """
    raise NotImplementedError("WP A3-05 not implemented yet")
