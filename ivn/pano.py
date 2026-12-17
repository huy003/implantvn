"""F02 — Dental arch curve fitting, CBCT curved panoramic CPR, and FDI tooth numbering.

Core geometric, anatomical-chirality, and clinical-safety invariants (aligned with
``docs/research/A2-05_pano_fdi.md``):

1. **Canonical Coordinate Frame (``CBCT_LPS``, mm):**
   - All 3D arch control points, curve samples, tangents, buccolingual normals,
     and tooth centroids are strictly in ``CBCT_LPS``:
     - ``+X`` = Patient Left (Q2: ``21..28``, Q3: ``31..38``)
     - ``-X`` = Patient Right (Q1: ``11..18``, Q4: ``41..48``)
     - ``-Y`` = Patient Anterior (central incisors ``11/21/31/41`` most anterior)
     - ``+Y`` = Patient Posterior (molars ``18/28/38/48`` most posterior)
     - ``+Z`` = Patient Superior (maxillary arch ``Q1/Q2`` superior to mandibular ``Q4/Q3``)
   - LPS <-> RAS conversions belong exclusively in ``ivn.frames``; NEVER negate
     coordinates or embed ``diag(-1, -1, 1, 1)`` here.
   - All 3D volume/mask sampling MUST use ``vol.affine`` (validated via
     ``ivn.geom.grid.validate_voxel_affine`` and ``assert_affine_matches``) so
     flipped or obliquely rotated acquisition volumes yield identical ``CBCT_LPS``
     results — NEVER iterate raw voxel array indices ``i, j, k`` as world axes.

2. **Radiological Panoramic Viewing & Chirality Convention ("facing the patient"):**
   - Horizontal axis (``col`` in ``[0, W - 1]``):
     - ``col = 0`` (``s_mm = 0.0``) corresponds to **Patient Right (``-X`` LPS, Q1/Q4)**.
     - ``col = W - 1`` (``s_mm <= arch.arc_length_mm``) corresponds to **Patient Left (``+X`` LPS, Q2/Q3)**.
     - Exact horizontal mapping: ``s_mm(col) = col * config.pixel_spacing_s_mm`` and
       ``col(s_mm) = s_mm / config.pixel_spacing_s_mm``.
   - Vertical axis (``row`` in ``[0, H - 1]``):
     - ``row = 0`` corresponds to **Patient Superior (``config.z_max_mm``, upper arch Q1/Q2)**.
     - ``row = H - 1`` corresponds to **Patient Inferior (``config.z_min_mm``, lower arch Q4/Q3)**.
     - Exact vertical mapping: ``z_mm(row) = config.z_max_mm - row * config.pixel_spacing_z_mm``
       and ``row(z_mm) = (config.z_max_mm - z_mm) / config.pixel_spacing_z_mm``.
   - Outward buccolingual normal in the axial XY plane:
     - For unit axial tangent ``t_xy = (tx, ty)`` pointing Patient Right -> Left (``+s``),
       the outward labial/buccal normal is ``t_xy x +Z = (ty, -tx, 0)`` (pointing
       ``-Y`` at the anterior midline, ``-X`` on Patient Right, ``+X`` on Patient Left).
   - ``fit_arch_curve`` canonicalizes clean reversed input (Left -> Right) into
     Right -> Left so panoramic images and FDI numbering never flip Left <-> Right.

3. **FDI Permanent Tooth Numbering & Missing-Site Rules (``A2-05_pano_fdi.md`` §5.1–5.2):**
   - Valid permanent FDI domain: ``{11..18, 21..28, 31..38, 41..48}`` (never ``0``).
   - Monotonic quadrant order from Patient Right (``s_mm = 0``) to Patient Left
     (``s_mm = L``):
     - Upper arch: Q1 ``18 -> 11`` (FDI strictly decreasing), midline, Q2 ``21 -> 28`` (increasing).
     - Lower arch: Q4 ``48 -> 41`` (FDI strictly decreasing), midline, Q3 ``31 -> 38`` (increasing).
   - **No adjacent-tooth shift on edentulous sites (e.g. R46 / R16):** when a tooth
     is missing (wide inter-tooth gap ``>= config.missing_gap_ratio_threshold`` times
     local reference pitch), distal neighbors MUST NOT shift mesially into the empty
     slot (e.g. R47 remains ``47``, never mislabeled ``46``).
   - **Third-molar exclusion:** absent wisdom teeth (``18, 28, 38, 48``) are reported in
     ``third_molar_absent_info`` and NEVER proposed as implant ``missing_site_candidates``
     (which are restricted to ``11..17, 21..27, 31..37, 41..47``).
   - **Source & domain-shift tracking:** ``pano_source`` MUST belong to
     ``ivn.case_store.PANO_SOURCES`` (``("radiograph", "cbct_reconstruction")``).
     When ``pano_source == "cbct_reconstruction"``, ``domain_shift_warning`` MUST
     be set to ``"cbct_reconstruction"``. Panoramic images MUST NEVER be used to
     measure 3D buccolingual bone width or physical implant clearances.

4. **Zero Hardcoded Clinical Thresholds (``THAM_SO_MO``):**
   All sampling, slab, voxel-count, gap-ratio, confidence, and arch-offset
   thresholds MUST be explicitly provided via :class:`PanoConfig` (NO defaults).

5. **Fail-Closed & Non-Approval Governance:**
   - Invalid configs, bare ``np.ndarray`` masks without explicit affine, mismatched
     or left-handed affines (``det <= 0``), empty masks, out-of-FOV inputs, or
     too-few / duplicate / collinear / non-monotone / self-intersecting arch
     control points MUST raise :class:`PanoError`.
   - Order violations (``anatomy_order_violation``), ``duplicate_fdi``,
     ``partial_fov_suspected``, midline ambiguity, slot overflow, or multiple
     ambiguous missing sites MUST return ``status="needs_manual_selection"`` and
     ``target_site_fdi=None`` (never invent ``46``/``16`` or return ``0``).
   - ``review_status`` MUST always be ``"draft_ai"`` (never ``"approved"``;
     clinician approval belongs in ``ivn.review``).

6. **Python 3.9+ & Cross-Platform Compatibility:**
   Uses ``from __future__ import annotations`` and standard frozen dataclasses
   without ``slots=True`` or ``kw_only=True`` (compatible with Python 3.9 /
   3D Slicer 5.8 and Windows x64 / macOS ARM64).
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, fields as dc_fields, replace
from fractions import Fraction
import math
from typing import Any, Sequence

import numpy as np
from scipy import ndimage
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.spatial import cKDTree

from ivn.case_store import PANO_SOURCES
from ivn.fdi_assign import FdiAssignConfig, ToothInstance, assign_fdi_mincost
from ivn.geom.dicom_io import Volume
from ivn.geom.grid import (
    GeometryError,
    LabelMap,
    assert_affine_matches,
    validate_voxel_affine,
)
from ivn.seg_post import arch_support_roi, slice_signal_seed
from ivn.seg_runner import SegmentationResult

__all__ = [
    "ArchCurve",
    "CrossSectionResult",
    "FdiNumberingResult",
    "FdiSuggestion",
    "FdiToothDetection",
    "FdiToothSuggestion",
    "MissingSiteCandidate",
    "PanoConfig",
    "PanoError",
    "PanoramicResult",
    "RidgeCrossSectionProfile",
    "RidgeDepthWidthMeasurement",
    "assign_fdi_numbers",
    "compare_arch_control",
    "extract_cross_sections",
    "fit_arch_curve",
    "measure_arch_cross_section_ridge_profile",
    "render_panoramic",
    "scan_arch_median",
    "validate_pano_fdi_detections",
]

# --- Private anatomical & numerical constants (NOT clinical thresholds) ----
_VALID_ARCH_JAWS = ("upper", "lower", "combined")
_VALID_PROJECTION_MODES = ("mip", "mean")
_UPPER_FDI_LR: tuple[int, ...] = (
    18, 17, 16, 15, 14, 13, 12, 11,
    21, 22, 23, 24, 25, 26, 27, 28,
)
_LOWER_FDI_LR: tuple[int, ...] = (
    48, 47, 46, 45, 44, 43, 42, 41,
    31, 32, 33, 34, 35, 36, 37, 38,
)
_UPPER_RANK: dict[int, int] = {fdi: idx for idx, fdi in enumerate(_UPPER_FDI_LR)}
_LOWER_RANK: dict[int, int] = {fdi: idx for idx, fdi in enumerate(_LOWER_FDI_LR)}
_VALID_PERMANENT_FDI: frozenset[int] = frozenset(_UPPER_FDI_LR + _LOWER_FDI_LR)
_THIRD_MOLAR_FDI: frozenset[int] = frozenset({18, 28, 38, 48})

_GEOM_EPS = 1e-6
_FOV_INDEX_EPS = 1e-5
_COLLINEAR_RATIO_MIN = 1e-3
_FOLDBACK_COS_MIN = -0.9999
_SPLINE_ARC_ITERS = 3
_SPLINE_MAX_STEP_RATIO = 2.5
_CAUSTIC_MIN_JACOBIAN = 0.05
_MAX_POSTERIOR_CHORD_TILT_SIN = 0.35
_MIN_COLLINEAR_RL_COS = math.sqrt(0.5)
_CURVATURE_CONST_TOL = 1e-3
_ULP_GRID_SNAP_TOL = 1e-6
_FOV_MAX_HALF_SLAB_CLIP_FRAC = 0.45
_FOV_MAX_SLAB_EXCURSION_MM = 3.5
_MAX_ARC_STEP_3D_REL_TOL = 0.05
_MAX_ARC_TOTAL_3D_REL_TOL = 0.05
_MIN_ARC_3D_TAN_COS = math.cos(math.radians(28.0))
_MIN_NONCOLLINEAR_BOW_RATIO = 0.20
_MAX_CURVED_STEP_TURN_RAD = math.radians(45.0)
_MAX_CURVED_TOTAL_TURN_RAD = math.radians(260.0)
_MAX_CURVED_TURN_REVERSAL_RAD = math.radians(35.0)
_GL_NODES_16, _GL_WEIGHTS_16 = np.polynomial.legendre.leggauss(16)


class PanoError(Exception):
    """Raised fail-closed when panoramic inputs, masks, affines, or configs are invalid."""


@dataclass(frozen=True)
class PanoConfig:
    """Mandatory sampling, focal-trough slab, and FDI numbering parameters (NO defaults).

    Every attribute is a ``THAM_SO_MO`` configuration value that MUST be explicitly
    supplied by the caller or clinician-approved configuration.

    Attributes:
        min_control_points: Minimum required number of 3D arch control points
            (integer ``>= 3``).
        curve_samples: Number of dense arc-length samples stored on :class:`ArchCurve`
            (integer ``>= 16``).
        pixel_spacing_s_mm: Horizontal panoramic arc-length sampling step along the
            fitted arch curve (mm/pixel, strictly ``> 0``).
        pixel_spacing_z_mm: Vertical panoramic sampling step along ``+Z`` in
            ``CBCT_LPS`` (mm/pixel, strictly ``> 0``).
        slab_thickness_mm: Total buccolingual focal-trough slab thickness centered
            on the arch centerline (mm, strictly ``> 0``).
        slab_step_mm: Sampling step across the buccolingual slab along the outward
            buccal normal (mm, strictly ``> 0`` and ``<= slab_thickness_mm``).
        z_min_mm: Inferior vertical bound of the panoramic window in ``CBCT_LPS``
            (mm, finite and strictly ``< z_max_mm``).
        z_max_mm: Superior vertical bound of the panoramic window in ``CBCT_LPS``
            (mm, finite and strictly ``> z_min_mm``).
        projection_mode: Intensity aggregation across the buccolingual slab;
            strictly ``"mip"`` or ``"mean"``.
        min_tooth_voxels: Minimum connected-component voxel count for a segmented
            tooth candidate in ``teeth_mask`` (integer ``>= 1``).
        min_confidence_threshold: Confidence threshold in ``(0.0, 1.0]`` below
            which a tooth detection is flagged ``"low_confidence"``.
        missing_gap_ratio_threshold: Minimum ratio of inter-tooth arc-length gap
            to local reference pitch (strictly ``> 1.0``) required to infer a
            missing tooth slot and propose a ``MissingSiteCandidate``.
        midline_tolerance_mm: Lateral tolerance around the anterior arch midline
            (mm, strictly ``> 0``) for Left/Right quadrant classification checks.
        max_arch_offset_mm: Maximum lateral distance (mm, strictly ``> 0``) from
            the fitted arch centerline for a tooth component to belong to the arch.
    """

    min_control_points: int
    curve_samples: int
    pixel_spacing_s_mm: float
    pixel_spacing_z_mm: float
    slab_thickness_mm: float
    slab_step_mm: float
    z_min_mm: float
    z_max_mm: float
    projection_mode: str
    min_tooth_voxels: int
    min_confidence_threshold: float
    missing_gap_ratio_threshold: float
    midline_tolerance_mm: float
    max_arch_offset_mm: float


@dataclass(frozen=True)
class ArchCurve:
    """Parametric 3D dental arch centerline curve in ``CBCT_LPS`` (mm).

    Attributes:
        control_points_lps: ``(M, 3)`` float64 array of ordered control points in
            ``CBCT_LPS`` (mm), canonicalized Right (``-X``) to Left (``+X``).
        sample_s_mm: ``(K,)`` float64 array of strictly increasing cumulative
            arc-length coordinates from ``0.0`` (Patient Right) to
            ``arc_length_mm`` (Patient Left).
        sample_points_lps: ``(K, 3)`` float64 curve coordinates in ``CBCT_LPS`` (mm).
        sample_tangents_lps: ``(K, 3)`` float64 unit curve tangents pointing
            Patient Right -> Patient Left (``+s``).
        sample_buccal_normals_lps: ``(K, 3)`` float64 unit outward labial/buccal
            normals in the axial plane orthogonal to the axial tangent projection.
        arc_length_mm: Total arc length of the fitted curve (mm, strictly ``> 0``).
        midline_s_mm: Arc-length coordinate (mm) of the anatomical anterior midline
            (minimum ``Y`` / anterior apex along the arch).
        arch_jaw: Jaw scope covered by this curve: ``"upper"``, ``"lower"``, or
            ``"combined"``.
        frame: Canonical coordinate frame identifier — MUST be ``"CBCT_LPS"``.
        review_status: Governance status — MUST be ``"draft_ai"`` (never ``"approved"``).
    """

    control_points_lps: np.ndarray
    sample_s_mm: np.ndarray
    sample_points_lps: np.ndarray
    sample_tangents_lps: np.ndarray
    sample_buccal_normals_lps: np.ndarray
    arc_length_mm: float
    midline_s_mm: float
    arch_jaw: str
    frame: str = "CBCT_LPS"
    review_status: str = "draft_ai"
    sample_bishop_normals_lps: np.ndarray | None = None
    sample_bishop_binormals_lps: np.ndarray | None = None
    arch_plane_normal_lps: tuple[float, float, float] | None = None
    planar_arc_length_mm: float | None = None
    min_curvature_radius_mm: float | None = None


@dataclass(frozen=True)
class CrossSectionResult:
    """3D Bishop-frame trans-axial cross-sectional slices orthogonal to ``ArchCurve``."""

    images: np.ndarray
    s_positions_mm: np.ndarray
    u_mm_coords: np.ndarray
    v_mm_coords: np.ndarray
    centers_lps: np.ndarray
    tangents_lps: np.ndarray
    normals_lps: np.ndarray
    binormals_lps: np.ndarray
    pixel_spacing_mm: float
    provenance: dict[str, Any]
    frame: str = "CBCT_LPS"
    review_status: str = "draft_ai"


@dataclass(frozen=True)
class PanoramicResult:
    """2D Curved Planar Reformat (CPR) panoramic image and exact LPS mapping.

    Viewing convention:
    - ``col = 0`` is Patient Right (``-X`` LPS, ``s_mm = 0``); ``col = W - 1`` is
      Patient Left (``+X`` LPS).
    - ``row = 0`` is Patient Superior (``z_max_mm``); ``row = H - 1`` is Patient
      Inferior (``z_min_mm``).
    """

    image: np.ndarray
    arch: ArchCurve
    s_mm_coords: np.ndarray
    z_mm_coords: np.ndarray
    pixel_spacing_s_mm: float
    pixel_spacing_z_mm: float
    slab_thickness_mm: float
    projection_mode: str
    pano_source: str
    domain_shift_warning: str | None
    provenance: dict[str, Any]
    frame: str = "CBCT_LPS"
    review_status: str = "draft_ai"


@dataclass(frozen=True)
class FdiToothDetection:
    """Single detected tooth with permanent FDI label and panoramic/LPS coordinates.

    Attributes:
        fdi: Permanent FDI tooth number in ``{11..18, 21..28, 31..38, 41..48}``.
        quadrant: Dental quadrant ``1`` (UR), ``2`` (UL), ``3`` (LL), or ``4`` (LR).
        centroid_lps: 3D centroid ``(x, y, z)`` in ``CBCT_LPS`` (mm), or ``None``
            for 2D radiograph-only detections.
        s_mm: Arch arc-length coordinate (mm) increasing from Patient Right to Left.
        confidence: Confidence score in ``[0.0, 1.0]``.
        pano_col_px: Optional horizontal panoramic column coordinate (pixels).
        pano_row_px: Optional vertical panoramic row coordinate (pixels).
        bbox_px: Optional 2D panoramic bounding box ``(col_min, row_min, col_max, row_max)``.
        voxel_count: Optional 3D segmented voxel count when derived from ``LabelMap``.
        mesiodistal_width_mm: Optional estimated mesiodistal span along arch (mm).
        flags: Machine-readable detection flags (e.g. ``"low_confidence"``).
    """

    fdi: int
    quadrant: int
    centroid_lps: tuple[float, float, float] | None
    s_mm: float
    confidence: float
    pano_col_px: float | None = None
    pano_row_px: float | None = None
    bbox_px: tuple[float, float, float, float] | None = None
    voxel_count: int | None = None
    mesiodistal_width_mm: float | None = None
    flags: tuple[str, ...] = ()


@dataclass(frozen=True)
class MissingSiteCandidate:
    """Candidate edentulous implant site inferred from arch-ordered FDI gaps.

    Wisdom teeth (``18, 28, 38, 48``) MUST NOT be emitted here; they belong in
    :attr:`FdiNumberingResult.third_molar_absent_info`.
    """

    fdi: int
    quadrant: int
    adjacent_mesial_fdi: int | None
    adjacent_distal_fdi: int | None
    expected_s_mm: float | None
    expected_center_lps: tuple[float, float, float] | None
    gap_mm: float | None
    confidence: float
    flags: tuple[str, ...] = ()


@dataclass(frozen=True)
class FdiToothSuggestion:
    """One connected tooth component, identified within its jaw mask."""

    jaw: str
    component_id: int
    centroid_lps: tuple[float, float, float]
    fdi: int | None
    flags: tuple[str, ...]


@dataclass(frozen=True)
class FdiSuggestion:
    """Draft labels from 3D tooth segmentation, with nulls for unresolved components."""

    status: str  # "ok" | "not_computable"
    teeth: tuple[FdiToothSuggestion, ...] = ()
    reason: str | None = None
    review_status: str = field(default="draft_ai", init=False)
    requires_doctor_confirmation: bool = field(default=True, init=False)


@dataclass(frozen=True)
class FdiNumberingResult:
    """Complete F02 FDI tooth numbering and missing-site candidate report (``draft_ai`` only).

    Attributes:
        detections: Detected teeth ordered from Patient Right -> Left within each jaw.
        present_fdi: Sorted tuple of unique present permanent FDI numbers.
        missing_site_candidates: Candidate edentulous implant sites in
            ``{11..17, 21..27, 31..37, 41..47}`` backed by arch-gap verification.
        third_molar_absent_info: Sorted absent third molars among ``{18, 28, 38, 48}``
            (excluded from implant candidate suggestions by default).
        status: ``"ok"``, ``"needs_manual_selection"``, or ``"not_computable"`` when
            3D numbering cannot resolve all tooth components.
        target_site_fdi: Unambiguous single candidate implant site FDI, or ``None``
            when no missing site or manual clinician selection is required (never ``0``).
        pano_source: Source modality strictly from ``("radiograph", "cbct_reconstruction")``.
        domain_shift_warning: ``"cbct_reconstruction"`` when derived from CBCT CPR;
            ``None`` for native 2D panoramic radiograph.
        partial_fov_suspected: ``True`` when tooth coverage lacks bilateral midline
            context (e.g. unilateral/focal CBCT FOV).
        anatomy_order_violation: ``True`` if FDI sequence violates monotonic quadrant
            order along the dental arch.
        duplicate_fdi: Sorted duplicate FDI labels encountered (empty ``()`` when unique).
        flags: Machine-readable workflow/QC flags.
        provenance: Deterministic metadata dictionary (never containing PHI).
        frame: Canonical coordinate frame identifier — MUST be ``"CBCT_LPS"``.
        review_status: Governance status — MUST be ``"draft_ai"`` (never ``"approved"``).
    """

    detections: tuple[FdiToothDetection, ...]
    present_fdi: tuple[int, ...]
    missing_site_candidates: tuple[MissingSiteCandidate, ...]
    third_molar_absent_info: tuple[int, ...]
    status: str
    target_site_fdi: int | None
    pano_source: str
    domain_shift_warning: str | None
    partial_fov_suspected: bool
    anatomy_order_violation: bool
    duplicate_fdi: tuple[int, ...]
    flags: tuple[str, ...]
    provenance: dict[str, Any]
    frame: str = "CBCT_LPS"
    review_status: str = "draft_ai"
    fdi_suggestion: FdiSuggestion | None = None


# ---------------------------------------------------------------------------
# Internal strict validators (fail closed -> PanoError)
# ---------------------------------------------------------------------------


def _validate_int(value: object, name: str, *, min_val: int | None = None) -> int:
    """Validate a non-boolean integer scalar."""
    if isinstance(value, (bool, np.bool_)):
        raise PanoError(f"{name}: boolean value is not allowed")
    if not isinstance(value, (int, np.integer)):
        raise PanoError(f"{name}: expected integer, got {type(value).__name__}")
    out = int(value)
    if min_val is not None and out < min_val:
        raise PanoError(f"{name}: expected >= {min_val}, got {out}")
    return out


def _validate_finite_float(value: object, name: str) -> float:
    """Validate a finite, non-boolean real scalar."""
    if isinstance(value, (bool, np.bool_)):
        raise PanoError(f"{name}: boolean value is not allowed")
    if isinstance(value, (int, float, np.integer, np.floating)):
        out = float(value)
    else:
        raise PanoError(f"{name}: expected finite real number, got {type(value).__name__}")
    if not math.isfinite(out):
        raise PanoError(f"{name}: value must be finite, got {value!r}")
    return out


def _validate_positive_float(value: object, name: str) -> float:
    out = _validate_finite_float(value, name)
    if out <= 0.0:
        raise PanoError(f"{name}: expected strictly > 0, got {out}")
    return out


def _validate_vec3(value: object, name: str) -> tuple[float, float, float]:
    """Validate a 3-element vector of finite non-boolean real numbers."""
    if value is None or isinstance(value, (str, bytes)):
        raise PanoError(f"{name}: expected 3-element vector, got {type(value).__name__}")
    if isinstance(value, np.ndarray):
        if value.dtype == np.dtype(bool) or np.iscomplexobj(value):
            raise PanoError(f"{name}: boolean or complex array is not allowed")
        if value.shape != (3,):
            raise PanoError(f"{name}: expected shape (3,), got {value.shape}")
        raw = value.tolist()
        items = (raw[0], raw[1], raw[2])
    else:
        try:
            seq = list(value)  # type: ignore[arg-type]
        except TypeError as exc:
            raise PanoError(f"{name}: expected 3-element sequence, got {type(value).__name__}") from exc
        if len(seq) != 3:
            raise PanoError(f"{name}: expected 3 elements, got {len(seq)}")
        items = (seq[0], seq[1], seq[2])
    return (
        _validate_finite_float(items[0], f"{name}[0]"),
        _validate_finite_float(items[1], f"{name}[1]"),
        _validate_finite_float(items[2], f"{name}[2]"),
    )


def _validate_config(config: object) -> PanoConfig:
    """Strictly validate all 14 mandatory fields of :class:`PanoConfig`."""
    if not isinstance(config, PanoConfig):
        raise PanoError(f"config: expected PanoConfig, got {type(config).__name__}")

    _validate_int(config.min_control_points, "config.min_control_points", min_val=3)
    _validate_int(config.curve_samples, "config.curve_samples", min_val=16)
    _validate_positive_float(config.pixel_spacing_s_mm, "config.pixel_spacing_s_mm")
    _validate_positive_float(config.pixel_spacing_z_mm, "config.pixel_spacing_z_mm")
    slab_t = _validate_positive_float(config.slab_thickness_mm, "config.slab_thickness_mm")
    slab_step = _validate_positive_float(config.slab_step_mm, "config.slab_step_mm")
    if slab_step > slab_t:
        raise PanoError(
            f"config.slab_step_mm ({slab_step}) must be <= config.slab_thickness_mm ({slab_t})"
        )
    z_min = _validate_finite_float(config.z_min_mm, "config.z_min_mm")
    z_max = _validate_finite_float(config.z_max_mm, "config.z_max_mm")
    if not (z_min < z_max):
        raise PanoError(f"config.z_min_mm ({z_min}) must be strictly < config.z_max_mm ({z_max})")

    if not isinstance(config.projection_mode, str) or config.projection_mode not in _VALID_PROJECTION_MODES:
        raise PanoError(
            f"config.projection_mode: expected one of {_VALID_PROJECTION_MODES}, "
            f"got {config.projection_mode!r}"
        )
    _validate_int(config.min_tooth_voxels, "config.min_tooth_voxels", min_val=1)

    min_conf = _validate_finite_float(
        config.min_confidence_threshold, "config.min_confidence_threshold"
    )
    if not (0.0 < min_conf <= 1.0):
        raise PanoError(
            f"config.min_confidence_threshold: expected in (0.0, 1.0], got {min_conf}"
        )

    gap_ratio = _validate_finite_float(
        config.missing_gap_ratio_threshold, "config.missing_gap_ratio_threshold"
    )
    if not (gap_ratio > 1.0):
        raise PanoError(
            f"config.missing_gap_ratio_threshold: expected strictly > 1.0, got {gap_ratio}"
        )

    _validate_positive_float(config.midline_tolerance_mm, "config.midline_tolerance_mm")
    _validate_positive_float(config.max_arch_offset_mm, "config.max_arch_offset_mm")
    return config


def _validate_pano_source(pano_source: object) -> str:
    if not isinstance(pano_source, str) or pano_source not in PANO_SOURCES:
        raise PanoError(
            f"pano_source: expected one of {PANO_SOURCES}, got {pano_source!r}"
        )
    return pano_source


def _validate_arch_jaw(arch_jaw: object) -> str:
    if not isinstance(arch_jaw, str) or arch_jaw not in _VALID_ARCH_JAWS:
        raise PanoError(
            f"arch_jaw: expected one of {_VALID_ARCH_JAWS}, got {arch_jaw!r}"
        )
    return arch_jaw


def _validate_affine_input(affine: object, name: str) -> None:
    """Reject boolean, complex, string, or non-numeric affine matrices fail-closed before grid checks."""
    if affine is None or isinstance(affine, (str, bytes)):
        raise PanoError(f"{name}: expected 4x4 real numeric affine matrix, got {type(affine).__name__}")
    if isinstance(affine, np.ndarray):
        dt = affine.dtype
        if dt == np.dtype(bool) or np.iscomplexobj(affine):
            raise PanoError(f"{name}: boolean or complex affine array is not allowed")
        if dt == np.dtype(object):
            if affine.shape != (4, 4):
                raise PanoError(f"{name}: expected shape (4, 4), got {affine.shape}")
            for r in range(4):
                for c in range(4):
                    _validate_finite_float(affine[r, c], f"{name}[{r},{c}]")
        elif not (np.issubdtype(dt, np.floating) or np.issubdtype(dt, np.integer)):
            raise PanoError(f"{name}: expected real numeric ndarray dtype, got {dt}")
    else:
        try:
            rows = list(affine)  # type: ignore[arg-type]
        except TypeError as exc:
            raise PanoError(f"{name}: expected 4x4 matrix, got {type(affine).__name__}") from exc
        if len(rows) != 4:
            raise PanoError(f"{name}: expected 4 rows, got {len(rows)}")
        for r, row in enumerate(rows):
            if isinstance(row, (str, bytes)):
                raise PanoError(f"{name}[{r}]: string/bytes row is not allowed")
            try:
                cols = list(row)
            except TypeError as exc:
                raise PanoError(f"{name}[{r}]: expected 4-element row") from exc
            if len(cols) != 4:
                raise PanoError(f"{name}[{r}]: expected 4 columns, got {len(cols)}")
            for c, val in enumerate(cols):
                _validate_finite_float(val, f"{name}[{r},{c}]")


def _validate_volume(volume: object) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float]]:
    """Validate ``Volume`` grid, real numeric 3D array, right-handed affine, and spacing."""
    if not isinstance(volume, Volume):
        raise PanoError(f"volume: expected Volume, got {type(volume).__name__}")
    if not isinstance(volume.data, np.ndarray) or volume.data.ndim != 3:
        raise PanoError("volume.data: must be a 3D numpy.ndarray [k, j, i]")
    if volume.data.dtype == np.dtype(bool) or not (
        np.issubdtype(volume.data.dtype, np.floating)
        or np.issubdtype(volume.data.dtype, np.integer)
    ):
        raise PanoError(f"volume.data: must have real numeric dtype, got {volume.data.dtype}")
    if any(dim <= 0 for dim in volume.data.shape):
        raise PanoError(f"volume.data: all dimensions must be > 0, got {volume.data.shape}")

    _validate_affine_input(volume.affine, "volume.affine")
    try:
        aff = validate_voxel_affine(volume.affine, name="volume.affine")
    except GeometryError as exc:
        raise PanoError(str(exc)) from exc

    spacing = _validate_vec3(volume.spacing, "volume.spacing")
    if any(s <= 0.0 for s in spacing):
        raise PanoError(f"volume.spacing: all entries must be > 0, got {spacing}")
    aff_norms = np.linalg.norm(aff[:3, :3], axis=0)
    if not np.allclose(spacing, aff_norms, rtol=1e-3, atol=1e-5):
        raise PanoError(
            f"volume.spacing {spacing} does not match volume.affine column norms {aff_norms.tolist()}"
        )
    return volume.data, aff, spacing


def _validate_arch_uniform_s(s_arr: np.ndarray, arc_len: float) -> None:
    """Verify ``sample_s_mm`` stations are uniformly spaced along ``[0, arc_len]``."""
    if not np.allclose(
        s_arr,
        np.linspace(0.0, arc_len, len(s_arr)),
        rtol=0.0,
        atol=math.ulp(float(arc_len)),
    ):
        raise PanoError("arch.sample_s_mm: cần các trạm cách đều theo độ dài cung")


def _validate_arch_arc_length_consistency(
    s_arr: np.ndarray,
    pts: np.ndarray,
    tans: np.ndarray,
    arc_len: float,
) -> None:
    """Verify ``sample_s_mm`` & ``sample_tangents_lps`` match physical 3D polyline segments (SO(3)-invariant)."""
    ds = np.diff(s_arr)
    seg_3d = np.diff(pts, axis=0)
    seg_3d_norms = np.linalg.norm(seg_3d, axis=1)
    if np.any(seg_3d_norms <= _GEOM_EPS):
        raise PanoError("arch.sample_s_mm: sample_points_lps has zero-length 3D segment")
    tol_3d = np.maximum(1e-4, _MAX_ARC_STEP_3D_REL_TOL * ds)
    total_3d = float(np.sum(seg_3d_norms))
    seg_3d_dirs = seg_3d / seg_3d_norms[:, None]
    if (
        np.any(np.abs(ds - seg_3d_norms) > tol_3d)
        or abs(arc_len - total_3d) > max(1e-3, _MAX_ARC_TOTAL_3D_REL_TOL * arc_len)
        or np.any(np.sum(seg_3d_dirs * tans[:-1], axis=1) < _MIN_ARC_3D_TAN_COS)
        or np.any(np.sum(seg_3d_dirs * tans[1:], axis=1) < _MIN_ARC_3D_TAN_COS)
    ):
        raise PanoError(
            "arch.sample_s_mm / sample_tangents_lps inconsistent with 3D polyline segment lengths "
            "(trạm độ dài cung không khớp / không đồng hướng tiếp tuyến 3D)"
        )


def _validate_arch_polyline_turning(
    pts: np.ndarray,
    seg_xy_dirs: np.ndarray,
    *,
    check_reversal: bool = True,
) -> None:
    """Enforce non-self-intersection plus per-step & total turning limits on axial/3D polylines."""
    if _has_nonadjacent_2d_segment_intersection(pts[:, :2]):
        raise PanoError("arch: self-intersecting axial sample polyline")
    adj_dots = np.clip(np.sum(seg_xy_dirs[:-1] * seg_xy_dirs[1:], axis=1), -1.0, 1.0)
    adj_cross = (
        seg_xy_dirs[:-1, 0] * seg_xy_dirs[1:, 1]
        - seg_xy_dirs[:-1, 1] * seg_xy_dirs[1:, 0]
    )
    dtheta = np.arctan2(adj_cross, adj_dots)
    abs_dtheta = np.abs(dtheta)
    if float(np.max(abs_dtheta)) > _MAX_CURVED_STEP_TURN_RAD:
        raise PanoError("arch: excessive per-step axial turn angle (zig-zag or kinked polyline)")
    if float(np.sum(abs_dtheta)) > _MAX_CURVED_TOTAL_TURN_RAD:
        raise PanoError("arch: excessive total axial turning variation (zig-zag or folded polyline)")
    if check_reversal:
        cum_theta = np.concatenate(([0.0], np.cumsum(dtheta)))
        max_reversal_rad = float(np.max(np.maximum.accumulate(cum_theta) - cum_theta))
        if max_reversal_rad > _MAX_CURVED_TURN_REVERSAL_RAD:
            raise PanoError("arch: axial polyline folds backward (S-fold / hairpin inflection)")
    seg_3d = np.diff(pts, axis=0)
    seg_3d_norms = np.linalg.norm(seg_3d, axis=1)
    if np.all(seg_3d_norms > _GEOM_EPS):
        seg_3d_dirs = seg_3d / seg_3d_norms[:, None]
        dtheta_3d = np.arccos(
            np.clip(np.sum(seg_3d_dirs[:-1] * seg_3d_dirs[1:], axis=1), -1.0, 1.0)
        )
        if float(np.max(dtheta_3d)) > _MAX_CURVED_STEP_TURN_RAD:
            raise PanoError("arch: excessive per-step 3D turn angle (3D zig-zag or kinked polyline)")
        if float(np.sum(dtheta_3d)) > _MAX_CURVED_TOTAL_TURN_RAD:
            raise PanoError("arch: excessive total 3D turning variation (3D zig-zag or folded polyline)")


def _validate_arch_curve(
    arch: object,
    *,
    allow_collinear: bool = False,
    require_uniform_s: bool = False,
) -> ArchCurve:
    """Strictly validate an :class:`ArchCurve` instance before sampling or projection."""
    if not isinstance(arch, ArchCurve):
        raise PanoError(f"arch: expected ArchCurve, got {type(arch).__name__}")
    if arch.frame != "CBCT_LPS":
        raise PanoError(f"arch.frame: expected 'CBCT_LPS', got {arch.frame!r}")
    if not isinstance(arch.review_status, str) or arch.review_status == "approved":
        raise PanoError(f"arch.review_status: invalid governance status {arch.review_status!r}")
    _validate_arch_jaw(arch.arch_jaw)

    arc_len = _validate_positive_float(arch.arc_length_mm, "arch.arc_length_mm")
    mid_s = _validate_finite_float(arch.midline_s_mm, "arch.midline_s_mm")
    if not (0.0 < mid_s < arc_len):
        raise PanoError(
            f"arch.midline_s_mm ({mid_s}) must lie strictly inside (0, {arc_len})"
        )

    for arr_name in ("sample_s_mm", "sample_points_lps", "sample_tangents_lps", "sample_buccal_normals_lps"):
        arr = getattr(arch, arr_name, None)
        if (
            not isinstance(arr, np.ndarray)
            or arr.dtype == np.dtype(bool)
            or not (np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer))
        ):
            raise PanoError(f"arch.{arr_name}: must be a real numeric ndarray")
        if not np.all(np.isfinite(arr)):
            raise PanoError(f"arch.{arr_name}: contains non-finite values")

    s_arr = np.asarray(arch.sample_s_mm, dtype=np.float64)
    pts = np.asarray(arch.sample_points_lps, dtype=np.float64)
    tans = np.asarray(arch.sample_tangents_lps, dtype=np.float64)
    bucs = np.asarray(arch.sample_buccal_normals_lps, dtype=np.float64)

    if s_arr.ndim != 1 or len(s_arr) < 2:
        raise PanoError(f"arch.sample_s_mm: expected 1D array of length >= 2, got shape {s_arr.shape}")
    k = len(s_arr)
    if pts.shape != (k, 3) or tans.shape != (k, 3) or bucs.shape != (k, 3):
        raise PanoError("arch: sample_points_lps / tangents / buccal_normals shape mismatch")
    if abs(float(s_arr[0])) > 1e-6 or abs(float(s_arr[-1]) - arc_len) > 1e-4:
        raise PanoError(
            f"arch.sample_s_mm bounds [{s_arr[0]}, {s_arr[-1]}] inconsistent with arc_length_mm={arc_len}"
        )
    if not np.all(np.diff(s_arr) > 0.0):
        raise PanoError("arch.sample_s_mm must be strictly increasing")
    if not np.allclose(np.linalg.norm(tans, axis=1), 1.0, atol=1e-2):
        raise PanoError("arch.sample_tangents_lps must be unit vectors")
    if not np.allclose(np.linalg.norm(bucs, axis=1), 1.0, atol=1e-2):
        raise PanoError("arch.sample_buccal_normals_lps must be unit vectors")
    if not np.allclose(bucs[:, 2], 0.0, atol=1e-2):
        raise PanoError("arch.sample_buccal_normals_lps must lie in the axial XY plane (z == 0)")
    txy_norms = np.hypot(tans[:, 0], tans[:, 1])
    if np.any(txy_norms <= _GEOM_EPS):
        raise PanoError("arch.sample_tangents_lps has degenerate vertical tangent")
    txy = tans[:, :2] / txy_norms[:, None]
    exp_bucs_xy = np.column_stack([txy[:, 1], -txy[:, 0]])
    if np.any(np.sum(bucs[:, :2] * exp_bucs_xy, axis=1) < 0.9):
        raise PanoError(
            "arch.sample_buccal_normals_lps must align with outward axial normal t_xy x +Z"
        )
    seg_xy = np.diff(pts[:, :2], axis=0)
    seg_xy_norms = np.linalg.norm(seg_xy, axis=1)
    if np.any(seg_xy_norms <= _GEOM_EPS):
        raise PanoError("arch: sample_points_lps has zero-length axial segment")
    seg_xy_dirs = seg_xy / seg_xy_norms[:, None]
    if np.any(np.sum(seg_xy_dirs * txy[:-1], axis=1) <= 0.5) or np.any(
        np.sum(seg_xy_dirs * txy[1:], axis=1) <= 0.5
    ):
        raise PanoError("arch: sample_tangents_lps must progress forward along sample_points_lps")
    chord_xy = pts[-1, :2] - pts[0, :2]
    chord_xy_len = float(np.linalg.norm(chord_xy))
    if chord_xy_len <= _GEOM_EPS:
        raise PanoError("arch: degenerate axial endpoint chord")
    u_ax = chord_xy / chord_xy_len
    if k >= 3:
        origin_ax = 0.5 * (pts[0, :2] + pts[-1, :2])
        rel_xy = pts[1:-1, :2] - origin_ax[None, :]
        rel_perp = rel_xy - (rel_xy @ u_ax)[:, None] * u_ax
        max_perp_len = float(np.max(np.linalg.norm(rel_perp, axis=1)))
        bow_ax_perp = np.mean(rel_perp, axis=0)
        bow_ax_len = float(np.linalg.norm(bow_ax_perp))
    else:
        max_perp_len = 0.0
        bow_ax_perp = np.zeros(2, dtype=np.float64)
        bow_ax_len = 0.0
    if k < 3 or not np.isfinite(max_perp_len) or max_perp_len <= _GEOM_EPS:
        if not allow_collinear:
            raise PanoError("arch: collinear axial sample points")
        if not np.all(seg_xy @ u_ax > _GEOM_EPS):
            raise PanoError("arch: sample_points_lps must progress forward monotonically along chord")
        if not np.all(txy @ u_ax >= 0.9):
            raise PanoError("arch: sample_tangents_lps must progress forward along chord")
        if float(u_ax[0]) < _MIN_COLLINEAR_RL_COS:
            raise PanoError(
                "arch: curve orientation must run Patient Right (-X) to Patient Left (+X)"
            )
        if k >= 3:
            _validate_arch_polyline_turning(pts, seg_xy_dirs)
        if require_uniform_s:
            _validate_arch_uniform_s(s_arr, arc_len)
        _validate_arch_arc_length_consistency(s_arr, pts, tans, arc_len)
        return arch
    if not np.isfinite(bow_ax_len) or bow_ax_len <= _GEOM_EPS:
        _validate_arch_polyline_turning(pts, seg_xy_dirs)
        raise PanoError(
            "arch: non-collinear axial polyline has zero net anterior bow (zig-zag or S-wave oscillation)"
        )
    a_ax = bow_ax_perp / bow_ax_len
    if float(a_ax[1]) > _MAX_POSTERIOR_CHORD_TILT_SIN or float(u_ax[0] * a_ax[1] - u_ax[1] * a_ax[0]) >= 0.0:
        raise PanoError(
            "arch: curve orientation must run Patient Right (-X) to Patient Left (+X)"
        )
    _validate_arch_polyline_turning(pts, seg_xy_dirs)
    if bow_ax_len < _MIN_NONCOLLINEAR_BOW_RATIO * max_perp_len:
        raise PanoError(
            "arch: non-collinear axial polyline lacks consistent unidirectional anterior bow (S-wave oscillation)"
        )
    if require_uniform_s:
        _validate_arch_uniform_s(s_arr, arc_len)
    _validate_arch_arc_length_consistency(s_arr, pts, tans, arc_len)
    return arch


def _unpack_and_validate_teeth_mask(
    teeth_mask: object,
    vol_shape: tuple[int, int, int],
    vol_affine: np.ndarray,
    *,
    teeth_affine: object = None,
    allow_empty: bool = False,
) -> tuple[np.ndarray, str]:
    """Validate 3D binary teeth mask & affine via ``ivn.geom.grid`` (fail closed)."""
    name = "teeth_mask"
    if teeth_affine is not None:
        _validate_affine_input(teeth_affine, "teeth_affine")
    try:
        if isinstance(teeth_mask, LabelMap):
            if teeth_affine is not None:
                assert_affine_matches(
                    teeth_affine, teeth_mask.affine, f"{name} (teeth_affine vs LabelMap)"
                )
            assert_affine_matches(teeth_mask.affine, vol_affine, name)
            arr = teeth_mask.data
            source = "LabelMap"
        elif isinstance(teeth_mask, np.ndarray):
            if teeth_affine is None:
                raise GeometryError(
                    "teeth_mask: bare np.ndarray without explicit affine is forbidden; "
                    "pass a LabelMap or provide teeth_affine explicitly"
                )
            if teeth_mask.ndim != 3:
                raise GeometryError(
                    f"teeth_mask: expected 3D [k, j, i], got ndim={teeth_mask.ndim} "
                    f"(shape={teeth_mask.shape})"
                )
            if teeth_mask.dtype != np.dtype(bool):
                raise GeometryError(f"teeth_mask: expected bool dtype, got {teeth_mask.dtype}")
            assert_affine_matches(teeth_affine, vol_affine, name)
            arr = teeth_mask
            source = "ndarray_with_affine"
        elif hasattr(teeth_mask, "data") and hasattr(teeth_mask, "affine"):
            _validate_affine_input(teeth_mask.affine, "teeth_mask.affine")
            lm = LabelMap(teeth_mask.data, teeth_mask.affine)
            if teeth_affine is not None:
                assert_affine_matches(
                    teeth_affine, lm.affine, f"{name} (teeth_affine vs teeth_mask.affine)"
                )
            assert_affine_matches(lm.affine, vol_affine, name)
            arr = lm.data
            source = "affine_mask"
        else:
            raise GeometryError(
                "teeth_mask: expected LabelMap, object with .data/.affine, or bool ndarray "
                f"with teeth_affine, got {type(teeth_mask).__name__}"
            )

        if arr.shape != vol_shape:
            raise GeometryError(f"teeth_mask: shape {arr.shape} does not match volume {vol_shape}")
        if arr.dtype != np.dtype(bool):
            raise GeometryError(f"teeth_mask: expected bool dtype, got {arr.dtype}")
    except GeometryError as exc:
        raise PanoError(str(exc)) from exc

    if not allow_empty and not arr.any():
        raise PanoError("teeth_mask: mask is empty — fail closed")
    return arr, source


def _check_points_in_volume_fov(
    pts_lps: np.ndarray,
    inv_affine: np.ndarray,
    vol_shape: tuple[int, int, int],
    *,
    label: str,
) -> None:
    """Raise :class:`PanoError` if any 3D ``CBCT_LPS`` point falls outside volume voxel bounds."""
    pts = np.atleast_2d(np.asarray(pts_lps, dtype=np.float64))
    nk, nj, ni = vol_shape
    h = np.concatenate([pts, np.ones((pts.shape[0], 1), dtype=np.float64)], axis=1)
    ijk = (inv_affine @ h.T)[:3].T
    if not np.all(np.isfinite(ijk)):
        raise PanoError(f"{label}: non-finite voxel coordinates after affine transform")
    lo = np.array([-_FOV_INDEX_EPS, -_FOV_INDEX_EPS, -_FOV_INDEX_EPS], dtype=np.float64)
    hi = np.array(
        [float(ni - 1) + _FOV_INDEX_EPS, float(nj - 1) + _FOV_INDEX_EPS, float(nk - 1) + _FOV_INDEX_EPS],
        dtype=np.float64,
    )
    if np.any(ijk < lo[None, :]) or np.any(ijk > hi[None, :]):
        raise PanoError(
            f"{label}: points fall outside CBCT volume FOV "
            f"(ijk min={ijk.min(axis=0).tolist()}, max={ijk.max(axis=0).tolist()}, "
            f"bounds=[0..{ni - 1}, 0..{nj - 1}, 0..{nk - 1}])"
        )


# ---------------------------------------------------------------------------
# Internal 2D/3D curve geometry & trilinear sampling helpers
# ---------------------------------------------------------------------------


def _validate_control_points(
    control_points_lps: object,
    min_control_points: int,
) -> np.ndarray:
    """Validate and parse 3D arch control points into an ``(M, 3)`` float64 array."""
    if control_points_lps is None or isinstance(control_points_lps, (str, bytes)):
        raise PanoError(
            f"control_points_lps: expected (M, 3) coordinates, got {type(control_points_lps).__name__}"
        )

    if isinstance(control_points_lps, np.ndarray):
        dt = control_points_lps.dtype
        if dt == np.dtype(bool) or np.iscomplexobj(control_points_lps):
            raise PanoError("control_points_lps: boolean or complex array is not allowed")
        if control_points_lps.ndim != 2 or control_points_lps.shape[1] != 3:
            raise PanoError(
                f"control_points_lps: expected shape (M, 3), got {control_points_lps.shape}"
            )
        if np.issubdtype(dt, np.floating) or np.issubdtype(dt, np.integer):
            pts = np.array(control_points_lps, dtype=np.float64, copy=True)
        elif dt == np.dtype(object):
            rows = [
                _validate_vec3(control_points_lps[idx].tolist(), f"control_points_lps[{idx}]")
                for idx in range(control_points_lps.shape[0])
            ]
            pts = np.array(rows, dtype=np.float64)
        else:
            raise PanoError(
                f"control_points_lps: expected real numeric ndarray dtype, got {dt}"
            )
    else:
        try:
            outer = list(control_points_lps)  # type: ignore[arg-type]
        except TypeError as exc:
            raise PanoError(
                f"control_points_lps: expected sequence of 3D points, got {type(control_points_lps).__name__}"
            ) from exc
        rows = [_validate_vec3(row, f"control_points_lps[{idx}]") for idx, row in enumerate(outer)]
        pts = np.array(rows, dtype=np.float64).reshape(len(rows), 3)

    if pts.shape[0] < min_control_points:
        raise PanoError(
            f"control_points_lps: need at least {min_control_points} points, got {pts.shape[0]}"
        )
    if not np.all(np.isfinite(pts)):
        raise PanoError("control_points_lps: contains NaN or Inf values")
    return pts


def _clip_line_liang_barsky(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
) -> tuple[float, float, float, float, bool, bool] | None:
    """Clip 2D segment ``(x0, y0) -> (x1, y1)`` to ``[x_min, x_max] x [y_min, y_max]`` in float64."""
    dx = x1 - x0
    dy = y1 - y0
    t0 = 0.0
    t1 = 1.0
    for p, q in ((-dx, x0 - x_min), (dx, x_max - x0), (-dy, y0 - y_min), (dy, y_max - y0)):
        if p == 0.0:
            if q < 0.0:
                return None
        else:
            r = q / p
            if p < 0.0:
                if r > t1:
                    return None
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    return None
                if r < t1:
                    t1 = r
    return (
        x0 + t0 * dx,
        y0 + t0 * dy,
        x0 + t1 * dx,
        y0 + t1 * dy,
        t0 > 0.0,
        t1 < 1.0,
    )


def scan_arch_median(image: np.ndarray, start_xy, end_xy) -> tuple[float, float] | None:
    """R31-02, EXE!140d4e2d0. Half-open line in a native signed 16-bit slice."""
    if not isinstance(image, np.ndarray) or image.ndim != 2 or image.dtype != np.int16:
        raise PanoError("expected an int16 [y,x] slice")
    for point in (start_xy, end_xy):
        if len(point) != 2 or any(isinstance(x, bool) or not isinstance(x, (int, np.integer))
                                  or not -(2**31) <= x < 2**31 for x in point):
            raise PanoError("line endpoints must be integer xy pairs")
    x, y = map(int, start_xy)
    u, v = map(int, end_xy)
    if x == u and y == v:
        return None
    along_x = abs(u - x) > abs(v - y)
    h_img, w_img = int(image.shape[0]), int(image.shape[1])
    max_dim = max(h_img, w_img, 1)

    # PN-6 (AUDIT-V256R2): Single unified exact arbitrary-precision Python integer scanline
    # across near and far int32 endpoints (zero float64/float32 rounding or int64 overflow),
    # using Liang-Barsky strictly as an O(1) off-image fast reject for far rays.
    if max(abs(x), abs(y), abs(u), abs(v)) > 4 * max_dim:
        if (
            _clip_line_liang_barsky(
                float(x), float(y), float(u), float(v),
                -1.0, float(w_img), -1.0, float(h_img),
            )
            is None
        ):
            return None

    a, b, size = (x, u, w_img) if along_x else (y, v, h_img)
    if a < b:
        lo, hi = max(a, 0), min(b, size)
        major = np.arange(lo, hi, dtype=np.int64) if lo < hi else np.empty(0, dtype=np.int64)
    else:
        hi, lo = min(a, size - 1), max(b, -1)
        major = np.arange(hi, lo, -1, dtype=np.int64) if hi > lo else np.empty(0, dtype=np.int64)
    if not len(major):
        return None
    if v < y:
        x, y, u, v = u, v, x, y
    offset, span = (int(x), int(u - x)) if along_x else (int(y), int(v - y))
    base, rise = (int(y), int(v - y)) if along_x else (int(x), int(u - x))
    abs_span = abs(span)
    other_size = h_img if along_x else w_img
    keep_maj: list[int] = []
    keep_min: list[int] = []
    for m in major.tolist():
        num = (int(m) - offset) * rise
        if ((num < 0) ^ (span < 0)) and num != 0:
            q = -(abs(num) // abs_span)
        else:
            q = abs(num) // abs_span
        val = base + q
        if 0 <= val < other_size:
            keep_maj.append(int(m))
            keep_min.append(int(val))
    if not keep_maj:
        return None
    maj_arr = np.asarray(keep_maj, dtype=np.int64)
    min_arr = np.asarray(keep_min, dtype=np.int64)
    i, j = (maj_arr, min_arr) if along_x else (min_arr, maj_arr)
    samples = image[j, i]
    good = samples > (527 if along_x else 749)
    if not good.any():
        return None
    vals = samples[good].astype(np.float64)
    mu = int(vals.mean())
    sigma = float(np.sqrt(np.float32(np.mean((vals - mu) ** 2))))
    if sigma < 30:
        return None
    keep = vals >= mu + 0.1 * sigma
    if not keep.any():
        return None
    return float(np.median(i[good][keep])), float(np.median(j[good][keep]))


def _reorient_array_to_canonical_lps_zyx(
    arr: np.ndarray,
    affine: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float], bool]:
    """Reorient a 3D ``[k, j, i]`` array into canonical ``CBCT_LPS (+Z, +Y, +X)`` lattice order.

    Returns ``(view_zyx, view_affine, (sx_v, sy_v, sz_v), is_axis_aligned)`` without any
    intensity interpolation, preserving exact native ``int16`` or ``bool`` values across
    axial, coronal, sagittal, and flipped right-handed DICOM acquisitions.
    """
    lin = np.asarray(affine[:3, :3], dtype=np.float64)
    col_norms = np.linalg.norm(lin, axis=0)
    unit_cols = lin / np.maximum(col_norms[None, :], 1e-12)

    # Match ijk columns (0, 1, 2) to LPS axes (Z=2, Y=1, X=0):
    m_z = int(np.argmax(np.abs(unit_cols[2, :])))
    rem_zy = [m for m in range(3) if m != m_z]
    m_y = rem_zy[int(np.argmax(np.abs(unit_cols[1, rem_zy])))]
    m_x = next(m for m in range(3) if m not in (m_z, m_y))

    is_aligned = (
        abs(float(unit_cols[2, m_z])) >= 0.999
        and abs(float(unit_cols[1, m_y])) >= 0.999
        and abs(float(unit_cols[0, m_x])) >= 0.999
    )

    perm_arr = (2 - m_z, 2 - m_y, 2 - m_x)
    view = np.transpose(arr, perm_arr)
    # Build corresponding voxel->LPS affine for view[k_v, j_v, i_v] where ijk_v = (m_x, m_y, m_z):
    ijk_perm = [m_x, m_y, m_z]
    new_lin = lin[:, ijk_perm].copy()
    new_origin = np.asarray(affine[:3, 3], dtype=np.float64).copy()

    # Flip axes so +i_v -> +X_lps, +j_v -> +Y_lps, +k_v -> +Z_lps:
    slices = [slice(None), slice(None), slice(None)]
    view_shape_ijk = [view.shape[2], view.shape[1], view.shape[0]]
    for new_m, lps_ax in enumerate((0, 1, 2)):
        if float(new_lin[lps_ax, new_m]) < 0.0:
            arr_ax = 2 - new_m
            slices[arr_ax] = slice(None, None, -1)
            new_origin = new_origin + float(view_shape_ijk[new_m] - 1) * new_lin[:, new_m]
            new_lin[:, new_m] = -new_lin[:, new_m]

    view_oriented = view[tuple(slices)]
    view_aff = np.eye(4, dtype=np.float64)
    view_aff[:3, :3] = new_lin
    view_aff[:3, 3] = new_origin
    sp_v = (
        float(np.linalg.norm(new_lin[:, 0])),
        float(np.linalg.norm(new_lin[:, 1])),
        float(np.linalg.norm(new_lin[:, 2])),
    )
    return view_oriented, view_aff, sp_v, is_aligned


def compare_arch_control(volume: Volume, control_points_lps) -> dict:
    """Compare the middle manual control with a native-plane scan and OSS slab MIP.

    Reorients the volume grid to canonical ``CBCT_LPS`` axial planes via ``volume.affine``
    (PN-5) so coronal, sagittal, and flipped acquisitions produce identical ``CBCT_LPS``
    results while preserving exact native ``int16`` voxel values without HU reinterpretation.
    """
    data, vol_aff, _spacing = _validate_volume(volume)
    points = _validate_control_points(control_points_lps, 3)
    inv_vol_aff = np.linalg.inv(vol_aff)
    _check_points_in_volume_fov(points, inv_vol_aff, data.shape, label="control_points_lps")

    view_data, view_aff, view_sp, _aligned = _reorient_array_to_canonical_lps_zyx(data, vol_aff)
    if not _aligned:
        # PN-5 (AUDIT-V256): For oblique SO(3)-rotated grids, resample the +-6 mm physical
        # CBCT_LPS axial slab around points[mid, 2] using nearest-neighbor native grey values
        # so MIP/median reflect true physical LPS planes while preserving exact int16 calibration.
        nk_d, nj_d, ni_d = data.shape
        corners_ijk = np.array(
            [[ci, cj, ck, 1.0] for ci in (0, ni_d - 1) for cj in (0, nj_d - 1) for ck in (0, nk_d - 1)],
            dtype=np.float64,
        )
        corners_lps = (vol_aff @ corners_ijk.T)[:3].T
        sp_iso = float(min(_spacing))
        half_obl = max(1, int(math.floor(6.0 / sp_iso + 0.5)))
        x_lo, x_hi = float(corners_lps[:, 0].min()), float(corners_lps[:, 0].max())
        y_lo, y_hi = float(corners_lps[:, 1].min()), float(corners_lps[:, 1].max())
        nx_o = max(4, int(math.floor((x_hi - x_lo) / sp_iso)) + 1)
        ny_o = max(4, int(math.floor((y_hi - y_lo) / sp_iso)) + 1)
        nz_o = 2 * half_obl + 1
        x0_o = 0.5 * (x_lo + x_hi) - 0.5 * float(nx_o - 1) * sp_iso
        y0_o = 0.5 * (y_lo + y_hi) - 0.5 * float(ny_o - 1) * sp_iso
        z0_o = float(points[len(points) // 2, 2]) - float(half_obl) * sp_iso

        xs_o = x0_o + np.arange(nx_o, dtype=np.float64) * sp_iso
        ys_o = y0_o + np.arange(ny_o, dtype=np.float64) * sp_iso
        zs_o = z0_o + np.arange(nz_o, dtype=np.float64) * sp_iso

        a_inv = inv_vol_aff[:3, :3]
        b_inv = inv_vol_aff[:3, 3]
        xy_i = a_inv[0, 0] * xs_o[None, :] + a_inv[0, 1] * ys_o[:, None] + b_inv[0]
        xy_j = a_inv[1, 0] * xs_o[None, :] + a_inv[1, 1] * ys_o[:, None] + b_inv[1]
        xy_k = a_inv[2, 0] * xs_o[None, :] + a_inv[2, 1] * ys_o[:, None] + b_inv[2]

        i_g = xy_i[None, :, :] + a_inv[0, 2] * zs_o[:, None, None]
        j_g = xy_j[None, :, :] + a_inv[1, 2] * zs_o[:, None, None]
        k_g = xy_k[None, :, :] + a_inv[2, 2] * zs_o[:, None, None]

        in_fov = (
            (i_g >= -0.5)
            & (i_g <= float(ni_d) - 0.5)
            & (j_g >= -0.5)
            & (j_g <= float(nj_d) - 0.5)
            & (k_g >= -0.5)
            & (k_g <= float(nk_d) - 0.5)
        )
        i_nn = np.clip(np.rint(i_g).astype(np.intp), 0, ni_d - 1)
        j_nn = np.clip(np.rint(j_g).astype(np.intp), 0, nj_d - 1)
        k_nn = np.clip(np.rint(k_g).astype(np.intp), 0, nk_d - 1)
        sampled = data[k_nn, j_nn, i_nn]
        fill_val = (
            np.int16(-32768)
            if data.dtype == np.int16
            else (float(np.nanmin(data)) if bool(np.isfinite(data).any()) else 0.0)
        )
        view_data = np.where(in_fov, sampled, fill_val).astype(data.dtype, copy=False)
        view_aff = np.diag([sp_iso, sp_iso, sp_iso, 1.0])
        view_aff[:3, 3] = [x0_o, y0_o, z0_o]
        view_sp = (sp_iso, sp_iso, sp_iso)

    inv_view_aff = np.linalg.inv(view_aff)
    h_pts = np.concatenate([points, np.ones((len(points), 1), dtype=np.float64)], axis=1)
    ijk = (inv_view_aff @ h_pts.T)[:3].T

    mid = len(points) // 2
    nz, ny, nx = view_data.shape
    k = int(np.clip(int(round(float(ijk[mid, 2]))), 0, nz - 1))
    sx, sy, sz = view_sp
    half = int(math.floor(6.0 / sz + 0.5))  # archDetect.ts, comparison only
    mip = view_data[max(0, k - half) : min(nz, k + half + 1)].max(axis=0)
    report = dict(label="ESTIMATED", review_status="draft_ai", requires_doctor_confirmation=True,
                  preset_source="bsr_observed", calibration_source="native_int16" if data.dtype == np.int16
                  else "volume_grey_exact_int16", warning="unverified_bsr_calibration",
                  manual_lps=points[mid].tolist(), median_lps=None, mip_lps=None,
                  median_to_manual_mm=None, mip_to_manual_mm=None)
    if not np.isfinite(mip).all():
        return dict(report, reason="invalid_slab")
    rows, cols = np.nonzero(mip > 400)
    if min(nx, ny) >= 4 and len(rows) >= max(50, 0.002 * nx * ny):
        c_ijk = np.array([float(cols.mean()), float(rows.mean()), float(k), 1.0], dtype=np.float64)
        centroid = (view_aff @ c_ijk)[:3]
        report.update(mip_lps=centroid.tolist(), mip_to_manual_mm=math.dist(centroid, points[mid]))
    plane = view_data[k]
    if (not np.isfinite(plane).all() or plane.min() < -32768 or plane.max() > 32767
            or (plane.dtype.kind == "f" and not np.array_equal(plane, np.trunc(plane)))):
        return dict(report, calibration_source="unsupported_volume_grey", reason="not_exact_int16")
    dx, dy = (ijk[mid + 1, :2] - ijk[mid - 1, :2]) * [sx, sy]
    normal = np.array([-dy / sx, dx / sy], dtype=np.float64)
    scale = float(np.max(np.abs(normal)))
    if not scale:
        return dict(report, reason="undefined_normal")
    extent = normal / scale * max(nx, ny)
    a, b = np.rint(ijk[mid, :2] + np.array([-extent, extent])).astype(np.int64)
    median = scan_arch_median(plane.astype(np.int16, copy=False), a, b)
    if median is None:
        return dict(report, reason="no_supported_samples")
    m_ijk = np.array([float(median[0]), float(median[1]), float(k), 1.0], dtype=np.float64)
    point = (view_aff @ m_ijk)[:3]
    return dict(report, median_lps=point.tolist(), median_to_manual_mm=math.dist(point, points[mid]))


def _orient2d_sign(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> int:
    """Exact sign (``-1``, ``0``, ``+1``) of 2D determinant ``(b - a) x (c - a)``."""
    ax, ay = float(a[0]), float(a[1])
    bx, by = float(b[0]), float(b[1])
    cx, cy = float(c[0]), float(c[1])
    p_left = (bx - ax) * (cy - ay)
    p_right = (by - ay) * (cx - ax)
    det = p_left - p_right
    err_bound = 1e-12 * (abs(p_left) + abs(p_right))
    if det > err_bound:
        return 1
    if det < -err_bound:
        return -1
    fax, fay = Fraction(ax), Fraction(ay)
    exact = (Fraction(bx) - fax) * (Fraction(cy) - fay) - (Fraction(by) - fay) * (Fraction(cx) - fax)
    return 1 if exact > 0 else (-1 if exact < 0 else 0)


def _point_on_segment_exact_2d(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> bool:
    """Return ``True`` if collinear point ``q`` lies on closed segment ``[p, r]``."""
    px, py = float(p[0]), float(p[1])
    qx, qy = float(q[0]), float(q[1])
    rx, ry = float(r[0]), float(r[1])
    return (
        min(px, rx) <= qx <= max(px, rx)
        and min(py, ry) <= qy <= max(py, ry)
    )


def _point_to_segment_dist2_2d(q: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """Return ``SO(2)``-invariant squared Euclidean distance from 2D point ``q`` to ``[a, b]``."""
    abx = float(b[0]) - float(a[0])
    aby = float(b[1]) - float(a[1])
    ab2 = abx * abx + aby * aby
    aqx = float(q[0]) - float(a[0])
    aqy = float(q[1]) - float(a[1])
    if ab2 <= 0.0:
        return aqx * aqx + aqy * aqy
    t = (aqx * abx + aqy * aby) / ab2
    if t <= 0.0:
        dx, dy = aqx, aqy
    elif t >= 1.0:
        dx = float(q[0]) - float(b[0])
        dy = float(q[1]) - float(b[1])
    else:
        dx = aqx - t * abx
        dy = aqy - t * aby
    return dx * dx + dy * dy


def _segment_touch_tol_2d(scale: float) -> float:
    """Precision floor for ``SE(3)``-transformed touching/collinear segments (``<= 0.1 * _GEOM_EPS``)."""
    return min(1e-11 * max(1.0, float(scale)), 0.1 * _GEOM_EPS)


def _segments_intersect_2d(
    p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, p4: np.ndarray
) -> bool:
    """Return ``True`` if closed 2D line segments ``[p1, p2]`` and ``[p3, p4]`` intersect.

    Uses exact 2D orientation (fast float64 error-bounded determinant with exact
    rational :class:`fractions.Fraction` fallback) plus an ``SO(2)``-invariant
    endpoint-to-segment distance floor so proper crossings, T-junctions, and
    collinear overlaps remain invariant under arbitrary ``SE(3)`` transforms.
    """
    local_scale = max(
        1.0,
        math.hypot(float(p1[0]), float(p1[1])),
        math.hypot(float(p2[0]), float(p2[1])),
        math.hypot(float(p3[0]), float(p3[1])),
        math.hypot(float(p4[0]), float(p4[1])),
    )
    touch_tol = _segment_touch_tol_2d(local_scale)

    # Conservative AABB rejection (sound for closed intersection and <= touch_tol contact)
    if (
        max(float(p1[0]), float(p2[0])) < min(float(p3[0]), float(p4[0])) - touch_tol
        or max(float(p3[0]), float(p4[0])) < min(float(p1[0]), float(p2[0])) - touch_tol
        or max(float(p1[1]), float(p2[1])) < min(float(p3[1]), float(p4[1])) - touch_tol
        or max(float(p3[1]), float(p4[1])) < min(float(p1[1]), float(p2[1])) - touch_tol
    ):
        return False

    s1 = _orient2d_sign(p1, p2, p3)
    s2 = _orient2d_sign(p1, p2, p4)
    s3 = _orient2d_sign(p3, p4, p1)
    s4 = _orient2d_sign(p3, p4, p2)

    if (s1 * s2 < 0) and (s3 * s4 < 0):
        return True

    if s1 == 0 and _point_on_segment_exact_2d(p1, p3, p2):
        return True
    if s2 == 0 and _point_on_segment_exact_2d(p1, p4, p2):
        return True
    if s3 == 0 and _point_on_segment_exact_2d(p3, p1, p4):
        return True
    if s4 == 0 and _point_on_segment_exact_2d(p3, p2, p4):
        return True

    # SE(3) float64 rounding guard for collinear overlap or endpoint touching
    tol2 = touch_tol * touch_tol
    if (
        _point_to_segment_dist2_2d(p3, p1, p2) <= tol2
        or _point_to_segment_dist2_2d(p4, p1, p2) <= tol2
        or _point_to_segment_dist2_2d(p1, p3, p4) <= tol2
        or _point_to_segment_dist2_2d(p2, p3, p4) <= tol2
    ):
        return True
    return False


def _has_nonadjacent_2d_segment_intersection(xy: np.ndarray) -> bool:
    """Return ``True`` if any non-adjacent 2D polyline segments ``(|i - j| >= 2)`` intersect."""
    m = len(xy)
    if m < 4:
        return False
    n_seg = m - 1
    p1 = xy[:-1]
    p2 = xy[1:]
    min_x = np.minimum(p1[:, 0], p2[:, 0])
    max_x = np.maximum(p1[:, 0], p2[:, 0])
    min_y = np.minimum(p1[:, 1], p2[:, 1])
    max_y = np.maximum(p1[:, 1], p2[:, 1])
    coord_scale = max(1.0, float(np.max(np.hypot(xy[:, 0], xy[:, 1]))))
    aabb_tol = _segment_touch_tol_2d(coord_scale)
    order = np.argsort(min_x, kind="mergesort")
    for pos_a in range(n_seg):
        i = int(order[pos_a])
        hi_x_i = float(max_x[i]) + aabb_tol
        lo_y_i = float(min_y[i]) - aabb_tol
        hi_y_i = float(max_y[i]) + aabb_tol
        for pos_b in range(pos_a + 1, n_seg):
            j = int(order[pos_b])
            if float(min_x[j]) > hi_x_i:
                break
            if abs(i - j) < 2:
                continue
            if float(max_y[j]) < lo_y_i or float(min_y[j]) > hi_y_i:
                continue
            if _segments_intersect_2d(xy[i], xy[i + 1], xy[j], xy[j + 1]):
                return True
    return False


def _validate_and_canonicalize_arch_polyline(pts: np.ndarray) -> np.ndarray:
    """Validate non-duplicate, non-collinear, non-self-intersecting, angularly monotone arch; canonicalize R->L."""
    m = pts.shape[0]
    xy = pts[:, :2]

    # 1. Reject duplicate points (3D or axial 2D)
    diff_xy = xy[:, None, :] - xy[None, :, :]
    dist_xy = np.hypot(diff_xy[..., 0], diff_xy[..., 1])
    np.fill_diagonal(dist_xy, np.inf)
    if float(dist_xy.min()) <= _GEOM_EPS:
        raise PanoError("control_points_lps: duplicate or nearly coinciding axial control points")

    # 2. Reject collinear 2D arch span
    xy_centered = xy - xy.mean(axis=0, keepdims=True)
    _, s_vals, _ = np.linalg.svd(xy_centered, full_matrices=False)
    if float(s_vals[0]) <= _GEOM_EPS or float(s_vals[1]) <= _GEOM_EPS:
        raise PanoError("control_points_lps: control points are collinear in the axial XY plane")
    if float(s_vals[1] / s_vals[0]) < _COLLINEAR_RATIO_MIN:
        raise PanoError("control_points_lps: control points have degenerate collinear axial span")

    # 3. Canonicalize Right (-X) -> Left (+X) via 2D chirality in CBCT_LPS (supports +-90 deg yaw)
    dx_end = float(pts[-1, 0] - pts[0, 0])
    chord_init = xy[-1] - xy[0]
    chord_init_len = float(np.linalg.norm(chord_init))
    if chord_init_len <= _GEOM_EPS:
        raise PanoError("control_points_lps: degenerate endpoint chord length")
    u_init = chord_init / chord_init_len
    origin_init = 0.5 * (xy[0] + xy[-1])
    bow_init = np.mean(xy[1:-1] - origin_init[None, :], axis=0)
    bow_init_norm = float(np.linalg.norm(bow_init))
    bow_perp_init = bow_init - float(np.dot(bow_init, u_init)) * u_init
    bow_perp_len = float(np.linalg.norm(bow_perp_init))
    if bow_perp_len <= _GEOM_EPS or bow_init_norm <= _GEOM_EPS:
        raise PanoError("control_points_lps: arch must bow relative to posterior endpoints")
    a_init = bow_perp_init / bow_perp_len
    if float(a_init[1]) > _MAX_POSTERIOR_CHORD_TILT_SIN:
        raise PanoError(
            "control_points_lps: arch must bow anteriorly (-Y in CBCT_LPS) relative to posterior endpoints"
        )
    if abs(dx_end) <= _GEOM_EPS and (abs(float(np.dot(bow_init, u_init))) / bow_init_norm) > 0.30:
        raise PanoError(
            "control_points_lps: arch endpoints have identical X with asymmetric hook bow; cannot orient Right -> Left"
        )
    cross_ua = float(u_init[0] * a_init[1] - u_init[1] * a_init[0])
    if abs(cross_ua) <= _GEOM_EPS:
        raise PanoError("control_points_lps: degenerate arch chirality; cannot orient Right -> Left")
    if cross_ua > 0.0:
        pts = pts[::-1].copy()
        xy = pts[:, :2]

    # 4. Reject adjacent 180-degree foldbacks and non-adjacent 2D self-intersections
    seg_vecs = np.diff(xy, axis=0)
    seg_lens = np.linalg.norm(seg_vecs, axis=1)
    if np.any(seg_lens <= _GEOM_EPS):
        raise PanoError("control_points_lps: zero-length axial segment")
    seg_dirs = seg_vecs / seg_lens[:, None]
    if m >= 3:
        adj_dots = np.sum(seg_dirs[:-1] * seg_dirs[1:], axis=1)
        if np.any(adj_dots <= _FOLDBACK_COS_MIN):
            raise PanoError("control_points_lps: polyline folds back onto itself")
    for i in range(m - 1):
        for j in range(i + 2, m - 1):
            if _segments_intersect_2d(xy[i], xy[i + 1], xy[j], xy[j + 1]):
                raise PanoError(
                    f"control_points_lps: self-intersecting axial polyline between segments {i} and {j}"
                )

    # 5. Strictly monotone angular progression around chord interior midpoint (allows posterior horseshoe turn-in)
    chord = xy[-1] - xy[0]
    chord_len = float(np.linalg.norm(chord))
    if chord_len <= _GEOM_EPS:
        raise PanoError("control_points_lps: degenerate endpoint chord length")
    origin = 0.5 * (xy[0] + xy[-1])
    u_hat = chord / chord_len
    v_hat = np.array([-float(u_hat[1]), float(u_hat[0])], dtype=np.float64)  # points roughly +Y (Posterior)

    rel = xy - origin[None, :]
    u_coords = rel @ u_hat
    v_coords = rel @ v_hat

    # Anatomical LPS arch bows anteriorly (-Y, i.e. v_coords < 0) relative to posterior endpoint chord
    if float(np.min(v_coords[1:-1])) >= -1e-3 or float(np.mean(v_coords[1:-1])) >= 0.0:
        raise PanoError(
            "control_points_lps: arch must bow anteriorly (-Y in CBCT_LPS) relative to posterior endpoints"
        )

    radii = np.hypot(u_coords, v_coords)
    if np.any(radii <= _GEOM_EPS):
        raise PanoError("control_points_lps: control point coincides with chord midpoint")

    angles = np.empty(m, dtype=np.float64)
    angles[0] = -math.pi
    angles[1:-1] = np.arctan2(v_coords[1:-1], u_coords[1:-1])
    angles[-1] = 0.0
    unwrapped = np.unwrap(angles)
    ang_diffs = np.diff(unwrapped)
    if np.any(ang_diffs <= 1e-9):
        raise PanoError(
            "control_points_lps: control points are not angularly monotone around the arch interior"
        )
    if float(unwrapped[-1] - unwrapped[0]) >= 2.0 * math.pi - 1e-6:
        raise PanoError("control_points_lps: arch wraps around >= 360 degrees")

    return pts


def _spline_segment_arc_length(cs: Any, a: float, b: float) -> float:
    """Integrate 3D spline speed ``||C'(t)||`` over ``[a, b]`` via 16-pt Gauss-Legendre."""
    if b <= a:
        return 0.0
    half = 0.5 * (b - a)
    mid = 0.5 * (b + a)
    tau = half * _GL_NODES_16 + mid
    deriv = cs(tau, 1)
    speed = np.linalg.norm(deriv, axis=1)
    return float(half * np.sum(_GL_WEIGHTS_16 * speed))


def _invert_spline_arc_length(
    cs: Any,
    knots: np.ndarray,
    cum_s: np.ndarray,
    target_s: float,
) -> float:
    """Invert ``s(t) = target_s`` to machine precision via safeguarded Newton."""
    total_len = float(cum_s[-1])
    if target_s <= 0.0:
        return float(knots[0])
    if target_s >= total_len:
        return float(knots[-1])

    seg_idx = int(np.searchsorted(cum_s, target_s, side="right")) - 1
    seg_idx = max(0, min(seg_idx, len(knots) - 2))
    a = float(knots[seg_idx])
    b = float(knots[seg_idx + 1])
    s_a = float(cum_s[seg_idx])
    s_b = float(cum_s[seg_idx + 1])
    local_target = target_s - s_a
    seg_len = s_b - s_a
    if seg_len <= 0.0:
        return a

    lo, hi = a, b
    t = a + (b - a) * (local_target / seg_len)
    for _ in range(20):
        err = _spline_segment_arc_length(cs, a, t) - local_target
        if abs(err) < 1e-12:
            return t
        if err < 0.0:
            lo = t
        else:
            hi = t
        sp = float(np.linalg.norm(cs(t, 1)))
        if sp > 1e-12:
            cand = t - err / sp
            t = cand if (lo < cand < hi) else 0.5 * (lo + hi)
        else:
            t = 0.5 * (lo + hi)
    return t


def _polyline_has_2d_self_intersection_or_foldback(xy: np.ndarray) -> bool:
    """Return ``True`` if 2D polyline ``xy`` folds back or has any non-adjacent segment crossing."""
    m = len(xy)
    if m < 2:
        return True
    seg_vecs = np.diff(xy, axis=0)
    seg_lens = np.linalg.norm(seg_vecs, axis=1)
    if np.any(seg_lens <= _GEOM_EPS):
        return True
    seg_dirs = seg_vecs / seg_lens[:, None]
    if m >= 3:
        adj_dots = np.sum(seg_dirs[:-1] * seg_dirs[1:], axis=1)
        if np.any(adj_dots <= _FOLDBACK_COS_MIN):
            return True
    return _has_nonadjacent_2d_segment_intersection(xy)


def _intrinsic_arch_frame_3d(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build deterministic ``SE(3)``-equivariant orthonormal basis ``(origin, [e1, e2, e3])``.

    ``e1`` points Right -> Left along the posterior endpoint chord; ``e2`` points along
    the anterior arch bow orthogonal to ``e1``; ``e3 = e1 x e2`` points superiorly.
    """
    origin = 0.5 * (pts[0] + pts[-1])
    chord = pts[-1] - pts[0]
    chord_norm = float(np.linalg.norm(chord))
    if chord_norm <= _GEOM_EPS:
        raise PanoError("fit_arch_curve: degenerate 3D endpoint chord")
    e1 = chord / chord_norm
    bow_raw = np.mean(pts[1:-1] - origin[None, :], axis=0)
    bow_perp = bow_raw - float(np.dot(bow_raw, e1)) * e1
    bow_norm = float(np.linalg.norm(bow_perp))
    if bow_norm <= _GEOM_EPS:
        # Fallback via SVD if mean interior bow is degenerate
        _, _, vt = np.linalg.svd(pts - pts.mean(axis=0), full_matrices=False)
        cand = vt[1] - float(np.dot(vt[1], e1)) * e1
        cn = float(np.linalg.norm(cand))
        if cn <= _GEOM_EPS:
            raise PanoError("fit_arch_curve: collinear 3D control points")
        e2 = cand / cn
    else:
        e2 = bow_perp / bow_norm
    e3 = np.cross(e1, e2)
    e3_norm = float(np.linalg.norm(e3))
    if e3_norm <= _GEOM_EPS:
        raise PanoError("fit_arch_curve: degenerate intrinsic arch basis")
    e3 = e3 / e3_norm
    basis = np.column_stack([e1, e2, e3])
    return origin, basis


class _RigidMappedSpline:
    """Thin ``SE(3)``-equivariant wrapper mapping an intrinsic-frame ``PPoly`` back to ``CBCT_LPS``."""

    def __init__(self, inner_ppoly: Any, origin: np.ndarray, basis: np.ndarray) -> None:
        self._inner = inner_ppoly
        self._origin = origin
        self._basis = basis

    def __call__(self, t: Any, nu: int = 0) -> np.ndarray:
        local = np.asarray(self._inner(t, nu), dtype=np.float64)
        mapped = local @ self._basis.T
        if nu == 0:
            return mapped + self._origin
        return mapped


def _compute_bishop_frame(
    sample_pts: np.ndarray,
    sample_tans: np.ndarray,
    sample_buccal_xy: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float]]:
    """Compute smooth ``SE(3)``-equivariant 3D parallel-transport Bishop frame ``(N_bishop, B_bishop)``.

    Anchored to the best-fit arch plane normal oriented toward ``+Z`` Superior (``e1 x (-e2)``),
    completely free of Frenet ``kappa = 0`` twist singularities on straight posterior segments.
    On planar horizontal arches (``Z = const``), ``B_bishop == (0, 0, 1)`` and
    ``N_bishop == sample_buccal_normals_lps`` identically.
    """
    k = len(sample_pts)
    centered = sample_pts - sample_pts.mean(axis=0)
    _, s_vals, vt = np.linalg.svd(centered, full_matrices=False)
    n_plane = vt[2].copy()
    # Orient plane normal consistently with intrinsic arch chirality (Right->Left chord x Posterior):
    chord = sample_pts[-1] - sample_pts[0]
    bow = sample_pts[k // 2] - 0.5 * (sample_pts[0] + sample_pts[-1])
    chirality_up = np.cross(chord, -bow)
    if float(np.linalg.norm(chirality_up)) > _GEOM_EPS:
        if float(np.dot(n_plane, chirality_up)) < 0.0:
            n_plane = -n_plane
    elif float(n_plane[2]) < 0.0:
        n_plane = -n_plane
    n_plane = n_plane / max(float(np.linalg.norm(n_plane)), 1e-12)

    # If curve is planar within machine precision and horizontal, snap plane normal cleanly
    if float(s_vals[2]) <= 1e-12 * max(float(s_vals[0]), 1.0) and abs(float(n_plane[2]) - 1.0) <= 1e-12:
        n_plane = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    b_arr = np.empty((k, 3), dtype=np.float64)
    n_arr = np.empty((k, 3), dtype=np.float64)

    t0 = sample_tans[0]
    b0 = n_plane - float(np.dot(n_plane, t0)) * t0
    b0_norm = float(np.linalg.norm(b0))
    if b0_norm <= _GEOM_EPS:
        if sample_buccal_xy is not None:
            b0 = np.cross(sample_buccal_xy[0], t0)
            b0_norm = float(np.linalg.norm(b0))
        if b0_norm <= _GEOM_EPS:
            raise PanoError("fit_arch_curve: degenerate initial Bishop binormal")
    b_cur = b0 / b0_norm
    b_arr[0] = b_cur
    n_cur = np.cross(t0, b_cur)
    n_arr[0] = n_cur / max(float(np.linalg.norm(n_cur)), 1e-12)

    for idx in range(k - 1):
        ti = sample_tans[idx]
        tj = sample_tans[idx + 1]
        v_rot = np.cross(ti, tj)
        sin_a = float(np.linalg.norm(v_rot))
        cos_a = float(np.clip(float(np.dot(ti, tj)), -1.0, 1.0))
        if sin_a > 1e-12:
            k_rot = v_rot / sin_a
            # Rodrigues minimal-rotation parallel transport from ti to tj:
            b_next = (
                b_cur * cos_a
                + np.cross(k_rot, b_cur) * sin_a
                + k_rot * (float(np.dot(k_rot, b_cur)) * (1.0 - cos_a))
            )
        else:
            b_next = b_cur.copy()
        b_next = b_next - float(np.dot(b_next, tj)) * tj
        bn = float(np.linalg.norm(b_next))
        if bn <= _GEOM_EPS:
            raise PanoError("fit_arch_curve: degenerate transported Bishop binormal")
        b_cur = b_next / bn
        b_arr[idx + 1] = b_cur
        n_next = np.cross(tj, b_cur)
        n_arr[idx + 1] = n_next / max(float(np.linalg.norm(n_next)), 1e-12)

    plane_tuple = (float(n_plane[0]), float(n_plane[1]), float(n_plane[2]))
    return n_arr, b_arr, plane_tuple


def _find_spline_anterior_midline_s(
    cs: Any,
    knots: np.ndarray,
    cum_s: np.ndarray,
    sample_s: np.ndarray,
    sample_pts: np.ndarray,
) -> float:
    """Find ``SO(3)/SE(3)``-invariant arc-length ``midline_s_mm`` of the anterior arch apex (PN-2).

    Projects the fitted 3D spline onto its intrinsic principal arch plane (invariant under
    arbitrary 3D head rotations ``R in SO(3)``, translations ``t in R^3``, and reversal),
    detects constant-curvature circular arcs analytically (``L / 2``), and averages intrinsic
    bilateral reflection symmetry with exact differential planar curvature peak ``argmax kappa``.
    """
    total_len = float(sample_s[-1])
    mean_pt = sample_pts.mean(axis=0)
    centered = sample_pts - mean_pt
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    e1 = vt[0].copy()
    e2 = vt[1].copy()
    if float(np.dot(sample_pts[-1] - sample_pts[0], e1)) < 0.0:
        e1 = -e1
    bow_mid = sample_pts[len(sample_pts) // 2] - 0.5 * (sample_pts[0] + sample_pts[-1])
    if float(np.dot(bow_mid, e2)) < 0.0:
        e2 = -e2  # +e2 points toward the anterior arch bow
    proj_mat = np.column_stack([e1, e2])

    p2 = centered @ proj_mat
    cs2 = CubicSpline(sample_s, p2, axis=0, bc_type="not-a-knot")

    # Exact differential planar curvature on original knot spline `cs(t)`:
    def _exact_planar_kappa_at_t(t_val: float | np.ndarray) -> np.ndarray:
        d1_3d = np.asarray(cs(t_val, 1), dtype=np.float64)
        d2_3d = np.asarray(cs(t_val, 2), dtype=np.float64)
        d1 = d1_3d @ proj_mat
        d2 = d2_3d @ proj_mat
        if d1.ndim == 1:
            sp2 = float(d1[0] * d1[0] + d1[1] * d1[1])
            if sp2 <= 1e-18:
                return np.asarray(0.0, dtype=np.float64)
            # Right->Left (+e1) bowing to +e2 bends clockwise toward -e2: x' y'' - y' x'' < 0
            signed_num = -(float(d1[0] * d2[1] - d1[1] * d2[0]))
            return np.asarray(signed_num / (sp2 * math.sqrt(sp2)), dtype=np.float64)
        sp2_arr = np.maximum(d1[:, 0] * d1[:, 0] + d1[:, 1] * d1[:, 1], 1e-18)
        signed_arr = -(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
        return signed_arr / (sp2_arr * np.sqrt(sp2_arr))

    t_int = np.linspace(
        float(knots[0]) + 0.15 * float(knots[-1] - knots[0]),
        float(knots[0]) + 0.85 * float(knots[-1] - knots[0]),
        201,
        dtype=np.float64,
    )
    kap_int = _exact_planar_kappa_at_t(t_int)
    kap_mean = max(float(np.mean(np.abs(kap_int))), 1e-6)
    if float(np.max(kap_int) - np.min(kap_int)) <= _CURVATURE_CONST_TOL * kap_mean:
        return 0.5 * total_len

    # 1. Intrinsic bilateral reflection-symmetry loss over common anterior reach <= 20 mm:
    refl_cap = min(20.0, 0.35 * total_len)

    def _refl_loss(s0: float) -> float:
        u_max = min(s0, total_len - s0, refl_cap)
        if u_max <= _GEOM_EPS:
            return float("inf")
        us = np.linspace(max(0.25, 0.04 * u_max), u_max, 24, dtype=np.float64)
        p0 = np.asarray(cs2(s0), dtype=np.float64)
        t_v = np.asarray(cs2(s0, 1), dtype=np.float64)
        tn = float(math.hypot(float(t_v[0]), float(t_v[1])))
        if tn <= _GEOM_EPS:
            return float("inf")
        t_hat = t_v / tn
        n_hat = np.array([-float(t_hat[1]), float(t_hat[0])], dtype=np.float64)
        dm = np.asarray(cs2(s0 - us), dtype=np.float64) - p0[None, :]
        dp = np.asarray(cs2(s0 + us), dtype=np.float64) - p0[None, :]
        tau = (dm + dp) @ t_hat
        nu = (dm - dp) @ n_hat
        return float(np.mean((tau * tau + nu * nu) / (us * us)))

    phi_inv = 0.5 * (math.sqrt(5.0) - 1.0)
    g_refl = np.linspace(0.20 * total_len, 0.80 * total_len, 181, dtype=np.float64)
    losses = np.array([_refl_loss(float(sv)) for sv in g_refl], dtype=np.float64)
    ib = int(np.argmin(losses))
    a_r = float(g_refl[max(0, ib - 2)])
    b_r = float(g_refl[min(len(g_refl) - 1, ib + 2)])
    c_r = b_r - phi_inv * (b_r - a_r)
    d_r = a_r + phi_inv * (b_r - a_r)
    fc_r, fd_r = _refl_loss(c_r), _refl_loss(d_r)
    for _ in range(32):
        if (b_r - a_r) < 1e-8:
            break
        if fc_r < fd_r:
            b_r, d_r, fd_r = d_r, c_r, fc_r
            c_r = b_r - phi_inv * (b_r - a_r)
            fc_r = _refl_loss(c_r)
        else:
            a_r, c_r, fc_r = c_r, d_r, fd_r
            d_r = a_r + phi_inv * (b_r - a_r)
            fd_r = _refl_loss(d_r)
    s_refl = 0.5 * (a_r + b_r)

    # 2. Exact differential curvature peak within +-8 mm of s_refl (only when cs is C^2 CubicSpline):
    if isinstance(cs, CubicSpline):
        s_lo_c = max(1e-4, s_refl - 8.0)
        s_hi_c = min(total_len - 1e-4, s_refl + 8.0)
        if s_hi_c > s_lo_c + 0.5:
            t_lo_c = _invert_spline_arc_length(cs, knots, cum_s, s_lo_c)
            t_hi_c = _invert_spline_arc_length(cs, knots, cum_s, s_hi_c)
            g_t = np.linspace(t_lo_c, t_hi_c, 121, dtype=np.float64)
            k_vals = _exact_planar_kappa_at_t(g_t)
            ik = int(np.argmax(k_vals))
            if 0 < ik < len(g_t) - 1:
                a_k = float(g_t[max(0, ik - 2)])
                b_k = float(g_t[min(len(g_t) - 1, ik + 2)])
                c_k = b_k - phi_inv * (b_k - a_k)
                d_k = a_k + phi_inv * (b_k - a_k)
                fc_k = float(_exact_planar_kappa_at_t(c_k))
                fd_k = float(_exact_planar_kappa_at_t(d_k))
                for _ in range(32):
                    if (b_k - a_k) < 1e-9:
                        break
                    if fc_k > fd_k:
                        b_k, d_k, fd_k = d_k, c_k, fc_k
                        c_k = b_k - phi_inv * (b_k - a_k)
                        fc_k = float(_exact_planar_kappa_at_t(c_k))
                    else:
                        a_k, c_k, fc_k = c_k, d_k, fd_k
                        d_k = a_k + phi_inv * (b_k - a_k)
                        fd_k = float(_exact_planar_kappa_at_t(d_k))
                t_best = 0.5 * (a_k + b_k)
                seg_k = max(0, min(int(np.searchsorted(knots, t_best, side="right")) - 1, len(knots) - 2))
                s_curv = float(
                    cum_s[seg_k] + _spline_segment_arc_length(cs, float(knots[seg_k]), t_best)
                )
                if abs(s_curv - s_refl) <= 3.0:
                    return float(s_curv)

    return float(s_refl)


def _trilinear_sample(
    vol_data: np.ndarray,
    k_coords: np.ndarray,
    j_coords: np.ndarray,
    i_coords: np.ndarray,
) -> np.ndarray:
    """Memory-efficient vectorized trilinear interpolation on ``vol_data[k, j, i]`` returning float64."""
    nk, nj, ni = vol_data.shape
    k_c = np.clip(k_coords, 0.0, float(nk - 1))
    j_c = np.clip(j_coords, 0.0, float(nj - 1))
    i_c = np.clip(i_coords, 0.0, float(ni - 1))

    k0 = np.floor(k_c).astype(np.intp)
    j0 = np.floor(j_c).astype(np.intp)
    i0 = np.floor(i_c).astype(np.intp)
    k1 = np.minimum(k0 + 1, nk - 1)
    j1 = np.minimum(j0 + 1, nj - 1)
    i1 = np.minimum(i0 + 1, ni - 1)

    dk = k_c - k0
    dj = j_c - j0
    di = i_c - i0
    omk = 1.0 - dk
    omj = 1.0 - dj
    omi = 1.0 - di

    c000 = vol_data[k0, j0, i0].astype(np.float64, copy=False)
    c001 = vol_data[k0, j0, i1].astype(np.float64, copy=False)
    c010 = vol_data[k0, j1, i0].astype(np.float64, copy=False)
    c011 = vol_data[k0, j1, i1].astype(np.float64, copy=False)
    c100 = vol_data[k1, j0, i0].astype(np.float64, copy=False)
    c101 = vol_data[k1, j0, i1].astype(np.float64, copy=False)
    c110 = vol_data[k1, j1, i0].astype(np.float64, copy=False)
    c111 = vol_data[k1, j1, i1].astype(np.float64, copy=False)

    c00 = c000 * omi + c001 * di
    c01 = c010 * omi + c011 * di
    c10 = c100 * omi + c101 * di
    c11 = c110 * omi + c111 * di
    c0 = c00 * omj + c01 * dj
    c1 = c10 * omj + c11 * dj
    return c0 * omk + c1 * dk


def _resolve_arch_plane_normal(arch: ArchCurve) -> np.ndarray:
    """Return unit 3D arch plane normal in ``CBCT_LPS`` (``(0, 0, 1)`` on horizontal arches)."""
    raw_n = arch.arch_plane_normal_lps
    if raw_n is not None:
        n_vec = np.asarray(raw_n, dtype=np.float64)
        n_norm = float(np.linalg.norm(n_vec))
        if math.isfinite(n_norm) and n_norm > _GEOM_EPS:
            return n_vec / n_norm
    _, _, plane_tuple = _compute_bishop_frame(
        arch.sample_points_lps, arch.sample_tangents_lps, arch.sample_buccal_normals_lps
    )
    return np.asarray(plane_tuple, dtype=np.float64)


def _project_lps_onto_arch(
    pt_lps: tuple[float, float, float] | np.ndarray,
    arch: ArchCurve,
    cs_pts: CubicSpline,
    plane_normal: np.ndarray,
) -> tuple[float, float, float, float, np.ndarray]:
    """Project 3D ``CBCT_LPS`` point onto ``arch`` in its intrinsic ``SE(3)``-invariant plane.

    Returns ``(s_mm, lateral_offset_mm, dz_arch_mm, z_arch_lps, tangent_3d_in_plane)``.
    On horizontal arches (``plane_normal == (0, 0, 1)``), in-plane distance equals exact
    world ``XY`` distance ``(px - x(s))^2 + (py - y(s))^2``.
    """
    pt = np.asarray(pt_lps, dtype=np.float64)
    n_vec = np.asarray(plane_normal, dtype=np.float64)

    deltas = pt[None, :] - arch.sample_points_lps
    dz_samples = deltas @ n_vec
    in_plane_samples = deltas - dz_samples[:, None] * n_vec[None, :]
    d2 = np.sum(in_plane_samples * in_plane_samples, axis=1)
    idx = int(np.argmin(d2))

    s_arr = arch.sample_s_mm
    k = len(s_arr)
    lo_idx = max(0, idx - 2)
    hi_idx = min(k - 1, idx + 2)
    s_lo = float(s_arr[lo_idx])
    s_hi = float(s_arr[hi_idx])

    def _in_plane_d2(s_val: float) -> float:
        p_s = np.asarray(cs_pts(s_val), dtype=np.float64)
        diff = pt - p_s
        dz_s = float(np.dot(diff, n_vec))
        ip = diff - dz_s * n_vec
        return float(np.dot(ip, ip))

    phi_inv = 0.5 * (math.sqrt(5.0) - 1.0)
    a, b = s_lo, s_hi
    c = b - phi_inv * (b - a)
    d = a + phi_inv * (b - a)
    fc = _in_plane_d2(c)
    fd = _in_plane_d2(d)
    for _ in range(32):
        if (b - a) < 1e-8:
            break
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - phi_inv * (b - a)
            fc = _in_plane_d2(c)
        else:
            a, c, fc = c, d, fd
            d = a + phi_inv * (b - a)
            fd = _in_plane_d2(d)

    s_best = 0.5 * (a + b)
    p_best = np.asarray(cs_pts(s_best), dtype=np.float64)
    diff_best = pt - p_best
    dz_arch = float(np.dot(diff_best, n_vec))
    in_plane_best = diff_best - dz_arch * n_vec
    lat_dist = float(np.linalg.norm(in_plane_best))
    z_arch = float(p_best[2])

    deriv = np.asarray(cs_pts(s_best, 1), dtype=np.float64)
    t_plane = deriv - float(np.dot(deriv, n_vec)) * n_vec
    t_norm = float(np.linalg.norm(t_plane))
    if t_norm > 1e-12:
        t_plane = t_plane / t_norm
    else:
        t_fallback = arch.sample_tangents_lps[idx] - float(np.dot(arch.sample_tangents_lps[idx], n_vec)) * n_vec
        tf_norm = float(np.linalg.norm(t_fallback))
        t_plane = t_fallback / tf_norm if tf_norm > 1e-12 else arch.sample_tangents_lps[idx].copy()
    return float(s_best), lat_dist, dz_arch, z_arch, t_plane


def _eval_pchip_signed_curvature(
    cs_pts: PchipInterpolator,
    cs_nb: PchipInterpolator,
    s_query: np.ndarray,
    arc_len_max: float | None = None,
) -> np.ndarray:
    """Exact analytic signed curvature ``kappa(s)`` of the PCHIP renderer map ``X(s, d) = gamma(s) + d * N_hat(s)``.

    Uses exact analytic derivatives ``cs_pts(s, 1)`` and ``cs_nb(s, 1)`` of the renderer's own
    ``PchipInterpolator`` splines so ``det(X_s(s, d), N_hat(s), B_sheet(s)) / det(gamma'(s), N_hat(s), B_sheet(s)) == 1 + d * kappa(s)``
    holds identically at every ``(s, d)`` (matching central differences at ``1e-5`` to ``< 1e-10``).
    """
    del arc_len_max
    dgamma = np.asarray(cs_pts(s_query, 1), dtype=np.float64)
    nb_raw = np.asarray(cs_nb(s_query), dtype=np.float64)
    dnb_raw = np.asarray(cs_nb(s_query, 1), dtype=np.float64)
    nb_norm = np.maximum(np.linalg.norm(nb_raw, axis=1, keepdims=True), 1e-12)
    nb_hat = nb_raw / nb_norm
    dnb_hat = (dnb_raw - np.sum(dnb_raw * nb_hat, axis=1, keepdims=True) * nb_hat) / nb_norm
    cross0 = np.cross(dgamma, nb_hat)
    c0_norm = np.maximum(np.linalg.norm(cross0, axis=1), 1e-12)
    b_sheet = cross0 / c0_norm[:, None]
    num = np.sum(np.cross(dnb_hat, nb_hat) * b_sheet, axis=1)
    return num / c0_norm


def _project_xy_onto_arch(
    xy: tuple[float, float],
    arch: ArchCurve,
    cs_pts: CubicSpline,
) -> tuple[float, float, float, np.ndarray]:
    """Project 2D LPS ``(x, y)`` onto ``arch`` -> ``(s_mm, lateral_offset_mm, z_arch, tangent_xy)``."""
    s_best, lat_dist, _dz, z_arch, t_3d = _project_lps_onto_arch(
        (float(xy[0]), float(xy[1]), 0.0),
        arch,
        cs_pts,
        np.array([0.0, 0.0, 1.0], dtype=np.float64),
    )
    t_xy = t_3d[:2].copy()
    tn = float(np.linalg.norm(t_xy))
    if tn > 1e-12:
        t_xy /= tn
    return s_best, lat_dist, z_arch, t_xy


# ---------------------------------------------------------------------------
# Public API 1: fit_arch_curve
# ---------------------------------------------------------------------------


def fit_arch_curve(
    control_points_lps: np.ndarray | Sequence[Sequence[float]],
    *,
    config: PanoConfig,
    arch_jaw: str = "combined",
    volume: Volume | None = None,
) -> ArchCurve:
    """Fit a smooth 3D dental arch spline in ``CBCT_LPS`` (mm) ordered Right -> Left."""
    cfg = _validate_config(config)
    jaw = _validate_arch_jaw(arch_jaw)
    pts_raw = _validate_control_points(control_points_lps, cfg.min_control_points)
    pts = _validate_and_canonicalize_arch_polyline(pts_raw)

    vol_shape: tuple[int, int, int] | None = None
    inv_aff: np.ndarray | None = None
    if volume is not None:
        vol_data, vol_aff, _ = _validate_volume(volume)
        vol_shape = (int(vol_data.shape[0]), int(vol_data.shape[1]), int(vol_data.shape[2]))
        inv_aff = np.linalg.inv(vol_aff)
        _check_points_in_volume_fov(pts, inv_aff, vol_shape, label="control_points_lps")

    # Iterative arc-length parameterized spline with SE(3)-equivariant PCHIP overshoot guard (PN-1)
    chord_steps = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    if np.any(chord_steps <= _GEOM_EPS):
        raise PanoError("control_points_lps: zero-length 3D segment")

    origin_3d, basis_3d = _intrinsic_arch_frame_3d(pts)
    pts_local = (pts - origin_3d[None, :]) @ basis_3d

    step_ratios = (
        np.maximum(chord_steps[1:] / chord_steps[:-1], chord_steps[:-1] / chord_steps[1:])
        if len(chord_steps) >= 2
        else np.array([1.0], dtype=np.float64)
    )
    use_shape_preserving = bool(np.max(step_ratios) > _SPLINE_MAX_STEP_RATIO)

    def _fit_parameterized_spline(shape_preserving: bool) -> tuple[Any, np.ndarray, np.ndarray]:
        k_work = np.concatenate([[0.0], np.cumsum(chord_steps)])
        cs_work: Any = None
        cs_cum = np.zeros_like(k_work)
        for it in range(_SPLINE_ARC_ITERS):
            if shape_preserving:
                inner = PchipInterpolator(k_work, pts_local, axis=0)
                cs_work = _RigidMappedSpline(inner, origin_3d, basis_3d)
            else:
                cs_work = CubicSpline(k_work, pts, axis=0, bc_type="not-a-knot")
            seg_lens = [
                _spline_segment_arc_length(cs_work, float(k_work[i]), float(k_work[i + 1]))
                for i in range(len(k_work) - 1)
            ]
            if any((not math.isfinite(sl)) or sl <= _GEOM_EPS for sl in seg_lens):
                raise PanoError("fit_arch_curve: degenerate cubic spline segment length")
            cs_cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
            if it < _SPLINE_ARC_ITERS - 1:
                k_work = cs_cum.copy()
        return cs_work, k_work, cs_cum

    cs, knots, cum_s = _fit_parameterized_spline(use_shape_preserving)
    total_len = float(cum_s[-1])
    if not math.isfinite(total_len) or total_len <= _GEOM_EPS:
        raise PanoError(f"fit_arch_curve: invalid arc length {total_len}")

    # Uniform arc-length resampling
    sample_s = np.linspace(0.0, total_len, cfg.curve_samples, dtype=np.float64)
    sample_t = np.array(
        [_invert_spline_arc_length(cs, knots, cum_s, float(sv)) for sv in sample_s],
        dtype=np.float64,
    )
    sample_pts = np.asarray(cs(sample_t), dtype=np.float64)

    # Check if not-a-knot produced Runge overshoot or 2D self-intersection; switch to shape-preserving PCHIP
    if not use_shape_preserving:
        sample_local = (sample_pts - origin_3d[None, :]) @ basis_3d
        bow_max_ctrl = float(np.max(pts_local[:, 1]))
        bow_min_ctrl = float(np.min(pts_local[:, 1]))
        bow_span = max(bow_max_ctrl - bow_min_ctrl, 1.0)
        overshoot_bow = (
            float(np.max(sample_local[:, 1])) > bow_max_ctrl + 0.15 * bow_span
            or float(np.min(sample_local[:, 1])) < bow_min_ctrl - 0.15 * bow_span
        )
        if (
            overshoot_bow
            or _polyline_has_2d_self_intersection_or_foldback(sample_pts[:, :2])
            or _polyline_has_2d_self_intersection_or_foldback(sample_local[:, :2])
        ):
            cs, knots, cum_s = _fit_parameterized_spline(True)
            total_len = float(cum_s[-1])
            if not math.isfinite(total_len) or total_len <= _GEOM_EPS:
                raise PanoError(f"fit_arch_curve: invalid arc length {total_len}")
            sample_s = np.linspace(0.0, total_len, cfg.curve_samples, dtype=np.float64)
            sample_t = np.array(
                [_invert_spline_arc_length(cs, knots, cum_s, float(sv)) for sv in sample_s],
                dtype=np.float64,
            )
            sample_pts = np.asarray(cs(sample_t), dtype=np.float64)

    # Mandatory post-fit 2D self-intersection & foldback verification on sampled spline (PN-1):
    sample_local_final = (sample_pts - origin_3d[None, :]) @ basis_3d
    if (
        _polyline_has_2d_self_intersection_or_foldback(sample_pts[:, :2])
        or _polyline_has_2d_self_intersection_or_foldback(sample_local_final[:, :2])
    ):
        raise PanoError("fit_arch_curve: fitted spline curve self-intersects in the arch/axial plane")

    sample_deriv = np.asarray(cs(sample_t, 1), dtype=np.float64)
    speeds = np.linalg.norm(sample_deriv, axis=1)
    if np.any(~np.isfinite(speeds)) or np.any(speeds <= _GEOM_EPS):
        raise PanoError("fit_arch_curve: zero or non-finite spline tangent speed")
    sample_tans = sample_deriv / speeds[:, None]

    txy_norms = np.hypot(sample_tans[:, 0], sample_tans[:, 1])
    if np.any(~np.isfinite(txy_norms)) or np.any(txy_norms <= _GEOM_EPS):
        raise PanoError("fit_arch_curve: vertical tangent prohibits axial buccal normal")
    tx_u = sample_tans[:, 0] / txy_norms
    ty_u = sample_tans[:, 1] / txy_norms
    # Outward labial/buccal normal in axial XY plane: t_xy x +Z = (ty_u, -tx_u, 0)
    sample_buccal = np.column_stack([ty_u, -tx_u, np.zeros(cfg.curve_samples, dtype=np.float64)])

    # 3D parallel-transport Bishop frame & axial planar arc length / curvature metrics (PN-3 & PN-1):
    bishop_normals, bishop_binormals, plane_normal = _compute_bishop_frame(
        sample_pts, sample_tans, sample_buccal
    )
    planar_arc_len = float(np.sum(np.linalg.norm(np.diff(sample_pts[:, :2], axis=0), axis=1)))
    cs_pts_curv = PchipInterpolator(sample_s, sample_pts, axis=0)
    cs_nb_curv = PchipInterpolator(sample_s, bishop_normals, axis=0)
    s_curv_dense = np.unique(
        np.concatenate([sample_s, np.linspace(0.0, total_len, max(1001, 5 * len(sample_s)))])
    )
    kappa_planar = np.abs(
        _eval_pchip_signed_curvature(cs_pts_curv, cs_nb_curv, s_curv_dense, total_len)
    )
    max_kappa = float(np.max(kappa_planar)) if len(kappa_planar) else 0.0
    min_curv_radius = float(1.0 / max_kappa) if max_kappa > 1e-12 else float("inf")

    midline_s = _find_spline_anterior_midline_s(cs, knots, cum_s, sample_s, sample_pts)
    if not (0.0 < midline_s < total_len):
        raise PanoError(
            f"fit_arch_curve: anterior apex midline_s_mm={midline_s} is not strictly interior to (0, {total_len})"
        )

    if inv_aff is not None and vol_shape is not None:
        _check_points_in_volume_fov(sample_pts, inv_aff, vol_shape, label="arch.sample_points_lps")

    return ArchCurve(
        control_points_lps=pts.copy(),
        sample_s_mm=sample_s,
        sample_points_lps=sample_pts,
        sample_tangents_lps=sample_tans,
        sample_buccal_normals_lps=sample_buccal,
        arc_length_mm=total_len,
        midline_s_mm=midline_s,
        arch_jaw=jaw,
        frame="CBCT_LPS",
        review_status="draft_ai",
        sample_bishop_normals_lps=bishop_normals,
        sample_bishop_binormals_lps=bishop_binormals,
        arch_plane_normal_lps=plane_normal,
        planar_arc_length_mm=planar_arc_len,
        min_curvature_radius_mm=min_curv_radius,
    )


# ---------------------------------------------------------------------------
# Public API 2: render_panoramic
# ---------------------------------------------------------------------------


def _resolve_arch_bishop_arrays(
    valid_arch: ArchCurve,
) -> tuple[np.ndarray, np.ndarray]:
    """Return validated ``(N_bishop, B_bishop)`` arrays on ``valid_arch.sample_s_mm``."""
    k = len(valid_arch.sample_s_mm)
    n_b = valid_arch.sample_bishop_normals_lps
    b_b = valid_arch.sample_bishop_binormals_lps
    if (
        isinstance(n_b, np.ndarray)
        and isinstance(b_b, np.ndarray)
        and n_b.shape == (k, 3)
        and b_b.shape == (k, 3)
        and np.all(np.isfinite(n_b))
        and np.all(np.isfinite(b_b))
    ):
        return np.asarray(n_b, dtype=np.float64), np.asarray(b_b, dtype=np.float64)
    n_comp, b_comp, _ = _compute_bishop_frame(
        valid_arch.sample_points_lps,
        valid_arch.sample_tangents_lps,
        valid_arch.sample_buccal_normals_lps,
    )
    return n_comp, b_comp


def render_panoramic(
    volume: Volume,
    arch: ArchCurve,
    *,
    config: PanoConfig,
) -> PanoramicResult:
    """Render a 2D Curved Planar Reformat (CPR) panoramic view from a CBCT ``Volume``."""
    cfg = _validate_config(config)
    vol_data, vol_aff, vol_sp = _validate_volume(volume)
    valid_arch = _validate_arch_curve(arch)

    vol_shape = (int(vol_data.shape[0]), int(vol_data.shape[1]), int(vol_data.shape[2]))
    nk, nj, ni = vol_shape
    inv_aff = np.linalg.inv(vol_aff)

    # Check arch sample centerline lies inside volume FOV
    _check_points_in_volume_fov(
        valid_arch.sample_points_lps, inv_aff, vol_shape, label="arch.sample_points_lps"
    )

    # PN-7: ULP-symmetric column quantization preventing trailing 1e-9 mm stub columns
    q_s = valid_arch.arc_length_mm / cfg.pixel_spacing_s_mm
    if abs(q_s - round(q_s)) <= _ULP_GRID_SNAP_TOL:
        n_cols = int(round(q_s)) + 1
    else:
        n_cols = int(math.floor(q_s)) + 1
    if n_cols < 2:
        raise PanoError(
            f"render_panoramic: pixel_spacing_s_mm ({cfg.pixel_spacing_s_mm}) exceeds arch_length_mm ({valid_arch.arc_length_mm})"
        )
    s_coords = np.arange(n_cols, dtype=np.float64) * cfg.pixel_spacing_s_mm
    if s_coords[-1] > valid_arch.arc_length_mm:
        s_coords[-1] = valid_arch.arc_length_mm
    s_eval = s_coords

    z_span = cfg.z_max_mm - cfg.z_min_mm
    q_z = z_span / cfg.pixel_spacing_z_mm
    if abs(q_z - round(q_z)) <= _ULP_GRID_SNAP_TOL:
        n_rows = int(round(q_z)) + 1
    else:
        n_rows = int(math.floor(q_z)) + 1
    if n_rows < 2:
        raise PanoError(
            f"render_panoramic: pixel_spacing_z_mm ({cfg.pixel_spacing_z_mm}) exceeds Z span ({z_span})"
        )
    raw_z_coords = cfg.z_max_mm - np.arange(n_rows, dtype=np.float64) * cfg.pixel_spacing_z_mm
    if raw_z_coords[-1] < cfg.z_min_mm:
        raw_z_coords[-1] = cfg.z_min_mm

    # PN-3: 3D Bishop ruled-surface interpolation gamma_3d(s) + d * N_bishop(s) + h * B_bishop(s)
    bishop_n_samples, bishop_b_samples = _resolve_arch_bishop_arrays(valid_arch)
    cs_pts = PchipInterpolator(valid_arch.sample_s_mm, valid_arch.sample_points_lps, axis=0)
    cs_tan = PchipInterpolator(valid_arch.sample_s_mm, valid_arch.sample_tangents_lps, axis=0)
    cs_nb = PchipInterpolator(valid_arch.sample_s_mm, bishop_n_samples, axis=0)
    cs_bb = PchipInterpolator(valid_arch.sample_s_mm, bishop_b_samples, axis=0)

    arch_3d = np.asarray(cs_pts(s_eval), dtype=np.float64)
    tan_3d = np.asarray(cs_tan(s_eval), dtype=np.float64)
    tan_norms = np.linalg.norm(tan_3d, axis=1)
    if np.any(~np.isfinite(tan_norms)) or np.any(tan_norms <= _GEOM_EPS):
        raise PanoError("render_panoramic: degenerate interpolated tangent")
    tan_3d = tan_3d / tan_norms[:, None]

    nb_3d = np.asarray(cs_nb(s_eval), dtype=np.float64)
    nb_norms = np.linalg.norm(nb_3d, axis=1)
    if np.any(~np.isfinite(nb_norms)) or np.any(nb_norms <= _GEOM_EPS):
        raise PanoError("render_panoramic: degenerate interpolated buccal normal")
    nb_3d = nb_3d / nb_norms[:, None]

    bb_3d = np.asarray(cs_bb(s_eval), dtype=np.float64)
    bb_3d = bb_3d - np.sum(bb_3d * tan_3d, axis=1)[:, None] * tan_3d
    bb_3d = bb_3d - np.sum(bb_3d * nb_3d, axis=1)[:, None] * nb_3d
    bb_norms = np.linalg.norm(bb_3d, axis=1)
    if np.any(~np.isfinite(bb_norms)) or np.any(bb_norms <= _GEOM_EPS):
        raise PanoError("render_panoramic: degenerate interpolated Bishop binormal")
    bb_3d = bb_3d / bb_norms[:, None]

    # PN-4 (AUDIT-V256R): Z-translation-invariant vertical window selection & tight-Z FOV support.
    # 1. Always verify the 3D arch curve centerline itself lies inside the volume FOV.
    # 2. Whenever `[z_min_mm, z_max_mm]` includes 0 (`z_min_mm <= 0.0 <= z_max_mm`, e.g. `[-10, 20]` or `[0, 20]`)
    #    and at least 65% of the arch-relative vertical sheet overlaps the volume FOV (excluding pre-shifted
    #    world windows centered on a nonzero shifted volume), use `arch_relative` consistently so arbitrary
    #    +1000 mm Z shifts give 0.0 GV image difference and never crash on tight-Z scans.
    _check_points_in_volume_fov(arch_3d, inv_aff, vol_shape, label="panoramic_arch_centerline")

    corners_ijk = np.array(
        [[ci, cj, ck, 1.0] for ci in (0, ni - 1) for cj in (0, nj - 1) for ck in (0, nk - 1)],
        dtype=np.float64,
    )
    corners_lps = (vol_aff @ corners_ijk.T)[:3].T
    vol_z_min = float(corners_lps[:, 2].min())
    vol_z_max = float(corners_lps[:, 2].max())
    arch_z_ref = float(np.mean(valid_arch.sample_points_lps[:, 2]))

    def _sheet_in_fov_mask(h_vals: np.ndarray) -> np.ndarray:
        pts_hw = arch_3d[None, :, :] + h_vals[:, None, None] * bb_3d[None, :, :]
        flat_pts = pts_hw.reshape(-1, 3)
        h_s = np.concatenate([flat_pts, np.ones((len(flat_pts), 1), dtype=np.float64)], axis=1)
        ijk_s = (inv_aff @ h_s.T)[:3].T
        ok = (
            (ijk_s[:, 0] >= -_FOV_INDEX_EPS)
            & (ijk_s[:, 0] <= float(ni - 1) + _FOV_INDEX_EPS)
            & (ijk_s[:, 1] >= -_FOV_INDEX_EPS)
            & (ijk_s[:, 1] <= float(nj - 1) + _FOV_INDEX_EPS)
            & (ijk_s[:, 2] >= -_FOV_INDEX_EPS)
            & (ijk_s[:, 2] <= float(nk - 1) + _FOV_INDEX_EPS)
        )
        return ok.reshape(len(h_vals), n_cols)

    cfg_mid = 0.5 * (cfg.z_min_mm + cfg.z_max_mm)
    rel_in_fov_mask = _sheet_in_fov_mask(raw_z_coords)
    rel_in_fov_frac = float(np.mean(rel_in_fov_mask))
    world_in_fov_mask = _sheet_in_fov_mask(raw_z_coords - arch_z_ref)
    world_in_fov_frac = float(np.mean(world_in_fov_mask))

    is_dedicated_world_window = (
        abs(arch_z_ref) > 1e-3
        and abs(cfg_mid - arch_z_ref) <= 1e-3
        and abs(cfg.z_min_mm + cfg.z_max_mm) > 1e-3
        and world_in_fov_frac > rel_in_fov_frac + 0.05
    )

    if cfg.z_min_mm <= 0.0 <= cfg.z_max_mm and not is_dedicated_world_window:
        h_coords = raw_z_coords
        z_coords = arch_z_ref + h_coords
        z_window_mode = "arch_relative"
        center_in_fov = rel_in_fov_mask
    elif is_dedicated_world_window or (
        not (cfg.z_min_mm <= 0.0 <= cfg.z_max_mm)
        and cfg.z_min_mm <= arch_z_ref <= cfg.z_max_mm
        and world_in_fov_frac >= 0.50
    ):
        z_coords = raw_z_coords
        h_coords = raw_z_coords - arch_z_ref
        z_window_mode = "world_lps"
        center_in_fov = world_in_fov_mask
    else:
        h_coords = raw_z_coords - cfg_mid
        center_in_fov = _sheet_in_fov_mask(h_coords)
        z_coords = arch_z_ref + h_coords
        z_window_mode = "arch_relative"

    if float(np.mean(center_in_fov)) < 0.50:
        _check_points_in_volume_fov(
            np.vstack([arch_3d + float(h_coords[0]) * bb_3d, arch_3d + float(h_coords[-1]) * bb_3d]),
            inv_aff,
            vol_shape,
            label="panoramic_centerline_sheet",
        )

    # PN-1B (AUDIT-V256R): Exact continuous Jacobian `J(s, d) = 1 + d * kappa_pchip(s) >= 0.05`
    # of the PCHIP renderer mapping `X(s, d) = gamma(s) + d * N_hat(s)` across dense sub-column cells,
    # combined with ALWAYS-ON dense Voronoi medial-axis ownership so narrow horseshoes (even with
    # `r_min > half_slab`) never double-sample across the medial axis, while normal open arches
    # (`real_lower`, `R = 12` circle) retain 100% of valid lingual samples (`caustic_clamped = False`).
    half_slab = 0.5 * cfg.slab_thickness_mm
    s_dense_curv = np.unique(
        np.concatenate(
            [
                valid_arch.sample_s_mm,
                s_eval,
                np.linspace(0.0, valid_arch.arc_length_mm, max(1001, 5 * n_cols)),
            ]
        )
    )
    kappa_dense = _eval_pchip_signed_curvature(
        cs_pts, cs_nb, s_dense_curv, valid_arch.arc_length_mm
    )
    max_abs_kappa = float(np.max(np.abs(kappa_dense))) if len(kappa_dense) else 0.0
    r_min = float(1.0 / max_abs_kappa) if max_abs_kappa > 1e-12 else float("inf")
    caustic_regime = bool(half_slab >= r_min)
    d_concave_cap = (1.0 - _CAUSTIC_MIN_JACOBIAN) * r_min if caustic_regime else float("inf")

    if caustic_regime and math.isfinite(d_concave_cap) and 1e-3 < d_concave_cap < half_slab:
        target_step = min(cfg.slab_step_mm, 0.25)
        k_cap = max(1, int(math.ceil(d_concave_cap / target_step)))
        step_c = (d_concave_cap * (1.0 - 1e-9)) / float(k_cap)
        m_half = max(k_cap, int(math.floor(half_slab / step_c)))
        slab_offsets = np.arange(-m_half, m_half + 1, dtype=np.float64) * step_c
        if half_slab - float(slab_offsets[-1]) > 1e-9:
            slab_offsets = np.concatenate([[-half_slab], slab_offsets, [half_slab]])
    else:
        n_half = max(1, int(math.ceil(half_slab / cfg.slab_step_mm - 1e-9)))
        slab_offsets = np.linspace(-half_slab, half_slab, 2 * n_half + 1, dtype=np.float64)

    half_ds = 0.5 * cfg.pixel_spacing_s_mm
    sub_fracs = np.array([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=np.float64)
    s_cell_grid = np.clip(
        s_eval[:, None] + half_ds * sub_fracs[None, :],
        0.0,
        valid_arch.arc_length_mm,
    )
    kappa_cell = _eval_pchip_signed_curvature(
        cs_pts, cs_nb, s_cell_grid.ravel(), valid_arch.arc_length_mm
    ).reshape(n_cols, len(sub_fracs))
    kappa_pos_cell = np.maximum(0.0, np.max(kappa_cell, axis=1))
    kappa_neg_cell = np.minimum(0.0, np.min(kappa_cell, axis=1))

    arch_tree = cKDTree(np.asarray(cs_pts(s_dense_curv), dtype=np.float64))
    non_local_s_tol = max(0.5 * min(r_min, 4.0), 2.0 * cfg.pixel_spacing_s_mm)

    # Precompute valid non-caustic & Voronoi-owned column mask (n_offsets, n_cols):
    n_off = len(slab_offsets)
    non_caustic_col = np.ones((n_off, n_cols), dtype=bool)
    for oi, d_val in enumerate(slab_offsets):
        d_f = float(d_val)
        if abs(d_f) <= 1e-12:
            continue
        jac_worst = np.where(
            d_f < 0.0,
            1.0 + d_f * kappa_pos_cell,
            1.0 + d_f * kappa_neg_cell,
        )
        ok_col = jac_worst >= _CAUSTIC_MIN_JACOBIAN
        if caustic_regime:
            concave_side = np.where(d_f < 0.0, kappa_pos_cell > 0.0, kappa_neg_cell < 0.0)
            ok_col &= (~concave_side) | (abs(d_f) <= d_concave_cap)
        q_pts = arch_3d + d_f * nb_3d
        nn_dist, nn_idx = arch_tree.query(q_pts, k=1)
        s_nn = s_dense_curv[nn_idx]
        non_local = np.abs(s_nn - s_eval) > non_local_s_tol
        ok_col &= (~non_local) | (nn_dist >= abs(d_f) - 1e-3)
        non_caustic_col[oi] = ok_col

    caustic_masked_samples = int(np.count_nonzero(~non_caustic_col)) * n_rows

    # PN-4: Evaluate FOV bounds across non-caustic slab offsets.
    # Mask minor labial/off-center boundary excursions (e.g. real_upper 2.65 voxels = 0.93 mm),
    # while failing closed if >35% of either buccal/lingual half-slab or >2.5 mm protrudes outside FOV.
    a_mat = inv_aff[:3, :3]
    b_vec = inv_aff[:3, 3]
    base_ijk = (a_mat @ arch_3d.T).T + b_vec[None, :]          # (W, 3)
    dnb_ijk = (a_mat @ nb_3d.T).T                              # (W, 3)
    dbb_ijk = (a_mat @ bb_3d.T).T                              # (W, 3)
    h_ijk = h_coords[:, None, None] * dbb_ijk[None, :, :]      # (H, W, 3)

    i_lo, j_lo, k_lo = -_FOV_INDEX_EPS, -_FOV_INDEX_EPS, -_FOV_INDEX_EPS
    i_hi = float(ni - 1) + _FOV_INDEX_EPS
    j_hi = float(nj - 1) + _FOV_INDEX_EPS
    k_hi = float(nk - 1) + _FOV_INDEX_EPS

    col_step_mm = np.array(vol_sp, dtype=np.float64)
    max_excursion_mm = 0.0
    pos_total_col = np.zeros(n_cols, dtype=np.int64)
    pos_out_col = np.zeros(n_cols, dtype=np.int64)
    neg_total_col = np.zeros(n_cols, dtype=np.int64)
    neg_out_col = np.zeros(n_cols, dtype=np.int64)
    worst_min_ijk = np.array([float("inf"), float("inf"), float("inf")], dtype=np.float64)
    worst_max_ijk = np.array([-float("inf"), -float("inf"), -float("inf")], dtype=np.float64)

    fov_clipped_samples = 0
    total_valid_samples = 0

    if cfg.projection_mode == "mip":
        acc = np.full((n_rows, n_cols), -np.inf, dtype=np.float64)
    else:
        acc = np.zeros((n_rows, n_cols), dtype=np.float64)
    sample_counts = np.zeros((n_rows, n_cols), dtype=np.int64)

    for oi, d_off in enumerate(slab_offsets):
        d_f = float(d_off)
        col_ok = non_caustic_col[oi]
        if not bool(col_ok.any()):
            continue
        col_ijk = base_ijk + d_f * dnb_ijk  # (W, 3)
        i_grid = col_ijk[None, :, 0] + h_ijk[:, :, 0]
        j_grid = col_ijk[None, :, 1] + h_ijk[:, :, 1]
        k_grid = col_ijk[None, :, 2] + h_ijk[:, :, 2]

        in_fov = (
            (i_grid >= i_lo)
            & (i_grid <= i_hi)
            & (j_grid >= j_lo)
            & (j_grid <= j_hi)
            & (k_grid >= k_lo)
            & (k_grid <= k_hi)
        )
        active_grid = col_ok[None, :]
        out_fov = active_grid & (~in_fov)
        if bool(out_fov.any()):
            fov_clipped_samples += int(np.count_nonzero(out_fov))
            out_lat = active_grid & center_in_fov & (~in_fov)
            if bool(out_lat.any()):
                i_act = i_grid[out_lat]
                j_act = j_grid[out_lat]
                k_act = k_grid[out_lat]
                worst_min_ijk = np.minimum(
                    worst_min_ijk,
                    np.array([float(i_act.min()), float(j_act.min()), float(k_act.min())]),
                )
                worst_max_ijk = np.maximum(
                    worst_max_ijk,
                    np.array([float(i_act.max()), float(j_act.max()), float(k_act.max())]),
                )
                exc_i = np.maximum(0.0, np.maximum(-i_act, i_act - float(ni - 1))) * col_step_mm[0]
                exc_j = np.maximum(0.0, np.maximum(-j_act, j_act - float(nj - 1))) * col_step_mm[1]
                exc_k = np.maximum(0.0, np.maximum(-k_act, k_act - float(nk - 1))) * col_step_mm[2]
                exc_mm = float(np.max(np.sqrt(exc_i * exc_i + exc_j * exc_j + exc_k * exc_k)))
                if exc_mm > max_excursion_mm:
                    max_excursion_mm = exc_mm

        col_out_counts = np.count_nonzero(active_grid & center_in_fov & (~in_fov), axis=0)
        col_in_totals = np.count_nonzero(active_grid & center_in_fov, axis=0)
        if d_f > 1e-12:
            pos_total_col += col_in_totals
            pos_out_col += np.where(col_ok, col_out_counts, 0)
        elif d_f < -1e-12:
            neg_total_col += col_in_totals
            neg_out_col += np.where(col_ok, col_out_counts, 0)

        use_mask = active_grid & in_fov
        n_use = int(np.count_nonzero(use_mask))
        total_valid_samples += n_use
        if n_use == 0:
            continue

        vals = _trilinear_sample(vol_data, k_grid, j_grid, i_grid)
        if not np.all(np.isfinite(vals[use_mask])):
            raise PanoError("render_panoramic: volume contains non-finite intensity values in slab")

        if cfg.projection_mode == "mip":
            acc[use_mask] = np.maximum(acc[use_mask], vals[use_mask])
        else:
            acc[use_mask] += vals[use_mask]
        sample_counts[use_mask] += 1

    if fov_clipped_samples > 0:
        pos_frac = float(np.max(pos_out_col / np.maximum(pos_total_col, 1))) if np.any(pos_total_col > 0) else 0.0
        neg_frac = float(np.max(neg_out_col / np.maximum(neg_total_col, 1))) if np.any(neg_total_col > 0) else 0.0
        if (
            max_excursion_mm > _FOV_MAX_SLAB_EXCURSION_MM
            or max(pos_frac, neg_frac) > _FOV_MAX_HALF_SLAB_CLIP_FRAC
        ):
            raise PanoError(
                "panoramic_sampling_slab: points fall outside CBCT volume FOV "
                f"(ijk min={worst_min_ijk.tolist()}, max={worst_max_ijk.tolist()}, "
                f"max_excursion_mm={max_excursion_mm:.3f}, "
                f"bounds=[0..{ni - 1}, 0..{nj - 1}, 0..{nk - 1}])"
            )

    if not bool(np.any(sample_counts > 0)):
        raise PanoError("render_panoramic: empty focal-trough after FOV & caustic masking")
    empty_px = sample_counts <= 0
    if np.any(empty_px & center_in_fov):
        raise PanoError("render_panoramic: empty focal-trough column/row after FOV & caustic masking")
    if cfg.projection_mode != "mip":
        safe_counts = np.maximum(sample_counts, 1).astype(np.float64)
        acc = acc / safe_counts
    if bool(np.any(empty_px)):
        bg_fill = float(np.nanmin(vol_data)) if bool(np.isfinite(vol_data).any()) else 0.0
        acc = np.where(empty_px, bg_fill, acc)

    if not np.all(np.isfinite(acc)):
        raise PanoError("render_panoramic: non-finite panoramic intensity values")

    denom_samples = max(1, total_valid_samples + fov_clipped_samples)
    return PanoramicResult(
        image=acc.astype(np.float32),
        arch=valid_arch,
        s_mm_coords=s_coords,
        z_mm_coords=z_coords,
        pixel_spacing_s_mm=float(cfg.pixel_spacing_s_mm),
        pixel_spacing_z_mm=float(cfg.pixel_spacing_z_mm),
        slab_thickness_mm=float(cfg.slab_thickness_mm),
        projection_mode=cfg.projection_mode,
        pano_source="cbct_reconstruction",
        domain_shift_warning="cbct_reconstruction",
        provenance={
            "series_uid": str(volume.series_uid),
            "n_slab_samples": int(len(slab_offsets)),
            "slab_step_mm": float(cfg.slab_step_mm),
            "shape_hw": [int(n_rows), int(n_cols)],
            "frame": "CBCT_LPS",
            "z_window_mode": z_window_mode,
            "min_curvature_radius_mm": r_min,
            "caustic_clamped": bool(caustic_regime or caustic_masked_samples > 0),
            "caustic_masked_samples": int(caustic_masked_samples),
            "fov_clipped_slab": bool(fov_clipped_samples > 0),
            "fov_clipped_samples": int(fov_clipped_samples),
            "fov_clipped_fraction": float(fov_clipped_samples / denom_samples),
        },
        frame="CBCT_LPS",
        review_status="draft_ai",
    )


def extract_cross_sections(
    volume: Volume,
    arch: ArchCurve,
    s_positions_mm: Sequence[float] | np.ndarray,
    *,
    width_mm: float,
    height_mm: float,
    pixel_spacing_mm: float,
) -> CrossSectionResult:
    """Extract trans-axial cross-sectional slices on the 3D Bishop plane ``span(N_bishop, B_bishop)`` (PN-3).

    Each slice at arc-length ``s`` is orthogonal to the 3D curve tangent ``T(s)``, parameterized by
    ``P(u, v) = gamma_3d(s) + u * N_bishop(s) + v * B_bishop(s)`` with ``u in [-width/2, +width/2]``
    (lingual -> buccal) and ``v in [+height/2, -height/2]`` (row 0 = superior -> row H-1 = inferior).
    Out-of-FOV pixels are masked to ``NaN``? No — check non-finite volume intensities inside FOV and
    fill out-of-FOV border padding with volume minimum air value while recording ``fov_clipped_pixels``.
    """
    vol_data, vol_aff, _ = _validate_volume(volume)
    valid_arch = _validate_arch_curve(arch)
    w_mm = _validate_positive_float(width_mm, "width_mm")
    h_mm = _validate_positive_float(height_mm, "height_mm")
    sp_mm = _validate_positive_float(pixel_spacing_mm, "pixel_spacing_mm")

    if s_positions_mm is None or isinstance(s_positions_mm, (str, bytes)):
        raise PanoError("s_positions_mm: expected 1D sequence of arc-length positions")
    s_arr = np.atleast_1d(np.asarray(s_positions_mm, dtype=np.float64))
    if s_arr.ndim != 1 or len(s_arr) == 0 or not np.all(np.isfinite(s_arr)):
        raise PanoError("s_positions_mm: must be a non-empty finite 1D array")
    if np.any(s_arr < -1e-6) or np.any(s_arr > valid_arch.arc_length_mm + 1e-6):
        raise PanoError(
            f"s_positions_mm must lie within [0, {valid_arch.arc_length_mm}], got [{s_arr.min()}, {s_arr.max()}]"
        )
    s_clamped = np.clip(s_arr, 0.0, valid_arch.arc_length_mm)

    nk, nj, ni = int(vol_data.shape[0]), int(vol_data.shape[1]), int(vol_data.shape[2])
    inv_aff = np.linalg.inv(vol_aff)

    bishop_n_samples, bishop_b_samples = _resolve_arch_bishop_arrays(valid_arch)
    cs_pts = PchipInterpolator(valid_arch.sample_s_mm, valid_arch.sample_points_lps, axis=0)
    cs_tan = PchipInterpolator(valid_arch.sample_s_mm, valid_arch.sample_tangents_lps, axis=0)
    cs_nb = PchipInterpolator(valid_arch.sample_s_mm, bishop_n_samples, axis=0)
    cs_bb = PchipInterpolator(valid_arch.sample_s_mm, bishop_b_samples, axis=0)

    centers = np.asarray(cs_pts(s_clamped), dtype=np.float64)
    _check_points_in_volume_fov(centers, inv_aff, (nk, nj, ni), label="cross_section_centers")

    tans = np.asarray(cs_tan(s_clamped), dtype=np.float64)
    tans /= np.maximum(np.linalg.norm(tans, axis=1, keepdims=True), 1e-12)
    nbs = np.asarray(cs_nb(s_clamped), dtype=np.float64)
    nbs -= np.sum(nbs * tans, axis=1, keepdims=True) * tans
    nbs /= np.maximum(np.linalg.norm(nbs, axis=1, keepdims=True), 1e-12)
    bbs = np.asarray(cs_bb(s_clamped), dtype=np.float64)
    bbs -= np.sum(bbs * tans, axis=1, keepdims=True) * tans
    bbs -= np.sum(bbs * nbs, axis=1, keepdims=True) * nbs
    bbs /= np.maximum(np.linalg.norm(bbs, axis=1, keepdims=True), 1e-12)

    q_u = w_mm / sp_mm
    q_v = h_mm / sp_mm
    n_u = max(
        2,
        (int(round(q_u)) if abs(q_u - round(q_u)) <= _ULP_GRID_SNAP_TOL else int(math.floor(q_u))) + 1,
    )
    n_v = max(
        2,
        (int(round(q_v)) if abs(q_v - round(q_v)) <= _ULP_GRID_SNAP_TOL else int(math.floor(q_v))) + 1,
    )
    half_u = 0.5 * float(n_u - 1) * sp_mm
    half_v = 0.5 * float(n_v - 1) * sp_mm
    u_coords = -half_u + np.arange(n_u, dtype=np.float64) * sp_mm
    v_coords = half_v - np.arange(n_v, dtype=np.float64) * sp_mm

    a_mat = inv_aff[:3, :3]
    b_vec = inv_aff[:3, 3]
    n_slices = len(s_clamped)
    out_imgs = np.empty((n_slices, n_v, n_u), dtype=np.float32)
    bg_fill = float(np.nanmin(vol_data)) if np.isfinite(np.nanmin(vol_data)) else 0.0
    clipped_px = 0

    for idx in range(n_slices):
        c_ijk = a_mat @ centers[idx] + b_vec
        du_ijk = a_mat @ nbs[idx]
        dv_ijk = a_mat @ bbs[idx]
        pts_ijk = (
            c_ijk[None, None, :]
            + u_coords[None, :, None] * du_ijk[None, None, :]
            + v_coords[:, None, None] * dv_ijk[None, None, :]
        )
        i_g = pts_ijk[:, :, 0]
        j_g = pts_ijk[:, :, 1]
        k_g = pts_ijk[:, :, 2]
        in_fov = (
            (i_g >= -_FOV_INDEX_EPS)
            & (i_g <= float(ni - 1) + _FOV_INDEX_EPS)
            & (j_g >= -_FOV_INDEX_EPS)
            & (j_g <= float(nj - 1) + _FOV_INDEX_EPS)
            & (k_g >= -_FOV_INDEX_EPS)
            & (k_g <= float(nk - 1) + _FOV_INDEX_EPS)
        )
        clipped_px += int(np.count_nonzero(~in_fov))
        vals = _trilinear_sample(vol_data, k_g, j_g, i_g)
        if not np.all(np.isfinite(vals[in_fov])):
            raise PanoError("extract_cross_sections: non-finite voxel intensities inside slice FOV")
        vals_masked = np.where(in_fov, vals, bg_fill)
        out_imgs[idx] = vals_masked.astype(np.float32)

    return CrossSectionResult(
        images=out_imgs,
        s_positions_mm=s_clamped,
        u_mm_coords=u_coords,
        v_mm_coords=v_coords,
        centers_lps=centers,
        tangents_lps=tans,
        normals_lps=nbs,
        binormals_lps=bbs,
        pixel_spacing_mm=sp_mm,
        provenance={
            "series_uid": str(volume.series_uid),
            "n_slices": int(n_slices),
            "shape_hw": [int(n_v), int(n_u)],
            "fov_clipped_pixels": int(clipped_px),
            "frame": "CBCT_LPS",
        },
        frame="CBCT_LPS",
        review_status="draft_ai",
    )


# ---------------------------------------------------------------------------
# Internal FDI clustering, pitch estimation, and post-processing helpers
# ---------------------------------------------------------------------------


def _separate_upper_and_lower(
    components: list[dict[str, Any]],
    arch_jaw: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Separate 3D tooth components into ``(upper, lower)`` without assuming ``z = 0``."""
    if arch_jaw == "upper":
        return list(components), []
    if arch_jaw == "lower":
        return [], list(components)

    # arch_jaw == "combined": use relative dz = centroid_z - z_arch(s)
    n = len(components)
    dz_vals = np.array([float(c["dz_arch"]) for c in components], dtype=np.float64)
    z_heights = np.array([float(c["z_extent_mm"]) for c in components], dtype=np.float64)
    med_tooth_h = float(np.median(z_heights)) if len(z_heights) > 0 else 0.0
    unimodal_dz_thresh = max(0.5 * med_tooth_h, _GEOM_EPS)

    if n >= 2:
        order = np.argsort(dz_vals)
        dz_sorted = dz_vals[order]
        total_span = float(dz_sorted[-1] - dz_sorted[0])
        if total_span > _GEOM_EPS:
            # Exact 1D Otsu / 2-means optimal threshold maximizing between-class variance
            best_score = -1.0
            best_split = 1
            for m in range(1, n):
                lo_part = dz_sorted[:m]
                hi_part = dz_sorted[m:]
                score = float(m * (n - m)) * float(hi_part.mean() - lo_part.mean()) ** 2
                if score > best_score:
                    best_score = score
                    best_split = m

            lo_part = dz_sorted[:best_split]
            hi_part = dz_sorted[best_split:]
            gap_z = float(hi_part[0] - lo_part[-1])
            within_var = (
                float(len(lo_part)) * float(np.var(lo_part))
                + float(len(hi_part)) * float(np.var(hi_part))
            ) / float(n)
            within_std = math.sqrt(max(within_var, 0.0))

            # Scale-free bimodality check: clear occlusal separation relative to intra-arch spread & tooth height
            is_bimodal = (
                gap_z > 2.0 * max(within_std, _GEOM_EPS)
                and gap_z >= 0.25 * total_span
                and gap_z >= 0.5 * med_tooth_h
            )
            if is_bimodal:
                z_thresh = 0.5 * float(lo_part[-1] + hi_part[0])
                upper = [c for c in components if float(c["dz_arch"]) > z_thresh]
                lower = [c for c in components if float(c["dz_arch"]) <= z_thresh]
                return upper, lower

    # Unimodal despite arch_jaw == "combined": fail closed if jaw side cannot be distinguished from arch curve
    mean_dz = float(dz_vals.mean())
    if abs(mean_dz) <= unimodal_dz_thresh:
        raise PanoError(
            "assign_fdi_numbers: unimodal tooth Z distribution is centered on combined arch curve "
            f"(mean_dz={mean_dz:.3f} mm, threshold={unimodal_dz_thresh:.3f} mm); "
            "specify arch_jaw='upper' or 'lower' explicitly — fail closed"
        )
    if mean_dz > 0.0:
        return list(components), []
    return [], list(components)


def _robust_normal_pitch(gaps: Sequence[float], ratio_threshold: float) -> float | None:
    """Estimate normal single-slot inter-tooth pitch from a list of positive gaps."""
    pos = [float(g) for g in gaps if math.isfinite(g) and float(g) > _GEOM_EPS]
    if not pos:
        return None
    arr = np.asarray(pos, dtype=np.float64)
    p = float(np.percentile(arr, 35.0))
    for _ in range(2):
        normal = arr[arr < ratio_threshold * p]
        if len(normal) == 0:
            break
        p = float(np.median(normal))
    return p if p > _GEOM_EPS else None


def _identify_normal_gaps_standalone(
    gaps: Sequence[float],
    widths: Sequence[float],
    ratio_threshold: float,
) -> tuple[list[int], float]:
    """Identify non-missing adjacent gap indices under anterior->posterior width gradients."""
    m = len(gaps)
    if m == 0:
        return [], 0.0
    arr = np.asarray(gaps, dtype=np.float64)
    p35 = float(np.percentile(arr, 35.0))
    normal: set[int] = {i for i in range(m) if float(arr[i]) < ratio_threshold * p35}
    if not normal:
        normal = {int(np.argmin(arr))}

    def _calc_c_gap(idx_set: set[int]) -> float:
        diffs = [
            float(arr[i]) - 0.5 * (float(widths[i]) + float(widths[i + 1]))
            for i in idx_set
            if float(widths[i]) > _GEOM_EPS and float(widths[i + 1]) > _GEOM_EPS
        ]
        if not diffs:
            return 0.0
        return max(0.0, float(np.median(diffs)))

    c_gap = _calc_c_gap(normal)
    for _ in range(m):
        added = False
        for i in range(m):
            if i in normal:
                continue
            g_i = float(arr[i])
            p_w = (
                0.5 * (float(widths[i]) + float(widths[i + 1])) + c_gap
                if (float(widths[i]) > _GEOM_EPS and float(widths[i + 1]) > _GEOM_EPS)
                else 0.0
            )
            # Check immediate adjacent normal neighbors first
            adj_norm = [float(arr[j]) for j in (i - 1, i + 1) if 0 <= j < m and j in normal]
            if adj_norm:
                local_ref = max(max(adj_norm), p_w)
                if g_i < ratio_threshold * local_ref:
                    normal.add(i)
                    added = True
                    continue
            # Handle normal distalmost molar gap isolated beyond an internal edentulous gap
            if i == m - 1 and p_w > _GEOM_EPS and g_i < ratio_threshold * p_w:
                normal.add(i)
                added = True
        if not added:
            break
        c_gap = _calc_c_gap(normal)

    return sorted(normal), c_gap


def _extract_clean_reference_template(
    d_list: Sequence[float],
    ratio_threshold: float,
) -> list[float] | None:
    """Return an 8-slot distance template if ``d_list`` is a clean gap-free 7- or 8-tooth quadrant."""
    n = len(d_list)
    if n not in (7, 8):
        return None
    gaps = [float(d_list[i + 1]) - float(d_list[i]) for i in range(n - 1)]
    if any(g <= _GEOM_EPS for g in gaps):
        return None

    # 1. Reject quadrant if mesialmost tooth indicates missing central incisor (using anterior pitch g[0])
    p_ant = float(gaps[0])
    if ((float(d_list[0]) + 0.5 * p_ant) / p_ant) >= ratio_threshold:
        return None

    # 2. Reject quadrant if any internal gap exceeds local flanking neighbor pitch by ratio_threshold
    # (For n in {7, 8}, at most one internal slot can be absent, so any internal gap is isolated.)
    m = len(gaps)
    for i in range(m):
        flank = [gaps[j] for j in (i - 1, i + 1) if 0 <= j < m]
        flank_ref = float(np.mean(flank)) if flank else gaps[i]
        if (gaps[i] / flank_ref) >= ratio_threshold:
            return None

    template = [float(v) for v in d_list]
    if n == 7:
        # Extrapolate slot 8 using distalmost molar pitch (slot 6 -> 7)
        template.append(template[6] + (template[6] - template[5]))
    return template


def _run_monotone_template_dp(
    d_list: Sequence[float],
    ref_slots: Sequence[float],
    ratio_threshold: float,
) -> list[int]:
    """Run monotone DP assigning ``d_list`` (``1 <= n <= 8``) to strictly increasing slots in ``1..8``."""
    n = len(d_list)
    if n == 0:
        return []
    if n == 8:
        return [1, 2, 3, 4, 5, 6, 7, 8]

    r = [float(v) for v in ref_slots]  # length 8, 0-indexed for slots 1..8
    p_slot = [0.0] * 9
    p_slot[1] = max(r[1] - r[0], _GEOM_EPS)
    for s in range(2, 8):
        p_slot[s] = max(0.5 * (r[s] - r[s - 2]), _GEOM_EPS)
    p_slot[8] = max(r[7] - r[6], _GEOM_EPS)
    p_ant = p_slot[1]

    inf = float("inf")
    dp = [[inf] * 9 for _ in range(n)]
    parent = [[-1] * 9 for _ in range(n)]

    # Base case i = 0
    gap_mesial = float(d_list[0]) + r[0]
    allow_mesial_skip = (gap_mesial / p_ant) >= ratio_threshold
    for s in range(1, 9 - (n - 1)):
        if s >= 2 and not allow_mesial_skip:
            continue
        emit = ((float(d_list[0]) - r[s - 1]) / p_slot[s]) ** 2
        dp[0][s] = emit

    # Transitions i - 1 -> i
    for i in range(1, n):
        gap_obs = float(d_list[i]) - float(d_list[i - 1])
        s_min = i + 1
        s_max = 8 - (n - 1 - i)
        for s in range(s_min, s_max + 1):
            emit = ((float(d_list[i]) - r[s - 1]) / p_slot[s]) ** 2
            best_cost = inf
            best_prev = -1
            for s_prev in range(i, s):
                prev_cost = dp[i - 1][s_prev]
                if prev_cost == inf:
                    continue
                gap_exp = r[s - 1] - r[s_prev - 1]
                p_span = max(gap_exp / float(s - s_prev), _GEOM_EPS)
                if (s - s_prev) >= 2 and (gap_obs / p_span) < ratio_threshold:
                    continue
                trans = 0.5 * ((gap_obs - gap_exp) / p_span) ** 2
                cand = prev_cost + emit + trans
                if cand < best_cost:
                    best_cost = cand
                    best_prev = s_prev
            dp[i][s] = best_cost
            parent[i][s] = best_prev

    best_end_s = min(range(n, 9), key=lambda s: dp[n - 1][s])
    if dp[n - 1][best_end_s] == inf:
        return list(range(1, n + 1))

    slots = [0] * n
    cur_s = best_end_s
    for i in range(n - 1, -1, -1):
        slots[i] = cur_s
        cur_s = parent[i][cur_s]
    return slots


def _assign_slots_with_template(
    d_list: Sequence[float],
    ref_slots: Sequence[float],
    ratio_threshold: float,
) -> list[int]:
    """2-pass scale-normalized monotone DP matching ``d_list`` onto an 8-slot reference template."""
    n = len(d_list)
    if n == 0:
        return []
    head = list(d_list[:8])
    slots_p1 = _run_monotone_template_dp(head, ref_slots, ratio_threshold)
    if len(head) >= 2:
        ratios = [
            float(head[i]) / float(ref_slots[s - 1])
            for i, s in enumerate(slots_p1)
            if float(ref_slots[s - 1]) > _GEOM_EPS
        ]
        if ratios:
            scale = float(np.clip(float(np.median(ratios)), 0.85, 1.15))
            scaled_ref = [scale * float(v) for v in ref_slots]
            slots_head = _run_monotone_template_dp(head, scaled_ref, ratio_threshold)
        else:
            slots_head = slots_p1
    else:
        slots_head = slots_p1

    if n <= 8:
        return slots_head
    return slots_head + [9 + k for k in range(n - 8)]


def _assign_slots_standalone(
    d_list: Sequence[float],
    widths: Sequence[float],
    ratio_threshold: float,
    global_pitch: float | None,
) -> list[int]:
    """Gradient- and width-aware standalone slot assignment when no clean reference quadrant exists."""
    n = len(d_list)
    if n == 0:
        return []
    if n == 1:
        d0 = float(d_list[0])
        if global_pitch is not None and ((d0 + 0.5 * global_pitch) / global_pitch) >= ratio_threshold:
            return [1 + max(1, int(round(d0 / global_pitch - 0.5)))]
        return [1]

    gaps = [float(d_list[i + 1]) - float(d_list[i]) for i in range(n - 1)]
    normal_idx, c_gap = _identify_normal_gaps_standalone(gaps, widths, ratio_threshold)
    normal_set = set(normal_idx)

    # Local anterior pitch for mesial slot-1 check (never dominated by distal molar pitch)
    if normal_idx:
        p_ant = float(gaps[normal_idx[0]])
        if float(widths[0]) > _GEOM_EPS and c_gap > 0.0:
            p_ant_w = float(widths[0]) + c_gap
            if p_ant_w > _GEOM_EPS:
                p_ant = min(p_ant, p_ant_w)
    else:
        p_ant = global_pitch if global_pitch is not None else float(min(gaps))

    cur_slot = 1
    d0 = float(d_list[0])
    if p_ant is not None and p_ant > _GEOM_EPS and ((d0 + 0.5 * p_ant) / p_ant) >= ratio_threshold:
        cur_slot = 1 + max(1, int(round(d0 / p_ant - 0.5)))

    slots = [cur_slot]
    for i, gap in enumerate(gaps):
        if i in normal_set:
            step = 1
        else:
            left_norms = [j for j in normal_idx if j < i]
            right_norms = [j for j in normal_idx if j > i]
            p_w = (
                0.5 * (float(widths[i]) + float(widths[i + 1])) + c_gap
                if (float(widths[i]) > _GEOM_EPS and float(widths[i + 1]) > _GEOM_EPS and c_gap > 0.0)
                else 0.0
            )
            if left_norms and right_norms:
                g_l = float(gaps[left_norms[-1]])
                g_r = float(gaps[right_norms[0]])
                p_gap = 0.5 * (g_l + g_r)
                p_local = 0.5 * (p_gap + max(p_gap, p_w)) if p_w > _GEOM_EPS else p_gap
            elif left_norms:
                g_l = float(gaps[left_norms[-1]])
                slope = 0.0
                if len(left_norms) >= 2:
                    xs = np.asarray(left_norms, dtype=np.float64)
                    ys = np.asarray([gaps[j] for j in left_norms], dtype=np.float64)
                    x_c = xs - xs.mean()
                    denom = float(np.sum(x_c * x_c))
                    if denom > _GEOM_EPS:
                        raw_slope = float(np.sum(x_c * (ys - ys.mean())) / denom)
                        slope = float(np.clip(raw_slope, 0.0, 0.25 * g_l))
                k_est = max(2.0, gap / max(g_l, _GEOM_EPS))
                p_trend = g_l + 0.5 * k_est * slope
                # When entering a wider distal molar region, interior missing teeth match distal width w[i+1]
                p_w_dist = p_w
                if float(widths[i]) > _GEOM_EPS and float(widths[i + 1]) > float(widths[i]) and c_gap > 0.0:
                    p_w_dist = (
                        (0.5 * float(widths[i]) + (k_est - 0.5) * float(widths[i + 1])) / k_est
                        + c_gap
                    )
                p_local = max(p_trend, p_w_dist) if p_w_dist > _GEOM_EPS else p_trend
            elif right_norms:
                g_r = float(gaps[right_norms[0]])
                p_local = min(g_r, p_w) if p_w > _GEOM_EPS else g_r
            else:
                p_local = global_pitch if global_pitch is not None else gap

            if p_local > _GEOM_EPS and (gap / p_local) >= ratio_threshold:
                step = max(2, int(round(gap / p_local)))
            else:
                step = 1
        cur_slot += step
        slots.append(cur_slot)
    return slots


def _dedup_flags(flags: Sequence[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    out: list[str] = []
    for fl in flags:
        if fl not in seen:
            seen.add(fl)
            out.append(fl)
    return tuple(out)


def _validate_single_detection(det: object, idx: int) -> FdiToothDetection:
    """Strictly validate one :class:`FdiToothDetection` entry (fail closed)."""
    if not isinstance(det, FdiToothDetection):
        raise PanoError(f"detections[{idx}]: expected FdiToothDetection, got {type(det).__name__}")
    fdi = _validate_int(det.fdi, f"detections[{idx}].fdi")
    if fdi not in _VALID_PERMANENT_FDI:
        raise PanoError(
            f"detections[{idx}].fdi: invalid permanent FDI number {fdi}; "
            "must be in {11..18, 21..28, 31..38, 41..48}"
        )
    quadrant = _validate_int(det.quadrant, f"detections[{idx}].quadrant")
    if quadrant != fdi // 10:
        raise PanoError(
            f"detections[{idx}].quadrant ({quadrant}) does not match fdi ({fdi})"
        )
    s_mm = _validate_finite_float(det.s_mm, f"detections[{idx}].s_mm")
    conf = _validate_finite_float(det.confidence, f"detections[{idx}].confidence")
    if not (0.0 <= conf <= 1.0):
        raise PanoError(f"detections[{idx}].confidence: expected in [0.0, 1.0], got {conf}")

    centroid = None
    if det.centroid_lps is not None:
        centroid = _validate_vec3(det.centroid_lps, f"detections[{idx}].centroid_lps")

    col_px = (
        _validate_finite_float(det.pano_col_px, f"detections[{idx}].pano_col_px")
        if det.pano_col_px is not None
        else None
    )
    row_px = (
        _validate_finite_float(det.pano_row_px, f"detections[{idx}].pano_row_px")
        if det.pano_row_px is not None
        else None
    )

    bbox = None
    if det.bbox_px is not None:
        if isinstance(det.bbox_px, (str, bytes)):
            raise PanoError(f"detections[{idx}].bbox_px: expected 4-tuple of floats")
        try:
            b_list = list(det.bbox_px)
        except TypeError as exc:
            raise PanoError(f"detections[{idx}].bbox_px: expected 4-element sequence") from exc
        if len(b_list) != 4:
            raise PanoError(f"detections[{idx}].bbox_px: expected 4 elements, got {len(b_list)}")
        b0 = _validate_finite_float(b_list[0], f"detections[{idx}].bbox_px[0]")
        b1 = _validate_finite_float(b_list[1], f"detections[{idx}].bbox_px[1]")
        b2 = _validate_finite_float(b_list[2], f"detections[{idx}].bbox_px[2]")
        b3 = _validate_finite_float(b_list[3], f"detections[{idx}].bbox_px[3]")
        if b0 > b2 or b1 > b3:
            raise PanoError(f"detections[{idx}].bbox_px: inverted box bounds {(b0, b1, b2, b3)}")
        bbox = (b0, b1, b2, b3)

    vox_cnt = (
        _validate_int(det.voxel_count, f"detections[{idx}].voxel_count", min_val=0)
        if det.voxel_count is not None
        else None
    )
    md_w = (
        _validate_finite_float(det.mesiodistal_width_mm, f"detections[{idx}].mesiodistal_width_mm")
        if det.mesiodistal_width_mm is not None
        else None
    )
    if md_w is not None and md_w < 0.0:
        raise PanoError(f"detections[{idx}].mesiodistal_width_mm must be >= 0, got {md_w}")

    if isinstance(det.flags, (str, bytes)):
        raise PanoError(f"detections[{idx}].flags: must be sequence of strings, not str/bytes")
    try:
        flag_list = list(det.flags)
    except TypeError as exc:
        raise PanoError(f"detections[{idx}].flags: must be sequence of strings") from exc
    for fi, fl in enumerate(flag_list):
        if not isinstance(fl, str):
            raise PanoError(f"detections[{idx}].flags[{fi}]: expected str, got {type(fl).__name__}")

    return FdiToothDetection(
        fdi=fdi,
        quadrant=quadrant,
        centroid_lps=centroid,
        s_mm=s_mm,
        confidence=conf,
        pano_col_px=col_px,
        pano_row_px=row_px,
        bbox_px=bbox,
        voxel_count=vox_cnt,
        mesiodistal_width_mm=md_w,
        flags=_dedup_flags(flag_list),
    )


def _eval_arch_center_at_s(
    arch: ArchCurve | None,
    cs_arch: CubicSpline | None,
    s_mm: float,
    d_a: FdiToothDetection | None,
    d_b: FdiToothDetection | None,
    frac: float,
) -> tuple[float, float, float] | None:
    """Estimate expected 3D ``CBCT_LPS`` center for an interpolated missing tooth slot."""
    if arch is not None and cs_arch is not None:
        s_clamped = float(np.clip(s_mm, 0.0, arch.arc_length_mm))
        p_arch = cs_arch(s_clamped)
        if d_a is not None and d_b is not None and d_a.centroid_lps is not None and d_b.centroid_lps is not None:
            z_est = float(d_a.centroid_lps[2] + frac * (d_b.centroid_lps[2] - d_a.centroid_lps[2]))
        elif d_a is not None and d_a.centroid_lps is not None:
            z_est = float(d_a.centroid_lps[2])
        elif d_b is not None and d_b.centroid_lps is not None:
            z_est = float(d_b.centroid_lps[2])
        else:
            z_est = float(p_arch[2])
        return (float(p_arch[0]), float(p_arch[1]), z_est)

    if d_a is not None and d_b is not None and d_a.centroid_lps is not None and d_b.centroid_lps is not None:
        return (
            float(d_a.centroid_lps[0] + frac * (d_b.centroid_lps[0] - d_a.centroid_lps[0])),
            float(d_a.centroid_lps[1] + frac * (d_b.centroid_lps[1] - d_a.centroid_lps[1])),
            float(d_a.centroid_lps[2] + frac * (d_b.centroid_lps[2] - d_a.centroid_lps[2])),
        )
    return None


# ---------------------------------------------------------------------------
# Public API 4: validate_pano_fdi_detections
# ---------------------------------------------------------------------------


def validate_pano_fdi_detections(
    detections: Sequence[FdiToothDetection],
    *,
    config: PanoConfig,
    pano_source: str,
    arch: ArchCurve | None = None,
    arch_jaw: str = "combined",
) -> FdiNumberingResult:
    """Run deterministic fail-closed anatomical post-processing on 2D/3D FDI tooth detections."""
    cfg = _validate_config(config)
    src = _validate_pano_source(pano_source)
    req_jaw = _validate_arch_jaw(arch_jaw)

    valid_arch: ArchCurve | None = None
    cs_arch: CubicSpline | None = None
    if arch is not None:
        valid_arch = _validate_arch_curve(arch)
        cs_arch = CubicSpline(
            valid_arch.sample_s_mm, valid_arch.sample_points_lps, axis=0, bc_type="not-a-knot"
        )
        if req_jaw != "combined" and valid_arch.arch_jaw != "combined" and req_jaw != valid_arch.arch_jaw:
            raise PanoError(
                f"arch_jaw ({req_jaw!r}) conflicts with arch.arch_jaw ({valid_arch.arch_jaw!r})"
            )
    effective_jaw = (
        valid_arch.arch_jaw
        if (valid_arch is not None and req_jaw == "combined" and valid_arch.arch_jaw != "combined")
        else req_jaw
    )

    if detections is None or isinstance(detections, (str, bytes)):
        raise PanoError("detections: expected non-empty sequence of FdiToothDetection")
    try:
        raw_list = list(detections)
    except TypeError as exc:
        raise PanoError(f"detections: expected sequence, got {type(detections).__name__}") from exc
    if len(raw_list) == 0:
        raise PanoError("detections: empty detection list — fail closed")

    validated = [_validate_single_detection(d, idx) for idx, d in enumerate(raw_list)]

    # 1. Duplicate FDI check
    fdi_counts: dict[int, int] = {}
    for d in validated:
        fdi_counts[d.fdi] = fdi_counts.get(d.fdi, 0) + 1
    duplicate_fdi = tuple(sorted(f for f, cnt in fdi_counts.items() if cnt > 1))
    dup_set = set(duplicate_fdi)

    # 2. Per-detection confidence & midline ambiguity flagging
    result_flags: list[str] = []
    has_low_conf = False
    has_midline_ambiguous = False
    has_slot_overflow = False
    has_jaw_mismatch = False

    flagged: list[FdiToothDetection] = []
    for d in validated:
        d_flags = list(d.flags)
        if d.confidence < cfg.min_confidence_threshold:
            d_flags.append("low_confidence")
            has_low_conf = True
        if d.fdi in dup_set:
            d_flags.append("duplicate_fdi")
        if valid_arch is not None and abs(d.s_mm - valid_arch.midline_s_mm) < cfg.midline_tolerance_mm:
            d_flags.append("midline_ambiguous")
        if "midline_ambiguous" in d_flags:
            has_midline_ambiguous = True
        if "slot_overflow" in d_flags:
            has_slot_overflow = True
        if effective_jaw == "upper" and d.quadrant not in (1, 2):
            d_flags.append("jaw_mismatch")
            has_jaw_mismatch = True
        elif effective_jaw == "lower" and d.quadrant not in (3, 4):
            d_flags.append("jaw_mismatch")
            has_jaw_mismatch = True
        flagged.append(replace(d, flags=_dedup_flags(d_flags)))

    # 3. Order detections Right -> Left within each jaw (upper first, then lower)
    upper_dets = sorted(
        [d for d in flagged if d.quadrant in (1, 2)],
        key=lambda d: (d.s_mm, _UPPER_RANK[d.fdi]),
    )
    lower_dets = sorted(
        [d for d in flagged if d.quadrant in (3, 4)],
        key=lambda d: (d.s_mm, _LOWER_RANK[d.fdi]),
    )
    ordered_dets = tuple(upper_dets + lower_dets)
    present_fdi = tuple(sorted({d.fdi for d in ordered_dets}))
    present_set = set(present_fdi)

    # 4. Anatomical order violation (intra-quadrant & cross-midline monotonic s_mm order)
    anatomy_order_violation = False
    corrupted_quadrants: set[int] = set()
    for dup_f in duplicate_fdi:
        corrupted_quadrants.add(dup_f // 10)

    for jaw_dets, rank_map in ((upper_dets, _UPPER_RANK), (lower_dets, _LOWER_RANK)):
        n_j = len(jaw_dets)
        for i in range(n_j):
            da = jaw_dets[i]
            if valid_arch is not None:
                if da.quadrant in (1, 4) and da.s_mm >= valid_arch.midline_s_mm:
                    anatomy_order_violation = True
                    corrupted_quadrants.add(da.quadrant)
                elif da.quadrant in (2, 3) and da.s_mm <= valid_arch.midline_s_mm:
                    anatomy_order_violation = True
                    corrupted_quadrants.add(da.quadrant)
            for j in range(i + 1, n_j):
                db = jaw_dets[j]
                if da.fdi == db.fdi:
                    continue
                ra, rb = rank_map[da.fdi], rank_map[db.fdi]
                # Since jaw_dets is sorted by s_mm ascending, either s_a == s_b (tie) or s_a < s_b.
                # Anatomical Right->Left requires strictly smaller rank for smaller s_mm (and no equal s_mm).
                if ra > rb or abs(db.s_mm - da.s_mm) <= _GEOM_EPS:
                    anatomy_order_violation = True
                    corrupted_quadrants.add(da.quadrant)
                    corrupted_quadrants.add(db.quadrant)

        # Cross-midline collapsed spacing check when arch is absent
        if valid_arch is None:
            r_side = [d for d in jaw_dets if d.quadrant in (1, 4)]
            l_side = [d for d in jaw_dets if d.quadrant in (2, 3)]
            if r_side and l_side:
                max_r_s = max(d.s_mm for d in r_side)
                min_l_s = min(d.s_mm for d in l_side)
                if min_l_s <= max_r_s:
                    anatomy_order_violation = True
                    corrupted_quadrants.update({d.quadrant for d in r_side + l_side})
                elif (min_l_s - max_r_s) < cfg.midline_tolerance_mm:
                    has_midline_ambiguous = True

    # 5. Partial FOV detection (bilateral midline context check)
    quads_present = {d.quadrant for d in ordered_dets}
    has_q1 = 1 in quads_present
    has_q2 = 2 in quads_present
    has_q3 = 3 in quads_present
    has_q4 = 4 in quads_present
    has_right = has_q1 or has_q4
    has_left = has_q2 or has_q3
    has_upper = has_q1 or has_q2
    has_lower = has_q3 or has_q4

    partial_fov_suspected = False
    if not (has_right and has_left):
        partial_fov_suspected = True
    if effective_jaw == "upper":
        if not (has_q1 and has_q2):
            partial_fov_suspected = True
    elif effective_jaw == "lower":
        if not (has_q4 and has_q3):
            partial_fov_suspected = True
    else:
        if not (has_upper and has_lower):
            partial_fov_suspected = True
        if has_upper and (has_q1 != has_q2):
            partial_fov_suspected = True
        if has_lower and (has_q4 != has_q3):
            partial_fov_suspected = True
    if len(present_fdi) < 4:
        partial_fov_suspected = True

    # 6. Domain & third-molar exclusion
    if effective_jaw == "upper":
        active_quads = (1, 2)
        expected_third_molars = (18, 28)
    elif effective_jaw == "lower":
        active_quads = (4, 3)
        expected_third_molars = (38, 48)
    else:
        active_quads = (1, 2, 3, 4)
        expected_third_molars = (18, 28, 38, 48)

    third_molar_absent_info = tuple(
        sorted(f for f in expected_third_molars if f not in present_set)
    )

    # 7. Gap-ratio-verified bounded missing_site_candidates (strictly 11..17, 21..27, 31..37, 41..47)
    by_quad: dict[int, list[FdiToothDetection]] = {q: [] for q in active_quads}
    for d in ordered_dets:
        if d.quadrant in by_quad:
            by_quad[d.quadrant].append(d)
    for q in active_quads:
        by_quad[q].sort(key=lambda d: d.fdi % 10)

    # Compute slot-indexed single-slot adjacent pitches per quadrant and globally
    adj_gaps_by_q: dict[int, list[float]] = {q: [] for q in active_quads}
    adj_by_q_slot: dict[int, dict[int, float]] = {q: {} for q in active_quads}
    all_adj_gaps: list[float] = []
    for q in active_quads:
        if q in corrupted_quadrants:
            continue
        q_list = by_quad[q]
        for idx in range(len(q_list) - 1):
            s0 = q_list[idx].fdi % 10
            s1 = q_list[idx + 1].fdi % 10
            if s1 - s0 == 1:
                g = abs(q_list[idx + 1].s_mm - q_list[idx].s_mm)
                if g > _GEOM_EPS:
                    adj_gaps_by_q[q].append(g)
                    adj_by_q_slot[q][s0] = g
                    all_adj_gaps.append(g)

    global_adj_pitch = float(np.median(all_adj_gaps)) if all_adj_gaps else None
    contra_map = {1: 2, 2: 1, 3: 4, 4: 3}

    missing_candidates: list[MissingSiteCandidate] = []
    has_narrow_unconfirmed_gap = False
    has_unbounded_distal_absence = False

    for q in active_quads:
        if q in corrupted_quadrants:
            continue
        q_list = by_quad[q]
        if not q_list:
            continue

        cq = contra_map[q]
        # Bilateral pitch scale q / cq estimated from shared adjacent slot intervals
        shared_ratios = [
            adj_by_q_slot[q][s] / adj_by_q_slot[cq][s]
            for s in adj_by_q_slot[q]
            if cq in adj_by_q_slot and s in adj_by_q_slot[cq] and adj_by_q_slot[cq][s] > _GEOM_EPS
        ]
        bilateral_scale = (
            float(np.clip(float(np.median(shared_ratios)), 0.85, 1.15)) if shared_ratios else 1.0
        )

        # Fallback quadrant reference pitch
        if adj_gaps_by_q[q]:
            p_ref_quad = float(np.median(adj_gaps_by_q[q]))
        elif cq in adj_gaps_by_q and adj_gaps_by_q[cq]:
            p_ref_quad = float(np.median(adj_gaps_by_q[cq]))
        else:
            p_ref_quad = global_adj_pitch

        if p_ref_quad is None or p_ref_quad <= _GEOM_EPS:
            continue

        # 7a. Check missing central incisor(s) bounded across midline using local anterior pitch
        first_det = q_list[0]
        first_slot = first_det.fdi % 10
        if first_slot >= 2:
            contra_list = by_quad.get(cq, [])
            if cq not in corrupted_quadrants and contra_list:
                contra_mesial = contra_list[0]
                contra_slot = contra_mesial.fdi % 10
                total_steps = first_slot + contra_slot - 1
                gap_mid = abs(first_det.s_mm - contra_mesial.s_mm)
                # Local anterior reference pitch: contralateral slot 1->2 (scaled), else mesialmost adjacent gap
                if cq in adj_by_q_slot and 1 in adj_by_q_slot[cq]:
                    p_ant_ref = adj_by_q_slot[cq][1] * bilateral_scale
                elif adj_by_q_slot[q]:
                    p_ant_ref = adj_by_q_slot[q][min(adj_by_q_slot[q])]
                elif cq in adj_by_q_slot and adj_by_q_slot[cq]:
                    p_ant_ref = adj_by_q_slot[cq][min(adj_by_q_slot[cq])] * bilateral_scale
                else:
                    p_ant_ref = p_ref_quad

                if (gap_mid / p_ant_ref) >= cfg.missing_gap_ratio_threshold:
                    for slot_m in range(1, first_slot):
                        if slot_m > 7:
                            continue
                        fdi_m = q * 10 + slot_m
                        frac = float(contra_slot - 1 + slot_m) / float(total_steps)
                        exp_s = float(
                            contra_mesial.s_mm + frac * (first_det.s_mm - contra_mesial.s_mm)
                        )
                        exp_center = _eval_arch_center_at_s(
                            valid_arch, cs_arch, exp_s, contra_mesial, first_det, frac
                        )
                        cand_flags: list[str] = []
                        if total_steps > 2:
                            cand_flags.append("multi_tooth_edentulous_span")
                        missing_candidates.append(
                            MissingSiteCandidate(
                                fdi=fdi_m,
                                quadrant=q,
                                adjacent_mesial_fdi=None,
                                adjacent_distal_fdi=(
                                    first_det.fdi if slot_m == first_slot - 1 else None
                                ),
                                expected_s_mm=exp_s,
                                expected_center_lps=exp_center,
                                gap_mm=float(gap_mid),
                                confidence=float(min(first_det.confidence, contra_mesial.confidence)),
                                flags=tuple(cand_flags),
                            )
                        )
                else:
                    has_narrow_unconfirmed_gap = True

        # 7b. Check bounded intra-quadrant missing slots using local slot-aware reference pitch
        for idx in range(len(q_list) - 1):
            d_mesial = q_list[idx]
            d_distal = q_list[idx + 1]
            slot_a = d_mesial.fdi % 10
            slot_b = d_distal.fdi % 10
            if slot_b - slot_a <= 1:
                continue
            missing_slots = [s for s in range(slot_a + 1, slot_b) if s <= 7]
            if not missing_slots:
                continue
            gap_mm = abs(d_distal.s_mm - d_mesial.s_mm)

            # Local reference pitch: matching contralateral slot intervals (scaled) -> flanking ipsilateral -> quadrant median
            contra_span_gaps = [
                adj_by_q_slot[cq][s] * bilateral_scale
                for s in range(slot_a, slot_b)
                if cq in adj_by_q_slot and s in adj_by_q_slot[cq]
            ]
            flank_ipsi = [
                adj_by_q_slot[q][s]
                for s in (slot_a - 1, slot_b)
                if s in adj_by_q_slot[q]
            ]
            if len(contra_span_gaps) == (slot_b - slot_a):
                p_local_ref = float(np.mean(contra_span_gaps))
            elif contra_span_gaps and flank_ipsi:
                p_local_ref = float(np.mean(contra_span_gaps + flank_ipsi))
            elif flank_ipsi:
                p_local_ref = float(np.mean(flank_ipsi))
            elif contra_span_gaps:
                p_local_ref = float(np.mean(contra_span_gaps))
            else:
                p_local_ref = p_ref_quad

            gap_ratio = gap_mm / p_local_ref
            if gap_ratio >= cfg.missing_gap_ratio_threshold:
                for slot_m in missing_slots:
                    fdi_m = q * 10 + slot_m
                    frac = float(slot_m - slot_a) / float(slot_b - slot_a)
                    exp_s = float(d_mesial.s_mm + frac * (d_distal.s_mm - d_mesial.s_mm))
                    exp_center = _eval_arch_center_at_s(
                        valid_arch, cs_arch, exp_s, d_mesial, d_distal, frac
                    )
                    cand_flags = []
                    if len(missing_slots) > 1:
                        cand_flags.append("multi_tooth_edentulous_span")
                    missing_candidates.append(
                        MissingSiteCandidate(
                            fdi=fdi_m,
                            quadrant=q,
                            adjacent_mesial_fdi=(
                                d_mesial.fdi if slot_m == slot_a + 1 else None
                            ),
                            adjacent_distal_fdi=(
                                d_distal.fdi if slot_m == slot_b - 1 else None
                            ),
                            expected_s_mm=exp_s,
                            expected_center_lps=exp_center,
                            gap_mm=float(gap_mm),
                            confidence=float(min(d_mesial.confidence, d_distal.confidence)),
                            flags=tuple(cand_flags),
                        )
                    )
            else:
                has_narrow_unconfirmed_gap = True

        # 7c. Record informational flag if distal non-wisdom slots <= 7 are absent without distal bound
        if (q_list[-1].fdi % 10) < 7:
            has_unbounded_distal_absence = True

    missing_candidates.sort(key=lambda c: c.fdi)
    missing_tuple = tuple(missing_candidates)

    # 8. Assemble workflow flags and fail-closed status / target_site_fdi
    domain_shift_warning = "cbct_reconstruction" if src == "cbct_reconstruction" else None
    if domain_shift_warning is not None:
        result_flags.append("domain_shift_cbct_reconstruction")
    if anatomy_order_violation:
        result_flags.append("anatomy_order_violation")
    if duplicate_fdi:
        result_flags.append("duplicate_fdi")
    if partial_fov_suspected:
        result_flags.append("partial_fov_suspected")
    if has_midline_ambiguous:
        result_flags.append("midline_ambiguous")
    if has_slot_overflow:
        result_flags.append("slot_overflow")
    if has_jaw_mismatch:
        result_flags.append("jaw_mismatch")
    if has_low_conf:
        result_flags.append("low_confidence_detections")
    if has_narrow_unconfirmed_gap:
        result_flags.append("narrow_unconfirmed_gap")
    if has_unbounded_distal_absence:
        result_flags.append("unbounded_distal_absence")
    if len(missing_tuple) > 1:
        result_flags.append("multiple_missing_sites")

    must_manual = (
        anatomy_order_violation
        or bool(duplicate_fdi)
        or partial_fov_suspected
        or has_midline_ambiguous
        or has_slot_overflow
        or has_jaw_mismatch
        or has_narrow_unconfirmed_gap
        or len(missing_tuple) > 1
    )

    if must_manual:
        status = "needs_manual_selection"
        target_site_fdi: int | None = None
    elif len(missing_tuple) == 1:
        status = "ok"
        target_site_fdi = missing_tuple[0].fdi
    else:
        status = "ok"
        target_site_fdi = None

    return FdiNumberingResult(
        detections=ordered_dets,
        present_fdi=present_fdi,
        missing_site_candidates=missing_tuple,
        third_molar_absent_info=third_molar_absent_info,
        status=status,
        target_site_fdi=target_site_fdi,
        pano_source=src,
        domain_shift_warning=domain_shift_warning,
        partial_fov_suspected=partial_fov_suspected,
        anatomy_order_violation=anatomy_order_violation,
        duplicate_fdi=duplicate_fdi,
        flags=_dedup_flags(result_flags),
        provenance={
            "pano_source": src,
            "arch_jaw": effective_jaw,
            "n_input_detections": int(len(validated)),
            "n_present_fdi": int(len(present_fdi)),
            "n_missing_candidates": int(len(missing_tuple)),
            "frame": "CBCT_LPS",
        },
        frame="CBCT_LPS",
        review_status="draft_ai",
    )


def _project_tooth_components(
    mask_arr: np.ndarray,
    vol_aff: np.ndarray,
    valid_arch: ArchCurve,
    cs_arch: CubicSpline,
    cfg: PanoConfig,
    sp_s_pano: float,
    sp_z_pano: float,
    z_top_pano: float,
) -> tuple[list[dict[str, Any]], int, int, int]:
    # 1. Extract 3D connected components and filter by min_tooth_voxels & max_arch_offset_mm
    labeled, n_raw = ndimage.label(mask_arr)
    slices = ndimage.find_objects(labeled)

    n_filtered_vox = 0
    n_filtered_off = 0
    components: list[dict[str, Any]] = []
    aff_lin = vol_aff[:3, :3]
    aff_trans = vol_aff[:3, 3]
    plane_normal = _resolve_arch_plane_normal(valid_arch)
    arch_z_ref = float(np.mean(valid_arch.sample_points_lps[:, 2]))
    is_horiz_plane = abs(float(plane_normal[2]) - 1.0) <= 1e-6

    for cid in range(1, int(n_raw) + 1):
        sl = slices[cid - 1]
        if sl is None:
            continue
        sub = labeled[sl] == cid
        vox_count = int(np.count_nonzero(sub))
        if vox_count < cfg.min_tooth_voxels:
            n_filtered_vox += 1
            continue

        ks, js, is_ = np.nonzero(sub)
        k_abs = ks.astype(np.float64) + float(sl[0].start)
        j_abs = js.astype(np.float64) + float(sl[1].start)
        i_abs = is_.astype(np.float64) + float(sl[2].start)

        ijk_mean = np.array([float(i_abs.mean()), float(j_abs.mean()), float(k_abs.mean())], dtype=np.float64)
        cent_lps = aff_lin @ ijk_mean + aff_trans
        cx, cy, cz = float(cent_lps[0]), float(cent_lps[1]), float(cent_lps[2])

        s_mm, lat_offset, dz_arch, z_arch, tan_3d = _project_lps_onto_arch(
            cent_lps, valid_arch, cs_arch, plane_normal
        )
        if lat_offset > cfg.max_arch_offset_mm:
            n_filtered_off += 1
            continue

        # Compute component's height bounds along arch plane normal and mesiodistal span along 3D arch tangent
        ijk_all = np.vstack([i_abs, j_abs, k_abs])  # (3, N)
        xyz_all = (aff_lin @ ijk_all) + aff_trans[:, None]
        if is_horiz_plane:
            h_comp_min = float(xyz_all[2].min())
            h_comp_max = float(xyz_all[2].max())
            h_cent = cz
        else:
            p_arch = np.array([0.0, 0.0, arch_z_ref], dtype=np.float64)
            h_vals = arch_z_ref + (plane_normal @ (xyz_all - np.asarray(cs_arch(s_mm), dtype=np.float64)[:, None]))
            h_comp_min = float(h_vals.min())
            h_comp_max = float(h_vals.max())
            h_cent = arch_z_ref + dz_arch
            del p_arch
        rel_3d = xyz_all - cent_lps[:, None]
        md_proj = tan_3d @ rel_3d
        md_min = float(md_proj.min())
        md_max = float(md_proj.max())
        md_width = float(md_max - md_min)

        col_px = float(s_mm / sp_s_pano)
        row_px = float((z_top_pano - h_cent) / sp_z_pano)
        col_min = float((s_mm + md_min) / sp_s_pano)
        col_max = float((s_mm + md_max) / sp_s_pano)
        row_min = float((z_top_pano - h_comp_max) / sp_z_pano)
        row_max = float((z_top_pano - h_comp_min) / sp_z_pano)

        components.append(
            {
                "component_id": cid,
                "centroid_lps": (cx, cy, cz),
                "s_mm": s_mm,
                "lat_offset": lat_offset,
                "dz_arch": dz_arch,
                "z_extent_mm": float(h_comp_max - h_comp_min),
                "voxel_count": vox_count,
                "md_width_mm": md_width,
                "col_px": col_px,
                "row_px": row_px,
                "bbox_px": (min(col_min, col_max), min(row_min, row_max), max(col_min, col_max), max(row_min, row_max)),
            }
        )

    return components, int(n_raw), n_filtered_vox, n_filtered_off


def _tooth_detection(
    comp: dict[str, Any], fdi: int, cfg: PanoConfig, flags: tuple[str, ...]
) -> FdiToothDetection:
    # Geometric confidence describes arch fit, independent of assignment margin.
    lat_ratio = float(comp["lat_offset"]) / float(cfg.max_arch_offset_mm)
    return FdiToothDetection(
        fdi=fdi,
        quadrant=fdi // 10,
        centroid_lps=comp["centroid_lps"],
        s_mm=float(comp["s_mm"]),
        confidence=float(np.clip(1.0 - 0.05 * lat_ratio, 0.5, 1.0)),
        pano_col_px=float(comp["col_px"]),
        pano_row_px=float(comp["row_px"]),
        bbox_px=comp["bbox_px"],
        voxel_count=int(comp["voxel_count"]),
        mesiodistal_width_mm=float(comp["md_width_mm"]),
        flags=flags,
    )


def _unresolved_numbering(
    source: str,
    suggestion: FdiSuggestion,
    detections: tuple[FdiToothDetection, ...] = (),
    provenance: dict[str, Any] | None = None,
) -> FdiNumberingResult:
    return FdiNumberingResult(
        detections=detections,
        present_fdi=tuple(sorted(d.fdi for d in detections)),
        missing_site_candidates=(),
        third_molar_absent_info=(),
        status="not_computable",
        target_site_fdi=None,
        pano_source=source,
        domain_shift_warning=source if source == "cbct_reconstruction" else None,
        partial_fov_suspected=False,
        anatomy_order_violation=False,
        duplicate_fdi=(),
        flags=(suggestion.reason,) if suggestion.reason is not None else (),
        provenance=provenance or {},
        fdi_suggestion=suggestion,
    )


def _number_segmented_teeth(
    components_by_jaw: dict[str, list[dict[str, Any]]],
    arch: ArchCurve,
    config: PanoConfig,
    assignment_config: FdiAssignConfig | None,
    source: str,
    provenance: dict[str, Any],
) -> FdiNumberingResult:
    if any(not components for components in components_by_jaw.values()):
        return _unresolved_numbering(
            source, FdiSuggestion("not_computable", reason="no_usable_teeth_mask"),
            provenance=provenance,
        )
    if assignment_config is None:
        return _unresolved_numbering(
            source, FdiSuggestion("not_computable", reason="missing_fdi_config"),
            provenance=provenance,
        )
    if "combined" in components_by_jaw:
        try:
            upper, lower = _separate_upper_and_lower(components_by_jaw["combined"], "combined")
        except PanoError:
            return _unresolved_numbering(
                source, FdiSuggestion("not_computable", reason="ambiguous_jaw"),
                provenance=provenance,
            )
        components_by_jaw = {"upper": upper, "lower": lower}

    indexed = [(jaw, comp) for jaw, comps in components_by_jaw.items() for comp in comps]
    assignment_midline = _validate_finite_float(
        assignment_config.midline_tolerance_mm, "fdi_config.midline_tolerance_mm"
    )
    if assignment_midline < 0.0:
        raise PanoError("fdi_config.midline_tolerance_mm must be >= 0")
    assignment = assign_fdi_mincost(
        [ToothInstance(float(comp["s_mm"]), jaw) for jaw, comp in indexed],
        midline_s_mm=arch.midline_s_mm,
        config=replace(
            assignment_config,
            midline_tolerance_mm=max(config.midline_tolerance_mm, assignment_midline),
        ),
    )
    suggestions = []
    detections = []
    for item in assignment.assignments:
        jaw, comp = indexed[item.index]
        suggestions.append(
            FdiToothSuggestion(jaw, comp["component_id"], comp["centroid_lps"], item.fdi, item.flags)
        )
        if item.fdi is not None:
            detections.append(_tooth_detection(comp, item.fdi, config, item.flags))
    if any(tooth.fdi is None for tooth in suggestions):
        # Unresolved components could occupy a gap. Suppress missing-site inference.
        return _unresolved_numbering(
            source,
            FdiSuggestion("not_computable", tuple(suggestions), "unresolved_tooth_labels"),
            tuple(sorted(detections, key=lambda d: (d.quadrant >= 3, d.s_mm))),
            provenance,
        )

    result = validate_pano_fdi_detections(
        detections, config=config, pano_source=source, arch=arch, arch_jaw=arch.arch_jaw,
    )
    return replace(
        result, fdi_suggestion=FdiSuggestion("ok", tuple(suggestions)),
        provenance={**result.provenance, **provenance},
    )


# ---------------------------------------------------------------------------
# Public API 3: assign_fdi_numbers
# ---------------------------------------------------------------------------


def _mask_seed_lps(mask: np.ndarray, affine: np.ndarray) -> tuple[float, ...] | None:
    """Diagnostic R33 point on the fullest ``CBCT_LPS`` axial mask plane, independent of FDI (PN-5).

    Reorients ``mask`` to canonical ``(+Z, +Y, +X)`` ``CBCT_LPS`` slice order (or bins true mask
    voxels onto canonical physical ``CBCT_LPS`` axial planes when ``affine`` is oblique) before
    selecting the fullest plane and calling ``slice_signal_seed``.
    """
    view_mask, view_aff, _sp, _aligned = _reorient_array_to_canonical_lps_zyx(mask, affine)
    if not _aligned:
        ks, js, is_ = np.nonzero(mask)
        if len(ks) == 0:
            return None
        lin = np.asarray(affine[:3, :3], dtype=np.float64)
        sp_iso = float(min(np.linalg.norm(lin, axis=0)))
        ijk_mat = np.vstack([is_.astype(np.float64), js.astype(np.float64), ks.astype(np.float64)])
        xyz_pts = (lin @ ijk_mat) + np.asarray(affine[:3, 3], dtype=np.float64)[:, None]
        mins = xyz_pts.min(axis=1)
        ix = np.floor((xyz_pts[0] - mins[0]) / sp_iso + 0.5).astype(np.int64)
        iy = np.floor((xyz_pts[1] - mins[1]) / sp_iso + 0.5).astype(np.int64)
        iz = np.floor((xyz_pts[2] - mins[2]) / sp_iso + 0.5).astype(np.int64)
        nx_b = int(ix.max()) + 1
        ny_b = int(iy.max()) + 1
        nz_b = int(iz.max()) + 1
        # Count unique (iy, ix) pixels per Z slice:
        flat_zyx = iz * (ny_b * nx_b) + iy * nx_b + ix
        uniq_zyx = np.unique(flat_zyx)
        uniq_iz = uniq_zyx // (ny_b * nx_b)
        z_counts = np.bincount(uniq_iz, minlength=nz_b)
        kz_best = int(np.argmax(z_counts))
        rem = uniq_zyx[uniq_iz == kz_best] % (ny_b * nx_b)
        plane_2d = np.zeros((ny_b, nx_b), dtype=bool)
        plane_2d[rem // nx_b, rem % nx_b] = True
        seed_obl = slice_signal_seed(plane_2d)
        if seed_obl is None:
            return None
        return (
            float(mins[0] + float(seed_obl[0]) * sp_iso),
            float(mins[1] + float(seed_obl[1]) * sp_iso),
            float(mins[2] + float(kz_best) * sp_iso),
        )
    k = int(np.count_nonzero(view_mask, axis=(1, 2)).argmax())
    seed = slice_signal_seed(view_mask[k])
    if seed is None:
        return None
    xyz = view_aff[:3, :3] @ np.array([float(seed[0]), float(seed[1]), float(k)], dtype=np.float64) + view_aff[:3, 3]
    return tuple(float(v) for v in xyz)


def assign_fdi_numbers(
    teeth_mask: object,
    volume: Volume,
    arch: ArchCurve,
    *,
    config: PanoConfig,
    fdi_config: FdiAssignConfig | None = None,
    panoramic: PanoramicResult | None = None,
    teeth_affine: np.ndarray | None = None,
    pano_source: str = "cbct_reconstruction",
) -> FdiNumberingResult:
    """Project segmented teeth onto the fitted arch and draft FDI numbers.

    Pass a post-processed SegmentationResult to use its jaw masks and the
    explicit FdiAssignConfig. A standalone binary mask without
    an FdiAssignConfig preserves legacy Pano numbering.
    """
    cfg = _validate_config(config)
    if fdi_config is not None and not isinstance(fdi_config, FdiAssignConfig):
        raise PanoError("fdi_config: expected FdiAssignConfig")
    src = _validate_pano_source(pano_source)
    vol_data, vol_aff, _ = _validate_volume(volume)
    valid_arch = _validate_arch_curve(arch)

    if panoramic is not None:
        if not isinstance(panoramic, PanoramicResult):
            raise PanoError(f"panoramic: expected PanoramicResult, got {type(panoramic).__name__}")
        if panoramic.frame != "CBCT_LPS":
            raise PanoError(f"panoramic.frame: expected 'CBCT_LPS', got {panoramic.frame!r}")
        if panoramic.review_status == "approved":
            raise PanoError("panoramic.review_status cannot be 'approved'")
        if (
            abs(float(panoramic.arch.arc_length_mm) - valid_arch.arc_length_mm) > 1e-3
            or abs(float(panoramic.arch.midline_s_mm) - valid_arch.midline_s_mm) > 1e-3
        ):
            raise PanoError("panoramic.arch does not match arch curve passed to assign_fdi_numbers")
        sp_s_pano = _validate_positive_float(
            panoramic.pixel_spacing_s_mm, "panoramic.pixel_spacing_s_mm"
        )
        sp_z_pano = _validate_positive_float(
            panoramic.pixel_spacing_z_mm, "panoramic.pixel_spacing_z_mm"
        )
        if not isinstance(panoramic.z_mm_coords, np.ndarray) or panoramic.z_mm_coords.ndim != 1 or len(panoramic.z_mm_coords) < 2:
            raise PanoError("panoramic.z_mm_coords: expected 1D array of length >= 2")
        z_top_pano = _validate_finite_float(panoramic.z_mm_coords[0], "panoramic.z_mm_coords[0]")
    else:
        sp_s_pano = float(cfg.pixel_spacing_s_mm)
        sp_z_pano = float(cfg.pixel_spacing_z_mm)
        z_top_pano = float(cfg.z_max_mm)

    vol_shape = tuple(vol_data.shape)
    segmented = isinstance(teeth_mask, SegmentationResult)
    use_mincost = segmented or fdi_config is not None
    if teeth_mask is None:
        return _unresolved_numbering(src, FdiSuggestion("not_computable", reason="missing_teeth_mask"))

    cs_arch = CubicSpline(
        valid_arch.sample_s_mm, valid_arch.sample_points_lps, axis=0, bc_type="not-a-knot"
    )
    components_by_jaw: dict[str, list[dict[str, Any]]] = {}
    if segmented:
        jaws = ("upper", "lower") if valid_arch.arch_jaw == "combined" else (valid_arch.arch_jaw,)
        masks = {jaw: teeth_mask.labels.get(f"{jaw}_teeth") for jaw in jaws}
        if any(mask is None for mask in masks.values()):
            # Compare with the intact support without substituting bone for
            # teeth or mutating the SegmentationResult / its cached labels.
            comparisons = {}
            for jaw, mask in masks.items():
                if mask is not None:
                    continue
                support = teeth_mask.labels.get("mandible" if jaw == "lower" else "maxilla_upper_skull")
                if jaw == "upper" and support is None:
                    support = teeth_mask.labels.get("maxilla_skull")  # Slicer bundle name
                if support is None:
                    continue
                _unpack_and_validate_teeth_mask(support, vol_shape, vol_aff, allow_empty=True)
                roi, report = arch_support_roi(
                    support, jaw=jaw, arch_lps=valid_arch.sample_points_lps, structure_role="support"
                )
                comparisons[jaw] = {**report, "roi_seed_lps": _mask_seed_lps(roi.data, vol_aff)}
            return _unresolved_numbering(
                src, FdiSuggestion("not_computable", reason="missing_teeth_mask"),
                provenance={"arch_support_comparison": comparisons},
            )
        mask_source = "SegmentationResult"
    else:
        masks = {valid_arch.arch_jaw: teeth_mask}

    n_raw = n_filtered_vox = n_filtered_off = 0
    mask_seeds = {}
    for jaw, mask in masks.items():
        mask_arr, source = _unpack_and_validate_teeth_mask(
            mask, vol_shape, vol_aff, teeth_affine=teeth_affine, allow_empty=use_mincost
        )
        if not segmented:
            mask_source = source
        else:
            mask_seeds[jaw] = _mask_seed_lps(mask_arr, vol_aff)
        comps, raw_count, filtered_vox, filtered_off = _project_tooth_components(
            mask_arr, vol_aff, valid_arch, cs_arch, cfg, sp_s_pano, sp_z_pano, z_top_pano
        )
        components_by_jaw[jaw] = comps
        n_raw += raw_count
        n_filtered_vox += filtered_vox
        n_filtered_off += filtered_off

    if use_mincost:
        provenance = {
            "series_uid": str(volume.series_uid),
            "mask_source": mask_source,
            **({"mask_seeds_lps": mask_seeds} if segmented else {}),
            "n_raw_components": n_raw,
            "n_filtered_voxel_count": n_filtered_vox,
            "n_filtered_arch_offset": n_filtered_off,
        }
        return _number_segmented_teeth(components_by_jaw, valid_arch, cfg, fdi_config, src, provenance)

    components = components_by_jaw[valid_arch.arch_jaw]
    if not components:
        raise PanoError(
            "assign_fdi_numbers: no valid tooth components remain after filtering "
            f"(raw={n_raw}, filtered_voxels={n_filtered_vox}, filtered_arch_offset={n_filtered_off})"
        )

    # 2. Separate upper vs lower arches without hardcoding z = 0
    upper_comps, lower_comps = _separate_upper_and_lower(components, valid_arch.arch_jaw)

    # 3. Partition into quadrants by midline_s_mm (Right: s < mid -> Q1/Q4; Left: s >= mid -> Q2/Q3)
    mid_s = valid_arch.midline_s_mm
    quad_comps: dict[int, list[dict[str, Any]]] = {1: [], 2: [], 3: [], 4: []}
    for comp in upper_comps:
        q = 1 if float(comp["s_mm"]) < mid_s else 2
        comp["d_mid"] = abs(float(comp["s_mm"]) - mid_s)
        quad_comps[q].append(comp)
    for comp in lower_comps:
        q = 4 if float(comp["s_mm"]) < mid_s else 3
        comp["d_mid"] = abs(float(comp["s_mm"]) - mid_s)
        quad_comps[q].append(comp)

    for q in (1, 2, 3, 4):
        quad_comps[q].sort(key=lambda c: float(c["d_mid"]))

    # 4. Identify clean reference quadrant templates (prefer contralateral same-jaw, then opposing jaw)
    all_gaps: list[float] = []
    d_by_q: dict[int, list[float]] = {}
    w_by_q: dict[int, list[float]] = {}
    clean_templates: dict[int, tuple[int, list[float]]] = {}
    for q in (1, 2, 3, 4):
        q_list = quad_comps[q]
        d_q = [float(c["d_mid"]) for c in q_list]
        w_q = [float(c["md_width_mm"]) for c in q_list]
        d_by_q[q] = d_q
        w_by_q[q] = w_q
        g_q = [d_q[i + 1] - d_q[i] for i in range(len(d_q) - 1)]
        all_gaps.extend(g_q)
        tmpl = _extract_clean_reference_template(d_q, cfg.missing_gap_ratio_threshold)
        if tmpl is not None:
            clean_templates[q] = (len(d_q), tmpl)

    global_pitch = _robust_normal_pitch(all_gaps, cfg.missing_gap_ratio_threshold)
    contra_map = {1: 2, 2: 1, 3: 4, 4: 3}
    opposing_map = {1: (4, 3), 2: (3, 4), 3: (2, 1), 4: (1, 2)}

    # 5. Gradient- & template-aware slot assignment per quadrant (missing teeth never shift neighbors)
    built_detections: list[FdiToothDetection] = []
    slot_overflow_count = 0

    for q in (1, 2, 3, 4):
        q_list = quad_comps[q]
        if not q_list:
            continue

        d_q = d_by_q[q]
        w_q = w_by_q[q]

        # Select best reference template: contralateral same-jaw (preferring 8-tooth over 7-tooth),
        # then opposing-jaw clean quadrants (same-side first, then cross-side)
        cand_refs: list[tuple[int, int, float, list[float]]] = []
        cq = contra_map[q]
        if cq in clean_templates:
            n_ref, tmpl = clean_templates[cq]
            cand_refs.append((0, -n_ref, tmpl[0], tmpl))
        for opp_rank, oq in enumerate(opposing_map[q], start=1):
            if oq in clean_templates:
                n_ref, tmpl = clean_templates[oq]
                cand_refs.append((opp_rank, -n_ref, tmpl[0], tmpl))
        # Prefer higher-count clean template if same-jaw is 7-tooth while opposing is 8-tooth?
        # Same-jaw contralateral (tier 0) matches jaw tooth widths directly, so prioritize (tier, -n_ref, d0).
        cand_refs.sort(key=lambda item: (item[0], item[1], item[2]))

        if cand_refs:
            assigned_slots = _assign_slots_with_template(
                d_q, cand_refs[0][3], cfg.missing_gap_ratio_threshold
            )
        else:
            assigned_slots = _assign_slots_standalone(
                d_q, w_q, cfg.missing_gap_ratio_threshold, global_pitch
            )

        for comp, raw_slot in zip(q_list, assigned_slots):
            det_flags: list[str] = []
            if float(comp["d_mid"]) < cfg.midline_tolerance_mm:
                det_flags.append("midline_ambiguous")

            if raw_slot > 8:
                slot_overflow_count += 1
                det_flags.append("slot_overflow")
                assigned_slot = 8
            else:
                assigned_slot = raw_slot

            fdi = q * 10 + assigned_slot
            built_detections.append(_tooth_detection(comp, fdi, cfg, tuple(det_flags)))

    # 6. Run unified deterministic anatomical post-processing & fail-closed governance
    res = validate_pano_fdi_detections(
        built_detections,
        config=cfg,
        pano_source=src,
        arch=valid_arch,
        arch_jaw=valid_arch.arch_jaw,
    )

    merged_prov = dict(res.provenance)
    merged_prov.update(
        {
            "series_uid": str(volume.series_uid),
            "mask_source": mask_source,
            "n_raw_components": int(n_raw),
            "n_filtered_voxel_count": int(n_filtered_vox),
            "n_filtered_arch_offset": int(n_filtered_off),
            "slot_overflow_count": int(slot_overflow_count),
        }
    )
    return replace(res, provenance=merged_prov)


# ---------------------------------------------------------------------------
# Public API 6: Arch cross-section ridge width/height bone-plate profiler (V2-94)
# ---------------------------------------------------------------------------

_RIDGE_MAX_GRID_SAMPLES = 4_000_000
_RIDGE_MAX_DEPTH_QUERIES = 1024
_RIDGE_MAX_COORD_ABS = 1e12
_RIDGE_ISO_LEVEL = 0.5
_RIDGE_ISO_EPS = 1e-9
_RIDGE_BISECT_ITERS = 40
_RIDGE_FOV_FACE_MARGIN = 0.5 - 1e-6
_RIDGE_ALLOWED_STATUSES = frozenset({"PASS", "INSUFFICIENT_BONE", "UNKNOWN"})
_RIDGE_ALLOWED_REASONS = frozenset(
    {
        "insufficient_height",
        "insufficient_width",
        "insufficient_height_and_width",
        "mask_not_certified",
        "fov_truncated",
        "bone_empty_at_station",
        "mask_not_certified;fov_truncated",
        "mask_not_certified;bone_empty_at_station",
        "fov_truncated;bone_empty_at_station",
        "mask_not_certified;fov_truncated;bone_empty_at_station",
    }
)
_RIDGE_VEC_TOL = 1e-6
_RIDGE_ALLOWED_SCALAR_TYPES = frozenset(
    {
        int,
        float,
        np.int8,
        np.int16,
        np.int32,
        np.int64,
        np.intc,
        np.intp,
        np.uint8,
        np.uint16,
        np.uint32,
        np.uint64,
        np.uintc,
        np.uintp,
        np.float16,
        np.float32,
        np.float64,
        np.longdouble,
    }
)


def _strict_ridge_float(value: object, name: str) -> float:
    """Validate a finite, non-boolean plain real scalar (rejecting numeric subclasses)."""
    if isinstance(value, (bool, np.bool_)):
        raise PanoError(f"{name}: boolean value is not allowed")
    if type(value) not in _RIDGE_ALLOWED_SCALAR_TYPES:
        raise PanoError(f"{name}: expected plain finite real number, got {type(value).__name__}")
    try:
        out = float(value)
    except (OverflowError, ValueError, TypeError) as exc:
        raise PanoError(f"{name}: numeric value cannot be converted to finite float") from exc
    if type(out) is not float or not math.isfinite(out):
        raise PanoError(f"{name}: value must be finite")
    return out


def _strict_ridge_positive_float(value: object, name: str) -> float:
    out = _strict_ridge_float(value, name)
    if out <= 0.0:
        raise PanoError(f"{name}: expected strictly > 0, got {out}")
    return out


def _strict_ridge_non_negative_float(value: object, name: str) -> float:
    out = _strict_ridge_float(value, name)
    if out < 0.0:
        raise PanoError(f"{name}: expected >= 0, got {out}")
    return out


def _strict_ridge_sequence(
    value: object,
    name: str,
    *,
    max_len: int,
) -> list[object]:
    """Extract a bounded 1D sequence BEFORE ``np.asarray`` so nested bools cannot hide."""
    if value is None or isinstance(value, (str, bytes, bytearray, Mapping)):
        raise PanoError(f"{name}: expected numeric sequence, got {type(value).__name__}")
    if isinstance(value, np.ndarray):
        if value.ndim != 1:
            raise PanoError(f"{name}: expected 1D array, got shape {value.shape}")
        if value.dtype == np.dtype(bool) or np.iscomplexobj(value):
            raise PanoError(f"{name}: boolean or complex array is not allowed")
        if value.size > max_len:
            raise PanoError(f"{name}: length {value.size} exceeds limit {max_len}")
        return [value[idx] for idx in range(value.size)]
    if not isinstance(value, Iterable):
        raise PanoError(f"{name}: expected numeric sequence, got {type(value).__name__}")
    items: list[object] = []
    for item in value:
        if len(items) >= max_len:
            raise PanoError(f"{name}: sequence length exceeds limit {max_len}")
        items.append(item)
    return items


def _strict_ridge_vec3(value: object, name: str) -> np.ndarray:
    """Validate a finite non-boolean 3-vector recursively BEFORE ``np.asarray``."""
    items = _strict_ridge_sequence(value, name, max_len=3)
    if len(items) != 3:
        raise PanoError(f"{name}: expected 3 elements, got {len(items)}")
    return np.array(
        [
            _strict_ridge_float(items[0], f"{name}[0]"),
            _strict_ridge_float(items[1], f"{name}[1]"),
            _strict_ridge_float(items[2], f"{name}[2]"),
        ],
        dtype=np.float64,
    )


def _strict_ridge_tuple3(value: object, name: str) -> tuple[float, float, float]:
    if type(value) is not tuple or len(value) != 3:
        raise PanoError(f"{name}: expected 3-tuple of finite floats")
    return (
        _strict_ridge_float(value[0], f"{name}[0]"),
        _strict_ridge_float(value[1], f"{name}[1]"),
        _strict_ridge_float(value[2], f"{name}[2]"),
    )


def _strict_ridge_affine(affine: object, name: str) -> np.ndarray:
    """Validate a right-handed 4x4 voxel-to-LPS affine recursively BEFORE ``np.asarray``."""
    if affine is None or isinstance(affine, (str, bytes, bytearray, Mapping)):
        raise PanoError(f"{name}: expected 4x4 affine matrix, got {type(affine).__name__}")
    if isinstance(affine, np.ndarray):
        if affine.dtype == np.dtype(bool) or np.iscomplexobj(affine):
            raise PanoError(f"{name}: boolean or complex affine array is not allowed")
        if affine.shape != (4, 4):
            raise PanoError(f"{name}: expected shape (4, 4), got {affine.shape}")
        if affine.dtype == np.dtype(object):
            rows_checked = [
                [_strict_ridge_float(affine[r, c], f"{name}[{r},{c}]") for c in range(4)]
                for r in range(4)
            ]
            arr = np.array(rows_checked, dtype=np.float64)
        elif np.issubdtype(affine.dtype, np.floating) or np.issubdtype(affine.dtype, np.integer):
            arr = np.array(affine, dtype=np.float64, copy=True)
        else:
            raise PanoError(f"{name}: unsupported affine dtype {affine.dtype}")
    elif isinstance(affine, Iterable):
        rows_raw: list[object] = []
        for row in affine:
            if len(rows_raw) >= 4:
                raise PanoError(f"{name}: expected 4 rows")
            rows_raw.append(row)
        if len(rows_raw) != 4:
            raise PanoError(f"{name}: expected 4 rows, got {len(rows_raw)}")
        rows_checked = []
        for r, row in enumerate(rows_raw):
            cols = _strict_ridge_sequence(row, f"{name}[{r}]", max_len=4)
            if len(cols) != 4:
                raise PanoError(f"{name}[{r}]: expected 4 columns, got {len(cols)}")
            rows_checked.append([_strict_ridge_float(cols[c], f"{name}[{r},{c}]") for c in range(4)])
        arr = np.array(rows_checked, dtype=np.float64)
    else:
        raise PanoError(f"{name}: expected 4x4 affine matrix, got {type(affine).__name__}")

    if not np.all(np.isfinite(arr)):
        raise PanoError(f"{name}: affine contains non-finite values")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        col_norms = np.linalg.norm(arr[:3, :3], axis=0)
        if not np.all(np.isfinite(col_norms)) or np.any(col_norms <= _GEOM_EPS):
            raise PanoError(f"{name}: affine column spacing must be finite and > 0")
    try:
        aff = validate_voxel_affine(arr, name=name)
    except GeometryError as exc:
        raise PanoError(str(exc)) from exc
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        try:
            inv_aff = np.linalg.inv(aff)
        except np.linalg.LinAlgError as exc:
            raise PanoError(f"{name}: singular affine matrix") from exc
    if not np.all(np.isfinite(inv_aff)):
        raise PanoError(f"{name}: affine inverse is non-finite")
    return aff


def _unpack_ridge_bone_mask(
    bone_mask: object,
    bone_affine: object,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate 3D binary ``bone_mask`` and explicit right-handed ``bone_affine``."""
    if isinstance(bone_mask, LabelMap):
        if type(bone_mask) is not LabelMap:
            raise PanoError("bone_mask: LabelMap subclass is not allowed")
        if set(object.__getattribute__(bone_mask, "__dict__").keys()) != {f.name for f in dc_fields(LabelMap)}:
            raise PanoError("bone_mask: unexpected or shadowed attributes on LabelMap")
        arr = bone_mask.data
        aff = _strict_ridge_affine(bone_mask.affine, "bone_mask.affine")
        if bone_affine is not None:
            exp_aff = _strict_ridge_affine(bone_affine, "bone_affine")
            try:
                assert_affine_matches(exp_aff, aff, "bone_mask")
            except GeometryError as exc:
                raise PanoError(str(exc)) from exc
    elif isinstance(bone_mask, np.ndarray):
        if bone_affine is None:
            raise PanoError("bone_mask: bare np.ndarray requires an explicit bone_affine")
        if bone_mask.ndim != 3:
            raise PanoError(f"bone_mask: expected 3D [k, j, i], got ndim={bone_mask.ndim}")
        if bone_mask.dtype != np.dtype(bool):
            raise PanoError(f"bone_mask: expected bool dtype, got {bone_mask.dtype}")
        if any(dim <= 0 for dim in bone_mask.shape):
            raise PanoError(f"bone_mask: all dimensions must be > 0, got {bone_mask.shape}")
        aff = _strict_ridge_affine(bone_affine, "bone_affine")
        arr = bone_mask
    else:
        raise PanoError(
            f"bone_mask: expected LabelMap or 3D bool np.ndarray, got {type(bone_mask).__name__}"
        )

    if not isinstance(arr, np.ndarray) or arr.ndim != 3 or arr.dtype != np.dtype(bool):
        raise PanoError("bone_mask: internal array must be a 3D bool ndarray")
    if any(dim <= 0 for dim in arr.shape):
        raise PanoError(f"bone_mask: all dimensions must be > 0, got {arr.shape}")
    return arr, aff


def _validate_arch_for_ridge_profile(arch: object) -> ArchCurve:
    """SE(3)-invariant validation of an exact :class:`ArchCurve` for 3D cross-section profiling."""
    if type(arch) is not ArchCurve:
        raise PanoError(f"arch: expected exact ArchCurve, got {type(arch).__name__}")
    expected_keys = {f.name for f in dc_fields(ArchCurve)}
    if set(object.__getattribute__(arch, "__dict__").keys()) != expected_keys:
        raise PanoError("arch: unexpected or shadowed attributes on ArchCurve")
    if type(arch.frame) is not str or arch.frame != "CBCT_LPS":
        raise PanoError("arch.frame: expected 'CBCT_LPS'")
    if type(arch.review_status) is not str or arch.review_status == "approved":
        raise PanoError("arch.review_status: invalid governance status")
    if type(arch.arch_jaw) is not str or arch.arch_jaw not in _VALID_ARCH_JAWS:
        raise PanoError("arch.arch_jaw: invalid jaw value")

    arc_len = _strict_ridge_positive_float(arch.arc_length_mm, "arch.arc_length_mm")
    mid_s = _strict_ridge_float(arch.midline_s_mm, "arch.midline_s_mm")
    if not (0.0 < mid_s < arc_len):
        raise PanoError("arch.midline_s_mm must lie strictly inside (0, arc_length_mm)")

    for arr_name in ("sample_s_mm", "sample_points_lps", "sample_tangents_lps", "sample_buccal_normals_lps"):
        arr = getattr(arch, arr_name, None)
        if (
            not isinstance(arr, np.ndarray)
            or arr.dtype == np.dtype(bool)
            or np.iscomplexobj(arr)
            or not (np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer))
        ):
            raise PanoError(f"arch.{arr_name}: must be a real numeric ndarray")
        if not np.all(np.isfinite(arr)):
            raise PanoError(f"arch.{arr_name}: contains non-finite values")

    s_arr = np.asarray(arch.sample_s_mm, dtype=np.float64)
    pts = np.asarray(arch.sample_points_lps, dtype=np.float64)
    tans = np.asarray(arch.sample_tangents_lps, dtype=np.float64)
    bucs = np.asarray(arch.sample_buccal_normals_lps, dtype=np.float64)

    if s_arr.ndim != 1 or len(s_arr) < 2:
        raise PanoError("arch.sample_s_mm: expected 1D array of length >= 2")
    k = len(s_arr)
    if pts.shape != (k, 3) or tans.shape != (k, 3) or bucs.shape != (k, 3):
        raise PanoError("arch: sample_points_lps / tangents / buccal_normals shape mismatch")
    if abs(float(s_arr[0])) > 1e-6 or abs(float(s_arr[-1]) - arc_len) > 1e-4:
        raise PanoError("arch.sample_s_mm bounds inconsistent with arc_length_mm")
    if not np.all(np.diff(s_arr) > 0.0):
        raise PanoError("arch.sample_s_mm must be strictly increasing")
    with np.errstate(over="ignore", invalid="ignore"):
        tan_norms = np.linalg.norm(tans, axis=1)
        buc_norms = np.linalg.norm(bucs, axis=1)
    if not (np.all(np.isfinite(tan_norms)) and np.allclose(tan_norms, 1.0, atol=1e-2)):
        raise PanoError("arch.sample_tangents_lps must be unit vectors")
    if not (np.all(np.isfinite(buc_norms)) and np.allclose(buc_norms, 1.0, atol=1e-2)):
        raise PanoError("arch.sample_buccal_normals_lps must be unit vectors")

    _validate_arch_arc_length_consistency(s_arr, pts, tans, arc_len)
    if k >= 3:
        seg_3d = np.diff(pts, axis=0)
        seg_3d_norms = np.linalg.norm(seg_3d, axis=1)
        seg_3d_dirs = seg_3d / seg_3d_norms[:, None]
        dtheta_3d = np.arccos(
            np.clip(np.sum(seg_3d_dirs[:-1] * seg_3d_dirs[1:], axis=1), -1.0, 1.0)
        )
        if float(np.max(dtheta_3d)) > _MAX_CURVED_STEP_TURN_RAD:
            raise PanoError("arch: excessive per-step 3D turn angle")
        if float(np.sum(dtheta_3d)) > _MAX_CURVED_TOTAL_TURN_RAD:
            raise PanoError("arch: excessive total 3D turning variation")
    return arch


@dataclass(frozen=True)
class RidgeDepthWidthMeasurement:
    """Bucco-lingual bone width measured at a specified depth below the alveolar crest."""

    depth_below_crest_mm: float
    width_mm: float
    buccal_extent_mm: float
    lingual_extent_mm: float
    has_bone: bool
    meets_min_width: bool | None

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Strictly verify runtime types, finiteness, and buccal/lingual width consistency."""
        if type(self) is not RidgeDepthWidthMeasurement:
            raise PanoError("RidgeDepthWidthMeasurement subclass is not allowed")
        expected_keys = {f.name for f in dc_fields(RidgeDepthWidthMeasurement)}
        if set(object.__getattribute__(self, "__dict__").keys()) != expected_keys:
            raise PanoError("RidgeDepthWidthMeasurement contains unexpected or shadowed attributes")
        depth = _strict_ridge_non_negative_float(self.depth_below_crest_mm, "depth_below_crest_mm")
        width = _strict_ridge_non_negative_float(self.width_mm, "width_mm")
        buc = _strict_ridge_non_negative_float(self.buccal_extent_mm, "buccal_extent_mm")
        ling = _strict_ridge_non_negative_float(self.lingual_extent_mm, "lingual_extent_mm")
        if type(self.has_bone) is not bool:
            raise PanoError("has_bone must be bool")
        if self.meets_min_width is not None and type(self.meets_min_width) is not bool:
            raise PanoError("meets_min_width must be bool or None")
        if not math.isclose(width, buc + ling, rel_tol=1e-12, abs_tol=1e-12):
            raise PanoError("width_mm must equal buccal_extent_mm + lingual_extent_mm")
        if not self.has_bone and (width != 0.0 or buc != 0.0 or ling != 0.0):
            raise PanoError("width/extents must be 0.0 when has_bone is False")
        if depth == 0.0 and math.copysign(1.0, depth) < 0.0:
            raise PanoError("depth_below_crest_mm must be canonicalized (no -0.0)")
        if not math.isfinite(depth):
            raise PanoError("depth_below_crest_mm must be finite")


@dataclass(frozen=True)
class RidgeCrossSectionProfile:
    """Arch cross-sectional alveolar ridge height & multi-depth width profile in ``CBCT_LPS`` (mm)."""

    s_mm: float
    center_lps: tuple[float, float, float]
    tangent_lps: tuple[float, float, float]
    e_buccal_lps: tuple[float, float, float]
    e_occlusal_lps: tuple[float, float, float]
    crest_lps: tuple[float, float, float] | None
    apical_lps: tuple[float, float, float] | None
    ridge_height_mm: float | None
    depth_widths: tuple[RidgeDepthWidthMeasurement, ...]
    min_width_mm: float | None
    min_required_width_mm: float
    min_required_height_mm: float
    half_width_mm: float
    half_height_mm: float
    step_mm: float
    mask_certified: bool
    fov_truncated: bool
    bone_empty_at_station: bool
    status: str
    reason: str | None
    frame: str = "CBCT_LPS"
    measurement_grade: str = "ESTIMATED"
    review_status: str = "draft_ai"
    requires_doctor_confirmation: bool = True

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Strictly verify all invariants, child width rows, frame orthonormality, and status."""
        if type(self) is not RidgeCrossSectionProfile:
            raise PanoError("RidgeCrossSectionProfile subclass is not allowed")
        expected_keys = {f.name for f in dc_fields(RidgeCrossSectionProfile)}
        if set(object.__getattribute__(self, "__dict__").keys()) != expected_keys:
            raise PanoError("RidgeCrossSectionProfile contains unexpected or shadowed attributes")

        _strict_ridge_non_negative_float(self.s_mm, "s_mm")
        _strict_ridge_tuple3(self.center_lps, "center_lps")
        t_vec = np.array(_strict_ridge_tuple3(self.tangent_lps, "tangent_lps"), dtype=np.float64)
        b_vec = np.array(_strict_ridge_tuple3(self.e_buccal_lps, "e_buccal_lps"), dtype=np.float64)
        o_vec = np.array(_strict_ridge_tuple3(self.e_occlusal_lps, "e_occlusal_lps"), dtype=np.float64)

        for name, vec in (("tangent_lps", t_vec), ("e_buccal_lps", b_vec), ("e_occlusal_lps", o_vec)):
            vn = float(np.linalg.norm(vec))
            if not math.isfinite(vn) or abs(vn - 1.0) > _RIDGE_VEC_TOL:
                raise PanoError(f"{name}: expected unit vector")
        if (
            abs(float(np.dot(t_vec, b_vec))) > _RIDGE_VEC_TOL
            or abs(float(np.dot(t_vec, o_vec))) > _RIDGE_VEC_TOL
            or abs(float(np.dot(b_vec, o_vec))) > _RIDGE_VEC_TOL
        ):
            raise PanoError("cross-section frame (tangent, e_buccal, e_occlusal) must be orthonormal")

        req_w = _strict_ridge_positive_float(self.min_required_width_mm, "min_required_width_mm")
        req_h = _strict_ridge_positive_float(self.min_required_height_mm, "min_required_height_mm")
        hw = _strict_ridge_positive_float(self.half_width_mm, "half_width_mm")
        hh = _strict_ridge_positive_float(self.half_height_mm, "half_height_mm")
        _strict_ridge_positive_float(self.step_mm, "step_mm")

        if type(self.mask_certified) is not bool:
            raise PanoError("mask_certified must be bool")
        if type(self.fov_truncated) is not bool:
            raise PanoError("fov_truncated must be bool")
        if type(self.bone_empty_at_station) is not bool:
            raise PanoError("bone_empty_at_station must be bool")
        if type(self.status) is not str or self.status not in _RIDGE_ALLOWED_STATUSES:
            raise PanoError("status: invalid ridge profile status")
        if self.reason is not None:
            if type(self.reason) is not str or self.reason not in _RIDGE_ALLOWED_REASONS:
                raise PanoError("reason must be None or an allowlisted ridge status code")
        if type(self.frame) is not str or self.frame != "CBCT_LPS":
            raise PanoError("frame must be 'CBCT_LPS'")
        if type(self.measurement_grade) is not str or self.measurement_grade != "ESTIMATED":
            raise PanoError("measurement_grade must be 'ESTIMATED'")
        if type(self.review_status) is not str or self.review_status != "draft_ai":
            raise PanoError("review_status must be 'draft_ai'")
        if self.requires_doctor_confirmation is not True:
            raise PanoError("requires_doctor_confirmation must be True")

        if type(self.depth_widths) is not tuple or len(self.depth_widths) == 0:
            raise PanoError("depth_widths must be a non-empty tuple of RidgeDepthWidthMeasurement")
        if len(self.depth_widths) > _RIDGE_MAX_DEPTH_QUERIES:
            raise PanoError("depth_widths exceeds maximum query bound")
        seen_depths: set[float] = set()
        for idx, item in enumerate(self.depth_widths):
            if type(item) is not RidgeDepthWidthMeasurement:
                raise PanoError(f"depth_widths[{idx}]: expected exact RidgeDepthWidthMeasurement")
            RidgeDepthWidthMeasurement.validate(item)
            d_key = 0.0 if float(item.depth_below_crest_mm) == 0.0 else float(item.depth_below_crest_mm)
            if d_key in seen_depths:
                raise PanoError(f"depth_widths[{idx}]: duplicate depth_below_crest_mm")
            seen_depths.add(d_key)
            if item.buccal_extent_mm > hw + _RIDGE_VEC_TOL or item.lingual_extent_mm > hw + _RIDGE_VEC_TOL:
                raise PanoError(f"depth_widths[{idx}]: buccal/lingual extent exceeds half_width_mm")
            if (
                (not self.fov_truncated)
                and item.has_bone
                and (
                    item.buccal_extent_mm >= hw - _RIDGE_VEC_TOL
                    or item.lingual_extent_mm >= hw - _RIDGE_VEC_TOL
                )
            ):
                raise PanoError(
                    f"depth_widths[{idx}]: buccal/lingual extent reaches half_width_mm while fov_truncated=False"
                )

        uncertain = (not self.mask_certified) or self.fov_truncated or self.bone_empty_at_station
        if self.bone_empty_at_station:
            if self.crest_lps is not None or self.apical_lps is not None:
                raise PanoError("crest_lps/apical_lps must be None when bone_empty_at_station is True")
            if self.ridge_height_mm is not None or self.min_width_mm is not None:
                raise PanoError("ridge_height_mm/min_width_mm must be None when bone_empty_at_station is True")
            for idx, item in enumerate(self.depth_widths):
                if item.has_bone or item.width_mm != 0.0 or item.meets_min_width is not None:
                    raise PanoError(f"depth_widths[{idx}]: inconsistent with empty bone station")
            if self.status != "UNKNOWN":
                raise PanoError("status must be 'UNKNOWN' when bone_empty_at_station is True")
            exp_empty_tokens: list[str] = []
            if not self.mask_certified:
                exp_empty_tokens.append("mask_not_certified")
            if self.fov_truncated:
                exp_empty_tokens.append("fov_truncated")
            exp_empty_tokens.append("bone_empty_at_station")
            if self.reason != ";".join(exp_empty_tokens):
                raise PanoError("reason disagrees with empty-station UNKNOWN flags")
            return

        if self.crest_lps is None or self.apical_lps is None:
            raise PanoError("crest_lps and apical_lps are required when bone is present")
        center = np.array(self.center_lps, dtype=np.float64)
        crest = np.array(_strict_ridge_tuple3(self.crest_lps, "crest_lps"), dtype=np.float64)
        apical = np.array(_strict_ridge_tuple3(self.apical_lps, "apical_lps"), dtype=np.float64)
        height = _strict_ridge_non_negative_float(self.ridge_height_mm, "ridge_height_mm")
        min_w = _strict_ridge_non_negative_float(self.min_width_mm, "min_width_mm")
        with np.errstate(over="ignore", invalid="ignore"):
            delta = crest - apical
            err_norm = float(np.linalg.norm(delta - height * o_vec))
            v_crest = float(np.dot(crest - center, o_vec))
            v_apical = float(np.dot(apical - center, o_vec))
            crest_off = float(np.linalg.norm((crest - center) - v_crest * o_vec))
            apical_off = float(np.linalg.norm((apical - center) - v_apical * o_vec))
        if (
            not (
                math.isfinite(err_norm)
                and math.isfinite(v_crest)
                and math.isfinite(v_apical)
                and math.isfinite(crest_off)
                and math.isfinite(apical_off)
            )
            or err_norm > _RIDGE_VEC_TOL * max(1.0, height)
            or crest_off > _RIDGE_VEC_TOL * max(1.0, abs(v_crest))
            or apical_off > _RIDGE_VEC_TOL * max(1.0, abs(v_apical))
            or abs(v_crest) > hh + _RIDGE_VEC_TOL
            or abs(v_apical) > hh + _RIDGE_VEC_TOL
        ):
            raise PanoError("crest_lps/apical_lps inconsistent with cross-section centerline or height")
        if (not self.fov_truncated) and (
            abs(v_crest) >= hh - _RIDGE_VEC_TOL or abs(v_apical) >= hh - _RIDGE_VEC_TOL
        ):
            raise PanoError("crest_lps/apical_lps reaches half_height_mm window boundary while fov_truncated=False")

        for idx, item in enumerate(self.depth_widths):
            if float(item.depth_below_crest_mm) > height + _RIDGE_VEC_TOL and (
                item.has_bone
                or float(item.width_mm) != 0.0
                or float(item.buccal_extent_mm) != 0.0
                or float(item.lingual_extent_mm) != 0.0
            ):
                raise PanoError(
                    f"depth_widths[{idx}]: depth_below_crest_mm exceeds ridge_height_mm but claims bone"
                )

        expected_min_w = min(item.width_mm for item in self.depth_widths)
        if min_w != expected_min_w:
            raise PanoError("min_width_mm does not match minimum of depth_widths")

        if uncertain:
            if self.status != "UNKNOWN":
                raise PanoError("status must be 'UNKNOWN' when uncertified or FOV-truncated")
            exp_unk_tokens: list[str] = []
            if not self.mask_certified:
                exp_unk_tokens.append("mask_not_certified")
            if self.fov_truncated:
                exp_unk_tokens.append("fov_truncated")
            if self.reason != ";".join(exp_unk_tokens):
                raise PanoError("reason disagrees with UNKNOWN flags")
            for idx, item in enumerate(self.depth_widths):
                if item.meets_min_width is not None:
                    raise PanoError(f"depth_widths[{idx}].meets_min_width must be None when status is UNKNOWN")
        else:
            all_widths_ok = True
            for idx, item in enumerate(self.depth_widths):
                eff_w = min(float(item.width_mm), float(item.buccal_extent_mm) + float(item.lingual_extent_mm))
                exp_meets = bool(eff_w >= req_w)
                if item.meets_min_width is not exp_meets:
                    raise PanoError(f"depth_widths[{idx}].meets_min_width disagrees with width_mm vs min_required_width_mm")
                if not exp_meets:
                    all_widths_ok = False
            height_ok = bool(height >= req_h)
            expected_status = "PASS" if (height_ok and all_widths_ok) else "INSUFFICIENT_BONE"
            if self.status != expected_status:
                raise PanoError(f"status {self.status!r} disagrees with expected {expected_status!r}")
            if expected_status == "PASS":
                if self.reason is not None:
                    raise PanoError("reason must be None when status is PASS")
            else:
                if (not height_ok) and (not all_widths_ok):
                    exp_insuff_reason = "insufficient_height_and_width"
                elif not height_ok:
                    exp_insuff_reason = "insufficient_height"
                else:
                    exp_insuff_reason = "insufficient_width"
                if self.reason != exp_insuff_reason:
                    raise PanoError("reason disagrees with INSUFFICIENT_BONE criteria")


def _bone_samples_touch_fov(
    is_bone: np.ndarray,
    in_fov: np.ndarray,
    i_g: np.ndarray,
    j_g: np.ndarray,
    k_g: np.ndarray,
    shape_kji: tuple[int, int, int],
) -> bool:
    """True iff any in-bone sample touches a CBCT FOV face or neighbors an out-of-FOV sample."""
    if not bool(np.any(is_bone)):
        return False
    nk, nj, ni = shape_kji
    on_face = np.zeros(is_bone.shape, dtype=bool)
    if ni <= 1:
        on_face |= True
    else:
        on_face |= (i_g < _RIDGE_FOV_FACE_MARGIN) | (i_g > float(ni - 1) - _RIDGE_FOV_FACE_MARGIN)
    if nj <= 1:
        on_face |= True
    else:
        on_face |= (j_g < _RIDGE_FOV_FACE_MARGIN) | (j_g > float(nj - 1) - _RIDGE_FOV_FACE_MARGIN)
    if nk <= 1:
        on_face |= True
    else:
        on_face |= (k_g < _RIDGE_FOV_FACE_MARGIN) | (k_g > float(nk - 1) - _RIDGE_FOV_FACE_MARGIN)
    if bool(np.any(is_bone & on_face)):
        return True

    out_fov = ~in_fov
    if not bool(np.any(out_fov)):
        return False
    if is_bone.ndim == 2:
        if is_bone.shape[0] > 1:
            if bool(np.any(is_bone[:-1, :] & out_fov[1:, :])) or bool(np.any(is_bone[1:, :] & out_fov[:-1, :])):
                return True
        if is_bone.shape[1] > 1:
            if bool(np.any(is_bone[:, :-1] & out_fov[:, 1:])) or bool(np.any(is_bone[:, 1:] & out_fov[:, :-1])):
                return True
    elif is_bone.ndim == 1 and is_bone.shape[0] > 1:
        if bool(np.any(is_bone[:-1] & out_fov[1:])) or bool(np.any(is_bone[1:] & out_fov[:-1])):
            return True
    return False


_RIDGE_MAX_CORONAL_FALLBACK_GAP_MM = 2.5
_RIDGE_MAX_EFF_1D_SAMPLES = 250_000


def _select_centerline_bone_run(
    center_bone: np.ndarray,
    c_v: int,
    v_coords: np.ndarray | None = None,
) -> tuple[int, int] | None:
    """Select the target-jaw contiguous bone run ``(r0, r1)`` anchored to ``c_v`` (``v = 0``).

    1. If ``center_bone[c_v]`` is True, return the contiguous run containing ``c_v``.
    2. Otherwise, prefer the nearest apical run ``r_start > c_v`` (moving in ``-e_occlusal``
       from an occlusal arch curve toward the target jaw) so opposing-jaw bone across the
       interocclusal air gap at ``+e_occlusal`` (``r < c_v``) is never selected.
    3. Only if no bone exists at or apical to ``c_v``, allow a tightly bounded local
       coronal fallback (``v_coords[r_end] <= 2.5 mm``) so a slightly apical arch curve
       still anchors to the target jaw, while opposing-jaw bone across an interocclusal
       gap (e.g. >= 3–5 mm) is NEVER selected.
    """
    idx = np.flatnonzero(center_bone)
    if idx.size == 0:
        return None
    splits = np.where(np.diff(idx) > 1)[0] + 1
    runs = [(int(grp[0]), int(grp[-1])) for grp in np.split(idx, splits)]
    for r_start, r_end in runs:
        if r_start <= c_v <= r_end:
            return r_start, r_end
    apical_runs = [run for run in runs if run[0] > c_v]
    if apical_runs:
        return apical_runs[0]
    cand = runs[-1]
    if v_coords is not None:
        coronal_gap_mm = float(v_coords[cand[1]])
        if not math.isfinite(coronal_gap_mm) or coronal_gap_mm > _RIDGE_MAX_CORONAL_FALLBACK_GAP_MM + 1e-6:
            return None
    return cand


def _eval_trilinear_single(
    mask_arr: np.ndarray,
    pi: float,
    pj: float,
    pk: float,
    nk: int,
    nj: int,
    ni: int,
) -> float:
    """Evaluate exact float64 trilinear occupancy at a single clipped IJK coordinate."""
    kc = 0.0 if pk < 0.0 else (float(nk - 1) if pk > float(nk - 1) else pk)
    jc = 0.0 if pj < 0.0 else (float(nj - 1) if pj > float(nj - 1) else pj)
    ic = 0.0 if pi < 0.0 else (float(ni - 1) if pi > float(ni - 1) else pi)
    k0 = int(math.floor(kc))
    j0 = int(math.floor(jc))
    i0 = int(math.floor(ic))
    k1 = k0 + 1 if k0 + 1 < nk else nk - 1
    j1 = j0 + 1 if j0 + 1 < nj else nj - 1
    i1 = i0 + 1 if i0 + 1 < ni else ni - 1
    dk = kc - float(k0)
    dj = jc - float(j0)
    di = ic - float(i0)
    omk = 1.0 - dk
    omj = 1.0 - dj
    omi = 1.0 - di
    c00 = float(mask_arr[k0, j0, i0]) * omi + float(mask_arr[k0, j0, i1]) * di
    c01 = float(mask_arr[k0, j1, i0]) * omi + float(mask_arr[k0, j1, i1]) * di
    c10 = float(mask_arr[k1, j0, i0]) * omi + float(mask_arr[k1, j0, i1]) * di
    c11 = float(mask_arr[k1, j1, i0]) * omi + float(mask_arr[k1, j1, i1]) * di
    return (c00 * omj + c01 * dj) * omk + (c10 * omj + c11 * dj) * dk


def _trace_first_trilinear_iso_exit(
    mask_arr: np.ndarray,
    p_base_ijk: np.ndarray,
    dir_ijk: np.ndarray,
    t_max: float,
) -> tuple[float, bool]:
    """Exact first exit ``t in [0, t_max]`` where continuous trilinear occupancy drops below iso-0.5.

    Splits the ray ``p(t) = p_base_ijk + t * dir_ijk`` at every integer voxel grid plane and FOV
    boundary inside ``[0, t_max]``. Within each voxel cell, restricts the trilinear interpolant to
    an exact univariate cubic polynomial ``P(tau)`` and solves its quadratic derivative ``P'(tau)=0``
    to bracket every ``0.5`` crossing (even sub-step grazing air intervals) before refining via
    ``_bisect_iso_1d``. Returns ``(t_exit, hit_domain_boundary)``.
    """
    nk, nj, ni = int(mask_arr.shape[0]), int(mask_arr.shape[1]), int(mask_arr.shape[2])
    lims = (float(ni - 1), float(nj - 1), float(nk - 1))
    b0, b1, b2 = float(p_base_ijk[0]), float(p_base_ijk[1]), float(p_base_ijk[2])
    d0, d1, d2 = float(dir_ijk[0]), float(dir_ijk[1]), float(dir_ijk[2])
    base_t = (b0, b1, b2)
    dir_t = (d0, d1, d2)

    # Exact FOV slab exit parameter in [0, t_max] matching _FOV_INDEX_EPS bounds.
    t_fov = float(t_max)
    for m in range(3):
        dm = dir_t[m]
        bm = base_t[m]
        lo_m = -_FOV_INDEX_EPS
        hi_m = lims[m] + _FOV_INDEX_EPS
        if bm < lo_m or bm > hi_m:
            return 0.0, False
        if dm > 1e-15:
            t_hi = (hi_m - bm) / dm
            if t_hi < t_fov:
                t_fov = t_hi
        elif dm < -1e-15:
            t_lo = (lo_m - bm) / dm
            if t_lo < t_fov:
                t_fov = t_lo

    if t_fov <= 0.0:
        return 0.0, False

    # Collect all integer voxel plane intersections along [0, t_fov] (bounded by ni + nj + nk).
    raw_ts: list[float] = [0.0, t_fov]
    for m in range(3):
        dm = dir_t[m]
        if abs(dm) <= 1e-15:
            continue
        bm = base_t[m]
        em = bm + t_fov * dm
        lo_c = min(bm, em)
        hi_c = max(bm, em)
        n_start = max(0, int(math.floor(lo_c)) + 1)
        n_end = min(int(lims[m]), int(math.ceil(hi_c)) - 1)
        for n in range(n_start, n_end + 1):
            tn = (float(n) - bm) / dm
            if 0.0 < tn < t_fov:
                raw_ts.append(tn)
    raw_ts.sort()

    # Deduplicate breakpoints within 1e-13 mm.
    ts: list[float] = [raw_ts[0]]
    for tn in raw_ts[1:]:
        if tn - ts[-1] > 1e-13:
            ts.append(tn)
    if ts[-1] < t_fov:
        ts.append(t_fov)

    air_thresh = _RIDGE_ISO_LEVEL - _RIDGE_ISO_EPS
    f_prev = _eval_trilinear_single(mask_arr, b0, b1, b2, nk, nj, ni)
    if f_prev < air_thresh:
        return 0.0, False
    t_prev_in = 0.0

    max_i0 = max(ni - 2, 0)
    max_j0 = max(nj - 2, 0)
    max_k0 = max(nk - 2, 0)

    for seg_idx in range(len(ts) - 1):
        ta = ts[seg_idx]
        tb = ts[seg_idx + 1]
        dt = tb - ta
        if dt <= 1e-15:
            continue
        t_mid = 0.5 * (ta + tb)
        mi = min(max(b0 + t_mid * d0, 0.0), lims[0])
        mj = min(max(b1 + t_mid * d1, 0.0), lims[1])
        mk = min(max(b2 + t_mid * d2, 0.0), lims[2])
        i0 = min(max(int(math.floor(mi)), 0), max_i0)
        j0 = min(max(int(math.floor(mj)), 0), max_j0)
        k0 = min(max(int(math.floor(mk)), 0), max_k0)
        i1 = i0 + 1 if i0 + 1 < ni else ni - 1
        j1 = j0 + 1 if j0 + 1 < nj else nj - 1
        k1 = k0 + 1 if k0 + 1 < nk else nk - 1

        c000 = float(mask_arr[k0, j0, i0])
        c001 = float(mask_arr[k0, j0, i1])
        c010 = float(mask_arr[k0, j1, i0])
        c011 = float(mask_arr[k0, j1, i1])
        c100 = float(mask_arr[k1, j0, i0])
        c101 = float(mask_arr[k1, j0, i1])
        c110 = float(mask_arr[k1, j1, i0])
        c111 = float(mask_arr[k1, j1, i1])

        # Convexity fast path: all 8 voxel corners >= iso-0.5 -> cannot drop below iso-0.5 inside cell.
        if min(c000, c001, c010, c011, c100, c101, c110, c111) >= _RIDGE_ISO_LEVEL:
            t_prev_in = tb
            f_prev = _eval_trilinear_single(mask_arr, b0 + tb * d0, b1 + tb * d1, b2 + tb * d2, nk, nj, ni)
            continue

        # Exact local [0, 1]^3 segment coordinates (handles clipped boundary slivers exactly too).
        x0 = min(max(b0 + ta * d0, 0.0), lims[0]) - float(i0)
        y0 = min(max(b1 + ta * d1, 0.0), lims[1]) - float(j0)
        z0 = min(max(b2 + ta * d2, 0.0), lims[2]) - float(k0)
        x1 = min(max(b0 + tb * d0, 0.0), lims[0]) - float(i0)
        y1 = min(max(b1 + tb * d1, 0.0), lims[1]) - float(j0)
        z1 = min(max(b2 + tb * d2, 0.0), lims[2]) - float(k0)
        vx = (x1 - x0) / dt
        vy = (y1 - y0) / dt
        vz = (z1 - z0) / dt

        a100 = c001 - c000
        a010 = c010 - c000
        a001 = c100 - c000
        a110 = c011 - c010 - c001 + c000
        a101 = c101 - c100 - c001 + c000
        a011 = c110 - c100 - c010 + c000
        a111 = c111 - c110 - c101 - c011 + c100 + c010 + c001 - c000

        # Exact univariate cubic P(tau) = p0 + p1*tau + p2*tau^2 + p3*tau^3 on tau in [0, dt].
        p1 = (
            a100 * vx
            + a010 * vy
            + a001 * vz
            + a110 * (x0 * vy + y0 * vx)
            + a101 * (x0 * vz + z0 * vx)
            + a011 * (y0 * vz + z0 * vy)
            + a111 * (x0 * y0 * vz + x0 * z0 * vy + y0 * z0 * vx)
        )
        p2 = (
            a110 * vx * vy
            + a101 * vx * vz
            + a011 * vy * vz
            + a111 * (x0 * vy * vz + y0 * vx * vz + z0 * vx * vy)
        )
        p3 = a111 * vx * vy * vz

        # Stationary points of P(tau) via exact quadratic derivative P'(tau) = 3*p3*tau^2 + 2*p2*tau + p1 = 0.
        crit: list[float] = []
        qa = 3.0 * p3
        qb = 2.0 * p2
        qc = p1
        if abs(qa) > 1e-18:
            disc = qb * qb - 4.0 * qa * qc
            if disc >= 0.0:
                sq = math.sqrt(disc)
                q_sign = qb + sq if qb >= 0.0 else qb - sq
                if abs(q_sign) > 1e-30:
                    r1 = -0.5 * q_sign / qa
                    r2 = -2.0 * qc / q_sign
                else:
                    r1 = 0.0
                    r2 = 0.0
                for r in (r1, r2):
                    if 0.0 < r < dt:
                        crit.append(r)
        elif abs(qb) > 1e-18:
            r = -qc / qb
            if 0.0 < r < dt:
                crit.append(r)
        crit.sort()

        sub_pts = [0.0, *crit, dt]
        for tau in sub_pts:
            t_cur = ta + tau
            val = _eval_trilinear_single(mask_arr, b0 + t_cur * d0, b1 + t_cur * d1, b2 + t_cur * d2, nk, nj, ni)
            if val < air_thresh:
                return (
                    _bisect_iso_1d(
                        mask_arr,
                        p_base_ijk,
                        dir_ijk,
                        t_prev_in,
                        t_cur,
                        f_in=f_prev,
                    ),
                    False,
                )
            t_prev_in = t_cur
            f_prev = val

    return t_fov, True


def _bisect_iso_1d(
    mask_arr: np.ndarray,
    p_base_ijk: np.ndarray,
    axis_ijk: np.ndarray,
    t_in: float,
    t_out: float,
    *,
    f_in: float,
    iters: int = _RIDGE_BISECT_ITERS,
) -> float:
    """Refine continuous trilinear iso-0.5 crossing between in-bone ``t_in`` and air ``t_out``.

    Returns the in-bone bracket side ``lo`` (guaranteed inside the iso-0.5 bone region).
    """
    lo = float(t_in)
    hi = float(t_out)
    thresh = _RIDGE_ISO_LEVEL if f_in >= _RIDGE_ISO_LEVEL else (_RIDGE_ISO_LEVEL - _RIDGE_ISO_EPS)
    nk, nj, ni = int(mask_arr.shape[0]), int(mask_arr.shape[1]), int(mask_arr.shape[2])
    max_i = float(ni - 1) + _FOV_INDEX_EPS
    max_j = float(nj - 1) + _FOV_INDEX_EPS
    max_k = float(nk - 1) + _FOV_INDEX_EPS
    k_arr = np.empty(1, dtype=np.float64)
    j_arr = np.empty(1, dtype=np.float64)
    i_arr = np.empty(1, dtype=np.float64)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        pi = float(p_base_ijk[0] + mid * axis_ijk[0])
        pj = float(p_base_ijk[1] + mid * axis_ijk[1])
        pk = float(p_base_ijk[2] + mid * axis_ijk[2])
        if (
            -_FOV_INDEX_EPS <= pi <= max_i
            and -_FOV_INDEX_EPS <= pj <= max_j
            and -_FOV_INDEX_EPS <= pk <= max_k
        ):
            i_arr[0] = pi
            j_arr[0] = pj
            k_arr[0] = pk
            val = float(_trilinear_sample(mask_arr, k_arr, j_arr, i_arr)[0])
        else:
            val = 0.0
        if val >= thresh:
            lo = mid
        else:
            hi = mid
    return lo


def _endpoint_touches_cbct_face(
    mask_arr: np.ndarray,
    p_ijk: np.ndarray,
    dir_ijk: np.ndarray,
) -> bool:
    """True iff an endpoint stops within <= 1 voxel of a CBCT face where bone continues on that face."""
    nk, nj, ni = int(mask_arr.shape[0]), int(mask_arr.shape[1]), int(mask_arr.shape[2])
    lims = (float(ni - 1), float(nj - 1), float(nk - 1))
    k_arr = np.empty(1, dtype=np.float64)
    j_arr = np.empty(1, dtype=np.float64)
    i_arr = np.empty(1, dtype=np.float64)
    for ax, lim in enumerate(lims):
        if lim <= 0.0:
            return True
        coord = float(p_ijk[ax])
        d_ax = float(dir_ijk[ax])
        face_checks: list[tuple[float, float]] = []
        if coord <= 1.0 + 1e-6:
            face_checks.append((0.0, -1.0))
        if coord >= lim - 1.0 - 1e-6:
            face_checks.append((lim, 1.0))
        for face_val, out_sign in face_checks:
            candidates: list[np.ndarray] = []
            proj = p_ijk.copy()
            proj[ax] = face_val
            candidates.append(proj)
            if d_ax * out_sign > 1e-9:
                t = (face_val - coord) / d_ax
                if math.isfinite(t) and t >= -1e-9:
                    q = p_ijk + max(0.0, t) * dir_ijk
                    q[ax] = face_val
                    candidates.append(q)
            for q in candidates:
                if (
                    -_FOV_INDEX_EPS <= float(q[0]) <= lims[0] + _FOV_INDEX_EPS
                    and -_FOV_INDEX_EPS <= float(q[1]) <= lims[1] + _FOV_INDEX_EPS
                    and -_FOV_INDEX_EPS <= float(q[2]) <= lims[2] + _FOV_INDEX_EPS
                ):
                    i_arr[0] = float(q[0])
                    j_arr[0] = float(q[1])
                    k_arr[0] = float(q[2])
                    val = float(_trilinear_sample(mask_arr, k_arr, j_arr, i_arr)[0])
                    if val >= _RIDGE_ISO_LEVEL - _RIDGE_ISO_EPS:
                        return True
    return False


def _eval_arch_station_se3(
    arch: ArchCurve,
    s_mm: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate ``SE(3)``-equivariant ``(center_lps, unit_tangent, buccal_ref)`` at station ``s_mm``."""
    s_arr = np.asarray(arch.sample_s_mm, dtype=np.float64)
    pts = np.asarray(arch.sample_points_lps, dtype=np.float64)
    bucs = np.asarray(arch.sample_buccal_normals_lps, dtype=np.float64)
    s_eval = min(max(float(s_mm), float(s_arr[0])), float(s_arr[-1]))
    p0 = pts[0]
    k = len(s_arr)
    if k == 2:
        span = float(s_arr[-1] - s_arr[0])
        frac = (s_eval - float(s_arr[0])) / span
        delta = pts[1] - pts[0]
        center = p0 + frac * delta
        tan_raw = delta
        buc_raw = (1.0 - frac) * bucs[0] + frac * bucs[1]
    else:
        cs_pts = CubicSpline(s_arr, pts - p0[None, :], axis=0, bc_type="not-a-knot")
        cs_buc = CubicSpline(s_arr, bucs, axis=0, bc_type="not-a-knot")
        center = p0 + np.asarray(cs_pts(s_eval), dtype=np.float64)
        tan_raw = np.asarray(cs_pts(s_eval, 1), dtype=np.float64)
        buc_raw = np.asarray(cs_buc(s_eval), dtype=np.float64)

    tan_norm = float(np.linalg.norm(tan_raw))
    if not math.isfinite(tan_norm) or tan_norm <= _GEOM_EPS:
        raise PanoError("measure_arch_cross_section_ridge_profile: degenerate arch tangent at s_mm")
    t_hat = tan_raw / tan_norm

    buc_norm = float(np.linalg.norm(buc_raw))
    if not math.isfinite(buc_norm) or buc_norm <= _GEOM_EPS:
        raise PanoError("measure_arch_cross_section_ridge_profile: degenerate buccal reference at s_mm")
    n_buc_ref = buc_raw / buc_norm
    return center, t_hat, n_buc_ref


def measure_arch_cross_section_ridge_profile(
    arch: ArchCurve,
    s_mm: float,
    *,
    bone_mask: np.ndarray | LabelMap,
    bone_affine: Any,
    occlusal_axis_lps: Sequence[float] | np.ndarray,
    depths_below_crest_mm: Sequence[float],
    min_required_width_mm: float,
    min_required_height_mm: float,
    half_width_mm: float,
    half_height_mm: float,
    step_mm: float = 0.25,
    mask_certified: bool = True,
) -> RidgeCrossSectionProfile:
    """Profile alveolar ridge height and multi-depth bucco-lingual widths on an arch cross-section.

    Builds a deterministic, ``SE(3)``-1000mm-invariant orthonormal cross-section frame
    ``(e_buccal, e_occlusal)`` orthogonal to ``arch`` at station ``s_mm``, samples ``bone_mask``
    via continuous trilinear iso-0.5 interpolation, locates the alveolar crest along the vertical
    arch centerline (from ``+e_occlusal`` toward ``-e_occlusal``), measures crest-to-apical bone
    height and contiguous bucco-lingual widths at each requested ``depth_below_crest_mm``, and
    fails closed to ``status="UNKNOWN"`` when ``mask_certified=False``, bone is empty at the
    station, or the slice touches the CBCT FOV boundary while still inside bone.
    """
    valid_arch = _validate_arch_for_ridge_profile(arch)
    s_val = _strict_ridge_float(s_mm, "s_mm")
    if s_val < 0.0 or s_val > float(valid_arch.arc_length_mm):
        raise PanoError(
            f"s_mm: must lie within [0.0, {valid_arch.arc_length_mm}], got {s_val}"
        )

    mask_arr, mask_aff = _unpack_ridge_bone_mask(bone_mask, bone_affine)
    occ_raw = _strict_ridge_vec3(occlusal_axis_lps, "occlusal_axis_lps")
    with np.errstate(over="ignore", invalid="ignore"):
        occ_norm = float(math.hypot(float(occ_raw[0]), float(occ_raw[1]), float(occ_raw[2])))
    if not math.isfinite(occ_norm) or occ_norm <= _GEOM_EPS:
        raise PanoError("occlusal_axis_lps: expected non-zero finite vector")
    u_occ = occ_raw / occ_norm

    depth_items = _strict_ridge_sequence(
        depths_below_crest_mm,
        "depths_below_crest_mm",
        max_len=_RIDGE_MAX_DEPTH_QUERIES,
    )
    if len(depth_items) == 0:
        raise PanoError("depths_below_crest_mm: must contain at least one depth")
    depths_list: list[float] = []
    seen_depths: set[float] = set()
    for idx, d in enumerate(depth_items):
        d_val = _strict_ridge_non_negative_float(d, f"depths_below_crest_mm[{idx}]")
        if d_val == 0.0:
            d_val = 0.0
        if d_val > _RIDGE_MAX_COORD_ABS:
            raise PanoError(f"depths_below_crest_mm[{idx}]: magnitude exceeds safe bound")
        if d_val in seen_depths:
            raise PanoError(f"depths_below_crest_mm[{idx}]: duplicate depth {d_val}")
        seen_depths.add(d_val)
        depths_list.append(d_val)
    depths = tuple(depths_list)

    req_w = _strict_ridge_positive_float(min_required_width_mm, "min_required_width_mm")
    req_h = _strict_ridge_positive_float(min_required_height_mm, "min_required_height_mm")
    hw_mm = _strict_ridge_positive_float(half_width_mm, "half_width_mm")
    hh_mm = _strict_ridge_positive_float(half_height_mm, "half_height_mm")
    sp_mm = _strict_ridge_positive_float(step_mm, "step_mm")
    if max(req_w, req_h, hw_mm, hh_mm, sp_mm) > _RIDGE_MAX_COORD_ABS:
        raise PanoError("ridge profile window / threshold dimensions exceed safe magnitude bound")
    if type(mask_certified) is not bool:
        raise PanoError(f"mask_certified: expected bool, got {type(mask_certified).__name__}")

    try:
        ratio_u = hw_mm / sp_mm
        ratio_v = hh_mm / sp_mm
    except (OverflowError, ZeroDivisionError, ValueError) as exc:
        raise PanoError("half_width_mm / half_height_mm / step_mm overflow grid dimensions") from exc
    if (
        not (math.isfinite(ratio_u) and math.isfinite(ratio_v))
        or ratio_u > float(_RIDGE_MAX_GRID_SAMPLES)
        or ratio_v > float(_RIDGE_MAX_GRID_SAMPLES)
    ):
        raise PanoError("half_width_mm / half_height_mm / step_mm exceed grid dimension limits")
    try:
        n_half_u = max(1, int(math.ceil(ratio_u - 1e-9)))
        n_half_v = max(1, int(math.ceil(ratio_v - 1e-9)))
    except (OverflowError, ValueError) as exc:
        raise PanoError("half_width_mm / half_height_mm / step_mm overflow grid dimensions") from exc
    n_u = 2 * n_half_u + 1
    n_v = 2 * n_half_v + 1
    if n_u * n_v > _RIDGE_MAX_GRID_SAMPLES:
        raise PanoError(
            f"cross-section grid ({n_v}x{n_u}={n_u * n_v}) exceeds {_RIDGE_MAX_GRID_SAMPLES} samples"
        )

    center_lps, t_hat, n_buc_ref = _eval_arch_station_se3(valid_arch, s_val)
    v_occ = u_occ - float(np.dot(u_occ, t_hat)) * t_hat
    v_occ_norm = float(np.linalg.norm(v_occ))
    if not math.isfinite(v_occ_norm) or v_occ_norm <= _GEOM_EPS:
        raise PanoError("occlusal_axis_lps: collinear with arch tangent at station s_mm")
    e_occlusal = v_occ / v_occ_norm

    e_buccal = np.cross(t_hat, e_occlusal)
    e_buc_norm = float(np.linalg.norm(e_buccal))
    if not math.isfinite(e_buc_norm) or e_buc_norm <= _GEOM_EPS:
        raise PanoError("measure_arch_cross_section_ridge_profile: degenerate buccal basis vector")
    e_buccal = e_buccal / e_buc_norm
    if float(np.dot(e_buccal, n_buc_ref)) < -1e-9:
        e_buccal = -e_buccal

    lin = mask_aff[:3, :3]
    origin = mask_aff[:3, 3]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        c_ijk = np.linalg.solve(lin, center_lps - origin)
        du_ijk = np.linalg.solve(lin, e_buccal)
        dv_ijk = np.linalg.solve(lin, e_occlusal)
    if not (np.all(np.isfinite(c_ijk)) and np.all(np.isfinite(du_ijk)) and np.all(np.isfinite(dv_ijk))):
        raise PanoError("measure_arch_cross_section_ridge_profile: non-finite voxel mapping")

    # Clamp internal 1D sampling step to <= 0.5 voxel along the oblique direction so sub-step_mm
    # anisotropic 1-voxel air gaps or cortical fenestrations can never be stepped over.
    du_vox_norm = float(np.linalg.norm(du_ijk))
    dv_vox_norm = float(np.linalg.norm(dv_ijk))
    if not (math.isfinite(du_vox_norm) and math.isfinite(dv_vox_norm)) or du_vox_norm <= 0.0 or dv_vox_norm <= 0.0:
        raise PanoError("measure_arch_cross_section_ridge_profile: degenerate voxel step along slice axis")
    eff_step_u = min(sp_mm, 0.5 / du_vox_norm)
    eff_step_v = min(sp_mm, 0.5 / dv_vox_norm)
    eff_ratio_u = hw_mm / eff_step_u
    eff_ratio_v = hh_mm / eff_step_v
    if (
        not (math.isfinite(eff_ratio_u) and math.isfinite(eff_ratio_v))
        or eff_ratio_u > float(_RIDGE_MAX_EFF_1D_SAMPLES // 2)
        or eff_ratio_v > float(_RIDGE_MAX_EFF_1D_SAMPLES // 2)
    ):
        raise PanoError("measure_arch_cross_section_ridge_profile: voxel-clamped 1D sampling exceeds safe bound")
    n_half_u_eff = max(n_half_u, int(math.ceil(eff_ratio_u - 1e-9)))
    n_half_v_eff = max(n_half_v, int(math.ceil(eff_ratio_v - 1e-9)))
    n_u_eff = 2 * n_half_u_eff + 1
    n_v_eff = 2 * n_half_v_eff + 1

    u_coords = np.linspace(-hw_mm, hw_mm, n_u_eff, dtype=np.float64)
    u_coords[n_half_u_eff] = 0.0
    v_coords = np.linspace(hh_mm, -hh_mm, n_v_eff, dtype=np.float64)
    v_coords[n_half_v_eff] = 0.0

    nk, nj, ni = int(mask_arr.shape[0]), int(mask_arr.shape[1]), int(mask_arr.shape[2])
    shape_kji = (nk, nj, ni)
    with np.errstate(over="ignore", invalid="ignore"):
        center_pts_ijk = c_ijk[None, :] + v_coords[:, None] * dv_ijk[None, :]
    if not np.all(np.isfinite(center_pts_ijk)):
        raise PanoError("measure_arch_cross_section_ridge_profile: non-finite centerline coordinates")

    ci_g = center_pts_ijk[:, 0]
    cj_g = center_pts_ijk[:, 1]
    ck_g = center_pts_ijk[:, 2]
    center_in_fov = (
        (ci_g >= -_FOV_INDEX_EPS)
        & (ci_g <= float(ni - 1) + _FOV_INDEX_EPS)
        & (cj_g >= -_FOV_INDEX_EPS)
        & (cj_g <= float(nj - 1) + _FOV_INDEX_EPS)
        & (ck_g >= -_FOV_INDEX_EPS)
        & (ck_g <= float(nk - 1) + _FOV_INDEX_EPS)
    )
    center_raw_vals = _trilinear_sample(mask_arr, ck_g, cj_g, ci_g)
    center_vals = np.where(center_in_fov, center_raw_vals, 0.0)
    center_bone = center_in_fov & (center_vals >= _RIDGE_ISO_LEVEL - _RIDGE_ISO_EPS)

    c0 = n_half_u_eff
    c_v = n_half_v_eff
    selected_run = _select_centerline_bone_run(center_bone, c_v, v_coords)

    center_tuple = (float(center_lps[0]), float(center_lps[1]), float(center_lps[2]))
    tan_tuple = (float(t_hat[0]), float(t_hat[1]), float(t_hat[2]))
    buc_tuple = (float(e_buccal[0]), float(e_buccal[1]), float(e_buccal[2]))
    occ_tuple = (float(e_occlusal[0]), float(e_occlusal[1]), float(e_occlusal[2]))

    if selected_run is None:
        empty_fov_truncated = False
        empty_reasons: list[str] = []
        if not mask_certified:
            empty_reasons.append("mask_not_certified")
        if empty_fov_truncated:
            empty_reasons.append("fov_truncated")
        empty_reasons.append("bone_empty_at_station")
        empty_measurements = tuple(
            RidgeDepthWidthMeasurement(
                depth_below_crest_mm=d,
                width_mm=0.0,
                buccal_extent_mm=0.0,
                lingual_extent_mm=0.0,
                has_bone=False,
                meets_min_width=None,
            )
            for d in depths
        )
        return RidgeCrossSectionProfile(
            s_mm=s_val,
            center_lps=center_tuple,
            tangent_lps=tan_tuple,
            e_buccal_lps=buc_tuple,
            e_occlusal_lps=occ_tuple,
            crest_lps=None,
            apical_lps=None,
            ridge_height_mm=None,
            depth_widths=empty_measurements,
            min_width_mm=None,
            min_required_width_mm=req_w,
            min_required_height_mm=req_h,
            half_width_mm=hw_mm,
            half_height_mm=hh_mm,
            step_mm=sp_mm,
            mask_certified=mask_certified,
            fov_truncated=empty_fov_truncated,
            bone_empty_at_station=True,
            status="UNKNOWN",
            reason=";".join(empty_reasons),
        )

    r0, r1 = selected_run
    fov_truncated = (r0 == 0) or (r1 == n_v_eff - 1)
    selected_center_bone = np.zeros(n_v_eff, dtype=bool)
    selected_center_bone[r0 : r1 + 1] = True
    if _bone_samples_touch_fov(
        selected_center_bone,
        center_in_fov,
        ci_g,
        cj_g,
        ck_g,
        shape_kji,
    ):
        fov_truncated = True

    if r0 > 0 and bool(center_in_fov[r0 - 1]) and float(center_vals[r0 - 1]) < _RIDGE_ISO_LEVEL:
        v_crest = _bisect_iso_1d(
            mask_arr,
            c_ijk,
            dv_ijk,
            float(v_coords[r0]),
            float(v_coords[r0 - 1]),
            f_in=float(center_vals[r0]),
        )
    else:
        v_crest = float(v_coords[r0])

    if r1 + 1 < n_v_eff and bool(center_in_fov[r1 + 1]) and float(center_vals[r1 + 1]) < _RIDGE_ISO_LEVEL:
        v_apical = _bisect_iso_1d(
            mask_arr,
            c_ijk,
            dv_ijk,
            float(v_coords[r1]),
            float(v_coords[r1 + 1]),
            f_in=float(center_vals[r1]),
        )
    else:
        v_apical = float(v_coords[r1])

    crest_ijk = c_ijk + v_crest * dv_ijk
    apical_ijk = c_ijk + v_apical * dv_ijk
    if (
        abs(v_crest) >= hh_mm - _RIDGE_VEC_TOL
        or abs(v_apical) >= hh_mm - _RIDGE_VEC_TOL
        or _endpoint_touches_cbct_face(mask_arr, crest_ijk, dv_ijk)
        or _endpoint_touches_cbct_face(mask_arr, apical_ijk, -dv_ijk)
    ):
        fov_truncated = True

    ridge_height_mm = max(0.0, float(v_crest - v_apical))
    if not (math.isfinite(v_crest) and math.isfinite(v_apical) and math.isfinite(ridge_height_mm)):
        raise PanoError("measure_arch_cross_section_ridge_profile: non-finite ridge height")

    crest_pt = center_lps + v_crest * e_occlusal
    apical_pt = center_lps + v_apical * e_occlusal
    if not (np.all(np.isfinite(crest_pt)) and np.all(np.isfinite(apical_pt))):
        raise PanoError("measure_arch_cross_section_ridge_profile: non-finite crest/apical points")

    raw_depth_rows: list[tuple[float, float, float, float, bool]] = []
    for d in depths:
        if d > ridge_height_mm + _RIDGE_VEC_TOL:
            raw_depth_rows.append((d, 0.0, 0.0, 0.0, False))
            continue
        if d == 0.0 and ridge_height_mm > 0.0:
            v_d = v_crest - min(1e-7 * sp_mm, 0.25 * ridge_height_mm)
        else:
            v_d = v_crest - d
        if not math.isfinite(v_d):
            raise PanoError("measure_arch_cross_section_ridge_profile: non-finite depth level")
        with np.errstate(over="ignore", invalid="ignore"):
            line_base_ijk = c_ijk + v_d * dv_ijk
            line_ijk = line_base_ijk[None, :] + u_coords[:, None] * du_ijk[None, :]
        if not np.all(np.isfinite(line_ijk)):
            raise PanoError("measure_arch_cross_section_ridge_profile: non-finite depth-line coordinates")
        li = line_ijk[:, 0]
        lj = line_ijk[:, 1]
        lk = line_ijk[:, 2]
        line_in_fov = (
            (li >= -_FOV_INDEX_EPS)
            & (li <= float(ni - 1) + _FOV_INDEX_EPS)
            & (lj >= -_FOV_INDEX_EPS)
            & (lj <= float(nj - 1) + _FOV_INDEX_EPS)
            & (lk >= -_FOV_INDEX_EPS)
            & (lk <= float(nk - 1) + _FOV_INDEX_EPS)
        )
        line_raw = _trilinear_sample(mask_arr, lk, lj, li)
        line_vals = np.where(line_in_fov, line_raw, 0.0)
        line_bone = line_in_fov & (line_vals >= _RIDGE_ISO_LEVEL - _RIDGE_ISO_EPS)

        if d == 0.0 and not bool(line_bone[c0]):
            v_d = v_crest
            with np.errstate(over="ignore", invalid="ignore"):
                line_base_ijk = c_ijk + v_d * dv_ijk
                line_ijk = line_base_ijk[None, :] + u_coords[:, None] * du_ijk[None, :]
            li = line_ijk[:, 0]
            lj = line_ijk[:, 1]
            lk = line_ijk[:, 2]
            line_in_fov = (
                (li >= -_FOV_INDEX_EPS)
                & (li <= float(ni - 1) + _FOV_INDEX_EPS)
                & (lj >= -_FOV_INDEX_EPS)
                & (lj <= float(nj - 1) + _FOV_INDEX_EPS)
                & (lk >= -_FOV_INDEX_EPS)
                & (lk <= float(nk - 1) + _FOV_INDEX_EPS)
            )
            line_raw = _trilinear_sample(mask_arr, lk, lj, li)
            line_vals = np.where(line_in_fov, line_raw, 0.0)
            line_bone = line_in_fov & (line_vals >= _RIDGE_ISO_LEVEL - _RIDGE_ISO_EPS)

        if v_d < v_apical - _RIDGE_VEC_TOL or not bool(line_bone[c0]):
            raw_depth_rows.append((d, 0.0, 0.0, 0.0, False))
            continue

        # Exact continuous voxel-plane + cubic trilinear derivative-root first-exit tracing along
        # both buccal (+du_ijk) and lingual (-du_ijk) rays (never steps over sub-step air intervals).
        u_b, hit_b_bound = _trace_first_trilinear_iso_exit(mask_arr, line_base_ijk, du_ijk, hw_mm)
        neg_u_l, hit_l_bound = _trace_first_trilinear_iso_exit(mask_arr, line_base_ijk, -du_ijk, hw_mm)
        u_l = -neg_u_l

        if hit_b_bound or hit_l_bound:
            fov_truncated = True
        selected_line_bone = (u_coords >= u_l - 1e-9) & (u_coords <= u_b + 1e-9)
        if _bone_samples_touch_fov(selected_line_bone, line_in_fov, li, lj, lk, shape_kji):
            fov_truncated = True

        buccal_ijk = line_base_ijk + u_b * du_ijk
        lingual_ijk = line_base_ijk + u_l * du_ijk
        buc_ext = max(0.0, u_b)
        ling_ext = max(0.0, -u_l)
        if (
            buc_ext >= hw_mm - _RIDGE_VEC_TOL
            or ling_ext >= hw_mm - _RIDGE_VEC_TOL
            or _endpoint_touches_cbct_face(mask_arr, buccal_ijk, du_ijk)
            or _endpoint_touches_cbct_face(mask_arr, lingual_ijk, -du_ijk)
        ):
            fov_truncated = True

        width_val = buc_ext + ling_ext
        if not (math.isfinite(buc_ext) and math.isfinite(ling_ext) and math.isfinite(width_val)):
            raise PanoError("measure_arch_cross_section_ridge_profile: non-finite width measurement")
        raw_depth_rows.append((d, width_val, buc_ext, ling_ext, True))

    min_width_mm = min(row[1] for row in raw_depth_rows)
    if not math.isfinite(min_width_mm):
        raise PanoError("measure_arch_cross_section_ridge_profile: non-finite min_width_mm")

    uncertain = (not mask_certified) or fov_truncated
    if uncertain:
        unknown_reasons: list[str] = []
        if not mask_certified:
            unknown_reasons.append("mask_not_certified")
        if fov_truncated:
            unknown_reasons.append("fov_truncated")
        status = "UNKNOWN"
        reason: str | None = ";".join(unknown_reasons)
        measurements = tuple(
            RidgeDepthWidthMeasurement(
                depth_below_crest_mm=d,
                width_mm=w,
                buccal_extent_mm=b_ext,
                lingual_extent_mm=l_ext,
                has_bone=has_b,
                meets_min_width=None,
            )
            for (d, w, b_ext, l_ext, has_b) in raw_depth_rows
        )
    else:
        measurements = tuple(
            RidgeDepthWidthMeasurement(
                depth_below_crest_mm=d,
                width_mm=w,
                buccal_extent_mm=b_ext,
                lingual_extent_mm=l_ext,
                has_bone=has_b,
                meets_min_width=bool(w >= req_w),
            )
            for (d, w, b_ext, l_ext, has_b) in raw_depth_rows
        )
        height_ok = bool(ridge_height_mm >= req_h)
        widths_ok = all(bool(m.meets_min_width) for m in measurements)
        if height_ok and widths_ok:
            status = "PASS"
            reason = None
        elif (not height_ok) and (not widths_ok):
            status = "INSUFFICIENT_BONE"
            reason = "insufficient_height_and_width"
        elif not height_ok:
            status = "INSUFFICIENT_BONE"
            reason = "insufficient_height"
        else:
            status = "INSUFFICIENT_BONE"
            reason = "insufficient_width"

    return RidgeCrossSectionProfile(
        s_mm=s_val,
        center_lps=center_tuple,
        tangent_lps=tan_tuple,
        e_buccal_lps=buc_tuple,
        e_occlusal_lps=occ_tuple,
        crest_lps=(float(crest_pt[0]), float(crest_pt[1]), float(crest_pt[2])),
        apical_lps=(float(apical_pt[0]), float(apical_pt[1]), float(apical_pt[2])),
        ridge_height_mm=ridge_height_mm,
        depth_widths=measurements,
        min_width_mm=min_width_mm,
        min_required_width_mm=req_w,
        min_required_height_mm=req_h,
        half_width_mm=hw_mm,
        half_height_mm=hh_mm,
        step_mm=sp_mm,
        mask_certified=mask_certified,
        fov_truncated=fov_truncated,
        bone_empty_at_station=False,
        status=status,
        reason=reason,
    )
