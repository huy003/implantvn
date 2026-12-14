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

from dataclasses import dataclass, field, replace
import math
from typing import Any, Sequence

import numpy as np
from scipy import ndimage
from scipy.interpolate import CubicSpline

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
    "FdiNumberingResult",
    "FdiSuggestion",
    "FdiToothDetection",
    "FdiToothSuggestion",
    "MissingSiteCandidate",
    "PanoConfig",
    "PanoError",
    "PanoramicResult",
    "assign_fdi_numbers",
    "fit_arch_curve",
    "render_panoramic",
    "validate_pano_fdi_detections",
    "scan_arch_median",
    "compare_arch_control",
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


def _validate_arch_curve(arch: object) -> ArchCurve:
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
    exp_bucs_xy = np.column_stack([tans[:, 1] / txy_norms, -tans[:, 0] / txy_norms])
    if np.any(np.sum(bucs[:, :2] * exp_bucs_xy, axis=1) < 0.9):
        raise PanoError(
            "arch.sample_buccal_normals_lps must align with outward axial normal t_xy x +Z"
        )
    if not (float(pts[0, 0]) < float(pts[-1, 0])):
        raise PanoError(
            "arch: curve orientation must run Patient Right (-X) to Patient Left (+X)"
        )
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
    along_x = abs(u-x) > abs(v-y)
    a, b, size = (x, u, image.shape[1]) if along_x else (y, v, image.shape[0])
    # Bound the scan before allocation, even with off-image endpoints.
    if a < b:
        major = np.arange(max(a, 0), min(b, size))
    else:
        major = np.arange(min(a, size - 1), max(b, -1), -1)
    if not len(major):
        return None
    if v < y:
        x, y, u, v = u, v, x, y
    offset, span = (x, u-x) if along_x else (y, v-y)
    base, rise = (y, v-y) if along_x else (x, u-x)
    minor = base + ((major - offset).astype(np.float32) * np.float32(rise) / np.float32(span)).astype(np.int64)
    i, j = (major, minor) if along_x else (minor, major)
    valid = (i >= 0) & (i < image.shape[1]) & (j >= 0) & (j < image.shape[0])
    i, j = i[valid], j[valid]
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


def compare_arch_control(volume: Volume, control_points_lps) -> dict:
    """Compare the middle manual control with a native-plane scan and OSS slab MIP.

    The scan runs normal to the local tangent in physical slice coordinates.
    Preserve all manual controls and never reinterpret arbitrary grey values as HU.
    """
    data, _, spacing = _validate_volume(volume)
    points = _validate_control_points(control_points_lps, 3)
    _check_points_in_volume_fov(points, np.linalg.inv(volume.affine), data.shape, label="control_points_lps")
    ijk = volume.lps_to_index(points)
    mid = len(points) // 2
    k = int(round(ijk[mid, 2]))
    nz, ny, nx = data.shape
    sx, sy, sz = spacing
    half = int(math.floor(6 / sz + 0.5))  # archDetect.ts, comparison only
    mip = data[max(0, k-half):min(nz, k+half+1)].max(axis=0)
    report = dict(label="ESTIMATED", review_status="draft_ai", requires_doctor_confirmation=True,
                  preset_source="bsr_observed", calibration_source="native_int16" if data.dtype == np.int16
                  else "volume_grey_exact_int16", warning="unverified_bsr_calibration",
                  manual_lps=points[mid].tolist(), median_lps=None, mip_lps=None,
                  median_to_manual_mm=None, mip_to_manual_mm=None)
    if not np.isfinite(mip).all():
        return dict(report, reason="invalid_slab")
    rows, cols = np.nonzero(mip > 400)
    if min(nx, ny) >= 4 and len(rows) >= max(50, 0.002 * nx * ny):
        centroid = volume.index_to_lps(np.array([cols.mean(), rows.mean(), k]))[0]
        report.update(mip_lps=centroid.tolist(), mip_to_manual_mm=math.dist(centroid, points[mid]))
    plane = data[k]
    if (not np.isfinite(plane).all() or plane.min() < -32768 or plane.max() > 32767
            or (plane.dtype.kind == "f" and not np.array_equal(plane, np.trunc(plane)))):
        return dict(report, calibration_source="unsupported_volume_grey", reason="not_exact_int16")
    dx, dy = (ijk[mid+1, :2] - ijk[mid-1, :2]) * [sx, sy]
    normal = np.array([-dy / sx, dx / sy])
    scale = np.max(np.abs(normal))
    if not scale:
        return dict(report, reason="undefined_normal")
    extent = normal / scale * max(nx, ny)
    a, b = np.rint(ijk[mid, :2] + np.array([-extent, extent])).astype(np.int64)
    median = scan_arch_median(plane.astype(np.int16, copy=False), a, b)
    if median is None:
        return dict(report, reason="no_supported_samples")
    point = volume.index_to_lps(np.array([*median, k]))[0]
    return dict(report, median_lps=point.tolist(), median_to_manual_mm=math.dist(point, points[mid]))


def _cross2d(a: np.ndarray, b: np.ndarray) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def _on_segment_2d(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> bool:
    return (
        min(float(p[0]), float(r[0])) - _GEOM_EPS <= float(q[0]) <= max(float(p[0]), float(r[0])) + _GEOM_EPS
        and min(float(p[1]), float(r[1])) - _GEOM_EPS <= float(q[1]) <= max(float(p[1]), float(r[1])) + _GEOM_EPS
    )


def _segments_intersect_2d(
    p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, p4: np.ndarray
) -> bool:
    """Return ``True`` if closed 2D line segments ``[p1, p2]`` and ``[p3, p4]`` intersect."""
    # Fast AABB rejection
    if (
        max(float(p1[0]), float(p2[0])) < min(float(p3[0]), float(p4[0])) - _GEOM_EPS
        or max(float(p3[0]), float(p4[0])) < min(float(p1[0]), float(p2[0])) - _GEOM_EPS
        or max(float(p1[1]), float(p2[1])) < min(float(p3[1]), float(p4[1])) - _GEOM_EPS
        or max(float(p3[1]), float(p4[1])) < min(float(p1[1]), float(p2[1])) - _GEOM_EPS
    ):
        return False

    d1 = p2 - p1
    d2 = p4 - p3
    o1 = _cross2d(d1, p3 - p1)
    o2 = _cross2d(d1, p4 - p1)
    o3 = _cross2d(d2, p1 - p3)
    o4 = _cross2d(d2, p2 - p3)

    if (o1 > _GEOM_EPS and o2 < -_GEOM_EPS or o1 < -_GEOM_EPS and o2 > _GEOM_EPS) and (
        o3 > _GEOM_EPS and o4 < -_GEOM_EPS or o3 < -_GEOM_EPS and o4 > _GEOM_EPS
    ):
        return True

    if abs(o1) <= _GEOM_EPS and _on_segment_2d(p1, p3, p2):
        return True
    if abs(o2) <= _GEOM_EPS and _on_segment_2d(p1, p4, p2):
        return True
    if abs(o3) <= _GEOM_EPS and _on_segment_2d(p3, p1, p4):
        return True
    if abs(o4) <= _GEOM_EPS and _on_segment_2d(p3, p2, p4):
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

    # 3. Canonicalize Right (-X) -> Left (+X)
    dx_end = float(pts[-1, 0] - pts[0, 0])
    if abs(dx_end) <= _GEOM_EPS:
        raise PanoError(
            "control_points_lps: arch endpoints have identical X; cannot orient Right (-X) -> Left (+X)"
        )
    if dx_end < 0.0:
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


def _spline_segment_arc_length(cs: CubicSpline, a: float, b: float) -> float:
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
    cs: CubicSpline,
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


def _find_spline_anterior_midline_s(
    cs: CubicSpline,
    knots: np.ndarray,
    cum_s: np.ndarray,
) -> float:
    """Find exact arc length ``s_mm`` at the global minimum of ``Y(t)`` (anterior apex)."""
    best_y = float("inf")
    best_seg = 0
    best_dt = 0.0

    for idx in range(len(knots) - 1):
        a = float(knots[idx])
        h = float(knots[idx + 1] - a)
        # CubicSpline stores descending powers of (t - a): c3*dt^3 + c2*dt^2 + c1*dt + c0
        c3, c2, c1, _ = (float(v) for v in cs.c[:, idx, 1])
        cands = [0.0, h]
        a_q = 3.0 * c3
        b_q = 2.0 * c2
        if abs(a_q) > 1e-15:
            disc = b_q * b_q - 4.0 * a_q * c1
            if disc >= 0.0:
                sq = math.sqrt(disc)
                for root in ((-b_q - sq) / (2.0 * a_q), (-b_q + sq) / (2.0 * a_q)):
                    if 0.0 < root < h:
                        cands.append(root)
        elif abs(b_q) > 1e-15:
            root = -c1 / b_q
            if 0.0 < root < h:
                cands.append(root)

        for dt in cands:
            y_val = float(cs(a + dt)[1])
            if y_val < best_y:
                best_y = y_val
                best_seg = idx
                best_dt = dt

    a_best = float(knots[best_seg])
    return float(cum_s[best_seg] + _spline_segment_arc_length(cs, a_best, a_best + best_dt))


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


def _project_xy_onto_arch(
    xy: tuple[float, float],
    arch: ArchCurve,
    cs_pts: CubicSpline,
) -> tuple[float, float, float, np.ndarray]:
    """Project 2D LPS ``(x, y)`` onto ``arch`` -> ``(s_mm, lateral_offset_mm, z_arch, tangent_xy)``."""
    px, py = xy
    sample_xy = arch.sample_points_lps[:, :2]
    d2 = (sample_xy[:, 0] - px) ** 2 + (sample_xy[:, 1] - py) ** 2
    idx = int(np.argmin(d2))

    s_arr = arch.sample_s_mm
    k = len(s_arr)
    lo_idx = max(0, idx - 2)
    hi_idx = min(k - 1, idx + 2)
    s_lo = float(s_arr[lo_idx])
    s_hi = float(s_arr[hi_idx])

    # Golden-section search on squared XY distance for guaranteed smooth convergence
    phi_inv = 0.5 * (math.sqrt(5.0) - 1.0)
    a, b = s_lo, s_hi
    c = b - phi_inv * (b - a)
    d = a + phi_inv * (b - a)
    pc = cs_pts(c)
    pd = cs_pts(d)
    fc = (float(pc[0]) - px) ** 2 + (float(pc[1]) - py) ** 2
    fd = (float(pd[0]) - px) ** 2 + (float(pd[1]) - py) ** 2
    for _ in range(32):
        if (b - a) < 1e-8:
            break
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - phi_inv * (b - a)
            pc = cs_pts(c)
            fc = (float(pc[0]) - px) ** 2 + (float(pc[1]) - py) ** 2
        else:
            a, c, fc = c, d, fd
            d = a + phi_inv * (b - a)
            pd = cs_pts(d)
            fd = (float(pd[0]) - px) ** 2 + (float(pd[1]) - py) ** 2

    s_best = 0.5 * (a + b)
    p_best = cs_pts(s_best)
    lat_dist = float(math.hypot(px - float(p_best[0]), py - float(p_best[1])))
    z_arch = float(p_best[2])
    deriv = cs_pts(s_best, 1)
    t_xy = np.array([float(deriv[0]), float(deriv[1])], dtype=np.float64)
    t_norm = float(np.linalg.norm(t_xy))
    if t_norm > 1e-12:
        t_xy = t_xy / t_norm
    else:
        t_xy = arch.sample_tangents_lps[idx, :2].copy()
        tn = float(np.linalg.norm(t_xy))
        if tn > 1e-12:
            t_xy = t_xy / tn
    return float(s_best), lat_dist, z_arch, t_xy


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

    # Iterative arc-length parameterized not-a-knot cubic spline
    chord_steps = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    if np.any(chord_steps <= _GEOM_EPS):
        raise PanoError("control_points_lps: zero-length 3D segment")
    knots = np.concatenate([[0.0], np.cumsum(chord_steps)])

    cs: CubicSpline | None = None
    cum_s = np.zeros_like(knots)
    for it in range(_SPLINE_ARC_ITERS):
        cs = CubicSpline(knots, pts, axis=0, bc_type="not-a-knot")
        seg_lens = [
            _spline_segment_arc_length(cs, float(knots[i]), float(knots[i + 1]))
            for i in range(len(knots) - 1)
        ]
        if any((not math.isfinite(sl)) or sl <= _GEOM_EPS for sl in seg_lens):
            raise PanoError("fit_arch_curve: degenerate cubic spline segment length")
        cum_s = np.concatenate([[0.0], np.cumsum(seg_lens)])
        if it < _SPLINE_ARC_ITERS - 1:
            knots = cum_s.copy()

    assert cs is not None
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

    midline_s = _find_spline_anterior_midline_s(cs, knots, cum_s)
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
    )


# ---------------------------------------------------------------------------
# Public API 2: render_panoramic
# ---------------------------------------------------------------------------


def render_panoramic(
    volume: Volume,
    arch: ArchCurve,
    *,
    config: PanoConfig,
) -> PanoramicResult:
    """Render a 2D Curved Planar Reformat (CPR) panoramic view from a CBCT ``Volume``."""
    cfg = _validate_config(config)
    vol_data, vol_aff, _ = _validate_volume(volume)
    valid_arch = _validate_arch_curve(arch)

    vol_shape = (int(vol_data.shape[0]), int(vol_data.shape[1]), int(vol_data.shape[2]))
    inv_aff = np.linalg.inv(vol_aff)

    # Check arch sample centerline lies inside volume FOV
    _check_points_in_volume_fov(
        valid_arch.sample_points_lps, inv_aff, vol_shape, label="arch.sample_points_lps"
    )

    n_cols = int(math.floor(valid_arch.arc_length_mm / cfg.pixel_spacing_s_mm + 1e-9)) + 1
    if n_cols < 2:
        raise PanoError(
            f"render_panoramic: pixel_spacing_s_mm ({cfg.pixel_spacing_s_mm}) exceeds arch_length_mm ({valid_arch.arc_length_mm})"
        )
    s_coords = np.arange(n_cols, dtype=np.float64) * cfg.pixel_spacing_s_mm
    s_eval = np.minimum(s_coords, valid_arch.arc_length_mm)

    z_span = cfg.z_max_mm - cfg.z_min_mm
    n_rows = int(math.floor(z_span / cfg.pixel_spacing_z_mm + 1e-9)) + 1
    if n_rows < 2:
        raise PanoError(
            f"render_panoramic: pixel_spacing_z_mm ({cfg.pixel_spacing_z_mm}) exceeds Z span ({z_span})"
        )
    z_coords = cfg.z_max_mm - np.arange(n_rows, dtype=np.float64) * cfg.pixel_spacing_z_mm

    # Interpolate smooth arch XY centerline and unit outward buccal normals at s_coords
    cs_xy = CubicSpline(
        valid_arch.sample_s_mm, valid_arch.sample_points_lps[:, :2], axis=0, bc_type="not-a-knot"
    )
    cs_buc = CubicSpline(
        valid_arch.sample_s_mm, valid_arch.sample_buccal_normals_lps[:, :2], axis=0, bc_type="not-a-knot"
    )
    arch_xy = np.asarray(cs_xy(s_eval), dtype=np.float64)  # (W, 2)
    buc_xy = np.asarray(cs_buc(s_eval), dtype=np.float64)  # (W, 2)
    buc_norms = np.hypot(buc_xy[:, 0], buc_xy[:, 1])
    if np.any(~np.isfinite(buc_norms)) or np.any(buc_norms <= _GEOM_EPS):
        raise PanoError("render_panoramic: degenerate interpolated buccal normal")
    buc_xy = buc_xy / buc_norms[:, None]

    # Symmetric buccolingual slab offsets including centerline 0.0 and exact +/- half_slab
    half_slab = 0.5 * cfg.slab_thickness_mm
    n_half = max(1, int(math.ceil(half_slab / cfg.slab_step_mm - 1e-9)))
    slab_offsets = np.linspace(-half_slab, half_slab, 2 * n_half + 1, dtype=np.float64)

    # Verify all 4 slab extreme boundaries (d in {-half_slab, +half_slab}, z in {z_min_mm, z_max_mm}) are in FOV
    extreme_pts: list[np.ndarray] = []
    for d_ext in (-half_slab, half_slab):
        xy_ext = arch_xy + d_ext * buc_xy
        for z_ext in (float(cfg.z_min_mm), float(cfg.z_max_mm)):
            extreme_pts.append(
                np.column_stack([xy_ext, np.full(n_cols, z_ext, dtype=np.float64)])
            )
    _check_points_in_volume_fov(
        np.vstack(extreme_pts), inv_aff, vol_shape, label="panoramic_sampling_slab"
    )

    # Linear affine mapping in voxel space: ijk(row, col; d) = base[col] + d * dbuc[col] + z[row] * dz
    a_mat = inv_aff[:3, :3]
    b_vec = inv_aff[:3, 3]
    base_ijk = (a_mat[:, :2] @ arch_xy.T).T + b_vec[None, :]  # (W, 3)
    dbuc_ijk = (a_mat[:, :2] @ buc_xy.T).T                    # (W, 3)
    dz_ijk = a_mat[:, 2]                                      # (3,)
    z_ijk = z_coords[:, None] * dz_ijk[None, :]               # (H, 3)

    if cfg.projection_mode == "mip":
        acc = np.full((n_rows, n_cols), -np.inf, dtype=np.float64)
        for d_off in slab_offsets:
            col_ijk = base_ijk + float(d_off) * dbuc_ijk  # (W, 3)
            i_grid = col_ijk[None, :, 0] + z_ijk[:, None, 0]
            j_grid = col_ijk[None, :, 1] + z_ijk[:, None, 1]
            k_grid = col_ijk[None, :, 2] + z_ijk[:, None, 2]
            vals = _trilinear_sample(vol_data, k_grid, j_grid, i_grid)
            if not np.all(np.isfinite(vals)):
                raise PanoError("render_panoramic: volume contains non-finite intensity values in slab")
            np.maximum(acc, vals, out=acc)
    else:
        acc = np.zeros((n_rows, n_cols), dtype=np.float64)
        for d_off in slab_offsets:
            col_ijk = base_ijk + float(d_off) * dbuc_ijk  # (W, 3)
            i_grid = col_ijk[None, :, 0] + z_ijk[:, None, 0]
            j_grid = col_ijk[None, :, 1] + z_ijk[:, None, 1]
            k_grid = col_ijk[None, :, 2] + z_ijk[:, None, 2]
            vals = _trilinear_sample(vol_data, k_grid, j_grid, i_grid)
            if not np.all(np.isfinite(vals)):
                raise PanoError("render_panoramic: volume contains non-finite intensity values in slab")
            acc += vals
        acc /= float(len(slab_offsets))

    if not np.all(np.isfinite(acc)):
        raise PanoError("render_panoramic: non-finite panoramic intensity values")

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

        s_mm, lat_offset, z_arch, tan_xy = _project_xy_onto_arch((cx, cy), valid_arch, cs_arch)
        if lat_offset > cfg.max_arch_offset_mm:
            n_filtered_off += 1
            continue

        # Compute component's LPS Z bounds and mesiodistal span along local arch tangent
        ijk_all = np.vstack([i_abs, j_abs, k_abs])  # (3, N)
        xyz_all = (aff_lin @ ijk_all) + aff_trans[:, None]
        z_comp_min = float(xyz_all[2].min())
        z_comp_max = float(xyz_all[2].max())
        rel_xy = xyz_all[:2] - np.array([[cx], [cy]], dtype=np.float64)
        md_proj = tan_xy[0] * rel_xy[0] + tan_xy[1] * rel_xy[1]
        md_min = float(md_proj.min())
        md_max = float(md_proj.max())
        md_width = float(md_max - md_min)

        col_px = float(s_mm / sp_s_pano)
        row_px = float((z_top_pano - cz) / sp_z_pano)
        col_min = float((s_mm + md_min) / sp_s_pano)
        col_max = float((s_mm + md_max) / sp_s_pano)
        row_min = float((z_top_pano - z_comp_max) / sp_z_pano)
        row_max = float((z_top_pano - z_comp_min) / sp_z_pano)

        components.append(
            {
                "component_id": cid,
                "centroid_lps": (cx, cy, cz),
                "s_mm": s_mm,
                "lat_offset": lat_offset,
                "dz_arch": cz - z_arch,
                "z_extent_mm": float(z_comp_max - z_comp_min),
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
    """Diagnostic R33 point on the fullest mask plane, independent of FDI.

    The choice of plane is local. Do not apply this segmentation threshold
    to a CBCT projection or to the separate R31-02 int16 line profile.
    """
    k = int(np.count_nonzero(mask, axis=(1, 2)).argmax())
    seed = slice_signal_seed(mask[k])
    if seed is None:
        return None
    xyz = affine[:3, :3] @ (*seed, k) + affine[:3, 3]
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
