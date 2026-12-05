"""F02 — Dental arch curve fitting, CBCT curved panoramic CPR, and FDI tooth numbering.

CURRENT STATUS: STUB ONLY for WP A2-06 (contract & phantom author role).
Implementation belongs to WP A2-06b after Neon cross-review (A2-06R) and Technical
Lead approval of this contract and ``tests/contracts/test_wp02_pano.py``.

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
     coordinates (``* -1``) or embed ``diag(-1, -1, 1, 1)`` here.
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
   - ``fit_arch_curve`` MUST canonicalize clean reversed input (Left -> Right) into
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
     slot (e.g. R47 must remain ``47``, never mislabeled ``46``).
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
     ``partial_fov_suspected``, or multiple ambiguous missing sites MUST return
     ``status="needs_manual_selection"`` and ``target_site_fdi=None`` (never invent
     ``46``/``16`` or return ``0``).
   - ``review_status`` MUST always be ``"draft_ai"`` (never ``"approved"``;
     clinician approval belongs in ``ivn.review``).

6. **Python 3.9+ & Cross-Platform Compatibility:**
   Uses ``from __future__ import annotations`` and standard frozen dataclasses
   without ``slots=True`` or ``kw_only=True`` (compatible with Python 3.9 /
   3D Slicer 5.8 and Windows x64 / macOS ARM64).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from ivn.geom.dicom_io import Volume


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
class FdiNumberingResult:
    """Complete F02 FDI tooth numbering and missing-site candidate report (``draft_ai`` only).

    Attributes:
        detections: Detected teeth ordered from Patient Right -> Left within each jaw.
        present_fdi: Sorted tuple of unique present permanent FDI numbers.
        missing_site_candidates: Candidate edentulous implant sites in
            ``{11..17, 21..27, 31..37, 41..47}`` backed by arch-gap verification.
        third_molar_absent_info: Sorted absent third molars among ``{18, 28, 38, 48}``
            (excluded from implant candidate suggestions by default).
        status: ``"ok"`` or ``"needs_manual_selection"`` (fail closed when ambiguous,
            partial FOV, duplicate FDI, or order violation occurs).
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


def fit_arch_curve(
    control_points_lps: np.ndarray | Sequence[Sequence[float]],
    *,
    config: PanoConfig,
    arch_jaw: str = "combined",
    volume: Volume | None = None,
) -> ArchCurve:
    """Fit a smooth 3D dental arch spline in ``CBCT_LPS`` (mm) ordered Right -> Left.

    Contract for WP A2-06b:
    - Strictly validate ``config`` (:class:`PanoConfig`), ``arch_jaw``
      (``"upper" | "lower" | "combined"``), and optional ``volume`` (via
      ``ivn.geom.grid.validate_voxel_affine``).
    - Validate ``control_points_lps`` as a finite, non-boolean ``(M, 3)`` array
      with ``M >= config.min_control_points``, no duplicate adjacent points,
      non-collinear 2D arch span, non-self-intersecting axial polyline, and
      strictly monotone angular progression around the arch interior (NOTE:
      posterior horseshoe arms with ``theta_max > pi/2`` may curve slightly
      medially, so monotonicity is angular around the interior midpoint rather
      than strict ``X``-monotonicity; raise :class:`PanoError` on non-monotone
      zigzags, loops, collinear lines, or out-of-FOV points when ``volume`` is
      supplied).
    - Canonicalize direction so ``s_mm = 0.0`` starts at Patient Right (``-X``
      endpoint) and ``s_mm = arc_length_mm`` ends at Patient Left (``+X``
      endpoint), reversing clean Left-to-Right inputs automatically.
    - Integrate exact spline 3D arc length, sample ``config.curve_samples`` points
      uniformly in arc length, compute unit tangents and outward axial buccal
      normals ``t_xy x +Z``, and locate ``midline_s_mm`` at the anterior apex.
    """
    raise NotImplementedError("WP A2-06b not implemented yet")


def render_panoramic(
    volume: Volume,
    arch: ArchCurve,
    *,
    config: PanoConfig,
) -> PanoramicResult:
    """Render a 2D Curved Planar Reformat (CPR) panoramic view from a CBCT ``Volume``.

    Contract for WP A2-06b:
    - Validate ``config``, ``volume`` (3D numeric array, valid right-handed
      ``vol.affine`` via ``ivn.geom.grid.validate_voxel_affine``, consistent
      positive ``vol.spacing``), and ``arch`` (``frame == "CBCT_LPS"``).
    - Verify ``arch`` sample points and ``[config.z_min_mm, config.z_max_mm]``
      fall inside ``volume`` FOV (else raise :class:`PanoError`).
    - Sample ``volume`` strictly in ``CBCT_LPS`` via ``volume.affine`` (never raw
      voxel indices) along columns ``s_col = col * config.pixel_spacing_s_mm``
      (Patient Right ``col = 0`` -> Patient Left ``col = W - 1``), rows
      ``z_row = config.z_max_mm - row * config.pixel_spacing_z_mm`` (Superior
      ``row = 0`` -> Inferior ``row = H - 1``), and buccolingual offsets
      ``[-slab_thickness_mm / 2, +slab_thickness_mm / 2]`` using
      ``config.projection_mode`` (``"mip"`` or ``"mean"``).
    - Return :class:`PanoramicResult` with ``pano_source="cbct_reconstruction"``,
      ``domain_shift_warning="cbct_reconstruction"``, ``frame="CBCT_LPS"``, and
      ``review_status="draft_ai"``.
    """
    raise NotImplementedError("WP A2-06b not implemented yet")


def assign_fdi_numbers(
    teeth_mask: object,
    volume: Volume,
    arch: ArchCurve,
    *,
    config: PanoConfig,
    panoramic: PanoramicResult | None = None,
    teeth_affine: np.ndarray | None = None,
    pano_source: str = "cbct_reconstruction",
) -> FdiNumberingResult:
    """Segment tooth components from a CBCT ``teeth_mask``, project onto ``arch``, and assign FDI numbers.

    Contract for WP A2-06b:
    - Validate ``config``, ``volume``, ``arch``, and ``pano_source`` (must be in
      ``ivn.case_store.PANO_SOURCES``; raise :class:`PanoError` otherwise).
    - Validate ``teeth_mask`` via ``ivn.geom.grid`` (``LabelMap`` or object with
      ``.data`` + ``.affine``, or ``np.ndarray`` accompanied by explicit
      ``teeth_affine``) matching ``volume.data.shape`` and ``volume.affine``
      (bare ``np.ndarray`` without affine, shifted/flipped/left-handed affines,
      or empty masks MUST raise :class:`PanoError`).
    - Extract 3D connected tooth components with voxel count ``>= config.min_tooth_voxels``,
      compute exact ``CBCT_LPS`` centroids via ``volume.affine`` (invariant to
      voxel axis flips and oblique rotations), project onto ``arch`` ``(s_mm,
      lateral_offset_mm)``, filter components beyond ``config.max_arch_offset_mm``,
      and separate upper vs lower arch cleanly when ``arch.arch_jaw == "combined"``.
    - Assign permanent FDI numbers (``11..48``) preserving strict LPS chirality
      (Q1/Q4 on Patient Right ``-X`` with ``s_mm < midline_s_mm``; Q2/Q3 on
      Patient Left ``+X`` with ``s_mm > midline_s_mm``) and detecting edentulous
      gaps using ``config.missing_gap_ratio_threshold`` so missing R46/R16 never
      shifts neighboring molars into the empty slot.
    - Populate ``missing_site_candidates`` (excluding wisdom teeth ``18/28/38/48``
      into ``third_molar_absent_info``), ``domain_shift_warning``, fail-closed
      ``status``/``target_site_fdi``, ``frame="CBCT_LPS"``, and
      ``review_status="draft_ai"``.
    """
    raise NotImplementedError("WP A2-06b not implemented yet")


def validate_pano_fdi_detections(
    detections: Sequence[FdiToothDetection],
    *,
    config: PanoConfig,
    pano_source: str,
    arch: ArchCurve | None = None,
    arch_jaw: str = "combined",
) -> FdiNumberingResult:
    """Run deterministic fail-closed anatomical post-processing on 2D/3D FDI tooth detections.

    Contract for WP A2-06b (``docs/research/A2-05_pano_fdi.md`` §5.1–5.2):
    - Validate ``config``, ``pano_source`` (strictly in
      ``("radiograph", "cbct_reconstruction")``), non-empty ``detections``, valid
      permanent FDI labels (``11..48``) matching ``quadrant``, finite ``s_mm``,
      and confidence in ``[0.0, 1.0]`` (else raise :class:`PanoError`).
    - Detect ``duplicate_fdi``, intra-quadrant and cross-midline monotonic arch
      order violations (``anatomy_order_violation``), ``partial_fov_suspected``
      (unilateral or missing contralateral arch context), and flag detections
      below ``config.min_confidence_threshold`` with ``"low_confidence"``.
    - Infer bounded ``missing_site_candidates`` in ``11..17, 21..27, 31..37, 41..47``
      supported by inter-tooth gap ratio ``>= config.missing_gap_ratio_threshold``,
      placing absent ``18/28/38/48`` into ``third_molar_absent_info``.
    - Set ``domain_shift_warning = "cbct_reconstruction"`` iff
      ``pano_source == "cbct_reconstruction"`` (``None`` for ``"radiograph"``).
    - Fail closed (``status="needs_manual_selection"``, ``target_site_fdi=None``)
      whenever order violations, duplicates, partial FOV, or multiple ambiguous
      missing sites are detected.
    """
    raise NotImplementedError("WP A2-06b not implemented yet")
