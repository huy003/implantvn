"""Maxillary sinus ROI segmentation and Residual Bone Height (RBH) contracts.

STUB ONLY for WP A2-03 (I006). Implementation belongs to WP A2-04.

Core geometric and clinical-safety invariants:
1. **Coordinate frame:** All points, axes, and bounding boxes are strictly in
   ``CBCT_LPS`` (mm). Never flip coordinate signs here (LPS <-> RAS belongs
   exclusively in ``ivn.frames``).
2. **RBH MUST be measured from the BONE mask (NOT the air cavity boundary):**
   Thickened Schneiderian mucosa has soft-tissue gray values between air and
   bone. Measuring crestal bone to the air cavity boundary would include mucosal
   thickness in the bone height and dangerously OVERESTIMATE residual bone.
   ``residual_bone_height`` must trace along ``axis_lps`` from ``site_lps``
   through ``bone_mask`` from the crestal bone surface to the bony sinus floor
   cortical surface facing ``sinus_floor_or_cavity_mask``.
3. **Grid & affine integrity:** Both masks must match ``vol.data.shape`` and
   ``dtype == bool`` AND share the exact ``vol.affine`` (checked via explicit
   ``bone_affine`` / ``sinus_affine`` or ``LabelMap``-style ``.data`` +
   ``.affine`` attributes). Same-shape masks with a different affine (e.g.
   flipped orientation or half-voxel shift) MUST raise ``SinusError``.
4. **No hardcoded clinical thresholds or error budgets:** ``bone_threshold``,
   ``air_threshold``, and ``error_budget_mm`` are mandatory caller-supplied
   parameters sourced from clinician-approved config (CBCT gray values are not
   calibrated HU).
5. **Fail closed:** Raise ``SinusError`` on ROI completely or partially outside
   FOV, empty masks, grid/affine mismatch, non-unit axis, missing/invalid
   thresholds, or unmeasurable rays (e.g. bone wall without sinus, reversed
   axis away from sinus). Never return ``0.0`` or a false-safe result.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ivn.geom.dicom_io import Volume


class SinusError(Exception):
    """Raised when sinus segmentation or RBH measurement cannot proceed safely (fail closed)."""


@dataclass(frozen=True)
class SinusSegmentationResult:
    """Output of semi-automatic maxillary sinus ROI segmentation on a ``Volume`` grid.

    Attributes:
        bone_mask: Boolean ``[k, j, i]`` mask matching ``vol.data.shape`` for bone
            inside ``roi_lps`` (zero outside ``roi_lps``, disjoint from ``air_mask``).
        air_mask: Boolean ``[k, j, i]`` mask matching ``vol.data.shape`` for the
            air-filled maxillary sinus lumen inside ``roi_lps``. Thickened mucosa
            with intermediate soft-tissue intensities and background outside the
            sinus cavity MUST NOT be included in ``air_mask`` or ``bone_mask``.
        affine: ``4x4`` float64 voxel->LPS affine matrix matching ``vol.affine``.
        roi_lps: Axis-aligned LPS bounding box ``((xmin, ymin, zmin), (xmax, ymax, zmax))``
            in mm used to restrict segmentation.
        bone_threshold: Caller-supplied threshold used to separate bone.
        air_threshold: Caller-supplied threshold used to separate sinus air.
        method: Identifier of segmentation method (e.g. ``"roi_region_growing"``).
        provenance: Metadata dictionary (slice/ROI voxel bounds, review status, notes).
    """

    bone_mask: np.ndarray
    air_mask: np.ndarray
    affine: np.ndarray
    roi_lps: tuple[tuple[float, float, float], tuple[float, float, float]]
    bone_threshold: float
    air_threshold: float
    method: str
    provenance: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ResidualBoneHeightResult:
    """Residual Bone Height (RBH) beneath the maxillary sinus floor in ``CBCT_LPS`` mm.

    Attributes:
        rbh_mm: Measured bone height along ``axis_lps`` from the alveolar crestal
            bone surface to the bony sinus floor cortical surface of ``bone_mask``.
        rbh_after_budget_mm: Conservative residual height ``rbh_mm - error_budget_mm``
            (may be negative when ``rbh_mm < error_budget_mm``).
        error_budget_mm: Caller-supplied mandatory safety/error budget (mm).
        discretization_mm: Voxel discretization uncertainty (mm, positive).
        crest_point_lps: Measured crestal bone entry point in ``CBCT_LPS`` (mm).
        sinus_floor_point_lps: Measured bony sinus floor exit point in ``CBCT_LPS`` (mm).
        site_lps: Input implant/measurement site reference in ``CBCT_LPS`` (mm).
        axis_lps: Unit measurement axis in ``CBCT_LPS`` pointing from crest toward sinus.
        definition: Human-readable definition of the geometric measurement.
        provenance: Metadata dictionary (e.g. sampling step, mask source).
    """

    rbh_mm: float
    rbh_after_budget_mm: float
    error_budget_mm: float
    discretization_mm: float
    crest_point_lps: tuple[float, float, float]
    sinus_floor_point_lps: tuple[float, float, float]
    site_lps: tuple[float, float, float]
    axis_lps: tuple[float, float, float]
    definition: str = (
        "residual bone height from crestal bone surface to bony sinus floor "
        "surface along axis_lps via bone_mask (CBCT_LPS mm)"
    )
    provenance: dict[str, Any] = field(default_factory=dict)


def segment_sinus_roi(
    vol: Volume,
    roi_lps: tuple[tuple[float, float, float], tuple[float, float, float]],
    *,
    bone_threshold: float,
    air_threshold: float,
) -> SinusSegmentationResult:
    """Segment bone and maxillary sinus air cavity inside an LPS ROI (region growing).

    Parameters:
        vol: Input CBCT ``Volume`` in ``CBCT_LPS`` (mm).
        roi_lps: Bounding box ``((xmin, ymin, zmin), (xmax, ymax, zmax))`` in
            ``CBCT_LPS`` (mm). Must lie strictly within ``vol`` FOV (both
            completely and partially outside FOV must raise ``SinusError``) with
            ``min < max`` on every axis.
        bone_threshold: Mandatory gray-value lower threshold for bone (no default).
        air_threshold: Mandatory gray-value upper threshold for sinus air (no default).

    Returns:
        ``SinusSegmentationResult`` containing pairwise-disjoint boolean
        ``bone_mask`` and ``air_mask`` restricted strictly to voxels inside
        ``roi_lps`` (zero outside ``roi_lps``), plus ``affine`` matching ``vol.affine``.

    Raises:
        SinusError: Fail closed if ``roi_lps`` is completely/partially outside FOV
            or malformed, if ``bone_threshold`` / ``air_threshold`` are missing,
            ``None``, ``bool``, non-finite, or ``bone_threshold <= air_threshold``,
            or if either segmented bone or sinus air mask within the ROI is empty.
    """
    raise NotImplementedError("A2-04 not implemented yet")


def residual_bone_height(
    bone_mask: np.ndarray | Any,
    sinus_floor_or_cavity_mask: np.ndarray | Any,
    vol: Volume,
    *,
    site_lps: tuple[float, float, float],
    axis_lps: tuple[float, float, float],
    error_budget_mm: float,
    bone_affine: np.ndarray | None = None,
    sinus_affine: np.ndarray | None = None,
) -> ResidualBoneHeightResult:
    """Measure Residual Bone Height (RBH) beneath the maxillary sinus along ``axis_lps``.

    CRITICAL SAFETY INVARIANT:
    RBH MUST be measured strictly through ``bone_mask`` (from the crestal bone
    surface to the bony sinus floor cortical surface facing
    ``sinus_floor_or_cavity_mask``), NEVER to the air cavity boundary directly.
    When ``sinus_floor_or_cavity_mask`` is an air mask shifted superiorly by
    thickened Schneiderian mucosa, the measurement MUST still terminate at the
    bony sinus floor exit of ``bone_mask``.

    Parameters:
        bone_mask: Boolean ``[k, j, i]`` bone mask matching ``vol.data.shape``,
            or an object carrying ``.data`` (boolean ndarray) and ``.affine``
            (4x4 voxel->LPS matrix, e.g. ``ivn.geom.grid.LabelMap``).
        sinus_floor_or_cavity_mask: Boolean ``[k, j, i]`` mask of the sinus
            floor or sinus cavity/air lumen matching ``vol.data.shape``, or an
            object carrying ``.data`` and ``.affine`` (e.g. ``LabelMap``). Used
            to verify that the measured bone exit along ``axis_lps`` faces the sinus.
        vol: Reference CBCT ``Volume`` providing voxel->LPS affine and spacing.
        site_lps: Site coordinate ``(x, y, z)`` in ``CBCT_LPS`` (mm) near/on the
            alveolar crest.
        axis_lps: Unit direction vector ``(dx, dy, dz)`` in ``CBCT_LPS`` pointing
            from crestal bone toward the maxillary sinus.
        error_budget_mm: Mandatory non-negative error budget in mm (no default).
        bone_affine: Optional explicit 4x4 affine for ``bone_mask`` when passed as
            a bare ``np.ndarray``. If provided (or carried on ``.affine``), MUST
            match ``vol.affine`` (and must not conflict with ``.affine``).
        sinus_affine: Optional explicit 4x4 affine for ``sinus_floor_or_cavity_mask``
            when passed as a bare ``np.ndarray``. If provided (or carried on
            ``.affine``), MUST match ``vol.affine`` (and must not conflict with ``.affine``).

    Returns:
        ``ResidualBoneHeightResult`` in ``CBCT_LPS`` (mm).

    Raises:
        SinusError: Fail closed if either mask is empty, has wrong shape/dtype, or
            has a mismatched affine (including same-shape masks with flipped or
            shifted affines), if ``site_lps`` is outside FOV or the ray traverses
            bone without reaching ``sinus_floor_or_cavity_mask``, if ``axis_lps``
            is ``None``, non-unit, or non-finite, or if ``error_budget_mm`` is
            missing, ``None``, ``bool``, non-finite, or negative.
    """
    raise NotImplementedError("A2-04 not implemented yet")
