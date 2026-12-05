"""Maxillary sinus ROI segmentation and Residual Bone Height (RBH) measurement.

Core geometric and clinical-safety invariants:
1. **Coordinate frame:** All points, axes, and bounding boxes are strictly in
   ``CBCT_LPS`` (mm). Never flip coordinate signs here (LPS <-> RAS belongs
   exclusively in ``ivn.frames``).
2. **RBH MUST be measured from the BONE mask (NOT the air cavity boundary):**
   Thickened Schneiderian mucosa has soft-tissue gray values between air and
   bone. Measuring crestal bone to the air cavity boundary would include mucosal
   thickness in the bone height and dangerously OVERESTIMATE residual bone.
   ``residual_bone_height`` traces along ``axis_lps`` from ``site_lps``
   through ``bone_mask`` from the crestal bone surface to the bony sinus floor
   cortical surface facing ``sinus_floor_or_cavity_mask``.
3. **Grid & affine integrity:** Both masks are validated via ``ivn.geom.grid``
   (``LabelMap``, ``validate_voxel_affine``, ``assert_affine_matches``) so they
   must match ``vol.data.shape``, ``dtype == bool``, and ``vol.affine``.
   Bare ``np.ndarray`` masks without an explicit affine (``bone_affine`` /
   ``sinus_affine``) are refused fail-closed with ``SinusError`` (matching
   ``A4-02`` / ``ivn/geom/geometry.py``). Any ``GeometryError`` is wrapped into
   ``SinusError``.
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
import math
from typing import Any

import numpy as np
from scipy import ndimage

from ivn.geom.dicom_io import Volume
from ivn.geom.grid import (
    GeometryError,
    LabelMap,
    assert_affine_matches,
    validate_voxel_affine,
)

_FOV_INDEX_EPS = 1e-6
_ROI_LPS_EPS = 1e-9
_AXIS_UNIT_TOL = 1e-3
_MIN_NOISE_FILTER_VOXELS = 8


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


# --- Internal validation & low-memory geometry helpers ---------------------


def _validate_finite_float(value: object, name: str) -> float:
    """Validate a finite, non-boolean real scalar and return it as ``float``."""
    if isinstance(value, (bool, np.bool_)):
        raise SinusError(f"{name}: boolean value is not allowed")
    if isinstance(value, (int, float, np.integer, np.floating)):
        out = float(value)
    else:
        raise SinusError(f"{name}: expected finite real number, got {type(value).__name__}")
    if not math.isfinite(out):
        raise SinusError(f"{name}: value must be finite, got {value!r}")
    return out


def _validate_vec3(value: object, name: str) -> tuple[float, float, float]:
    """Validate a 3-element vector of finite non-boolean real numbers."""
    if value is None or isinstance(value, (str, bytes)):
        raise SinusError(f"{name}: expected 3-element coordinate/vector, got {type(value).__name__}")
    if isinstance(value, np.ndarray):
        if value.dtype == np.dtype(bool) or np.iscomplexobj(value):
            raise SinusError(f"{name}: boolean or complex array is not allowed")
        if value.shape != (3,):
            raise SinusError(f"{name}: expected shape (3,), got {value.shape}")
        items = (value[0].item(), value[1].item(), value[2].item())
    else:
        try:
            seq = list(value)  # type: ignore[arg-type]
        except TypeError as exc:
            raise SinusError(
                f"{name}: expected 3-element sequence, got {type(value).__name__}"
            ) from exc
        if len(seq) != 3:
            raise SinusError(f"{name}: expected 3 elements, got {len(seq)}")
        items = (seq[0], seq[1], seq[2])

    return (
        _validate_finite_float(items[0], f"{name}[0]"),
        _validate_finite_float(items[1], f"{name}[1]"),
        _validate_finite_float(items[2], f"{name}[2]"),
    )


def _validate_volume(vol: object) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float]]:
    """Validate ``Volume`` grid, shape, affine (via ``ivn.geom.grid``), and spacing."""
    if not isinstance(vol, Volume):
        raise SinusError(f"vol: expected Volume, got {type(vol).__name__}")
    if not isinstance(vol.data, np.ndarray) or vol.data.ndim != 3:
        raise SinusError("vol.data: must be a 3D numpy.ndarray [k, j, i]")
    if not (
        np.issubdtype(vol.data.dtype, np.floating) or np.issubdtype(vol.data.dtype, np.integer)
    ):
        raise SinusError(
            f"vol.data: must have real numeric dtype, got {vol.data.dtype}"
        )
    if any(dim <= 0 for dim in vol.data.shape):
        raise SinusError(f"vol.data: all dimensions must be > 0, got {vol.data.shape}")

    try:
        aff = validate_voxel_affine(vol.affine, name="vol.affine")
    except GeometryError as exc:
        raise SinusError(str(exc)) from exc

    spacing = _validate_vec3(vol.spacing, "vol.spacing")
    if any(s <= 0.0 for s in spacing):
        raise SinusError(f"vol.spacing: all entries must be > 0, got {spacing}")

    aff_norms = np.linalg.norm(aff[:3, :3], axis=0)
    if not np.allclose(spacing, aff_norms, rtol=1e-3, atol=1e-5):
        raise SinusError(
            f"vol.spacing {spacing} does not match vol.affine column norms {aff_norms.tolist()}"
        )
    return vol.data, aff, spacing


def _validate_roi_lps(
    roi_lps: object,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Validate ``roi_lps = ((xmin, ymin, zmin), (xmax, ymax, zmax))`` with ``min < max``."""
    if roi_lps is None or isinstance(roi_lps, (str, bytes)):
        raise SinusError("roi_lps: expected ((xmin, ymin, zmin), (xmax, ymax, zmax))")
    try:
        bounds = list(roi_lps)  # type: ignore[arg-type]
    except TypeError as exc:
        raise SinusError(f"roi_lps: expected 2-element bounding box: {exc}") from exc
    if len(bounds) != 2:
        raise SinusError(f"roi_lps: expected 2 corners (min, max), got {len(bounds)}")

    p_min = _validate_vec3(bounds[0], "roi_lps[0]")
    p_max = _validate_vec3(bounds[1], "roi_lps[1]")
    for axis_idx, axis_name in enumerate(("x", "y", "z")):
        if not (p_min[axis_idx] < p_max[axis_idx]):
            raise SinusError(
                f"roi_lps: expected {axis_name}_min < {axis_name}_max, "
                f"got {p_min[axis_idx]} >= {p_max[axis_idx]}"
            )
    return (p_min, p_max)


def _unpack_and_validate_mask(
    mask: object,
    vol_shape: tuple[int, int, int],
    vol_affine: np.ndarray,
    name: str,
    *,
    explicit_affine: object = None,
    affine_name: str | None = None,
) -> tuple[np.ndarray, str]:
    """Validate mask shape/dtype/non-emptiness and affine via ``ivn.geom.grid``.

    Accepts ``LabelMap``, any ``LabelMap``-like object with ``.data`` + ``.affine``,
    or a ``np.ndarray`` paired with a mandatory explicit 4x4 ``explicit_affine``.
    A bare ``np.ndarray`` without an explicit affine is refused fail-closed with
    ``SinusError`` (matching ``A4-02`` / ``ivn/geom/geometry.py``). Any
    ``GeometryError`` from ``ivn.geom.grid`` is wrapped into ``SinusError``.
    """
    try:
        if isinstance(mask, LabelMap):
            if explicit_affine is not None:
                assert_affine_matches(
                    explicit_affine, mask.affine, f"{name} (explicit_affine vs LabelMap)"
                )
            assert_affine_matches(mask.affine, vol_affine, name)
            arr = mask.data
            source = "LabelMap"
        elif isinstance(mask, np.ndarray):
            if explicit_affine is None:
                aff_kw = affine_name if affine_name is not None else f"{name}_affine"
                raise GeometryError(
                    f"{name}: thiếu affine cho mask ndarray trần; "
                    f"hãy bọc bằng LabelMap hoặc truyền {aff_kw} tường minh"
                )
            if mask.ndim != 3:
                raise GeometryError(
                    f"{name}: mask must be 3D [k, j, i], got ndim={mask.ndim} (shape={mask.shape})"
                )
            if mask.dtype != np.dtype(bool):
                raise GeometryError(f"{name}: mask must have dtype bool, got {mask.dtype}")
            assert_affine_matches(explicit_affine, vol_affine, name)
            source = "ndarray_with_affine"
            arr = mask
        elif hasattr(mask, "data") and hasattr(mask, "affine"):
            # Construct LabelMap to enforce full ivn.geom.grid data + affine validation.
            lm = LabelMap(mask.data, mask.affine)
            if explicit_affine is not None:
                assert_affine_matches(
                    explicit_affine, lm.affine, f"{name} (explicit_affine vs mask.affine)"
                )
            assert_affine_matches(lm.affine, vol_affine, name)
            arr = lm.data
            source = "affine_mask"
        else:
            raise GeometryError(
                f"{name}: expected LabelMap, object with .data/.affine, or bool ndarray "
                f"with explicit affine, got {type(mask).__name__}"
            )

        if arr.shape != vol_shape:
            raise GeometryError(f"{name}: shape {arr.shape} does not match volume {vol_shape}")
        if arr.dtype != np.dtype(bool):
            raise GeometryError(f"{name}: mask must have dtype bool, got {arr.dtype}")
    except GeometryError as exc:
        raise SinusError(str(exc)) from exc

    if not arr.any():
        raise SinusError(f"{name}: mask is empty — fail closed")
    return arr, source


def _sample_mask_trilinear(mask: np.ndarray, ijk: np.ndarray) -> np.ndarray:
    """Trilinear interpolation of bool mask ``[k, j, i]`` at ``N`` points ``(i, j, k)``.

    Uses ``O(N)`` memory with zero full-volume allocation or dtype casting.
    """
    nk, nj, ni = mask.shape
    ii = np.clip(ijk[:, 0], 0.0, float(ni - 1))
    jj = np.clip(ijk[:, 1], 0.0, float(nj - 1))
    kk = np.clip(ijk[:, 2], 0.0, float(nk - 1))

    i0 = np.floor(ii).astype(np.intp)
    j0 = np.floor(jj).astype(np.intp)
    k0 = np.floor(kk).astype(np.intp)
    i1 = np.minimum(i0 + 1, ni - 1)
    j1 = np.minimum(j0 + 1, nj - 1)
    k1 = np.minimum(k0 + 1, nk - 1)

    wi = ii - i0
    wj = jj - j0
    wk = kk - k0
    w0i = 1.0 - wi
    w0j = 1.0 - wj
    w0k = 1.0 - wk

    return (
        w0k * w0j * w0i * mask[k0, j0, i0]
        + w0k * w0j * wi * mask[k0, j0, i1]
        + w0k * wj * w0i * mask[k0, j1, i0]
        + w0k * wj * wi * mask[k0, j1, i1]
        + wk * w0j * w0i * mask[k1, j0, i0]
        + wk * w0j * wi * mask[k1, j0, i1]
        + wk * wj * w0i * mask[k1, j1, i0]
        + wk * wj * wi * mask[k1, j1, i1]
    )


def _sample_mask_nearest(mask: np.ndarray, ijk: np.ndarray) -> np.ndarray:
    """Nearest-neighbor lookup of bool mask ``[k, j, i]`` at ``N`` points ``(i, j, k)``."""
    nk, nj, ni = mask.shape
    ii = np.clip(np.rint(ijk[:, 0]).astype(np.intp), 0, ni - 1)
    jj = np.clip(np.rint(ijk[:, 1]).astype(np.intp), 0, nj - 1)
    kk = np.clip(np.rint(ijk[:, 2]).astype(np.intp), 0, nk - 1)
    return mask[kk, jj, ii]


def _select_sinus_air_component(
    raw_air: np.ndarray,
    sub_data: np.ndarray,
    aff: np.ndarray,
    k0: int,
    j0: int,
    i0: int,
    roi_lps: tuple[tuple[float, float, float], tuple[float, float, float]],
    spacing: tuple[float, float, float],
) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Select the maxillary sinus air cavity component inside the cropped ROI.

    Uses 6-connected component labeling (equivalent to region growing from an interior
    seed within the selected cavity) to reject isolated noise specks and external
    wrap-around background components touching all 6 ROI boundary faces.
    """
    struct6 = ndimage.generate_binary_structure(3, 1)
    labeled, n_comp = ndimage.label(raw_air, structure=struct6)
    if n_comp == 0:
        raise SinusError("No sinus air voxels found inside roi_lps")

    counts = np.bincount(labeled.ravel())[1:]  # labels 1..n_comp
    max_count = int(counts.max())
    if max_count >= _MIN_NOISE_FILTER_VOXELS:
        cand_labels = [
            idx + 1 for idx, cnt in enumerate(counts) if int(cnt) >= _MIN_NOISE_FILTER_VOXELS
        ]
    else:
        cand_labels = [idx + 1 for idx in range(n_comp)]

    chosen_label: int
    if len(cand_labels) == 1:
        chosen_label = cand_labels[0]
    else:
        # Exclude any wrap-around exterior component that touches all 6 LPS ROI faces
        # when an interior/partially-enclosed sinus candidate exists.
        (x0, y0, z0), (x1, y1, z1) = roi_lps
        max_sp = max(spacing)
        sub_nk, sub_nj, sub_ni = raw_air.shape
        kk = np.arange(k0, k0 + sub_nk, dtype=np.float64)[:, None, None]
        jj = np.arange(j0, j0 + sub_nj, dtype=np.float64)[None, :, None]
        ii = np.arange(i0, i0 + sub_ni, dtype=np.float64)[None, None, :]

        cand_set = set(cand_labels)
        face_counts: dict[int, int] = {lbl: 0 for lbl in cand_labels}
        for axis_idx, (lo_val, hi_val) in enumerate(((x0, x1), (y0, y1), (z0, z1))):
            pad = min(1.5 * max_sp, 0.25 * (hi_val - lo_val))
            coord = (
                aff[axis_idx, 0] * ii
                + aff[axis_idx, 1] * jj
                + aff[axis_idx, 2] * kk
                + aff[axis_idx, 3]
            )
            for lbl_val in np.unique(labeled[coord <= (lo_val + pad)]):
                lbl = int(lbl_val)
                if lbl in cand_set:
                    face_counts[lbl] += 1
            for lbl_val in np.unique(labeled[coord >= (hi_val - pad)]):
                lbl = int(lbl_val)
                if lbl in cand_set:
                    face_counts[lbl] += 1
            del coord

        non_wrap = [lbl for lbl in cand_labels if face_counts[lbl] < 6]
        pool = non_wrap if non_wrap else cand_labels
        chosen_label = max(
            pool,
            key=lambda lbl: (int(counts[lbl - 1]), -float(sub_data[labeled == lbl].mean())),
        )

    air_sub = labeled == chosen_label

    # Compute an interior seed coordinate (voxel with largest Euclidean distance from boundary).
    sz_mm, sy_mm, sx_mm = spacing[2], spacing[1], spacing[0]
    edt = ndimage.distance_transform_edt(air_sub, sampling=(sz_mm, sy_mm, sx_mm))
    seed_local = np.unravel_index(int(np.argmax(edt)), air_sub.shape)
    seed_ijk = np.array(
        [float(seed_local[2] + i0), float(seed_local[1] + j0), float(seed_local[0] + k0), 1.0],
        dtype=np.float64,
    )
    seed_xyz = (aff @ seed_ijk)[:3]
    seed_lps = (float(seed_xyz[0]), float(seed_xyz[1]), float(seed_xyz[2]))
    return air_sub, seed_lps


# --- Public API ------------------------------------------------------------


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
    vol_data, aff, spacing = _validate_volume(vol)
    b_thr = _validate_finite_float(bone_threshold, "bone_threshold")
    a_thr = _validate_finite_float(air_threshold, "air_threshold")
    if b_thr <= a_thr:
        raise SinusError(
            f"bone_threshold ({b_thr}) must be strictly greater than air_threshold ({a_thr})"
        )

    roi_clean = _validate_roi_lps(roi_lps)
    (x0, y0, z0), (x1, y1, z1) = roi_clean

    # Check all 8 LPS corners against volume FOV in continuous voxel index space.
    corners_lps = np.array(
        [[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)],
        dtype=np.float64,
    )
    inv_aff = np.linalg.inv(aff)
    corners_ijk = (inv_aff[:3, :3] @ corners_lps.T).T + inv_aff[:3, 3]

    nk, nj, ni = vol_data.shape
    max_idx = np.array([ni - 1, nj - 1, nk - 1], dtype=np.float64)
    if np.any(corners_ijk < -_FOV_INDEX_EPS) or np.any(corners_ijk > max_idx + _FOV_INDEX_EPS):
        raise SinusError("roi_lps lies completely or partially outside volume FOV")

    # Crop strictly to ROI index bounding box (+1 voxel margin for exact boundary inclusion).
    i0 = max(0, int(math.floor(float(corners_ijk[:, 0].min()))) - 1)
    j0 = max(0, int(math.floor(float(corners_ijk[:, 1].min()))) - 1)
    k0 = max(0, int(math.floor(float(corners_ijk[:, 2].min()))) - 1)
    i1 = min(ni, int(math.ceil(float(corners_ijk[:, 0].max()))) + 2)
    j1 = min(nj, int(math.ceil(float(corners_ijk[:, 1].max()))) + 2)
    k1 = min(nk, int(math.ceil(float(corners_ijk[:, 2].max()))) + 2)

    if k1 <= k0 or j1 <= j0 or i1 <= i0:
        raise SinusError("roi_lps maps to an empty voxel region")

    # Determine exact voxel centers inside roi_lps using sequential per-axis evaluation
    # to avoid allocating full-volume or redundant 3D coordinate float arrays.
    kk = np.arange(k0, k1, dtype=np.float64)[:, None, None]
    jj = np.arange(j0, j1, dtype=np.float64)[None, :, None]
    ii = np.arange(i0, i1, dtype=np.float64)[None, None, :]

    coord = aff[0, 0] * ii + aff[0, 1] * jj + aff[0, 2] * kk + aff[0, 3]
    in_roi = (coord >= x0 - _ROI_LPS_EPS) & (coord <= x1 + _ROI_LPS_EPS)
    coord = aff[1, 0] * ii + aff[1, 1] * jj + aff[1, 2] * kk + aff[1, 3]
    in_roi &= (coord >= y0 - _ROI_LPS_EPS) & (coord <= y1 + _ROI_LPS_EPS)
    coord = aff[2, 0] * ii + aff[2, 1] * jj + aff[2, 2] * kk + aff[2, 3]
    in_roi &= (coord >= z0 - _ROI_LPS_EPS) & (coord <= z1 + _ROI_LPS_EPS)
    del coord

    if not in_roi.any():
        raise SinusError("roi_lps contains no voxel centers")

    sub_data = vol_data[k0:k1, j0:j1, i0:i1]
    if not np.all(np.isfinite(sub_data[in_roi])):
        raise SinusError("Volume contains non-finite intensities inside roi_lps")

    raw_bone = in_roi & (sub_data >= b_thr)
    raw_air = in_roi & (sub_data <= a_thr)

    if not raw_bone.any():
        raise SinusError("Segmented bone mask inside roi_lps is empty — fail closed")
    if not raw_air.any():
        raise SinusError("Segmented sinus air mask inside roi_lps is empty — fail closed")

    # Remove isolated single/few-voxel salt noise from bone while keeping all valid bone walls.
    struct6 = ndimage.generate_binary_structure(3, 1)
    labeled_bone, n_bone = ndimage.label(raw_bone, structure=struct6)
    if n_bone > 1:
        bone_counts = np.bincount(labeled_bone.ravel())[1:]
        if int(bone_counts.max()) >= _MIN_NOISE_FILTER_VOXELS:
            keep = np.zeros(n_bone + 1, dtype=bool)
            keep[1:] = bone_counts >= _MIN_NOISE_FILTER_VOXELS
            bone_sub = keep[labeled_bone]
        else:
            bone_sub = raw_bone
    else:
        bone_sub = raw_bone

    air_sub, seed_lps = _select_sinus_air_component(
        raw_air, sub_data, aff, k0, j0, i0, roi_clean, spacing
    )

    if not bone_sub.any():
        raise SinusError("Segmented bone mask inside roi_lps is empty — fail closed")
    if not air_sub.any():
        raise SinusError("Segmented sinus air mask inside roi_lps is empty — fail closed")

    bone_mask = np.zeros(vol_data.shape, dtype=bool)
    air_mask = np.zeros(vol_data.shape, dtype=bool)
    bone_mask[k0:k1, j0:j1, i0:i1] = bone_sub
    air_mask[k0:k1, j0:j1, i0:i1] = air_sub

    return SinusSegmentationResult(
        bone_mask=bone_mask,
        air_mask=air_mask,
        affine=aff.copy(),
        roi_lps=roi_clean,
        bone_threshold=b_thr,
        air_threshold=a_thr,
        method="roi_region_growing",
        provenance={
            "frame": "CBCT_LPS",
            "units": "mm",
            "roi_voxel_bounds_kji": ((k0, k1), (j0, j1), (i0, i1)),
            "bone_voxel_count": int(bone_sub.sum()),
            "air_voxel_count": int(air_sub.sum()),
            "air_seed_lps": tuple(round(v, 4) for v in seed_lps),
            "review_status": "unreviewed",
        },
    )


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
    step_mm: float = 0.05,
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
        bone_mask: An object carrying ``.data`` (boolean ``[k, j, i]`` ndarray)
            and ``.affine`` (4x4 voxel->LPS matrix, e.g. ``ivn.geom.grid.LabelMap``),
            or a boolean ``[k, j, i]`` ``np.ndarray`` matching ``vol.data.shape``
            paired with an explicit ``bone_affine``. Passing a bare ``np.ndarray``
            without ``bone_affine`` is refused fail-closed with ``SinusError``
            (matching ``A4-02`` / ``ivn/geom/geometry.py``).
        sinus_floor_or_cavity_mask: An object carrying ``.data`` and ``.affine``
            (e.g. ``LabelMap``), or a boolean ``[k, j, i]`` ``np.ndarray`` of the
            sinus floor or sinus cavity/air lumen matching ``vol.data.shape`` paired
            with an explicit ``sinus_affine``. Passing a bare ``np.ndarray`` without
            ``sinus_affine`` is refused fail-closed with ``SinusError``. Used to
            verify that the measured bone exit along ``axis_lps`` faces the sinus.
        vol: Reference CBCT ``Volume`` providing voxel->LPS affine and spacing.
        site_lps: Site coordinate ``(x, y, z)`` in ``CBCT_LPS`` (mm) near/on the
            alveolar crest.
        axis_lps: Unit direction vector ``(dx, dy, dz)`` in ``CBCT_LPS`` pointing
            from crestal bone toward the maxillary sinus.
        error_budget_mm: Mandatory non-negative error budget in mm (no default).
        bone_affine: Explicit 4x4 affine for ``bone_mask``. REQUIRED when
            ``bone_mask`` is a bare ``np.ndarray`` (omitting it raises
            ``SinusError`` fail-closed). If provided alongside a ``LabelMap`` /
            ``.affine`` object, MUST match both ``bone_mask.affine`` and
            ``vol.affine``.
        sinus_affine: Explicit 4x4 affine for ``sinus_floor_or_cavity_mask``.
            REQUIRED when ``sinus_floor_or_cavity_mask`` is a bare ``np.ndarray``
            (omitting it raises ``SinusError`` fail-closed). If provided alongside
            a ``LabelMap`` / ``.affine`` object, MUST match both
            ``sinus_floor_or_cavity_mask.affine`` and ``vol.affine``.
        step_mm: Ray sampling step size in mm (default ``0.05`` mm).

    Returns:
        ``ResidualBoneHeightResult`` in ``CBCT_LPS`` (mm).

    Raises:
        SinusError: Fail closed if either mask is a bare ``np.ndarray`` without
            an explicit affine (``bone_affine`` / ``sinus_affine``), is empty, has
            wrong shape/dtype, or has a mismatched affine (including same-shape
            masks with flipped or shifted affines), if ``site_lps`` is outside FOV
            or the ray traverses bone without reaching ``sinus_floor_or_cavity_mask``,
            if ``axis_lps`` is ``None``, non-unit, or non-finite, or if
            ``error_budget_mm`` is missing, ``None``, ``bool``, non-finite, or
            negative.
    """
    vol_data, aff, spacing = _validate_volume(vol)
    vol_shape = (int(vol_data.shape[0]), int(vol_data.shape[1]), int(vol_data.shape[2]))

    bone_arr, bone_source = _unpack_and_validate_mask(
        bone_mask,
        vol_shape,
        aff,
        "bone_mask",
        explicit_affine=bone_affine,
        affine_name="bone_affine",
    )
    sinus_arr, sinus_source = _unpack_and_validate_mask(
        sinus_floor_or_cavity_mask,
        vol_shape,
        aff,
        "sinus_floor_or_cavity_mask",
        explicit_affine=sinus_affine,
        affine_name="sinus_affine",
    )

    site_tuple = _validate_vec3(site_lps, "site_lps")
    axis_tuple = _validate_vec3(axis_lps, "axis_lps")
    budget = _validate_finite_float(error_budget_mm, "error_budget_mm")
    if budget < 0.0:
        raise SinusError(f"error_budget_mm must be >= 0, got {budget}")

    step = _validate_finite_float(step_mm, "step_mm")
    if step <= 0.0:
        raise SinusError(f"step_mm must be > 0, got {step}")

    axis_vec = np.array(axis_tuple, dtype=np.float64)
    axis_norm = float(np.linalg.norm(axis_vec))
    if abs(axis_norm - 1.0) > _AXIS_UNIT_TOL:
        raise SinusError(
            f"axis_lps must be a unit vector (|norm - 1| <= {_AXIS_UNIT_TOL}), got norm={axis_norm:.6g}"
        )
    axis_unit = axis_vec / axis_norm
    site_vec = np.array(site_tuple, dtype=np.float64)

    # Transform ray origin and direction into continuous voxel index space (i, j, k).
    inv_aff = np.linalg.inv(aff)
    site_ijk = inv_aff[:3, :3] @ site_vec + inv_aff[:3, 3]
    d_ijk = inv_aff[:3, :3] @ axis_unit

    nk, nj, ni = vol_shape
    max_idx = np.array([ni - 1, nj - 1, nk - 1], dtype=np.float64)
    if np.any(site_ijk < -_FOV_INDEX_EPS) or np.any(site_ijk > max_idx + _FOV_INDEX_EPS):
        raise SinusError(f"site_lps {site_tuple} lies outside volume FOV")

    # Ray-box slab intersection against [0, ni-1] x [0, nj-1] x [0, nk-1].
    t_fov_min = -math.inf
    t_fov_max = math.inf
    for dim in range(3):
        origin_d = float(site_ijk[dim])
        dir_d = float(d_ijk[dim])
        hi_d = float(max_idx[dim])
        if abs(dir_d) < 1e-12:
            if origin_d < -_FOV_INDEX_EPS or origin_d > hi_d + _FOV_INDEX_EPS:
                raise SinusError(f"site_lps {site_tuple} lies outside volume FOV")
        else:
            t1 = (0.0 - origin_d) / dir_d
            t2 = (hi_d - origin_d) / dir_d
            if t1 > t2:
                t1, t2 = t2, t1
            t_fov_min = max(t_fov_min, t1)
            t_fov_max = min(t_fov_max, t2)

    if not (math.isfinite(t_fov_min) and math.isfinite(t_fov_max)) or t_fov_max < t_fov_min:
        raise SinusError("Ray through site_lps does not intersect volume FOV")

    # Build ray parameter array anchored cleanly at t = 0.0.
    n_neg = int(math.floor(max(0.0, -t_fov_min) / step))
    n_pos = int(math.floor(max(0.0, t_fov_max) / step))
    ts = np.arange(-n_neg, n_pos + 1, dtype=np.float64) * step
    idx0 = n_neg
    if t_fov_min < ts[0] - 1e-9:
        ts = np.concatenate(([t_fov_min], ts))
        idx0 += 1
    if t_fov_max > ts[-1] + 1e-9:
        ts = np.concatenate((ts, [t_fov_max]))

    if ts.size < 2:
        raise SinusError("Ray span inside FOV is too short to measure RBH")

    ijk_pts = site_ijk[None, :] + ts[:, None] * d_ijk[None, :]
    bone_tri = _sample_mask_trilinear(bone_arr, ijk_pts)
    sinus_tri = _sample_mask_trilinear(sinus_arr, ijk_pts)
    sinus_near = _sample_mask_nearest(sinus_arr, ijk_pts)

    in_bone = bone_tri >= 0.5
    in_sinus = (sinus_tri >= 0.5) | sinus_near

    # Locate the contiguous subantral bone segment at/immediately ahead of site_lps.
    if bool(in_bone[idx0]):
        start_idx = idx0
        while start_idx > 0 and bool(in_bone[start_idx - 1]):
            start_idx -= 1
        end_idx = idx0
        while end_idx + 1 < ts.size and bool(in_bone[end_idx + 1]):
            end_idx += 1
    else:
        if bool(in_sinus[idx0]):
            raise SinusError("site_lps lies inside sinus_floor_or_cavity_mask rather than crestal bone")
        ahead_bone = np.nonzero(in_bone[idx0 + 1 :])[0]
        if ahead_bone.size == 0:
            raise SinusError("Ray from site_lps along +axis_lps never intersects bone_mask")
        start_idx = idx0 + 1 + int(ahead_bone[0])
        if np.any(in_sinus[idx0:start_idx]):
            raise SinusError(
                "Ray encounters sinus_floor_or_cavity_mask before entering subantral bone_mask"
            )
        end_idx = start_idx
        while end_idx + 1 < ts.size and bool(in_bone[end_idx + 1]):
            end_idx += 1

    if start_idx == 0:
        raise SinusError("Crestal bone entry reaches FOV boundary — cannot measure full RBH")
    if end_idx >= ts.size - 1:
        raise SinusError("Bone segment reaches FOV boundary without reaching sinus floor")

    # Verify the bone exit along +axis_lps faces sinus_floor_or_cavity_mask BEFORE any
    # subsequent bone structure (e.g. sinus roof) or FOV exit.
    tail_bone = np.nonzero(in_bone[end_idx + 1 :])[0]
    next_bone_idx = (end_idx + 1 + int(tail_bone[0])) if tail_bone.size > 0 else int(ts.size)

    post_sinus = in_sinus[end_idx + 1 : next_bone_idx]
    if post_sinus.any():
        sinus_hit_idx = end_idx + 1 + int(np.argmax(post_sinus))
        sinus_contact_t = float(ts[sinus_hit_idx])
    elif bool(in_sinus[end_idx]) and not bool(in_sinus[start_idx]):
        # Allow a thin sinus-floor surface mask that explicitly labels the cortical exit voxel.
        sinus_contact_t = float(ts[end_idx])
    else:
        raise SinusError(
            "Ray exits bone_mask without encountering sinus_floor_or_cavity_mask along +axis_lps"
        )

    # Sub-step linear refinement of the 0.5 iso-surface crossings for bone entry and exit.
    v_before = float(bone_tri[start_idx - 1])
    v_enter = float(bone_tri[start_idx])
    frac_enter = (0.5 - v_before) / (v_enter - v_before) if v_enter > v_before else 0.5
    t_crest = float(ts[start_idx - 1] + frac_enter * (ts[start_idx] - ts[start_idx - 1]))

    v_exit = float(bone_tri[end_idx])
    v_after = float(bone_tri[end_idx + 1])
    frac_exit = (v_exit - 0.5) / (v_exit - v_after) if v_exit > v_after else 0.5
    t_floor = float(ts[end_idx] + frac_exit * (ts[end_idx + 1] - ts[end_idx]))

    rbh_mm = float(t_floor - t_crest)
    if not math.isfinite(rbh_mm) or rbh_mm <= 0.0:
        raise SinusError(f"Computed non-positive RBH ({rbh_mm}) — fail closed")

    crest_pt = site_vec + t_crest * axis_unit
    floor_pt = site_vec + t_floor * axis_unit
    discretization_mm = float(0.5 * max(spacing))
    rbh_after_budget_mm = float(rbh_mm - budget)

    return ResidualBoneHeightResult(
        rbh_mm=rbh_mm,
        rbh_after_budget_mm=rbh_after_budget_mm,
        error_budget_mm=budget,
        discretization_mm=discretization_mm,
        crest_point_lps=(float(crest_pt[0]), float(crest_pt[1]), float(crest_pt[2])),
        sinus_floor_point_lps=(float(floor_pt[0]), float(floor_pt[1]), float(floor_pt[2])),
        site_lps=site_tuple,
        axis_lps=(float(axis_unit[0]), float(axis_unit[1]), float(axis_unit[2])),
        provenance={
            "frame": "CBCT_LPS",
            "units": "mm",
            "step_mm": step,
            "t_crest_mm": t_crest,
            "t_sinus_floor_mm": t_floor,
            "sinus_contact_t_mm": sinus_contact_t,
            "sinus_gap_mm": float(max(0.0, sinus_contact_t - t_floor)),
            "bone_mask_source": bone_source,
            "sinus_mask_source": sinus_source,
        },
    )
