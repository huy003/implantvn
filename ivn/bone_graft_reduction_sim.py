"""Alveolar bone reduction plane simulator and immediate-socket / sinus-lift graft estimator.

Pure Python / NumPy / SciPy module operating strictly in ``CBCT_LPS`` (mm).
Zero Qt, VTK, or network imports. Python 3.9+ AST clean.

RESEARCH ONLY — NOT FOR CLINICAL USE. All numeric outputs carry ``draft_ai=True``
and ``clinician_approval_required=True`` and represent geometric estimates only
(never biological regeneration or resorption predictions).

Grid & coordinate conventions (aligned with ``ivn.geom.grid``, ``ivn.frames``,
``ivn.bone_reduction_qc``, and ``ivn.sinus_lift``):
- 3D binary masks have shape ``(nk, nj, ni)`` = ``[k, j, i]`` = ``[slice, row, col]``,
  dtype ``bool``.
- ``affine_lps`` is a validated right-handed orthonormal 4x4 matrix mapping homogeneous
  voxel index ``[i, j, k, 1]`` to ``CBCT_LPS`` (mm).
- All functions are strictly non-destructive (never mutate caller-owned masks or arrays).
- All scalar clinical thresholds are exposed as explicit configurable keyword parameters
  with documented defaults (``preset_source="guideline_default"``). Verified against:
  * **BSR floor (clean-room, zero copied code/pseudocode):**
    ``K5_sinus_graft_bone_dossier.md`` (S1–S2, P7), ``docs/research/R-08_bsr_exhaustion_part1.md`` §1
    (``BSR-SINUS-GRAFT``), ``parity_audit/ALGORITHM_TRANSFER_MATRIX.csv`` (``H03``), and
    ``config/presets/sinus_bsr_observed.json`` confirm BSR has zero sinus-lift, bone-graft,
    socket jumping-gap, or bone-reduction plane formulas (only soft-tissue gingiva inflation).
    Observed BSR nerve-clearance default ``2.0 mm`` (``BSP!0x140b2ade0``, ``R-14``/``R-16``,
    ``BSP!0x1414859d0``) matches ``DEFAULT_MIN_HAZARD_CLEARANCE_MM``.
  * **OSS references (clean-room algorithmic parity; MIT, zero copied code):**
    ``dentistry-implant-planner/dentistry/plan_safety.py`` (``SAFETY_MARGIN_MM=2.00``),
    ``ridge.py`` (``WIDTH_BELOW_CREST_MM=1.0``, FOV-limited sinus label refusal, CBCT gain drift
    reinforcing F06), ``implants.py`` (``6.0–8.0 mm`` short band); and
    ``Dental-CBCT-Viewer/src/core/safety.ts`` & ``guideValidate.ts`` (``nerve: 2 mm`` clearance;
    ``sinus: 1 mm``). Defaults also align with ``config/presets/socket_engagement_qc_ivn.json``
    (``max_ungrafted_jumping_gap_mm=2.0``) and ``config/presets/lateral_sinus_window_qc_ivn.json``
    (``2.0 mm`` clearance). Remaining 11 cloned OSS repos contain no matching algorithms.
  Note on thickened Schneiderian mucosa (matching ``ivn.sinus_lift``): callers passing
  ``sinus_mask`` to :func:`estimate_sinus_graft_dome_volume` should supply the full bony
  sinus cavity mask rather than an air-only lumen mask when mucosal thickening is present.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal, localcontext
import math
from typing import Any, Dict, FrozenSet, List, Optional, Tuple

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from ivn.bone_reduction_qc import AlveoloplastyPlaneSpec
from ivn.geom.geometry import CroppedMask
from ivn.geom.grid import GeometryError, validate_voxel_affine
from ivn.phi_f06_guard import PhiF06GuardError, validate_clean_identifier

__all__ = [
    "BoneGraftReductionError",
    "PRESET_SOURCE_GUIDELINE",
    "DEFAULT_PROSTHETIC_SPACE_MM",
    "DEFAULT_MIN_RESIDUAL_BONE_HEIGHT_MM",
    "DEFAULT_MIN_HAZARD_CLEARANCE_MM",
    "DEFAULT_JUMPING_GAP_GRAFT_THRESHOLD_MM",
    "DEFAULT_SUBCRESTAL_DEPTHS_MM",
    "DEFAULT_SINUS_PERFORATION_RISK_MM",
    "STANDARD_GRAFT_VIAL_SIZES_CC",
    "ALLOWED_DOME_PROFILES",
    "FrozenReductionPlane",
    "PlateauWidthProfile",
    "BoneReductionSimResult",
    "SocketJumpingGapResult",
    "SinusGraftDomeResult",
    "simulate_bone_reduction_plane",
    "estimate_socket_jumping_gap_volume",
    "estimate_sinus_graft_dome_volume",
]


# Documented guideline defaults (always overridable by caller; require clinician confirmation).
PRESET_SOURCE_GUIDELINE: str = "guideline_default"
DEFAULT_PROSTHETIC_SPACE_MM: float = 15.0  # Typical All-on-X FP3 restorative space target
DEFAULT_MIN_RESIDUAL_BONE_HEIGHT_MM: float = 8.0
DEFAULT_MIN_HAZARD_CLEARANCE_MM: float = 2.0
DEFAULT_JUMPING_GAP_GRAFT_THRESHOLD_MM: float = 2.0
DEFAULT_SUBCRESTAL_DEPTHS_MM: Tuple[float, float] = (1.0, 3.0)
DEFAULT_SINUS_PERFORATION_RISK_MM: float = 10.0
STANDARD_GRAFT_VIAL_SIZES_CC: Tuple[float, ...] = (0.25, 0.5, 1.0, 2.0)
ALLOWED_DOME_PROFILES: FrozenSet[str] = frozenset({"ellipsoid", "paraboloid", "cylinder"})

_FRAME_LPS: str = "CBCT_LPS"
_EVIDENCE_TIER_ESTIMATED: str = "ESTIMATED"
_BOUNDARY_TOL_MM: float = 1e-9
_PLANE_EPS_MM: float = 1e-9
_MM3_PER_CC: float = 1000.0
_SLAB_TARGET_VOXELS: int = 250_000
_MAX_COORD_MM: float = 1e9
_MAX_NORMAL_MAG: float = 1e305
_MIN_DIR_NORM: float = 1e-9
_MAX_IMPLANT_DIM_MM: float = 100.0
_MAX_DOME_DIM_MM: float = 50.0
_MAX_HAZARD_POINTS: int = 200_000

_EXACT_REAL_SCALAR_TYPES = (
    int,
    float,
    np.int8,
    np.int16,
    np.int32,
    np.int64,
    np.uint8,
    np.uint16,
    np.uint32,
    np.uint64,
    np.float16,
    np.float32,
    np.float64,
)


class BoneGraftReductionError(ValueError):
    """Fail-closed validation or geometric domain error."""


# =============================================================================
# Strict input validation helpers (fail closed, zero mutation)
# =============================================================================


def _coerce_finite_float(
    value: Any,
    label: str,
    *,
    allow_negative: bool = False,
    allow_zero: bool = True,
    max_abs: float = _MAX_COORD_MM,
) -> float:
    if isinstance(value, (bool, np.bool_)) or value is None:
        raise BoneGraftReductionError(f"{label}: boolean or None is not allowed")
    if type(value) is np.ndarray:
        if value.ndim != 0 or value.dtype == np.dtype(bool) or value.dtype.kind == "b":
            raise BoneGraftReductionError(f"{label}: expected scalar real value")
        value = value.item()
        if isinstance(value, (bool, np.bool_)):
            raise BoneGraftReductionError(f"{label}: boolean scalar is not allowed")
    if type(value) not in _EXACT_REAL_SCALAR_TYPES:
        raise BoneGraftReductionError(f"{label}: expected finite real scalar")
    try:
        out = float(value)
    except (OverflowError, ValueError, TypeError):
        raise BoneGraftReductionError(f"{label}: float conversion overflow") from None
    if not math.isfinite(out) or abs(out) > max_abs:
        raise BoneGraftReductionError(f"{label}: non-finite or out-of-range value")
    if not allow_negative and (out < 0.0 or (out == 0.0 and not allow_zero)):
        raise BoneGraftReductionError(f"{label}: value outside allowed domain")
    return 0.0 if out == 0.0 else out


def _take_bounded_list(value: Any, max_items: int, label: str, *, exact_len: Optional[int] = None) -> List[Any]:
    """Materialize an iterable into a list without draining unbounded generators."""
    try:
        it = iter(value)
    except TypeError:
        raise BoneGraftReductionError(f"{label}: expected iterable") from None
    out: List[Any] = []
    limit = exact_len if exact_len is not None else max_items
    for item in it:
        out.append(item)
        if len(out) > limit:
            if exact_len is not None:
                raise BoneGraftReductionError(f"{label}: expected exactly {exact_len} elements")
            raise BoneGraftReductionError(f"{label}: element count exceeds allowed limit")
    if exact_len is not None and len(out) != exact_len:
        raise BoneGraftReductionError(f"{label}: expected exactly {exact_len} elements")
    return out


def _coerce_vec3(value: Any, label: str, *, max_abs: float = _MAX_COORD_MM) -> np.ndarray:
    if value is None or isinstance(value, (bool, np.bool_, str, bytes, bytearray, dict, set, frozenset)):
        raise BoneGraftReductionError(f"{label}: expected 3-element numeric vector")
    if type(value) is np.ndarray:
        if value.ndim != 1 or value.shape != (3,):
            raise BoneGraftReductionError(f"{label}: expected shape (3,)")
        if value.dtype == np.dtype(bool) or value.dtype.kind == "b":
            raise BoneGraftReductionError(f"{label}: boolean array is not allowed")
        if value.dtype == object:
            items = [value[0], value[1], value[2]]
        elif value.dtype.kind in ("i", "u", "f"):
            arr = np.asarray(value, dtype=np.float64)
            if not np.all(np.isfinite(arr)) or float(np.max(np.abs(arr))) > max_abs:
                raise BoneGraftReductionError(f"{label}: non-finite or out-of-range vector")
            return arr.copy()
        else:
            raise BoneGraftReductionError(f"{label}: expected real numeric vector")
    else:
        items = _take_bounded_list(value, 3, label, exact_len=3)
    return np.array(
        [
            _coerce_finite_float(items[0], f"{label}[0]", allow_negative=True, max_abs=max_abs),
            _coerce_finite_float(items[1], f"{label}[1]", allow_negative=True, max_abs=max_abs),
            _coerce_finite_float(items[2], f"{label}[2]", allow_negative=True, max_abs=max_abs),
        ],
        dtype=np.float64,
    )


def _normalize_dir3(value: Any, label: str) -> np.ndarray:
    vec = _coerce_vec3(value, label, max_abs=_MAX_NORMAL_MAG)
    m = max(abs(float(vec[0])), abs(float(vec[1])), abs(float(vec[2])))
    if not math.isfinite(m) or m <= 0.0:
        raise BoneGraftReductionError(f"{label}: zero-length direction vector")
    scaled = vec / m
    sn = math.hypot(float(scaled[0]), float(scaled[1]), float(scaled[2]))
    nrm = m * sn
    if not math.isfinite(sn) or sn <= 0.0 or (math.isfinite(nrm) and nrm <= _MIN_DIR_NORM):
        raise BoneGraftReductionError(f"{label}: degenerate near-zero direction vector")
    unit = scaled / sn
    return np.where(unit == 0.0, 0.0, unit)


def _validate_mask_and_affine(
    mask: Any,
    affine_lps: Any,
    mask_name: str,
    *,
    allow_empty: bool = False,
) -> Tuple[np.ndarray, np.ndarray, Tuple[float, float, float], float]:
    if type(mask) is not np.ndarray or mask.ndim != 3:
        raise BoneGraftReductionError(f"{mask_name}: expected 3D numpy.ndarray [k, j, i]")
    if mask.dtype != np.dtype(bool):
        raise BoneGraftReductionError(f"{mask_name}: expected dtype bool, got {mask.dtype}")
    if any(int(d) <= 0 for d in mask.shape):
        raise BoneGraftReductionError(f"{mask_name}: all dimensions must be > 0")
    if not allow_empty and not bool(mask.any()):
        raise BoneGraftReductionError(f"{mask_name}: mask is empty")
    try:
        aff = validate_voxel_affine(affine_lps, name="affine_lps")
    except GeometryError as exc:
        raise BoneGraftReductionError(str(exc)) from None
    cols = aff[:3, :3]
    spacing = (
        float(np.linalg.norm(cols[:, 0])),
        float(np.linalg.norm(cols[:, 1])),
        float(np.linalg.norm(cols[:, 2])),
    )
    voxel_vol_mm3 = abs(float(np.linalg.det(cols)))
    if not math.isfinite(voxel_vol_mm3) or voxel_vol_mm3 <= 0.0:
        raise BoneGraftReductionError("affine_lps: degenerate voxel volume")
    return mask, aff, spacing, voxel_vol_mm3


def _validate_hazard_points(points: Any) -> np.ndarray:
    if points is None or isinstance(points, (bool, np.bool_, str, bytes, bytearray, dict, set, frozenset)):
        raise BoneGraftReductionError("hazard_points_lps: expected sequence of shape (M, 3)")
    if type(points) is np.ndarray:
        if points.ndim != 2 or int(points.shape[1]) != 3:
            raise BoneGraftReductionError("hazard_points_lps: expected shape (M, 3)")
        n_pts = int(points.shape[0])
        if n_pts < 1 or n_pts > _MAX_HAZARD_POINTS:
            raise BoneGraftReductionError("hazard_points_lps: point count out of allowed range")
        if points.dtype == np.dtype(bool) or points.dtype.kind == "b":
            raise BoneGraftReductionError("hazard_points_lps: boolean array is not allowed")
        if points.dtype == object:
            return np.vstack([_coerce_vec3(points[r], f"hazard_points_lps[{r}]") for r in range(n_pts)])
        if points.dtype.kind not in ("i", "u", "f"):
            raise BoneGraftReductionError("hazard_points_lps: expected real numeric coordinates")
        arr = np.asarray(points, dtype=np.float64)
        if not np.all(np.isfinite(arr)) or float(np.max(np.abs(arr))) > _MAX_COORD_MM:
            raise BoneGraftReductionError("hazard_points_lps: non-finite or out-of-range coordinates")
        return arr.copy()
    rows = _take_bounded_list(points, _MAX_HAZARD_POINTS, "hazard_points_lps")
    if len(rows) < 1:
        raise BoneGraftReductionError("hazard_points_lps: point count out of allowed range")
    return np.vstack([_coerce_vec3(row, f"hazard_points_lps[{r}]") for r, row in enumerate(rows)])


def _validate_id(value: Any, field_name: str) -> str:
    try:
        return validate_clean_identifier(value, field_name=field_name)
    except PhiF06GuardError as exc:
        raise BoneGraftReductionError(str(exc)) from None


def _unit_vec_to_tuple(vec: np.ndarray) -> Tuple[float, float, float]:
    return (
        0.0 if float(vec[0]) == 0.0 else float(vec[0]),
        0.0 if float(vec[1]) == 0.0 else float(vec[1]),
        0.0 if float(vec[2]) == 0.0 else float(vec[2]),
    )


def _voxel_extent_along(cols: np.ndarray, unit_dir: np.ndarray) -> float:
    """Exact projection span of one voxel cell along ``unit_dir`` (SE(3)-invariant)."""
    proj = cols.T @ unit_dir
    return float(np.abs(proj).sum())


def _project_plane_anchor(
    origin_lps: np.ndarray,
    ref_centroid_lps: np.ndarray,
    normal_unit: np.ndarray,
) -> np.ndarray:
    """Project centroid onto plane in 80-digit Decimal arithmetic to avoid tangential sliding loss."""
    with localcontext() as ctx:
        ctx.prec = 80
        offset = float(
            sum(
                (Decimal.from_float(float(origin_lps[idx])) - Decimal.from_float(float(ref_centroid_lps[idx])))
                * Decimal.from_float(float(normal_unit[idx]))
                for idx in range(3)
            )
        )
    if not math.isfinite(offset):
        raise BoneGraftReductionError("plane projection offset is non-finite")
    return ref_centroid_lps + offset * normal_unit


def _orthonormal_plane_basis_from_dir(normal_unit: np.ndarray, hint_dir: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Build right-handed ``(u, v)`` on plane orthogonal to ``normal_unit`` anchored to ``hint_dir``."""
    proj = hint_dir - float(np.dot(hint_dir, normal_unit)) * normal_unit
    norm_p = math.hypot(float(proj[0]), float(proj[1]), float(proj[2]))
    if not math.isfinite(norm_p) or norm_p <= _MIN_DIR_NORM:
        raise BoneGraftReductionError("direction vector is parallel to plane or axis")
    u_hat = proj / norm_p
    v_hat = np.cross(normal_unit, u_hat)
    v_hat = v_hat / math.hypot(float(v_hat[0]), float(v_hat[1]), float(v_hat[2]))
    return u_hat, v_hat


def _deterministic_plane_basis(normal_unit: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    idx_min = int(np.argmin(np.abs(normal_unit)))
    ref = np.zeros(3, dtype=np.float64)
    ref[idx_min] = 1.0
    return _orthonormal_plane_basis_from_dir(normal_unit, ref)


def _foreground_coords_lps(mask: np.ndarray, aff: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(kk, jj, ii, pts_lps)`` for all True voxels without allocating full-grid float arrays."""
    kk, jj, ii = np.nonzero(mask)
    if kk.size == 0:
        return kk, jj, ii, np.empty((0, 3), dtype=np.float64)
    cols = aff[:3, :3]
    origin = aff[:3, 3]
    pts = np.empty((kk.size, 3), dtype=np.float64)
    for start in range(0, kk.size, _SLAB_TARGET_VOXELS):
        stop = min(kk.size, start + _SLAB_TARGET_VOXELS)
        ijk = np.column_stack((ii[start:stop], jj[start:stop], kk[start:stop])).astype(np.float64)
        pts[start:stop] = ijk @ cols.T + origin[None, :]
    return kk, jj, ii, pts


def _two_pass_mean(pts: np.ndarray) -> np.ndarray:
    c0 = np.mean(pts, axis=0)
    return c0 + np.mean(pts - c0, axis=0)


def _plane_pca_basis(
    pts_rel: np.ndarray,
    normal_unit: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute SE(3)-equivariant ``(major_tangent_hat, minor_buccolingual_hat)`` in the cut plane."""
    proj_n = pts_rel @ normal_unit
    pts_perp = pts_rel - proj_n[:, None] * normal_unit[None, :]
    centered = pts_perp - _two_pass_mean(pts_perp)[None, :]
    cov = (centered.T @ centered) / max(1, centered.shape[0])
    # Project out normal direction explicitly before eigendecomposition.
    proj_mat = np.eye(3, dtype=np.float64) - np.outer(normal_unit, normal_unit)
    cov_plane = proj_mat @ cov @ proj_mat
    eigvals, eigvecs = np.linalg.eigh(cov_plane)
    # Remove the eigenvector most aligned with normal_unit (zero eigenvalue).
    align = np.abs(eigvecs.T @ normal_unit)
    keep = np.argsort(align)[:2]
    order = keep[np.argsort(eigvals[keep])[::-1]]
    major = eigvecs[:, int(order[0])]
    major = major - float(np.dot(major, normal_unit)) * normal_unit
    major_norm = math.hypot(float(major[0]), float(major[1]), float(major[2]))
    if major_norm <= _MIN_DIR_NORM:
        return _deterministic_plane_basis(normal_unit)
    t_hat = major / major_norm
    b_hat = np.cross(normal_unit, t_hat)
    b_hat = b_hat / math.hypot(float(b_hat[0]), float(b_hat[1]), float(b_hat[2]))
    return t_hat, b_hat


def _split_contiguous_widths(vals_sorted: np.ndarray, voxel_width: float, gap_tol: float) -> List[float]:
    if vals_sorted.size == 0:
        return []
    widths: List[float] = []
    seg_start = float(vals_sorted[0])
    prev = seg_start
    for idx in range(1, vals_sorted.size):
        cur = float(vals_sorted[idx])
        if cur - prev > gap_tol:
            widths.append((prev - seg_start) + voxel_width)
            seg_start = cur
        prev = cur
    widths.append((prev - seg_start) + voxel_width)
    return widths


def _compute_plateau_width_profile(
    plateau_pts: np.ndarray,
    p_anchor: np.ndarray,
    normal_unit: np.ndarray,
    cols: np.ndarray,
    spacing: Tuple[float, float, float],
    buccolingual_dir_lps: Optional[np.ndarray],
) -> Tuple[Optional[PlateauWidthProfile], np.ndarray, np.ndarray, Optional[Tuple[float, float, float, float]]]:
    """Measure SE(3)-invariant buccolingual width profile across the post-reduction crestal plateau."""
    if plateau_pts.shape[0] == 0:
        t_def, b_def = _deterministic_plane_basis(normal_unit)
        return None, t_def, b_def, None

    pts_rel = plateau_pts - p_anchor[None, :]
    if buccolingual_dir_lps is not None:
        b_hat, t_hat_neg = _orthonormal_plane_basis_from_dir(normal_unit, buccolingual_dir_lps)
        t_hat = -t_hat_neg
        # Ensure right-handedness: t_hat x b_hat = +normal_unit.
        if float(np.dot(np.cross(t_hat, b_hat), normal_unit)) < 0.0:
            t_hat = -t_hat
        explicit_bl = True
    else:
        t_hat, b_hat = _plane_pca_basis(pts_rel, normal_unit)
        explicit_bl = False

    # Re-center in the cut plane at the plateau centroid for numeric stability & SE(3) invariance.
    c_rel = _two_pass_mean(pts_rel)
    c_plane = c_rel - float(np.dot(c_rel, normal_unit)) * normal_unit
    q_rel = pts_rel - c_plane[None, :]

    t_coords = q_rel @ t_hat
    b_coords = q_rel @ b_hat
    w_b = _voxel_extent_along(cols, b_hat)
    w_t = _voxel_extent_along(cols, t_hat)
    bin_step = max(w_t, max(spacing))
    # Strictly SE(3)-invariant gap tolerance preventing false splits on oblique grids.
    diag_spacing = math.hypot(spacing[0], spacing[1], spacing[2])
    gap_tol = 1.5 * max(diag_spacing, w_b)

    t_min = float(np.min(t_coords))
    t_max = float(np.max(t_coords))
    b_min = float(np.min(b_coords))
    b_max = float(np.max(b_coords))
    # Express plateau bbox in the plane's local frame anchored at p_anchor (origin_lps_mm).
    u_off = float(np.dot(c_plane, t_hat))
    v_off = float(np.dot(c_plane, b_hat))
    bbox_uv = (t_min + u_off, t_max + u_off, b_min + v_off, b_max + v_off)

    n_bins = max(1, int(math.floor((t_max - t_min) / bin_step)) + 1)
    bin_indices = np.clip(np.floor((t_coords - t_min) / bin_step).astype(np.int64), 0, n_bins - 1)

    station_widths: List[float] = []
    multi_seg_bins = 0
    non_empty_bins = 0
    for b_idx in range(n_bins):
        sel = b_coords[bin_indices == b_idx]
        if sel.size == 0:
            continue
        non_empty_bins += 1
        segs = _split_contiguous_widths(np.sort(sel), w_b, gap_tol)
        if len(segs) >= 2:
            multi_seg_bins += 1
        station_widths.extend(segs)

    # Detect curved horseshoe arch or hollow/split plateau (centroid lies in empty tongue/gap space).
    dists_to_centroid = np.hypot(t_coords, b_coords)
    centroid_empty = float(np.min(dists_to_centroid)) > gap_tol
    use_arch_edt = (not explicit_bl) and (centroid_empty or multi_seg_bins >= 3)

    if use_arch_edt:
        # Match in-plane projected voxel extents so anisotropic thick slices never leave empty stripes.
        ds = max(min(spacing), w_t, w_b)
        pad = 2
        nt = int(math.ceil((t_max - t_min) / ds)) + 1 + 2 * pad
        nb = int(math.ceil((b_max - b_min) / ds)) + 1 + 2 * pad
        if nt * nb <= 4_000_000:
            img = np.zeros((nt, nb), dtype=bool)
            it = np.clip(np.rint((t_coords - t_min) / ds).astype(np.int64) + pad, 0, nt - 1)
            ib = np.clip(np.rint((b_coords - b_min) / ds).astype(np.int64) + pad, 0, nb - 1)
            img[it, ib] = True
            # Close tiny diagonal pinholes created by oblique slicing of a 3D grid.
            img_closed = ndimage.binary_closing(img, structure=np.ones((3, 3), dtype=bool))
            edt = ndimage.distance_transform_edt(img_closed) * ds
            # Medial-ridge pixels: local maxima in a 5x5 window reject 1-pixel staircase spurs.
            local_max = img_closed & (edt >= ndimage.maximum_filter(edt, size=5) - 1e-12)
            ridge_edt = edt[local_max]
            if ridge_edt.size > 0:
                widths_arr = np.maximum(ds, 2.0 * ridge_edt - 0.5 * ds)
                profile = PlateauWidthProfile(
                    min_mm=float(np.min(widths_arr)),
                    median_mm=float(np.median(widths_arr)),
                    max_mm=float(np.max(widths_arr)),
                    n_stations=int(widths_arr.size),
                    method="arch_edt_medial_ridge",
                )
                return profile, t_hat, b_hat, bbox_uv

    if not station_widths:
        return None, t_hat, b_hat, bbox_uv

    widths_arr = np.asarray(station_widths, dtype=np.float64)
    profile = PlateauWidthProfile(
        min_mm=float(np.min(widths_arr)),
        median_mm=float(np.median(widths_arr)),
        max_mm=float(np.max(widths_arr)),
        n_stations=int(non_empty_bins),
        method="explicit_buccolingual_stations" if explicit_bl else "pca_stations",
    )
    return profile, t_hat, b_hat, bbox_uv


def _suggest_graft_vials(volume_cc: float) -> Tuple[Optional[float], Tuple[float, ...], Tuple[str, ...]]:
    """Select standard graft vial size (0.25 / 0.5 / 1.0 / 2.0 cc) or minimal multi-vial combo."""
    if not math.isfinite(volume_cc) or volume_cc <= 0.0:
        return None, (), ("NO_SINUS_CAVITY_INTERSECTION",)
    for vial in STANDARD_GRAFT_VIAL_SIZES_CC:
        if volume_cc <= vial + 1e-12:
            return float(vial), (float(vial),), ()
    # Volume exceeds the largest single standard vial (2.0 cc): greedy minimal cover.
    rem = volume_cc
    combo: List[float] = []
    largest = STANDARD_GRAFT_VIAL_SIZES_CC[-1]
    while rem > largest + 1e-12:
        combo.append(float(largest))
        rem -= largest
    for vial in STANDARD_GRAFT_VIAL_SIZES_CC:
        if rem <= vial + 1e-12:
            combo.append(float(vial))
            break
    return None, tuple(combo), ("EXCEEDS_SINGLE_STANDARD_VIAL",)


def _dome_envelope_bbox_kji(
    floor_center_lps: np.ndarray,
    axis_unit: np.ndarray,
    height_mm: float,
    radius_mm: float,
    aff: np.ndarray,
    shape_kji: Tuple[int, int, int],
) -> Optional[Tuple[int, int, int, int, int, int]]:
    """Compute tight voxel index ROI ``(k0, k1, j0, j1, i0, i1)`` enclosing the dome."""
    lo_lps = np.empty(3, dtype=np.float64)
    hi_lps = np.empty(3, dtype=np.float64)
    for d in range(3):
        ad = float(axis_unit[d])
        rad_proj = radius_mm * math.sqrt(max(0.0, 1.0 - ad * ad))
        w_end = height_mm * ad
        lo_lps[d] = float(floor_center_lps[d]) + min(0.0, w_end) - rad_proj
        hi_lps[d] = float(floor_center_lps[d]) + max(0.0, w_end) + rad_proj

    # Transform all 8 LPS AABB corners to voxel indices [i, j, k].
    corners = np.array(
        [
            [x, y, z, 1.0]
            for x in (lo_lps[0], hi_lps[0])
            for y in (lo_lps[1], hi_lps[1])
            for z in (lo_lps[2], hi_lps[2])
        ],
        dtype=np.float64,
    )
    inv_aff = np.linalg.inv(aff)
    ijk = (inv_aff @ corners.T).T[:, :3]
    nk, nj, ni = shape_kji
    i0 = max(0, int(math.floor(float(np.min(ijk[:, 0])))) - 1)
    i1 = min(ni, int(math.ceil(float(np.max(ijk[:, 0])))) + 2)
    j0 = max(0, int(math.floor(float(np.min(ijk[:, 1])))) - 1)
    j1 = min(nj, int(math.ceil(float(np.max(ijk[:, 1])))) + 2)
    k0 = max(0, int(math.floor(float(np.min(ijk[:, 2])))) - 1)
    k1 = min(nk, int(math.ceil(float(np.max(ijk[:, 2])))) + 2)
    if k1 <= k0 or j1 <= j0 or i1 <= i0:
        return None
    return (k0, k1, j0, j1, i0, i1)


def _dome_exceeds_fov(
    floor_base_lps: np.ndarray,
    apex_lps: np.ndarray,
    axis_unit: np.ndarray,
    height_mm: float,
    radius_mm: float,
    dome_profile: str,
    aff: np.ndarray,
    shape_kji: Tuple[int, int, int],
) -> bool:
    """Exact support-function check verifying whether any dome point leaves outer voxel faces."""
    inv_aff = np.linalg.inv(aff)
    inv_lin = inv_aff[:3, :3]
    c_ijk = inv_lin @ floor_base_lps + inv_aff[:3, 3]
    shape_ijk = (shape_kji[2], shape_kji[1], shape_kji[0])
    coord_scale = max(
        1.0,
        float(np.max(np.abs(floor_base_lps))),
        float(np.max(np.abs(apex_lps))),
    )
    fov_tol = max(1e-6, 1e-11 * coord_scale)

    for a in range(3):
        r = inv_lin[a, :]
        r_u = float(np.dot(r, axis_unit))
        r_perp_vec = r - r_u * axis_unit
        r_p = math.hypot(float(r_perp_vec[0]), float(r_perp_vec[1]), float(r_perp_vec[2]))
        if dome_profile == "cylinder":
            d_min = min(0.0, height_mm * r_u) - radius_mm * r_p
            d_max = max(0.0, height_mm * r_u) + radius_mm * r_p
        elif dome_profile == "ellipsoid":
            diag = math.hypot(height_mm * r_u, radius_mm * r_p)
            d_max = diag if r_u >= 0.0 else radius_mm * r_p
            d_min = -diag if r_u <= 0.0 else -radius_mm * r_p
        else:  # paraboloid: 0 <= w <= H * (1 - t^2), t = ||v|| / R in [0, 1]
            max_cands = [radius_mm * r_p, height_mm * r_u]
            if r_u < 0.0:
                t_star = min(1.0, max(0.0, (radius_mm * r_p) / (-2.0 * height_mm * r_u)))
                max_cands.append(height_mm * r_u * (1.0 - t_star * t_star) + radius_mm * r_p * t_star)
            d_max = max(max_cands)

            min_cands = [-radius_mm * r_p, height_mm * r_u]
            if r_u > 0.0:
                t_star = min(1.0, max(0.0, (radius_mm * r_p) / (2.0 * height_mm * r_u)))
                min_cands.append(height_mm * r_u * (1.0 - t_star * t_star) - radius_mm * r_p * t_star)
            d_min = min(min_cands)

        lo = float(c_ijk[a]) + d_min
        hi = float(c_ijk[a]) + d_max
        if lo < -0.5 - fov_tol or hi > (float(shape_ijk[a]) - 0.5) + fov_tol:
            return True
    return False


# =============================================================================
# Public frozen dataclasses
# =============================================================================


@dataclass(frozen=True)
class FrozenReductionPlane:
    """Frozen cut-plane definition ready to feed a Bone Reduction Surgical Guide."""

    plane_id: str
    origin_lps_mm: Tuple[float, float, float]
    normal_occlusal_lps: Tuple[float, float, float]
    normal_apical_lps: Tuple[float, float, float]
    tangent_u_lps: Tuple[float, float, float]
    tangent_v_lps: Tuple[float, float, float]
    target_prosthetic_space_mm: float
    max_resection_depth_mm: float
    resected_volume_mm3: float
    resected_volume_cc: float
    plateau_bbox_uv_mm: Optional[Tuple[float, float, float, float]]
    frame: str = _FRAME_LPS
    preset_source: str = PRESET_SOURCE_GUIDELINE
    draft_ai: bool = True
    clinician_approval_required: bool = True

    def to_guide_dict(self) -> Dict[str, Any]:
        """Return a pure JSON-serializable dict for surgical guide CAD."""
        return {
            "plane_id": self.plane_id,
            "origin_lps_mm": list(self.origin_lps_mm),
            "normal_occlusal_lps": list(self.normal_occlusal_lps),
            "normal_apical_lps": list(self.normal_apical_lps),
            "tangent_u_lps": list(self.tangent_u_lps),
            "tangent_v_lps": list(self.tangent_v_lps),
            "target_prosthetic_space_mm": float(self.target_prosthetic_space_mm),
            "max_resection_depth_mm": float(self.max_resection_depth_mm),
            "resected_volume_mm3": float(self.resected_volume_mm3),
            "resected_volume_cc": float(self.resected_volume_cc),
            "plateau_bbox_uv_mm": list(self.plateau_bbox_uv_mm) if self.plateau_bbox_uv_mm is not None else None,
            "frame": self.frame,
            "preset_source": self.preset_source,
            "draft_ai": self.draft_ai,
            "clinician_approval_required": self.clinician_approval_required,
        }

    def to_alveoloplasty_plane_spec(
        self,
        occlusal_normal_lps: Optional[Tuple[float, float, float]] = None,
    ) -> AlveoloplastyPlaneSpec:
        """Convert to ``ivn.bone_reduction_qc.AlveoloplastyPlaneSpec`` (same normal convention)."""
        occ = self.normal_occlusal_lps if occlusal_normal_lps is None else occlusal_normal_lps
        return AlveoloplastyPlaneSpec(
            plane_id=self.plane_id,
            origin_lps=self.origin_lps_mm,
            coronal_normal_lps=self.normal_occlusal_lps,
            occlusal_normal_lps=occ,
        )


@dataclass(frozen=True)
class PlateauWidthProfile:
    """Post-reduction crestal plateau buccolingual width summary (mm)."""

    min_mm: float
    median_mm: float
    max_mm: float
    n_stations: int
    method: str


@dataclass(frozen=True)
class BoneReductionSimResult:
    """Result of non-destructive alveolar bone reduction plane simulation in ``CBCT_LPS``."""

    reduced_bone_mask: np.ndarray
    original_voxel_count: int
    reduced_voxel_count: int
    resected_voxel_count: int
    original_bone_volume_mm3: float
    reduced_bone_volume_mm3: float
    resected_bone_volume_mm3: float
    resected_bone_volume_cc: float
    max_resection_depth_mm: float
    mean_resection_depth_mm: float
    plateau_width_profile: Optional[PlateauWidthProfile]
    min_height_to_hazard_mm: Optional[float]
    min_euclidean_hazard_distance_mm: Optional[float]
    target_prosthetic_space_mm: float
    min_residual_bone_height_threshold_mm: float
    min_hazard_clearance_threshold_mm: float
    frozen_cut_plane: FrozenReductionPlane
    status: str
    passed: bool
    flags: Tuple[str, ...]
    note_vi: str
    frame: str = _FRAME_LPS
    evidence_tier: str = _EVIDENCE_TIER_ESTIMATED
    preset_source: str = PRESET_SOURCE_GUIDELINE
    draft_ai: bool = True
    clinician_approval_required: bool = True
    phi_free: bool = True
    not_a_biological_prediction: bool = True

    def to_summary_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable summary dictionary (excluding the 3D mask array)."""
        return {
            "original_voxel_count": int(self.original_voxel_count),
            "reduced_voxel_count": int(self.reduced_voxel_count),
            "resected_voxel_count": int(self.resected_voxel_count),
            "original_bone_volume_mm3": float(self.original_bone_volume_mm3),
            "reduced_bone_volume_mm3": float(self.reduced_bone_volume_mm3),
            "resected_bone_volume_mm3": float(self.resected_bone_volume_mm3),
            "resected_bone_volume_cc": float(self.resected_bone_volume_cc),
            "max_resection_depth_mm": float(self.max_resection_depth_mm),
            "mean_resection_depth_mm": float(self.mean_resection_depth_mm),
            "plateau_width_mm": (
                {
                    "min_mm": float(self.plateau_width_profile.min_mm),
                    "median_mm": float(self.plateau_width_profile.median_mm),
                    "max_mm": float(self.plateau_width_profile.max_mm),
                    "n_stations": int(self.plateau_width_profile.n_stations),
                    "method": self.plateau_width_profile.method,
                }
                if self.plateau_width_profile is not None
                else None
            ),
            "min_height_to_hazard_mm": (
                float(self.min_height_to_hazard_mm) if self.min_height_to_hazard_mm is not None else None
            ),
            "target_prosthetic_space_mm": float(self.target_prosthetic_space_mm),
            "frozen_cut_plane": self.frozen_cut_plane.to_guide_dict(),
            "status": self.status,
            "passed": bool(self.passed),
            "flags": list(self.flags),
            "note_vi": self.note_vi,
            "frame": self.frame,
            "evidence_tier": self.evidence_tier,
            "preset_source": self.preset_source,
            "draft_ai": self.draft_ai,
            "clinician_approval_required": self.clinician_approval_required,
            "phi_free": self.phi_free,
            "not_a_biological_prediction": self.not_a_biological_prediction,
        }


@dataclass(frozen=True)
class SocketJumpingGapResult:
    """Result of immediate-implant extraction-socket jumping-gap volume estimation."""

    jumping_gap_mask: np.ndarray
    socket_voxel_count: int
    implant_overlap_voxel_count: int
    jumping_gap_voxel_count: int
    socket_volume_mm3: float
    socket_volume_cc: float
    implant_in_socket_volume_mm3: float
    implant_analytic_volume_mm3: float
    jumping_gap_volume_mm3: float
    jumping_gap_volume_cc: float
    buccal_gap_1mm_mm: Optional[float]
    buccal_gap_3mm_mm: Optional[float]
    buccal_gap_by_depth_mm: Tuple[Tuple[float, Optional[float]], ...]
    max_buccal_gap_mm: Optional[float]
    buccal_dir_lps: Tuple[float, float, float]
    buccal_dir_source: str
    graft_threshold_mm: float
    graft_recommendation: str
    flags: Tuple[str, ...]
    recommendation_vi: str
    frame: str = _FRAME_LPS
    evidence_tier: str = _EVIDENCE_TIER_ESTIMATED
    preset_source: str = PRESET_SOURCE_GUIDELINE
    draft_ai: bool = True
    clinician_approval_required: bool = True
    phi_free: bool = True
    not_a_biological_prediction: bool = True

    def to_summary_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable summary dictionary (excluding the 3D mask array)."""
        return {
            "socket_voxel_count": int(self.socket_voxel_count),
            "implant_overlap_voxel_count": int(self.implant_overlap_voxel_count),
            "jumping_gap_voxel_count": int(self.jumping_gap_voxel_count),
            "socket_volume_mm3": float(self.socket_volume_mm3),
            "socket_volume_cc": float(self.socket_volume_cc),
            "implant_in_socket_volume_mm3": float(self.implant_in_socket_volume_mm3),
            "implant_analytic_volume_mm3": float(self.implant_analytic_volume_mm3),
            "jumping_gap_volume_mm3": float(self.jumping_gap_volume_mm3),
            "jumping_gap_volume_cc": float(self.jumping_gap_volume_cc),
            "buccal_gap_1mm_mm": float(self.buccal_gap_1mm_mm) if self.buccal_gap_1mm_mm is not None else None,
            "buccal_gap_3mm_mm": float(self.buccal_gap_3mm_mm) if self.buccal_gap_3mm_mm is not None else None,
            "buccal_gap_by_depth_mm": [
                [float(d), float(w) if w is not None else None] for d, w in self.buccal_gap_by_depth_mm
            ],
            "max_buccal_gap_mm": float(self.max_buccal_gap_mm) if self.max_buccal_gap_mm is not None else None,
            "buccal_dir_lps": list(self.buccal_dir_lps),
            "buccal_dir_source": self.buccal_dir_source,
            "graft_threshold_mm": float(self.graft_threshold_mm),
            "graft_recommendation": self.graft_recommendation,
            "flags": list(self.flags),
            "recommendation_vi": self.recommendation_vi,
            "frame": self.frame,
            "evidence_tier": self.evidence_tier,
            "preset_source": self.preset_source,
            "draft_ai": self.draft_ai,
            "clinician_approval_required": self.clinician_approval_required,
            "phi_free": self.phi_free,
            "not_a_biological_prediction": self.not_a_biological_prediction,
        }


@dataclass(frozen=True)
class SinusGraftDomeResult:
    """Result of sinus-lift Schneiderian-membrane dome graft volume estimation."""

    graft_mask: CroppedMask
    graft_voxel_count: int
    dome_unclipped_voxel_count: int
    graft_volume_mm3: float
    graft_volume_cc: float
    analytic_unclipped_dome_volume_mm3: float
    analytic_unclipped_dome_volume_cc: float
    cavity_fill_ratio: float
    dome_clipped_by_cavity: bool
    elevation_height_mm: float
    tenting_radius_mm: float
    dome_profile: str
    apex_lps: Tuple[float, float, float]
    floor_base_center_lps: Tuple[float, float, float]
    axis_lps: Tuple[float, float, float]
    suggested_vial_cc: Optional[float]
    suggested_vial_combo_cc: Tuple[float, ...]
    perforation_risk: bool
    perforation_risk_threshold_mm: float
    status: str
    flags: Tuple[str, ...]
    note_vi: str
    frame: str = _FRAME_LPS
    evidence_tier: str = _EVIDENCE_TIER_ESTIMATED
    preset_source: str = PRESET_SOURCE_GUIDELINE
    draft_ai: bool = True
    clinician_approval_required: bool = True
    phi_free: bool = True
    not_a_biological_prediction: bool = True

    def to_summary_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable summary dictionary (excluding the cropped mask)."""
        return {
            "graft_voxel_count": int(self.graft_voxel_count),
            "dome_unclipped_voxel_count": int(self.dome_unclipped_voxel_count),
            "graft_volume_mm3": float(self.graft_volume_mm3),
            "graft_volume_cc": float(self.graft_volume_cc),
            "analytic_unclipped_dome_volume_mm3": float(self.analytic_unclipped_dome_volume_mm3),
            "analytic_unclipped_dome_volume_cc": float(self.analytic_unclipped_dome_volume_cc),
            "cavity_fill_ratio": float(self.cavity_fill_ratio),
            "dome_clipped_by_cavity": bool(self.dome_clipped_by_cavity),
            "elevation_height_mm": float(self.elevation_height_mm),
            "tenting_radius_mm": float(self.tenting_radius_mm),
            "dome_profile": self.dome_profile,
            "apex_lps": list(self.apex_lps),
            "floor_base_center_lps": list(self.floor_base_center_lps),
            "axis_lps": list(self.axis_lps),
            "suggested_vial_cc": float(self.suggested_vial_cc) if self.suggested_vial_cc is not None else None,
            "suggested_vial_combo_cc": [float(v) for v in self.suggested_vial_combo_cc],
            "perforation_risk": bool(self.perforation_risk),
            "perforation_risk_threshold_mm": float(self.perforation_risk_threshold_mm),
            "status": self.status,
            "flags": list(self.flags),
            "note_vi": self.note_vi,
            "frame": self.frame,
            "evidence_tier": self.evidence_tier,
            "preset_source": self.preset_source,
            "draft_ai": self.draft_ai,
            "clinician_approval_required": self.clinician_approval_required,
            "phi_free": self.phi_free,
            "not_a_biological_prediction": self.not_a_biological_prediction,
        }


# =============================================================================
# Public functions
# =============================================================================


def simulate_bone_reduction_plane(
    bone_mask: np.ndarray,
    affine_lps: np.ndarray,
    plane_origin_lps_mm: Sequence[float],
    plane_normal_occlusal_lps: Sequence[float],
    hazard_points_lps: Optional[Sequence[Sequence[float]]] = None,
    target_prosthetic_space_mm: float = DEFAULT_PROSTHETIC_SPACE_MM,
    *,
    buccolingual_dir_lps: Optional[Sequence[float]] = None,
    min_residual_bone_height_mm: float = DEFAULT_MIN_RESIDUAL_BONE_HEIGHT_MM,
    min_hazard_clearance_mm: float = DEFAULT_MIN_HAZARD_CLEARANCE_MM,
    guide_plane_id: str = "BONE-REDUCTION-PLANE-1",
) -> BoneReductionSimResult:
    """Simulate a non-destructive alveolar bone reduction plane in ``CBCT_LPS`` (mm).

    Voxels whose centers lie strictly on the occlusal/resected side of the plane
    (``(p - p0) . n_occlusal > plane_tol``) are removed in a freshly allocated output
    mask. Input ``bone_mask`` and all input arrays are NEVER mutated.

    Fail-closed rules:
    - If ``hazard_points_lps`` is supplied and ``min_height_to_hazard_mm < 2.0 mm``
      (configurable ``min_hazard_clearance_mm``), flags both ``HAZARD_BREACH`` and
      ``INSUFFICIENT_RESIDUAL_BONE`` with ``status="FAIL"``.
    - If ``min_height_to_hazard_mm < 8.0 mm`` (configurable ``min_residual_bone_height_mm``),
      flags ``INSUFFICIENT_RESIDUAL_BONE`` with ``status="FAIL"``.
    - If ``hazard_points_lps`` is omitted, sets ``min_height_to_hazard_mm=None`` and
      ``status="UNKNOWN"`` (``HAZARD_POINTS_NOT_PROVIDED``) instead of assuming safe.
    """
    mask, aff, spacing, voxel_vol_mm3 = _validate_mask_and_affine(bone_mask, affine_lps, "bone_mask")
    origin = _coerce_vec3(plane_origin_lps_mm, "plane_origin_lps_mm")
    n_occ = _normalize_dir3(plane_normal_occlusal_lps, "plane_normal_occlusal_lps")
    bl_dir = _normalize_dir3(buccolingual_dir_lps, "buccolingual_dir_lps") if buccolingual_dir_lps is not None else None
    hazards = _validate_hazard_points(hazard_points_lps) if hazard_points_lps is not None else None

    target_space = _coerce_finite_float(
        target_prosthetic_space_mm, "target_prosthetic_space_mm", allow_zero=False, max_abs=100.0
    )
    min_rbh_thr = _coerce_finite_float(
        min_residual_bone_height_mm, "min_residual_bone_height_mm", allow_zero=False, max_abs=100.0
    )
    min_haz_thr = _coerce_finite_float(
        min_hazard_clearance_mm, "min_hazard_clearance_mm", allow_zero=True, max_abs=100.0
    )
    clean_plane_id = _validate_id(guide_plane_id, "guide_plane_id")

    kk, jj, ii, pts = _foreground_coords_lps(mask, aff)
    orig_count = int(pts.shape[0])
    c_bone = _two_pass_mean(pts)
    p_anchor = _project_plane_anchor(origin, c_bone, n_occ)
    signed = (pts - p_anchor[None, :]) @ n_occ

    # Scale-aware plane tolerance ensures exact SE(3) classification invariance under 1000 mm transforms.
    coord_scale = max(1.0, float(np.max(np.linalg.norm(pts - c_bone[None, :], axis=1))))
    plane_tol = max(_PLANE_EPS_MM, 1e-12 * coord_scale)

    resected_sel = signed > plane_tol
    kept_sel = ~resected_sel

    reduced_mask = np.zeros(mask.shape, dtype=bool)
    if bool(kept_sel.any()):
        reduced_mask[kk[kept_sel], jj[kept_sel], ii[kept_sel]] = True

    resected_count = int(np.count_nonzero(resected_sel))
    reduced_count = orig_count - resected_count

    orig_vol_mm3 = orig_count * voxel_vol_mm3
    reduced_vol_mm3 = reduced_count * voxel_vol_mm3
    resected_vol_mm3 = resected_count * voxel_vol_mm3
    resected_vol_cc = resected_vol_mm3 / _MM3_PER_CC

    if resected_count > 0:
        resected_heights = signed[resected_sel]
        max_depth_mm = max(0.0, float(np.max(resected_heights)))
        mean_depth_mm = max(0.0, float(np.mean(resected_heights)))
    else:
        max_depth_mm = 0.0
        mean_depth_mm = 0.0

    # Extract crestal plateau layer immediately beneath the cut plane (SE(3)-invariant extent).
    cols = aff[:3, :3]
    h_n = _voxel_extent_along(cols, n_occ)
    plateau_sel = kept_sel & (signed >= -h_n + 1e-6 * h_n)
    plateau_pts = pts[plateau_sel]

    plateau_profile, t_hat, b_hat, bbox_uv = _compute_plateau_width_profile(
        plateau_pts, p_anchor, n_occ, cols, spacing, bl_dir
    )

    # Evaluate residual height to vital hazard points along -n_occ (positive = apical to cut plane).
    min_height_to_hazard: Optional[float] = None
    min_euclid_to_plateau: Optional[float] = None
    if hazards is not None:
        h_signed = -((hazards - p_anchor[None, :]) @ n_occ)
        min_height_to_hazard = float(np.min(h_signed))
        if plateau_pts.shape[0] > 0:
            # Exact Euclidean distance from hazard points to plateau voxels (cKDTree prevents O(M*N) DoS).
            if hazards.shape[0] * plateau_pts.shape[0] <= 50_000:
                best_d2 = math.inf
                for h_idx in range(hazards.shape[0]):
                    diff = plateau_pts - hazards[h_idx][None, :]
                    d2 = float(np.min(np.einsum("ij,ij->i", diff, diff)))
                    if d2 < best_d2:
                        best_d2 = d2
                min_euclid_to_plateau = math.sqrt(best_d2) if math.isfinite(best_d2) else None
            else:
                tree = cKDTree(plateau_pts)
                dists, _ = tree.query(hazards, k=1)
                min_d = float(np.min(dists))
                min_euclid_to_plateau = min_d if math.isfinite(min_d) else None

    flags: List[str] = []
    has_failure = False
    has_unknown = False

    if reduced_count == 0:
        flags.append("NO_REDUCED_BONE_REMAINING")
        has_failure = True
    elif plateau_pts.shape[0] == 0:
        flags.append("NO_REDUCTION_PLANE_INTERSECTION")
        has_unknown = True

    if resected_count == 0:
        flags.append("NO_BONE_RESECTED")

    if min_height_to_hazard is None:
        flags.append("HAZARD_POINTS_NOT_PROVIDED")
        has_unknown = True
    else:
        tol_haz = _BOUNDARY_TOL_MM * max(1.0, abs(min_haz_thr))
        tol_rbh = _BOUNDARY_TOL_MM * max(1.0, abs(min_rbh_thr))
        if min_height_to_hazard < min_haz_thr - tol_haz:
            flags.append("HAZARD_BREACH")
            has_failure = True
        if min_height_to_hazard < min_rbh_thr - tol_rbh:
            flags.append("INSUFFICIENT_RESIDUAL_BONE")
            has_failure = True

    if has_failure:
        status = "FAIL"
        passed = False
    elif has_unknown:
        status = "UNKNOWN"
        passed = False
    else:
        status = "PASS"
        passed = True

    frozen_plane = FrozenReductionPlane(
        plane_id=clean_plane_id,
        origin_lps_mm=_unit_vec_to_tuple(p_anchor),
        normal_occlusal_lps=_unit_vec_to_tuple(n_occ),
        normal_apical_lps=_unit_vec_to_tuple(-n_occ),
        tangent_u_lps=_unit_vec_to_tuple(t_hat),
        tangent_v_lps=_unit_vec_to_tuple(b_hat),
        target_prosthetic_space_mm=target_space,
        max_resection_depth_mm=max_depth_mm,
        resected_volume_mm3=resected_vol_mm3,
        resected_volume_cc=resected_vol_cc,
        plateau_bbox_uv_mm=bbox_uv,
    )

    if status == "PASS":
        note_vi = (
            f"ESTIMATED · Đã mô phỏng mặt cắt hạ xương ({resected_vol_cc:.2f} cc, "
            f"chiều cao còn lại tới mốc nguy hiểm {min_height_to_hazard:.2f} mm >= {min_rbh_thr:.1f} mm). "
            f"Khoảng phục hình mục tiêu {target_space:.1f} mm cần kiểm tra đối khớp. Cần bác sĩ xác nhận."
        )
    elif status == "FAIL":
        note_vi = (
            f"ESTIMATED · CẢNH BÁO KHÔNG ĐẠT ({', '.join(flags)}) — thể tích cắt dự kiến {resected_vol_cc:.2f} cc"
            + (
                f", chiều cao còn lại {min_height_to_hazard:.2f} mm."
                if min_height_to_hazard is not None
                else "."
            )
            + " Cần bác sĩ điều chỉnh mặt cắt."
        )
    else:
        note_vi = (
            f"ESTIMATED · CHƯA XÁC MINH ({', '.join(flags)}) — thể tích cắt dự kiến {resected_vol_cc:.2f} cc. "
            "Cần bổ sung mốc giải phẫu nguy hiểm và bác sĩ xác nhận."
        )

    return BoneReductionSimResult(
        reduced_bone_mask=reduced_mask,
        original_voxel_count=orig_count,
        reduced_voxel_count=reduced_count,
        resected_voxel_count=resected_count,
        original_bone_volume_mm3=orig_vol_mm3,
        reduced_bone_volume_mm3=reduced_vol_mm3,
        resected_bone_volume_mm3=resected_vol_mm3,
        resected_bone_volume_cc=resected_vol_cc,
        max_resection_depth_mm=max_depth_mm,
        mean_resection_depth_mm=mean_depth_mm,
        plateau_width_profile=plateau_profile,
        min_height_to_hazard_mm=min_height_to_hazard,
        min_euclidean_hazard_distance_mm=min_euclid_to_plateau,
        target_prosthetic_space_mm=target_space,
        min_residual_bone_height_threshold_mm=min_rbh_thr,
        min_hazard_clearance_threshold_mm=min_haz_thr,
        frozen_cut_plane=frozen_plane,
        status=status,
        passed=passed,
        flags=tuple(flags),
        note_vi=note_vi,
    )


def estimate_socket_jumping_gap_volume(
    socket_mask: np.ndarray,
    affine_lps: np.ndarray,
    platform_lps: Sequence[float],
    axis_lps: Sequence[float],
    diameter_mm: float,
    apex_diameter_mm: float,
    length_mm: float,
    *,
    buccal_dir_lps: Optional[Sequence[float]] = None,
    crest_origin_lps: Optional[Sequence[float]] = None,
    graft_threshold_mm: float = DEFAULT_JUMPING_GAP_GRAFT_THRESHOLD_MM,
    subcrestal_depths_mm: Tuple[float, float] = DEFAULT_SUBCRESTAL_DEPTHS_MM,
) -> SocketJumpingGapResult:
    """Compute immediate-implant jumping-gap void volume and buccal gap widths (mm).

    ``axis_lps`` points apically from ``platform_lps`` toward the implant apex (matching
    ``ivn.geom.geometry.Implant.axis``). The implant solid is modeled as a conical frustum
    with radius tapering linearly from ``diameter_mm / 2`` at ``w = 0`` to
    ``apex_diameter_mm / 2`` at ``w = length_mm``.

    Input ``socket_mask`` is never mutated. Flags ``GRAFT_RECOMMENDED`` in Vietnamese when
    the measured buccal jumping-gap width at the subcrestal sampling depths is
    ``>= graft_threshold_mm`` (default ``2.0 mm``).
    """
    mask, aff, spacing, voxel_vol_mm3 = _validate_mask_and_affine(socket_mask, affine_lps, "socket_mask")
    plat = _coerce_vec3(platform_lps, "platform_lps")
    axis_u = _normalize_dir3(axis_lps, "axis_lps")
    diam = _coerce_finite_float(diameter_mm, "diameter_mm", allow_zero=False, max_abs=50.0)
    apex_diam = _coerce_finite_float(apex_diameter_mm, "apex_diameter_mm", allow_zero=False, max_abs=50.0)
    length = _coerce_finite_float(length_mm, "length_mm", allow_zero=False, max_abs=_MAX_IMPLANT_DIM_MM)
    graft_thr = _coerce_finite_float(graft_threshold_mm, "graft_threshold_mm", allow_zero=True, max_abs=20.0)
    crest_pt = _coerce_vec3(crest_origin_lps, "crest_origin_lps") if crest_origin_lps is not None else plat
    explicit_buccal = _normalize_dir3(buccal_dir_lps, "buccal_dir_lps") if buccal_dir_lps is not None else None

    if not isinstance(subcrestal_depths_mm, (tuple, list)) or len(subcrestal_depths_mm) == 0:
        raise BoneGraftReductionError("subcrestal_depths_mm: expected non-empty sequence of positive depths")
    depths = tuple(
        _coerce_finite_float(d, f"subcrestal_depths_mm[{idx}]", allow_zero=False, max_abs=_MAX_IMPLANT_DIM_MM)
        for idx, d in enumerate(subcrestal_depths_mm)
    )

    r_top = 0.5 * diam
    r_apex = 0.5 * apex_diam
    implant_analytic_mm3 = (math.pi * length / 3.0) * (r_top * r_top + r_top * r_apex + r_apex * r_apex)

    kk, jj, ii, pts = _foreground_coords_lps(mask, aff)
    socket_count = int(pts.shape[0])
    rel = pts - plat[None, :]
    w = rel @ axis_u
    perp = rel - w[:, None] * axis_u[None, :]
    r_sq = np.einsum("ij,ij->i", perp, perp)

    in_axial = (w >= -_BOUNDARY_TOL_MM) & (w <= length + _BOUNDARY_TOL_MM)
    frac = np.clip(w / length, 0.0, 1.0)
    r_imp = r_top + frac * (r_apex - r_top)
    inside_implant = in_axial & (r_sq <= (r_imp + _BOUNDARY_TOL_MM) ** 2)
    outside_implant = ~inside_implant

    gap_mask = np.zeros(mask.shape, dtype=bool)
    if bool(outside_implant.any()):
        gap_mask[kk[outside_implant], jj[outside_implant], ii[outside_implant]] = True

    overlap_count = int(np.count_nonzero(inside_implant))
    gap_count = socket_count - overlap_count

    socket_vol_mm3 = socket_count * voxel_vol_mm3
    overlap_vol_mm3 = overlap_count * voxel_vol_mm3
    gap_vol_mm3 = gap_count * voxel_vol_mm3
    socket_vol_cc = socket_vol_mm3 / _MM3_PER_CC
    gap_vol_cc = gap_vol_mm3 / _MM3_PER_CC

    # Determine SE(3)-invariant buccal unit vector perpendicular to axis_u.
    if explicit_buccal is not None:
        b_hat, _ = _orthonormal_plane_basis_from_dir(axis_u, explicit_buccal)
        buccal_source = "explicit"
    else:
        b_hat = None
        buccal_source = "inferred_symmetric_fallback"
        if gap_count > 0:
            perp_out = perp[outside_implant]
            gap_offset = _two_pass_mean(perp_out)
            off_norm = math.hypot(float(gap_offset[0]), float(gap_offset[1]), float(gap_offset[2]))
            sock_scale = max(1.0, float(np.sqrt(np.max(r_sq))))
            if off_norm > 1e-3 * sock_scale:
                b_hat = gap_offset / off_norm
                buccal_source = "inferred_max_gap_centroid"
            else:
                # Centered non-circular sockets (ellipse, square, etc.): follow max radial gap
                # so the inferred axis stays strictly SE(3)-equivariant and conservative.
                r_sq_out = r_sq[outside_implant]
                idx_max = int(np.argmax(r_sq_out))
                r_max_vec = perp_out[idx_max]
                r_max_norm = math.hypot(float(r_max_vec[0]), float(r_max_vec[1]), float(r_max_vec[2]))
                if r_max_norm > _MIN_DIR_NORM:
                    b_hat = r_max_vec / r_max_norm
                    buccal_source = "inferred_max_gap_radial"
        if b_hat is None:
            # LPS anterior (-Y) fallback when axis is symmetric and caller omitted buccal_dir_lps.
            fallback_hint = np.array([0.0, -1.0, 0.0], dtype=np.float64)
            if abs(float(np.dot(fallback_hint, axis_u))) > 0.9:
                fallback_hint = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            b_hat, _ = _orthonormal_plane_basis_from_dir(axis_u, fallback_hint)

    t_hat = np.cross(axis_u, b_hat)
    t_hat = t_hat / math.hypot(float(t_hat[0]), float(t_hat[1]), float(t_hat[2]))

    cols = aff[:3, :3]
    h_a = _voxel_extent_along(cols, axis_u)
    h_b = _voxel_extent_along(cols, b_hat)
    h_t = _voxel_extent_along(cols, t_hat)
    half_slab = 0.5 * h_a + _BOUNDARY_TOL_MM
    half_corridor = 0.5 * max(h_t, max(spacing)) + _BOUNDARY_TOL_MM

    w_crest = float(np.dot(crest_pt - plat, axis_u))
    u_b = perp @ b_hat
    u_t = perp @ t_hat

    by_depth: List[Tuple[float, Optional[float]]] = []
    any_depth_outside_implant = False
    for depth in depths:
        w_d = w_crest + depth
        in_slice = np.abs(w - w_d) <= half_slab
        if not bool(in_slice.any()):
            by_depth.append((depth, None))
            continue
        in_implant_span = -_BOUNDARY_TOL_MM <= w_d <= length + _BOUNDARY_TOL_MM
        if not in_implant_span:
            any_depth_outside_implant = True
        r_imp_d = (r_top + (w_d / length) * (r_apex - r_top)) if in_implant_span else 0.0
        in_buccal_corr = in_slice & (np.abs(u_t) <= half_corridor) & (u_b >= 0.0)
        if not bool(in_buccal_corr.any()):
            by_depth.append((depth, 0.0))
            continue
        buccal_wall = float(np.max(u_b[in_buccal_corr])) + 0.5 * h_b
        by_depth.append((depth, max(0.0, buccal_wall - r_imp_d)))

    depth_map = dict(by_depth)
    gap_1mm = depth_map.get(1.0)
    gap_3mm = depth_map.get(3.0)
    measured = [w_val for _, w_val in by_depth if w_val is not None]
    max_gap = max(measured) if measured else None

    flags: List[str] = []
    if overlap_count == 0:
        flags.append("NO_IMPLANT_SOCKET_OVERLAP")
    if any_depth_outside_implant:
        flags.append("DEPTH_OUTSIDE_IMPLANT_LENGTH")

    depth_labels = ", ".join(f"{d:g} mm" for d in depths)
    extra_warn_vi = ""
    if any_depth_outside_implant:
        extra_warn_vi += " Lưu ý: có mức sâu nằm ngoài chiều dài thân implant (đo từ trục)."

    tol_g = _BOUNDARY_TOL_MM * max(1.0, abs(graft_thr))
    if overlap_count == 0:
        graft_rec = "UNKNOWN"
        if max_gap is None:
            flags.append("SUBCRESTAL_SLICE_EMPTY")
        rec_vi = (
            "ESTIMATED · CẢNH BÁO implant không giao với mặt nạ ổ nhổ (NO_IMPLANT_SOCKET_OVERLAP) — "
            f"không thể kết luận khe hở nhảy. Thể tích ổ nhổ ước lượng {gap_vol_cc:.2f} cc ({gap_vol_mm3:.1f} mm3)."
            + extra_warn_vi
            + " Cần bác sĩ kiểm tra vị trí implant."
        )
    elif max_gap is None:
        graft_rec = "UNKNOWN"
        flags.append("SUBCRESTAL_SLICE_EMPTY")
        rec_vi = (
            f"ESTIMATED · Chưa đủ dữ liệu mặt nạ ổ nhổ tại độ sâu {depth_labels} dưới mào để đánh giá khe hở ngoài. "
            f"Thể tích khoảng rỗng ước lượng {gap_vol_cc:.2f} cc ({gap_vol_mm3:.1f} mm3)."
            + extra_warn_vi
            + " Cần bác sĩ xác nhận."
        )
    elif max_gap >= graft_thr - tol_g:
        graft_rec = "GRAFT_RECOMMENDED"
        flags.append("GRAFT_RECOMMENDED")
        rec_vi = (
            f"ESTIMATED · GRAFT_RECOMMENDED — Khe hở ngoài (jumping gap) tối đa {max_gap:.2f} mm "
            f">= ngưỡng {graft_thr:.1f} mm: khuyến nghị ghép xương ổ nhổ "
            f"(thể tích ~{gap_vol_cc:.2f} cc / {gap_vol_mm3:.1f} mm3)."
            + extra_warn_vi
            + " Cần bác sĩ xác nhận."
        )
    else:
        graft_rec = "BELOW_GRAFT_THRESHOLD"
        rec_vi = (
            f"ESTIMATED · Khe hở ngoài tối đa {max_gap:.2f} mm < ngưỡng {graft_thr:.1f} mm "
            f"(thể tích khoảng rỗng ~{gap_vol_cc:.2f} cc / {gap_vol_mm3:.1f} mm3): "
            "theo dõi bảo tồn hoặc cân nhắc ghép xương mỏng tùy bề dày bản xương ngoài."
            + extra_warn_vi
            + " Cần bác sĩ xác nhận."
        )

    return SocketJumpingGapResult(
        jumping_gap_mask=gap_mask,
        socket_voxel_count=socket_count,
        implant_overlap_voxel_count=overlap_count,
        jumping_gap_voxel_count=gap_count,
        socket_volume_mm3=socket_vol_mm3,
        socket_volume_cc=socket_vol_cc,
        implant_in_socket_volume_mm3=overlap_vol_mm3,
        implant_analytic_volume_mm3=implant_analytic_mm3,
        jumping_gap_volume_mm3=gap_vol_mm3,
        jumping_gap_volume_cc=gap_vol_cc,
        buccal_gap_1mm_mm=gap_1mm,
        buccal_gap_3mm_mm=gap_3mm,
        buccal_gap_by_depth_mm=tuple(by_depth),
        max_buccal_gap_mm=max_gap,
        buccal_dir_lps=_unit_vec_to_tuple(b_hat),
        buccal_dir_source=buccal_source,
        graft_threshold_mm=graft_thr,
        graft_recommendation=graft_rec,
        flags=tuple(flags),
        recommendation_vi=rec_vi,
    )


def estimate_sinus_graft_dome_volume(
    sinus_mask: np.ndarray,
    affine_lps: np.ndarray,
    apex_lps: Sequence[float],
    axis_lps: Sequence[float],
    elevation_height_mm: float,
    tenting_radius_mm: float,
    *,
    dome_profile: str = "ellipsoid",
    perforation_risk_threshold_mm: float = DEFAULT_SINUS_PERFORATION_RISK_MM,
) -> SinusGraftDomeResult:
    """Intersect a lifted Schneiderian-membrane dome with the maxillary sinus air mask.

    ``apex_lps`` is the planned implant apex protruding ``elevation_height_mm`` superiorly
    into the sinus cavity along ``axis_lps`` (so the dome base sits on the sinus floor at
    ``apex_lps - elevation_height_mm * axis_hat`` and the dome peak sits at ``apex_lps``).

    Supported ``dome_profile`` geometries:
    - ``"ellipsoid"`` (default): ``h(r) = H * sqrt(1 - r^2 / R^2)`` (exact hemisphere when
      ``H == R``), analytic volume ``(2/3) * pi * R^2 * H``.
    - ``"paraboloid"`` (matches ``ivn.sinus_lift``): ``h(r) = H * (1 - r^2 / R^2)``,
      analytic volume ``(1/2) * pi * R^2 * H``.
    - ``"cylinder"`` (matches ``ivn.sinus_lift``): ``h(r) = H``,
      analytic volume ``pi * R^2 * H``.

    Suggests standard graft vial sizes ``(0.25 / 0.5 / 1.0 / 2.0 cc)`` strictly with
    ``draft_ai=True`` and ``clinician_approval_required=True``, and flags
    ``MEMBRANE_PERFORATION_RISK`` when ``elevation_height_mm > perforation_risk_threshold_mm``
    (default ``10.0 mm``).
    """
    mask, aff, _spacing, voxel_vol_mm3 = _validate_mask_and_affine(sinus_mask, affine_lps, "sinus_mask")
    apex = _coerce_vec3(apex_lps, "apex_lps")
    axis_u = _normalize_dir3(axis_lps, "axis_lps")
    height = _coerce_finite_float(elevation_height_mm, "elevation_height_mm", allow_zero=False, max_abs=_MAX_DOME_DIM_MM)
    radius = _coerce_finite_float(tenting_radius_mm, "tenting_radius_mm", allow_zero=False, max_abs=_MAX_DOME_DIM_MM)
    perf_thr = _coerce_finite_float(
        perforation_risk_threshold_mm, "perforation_risk_threshold_mm", allow_zero=False, max_abs=_MAX_DOME_DIM_MM
    )
    if type(dome_profile) is not str or dome_profile not in ALLOWED_DOME_PROFILES:
        raise BoneGraftReductionError(f"dome_profile: expected one of {sorted(ALLOWED_DOME_PROFILES)}")

    if dome_profile == "ellipsoid":
        analytic_mm3 = (2.0 / 3.0) * math.pi * radius * radius * height
    elif dome_profile == "paraboloid":
        analytic_mm3 = 0.5 * math.pi * radius * radius * height
    else:
        analytic_mm3 = math.pi * radius * radius * height
    analytic_cc = analytic_mm3 / _MM3_PER_CC

    floor_base = apex - height * axis_u
    fov_truncated = _dome_exceeds_fov(floor_base, apex, axis_u, height, radius, dome_profile, aff, mask.shape)
    roi = _dome_envelope_bbox_kji(floor_base, axis_u, height, radius, aff, mask.shape)
    cols = aff[:3, :3]
    origin = aff[:3, 3]
    r_sq_lim = (radius + _BOUNDARY_TOL_MM) ** 2
    inv_r_sq = 1.0 / (radius * radius)

    dome_unclipped_count = 0
    graft_count = 0

    if roi is None:
        cropped_mask = CroppedMask(
            data=np.zeros((0, 0, 0), dtype=bool),
            offset_kji=(0, 0, 0),
            full_shape=mask.shape,
            affine=aff,
        )
    else:
        k0, k1, j0, j1, i0, i1 = roi
        dk, dj, di = k1 - k0, j1 - j0, i1 - i0
        graft_roi = np.zeros((dk, dj, di), dtype=bool)
        slab_k = max(1, min(dk, _SLAB_TARGET_VOXELS // max(1, dj * di)))

        jj_grid, ii_grid = np.meshgrid(
            np.arange(j0, j1, dtype=np.float64),
            np.arange(i0, i1, dtype=np.float64),
            indexing="ij",
        )
        ii_flat = ii_grid.ravel()
        jj_flat = jj_grid.ravel()
        n_plane = ii_flat.size

        for lk0 in range(0, dk, slab_k):
            lk1 = min(dk, lk0 + slab_k)
            k_vals = np.arange(k0 + lk0, k0 + lk1, dtype=np.float64)
            n_sl = k_vals.size
            kk_rep = np.repeat(k_vals, n_plane)
            jj_rep = np.tile(jj_flat, n_sl)
            ii_rep = np.tile(ii_flat, n_sl)
            ijk = np.column_stack((ii_rep, jj_rep, kk_rep))
            pts = ijk @ cols.T + origin[None, :]

            rel = pts - floor_base[None, :]
            w = rel @ axis_u
            w_ok = (w >= -_BOUNDARY_TOL_MM) & (w <= height + _BOUNDARY_TOL_MM)
            in_dome = np.zeros(pts.shape[0], dtype=bool)
            if bool(w_ok.any()):
                rel_ok = rel[w_ok]
                w_ok_vals = w[w_ok]
                perp = rel_ok - w_ok_vals[:, None] * axis_u[None, :]
                r2 = np.einsum("ij,ij->i", perp, perp)
                rad_ok = r2 <= r_sq_lim
                if bool(rad_ok.any()):
                    r2_in = r2[rad_ok]
                    w_in = w_ok_vals[rad_ok]
                    if dome_profile == "ellipsoid":
                        h_r = height * np.sqrt(np.maximum(0.0, 1.0 - r2_in * inv_r_sq))
                    elif dome_profile == "paraboloid":
                        h_r = height * np.maximum(0.0, 1.0 - r2_in * inv_r_sq)
                    else:
                        h_r = np.full(r2_in.shape, height, dtype=np.float64)
                    hit = w_in <= h_r + _BOUNDARY_TOL_MM
                    cand_idx = np.flatnonzero(w_ok)[rad_ok]
                    in_dome[cand_idx[hit]] = True

            dome_slab = in_dome.reshape(n_sl, dj, di)
            sinus_slab = mask[k0 + lk0 : k0 + lk1, j0:j1, i0:i1]
            graft_slab = dome_slab & sinus_slab
            dome_unclipped_count += int(np.count_nonzero(dome_slab))
            graft_count += int(np.count_nonzero(graft_slab))
            graft_roi[lk0:lk1] = graft_slab

        cropped_mask = CroppedMask(
            data=graft_roi,
            offset_kji=(k0, j0, i0),
            full_shape=mask.shape,
            affine=aff,
        )

    graft_vol_mm3 = graft_count * voxel_vol_mm3
    graft_vol_cc = graft_vol_mm3 / _MM3_PER_CC
    clipped = dome_unclipped_count > graft_count
    fill_ratio = graft_vol_mm3 / analytic_mm3 if analytic_mm3 > 0.0 else 0.0

    perf_risk = height > perf_thr + _BOUNDARY_TOL_MM * max(1.0, abs(perf_thr))
    suggested_vial, vial_combo, vial_flags = _suggest_graft_vials(graft_vol_cc)

    flags: List[str] = list(vial_flags)
    if clipped and graft_count > 0:
        flags.append("DOME_CLIPPED_BY_SINUS_WALL")
    if fov_truncated:
        flags.append("DOME_TRUNCATED_BY_FOV")
    if perf_risk:
        flags.append("MEMBRANE_PERFORATION_RISK")

    status = "ESTIMATED_OK" if graft_count > 0 else "NO_SINUS_CAVITY_INTERSECTION"
    fov_note = (
        " CẢNH BÁO vòm nâng vượt biên ảnh CBCT (FOV), thể tích có thể bị cắt cụt."
        if fov_truncated
        else ""
    )
    perf_note = (
        f" CẢNH BÁO nguy cơ thủng màng Schneiderian (độ nâng {height:.2f} mm > {perf_thr:.1f} mm)."
        if perf_risk
        else ""
    )
    if graft_count == 0:
        note_vi = (
            "ESTIMATED · Vòm nâng không giao với mặt nạ khoang khí xoang hàm trên — không đề xuất lọ vật liệu."
            + fov_note
            + perf_note
            + " Cần bác sĩ kiểm tra vị trí chóp implant."
        )
    elif suggested_vial is not None:
        note_vi = (
            f"ESTIMATED · Thể tích ghép xoang dự kiến {graft_vol_cc:.3f} cc ({graft_vol_mm3:.1f} mm3); "
            f"gợi ý lọ tiêu chuẩn {suggested_vial:g} cc (bản nháp AI, chưa tính độ nén hạt)."
            + fov_note
            + perf_note
            + " Cần bác sĩ duyệt."
        )
    else:
        combo_text = " + ".join(f"{v:g} cc" for v in vial_combo)
        note_vi = (
            f"ESTIMATED · Thể tích ghép xoang dự kiến {graft_vol_cc:.3f} cc ({graft_vol_mm3:.1f} mm3), "
            f"vượt một lọ đơn 2 cc; gợi ý tổ hợp {combo_text} (bản nháp AI, chưa tính độ nén hạt)."
            + fov_note
            + perf_note
            + " Cần bác sĩ duyệt."
        )

    return SinusGraftDomeResult(
        graft_mask=cropped_mask,
        graft_voxel_count=graft_count,
        dome_unclipped_voxel_count=dome_unclipped_count,
        graft_volume_mm3=graft_vol_mm3,
        graft_volume_cc=graft_vol_cc,
        analytic_unclipped_dome_volume_mm3=analytic_mm3,
        analytic_unclipped_dome_volume_cc=analytic_cc,
        cavity_fill_ratio=fill_ratio,
        dome_clipped_by_cavity=clipped,
        elevation_height_mm=height,
        tenting_radius_mm=radius,
        dome_profile=dome_profile,
        apex_lps=_unit_vec_to_tuple(apex),
        floor_base_center_lps=_unit_vec_to_tuple(floor_base),
        axis_lps=_unit_vec_to_tuple(axis_u),
        suggested_vial_cc=suggested_vial,
        suggested_vial_combo_cc=vial_combo,
        perforation_risk=perf_risk,
        perforation_risk_threshold_mm=perf_thr,
        status=status,
        flags=tuple(flags),
        note_vi=note_vi,
    )
