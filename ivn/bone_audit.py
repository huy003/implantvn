"""Research audits on registered CBCT_LPS label maps.

Ridge cap evidence, FOV refusal and directed error are informed by
dentistry-implant-planner 4934dc0 (MIT, © 2026 Gustavo Formento),
``dentistry/ridge.py``, ``plan_safety.py`` and ``metrics.py``.
"""
from __future__ import annotations

from collections.abc import Iterable as AbcIterable, Mapping, Sequence as AbcSequence
from dataclasses import dataclass
import math
from numbers import Real
from typing import Any

import numpy as np
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree

from .frames import FrameError, assert_rigid
from .geom.geometry import (
    _FOV_INDEX_EPS,
    _mask_bbox_chunked,
    _orthonormal,
    _sample_mask_nearest,
    _sample_mask_trilinear,
    _validate_vec3,
)
from .geom.grid import GeometryError, LabelMap, assert_affine_matches, validate_voxel_affine


class BoneAuditError(GeometryError):
    """The requested bone audit has insufficient or invalid evidence."""


@dataclass(frozen=True)
class SinusFovAudit:
    touched_faces: tuple[str, ...]

    @property
    def truncated(self) -> bool:
        return bool(self.touched_faces)

    def require_untruncated(self) -> None:
        """Refuse height/RBH derived from a sinus label clipped by the image FOV."""
        if self.truncated:
            raise BoneAuditError("sinus label touches the scan boundary")


def _touched_faces(mask):
    for axis, name in enumerate("kji"):
        view = np.moveaxis(mask, axis, 0)
        if view[0].any():
            yield f"{name}_min"
        if view[-1].any():
            yield f"{name}_max"


def audit_sinus_fov(sinus: LabelMap) -> SinusFovAudit:
    """Identify sinus foreground on any of the six acquired volume faces.

    Evaluate the original full acquisition grid. Cropping the grid changes the
    meaning of its faces. An interior mask can still under-segment anatomy.
    """
    if not isinstance(sinus, LabelMap) or not sinus.data.any():
        raise BoneAuditError("a nonempty sinus LabelMap is required")
    return SinusFovAudit(tuple(_touched_faces(sinus.data)))


def _same_grid(first, second):
    if not isinstance(first, LabelMap) or not isinstance(second, LabelMap) or first.shape != second.shape:
        raise BoneAuditError("two LabelMaps on the same grid are required")
    try:
        assert_affine_matches(second.affine, first.affine, "audit mask")
    except GeometryError as exc:
        raise BoneAuditError("audit masks must share the same voxel-to-LPS affine") from exc


@dataclass(frozen=True)
class SocketAuditConfig:
    """THAM_SO_MO for sampling a site from coronal to apical in physical mm."""

    probe_radius_mm: float
    search_depth_mm: float
    sample_step_mm: float
    min_bone_run_mm: float
    cortical_cap_depth_mm: float
    min_capped_fraction: float
    min_center_recess_mm: float
    peripheral_inner_radius_mm: float

    def __post_init__(self):
        for name in (
            "probe_radius_mm", "search_depth_mm", "sample_step_mm", "min_bone_run_mm",
            "cortical_cap_depth_mm", "min_center_recess_mm", "min_capped_fraction", "peripheral_inner_radius_mm",
        ):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not np.isfinite(value) or value <= 0:
                raise BoneAuditError(f"{name} must be positive and finite")
        if self.min_capped_fraction > 1:
            raise BoneAuditError("min_capped_fraction must be <= 1")
        if self.peripheral_inner_radius_mm >= self.probe_radius_mm:
            raise BoneAuditError("peripheral annulus must fit within the probe")
        if self.min_bone_run_mm > self.search_depth_mm or self.cortical_cap_depth_mm > self.min_bone_run_mm:
            raise BoneAuditError("cap depth must fit inside the bone run and the search depth")
        if self.min_bone_run_mm + self.min_center_recess_mm > self.search_depth_mm:
            raise BoneAuditError("search depth must allow a recessed bone run")
        if self.sample_step_mm > min(self.cortical_cap_depth_mm, self.probe_radius_mm):
            raise BoneAuditError("sample step must resolve the cap depth and lateral probe")


@dataclass(frozen=True)
class SocketAudit:
    sampled_columns: int
    bone_columns: int
    cortical_coverage_ratio: float
    center_bone_depth_mm: float | None
    peripheral_bone_depth_mm: float
    center_recess_mm: float | None
    missing_cortical_cap: bool
    open_socket_suspected: bool


def audit_extraction_socket(bone: LabelMap, cortical: LabelMap, *, site_lps, apical_axis_lps,
                            config: SocketAuditConfig) -> SocketAudit:
    """Look for an uncapped or recessed crest around a caller-supplied extraction site.

    ``site_lps`` lies in observed extraosseous space on the coronal side. Each
    probe column is searched for a sustained run of bone. Cortical evidence is
    evaluated near that entry, before more apical cortex can mask a missing cap.
    Sparse cortical coverage and central recess are warning signs for width use.
    """
    _same_grid(bone, cortical)
    if not isinstance(config, SocketAuditConfig):
        raise BoneAuditError("SocketAuditConfig is required")
    try:
        site = _validate_vec3(site_lps, "site_lps")
        direction = _validate_vec3(apical_axis_lps, "apical_axis_lps")
    except GeometryError as exc:
        raise BoneAuditError("invalid extraction-site position or axis") from exc
    norm = np.linalg.norm(direction)
    if not np.isfinite(norm) or norm == 0:
        raise BoneAuditError("apical axis must have a finite nonzero norm")
    axis = direction / norm
    u, v = _orthonormal(axis)
    n = int(np.ceil(config.probe_radius_mm / config.sample_step_mm))
    lateral = np.linspace(-config.probe_radius_mm, config.probe_radius_mm, 2 * n + 1)
    x, y = np.meshgrid(lateral, lateral)
    radii = np.hypot(x, y)
    disk = radii <= config.probe_radius_mm
    offsets = x[disk, None] * u + y[disk, None] * v
    center = int(np.argmin(np.linalg.norm(offsets, axis=1)))
    n_depth = int(np.ceil(config.search_depth_mm / config.sample_step_mm))
    depths = np.linspace(0, config.search_depth_mm, n_depth + 1)
    points = site + offsets[:, None, :] + depths[None, :, None] * axis
    # Solve the validated voxel-to-LPS affine directly for voxel indices.
    ijk = np.linalg.solve(bone.affine[:3, :3], (points.reshape(-1, 3) - bone.affine[:3, 3]).T).T
    if not np.isfinite(ijk).all() or np.any(ijk < 0) or np.any(ijk > np.asarray(bone.shape[::-1]) - 1):
        raise BoneAuditError("extraction-site probe leaves the observed FOV")
    profile_shape = (len(offsets), len(depths))
    bone_hits = _sample_mask_nearest(bone.data, ijk).reshape(profile_shape)
    cap_hits = _sample_mask_nearest(cortical.data, ijk).reshape(profile_shape)
    if np.any(cap_hits & ~bone_hits):
        raise BoneAuditError("cortical samples must belong to the bone mask")
    if np.any(bone_hits[:, 0]):
        raise BoneAuditError("probe must start coronal to the bone across the sampling disk")

    run = int(np.searchsorted(depths, config.min_bone_run_mm)) + 1
    cumulative = np.pad(np.cumsum(bone_hits, axis=1), ((0, 0), (1, 0)))
    sustained = cumulative[:, run:] - cumulative[:, :-run] == run
    visible = sustained.any(axis=1)
    starts = sustained.argmax(axis=1)
    peripheral = visible & (radii[disk] >= config.peripheral_inner_radius_mm)
    if not np.any(peripheral):
        raise BoneAuditError("no sustained peripheral ridge bone in the probe")
    window = depths[None, :] - depths[starts, None]
    capped = visible & np.any(cap_hits & (window >= 0) & (window <= config.cortical_cap_depth_mm), axis=1)
    coverage = float(np.count_nonzero(capped) / len(offsets))
    center_depth = float(depths[starts[center]]) if visible[center] else None
    peripheral_depth = float(np.median(depths[starts[peripheral]]))
    recess = None if center_depth is None else center_depth - peripheral_depth
    missing_cap = not capped[center] or coverage < config.min_capped_fraction
    return SocketAudit(
        len(offsets), int(np.count_nonzero(visible)), coverage, center_depth, peripheral_depth, recess,
        bool(missing_cap), bool(missing_cap or recess is None or recess >= config.min_center_recess_mm),
    )


@dataclass(frozen=True)
class InwardBoundaryError:
    inward_p95_mm: float
    inward_max_mm: float
    reference_boundary_voxels: int
    uncovered_boundary_voxels: int


def _boundary(mask):
    bounds = _mask_bbox_chunked(mask)
    if bounds is None:
        raise BoneAuditError("boundary error requires two nonempty masks")
    if any(_touched_faces(mask)):
        raise BoneAuditError("boundary error requires masks contained within the acquired FOV")
    starts = np.asarray(bounds[::2])
    cropped = mask[tuple(slice(lo, hi) for lo, hi in zip(starts, bounds[1::2]))]
    shell = cropped & ~binary_erosion(cropped)
    return np.column_stack(np.nonzero(shell)) + starts


def inward_boundary_error(reference: LabelMap, prediction: LabelMap) -> InwardBoundaryError:
    """Directed nearest-voxel error on the six-connected reference boundary.

    Reference boundary voxels covered by the prediction contribute zero. The
    remainder contribute physical centre-to-centre distance to the prediction.
    This empirical p95 describes one structure and requires independent truth.
    """
    _same_grid(reference, prediction)
    surface = _boundary(reference.data)
    missing = surface[~prediction.data[tuple(surface.T)]]
    predicted_surface = _boundary(prediction.data)
    distances = np.zeros(len(surface), dtype=np.float64)
    if len(missing):
        # For an exterior voxel the nearest foreground voxel lies on the shell.
        linear = reference.affine[:3, :3]
        tree = cKDTree(predicted_surface[:, ::-1] @ linear.T)
        distances[:len(missing)] = tree.query(missing[:, ::-1] @ linear.T)[0]
    return InwardBoundaryError(float(np.percentile(distances, 95)), float(distances.max()), len(surface), len(missing))


def inward_errors_by_structure(references, predictions) -> dict[str, InwardBoundaryError]:
    """Measure each named anatomy separately on matched reference/prediction pairs."""
    if (not isinstance(references, Mapping) or not isinstance(predictions, Mapping)
            or not references or references.keys() != predictions.keys()):
        raise BoneAuditError("matching nonempty sets of named structures are required")
    if any(not isinstance(name, str) or not name.strip() for name in references):
        raise BoneAuditError("structure names must be nonempty strings")
    return {name: inward_boundary_error(reference, predictions[name]) for name, reference in references.items()}


# ---------------------------------------------------------------------------
# V2-87 (BSP-M5): Peri-implant 3D cortical bone envelope radial audit
# ---------------------------------------------------------------------------

SECTOR_NAMES: tuple[str, ...] = ("+X", "-X", "+Y", "-Y")
ENVELOPE_UNKNOWN_REASONS: frozenset[str] = frozenset({
    "mask_not_certified",
    "fov_truncated",
    "bone_mask_empty",
})
MIN_ENVELOPE_ANGLES = 4
MAX_ENVELOPE_ANGLES = 720
MIN_ENVELOPE_DEPTHS = 1
MAX_ENVELOPE_DEPTHS = 256
MAX_ENVELOPE_PROBE_STEPS = 10_000
MAX_ENVELOPE_TOTAL_SAMPLES = 2_000_000
_EXPOSED_WALL_EPS_MM = 1e-9
_WALL_BOUNDARY_TOL_MM = 1e-11


def _strict_audit_real(value: Any, name: str, *, allow_zero: bool = False) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise BoneAuditError(f"{name} must be a finite real number, got {type(value).__name__}")
    try:
        v = float(value)
    except (OverflowError, ValueError) as exc:
        raise BoneAuditError(f"{name} overflows float") from exc
    if not math.isfinite(v):
        raise BoneAuditError(f"{name} must be finite, got {value!r}")
    if allow_zero:
        if v < 0.0:
            raise BoneAuditError(f"{name} must be >= 0, got {v!r}")
    elif v <= 0.0:
        raise BoneAuditError(f"{name} must be > 0, got {v!r}")
    return 0.0 if v == 0.0 else v


def _strict_audit_int(value: Any, name: str, *, minimum: int, maximum: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise BoneAuditError(
            f"{name} must be an integer in [{minimum}, {maximum}], got {type(value).__name__}"
        )
    iv = int(value)
    if iv < minimum or iv > maximum:
        raise BoneAuditError(f"{name} must be in [{minimum}, {maximum}], got {iv}")
    return iv


def _sanitize_matrix_inputs(obj: Any, name: str, *, _depth: int = 0) -> Any:
    if _depth > 4:
        raise BoneAuditError(f"{name} exceeds maximum nesting depth for a 4x4 matrix")
    if isinstance(obj, (bool, np.bool_, str, bytes, bytearray, Mapping, set, frozenset)):
        raise BoneAuditError(f"{name} cannot be {type(obj).__name__}")
    if isinstance(obj, np.ndarray):
        if obj.dtype == np.dtype(bool) or np.iscomplexobj(obj) or obj.dtype.kind not in "fiu":
            raise BoneAuditError(f"{name} must have a real numeric dtype, got {obj.dtype}")
        return obj
    if np.iscomplexobj(obj):
        raise BoneAuditError(f"{name} cannot contain complex values")
    if isinstance(obj, Real):
        try:
            fv = float(obj)
        except (OverflowError, ValueError) as exc:
            raise BoneAuditError(f"{name} element overflows float") from exc
        if not math.isfinite(fv):
            raise BoneAuditError(f"{name} element must be finite")
        return fv
    if isinstance(obj, (AbcSequence, AbcIterable)):
        items: list[Any] = []
        for idx, item in enumerate(obj):
            if idx >= 16:
                raise BoneAuditError(f"{name} length exceeds 4x4 matrix bounds")
            items.append(_sanitize_matrix_inputs(item, name, _depth=_depth + 1))
        return items
    return obj


def _validate_rigid_pose_lps(pose_lps: Any, name: str = "implant_pose_lps") -> np.ndarray:
    if pose_lps is None:
        raise BoneAuditError(f"{name} is required")
    cleaned = _sanitize_matrix_inputs(pose_lps, name)
    try:
        raw = np.asarray(cleaned)
    except (TypeError, ValueError, OverflowError) as exc:
        raise BoneAuditError(f"{name} must be a 4x4 finite rigid matrix") from exc
    if raw.dtype == np.dtype(bool) or np.iscomplexobj(raw) or raw.dtype.kind not in "fiu":
        raise BoneAuditError(f"{name} must have a real numeric dtype, got {raw.dtype}")
    try:
        arr = np.array(raw, dtype=np.float64, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise BoneAuditError(f"{name} must be convertible to finite float64") from exc
    if arr.shape != (4, 4) or not np.all(np.isfinite(arr)):
        raise BoneAuditError(f"{name} must be a 4x4 finite rigid matrix")
    try:
        assert_rigid(arr, name=name)
    except FrameError as exc:
        raise BoneAuditError(f"{name} must be a right-handed rigid SE(3) transform: {exc}") from exc
    return arr


def _validate_bone_mask_and_affine(bone_mask: Any, bone_affine: Any) -> tuple[np.ndarray, np.ndarray]:
    if bone_affine is None:
        raise BoneAuditError("bone_affine is required")
    cleaned_aff = _sanitize_matrix_inputs(bone_affine, "bone_affine")
    try:
        raw_aff = np.asarray(cleaned_aff)
    except (TypeError, ValueError, OverflowError) as exc:
        raise BoneAuditError("invalid bone_affine") from exc
    if raw_aff.dtype == np.dtype(bool) or np.iscomplexobj(raw_aff) or raw_aff.dtype.kind not in "fiu":
        raise BoneAuditError(f"bone_affine must have a real numeric dtype, got {raw_aff.dtype}")
    try:
        affine = validate_voxel_affine(raw_aff, name="bone_affine")
    except GeometryError as exc:
        raise BoneAuditError(f"invalid bone_affine: {exc}") from exc

    if isinstance(bone_mask, LabelMap):
        try:
            assert_affine_matches(affine, bone_mask.affine, "bone_mask")
        except GeometryError as exc:
            raise BoneAuditError(f"bone_affine does not match bone_mask LabelMap: {exc}") from exc
        arr = bone_mask.data
    elif isinstance(bone_mask, np.ndarray):
        if bone_mask.ndim != 3:
            raise BoneAuditError(f"bone_mask must be a 3D [k, j, i] bool array, got ndim={bone_mask.ndim}")
        if bone_mask.dtype != np.dtype(bool):
            raise BoneAuditError(f"bone_mask must have dtype bool, got {bone_mask.dtype}")
        if any(dim <= 0 for dim in bone_mask.shape):
            raise BoneAuditError(f"bone_mask dimensions must be > 0, got {bone_mask.shape}")
        arr = bone_mask
    else:
        raise BoneAuditError(f"bone_mask must be a LabelMap or 3D bool ndarray, got {type(bone_mask).__name__}")
    return arr, affine


def _sector_index_for_angle(angle_idx: int, n_angles: int) -> int:
    """Exact integer quadrant partition in implant local XY: 0:+X, 1:-X, 2:+Y, 3:-Y."""
    k8 = angle_idx * 8
    if k8 < n_angles or k8 >= 7 * n_angles:
        return 0  # +X: [-45 deg, +45 deg)
    if k8 < 3 * n_angles:
        return 2  # +Y: [+45 deg, +135 deg)
    if k8 < 5 * n_angles:
        return 1  # -X: [+135 deg, +225 deg)
    return 3      # -Y: [+225 deg, +315 deg)


@dataclass(frozen=True)
class PeriImplantSectorAudit:
    """Residual bone-wall audit statistics for one orthogonal local sector (``+X``/``-X``/``+Y``/``-Y``)."""

    sector: str
    ray_count: int
    valid_ray_count: int
    fov_truncated_rays: int
    min_wall_mm: float | None
    mean_wall_mm: float | None
    dehiscence_fraction: float | None
    fenestration_fraction: float | None
    dehiscence_fenestration_fraction: float | None
    below_min_wall_fraction: float | None
    probe_saturated_rays: int | None = None


@dataclass(frozen=True)
class PeriImplantBoneEnvelope:
    """Deterministic SE(3)-invariant 3D peri-implant cortical bone wall envelope audit."""

    status: str
    sectors: tuple[PeriImplantSectorAudit, ...]
    min_wall_mm: float | None
    mean_wall_mm: float | None
    dehiscence_fraction: float | None
    fenestration_fraction: float | None
    dehiscence_fenestration_fraction: float | None
    below_min_wall_fraction: float | None
    min_wall_thickness_mm: float
    max_probe_mm: float
    n_angles: int
    n_depths: int
    step_mm: float
    total_rays: int
    fov_truncated_rays: int
    probe_saturated_rays: int
    fov_truncated: bool
    bone_mask_empty: bool
    mask_certified: bool
    unknown_reasons: tuple[str, ...]
    frame: str = "CBCT_LPS"
    review_status: str = "draft_ai"
    label: str = "ESTIMATED"
    requires_doctor_confirmation: bool = True

    def sector(self, name: str) -> PeriImplantSectorAudit:
        for item in self.sectors:
            if item.sector == name:
                return item
        raise KeyError(name)

    @property
    def sectors_by_name(self) -> dict[str, PeriImplantSectorAudit]:
        return {item.sector: item for item in self.sectors}


def validate_envelope_sample_budget(
    *,
    max_probe_mm: float,
    step_mm: float,
    n_angles: int,
    n_depths: int,
) -> tuple[int, int]:
    """Validate step count and total ray-sample budget (including final partial interval)."""
    ratio = max_probe_mm / step_mm
    if not math.isfinite(ratio) or ratio > float(MAX_ENVELOPE_PROBE_STEPS):
        raise BoneAuditError(
            f"effective max_probe_mm / step_mm ({ratio}) exceeds cap {MAX_ENVELOPE_PROBE_STEPS}"
        )
    n_full = int(math.floor(ratio + 1e-9))
    if n_full > MAX_ENVELOPE_PROBE_STEPS:
        raise BoneAuditError(
            f"probe step count ({n_full}) exceeds cap {MAX_ENVELOPE_PROBE_STEPS}"
        )
    n_steps = n_full + 1
    if max_probe_mm - (float(n_full) * step_mm) > 1e-9:
        n_steps += 1
    total_samples = int(n_depths) * int(n_angles) * n_steps
    if total_samples > MAX_ENVELOPE_TOTAL_SAMPLES:
        raise BoneAuditError(
            f"total ray samples ({n_depths}x{n_angles}x{n_steps}={total_samples}) exceeds cap {MAX_ENVELOPE_TOTAL_SAMPLES}"
        )
    return n_steps, total_samples


def _eval_trilinear_point(mask_arr: np.ndarray, p0: float, p1: float, p2: float) -> float:
    nk, nj, ni = mask_arr.shape
    ic = min(max(p0, 0.0), float(ni - 1))
    jc = min(max(p1, 0.0), float(nj - 1))
    kc = min(max(p2, 0.0), float(nk - 1))
    i0 = int(math.floor(ic))
    j0 = int(math.floor(jc))
    k0 = int(math.floor(kc))
    i1 = i0 + 1 if i0 + 1 < ni else i0
    j1 = j0 + 1 if j0 + 1 < nj else j0
    k1 = k0 + 1 if k0 + 1 < nk else k0
    u = ic - i0
    v = jc - j0
    w = kc - k0
    ou, ov, ow = 1.0 - u, 1.0 - v, 1.0 - w
    c000 = 1.0 if mask_arr[k0, j0, i0] else 0.0
    c100 = 1.0 if mask_arr[k0, j0, i1] else 0.0
    c010 = 1.0 if mask_arr[k0, j1, i0] else 0.0
    c110 = 1.0 if mask_arr[k0, j1, i1] else 0.0
    c001 = 1.0 if mask_arr[k1, j0, i0] else 0.0
    c101 = 1.0 if mask_arr[k1, j0, i1] else 0.0
    c011 = 1.0 if mask_arr[k1, j1, i0] else 0.0
    c111 = 1.0 if mask_arr[k1, j1, i1] else 0.0
    c00 = c000 * ou + c100 * u
    c10 = c010 * ou + c110 * u
    c01 = c001 * ou + c101 * u
    c11 = c011 * ou + c111 * u
    return (c00 * ov + c10 * v) * ow + (c01 * ov + c11 * v) * w


def _trace_ray_trilinear_exact(
    mask_arr: np.ndarray,
    o_ijk: np.ndarray,
    d_ijk: np.ndarray,
    max_probe: float,
    work_budget: int,
) -> tuple[bool, float, bool, int]:
    """Exact grid-plane-split cubic trilinear iso-0.5 first-crossing along ray ``o_ijk + s * d_ijk``.

    Returns ``(fov_truncated, wall_mm, probe_saturated, work_units_used)``.
    Guarantees zero missed sub-voxel defects by isolating every interior polynomial extremum
    in each integer voxel cell traversed along ``[0, min(max_probe, s_oob)]``.
    """
    nk, nj, ni = mask_arr.shape
    o0, o1, o2 = float(o_ijk[0]), float(o_ijk[1]), float(o_ijk[2])
    d0, d1, d2 = float(d_ijk[0]), float(d_ijk[1]), float(d_ijk[2])
    hi0, hi1, hi2 = float(ni - 1), float(nj - 1), float(nk - 1)
    eps = _FOV_INDEX_EPS

    if not (
        math.isfinite(o0) and math.isfinite(o1) and math.isfinite(o2)
        and math.isfinite(d0) and math.isfinite(d1) and math.isfinite(d2)
    ):
        return True, math.nan, False, 1

    if (
        o0 < -eps or o0 > hi0 + eps
        or o1 < -eps or o1 > hi1 + eps
        or o2 < -eps or o2 > hi2 + eps
    ):
        return True, math.nan, False, 1

    # Check start point s = 0 first (matches discrete first_exit == 0 behavior).
    if _eval_trilinear_point(mask_arr, o0, o1, o2) < 0.5:
        return False, 0.0, False, 1

    # Exact ray exit from valid trilinear FOV box [-eps, hi + eps].
    s_oob = max_probe + 1.0
    for oc, dc, hic in ((o0, d0, hi0), (o1, d1, hi1), (o2, d2, hi2)):
        if dc > 1e-15:
            t_ex = (hic + eps - oc) / dc
            if t_ex < s_oob:
                s_oob = t_ex
        elif dc < -1e-15:
            t_ex = (-eps - oc) / dc
            if t_ex < s_oob:
                s_oob = t_ex

    hits_oob = s_oob < max_probe
    s_end = max(0.0, min(max_probe, s_oob))
    if s_end <= 1e-15:
        if hits_oob:
            return True, math.nan, False, 1
        return False, max_probe, True, 1

    # Collect all integer voxel grid-plane crossings inside (0, s_end).
    knots: list[float] = [0.0, s_end]
    est_crossings = 1
    for oc, dc in ((o0, d0), (o1, d1), (o2, d2)):
        if abs(dc) <= 1e-15:
            continue
        c_end = oc + s_end * dc
        lo_c, hi_c = (oc, c_end) if oc <= c_end else (c_end, oc)
        m_min = int(math.ceil(lo_c))
        m_max = int(math.floor(hi_c))
        if m_max >= m_min:
            n_cr = (m_max - m_min) + 1
            est_crossings += n_cr
            if est_crossings > work_budget:
                raise BoneAuditError(
                    f"exact ray cell-traversal work budget exceeded cap {MAX_ENVELOPE_TOTAL_SAMPLES}"
                )
            inv_dc = 1.0 / dc
            for m in range(m_min, m_max + 1):
                s_val = (float(m) - oc) * inv_dc
                if 0.0 < s_val < s_end:
                    knots.append(s_val)

    knots.sort()
    work_used = max(1, len(knots) - 1)
    if work_used > work_budget:
        raise BoneAuditError(
            f"exact ray cell-traversal work budget exceeded cap {MAX_ENVELOPE_TOTAL_SAMPLES}"
        )

    sat_tol = 1e-12 * max(1.0, max_probe)
    for idx in range(len(knots) - 1):
        s_a = knots[idx]
        s_b = knots[idx + 1]
        ds = s_b - s_a
        if ds <= 1e-15:
            continue
        s_mid = 0.5 * (s_a + s_b)
        pm0 = min(max(o0 + s_mid * d0, 0.0), hi0)
        pm1 = min(max(o1 + s_mid * d1, 0.0), hi1)
        pm2 = min(max(o2 + s_mid * d2, 0.0), hi2)

        i0 = min(int(math.floor(pm0)), ni - 2) if ni >= 2 else 0
        j0 = min(int(math.floor(pm1)), nj - 2) if nj >= 2 else 0
        k0 = min(int(math.floor(pm2)), nk - 2) if nk >= 2 else 0
        i1 = i0 + 1 if ni >= 2 else 0
        j1 = j0 + 1 if nj >= 2 else 0
        k1 = k0 + 1 if nk >= 2 else 0

        b000 = bool(mask_arr[k0, j0, i0])
        b100 = bool(mask_arr[k0, j0, i1])
        b010 = bool(mask_arr[k0, j1, i0])
        b110 = bool(mask_arr[k0, j1, i1])
        b001 = bool(mask_arr[k1, j0, i0])
        b101 = bool(mask_arr[k1, j0, i1])
        b011 = bool(mask_arr[k1, j1, i0])
        b111 = bool(mask_arr[k1, j1, i1])

        # Fast path: completely inside solid bone cell (f(t) == 1.0 everywhere).
        if b000 and b100 and b010 and b110 and b001 and b101 and b011 and b111:
            continue
        # Fast path: completely outside bone cell (f(t) == 0.0 everywhere).
        if not (b000 or b100 or b010 or b110 or b001 or b101 or b011 or b111):
            if s_a >= max_probe - sat_tol:
                return False, max_probe, True, work_used
            return False, float(s_a), False, work_used

        c000 = 1.0 if b000 else 0.0
        c100 = 1.0 if b100 else 0.0
        c010 = 1.0 if b010 else 0.0
        c110 = 1.0 if b110 else 0.0
        c001 = 1.0 if b001 else 0.0
        c101 = 1.0 if b101 else 0.0
        c011 = 1.0 if b011 else 0.0
        c111 = 1.0 if b111 else 0.0

        a000 = c000
        a100 = c100 - c000
        a010 = c010 - c000
        a001 = c001 - c000
        a110 = c110 - c100 - c010 + c000
        a101 = c101 - c100 - c001 + c000
        a011 = c011 - c010 - c001 + c000
        a111 = c111 - c110 - c101 - c011 + c100 + c010 + c001 - c000

        u0 = min(max((o0 + s_a * d0) - float(i0), 0.0), 1.0) if i1 > i0 else 0.0
        v0 = min(max((o1 + s_a * d1) - float(j0), 0.0), 1.0) if j1 > j0 else 0.0
        w0 = min(max((o2 + s_a * d2) - float(k0), 0.0), 1.0) if k1 > k0 else 0.0
        al = d0 if i1 > i0 else 0.0
        be = d1 if j1 > j0 else 0.0
        ga = d2 if k1 > k0 else 0.0

        p_c0 = (
            a000
            + a100 * u0 + a010 * v0 + a001 * w0
            + a110 * u0 * v0 + a101 * u0 * w0 + a011 * v0 * w0
            + a111 * u0 * v0 * w0
        )
        p_c1 = (
            a100 * al + a010 * be + a001 * ga
            + a110 * (u0 * be + v0 * al)
            + a101 * (u0 * ga + w0 * al)
            + a011 * (v0 * ga + w0 * be)
            + a111 * (u0 * v0 * ga + u0 * w0 * be + v0 * w0 * al)
        )
        p_c2 = (
            a110 * al * be + a101 * al * ga + a011 * be * ga
            + a111 * (u0 * be * ga + v0 * al * ga + w0 * al * be)
        )
        p_c3 = a111 * al * be * ga

        if p_c0 < 0.5:
            if s_a >= max_probe - sat_tol:
                return False, max_probe, True, work_used
            return False, float(s_a), False, work_used

        # Critical points of P'(t) = 3*p_c3*t^2 + 2*p_c2*t + p_c1 = 0 inside (0, ds).
        qa = 3.0 * p_c3
        qb = 2.0 * p_c2
        qc = p_c1
        crit: list[float] = []
        scale_q = max(1.0, abs(qb), abs(qc))
        if abs(qa) > 1e-15 * scale_q:
            disc = qb * qb - 4.0 * qa * qc
            if disc >= 0.0:
                sqrt_d = math.sqrt(disc)
                if qb >= 0.0:
                    q_tmp = -0.5 * (qb + sqrt_d)
                else:
                    q_tmp = -0.5 * (qb - sqrt_d)
                if abs(q_tmp) > 1e-30:
                    r1 = q_tmp / qa
                    r2 = qc / q_tmp
                else:
                    r1 = -0.5 * qb / qa
                    r2 = r1
                for r in (r1, r2):
                    if 0.0 < r < ds:
                        crit.append(r)
        elif abs(qb) > 1e-15 * max(1.0, abs(qc)):
            r = -qc / qb
            if 0.0 < r < ds:
                crit.append(r)

        if len(crit) == 2 and crit[0] > crit[1]:
            crit[0], crit[1] = crit[1], crit[0]

        sub_ts = [0.0] + crit + [ds]
        t_prev = 0.0
        v_prev = p_c0
        for t_curr in sub_ts[1:]:
            v_curr = ((p_c3 * t_curr + p_c2) * t_curr + p_c1) * t_curr + p_c0
            if v_curr < 0.5:
                if abs(p_c2) <= 1e-14 and abs(p_c3) <= 1e-14:
                    denom = v_prev - v_curr
                    frac = 0.0 if denom <= 0.0 else max(0.0, min(1.0, (v_prev - 0.5) / denom))
                    t_star = t_prev + frac * (t_curr - t_prev)
                else:
                    lo_t = t_prev
                    hi_t = t_curr
                    for _ in range(54):
                        mid_t = 0.5 * (lo_t + hi_t)
                        v_mid = ((p_c3 * mid_t + p_c2) * mid_t + p_c1) * mid_t + p_c0
                        if v_mid < 0.5:
                            hi_t = mid_t
                        else:
                            lo_t = mid_t
                    t_star = 0.5 * (lo_t + hi_t)
                s_hit = s_a + t_star
                if s_hit >= max_probe - sat_tol:
                    return False, max_probe, True, work_used
                return False, float(max(0.0, s_hit)), False, work_used
            t_prev = t_curr
            v_prev = v_curr

    if hits_oob:
        return True, math.nan, False, work_used
    return False, max_probe, True, work_used


def evaluate_peri_implant_bone_envelope(
    implant_pose_lps: Any,
    *,
    diameter_mm: float | None = None,
    apical_diameter_mm: float | None = None,
    length_mm: float | None = None,
    spec: Any = None,
    collar_height_mm: float | None = None,
    platform_diameter_mm: float | None = None,
    apical_dome_height_mm: float | None = None,
    bone_mask: Any,
    bone_affine: Any,
    min_wall_thickness_mm: float,
    max_probe_mm: float,
    n_angles: int = 24,
    n_depths: int = 5,
    step_mm: float = 0.25,
    mask_certified: bool = True,
) -> PeriImplantBoneEnvelope:
    """Sample residual radial bone-wall thickness around an implant surface in ``CBCT_LPS``.

    Implant local frame ``implant_pose_lps`` has platform origin at ``(0, 0, 0)``,
    platform->apex axis along ``+Z``, and orthogonal radial sectors ``+X``/``-X``/``+Y``/``-Y``.
    When ``spec`` (:class:`ivn.catalog_select.ParametricImplantSpec`) or flared collar / apical
    dome parameters are provided, uses the exact depth-varying outer radius ``radius_at_depth(z)``.
    Radial stepping is automatically clamped to ``<= 0.5 * min_voxel_spacing_mm`` so sub-0.25 mm
    high-resolution CBCT fenestrations cannot be stepped over, and total ray samples are capped
    at :data:`MAX_ENVELOPE_TOTAL_SAMPLES` to prevent OOM allocation.

    Zero hardcoded clinical thresholds: ``min_wall_thickness_mm`` and ``max_probe_mm`` are
    mandatory caller inputs. Fails closed to ``status = "UNKNOWN"`` with
    ``requires_doctor_confirmation = True`` whenever ``mask_certified=False``, any ray
    exits the CBCT FOV before terminating outside bone, or ``bone_mask`` is empty.
    """
    from .catalog_select import CatalogSelectError, ParametricImplantSpec

    pose = _validate_rigid_pose_lps(implant_pose_lps, name="implant_pose_lps")

    resolved_spec: ParametricImplantSpec | None = None
    if spec is not None:
        if type(spec) is not ParametricImplantSpec:
            raise BoneAuditError(f"spec must be exact ParametricImplantSpec, got {type(spec).__name__}")
        try:
            resolved_spec = ParametricImplantSpec(
                diameter_mm=spec.diameter_mm,
                apical_diameter_mm=spec.apical_diameter_mm,
                length_mm=spec.length_mm,
                collar_height_mm=spec.collar_height_mm,
                platform_diameter_mm=spec.platform_diameter_mm,
                apical_dome_height_mm=spec.apical_dome_height_mm,
                catalog_ref=spec.catalog_ref,
            )
        except CatalogSelectError as exc:
            raise BoneAuditError(f"invalid spec: {exc}") from exc
        d_cor = float(resolved_spec.diameter_mm)
        d_api = float(resolved_spec.apical_diameter_mm)
        length = float(resolved_spec.length_mm)
        if diameter_mm is not None:
            d_chk = _strict_audit_real(diameter_mm, "diameter_mm", allow_zero=False)
            if not math.isclose(d_chk, d_cor, rel_tol=1e-9, abs_tol=1e-9):
                raise BoneAuditError("diameter_mm disagrees with spec.diameter_mm")
        if apical_diameter_mm is not None:
            da_chk = _strict_audit_real(apical_diameter_mm, "apical_diameter_mm", allow_zero=False)
            if not math.isclose(da_chk, d_api, rel_tol=1e-9, abs_tol=1e-9):
                raise BoneAuditError("apical_diameter_mm disagrees with spec.apical_diameter_mm")
        if length_mm is not None:
            l_chk = _strict_audit_real(length_mm, "length_mm", allow_zero=False)
            if not math.isclose(l_chk, length, rel_tol=1e-9, abs_tol=1e-9):
                raise BoneAuditError("length_mm disagrees with spec.length_mm")
        if collar_height_mm is not None:
            c_chk = _strict_audit_real(collar_height_mm, "collar_height_mm", allow_zero=True)
            if not math.isclose(c_chk, float(resolved_spec.collar_height_mm), rel_tol=1e-9, abs_tol=1e-9):
                raise BoneAuditError("collar_height_mm disagrees with spec.collar_height_mm")
        if platform_diameter_mm is not None:
            p_chk = _strict_audit_real(platform_diameter_mm, "platform_diameter_mm", allow_zero=False)
            spec_plat = (
                float(resolved_spec.platform_diameter_mm)
                if resolved_spec.platform_diameter_mm is not None
                else d_cor
            )
            if not math.isclose(p_chk, spec_plat, rel_tol=1e-9, abs_tol=1e-9):
                raise BoneAuditError("platform_diameter_mm disagrees with spec.platform_diameter_mm")
        if apical_dome_height_mm is not None:
            ad_chk = _strict_audit_real(apical_dome_height_mm, "apical_dome_height_mm", allow_zero=True)
            if not math.isclose(ad_chk, float(resolved_spec.apical_dome_height_mm), rel_tol=1e-9, abs_tol=1e-9):
                raise BoneAuditError("apical_dome_height_mm disagrees with spec.apical_dome_height_mm")
    else:
        d_cor = _strict_audit_real(diameter_mm, "diameter_mm", allow_zero=False)
        d_api = _strict_audit_real(apical_diameter_mm, "apical_diameter_mm", allow_zero=False)
        if d_api > d_cor:
            raise BoneAuditError(f"apical_diameter_mm ({d_api}) must be <= diameter_mm ({d_cor})")
        length = _strict_audit_real(length_mm, "length_mm", allow_zero=False)
        collar_h = (
            0.0
            if collar_height_mm is None
            else _strict_audit_real(collar_height_mm, "collar_height_mm", allow_zero=True)
        )
        dome_h = (
            0.0
            if apical_dome_height_mm is None
            else _strict_audit_real(apical_dome_height_mm, "apical_dome_height_mm", allow_zero=True)
        )
        plat_d = (
            None
            if platform_diameter_mm is None
            else _strict_audit_real(platform_diameter_mm, "platform_diameter_mm", allow_zero=False)
        )
        if collar_h > 0.0 or plat_d is not None or dome_h > 0.0:
            try:
                resolved_spec = ParametricImplantSpec(
                    diameter_mm=d_cor,
                    apical_diameter_mm=d_api,
                    length_mm=length,
                    collar_height_mm=collar_h,
                    platform_diameter_mm=plat_d,
                    apical_dome_height_mm=dome_h,
                )
            except CatalogSelectError as exc:
                raise BoneAuditError(f"invalid collar/platform/dome geometry: {exc}") from exc

    min_wall_req = _strict_audit_real(min_wall_thickness_mm, "min_wall_thickness_mm", allow_zero=False)
    max_probe = _strict_audit_real(max_probe_mm, "max_probe_mm", allow_zero=False)
    if max_probe < min_wall_req:
        raise BoneAuditError(
            f"max_probe_mm ({max_probe}) must be >= min_wall_thickness_mm ({min_wall_req})"
        )
    n_ang = _strict_audit_int(
        n_angles, "n_angles", minimum=MIN_ENVELOPE_ANGLES, maximum=MAX_ENVELOPE_ANGLES
    )
    n_dep = _strict_audit_int(
        n_depths, "n_depths", minimum=MIN_ENVELOPE_DEPTHS, maximum=MAX_ENVELOPE_DEPTHS
    )
    step = _strict_audit_real(step_mm, "step_mm", allow_zero=False)
    if step > max_probe:
        raise BoneAuditError(f"step_mm ({step}) must be <= max_probe_mm ({max_probe})")
    step_ratio = max_probe / step
    if not math.isfinite(step_ratio) or step_ratio > float(MAX_ENVELOPE_PROBE_STEPS):
        raise BoneAuditError(
            f"max_probe_mm / step_mm ({step_ratio}) exceeds cap {MAX_ENVELOPE_PROBE_STEPS}"
        )
    if type(mask_certified) is not bool:
        raise BoneAuditError(f"mask_certified must be bool, got {type(mask_certified).__name__}")

    mask_arr, affine = _validate_bone_mask_and_affine(bone_mask, bone_affine)
    col_spacings = np.linalg.norm(affine[:3, :3], axis=0)
    min_vox_spacing = float(np.min(col_spacings))
    if not math.isfinite(min_vox_spacing) or min_vox_spacing <= 0.0:
        raise BoneAuditError("bone_affine has non-positive voxel spacing")

    # Clamp radial step <= 0.5 * min_voxel_spacing_mm so thin high-res CBCT fenestrations cannot be skipped.
    eff_step = min(step, 0.5 * min_vox_spacing)
    if eff_step > max_probe:
        eff_step = max_probe
    validate_envelope_sample_budget(
        max_probe_mm=max_probe,
        step_mm=eff_step,
        n_angles=n_ang,
        n_depths=n_dep,
    )
    angle_sector_ids = tuple(_sector_index_for_angle(i, n_ang) for i in range(n_ang))

    # Build axial depths: uniform band centers plus mandatory interior/boundary coverage for any
    # nonempty profile segment (collar, body, apical dome) left uncovered by coarse n_depths.
    depths_list: list[float] = [((float(i) + 0.5) / float(n_dep)) * length for i in range(n_dep)]
    if resolved_spec is not None:
        hc = float(resolved_spec.collar_height_mm)
        hd = 0.0 if resolved_spec.apical_dome_height_mm is None else float(resolved_spec.apical_dome_height_mm)
        z_dome = length - hd
        extra_depths: list[float] = []
        if hc > 1e-9:
            if not any(z <= 0.5 * hc + 1e-9 for z in depths_list):
                extra_depths.extend((0.0, 0.5 * hc, hc))
            spec_plat = (
                float(resolved_spec.platform_diameter_mm)
                if resolved_spec.platform_diameter_mm is not None
                else d_cor
            )
            if (spec_plat < d_cor - 1e-9 or d_api < d_cor - 1e-9) and not any(
                abs(z - hc) <= 1e-9 for z in depths_list
            ):
                extra_depths.append(hc)
        if z_dome - hc > 1e-9:
            if not any(hc + 1e-9 < z < z_dome - 1e-9 for z in depths_list):
                extra_depths.extend((hc, 0.5 * (hc + z_dome), z_dome))
        if hd > 1e-9:
            if not any(z_dome + 1e-9 < z < length - 1e-9 for z in depths_list):
                extra_depths.extend((z_dome, 0.5 * (z_dome + length), length))
        if extra_depths:
            merged = sorted(depths_list + extra_depths)
            dedup: list[float] = []
            for z in merged:
                if not dedup or (z - dedup[-1]) > 1e-9:
                    dedup.append(z)
            depths_list = dedup
    actual_n_dep = len(depths_list)
    if actual_n_dep > MAX_ENVELOPE_DEPTHS:
        raise BoneAuditError(
            f"effective n_depths ({actual_n_dep}) exceeds cap {MAX_ENVELOPE_DEPTHS}"
        )
    if actual_n_dep != n_dep:
        validate_envelope_sample_budget(
            max_probe_mm=max_probe,
            step_mm=eff_step,
            n_angles=n_ang,
            n_depths=actual_n_dep,
        )
    total_rays = actual_n_dep * n_ang

    if not bool(mask_arr.any()):
        reasons: list[str] = ["bone_mask_empty"]
        if not mask_certified:
            reasons.append("mask_not_certified")
        empty_sectors = []
        for sec_idx, sec_name in enumerate(SECTOR_NAMES):
            sec_ray_count = actual_n_dep * sum(1 for s in angle_sector_ids if s == sec_idx)
            empty_sectors.append(
                PeriImplantSectorAudit(
                    sector=sec_name,
                    ray_count=sec_ray_count,
                    valid_ray_count=0,
                    fov_truncated_rays=0,
                    min_wall_mm=None,
                    mean_wall_mm=None,
                    dehiscence_fraction=None,
                    fenestration_fraction=None,
                    dehiscence_fenestration_fraction=None,
                    below_min_wall_fraction=None,
                    probe_saturated_rays=0,
                )
            )
        return PeriImplantBoneEnvelope(
            status="UNKNOWN",
            sectors=tuple(empty_sectors),
            min_wall_mm=None,
            mean_wall_mm=None,
            dehiscence_fraction=None,
            fenestration_fraction=None,
            dehiscence_fenestration_fraction=None,
            below_min_wall_fraction=None,
            min_wall_thickness_mm=min_wall_req,
            max_probe_mm=max_probe,
            n_angles=n_ang,
            n_depths=actual_n_dep,
            step_mm=eff_step,
            total_rays=total_rays,
            fov_truncated_rays=0,
            probe_saturated_rays=0,
            fov_truncated=False,
            bone_mask_empty=True,
            mask_certified=mask_certified,
            unknown_reasons=tuple(reasons),
        )

    depths = np.asarray(depths_list, dtype=np.float64)
    if resolved_spec is not None:
        radii = np.asarray(
            [resolved_spec.radius_at_depth(float(z)) for z in depths],
            dtype=np.float64,
        )
    else:
        radii = 0.5 * d_cor + 0.5 * (d_api - d_cor) * (depths / length)

    angles = (2.0 * math.pi / float(n_ang)) * np.arange(n_ang, dtype=np.float64)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    # Relative transform local -> voxel ijk eliminates large world translations (SE(3) invariance at ||t|| = 1000 mm).
    linear = affine[:3, :3]
    a_local_to_ijk = np.linalg.solve(linear, pose[:3, :3])
    o_local_to_ijk = np.linalg.solve(linear, pose[:3, 3] - affine[:3, 3])

    # Precompute per-angle radial ray direction in voxel ijk coordinates (shape: n_ang x 3)
    dirs_local = np.stack([cos_a, sin_a, np.zeros(n_ang, dtype=np.float64)], axis=-1)
    dirs_ijk = dirs_local @ a_local_to_ijk.T  # (n_ang, 3)

    # Precompute ray start points on implant surface in voxel ijk coordinates (shape: actual_n_dep x n_ang x 3)
    ox_local = radii[:, None] * cos_a[None, :]
    oy_local = radii[:, None] * sin_a[None, :]
    oz_local = np.broadcast_to(depths[:, None], (actual_n_dep, n_ang))
    starts_local = np.stack([ox_local, oy_local, oz_local], axis=-1)
    starts_ijk = starts_local @ a_local_to_ijk.T + o_local_to_ijk

    walls = np.full((actual_n_dep, n_ang), np.nan, dtype=np.float64)
    truncated = np.zeros((actual_n_dep, n_ang), dtype=bool)
    saturated = np.zeros((actual_n_dep, n_ang), dtype=bool)

    remaining_work_budget = MAX_ENVELOPE_TOTAL_SAMPLES
    for d_idx in range(actual_n_dep):
        for a_idx in range(n_ang):
            is_trunc, wall_mm, is_sat, used_work = _trace_ray_trilinear_exact(
                mask_arr,
                starts_ijk[d_idx, a_idx],
                dirs_ijk[a_idx],
                max_probe,
                remaining_work_budget,
            )
            remaining_work_budget -= used_work
            if remaining_work_budget < 0:
                raise BoneAuditError(
                    f"exact ray cell-traversal work budget exceeded cap {MAX_ENVELOPE_TOTAL_SAMPLES}"
                )
            if is_trunc:
                truncated[d_idx, a_idx] = True
            else:
                walls[d_idx, a_idx] = wall_mm
                if is_sat:
                    saturated[d_idx, a_idx] = True

    # Classify coronal dehiscence vs mid/apical fenestration per azimuth (when azimuth is not FOV-truncated).
    # Sync exposure threshold with min_wall_req so any dehiscence/fenestration always violates min_wall_req.
    exposed_eps = min(_EXPOSED_WALL_EPS_MM, min_wall_req)
    dehiscence = np.zeros((actual_n_dep, n_ang), dtype=bool)
    fenestration = np.zeros((actual_n_dep, n_ang), dtype=bool)
    for a_idx in range(n_ang):
        coronal_open = True
        for d_idx in range(actual_n_dep):
            if truncated[d_idx, a_idx]:
                coronal_open = False
                continue
            w_val = float(walls[d_idx, a_idx])
            exposed = bool(w_val == 0.0 or w_val < exposed_eps)
            if exposed:
                if coronal_open:
                    dehiscence[d_idx, a_idx] = True
                else:
                    fenestration[d_idx, a_idx] = True
            else:
                coronal_open = False

    wall_tol = _WALL_BOUNDARY_TOL_MM * max(1.0, min_wall_req)
    sector_audits: list[PeriImplantSectorAudit] = []
    for sec_idx, sec_name in enumerate(SECTOR_NAMES):
        ang_cols = [i for i, s in enumerate(angle_sector_ids) if s == sec_idx]
        sec_trunc = truncated[:, ang_cols]
        sec_walls = walls[:, ang_cols]
        sec_sat = saturated[:, ang_cols]
        sec_deh = dehiscence[:, ang_cols]
        sec_fen = fenestration[:, ang_cols]
        ray_count = int(sec_trunc.size)
        n_trunc = int(np.count_nonzero(sec_trunc))
        n_sat_sec = int(np.count_nonzero(sec_sat))
        n_valid = ray_count - n_trunc
        if n_trunc > 0:
            sector_audits.append(
                PeriImplantSectorAudit(
                    sector=sec_name,
                    ray_count=ray_count,
                    valid_ray_count=n_valid,
                    fov_truncated_rays=n_trunc,
                    min_wall_mm=None,
                    mean_wall_mm=None,
                    dehiscence_fraction=None,
                    fenestration_fraction=None,
                    dehiscence_fenestration_fraction=None,
                    below_min_wall_fraction=None,
                    probe_saturated_rays=n_sat_sec,
                )
            )
        else:
            deh_f = float(np.count_nonzero(sec_deh) / ray_count)
            fen_f = float(np.count_nonzero(sec_fen) / ray_count)
            df_f = float(np.count_nonzero(sec_deh | sec_fen) / ray_count)
            below_f = float(np.count_nonzero((sec_walls < min_wall_req - wall_tol) | sec_deh | sec_fen) / ray_count)
            sector_audits.append(
                PeriImplantSectorAudit(
                    sector=sec_name,
                    ray_count=ray_count,
                    valid_ray_count=n_valid,
                    fov_truncated_rays=0,
                    min_wall_mm=float(np.min(sec_walls)),
                    mean_wall_mm=float(np.mean(sec_walls)),
                    dehiscence_fraction=deh_f,
                    fenestration_fraction=fen_f,
                    dehiscence_fenestration_fraction=df_f,
                    below_min_wall_fraction=below_f,
                    probe_saturated_rays=n_sat_sec,
                )
            )

    n_trunc_total = int(np.count_nonzero(truncated))
    n_sat_total = int(np.count_nonzero(saturated))
    fov_trunc = n_trunc_total > 0

    unknown_reasons_list: list[str] = []
    if not mask_certified:
        unknown_reasons_list.append("mask_not_certified")
    if fov_trunc:
        unknown_reasons_list.append("fov_truncated")

    if fov_trunc:
        overall_min: float | None = None
        overall_mean: float | None = None
        overall_deh: float | None = None
        overall_fen: float | None = None
        overall_df: float | None = None
        overall_below: float | None = None
    else:
        overall_min = float(np.min(walls))
        overall_mean = float(np.mean(walls))
        overall_deh = float(np.count_nonzero(dehiscence) / total_rays)
        overall_fen = float(np.count_nonzero(fenestration) / total_rays)
        overall_df = float(np.count_nonzero(dehiscence | fenestration) / total_rays)
        overall_below = float(
            np.count_nonzero((walls < min_wall_req - wall_tol) | dehiscence | fenestration) / total_rays
        )

    if unknown_reasons_list:
        status = "UNKNOWN"
    elif (
        overall_min is not None
        and overall_min >= min_wall_req - wall_tol
        and overall_df == 0.0
        and overall_below == 0.0
    ):
        status = "PASS"
    else:
        status = "FAIL"

    return PeriImplantBoneEnvelope(
        status=status,
        sectors=tuple(sector_audits),
        min_wall_mm=overall_min,
        mean_wall_mm=overall_mean,
        dehiscence_fraction=overall_deh,
        fenestration_fraction=overall_fen,
        dehiscence_fenestration_fraction=overall_df,
        below_min_wall_fraction=overall_below,
        min_wall_thickness_mm=min_wall_req,
        max_probe_mm=max_probe,
        n_angles=n_ang,
        n_depths=actual_n_dep,
        step_mm=eff_step,
        total_rays=total_rays,
        fov_truncated_rays=n_trunc_total,
        probe_saturated_rays=n_sat_total,
        fov_truncated=fov_trunc,
        bone_mask_empty=False,
        mask_certified=mask_certified,
        unknown_reasons=tuple(unknown_reasons_list),
    )
