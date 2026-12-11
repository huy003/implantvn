"""Research audits on registered CBCT_LPS label maps.

Ridge cap evidence, FOV refusal and directed error are informed by
dentistry-implant-planner 4934dc0 (MIT, © 2026 Gustavo Formento),
``dentistry/ridge.py``, ``plan_safety.py`` and ``metrics.py``.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real

import numpy as np
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree

from .geom.geometry import _mask_bbox_chunked, _orthonormal, _sample_mask_nearest, _validate_vec3
from .geom.grid import GeometryError, LabelMap, assert_affine_matches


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
