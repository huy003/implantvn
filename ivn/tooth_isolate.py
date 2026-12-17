"""Seeded single-tooth measurements in CBCT_LPS mm for research review.

Arrays are indexed [k,j,i]. The affine maps voxel centres [i,j,k] to LPS.
The first click selects the tooth. Further clicks identify competing teeth
in the same fused label. No snapping to foreground or inferred FDI numbering.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
import math
from numbers import Real
from typing import Any, Callable, List, Optional, Tuple

import numpy as np
from scipy import ndimage as ndi
from scipy.signal import find_peaks

from . import frames
from .fdi_assign import FDI_ORDER
from .geom.grid import LabelMap, assert_affine_matches, validate_voxel_affine
from .mesh_offset import iso_surface, unsigned_distance_to_mesh
from .mesh_ops import mesh_topology_report
from .mesh_selfint import self_intersections
from .seg_post import fill_holes
from .seg_runner import check_cancelled


class ToothIsolationError(ValueError):
    """A click, label or geometric measurement is not usable."""


@dataclass(frozen=True, eq=False)
class ToothIsolation:
    """Voxel volume excludes cavities. Mesh volume measures the closed outer shell.

    The long axis points from the apical end to the coronal end. Both
    endpoints lie on that axis at the extreme mesh projections. The neck
    is a geometric estimate and is absent without evidence of a transition.
    """

    target_fdi: int
    jaw: str
    mask: LabelMap
    vertices_lps: np.ndarray
    faces: np.ndarray
    volume_mm3: float
    mesh_volume_mm3: float
    enclosed_void_mm3: float
    axis_lps: np.ndarray
    apex_lps: np.ndarray
    crown_tip_lps: np.ndarray
    neck_lps: Optional[np.ndarray]
    neck_method: Optional[str]
    n_components: int
    euler_characteristic: int
    self_intersections: int
    mesh_method: str
    status: str = field(default="ESTIMATED", init=False)
    review_status: str = field(default="draft_ai", init=False)
    requires_doctor_confirmation: bool = field(default=True, init=False)


def validate_target(target_fdi: int, jaw: str) -> int:
    if (not isinstance(target_fdi, (int, np.integer)) or isinstance(target_fdi, bool)
            or target_fdi not in FDI_ORDER):
        raise ToothIsolationError("Expected a permanent FDI number")
    if not isinstance(jaw, str) or jaw != ("upper" if target_fdi < 30 else "lower"):
        raise ToothIsolationError("FDI and jaw disagree")
    return int(target_fdi)


def _contains_bool(value, _depth: int = 0) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return True
    if isinstance(value, np.ndarray):
        if value.dtype.kind == "b":
            return True
        if value.dtype == object:
            return any(_contains_bool(item, _depth + 1) for item in value.flat)
        return False
    if _depth >= 8 or isinstance(value, (str, bytes, bytearray, Mapping)):
        return False
    if hasattr(value, "__len__"):
        try:
            iterator = iter(value)
        except TypeError:
            return False
        return any(_contains_bool(item, _depth + 1) for item in iterator)
    return False


def _clicks(seed_lps, affine, shape):
    if _contains_bool(seed_lps):
        raise ToothIsolationError("Expected finite seed_lps of shape (3,) or (N,3)")
    raw = np.asarray(seed_lps)
    if raw.ndim == 1:
        raw = raw[None, :]
    if (raw.ndim != 2 or raw.shape[1] != 3 or not len(raw)
            or raw.dtype.kind not in "iuf" or not np.isfinite(raw).all()):
        raise ToothIsolationError("Expected finite seed_lps of shape (3,) or (N,3)")
    basis, origin = affine[:3, :3], affine[:3, 3]
    ijk = np.linalg.solve(basis, (raw - origin).T).T
    # A click exactly on a voxel face has two candidate centres. Subtracting
    # the LPS origin and solving for IJK can round it to either side after a
    # rigid motion. Reject faces within the floating-point round-trip error.
    scale = np.abs(raw.astype(float)) + np.abs(origin) + np.abs(ijk) @ np.abs(basis.T)
    uncertainty = 16 * np.finfo(float).eps * (scale @ np.abs(np.linalg.inv(basis)).T)
    if np.any(np.abs(ijk - np.floor(ijk) - 0.5) <= uncertainty):
        raise ToothIsolationError("Ambiguous seed on a voxel face")
    kji = np.floor(ijk[:, ::-1] + 0.5)
    if not np.all((kji >= 0) & (kji < shape)):
        raise ToothIsolationError("Seed outside volume")
    if len(np.unique(kji, axis=0)) != len(kji):
        raise ToothIsolationError("Competing seeds occupy the same voxel")
    return raw.astype(float), kji.astype(np.intp)


def _component(mask, seed):
    source = np.zeros_like(mask)
    source[tuple(seed)] = True
    return ndi.binary_propagation(source, mask=mask, structure=ndi.generate_binary_structure(3, 1))


_PARTITION_TIE_RTOL = 128.0 * float(np.finfo(float).eps)
_PARTITION_AMBIG_RTOL = 1e-11


def _site_costs_sq(k, j, i, site, g_norm):
    """Exact normalized squared physical distance (u - s)^T G_norm (u - s)."""
    z, y, x = site
    di = (i - x).astype(np.float64, copy=False)
    dj = (j - y).astype(np.float64, copy=False)
    dk = (k - z).astype(np.float64, copy=False)
    cost = g_norm[0, 0] * (di * di) + g_norm[1, 1] * (dj * dj) + g_norm[2, 2] * (dk * dk)
    g01, g02, g12 = g_norm[0, 1], g_norm[0, 2], g_norm[1, 2]
    if g01 != 0.0 or g02 != 0.0 or g12 != 0.0:
        cost = cost + 2.0 * (g01 * (di * dj) + g02 * (di * dk) + g12 * (dj * dk))
    return cost


def _partition(component, clicks, spacing, cancel_requested, *, metric=None):
    """3-D nearest seed on voxel centres, constrained to the selected component.

    Always evaluates the unified full physical metric G = A^T A in canonical
    voxel-index coordinates (invariant to rigid SE(3) transforms up to
    floating-point rounding, and exact for accepted nonorthogonal shear).
    Ties within floating-point roundoff prefer smaller i, then larger j, then
    smaller k, independent of click order. Near-ties in the narrow safety
    buffer that would alter the target component fail closed.
    """
    sites = clicks[component[tuple(clicks.T)]]
    if len(sites) <= 1:
        return component
    sites = sites[np.lexsort((sites[:, 0], -sites[:, 1], sites[:, 2]))]
    target = int(np.flatnonzero((sites == clicks[0]).all(axis=1))[0]) + 1
    k, j, i = np.nonzero(component)

    if metric is None:
        sp = np.asarray(spacing, dtype=np.float64)
        g = np.diag(sp * sp)
    else:
        g = np.asarray(metric, dtype=np.float64)
        g = 0.5 * (g + g.T)
    g_scale = float(np.max(np.diag(g)))
    if not np.isfinite(g_scale) or g_scale <= 0.0:
        raise ToothIsolationError("Invalid voxel metric")
    g_norm = g / g_scale

    # Pass 1: order-independent global minimum cost per foreground voxel.
    min_cost = np.full(len(k), np.inf, dtype=np.float64)
    for site in sites:
        check_cancelled(cancel_requested)
        cost = _site_costs_sq(k, j, i, site, g_norm)
        np.minimum(min_cost, cost, out=min_cost)

    # Pass 2: assign lowest canonical rank within tie tolerance and within
    # the wider numerical-uncertainty buffer to prevent silent pose flips.
    tie_limit = min_cost * (1.0 + _PARTITION_TIE_RTOL)
    wide_limit = min_cost * (1.0 + _PARTITION_AMBIG_RTOL)
    owner_tie = np.zeros(len(k), dtype=np.intp)
    owner_wide = np.zeros(len(k), dtype=np.intp)
    for rank, site in enumerate(sites, 1):
        check_cancelled(cancel_requested)
        cost = _site_costs_sq(k, j, i, site, g_norm)
        tie_win = (owner_tie == 0) & (cost <= tie_limit)
        owner_tie[tie_win] = rank
        wide_win = (owner_wide == 0) & (cost <= wide_limit)
        owner_wide[wide_win] = rank

    target_tie = owner_tie == target
    target_wide = owner_wide == target
    mask_tie = np.zeros_like(component)
    mask_tie[k, j, i] = target_tie
    comp_tie = _component(mask_tie, clicks[0])
    if not np.array_equal(target_tie, target_wide):
        mask_wide = np.zeros_like(component)
        mask_wide[k, j, i] = target_wide
        comp_wide = _component(mask_wide, clicks[0])
        if not np.array_equal(comp_tie, comp_wide):
            raise ToothIsolationError("Ambiguous competing-seed partition near numerical tie")
    return comp_tie


def _contact_transition(exterior, jaw_labels, bone_id, center, axis, spacing, edges):
    """Fit a step from root-side bone contact to exposed crown on the outer shell.

    This estimates the crest level. The actual CEJ requires separate review.
    Weight by observed samples per bin. Accept only a decrease in contact.
    """
    shell = ndi.binary_dilation(exterior) & ~exterior
    labels = jaw_labels[shell]
    offsets = (np.argwhere(shell)[:, ::-1] - 1) * spacing - center
    heights = offsets @ axis
    n = np.histogram(heights, bins=edges)[0].cumsum().astype(float)
    contacts = np.histogram(heights[labels == bone_id], bins=edges)[0].cumsum().astype(float)
    # Reduction in least-squares error from fitting two separate means.
    valid = (n[:-1] > 0) & (n[:-1] < n[-1])
    splits = np.flatnonzero(valid)
    if not len(splits):
        return None
    left = n[splits]
    right = n[-1] - left
    drop = contacts[splits] / left - (contacts[-1] - contacts[splits]) / right
    gain = left * right * np.maximum(drop, 0.)**2
    if gain.max() <= 0:
        return None
    return center + axis * edges[splits[gain.argmax()] + 1]


def _landmarks(points, vertices, direction, spacing, exterior, jaw_labels, bone_id):
    """Area-profile waist and axial support points, all estimates.

    Use the covariance of the occupied voxel boxes, including each box's
    own variance. Without a bone-contact transition, look for the most
    prominent interior waist on a one-voxel smoothed axial histogram.
    A monotone or single-lobed profile has no identifiable waist. The
    mesh supports along the PCA line describe the overall axial extent,
    including for multi-root teeth.
    """
    center = points.mean(axis=0)
    offset = points - center
    cov = (offset.T @ offset) / len(points) + np.diag(spacing**2 / 12)
    values, vectors = np.linalg.eigh(cov)
    axis = vectors[:, -1]
    eps = 16 * np.finfo(float).eps
    if values[-1] - values[-2] <= eps * values[-1] or abs(axis @ direction) <= eps:
        raise ToothIsolationError("Ambiguous long axis or crown direction")
    if axis @ direction < 0:
        axis = -axis
    support = (vertices - center) @ axis
    ends = np.array([support.min(), support.max()])
    heights = offset @ axis
    step = np.linalg.norm(axis * spacing)
    bins = max(1, int(np.rint((ends[1] - ends[0]) / step)))
    counts, edges = np.histogram(heights, bins=bins, range=tuple(ends))
    neck, method = None, None
    if jaw_labels is not None:
        neck = _contact_transition(exterior, jaw_labels, bone_id, center, axis, spacing, edges)
    if neck is not None:
        method = "bone_contact_transition"
    else:
        profile = ndi.gaussian_filter1d(counts.astype(float), 1, mode="constant")
        valleys, info = find_peaks(-profile, prominence=0)
        if len(valleys):
            index = valleys[info["prominences"].argmax()]
            neck = center + axis * ((edges[index] + edges[index + 1]) / 2)
            method = "axial_profile_waist"
    return axis, center + ends[0]*axis, center + ends[1]*axis, neck, method


def _crown_direction(occlusal_direction_lps, pose, jaw):
    direction = np.array([0., 0., 1. if jaw == "lower" else -1.])
    if occlusal_direction_lps is not None:
        if _contains_bool(occlusal_direction_lps):
            raise ToothIsolationError("Invalid occlusal direction")
        vec = np.asarray(occlusal_direction_lps)
        if vec.shape != (3,) or vec.dtype.kind not in "iuf" or not np.isfinite(vec).all():
            raise ToothIsolationError("Invalid occlusal direction")
        vec_f = vec.astype(float)
        if not np.isfinite(vec_f).all():
            raise ToothIsolationError("Invalid occlusal direction")
        norm = np.linalg.norm(vec_f)
        if not np.isfinite(norm) or not norm:
            raise ToothIsolationError("Invalid occlusal direction")
        direction = pose[:3, :3].T @ (vec_f / norm)
    return direction


def _source(labels, instances, instance_fdi, seed_lps, affine, fdi, jaw):
    if (labels is None) == (instances is None) or (instance_fdi is not None and instances is None):
        raise ToothIsolationError("Supply labels or instances with their FDI mapping")
    data = np.asarray(instances if instances is not None else labels)
    if (data.ndim != 3 or not data.size or data.dtype.kind not in "biu"
            or (data.dtype.kind == "i" and data.min() < 0)):
        raise ToothIsolationError("Expected non-negative integer or boolean 3-D labels")
    seeds, clicks = _clicks(seed_lps, affine, data.shape)
    ids = data[tuple(clicks.T)]
    if not ids.all():
        raise ToothIsolationError("Seed outside tooth mask")
    if instances is not None:
        if instance_fdi is not None and not isinstance(instance_fdi, Mapping):
            raise ToothIsolationError("Expected an instance ID to FDI mapping")
        if data.dtype.kind == "b":
            raise ToothIsolationError("Expected integer instance IDs")
        numbers = [validate_target(int(i) if instance_fdi is None else instance_fdi.get(int(i)), jaw)
                   for i in ids]
        if numbers[0] != fdi:
            raise ToothIsolationError("Selected instance disagrees with target FDI")
    elif data.dtype.kind != "b" and not np.all(ids == (3 if jaw == "upper" else 4)):
        raise ToothIsolationError("Seed does not hit the requested tooth jaw label")

    return data, seeds, clicks, ids[0]


def _select_roi(source, clicks, spacing, cancel_requested, *, metric=None):
    roi = ndi.find_objects(source, max_label=1)[0]
    local = clicks - np.array([s.start for s in roi])
    local = local[source[tuple(clicks.T)]]
    part = _component(source[roi], local[0])
    part = _partition(part, local, spacing, cancel_requested, metric=metric)
    check_cancelled(cancel_requested)
    tight = ndi.find_objects(part, max_label=1)[0]
    box = tuple(slice(r.start+b.start, r.start+b.stop) for r, b in zip(roi, tight))
    if any(s.start == 0 or s.stop == n for s, n in zip(box, source.shape)):
        raise ToothIsolationError("Tooth touches the volume boundary")
    tooth = part[tight]
    if min(tooth.shape) < 2:
        raise ToothIsolationError("Tooth has no resolved 3-D extent")
    return tooth, box


_MAX_SURFACE_SUBVOXELS = 4_000_000


def _surface(padded, spacing, pose, cancel_requested):
    # The collar is known background of the selected component, inside FOV.
    # Subdivide anisotropic axes into physical sub-boxes so lateral EDT never
    # truncates thin roots along a coarse slice axis while keeping isotropic
    # grids at 1x resolution.
    check_cancelled(cancel_requested)
    s_min = float(spacing.min())
    if float(spacing.max()) <= s_min * (1.01 + 1e-12):
        sub = np.ones(3, dtype=np.int64)
    else:
        sub = np.maximum(2, np.ceil(2.0 * spacing / s_min - 1e-12).astype(np.int64))
        total = float(np.prod(np.asarray(padded.shape, dtype=np.float64) * sub))
        if total > _MAX_SURFACE_SUBVOXELS:
            h_cap = 0.5 * s_min * (total / _MAX_SURFACE_SUBVOXELS) ** (1.0 / 3.0)
            sub = np.maximum(1, np.ceil(spacing / h_cap - 1e-9).astype(np.int64))
    grid = padded
    for ax, n in enumerate(sub):
        if n > 1:
            grid = np.repeat(grid, int(n), axis=ax)
    sub_spacing = spacing / sub
    phi = ndi.distance_transform_edt(~grid, sampling=sub_spacing)
    phi -= ndi.distance_transform_edt(grid, sampling=sub_spacing)
    surface = iso_surface(phi, 1., 0.5 - 1.5 * sub)
    check_cancelled(cancel_requested)
    vertices = surface.vertices * sub_spacing
    faces = surface.faces
    vertices_lps = frames.apply(pose, vertices)
    qc = mesh_topology_report(vertices_lps, faces)
    if (not qc.is_closed_manifold or qc.n_components != 1 or qc.euler_characteristic != 2
            or qc.n_zero_area_faces or qc.n_duplicate_vertices or qc.n_index_degenerate_faces
            or not np.isfinite(qc.signed_volume) or qc.signed_volume <= 0):
        raise ToothIsolationError(f"Invalid tooth mesh: components={qc.n_components}, Euler={qc.euler_characteristic}")
    hits = self_intersections(vertices_lps, faces, check_patch=True)[0]
    if hits:
        raise ToothIsolationError("Self-intersecting tooth surface")
    check_cancelled(cancel_requested)

    return vertices, vertices_lps, faces, qc, hits, surface.method


def isolate_tooth(labels=None, affine_lps_mm=None, seed_lps=None, target_fdi=None, *,
                  jaw: str, instances=None, instance_fdi: Optional[Mapping[int, int]] = None,
                  occlusal_direction_lps=None, runner_fn: Optional[Callable] = None,
                  cancel_requested: Optional[Callable[[], bool]] = None) -> ToothIsolation:
    """Select a tooth from one label volume on the CBCT grid.

    Supply either DentalSegmentator labels (upper teeth 3, lower 4), a
    jaw-specific boolean teeth mask, or FDI-coded instances. Opaque instance
    IDs require an explicit ID -> FDI mapping. All clicks must hit teeth of
    this jaw. Only clicks within the selected component compete. A single
    click keeps the whole connected component, which may contain fused
    teeth in a semantic mask. In that case supply neighbouring clicks or
    a runner. A jaw mask alone cannot verify the individual FDI number.

    An optional segmentation runner receives keyword arguments mask
    (LabelMap), seed_lps (N,3), target_fdi, jaw and cancel_requested. It
    must return a same-grid LabelMap refining the source. It may capture
    the corresponding CBCT in its closure. The axis points apex to crown.
    The default assumes increasing k is superior in the acquisition frame.
    Supply the occlusal direction in LPS for other acquisitions.
    """
    check_cancelled(cancel_requested)
    fdi = validate_target(target_fdi, jaw)
    affine = validate_voxel_affine(affine_lps_mm)
    spacing = np.linalg.norm(affine[:3, :3], axis=0)
    pose = affine.copy()
    pose[:3, :3] /= spacing
    frames.assert_rigid(pose, tol=1e-3, name="tooth grid orientation")
    direction = _crown_direction(occlusal_direction_lps, pose, jaw)
    data, seeds, clicks, label_id = _source(labels, instances, instance_fdi, seed_lps, affine, fdi, jaw)
    source = data == label_id
    check_cancelled(cancel_requested)
    if runner_fn is not None:
        source.setflags(write=False)
        result = runner_fn(mask=LabelMap(source, affine), seed_lps=seeds, target_fdi=fdi,
                           jaw=jaw, cancel_requested=cancel_requested)
        check_cancelled(cancel_requested)
        if not isinstance(result, LabelMap) or result.shape != source.shape:
            raise ToothIsolationError("Runner must return a same-grid LabelMap")
        assert_affine_matches(result.affine, affine, "tooth runner")
        if not result.data[tuple(clicks[0])] or np.any(result.data & (data != label_id)):
            raise ToothIsolationError("Runner lost the seed or exceeded the source mask")
        source = result.data

    metric = affine[:3, :3].T @ affine[:3, :3]
    tooth, box = _select_roi(source, clicks, spacing, cancel_requested, metric=metric)
    # Extract only the outer surface. Keep any sealed cavities in the raw
    # mask, PCA and voxel count. Match 6-connected exterior background to the
    # grid-edge surface extractor so 18/26-diagonal cavities cannot detach.
    roi_affine = affine.copy()
    roi_affine[:3, 3] = frames.apply(affine, [s.start for s in box[::-1]])[0]
    exterior, voids = fill_holes(LabelMap(tooth, roi_affine), "tooth", structure_role="support",
                                 background_connectivity=6)
    if np.any(exterior.data & ~tooth & (data[box] != 0)):
        raise ToothIsolationError("Tooth envelope encloses another label")
    pose[:3, 3] = roi_affine[:3, 3]
    frames.assert_rigid(pose, tol=1e-3, name="tooth ROI")
    padded = np.pad(exterior.data.T, 1)
    vertices, vertices_lps, faces, qc, hits, method = _surface(padded, spacing, pose, cancel_requested)
    points = np.argwhere(tooth)[:, ::-1] * spacing
    jaw_labels = None
    if labels is not None and data.dtype.kind != "b":
        jaw_labels = data[tuple(slice(s.start-1, s.stop+1) for s in box)]
    axis, apex, tip, neck, neck_method = _landmarks(
        points, vertices, direction, spacing, padded.T, jaw_labels, 1 if jaw == "upper" else 2)
    mask = np.zeros(data.shape, dtype=bool)
    mask[box] = tooth
    mask.setflags(write=False)
    vertices_lps.setflags(write=False)
    faces.setflags(write=False)
    check_cancelled(cancel_requested)
    return ToothIsolation(
        target_fdi=fdi, jaw=jaw, mask=LabelMap(mask, affine), vertices_lps=vertices_lps, faces=faces,
        volume_mm3=float(len(points) * abs(np.linalg.det(affine[:3, :3]))),
        mesh_volume_mm3=qc.signed_volume, enclosed_void_mm3=voids.volume_added_mm3,
        axis_lps=pose[:3, :3] @ axis, apex_lps=frames.apply(pose, apex)[0],
        crown_tip_lps=frames.apply(pose, tip)[0],
        neck_lps=None if neck is None else frames.apply(pose, neck)[0], neck_method=neck_method,
        n_components=qc.n_components, euler_characteristic=qc.euler_characteristic,
        self_intersections=hits, mesh_method=method,
    )


# =============================================================================
# V2-90 (BSP-M8): Isolated Die Insertion Axis Undercut & Margin Smoothness QC
# =============================================================================

_MAX_MARGIN_LOOP_VERTICES: int = 1024
_MAX_DIE_MESH_LIST_ROWS: int = 500_000
_MAX_DIE_FINITE_MAGNITUDE: float = 1e50
_DIE_UNDERCUT_NORMAL_TOL: float = 1e-6
_DIE_BASE_NORMAL_COS_MIN: float = 0.999
_DIE_MARGIN_PLANE_EPS_MM: float = 1e-5
_DIE_AREA_EPS_MM2: float = 1e-12
_DIE_EDGE_EPS_MM: float = 1e-9

_ISOLATED_DIE_QC_FIELDS = frozenset(
    {
        "max_undercut_area_fraction",
        "max_margin_turn_deg",
        "evaluated_face_count",
        "undercut_face_count",
        "evaluated_surface_area_mm2",
        "undercut_area_mm2",
        "undercut_area_fraction",
        "margin_vertex_count",
        "margin_length_mm",
        "max_margin_turn_deg_measured",
        "mean_margin_turn_deg_measured",
        "undercut_ok",
        "margin_smoothness_ok",
        "overall_status",
        "failed_checks",
        "status",
        "review_status",
        "requires_doctor_confirmation",
    }
)


def _die_is_bool(value: Any) -> bool:
    return isinstance(value, (bool, np.bool_))


def _die_strict_real(
    value: Any,
    label: str,
    *,
    min_val: Optional[float] = None,
    max_val: Optional[float] = None,
    strict_min: bool = False,
) -> float:
    if _die_is_bool(value) or not isinstance(value, Real):
        raise ToothIsolationError(f"{label} must be a finite real number")
    try:
        out = float(value)
    except (OverflowError, ValueError, TypeError) as exc:
        raise ToothIsolationError(f"{label} cannot be converted to finite float") from exc
    if not math.isfinite(out) or abs(out) > _MAX_DIE_FINITE_MAGNITUDE:
        raise ToothIsolationError(f"{label} must be finite and within safe numeric bounds")
    if min_val is not None:
        if (strict_min and out <= min_val) or (not strict_min and out < min_val):
            raise ToothIsolationError(f"{label} is below minimum bound")
    if max_val is not None and out > max_val:
        raise ToothIsolationError(f"{label} exceeds maximum bound")
    return 0.0 if out == 0.0 else out


def _die_reject_nested_bools(obj: Any, label: str, *, depth: int = 0, max_depth: int = 8) -> None:
    if depth > max_depth:
        raise ToothIsolationError(f"{label} nested too deeply")
    if _die_is_bool(obj):
        raise ToothIsolationError(f"{label} must not contain bool values")
    if isinstance(obj, np.ndarray):
        if obj.dtype.kind == "b":
            raise ToothIsolationError(f"{label} must not have bool dtype")
        if obj.dtype == object:
            if obj.size > _MAX_DIE_MESH_LIST_ROWS * 3:
                raise ToothIsolationError(f"{label} exceeds safe element bound")
            for item in obj.flat:
                _die_reject_nested_bools(item, label, depth=depth + 1, max_depth=max_depth)
        return
    if isinstance(obj, (str, bytes, bytearray, Mapping)):
        raise ToothIsolationError(f"{label} must be a numeric sequence")
    if isinstance(obj, Iterable):
        count = 0
        for item in obj:
            count += 1
            if count > _MAX_DIE_MESH_LIST_ROWS:
                raise ToothIsolationError(f"{label} exceeds safe iteration bound")
            _die_reject_nested_bools(item, label, depth=depth + 1, max_depth=max_depth)


def _die_vec3(value: Any, label: str) -> Tuple[float, float, float]:
    if isinstance(value, (str, bytes, bytearray, Mapping)) or not isinstance(value, Iterable):
        raise ToothIsolationError(f"{label} must be a 3-element numeric vector")
    if isinstance(value, np.ndarray):
        if value.dtype.kind == "b":
            raise ToothIsolationError(f"{label} must not contain bool values")
        if value.ndim != 1 or value.shape[0] != 3:
            raise ToothIsolationError(f"{label} must have shape (3,)")
        items = list(value)
    else:
        items = []
        for idx, item in enumerate(value):
            if idx >= 3:
                raise ToothIsolationError(f"{label} must have exactly 3 elements")
            items.append(item)
        if len(items) != 3:
            raise ToothIsolationError(f"{label} must have exactly 3 elements")
    coords: List[float] = []
    for item in items:
        if isinstance(item, (Iterable, np.ndarray)) and not isinstance(item, (str, bytes, bytearray)):
            raise ToothIsolationError(f"{label} must be a flat 3-element vector")
        coords.append(_die_strict_real(item, label))
    return (coords[0], coords[1], coords[2])


def _die_unit_vec3(value: Any, label: str) -> np.ndarray:
    vec = np.asarray(_die_vec3(value, label), dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        norm = float(np.linalg.norm(vec))
        if not math.isfinite(norm) or norm <= 0.0:
            raise ToothIsolationError(f"{label} must be a non-zero finite vector")
        unit = vec / norm
    if not np.all(np.isfinite(unit)):
        raise ToothIsolationError(f"{label} normalization produced non-finite values")
    return unit


def _validate_die_mesh(vertices_lps: Any, faces: Any) -> Tuple[np.ndarray, np.ndarray]:
    if isinstance(vertices_lps, (str, bytes, bytearray, Mapping)) or not isinstance(vertices_lps, Iterable):
        raise ToothIsolationError("die_vertices_lps must be a (N, 3) numeric array")
    if isinstance(faces, (str, bytes, bytearray, Mapping)) or not isinstance(faces, Iterable):
        raise ToothIsolationError("die_faces must be a (M, 3) integer array")

    if isinstance(vertices_lps, np.ndarray):
        if vertices_lps.dtype.kind == "b":
            raise ToothIsolationError("die_vertices_lps must not have bool dtype")
        if vertices_lps.dtype == object:
            _die_reject_nested_bools(vertices_lps, "die_vertices_lps")
        elif vertices_lps.dtype.kind not in ("i", "u", "f"):
            raise ToothIsolationError("die_vertices_lps must have real numeric dtype")
        if vertices_lps.ndim != 2 or vertices_lps.shape[1] != 3:
            raise ToothIsolationError("die_vertices_lps must have shape (N, 3)")
        try:
            v = np.asarray(vertices_lps, dtype=np.float64)
        except (OverflowError, ValueError, TypeError) as exc:
            raise ToothIsolationError("die_vertices_lps cannot be converted to float64") from exc
    else:
        rows_v: List[Tuple[float, float, float]] = []
        for idx, row in enumerate(vertices_lps):
            if idx >= _MAX_DIE_MESH_LIST_ROWS:
                raise ToothIsolationError("die_vertices_lps exceeds safe row bound")
            rows_v.append(_die_vec3(row, "die_vertices_lps"))
        v = np.asarray(rows_v, dtype=np.float64).reshape(-1, 3)

    if v.ndim != 2 or v.shape[1] != 3 or len(v) < 4:
        raise ToothIsolationError("die_vertices_lps must contain at least 4 vertices of shape (N, 3)")
    if not np.all(np.isfinite(v)) or float(np.max(np.abs(v))) > _MAX_DIE_FINITE_MAGNITUDE:
        raise ToothIsolationError("die_vertices_lps contains non-finite or out-of-range coordinates")

    nv = len(v)
    if isinstance(faces, np.ndarray):
        if faces.dtype.kind == "b":
            raise ToothIsolationError("die_faces must not have bool dtype")
        if faces.dtype == object:
            _die_reject_nested_bools(faces, "die_faces")
            if faces.ndim != 2 or faces.shape[1] != 3:
                raise ToothIsolationError("die_faces must have shape (M, 3)")
            rows_f: List[Tuple[int, int, int]] = []
            for row in faces:
                tri: List[int] = []
                for elem in row:
                    if _die_is_bool(elem) or not isinstance(elem, (int, np.integer)):
                        raise ToothIsolationError("die_faces indices must be strict integers")
                    ival = int(elem)
                    if ival < 0 or ival >= nv:
                        raise ToothIsolationError("die_faces index out of range")
                    tri.append(ival)
                rows_f.append((tri[0], tri[1], tri[2]))
            f = np.asarray(rows_f, dtype=np.int64).reshape(-1, 3)
        else:
            if not np.issubdtype(faces.dtype, np.integer):
                raise ToothIsolationError("die_faces must have integer dtype")
            if faces.ndim != 2 or faces.shape[1] != 3:
                raise ToothIsolationError("die_faces must have shape (M, 3)")
            try:
                f = np.asarray(faces, dtype=np.int64)
            except (OverflowError, ValueError, TypeError) as exc:
                raise ToothIsolationError("die_faces cannot be converted to int64") from exc
    else:
        rows_f = []
        for idx, row in enumerate(faces):
            if idx >= _MAX_DIE_MESH_LIST_ROWS:
                raise ToothIsolationError("die_faces exceeds safe row bound")
            if isinstance(row, (str, bytes, bytearray, Mapping)) or not isinstance(row, Iterable):
                raise ToothIsolationError("die_faces rows must be 3-element integer sequences")
            tri = []
            for j, elem in enumerate(row):
                if j >= 3:
                    raise ToothIsolationError("die_faces rows must have exactly 3 indices")
                if _die_is_bool(elem) or not isinstance(elem, (int, np.integer)):
                    raise ToothIsolationError("die_faces indices must be strict integers")
                try:
                    ival = int(elem)
                except (OverflowError, ValueError, TypeError) as exc:
                    raise ToothIsolationError("die_faces index overflow") from exc
                if ival < 0 or ival >= nv:
                    raise ToothIsolationError("die_faces index out of range")
                tri.append(ival)
            if len(tri) != 3:
                raise ToothIsolationError("die_faces rows must have exactly 3 indices")
            rows_f.append((tri[0], tri[1], tri[2]))
        f = np.asarray(rows_f, dtype=np.int64).reshape(-1, 3)

    if f.ndim != 2 or f.shape[1] != 3 or len(f) < 4:
        raise ToothIsolationError("die_faces must contain at least 4 triangles of shape (M, 3)")
    if int(f.min()) < 0 or int(f.max()) >= nv:
        raise ToothIsolationError("die_faces contains out-of-bounds vertex indices")
    return v, f


def _validate_margin_loop(margin_loop_lps: Any) -> np.ndarray:
    if isinstance(margin_loop_lps, (str, bytes, bytearray, Mapping)) or not isinstance(margin_loop_lps, Iterable):
        raise ToothIsolationError("margin_loop_lps must be a (K, 3) closed polyline")
    if isinstance(margin_loop_lps, np.ndarray):
        if margin_loop_lps.dtype.kind == "b":
            raise ToothIsolationError("margin_loop_lps must not have bool dtype")
        if margin_loop_lps.dtype == object:
            _die_reject_nested_bools(margin_loop_lps, "margin_loop_lps")
        elif margin_loop_lps.dtype.kind not in ("i", "u", "f"):
            raise ToothIsolationError("margin_loop_lps must have real numeric dtype")
        if margin_loop_lps.ndim != 2 or margin_loop_lps.shape[1] != 3:
            raise ToothIsolationError("margin_loop_lps must have shape (K, 3)")
        if len(margin_loop_lps) > _MAX_MARGIN_LOOP_VERTICES:
            raise ToothIsolationError(f"margin_loop_lps exceeds cap ({_MAX_MARGIN_LOOP_VERTICES})")
        try:
            pts = np.asarray(margin_loop_lps, dtype=np.float64)
        except (OverflowError, ValueError, TypeError) as exc:
            raise ToothIsolationError("margin_loop_lps cannot be converted to float64") from exc
    else:
        rows: List[Tuple[float, float, float]] = []
        for idx, row in enumerate(margin_loop_lps):
            if idx >= _MAX_MARGIN_LOOP_VERTICES:
                raise ToothIsolationError(f"margin_loop_lps exceeds cap ({_MAX_MARGIN_LOOP_VERTICES})")
            rows.append(_die_vec3(row, "margin_loop_lps"))
        pts = np.asarray(rows, dtype=np.float64).reshape(-1, 3)

    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 3:
        raise ToothIsolationError("margin_loop_lps must contain at least 3 vertices of shape (K, 3)")
    if not np.all(np.isfinite(pts)) or float(np.max(np.abs(pts))) > _MAX_DIE_FINITE_MAGNITUDE:
        raise ToothIsolationError("margin_loop_lps contains non-finite or out-of-range coordinates")
    return pts


def _plane_basis(axis_unit: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    k = int(np.argmin(np.abs(axis_unit)))
    ek = np.zeros(3, dtype=np.float64)
    ek[k] = 1.0
    u1 = ek - float(ek @ axis_unit) * axis_unit
    u1 = u1 / float(np.linalg.norm(u1))
    u2 = np.cross(axis_unit, u1)
    u2 = u2 / float(np.linalg.norm(u2))
    return u1, u2


def _segments_intersect_2d(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    d: np.ndarray,
    tol_len: float,
) -> bool:
    """Exact 2D closed-segment intersection check (proper crossings, touches, collinear overlaps)."""
    ab = b - a
    cd = d - c
    o1 = float(ab[0] * (c[1] - a[1]) - ab[1] * (c[0] - a[0]))
    o2 = float(ab[0] * (d[1] - a[1]) - ab[1] * (d[0] - a[0]))
    o3 = float(cd[0] * (a[1] - c[1]) - cd[1] * (a[0] - c[0]))
    o4 = float(cd[0] * (b[1] - c[1]) - cd[1] * (b[0] - c[0]))

    len_ab = float(math.hypot(float(ab[0]), float(ab[1])))
    len_cd = float(math.hypot(float(cd[0]), float(cd[1])))
    eps_ab = 1e-12 * max(len_ab * max(len_ab, len_cd), 1.0)
    eps_cd = 1e-12 * max(len_cd * max(len_ab, len_cd), 1.0)

    if ((o1 > eps_ab and o2 < -eps_ab) or (o1 < -eps_ab and o2 > eps_ab)) and (
        (o3 > eps_cd and o4 < -eps_cd) or (o3 < -eps_cd and o4 > eps_cd)
    ):
        return True

    def _on_seg(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> bool:
        return (
            min(float(p[0]), float(q[0])) - tol_len <= float(r[0]) <= max(float(p[0]), float(q[0])) + tol_len
            and min(float(p[1]), float(q[1])) - tol_len <= float(r[1]) <= max(float(p[1]), float(q[1])) + tol_len
        )

    if abs(o1) <= eps_ab and _on_seg(a, b, c):
        return True
    if abs(o2) <= eps_ab and _on_seg(a, b, d):
        return True
    if abs(o3) <= eps_cd and _on_seg(c, d, a):
        return True
    if abs(o4) <= eps_cd and _on_seg(c, d, b):
        return True
    return False


def _points_in_loop_2d(pts_2d: np.ndarray, loop_2d: np.ndarray, tol: float) -> np.ndarray:
    """Exact SO(2)/SE(3)-invariant 2D winding-number point-in-simple-loop test (boundary counts as inside)."""
    p = np.asarray(pts_2d, dtype=np.float64)
    n_pts = len(p)
    out = np.zeros(n_pts, dtype=bool)
    if n_pts == 0 or len(loop_2d) < 3:
        return out
    seg_a = loop_2d
    seg_b = np.roll(loop_2d, -1, axis=0)
    seg_ab = seg_b - seg_a
    seg_ab2 = np.sum(seg_ab * seg_ab, axis=1)
    tol2 = float(tol) * float(tol)
    chunk = 512
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for s0 in range(0, n_pts, chunk):
            s1 = min(s0 + chunk, n_pts)
            q = p[s0:s1]  # (B, 2)
            aq = q[:, None, :] - seg_a[None, :, :]
            t_seg = np.clip(
                np.sum(aq * seg_ab[None, :, :], axis=2) / np.where(seg_ab2 > 0.0, seg_ab2, 1.0)[None, :],
                0.0,
                1.0,
            )
            closest = seg_a[None, :, :] + t_seg[:, :, None] * seg_ab[None, :, :]
            d2 = np.sum((q[:, None, :] - closest) ** 2, axis=2)
            on_bdry = np.min(d2, axis=1) <= tol2
            ua = seg_a[None, :, :] - q[:, None, :]
            ub = seg_b[None, :, :] - q[:, None, :]
            cross2 = ua[:, :, 0] * ub[:, :, 1] - ua[:, :, 1] * ub[:, :, 0]
            dot2 = ua[:, :, 0] * ub[:, :, 0] + ua[:, :, 1] * ub[:, :, 1]
            wind = np.sum(np.arctan2(cross2, dot2), axis=1)
            out[s0:s1] = on_bdry | (np.abs(wind) > math.pi)
    return out


def _validate_simple_2d_loop(pts_2d: np.ndarray) -> None:
    """Reject zero-length projected edges, collinear collapse, 180-deg foldbacks, and self-intersections."""
    k = len(pts_2d)
    nxt = np.roll(pts_2d, -1, axis=0)
    edges = nxt - pts_2d
    elens = np.linalg.norm(edges, axis=1)
    if not np.all(np.isfinite(elens)) or float(elens.min()) <= _DIE_EDGE_EPS_MM:
        raise ToothIsolationError("margin_loop_lps has a zero-length edge perpendicular to draw_axis_lps")

    # Non-zero enclosed area in the plane perpendicular to draw_axis_lps
    c = pts_2d.mean(axis=0)
    p = pts_2d - c
    pn = np.roll(p, -1, axis=0)
    signed_area = float(0.5 * np.sum(p[:, 0] * pn[:, 1] - p[:, 1] * pn[:, 0]))
    if not math.isfinite(signed_area) or abs(signed_area) <= _DIE_EDGE_EPS_MM:
        raise ToothIsolationError("margin_loop_lps collapses to zero projected area perpendicular to draw_axis_lps")

    # Reject adjacent 180-deg backtrack foldbacks where consecutive edges overlap
    dirs = edges / elens[:, None]
    prev_dirs = np.roll(dirs, 1, axis=0)
    adj_dot = np.einsum("ij,ij->i", prev_dirs, dirs)
    if np.any(adj_dot <= -1.0 + 1e-9):
        raise ToothIsolationError("margin_loop_lps contains an overlapping 180-degree foldback edge")

    # Check all non-adjacent edge pairs for 2D crossing / touching self-intersection
    seg_min_x = np.minimum(pts_2d[:, 0], nxt[:, 0])
    seg_max_x = np.maximum(pts_2d[:, 0], nxt[:, 0])
    seg_min_y = np.minimum(pts_2d[:, 1], nxt[:, 1])
    seg_max_y = np.maximum(pts_2d[:, 1], nxt[:, 1])
    tol_len = 1e-11 * max(float(elens.max()), 1.0)

    for i in range(k):
        j_start = i + 2
        j_end = k - 1 if i == 0 else k
        if j_start >= j_end:
            continue
        ax0, ax1 = float(seg_min_x[i]) - tol_len, float(seg_max_x[i]) + tol_len
        ay0, ay1 = float(seg_min_y[i]) - tol_len, float(seg_max_y[i]) + tol_len
        overlap = (
            (seg_min_x[j_start:j_end] <= ax1)
            & (seg_max_x[j_start:j_end] >= ax0)
            & (seg_min_y[j_start:j_end] <= ay1)
            & (seg_max_y[j_start:j_end] >= ay0)
        )
        if not np.any(overlap):
            continue
        a_pt = pts_2d[i]
        b_pt = nxt[i]
        for rel_j in np.flatnonzero(overlap):
            j = j_start + int(rel_j)
            if _segments_intersect_2d(a_pt, b_pt, pts_2d[j], nxt[j], tol_len):
                raise ToothIsolationError("margin_loop_lps is self-intersecting")


@dataclass(frozen=True)
class IsolatedDieInsertionQC:
    """Tamper-proof SE(3)-invariant QC report for an isolated tooth die's draw axis and margin loop."""

    max_undercut_area_fraction: float
    max_margin_turn_deg: float
    evaluated_face_count: int
    undercut_face_count: int
    evaluated_surface_area_mm2: float
    undercut_area_mm2: float
    undercut_area_fraction: float
    margin_vertex_count: int
    margin_length_mm: float
    max_margin_turn_deg_measured: float
    mean_margin_turn_deg_measured: float
    undercut_ok: bool
    margin_smoothness_ok: bool
    overall_status: str
    failed_checks: Tuple[str, ...]
    status: str = "ESTIMATED"
    review_status: str = "draft_ai"
    requires_doctor_confirmation: bool = True

    def __post_init__(self) -> None:
        IsolatedDieInsertionQC.validate(self)

    def validate(self) -> None:
        if type(self) is not IsolatedDieInsertionQC:
            raise ToothIsolationError("IsolatedDieInsertionQC subclasses are forbidden")
        if set(self.__dict__.keys()) != _ISOLATED_DIE_QC_FIELDS:
            raise ToothIsolationError("IsolatedDieInsertionQC contains unexpected or missing attributes")

        if type(self.status) is not str or self.status != "ESTIMATED":
            raise ToothIsolationError("IsolatedDieInsertionQC.status must be 'ESTIMATED'")
        if type(self.review_status) is not str or self.review_status != "draft_ai":
            raise ToothIsolationError("IsolatedDieInsertionQC.review_status must be 'draft_ai'")
        if self.requires_doctor_confirmation is not True:
            raise ToothIsolationError("IsolatedDieInsertionQC.requires_doctor_confirmation must be True")

        for bfield in ("undercut_ok", "margin_smoothness_ok"):
            if type(getattr(self, bfield)) is not bool:
                raise ToothIsolationError(f"IsolatedDieInsertionQC.{bfield} must be a strict bool")

        for ifield in ("evaluated_face_count", "undercut_face_count", "margin_vertex_count"):
            val = getattr(self, ifield)
            if type(val) is not int or val < 0:
                raise ToothIsolationError(f"IsolatedDieInsertionQC.{ifield} must be a non-negative int")

        if self.evaluated_face_count < 1 or self.undercut_face_count > self.evaluated_face_count:
            raise ToothIsolationError("Invalid die face counts")
        if self.margin_vertex_count < 3 or self.margin_vertex_count > _MAX_MARGIN_LOOP_VERTICES:
            raise ToothIsolationError("Invalid margin_vertex_count")

        for ffield in (
            "max_undercut_area_fraction",
            "max_margin_turn_deg",
            "evaluated_surface_area_mm2",
            "undercut_area_mm2",
            "undercut_area_fraction",
            "margin_length_mm",
            "max_margin_turn_deg_measured",
            "mean_margin_turn_deg_measured",
        ):
            val = getattr(self, ffield)
            if type(val) is not float or not math.isfinite(val) or abs(val) > _MAX_DIE_FINITE_MAGNITUDE:
                raise ToothIsolationError(f"IsolatedDieInsertionQC.{ffield} must be a finite float")

        if not (0.0 <= self.max_undercut_area_fraction <= 1.0):
            raise ToothIsolationError("max_undercut_area_fraction must be in [0, 1]")
        if not (0.0 < self.max_margin_turn_deg <= 180.0):
            raise ToothIsolationError("max_margin_turn_deg must be in (0, 180]")
        if self.evaluated_surface_area_mm2 <= 0.0:
            raise ToothIsolationError("evaluated_surface_area_mm2 must be positive")
        if self.undercut_area_mm2 < 0.0 or self.undercut_area_mm2 > self.evaluated_surface_area_mm2 * (1.0 + 1e-12):
            raise ToothIsolationError("undercut_area_mm2 out of [0, evaluated_surface_area_mm2]")
        if self.undercut_face_count == 0 and self.undercut_area_mm2 != 0.0:
            raise ToothIsolationError("undercut_area_mm2 must be 0 when undercut_face_count is 0")
        if self.undercut_face_count > 0 and self.undercut_area_mm2 <= 0.0:
            raise ToothIsolationError("undercut_area_mm2 must be positive when undercut_face_count > 0")
        if self.undercut_face_count == self.evaluated_face_count:
            if abs(self.undercut_area_mm2 - self.evaluated_surface_area_mm2) > 1e-6 * self.evaluated_surface_area_mm2 + 1e-9:
                raise ToothIsolationError("undercut_area_mm2 must equal evaluated_surface_area_mm2 when all faces are undercut")

        expected_frac = self.undercut_area_mm2 / self.evaluated_surface_area_mm2
        if not math.isfinite(expected_frac) or abs(self.undercut_area_fraction - expected_frac) > 1e-12:
            raise ToothIsolationError("undercut_area_fraction disagrees with undercut_area_mm2 / evaluated_surface_area_mm2")
        if not (0.0 <= self.undercut_area_fraction <= 1.0 + 1e-12):
            raise ToothIsolationError("undercut_area_fraction out of [0, 1]")

        if self.margin_length_mm <= 0.0:
            raise ToothIsolationError("margin_length_mm must be positive")
        if not (0.0 <= self.mean_margin_turn_deg_measured <= self.max_margin_turn_deg_measured <= 180.0):
            raise ToothIsolationError("Margin turn degree statistics are inconsistent")
        # Fenchel's theorem: total exterior turn of any closed space polygon >= 360 deg.
        if self.mean_margin_turn_deg_measured * self.margin_vertex_count < 360.0 - 1e-5:
            raise ToothIsolationError("Margin turn degree sum violates Fenchel closed-curve lower bound")

        exp_undercut_ok = self.undercut_area_fraction <= self.max_undercut_area_fraction
        exp_margin_ok = self.max_margin_turn_deg_measured <= self.max_margin_turn_deg
        if self.undercut_ok != exp_undercut_ok:
            raise ToothIsolationError("undercut_ok disagrees with undercut_area_fraction vs threshold")
        if self.margin_smoothness_ok != exp_margin_ok:
            raise ToothIsolationError("margin_smoothness_ok disagrees with max_margin_turn_deg_measured vs threshold")

        expected_failed: List[str] = []
        if not exp_undercut_ok:
            expected_failed.append("undercut")
        if not exp_margin_ok:
            expected_failed.append("margin_smoothness")
        if (
            type(self.failed_checks) is not tuple
            or not all(type(x) is str for x in self.failed_checks)
            or self.failed_checks != tuple(expected_failed)
        ):
            raise ToothIsolationError("failed_checks disagrees with sub-check verdicts")
        exp_overall = "PASS" if not expected_failed else "FAIL"
        if type(self.overall_status) is not str or self.overall_status != exp_overall:
            raise ToothIsolationError("overall_status disagrees with failed_checks")


def evaluate_isolated_die_insertion_qc(
    die_vertices_lps: Any,
    die_faces: Any,
    *,
    draw_axis_lps: Any,
    margin_loop_lps: Any,
    max_undercut_area_fraction: float,
    max_margin_turn_deg: float,
) -> IsolatedDieInsertionQC:
    """Evaluate SE(3)-1000mm invariant axial undercut area fraction & closed margin-loop smoothness.

    Quantifies axial undercut faces (``dot(face_normal, draw_axis) < -tol``) strictly above the
    margin plane while excluding the flat apical base, and verifies closed margin-loop smoothness
    (``max_margin_turn_deg``) while rejecting self-intersecting or zero-edge trim loops.
    """
    max_frac = _die_strict_real(
        max_undercut_area_fraction,
        "max_undercut_area_fraction",
        min_val=0.0,
        max_val=1.0,
    )
    max_turn = _die_strict_real(
        max_margin_turn_deg,
        "max_margin_turn_deg",
        min_val=0.0,
        max_val=180.0,
        strict_min=True,
    )
    a_hat = _die_unit_vec3(draw_axis_lps, "draw_axis_lps")
    v_lps, f = _validate_die_mesh(die_vertices_lps, die_faces)
    loop_lps = _validate_margin_loop(margin_loop_lps)

    # Validate 3D margin loop edge lengths before two-pass arc-length centering (SE(3) 1000 mm invariant)
    loop_next = np.roll(loop_lps, -1, axis=0)
    edges_3d = loop_next - loop_lps
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        edge_lens_3d = np.linalg.norm(edges_3d, axis=1)
    if not np.all(np.isfinite(edge_lens_3d)) or float(edge_lens_3d.min()) <= _DIE_EDGE_EPS_MM:
        raise ToothIsolationError("margin_loop_lps contains zero-length or non-finite edges")
    margin_length_mm = float(edge_lens_3d.sum())
    if not math.isfinite(margin_length_mm) or margin_length_mm <= 0.0:
        raise ToothIsolationError("margin_loop_lps has invalid perimeter length")

    # Two-pass arc-length weighted centroid cancels SE(3) 1000 mm translation drift
    weights = edge_lens_3d / margin_length_mm
    mids = 0.5 * (loop_lps + loop_next)
    c0 = weights @ mids
    m_origin = c0 + weights @ (mids - c0[None, :])
    if not np.all(np.isfinite(m_origin)):
        raise ToothIsolationError("Non-finite margin loop centroid")

    v_rel = v_lps - m_origin[None, :]
    loop_rel = loop_lps - m_origin[None, :]
    if (
        not np.all(np.isfinite(v_rel))
        or not np.all(np.isfinite(loop_rel))
        or float(np.max(np.abs(v_rel))) > _MAX_DIE_FINITE_MAGNITUDE
        or float(np.max(np.abs(loop_rel))) > _MAX_DIE_FINITE_MAGNITUDE
    ):
        raise ToothIsolationError("Shifted die/margin coordinates overflowed safe bounds")

    # Validate closed outward-oriented manifold die mesh
    try:
        topo = mesh_topology_report(v_rel, f)
    except Exception as exc:
        raise ToothIsolationError("Die mesh topology check failed") from exc
    if (
        not topo.is_closed_manifold
        or topo.n_components != 1
        or topo.n_zero_area_faces > 0
        or topo.n_index_degenerate_faces > 0
        or topo.n_nonmanifold_edges > 0
        or not math.isfinite(float(topo.signed_volume))
        or float(topo.signed_volume) <= 0.0
    ):
        raise ToothIsolationError("Isolated die QC requires a single closed outward-oriented manifold mesh")

    # Validate projected 2D margin loop simplicity (rejects self-intersections, foldbacks, zero projected area)
    u_ax, v_ax = _plane_basis(a_hat)
    loop_2d = np.column_stack((loop_rel @ u_ax, loop_rel @ v_ax))
    _validate_simple_2d_loop(loop_2d)
    loop_h = loop_rel @ a_hat
    if not np.all(np.isfinite(loop_h)):
        raise ToothIsolationError("Non-finite margin loop heights")

    # P1-3(a) + P2-2R: SE(3)-invariant proximity & 2D encirclement check (rejects disjoint/non-encircling loops)
    die_2d = np.column_stack((v_rel @ u_ax, v_rel @ v_ax))
    die_h_vert = v_rel @ a_hat
    v_cent = v_rel.mean(axis=0)
    die_diam_3d = 2.0 * float(np.linalg.norm(v_rel - v_cent[None, :], axis=1).max())
    die_cent_2d = die_2d.mean(axis=0)
    die_diam_2d = max(2.0 * float(np.linalg.norm(die_2d - die_cent_2d[None, :], axis=1).max()), 1e-6)
    d_loop_to_die = unsigned_distance_to_mesh(v_rel, f, loop_rel)
    encircle_tol = 1e-6 * die_diam_2d
    die_inside_frac = float(np.count_nonzero(_points_in_loop_2d(die_2d, loop_2d, encircle_tol))) / float(len(die_2d))
    if (
        not np.all(np.isfinite(d_loop_to_die))
        or not math.isfinite(die_diam_3d)
        or die_diam_3d <= 0.0
        or float(d_loop_to_die.max()) > 0.5 * die_diam_3d
        or float(np.median(d_loop_to_die)) > 0.35 * die_diam_2d
        or float(loop_h.min()) > float(die_h_vert.max()) + 1e-6
        or float(loop_h.max()) < float(die_h_vert.min()) - 1e-6
        or die_inside_frac < 0.25
    ):
        raise ToothIsolationError("margin_loop_lps is disjoint from or does not encircle the die mesh")

    # Exact SE(3)-invariant discrete 3D turning angles at every loop vertex
    rel_edges = np.roll(loop_rel, -1, axis=0) - loop_rel
    rel_lens = np.linalg.norm(rel_edges, axis=1)
    if not np.all(np.isfinite(rel_lens)) or float(rel_lens.min()) <= _DIE_EDGE_EPS_MM:
        raise ToothIsolationError("margin_loop_lps has degenerate shifted edge")
    t_next = rel_edges / rel_lens[:, None]
    t_prev = np.roll(t_next, 1, axis=0)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        cross_norm = np.linalg.norm(np.cross(t_prev, t_next), axis=1)
        dot_val = np.einsum("ij,ij->i", t_prev, t_next)
        turn_deg = np.degrees(np.arctan2(cross_norm, dot_val))
    if not np.all(np.isfinite(turn_deg)):
        raise ToothIsolationError("Margin turn angle computation produced non-finite values")
    max_turn_meas = float(turn_deg.max())
    mean_turn_meas = float(turn_deg.mean())

    # Face geometry and supra-margin axial undercut area fraction against actual 3D margin curve z_m(theta)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        v0 = v_rel[f[:, 0]]
        v1 = v_rel[f[:, 1]]
        v2 = v_rel[f[:, 2]]
        cross = np.cross(v1 - v0, v2 - v0)
        area2 = np.linalg.norm(cross, axis=1)
        if not np.all(np.isfinite(area2)) or float(area2.min()) <= 2.0 * _DIE_AREA_EPS_MM2:
            raise ToothIsolationError("Die mesh contains zero-area or non-finite faces")
        areas = 0.5 * area2
        normals = cross / area2[:, None]
        centroids = (v0 + v1 + v2) * (1.0 / 3.0)
        h_vert = die_h_vert
        h_cent = centroids @ a_hat
        cent_2d = np.column_stack((centroids @ u_ax, centroids @ v_ax))
        ndot = normals @ a_hat

    if not (np.all(np.isfinite(normals)) and np.all(np.isfinite(h_cent)) and np.all(np.isfinite(ndot))):
        raise ToothIsolationError("Die face geometry computation produced non-finite values")

    # P1-3(b) + P1-4R(b): Exact best-fit-plane + residual interpolation h_margin(q) = z_plane(q) + res_nearest_seg(q)
    w_vert = 0.5 * (edge_lens_3d + np.roll(edge_lens_3d, 1))
    w_sum = float(w_vert.sum())
    if not math.isfinite(w_sum) or w_sum <= 0.0:
        raise ToothIsolationError("Invalid margin vertex weights")
    sw = np.sqrt(w_vert / w_sum)
    a_mat = np.column_stack((loop_2d[:, 0], loop_2d[:, 1], np.ones(len(loop_2d), dtype=np.float64)))
    beta, _, _, _ = np.linalg.lstsq(a_mat * sw[:, None], loop_h * sw, rcond=None)
    if not np.all(np.isfinite(beta)):
        raise ToothIsolationError("Margin best-fit plane produced non-finite coefficients")
    loop_res = loop_h - (loop_2d @ beta[:2] + beta[2])

    seg_a = loop_2d
    seg_b = np.roll(loop_2d, -1, axis=0)
    seg_ab = seg_b - seg_a
    seg_ab2 = np.sum(seg_ab * seg_ab, axis=1)
    seg_ra = loop_res
    seg_rb = np.roll(loop_res, -1)
    res_at_face = np.empty(len(f), dtype=np.float64)
    chunk_f = 1024
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for s0 in range(0, len(f), chunk_f):
            s1 = min(s0 + chunk_f, len(f))
            q = cent_2d[s0:s1]  # (B, 2)
            aq = q[:, None, :] - seg_a[None, :, :]  # (B, K, 2)
            t_seg = np.clip(
                np.sum(aq * seg_ab[None, :, :], axis=2) / np.where(seg_ab2 > 0.0, seg_ab2, 1.0)[None, :],
                0.0,
                1.0,
            )
            closest = seg_a[None, :, :] + t_seg[:, :, None] * seg_ab[None, :, :]
            d2 = np.sum((q[:, None, :] - closest) ** 2, axis=2)  # (B, K)
            d2_min = np.min(d2, axis=1, keepdims=True)
            tied = d2 <= d2_min + 1e-11 * np.maximum(d2_min, 1.0)
            r_interp = (1.0 - t_seg) * seg_ra[None, :] + t_seg * seg_rb[None, :]
            res_at_face[s0:s1] = np.sum(np.where(tied, r_interp, 0.0), axis=1) / np.sum(tied, axis=1)
    h_margin_at_face = (cent_2d @ beta[:2] + beta[2]) + res_at_face

    if not np.all(np.isfinite(h_margin_at_face)):
        raise ToothIsolationError("Margin curve height interpolation produced non-finite values")

    # P1-3(c) + P1-4R(a): Bounded flat apical base exclusion (handles 0.01-deg tilt & float32 STL at 1000mm
    # without ever climbing into supra-margin saucer/inverted-flange overhangs)
    h_min_die = float(h_vert.min())
    h_max_die = float(h_vert.max())
    die_height = h_max_die - h_min_die
    if not math.isfinite(die_height) or die_height <= 0.0:
        raise ToothIsolationError("Degenerate zero-height die mesh along draw_axis_lps")
    face_h_max = np.max(h_vert[f], axis=1)
    base_band_tol = max(0.01, 0.002 * die_height)
    down_idx = np.flatnonzero(
        (ndot <= -_DIE_BASE_NORMAL_COS_MIN)
        & (face_h_max <= h_min_die + base_band_tol)
        & (h_cent <= h_margin_at_face + 0.005)
    )
    flat_apical_base = np.zeros(len(f), dtype=bool)
    if len(down_idx) > 0:
        down_faces = f[down_idx]
        v_to_f: dict[int, List[int]] = {}
        for local_i in range(len(down_faces)):
            for vi in (int(down_faces[local_i, 0]), int(down_faces[local_i, 1]), int(down_faces[local_i, 2])):
                v_to_f.setdefault(vi, []).append(local_i)
        visited = np.zeros(len(down_faces), dtype=bool)
        for start in range(len(down_faces)):
            if visited[start]:
                continue
            stack = [start]
            visited[start] = True
            comp: List[int] = []
            while stack:
                cur = stack.pop()
                comp.append(cur)
                for vi in (int(down_faces[cur, 0]), int(down_faces[cur, 1]), int(down_faces[cur, 2])):
                    for nb in v_to_f[vi]:
                        if not visited[nb]:
                            visited[nb] = True
                            stack.append(nb)
            c_global = down_idx[np.asarray(comp, dtype=np.int64)]
            c_h_min = float(h_vert[f[c_global]].min())
            if c_h_min <= h_min_die + 1e-3:
                flat_apical_base[c_global] = True

    above_margin = (h_cent > h_margin_at_face + _DIE_MARGIN_PLANE_EPS_MM) & (~flat_apical_base)

    eval_count = int(np.count_nonzero(above_margin))
    if eval_count == 0:
        raise ToothIsolationError("No die surface faces found above the margin plane along draw_axis_lps")

    eval_area = float(areas[above_margin].sum())
    if not math.isfinite(eval_area) or eval_area <= 0.0:
        raise ToothIsolationError("Evaluated supra-margin die surface area is invalid")

    undercut_mask = above_margin & (ndot < -_DIE_UNDERCUT_NORMAL_TOL)
    undercut_count = int(np.count_nonzero(undercut_mask))
    undercut_area = float(areas[undercut_mask].sum()) if undercut_count > 0 else 0.0
    undercut_fraction = undercut_area / eval_area

    if not (
        math.isfinite(undercut_area)
        and math.isfinite(undercut_fraction)
        and math.isfinite(max_turn_meas)
        and math.isfinite(mean_turn_meas)
    ):
        raise ToothIsolationError("Die QC metrics produced non-finite values")

    undercut_ok = undercut_fraction <= max_frac
    margin_smoothness_ok = max_turn_meas <= max_turn

    failed_checks: List[str] = []
    if not undercut_ok:
        failed_checks.append("undercut")
    if not margin_smoothness_ok:
        failed_checks.append("margin_smoothness")

    overall_status = "PASS" if not failed_checks else "FAIL"
    return IsolatedDieInsertionQC(
        max_undercut_area_fraction=max_frac,
        max_margin_turn_deg=max_turn,
        evaluated_face_count=eval_count,
        undercut_face_count=undercut_count,
        evaluated_surface_area_mm2=eval_area,
        undercut_area_mm2=undercut_area,
        undercut_area_fraction=undercut_fraction,
        margin_vertex_count=int(len(loop_rel)),
        margin_length_mm=margin_length_mm,
        max_margin_turn_deg_measured=max_turn_meas,
        mean_margin_turn_deg_measured=mean_turn_meas,
        undercut_ok=undercut_ok,
        margin_smoothness_ok=margin_smoothness_ok,
        overall_status=overall_status,
        failed_checks=tuple(failed_checks),
    )


__all__ = [
    "IsolatedDieInsertionQC",
    "ToothIsolation",
    "ToothIsolationError",
    "evaluate_isolated_die_insertion_qc",
    "isolate_tooth",
    "validate_target",
]
