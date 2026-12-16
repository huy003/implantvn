"""Seeded single-tooth measurements in CBCT_LPS mm for research review.

Arrays are indexed [k,j,i]. The affine maps voxel centres [i,j,k] to LPS.
The first click selects the tooth. Further clicks identify competing teeth
in the same fused label. No snapping to foreground or inferred FDI numbering.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Mapping, Optional

import numpy as np
from scipy import ndimage as ndi
from scipy.signal import find_peaks

from . import frames
from .fdi_assign import FDI_ORDER
from .geom.grid import LabelMap, assert_affine_matches, validate_voxel_affine
from .mesh_offset import iso_surface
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
    frames.assert_rigid(pose, name="tooth grid orientation")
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
    frames.assert_rigid(pose, name="tooth ROI")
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
