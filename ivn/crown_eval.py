"""Research measurements on crown surfaces in CBCT_LPS, millimetres.

CrownBench (442dfb2) informed the metric definitions. The implementation uses
ImplantVN mesh queries and independent NumPy/SciPy sampling and clustering.
"""
from __future__ import annotations

import json
import math
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral, Real
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .crown import (
    CrownError,
    _MeshQueryAccel,
    _ZERO_DIST_EPS,
    _max_penetration_bnb,
    _overlaps,
    _surface_distance_mm,
    _triangles_may_intersect_mesh,
    _validate_closed_outward_mesh,
    _validate_vec3,
    _unit_direction,
    required_thickness,
)
from .crown_tibase import CrownTiBaseResult
from .mesh_offset import validate_closed_mesh
from .mesh_ops import mesh_topology_report
from .mesh_qc import MeshError, check_mesh


class CrownEvalError(CrownError):
    """The requested crown measurement is unavailable."""


@dataclass(frozen=True)
class CrownSizePreset:
    """Observed bounds on generated geometry, not clinical acceptance criteria."""

    min_xyz_mm: tuple[float, float, float]
    max_xyz_mm: tuple[float, float, float]
    x_correction_mm: float
    max_shift_mm: float
    preset_source: str
    requires_doctor_confirmation: bool


_SIZE_PRESET = Path(__file__).resolve().parents[1] / "config" / "presets" / "crown_size_bsr_observed.json"


def load_crown_size_preset(path: Path) -> CrownSizePreset:
    """Require the research label and ordered, finite bounds. No fallback."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if (not isinstance(data, dict) or data.get("preset_source") != "bsr_observed"
                or data.get("preset_id") != "crown_size_bsr_observed"
                or data.get("requires_doctor_confirmation") is not True
                or data.get("status_label") != "ESTIMATED"
                or not isinstance(data.get("source"), str) or not data["source"].strip()):
            raise CrownEvalError("Invalid generated crown preset provenance")
        lo = _validate_vec3("min_xyz_mm", data["min_xyz_mm"])
        hi = _validate_vec3("max_xyz_mm", data["max_xyz_mm"])
        correction = _number(data["x_correction_mm"], "x_correction_mm")
        maximum = _number(data["max_shift_mm"], "max_shift_mm")
        if np.any(lo <= 0) or np.any(lo > hi) or maximum < 0 or correction > 0:
            raise CrownEvalError("Invalid generated crown preset bounds")
        return CrownSizePreset(tuple(lo), tuple(hi), correction, maximum, data["preset_source"], True)
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as exc:
        raise CrownEvalError(f"Cannot load generated crown preset: {exc}") from exc


@dataclass(frozen=True)
class CrownSizeAudit:
    checked_size_mm: tuple[float, float, float]
    shift_mm: float
    preset_source: str
    requires_doctor_confirmation: bool
    label: str


def check_generated_crown(size_xyz_mm, center_lps, reference_center_lps) -> CrownSizeAudit:
    """Check local (BL, MD, axial) spans and 3D center displacement in CBCT_LPS."""
    preset = load_crown_size_preset(_SIZE_PRESET)
    # EXE!1414444d0: DAT_14279fdf8 applies only to the measured local x.
    x, y, z = _validate_vec3("generated crown size_xyz_mm", size_xyz_mm)
    checked = (float(x) + preset.x_correction_mm, float(y), float(z))
    fields = ("buccolingual_mm", "mesiodistal_mm", "height_mm")
    for name, value, low, high in zip(fields, checked, preset.min_xyz_mm, preset.max_xyz_mm):
        if not low <= value <= high:
            raise CrownEvalError(
                f"Mão tự sinh: {name} sau hiệu chỉnh = {value!r} mm, ngoài [{low}, {high}] mm "
                f"({preset.preset_source})"
            )
    shift = math.dist(_validate_vec3("center_lps", center_lps),
                      _validate_vec3("reference_center_lps", reference_center_lps))
    if not math.isfinite(shift) or shift > preset.max_shift_mm:
        raise CrownEvalError(f"Mão tự sinh: độ dời (shift) {shift!r} mm vượt {preset.max_shift_mm} mm "
                             f"({preset.preset_source})")
    return CrownSizeAudit(checked, shift, preset.preset_source, preset.requires_doctor_confirmation, "ESTIMATED")


def _number(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise CrownEvalError(f"{name} must be a finite real number")
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise CrownEvalError(f"{name} must be a finite real number") from exc
    if not math.isfinite(out):
        raise CrownEvalError(f"{name} must be a finite real number")
    return out


@dataclass(frozen=True)
class CrownEvalConfig:
    """THAM_SO_MO. Signed contact bands use negative penetration and positive gap."""

    occlusal_band_mm: tuple[float, float]
    proximal_band_mm: tuple[float, float]
    occlusal_region_max_gap_mm: float
    cluster_radius_mm: float
    cluster_min_samples: int
    max_penetration_mm: float
    max_margin_gap_mm: float
    min_wall_mm: float
    surface_sample_count: int

    def __post_init__(self):
        for name in ("occlusal_band_mm", "proximal_band_mm"):
            band = getattr(self, name)
            if not isinstance(band, tuple) or len(band) != 2:
                raise CrownEvalError(f"{name} must be a pair")
            low, high = (_number(edge, name) for edge in band)
            if low > high:
                raise CrownEvalError(f"{name} must be ordered")
        region = _number(self.occlusal_region_max_gap_mm, "occlusal_region_max_gap_mm")
        if region < max(0.0, self.occlusal_band_mm[1]):
            raise CrownEvalError("occlusal region must include the full occlusal contact band")
        for name in ("cluster_radius_mm", "min_wall_mm"):
            if _number(getattr(self, name), name) <= 0:
                raise CrownEvalError(f"{name} must be positive")
        for name in ("max_penetration_mm", "max_margin_gap_mm"):
            if _number(getattr(self, name), name) < 0:
                raise CrownEvalError(f"{name} must be nonnegative")
        for name in ("cluster_min_samples", "surface_sample_count"):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 1:
                raise CrownEvalError(f"{name} must be a positive integer")
        if self.cluster_min_samples > self.surface_sample_count:
            raise CrownEvalError("cluster_min_samples exceeds the surface sample count")


@dataclass(frozen=True)
class ContactCluster:
    sample_count: int
    center_lps: tuple[float, float, float]


@dataclass(frozen=True)
class ContactAudit:
    contact_samples: int
    clusters: tuple[ContactCluster, ...]
    noise_samples: int
    max_penetration_mm: float
    deep_penetration: bool
    measurement: MeshContact


@dataclass(frozen=True)
class CrownContactAudit:
    occlusal_contact_ratio: float
    occlusal_region_samples: int
    opposing: ContactAudit
    adjacent: dict[str, ContactAudit]


@dataclass(frozen=True)
class MarginSealAudit:
    margin_seal_gap_mm: float
    max_gap_mm: float
    exceeds_max_gap: bool
    max_displacement_mm: float | None = None


@dataclass(frozen=True)
class WallThicknessAudit:
    min_sampled_wall_mm: float
    below_minimum: bool


def _array(value, name, ndim):
    raw = np.asarray(value)
    if raw.ndim != ndim or not raw.size or raw.dtype.kind not in "iuf":
        raise CrownEvalError(f"{name} must be a nonempty real array with ndim={ndim}")
    arr = raw.astype(np.float64, copy=False)
    if not np.all(np.isfinite(arr)):
        raise CrownEvalError(f"{name} must be finite")
    return arr


def _points(value, name):
    arr = _array(value, name, 2)
    if arr.shape[1] != 3:
        raise CrownEvalError(f"{name} must have shape (N, 3)")
    return arr


def _require_config(config):
    if not isinstance(config, CrownEvalConfig):
        raise CrownEvalError("CrownEvalConfig is required")


def _in_band(distances, band):
    low, high = band
    return (distances >= low) & (distances <= high)


def occlusal_contact_ratio(opposing_signed_mm, config: CrownEvalConfig) -> float:
    """Fraction of equally area-weighted occlusal samples within the inclusive band."""
    _require_config(config)
    distances = _array(opposing_signed_mm, "opposing_signed_mm", 1)
    region = distances <= config.occlusal_region_max_gap_mm
    count = np.count_nonzero(region)
    if count == 0:
        raise CrownEvalError("no samples in the configured occlusal region")
    return float(np.count_nonzero(_in_band(distances[region], config.occlusal_band_mm)) / count)


def _cluster(points, config):
    """Grow density-connected components via core points. Border points never bridge them."""
    if len(points) < config.cluster_min_samples:
        return (), len(points)
    tree = cKDTree(points)
    core = tree.query_ball_point(points, config.cluster_radius_mm, return_length=True) >= config.cluster_min_samples
    labels = np.full(len(points), -1, dtype=np.intp)
    clusters = []
    for seed in np.flatnonzero(core):
        if labels[seed] >= 0:
            continue
        label = len(clusters)
        queue = deque([seed])
        labels[seed] = label
        members = [seed]
        while queue:
            point = queue.popleft()
            for neighbor in tree.query_ball_point(points[point], config.cluster_radius_mm):
                if labels[neighbor] >= 0:
                    continue
                labels[neighbor] = label
                members.append(neighbor)
                if core[neighbor]:
                    queue.append(neighbor)
        clusters.append(ContactCluster(len(members), tuple(map(float, points[members].mean(axis=0)))))
    return tuple(clusters), int(np.count_nonzero(labels < 0))


def _mesh_query(mesh, role):
    try:
        vertices, faces = mesh
        v, f, _ = _validate_closed_outward_mesh(_points(vertices, role), faces, role=role)
    except (CrownError, TypeError, ValueError) as exc:
        raise CrownEvalError(f"{role} must be a closed outward mesh") from exc
    return _MeshQueryAccel(v, f)


def _crown_query(mesh):
    if not isinstance(mesh, CrownTiBaseResult):
        return _mesh_query(mesh, "crown")
    if not mesh.closed or mesh.frame != "CBCT_LPS":
        raise CrownEvalError("Ti-base crown must be closed and in CBCT_LPS")
    # The builder orients the material boundary, including inward-facing cavity
    # shells. Preserve that winding when measuring penetration into the material.
    try:
        v, f, _ = validate_closed_mesh(mesh.vertices_lps, mesh.faces)
    except MeshError as exc:
        raise CrownEvalError("invalid Ti-base material boundary") from exc
    return _MeshQueryAccel(v, f)


def _surface_sample(mesh, count, seed):
    rng = np.random.default_rng(seed)
    ids = rng.choice(len(mesh.areas), size=count, p=mesh.areas / mesh.areas.sum())
    # A square-root change of variables gives uniform barycentric samples per triangle.
    radius = np.sqrt(rng.random((count, 1)))
    fraction = rng.random((count, 1))
    return (1 - radius) * mesh.v0[ids] + radius * ((1 - fraction) * mesh.v1[ids] + fraction * mesh.v2[ids])


@dataclass(frozen=True)
class MeshContact:
    """Per-label query. Unsigned surface distance survives loss of solid sign."""
    status: str
    compute_contact: bool | None
    half_offset_mm: float | None = None
    surface_distance_mm: float | None = None
    signed_clearance_mm: float | None = None
    max_penetration_mm: float | None = None
    offset_clearance_mm: float | None = None


def _penetration_mm(crown, other):
    depth = 0.0
    if np.all(np.maximum(crown.bbox_min, other.bbox_min) < np.minimum(crown.bbox_max, other.bbox_max)):
        try:
            depth, _, _ = _max_penetration_bnb(crown, other)
            depth, _, _ = _max_penetration_bnb(other, crown, initial_depth=depth)
        except CrownError as exc:
            raise CrownEvalError(str(exc)) from exc
    if not np.isfinite(depth):
        raise CrownEvalError("mesh penetration is unavailable")
    return depth


def _contact_surface(mesh, name):
    try:
        v, f = mesh
        v, f = _points(v, name), np.asarray(f)
        report = mesh_topology_report(v, f)
        if not check_mesh(v, f)["ok"] or report.n_nonmanifold_vertices or not report.is_oriented:
            raise CrownEvalError(f"Invalid {name} surface")
    except (TypeError, ValueError, MeshError) as exc:
        raise CrownEvalError(f"Invalid {name} surface") from exc
    if report.is_watertight:
        return _mesh_query((v, f), name), True
    return _MeshQueryAccel(v, f.astype(np.int64)), False


def _measure_pair(crown, other, offset, *, solid=True):
    distance = _surface_distance_mm(crown, other)
    if not solid:
        return MeshContact("OPEN_SURFACE", True, offset / 2, distance)
    depth = _penetration_mm(crown, other)
    if not depth:
        try:
            overlap = _overlaps(crown, other, ())
        except CrownError as exc:
            raise CrownEvalError(str(exc)) from exc
        if overlap:
            raise CrownEvalError("Overlap with indeterminate penetration depth")
    gap = -depth if depth else distance
    return MeshContact("MEASURED", True, offset / 2, distance, gap, depth, gap - offset)


def measure_mesh_contacts(crown_mesh, meshes, *, compute_contact, offset_mm):
    """Measure one or two requested labels without treating flags as distances.

    CAD 1801726e0 separates lookup success from the flag. CAD 18024b3b0
    assigns half the offset per object. Here offset clearance is the scalar
    budget left over, never a measurement on a remeshed or convexified hull.
    BVH tests triangle crossings before vertex/face and edge/edge distances.
    Open surfaces have no signed depth. Neither input is modified.
    """
    offset = _number(offset_mm, "offset_mm")
    if offset < 0 or not isinstance(meshes, Mapping) or not isinstance(compute_contact, Mapping) or not (
            1 <= len(compute_contact) <= 2):
        raise CrownEvalError("Expected one or two label flags and a nonnegative offset")
    crown, solid = _contact_surface(crown_mesh, "crown")
    result = {}
    for key, enabled in compute_contact.items():
        if not isinstance(enabled, (bool, np.bool_)):
            raise CrownEvalError("ComputeContact must be boolean")
        valid = ((isinstance(key, str) and key.strip()) or
                 (isinstance(key, Integral) and not isinstance(key, (bool, np.bool_)) and key >= 0))
        if not valid or key not in meshes:
            result[key] = MeshContact("MISSING_ID", None)
        elif not enabled:
            result[key] = MeshContact("DISABLED", False)
        else:
            other, closed = _contact_surface(meshes[key], "neighbour")
            result[key] = _measure_pair(crown, other, offset, solid=solid and closed)
    return result


def _contact_audit(crown, other, points, distances, band, config):
    contacts = points[_in_band(distances, band)]
    clusters, noise = _cluster(contacts, config)
    measurement = _measure_pair(crown, other, 0.0)
    depth = measurement.max_penetration_mm
    return ContactAudit(len(contacts), clusters, noise, depth, depth > config.max_penetration_mm, measurement)


def evaluate_crown_contacts(crown_mesh, opposing_mesh, adjacent_meshes, *,
                            config: CrownEvalConfig, seed: int) -> CrownContactAudit:
    """Measure area-sampled contacts and two-sided mesh penetration.

    Meshes are ``(vertices_lps, faces)`` pairs. The crown can also be a
    ``CrownTiBaseResult``, whose material boundary includes any cavity shells.
    Supply a separate mesh for each proximal context. A closed, consistently
    oriented solid is required for each signed query.
    """
    _require_config(config)
    if not isinstance(adjacent_meshes, Mapping) or not adjacent_meshes or any(
        not isinstance(name, str) or not name.strip() for name in adjacent_meshes
    ):
        raise CrownEvalError("adjacent_meshes must contain at least one named proximal context")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, Integral) or seed < 0:
        raise CrownEvalError("seed must be a nonnegative integer")
    crown = _crown_query(crown_mesh)
    opposing = _mesh_query(opposing_mesh, "opposing")
    points = _surface_sample(crown, config.surface_sample_count, seed)
    opposing_dist = opposing.signed_distances(points)[0]
    ratio = occlusal_contact_ratio(opposing_dist, config)
    opposing_result = _contact_audit(crown, opposing, points, opposing_dist, config.occlusal_band_mm, config)
    adjacent = {}
    for name, mesh in adjacent_meshes.items():
        other = _mesh_query(mesh, "adjacent")
        distances = _array(other.signed_distances(points)[0], "proximal signed distances", 1)
        adjacent[name] = _contact_audit(crown, other, points, distances, config.proximal_band_mm, config)
    return CrownContactAudit(
        ratio, int(np.count_nonzero(opposing_dist <= config.occlusal_region_max_gap_mm)), opposing_result, adjacent
    )


def margin_seal_gap_mm(reference_margin_lps, crown_margin_mesh, *, config: CrownEvalConfig,
                       original_vertices_lps=None) -> MarginSealAudit:
    """Measure the gap at a designated cervical surface.

    For a deformation with unchanged connectivity, supply the original vertices
    in the same order. Track each original projection in its triangle so that
    sliding along a wall cannot be hidden by a new nearest point on that wall.
    """
    _require_config(config)
    points = _points(reference_margin_lps, "reference margin")
    try:
        vertices, faces = crown_margin_mesh
        vertices = _points(vertices, "crown margin surface")
        faces = np.asarray(faces)
        qc = check_mesh(vertices, faces)
    except (MeshError, TypeError, ValueError) as exc:
        raise CrownEvalError("invalid crown margin surface") from exc
    if not qc["ok"]:
        raise CrownEvalError("invalid crown margin surface")
    before = vertices if original_vertices_lps is None else _points(original_vertices_lps, "original surface")
    if before.shape != vertices.shape:
        raise CrownEvalError("margin tracking requires corresponding vertices")
    query = _MeshQueryAccel(before, faces.astype(np.int64, copy=False))
    distances, anchors, ids = query.closest_points_with_tri(points)
    displacement = None
    if original_vertices_lps is not None:
        # Oriented subtriangle areas give the two independent barycentric weights.
        tri = faces[ids]
        a, b, c = before[tri].transpose(1, 0, 2)
        normal = query.n2[ids]
        area2 = np.einsum("ij,ij->i", normal, normal)
        if np.any(area2 <= 0) or not np.isfinite(area2).all():
            raise CrownEvalError("degenerate margin anchor triangle")
        ab = np.einsum("ij,ij->i", np.cross(anchors - a, c - a), normal) / area2
        ac = np.einsum("ij,ij->i", np.cross(b - a, anchors - a), normal) / area2
        da, db, dc = (vertices[tri] - before[tri]).transpose(1, 0, 2)
        shift = da + ab[:, None] * (db - da) + ac[:, None] * (dc - da)
        displacement = float(_array(np.linalg.norm(shift, axis=1), "margin motion", 1).max())
        distances = np.linalg.norm((anchors - points) + shift, axis=1)
    distances = _array(distances, "margin distances", 1)
    max_gap = float(distances.max())
    exceeds = max_gap > config.max_margin_gap_mm or (
        displacement is not None and displacement > config.max_margin_gap_mm)
    return MarginSealAudit(float(distances.mean()), max_gap, exceeds, displacement)


@dataclass(frozen=True)
class ThicknessProfile:
    """DentCraft material targets and closed margin polyline without repeated endpoint."""
    margin_lps: np.ndarray
    occlusal_direction_lps: np.ndarray
    margin_mm: float
    wall_mm: float
    occlusal_mm: float
    ramp_mm: float

    def targets(self, points, normals):
        ring = _points(self.margin_lps, "margin")
        edges = np.roll(ring, -1, axis=0) - ring
        lengths2 = np.einsum("ij,ij->i", edges, edges)
        if len(ring) < 3 or np.any(lengths2 <= 0) or not np.isfinite(lengths2).all():
            raise CrownEvalError("Invalid margin polyline")
        axis = _unit_direction(self.occlusal_direction_lps, "occlusal direction")
        distance = np.full(len(points), np.inf)
        for a, edge, length2 in zip(ring, edges, lengths2):
            delta = points - a
            t = np.clip((delta @ edge) / length2, 0, 1)
            distance = np.minimum(distance, np.linalg.norm(delta - t[:, None] * edge, axis=1))
        return required_thickness(distance, normals @ axis, margin_mm=self.margin_mm,
                                  wall_mm=self.wall_mm, occlusal_mm=self.occlusal_mm, ramp_mm=self.ramp_mm)


def _audit_wall_thickness_validated(
    inner_wall_lps,
    outer_accel: _MeshQueryAccel,
    *,
    config: CrownEvalConfig,
    profile: ThicknessProfile | None = None,
) -> WallThicknessAudit:
    """Internal helper for an already-validated ``_MeshQueryAccel`` outer envelope."""
    if type(outer_accel) is not _MeshQueryAccel:
        raise CrownEvalError("outer envelope must be a validated _MeshQueryAccel")
    _require_config(config)
    points = _points(inner_wall_lps, "inner wall")
    return _sample_wall(points, outer_accel, config, profile)


def audit_wall_thickness(inner_wall_lps, outer_envelope_mesh, *, config: CrownEvalConfig,
                         profile: ThicknessProfile | None = None) -> WallThicknessAudit:
    """Shortest measured inner-to-exterior separation on the designated wall samples.

    The outer envelope encloses the material and the cavity. The caller selects
    corresponding wall regions and excludes intentional opening rims. A sampled
    minimum can reveal a thin wall and depends on coverage of the inner surface.
    """
    _require_config(config)
    points = _points(inner_wall_lps, "inner wall")
    outer = _mesh_query(outer_envelope_mesh, "outer envelope")
    return _sample_wall(points, outer, config, profile)


def _sample_wall(points, outer, config, profile, *, bottom_faces=0):
    """Measure against the exterior while retaining closed-solid checks for bulk samples."""
    priority = None
    if profile is not None:
        if not isinstance(profile, ThicknessProfile):
            raise CrownEvalError("Invalid thickness profile")
        # For a fixed sample the ramp is constant and smoothstep is monotone.
        # Select the most demanding normal, even for a thicker lateral wall.
        axis = _unit_direction(profile.occlusal_direction_lps, "occlusal direction")
        priority = outer.unit_normals @ axis
        if _number(profile.wall_mm, "wall_mm") > _number(profile.occlusal_mm, "occlusal_mm"):
            priority = -priority
    signed, _, _, triangles = outer.signed_distances_with_tri(points, tie_priority=priority)
    signed = _array(signed, "wall distances", 1)
    if np.any(signed > 0):
        raise CrownEvalError("inner wall samples leave the outer envelope")
    normals = outer.unit_normals[triangles].copy()
    if bottom_faces:
        # stitch_cervical_band emits the fixed bottom, outer patch, then band.
        # Only samples verified on the intaglio may omit the bottom itself.
        # Samples strictly inside the material still see all its boundaries.
        on_bottom = (triangles < bottom_faces) & (signed == 0)
        if on_bottom.any():
            exterior = _MeshQueryAccel(outer.vertices, outer.faces[bottom_faces:])
            distances, _, ids = exterior.closest_points_with_tri(
                points[on_bottom], tie_priority=priority[bottom_faces:])
            distances = _array(distances, "joined exterior distances", 1)
            signed[on_bottom] = -np.where(distances <= _ZERO_DIST_EPS, 0.0, distances)
            normals[on_bottom] = exterior.unit_normals[ids]
    required = config.min_wall_mm
    if profile is not None:
        required = np.maximum(required, profile.targets(points, normals))
    return WallThicknessAudit(float((-signed).min()), bool(np.any(-signed < required)))


@dataclass(frozen=True)
class JoinAudit:
    strip_faces: int
    reference_to_rim_mm: float
    rim_to_reference_mm: float
    min_sampled_wall_mm: float
    max_penetration_mm: float
    euler: int
    volume_mm3: float


def audit_cervical_join(mesh, rim, strip_faces, contexts, settings):
    """Recheck the actual joined envelope, including the new triangles.

    Both directed seal measurements use vertices and edge midpoints against
    the opposite closed polyline. These are sampled maxima, not continuous
    Hausdorff bounds. Inner wall samples exclude intentional rim openings.
    """
    def directed(source, target):
        points = np.vstack((source, (source + np.roll(source, 1, axis=0)) / 2))
        best = np.full(len(points), np.inf)
        for p, q in zip(target, np.roll(target, -1, axis=0)):
            edge = q - p
            if edge @ edge <= 0:
                raise CrownEvalError("Degenerate rim")
            delta = points - p
            t = np.clip((delta @ edge) / (edge @ edge), 0, 1)
            best = np.minimum(best, np.linalg.norm(delta - t[:, None] * edge, axis=1))
        return float(_array(best, "rim distances", 1).max())

    reference = _points(settings.profile.margin_lps, "original margin")
    forward, reverse = directed(reference, rim), directed(rim, reference)
    if max(forward, reverse) > settings.config.max_margin_gap_mm:
        raise CrownEvalError("Joined margin exceeds seal limit")
    joined = _mesh_query(mesh, "joined crown")
    wall = _sample_wall(_points(settings.inner_wall_lps, "inner wall"), joined,
                        settings.config, settings.profile, bottom_faces=len(settings.cervical_join.bottom_faces))
    if wall.below_minimum:
        raise CrownEvalError("Insufficient wall after join")
    depths = []
    for other in contexts:
        depth = _penetration_mm(joined, other)
        if depth > 0 or _overlaps(joined, other, ()):
            raise CrownEvalError("Penetration after join")
        depths.append(depth)
    if not depths:
        raise CrownEvalError("Missing contact context after join")
    report = mesh_topology_report(*mesh)
    if not report.is_closed_manifold or report.n_components != 1:
        raise CrownEvalError("Non-manifold joined crown")
    return JoinAudit(strip_faces, forward, reverse, wall.min_sampled_wall_mm, max(depths),
                     report.euler_characteristic, report.signed_volume)


# ---------------------------------------------------------------------------
# V2-88 (BSP-M7): Deterministic SE(3)-invariant prosthetic contact map
# ---------------------------------------------------------------------------

_CONTACT_MAP_EPS = 1e-12


def _has_bool_nested(obj) -> bool:
    if isinstance(obj, (bool, np.bool_)):
        return True
    if isinstance(obj, np.ndarray):
        if obj.dtype == np.dtype(bool):
            return True
        if obj.ndim == 0 and isinstance(obj.item(), (bool, np.bool_)):
            return True
        if obj.dtype == object:
            return any(_has_bool_nested(x) for x in obj.flat)
        return False
    if isinstance(obj, (list, tuple)):
        return any(_has_bool_nested(x) for x in obj)
    return False


def _clean_zero(value: float) -> float:
    val = float(value)
    return 0.0 if val == 0.0 else val


def _validate_contact_band(band, name: str) -> tuple[float, float]:
    if (
        band is None
        or isinstance(band, (str, bytes, Mapping, bool, np.bool_))
        or not isinstance(band, (tuple, list))
        or len(band) != 2
        or _has_bool_nested(band)
    ):
        raise CrownEvalError(f"{name} must be a (low, high) pair of finite real numbers")
    low = _clean_zero(_number(band[0], f"{name}[0]"))
    high = _clean_zero(_number(band[1], f"{name}[1]"))
    if low > high:
        raise CrownEvalError(f"{name} must be ordered (low <= high), got ({low!r}, {high!r})")
    return (low, high)


def _signed_volume_shifted(vertices: np.ndarray, faces: np.ndarray) -> float:
    origin = vertices[int(faces[0, 0])]
    v0 = vertices[faces[:, 0]] - origin
    v1 = vertices[faces[:, 1]] - origin
    v2 = vertices[faces[:, 2]] - origin
    return float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)


def _validate_contact_map_mesh(mesh, role: str) -> tuple[np.ndarray, np.ndarray, bool]:
    """Validate a closed outward or open consistently-oriented triangle mesh."""
    is_tibase = isinstance(mesh, CrownTiBaseResult)
    if is_tibase:
        if not mesh.closed or mesh.frame != "CBCT_LPS":
            raise CrownEvalError(f"{role} Ti-base crown must be closed and in CBCT_LPS")
        raw_v, raw_f = mesh.vertices_lps, mesh.faces
    else:
        if (
            mesh is None
            or isinstance(mesh, (str, bytes, Mapping, bool, np.bool_))
            or not isinstance(mesh, (tuple, list))
            or len(mesh) != 2
        ):
            raise CrownEvalError(f"{role} must be a (vertices, faces) pair")
        raw_v, raw_f = mesh
    if _has_bool_nested(raw_v) or _has_bool_nested(raw_f):
        raise CrownEvalError(f"{role} vertices/faces must not contain boolean values")
    try:
        v_arr = np.asarray(raw_v)
        f_arr = np.asarray(raw_f)
    except (TypeError, ValueError) as exc:
        raise CrownEvalError(f"Invalid {role} mesh arrays") from exc
    if v_arr.dtype == object or v_arr.dtype.kind not in "fiu" or v_arr.ndim != 2 or v_arr.shape[1] != 3 or v_arr.shape[0] < 3:
        raise CrownEvalError(f"{role} vertices must have finite numeric shape (N>=3, 3)")
    if f_arr.dtype == object or f_arr.dtype.kind not in "iu" or f_arr.ndim != 2 or f_arr.shape[1] != 3 or f_arr.shape[0] < 1:
        raise CrownEvalError(f"{role} faces must have integer shape (M>=1, 3)")
    try:
        v = np.ascontiguousarray(v_arr, dtype=np.float64)
        f = np.ascontiguousarray(f_arr, dtype=np.int64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise CrownEvalError(f"Invalid {role} mesh numeric values") from exc
    if not np.all(np.isfinite(v)):
        raise CrownEvalError(f"{role} vertices must be finite")
    if int(f.min()) < 0 or int(f.max()) >= len(v):
        raise CrownEvalError(f"{role} face indices out of range")
    try:
        qc = check_mesh(v, f)
        report = mesh_topology_report(v, f)
    except (MeshError, TypeError, ValueError) as exc:
        raise CrownEvalError(f"Invalid {role} surface: {exc}") from exc
    if not qc["ok"] or report.n_nonmanifold_vertices > 0 or not report.is_oriented:
        raise CrownEvalError(f"Invalid {role} surface topology or orientation")
    if report.is_watertight:
        if len(f) < 4:
            raise CrownEvalError(f"{role} closed mesh has fewer than 4 faces")
        e01 = f[:, [0, 1]]
        e12 = f[:, [1, 2]]
        e20 = f[:, [2, 0]]
        undir = np.sort(np.concatenate((e01, e12, e20), axis=0), axis=1)
        face_ids = np.tile(np.arange(len(f), dtype=np.int64), 3)
        if len(v) < (1 << 32):
            u_keys = (undir[:, 0].astype(np.uint64) << np.uint64(32)) | undir[:, 1].astype(np.uint64)
            order = np.argsort(u_keys, kind="mergesort")
        else:
            order = np.lexsort((undir[:, 1], undir[:, 0]))
        paired = face_ids[order].reshape(-1, 2)
        rows = np.concatenate((paired[:, 0], paired[:, 1]))
        cols = np.concatenate((paired[:, 1], paired[:, 0]))
        adj = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(len(f), len(f)))
        n_comp, comp_labels = connected_components(adj, directed=False)
        comp_vols = []
        comp_boxes = []
        for cid in range(n_comp):
            cf = f[comp_labels == cid]
            vol = _signed_volume_shifted(v, cf)
            if not math.isfinite(vol):
                raise CrownEvalError(f"{role} mesh has non-finite enclosed volume")
            used = v[np.unique(cf)]
            comp_vols.append(vol)
            comp_boxes.append((used.min(axis=0), used.max(axis=0)))
        if sum(comp_vols) <= 1e-15:
            raise CrownEvalError(f"{role} closed mesh must have outward normals (positive volume)")
        for idx, vol in enumerate(comp_vols):
            if vol <= 1e-15:
                lo_i, hi_i = comp_boxes[idx]
                enclosed_in_pos = any(
                    comp_vols[j] > 1e-15
                    and np.all(comp_boxes[j][0] <= lo_i + 1e-9)
                    and np.all(hi_i <= comp_boxes[j][1] + 1e-9)
                    for j in range(n_comp)
                    if j != idx
                )
                if not enclosed_in_pos:
                    raise CrownEvalError(f"{role} closed mesh component has inward normals")
    return v, f, bool(report.is_watertight)


def _angle_weighted_pseudonormals(
    accel: _MeshQueryAccel,
) -> tuple[np.ndarray, dict[tuple[int, int], np.ndarray], np.ndarray]:
    """Compute Baerentzen-Aanaes (2005) angle-weighted vertex/edge/face pseudonormals."""
    n_verts = len(accel.vertices)
    faces = accel.faces
    n_f = accel.unit_normals

    v_norm = np.zeros((n_verts, 3), dtype=np.float64)
    v0, v1, v2 = accel.v0, accel.v1, accel.v2
    for corner, (pa, pb, pc) in enumerate(((v0, v1, v2), (v1, v2, v0), (v2, v0, v1))):
        e1 = pb - pa
        e2 = pc - pa
        cross_norm = np.linalg.norm(np.cross(e1, e2), axis=1)
        dot_val = np.einsum("ij,ij->i", e1, e2)
        angles = np.arctan2(cross_norm, dot_val)
        np.add.at(v_norm, faces[:, corner], angles[:, None] * n_f)
    v_len = np.linalg.norm(v_norm, axis=1)
    safe_v = np.where(v_len > 1e-15, v_len, 1.0)
    v_norm = v_norm / safe_v[:, None]

    edge_accum: dict[tuple[int, int], np.ndarray] = {}
    for col_a, col_b in ((0, 1), (1, 2), (2, 0)):
        ia_arr = faces[:, col_a]
        ib_arr = faces[:, col_b]
        for fi in range(len(faces)):
            a = int(ia_arr[fi])
            b = int(ib_arr[fi])
            key = (a, b) if a < b else (b, a)
            prev = edge_accum.get(key)
            if prev is None:
                edge_accum[key] = n_f[fi].copy()
            else:
                prev += n_f[fi]
    edge_norm: dict[tuple[int, int], np.ndarray] = {}
    for key, vec in edge_accum.items():
        ln = float(np.linalg.norm(vec))
        edge_norm[key] = (vec / ln) if ln > 1e-15 else vec
    return n_f, edge_norm, v_norm


def _open_surface_signed_distances(
    accel: _MeshQueryAccel,
    points: np.ndarray,
    *,
    pseudonormals: tuple[np.ndarray, dict[tuple[int, int], np.ndarray], np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact unsigned point-to-triangle distance + Baerentzen-Aanaes pseudonormal sign."""
    dist, closest, tri_ids = accel.closest_points_with_tri(points)
    n_pts = len(points)
    if n_pts == 0:
        return np.empty((0,), dtype=np.float64), np.empty((0,), dtype=np.float64)

    n_f, edge_norm, v_norm = _angle_weighted_pseudonormals(accel) if pseudonormals is None else pseudonormals
    faces = accel.faces[tri_ids]
    v0 = accel.v0[tri_ids]
    v1 = accel.v1[tri_ids]
    v2 = accel.v2[tri_ids]
    n2 = accel.n2[tri_ids]
    area2 = np.einsum("ij,ij->i", n2, n2)
    safe_a2 = np.where(area2 > 1e-30, area2, 1.0)

    w0 = np.einsum("ij,ij->i", np.cross(v1 - closest, v2 - closest), n2) / safe_a2
    w1 = np.einsum("ij,ij->i", np.cross(closest - v0, v2 - v0), n2) / safe_a2
    w2 = np.einsum("ij,ij->i", np.cross(v1 - v0, closest - v0), n2) / safe_a2

    eps = 1e-7
    pseudo = np.empty((n_pts, 3), dtype=np.float64)
    for k in range(n_pts):
        z0 = w0[k] <= eps
        z1 = w1[k] <= eps
        z2 = w2[k] <= eps
        i0, i1, i2 = int(faces[k, 0]), int(faces[k, 1]), int(faces[k, 2])
        if z1 and z2:
            vec = v_norm[i0]
        elif z0 and z2:
            vec = v_norm[i1]
        elif z0 and z1:
            vec = v_norm[i2]
        elif z2:
            key = (i0, i1) if i0 < i1 else (i1, i0)
            vec = edge_norm.get(key, n_f[tri_ids[k]])
        elif z0:
            key = (i1, i2) if i1 < i2 else (i2, i1)
            vec = edge_norm.get(key, n_f[tri_ids[k]])
        elif z1:
            key = (i2, i0) if i2 < i0 else (i0, i2)
            vec = edge_norm.get(key, n_f[tri_ids[k]])
        else:
            vec = n_f[tri_ids[k]]
        if float(np.linalg.norm(vec)) <= 1e-15:
            vec = n_f[tri_ids[k]]
        pseudo[k] = vec

    delta = points - closest
    dot_val = np.einsum("ij,ij->i", delta, pseudo)
    unsigned_d = np.where(dist <= _ZERO_DIST_EPS, 0.0, dist)
    inside = (unsigned_d > 0.0) & (dot_val < -_CONTACT_MAP_EPS * unsigned_d)
    signed_d = np.where(inside, -unsigned_d, unsigned_d)
    return signed_d, unsigned_d


def _triangle_cdf_lt_per_face(faces: np.ndarray, areas: np.ndarray, values: np.ndarray, threshold: float) -> np.ndarray:
    """Exact per-face area of piecewise-linear scalar field on mesh strictly below ``threshold``."""
    tri_vals = np.sort(values[faces], axis=1)
    a = tri_vals[:, 0]
    b = tri_vals[:, 1]
    c = tri_vals[:, 2]
    frac = np.zeros(len(faces), dtype=np.float64)

    full = (threshold >= c) & (threshold > a)
    frac[full] = 1.0

    low = (threshold > a) & (threshold <= b) & (~full)
    if np.any(low):
        denom = (b[low] - a[low]) * (c[low] - a[low])
        frac[low] = ((threshold - a[low]) ** 2) / denom

    high = (threshold > b) & (threshold < c)
    if np.any(high):
        denom = (c[high] - a[high]) * (c[high] - b[high])
        frac[high] = 1.0 - ((c[high] - threshold) ** 2) / denom

    return areas * np.clip(frac, 0.0, 1.0)


def _triangle_cdf_lt(faces: np.ndarray, areas: np.ndarray, values: np.ndarray, threshold: float) -> float:
    """Exact area of piecewise-linear scalar field on mesh strictly below ``threshold``."""
    return float(np.sum(_triangle_cdf_lt_per_face(faces, areas, values, threshold)))


def _triangle_cdf_le_per_face(faces: np.ndarray, areas: np.ndarray, values: np.ndarray, threshold: float) -> np.ndarray:
    """Exact per-face area of piecewise-linear scalar field on mesh ``<= threshold``."""
    tri_vals = np.sort(values[faces], axis=1)
    a = tri_vals[:, 0]
    b = tri_vals[:, 1]
    c = tri_vals[:, 2]
    frac = np.zeros(len(faces), dtype=np.float64)

    full = threshold >= c
    frac[full] = 1.0

    low = (threshold >= a) & (threshold < b)
    if np.any(low):
        denom = (b[low] - a[low]) * (c[low] - a[low])
        frac[low] = ((threshold - a[low]) ** 2) / denom

    high = (threshold >= b) & (threshold < c)
    if np.any(high):
        denom = (c[high] - a[high]) * (c[high] - b[high])
        frac[high] = 1.0 - ((c[high] - threshold) ** 2) / denom

    return areas * np.clip(frac, 0.0, 1.0)


def _triangle_cdf_le(faces: np.ndarray, areas: np.ndarray, values: np.ndarray, threshold: float) -> float:
    """Exact area of piecewise-linear scalar field on mesh ``<= threshold``."""
    return float(np.sum(_triangle_cdf_le_per_face(faces, areas, values, threshold)))


def _bary_grid_template(k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Canonical SE(3)-invariant ``k x k`` barycentric triangle subdivision weights & sub-faces."""
    idx_map: dict[tuple[int, int], int] = {}
    w0_list: list[float] = []
    w1_list: list[float] = []
    w2_list: list[float] = []
    inv_k = 1.0 / float(k)
    for i in range(k + 1):
        for j in range(k + 1 - i):
            idx_map[(i, j)] = len(w0_list)
            w1 = i * inv_k
            w2 = j * inv_k
            w0_list.append(1.0 - w1 - w2)
            w1_list.append(w1)
            w2_list.append(w2)
    sub_faces: list[tuple[int, int, int]] = []
    for i in range(k):
        for j in range(k - i):
            sub_faces.append((idx_map[(i, j)], idx_map[(i + 1, j)], idx_map[(i, j + 1)]))
            if i + j < k - 1:
                sub_faces.append((idx_map[(i + 1, j)], idx_map[(i + 1, j + 1)], idx_map[(i, j + 1)]))
    return (
        np.asarray(w0_list, dtype=np.float64),
        np.asarray(w1_list, dtype=np.float64),
        np.asarray(w2_list, dtype=np.float64),
        np.asarray(sub_faces, dtype=np.int64),
    )


def _star_split_pen_area(
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    sd_tri: np.ndarray,
    witness_pt: np.ndarray,
    witness_sd: float,
    threshold: float,
) -> float:
    """Exact piecewise-linear penetration area on 3-triangle star split of ``(v0, v1, v2)`` at ``witness_pt``."""
    a0 = 0.5 * float(np.linalg.norm(np.cross(v1 - witness_pt, v2 - witness_pt)))
    a1 = 0.5 * float(np.linalg.norm(np.cross(v2 - witness_pt, v0 - witness_pt)))
    a2 = 0.5 * float(np.linalg.norm(np.cross(v0 - witness_pt, v1 - witness_pt)))
    sub_f = np.array([[1, 2, 3], [2, 0, 3], [0, 1, 3]], dtype=np.int64)
    sub_a = np.array([a0, a1, a2], dtype=np.float64)
    vals = np.array([float(sd_tri[0]), float(sd_tri[1]), float(sd_tri[2]), float(witness_sd)], dtype=np.float64)
    return _triangle_cdf_lt(sub_f, sub_a, vals, threshold)


def _star_split_band_area(
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    sd_tri: np.ndarray,
    witness_pt: np.ndarray,
    witness_sd: float,
    lo: float,
    hi: float,
) -> float:
    """Exact piecewise-linear in-band area on 3-triangle star split of ``(v0, v1, v2)`` at ``witness_pt``."""
    a0 = 0.5 * float(np.linalg.norm(np.cross(v1 - witness_pt, v2 - witness_pt)))
    a1 = 0.5 * float(np.linalg.norm(np.cross(v2 - witness_pt, v0 - witness_pt)))
    a2 = 0.5 * float(np.linalg.norm(np.cross(v0 - witness_pt, v1 - witness_pt)))
    sub_f = np.array([[1, 2, 3], [2, 0, 3], [0, 1, 3]], dtype=np.int64)
    sub_a = np.array([a0, a1, a2], dtype=np.float64)
    vals = np.array([float(sd_tri[0]), float(sd_tri[1]), float(sd_tri[2]), float(witness_sd)], dtype=np.float64)
    return max(0.0, _triangle_cdf_le(sub_f, sub_a, vals, hi) - _triangle_cdf_lt(sub_f, sub_a, vals, lo))


def _mesh_component_representatives(faces: np.ndarray, n_verts: int) -> list[int]:
    """Return one deterministic vertex index per connected component of referenced mesh faces."""
    if len(faces) == 0 or n_verts == 0:
        return []
    f0, f1, f2 = faces[:, 0], faces[:, 1], faces[:, 2]
    rows = np.concatenate((f0, f1, f1, f2, f2, f0))
    cols = np.concatenate((f1, f0, f2, f1, f0, f2))
    adj = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n_verts, n_verts))
    _, labels = connected_components(adj, directed=False, return_labels=True)
    used = np.unique(faces)
    seen: set[int] = set()
    reps: list[int] = []
    for vi in used.tolist():
        cid = int(labels[vi])
        if cid not in seen:
            seen.add(cid)
            reps.append(vi)
    return reps


def _point_to_tri_sq_dist(
    p: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Exact closest point on triangle ``(a, b, c)`` to ``p`` (Ericson Voronoi regions)."""
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = float(np.dot(ab, ap))
    d2 = float(np.dot(ac, ap))
    if d1 <= 0.0 and d2 <= 0.0:
        d = p - a
        return float(np.dot(d, d)), a
    bp = p - b
    d3 = float(np.dot(ab, bp))
    d4 = float(np.dot(ac, bp))
    if d3 >= 0.0 and d4 <= d3:
        d = p - b
        return float(np.dot(d, d)), b
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        denom = d1 - d3
        v = d1 / denom if denom > 0.0 else 0.0
        q = a + v * ab
        d = p - q
        return float(np.dot(d, d)), q
    cp = p - c
    d5 = float(np.dot(ab, cp))
    d6 = float(np.dot(ac, cp))
    if d6 >= 0.0 and d5 <= d6:
        d = p - c
        return float(np.dot(d, d)), c
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        denom = d2 - d6
        w = d2 / denom if denom > 0.0 else 0.0
        q = a + w * ac
        d = p - q
        return float(np.dot(d, d)), q
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        denom = (d4 - d3) + (d5 - d6)
        w = (d4 - d3) / denom if denom > 0.0 else 0.0
        q = b + w * (c - b)
        d = p - q
        return float(np.dot(d, d)), q
    denom = va + vb + vc
    if denom <= 0.0:
        d = p - a
        return float(np.dot(d, d)), a
    v = vb / denom
    w = vc / denom
    q = a + ab * v + ac * w
    d = p - q
    return float(np.dot(d, d)), q


def _seg_seg_sq_dist(
    p1: np.ndarray,
    q1: np.ndarray,
    p2: np.ndarray,
    q2: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Exact minimum squared distance between segments ``[p1, q1]`` and ``[p2, q2]`` (returns point on seg 1)."""
    d1 = q1 - p1
    d2 = q2 - p2
    r = p1 - p2
    a = float(np.dot(d1, d1))
    e = float(np.dot(d2, d2))
    f = float(np.dot(d2, r))
    if a <= 1e-24 and e <= 1e-24:
        return float(np.dot(r, r)), p1
    if a <= 1e-24:
        s = 0.0
        t = min(max(f / e, 0.0), 1.0)
    else:
        c = float(np.dot(d1, r))
        if e <= 1e-24:
            t = 0.0
            s = min(max(-c / a, 0.0), 1.0)
        else:
            b = float(np.dot(d1, d2))
            denom = a * e - b * b
            if denom > 1e-24:
                s = min(max((b * f - c * e) / denom, 0.0), 1.0)
            else:
                s = 0.0
            t = (b * s + f) / e
            if t < 0.0:
                t = 0.0
                s = min(max(-c / a, 0.0), 1.0)
            elif t > 1.0:
                t = 1.0
                s = min(max((b - c) / a, 0.0), 1.0)
    c1 = p1 + d1 * s
    c2 = p2 + d2 * t
    diff = c1 - c2
    return float(np.dot(diff, diff)), c1


def _tri_tri_min_distance(
    a0: np.ndarray,
    a1: np.ndarray,
    a2: np.ndarray,
    b0: np.ndarray,
    b1: np.ndarray,
    b2: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Exact minimum Euclidean distance between two 3D triangles; returns ``(dist, closest_pt_on_A)``."""
    best_sq = math.inf
    best_pt = a0
    for pa in (a0, a1, a2):
        sq, _ = _point_to_tri_sq_dist(pa, b0, b1, b2)
        if sq < best_sq:
            best_sq = sq
            best_pt = pa
    for pb in (b0, b1, b2):
        sq, qa = _point_to_tri_sq_dist(pb, a0, a1, a2)
        if sq < best_sq:
            best_sq = sq
            best_pt = qa
    edges_a = ((a0, a1), (a1, a2), (a2, a0))
    edges_b = ((b0, b1), (b1, b2), (b2, b0))
    for ea0, ea1 in edges_a:
        for eb0, eb1 in edges_b:
            sq, qa = _seg_seg_sq_dist(ea0, ea1, eb0, eb1)
            if sq < best_sq:
                best_sq = sq
                best_pt = qa
    return math.sqrt(max(0.0, best_sq)), best_pt


def _tri_tri_intersect_segment(
    a0: np.ndarray,
    a1: np.ndarray,
    a2: np.ndarray,
    b0: np.ndarray,
    b1: np.ndarray,
    b2: np.ndarray,
) -> tuple[bool, np.ndarray | None, np.ndarray | None, bool]:
    """Exact Möller triangle-triangle intersection segment ``(hit, S0, S1, is_strict_transverse)``.

    Returns non-None ``(S0, S1)`` whenever two non-coplanar triangles intersect along a line segment
    of length > 1e-12 mm. ``is_strict_transverse`` is True iff both triangles cross strictly through
    the other triangle's plane (or target strictly straddles crown's plane away from a mere flush
    touch), distinguishing true surface crossings from flush coplanar/edge contacts.
    """
    nb = np.cross(b1 - b0, b2 - b0)
    nb_n = float(np.linalg.norm(nb))
    if nb_n <= 1e-24:
        return False, None, None, False
    ub = nb / nb_n

    da0 = float(np.dot(a0 - b0, ub))
    da1 = float(np.dot(a1 - b0, ub))
    da2 = float(np.dot(a2 - b0, ub))
    if abs(da0) <= 1e-12:
        da0 = 0.0
    if abs(da1) <= 1e-12:
        da1 = 0.0
    if abs(da2) <= 1e-12:
        da2 = 0.0
    if (da0 > 0.0 and da1 > 0.0 and da2 > 0.0) or (da0 < 0.0 and da1 < 0.0 and da2 < 0.0):
        return False, None, None, False

    na = np.cross(a1 - a0, a2 - a0)
    na_n = float(np.linalg.norm(na))
    if na_n <= 1e-24:
        return False, None, None, False
    ua = na / na_n

    db0 = float(np.dot(b0 - a0, ua))
    db1 = float(np.dot(b1 - a0, ua))
    db2 = float(np.dot(b2 - a0, ua))
    if abs(db0) <= 1e-12:
        db0 = 0.0
    if abs(db1) <= 1e-12:
        db1 = 0.0
    if abs(db2) <= 1e-12:
        db2 = 0.0
    if (db0 > 0.0 and db1 > 0.0 and db2 > 0.0) or (db0 < 0.0 and db1 < 0.0 and db2 < 0.0):
        return False, None, None, False

    d_vec = np.cross(ua, ub)
    d_n = float(np.linalg.norm(d_vec))
    if d_n <= 1e-11:
        # Parallel or coplanar: never a transverse cut segment.
        return False, None, None, False
    d_hat = d_vec / d_n

    def _plane_slice(
        v0: np.ndarray,
        v1: np.ndarray,
        v2: np.ndarray,
        s0: float,
        s1: float,
        s2: float,
    ) -> tuple[float, float, np.ndarray, np.ndarray] | None:
        pts: list[np.ndarray] = []
        verts = (v0, v1, v2)
        ds = (s0, s1, s2)
        for idx in range(3):
            if ds[idx] == 0.0:
                pts.append(verts[idx])
            nxt = (idx + 1) % 3
            if ds[idx] * ds[nxt] < 0.0:
                t = ds[idx] / (ds[idx] - ds[nxt])
                pts.append(verts[idx] + t * (verts[nxt] - verts[idx]))
        if not pts:
            return None
        ts = [float(np.dot(pt, d_hat)) for pt in pts]
        i_min = int(np.argmin(ts))
        i_max = int(np.argmax(ts))
        return ts[i_min], ts[i_max], pts[i_min], pts[i_max]

    sl_a = _plane_slice(a0, a1, a2, da0, da1, da2)
    sl_b = _plane_slice(b0, b1, b2, db0, db1, db2)
    if sl_a is None or sl_b is None:
        return False, None, None, False

    ta0, ta1, pa0, pa1 = sl_a
    tb0, tb1, _, _ = sl_b
    t0 = ta0 if ta0 >= tb0 else tb0
    t1 = ta1 if ta1 <= tb1 else tb1
    if t1 < t0 - 1e-11:
        return False, None, None, False
    if t1 <= t0 + 1e-11:
        return True, None, None, False

    span_a = ta1 - ta0
    if span_a <= 1e-12:
        return True, None, None, False
    f0 = min(max((t0 - ta0) / span_a, 0.0), 1.0)
    f1 = min(max((t1 - ta0) / span_a, 0.0), 1.0)
    seg0 = pa0 + f0 * (pa1 - pa0)
    seg1 = pa0 + f1 * (pa1 - pa0)
    if float(np.linalg.norm(seg1 - seg0)) <= 1e-12:
        return True, None, None, False

    a_straddles = (min(da0, da1, da2) < -1e-9) and (max(da0, da1, da2) > 1e-9)
    b_straddles = (min(db0, db1, db2) < -1e-9) and (max(db0, db1, db2) > 1e-9)
    is_transverse = bool(a_straddles and b_straddles)
    if (not is_transverse) and b_straddles:
        # Handle target strictly crossing crown's plane along an interior edge (e.g. diagonal seam).
        seg_mid = 0.5 * (seg0 + seg1)
        sq_a, _ = _point_to_tri_sq_dist(seg_mid, a0, a1, a2)
        if sq_a <= 1e-16:
            is_transverse = True
    return True, seg0, seg1, is_transverse


def _poly2d_area_and_centroid(poly: list[tuple[float, float]]) -> tuple[float, float, float]:
    """Unsigned area and exact centroid of a convex 2D polygon."""
    n = len(poly)
    if n < 3:
        return 0.0, 0.0, 0.0
    a2 = 0.0
    cx = 0.0
    cy = 0.0
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        cr = x0 * y1 - x1 * y0
        a2 += cr
        cx += (x0 + x1) * cr
        cy += (y0 + y1) * cr
    if abs(a2) <= 1e-24:
        return 0.0, 0.0, 0.0
    inv = 1.0 / (3.0 * a2)
    return 0.5 * abs(a2), cx * inv, cy * inv


def _split_poly2d_by_line(
    poly: list[tuple[float, float]],
    nx: float,
    ny: float,
    c: float,
) -> list[list[tuple[float, float]]]:
    """Split one convex 2D polygon along line ``nx*x + ny*y == c`` via Sutherland-Hodgman."""
    ds = [nx * x + ny * y - c for x, y in poly]
    if all(d >= -1e-12 for d in ds) or all(d <= 1e-12 for d in ds):
        return [poly]
    pos: list[tuple[float, float]] = []
    neg: list[tuple[float, float]] = []
    n = len(poly)
    for i in range(n):
        p0 = poly[i]
        p1 = poly[(i + 1) % n]
        d0 = ds[i]
        d1 = ds[(i + 1) % n]
        if d0 >= -1e-12:
            pos.append(p0)
        if d0 <= 1e-12:
            neg.append(p0)
        if (d0 > 1e-12 and d1 < -1e-12) or (d0 < -1e-12 and d1 > 1e-12):
            t = d0 / (d0 - d1)
            ip = (p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1]))
            pos.append(ip)
            neg.append(ip)
    out: list[list[tuple[float, float]]] = []
    for piece in (pos, neg):
        if len(piece) >= 3:
            area_p, _, _ = _poly2d_area_and_centroid(piece)
            if area_p > 1e-14:
                out.append(piece)
    return out if out else [poly]


def _clip_tri_by_segments_2d(
    a0: np.ndarray,
    a1: np.ndarray,
    a2: np.ndarray,
    segments: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, list[list[tuple[float, float]]]] | None:
    """Partition crown triangle ``(a0, a1, a2)`` into exact convex sub-polygons along intersection lines."""
    e1 = a1 - a0
    e1_n = float(np.linalg.norm(e1))
    if e1_n <= 1e-12:
        return None
    eu = e1 / e1_n
    n_vec = np.cross(e1, a2 - a0)
    n_n = float(np.linalg.norm(n_vec))
    if n_n <= 1e-18:
        return None
    ua = n_vec / n_n
    ev = np.cross(ua, eu)

    u1 = e1_n
    u2 = float(np.dot(a2 - a0, eu))
    v2 = float(np.dot(a2 - a0, ev))

    lines: list[tuple[float, float, float]] = []
    for s0, s1 in segments:
        r0 = s0 - a0
        r1 = s1 - a0
        p0u, p0v = float(np.dot(r0, eu)), float(np.dot(r0, ev))
        p1u, p1v = float(np.dot(r1, eu)), float(np.dot(r1, ev))
        du, dv = p1u - p0u, p1v - p0v
        seg_l = math.hypot(du, dv)
        if seg_l <= 1e-12:
            continue
        nx, ny = -dv / seg_l, du / seg_l
        c = nx * p0u + ny * p0v
        if nx < -1e-12 or (abs(nx) <= 1e-12 and ny < 0.0):
            nx, ny, c = -nx, -ny, -c
        dup = False
        for lx, ly, lc in lines:
            if abs(lx - nx) <= 1e-8 and abs(ly - ny) <= 1e-8 and abs(lc - c) <= 1e-8:
                dup = True
                break
        if not dup:
            lines.append((nx, ny, c))
            if len(lines) > 24:
                return None

    if not lines:
        return None

    polys: list[list[tuple[float, float]]] = [[(0.0, 0.0), (u1, 0.0), (u2, v2)]]
    for nx, ny, c in lines:
        nxt_polys: list[list[tuple[float, float]]] = []
        for poly in polys:
            nxt_polys.extend(_split_poly2d_by_line(poly, nx, ny, c))
            if len(nxt_polys) > 512:
                return None
        polys = nxt_polys
    return eu, ev, polys


def _find_aabb_candidate_pairs(
    cv0: np.ndarray,
    cv1: np.ndarray,
    cv2: np.ndarray,
    cand_crown_ids: np.ndarray,
    accel: _MeshQueryAccel,
    pad: float,
) -> list[tuple[int, int]]:
    """Chunked vectorized exact AABB-overlap triangle pair finder within distance ``pad``."""
    n_src = len(cand_crown_ids)
    n_dst = len(accel.faces)
    if n_src == 0 or n_dst == 0:
        return []
    s0 = cv0[cand_crown_ids]
    s1 = cv1[cand_crown_ids]
    s2 = cv2[cand_crown_ids]
    s_min = np.minimum(np.minimum(s0, s1), s2)
    s_max = np.maximum(np.maximum(s0, s1), s2)
    pad_sq = pad * pad
    pairs: list[tuple[int, int]] = []
    chunk = max(1, 262_144 // max(n_dst, 1))
    for start in range(0, n_src, chunk):
        end = min(n_src, start + chunk)
        cmin = s_min[start:end]
        cmax = s_max[start:end]
        ov = (
            (cmin[:, None, 0] <= accel.tri_max[None, :, 0] + pad)
            & (cmax[:, None, 0] >= accel.tri_min[None, :, 0] - pad)
            & (cmin[:, None, 1] <= accel.tri_max[None, :, 1] + pad)
            & (cmax[:, None, 1] >= accel.tri_min[None, :, 1] - pad)
            & (cmin[:, None, 2] <= accel.tri_max[None, :, 2] + pad)
            & (cmax[:, None, 2] >= accel.tri_min[None, :, 2] - pad)
        )
        si, di = np.nonzero(ov)
        if len(si) == 0:
            continue
        if pad > 1e-6:
            # Exact box-to-box Euclidean distance filter avoids corner-of-AABB false candidates.
            dx = np.maximum(0.0, np.maximum(cmin[si, 0] - accel.tri_max[di, 0], accel.tri_min[di, 0] - cmax[si, 0]))
            dy = np.maximum(0.0, np.maximum(cmin[si, 1] - accel.tri_max[di, 1], accel.tri_min[di, 1] - cmax[si, 1]))
            dz = np.maximum(0.0, np.maximum(cmin[si, 2] - accel.tri_max[di, 2], accel.tri_min[di, 2] - cmax[si, 2]))
            keep = (dx * dx + dy * dy + dz * dz) <= pad_sq
            si = si[keep]
            di = di[keep]
        for s_loc, d_id in zip(si.tolist(), di.tolist()):
            pairs.append((int(cand_crown_ids[start + s_loc]), int(d_id)))
    return pairs


def _measure_context_contact(
    crown_local: np.ndarray,
    crown_faces: np.ndarray,
    crown_areas: np.ndarray,
    crown_closed: bool,
    origin: np.ndarray,
    target_mesh,
    role: str,
    band_mm: tuple[float, float],
    penetration_tol_mm: float,
) -> tuple[
    np.ndarray | None,
    np.ndarray | None,
    float | None,
    float | None,
    float | None,
    str,
    float | None,
    bool,
]:
    target_v, target_f, target_closed = _validate_contact_map_mesh(target_mesh, role)
    target_local = np.ascontiguousarray(target_v - origin, dtype=np.float64)
    accel = _MeshQueryAccel(target_local, target_f)
    open_pseudo = None if target_closed else _angle_weighted_pseudonormals(accel)

    def _eval_target_sd(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if target_closed:
            sd_q, _, _, _ = accel.signed_distances_with_tri(pts)
            sd_q = np.where(np.abs(sd_q) <= _ZERO_DIST_EPS, 0.0, sd_q)
            return sd_q, np.abs(sd_q)
        return _open_surface_signed_distances(accel, pts, pseudonormals=open_pseudo)

    signed_d_orig, unsigned_d_orig = _eval_target_sd(crown_local)
    if not (np.all(np.isfinite(signed_d_orig)) and np.all(np.isfinite(unsigned_d_orig))):
        raise CrownEvalError(f"Non-finite surface distance computed for {role}")

    # Keep original per-vertex signed/unsigned distance arrays strictly immutable (never overwrite with face depths).
    signed_ro = np.ascontiguousarray(
        np.where(np.abs(signed_d_orig) <= _ZERO_DIST_EPS, 0.0, signed_d_orig), dtype=np.float64
    )
    unsigned_ro = np.ascontiguousarray(np.abs(signed_ro), dtype=np.float64)
    signed_ro.setflags(write=False)
    unsigned_ro.setflags(write=False)
    arr_min = float(np.min(signed_ro))
    arr_max = float(np.max(signed_ro))

    lo, hi = band_mm
    face_pen = _triangle_cdf_lt_per_face(crown_faces, crown_areas, signed_ro, -penetration_tol_mm)
    face_band = np.maximum(
        0.0,
        _triangle_cdf_le_per_face(crown_faces, crown_areas, signed_ro, hi)
        - _triangle_cdf_lt_per_face(crown_faces, crown_areas, signed_ro, lo),
    )

    interior_min_clr: float | None = None
    solid_containment = False
    has_open_transverse = False
    has_open_inside_crown = False

    def _record_interior(val: float) -> None:
        nonlocal interior_min_clr
        if not math.isfinite(val):
            return
        if interior_min_clr is None or val < interior_min_clr:
            interior_min_clr = val

    crown_min = crown_local.min(axis=0)
    crown_max = crown_local.max(axis=0)
    band_pad = max(hi, 0.0) + 1e-9
    bboxes_overlap_0 = bool(np.all((crown_min <= accel.bbox_max + 1e-9) & (crown_max >= accel.bbox_min - 1e-9)))
    bboxes_within_band = bool(
        np.all((crown_min <= accel.bbox_max + band_pad) & (crown_max >= accel.bbox_min - band_pad))
    )

    if bboxes_within_band:
        cv0 = crown_local[crown_faces[:, 0]]
        cv1 = crown_local[crown_faces[:, 1]]
        cv2 = crown_local[crown_faces[:, 2]]
        max_edge = np.maximum(
            np.maximum(np.linalg.norm(cv1 - cv0, axis=1), np.linalg.norm(cv2 - cv1, axis=1)),
            np.linalg.norm(cv0 - cv2, axis=1),
        )
        hit_face_set: set[int] = set()
        segs_by_face: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
        transverse_segs_by_face: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
        crown_accel: _MeshQueryAccel | None = None
        rev_min_by_face: dict[int, float] = {}
        rev_pt_by_face: dict[int, np.ndarray] = {}
        rev_witnesses: list[tuple[float, np.ndarray]] = []

        if bboxes_overlap_0:
            # Find ALL crown triangles whose exact sphere bound allows intersection with target (not only all-positive ones).
            int_cand_mask = np.all(unsigned_ro[crown_faces] <= max_edge[:, None] + 1e-9, axis=1)
            int_cand_ids = np.flatnonzero(int_cand_mask)
            if len(int_cand_ids) > 0:
                int_tris = np.stack((cv0[int_cand_ids], cv1[int_cand_ids], cv2[int_cand_ids]), axis=1)
                may_hit = _triangles_may_intersect_mesh(int_tris, accel)
                may_ids = int_cand_ids[may_hit]
                if len(may_ids) > 0:
                    cand_pairs = _find_aabb_candidate_pairs(cv0, cv1, cv2, may_ids, accel, 1e-9)
                    for fi, fj in cand_pairs:
                        hit, s0, s1, is_trans = _tri_tri_intersect_segment(
                            cv0[fi], cv1[fi], cv2[fi], accel.v0[fj], accel.v1[fj], accel.v2[fj]
                        )
                        if hit:
                            hit_face_set.add(fi)
                            if s0 is not None and s1 is not None:
                                segs_by_face.setdefault(fi, []).append((s0, s1))
                                if is_trans:
                                    transverse_segs_by_face.setdefault(fi, []).append((s0, s1))
                                    if not target_closed:
                                        has_open_transverse = True

            # Reverse check & per-component solid containment when crown is closed.
            if crown_closed:
                crown_accel = _MeshQueryAccel(crown_local, crown_faces)
                cand_blocks: list[np.ndarray] = []
                t_v_in = np.all(
                    (target_local > crown_accel.bbox_min - 1e-9) & (target_local < crown_accel.bbox_max + 1e-9),
                    axis=1,
                )
                if np.any(t_v_in):
                    cand_blocks.append(target_local[t_v_in])
                t_c_in = np.all(
                    (accel.centroids > crown_accel.bbox_min - 1e-9)
                    & (accel.centroids < crown_accel.bbox_max + 1e-9),
                    axis=1,
                )
                if np.any(t_c_in):
                    c_in_pts = accel.centroids[t_c_in]
                    if len(c_in_pts) > 16384:
                        step_c = max(1, len(c_in_pts) // 16384)
                        c_in_pts = c_in_pts[::step_c]
                    cand_blocks.append(c_in_pts)
                # Always include 1 representative vertex per target connected component for exact containment.
                comp_reps = _mesh_component_representatives(target_f, len(target_local))
                rep_pts = target_local[np.asarray(comp_reps, dtype=np.int64)] if comp_reps else np.empty((0, 3))
                if len(rep_pts) > 0:
                    cand_blocks.append(rep_pts)

                if cand_blocks:
                    t_cand_pts = cand_blocks[0] if len(cand_blocks) == 1 else np.vstack(cand_blocks)
                    sd_rev, cl_rev, inside_rev, rev_tri = crown_accel.signed_distances_with_tri(t_cand_pts)
                    if np.any(inside_rev):
                        in_idx = np.flatnonzero(inside_rev)
                        rev_deepest = float(np.min(sd_rev[in_idx]))
                        if not target_closed and rev_deepest < -_ZERO_DIST_EPS:
                            try:
                                bnb_open_d, _, _ = _max_penetration_bnb(
                                    accel, crown_accel, initial_depth=max(0.0, -rev_deepest)
                                )
                            except CrownError as exc:
                                raise CrownEvalError(str(exc)) from exc
                            rev_deepest = min(rev_deepest, -float(bnb_open_d))
                            has_open_inside_crown = True
                            _record_interior(rev_deepest)
                            if not has_open_transverse:
                                solid_containment = True
                        # Complete/disjoint component containment (P1-9 & P1-1): preserve inside witness independently
                        # of projected crown points whenever a closed or open target component sits inside crown.
                        if len(rep_pts) > 0:
                            rep_in_slice = inside_rev[-len(rep_pts) :]
                            if bool(np.any(rep_in_slice)) and (not hit_face_set):
                                solid_containment = True
                                _record_interior(rev_deepest)
                            elif bool(np.any(rep_in_slice)):
                                # Check if any individual closed target component has zero intersecting faces
                                # yet lies strictly inside crown (multi-component disjoint containment).
                                t_f0, t_f1, t_f2 = target_f[:, 0], target_f[:, 1], target_f[:, 2]
                                t_rows = np.concatenate((t_f0, t_f1, t_f1, t_f2, t_f2, t_f0))
                                t_cols = np.concatenate((t_f1, t_f0, t_f2, t_f1, t_f0, t_f2))
                                t_adj = csr_matrix(
                                    (np.ones(len(t_rows), dtype=np.int8), (t_rows, t_cols)),
                                    shape=(len(target_local), len(target_local)),
                                )
                                n_tc, t_v_lbl = connected_components(t_adj, directed=False, return_labels=True)
                                if n_tc > 1:
                                    # Build set of target components that actually touch/intersect crown.
                                    t_face_lbl = t_v_lbl[t_f0]
                                    all_cand_pairs = _find_aabb_candidate_pairs(
                                        cv0, cv1, cv2, np.asarray(sorted(hit_face_set), dtype=np.int64), accel, 1e-9
                                    )
                                    touched_tc: set[int] = set()
                                    for fi_p, fj_p in all_cand_pairs:
                                        h_p, _, _, _ = _tri_tri_intersect_segment(
                                            cv0[fi_p], cv1[fi_p], cv2[fi_p], accel.v0[fj_p], accel.v1[fj_p], accel.v2[fj_p]
                                        )
                                        if h_p:
                                            touched_tc.add(int(t_face_lbl[fj_p]))
                                    for rep_k, rep_vi in enumerate(comp_reps):
                                        if bool(rep_in_slice[rep_k]) and int(t_v_lbl[rep_vi]) not in touched_tc:
                                            solid_containment = True
                                            _record_interior(rev_deepest)
                                            break
                        cl_pts_in = cl_rev[in_idx]
                        cl_sd_in, _ = _eval_target_sd(cl_pts_in)
                        for local_j, idx_in in enumerate(in_idx.tolist()):
                            d_crown_pt = float(cl_sd_in[local_j])
                            d_rev_val = float(sd_rev[idx_in])
                            if d_crown_pt < -_ZERO_DIST_EPS:
                                f_id = int(rev_tri[idx_in])
                                hit_face_set.add(f_id)
                                d_eff = d_crown_pt if d_crown_pt <= d_rev_val else d_rev_val
                                prev_d = rev_min_by_face.get(f_id)
                                if prev_d is None or d_eff < prev_d:
                                    rev_min_by_face[f_id] = d_eff
                                    rev_pt_by_face[f_id] = cl_pts_in[local_j].copy()
                                rev_witnesses.append((d_eff, cl_pts_in[local_j].copy()))
                                _record_interior(d_eff)

            # Exact pose-invariant penetration area via 2D intersection-line polygon clipping (P2-5 & P1-8).
            clipped_faces: set[int] = set()
            fallback_refine_ids: list[int] = []
            for fi in sorted(segs_by_face.keys()):
                clip_res = _clip_tri_by_segments_2d(cv0[fi], cv1[fi], cv2[fi], segs_by_face[fi])
                if clip_res is None:
                    fallback_refine_ids.append(fi)
                    continue
                eu, ev, polys = clip_res
                a0_fi = cv0[fi]
                poly_areas: list[float] = []
                poly_centroids_3d: list[np.ndarray] = []
                for poly in polys:
                    ar, cu, cv_c = _poly2d_area_and_centroid(poly)
                    if ar > 1e-14:
                        poly_areas.append(ar)
                        poly_centroids_3d.append(a0_fi + cu * eu + cv_c * ev)
                if not poly_centroids_3d:
                    fallback_refine_ids.append(fi)
                    continue
                c_arr = np.asarray(poly_centroids_3d, dtype=np.float64)
                c_sd, _ = _eval_target_sd(c_arr)
                if not np.all(np.isfinite(c_sd)):
                    raise CrownEvalError(f"Non-finite clipped polygon signed distance for {role}")

                fi_pen = 0.0
                fi_min_sd = float(np.min(c_sd))
                for p_idx, poly in enumerate(polys):
                    ar = poly_areas[p_idx]
                    sd_c = float(c_sd[p_idx])
                    if sd_c < -_ZERO_DIST_EPS:
                        _record_interior(sd_c)
                        if penetration_tol_mm <= 0.0:
                            fi_pen += ar
                        else:
                            # Subdivide inside polygon against -penetration_tol_mm threshold.
                            pts_3d = np.asarray([a0_fi + pu * eu + pv * ev for pu, pv in poly], dtype=np.float64)
                            v_sd_p, _ = _eval_target_sd(pts_3d)
                            p_min = min(sd_c, float(np.min(v_sd_p)))
                            if p_min < -_ZERO_DIST_EPS:
                                _record_interior(p_min)
                            if sd_c < -penetration_tol_mm and bool(np.all(v_sd_p < -penetration_tol_mm)):
                                fi_pen += ar
                            else:
                                # Fan-triangulate convex sub-polygon from centroid and refine with k_sub=8.
                                w0_s, w1_s, w2_s, sf_s = _bary_grid_template(8)
                                c3 = poly_centroids_3d[p_idx]
                                n_v_p = len(poly)
                                for ek in range(n_v_p):
                                    p_a = pts_3d[ek]
                                    p_b = pts_3d[(ek + 1) % n_v_p]
                                    tri_a = 0.5 * float(np.linalg.norm(np.cross(p_a - c3, p_b - c3)))
                                    if tri_a <= 1e-14:
                                        continue
                                    gpts = w0_s[:, None] * c3 + w1_s[:, None] * p_a + w2_s[:, None] * p_b
                                    gsd, _ = _eval_target_sd(gpts)
                                    gmin = float(np.min(gsd))
                                    if gmin < -_ZERO_DIST_EPS:
                                        _record_interior(gmin)
                                    sa = np.full(len(sf_s), tri_a / float(len(sf_s)), dtype=np.float64)
                                    fi_pen += _triangle_cdf_lt(sf_s, sa, gsd, -penetration_tol_mm)
                face_pen[fi] = fi_pen
                clipped_faces.add(fi)
                if fi in rev_min_by_face and rev_min_by_face[fi] < fi_min_sd:
                    _record_interior(rev_min_by_face[fi])

            # For open targets with strict transverse intersections: probe both sides of every transverse segment.
            if (not target_closed) and transverse_segs_by_face:
                probe_list: list[np.ndarray] = []
                for fi, t_segs in transverse_segs_by_face.items():
                    n_a = np.cross(cv1[fi] - cv0[fi], cv2[fi] - cv0[fi])
                    n_an = float(np.linalg.norm(n_a))
                    if n_an <= 1e-18:
                        continue
                    ua = n_a / n_an
                    tri_h = 2.0 * float(crown_areas[fi]) / max(float(max_edge[fi]), 1e-9)
                    step_eps = min(1e-3, 0.1 * tri_h)
                    for s0, s1 in t_segs:
                        sd_vec = s1 - s0
                        sd_n = float(np.linalg.norm(sd_vec))
                        if sd_n <= 1e-12:
                            continue
                        t_perp = np.cross(ua, sd_vec / sd_n)
                        mid = 0.5 * (s0 + s1)
                        probe_list.append(mid + step_eps * t_perp)
                        probe_list.append(mid - step_eps * t_perp)
                if probe_list:
                    pr_sd, _ = _eval_target_sd(np.asarray(probe_list, dtype=np.float64))
                    pr_min = float(np.min(pr_sd))
                    if pr_min < -_ZERO_DIST_EPS:
                        _record_interior(pr_min)

            # Fallback barycentric refinement for any hit face not analytically clipped (e.g. >24 cut lines or rev-only).
            refine_ids_set: set[int] = set(fallback_refine_ids)
            for fi in sorted(hit_face_set):
                if fi in clipped_faces:
                    continue
                tri_sd = signed_ro[crown_faces[fi]]
                min_v_sd = float(np.min(tri_sd))
                if bool(np.all(tri_sd >= -penetration_tol_mm)) or (
                    fi in rev_min_by_face and rev_min_by_face[fi] < min_v_sd - 1e-9
                ):
                    refine_ids_set.add(fi)
            if refine_ids_set:
                refine_ids_list = sorted(refine_ids_set)
                n_ref = len(refine_ids_list)
                k_sub = 20 if n_ref <= 64 else (8 if n_ref <= 256 else (4 if n_ref <= 1024 else 2))
                w0, w1, w2, sub_faces = _bary_grid_template(k_sub)
                n_grid = len(w0)
                n_sub_tris = len(sub_faces)
                ref_ids = np.asarray(refine_ids_list, dtype=np.int64)
                grid_pts = (
                    w0[None, :, None] * cv0[ref_ids][:, None, :]
                    + w1[None, :, None] * cv1[ref_ids][:, None, :]
                    + w2[None, :, None] * cv2[ref_ids][:, None, :]
                ).reshape(n_ref * n_grid, 3)
                grid_sd_all, _ = _eval_target_sd(grid_pts)
                if not np.all(np.isfinite(grid_sd_all)):
                    raise CrownEvalError(f"Non-finite interior surface distance computed for {role}")
                grid_sd = grid_sd_all.reshape(n_ref, n_grid)
                for m_idx, fi in enumerate(refine_ids_list):
                    sd_m = grid_sd[m_idx]
                    d_grid_min = float(np.min(sd_m))
                    d_rev = rev_min_by_face.get(fi, math.inf)
                    d_fi = d_grid_min if d_grid_min <= d_rev else d_rev
                    tri_v = crown_faces[fi]
                    orig_min_v = float(np.min(signed_ro[tri_v]))
                    sub_areas = np.full(n_sub_tris, float(crown_areas[fi]) / float(n_sub_tris), dtype=np.float64)
                    ref_pen = _triangle_cdf_lt(sub_faces, sub_areas, sd_m, -penetration_tol_mm)
                    ref_band = max(
                        0.0,
                        _triangle_cdf_le(sub_faces, sub_areas, sd_m, hi)
                        - _triangle_cdf_lt(sub_faces, sub_areas, sd_m, lo),
                    )
                    if d_fi < -_ZERO_DIST_EPS and (d_fi < orig_min_v - 1e-12 or ref_pen > float(face_pen[fi]) + 1e-12):
                        if d_fi < -penetration_tol_mm and abs(d_fi) > _ZERO_DIST_EPS and ref_pen <= 0.0:
                            w_pt = rev_pt_by_face.get(fi, (cv0[fi] + cv1[fi] + cv2[fi]) / 3.0)
                            ref_pen = max(
                                ref_pen,
                                _star_split_pen_area(
                                    cv0[fi], cv1[fi], cv2[fi], signed_ro[tri_v], w_pt, d_fi, -penetration_tol_mm
                                ),
                            )
                        face_pen[fi] = max(float(face_pen[fi]), ref_pen)
                        face_band[fi] = ref_band
                        _record_interior(d_fi)

            # Exact BnB penetration witness whenever target is closed (handles deep interior pockets & off-grid bars).
            cur_min_sd = arr_min if interior_min_clr is None else min(arr_min, interior_min_clr)
            buried_ids = (
                np.flatnonzero(np.all(signed_ro[crown_faces] < -_ZERO_DIST_EPS, axis=1))
                if target_closed
                else np.empty((0,), dtype=np.int64)
            )
            if target_closed and (hit_face_set or len(buried_ids) > 0):
                cur_depth = max(0.0, -cur_min_sd)
                if crown_closed:
                    assert crown_accel is not None
                    bnb_src_accel = crown_accel
                    bnb_face_map = None
                else:
                    bnb_face_map = np.asarray(sorted(hit_face_set.union(buried_ids.tolist())), dtype=np.int64)
                    sub_faces_raw = crown_faces[bnb_face_map]
                    sub_u, sub_inv = np.unique(sub_faces_raw, return_inverse=True)
                    bnb_src_accel = _MeshQueryAccel(
                        np.ascontiguousarray(crown_local[sub_u], dtype=np.float64),
                        np.ascontiguousarray(sub_inv.reshape(-1, 3), dtype=np.int64),
                    )
                try:
                    bnb_d, bnb_src, _ = _max_penetration_bnb(bnb_src_accel, accel, initial_depth=cur_depth)
                    bnb_best = bnb_d
                    bnb_dst2 = None
                    if crown_closed:
                        assert crown_accel is not None
                        bnb_d2, _, bnb_dst2 = _max_penetration_bnb(accel, crown_accel, initial_depth=bnb_d)
                        bnb_best = bnb_d2
                except CrownError as exc:
                    raise CrownEvalError(str(exc)) from exc
                bnb_w_pt: np.ndarray | None = None
                if bnb_best > cur_depth + _ZERO_DIST_EPS:
                    bnb_w_pt = bnb_dst2 if (bnb_best > bnb_d and bnb_dst2 is not None) else bnb_src
                    _record_interior(-float(bnb_best))

                best_int_d = arr_min if interior_min_clr is None else min(arr_min, interior_min_clr)
                if (
                    (not solid_containment)
                    and best_int_d < -penetration_tol_mm
                    and abs(best_int_d) > _ZERO_DIST_EPS
                    and float(np.sum(face_pen)) <= 0.0
                ):
                    cand_star_ids = sorted(hit_face_set.union(buried_ids.tolist()))
                    if not cand_star_ids:
                        cand_star_ids = [int(np.argmin(np.min(signed_ro[crown_faces], axis=1)))]
                    witness_pts: list[np.ndarray] = []
                    if bnb_w_pt is not None and (-float(bnb_best) <= best_int_d + 1e-6):
                        witness_pts.append(bnb_w_pt)
                    if rev_witnesses:
                        min_rw = min(rw[0] for rw in rev_witnesses)
                        if min_rw <= best_int_d + 1e-6:
                            for rw_d, rw_pt in rev_witnesses:
                                if rw_d <= min_rw + 1e-6:
                                    witness_pts.append(rw_pt)
                    if not witness_pts:
                        if bnb_w_pt is not None:
                            witness_pts.append(bnb_w_pt)
                        else:
                            fi_fb = cand_star_ids[0]
                            witness_pts.append((cv0[fi_fb] + cv1[fi_fb] + cv2[fi_fb]) / 3.0)

                    # Evaluate star-split penetration area across every crown face incident to the deepest witness(es),
                    # averaging tied projections per face so diagonal/edge/vertex ties remain SE(3)-invariant.
                    face_proj_pts: dict[int, list[np.ndarray]] = {}
                    for wp in witness_pts:
                        best_f_dist = math.inf
                        f_projs: list[tuple[int, float, np.ndarray]] = []
                        for fi_c in cand_star_ids:
                            sq_c, q_c = _point_to_tri_sq_dist(wp, cv0[fi_c], cv1[fi_c], cv2[fi_c])
                            dist_c = math.sqrt(max(0.0, sq_c))
                            if dist_c < best_f_dist:
                                best_f_dist = dist_c
                            f_projs.append((fi_c, dist_c, q_c))
                        for fi_c, dist_c, q_c in f_projs:
                            if dist_c <= best_f_dist + 1e-5:
                                face_proj_pts.setdefault(fi_c, []).append(q_c)

                    for fi_c, q_list in face_proj_pts.items():
                        q_mean = np.mean(np.asarray(q_list, dtype=np.float64), axis=0)
                        _, q_on_tri = _point_to_tri_sq_dist(q_mean, cv0[fi_c], cv1[fi_c], cv2[fi_c])
                        tri_v = crown_faces[fi_c]
                        face_pen[fi_c] = max(
                            float(face_pen[fi_c]),
                            _star_split_pen_area(
                                cv0[fi_c],
                                cv1[fi_c],
                                cv2[fi_c],
                                signed_ro[tri_v],
                                q_on_tri,
                                best_int_d,
                                -penetration_tol_mm,
                            ),
                        )

        # Positive face-interior gap detection & bounded in-band integration (P2-6).
        # Finds exact triangle-pair minimum distances within the upper contact band even with zero intersections.
        if hi >= 0.0:
            band_cand_mask = np.all(unsigned_ro[crown_faces] <= max_edge[:, None] + band_pad, axis=1) & (
                np.min(signed_ro[crown_faces], axis=1) > max(lo, 0.0) - 1e-9
            )
            band_cand_ids = np.flatnonzero(band_cand_mask)
            if len(band_cand_ids) > 0:
                band_pairs = _find_aabb_candidate_pairs(cv0, cv1, cv2, band_cand_ids, accel, band_pad)
                best_pair_d: dict[int, float] = {}
                best_pair_pt: dict[int, np.ndarray] = {}
                for fi, fj in band_pairs:
                    cur_f_best = best_pair_d.get(fi, band_pad)
                    # Exact AABB box-distance skip against already-found tighter bound on fi.
                    d_box_x = max(0.0, float(min(cv0[fi, 0], cv1[fi, 0], cv2[fi, 0]) - accel.tri_max[fj, 0]), float(accel.tri_min[fj, 0] - max(cv0[fi, 0], cv1[fi, 0], cv2[fi, 0])))
                    if d_box_x > cur_f_best:
                        continue
                    d_box_y = max(0.0, float(min(cv0[fi, 1], cv1[fi, 1], cv2[fi, 1]) - accel.tri_max[fj, 1]), float(accel.tri_min[fj, 1] - max(cv0[fi, 1], cv1[fi, 1], cv2[fi, 1])))
                    if d_box_y > cur_f_best:
                        continue
                    d_box_z = max(0.0, float(min(cv0[fi, 2], cv1[fi, 2], cv2[fi, 2]) - accel.tri_max[fj, 2]), float(accel.tri_min[fj, 2] - max(cv0[fi, 2], cv1[fi, 2], cv2[fi, 2])))
                    if d_box_x * d_box_x + d_box_y * d_box_y + d_box_z * d_box_z > cur_f_best * cur_f_best:
                        continue
                    d_tt, pt_a = _tri_tri_min_distance(
                        cv0[fi], cv1[fi], cv2[fi], accel.v0[fj], accel.v1[fj], accel.v2[fj]
                    )
                    if d_tt <= hi + 1e-9 and d_tt < cur_f_best:
                        best_pair_d[fi] = d_tt
                        best_pair_pt[fi] = pt_a

                band_refine_ids: list[int] = []
                for fi, d_tt in sorted(best_pair_d.items()):
                    orig_min_v = float(np.min(signed_ro[crown_faces[fi]]))
                    if d_tt < orig_min_v - 1e-9:
                        _record_interior(d_tt)
                        band_refine_ids.append(fi)
                    elif d_tt <= hi + 1e-9 and float(face_band[fi]) <= 0.0:
                        band_refine_ids.append(fi)

                if band_refine_ids:
                    n_br = len(band_refine_ids)
                    k_b = 24 if n_br <= 32 else (12 if n_br <= 128 else (6 if n_br <= 512 else 2))
                    w0_b, w1_b, w2_b, sub_f_b = _bary_grid_template(k_b)
                    n_g_b = len(w0_b)
                    n_st_b = len(sub_f_b)
                    br_arr = np.asarray(band_refine_ids, dtype=np.int64)
                    b_pts = (
                        w0_b[None, :, None] * cv0[br_arr][:, None, :]
                        + w1_b[None, :, None] * cv1[br_arr][:, None, :]
                        + w2_b[None, :, None] * cv2[br_arr][:, None, :]
                    ).reshape(n_br * n_g_b, 3)
                    b_sd_all, _ = _eval_target_sd(b_pts)
                    b_sd = b_sd_all.reshape(n_br, n_g_b)
                    for m_idx, fi in enumerate(band_refine_ids):
                        sd_m = b_sd[m_idx]
                        sub_a = np.full(n_st_b, float(crown_areas[fi]) / float(n_st_b), dtype=np.float64)
                        ref_band = max(
                            0.0,
                            _triangle_cdf_le(sub_f_b, sub_a, sd_m, hi)
                            - _triangle_cdf_lt(sub_f_b, sub_a, sd_m, lo),
                        )
                        if ref_band <= 0.0 and lo <= best_pair_d[fi] <= hi:
                            ref_band = _star_split_band_area(
                                cv0[fi],
                                cv1[fi],
                                cv2[fi],
                                signed_ro[crown_faces[fi]],
                                best_pair_pt[fi],
                                best_pair_d[fi],
                                lo,
                                hi,
                            )
                        face_band[fi] = max(float(face_band[fi]), ref_band)

    # Open-target transverse crossing & reverse interior containment decision (P1-8 & P1-1):
    # - At zero tolerance (penetration_tol_mm == 0): any strict transverse intersection or interior point is FAIL.
    # - At positive tolerance (penetration_tol_mm > 0): proven depth < -tol -> FAIL; otherwise open-surface
    #   signed extent cannot be bounded -> return UNKNOWN cleanly.
    if has_open_transverse or has_open_inside_crown:
        cur_min_chk = arr_min if interior_min_clr is None else min(arr_min, interior_min_clr)
        cur_pen_chk = max(0.0, float(np.sum(face_pen)))
        if penetration_tol_mm > 0.0 and cur_min_chk >= -penetration_tol_mm - 1e-9:
            return None, None, None, None, None, "UNKNOWN", None, False
        if has_open_transverse:
            if cur_min_chk >= -_ZERO_DIST_EPS:
                # Strict transverse intersection verified at zero tolerance; record explicit negative witness.
                _record_interior(-1e-6)
            if cur_pen_chk <= 0.0 and transverse_segs_by_face:
                fi_t = min(transverse_segs_by_face.keys())
                s0_t, s1_t = transverse_segs_by_face[fi_t][0]
                w_t = 0.5 * (s0_t + s1_t)
                d_t = interior_min_clr if (interior_min_clr is not None and interior_min_clr < 0.0) else -1e-6
                face_pen[fi_t] = max(
                    float(face_pen[fi_t]),
                    _star_split_pen_area(
                        cv0[fi_t], cv1[fi_t], cv2[fi_t], signed_ro[crown_faces[fi_t]], w_t, d_t, -penetration_tol_mm
                    ),
                )
        elif max(0.0, float(np.sum(face_pen))) <= 0.0:
            solid_containment = True

    if interior_min_clr is not None and interior_min_clr < arr_min - 1e-12:
        min_clearance = _clean_zero(interior_min_clr)
        report_interior_min: float | None = min_clearance
    else:
        min_clearance = _clean_zero(arr_min)
        report_interior_min = None
    if solid_containment and report_interior_min is None:
        solid_containment = False

    pen_area = _clean_zero(max(0.0, float(np.sum(face_pen))))
    if min_clearance >= -penetration_tol_mm:
        pen_area = 0.0

    band_area = _clean_zero(max(0.0, float(np.sum(face_band))))
    if min_clearance > hi or arr_max < lo:
        band_area = 0.0
    elif bool(np.all((signed_ro >= lo) & (signed_ro <= hi))) and min_clearance >= lo and band_area <= 0.0:
        band_area = _clean_zero(float(np.sum(crown_areas)))

    excess_pen = solid_containment or (min_clearance < -penetration_tol_mm) or (pen_area > 0.0)
    in_band = lo <= min_clearance <= hi
    ctx_status = "PASS" if (not excess_pen and in_band) else "FAIL"
    return (
        signed_ro,
        unsigned_ro,
        min_clearance,
        pen_area,
        band_area,
        ctx_status,
        report_interior_min,
        solid_containment,
    )


@dataclass(frozen=True)
class ProstheticContactMap:
    """Deterministic SE(3)-invariant per-vertex occlusal & interproximal contact map in CBCT_LPS (mm)."""

    min_occlusal_clearance_mm: float | None
    occlusal_penetration_area_mm2: float | None
    occlusal_contact_area_mm2: float | None
    min_mesial_clearance_mm: float | None
    min_distal_clearance_mm: float | None
    occlusal_signed_distances_mm: np.ndarray | None
    occlusal_unsigned_distances_mm: np.ndarray | None
    mesial_signed_distances_mm: np.ndarray | None
    mesial_unsigned_distances_mm: np.ndarray | None
    distal_signed_distances_mm: np.ndarray | None
    distal_unsigned_distances_mm: np.ndarray | None
    mesial_penetration_area_mm2: float | None
    mesial_contact_area_mm2: float | None
    distal_penetration_area_mm2: float | None
    distal_contact_area_mm2: float | None
    status: str
    occlusal_status: str
    mesial_status: str
    distal_status: str
    occlusal_contact_band_mm: tuple[float, float]
    interproximal_contact_band_mm: tuple[float, float]
    penetration_tol_mm: float
    n_crown_vertices: int
    n_crown_faces: int
    frame: str = "CBCT_LPS"
    occlusal_interior_min_clearance_mm: float | None = None
    mesial_interior_min_clearance_mm: float | None = None
    distal_interior_min_clearance_mm: float | None = None
    occlusal_solid_containment: bool = False
    mesial_solid_containment: bool = False
    distal_solid_containment: bool = False


def compute_prosthetic_contact_map(
    crown_mesh,
    *,
    antagonist_mesh=None,
    mesial_mesh=None,
    distal_mesh=None,
    occlusal_contact_band_mm: tuple[float, float],
    interproximal_contact_band_mm: tuple[float, float],
    penetration_tol_mm: float = 0.0,
) -> ProstheticContactMap:
    """Compute exact SE(3)-invariant per-vertex point-to-triangle occlusal & proximal contact map.

    Caller must provide ``occlusal_contact_band_mm`` and ``interproximal_contact_band_mm``
    explicitly (zero hardcoded clinical defaults). Signed distance uses exact generalized
    winding numbers for closed outward meshes and Baerentzen-Aanaes angle-weighted
    pseudonormals for open consistently-oriented surfaces (negative = interpenetration,
    positive = open gap). Penetration and contact areas are integrated analytically over
    each crown triangle.
    """
    occ_band = _validate_contact_band(occlusal_contact_band_mm, "occlusal_contact_band_mm")
    prox_band = _validate_contact_band(interproximal_contact_band_mm, "interproximal_contact_band_mm")
    pen_tol = _clean_zero(_number(penetration_tol_mm, "penetration_tol_mm"))
    if pen_tol < 0.0:
        raise CrownEvalError(f"penetration_tol_mm must be >= 0, got {pen_tol!r}")

    crown_v_all, crown_f_all, crown_closed = _validate_contact_map_mesh(crown_mesh, "crown")
    # Measure strictly on vertices actually referenced by crown faces (ignore unreferenced orphan vertices).
    used_v, inv_f = np.unique(crown_f_all, return_inverse=True)
    crown_v = np.ascontiguousarray(crown_v_all[used_v], dtype=np.float64)
    crown_f = np.ascontiguousarray(inv_f.reshape(-1, 3), dtype=np.int64)
    # Shift all meshes by the referenced crown vertex mean (SE(3)-equivariant) to eliminate
    # catastrophic cancellation at large world translations (e.g. ||t|| = 1000 mm).
    origin = crown_v.mean(axis=0)
    crown_local = np.ascontiguousarray(crown_v - origin, dtype=np.float64)
    v0 = crown_local[crown_f[:, 0]]
    v1 = crown_local[crown_f[:, 1]]
    v2 = crown_local[crown_f[:, 2]]
    crown_areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)

    occ_sd = occ_ud = None
    min_occ = occ_pen_area = occ_contact_area = occ_int_min = None
    occ_contain = False
    occ_status = "UNKNOWN"
    if antagonist_mesh is not None:
        (
            occ_sd,
            occ_ud,
            min_occ,
            occ_pen_area,
            occ_contact_area,
            occ_status,
            occ_int_min,
            occ_contain,
        ) = _measure_context_contact(
            crown_local, crown_f, crown_areas, crown_closed, origin, antagonist_mesh, "antagonist", occ_band, pen_tol
        )

    mes_sd = mes_ud = None
    min_mes = mes_pen_area = mes_contact_area = mes_int_min = None
    mes_contain = False
    mes_status = "UNKNOWN"
    if mesial_mesh is not None:
        (
            mes_sd,
            mes_ud,
            min_mes,
            mes_pen_area,
            mes_contact_area,
            mes_status,
            mes_int_min,
            mes_contain,
        ) = _measure_context_contact(
            crown_local, crown_f, crown_areas, crown_closed, origin, mesial_mesh, "mesial", prox_band, pen_tol
        )

    dis_sd = dis_ud = None
    min_dis = dis_pen_area = dis_contact_area = dis_int_min = None
    dis_contain = False
    dis_status = "UNKNOWN"
    if distal_mesh is not None:
        (
            dis_sd,
            dis_ud,
            min_dis,
            dis_pen_area,
            dis_contact_area,
            dis_status,
            dis_int_min,
            dis_contain,
        ) = _measure_context_contact(
            crown_local, crown_f, crown_areas, crown_closed, origin, distal_mesh, "distal", prox_band, pen_tol
        )

    evaluated = [st for st in (occ_status, mes_status, dis_status) if st != "UNKNOWN"]
    if not evaluated:
        overall_status = "UNKNOWN"
    elif "FAIL" in evaluated:
        overall_status = "FAIL"
    else:
        overall_status = "PASS"

    return ProstheticContactMap(
        min_occlusal_clearance_mm=min_occ,
        occlusal_penetration_area_mm2=occ_pen_area,
        occlusal_contact_area_mm2=occ_contact_area,
        min_mesial_clearance_mm=min_mes,
        min_distal_clearance_mm=min_dis,
        occlusal_signed_distances_mm=occ_sd,
        occlusal_unsigned_distances_mm=occ_ud,
        mesial_signed_distances_mm=mes_sd,
        mesial_unsigned_distances_mm=mes_ud,
        distal_signed_distances_mm=dis_sd,
        distal_unsigned_distances_mm=dis_ud,
        mesial_penetration_area_mm2=mes_pen_area,
        mesial_contact_area_mm2=mes_contact_area,
        distal_penetration_area_mm2=dis_pen_area,
        distal_contact_area_mm2=dis_contact_area,
        status=overall_status,
        occlusal_status=occ_status,
        mesial_status=mes_status,
        distal_status=dis_status,
        occlusal_contact_band_mm=occ_band,
        interproximal_contact_band_mm=prox_band,
        penetration_tol_mm=pen_tol,
        n_crown_vertices=int(len(crown_v)),
        n_crown_faces=int(len(crown_f)),
        occlusal_interior_min_clearance_mm=occ_int_min,
        mesial_interior_min_clearance_mm=mes_int_min,
        distal_interior_min_clearance_mm=dis_int_min,
        occlusal_solid_containment=occ_contain,
        mesial_solid_containment=mes_contain,
        distal_solid_containment=dis_contain,
    )
