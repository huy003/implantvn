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
    accel: _MeshQueryAccel, points: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Exact unsigned point-to-triangle distance + Baerentzen-Aanaes pseudonormal sign."""
    dist, closest, tri_ids = accel.closest_points_with_tri(points)
    n_pts = len(points)
    if n_pts == 0:
        return np.empty((0,), dtype=np.float64), np.empty((0,), dtype=np.float64)

    n_f, edge_norm, v_norm = _angle_weighted_pseudonormals(accel)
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


def _triangle_cdf_lt(faces: np.ndarray, areas: np.ndarray, values: np.ndarray, threshold: float) -> float:
    """Exact area of piecewise-linear scalar field on mesh strictly below ``threshold``."""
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

    return float(np.sum(areas * np.clip(frac, 0.0, 1.0)))


def _triangle_cdf_le(faces: np.ndarray, areas: np.ndarray, values: np.ndarray, threshold: float) -> float:
    """Exact area of piecewise-linear scalar field on mesh ``<= threshold``."""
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

    return float(np.sum(areas * np.clip(frac, 0.0, 1.0)))


def _measure_context_contact(
    crown_local: np.ndarray,
    crown_faces: np.ndarray,
    crown_areas: np.ndarray,
    origin: np.ndarray,
    target_mesh,
    role: str,
    band_mm: tuple[float, float],
    penetration_tol_mm: float,
) -> tuple[np.ndarray, np.ndarray, float, float, float, str]:
    target_v, target_f, target_closed = _validate_contact_map_mesh(target_mesh, role)
    target_local = np.ascontiguousarray(target_v - origin, dtype=np.float64)
    accel = _MeshQueryAccel(target_local, target_f)
    if target_closed:
        signed_d, _, _, _ = accel.signed_distances_with_tri(crown_local)
        signed_d = np.where(np.abs(signed_d) <= _ZERO_DIST_EPS, 0.0, signed_d)
        unsigned_d = np.abs(signed_d)
    else:
        signed_d, unsigned_d = _open_surface_signed_distances(accel, crown_local)
    if not (np.all(np.isfinite(signed_d)) and np.all(np.isfinite(unsigned_d))):
        raise CrownEvalError(f"Non-finite surface distance computed for {role}")

    signed_ro = np.ascontiguousarray(signed_d, dtype=np.float64)
    unsigned_ro = np.ascontiguousarray(unsigned_d, dtype=np.float64)
    signed_ro.setflags(write=False)
    unsigned_ro.setflags(write=False)

    min_clearance = _clean_zero(float(np.min(signed_ro)))
    pen_area = _clean_zero(max(0.0, _triangle_cdf_lt(crown_faces, crown_areas, signed_ro, -penetration_tol_mm)))
    lo, hi = band_mm
    band_area = _clean_zero(
        max(
            0.0,
            _triangle_cdf_le(crown_faces, crown_areas, signed_ro, hi)
            - _triangle_cdf_lt(crown_faces, crown_areas, signed_ro, lo),
        )
    )
    excess_pen = (min_clearance < -penetration_tol_mm) or (pen_area > 0.0)
    in_band = (lo <= min_clearance <= hi)
    ctx_status = "PASS" if (not excess_pen and in_band) else "FAIL"
    return signed_ro, unsigned_ro, min_clearance, pen_area, band_area, ctx_status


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

    crown_v_all, crown_f_all, _ = _validate_contact_map_mesh(crown_mesh, "crown")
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
    min_occ = occ_pen_area = occ_contact_area = None
    occ_status = "UNKNOWN"
    if antagonist_mesh is not None:
        occ_sd, occ_ud, min_occ, occ_pen_area, occ_contact_area, occ_status = _measure_context_contact(
            crown_local, crown_f, crown_areas, origin, antagonist_mesh, "antagonist", occ_band, pen_tol
        )

    mes_sd = mes_ud = None
    min_mes = mes_pen_area = mes_contact_area = None
    mes_status = "UNKNOWN"
    if mesial_mesh is not None:
        mes_sd, mes_ud, min_mes, mes_pen_area, mes_contact_area, mes_status = _measure_context_contact(
            crown_local, crown_f, crown_areas, origin, mesial_mesh, "mesial", prox_band, pen_tol
        )

    dis_sd = dis_ud = None
    min_dis = dis_pen_area = dis_contact_area = None
    dis_status = "UNKNOWN"
    if distal_mesh is not None:
        dis_sd, dis_ud, min_dis, dis_pen_area, dis_contact_area, dis_status = _measure_context_contact(
            crown_local, crown_f, crown_areas, origin, distal_mesh, "distal", prox_band, pen_tol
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
    )
