"""Research-only bridge outer envelope in CBCT_LPS, mm.

Confirmed supports are read-only. VirtualCrownSpec units are pontics. The
design is an estimated wax-up, without fitting surfaces or screw channels.
Union uses a single local grid as in crown_tibase, avoiding a remesh per join.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, List, Optional, Sequence, Tuple, Union

import numpy as np

from ivn import frames
from ivn.crown import (
    CollisionSettings, CrownError, VirtualCrownSpec, _overlaps, _surface_distance_mm,
    _unit_direction, _validate_vec3, generate_virtual_crown, resolve_collisions_bsr,
)
from ivn.crown_eval import (
    CrownEvalConfig, _mesh_query, _number, _points, margin_seal_gap_mm,
)
from ivn.crown_tibase import CrownTiBaseParams, _axes, _grid
from ivn.fdi_assign import _arch_index
from ivn.insertion import check_prepared_surface
from ivn.mesh_offset import iso_surface, signed_distance_grid
from ivn.mesh_ops import mesh_topology_report
from ivn.mesh_selfint import self_intersections

Mesh = Tuple[np.ndarray, np.ndarray]


class BridgeError(CrownError):
    """Insufficient geometry, invalid settings or a failed final audit."""


@dataclass(frozen=True)
class BridgeSupport:
    site_fdi: int
    center_lps: Sequence[float]  # interior connector anchor
    crown_mesh: Mesh
    margin_lps: np.ndarray
    confirmed: bool


@dataclass(frozen=True)
class BridgeDesign:
    """Contiguous units ordered along the arch, with confirmed supports at both ends."""

    units: Sequence[Union[BridgeSupport, VirtualCrownSpec]]
    connector_width_mm: float
    connector_height_mm: float
    gingival_mesh: Mesh
    opposing_mesh: Mesh
    adjacent_meshes: Sequence[Mesh]  # explicit empty sequence for a free end


@dataclass(frozen=True)
class BridgeCollisionSettings:
    """Fixed inner samples on the Ti-base surfaces, before cement relief.

    The external gap requirements are independent of the internal cement gap.
    Contact bands can tighten the lower bound. No penetration is accepted.
    """

    crown: CollisionSettings
    tibase: CrownTiBaseParams
    min_gingival_gap_mm: float
    min_occlusal_gap_mm: float
    min_proximal_gap_mm: float

    def validate(self):
        if (not isinstance(self.crown, CollisionSettings) or not isinstance(self.crown.config, CrownEvalConfig)
                or not isinstance(self.tibase, CrownTiBaseParams)):
            raise BridgeError("CollisionSettings, CrownEvalConfig and CrownTiBaseParams required")
        self.tibase.validate()
        if self.tibase.backend != "sdf":
            raise BridgeError("Bridge union requires the SDF backend")
        if self.crown.cervical_join is not None:
            raise BridgeError("Complete individual cervical joins before building a bridge")
        if (type(self.crown.max_iterations) is not int or not 1 <= self.crown.max_iterations <= 1000
                or _number(self.crown.max_move_mm, "max_move_mm") < 0
                or not 0 <= _number(self.crown.max_shrink_fraction, "max_shrink_fraction") < 1):
            raise BridgeError("Invalid crown collision limits")
        for name in ("min_gingival_gap_mm", "min_occlusal_gap_mm", "min_proximal_gap_mm"):
            if _number(getattr(self, name), name) < 0:
                raise BridgeError(f"Negative {name}")
        _points(self.crown.inner_wall_lps, "Ti-base samples")
        _unit_direction(self.crown.direction_lps, "occlusal direction")
        _unit_direction(self.crown.mesiodistal_lps, "mesiodistal direction")


@dataclass(frozen=True)
class ConnectorSection:
    """Minima over measured sections of a link. Area is in the plane normal to the link."""

    sites: Tuple[int, int]
    area_mm2: float
    min_width_mm: float
    min_height_mm: float
    section_count: int


@dataclass(frozen=True)
class BridgeResult:
    vertices_lps: np.ndarray
    faces: np.ndarray
    connectors: Tuple[ConnectorSection, ...]
    gingival_gap_mm: float
    occlusal_gap_mm: float
    proximal_gaps_mm: Tuple[float, ...]
    max_margin_gap_mm: float
    min_sampled_wall_mm: float
    n_components: int
    euler_characteristic: int
    self_intersections: int
    frame: str = field(default="CBCT_LPS", init=False)
    status: str = field(default="ESTIMATED", init=False)
    requires_doctor_confirmation: bool = field(default=True, init=False)

    @property
    def min_proximal_gap_mm(self) -> Optional[float]:
        return min(self.proximal_gaps_mm) if self.proximal_gaps_mm else None

    @property
    def min_clearance_mm(self) -> float:
        return min((self.gingival_gap_mm, self.occlusal_gap_mm, *self.proximal_gaps_mm))


def _unit_meshes(units, axis, settings):
    if not 2 <= len(units) <= 16 or not all(isinstance(u, (BridgeSupport, VirtualCrownSpec)) for u in units):
        raise BridgeError("Expected an ordered sequence of supports and pontics")
    indices = [_arch_index(u.site_fdi, "FDI") for u in units]
    if (len({i // 16 for i in indices}) != 1 or
            not (np.all(np.diff(indices) == 1) or np.all(np.diff(indices) == -1))):
        raise BridgeError("Bridge units must be contiguous on one arch")
    supports = [u for u in units if isinstance(u, BridgeSupport)]
    if not 2 <= len(supports) <= 6 or supports[0] is not units[0] or supports[-1] is not units[-1]:
        raise BridgeError("Require 2–6 supports including both ends")
    samples = _points(settings.crown.inner_wall_lps, "Ti-base samples")
    meshes = []
    for i, u in enumerate(units):
        if isinstance(u, VirtualCrownSpec):
            # The single-tooth fallback uses a world axis. For a pontic the
            # neighbouring anchors instead define the local arch tangent.
            if u.buccolingual_dir_lps is None:
                tangent = (_validate_vec3("next center", units[i+1].center_lps)
                           - _validate_vec3("previous center", units[i-1].center_lps))
                bl = _unit_direction(np.cross(tangent, _unit_direction(u.axis_lps, "pontic axis")),
                                     "pontic buccolingual direction")
                u = replace(u, buccolingual_dir_lps=tuple(bl))
            mesh = generate_virtual_crown(u)
            if axis @ u.axis_lps <= 0:
                raise BridgeError("Reversed pontic axis")
        else:
            if u.confirmed is not True:
                raise BridgeError("Support is not confirmed")
            mesh = u.crown_mesh
            check_prepared_surface(mesh)
            rim = _points(u.margin_lps, "margin")
            if len(rim) < 3 or np.linalg.matrix_rank(rim - rim[0]) < 2:
                raise BridgeError("Degenerate support margin")
            if margin_seal_gap_mm(rim, mesh, config=settings.crown.config).exceeds_max_gap:
                raise BridgeError("Support margin exceeds limit")
        query = _mesh_query(mesh, "unit")
        center = _validate_vec3("center_lps", u.center_lps)
        if query.signed_distances(center[None, :])[0][0] >= 0:
            raise BridgeError("Connector anchor must be inside its unit")
        if isinstance(u, BridgeSupport) and not np.any(query.signed_distances(samples)[0] < 0):
            raise BridgeError("Missing inner samples for support")
        meshes.append((query.vertices, query.faces))
    return meshes


def _link_frame(a, b):
    """Right-handed orthogonal frame in insertion coordinates, X along the span."""
    x = _unit_direction(b - a, "connector axis")
    y = _unit_direction(np.cross([0., 0., 1.], x), "connector width")
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack((x, y, np.cross(x, y)))
    pose[:3, 3] = a
    frames.assert_rigid(pose)
    return pose, float(np.linalg.norm(b - a))


def _union(meshes, links, width, height, params):
    """Combine all crowns and finite elliptical cylinders before a single iso extraction."""
    h = params.spacing_mm
    if min(width, height) < 4 * h:
        raise BridgeError("Connector resolution below four grid intervals")
    vertices = np.vstack([v for v, _ in meshes])
    padding = 3 * h + max(width, height) / 2
    origin, shape = _grid(vertices.min(0) - padding, vertices.max(0) + padding, h, params.max_voxels)
    phi = np.full(shape, 2 * h, dtype=np.float32)
    for v, f in meshes:
        grid = signed_distance_grid(v, f, origin=origin, shape=shape, spacing_mm=h,
                                    band_mm=2*h, backend=params.sdf_backend,
                                    max_voxels=params.max_voxels, max_pair_evals=params.max_pair_evals)
        np.minimum(phi, grid.phi, out=phi)
    # Evaluate in slabs to avoid allocating three full-volume coordinate arrays.
    xs, ys, zs = _axes(origin, h, shape)
    for pose, length in links:
        a = pose[:3, 3]
        for i, x in enumerate(xs):
            t, y, z = ((x-a[0])*u + (ys[:, None]-a[1])*v + (zs-a[2])*w
                       for u, v, w in pose[:3, :3].T)
            radial = (np.hypot(2*y/width, 2*z/height) - 1) * min(width, height)/2
            np.minimum(phi[i], np.maximum(radial, np.maximum(-t, t-length)), out=phi[i])
    return iso_surface(phi, h, origin, method=params.iso_method)


def _section(vertices, faces, station):
    """Directed edge crossings of a half-open plane. No welding by distance.

    The two crossings of each oriented triangle give one directed segment.
    Integrating y dz - z dy gives the area without sorting by polar angle.
    """
    before = vertices[faces, 0] < station
    after = np.roll(before, -1, axis=1)

    def crossing(mask, reverse):
        i, j = np.nonzero(mask)
        low, high = faces[i, j], faces[i, (j+1) % 3]
        if reverse:
            low, high = high, low
        a, b = vertices[low], vertices[high]
        t = (station-a[:, 0]) / (b[:, 0]-a[:, 0])
        points = a[:, 1:] + t[:, None] * (b[:, 1:] - a[:, 1:])
        return points, low.astype(np.int64)*len(vertices) + high

    p, start = crossing(before & ~after, False)
    q, end = crossing(~before & after, True)
    if len(p) < 3:
        raise BridgeError("Missing connector section")
    # On a curved arch a plane may intersect another unit as well. Follow
    # shared edge IDs and measure only the loop around this connector axis.
    edges = dict(zip(start.tolist(), range(len(start))))
    if len(edges) != len(p) or set(edges) != set(end.tolist()):
        raise BridgeError("Open or branched section")
    loops = []
    while edges:
        key = next(iter(edges))
        loop = []
        while key in edges:
            i = edges.pop(key)
            loop.append(i)
            key = int(end[i])
        loops.append(loop)

    def encloses(indices, point):
        a, b = p[indices] - point, q[indices] - point
        crosses = (a[:, 1] > 0) != (b[:, 1] > 0)
        det = a[:, 0]*b[:, 1] - b[:, 0]*a[:, 1]
        return np.count_nonzero(crosses & (det * (b[:, 1]-a[:, 1]) > 0)) % 2

    central = [ids for ids in loops if encloses(ids, 0.)]
    if len(central) != 1:
        raise BridgeError("Missing or ambiguous central connector section")
    ring = central[0]
    if any(encloses(ring, p[ids[0]]) for ids in loops if ids is not ring):
        raise BridgeError("Ambiguous or hollow connector section")
    p, q = p[ring], q[ring]
    area = abs(np.sum(p[:, 0]*q[:, 1] - q[:, 0]*p[:, 1]))/2
    width, height = np.ptp(p, axis=0)
    if not np.isfinite([area, width, height]).all() or min(area, width, height) <= 0:
        raise BridgeError("Invalid connector section")
    return area, width, height


def _measure_link(v, f, link, sites, h):
    pose, length = link
    local = frames.apply(frames.inverse_rigid(pose), v)
    x = local[f, 0]
    lo, hi = x.min(axis=1), x.max(axis=1)
    # Sample the entire span at <= grid spacing, including the midpoint.
    stations = np.linspace(0, length, 2 * int(np.ceil(length / (2*h))) + 1)[1:-1]
    sections = [_section(local, f[(lo < t) & (hi >= t)], t) for t in stations]
    return ConnectorSection(sites, *map(float, np.min(sections, axis=0)), len(sections))


def _gap(bridge, mesh, label, minimum):
    # V2-02 triangle BVH including edge/face crossings and containment in either direction.
    # Refuse overlaps before the iterative crown solver can move a confirmed support.
    other = _mesh_query(mesh, label)
    report = mesh_topology_report(other.vertices, other.faces)
    if (not report.is_closed_manifold or report.n_duplicate_vertices or report.n_unreferenced_vertices
            or self_intersections(other.vertices, other.faces, check_patch=True)[0]):
        raise BridgeError(f"Invalid {label} context")
    if _overlaps(bridge, other, ()):
        raise BridgeError(f"{label} collision")
    gap = _surface_distance_mm(bridge, other)
    if not np.isfinite(gap) or gap < minimum:
        raise BridgeError(f"{label} gap below limit")
    return float(gap)


def _check_relieved_profile(bridge, settings, params) -> None:
    """Re-verify per-sample ThicknessProfile targets after subtracting cement relief."""
    profile = settings.profile
    if profile is None:
        return
    points = _points(settings.inner_wall_lps, "Ti-base samples")
    axis = _unit_direction(profile.occlusal_direction_lps, "occlusal direction")
    priority = bridge.unit_normals @ axis
    if _number(profile.wall_mm, "wall_mm") > _number(profile.occlusal_mm, "occlusal_mm"):
        priority = -priority
    signed, _, _, triangles = bridge.signed_distances_with_tri(points, tie_priority=priority)
    if not np.all(np.isfinite(signed)) or np.any(signed > 0):
        raise BridgeError("Inner wall samples leave the bridge envelope")
    relieved = (-signed) - params.gap_mm
    targets = profile.targets(points, bridge.unit_normals[triangles])
    required = np.maximum(max(settings.config.min_wall_mm, params.min_thickness_mm), targets)
    if not np.all(np.isfinite(relieved)) or not np.all(np.isfinite(required)) or np.any(relieved < required):
        raise BridgeError("Insufficient wall after cement relief")


def _validate_bridge_adjacent_meshes(adjacent_meshes: Any) -> List[Mesh]:
    """Validate an arbitrary sequence (N >= 0) of proximal context meshes fail-closed."""
    if (
        adjacent_meshes is None
        or isinstance(adjacent_meshes, (bool, np.bool_, str, bytes, bytearray, dict))
        or not hasattr(adjacent_meshes, "__len__")
        or not hasattr(adjacent_meshes, "__getitem__")
    ):
        raise BridgeError("adjacent_meshes must be a sequence of (vertices, faces) meshes")
    items: List[Mesh] = []
    for idx in range(len(adjacent_meshes)):
        mesh = adjacent_meshes[idx]
        if (
            mesh is None
            or isinstance(mesh, (bool, np.bool_, str, bytes, bytearray, dict))
            or not hasattr(mesh, "__len__")
            or not hasattr(mesh, "__getitem__")
            or len(mesh) != 2
        ):
            raise BridgeError(f"Invalid proximal mesh at index {idx}")
        raw_v, raw_f = mesh[0], mesh[1]
        if raw_v is None or raw_f is None or isinstance(
            raw_v, (bool, np.bool_, str, bytes, bytearray, dict)
        ) or isinstance(raw_f, (bool, np.bool_, str, bytes, bytearray, dict)):
            raise BridgeError(f"Invalid proximal mesh arrays at index {idx}")
        arr_v = np.asarray(raw_v)
        arr_f = np.asarray(raw_f)
        if (
            arr_v.dtype == np.dtype(bool)
            or np.iscomplexobj(arr_v)
            or arr_v.dtype.kind not in "fiu"
            or arr_v.ndim != 2
            or arr_v.shape[1] != 3
            or arr_v.shape[0] < 4
            or not np.all(np.isfinite(arr_v))
        ):
            raise BridgeError(f"Invalid proximal vertices at index {idx}")
        if (
            arr_f.dtype == np.dtype(bool)
            or np.iscomplexobj(arr_f)
            or arr_f.dtype.kind not in "iu"
            or arr_f.ndim != 2
            or arr_f.shape[1] != 3
            or arr_f.shape[0] < 4
        ):
            raise BridgeError(f"Invalid proximal faces at index {idx}")
        other = _mesh_query((arr_v, arr_f), "proximal")
        report = mesh_topology_report(other.vertices, other.faces)
        if (
            not report.is_closed_manifold
            or report.n_duplicate_vertices
            or report.n_unreferenced_vertices
            or self_intersections(other.vertices, other.faces, check_patch=True)[0]
        ):
            raise BridgeError("Invalid proximal context")
        items.append((other.vertices, other.faces))
    return items


def build_bridge(design: BridgeDesign, *, insertion_pose_lps: np.ndarray,
                 collision_settings: BridgeCollisionSettings) -> BridgeResult:
    """Build and audit the final envelope, leaving all input meshes and plans unchanged."""
    if not isinstance(design, BridgeDesign) or not isinstance(collision_settings, BridgeCollisionSettings):
        raise BridgeError("BridgeDesign and collision_settings required")
    collision_settings.validate()
    if np.iscomplexobj(insertion_pose_lps):
        raise BridgeError("Invalid insertion pose")
    local = frames.inverse_rigid(insertion_pose_lps)
    axis = _unit_direction(np.asarray(insertion_pose_lps)[:3, 2], "insertion axis")
    settings, params = collision_settings.crown, collision_settings.tibase
    if axis @ _unit_direction(settings.direction_lps, "occlusal direction") >= 0:
        raise BridgeError("Occlusal direction must oppose insertion")
    adj_meshes = _validate_bridge_adjacent_meshes(design.adjacent_meshes)
    width = _number(design.connector_width_mm, "width")
    height = _number(design.connector_height_mm, "height")
    units = design.units
    meshes = _unit_meshes(units, axis, collision_settings)
    centers = frames.apply(local, [u.center_lps for u in units])
    links = [_link_frame(a, b) for a, b in zip(centers, centers[1:])]
    local_meshes = [(frames.apply(local, v), f) for v, f in meshes]
    iso = _union(local_meshes, links, width, height, params)
    v, f = frames.apply(insertion_pose_lps, iso.vertices), iso.faces
    report = mesh_topology_report(v, f)
    if not report.is_closed_manifold or report.n_components != 1 or report.euler_characteristic != 2:
        raise BridgeError("Expected a single closed manifold with Euler characteristic 2")
    qc = check_prepared_surface((v, f))
    connectors = tuple(_measure_link(iso.vertices, f, link, (a.site_fdi, b.site_fdi), params.spacing_mm)
                       for a, b, link in zip(units, units[1:], links))
    bridge = _mesh_query((v, f), "bridge")
    cfg = settings.config
    gingival = _gap(bridge, design.gingival_mesh, "gingival", collision_settings.min_gingival_gap_mm)
    occlusal = _gap(bridge, design.opposing_mesh, "occlusal",
                    max(collision_settings.min_occlusal_gap_mm, cfg.occlusal_band_mm[0]))
    proximal = tuple(_gap(bridge, mesh, "proximal",
                          max(collision_settings.min_proximal_gap_mm, cfg.proximal_band_mm[0]))
                     for mesh in adj_meshes)
    if len(adj_meshes) <= 2:
        result = resolve_collisions_bsr((v, f), adj_meshes, opposing_mesh=design.opposing_mesh,
                                        settings=settings)
        if result.modes:
            raise BridgeError("Bridge adjustment would alter confirmed supports")
    else:
        result = resolve_collisions_bsr((v, f), adj_meshes[:2], opposing_mesh=design.opposing_mesh,
                                        settings=settings)
        if result.modes:
            raise BridgeError("Bridge adjustment would alter confirmed supports")
        for start_idx in range(2, len(adj_meshes), 2):
            extra_res = resolve_collisions_bsr(
                (v, f), adj_meshes[start_idx:start_idx + 2], opposing_mesh=design.opposing_mesh,
                settings=settings,
            )
            if extra_res.modes:
                raise BridgeError("Bridge adjustment would alter confirmed supports")
    wall = result.min_sampled_wall_mm - params.gap_mm
    if not np.isfinite(wall) or wall < max(cfg.min_wall_mm, params.min_thickness_mm):
        raise BridgeError("Insufficient wall after cement relief")
    _check_relieved_profile(bridge, settings, params)
    rim = np.vstack([u.margin_lps for u in units if isinstance(u, BridgeSupport)])
    seal = margin_seal_gap_mm(rim, (v, f), config=cfg)
    if seal.exceeds_max_gap:
        raise BridgeError("Bridge margin exceeds limit")
    return BridgeResult(v, f, connectors, gingival, occlusal, proximal, seal.max_gap_mm, wall,
                        report.n_components, report.euler_characteristic, qc["self_intersections"])
