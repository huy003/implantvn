"""Research-only bridge outer envelope in CBCT_LPS, mm.

Confirmed supports are read-only. VirtualCrownSpec units are pontics. The
design is an estimated wax-up, without fitting surfaces or screw channels.
Union uses a single local grid as in crown_tibase, avoiding a remesh per join.
"""
from __future__ import annotations

from bisect import bisect_left as _bisect_left
from collections import deque as _deque
from collections.abc import Iterable as _AbcIterable, Mapping as _AbcMapping
from dataclasses import dataclass, field, replace
from decimal import Decimal, localcontext
from fractions import Fraction
import math
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import unicodedata

import numpy as np

from ivn import frames
from ivn.bone_quality import reject_quantitative_density
from ivn.phi_f06_guard import (
    DICOM_FORBIDDEN_IDENTIFIER_TAGS as _GUARD_DICOM_TAGS,
    PhiF06GuardError as _PhiF06GuardError,
    _CONFUSABLE_MAP as _GUARD_CONFUSABLE_MAP,
    _FORBIDDEN_UNICODE_CATS as _GUARD_FORBIDDEN_CATS,
    _has_non_latin_script_letter as _guard_has_non_latin_letter,
    validate_clean_identifier as _guard_validate_clean_identifier,
)
from ivn.crown import (
    CollisionSettings, CrownError, VirtualCrownSpec, _make_validated_mesh, _overlaps,
    _resolve_collisions_bsr_impl, _surface_distance_mm, _unit_direction, _validate_vec3,
    generate_virtual_crown,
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
    bridge_tok = _make_validated_mesh(bridge.vertices, bridge.faces, role="crown")
    if len(adj_meshes) <= 2:
        result = _resolve_collisions_bsr_impl(
            bridge_tok, adj_meshes, opposing_mesh=design.opposing_mesh, settings=settings
        )
        if result.modes:
            raise BridgeError("Bridge adjustment would alter confirmed supports")
    else:
        result = _resolve_collisions_bsr_impl(
            bridge_tok, adj_meshes[:2], opposing_mesh=design.opposing_mesh, settings=settings
        )
        if result.modes:
            raise BridgeError("Bridge adjustment would alter confirmed supports")
        for start_idx in range(2, len(adj_meshes), 2):
            extra_res = _resolve_collisions_bsr_impl(
                bridge_tok, adj_meshes[start_idx:start_idx + 2], opposing_mesh=design.opposing_mesh,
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


# ---------------------------------------------------------------------------
# V2-91 (BSP-M7-04/05): Bridge Connector Biomechanics & Pontic Saddle Relief QC
# ---------------------------------------------------------------------------

_V291_MAX_STATIONS = 1024
_V291_MAX_ITER_ROWS = 500_000
_V291_BASAL_GRID_SAMPLES = 17
_V291_CONCAVITY_EPS_MM = 1e-6
_V291_MAX_GEOM_MAG_MM = 1e12

_V291_PHI_EMAIL_RE = re.compile(r"[\w.+-]+@(?P<dom>(?:[\w-]+\.)+[A-Za-z]{2,})(?![\w-])")
_V291_PHI_MASK_RES = (
    re.compile(r"(?<![0-9a-fA-F])[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}(?![0-9a-fA-F])"),
    re.compile(r"(?<![0-9a-zA-Z])(?:0[xX])?[0-9a-fA-F]{32,}(?![0-9a-zA-Z])"),
    re.compile(
        r"(?<![0-9a-zA-Z])"
        r"(?!cccd\d{9,12})"
        r"(?!\d{9,12}cccd(?![0-9a-zA-Z]))"
        r"(?=[0-9]{0,15}[a-f])[0-9a-f]{16}(?![0-9a-zA-Z])"
    ),
    re.compile(r"(?<![\w.])[0-2](?:\.\d+){4,}(?!\d)"),
    re.compile(r"(?<![\w.])2\.25\.[1-9]\d{8,45}(?!\d)"),
    re.compile(r"(?<!\d)\d{4}-\d{2}-\d{2}(?!\d)"),
    re.compile(r"(?<!\d)(?:19|20)\d{2}[-./](?:0[1-9]|1[0-2])[-./](?:0[1-9]|[12]\d|3[01])(?!\d)"),
    re.compile(r"(?<![\d])\d{1,2}[-./]\d{1,2}[-./]\d{4}(?!\d)"),
)
_V291_PHI_SEP_NON_DOT = r"(?:\s*[-/]\s*|\s+)"
_V291_PHI_SEP_GROUP = r"(?:\s*[-./]\s*|\s+)"
_V291_PHI_PHONE_CONTIGUOUS_RES = (
    re.compile(r"(?<![\d.])\+[1-9]\d{7,14}(?!\d)(?!\.\d)"),
    re.compile(r"(?<![\d.])(?:84|0)[1-9]\d{8,9}(?!\d)(?!\.\d)"),
)
_V291_PHI_PHONE_INTL_RES = (
    re.compile(r"(?<![\d.])\+\d{1,3}(?:\.\d{2,9}){2,4}(?!\d)(?!\.\d)"),
    re.compile(
        r"(?<![\d.])"
        r"(?:\(\+\d{1,3}\)\s*[-./]?\s*|\+\d{1,3}(?:[\s/-]+|(?=\()))"
        r"(?:\(0\)\s*[-./]?\s*)?"
        r"(?:\(\d{1,5}\)\s*[-./]?\s*)?"
        r"\d{1,12}"
        r"(?:" + _V291_PHI_SEP_NON_DOT + r"\d{2,9}){0,4}"
        r"(?:\s*\.\s*\d{2,9}){0,3}"
        r"(?!\d)(?!\.\d)"
    ),
)
_V291_PHI_PHONE_DOMESTIC_RES = (
    re.compile(
        r"(?<![\d.])\(0\d{1,4}\)\s*[-./]?\s*\d{2,10}(?:" + _V291_PHI_SEP_GROUP + r"\d{2,8}){0,4}(?!\d)(?!\.\d)"
    ),
    re.compile(r"(?<![\d.])0\d{1,3}(?:" + _V291_PHI_SEP_GROUP + r"\d{2,8}){1,4}(?!\d)(?!\.\d)"),
)
_V291_PHI_ID_GROUPED_RE = re.compile(r"(?<![\d.])\d{3}[\s-]\d{3}[\s-]\d{3}(?:[\s-]\d{3})?(?!\d)(?!\.\d)")
_V291_PHI_ID_RUN_RE = re.compile(r"(?<!\d)(?<!\d\.)\d{9,12}(?!\d)(?!\.\d)")
_V291_PHI_PATIENT_MARKER_RE = re.compile(
    r"(?:^|[^\w]|_)(?:"
    r"patient(?:[\s_-]*(?:name|id))?"
    r"|b[eệ]nh[\s_-]*nh[aâ]n"
    r"|h[oọ][\s_-]*(?:v[aà][\s_-]*)?t[eê]n"
    r"|ng[aà]y[\s_-]*sinh"
    r"|dob"
    r"|bn|mrn|cccd|cmnd|s[dđ]t"
    r")\s*[:=](?:\s*\S|\s*$)",
    re.IGNORECASE,
)
# Character classes prevent false positives in static portability path scanners.
_V291_PHI_USER_PATH_RE = re.compile(
    r"(?:"
    r"[/](?:Users|home|Volumes|var|tmp|private|mnt|media|srv|opt|etc)[/][^\s\"']+"
    r"|(?<!\w)~[/\\][^\s\"']*"
    r"|(?<!\w)[A-Za-z]:[\\/](?:Users|Documents|Desktop|Downloads|home|Temp|AppData|Program|Patients)[^\s\"']*"
    r"|(?<!\w)[A-Za-z]:[\\/][^\s\"']*"
    r"|(?<!\w)[A-Za-z]:(?=$|[\s\"'])"
    r"|\\\\[A-Za-z0-9._-]+\\[^\s\"']*"
    r"|file:[/]{2,}[^\s\"']*"
    r")",
    re.IGNORECASE,
)
_V291_PHI_PATH_TOKEN_RE = re.compile(
    r"(?:[/\\]|(?<!\w)[A-Za-z]:|file:[/]{2,}|~[/\\])",
    re.IGNORECASE,
)
_V291_FORBIDDEN_LITERAL_RE = re.compile(
    r"\b(?:nan|inf|infinity|true|false|none|null)\b",
    re.IGNORECASE,
)
_V291_PHI_DASH_MAP = {
    cp: "-" for cp in (0x2010, 0x2011, 0x2012, 0x2013, 0x2014, 0x2015, 0x2212, 0xFE58, 0xFE63, 0xFF0D)
}
_V291_PHI_COLON_SLASH_MAP: Dict[int, str] = {
    0x02D0: ":",
    0x02F8: ":",
    0x0589: ":",
    0x05C3: ":",
    0x1365: ":",
    0x1366: ":",
    0x1804: ":",
    0x205A: ":",
    0x205D: ":",
    0x2236: ":",
    0x2982: ":",
    0x2AF6: ":",
    0xA789: ":",
    0xFE13: ":",
    0xFE55: ":",
    0xFF1A: ":",
    0x2044: "/",
    0x2215: "/",
    0x29F8: "/",
    0x2216: "\\",
    0x29F5: "\\",
    0x29F9: "\\",
}
_V291_CONFUSABLE_MAP: Dict[int, int] = {
    **_GUARD_CONFUSABLE_MAP,
    **str.maketrans(
        {
            "\u019f": "O",
            "\u0250": "a",
            "\u0262": "G",
            "\u0274": "N",
            "\u028f": "Y",
            "\u1d00": "A",
            "\u1d04": "C",
            "\u1d05": "D",
            "\u1d07": "E",
            "\u1d0a": "J",
            "\u1d0b": "K",
            "\u1d0c": "L",
            "\u1d0d": "M",
            "\u1d0f": "O",
            "\u1d18": "P",
            "\u1d1b": "T",
            "\u1d1c": "U",
            "\u1d20": "V",
            "\u1d21": "W",
            "\u1d22": "Z",
        }
    ),
}


def _v291_looks_like_compact_ts(run: str) -> bool:
    if len(run) not in (10, 12, 14) or run[:2] not in ("19", "20"):
        return False
    month, day, hour = int(run[4:6]), int(run[6:8]), int(run[8:10])
    if not (1 <= month <= 12 and 1 <= day <= 31 and hour <= 23):
        return False
    if len(run) >= 12 and int(run[10:12]) > 59:
        return False
    if len(run) == 14 and int(run[12:14]) > 59:
        return False
    return True


_V291_EXTRA_DICOM_ALTS = "|".join(re.escape(t.lower()) for t in sorted(_GUARD_DICOM_TAGS))
_V291_PHI_COMPACT_RE = re.compile(
    r"(?:"
    + _V291_EXTRA_DICOM_ALTS
    + r"|patient|mrn|dob|birthdate|birthtime|dateofbirth|"
    r"fullname|firstname|lastname|givenname|familyname|surname|nationalid|passport|"
    r"accessionnumber|accessionnum|accession|studyid|studyinstanceuid|"
    r"seriesinstanceuid|sopinstanceuid|issuerofpatientid|"
    r"referringphysician|performingphysician|institutionname|medicalrecord|"
    r"operatorsname|operatorname|deviceserialnumber|"
    r"requestedprocedureid|scheduledprocedurestepid|performedprocedurestepid|"
    r"procedurestepid|scheduledprocedurestep|performedprocedurestep|admissionid|"
    r"ngaysinh|hovaten|hoten|benhnhan|tenbn|sobenhan|benhan|sohoso|"
    r"sodienthoai|dienthoai|diachi|cancuoc|chungminh|bhyt|"
    r"cccd|cmnd|sdt|ssn|phone|email|address|bn\d+)",
    re.ASCII,
)
_V291_PHI_DATE_RE = re.compile(
    r"(?<!\d)(?:(?:19|20)\d{2}[-_./\s](?:0?[1-9]|1[0-2])[-_./\s](?:0?[1-9]|[12]\d|3[01])"
    r"|(?:0?[1-9]|[12]\d|3[01])[-_./\s](?:0?[1-9]|1[0-2])[-_./\s](?:19|20)\d{2})(?!\d)",
    re.ASCII,
)
_V291_DICOM_TAG_RE = re.compile(
    r"(?<![0-9])(?:0008|0010|0012|0018|0020|0028|0032|0038|0040|0042)[,:._\-/\s]{0,2}[0-9a-f]{4}(?![0-9a-f])",
    re.IGNORECASE | re.ASCII,
)
_V291_F06_COMPACT_RE = re.compile(
    r"(?:hounsfield|misch|lekholm|zarb|calibrated|bonedensity|matdoxuong|tytrongxuong|"
    r"giatrixam|giatridoxam|giatrianhxam|trungbinhxam|anhxam|dosangxam|"
    r"doxam|mucxam|mucdoxam|thangxam|thangdoxam|cuongdoxam|chisoxam|matdoxam|"
    r"matdodinhluong|donvihu|giatrihu|chisohu|"
    r"density[0-9]+|"
    r"(?:gray|grey)scale[0-9]*|(?:gray|grey)[0-9]+|[0-9]+(?:gray|grey)(?![a-z])|"
    r"(?:gray|grey)(?:value|val|mean|min|max|std|median|avg|score|raw)[0-9]*|"
    r"(?:hu|gv)(?:value|val|mean|min|max|std|median|avg|score|raw)[0-9]*|"
    r"(?:value|val|mean|min|max|std|median|avg|score|raw)(?:hu|gv)[0-9]*|"
    r"(?:hu|gv)[0-9]+|[0-9]+(?:hu|gv)(?![a-z]))",
    re.ASCII,
)
_V291_F06_FOLDED_RE = re.compile(
    r"(?:^|[^A-Za-z])(?:hu|gv)(?![A-Za-z])|h[-_.]+u(?![A-Za-z])"
    r"|(?:^|[^A-Za-z0-9])xam[-_.\s]*[0-9]+"
    r"|(?:^|[^A-Za-z0-9])d[-_.\s]*[1-5](?![A-Za-z0-9])|(?<![0-9])d[1-5](?![A-Za-z0-9])",
    re.IGNORECASE | re.ASCII,
)


def _v291_fold_unicode_digits(text: str) -> str:
    out: List[str] = []
    for ch in text:
        if not ch.isascii() and unicodedata.category(ch) == "Nd":
            out.append(str(unicodedata.decimal(ch)))
        else:
            out.append(ch)
    return "".join(out)


def _v291_fold_ascii(text: str) -> str:
    mapped = text.translate(_V291_CONFUSABLE_MAP).translate(_V291_PHI_COLON_SLASH_MAP)
    nfkc = unicodedata.normalize("NFKC", mapped)
    nfkc = "".join(ch for ch in nfkc if unicodedata.category(ch) not in ("Cf", "Mc", "Me"))
    nfkc = _v291_fold_unicode_digits(nfkc)
    nfkc = nfkc.translate(_V291_PHI_DASH_MAP).translate(_V291_PHI_COLON_SLASH_MAP).replace("đ", "d").replace("Đ", "D")
    nfd = unicodedata.normalize("NFD", nfkc)
    return "".join(ch for ch in nfd if unicodedata.category(ch) not in ("Mn", "Mc", "Me")).replace("đ", "d").replace("Đ", "D")


def _v291_phi_kind(text: str) -> Optional[str]:
    mapped = text.translate(_V291_CONFUSABLE_MAP).translate(_V291_PHI_COLON_SLASH_MAP)
    cleaned = unicodedata.normalize("NFKC", mapped)
    cleaned = "".join(ch for ch in cleaned if unicodedata.category(ch) != "Cf")
    cleaned = _v291_fold_unicode_digits(cleaned)
    cleaned = cleaned.translate(_V291_PHI_DASH_MAP).translate(_V291_PHI_COLON_SLASH_MAP)
    if _V291_PHI_PATIENT_MARKER_RE.search(cleaned):
        return "patient_marker"
    ascii_folded = _v291_fold_ascii(text)
    compact = re.sub(r"[^A-Za-z0-9]+", "", ascii_folded).lower()
    if _V291_PHI_COMPACT_RE.search(compact):
        return "patient_marker"
    if _V291_DICOM_TAG_RE.search(ascii_folded):
        return "patient_marker"
    if _V291_PHI_DATE_RE.search(ascii_folded):
        return "birth_date"
    if re.search(r"\d{9,}", compact):
        return "national_id"
    if _V291_PHI_USER_PATH_RE.search(cleaned):
        return "user_path"
    if _V291_PHI_PATH_TOKEN_RE.search(cleaned):
        return "path_token"
    if _V291_PHI_EMAIL_RE.search(cleaned) or _V291_PHI_EMAIL_RE.search(ascii_folded):
        return "email"
    for rx in _V291_PHI_MASK_RES:
        cleaned = rx.sub(" ", cleaned)
    if any(rx.search(cleaned) for rx in _V291_PHI_PHONE_CONTIGUOUS_RES):
        return "phone"
    for rx in _V291_PHI_PHONE_INTL_RES:
        for m in rx.finditer(cleaned):
            matched = m.group(0)
            digits = sum(ch.isdigit() for ch in matched)
            min_digits = 9 if ("." in matched and any(ch.isspace() for ch in matched)) else 8
            if min_digits <= digits <= 15:
                return "phone"
    for rx in _V291_PHI_PHONE_DOMESTIC_RES:
        for m in rx.finditer(cleaned):
            digits = sum(ch.isdigit() for ch in m.group(0))
            if 9 <= digits <= 15:
                return "phone"
    if _V291_PHI_ID_GROUPED_RE.search(cleaned):
        return "national_id"
    for m in _V291_PHI_ID_RUN_RE.finditer(cleaned):
        if not _v291_looks_like_compact_ts(m.group(0)):
            return "national_id"
    return None


def _v291_validate_clean_id(value: Any, field_name: str) -> str:
    if type(value) is not str:
        raise BridgeError(f"{field_name} must be an exact plain str")
    if not value.strip() or len(value) > 128:
        raise BridgeError(f"{field_name} must be a non-empty identifier (<= 128 chars)")
    if any(ord(ch) < 32 or ord(ch) == 127 or unicodedata.category(ch) in _GUARD_FORBIDDEN_CATS for ch in value):
        raise BridgeError(f"{field_name} contains disallowed control or format characters")
    if any(ch in value for ch in ('"', "'", "=")):
        raise BridgeError(f"{field_name} contains disallowed delimiter characters")
    phi_kind = _v291_phi_kind(value)
    if phi_kind is not None:
        raise BridgeError(f"{field_name} rejected: suspected PHI or file path ({phi_kind})")
    norm = unicodedata.normalize("NFKC", value.translate(_V291_CONFUSABLE_MAP))
    if any(ord(ch) < 32 or ord(ch) == 127 or unicodedata.category(ch) in _GUARD_FORBIDDEN_CATS for ch in norm):
        raise BridgeError(f"{field_name} contains disallowed control or format characters")
    if _V291_FORBIDDEN_LITERAL_RE.search(norm):
        raise BridgeError(f"{field_name} contains forbidden literal token")
    ascii_folded = _v291_fold_ascii(value)
    compact = re.sub(r"[^A-Za-z0-9]+", "", ascii_folded).lower()
    if _V291_F06_COMPACT_RE.search(compact) or _V291_F06_FOLDED_RE.search(ascii_folded):
        raise BridgeError(f"{field_name} rejected: disallowed quantitative bone density label")
    try:
        reject_quantitative_density(value, _path=field_name)
        reject_quantitative_density(ascii_folded, _path=field_name)
    except Exception:
        raise BridgeError(f"{field_name} rejected: disallowed quantitative bone density label") from None
    raw_nfkc = unicodedata.normalize("NFKC", value)
    raw_nfd = unicodedata.normalize("NFD", raw_nfkc)
    raw_folded = "".join(
        ch for ch in raw_nfd if unicodedata.category(ch) not in ("Mn", "Mc", "Me")
    ).replace("đ", "d").replace("Đ", "D")
    if (
        _guard_has_non_latin_letter(value)
        or _guard_has_non_latin_letter(raw_nfkc)
        or any(unicodedata.category(ch).startswith("L") and not ch.isascii() for ch in raw_folded)
    ):
        raise BridgeError(f"{field_name} rejected: disallowed non-ASCII Unicode letter or homoglyph")
    if any(unicodedata.category(ch) == "Nd" and not ch.isascii() for ch in value) or any(
        unicodedata.category(ch).startswith("N") and not ch.isascii() for ch in raw_nfkc
    ):
        raise BridgeError(f"{field_name} rejected: disallowed non-ASCII Unicode digit or numeric character")
    if any(ord(ch) in _V291_PHI_COLON_SLASH_MAP for ch in value) or any(
        ord(ch) in _V291_PHI_COLON_SLASH_MAP for ch in raw_nfkc
    ):
        raise BridgeError(f"{field_name} rejected: disallowed Unicode delimiter homoglyph")
    try:
        _guard_validate_clean_identifier(
            value,
            field_name=field_name,
            ascii_only=False,
            max_len=128,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )
    except _PhiF06GuardError:
        raise BridgeError(f"{field_name} rejected: suspected PHI, path, or disallowed label") from None
    return value


def _v291_strict_real(
    value: Any,
    label: str,
    *,
    allow_zero: bool = False,
    allow_negative: bool = False,
) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise BridgeError(f"{label} must be a finite real number, not bool")
    if isinstance(value, (complex, np.complexfloating, str, bytes, bytearray)):
        raise BridgeError(f"{label} must be a finite real number")
    if not isinstance(value, (int, float, np.integer, np.floating)):
        raise BridgeError(f"{label} must be a finite real number")
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise BridgeError(f"{label} is out of finite float range") from exc
    if not math.isfinite(out):
        raise BridgeError(f"{label} must be finite")
    if not allow_negative and out < 0.0:
        raise BridgeError(f"{label} must be non-negative")
    if not allow_zero and out == 0.0:
        raise BridgeError(f"{label} must be strictly positive")
    return out


def _v291_strict_int(value: Any, label: str, *, min_value: int, max_value: int) -> int:
    if type(value) is not int:
        raise BridgeError(f"{label} must be an exact int")
    if value < min_value or value > max_value:
        raise BridgeError(f"{label} must be in [{min_value}, {max_value}]")
    return value


def _v291_validate_vec3(raw: Any, label: str) -> np.ndarray:
    if raw is None or isinstance(raw, (bool, np.bool_, str, bytes, bytearray, _AbcMapping, set, frozenset)):
        raise BridgeError(f"{label} must be a 3-element finite real vector")
    if isinstance(raw, np.ndarray):
        if raw.dtype.kind == "b" or np.iscomplexobj(raw):
            raise BridgeError(f"{label} must not contain bool or complex values")
        if raw.ndim != 1 or raw.shape != (3,):
            raise BridgeError(f"{label} must have shape (3,)")
        if raw.dtype.kind == "O":
            vals = [_v291_strict_real(raw[i], f"{label}[{i}]", allow_zero=True, allow_negative=True) for i in range(3)]
            return np.array(vals, dtype=np.float64)
        if raw.dtype.kind not in ("f", "i", "u"):
            raise BridgeError(f"{label} must have real numeric dtype")
        arr = np.asarray(raw, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise BridgeError(f"{label} must contain finite numbers")
        return arr.copy()
    if not isinstance(raw, _AbcIterable):
        raise BridgeError(f"{label} must be a 3-element iterable")
    vals: List[float] = []
    for item in raw:
        if len(vals) >= 3:
            raise BridgeError(f"{label} must have exactly 3 elements")
        vals.append(_v291_strict_real(item, f"{label}[{len(vals)}]", allow_zero=True, allow_negative=True))
    if len(vals) != 3:
        raise BridgeError(f"{label} must have exactly 3 elements")
    return np.array(vals, dtype=np.float64)


def _v291_validate_mesh_arrays(
    raw_v: Any,
    raw_f: Any,
    label: str,
    *,
    min_verts: int = 4,
    min_faces: int = 4,
    require_closed_outward: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    for arr_raw, sub in ((raw_v, "vertices"), (raw_f, "faces")):
        if arr_raw is None or isinstance(
            arr_raw, (bool, np.bool_, str, bytes, bytearray, _AbcMapping, set, frozenset)
        ):
            raise BridgeError(f"{label} {sub} must be a 2D numeric array or sequence of triples")

    if isinstance(raw_v, np.ndarray):
        if raw_v.dtype.kind == "b" or np.iscomplexobj(raw_v):
            raise BridgeError(f"{label} vertices must not contain bool or complex values")
        if raw_v.ndim != 2 or raw_v.shape[1] != 3 or raw_v.shape[0] < min_verts:
            raise BridgeError(f"{label} vertices must have shape (N >= {min_verts}, 3)")
        if raw_v.dtype.kind == "O":
            if raw_v.shape[0] > _V291_MAX_ITER_ROWS:
                raise BridgeError(f"{label} object vertex array exceeds bound")
            rows_v = [
                [
                    _v291_strict_real(raw_v[i, j], f"{label}.vertices[{i},{j}]", allow_zero=True, allow_negative=True)
                    for j in range(3)
                ]
                for i in range(raw_v.shape[0])
            ]
            verts = np.asarray(rows_v, dtype=np.float64)
        elif raw_v.dtype.kind in ("f", "i", "u"):
            verts = np.asarray(raw_v, dtype=np.float64)
            if not np.all(np.isfinite(verts)):
                raise BridgeError(f"{label} vertices must be finite")
            verts = verts.copy()
        else:
            raise BridgeError(f"{label} vertices have unsupported dtype")
    else:
        if not isinstance(raw_v, _AbcIterable):
            raise BridgeError(f"{label} vertices must be iterable")
        rows_v_list: List[np.ndarray] = []
        for idx, row in enumerate(raw_v):
            if idx >= _V291_MAX_ITER_ROWS:
                raise BridgeError(f"{label} vertices iterable exceeds safety bound")
            rows_v_list.append(_v291_validate_vec3(row, f"{label}.vertices[{idx}]"))
        if len(rows_v_list) < min_verts:
            raise BridgeError(f"{label} requires at least {min_verts} vertices")
        verts = np.vstack(rows_v_list).astype(np.float64, copy=False)

    n_verts = int(verts.shape[0])

    def _strict_face_idx(x: Any, where: str) -> int:
        if isinstance(x, (bool, np.bool_)):
            raise BridgeError(f"{where} must be an integer index, not bool")
        if not isinstance(x, (int, np.integer)):
            raise BridgeError(f"{where} must be an integer vertex index")
        try:
            iv = int(x)
        except (TypeError, ValueError, OverflowError) as exc:
            raise BridgeError(f"{where} invalid integer index") from exc
        if iv < 0 or iv >= n_verts:
            raise BridgeError(f"{where} vertex index out of range")
        return iv

    if isinstance(raw_f, np.ndarray):
        if raw_f.dtype.kind == "b" or np.iscomplexobj(raw_f):
            raise BridgeError(f"{label} faces must not contain bool or complex values")
        if raw_f.ndim != 2 or raw_f.shape[1] != 3 or raw_f.shape[0] < min_faces:
            raise BridgeError(f"{label} faces must have shape (M >= {min_faces}, 3)")
        if raw_f.dtype.kind == "O":
            if raw_f.shape[0] > _V291_MAX_ITER_ROWS * 2:
                raise BridgeError(f"{label} object face array exceeds bound")
            rows_f = [
                [_strict_face_idx(raw_f[i, j], f"{label}.faces[{i},{j}]") for j in range(3)]
                for i in range(raw_f.shape[0])
            ]
            faces = np.asarray(rows_f, dtype=np.int64)
        elif raw_f.dtype.kind in ("i", "u"):
            if int(raw_f.min()) < 0 or int(raw_f.max()) >= n_verts:
                raise BridgeError(f"{label} face indices out of range")
            faces = np.asarray(raw_f, dtype=np.int64).copy()
        else:
            raise BridgeError(f"{label} faces must have integer dtype")
    else:
        if not isinstance(raw_f, _AbcIterable):
            raise BridgeError(f"{label} faces must be iterable")
        rows_f_list: List[Tuple[int, int, int]] = []
        for idx, row in enumerate(raw_f):
            if idx >= _V291_MAX_ITER_ROWS * 2:
                raise BridgeError(f"{label} faces iterable exceeds safety bound")
            if row is None or isinstance(
                row, (bool, np.bool_, str, bytes, bytearray, _AbcMapping, set, frozenset)
            ):
                raise BridgeError(f"{label}.faces[{idx}] must be a 3-index triple")
            if isinstance(row, np.ndarray):
                if row.dtype.kind == "b" or np.iscomplexobj(row) or row.ndim != 1 or row.shape != (3,):
                    raise BridgeError(f"{label}.faces[{idx}] must have 3 integer indices")
                triple = tuple(_strict_face_idx(row[j], f"{label}.faces[{idx},{j}]") for j in range(3))
            elif isinstance(row, _AbcIterable):
                items_f: List[int] = []
                for elem in row:
                    if len(items_f) >= 3:
                        raise BridgeError(f"{label}.faces[{idx}] must have exactly 3 indices")
                    items_f.append(_strict_face_idx(elem, f"{label}.faces[{idx},{len(items_f)}]"))
                if len(items_f) != 3:
                    raise BridgeError(f"{label}.faces[{idx}] must have exactly 3 indices")
                triple = (items_f[0], items_f[1], items_f[2])
            else:
                raise BridgeError(f"{label}.faces[{idx}] must be iterable")
            rows_f_list.append(triple)
        if len(rows_f_list) < min_faces:
            raise BridgeError(f"{label} requires at least {min_faces} faces")
        faces = np.asarray(rows_f_list, dtype=np.int64)

    if np.any((faces[:, 0] == faces[:, 1]) | (faces[:, 1] == faces[:, 2]) | (faces[:, 0] == faces[:, 2])):
        raise BridgeError(f"{label} contains index-degenerate triangles")

    with np.errstate(over="ignore", invalid="ignore"):
        e1 = verts[faces[:, 1]] - verts[faces[:, 0]]
        e2 = verts[faces[:, 2]] - verts[faces[:, 0]]
        cross = np.cross(e1, e2)
        if not (np.all(np.isfinite(e1)) and np.all(np.isfinite(e2)) and np.all(np.isfinite(cross))):
            raise BridgeError(f"{label} triangle geometry overflows finite float64 range")
        area2 = np.linalg.norm(cross, axis=1)
        if not np.all(np.isfinite(area2)) or float(np.max(area2)) <= 1e-18:
            raise BridgeError(f"{label} has degenerate zero-area geometry")

    if require_closed_outward:
        try:
            v_centered = verts - np.mean(verts, axis=0, keepdims=True)
            if not np.all(np.isfinite(v_centered)):
                raise BridgeError(f"{label} centered coordinates overflow")
            report = mesh_topology_report(v_centered, faces)
        except BridgeError:
            raise
        except Exception as exc:
            raise BridgeError(f"{label} failed topology validation") from exc
        if (
            not report.is_closed_manifold
            or report.n_index_degenerate_faces != 0
            or report.signed_volume is None
            or not math.isfinite(report.signed_volume)
            or report.signed_volume <= 0.0
        ):
            raise BridgeError(f"{label} must be a closed outward-oriented manifold mesh with positive volume")
    return verts, faces


def _v291_point_in_loop_2d(u_p: np.ndarray, v_p: np.ndarray, u_q: np.ndarray, v_q: np.ndarray, pt_u: float, pt_v: float) -> bool:
    au = u_p - pt_u
    av = v_p - pt_v
    bu = u_q - pt_u
    bv = v_q - pt_v
    crosses = (av > 0.0) != (bv > 0.0)
    det = au * bv - bu * av
    return bool(np.count_nonzero(crosses & (det * (bv - av) > 0.0)) % 2 == 1)


def _v291_loop_signed_area_centroid(
    u_p: np.ndarray,
    v_p: np.ndarray,
    u_q: np.ndarray,
    v_q: np.ndarray,
    *,
    _in_errstate: bool = False,
) -> Tuple[float, float, float]:
    n_inv = 1.0 / float(u_p.size)
    u0 = float(u_p.sum()) * n_inv
    v0 = float(v_p.sum()) * n_inv
    au = u_p - u0
    av = v_p - v0
    bu = u_q - u0
    bv = v_q - v0
    if _in_errstate:
        c = au * bv - bu * av
        area_signed = 0.5 * float(c.sum())
        if not math.isfinite(area_signed) or abs(area_signed) <= 1e-15:
            return area_signed, u0, v0
        mu = float(np.dot(au + bu, c)) / 6.0
        mv = float(np.dot(av + bv, c)) / 6.0
        return area_signed, u0 + mu / area_signed, v0 + mv / area_signed
    with np.errstate(over="ignore", invalid="ignore"):
        c = au * bv - bu * av
        area_signed = 0.5 * float(c.sum())
        if not math.isfinite(area_signed) or abs(area_signed) <= 1e-15:
            return area_signed, u0, v0
        mu = float(np.dot(au + bu, c)) / 6.0
        mv = float(np.dot(av + bv, c)) / 6.0
        cu = u0 + mu / area_signed
        cv = v0 + mv / area_signed
    return area_signed, cu, cv


def _v291_build_x_interval_index(
    lo: np.ndarray,
    hi: np.ndarray,
    block_size: int = 256,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Build exact blocked-max sorted interval index for 1D ``[lo, hi]`` queries (zero rounding)."""
    if isinstance(block_size, bool) or not isinstance(block_size, (int, np.integer)) or int(block_size) < 1:
        raise ValueError("block_size must be a positive integer")
    bs = int(block_size)
    lo_arr = np.asarray(lo, dtype=np.float64)
    hi_arr = np.asarray(hi, dtype=np.float64)
    if lo_arr.ndim != 1 or hi_arr.shape != lo_arr.shape:
        raise ValueError("lo and hi must be 1D arrays of equal shape")
    n = int(lo_arr.shape[0])
    if n == 0:
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=np.float64)
        return empty_i, empty_f, empty_f, empty_f, bs
    order = np.argsort(lo_arr, kind="quicksort")
    lo_s = np.ascontiguousarray(lo_arr[order], dtype=np.float64)
    hi_s = np.ascontiguousarray(hi_arr[order], dtype=np.float64)
    n_blocks = (n + bs - 1) // bs
    pad = n_blocks * bs - n
    if pad:
        hi_pad = np.empty(n_blocks * bs, dtype=np.float64)
        hi_pad[:n] = hi_s
        hi_pad[n:] = -math.inf
    else:
        hi_pad = hi_s
    # Use fmax (not max) so a single NaN hi cannot poison valid intervals in the same block.
    block_max_hi = np.fmax.reduce(hi_pad.reshape(n_blocks, bs), axis=1)
    return order, lo_s, hi_s, block_max_hi, bs


def _v291_query_x_intervals(
    x_index: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int],
    lo_upper: float,
    hi_lower: float,
    *,
    strict_lo: bool,
    inclusive_hi: bool,
) -> np.ndarray:
    """Return sorted original indices matching ``(lo < lo_upper)``/``<=`` and ``(hi >= hi_lower)``/``>``."""
    order, lo_s, hi_s, block_max_hi, block_size = x_index
    if order.size == 0 or math.isnan(lo_upper) or math.isnan(hi_lower):
        return np.empty(0, dtype=np.int64)
    end = int(np.searchsorted(lo_s, lo_upper, side="left" if strict_lo else "right"))
    if end == 0:
        return np.empty(0, dtype=np.int64)
    n_blocks = (end + block_size - 1) // block_size
    blk_hi = block_max_hi[:n_blocks]
    ok_blks = np.flatnonzero(blk_hi >= hi_lower if inclusive_hi else blk_hi > hi_lower)
    if ok_blks.size == 0:
        return np.empty(0, dtype=np.int64)
    parts: List[np.ndarray] = []
    for b_i in ok_blks.tolist():
        s0 = b_i * block_size
        s1 = s0 + block_size
        if s1 > end:
            s1 = end
        sub_hi = hi_s[s0:s1]
        m = (sub_hi >= hi_lower) if inclusive_hi else (sub_hi > hi_lower)
        if np.any(m):
            parts.append(order[s0:s1][m])
    if not parts:
        return np.empty(0, dtype=np.int64)
    out = parts[0] if len(parts) == 1 else np.concatenate(parts)
    out = np.sort(out, kind="quicksort")
    return out


def _v291_slice_bridge_plane(
    local_v: np.ndarray,
    faces: np.ndarray,
    station_x: float,
    *,
    face_comp_ids: Optional[np.ndarray] = None,
    x_index: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]] = None,
    _in_errstate: bool = False,
) -> Dict[str, Any]:
    """Exact half-open mesh-plane slice at x = station_x in local (e_x, e_y=occlusal, e_z=BL) frame."""
    if x_index is not None:
        active_idx = _v291_query_x_intervals(
            x_index, station_x, station_x, strict_lo=True, inclusive_hi=True
        )
    else:
        x_tri = local_v[faces, 0]
        lo = x_tri.min(axis=1)
        hi = x_tri.max(axis=1)
        active_idx = np.flatnonzero((lo < station_x) & (hi >= station_x))
    active = faces[active_idx]
    if active.shape[0] < 3:
        raise BridgeError("Empty or insufficient bridge cross-section at station")

    before = local_v[active, 0] < station_x
    after = before[:, (1, 2, 0)]
    n_verts = int(local_v.shape[0])

    def _cross(mask: np.ndarray, reverse: bool) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        i, j = np.nonzero(mask)
        low, high = active[i, j], active[i, (j + 1) % 3]
        if reverse:
            low, high = high, low
        a = local_v[low]
        b = local_v[high]
        if _in_errstate:
            denom = b[:, 0] - a[:, 0]
            if np.any(denom <= 0.0) or not np.all(np.isfinite(denom)):
                raise BridgeError("Degenerate cross-section edge crossing")
            t = (station_x - a[:, 0]) / denom
            pts_yz = a[:, 1:] + t[:, None] * (b[:, 1:] - a[:, 1:])
        else:
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                denom = b[:, 0] - a[:, 0]
                if np.any(denom <= 0.0) or not np.all(np.isfinite(denom)):
                    raise BridgeError("Degenerate cross-section edge crossing")
                t = (station_x - a[:, 0]) / denom
                pts_yz = a[:, 1:] + t[:, None] * (b[:, 1:] - a[:, 1:])
        if not np.all(np.isfinite(pts_yz)):
            raise BridgeError("Non-finite cross-section intersection point")
        keys = low.astype(np.int64) * n_verts + high.astype(np.int64)
        return pts_yz, keys, active_idx[i]

    p_yz, start_keys, face_ids_p = _cross(before & ~after, False)
    q_yz, end_keys, _ = _cross(~before & after, True)
    if len(p_yz) < 3 or len(p_yz) != len(q_yz):
        raise BridgeError("Open or empty bridge cross-section")

    start_keys_l = start_keys.tolist()
    end_keys_l = end_keys.tolist()
    edges: Dict[int, int] = {}
    for idx_e, k in enumerate(start_keys_l):
        if k in edges:
            raise BridgeError("Non-manifold branched bridge cross-section")
        edges[k] = idx_e
    if len(edges) != len(end_keys_l) or edges.keys() != set(end_keys_l):
        raise BridgeError("Open or non-closed bridge cross-section")

    loops: List[List[int]] = []
    max_steps = len(edges) + 1
    steps = 0
    while edges:
        steps += 1
        if steps > max_steps:
            raise BridgeError("Cross-section loop traversal bound exceeded")
        key = next(iter(edges))
        start_key = key
        loop: List[int] = []
        while key in edges:
            e_idx = edges.pop(key)
            loop.append(e_idx)
            key = end_keys_l[e_idx]
        if key != start_key or len(loop) < 3:
            raise BridgeError("Open or degenerate bridge cross-section loop")
        loops.append(loop)

    # Local 2D right-handed coordinates in slice plane: u = z_local (bucco-lingual), v = y_local (occlusal).
    loop_records: List[Dict[str, Any]] = []
    for ids in loops:
        idx_arr = np.asarray(ids, dtype=np.int64)
        u_p = p_yz[idx_arr, 1]
        v_p = p_yz[idx_arr, 0]
        u_q = q_yz[idx_arr, 1]
        v_q = q_yz[idx_arr, 0]
        area_s, cu, cv = _v291_loop_signed_area_centroid(
            u_p, v_p, u_q, v_q, _in_errstate=_in_errstate
        )
        if not (math.isfinite(area_s) and math.isfinite(cu) and math.isfinite(cv)):
            raise BridgeError("Non-finite cross-section loop geometry")
        if abs(area_s) <= 1e-12:
            # Skip zero-area tangent-vertex grazing loops when valid structural loops exist.
            continue
        comp_id_val = int(face_comp_ids[face_ids_p[idx_arr[0]]]) if face_comp_ids is not None else 0
        loop_records.append({
            "u_p": u_p,
            "v_p": v_p,
            "u_q": u_q,
            "v_q": v_q,
            "area_signed": area_s,
            "centroid_u": cu,
            "centroid_v": cv,
            "comp_id": comp_id_val,
        })

    outer_loops = [rec for rec in loop_records if rec["area_signed"] > 0.0]
    hole_loops = [rec for rec in loop_records if rec["area_signed"] < 0.0]
    if not outer_loops:
        raise BridgeError("Cross-section has no positively oriented outer loop")

    if len(outer_loops) == 1:
        active_outer = outer_loops[0]
    else:
        enclosing = [
            rec for rec in outer_loops
            if _v291_point_in_loop_2d(rec["u_p"], rec["v_p"], rec["u_q"], rec["v_q"], 0.0, 0.0)
        ]
        if len(enclosing) == 1:
            active_outer = enclosing[0]
        elif len(enclosing) > 1:
            enclosing.sort(key=lambda r: r["area_signed"])
            if math.isclose(enclosing[0]["area_signed"], enclosing[1]["area_signed"], rel_tol=1e-9, abs_tol=1e-9):
                raise BridgeError("Ambiguous nested outer cross-section loops around span axis")
            active_outer = enclosing[0]
        else:
            dists = sorted(
                ((math.hypot(rec["centroid_u"], rec["centroid_v"]), idx_r, rec) for idx_r, rec in enumerate(outer_loops)),
                key=lambda item: item[0],
            )
            if math.isclose(dists[0][0], dists[1][0], rel_tol=1e-9, abs_tol=1e-9):
                raise BridgeError("Ambiguous multi-loop bridge cross-section")
            active_outer = dists[0][2]

    if not hole_loops:
        enclosed_holes: List[Dict[str, Any]] = []
    else:
        enclosed_holes = [
            rec for rec in hole_loops
            if _v291_point_in_loop_2d(
                active_outer["u_p"],
                active_outer["v_p"],
                active_outer["u_q"],
                active_outer["v_q"],
                float(rec["u_p"][0]),
                float(rec["v_p"][0]),
            )
        ]

    if not enclosed_holes:
        u_all_p = active_outer["u_p"]
        v_all_p = active_outer["v_p"]
        u_all_q = active_outer["u_q"]
        v_all_q = active_outer["v_q"]
        net_area = active_outer["area_signed"]
        net_cu = active_outer["centroid_u"]
        net_cv = active_outer["centroid_v"]
    else:
        active_rings = [active_outer, *enclosed_holes]
        u_all_p = np.concatenate([r["u_p"] for r in active_rings])
        v_all_p = np.concatenate([r["v_p"] for r in active_rings])
        u_all_q = np.concatenate([r["u_q"] for r in active_rings])
        v_all_q = np.concatenate([r["v_q"] for r in active_rings])
        net_area, net_cu, net_cv = _v291_loop_signed_area_centroid(
            u_all_p, v_all_p, u_all_q, v_all_q, _in_errstate=_in_errstate
        )
    if not (math.isfinite(net_area) and math.isfinite(net_cu) and math.isfinite(net_cv)) or net_area <= 0.0:
        raise BridgeError("Invalid or non-positive cross-section area")

    # Exact Green's theorem second moment of area I_occ = integral((v - v_c)^2 dA) about centroidal axis.
    if _in_errstate:
        du_p = u_all_p - net_cu
        dv_p = v_all_p - net_cv
        du_q = u_all_q - net_cu
        dv_q = v_all_q - net_cv
        cross_c = du_p * dv_q - du_q * dv_p
        i_occ = float(np.dot(dv_p * dv_p + dv_p * dv_q + dv_q * dv_q, cross_c)) / 12.0
    else:
        with np.errstate(over="ignore", invalid="ignore"):
            du_p = u_all_p - net_cu
            dv_p = v_all_p - net_cv
            du_q = u_all_q - net_cu
            dv_q = v_all_q - net_cv
            cross_c = du_p * dv_q - du_q * dv_p
            i_occ = float(np.dot(dv_p * dv_p + dv_p * dv_q + dv_q * dv_q, cross_c)) / 12.0

    outer_u = active_outer["u_p"]
    outer_v = active_outer["v_p"]
    h_mm = float(outer_v.max() - outer_v.min())
    w_mm = float(outer_u.max() - outer_u.min())
    y_max = float(np.abs(outer_v - net_cv).max())
    if (
        not (math.isfinite(i_occ) and math.isfinite(h_mm) and math.isfinite(w_mm) and math.isfinite(y_max))
        or i_occ <= 0.0
        or h_mm <= 0.0
        or w_mm <= 0.0
        or y_max <= 0.0
    ):
        raise BridgeError("Invalid or overflowed cross-section mechanical properties")

    z_occ = i_occ / y_max
    if not math.isfinite(z_occ) or z_occ <= 0.0:
        raise BridgeError("Invalid or overflowed cross-section elastic modulus")

    return {
        "station_x": float(station_x),
        "area_mm2": float(net_area),
        "second_moment_mm4": float(i_occ),
        "section_modulus_mm3": float(z_occ),
        "height_mm": float(h_mm),
        "width_mm": float(w_mm),
        "centroid_y": float(net_cv),
        "centroid_z": float(net_cu),
        "outer_u_p": active_outer["u_p"],
        "outer_v_p": active_outer["v_p"],
        "outer_u_q": active_outer["u_q"],
        "outer_v_q": active_outer["v_q"],
        "comp_id": active_outer["comp_id"],
    }


def _v291_connected_bridge_component(
    bv: np.ndarray,
    local_b: np.ndarray,
    bf: np.ndarray,
    span_len: float,
) -> np.ndarray:
    """Validate every connected shell and return the single connected load-path component spanning [0, span_len]."""
    n_verts = int(bv.shape[0])
    n_faces = int(bf.shape[0])
    v_to_faces: List[List[int]] = [[] for _ in range(n_verts)]
    for f_idx in range(n_faces):
        i0, i1, i2 = int(bf[f_idx, 0]), int(bf[f_idx, 1]), int(bf[f_idx, 2])
        v_to_faces[i0].append(f_idx)
        v_to_faces[i1].append(f_idx)
        v_to_faces[i2].append(f_idx)

    face_comp_ids = np.full(n_faces, -1, dtype=np.int64)
    comp_face_lists: List[List[int]] = []
    for f_seed in range(n_faces):
        if face_comp_ids[f_seed] != -1:
            continue
        cid = len(comp_face_lists)
        face_comp_ids[f_seed] = cid
        comp_list: List[int] = [f_seed]
        q = _deque([f_seed])
        while q:
            cur = q.popleft()
            for vi in (int(bf[cur, 0]), int(bf[cur, 1]), int(bf[cur, 2])):
                for nb in v_to_faces[vi]:
                    if face_comp_ids[nb] == -1:
                        face_comp_ids[nb] = cid
                        comp_list.append(nb)
                        q.append(nb)
        comp_face_lists.append(comp_list)

    eps_end = max(1e-6 * span_len, 1e-6)
    spanning_cids: List[int] = []
    comp_face_arrays: List[np.ndarray] = []
    for cid, flist in enumerate(comp_face_lists):
        f_sub = bf[np.asarray(flist, dtype=np.int64)]
        comp_face_arrays.append(f_sub)
        used_v, inv_idx = np.unique(f_sub.ravel(), return_inverse=True)
        # Validate every individual shell when multiple shells are present.
        if len(comp_face_lists) > 1:
            v_sub = bv[used_v]
            f_remapped = inv_idx.reshape(-1, 3)
            v_sub_c = v_sub - np.mean(v_sub, axis=0, keepdims=True)
            rep_c = mesh_topology_report(v_sub_c, f_remapped)
            if (
                not rep_c.is_closed_manifold
                or rep_c.n_index_degenerate_faces != 0
                or rep_c.signed_volume is None
                or not math.isfinite(rep_c.signed_volume)
                or rep_c.signed_volume <= 0.0
            ):
                raise BridgeError("Every bridge mesh component must be a closed outward manifold with positive volume")
        xs_c = local_b[used_v, 0]
        if float(np.min(xs_c)) <= eps_end and float(np.max(xs_c)) >= span_len - eps_end:
            spanning_cids.append(cid)

    if not spanning_cids:
        raise BridgeError("Bridge mesh has no connected load path spanning from span_start_lps to span_end_lps")

    if len(comp_face_lists) == 1:
        return bf

    # Multiple valid closed shells: ensure the active cross-section around the span axis at BOTH
    # endpoints belongs to the SAME connected spanning component (never jumping across a gap).
    x_s0 = min(1e-4 * span_len, 0.05 * span_len)
    x_s1 = span_len - x_s0
    sl0 = _v291_slice_bridge_plane(local_b, bf, x_s0, face_comp_ids=face_comp_ids)
    sl1 = _v291_slice_bridge_plane(local_b, bf, x_s1, face_comp_ids=face_comp_ids)
    c_start = int(sl0["comp_id"])
    c_end = int(sl1["comp_id"])
    if c_start != c_end or c_start not in spanning_cids:
        raise BridgeError("Bridge connector load path is disconnected between span endpoints")
    return comp_face_arrays[c_start]


def _v291_extract_x_edges(
    local_b: np.ndarray,
    bf_conn: np.ndarray,
    span_len: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Deduplicate undirected edges of bf_conn with non-zero span-x extent, oriented x0 < x1."""
    raw_e = np.vstack((bf_conn[:, [0, 1]], bf_conn[:, [1, 2]], bf_conn[:, [2, 0]]))
    lo_v = np.minimum(raw_e[:, 0], raw_e[:, 1])
    hi_v = np.maximum(raw_e[:, 0], raw_e[:, 1])
    n_v = int(local_b.shape[0])
    keys = lo_v.astype(np.int64) * n_v + hi_v.astype(np.int64)
    _, uniq_idx = np.unique(keys, return_index=True)
    u = lo_v[uniq_idx]
    v = hi_v[uniq_idx]
    xu = local_b[u, 0]
    xv = local_b[v, 0]
    swap = xu > xv
    u_ord = np.where(swap, v, u)
    v_ord = np.where(swap, u, v)
    x0 = local_b[u_ord, 0]
    x1 = local_b[v_ord, 0]
    dx = x1 - x0
    keep = dx > 1e-12 * span_len
    u_ord = u_ord[keep]
    v_ord = v_ord[keep]
    x0 = x0[keep]
    x1 = x1[keep]
    dx = dx[keep]
    y0 = local_b[u_ord, 1]
    y1 = local_b[v_ord, 1]
    z0 = local_b[u_ord, 2]
    z1 = local_b[v_ord, 2]
    sy = (y1 - y0) / dx
    sz = (z1 - z0) / dx
    return x0, x1, y0, sy, z0, sz


def _v291_extract_x_slabs(
    local_b: np.ndarray,
    bf_conn: np.ndarray,
    span_len: float,
) -> Tuple[
    np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
]:
    """Decompose triangles of bf_conn into affine cross-section slabs (P(x)->Q(x)) on (x_lo, x_hi].

    Each slab stores pre-centered (u=z-u_ref, v=y-v_ref) edge parameterizations matching the exact
    right-handed orientation of _v291_slice_bridge_plane, enabling O(F log F) additive Green's-theorem
    cross-section Area A(x), second moment I_occ(x), section modulus Z_occ(x), and bounding-box sweep.
    """
    conn_verts = np.unique(bf_conn.ravel())
    u_ref = float(np.mean(local_b[conn_verts, 2]))
    v_ref = float(np.mean(local_b[conn_verts, 1]))
    xs = local_b[:, 0]
    us = local_b[:, 2] - u_ref
    vs = local_b[:, 1] - v_ref

    x_tri = xs[bf_conn]
    order = np.argsort(x_tri, axis=1, kind="mergesort")
    rows = np.arange(bf_conn.shape[0], dtype=np.int64)
    ia = order[:, 0]
    ib = order[:, 1]
    ic = order[:, 2]
    is_even = ib == ((ia + 1) % 3)

    va = bf_conn[rows, ia]
    vb = bf_conn[rows, ib]
    vc = bf_conn[rows, ic]
    xa = xs[va]
    xb = xs[vb]
    xc = xs[vc]

    tol_x = 1e-12 * span_len
    m1 = (xb - xa > tol_x) & (xb > 0.0) & (xa < span_len)
    m2 = (xc - xb > tol_x) & (xc > 0.0) & (xb < span_len)

    p0_1 = va[m1]
    p1_1 = np.where(is_even[m1], vb[m1], vc[m1])
    q0_1 = va[m1]
    q1_1 = np.where(is_even[m1], vc[m1], vb[m1])

    p0_2 = np.where(is_even[m2], vb[m2], va[m2])
    p1_2 = vc[m2]
    q0_2 = np.where(is_even[m2], va[m2], vb[m2])
    q1_2 = vc[m2]

    s_xlo = np.concatenate((xa[m1], xb[m2]))
    s_xhi = np.concatenate((xb[m1], xc[m2]))
    p0 = np.concatenate((p0_1, p0_2))
    p1 = np.concatenate((p1_1, p1_2))
    q0 = np.concatenate((q0_1, q0_2))
    q1 = np.concatenate((q1_1, q1_2))

    xp0 = xs[p0]
    dxp = xs[p1] - xp0
    up0 = us[p0]
    vp0 = vs[p0]
    sup = (us[p1] - up0) / dxp
    svp = (vs[p1] - vp0) / dxp

    xq0 = xs[q0]
    dxq = xs[q1] - xq0
    uq0 = us[q0]
    vq0 = vs[q0]
    suq = (us[q1] - uq0) / dxq
    svq = (vs[q1] - vq0) / dxq

    return s_xlo, s_xhi, xp0, up0, vp0, sup, svp, xq0, uq0, vq0, suq, svq


def _v291_select_critical_vertex_planes(
    uniq_vx: List[float],
    cluster_hi: List[float],
    local_b: np.ndarray,
    bf_conn: np.ndarray,
    span_len: float,
    req_area: float,
    req_modulus: float,
    req_height: float,
) -> Tuple[List[float], bool]:
    """Exact O(F log F) additive Green's-theorem cross-section sweep across ALL interior vertex planes.

    Evaluates exact cross-section Area A(x), centroidal second moment I_occ(x), elastic section
    modulus Z_occ(x), height h(x), width w(x), and variance r2(x) at left/right one-sided limits
    of every vertex-plane cluster and at every inter-ring bay midpoint (catching constant-bbox &
    constant-r2 concave pinches, step discontinuities, and mid-bay twisted hyperboloid waists).
    Rejects empty air-gap intervals immediately and fails closed if >512 critical planes exist.
    """
    m_pts = len(uniq_vx)
    if m_pts <= 256:
        return list(uniq_vx), False

    (
        s_xlo, s_xhi,
        xp0, up0, vp0, sup, svp,
        xq0, uq0, vq0, suq, svq,
    ) = _v291_extract_x_slabs(local_b, bf_conn, span_len)
    n_s = int(s_xlo.shape[0])
    if n_s < 3:
        raise BridgeError("Insufficient span-crossing triangles along bridge connector")

    enter_order = np.argsort(s_xlo, kind="mergesort")
    exit_order = np.argsort(s_xhi, kind="mergesort")
    xlo_l = s_xlo.tolist()
    xhi_l = s_xhi.tolist()
    enter_l = enter_order.tolist()
    exit_l = exit_order.tolist()
    slab_arr = np.column_stack((xp0, up0, vp0, sup, svp, xq0, uq0, vq0, suq, svq))
    slab_arr = np.ascontiguousarray(slab_arr, dtype=np.float64)

    cap = max(64, min(n_s, 1024))
    act_buf = np.empty((cap, 10), dtype=np.float64)
    act_ids = np.empty(cap, dtype=np.int64)
    slot_of: Dict[int, int] = {}
    n_act = 0
    p_en = 0
    p_ex = 0
    work_ops = 0
    work_limit = 8_000_000

    def _eval_at(x_eval: float) -> Tuple[float, float, float, float, float, float]:
        nonlocal p_en, p_ex, work_ops, n_act, cap, act_buf, act_ids
        while p_en < n_s and xlo_l[enter_l[p_en]] < x_eval:
            sid = enter_l[p_en]
            if xhi_l[sid] > x_eval:
                if n_act == cap:
                    new_cap = cap * 2
                    new_buf = np.empty((new_cap, 10), dtype=np.float64)
                    new_buf[:n_act] = act_buf
                    new_ids = np.empty(new_cap, dtype=np.int64)
                    new_ids[:n_act] = act_ids
                    act_buf = new_buf
                    act_ids = new_ids
                    cap = new_cap
                act_buf[n_act] = slab_arr[sid]
                act_ids[n_act] = sid
                slot_of[sid] = n_act
                n_act += 1
            p_en += 1
        while p_ex < n_s and xhi_l[exit_l[p_ex]] <= x_eval:
            sid_out = exit_l[p_ex]
            slot = slot_of.pop(sid_out, None)
            if slot is not None:
                n_act -= 1
                if slot < n_act:
                    moved_sid = int(act_ids[n_act])
                    act_buf[slot] = act_buf[n_act]
                    act_ids[slot] = moved_sid
                    slot_of[moved_sid] = slot
            p_ex += 1
        if n_act < 3:
            raise BridgeError("Empty cross-section gap detected during bridge exact area sweep")
        work_ops += n_act
        if work_ops > work_limit:
            raise BridgeError("Bridge mesh exceeds exact cross-section sweep budget")

        buf = act_buf[:n_act]
        dxp_v = x_eval - buf[:, 0]
        up_v = buf[:, 1] + buf[:, 3] * dxp_v
        vp_v = buf[:, 2] + buf[:, 4] * dxp_v
        dxq_v = x_eval - buf[:, 5]
        uq_v = buf[:, 6] + buf[:, 8] * dxq_v
        vq_v = buf[:, 7] + buf[:, 9] * dxq_v

        u_min_p = float(up_v.min())
        u_min_q = float(uq_v.min())
        u_min = u_min_p if u_min_p < u_min_q else u_min_q
        u_max_p = float(up_v.max())
        u_max_q = float(uq_v.max())
        u_max = u_max_p if u_max_p > u_max_q else u_max_q
        v_min_p = float(vp_v.min())
        v_min_q = float(vq_v.min())
        v_min = v_min_p if v_min_p < v_min_q else v_min_q
        v_max_p = float(vp_v.max())
        v_max_q = float(vq_v.max())
        v_max = v_max_p if v_max_p > v_max_q else v_max_q

        cross_v = up_v * vq_v - uq_v * vp_v
        sum_2a = float(cross_v.sum())
        sum_6mv = float(np.dot(vp_v + vq_v, cross_v))
        sum_12iv0 = float(np.dot(vp_v * vp_v + vp_v * vq_v + vq_v * vq_v, cross_v))
        sum_u = float(up_v.sum())
        sum_v = float(vp_v.sum())
        sum_u2 = float(np.dot(up_v, up_v))
        sum_v2 = float(np.dot(vp_v, vp_v))

        if not (math.isfinite(sum_2a) and math.isfinite(sum_6mv) and math.isfinite(sum_12iv0)):
            raise BridgeError("Non-finite cross-section moment during bridge sweep")

        area_v = 0.5 * sum_2a
        h_v = max(0.0, v_max - v_min)
        w_v = max(0.0, u_max - u_min)
        if area_v > 1e-12:
            vc = (sum_6mv / 6.0) / area_v
            i_v = max(0.0, (sum_12iv0 / 12.0) - area_v * vc * vc)
            y_ext = max(abs(v_max - vc), abs(v_min - vc))
            z_v = (i_v / y_ext) if y_ext > 1e-12 else 0.0
        else:
            area_v = max(0.0, area_v)
            i_v = 0.0
            z_v = 0.0

        inv_n = 1.0 / float(n_act)
        mean_u = sum_u * inv_n
        mean_v = sum_v * inv_n
        r2_v = max(0.0, (sum_u2 * inv_n - mean_u * mean_u) + (sum_v2 * inv_n - mean_v * mean_v))
        return area_v, i_v, z_v, h_v, w_v, r2_v

    a_exact = np.empty(m_pts, dtype=np.float64)
    i_exact = np.empty(m_pts, dtype=np.float64)
    z_exact = np.empty(m_pts, dtype=np.float64)
    h_env = np.empty(m_pts, dtype=np.float64)
    w_env = np.empty(m_pts, dtype=np.float64)
    r2_env = np.empty(m_pts, dtype=np.float64)
    must_crit: set = {0, m_pts - 1}
    aux_crit: set = set()

    def _bay_has_dip(
        m_a: Tuple[float, float, float, float, float, float],
        m_m: Tuple[float, float, float, float, float, float],
        m_b: Tuple[float, float, float, float, float, float],
    ) -> bool:
        aa, _, za, ha, _, _ = m_a
        am, _, zm, hm, _, _ = m_m
        ab, _, zb, hb, _, _ = m_b
        a_end = min(aa, ab)
        a_qmin = min(a_end, am)
        a2 = 2.0 * (aa + ab - 2.0 * am)
        if a2 > 1e-12 * max(1.0, aa, ab):
            t_s = (3.0 * aa + ab - 4.0 * am) / (2.0 * a2)
            if 0.0 < t_s < 1.0:
                a_cand = aa + t_s * (4.0 * am - 3.0 * aa - ab) + t_s * t_s * a2
                if a_cand < a_qmin:
                    a_qmin = a_cand
        if a_qmin < a_end - 1e-7 * max(1.0, aa, ab):
            return True
        if zm < min(za, zb) - 1e-7 * max(1.0, za, zb):
            return True
        if hm < min(ha, hb) - 1e-7 * max(1.0, ha, hb):
            return True
        return False

    gap0 = uniq_vx[0]
    if gap0 > 4e-12 * span_len:
        m_prev_r = _eval_at(min(1e-7 * span_len, 0.25 * gap0))
    else:
        m_prev_r = _eval_at(0.5 * gap0)

    for k in range(m_pts):
        prev_hi = 0.0 if k == 0 else cluster_hi[k - 1]
        lo_k = uniq_vx[k]
        hi_k = cluster_hi[k]
        next_lo = span_len if k == m_pts - 1 else uniq_vx[k + 1]
        gap_l = lo_k - prev_hi
        gap_r = next_lo - hi_k

        if gap_l > 4e-12 * span_len:
            d_l = min(1e-7 * span_len, 0.25 * gap_l)
            m_mid = _eval_at(0.5 * (prev_hi + lo_k))
            m_l = _eval_at(lo_k - d_l)
        else:
            m_mid = _eval_at(0.5 * (prev_hi + lo_k))
            m_l = m_mid

        if _bay_has_dip(m_prev_r, m_mid, m_l):
            must_crit.add(k)
            if k > 0:
                must_crit.add(k - 1)

        if gap_r > 4e-12 * span_len:
            d_r = min(1e-7 * span_len, 0.25 * gap_r)
            m_r = _eval_at(hi_k + d_r)
        else:
            m_r = _eval_at(0.5 * (hi_k + next_lo))

        al, il, zl, hl, wl, r2l = m_l
        ar, ir, zr, hr, wr, r2r = m_r
        a_k = min(al, ar)
        i_k = min(il, ir)
        z_k = min(zl, zr)
        h_k = min(hl, hr)
        w_k = min(wl, wr)
        r2_k = min(r2l, r2r)

        a_exact[k] = a_k
        i_exact[k] = i_k
        z_exact[k] = z_k
        h_env[k] = h_k
        w_env[k] = w_k
        r2_env[k] = r2_k

        # Retain any step discontinuity across cluster k or degenerate/threshold-violating cross-section.
        if (
            abs(ar - al) > 1e-6 * max(1.0, al, ar)
            or abs(zr - zl) > 1e-6 * max(1.0, zl, zr)
            or abs(hr - hl) > 1e-6 * max(1.0, hl, hr)
            or abs(wr - wl) > 1e-6 * max(1.0, wl, wr)
            or a_k <= 1e-12
            or a_k < req_area
            or z_k < req_modulus
            or h_k < req_height
        ):
            must_crit.add(k)

        m_prev_r = m_r

    # Check final trailing interval (cluster_hi[-1], span_len).
    gap_end = span_len - cluster_hi[-1]
    if gap_end > 4e-12 * span_len:
        d_end = min(1e-7 * span_len, 0.25 * gap_end)
        m_mid_end = _eval_at(0.5 * (cluster_hi[-1] + span_len))
        m_l_end = _eval_at(span_len - d_end)
        if _bay_has_dip(m_prev_r, m_mid_end, m_l_end):
            must_crit.add(m_pts - 1)
    else:
        _eval_at(0.5 * (cluster_hi[-1] + span_len))

    # 1. All discrete local minima (mandatory) AND non-minimum sharp slope kinks (auxiliary)
    #    of exact A, I, Z, h, w, and variance r2.
    for arr in (a_exact, i_exact, z_exact, h_env, w_env, r2_env):
        for k in range(1, m_pts - 1):
            v_l = float(arr[k - 1])
            v_c = float(arr[k])
            v_r = float(arr[k + 1])
            tol_v = 1e-9 * max(1.0, abs(v_c))
            if v_c <= v_l + tol_v and v_c <= v_r + tol_v and (v_c < v_l - tol_v or v_c < v_r - tol_v):
                must_crit.add(k)
                continue
            dx_l = uniq_vx[k] - uniq_vx[k - 1]
            dx_r = uniq_vx[k + 1] - uniq_vx[k]
            if dx_l > 1e-12 * span_len and dx_r > 1e-12 * span_len:
                sl_l = (v_c - v_l) / dx_l
                sl_r = (v_r - v_c) / dx_r
                if abs(sl_r - sl_l) > 0.05 * max(1.0, abs(sl_l), abs(sl_r)):
                    aux_crit.add(k)

    # 2. Global narrowest planes by exact A, Z, h, w (top-48) and I, r2 (top-32).
    k_top_primary = min(48, m_pts)
    for arr in (a_exact, z_exact, h_env, w_env):
        top_idx = np.argpartition(arr, k_top_primary - 1)[:k_top_primary]
        must_crit.update(int(i) for i in top_idx.tolist())
    k_top_aux = min(32, m_pts)
    for arr in (i_exact, r2_env):
        top_idx = np.argpartition(arr, k_top_aux - 1)[:k_top_aux]
        must_crit.update(int(i) for i in top_idx.tolist())

    # 3. 64 spatially uniform x-coordinate anchors (NOT index-uniform!).
    for x_anc in np.linspace(0.0, span_len, 66, dtype=np.float64)[1:-1].tolist():
        pos = _bisect_left(uniq_vx, x_anc)
        if pos < m_pts:
            must_crit.add(pos)
        if pos > 0:
            must_crit.add(pos - 1)

    r2_med = max(1e-12, float(np.median(r2_env)))

    def _margin_key(i: int) -> Tuple[float, int]:
        return (
            min(
                float(a_exact[i]) / req_area,
                float(z_exact[i]) / req_modulus,
                float(h_env[i]) / req_height,
                float(r2_env[i]) / r2_med,
            ),
            i,
        )

    if len(must_crit) > 512:
        # Prioritize the 512 most threatening mandatory planes by exact structural margin;
        # caller fails closed if PASS!
        ranked = sorted(must_crit, key=_margin_key)[:512]
        return [uniq_vx[i] for i in sorted(ranked)], True

    aux_only = aux_crit - must_crit
    remaining = 512 - len(must_crit)
    if remaining > 0 and aux_only:
        if len(aux_only) <= remaining:
            selected = must_crit | aux_only
        else:
            selected = must_crit | set(sorted(aux_only, key=_margin_key)[:remaining])
    else:
        selected = must_crit
    return [uniq_vx[i] for i in sorted(selected)], False


def _v291_upper_envelope_kinks(
    lines: List[Tuple[float, float]],
    xa: float,
    xb: float,
    span_len: float,
) -> List[float]:
    """Exact O(K log K) convex-hull breakpoints of max_i (m_i * x + c_i) strictly inside (xa, xb)."""
    if len(lines) < 2:
        return []
    # Sort by slope ascending; for duplicate slopes keep only the largest intercept c.
    lines_sorted = sorted(lines, key=lambda mc: (mc[0], -mc[1]))
    dedup: List[Tuple[float, float]] = []
    for m, c in lines_sorted:
        if dedup and abs(m - dedup[-1][0]) <= 1e-13:
            if c > dedup[-1][1]:
                dedup[-1] = (m, c)
        else:
            dedup.append((m, c))
    if len(dedup) < 2:
        return []

    hull: List[Tuple[float, float]] = []
    for m, c in dedup:
        while len(hull) >= 2:
            m1, c1 = hull[-2]
            m2, c2 = hull[-1]
            # Intersect (m1,c1)-(m2,c2) vs (m2,c2)-(m,c): pop (m2,c2) if x12 >= x23.
            if (c1 - c2) * (m - m2) >= (c2 - c) * (m2 - m1):
                hull.pop()
            else:
                break
        hull.append((m, c))

    eps_int = 1e-9 * span_len
    kinks: List[float] = []
    for i in range(len(hull) - 1):
        m1, c1 = hull[i]
        m2, c2 = hull[i + 1]
        dm = m2 - m1
        if abs(dm) <= 1e-15:
            continue
        x_int = (c1 - c2) / dm
        if math.isfinite(x_int) and xa + eps_int < x_int < xb - eps_int:
            kinks.append(float(x_int))
    return kinks


def _v291_interval_y_kinks(
    edge_data: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    xa: float,
    xb: float,
    span_len: float,
    *,
    max_kinks: int = 32,
    edge_x_index: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]] = None,
) -> List[float]:
    """Exact interior y-envelope crossing planes y_i(x)=y_j(x) on unchanged-topology interval (xa, xb)."""
    x0, x1, y0, sy, _z0, _sz = edge_data
    eps_ov = 1e-9 * span_len
    if edge_x_index is not None:
        idx = _v291_query_x_intervals(
            edge_x_index, xa + eps_ov, xb - eps_ov, strict_lo=False, inclusive_hi=True
        )
    else:
        mask = (x0 <= xa + eps_ov) & (x1 >= xb - eps_ov)
        idx = np.flatnonzero(mask)
    if idx.size < 2:
        return []
    m_arr = sy[idx]
    c_arr = y0[idx] - m_arr * x0[idx]
    up_lines = [(float(m_arr[i]), float(c_arr[i])) for i in range(idx.size)]
    dn_lines = [(-m, -c) for m, c in up_lines]
    kinks = _v291_upper_envelope_kinks(up_lines, xa, xb, span_len)
    kinks.extend(_v291_upper_envelope_kinks(dn_lines, xa, xb, span_len))
    if not kinks:
        return []
    kinks.sort()
    dedup_k: List[float] = [kinks[0]]
    for kv in kinks[1:]:
        if kv - dedup_k[-1] > 1e-9 * span_len:
            dedup_k.append(kv)
    if len(dedup_k) > max_kinks:
        # Rank by exact piecewise-linear h_env(x) = max(m*x+c) - min(m*x+c) so minimum-height kinks are ALWAYS kept!
        xk_arr = np.asarray(dedup_k, dtype=np.float64)
        ys_eval = m_arr[:, None] * xk_arr[None, :] + c_arr[:, None]
        h_vals = np.max(ys_eval, axis=0) - np.min(ys_eval, axis=0)
        best_idx = sorted(int(i) for i in np.argpartition(h_vals, max_kinks - 1)[:max_kinks].tolist())
        dedup_k = [dedup_k[i] for i in best_idx]
    return dedup_k


def _v291_clip_poly_2d_halfplane(
    poly: List[Tuple[float, float]],
    ax: float,
    az: float,
    bx: float,
    bz: float,
) -> List[Tuple[float, float]]:
    """Sutherland-Hodgman clip of 2-D polygon in (x, z) to left half-plane of directed edge A -> B."""
    if not poly:
        return []
    dx = bx - ax
    dz = bz - az
    out: List[Tuple[float, float]] = []
    n = len(poly)
    for i in range(n):
        p0x, p0z = poly[i]
        p1x, p1z = poly[(i + 1) % n]
        s0 = dx * (p0z - az) - dz * (p0x - ax)
        s1 = dx * (p1z - az) - dz * (p1x - ax)
        in0 = s0 >= -1e-11
        in1 = s1 >= -1e-11
        if in0 and in1:
            out.append((p1x, p1z))
        elif in0 and not in1:
            denom = s0 - s1
            if abs(denom) > 1e-24:
                t = max(0.0, min(1.0, s0 / denom))
                out.append((p0x + t * (p1x - p0x), p0z + t * (p1z - p0z)))
        elif not in0 and in1:
            denom = s0 - s1
            if abs(denom) > 1e-24:
                t = max(0.0, min(1.0, s0 / denom))
                out.append((p0x + t * (p1x - p0x), p0z + t * (p1z - p0z)))
            out.append((p1x, p1z))
    return out


def _v291_clip_poly_x_strip(
    poly: List[Tuple[float, float]],
    x_lo: float,
    x_hi: float,
) -> List[Tuple[float, float]]:
    """Clip 2-D (x, z) polygon to vertical strip x_lo <= x <= x_hi."""
    def _clip_x(pts: List[Tuple[float, float]], bound: float, keep_ge: bool) -> List[Tuple[float, float]]:
        if not pts:
            return []
        res: List[Tuple[float, float]] = []
        n = len(pts)
        for i in range(n):
            p0x, p0z = pts[i]
            p1x, p1z = pts[(i + 1) % n]
            in0 = (p0x >= bound - 1e-11) if keep_ge else (p0x <= bound + 1e-11)
            in1 = (p1x >= bound - 1e-11) if keep_ge else (p1x <= bound + 1e-11)
            if in0 and in1:
                res.append((p1x, p1z))
            elif in0 and not in1:
                denom = p1x - p0x
                if abs(denom) > 1e-24:
                    t = max(0.0, min(1.0, (bound - p0x) / denom))
                    res.append((bound, p0z + t * (p1z - p0z)))
            elif not in0 and in1:
                denom = p1x - p0x
                if abs(denom) > 1e-24:
                    t = max(0.0, min(1.0, (bound - p0x) / denom))
                    res.append((bound, p0z + t * (p1z - p0z)))
                res.append((p1x, p1z))
        return res

    return _clip_x(_clip_x(poly, x_lo, True), x_hi, False)


def _v291_exact_xz_triangle_pair_min_clearance(
    local_b: np.ndarray,
    bf: np.ndarray,
    local_g: np.ndarray,
    gf: np.ndarray,
    eps_x: float,
    span_len: float,
    init_min_clr: float,
) -> float:
    """Exact continuous minimum (y_bridge - y_gingiva) over ALL overlapping (T_b, T_g) pairs in XZ.

    Because y_b(x, z) - y_g(x, z) is affine on every convex intersection polygon T_b ∩ T_g ∩ [eps_x, span_len-eps_x],
    its exact global minimum is attained at a polygon vertex (including triangle-triangle edge crossings).
    """
    best_clr = float(init_min_clr)
    b0 = local_b[bf[:, 0]]
    b1 = local_b[bf[:, 1]]
    b2 = local_b[bf[:, 2]]
    b_fn = np.cross(b1 - b0, b2 - b0)
    be1x = b1[:, 0] - b0[:, 0]
    be1z = b1[:, 2] - b0[:, 2]
    be2x = b2[:, 0] - b0[:, 0]
    be2z = b2[:, 2] - b0[:, 2]
    b_det = be1x * be2z - be1z * be2x
    bx_min = np.minimum(np.minimum(b0[:, 0], b1[:, 0]), b2[:, 0])
    bx_max = np.maximum(np.maximum(b0[:, 0], b1[:, 0]), b2[:, 0])
    b_keep = (b_fn[:, 1] < -1e-12) & (np.abs(b_det) > 1e-14) & (bx_max > eps_x) & (bx_min < span_len - eps_x)
    if not np.any(b_keep):
        return best_clr

    b0, b1, b2 = b0[b_keep], b1[b_keep], b2[b_keep]
    be1x, be1z, be2x, be2z = be1x[b_keep], be1z[b_keep], be2x[b_keep], be2z[b_keep]
    b_inv_det = 1.0 / b_det[b_keep]
    bx_min = np.maximum(bx_min[b_keep], eps_x)
    bx_max = np.minimum(bx_max[b_keep], span_len - eps_x)
    bz_min = np.minimum(np.minimum(b0[:, 2], b1[:, 2]), b2[:, 2])
    bz_max = np.maximum(np.maximum(b0[:, 2], b1[:, 2]), b2[:, 2])
    by_min = np.minimum(np.minimum(b0[:, 1], b1[:, 1]), b2[:, 1])

    dom_x0 = float(np.min(bx_min))
    dom_x1 = float(np.max(bx_max))
    dom_z0 = float(np.min(bz_min))
    dom_z1 = float(np.max(bz_max))

    g0 = local_g[gf[:, 0]]
    g1 = local_g[gf[:, 1]]
    g2 = local_g[gf[:, 2]]
    ge1x = g1[:, 0] - g0[:, 0]
    ge1z = g1[:, 2] - g0[:, 2]
    ge2x = g2[:, 0] - g0[:, 0]
    ge2z = g2[:, 2] - g0[:, 2]
    g_det = ge1x * ge2z - ge1z * ge2x
    gx_min = np.minimum(np.minimum(g0[:, 0], g1[:, 0]), g2[:, 0])
    gx_max = np.maximum(np.maximum(g0[:, 0], g1[:, 0]), g2[:, 0])
    gz_min = np.minimum(np.minimum(g0[:, 2], g1[:, 2]), g2[:, 2])
    gz_max = np.maximum(np.maximum(g0[:, 2], g1[:, 2]), g2[:, 2])
    g_keep = (
        (np.abs(g_det) > 1e-14)
        & (gx_max >= dom_x0 - 1e-9)
        & (gx_min <= dom_x1 + 1e-9)
        & (gz_max >= dom_z0 - 1e-9)
        & (gz_min <= dom_z1 + 1e-9)
    )
    if not np.any(g_keep):
        return best_clr

    g0, g1, g2 = g0[g_keep], g1[g_keep], g2[g_keep]
    g_det = g_det[g_keep]
    # Orient every gingiva triangle CCW in (x, z) so left half-plane is interior.
    neg_g = g_det < 0.0
    if np.any(neg_g):
        g1_sw = g1.copy()
        g2_sw = g2.copy()
        g1_sw[neg_g] = g2[neg_g]
        g2_sw[neg_g] = g1[neg_g]
        g1, g2 = g1_sw, g2_sw
        g_det = np.abs(g_det)
    ge1x = g1[:, 0] - g0[:, 0]
    ge1z = g1[:, 2] - g0[:, 2]
    ge2x = g2[:, 0] - g0[:, 0]
    ge2z = g2[:, 2] - g0[:, 2]
    g_inv_det = 1.0 / g_det
    gx_min, gx_max = gx_min[g_keep], gx_max[g_keep]
    gz_min, gz_max = gz_min[g_keep], gz_max[g_keep]
    gy_max = np.maximum(np.maximum(g0[:, 1], g1[:, 1]), g2[:, 1])

    # Pre-clip each bridge downward triangle once to [eps_x, span_len - eps_x].
    nb = int(b0.shape[0])
    ng = int(g0.shape[0])
    b_polys: List[List[Tuple[float, float]]] = []
    for ib in range(nb):
        raw_p = [
            (float(b0[ib, 0]), float(b0[ib, 2])),
            (float(b1[ib, 0]), float(b1[ib, 2])),
            (float(b2[ib, 0]), float(b2[ib, 2])),
        ]
        b_polys.append(_v291_clip_poly_x_strip(raw_p, eps_x, span_len - eps_x))

    # 2-D spatial grid for fast candidate pair generation (clip before int64 cast!).
    grid_n = 32
    max_cell = float(grid_n - 1)
    inv_dx = float(grid_n) / max(dom_x1 - dom_x0, 1e-9)
    inv_dz = float(grid_n) / max(dom_z1 - dom_z0, 1e-9)
    eps_bb = 1e-9

    b_ix0 = np.clip(np.floor((bx_min - eps_bb - dom_x0) * inv_dx), 0.0, max_cell).astype(np.int64)
    b_ix1 = np.clip(np.floor((bx_max + eps_bb - dom_x0) * inv_dx), 0.0, max_cell).astype(np.int64)
    b_iz0 = np.clip(np.floor((bz_min - eps_bb - dom_z0) * inv_dz), 0.0, max_cell).astype(np.int64)
    b_iz1 = np.clip(np.floor((bz_max + eps_bb - dom_z0) * inv_dz), 0.0, max_cell).astype(np.int64)

    g_ix0 = np.clip(np.floor((gx_min - eps_bb - dom_x0) * inv_dx), 0.0, max_cell).astype(np.int64)
    g_ix1 = np.clip(np.floor((gx_max + eps_bb - dom_x0) * inv_dx), 0.0, max_cell).astype(np.int64)
    g_iz0 = np.clip(np.floor((gz_min - eps_bb - dom_z0) * inv_dz), 0.0, max_cell).astype(np.int64)
    g_iz1 = np.clip(np.floor((gz_max + eps_bb - dom_z0) * inv_dz), 0.0, max_cell).astype(np.int64)

    cells_b: Dict[int, List[int]] = {}
    for ib in range(nb):
        if not b_polys[ib]:
            continue
        for cx in range(int(b_ix0[ib]), int(b_ix1[ib]) + 1):
            base_c = cx * grid_n
            for cz in range(int(b_iz0[ib]), int(b_iz1[ib]) + 1):
                cells_b.setdefault(base_c + cz, []).append(ib)

    cells_g: Dict[int, List[int]] = {}
    for ig in range(ng):
        for cx in range(int(g_ix0[ig]), int(g_ix1[ig]) + 1):
            base_c = cx * grid_n
            for cz in range(int(g_iz0[ig]), int(g_iz1[ig]) + 1):
                cid = base_c + cz
                if cid in cells_b:
                    cells_g.setdefault(cid, []).append(ig)

    b0_x, b0_y, b0_z = b0[:, 0], b0[:, 1], b0[:, 2]
    bdy1, bdy2 = b1[:, 1] - b0_y, b2[:, 1] - b0_y
    g0_x, g0_y, g0_z = g0[:, 0], g0[:, 1], g0[:, 2]
    g1_x, g1_z = g1[:, 0], g1[:, 2]
    g2_x, g2_z = g2[:, 0], g2[:, 2]
    gdy1, gdy2 = g1[:, 1] - g0_y, g2[:, 1] - g0_y

    for cid, g_list in cells_g.items():
        cx = cid // grid_n
        cz = cid % grid_n
        b_list = cells_b[cid]
        for ib in b_list:
            b_poly = b_polys[ib]
            bix0_i, biz0_i = int(b_ix0[ib]), int(b_iz0[ib])
            bx0_i, bx1_i = float(bx_min[ib]), float(bx_max[ib])
            bz0_i, bz1_i = float(bz_min[ib]), float(bz_max[ib])
            bymin_i = float(by_min[ib])
            b0x_i, b0y_i, b0z_i = float(b0_x[ib]), float(b0_y[ib]), float(b0_z[ib])
            be1x_i, be1z_i = float(be1x[ib]), float(be1z[ib])
            be2x_i, be2z_i = float(be2x[ib]), float(be2z[ib])
            binv_i = float(b_inv_det[ib])
            bdy1_i, bdy2_i = float(bdy1[ib]), float(bdy2[ib])
            for ig in g_list:
                # Canonical pair cell check: visit every overlapping (ib, ig) pair exactly once.
                if max(bix0_i, int(g_ix0[ig])) != cx or max(biz0_i, int(g_iz0[ig])) != cz:
                    continue
                if bymin_i - float(gy_max[ig]) >= best_clr - 1e-12:
                    continue
                if (
                    bx1_i < float(gx_min[ig]) - 1e-11
                    or float(gx_max[ig]) < bx0_i - 1e-11
                    or bz1_i < float(gz_min[ig]) - 1e-11
                    or float(gz_max[ig]) < bz0_i - 1e-11
                ):
                    continue
                g0x_i, g0z_i = float(g0_x[ig]), float(g0_z[ig])
                g1x_i, g1z_i = float(g1_x[ig]), float(g1_z[ig])
                g2x_i, g2z_i = float(g2_x[ig]), float(g2_z[ig])
                poly = _v291_clip_poly_2d_halfplane(b_poly, g0x_i, g0z_i, g1x_i, g1z_i)
                if not poly:
                    continue
                poly = _v291_clip_poly_2d_halfplane(poly, g1x_i, g1z_i, g2x_i, g2z_i)
                if not poly:
                    continue
                poly = _v291_clip_poly_2d_halfplane(poly, g2x_i, g2z_i, g0x_i, g0z_i)
                if not poly:
                    continue
                g0y_i = float(g0_y[ig])
                ge1x_i, ge1z_i = float(ge1x[ig]), float(ge1z[ig])
                ge2x_i, ge2z_i = float(ge2x[ig]), float(ge2z[ig])
                ginv_i = float(g_inv_det[ig])
                gdy1_i, gdy2_i = float(gdy1[ig]), float(gdy2[ig])
                for px, pz in poly:
                    dbx = px - b0x_i
                    dbz = pz - b0z_i
                    wb1 = (dbx * be2z_i - dbz * be2x_i) * binv_i
                    wb2 = (be1x_i * dbz - be1z_i * dbx) * binv_i
                    yb = b0y_i + wb1 * bdy1_i + wb2 * bdy2_i

                    dgx = px - g0x_i
                    dgz = pz - g0z_i
                    wg1 = (dgx * ge2z_i - dgz * ge2x_i) * ginv_i
                    wg2 = (ge1x_i * dgz - ge1z_i * dgx) * ginv_i
                    yg = g0y_i + wg1 * gdy1_i + wg2 * gdy2_i

                    clr = yb - yg
                    if not math.isfinite(clr):
                        raise BridgeError("Non-finite triangle-pair overlap clearance")
                    if clr < best_clr:
                        best_clr = clr
    return best_clr


def _v291_basal_profile_samples(slice_info: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """Return sorted (u, v_low(u)) along the gingival-most lower profile of the active outer loop."""
    u_p = slice_info["outer_u_p"]
    v_p = slice_info["outer_v_p"]
    u_q = slice_info["outer_u_q"]
    v_q = slice_info["outer_v_q"]
    u_min = float(np.min(u_p))
    u_max = float(np.max(u_p))
    grid_u = np.linspace(u_min, u_max, _V291_BASAL_GRID_SAMPLES + 2)
    cand_u = np.concatenate([grid_u, u_p])
    cand_u.sort()
    # Deduplicate close u values deterministically
    unique_u: List[float] = [float(cand_u[0])]
    for val in cand_u[1:]:
        fv = float(val)
        if fv - unique_u[-1] > 1e-9:
            unique_u.append(fv)
    u_samples = np.asarray(unique_u, dtype=np.float64)

    seg_u_lo = np.minimum(u_p, u_q)
    seg_u_hi = np.maximum(u_p, u_q)
    seg_du = u_q - u_p
    seg_v_min = np.minimum(v_p, v_q)

    v_low = np.empty_like(u_samples)
    tol = 1e-10 * max(1.0, u_max - u_min)
    for k, u_val in enumerate(u_samples):
        hit = (seg_u_lo - tol <= u_val) & (u_val <= seg_u_hi + tol)
        if not np.any(hit):
            # Fallback to nearest vertex u (only possible under extreme FP noise)
            near = int(np.argmin(np.abs(u_p - u_val)))
            v_low[k] = float(v_p[near])
            continue
        du_h = seg_du[hit]
        vp_h = v_p[hit]
        vq_h = v_q[hit]
        up_h = u_p[hit]
        non_vert = np.abs(du_h) > 1e-12
        vals = np.where(
            non_vert,
            vp_h + np.clip((u_val - up_h) / np.where(non_vert, du_h, 1.0), 0.0, 1.0) * (vq_h - vp_h),
            seg_v_min[hit],
        )
        v_low[k] = float(np.min(vals))
    return u_samples, v_low


def _v291_basal_lower_hull_concavity(
    u_samples: np.ndarray,
    v_low: np.ndarray,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Exact perpendicular concavity & supporting chord height from 2D lower convex hull.

    Returns ``(max_concavity_mm, chord_v (K,), perp_concavity (K,))``.
    On any flat or convex basal contour (rectangular, circular, ovate, bullet), every sample
    lies on the lower convex hull so ``max_concavity_mm == 0.0``. On a horizontal OR tilted
    concave ridge-lap saddle, interior arch samples rise strictly above the supporting chord
    joining the buccal and lingual basal rim contacts.
    """
    n = int(len(u_samples))
    chord_v = v_low.copy()
    perp_conc = np.zeros(n, dtype=np.float64)
    if n < 3:
        return 0.0, chord_v, perp_conc

    # Monotone chain lower convex hull over sorted u_samples.
    hull: List[int] = []
    for idx in range(n):
        while len(hull) >= 2:
            i_a, i_b = hull[-2], hull[-1]
            cross = (
                (float(u_samples[i_b]) - float(u_samples[i_a])) * (float(v_low[idx]) - float(v_low[i_a]))
                - (float(v_low[i_b]) - float(v_low[i_a])) * (float(u_samples[idx]) - float(u_samples[i_a]))
            )
            if cross <= 1e-12:
                hull.pop()
            else:
                break
        hull.append(idx)

    max_conc = 0.0
    for seg_i in range(len(hull) - 1):
        i_l = hull[seg_i]
        i_r = hull[seg_i + 1]
        if i_r - i_l <= 1:
            continue
        ul, vl = float(u_samples[i_l]), float(v_low[i_l])
        ur, vr = float(u_samples[i_r]), float(v_low[i_r])
        du = ur - ul
        dv = vr - vl
        chord_len = math.hypot(du, dv)
        if not math.isfinite(chord_len) or chord_len <= 1e-12 or abs(du) <= 1e-12:
            continue
        for j in range(i_l + 1, i_r):
            uj = float(u_samples[j])
            vj = float(v_low[j])
            vc = vl + ((uj - ul) / du) * dv
            chord_v[j] = vc
            d_vert = vj - vc
            if d_vert > 0.0:
                d_perp = d_vert * (du / chord_len)
                if math.isfinite(d_perp):
                    perp_conc[j] = d_perp
                    if d_perp > max_conc:
                        max_conc = d_perp
    return float(max_conc), chord_v, perp_conc


def _v291_vertical_ray_mesh_y(
    query_xz: np.ndarray,
    mesh_local_v: np.ndarray,
    mesh_faces: np.ndarray,
    *,
    mode: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Grid-accelerated exact vertical line-triangle intersection along occlusal e_y.

    Evaluates ALL query_xz (K, 2) without truncation, returning (y_out (K,), hit_mask (K,))
    with mode='max' (top crest) or mode='min' (bottom basal).
    """
    n_q = int(query_xz.shape[0])
    y_out = np.full(n_q, -np.inf if mode == "max" else np.inf, dtype=np.float64)
    hit_mask = np.zeros(n_q, dtype=bool)
    if n_q == 0 or mesh_faces.shape[0] == 0:
        return y_out, hit_mask

    q_min = query_xz.min(axis=0)
    q_max = query_xz.max(axis=0)

    t0 = mesh_local_v[mesh_faces[:, 0]]
    t1 = mesh_local_v[mesh_faces[:, 1]]
    t2 = mesh_local_v[mesh_faces[:, 2]]

    tri_x_min = np.minimum(np.minimum(t0[:, 0], t1[:, 0]), t2[:, 0])
    tri_x_max = np.maximum(np.maximum(t0[:, 0], t1[:, 0]), t2[:, 0])
    tri_z_min = np.minimum(np.minimum(t0[:, 2], t1[:, 2]), t2[:, 2])
    tri_z_max = np.maximum(np.maximum(t0[:, 2], t1[:, 2]), t2[:, 2])

    eps_bb = 1e-9
    keep = (
        (tri_x_max >= q_min[0] - eps_bb)
        & (tri_x_min <= q_max[0] + eps_bb)
        & (tri_z_max >= q_min[1] - eps_bb)
        & (tri_z_min <= q_max[1] + eps_bb)
    )
    if not np.any(keep):
        return y_out, hit_mask

    t0 = t0[keep]
    t1 = t1[keep]
    t2 = t2[keep]
    tri_x_min = tri_x_min[keep]
    tri_x_max = tri_x_max[keep]
    tri_z_min = tri_z_min[keep]
    tri_z_max = tri_z_max[keep]

    e01_x = t1[:, 0] - t0[:, 0]
    e01_z = t1[:, 2] - t0[:, 2]
    e02_x = t2[:, 0] - t0[:, 0]
    e02_z = t2[:, 2] - t0[:, 2]
    det = e01_x * e02_z - e01_z * e02_x
    non_vert = np.abs(det) > 1e-14
    if not np.any(non_vert):
        return y_out, hit_mask

    t0 = t0[non_vert]
    t1 = t1[non_vert]
    t2 = t2[non_vert]
    tri_x_min = tri_x_min[non_vert]
    tri_x_max = tri_x_max[non_vert]
    tri_z_min = tri_z_min[non_vert]
    tri_z_max = tri_z_max[non_vert]
    e01_x = e01_x[non_vert]
    e01_z = e01_z[non_vert]
    e02_x = e02_x[non_vert]
    e02_z = e02_z[non_vert]
    inv_det = 1.0 / det[non_vert]
    y0 = t0[:, 1]
    dy1 = t1[:, 1] - y0
    dy2 = t2[:, 1] - y0
    t0_x = t0[:, 0]
    t0_z = t0[:, 2]

    n_tri = int(t0.shape[0])
    bary_tol = 1e-9

    def _eval_batch(q_idx_arr: np.ndarray, t_idx_arr: np.ndarray) -> None:
        if q_idx_arr.size == 0 or t_idx_arr.size == 0:
            return
        tx0 = t0_x[t_idx_arr]
        tz0 = t0_z[t_idx_arr]
        e1x = e01_x[t_idx_arr]
        e1z = e01_z[t_idx_arr]
        e2x = e02_x[t_idx_arr]
        e2z = e02_z[t_idx_arr]
        idv = inv_det[t_idx_arr]
        ty0 = y0[t_idx_arr]
        tdy1 = dy1[t_idx_arr]
        tdy2 = dy2[t_idx_arr]

        # Chunk queries to keep temporary arrays small and cache-friendly.
        chunk_q = max(1, min(1024, 262144 // max(1, t_idx_arr.size)))
        for s_q in range(0, q_idx_arr.size, chunk_q):
            sub_q = q_idx_arr[s_q:s_q + chunk_q]
            qx = query_xz[sub_q, 0][:, None]
            qz = query_xz[sub_q, 1][:, None]
            dx = qx - tx0[None, :]
            dz = qz - tz0[None, :]
            w1 = (dx * e2z[None, :] - dz * e2x[None, :]) * idv[None, :]
            w2 = (e1x[None, :] * dz - e1z[None, :] * dx) * idv[None, :]
            w0 = 1.0 - w1 - w2
            inside = (w0 >= -bary_tol) & (w1 >= -bary_tol) & (w2 >= -bary_tol)
            if not np.any(inside):
                continue
            row_has = np.any(inside, axis=1)
            hit_rows = np.flatnonzero(row_has)
            ins_sub = inside[hit_rows]
            w1_sub = w1[hit_rows]
            w2_sub = w2[hit_rows]
            y_mat = ty0[None, :] + w1_sub * tdy1[None, :] + w2_sub * tdy2[None, :]
            if not np.all(np.isfinite(y_mat[ins_sub])):
                raise BridgeError("Non-finite vertical ray intersection with surface")
            if mode == "max":
                y_masked = np.where(ins_sub, y_mat, -np.inf)
                best_y = np.max(y_masked, axis=1)
                target_idx = sub_q[hit_rows]
                y_out[target_idx] = np.maximum(y_out[target_idx], best_y)
                hit_mask[target_idx] = True
            else:
                y_masked = np.where(ins_sub, y_mat, np.inf)
                best_y = np.min(y_masked, axis=1)
                target_idx = sub_q[hit_rows]
                y_out[target_idx] = np.minimum(y_out[target_idx], best_y)
                hit_mask[target_idx] = True

    # Small triangle count: direct vectorized batching is fastest.
    if n_tri <= 64 or n_q <= 16:
        _eval_batch(np.arange(n_q, dtype=np.int64), np.arange(n_tri, dtype=np.int64))
        return y_out, hit_mask

    # 2D uniform spatial grid in (x, z) over the query bounding box.
    grid_n = 32
    span_x = float(q_max[0] - q_min[0])
    span_z = float(q_max[1] - q_min[1])
    inv_dx = float(grid_n) / max(span_x, 1e-9)
    inv_dz = float(grid_n) / max(span_z, 1e-9)

    max_cell = float(grid_n - 1)
    q_ix = np.clip(np.floor((query_xz[:, 0] - q_min[0]) * inv_dx), 0.0, max_cell).astype(np.int64)
    q_iz = np.clip(np.floor((query_xz[:, 1] - q_min[1]) * inv_dz), 0.0, max_cell).astype(np.int64)
    q_cell = q_ix * grid_n + q_iz

    order_q = np.argsort(q_cell, kind="mergesort")
    sorted_cells = q_cell[order_q]
    unique_cells, start_idx = np.unique(sorted_cells, return_index=True)
    end_idx = np.append(start_idx[1:], n_q)

    t_ix0 = np.clip(np.floor((tri_x_min - eps_bb - q_min[0]) * inv_dx), 0.0, max_cell).astype(np.int64)
    t_ix1 = np.clip(np.floor((tri_x_max + eps_bb - q_min[0]) * inv_dx), 0.0, max_cell).astype(np.int64)
    t_iz0 = np.clip(np.floor((tri_z_min - eps_bb - q_min[1]) * inv_dz), 0.0, max_cell).astype(np.int64)
    t_iz1 = np.clip(np.floor((tri_z_max + eps_bb - q_min[1]) * inv_dz), 0.0, max_cell).astype(np.int64)

    for c_idx, cell_id in enumerate(unique_cells.tolist()):
        cx = cell_id // grid_n
        cz = cell_id % grid_n
        t_mask = (t_ix0 <= cx) & (cx <= t_ix1) & (t_iz0 <= cz) & (cz <= t_iz1)
        if not np.any(t_mask):
            continue
        q_in_cell = order_q[int(start_idx[c_idx]):int(end_idx[c_idx])]
        _eval_batch(q_in_cell, np.flatnonzero(t_mask))

    return y_out, hit_mask


@dataclass(frozen=True)
class BridgeConnectorBiomechanics:
    """SE(3)-invariant bridge connector cross-section mechanics & pontic saddle QC (ESTIMATED)."""

    span_length_mm: float
    n_stations: int
    min_area_mm2: float
    min_second_moment_mm4: float
    min_section_modulus_mm3: float
    min_occluso_gingival_height_mm: float
    min_bucco_lingual_width_mm: float
    bottleneck_station_index: int
    bottleneck_station_fraction: float
    bottleneck_centroid_lps: Tuple[float, float, float]
    bottleneck_area_mm2: float
    bottleneck_second_moment_mm4: float
    bottleneck_section_modulus_mm3: float
    bottleneck_height_mm: float
    bottleneck_width_mm: float
    required_connector_area_mm2: float
    required_section_modulus_mm3: float
    required_occluso_gingival_height_mm: float
    connector_area_ok: bool
    section_modulus_ok: bool
    occluso_gingival_height_ok: bool
    connector_status: str
    pontic_gingiva_checked: bool
    pontic_min_basal_clearance_mm: Optional[float]
    pontic_max_compression_mm: Optional[float]
    max_pontic_compression_mm: Optional[float]
    pontic_basal_concavity_mm: float
    pontic_ridge_lap_overhang: bool
    pontic_status: str
    overall_status: str
    violations: Tuple[str, ...]
    bridge_id: Optional[str] = None
    frame: str = "CBCT_LPS"
    status: str = "ESTIMATED"
    review_status: str = "draft_ai"
    requires_doctor_confirmation: bool = True

    def __post_init__(self) -> None:
        BridgeConnectorBiomechanics.validate(self)

    def validate(self) -> None:
        if type(self) is not BridgeConnectorBiomechanics:
            raise BridgeError("Subclasses of BridgeConnectorBiomechanics are not allowed")
        for fname in (
            "span_length_mm",
            "min_area_mm2",
            "min_second_moment_mm4",
            "min_section_modulus_mm3",
            "min_occluso_gingival_height_mm",
            "min_bucco_lingual_width_mm",
            "bottleneck_area_mm2",
            "bottleneck_second_moment_mm4",
            "bottleneck_section_modulus_mm3",
            "bottleneck_height_mm",
            "bottleneck_width_mm",
            "required_connector_area_mm2",
            "required_section_modulus_mm3",
            "required_occluso_gingival_height_mm",
        ):
            val = object.__getattribute__(self, fname)
            if type(val) is not float or not math.isfinite(val) or val <= 0.0:
                raise BridgeError(f"{fname} must be a positive finite float")

        conc = object.__getattribute__(self, "pontic_basal_concavity_mm")
        if type(conc) is not float or not math.isfinite(conc) or conc < 0.0:
            raise BridgeError("pontic_basal_concavity_mm must be a non-negative finite float")

        n_st = object.__getattribute__(self, "n_stations")
        idx_bn = object.__getattribute__(self, "bottleneck_station_index")
        frac_bn = object.__getattribute__(self, "bottleneck_station_fraction")
        if type(n_st) is not int or not (1 <= n_st <= _V291_MAX_STATIONS):
            raise BridgeError("n_stations out of valid range")
        if type(idx_bn) is not int or not (0 <= idx_bn < n_st):
            raise BridgeError("bottleneck_station_index out of valid range")
        if type(frac_bn) is not float or not math.isfinite(frac_bn) or not (0.0 < frac_bn < 1.0):
            raise BridgeError("bottleneck_station_fraction must lie strictly in (0, 1)")
        if abs(frac_bn * float(n_st + 1) - float(idx_bn + 1)) > 1.0 + 1e-9:
            raise BridgeError("bottleneck_station_fraction inconsistent with station index")

        centroid = object.__getattribute__(self, "bottleneck_centroid_lps")
        if type(centroid) is not tuple or len(centroid) != 3:
            raise BridgeError("bottleneck_centroid_lps must be a 3-tuple of finite floats")
        for c_val in centroid:
            if type(c_val) is not float or not math.isfinite(c_val):
                raise BridgeError("bottleneck_centroid_lps entries must be finite floats")

        # Global minima cannot exceed bottleneck station values.
        min_area = object.__getattribute__(self, "min_area_mm2")
        min_i = object.__getattribute__(self, "min_second_moment_mm4")
        min_z = object.__getattribute__(self, "min_section_modulus_mm3")
        min_h = object.__getattribute__(self, "min_occluso_gingival_height_mm")
        min_w = object.__getattribute__(self, "min_bucco_lingual_width_mm")
        bn_area = object.__getattribute__(self, "bottleneck_area_mm2")
        bn_i = object.__getattribute__(self, "bottleneck_second_moment_mm4")
        bn_z = object.__getattribute__(self, "bottleneck_section_modulus_mm3")
        bn_h = object.__getattribute__(self, "bottleneck_height_mm")
        bn_w = object.__getattribute__(self, "bottleneck_width_mm")
        if (
            min_area > bn_area + 1e-12
            or min_i > bn_i + 1e-12
            or min_z > bn_z + 1e-12
            or min_h > bn_h + 1e-12
            or min_w > bn_w + 1e-12
        ):
            raise BridgeError("Global minima exceed bottleneck station values")
        if n_st == 1 and not (
            math.isclose(min_area, bn_area, rel_tol=1e-12, abs_tol=1e-12)
            and math.isclose(min_i, bn_i, rel_tol=1e-12, abs_tol=1e-12)
            and math.isclose(min_z, bn_z, rel_tol=1e-12, abs_tol=1e-12)
            and math.isclose(min_h, bn_h, rel_tol=1e-12, abs_tol=1e-12)
            and math.isclose(min_w, bn_w, rel_tol=1e-12, abs_tol=1e-12)
        ):
            raise BridgeError("Single-station minima must match bottleneck station")
        # Overflow-safe exact rational physical bounds:
        # 1) Cross-section area <= bounding box h * w
        # 2) Centroidal variance bound: I <= A * h^2 / 4 (Popoviciu)
        # 3) Containing rectangle centroidal upper bound: I <= w * h^3 / 12
        # 4) h/2 <= max(|y - y_c|) <= h  <=>  I <= Z * h <= 2 * I
        f_bn_a, f_bn_i, f_bn_z = Fraction(bn_area), Fraction(bn_i), Fraction(bn_z)
        f_bn_h, f_bn_w = Fraction(bn_h), Fraction(bn_w)
        tol_up = Fraction(1_000_000_001, 1_000_000_000)
        tol_abs = Fraction(1, 10**12)
        if f_bn_a > f_bn_h * f_bn_w * tol_up + tol_abs:
            raise BridgeError("Bottleneck cross-section area exceeds height * width bounding box")
        if f_bn_i > (f_bn_a * f_bn_h * f_bn_h / 4) * tol_up + tol_abs:
            raise BridgeError("Bottleneck second moment exceeds physical centroidal variance bound A*h^2/4")
        if f_bn_i > (f_bn_w * f_bn_h * f_bn_h * f_bn_h / 12) * tol_up + tol_abs:
            raise BridgeError("Bottleneck second moment exceeds containing-rectangle bound w*h^3/12")
        f_zh = f_bn_z * f_bn_h
        if (
            f_zh < f_bn_i * Fraction(999_999_999, 1_000_000_000) - tol_abs
            or f_zh > f_bn_i * Fraction(2_000_000_002, 1_000_000_000) + tol_abs
        ):
            raise BridgeError("Bottleneck section modulus violates physical bounds relative to I_occ and height")

        for bname in (
            "connector_area_ok",
            "section_modulus_ok",
            "occluso_gingival_height_ok",
            "pontic_gingiva_checked",
            "pontic_ridge_lap_overhang",
            "requires_doctor_confirmation",
        ):
            if type(object.__getattribute__(self, bname)) is not bool:
                raise BridgeError(f"{bname} must be an exact bool")

        req_a = object.__getattribute__(self, "required_connector_area_mm2")
        req_z = object.__getattribute__(self, "required_section_modulus_mm3")
        req_h = object.__getattribute__(self, "required_occluso_gingival_height_mm")
        # Exact identity: min_k min(A_k/A_req, Z_k/Z_req, h_k/h_req) == min(min_A/A_req, min_Z/Z_req, min_h/h_req).
        # Prevents forged structs with failing global minima and a passing bottleneck station.
        f_g_ratio = min(Fraction(min_area) / Fraction(req_a), Fraction(min_z) / Fraction(req_z), Fraction(min_h) / Fraction(req_h))
        f_bn_ratio = min(f_bn_a / Fraction(req_a), f_bn_z / Fraction(req_z), f_bn_h / Fraction(req_h))
        if f_bn_ratio > f_g_ratio * Fraction(1_000_000_000_010, 1_000_000_000_000) + Fraction(1, 10**12):
            raise BridgeError("Bottleneck normalized safety ratio inconsistent with global minima")
        if f_g_ratio < 1 and f_bn_ratio >= 1:
            raise BridgeError("Failing global minima cannot have a passing bottleneck station")

        exp_a_ok = min_area >= req_a
        exp_z_ok = min_z >= req_z
        exp_h_ok = min_h >= req_h
        if (
            object.__getattribute__(self, "connector_area_ok") is not exp_a_ok
            or object.__getattribute__(self, "section_modulus_ok") is not exp_z_ok
            or object.__getattribute__(self, "occluso_gingival_height_ok") is not exp_h_ok
        ):
            raise BridgeError("Connector pass/fail flags inconsistent with measured minima and thresholds")

        exp_conn_status = "PASS" if (exp_a_ok and exp_z_ok and exp_h_ok) else "FAIL"
        conn_status = object.__getattribute__(self, "connector_status")
        if type(conn_status) is not str or conn_status != exp_conn_status:
            raise BridgeError("connector_status inconsistent with connector checks")

        checked = object.__getattribute__(self, "pontic_gingiva_checked")
        p_clear = object.__getattribute__(self, "pontic_min_basal_clearance_mm")
        p_comp = object.__getattribute__(self, "pontic_max_compression_mm")
        p_limit = object.__getattribute__(self, "max_pontic_compression_mm")
        p_rl = object.__getattribute__(self, "pontic_ridge_lap_overhang")
        p_status = object.__getattribute__(self, "pontic_status")

        if p_rl and conc <= _V291_CONCAVITY_EPS_MM:
            raise BridgeError("pontic_ridge_lap_overhang cannot be True when pontic_basal_concavity_mm is zero")

        exp_violations: List[str] = []
        if not exp_a_ok:
            exp_violations.append("connector_area_below_min")
        if not exp_z_ok:
            exp_violations.append("section_modulus_below_min")
        if not exp_h_ok:
            exp_violations.append("occluso_gingival_height_below_min")

        if not checked:
            if p_clear is not None or p_comp is not None or p_limit is not None or p_rl is not False:
                raise BridgeError("Pontic gingiva fields must be None/False when pontic_gingiva_checked is False")
            exp_p_status = "NOT_EVALUATED"
        else:
            if (
                type(p_clear) is not float
                or not math.isfinite(p_clear)
                or type(p_comp) is not float
                or not math.isfinite(p_comp)
                or p_comp < 0.0
                or type(p_limit) is not float
                or not math.isfinite(p_limit)
                or p_limit < 0.0
            ):
                raise BridgeError("Invalid pontic gingiva clearance/compression values")
            if not math.isclose(p_comp, max(0.0, -p_clear), rel_tol=1e-12, abs_tol=1e-12):
                raise BridgeError("pontic_max_compression_mm inconsistent with pontic_min_basal_clearance_mm")
            if p_comp > p_limit:
                exp_violations.append("pontic_compression_exceeds_limit")
            if p_rl:
                exp_violations.append("pontic_ridge_lap_overhang")
            exp_p_status = "PASS" if (p_comp <= p_limit and not p_rl) else "FAIL"

        if type(p_status) is not str or p_status != exp_p_status:
            raise BridgeError("pontic_status inconsistent with pontic checks")

        exp_overall = "PASS" if (exp_conn_status == "PASS" and exp_p_status in ("PASS", "NOT_EVALUATED")) else "FAIL"
        overall = object.__getattribute__(self, "overall_status")
        if type(overall) is not str or overall != exp_overall:
            raise BridgeError("overall_status inconsistent with child statuses")

        violations = object.__getattribute__(self, "violations")
        if type(violations) is not tuple or any(type(v) is not str for v in violations):
            raise BridgeError("violations must be a tuple of plain str")
        if violations != tuple(exp_violations):
            raise BridgeError("violations tuple inconsistent with failed checks")

        bid = object.__getattribute__(self, "bridge_id")
        if bid is not None:
            _v291_validate_clean_id(bid, "bridge_id")

        if (
            type(object.__getattribute__(self, "frame")) is not str
            or object.__getattribute__(self, "frame") != "CBCT_LPS"
            or type(object.__getattribute__(self, "status")) is not str
            or object.__getattribute__(self, "status") != "ESTIMATED"
            or type(object.__getattribute__(self, "review_status")) is not str
            or object.__getattribute__(self, "review_status") != "draft_ai"
            or object.__getattribute__(self, "requires_doctor_confirmation") is not True
        ):
            raise BridgeError("Invalid clinical metadata on BridgeConnectorBiomechanics")


def evaluate_bridge_connector_and_pontic_qc(
    bridge_vertices_lps: Any,
    bridge_faces: Any,
    *,
    span_start_lps: Any,
    span_end_lps: Any,
    occlusal_axis_lps: Any,
    min_connector_area_mm2: float,
    min_section_modulus_mm3: float,
    min_occluso_gingival_height_mm: float,
    gingiva_vertices_lps: Any = None,
    gingiva_faces: Any = None,
    max_pontic_compression_mm: Optional[float] = None,
    n_stations: int = 21,
    bridge_id: Optional[str] = None,
) -> BridgeConnectorBiomechanics:
    """Deterministic SE(3)-1000mm invariant bridge connector mechanics & pontic saddle QC.

    Slices the closed bridge mesh at ``n_stations`` strictly interior planes orthogonal to the
    span axis ``span_start_lps -> span_end_lps`` and computes exact Green's-theorem cross-section
    area ``A``, centroid, occlusal second moment of area ``I_occ = integral((y - y_c)^2 dA)``,
    elastic bending section modulus ``Z_occ = I_occ / max(|y - y_c|)``, occluso-gingival height
    ``h_mm``, and bucco-lingual width ``w_mm``. All clinical limits must be provided explicitly.
    """
    req_area = _v291_strict_real(min_connector_area_mm2, "min_connector_area_mm2")
    req_modulus = _v291_strict_real(min_section_modulus_mm3, "min_section_modulus_mm3")
    req_height = _v291_strict_real(min_occluso_gingival_height_mm, "min_occluso_gingival_height_mm")
    n_st = _v291_strict_int(n_stations, "n_stations", min_value=1, max_value=_V291_MAX_STATIONS)
    clean_bid = _v291_validate_clean_id(bridge_id, "bridge_id") if bridge_id is not None else None

    gingiva_args = (gingiva_vertices_lps, gingiva_faces, max_pontic_compression_mm)
    n_gingiva_present = sum(1 for item in gingiva_args if item is not None)
    if n_gingiva_present not in (0, 3):
        raise BridgeError(
            "gingiva_vertices_lps, gingiva_faces, and max_pontic_compression_mm must either all be provided or all be None"
        )
    max_comp_limit: Optional[float] = None
    if n_gingiva_present == 3:
        max_comp_limit = _v291_strict_real(
            max_pontic_compression_mm, "max_pontic_compression_mm", allow_zero=True, allow_negative=False
        )

    span_start = _v291_validate_vec3(span_start_lps, "span_start_lps")
    span_end = _v291_validate_vec3(span_end_lps, "span_end_lps")
    occ_raw = _v291_validate_vec3(occlusal_axis_lps, "occlusal_axis_lps")

    # Construct local orthonormal frame in extended precision (Decimal 50) to minimize
    # internal basis-orthonormalization drift under SE(3) >= 1000 mm rigid transforms.
    with localcontext() as ctx:
        ctx.prec = 50
        d_s0 = [Decimal(float(x)) for x in span_start]
        d_s1 = [Decimal(float(x)) for x in span_end]
        d_occ = [Decimal(float(x)) for x in occ_raw]
        d_sv = [d_s1[k] - d_s0[k] for k in range(3)]
        d_sl_sq = sum(c * c for c in d_sv)
        if d_sl_sq <= Decimal(0):
            raise BridgeError("span_start_lps and span_end_lps must be distinct bounded finite points")
        d_sl = d_sl_sq.sqrt()
        span_len = float(d_sl)
        if not math.isfinite(span_len) or span_len <= 1e-6 or span_len > _V291_MAX_GEOM_MAG_MM:
            raise BridgeError("span_start_lps and span_end_lps must be distinct bounded finite points")
        d_ex = [c / d_sl for c in d_sv]

        d_on_sq = sum(c * c for c in d_occ)
        if d_on_sq <= Decimal(0):
            raise BridgeError("occlusal_axis_lps must be a non-zero bounded finite vector")
        d_on = d_on_sq.sqrt()
        occ_norm = float(d_on)
        if not math.isfinite(occ_norm) or occ_norm <= 1e-9 or occ_norm > _V291_MAX_GEOM_MAG_MM:
            raise BridgeError("occlusal_axis_lps must be a non-zero bounded finite vector")
        d_ou = [c / d_on for c in d_occ]
        d_dot = sum(d_ou[k] * d_ex[k] for k in range(3))
        d_proj = [d_ou[k] - d_dot * d_ex[k] for k in range(3)]
        d_sin = sum(c * c for c in d_proj).sqrt()
        sin_ang = float(d_sin)
        if not math.isfinite(sin_ang) or sin_ang < 1e-3:
            raise BridgeError("occlusal_axis_lps is collinear with the bridge span axis")
        d_ey = [c / d_sin for c in d_proj]
        d_ez_raw = [
            d_ex[1] * d_ey[2] - d_ex[2] * d_ey[1],
            d_ex[2] * d_ey[0] - d_ex[0] * d_ey[2],
            d_ex[0] * d_ey[1] - d_ex[1] * d_ey[0],
        ]
        d_ezn = sum(c * c for c in d_ez_raw).sqrt()
        if float(d_ezn) <= 1e-9:
            raise BridgeError("Degenerate bridge coordinate frame")
        d_ez = [c / d_ezn for c in d_ez_raw]
        e_x = np.array([float(c) for c in d_ex], dtype=np.float64)
        e_y = np.array([float(c) for c in d_ey], dtype=np.float64)
        e_z = np.array([float(c) for c in d_ez], dtype=np.float64)

    basis = np.column_stack((e_x, e_y, e_z))
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = basis
    pose[:3, 3] = span_start
    frames.assert_rigid(pose)

    bv, bf = _v291_validate_mesh_arrays(
        bridge_vertices_lps, bridge_faces, "bridge", min_verts=4, min_faces=4, require_closed_outward=True
    )
    # Subtract origin BEFORE rotating for exact SE(3) invariance at >=1000 mm translations.
    with np.errstate(over="ignore", invalid="ignore"):
        rel_b = bv - span_start[None, :]
        local_b = rel_b @ basis
    if not np.all(np.isfinite(local_b)) or float(np.max(np.abs(local_b))) > _V291_MAX_GEOM_MAG_MM:
        raise BridgeError("Bridge coordinates overflow local rigid frame")

    # P1-03: Validate every connected shell and track the single connected load path spanning [0, span_len].
    bf_conn = _v291_connected_bridge_component(bv, local_b, bf, span_len)

    # Precompute exact blocked-max sorted x-interval index once for all ~2,300 plane slices.
    _bx_tri = local_b[bf_conn, 0]
    bridge_x_index = _v291_build_x_interval_index(_bx_tri.min(axis=1), _bx_tri.max(axis=1))

    stations = np.linspace(0.0, span_len, n_st + 2, dtype=np.float64)[1:-1]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        nominal_slices: List[Dict[str, Any]] = [
            _v291_slice_bridge_plane(
                local_b, bf_conn, float(x_s), x_index=bridge_x_index, _in_errstate=True
            )
            for x_s in stations
        ]

    # P1-02 + AUDIT-V2103 P1-1/P1-2:
    # 1) Exact O(E log E) active-edge Y/Z envelope sweep across ALL unique interior vertex planes
    #    (never blindly index-subsampling away sharp necks on dense meshes!).
    # 2) Exact O(K log K) y-envelope crossing planes y_i(x)=y_j(x) on every non-prismatic
    #    unchanged-topology interval (catching piecewise-linear convex h(x) kinks to 1e-15!)
    #    + exact quadratic A(t) minimizer + 1-D golden-section refinement for h(x) & Z(x).
    eps_x = 1e-6 * span_len
    conn_verts = np.unique(bf_conn.ravel())
    vx_in = np.sort(local_b[conn_verts, 0])
    vx_in = vx_in[(vx_in > eps_x) & (vx_in < span_len - eps_x)]
    all_uniq_vx: List[float] = []
    all_cluster_hi: List[float] = []
    for xv in vx_in.tolist():
        if not all_uniq_vx or xv - all_uniq_vx[-1] > 1e-9 * span_len:
            all_uniq_vx.append(float(xv))
            all_cluster_hi.append(float(xv))
        else:
            all_cluster_hi[-1] = float(xv)

    edge_data = _v291_extract_x_edges(local_b, bf_conn, span_len)
    edge_x_index = _v291_build_x_interval_index(edge_data[0], edge_data[1])
    uniq_vx, vx_budget_exceeded = _v291_select_critical_vertex_planes(
        all_uniq_vx, all_cluster_hi, local_b, bf_conn, span_len, req_area, req_modulus, req_height,
    )

    breakpoints = [0.0, *uniq_vx, span_len]
    extra_slices: List[Dict[str, Any]] = []
    cache_xs: List[float] = sorted(float(s["station_x"]) for s in nominal_slices)
    cache_map: Dict[float, Dict[str, Any]] = {float(s["station_x"]): s for s in nominal_slices}

    def _slice_cached(x_val: float) -> Dict[str, Any]:
        tol_c = 1e-11 * span_len
        pos = _bisect_left(cache_xs, x_val)
        if pos < len(cache_xs) and abs(cache_xs[pos] - x_val) <= tol_c:
            return cache_map[cache_xs[pos]]
        if pos > 0 and abs(cache_xs[pos - 1] - x_val) <= tol_c:
            return cache_map[cache_xs[pos - 1]]
        sl = _v291_slice_bridge_plane(
            local_b, bf_conn, x_val, x_index=bridge_x_index, _in_errstate=True
        )
        cache_xs.insert(pos, x_val)
        cache_map[x_val] = sl
        extra_slices.append(sl)
        return sl

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for idx_v, x_v in enumerate(uniq_vx):
            prev_x = breakpoints[idx_v]
            next_x = breakpoints[idx_v + 2]
            d_l = min(1e-7 * span_len, 0.01 * (x_v - prev_x))
            d_r = min(1e-7 * span_len, 0.01 * (next_x - x_v))
            _slice_cached(x_v)
            if d_l > 1e-12 * span_len:
                _slice_cached(x_v - d_l)
            if d_r > 1e-12 * span_len:
                _slice_cached(x_v + d_r)

        non_prismatic_intervals: List[Tuple[float, float, float, List[float]]] = []
        for i_bp in range(len(breakpoints) - 1):
            xa = breakpoints[i_bp]
            xb = breakpoints[i_bp + 1]
            dx_int = xb - xa
            if dx_int <= 2e-9 * span_len:
                continue
            delta_ep = min(1e-7 * span_len, 0.01 * dx_int)
            x_l = xa + delta_ep
            x_r = xb - delta_ep
            x_m = 0.5 * (xa + xb)
            s_m = _slice_cached(x_m)
            s_l = _slice_cached(x_l)
            s_r = _slice_cached(x_r)

            # Exact quadratic minimizer for A(t) on linear-vertex interval.
            a_l, a_m, a_r = s_l["area_mm2"], s_m["area_mm2"], s_r["area_mm2"]
            a2 = 2.0 * (a_l + a_r - 2.0 * a_m)
            if a2 > 1e-12 * max(1.0, a_l, a_r):
                t_star = (3.0 * a_l + a_r - 4.0 * a_m) / (2.0 * a2)
                if 0.01 < t_star < 0.99:
                    _slice_cached(x_l + t_star * (x_r - x_l))

            is_prismatic = (
                max(abs(a_l - a_m), abs(a_r - a_m), abs(a_l - a_r)) <= 1e-9 * max(1.0, a_m)
                and max(abs(s_l["height_mm"] - s_m["height_mm"]), abs(s_r["height_mm"] - s_m["height_mm"]), abs(s_l["height_mm"] - s_r["height_mm"])) <= 1e-9 * max(1.0, s_m["height_mm"])
                and max(abs(s_l["section_modulus_mm3"] - s_m["section_modulus_mm3"]), abs(s_r["section_modulus_mm3"] - s_m["section_modulus_mm3"]), abs(s_l["section_modulus_mm3"] - s_r["section_modulus_mm3"])) <= 1e-9 * max(1.0, s_m["section_modulus_mm3"])
            )
            if not is_prismatic:
                # P1-2: Exact O(K log K) y-envelope crossing planes y_i(x)=y_j(x) on (xa, xb).
                y_kinks = _v291_interval_y_kinks(
                    edge_data, xa, xb, span_len, max_kinks=32, edge_x_index=edge_x_index
                )
                for xk_i in y_kinks:
                    _slice_cached(xk_i)
                prio = min(
                    min(s_l["area_mm2"], s_m["area_mm2"], s_r["area_mm2"]) / req_area,
                    min(s_l["section_modulus_mm3"], s_m["section_modulus_mm3"], s_r["section_modulus_mm3"]) / req_modulus,
                    min(s_l["height_mm"], s_m["height_mm"], s_r["height_mm"]) / req_height,
                )
                non_prismatic_intervals.append((prio, x_l, x_r, y_kinks))

        # 1-D Golden-section refinement for Z(x) (and h(x) on subsampled dense meshes) across
        # prioritized non-prismatic sub-brackets (on exact single-topology intervals, h(x) is
        # strictly linear between consecutive y_kinks so its global minimum is already exact!).
        if non_prismatic_intervals:
            vx_was_subsampled = len(uniq_vx) < len(all_uniq_vx)
            refine_metrics = ("height_mm", "section_modulus_mm3") if vx_was_subsampled else ("section_modulus_mm3",)
            sub_brackets: List[Tuple[float, float, float, str]] = []
            for _prio, xl_i, xr_i, y_kinks in non_prismatic_intervals:
                sub_pts = [xl_i, *y_kinks, xr_i]
                for j_s in range(len(sub_pts) - 1):
                    a_s = sub_pts[j_s]
                    b_s = sub_pts[j_s + 1]
                    if b_s - a_s <= 1e-6 * span_len:
                        continue
                    sa_s = _slice_cached(a_s)
                    sb_s = _slice_cached(b_s)
                    for m_key in refine_metrics:
                        denom_m = req_height if m_key == "height_mm" else req_modulus
                        p_sub = min(sa_s[m_key], sb_s[m_key]) / denom_m
                        sub_brackets.append((p_sub, a_s, b_s, m_key))
            sub_brackets.sort(key=lambda item: item[0])
            inv_phi = 0.5 * (math.sqrt(5.0) - 1.0)
            inv_phi2 = 1.0 - inv_phi
            refine_budget = 256
            refine_used = 0
            for _p_sub, a_g, b_g, metric_key in sub_brackets:
                if refine_used >= refine_budget:
                    break
                c_g = a_g + inv_phi2 * (b_g - a_g)
                d_g = a_g + inv_phi * (b_g - a_g)
                fc = _slice_cached(c_g)[metric_key]
                fd = _slice_cached(d_g)[metric_key]
                refine_used += 2
                for _it in range(20):
                    if b_g - a_g <= 1e-6 * span_len or refine_used >= refine_budget:
                        break
                    if fc <= fd:
                        b_g = d_g
                        d_g = c_g
                        fd = fc
                        c_g = a_g + inv_phi2 * (b_g - a_g)
                        fc = _slice_cached(c_g)[metric_key]
                    else:
                        a_g = c_g
                        c_g = d_g
                        fc = fd
                        d_g = a_g + inv_phi * (b_g - a_g)
                        fd = _slice_cached(d_g)[metric_key]
                    refine_used += 1

    all_slices = nominal_slices + extra_slices

    raw_min_h = min(s["height_mm"] for s in all_slices)
    raw_min_w = min(s["width_mm"] for s in all_slices)

    # P2-08 / P2-30: Directional axis-projected float64 ULP roundoff policy so translating along
    # an unrelated/orthogonal coordinate (e.g. x=+1000 for e_y height) cannot relax sub-limit thresholds.
    world_mag = np.maximum(
        np.max(np.abs(bv), axis=0),
        np.maximum(np.abs(span_start), np.abs(span_end)),
    )
    coord_scale = max(1.0, float(np.max(world_mag)))
    scale_y = max(1.0, float(np.dot(world_mag, np.abs(e_y))))
    scale_z = max(1.0, float(np.dot(world_mag, np.abs(e_z))))
    scale_yz = max(scale_y, scale_z)
    eps_f64 = sys.float_info.epsilon
    eps_h = 2.5 * eps_f64 * scale_y
    eps_a = 0.75 * eps_f64 * (scale_y * max(1.0, raw_min_w) + scale_z * max(1.0, raw_min_h))
    eps_z = (
        0.75
        * eps_f64
        * (2.0 * scale_y * max(1.0, raw_min_w * raw_min_h) + scale_z * max(1.0, raw_min_h * raw_min_h))
        / 6.0
    )

    def _snap_slice_metrics(sl: Dict[str, Any]) -> Tuple[float, float, float, float, float]:
        a_v = float(sl["area_mm2"])
        i_v = float(sl["second_moment_mm4"])
        z_v = float(sl["section_modulus_mm3"])
        h_v = float(sl["height_mm"])
        w_v = float(sl["width_mm"])
        if 0.0 < req_area - a_v <= eps_a:
            a_v = req_area
        if 0.0 < req_modulus - z_v <= eps_z:
            z_v = req_modulus
        if 0.0 < req_height - h_v <= eps_h:
            h_v = req_height
        return a_v, i_v, z_v, h_v, w_v

    snapped_metrics = [_snap_slice_metrics(s) for s in all_slices]
    min_area = min(m[0] for m in snapped_metrics)
    min_i = min(m[1] for m in snapped_metrics)
    min_z = min(m[2] for m in snapped_metrics)
    min_h = min(m[3] for m in snapped_metrics)
    min_w = min(m[4] for m in snapped_metrics)

    # Identify bottleneck slice with scale-aware tie-break (preferring nominal stations on ties
    # so uniform prisms and nominal-station bottlenecks remain deterministic under SE(3) 1000 mm).
    tie_rel = max(1e-12, 32.0 * eps_f64 * coord_scale / max(1.0, span_len))
    ratios = [
        min(m[0] / req_area, m[2] / req_modulus, m[3] / req_height)
        for m in snapped_metrics
    ]
    min_ratio = min(ratios)
    tied_ratio = [i for i, r in enumerate(ratios) if r <= min_ratio * (1.0 + tie_rel) + 1e-15]
    # Never let a passing station tie a failing one.
    if min_ratio < 1.0:
        failing_tied = [i for i in tied_ratio if ratios[i] < 1.0]
        if failing_tied:
            tied_ratio = failing_tied
    min_a_tied = min(snapped_metrics[i][0] for i in tied_ratio)
    tied_area = [i for i in tied_ratio if snapped_metrics[i][0] <= min_a_tied * (1.0 + tie_rel) + 1e-15]
    min_z_tied = min(snapped_metrics[i][2] for i in tied_area)
    tied_z = [i for i in tied_area if snapped_metrics[i][2] <= min_z_tied * (1.0 + tie_rel) + 1e-15]
    bn_sel = tied_z[0]
    bn = all_slices[bn_sel]
    bn_area_v, bn_i_v, bn_z_v, bn_h_v, bn_w_v = snapped_metrics[bn_sel]
    if bn_sel < n_st:
        bn_idx = bn_sel
        bn_frac = float(bn_idx + 1) / float(n_st + 1)
    else:
        bn_frac = float(bn["station_x"]) / float(span_len)
        bn_frac = min(1.0 - 1e-12, max(1e-12, bn_frac))
        bn_idx = min(n_st - 1, max(0, int(round(bn_frac * float(n_st + 1) - 1.0))))
    bn_local = np.array([bn["station_x"], bn["centroid_y"], bn["centroid_z"]], dtype=np.float64)
    bn_lps_arr = span_start + basis @ bn_local
    if not np.all(np.isfinite(bn_lps_arr)):
        raise BridgeError("Non-finite bottleneck centroid in LPS frame")
    bn_centroid_lps = (float(bn_lps_arr[0]), float(bn_lps_arr[1]), float(bn_lps_arr[2]))

    # Exact lower-convex-hull chord concavity along bucco-lingual axis across stations
    # (detects both horizontal AND tilted concave ridge-lap saddles on sloped ridges).
    station_basal: List[Tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    max_concavity = 0.0
    for s in nominal_slices:
        u_samp, v_low = _v291_basal_profile_samples(s)
        st_conc, chord_v, perp_conc = _v291_basal_lower_hull_concavity(u_samp, v_low)
        station_basal.append((s["station_x"], u_samp, v_low, chord_v, perp_conc))
        if math.isfinite(st_conc) and st_conc > max_concavity:
            max_concavity = st_conc

    pontic_checked = n_gingiva_present == 3
    pontic_min_clearance: Optional[float] = None
    pontic_max_comp: Optional[float] = None
    ridge_lap_overhang = False

    if pontic_checked:
        assert max_comp_limit is not None
        gv, gf = _v291_validate_mesh_arrays(
            gingiva_vertices_lps, gingiva_faces, "gingiva", min_verts=3, min_faces=1, require_closed_outward=False
        )
        with np.errstate(over="ignore", invalid="ignore"):
            local_g = (gv - span_start[None, :]) @ basis
        if not np.all(np.isfinite(local_g)) or float(np.max(np.abs(local_g))) > _V291_MAX_GEOM_MAG_MM:
            raise BridgeError("Gingiva coordinates overflow local rigid frame")

        # Direction 1a: station basal samples -> gingiva top surface along e_y
        q1_list: List[np.ndarray] = []
        v1_list: List[np.ndarray] = []
        station_offsets: List[Tuple[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        cursor = 0
        for x_s, u_samp, v_low, chord_v, perp_conc in station_basal:
            k = len(u_samp)
            q_xz = np.column_stack((np.full(k, x_s, dtype=np.float64), u_samp))
            q1_list.append(q_xz)
            v1_list.append(v_low)
            station_offsets.append((cursor, cursor + k, u_samp, v_low, chord_v, perp_conc))
            cursor += k

        q1_all = np.vstack(q1_list)
        v1_all = np.concatenate(v1_list)
        g_top_y, g_hit = _v291_vertical_ray_mesh_y(q1_all, local_g, gf, mode="max")

        clearances: List[float] = []
        if np.any(g_hit):
            clr1 = v1_all[g_hit] - g_top_y[g_hit]
            if not np.all(np.isfinite(clr1)):
                raise BridgeError("Non-finite pontic basal clearance")
            clearances.append(float(np.min(clr1)))

        # Direction 1b (P1-3): ALL active bridge vertices & downward-facing face centroids strictly
        # inside (eps_x, span_len - eps_x) -> gingiva top surface along -e_y.
        b_v_in_span = np.zeros(local_b.shape[0], dtype=bool)
        b_v_in_span[conn_verts] = (local_b[conn_verts, 0] > eps_x) & (local_b[conn_verts, 0] < span_len - eps_x)
        b_fn = np.cross(local_b[bf_conn[:, 1]] - local_b[bf_conn[:, 0]], local_b[bf_conn[:, 2]] - local_b[bf_conn[:, 0]])
        b_down_faces = b_fn[:, 1] < -1e-12
        b_cand_parts: List[np.ndarray] = []
        if np.any(b_v_in_span):
            b_cand_parts.append(local_b[b_v_in_span])
        if np.any(b_down_faces):
            df_idx = np.flatnonzero(b_down_faces)
            b_down_c = (local_b[bf_conn[df_idx, 0]] + local_b[bf_conn[df_idx, 1]] + local_b[bf_conn[df_idx, 2]]) / 3.0
            c_in_span = (b_down_c[:, 0] > eps_x) & (b_down_c[:, 0] < span_len - eps_x)
            if np.any(c_in_span):
                b_cand_parts.append(b_down_c[c_in_span])
        if b_cand_parts:
            b_pts_span = np.vstack(b_cand_parts)
            g_top_bv, g_hit_bv = _v291_vertical_ray_mesh_y(b_pts_span[:, [0, 2]], local_g, gf, mode="max")
            if np.any(g_hit_bv):
                clr1b = b_pts_span[g_hit_bv, 1] - g_top_bv[g_hit_bv]
                if not np.all(np.isfinite(clr1b)):
                    raise BridgeError("Non-finite bridge-vertex to gingiva clearance")
                clearances.append(float(np.min(clr1b)))

        # Check geometric ridge-lap overhang (P2-3): concave basal arch (horizontal OR tilted)
        # whose supporting buccal-lingual rim chord drops below the underlying gingival surface.
        for start_i, end_i, u_samp, _v_low, chord_v, perp_conc in station_offsets:
            if len(u_samp) < 3:
                continue
            sub_y = g_top_y[start_i:end_i]
            sub_hit = g_hit[start_i:end_i]
            for j in range(1, len(u_samp) - 1):
                if not bool(sub_hit[j]):
                    continue
                if float(perp_conc[j]) > _V291_CONCAVITY_EPS_MM and float(chord_v[j]) < float(sub_y[j]) - _V291_CONCAVITY_EPS_MM:
                    ridge_lap_overhang = True
                    break
            if ridge_lap_overhang:
                break

        # Direction 2: ALL gingiva vertices & centroids inside bridge (x, z) footprint -> bridge basal surface.
        b_z_min = float(np.min(local_b[conn_verts, 2]))
        b_z_max = float(np.max(local_b[conn_verts, 2]))
        g_centroids = (local_g[gf[:, 0]] + local_g[gf[:, 1]] + local_g[gf[:, 2]]) / 3.0
        g_pts = np.vstack((local_g, g_centroids))
        in_fp = (
            (g_pts[:, 0] > eps_x)
            & (g_pts[:, 0] < span_len - eps_x)
            & (g_pts[:, 2] >= b_z_min - 1e-9)
            & (g_pts[:, 2] <= b_z_max + 1e-9)
        )
        if np.any(in_fp):
            cand_g = g_pts[in_fp]
            b_bot_y, b_hit = _v291_vertical_ray_mesh_y(cand_g[:, [0, 2]], local_b, bf_conn, mode="min")
            if np.any(b_hit):
                clr2 = b_bot_y[b_hit] - cand_g[b_hit, 1]
                if not np.all(np.isfinite(clr2)):
                    raise BridgeError("Non-finite gingiva-to-pontic clearance")
                clearances.append(float(np.min(clr2)))

        # Direction 3 (P1-01): Exact continuous XZ triangle-pair overlap clearance (catches ridges
        # whose vertices & centroids fall outside the beam footprint and strictly between stations!).
        init_clr = min(clearances) if clearances else math.inf
        exact_pair_clr = _v291_exact_xz_triangle_pair_min_clearance(
            local_b, bf_conn, local_g, gf, eps_x, span_len, init_clr,
        )
        if math.isfinite(exact_pair_clr):
            clearances.append(exact_pair_clr)

        if not clearances:
            raise BridgeError("Gingiva mesh does not underlie the bridge span along occlusal_axis_lps")

        pontic_min_clearance = float(min(clearances))
        if not math.isfinite(pontic_min_clearance):
            raise BridgeError("Non-finite pontic clearance")
        pontic_max_comp = max(0.0, -pontic_min_clearance)
        g_world_mag = np.maximum(world_mag, np.max(np.abs(gv), axis=0))
        g_scale_y = max(1.0, float(np.dot(g_world_mag, np.abs(e_y))))
        eps_comp = 2.5 * eps_f64 * g_scale_y
        if 0.0 < pontic_max_comp - max_comp_limit <= eps_comp:
            pontic_max_comp = float(max_comp_limit)
            pontic_min_clearance = -float(max_comp_limit)

    # Guard finiteness BEFORE every classification so NaN/Inf can never enter PASS.
    for val in (min_area, min_i, min_z, min_h, min_w, max_concavity):
        if not math.isfinite(val):
            raise BridgeError("Non-finite bridge biomechanics metric")

    area_ok = bool(min_area >= req_area)
    modulus_ok = bool(min_z >= req_modulus)
    height_ok = bool(min_h >= req_height)
    connector_status = "PASS" if (area_ok and modulus_ok and height_ok) else "FAIL"
    if vx_budget_exceeded and connector_status == "PASS":
        raise BridgeError("Bridge mesh exceeds exact critical vertex-plane budget; cannot certify PASS")

    violations: List[str] = []
    if not area_ok:
        violations.append("connector_area_below_min")
    if not modulus_ok:
        violations.append("section_modulus_below_min")
    if not height_ok:
        violations.append("occluso_gingival_height_below_min")

    if not pontic_checked:
        pontic_status = "NOT_EVALUATED"
    else:
        assert pontic_max_comp is not None and max_comp_limit is not None
        if not (math.isfinite(pontic_max_comp) and math.isfinite(max_comp_limit)):
            raise BridgeError("Non-finite pontic compression metric")
        comp_ok = bool(pontic_max_comp <= max_comp_limit)
        if not comp_ok:
            violations.append("pontic_compression_exceeds_limit")
        if ridge_lap_overhang:
            violations.append("pontic_ridge_lap_overhang")
        pontic_status = "PASS" if (comp_ok and not ridge_lap_overhang) else "FAIL"

    overall_status = "PASS" if (connector_status == "PASS" and pontic_status in ("PASS", "NOT_EVALUATED")) else "FAIL"

    return BridgeConnectorBiomechanics(
        span_length_mm=float(span_len),
        n_stations=int(n_st),
        min_area_mm2=float(min_area),
        min_second_moment_mm4=float(min_i),
        min_section_modulus_mm3=float(min_z),
        min_occluso_gingival_height_mm=float(min_h),
        min_bucco_lingual_width_mm=float(min_w),
        bottleneck_station_index=int(bn_idx),
        bottleneck_station_fraction=float(bn_frac),
        bottleneck_centroid_lps=bn_centroid_lps,
        bottleneck_area_mm2=float(bn_area_v),
        bottleneck_second_moment_mm4=float(bn_i_v),
        bottleneck_section_modulus_mm3=float(bn_z_v),
        bottleneck_height_mm=float(bn_h_v),
        bottleneck_width_mm=float(bn_w_v),
        required_connector_area_mm2=float(req_area),
        required_section_modulus_mm3=float(req_modulus),
        required_occluso_gingival_height_mm=float(req_height),
        connector_area_ok=area_ok,
        section_modulus_ok=modulus_ok,
        occluso_gingival_height_ok=height_ok,
        connector_status=connector_status,
        pontic_gingiva_checked=pontic_checked,
        pontic_min_basal_clearance_mm=pontic_min_clearance,
        pontic_max_compression_mm=pontic_max_comp,
        max_pontic_compression_mm=max_comp_limit,
        pontic_basal_concavity_mm=float(max_concavity),
        pontic_ridge_lap_overhang=bool(ridge_lap_overhang),
        pontic_status=pontic_status,
        overall_status=overall_status,
        violations=tuple(violations),
        bridge_id=clean_bid,
    )
