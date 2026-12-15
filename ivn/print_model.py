"""Research print models in CBCT_LPS (mm).

Block out undercuts along the rim normal, extrude to a plane, then offset
the closed envelope by Euclidean distance. A single drain connects the
inner and outer sheets (one closed genus-zero boundary). This projection
is an estimate of the visible occlusal surface, unsuitable for fitting.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from numbers import Real

import numpy as np
from scipy import ndimage as ndi

from . import frames, ios_close, mesh_offset
from .mesh_decimate import decimate_quadric
from .mesh_ops import (
    TopologyReport, _check_mesh, fill_small_holes, mesh_topology_report,
    remove_small_components, taubin_smooth,
)
from .mesh_qc import MeshError
from .mesh_selfint import self_intersections


@dataclass(frozen=True)
class CleanMesh:
    vertices_lps: np.ndarray
    faces: np.ndarray
    topology: TopologyReport
    self_intersections: int
    status: str = field(default="ESTIMATED", init=False)
    requires_doctor_confirmation: bool = field(default=True, init=False)


@dataclass(frozen=True)
class PrintModel(CleanMesh):
    wall_mm: float
    min_wall_mm: float
    spacing_mm: float
    drain_radius_mm: float
    removed_scan_faces: int = 0


def _number(value, label, *, allow_zero=False):
    if (isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(float(value))
            or value < 0 or (not allow_zero and value == 0)):
        raise MeshError(f"{label} không hợp lệ")
    return float(value)


def _options(smooth_iterations, decimate_fraction):
    if (isinstance(smooth_iterations, bool) or not isinstance(smooth_iterations, (int, np.integer))
            or smooth_iterations < 0):
        raise MeshError("smooth_iterations phải là số nguyên không âm")
    if _number(decimate_fraction, "decimate_fraction", allow_zero=True) >= 1.:
        raise MeshError("decimate_fraction phải thuộc [0, 1)")


def _audit(v, f, hits):
    report = mesh_topology_report(v, f)
    if (not report.is_closed_manifold or report.n_zero_area_faces or report.n_duplicate_vertices
            or report.n_index_degenerate_faces or not np.isfinite(report.surface_area)
            or not np.isfinite(report.signed_volume) or report.signed_volume <= 0):
        raise MeshError("Lưới không kín đa tạp hoặc sai hướng")
    if hits:
        raise MeshError(f"Lưới tự giao ({hits} cặp)")
    return CleanMesh(v, f, report, hits)


def _finish(v, f, iterations, fraction, error, *, fixed=None, frame=None):
    before = mesh_topology_report(v, f)
    if not before.is_closed_manifold:
        raise MeshError("Cần lưới kín đa tạp sau khi vá lỗ")
    if fraction:
        reduced = decimate_quadric(v, f, keep_fraction=1. - fraction, max_error_mm=error,
                                   protected_vertices=fixed, preserve_stl=True, pre_boolean_min_cosine=0.2)
        v, f = reduced.vertices, reduced.faces
        if fixed is not None:
            fixed = np.flatnonzero(v[:, 2] == v[:, 2].min())
    # Audit the actual output coordinates. Near-coplanar triangle pairs
    # must pass check_patch in CBCT_LPS, including after a rigid rotation.
    if frame is not None:
        v = frames.apply(frame, v)
    if iterations:
        from .guide_body import bsr_observed_taubin

        schedule = bsr_observed_taubin(2.)
        source = v
        v = taubin_smooth(v, f, iterations=iterations, lam=schedule.lam,
                          mu=schedule.mu, fixed_vertices=fixed).vertices
        # Nonuniform triangles near grid corners can fold. Roll back
        # affected vertices, checking the whole surface after every edit.
        for _ in range(4):
            hits, _, pairs = self_intersections(v, f, check_patch=True, return_pairs=True)
            if not hits:
                break
            ids = np.unique(f[pairs])
            if np.array_equal(v[ids], source[ids]):
                break
            v[ids] = source[ids]
        else:
            hits = self_intersections(v, f, check_patch=True)[0]
    else:
        hits = self_intersections(v, f, check_patch=True)[0]
    mesh = _audit(v, f, hits)
    after = mesh.topology
    if (before.n_components, before.euler_characteristic) != (after.n_components, after.euler_characteristic):
        raise MeshError("Làm mịn hoặc giảm mặt đã đổi topology")
    return mesh


def clean_print_mesh(vertices_lps, faces, *, min_component_faces=1, max_boundary_edges=8,
                     smooth_iterations=0, decimate_fraction=0., max_error_mm=0.1):
    """Repair small holes and components. Fraction is the requested share of faces removed."""
    _options(smooth_iterations, decimate_fraction)
    error = _number(max_error_mm, "max_error_mm")
    parts = remove_small_components(vertices_lps, faces, min_faces=min_component_faces)
    patch = fill_small_holes(parts.vertices, parts.faces, max_boundary_edges=max_boundary_edges)
    if self_intersections(patch.vertices, patch.faces, check_patch=True)[0]:
        raise MeshError("Lưới tự giao trước khi làm mịn")
    return _finish(patch.vertices, patch.faces, smooth_iterations, decimate_fraction, error)


def _frame(v, f, up):
    """Use the open rim or a supporting face. Resolve axis ties in mesh order."""
    center = v.mean(axis=0)
    if up is None:
        loops = ios_close.boundary_loops(f, len(v))
        if loops:
            rim = v[max(loops, key=len)]
            rim = rim - rim.mean(axis=0)
            # Boundary loop winding is the cap's, pointing away from the teeth.
            direction = np.cross(np.roll(rim, -1, axis=0), rim).sum(axis=0)
            up = np.linalg.svd(rim, full_matrices=False)[2][-1]
            if up @ direction < 0:
                up = -up
        else:
            normals = np.cross(v[f[:, 2]] - v[f[:, 0]], v[f[:, 1]] - v[f[:, 0]])
            area = np.linalg.norm(normals, axis=1)
            up = normals[np.flatnonzero(area >= area.max() * (1 - 1e-12))[0]]
    z = np.asarray(up, dtype=float)
    if z.shape != (3,) or not np.isfinite(z).all() or np.linalg.norm(z) == 0:
        raise MeshError("Hướng nhai không hợp lệ")
    z = z / np.linalg.norm(z)
    projected = v - center - np.outer((v - center) @ z, z)
    radii = np.linalg.norm(projected, axis=1)
    if radii.max() == 0:
        raise MeshError("Thiếu bề mặt IOS")
    x = projected[np.flatnonzero(radii >= radii.max() * (1 - 1e-12))[0]]
    y = np.cross(z, x / np.linalg.norm(x))
    frame = np.eye(4)
    frame[:3, :3] = np.column_stack((np.cross(y, z), y, z))
    frame[:3, 3] = center
    frames.assert_rigid(frame)
    return frame


def _roof(v, f, shape):
    """Uppermost triangle intersection at each grid column, in grid units."""
    top = np.full(shape, -np.inf)
    for start in range(0, len(f), 16384):
        tri = v[f[start:start + 16384]]
        lo = np.ceil(tri[:, :, :2].min(axis=1)).astype(int)
        size = np.floor(tri[:, :, :2].max(axis=1)).astype(int) - lo + 1
        count = size.prod(axis=1)
        if count.sum() > mesh_offset.MAX_VOXELS_DEFAULT:
            raise MeshError("Quá nhiều giao điểm chiếu IOS")
        ids = np.repeat(np.arange(len(tri)), count)
        offset = np.arange(len(ids)) - np.repeat(np.cumsum(count) - count, count)
        i, j = (lo[ids] + np.column_stack(divmod(offset, size[ids, 1]))).T
        a, b, c = tri[ids].transpose(1, 2, 0)
        u, w = b - a, c - a
        det = u[0] * w[1] - u[1] * w[0]
        dx, dy = i - a[0], j - a[1]
        with np.errstate(divide="ignore", invalid="ignore"):
            p = (dx * w[1] - dy * w[0]) / det
            q = (u[0] * dy - u[1] * dx) / det
            valid = (p >= 0) & (q >= 0) & (p + q <= 1)
            height = a[2] + u[2] * p + w[2] * q
        np.maximum.at(top, (i[valid], j[valid]), height[valid])
    return top


def _envelope(v, f, base, s):
    low = v.min(axis=0) - [0., 0., base]
    span = (v.max(axis=0) - low) / s
    if not np.isfinite(span).all() or np.prod(span + 8) > mesh_offset.MAX_VOXELS_DEFAULT:
        raise MeshError("Lưới mẫu in vượt giới hạn bộ nhớ")
    shape = tuple(np.ceil(span).astype(int) + 8)
    origin = low - 3.5 * s
    # Round only dimensionless grid coordinates to remove rotation roundoff
    # on integer scan lines. Never merge vertices or relax intersection QC.
    top = _roof(np.round((v - origin) / s, 10), f, shape[:2])
    seen = np.isfinite(top)
    if not seen.any():
        raise MeshError("Không có bề mặt nhai để chiếu")
    # Close one-cell raster gaps. Interpolate missing roof samples from the
    # nearest visible column and antialias the silhouette at grid resolution.
    footprint = ndi.binary_fill_holes(ndi.binary_closing(seen))
    side = ndi.gaussian_filter(0.5 - footprint.astype(float), 0.75)
    idx = ndi.distance_transform_edt(~seen, return_distances=False, return_indices=True)
    top = ndi.gaussian_filter(top[tuple(idx)], 0.6)
    z = np.arange(shape[2])
    phi = np.maximum(np.maximum(z - top[..., None], 3.5 - z), 2 * side[..., None])
    outer = mesh_offset.iso_surface(phi * s, s, origin)
    if outer.euler != 2:
        raise MeshError("Hình chiếu IOS không tạo thành một đế đơn")
    return outer, origin, shape


def _hollow(v, f, wall, base, iterations, fraction, up, removed):
    frame = _frame(v, f, up)
    local = frames.apply(frames.inverse_rigid(frame), v)
    s = min(wall / 3., 0.5)
    extents = np.ptp(local, axis=0) + [0., 0., base]
    if min(extents) <= 2 * wall:
        raise MeshError("Không đủ chỗ cho hai thành và khoang rỗng")
    outer, origin, shape = _envelope(local, f, base, s)
    grid = mesh_offset.signed_distance_grid(
        outer.vertices, outer.faces, origin=origin, shape=shape, spacing_mm=s, band_mm=wall + 2*s)
    inner = grid.phi + wall
    # Open the widest part of the cavity floor. End the drill *inside*
    # the cavity, so it cannot perforate the occlusal surface.
    level = int(np.ceil(3.5 + wall/s)) + 1
    if level >= shape[2] or not np.any(inner[:, :, level] < 0):
        raise MeshError("Thành quá dày hoặc đế không đủ sâu để thoát nhựa")
    clearance = ndi.distance_transform_edt(inner[:, :, level] < 0)
    i, j = np.unravel_index(clearance.argmax(), clearance.shape)
    radius = min(wall, (clearance[i, j] - 1) * s / 2.)
    if radius < 1.5 * s:
        raise MeshError("Khoang quá nhỏ cho lỗ thoát nhựa")
    x, y = np.ogrid[:shape[0], :shape[1]]
    drill = np.maximum((np.hypot(x-i, y-j) * s - radius)[..., None],
                       (np.arange(shape[2]) - level) * s)
    shell = mesh_offset.iso_surface(np.maximum(grid.phi, -np.minimum(inner, drill)), s, origin)
    if shell.euler != 2:
        raise MeshError("Khoang rỗng không thông duy nhất với đế")
    fixed = np.flatnonzero(shell.vertices[:, 2] == shell.vertices[:, 2].min())
    mesh = _finish(shell.vertices, shell.faces, iterations, fraction, s/4, fixed=fixed, frame=frame)
    if mesh.topology.n_components != 1:
        raise MeshError("Mẫu in còn mảnh rời")
    # Sample FINAL inner vertices against FINAL exterior triangles, excluding
    # the drain transition. No use of the nominal wall as a measurement.
    coords = ((frames.apply(frames.inverse_rigid(frame), mesh.vertices_lps) - origin) / s).T
    depth = -ndi.map_coordinates(grid.phi, coords, order=1)
    bore = ndi.map_coordinates(drill, coords, order=1)
    inside = (depth > wall - s) & (bore > s)
    outside = mesh.faces[(depth[mesh.faces] < s).all(axis=1)]
    if not inside.any() or not len(outside):
        raise MeshError("Thiếu mẫu đo bề dày")
    minimum = mesh_offset.min_unsigned_distance_to_mesh(mesh.vertices_lps, outside, mesh.vertices_lps[inside])
    if not np.isfinite(minimum) or minimum <= 0:
        raise MeshError("Không đo được bề dày")
    return PrintModel(mesh.vertices_lps, mesh.faces, mesh.topology, mesh.self_intersections,
                      wall_mm=wall, min_wall_mm=minimum, spacing_mm=s,
                      drain_radius_mm=radius, removed_scan_faces=removed)


def hollow_print_model(vertices_lps, faces, *, wall_mm=None, base_offset_mm=4., smooth_iterations=0,
                       decimate_fraction=0., up_lps=None, prepare_open_ios=False):
    """Single-drain hollow model. Open IOS repair is explicit and counted.

    On raw open scans discard exact duplicates, small detached pieces and
    both incident faces of each intersection before projecting the roof.
    No such repair on closed meshes or by default. Never edit the source.
    """
    if not isinstance(prepare_open_ios, bool):
        raise MeshError("prepare_open_ios phải là bool")
    wall = _number(wall_mm, "wall_mm")
    base = _number(base_offset_mm, "base_offset_mm")
    _options(smooth_iterations, decimate_fraction)
    try:
        v, f = _check_mesh(vertices_lps, faces)
        original = len(f)
        if prepare_open_ios:
            v, f, _ = ios_close._weld_exact(v, f)
            if not ios_close.boundary_loops(f, len(v)):
                raise MeshError("Chỉ chuẩn bị IOS hở")
            preset = ios_close.load_preset(ios_close.default_preset_path())
            parts = remove_small_components(v, f, min_faces=preset.min_component_faces)
            v, f = parts.vertices, parts.faces
        count, _, pairs = self_intersections(v, f, check_patch=True, return_pairs=True)
        if count:
            if not prepare_open_ios:
                raise MeshError("Đầu vào tự giao")
            parts = remove_small_components(v, np.delete(f, np.unique(pairs), axis=0),
                                            min_faces=preset.min_component_faces)
            v, f = parts.vertices, parts.faces
        report = mesh_topology_report(v, f)
        if (report.n_components != 1 or report.n_nonmanifold_edges or report.n_unreferenced_vertices
                or not report.is_oriented
                or report.n_zero_area_faces or report.n_index_degenerate_faces or len(f) < 2):
            raise MeshError("Thiếu hoặc sai dữ liệu IOS")
        return _hollow(v, f, wall, base, smooth_iterations, decimate_fraction, up_lps, original - len(f))
    except (frames.FrameError, ValueError, TypeError, OverflowError, np.linalg.LinAlgError) as exc:
        raise MeshError(f"Không dựng được mẫu in: {exc}") from exc
