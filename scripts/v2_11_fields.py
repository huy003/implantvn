"""Offline V2-11 probes on uniform grids in mm. No export or approval path."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy import ndimage

from ivn import frames
from ivn.guide_body import FootprintSpec


def _positive(x):
    if isinstance(x, (bool, np.bool_)) or not np.isfinite(x) or x <= 0:
        raise ValueError("Expected a positive finite scalar")
    return float(x)


def _field(phi):
    p = np.asarray(phi)
    if p.ndim != 3 or min(p.shape) < 1 or p.dtype.kind != "f" or not np.isfinite(p).all():
        raise ValueError("Invalid distance field")
    return p


def insertion_pose(axis, center):
    """Use the same right-handed (u,v,w) axes as guide_body."""
    fp = FootprintSpec([(0, 0), (1, 0), (0, 1)], center, axis, -1, 1)
    pose = np.eye(4)
    pose[:3, :3] = fp.rotation().T
    pose[:3, 3] = center
    frames.assert_rigid(pose)
    return pose


def tube_classes(points, pose, inner, outer, length, half_open):
    """EXE!140eb10a0, opening around +u, solid acos angle in [half_open, pi]."""
    inner, outer, length = map(_positive, (inner, outer, length))
    if inner >= outer or not 0 < half_open < np.pi:
        raise ValueError("Invalid annular sector")
    q = np.asarray(points, float)
    if q.ndim != 2 or q.shape[1] != 3 or not np.isfinite(q).all():
        raise ValueError("Invalid tube samples")
    x, y, z = frames.apply(frames.inverse_rigid(pose), q).T
    rho = np.hypot(x, y)
    angle = np.arccos(np.clip(np.divide(x, rho, out=np.zeros_like(x), where=rho > 0), -1, 1))
    inside = (rho <= outer) & (np.abs(z) <= length / 2)
    return np.where(inside, np.where((rho >= inner) & (angle >= half_open), 1, 2), 0)


@dataclass(frozen=True)
class TubeObservation:
    wall_mm: tuple
    components: int
    rims_connected: bool


def tube_probe(pose, *, inner, outer, length, half_open, spacing):
    """Voxelize in world axes. Measure on both sides, two cells inside each lip.

    Return diagnostics only. A single connected sleeve does not establish
    attachment to the guide body or minimum thickness over a final mesh.
    """
    frames.assert_rigid(pose)
    h = _positive(spacing)
    inner, outer, length = map(_positive, (inner, outer, length))
    angle = half_open + 2 * h / inner
    if (outer-inner < 3*h or length < 4*h or inner < 2*h or angle >= np.pi
            or inner * math.sin(half_open) < h):
        raise ValueError("Unresolved wall or aperture")
    n = math.ceil(math.hypot(outer, length / 2) / h) + 2
    if n > 100:
        raise ValueError("Probe exceeds voxel budget")
    ijk = np.indices((2*n+1,) * 3).reshape(3, -1).T
    world = (ijk - n) * h + pose[:3, 3]
    mask = tube_classes(world, pose, inner, outer, length, half_open).reshape((2*n+1,) * 3) == 1
    labels, count = ndimage.label(mask)
    radial = np.linspace(0, outer + 2*h, math.ceil(16 * (outer + 2*h) / h) + 1)
    walls, groups = [], set()
    for a in (angle, -angle):
        widths = []
        for z in (-length / 4, 0., length / 4):
            ray = np.column_stack((radial * np.cos(a), radial * np.sin(a), np.full_like(radial, z)))
            indices = n + (frames.apply(pose, ray) - pose[:3, 3]) / h
            hits = ndimage.map_coordinates(labels, indices.T, order=0)
            occupied = np.flatnonzero(hits)
            if not len(occupied) or np.any(np.diff(occupied) != 1) or hits[0] or hits[-1]:
                raise ValueError("Missing, split or clipped wall")
            widths.append(len(occupied) * radial[1])
            groups.update(hits[occupied])
        walls.append(float(min(widths)))
    # The sampled lips may share a component even when the cap contains
    # isolated voxels. Keep this distinct from whole-volume connectivity.
    return TubeObservation(tuple(walls), count, len(groups) == 1)


@dataclass(frozen=True)
class Layers:
    columns: int
    levels: int
    count_limit: int
    step_mm: float
    top_mm: float


def layer_schedule(bounds, *, h, spacing, area):
    """EXE!140eab240, nonempty column bounds in the insertion frame."""
    h, s = np.float32(_positive(h)), np.float32(_positive(spacing))
    b = np.asarray(bounds, np.float32)
    if (b.ndim != 2 or b.shape[1] != 2 or not np.isfinite(b).all()
            or np.any(b[:, 1] < b[:, 0]) or not np.isfinite(area) or area < 0):
        raise ValueError("Invalid columns")
    if not len(b):
        return None
    lo, hi = b[:, 0].min(), b[:, 1].max()
    if hi - lo < 1:
        lo, hi = lo - np.float32(1), hi + np.float32(1)
    dz = np.float32(0.49 * float(h))
    count = int(((h+h+h+h) + (hi-lo)) / dz + np.float32(1))
    limit = max(1, min(int(np.float32(area) / (s*s) + np.float32(1)), len(b) // 10))
    return Layers(len(b), count, limit, float(dz), float(hi + h+h))


def top_surface(phi, spacing, offset=0.):
    """Last exit at phi=offset, linearly interpolated. Mask absent columns."""
    p, h = _field(phi), _positive(spacing)
    if not np.isfinite(offset) or np.any(p[..., -1] <= offset):
        raise ValueError("Clipped exit or invalid offset")
    hit = p <= offset
    valid = hit.any(axis=2)
    i, j = np.nonzero(valid)
    k = p.shape[2] - 1 - hit[..., ::-1].argmax(axis=2)[i, j]
    z = np.zeros(valid.shape)
    a, b = p[i, j, k].astype(float), p[i, j, k+1].astype(float)
    z[i, j] = h * (k + (offset-a) / (b-a))
    return np.ma.array(z, mask=~valid)


def block_comparison(phi, spacing, *, area):
    """Compare occupied layers with the IVN +w sweep at identical grid nodes.

    Sampling is diagnostic. Neither spike removal nor an SDF follows from
    just the layer count. Keep gaps between consecutive intervals intact.
    """
    p, h = _field(phi), _positive(spacing)
    top = top_surface(p, h)
    base = (p.shape[2]-1)*h - top_surface(p[..., ::-1], h)
    bounds = np.column_stack((base.compressed(), top.compressed()))
    schedule = layer_schedule(bounds, h=h, spacing=h, area=area)
    if schedule is None:
        return None
    z = np.arange(p.shape[2]) * h
    index = np.rint((schedule.top_mm - z) / schedule.step_mm).astype(int)
    nearest = (schedule.top_mm - index * schedule.step_mm) / h
    lo = np.floor(nearest).astype(int).clip(0, len(z)-2)
    t = nearest - lo
    sampled = ((1-t)*p[..., lo] + t*p[..., lo+1] <= 0)
    sampled &= (index >= 0) & (index < schedule.levels) & (nearest >= 0) & (nearest <= len(z)-1)
    swept = np.minimum.accumulate(p, axis=2) <= 0
    return schedule, int(np.count_nonzero(sampled ^ swept)), int(np.count_nonzero(swept & (p > 0)))


def dexel_top(surface, *, distance, res, correction):
    """Top envelope of the union of translated vertical intervals (mm).

    0 = DentCraft ball, .51 = Splint dilation, .5 = kernel used on the
    complement during erosion. This is not the full bucket sweep.
    """
    d, res = _positive(distance), _positive(res)
    if correction not in (0., .5, .51):
        raise ValueError("Unknown kernel")
    top = np.ma.asarray(surface, dtype=float)
    if top.ndim != 2 or not top.count() or not np.isfinite(top.compressed()).all():
        raise ValueError("Invalid source envelope")
    # Splint builds the SE in float32 voxel units. In particular, a
    # radius that rounds to exactly one voxel has zero height at +/-1.
    if correction:
        scale = np.float32(res)
        height = np.float32(d) * scale
        radius = (np.float32(d) + np.float32(1) / scale * np.float32(correction)) * scale
        if not np.isfinite([height, radius]).all() or height <= 0:
            raise ValueError("Unrepresentable dexel kernel")
        c = math.floor(float(radius) + .5) if height >= .5 else 0
    else:
        radius = d * res
        c = math.floor(radius)
    src = top.filled(-np.inf)
    nx, ny = src.shape
    result = np.full_like(src, -np.inf)
    # Shift whole slices instead of building a (width,height,kernel) tensor.
    for i in range(-min(c, nx-1), min(c, nx-1)+1):
        for j in range(-min(c, ny-1), min(c, ny-1)+1):
            if correction:
                factor = np.float32(1) - np.float32(i*i + j*j) / (radius * radius)
                if factor < np.finfo(np.float32).tiny:
                    continue
                depth = height * np.sqrt(factor)
                if depth < np.finfo(np.float32).tiny:
                    continue
                dz = float(depth) / res
            else:
                factor = 1 - (i*i + j*j) / radius**2
                if factor < 0:
                    continue
                dz = d * math.sqrt(factor)
            dst = result[max(i, 0):nx+min(i, 0), max(j, 0):ny+min(j, 0)]
            patch = src[max(-i, 0):nx-max(i, 0), max(-j, 0):ny-max(j, 0)]
            np.maximum(dst, patch + dz, out=dst)
    return np.ma.masked_equal(result, -np.inf, copy=False)


@dataclass(frozen=True)
class CutObservation:
    min_wall_mm: float
    min_gap_mm: float
    penetrated: bool


def antagonist_cut(body, antagonist, spacing, distance):
    """SDF subtraction of an offset antagonist above a single slab.

    Require support on both sides of every measured ray. No inferred
    Splint plane offset or extra translation is applied.
    """
    p, q = _field(body), _field(antagonist)
    h, d = _positive(spacing), _positive(distance)
    if p.shape != q.shape or np.max(q) <= d:
        raise ValueError("Incompatible or saturated fields")
    cut = np.maximum(p, d - q)
    for grid in (p, q, cut):
        inside = grid < 0
        if (inside[..., 0].any() or inside[..., -1].any()
                or np.any(np.sum(np.diff(inside, axis=2), axis=2) != 2)):
            raise ValueError("Clipped, split or completely cut through")
    ceiling = top_surface(cut, h)
    end = (p.shape[2] - 1) * h
    base = end - top_surface(cut[..., ::-1], h)
    opposing = end - top_surface(q[..., ::-1], h)
    wall, gap = float((ceiling-base).min()), float((opposing-ceiling).min())
    if wall <= 0 or not np.isfinite([wall, gap]).all():
        raise ValueError("Unmeasurable residual wall")
    return CutObservation(wall, gap, bool(gap < 0 or np.any((cut < 0) & (q < 0))))
