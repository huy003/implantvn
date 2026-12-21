"""Draft local ridge axis and limits in CBCT_LPS mm, BlueSky BP!141453bf0.

The BL axis has no anatomical polarity. Orient it against a known buccal
reference before using side-specific measurements. Limits are projected
column edges, not a substitute for width_profile or a safety clearance.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from . import frames
from .geom.dicom_io import Volume
from .geom.grid import LabelMap, assert_affine_matches, validate_voxel_affine


@dataclass(frozen=True)
class BoneLimits:
    """Signed distances from the requested center along bl_dir_lps, in ascending order."""

    bl_dir_lps: tuple[float, float, float]
    limits_mm: tuple[float, float]
    status_label: str = "ESTIMATED"
    draft_ai: bool = True
    requires_doctor_confirmation: bool = True


def _preset() -> dict:
    path = Path(__file__).resolve().parents[1] / "config" / "presets" / "bone_limits_bsr_observed.json"
    p = json.loads(path.read_text(encoding="utf-8"))
    if (p["preset_source"] != "bsr_observed" or p["requires_doctor_confirmation"] is not True
            or p["status_label"] != "ESTIMATED" or p["review_mode"] != "draft_ai"):
        raise ValueError("Invalid BoneLimits preset provenance")
    return p


_BSR = _preset()


def _ring(r: float, sx: float, sy: float) -> tuple[np.ndarray, np.ndarray]:
    """BP!141452f50 midpoint walk. Use physical angles for unequal pixel sizes
    so an anisotropic scan does not distort the reconstructed LPS direction.
    """
    def error(x: int, y: int) -> float:
        return abs(math.hypot(x * sx, y * sy) - r)

    x, y = math.floor(r / sx + 0.5), 0
    points = set()
    while True:
        points.update(((x, y), (-x, y), (-x, -y), (x, -y)))
        if x < 1:
            break
        diagonal = error(x - 1, y + 1)
        if diagonal > error(x - 1, y):
            x -= 1
        else:
            if error(x, y + 2) >= diagonal:
                x -= 1
            y += 1
    xy = np.asarray(sorted(points))
    angle = np.arctan2(xy[:, 1] * sy, xy[:, 0] * sx) % math.tau
    order = np.argsort(angle)
    return xy[order], angle[order]


def _differences(h: np.ndarray, *, circular: bool) -> np.ndarray:
    """BP!1414532a0 and BP!141453bf0, periodic ring versus clamped line."""
    i = np.arange(len(h))
    mode = "wrap" if circular else "clip"
    return sum(h.take(i + k, mode=mode) - h.take(i - k, mode=mode)
               for k in range(1, _BSR["difference_steps"] + 1))


def _peaks(d: np.ndarray, positions: np.ndarray, radius: Optional[float] = None) -> list[int]:
    """BP!1414532a0:335 uses radians at the seam. Compare chords there too.
    BP!141453bf0:1275 misses the last group. Keep it and ignore zero evidence.
    On a 4 mm slab at 0.25 mm spacing, the tail of a merged gradient spills
    past 5 mm and creates a spurious second edge. Reject such nonmaximal
    line groups so an unresolved pair stays unknown.
    """
    def close(i: int, j: int) -> bool:
        delta = abs(positions[i] - positions[j])
        distance = delta if radius is None else 2 * radius * abs(math.sin(delta / 2))
        return distance <= _BSR["merge_mm"]

    kept: list[int] = []
    for i in np.flatnonzero(d):
        if not kept or not close(kept[-1], i):
            kept.append(i)
        elif abs(d[i]) > abs(d[kept[-1]]):
            kept[-1] = i
    if radius is not None and len(kept) > 1 and close(kept[0], kept[-1]):
        # As within a group, keep the first peak of a tied plateau. For a
        # plateau straddling zero that peak is at the end of the array.
        kept.pop(0 if abs(d[kept[-1]]) >= abs(d[kept[0]]) else -1)
    if radius is None:
        kept = [i for i in kept if abs(d[i]) >= abs(d[max(i - 1, 0)])
                and abs(d[i]) >= abs(d[min(i + 1, len(d) - 1)])]
    return kept


def _crossings(h: np.ndarray, theta: np.ndarray) -> Optional[tuple[np.ndarray, bool]]:
    """BP!1414532a0 records the low sample at both crossings. A one-sample
    notch gives coincident edges, so try the next threshold or derivative.
    """
    low = h.min()
    span = h.max() - low
    for f in _BSR["threshold_fractions"]:
        high = h >= low + f * span
        transitions = np.flatnonzero(high != np.roll(high, 1))
        if len(transitions) != 4:
            continue
        up = high[transitions]
        indices = (transitions - up.astype(int)) % len(h)
        if len(set(indices)) != 4:
            continue
        order = np.argsort(indices, kind="stable")
        if np.all(up[order] != np.roll(up[order], 1)):
            return theta[indices[order]], bool(up[order[0]])
    return None


def _direction(rings) -> Optional[np.ndarray]:
    """BP!141453bf0:252–915, Q descending, then four-edge fallback.

    In the derivative branch require a second ring within the angular
    tolerance. The first ring initializes tracking, since a single noisy
    ring cannot establish stability (BP!141453bf0:362–386). Track modulo
    2π and check both intervening gaps, including the seam, so the choice
    of angular origin cannot reject a rotated copy of the same ridge.
    Ignore zero-length chords before ranking to preserve a valid fallback.
    """
    best_q, best_error = -math.inf, math.inf
    primary = fallback = previous = None
    for r, theta, h in rings:
        if h.min() == h.max():
            continue
        crossing = _crossings(h, theta)
        if crossing is not None:
            a, rising = crossing
            q = 1 / (1 + abs((a[3] - a[2]) + (a[1] - a[0]) - math.pi))
            if q > best_q:
                p = r * np.column_stack((np.cos(a), np.sin(a)))
                j = 0 if rising else 1
                w = p[j] + p[j + 1] - p[j + 2] - p[(j + 3) % 4]
                if np.linalg.norm(w) > np.finfo(float).eps:
                    primary = np.array([-w[1], w[0]])
                    best_q = q
        if primary is not None:
            continue
        d = _differences(h, circular=True)
        peaks = _peaks(d, theta, r)
        if len(peaks) < 4:
            continue
        # BP!141452f30 ranks signed D, then BP!141452f20 sorts by angle.
        indices = sorted(sorted(peaks, key=lambda i: d[i], reverse=True)[:4])
        a = theta[indices]
        prior, previous = previous, a
        if prior is None:
            continue
        # Preserve cyclic order even when a tracked peak passes through zero.
        if not any(np.all(np.abs((a - np.roll(prior, shift) + math.pi) % math.tau - math.pi)
                          <= _BSR["tracking_rad"]) for shift in range(4)):
            continue
        gaps = np.diff(a, append=a[0] + math.tau)
        rising = d[indices[0]] > 0
        start = 0 if rising else 1
        if max(gaps[start::2]) > min(gaps[1 - start::2]):
            continue
        p = r * np.column_stack((np.cos(a), np.sin(a)))
        edges = np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1)
        error = abs(edges[0] + edges[2] - edges[1] - edges[3])
        if error < best_error:
            u = p[1] - p[3] + (p[0] - p[2] if rising else p[2] - p[0])
            if np.linalg.norm(u) <= np.finfo(float).eps:
                continue
            if u[1] < 0:
                u = -u
            fallback = np.array([u[1], -u[0]])
            best_error = error

    v = primary if primary is not None else fallback
    if v is None or np.linalg.norm(v) <= np.finfo(float).eps:
        return None
    return v / np.linalg.norm(v)


def detect_bone_limits_bsr(
    volume: Volume, center_lps: Sequence[float], jaw_flag: int | str, *,
    bone_mask: Optional[LabelMap | np.ndarray] = None,
    apical_dir_lps: Optional[Sequence[float]] = None,
) -> Optional[BoneLimits]:
    """BP!141453bf0/141455ef0: 0/lower toward inferior, 1/upper toward superior.

    Project the apical direction onto the slice normal to handle reversed
    DICOM stacks. By default this is −Z/+Z in CBCT_LPS (BP!14144dc00).
    When rotating the anatomy, pass the rotated crest-to-apex vector as
    apical_dir_lps. Only its sign along the slice normal selects the slab.

    The orthonormal part of the voxel affine defines the local transverse
    plane. BP uses sx throughout. Here z uses sz and both radial and line
    steps use min(sx, sy) to avoid skipping the finer grid. A bool array
    must be on the volume grid. A LabelMap also has its affine checked.
    BP!141a08df0/141a08ea0 use signed column maxima. A supplied mask
    replaces intensities completely, avoiding any dependence on scanner gain.

    Reject truncated windows and missing edges instead of reading outside
    the FOV or reporting BP!141453bf0:1277's (0,0). At BP!141455bc6 use
    projection instead of dividing by vy (vx > 100 cannot hold for a unit v).
    """
    if isinstance(jaw_flag, str):
        if jaw_flag not in ("upper", "lower"):
            raise ValueError("Expected upper or lower")
        upper = jaw_flag == "upper"
    elif (isinstance(jaw_flag, (int, np.integer))
          and not isinstance(jaw_flag, (bool, np.bool_)) and jaw_flag in (0, 1)):
        upper = bool(jaw_flag)
    else:
        raise ValueError("Expected jaw flag 0 or 1")

    aff = validate_voxel_affine(volume.affine)
    spacing = np.asarray(volume.spacing, dtype=float)
    if (spacing.shape != (3,) or not np.all(spacing > 0)
            or not np.allclose(spacing, np.linalg.norm(aff[:3, :3], axis=0), atol=0, rtol=1e-6)):
        raise ValueError("Invalid volume spacing")
    pose = aff.copy()
    pose[:3, :3] /= spacing
    inverse = frames.inverse_rigid(pose)
    center = frames.apply(inverse, center_lps)
    if center.shape != (1, 3):
        raise ValueError("Expected a single center")
    c = np.round(center[0] / spacing, decimals=10)
    if apical_dir_lps is None:
        apical_dir_lps = (0., 0., 1. if upper else -1.)
    inverse[:3, 3] = 0.0  # Rotate a direction, without translating it.
    apical = frames.apply(inverse, apical_dir_lps)
    if apical.shape != (1, 3) or not np.any(apical):
        raise ValueError("Expected a nonzero apical direction")
    dz = apical[0, 2]
    if abs(dz) <= np.finfo(float).eps * np.linalg.norm(apical):
        return None
    data = volume.data
    if data.ndim != 3 or data.dtype.kind not in ("fiub" if bone_mask is not None else "fiu"):
        raise ValueError("Expected a numeric 3D volume")
    if isinstance(bone_mask, LabelMap):
        assert_affine_matches(bone_mask.affine, aff, "bone_mask")
        bone_mask = bone_mask.data
    if bone_mask is not None:
        if not isinstance(bone_mask, np.ndarray) or bone_mask.dtype != bool or bone_mask.shape != data.shape:
            raise ValueError("Expected bool bone_mask on the volume grid")
        data = bone_mask

    size = np.array(data.shape[::-1])
    if np.any(c < 0) or np.any(c > size - 1):
        return None
    sx, sy, sz = spacing
    step_xy = min(sx, sy)
    depth = math.trunc(_BSR["depth_mm"] / sz)
    z = math.floor(c[2] + 0.5)
    start, stop = (z, z + depth) if dz > 0 else (z - depth, z)
    if start < 0 or stop >= size[2]:
        return None
    slab = data[start:stop + 1]

    def columns(xy: np.ndarray) -> Optional[np.ndarray]:
        if np.any(xy < 0) or np.any(xy >= size[:2]):
            return None
        h = slab[:, xy[:, 1], xy[:, 0]].max(axis=0).astype(float)
        return h if np.isfinite(h).all() else None

    def rings():
        first = _BSR["radius_min_mm"]
        last = min(_BSR["radius_max_mm"], *size[:2] * spacing[:2])
        origin = np.floor(c[:2] + 0.5).astype(int)
        for n in range(math.floor((last - first) / step_xy) + 1):
            r = first + n * step_xy
            if int(r / max(sx, sy)) == 0:
                continue
            offset, angles = _ring(r, sx, sy)
            h = columns(origin + offset)
            if h is not None:
                yield r, angles, h

    v = _direction(rings())
    if v is None:
        return None
    half = _BSR["line_half_mm"]
    t = np.arange(math.floor(2 * half / step_xy) + 1) * step_xy - half
    xy = c[:2] + t[:, None] * v / spacing[:2]
    # BP!1414554c4 truncates positive coordinates. Snap numerical roundoff
    # at integer boundaries to preserve SE(3) equivariance on rotated scans.
    h = columns(np.floor(np.round(xy, decimals=10)).astype(int))
    if h is None:
        return None
    d = _differences(h, circular=False)
    peaks = _peaks(d, t)
    if len(peaks) < 2:
        return None
    # BP!141452970 ranks line edges by the absolute difference.
    strongest = sorted(peaks, key=lambda k: abs(d[k]), reverse=True)[:2]
    i, j = sorted(strongest)
    direction = pose[:3, :2] @ v
    direction /= np.linalg.norm(direction)
    offsets = t[[i, j], None] * direction
    lo, hi = offsets @ direction
    return BoneLimits(tuple(map(float, direction)), (float(lo), float(hi)))
