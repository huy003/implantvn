"""Local rigid IOS to CBCT_LPS refinement on a scalar volume [k, j, i].

At each resolution locate the subvoxel iso crossings on grid edges. The
signed distance transform is evaluated lazily at voxel centres around IOS
queries. This keeps the full-resolution field local even for a large CBCT.
The residual and its derivative come from the same trilinear polynomial.
This is a proposal only. It cannot replace the independent registration gates.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist
from scipy.spatial.transform import Rotation

from ivn import frames, reg
from ivn.geom.grid import GeometryError, validate_voxel_affine
from ivn.reg import RegistrationError

# Numerical tolerances in IOS space and on the dimensionless rotation block.
COINCIDENT_MM = 1e-6
_SE3_TOL = 1e-9
# V2-44 coarse seed checks only. A single edge is noisier than the global
# Umeyama estimate. Neither tolerance applies to a pose or to clinical QC.
_MAX_SEED_SCALE_DEVIATION = 0.025
_MAX_SEED_EDGE_DEVIATION = 0.03
# A square six-equation fit can interpolate every sample even at a wrong pose.
MIN_IOS_POINTS = 7
# V2-66 P1-1, V2-70 & AUDIT-V270 P1-1/P2-2: observability is judged on a physically isotropic,
# spacing-adaptive Gaussian-smoothed copy of the CBCT. The coarsest grid axis s_max receives
# sigma_vox(s_max) = clip(2.0 / s_max, 2.3, 3.0) voxels (keeping >= 2.3 voxels at 1.0..1.2 mm to
# suppress capped-cylinder rim staircase aliasing well below _OBS_MIN_SV_RATIO, and 3.0 voxels up
# to 0.67 mm while preserving narrow 3-tooth interproximal grooves at 1.0 mm). Setting every axis
# to the same physical width sigma_phys_mm = sigma_vox(s_max) * s_max eliminates artificial triaxial
# gradient tilt on 3-axis anisotropic spheres (0.2 x 0.6 x 1.2 mm), and truncate = 8.5 puts the
# outer kernel tap exp(-0.5 * 8.5^2) = 2.05e-16 below float64 epsilon (zero tap-jump drift under SE(3)).
# The rotation block of J is scaled by the RMS lever arm so the singular-value ratio is
# dimensionless. A numerical screen, not a clinical limit.
_OBS_SMOOTH_SIGMA_MM = 2.0
_OBS_SMOOTH_SIGMA_VOX_MIN = 2.3
_OBS_SMOOTH_SIGMA_VOX = 3.0
_OBS_SMOOTH_SIGMA_VOX_MAX = 16.0
_OBS_SMOOTH_TRUNCATE = 8.5
_OBS_MIN_SV_RATIO = 0.08


@dataclass(frozen=True)
class PointToVolumeResult:
    """Information is JᵀWJ for rotation (rad) about center_lps_mm, then translation (mm)."""

    T_lps_from_ios: np.ndarray
    rms_mm: float
    inlier_fraction: float
    heldout_tre_mm: float | None
    information_matrix: np.ndarray
    center_lps_mm: np.ndarray
    spread_ratio: float
    iterations: int
    normal_agreement_fraction: float | None
    observability_ratio: float | None = None
    status: str = field(default="ESTIMATED", init=False)
    frame: str = field(default="CBCT_LPS", init=False)
    requires_doctor_confirmation: bool = field(default=True, init=False)

    @property
    def transform_ios_to_cbct(self):
        """Same transform name as reg.RegistrationResult."""
        return self.T_lps_from_ios

    @property
    def observability_threshold(self) -> float:
        """Numerical observability screen threshold (not a clinical limit)."""
        return float(_OBS_MIN_SV_RATIO)

    @property
    def observability_margin(self) -> float | None:
        """Signed headroom above _OBS_MIN_SV_RATIO when observability_ratio is recorded."""
        if self.observability_ratio is None:
            return None
        return float(self.observability_ratio - _OBS_MIN_SV_RATIO)


def _array(value, name):
    # Preserve mixed Python bool/float inputs until after the type check.
    if not isinstance(value, np.ndarray):
        objects = np.asarray(value, dtype=object)
        if any(isinstance(x, (bool, np.bool_)) for x in objects.flat):
            raise RegistrationError(f"{name}: boolean coordinate")
    a = np.asarray(value)
    if a.dtype.kind not in "iuf" or np.ma.isMaskedArray(value):
        raise RegistrationError(f"{name}: expected real numbers")
    a = a.astype(np.float64, copy=False)
    if not np.isfinite(a).all():
        raise RegistrationError(f"{name}: non-finite input")
    return a


def _points(value, name, minimum):
    p = _array(value, name)
    if p.ndim != 2 or p.shape[1] != 3 or len(p) < minimum:
        raise RegistrationError(f"{name}: need at least {minimum} 3D points")
    return p


def distinct_point_mask(points: np.ndarray) -> np.ndarray:
    """Keep the first of coincident samples in a deterministically ordered cloud."""
    tree = cKDTree(points)
    keep = np.ones(len(points), dtype=bool)
    # Only visit non-isolated samples. Avoid materializing all pairs of duplicates.
    counts = tree.query_ball_point(points, COINCIDENT_MM, return_length=True)
    for i in np.flatnonzero(counts > 1):
        if keep[i]:
            keep[tree.query_ball_point(points[i], COINCIDENT_MM)] = False
            keep[i] = True
    return keep


def _pairs(ios, lps, name, minimum):
    src = _points(ios, f"{name}_ios_mm", minimum)
    dst = _points(lps, f"{name}_lps_mm", minimum)
    if src.shape != dst.shape:
        raise RegistrationError(f"Unpaired {name} landmarks")
    if not distinct_point_mask(src).all() or not distinct_point_mask(dst).all():
        raise RegistrationError(f"Duplicate {name} landmarks")
    order = np.lexsort(src.T)
    return src[order], dst[order]


def _rigid(t):
    if t.shape != (4, 4) or not np.isfinite(t).all() or not np.array_equal(t[3], [0, 0, 0, 1]):
        raise RegistrationError("Expected a rigid SE(3) pose")
    rotation = t[:3, :3]
    if (np.linalg.norm(rotation.T @ rotation - np.eye(3), ord="fro") > _SE3_TOL
            or np.linalg.det(rotation) <= 0):
        raise RegistrationError("SE(3) pose has scale, shear or reflection")
    frames.assert_rigid(t)
    return t


def _initial(pose, ios, lps, min_spread):
    if pose is not None:
        if ios is not None or lps is not None:
            raise RegistrationError("Supply either a pose or seed pairs")
        return _rigid(_array(pose, "init_T_lps_from_ios"))
    src, dst = _pairs(ios, lps, "init", 3)
    det, scale, spread = reg._analyze_landmarks(src, dst)
    if (not np.isfinite(det) or det <= 0 or scale is None
            or max(scale, 1. / scale) > 1. + _MAX_SEED_SCALE_DEVIATION
            or spread < min_spread
            or np.linalg.matrix_rank((src - src.mean(0)).T @ (dst - dst.mean(0))) < 2):
        raise RegistrationError("Degenerate, scaled or reflected landmark seed")
    # Opposing stretches can cancel in the global estimate. Compare every
    # corresponding edge in both directions before projecting onto SE(3).
    ratios = pdist(dst) / pdist(src)
    if not np.all(np.maximum(ratios, 1. / ratios) <= 1. + _MAX_SEED_EDGE_DEVIATION):
        raise RegistrationError("Distorted landmark seed")
    return _rigid(reg._kabsch_se3(src, dst))


def _spread(points, minimum):
    ratio = reg._landmark_spread_ratio(points)
    if ratio < minimum or reg._landmarks_chirality_degenerate(points, points):
        raise RegistrationError("Insufficient 3D spread of IOS points")
    return ratio


def _roi(volume, affine, positioned, min_spread):
    if (not isinstance(volume, np.ndarray) or volume.ndim != 3 or min(volume.shape) < 2
            or volume.dtype.kind not in "iuf" or np.ma.isMaskedArray(volume)):
        raise RegistrationError("Expected numeric CBCT [k,j,i]")
    if volume.dtype.kind == "f" and not all(np.isfinite(layer).all() for layer in volume):
        raise RegistrationError("Non-finite CBCT")
    spacing = np.linalg.norm(affine[:3, :3], axis=0)
    ijk = (positioned - affine[:3, 3]) @ np.linalg.inv(affine[:3, :3]).T
    shape = np.array(volume.shape[::-1])
    valid = ((ijk >= 0) & (ijk <= shape - 1)).all(axis=1)
    inside = ijk[valid]
    if len(inside) < MIN_IOS_POINTS:
        raise RegistrationError("Insufficient IOS in CBCT field of view")
    _spread(positioned[valid], min_spread)
    margin = reg._VOLUME_ROI_MARGIN_MM / spacing
    lo = np.maximum(0, np.floor(inside.min(0) - margin)).astype(int)
    hi = np.minimum(shape, np.ceil(inside.max(0) + margin) + 1).astype(int)
    crop = volume[tuple(slice(a, b) for a, b in zip(lo[::-1], hi[::-1]))]
    if crop.dtype.kind == "f" and crop.dtype.itemsize not in (4, 8):
        crop = crop.astype(np.float64)  # ndimage interpolation supports float32/64
    return crop, affine[:3, 3] + affine[:3, :3] @ lo


def _mean_level(roi, factor):
    if factor == 1:
        return roi
    k, j, i = np.array(roi.shape) // factor
    block = roi[:k*factor, :j*factor, :i*factor]
    return block.reshape(k, factor, j, factor, i, factor).mean((1, 3, 5), dtype=np.float64)


_CORNERS = np.indices((2, 2, 2)).reshape(3, 8).T
# Mean pooling factor, distance truncation and Huber transition (both mm).
# Numerical capture bands for a local proposal, not clinical QC limits.
_LEVELS = ((8, 12., 2.), (4, 8., 1.), (2, 3., 0.5), (1, reg._ICP_FINAL_MAX_DIST_MM, 0.1))


class _DistanceField:
    """Sparse signed DT in physical units, positive for values above iso."""

    def __init__(self, data, iso, origin, linear):
        self.data = data
        self.origin = origin
        self.linear = linear
        self.inverse = np.linalg.inv(linear)
        self.high = data >= iso
        self.shape = np.array(data.shape[::-1])
        crossings = []
        for axis in range(3):
            kji = np.argwhere(np.diff(self.high, axis=axis))
            if not len(kji):
                continue
            low = data[tuple(kji.T)].astype(float)
            position = kji.astype(float)
            kji[:, axis] += 1
            high = data[tuple(kji.T)].astype(float)
            position[:, axis] += (iso - low) / (high - low)
            crossings.append(position[:, ::-1] @ linear.T)
        if not crossings:
            raise RegistrationError("No iso crossing in CBCT ROI")
        self.tree = cKDTree(np.concatenate(crossings))

    def sample(self, points, cutoff):
        # Out-of-FOV samples incur the saturated loss and stay in the denominator.
        ijk = (points - self.origin) @ self.inverse.T
        valid = ((ijk >= 0) & (ijk <= self.shape - 1)).all(axis=1)
        p = ijk[valid]
        base = np.minimum(p.astype(np.intp), self.shape - 2)
        nodes = base[:, None, :] + _CORNERS
        xyz = nodes.reshape(-1, 3) @ self.linear.T
        bound = cutoff + np.linalg.norm(self.linear, ord="fro")
        distance = self.tree.query(xyz, distance_upper_bound=bound)[0].reshape(-1, 8)
        i, j, k = np.moveaxis(nodes, 2, 0)
        signed = np.minimum(distance, bound) * np.where(self.high[k, j, i], 1., -1.)
        fraction = (p - base)[:, None, :]
        f = np.where(_CORNERS, fraction, 1 - fraction)
        residual = np.full(len(points), cutoff, dtype=np.float64)
        residual[valid] = (signed * f.prod(axis=2)).sum(axis=1)
        grad = np.zeros_like(points)
        partials = []
        for a in range(3):
            other = f[:, :, (a+1) % 3] * f[:, :, (a+2) % 3]
            partials.append((signed * other) @ (2 * _CORNERS[:, a] - 1))
        grad[valid] = np.column_stack(partials) @ self.inverse
        return residual, grad

    def check_observability(self, points, normals):
        # A lattice approximation to a sphere can spuriously constrain rotation.
        # Independently require six observable modes from the source intensities.
        ijk = (points - self.origin) @ self.inverse.T
        valid = ((ijk >= 1) & (ijk <= self.shape - 2)).all(axis=1)
        q = ijk[valid]

        axis_spacing_mm = np.linalg.norm(self.linear, axis=0)
        s_max = float(np.max(axis_spacing_mm))
        vox_at_smax = float(np.clip(
            _OBS_SMOOTH_SIGMA_MM / s_max,
            _OBS_SMOOTH_SIGMA_VOX_MIN,
            _OBS_SMOOTH_SIGMA_VOX,
        ))
        sigma_phys_mm = vox_at_smax * s_max
        sigma_ijk = np.minimum(sigma_phys_mm / axis_spacing_mm, _OBS_SMOOTH_SIGMA_VOX_MAX)
        sigma_kji = tuple(float(s) for s in sigma_ijk[::-1])
        smooth = gaussian_filter(
            np.asarray(self.data, dtype=np.float64),
            sigma_kji,
            mode="nearest",
            truncate=_OBS_SMOOTH_TRUNCATE,
        )

        def sample(x):
            return map_coordinates(smooth, x.T[::-1], order=1, output=np.float64)

        indices = np.column_stack([sample(q + axis) - sample(q - axis) for axis in np.eye(3)])
        grad = indices @ self.inverse
        length = np.linalg.norm(grad, axis=1)
        scale = length.max() if len(length) else 0.
        keep = length > 1e-9 * scale if scale > 0 else length > 0
        if keep.sum() < MIN_IOS_POINTS:
            raise RegistrationError("Insufficient CBCT gradients")
        g = grad[keep] / length[keep, None]
        p = points[valid][keep]
        arm = p - p.mean(0)
        lever = float(np.sqrt(np.mean(np.einsum("ij,ij->i", arm, arm))))
        if not np.isfinite(lever) or lever <= 0:
            raise RegistrationError("Unobservable CBCT intensity gradients")
        j = np.column_stack((np.cross(arm, g) / lever, g))
        sv = np.linalg.svd(j, compute_uv=False)
        self.last_observability_ratio = float(sv[-1] / sv[0]) if sv[0] > 0 else 0.
        if not sv[0] > 0 or sv[-1] <= _OBS_MIN_SV_RATIO * sv[0]:
            raise RegistrationError("Unobservable CBCT intensity gradients")
        if normals is None:
            return None
        # AREG dual winding. Use a single sign for the whole scan.
        dots = np.einsum("ij,ij->i", normals[valid][keep], g)
        return float(max(np.mean(sign * dots >= reg._MIN_NORMAL_AGREEMENT) for sign in (1, -1)))


def _loss(residual, cutoff, delta):
    x = np.minimum(np.abs(residual), cutoff)
    y = np.minimum(x, delta)
    return float(y @ (x - 0.5 * y))


def _system(points, residual, grad, cutoff, delta, min_fraction, min_spread):
    active = (np.abs(residual) < cutoff) & (np.linalg.norm(grad, axis=1) > 1e-8)
    if active.sum() < MIN_IOS_POINTS or active.mean() < min_fraction:
        raise RegistrationError("Insufficient point-to-volume overlap")
    p, r, g = points[active], residual[active], grad[active]
    spread = _spread(p, min_spread)
    weights = delta / np.maximum(delta, np.abs(r))
    center = np.average(p, axis=0, weights=weights)
    jacobian = np.column_stack((np.cross(p - center, g), g))
    weighted = jacobian * np.sqrt(weights[:, None])
    step, _, rank, _ = np.linalg.lstsq(weighted, -np.sqrt(weights) * r, rcond=1e-6)
    if rank != 6 or not np.isfinite(step).all():
        raise RegistrationError("Unobservable 6-DOF point-to-volume system")
    return step, center, weighted.T @ weighted, spread, active


def _refine(points, pose, volume, cutoff, delta, min_fraction, min_spread, max_iterations):
    p = frames.apply(pose, points)
    residual, grad = volume.sample(p, cutoff)
    for iteration in range(1, max_iterations + 1):
        step, center, _, _, active = _system(
            p, residual, grad, cutoff, delta, min_fraction, min_spread)
        step /= max(1., np.linalg.norm(step[:3]) / reg._ICP_MAX_ROT_STEP_RAD,
                    np.linalg.norm(step[3:]) / cutoff)
        cost = _loss(residual, cutoff, delta)
        for attempt in range(14):
            rot = Rotation.from_rotvec(step[:3]).as_matrix()
            update = np.eye(4)
            update[:3, :3] = rot
            update[:3, 3] = center - rot @ center + step[3:]
            trial = _rigid(_rigid(update) @ pose)
            moved = frames.apply(trial, points)
            settled = reg._rms_distance(p[active], moved[active]) <= reg._ICP_SETTLED_SHIFT_MM
            if attempt == 0 and settled:
                return pose, iteration
            r, g = volume.sample(moved, cutoff)
            trial_cost = _loss(r, cutoff, delta)
            if trial_cost < cost:
                # At coarse levels a marginal gain means move to the next
                # resolution (BSP 140ed9d81). Only the full grid can settle a fit.
                marginal = cost - trial_cost <= 1e-4 * cost
                if settled or (cutoff > reg._ICP_FINAL_MAX_DIST_MM and marginal):
                    return pose, iteration
                pose, p, residual, grad = trial, moved, r, g
                break
            step *= 0.5
        else:
            raise RegistrationError("No descent for point-to-volume update")
    raise RegistrationError("Point-to-volume iteration limit reached without convergence")


def _fit_levels(points, pose, roi, origin, linear, fraction, spread, limit, iso):
    total = 0
    for factor, radius, huber in _LEVELS:
        if factor > 1 and min(roi.shape) < 4 * factor:
            continue
        level = _mean_level(roi, factor)
        if factor > 1 and not level.min() < iso <= level.max():
            # A small feature may vanish under block averaging.
            continue
        # Block centres are shifted by half a block minus half a voxel.
        offset = linear @ np.full(3, (factor - 1) / 2)
        volume = _DistanceField(level, iso, origin + offset, factor * linear)
        pose, count = _refine(points, pose, volume, radius, huber, fraction, spread, limit)
        total += count
    return pose, total, volume


def register_points_to_volume(
    points_ios_mm, volume_cbct, affine_lps_mm, init_T_lps_from_ios=None, *,
    iso_value, normals_ios=None, init_ios_mm=None, init_lps_mm=None,
    heldout_ios_mm=None, heldout_lps_mm=None,
    min_spread_ratio=0.1, min_inlier_fraction=0.4, max_iterations=60,
) -> PointToVolumeResult:
    """Fit an IOS surface to a CBCT iso level from a pose or paired coarse landmarks.

    Supply a scalar ndarray [k,j,i] and an IJK→LPS affine in mm. The final
    inlier RMS uses the 1 mm registration band. Fraction counts every distinct
    point including out-of-FOV points. Spread and support defaults follow
    registration_bsr_observed.json. They do not authorize clinical use.
    At least seven distinct samples are needed for an overdetermined 6-DOF fit.
    max_iterations applies per level. Optional IOS normals and held-out
    pairs only contribute to post-fit QC. Normal agreement is evaluated on
    inliers with measurable CBCT gradients, allowing either global winding.
    """
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            iso = reg._require_finite_float(iso_value, "iso_value")
            spread = reg._require_finite_float(min_spread_ratio, "min_spread_ratio")
            fraction = reg._require_finite_float(min_inlier_fraction, "min_inlier_fraction")
            limit = reg._require_strict_int(max_iterations, "max_iterations")
            if not (0 < spread <= 1 and 0 < fraction <= 1 and limit > 0):
                raise RegistrationError("Invalid support or iteration limits")
            points = _points(points_ios_mm, "points_ios_mm", 1)
            normals = None
            if normals_ios is not None:
                normals = _points(normals_ios, "normals_ios", 1)
                lengths = np.linalg.norm(normals, axis=1)
                if normals.shape != points.shape or np.any(lengths == 0):
                    raise RegistrationError("Expected one nonzero normal per IOS point")
                normals = normals / lengths[:, None]
            # Normals only break ties at exactly equal coordinates.
            order = np.lexsort(points.T if normals is None else (*normals.T, *points.T))
            order = order[distinct_point_mask(points[order])]
            if len(order) < MIN_IOS_POINTS:
                raise RegistrationError(f"Need at least {MIN_IOS_POINTS} distinct IOS points")
            points = points[order]
            if normals is not None:
                normals = normals[order]
            heldout = None
            if heldout_ios_mm is not None or heldout_lps_mm is not None:
                heldout = _pairs(heldout_ios_mm, heldout_lps_mm, "heldout", 1)
            affine = validate_voxel_affine(_array(affine_lps_mm, "affine_lps_mm"))
            pose = _initial(init_T_lps_from_ios, init_ios_mm, init_lps_mm, spread)
            roi, origin = _roi(volume_cbct, affine, frames.apply(pose, points), spread)
            pose, total, volume = _fit_levels(
                points, pose, roi, origin, affine[:3, :3], fraction, spread, limit, iso)

            # Re-evaluate every metric on the returned pose at native resolution.
            p = frames.apply(pose, points)
            _, radius, huber = _LEVELS[-1]
            residual, grad = volume.sample(p, radius)
            _, center, info, ratio, active = _system(p, residual, grad, radius, huber, fraction, spread)
            posed_normals = None if normals is None else normals[active] @ pose[:3, :3].T
            agreement = volume.check_observability(p[active], posed_normals)
            obs_ratio = float(volume.last_observability_ratio)
            if not np.isfinite(obs_ratio) or obs_ratio <= _OBS_MIN_SV_RATIO:
                raise RegistrationError("Unobservable CBCT intensity gradients")
            tre = None
            if heldout is not None:
                src, dst = heldout
                tre = reg._rms_distance(frames.apply(pose, src), dst)
            return PointToVolumeResult(
                T_lps_from_ios=pose, rms_mm=float(np.sqrt(np.mean(residual[active]**2))),
                inlier_fraction=float(active.mean()), heldout_tre_mm=tre,
                information_matrix=info, center_lps_mm=center, spread_ratio=ratio,
                iterations=total, normal_agreement_fraction=agreement,
                observability_ratio=obs_ratio,
            )
    except (GeometryError, frames.FrameError, ValueError, TypeError, FloatingPointError,
            OverflowError, np.linalg.LinAlgError) as exc:
        raise RegistrationError(f"Invalid point-to-volume fit: {exc}") from exc
