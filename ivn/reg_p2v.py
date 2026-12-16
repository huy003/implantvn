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
    metal_artifact_fraction: float = 0.0
    robust_weight_mode: str = "huber"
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

    def __init__(self, data, iso, origin, linear, *, exclude_tree=None, exclude_radius=0.0):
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
        all_crossings = np.concatenate(crossings)
        if exclude_tree is not None and exclude_radius > 0.0:
            d_ex = exclude_tree.query(all_crossings + self.origin, distance_upper_bound=exclude_radius)[0]
            clean = all_crossings[~np.isfinite(d_ex)]
            if len(clean) < MIN_IOS_POINTS:
                raise RegistrationError("Insufficient non-metal CBCT iso crossings")
            all_crossings = clean
        self.tree = cKDTree(all_crossings)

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

    def check_observability(self, points, normals, *, data_override=None):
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
        src_data = self.data if data_override is None else data_override
        smooth = gaussian_filter(
            np.asarray(src_data, dtype=np.float64),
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


_VALID_ROBUST_WEIGHT_MODES = ("huber", "metal_tukey")
_DEFAULT_METAL_CLIP_PERCENTILE = 85.0
_METAL_BAND_MAX_DIST_MM = 3.5


def _probe_stencil_ijk(linear, radius_mm):
    spacing = np.linalg.norm(linear, axis=0)
    rad = np.minimum(np.ceil(radius_mm / np.maximum(spacing, 1e-6)).astype(int), 3)
    grid = np.mgrid[-rad[0]:rad[0] + 1, -rad[1]:rad[1] + 1, -rad[2]:rad[2] + 1].reshape(3, -1).T.astype(np.float64)
    phys = np.linalg.norm(grid @ linear.T, axis=1)
    keep = phys <= radius_mm + 1e-9
    return grid[keep] if np.any(keep) else np.zeros((1, 3), dtype=np.float64)


def _local_peak_intensities(roi, origin, linear, points_lps):
    inv_lin = np.linalg.inv(linear)
    ijk = (points_lps - origin) @ inv_lin.T
    shape = np.array(roi.shape[::-1], dtype=np.float64)
    valid = ((ijk >= 0.0) & (ijk <= shape - 1.0)).all(axis=1)
    if not np.any(valid):
        return np.empty(0, dtype=np.float64), valid
    offsets = _probe_stencil_ijk(linear, float(reg._ENAMEL_PROBE_RADIUS_MM))
    q = ijk[valid][:, None, :] + offsets[None, :, :]
    q = np.clip(q, 0.0, shape - 1.0)
    vals = map_coordinates(
        np.asarray(roi, dtype=np.float64),
        q.reshape(-1, 3).T[::-1],
        order=1,
        mode="nearest",
        output=np.float64,
    ).reshape(int(valid.sum()), len(offsets))
    return np.max(vals, axis=1), valid


def _detect_metal_tree(
    roi,
    origin,
    linear,
    iso,
    reference_points_lps,
    clip_pct=_DEFAULT_METAL_CLIP_PERCENTILE,
    *,
    base_df=None,
    cached_tree=None,
    cached_thr=None,
):
    """Affine-intensity-invariant (a*I + b, a > 0) & SE(3)-invariant CBCT metal detector + ROI hard-tissue cap."""
    raw_df = _DistanceField(roi, iso, origin, linear) if base_df is None else base_df
    res0, _ = raw_df.sample(reference_points_lps, _METAL_BAND_MAX_DIST_MM)
    near_pts = reference_points_lps[np.abs(res0) < _METAL_BAND_MAX_DIST_MM]
    if len(near_pts) < MIN_IOS_POINTS:
        near_pts = reference_points_lps
    peaks, _ = _local_peak_intensities(roi, origin, linear, near_pts)
    above = peaks[peaks >= iso]
    if above.size >= MIN_IOS_POINTS:
        sample_above = above
    else:
        sample_above = np.asarray(roi[roi >= iso], dtype=np.float64).ravel()
    if sample_above.size < MIN_IOS_POINTS:
        return None, 0.0, float("inf"), float("inf"), raw_df
    pct_cap = float(np.percentile(sample_above, clip_pct))
    bulk = sample_above[sample_above <= pct_cap]
    if bulk.size < MIN_IOS_POINTS:
        bulk = sample_above
    med_bulk = float(np.median(bulk))
    mad_bulk = float(np.median(np.abs(bulk - med_bulk)))
    mad_scaled = 1.4826 * mad_bulk
    scale_bulk = max(abs(med_bulk - iso), mad_scaled)
    if scale_bulk <= 1e-12:
        return None, 0.0, float("inf"), float("inf"), raw_df
    metal_thr = med_bulk + 3.0 * scale_bulk
    obs_cap = min(metal_thr, max(med_bulk + 1.5 * mad_scaled, iso + 0.5 * scale_bulk))
    # Only build surface-exclusion tree when genuine spikes touch near-surface IOS probes (ignores exterior r^2 fields),
    # while ALWAYS returning finite obs_cap/metal_thr to clamp detached metal blobs across the entire ROI.
    if above.size < MIN_IOS_POINTS or float(np.mean(peaks >= metal_thr)) <= 0.0:
        return None, 0.0, metal_thr, obs_cap, raw_df
    metal_mask = roi >= metal_thr
    if not np.any(metal_mask):
        return None, 0.0, metal_thr, obs_cap, raw_df
    voxel_diag = float(np.linalg.norm(linear, ord="fro"))
    halo_mm = max(1.5 * float(reg._METAL_HALO_MM), 1.8 * voxel_diag)
    if (
        cached_tree is not None
        and cached_thr is not None
        and abs(metal_thr - cached_thr) <= 1e-6 * scale_bulk
    ):
        return cached_tree, halo_mm, metal_thr, obs_cap, raw_df
    metal_kji = np.argwhere(metal_mask)
    metal_xyz = origin + metal_kji[:, ::-1].astype(np.float64) @ linear.T
    return cKDTree(metal_xyz), halo_mm, metal_thr, obs_cap, raw_df


def _metal_point_weights(points_lps, metal_tree, halo_mm):
    if metal_tree is None or halo_mm <= 0.0:
        return np.ones(len(points_lps), dtype=np.float64)
    d_m = metal_tree.query(points_lps, distance_upper_bound=2.0 * halo_mm)[0]
    w_m = np.ones(len(points_lps), dtype=np.float64)
    core = d_m <= halo_mm
    w_m[core] = 0.0
    ramp = (~core) & np.isfinite(d_m)
    if np.any(ramp):
        u = (d_m[ramp] - halo_mm) / halo_mm
        w_m[ramp] = u * u * (3.0 - 2.0 * u)
    return w_m


def _estimate_metal_artifact_fraction(
    roi, origin, linear, posed_points, iso, clip_pct=_DEFAULT_METAL_CLIP_PERCENTILE, *, base_df=None
):
    if len(posed_points) == 0:
        return 0.0
    metal_tree, halo_mm, _, _, _ = _detect_metal_tree(
        roi, origin, linear, iso, posed_points, clip_pct, base_df=base_df
    )
    if metal_tree is None:
        return 0.0
    d_m = metal_tree.query(posed_points, distance_upper_bound=halo_mm)[0]
    return float(np.mean(np.isfinite(d_m)))


def _loss_metal_tukey(residual, metal_w, cutoff, delta, tukey_c):
    abs_r = np.abs(residual)
    if tukey_c is None:
        x = np.minimum(abs_r, cutoff)
        y = np.minimum(x, delta)
        return float((metal_w * y) @ (x - 0.5 * y))
    u2 = np.minimum((abs_r / tukey_c) ** 2, 1.0)
    rho = (tukey_c * tukey_c / 6.0) * (1.0 - (1.0 - u2) ** 3)
    return float(metal_w @ rho)


def _system_metal_tukey(points, residual, grad, metal_w, cutoff, delta, min_fraction, min_spread, use_tukey):
    grad_ok = np.linalg.norm(grad, axis=1) > 1e-8
    non_metal = metal_w > 0.5
    if non_metal.sum() < MIN_IOS_POINTS or non_metal.mean() < 0.50:
        raise RegistrationError("Insufficient point-to-volume overlap")
    clean_inliers = (np.abs(residual) < cutoff) & grad_ok & non_metal
    if clean_inliers.sum() < MIN_IOS_POINTS or (clean_inliers.sum() / float(non_metal.sum())) < min_fraction:
        raise RegistrationError("Insufficient point-to-volume overlap")
    active = (np.abs(residual) < cutoff) & grad_ok & (metal_w > 1e-6)
    p, r, g, mw = points[active], residual[active], grad[active], metal_w[active]

    tukey_c = None
    if use_tukey:
        r_clean = residual[clean_inliers]
        sigma_r = 1.4826 * float(np.median(np.abs(r_clean)))
        tukey_c = float(np.clip(4.685 * max(sigma_r, delta), 3.0 * delta, cutoff))
        u2 = (r / tukey_c) ** 2
        w_res = np.where(u2 < 1.0, (1.0 - u2) ** 2, 0.0)
    else:
        w_res = delta / np.maximum(delta, np.abs(r))

    weights = mw * w_res
    pos_w = weights > 1e-9
    if pos_w.sum() < MIN_IOS_POINTS:
        raise RegistrationError("Insufficient point-to-volume overlap")
    spread = _spread(p[pos_w], min_spread)
    center = np.average(p, axis=0, weights=weights)
    jacobian = np.column_stack((np.cross(p - center, g), g))
    weighted = jacobian * np.sqrt(weights[:, None])
    step, _, rank, _ = np.linalg.lstsq(weighted, -np.sqrt(weights) * r, rcond=1e-6)
    if rank != 6 or not np.isfinite(step).all():
        raise RegistrationError("Unobservable 6-DOF point-to-volume system")
    trusted = np.zeros(len(points), dtype=bool)
    trusted[active] = pos_w & (mw > 0.5)
    if trusted.sum() < MIN_IOS_POINTS:
        raise RegistrationError("Insufficient point-to-volume overlap")
    return step, center, weighted.T @ weighted, spread, trusted, tukey_c


def _refine_metal_tukey(
    points, pose, volume, metal_tree, halo_mm, cutoff, delta, min_fraction, min_spread, max_iterations, use_tukey
):
    p = frames.apply(pose, points)
    residual, grad = volume.sample(p, cutoff)
    for iteration in range(1, max_iterations + 1):
        metal_w = _metal_point_weights(p, metal_tree, halo_mm)
        step, center, _, _, trusted, tukey_c = _system_metal_tukey(
            p, residual, grad, metal_w, cutoff, delta, min_fraction, min_spread, use_tukey
        )
        step /= max(1., np.linalg.norm(step[:3]) / reg._ICP_MAX_ROT_STEP_RAD,
                    np.linalg.norm(step[3:]) / cutoff)
        cost = _loss_metal_tukey(residual, metal_w, cutoff, delta, tukey_c)
        for attempt in range(14):
            rot = Rotation.from_rotvec(step[:3]).as_matrix()
            update = np.eye(4)
            update[:3, :3] = rot
            update[:3, 3] = center - rot @ center + step[3:]
            trial = _rigid(_rigid(update) @ pose)
            moved = frames.apply(trial, points)
            shift_rms = reg._rms_distance(p[trusted], moved[trusted])
            settled = shift_rms <= reg._ICP_SETTLED_SHIFT_MM
            if attempt == 0 and settled:
                return pose, iteration
            r, g = volume.sample(moved, cutoff)
            trial_cost = _loss_metal_tukey(r, metal_w, cutoff, delta, tukey_c)
            if trial_cost < cost:
                marginal = cost - trial_cost <= 1e-4 * max(cost, 1e-15)
                if settled or (cutoff > reg._ICP_FINAL_MAX_DIST_MM and marginal):
                    return pose, iteration
                pose, p, residual, grad = trial, moved, r, g
                break
            if shift_rms <= 0.1 * reg._ICP_SETTLED_SHIFT_MM:
                return pose, iteration
            step *= 0.5
        else:
            raise RegistrationError("No descent for point-to-volume update")
    raise RegistrationError("Point-to-volume iteration limit reached without convergence")


def _fit_levels_metal_tukey(points, pose, roi, origin, linear, fraction, spread, limit, iso, clip_pct):
    base_df = _DistanceField(roi, iso, origin, linear)
    voxel_diag = float(np.linalg.norm(linear, ord="fro"))
    total = 0
    volume = None
    metal_tree = None
    halo_mm = 0.0
    metal_thr = float("inf")
    obs_cap = float("inf")
    cached_tree = None
    cached_thr = None

    for factor, radius, huber in _LEVELS:
        # Refresh metal_tree & ROI hard-tissue ceiling at the current pose before every pyramid level (fixes P2-1)
        metal_tree, halo_mm, metal_thr, obs_cap, _ = _detect_metal_tree(
            roi,
            origin,
            linear,
            iso,
            frames.apply(pose, points),
            clip_pct,
            base_df=base_df,
            cached_tree=cached_tree,
            cached_thr=cached_thr,
        )
        if metal_tree is not None:
            cached_tree = metal_tree
            cached_thr = metal_thr
        roi_pyr = np.minimum(roi, obs_cap) if np.isfinite(obs_cap) else roi
        if factor > 1 and min(roi_pyr.shape) < 4 * factor:
            continue
        level = _mean_level(roi_pyr if factor > 1 else roi, factor)
        if factor > 1 and not level.min() < iso <= level.max():
            continue
        if factor == 1 and metal_tree is None:
            volume = base_df
        else:
            offset = linear @ np.full(3, (factor - 1) / 2)
            halo_lvl = (halo_mm + 0.5 * (factor - 1) * voxel_diag) if metal_tree is not None else 0.0
            volume = _DistanceField(
                level,
                iso,
                origin + offset,
                factor * linear,
                exclude_tree=metal_tree,
                exclude_radius=halo_lvl,
            )
        use_tukey = factor <= 2
        pose, count = _refine_metal_tukey(
            points, pose, volume, metal_tree, halo_mm, radius, huber, fraction, spread, limit, use_tukey
        )
        total += count

    if volume is None:
        raise RegistrationError("No iso crossing in CBCT ROI")

    # Final post-convergence refresh at native resolution so metal_tree/metal_artifact_fraction reflect final pose
    prev_tree = metal_tree
    metal_tree, halo_mm, metal_thr, obs_cap, _ = _detect_metal_tree(
        roi,
        origin,
        linear,
        iso,
        frames.apply(pose, points),
        clip_pct,
        base_df=base_df,
        cached_tree=cached_tree,
        cached_thr=cached_thr,
    )
    if metal_tree is not None and metal_tree is not prev_tree:
        _, radius_f, huber_f = _LEVELS[-1]
        volume = _DistanceField(
            roi, iso, origin, linear, exclude_tree=metal_tree, exclude_radius=halo_mm
        )
        pose, count_f = _refine_metal_tukey(
            points, pose, volume, metal_tree, halo_mm, radius_f, huber_f, fraction, spread, limit, True
        )
        total += count_f
        refreshed_tree, halo_mm, metal_thr, obs_cap, _ = _detect_metal_tree(
            roi,
            origin,
            linear,
            iso,
            frames.apply(pose, points),
            clip_pct,
            base_df=base_df,
            cached_tree=metal_tree,
            cached_thr=metal_thr,
        )
        if refreshed_tree is None:
            metal_tree = None
            volume = base_df
        elif refreshed_tree is not metal_tree:
            metal_tree = refreshed_tree
            volume = _DistanceField(
                roi, iso, origin, linear, exclude_tree=metal_tree, exclude_radius=halo_mm
            )
    elif metal_tree is None:
        volume = base_df

    return pose, total, volume, metal_tree, halo_mm, metal_thr, obs_cap


def register_points_to_volume(
    points_ios_mm, volume_cbct, affine_lps_mm, init_T_lps_from_ios=None, *,
    iso_value, normals_ios=None, init_ios_mm=None, init_lps_mm=None,
    heldout_ios_mm=None, heldout_lps_mm=None,
    min_spread_ratio=0.1, min_inlier_fraction=0.4, max_iterations=60,
    robust_metal_clip_percentile=None, robust_weight_mode="huber",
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
    Default ``robust_weight_mode="huber"`` (with ``robust_metal_clip_percentile=None``)
    preserves exact bit-for-bit backward compatibility; ``robust_weight_mode="metal_tukey"``
    or setting ``robust_metal_clip_percentile`` (in ``(50, 100)``) activates
    CBCT metal-artifact attenuation + redescending Tukey-Huber IRLS.
    """
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            iso = reg._require_finite_float(iso_value, "iso_value")
            spread = reg._require_finite_float(min_spread_ratio, "min_spread_ratio")
            fraction = reg._require_finite_float(min_inlier_fraction, "min_inlier_fraction")
            limit = reg._require_strict_int(max_iterations, "max_iterations")
            if not (0 < spread <= 1 and 0 < fraction <= 1 and limit > 0):
                raise RegistrationError("Invalid support or iteration limits")
            if type(robust_weight_mode) is not str or robust_weight_mode not in _VALID_ROBUST_WEIGHT_MODES:
                raise RegistrationError("Invalid robust_weight_mode")
            clip_pct = _DEFAULT_METAL_CLIP_PERCENTILE
            if robust_metal_clip_percentile is not None:
                clip_pct = reg._require_finite_float(robust_metal_clip_percentile, "robust_metal_clip_percentile")
                if not (50.0 < clip_pct < 100.0):
                    raise RegistrationError("robust_metal_clip_percentile must lie in (50, 100)")
            effective_mode = (
                "metal_tukey"
                if (robust_weight_mode == "metal_tukey" or robust_metal_clip_percentile is not None)
                else "huber"
            )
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

            if effective_mode == "huber":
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
                metal_frac = _estimate_metal_artifact_fraction(
                    roi, origin, affine[:3, :3], p, iso, base_df=volume
                )
            else:
                pose, total, volume, metal_tree, halo_mm, metal_thr, obs_cap = _fit_levels_metal_tukey(
                    points, pose, roi, origin, affine[:3, :3], fraction, spread, limit, iso, clip_pct)

                p = frames.apply(pose, points)
                _, radius, huber = _LEVELS[-1]
                residual, grad = volume.sample(p, radius)
                metal_w = _metal_point_weights(p, metal_tree, halo_mm)
                _, center, info, ratio, active, _ = _system_metal_tukey(
                    p, residual, grad, metal_w, radius, huber, fraction, spread, True)
                posed_normals = None if normals is None else normals[active] @ pose[:3, :3].T
                # Always clamp the entire ROI to the non-metal hard-tissue ceiling before check_observability
                # so detached +10000..+15000 GV metal blobs (e.g. 2.2-3.2 mm off surface) cannot tilt Gaussian gradients.
                obs_roi = np.minimum(roi, obs_cap) if np.isfinite(obs_cap) else roi
                agreement = volume.check_observability(p[active], posed_normals, data_override=obs_roi)
                obs_ratio = float(volume.last_observability_ratio)
                if not np.isfinite(obs_ratio) or obs_ratio <= _OBS_MIN_SV_RATIO:
                    raise RegistrationError("Unobservable CBCT intensity gradients")
                if metal_tree is None:
                    metal_frac = 0.0
                else:
                    d_m = metal_tree.query(p, distance_upper_bound=halo_mm)[0]
                    metal_frac = float(np.mean(np.isfinite(d_m)))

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
                metal_artifact_fraction=metal_frac,
                robust_weight_mode=effective_mode,
            )
    except (GeometryError, frames.FrameError, ValueError, TypeError, FloatingPointError,
            OverflowError, np.linalg.LinAlgError) as exc:
        raise RegistrationError(f"Invalid point-to-volume fit: {exc}") from exc
