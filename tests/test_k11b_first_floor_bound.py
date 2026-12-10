"""K11b: protrusion upper bound past the FIRST sinus floor (analytic slab phantoms).

GT protrusion = L - (axial position of the first bone->non-bone transition from the crest).
Properties: ub >= GT (one-sided), finite; ordinary slab not wildly over; thin layer + cavity +
bone returns >= L - t_first_floor (the K11 total-certified bound is NOT enough there).
Synthetic parameters only, not clinical thresholds.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from ivn.geom.dicom_io import Volume
from ivn.sinus import (
    SinusError,
    implant_sinus_first_floor_protrusion_upper_bound_mm,
    implant_sinus_protrusion_upper_bound_mm,
)


def _grid(sp, extent=(30.0, 30.0, 40.0), z0=-6.0):
    shape = (int(extent[2] / sp[2]), int(extent[1] / sp[1]), int(extent[0] / sp[0]))
    aff = np.diag([sp[0], sp[1], sp[2], 1.0])
    aff[:3, 3] = [-extent[0] / 2, -extent[1] / 2, z0]
    vol = Volume(data=np.zeros(shape, np.float32), affine=aff, spacing=tuple(sp), series_uid="k11b")
    nk = shape[0]
    z = z0 + sp[2] * np.arange(nk)
    return vol, aff, z


def _bone_from_layers(sp, layers, tilt_deg=0.0, shift=0.0):
    vol, aff, z = _grid(sp)
    nk, nj, ni = vol.data.shape
    x = aff[0, 3] + sp[0] * np.arange(ni)
    th = math.radians(tilt_deg)
    s = z[:, None, None] * math.cos(th) + x[None, None, :] * math.sin(th) + shift
    bone = np.zeros(vol.data.shape, bool)
    for lo, hi in layers:
        bone |= (s >= lo) & (s <= hi)
    return vol, aff, bone


SPACINGS = [(0.3, 0.3, 0.3), (0.25, 0.25, 0.5), (0.5, 0.5, 0.5)]
L, R = 10.0, 2.0
CALL = dict(platform_lps=(0.0, 0.0, 0.0), axis_lps=(0.0, 0.0, 1.0), length_mm=L, radius_mm=R)


@pytest.mark.parametrize("sp", SPACINGS)
@pytest.mark.parametrize("shift", [0.0, 0.13, -0.11])
@pytest.mark.parametrize("layer", [0.25, 0.6, 0.9])
def test_thin_layer_cavity_bone_is_not_underestimated(sp, shift, layer):
    if layer < max(sp):
        pytest.skip("layer thinner than one voxel is invisible to the mask (assumption G)")
    # layer [0, layer], cavity (layer, layer+3), bone beyond, platform at the crest z = 0
    vol, aff, bone = _bone_from_layers(
        sp, [(shift, layer + shift), (layer + 3.0 + shift, 12.0 + shift)]
    )
    first_floor_t = layer + shift
    gt = L - first_floor_t
    ub = implant_sinus_first_floor_protrusion_upper_bound_mm(bone, vol, bone_affine=aff, **CALL)
    assert math.isfinite(ub)
    assert ub >= gt - 1e-9
    # the previous (total certified) bound is the one that fails here for fine grids
    try:
        old = implant_sinus_protrusion_upper_bound_mm(bone, vol, bone_affine=aff, **CALL)
    except SinusError:
        old = None
    assert old is None or old <= ub + 1e-9


@pytest.mark.parametrize("sp", SPACINGS)
@pytest.mark.parametrize("tilt", [0.0, 15.0, 30.0])
@pytest.mark.parametrize("floor", [5.0, 7.3])
def test_ordinary_slab_bound_one_sided_and_tight(sp, tilt, floor):
    vol, aff, bone = _bone_from_layers(sp, [(-6.0, floor)], tilt_deg=tilt)
    th = math.radians(tilt)
    # first floor along the vertical line at lateral offset dx: z = (floor - dx sin) / cos;
    # the cylinder edge (dx = +R) meets the floor first => exact GT of the whole implant.
    gt = L - (floor - R * math.sin(th)) / math.cos(th)
    ub = implant_sinus_first_floor_protrusion_upper_bound_mm(bone, vol, bone_affine=aff, **CALL)
    rho = 0.5 * math.sqrt(sum(x * x for x in sp))
    assert ub >= gt - 1e-9
    # analytic overshoot: 4 rho (blocked cell layers at the floor) + rho tan(tilt) * 2 (padded radius)
    assert ub <= gt + 4.0 * rho + 2.0 * rho * math.tan(th) + 1e-6


def test_air_above_crest_and_inside_bone_platform():
    sp = (0.3, 0.3, 0.3)
    vol, aff, bone = _bone_from_layers(sp, [(2.0, 8.0)])  # platform 2 mm above crest, floor z=8
    ub = implant_sinus_first_floor_protrusion_upper_bound_mm(bone, vol, bone_affine=aff, **CALL)
    # K11h: platform in a mixed (crest) cell -> L (fail closed) is allowed; never below the truth.
    assert ub >= L - 8.0 - 1e-9 and ub <= L + 1e-9
    vol, aff, bone = _bone_from_layers(sp, [(-6.0, 6.0)])  # platform 6 mm inside bone
    ub2 = implant_sinus_first_floor_protrusion_upper_bound_mm(bone, vol, bone_affine=aff, **CALL)
    assert L - 6.0 - 1e-9 <= ub2 <= L - 6.0 + 1.5


def test_failure_modes_fail_closed():
    sp = (0.3, 0.3, 0.3)
    vol, aff, bone = _bone_from_layers(sp, [(5.0, 5.2)])  # bone thinner than a cell
    with pytest.raises(SinusError):
        implant_sinus_first_floor_protrusion_upper_bound_mm(bone, vol, bone_affine=aff, **CALL)
    vol, aff, bone = _bone_from_layers(sp, [(-6.0, 6.0)])
    with pytest.raises(SinusError):
        implant_sinus_first_floor_protrusion_upper_bound_mm(
            bone, vol, bone_affine=aff, **{**CALL, "platform_lps": (14.5, 0.0, 0.0)}
        )
    with pytest.raises(SinusError):
        implant_sinus_first_floor_protrusion_upper_bound_mm(
            bone, vol, bone_affine=aff, **{**CALL, "axis_lps": (0.0, 0.0, 2.0)}
        )


@pytest.mark.parametrize("sp,layer", [((0.5, 0.5, 0.5), (0.1, 0.7)), ((0.3, 0.3, 0.3), (0.05, 0.4))])
def test_uncertifiable_leading_layer_falls_back_to_full_length(sp, layer):
    # layer too thin to certify (1-2 voxel centres), then a cavity, then thick bone: the first
    # floor sits inside the uncertified span => t_c = 0, bound = L >= L - t_first_floor.
    vol, aff, bone = _bone_from_layers(sp, [layer, (4.0, 12.0)])
    ub = implant_sinus_first_floor_protrusion_upper_bound_mm(bone, vol, bone_affine=aff, **CALL)
    assert ub == pytest.approx(L)
    assert ub >= L - layer[1]


# --- F1 regression (K11bR): cavity of 1-2 voxels between an uncertifiable outer layer and bone ---
def _first_floor_gt_tilted(layer_top, tilt):
    # lines at lateral offset dx start at s0 = dx sin(tilt); a line starting inside the first layer
    # (s0 <= layer_top) leaves it at z = (layer_top - s0) / cos; the largest such dx is
    # min(R, layer_top / sin) => the first floor of the whole cylinder is the minimum of those.
    th = math.radians(tilt)
    s0 = min(R * math.sin(th), layer_top)
    return L - (layer_top - s0) / math.cos(th)


@pytest.mark.parametrize("sp", SPACINGS + [(0.3, 0.25, 0.4), (0.25, 0.25, 1.0)])
@pytest.mark.parametrize("cav_vox", [1.0, 1.5, 2.0])
@pytest.mark.parametrize("tilt", [0.0, 15.0, 30.0])
@pytest.mark.parametrize("layer", [0.5, 1.4])
def test_cavity_of_one_to_two_voxels_not_underestimated(sp, cav_vox, tilt, layer):
    cav = cav_vox * max(sp)
    if layer < max(sp):
        pytest.skip("layer thinner than one voxel is invisible (assumption G)")
    # generic sub-voxel shift: a cavity exactly one voxel thick aligned to the lattice contains no
    # centre at all (invisible to any mask, assumption G)
    vol, aff, bone = _bone_from_layers(
        sp, [(0.0, layer), (layer + cav, 12.0)], tilt_deg=tilt, shift=0.137
    )
    gt = _first_floor_gt_tilted(layer - 0.137, tilt)  # slab shifted by -0.137 along s
    ub = implant_sinus_first_floor_protrusion_upper_bound_mm(bone, vol, bone_affine=aff, **CALL)
    assert ub >= gt - 1e-9


def _fuzz_case(seed, rotate, mincav_vox, extent=24.0):
    """Randomised version (rotated/anisotropic grid, tilted slabs, 1-2 bone layers + cavity,
    oblique/offset implant axis). GT = first floor over dense lines on the cylinder."""
    from tests.test_k11b_fuzz_support import fuzz_run  # local helper module

    return fuzz_run(seed, rotate, mincav_vox, extent)


@pytest.mark.parametrize("rotate,mincav,seed", [
    (1, 1.0, 85), (1, 1.0, 282), (0, 0.5, 20), (0, 0.5, 55), (0, 0.5, 107), (0, 0.5, 129),
    (0, 0.5, 155), (0, 0.5, 246), (0, 0.5, 277), (1, 1.0, 5), (0, 1.0, 7), (1, 0.5, 11),
])
def test_fuzz_seeds_never_below_ground_truth(rotate, mincav, seed):
    status, ub, gt, _ = _fuzz_case(seed, rotate, mincav)
    if status == "err":
        return  # fail-closed path
    assert ub >= gt - 1e-6, (seed, ub, gt)


# --- F4 regression (K11bR2): closed lateral pocket between probe lines, near the crest ---
@pytest.mark.parametrize("depth", [1.0, 1.5, 2.0, 3.0, 5.0])
@pytest.mark.parametrize("off", [0.0, 0.6, 1.2, 2.0, 2.8])
@pytest.mark.parametrize("tilt", [0.0, 20.0, 40.0])
@pytest.mark.parametrize("radius", [2.0, 2.5, 3.5])
def test_lateral_pocket_not_underestimated(depth, off, tilt, radius):
    sp = 0.3
    n = int(32 / sp)
    aff = np.diag([sp, sp, sp, 1.0])
    aff[:3, 3] = -n * sp / 2
    vol = Volume(data=np.zeros((n, n, n), np.float32), affine=aff, spacing=(sp,) * 3, series_uid="q")
    K, J, I = np.meshgrid(*(np.arange(n),) * 3, indexing="ij")
    P = np.stack([I, J, K], -1).reshape(-1, 3) * sp + aff[:3, 3]
    th = math.radians(tilt)
    nrm = np.array([math.sin(th), 0.0, math.cos(th)])
    pc = np.array([off, 0.0, depth])
    pr = 0.8
    bone = (((P @ nrm) >= 0.0) & (np.linalg.norm(P - pc, axis=1) >= pr)).reshape(n, n, n)
    Lm = 9.0
    ub = implant_sinus_first_floor_protrusion_upper_bound_mm(
        bone, vol, platform_lps=(0.0, 0.0, 0.0), axis_lps=(0.0, 0.0, 1.0),
        length_mm=Lm, radius_mm=radius, bone_affine=aff,
    )
    # GT: dense lines on the cylinder, first bone run end (pocket reached first when it lies on a line)
    ts = np.linspace(0.0, Lm, 901)
    gt = 0.0
    for rr in np.linspace(0.0, radius, 6):
        for a in (np.linspace(0, 2 * np.pi, 48, endpoint=False) if rr > 0 else [0.0]):
            pts = np.stack([rr * np.cos(a) + 0 * ts, rr * np.sin(a) + 0 * ts, ts], 1)
            b = ((pts @ nrm) >= 0.0) & (np.linalg.norm(pts - pc, axis=1) >= pr)
            idx = np.flatnonzero(b)
            if idx.size == 0:
                g = Lm
            else:
                j = int(idx[0])
                while j < len(b) and b[j]:
                    j += 1
                g = Lm - ts[j] if j < len(b) else 0.0
            gt = max(gt, g)
    assert ub >= gt - 1e-6, (ub, gt)


def test_pocket_fuzz_seeds_no_violation():
    from tests.test_k11b_fuzz_support import pocket_cases

    for seed in (1, 2):
        for ub, gt, thin in pocket_cases(seed, 120):
            if thin:
                continue  # bone roof thinner than one voxel above the pocket: assumption G
            assert ub is None or ub >= gt - 1e-6, (seed, ub, gt)


# --- K11c regressions (external audit counterexamples) ---
def test_k11c_step_edge_between_lines_not_underestimated():
    """Bone starts at z=0 for x<0.25 and z=1 elsewhere (1 mm grid); the axis (0.1,0,sqrt(.99))
    crosses the step wall at x=0.25: a ray through (0.25,0,0.5) leaves bone at t~0.52, so
    GT >= 8.4775. Probe lines 0.5 mm apart missed it (bound 0.0)."""
    n = 32
    aff = np.diag([1.0, 1.0, 1.0, 1.0])
    aff[:3, 3] = [-15.25, -15.0, -10.5]
    vol = Volume(data=np.zeros((n, n, n), np.float32), affine=aff, spacing=(1.0,) * 3, series_uid="k11c")
    K, J, I = np.meshgrid(*(np.arange(n),) * 3, indexing="ij")
    P = np.stack([I, J, K], -1).reshape(-1, 3) * 1.0 + aff[:3, 3]
    bone = np.where(P[:, 0] < 0.25, P[:, 2] >= 0.0, P[:, 2] >= 1.0).reshape(n, n, n)
    ax = (0.1, 0.0, math.sqrt(0.99))
    ub = implant_sinus_first_floor_protrusion_upper_bound_mm(
        bone, vol, platform_lps=(0.0, 0.0, 0.0), axis_lps=ax, length_mm=9.0, radius_mm=2.0, bone_affine=aff
    )
    assert ub >= 8.4775 - 1e-9


def test_k11c_rbh_lower_bound_not_skipping_a_one_voxel_hole():
    """1 mm grid, bone z=0..6 except voxel (0,0,1) (in the sinus mask). Ray from (0.49,0.49,0):
    the mask sees the hole, the interpolated display trace jumps over it and the old lower bound
    picked the later run [2,6] (~4 mm) although continuous bone is 1 mm long."""
    from ivn.sinus import residual_bone_height

    n = 12
    aff = np.diag([1.0, 1.0, 1.0, 1.0])
    aff[:3, 3] = [-5.0, -5.0, -3.0]
    vol = Volume(data=np.zeros((n, n, n), np.float32), affine=aff, spacing=(1.0,) * 3, series_uid="k11c")
    for hole in ((0, 0, 1), (1, 1, 1)):
        bone = np.zeros((n, n, n), bool)
        sinus = np.zeros((n, n, n), bool)
        bone[3:10, :, :] = True
        hk = (hole[2] + 3, hole[1] + 5, hole[0] + 5)
        bone[hk] = False
        sinus[hk] = True
        sinus[10:, :, :] = True
        res = residual_bone_height(
            bone, sinus, vol, site_lps=(0.49, 0.49, 0.0), axis_lps=(0.0, 0.0, 1.0),
            error_budget_mm=0.0, bone_affine=aff, sinus_affine=aff,
        )
        assert res.rbh_lower_bound_mm is None or res.rbh_lower_bound_mm <= 1.0 + 1e-6


def test_k11c_gt_oracle_uses_cylinder_edge():
    """Slab floor z=4, axis (0.28,0,0.96) normalised, L=9, r=2, platform at the origin:
    true first floor over the cylinder cross-section (perpendicular to the AXIS) is 5.417 mm,
    the old oracle (offsets perpendicular to the slab normal) gave 4.833."""
    ax = np.array([0.28, 0.0, 0.96])
    ax /= np.linalg.norm(ax)
    h2 = np.array([0.0, 1.0, 0.0])
    ua = np.cross(ax, h2)
    ua /= np.linalg.norm(ua)
    va = np.cross(ax, ua)
    best = 0.0
    for rr in np.linspace(0.0, 2.0, 21):
        for a in np.linspace(0, 2 * np.pi, 360, endpoint=False):
            off = rr * (math.cos(a) * ua + math.sin(a) * va)
            best = max(best, 9.0 - (4.0 - off[2]) / ax[2])
    assert best == pytest.approx(5.417, abs=2e-3)
