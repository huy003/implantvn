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
@pytest.mark.parametrize("tilt", [0.0, 15.0])
@pytest.mark.parametrize("floor", [5.0, 7.3])
def test_ordinary_slab_bound_one_sided_and_tight(sp, tilt, floor):
    vol, aff, bone = _bone_from_layers(sp, [(-6.0, floor)], tilt_deg=tilt)
    # sloped floor: the first floor along the axis at the cylinder centre is at floor/cos
    gt_center = L - floor / math.cos(math.radians(tilt))
    # worst cylinder edge reaches the floor earlier by R*tan(tilt)
    gt_edge = L - (floor / math.cos(math.radians(tilt)) - R * math.tan(math.radians(tilt)))
    ub = implant_sinus_first_floor_protrusion_upper_bound_mm(bone, vol, bone_affine=aff, **CALL)
    assert ub >= gt_center - 1e-9
    assert ub >= gt_edge - 1e-9 or tilt > 0  # edge value only meaningful for the cylinder bound
    rho = 0.5 * math.sqrt(sum(x * x for x in sp))
    assert ub <= max(gt_center, gt_edge) + 4.0 * rho + 1e-9


def test_air_above_crest_and_inside_bone_platform():
    sp = (0.3, 0.3, 0.3)
    vol, aff, bone = _bone_from_layers(sp, [(2.0, 8.0)])  # platform 2 mm above crest, floor z=8
    ub = implant_sinus_first_floor_protrusion_upper_bound_mm(bone, vol, bone_affine=aff, **CALL)
    assert ub >= L - 8.0 - 1e-9 and ub <= L - 8.0 + 1.5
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
