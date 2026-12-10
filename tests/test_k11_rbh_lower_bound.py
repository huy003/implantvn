"""K11: proven lower bound on residual bone height (analytic slab phantoms).

GT = known slab thickness along the measurement axis. Properties asserted:
``rbh_lower_bound_mm <= GT`` (one-sided), finite, ``<= rbh_mm``, and the shortfall is
bounded by a finite multiple of the voxel diagonal; the legacy display ``rbh_mm`` is pinned
to exceed GT in a known case (regression of the K11 finding).
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from ivn.geom.dicom_io import Volume
from ivn.sinus import (
    ResidualBoneHeightResult,
    SinusError,
    implant_sinus_protrusion_upper_bound_mm,
    residual_bone_height,
)


def _grid(sp, off=(0.0, 0.0, 0.0), extent=(24.0, 24.0, 40.0)):
    shape = (int(extent[2] / sp[2]) + 1, int(extent[1] / sp[1]), int(extent[0] / sp[0]))
    aff = np.diag([sp[0], sp[1], sp[2], 1.0])
    aff[:3, 3] = [-shape[2] * sp[0] / 2 + off[0], -shape[1] * sp[1] / 2 + off[1], off[2]]
    vol = Volume(data=np.zeros(shape, np.float32), affine=aff, spacing=tuple(sp), series_uid="k11")
    nk, nj, ni = shape
    K, J, I = np.meshgrid(np.arange(nk), np.arange(nj), np.arange(ni), indexing="ij")
    xyz = vol.index_to_lps(np.stack([I, J, K], -1).reshape(-1, 3).astype(float)).reshape(
        nk, nj, ni, 3
    )
    return vol, aff, xyz


def _slab(sp, tilt_deg, crest, thick, kind="flat", off=(0.0, 0.0, 0.0)):
    vol, aff, X = _grid(sp, off)
    th = math.radians(tilt_deg)
    n = np.array([math.sin(th), 0.0, math.cos(th)])
    s = X @ n
    if kind == "flat":
        bone = (s >= crest) & (s <= crest + thick)
        sinus = (s > crest + thick) & (s < crest + thick + 6.0)
    else:  # dome-shaped sinus floor: spherical cavity tangent to the slab top
        rr = 6.0
        d = np.linalg.norm(X - n * (crest + thick + rr), axis=-1)
        bone = (s >= crest) & (d >= rr)
        sinus = d < rr
    res = residual_bone_height(
        bone, sinus, vol,
        site_lps=tuple(n * (crest - 1.0)), axis_lps=tuple(n),
        error_budget_mm=0.3, bone_affine=aff, sinus_affine=aff,
    )
    return res, n


def _assert_unknown_labelled(res):
    """K11h (Owner A): lb None is an explicit, labelled UNKNOWN; the display value is uncertified."""
    assert res.rbh_lower_bound_mm is None
    assert res.rbh_lower_bound_after_budget_mm is None
    assert res.sinus_floor_lower_bound_point_lps is None
    assert res.provenance["rbh_lower_bound_certified"] is False
    assert res.provenance["rbh_status"] == "UNKNOWN"
    assert "cần bác sĩ đo tay xác nhận" in res.provenance["rbh_unknown_reason"]
    assert res.provenance["rbh_display_uncertified"] is True
    assert math.isfinite(res.rbh_mm)  # display value kept, never a gate


def _check_rbh(res, gt):
    """Certified number must be <= GT (one-sided); otherwise labelled UNKNOWN. Returns True if certified."""
    lb = res.rbh_lower_bound_mm
    if lb is None:
        _assert_unknown_labelled(res)
        return False
    assert math.isfinite(lb) and lb <= gt + 1e-9
    assert res.provenance["rbh_status"] == "CERTIFIED"
    return True


SPACINGS = [(0.2, 0.2, 0.2), (0.3, 0.3, 0.3), (0.5, 0.5, 0.5), (0.25, 0.25, 1.0), (0.3, 0.25, 0.4)]


@pytest.mark.parametrize("sp", SPACINGS)
@pytest.mark.parametrize("kind", ["flat", "dome"])
def test_lower_bound_is_one_sided_and_finite(sp, kind):
    rng = np.random.default_rng(11)
    n_ok = 0
    for tilt in (0.0, 12.0, 23.0, 40.0):
        for _ in range(4):
            thick = float(rng.uniform(4.0, 9.0))
            crest = float(rng.uniform(1.0, 3.0))
            off = tuple(rng.uniform(-0.5, 0.5, 3) * np.array(sp))  # half-voxel shifts
            try:
                res, _ = _slab(sp, tilt, crest, thick, kind, off)
            except SinusError:
                continue
            if _check_rbh(res, thick):
                lb = res.rbh_lower_bound_mm
                assert lb <= res.rbh_mm + 1e-9
                assert thick - lb <= 2.0 * math.sqrt(sum(x * x for x in sp)) + 1e-9
                assert res.rbh_lower_bound_after_budget_mm == pytest.approx(lb - 0.3, abs=1e-12)
                assert res.provenance["rbh_lower_bound_certified"] is True
            n_ok += 1
    assert n_ok >= 8


def test_regression_display_rbh_can_exceed_ground_truth():
    # Known K11 finding: rbh_mm (display estimate) overshoots the analytic thickness while
    # the new bound does not. 0.5 mm iso grid, 23 deg tilt, half-voxel offset.
    worst = -1.0
    for thick in (4.1, 5.3, 6.7, 7.9):
        res, _ = _slab((0.5, 0.5, 0.5), 23.0, 1.7, thick, "flat", (0.25, 0.25, 0.25))
        worst = max(worst, res.rbh_mm - thick)
        _check_rbh(res, thick)
    assert worst > 0.01


def _cyl_case(sp, floor_deg, offset, radius, length, azim, seed_off):
    vol, aff, X = _grid(sp, seed_off)
    th = math.radians(floor_deg)
    nf = np.array([math.sin(th) * math.cos(azim), math.sin(th) * math.sin(azim), math.cos(th)])
    p0 = np.array([offset, 0.0, 5.0])
    a = np.array([0.0, 0.0, 1.0])
    na = float(nf @ a)
    c = float(nf @ p0) + 8.0 * na  # floor plane nf . x = c crosses the axis at t = 8
    bone = (X[..., 2] >= 6.0) & (X @ nf <= c)
    perp = float(np.linalg.norm(nf - na * a))
    t_star = (c - float(nf @ p0) - radius * perp) / na  # analytic bone-contained length
    return vol, aff, bone, p0, a, max(0.0, length - t_star), max(0.0, length - (c - float(nf @ p0)) / na)


@pytest.mark.parametrize("sp", [(0.3, 0.3, 0.3), (0.5, 0.5, 0.5), (0.3, 0.25, 0.4)])
@pytest.mark.parametrize("floor_deg", [0.0, 25.0, 60.0])
@pytest.mark.parametrize("offset", [0.0, 4.0])
def test_protrusion_upper_bound_offset_platform_sloping_floor(sp, floor_deg, offset):
    # K11R F1: platform laterally offset from any measurement ray, sloping floor, radius.
    for azim in (0.0, 1.0, 3.0):
        vol, aff, bone, p0, a, gt_edge, gt_axis = _cyl_case(
            sp, floor_deg, offset, 2.0, 12.0, azim, (0.1 * sp[0], -0.2 * sp[1], 0.3 * sp[2])
        )
        ub = implant_sinus_protrusion_upper_bound_mm(
            bone, vol, platform_lps=tuple(p0), axis_lps=tuple(a), length_mm=12.0,
            radius_mm=2.0, bone_affine=aff,
        )
        assert math.isfinite(ub)
        assert ub >= gt_edge - 1e-9 >= gt_axis - 1e-9 - 1e-6 or ub >= gt_edge - 1e-9
        assert ub >= gt_axis - 1e-9
        assert ub <= 12.0 + 1e-9


def test_protrusion_upper_bound_fail_closed():
    sp = (0.5, 0.5, 0.5)
    vol, aff, X = _grid(sp)
    bone = np.zeros(vol.data.shape, dtype=bool)
    with pytest.raises(SinusError):
        implant_sinus_protrusion_upper_bound_mm(
            bone, vol, platform_lps=(0, 0, 3.0), axis_lps=(0, 0, 1.0), length_mm=8.0,
            radius_mm=2.0, bone_affine=aff,
        )
    bone[:] = X[..., 2] >= 1.0
    with pytest.raises(SinusError):  # cylinder leaves FOV
        implant_sinus_protrusion_upper_bound_mm(
            bone, vol, platform_lps=(11.5, 0, 3.0), axis_lps=(0, 0, 1.0), length_mm=8.0,
            radius_mm=2.0, bone_affine=aff,
        )
    for bad in (float("nan"), -1.0):
        with pytest.raises(SinusError):
            implant_sinus_protrusion_upper_bound_mm(
                bone, vol, platform_lps=(0, 0, 3.0), axis_lps=(0, 0, 1.0), length_mm=8.0,
                radius_mm=bad, bone_affine=aff,
            )


def test_thin_plate_not_certifiable_fails_closed_for_bound():
    sp = (0.5, 0.5, 0.5)
    vol, aff, X = _grid(sp)
    bone = (X[..., 2] >= 3.0) & (X[..., 2] <= 3.4)  # single layer of centres
    sinus = (X[..., 2] > 3.4) & (X[..., 2] < 9.0)
    try:
        res = residual_bone_height(
            bone, sinus, vol, site_lps=(0.0, 0.0, 2.0), axis_lps=(0.0, 0.0, 1.0),
            error_budget_mm=0.0, bone_affine=aff, sinus_affine=aff,
        )
    except SinusError:
        return
    assert res.rbh_lower_bound_mm is None
    assert res.rbh_lower_bound_after_budget_mm is None
    assert res.provenance["rbh_lower_bound_certified"] is False


def test_hand_built_result_has_no_bound():
    r = ResidualBoneHeightResult(
        rbh_mm=5.0, rbh_after_budget_mm=4.5, error_budget_mm=0.5, discretization_mm=0.1,
        crest_point_lps=(0.0, 0.0, 0.0), sinus_floor_point_lps=(0.0, 0.0, 5.0),
        site_lps=(0.0, 0.0, 0.0), axis_lps=(0.0, 0.0, 1.0),
    )
    assert r.rbh_lower_bound_mm is None
    assert r.sinus_floor_lower_bound_point_lps is None


@pytest.mark.parametrize("sp", [(0.5, 0.5, 0.5), (0.3, 0.3, 0.3), (0.3, 0.25, 0.4)])
@pytest.mark.parametrize(
    "layers",
    [
        [(6.0, 6.5), (8.5, 12.5)],  # thin layer, cavity, bone (K11R2 F4)
        [(6.0, 6.5), (7.5, 8.0), (9.0, 9.5), (10.5, 13.0)],  # several thin layers
        [(6.0, 10.0), (11.0, 11.5), (12.5, 13.0)],
    ],
)
def test_protrusion_upper_bound_layers_and_cavities(sp, layers):
    vol, aff, X = _grid(sp, (0.07 * sp[0], -0.11 * sp[1], 0.23 * sp[2]))
    z = X[..., 2]
    bone = np.zeros(z.shape, dtype=bool)
    for lo, hi in layers:
        bone |= (z >= lo) & (z <= hi)
    length, p0 = 12.0, (0.0, 0.0, 5.0)
    in_bone_len = sum(min(hi, p0[2] + length) - max(lo, p0[2]) for lo, hi in layers)
    gt_outside = length - in_bone_len  # true length of the cylinder NOT in bone
    ub = implant_sinus_protrusion_upper_bound_mm(
        bone, vol, platform_lps=p0, axis_lps=(0, 0, 1.0), length_mm=length,
        radius_mm=1.5, bone_affine=aff,
    )
    assert math.isfinite(ub)
    assert ub >= gt_outside - 1e-9
    assert ub <= length + 1e-9
