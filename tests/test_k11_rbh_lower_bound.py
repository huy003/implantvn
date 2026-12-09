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
    implant_sinus_protrusion_mm,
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
            lb = res.rbh_lower_bound_mm
            assert lb is not None and math.isfinite(lb)
            assert lb <= thick + 1e-9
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
        assert res.rbh_lower_bound_mm <= thick
    assert worst > 0.01


def test_protrusion_upper_bound_is_conservative():
    sp = (0.3, 0.3, 0.3)
    res, n = _slab(sp, 0.0, 2.0, 6.0)
    plat = np.array([0.0, 0.0, 2.0])
    length = 8.0  # true bone top at z = 8.0 -> true protrusion 0.0 at length 8; use 9 -> 1.0
    for length in (7.0, 8.0, 9.0, 10.0):
        gt = max(0.0, length - 6.0)
        ub = implant_sinus_protrusion_upper_bound_mm(res, plat, (0, 0, 1), length)
        base = implant_sinus_protrusion_mm(res, plat, (0, 0, 1), length)
        assert math.isfinite(ub)
        assert ub >= gt - 1e-9
        assert ub >= base - 1e-12
    assert implant_sinus_protrusion_upper_bound_mm(None, plat, (0, 0, 1), 8.0) is None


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
    with pytest.raises(SinusError):
        implant_sinus_protrusion_upper_bound_mm(res, (0.0, 0.0, 3.0), (0, 0, 1), 8.0)


def test_hand_built_result_has_no_bound():
    r = ResidualBoneHeightResult(
        rbh_mm=5.0, rbh_after_budget_mm=4.5, error_budget_mm=0.5, discretization_mm=0.1,
        crest_point_lps=(0.0, 0.0, 0.0), sinus_floor_point_lps=(0.0, 0.0, 5.0),
        site_lps=(0.0, 0.0, 0.0), axis_lps=(0.0, 0.0, 1.0),
    )
    assert r.rbh_lower_bound_mm is None
    with pytest.raises(SinusError):
        implant_sinus_protrusion_upper_bound_mm(r, (0.0, 0.0, 0.0), (0, 0, 1), 8.0)
