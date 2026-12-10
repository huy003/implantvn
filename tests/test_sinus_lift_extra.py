"""Independent analytic, oblique, rotated-grid, mucosa, and fail-closed tests for ivn.sinus_lift.

100% SYNTHETIC — NOT patient data.

All numeric parameters below are synthetic test parameters ONLY (NOT clinical thresholds).
"""
from __future__ import annotations

import gc
import math
import tracemalloc

import numpy as np
import pytest

import ivn.sinus_lift as sl_mod
from ivn.geom import phantom_sinus as PS
from ivn.geom.dicom_io import Volume, load_series
from ivn.geom.geometry import CroppedMask
from ivn.geom.grid import LabelMap
from ivn.sinus import residual_bone_height, segment_sinus_roi
from ivn.sinus_lift import (
    SinusLiftError,
    SinusLiftPlanSpec,
    simulate_sinus_lift,
)


# K11b: analytic bound of the RBH lower-bound shortfall (2*||spacing||) / lift overshoot (4*rho = 2*||spacing||) of the default synthetic grid
_K11B_SPN = (0.30 ** 2 + 0.25 ** 2 + 0.40 ** 2) ** 0.5


def _analytic_vol(shape: str, radius_mm: float, height_mm: float) -> float:
    if shape == "cylinder":
        return float(math.pi * (radius_mm ** 2) * height_mm)
    if shape == "dome":
        return float(0.5 * math.pi * (radius_mm ** 2) * height_mm)
    raise ValueError(shape)


def _graft_points_lps(graft_mask: CroppedMask, vol: Volume) -> np.ndarray:
    gk, gj, gi = np.nonzero(graft_mask.data)
    ok, oj, oi = graft_mask.offset_kji
    return vol.index_to_lps(np.c_[gi + oi, gj + oj, gk + ok])


@pytest.fixture(scope="module")
def phantom_m0(tmp_path_factory):
    d = tmp_path_factory.mktemp("extra_sinus_m0")
    gt = PS.write_sinus_phantom(d, mucosa_thickness_mm=0.0, seed=10)
    vol = load_series(d)
    seg = segment_sinus_roi(vol, gt["roi_lps"], bone_threshold=600.0, air_threshold=-400.0)
    return {
        "gt": gt,
        "vol": vol,
        "bone_gt": LabelMap(gt["bone_mask"], gt["affine"]),
        "air_gt": LabelMap(gt["air_mask"], gt["affine"]),
        "cavity_gt": LabelMap(gt["sinus_cavity_mask"], gt["affine"]),
        "bone_seg": LabelMap(seg.bone_mask, seg.affine),
        "air_seg": LabelMap(seg.air_mask, seg.affine),
    }


@pytest.fixture(scope="module")
def phantom_m5(tmp_path_factory):
    """Phantom with 5.0 mm thickened mucosa (thicker than a 2.0 mm planned lift)."""
    d = tmp_path_factory.mktemp("extra_sinus_m5")
    gt = PS.write_sinus_phantom(d, mucosa_thickness_mm=5.0, seed=11)
    vol = load_series(d)
    return {
        "gt": gt,
        "vol": vol,
        "bone_gt": LabelMap(gt["bone_mask"], gt["affine"]),
        "air_gt": LabelMap(gt["air_mask"], gt["affine"]),
        "cavity_gt": LabelMap(gt["sinus_cavity_mask"], gt["affine"]),
    }


@pytest.mark.parametrize("shape", ["cylinder", "dome"])
def test_quadratic_radius_scaling_and_cylinder_dome_ratio(phantom_m0, shape: str) -> None:
    """Doubling lift_radius_mm (2.0 -> 4.0 mm) quadruples volume (~4x); cylinder/dome == 2x."""
    gt = phantom_m0["gt"]
    vol = phantom_m0["vol"]
    bone = phantom_m0["bone_gt"]
    air = phantom_m0["air_gt"]
    h = 4.0

    res_r2 = simulate_sinus_lift(
        bone,
        air,
        vol,
        SinusLiftPlanSpec(
            site_lps=gt["site_lps"],
            axis_lps=gt["axis_lps"],
            elevation_height_mm=h,
            lift_radius_mm=2.0,
            approach="crestal",
            shape=shape,
        ),
        error_budget_mm=0.5,
    )
    res_r4 = simulate_sinus_lift(
        bone,
        air,
        vol,
        SinusLiftPlanSpec(
            site_lps=gt["site_lps"],
            axis_lps=gt["axis_lps"],
            elevation_height_mm=h,
            lift_radius_mm=4.0,
            approach="crestal",
            shape=shape,
        ),
        error_budget_mm=0.5,
    )
    assert res_r2.planned_volume_mm3 == pytest.approx(_analytic_vol(shape, 2.0, h), rel=0.05)
    assert res_r4.planned_volume_mm3 == pytest.approx(_analytic_vol(shape, 4.0, h), rel=0.05)
    assert (res_r4.planned_volume_mm3 / res_r2.planned_volume_mm3) == pytest.approx(4.0, rel=0.05)


def test_cylinder_to_dome_exact_factor_of_two(phantom_m0) -> None:
    """At identical (R, H), cylinder volume is 2x paraboloid dome volume."""
    gt = phantom_m0["gt"]
    vol = phantom_m0["vol"]
    bone = phantom_m0["bone_gt"]
    air = phantom_m0["air_gt"]

    res_cyl = simulate_sinus_lift(
        bone,
        air,
        vol,
        SinusLiftPlanSpec(
            site_lps=gt["site_lps"],
            axis_lps=gt["axis_lps"],
            elevation_height_mm=6.0,
            lift_radius_mm=3.5,
            approach="lateral",
            shape="cylinder",
        ),
        error_budget_mm=0.5,
    )
    res_dome = simulate_sinus_lift(
        bone,
        air,
        vol,
        SinusLiftPlanSpec(
            site_lps=gt["site_lps"],
            axis_lps=gt["axis_lps"],
            elevation_height_mm=6.0,
            lift_radius_mm=3.5,
            approach="lateral",
            shape="dome",
        ),
        error_budget_mm=0.5,
    )
    assert res_cyl.planned_volume_mm3 == pytest.approx(_analytic_vol("cylinder", 3.5, 6.0), rel=0.03)
    assert res_dome.planned_volume_mm3 == pytest.approx(_analytic_vol("dome", 3.5, 6.0), rel=0.03)
    assert (res_cyl.planned_volume_mm3 / res_dome.planned_volume_mm3) == pytest.approx(2.0, rel=0.03)


@pytest.mark.parametrize("shape", ["cylinder", "dome"])
def test_off_center_curved_floor_analytic_volume_and_rbh(phantom_m0, shape: str) -> None:
    """Off-center site (1.5, 2.0, 5.0) over asymmetric curved floor preserves exact volume."""
    gt = phantom_m0["gt"]
    vol = phantom_m0["vol"]
    bone = phantom_m0["bone_gt"]
    air = phantom_m0["air_gt"]

    site = (1.5, 2.0, PS.CREST_Z)
    r = 2.5
    h = 4.0
    gt_rbh = PS.analytic_rbh_mm(1.5, 2.0)

    res = simulate_sinus_lift(
        bone,
        air,
        vol,
        SinusLiftPlanSpec(
            site_lps=site,
            axis_lps=(0.0, 0.0, 1.0),
            elevation_height_mm=h,
            lift_radius_mm=r,
            approach="lateral",
            shape=shape,
        ),
        error_budget_mm=0.4,
    )
    assert res.residual_bone_height_mm is None or gt_rbh - 2.0 * _K11B_SPN - 1e-6 <= res.residual_bone_height_mm <= gt_rbh + 1e-6  # K11h: None = UNKNOWN (fail closed) allowed
    assert res.planned_volume_mm3 == pytest.approx(_analytic_vol(shape, r, h), rel=0.05)
    assert isinstance(res.graft_mask, CroppedMask)
    assert not (gt["bone_mask"][res.graft_mask.bbox_slices] & res.graft_mask.data).any()
    pts = _graft_points_lps(res.graft_mask, vol)
    assert np.all(pts[:, 2] > PS.sinus_floor_z(pts[:, 0], pts[:, 1]) - 1e-6)


@pytest.mark.parametrize("shape", ["cylinder", "dome"])
def test_compound_3d_oblique_axis_analytic_volume_and_rbh(phantom_m0, shape: str) -> None:
    """Compound 3D oblique axis (tilted in both X and Y) matches analytic RBH and volume."""
    gt = phantom_m0["gt"]
    vol = phantom_m0["vol"]
    bone = phantom_m0["bone_gt"]
    air = phantom_m0["air_gt"]

    raw_ax = np.array([math.tan(math.radians(12.0)), math.tan(math.radians(10.0)), 1.0])
    a_hat = raw_ax / np.linalg.norm(raw_ax)
    axis_3d = (float(a_hat[0]), float(a_hat[1]), float(a_hat[2]))

    # Exact analytic ray intersection with z = 10 + 0.05*x^2 + 0.02*y^2 from (0, 0, 5).
    a_q = PS.FLOOR_CURVATURE_X * (a_hat[0] ** 2) + PS.FLOOR_CURVATURE_Y * (a_hat[1] ** 2)
    b_q = -float(a_hat[2])
    c_q = PS.SINUS_FLOOR_Z - PS.CREST_Z
    t_gt = (2.0 * c_q) / (-b_q + math.sqrt(b_q * b_q - 4.0 * a_q * c_q))

    r = 2.0
    h = 4.0
    res = simulate_sinus_lift(
        bone,
        air,
        vol,
        SinusLiftPlanSpec(
            site_lps=gt["site_lps"],
            axis_lps=axis_3d,
            elevation_height_mm=h,
            lift_radius_mm=r,
            approach="crestal",
            shape=shape,
        ),
        error_budget_mm=0.5,
    )
    assert res.residual_bone_height_mm is None or t_gt - 2.0 * _K11B_SPN - 1e-6 <= res.residual_bone_height_mm <= t_gt + 1e-6  # K11h: None = UNKNOWN (fail closed) allowed
    assert res.planned_volume_mm3 == pytest.approx(_analytic_vol(shape, r, h), rel=0.05)
    assert isinstance(res.graft_mask, CroppedMask)
    assert not (gt["bone_mask"][res.graft_mask.bbox_slices] & res.graft_mask.data).any()
    pts = _graft_points_lps(res.graft_mask, vol)
    assert np.all(PS.sinus_cavity_fn(pts[:, 0], pts[:, 1], pts[:, 2]))


@pytest.mark.parametrize("shape", ["cylinder", "dome"])
def test_rotated_3d_non_axis_aligned_affine_with_thick_mucosa(shape: str) -> None:
    """Non-axis-aligned SE(3)-rotated Volume affine with 4 mm mucosa matches exact analytic GT."""
    # Build an orthonormal right-handed 3D rotation R = Rx(20 deg) @ Rz(30 deg).
    cz, sz = math.cos(math.radians(30.0)), math.sin(math.radians(30.0))
    cx, sx = math.cos(math.radians(20.0)), math.sin(math.radians(20.0))
    rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    rot = rx @ rz
    assert np.allclose(rot.T @ rot, np.eye(3), atol=1e-12)
    assert float(np.linalg.det(rot)) == pytest.approx(1.0, abs=1e-12)

    spacing = (0.30, 0.30, 0.30)
    nk, nj, ni = 90, 70, 70
    origin_local = np.array([-10.5, -10.5, -2.1])
    aff = np.eye(4, dtype=np.float64)
    aff[:3, 0] = rot[:, 0] * spacing[0]
    aff[:3, 1] = rot[:, 1] * spacing[1]
    aff[:3, 2] = rot[:, 2] * spacing[2]
    aff[:3, 3] = rot @ origin_local + np.array([15.0, -8.0, 4.0])

    # Construct slab anatomy in rotated local frame (lx, ly, lz):
    # subantral bone: lz in [0, 5], mucosa: (5, 9], air: (9, 20], roof bone: (20, 23].
    kk, jj, ii = np.meshgrid(
        np.arange(nk, dtype=np.float64),
        np.arange(nj, dtype=np.float64),
        np.arange(ni, dtype=np.float64),
        indexing="ij",
    )
    lx = origin_local[0] + ii * spacing[0]
    ly = origin_local[1] + jj * spacing[1]
    lz = origin_local[2] + kk * spacing[2]

    in_xy = (np.abs(lx) <= 8.0) & (np.abs(ly) <= 8.0)
    in_sinus_xy = (np.abs(lx) <= 6.5) & (np.abs(ly) <= 6.5)
    bone_mask = in_xy & (((lz >= 0.0) & (lz <= 5.0)) | ((lz > 20.0) & (lz <= 23.0)))
    cavity_mask = in_sinus_xy & (lz > 5.0) & (lz <= 20.0)
    air_mask = in_sinus_xy & (lz > 9.0) & (lz <= 20.0)

    vol = Volume(
        data=np.zeros((nk, nj, ni), dtype=np.float32),
        affine=aff,
        spacing=spacing,
        series_uid="SYNTH-ROTATED-3D",
    )
    bone_lm = LabelMap(bone_mask, aff)
    air_lm = LabelMap(air_mask, aff)
    cav_lm = LabelMap(cavity_mask, aff)

    # Site at local (0, 0, 0) transformed to CBCT_LPS; axis along rotated local +z.
    p0_lps = rot @ np.array([0.0, 0.0, 0.0]) + np.array([15.0, -8.0, 4.0])
    ax_lps = rot[:, 2]
    spec = SinusLiftPlanSpec(
        site_lps=(float(p0_lps[0]), float(p0_lps[1]), float(p0_lps[2])),
        axis_lps=(float(ax_lps[0]), float(ax_lps[1]), float(ax_lps[2])),
        elevation_height_mm=5.0,
        lift_radius_mm=3.5,
        approach="lateral",
        shape=shape,
    )

    res_air = simulate_sinus_lift(bone_lm, air_lm, vol, spec, error_budget_mm=0.3)
    res_cav = simulate_sinus_lift(bone_lm, cav_lm, vol, spec, error_budget_mm=0.3)

    expected = _analytic_vol(shape, 3.5, 5.0)
    assert res_air.planned_volume_mm3 == pytest.approx(expected, rel=0.03)
    assert res_air.planned_volume_mm3 == pytest.approx(res_cav.planned_volume_mm3, abs=1e-6)
    assert res_air.residual_bone_height_mm is None or 5.0 - 2.0 * _K11B_SPN - 1e-6 <= res_air.residual_bone_height_mm <= 5.0 + 1e-6  # Lead K11b 2026-12-10: một chiều, cận bảo thủ
    assert (res_air.residual_bone_height_mm is None) == (res_cav.residual_bone_height_mm is None)
    if res_air.residual_bone_height_mm is not None:
        assert res_air.residual_bone_height_mm == pytest.approx(res_cav.residual_bone_height_mm, abs=1e-9)
    assert not (bone_mask[res_air.graft_mask.bbox_slices] & res_air.graft_mask.data).any()


@pytest.mark.parametrize("shape", ["cylinder", "dome"])
def test_lift_wholly_inside_thick_mucosa_below_air_lumen(
    phantom_m0,
    phantom_m5,
    shape: str,
) -> None:
    """When mucosa=5.0 mm > elevation_height=2.0 mm, graft sits wholly inside mucosa (0 air overlap)."""
    gt0, vol0 = phantom_m0["gt"], phantom_m0["vol"]
    gt5, vol5 = phantom_m5["gt"], phantom_m5["vol"]
    r = 3.5
    h = 2.0
    expected = _analytic_vol(shape, r, h)

    spec = SinusLiftPlanSpec(
        site_lps=gt5["site_lps"],
        axis_lps=gt5["axis_lps"],
        elevation_height_mm=h,
        lift_radius_mm=r,
        approach="crestal",
        shape=shape,
    )
    res0 = simulate_sinus_lift(
        phantom_m0["bone_gt"], phantom_m0["air_gt"], vol0, spec, error_budget_mm=0.5
    )
    res5 = simulate_sinus_lift(
        phantom_m5["bone_gt"], phantom_m5["air_gt"], vol5, spec, error_budget_mm=0.5
    )
    res5_cav = simulate_sinus_lift(
        phantom_m5["bone_gt"], phantom_m5["cavity_gt"], vol5, spec, error_budget_mm=0.5
    )

    assert res5.planned_volume_mm3 == pytest.approx(expected, rel=0.05)
    assert res5.planned_volume_mm3 == pytest.approx(res0.planned_volume_mm3, abs=1e-6)
    assert res5.planned_volume_mm3 == pytest.approx(res5_cav.planned_volume_mm3, abs=1e-6)
    assert res5.residual_bone_height_mm == pytest.approx(res0.residual_bone_height_mm, abs=1e-9)

    g5 = res5.graft_mask.to_dense()
    assert not (g5 & gt5["bone_mask"]).any()
    # Entire lift (2.0 mm) is beneath the 5.0 mm mucosa -> 0 air voxels, 100% mucosa voxels.
    assert int(np.count_nonzero(g5 & gt5["air_mask"])) == 0
    assert int(np.count_nonzero(g5 & gt5["mucosa_mask"])) == int(np.count_nonzero(g5))
    assert np.array_equal(g5, res0.graft_mask.to_dense())


def test_roof_clearance_differentiates_cylinder_vs_dome(phantom_m0) -> None:
    """At H=15.5 mm on curved floor (z_floor=10.0..10.8, roof=26.0), cylinder hits roof while dome clears."""
    gt = phantom_m0["gt"]
    vol = phantom_m0["vol"]
    bone = phantom_m0["bone_gt"]
    air = phantom_m0["air_gt"]

    cyl_spec = SinusLiftPlanSpec(
        site_lps=gt["site_lps"],
        axis_lps=gt["axis_lps"],
        elevation_height_mm=15.5,
        lift_radius_mm=4.0,
        approach="lateral",
        shape="cylinder",
    )
    with pytest.raises(SinusLiftError):
        simulate_sinus_lift(bone, air, vol, cyl_spec, error_budget_mm=0.5)

    dome_spec = SinusLiftPlanSpec(
        site_lps=gt["site_lps"],
        axis_lps=gt["axis_lps"],
        elevation_height_mm=15.5,
        lift_radius_mm=4.0,
        approach="lateral",
        shape="dome",
    )
    res_dome = simulate_sinus_lift(bone, air, vol, dome_spec, error_budget_mm=0.5)
    assert res_dome.planned_volume_mm3 == pytest.approx(_analytic_vol("dome", 4.0, 15.5), rel=0.05)
    assert not (gt["bone_mask"][res_dome.graft_mask.bbox_slices] & res_dome.graft_mask.data).any()


def test_single_source_of_truth_delegation_and_budget_invariants(phantom_m0, monkeypatch) -> None:
    """Verify strict delegation to ivn.sinus.residual_bone_height and ivn.geom.geometry primitives."""
    gt = phantom_m0["gt"]
    vol = phantom_m0["vol"]
    bone = phantom_m0["bone_gt"]
    air = phantom_m0["air_gt"]

    calls = {"rbh": 0, "rast": 0, "aug": 0}
    orig_rbh = sl_mod.residual_bone_height
    orig_rast = sl_mod.rasterize_occupancy
    orig_aug = sl_mod.planned_augmentation

    def _spy_rbh(*args, **kwargs):
        calls["rbh"] += 1
        return orig_rbh(*args, **kwargs)

    def _spy_rast(*args, **kwargs):
        calls["rast"] += 1
        return orig_rast(*args, **kwargs)

    def _spy_aug(*args, **kwargs):
        calls["aug"] += 1
        return orig_aug(*args, **kwargs)

    monkeypatch.setattr(sl_mod, "residual_bone_height", _spy_rbh)
    monkeypatch.setattr(sl_mod, "rasterize_occupancy", _spy_rast)
    monkeypatch.setattr(sl_mod, "planned_augmentation", _spy_aug)

    spec_lat = SinusLiftPlanSpec(
        site_lps=gt["site_lps"],
        axis_lps=gt["axis_lps"],
        elevation_height_mm=4.0,
        lift_radius_mm=3.0,
        approach="lateral",
        shape="dome",
    )
    spec_cre = SinusLiftPlanSpec(
        site_lps=gt["site_lps"],
        axis_lps=gt["axis_lps"],
        elevation_height_mm=4.0,
        lift_radius_mm=3.0,
        approach="crestal",
        shape="dome",
    )

    # Zero error budget and large error budget (negative rbh_after_budget_mm allowed, never clamped).
    res_lat = simulate_sinus_lift(bone, air, vol, spec_lat, error_budget_mm=0.0)
    res_cre = simulate_sinus_lift(bone, air, vol, spec_cre, error_budget_mm=10.0)
    direct_rbh = residual_bone_height(
        bone, air, vol, site_lps=gt["site_lps"], axis_lps=gt["axis_lps"], error_budget_mm=0.0
    )

    assert calls == {"rbh": 2, "rast": 2, "aug": 2}
    assert res_lat.residual_bone_height_mm == direct_rbh.rbh_lower_bound_mm  # Lead K11b 2026-12-10: một chiều, cận bảo thủ
    assert res_lat.residual_bone_height_display_mm == direct_rbh.rbh_mm
    if res_lat.residual_bone_height_mm is None:  # K11h: UNKNOWN (fail closed) propagates
        assert res_lat.rbh_after_budget_mm is None
        assert res_cre.rbh_after_budget_mm is None
    else:
        assert res_lat.rbh_after_budget_mm == pytest.approx(res_lat.residual_bone_height_mm, abs=1e-12)
        assert res_cre.rbh_after_budget_mm < 0.0
        assert res_cre.rbh_after_budget_mm == pytest.approx(res_cre.residual_bone_height_mm - 10.0, abs=1e-12)
    assert res_lat.planned_volume_mm3 == res_cre.planned_volume_mm3
    assert res_lat.approach == "lateral"
    assert res_cre.approach == "crestal"


def test_site_shifted_along_axis_invariance(phantom_m0) -> None:
    """Shifting site_lps along axis_lps (below crest vs inside subantral bone) gives identical graft."""
    gt = phantom_m0["gt"]
    vol = phantom_m0["vol"]
    bone = phantom_m0["bone_gt"]
    air = phantom_m0["air_gt"]

    res_below = simulate_sinus_lift(
        bone,
        air,
        vol,
        SinusLiftPlanSpec(
            site_lps=(0.0, 0.0, 3.5),
            axis_lps=(0.0, 0.0, 1.0),
            elevation_height_mm=4.5,
            lift_radius_mm=3.0,
            approach="crestal",
            shape="dome",
        ),
        error_budget_mm=0.5,
    )
    res_inside = simulate_sinus_lift(
        bone,
        air,
        vol,
        SinusLiftPlanSpec(
            site_lps=(0.0, 0.0, 7.5),
            axis_lps=(0.0, 0.0, 1.0),
            elevation_height_mm=4.5,
            lift_radius_mm=3.0,
            approach="crestal",
            shape="dome",
        ),
        error_budget_mm=0.5,
    )
    assert res_below.planned_volume_mm3 == pytest.approx(res_inside.planned_volume_mm3, rel=1e-3)
    assert res_below.residual_bone_height_mm == pytest.approx(res_inside.residual_bone_height_mm, abs=1e-6)


def test_extra_fail_closed_edge_cases(phantom_m0) -> None:
    """Fail closed on bad Volume, bad spec types, lateral wall breach, septum collision, ROI ceiling, sub-voxel lift."""
    gt = phantom_m0["gt"]
    vol = phantom_m0["vol"]
    bone = phantom_m0["bone_gt"]
    air = phantom_m0["air_gt"]
    valid_spec = SinusLiftPlanSpec(
        site_lps=gt["site_lps"],
        axis_lps=gt["axis_lps"],
        elevation_height_mm=5.0,
        lift_radius_mm=4.0,
        approach="lateral",
        shape="dome",
    )

    # Non-Volume and malformed Volume objects.
    with pytest.raises(SinusLiftError):
        simulate_sinus_lift(bone, air, None, valid_spec, error_budget_mm=0.5)  # type: ignore[arg-type]
    bool_vol = Volume(
        data=np.zeros(vol.data.shape, dtype=bool),
        affine=vol.affine,
        spacing=vol.spacing,
        series_uid="BAD-BOOL",
    )
    with pytest.raises(SinusLiftError):
        simulate_sinus_lift(bone, air, bool_vol, valid_spec, error_budget_mm=0.5)
    lh_aff = vol.affine.copy()
    lh_aff[0, 0] *= -1.0
    lh_vol = Volume(data=vol.data, affine=lh_aff, spacing=vol.spacing, series_uid="BAD-LH")
    with pytest.raises(SinusLiftError):
        simulate_sinus_lift(bone, air, lh_vol, valid_spec, error_budget_mm=0.5)
    bad_sp_vol = Volume(data=vol.data, affine=vol.affine, spacing=(0.5, 0.5, 0.5), series_uid="BAD-SP")
    with pytest.raises(SinusLiftError):
        simulate_sinus_lift(bone, air, bad_sp_vol, valid_spec, error_budget_mm=0.5)

    # Bad spec types and malformed vectors.
    with pytest.raises(SinusLiftError):
        simulate_sinus_lift(bone, air, vol, None, error_budget_mm=0.5)  # type: ignore[arg-type]
    for bad_spec in (
        SinusLiftPlanSpec(
            site_lps=(True, 0.0, 5.0),  # type: ignore[arg-type]
            axis_lps=(0.0, 0.0, 1.0),
            elevation_height_mm=5.0,
            lift_radius_mm=4.0,
            approach="lateral",
        ),
        SinusLiftPlanSpec(
            site_lps=(0.0, 0.0),  # type: ignore[arg-type]
            axis_lps=(0.0, 0.0, 1.0),
            elevation_height_mm=5.0,
            lift_radius_mm=4.0,
            approach="lateral",
        ),
        SinusLiftPlanSpec(
            site_lps=gt["site_lps"],
            axis_lps=(0.0, 0.0, True),  # type: ignore[arg-type]
            elevation_height_mm=5.0,
            lift_radius_mm=4.0,
            approach="lateral",
        ),
        SinusLiftPlanSpec(
            site_lps=gt["site_lps"],
            axis_lps=(0.0, 0.0, 1.0),
            elevation_height_mm="5.0",  # type: ignore[arg-type]
            lift_radius_mm=4.0,
            approach="lateral",
        ),
        SinusLiftPlanSpec(
            site_lps=gt["site_lps"],
            axis_lps=(0.0, 0.0, 1.0),
            elevation_height_mm=5.0,
            lift_radius_mm=4.0,
            approach="CRESTAL",
        ),
        SinusLiftPlanSpec(
            site_lps=gt["site_lps"],
            axis_lps=(0.0, 0.0, 1.0),
            elevation_height_mm=5.0,
            lift_radius_mm=4.0,
            approach="lateral",
            shape="Dome",
        ),
        # Lift disk extends past sinus cavity into solid buccal/palatal cortical wall (R=7.5 > 6.0).
        SinusLiftPlanSpec(
            site_lps=gt["site_lps"],
            axis_lps=gt["axis_lps"],
            elevation_height_mm=5.0,
            lift_radius_mm=7.5,
            approach="lateral",
        ),
        # Sub-voxel tiny lift producing empty voxel mask -> must fail closed.
        SinusLiftPlanSpec(
            site_lps=gt["site_lps"],
            axis_lps=gt["axis_lps"],
            elevation_height_mm=0.05,
            lift_radius_mm=0.05,
            approach="crestal",
        ),
    ):
        with pytest.raises(SinusLiftError):
            simulate_sinus_lift(bone, air, vol, bad_spec, error_budget_mm=0.5)

    # ROI-cropped segmentation (no roof bone in bone_seg, air_seg ceiling at z=23.0):
    # lift exceeding air_seg ceiling (10.0 + 15.0 = 25.0 > 23.0) must fail closed.
    with pytest.raises(SinusLiftError):
        simulate_sinus_lift(
            phantom_m0["bone_seg"],
            phantom_m0["air_seg"],
            vol,
            SinusLiftPlanSpec(
                site_lps=gt["site_lps"],
                axis_lps=gt["axis_lps"],
                elevation_height_mm=15.0,
                lift_radius_mm=3.0,
                approach="lateral",
                shape="dome",
            ),
            error_budget_mm=0.5,
        )

    # Floating bony septum inside planned lift zone (z in [12.5, 13.5], x in [-1, 1], y in [-1, 1]):
    # must fail closed as superior bone collision.
    bone_septum = gt["bone_mask"].copy()
    lo = np.ceil(vol.lps_to_index([(-1.0, -1.0, 12.5)])[0] - 1e-9).astype(int)
    hi = np.floor(vol.lps_to_index([(1.0, 1.0, 13.5)])[0] + 1e-9).astype(int) + 1
    bone_septum[lo[2]:hi[2], lo[1]:hi[1], lo[0]:hi[0]] = True
    with pytest.raises(SinusLiftError):
        simulate_sinus_lift(
            LabelMap(bone_septum, gt["affine"]),
            air,
            vol,
            valid_spec,
            error_budget_mm=0.5,
        )


def test_600_cubed_memory_budget_cylinder_and_tilted_dome() -> None:
    """Large 600^3 CBCT keeps peak traced allocation < 50 MiB for both cylinder and 15-deg dome."""
    shape = (600, 600, 600)
    spacing = (0.3, 0.3, 0.3)
    affine = np.eye(4, dtype=np.float64)
    affine[0, 0], affine[1, 1], affine[2, 2] = spacing
    affine[:3, 3] = [-90.0, -90.0, -90.0]
    vol = Volume(
        data=np.broadcast_to(np.float32(0.0), shape),
        affine=affine,
        spacing=spacing,
        series_uid="SYNTH-600-EXTRA",
    )
    bone_arr = np.zeros(shape, dtype=bool)
    sinus_arr = np.zeros(shape, dtype=bool)

    def _fill(arr: np.ndarray, lo_lps: tuple[float, float, float], hi_lps: tuple[float, float, float]) -> None:
        lo = np.ceil(vol.lps_to_index([lo_lps])[0] - 1e-9).astype(int)
        hi = np.floor(vol.lps_to_index([hi_lps])[0] + 1e-9).astype(int) + 1
        arr[lo[2]:hi[2], lo[1]:hi[1], lo[0]:hi[0]] = True

    _fill(bone_arr, (-10.0, -12.0, 0.0), (10.0, 12.0, 5.0))
    _fill(bone_arr, (-10.0, -12.0, 20.1), (10.0, 12.0, 23.0))
    _fill(sinus_arr, (-8.0, -10.0, 5.1), (8.0, 10.0, 20.0))

    bone_lm = LabelMap(bone_arr, affine)
    sinus_lm = LabelMap(sinus_arr, affine)

    theta = math.radians(15.0)
    specs = [
        (
            SinusLiftPlanSpec(
                site_lps=(0.0, 0.0, 0.0),
                axis_lps=(0.0, 0.0, 1.0),
                elevation_height_mm=5.0,
                lift_radius_mm=4.0,
                approach="lateral",
                shape="cylinder",
            ),
            _analytic_vol("cylinder", 4.0, 5.0),
        ),
        (
            SinusLiftPlanSpec(
                site_lps=(0.0, 0.0, 0.0),
                axis_lps=(math.sin(theta), 0.0, math.cos(theta)),
                elevation_height_mm=4.0,
                lift_radius_mm=2.5,
                approach="crestal",
                shape="dome",
            ),
            _analytic_vol("dome", 2.5, 4.0),
        ),
    ]

    for spec, expected_mm3 in specs:
        gc.collect()
        tracemalloc.start()
        try:
            res = simulate_sinus_lift(bone_lm, sinus_lm, vol, spec, error_budget_mm=0.5)
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert peak_bytes < 50 * 1024 * 1024
        assert isinstance(res.graft_mask, CroppedMask)
        assert res.planned_volume_mm3 == pytest.approx(expected_mm3, rel=0.03)
        assert not (bone_arr[res.graft_mask.bbox_slices] & res.graft_mask.data).any()


@pytest.mark.parametrize("shape", ["cylinder", "dome"])
@pytest.mark.parametrize("mucosa_fill_z", [0.0, 4.0, 8.0])
def test_perforated_floor_with_overlying_shelf_fails_closed(
    phantom_m0,
    shape: str,
    mucosa_fill_z: float,
) -> None:
    """Regression A6-01bR: 1.5 mm floor perforation + partial horizontal shelf MUST fail closed.

    Tests both clean air below the shelf (mucosa_fill_z=0.0), partial mucosa (4.0 mm),
    and complete mucosal fill up to the shelf (8.0 mm) with a single-connected air_mask.
    """
    gt = phantom_m0["gt"]
    vol = phantom_m0["vol"]
    x, y, z = PS.voxel_world(gt["affine"], gt["shape"])

    bone_mod = gt["bone_mask"].copy()
    air_mod = gt["air_mask"].copy()

    # 1.5 mm radius perforation through subantral bone centered at (2.0, 0.0).
    perf = (((x - 2.0) ** 2 + (y - 0.0) ** 2) <= (1.5 ** 2)) & (z >= PS.CREST_Z - 1.0) & (z <= 12.0)
    bone_mod[perf] = False

    # Partial horizontal bony shelf at x >= 0.5, z in [18.0, 19.0] inside sinus (air remains
    # single-connected around x < 0.5).
    shelf = (x >= 0.5) & (np.abs(x) <= PS.SINUS_HALF_W_X) & (np.abs(y) <= PS.SINUS_HALF_L_Y) & (z >= 18.0) & (z <= 19.0)
    bone_mod[shelf] = True
    air_mod[shelf] = False

    if mucosa_fill_z > 0.0:
        floor_z = PS.sinus_floor_z(x, y)
        air_mod[z <= floor_z + mucosa_fill_z] = False

    spec = SinusLiftPlanSpec(
        site_lps=gt["site_lps"],
        axis_lps=gt["axis_lps"],
        elevation_height_mm=4.0,
        lift_radius_mm=4.0,
        approach="lateral",
        shape=shape,
    )
    with pytest.raises(SinusLiftError):
        simulate_sinus_lift(
            LabelMap(bone_mod, gt["affine"]),
            LabelMap(air_mod, gt["affine"]),
            vol,
            spec,
            error_budget_mm=0.5,
        )


def test_overhanging_shelf_w_pred_above_sinus_cavity_fails_closed(phantom_m0) -> None:
    """Regression A6-01bR: w_pred landing inside an overlying shelf above sinus_cavity fails closed.

    Tests both:
    1) End-to-end 3D geometry where a sloped bony buttress lifts BFS w_pred into an
       overhanging horizontal shelf floating above sinus_cavity; and
    2) Direct _analyze_ray_profile calls with w_pred inside and slightly above a shelf.
    """
    gt = phantom_m0["gt"]
    vol = phantom_m0["vol"]
    x, y, z = PS.voxel_world(gt["affine"], gt["shape"])

    bone_mod = gt["bone_mask"].copy()
    air_mod = gt["air_mask"].copy()

    # Sloped solid bony buttress rising from z=10 at x=0.8 to z=15.0 at x=1.8, then
    # overhanging horizontally at z in [14.0, 15.0] for x in [1.8, 3.5] over air (10..14).
    in_y = np.abs(y) <= 4.0
    buttress = in_y & (x >= 0.8) & (x <= 1.8) & (z >= PS.CREST_Z) & (z <= 10.0 + 5.0 * (x - 0.8))
    overhang = in_y & (x > 1.8) & (x <= 3.5) & (z >= 14.0) & (z <= 15.0)
    bone_mod[buttress | overhang] = True
    air_mod[buttress | overhang] = False

    spec = SinusLiftPlanSpec(
        site_lps=gt["site_lps"],
        axis_lps=gt["axis_lps"],
        elevation_height_mm=4.0,
        lift_radius_mm=3.5,
        approach="lateral",
        shape="cylinder",
    )
    with pytest.raises(SinusLiftError):
        simulate_sinus_lift(
            LabelMap(bone_mod, gt["affine"]),
            LabelMap(air_mod, gt["affine"]),
            vol,
            spec,
            error_budget_mm=0.5,
        )

    # Direct unit verification of _analyze_ray_profile when w_pred lands inside/above a shelf.
    ws = np.linspace(0.0, 25.0, 501, dtype=np.float64)
    bone_tri = ((ws >= 2.0) & (ws <= 5.0) | (ws >= 13.0) & (ws <= 14.0)).astype(np.float64)
    sinus_tri = (((ws > 5.0) & (ws < 13.0)) | ((ws > 14.0) & (ws <= 21.0))).astype(np.float64)
    sinus_near = sinus_tri >= 0.5

    # w_pred inside overlying shelf [13, 14] above sinus [5, 13] -> "invalid".
    st_inside, _, _, _ = sl_mod._analyze_ray_profile(
        ws, bone_tri, sinus_tri, sinus_near,
        w_pred=13.5, h_req=4.0, w_fov_min=0.0, w_fov_max=25.0, dw=0.05, max_up_gap=0.8,
    )
    assert st_inside == "invalid"

    # w_pred just above overlying shelf [13, 14] (walk-down hits shelf) -> "invalid".
    st_above, _, _, _ = sl_mod._analyze_ray_profile(
        ws, bone_tri, sinus_tri, sinus_near,
        w_pred=14.5, h_req=4.0, w_fov_min=0.0, w_fov_max=25.0, dw=0.05, max_up_gap=0.8,
    )
    assert st_above == "invalid"

    # Truncated ws_ring missing the ray's FOV interval -> "extend" (not "invalid").
    ws_trunc = np.linspace(20.0, 25.0, 101, dtype=np.float64)
    zeros = np.zeros_like(ws_trunc)
    st_trunc, _, _, _ = sl_mod._analyze_ray_profile(
        ws_trunc, zeros, zeros, zeros.astype(bool),
        w_pred=10.0, h_req=4.0, w_fov_min=0.0, w_fov_max=15.0, dw=0.05, max_up_gap=0.8,
    )
    assert st_trunc == "extend"

    # Full ws covering entire narrow FOV (< 2 samples) -> "invalid".
    ws_full_tiny = np.linspace(-1.0, 1.0, 21, dtype=np.float64)
    zeros_tiny = np.zeros_like(ws_full_tiny)
    st_tiny, _, _, _ = sl_mod._analyze_ray_profile(
        ws_full_tiny, zeros_tiny, zeros_tiny, zeros_tiny.astype(bool),
        w_pred=0.0, h_req=4.0, w_fov_min=0.0, w_fov_max=0.04, dw=0.10, max_up_gap=0.8,
    )
    assert st_tiny == "invalid"

