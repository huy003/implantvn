"""Additional unit tests for ``ivn.sinus`` (WP A2-04).

Covers:
- Custom (non-HU) gray-value scales and thresholds (zero hardcoded clinical constants)
- Off-center sites across the curved sinus floor
- ``ivn.geom.grid.LabelMap`` integration & ``GeometryError -> SinusError`` wrapping
- Multiple oblique axes (buccal, palatal, mesial, diagonal) vs exact analytic quadratic root
- Site placements (mid-bone, coronal to crest, inside mucosa/sinus/roof)
- Thin 1-voxel sinus-floor surface masks
- Strict boolean / NaN / Inf / step_mm / budget validation (including negative rbh_after_budget)
- Wrap-around background exclusion and salt-noise filtering in ROI region growing
- Low-memory ROI cropping & O(N) ray sampling verification (16 GB RAM safety)
"""
from __future__ import annotations

import math
import tracemalloc
from types import SimpleNamespace

import numpy as np
import pytest

from ivn.geom import phantom_sinus as PS
from ivn.geom.dicom_io import Volume, load_series
from ivn.geom.grid import GeometryError, LabelMap
from ivn.sinus import (
    ResidualBoneHeightResult,
    SinusError,
    SinusSegmentationResult,
    implant_sinus_protrusion_mm,
    residual_bone_height,
    segment_sinus_roi,
)

SYNTH_BONE_THR = 600.0
SYNTH_AIR_THR = -400.0
SYNTH_BUDGET_MM = 0.50
SYNTH_TOL_MM = 0.40


def _analytic_oblique_rbh(
    site_xy: tuple[float, float],
    axis_lps: tuple[float, float, float],
) -> tuple[float, tuple[float, float, float]]:
    """Solve exact ray intersection from (x0, y0, CREST_Z) with parabolic sinus floor."""
    x0, y0 = site_xy
    dx, dy, dz = axis_lps
    # CREST_Z + t*dz = SINUS_FLOOR_Z + kx*(x0 + t*dx)^2 + ky*(y0 + t*dy)^2
    kx, ky = PS.FLOOR_CURVATURE_X, PS.FLOOR_CURVATURE_Y
    a = kx * dx * dx + ky * dy * dy
    b = 2.0 * (kx * x0 * dx + ky * y0 * dy) - dz
    c = (PS.SINUS_FLOOR_Z + kx * x0 * x0 + ky * y0 * y0) - PS.CREST_Z
    if abs(a) < 1e-15:
        t_gt = -c / b
    else:
        disc = b * b - 4.0 * a * c
        assert disc >= 0.0
        t_gt = (2.0 * c) / (-b + math.sqrt(disc))
    floor_pt = (x0 + t_gt * dx, y0 + t_gt * dy, PS.CREST_Z + t_gt * dz)
    return t_gt, floor_pt


@pytest.fixture(scope="module")
def phantoms(tmp_path_factory):
    out = {}
    for key, kw in (
        ("muc0", dict(mucosa_thickness_mm=0.0, seed=10)),
        ("muc4", dict(mucosa_thickness_mm=4.0, seed=11)),
        ("flip", dict(mucosa_thickness_mm=0.0, row_dir=(-1, 0, 0), col_dir=(0, 1, 0), seed=12)),
    ):
        d = tmp_path_factory.mktemp(f"sinus_extra_{key}")
        gt = PS.write_sinus_phantom(d, **kw)
        vol = load_series(d)
        out[key] = (gt, vol)
    return out


def test_custom_non_hu_gray_scale_thresholds(phantoms):
    """CBCT gray values are not calibrated HU; shifted intensity scale works with caller thresholds."""
    gt, vol = phantoms["muc4"]
    offset = 2000.0
    shifted_vol = Volume(
        data=vol.data + np.float32(offset),
        affine=vol.affine.copy(),
        spacing=vol.spacing,
        series_uid="SYNTH-SHIFTED-GRAY",
    )
    seg = segment_sinus_roi(
        shifted_vol,
        gt["roi_lps"],
        bone_threshold=SYNTH_BONE_THR + offset,
        air_threshold=SYNTH_AIR_THR + offset,
    )
    assert isinstance(seg, SinusSegmentationResult)
    assert seg.bone_threshold == pytest.approx(SYNTH_BONE_THR + offset)
    assert seg.air_threshold == pytest.approx(SYNTH_AIR_THR + offset)
    assert seg.provenance.get("review_status") != "approved"
    assert not (seg.bone_mask & seg.air_mask).any()
    assert not (seg.air_mask & gt["mucosa_mask"]).any()

    res = residual_bone_height(
        LabelMap(seg.bone_mask, seg.affine),
        LabelMap(seg.air_mask, seg.affine),
        shifted_vol,
        site_lps=gt["site_lps"],
        axis_lps=gt["axis_lps"],
        error_budget_mm=SYNTH_BUDGET_MM,
    )
    assert res.rbh_mm == pytest.approx(gt["gt_rbh_mm"], abs=SYNTH_TOL_MM)


@pytest.mark.parametrize(
    "x_mm,y_mm",
    [
        (0.0, 0.0),
        (4.0, 0.0),
        (-4.0, 0.0),
        (0.0, 6.0),
        (3.0, -5.0),
    ],
)
def test_off_center_curved_floor_sites_match_analytic(phantoms, x_mm, y_mm):
    """Curved sinus floor RBH matches analytic formula at multiple off-center (x, y) sites."""
    gt, vol = phantoms["muc4"]
    seg = segment_sinus_roi(
        vol,
        gt["roi_lps"],
        bone_threshold=SYNTH_BONE_THR,
        air_threshold=SYNTH_AIR_THR,
    )
    bone_lm = LabelMap(seg.bone_mask, seg.affine)
    air_lm = LabelMap(seg.air_mask, seg.affine)

    res = residual_bone_height(
        bone_lm,
        air_lm,
        vol,
        site_lps=(x_mm, y_mm, PS.CREST_Z),
        axis_lps=(0.0, 0.0, 1.0),
        error_budget_mm=SYNTH_BUDGET_MM,
    )
    expected = PS.analytic_rbh_mm(x_mm, y_mm)
    assert res.rbh_mm == pytest.approx(expected, abs=SYNTH_TOL_MM)
    assert res.sinus_floor_point_lps[2] == pytest.approx(PS.sinus_floor_z(x_mm, y_mm), abs=SYNTH_TOL_MM)
    assert res.provenance["bone_mask_source"] == "LabelMap"
    assert res.provenance["sinus_mask_source"] == "LabelMap"


def test_labelmap_integration_and_geometry_error_wrapping(phantoms):
    """LabelMap works seamlessly and grid errors from ivn.geom.grid wrap GeometryError -> SinusError."""
    gt, vol = phantoms["muc0"]
    bone_lm = LabelMap.from_volume(gt["bone_mask"], vol)
    air_lm = LabelMap.from_volume(gt["air_mask"], vol)

    res_lm = residual_bone_height(
        bone_lm,
        air_lm,
        vol,
        site_lps=gt["site_lps"],
        axis_lps=gt["axis_lps"],
        error_budget_mm=SYNTH_BUDGET_MM,
    )
    res_arr = residual_bone_height(
        gt["bone_mask"],
        gt["air_mask"],
        vol,
        site_lps=gt["site_lps"],
        axis_lps=gt["axis_lps"],
        error_budget_mm=SYNTH_BUDGET_MM,
        bone_affine=vol.affine,
        sinus_affine=vol.affine,
    )
    assert res_lm.rbh_mm == pytest.approx(res_arr.rbh_mm, abs=1e-12)

    # Half-voxel shifted LabelMap -> SinusError wrapping GeometryError
    shifted_aff = vol.affine.copy()
    shifted_aff[0, 3] += 0.5 * vol.spacing[0]
    shifted_lm = LabelMap(gt["bone_mask"], shifted_aff)
    with pytest.raises(SinusError) as exc_info:
        residual_bone_height(
            shifted_lm,
            air_lm,
            vol,
            site_lps=gt["site_lps"],
            axis_lps=gt["axis_lps"],
            error_budget_mm=SYNTH_BUDGET_MM,
        )
    assert isinstance(exc_info.value.__cause__, GeometryError)

    # Conflicting explicit bone_affine alongside valid LabelMap -> SinusError wrapping GeometryError
    with pytest.raises(SinusError) as exc_info2:
        residual_bone_height(
            bone_lm,
            air_lm,
            vol,
            site_lps=gt["site_lps"],
            axis_lps=gt["axis_lps"],
            error_budget_mm=SYNTH_BUDGET_MM,
            bone_affine=shifted_aff,
        )
    assert isinstance(exc_info2.value.__cause__, GeometryError)

    # Left-handed volume affine -> SinusError wrapping GeometryError in both entrypoints
    bad_aff = vol.affine.copy()
    bad_aff[:3, 0] = -bad_aff[:3, 0]  # det < 0
    bad_vol = Volume(
        data=vol.data,
        affine=bad_aff,
        spacing=vol.spacing,
        series_uid="SYNTH-BAD-AFFINE",
    )
    with pytest.raises(SinusError) as exc_info3:
        segment_sinus_roi(
            bad_vol,
            gt["roi_lps"],
            bone_threshold=SYNTH_BONE_THR,
            air_threshold=SYNTH_AIR_THR,
        )
    assert isinstance(exc_info3.value.__cause__, GeometryError)

    with pytest.raises(SinusError) as exc_info4:
        residual_bone_height(
            gt["bone_mask"],
            gt["air_mask"],
            bad_vol,
            site_lps=gt["site_lps"],
            axis_lps=gt["axis_lps"],
            error_budget_mm=SYNTH_BUDGET_MM,
        )
    assert isinstance(exc_info4.value.__cause__, GeometryError)

    # Duck-typed object with invalid affine -> SinusError wrapping GeometryError
    with pytest.raises(SinusError) as exc_info5:
        residual_bone_height(
            SimpleNamespace(data=gt["bone_mask"], affine=np.eye(3)),
            air_lm,
            vol,
            site_lps=gt["site_lps"],
            axis_lps=gt["axis_lps"],
            error_budget_mm=SYNTH_BUDGET_MM,
        )
    assert isinstance(exc_info5.value.__cause__, GeometryError)


@pytest.mark.parametrize(
    "deg_x,deg_y",
    [
        (-15.0, 0.0),
        (20.0, 0.0),
        (0.0, 15.0),
        (10.0, -10.0),
    ],
)
def test_oblique_axes_match_analytic_with_and_without_mucosa(phantoms, deg_x, deg_y):
    """Oblique rays in buccal/palatal/mesiodistal/diagonal planes match analytic RBH."""
    vx = math.tan(math.radians(deg_x))
    vy = math.tan(math.radians(deg_y))
    vz = 1.0
    norm = math.sqrt(vx * vx + vy * vy + vz * vz)
    axis = (vx / norm, vy / norm, vz / norm)
    t_gt, p_floor_gt = _analytic_oblique_rbh((0.0, 0.0), axis)

    for key in ("muc0", "muc4", "flip"):
        gt, vol = phantoms[key]
        res = residual_bone_height(
            LabelMap.from_volume(gt["bone_mask"], vol),
            LabelMap.from_volume(gt["air_mask"], vol),
            vol,
            site_lps=gt["site_lps"],
            axis_lps=axis,
            error_budget_mm=SYNTH_BUDGET_MM,
        )
        assert isinstance(res, ResidualBoneHeightResult)
        assert res.rbh_mm == pytest.approx(t_gt, abs=SYNTH_TOL_MM)
        assert res.sinus_floor_point_lps == pytest.approx(p_floor_gt, abs=SYNTH_TOL_MM)
        assert res.crest_point_lps == pytest.approx(gt["site_lps"], abs=SYNTH_TOL_MM)


def test_site_placements_and_fail_closed_locations(phantoms):
    """Mid-bone and coronal sites find exact crest/floor; sites inside mucosa/sinus/roof fail closed."""
    gt, vol = phantoms["muc4"]
    bone_lm = LabelMap.from_volume(gt["bone_mask"], vol)
    air_lm = LabelMap.from_volume(gt["air_mask"], vol)

    # Mid-bone site (inside subantral bone) still measures full crest-to-floor RBH
    res_mid = residual_bone_height(
        bone_lm,
        air_lm,
        vol,
        site_lps=(0.0, 0.0, 7.5),
        axis_lps=(0.0, 0.0, 1.0),
        error_budget_mm=SYNTH_BUDGET_MM,
    )
    assert res_mid.rbh_mm == pytest.approx(gt["gt_rbh_mm"], abs=SYNTH_TOL_MM)
    assert res_mid.crest_point_lps[2] == pytest.approx(PS.CREST_Z, abs=SYNTH_TOL_MM)
    assert res_mid.sinus_floor_point_lps[2] == pytest.approx(PS.SINUS_FLOOR_Z, abs=SYNTH_TOL_MM)

    # Coronal site slightly inferior to crest also finds bony crest and sinus floor
    res_coronal = residual_bone_height(
        bone_lm,
        air_lm,
        vol,
        site_lps=(0.0, 0.0, 3.5),
        axis_lps=(0.0, 0.0, 1.0),
        error_budget_mm=SYNTH_BUDGET_MM,
    )
    assert res_coronal.rbh_mm == pytest.approx(res_mid.rbh_mm, abs=1e-6)

    # Sites inside thickened mucosa, sinus lumen, or sinus roof along +z must fail closed
    for bad_z in (12.0, 16.0, 27.5):
        with pytest.raises(SinusError):
            residual_bone_height(
                bone_lm,
                air_lm,
                vol,
                site_lps=(0.0, 0.0, bad_z),
                axis_lps=(0.0, 0.0, 1.0),
                error_budget_mm=SYNTH_BUDGET_MM,
            )


def test_thin_sinus_floor_surface_mask_accepted_and_reversed_fails_closed(phantoms):
    """A 1-voxel sinus floor surface mask works (both air-side and cortical-exit) and blocks reversed rays."""
    gt, vol = phantoms["muc0"]
    x, y, z = PS.voxel_world(vol.affine, vol.data.shape)
    floor_z = PS.sinus_floor_z(x, y)
    sz = vol.spacing[2]
    in_footprint = (np.abs(x) <= PS.SINUS_HALF_W_X) & (np.abs(y) <= PS.SINUS_HALF_L_Y)

    # 1-voxel mask on the air side immediately above bony floor
    floor_air_side = in_footprint & (z > floor_z) & (z <= floor_z + sz)
    # 1-voxel mask on the cortical bone exit voxels right below bony floor
    floor_bone_side = in_footprint & (z <= floor_z) & (z > floor_z - sz) & gt["bone_mask"]
    assert floor_air_side.any() and floor_bone_side.any()

    for floor_mask in (floor_air_side, floor_bone_side):
        res = residual_bone_height(
            LabelMap.from_volume(gt["bone_mask"], vol),
            LabelMap.from_volume(floor_mask, vol),
            vol,
            site_lps=gt["site_lps"],
            axis_lps=(0.0, 0.0, 1.0),
            error_budget_mm=SYNTH_BUDGET_MM,
        )
        assert res.rbh_mm == pytest.approx(gt["gt_rbh_mm"], abs=SYNTH_TOL_MM)

        # Reversed axis from mid-bone must still fail closed!
        with pytest.raises(SinusError):
            residual_bone_height(
                LabelMap.from_volume(gt["bone_mask"], vol),
                LabelMap.from_volume(floor_mask, vol),
                vol,
                site_lps=(0.0, 0.0, 7.5),
                axis_lps=(0.0, 0.0, -1.0),
                error_budget_mm=SYNTH_BUDGET_MM,
            )


def test_bool_rejection_negative_after_budget_and_step_mm(phantoms):
    """Booleans are rejected everywhere; large error_budget yields negative rbh_after_budget_mm."""
    gt, vol = phantoms["muc0"]
    bone_lm = LabelMap.from_volume(gt["bone_mask"], vol)
    air_lm = LabelMap.from_volume(gt["air_mask"], vol)

    # Bool thresholds rejected
    with pytest.raises(SinusError):
        segment_sinus_roi(vol, gt["roi_lps"], bone_threshold=True, air_threshold=False)  # type: ignore[arg-type]
    with pytest.raises(SinusError):
        segment_sinus_roi(vol, gt["roi_lps"], bone_threshold=SYNTH_BONE_THR, air_threshold=False)  # type: ignore[arg-type]

    # Bool budget, site, axis, step_mm rejected
    with pytest.raises(SinusError):
        residual_bone_height(
            bone_lm, air_lm, vol, site_lps=gt["site_lps"], axis_lps=gt["axis_lps"], error_budget_mm=False  # type: ignore[arg-type]
        )
    with pytest.raises(SinusError):
        residual_bone_height(
            bone_lm, air_lm, vol, site_lps=(False, 0.0, 5.0), axis_lps=gt["axis_lps"], error_budget_mm=0.5  # type: ignore[arg-type]
        )
    with pytest.raises(SinusError):
        residual_bone_height(
            bone_lm, air_lm, vol, site_lps=gt["site_lps"], axis_lps=(False, False, True), error_budget_mm=0.5  # type: ignore[arg-type]
        )
    for bad_step in (0.0, -0.05, float("nan"), float("inf"), True):
        with pytest.raises(SinusError):
            residual_bone_height(
                bone_lm,
                air_lm,
                vol,
                site_lps=gt["site_lps"],
                axis_lps=gt["axis_lps"],
                error_budget_mm=0.5,
                step_mm=bad_step,  # type: ignore[arg-type]
            )

    # Large error_budget_mm produces negative rbh_after_budget_mm (never clamped to 0)
    res_neg = residual_bone_height(
        bone_lm,
        air_lm,
        vol,
        site_lps=gt["site_lps"],
        axis_lps=gt["axis_lps"],
        error_budget_mm=10.0,
    )
    assert res_neg.rbh_after_budget_mm < -4.0
    assert res_neg.rbh_after_budget_mm == pytest.approx(res_neg.rbh_mm - 10.0, abs=1e-9)

    # Zero error_budget_mm is allowed
    res_zero = residual_bone_height(
        bone_lm,
        air_lm,
        vol,
        site_lps=gt["site_lps"],
        axis_lps=gt["axis_lps"],
        error_budget_mm=0.0,
    )
    assert res_zero.rbh_after_budget_mm == pytest.approx(res_zero.rbh_mm, abs=1e-9)

    # Sub-step crossing refinement makes RBH invariant to step_mm across reasonable steps
    res_fine = residual_bone_height(
        bone_lm, air_lm, vol, site_lps=gt["site_lps"], axis_lps=gt["axis_lps"], error_budget_mm=0.5, step_mm=0.02
    )
    res_coarse = residual_bone_height(
        bone_lm, air_lm, vol, site_lps=gt["site_lps"], axis_lps=gt["axis_lps"], error_budget_mm=0.5, step_mm=0.10
    )
    assert res_fine.rbh_mm == pytest.approx(res_coarse.rbh_mm, abs=1e-6)


def test_wrap_around_background_excluded_and_salt_noise_filtered(phantoms):
    """Exterior air/background wrapping the ROI and isolated noise spikes are excluded from sinus masks."""
    gt, vol = phantoms["muc4"]
    noisy_data = vol.data.copy()
    # Inject isolated 1-voxel salt spike inside sinus air on the noisy phantom
    k_mid, j_mid, i_mid = 50, 80, 66
    assert bool(gt["air_mask"][k_mid, j_mid, i_mid])
    noisy_data[k_mid, j_mid, i_mid] = 2500.0
    noisy_vol = Volume(
        data=noisy_data,
        affine=vol.affine.copy(),
        spacing=vol.spacing,
        series_uid="SYNTH-NOISY",
    )
    seg_noisy = segment_sinus_roi(
        noisy_vol,
        gt["roi_lps"],
        bone_threshold=SYNTH_BONE_THR,
        air_threshold=SYNTH_AIR_THR,
    )
    assert not bool(seg_noisy.bone_mask[k_mid, j_mid, i_mid])
    assert not (seg_noisy.air_mask & gt["mucosa_mask"]).any()

    # Loose air_threshold=40.0 captures BACKGROUND_VALUE=0.0 (exterior wrap-around) AND AIR_VALUE=-1000.0
    # while still staying below MUCOSA_VALUE=80.0 (with noise_sd=25 on clean bg, use clean volume below).
    clean_data = np.full(vol.data.shape, PS.BACKGROUND_VALUE, dtype=np.float32)
    clean_data[gt["bone_mask"]] = PS.BONE_VALUE
    clean_data[gt["mucosa_mask"]] = PS.MUCOSA_VALUE
    clean_data[gt["air_mask"]] = PS.AIR_VALUE
    # Add isolated 1-voxel noise spike in air & background
    clean_data[50, 80, 66] = 2000.0  # single bone-like spike inside sinus air
    clean_vol = Volume(
        data=clean_data,
        affine=vol.affine.copy(),
        spacing=vol.spacing,
        series_uid="SYNTH-WRAP-BG",
    )
    seg = segment_sinus_roi(
        clean_vol,
        gt["roi_lps"],
        bone_threshold=SYNTH_BONE_THR,
        air_threshold=40.0,
    )
    # Exterior wrap-around background (0.0) must NOT leak into air_mask
    assert not (seg.air_mask & ~gt["sinus_cavity_mask"]).any()
    # Isolated 1-voxel spike at (50, 80, 66) must NOT leak into bone_mask
    assert not bool(seg.bone_mask[50, 80, 66])
    # Affine in result must be an independent defensive copy
    seg.affine[0, 3] += 999.0
    assert not np.allclose(seg.affine, clean_vol.affine)

    # NaN inside ROI must fail closed
    nan_data = vol.data.copy()
    nan_data[k_mid, j_mid, i_mid] = np.nan
    nan_vol = Volume(data=nan_data, affine=vol.affine.copy(), spacing=vol.spacing, series_uid="SYNTH-NAN")
    with pytest.raises(SinusError):
        segment_sinus_roi(
            nan_vol,
            gt["roi_lps"],
            bone_threshold=SYNTH_BONE_THR,
            air_threshold=SYNTH_AIR_THR,
        )


def test_low_memory_roi_crop_and_ray_sampling():
    """Large volume (160^3 = 4.1M voxels) avoids full-volume float allocations during ROI seg & RBH."""
    n = 160
    spacing = (0.4, 0.4, 0.4)
    aff = np.diag([0.4, 0.4, 0.4, 1.0])
    aff[:3, 3] = [-32.0, -32.0, -32.0]
    data = np.zeros((n, n, n), dtype=np.int16)
    # Small bone slab z in [0, 6] mm (k in [80..95]) and air pocket z in (6, 16] mm (k in [96..120])
    # within x,y in [-8, 8] mm (i,j in [60..100]).
    data[80:96, 60:101, 60:101] = 1200
    data[96:121, 65:96, 65:96] = -1000
    vol = Volume(data=data, affine=aff, spacing=spacing, series_uid="SYNTH-MEM")
    roi_lps = ((-10.0, -10.0, -2.0), (10.0, 10.0, 18.0))

    tracemalloc.start()
    try:
        seg = segment_sinus_roi(vol, roi_lps, bone_threshold=600.0, air_threshold=-400.0)
        _, peak_seg = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    # Full-volume float64 would be 32.8 MB; cropped ROI + 2 bool masks (~8.2 MB) stays well below 20 MB.
    assert peak_seg < 20 * 1024 * 1024

    bone_lm = LabelMap(seg.bone_mask, seg.affine)
    air_lm = LabelMap(seg.air_mask, seg.affine)
    tracemalloc.start()
    try:
        res = residual_bone_height(
            bone_lm,
            air_lm,
            vol,
            site_lps=(0.0, 0.0, 0.0),
            axis_lps=(0.0, 0.0, 1.0),
            error_budget_mm=0.5,
        )
        _, peak_rbh = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    # Ray sampling uses O(N) memory (~tens of KB, strictly < 2 MB even on a 4.1M voxel volume).
    assert peak_rbh < 2 * 1024 * 1024
    # 16 voxels * 0.4 mm = 6.4 mm exact thickness
    assert res.rbh_mm == pytest.approx(6.4, abs=0.05)


# --- WP A2-04c: implant_sinus_protrusion_mm analytic & fail-closed tests ----


def test_implant_sinus_protrusion_mm_analytic_crestal_subcrestal_oblique_and_short(phantoms):
    """Analytic verification of implant_sinus_protrusion_mm (crestal, subcrestal 1mm, 15 deg, short, None)."""
    import ivn.sinus as sinus_mod

    assert "implant_sinus_protrusion_mm" in sinus_mod.__all__

    # 1. Exact closed-form synthetic ResidualBoneHeightResult (vertical axis, RBH = 5.0 mm).
    crest = (0.0, 0.0, 5.0)
    floor = (0.0, 0.0, 10.0)
    axis_z = (0.0, 0.0, 1.0)
    rbh_exact = ResidualBoneHeightResult(
        rbh_mm=5.0,
        rbh_after_budget_mm=4.5,
        error_budget_mm=0.5,
        discretization_mm=0.2,
        crest_point_lps=crest,
        sinus_floor_point_lps=floor,
        site_lps=crest,
        axis_lps=axis_z,
    )

    # Platform at crest: t_floor == rbh_mm == 5.0 -> protrusion == 10.0 - 5.0 == 5.0.
    p_crest = implant_sinus_protrusion_mm(rbh_exact, crest, axis_z, 10.0)
    assert p_crest == pytest.approx(5.0, abs=1e-12)

    # Platform 1.0 mm subcrestal: t_floor == rbh_mm - 1.0 == 4.0 -> protrusion increases by +1.0 mm (6.0 vs 5.0).
    platform_sub1 = (0.0, 0.0, 6.0)
    p_sub1 = implant_sinus_protrusion_mm(rbh_exact, platform_sub1, axis_z, 10.0)
    assert p_sub1 == pytest.approx(6.0, abs=1e-12)
    assert p_sub1 - (10.0 - rbh_exact.rbh_mm) == pytest.approx(1.0, abs=1e-12)

    # Platform 1.0 mm supracrestal: t_floor == rbh_mm + 1.0 == 6.0 -> protrusion == 4.0.
    platform_supra1 = (0.0, 0.0, 4.0)
    p_supra1 = implant_sinus_protrusion_mm(rbh_exact, platform_supra1, axis_z, 10.0)
    assert p_supra1 == pytest.approx(4.0, abs=1e-12)

    # Short implants (length_mm < t_floor and length_mm == t_floor) -> exactly 0.0.
    assert implant_sinus_protrusion_mm(rbh_exact, crest, axis_z, 4.0) == 0.0
    assert implant_sinus_protrusion_mm(rbh_exact, crest, axis_z, 5.0) == 0.0
    # Same 4.5 mm implant is non-protruding at crest (t_floor=5.0) but protrudes 0.5 mm when 1 mm subcrestal (t_floor=4.0)!
    assert implant_sinus_protrusion_mm(rbh_exact, crest, axis_z, 4.5) == 0.0
    assert implant_sinus_protrusion_mm(rbh_exact, platform_sub1, axis_z, 4.5) == pytest.approx(0.5, abs=1e-12)

    # 2. Exact oblique 15-deg axis (crestal & 1.0 mm subcrestal along oblique axis).
    th15 = math.radians(15.0)
    axis_15 = (math.sin(th15), 0.0, math.cos(th15))
    t_gt_15, floor_gt_15 = _analytic_oblique_rbh((0.0, 0.0), axis_15)
    rbh_15_exact = ResidualBoneHeightResult(
        rbh_mm=t_gt_15,
        rbh_after_budget_mm=t_gt_15 - 0.5,
        error_budget_mm=0.5,
        discretization_mm=0.2,
        crest_point_lps=(0.0, 0.0, PS.CREST_Z),
        sinus_floor_point_lps=floor_gt_15,
        site_lps=(0.0, 0.0, PS.CREST_Z),
        axis_lps=axis_15,
    )
    p15_crest = implant_sinus_protrusion_mm(rbh_15_exact, (0.0, 0.0, PS.CREST_Z), axis_15, 10.0)
    assert p15_crest == pytest.approx(10.0 - t_gt_15, abs=1e-12)
    # Unrounded float (R1): t_gt_15 is irrational -> protrusion does not snap to 3 decimals.
    assert abs(p15_crest - round(p15_crest, 3)) > 1e-6

    sub1_15 = (
        1.0 * axis_15[0],
        1.0 * axis_15[1],
        PS.CREST_Z + 1.0 * axis_15[2],
    )
    p15_sub1 = implant_sinus_protrusion_mm(rbh_15_exact, sub1_15, axis_15, 10.0)
    assert p15_sub1 == pytest.approx(10.0 - (t_gt_15 - 1.0), abs=1e-12)
    assert (p15_sub1 - p15_crest) == pytest.approx(1.0, abs=1e-12)

    # 3. End-to-end with residual_bone_height on phantom_sinus (4.0 mm mucosa, vertical & 15 deg).
    gt, vol = phantoms["muc4"]
    bone_lm = LabelMap.from_volume(gt["bone_mask"], vol)
    air_lm = LabelMap.from_volume(gt["air_mask"], vol)
    rbh_ph_sub = residual_bone_height(
        bone_lm,
        air_lm,
        vol,
        site_lps=(0.0, 0.0, PS.CREST_Z + 1.0),
        axis_lps=axis_z,
        error_budget_mm=SYNTH_BUDGET_MM,
    )
    # Platform right at measured crest_point_lps -> protrusion == length - rbh_mm.
    p_ph_crest = implant_sinus_protrusion_mm(rbh_ph_sub, rbh_ph_sub.crest_point_lps, axis_z, 10.0)
    assert p_ph_crest == pytest.approx(10.0 - rbh_ph_sub.rbh_mm, abs=1e-12)
    # Platform 1.0 mm subcrestal from crest_point_lps -> protrusion increases by +1.0 mm.
    ph_sub1 = (
        rbh_ph_sub.crest_point_lps[0],
        rbh_ph_sub.crest_point_lps[1],
        rbh_ph_sub.crest_point_lps[2] + 1.0,
    )
    p_ph_sub1 = implant_sinus_protrusion_mm(rbh_ph_sub, ph_sub1, axis_z, 10.0)
    assert (p_ph_sub1 - p_ph_crest) == pytest.approx(1.0, abs=1e-12)
    assert p_ph_sub1 == pytest.approx(10.0 - (PS.analytic_rbh_mm(0.0, 0.0) - 1.0), abs=SYNTH_TOL_MM)

    rbh_ph_15 = residual_bone_height(
        bone_lm,
        air_lm,
        vol,
        site_lps=(0.0, 0.0, PS.CREST_Z),
        axis_lps=axis_15,
        error_budget_mm=SYNTH_BUDGET_MM,
    )
    ph15_sub1 = tuple(c + 1.0 * a for c, a in zip(rbh_ph_15.crest_point_lps, axis_15))
    p_ph15_crest = implant_sinus_protrusion_mm(rbh_ph_15, rbh_ph_15.crest_point_lps, axis_15, 10.0)
    p_ph15_sub1 = implant_sinus_protrusion_mm(rbh_ph_15, ph15_sub1, axis_15, 10.0)
    assert p_ph15_crest == pytest.approx(10.0 - t_gt_15, abs=SYNTH_TOL_MM)
    assert (p_ph15_sub1 - p_ph15_crest) == pytest.approx(1.0, abs=1e-12)

    # 4. rbh_result=None with valid geometry inputs -> fail-closed None.
    assert implant_sinus_protrusion_mm(None, crest, axis_z, 10.0) is None
    assert implant_sinus_protrusion_mm(None, np.array(crest), np.array(axis_15), 8.5) is None


def test_implant_sinus_protrusion_mm_fail_closed_validation():
    """Invalid length, axis, platform, or rbh_result raise SinusError (never return 0.0)."""
    crest = (0.0, 0.0, 5.0)
    axis_z = (0.0, 0.0, 1.0)
    rbh = ResidualBoneHeightResult(
        rbh_mm=5.0,
        rbh_after_budget_mm=4.5,
        error_budget_mm=0.5,
        discretization_mm=0.2,
        crest_point_lps=crest,
        sinus_floor_point_lps=(0.0, 0.0, 10.0),
        site_lps=crest,
        axis_lps=axis_z,
    )

    # Invalid length_mm (zero, negative, bool, NaN, Inf, None, str) — fails even when rbh_result is None.
    for bad_len in (0.0, -0.01, -10.0, True, False, float("nan"), float("inf"), float("-inf"), None, "10"):
        for r_arg in (rbh, None):
            with pytest.raises(SinusError):
                implant_sinus_protrusion_mm(r_arg, crest, axis_z, bad_len)  # type: ignore[arg-type]

    # Invalid / non-unit / zero / bool axis_lps.
    for bad_axis in (
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 2.0),
        (0.0, 0.0, 0.99),
        (float("nan"), 0.0, 1.0),
        (float("inf"), 0.0, 0.0),
        (False, False, True),
        (0.0, 1.0),
        None,
    ):
        with pytest.raises(SinusError):
            implant_sinus_protrusion_mm(rbh, crest, bad_axis, 10.0)  # type: ignore[arg-type]

    # Misaligned / reversed axis_lps relative to rbh_result.axis_lps -> SinusError fail closed.
    th15 = math.radians(15.0)
    for misaligned_axis in (
        (0.0, 0.0, -1.0),                      # reversed (dot = -1.0)
        (1.0, 0.0, 0.0),                       # perpendicular (dot = 0.0)
        (math.sin(th15), 0.0, math.cos(th15)), # 15 deg off (dot = 0.966 < 0.999)
    ):
        with pytest.raises(SinusError):
            implant_sinus_protrusion_mm(rbh, crest, misaligned_axis, 10.0)

    # Invalid platform_lps.
    for bad_plat in (
        (float("nan"), 0.0, 5.0),
        (0.0, float("inf"), 5.0),
        (False, 0.0, 5.0),
        (0.0, 5.0),
        None,
        "0,0,5",
    ):
        with pytest.raises(SinusError):
            implant_sinus_protrusion_mm(rbh, bad_plat, axis_z, 10.0)  # type: ignore[arg-type]

    # Invalid rbh_result type or corrupted rbh_result fields.
    for bad_rbh in ({}, "rbh", 5.0, [5.0]):
        with pytest.raises(SinusError):
            implant_sinus_protrusion_mm(bad_rbh, crest, axis_z, 10.0)  # type: ignore[arg-type]

    bad_floor_rbh = ResidualBoneHeightResult(
        rbh_mm=5.0,
        rbh_after_budget_mm=4.5,
        error_budget_mm=0.5,
        discretization_mm=0.2,
        crest_point_lps=crest,
        sinus_floor_point_lps=(0.0, 0.0, float("nan")),
        site_lps=crest,
        axis_lps=axis_z,
    )
    with pytest.raises(SinusError):
        implant_sinus_protrusion_mm(bad_floor_rbh, crest, axis_z, 10.0)

    bad_axis_rbh = ResidualBoneHeightResult(
        rbh_mm=5.0,
        rbh_after_budget_mm=4.5,
        error_budget_mm=0.5,
        discretization_mm=0.2,
        crest_point_lps=crest,
        sinus_floor_point_lps=(0.0, 0.0, 10.0),
        site_lps=crest,
        axis_lps=(0.0, 0.0, 2.0),
    )
    with pytest.raises(SinusError):
        implant_sinus_protrusion_mm(bad_axis_rbh, crest, axis_z, 10.0)

    # SHOULD-FIX-2: corrupted rbh_result.rbh_mm (<=0, NaN, Inf, bool) or crest_point_lps fails closed.
    for bad_rbh_mm in (0.0, -1.0, float("nan"), float("inf"), True, False):
        corrupt_rbh = ResidualBoneHeightResult(
            rbh_mm=bad_rbh_mm,  # type: ignore[arg-type]
            rbh_after_budget_mm=4.5,
            error_budget_mm=0.5,
            discretization_mm=0.2,
            crest_point_lps=crest,
            sinus_floor_point_lps=(0.0, 0.0, 10.0),
            site_lps=crest,
            axis_lps=axis_z,
        )
        with pytest.raises(SinusError):
            implant_sinus_protrusion_mm(corrupt_rbh, crest, axis_z, 10.0)

    for bad_crest in ((float("nan"), 0.0, 5.0), (0.0, float("inf"), 5.0), (False, 0.0, 5.0), (0.0, 5.0)):
        corrupt_crest_rbh = ResidualBoneHeightResult(
            rbh_mm=5.0,
            rbh_after_budget_mm=4.5,
            error_budget_mm=0.5,
            discretization_mm=0.2,
            crest_point_lps=bad_crest,  # type: ignore[arg-type]
            sinus_floor_point_lps=(0.0, 0.0, 10.0),
            site_lps=crest,
            axis_lps=axis_z,
        )
        with pytest.raises(SinusError):
            implant_sinus_protrusion_mm(corrupt_crest_rbh, crest, axis_z, 10.0)

    # SHOULD-FIX-1: object-dtype numpy arrays in implant_sinus_protrusion_mm raise SinusError (never AttributeError).
    for bad_obj in (
        np.array([None, 0.0, 5.0], dtype=object),
        np.array(["0", "0", "1"], dtype=object),
        np.array([True, 0.0, 1.0], dtype=object),
    ):
        with pytest.raises(SinusError):
            implant_sinus_protrusion_mm(rbh, bad_obj, axis_z, 10.0)
        with pytest.raises(SinusError):
            implant_sinus_protrusion_mm(rbh, crest, bad_obj, 10.0)
