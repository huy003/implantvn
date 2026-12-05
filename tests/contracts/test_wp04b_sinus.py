"""Contract WP-04bc (maxillary sinus segmentation & RBH) + phantom unit tests.

Contract tests for ``ivn.sinus`` are marked ``@pytest.mark.xfail(strict=True)``
until WP A2-04 implements ``ivn/sinus.py``. When A2-04 is complete, remove the
``xfail`` markers (strict=True converts XPASS into a reminder failure).

All thresholds and tolerances below marked ``THAM_SO_MO`` are SYNTHETIC test
parameters only — NOT clinical thresholds. Final clinical parameters must be
reviewed and approved by Lead / clinician.
"""
from __future__ import annotations

import dataclasses
import inspect
import math
from types import SimpleNamespace

import numpy as np
import pytest

from ivn.geom import phantom_sinus as PS
from ivn.geom.dicom_io import load_series
from ivn.geom.grid import LabelMap
from ivn.sinus import (
    ResidualBoneHeightResult,
    SinusError,
    SinusSegmentationResult,
    residual_bone_height,
    segment_sinus_roi,
)

# THAM_SO_MO: open parameters for synthetic tests ONLY (Lead/clinician to finalize).
THAM_SO_MO_RBH_TOL_MM = 0.40          # <= max(spacing) = 0.40 mm discretization tolerance
THAM_SO_MO_SYNTH_BONE_THRESHOLD = 600.0   # synthetic gray-value separation (bone=1200, mucosa=80)
THAM_SO_MO_SYNTH_AIR_THRESHOLD = -400.0   # synthetic gray-value separation (air=-1000, mucosa=80)
THAM_SO_MO_ERROR_BUDGET_MM = 0.50         # synthetic test error budget (not clinical)


@pytest.fixture(scope="module")
def sinus_no_mucosa(tmp_path_factory):
    d = tmp_path_factory.mktemp("sinus_no_mucosa")
    gt = PS.write_sinus_phantom(d, mucosa_thickness_mm=0.0, seed=0)
    vol = load_series(d)
    return d, gt, vol


@pytest.fixture(scope="module")
def sinus_thick_mucosa(tmp_path_factory):
    d = tmp_path_factory.mktemp("sinus_thick_mucosa")
    gt = PS.write_sinus_phantom(d, mucosa_thickness_mm=4.0, seed=1)
    vol = load_series(d)
    return d, gt, vol


@pytest.fixture(scope="module")
def sinus_flipped(tmp_path_factory):
    d = tmp_path_factory.mktemp("sinus_flipped")
    gt = PS.write_sinus_phantom(
        d,
        mucosa_thickness_mm=0.0,
        row_dir=(-1, 0, 0),
        col_dir=(0, 1, 0),
        seed=2,
    )
    vol = load_series(d)
    return d, gt, vol


def _column_z_span_mm(mask: np.ndarray, vol, x_mm: float, y_mm: float) -> tuple[float, float, float]:
    """Measure voxel-span [z_min_surface, z_max_surface, height_mm] along +z at (x_mm, y_mm)."""
    ijk = vol.lps_to_index([[x_mm, y_mm, PS.CREST_Z]])[0]
    i = int(round(float(ijk[0])))
    j = int(round(float(ijk[1])))
    col_mask = mask[:, j, i]
    ks = np.nonzero(col_mask)[0]
    assert ks.size > 0, f"Empty column at ({x_mm}, {y_mm})"
    zs = vol.index_to_lps(np.c_[np.full(ks.size, i), np.full(ks.size, j), ks])[:, 2]
    sz = vol.spacing[2]
    z_lo = float(zs.min() - 0.5 * sz)
    z_hi = float(zs.max() + 0.5 * sz)
    return z_lo, z_hi, float(ks.size * sz)


def _assert_segmentation_valid(seg: SinusSegmentationResult, gt: dict, vol) -> None:
    """Assert segmentation masks are disjoint, inside ROI, exclude mucosa/background, and match affine."""
    assert isinstance(seg, SinusSegmentationResult)
    assert seg.bone_mask.dtype == bool and seg.air_mask.dtype == bool
    assert seg.bone_mask.shape == vol.data.shape and seg.air_mask.shape == vol.data.shape
    assert seg.affine.shape == (4, 4)
    assert np.allclose(seg.affine, vol.affine, atol=1e-6)
    assert seg.bone_mask.any() and seg.air_mask.any()
    assert not (seg.bone_mask & seg.air_mask).any()

    x, y, z = PS.voxel_world(vol.affine, vol.data.shape)
    (x0, y0, z0), (x1, y1, z1) = gt["roi_lps"]
    in_roi = (
        (x >= x0 - 1e-6)
        & (x <= x1 + 1e-6)
        & (y >= y0 - 1e-6)
        & (y <= y1 + 1e-6)
        & (z >= z0 - 1e-6)
        & (z <= z1 + 1e-6)
    )
    assert not (seg.bone_mask & ~in_roi).any()
    assert not (seg.air_mask & ~in_roi).any()
    assert not (seg.air_mask & gt["mucosa_mask"]).any()
    assert not (seg.bone_mask & gt["mucosa_mask"]).any()
    assert not (seg.air_mask & ~gt["sinus_cavity_mask"]).any()
    assert not (seg.bone_mask & gt["air_mask"]).any()
    assert seg.bone_mask.sum() >= 0.98 * (gt["bone_mask"] & in_roi).sum()
    assert seg.air_mask.sum() >= 0.98 * (gt["air_mask"] & in_roi).sum()


# --- Non-xfail unit tests for phantom_sinus.py & stub signature ----------


def test_phantom_loads_cleanly_via_load_series(sinus_no_mucosa, sinus_thick_mucosa):
    for _, gt, vol in (sinus_no_mucosa, sinus_thick_mucosa):
        assert vol.spacing == pytest.approx((0.30, 0.25, 0.40))
        assert vol.data.shape == gt["shape"]
        assert np.allclose(vol.affine, gt["affine"], atol=1e-6)
        zs = vol.index_to_lps(np.c_[np.zeros(5), np.zeros(5), np.arange(5)])[:, 2]
        assert np.all(np.diff(zs) > 0)


def test_phantom_masks_disjoint_and_intensity_bands(sinus_no_mucosa, sinus_thick_mucosa):
    _, gt0, vol0 = sinus_no_mucosa
    _, gt4, vol4 = sinus_thick_mucosa

    for gt, vol in ((gt0, vol0), (gt4, vol4)):
        bone, air, muc = gt["bone_mask"], gt["air_mask"], gt["mucosa_mask"]
        assert bone.dtype == bool and air.dtype == bool and muc.dtype == bool
        assert bone.shape == vol.data.shape
        assert not (bone & air).any()
        assert not (bone & muc).any()
        assert not (air & muc).any()
        assert float(vol.data[bone].mean()) == pytest.approx(PS.BONE_VALUE, abs=5.0)
        assert float(vol.data[air].mean()) == pytest.approx(PS.AIR_VALUE, abs=15.0)
        assert vol.data[bone].min() > THAM_SO_MO_SYNTH_BONE_THRESHOLD
        assert vol.data[air].max() < THAM_SO_MO_SYNTH_AIR_THRESHOLD

    assert not gt0["mucosa_mask"].any()
    assert gt4["mucosa_mask"].any()
    muc_vals = vol4.data[gt4["mucosa_mask"]]
    assert float(muc_vals.mean()) == pytest.approx(PS.MUCOSA_VALUE, abs=5.0)
    assert muc_vals.min() > THAM_SO_MO_SYNTH_AIR_THRESHOLD
    assert muc_vals.max() < THAM_SO_MO_SYNTH_BONE_THRESHOLD


def test_phantom_analytic_rbh_unchanged_with_and_without_mucosa(sinus_no_mucosa, sinus_thick_mucosa):
    _, gt0, vol0 = sinus_no_mucosa
    _, gt4, vol4 = sinus_thick_mucosa

    assert gt0["gt_rbh_mm"] == pytest.approx(5.0)
    assert gt4["gt_rbh_mm"] == pytest.approx(5.0)
    assert PS.analytic_rbh_mm(0.0, 0.0) == pytest.approx(5.0)
    assert PS.analytic_rbh_mm(4.0, 0.0) == pytest.approx(5.8)
    assert np.array_equal(gt0["bone_mask"], gt4["bone_mask"])

    for x_site, y_site in ((0.0, 0.0), (4.0, 0.0)):
        # Restrict below SINUS_ROOF_Z to measure only subantral alveolar bone (not sinus roof).
        _, _, z0 = PS.voxel_world(vol0.affine, vol0.data.shape)
        subantral0 = gt0["bone_mask"] & (z0 < PS.SINUS_ROOF_Z)
        subantral4 = gt4["bone_mask"] & (z0 < PS.SINUS_ROOF_Z)
        _, _, h0 = _column_z_span_mm(subantral0, vol0, x_site, y_site)
        _, _, h4 = _column_z_span_mm(subantral4, vol4, x_site, y_site)
        expected = PS.analytic_rbh_mm(x_site, y_site)
        assert h0 == pytest.approx(expected, abs=0.5 * vol0.spacing[2] + 1e-6)
        assert h4 == pytest.approx(expected, abs=0.5 * vol4.spacing[2] + 1e-6)


def test_phantom_mucosa_shifts_air_boundary_without_altering_bony_floor(
    sinus_no_mucosa, sinus_thick_mucosa
):
    _, gt0, vol0 = sinus_no_mucosa
    _, gt4, vol4 = sinus_thick_mucosa

    _, _, z0 = PS.voxel_world(vol0.affine, vol0.data.shape)
    subantral0 = gt0["bone_mask"] & (z0 < PS.SINUS_ROOF_Z)
    subantral4 = gt4["bone_mask"] & (z0 < PS.SINUS_ROOF_Z)

    _, floor0, _ = _column_z_span_mm(subantral0, vol0, 0.0, 0.0)
    _, floor4, _ = _column_z_span_mm(subantral4, vol4, 0.0, 0.0)
    assert floor0 == pytest.approx(floor4, abs=1e-6)

    air_lo0, _, _ = _column_z_span_mm(gt0["air_mask"], vol0, 0.0, 0.0)
    air_lo4, _, _ = _column_z_span_mm(gt4["air_mask"], vol4, 0.0, 0.0)
    muc_lo4, muc_hi4, muc_h4 = _column_z_span_mm(gt4["mucosa_mask"], vol4, 0.0, 0.0)

    assert air_lo0 == pytest.approx(PS.SINUS_FLOOR_Z, abs=0.5 * vol0.spacing[2] + 1e-6)
    assert air_lo4 - air_lo0 == pytest.approx(4.0, abs=1e-6)
    assert muc_lo4 == pytest.approx(floor4, abs=1e-6)
    assert muc_hi4 == pytest.approx(air_lo4, abs=1e-6)
    assert muc_h4 == pytest.approx(4.0, abs=1e-6)


def test_phantom_flipped_orientation_loads_and_preserves_geometry(sinus_flipped):
    _, gt, vol = sinus_flipped
    assert vol.spacing == pytest.approx((0.30, 0.25, 0.40))
    assert np.allclose(vol.affine, gt["affine"], atol=1e-6)
    _, _, z = PS.voxel_world(vol.affine, vol.data.shape)
    subantral = gt["bone_mask"] & (z < PS.SINUS_ROOF_Z)
    _, _, h = _column_z_span_mm(subantral, vol, 0.0, 0.0)
    assert h == pytest.approx(gt["gt_rbh_mm"], abs=0.5 * vol.spacing[2] + 1e-6)


def test_phantom_helpers_broadcast_and_validate_grid():
    xs = np.array([0.0, 4.0])
    m0 = PS.mucosa_fn(xs, 0.0, 11.0, mucosa_thickness_mm=0.0)
    assert m0.shape == (2,) and m0.dtype == bool and not m0.any()
    m4 = PS.mucosa_fn(xs, 0.0, 11.0, mucosa_thickness_mm=4.0)
    assert np.array_equal(m4, np.array([True, True]))

    with pytest.raises(ValueError, match="spacing"):
        PS.make_grid((1, 0, 0), (0, 1, 0), (0.3, float("nan"), 0.4))
    with pytest.raises(ValueError, match="spacing"):
        PS.make_grid((1, 0, 0), (0, 1, 0), (0.3, 0.25))
    with pytest.raises(ValueError, match="axis-aligned"):
        PS.make_grid((0.8, 0.6, 0.0), (-0.6, 0.8, 0.0), (0.3, 0.25, 0.4))


def test_sinus_api_requires_explicit_thresholds_and_budget(sinus_no_mucosa):
    _, gt, vol = sinus_no_mucosa
    seg_fields = {f.name for f in dataclasses.fields(SinusSegmentationResult)}
    assert {"bone_mask", "air_mask", "affine"}.issubset(seg_fields)

    sig_seg = inspect.signature(segment_sinus_roi)
    assert sig_seg.parameters["bone_threshold"].default is inspect.Parameter.empty
    assert sig_seg.parameters["air_threshold"].default is inspect.Parameter.empty

    sig_rbh = inspect.signature(residual_bone_height)
    assert sig_rbh.parameters["error_budget_mm"].default is inspect.Parameter.empty
    assert "bone_affine" in sig_rbh.parameters and "sinus_affine" in sig_rbh.parameters

    with pytest.raises(TypeError):
        segment_sinus_roi(vol, gt["roi_lps"])  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        residual_bone_height(
            LabelMap.from_volume(gt["bone_mask"], vol),
            LabelMap.from_volume(gt["air_mask"], vol),
            vol,
            site_lps=gt["site_lps"],
            axis_lps=gt["axis_lps"],
        )  # type: ignore[call-arg]


# --- Contract tests for ivn.sinus (xfail strict until A2-04) -------------


def test_rbh_without_mucosa_matches_analytic_gt(sinus_no_mucosa):
    """Test 1: RBH without mucosa matches analytic gt_rbh_mm within THAM_SO_MO tolerance."""
    _, gt, vol = sinus_no_mucosa
    seg = segment_sinus_roi(
        vol,
        gt["roi_lps"],
        bone_threshold=THAM_SO_MO_SYNTH_BONE_THRESHOLD,
        air_threshold=THAM_SO_MO_SYNTH_AIR_THRESHOLD,
    )
    _assert_segmentation_valid(seg, gt, vol)

    res = residual_bone_height(
        seg.bone_mask,
        seg.air_mask,
        vol,
        site_lps=gt["site_lps"],
        axis_lps=gt["axis_lps"],
        error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
        bone_affine=seg.affine,
        sinus_affine=seg.affine,
    )
    assert isinstance(res, ResidualBoneHeightResult)
    assert res.rbh_mm == pytest.approx(gt["gt_rbh_mm"], abs=THAM_SO_MO_RBH_TOL_MM)
    assert res.error_budget_mm == pytest.approx(THAM_SO_MO_ERROR_BUDGET_MM)
    assert res.rbh_after_budget_mm == pytest.approx(
        res.rbh_mm - THAM_SO_MO_ERROR_BUDGET_MM, abs=1e-6
    )
    assert res.discretization_mm > 0.0
    assert res.crest_point_lps[2] == pytest.approx(PS.CREST_Z, abs=THAM_SO_MO_RBH_TOL_MM)
    assert res.sinus_floor_point_lps[2] == pytest.approx(PS.SINUS_FLOOR_Z, abs=THAM_SO_MO_RBH_TOL_MM)

    # Also verify LabelMap-like objects carrying .data + .affine are accepted identically.
    res_lm = residual_bone_height(
        SimpleNamespace(data=seg.bone_mask, affine=seg.affine),
        SimpleNamespace(data=seg.air_mask, affine=seg.affine),
        vol,
        site_lps=gt["site_lps"],
        axis_lps=gt["axis_lps"],
        error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
    )
    assert res_lm.rbh_mm == pytest.approx(res.rbh_mm, abs=1e-6)

    # Curved sinus floor verifies RBH is evaluated at site_lps rather than ROI minimum.
    res_off = residual_bone_height(
        LabelMap(seg.bone_mask, seg.affine),
        LabelMap(seg.air_mask, seg.affine),
        vol,
        site_lps=(4.0, 0.0, PS.CREST_Z),
        axis_lps=gt["axis_lps"],
        error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
    )
    assert res_off.rbh_mm == pytest.approx(PS.analytic_rbh_mm(4.0, 0.0), abs=THAM_SO_MO_RBH_TOL_MM)
    assert res_off.crest_point_lps[2] == pytest.approx(PS.CREST_Z, abs=THAM_SO_MO_RBH_TOL_MM)
    assert res_off.sinus_floor_point_lps[2] == pytest.approx(
        PS.sinus_floor_z(4.0, 0.0), abs=THAM_SO_MO_RBH_TOL_MM
    )
    assert res_off.error_budget_mm == pytest.approx(THAM_SO_MO_ERROR_BUDGET_MM)


def test_rbh_with_thick_mucosa_still_matches_bone_not_air(sinus_thick_mucosa):
    """Test 2: With 4.0 mm mucosa, RBH still matches gt_rbh_mm (bone mask, NOT air boundary)."""
    _, gt, vol = sinus_thick_mucosa
    seg = segment_sinus_roi(
        vol,
        gt["roi_lps"],
        bone_threshold=THAM_SO_MO_SYNTH_BONE_THRESHOLD,
        air_threshold=THAM_SO_MO_SYNTH_AIR_THRESHOLD,
    )
    _assert_segmentation_valid(seg, gt, vol)

    res_seg = residual_bone_height(
        seg.bone_mask,
        seg.air_mask,
        vol,
        site_lps=gt["site_lps"],
        axis_lps=gt["axis_lps"],
        error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
        bone_affine=seg.affine,
        sinus_affine=seg.affine,
    )
    # Also test directly against GT masks where air_mask starts +4.0 mm above the bony floor.
    res_gt = residual_bone_height(
        gt["bone_mask"],
        gt["air_mask"],
        vol,
        site_lps=gt["site_lps"],
        axis_lps=gt["axis_lps"],
        error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
        bone_affine=gt["affine"],
        sinus_affine=gt["affine"],
    )
    for r in (res_seg, res_gt):
        assert r.rbh_mm == pytest.approx(gt["gt_rbh_mm"], abs=THAM_SO_MO_RBH_TOL_MM)
        assert r.crest_point_lps[2] == pytest.approx(PS.CREST_Z, abs=THAM_SO_MO_RBH_TOL_MM)
        assert r.sinus_floor_point_lps[2] == pytest.approx(PS.SINUS_FLOOR_Z, abs=THAM_SO_MO_RBH_TOL_MM)
        assert r.sinus_floor_point_lps[2] < PS.SINUS_FLOOR_Z + gt["mucosa_thickness_mm"] - 2.0
        assert r.error_budget_mm == pytest.approx(THAM_SO_MO_ERROR_BUDGET_MM)
        assert abs(r.rbh_mm - (gt["gt_rbh_mm"] + gt["mucosa_thickness_mm"])) > 3.0


def test_flipped_acquisition_gives_identical_rbh(sinus_no_mucosa, sinus_flipped):
    """Test 3: Flipped orientation (row_dir=(-1,0,0)) gives identical RBH within tolerance."""
    _, gt_std, vol_std = sinus_no_mucosa
    _, gt_flip, vol_flip = sinus_flipped

    seg_std = segment_sinus_roi(
        vol_std,
        gt_std["roi_lps"],
        bone_threshold=THAM_SO_MO_SYNTH_BONE_THRESHOLD,
        air_threshold=THAM_SO_MO_SYNTH_AIR_THRESHOLD,
    )
    _assert_segmentation_valid(seg_std, gt_std, vol_std)
    res_std = residual_bone_height(
        seg_std.bone_mask,
        seg_std.air_mask,
        vol_std,
        site_lps=gt_std["site_lps"],
        axis_lps=gt_std["axis_lps"],
        error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
        bone_affine=seg_std.affine,
        sinus_affine=seg_std.affine,
    )

    seg_flip = segment_sinus_roi(
        vol_flip,
        gt_flip["roi_lps"],
        bone_threshold=THAM_SO_MO_SYNTH_BONE_THRESHOLD,
        air_threshold=THAM_SO_MO_SYNTH_AIR_THRESHOLD,
    )
    _assert_segmentation_valid(seg_flip, gt_flip, vol_flip)
    res_flip = residual_bone_height(
        seg_flip.bone_mask,
        seg_flip.air_mask,
        vol_flip,
        site_lps=gt_flip["site_lps"],
        axis_lps=gt_flip["axis_lps"],
        error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
        bone_affine=seg_flip.affine,
        sinus_affine=seg_flip.affine,
    )

    assert res_flip.rbh_mm == pytest.approx(gt_flip["gt_rbh_mm"], abs=THAM_SO_MO_RBH_TOL_MM)
    assert res_flip.rbh_mm == pytest.approx(res_std.rbh_mm, abs=THAM_SO_MO_RBH_TOL_MM)
    assert res_flip.crest_point_lps[2] == pytest.approx(PS.CREST_Z, abs=THAM_SO_MO_RBH_TOL_MM)
    assert res_flip.sinus_floor_point_lps[2] == pytest.approx(
        PS.SINUS_FLOOR_Z, abs=THAM_SO_MO_RBH_TOL_MM
    )


def test_residual_bone_height_outside_fov_fails_closed(sinus_no_mucosa):
    """Test 4: Site outside FOV or off-anatomy ray raises SinusError (never returns 0 or safe)."""
    _, gt, vol = sinus_no_mucosa
    bone_lm = LabelMap.from_volume(gt["bone_mask"], vol)
    air_lm = LabelMap.from_volume(gt["air_mask"], vol)
    with pytest.raises(SinusError):
        residual_bone_height(
            bone_lm,
            air_lm,
            vol,
            site_lps=(0.0, 0.0, 60.0),
            axis_lps=gt["axis_lps"],
            error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
        )
    with pytest.raises(SinusError):
        residual_bone_height(
            bone_lm,
            air_lm,
            vol,
            site_lps=(15.0, 15.0, PS.CREST_Z),
            axis_lps=gt["axis_lps"],
            error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
        )


def test_ray_traversing_bone_without_sinus_fails_closed(sinus_no_mucosa):
    """Fail closed when ray passes through bone without entering sinus_floor_or_cavity_mask."""
    _, gt, vol = sinus_no_mucosa
    bone_lm = LabelMap.from_volume(gt["bone_mask"], vol)
    air_lm = LabelMap.from_volume(gt["air_mask"], vol)
    # Posterior cortical wall at y=14.5 has ~24 mm of bone along +z and 0 sinus voxels.
    with pytest.raises(SinusError):
        residual_bone_height(
            bone_lm,
            air_lm,
            vol,
            site_lps=(0.0, 14.5, PS.CREST_Z),
            axis_lps=(0.0, 0.0, 1.0),
            error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
        )
    # Reversed axis pointing inferiorly away from the sinus must fail closed.
    for z_start in (PS.CREST_Z, 7.5):
        with pytest.raises(SinusError):
            residual_bone_height(
                bone_lm,
                air_lm,
                vol,
                site_lps=(0.0, 0.0, z_start),
                axis_lps=(0.0, 0.0, -1.0),
                error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
            )


def test_empty_masks_fail_closed(sinus_no_mucosa):
    """Test 5: Empty bone mask or empty sinus mask raises SinusError."""
    _, gt, vol = sinus_no_mucosa
    bone_lm = LabelMap.from_volume(gt["bone_mask"], vol)
    air_lm = LabelMap.from_volume(gt["air_mask"], vol)
    with pytest.raises(SinusError):
        residual_bone_height(
            LabelMap.from_volume(np.zeros_like(gt["bone_mask"]), vol),
            air_lm,
            vol,
            site_lps=gt["site_lps"],
            axis_lps=gt["axis_lps"],
            error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
        )
    with pytest.raises(SinusError):
        residual_bone_height(
            bone_lm,
            LabelMap.from_volume(np.zeros_like(gt["air_mask"]), vol),
            vol,
            site_lps=gt["site_lps"],
            axis_lps=gt["axis_lps"],
            error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
        )


def test_segment_sinus_roi_outside_fov_fails_closed(sinus_no_mucosa):
    """Test 6: segment_sinus_roi with ROI completely/partially outside FOV or inverted raises SinusError."""
    _, _, vol = sinus_no_mucosa
    # Completely outside FOV
    with pytest.raises(SinusError):
        segment_sinus_roi(
            vol,
            ((100.0, 100.0, 100.0), (110.0, 110.0, 110.0)),
            bone_threshold=THAM_SO_MO_SYNTH_BONE_THRESHOLD,
            air_threshold=THAM_SO_MO_SYNTH_AIR_THRESHOLD,
        )
    # Partially outside FOV (xmin < BOX_MIN[0])
    with pytest.raises(SinusError):
        segment_sinus_roi(
            vol,
            ((-25.0, -10.0, 2.0), (10.0, 10.0, 23.0)),
            bone_threshold=THAM_SO_MO_SYNTH_BONE_THRESHOLD,
            air_threshold=THAM_SO_MO_SYNTH_AIR_THRESHOLD,
        )
    # Inverted ROI bounds
    with pytest.raises(SinusError):
        segment_sinus_roi(
            vol,
            ((10.0, 10.0, 23.0), (-10.0, -10.0, 2.0)),
            bone_threshold=THAM_SO_MO_SYNTH_BONE_THRESHOLD,
            air_threshold=THAM_SO_MO_SYNTH_AIR_THRESHOLD,
        )


def test_segment_sinus_roi_empty_bone_or_air_fails_closed(sinus_no_mucosa):
    """Fail closed when valid in-FOV ROI lacks bone or sinus air."""
    _, _, vol = sinus_no_mucosa
    # Completely inside solid subantral bone (no sinus air)
    with pytest.raises(SinusError):
        segment_sinus_roi(
            vol,
            ((-4.0, -8.0, 5.5), (4.0, 8.0, 9.5)),
            bone_threshold=THAM_SO_MO_SYNTH_BONE_THRESHOLD,
            air_threshold=THAM_SO_MO_SYNTH_AIR_THRESHOLD,
        )
    # Completely inside oral soft-tissue background (no bone, no sinus air)
    with pytest.raises(SinusError):
        segment_sinus_roi(
            vol,
            ((-8.0, -8.0, -4.0), (8.0, 8.0, 4.0)),
            bone_threshold=THAM_SO_MO_SYNTH_BONE_THRESHOLD,
            air_threshold=THAM_SO_MO_SYNTH_AIR_THRESHOLD,
        )


def test_non_unit_axis_fails_closed(sinus_no_mucosa):
    """Fail closed on non-unit, zero, non-finite, or None measurement axis."""
    _, gt, vol = sinus_no_mucosa
    bone_lm = LabelMap.from_volume(gt["bone_mask"], vol)
    air_lm = LabelMap.from_volume(gt["air_mask"], vol)
    bad_axes = (
        (0.0, 0.0, 2.0),
        (0.0, 0.0, 0.0),
        (float("nan"), 0.0, 1.0),
        (float("inf"), 0.0, 0.0),
        None,
    )
    for bad_axis in bad_axes:
        with pytest.raises(SinusError):
            residual_bone_height(
                bone_lm,
                air_lm,
                vol,
                site_lps=gt["site_lps"],
                axis_lps=bad_axis,  # type: ignore[arg-type]
                error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
            )


def test_invalid_thresholds_or_budget_fail_closed(sinus_no_mucosa):
    """Fail closed on invalid thresholds (equal, inverted, NaN/inf/None) or invalid budget."""
    _, gt, vol = sinus_no_mucosa
    bone_lm = LabelMap.from_volume(gt["bone_mask"], vol)
    air_lm = LabelMap.from_volume(gt["air_mask"], vol)
    bad_threshold_pairs = (
        (100.0, 100.0),
        (-500.0, 500.0),
        (float("nan"), THAM_SO_MO_SYNTH_AIR_THRESHOLD),
        (THAM_SO_MO_SYNTH_BONE_THRESHOLD, float("nan")),
        (float("inf"), THAM_SO_MO_SYNTH_AIR_THRESHOLD),
        (THAM_SO_MO_SYNTH_BONE_THRESHOLD, float("-inf")),
        (None, THAM_SO_MO_SYNTH_AIR_THRESHOLD),
        (THAM_SO_MO_SYNTH_BONE_THRESHOLD, None),
    )
    for b_thr, a_thr in bad_threshold_pairs:
        with pytest.raises(SinusError):
            segment_sinus_roi(
                vol,
                gt["roi_lps"],
                bone_threshold=b_thr,  # type: ignore[arg-type]
                air_threshold=a_thr,  # type: ignore[arg-type]
            )

    for bad_budget in (-0.1, float("nan"), float("inf"), None):
        with pytest.raises(SinusError):
            residual_bone_height(
                bone_lm,
                air_lm,
                vol,
                site_lps=gt["site_lps"],
                axis_lps=gt["axis_lps"],
                error_budget_mm=bad_budget,  # type: ignore[arg-type]
            )


def test_mask_grid_mismatch_fails_closed(sinus_no_mucosa, sinus_flipped):
    """Fail closed if mask shape, dtype, or affine differs from Volume (including same-shape)."""
    _, gt, vol = sinus_no_mucosa
    _, gt_flip, _ = sinus_flipped
    assert gt_flip["shape"] == gt["shape"]
    bone_lm = LabelMap.from_volume(gt["bone_mask"], vol)
    air_lm = LabelMap.from_volume(gt["air_mask"], vol)

    # Wrong shape / dtype on bone_mask
    with pytest.raises(SinusError):
        residual_bone_height(
            gt["bone_mask"][:-1],
            air_lm,
            vol,
            site_lps=gt["site_lps"],
            axis_lps=gt["axis_lps"],
            error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
            bone_affine=gt["affine"],
        )
    with pytest.raises(SinusError):
        residual_bone_height(
            gt["bone_mask"].astype(np.uint8),
            air_lm,
            vol,
            site_lps=gt["site_lps"],
            axis_lps=gt["axis_lps"],
            error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
            bone_affine=gt["affine"],
        )

    # Wrong shape / dtype on sinus_floor_or_cavity_mask
    with pytest.raises(SinusError):
        residual_bone_height(
            bone_lm,
            gt["air_mask"][:-1],
            vol,
            site_lps=gt["site_lps"],
            axis_lps=gt["axis_lps"],
            error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
            sinus_affine=gt["affine"],
        )
    with pytest.raises(SinusError):
        residual_bone_height(
            bone_lm,
            gt["air_mask"].astype(np.uint8),
            vol,
            site_lps=gt["site_lps"],
            axis_lps=gt["axis_lps"],
            error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
            sinus_affine=gt["affine"],
        )

    # Same-shape DIFFERENT affine: flipped acquisition mask paired with standard volume
    with pytest.raises(SinusError):
        residual_bone_height(
            gt_flip["bone_mask"],
            air_lm,
            vol,
            site_lps=gt["site_lps"],
            axis_lps=gt["axis_lps"],
            error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
            bone_affine=gt_flip["affine"],
        )
    with pytest.raises(SinusError):
        residual_bone_height(
            bone_lm,
            gt_flip["air_mask"],
            vol,
            site_lps=gt["site_lps"],
            axis_lps=gt["axis_lps"],
            error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
            sinus_affine=gt_flip["affine"],
        )

    # Same-shape half-voxel shifted affine (via kwargs AND via .data/.affine LabelMap-like objects)
    shifted_aff = vol.affine.copy()
    shifted_aff[2, 3] += 0.5 * vol.spacing[2]
    with pytest.raises(SinusError):
        residual_bone_height(
            gt["bone_mask"],
            air_lm,
            vol,
            site_lps=gt["site_lps"],
            axis_lps=gt["axis_lps"],
            error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
            bone_affine=shifted_aff,
        )
    with pytest.raises(SinusError):
        residual_bone_height(
            SimpleNamespace(data=gt["bone_mask"], affine=vol.affine),
            SimpleNamespace(data=gt["air_mask"], affine=shifted_aff),
            vol,
            site_lps=gt["site_lps"],
            axis_lps=gt["axis_lps"],
            error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
        )


def test_bare_ndarray_without_affine_raises_sinus_error(sinus_no_mucosa):
    """Fail closed (A4-02 policy): bare np.ndarray mask without affine raises SinusError."""
    _, gt, vol = sinus_no_mucosa
    bone_lm = LabelMap.from_volume(gt["bone_mask"], vol)
    air_lm = LabelMap.from_volume(gt["air_mask"], vol)

    # Bare bone_mask without bone_affine (even when sinus_floor_or_cavity_mask is LabelMap)
    with pytest.raises(SinusError):
        residual_bone_height(
            gt["bone_mask"],
            air_lm,
            vol,
            site_lps=gt["site_lps"],
            axis_lps=gt["axis_lps"],
            error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
        )

    # Bare sinus_floor_or_cavity_mask without sinus_affine (even when bone_mask is LabelMap)
    with pytest.raises(SinusError):
        residual_bone_height(
            bone_lm,
            gt["air_mask"],
            vol,
            site_lps=gt["site_lps"],
            axis_lps=gt["axis_lps"],
            error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
        )

    # Bare bone_mask without bone_affine even when sinus_mask has explicit sinus_affine
    with pytest.raises(SinusError):
        residual_bone_height(
            gt["bone_mask"],
            gt["air_mask"],
            vol,
            site_lps=gt["site_lps"],
            axis_lps=gt["axis_lps"],
            error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
            sinus_affine=vol.affine,
        )

    # Bare sinus_floor_or_cavity_mask without sinus_affine even when bone_mask has explicit bone_affine
    with pytest.raises(SinusError):
        residual_bone_height(
            gt["bone_mask"],
            gt["air_mask"],
            vol,
            site_lps=gt["site_lps"],
            axis_lps=gt["axis_lps"],
            error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
            bone_affine=vol.affine,
        )

    # Both bare ndarrays without affines
    with pytest.raises(SinusError):
        residual_bone_height(
            gt["bone_mask"],
            gt["air_mask"],
            vol,
            site_lps=gt["site_lps"],
            axis_lps=gt["axis_lps"],
            error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
        )


def test_rbh_oblique_15deg_axis_matches_analytic(sinus_no_mucosa, sinus_thick_mucosa):
    """Oblique 15-deg axis RBH matches analytic quadratic root on bone mask (with/without mucosa)."""
    theta = math.radians(15.0)
    axis_15 = (math.sin(theta), 0.0, math.cos(theta))

    # Unit ray p(t) = (0, 0, CREST_Z) + t * (sin(15 deg), 0, cos(15 deg)) hits curved bony floor when:
    # CREST_Z + t * cos(15 deg) = SINUS_FLOOR_Z + FLOOR_CURVATURE_X * (t * sin(15 deg))**2
    a = PS.FLOOR_CURVATURE_X * (axis_15[0] ** 2)
    b = -axis_15[2]
    c = PS.SINUS_FLOOR_Z - PS.CREST_Z
    disc = b * b - 4.0 * a * c
    t_gt = (2.0 * c) / (-b + math.sqrt(disc))
    p_floor_gt = (
        t_gt * axis_15[0],
        0.0,
        PS.CREST_Z + t_gt * axis_15[2],
    )
    assert float(PS.sinus_floor_z(p_floor_gt[0], p_floor_gt[1])) == pytest.approx(
        p_floor_gt[2], abs=1e-12
    )
    assert bool(PS.sinus_cavity_fn(p_floor_gt[0], p_floor_gt[1], p_floor_gt[2] + 1e-6))

    for _, gt, vol in (sinus_no_mucosa, sinus_thick_mucosa):
        seg = segment_sinus_roi(
            vol,
            gt["roi_lps"],
            bone_threshold=THAM_SO_MO_SYNTH_BONE_THRESHOLD,
            air_threshold=THAM_SO_MO_SYNTH_AIR_THRESHOLD,
        )
        _assert_segmentation_valid(seg, gt, vol)

        res_seg = residual_bone_height(
            seg.bone_mask,
            seg.air_mask,
            vol,
            site_lps=gt["site_lps"],
            axis_lps=axis_15,
            error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
            bone_affine=seg.affine,
            sinus_affine=seg.affine,
        )
        res_gt = residual_bone_height(
            gt["bone_mask"],
            gt["air_mask"],
            vol,
            site_lps=gt["site_lps"],
            axis_lps=axis_15,
            error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
            bone_affine=gt["affine"],
            sinus_affine=gt["affine"],
        )
        for res in (res_seg, res_gt):
            assert isinstance(res, ResidualBoneHeightResult)
            assert res.rbh_mm == pytest.approx(t_gt, abs=THAM_SO_MO_RBH_TOL_MM)
            assert res.error_budget_mm == pytest.approx(THAM_SO_MO_ERROR_BUDGET_MM)
            assert res.rbh_after_budget_mm == pytest.approx(
                res.rbh_mm - THAM_SO_MO_ERROR_BUDGET_MM, abs=1e-6
            )
            assert res.discretization_mm > 0.0
            assert res.site_lps == pytest.approx(gt["site_lps"], abs=1e-6)
            assert res.axis_lps == pytest.approx(axis_15, abs=1e-6)
            assert res.crest_point_lps == pytest.approx(gt["site_lps"], abs=THAM_SO_MO_RBH_TOL_MM)
            assert res.sinus_floor_point_lps == pytest.approx(
                p_floor_gt, abs=THAM_SO_MO_RBH_TOL_MM
            )
            if gt["mucosa_thickness_mm"] > 0.0:
                assert (
                    res.sinus_floor_point_lps[2]
                    < p_floor_gt[2] + gt["mucosa_thickness_mm"] - 2.0
                )
