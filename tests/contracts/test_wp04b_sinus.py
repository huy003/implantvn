"""Contract WP-04bc (maxillary sinus segmentation & RBH) + phantom unit tests.

Contract tests for ``ivn.sinus`` are marked ``@pytest.mark.xfail(strict=True)``
until WP A2-04 implements ``ivn/sinus.py``. When A2-04 is complete, remove the
``xfail`` markers (strict=True converts XPASS into a reminder failure).

All thresholds and tolerances below marked ``THAM_SO_MO`` are SYNTHETIC test
parameters only — NOT clinical thresholds. Final clinical parameters must be
reviewed and approved by Lead / clinician.
"""
from __future__ import annotations

import inspect

import numpy as np
import pytest

from ivn.geom import phantom_sinus as PS
from ivn.geom.dicom_io import load_series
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

XFAIL_A2_04 = pytest.mark.xfail(
    strict=True,
    reason="WP A2-04 (ivn/sinus.py) not implemented yet",
    raises=NotImplementedError,
)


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


def test_sinus_api_requires_explicit_thresholds_and_budget(sinus_no_mucosa):
    _, gt, vol = sinus_no_mucosa
    sig_seg = inspect.signature(segment_sinus_roi)
    assert sig_seg.parameters["bone_threshold"].default is inspect.Parameter.empty
    assert sig_seg.parameters["air_threshold"].default is inspect.Parameter.empty

    sig_rbh = inspect.signature(residual_bone_height)
    assert sig_rbh.parameters["error_budget_mm"].default is inspect.Parameter.empty

    with pytest.raises(TypeError):
        segment_sinus_roi(vol, gt["roi_lps"])  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        residual_bone_height(
            gt["bone_mask"],
            gt["air_mask"],
            vol,
            site_lps=gt["site_lps"],
            axis_lps=gt["axis_lps"],
        )  # type: ignore[call-arg]


# --- Contract tests for ivn.sinus (xfail strict until A2-04) -------------


@XFAIL_A2_04
def test_rbh_without_mucosa_matches_analytic_gt(sinus_no_mucosa):
    """Test 1: RBH without mucosa matches analytic gt_rbh_mm within THAM_SO_MO tolerance."""
    _, gt, vol = sinus_no_mucosa
    seg = segment_sinus_roi(
        vol,
        gt["roi_lps"],
        bone_threshold=THAM_SO_MO_SYNTH_BONE_THRESHOLD,
        air_threshold=THAM_SO_MO_SYNTH_AIR_THRESHOLD,
    )
    assert isinstance(seg, SinusSegmentationResult)
    assert seg.bone_mask.dtype == bool and seg.air_mask.dtype == bool
    assert seg.bone_mask.shape == vol.data.shape and seg.air_mask.shape == vol.data.shape
    assert seg.bone_mask.any() and seg.air_mask.any()

    res = residual_bone_height(
        seg.bone_mask,
        seg.air_mask,
        vol,
        site_lps=gt["site_lps"],
        axis_lps=gt["axis_lps"],
        error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
    )
    assert isinstance(res, ResidualBoneHeightResult)
    assert res.rbh_mm == pytest.approx(gt["gt_rbh_mm"], abs=THAM_SO_MO_RBH_TOL_MM)
    assert res.rbh_after_budget_mm == pytest.approx(
        res.rbh_mm - THAM_SO_MO_ERROR_BUDGET_MM, abs=1e-6
    )
    assert res.discretization_mm > 0.0

    # Curved sinus floor also verifies RBH is evaluated at site_lps rather than ROI minimum.
    res_off = residual_bone_height(
        seg.bone_mask,
        seg.air_mask,
        vol,
        site_lps=(4.0, 0.0, PS.CREST_Z),
        axis_lps=gt["axis_lps"],
        error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
    )
    assert res_off.rbh_mm == pytest.approx(PS.analytic_rbh_mm(4.0, 0.0), abs=THAM_SO_MO_RBH_TOL_MM)


@XFAIL_A2_04
def test_rbh_with_thick_mucosa_still_matches_bone_not_air(sinus_thick_mucosa):
    """Test 2: With 4.0 mm mucosa, RBH still matches gt_rbh_mm (bone mask, NOT air boundary)."""
    _, gt, vol = sinus_thick_mucosa
    seg = segment_sinus_roi(
        vol,
        gt["roi_lps"],
        bone_threshold=THAM_SO_MO_SYNTH_BONE_THRESHOLD,
        air_threshold=THAM_SO_MO_SYNTH_AIR_THRESHOLD,
    )
    res_seg = residual_bone_height(
        seg.bone_mask,
        seg.air_mask,
        vol,
        site_lps=gt["site_lps"],
        axis_lps=gt["axis_lps"],
        error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
    )
    assert res_seg.rbh_mm == pytest.approx(gt["gt_rbh_mm"], abs=THAM_SO_MO_RBH_TOL_MM)

    # Also test directly against GT masks where air_mask starts +4.0 mm above the bony floor.
    res_gt = residual_bone_height(
        gt["bone_mask"],
        gt["air_mask"],
        vol,
        site_lps=gt["site_lps"],
        axis_lps=gt["axis_lps"],
        error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
    )
    assert res_gt.rbh_mm == pytest.approx(gt["gt_rbh_mm"], abs=THAM_SO_MO_RBH_TOL_MM)
    assert abs(res_gt.rbh_mm - (gt["gt_rbh_mm"] + gt["mucosa_thickness_mm"])) > 3.0


@XFAIL_A2_04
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
    res_std = residual_bone_height(
        seg_std.bone_mask,
        seg_std.air_mask,
        vol_std,
        site_lps=gt_std["site_lps"],
        axis_lps=gt_std["axis_lps"],
        error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
    )

    seg_flip = segment_sinus_roi(
        vol_flip,
        gt_flip["roi_lps"],
        bone_threshold=THAM_SO_MO_SYNTH_BONE_THRESHOLD,
        air_threshold=THAM_SO_MO_SYNTH_AIR_THRESHOLD,
    )
    res_flip = residual_bone_height(
        seg_flip.bone_mask,
        seg_flip.air_mask,
        vol_flip,
        site_lps=gt_flip["site_lps"],
        axis_lps=gt_flip["axis_lps"],
        error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
    )

    assert res_flip.rbh_mm == pytest.approx(gt_flip["gt_rbh_mm"], abs=THAM_SO_MO_RBH_TOL_MM)
    assert res_flip.rbh_mm == pytest.approx(res_std.rbh_mm, abs=THAM_SO_MO_RBH_TOL_MM)


@XFAIL_A2_04
def test_residual_bone_height_outside_fov_fails_closed(sinus_no_mucosa):
    """Test 4: Site outside FOV or off-anatomy ray raises SinusError (never returns 0 or safe)."""
    _, gt, vol = sinus_no_mucosa
    with pytest.raises(SinusError):
        residual_bone_height(
            gt["bone_mask"],
            gt["air_mask"],
            vol,
            site_lps=(0.0, 0.0, 60.0),
            axis_lps=gt["axis_lps"],
            error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
        )
    with pytest.raises(SinusError):
        residual_bone_height(
            gt["bone_mask"],
            gt["air_mask"],
            vol,
            site_lps=(15.0, 15.0, PS.CREST_Z),
            axis_lps=gt["axis_lps"],
            error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
        )


@XFAIL_A2_04
def test_empty_masks_fail_closed(sinus_no_mucosa):
    """Test 5: Empty bone mask or empty sinus mask raises SinusError."""
    _, gt, vol = sinus_no_mucosa
    with pytest.raises(SinusError):
        residual_bone_height(
            np.zeros_like(gt["bone_mask"]),
            gt["air_mask"],
            vol,
            site_lps=gt["site_lps"],
            axis_lps=gt["axis_lps"],
            error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
        )
    with pytest.raises(SinusError):
        residual_bone_height(
            gt["bone_mask"],
            np.zeros_like(gt["air_mask"]),
            vol,
            site_lps=gt["site_lps"],
            axis_lps=gt["axis_lps"],
            error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
        )


@XFAIL_A2_04
def test_segment_sinus_roi_outside_fov_fails_closed(sinus_no_mucosa):
    """Test 6: segment_sinus_roi with ROI outside FOV or inverted bounds raises SinusError."""
    _, _, vol = sinus_no_mucosa
    with pytest.raises(SinusError):
        segment_sinus_roi(
            vol,
            ((100.0, 100.0, 100.0), (110.0, 110.0, 110.0)),
            bone_threshold=THAM_SO_MO_SYNTH_BONE_THRESHOLD,
            air_threshold=THAM_SO_MO_SYNTH_AIR_THRESHOLD,
        )
    with pytest.raises(SinusError):
        segment_sinus_roi(
            vol,
            ((10.0, 10.0, 23.0), (-10.0, -10.0, 2.0)),
            bone_threshold=THAM_SO_MO_SYNTH_BONE_THRESHOLD,
            air_threshold=THAM_SO_MO_SYNTH_AIR_THRESHOLD,
        )


@XFAIL_A2_04
def test_non_unit_axis_fails_closed(sinus_no_mucosa):
    """Fail closed on non-unit or zero measurement axis."""
    _, gt, vol = sinus_no_mucosa
    for bad_axis in ((0.0, 0.0, 2.0), (0.0, 0.0, 0.0)):
        with pytest.raises(SinusError):
            residual_bone_height(
                gt["bone_mask"],
                gt["air_mask"],
                vol,
                site_lps=gt["site_lps"],
                axis_lps=bad_axis,
                error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
            )


@XFAIL_A2_04
def test_invalid_thresholds_or_budget_fail_closed(sinus_no_mucosa):
    """Fail closed on invalid thresholds or negative error budget."""
    _, gt, vol = sinus_no_mucosa
    with pytest.raises(SinusError):
        segment_sinus_roi(
            vol,
            gt["roi_lps"],
            bone_threshold=-500.0,
            air_threshold=500.0,
        )
    with pytest.raises(SinusError):
        segment_sinus_roi(
            vol,
            gt["roi_lps"],
            bone_threshold=float("nan"),
            air_threshold=THAM_SO_MO_SYNTH_AIR_THRESHOLD,
        )
    with pytest.raises(SinusError):
        residual_bone_height(
            gt["bone_mask"],
            gt["air_mask"],
            vol,
            site_lps=gt["site_lps"],
            axis_lps=gt["axis_lps"],
            error_budget_mm=-0.1,
        )


@XFAIL_A2_04
def test_mask_grid_mismatch_fails_closed(sinus_no_mucosa):
    """Fail closed if mask shape or dtype does not match Volume grid."""
    _, gt, vol = sinus_no_mucosa
    with pytest.raises(SinusError):
        residual_bone_height(
            gt["bone_mask"][:-1],
            gt["air_mask"],
            vol,
            site_lps=gt["site_lps"],
            axis_lps=gt["axis_lps"],
            error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
        )
    with pytest.raises(SinusError):
        residual_bone_height(
            gt["bone_mask"].astype(np.uint8),
            gt["air_mask"],
            vol,
            site_lps=gt["site_lps"],
            axis_lps=gt["axis_lps"],
            error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
        )
