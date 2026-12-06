"""Extra analytic, adversarial, affine-invariance, and governance tests for ``ivn.pano`` (WP A2-06b).

100% SYNTHETIC — NOT patient data.
All numeric thresholds below are synthetic ``THAM_SO_MO`` test parameters only.
"""
from __future__ import annotations

import ast
import dataclasses
import math
from pathlib import Path
import sys

import numpy as np
import pytest

from ivn.geom import phantom_arch as PA
from ivn.geom.dicom_io import Volume, load_series
from ivn.geom.grid import LabelMap
import ivn.pano as pano_mod
from ivn.pano import (
    ArchCurve,
    FdiToothDetection,
    PanoConfig,
    PanoError,
    assign_fdi_numbers,
    fit_arch_curve,
    render_panoramic,
    validate_pano_fdi_detections,
)
from scripts.check_portability import scan_file

# Synthetic THAM_SO_MO configuration for extra tests (NOT clinical thresholds).
EXTRA_CFG = PanoConfig(
    min_control_points=5,
    curve_samples=512,
    pixel_spacing_s_mm=0.40,
    pixel_spacing_z_mm=0.40,
    slab_thickness_mm=16.0,
    slab_step_mm=0.50,
    z_min_mm=-24.0,
    z_max_mm=24.0,
    projection_mode="mip",
    min_tooth_voxels=25,
    min_confidence_threshold=0.60,
    missing_gap_ratio_threshold=1.55,
    midline_tolerance_mm=2.0,
    max_arch_offset_mm=8.0,
)

_VALID_PERMANENT_FDI = frozenset(PA.PERMANENT_FDI_ALL)


def _rasterize_custom_teeth_volume(
    present_fdi: tuple[int, ...],
    *,
    arch_jaw: str = "combined",
    z_shift_mm: float = 0.0,
    s_overrides: dict[int, float] | None = None,
    extra_teeth_specs: list[tuple[float, float, float, float, float]] | None = None,
    seed: int = 11,
) -> dict[str, object]:
    """Build a synthetic 3D teeth LabelMap + Volume with arbitrary present/absent/drifted teeth."""
    aff, shape = PA.make_arch_grid(z_shift_mm=z_shift_mm)
    z_curve = (
        z_shift_mm + 8.9
        if arch_jaw == "upper"
        else z_shift_mm - 8.9
        if arch_jaw == "lower"
        else float(z_shift_mm)
    )
    model = PA.HorseshoeArchModel(z_0=z_curve, c_z=0.0)
    ctrl_info = model.sample_control_points(n_points=13, z_override=z_curve)

    crown = np.zeros(shape, dtype=bool)
    root = np.zeros(shape, dtype=bool)
    gt_teeth: dict[int, dict[str, object]] = {}
    for fdi in present_fdi:
        spec = PA._tooth_analytic_spec(fdi, model, z_shift_mm)
        if s_overrides and fdi in s_overrides:
            s_new = float(s_overrides[fdi])
            pt_a, tan, buc = model.point_and_frame_at_s(s_new)
            spec["s_mm"] = s_new
            spec["arch_xy"] = (float(pt_a[0]), float(pt_a[1]))
            spec["tangent"] = tan
            spec["buccal_normal"] = buc
            spec["centroid_lps"] = (
                float(pt_a[0]),
                float(pt_a[1]),
                float(spec["centroid_lps"][2]),
            )
        gt_teeth[fdi] = spec
        PA._rasterize_tooth_into_masks(aff, shape, spec, crown, root)

    if extra_teeth_specs:
        # Each tuple: (s_mm, buccal_offset_mm, z_center_mm, r_xy_mm, half_z_mm)
        for s_ex, b_off, z_c, r_xy, hz in extra_teeth_specs:
            pt_a, _, buc = model.point_and_frame_at_s(float(s_ex))
            p_c = np.array(
                [pt_a[0] + b_off * buc[0], pt_a[1] + b_off * buc[1], float(z_c)],
                dtype=np.float64,
            )
            sk, sj, si = PA._voxel_bbox_slices(
                aff,
                shape,
                p_c - np.array([r_xy + 0.5, r_xy + 0.5, hz + 0.5]),
                p_c + np.array([r_xy + 0.5, r_xy + 0.5, hz + 0.5]),
            )
            if sk.start < sk.stop and sj.start < sj.stop and si.start < si.stop:
                kk, jj, ii = np.meshgrid(
                    np.arange(sk.start, sk.stop, dtype=np.float64),
                    np.arange(sj.start, sj.stop, dtype=np.float64),
                    np.arange(si.start, si.stop, dtype=np.float64),
                    indexing="ij",
                )
                ijk1 = np.stack([ii.ravel(), jj.ravel(), kk.ravel(), np.ones(ii.size)], axis=0)
                xyz = (aff @ ijk1)[:3].T
                inside = (
                    ((xyz[:, 0] - p_c[0]) ** 2 + (xyz[:, 1] - p_c[1]) ** 2 <= r_xy ** 2)
                    & (np.abs(xyz[:, 2] - p_c[2]) <= hz)
                )
                sub_shape = (sk.stop - sk.start, sj.stop - sj.start, si.stop - si.start)
                crown[sk, sj, si] |= inside.reshape(sub_shape)

    teeth = crown | root
    img = np.zeros(shape, dtype=np.float32)
    img[root] = PA.ROOT_VALUE
    img[crown] = PA.CROWN_VALUE
    vol = Volume(
        data=img,
        affine=aff,
        spacing=PA.DEFAULT_SPACING,
        series_uid=f"SYNTH-EXTRA-{seed}",
        provenance={"synthetic": True},
    )
    return {
        "volume": vol,
        "teeth_mask": LabelMap.from_volume(teeth, vol),
        "control_points_lps": ctrl_info["control_points_lps"],
        "arch_jaw": arch_jaw,
        "model": model,
        "gt_teeth": gt_teeth,
    }


def test_extra_arch_curve_analytic_accuracy_and_translation_invariance() -> None:
    """Tight analytic arc-length (<0.05 mm), midline (<0.05 mm), 3-pt, wide-horseshoe, and translation invariance."""
    cases = [
        PA.build_arch_phantom(scenario="missing_r46", n_control_points=13, non_uniform_control_points=False),
        PA.build_arch_phantom(scenario="missing_r46", n_control_points=9, non_uniform_control_points=True),
        PA.analytic_catenary_arch(n_points=13, non_uniform=True),
        PA.analytic_circular_arc_arch(n_points=13),
        PA.analytic_3d_spee_arch(n_points=15),
    ]
    for c in cases:
        pts = c["control_points_lps"]
        arch = fit_arch_curve(pts, config=EXTRA_CFG)
        assert abs(arch.arc_length_mm - c["gt_arch_length_mm"]) < 0.05
        assert abs(arch.midline_s_mm - c["gt_midline_s_mm"]) < 0.05
        # Reversed input is bit-for-bit identical after canonicalization
        arch_rev = fit_arch_curve(pts[::-1].copy(), config=EXTRA_CFG)
        assert np.array_equal(arch.sample_points_lps, arch_rev.sample_points_lps)
        assert arch.arc_length_mm == arch_rev.arc_length_mm
        assert arch.midline_s_mm == arch_rev.midline_s_mm

    # Exact translation invariance in CBCT_LPS
    spee = PA.analytic_3d_spee_arch(n_points=15)
    shift = np.array([37.5, -22.0, 61.0], dtype=np.float64)
    arch0 = fit_arch_curve(spee["control_points_lps"], config=EXTRA_CFG)
    arch1 = fit_arch_curve(spee["control_points_lps"] + shift[None, :], config=EXTRA_CFG)
    assert arch1.arc_length_mm == pytest.approx(arch0.arc_length_mm, abs=1e-9)
    assert arch1.midline_s_mm == pytest.approx(arch0.midline_s_mm, abs=1e-9)
    assert np.allclose(arch1.sample_points_lps - shift[None, :], arch0.sample_points_lps, atol=1e-9)
    assert np.allclose(arch1.sample_tangents_lps, arch0.sample_tangents_lps, atol=1e-9)
    assert np.allclose(arch1.sample_buccal_normals_lps, arch0.sample_buccal_normals_lps, atol=1e-9)

    # Wide horseshoe turning strongly inward posteriorly (theta_max=1.95 > pi/2) succeeds
    wide = PA.HorseshoeArchModel(theta_max=1.95)
    wide_info = wide.sample_control_points(n_points=15)
    assert wide_info["control_points_lps"][0, 0] > wide_info["control_points_lps"][1, 0]  # non-monotone in X
    arch_wide = fit_arch_curve(wide_info["control_points_lps"], config=EXTRA_CFG)
    assert abs(arch_wide.arc_length_mm - wide_info["gt_arch_length_mm"]) < 0.05

    # Minimum 3-point curve with config.min_control_points=3 succeeds
    cfg3 = dataclasses.replace(EXTRA_CFG, min_control_points=3, curve_samples=32)
    pts3 = np.array([[-28.0, 20.0, 0.0], [0.0, -24.0, 0.0], [28.0, 20.0, 0.0]], dtype=np.float64)
    arch3 = fit_arch_curve(pts3, config=cfg3)
    assert arch3.sample_s_mm.shape == (32,)
    assert arch3.midline_s_mm == pytest.approx(0.5 * arch3.arc_length_mm, abs=1e-5)

    # Inverted (+Y posterior-bowing) arch, foldback, and equal-X endpoints fail closed
    inv_y = wide_info["control_points_lps"].copy()
    inv_y[:, 1] = -inv_y[:, 1]
    with pytest.raises(PanoError):
        fit_arch_curve(inv_y, config=EXTRA_CFG)

    foldback = np.array(
        [[-30.0, 20.0, 0.0], [-15.0, -10.0, 0.0], [-25.0, 10.0, 0.0], [0.0, -24.0, 0.0], [30.0, 20.0, 0.0]]
    )
    with pytest.raises(PanoError):
        fit_arch_curve(foldback, config=EXTRA_CFG)

    eq_x = np.array(
        [[0.0, 20.0, 0.0], [-15.0, 5.0, 0.0], [-20.0, -10.0, 0.0], [-10.0, -20.0, 0.0], [0.0, -25.0, 0.0]]
    )
    with pytest.raises(PanoError):
        fit_arch_curve(eq_x, config=EXTRA_CFG)


def test_extra_panoramic_int16_mean_mip_slab_fov_and_affine_invariance() -> None:
    """Verify int16 volumes, MIP/mean accuracy across oblique affines, and out-of-FOV slab fail-closed."""
    fids = [(25.0, 2.0, -12.0), (110.0, -2.0, 12.0)]
    ph_std = PA.build_arch_phantom(scenario="missing_r46", fiducials=fids, noise_sd=0.0, seed=3)
    ph_obl = PA.build_arch_phantom(
        scenario="missing_r46", fiducials=fids, rotation_deg=(15.0, -11.0, 28.0), noise_sd=0.0, seed=3
    )
    vol_std = ph_std["volume"]
    arch = fit_arch_curve(ph_std["control_points_lps"], config=EXTRA_CFG, volume=vol_std)

    # int16 volume matches float32 volume closely (no integer truncation inside trilinear interpolation)
    vol_i16 = Volume(
        data=np.round(vol_std.data).astype(np.int16),
        affine=vol_std.affine.copy(),
        spacing=vol_std.spacing,
        series_uid="SYNTH-I16",
    )
    cfg_mean = dataclasses.replace(EXTRA_CFG, projection_mode="mean")
    pano_f32 = render_panoramic(vol_std, arch, config=cfg_mean)
    pano_i16 = render_panoramic(vol_i16, arch, config=cfg_mean)
    assert np.allclose(pano_f32.image, pano_i16.image, atol=1.0)

    # Oblique affine invariance on both MIP and Mean
    pano_mip_std = render_panoramic(vol_std, arch, config=EXTRA_CFG)
    pano_mip_obl = render_panoramic(ph_obl["volume"], arch, config=EXTRA_CFG)
    pano_mean_obl = render_panoramic(ph_obl["volume"], arch, config=cfg_mean)
    assert float(np.corrcoef(pano_mip_std.image.ravel(), pano_mip_obl.image.ravel())[0, 1]) >= 0.96
    assert float(np.corrcoef(pano_f32.image.ravel(), pano_mean_obl.image.ravel())[0, 1]) >= 0.96

    # Slab thickness sticking outside volume FOV must fail closed even though centerline is inside FOV
    cfg_huge_slab = dataclasses.replace(EXTRA_CFG, slab_thickness_mm=40.0, slab_step_mm=2.0)
    with pytest.raises(PanoError):
        render_panoramic(vol_std, arch, config=cfg_huge_slab)

    # Non-finite NaN voxel inside the sampling slab fails closed
    nan_data = vol_std.data.copy()
    mid_pt = arch.sample_points_lps[len(arch.sample_points_lps) // 2]
    ijk_mid = np.round(vol_std.lps_to_index([mid_pt])[0]).astype(int)
    nan_data[ijk_mid[2], ijk_mid[1], ijk_mid[0]] = np.nan
    vol_nan = Volume(
        data=nan_data, affine=vol_std.affine.copy(), spacing=vol_std.spacing, series_uid="SYNTH-NAN"
    )
    with pytest.raises(PanoError):
        render_panoramic(vol_nan, arch, config=EXTRA_CFG)

    # Forged ArchCurve with inverted buccal normals, wrong frame, or approved status fails closed
    bad_bucs = dataclasses.replace(arch, sample_buccal_normals_lps=-arch.sample_buccal_normals_lps)
    with pytest.raises(PanoError):
        render_panoramic(vol_std, bad_bucs, config=EXTRA_CFG)
    bad_frame = dataclasses.replace(arch, frame="RAS")
    with pytest.raises(PanoError):
        render_panoramic(vol_std, bad_frame, config=EXTRA_CFG)
    bad_status = dataclasses.replace(arch, review_status="approved")
    with pytest.raises(PanoError):
        render_panoramic(vol_std, bad_status, config=EXTRA_CFG)


def test_extra_fdi_3d_zshift_drifted_gap_missing_incisor_midline_and_overflow(tmp_path: Path) -> None:
    """Exercise 3D Z-shift, missing incisors, multi-missing, closed gap, midline ambiguity, overflow, and DICOM."""
    # 1. Arbitrary large Z-shift (+35 mm) with arch Z offset from teeth still separates upper & lower cleanly
    ph_z = PA.build_arch_phantom(scenario="missing_r16_no_wisdom", z_shift_mm=35.0, seed=12)
    cfg_z = dataclasses.replace(EXTRA_CFG, z_min_mm=35.0 - 24.0, z_max_mm=35.0 + 24.0)
    arch_z = fit_arch_curve(ph_z["control_points_lps"], config=cfg_z, volume=ph_z["volume"])
    res_z = assign_fdi_numbers(ph_z["teeth_mask"], ph_z["volume"], arch_z, config=cfg_z)
    assert res_z.status == "ok"
    assert res_z.target_site_fdi == 16
    assert res_z.present_fdi == ph_z["gt_present_fdi"]
    assert res_z.third_molar_absent_info == (18, 28, 38, 48)

    # 2. Missing central incisor (41) in 3D mask -> recovers 41 without shifting 42..48
    fdi_no41 = tuple(f for f in PA.PERMANENT_FDI_ALL if f != 41)
    ph_no41 = _rasterize_custom_teeth_volume(fdi_no41, seed=13)
    arch41 = fit_arch_curve(ph_no41["control_points_lps"], config=EXTRA_CFG, volume=ph_no41["volume"])
    res_no41 = assign_fdi_numbers(ph_no41["teeth_mask"], ph_no41["volume"], arch41, config=EXTRA_CFG)
    assert res_no41.status == "ok"
    assert res_no41.target_site_fdi == 41
    assert res_no41.present_fdi == fdi_no41
    assert res_no41.missing_site_candidates[0].adjacent_mesial_fdi is None
    assert res_no41.missing_site_candidates[0].adjacent_distal_fdi == 42

    # 3. Missing bilateral central incisors (41 & 31) -> 2 candidates -> needs_manual_selection, target=None
    fdi_no41_31 = tuple(f for f in PA.PERMANENT_FDI_ALL if f not in (41, 31))
    ph_bi = _rasterize_custom_teeth_volume(fdi_no41_31, seed=14)
    arch_bi = fit_arch_curve(ph_bi["control_points_lps"], config=EXTRA_CFG, volume=ph_bi["volume"])
    res_bi = assign_fdi_numbers(ph_bi["teeth_mask"], ph_bi["volume"], arch_bi, config=EXTRA_CFG)
    assert res_bi.present_fdi == fdi_no41_31
    assert {c.fdi for c in res_bi.missing_site_candidates} == {31, 41}
    assert res_bi.status == "needs_manual_selection"
    assert res_bi.target_site_fdi is None

    # 4. Two adjacent missing teeth (45 & 46) -> 47 & 48 stay 47 & 48, needs_manual_selection
    fdi_no45_46 = tuple(f for f in PA.PERMANENT_FDI_ALL if f not in (45, 46))
    ph_2m = _rasterize_custom_teeth_volume(fdi_no45_46, seed=15)
    arch_2m = fit_arch_curve(ph_2m["control_points_lps"], config=EXTRA_CFG, volume=ph_2m["volume"])
    res_2m = assign_fdi_numbers(ph_2m["teeth_mask"], ph_2m["volume"], arch_2m, config=EXTRA_CFG)
    assert res_2m.present_fdi == fdi_no45_46
    assert {c.fdi for c in res_2m.missing_site_candidates} == {45, 46}
    assert res_2m.status == "needs_manual_selection"
    assert res_2m.target_site_fdi is None

    # 5. Orthodontically closed R46 gap in 3D (47 & 48 shifted mesially by +9.0 mm toward 45)
    model0 = PA.HorseshoeArchModel()
    s_mid = model0.midline_s_mm
    fdi_no46 = tuple(f for f in PA.PERMANENT_FDI_ALL if f != 46)
    ph_closed = _rasterize_custom_teeth_volume(
        fdi_no46,
        s_overrides={47: s_mid - 41.8, 48: s_mid - 50.6},
        seed=16,
    )
    arch_cl = fit_arch_curve(ph_closed["control_points_lps"], config=EXTRA_CFG, volume=ph_closed["volume"])
    res_cl = assign_fdi_numbers(ph_closed["teeth_mask"], ph_closed["volume"], arch_cl, config=EXTRA_CFG)
    assert res_cl.missing_site_candidates == ()
    assert res_cl.target_site_fdi is None

    # 6. Midline ambiguity (config.midline_tolerance_mm=6.0 > 4.0 mm central incisor distance) fails closed
    ph_r46 = PA.build_arch_phantom(scenario="missing_r46", seed=17)
    arch_r46 = fit_arch_curve(ph_r46["control_points_lps"], config=EXTRA_CFG, volume=ph_r46["volume"])
    cfg_wide_mid = dataclasses.replace(EXTRA_CFG, midline_tolerance_mm=6.0)
    res_mid_amb = assign_fdi_numbers(ph_r46["teeth_mask"], ph_r46["volume"], arch_r46, config=cfg_wide_mid)
    assert res_mid_amb.status == "needs_manual_selection"
    assert res_mid_amb.target_site_fdi is None
    assert "midline_ambiguous" in res_mid_amb.flags

    # 7. Quadrant slot overflow (9 teeth in Q4) -> never invents FDI 49, fails closed
    ph_over = _rasterize_custom_teeth_volume(
        PA.PERMANENT_FDI_ALL,
        extra_teeth_specs=[(s_mid - 67.5, 0.0, -8.85, 2.0, 4.0)],
        seed=18,
    )
    arch_over = fit_arch_curve(ph_over["control_points_lps"], config=EXTRA_CFG, volume=ph_over["volume"])
    res_over = assign_fdi_numbers(ph_over["teeth_mask"], ph_over["volume"], arch_over, config=EXTRA_CFG)
    assert set(res_over.present_fdi).issubset(_VALID_PERMANENT_FDI)
    assert 48 in res_over.duplicate_fdi
    assert "slot_overflow" in res_over.flags
    assert res_over.status == "needs_manual_selection"
    assert res_over.target_site_fdi is None

    # 8. Full flipped DICOM series round-trip -> render_panoramic + assign_fdi_numbers
    dcm_dir = tmp_path / "flipped_r46_dcm"
    gt_dcm = PA.write_arch_dicom_phantom(
        dcm_dir,
        scenario="missing_r46",
        row_dir=(-1.0, 0.0, 0.0),
        col_dir=(0.0, -1.0, 0.0),
        seed=19,
    )
    vol_dcm = load_series(dcm_dir)
    arch_dcm = fit_arch_curve(gt_dcm["control_points_lps"], config=EXTRA_CFG, volume=vol_dcm)
    pano_dcm = render_panoramic(vol_dcm, arch_dcm, config=EXTRA_CFG)
    res_dcm = assign_fdi_numbers(
        gt_dcm["teeth_mask"].data,
        vol_dcm,
        arch_dcm,
        config=EXTRA_CFG,
        panoramic=pano_dcm,
        teeth_affine=vol_dcm.affine,
    )
    assert res_dcm.status == "ok"
    assert res_dcm.target_site_fdi == 46
    assert res_dcm.present_fdi == gt_dcm["gt_present_fdi"]
    assert res_dcm.review_status == "draft_ai"


def test_extra_2d_postprocessing_order_partial_fov_and_free_end() -> None:
    """Verify 2D post-processing for all quadrant swaps, partial FOV variants, jaw mismatch, and free-end."""
    ph = PA.build_arch_phantom(scenario="missing_r16", seed=20)
    arch = fit_arch_curve(ph["control_points_lps"], config=EXTRA_CFG, volume=ph["volume"])
    teeth = ph["gt_teeth"]
    base_dets = [
        FdiToothDetection(
            fdi=fdi,
            quadrant=fdi // 10,
            centroid_lps=spec["centroid_lps"],
            s_mm=spec["s_mm"],
            confidence=0.92,
        )
        for fdi, spec in sorted(teeth.items(), key=lambda kv: kv[1]["s_mm"])
    ]

    # Clean missing R16 on radiograph
    res_ok = validate_pano_fdi_detections(base_dets, config=EXTRA_CFG, pano_source="radiograph", arch=arch)
    assert res_ok.status == "ok"
    assert res_ok.target_site_fdi == 16
    assert res_ok.domain_shift_warning is None
    assert res_ok.review_status == "draft_ai"
    assert res_ok.missing_site_candidates[0].expected_center_lps is not None

    # Swaps in every quadrant + upper cross-midline swap
    for fa, fb in ((15, 17), (25, 27), (35, 37), (45, 47), (11, 21)):
        sw = list(base_dets)
        ia = next(i for i, d in enumerate(sw) if d.fdi == fa)
        ib = next(i for i, d in enumerate(sw) if d.fdi == fb)
        sw[ia] = dataclasses.replace(sw[ia], s_mm=teeth[fb]["s_mm"])
        sw[ib] = dataclasses.replace(sw[ib], s_mm=teeth[fa]["s_mm"])
        r_sw = validate_pano_fdi_detections(sw, config=EXTRA_CFG, pano_source="radiograph")
        assert r_sw.anatomy_order_violation is True
        assert r_sw.status == "needs_manual_selection"
        assert r_sw.target_site_fdi is None

    # Wrong side of arch midline for a single tooth caught via arch.midline_s_mm
    wrong_side = [
        dataclasses.replace(d, s_mm=arch.midline_s_mm + 3.0) if d.fdi == 11 else d
        for d in base_dets
    ]
    r_ws = validate_pano_fdi_detections(wrong_side, config=EXTRA_CFG, pano_source="radiograph", arch=arch)
    assert r_ws.anatomy_order_violation is True
    assert r_ws.status == "needs_manual_selection"
    assert r_ws.target_site_fdi is None

    # Partial FOV variants: unilateral Q1+Q4, missing Q3, upper-only with arch_jaw='combined', <4 teeth
    for subset in (
        [d for d in base_dets if d.quadrant in (1, 4)],
        [d for d in base_dets if d.quadrant in (1, 2, 4)],
        [d for d in base_dets if d.quadrant in (1, 2)],
        [d for d in base_dets if d.fdi in (11, 21, 31)],
    ):
        r_pf = validate_pano_fdi_detections(subset, config=EXTRA_CFG, pano_source="cbct_reconstruction")
        assert r_pf.partial_fov_suspected is True
        assert r_pf.status == "needs_manual_selection"
        assert r_pf.target_site_fdi is None

    # Upper-only WITH arch_jaw="upper" is NOT partial FOV; jaw mismatch fails closed
    upper_only = [d for d in base_dets if d.quadrant in (1, 2)]
    r_up = validate_pano_fdi_detections(
        upper_only, config=EXTRA_CFG, pano_source="radiograph", arch_jaw="upper"
    )
    assert r_up.partial_fov_suspected is False
    assert r_up.status == "ok"
    assert r_up.target_site_fdi == 16

    r_jm = validate_pano_fdi_detections(
        base_dets, config=EXTRA_CFG, pano_source="radiograph", arch_jaw="upper"
    )
    assert "jaw_mismatch" in r_jm.flags
    assert r_jm.status == "needs_manual_selection"
    assert r_jm.target_site_fdi is None

    # Free-end distal absence (47 & 48 absent on full arch) does NOT blindly emit unverified 47 candidate
    ph_full = PA.build_arch_phantom(scenario="full", seed=21)
    free_end_dets = [
        FdiToothDetection(
            fdi=fdi,
            quadrant=fdi // 10,
            centroid_lps=None,
            s_mm=spec["s_mm"],
            confidence=0.95,
        )
        for fdi, spec in ph_full["gt_teeth"].items()
        if fdi not in (47, 48)
    ]
    r_fe = validate_pano_fdi_detections(free_end_dets, config=EXTRA_CFG, pano_source="radiograph")
    assert r_fe.missing_site_candidates == ()
    assert r_fe.third_molar_absent_info == (48,)
    assert "unbounded_distal_absence" in r_fe.flags
    assert r_fe.target_site_fdi is None


def test_extra_fail_closed_0d_numpy_bool_nan_and_corrupt_inputs() -> None:
    """Reject 0-d numpy bool/scalars, NaN/Inf, complex, object arrays, bad dtypes, and mismatched objects."""
    ph = PA.build_arch_phantom(scenario="missing_r46", seed=22)
    vol = ph["volume"]
    ctrl = ph["control_points_lps"]
    arch = fit_arch_curve(ctrl, config=EXTRA_CFG, volume=vol)
    pano = render_panoramic(vol, arch, config=EXTRA_CFG)

    # Non-PanoConfig and 0-d numpy bool/scalar / complex / negative / zero config fields
    with pytest.raises(PanoError):
        fit_arch_curve(ctrl, config=None)  # type: ignore[arg-type]
    bad_cfgs = [
        dataclasses.replace(EXTRA_CFG, min_control_points=np.bool_(True)),  # type: ignore[arg-type]
        dataclasses.replace(EXTRA_CFG, min_control_points=np.array(True)),  # type: ignore[arg-type]
        dataclasses.replace(EXTRA_CFG, min_control_points=5.0),  # type: ignore[arg-type]
        dataclasses.replace(EXTRA_CFG, curve_samples=np.array(32)),  # type: ignore[arg-type]
        dataclasses.replace(EXTRA_CFG, pixel_spacing_s_mm=np.array(True)),  # type: ignore[arg-type]
        dataclasses.replace(EXTRA_CFG, pixel_spacing_z_mm=complex(0.4, 0.0)),  # type: ignore[arg-type]
        dataclasses.replace(EXTRA_CFG, slab_step_mm=0.0),
        dataclasses.replace(EXTRA_CFG, z_min_mm=float("-inf")),
        dataclasses.replace(EXTRA_CFG, min_tooth_voxels=np.bool_(True)),  # type: ignore[arg-type]
        dataclasses.replace(EXTRA_CFG, min_confidence_threshold=0.0),
        dataclasses.replace(EXTRA_CFG, missing_gap_ratio_threshold=float("nan")),
        dataclasses.replace(EXTRA_CFG, midline_tolerance_mm=np.array(True)),  # type: ignore[arg-type]
        dataclasses.replace(EXTRA_CFG, max_arch_offset_mm=0.0),
    ]
    for bad_cfg in bad_cfgs:
        with pytest.raises(PanoError):
            fit_arch_curve(ctrl, config=bad_cfg)

    # Corrupt control_points_lps: bool array, object array with bool, NaN, complex, bad arch_jaw
    with pytest.raises(PanoError):
        fit_arch_curve(np.ones((6, 3), dtype=bool), config=EXTRA_CFG)
    obj_pts = ctrl.astype(object)
    obj_pts[0, 0] = True
    with pytest.raises(PanoError):
        fit_arch_curve(obj_pts, config=EXTRA_CFG)
    nan_pts = ctrl.copy()
    nan_pts[2, 1] = float("nan")
    with pytest.raises(PanoError):
        fit_arch_curve(nan_pts, config=EXTRA_CFG)
    with pytest.raises(PanoError):
        fit_arch_curve(ctrl.astype(np.complex128), config=EXTRA_CFG)
    with pytest.raises(PanoError):
        fit_arch_curve(ctrl, config=EXTRA_CFG, arch_jaw="mandible")

    # Corrupt volumes & masks
    bool_vol = Volume(
        data=np.ones(vol.data.shape, dtype=bool),
        affine=vol.affine.copy(),
        spacing=vol.spacing,
        series_uid="SYNTH-BOOL-VOL",
    )
    with pytest.raises(PanoError):
        render_panoramic(bool_vol, arch, config=EXTRA_CFG)

    bad_sp_vol = Volume(
        data=vol.data, affine=vol.affine.copy(), spacing=(1.0, 1.0, 1.0), series_uid="SYNTH-BAD-SP"
    )
    with pytest.raises(PanoError):
        render_panoramic(bad_sp_vol, arch, config=EXTRA_CFG)

    # Non-bool mask ndarray with valid affine fails closed
    with pytest.raises(PanoError):
        assign_fdi_numbers(
            ph["teeth_mask"].data.astype(np.uint8),
            vol,
            arch,
            config=EXTRA_CFG,
            teeth_affine=vol.affine,
        )

    # Mismatched panoramic.arch passed to assign_fdi_numbers fails closed
    cat_arch = fit_arch_curve(PA.analytic_catenary_arch(n_points=13)["control_points_lps"], config=EXTRA_CFG)
    with pytest.raises(PanoError):
        assign_fdi_numbers(ph["teeth_mask"], vol, cat_arch, config=EXTRA_CFG, panoramic=pano)

    # Corrupt FdiToothDetection values (bool fdi, 0-d bool confidence, inverted bbox, conflicting jaw)
    for bad_det in (
        FdiToothDetection(fdi=True, quadrant=1, centroid_lps=None, s_mm=10.0, confidence=0.9),  # type: ignore[arg-type]
        FdiToothDetection(fdi=46, quadrant=4, centroid_lps=None, s_mm=10.0, confidence=np.array(True)),  # type: ignore[arg-type]
        FdiToothDetection(fdi=46, quadrant=4, centroid_lps=None, s_mm=float("inf"), confidence=0.9),
        FdiToothDetection(fdi=46, quadrant=4, centroid_lps=None, s_mm=10.0, confidence=-0.01),
        FdiToothDetection(fdi=46, quadrant=4, centroid_lps=None, s_mm=10.0, confidence=0.9, bbox_px=(20.0, 10.0, 10.0, 30.0)),
        FdiToothDetection(fdi=46, quadrant=4, centroid_lps=None, s_mm=10.0, confidence=0.9, flags="low_confidence"),  # type: ignore[arg-type]
    ):
        with pytest.raises(PanoError):
            validate_pano_fdi_detections([bad_det], config=EXTRA_CFG, pano_source="radiograph")

    upper_arch = fit_arch_curve(ctrl, config=EXTRA_CFG, arch_jaw="upper")
    with pytest.raises(PanoError):
        validate_pano_fdi_detections(
            [FdiToothDetection(fdi=46, quadrant=4, centroid_lps=None, s_mm=30.0, confidence=0.9)],
            config=EXTRA_CFG,
            pano_source="radiograph",
            arch=upper_arch,
            arch_jaw="lower",
        )


def _rasterize_gradient_arch_volume(
    present_fdi: tuple[int, ...],
    d_by_slot: dict[int, float],
    r_md_by_slot: dict[int, float],
    *,
    arch_jaw: str = "combined",
    left_scale: float = 1.03,
    seed: int = 30,
) -> dict[str, object]:
    """Rasterize a realistic human-gradient 3D teeth volume at exact slot distances ``d_by_slot``."""
    aff, shape = PA.make_arch_grid()
    z_curve = 8.9 if arch_jaw == "upper" else -8.9 if arch_jaw == "lower" else 0.0
    model = PA.HorseshoeArchModel(z_0=z_curve, c_z=0.0)
    ctrl_info = model.sample_control_points(n_points=13, z_override=z_curve)
    s_mid = model.midline_s_mm

    crown = np.zeros(shape, dtype=bool)
    root = np.zeros(shape, dtype=bool)
    for fdi in present_fdi:
        q = fdi // 10
        slot = fdi % 10
        is_left = q in (2, 3)
        d_s = float(d_by_slot[slot]) * (left_scale if is_left else 1.0)
        s_mm = s_mid + d_s if is_left else s_mid - d_s
        r_md = float(r_md_by_slot[slot]) * (left_scale if is_left else 1.0)
        spec = PA._tooth_analytic_spec(fdi, model, 0.0)
        pt_a, tan, buc = model.point_and_frame_at_s(s_mm)
        spec["s_mm"] = float(s_mm)
        spec["arch_xy"] = (float(pt_a[0]), float(pt_a[1]))
        spec["tangent"] = tan
        spec["buccal_normal"] = buc
        spec["r_md_mm"] = float(r_md)
        spec["centroid_lps"] = (float(pt_a[0]), float(pt_a[1]), float(spec["centroid_lps"][2]))
        PA._rasterize_tooth_into_masks(aff, shape, spec, crown, root)

    teeth = crown | root
    img = np.zeros(shape, dtype=np.float32)
    img[root] = PA.ROOT_VALUE
    img[crown] = PA.CROWN_VALUE
    vol = Volume(
        data=img,
        affine=aff,
        spacing=PA.DEFAULT_SPACING,
        series_uid=f"SYNTH-GRAD-{seed}",
        provenance={"synthetic": True},
    )
    return {
        "volume": vol,
        "teeth_mask": LabelMap.from_volume(teeth, vol),
        "control_points_lps": ctrl_info["control_points_lps"],
        "arch_jaw": arch_jaw,
    }


def test_extra_a206br_blocker1_pitch_gradient_and_multi_missing_no_shift_or_overflow() -> None:
    """Regression A2-06bR Blocker 1: zero neighbor shift & zero spurious slot_overflow under pitch gradients."""
    # Case 1.1: Missing {q}5 + {q}6 with absent wisdom tooth {q}8 in ALL 4 quadrants on PA._TOOTH_SLOT_SPECS
    for q in (1, 2, 3, 4):
        absent = {q * 10 + 5, q * 10 + 6, q * 10 + 8}
        present = tuple(f for f in PA.PERMANENT_FDI_ALL if f not in absent)
        ph = _rasterize_custom_teeth_volume(present, seed=30 + q)
        arch = fit_arch_curve(ph["control_points_lps"], config=EXTRA_CFG, volume=ph["volume"])
        res = assign_fdi_numbers(ph["teeth_mask"], ph["volume"], arch, config=EXTRA_CFG)
        assert res.present_fdi == present
        assert (q * 10 + 7) in res.present_fdi and (q * 10 + 8) not in res.present_fdi
        assert {c.fdi for c in res.missing_site_candidates} == {q * 10 + 5, q * 10 + 6}
        assert res.third_molar_absent_info == (q * 10 + 8,)
        assert "slot_overflow" not in res.flags
        assert res.duplicate_fdi == ()

    # Case 1.1b: Standalone fallback (ALL 4 quadrants simultaneously missing {q}5+{q}6+{q}8 -> no clean ref!)
    absent_all4 = {q * 10 + s for q in (1, 2, 3, 4) for s in (5, 6, 8)}
    present_all4 = tuple(f for f in PA.PERMANENT_FDI_ALL if f not in absent_all4)
    ph_all4 = _rasterize_custom_teeth_volume(present_all4, seed=35)
    arch_all4 = fit_arch_curve(ph_all4["control_points_lps"], config=EXTRA_CFG, volume=ph_all4["volume"])
    res_all4 = assign_fdi_numbers(ph_all4["teeth_mask"], ph_all4["volume"], arch_all4, config=EXTRA_CFG)
    assert res_all4.present_fdi == present_all4
    assert res_all4.third_molar_absent_info == (18, 28, 38, 48)
    assert "slot_overflow" not in res_all4.flags
    assert res_all4.duplicate_fdi == ()

    # Case 1.2: Missing {q}6+{q}7 (with {q}8 present) and {q}5+{q}6+{q}7 (with {q}8 present) -> no spurious overflow
    for absent_slots, seed_i in (((6, 7), 36), ((5, 6, 7), 37)):
        absent_set = {40 + s for s in absent_slots}
        present = tuple(f for f in PA.PERMANENT_FDI_ALL if f not in absent_set)
        ph = _rasterize_custom_teeth_volume(present, seed=seed_i)
        arch = fit_arch_curve(ph["control_points_lps"], config=EXTRA_CFG, volume=ph["volume"])
        res = assign_fdi_numbers(ph["teeth_mask"], ph["volume"], arch, config=EXTRA_CFG)
        assert res.present_fdi == present
        assert 48 in res.present_fdi
        assert {c.fdi for c in res.missing_site_candidates} == absent_set
        assert "slot_overflow" not in res.flags
        assert res.duplicate_fdi == ()

    # Case 1.3: Realistic human tooth-width gradient, single missing R46 (both with ref AND equal-radius standalone)
    d_human_r46 = {1: 2.7, 2: 8.5, 3: 15.0, 4: 22.0, 5: 29.0, 6: 39.5, 7: 50.0, 8: 60.5}
    r_human_r46 = {1: 2.0, 2: 2.1, 3: 2.4, 4: 2.6, 5: 2.6, 6: 4.1, 7: 4.1, 8: 4.0}
    r_equal = {s: 2.0 for s in range(1, 9)}
    present_no46 = tuple(f for f in PA.PERMANENT_FDI_ALL if f != 46)
    for r_map, seed_i in ((r_human_r46, 38), (r_equal, 39)):
        ph_h1 = _rasterize_gradient_arch_volume(present_no46, d_human_r46, r_map, seed=seed_i)
        arch_h1 = fit_arch_curve(ph_h1["control_points_lps"], config=EXTRA_CFG, volume=ph_h1["volume"])
        res_h1 = assign_fdi_numbers(ph_h1["teeth_mask"], ph_h1["volume"], arch_h1, config=EXTRA_CFG)
        assert res_h1.status == "ok"
        assert res_h1.target_site_fdi == 46
        assert res_h1.present_fdi == present_no46
        assert res_h1.duplicate_fdi == ()
        assert "slot_overflow" not in res_h1.flags

    # Case 1.4: Realistic human tooth-width gradient, single missing central incisor 41 (zero shift of 42..48)
    d_human_41 = {1: 2.7, 2: 8.2, 3: 15.2, 4: 23.0, 5: 31.0, 6: 40.0, 7: 49.0, 8: 58.0}
    r_human_41 = {1: 2.0, 2: 2.1, 3: 2.5, 4: 2.8, 5: 2.8, 6: 3.5, 7: 3.5, 8: 3.4}
    present_no41 = tuple(f for f in PA.PERMANENT_FDI_ALL if f != 41)
    for r_map, seed_i in ((r_human_41, 40), (r_equal, 41)):
        ph_h2 = _rasterize_gradient_arch_volume(present_no41, d_human_41, r_map, seed=seed_i)
        arch_h2 = fit_arch_curve(ph_h2["control_points_lps"], config=EXTRA_CFG, volume=ph_h2["volume"])
        res_h2 = assign_fdi_numbers(ph_h2["teeth_mask"], ph_h2["volume"], arch_h2, config=EXTRA_CFG)
        assert res_h2.status == "ok"
        assert res_h2.target_site_fdi == 41
        assert res_h2.present_fdi == present_no41
        assert {c.fdi for c in res_h2.missing_site_candidates} == {41}
        assert res_h2.missing_site_candidates[0].adjacent_distal_fdi == 42


def test_extra_a206br_blocker2_and_should_fix_fail_closed() -> None:
    """Regression A2-06bR Blocker 2 (string ndarrays) + Should-Fix 1 (unimodal combined) + Should-Fix 2 (bool affines)."""
    ph = PA.build_arch_phantom(scenario="missing_r46", seed=42)
    vol = ph["volume"]
    ctrl = ph["control_points_lps"]
    arch = fit_arch_curve(ctrl, config=EXTRA_CFG, volume=vol)

    # Blocker 2: non-numeric string array, numeric-string array, bytes array, structured void array -> PanoError
    with pytest.raises(PanoError):
        fit_arch_curve(np.full((6, 3), "abc"), config=EXTRA_CFG)
    with pytest.raises(PanoError):
        fit_arch_curve(ctrl.astype(str), config=EXTRA_CFG)
    with pytest.raises(PanoError):
        fit_arch_curve(ctrl.astype("S16"), config=EXTRA_CFG)
    void_arr = np.zeros((6, 3), dtype=[("v", "f8")])
    with pytest.raises(PanoError):
        fit_arch_curve(void_arr, config=EXTRA_CFG)
    bad_str_arch = dataclasses.replace(arch, sample_s_mm=arch.sample_s_mm.astype(str))
    with pytest.raises(PanoError):
        render_panoramic(vol, bad_str_arch, config=EXTRA_CFG)

    # Should-Fix 1: lower-only mask evaluated with arch_jaw="combined" centered on lower arch fails closed
    ph_low = PA.build_arch_phantom(scenario="lower_only_full", seed=43)
    arch_low_as_combined = fit_arch_curve(
        ph_low["control_points_lps"], config=EXTRA_CFG, arch_jaw="combined", volume=ph_low["volume"]
    )
    with pytest.raises(PanoError):
        assign_fdi_numbers(ph_low["teeth_mask"], ph_low["volume"], arch_low_as_combined, config=EXTRA_CFG)

    # Explicit arch_jaw="lower" on the exact same lower-only phantom succeeds cleanly
    arch_low_explicit = fit_arch_curve(
        ph_low["control_points_lps"], config=EXTRA_CFG, arch_jaw="lower", volume=ph_low["volume"]
    )
    res_low_ok = assign_fdi_numbers(
        ph_low["teeth_mask"], ph_low["volume"], arch_low_explicit, config=EXTRA_CFG
    )
    assert res_low_ok.status == "ok"
    assert res_low_ok.present_fdi == ph_low["gt_present_fdi"]

    # Should-Fix 2: boolean and string affines on volume.affine, teeth_affine, and mask.affine -> PanoError
    bool_aff = np.eye(4, dtype=bool)
    str_aff = np.eye(4).astype(str)
    list_bool_aff = [[True, False, False, False], [False, True, False, False], [False, False, True, False], [False, False, False, True]]

    for bad_aff in (bool_aff, str_aff, list_bool_aff):
        bad_vol = Volume(
            data=vol.data,
            affine=bad_aff,  # type: ignore[arg-type]
            spacing=(1.0, 1.0, 1.0),
            series_uid="SYNTH-BAD-AFF",
        )
        with pytest.raises(PanoError):
            render_panoramic(bad_vol, arch, config=EXTRA_CFG)
        with pytest.raises(PanoError):
            assign_fdi_numbers(
                ph["teeth_mask"].data,
                vol,
                arch,
                config=EXTRA_CFG,
                teeth_affine=bad_aff,  # type: ignore[arg-type]
            )

        class _DuckMask:
            data = ph["teeth_mask"].data
            affine = bad_aff

        with pytest.raises(PanoError):
            assign_fdi_numbers(_DuckMask(), vol, arch, config=EXTRA_CFG)


def test_extra_py39_ast_portability_and_governance() -> None:
    """Verify Python 3.9 AST, zero portability violations, zero public numeric constants, and no LPS<->RAS flip."""
    pano_path = Path(pano_mod.__file__)  # type: ignore[arg-type]
    this_path = Path(__file__)
    for p in (pano_path, this_path):
        src = p.read_text(encoding="utf-8")
        if sys.version_info >= (3, 9):
            ast.parse(src, filename=str(p), feature_version=(3, 9))
        assert scan_file(p) == []

    # Zero public numeric constants in ivn.pano
    pub_nums = [
        k for k, v in vars(pano_mod).items() if not k.startswith("_") and isinstance(v, (int, float))
    ]
    assert pub_nums == []

    # No inline LPS <-> RAS coordinate negation (* -1 or diag(-1, -1, ...)) in code (outside docstrings)
    pano_src = pano_path.read_text(encoding="utf-8")
    tree = ast.parse(pano_src)
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            for side in (node.left, node.right):
                if (
                    isinstance(side, ast.UnaryOp)
                    and isinstance(side.op, ast.USub)
                    and isinstance(side.operand, ast.Constant)
                    and side.operand.value in (1, 1.0)
                ):
                    raise AssertionError(f"Disallowed '* -1' coordinate flip at line {node.lineno}")
