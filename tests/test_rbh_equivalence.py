"""Equivalence and fail-closed contract tests between ``ivn.sinus.residual_bone_height``
and ``ivn.geom.geometry.axial_height_to_structure`` (WP A2-04c Step 1).

Written in Step 1 (Carbon / TDD red phase) BEFORE Step 2 refactoring of
``ivn/sinus.py``. All thresholds and tolerances marked ``THAM_SO_MO`` are
synthetic test parameters only — NOT clinical thresholds. Python 3.9+ compatible.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from ivn.geom import phantom_sinus as PS
from ivn.geom.dicom_io import Volume, load_series
from ivn.geom.geometry import GeometryError, Implant, axial_height_to_structure
from ivn.geom.grid import LabelMap
from ivn.sinus import ResidualBoneHeightResult, SinusError, residual_bone_height, segment_sinus_roi

# THAM_SO_MO: synthetic test parameters ONLY (not clinical thresholds).
THAM_SO_MO_EQUIV_TOL_MM = 1e-6
THAM_SO_MO_RBH_TOL_MM = 0.40
THAM_SO_MO_SYNTH_BONE_THRESHOLD = 600.0
THAM_SO_MO_SYNTH_AIR_THRESHOLD = -400.0
THAM_SO_MO_BUDGETS_MM = (0.0, 0.5, 1.0)


def _analytic_crest_to_floor_ray_mm(
    site_lps: tuple[float, float, float],
    axis_lps: tuple[float, float, float],
) -> tuple[float, tuple[float, float, float]]:
    """Exact analytic ray distance from crest plane z=CREST_Z to parabolic sinus floor."""
    sx, sy, sz = site_lps
    dx, dy, dz = axis_lps
    t_crest = (PS.CREST_Z - sz) / dz
    x0 = sx + t_crest * dx
    y0 = sy + t_crest * dy

    kx, ky = PS.FLOOR_CURVATURE_X, PS.FLOOR_CURVATURE_Y
    a = kx * dx * dx + ky * dy * dy
    b = 2.0 * (kx * x0 * dx + ky * y0 * dy) - dz
    c = (PS.SINUS_FLOOR_Z + kx * x0 * x0 + ky * y0 * y0) - PS.CREST_Z
    if abs(a) < 1e-15:
        dt = -c / b
    else:
        disc = b * b - 4.0 * a * c
        assert disc >= 0.0
        dt = (2.0 * c) / (-b + math.sqrt(disc))
    floor_pt = (x0 + dt * dx, y0 + dt * dy, PS.CREST_Z + dt * dz)
    return float(dt), floor_pt


def _make_implant_for_ray(
    site_lps: tuple[float, float, float],
    axis_lps: tuple[float, float, float],
    *,
    length_mm: float = 10.0,
    diameter_mm: float = 4.0,
) -> Implant:
    """Construct an ``Implant`` aligned with ``(site_lps, axis_lps)``."""
    return Implant(
        entry_lps=site_lps,
        apex_lps=(
            site_lps[0] + length_mm * axis_lps[0],
            site_lps[1] + length_mm * axis_lps[1],
            site_lps[2] + length_mm * axis_lps[2],
        ),
        diameter_mm=diameter_mm,
    )


def _generate_random_crestal_rays(
    seed: int = 20261205,
    n_cases: int = 40,
) -> list[tuple[tuple[float, float, float], tuple[float, float, float], float]]:
    """Generate >=30 deterministic crestal-side rays (vertical + oblique up to 15 deg).

    All starting points satisfy ``z <= CREST_Z`` (``in_bone[0] == False`` on the
    phantom_sinus grid) and stay well inside the sinus footprint so every ray
    crosses subantral bone into the sinus cavity even with 4 mm mucosa.
    """
    rng = np.random.default_rng(seed)
    cases: list[tuple[tuple[float, float, float], tuple[float, float, float], float]] = []
    for idx in range(n_cases):
        x = float(rng.uniform(-2.5, 2.5))
        y = float(rng.uniform(-7.0, 7.0))
        z = float(PS.CREST_Z) if idx < 10 else float(rng.uniform(3.5, PS.CREST_Z))
        if idx < 8:
            axis = (0.0, 0.0, 1.0)
        else:
            tilt_rad = math.radians(float(rng.uniform(1.0, 15.0)))
            az_rad = float(rng.uniform(0.0, 2.0 * math.pi))
            axis = (
                math.sin(tilt_rad) * math.cos(az_rad),
                math.sin(tilt_rad) * math.sin(az_rad),
                math.cos(tilt_rad),
            )
        budget = THAM_SO_MO_BUDGETS_MM[idx % len(THAM_SO_MO_BUDGETS_MM)]
        cases.append(((x, y, z), axis, float(budget)))
    return cases


def _assert_pair_equivalent(
    rbh: ResidualBoneHeightResult,
    ax: dict,
    *,
    budget_mm: float,
    analytic_mm: float,
    mucosa_mm: float,
    label: str,
) -> None:
    """Assert numeric equivalence (<= 1e-6) and mucosal immunity against analytic GT."""
    assert isinstance(rbh, ResidualBoneHeightResult)
    assert abs(rbh.rbh_mm - float(ax["height_mm"])) <= THAM_SO_MO_EQUIV_TOL_MM, (
        f"{label}: rbh_mm={rbh.rbh_mm!r} != axial height_mm={ax['height_mm']!r}"
    )
    assert abs(rbh.rbh_after_budget_mm - float(ax["height_after_budget_mm"])) <= THAM_SO_MO_EQUIV_TOL_MM, (
        f"{label}: rbh_after_budget_mm={rbh.rbh_after_budget_mm!r} != "
        f"axial height_after_budget_mm={ax['height_after_budget_mm']!r}"
    )
    assert abs(rbh.discretization_mm - float(ax["discretization_mm"])) <= THAM_SO_MO_EQUIV_TOL_MM
    assert abs(rbh.error_budget_mm - budget_mm) <= 1e-12
    assert abs(float(ax["error_budget_mm"]) - budget_mm) <= 1e-12
    assert abs((rbh.rbh_mm - budget_mm) - rbh.rbh_after_budget_mm) <= THAM_SO_MO_EQUIV_TOL_MM
    assert np.allclose(rbh.crest_point_lps, ax["crest_point_lps"], atol=1e-3)
    assert np.allclose(rbh.sinus_floor_point_lps, ax["structure_hit_lps"], atol=1e-3)

    assert rbh.rbh_mm == pytest.approx(analytic_mm, abs=THAM_SO_MO_RBH_TOL_MM)
    assert float(ax["height_mm"]) == pytest.approx(analytic_mm, abs=THAM_SO_MO_RBH_TOL_MM)
    if mucosa_mm > 0.0:
        assert abs(rbh.rbh_mm - (analytic_mm + mucosa_mm)) > 2.5
        assert abs(float(ax["height_mm"]) - (analytic_mm + mucosa_mm)) > 2.5


def _build_phantom_bundle(tmp_dir, *, mucosa_thickness_mm: float, seed: int, **grid_kw) -> dict:
    gt = PS.write_sinus_phantom(tmp_dir, mucosa_thickness_mm=mucosa_thickness_mm, seed=seed, **grid_kw)
    vol = load_series(tmp_dir)
    seg = segment_sinus_roi(
        vol,
        gt["roi_lps"],
        bone_threshold=THAM_SO_MO_SYNTH_BONE_THRESHOLD,
        air_threshold=THAM_SO_MO_SYNTH_AIR_THRESHOLD,
    )
    return {
        "gt": gt,
        "vol": vol,
        "bone_gt": LabelMap.from_volume(gt["bone_mask"], vol),
        "air_gt": LabelMap.from_volume(gt["air_mask"], vol),
        "cav_gt": LabelMap.from_volume(gt["sinus_cavity_mask"], vol),
        "bone_seg": LabelMap(seg.bone_mask, seg.affine),
        "air_seg": LabelMap(seg.air_mask, seg.affine),
    }


@pytest.fixture(scope="module")
def sinus_no_mucosa(tmp_path_factory) -> dict:
    return _build_phantom_bundle(tmp_path_factory.mktemp("rbh_eq_muc0"), mucosa_thickness_mm=0.0, seed=0)


@pytest.fixture(scope="module")
def sinus_thick_mucosa(tmp_path_factory) -> dict:
    return _build_phantom_bundle(tmp_path_factory.mktemp("rbh_eq_muc4"), mucosa_thickness_mm=4.0, seed=1)


@pytest.fixture(scope="module")
def sinus_flipped_mucosa(tmp_path_factory) -> dict:
    return _build_phantom_bundle(
        tmp_path_factory.mktemp("rbh_eq_flip"),
        mucosa_thickness_mm=4.0,
        seed=2,
        row_dir=(-1, 0, 0),
        col_dir=(0, 1, 0),
    )


def test_rbh_vs_axial_height_randomized_crestal_equivalence(
    sinus_no_mucosa: dict,
    sinus_thick_mucosa: dict,
) -> None:
    """40 random crestal/oblique rays (with & without mucosa) agree within 1e-6."""
    cases = _generate_random_crestal_rays(seed=20261205, n_cases=40)
    assert len(cases) >= 30

    bundles = (
        ("muc0_gt", sinus_no_mucosa, "bone_gt", "air_gt", 0.0),
        ("muc4_air_gt", sinus_thick_mucosa, "bone_gt", "air_gt", 4.0),
        ("muc4_cav_gt", sinus_thick_mucosa, "bone_gt", "cav_gt", 4.0),
        ("muc4_air_seg", sinus_thick_mucosa, "bone_seg", "air_seg", 4.0),
    )

    for idx, (site, axis, budget) in enumerate(cases):
        analytic_mm, _ = _analytic_crest_to_floor_ray_mm(site, axis)
        imp = _make_implant_for_ray(site, axis)
        for tag, bundle, b_key, s_key, muc_mm in bundles:
            vol = bundle["vol"]
            bone_lm = bundle[b_key]
            sinus_lm = bundle[s_key]
            rbh = residual_bone_height(
                bone_lm,
                sinus_lm,
                vol,
                site_lps=site,
                axis_lps=axis,
                error_budget_mm=budget,
            )
            ax = axial_height_to_structure(
                bone_lm,
                sinus_lm,
                vol,
                imp,
                error_budget_mm=budget,
                structure_name="maxillary_sinus",
            )
            _assert_pair_equivalent(
                rbh,
                ax,
                budget_mm=budget,
                analytic_mm=analytic_mm,
                mucosa_mm=muc_mm,
                label=f"{tag}[{idx}]",
            )


def test_mucosal_immunity_equivalence_zero_vs_thick_mucosa(
    sinus_no_mucosa: dict,
    sinus_thick_mucosa: dict,
) -> None:
    """With (4.0 mm) vs without (0.0 mm) mucosa gives identical RBH for both functions."""
    cases = _generate_random_crestal_rays(seed=20261205, n_cases=40)
    # Include a grazing oblique ray along the curved sinus floor edge that
    # exercises nearest-neighbor vs trilinear transition at the bone/air interface.
    grazing_ray = (
        (-1.0336158061393501, 5.121179866183222, 4.287730240161329),
        (-0.20036940975056633, 0.07440085060392017, 0.9768913005373847),
        0.5,
    )
    all_cases = cases + [grazing_ray]

    vol0, bone0, air0 = sinus_no_mucosa["vol"], sinus_no_mucosa["bone_gt"], sinus_no_mucosa["air_gt"]
    vol4, bone4, air4 = sinus_thick_mucosa["vol"], sinus_thick_mucosa["bone_gt"], sinus_thick_mucosa["air_gt"]
    seg_bone0, seg_air0 = sinus_no_mucosa["bone_seg"], sinus_no_mucosa["air_seg"]
    seg_bone4, seg_air4 = sinus_thick_mucosa["bone_seg"], sinus_thick_mucosa["air_seg"]

    for idx, (site, axis, budget) in enumerate(all_cases):
        imp = _make_implant_for_ray(site, axis)
        for src_tag, b0, a0, b4, a4 in (
            ("gt", bone0, air0, bone4, air4),
            ("seg", seg_bone0, seg_air0, seg_bone4, seg_air4),
        ):
            r0 = residual_bone_height(b0, a0, vol0, site_lps=site, axis_lps=axis, error_budget_mm=budget)
            r4 = residual_bone_height(b4, a4, vol4, site_lps=site, axis_lps=axis, error_budget_mm=budget)
            ax0 = axial_height_to_structure(
                b0, a0, vol0, imp, error_budget_mm=budget, structure_name="maxillary_sinus"
            )
            ax4 = axial_height_to_structure(
                b4, a4, vol4, imp, error_budget_mm=budget, structure_name="maxillary_sinus"
            )
            assert abs(r0.rbh_mm - r4.rbh_mm) <= THAM_SO_MO_EQUIV_TOL_MM, (
                f"RBH mucosal drift ({src_tag}[{idx}]): muc0={r0.rbh_mm} vs muc4={r4.rbh_mm}"
            )
            assert abs(float(ax0["height_mm"]) - float(ax4["height_mm"])) <= THAM_SO_MO_EQUIV_TOL_MM, (
                f"axial_height mucosal drift ({src_tag}[{idx}]): "
                f"muc0={ax0['height_mm']} vs muc4={ax4['height_mm']}"
            )
            assert abs(r0.rbh_mm - float(ax0["height_mm"])) <= THAM_SO_MO_EQUIV_TOL_MM
            assert abs(r4.rbh_mm - float(ax4["height_mm"])) <= THAM_SO_MO_EQUIV_TOL_MM


def test_flipped_rotated_affine_and_oblique_symmetry(
    sinus_thick_mucosa: dict,
    sinus_flipped_mucosa: dict,
) -> None:
    """Flipped/rotated affines and symmetric oblique axes agree within 1e-6."""
    vol_std = sinus_thick_mucosa["vol"]
    bone_std = sinus_thick_mucosa["bone_gt"]
    air_std = sinus_thick_mucosa["air_gt"]

    vol_flip = sinus_flipped_mucosa["vol"]
    bone_flip = sinus_flipped_mucosa["bone_gt"]
    air_flip = sinus_flipped_mucosa["air_gt"]

    # 1. Exact index-preserving 180-deg in-plane rotation (row_dir=(-1,0,0), col_dir=(0,-1,0), det=+1).
    nk, nj, ni = vol_std.data.shape
    aff_rot = vol_std.affine.copy()
    aff_rot[:3, 0] = -vol_std.affine[:3, 0]
    aff_rot[:3, 1] = -vol_std.affine[:3, 1]
    aff_rot[:3, 3] = (
        vol_std.affine[:3, 3]
        + (ni - 1) * vol_std.affine[:3, 0]
        + (nj - 1) * vol_std.affine[:3, 1]
    )
    vol_rot = Volume(
        data=vol_std.data[:, ::-1, ::-1].copy(),
        affine=aff_rot,
        spacing=vol_std.spacing,
        series_uid="SYNTH-ROT180",
    )
    bone_rot = LabelMap(bone_std.data[:, ::-1, ::-1].copy(), aff_rot)
    air_rot = LabelMap(air_std.data[:, ::-1, ::-1].copy(), aff_rot)

    th12 = math.radians(12.0)
    site_rot = (0.5, -1.2, 4.6)
    axis_rot = (math.sin(th12) * 0.6, math.sin(th12) * 0.8, math.cos(th12))
    imp_rot = _make_implant_for_ray(site_rot, axis_rot)

    r_std = residual_bone_height(bone_std, air_std, vol_std, site_lps=site_rot, axis_lps=axis_rot, error_budget_mm=0.5)
    r_rot = residual_bone_height(bone_rot, air_rot, vol_rot, site_lps=site_rot, axis_lps=axis_rot, error_budget_mm=0.5)
    a_std = axial_height_to_structure(
        bone_std, air_std, vol_std, imp_rot, error_budget_mm=0.5, structure_name="maxillary_sinus"
    )
    a_rot = axial_height_to_structure(
        bone_rot, air_rot, vol_rot, imp_rot, error_budget_mm=0.5, structure_name="maxillary_sinus"
    )
    assert abs(r_std.rbh_mm - r_rot.rbh_mm) <= THAM_SO_MO_EQUIV_TOL_MM
    assert abs(float(a_std["height_mm"]) - float(a_rot["height_mm"])) <= THAM_SO_MO_EQUIV_TOL_MM
    assert abs(r_std.rbh_mm - float(a_std["height_mm"])) <= THAM_SO_MO_EQUIV_TOL_MM
    assert abs(r_rot.rbh_mm - float(a_rot["height_mm"])) <= THAM_SO_MO_EQUIV_TOL_MM

    # 2. Flipped row_dir=(-1,0,0) mirrors x voxel centers exactly across x=0:
    #    (+dx, dy, dz) in std matches (-dx, dy, dz) in flipped.
    th15 = math.radians(15.0)
    for dx_sign in (1.0, -1.0, 0.0):
        dy = math.sin(th15) if dx_sign == 0.0 else 0.0
        dx = dx_sign * math.sin(th15)
        ax_std = (dx, dy, math.cos(th15))
        ax_mir = (-dx, dy, math.cos(th15))
        imp_s = _make_implant_for_ray(PS.SITE_LPS, ax_std)
        imp_f = _make_implant_for_ray(PS.SITE_LPS, ax_mir)

        rs = residual_bone_height(bone_std, air_std, vol_std, site_lps=PS.SITE_LPS, axis_lps=ax_std, error_budget_mm=0.5)
        rf = residual_bone_height(bone_flip, air_flip, vol_flip, site_lps=PS.SITE_LPS, axis_lps=ax_mir, error_budget_mm=0.5)
        as_ = axial_height_to_structure(
            bone_std, air_std, vol_std, imp_s, error_budget_mm=0.5, structure_name="maxillary_sinus"
        )
        af = axial_height_to_structure(
            bone_flip, air_flip, vol_flip, imp_f, error_budget_mm=0.5, structure_name="maxillary_sinus"
        )
        assert abs(rs.rbh_mm - float(as_["height_mm"])) <= THAM_SO_MO_EQUIV_TOL_MM
        assert abs(rf.rbh_mm - float(af["height_mm"])) <= THAM_SO_MO_EQUIV_TOL_MM
        assert abs(rs.rbh_mm - rf.rbh_mm) <= THAM_SO_MO_EQUIV_TOL_MM

    # 3. Exact +/-y symmetry on standard grid at (0, 0, CREST_Z).
    ax_yp = (0.0, math.sin(th15), math.cos(th15))
    ax_ym = (0.0, -math.sin(th15), math.cos(th15))
    ry_p = residual_bone_height(bone_std, air_std, vol_std, site_lps=PS.SITE_LPS, axis_lps=ax_yp, error_budget_mm=0.5)
    ry_m = residual_bone_height(bone_std, air_std, vol_std, site_lps=PS.SITE_LPS, axis_lps=ax_ym, error_budget_mm=0.5)
    ay_p = axial_height_to_structure(
        bone_std, air_std, vol_std, _make_implant_for_ray(PS.SITE_LPS, ax_yp),
        error_budget_mm=0.5, structure_name="maxillary_sinus",
    )
    ay_m = axial_height_to_structure(
        bone_std, air_std, vol_std, _make_implant_for_ray(PS.SITE_LPS, ax_ym),
        error_budget_mm=0.5, structure_name="maxillary_sinus",
    )
    assert abs(ry_p.rbh_mm - ry_m.rbh_mm) <= THAM_SO_MO_EQUIV_TOL_MM
    assert abs(float(ay_p["height_mm"]) - float(ay_m["height_mm"])) <= THAM_SO_MO_EQUIV_TOL_MM
    assert abs(ry_p.rbh_mm - float(ay_p["height_mm"])) <= THAM_SO_MO_EQUIV_TOL_MM


def test_inside_bone_subcrestal_contractual_distinction(sinus_thick_mucosa: dict) -> None:
    """Verify crestal-side equivalence vs subcrestal (in_bone[0]==True) contract difference.

    - Outside/at crest (z=4.9, z=5.0 -> in_bone[0] == False): both functions
      measure identical crest-to-floor height (~4.80 mm).
    - Inside bone / subcrestal (z=6.0, z=7.5 -> in_bone[0] == True):
      * ``residual_bone_height`` walks backward to crestal entry and still
        reports full crest-to-floor RBH (~4.80 mm, ``crest_point_lps[2] ~= 5.1``).
      * ``axial_height_to_structure`` measures available bone height FROM
        ``imp.entry_lps`` forward (~3.90 mm at z=6.0, ~2.40 mm at z=7.5).
    """
    vol = sinus_thick_mucosa["vol"]
    bone_lm = sinus_thick_mucosa["bone_gt"]
    air_lm = sinus_thick_mucosa["air_gt"]

    # Crestal-side starts agree with each other within 1e-6.
    rbh_crest = residual_bone_height(
        bone_lm, air_lm, vol, site_lps=PS.SITE_LPS, axis_lps=PS.AXIS_LPS, error_budget_mm=0.5
    )
    ax_crest = axial_height_to_structure(
        bone_lm,
        air_lm,
        vol,
        _make_implant_for_ray(PS.SITE_LPS, PS.AXIS_LPS),
        error_budget_mm=0.5,
        structure_name="maxillary_sinus",
    )
    assert abs(rbh_crest.rbh_mm - float(ax_crest["height_mm"])) <= THAM_SO_MO_EQUIV_TOL_MM

    # Subcrestal / mid-bone starts preserve each function's respective contract.
    for z_sub, exp_ax_height in ((6.0, 3.90), (7.5, 2.40)):
        site_sub = (0.0, 0.0, z_sub)
        rbh_sub = residual_bone_height(
            bone_lm, air_lm, vol, site_lps=site_sub, axis_lps=PS.AXIS_LPS, error_budget_mm=0.5
        )
        ax_sub = axial_height_to_structure(
            bone_lm,
            air_lm,
            vol,
            _make_implant_for_ray(site_sub, PS.AXIS_LPS),
            error_budget_mm=0.5,
            structure_name="maxillary_sinus",
        )
        assert abs(rbh_sub.rbh_mm - rbh_crest.rbh_mm) <= THAM_SO_MO_EQUIV_TOL_MM
        assert rbh_sub.crest_point_lps[2] == pytest.approx(PS.CREST_Z, abs=THAM_SO_MO_RBH_TOL_MM)
        assert float(ax_sub["height_mm"]) == pytest.approx(exp_ax_height, abs=THAM_SO_MO_RBH_TOL_MM)
        assert float(ax_sub["height_mm"]) < rbh_sub.rbh_mm - 0.5
        assert ax_sub["crest_point_lps"] == pytest.approx(site_sub, abs=1e-3)


def test_fail_closed_equivalence(
    sinus_thick_mucosa: dict,
    sinus_flipped_mucosa: dict,
) -> None:
    """Both functions fail closed (SinusError vs GeometryError) and never return 0."""
    vol = sinus_thick_mucosa["vol"]
    bone_arr = sinus_thick_mucosa["gt"]["bone_mask"]
    air_arr = sinus_thick_mucosa["gt"]["air_mask"]
    bone_lm = sinus_thick_mucosa["bone_gt"]
    air_lm = sinus_thick_mucosa["air_gt"]
    cav_lm = sinus_thick_mucosa["cav_gt"]
    empty_lm = LabelMap.from_volume(np.zeros_like(bone_arr), vol)
    _, _, z_world = PS.voxel_world(vol.affine, vol.data.shape)
    beyond_roof_lm = LabelMap.from_volume(z_world > 29.2, vol)

    ray_fail_cases = [
        ("reversed_at_crest", bone_lm, air_lm, PS.SITE_LPS, (0.0, 0.0, -1.0)),
        ("reversed_mid_bone", bone_lm, air_lm, (0.0, 0.0, 7.5), (0.0, 0.0, -1.0)),
        ("empty_bone", empty_lm, air_lm, PS.SITE_LPS, PS.AXIS_LPS),
        ("empty_sinus", bone_lm, empty_lm, PS.SITE_LPS, PS.AXIS_LPS),
        ("bone_wall_without_sinus", bone_lm, air_lm, (0.0, 14.5, PS.CREST_Z), PS.AXIS_LPS),
        ("lateral_outside_bone", bone_lm, air_lm, (15.0, 15.0, PS.CREST_Z), PS.AXIS_LPS),
        ("site_inside_air_lumen", bone_lm, air_lm, (0.0, 0.0, 16.0), PS.AXIS_LPS),
        ("site_inside_mucosa_cav", bone_lm, cav_lm, (0.0, 0.0, 12.0), PS.AXIS_LPS),
        ("site_inside_mucosa_air", bone_lm, air_lm, (0.0, 0.0, 12.0), PS.AXIS_LPS),
        ("site_inside_sinus_roof", bone_lm, air_lm, (0.0, 0.0, 27.5), PS.AXIS_LPS),
        ("intervening_second_bone", bone_lm, beyond_roof_lm, PS.SITE_LPS, PS.AXIS_LPS),
        ("site_outside_fov", bone_lm, air_lm, (0.0, 0.0, 60.0), PS.AXIS_LPS),
    ]

    for label, b_lm, s_lm, site, axis in ray_fail_cases:
        imp = _make_implant_for_ray(site, axis)
        with pytest.raises(SinusError, match="."):
            residual_bone_height(
                b_lm, s_lm, vol, site_lps=site, axis_lps=axis, error_budget_mm=0.5
            )
        with pytest.raises(GeometryError, match="."):
            axial_height_to_structure(
                b_lm, s_lm, vol, imp, error_budget_mm=0.5, structure_name="maxillary_sinus"
            )

    # Bare ndarray without affine -> SinusError / GeometryError, zero DeprecationWarning.
    imp_std = _make_implant_for_ray(PS.SITE_LPS, PS.AXIS_LPS)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        with pytest.raises(SinusError):
            residual_bone_height(
                bone_arr, air_lm, vol, site_lps=PS.SITE_LPS, axis_lps=PS.AXIS_LPS, error_budget_mm=0.5
            )
        with pytest.raises(SinusError):
            residual_bone_height(
                bone_lm, air_arr, vol, site_lps=PS.SITE_LPS, axis_lps=PS.AXIS_LPS, error_budget_mm=0.5
            )
        with pytest.raises(GeometryError):
            axial_height_to_structure(
                bone_arr, air_lm, vol, imp_std, error_budget_mm=0.5, structure_name="maxillary_sinus"  # type: ignore[arg-type]
            )
        with pytest.raises(GeometryError):
            axial_height_to_structure(
                bone_lm, air_arr, vol, imp_std, error_budget_mm=0.5, structure_name="maxillary_sinus"  # type: ignore[arg-type]
            )
    assert [w for w in caught if issubclass(w.category, DeprecationWarning)] == []

    # Same-shape mismatched affines (half-voxel shift & flipped acquisition).
    shifted_aff = vol.affine.copy()
    shifted_aff[2, 3] += 0.5 * vol.spacing[2]
    for bad_bone, bad_sinus in (
        (LabelMap(bone_arr, shifted_aff), air_lm),
        (bone_lm, LabelMap(air_arr, shifted_aff)),
        (sinus_flipped_mucosa["bone_gt"], air_lm),
        (bone_lm, sinus_flipped_mucosa["air_gt"]),
    ):
        with pytest.raises(SinusError):
            residual_bone_height(
                bad_bone, bad_sinus, vol, site_lps=PS.SITE_LPS, axis_lps=PS.AXIS_LPS, error_budget_mm=0.5
            )
        with pytest.raises(GeometryError):
            axial_height_to_structure(
                bad_bone, bad_sinus, vol, imp_std, error_budget_mm=0.5, structure_name="maxillary_sinus"
            )

    # Invalid error_budget_mm & step_mm.
    for bad_budget in (-0.1, float("nan"), float("inf"), True, False):
        with pytest.raises(SinusError):
            residual_bone_height(
                bone_lm, air_lm, vol, site_lps=PS.SITE_LPS, axis_lps=PS.AXIS_LPS,
                error_budget_mm=bad_budget,  # type: ignore[arg-type]
            )
        with pytest.raises(GeometryError):
            axial_height_to_structure(
                bone_lm, air_lm, vol, imp_std,
                error_budget_mm=bad_budget, structure_name="maxillary_sinus",  # type: ignore[arg-type]
            )

    for bad_step in (0.0, -0.05, float("nan"), float("inf"), True):
        with pytest.raises(SinusError):
            residual_bone_height(
                bone_lm, air_lm, vol, site_lps=PS.SITE_LPS, axis_lps=PS.AXIS_LPS,
                error_budget_mm=0.5, step_mm=bad_step,  # type: ignore[arg-type]
            )
        with pytest.raises(GeometryError):
            axial_height_to_structure(
                bone_lm, air_lm, vol, imp_std,
                error_budget_mm=0.5, structure_name="maxillary_sinus", step_mm=bad_step,  # type: ignore[arg-type]
            )


# ---------------------------------------------------------------------------
# A2-04c Step 2 regression tests (flicker fix, 300 rays, R1, single core, 1-voxel)
# ---------------------------------------------------------------------------


def test_grazing_ray_0290mm_mucosa_flicker_regression(
    sinus_no_mucosa: dict,
    sinus_thick_mucosa: dict,
) -> None:
    """Exact grazing ray that previously drifted 0.290 mm now agrees <= 1e-6 (muc0 vs muc4)."""
    grazing_cases = (
        (
            "exact_answer_7dec",
            (-1.0336158, 5.1211799, 4.2877302),
            (-0.2003694, 0.0744009, 0.9768913),
        ),
        (
            "exact_full_float64",
            (-1.0336158061393501, 5.121179866183222, 4.287730240161329),
            (-0.20036940975056633, 0.07440085060392017, 0.9768913005373847),
        ),
    )
    vol0, vol4 = sinus_no_mucosa["vol"], sinus_thick_mucosa["vol"]

    for tag, site, axis in grazing_cases:
        # Normalize axis for exact analytic formula consistency (norm diff < 1e-7).
        norm = math.sqrt(axis[0] ** 2 + axis[1] ** 2 + axis[2] ** 2)
        axis_u = (axis[0] / norm, axis[1] / norm, axis[2] / norm)
        analytic_mm, _ = _analytic_crest_to_floor_ray_mm(site, axis_u)
        imp = _make_implant_for_ray(site, axis)

        for src, b_key, a_key in (("gt", "bone_gt", "air_gt"), ("seg", "bone_seg", "air_seg")):
            ax0 = axial_height_to_structure(
                sinus_no_mucosa[b_key],
                sinus_no_mucosa[a_key],
                vol0,
                imp,
                error_budget_mm=0.5,
                structure_name="maxillary_sinus",
            )
            ax4 = axial_height_to_structure(
                sinus_thick_mucosa[b_key],
                sinus_thick_mucosa[a_key],
                vol4,
                imp,
                error_budget_mm=0.5,
                structure_name="maxillary_sinus",
            )
            r0 = residual_bone_height(
                sinus_no_mucosa[b_key],
                sinus_no_mucosa[a_key],
                vol0,
                site_lps=site,
                axis_lps=axis,
                error_budget_mm=0.5,
            )
            r4 = residual_bone_height(
                sinus_thick_mucosa[b_key],
                sinus_thick_mucosa[a_key],
                vol4,
                site_lps=site,
                axis_lps=axis,
                error_budget_mm=0.5,
            )
            assert abs(float(ax0["height_mm"]) - float(ax4["height_mm"])) <= THAM_SO_MO_EQUIV_TOL_MM, (
                f"{tag}/{src}: axial muc0={ax0['height_mm']} vs muc4={ax4['height_mm']}"
            )
            assert abs(r0.rbh_mm - r4.rbh_mm) <= THAM_SO_MO_EQUIV_TOL_MM
            assert abs(r0.rbh_mm - float(ax0["height_mm"])) <= THAM_SO_MO_EQUIV_TOL_MM
            assert abs(r4.rbh_mm - float(ax4["height_mm"])) <= THAM_SO_MO_EQUIV_TOL_MM
            assert r0.rbh_mm == pytest.approx(analytic_mm, abs=THAM_SO_MO_RBH_TOL_MM)


def test_300_randomized_oblique_rays_mucosa_immunity(
    sinus_no_mucosa: dict,
    sinus_thick_mucosa: dict,
) -> None:
    """300 randomized oblique rays show <= 1e-6 muc0 vs muc4 drift (0 failures)."""
    rng = np.random.default_rng(20261206)
    vol0, bone0, air0 = sinus_no_mucosa["vol"], sinus_no_mucosa["bone_gt"], sinus_no_mucosa["air_gt"]
    vol4, bone4, air4 = sinus_thick_mucosa["vol"], sinus_thick_mucosa["bone_gt"], sinus_thick_mucosa["air_gt"]

    n_rays = 300
    for idx in range(n_rays):
        x = float(rng.uniform(-2.5, 2.5))
        y = float(rng.uniform(-7.0, 7.0))
        z = float(rng.uniform(3.5, PS.CREST_Z))
        tilt_rad = math.radians(float(rng.uniform(0.5, 18.0)))
        az_rad = float(rng.uniform(0.0, 2.0 * math.pi))
        axis = (
            math.sin(tilt_rad) * math.cos(az_rad),
            math.sin(tilt_rad) * math.sin(az_rad),
            math.cos(tilt_rad),
        )
        site = (x, y, z)
        imp = _make_implant_for_ray(site, axis)

        ax0 = axial_height_to_structure(
            bone0, air0, vol0, imp, error_budget_mm=0.5, structure_name="maxillary_sinus"
        )
        ax4 = axial_height_to_structure(
            bone4, air4, vol4, imp, error_budget_mm=0.5, structure_name="maxillary_sinus"
        )
        r0 = residual_bone_height(bone0, air0, vol0, site_lps=site, axis_lps=axis, error_budget_mm=0.5)
        r4 = residual_bone_height(bone4, air4, vol4, site_lps=site, axis_lps=axis, error_budget_mm=0.5)

        assert abs(float(ax0["height_mm"]) - float(ax4["height_mm"])) <= THAM_SO_MO_EQUIV_TOL_MM, (
            f"ray[{idx}]: ax0={ax0['height_mm']} vs ax4={ax4['height_mm']}"
        )
        assert abs(r0.rbh_mm - r4.rbh_mm) <= THAM_SO_MO_EQUIV_TOL_MM, (
            f"ray[{idx}]: r0={r0.rbh_mm} vs r4={r4.rbh_mm}"
        )
        assert abs(r0.rbh_mm - float(ax0["height_mm"])) <= THAM_SO_MO_EQUIV_TOL_MM
        assert abs(r4.rbh_mm - float(ax4["height_mm"])) <= THAM_SO_MO_EQUIV_TOL_MM


def test_r1_unrounded_floats_and_single_shared_core_delegation(
    sinus_thick_mucosa: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify R1 (unrounded floats) and strict delegation to _trace_axial_bone_height."""
    import ivn.geom.geometry as geom_mod
    import ivn.sinus as sinus_mod

    # ivn.sinus must NOT carry duplicate ray-sampling helpers anymore.
    assert not hasattr(sinus_mod, "_sample_mask_trilinear")
    assert not hasattr(sinus_mod, "_sample_mask_nearest")

    vol = sinus_thick_mucosa["vol"]
    bone_lm = sinus_thick_mucosa["bone_gt"]
    air_lm = sinus_thick_mucosa["air_gt"]
    site = (-1.0336158, 5.1211799, 4.2877302)
    axis = (-0.2003694, 0.0744009, 0.9768913)
    budget = 0.1234567
    imp = _make_implant_for_ray(site, axis)

    # Spy on _trace_axial_bone_height to verify both public functions delegate to it.
    calls: list[tuple[bool, bool]] = []
    orig_trace = geom_mod._trace_axial_bone_height

    def _spy_trace(*args, **kwargs):
        calls.append((kwargs["walk_back_to_crest"], kwargs["stop_at_struct_entry"]))
        return orig_trace(*args, **kwargs)

    monkeypatch.setattr(geom_mod, "_trace_axial_bone_height", _spy_trace)
    monkeypatch.setattr(sinus_mod, "_trace_axial_bone_height", _spy_trace)

    ax = axial_height_to_structure(
        bone_lm, air_lm, vol, imp, error_budget_mm=budget, structure_name="maxillary_sinus"
    )
    rbh = residual_bone_height(
        bone_lm, air_lm, vol, site_lps=site, axis_lps=axis, error_budget_mm=budget
    )
    assert calls == [(False, True), (True, False)]

    # R1: unrounded floats on both height/rbh, after_budget, discretization, and coordinates.
    assert abs(float(ax["height_mm"]) - round(float(ax["height_mm"]), 3)) > 1e-6
    assert abs(rbh.rbh_mm - round(rbh.rbh_mm, 3)) > 1e-6
    assert abs((float(ax["height_mm"]) - budget) - float(ax["height_after_budget_mm"])) <= 1e-12
    assert abs((rbh.rbh_mm - budget) - rbh.rbh_after_budget_mm) <= 1e-12
    assert abs(float(ax["discretization_mm"]) - 0.5 * max(vol.spacing)) <= 1e-12
    assert abs(rbh.discretization_mm - 0.5 * max(vol.spacing)) <= 1e-12
    assert np.allclose(ax["crest_point_lps"], rbh.crest_point_lps, atol=1e-9)
    assert np.allclose(ax["structure_hit_lps"], rbh.sinus_floor_point_lps, atol=1e-9)
    # Coordinates are unrounded (oblique floor hit does not snap to 3 decimals).
    assert any(abs(c - round(c, 3)) > 1e-6 for c in ax["structure_hit_lps"])
    assert any(abs(c - round(c, 3)) > 1e-6 for c in rbh.sinus_floor_point_lps)


def test_thin_1voxel_floor_oblique_rays_and_convention_distinction(
    sinus_no_mucosa: dict,
) -> None:
    """1-voxel air-side & bone-side floor masks handle oblique rays and fail closed when reversed."""
    vol = sinus_no_mucosa["vol"]
    gt = sinus_no_mucosa["gt"]
    bone_lm = sinus_no_mucosa["bone_gt"]
    air_lm = sinus_no_mucosa["air_gt"]

    x, y, z = PS.voxel_world(vol.affine, vol.data.shape)
    fz = PS.sinus_floor_z(x, y)
    sz = vol.spacing[2]
    fp = (np.abs(x) <= PS.SINUS_HALF_W_X) & (np.abs(y) <= PS.SINUS_HALF_L_Y)
    fl_air_lm = LabelMap.from_volume(fp & (z > fz) & (z <= fz + sz), vol)
    fl_bone_lm = LabelMap.from_volume(fp & (z <= fz) & (z > fz - sz) & gt["bone_mask"], vol)

    # Includes curved-floor stair-step oblique rays up to 15 deg.
    oblique_rays = [
        ((0.0, 0.0, PS.CREST_Z), (0.0, 0.0, 1.0)),
        ((1.09582419, -0.73345872, PS.CREST_Z), (-0.07237353, -0.21081520, 0.97484308)),
        ((-1.90915171, -4.91942567, PS.CREST_Z), (-0.18262077, 0.04459986, 0.98217132)),
        ((0.0, 0.0, PS.CREST_Z), (math.sin(math.radians(15.0)), 0.0, math.cos(math.radians(15.0)))),
    ]
    for site, axis in oblique_rays:
        imp = _make_implant_for_ray(site, axis)
        ref = residual_bone_height(bone_lm, air_lm, vol, site_lps=site, axis_lps=axis, error_budget_mm=0.5)
        r_air = residual_bone_height(bone_lm, fl_air_lm, vol, site_lps=site, axis_lps=axis, error_budget_mm=0.5)
        r_bone = residual_bone_height(bone_lm, fl_bone_lm, vol, site_lps=site, axis_lps=axis, error_budget_mm=0.5)
        ax_air = axial_height_to_structure(
            bone_lm, fl_air_lm, vol, imp, error_budget_mm=0.5, structure_name="maxillary_sinus"
        )
        ax_bone = axial_height_to_structure(
            bone_lm, fl_bone_lm, vol, imp, error_budget_mm=0.5, structure_name="maxillary_sinus"
        )

        # residual_bone_height stops at t_bone_exit for all 3 masks (0 drift).
        assert abs(r_air.rbh_mm - ref.rbh_mm) <= THAM_SO_MO_EQUIV_TOL_MM
        assert abs(r_bone.rbh_mm - ref.rbh_mm) <= THAM_SO_MO_EQUIV_TOL_MM
        # axial_height_to_structure matches on air-side mask, and intentionally stops
        # at entry to the overlapping 1-voxel cortical-exit mask (shorter by <= ~1 voxel).
        assert abs(float(ax_air["height_mm"]) - ref.rbh_mm) <= THAM_SO_MO_EQUIV_TOL_MM
        assert 0.0 < float(ax_bone["height_mm"]) <= r_bone.rbh_mm + THAM_SO_MO_EQUIV_TOL_MM
        assert (r_bone.rbh_mm - float(ax_bone["height_mm"])) <= max(vol.spacing) + 0.15

        # Reversed oblique rays from mid-bone must fail closed on both 1-voxel floor masks.
        mid = (site[0] + 2.5 * axis[0], site[1] + 2.5 * axis[1], site[2] + 2.5 * axis[2])
        rev_ax = (-axis[0], -axis[1], -axis[2])
        rev_imp = _make_implant_for_ray(mid, rev_ax)
        for s_lm in (fl_air_lm, fl_bone_lm):
            with pytest.raises(SinusError):
                residual_bone_height(bone_lm, s_lm, vol, site_lps=mid, axis_lps=rev_ax, error_budget_mm=0.5)
            with pytest.raises(GeometryError):
                axial_height_to_structure(
                    bone_lm, s_lm, vol, rev_imp, error_budget_mm=0.5, structure_name="maxillary_sinus"
                )


def test_reversed_rays_1voxel_floor_bone_side_thin_stepped_and_lateral_fail_closed() -> None:
    """A2-04cR BLOCKER-1 & BLOCKER-2 regression: 0 false passes on thin, stepped, and lateral-edge bone."""
    def _assert_zero_rev_false_pass(vol: Volume, bone_lm: LabelMap, fl_lm: LabelMap, rays: list) -> None:
        for site, axis in rays:
            n = math.sqrt(axis[0] ** 2 + axis[1] ** 2 + axis[2] ** 2)
            au = (axis[0] / n, axis[1] / n, axis[2] / n)
            with pytest.raises(SinusError):
                residual_bone_height(bone_lm, fl_lm, vol, site_lps=site, axis_lps=au, error_budget_mm=0.5)
            imp = _make_implant_for_ray(site, au, length_mm=6.0)
            with pytest.raises(GeometryError):
                axial_height_to_structure(
                    bone_lm, fl_lm, vol, imp, error_budget_mm=0.5, structure_name="maxillary_sinus"
                )

    # 1. Thin curved/flat bone (0.35 mm on sz=0.25; 0.50 & 0.70 mm on sz=0.40) + exact subcrestal sweep.
    for sp, thick_mm, curved, seed in (
        ((0.5, 0.5, 0.25), 0.35, False, 301),
        ((0.5, 0.5, 0.25), 0.35, True, 302),
        ((0.4, 0.4, 0.4), 0.50, True, 303),
        ((0.4, 0.4, 0.4), 0.70, True, 304),
    ):
        shape = (60, 40, 40)
        sx, sy, sz = sp
        aff = np.diag([sx, sy, sz, 1.0])
        aff[:3, 3] = [-10.0, -10.0, 0.0]
        vol = Volume(np.zeros(shape, dtype=np.float32), aff, sp, f"THIN-{thick_mm}")
        x, y, z = PS.voxel_world(aff, shape)
        zf = 9.0 + (0.04 * x * x + 0.02 * y * y if curved else 0.0)
        bone = (np.abs(x) <= 6.0) & (np.abs(y) <= 6.0) & (z >= zf - thick_mm) & (z <= zf)
        fl_bone = bone & (z > zf - sz)
        rng = np.random.default_rng(seed)
        rays = [((-2.52, 1.33, float(pz)), (-0.126, -0.001, -0.992)) for pz in np.linspace(8.35, 8.80, 10)]
        for _ in range(300):
            px = float(rng.uniform(-3.0, 3.0))
            py = float(rng.uniform(-3.0, 3.0))
            pz = float(rng.uniform(8.2, 9.8))
            tilt = math.radians(float(rng.uniform(0.0, 25.0)))
            az = float(rng.uniform(0.0, 2.0 * math.pi))
            rays.append(((px, py, pz), (math.sin(tilt) * math.cos(az), math.sin(tilt) * math.sin(az), -math.cos(tilt))))
        _assert_zero_rev_false_pass(vol, LabelMap(bone, aff), LabelMap(fl_bone, aff), rays)

    # 2. Stepped 1-to-2 voxel bone (k=20 on x<=0, k=20..21 on x>0, fl_bone = top voxel).
    shape_s = (40, 40, 40)
    aff_s = np.diag([0.4, 0.4, 0.4, 1.0])
    aff_s[:3, 3] = [-8.0, -8.0, 0.0]
    vol_s = Volume(np.zeros(shape_s, dtype=np.float32), aff_s, (0.4, 0.4, 0.4), "STEP-1TO2")
    xs, ys, _zs = PS.voxel_world(aff_s, shape_s)
    kk = np.arange(40)[:, None, None]
    bone_s = ((np.abs(xs) <= 5.0) & (np.abs(ys) <= 5.0)) & (
        ((xs <= 0.0) & (kk == 20)) | ((xs > 0.0) & ((kk == 20) | (kk == 21)))
    )
    fl_s = ((np.abs(xs) <= 5.0) & (np.abs(ys) <= 5.0)) & (
        ((xs <= 0.0) & (kk == 20)) | ((xs > 0.0) & (kk == 21))
    )
    rng_s = np.random.default_rng(305)
    rays_s = [((0.0643, 0.5253, 8.5850), (-0.0034, -0.0044, -0.999985))]
    for _ in range(300):
        px = float(rng_s.uniform(-1.5, 1.5))
        py = float(rng_s.uniform(-2.0, 2.0))
        pz = float(rng_s.uniform(7.8, 9.0))
        tilt = math.radians(float(rng_s.uniform(0.0, 25.0)))
        az = float(rng_s.uniform(0.0, 2.0 * math.pi))
        rays_s.append(((px, py, pz), (math.sin(tilt) * math.cos(az), math.sin(tilt) * math.sin(az), -math.cos(tilt))))
    _assert_zero_rev_false_pass(vol_s, LabelMap(bone_s, aff_s), LabelMap(fl_s, aff_s), rays_s)

    # 3. Lateral-edge 1-voxel bone (k=20, |x|<=4, fl_bone: k=20, x<=0).
    bone_l = (np.abs(xs) <= 4.0) & (np.abs(ys) <= 4.0) & (kk == 20)
    fl_l = (xs <= 0.0) & (np.abs(xs) <= 4.0) & (np.abs(ys) <= 4.0) & (kk == 20)
    rng_l = np.random.default_rng(306)
    rays_l = []
    for _ in range(300):
        px = float(rng_l.uniform(-1.0, 1.0))
        py = float(rng_l.uniform(-2.0, 2.0))
        pz = float(rng_l.uniform(7.8, 8.8))
        tilt = math.radians(float(rng_l.uniform(0.0, 35.0)))
        az = float(rng_l.uniform(0.0, 2.0 * math.pi))
        rays_l.append(((px, py, pz), (math.sin(tilt) * math.cos(az), math.sin(tilt) * math.sin(az), -math.cos(tilt))))
    _assert_zero_rev_false_pass(vol_s, LabelMap(bone_l, aff_s), LabelMap(fl_l, aff_s), rays_l)

    # 4. Valid 2-voxel bone (fl_bone & fl_air) and 1-voxel bone (fl_air) forward rays STILL pass cleanly.
    bone2 = (np.abs(xs) <= 5.0) & (np.abs(ys) <= 5.0) & ((kk == 20) | (kk == 21))
    fl_bone2 = (np.abs(xs) <= 5.0) & (np.abs(ys) <= 5.0) & (kk == 21)
    fl_air2 = (np.abs(xs) <= 5.0) & (np.abs(ys) <= 5.0) & (kk == 22)
    r2_b = residual_bone_height(
        LabelMap(bone2, aff_s), LabelMap(fl_bone2, aff_s), vol_s,
        site_lps=(0.0, 0.0, 7.6), axis_lps=(0.0, 0.0, 1.0), error_budget_mm=0.2,
    )
    r2_a = residual_bone_height(
        LabelMap(bone2, aff_s), LabelMap(fl_air2, aff_s), vol_s,
        site_lps=(0.0, 0.0, 7.6), axis_lps=(0.0, 0.0, 1.0), error_budget_mm=0.2,
    )
    assert r2_b.rbh_mm == pytest.approx(0.8, abs=1e-6)
    assert r2_a.rbh_mm == pytest.approx(0.8, abs=1e-6)

    bone1 = (np.abs(xs) <= 5.0) & (np.abs(ys) <= 5.0) & (kk == 20)
    fl_air1 = (np.abs(xs) <= 5.0) & (np.abs(ys) <= 5.0) & (kk == 21)
    r1_a = residual_bone_height(
        LabelMap(bone1, aff_s), LabelMap(fl_air1, aff_s), vol_s,
        site_lps=(0.0, 0.0, 7.6), axis_lps=(0.0, 0.0, 1.0), error_budget_mm=0.2,
    )
    assert r1_a.rbh_mm == pytest.approx(0.4, abs=1e-6)


def test_reversed_rays_phantom_sinus_floor_bone_side_and_steep_oblique_forward(
    sinus_no_mucosa: dict,
    sinus_thick_mucosa: dict,
) -> None:
    """A2-04cR BLOCKER-2 regression: 0 reversed false passes on phantom_sinus + steep 25-55 deg forward pass."""
    for bundle, seed in ((sinus_no_mucosa, 401), (sinus_thick_mucosa, 402)):
        vol = bundle["vol"]
        gt = bundle["gt"]
        bone_lm = bundle["bone_gt"]
        x, y, z = PS.voxel_world(vol.affine, vol.data.shape)
        fz = PS.sinus_floor_z(x, y)
        fp = (np.abs(x) <= PS.SINUS_HALF_W_X) & (np.abs(y) <= PS.SINUS_HALF_L_Y)
        fl_bone_lm = LabelMap.from_volume(fp & (z <= fz) & (z > fz - vol.spacing[2]) & gt["bone_mask"], vol)

        # Carbon's exact reproducers + 500 randomized reversed rays starting in mucosa/lumen/sub-floor bone.
        rev_rays = [
            ((2.966568, -1.112578, 10.2), (-0.2911, 0.0345, -0.9561)),
            ((-2.5235, -6.3463, 12.5739), (-0.2077, -0.1486, -0.9668)),
        ]
        rng = np.random.default_rng(seed)
        for _ in range(500):
            px = float(rng.uniform(-4.0, 4.0))
            py = float(rng.uniform(-8.0, 8.0))
            pz = float(rng.uniform(7.0, 15.0))
            tilt = math.radians(float(rng.uniform(0.0, 20.0)))
            az = float(rng.uniform(0.0, 2.0 * math.pi))
            rev_rays.append(
                ((px, py, pz), (math.sin(tilt) * math.cos(az), math.sin(tilt) * math.sin(az), -math.cos(tilt)))
            )
        for site, axis in rev_rays:
            n = math.sqrt(axis[0] ** 2 + axis[1] ** 2 + axis[2] ** 2)
            au = (axis[0] / n, axis[1] / n, axis[2] / n)
            imp = _make_implant_for_ray(site, au, length_mm=6.0)
            with pytest.raises(SinusError):
                residual_bone_height(bone_lm, fl_bone_lm, vol, site_lps=site, axis_lps=au, error_budget_mm=0.5)
            with pytest.raises(GeometryError):
                axial_height_to_structure(
                    bone_lm, fl_bone_lm, vol, imp, error_budget_mm=0.5, structure_name="maxillary_sinus"
                )

    # Steep oblique valid forward rays (25-55 deg) strictly inside sinus footprint still pass 100% on fl_bone & fl_air.
    vol0, gt0 = sinus_no_mucosa["vol"], sinus_no_mucosa["gt"]
    bone0, air0 = sinus_no_mucosa["bone_gt"], sinus_no_mucosa["air_gt"]
    x0, y0, z0 = PS.voxel_world(vol0.affine, vol0.data.shape)
    fz0 = PS.sinus_floor_z(x0, y0)
    fp0 = (np.abs(x0) <= PS.SINUS_HALF_W_X) & (np.abs(y0) <= PS.SINUS_HALF_L_Y)
    fl_air0 = LabelMap.from_volume(fp0 & (z0 > fz0) & (z0 <= fz0 + vol0.spacing[2]), vol0)
    fl_bone0 = LabelMap.from_volume(fp0 & (z0 <= fz0) & (z0 > fz0 - vol0.spacing[2]) & gt0["bone_mask"], vol0)

    rng_f = np.random.default_rng(777)
    checked = 0
    for _ in range(300):
        px, py = float(rng_f.uniform(-1.5, 1.5)), float(rng_f.uniform(-4.0, 4.0))
        tilt = math.radians(float(rng_f.uniform(25.0, 55.0)))
        az = float(rng_f.uniform(0.0, 2.0 * math.pi))
        axis = (math.sin(tilt) * math.cos(az), math.sin(tilt) * math.sin(az), math.cos(tilt))
        site = (px, py, PS.CREST_Z)
        try:
            ref = residual_bone_height(bone0, air0, vol0, site_lps=site, axis_lps=axis, error_budget_mm=0.5)
        except SinusError:
            continue
        fx, fy, _ = ref.sinus_floor_point_lps
        if abs(fx) > PS.SINUS_HALF_W_X - 1.0 or abs(fy) > PS.SINUS_HALF_L_Y - 1.0:
            continue
        checked += 1
        rb = residual_bone_height(bone0, fl_bone0, vol0, site_lps=site, axis_lps=axis, error_budget_mm=0.5)
        ra = residual_bone_height(bone0, fl_air0, vol0, site_lps=site, axis_lps=axis, error_budget_mm=0.5)
        assert abs(rb.rbh_mm - ref.rbh_mm) <= THAM_SO_MO_EQUIV_TOL_MM
        assert abs(ra.rbh_mm - ref.rbh_mm) <= THAM_SO_MO_EQUIV_TOL_MM
    assert checked >= 150


def test_object_dtype_vec3_fail_closed_no_attribute_error(sinus_no_mucosa: dict) -> None:
    """SHOULD-FIX-1: object-dtype numpy arrays never raise AttributeError; invalid elements fail closed."""
    vol = sinus_no_mucosa["vol"]
    bone_lm = sinus_no_mucosa["bone_gt"]
    air_lm = sinus_no_mucosa["air_gt"]

    for bad_obj in (
        np.array([None, 0.0, 5.0], dtype=object),
        np.array(["0", "0", "5"], dtype=object),
        np.array([True, 0.0, 5.0], dtype=object),
    ):
        with pytest.raises(SinusError):
            residual_bone_height(
                bone_lm, air_lm, vol, site_lps=bad_obj, axis_lps=PS.AXIS_LPS, error_budget_mm=0.5  # type: ignore[arg-type]
            )
        with pytest.raises(SinusError):
            residual_bone_height(
                bone_lm, air_lm, vol, site_lps=PS.SITE_LPS, axis_lps=bad_obj, error_budget_mm=0.5  # type: ignore[arg-type]
            )
        with pytest.raises(GeometryError):
            axial_height_to_structure(
                bone_lm,
                air_lm,
                vol,
                Implant(entry_lps=bad_obj, apex_lps=(0.0, 0.0, 15.0), diameter_mm=4.0),  # type: ignore[arg-type]
                error_budget_mm=0.5,
                structure_name="maxillary_sinus",
            )

    # Valid finite numeric object-dtype arrays are handled cleanly.
    ok_site = np.array([0.0, 0.0, PS.CREST_Z], dtype=object)
    ok_axis = np.array([0.0, 0.0, 1.0], dtype=object)
    r_obj = residual_bone_height(
        bone_lm, air_lm, vol, site_lps=ok_site, axis_lps=ok_axis, error_budget_mm=0.5  # type: ignore[arg-type]
    )
    r_std = residual_bone_height(
        bone_lm, air_lm, vol, site_lps=PS.SITE_LPS, axis_lps=PS.AXIS_LPS, error_budget_mm=0.5
    )
    assert abs(r_obj.rbh_mm - r_std.rbh_mm) <= THAM_SO_MO_EQUIV_TOL_MM
