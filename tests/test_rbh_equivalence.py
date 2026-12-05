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
