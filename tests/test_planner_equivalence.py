"""Step 1 equivalence & anti-duplication tests for ivn.planner (A5-04 FIX).

100% SYNTHETIC — no patient data.
Every clinical threshold / parameter below is SYNTHETIC / THAM_SO_MO — not for clinical use.

Verifies exact equivalence (<= 1e-6 mm / mm^3, exact None parity, exact bool parity)
between ``ivn.planner`` outputs and direct calls to canonical core functions:
- ``ivn.geom.geometry.clearance_to_structure``
- ``ivn.geom.geometry.width_profile`` & ``ivn.geom.geometry.width_deficit``
- ``ivn.geom.geometry.planned_augmentation``
- ``ivn.sinus.residual_bone_height``
- ``ivn.decision.model._validate_reviewer`` (allowlist + AI denylist)
"""
from __future__ import annotations

import ast
import json
import math
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import ivn.decision.model as decision_model
import ivn.planner as planner_mod
from ivn.catalog import load_catalog
from ivn.geom import phantom as P
from ivn.geom import phantom_sinus as PS
from ivn.geom.dicom_io import Volume, load_series
from ivn.geom.geometry import (
    Implant,
    clearance_to_structure,
    implant_surface_points,
    planned_augmentation,
    rasterize_occupancy,
    width_deficit,
    width_profile,
)
from ivn.geom.grid import GeometryError, LabelMap
from ivn.knowledge.corrections import angle_deg
from ivn.planner import (
    CANONICAL_METRIC_NAMES,
    INTERVENTION_LEVEL_BY_GRAFT_TYPE,
    AnatomyMasks,
    CatalogMetadata,
    GraftScenario,
    MeasurementConfig,
    OccupancyMap,
    PlannerConfig,
    PlannerError,
    PlannerInput,
    ProstheticTarget,
    SearchGridConfig,
    plan_candidates,
    plan_with_diagnostics,
)
from ivn.sinus import (
    ResidualBoneHeightResult,
    SinusError,
    implant_sinus_protrusion_mm,
    residual_bone_height,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SYNTHETIC_CATALOG_PATH = REPO_ROOT / "config" / "catalogs" / "SYNTHETIC.json"

# SYNTHETIC / THAM_SO_MO — not clinical thresholds.
SYNTH_REVIEWER = "SYNTHETIC-REVIEWER-1"
SYNTH_MIN_WALL_MM = 1.5
SYNTH_ERROR_BUDGET_MM = 1.0
EQUIV_TOL = 1e-6

_FORBIDDEN_DUPLICATE_SYMBOLS = (
    "_prepare_structure_edt",
    "_exact_surface_points_edt_fallback",
    "_structure_inside_implant_fast",
    "_measure_clearance_from_context",
    "_compute_planned_augmentation_roi",
    "_measure_walls_and_width",
    "_measure_residual_bone_height",
    "_is_ai_actor",
    "_AI_ACTOR_EXACT",
    "_AI_ACTOR_PREFIXES",
)


_K11B_SPN = (0.30 ** 2 + 0.25 ** 2 + 0.40 ** 2) ** 0.5  # K11b analytic bound unit (default synthetic grid)


def _make_catalog_meta() -> CatalogMetadata:
    return CatalogMetadata(
        catalog_id="SYNTH-EQUIV-CAT",
        version="2026.1-synth",
        approved_by=SYNTH_REVIEWER,
        source="config/catalogs/SYNTHETIC.json",
    )


def _make_measurement_cfg(
    *,
    min_wall_mm: float = SYNTH_MIN_WALL_MM,
    error_budget_mm: float = SYNTH_ERROR_BUDGET_MM,
) -> MeasurementConfig:
    return MeasurementConfig(
        config_version="MEAS-EQUIV-1",
        approved_by=SYNTH_REVIEWER,
        min_wall_mm=min_wall_mm,
        error_budget_mm=error_budget_mm,
    )


def _sampling_depths(length_mm: float, step_mm: float) -> list[float]:
    n_depth = int(math.floor(length_mm / step_mm))
    depths = [i * step_mm for i in range(n_depth + 1) if i * step_mm < length_mm - 1e-9]
    depths.append(float(length_mm))
    return depths


def _implant_from_plan(plan) -> Implant:
    return Implant(
        entry_lps=plan.platform_lps,
        apex_lps=plan.apex_lps,
        diameter_mm=plan.diameter_mm,
        catalog_ref=plan.catalog_ref,
    )


def _implant_in_fov(imp: Implant, vol: Volume) -> bool:
    pts = implant_surface_points(imp)
    ijk = vol.lps_to_index(pts)
    nk, nj, ni = vol.data.shape
    shape = np.array([ni, nj, nk], dtype=np.float64)
    return bool(np.all(ijk >= 0.0) and np.all(ijk <= shape - 1.0))


def _ref_clearance(
    imp: Implant,
    struct_lm: LabelMap | None,
    vol: Volume,
    *,
    error_budget_mm: float,
    structure_name: str,
) -> tuple[float | None, float | None, bool | None, float | None]:
    if struct_lm is None:
        return None, None, None, None
    try:
        res = clearance_to_structure(
            imp,
            struct_lm,
            vol,
            error_budget_mm=error_budget_mm,
            structure_name=structure_name,
        )
    except GeometryError:
        return None, None, None, None
    return (
        float(res["value_mm"]),
        float(res["value_after_budget_mm"]),
        bool(res["collision"]),
        float(res["discretization_mm"]),
    )


def _ref_width_and_deficit(
    bone_lm: LabelMap,
    vol: Volume,
    imp: Implant,
    bl_dir_lps: tuple[float, float, float],
    meas: MeasurementConfig,
    *,
    in_fov: bool,
) -> tuple[float | None, float | None]:
    if not in_fov:
        return None, None
    depths = _sampling_depths(imp.length_mm, meas.depth_sample_step_mm)
    try:
        prof = width_profile(
            bone_lm,
            vol,
            imp,
            bl_dir_lps,
            depths,
            step_mm=meas.width_step_mm,
            max_half_mm=meas.width_max_half_mm,
        )
    except GeometryError:
        return None, None
    if any(row["width_mm"] is None or row.get("axis_in_bone") is False for row in prof):
        return None, None
    defs = width_deficit(prof, imp.diameter_mm, meas.min_wall_mm)
    if any(row["deficit_mm"] is None for row in defs):
        return None, None
    return (
        min(float(row["width_mm"]) for row in prof),
        max(float(row["deficit_mm"]) for row in defs),
    )


def _ref_rbh(
    bone_lm: LabelMap,
    sinus_lm: LabelMap | None,
    vol: Volume,
    *,
    site_lps: tuple[float, float, float],
    axis_lps: tuple[float, float, float],
    meas: MeasurementConfig,
) -> ResidualBoneHeightResult | None:
    if sinus_lm is None:
        return None
    try:
        return residual_bone_height(
            bone_lm,
            sinus_lm,
            vol,
            site_lps=site_lps,
            axis_lps=axis_lps,
            error_budget_mm=meas.error_budget_mm,
            step_mm=meas.width_step_mm,
        )
    except SinusError:
        return None


def _assert_none_or_approx(
    actual: float | None,
    expected: float | None,
    label: str,
    *,
    abs_tol: float = EQUIV_TOL,
) -> None:
    assert not isinstance(actual, np.generic), f"{label} returned numpy scalar {type(actual)}"
    if expected is None:
        assert actual is None, f"{label}: expected None (fail-closed), got {actual!r}"
    else:
        assert actual is not None, f"{label}: expected {expected!r}, got None"
        assert math.isfinite(actual), f"{label}: expected finite float, got {actual!r}"
        assert actual == pytest.approx(expected, abs=abs_tol), (
            f"{label}: planner={actual!r} != core={expected!r}"
        )


def _assert_bool_or_none(actual: object, expected: bool | None, label: str) -> None:
    if expected is None:
        assert actual is None, f"{label}: expected None, got {actual!r}"
    else:
        assert type(actual) is bool, f"{label}: expected Python bool, got {type(actual).__name__} ({actual!r})"
        assert actual is expected, f"{label}: planner={actual!r} != core={expected!r}"


def _assert_candidate_equivalence(
    cand,
    *,
    vol: Volume,
    bone_lm: LabelMap,
    eff_bone_lm: LabelMap,
    canal_lm: LabelMap | None,
    sinus_lm: LabelMap | None,
    roots_lm: LabelMap | None,
    prosthetic: ProstheticTarget,
    meas: MeasurementConfig,
    expected_aug_vol: float | None,
) -> None:
    assert set(cand.metrics.keys()) == set(CANONICAL_METRIC_NAMES)
    m = cand.metrics
    imp = _implant_from_plan(cand.plan)
    in_fov = _implant_in_fov(imp, vol)

    # 1. Clearances & collisions vs ivn.geom.geometry.clearance_to_structure
    c_val, c_eff, c_col, c_disc = _ref_clearance(
        imp, canal_lm, vol, error_budget_mm=meas.error_budget_mm, structure_name="mandibular_canal"
    )
    _assert_none_or_approx(m["clearance_canal_mm"], c_val, f"{cand.id}.clearance_canal_mm")
    _assert_none_or_approx(m["clearance_canal_effective_mm"], c_eff, f"{cand.id}.clearance_canal_effective_mm")
    _assert_bool_or_none(m["collision_canal"], c_col, f"{cand.id}.collision_canal")

    s_val, s_eff, s_col, s_disc = _ref_clearance(
        imp, sinus_lm, vol, error_budget_mm=meas.error_budget_mm, structure_name="maxillary_sinus"
    )
    _assert_none_or_approx(m["clearance_sinus_mm"], s_val, f"{cand.id}.clearance_sinus_mm")
    _assert_none_or_approx(m["clearance_sinus_effective_mm"], s_eff, f"{cand.id}.clearance_sinus_effective_mm")
    _assert_bool_or_none(m["collision_sinus"], s_col, f"{cand.id}.collision_sinus")

    r_val, r_eff, r_col, r_disc = _ref_clearance(
        imp, roots_lm, vol, error_budget_mm=meas.error_budget_mm, structure_name="adjacent_roots"
    )
    _assert_none_or_approx(m["clearance_root_mm"], r_val, f"{cand.id}.clearance_root_mm")
    _assert_none_or_approx(m["clearance_root_effective_mm"], r_eff, f"{cand.id}.clearance_root_effective_mm")
    _assert_bool_or_none(m["collision_root"], r_col, f"{cand.id}.collision_root")

    # 2. Width profile & width deficit vs ivn.geom.geometry.width_profile + width_deficit
    exp_width, exp_deficit = _ref_width_and_deficit(
        eff_bone_lm,
        vol,
        imp,
        prosthetic.buccolingual_dir_lps,
        meas,
        in_fov=in_fov,
    )
    _assert_none_or_approx(m["min_ridge_width_mm"], exp_width, f"{cand.id}.min_ridge_width_mm")
    _assert_none_or_approx(m["max_width_deficit_mm"], exp_deficit, f"{cand.id}.max_width_deficit_mm")

    if exp_width is None:
        for wall_key in (
            "buccal_wall_mm",
            "lingual_wall_mm",
            "min_bone_wall_mm",
            "min_bone_wall_effective_mm",
        ):
            assert m[wall_key] is None, f"{cand.id}.{wall_key}: expected None when unmeasurable, got {m[wall_key]!r}"
    else:
        assert isinstance(m["buccal_wall_mm"], float) and math.isfinite(m["buccal_wall_mm"])
        assert isinstance(m["lingual_wall_mm"], float) and math.isfinite(m["lingual_wall_mm"])
        exp_min_wall = min(m["buccal_wall_mm"], m["lingual_wall_mm"])
        _assert_none_or_approx(m["min_bone_wall_mm"], exp_min_wall, f"{cand.id}.min_bone_wall_mm")
        _assert_none_or_approx(
            m["min_bone_wall_effective_mm"],
            exp_min_wall - meas.error_budget_mm,
            f"{cand.id}.min_bone_wall_effective_mm",
        )

    # 3. Containment fail-closed parity on FOV
    if not in_fov:
        assert m["bone_containment_ratio"] is None, f"{cand.id}.bone_containment_ratio must be None out-of-FOV"
    else:
        ratio = m["bone_containment_ratio"]
        assert isinstance(ratio, float) and math.isfinite(ratio) and 0.0 <= ratio <= 1.0

    # 4. Residual bone height vs ivn.sinus.residual_bone_height
    exp_rbh_res = _ref_rbh(
        bone_lm,
        sinus_lm,
        vol,
        site_lps=cand.plan.platform_lps,
        axis_lps=cand.plan.axis_lps,
        meas=meas,
    )
    exp_rbh = (  # Lead K11b 2026-12-10: một chiều, cận bảo thủ
        float(exp_rbh_res.rbh_lower_bound_mm)
        if exp_rbh_res is not None and exp_rbh_res.rbh_lower_bound_mm is not None
        else None
    )
    rbh_disc = float(exp_rbh_res.discretization_mm) if exp_rbh_res is not None else None
    _assert_none_or_approx(m["residual_bone_height_mm"], exp_rbh, f"{cand.id}.residual_bone_height_mm")

    # 5. Augmentation volume, discretization uncertainty, prosthetic alignment
    if cand.plan.graft_type == "none":
        _assert_none_or_approx(m["planned_graft_volume_mm3"], 0.0, f"{cand.id}.planned_graft_volume_mm3")
        assert cand.plan.graft_volume_mm3 is None
    else:
        _assert_none_or_approx(m["planned_graft_volume_mm3"], expected_aug_vol, f"{cand.id}.planned_graft_volume_mm3")
        _assert_none_or_approx(cand.plan.graft_volume_mm3, expected_aug_vol, f"{cand.id}.plan.graft_volume_mm3")

    ref_disc_vals = [d for d in (c_disc, s_disc, r_disc, rbh_disc) if d is not None]
    ref_disc = max(ref_disc_vals) if ref_disc_vals else None
    _assert_none_or_approx(m["discretization_uncertainty_mm"], ref_disc, f"{cand.id}.discretization_uncertainty_mm")

    exp_angle = angle_deg(cand.plan.axis_lps, prosthetic.ideal_axis_lps)
    _assert_none_or_approx(m["prosthetic_angle_deg"], exp_angle, f"{cand.id}.prosthetic_angle_deg")
    exp_offset = math.dist(cand.plan.platform_lps, prosthetic.ideal_platform_lps)
    _assert_none_or_approx(m["platform_offset_mm"], exp_offset, f"{cand.id}.platform_offset_mm")
    _assert_none_or_approx(m["prosthetic_space_mm"], prosthetic.prosthetic_space_mm, f"{cand.id}.prosthetic_space_mm")
    assert m["intervention_level"] == INTERVENTION_LEVEL_BY_GRAFT_TYPE[cand.plan.graft_type]
    assert m["in_catalog"] is True


# ---------------------------------------------------------------------------
# Module-scoped synthetic phantoms (R46 + R16 with/without mucosa)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def r46_env(tmp_path_factory):
    d = tmp_path_factory.mktemp("equiv_r46")
    P.write_phantom(d, noise_sd=0.0, seed=0)
    vol = load_series(d)
    x, y, z = P.voxel_world(vol.affine, vol.data.shape)
    bone_arr = P.bone_fn(x, y, z)
    canal_arr = P.canal_fn(x, y, z)
    roots_arr = (
        (((x ** 2) + ((y - 7.0) ** 2) <= 2.0 ** 2) | ((x ** 2) + ((y + 7.0) ** 2) <= 2.0 ** 2))
        & (z >= -35.0)
        & (z <= P.CREST_Z)
    )
    bone_lm = LabelMap.from_volume(bone_arr, vol)
    canal_lm = LabelMap.from_volume(canal_arr, vol)
    roots_lm = LabelMap.from_volume(roots_arr, vol)

    occ = rasterize_occupancy(P.graft_region_fn, vol, P.GRAFT_BBOX, supersample=5)
    target_occ = np.maximum(bone_arr.astype(np.float32), occ)
    target_occ_map = OccupancyMap(target_occ, vol.affine.copy())
    roi_half_lm = LabelMap.from_volume(y >= 0.0, vol)

    catalog = load_catalog(SYNTHETIC_CATALOG_PATH)
    prosthetic = ProstheticTarget(
        site_fdi=46,
        ideal_platform_lps=(0.0, 0.0, P.CREST_Z),
        ideal_axis_lps=(0.0, 0.0, -1.0),
        buccolingual_dir_lps=(1.0, 0.0, 0.0),
        prosthetic_space_mm=9.5,
    )
    return {
        "vol": vol,
        "bone_lm": bone_lm,
        "canal_lm": canal_lm,
        "roots_lm": roots_lm,
        "target_occ": target_occ,
        "target_occ_map": target_occ_map,
        "roi_half_lm": roi_half_lm,
        "catalog": catalog,
        "prosthetic": prosthetic,
    }


def _build_r16_env(tmp_path_factory, *, mucosa_thickness_mm: float, seed: int):
    d = tmp_path_factory.mktemp(f"equiv_r16_m{int(mucosa_thickness_mm)}")
    meta = PS.write_sinus_phantom(d, mucosa_thickness_mm=mucosa_thickness_mm, noise_sd=0.0, seed=seed)
    vol = load_series(d)
    bone_lm = LabelMap.from_volume(meta["bone_mask"], vol)
    air_lm = LabelMap.from_volume(meta["air_mask"], vol)
    mucosa_lm = LabelMap.from_volume(meta["mucosa_mask"], vol)
    cavity_lm = LabelMap.from_volume(meta["sinus_cavity_mask"], vol)

    x, y, z = P.voxel_world(vol.affine, vol.data.shape)
    lift_box = (
        (np.abs(x) <= 4.0)
        & (np.abs(y) <= 4.0)
        & (z >= PS.SINUS_FLOOR_Z)
        & (z <= PS.SINUS_FLOOR_Z + 4.0)
    )
    target_lift_lm = LabelMap.from_volume(bone_lm.data | lift_box, vol)

    r16_catalog = [
        SimpleNamespace(
            manufacturer="SYNTHETIC_MFG",
            model="SYNTH-Max",
            ref="SYNTH-4.0x3.5-SHORT",
            diameter_mm=4.0,
            length_mm=3.5,
            kind="short",
        ),
        SimpleNamespace(
            manufacturer="SYNTHETIC_MFG",
            model="SYNTH-Max",
            ref="SYNTH-4.0x10.0-LONG",
            diameter_mm=4.0,
            length_mm=10.0,
            kind="standard",
        ),
    ]
    prosthetic = ProstheticTarget(
        site_fdi=16,
        ideal_platform_lps=(0.0, 0.0, 5.3),
        ideal_axis_lps=(0.0, 0.0, 1.0),
        buccolingual_dir_lps=(1.0, 0.0, 0.0),
    )
    return {
        "vol": vol,
        "bone_lm": bone_lm,
        "air_lm": air_lm,
        "mucosa_lm": mucosa_lm,
        "cavity_lm": cavity_lm,
        "target_lift_lm": target_lift_lm,
        "catalog": r16_catalog,
        "prosthetic": prosthetic,
    }


@pytest.fixture(scope="module")
def r16_no_mucosa(tmp_path_factory):
    return _build_r16_env(tmp_path_factory, mucosa_thickness_mm=0.0, seed=0)


@pytest.fixture(scope="module")
def r16_thick_mucosa(tmp_path_factory):
    return _build_r16_env(tmp_path_factory, mucosa_thickness_mm=4.0, seed=1)


# ---------------------------------------------------------------------------
# 1. R46 Equivalence Tests (>= 20 diverse randomized poses + GBR occupancy)
# ---------------------------------------------------------------------------


def test_r46_randomized_batch_equivalence_to_core_geometry(r46_env):
    """24-pose randomized batch (vertical, tilted, shifted, colliding, shallow, outside-bone, out-of-FOV)."""
    rng = np.random.default_rng(20261205)
    vol = r46_env["vol"]
    bone_lm = r46_env["bone_lm"]
    canal_lm = r46_env["canal_lm"]
    roots_lm = r46_env["roots_lm"]
    prosthetic = r46_env["prosthetic"]
    meas = _make_measurement_cfg()

    # 4 apical x 3 BL x 1 MD x (0° + 2 tilted azimuths = 3) = 36 poses in ONE batch call.
    apical_offsets = (
        round(float(rng.uniform(-2.0, -0.8)), 3),  # shallow coronal to crest
        round(float(rng.uniform(0.0, 1.0)), 3),    # crestal / normal
        round(float(rng.uniform(6.0, 8.0)), 3),    # deep canal-colliding (L=10)
        20.0,                                      # out of FOV
    )
    bl_offsets = (
        0.0,
        round(float(rng.uniform(0.4, 0.9)), 3),    # asymmetric wall shift
        5.0,                                       # outside ridge bone
    )
    md_offsets = (round(float(rng.uniform(-4.5, -1.5)), 3),)
    tilts = (0.0, round(float(rng.uniform(8.0, 16.0)), 3))
    azimuths = (
        round(float(rng.uniform(15.0, 75.0)), 3),
        round(float(rng.uniform(195.0, 260.0)), 3),
    )

    grid = SearchGridConfig(
        apical_offsets_mm=apical_offsets,
        buccolingual_offsets_mm=bl_offsets,
        mesiodistal_offsets_mm=md_offsets,
        tilt_angles_deg=tilts,
        tilt_azimuths_deg=azimuths,
        max_candidates=300,
        catalog_subset_refs=("SYNTH-3.0x10.0", "SYNTH-4.0x10.0"),
    )
    gbr_scenario = GraftScenario(
        graft_type="gbr",
        indicated_by=SYNTH_REVIEWER,
        target_bone=r46_env["target_occ_map"],
    )
    inp = PlannerInput(
        case_ref="EQUIV-R46-BATCH",
        volume=vol,
        masks=AnatomyMasks(
            bone=bone_lm,
            mandibular_canal=canal_lm,
            adjacent_roots=roots_lm,
        ),
        prosthetic=prosthetic,
        catalog=r46_env["catalog"],
        catalog_meta=_make_catalog_meta(),
        config=PlannerConfig(search_grid=grid, measurement=meas),
        graft_scenarios=(gbr_scenario,),
    )

    out = plan_with_diagnostics(inp)
    assert out.pose_count == 36
    assert out.scenario_count == 2
    assert len(out.candidates) == 144

    aug_mask, aug_info = planned_augmentation(
        r46_env["target_occ"],
        bone_lm,
        vol,
        target_affine=vol.affine.copy(),
    )
    gbr_bone_lm = LabelMap.from_volume(bone_lm.data | aug_mask.to_dense(), vol)
    exp_aug_vol = float(aug_info["planned_volume_mm3"])
    aug_prov = out.provenance.get("augmentation_scenarios", {}).get("gbr_0")
    if aug_prov is not None:
        _assert_none_or_approx(aug_prov["planned_volume_mm3"], exp_aug_vol, "provenance.gbr_0.planned_volume_mm3")
        _assert_none_or_approx(
            aug_prov["discretization_uncertainty_mm3"],
            float(aug_info["discretization_uncertainty_mm3"]),
            "provenance.gbr_0.discretization_uncertainty_mm3",
        )

    for cand in out.candidates:
        is_gbr = cand.plan.graft_type == "gbr"
        _assert_candidate_equivalence(
            cand,
            vol=vol,
            bone_lm=bone_lm,
            eff_bone_lm=gbr_bone_lm if is_gbr else bone_lm,
            canal_lm=canal_lm,
            sinus_lm=None,
            roots_lm=roots_lm,
            prosthetic=prosthetic,
            meas=meas,
            expected_aug_vol=exp_aug_vol if is_gbr else 0.0,
        )


def test_r46_twenty_four_independent_random_poses_and_interior_overlap(r46_env):
    """24 independent seeded poses covering all categories + interior overlap + ROI-clipped GBR."""
    py_rng = random.Random(20261205)
    rng = np.random.default_rng(20261206)
    vol = r46_env["vol"]
    bone_lm = r46_env["bone_lm"]
    canal_lm = r46_env["canal_lm"]

    # Add a small interior root voxel cluster inside vertical center implant (0, 0, -26).
    x, y, z = P.voxel_world(vol.affine, vol.data.shape)
    base_roots = r46_env["roots_lm"].data.copy()
    c_ijk = np.rint(vol.lps_to_index([[0.0, 0.0, -26.0]])[0]).astype(int)
    base_roots[
        c_ijk[2] - 1 : c_ijk[2] + 2,
        c_ijk[1] - 1 : c_ijk[1] + 2,
        c_ijk[0] - 1 : c_ijk[0] + 2,
    ] = True
    roots_lm = LabelMap.from_volume(base_roots, vol)

    prosthetic = r46_env["prosthetic"]
    meas = _make_measurement_cfg()
    gbr_roi = GraftScenario(
        graft_type="gbr",
        indicated_by=SYNTH_REVIEWER,
        target_bone=r46_env["target_occ"],
        roi=r46_env["roi_half_lm"],
        target_bone_affine=vol.affine.copy(),
    )
    aug_mask, aug_info = planned_augmentation(
        r46_env["target_occ"],
        bone_lm,
        vol,
        roi=r46_env["roi_half_lm"],
        target_affine=vol.affine.copy(),
    )
    gbr_bone_lm = LabelMap.from_volume(bone_lm.data | aug_mask.to_dense(), vol)
    exp_aug_vol = float(aug_info["planned_volume_mm3"])

    # 24 diverse randomized poses: (da, db, dm, tilt_deg, azim_deg, cat_ref)
    pose_specs: list[tuple[float, float, float, float, float, str]] = [
        # 1..4: vertical inside bone (including exact (0,0,0) hitting interior root cluster)
        (0.0, 0.0, 0.0, 0.0, 0.0, "SYNTH-4.0x10.0"),
        (float(rng.uniform(0.0, 1.5)), float(rng.uniform(-0.6, 0.6)), float(rng.uniform(-3.0, 3.0)), 0.0, 0.0, "SYNTH-3.0x10.0"),
        (float(rng.uniform(0.0, 1.5)), float(rng.uniform(-0.8, 0.8)), float(rng.uniform(-3.5, 3.5)), 0.0, 0.0, "SYNTH-4.0x8.5"),
        (float(rng.uniform(0.2, 2.0)), float(rng.uniform(-0.5, 0.5)), float(rng.uniform(-2.0, 2.0)), 0.0, 0.0, "SYNTH-4.0x6.0"),
    ]
    # 5..10: tilted poses
    for _ in range(6):
        pose_specs.append((
            float(rng.uniform(0.0, 2.0)),
            float(rng.uniform(-0.8, 0.8)),
            float(rng.uniform(-3.5, 3.5)),
            float(rng.uniform(3.0, 20.0)),
            float(rng.uniform(0.0, 360.0)),
            py_rng.choice(["SYNTH-3.0x10.0", "SYNTH-4.0x8.5", "SYNTH-4.0x10.0"]),
        ))
    # 11..14: shifted BL / MD
    for _ in range(4):
        sign_b = -1.0 if py_rng.random() < 0.5 else 1.0
        pose_specs.append((
            float(rng.uniform(0.0, 1.5)),
            sign_b * float(rng.uniform(0.5, 1.6)),
            float(rng.uniform(-4.5, 4.5)),
            float(rng.uniform(0.0, 10.0)),
            float(rng.uniform(0.0, 360.0)),
            "SYNTH-3.0x10.0",
        ))
    # 15..18: deep colliding (canal / adjacent roots)
    for idx in range(4):
        if idx < 2:
            pose_specs.append((float(rng.uniform(5.8, 8.5)), float(rng.uniform(-0.5, 0.5)), float(rng.uniform(-3.0, 3.0)), float(rng.uniform(0.0, 8.0)), float(rng.uniform(0.0, 360.0)), "SYNTH-4.0x10.0"))
        else:
            sign_m = -1.0 if idx == 2 else 1.0
            pose_specs.append((0.5, 0.0, sign_m * float(rng.uniform(4.2, 5.5)), 0.0, 0.0, "SYNTH-4.0x10.0"))
    # 19..20: shallow coronal-to-crest (axis outside bone at depth=0)
    for _ in range(2):
        pose_specs.append((
            float(rng.uniform(-2.5, -0.6)),
            float(rng.uniform(-0.5, 0.5)),
            float(rng.uniform(-3.0, 3.0)),
            float(rng.uniform(0.0, 10.0)),
            float(rng.uniform(0.0, 360.0)),
            "SYNTH-4.0x10.0",
        ))
    # 21..22: outside-bone lateral poses (still inside FOV)
    for sign_b in (-1.0, 1.0):
        pose_specs.append((
            0.5,
            sign_b * float(rng.uniform(4.6, 6.0)),
            float(rng.uniform(-3.0, 3.0)),
            0.0,
            0.0,
            "SYNTH-4.0x10.0",
        ))
    # 23..24: out-of-FOV poses (apical overflow and mesiodistal overflow)
    pose_specs.append((18.0, 0.0, 0.0, 0.0, 0.0, "SYNTH-4.0x10.0"))
    pose_specs.append((0.0, 0.0, 22.0, 0.0, 0.0, "SYNTH-4.0x10.0"))

    assert len(pose_specs) == 24

    for idx, (da, db, dm, tilt, azim, ref) in enumerate(pose_specs):
        grid = SearchGridConfig(
            apical_offsets_mm=(da,),
            buccolingual_offsets_mm=(db,),
            mesiodistal_offsets_mm=(dm,),
            tilt_angles_deg=(tilt,),
            tilt_azimuths_deg=(azim,),
            max_candidates=10,
            catalog_subset_refs=(ref,),
        )
        inp = PlannerInput(
            case_ref=f"EQUIV-R46-POSE-{idx:02d}",
            volume=vol,
            masks=AnatomyMasks(bone=bone_lm, mandibular_canal=canal_lm, adjacent_roots=roots_lm),
            prosthetic=prosthetic,
            catalog=r46_env["catalog"],
            catalog_meta=_make_catalog_meta(),
            config=PlannerConfig(search_grid=grid, measurement=meas),
            graft_scenarios=(gbr_roi,),
        )
        cands = plan_candidates(inp)
        assert len(cands) == 2
        for cand in cands:
            is_gbr = cand.plan.graft_type == "gbr"
            _assert_candidate_equivalence(
                cand,
                vol=vol,
                bone_lm=bone_lm,
                eff_bone_lm=gbr_bone_lm if is_gbr else bone_lm,
                canal_lm=canal_lm,
                sinus_lm=None,
                roots_lm=roots_lm,
                prosthetic=prosthetic,
                meas=meas,
                expected_aug_vol=exp_aug_vol if is_gbr else 0.0,
            )


# ---------------------------------------------------------------------------
# 2. R16 Maxillary Sinus Equivalence Tests (0 mm and 4 mm mucosa)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "fixture_name,use_air_mask",
    [
        ("r16_no_mucosa", False),
        ("r16_thick_mucosa", True),
        ("r16_thick_mucosa", False),
    ],
)
def test_r16_sinus_randomized_batch_equivalence(request, fixture_name, use_air_mask):
    """Randomized batch on R16 (0 mm and 4 mm mucosa) matches clearance, width, aug, and RBH."""
    env = request.getfixturevalue(fixture_name)
    rng = np.random.default_rng(20261207)
    vol = env["vol"]
    bone_lm = env["bone_lm"]
    sinus_lm = env["air_lm"] if use_air_mask else env["cavity_lm"]
    mucosa_lm = env["mucosa_lm"] if use_air_mask else None
    prosthetic = env["prosthetic"]
    meas = _make_measurement_cfg()

    # 5 apical x 3 BL x 1 MD x (0°, ~12° x 2 azim, 180° x 2 azim = 5 tilt pairs) -> 75 poses in ONE batch call.
    grid = SearchGridConfig(
        apical_offsets_mm=(
            -15.0,                                      # out of FOV
            round(float(rng.uniform(-1.8, -0.8)), 3),   # shallow coronal to crest
            0.0,                                        # crestal
            round(float(rng.uniform(1.0, 2.2)), 3),     # mid-bone
            round(float(rng.uniform(7.5, 10.5)), 3),    # inside mucosa / sinus lumen
        ),
        buccolingual_offsets_mm=(
            0.0,
            round(float(rng.uniform(2.0, 3.5)), 3),
            10.5,                                       # outside maxilla bone
        ),
        mesiodistal_offsets_mm=(round(float(rng.uniform(-4.0, 4.0)), 3),),
        tilt_angles_deg=(0.0, round(float(rng.uniform(7.0, 15.0)), 3), 180.0),
        tilt_azimuths_deg=(
            round(float(rng.uniform(10.0, 80.0)), 3),
            round(float(rng.uniform(190.0, 260.0)), 3),
        ),
        max_candidates=400,
    )
    sinus_scenario = GraftScenario(
        graft_type="sinus_lift_lateral",
        indicated_by=SYNTH_REVIEWER,
        target_bone=env["target_lift_lm"],
        planned_sinus_elevation_mm=4.0,
    )
    inp = PlannerInput(
        case_ref="EQUIV-R16-BATCH",
        volume=vol,
        masks=AnatomyMasks(
            bone=bone_lm,
            mandibular_canal=None,
            maxillary_sinus=sinus_lm,
            sinus_mucosa=mucosa_lm,
        ),
        prosthetic=prosthetic,
        catalog=env["catalog"],
        catalog_meta=_make_catalog_meta(),
        config=PlannerConfig(search_grid=grid, measurement=meas),
        graft_scenarios=(sinus_scenario,),
    )

    out = plan_with_diagnostics(inp)
    assert out.pose_count == 75
    assert len(out.candidates) == 300

    aug_mask, aug_info = planned_augmentation(env["target_lift_lm"], bone_lm, vol)
    lifted_bone_lm = LabelMap.from_volume(bone_lm.data | aug_mask.to_dense(), vol)
    exp_aug_vol = float(aug_info["planned_volume_mm3"])

    for cand in out.candidates:
        is_lift = cand.plan.graft_type == "sinus_lift_lateral"
        _assert_candidate_equivalence(
            cand,
            vol=vol,
            bone_lm=bone_lm,
            eff_bone_lm=lifted_bone_lm if is_lift else bone_lm,
            canal_lm=None,
            sinus_lm=sinus_lm,
            roots_lm=None,
            prosthetic=prosthetic,
            meas=meas,
            expected_aug_vol=exp_aug_vol if is_lift else 0.0,
        )


def test_r16_twenty_two_independent_random_poses_thick_mucosa(r16_thick_mucosa):
    """22 independent continuous random poses on R16 (4 mm mucosa) verify RBH, clearance & width parity."""
    py_rng = random.Random(20261208)
    rng = np.random.default_rng(20261208)
    env = r16_thick_mucosa
    vol = env["vol"]
    bone_lm = env["bone_lm"]
    air_lm = env["air_lm"]
    mucosa_lm = env["mucosa_lm"]
    prosthetic = env["prosthetic"]
    meas = _make_measurement_cfg()

    pose_specs: list[tuple[float, float, float, float, float, str]] = [
        # 4 vertical poses
        (0.0, 0.0, 0.0, 0.0, 0.0, "SYNTH-4.0x3.5-SHORT"),
        (0.5, 0.0, 0.0, 0.0, 0.0, "SYNTH-4.0x10.0-LONG"),
        (float(rng.uniform(0.0, 1.0)), float(rng.uniform(-3.0, 3.0)), float(rng.uniform(-6.0, 6.0)), 0.0, 0.0, "SYNTH-4.0x3.5-SHORT"),
        (float(rng.uniform(0.2, 1.2)), float(rng.uniform(-2.0, 2.0)), float(rng.uniform(-4.0, 4.0)), 0.0, 0.0, "SYNTH-4.0x10.0-LONG"),
    ]
    # 6 tilted poses across curved sinus floor
    for _ in range(6):
        pose_specs.append((
            float(rng.uniform(0.0, 1.5)),
            float(rng.uniform(-3.0, 3.0)),
            float(rng.uniform(-6.0, 6.0)),
            float(rng.uniform(4.0, 22.0)),
            float(rng.uniform(0.0, 360.0)),
            py_rng.choice(["SYNTH-4.0x3.5-SHORT", "SYNTH-4.0x10.0-LONG"]),
        ))
    # 4 deep colliding / inside mucosa & sinus lumen
    for idx in range(4):
        da = float(rng.uniform(2.5, 4.5)) if idx < 2 else float(rng.uniform(6.0, 11.5))
        pose_specs.append((
            da,
            float(rng.uniform(-2.0, 2.0)),
            float(rng.uniform(-3.0, 3.0)),
            float(rng.uniform(0.0, 10.0)),
            float(rng.uniform(0.0, 360.0)),
            "SYNTH-4.0x10.0-LONG",
        ))
    # 3 shallow coronal-to-crest poses
    for _ in range(3):
        pose_specs.append((
            float(rng.uniform(-2.0, -0.5)),
            float(rng.uniform(-2.5, 2.5)),
            float(rng.uniform(-4.0, 4.0)),
            float(rng.uniform(0.0, 12.0)),
            float(rng.uniform(0.0, 360.0)),
            "SYNTH-4.0x3.5-SHORT",
        ))
    # 2 outside-bone poses
    for sign_b in (-1.0, 1.0):
        pose_specs.append((0.5, sign_b * float(rng.uniform(9.8, 12.0)), 0.0, 0.0, 0.0, "SYNTH-4.0x3.5-SHORT"))
    # 2 out-of-FOV poses
    pose_specs.append((-15.0, 0.0, 0.0, 0.0, 0.0, "SYNTH-4.0x3.5-SHORT"))
    pose_specs.append((0.0, 0.0, 23.0, 0.0, 0.0, "SYNTH-4.0x3.5-SHORT"))
    # 1 reversed downward axis away from sinus
    pose_specs.append((0.0, 0.0, 0.0, 180.0, 0.0, "SYNTH-4.0x3.5-SHORT"))

    assert len(pose_specs) == 22

    for idx, (da, db, dm, tilt, azim, ref) in enumerate(pose_specs):
        grid = SearchGridConfig(
            apical_offsets_mm=(da,),
            buccolingual_offsets_mm=(db,),
            mesiodistal_offsets_mm=(dm,),
            tilt_angles_deg=(tilt,),
            tilt_azimuths_deg=(azim,),
            max_candidates=10,
            catalog_subset_refs=(ref,),
        )
        inp = PlannerInput(
            case_ref=f"EQUIV-R16-POSE-{idx:02d}",
            volume=vol,
            masks=AnatomyMasks(
                bone=bone_lm,
                mandibular_canal=None,
                maxillary_sinus=air_lm,
                sinus_mucosa=mucosa_lm,
            ),
            prosthetic=prosthetic,
            catalog=env["catalog"],
            catalog_meta=_make_catalog_meta(),
            config=PlannerConfig(search_grid=grid, measurement=meas),
        )
        cands = plan_candidates(inp)
        assert len(cands) == 1
        _assert_candidate_equivalence(
            cands[0],
            vol=vol,
            bone_lm=bone_lm,
            eff_bone_lm=bone_lm,
            canal_lm=None,
            sinus_lm=air_lm,
            roots_lm=None,
            prosthetic=prosthetic,
            meas=meas,
            expected_aug_vol=0.0,
        )


# ---------------------------------------------------------------------------
# 3. Fail-Closed Empty Risk Masks & Reviewer Allowlist / AI Denylist
# ---------------------------------------------------------------------------


def test_fail_closed_empty_risk_masks_match_core_exceptions(r46_env, r16_no_mucosa):
    """Empty optional risk masks raise GeometryError/SinusError in core -> None in planner."""
    vol46 = r46_env["vol"]
    empty_46 = LabelMap.from_volume(np.zeros_like(r46_env["canal_lm"].data), vol46)
    meas = _make_measurement_cfg()
    grid = SearchGridConfig(
        apical_offsets_mm=(0.0,),
        buccolingual_offsets_mm=(0.0,),
        mesiodistal_offsets_mm=(0.0,),
        tilt_angles_deg=(0.0,),
        tilt_azimuths_deg=(),
        max_candidates=10,
        catalog_subset_refs=("SYNTH-4.0x10.0",),
    )

    c_r46 = plan_candidates(
        PlannerInput(
            case_ref="EQUIV-EMPTY-R46",
            volume=vol46,
            masks=AnatomyMasks(
                bone=r46_env["bone_lm"],
                mandibular_canal=empty_46,
                adjacent_roots=empty_46,
            ),
            prosthetic=r46_env["prosthetic"],
            catalog=r46_env["catalog"],
            catalog_meta=_make_catalog_meta(),
            config=PlannerConfig(search_grid=grid, measurement=meas),
        )
    )[0]
    imp46 = _implant_from_plan(c_r46.plan)
    with pytest.raises(GeometryError):
        clearance_to_structure(imp46, empty_46, vol46, error_budget_mm=meas.error_budget_mm, structure_name="mandibular_canal")
    for k in (
        "clearance_canal_mm",
        "clearance_canal_effective_mm",
        "collision_canal",
        "clearance_root_mm",
        "clearance_root_effective_mm",
        "collision_root",
    ):
        assert c_r46.metrics[k] is None

    vol16 = r16_no_mucosa["vol"]
    empty_16 = LabelMap.from_volume(np.zeros_like(r16_no_mucosa["cavity_lm"].data), vol16)
    grid16 = SearchGridConfig(
        apical_offsets_mm=(0.0,),
        buccolingual_offsets_mm=(0.0,),
        mesiodistal_offsets_mm=(0.0,),
        tilt_angles_deg=(0.0,),
        tilt_azimuths_deg=(),
        max_candidates=10,
        catalog_subset_refs=("SYNTH-4.0x10.0-LONG",),
    )
    c_r16 = plan_candidates(
        PlannerInput(
            case_ref="EQUIV-EMPTY-R16",
            volume=vol16,
            masks=AnatomyMasks(bone=r16_no_mucosa["bone_lm"], maxillary_sinus=empty_16),
            prosthetic=r16_no_mucosa["prosthetic"],
            catalog=r16_no_mucosa["catalog"],
            catalog_meta=_make_catalog_meta(),
            config=PlannerConfig(search_grid=grid16, measurement=meas),
        )
    )[0]
    with pytest.raises(SinusError):
        residual_bone_height(
            r16_no_mucosa["bone_lm"],
            empty_16,
            vol16,
            site_lps=c_r16.plan.platform_lps,
            axis_lps=c_r16.plan.axis_lps,
            error_budget_mm=meas.error_budget_mm,
        )
    for k in (
        "clearance_sinus_mm",
        "clearance_sinus_effective_mm",
        "collision_sinus",
        "residual_bone_height_mm",
    ):
        assert c_r16.metrics[k] is None


def test_planner_uses_canonical_reviewer_validation(monkeypatch, tmp_path):
    """Planner must enforce ivn.decision.model._validate_reviewer (config/reviewers.json + AI denylist)."""
    # Accepted reviewer from config/reviewers.json
    meta_ok = CatalogMetadata("CAT-1", "v1", approved_by=SYNTH_REVIEWER, source="SYNTHETIC.json")
    meas_ok = MeasurementConfig("M-1", approved_by=SYNTH_REVIEWER, min_wall_mm=1.5, error_budget_mm=1.0)
    graft_ok = GraftScenario(graft_type="gbr", indicated_by=SYNTH_REVIEWER, target_bone=None)
    assert meta_ok.approved_by == SYNTH_REVIEWER
    assert meas_ok.approved_by == SYNTH_REVIEWER
    assert graft_ok.indicated_by == SYNTH_REVIEWER

    # AI denylist strings + unlisted reviewers + empty/None must all be rejected
    bad_actors = (
        "claude-3",
        "gemini-pro",
        "gpt-4",
        "Claude-Opus",
        "ai-agent",
        "subagent",
        "llm",
        "bot",
        "deepseek",
        "SYNTHETIC-REVIEWER-999",
        "Dr. Unlisted",
        "",
        "   ",
        None,
    )
    for bad in bad_actors:
        with pytest.raises(PlannerError):
            CatalogMetadata("CAT-1", "v1", approved_by=bad, source="s")  # type: ignore[arg-type]
        with pytest.raises(PlannerError):
            MeasurementConfig("M-1", approved_by=bad, min_wall_mm=1.5, error_budget_mm=1.0)  # type: ignore[arg-type]
        with pytest.raises(PlannerError):
            GraftScenario(graft_type="gbr", indicated_by=bad, target_bone=None)  # type: ignore[arg-type]

    # Prove dynamic delegation to ivn.decision.model._REVIEWERS_PATH allowlist
    custom_reviewers = tmp_path / "reviewers.json"
    custom_reviewers.write_text(
        json.dumps({"schema_version": "1.0", "reviewers": ["TEMP-CLINICIAN-42"]}, ensure_ascii=False),
        encoding="utf-8",
    )
    monkeypatch.setattr(decision_model, "_REVIEWERS_PATH", custom_reviewers)

    assert CatalogMetadata("CAT-1", "v1", approved_by="TEMP-CLINICIAN-42", source="s").approved_by == "TEMP-CLINICIAN-42"
    assert MeasurementConfig("M-1", approved_by="TEMP-CLINICIAN-42", min_wall_mm=1.5, error_budget_mm=1.0).approved_by == "TEMP-CLINICIAN-42"
    assert GraftScenario(graft_type="gbr", indicated_by="TEMP-CLINICIAN-42", target_bone=None).indicated_by == "TEMP-CLINICIAN-42"
    with pytest.raises(PlannerError):
        CatalogMetadata("CAT-1", "v1", approved_by=SYNTH_REVIEWER, source="s")


# ---------------------------------------------------------------------------
# 4. Architectural Anti-Duplication Guard
# ---------------------------------------------------------------------------


def test_planner_has_no_duplicate_core_measurement_or_ai_actor_definitions():
    """ivn.planner must delegate to ivn.geom / ivn.sinus / ivn.decision.model rather than duplicating them."""
    planner_path = REPO_ROOT / "ivn" / "planner.py"
    source = planner_path.read_text(encoding="utf-8")
    tree = ast.parse(source)

    defined_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined_names.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    defined_names.add(target.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            defined_names.add(node.target.id)

    for forbidden in _FORBIDDEN_DUPLICATE_SYMBOLS:
        assert forbidden not in defined_names, (
            f"ivn/planner.py must not define duplicate helper {forbidden!r}; delegate to ivn.geom / ivn.sinus / ivn.decision.model"
        )
        assert not hasattr(planner_mod, forbidden), (
            f"ivn.planner exposes duplicate symbol {forbidden!r}"
        )


# ---------------------------------------------------------------------------
# 5. A5-04c: Canonical bone_wall_profile Delegation & Removal of Duplicate Helper
# ---------------------------------------------------------------------------


def _ref_bone_wall_metrics(
    eff_bone_lm: LabelMap,
    vol: Volume,
    imp: Implant,
    bl_dir_lps: tuple[float, float, float],
    meas: MeasurementConfig,
    *,
    in_fov: bool,
) -> tuple[float | None, float | None, float | None, float | None, bool | None]:
    """Direct uncached reference call to ``ivn.geom.geometry.bone_wall_profile``."""
    from ivn.geom.geometry import bone_wall_profile

    if not in_fov:
        return None, None, None, None, None
    depths = _sampling_depths(imp.length_mm, meas.depth_sample_step_mm)
    try:
        rows = bone_wall_profile(
            eff_bone_lm,
            vol,
            imp,
            bl_dir_lps,
            depths,
            step_mm=meas.width_step_mm,
            max_half_mm=meas.width_max_half_mm,
        )
    except GeometryError:
        return None, None, None, None, None
    if not rows or any(
        row.get("axis_in_bone") is False
        or row["buccal_wall_mm"] is None
        or row["lingual_wall_mm"] is None
        or row["min_wall_mm"] is None
        for row in rows
    ):
        return None, None, None, None, None
    buccal = min(float(row["buccal_wall_mm"]) for row in rows)
    lingual = min(float(row["lingual_wall_mm"]) for row in rows)
    min_wall = min(float(row["min_wall_mm"]) for row in rows)
    min_wall_eff = round(min_wall - meas.error_budget_mm, 6) + 0.0
    protrusion = any(bool(row["protrusion"]) for row in rows)
    return buccal, lingual, min_wall, min_wall_eff, protrusion


def test_directional_buccolingual_half_widths_removed_from_batch_and_planner():
    """A5-04c: directional_buccolingual_half_widths must be deleted from ivn.geom.batch and unused in planner."""
    import ivn.geom.batch as batch_mod

    assert not hasattr(batch_mod, "directional_buccolingual_half_widths")
    assert "directional_buccolingual_half_widths" not in getattr(batch_mod, "__all__", ())
    assert hasattr(batch_mod, "BatchClearanceEvaluator")
    assert hasattr(batch_mod, "surface_containment_ratio")

    batch_tree = ast.parse((REPO_ROOT / "ivn" / "geom" / "batch.py").read_text(encoding="utf-8"))
    for node in ast.walk(batch_tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            assert node.name != "directional_buccolingual_half_widths"
        elif isinstance(node, ast.Name):
            assert node.id != "directional_buccolingual_half_widths"

    planner_tree = ast.parse((REPO_ROOT / "ivn" / "planner.py").read_text(encoding="utf-8"))
    imported_bone_wall = False
    called_bone_wall = False
    for node in ast.walk(planner_tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                assert alias.name != "directional_buccolingual_half_widths"
                if node.module == "ivn.geom.geometry" and alias.name == "bone_wall_profile":
                    imported_bone_wall = True
        elif isinstance(node, ast.Name):
            assert node.id != "directional_buccolingual_half_widths"
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "bone_wall_profile":
                called_bone_wall = True

    assert imported_bone_wall is True, "ivn/planner.py must import bone_wall_profile from ivn.geom.geometry"
    assert called_bone_wall is True, "ivn/planner.py must call bone_wall_profile directly"


def test_r46_and_r16_wall_metrics_exact_equivalence_to_bone_wall_profile(
    r46_env, r16_no_mucosa, r16_thick_mucosa
):
    """A5-04c: Every R46 and R16 planner candidate matches bone_wall_profile & width_profile with 0 mismatches (±1e-6)."""
    rng = np.random.default_rng(20261215)
    meas = _make_measurement_cfg()

    # --- R46: multiple diameters at same length (incl. Ø5.0 protrusion), baseline + GBR ---
    vol46 = r46_env["vol"]
    bone46 = r46_env["bone_lm"]
    canal46 = r46_env["canal_lm"]
    roots46 = r46_env["roots_lm"]
    prost46 = r46_env["prosthetic"]

    r46_catalog = [
        SimpleNamespace(
            manufacturer="SYNTHETIC_MFG",
            model="SYNTH-Core",
            ref="SYNTH-3.0x10.0-EQ",
            diameter_mm=3.0,
            length_mm=10.0,
            kind="narrow",
        ),
        SimpleNamespace(
            manufacturer="SYNTHETIC_MFG",
            model="SYNTH-Core",
            ref="SYNTH-4.0x10.0-EQ",
            diameter_mm=4.0,
            length_mm=10.0,
            kind="standard",
        ),
        SimpleNamespace(
            manufacturer="SYNTHETIC_MFG",
            model="SYNTH-Core",
            ref="SYNTH-5.0x10.0-PROTRUDE",
            diameter_mm=5.0,
            length_mm=10.0,
            kind="wide",
        ),
    ]
    grid46 = SearchGridConfig(
        apical_offsets_mm=(-1.2, 0.0, round(float(rng.uniform(0.4, 1.4)), 3), 20.0),
        buccolingual_offsets_mm=(0.0, 0.55, -0.65, 5.0),
        mesiodistal_offsets_mm=(round(float(rng.uniform(-2.5, 2.5)), 3),),
        tilt_angles_deg=(0.0, round(float(rng.uniform(8.0, 15.0)), 3)),
        tilt_azimuths_deg=(35.0, 215.0),
        max_candidates=400,
    )
    gbr46 = GraftScenario(
        graft_type="gbr",
        indicated_by=SYNTH_REVIEWER,
        target_bone=r46_env["target_occ_map"],
    )
    cands46 = plan_candidates(
        PlannerInput(
            case_ref="EQUIV-A504C-R46",
            volume=vol46,
            masks=AnatomyMasks(bone=bone46, mandibular_canal=canal46, adjacent_roots=roots46),
            prosthetic=prost46,
            catalog=r46_catalog,
            catalog_meta=_make_catalog_meta(),
            config=PlannerConfig(search_grid=grid46, measurement=meas),
            graft_scenarios=(gbr46,),
        )
    )
    aug46_mask, _ = planned_augmentation(
        r46_env["target_occ"], bone46, vol46, target_affine=vol46.affine.copy()
    )
    gbr46_bone = LabelMap.from_volume(bone46.data | aug46_mask.to_dense(), vol46)

    seen_protrusion = False
    seen_asymmetric = False
    seen_axis_out = False
    checked_r46 = 0
    for cand in cands46:
        eff_bone = gbr46_bone if cand.plan.graft_type == "gbr" else bone46
        imp = _implant_from_plan(cand.plan)
        in_fov = _implant_in_fov(imp, vol46)
        exp_b, exp_l, exp_min, exp_eff, exp_prot = _ref_bone_wall_metrics(
            eff_bone, vol46, imp, prost46.buccolingual_dir_lps, meas, in_fov=in_fov
        )
        exp_w, exp_d = _ref_width_and_deficit(
            eff_bone, vol46, imp, prost46.buccolingual_dir_lps, meas, in_fov=in_fov
        )
        m = cand.metrics
        _assert_none_or_approx(m["buccal_wall_mm"], exp_b, f"{cand.id}.buccal_wall_mm")
        _assert_none_or_approx(m["lingual_wall_mm"], exp_l, f"{cand.id}.lingual_wall_mm")
        _assert_none_or_approx(m["min_bone_wall_mm"], exp_min, f"{cand.id}.min_bone_wall_mm")
        _assert_none_or_approx(
            m["min_bone_wall_effective_mm"], exp_eff, f"{cand.id}.min_bone_wall_effective_mm"
        )
        _assert_none_or_approx(m["min_ridge_width_mm"], exp_w, f"{cand.id}.min_ridge_width_mm")
        _assert_none_or_approx(m["max_width_deficit_mm"], exp_d, f"{cand.id}.max_width_deficit_mm")

        if exp_prot is True:
            assert m["min_bone_wall_mm"] is not None and m["min_bone_wall_mm"] < 0.0
            seen_protrusion = True
        if exp_b is not None and exp_l is not None and abs(exp_b - exp_l) > 0.25:
            seen_asymmetric = True
        if in_fov and exp_b is None:
            seen_axis_out = True
        checked_r46 += 1

    assert checked_r46 == len(cands46) == 288
    assert seen_protrusion is True, "Expected negative wall (protrusion) candidate on R46 Ø5.0"
    assert seen_asymmetric is True, "Expected asymmetric buccal/lingual wall candidate on R46"
    assert seen_axis_out is True, "Expected axis_in_bone=False fail-closed candidate on R46"

    # --- R16 (0 mm and 4 mm mucosa): baseline + sinus_lift_lateral ---
    checked_r16 = 0
    for tag, env, use_air in (
        ("M0", r16_no_mucosa, False),
        ("M4", r16_thick_mucosa, True),
    ):
        vol16 = env["vol"]
        bone16 = env["bone_lm"]
        sinus16 = env["air_lm"] if use_air else env["cavity_lm"]
        mucosa16 = env["mucosa_lm"] if use_air else None
        prost16 = env["prosthetic"]

        grid16 = SearchGridConfig(
            apical_offsets_mm=(-15.0, -1.2, 0.0, 1.5),
            buccolingual_offsets_mm=(0.0, 2.5, 10.5),
            mesiodistal_offsets_mm=(0.0,),
            tilt_angles_deg=(0.0, 11.0),
            tilt_azimuths_deg=(30.0, 210.0),
            max_candidates=250,
        )
        lift16 = GraftScenario(
            graft_type="sinus_lift_lateral",
            indicated_by=SYNTH_REVIEWER,
            target_bone=env["target_lift_lm"],
            planned_sinus_elevation_mm=4.0,
        )
        cands16 = plan_candidates(
            PlannerInput(
                case_ref=f"EQUIV-A504C-R16-{tag}",
                volume=vol16,
                masks=AnatomyMasks(
                    bone=bone16, maxillary_sinus=sinus16, sinus_mucosa=mucosa16
                ),
                prosthetic=prost16,
                catalog=env["catalog"],
                catalog_meta=_make_catalog_meta(),
                config=PlannerConfig(search_grid=grid16, measurement=meas),
                graft_scenarios=(lift16,),
            )
        )
        aug16_mask, _ = planned_augmentation(env["target_lift_lm"], bone16, vol16)
        lifted16 = LabelMap.from_volume(bone16.data | aug16_mask.to_dense(), vol16)

        for cand in cands16:
            eff_bone = lifted16 if cand.plan.graft_type == "sinus_lift_lateral" else bone16
            imp = _implant_from_plan(cand.plan)
            in_fov = _implant_in_fov(imp, vol16)
            exp_b, exp_l, exp_min, exp_eff, _ = _ref_bone_wall_metrics(
                eff_bone, vol16, imp, prost16.buccolingual_dir_lps, meas, in_fov=in_fov
            )
            exp_w, exp_d = _ref_width_and_deficit(
                eff_bone, vol16, imp, prost16.buccolingual_dir_lps, meas, in_fov=in_fov
            )
            m = cand.metrics
            _assert_none_or_approx(m["buccal_wall_mm"], exp_b, f"{cand.id}.buccal_wall_mm")
            _assert_none_or_approx(m["lingual_wall_mm"], exp_l, f"{cand.id}.lingual_wall_mm")
            _assert_none_or_approx(m["min_bone_wall_mm"], exp_min, f"{cand.id}.min_bone_wall_mm")
            _assert_none_or_approx(
                m["min_bone_wall_effective_mm"], exp_eff, f"{cand.id}.min_bone_wall_effective_mm"
            )
            _assert_none_or_approx(m["min_ridge_width_mm"], exp_w, f"{cand.id}.min_ridge_width_mm")
            _assert_none_or_approx(m["max_width_deficit_mm"], exp_d, f"{cand.id}.max_width_deficit_mm")
            checked_r16 += 1

    assert checked_r16 == 288


def test_wall_profile_fail_closed_axis_outside_bone_and_ray_boundary(r46_env):
    """A5-04c: Fail-closed parity when axis_in_bone=False or bone_wall_profile ray hits max_half_mm / FOV boundary."""
    from ivn.geom.geometry import bone_wall_profile

    vol = r46_env["vol"]
    bone_lm = r46_env["bone_lm"]
    canal_lm = r46_env["canal_lm"]
    prosthetic = r46_env["prosthetic"]
    wall_width_keys = (
        "buccal_wall_mm",
        "lingual_wall_mm",
        "min_bone_wall_mm",
        "min_bone_wall_effective_mm",
        "min_ridge_width_mm",
        "max_width_deficit_mm",
    )

    # 1. axis_in_bone=False: (a) laterally outside ridge (bl=5.0), (b) shallow coronal (apical=-1.5).
    meas_std = _make_measurement_cfg()
    for case_suffix, apical_off, bl_off in (("LAT", 0.0, 5.0), ("SHALLOW", -1.5, 0.0)):
        grid = SearchGridConfig(
            apical_offsets_mm=(apical_off,),
            buccolingual_offsets_mm=(bl_off,),
            mesiodistal_offsets_mm=(0.0,),
            tilt_angles_deg=(0.0,),
            tilt_azimuths_deg=(),
            max_candidates=5,
            catalog_subset_refs=("SYNTH-4.0x10.0",),
        )
        cand = plan_candidates(
            PlannerInput(
                case_ref=f"EQUIV-A504C-OUT-{case_suffix}",
                volume=vol,
                masks=AnatomyMasks(bone=bone_lm, mandibular_canal=canal_lm),
                prosthetic=prosthetic,
                catalog=r46_env["catalog"],
                catalog_meta=_make_catalog_meta(),
                config=PlannerConfig(search_grid=grid, measurement=meas_std),
            )
        )[0]
        imp = _implant_from_plan(cand.plan)
        depths = _sampling_depths(imp.length_mm, meas_std.depth_sample_step_mm)
        raw_rows = bone_wall_profile(bone_lm, vol, imp, prosthetic.buccolingual_dir_lps, depths)
        assert any(row["axis_in_bone"] is False for row in raw_rows)
        for key in wall_width_keys:
            assert cand.metrics[key] is None, f"{case_suffix}: expected None for {key}, got {cand.metrics[key]!r}"

    # 2. Ray hits max_half_mm boundary -> GeometryError in bone_wall_profile -> None in planner.
    meas_tight = MeasurementConfig(
        config_version="MEAS-TIGHT-RAY",
        approved_by=SYNTH_REVIEWER,
        min_wall_mm=SYNTH_MIN_WALL_MM,
        error_budget_mm=SYNTH_ERROR_BUDGET_MM,
        width_max_half_mm=1.0,  # R46 ridge half-width is 2.0..3.5 mm > 1.0 mm
    )
    grid_center = SearchGridConfig(
        apical_offsets_mm=(0.0,),
        buccolingual_offsets_mm=(0.0,),
        mesiodistal_offsets_mm=(0.0,),
        tilt_angles_deg=(0.0,),
        tilt_azimuths_deg=(),
        max_candidates=5,
        catalog_subset_refs=("SYNTH-4.0x10.0",),
    )
    cand_tight = plan_candidates(
        PlannerInput(
            case_ref="EQUIV-A504C-RAY-MAXHALF",
            volume=vol,
            masks=AnatomyMasks(bone=bone_lm, mandibular_canal=canal_lm),
            prosthetic=prosthetic,
            catalog=r46_env["catalog"],
            catalog_meta=_make_catalog_meta(),
            config=PlannerConfig(search_grid=grid_center, measurement=meas_tight),
        )
    )[0]
    imp_center = _implant_from_plan(cand_tight.plan)
    depths_center = _sampling_depths(imp_center.length_mm, meas_tight.depth_sample_step_mm)
    with pytest.raises(GeometryError):
        bone_wall_profile(
            bone_lm,
            vol,
            imp_center,
            prosthetic.buccolingual_dir_lps,
            depths_center,
            step_mm=meas_tight.width_step_mm,
            max_half_mm=meas_tight.width_max_half_mm,
        )
    for key in wall_width_keys:
        assert cand_tight.metrics[key] is None, f"max_half boundary: expected None for {key}"
    assert cand_tight.metrics["clearance_canal_mm"] is not None
    assert cand_tight.metrics["platform_offset_mm"] == pytest.approx(0.0, abs=1e-6)

    # 3. Ray hits FOV boundary while still inside bone -> GeometryError in bone_wall_profile -> None in planner.
    shape_small = (50, 40, 40)
    spacing_small = (0.4, 0.4, 0.4)
    aff_small = np.eye(4, dtype=np.float64)
    aff_small[0, 0], aff_small[1, 1], aff_small[2, 2] = spacing_small
    aff_small[:3, 3] = [-8.0, -8.0, -18.0]
    vol_small = Volume(
        data=np.zeros(shape_small, dtype=np.float32),
        affine=aff_small,
        spacing=spacing_small,
        series_uid="SYNTH-FOV-BOUNDARY-RAY",
    )
    xs, ys, zs = P.voxel_world(aff_small, shape_small)
    # Bone extends all the way to +x FOV edge (x >= -4.0) so +bl ray exits FOV inside bone.
    bone_edge_lm = LabelMap((xs >= -4.0) & (np.abs(ys) <= 6.0) & (zs >= -16.0) & (zs <= -2.0), aff_small)
    prost_small = ProstheticTarget(
        site_fdi=46,
        ideal_platform_lps=(0.0, 0.0, -4.0),
        ideal_axis_lps=(0.0, 0.0, -1.0),
        buccolingual_dir_lps=(1.0, 0.0, 0.0),
    )
    cand_fov_edge = plan_candidates(
        PlannerInput(
            case_ref="EQUIV-A504C-RAY-FOV",
            volume=vol_small,
            masks=AnatomyMasks(bone=bone_edge_lm),
            prosthetic=prost_small,
            catalog=r46_env["catalog"],
            catalog_meta=_make_catalog_meta(),
            config=PlannerConfig(
                search_grid=SearchGridConfig(
                    apical_offsets_mm=(0.0,),
                    buccolingual_offsets_mm=(0.0,),
                    mesiodistal_offsets_mm=(0.0,),
                    tilt_angles_deg=(0.0,),
                    tilt_azimuths_deg=(),
                    max_candidates=5,
                    catalog_subset_refs=("SYNTH-4.0x8.5",),
                ),
                measurement=meas_std,
            ),
        )
    )[0]
    imp_edge = _implant_from_plan(cand_fov_edge.plan)
    depths_edge = _sampling_depths(imp_edge.length_mm, meas_std.depth_sample_step_mm)
    with pytest.raises(GeometryError):
        bone_wall_profile(
            bone_edge_lm,
            vol_small,
            imp_edge,
            prost_small.buccolingual_dir_lps,
            depths_edge,
            step_mm=meas_std.width_step_mm,
            max_half_mm=meas_std.width_max_half_mm,
        )
    for key in wall_width_keys:
        assert cand_fov_edge.metrics[key] is None, f"FOV boundary: expected None for {key}"
    assert cand_fov_edge.metrics["bone_containment_ratio"] is not None


# ---------------------------------------------------------------------------
# 6. A7-03c: Single-Source-of-Truth Sinus Protrusion, Graft Units, & Discretization
# ---------------------------------------------------------------------------


def test_a703c_planner_delegates_protrusion_graft_units_and_discretization(r16_thick_mucosa):
    """A7-03c: planner delegates sinus_lift_mm to implant_sinus_protrusion_mm and graft rounding to graft_units."""
    planner_path = REPO_ROOT / "ivn" / "planner.py"
    src = planner_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(planner_path), feature_version=(3, 9))

    imported_from: set[tuple[str | None, str]] = set()
    called_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                imported_from.add((node.module, alias.name))
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                called_names.add(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                called_names.add(node.func.attr)

    assert ("ivn.sinus", "implant_sinus_first_floor_protrusion_upper_bound_mm") in imported_from  # Lead K11b 2026-12-10: một chiều, cận bảo thủ
    assert "implant_sinus_first_floor_protrusion_upper_bound_mm" in called_names  # Lead K11b 2026-12-10: một chiều, cận bảo thủ
    assert ("ivn.cost", "graft_units") in imported_from
    assert "graft_units" in called_names
    assert "ROUND_CEILING" not in src
    assert "GRAFT_UNIT_CM3" not in src
    assert "0.5 * max(spacing)" not in src
    assert "default_disc_unc_mm" not in src

    # Verify exact parity with implant_sinus_protrusion_mm across crestal, subcrestal, tilted & out-of-FOV
    env = r16_thick_mucosa
    vol = env["vol"]
    bone_lm = env["bone_lm"]
    air_lm = env["air_lm"]
    meas = _make_measurement_cfg()
    grid = SearchGridConfig(
        apical_offsets_mm=(-15.0, 0.0, 1.0),
        buccolingual_offsets_mm=(0.0,),
        mesiodistal_offsets_mm=(0.0,),
        tilt_angles_deg=(0.0, 15.0),
        tilt_azimuths_deg=(0.0,),
        max_candidates=50,
    )
    sc = GraftScenario(
        graft_type="sinus_lift_crestal",
        indicated_by=SYNTH_REVIEWER,
        target_bone=None,
        planned_sinus_elevation_mm=None,
    )
    cands = plan_candidates(
        PlannerInput(
            case_ref="EQUIV-A703C-R16",
            volume=vol,
            masks=AnatomyMasks(bone=bone_lm, maxillary_sinus=air_lm),
            prosthetic=ProstheticTarget(16, PS.SITE_LPS, PS.AXIS_LPS, (1.0, 0.0, 0.0)),
            catalog=env["catalog"],
            catalog_meta=_make_catalog_meta(),
            config=PlannerConfig(search_grid=grid, measurement=meas, include_non_graft_baseline=False),
            graft_scenarios=(sc,),
        )
    )
    for cand in cands:
        rbh_res = _ref_rbh(
            bone_lm,
            air_lm,
            vol,
            site_lps=cand.plan.platform_lps,
            axis_lps=cand.plan.axis_lps,
            meas=meas,
        )
        exp_lift = implant_sinus_protrusion_mm(
            rbh_res, cand.plan.platform_lps, cand.plan.axis_lps, cand.plan.length_mm
        )
        got = cand.metrics["sinus_lift_mm"]  # Lead K11b 2026-12-10: một chiều, cận bảo thủ
        # None = bound not certifiable (e.g. cylinder outside FOV): fail closed, allowed
        # oblique axis on a flat crest => fail-closed full length L (K11b F4); else analytic bound
        assert got is None or (
            exp_lift is not None
            and exp_lift - 1e-9 <= got
            and (got <= exp_lift + 2.0 * _K11B_SPN + 1e-6 or got == pytest.approx(cand.plan.length_mm, abs=1e-6))
        ), cand.id
