"""Extra unit, equivalence, fail-closed, cost, and integration tests for ``ivn.decision.adapter``.

100% SYNTHETIC — NOT patient data.
All numeric thresholds and parameters below (``THAM_SO_MO``) are synthetic test values ONLY.
"""
from __future__ import annotations

import ast
import dataclasses
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import ivn.decision.adapter as adapter_mod
from ivn.catalog import load_catalog
from ivn.cost import CostError, load_price_catalog, present_options, price_option
from ivn.decision import (
    Candidate,
    Constraint,
    DecisionConfig,
    ImplantPlan,
    Objective,
    decide,
)
from ivn.decision.adapter import (
    CANONICAL_METRIC_NAMES,
    AdapterError,
    AdapterMeasurementConfig,
    build_candidate,
)
from ivn.geom import phantom as P
from ivn.geom import phantom_sinus as PS
from ivn.geom.dicom_io import Volume, load_series
from ivn.geom.geometry import (
    CroppedOccupancy,
    planned_augmentation,
    rasterize_occupancy,
)
from ivn.geom.grid import LabelMap
from ivn.planner import (
    AnatomyMasks,
    CatalogMetadata,
    CostInputs,
    GraftScenario,
    MeasurementConfig,
    OccupancyMap,
    PlannerConfig,
    PlannerInput,
    ProstheticTarget,
    SearchGridConfig,
    plan_candidates,
)
from ivn.review import Artifact, ReviewGraph
from ivn.sinus import residual_bone_height

REPO_ROOT = Path(__file__).resolve().parent.parent
SYNTHETIC_CATALOG_PATH = REPO_ROOT / "config" / "catalogs" / "SYNTHETIC.json"

# THAM_SO_MO: synthetic test parameters ONLY (NOT clinical thresholds).
THAM_SO_MO_REVIEWER = "SYNTHETIC-REVIEWER-1"
THAM_SO_MO_ERROR_BUDGET_MM = 1.0
THAM_SO_MO_MIN_WALL_MM = 1.5
THAM_SO_MO_BL_DIR_LPS = (1.0, 0.0, 0.0)
THAM_SO_MO_TODAY_ISO = "2026-12-05"
EQUIV_TOL = 1e-6

SYNTH_PRICE_CATALOG = {
    "version": "SYNTH-ADAPTER-EXTRA-2026-12",
    "currency": "VND",
    "valid_from": "2026-12-01",
    "valid_to": "2026-12-31",
    "items": {
        "fixture_std": 12_000_000,
        "fixture_short": 14_000_000,
        "abutment": 3_000_000,
        "crown_zirconia": 5_000_000,
        "bone_graft_per_0_5cc": 2_500_000,
        "membrane": 3_500_000,
        "sinus_lift_closed": 6_000_000,
        "sinus_lift_open": 10_000_000,
    },
}


def _planner_sampling_depths(length_mm: float, step_mm: float = 1.0) -> tuple[float, ...]:
    n_depth = int(math.floor(length_mm / step_mm))
    depths = [i * step_mm for i in range(n_depth + 1) if i * step_mm < length_mm - 1e-9]
    depths.append(float(length_mm))
    return tuple(depths)


def _assert_metric_parity(actual: object, expected: object, label: str) -> None:
    assert not isinstance(actual, np.generic), f"{label} leaked numpy scalar {type(actual)}"
    if expected is None:
        assert actual is None, f"{label}: expected None, got {actual!r}"
    elif isinstance(expected, bool):
        assert type(actual) is bool and actual is expected, f"{label}: {actual!r} != {expected!r}"
    elif isinstance(expected, int):
        assert type(actual) is int and actual == expected, f"{label}: {actual!r} != {expected!r}"
    else:
        assert isinstance(actual, float) and math.isfinite(actual), f"{label}: expected finite float, got {actual!r}"
        assert actual == pytest.approx(expected, abs=EQUIV_TOL), f"{label}: adapter={actual!r} != planner={expected!r}"


@pytest.fixture(scope="module")
def r46_env(tmp_path_factory):
    d = tmp_path_factory.mktemp("adapter_extra_r46")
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
    target_occ = occ.union_with(bone_lm)
    target_dense = np.maximum(bone_arr.astype(np.float32), occ.to_dense())
    target_occ_map = OccupancyMap(target_dense, vol.affine.copy())
    roi_half_lm = LabelMap.from_volume(y >= 0.0, vol)
    catalog = load_catalog(SYNTHETIC_CATALOG_PATH)
    return {
        "vol": vol,
        "bone_lm": bone_lm,
        "canal_lm": canal_lm,
        "roots_lm": roots_lm,
        "occ": occ,
        "target_occ": target_occ,
        "target_occ_map": target_occ_map,
        "roi_half_lm": roi_half_lm,
        "catalog": catalog,
    }


@pytest.fixture(scope="module")
def r16_env(tmp_path_factory):
    d = tmp_path_factory.mktemp("adapter_extra_r16")
    meta = PS.write_sinus_phantom(d, mucosa_thickness_mm=4.0, noise_sd=0.0, seed=1)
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
            ref="SYNTH-4.0x4.0-SHORT",
            diameter_mm=4.0,
            length_mm=4.0,
            kind="short",
        ),
        SimpleNamespace(
            manufacturer="SYNTHETIC_MFG",
            model="SYNTH-Max",
            ref="SYNTH-4.0x8.0-STD",
            diameter_mm=4.0,
            length_mm=8.0,
            kind="standard",
        ),
    ]
    return {
        "vol": vol,
        "meta": meta,
        "bone_lm": bone_lm,
        "air_lm": air_lm,
        "mucosa_lm": mucosa_lm,
        "cavity_lm": cavity_lm,
        "target_lift_lm": target_lift_lm,
        "catalog": r16_catalog,
    }


# ---------------------------------------------------------------------------
# 1. Exact Planner <-> Adapter Metric Equivalence on R46 and R16
# ---------------------------------------------------------------------------


def test_r46_planner_adapter_exact_metric_equivalence(r46_env) -> None:
    """Adapter metrics match ivn.planner verbatim across vertical, tilted, colliding, off-bone, out-of-FOV & GBR."""
    vol = r46_env["vol"]
    prosthetic = ProstheticTarget(
        site_fdi=46,
        ideal_platform_lps=(0.0, 0.0, P.CREST_Z),
        ideal_axis_lps=(0.0, 0.0, -1.0),
        buccolingual_dir_lps=THAM_SO_MO_BL_DIR_LPS,
    )
    meas = MeasurementConfig(
        config_version="MEAS-EXTRA-R46",
        approved_by=THAM_SO_MO_REVIEWER,
        min_wall_mm=THAM_SO_MO_MIN_WALL_MM,
        error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
    )
    grid = SearchGridConfig(
        apical_offsets_mm=(-1.0, 0.0, 7.0, 20.0),  # shallow, crestal, canal collision, out-of-FOV
        buccolingual_offsets_mm=(0.0, 0.6, 5.0),   # centered, asymmetric, off-bone
        mesiodistal_offsets_mm=(-2.0, 0.0),
        tilt_angles_deg=(0.0, 12.0),
        tilt_azimuths_deg=(35.0,),
        max_candidates=200,
        catalog_subset_refs=("SYNTH-4.0x10.0",),
    )
    planner_cost = CostInputs(
        price_catalog=SYNTH_PRICE_CATALOG,
        today_iso=THAM_SO_MO_TODAY_ISO,
        base_items=("abutment", "crown_zirconia"),
        graft_items_by_type={"gbr": ("membrane",)},
        implant_item_key_by_ref={"SYNTH-4.0x10.0": "fixture_std"},
    )
    gbr_scenario = GraftScenario(
        graft_type="gbr",
        indicated_by=THAM_SO_MO_REVIEWER,
        target_bone=r46_env["target_occ_map"],
        roi=r46_env["roi_half_lm"],
    )
    planner_in = PlannerInput(
        case_ref="ADAPTER-EQUIV-R46",
        volume=vol,
        masks=AnatomyMasks(
            bone=r46_env["bone_lm"],
            mandibular_canal=r46_env["canal_lm"],
            adjacent_roots=r46_env["roots_lm"],
        ),
        prosthetic=prosthetic,
        catalog=r46_env["catalog"],
        catalog_meta=CatalogMetadata(
            catalog_id="SYNTH-CAT",
            version="2026.1",
            approved_by=THAM_SO_MO_REVIEWER,
            source="config/catalogs/SYNTHETIC.json",
        ),
        config=PlannerConfig(search_grid=grid, measurement=meas, cost_inputs=planner_cost),
        graft_scenarios=(gbr_scenario,),
    )
    planner_cands = plan_candidates(planner_in)
    assert len(planner_cands) == 96

    adapter_cost = {
        "price_catalog": SYNTH_PRICE_CATALOG,
        "today_iso": THAM_SO_MO_TODAY_ISO,
        "base_items": ("abutment", "crown_zirconia"),
        "items_by_catalog_ref": {"SYNTH-4.0x10.0": ("fixture_std",)},
        "graft_items_by_type": {"gbr": ("membrane",)},
    }
    shared_metrics = (
        "clearance_canal_mm",
        "clearance_canal_effective_mm",
        "collision_canal",
        "clearance_root_mm",
        "clearance_root_effective_mm",
        "collision_root",
        "min_ridge_width_mm",
        "max_width_deficit_mm",
        "planned_graft_volume_mm3",
        "sinus_lift_mm",
        "prosthetic_angle_deg",
        "platform_offset_mm",
        "intervention_level",
        "estimated_cost_vnd",
        "cost_has_uncertain_components",
        "in_catalog",
        "discretization_uncertainty_mm",
    )

    for pc in planner_cands:
        cfg = AdapterMeasurementConfig(
            error_budget_mm=meas.error_budget_mm,
            min_wall_mm=meas.min_wall_mm,
            bl_dir_lps=prosthetic.buccolingual_dir_lps,
            depths_mm=_planner_sampling_depths(pc.plan.length_mm, meas.depth_sample_step_mm),
        )
        masks_arg: dict[str, object] = {
            "bone": r46_env["bone_lm"],
            "mandibular_canal": r46_env["canal_lm"],
            "adjacent_roots": r46_env["roots_lm"],
        }
        if pc.plan.graft_type == "gbr":
            masks_arg["target_bone"] = r46_env["target_occ"]
            masks_arg["graft_roi"] = r46_env["roi_half_lm"]

        ac = build_candidate(
            pc.id,
            pc.plan,
            vol,
            masks_arg,
            metric_names=shared_metrics,
            config=cfg,
            cost_inputs=adapter_cost,
            ideal_axis_lps=prosthetic.ideal_axis_lps,
            ideal_entry_lps=prosthetic.ideal_platform_lps,
            site_fdi=46,
        )
        for key in shared_metrics:
            # On GBR scenarios, planner evaluates width_profile on effective (augmented) bone
            # while adapter evaluates native bone per DE-03 contract; all other metrics match verbatim.
            if pc.plan.graft_type == "gbr" and key in ("min_ridge_width_mm", "max_width_deficit_mm"):
                continue
            _assert_metric_parity(ac.metrics[key], pc.metrics[key], f"{pc.id}.{key}")
        _assert_metric_parity(ac.plan.graft_volume_mm3, pc.plan.graft_volume_mm3, f"{pc.id}.plan.graft_volume_mm3")


def test_r16_planner_adapter_exact_metric_equivalence_and_subcrestal_lift(r16_env) -> None:
    """Adapter metrics match ivn.planner verbatim on R16 thick-mucosa sinus phantom."""
    vol = r16_env["vol"]
    prosthetic = ProstheticTarget(
        site_fdi=16,
        ideal_platform_lps=PS.SITE_LPS,
        ideal_axis_lps=PS.AXIS_LPS,
        buccolingual_dir_lps=THAM_SO_MO_BL_DIR_LPS,
    )
    meas = MeasurementConfig(
        config_version="MEAS-EXTRA-R16",
        approved_by=THAM_SO_MO_REVIEWER,
        min_wall_mm=THAM_SO_MO_MIN_WALL_MM,
        error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
    )
    grid = SearchGridConfig(
        apical_offsets_mm=(-14.0, 0.0, 1.0, 6.0),  # out-of-FOV, crestal, subcrestal, deep sinus hit
        buccolingual_offsets_mm=(0.0, 4.0),
        mesiodistal_offsets_mm=(0.0,),
        tilt_angles_deg=(0.0, 10.0),
        tilt_azimuths_deg=(0.0,),
        max_candidates=200,
    )
    planner_cost = CostInputs(
        price_catalog=SYNTH_PRICE_CATALOG,
        today_iso=THAM_SO_MO_TODAY_ISO,
        base_items=("abutment", "crown_zirconia"),
        graft_items_by_type={"sinus_lift_lateral": ("sinus_lift_open",)},
        implant_item_key_by_ref={
            "SYNTH-4.0x4.0-SHORT": "fixture_short",
            "SYNTH-4.0x8.0-STD": "fixture_std",
        },
    )
    lift_scenario = GraftScenario(
        graft_type="sinus_lift_lateral",
        indicated_by=THAM_SO_MO_REVIEWER,
        target_bone=r16_env["target_lift_lm"],
    )
    planner_in = PlannerInput(
        case_ref="ADAPTER-EQUIV-R16",
        volume=vol,
        masks=AnatomyMasks(
            bone=r16_env["bone_lm"],
            maxillary_sinus=r16_env["air_lm"],
            sinus_mucosa=r16_env["mucosa_lm"],
        ),
        prosthetic=prosthetic,
        catalog=r16_env["catalog"],
        catalog_meta=CatalogMetadata(
            catalog_id="SYNTH-R16",
            version="2026.1",
            approved_by=THAM_SO_MO_REVIEWER,
            source="synthetic-r16",
        ),
        config=PlannerConfig(search_grid=grid, measurement=meas, cost_inputs=planner_cost),
        graft_scenarios=(lift_scenario,),
    )
    planner_cands = plan_candidates(planner_in)
    assert len(planner_cands) == 64

    adapter_cost = {
        "price_catalog": SYNTH_PRICE_CATALOG,
        "today_iso": THAM_SO_MO_TODAY_ISO,
        "base_items": ("abutment", "crown_zirconia"),
        "items_by_catalog_ref": {
            "SYNTH-4.0x4.0-SHORT": ("fixture_short",),
            "SYNTH-4.0x8.0-STD": ("fixture_std",),
        },
        "graft_items_by_type": {"sinus_lift_lateral": ("sinus_lift_open",)},
    }
    r16_metrics = (
        "clearance_sinus_mm",
        "clearance_sinus_effective_mm",
        "collision_sinus",
        "residual_bone_height_mm",
        "residual_bone_height_effective_mm",
        "min_ridge_width_mm",
        "max_width_deficit_mm",
        "planned_graft_volume_mm3",
        "sinus_lift_mm",
        "prosthetic_angle_deg",
        "platform_offset_mm",
        "intervention_level",
        "estimated_cost_vnd",
        "cost_has_uncertain_components",
        "in_catalog",
        "discretization_uncertainty_mm",
    )

    for pc in planner_cands:
        cfg = AdapterMeasurementConfig(
            error_budget_mm=meas.error_budget_mm,
            min_wall_mm=meas.min_wall_mm,
            bl_dir_lps=prosthetic.buccolingual_dir_lps,
            depths_mm=_planner_sampling_depths(pc.plan.length_mm, meas.depth_sample_step_mm),
        )
        masks_arg: dict[str, object] = {
            "bone": r16_env["bone_lm"],
            "maxillary_sinus": r16_env["air_lm"],
        }
        if pc.plan.graft_type == "sinus_lift_lateral":
            masks_arg["target_bone"] = r16_env["target_lift_lm"]

        ac = build_candidate(
            pc.id,
            pc.plan,
            vol,
            masks_arg,
            metric_names=r16_metrics,
            config=cfg,
            cost_inputs=adapter_cost,
            ideal_axis_lps=prosthetic.ideal_axis_lps,
            ideal_entry_lps=prosthetic.ideal_platform_lps,
            site_fdi=16,
        )
        for key in (
            "clearance_sinus_mm",
            "clearance_sinus_effective_mm",
            "collision_sinus",
            "residual_bone_height_mm",
            "planned_graft_volume_mm3",
            "prosthetic_angle_deg",
            "platform_offset_mm",
            "intervention_level",
            "estimated_cost_vnd",
            "cost_has_uncertain_components",
            "in_catalog",
            "discretization_uncertainty_mm",
        ):
            _assert_metric_parity(ac.metrics[key], pc.metrics[key], f"{pc.id}.{key}")

        if pc.plan.graft_type == "none":
            _assert_metric_parity(ac.metrics["min_ridge_width_mm"], pc.metrics["min_ridge_width_mm"], f"{pc.id}.w")
            _assert_metric_parity(ac.metrics["max_width_deficit_mm"], pc.metrics["max_width_deficit_mm"], f"{pc.id}.d")
            assert ac.metrics["sinus_lift_mm"] == 0.0

        # Verify residual_bone_height_effective_mm == rbh - error_budget_mm
        rbh = ac.metrics["residual_bone_height_mm"]
        rbh_eff = ac.metrics["residual_bone_height_effective_mm"]
        if rbh is None:
            assert rbh_eff is None
        else:
            assert rbh_eff == pytest.approx(rbh - meas.error_budget_mm, abs=EQUIV_TOL)

        # Verify sinus_lift_mm equals exact floor-referenced projection from ivn.sinus
        if pc.plan.graft_type == "sinus_lift_lateral" and rbh is not None:
            gt_rbh = residual_bone_height(
                r16_env["bone_lm"],
                r16_env["air_lm"],
                vol,
                site_lps=pc.plan.platform_lps,
                axis_lps=pc.plan.axis_lps,
                error_budget_mm=meas.error_budget_mm,
            )
            t_floor = float(
                np.dot(np.subtract(gt_rbh.sinus_floor_point_lps, pc.plan.platform_lps), pc.plan.axis_lps)
            )
            assert ac.metrics["sinus_lift_mm"] == pytest.approx(max(0.0, pc.plan.length_mm - t_floor), abs=EQUIV_TOL)


# ---------------------------------------------------------------------------
# 2. Fail-Closed Missing / Corrupt / Structural Invalid Inputs
# ---------------------------------------------------------------------------


def test_fail_closed_structural_errors_and_corrupt_volumes(r46_env) -> None:
    """Every structural input defect raises AdapterError fail-closed."""
    vol = r46_env["vol"]
    plan = ImplantPlan(
        "standard", 4.0, 10.0, (0.0, 0.0, -21.0), (0.0, 0.0, -1.0), "none", None, catalog_ref="SYNTH-4.0x10.0"
    )
    masks = {"bone": r46_env["bone_lm"], "mandibular_canal": r46_env["canal_lm"]}
    cfg = AdapterMeasurementConfig(
        error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
        min_wall_mm=THAM_SO_MO_MIN_WALL_MM,
        bl_dir_lps=THAM_SO_MO_BL_DIR_LPS,
        depths_mm=(0.0, 5.0, 10.0),
    )

    # Whitespace / non-str candidate_id
    for bad_id in ("   ", None, 123):
        with pytest.raises(AdapterError):
            build_candidate(bad_id, plan, vol, masks, metric_names=("in_catalog",), config=cfg)  # type: ignore[arg-type]

    # Invalid plan / volume / masks / config types
    with pytest.raises(AdapterError):
        build_candidate("C1", {"not": "plan"}, vol, masks, metric_names=("in_catalog",), config=cfg)  # type: ignore[arg-type]
    with pytest.raises(AdapterError):
        build_candidate("C1", plan, "not-volume", masks, metric_names=("in_catalog",), config=cfg)  # type: ignore[arg-type]
    with pytest.raises(AdapterError):
        build_candidate("C1", plan, vol, ["not-a-dict"], metric_names=("in_catalog",), config=cfg)  # type: ignore[arg-type]
    with pytest.raises(AdapterError):
        build_candidate("C1", plan, vol, masks, metric_names=("in_catalog",), config="not-cfg")  # type: ignore[arg-type]

    # Bare string metric_names
    with pytest.raises(AdapterError):
        build_candidate("C1", plan, vol, masks, metric_names="in_catalog", config=cfg)  # type: ignore[arg-type]

    # Corrupted volume spacing or non-LPS frame
    bad_spacing_vol = Volume(
        data=vol.data,
        affine=vol.affine.copy(),
        spacing=(1.0, 1.0, 1.0),
        series_uid=vol.series_uid,
        provenance=dict(vol.provenance),
    )
    with pytest.raises(AdapterError):
        build_candidate("C1", plan, bad_spacing_vol, masks, metric_names=("in_catalog",), config=cfg)

    ras_vol = Volume(
        data=vol.data,
        affine=vol.affine.copy(),
        spacing=vol.spacing,
        series_uid=vol.series_uid,
        provenance={"frame": "RAS"},
    )
    with pytest.raises(AdapterError):
        build_candidate("C1", plan, ras_vol, masks, metric_names=("in_catalog",), config=cfg)

    # Bool / NaN / Inf / collinear config fields
    bad_configs = [
        AdapterMeasurementConfig(True, 1.5, (1.0, 0.0, 0.0), (0.0, 5.0)),  # type: ignore[arg-type]
        AdapterMeasurementConfig(float("nan"), 1.5, (1.0, 0.0, 0.0), (0.0, 5.0)),
        AdapterMeasurementConfig(1.0, True, (1.0, 0.0, 0.0), (0.0, 5.0)),  # type: ignore[arg-type]
        AdapterMeasurementConfig(1.0, float("inf"), (1.0, 0.0, 0.0), (0.0, 5.0)),
        AdapterMeasurementConfig(1.0, 1.5, (0.0, 0.0, 1.0), (0.0, 5.0)),  # parallel to axis (0,0,-1)
        AdapterMeasurementConfig(1.0, 1.5, (1.0, float("nan"), 0.0), (0.0, 5.0)),
        AdapterMeasurementConfig(1.0, 1.5, (1.0, 0.0), (0.0, 5.0)),  # type: ignore[arg-type]
        AdapterMeasurementConfig(1.0, 1.5, (1.0, 0.0, 0.0), (-1.0, 5.0)),
        AdapterMeasurementConfig(1.0, 1.5, (1.0, 0.0, 0.0), (0.0, float("nan"))),
        AdapterMeasurementConfig(1.0, 1.5, (1.0, 0.0, 0.0), (True,)),  # type: ignore[arg-type]
    ]
    for idx, bcfg in enumerate(bad_configs):
        with pytest.raises(AdapterError, match="."):
            build_candidate(f"BAD-CFG-{idx}", plan, vol, masks, metric_names=("in_catalog",), config=bcfg)

    # Invalid ideal_axis_lps / ideal_entry_lps
    with pytest.raises(AdapterError):
        build_candidate("C1", plan, vol, masks, metric_names=("prosthetic_angle_deg",), config=cfg, ideal_axis_lps=(0.0, 0.0, 0.0))
    with pytest.raises(AdapterError):
        build_candidate("C1", plan, vol, masks, metric_names=("prosthetic_angle_deg",), config=cfg, ideal_axis_lps=(0.0, float("nan"), -1.0))
    with pytest.raises(AdapterError):
        build_candidate("C1", plan, vol, masks, metric_names=("platform_offset_mm",), config=cfg, ideal_entry_lps=(0.0, float("inf"), -21.0))

    # Invalid site_fdi & mandibular + sinus_lift_lateral
    for bad_fdi in (19, 29, 39, 49, False, 46.0, "46"):
        with pytest.raises(AdapterError):
            build_candidate("C1", plan, vol, masks, metric_names=("in_catalog",), config=cfg, site_fdi=bad_fdi)  # type: ignore[arg-type]

    mand_lat = dataclasses.replace(plan, graft_type="sinus_lift_lateral")
    with pytest.raises(AdapterError):
        build_candidate("C1", mand_lat, vol, masks, metric_names=("in_catalog",), config=cfg, site_fdi=36)

    # Malformed cost_inputs structure
    with pytest.raises(AdapterError):
        build_candidate("C1", plan, vol, masks, metric_names=("estimated_cost_vnd",), config=cfg, cost_inputs="bad")  # type: ignore[arg-type]
    with pytest.raises(AdapterError):
        build_candidate(
            "C1",
            plan,
            vol,
            masks,
            metric_names=("estimated_cost_vnd",),
            config=cfg,
            cost_inputs={"price_catalog": SYNTH_PRICE_CATALOG, "today_iso": THAM_SO_MO_TODAY_ISO, "base_items": "abutment"},
        )
    with pytest.raises(AdapterError):
        build_candidate(
            "C1",
            plan,
            vol,
            masks,
            metric_names=("estimated_cost_vnd",),
            config=cfg,
            cost_inputs={"price_catalog": SYNTH_PRICE_CATALOG, "today_iso": THAM_SO_MO_TODAY_ISO, "items_by_catalog_ref": ["bad"]},
        )


def test_fail_closed_none_on_missing_bone_empty_target_corrupt_roi_partial_oof_and_unknown_graft(r46_env, r16_env) -> None:
    """Missing/empty/corrupt masks and partial OOF yield None (never 0.0 or safe)."""
    vol = r46_env["vol"]
    cfg = AdapterMeasurementConfig(
        error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
        min_wall_mm=THAM_SO_MO_MIN_WALL_MM,
        bl_dir_lps=THAM_SO_MO_BL_DIR_LPS,
        depths_mm=(0.0, 2.0, 4.0, 6.0, 8.0, 10.0),
    )
    plan_gbr = ImplantPlan(
        "standard", 4.0, 10.0, (0.0, 0.0, -21.0), (0.0, 0.0, -1.0), "gbr", None, catalog_ref="SYNTH-4.0x10.0"
    )
    cost_in = {
        "price_catalog": SYNTH_PRICE_CATALOG,
        "today_iso": THAM_SO_MO_TODAY_ISO,
        "base_items": ("fixture_std", "abutment"),
        "graft_items_by_type": {"gbr": ("membrane",)},
    }

    # Missing bone mask -> bone-dependent metrics all None
    c_no_bone = build_candidate(
        "NO-BONE",
        plan_gbr,
        vol,
        {"mandibular_canal": r46_env["canal_lm"], "target_bone": r46_env["target_occ"]},
        metric_names=(
            "min_ridge_width_mm",
            "max_width_deficit_mm",
            "planned_graft_volume_mm3",
            "estimated_cost_vnd",
            "cost_has_uncertain_components",
            "clearance_canal_mm",
        ),
        config=cfg,
        cost_inputs=cost_in,
    )
    assert c_no_bone.metrics["min_ridge_width_mm"] is None
    assert c_no_bone.metrics["max_width_deficit_mm"] is None
    assert c_no_bone.metrics["planned_graft_volume_mm3"] is None
    assert c_no_bone.metrics["estimated_cost_vnd"] is None
    assert c_no_bone.metrics["cost_has_uncertain_components"] is None
    assert c_no_bone.plan.graft_volume_mm3 is None
    assert c_no_bone.metrics["clearance_canal_mm"] is not None  # canal itself is valid

    # Empty target_bone (LabelMap all False and empty CroppedOccupancy) -> None
    empty_target_lm = LabelMap.from_volume(np.zeros_like(r46_env["bone_lm"].data), vol)
    empty_occ = CroppedOccupancy(
        data=np.zeros((2, 2, 2), dtype=np.float32),
        offset_kji=(0, 0, 0),
        full_shape=vol.data.shape,
        affine=vol.affine,
    )
    for tag, bad_tgt in (("EMPTY-TGT-LM", empty_target_lm), ("EMPTY-TGT-OCC", empty_occ)):
        c = build_candidate(
            tag,
            plan_gbr,
            vol,
            {"bone": r46_env["bone_lm"], "target_bone": bad_tgt},
            metric_names=("planned_graft_volume_mm3", "estimated_cost_vnd", "cost_has_uncertain_components"),
            config=cfg,
            cost_inputs=cost_in,
        )
        assert c.metrics["planned_graft_volume_mm3"] is None
        assert c.metrics["estimated_cost_vnd"] is None
        assert c.metrics["cost_has_uncertain_components"] is None
        assert c.plan.graft_volume_mm3 is None

    # Corrupted graft_roi (bare ndarray & shifted affine) -> fail-closed None (never silently unclipped!)
    shifted_aff = vol.affine.copy()
    shifted_aff[1, 3] += 0.5 * vol.spacing[1]
    shifted_roi = LabelMap(r46_env["roi_half_lm"].data, shifted_aff)
    for tag, bad_roi in (("BARE-ROI", r46_env["roi_half_lm"].data), ("SHIFT-ROI", shifted_roi)):
        c = build_candidate(
            tag,
            plan_gbr,
            vol,
            {"bone": r46_env["bone_lm"], "target_bone": r46_env["target_occ"], "graft_roi": bad_roi},
            metric_names=("planned_graft_volume_mm3",),
            config=cfg,
        )
        assert c.metrics["planned_graft_volume_mm3"] is None
        assert c.plan.graft_volume_mm3 is None

    # Valid graft_roi matches direct planned_augmentation(..., roi=roi_half_lm)
    _, gt_roi_aug = planned_augmentation(r46_env["target_occ"], r46_env["bone_lm"], vol, roi=r46_env["roi_half_lm"])
    c_valid_roi = build_candidate(
        "VALID-ROI",
        plan_gbr,
        vol,
        {"bone": r46_env["bone_lm"], "target_bone": r46_env["target_occ"], "graft_roi": r46_env["roi_half_lm"]},
        metric_names=("planned_graft_volume_mm3",),
        config=cfg,
    )
    assert c_valid_roi.metrics["planned_graft_volume_mm3"] == pytest.approx(gt_roi_aug["planned_volume_mm3"], abs=EQUIV_TOL)

    # Partial out-of-FOV: platform inside bone (z=-40), depths only [0.0, 1.0], but L=10 apex at z=-50 (out of FOV z_min=-45!)
    partial_oof_plan = ImplantPlan(
        "standard", 4.0, 10.0, (0.0, 0.0, -40.0), (0.0, 0.0, -1.0), "none", None, catalog_ref="SYNTH-4.0x10.0"
    )
    shallow_cfg = AdapterMeasurementConfig(
        error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
        min_wall_mm=THAM_SO_MO_MIN_WALL_MM,
        bl_dir_lps=THAM_SO_MO_BL_DIR_LPS,
        depths_mm=(0.0, 1.0),
    )
    c_poof = build_candidate(
        "PARTIAL-OOF",
        partial_oof_plan,
        vol,
        {"bone": r46_env["bone_lm"], "mandibular_canal": r46_env["canal_lm"]},
        metric_names=("clearance_canal_mm", "min_ridge_width_mm", "max_width_deficit_mm"),
        config=shallow_cfg,
    )
    assert c_poof.metrics["clearance_canal_mm"] is None
    assert c_poof.metrics["min_ridge_width_mm"] is None
    assert c_poof.metrics["max_width_deficit_mm"] is None

    # Unrecognized graft_type -> intervention_level and sinus_lift_mm are None
    weird_plan = ImplantPlan(
        "standard", 4.0, 10.0, (0.0, 0.0, -21.0), (0.0, 0.0, -1.0), "experimental_graft", None, catalog_ref="SYNTH-4.0x10.0"
    )
    c_weird = build_candidate(
        "WEIRD-GRAFT",
        weird_plan,
        vol,
        {"bone": r46_env["bone_lm"]},
        metric_names=("intervention_level", "sinus_lift_mm"),
        config=cfg,
    )
    assert c_weird.metrics["intervention_level"] is None
    assert c_weird.metrics["sinus_lift_mm"] is None

    # R16 missing bone mask -> RBH and sinus_lift_mm both None
    plan_r16_lift = ImplantPlan(
        "standard", 4.0, 8.0, PS.SITE_LPS, PS.AXIS_LPS, "sinus_lift_crestal", None, catalog_ref="SYNTH-4.0x8.0-STD"
    )
    c_r16_nb = build_candidate(
        "R16-NO-BONE",
        plan_r16_lift,
        r16_env["vol"],
        {"maxillary_sinus": r16_env["air_lm"]},
        metric_names=("residual_bone_height_mm", "residual_bone_height_effective_mm", "sinus_lift_mm"),
        config=AdapterMeasurementConfig(1.0, 1.5, (1.0, 0.0, 0.0), (0.0, 4.0)),
        site_fdi=16,
    )
    assert c_r16_nb.metrics["residual_bone_height_mm"] is None
    assert c_r16_nb.metrics["residual_bone_height_effective_mm"] is None
    assert c_r16_nb.metrics["sinus_lift_mm"] is None


# ---------------------------------------------------------------------------
# 3. Cost Estimation, 0.5 cc Rounding, & ReviewGraph Non-Approval Invariant
# ---------------------------------------------------------------------------


def test_cost_estimation_rounding_catalog_validation_and_non_approval_invariant(r46_env) -> None:
    """Verify 0.5 cc Decimal(ROUND_CEILING) math, catalog validation, and strict non-approval invariant."""
    vol = r46_env["vol"]
    cfg = AdapterMeasurementConfig(
        error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
        min_wall_mm=THAM_SO_MO_MIN_WALL_MM,
        bl_dir_lps=THAM_SO_MO_BL_DIR_LPS,
        depths_mm=(0.0, 5.0, 10.0),
    )
    plan_gbr = ImplantPlan(
        "standard", 4.0, 10.0, (0.0, 0.0, -21.0), (0.0, 0.0, -1.0), "gbr", None, catalog_ref="SYNTH-4.0x10.0"
    )

    # 3a. Pre-validated catalog with 'checked_on' works with today_iso=None
    validated_cat = load_price_catalog(SYNTH_PRICE_CATALOG, THAM_SO_MO_TODAY_ISO)
    cost_prevalidated = {
        "price_catalog": validated_cat,
        "today_iso": None,
        "base_items": ("abutment", "crown_zirconia"),
        "items_by_catalog_ref": {"SYNTH-4.0x10.0": ("fixture_std",)},
        "graft_items_by_type": {"gbr": ("membrane",)},
    }
    c_gbr_1u = build_candidate(
        "COST-GBR-1U",
        plan_gbr,
        vol,
        {"bone": r46_env["bone_lm"], "target_bone": r46_env["target_occ"]},
        metric_names=("planned_graft_volume_mm3", "estimated_cost_vnd", "cost_has_uncertain_components"),
        config=cfg,
        cost_inputs=cost_prevalidated,
    )
    # 12M + 3M + 5M + 3.5M + ceil(0.0738/0.5)*2.5M = 26,000,000 VND
    assert c_gbr_1u.metrics["estimated_cost_vnd"] == 26_000_000
    assert c_gbr_1u.metrics["cost_has_uncertain_components"] is True

    # 3b. > 0.5 cc graft (> 500 mm^3) charges 2 units (5,000,000 VND) via Decimal(ROUND_CEILING)
    x, y, z = P.voxel_world(vol.affine, vol.data.shape)
    big_graft = (np.abs(x) <= 7.0) & (np.abs(y) <= 7.0) & (z >= -27.0) & (z <= -21.0)
    big_target_lm = LabelMap.from_volume(r46_env["bone_lm"].data | big_graft, vol)
    _, big_aug = planned_augmentation(big_target_lm, r46_env["bone_lm"], vol)
    assert 500.0 < big_aug["planned_volume_mm3"] < 1000.0
    c_gbr_2u = build_candidate(
        "COST-GBR-2U",
        plan_gbr,
        vol,
        {"bone": r46_env["bone_lm"], "target_bone": big_target_lm},
        metric_names=("planned_graft_volume_mm3", "estimated_cost_vnd", "cost_has_uncertain_components"),
        config=cfg,
        cost_inputs=cost_prevalidated,
    )
    # 12M + 3M + 5M + 3.5M + 2*2.5M = 28,500,000 VND
    assert c_gbr_2u.metrics["estimated_cost_vnd"] == 28_500_000
    assert c_gbr_2u.metrics["cost_has_uncertain_components"] is True

    # 3c. Zero added augmentation volume (target_bone == bone) -> 0 graft units, uncertain=False
    c_gbr_0u = build_candidate(
        "COST-GBR-0U",
        plan_gbr,
        vol,
        {"bone": r46_env["bone_lm"], "target_bone": r46_env["bone_lm"]},
        metric_names=("planned_graft_volume_mm3", "estimated_cost_vnd", "cost_has_uncertain_components"),
        config=cfg,
        cost_inputs=cost_prevalidated,
    )
    assert c_gbr_0u.metrics["planned_graft_volume_mm3"] == 0.0
    assert c_gbr_0u.metrics["estimated_cost_vnd"] == 23_500_000
    assert c_gbr_0u.metrics["cost_has_uncertain_components"] is False

    # 3d. Raw catalog lacking 'checked_on' with today_iso=None -> CostError
    with pytest.raises(CostError):
        build_candidate(
            "COST-NO-DATE",
            plan_gbr,
            vol,
            {"bone": r46_env["bone_lm"], "target_bone": r46_env["target_occ"]},
            metric_names=("estimated_cost_vnd",),
            config=cfg,
            cost_inputs={"price_catalog": SYNTH_PRICE_CATALOG, "base_items": ("fixture_std",)},
        )

    # 3e. Pre-validated catalog overridden with expired today_iso -> CostError
    with pytest.raises(CostError):
        build_candidate(
            "COST-EXPIRED-OVERRIDE",
            plan_gbr,
            vol,
            {"bone": r46_env["bone_lm"], "target_bone": r46_env["target_occ"]},
            metric_names=("estimated_cost_vnd",),
            config=cfg,
            cost_inputs={**cost_prevalidated, "today_iso": "2027-01-01"},
        )

    # 3f. Duplicate bone_graft_per_0_5cc in fixed items + positive graft volume -> CostError
    with pytest.raises(CostError):
        build_candidate(
            "COST-DUP-GRAFT",
            plan_gbr,
            vol,
            {"bone": r46_env["bone_lm"], "target_bone": r46_env["target_occ"]},
            metric_names=("estimated_cost_vnd",),
            config=cfg,
            cost_inputs={**cost_prevalidated, "base_items": ("fixture_std", "bone_graft_per_0_5cc")},
        )

    # 3g. Missing bone_graft_per_0_5cc in catalog when graft volume > 0 -> fail-closed (None, None)
    no_graft_key_cat = {
        **SYNTH_PRICE_CATALOG,
        "items": {k: v for k, v in SYNTH_PRICE_CATALOG["items"].items() if k != "bone_graft_per_0_5cc"},
    }
    c_no_graft_key = build_candidate(
        "COST-NO-GRAFT-KEY",
        plan_gbr,
        vol,
        {"bone": r46_env["bone_lm"], "target_bone": r46_env["target_occ"]},
        metric_names=("estimated_cost_vnd", "cost_has_uncertain_components"),
        config=cfg,
        cost_inputs={
            "price_catalog": no_graft_key_cat,
            "today_iso": THAM_SO_MO_TODAY_ISO,
            "base_items": ("fixture_std",),
        },
    )
    assert c_no_graft_key.metrics["estimated_cost_vnd"] is None
    assert c_no_graft_key.metrics["cost_has_uncertain_components"] is None

    # 3h. ReviewGraph non-approval invariant: draft_ai remains unapproved, ivn.cost refuses unapproved options
    rg = ReviewGraph()
    rg.add(Artifact(id="cand_gbr_1u", kind="implant_plan"))
    assert rg.a["cand_gbr_1u"].state == "draft_ai"
    assert rg.can_render("cand_gbr_1u") is False
    with pytest.raises(CostError):
        price_option(
            {
                "id": c_gbr_1u.id,
                "approved": False,
                "items": ["fixture_std", "abutment", "crown_zirconia", "membrane"],
                "graft_volume_cm3": (c_gbr_1u.plan.graft_volume_mm3 or 0.0) / 1000.0,
            },
            validated_cat,
        )
    with pytest.raises(CostError):
        present_options(
            [{"id": c_gbr_1u.id, "approved": False, "total_vnd": c_gbr_1u.metrics["estimated_cost_vnd"]}],
            budget_vnd=30_000_000,
        )


# ---------------------------------------------------------------------------
# 4. Integration with ivn.decision.decide(...) & Single-Source-of-Truth AST
# ---------------------------------------------------------------------------


def test_integration_with_decide_pareto_and_json_roundtrip(r46_env) -> None:
    """Multi-candidate adapter output integrates cleanly with ivn.decision.decide and JSON."""
    vol = r46_env["vol"]
    cfg = AdapterMeasurementConfig(
        error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
        min_wall_mm=THAM_SO_MO_MIN_WALL_MM,
        bl_dir_lps=THAM_SO_MO_BL_DIR_LPS,
        depths_mm=(0.0, 2.0, 4.0, 6.0, 8.0),
    )
    cost_in = {
        "price_catalog": SYNTH_PRICE_CATALOG,
        "today_iso": THAM_SO_MO_TODAY_ISO,
        "base_items": ("abutment", "crown_zirconia"),
        "items_by_catalog_ref": {
            "SYNTH-4.0x8.0": ("fixture_short",),
            "SYNTH-4.0x10.0": ("fixture_std",),
        },
        "graft_items_by_type": {"gbr": ("membrane",)},
    }
    metrics = (
        "clearance_canal_mm",
        "clearance_canal_effective_mm",
        "collision_canal",
        "min_ridge_width_mm",
        "planned_graft_volume_mm3",
        "prosthetic_angle_deg",
        "intervention_level",
        "estimated_cost_vnd",
        "cost_has_uncertain_components",
        "in_catalog",
    )
    masks = {"bone": r46_env["bone_lm"], "mandibular_canal": r46_env["canal_lm"], "target_bone": r46_env["target_occ"]}

    # Trade-off: SHORT has higher clearance (6.75 vs 4.75) but higher cost (22M vs 20M) -> both Pareto!
    # GBR has same clearance as STD but higher cost (26M) -> dominated by STD!
    # COLLIDE violates canal clearance & collision -> rejected!
    # NOCAT violates in_catalog -> rejected!
    plans = [
        ("C-STD", ImplantPlan("standard", 4.0, 10.0, (0.0, 0.0, -21.0), (0.0, 0.0, -1.0), "none", None, "SYNTH-4.0x10.0")),
        ("C-SHORT", ImplantPlan("short", 4.0, 8.0, (0.0, 0.0, -21.0), (0.0, 0.0, -1.0), "none", None, "SYNTH-4.0x8.0")),
        ("C-GBR", ImplantPlan("standard", 4.0, 10.0, (0.0, 0.0, -21.0), (0.0, 0.0, -1.0), "gbr", None, "SYNTH-4.0x10.0")),
        ("C-COLLIDE", ImplantPlan("standard", 4.0, 16.0, (0.0, 0.0, -21.0), (0.0, 0.0, -1.0), "none", None, "SYNTH-4.0x10.0")),
        ("C-NOCAT", ImplantPlan("standard", 4.0, 10.0, (0.0, 0.0, -21.0), (0.0, 0.0, -1.0), "none", None, None)),
    ]
    cands = [
        build_candidate(
            cid,
            p,
            vol,
            masks,
            metric_names=metrics,
            config=cfg,
            cost_inputs=cost_in,
            ideal_axis_lps=(0.0, 0.0, -1.0),
            ideal_entry_lps=(0.0, 0.0, -21.0),
            site_fdi=46,
        )
        for cid, p in plans
    ]

    dec_cfg = DecisionConfig(
        version="SYNTH-ADAPTER-INT-1",
        approved_by=THAM_SO_MO_REVIEWER,
        constraints=(
            Constraint("C-CANAL", "clearance_canal_mm", ">=", 2.0, source="synthetic-test"),
            Constraint("C-COL", "collision_canal", "==", False, source="synthetic-test"),
            Constraint("C-CAT", "in_catalog", "==", True, source="synthetic-test"),
        ),
        objectives=(
            Objective("clearance_canal_mm", "max"),
            Objective("estimated_cost_vnd", "min"),
        ),
    )
    res = decide(cands, dec_cfg)
    assert set(res.pareto) == {"C-STD", "C-SHORT"}
    assert res.fronts[1] == ["C-GBR"]
    assert res.dominated_by["C-GBR"] == ["C-SHORT", "C-STD"]
    assert set(res.rejected.keys()) == {"C-COLLIDE", "C-NOCAT"}
    assert any("C-COL" in r for r in res.rejected["C-COLLIDE"])
    assert any("C-CAT" in r for r in res.rejected["C-NOCAT"])

    # JSON strict roundtrip (no NaN/Inf, no numpy scalars)
    payload = json.dumps([c.to_dict() for c in cands], allow_nan=False)
    decoded = json.loads(payload)
    assert len(decoded) == len(cands)
    for orig, d in zip(cands, decoded):
        rt = Candidate.from_dict(d)
        assert rt.id == orig.id
        assert set(rt.metrics.keys()) == set(metrics)


def test_adapter_ast_single_source_of_truth_and_no_approval_spoofing() -> None:
    """Static AST check: adapter delegates to canonical modules, has no EDT/map_coordinates, never sets approved=True."""
    adapter_path = Path(adapter_mod.__file__)
    src = adapter_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(adapter_path), feature_version=(3, 9))

    imported_names: set[str] = set()
    called_attrs: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                imported_names.add(alias.name)
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute):
                called_attrs.add(node.func.attr)
            elif isinstance(node.func, ast.Name):
                called_attrs.add(node.func.id)
            for kw in node.keywords:
                if kw.arg == "approved" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                    pytest.fail("adapter.py must NEVER pass approved=True")
        elif isinstance(node, ast.Dict):
            for k, v in zip(node.keys, node.values):
                if (
                    isinstance(k, ast.Constant)
                    and k.value == "approved"
                    and isinstance(v, ast.Constant)
                    and v.value is True
                ):
                    pytest.fail("adapter.py must NEVER construct {'approved': True}")

    # Must delegate to canonical functions (not reimplement locally)
    for req in (
        "clearance_to_structure",
        "width_profile",
        "width_deficit",
        "planned_augmentation",
        "residual_bone_height",
        "angle_deg",
    ):
        assert req in imported_names, f"Missing canonical import: {req}"

    # Must NOT call raw SciPy EDT or map_coordinates directly
    assert "distance_transform_edt" not in called_attrs
    assert "map_coordinates" not in called_attrs
    assert "ReviewGraph" not in imported_names
    assert "price_option" not in called_attrs
    assert "present_options" not in called_attrs
