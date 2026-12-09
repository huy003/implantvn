"""Comprehensive unit & analytic-phantom tests for ivn.planner (WP-09 / A5-04).

100% SYNTHETIC — không có dữ liệu bệnh nhân.
Mọi ngưỡng sử dụng trong test đều là giá trị SYNTHETIC / THAM_SO_MO — không phải ngưỡng lâm sàng.
"""
from __future__ import annotations

import json
import math
import tracemalloc
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ivn.catalog import CatalogItem, load_catalog
from ivn.cost import CostError
from ivn.decision import (
    Constraint,
    DecisionConfig,
    Objective,
    decide,
)
from ivn.geom import phantom as P
from ivn.geom import phantom_sinus as PS
from ivn.geom.batch import (
    BatchClearanceEvaluator,
    surface_containment_ratio,
)
from ivn.geom.dicom_io import Volume, load_series
from ivn.geom.geometry import (
    conservative_clearance_bound_mm,
    CroppedOccupancy,
    Implant,
    bone_wall_profile,
    clearance_to_structure,
    planned_augmentation,
    rasterize_occupancy,
    width_deficit,
    width_profile,
)
from ivn.geom.grid import GeometryError, LabelMap
from ivn.knowledge import KnowledgeBase
from ivn.planner import (
    CANONICAL_METRIC_NAMES,
    AnatomyMasks,
    CatalogMetadata,
    CostInputs,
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

REPO_ROOT = Path(__file__).resolve().parent.parent
SYNTHETIC_CATALOG_PATH = REPO_ROOT / "config" / "catalogs" / "SYNTHETIC.json"

# SYNTHETIC / THAM_SO_MO — không phải ngưỡng lâm sàng.
SYNTH_REVIEWER = "SYNTHETIC-REVIEWER-1"
SYNTH_MIN_WALL_MM = 1.5
SYNTH_ERROR_BUDGET_MM = 1.0


# K11b: analytic bound of the RBH lower-bound shortfall (2*||spacing||) / lift overshoot (4*rho = 2*||spacing||) of the default synthetic grid
_K11B_SPN = (0.30 ** 2 + 0.25 ** 2 + 0.40 ** 2) ** 0.5


def _make_catalog_meta() -> CatalogMetadata:
    return CatalogMetadata(
        catalog_id="SYNTH-CAT-01",
        version="2026.1-synth",
        approved_by=SYNTH_REVIEWER,
        source="config/catalogs/SYNTHETIC.json",
    )


def _make_measurement_cfg(
    *,
    min_wall_mm: float = SYNTH_MIN_WALL_MM,
    error_budget_mm: float = SYNTH_ERROR_BUDGET_MM,
    roi_padding_mm: float = 15.0,
) -> MeasurementConfig:
    return MeasurementConfig(
        config_version="MEAS-SYNTH-1",
        approved_by=SYNTH_REVIEWER,
        min_wall_mm=min_wall_mm,
        error_budget_mm=error_budget_mm,
        roi_padding_mm=roi_padding_mm,
    )


def _make_grid(
    *,
    apical: tuple[float, ...] = (0.0,),
    bl: tuple[float, ...] = (0.0,),
    md: tuple[float, ...] = (0.0,),
    tilts: tuple[float, ...] = (0.0,),
    azimuths: tuple[float, ...] = (0.0,),
    max_candidates: int = 200,
    allowed_implant_kinds: tuple[str, ...] | None = None,
    catalog_subset_refs: tuple[str, ...] | None = None,
) -> SearchGridConfig:
    return SearchGridConfig(
        apical_offsets_mm=apical,
        buccolingual_offsets_mm=bl,
        mesiodistal_offsets_mm=md,
        tilt_angles_deg=tilts,
        tilt_azimuths_deg=azimuths,
        max_candidates=max_candidates,
        allowed_implant_kinds=allowed_implant_kinds,
        catalog_subset_refs=catalog_subset_refs,
    )


def _make_price_catalog(valid_to: str = "2027-12-31") -> dict:
    return {
        "version": "PRICE-SYNTH-2026",
        "currency": "VND",
        "valid_from": "2026-01-01",
        "valid_to": valid_to,
        "items": {
            "SYNTH-3.0x10.0": 11_000_000,
            "SYNTH-3.5x8.5": 11_500_000,
            "SYNTH-4.0x6.0": 12_000_000,
            "SYNTH-4.0x8.5": 12_500_000,
            "SYNTH-4.0x10.0": 13_000_000,
            "SYNTH-4.0x11.5": 13_500_000,
            "SYNTH-4.5x10.0": 14_000_000,
            "SYNTH-5.0x10.0": 15_000_000,
            "implant_short_r16": 12_000_000,
            "implant_long_r16": 13_000_000,
            "abutment_std": 2_000_000,
            "crown_zirconia": 4_000_000,
            "gbr_membrane": 3_000_000,
            "sinus_lift_lateral_fee": 8_000_000,
            "bone_graft_per_0_5cc": 2_500_000,
        },
    }


@pytest.fixture(scope="module")
def r46_phantom(tmp_path_factory):
    """Build standard R46 synthetic CBCT volume + exact analytic LabelMaps (100% synthetic)."""
    d = tmp_path_factory.mktemp("r46_std")
    P.write_phantom(d, noise_sd=0.0, seed=0)
    vol = load_series(d)
    x, y, z = P.voxel_world(vol.affine, vol.data.shape)
    bone = P.bone_fn(x, y, z)
    canal = P.canal_fn(x, y, z)
    bone_lm = LabelMap.from_volume(bone, vol)
    canal_lm = LabelMap.from_volume(canal, vol)

    # Synthetic adjacent roots at y = ±7.0 mm, radius 2.0 mm, z in [-35, -21].
    roots = (
        (((x ** 2) + ((y - 7.0) ** 2) <= 2.0 ** 2) | ((x ** 2) + ((y + 7.0) ** 2) <= 2.0 ** 2))
        & (z >= -35.0)
        & (z <= P.CREST_Z)
    )
    roots_lm = LabelMap.from_volume(roots, vol)

    # Smooth occupancy target bone for GBR (matching ivn/geom/pipeline.py).
    occ = rasterize_occupancy(P.graft_region_fn, vol, P.GRAFT_BBOX, supersample=5)
    target_occ = np.maximum(bone.astype(np.float32), occ)
    target_occ_map = OccupancyMap(target_occ, vol.affine.copy())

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
        "catalog": catalog,
        "prosthetic": prosthetic,
    }


@pytest.fixture(scope="module")
def r16_phantom(tmp_path_factory):
    """Build synthetic R16 maxillary sinus phantom with 3.0 mm thickened mucosa."""
    d = tmp_path_factory.mktemp("r16_mucosa")
    meta = PS.write_sinus_phantom(d, mucosa_thickness_mm=3.0, noise_sd=0.0, seed=0)
    vol = load_series(d)
    bone_lm = LabelMap.from_volume(meta["bone_mask"], vol)
    air_lm = LabelMap.from_volume(meta["air_mask"], vol)
    mucosa_lm = LabelMap.from_volume(meta["mucosa_mask"], vol)
    cavity_lm = LabelMap.from_volume(meta["sinus_cavity_mask"], vol)
    return {
        "vol": vol,
        "meta": meta,
        "bone_lm": bone_lm,
        "air_lm": air_lm,
        "mucosa_lm": mucosa_lm,
        "cavity_lm": cavity_lm,
    }


# ---------------------------------------------------------------------------
# Group 1 — R46 Synthetic Phantom Analytic Verification (TC-R46-01 .. 07)
# ---------------------------------------------------------------------------

def test_r46_analytic_clearance_and_exact_geometry_equivalence(r46_phantom):
    """TC-R46-01 & TC-R46-02: clearance, walls, ridge width match analytic GT and ivn.geom.geometry."""
    vol = r46_phantom["vol"]
    bone_lm = r46_phantom["bone_lm"]
    canal_lm = r46_phantom["canal_lm"]

    inp = PlannerInput(
        case_ref="IVN-SYNTH-R46-01",
        volume=vol,
        masks=AnatomyMasks(bone=bone_lm, mandibular_canal=canal_lm),
        prosthetic=r46_phantom["prosthetic"],
        catalog=r46_phantom["catalog"],
        catalog_meta=_make_catalog_meta(),
        config=PlannerConfig(
            search_grid=_make_grid(catalog_subset_refs=("SYNTH-3.0x10.0", "SYNTH-4.0x10.0")),
            measurement=_make_measurement_cfg(),
        ),
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = plan_with_diagnostics(inp)

    dep_warnings = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert dep_warnings == [], f"Unexpected DeprecationWarning: {dep_warnings}"

    assert out.pose_count == 1
    assert out.catalog_count == 2
    assert out.scenario_count == 1
    assert len(out.candidates) == 2

    by_ref = {c.plan.catalog_ref: c for c in out.candidates}
    c4 = by_ref["SYNTH-4.0x10.0"]
    c3 = by_ref["SYNTH-3.0x10.0"]

    # Check all canonical metric keys exist and every value has plain Python type (no NaN/Inf/np.generic).
    for cand in out.candidates:
        assert set(cand.metrics.keys()) == set(CANONICAL_METRIC_NAMES)
        for k, v in cand.metrics.items():
            assert not isinstance(v, np.generic), f"Metric {k} returned numpy scalar {type(v)}"
            if isinstance(v, float):
                assert math.isfinite(v), f"Metric {k} is non-finite: {v}"

    # Compare directly against ivn.geom.geometry.clearance_to_structure on LabelMap.
    ref_imp4 = Implant(
        entry_lps=(0.0, 0.0, P.CREST_Z),
        apex_lps=(0.0, 0.0, P.CREST_Z - 10.0),
        diameter_mm=4.0,
        catalog_ref="SYNTH-4.0x10.0",
    )
    ref_clr = clearance_to_structure(
        ref_imp4,
        canal_lm,
        vol,
        error_budget_mm=SYNTH_ERROR_BUDGET_MM,
        structure_name="mandibular_canal",
    )
    assert c4.metrics["clearance_canal_mm"] == pytest.approx(ref_clr["value_mm"], abs=1e-6)
    assert c4.metrics["clearance_canal_effective_mm"] == pytest.approx(ref_clr["value_after_budget_mm"], abs=1e-6)
    assert c4.metrics["collision_canal"] is False
    # Analytic ground truth: -31 - (-37 + 1.25) = 4.75 mm (tolerance <= max spacing 0.4 mm).
    # K7 (Lead duyệt phương án A, 2026-12-09): một chiều.
    _k7_b = conservative_clearance_bound_mm(ref_imp4, vol.spacing, 0.1)
    assert P.GT_CLEARANCE_MM - _k7_b - 0.4 <= c4.metrics["clearance_canal_mm"] <= P.GT_CLEARANCE_MM + 1e-9
    assert c4.metrics["clearance_canal_effective_mm"] == pytest.approx(
        c4.metrics["clearance_canal_mm"] - SYNTH_ERROR_BUDGET_MM, abs=1e-6
    )

    # Missing optional structures -> strictly None (never 0.0).
    assert c4.metrics["clearance_sinus_mm"] is None
    assert c4.metrics["clearance_sinus_effective_mm"] is None
    assert c4.metrics["collision_sinus"] is None
    assert c4.metrics["residual_bone_height_mm"] is None
    assert c4.metrics["clearance_root_mm"] is None
    assert c4.metrics["clearance_root_effective_mm"] is None
    assert c4.metrics["collision_root"] is None

    # Compare ridge width & deficit against ivn.geom.geometry.width_profile + width_deficit.
    depths = [float(i) for i in range(11)]
    ref_prof = width_profile(bone_lm, vol, ref_imp4, bl_dir_lps=(1.0, 0.0, 0.0), depths_mm=depths)
    ref_def = width_deficit(ref_prof, 4.0, SYNTH_MIN_WALL_MM)
    assert c4.metrics["min_ridge_width_mm"] == pytest.approx(min(r["width_mm"] for r in ref_prof), abs=1e-6)
    assert c4.metrics["max_width_deficit_mm"] == pytest.approx(max(r["deficit_mm"] for r in ref_def), abs=1e-6)

    # Analytic wall checks: ridge_width(-21) = 4.0 mm -> Ø4.0 wall ≈ 0.0, Ø3.0 wall ≈ 0.5 mm.
    assert c4.metrics["buccal_wall_mm"] == pytest.approx(0.0, abs=0.35)
    assert c4.metrics["lingual_wall_mm"] == pytest.approx(0.0, abs=0.35)
    assert c4.metrics["min_bone_wall_mm"] == pytest.approx(0.0, abs=0.35)
    assert c4.metrics["min_bone_wall_effective_mm"] == pytest.approx(
        c4.metrics["min_bone_wall_mm"] - SYNTH_ERROR_BUDGET_MM, abs=1e-6
    )
    assert c4.metrics["max_width_deficit_mm"] == pytest.approx(3.0, abs=0.35)

    assert c3.metrics["buccal_wall_mm"] == pytest.approx(0.5, abs=0.35)
    assert c3.metrics["lingual_wall_mm"] == pytest.approx(0.5, abs=0.35)
    assert c3.metrics["max_width_deficit_mm"] == pytest.approx(2.0, abs=0.35)

    # Prosthetic & metadata metrics.
    assert c4.metrics["prosthetic_angle_deg"] == 0.0
    assert c4.metrics["platform_offset_mm"] == 0.0
    assert c4.metrics["prosthetic_space_mm"] == 9.5
    assert c4.metrics["planned_graft_volume_mm3"] == 0.0
    assert c4.plan.graft_volume_mm3 is None
    assert c4.metrics["sinus_lift_mm"] == 0.0
    assert c4.metrics["intervention_level"] == 0
    assert c4.metrics["estimated_cost_vnd"] is None
    assert c4.metrics["cost_has_uncertain_components"] is None
    assert c4.metrics["in_catalog"] is True
    assert c4.metrics["discretization_uncertainty_mm"] == pytest.approx(0.2, abs=1e-6)


def test_r46_asymmetric_buccolingual_walls(r46_phantom):
    """TC-R46-03: shifting platform buccal (+0.5 mm) thins buccal wall and thickens lingual wall."""
    inp = PlannerInput(
        case_ref="IVN-SYNTH-R46-03",
        volume=r46_phantom["vol"],
        masks=AnatomyMasks(bone=r46_phantom["bone_lm"], mandibular_canal=r46_phantom["canal_lm"]),
        prosthetic=r46_phantom["prosthetic"],
        catalog=r46_phantom["catalog"],
        catalog_meta=_make_catalog_meta(),
        config=PlannerConfig(
            search_grid=_make_grid(
                bl=(0.0, 0.5),
                catalog_subset_refs=("SYNTH-3.0x10.0",),
            ),
            measurement=_make_measurement_cfg(),
        ),
    )
    cands = plan_candidates(inp)
    assert len(cands) == 2
    c_center, c_buccal = cands[0], cands[1]

    assert c_buccal.metrics["platform_offset_mm"] == pytest.approx(0.5, abs=1e-6)
    assert c_buccal.metrics["buccal_wall_mm"] == pytest.approx(
        c_center.metrics["buccal_wall_mm"] - 0.5, abs=0.1
    )
    assert c_buccal.metrics["lingual_wall_mm"] == pytest.approx(
        c_center.metrics["lingual_wall_mm"] + 0.5, abs=0.1
    )
    assert c_buccal.metrics["buccal_wall_mm"] < c_buccal.metrics["lingual_wall_mm"]
    assert c_buccal.metrics["min_bone_wall_mm"] == c_buccal.metrics["buccal_wall_mm"]


def test_r46_adjacent_roots_clearance(r46_phantom):
    """TC-R46-04: adjacent root cylinders at y=±7.0, R=2.0 -> analytic clearance 3.0 mm for Ø4.0."""
    vol = r46_phantom["vol"]
    roots_lm = r46_phantom["roots_lm"]
    inp = PlannerInput(
        case_ref="IVN-SYNTH-R46-04",
        volume=vol,
        masks=AnatomyMasks(
            bone=r46_phantom["bone_lm"],
            mandibular_canal=r46_phantom["canal_lm"],
            adjacent_roots=roots_lm,
        ),
        prosthetic=r46_phantom["prosthetic"],
        catalog=r46_phantom["catalog"],
        catalog_meta=_make_catalog_meta(),
        config=PlannerConfig(
            search_grid=_make_grid(catalog_subset_refs=("SYNTH-4.0x10.0",)),
            measurement=_make_measurement_cfg(),
        ),
    )
    cands = plan_candidates(inp)
    c = cands[0]
    ref_imp = Implant(entry_lps=(0.0, 0.0, P.CREST_Z), apex_lps=(0.0, 0.0, P.CREST_Z - 10.0), diameter_mm=4.0)
    ref_clr = clearance_to_structure(
        ref_imp, roots_lm, vol, error_budget_mm=SYNTH_ERROR_BUDGET_MM, structure_name="adjacent_roots"
    )
    assert c.metrics["clearance_root_mm"] == pytest.approx(ref_clr["value_mm"], abs=1e-6)
    assert c.metrics["clearance_root_mm"] == pytest.approx(3.0, abs=0.4)
    assert c.metrics["collision_root"] is False


def test_r46_tilt_angles_and_zero_tilt_deduplication(r46_phantom):
    """TC-R46-05: exact 0.0° and 10.0° tilt angles + deduplication of 0° across azimuths."""
    inp = PlannerInput(
        case_ref="IVN-SYNTH-R46-05",
        volume=r46_phantom["vol"],
        masks=AnatomyMasks(bone=r46_phantom["bone_lm"], mandibular_canal=r46_phantom["canal_lm"]),
        prosthetic=r46_phantom["prosthetic"],
        catalog=r46_phantom["catalog"],
        catalog_meta=_make_catalog_meta(),
        config=PlannerConfig(
            search_grid=_make_grid(
                tilts=(0.0, 10.0),
                azimuths=(0.0, 90.0, 180.0, 270.0),
                catalog_subset_refs=("SYNTH-4.0x10.0",),
            ),
            measurement=_make_measurement_cfg(),
        ),
    )
    out = plan_with_diagnostics(inp)
    # 0.0° appears ONCE + 10.0° across 4 azimuths = 5 poses total (NOT 8!).
    assert out.pose_count == 5
    assert len(out.candidates) == 5

    angles = [c.metrics["prosthetic_angle_deg"] for c in out.candidates]
    assert angles[0] == pytest.approx(0.0, abs=1e-6)
    for ang in angles[1:]:
        assert ang == pytest.approx(10.0, abs=1e-6)
    for c in out.candidates:
        assert c.metrics["platform_offset_mm"] == pytest.approx(0.0, abs=1e-6)


def test_r46_gbr_vs_non_graft_scenario_and_exact_augmentation_volume(r46_phantom):
    """TC-R46-06: non-graft vs GBR scenario matches analytic 72 mm³ and ivn.geom.geometry.planned_augmentation."""
    vol = r46_phantom["vol"]
    bone_lm = r46_phantom["bone_lm"]
    target_occ_map = r46_phantom["target_occ_map"]

    gbr_scenario = GraftScenario(
        graft_type="gbr",
        indicated_by=SYNTH_REVIEWER,
        target_bone=target_occ_map,
        scenario_note="Synthetic lateral crest GBR",
    )
    inp = PlannerInput(
        case_ref="IVN-SYNTH-R46-06",
        volume=vol,
        masks=AnatomyMasks(bone=bone_lm, mandibular_canal=r46_phantom["canal_lm"]),
        prosthetic=r46_phantom["prosthetic"],
        catalog=r46_phantom["catalog"],
        catalog_meta=_make_catalog_meta(),
        config=PlannerConfig(
            search_grid=_make_grid(catalog_subset_refs=("SYNTH-4.0x10.0",)),
            measurement=_make_measurement_cfg(),
            cost_inputs=CostInputs(
                price_catalog=_make_price_catalog(),
                today_iso="2026-06-15",
                base_items=("abutment_std", "crown_zirconia"),
                graft_items_by_type={"gbr": ("gbr_membrane",)},
            ),
        ),
        graft_scenarios=(gbr_scenario,),
    )
    out = plan_with_diagnostics(inp)
    assert out.scenario_count == 2
    assert len(out.candidates) == 2

    c_none, c_gbr = out.candidates[0], out.candidates[1]
    assert c_none.plan.graft_type == "none"
    assert c_none.plan.graft_volume_mm3 is None
    assert c_none.metrics["planned_graft_volume_mm3"] == 0.0
    assert c_none.metrics["intervention_level"] == 0
    assert c_none.metrics["cost_has_uncertain_components"] is False
    # 13M + 2M + 4M = 19M VND
    assert c_none.metrics["estimated_cost_vnd"] == 19_000_000

    _, ref_aug = planned_augmentation(
        r46_phantom["target_occ"],
        bone_lm,
        vol,
        target_affine=vol.affine.copy(),
    )
    assert c_gbr.plan.graft_type == "gbr"
    assert c_gbr.metrics["planned_graft_volume_mm3"] == pytest.approx(ref_aug["planned_volume_mm3"], abs=1e-6)
    assert c_gbr.metrics["planned_graft_volume_mm3"] == pytest.approx(P.GT_AUG_MM3, rel=0.05)
    assert c_gbr.plan.graft_volume_mm3 == c_gbr.metrics["planned_graft_volume_mm3"]
    assert c_gbr.metrics["intervention_level"] == 1
    assert c_gbr.metrics["cost_has_uncertain_components"] is True
    # 13M + 2M + 4M + 3M (membrane) + 1 * 2.5M (ceil(0.074/0.5)=1 unit) = 24.5M VND
    assert c_gbr.metrics["estimated_cost_vnd"] == 24_500_000
    assert out.provenance["not_a_biological_prediction"] is True

    # Augmented bone significantly widens the crestal ridge compared to native bone.
    assert c_gbr.metrics["min_ridge_width_mm"] > c_none.metrics["min_ridge_width_mm"] + 2.0
    assert c_gbr.metrics["max_width_deficit_mm"] < c_none.metrics["max_width_deficit_mm"]


def test_r46_collision_and_interior_overlap_still_emitted_zero_ranking(r46_phantom):
    """TC-R46-07 & TC-INV-01: colliding implant and interior-overlap structure are kept in output (zero filtering/ranking)."""
    vol = r46_phantom["vol"]
    # Add a tiny root voxel cluster completely INSIDE the Ø4.0x10.0 implant body at (0, 0, -26).
    inner_struct = np.zeros_like(r46_phantom["canal_lm"].data)
    center_ijk = np.rint(vol.lps_to_index([[0.0, 0.0, -26.0]])[0]).astype(int)
    inner_struct[
        center_ijk[2] - 1 : center_ijk[2] + 2,
        center_ijk[1] - 1 : center_ijk[1] + 2,
        center_ijk[0] - 1 : center_ijk[0] + 2,
    ] = True
    inner_lm = LabelMap.from_volume(inner_struct, vol)

    # Custom catalog containing both a safe implant (L=8.5) and a canal-colliding implant (L=16.0).
    custom_catalog = [
        CatalogItem("SYNTHETIC_MFG", "SYNTH-Line", "SYNTH-4.0x16.0-COLLIDE", 4.0, 16.0, "standard", "SYNTH-RP-4.0"),
        CatalogItem("SYNTHETIC_MFG", "SYNTH-Line", "SYNTH-3.5x8.5-SAFE", 3.5, 8.5, "narrow", "SYNTH-NP-3.5"),
    ]
    inp = PlannerInput(
        case_ref="IVN-SYNTH-COLLIDE",
        volume=vol,
        masks=AnatomyMasks(
            bone=r46_phantom["bone_lm"],
            mandibular_canal=r46_phantom["canal_lm"],
            adjacent_roots=inner_lm,
        ),
        prosthetic=r46_phantom["prosthetic"],
        catalog=custom_catalog,
        catalog_meta=_make_catalog_meta(),
        config=PlannerConfig(
            search_grid=_make_grid(),
            measurement=_make_measurement_cfg(),
        ),
    )
    cands = plan_candidates(inp)
    # Zero-filtering & zero-ranking: colliding candidate stays FIRST in exact catalog order!
    assert len(cands) == 2
    assert cands[0].plan.catalog_ref == "SYNTH-4.0x16.0-COLLIDE"
    assert cands[1].plan.catalog_ref == "SYNTH-3.5x8.5-SAFE"

    # Colliding implant hits canal: clearance=0.0, collision=True, effective = -error_budget_mm < 0.
    assert cands[0].metrics["collision_canal"] is True
    assert cands[0].metrics["clearance_canal_mm"] == 0.0
    assert cands[0].metrics["clearance_canal_effective_mm"] == pytest.approx(-SYNTH_ERROR_BUDGET_MM, abs=1e-6)

    # Interior overlap caught on both implants (small voxel cluster inside implant envelope).
    assert cands[0].metrics["collision_root"] is True
    assert cands[0].metrics["clearance_root_mm"] == 0.0
    assert cands[0].metrics["clearance_root_effective_mm"] == pytest.approx(-SYNTH_ERROR_BUDGET_MM, abs=1e-6)

    # No ranking / score / best keys anywhere.
    for forbidden in ("best", "rank", "score", "recommended", "is_best"):
        assert forbidden not in cands[0].metrics
        assert forbidden not in cands[1].metrics


# ---------------------------------------------------------------------------
# Group 2 — R16 Maxillary Sinus Phantom & Mucosa (TC-R16-01 .. 03)
# ---------------------------------------------------------------------------

def test_r16_thick_mucosa_rbh_and_missing_canal_is_none(r16_phantom):
    """TC-R16-01 & TC-R16-02 & TC-R16-03: R16 sinus phantom with 3 mm mucosa and mandibular_canal=None."""
    vol = r16_phantom["vol"]
    bone_lm = r16_phantom["bone_lm"]
    air_lm = r16_phantom["air_lm"]
    mucosa_lm = r16_phantom["mucosa_lm"]
    cavity_lm = r16_phantom["cavity_lm"]

    # Place platform at z = 5.3 mm (inside crestal bone voxel on phantom_sinus grid) pointing +z toward sinus.
    prosthetic_r16 = ProstheticTarget(
        site_fdi=16,
        ideal_platform_lps=(0.0, 0.0, 5.3),
        ideal_axis_lps=(0.0, 0.0, 1.0),
        buccolingual_dir_lps=(1.0, 0.0, 0.0),
    )

    # Target bone simulating a lateral sinus floor elevation of 4 mm inside sinus footprint.
    x, y, z = P.voxel_world(vol.affine, vol.data.shape)
    lift_box = (np.abs(x) <= 4.0) & (np.abs(y) <= 4.0) & (z >= PS.SINUS_FLOOR_Z) & (z <= PS.SINUS_FLOOR_Z + 4.0)
    target_lift_lm = LabelMap.from_volume(bone_lm.data | lift_box, vol)

    r16_catalog = [
        CatalogItem("SYNTHETIC_MFG", "SYNTH-Max", "implant_short_r16", 4.0, 3.0, "short", "SYNTH-RP-4.0"),
        CatalogItem("SYNTHETIC_MFG", "SYNTH-Max", "implant_long_r16", 4.0, 10.0, "standard", "SYNTH-RP-4.0"),
    ]
    sinus_scenario = GraftScenario(
        graft_type="sinus_lift_lateral",
        indicated_by=SYNTH_REVIEWER,
        target_bone=target_lift_lm,
        planned_sinus_elevation_mm=4.0,
    )

    # Pass air_lm (shifted superiorly by 3.0 mm mucosa!) as maxillary_sinus to verify RBH uses bone_mask ONLY.
    inp_air = PlannerInput(
        case_ref="IVN-SYNTH-R16-MUCOSA",
        volume=vol,
        masks=AnatomyMasks(
            bone=bone_lm,
            mandibular_canal=None,
            maxillary_sinus=air_lm,
            sinus_mucosa=mucosa_lm,
        ),
        prosthetic=prosthetic_r16,
        catalog=r16_catalog,
        catalog_meta=_make_catalog_meta(),
        config=PlannerConfig(
            search_grid=_make_grid(),
            measurement=_make_measurement_cfg(),
            cost_inputs=CostInputs(
                price_catalog=_make_price_catalog(),
                today_iso="2026-06-15",
                base_items=("abutment_std", "crown_zirconia"),
                graft_items_by_type={"sinus_lift_lateral": ("sinus_lift_lateral_fee",)},
            ),
        ),
        graft_scenarios=(sinus_scenario,),
    )
    cands_air = plan_candidates(inp_air)
    assert len(cands_air) == 4  # 2 scenarios x 2 implants

    for c in cands_air:
        # Missing mandibular_canal MUST be None (NEVER 0.0!).
        assert c.metrics["clearance_canal_mm"] is None
        assert c.metrics["clearance_canal_effective_mm"] is None
        assert c.metrics["collision_canal"] is None
        # RBH MUST measure ~5.0 mm (bony floor at z=10.0 - crest at z=5.0), NOT 8.0 mm (air boundary at z=13.0)!
        assert PS.GT_RBH_MM - 2.0 * _K11B_SPN - 1e-6 <= c.metrics["residual_bone_height_mm"] <= PS.GT_RBH_MM + 1e-6  # Lead K11b 2026-12-10: một chiều, cận bảo thủ
        assert c.metrics["residual_bone_height_mm"] < 6.0

    # Also test clearance against full sinus_cavity_mask (bony floor at z=10.0).
    inp_cav = PlannerInput(
        case_ref="IVN-SYNTH-R16-CAV",
        volume=vol,
        masks=AnatomyMasks(bone=bone_lm, mandibular_canal=None, maxillary_sinus=cavity_lm),
        prosthetic=prosthetic_r16,
        catalog=r16_catalog,
        catalog_meta=_make_catalog_meta(),
        config=PlannerConfig(
            search_grid=_make_grid(),
            measurement=_make_measurement_cfg(),
            cost_inputs=CostInputs(
                price_catalog=_make_price_catalog(),
                today_iso="2026-06-15",
                base_items=("abutment_std", "crown_zirconia"),
                graft_items_by_type={"sinus_lift_lateral": ("sinus_lift_lateral_fee",)},
            ),
        ),
        graft_scenarios=(sinus_scenario,),
    )
    cands_cav = plan_candidates(inp_cav)
    c_short_none = cands_cav[0]
    c_long_none = cands_cav[1]
    c_long_lift = cands_cav[3]

    # Short implant (apex z=8.3 vs floor z=10.0) -> safe clearance ~1.7 mm, no collision, sinus_lift=0.0.
    assert c_short_none.metrics["collision_sinus"] is False
    # K7 (Lead duyệt phương án A, 2026-12-09): một chiều (GT 1.7 mm giải tích).
    _k7_b = conservative_clearance_bound_mm(
        Implant(
            entry_lps=c_short_none.plan.platform_lps,
            apex_lps=c_short_none.plan.apex_lps,
            diameter_mm=c_short_none.plan.diameter_mm,
        ),
        vol.spacing,
        0.1,
    )
    assert 1.7 - _k7_b - 0.45 <= c_short_none.metrics["clearance_sinus_mm"] <= 1.7 + 1e-9
    assert c_short_none.metrics["sinus_lift_mm"] == 0.0
    assert c_short_none.metrics["intervention_level"] == 0

    # Long implant (apex z=15.3) -> penetrates sinus floor: collision=True, clearance=0.0, effective < 0.
    assert c_long_none.metrics["collision_sinus"] is True
    assert c_long_none.metrics["clearance_sinus_mm"] == 0.0
    assert c_long_none.metrics["clearance_sinus_effective_mm"] == pytest.approx(-SYNTH_ERROR_BUDGET_MM, abs=1e-6)

    # Lateral sinus lift scenario: intervention_level=2, sinus_lift_mm=4.0, graft cost rounded up by 0.5 cm³.
    assert c_long_lift.metrics["sinus_lift_mm"] == 4.0
    assert c_long_lift.metrics["intervention_level"] == 2
    assert c_long_lift.metrics["planned_graft_volume_mm3"] > 0.0
    assert c_long_lift.metrics["cost_has_uncertain_components"] is True
    # 13M + 2M + 4M + 8M (lateral fee) + 1 * 2.5M (box 8x8x4 = 256 mm³ = 0.256 cm³ -> 1 unit) = 29.5M VND.
    assert c_long_lift.metrics["estimated_cost_vnd"] == 29_500_000


# ---------------------------------------------------------------------------
# Group 3 — Fail-Closed Checks (TC-FC-01 .. 10)
# ---------------------------------------------------------------------------

def test_fail_closed_empty_optional_risk_mask_returns_none(r46_phantom):
    """TC-FC-01: empty optional risk mask produces None clearances (NOT 0.0)."""
    vol = r46_phantom["vol"]
    empty_canal = LabelMap.from_volume(np.zeros_like(r46_phantom["canal_lm"].data), vol)
    inp = PlannerInput(
        case_ref="IVN-FC-EMPTY-RISK",
        volume=vol,
        masks=AnatomyMasks(bone=r46_phantom["bone_lm"], mandibular_canal=empty_canal),
        prosthetic=r46_phantom["prosthetic"],
        catalog=r46_phantom["catalog"],
        catalog_meta=_make_catalog_meta(),
        config=PlannerConfig(
            search_grid=_make_grid(catalog_subset_refs=("SYNTH-4.0x10.0",)),
            measurement=_make_measurement_cfg(),
        ),
    )
    cands = plan_candidates(inp)
    assert len(cands) == 1
    assert cands[0].metrics["clearance_canal_mm"] is None
    assert cands[0].metrics["clearance_canal_effective_mm"] is None
    assert cands[0].metrics["collision_canal"] is None


def test_fail_closed_out_of_fov_pose_emitted_with_none_metrics(r46_phantom):
    """TC-FC-02: out-of-FOV pose does not crash batch; its FOV metrics are None while in-FOV pose succeeds."""
    inp = PlannerInput(
        case_ref="IVN-FC-OOFOV",
        volume=r46_phantom["vol"],
        masks=AnatomyMasks(bone=r46_phantom["bone_lm"], mandibular_canal=r46_phantom["canal_lm"]),
        prosthetic=r46_phantom["prosthetic"],
        catalog=r46_phantom["catalog"],
        catalog_meta=_make_catalog_meta(),
        config=PlannerConfig(
            search_grid=_make_grid(
                apical=(0.0, 20.0),  # 20.0 pushes apex to z=-51 < BOX_MIN z=-45 (out of FOV)
                catalog_subset_refs=("SYNTH-4.0x10.0",),
            ),
            measurement=_make_measurement_cfg(),
        ),
    )
    cands = plan_candidates(inp)
    assert len(cands) == 2
    c_in, c_out = cands[0], cands[1]

    assert c_in.metrics["clearance_canal_mm"] is not None
    assert c_in.metrics["buccal_wall_mm"] is not None
    assert c_in.metrics["bone_containment_ratio"] is not None

    # Out-of-FOV pose: all FOV-dependent metrics MUST be None (never 0.0!).
    for key in (
        "clearance_canal_mm",
        "clearance_canal_effective_mm",
        "collision_canal",
        "buccal_wall_mm",
        "lingual_wall_mm",
        "min_bone_wall_mm",
        "min_bone_wall_effective_mm",
        "min_ridge_width_mm",
        "max_width_deficit_mm",
        "bone_containment_ratio",
    ):
        assert c_out.metrics[key] is None, f"Expected None for out-of-FOV metric {key}, got {c_out.metrics[key]}"
    # Non-voxel geometric metrics remain finite.
    assert c_out.metrics["platform_offset_mm"] == pytest.approx(20.0, abs=1e-6)
    assert c_out.metrics["prosthetic_angle_deg"] == 0.0


def test_fail_closed_axis_outside_bone_returns_none_wall_metrics(r46_phantom):
    """TC-FC-03: implant axis shifted outside bone ridge yields None wall/width metrics (NOT 0.0)."""
    inp = PlannerInput(
        case_ref="IVN-FC-OUTSIDE-BONE",
        volume=r46_phantom["vol"],
        masks=AnatomyMasks(bone=r46_phantom["bone_lm"], mandibular_canal=r46_phantom["canal_lm"]),
        prosthetic=r46_phantom["prosthetic"],
        catalog=r46_phantom["catalog"],
        catalog_meta=_make_catalog_meta(),
        config=PlannerConfig(
            search_grid=_make_grid(
                bl=(5.0,),  # ridge half-width is 2.0..3.5 mm -> x=+5.0 is completely outside bone (still in FOV)
                catalog_subset_refs=("SYNTH-4.0x10.0",),
            ),
            measurement=_make_measurement_cfg(),
        ),
    )
    cands = plan_candidates(inp)
    c = cands[0]
    assert c.metrics["clearance_canal_mm"] is not None  # still inside volume FOV
    for key in (
        "buccal_wall_mm",
        "lingual_wall_mm",
        "min_bone_wall_mm",
        "min_bone_wall_effective_mm",
        "min_ridge_width_mm",
        "max_width_deficit_mm",
    ):
        assert c.metrics[key] is None, f"Expected None for axis-outside-bone metric {key}"


def test_fail_closed_grid_affine_mismatch_on_any_labelmap(r46_phantom):
    """TC-FC-04: affine mismatch (0.5 voxel shift) on ANY LabelMap raises GeometryError."""
    vol = r46_phantom["vol"]
    shifted_aff = vol.affine.copy()
    shifted_aff[0, 3] += 0.5 * vol.spacing[0]

    bad_bone = LabelMap(r46_phantom["bone_lm"].data, shifted_aff)
    bad_canal = LabelMap(r46_phantom["canal_lm"].data, shifted_aff)
    bad_roots = LabelMap(r46_phantom["roots_lm"].data, shifted_aff)
    bad_target = LabelMap(r46_phantom["bone_lm"].data, shifted_aff)

    # 1. Mismatched bone affine
    with pytest.raises(GeometryError):
        plan_candidates(
            PlannerInput(
                case_ref="IVN-BAD-BONE-AFF",
                volume=vol,
                masks=AnatomyMasks(bone=bad_bone, mandibular_canal=r46_phantom["canal_lm"]),
                prosthetic=r46_phantom["prosthetic"],
                catalog=r46_phantom["catalog"],
                catalog_meta=_make_catalog_meta(),
                config=PlannerConfig(search_grid=_make_grid(), measurement=_make_measurement_cfg()),
            )
        )

    # 2. Mismatched canal affine
    with pytest.raises(GeometryError):
        plan_candidates(
            PlannerInput(
                case_ref="IVN-BAD-CANAL-AFF",
                volume=vol,
                masks=AnatomyMasks(bone=r46_phantom["bone_lm"], mandibular_canal=bad_canal),
                prosthetic=r46_phantom["prosthetic"],
                catalog=r46_phantom["catalog"],
                catalog_meta=_make_catalog_meta(),
                config=PlannerConfig(search_grid=_make_grid(), measurement=_make_measurement_cfg()),
            )
        )

    # 3. Mismatched adjacent_roots affine
    with pytest.raises(GeometryError):
        plan_candidates(
            PlannerInput(
                case_ref="IVN-BAD-ROOTS-AFF",
                volume=vol,
                masks=AnatomyMasks(
                    bone=r46_phantom["bone_lm"],
                    mandibular_canal=r46_phantom["canal_lm"],
                    adjacent_roots=bad_roots,
                ),
                prosthetic=r46_phantom["prosthetic"],
                catalog=r46_phantom["catalog"],
                catalog_meta=_make_catalog_meta(),
                config=PlannerConfig(search_grid=_make_grid(), measurement=_make_measurement_cfg()),
            )
        )

    # 4. Mismatched GraftScenario target_bone affine
    with pytest.raises(GeometryError):
        plan_candidates(
            PlannerInput(
                case_ref="IVN-BAD-TARGET-AFF",
                volume=vol,
                masks=AnatomyMasks(bone=r46_phantom["bone_lm"], mandibular_canal=r46_phantom["canal_lm"]),
                prosthetic=r46_phantom["prosthetic"],
                catalog=r46_phantom["catalog"],
                catalog_meta=_make_catalog_meta(),
                config=PlannerConfig(search_grid=_make_grid(), measurement=_make_measurement_cfg()),
                graft_scenarios=(
                    GraftScenario(graft_type="gbr", indicated_by=SYNTH_REVIEWER, target_bone=bad_target),
                ),
            )
        )

    # 5. Bare ndarray without affine is rejected
    with pytest.raises(PlannerError):
        plan_candidates(
            PlannerInput(
                case_ref="IVN-BARE-NDARRAY",
                volume=vol,
                masks=AnatomyMasks(bone=r46_phantom["bone_lm"].data),  # type: ignore[arg-type]
                prosthetic=r46_phantom["prosthetic"],
                catalog=r46_phantom["catalog"],
                catalog_meta=_make_catalog_meta(),
                config=PlannerConfig(search_grid=_make_grid(), measurement=_make_measurement_cfg()),
            )
        )


def test_fail_closed_validation_errors(r46_phantom):
    """TC-FC-05..10: empty bone, bad catalog, non-LPS frame, bad axis/BL, bad configs, combinatorial overflow."""
    vol = r46_phantom["vol"]

    # Empty bone mask -> PlannerError
    empty_bone = LabelMap.from_volume(np.zeros_like(r46_phantom["bone_lm"].data), vol)
    with pytest.raises(PlannerError, match="rỗng"):
        plan_candidates(
            PlannerInput(
                case_ref="IVN-EMPTY-BONE",
                volume=vol,
                masks=AnatomyMasks(bone=empty_bone),
                prosthetic=r46_phantom["prosthetic"],
                catalog=r46_phantom["catalog"],
                catalog_meta=_make_catalog_meta(),
                config=PlannerConfig(search_grid=_make_grid(), measurement=_make_measurement_cfg()),
            )
        )

    # Empty catalog -> PlannerError
    with pytest.raises(PlannerError, match="rỗng"):
        plan_candidates(
            PlannerInput(
                case_ref="IVN-EMPTY-CAT",
                volume=vol,
                masks=AnatomyMasks(bone=r46_phantom["bone_lm"]),
                prosthetic=r46_phantom["prosthetic"],
                catalog=[],
                catalog_meta=_make_catalog_meta(),
                config=PlannerConfig(search_grid=_make_grid(), measurement=_make_measurement_cfg()),
            )
        )

    # Catalog item with missing/empty ref -> PlannerError
    bad_item_none = SimpleNamespace(
        manufacturer="SYNTH", model="M", ref=None, diameter_mm=4.0, length_mm=10.0, kind="standard"
    )
    bad_item_empty = SimpleNamespace(
        manufacturer="SYNTH", model="M", ref="   ", diameter_mm=4.0, length_mm=10.0, kind="standard"
    )
    for bad_item in (bad_item_none, bad_item_empty):
        with pytest.raises(PlannerError):
            plan_candidates(
                PlannerInput(
                    case_ref="IVN-BAD-REF",
                    volume=vol,
                    masks=AnatomyMasks(bone=r46_phantom["bone_lm"]),
                    prosthetic=r46_phantom["prosthetic"],
                    catalog=[bad_item],  # type: ignore[list-item]
                    catalog_meta=_make_catalog_meta(),
                    config=PlannerConfig(search_grid=_make_grid(), measurement=_make_measurement_cfg()),
                )
            )

    # Non-"CBCT_LPS" frame -> PlannerError
    with pytest.raises(PlannerError, match="CBCT_LPS"):
        ProstheticTarget(
            site_fdi=46,
            ideal_platform_lps=(0.0, 0.0, -21.0),
            ideal_axis_lps=(0.0, 0.0, -1.0),
            buccolingual_dir_lps=(1.0, 0.0, 0.0),
            frame="RAS",
        )
    with pytest.raises(PlannerError, match="CBCT_LPS"):
        PlannerInput(
            case_ref="IVN-BAD-FRAME",
            volume=vol,
            masks=AnatomyMasks(bone=r46_phantom["bone_lm"]),
            prosthetic=r46_phantom["prosthetic"],
            catalog=r46_phantom["catalog"],
            catalog_meta=_make_catalog_meta(),
            config=PlannerConfig(search_grid=_make_grid(), measurement=_make_measurement_cfg()),
            frame="RAS",
        )
    ras_vol = Volume(
        data=vol.data,
        affine=vol.affine.copy(),
        spacing=vol.spacing,
        series_uid=vol.series_uid,
        provenance={"frame": "SLICER_RAS"},
    )
    with pytest.raises(PlannerError, match="CBCT_LPS"):
        plan_candidates(
            PlannerInput(
                case_ref="IVN-BAD-VOL-FRAME",
                volume=ras_vol,
                masks=AnatomyMasks(bone=r46_phantom["bone_lm"]),
                prosthetic=r46_phantom["prosthetic"],
                catalog=r46_phantom["catalog"],
                catalog_meta=_make_catalog_meta(),
                config=PlannerConfig(search_grid=_make_grid(), measurement=_make_measurement_cfg()),
            )
        )

    # Non-unit / zero ideal_axis_lps -> PlannerError
    with pytest.raises(PlannerError):
        ProstheticTarget(46, (0.0, 0.0, -21.0), (0.0, 0.0, -2.0), (1.0, 0.0, 0.0))
    with pytest.raises(PlannerError):
        ProstheticTarget(46, (0.0, 0.0, -21.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0))

    # buccolingual_dir_lps parallel to ideal_axis_lps -> PlannerError
    with pytest.raises(PlannerError, match="song song"):
        ProstheticTarget(46, (0.0, 0.0, -21.0), (0.0, 0.0, -1.0), (0.0, 0.0, 1.0))

    # Missing required clinical config params (NO defaults!) -> TypeError
    with pytest.raises(TypeError):
        MeasurementConfig(config_version="v1", approved_by=SYNTH_REVIEWER)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        SearchGridConfig()  # type: ignore[call-arg]

    # Negative / NaN / Inf / bool config parameters -> PlannerError
    for bad_val in (-1.0, 0.0, float("nan"), float("inf"), True):
        with pytest.raises(PlannerError):
            MeasurementConfig("v1", SYNTH_REVIEWER, min_wall_mm=bad_val, error_budget_mm=1.0)
    for bad_budget in (-0.1, float("nan"), float("inf"), False):
        with pytest.raises(PlannerError):
            MeasurementConfig("v1", SYNTH_REVIEWER, min_wall_mm=1.5, error_budget_mm=bad_budget)
    with pytest.raises(PlannerError):
        _make_grid(tilts=(-5.0,))
    with pytest.raises(PlannerError):
        _make_grid(max_candidates=True)  # type: ignore[arg-type]
    with pytest.raises(PlannerError):
        _make_grid(apical=(float("nan"),))

    # AI / agent actors rejected everywhere
    for ai_name in ("ai", "agent-neon", "Claude", "gemini", ""):
        with pytest.raises(PlannerError):
            CatalogMetadata("id", "v1", approved_by=ai_name, source="s")
        with pytest.raises(PlannerError):
            MeasurementConfig("v1", approved_by=ai_name, min_wall_mm=1.5, error_budget_mm=1.0)
        with pytest.raises(PlannerError):
            GraftScenario(graft_type="gbr", indicated_by=ai_name, target_bone=None)

    # Mandible (FDI 46) with sinus_lift_lateral -> PlannerError
    with pytest.raises(PlannerError, match="Mâu thuẫn giải phẫu"):
        plan_candidates(
            PlannerInput(
                case_ref="IVN-MAND-SINUS",
                volume=vol,
                masks=AnatomyMasks(bone=r46_phantom["bone_lm"]),
                prosthetic=r46_phantom["prosthetic"],
                catalog=r46_phantom["catalog"],
                catalog_meta=_make_catalog_meta(),
                config=PlannerConfig(search_grid=_make_grid(), measurement=_make_measurement_cfg()),
                graft_scenarios=(
                    GraftScenario(graft_type="sinus_lift_lateral", indicated_by=SYNTH_REVIEWER, target_bone=None),
                ),
            )
        )

    # Combinatorial overflow -> PlannerError before allocating candidates
    with pytest.raises(PlannerError, match="max_candidates"):
        plan_candidates(
            PlannerInput(
                case_ref="IVN-OVERFLOW",
                volume=vol,
                masks=AnatomyMasks(bone=r46_phantom["bone_lm"]),
                prosthetic=r46_phantom["prosthetic"],
                catalog=r46_phantom["catalog"],  # 8 items
                catalog_meta=_make_catalog_meta(),
                config=PlannerConfig(
                    search_grid=_make_grid(apical=(-1.0, 0.0, 1.0), max_candidates=10),  # 8 * 3 = 24 > 10
                    measurement=_make_measurement_cfg(),
                ),
            )
        )

    # Expired price catalog -> CostError
    with pytest.raises(CostError, match="hết hạn"):
        plan_candidates(
            PlannerInput(
                case_ref="IVN-EXPIRED-PRICE",
                volume=vol,
                masks=AnatomyMasks(bone=r46_phantom["bone_lm"]),
                prosthetic=r46_phantom["prosthetic"],
                catalog=r46_phantom["catalog"],
                catalog_meta=_make_catalog_meta(),
                config=PlannerConfig(
                    search_grid=_make_grid(catalog_subset_refs=("SYNTH-4.0x10.0",)),
                    measurement=_make_measurement_cfg(),
                    cost_inputs=CostInputs(
                        price_catalog=_make_price_catalog(valid_to="2026-01-31"),
                        today_iso="2026-06-15",
                    ),
                ),
            )
        )

    # Valid GraftScenario with target_bone=None -> planned_graft_volume_mm3 is None & cost is None
    cands_no_tgt = plan_candidates(
        PlannerInput(
            case_ref="IVN-GRAFT-NONE-TGT",
            volume=vol,
            masks=AnatomyMasks(bone=r46_phantom["bone_lm"], mandibular_canal=r46_phantom["canal_lm"]),
            prosthetic=r46_phantom["prosthetic"],
            catalog=r46_phantom["catalog"],
            catalog_meta=_make_catalog_meta(),
            config=PlannerConfig(
                search_grid=_make_grid(catalog_subset_refs=("SYNTH-4.0x10.0",)),
                measurement=_make_measurement_cfg(),
                cost_inputs=CostInputs(price_catalog=_make_price_catalog(), today_iso="2026-06-15"),
                include_non_graft_baseline=False,
            ),
            graft_scenarios=(
                GraftScenario(graft_type="gbr", indicated_by=SYNTH_REVIEWER, target_bone=None),
            ),
        )
    )
    assert len(cands_no_tgt) == 1
    assert cands_no_tgt[0].plan.graft_volume_mm3 is None
    assert cands_no_tgt[0].metrics["planned_graft_volume_mm3"] is None
    assert cands_no_tgt[0].metrics["estimated_cost_vnd"] is None
    assert cands_no_tgt[0].metrics["cost_has_uncertain_components"] is None


# ---------------------------------------------------------------------------
# Group 4 — Determinism, Decision Engine + KB Integration, LPS Orientation, Memory
# ---------------------------------------------------------------------------

def test_deterministic_reproducibility_and_decision_engine_kb_integration(r46_phantom, tmp_path):
    """TC-INV-02 & TC-INV-04: bit-identical determinism + seamless ivn.decision.decide + KnowledgeBase."""
    gbr = GraftScenario(
        graft_type="gbr",
        indicated_by=SYNTH_REVIEWER,
        target_bone=r46_phantom["target_occ_map"],
    )
    inp = PlannerInput(
        case_ref="IVN-SYNTH-E2E-01",
        volume=r46_phantom["vol"],
        masks=AnatomyMasks(bone=r46_phantom["bone_lm"], mandibular_canal=r46_phantom["canal_lm"]),
        prosthetic=r46_phantom["prosthetic"],
        catalog=r46_phantom["catalog"],
        catalog_meta=_make_catalog_meta(),
        config=PlannerConfig(
            search_grid=_make_grid(
                apical=(0.0, 20.0),  # 0.0 in FOV, 20.0 out of FOV
                tilts=(0.0, 10.0),
                azimuths=(0.0, 180.0),
                catalog_subset_refs=("SYNTH-3.0x10.0", "SYNTH-4.0x6.0", "SYNTH-4.0x10.0"),
            ),
            measurement=_make_measurement_cfg(),
            cost_inputs=CostInputs(
                price_catalog=_make_price_catalog(),
                today_iso="2026-06-15",
                base_items=("abutment_std", "crown_zirconia"),
                graft_items_by_type={"gbr": ("gbr_membrane",)},
            ),
        ),
        graft_scenarios=(gbr,),
    )

    out1 = plan_candidates(inp)
    out2 = plan_candidates(inp)
    assert [c.to_dict() for c in out1] == [c.to_dict() for c in out2]
    assert len({c.id for c in out1}) == len(out1)

    # Strict JSON serialization (no NaN/Inf).
    json.dumps([c.to_dict() for c in out1], allow_nan=False)

    # Decision Engine integration using SYNTHETIC-REVIEWER-1 (A7-01F compatible!).
    dec_cfg = DecisionConfig(
        version="DEC-SYNTH-1",
        approved_by=SYNTH_REVIEWER,
        constraints=(
            Constraint("C-CANAL", "clearance_canal_effective_mm", ">=", 2.0, source="SYNTHETIC-TEST"),
            Constraint("C-WALL", "min_bone_wall_mm", ">=", 0.4, source="SYNTHETIC-TEST"),
            Constraint("C-CAT", "in_catalog", "==", True, source="SYNTHETIC-TEST"),
        ),
        objectives=(
            Objective("estimated_cost_vnd", "min", "Chi phí (VND)"),
            Objective("intervention_level", "min", "Mức can thiệp"),
            Objective("prosthetic_angle_deg", "min", "Độ lệch trục"),
            Objective("clearance_canal_effective_mm", "max", "Khoảng cách ống TK"),
        ),
    )
    result = decide(out1, dec_cfg)
    assert not result.no_feasible
    assert len(result.pareto) >= 1
    # All out-of-FOV candidates must be fail-closed rejected with "không tính được".
    oofov_cands = [c for c in out1 if c.metrics["clearance_canal_effective_mm"] is None]
    assert len(oofov_cands) > 0
    for c in oofov_cands:
        assert c.id in result.rejected
        assert any("không tính được" in reason for reason in result.rejected[c.id])

    # Non-graft Ø4.0x10.0 has wall ≈ 0.0 < 0.4 -> rejected; GBR Ø4.0x10.0 has augmented wall >= 1.5 -> feasible!
    none_4x10 = [c for c in out1 if c.plan.catalog_ref == "SYNTH-4.0x10.0" and c.plan.graft_type == "none" and c.metrics["platform_offset_mm"] == 0.0 and c.metrics["prosthetic_angle_deg"] == 0.0][0]
    gbr_4x10 = [c for c in out1 if c.plan.catalog_ref == "SYNTH-4.0x10.0" and c.plan.graft_type == "gbr" and c.metrics["platform_offset_mm"] == 0.0 and c.metrics["prosthetic_angle_deg"] == 0.0][0]
    assert none_4x10.id in result.rejected
    assert gbr_4x10.id in result.presented

    # Seamless KnowledgeBase proposal recording + hash chain verify.
    kb = KnowledgeBase(tmp_path / "kb.jsonl")
    rid = kb.record_proposal(
        case_ref=inp.case_ref,
        site_fdi=inp.prosthetic.site_fdi,
        candidates=out1,
        result=result,
        config=dec_cfg,
    )
    assert rid
    kb.verify()


def test_lps_flipped_acquisition_orientation_invariance(r46_phantom, tmp_path):
    """TC-INV-03: flipped DICOM row_dir=(-1,0,0), col_dir=(0,1,0) gives identical IDs and matching metrics."""
    P.write_phantom(tmp_path, row_dir=(-1, 0, 0), col_dir=(0, 1, 0), noise_sd=0.0, seed=0)
    vol_flip = load_series(tmp_path)
    # Derive masks from the ingested DICOM voxels (matching pipeline.py) to avoid 1e-14 DS roundtrip jitter at z=-21.0.
    canal_flip_arr = (vol_flip.data > 150.0) & (vol_flip.data < 450.0)
    bone_flip_arr = (vol_flip.data > 800.0) | canal_flip_arr
    bone_flip = LabelMap.from_volume(bone_flip_arr, vol_flip)
    canal_flip = LabelMap.from_volume(canal_flip_arr, vol_flip)

    grid = _make_grid(
        bl=(0.0, 0.5),
        tilts=(0.0, 10.0),
        azimuths=(0.0,),
        catalog_subset_refs=("SYNTH-3.0x10.0", "SYNTH-4.0x10.0"),
    )
    cands_std = plan_candidates(
        PlannerInput(
            case_ref="IVN-ORIENT-STD",
            volume=r46_phantom["vol"],
            masks=AnatomyMasks(bone=r46_phantom["bone_lm"], mandibular_canal=r46_phantom["canal_lm"]),
            prosthetic=r46_phantom["prosthetic"],
            catalog=r46_phantom["catalog"],
            catalog_meta=_make_catalog_meta(),
            config=PlannerConfig(search_grid=grid, measurement=_make_measurement_cfg()),
        )
    )
    cands_flip = plan_candidates(
        PlannerInput(
            case_ref="IVN-ORIENT-FLIP",
            volume=vol_flip,
            masks=AnatomyMasks(bone=bone_flip, mandibular_canal=canal_flip),
            prosthetic=r46_phantom["prosthetic"],
            catalog=r46_phantom["catalog"],
            catalog_meta=_make_catalog_meta(),
            config=PlannerConfig(search_grid=grid, measurement=_make_measurement_cfg()),
        )
    )
    assert [c.id for c in cands_std] == [c.id for c in cands_flip]
    for a, b in zip(cands_std, cands_flip):
        assert a.metrics["clearance_canal_mm"] == pytest.approx(b.metrics["clearance_canal_mm"], abs=0.2)
        assert a.metrics["buccal_wall_mm"] == pytest.approx(b.metrics["buccal_wall_mm"], abs=0.2)
        assert a.metrics["lingual_wall_mm"] == pytest.approx(b.metrics["lingual_wall_mm"], abs=0.2)
        assert a.metrics["min_ridge_width_mm"] == pytest.approx(b.metrics["min_ridge_width_mm"], abs=0.2)
        assert a.metrics["prosthetic_angle_deg"] == pytest.approx(b.metrics["prosthetic_angle_deg"], abs=1e-6)


def test_far_risk_structure_outside_roi_padding_matches_exact_edt(r46_phantom):
    """ROI boundary safety: risk structure outside tight roi_padding_mm still yields exact full-volume clearance."""
    vol = r46_phantom["vol"]
    # Place a small root marker far away (y=+15 mm) while using a tight roi_padding_mm=4.0 and width_max_half_mm=6.0.
    x, y, z = P.voxel_world(vol.affine, vol.data.shape)
    far_root = (x ** 2 + (y - 15.0) ** 2 <= 1.5 ** 2) & (z >= -32.0) & (z <= -22.0)
    far_root_lm = LabelMap.from_volume(far_root, vol)

    tight_meas = MeasurementConfig(
        config_version="MEAS-TIGHT",
        approved_by=SYNTH_REVIEWER,
        min_wall_mm=SYNTH_MIN_WALL_MM,
        error_budget_mm=SYNTH_ERROR_BUDGET_MM,
        width_max_half_mm=6.0,
        roi_padding_mm=4.0,
    )
    inp = PlannerInput(
        case_ref="IVN-FAR-STRUCT",
        volume=vol,
        masks=AnatomyMasks(
            bone=r46_phantom["bone_lm"],
            mandibular_canal=r46_phantom["canal_lm"],
            adjacent_roots=far_root_lm,
        ),
        prosthetic=r46_phantom["prosthetic"],
        catalog=r46_phantom["catalog"],
        catalog_meta=_make_catalog_meta(),
        config=PlannerConfig(
            search_grid=_make_grid(catalog_subset_refs=("SYNTH-4.0x10.0",)),
            measurement=tight_meas,
        ),
    )
    cands = plan_candidates(inp)
    ref_imp = Implant(entry_lps=(0.0, 0.0, P.CREST_Z), apex_lps=(0.0, 0.0, P.CREST_Z - 10.0), diameter_mm=4.0)
    ref_clr = clearance_to_structure(
        ref_imp, far_root_lm, vol, error_budget_mm=SYNTH_ERROR_BUDGET_MM, structure_name="adjacent_roots"
    )
    # Must match full-volume EDT exactly (NOT None and NOT truncated to ROI edge!).
    assert cands[0].metrics["clearance_root_mm"] == pytest.approx(ref_clr["value_mm"], abs=1e-6)
    assert cands[0].metrics["clearance_root_mm"] == pytest.approx(15.0 - 1.5 - 2.0, abs=0.4)


def test_roi_edt_memory_stays_bounded_on_large_sparse_volume():
    """TC-INV-05: ROI-cropped EDT avoids allocating full-volume float64 arrays on large CBCT grids."""
    # 320 x 320 x 320 ≈ 32.8M voxels -> a SINGLE full-volume float64 array is 262 MB (and full EDT peaks > 1.5 GB).
    # ROI-cropped planner must stay far below 1 full-volume float64 array (< 100 MB peak, well under 256 MB budget).
    shape = (320, 320, 320)
    spacing = (0.4, 0.4, 0.4)
    affine = np.eye(4, dtype=np.float64)
    affine[0, 0], affine[1, 1], affine[2, 2] = spacing
    affine[:3, 3] = [-64.0, -64.0, -64.0]

    # Sparse int16 dummy volume + local bone/canal masks near center (0, 0, 0).
    vol = Volume(
        data=np.zeros(shape, dtype=np.int16),
        affine=affine,
        spacing=spacing,
        series_uid="SYNTH-BIG-ROI-MEM",
        provenance={"frame": "CBCT_LPS"},
    )
    bone = np.zeros(shape, dtype=bool)
    canal = np.zeros(shape, dtype=bool)
    # Center is at index (160, 160, 160) -> LPS (0, 0, 0).
    # Bone block: x in [-4, 4] (150..170), y in [-6, 6] (145..175), z in [-20, 0] (110..160).
    bone[110:161, 145:176, 150:171] = True
    # Canal at z ≈ -16 (k=118..122), x ≈ 0 (i=158..162).
    canal[118:123, 145:176, 158:163] = True

    bone_lm = LabelMap(bone, affine)
    canal_lm = LabelMap(canal, affine)
    prosthetic = ProstheticTarget(
        site_fdi=46,
        ideal_platform_lps=(0.0, 0.0, -0.4),
        ideal_axis_lps=(0.0, 0.0, -1.0),
        buccolingual_dir_lps=(1.0, 0.0, 0.0),
    )
    catalog = load_catalog(SYNTHETIC_CATALOG_PATH)
    inp = PlannerInput(
        case_ref="IVN-MEM-CHECK",
        volume=vol,
        masks=AnatomyMasks(bone=bone_lm, mandibular_canal=canal_lm),
        prosthetic=prosthetic,
        catalog=catalog,
        catalog_meta=_make_catalog_meta(),
        config=PlannerConfig(
            search_grid=_make_grid(
                apical=(0.0, 1.0),
                bl=(-0.5, 0.0, 0.5),
                tilts=(0.0, 10.0),
                azimuths=(0.0, 180.0),
                catalog_subset_refs=("SYNTH-3.0x10.0", "SYNTH-4.0x8.5", "SYNTH-4.0x10.0"),
            ),
            measurement=_make_measurement_cfg(roi_padding_mm=10.0),
        ),
    )

    tracemalloc.start()
    try:
        out = plan_with_diagnostics(inp)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert len(out.candidates) == 54  # 2 * 3 * 3 poses * 3 catalog items
    lo, hi = out.roi_bbox_ijk
    roi_voxels = (hi[0] - lo[0]) * (hi[1] - lo[1]) * (hi[2] - lo[2])
    full_voxels = shape[0] * shape[1] * shape[2]
    full_float64_bytes = full_voxels * 8
    assert roi_voxels < 0.05 * full_voxels
    assert peak_bytes < 0.4 * full_float64_bytes, (
        f"Peak memory {peak_bytes / (1024 * 1024):.1f} MB should be << full float64 {full_float64_bytes / (1024 * 1024):.1f} MB"
    )
    assert peak_bytes < 100 * 1024 * 1024, f"Peak memory too high: {peak_bytes / (1024 * 1024):.1f} MB"


def test_crown_mesh_qc_spec_catalog_protocol_and_cost_missing_key(r46_phantom):
    """Crown mesh QC, SPEC-style CatalogItemLike protocol, missing price key -> None, and ROI-clipped GBR."""
    vol = r46_phantom["vol"]

    # Valid closed tetrahedron crown mesh (10 mm extent) -> accepted.
    verts = np.array([[0.0, 0.0, -21.0], [10.0, 0.0, -21.0], [5.0, 8.0, -21.0], [5.0, 3.0, -13.0]], dtype=float)
    faces = np.array([[0, 1, 2], [0, 1, 3], [1, 2, 3], [2, 0, 3]], dtype=np.int64)
    target_ok = ProstheticTarget(
        site_fdi=46,
        ideal_platform_lps=(0.0, 0.0, P.CREST_Z),
        ideal_axis_lps=(0.0, 0.0, -1.0),
        buccolingual_dir_lps=(1.0, 0.0, 0.0),
        crown_id="CROWN-REV-1",
        registration_transform_id="REG-REV-1",
        crown_vertices_lps=verts,
        crown_faces=faces,
    )
    assert target_ok.crown_id == "CROWN-REV-1"

    # Degenerate crown mesh or NaN vertices or mismatched vertices/faces -> PlannerError.
    bad_verts = verts.copy()
    bad_verts[0, 0] = float("nan")
    with pytest.raises(PlannerError, match="mão ảo"):
        ProstheticTarget(46, (0.0, 0.0, -21.0), (0.0, 0.0, -1.0), (1.0, 0.0, 0.0), crown_vertices_lps=bad_verts, crown_faces=faces)
    with pytest.raises(PlannerError, match="cùng được cung cấp"):
        ProstheticTarget(46, (0.0, 0.0, -21.0), (0.0, 0.0, -1.0), (1.0, 0.0, 0.0), crown_vertices_lps=verts, crown_faces=None)

    # SPEC-style CatalogItemLike (using catalog_ref / brand / implant_kind / price_item_key).
    spec_item = SimpleNamespace(
        catalog_ref="SPEC-4.0x10.0",
        brand="SPEC_BRAND",
        model="SPEC_MODEL",
        implant_kind="standard",
        diameter_mm=4.0,
        length_mm=10.0,
        platform_diameter_mm=4.0,
        price_item_key="MISSING_PRICE_KEY",
    )
    # Also verify raw float occupancy ndarray WITH explicit target_bone_affine + ROI mask works with 0 warnings.
    x, y, z = P.voxel_world(vol.affine, vol.data.shape)
    half_roi = LabelMap.from_volume(y >= 0.0, vol)
    gbr_half = GraftScenario(
        graft_type="gbr",
        indicated_by=SYNTH_REVIEWER,
        target_bone=r46_phantom["target_occ"],
        roi=half_roi,
        target_bone_affine=vol.affine.copy(),
    )
    cands = plan_candidates(
        PlannerInput(
            case_ref="IVN-SPEC-PROTO",
            volume=vol,
            masks=AnatomyMasks(bone=r46_phantom["bone_lm"], mandibular_canal=r46_phantom["canal_lm"]),
            prosthetic=target_ok,
            catalog=[spec_item],  # type: ignore[list-item]
            catalog_meta=_make_catalog_meta(),
            config=PlannerConfig(
                search_grid=_make_grid(),
                measurement=_make_measurement_cfg(),
                cost_inputs=CostInputs(price_catalog=_make_price_catalog(), today_iso="2026-06-15"),
            ),
            graft_scenarios=(gbr_half,),
        )
    )
    assert len(cands) == 2
    # Missing price key -> fail-closed None (never 0!).
    assert cands[0].metrics["estimated_cost_vnd"] is None
    assert cands[0].metrics["cost_has_uncertain_components"] is None
    # Half-ROI (y >= 0) halves the symmetric 72 mm³ augmentation volume to ~36 mm³.
    assert cands[1].metrics["planned_graft_volume_mm3"] == pytest.approx(36.0, rel=0.10)

    # Bare ndarray target_bone WITHOUT target_bone_affine -> PlannerError.
    with pytest.raises(PlannerError, match="affine"):
        plan_candidates(
            PlannerInput(
                case_ref="IVN-BARE-TGT",
                volume=vol,
                masks=AnatomyMasks(bone=r46_phantom["bone_lm"]),
                prosthetic=target_ok,
                catalog=r46_phantom["catalog"],
                catalog_meta=_make_catalog_meta(),
                config=PlannerConfig(search_grid=_make_grid(), measurement=_make_measurement_cfg()),
                graft_scenarios=(
                    GraftScenario(graft_type="gbr", indicated_by=SYNTH_REVIEWER, target_bone=r46_phantom["target_occ"]),
                ),
            )
        )


def test_additional_fail_closed_edge_cases(r46_phantom, r16_phantom):
    """PII case_ref, invalid FDI, empty scenarios, duplicate catalog ref, crestal sinus lift auto-elevation."""
    vol = r46_phantom["vol"]

    # PII / invalid case_ref -> PlannerError
    with pytest.raises(PlannerError, match="case_ref"):
        PlannerInput(
            case_ref="Nguyen Van A",
            volume=vol,
            masks=AnatomyMasks(bone=r46_phantom["bone_lm"]),
            prosthetic=r46_phantom["prosthetic"],
            catalog=r46_phantom["catalog"],
            catalog_meta=_make_catalog_meta(),
            config=PlannerConfig(search_grid=_make_grid(), measurement=_make_measurement_cfg()),
        )

    # Invalid FDI tooth numbers -> PlannerError
    for bad_fdi in (0, 19, 29, 51, -46, True):
        with pytest.raises(PlannerError):
            ProstheticTarget(bad_fdi, (0.0, 0.0, -21.0), (0.0, 0.0, -1.0), (1.0, 0.0, 0.0))  # type: ignore[arg-type]

    # No scenarios at all -> PlannerError
    with pytest.raises(PlannerError, match="kịch bản"):
        plan_candidates(
            PlannerInput(
                case_ref="IVN-NO-SCEN",
                volume=vol,
                masks=AnatomyMasks(bone=r46_phantom["bone_lm"]),
                prosthetic=r46_phantom["prosthetic"],
                catalog=r46_phantom["catalog"],
                catalog_meta=_make_catalog_meta(),
                config=PlannerConfig(
                    search_grid=_make_grid(),
                    measurement=_make_measurement_cfg(),
                    include_non_graft_baseline=False,
                ),
            )
        )

    # Duplicate catalog ref -> PlannerError
    item_dup = r46_phantom["catalog"][0]
    with pytest.raises(PlannerError, match="trùng"):
        plan_candidates(
            PlannerInput(
                case_ref="IVN-DUP-REF",
                volume=vol,
                masks=AnatomyMasks(bone=r46_phantom["bone_lm"]),
                prosthetic=r46_phantom["prosthetic"],
                catalog=[item_dup, item_dup],
                catalog_meta=_make_catalog_meta(),
                config=PlannerConfig(search_grid=_make_grid(), measurement=_make_measurement_cfg()),
            )
        )

    # Crestal sinus lift without explicit planned_sinus_elevation_mm:
    # (a) with sinus mask -> delegates to ivn.sinus.implant_sinus_protrusion_mm:
    #     platform at z=5.3 (0.3 mm subcrestal) + L=10.0 -> apex z=15.3 -> ~5.3 mm past floor z=10.0;
    # (b) without sinus mask -> fail closed sinus_lift_mm is None!
    from ivn.sinus import implant_sinus_protrusion_mm, residual_bone_height

    prosthetic_r16 = ProstheticTarget(16, (0.0, 0.0, 5.3), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0))
    sc_crestal = GraftScenario(
        graft_type="sinus_lift_crestal",
        indicated_by=SYNTH_REVIEWER,
        target_bone=None,
        planned_sinus_elevation_mm=None,
    )
    cands_with_sinus = plan_candidates(
        PlannerInput(
            case_ref="IVN-R16-CRESTAL",
            volume=r16_phantom["vol"],
            masks=AnatomyMasks(bone=r16_phantom["bone_lm"], maxillary_sinus=r16_phantom["cavity_lm"]),
            prosthetic=prosthetic_r16,
            catalog=r46_phantom["catalog"],
            catalog_meta=_make_catalog_meta(),
            config=PlannerConfig(
                search_grid=_make_grid(catalog_subset_refs=("SYNTH-4.0x10.0",)),
                measurement=_make_measurement_cfg(),
                include_non_graft_baseline=False,
            ),
            graft_scenarios=(sc_crestal,),
        )
    )
    ref_rbh = residual_bone_height(
        r16_phantom["bone_lm"],
        r16_phantom["cavity_lm"],
        r16_phantom["vol"],
        site_lps=(0.0, 0.0, 5.3),
        axis_lps=(0.0, 0.0, 1.0),
        error_budget_mm=SYNTH_ERROR_BUDGET_MM,
    )
    ref_prot = implant_sinus_protrusion_mm(ref_rbh, (0.0, 0.0, 5.3), (0.0, 0.0, 1.0), 10.0)
    assert cands_with_sinus[0].metrics["intervention_level"] == 1
    assert cands_with_sinus[0].metrics["sinus_lift_mm"] == pytest.approx(5.3, abs=0.4)
    assert ref_prot - 1e-9 <= cands_with_sinus[0].metrics["sinus_lift_mm"] <= ref_prot + 2.0 * _K11B_SPN + 1e-6  # Lead K11b 2026-12-10: một chiều, cận bảo thủ

    cands_no_sinus = plan_candidates(
        PlannerInput(
            case_ref="IVN-R16-CRESTAL-NOSINUS",
            volume=r16_phantom["vol"],
            masks=AnatomyMasks(bone=r16_phantom["bone_lm"], maxillary_sinus=None),
            prosthetic=prosthetic_r16,
            catalog=r46_phantom["catalog"],
            catalog_meta=_make_catalog_meta(),
            config=PlannerConfig(
                search_grid=_make_grid(catalog_subset_refs=("SYNTH-4.0x10.0",)),
                measurement=_make_measurement_cfg(),
                include_non_graft_baseline=False,
            ),
            graft_scenarios=(sc_crestal,),
        )
    )
    assert cands_no_sinus[0].metrics["residual_bone_height_mm"] is None
    assert cands_no_sinus[0].metrics["sinus_lift_mm"] is None


def test_r16_subcrestal_sinus_lift_protrusion_vertical_and_oblique(r16_phantom):
    """A7-03c: 1.0 mm subcrestal shift increases planner sinus_lift_mm by exact +1.0 mm (vertical & 15 deg)."""
    from ivn.sinus import implant_sinus_protrusion_mm, residual_bone_height

    vol = r16_phantom["vol"]
    bone_lm = r16_phantom["bone_lm"]
    air_lm = r16_phantom["air_lm"]
    meas = _make_measurement_cfg()
    sc_crestal = GraftScenario(
        graft_type="sinus_lift_crestal",
        indicated_by=SYNTH_REVIEWER,
        target_bone=None,
        planned_sinus_elevation_mm=None,
    )
    cat = [
        CatalogItem("SYNTHETIC_MFG", "SYNTH-Max", "SYNTH-4.0x10.0", 4.0, 10.0, "standard", "SYNTH-RP-4.0"),
        CatalogItem("SYNTHETIC_MFG", "SYNTH-Max", "SYNTH-4.0x3.5", 4.0, 3.5, "short", "SYNTH-RP-4.0"),
    ]
    th = math.radians(15.0)
    axes = (
        ("vertical", (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)),
        ("oblique15", (math.sin(th), 0.0, math.cos(th)), (0.0, 1.0, 0.0)),
    )
    for tag, axis, bl_dir in axes:
        cands = plan_candidates(
            PlannerInput(
                case_ref=f"IVN-SUBCREST-{tag}",
                volume=vol,
                masks=AnatomyMasks(bone=bone_lm, maxillary_sinus=air_lm),
                prosthetic=ProstheticTarget(16, PS.SITE_LPS, axis, bl_dir),
                catalog=cat,
                catalog_meta=_make_catalog_meta(),
                config=PlannerConfig(
                    search_grid=_make_grid(apical=(0.0, 1.0), tilts=(0.0,), azimuths=()),
                    measurement=meas,
                    include_non_graft_baseline=False,
                ),
                graft_scenarios=(sc_crestal,),
            )
        )
        c_crest = next(
            c for c in cands
            if c.plan.catalog_ref == "SYNTH-4.0x10.0"
            and c.metrics["platform_offset_mm"] == pytest.approx(0.0, abs=1e-6)
        )
        c_sub = next(
            c for c in cands
            if c.plan.catalog_ref == "SYNTH-4.0x10.0"
            and c.metrics["platform_offset_mm"] == pytest.approx(1.0, abs=1e-6)
        )

        # Anatomical RBH stays constant while subcrestal placement increases sinus_lift_mm by exact +1.0 mm.
        assert c_crest.metrics["residual_bone_height_mm"] == pytest.approx(
            c_sub.metrics["residual_bone_height_mm"], abs=1e-9
        )
        # # Lead K11b 2026-12-10: một chiều, cận bảo thủ: oblique crestal pose may get the fail-closed full-length bound L
        if c_crest.metrics["sinus_lift_mm"] < c_crest.plan.length_mm - 1e-9:
            assert c_sub.metrics["sinus_lift_mm"] - c_crest.metrics["sinus_lift_mm"] == pytest.approx(
                1.0, abs=1e-9
            )
        else:
            assert c_crest.metrics["sinus_lift_mm"] == pytest.approx(c_crest.plan.length_mm, abs=1e-6)
        for cand in (c_crest, c_sub):
            ref_rbh = residual_bone_height(
                bone_lm,
                air_lm,
                vol,
                site_lps=cand.plan.platform_lps,
                axis_lps=cand.plan.axis_lps,
                error_budget_mm=meas.error_budget_mm,
                step_mm=meas.width_step_mm,
            )
            ref_prot = implant_sinus_protrusion_mm(
                ref_rbh, cand.plan.platform_lps, cand.plan.axis_lps, cand.plan.length_mm
            )
            _v = cand.metrics["sinus_lift_mm"]  # Lead K11b 2026-12-10: một chiều, cận bảo thủ
            # oblique pose on the flat crest may get the fail-closed full length (K11b F4)
            assert ref_prot - 1e-9 <= _v and (
                _v <= ref_prot + 2.0 * _K11B_SPN + 1e-6 or _v == pytest.approx(cand.plan.length_mm, abs=1e-6)
            )

        # Short implant (L=3.5 < RBH~5.0) at crest: zero protrusion when the pose is vertical;
        # an oblique pose on the flat crest gets the fail-closed full-length bound (K11b F4).
        # Lead K11b 2026-12-10: một chiều, cận bảo thủ
        for c_short_crest in (
            c for c in cands
            if c.plan.catalog_ref == "SYNTH-4.0x3.5"
            and c.metrics["platform_offset_mm"] == pytest.approx(0.0, abs=1e-6)
        ):
            v = c_short_crest.metrics["sinus_lift_mm"]
            assert 0.0 <= v <= c_short_crest.plan.length_mm + 1e-9
            if abs(c_short_crest.plan.axis_lps[2] - 1.0) < 1e-9:
                assert v == 0.0


# ---------------------------------------------------------------------------
# Group 5 — ivn.geom.batch Direct Equivalence & CroppedOccupancy Integration
# ---------------------------------------------------------------------------

def test_batch_clearance_evaluator_matches_core_across_diverse_poses(r46_phantom):
    """ivn.geom.batch.BatchClearanceEvaluator must match clearance_to_structure within ±1e-6 mm across all paths."""
    vol = r46_phantom["vol"]
    canal_lm = r46_phantom["canal_lm"]
    nk, nj, ni = vol.data.shape

    # Build a structure combining the canal + a tiny interior speck inside (0, 0, -26) + a far speck at y=+15.
    x, y, z = P.voxel_world(vol.affine, vol.data.shape)
    speck_mask = canal_lm.data.copy()
    c_ijk = np.rint(vol.lps_to_index([[0.0, 0.0, -26.0]])[0]).astype(int)
    speck_mask[
        c_ijk[2] - 1 : c_ijk[2] + 2,
        c_ijk[1] - 1 : c_ijk[1] + 2,
        c_ijk[0] - 1 : c_ijk[0] + 2,
    ] = True
    speck_lm = LabelMap.from_volume(speck_mask, vol)

    far_only = (x ** 2 + (y - 15.0) ** 2 <= 1.5 ** 2) & (z >= -32.0) & (z <= -22.0)
    far_lm = LabelMap.from_volume(far_only, vol)

    # 1. Diverse randomized poses (vertical, tilted, colliding, short 3.5 mm edge-case length, shifted).
    rng = np.random.default_rng(20261209)
    implants: list[Implant] = [
        Implant((0.0, 0.0, P.CREST_Z), (0.0, 0.0, P.CREST_Z - 10.0), 4.0, "SYNTH-4.0x10.0"),
        Implant((0.0, 0.0, P.CREST_Z), (0.0, 0.0, P.CREST_Z - 3.5), 4.0, "SYNTH-4.0x3.5"),
        Implant((0.0, 0.0, P.CREST_Z - 7.0), (0.0, 0.0, P.CREST_Z - 17.0), 4.0, "SYNTH-4.0x10.0"),  # canal collision
    ]
    for _ in range(25):
        px = float(rng.uniform(-3.0, 3.0))
        py = float(rng.uniform(-4.0, 4.0))
        pz = float(rng.uniform(P.CREST_Z - 6.0, P.CREST_Z + 1.0))
        theta = math.radians(float(rng.uniform(0.0, 22.0)))
        phi = math.radians(float(rng.uniform(0.0, 360.0)))
        ax = np.array([math.sin(theta) * math.cos(phi), math.sin(theta) * math.sin(phi), -math.cos(theta)])
        ax = ax / float(np.linalg.norm(ax))
        length = float(rng.choice([3.5, 6.0, 8.5, 10.0]))
        diam = float(rng.choice([3.0, 3.5, 4.0, 4.5]))
        entry = (px, py, pz)
        apex = (px + float(ax[0]) * length, py + float(ax[1]) * length, pz + float(ax[2]) * length)
        implants.append(Implant(entry, apex, diam, f"SYNTH-{diam}x{length}"))

    # Full-volume ROI (batch EDT active), tight cropped ROI (triggers wall-gap fallback), and max_edt_voxels=0 fallback.
    full_roi = ((0, 0, 0), (ni, nj, nk))
    mid_i, mid_j, mid_k = ni // 2, nj // 2, nk // 2
    tight_roi = ((max(0, mid_i - 18), max(0, mid_j - 18), max(0, mid_k - 22)), (min(ni, mid_i + 18), min(nj, mid_j + 18), min(nk, mid_k + 22)))

    eval_canal_full = BatchClearanceEvaluator(canal_lm, vol, full_roi, structure_name="mandibular_canal")
    eval_canal_tight = BatchClearanceEvaluator(canal_lm, vol, tight_roi, structure_name="mandibular_canal")
    eval_canal_nofast = BatchClearanceEvaluator(canal_lm, vol, full_roi, structure_name="mandibular_canal", max_edt_voxels=0)
    eval_speck = BatchClearanceEvaluator(speck_lm, vol, full_roi, structure_name="speck_test")
    eval_far_tight = BatchClearanceEvaluator(far_lm, vol, tight_roi, structure_name="far_root")

    assert eval_canal_full.uses_batch_edt is True
    assert eval_canal_nofast.uses_batch_edt is False
    assert eval_speck.uses_batch_edt is True

    for imp in implants:
        ref = clearance_to_structure(
            imp, canal_lm, vol, error_budget_mm=SYNTH_ERROR_BUDGET_MM, structure_name="mandibular_canal"
        )
        for ev in (eval_canal_full, eval_canal_tight, eval_canal_nofast):
            got = ev.measure(imp, error_budget_mm=SYNTH_ERROR_BUDGET_MM)
            assert got["value_mm"] == pytest.approx(ref["value_mm"], abs=1e-6)
            assert got["value_after_budget_mm"] == pytest.approx(ref["value_after_budget_mm"], abs=1e-6)
            assert got["collision"] is ref["collision"]
            assert got["interior_overlap"] is ref["interior_overlap"]
            assert got["contact_within_discretization"] is ref["contact_within_discretization"]
            assert got["discretization_mm"] == pytest.approx(ref["discretization_mm"], abs=1e-6)

        # Interior-overlap & far-structure fallback parity.
        ref_speck = clearance_to_structure(
            imp, speck_lm, vol, error_budget_mm=SYNTH_ERROR_BUDGET_MM, structure_name="speck_test"
        )
        got_speck = eval_speck.measure(imp, error_budget_mm=SYNTH_ERROR_BUDGET_MM)
        assert got_speck["value_mm"] == pytest.approx(ref_speck["value_mm"], abs=1e-6)
        assert got_speck["collision"] is ref_speck["collision"]
        assert got_speck["interior_overlap"] is ref_speck["interior_overlap"]

        ref_far = clearance_to_structure(
            imp, far_lm, vol, error_budget_mm=SYNTH_ERROR_BUDGET_MM, structure_name="far_root"
        )
        got_far = eval_far_tight.measure(imp, error_budget_mm=SYNTH_ERROR_BUDGET_MM)
        assert got_far["value_mm"] == pytest.approx(ref_far["value_mm"], abs=1e-6)
        assert got_far["collision"] is ref_far["collision"]

    # Fail-closed parity: empty mask, out-of-FOV implant, bare ndarray without affine, mismatched affine.
    empty_lm = LabelMap.from_volume(np.zeros_like(canal_lm.data), vol)
    eval_empty = BatchClearanceEvaluator(empty_lm, vol, full_roi, structure_name="empty_struct")
    assert eval_empty.is_empty is True
    with pytest.raises(GeometryError):
        eval_empty.measure(implants[0], error_budget_mm=SYNTH_ERROR_BUDGET_MM)

    oofov_imp = Implant((0.0, 0.0, P.CREST_Z - 20.0), (0.0, 0.0, P.CREST_Z - 30.0), 4.0)
    with pytest.raises(GeometryError):
        eval_canal_full.measure(oofov_imp, error_budget_mm=SYNTH_ERROR_BUDGET_MM)

    with pytest.raises(GeometryError):
        BatchClearanceEvaluator(canal_lm.data, vol, full_roi, structure_name="bare")
    bad_aff = vol.affine.copy()
    bad_aff[0, 3] += 0.2
    with pytest.raises(GeometryError):
        BatchClearanceEvaluator(LabelMap(canal_lm.data, bad_aff), vol, full_roi, structure_name="shifted")

    # Canonical bone_wall_profile split sum equals width_profile width_mm at each depth, and containment is in [0, 1].
    bone_lm = r46_phantom["bone_lm"]
    imp0 = implants[0]
    for dep in (0.0, 5.0, 10.0):
        prof = width_profile(bone_lm, vol, imp0, (1.0, 0.0, 0.0), [dep])
        walls = bone_wall_profile(bone_lm, vol, imp0, (1.0, 0.0, 0.0), [dep])
        assert walls[0]["axis_in_bone"] is True
        assert walls[0]["buccal_bone_mm"] + walls[0]["lingual_bone_mm"] == pytest.approx(
            prof[0]["width_mm"], abs=1e-3
        )

    ratio = surface_containment_ratio(bone_lm, vol, imp0)
    assert 0.0 <= ratio <= 1.0
    with pytest.raises(GeometryError):
        surface_containment_ratio(bone_lm, vol, oofov_imp)


def test_cropped_occupancy_target_bone_direct_delegation(r46_phantom):
    """Passing CroppedOccupancy directly from rasterize_occupancy works with exact planned_augmentation parity."""
    vol = r46_phantom["vol"]
    bone_lm = r46_phantom["bone_lm"]
    cropped_occ = rasterize_occupancy(P.graft_region_fn, vol, P.GRAFT_BBOX, supersample=5)
    target_cropped = cropped_occ.union_with(bone_lm)

    _, ref_info = planned_augmentation(target_cropped, bone_lm, vol)
    gbr = GraftScenario(
        graft_type="gbr",
        indicated_by=SYNTH_REVIEWER,
        target_bone=target_cropped,
    )
    cands = plan_candidates(
        PlannerInput(
            case_ref="IVN-CROPPED-OCC",
            volume=vol,
            masks=AnatomyMasks(bone=bone_lm, mandibular_canal=r46_phantom["canal_lm"]),
            prosthetic=r46_phantom["prosthetic"],
            catalog=r46_phantom["catalog"],
            catalog_meta=_make_catalog_meta(),
            config=PlannerConfig(
                search_grid=_make_grid(catalog_subset_refs=("SYNTH-4.0x10.0",)),
                measurement=_make_measurement_cfg(),
                include_non_graft_baseline=False,
            ),
            graft_scenarios=(gbr,),
        )
    )
    assert len(cands) == 1
    assert cands[0].metrics["planned_graft_volume_mm3"] == pytest.approx(
        ref_info["planned_volume_mm3"], abs=1e-6
    )
    assert cands[0].metrics["min_ridge_width_mm"] > 6.0


def test_empty_target_bone_fails_closed_with_provenance_reason(r46_phantom):
    """Empty target_bone (all-False LabelMap or all-zero CroppedOccupancy) -> None + explicit provenance reason."""
    vol = r46_phantom["vol"]
    bone_lm = r46_phantom["bone_lm"]
    empty_lm = LabelMap.from_volume(np.zeros_like(bone_lm.data), vol)
    empty_occ = CroppedOccupancy(
        data=np.zeros((2, 2, 2), dtype=np.float32),
        offset_kji=(0, 0, 0),
        full_shape=vol.data.shape,
        affine=vol.affine,
    )
    for tag, empty_tgt in (("LM", empty_lm), ("OCC", empty_occ)):
        out = plan_with_diagnostics(
            PlannerInput(
                case_ref=f"IVN-EMPTY-TGT-{tag}",
                volume=vol,
                masks=AnatomyMasks(bone=bone_lm, mandibular_canal=r46_phantom["canal_lm"]),
                prosthetic=r46_phantom["prosthetic"],
                catalog=r46_phantom["catalog"],
                catalog_meta=_make_catalog_meta(),
                config=PlannerConfig(
                    search_grid=_make_grid(catalog_subset_refs=("SYNTH-4.0x10.0",)),
                    measurement=_make_measurement_cfg(),
                    cost_inputs=CostInputs(price_catalog=_make_price_catalog(), today_iso="2026-06-15"),
                    include_non_graft_baseline=False,
                ),
                graft_scenarios=(
                    GraftScenario(graft_type="gbr", indicated_by=SYNTH_REVIEWER, target_bone=empty_tgt),
                ),
            )
        )
        assert len(out.candidates) == 1
        cand = out.candidates[0]
        assert cand.metrics["planned_graft_volume_mm3"] is None
        assert cand.plan.graft_volume_mm3 is None
        assert cand.metrics["estimated_cost_vnd"] is None
        aug_prov = out.provenance["augmentation_scenarios"]["gbr_0"]
        assert aug_prov["planned_volume_mm3"] is None
        assert aug_prov["fail_closed_reason"] == "target_bone_empty"
        assert isinstance(aug_prov["reason"], str) and aug_prov["reason"].strip()


def test_non_numeric_target_bone_dtypes_raise_geometry_error(r46_phantom):
    """All-zero complex128, object, and structured ndarray target_bone arrays must raise GeometryError (not None/TypeError)."""
    vol = r46_phantom["vol"]
    bone_lm = r46_phantom["bone_lm"]
    shape = vol.data.shape
    bad_arrays = (
        ("complex128", np.zeros(shape, dtype=np.complex128)),
        ("object", np.zeros(shape, dtype=object)),
        ("structured", np.zeros(shape, dtype=[("a", "f4")])),
    )
    for tag, bad_arr in bad_arrays:
        inp = PlannerInput(
            case_ref=f"IVN-BAD-DTYPE-{tag}",
            volume=vol,
            masks=AnatomyMasks(bone=bone_lm, mandibular_canal=r46_phantom["canal_lm"]),
            prosthetic=r46_phantom["prosthetic"],
            catalog=r46_phantom["catalog"],
            catalog_meta=_make_catalog_meta(),
            config=PlannerConfig(
                search_grid=_make_grid(catalog_subset_refs=("SYNTH-4.0x10.0",)),
                measurement=_make_measurement_cfg(),
                include_non_graft_baseline=False,
            ),
            graft_scenarios=(
                GraftScenario(
                    graft_type="gbr",
                    indicated_by=SYNTH_REVIEWER,
                    target_bone=bad_arr,
                    target_bone_affine=vol.affine,
                ),
            ),
        )
        with pytest.raises(GeometryError):
            plan_with_diagnostics(inp)



