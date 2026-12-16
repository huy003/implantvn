"""V2-164 P0 Follow-Up Tests — Close AUDIT-V2125 P0-02, P0-03, P2-1 & P2-2 in adapter.py & safety_link.py.

Reproduces the exact AUDIT-V2125 counterexamples on ``ivn.decision.adapter.build_candidate`` and
``ivn.safety_link.measure_safety`` plus SE(3) 1000 mm invariance, analytic FOV parity, and real
CBCT demo bundle verification (``real_lower`` / ``real_upper`` via ``get_real_bundle``).
"""
from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from typing import Optional, Sequence, Tuple

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import ivn
from ivn.canal import CanalPath
from ivn.catalog import CatalogItem, CatalogReview, HandpiecePreset, ReviewedImplant, ReviewedSleeve
from ivn.decision import Constraint, DecisionConfig, Objective, decide
from ivn.decision.adapter import (
    AdapterError,
    AdapterMeasurementConfig,
    build_candidate,
)
from ivn.decision.model import Candidate, ImplantPlan
from ivn.geom.dicom_io import Volume
from ivn.geom.grid import LabelMap
from ivn.guide import DrillKitSpec, SleeveSpec
from ivn.multi_implant import ImplantSolid
from ivn.planner import (
    AnatomyMasks,
    CatalogMetadata,
    MeasurementConfig,
    PlannerConfig,
    PlannerInput,
    ProstheticTarget,
    SearchGridConfig,
    plan_with_diagnostics,
)
from ivn.safety_link import (
    CanalSafetyConfig,
    DrillSafetyConfig,
    PairSafetyConfig,
    SafetyLinkConfig,
    SafetyLinkError,
    measure_safety,
    resolve_envelope_diameter_mm,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
REVIEWER = "SYNTHETIC-REVIEWER-1"


# =============================================================================
# Synthetic Fixtures (exact AUDIT-V2125 / XA-CORE-GEO2 geometry, zero PHI)
# =============================================================================


def _make_volume(affine: Optional[np.ndarray] = None) -> Volume:
    aff = np.diag([0.25, 0.25, 0.25, 1.0]) if affine is None else np.asarray(affine, dtype=np.float64)
    return Volume(
        data=np.zeros((101, 101, 101), dtype=np.float32),
        affine=aff,
        spacing=(0.25, 0.25, 0.25),
        series_uid="SYNTH-V2164-UID",
        provenance={"frame": "CBCT_LPS"},
    )


def _line_mask(vol: Volume, x_mm: float, z_mm: float) -> LabelMap:
    arr = np.zeros((101, 101, 101), dtype=bool)
    arr[int(round(4.0 * z_mm)), 20:61, int(round(4.0 * x_mm))] = True
    return LabelMap(arr, vol.affine)


def _bone_mask(vol: Volume) -> LabelMap:
    arr = np.zeros((101, 101, 101), dtype=bool)
    arr[:, :, 12:69] = True
    return LabelMap(arr, vol.affine)


def _adapter_cfg(
    *,
    error_budget_mm: float = 0.0,
    min_wall_mm: float = 1.0,
    bl_dir_lps: Tuple[float, float, float] = (1.0, 0.0, 0.0),
    depths_mm: Tuple[float, ...] = (0.0, 5.0, 10.0),
) -> AdapterMeasurementConfig:
    return AdapterMeasurementConfig(
        error_budget_mm=error_budget_mm,
        min_wall_mm=min_wall_mm,
        bl_dir_lps=bl_dir_lps,
        depths_mm=depths_mm,
    )


def _decide_single(
    cand: Candidate,
    constraints: Sequence[Constraint],
    objective_metric: str,
):
    cfg = DecisionConfig(
        version="V2164-TEST",
        constraints=tuple(constraints),
        objectives=(Objective(objective_metric, "max"),),
        approved_by=REVIEWER,
    )
    return decide([cand], cfg)


def _se3_transform(seed: int, t_norm: float = 1000.0) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    rot = Rotation.random(random_state=rng).as_matrix()
    t = rng.normal(size=3)
    t = t / float(np.linalg.norm(t)) * t_norm
    return rot, t


def _review_for(
    plan: ImplantPlan,
    apex_diameter_mm: float,
    *,
    sleeve: Optional[SleeveSpec] = None,
    kit: Optional[DrillKitSpec] = None,
) -> CatalogReview:
    sleeves = (
        (
            ReviewedSleeve(
                ref="S-SYNTH",
                dimensions=(
                    float(sleeve.inner_diameter_mm),
                    float(sleeve.outer_diameter_mm),
                    float(sleeve.height_mm),
                    float(sleeve.offset_mm),
                ),
                lip=None if sleeve.lip is None else (float(sleeve.lip.diameter_mm), float(sleeve.lip.height_mm)),
            ),
        )
        if sleeve is not None
        else ()
    )
    return CatalogReview(
        catalog_version="v2164-synth",
        differences=(),
        implants=(
            ReviewedImplant(
                ref=str(plan.catalog_ref),
                diameter_mm=float(plan.diameter_mm),
                apex_diameter_mm=float(apex_diameter_mm),
                length_mm=float(plan.length_mm),
            ),
        ),
        sleeves=sleeves,
        kit_ref=kit.kit_ref if kit is not None else None,
        handpiece=kit.handpiece if kit is not None else None,
    )


def _reviewed_kit(plan: ImplantPlan, drill_tip_mm: float = 3.0) -> DrillKitSpec:
    hp = HandpiecePreset("HP-SYNTH", "K-SYNTH", 19.0, 31.0, "synthetic-fixture")
    return DrillKitSpec(
        drill_tip_length_mm=drill_tip_mm,
        kit_ref="K-SYNTH",
        compatible_implant_refs=(str(plan.catalog_ref),),
        handpiece=hp,
    )


# =============================================================================
# 0. Worktree Import Hygiene & Zero Legacy Branding
# =============================================================================


def test_00_worktree_hygiene_and_zero_legacy_branding() -> None:
    assert Path(ivn.__file__).resolve().is_relative_to(_REPO_ROOT)
    forbidden = "".join(["ce", "ph", "vn"])
    for rel in ("ivn/decision/adapter.py", "ivn/safety_link.py"):
        assert forbidden not in (_REPO_ROOT / rel).read_text(encoding="utf-8").lower()
    assert forbidden not in Path(__file__).read_text(encoding="utf-8").lower()


# =============================================================================
# 1. P0-02 in ivn/decision/adapter.py: Wider-Apex Envelope (3 -> 6 mm vs M(12.5, 14.5))
# =============================================================================


def test_01_p0_02_adapter_wider_apex_hits_canal_and_rejected_by_decide() -> None:
    """Exact AUDIT-V2125 P0-02 adapter repro: 3 -> 6 mm vs M(12.5, 14.5) reports clr=0.0, col=True (NOT 0.497!)."""
    vol = _make_volume()
    bone_lm = _bone_mask(vol)
    canal_lm = _line_mask(vol, 12.5, 14.5)
    masks = {"bone": bone_lm, "mandibular_canal": canal_lm}
    plan = ImplantPlan(
        implant_kind="standard",
        diameter_mm=3.0,
        length_mm=10.0,
        platform_lps=(10.0, 10.0, 5.0),
        axis_lps=(0.0, 0.0, 1.0),
        graft_type="none",
        catalog_ref="r",
    )
    cfg = _adapter_cfg(error_budget_mm=0.0)
    metric_names = (
        "clearance_canal_mm",
        "clearance_canal_effective_mm",
        "collision_canal",
        "min_ridge_width_mm",
        "max_width_deficit_mm",
    )

    # Positive control: straight 3 -> 3 mm cylinder clears M(12.5, 14.5) with clr ~ 0.497, col=False
    c_cyl3 = build_candidate("cyl3", plan, vol, masks, metric_names=metric_names, config=cfg, apex_diameter_mm=3.0)
    assert c_cyl3.metrics["clearance_canal_mm"] == pytest.approx(0.497, abs=0.01)
    assert c_cyl3.metrics["collision_canal"] is False

    # (A) Explicit apex_diameter_mm=6.0 -> wider-apex 6 mm envelope catches canal collision!
    c_wide_arg = build_candidate("wide_arg", plan, vol, masks, metric_names=metric_names, config=cfg, apex_diameter_mm=6.0)
    assert c_wide_arg.plan.diameter_mm == pytest.approx(3.0)  # nominal identity preserved
    assert c_wide_arg.metrics["clearance_canal_mm"] == pytest.approx(0.0, abs=1e-9)
    assert c_wide_arg.metrics["clearance_canal_effective_mm"] == pytest.approx(0.0, abs=1e-9)
    assert c_wide_arg.metrics["collision_canal"] is True
    # Width deficit on a narrow 6.5 mm ridge reflects 6 mm envelope vs 3 mm (0.0 vs > 1.0 mm deficit)
    narrow_arr = np.zeros(vol.data.shape, dtype=bool)
    narrow_arr[:, :, 27:54] = True
    narrow_masks = {"bone": LabelMap(narrow_arr, vol.affine), "mandibular_canal": canal_lm}
    c_cyl3_narrow = build_candidate(
        "cyl3_narrow", plan, vol, narrow_masks, metric_names=metric_names, config=cfg, apex_diameter_mm=3.0
    )
    c_wide_narrow = build_candidate(
        "wide_narrow", plan, vol, narrow_masks, metric_names=metric_names, config=cfg, apex_diameter_mm=6.0
    )
    assert c_cyl3_narrow.metrics["max_width_deficit_mm"] == pytest.approx(0.0, abs=1e-6)
    assert c_wide_narrow.metrics["max_width_deficit_mm"] > 1.0

    # (B) Via SafetyLinkConfig(catalog_review=CatalogReview(apex=6.0)) even on canonical-only metric_names!
    rev6 = _review_for(plan, 6.0)
    c_wide_rev = build_candidate(
        "wide_rev",
        plan,
        vol,
        masks,
        metric_names=metric_names,
        config=cfg,
        safety=SafetyLinkConfig(catalog_review=rev6),
    )
    assert c_wide_rev.metrics == c_wide_arg.metrics

    # (C) Decision engine rejects BOTH penetrating candidates
    cons = [
        Constraint("C1", "clearance_canal_mm", ">=", 0.25, source="synthetic-test"),
        Constraint("C2", "collision_canal", "==", False, source="synthetic-test"),
    ]
    for cand in (c_wide_arg, c_wide_rev):
        dec = _decide_single(cand, cons, "clearance_canal_mm")
        assert dec.presented == []
        assert cand.id in dec.rejected

    # (D) Full safety config (canal path + drill + pairs + catalog_review) uses 6 mm consistently
    cpath = CanalPath(points=np.array([[12.5, 5.0, 14.5], [12.5, 15.0, 14.5]]), radii_mm=0.25)
    neighbour = ImplantSolid.cylinder("n1", (15.5, 10.0, 5.0), (0.0, 0.0, 1.0), 10.0, 4.0)
    sleeve_full = SleeveSpec(5, 6, 5, 2)
    kit_full = _reviewed_kit(plan, 3.0)
    safety_full = SafetyLinkConfig(
        canal=CanalSafetyConfig(cpath, DrillSafetyConfig(sleeve_full, kit_full)),
        pairs=PairSafetyConfig((neighbour,), min_surface_distance_mm=0.5, max_axis_angle_deg=10.0),
        catalog_review=_review_for(plan, 6.0, sleeve=sleeve_full, kit=kit_full),
    )
    all_names = metric_names + safety_full.enabled_metric_names()
    c_full = build_candidate("wide_full", plan, vol, masks, metric_names=all_names, config=cfg, safety=safety_full)
    assert c_full.metrics["collision_canal"] is True
    assert c_full.metrics["collision_canal_path"] is True
    assert c_full.metrics["collision_drill_canal"] is True
    assert c_full.metrics["clearance_canal_min_effective_mm"] <= 0.0
    assert c_full.metrics["pair_min_surface_distance_mm"] < 0.75

    # (E) Invalid / conflicting apex_diameter_mm fails closed
    for bad in (0.0, -1.0, float("nan"), float("inf"), True, "6.0"):
        with pytest.raises(AdapterError):
            build_candidate("bad", plan, vol, masks, metric_names=("clearance_canal_mm",), config=cfg, apex_diameter_mm=bad)  # type: ignore[arg-type]
    with pytest.raises(SafetyLinkError):
        build_candidate(
            "conflict",
            plan,
            vol,
            masks,
            metric_names=("clearance_canal_mm",),
            config=cfg,
            safety=SafetyLinkConfig(catalog_review=rev6),
            apex_diameter_mm=3.0,
        )


# =============================================================================
# 2. P0-03 in ivn/decision/adapter.py: Drill-Mask Canal Clearance & Decide Rejection
# =============================================================================


def test_02_p0_03_adapter_drill_mask_catches_divergent_canal_and_matches_planner() -> None:
    """Exact AUDIT-V2125 P0-03 repro (`ac_p03`): drill tip z=18 pierces M(10, 17.5) with clear path z=22."""
    vol = _make_volume()
    bone_lm = _bone_mask(vol)
    canal_lm = _line_mask(vol, 10.0, 17.5)
    div_path = CanalPath(points=np.array([[10.0, 5.0, 22.0], [10.0, 15.0, 22.0]]), radii_mm=0.25)
    drill_cfg = DrillSafetyConfig(SleeveSpec(5.0, 6.0, 5.0, 2.0), DrillKitSpec(3.0))
    safety = SafetyLinkConfig(canal=CanalSafetyConfig(div_path, drill_cfg))
    plan = ImplantPlan(
        implant_kind="standard",
        diameter_mm=4.0,
        length_mm=10.0,
        platform_lps=(10.0, 10.0, 5.0),
        axis_lps=(0.0, 0.0, 1.0),
        graft_type="none",
        catalog_ref="r",
    )
    names = (
        "clearance_canal_mm",
        "clearance_canal_effective_mm",
        "collision_canal",
    ) + safety.enabled_metric_names()

    ac = build_candidate(
        "ac_p03",
        plan,
        vol,
        {"bone": bone_lm, "mandibular_canal": canal_lm},
        metric_names=names,
        config=_adapter_cfg(error_budget_mm=0.0),
        safety=safety,
    )
    m = ac.metrics
    assert m["collision_canal"] is False and m["clearance_canal_mm"] > 1.5
    assert m["collision_canal_path"] is False and m["clearance_canal_path_mm"] == pytest.approx(4.75, abs=1e-6)
    # P0-03 closure: drill-mask collision caught (NEVER 1.75 / False!)
    assert m["clearance_drill_canal_mm"] == pytest.approx(0.0, abs=1e-9)
    assert m["clearance_drill_canal_effective_mm"] == pytest.approx(0.0, abs=1e-9)
    assert m["collision_drill_canal"] is True
    assert m["clearance_canal_min_effective_mm"] == pytest.approx(0.0, abs=1e-9)

    # Rejected by decide() — presented MUST be []!
    cons = [
        Constraint("M1", "clearance_canal_mm", ">=", 0.5, source="synthetic-test"),
        Constraint("M2", "clearance_canal_effective_mm", ">=", 0.5, source="synthetic-test"),
        Constraint("M3", "clearance_canal_path_mm", ">=", 0.5, source="synthetic-test"),
        Constraint("M4", "clearance_canal_path_effective_mm", ">=", 0.5, source="synthetic-test"),
        Constraint("M5", "clearance_drill_canal_mm", ">=", 0.5, source="synthetic-test"),
        Constraint("M6", "clearance_drill_canal_effective_mm", ">=", 0.5, source="synthetic-test"),
        Constraint("M7", "clearance_canal_min_effective_mm", ">=", 0.5, source="synthetic-test"),
        Constraint("F1", "collision_canal", "==", False, source="synthetic-test"),
        Constraint("F2", "collision_canal_path", "==", False, source="synthetic-test"),
        Constraint("F3", "collision_drill_canal", "==", False, source="synthetic-test"),
    ]
    dec = _decide_single(ac, cons, "clearance_canal_min_effective_mm")
    assert dec.presented == []
    assert "ac_p03" in dec.rejected

    # Exact parity with planner.plan_with_diagnostics!
    inp = PlannerInput(
        case_ref="v2164-p03",
        volume=vol,
        masks=AnatomyMasks(bone=bone_lm, mandibular_canal=canal_lm),
        prosthetic=ProstheticTarget(
            site_fdi=46,
            ideal_platform_lps=(10.0, 10.0, 5.0),
            ideal_axis_lps=(0.0, 0.0, 1.0),
            buccolingual_dir_lps=(1.0, 0.0, 0.0),
        ),
        catalog=(CatalogItem("M", "X", "r", 4.0, 10.0, "standard", "P", 4.0),),
        catalog_meta=CatalogMetadata("TEST", "1", REVIEWER, "synthetic"),
        config=PlannerConfig(
            search_grid=SearchGridConfig((0.0,), (0.0,), (0.0,), (0.0,), (0.0,), 2),
            measurement=MeasurementConfig("1", REVIEWER, 1.0, 0.0, surface_step_mm=0.1),
            safety=safety,
        ),
    )
    pc = plan_with_diagnostics(inp).candidates[0]
    for k in names:
        pv, av = pc.metrics[k], ac.metrics[k]
        if isinstance(pv, float):
            assert av == pytest.approx(pv, abs=1e-9), k
        else:
            assert av == pv and type(av) is type(pv), k

    # Error budget propagation (budget=0.5 -> -0.5)
    ac_b = build_candidate(
        "ac_p03_b",
        plan,
        vol,
        {"bone": bone_lm, "mandibular_canal": canal_lm},
        metric_names=names,
        config=_adapter_cfg(error_budget_mm=0.5),
        safety=safety,
    )
    assert ac_b.metrics["clearance_drill_canal_effective_mm"] == pytest.approx(-0.5, abs=1e-9)
    assert ac_b.metrics["clearance_canal_min_effective_mm"] == pytest.approx(-0.5, abs=1e-9)

    # Fail-closed OOB drill tip (body z=14..24 in FOV, drill tip z=27 > 25 OOB) -> None & rejected!
    plan_oob = ImplantPlan("standard", 4.0, 10.0, (10.0, 10.0, 14.0), (0.0, 0.0, 1.0), "none", catalog_ref="r")
    ac_oob = build_candidate(
        "ac_oob",
        plan_oob,
        vol,
        {"bone": bone_lm, "mandibular_canal": canal_lm},
        metric_names=names,
        config=_adapter_cfg(error_budget_mm=0.0),
        safety=safety,
    )
    assert ac_oob.metrics["clearance_canal_mm"] is not None
    assert ac_oob.metrics["clearance_drill_canal_mm"] is None
    assert ac_oob.metrics["clearance_drill_canal_effective_mm"] is None
    assert ac_oob.metrics["collision_drill_canal"] is None
    assert ac_oob.metrics["clearance_canal_min_effective_mm"] is None
    assert _decide_single(ac_oob, cons, "clearance_canal_min_effective_mm").presented == []

    # Fail-closed empty canal mask -> None & rejected!
    empty_canal = LabelMap(np.zeros((101, 101, 101), dtype=bool), vol.affine)
    ac_emp = build_candidate(
        "ac_emp",
        plan,
        vol,
        {"bone": bone_lm, "mandibular_canal": empty_canal},
        metric_names=names,
        config=_adapter_cfg(error_budget_mm=0.0),
        safety=safety,
    )
    assert ac_emp.metrics["clearance_drill_canal_mm"] is None
    assert ac_emp.metrics["collision_drill_canal"] is None
    assert ac_emp.metrics["clearance_canal_min_effective_mm"] is None
    assert _decide_single(ac_emp, cons, "clearance_canal_min_effective_mm").presented == []


# =============================================================================
# 3. safety_link.py: Enforce drill_mask_canal_supplied when mask_canal_supplied=True
# =============================================================================


def test_03_p0_03_safety_link_enforces_drill_mask_supplied_when_mask_present() -> None:
    """When mask_canal_supplied=True and canal.drill is enabled, omitting drill_mask_canal_supplied fails closed None."""
    plan = ImplantPlan("standard", 4.0, 10.0, (10.0, 10.0, 5.0), (0.0, 0.0, 1.0), "none", catalog_ref="r")
    div_path = CanalPath(points=np.array([[10.0, 5.0, 22.0], [10.0, 15.0, 22.0]]), radii_mm=0.25)
    safety = SafetyLinkConfig(
        canal=CanalSafetyConfig(div_path, DrillSafetyConfig(SleeveSpec(5, 6, 5, 2), DrillKitSpec(3.0)))
    )

    # Missing drill_mask_canal_supplied (default False) with mask_canal_supplied=True -> fail closed None!
    sm_miss = measure_safety(
        plan, safety, error_budget_mm=0.2, mask_canal_supplied=True, mask_canal_effective_mm=2.0
    )
    assert sm_miss.metrics["clearance_drill_canal_mm"] is None
    assert sm_miss.metrics["clearance_drill_canal_effective_mm"] is None
    assert sm_miss.metrics["collision_drill_canal"] is None
    assert sm_miss.metrics["clearance_canal_min_effective_mm"] is None
    assert "clearance_drill_canal_mm" in sm_miss.reasons

    # Even if raw drill_mask numbers are supplied without drill_mask_canal_supplied=True -> still fail closed!
    sm_flag_false = measure_safety(
        plan,
        safety,
        error_budget_mm=0.2,
        mask_canal_supplied=True,
        mask_canal_effective_mm=2.0,
        drill_mask_canal_mm=5.0,
        drill_mask_canal_effective_mm=4.8,
        drill_mask_canal_collision=False,
        drill_mask_canal_supplied=False,
    )
    assert sm_flag_false.metrics["clearance_drill_canal_mm"] is None
    assert sm_flag_false.metrics["clearance_canal_min_effective_mm"] is None

    # Properly supplied drill_mask_canal_supplied=True -> combines path & mask cleanly!
    sm_ok = measure_safety(
        plan,
        safety,
        error_budget_mm=0.2,
        mask_canal_supplied=True,
        mask_canal_effective_mm=2.0,
        drill_mask_canal_mm=0.0,
        drill_mask_canal_effective_mm=-0.2,
        drill_mask_canal_collision=True,
        drill_mask_canal_supplied=True,
    )
    assert sm_ok.metrics["clearance_drill_canal_mm"] == pytest.approx(0.0)
    assert sm_ok.metrics["clearance_drill_canal_effective_mm"] == pytest.approx(-0.2)
    assert sm_ok.metrics["collision_drill_canal"] is True
    assert sm_ok.metrics["clearance_canal_min_effective_mm"] == pytest.approx(-0.2)

    # Without canal mask (mask_canal_supplied=False): path-only drill measurement still works!
    sm_path_only = measure_safety(plan, safety, error_budget_mm=0.2, mask_canal_supplied=False)
    assert sm_path_only.metrics["clearance_drill_canal_mm"] == pytest.approx(1.75, abs=1e-6)
    assert sm_path_only.metrics["collision_drill_canal"] is False


# =============================================================================
# 4. AUDIT-V2125 P2-1 & P2-2 Hardening in safety_link.py & adapter.py
# =============================================================================


def test_04_p2_1_duck_typed_item_with_wider_apex_catalog_review_fails_closed() -> None:
    """AUDIT-V2125 P2-1: duck-typed item omitting apex_diameter_mm + CatalogReview(apex=6.0) + mask fails closed."""
    vol = _make_volume()
    bone_lm = _bone_mask(vol)
    canal_lm = _line_mask(vol, 12.5, 14.5)
    cpath = CanalPath(points=np.array([[12.5, 5.0, 22.0], [12.5, 15.0, 22.0]]), radii_mm=0.25)
    plan3 = ImplantPlan("standard", 3.0, 10.0, (10.0, 10.0, 5.0), (0.0, 0.0, 1.0), "none", catalog_ref="r")
    rev6 = _review_for(plan3, 6.0)
    safety6 = SafetyLinkConfig(canal=CanalSafetyConfig(cpath), catalog_review=rev6)

    # Duck-typed catalog item omitting apex_diameter_mm paired with CatalogReview(apex=6.0)
    duck_no_apex = SimpleNamespace(
        ref="r", manufacturer="M", model="X", kind="standard", diameter_mm=3.0, length_mm=10.0
    )
    inp = PlannerInput(
        case_ref="v2164-p21",
        volume=vol,
        masks=AnatomyMasks(bone=bone_lm, mandibular_canal=canal_lm),
        prosthetic=ProstheticTarget(46, (10.0, 10.0, 5.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)),
        catalog=(duck_no_apex,),
        catalog_meta=CatalogMetadata("TEST", "1", REVIEWER, "synthetic"),
        config=PlannerConfig(
            search_grid=SearchGridConfig((0.0,), (0.0,), (0.0,), (0.0,), (0.0,), 2),
            measurement=MeasurementConfig("1", REVIEWER, 1.0, 0.0, surface_step_mm=0.25),
            safety=safety6,
        ),
    )
    # Planner measured mask with 3.0 mm & passed apex_diameter_mm=None -> safety_link MUST reject!
    with pytest.raises(SafetyLinkError, match="apex_diameter_mm"):
        plan_with_diagnostics(inp)

    # Same duck-typed item with non-wider CatalogReview(apex=3.0) succeeds cleanly
    rev3 = _review_for(plan3, 3.0)
    safety3 = SafetyLinkConfig(canal=CanalSafetyConfig(cpath), catalog_review=rev3)
    inp3 = PlannerInput(
        case_ref="v2164-p21-ok",
        volume=vol,
        masks=AnatomyMasks(bone=bone_lm, mandibular_canal=canal_lm),
        prosthetic=ProstheticTarget(46, (10.0, 10.0, 5.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)),
        catalog=(duck_no_apex,),
        catalog_meta=CatalogMetadata("TEST", "1", REVIEWER, "synthetic"),
        config=PlannerConfig(
            search_grid=SearchGridConfig((0.0,), (0.0,), (0.0,), (0.0,), (0.0,), 2),
            measurement=MeasurementConfig("1", REVIEWER, 1.0, 0.0, surface_step_mm=0.25),
            safety=safety3,
        ),
    )
    assert len(plan_with_diagnostics(inp3).candidates) == 1

    # Adapter reconciles CatalogReview(apex=6.0) upfront and catches M(12.5, 14.5) collision!
    env_d, apex_d = resolve_envelope_diameter_mm(plan3, safety6)
    assert env_d == pytest.approx(6.0) and apex_d == pytest.approx(6.0)
    ac = build_candidate(
        "ac_p21",
        plan3,
        vol,
        {"bone": bone_lm, "mandibular_canal": canal_lm},
        metric_names=("clearance_canal_mm", "collision_canal", "clearance_canal_min_effective_mm"),
        config=_adapter_cfg(error_budget_mm=0.0),
        safety=safety6,
    )
    assert ac.metrics["clearance_canal_mm"] == pytest.approx(0.0, abs=1e-9)
    assert ac.metrics["collision_canal"] is True
    assert ac.metrics["clearance_canal_min_effective_mm"] == pytest.approx(0.0, abs=1e-9)


def test_05_p2_2_safety_link_rejects_inflated_drill_mask_eff_and_contradictory_col() -> None:
    """AUDIT-V2125 P2-2: reject inflated dm_eff (> dm_val - budget + tol) and contradictory dm_col."""
    plan = ImplantPlan("standard", 4.0, 10.0, (10.0, 10.0, 5.0), (0.0, 0.0, 1.0), "none", catalog_ref="r")
    div_path = CanalPath(points=np.array([[10.0, 5.0, 22.0], [10.0, 15.0, 22.0]]), radii_mm=0.25)
    safety = SafetyLinkConfig(
        canal=CanalSafetyConfig(div_path, DrillSafetyConfig(SleeveSpec(5, 6, 5, 2), DrillKitSpec(3.0)))
    )

    # Exact AUDIT-V2125 P2-2 repro 1: dm_val=0.0, inflated dm_eff=10.0, budget=1.0 -> SafetyLinkError!
    with pytest.raises(SafetyLinkError, match="drill_mask_canal_effective_mm"):
        measure_safety(
            plan,
            safety,
            error_budget_mm=1.0,
            drill_mask_canal_mm=0.0,
            drill_mask_canal_effective_mm=10.0,
            drill_mask_canal_collision=True,
            drill_mask_canal_supplied=True,
        )

    # Subtly inflated dm_eff (exceeds dm_val - budget + 1e-3) -> SafetyLinkError!
    with pytest.raises(SafetyLinkError, match="drill_mask_canal_effective_mm"):
        measure_safety(
            plan,
            safety,
            error_budget_mm=1.0,
            drill_mask_canal_mm=2.0,
            drill_mask_canal_effective_mm=1.01,
            drill_mask_canal_collision=False,
            drill_mask_canal_supplied=True,
        )

    # Exact AUDIT-V2125 P2-2 repro 2: dm_val=0.0 with dm_col=False -> SafetyLinkError!
    with pytest.raises(SafetyLinkError, match="drill_mask_canal_collision"):
        measure_safety(
            plan,
            safety,
            error_budget_mm=1.0,
            drill_mask_canal_mm=0.0,
            drill_mask_canal_effective_mm=-1.0,
            drill_mask_canal_collision=False,
            drill_mask_canal_supplied=True,
        )

    # Negative dm_val with dm_col=False -> SafetyLinkError!
    with pytest.raises(SafetyLinkError, match="drill_mask_canal_collision"):
        measure_safety(
            plan,
            safety,
            error_budget_mm=0.0,
            drill_mask_canal_mm=-0.5,
            drill_mask_canal_effective_mm=-0.5,
            drill_mask_canal_collision=False,
            drill_mask_canal_supplied=True,
        )

    # Positive dm_val with dm_col=True -> SafetyLinkError!
    with pytest.raises(SafetyLinkError, match="drill_mask_canal_collision"):
        measure_safety(
            plan,
            safety,
            error_budget_mm=1.0,
            drill_mask_canal_mm=1.5,
            drill_mask_canal_effective_mm=0.5,
            drill_mask_canal_collision=True,
            drill_mask_canal_supplied=True,
        )

    # Consistent values succeed and cap effective clearance conservatively
    sm_hit = measure_safety(
        plan,
        safety,
        error_budget_mm=1.0,
        drill_mask_canal_mm=0.0,
        drill_mask_canal_effective_mm=-1.0,
        drill_mask_canal_collision=True,
        drill_mask_canal_supplied=True,
    )
    assert sm_hit.metrics["clearance_drill_canal_mm"] == pytest.approx(0.0)
    assert sm_hit.metrics["clearance_drill_canal_effective_mm"] == pytest.approx(-1.0)
    assert sm_hit.metrics["collision_drill_canal"] is True

    sm_clear = measure_safety(
        plan,
        safety,
        error_budget_mm=1.0,
        drill_mask_canal_mm=1.5,
        drill_mask_canal_effective_mm=0.5,
        drill_mask_canal_collision=False,
        drill_mask_canal_supplied=True,
    )
    assert sm_clear.metrics["clearance_drill_canal_mm"] == pytest.approx(1.5)
    assert sm_clear.metrics["clearance_drill_canal_effective_mm"] == pytest.approx(0.5)
    assert sm_clear.metrics["collision_drill_canal"] is False


# =============================================================================
# 5. SE(3) 1000 mm Invariance & Analytic FOV Parity on build_candidate
# =============================================================================


def test_06_se3_1000mm_invariance_p0_02_p0_03_and_analytic_fov_in_adapter() -> None:
    """6/6 random SE(3) 1000 mm rigid transforms preserve exact P0-02, P0-03 & analytic FOV results."""
    base_aff = np.diag([0.25, 0.25, 0.25, 1.0])
    for seed in range(6):
        rot, trans = _se3_transform(1640 + seed, t_norm=1000.0)
        se3_mat = np.eye(4, dtype=np.float64)
        se3_mat[:3, :3] = rot
        se3_mat[:3, 3] = trans
        vol = _make_volume(se3_mat @ base_aff)
        bone_lm = _bone_mask(vol)

        plat = tuple((rot @ np.array([10.0, 10.0, 5.0]) + trans).tolist())
        ax = tuple((rot @ np.array([0.0, 0.0, 1.0])).tolist())
        bl = tuple((rot @ np.array([1.0, 0.0, 0.0])).tolist())

        # (A) P0-02 wider-apex 3 -> 6 mm vs M(12.5, 14.5)
        canal_p02 = _line_mask(vol, 12.5, 14.5)
        plan_p02 = ImplantPlan("standard", 3.0, 10.0, plat, ax, "none", catalog_ref="r")
        c02 = build_candidate(
            f"p02_{seed}",
            plan_p02,
            vol,
            {"bone": bone_lm, "mandibular_canal": canal_p02},
            metric_names=("clearance_canal_mm", "clearance_canal_effective_mm", "collision_canal"),
            config=_adapter_cfg(error_budget_mm=0.5, bl_dir_lps=bl),
            safety=SafetyLinkConfig(catalog_review=_review_for(plan_p02, 6.0)),
        )
        assert c02.metrics["clearance_canal_mm"] == pytest.approx(0.0, abs=1e-9), seed
        assert c02.metrics["clearance_canal_effective_mm"] == pytest.approx(-0.5, abs=1e-9), seed
        assert c02.metrics["collision_canal"] is True, seed

        # (B) P0-03 extended drill tip vs M(10, 17.5) with divergent CanalPath z=22 + budget=0.5
        canal_p03 = _line_mask(vol, 10.0, 17.5)
        pts_path = np.array([[10.0, 5.0, 22.0], [10.0, 15.0, 22.0]]) @ rot.T + trans
        div_path = CanalPath(points=pts_path, radii_mm=0.25)
        safety_p03 = SafetyLinkConfig(
            canal=CanalSafetyConfig(div_path, DrillSafetyConfig(SleeveSpec(5, 6, 5, 2), DrillKitSpec(3.0)))
        )
        plan_p03 = ImplantPlan("standard", 4.0, 10.0, plat, ax, "none", catalog_ref="r")
        c03 = build_candidate(
            f"p03_{seed}",
            plan_p03,
            vol,
            {"bone": bone_lm, "mandibular_canal": canal_p03},
            metric_names=(
                "clearance_canal_mm",
                "clearance_drill_canal_mm",
                "clearance_drill_canal_effective_mm",
                "collision_drill_canal",
                "clearance_canal_min_effective_mm",
            ),
            config=_adapter_cfg(error_budget_mm=0.5, bl_dir_lps=bl),
            safety=safety_p03,
        )
        assert c03.metrics["clearance_drill_canal_mm"] == pytest.approx(0.0, abs=1e-9), seed
        assert c03.metrics["clearance_drill_canal_effective_mm"] == pytest.approx(-0.5, abs=1e-9), seed
        assert c03.metrics["collision_drill_canal"] is True, seed
        assert c03.metrics["clearance_canal_min_effective_mm"] == pytest.approx(-0.5, abs=1e-9), seed

        # (C) Analytic FOV boundary parity (d=3.0: x=1.4995 -> OOB None; x=1.5005 -> inside measured)
        p_out = tuple((rot @ np.array([1.4995, 10.0, 5.0]) + trans).tolist())
        p_in = tuple((rot @ np.array([1.5005, 10.0, 5.0]) + trans).tolist())
        c_out = build_candidate(
            f"fov_out_{seed}",
            ImplantPlan("standard", 3.0, 10.0, p_out, ax, "none", catalog_ref="r"),
            vol,
            {"bone": bone_lm, "mandibular_canal": canal_p02},
            metric_names=("clearance_canal_mm", "collision_canal"),
            config=_adapter_cfg(error_budget_mm=0.0, bl_dir_lps=bl),
        )
        c_in = build_candidate(
            f"fov_in_{seed}",
            ImplantPlan("standard", 3.0, 10.0, p_in, ax, "none", catalog_ref="r"),
            vol,
            {"bone": bone_lm, "mandibular_canal": canal_p02},
            metric_names=("clearance_canal_mm", "collision_canal"),
            config=_adapter_cfg(error_budget_mm=0.0, bl_dir_lps=bl),
        )
        assert c_out.metrics["clearance_canal_mm"] is None and c_out.metrics["collision_canal"] is None, seed
        assert c_in.metrics["clearance_canal_mm"] is not None and c_in.metrics["collision_canal"] is False, seed


# =============================================================================
# 6. Real CBCT Demo Bundles (real_lower & real_upper via get_real_bundle)
# =============================================================================


@pytest.mark.skipif(
    not os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR")
    or not Path(os.environ["IMPLANTVN_DEMO_BUNDLE_DIR"]).is_dir(),
    reason="IMPLANTVN_DEMO_BUNDLE_DIR not configured",
)
@pytest.mark.parametrize("case_key", ["real_lower", "real_upper"])
def test_07_real_demo_bundles_adapter_parity_and_wider_apex(case_key: str) -> None:
    """Verify build_candidate on real_lower & real_upper via get_real_bundle (zero PHI, fail-closed parity)."""
    import sys

    slicer_lib = str(_REPO_ROOT / "slicer" / "ImplantVN")
    if slicer_lib not in sys.path:
        sys.path.insert(0, slicer_lib)
    from ImplantVNLib.logic.real_sample import get_real_bundle

    bundle = get_real_bundle(case_key)
    vol = Volume(
        data=np.asarray(bundle.volume_data, dtype=np.float32),
        affine=np.asarray(bundle.volume_affine_lps, dtype=np.float64),
        spacing=tuple(float(x) for x in np.linalg.norm(bundle.volume_affine_lps[:3, :3], axis=0)),
        series_uid=f"REAL-{case_key}",
        provenance={"frame": "CBCT_LPS"},
    )
    jaw = "lower" if bundle.pathway == "mandible" else "upper"
    bone_key = "mandible" if jaw == "lower" else "maxilla_skull"
    bone_arr = np.asarray(getattr(bundle.masks[bone_key], "data", bundle.masks[bone_key]), dtype=bool)
    bone_lm = LabelMap(bone_arr, vol.affine)

    # Pick deterministic centroid inside bone well inside FOV
    ks, js, is_ = np.nonzero(bone_arr)
    mid = len(ks) // 2
    center_ijk = np.array([float(is_[mid]), float(js[mid]), float(ks[mid]), 1.0], dtype=np.float64)
    center_lps = tuple(float(x) for x in (vol.affine @ center_ijk)[:3])
    axis = (0.0, 0.0, -1.0) if jaw == "lower" else (0.0, 0.0, 1.0)
    plan = ImplantPlan("standard", 4.0, 10.0, center_lps, axis, "none", catalog_ref="SYNTH-REAL")

    masks_dict = {"bone": bone_lm}
    canal_key = next((k for k in ("mandibular_canal", "canal") if k in bundle.masks), None)
    if canal_key is not None:
        c_arr = np.asarray(getattr(bundle.masks[canal_key], "data", bundle.masks[canal_key]), dtype=bool)
        if c_arr.shape == vol.data.shape and bool(c_arr.any()):
            masks_dict["mandibular_canal"] = LabelMap(c_arr, vol.affine)

    cfg = _adapter_cfg(error_budget_mm=0.5, bl_dir_lps=(1.0, 0.0, 0.0), depths_mm=(0.0, 5.0))
    metric_names = ("clearance_canal_mm", "clearance_canal_effective_mm", "collision_canal", "in_catalog")
    c_nom = build_candidate(f"{case_key}_nom", plan, vol, masks_dict, metric_names=metric_names, config=cfg)
    c_wide = build_candidate(
        f"{case_key}_wide",
        plan,
        vol,
        masks_dict,
        metric_names=metric_names,
        config=cfg,
        safety=SafetyLinkConfig(catalog_review=_review_for(plan, 6.0)),
    )
    assert c_nom.metrics["in_catalog"] is True and c_wide.metrics["in_catalog"] is True
    # Wider apex clearance can NEVER exceed nominal clearance when both measurable
    if c_nom.metrics["clearance_canal_mm"] is not None and c_wide.metrics["clearance_canal_mm"] is not None:
        assert c_wide.metrics["clearance_canal_mm"] <= c_nom.metrics["clearance_canal_mm"] + 1e-6

    # When mandibular_canal mask is present, also verify drill-mask safety path executes cleanly & fail-closed
    if "mandibular_canal" in masks_dict:
        far_pts = np.array([
            [center_lps[0] - 10.0, center_lps[1], center_lps[2] + 30.0 * axis[2]],
            [center_lps[0] + 10.0, center_lps[1], center_lps[2] + 30.0 * axis[2]],
        ])
        sleeve_real = SleeveSpec(5.0, 6.0, 5.0, 2.0)
        kit_real = _reviewed_kit(plan, 3.0)
        safety_drill = SafetyLinkConfig(
            canal=CanalSafetyConfig(
                CanalPath(points=far_pts, radii_mm=0.5),
                DrillSafetyConfig(sleeve_real, kit_real),
            ),
            catalog_review=_review_for(plan, 6.0, sleeve=sleeve_real, kit=kit_real),
        )
        c_drill = build_candidate(
            f"{case_key}_drill",
            plan,
            vol,
            masks_dict,
            metric_names=metric_names + safety_drill.enabled_metric_names(),
            config=cfg,
            safety=safety_drill,
        )
        if c_drill.metrics["clearance_drill_canal_mm"] is not None and c_wide.metrics["clearance_canal_mm"] is not None:
            assert c_drill.metrics["clearance_drill_canal_mm"] <= c_wide.metrics["clearance_canal_mm"] + 0.05


# =============================================================================
# 8. Exact Astra XA-VERIFY-FIXES Probe S Replay (P0-02, P0-03, P2-14) + Coronal Collar
# =============================================================================


def test_08_astra_probe_s_exact_replay_and_coronal_collar() -> None:
    """Replays Astra XA_VERIFY_FIXES_ASTRA_83bbea4.md probe S lines 167-205 + coronal collar geometry."""
    vol = _make_volume()
    bone_lm = _bone_mask(vol)
    review = CatalogReview("1", (), (ReviewedImplant("r", 3.0, 6.0, 10.0),), (), None, None)
    path = CanalPath(points=np.array([[10.0, 5.0, 22.0], [10.0, 15.0, 22.0]]), radii_mm=0.25)
    cfg = AdapterMeasurementConfig(0.0, 1.0, (1.0, 0.0, 0.0), (0.0, 5.0, 10.0))

    def _check_reject(cand: Candidate, limit: float) -> None:
        keys = [k for k in cand.metrics if "canal" in k]
        rules = [
            Constraint(f"c{i}", k, ">=", limit, source="fixture")
            if k.startswith("clearance")
            else Constraint(f"f{i}", k, "==", False, source="fixture")
            for i, k in enumerate(keys)
        ]
        dec = _decide_single(cand, rules, "clearance_canal_mm" if "clearance_canal_mm" in cand.metrics else keys[0])
        assert dec.presented == []

    # (A) Astra P0-02 explicit Ø3->6 + review + M(12.5, 14.5): planner & adapter agree 0.0, True, rejected
    mask_p02 = _line_mask(vol, 12.5, 14.5)
    s_p02 = SafetyLinkConfig(canal=CanalSafetyConfig(path, None), catalog_review=review)
    it_exp = SimpleNamespace(
        ref="r", manufacturer="M", model="X", kind="standard", platform="P",
        diameter_mm=3.0, length_mm=10.0, apex_diameter_mm=6.0,
    )
    inp_exp = PlannerInput(
        case_ref="astra-s-exp",
        volume=vol,
        masks=AnatomyMasks(bone=bone_lm, mandibular_canal=mask_p02),
        prosthetic=ProstheticTarget(46, (10.0, 10.0, 5.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)),
        catalog=(it_exp,),
        catalog_meta=CatalogMetadata("T", "1", REVIEWER, "s"),
        config=PlannerConfig(
            SearchGridConfig((0.0,), (0.0,), (0.0,), (0.0,), (0.0,), 2),
            MeasurementConfig("1", REVIEWER, 1.0, 0.0, surface_step_mm=0.1),
            safety=s_p02,
        ),
    )
    pc_exp = plan_with_diagnostics(inp_exp).candidates[0]
    names_p02 = ("collision_canal", "clearance_canal_mm") + tuple(s_p02.enabled_metric_names())
    ad_exp = build_candidate("qa", pc_exp.plan, vol, {"mandibular_canal": mask_p02}, metric_names=names_p02, config=cfg, safety=s_p02)
    for cand in (pc_exp, ad_exp):
        assert cand.metrics["clearance_canal_mm"] == pytest.approx(0.0, abs=1e-9)
        assert cand.metrics["collision_canal"] is True
        assert cand.metrics["clearance_canal_min_effective_mm"] == pytest.approx(0.0, abs=1e-9)
        _check_reject(cand, 0.25)

    # (B) Astra P0-03 drill Ø4, tip z=18, M(10, 17.5), path z=22: planner & adapter agree 0.0, True, rejected
    mask_p03 = _line_mask(vol, 10.0, 17.5)
    drill = DrillSafetyConfig(SleeveSpec(5, 6, 5, 2), DrillKitSpec(3.0))
    s_p03 = SafetyLinkConfig(canal=CanalSafetyConfig(path, drill), catalog_review=None)
    it_drill = SimpleNamespace(
        ref="r", manufacturer="M", model="X", kind="standard", platform="P",
        diameter_mm=4.0, length_mm=10.0,
    )
    inp_drill = PlannerInput(
        case_ref="astra-s-drill",
        volume=vol,
        masks=AnatomyMasks(bone=bone_lm, mandibular_canal=mask_p03),
        prosthetic=ProstheticTarget(46, (10.0, 10.0, 5.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)),
        catalog=(it_drill,),
        catalog_meta=CatalogMetadata("T", "1", REVIEWER, "s"),
        config=PlannerConfig(
            SearchGridConfig((0.0,), (0.0,), (0.0,), (0.0,), (0.0,), 2),
            MeasurementConfig("1", REVIEWER, 1.0, 0.0, surface_step_mm=0.1),
            safety=s_p03,
        ),
    )
    pc_drill = plan_with_diagnostics(inp_drill).candidates[0]
    names_p03 = ("collision_canal", "clearance_canal_mm") + tuple(s_p03.enabled_metric_names())
    ad_drill = build_candidate("qa", pc_drill.plan, vol, {"mandibular_canal": mask_p03}, metric_names=names_p03, config=cfg, safety=s_p03)
    for cand in (pc_drill, ad_drill):
        assert cand.metrics["clearance_drill_canal_mm"] == pytest.approx(0.0, abs=1e-9)
        assert cand.metrics["collision_drill_canal"] is True
        assert cand.metrics["clearance_canal_min_effective_mm"] == pytest.approx(0.0, abs=1e-9)
        _check_reject(cand, 0.5)

    # Drill-only metric_names subset (omitting clearance_canal_mm & clearance_canal_min_effective_mm) ALSO catches drill-mask collision
    ad_drill_only = build_candidate(
        "qa_drill_only",
        pc_drill.plan,
        vol,
        {"mandibular_canal": mask_p03},
        metric_names=("clearance_drill_canal_mm", "clearance_drill_canal_effective_mm", "collision_drill_canal"),
        config=cfg,
        safety=s_p03,
    )
    assert ad_drill_only.metrics["clearance_drill_canal_mm"] == pytest.approx(0.0, abs=1e-9)
    assert ad_drill_only.metrics["collision_drill_canal"] is True

    # (C) Astra P2-14 exact call: direct measure_safety with budget=1, raw=0, eff=10, col=False -> SafetyLinkError!
    with pytest.raises(SafetyLinkError):
        measure_safety(
            pc_drill.plan,
            s_p03,
            error_budget_mm=1.0,
            drill_mask_canal_mm=0.0,
            drill_mask_canal_effective_mm=10.0,
            drill_mask_canal_collision=False,
        )
    # Contradictory drill kwargs also raise even when mask_canal_supplied=True and drill_mask_canal_supplied=False
    with pytest.raises(SafetyLinkError):
        measure_safety(
            pc_drill.plan,
            s_p03,
            error_budget_mm=1.0,
            mask_canal_supplied=True,
            mask_canal_effective_mm=1.0,
            drill_mask_canal_supplied=False,
            drill_mask_canal_mm=0.0,
            drill_mask_canal_effective_mm=10.0,
            drill_mask_canal_collision=False,
        )

    # (D) Wider coronal collar / platform_diameter_mm=8.0 on Ø4 body vs M(13.0, 5.5) (Astra P0-04 geometry on adapter)
    mask_collar = _line_mask(vol, 13.0, 5.5)
    ad_nom4 = build_candidate(
        "qa_nom4", pc_drill.plan, vol, {"mandibular_canal": mask_collar},
        metric_names=("clearance_canal_mm", "collision_canal"), config=cfg,
    )
    assert ad_nom4.metrics["collision_canal"] is False and ad_nom4.metrics["clearance_canal_mm"] > 0.3
    ad_col8 = build_candidate(
        "qa_col8", pc_drill.plan, vol, {"mandibular_canal": mask_collar},
        metric_names=("clearance_canal_mm", "collision_canal"), config=cfg, platform_diameter_mm=8.0,
    )
    assert ad_col8.metrics["clearance_canal_mm"] == pytest.approx(0.0, abs=1e-9)
    assert ad_col8.metrics["collision_canal"] is True
    _check_reject(ad_col8, 0.25)
