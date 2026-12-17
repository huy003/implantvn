"""V2-164 P0 Follow-Up Tests — Close AUDIT-V2125 P0-02, P0-03, P2-1 & P2-2 in adapter.py & safety_link.py.

Reproduces the exact AUDIT-V2125 counterexamples on ``ivn.decision.adapter.build_candidate`` and
``ivn.safety_link.measure_safety`` plus SE(3) 1000 mm invariance, analytic FOV parity, and real
CBCT demo bundle verification (``real_lower`` / ``real_upper`` via ``get_real_bundle``).
"""
from __future__ import annotations

import copy
import dataclasses
import os
import pickle
from pathlib import Path
from types import SimpleNamespace
from typing import Optional, Sequence, Tuple

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import ivn
from ivn.canal import CanalPath
from ivn.catalog import CatalogError, CatalogItem, CatalogReview, HandpiecePreset, ReviewedImplant, ReviewedSleeve, load_catalog
from ivn.catalog_select import ParametricImplantSpec
from ivn.decision import Constraint, DecisionConfig, Objective, decide
from ivn.decision.adapter import (
    AdapterError,
    AdapterMeasurementConfig,
    build_candidate,
)
from ivn.decision.model import Candidate, ImplantPlan
from ivn.geom import phantom as P
from ivn.geom.dicom_io import Volume, load_series
from ivn.geom.geometry import CanalContinuity, Implant, conservative_clearance_bound_mm
from ivn.geom.grid import LabelMap
from ivn.guide import DrillKitSpec, SleeveSpec
from ivn.multi_implant import ImplantSolid
from ivn.plan_default import plan_default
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
    PAIR_METRICS,
    CanalSafetyConfig,
    DrillSafetyConfig,
    PairSafetyConfig,
    SafetyLinkConfig,
    SafetyLinkError,
    drill_envelope_diameter_mm,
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
        drill_mask_envelope_diameter_mm=4.0,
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
    # Live main planner resolves apex_diameter_mm=6.0 from CatalogReview upfront -> protective 0.0 / collision=True!
    pc_p21 = plan_with_diagnostics(inp).candidates[0]
    assert pc_p21.metrics["clearance_canal_mm"] == pytest.approx(0.0, abs=1e-9)
    assert pc_p21.metrics["collision_canal"] is True
    assert pc_p21.metrics["clearance_canal_min_effective_mm"] == pytest.approx(0.0, abs=1e-9)

    # Separate direct-call guard test: bypassing planner with external mask & omitting wider apex_diameter_mm raises SafetyLinkError!
    with pytest.raises(SafetyLinkError, match="apex_diameter_mm"):
        measure_safety(
            plan3,
            safety6,
            error_budget_mm=0.0,
            mask_canal_supplied=True,
            mask_canal_effective_mm=1.0,
        )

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

    # Legitimate K7 discretization-contact (0 < d_min <= ||spacing|| + s_c -> val=0.0, eff=-budget, col=False)
    # MUST NOT crash (AUDIT-V2164 P1-1), yet remains rejected by positive clearance constraints!
    sm_k7_contact = measure_safety(
        plan,
        safety,
        error_budget_mm=1.0,
        drill_mask_canal_mm=0.0,
        drill_mask_canal_effective_mm=-1.0,
        drill_mask_canal_collision=False,
        drill_mask_canal_supplied=True,
        drill_mask_envelope_diameter_mm=4.0,
    )
    assert sm_k7_contact.metrics["clearance_drill_canal_mm"] == pytest.approx(0.0)
    assert sm_k7_contact.metrics["clearance_drill_canal_effective_mm"] == pytest.approx(-1.0)
    assert sm_k7_contact.metrics["collision_drill_canal"] is False

    # Rounding tolerance on dm_eff (+0.0005) is accepted and conservatively capped at dm_val - budget
    sm_round = measure_safety(
        plan,
        safety,
        error_budget_mm=1.0,
        drill_mask_canal_mm=0.0,
        drill_mask_canal_effective_mm=-0.9995,
        drill_mask_canal_collision=True,
        drill_mask_canal_supplied=True,
        drill_mask_envelope_diameter_mm=4.0,
    )
    assert sm_round.metrics["clearance_drill_canal_effective_mm"] == pytest.approx(-1.0)

    # Negative dm_val (regardless of dm_col=False or True) -> SafetyLinkError!
    for bad_col in (False, True, None):
        with pytest.raises(SafetyLinkError, match="drill_mask_canal_mm"):
            measure_safety(
                plan,
                safety,
                error_budget_mm=0.0,
                drill_mask_canal_mm=-0.5,
                drill_mask_canal_effective_mm=-0.5,
                drill_mask_canal_collision=bad_col,
                drill_mask_canal_supplied=True,
            )

    # Positive dm_val with dm_col=True -> SafetyLinkError!
    for pos_val in (1e-12, 0.001, 1.5):
        with pytest.raises(SafetyLinkError, match="drill_mask_canal_collision"):
            measure_safety(
                plan,
                safety,
                error_budget_mm=1.0,
                drill_mask_canal_mm=pos_val,
                drill_mask_canal_effective_mm=pos_val - 1.0,
                drill_mask_canal_collision=True,
                drill_mask_canal_supplied=True,
            )

    # dm_col=True with dm_val=None and inflated dm_eff > -budget -> SafetyLinkError!
    with pytest.raises(SafetyLinkError, match="drill_mask_canal_effective_mm"):
        measure_safety(
            plan,
            safety,
            error_budget_mm=1.0,
            drill_mask_canal_mm=None,
            drill_mask_canal_effective_mm=0.5,
            drill_mask_canal_collision=True,
            drill_mask_canal_supplied=True,
        )

    # P3-1: Broken canal_continuity still rejects forged drill kwargs / wrong-type mask_canal_effective_mm!
    broken_cont = CanalContinuity(
        sides=(1, 0, 0, 0, 1), step_mm=1.0, site_index=2.0, site_side=1, window_mm=5.0, max_gap_mm=1.0
    )
    safety_broken = SafetyLinkConfig(
        canal=CanalSafetyConfig(div_path, DrillSafetyConfig(SleeveSpec(5, 6, 5, 2), DrillKitSpec(3.0)), broken_cont)
    )
    with pytest.raises(SafetyLinkError):
        measure_safety(
            plan,
            safety_broken,
            error_budget_mm=1.0,
            drill_mask_canal_mm=0.0,
            drill_mask_canal_effective_mm=10.0,
            drill_mask_canal_collision=False,
            drill_mask_canal_supplied=True,
        )
    with pytest.raises(SafetyLinkError):
        measure_safety(
            plan,
            safety_broken,
            error_budget_mm=1.0,
            mask_canal_supplied=True,
            mask_canal_effective_mm="bad",  # type: ignore[arg-type]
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
        drill_mask_envelope_diameter_mm=4.0,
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
        drill_mask_envelope_diameter_mm=4.0,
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

    # (D) Wider coronal collar / platform_diameter_mm=8.0, collar_height_mm=2.0 on Ø4 body vs M(13.0, 5.5)
    mask_collar = _line_mask(vol, 13.0, 5.5)
    ad_nom4 = build_candidate(
        "qa_nom4", pc_drill.plan, vol, {"mandibular_canal": mask_collar},
        metric_names=("clearance_canal_mm", "collision_canal"), config=cfg,
    )
    assert ad_nom4.metrics["collision_canal"] is False and ad_nom4.metrics["clearance_canal_mm"] > 0.3
    ad_col8 = build_candidate(
        "qa_col8", pc_drill.plan, vol, {"mandibular_canal": mask_collar},
        metric_names=("clearance_canal_mm", "collision_canal"), config=cfg,
        platform_diameter_mm=8.0, collar_height_mm=2.0,
    )
    assert ad_col8.metrics["clearance_canal_mm"] == pytest.approx(0.0, abs=1e-9)
    assert ad_col8.metrics["collision_canal"] is True
    _check_reject(ad_col8, 0.25)
    # Missing or zero collar_height_mm with wider platform_diameter_mm MUST fail closed!
    for bad_h in (None, 0.0):
        with pytest.raises(SafetyLinkError, match="collar_height_mm"):
            build_candidate(
                "qa_col8_noh", pc_drill.plan, vol, {"mandibular_canal": mask_collar},
                metric_names=("clearance_canal_mm", "collision_canal"), config=cfg,
                platform_diameter_mm=8.0, collar_height_mm=bad_h,
            )


# =============================================================================
# 9. AUDIT-V2164 P1-1: K7 Discretization-Contact No-Crash, Parity & R46 plan_default
# =============================================================================


def test_09_p1_1_k7_discretization_contact_no_crash_parity_and_r46_plan_default(tmp_path: Path) -> None:
    """AUDIT-V2164 P1-1: near-canal K7 val=0.0, col=False never crashes planner/plan_default and keeps exact parity."""
    # (A) Synthetic near-canal grids: spacing=0.25 (cz=18.25, 18.50) and spacing=0.40 (cz=18.40) vs drill tip z=18
    for spacing_mm, cz_list in ((0.25, (18.25, 18.50)), (0.40, (18.40,))):
        n = int(round(25.0 / spacing_mm)) + 1
        aff = np.diag([spacing_mm, spacing_mm, spacing_mm, 1.0])
        vol = Volume(
            data=np.zeros((n, n, n), dtype=np.float32),
            affine=aff,
            spacing=(spacing_mm, spacing_mm, spacing_mm),
            series_uid=f"SYNTH-P11-{spacing_mm}",
            provenance={"frame": "CBCT_LPS"},
        )
        bone_arr = np.zeros((n, n, n), dtype=bool)
        bone_arr[:, :, int(round(3.0 / spacing_mm)) : int(round(17.0 / spacing_mm)) + 1] = True
        bone_lm = LabelMap(bone_arr, vol.affine)
        far_path = CanalPath(points=np.array([[10.0, 5.0, 24.0], [10.0, 15.0, 24.0]]), radii_mm=0.25)
        safety = SafetyLinkConfig(
            canal=CanalSafetyConfig(far_path, DrillSafetyConfig(SleeveSpec(5.0, 6.0, 5.0, 2.0), DrillKitSpec(3.0)))
        )
        cfg = _adapter_cfg(error_budget_mm=0.5)
        names = (
            "clearance_canal_mm",
            "clearance_canal_effective_mm",
            "collision_canal",
        ) + safety.enabled_metric_names()

        for cz in cz_list:
            c_arr = np.zeros((n, n, n), dtype=bool)
            c_arr[int(round(cz / spacing_mm)), int(round(5.0 / spacing_mm)) : int(round(15.0 / spacing_mm)) + 1, int(round(10.0 / spacing_mm))] = True
            canal_lm = LabelMap(c_arr, vol.affine)
            inp = PlannerInput(
                case_ref=f"p11_{int(round(spacing_mm * 100))}_{int(round(cz * 100))}",
                volume=vol,
                masks=AnatomyMasks(bone=bone_lm, mandibular_canal=canal_lm),
                prosthetic=ProstheticTarget(46, (10.0, 10.0, 5.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)),
                catalog=(CatalogItem("M", "X", "r", 4.0, 10.0, "standard", "P", 4.0),),
                catalog_meta=CatalogMetadata("T", "1", REVIEWER, "s"),
                config=PlannerConfig(
                    SearchGridConfig((0.0,), (0.0,), (0.0,), (0.0,), (0.0,), 2),
                    MeasurementConfig("1", REVIEWER, 1.0, 0.5, surface_step_mm=0.1),
                    safety=safety,
                ),
            )
            pc = plan_with_diagnostics(inp).candidates[0]
            ac = build_candidate(
                "ac_p11",
                pc.plan,
                vol,
                {"bone": bone_lm, "mandibular_canal": canal_lm},
                metric_names=names,
                config=cfg,
                safety=safety,
            )
            assert pc.metrics["clearance_drill_canal_mm"] == pytest.approx(0.0, abs=1e-9)
            assert pc.metrics["clearance_drill_canal_effective_mm"] == pytest.approx(-0.5, abs=1e-9)
            assert pc.metrics["collision_drill_canal"] is False
            for k in names:
                pv, av = pc.metrics[k], ac.metrics[k]
                if isinstance(pv, float):
                    assert av == pytest.approx(pv, abs=1e-9), (spacing_mm, cz, k)
                else:
                    assert av == pv and type(av) is type(pv), (spacing_mm, cz, k)

    # (B) Internal body vs drill parity when drill_tip_length_mm == 0.0 (exact same cylinder at cz=15.25 vs apex z=15.0)
    vol025 = _make_volume()
    bone025 = _bone_mask(vol025)
    canal_near_apex = _line_mask(vol025, 10.0, 15.25)
    far_path = CanalPath(points=np.array([[10.0, 5.0, 24.0], [10.0, 15.0, 24.0]]), radii_mm=0.25)
    safety_tip0 = SafetyLinkConfig(
        canal=CanalSafetyConfig(far_path, DrillSafetyConfig(SleeveSpec(5.0, 6.0, 5.0, 2.0), DrillKitSpec(0.0)))
    )
    plan0 = ImplantPlan("standard", 4.0, 10.0, (10.0, 10.0, 5.0), (0.0, 0.0, 1.0), "none", catalog_ref="r")
    names0 = ("clearance_canal_mm", "collision_canal") + safety_tip0.enabled_metric_names()
    ac_tip0 = build_candidate(
        "ac_tip0",
        plan0,
        vol025,
        {"bone": bone025, "mandibular_canal": canal_near_apex},
        metric_names=names0,
        config=_adapter_cfg(error_budget_mm=0.5),
        safety=safety_tip0,
    )
    assert ac_tip0.metrics["clearance_canal_mm"] == pytest.approx(0.0, abs=1e-9)
    assert ac_tip0.metrics["collision_canal"] is False
    assert ac_tip0.metrics["clearance_drill_canal_mm"] == pytest.approx(0.0, abs=1e-9)
    assert ac_tip0.metrics["collision_drill_canal"] is False

    # (C) Canonical R46 phantom: plan_with_diagnostics for tip in (2.0, 3.0, 4.0) + plan_default!
    r46_dir = tmp_path / "r46_p11"
    P.write_phantom(r46_dir, noise_sd=0.0, seed=0)
    r46_vol = load_series(r46_dir)
    x, y, z = P.voxel_world(r46_vol.affine, r46_vol.data.shape)
    r46_masks = AnatomyMasks(
        bone=LabelMap.from_volume(P.bone_fn(x, y, z), r46_vol),
        mandibular_canal=LabelMap.from_volume(P.canal_fn(x, y, z), r46_vol),
    )
    r46_catalog = load_catalog(_REPO_ROOT / "config" / "catalogs" / "SYNTHETIC.json")
    r46_prosthetic = ProstheticTarget(
        site_fdi=46,
        ideal_platform_lps=(0.0, 0.0, P.CREST_Z),
        ideal_axis_lps=(0.0, 0.0, -1.0),
        buccolingual_dir_lps=(1.0, 0.0, 0.0),
        prosthetic_space_mm=9.5,
    )
    r46_path = CanalPath(points=np.array([[0.0, -20.0, P.CANAL_Z], [0.0, 20.0, P.CANAL_Z]]), radii_mm=P.CANAL_R)
    r46_sleeve = SleeveSpec(inner_diameter_mm=2.0, outer_diameter_mm=4.0, height_mm=5.0, offset_mm=2.0)

    for tip_mm in (2.0, 3.0, 4.0):
        safety_r46 = SafetyLinkConfig(
            canal=CanalSafetyConfig(r46_path, DrillSafetyConfig(r46_sleeve, DrillKitSpec(tip_mm)))
        )
        grid = SearchGridConfig(
            apical_offsets_mm=(0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0),
            buccolingual_offsets_mm=(0.0,),
            mesiodistal_offsets_mm=(0.0,),
            tilt_angles_deg=(0.0,),
            tilt_azimuths_deg=(),
            max_candidates=50,
            catalog_subset_refs=("SYNTH-4.0x10.0",),
        )
        inp_r46 = PlannerInput(
            case_ref=f"R46-P11-tip{int(round(tip_mm * 10))}",
            volume=r46_vol,
            masks=r46_masks,
            prosthetic=r46_prosthetic,
            catalog=r46_catalog,
            catalog_meta=CatalogMetadata("SYNTH-P11", "2026.1", REVIEWER, "config/catalogs/SYNTHETIC.json"),
            config=PlannerConfig(
                search_grid=grid,
                measurement=MeasurementConfig("MEAS-P11", REVIEWER, 1.5, 1.0),
                safety=safety_r46,
            ),
        )
        out_r46 = plan_with_diagnostics(inp_r46)
        assert len(out_r46.candidates) == 7
        # Verify exact planner <-> adapter parity on all 7 poses
        names_r46 = ("clearance_canal_mm", "collision_canal") + safety_r46.enabled_metric_names()
        acfg_r46 = AdapterMeasurementConfig(1.0, 1.5, (1.0, 0.0, 0.0), (0.0, 5.0))
        m_dict = {"bone": r46_masks.bone, "mandibular_canal": r46_masks.mandibular_canal}
        for pc in out_r46.candidates:
            ac = build_candidate(pc.id, pc.plan, r46_vol, m_dict, metric_names=names_r46, config=acfg_r46, safety=safety_r46)
            for k in names_r46:
                pv, av = pc.metrics[k], ac.metrics[k]
                if isinstance(pv, float):
                    assert av == pytest.approx(pv, abs=1e-9), (tip_mm, pc.id, k)
                else:
                    assert av == pv and type(av) is type(pv), (tip_mm, pc.id, k)

    # plan_default on R46 phantom with tip=3.0 (exact AUDIT-V2164 P1-1 repro #2)
    safety_pd = SafetyLinkConfig(
        canal=CanalSafetyConfig(r46_path, DrillSafetyConfig(r46_sleeve, DrillKitSpec(3.0)))
    )
    pd_inp = PlannerInput(
        case_ref="R46-P11-plan-default",
        volume=r46_vol,
        masks=r46_masks,
        prosthetic=r46_prosthetic,
        catalog=r46_catalog,
        catalog_meta=CatalogMetadata("SYNTH-P11", "2026.1", REVIEWER, "config/catalogs/SYNTHETIC.json"),
        config=PlannerConfig(
            search_grid=SearchGridConfig(
                apical_offsets_mm=(0.0, 0.5, 1.0),
                buccolingual_offsets_mm=(0.0,),
                mesiodistal_offsets_mm=(0.0,),
                tilt_angles_deg=(0.0,),
                tilt_azimuths_deg=(),
                max_candidates=50,
                catalog_subset_refs=("SYNTH-4.0x8.0", "SYNTH-4.0x10.0", "SYNTH-4.0x11.5"),
            ),
            measurement=MeasurementConfig("MEAS-P11", REVIEWER, 1.5, 1.0),
            safety=safety_pd,
        ),
    )
    pd_res = plan_default(pd_inp, planned_size=(4.0, 10.0))
    assert len(pd_res.candidates) >= 1


# =============================================================================
# 10. AUDIT-V2164 P1-2: Corrupted CatalogReview Item Dimensions Fail Closed
# =============================================================================


def test_10_p1_2_corrupted_catalog_review_dimensions_fail_closed() -> None:
    """AUDIT-V2164 P1-2: bad apex/body/platform/collar dims on ReviewedImplant ALWAYS raise SafetyLinkError."""
    vol = _make_volume()
    canal_lm = _line_mask(vol, 12.5, 14.5)
    path_far = CanalPath(points=np.array([[10.0, 5.0, 22.0], [10.0, 15.0, 22.0]]), radii_mm=0.25)
    plan3 = ImplantPlan("standard", 3.0, 10.0, (10.0, 10.0, 5.0), (0.0, 0.0, 1.0), "none", catalog_ref="r")
    cfg0 = _adapter_cfg(error_budget_mm=0.0)

    bad_positive_vals = (
        float("nan"),
        -6.0,
        0.0,
        float("-inf"),
        float("inf"),
        False,
        True,
        np.bool_(True),
        "6.0",
        10**400,
        None,
    )
    class _MalformedReviewRow:
        def __init__(self, ref="r", diam=3.0, apex=3.0, length=10.0, plat=None, collar=None):
            self.ref = ref
            self.diameter_mm = diam
            self.apex_diameter_mm = apex
            self.length_mm = length
            self.platform_diameter_mm = plat
            self.collar_height_mm = collar

        def matches(self, plan):
            return (self.ref, self.diameter_mm, self.length_mm) == (
                plan.catalog_ref, plan.diameter_mm, plan.length_mm
            )

    for bad in bad_positive_vals:
        # Constructor rejects corrupted apex_diameter_mm with CatalogError
        with pytest.raises(CatalogError):
            ReviewedImplant("r", 3.0, bad, 10.0)  # type: ignore[arg-type]
        # Malformed row bypassing constructor still fails closed in safety_link / adapter with SafetyLinkError
        rev_bad_apex = CatalogReview(
            "1", (), (_MalformedReviewRow("r", 3.0, bad, 10.0),), (), None, None  # type: ignore[arg-type]
        )
        sc_bad = SafetyLinkConfig(canal=CanalSafetyConfig(path_far), catalog_review=rev_bad_apex)
        with pytest.raises(SafetyLinkError, match="apex_diameter_mm"):
            resolve_envelope_diameter_mm(plan3, sc_bad)
        with pytest.raises(SafetyLinkError, match="apex_diameter_mm"):
            build_candidate(
                "c_bad", plan3, vol, {"mandibular_canal": canal_lm},
                metric_names=("clearance_canal_mm", "collision_canal"),
                config=cfg0, safety=sc_bad,
            )
        with pytest.raises(SafetyLinkError, match="apex_diameter_mm"):
            measure_safety(
                plan3, sc_bad, error_budget_mm=0.0, mask_canal_supplied=True, mask_canal_effective_mm=2.0
            )

    # Boolean diameter_mm=True matching plan.diameter_mm=1.0 in Python (True == 1.0) rejected by BOTH constructor & safety_link!
    plan1 = ImplantPlan("standard", 1.0, 10.0, (10.0, 10.0, 5.0), (0.0, 0.0, 1.0), "none", catalog_ref="r1")
    with pytest.raises(CatalogError):
        ReviewedImplant("r1", True, 1.0, 10.0)  # type: ignore[arg-type]
    rev_bool_d = CatalogReview("1", (), (_MalformedReviewRow("r1", True, 1.0, 10.0),), (), None, None)  # type: ignore[arg-type]
    with pytest.raises(SafetyLinkError, match="diameter_mm"):
        measure_safety(plan1, SafetyLinkConfig(catalog_review=rev_bool_d), error_budget_mm=0.0)

    # Duck-typed ReviewedImplant carrying corrupted platform_diameter_mm or collar_height_mm
    class _DuckReviewItem:
        def __init__(self, plat=None, collar=None):
            self.ref = "r"
            self.diameter_mm = 3.0
            self.apex_diameter_mm = 3.0
            self.length_mm = 10.0
            self.platform_diameter_mm = plat
            self.collar_height_mm = collar

        def matches(self, plan):
            return (self.ref, self.diameter_mm, self.length_mm) == (
                plan.catalog_ref, plan.diameter_mm, plan.length_mm
            )

    for bad_plat in (float("nan"), -4.0, 0.0, float("inf"), True, False, np.bool_(True), "8.0", 10**400):
        rev_p = CatalogReview("1", (), (_DuckReviewItem(plat=bad_plat, collar=2.0),), (), None, None)  # type: ignore[arg-type]
        with pytest.raises(SafetyLinkError, match="platform_diameter_mm"):
            measure_safety(plan3, SafetyLinkConfig(catalog_review=rev_p), error_budget_mm=0.0)

    for bad_col in (float("nan"), -1.0, float("inf"), float("-inf"), True, False, np.bool_(True), "2.0", 10**400, 10.0, 12.0):
        rev_c = CatalogReview("1", (), (_DuckReviewItem(plat=6.0, collar=bad_col),), (), None, None)  # type: ignore[arg-type]
        with pytest.raises(SafetyLinkError, match="collar_height_mm"):
            measure_safety(plan3, SafetyLinkConfig(catalog_review=rev_c), error_budget_mm=0.0)


# =============================================================================
# 11. AUDIT-V2164 P2-1 & P2-2: OverflowError -> AdapterError & drill_envelope_diameter_mm
# =============================================================================


def test_11_p2_1_and_p2_2_overflow_and_drill_envelope_validation() -> None:
    """AUDIT-V2164 P2-1 & P2-2: 10**400 -> AdapterError; drill_envelope_diameter_mm validates dims even with override."""
    vol = _make_volume()
    canal_lm = _line_mask(vol, 12.5, 14.5)
    plan = ImplantPlan("standard", 4.0, 10.0, (10.0, 10.0, 5.0), (0.0, 0.0, 1.0), "none", catalog_ref="r")
    cfg0 = _adapter_cfg(error_budget_mm=0.0)

    # P2-1: 10**400 raises AdapterError (never raw OverflowError)
    with pytest.raises(AdapterError):
        build_candidate("ov1", plan, vol, {"mandibular_canal": canal_lm}, metric_names=("clearance_canal_mm",), config=cfg0, apex_diameter_mm=10**400)  # type: ignore[arg-type]
    with pytest.raises(AdapterError):
        build_candidate("ov2", plan, vol, {"mandibular_canal": canal_lm}, metric_names=("clearance_canal_mm",), config=cfg0, platform_diameter_mm=10**400, collar_height_mm=2.0)  # type: ignore[arg-type]
    with pytest.raises(AdapterError):
        build_candidate("ov3", plan, vol, {"mandibular_canal": canal_lm}, metric_names=("clearance_canal_mm",), config=cfg0, collar_height_mm=10**400)  # type: ignore[arg-type]
    with pytest.raises(AdapterError):
        build_candidate(
            "ov4", plan, vol, {"mandibular_canal": canal_lm}, metric_names=("clearance_canal_mm",),
            config=AdapterMeasurementConfig(10**400, 1.0, (1.0, 0.0, 0.0), (0.0, 5.0)),  # type: ignore[arg-type]
        )

    # P2-2: drill_envelope_diameter_mm validates apex_diameter_mm & platform_diameter_mm even when drill_diameter_mm is set
    drill_override = DrillSafetyConfig(SleeveSpec(5.0, 6.0, 5.0, 2.0), DrillKitSpec(3.0), drill_diameter_mm=2.0)
    assert drill_envelope_diameter_mm(plan, drill_override) == pytest.approx(2.0)
    assert drill_envelope_diameter_mm(plan, drill_override, apex_diameter_mm=6.0, platform_diameter_mm=8.0) == pytest.approx(2.0)
    for bad in (float("nan"), -1.0, 0.0, float("inf"), True, False, np.bool_(True), "6.0", 10**400):
        with pytest.raises(SafetyLinkError):
            drill_envelope_diameter_mm(plan, drill_override, apex_diameter_mm=bad)  # type: ignore[arg-type]
        with pytest.raises(SafetyLinkError):
            drill_envelope_diameter_mm(plan, drill_override, platform_diameter_mm=bad)  # type: ignore[arg-type]


# =============================================================================
# 12. AUDIT-V2168 P0-02: Wider Coronal Collar in measure_safety & build_candidate
# =============================================================================


def test_12_v2168_p0_02_wider_coronal_collar_canal_path_pairs_and_adapter() -> None:
    """Backward-compatible wider coronal collar support in measure_safety & adapter.build_candidate."""
    plan = ImplantPlan("standard", 4.0, 10.0, (10.0, 10.0, 5.0), (0.0, 0.0, 1.0), "none", catalog_ref="r")
    path_in_collar = CanalPath(points=np.array([[13.0, 5.0, 5.5], [13.0, 15.0, 5.5]]), radii_mm=0.25)
    path_outside_collar = CanalPath(points=np.array([[15.0, 5.0, 5.5], [15.0, 15.0, 5.5]]), radii_mm=0.25)
    path_beside_body = CanalPath(points=np.array([[13.0, 5.0, 12.0], [13.0, 15.0, 12.0]]), radii_mm=0.25)

    # (A) Validation: invalid collar_height_mm or wider platform without positive collar_height_mm -> SafetyLinkError
    cfg_in = SafetyLinkConfig(canal=CanalSafetyConfig(path_in_collar))
    for bad_h in (None, 0.0, -0.5, 10.0, 12.0, float("nan"), float("inf"), True, False, "2.0", 10**400):
        with pytest.raises(SafetyLinkError):
            measure_safety(
                plan, cfg_in, error_budget_mm=0.0,
                platform_diameter_mm=8.0, collar_height_mm=bad_h,  # type: ignore[arg-type]
            )
    # Platform <= body diameter is valid with collar_height_mm=None or 0.0 (backward compatible)
    sm_same = measure_safety(plan, cfg_in, error_budget_mm=0.0, platform_diameter_mm=4.0, collar_height_mm=0.0)
    assert sm_same.metrics["collision_canal_path"] is False
    assert sm_same.metrics["clearance_canal_path_mm"] == pytest.approx(0.75, abs=1e-5)

    # (B) CanalPath inside Ø8 H=2 collar at (13.0, y, 5.5) (0.5 mm inside collar frustum) -> collision=True, rejected!
    sm_nom = measure_safety(plan, cfg_in, error_budget_mm=0.0)
    assert sm_nom.metrics["collision_canal_path"] is False and sm_nom.metrics["clearance_canal_path_mm"] > 0.5

    sm_col_in = measure_safety(
        plan, cfg_in, error_budget_mm=0.0, platform_diameter_mm=8.0, collar_height_mm=2.0
    )
    assert sm_col_in.metrics["collision_canal_path"] is True
    assert sm_col_in.metrics["clearance_canal_path_mm"] < 0.0
    assert sm_col_in.metrics["clearance_canal_min_effective_mm"] < 0.0
    cons_path = [
        Constraint("P1", "clearance_canal_path_mm", ">=", 0.25, source="synthetic-test"),
        Constraint("P2", "clearance_canal_path_effective_mm", ">=", 0.25, source="synthetic-test"),
        Constraint("P3", "clearance_canal_min_effective_mm", ">=", 0.25, source="synthetic-test"),
        Constraint("P4", "collision_canal_path", "==", False, source="synthetic-test"),
    ]
    assert _decide_single(Candidate("c_in", plan, sm_col_in.metrics), cons_path, "clearance_canal_path_mm").presented == []

    # (C) CanalPath clearly outside collar frustum (both radially outside at x=15.0 AND beside body at z=12.0) passes!
    sm_col_out = measure_safety(
        plan, SafetyLinkConfig(canal=CanalSafetyConfig(path_outside_collar)),
        error_budget_mm=0.0, platform_diameter_mm=8.0, collar_height_mm=2.0,
    )
    assert sm_col_out.metrics["collision_canal_path"] is False
    assert sm_col_out.metrics["clearance_canal_path_mm"] > 0.5
    assert _decide_single(Candidate("c_out", plan, sm_col_out.metrics), cons_path, "clearance_canal_path_mm").presented == ["c_out"]

    sm_col_body = measure_safety(
        plan, SafetyLinkConfig(canal=CanalSafetyConfig(path_beside_body)),
        error_budget_mm=0.0, platform_diameter_mm=8.0, collar_height_mm=2.0,
    )
    assert sm_col_body.metrics["collision_canal_path"] is False
    assert sm_col_body.metrics["clearance_canal_path_mm"] == pytest.approx(0.75, abs=1e-4)
    assert _decide_single(Candidate("c_body", plan, sm_col_body.metrics), cons_path, "clearance_canal_path_mm").presented == ["c_body"]

    # (D) PairSafetyConfig: neighbor Ø4 at x=15.0 overlaps Ø8 collar by 1.0 mm -> overlap=True, dist=0.0, viol>=1, rejected!
    neighbor_hit = ImplantSolid.cylinder("n_hit", (15.0, 10.0, 5.0), (0.0, 0.0, 1.0), 10.0, 4.0)
    neighbor_clear = ImplantSolid.cylinder("n_clr", (17.5, 10.0, 5.0), (0.0, 0.0, 1.0), 10.0, 4.0)
    neighbor_apical = ImplantSolid.cylinder("n_api", (15.0, 10.0, 9.0), (0.0, 0.0, 1.0), 6.0, 4.0)
    cons_pair = [
        Constraint("V0", "pair_violation_count", "==", 0, source="synthetic-test"),
        Constraint("V1", "pair_overlap", "==", False, source="synthetic-test"),
    ]

    sm_pair_nom = measure_safety(
        plan, SafetyLinkConfig(pairs=PairSafetyConfig((neighbor_hit,), 0.5, 20.0)), error_budget_mm=0.0
    )
    assert sm_pair_nom.metrics["pair_overlap"] is False
    assert sm_pair_nom.metrics["pair_min_surface_distance_mm"] == pytest.approx(1.0, abs=1e-5)

    sm_pair_hit = measure_safety(
        plan,
        SafetyLinkConfig(pairs=PairSafetyConfig((neighbor_hit,), 0.5, 20.0)),
        error_budget_mm=0.0,
        platform_diameter_mm=8.0,
        collar_height_mm=2.0,
    )
    assert sm_pair_hit.metrics["pair_overlap"] is True
    assert sm_pair_hit.metrics["pair_min_surface_distance_mm"] == pytest.approx(0.0, abs=1e-9)
    assert sm_pair_hit.metrics["pair_violation_count"] >= 1
    assert _decide_single(Candidate("p_hit", plan, sm_pair_hit.metrics), cons_pair, "pair_min_surface_distance_mm").presented == []

    # Neighbor clearly outside collar (x=17.5 -> 1.5 mm gap) AND neighbor apical to collar (z=9..15 -> 1.0 mm gap) pass!
    sm_pair_clr = measure_safety(
        plan,
        SafetyLinkConfig(pairs=PairSafetyConfig((neighbor_clear,), 0.5, 20.0)),
        error_budget_mm=0.0,
        platform_diameter_mm=8.0,
        collar_height_mm=2.0,
    )
    assert sm_pair_clr.metrics["pair_overlap"] is False
    assert sm_pair_clr.metrics["pair_min_surface_distance_mm"] == pytest.approx(1.5, abs=1e-5)
    assert sm_pair_clr.metrics["pair_violation_count"] == 0

    sm_pair_api = measure_safety(
        plan,
        SafetyLinkConfig(pairs=PairSafetyConfig((neighbor_apical,), 0.5, 20.0)),
        error_budget_mm=0.0,
        platform_diameter_mm=8.0,
        collar_height_mm=2.0,
    )
    assert sm_pair_api.metrics["pair_overlap"] is False
    assert sm_pair_api.metrics["pair_min_surface_distance_mm"] == pytest.approx(1.0, abs=1e-5)
    assert sm_pair_api.metrics["pair_violation_count"] == 0

    # Tilted neighbor violating angle ONLY -> violation_count == 1 (never double-counted across collar + body!)
    tilt_rad = np.radians(25.0)
    neighbor_tilt = ImplantSolid.cylinder(
        "n_tilt", (20.0, 10.0, 5.0), (float(np.sin(tilt_rad)), 0.0, float(np.cos(tilt_rad))), 10.0, 4.0
    )
    sm_pair_tilt = measure_safety(
        plan,
        SafetyLinkConfig(pairs=PairSafetyConfig((neighbor_tilt,), 0.5, 15.0)),
        error_budget_mm=0.0,
        platform_diameter_mm=8.0,
        collar_height_mm=2.0,
    )
    assert sm_pair_tilt.metrics["pair_overlap"] is False
    assert sm_pair_tilt.metrics["pair_violation_count"] == 1

    # (E) Auto-read platform_diameter_mm & collar_height_mm from CatalogReview item + adapter.build_candidate parity!
    class _CollarReviewedItem:
        ref = "r"
        diameter_mm = 4.0
        apex_diameter_mm = 4.0
        length_mm = 10.0
        platform_diameter_mm = 8.0
        collar_height_mm = 2.0

        def matches(self, p):
            return (self.ref, self.diameter_mm, self.length_mm) == (p.catalog_ref, p.diameter_mm, p.length_mm)

    rev_collar = CatalogReview("1", (), (_CollarReviewedItem(),), (), None, None)  # type: ignore[arg-type]
    safety_rev = SafetyLinkConfig(
        canal=CanalSafetyConfig(path_in_collar),
        pairs=PairSafetyConfig((neighbor_hit,), 0.5, 20.0),
        catalog_review=rev_collar,
    )
    sm_auto = measure_safety(plan, safety_rev, error_budget_mm=0.0)
    assert sm_auto.metrics["collision_canal_path"] is True
    assert sm_auto.metrics["clearance_canal_path_mm"] < 0.0
    assert sm_auto.metrics["pair_overlap"] is True
    assert sm_auto.metrics["pair_min_surface_distance_mm"] == pytest.approx(0.0, abs=1e-9)
    assert sm_auto.metrics["pair_violation_count"] >= 1

    # External canal mask with wider-collar CatalogReview requires matching collar_height_mm too!
    with pytest.raises(SafetyLinkError, match="collar_height_mm"):
        measure_safety(
            plan, safety_rev, error_budget_mm=0.0,
            mask_canal_supplied=True, mask_canal_effective_mm=1.0,
            platform_diameter_mm=8.0,
        )

    # adapter.build_candidate forwards platform_diameter_mm & collar_height_mm -> 100% collar parity!
    vol = _make_volume()
    mask_collar = _line_mask(vol, 13.0, 5.5)
    ac_col = build_candidate(
        "ac_collar_full",
        plan,
        vol,
        {"mandibular_canal": mask_collar},
        metric_names=("clearance_canal_mm", "collision_canal") + safety_rev.enabled_metric_names(),
        config=_adapter_cfg(error_budget_mm=0.0),
        safety=safety_rev,
    )
    assert ac_col.metrics["clearance_canal_mm"] == pytest.approx(0.0, abs=1e-9)
    assert ac_col.metrics["collision_canal"] is True
    assert ac_col.metrics["collision_canal_path"] is True
    assert ac_col.metrics["clearance_canal_path_mm"] == pytest.approx(sm_auto.metrics["clearance_canal_path_mm"], abs=1e-9)
    assert ac_col.metrics["pair_overlap"] is True
    assert ac_col.metrics["pair_min_surface_distance_mm"] == pytest.approx(0.0, abs=1e-9)
    assert ac_col.metrics["pair_violation_count"] == sm_auto.metrics["pair_violation_count"]

    # (F) 6-seed SE(3) 1000 mm rigid invariance for coronal collar (CanalPath + PairSafetyConfig)
    for seed in range(6):
        rot, trans = _se3_transform(2168 + seed, t_norm=1000.0)
        p_t = tuple((rot @ np.array([10.0, 10.0, 5.0]) + trans).tolist())
        ax_t = tuple((rot @ np.array([0.0, 0.0, 1.0])).tolist())
        plan_t = ImplantPlan("standard", 4.0, 10.0, p_t, ax_t, "none", catalog_ref="r")
        pts_in = np.array([[13.0, 5.0, 5.5], [13.0, 15.0, 5.5]]) @ rot.T + trans
        n_hit_p = tuple((rot @ np.array([15.0, 10.0, 5.0]) + trans).tolist())
        n_hit_t = ImplantSolid.cylinder("n_hit", n_hit_p, ax_t, 10.0, 4.0)
        sm_t = measure_safety(
            plan_t,
            SafetyLinkConfig(
                canal=CanalSafetyConfig(CanalPath(points=pts_in, radii_mm=0.25)),
                pairs=PairSafetyConfig((n_hit_t,), 0.5, 20.0),
            ),
            error_budget_mm=0.0,
            platform_diameter_mm=8.0,
            collar_height_mm=2.0,
        )
        assert sm_t.metrics["collision_canal_path"] is True, seed
        assert sm_t.metrics["clearance_canal_path_mm"] == pytest.approx(sm_col_in.metrics["clearance_canal_path_mm"], abs=1e-5), seed
        assert sm_t.metrics["pair_overlap"] is True, seed
        assert sm_t.metrics["pair_min_surface_distance_mm"] == pytest.approx(0.0, abs=1e-9), seed


# =============================================================================
# 13. AUDIT-V2164R P0-1: Short-Body Flared Collar Never Undercuts Intermediate Section
# =============================================================================


def test_13_audit_v2164r_p0_1_short_body_flared_collar_never_undercuts_and_se3_invariance() -> None:
    """Exact AUDIT-V2164R P0-1 repro: Ø8 H=9.9995 on Ø4 L10 apex Ø2 vs neighbor (13.8, 10, 14) -> overlap=True, rejected."""
    vol = _make_volume()
    plan = ImplantPlan("standard", 4.0, 10.0, (10.0, 10.0, 5.0), (0.0, 0.0, 1.0), "none", catalog_ref="r")
    cons_pair = (
        Constraint("V0", "pair_violation_count", "==", 0, source="synthetic-test"),
        Constraint("V1", "pair_overlap", "==", False, source="synthetic-test"),
    )

    # Independent analytic radius check at depth 9.0 mm (z = 14.0): 4 - 2*9/9.9995 = 2.199910 -> 0.399910 mm overlap!
    spec = ParametricImplantSpec(4.0, 2.0, 10.0, collar_height_mm=9.9995, platform_diameter_mm=8.0)
    r_d9 = spec.radius_at_depth(9.0)
    assert r_d9 == pytest.approx(4.0 - 2.0 * 9.0 / 9.9995, abs=1e-12)
    assert (r_d9 + 2.0) - 3.8 == pytest.approx(0.399910, abs=1e-6)

    neighbor_hit = ImplantSolid.cylinder("nb_p01", (13.8, 10.0, 14.0), (0.0, 0.0, 1.0), 6.0, 4.0)
    sc_hit = SafetyLinkConfig(pairs=PairSafetyConfig((neighbor_hit,), 0.05, 20.0))

    for hc in (9.998, 9.999, 9.9995, 9.99999):
        sm = measure_safety(
            plan, sc_hit, error_budget_mm=0.0,
            apex_diameter_mm=2.0, platform_diameter_mm=8.0, collar_height_mm=hc,
        )
        ac = build_candidate(
            "probe", plan, vol, {}, metric_names=PAIR_METRICS, config=_adapter_cfg(error_budget_mm=0.0),
            safety=sc_hit, apex_diameter_mm=2.0, platform_diameter_mm=8.0, collar_height_mm=hc,
        )
        for m, cand in ((sm.metrics, Candidate("probe", plan, sm.metrics)), (ac.metrics, ac)):
            assert m["pair_min_surface_distance_mm"] == pytest.approx(0.0, abs=1e-9), hc
            assert m["pair_overlap"] is True, hc
            assert m["pair_violation_count"] >= 1, hc
            assert _decide_single(cand, cons_pair, "pair_min_surface_distance_mm").presented == [], hc

    # Symmetric micro-collar (hc=0.0005 <= 1e-3) with narrow platform Ø2, body Ø4, apex Ø2 vs neighbor at depth 0.5
    neighbor_coronal = ImplantSolid.cylinder("nb_cor", (13.9, 10.0, 5.5), (0.0, 0.0, 1.0), 6.0, 4.0)
    sc_cor = SafetyLinkConfig(pairs=PairSafetyConfig((neighbor_coronal,), 0.05, 20.0))
    sm_micro_col = measure_safety(
        plan, sc_cor, error_budget_mm=0.0,
        apex_diameter_mm=2.0, platform_diameter_mm=2.0, collar_height_mm=0.0005,
    )
    assert sm_micro_col.metrics["pair_overlap"] is True
    assert sm_micro_col.metrics["pair_min_surface_distance_mm"] == pytest.approx(0.0, abs=1e-9)
    assert sm_micro_col.metrics["pair_violation_count"] >= 1

    # Micro-implant (1e-3 < plan_len <= 2e-3) where both hc and body_len are <= 1e-3
    micro_plan = ImplantPlan("standard", 4.0, 1.5e-3, (10.0, 10.0, 5.0), (0.0, 0.0, 1.0), "none", catalog_ref="r")
    sc_at_5 = SafetyLinkConfig(
        pairs=PairSafetyConfig((ImplantSolid.cylinder("nb_5", (15.0, 10.0, 5.0), (0.0, 0.0, 1.0), 6.0, 4.0),), 0.05, 20.0)
    )
    sm_both_micro = measure_safety(
        micro_plan, sc_at_5, error_budget_mm=0.0,
        apex_diameter_mm=2.0, platform_diameter_mm=8.0, collar_height_mm=0.75e-3,
    )
    assert sm_both_micro.metrics["pair_overlap"] is True
    assert sm_both_micro.metrics["pair_min_surface_distance_mm"] == pytest.approx(0.0, abs=1e-9)

    # Unrepresentable sub-SIZE_MIN_MM total implant length fails closed to None (and rejected by decide)
    sub_min_plan = ImplantPlan("standard", 4.0, 0.5e-3, (10.0, 10.0, 5.0), (0.0, 0.0, 1.0), "none", catalog_ref="r")
    sm_sub_min = measure_safety(
        sub_min_plan, sc_cor, error_budget_mm=0.0,
        apex_diameter_mm=2.0, platform_diameter_mm=8.0, collar_height_mm=0.25e-3,
    )
    for k in PAIR_METRICS:
        assert sm_sub_min.metrics[k] is None
    assert _decide_single(Candidate("probe", sub_min_plan, sm_sub_min.metrics), cons_pair, "pair_min_surface_distance_mm").presented == []

    # External non-overlapping control neighbor at (14.5, 10, 14) -> ~0.30 mm gap (> 0.05 mm), presented=['probe']!
    neighbor_clear = ImplantSolid.cylinder("nb_clr", (14.5, 10.0, 14.0), (0.0, 0.0, 1.0), 6.0, 4.0)
    sc_clear = SafetyLinkConfig(pairs=PairSafetyConfig((neighbor_clear,), 0.05, 20.0))
    ac_clear = build_candidate(
        "probe", plan, vol, {}, metric_names=PAIR_METRICS, config=_adapter_cfg(error_budget_mm=0.0),
        safety=sc_clear, apex_diameter_mm=2.0, platform_diameter_mm=8.0, collar_height_mm=9.9995,
    )
    assert ac_clear.metrics["pair_overlap"] is False
    assert ac_clear.metrics["pair_violation_count"] == 0
    assert ac_clear.metrics["pair_min_surface_distance_mm"] > 0.25
    assert _decide_single(ac_clear, cons_pair, "pair_min_surface_distance_mm").presented == ["probe"]

    # 6-seed SE(3) 1000 mm rigid invariance for P0-1
    base_aff = np.diag([0.25, 0.25, 0.25, 1.0])
    for seed in range(6):
        rot, trans = _se3_transform(3101 + seed, t_norm=1000.0)
        se3 = np.eye(4, dtype=np.float64)
        se3[:3, :3], se3[:3, 3] = rot, trans
        vol_t = _make_volume(se3 @ base_aff)
        p_t = tuple((rot @ np.array([10.0, 10.0, 5.0]) + trans).tolist())
        ax_t = tuple((rot @ np.array([0.0, 0.0, 1.0])).tolist())
        bl_t = tuple((rot @ np.array([1.0, 0.0, 0.0])).tolist())
        nb_p = tuple((rot @ np.array([13.8, 10.0, 14.0]) + trans).tolist())
        plan_t = ImplantPlan("standard", 4.0, 10.0, p_t, ax_t, "none", catalog_ref="r")
        sc_t = SafetyLinkConfig(pairs=PairSafetyConfig((ImplantSolid.cylinder("nb", nb_p, ax_t, 6.0, 4.0),), 0.05, 20.0))
        ac_t = build_candidate(
            "probe", plan_t, vol_t, {}, metric_names=PAIR_METRICS,
            config=_adapter_cfg(error_budget_mm=0.0, bl_dir_lps=bl_t),
            safety=sc_t, apex_diameter_mm=2.0, platform_diameter_mm=8.0, collar_height_mm=9.9995,
        )
        assert ac_t.metrics["pair_overlap"] is True, seed
        assert ac_t.metrics["pair_min_surface_distance_mm"] == pytest.approx(0.0, abs=1e-9), seed
        assert ac_t.metrics["pair_violation_count"] >= 1, seed


# =============================================================================
# 14. AUDIT-V2164R P0-2: Positive Collar Preserved Independently of Platform Flare
# =============================================================================


def test_14_audit_v2164r_p0_2_positive_collar_preserved_without_platform_flare_and_se3_invariance() -> None:
    """Exact AUDIT-V2164R P0-2 repro: H=2, apex=2 on Ø4 L10 with platform=4/None/3.5/4+5e-10 vs (13.9, 10, 7)."""
    vol = _make_volume()
    plan = ImplantPlan("standard", 4.0, 10.0, (10.0, 10.0, 5.0), (0.0, 0.0, 1.0), "none", catalog_ref="r")
    cons_pair = (
        Constraint("V0", "pair_violation_count", "==", 0, source="synthetic-test"),
        Constraint("V1", "pair_overlap", "==", False, source="synthetic-test"),
    )
    neighbor_hit = ImplantSolid.cylinder("nb_p02", (13.9, 10.0, 7.0), (0.0, 0.0, 1.0), 6.0, 4.0)
    sc_hit = SafetyLinkConfig(pairs=PairSafetyConfig((neighbor_hit,), 0.05, 20.0))

    for plat_v in (4.0, None, 3.5, 4.0000000005, 4.000000002):
        spec = ParametricImplantSpec(4.0, 2.0, 10.0, collar_height_mm=2.0, platform_diameter_mm=plat_v)
        assert spec.radius_at_depth(2.0) == pytest.approx(2.0, abs=1e-12)
        sm = measure_safety(
            plan, sc_hit, error_budget_mm=0.0,
            apex_diameter_mm=2.0, platform_diameter_mm=plat_v, collar_height_mm=2.0,
        )
        ac = build_candidate(
            "probe", plan, vol, {}, metric_names=PAIR_METRICS, config=_adapter_cfg(error_budget_mm=0.0),
            safety=sc_hit, apex_diameter_mm=2.0, platform_diameter_mm=plat_v, collar_height_mm=2.0,
        )
        for m, cand in ((sm.metrics, Candidate("probe", plan, sm.metrics)), (ac.metrics, ac)):
            assert m["pair_min_surface_distance_mm"] == pytest.approx(0.0, abs=1e-9), plat_v
            assert m["pair_overlap"] is True, plat_v
            assert m["pair_violation_count"] >= 1, plat_v
            assert _decide_single(cand, cons_pair, "pair_min_surface_distance_mm").presented == [], plat_v

    # Auto-read from CatalogReview item when platform_diameter_mm is None/4.0 and collar_height_mm=2.0
    class _EqualCollarItem:
        ref = "r"
        diameter_mm = 4.0
        apex_diameter_mm = 2.0
        length_mm = 10.0
        platform_diameter_mm = None
        collar_height_mm = 2.0

        def matches(self, p):
            return (self.ref, self.diameter_mm, self.length_mm) == (p.catalog_ref, p.diameter_mm, p.length_mm)

    sc_rev = SafetyLinkConfig(
        pairs=PairSafetyConfig((neighbor_hit,), 0.05, 20.0),
        catalog_review=CatalogReview("1", (), (_EqualCollarItem(),), (), None, None),  # type: ignore[arg-type]
    )
    ac_rev = build_candidate(
        "probe", plan, vol, {}, metric_names=PAIR_METRICS, config=_adapter_cfg(error_budget_mm=0.0), safety=sc_rev
    )
    assert ac_rev.metrics["pair_overlap"] is True
    assert ac_rev.metrics["pair_min_surface_distance_mm"] == pytest.approx(0.0, abs=1e-9)

    # Narrower platform_diameter_mm=3.5 without positive collar_height_mm also fails closed
    for bad_h in (None, 0.0):
        with pytest.raises(SafetyLinkError, match="collar_height_mm"):
            measure_safety(plan, sc_hit, error_budget_mm=0.0, platform_diameter_mm=3.5, collar_height_mm=bad_h)

    # Clear neighbor at (14.1, 10, 7) -> exact 0.1 mm gap (> 0.05 mm), presented=['probe']
    neighbor_clear = ImplantSolid.cylinder("nb_p02_clr", (14.1, 10.0, 7.0), (0.0, 0.0, 1.0), 6.0, 4.0)
    sc_clear = SafetyLinkConfig(pairs=PairSafetyConfig((neighbor_clear,), 0.05, 20.0))
    ac_clear = build_candidate(
        "probe", plan, vol, {}, metric_names=PAIR_METRICS, config=_adapter_cfg(error_budget_mm=0.0),
        safety=sc_clear, apex_diameter_mm=2.0, platform_diameter_mm=4.0, collar_height_mm=2.0,
    )
    assert ac_clear.metrics["pair_overlap"] is False
    assert ac_clear.metrics["pair_violation_count"] == 0
    assert ac_clear.metrics["pair_min_surface_distance_mm"] == pytest.approx(0.1, abs=1e-5)
    assert _decide_single(ac_clear, cons_pair, "pair_min_surface_distance_mm").presented == ["probe"]

    # 6-seed SE(3) 1000 mm rigid invariance for P0-2
    base_aff = np.diag([0.25, 0.25, 0.25, 1.0])
    for seed in range(6):
        rot, trans = _se3_transform(3102 + seed, t_norm=1000.0)
        se3 = np.eye(4, dtype=np.float64)
        se3[:3, :3], se3[:3, 3] = rot, trans
        vol_t = _make_volume(se3 @ base_aff)
        p_t = tuple((rot @ np.array([10.0, 10.0, 5.0]) + trans).tolist())
        ax_t = tuple((rot @ np.array([0.0, 0.0, 1.0])).tolist())
        bl_t = tuple((rot @ np.array([1.0, 0.0, 0.0])).tolist())
        nb_p = tuple((rot @ np.array([13.9, 10.0, 7.0]) + trans).tolist())
        plan_t = ImplantPlan("standard", 4.0, 10.0, p_t, ax_t, "none", catalog_ref="r")
        sc_t = SafetyLinkConfig(pairs=PairSafetyConfig((ImplantSolid.cylinder("nb", nb_p, ax_t, 6.0, 4.0),), 0.05, 20.0))
        ac_t = build_candidate(
            "probe", plan_t, vol_t, {}, metric_names=PAIR_METRICS,
            config=_adapter_cfg(error_budget_mm=0.0, bl_dir_lps=bl_t),
            safety=sc_t, apex_diameter_mm=2.0, platform_diameter_mm=4.0, collar_height_mm=2.0,
        )
        assert ac_t.metrics["pair_overlap"] is True, seed
        assert ac_t.metrics["pair_min_surface_distance_mm"] == pytest.approx(0.0, abs=1e-9), seed


# =============================================================================
# 15. AUDIT-V2164R P1-1: Path-Only Drill Leaving Volume FOV Fails Closed
# =============================================================================


def test_15_audit_v2164r_p1_1_path_only_drill_fov_containment_and_se3_invariance() -> None:
    """Exact AUDIT-V2164R P1-1 repro: entry (10, 10, 14) (body z=24, drill z=27 > FOV 25), P(20, 22), no mask -> None & rejected."""
    vol = _make_volume()
    path = CanalPath(points=np.array([[20.0, 5.0, 22.0], [20.0, 15.0, 22.0]]), radii_mm=0.25)
    drill_cfg = DrillSafetyConfig(SleeveSpec(5.0, 6.0, 5.0, 2.0), DrillKitSpec(3.0))
    safety = SafetyLinkConfig(canal=CanalSafetyConfig(path, drill_cfg))
    all_names = safety.enabled_metric_names()

    def _canal_rules(names: Sequence[str], lb: float = 0.5) -> list[Constraint]:
        return [
            Constraint(f"C_{k}", k, ">=", lb, source="synthetic-test")
            if k.startswith("clearance_")
            else Constraint(f"F_{k}", k, "==", False, source="synthetic-test")
            for k in names
        ]

    # (A) Exact repro: axial drill breach z=27 > 25 with NO mask -> 4 nulls & rejected across all metric subsets!
    plan_oob = ImplantPlan("standard", 4.0, 10.0, (10.0, 10.0, 14.0), (0.0, 0.0, 1.0), "none", catalog_ref="r")
    ac_oob = build_candidate("probe", plan_oob, vol, {}, metric_names=all_names, config=_adapter_cfg(error_budget_mm=0.0), safety=safety)
    assert ac_oob.metrics["clearance_drill_canal_mm"] is None
    assert ac_oob.metrics["clearance_drill_canal_effective_mm"] is None
    assert ac_oob.metrics["collision_drill_canal"] is None
    assert ac_oob.metrics["clearance_canal_min_effective_mm"] is None
    assert _decide_single(ac_oob, _canal_rules(all_names), "clearance_canal_min_effective_mm").presented == []

    for sub_names in (
        ("clearance_drill_canal_mm", "clearance_drill_canal_effective_mm", "collision_drill_canal"),
        ("clearance_canal_min_effective_mm",),
    ):
        ac_sub = build_candidate("probe", plan_oob, vol, {}, metric_names=sub_names, config=_adapter_cfg(error_budget_mm=0.0), safety=safety)
        assert all(ac_sub.metrics[k] is None for k in sub_names)
        assert _decide_single(ac_sub, _canal_rules(sub_names), sub_names[0]).presented == []

    # (B) Radial rim breach by 0.0005 mm (x=1.9995, r_drill=2.0 -> -0.0005 < 0) with NO mask -> 4 nulls & rejected!
    plan_rim = ImplantPlan("standard", 4.0, 10.0, (1.9995, 10.0, 5.0), (0.0, 0.0, 1.0), "none", catalog_ref="r")
    ac_rim = build_candidate("probe", plan_rim, vol, {}, metric_names=all_names, config=_adapter_cfg(error_budget_mm=0.0), safety=safety)
    assert ac_rim.metrics["clearance_drill_canal_mm"] is None
    assert ac_rim.metrics["clearance_canal_min_effective_mm"] is None

    # (C) Direct measure_safety(..., drill_in_fov=False) & non-bool validation
    sm_oob = measure_safety(plan_oob, safety, error_budget_mm=0.0, drill_in_fov=False)
    assert sm_oob.metrics["clearance_drill_canal_mm"] is None
    assert sm_oob.metrics["clearance_canal_min_effective_mm"] is None
    with pytest.raises(SafetyLinkError, match="drill_in_fov"):
        measure_safety(plan_oob, safety, error_budget_mm=0.0, drill_in_fov="no")  # type: ignore[arg-type]

    # (D) In-FOV positive control: entry (10, 10, 11) (body z=21, drill z=24 <= 25), P(20, 22), no mask -> 7.75 mm & presented!
    plan_in = ImplantPlan("standard", 4.0, 10.0, (10.0, 10.0, 11.0), (0.0, 0.0, 1.0), "none", catalog_ref="r")
    ac_in = build_candidate("probe", plan_in, vol, {}, metric_names=all_names, config=_adapter_cfg(error_budget_mm=0.0), safety=safety)
    assert ac_in.metrics["clearance_drill_canal_mm"] == pytest.approx(7.75, abs=1e-6)
    assert ac_in.metrics["collision_drill_canal"] is False
    assert ac_in.metrics["clearance_canal_min_effective_mm"] == pytest.approx(7.75, abs=1e-6)
    assert _decide_single(ac_in, _canal_rules(all_names), "clearance_canal_min_effective_mm").presented == ["probe"]

    # (E) 6-seed SE(3) 1000 mm rigid invariance for P1-1
    base_aff = np.diag([0.25, 0.25, 0.25, 1.0])
    for seed in range(6):
        rot, trans = _se3_transform(3111 + seed, t_norm=1000.0)
        se3 = np.eye(4, dtype=np.float64)
        se3[:3, :3], se3[:3, 3] = rot, trans
        vol_t = _make_volume(se3 @ base_aff)
        p_t = tuple((rot @ np.array([10.0, 10.0, 14.0]) + trans).tolist())
        ax_t = tuple((rot @ np.array([0.0, 0.0, 1.0])).tolist())
        bl_t = tuple((rot @ np.array([1.0, 0.0, 0.0])).tolist())
        pts_t = np.array([[20.0, 5.0, 22.0], [20.0, 15.0, 22.0]]) @ rot.T + trans
        sc_t = SafetyLinkConfig(canal=CanalSafetyConfig(CanalPath(points=pts_t, radii_mm=0.25), drill_cfg))
        ac_t = build_candidate(
            "probe",
            ImplantPlan("standard", 4.0, 10.0, p_t, ax_t, "none", catalog_ref="r"),
            vol_t,
            {},
            metric_names=all_names,
            config=_adapter_cfg(error_budget_mm=0.0, bl_dir_lps=bl_t),
            safety=sc_t,
        )
        assert ac_t.metrics["clearance_drill_canal_mm"] is None, seed
        assert ac_t.metrics["clearance_canal_min_effective_mm"] is None, seed


# =============================================================================
# 16. AUDIT-V2164R P1-2: Ambiguous / Malformed Duplicate CatalogReview Rows Fail Closed
# =============================================================================


def test_16_audit_v2164r_p1_2_catalog_review_ambiguous_or_malformed_duplicates_fail_closed() -> None:
    """Exact AUDIT-V2164R P1-2 repro: conflicting (3, 6)/(6, 3) or malformed (3, NaN)/(NaN, 3) raise SafetyLinkError."""
    vol = _make_volume()
    mask = _line_mask(vol, 12.5, 14.5)
    plan3 = ImplantPlan("standard", 3.0, 10.0, (10.0, 10.0, 5.0), (0.0, 0.0, 1.0), "none", catalog_ref="r")
    cfg0 = _adapter_cfg(error_budget_mm=0.0)

    class _MalformedDupRow:
        def __init__(self, ref: str, diam: object, apex: object, length: float):
            self.ref = ref
            self.diameter_mm = diam
            self.apex_diameter_mm = apex
            self.length_mm = length
            self.platform_diameter_mm = None
            self.collar_height_mm = None

        def matches(self, p):
            return (self.ref, self.diameter_mm, self.length_mm) == (p.catalog_ref, p.diameter_mm, p.length_mm)

    # Valid conflicting duplicate ReviewedImplant rows fail closed in safety_link/adapter
    for ap0, ap1 in ((3.0, 6.0), (6.0, 3.0)):
        rows = (ReviewedImplant("r", 3.0, ap0, 10.0), ReviewedImplant("r", 3.0, ap1, 10.0))
        rev = CatalogReview("1", (), rows, (), None, None)
        sc = SafetyLinkConfig(catalog_review=rev)
        with pytest.raises(SafetyLinkError):
            resolve_envelope_diameter_mm(plan3, sc)
        with pytest.raises(SafetyLinkError):
            measure_safety(plan3, sc, error_budget_mm=0.0)
        with pytest.raises(SafetyLinkError):
            build_candidate(
                "probe", plan3, vol, {"mandibular_canal": mask},
                metric_names=("clearance_canal_mm", "collision_canal"), config=cfg0, safety=sc,
            )

    # Malformed apex values rejected at ReviewedImplant construction AND via malformed duplicate row fixtures in safety_link
    malformed_apex_pairs = (
        (3.0, float("nan")),
        (float("nan"), 3.0),
        (3.0, float("inf")),
        (3.0, -3.0),
        (3.0, 0.0),
        (3.0, True),
        (3.0, np.bool_(True)),
        (3.0, "6.0"),
        (3.0, 10**400),
        (3.0, None),
    )
    for ap0, ap1 in malformed_apex_pairs:
        bad_v = ap1 if ap0 == 3.0 else ap0
        with pytest.raises(CatalogError):
            ReviewedImplant("r", 3.0, bad_v, 10.0)  # type: ignore[arg-type]
        rows_m = (_MalformedDupRow("r", 3.0, ap0, 10.0), _MalformedDupRow("r", 3.0, ap1, 10.0))
        rev_m = CatalogReview("1", (), rows_m, (), None, None)  # type: ignore[arg-type]
        sc_m = SafetyLinkConfig(catalog_review=rev_m)
        with pytest.raises(SafetyLinkError):
            resolve_envelope_diameter_mm(plan3, sc_m)
        with pytest.raises(SafetyLinkError):
            measure_safety(plan3, sc_m, error_budget_mm=0.0)
        with pytest.raises(SafetyLinkError):
            build_candidate(
                "probe", plan3, vol, {"mandibular_canal": mask},
                metric_names=("clearance_canal_mm", "collision_canal"), config=cfg0, safety=sc_m,
            )

    # Second row with boolean diameter_mm=True matching plan.diameter_mm=1.0 in Python
    plan1 = ImplantPlan("standard", 1.0, 10.0, (10.0, 10.0, 5.0), (0.0, 0.0, 1.0), "none", catalog_ref="r1")
    with pytest.raises(CatalogError):
        ReviewedImplant("r1", True, 1.0, 10.0)  # type: ignore[arg-type]
    rev_bool2 = CatalogReview(
        "1", (), (ReviewedImplant("r1", 1.0, 1.0, 10.0), _MalformedDupRow("r1", True, 1.0, 10.0)), (), None, None  # type: ignore[arg-type]
    )
    with pytest.raises(SafetyLinkError):
        measure_safety(plan1, SafetyLinkConfig(catalog_review=rev_bool2), error_budget_mm=0.0)

    # Conflicting coronal platform/collar attributes on duplicate duck-typed rows (both orders)
    class _DuckRow:
        def __init__(self, plat=None, collar=None):
            self.ref = "r"
            self.diameter_mm = 3.0
            self.apex_diameter_mm = 3.0
            self.length_mm = 10.0
            self.platform_diameter_mm = plat
            self.collar_height_mm = collar

        def matches(self, p):
            return (self.ref, self.diameter_mm, self.length_mm) == (p.catalog_ref, p.diameter_mm, p.length_mm)

    for r_pair in (
        (_DuckRow(None, None), _DuckRow(6.0, 2.0)),
        (_DuckRow(6.0, 2.0), _DuckRow(None, None)),
        (_DuckRow(6.0, 1.0), _DuckRow(6.0, 2.0)),
        (_DuckRow(None, None), _DuckRow(3.0, 2.0)),
    ):
        sc_duck = SafetyLinkConfig(catalog_review=CatalogReview("1", (), r_pair, (), None, None))  # type: ignore[arg-type]
        with pytest.raises(SafetyLinkError):
            measure_safety(plan3, sc_duck, error_budget_mm=0.0)

    # Identical duplicates remain unambiguous!
    rev_dup6 = CatalogReview("1", (), (ReviewedImplant("r", 3.0, 6.0, 10.0), ReviewedImplant("r", 3.0, 6.0, 10.0)), (), None, None)
    ac_dup6 = build_candidate(
        "probe", plan3, vol, {"mandibular_canal": mask},
        metric_names=("clearance_canal_mm", "collision_canal"), config=cfg0, safety=SafetyLinkConfig(catalog_review=rev_dup6),
    )
    assert ac_dup6.metrics["clearance_canal_mm"] == pytest.approx(0.0, abs=1e-9)
    assert ac_dup6.metrics["collision_canal"] is True

    rev_dup3 = CatalogReview("1", (), (ReviewedImplant("r", 3.0, 3.0, 10.0), ReviewedImplant("r", 3.0, 3.0, 10.0)), (), None, None)
    ac_dup3 = build_candidate(
        "probe", plan3, vol, {"mandibular_canal": mask},
        metric_names=("clearance_canal_mm", "collision_canal"), config=cfg0, safety=SafetyLinkConfig(catalog_review=rev_dup3),
    )
    assert ac_dup3.metrics["clearance_canal_mm"] == pytest.approx(0.497, abs=0.01)
    assert ac_dup3.metrics["collision_canal"] is False


# =============================================================================
# 17. AUDIT-V2164R P2-1, P2-2 & P2-3: K7 Sampling Parity, Tip-Zero Effective & Mask Contradictions
# =============================================================================


def test_17_audit_v2164r_p2_1_k7_sampling_parity_p2_2_tip_zero_effective_and_p2_3_contradictory_mask_args() -> None:
    """Closes AUDIT-V2164R P2-1 (step=0.25 parity), P2-2 (tip=0, budget=0.1234 parity) & P2-3 (contradictory mask kwargs)."""
    vol = _make_volume()
    bone_lm = _bone_mask(vol)

    def _canal_rules(names: Sequence[str], lb: float) -> list[Constraint]:
        return [
            Constraint(f"C_{k}", k, ">=", lb, source="synthetic-test")
            if k.startswith("clearance_")
            else Constraint(f"F_{k}", k, "==", False, source="synthetic-test")
            for k in names
            if "canal" in k
        ]

    # --- P2-1: K7 sampling parity at surface_step_mm=0.25 vs 0.1 (entry z=5.2, M(10, 18.75), P(10, 24)) ---
    mask_p21 = _line_mask(vol, 10.0, 18.75)
    path_far = CanalPath(points=np.array([[10.0, 5.0, 24.0], [10.0, 15.0, 24.0]]), radii_mm=0.25)
    sc_p21 = SafetyLinkConfig(
        canal=CanalSafetyConfig(path_far, DrillSafetyConfig(SleeveSpec(5.0, 6.0, 5.0, 2.0), DrillKitSpec(3.0)))
    )
    drill_ref = Implant((10.0, 10.0, 5.2), (10.0, 10.0, 18.2), 4.0, "r")
    assert conservative_clearance_bound_mm(drill_ref, vol.spacing, 0.25) == pytest.approx(0.610259, abs=1e-6)
    assert conservative_clearance_bound_mm(drill_ref, vol.spacing, 0.1) == pytest.approx(0.503911, abs=1e-6)

    names_p21 = ("clearance_canal_mm", "clearance_canal_effective_mm", "collision_canal") + sc_p21.enabled_metric_names()
    for step, exp_drill_clr, exp_presented in ((0.25, 0.0, []), (0.1, 0.046, ["probe"])):
        inp = PlannerInput(
            case_ref=f"v2164r_p21_{int(round(step * 100))}",
            volume=vol,
            masks=AnatomyMasks(bone=bone_lm, mandibular_canal=mask_p21),
            prosthetic=ProstheticTarget(46, (10.0, 10.0, 5.2), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)),
            catalog=(CatalogItem("M", "X", "r", 4.0, 10.0, "standard", "P", 4.0),),
            catalog_meta=CatalogMetadata("T", "1", REVIEWER, "s"),
            config=PlannerConfig(
                SearchGridConfig((0.0,), (0.0,), (0.0,), (0.0,), (0.0,), 2),
                MeasurementConfig("1", REVIEWER, 1.0, 0.0, surface_step_mm=step),
                safety=sc_p21,
            ),
        )
        pc = plan_with_diagnostics(inp).candidates[0]
        cfg_step = AdapterMeasurementConfig(0.0, 1.0, (1.0, 0.0, 0.0), (0.0, 5.0, 10.0), surface_step_mm=step)
        ac_cfg = build_candidate(
            "probe", pc.plan, vol, {"bone": bone_lm, "mandibular_canal": mask_p21},
            metric_names=names_p21, config=cfg_step, safety=sc_p21,
        )
        ac_kw = build_candidate(
            "probe", pc.plan, vol, {"bone": bone_lm, "mandibular_canal": mask_p21},
            metric_names=names_p21, config=_adapter_cfg(error_budget_mm=0.0), safety=sc_p21, surface_step_mm=step,
        )
        assert ac_cfg.metrics == ac_kw.metrics
        for k in names_p21:
            assert ac_cfg.metrics[k] == pc.metrics[k], (step, k)
        assert ac_cfg.metrics["clearance_drill_canal_mm"] == pytest.approx(exp_drill_clr, abs=1e-9)
        assert ac_cfg.metrics["collision_drill_canal"] is False
        rules_002 = _canal_rules(names_p21, 0.02)
        pc_probe = Candidate("probe", pc.plan, {k: pc.metrics[k] for k in names_p21})
        assert _decide_single(pc_probe, rules_002, "clearance_canal_min_effective_mm").presented == exp_presented
        assert _decide_single(ac_cfg, rules_002, "clearance_canal_min_effective_mm").presented == exp_presented

    # Invalid or conflicting surface_step_mm fails closed with AdapterError
    for bad_step in (0.0, -0.1, float("nan"), float("inf"), True, "0.25", 10**400):
        with pytest.raises(AdapterError):
            build_candidate(
                "bad", pc.plan, vol, {"mandibular_canal": mask_p21},
                metric_names=("clearance_canal_mm",),
                config=AdapterMeasurementConfig(0.0, 1.0, (1.0, 0.0, 0.0), (0.0, 5.0), surface_step_mm=bad_step),  # type: ignore[arg-type]
            )
    with pytest.raises(AdapterError, match="surface_step_mm"):
        build_candidate(
            "conflict", pc.plan, vol, {"mandibular_canal": mask_p21},
            metric_names=("clearance_canal_mm",),
            config=AdapterMeasurementConfig(0.0, 1.0, (1.0, 0.0, 0.0), (0.0, 5.0), surface_step_mm=0.2),
            surface_step_mm=0.25,
        )

    # --- P2-2: Tip-zero effective parity (tip=0, M(10, 15.25), P(10, 24), budget=0.1234) ---
    plan0 = ImplantPlan("standard", 4.0, 10.0, (10.0, 10.0, 5.0), (0.0, 0.0, 1.0), "none", catalog_ref="r")
    mask_p22 = _line_mask(vol, 10.0, 15.25)
    sc_p22 = SafetyLinkConfig(
        canal=CanalSafetyConfig(path_far, DrillSafetyConfig(SleeveSpec(5.0, 6.0, 5.0, 2.0), DrillKitSpec(0.0)))
    )
    names_p22 = ("clearance_canal_mm", "clearance_canal_effective_mm", "collision_canal") + sc_p22.enabled_metric_names()
    ac_p22 = build_candidate(
        "probe", plan0, vol, {"bone": bone_lm, "mandibular_canal": mask_p22},
        metric_names=names_p22, config=_adapter_cfg(error_budget_mm=0.1234), safety=sc_p22,
    )
    assert ac_p22.metrics["clearance_canal_mm"] == 0.0 and ac_p22.metrics["collision_canal"] is False
    assert ac_p22.metrics["clearance_drill_canal_mm"] == 0.0 and ac_p22.metrics["collision_drill_canal"] is False
    assert ac_p22.metrics["clearance_canal_effective_mm"] == -0.1234
    assert ac_p22.metrics["clearance_drill_canal_effective_mm"] == -0.1234
    assert ac_p22.metrics["clearance_canal_min_effective_mm"] == -0.1234

    # --- P2-3: Contradictory direct measure_safety mask arguments ---
    path_p23 = CanalPath(points=np.array([[10.0, 5.0, 22.0], [10.0, 15.0, 22.0]]), radii_mm=0.25)
    sc_p23 = SafetyLinkConfig(canal=CanalSafetyConfig(path_p23))
    sc_p23_drill = SafetyLinkConfig(
        canal=CanalSafetyConfig(path_p23, DrillSafetyConfig(SleeveSpec(5.0, 6.0, 5.0, 2.0), DrillKitSpec(3.0)))
    )
    for sc_use in (sc_p23, sc_p23_drill, SafetyLinkConfig()):
        with pytest.raises(SafetyLinkError, match="mask_canal_supplied"):
            measure_safety(plan0, sc_use, error_budget_mm=0.5, mask_canal_effective_mm=-0.5)
        with pytest.raises(SafetyLinkError, match="mask_canal_supplied"):
            measure_safety(plan0, sc_use, error_budget_mm=0.5, mask_canal_mm=0.0)
        with pytest.raises(SafetyLinkError, match="mask_canal_supplied"):
            measure_safety(plan0, sc_use, error_budget_mm=0.5, mask_canal_collision=False)

    # Also reject drill_mask_canal_* when BOTH mask_canal_supplied=False and drill_mask_canal_supplied=False
    with pytest.raises(SafetyLinkError, match="drill_mask_canal_supplied"):
        measure_safety(plan0, sc_p23_drill, error_budget_mm=0.5, drill_mask_canal_effective_mm=-0.5)

    # Also reject forged body-mask kwargs when mask_canal_supplied=True
    with pytest.raises(SafetyLinkError, match="mask_canal_mm"):
        measure_safety(plan0, sc_p23, error_budget_mm=0.5, mask_canal_supplied=True, mask_canal_mm=-0.1, mask_canal_effective_mm=-0.6)
    with pytest.raises(SafetyLinkError, match="mask_canal_effective_mm"):
        measure_safety(plan0, sc_p23, error_budget_mm=0.5, mask_canal_supplied=True, mask_canal_mm=0.0, mask_canal_effective_mm=2.0)
    with pytest.raises(SafetyLinkError, match="mask_canal_collision"):
        measure_safety(plan0, sc_p23, error_budget_mm=0.5, mask_canal_supplied=True, mask_canal_mm=0.5, mask_canal_effective_mm=0.0, mask_canal_collision=True)

    # Setting mask_canal_supplied=True with drill enabled & no drill-mask check yields None & rejection!
    sm_p23_true = measure_safety(plan0, sc_p23_drill, error_budget_mm=0.5, mask_canal_supplied=True, mask_canal_effective_mm=-0.5)
    assert sm_p23_true.metrics["clearance_drill_canal_mm"] is None
    assert sm_p23_true.metrics["clearance_canal_min_effective_mm"] is None
    cand_p23 = Candidate("probe", plan0, sm_p23_true.metrics)
    assert _decide_single(cand_p23, _canal_rules(tuple(sm_p23_true.metrics), 0.25), "clearance_canal_min_effective_mm").presented == []


# =============================================================================
# 18. AUDIT-V2164R2 Closure: P0-1, P1-1, P1-2, P2-1..P2-5
# =============================================================================


def test_18_audit_v2164r2_p0_1_default_drill_envelope_collar_parity_9_poses() -> None:
    """AUDIT-V2164R2 P0-1: Ø4 body / Ø8 H2 collar / M(13, 17.5) default drill Ø8 rejects in BOTH planner & adapter across 9/9 SE(3) 1000 mm poses."""
    def _canal_rules(names: Sequence[str], lb: float) -> list[Constraint]:
        return [
            Constraint(f"C_{k}", k, ">=", lb, source="synthetic-test")
            if k.startswith("clearance_")
            else Constraint(f"F_{k}", k, "==", False, source="synthetic-test")
            for k in names
            if "canal" in k
        ]

    poses: list[tuple[int, np.ndarray, np.ndarray]] = [(0, np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64))]
    for idx in range(8):
        rot, trans = _se3_transform(42640 + idx, t_norm=1000.0)
        poses.append((idx + 1, rot, trans))

    it8 = CatalogItem("M", "X", "r", 4.0, 10.0, "standard", "P", apex_diameter_mm=4.0, platform_diameter_mm=8.0, collar_height_mm=2.0)

    for pose_idx, rot, trans in poses:
        pt = lambda xyz: tuple((rot @ np.asarray(xyz, dtype=np.float64) + trans).tolist())
        aff = np.eye(4, dtype=np.float64)
        aff[:3, :3] = rot * 0.25
        aff[:3, 3] = trans
        vol = Volume(np.zeros((101, 101, 101), dtype=np.float32), aff, (0.25, 0.25, 0.25), f"r2p01-{pose_idx}", {})
        bone = np.zeros(vol.data.shape, dtype=bool)
        bone[:, :, 12:69] = True
        bone_lm = LabelMap(bone, aff)
        canal_lm = _line_mask(vol, 13.0, 17.5)
        path_far = CanalPath(points=np.array([pt([10.0, 5.0, 24.0]), pt([10.0, 15.0, 24.0])]), radii_mm=0.25)
        ax = tuple(rot[:, 2].tolist())
        bl = tuple(rot[:, 0].tolist())

        # Default drill (None -> Ø8 envelope): BOTH planner and adapter return 0.0, collision=True, rejected
        sc_def = SafetyLinkConfig(
            canal=CanalSafetyConfig(path_far, DrillSafetyConfig(SleeveSpec(9.0, 10.0, 5.0, 2.0), DrillKitSpec(3.0)))
        )
        names = ("clearance_canal_mm", "clearance_canal_effective_mm", "collision_canal") + sc_def.enabled_metric_names()
        rules = _canal_rules(names, 0.25)
        inp = PlannerInput(
            case_ref=f"r2p01-{pose_idx}",
            volume=vol,
            masks=AnatomyMasks(bone=bone_lm, mandibular_canal=canal_lm),
            prosthetic=ProstheticTarget(46, pt([10.0, 10.0, 5.0]), ax, bl),
            catalog=(it8,),
            catalog_meta=CatalogMetadata("T", "1", REVIEWER, "s"),
            config=PlannerConfig(
                SearchGridConfig((0.0,), (0.0,), (0.0,), (0.0,), (0.0,), 2),
                MeasurementConfig("1", REVIEWER, 1.0, 0.0, surface_step_mm=0.1),
                safety=sc_def,
            ),
        )
        pc = plan_with_diagnostics(inp).candidates[0]
        ac = build_candidate(
            "probe",
            pc.plan,
            vol,
            {"bone": bone_lm, "mandibular_canal": canal_lm},
            metric_names=names,
            config=AdapterMeasurementConfig(0.0, 1.0, bl, (0.0, 5.0, 10.0), surface_step_mm=0.1),
            safety=sc_def,
        )
        for cand_obj in (pc, ac):
            assert cand_obj.metrics["clearance_drill_canal_mm"] == pytest.approx(0.0, abs=1e-9), pose_idx
            assert cand_obj.metrics["collision_drill_canal"] is True, pose_idx
            assert cand_obj.metrics["clearance_canal_min_effective_mm"] == pytest.approx(0.0, abs=1e-9), pose_idx
            assert _decide_single(cand_obj, rules, "clearance_canal_min_effective_mm").presented == [], pose_idx

        # On Pose 0 also verify explicit Ø4 -> both present, explicit Ø8 -> both reject, and mismatched external envelope raises
        if pose_idx == 0:
            for exp_d, expect_present in ((4.0, True), (8.0, False)):
                sc_exp = SafetyLinkConfig(
                    canal=CanalSafetyConfig(
                        path_far,
                        DrillSafetyConfig(SleeveSpec(9.0, 10.0, 5.0, 2.0), DrillKitSpec(3.0), drill_diameter_mm=exp_d),
                    )
                )
                inp_e = PlannerInput(
                    case_ref=f"r2p01-exp-{int(exp_d)}",
                    volume=vol,
                    masks=AnatomyMasks(bone=bone_lm, mandibular_canal=canal_lm),
                    prosthetic=ProstheticTarget(46, pt([10.0, 10.0, 5.0]), ax, bl),
                    catalog=(it8,),
                    catalog_meta=CatalogMetadata("T", "1", REVIEWER, "s"),
                    config=PlannerConfig(
                        SearchGridConfig((0.0,), (0.0,), (0.0,), (0.0,), (0.0,), 2),
                        MeasurementConfig("1", REVIEWER, 1.0, 0.0, surface_step_mm=0.1),
                        safety=sc_exp,
                    ),
                )
                pc_e = plan_with_diagnostics(inp_e).candidates[0]
                ac_e = build_candidate(
                    "probe", pc_e.plan, vol, {"bone": bone_lm, "mandibular_canal": canal_lm},
                    metric_names=names,
                    config=AdapterMeasurementConfig(0.0, 1.0, bl, (0.0, 5.0, 10.0), surface_step_mm=0.1),
                    safety=sc_exp,
                )
                assert (len(_decide_single(pc_e, rules, "clearance_canal_min_effective_mm").presented) == 1) is expect_present
                assert (len(_decide_single(ac_e, rules, "clearance_canal_min_effective_mm").presented) == 1) is expect_present

            with pytest.raises(SafetyLinkError, match="drill_mask_envelope_diameter_mm"):
                measure_safety(
                    pc.plan,
                    sc_def,
                    error_budget_mm=0.0,
                    mask_canal_supplied=True,
                    mask_canal_mm=2.0,
                    mask_canal_effective_mm=2.0,
                    mask_canal_collision=False,
                    drill_mask_canal_supplied=True,
                    drill_mask_canal_mm=0.496,
                    drill_mask_canal_effective_mm=0.496,
                    drill_mask_canal_collision=False,
                    drill_mask_envelope_diameter_mm=4.0,
                )


def test_19_audit_v2164r2_p1_1_p1_2_fov_containment_on_path_only_routes() -> None:
    """AUDIT-V2164R2 P1-1 (planner path-only out-of-FOV drill) & P1-2 (body out-of-FOV on path-only route)."""
    vol = _make_volume()
    bone_lm = _bone_mask(vol)
    path_p = CanalPath(points=np.array([[20.0, 5.0, 22.0], [20.0, 15.0, 22.0]]), radii_mm=0.25)
    it4 = CatalogItem("M", "X", "r", 4.0, 10.0, "standard", "P", apex_diameter_mm=4.0)

    def _rules(names: Sequence[str], lb: float) -> list[Constraint]:
        return [
            Constraint(f"C_{k}", k, ">=", lb, source="synthetic-test")
            if k.startswith("clearance_")
            else Constraint(f"F_{k}", k, "==", False, source="synthetic-test")
            for k in names
            if "canal" in k
        ]

    # P1-1: Entry (10, 10, 14), no canal mask -> body ends at 24, drill at 27 > FOV 25
    sc_drill = SafetyLinkConfig(
        canal=CanalSafetyConfig(path_p, DrillSafetyConfig(SleeveSpec(5.0, 6.0, 5.0, 2.0), DrillKitSpec(3.0)))
    )
    rules_d = _rules(sc_drill.enabled_metric_names(), 0.5)
    for z_entry, expect_present in ((14.0, False), (11.0, True)):
        inp = PlannerInput(
            case_ref=f"p11-{int(z_entry)}",
            volume=vol,
            masks=AnatomyMasks(bone=bone_lm),
            prosthetic=ProstheticTarget(46, (10.0, 10.0, z_entry), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)),
            catalog=(it4,),
            catalog_meta=CatalogMetadata("T", "1", REVIEWER, "s"),
            config=PlannerConfig(
                SearchGridConfig((0.0,), (0.0,), (0.0,), (0.0,), (0.0,), 2),
                MeasurementConfig("1", REVIEWER, 1.0, 0.0, surface_step_mm=0.1),
                safety=sc_drill,
            ),
        )
        pc = plan_with_diagnostics(inp).candidates[0]
        ac = build_candidate(
            "probe", pc.plan, vol, {"bone": bone_lm},
            metric_names=sc_drill.enabled_metric_names(),
            config=_adapter_cfg(error_budget_mm=0.0),
            safety=sc_drill,
        )
        for c_obj in (pc, ac):
            if not expect_present:
                assert c_obj.metrics["clearance_drill_canal_mm"] is None
                assert c_obj.metrics["clearance_drill_canal_effective_mm"] is None
                assert c_obj.metrics["collision_drill_canal"] is None
                assert c_obj.metrics["clearance_canal_min_effective_mm"] is None
                assert _decide_single(c_obj, rules_d, "clearance_canal_min_effective_mm").presented == []
            else:
                assert c_obj.metrics["clearance_drill_canal_mm"] is not None
                assert len(_decide_single(c_obj, rules_d, "clearance_canal_min_effective_mm").presented) == 1

    # P1-2 Case A: Entry (10, 10, 16), no mask, drill disabled -> body ends at z=26 > 25 -> BOTH reject!
    sc_nodrill = SafetyLinkConfig(canal=CanalSafetyConfig(path_p))
    rules_nd = _rules(sc_nodrill.enabled_metric_names(), 0.5)
    inp_16 = PlannerInput(
        case_ref="p12a",
        volume=vol,
        masks=AnatomyMasks(bone=bone_lm),
        prosthetic=ProstheticTarget(46, (10.0, 10.0, 16.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)),
        catalog=(it4,),
        catalog_meta=CatalogMetadata("T", "1", REVIEWER, "s"),
        config=PlannerConfig(
            SearchGridConfig((0.0,), (0.0,), (0.0,), (0.0,), (0.0,), 2),
            MeasurementConfig("1", REVIEWER, 1.0, 0.0, surface_step_mm=0.1),
            safety=sc_nodrill,
        ),
    )
    pc_16 = plan_with_diagnostics(inp_16).candidates[0]
    ac_16 = build_candidate(
        "probe", pc_16.plan, vol, {"bone": bone_lm},
        metric_names=sc_nodrill.enabled_metric_names(),
        config=_adapter_cfg(error_budget_mm=0.0),
        safety=sc_nodrill,
    )
    for c_obj in (pc_16, ac_16):
        assert c_obj.metrics["clearance_canal_path_mm"] is None
        assert c_obj.metrics["clearance_canal_path_effective_mm"] is None
        assert c_obj.metrics["collision_canal_path"] is None
        assert c_obj.metrics["clearance_canal_min_effective_mm"] is None
        assert _decide_single(c_obj, rules_nd, "clearance_canal_min_effective_mm").presented == []

    # P1-2 Case B: Entry (1.5, 10, 5), Ø4 body extends to x=-0.5, explicit Ø2 drill fits -> BOTH reject!
    sc_d2 = SafetyLinkConfig(
        canal=CanalSafetyConfig(
            path_p, DrillSafetyConfig(SleeveSpec(5.0, 6.0, 5.0, 2.0), DrillKitSpec(3.0), drill_diameter_mm=2.0)
        )
    )
    rules_d2 = _rules(sc_d2.enabled_metric_names(), 0.5)
    inp_x15 = PlannerInput(
        case_ref="p12b",
        volume=vol,
        masks=AnatomyMasks(bone=bone_lm),
        prosthetic=ProstheticTarget(46, (1.5, 10.0, 5.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)),
        catalog=(it4,),
        catalog_meta=CatalogMetadata("T", "1", REVIEWER, "s"),
        config=PlannerConfig(
            SearchGridConfig((0.0,), (0.0,), (0.0,), (0.0,), (0.0,), 2),
            MeasurementConfig("1", REVIEWER, 1.0, 0.0, surface_step_mm=0.1),
            safety=sc_d2,
        ),
    )
    pc_x15 = plan_with_diagnostics(inp_x15).candidates[0]
    ac_x15 = build_candidate(
        "probe", pc_x15.plan, vol, {"bone": bone_lm},
        metric_names=sc_d2.enabled_metric_names(),
        config=_adapter_cfg(error_budget_mm=0.0),
        safety=sc_d2,
    )
    for c_obj in (pc_x15, ac_x15):
        assert c_obj.metrics["clearance_canal_path_mm"] is None
        assert c_obj.metrics["clearance_canal_path_effective_mm"] is None
        assert c_obj.metrics["collision_canal_path"] is None
        assert c_obj.metrics["clearance_canal_min_effective_mm"] is None
        assert _decide_single(c_obj, rules_d2, "clearance_canal_min_effective_mm").presented == []


def test_20_audit_v2164r2_p2_1_to_p2_5_fallback_cap_config_copy_and_direct_guards() -> None:
    """AUDIT-V2164R2 P2-1 (126^3 K7 step), P2-2 (planner body cap), P2-3 (replace/asdict), P2-4 & P2-5."""
    def _rules(names: Sequence[str], lb: float) -> list[Constraint]:
        return [
            Constraint(f"C_{k}", k, ">=", lb, source="synthetic-test")
            if k.startswith("clearance_")
            else Constraint(f"F_{k}", k, "==", False, source="synthetic-test")
            for k in names
            if "canal" in k
        ]

    path_far = CanalPath(points=np.array([[10.0, 5.0, 24.0], [10.0, 15.0, 24.0]]), radii_mm=0.25)
    sc_drill = SafetyLinkConfig(
        canal=CanalSafetyConfig(path_far, DrillSafetyConfig(SleeveSpec(5.0, 6.0, 5.0, 2.0), DrillKitSpec(3.0)))
    )
    names_d = ("clearance_canal_mm", "clearance_canal_effective_mm", "collision_canal") + sc_drill.enabled_metric_names()
    it4 = CatalogItem("M", "X", "r", 4.0, 10.0, "standard", "P", apex_diameter_mm=4.0)

    # P2-1: 125^3 and 126^3 volumes at 0.2 mm spacing preserve step=0.25 across fallback in BOTH planner & adapter
    for n, wpad in ((125, 15.0), (126, 15.0), (126, 4.0)):
        af = np.diag([0.2, 0.2, 0.2, 1.0])
        v = Volume(np.zeros((n, n, n), dtype=np.float32), af, (0.2, 0.2, 0.2), f"p21-{n}-{int(wpad)}", {})
        bm = np.zeros((n, n, n), dtype=bool)
        bm[:, :, 15:86] = True
        cm = np.zeros((n, n, n), dtype=bool)
        cm[93, 25:76, 50] = True
        inp = PlannerInput(
            case_ref=f"p21-{n}-{int(wpad)}",
            volume=v,
            masks=AnatomyMasks(bone=LabelMap(bm, af), mandibular_canal=LabelMap(cm, af)),
            prosthetic=ProstheticTarget(46, (10.0, 10.0, 5.13), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)),
            catalog=(it4,),
            catalog_meta=CatalogMetadata("T", "1", REVIEWER, "s"),
            config=PlannerConfig(
                SearchGridConfig((0.0,), (0.0,), (0.0,), (0.0,), (0.0,), 2),
                MeasurementConfig("1", REVIEWER, 1.0, 0.0, surface_step_mm=0.25, width_max_half_mm=wpad, roi_padding_mm=wpad),
                safety=sc_drill,
            ),
        )
        pc = plan_with_diagnostics(inp).candidates[0]
        ac = build_candidate(
            "probe", pc.plan, v, {"bone": LabelMap(bm, af), "mandibular_canal": LabelMap(cm, af)},
            metric_names=names_d,
            config=AdapterMeasurementConfig(0.0, 1.0, (1.0, 0.0, 0.0), (0.0, 5.0, 10.0), surface_step_mm=0.25),
            safety=sc_drill,
        )
        assert pc.metrics["clearance_drill_canal_mm"] == pytest.approx(0.0, abs=1e-9), (n, wpad)
        assert ac.metrics["clearance_drill_canal_mm"] == pytest.approx(0.0, abs=1e-9), (n, wpad)
        assert pc.metrics["collision_drill_canal"] is False and ac.metrics["collision_drill_canal"] is False
        rules_002 = _rules(names_d, 0.02)
        assert _decide_single(pc, rules_002, "clearance_canal_min_effective_mm").presented == []
        assert _decide_single(ac, rules_002, "clearance_canal_min_effective_mm").presented == []

    # P2-2: Planner body clearance cap matches adapter at budget=0.1234 (tip=0 M(10,15.25) AND no-drill M(10,16))
    vol = _make_volume()
    bone_lm = _bone_mask(vol)
    sc_t0 = SafetyLinkConfig(
        canal=CanalSafetyConfig(path_far, DrillSafetyConfig(SleeveSpec(5.0, 6.0, 5.0, 2.0), DrillKitSpec(0.0)))
    )
    inp_t0 = PlannerInput(
        case_ref="p22-t0",
        volume=vol,
        masks=AnatomyMasks(bone=bone_lm, mandibular_canal=_line_mask(vol, 10.0, 15.25)),
        prosthetic=ProstheticTarget(46, (10.0, 10.0, 5.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)),
        catalog=(it4,),
        catalog_meta=CatalogMetadata("T", "1", REVIEWER, "s"),
        config=PlannerConfig(
            SearchGridConfig((0.0,), (0.0,), (0.0,), (0.0,), (0.0,), 2),
            MeasurementConfig("1", REVIEWER, 1.0, 0.1234, surface_step_mm=0.1),
            safety=sc_t0,
        ),
    )
    pc_t0 = plan_with_diagnostics(inp_t0).candidates[0]
    assert pc_t0.metrics["clearance_canal_effective_mm"] == pytest.approx(-0.1234, abs=1e-12)
    assert pc_t0.metrics["clearance_drill_canal_effective_mm"] == pytest.approx(-0.1234, abs=1e-12)
    assert pc_t0.metrics["clearance_canal_min_effective_mm"] == pytest.approx(-0.1234, abs=1e-12)

    sc_nd = SafetyLinkConfig(canal=CanalSafetyConfig(path_far))
    names_nd = ("clearance_canal_mm", "clearance_canal_effective_mm", "collision_canal") + sc_nd.enabled_metric_names()
    m16 = _line_mask(vol, 10.0, 16.0)
    inp_16 = PlannerInput(
        case_ref="p22-m16",
        volume=vol,
        masks=AnatomyMasks(bone=bone_lm, mandibular_canal=m16),
        prosthetic=ProstheticTarget(46, (10.0, 10.0, 5.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)),
        catalog=(it4,),
        catalog_meta=CatalogMetadata("T", "1", REVIEWER, "s"),
        config=PlannerConfig(
            SearchGridConfig((0.0,), (0.0,), (0.0,), (0.0,), (0.0,), 2),
            MeasurementConfig("1", REVIEWER, 1.0, 0.1234, surface_step_mm=0.1),
            safety=sc_nd,
        ),
    )
    pc_16 = plan_with_diagnostics(inp_16).candidates[0]
    ac_16 = build_candidate(
        "probe", pc_16.plan, vol, {"bone": bone_lm, "mandibular_canal": m16},
        metric_names=names_nd, config=_adapter_cfg(error_budget_mm=0.1234), safety=sc_nd,
    )
    assert pc_16.metrics["clearance_canal_effective_mm"] == pytest.approx(0.3726, abs=1e-12)
    assert ac_16.metrics["clearance_canal_effective_mm"] == pytest.approx(0.3726, abs=1e-12)
    assert pc_16.metrics["clearance_canal_min_effective_mm"] == pytest.approx(0.3726, abs=1e-12)
    rules_373 = _rules(names_nd, 0.373)
    assert _decide_single(pc_16, rules_373, "clearance_canal_min_effective_mm").presented == []
    assert _decide_single(ac_16, rules_373, "clearance_canal_min_effective_mm").presented == []

    # P2-3: Copying / serializing AdapterMeasurementConfig preserves surface_step_mm=0.25 & decision
    cfg_step = AdapterMeasurementConfig(0.0, 1.0, (1.0, 0.0, 0.0), (0.0, 5.0, 10.0), surface_step_mm=0.25)
    assert [f.name for f in dataclasses.fields(AdapterMeasurementConfig)] == [
        "error_budget_mm", "min_wall_mm", "bl_dir_lps", "depths_mm"
    ]
    plan_z52 = ImplantPlan("standard", 4.0, 10.0, (10.0, 10.0, 5.2), (0.0, 0.0, 1.0), "none", catalog_ref="r")
    m1875 = _line_mask(vol, 10.0, 18.75)
    rules_002 = _rules(names_d, 0.02)
    for copied_cfg in (
        dataclasses.replace(cfg_step),
        dataclasses.replace(cfg_step, error_budget_mm=0.0),
        AdapterMeasurementConfig(**dataclasses.asdict(cfg_step)),
        copy.copy(cfg_step),
        copy.deepcopy(cfg_step),
        pickle.loads(pickle.dumps(cfg_step)),
    ):
        assert copied_cfg.surface_step_mm == pytest.approx(0.25)
        ac_copy = build_candidate(
            "probe", plan_z52, vol, {"bone": bone_lm, "mandibular_canal": m1875},
            metric_names=names_d, config=copied_cfg, safety=sc_drill,
        )
        assert ac_copy.metrics["clearance_drill_canal_mm"] == pytest.approx(0.0, abs=1e-9)
        assert _decide_single(ac_copy, rules_002, "clearance_canal_min_effective_mm").presented == []

    # P2-4: Declared drill collision ignored when canal.drill=None MUST raise SafetyLinkError
    plan0 = ImplantPlan("standard", 4.0, 10.0, (10.0, 10.0, 5.0), (0.0, 0.0, 1.0), "none", catalog_ref="r")
    sc_p24 = SafetyLinkConfig(canal=CanalSafetyConfig(CanalPath(points=np.array([[10.0, 5.0, 22.0], [10.0, 15.0, 22.0]]), radii_mm=0.25)))
    with pytest.raises(SafetyLinkError, match="drill"):
        measure_safety(
            plan0,
            sc_p24,
            error_budget_mm=0.0,
            drill_mask_canal_supplied=True,
            drill_mask_canal_mm=0.0,
            drill_mask_canal_effective_mm=0.0,
            drill_mask_canal_collision=True,
        )

    # P2-5: Body collision without raw value cannot yield positive effective/combined clearance
    with pytest.raises(SafetyLinkError, match="mask_canal_collision"):
        measure_safety(
            plan0,
            sc_p24,
            error_budget_mm=0.0,
            mask_canal_supplied=True,
            mask_canal_collision=True,
            mask_canal_effective_mm=0.0005,
        )
    # Rounded negative effective within 1e-3 of -budget on collision is capped down to -budget
    sm_cap = measure_safety(
        plan0,
        sc_p24,
        error_budget_mm=0.1234,
        mask_canal_supplied=True,
        mask_canal_collision=True,
        mask_canal_effective_mm=-0.123,
    )
    assert sm_cap.metrics["clearance_canal_min_effective_mm"] == pytest.approx(-0.1234, abs=1e-12)
