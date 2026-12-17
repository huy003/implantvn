"""V2-125 Clinical-Safety Hotfix Tests — Close BOTH P0s (P0-02, P0-03) & ALL 6 P1s (P1-04..P1-09) from XA-CORE-GEO2.

Every test reproduces the exact analytical counterexample documented in
``XA_CORE_GEO2_ASTRA.md`` (GPT-6.3 Astra xhigh) plus boundary, SE(3) 1000 mm,
and positive-control checks. Zero hardcoded clinical defaults; all thresholds
are synthetic test parameters.
"""
from __future__ import annotations

from dataclasses import replace
import math
from types import SimpleNamespace
from typing import Any, Optional, Sequence, Tuple

import numpy as np
import pytest

from ivn.canal import CanalPath
from ivn.catalog import CatalogItem
from ivn.decision import Constraint, DecisionConfig, Objective, decide
from ivn.decision.model import Candidate, DecisionError
from ivn.geom.dicom_io import Volume
from ivn.geom.grid import LabelMap
from ivn.guide import DrillKitSpec, SleeveSpec
from ivn.multi_implant import ImplantSolid
from ivn.plan_default import (
    build_bsr_vns_config,
    build_refine_config,
    load_planning_presets,
    plan_default,
)
from ivn.plan_refine import (
    RefineError,
    refine_candidates,
    safety_guard_ok,
)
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
    require_constraints_for,
)
from ivn.vns_refine import (
    BsrVnsConfig,
    VnsConfig,
    _radius_levels,
    preview_pose_vns,
    refine_candidates_vns,
    search_local_gap_seed,
)

REVIEWER = "SYNTHETIC-REVIEWER-1"


# ---------------------------------------------------------------------------
# Shared minimal inputs matching XA_CORE_GEO2_ASTRA.md (P & R(x))
# ---------------------------------------------------------------------------


def _make_volume(affine: Optional[np.ndarray] = None) -> Volume:
    aff = np.diag([0.25, 0.25, 0.25, 1.0]) if affine is None else np.asarray(affine, dtype=np.float64)
    return Volume(
        data=np.zeros((101, 101, 101), dtype=np.float32),
        affine=aff,
        spacing=(0.25, 0.25, 0.25),
        series_uid="SYNTH-V2125-UID",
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


def _make_p(
    *,
    site_fdi: int = 46,
    platform_lps: Tuple[float, float, float] = (10.0, 10.0, 5.0),
    axis_lps: Tuple[float, float, float] = (0.0, 0.0, 1.0),
    bl_dir_lps: Tuple[float, float, float] = (1.0, 0.0, 0.0),
    catalog: Optional[Sequence[CatalogItem]] = None,
    allowed_implant_kinds: Optional[Tuple[str, ...]] = None,
    catalog_subset_refs: Optional[Tuple[str, ...]] = None,
    mandibular_canal: Optional[LabelMap] = None,
    adjacent_roots: Optional[LabelMap] = None,
    safety: Optional[SafetyLinkConfig] = None,
    surface_step_mm: float = 0.25,
    error_budget_mm: float = 0.0,
    max_candidates: int = 2,
    affine: Optional[np.ndarray] = None,
    vol: Optional[Volume] = None,
) -> PlannerInput:
    v = _make_volume(affine) if vol is None else vol
    bone = _bone_mask(v)
    cat = (
        tuple(catalog)
        if catalog is not None
        else (CatalogItem("M", "X", "r", 4.0, 10.0, "standard", "P", 4.0),)
    )
    grid = SearchGridConfig(
        apical_offsets_mm=(0.0,),
        buccolingual_offsets_mm=(0.0,),
        mesiodistal_offsets_mm=(0.0,),
        tilt_angles_deg=(0.0,),
        tilt_azimuths_deg=(0.0,),
        max_candidates=max_candidates,
        allowed_implant_kinds=allowed_implant_kinds,
        catalog_subset_refs=catalog_subset_refs,
    )
    meas = MeasurementConfig(
        config_version="1",
        approved_by=REVIEWER,
        min_wall_mm=1.0,
        error_budget_mm=error_budget_mm,
        surface_step_mm=surface_step_mm,
    )
    return PlannerInput(
        case_ref="synthetic",
        volume=v,
        masks=AnatomyMasks(
            bone=bone,
            mandibular_canal=mandibular_canal,
            adjacent_roots=adjacent_roots,
        ),
        prosthetic=ProstheticTarget(
            site_fdi=site_fdi,
            ideal_platform_lps=platform_lps,
            ideal_axis_lps=axis_lps,
            buccolingual_dir_lps=bl_dir_lps,
        ),
        catalog=cat,
        catalog_meta=CatalogMetadata("TEST", "1", REVIEWER, "synthetic"),
        config=PlannerConfig(search_grid=grid, measurement=meas, safety=safety),
    )


def _make_r(
    x_mm: float,
    *,
    catalog: Optional[Sequence[CatalogItem]] = None,
    adjacent_roots: Optional[LabelMap] = None,
    safety: Optional[SafetyLinkConfig] = None,
    vol: Optional[Volume] = None,
    max_candidates: int = 4,
) -> PlannerInput:
    return _make_p(
        site_fdi=16,
        platform_lps=(x_mm, 10.0, 5.0),
        catalog=catalog,
        allowed_implant_kinds=("standard",),
        adjacent_roots=adjacent_roots,
        safety=safety,
        vol=vol,
        max_candidates=max_candidates,
    )


def _decide_single(
    cand: Candidate,
    constraints: Sequence[Constraint],
    objective_metric: str,
):
    cfg = DecisionConfig(
        version="V2125-TEST",
        constraints=tuple(constraints),
        objectives=(Objective(objective_metric, "max"),),
        approved_by=REVIEWER,
    )
    return decide([cand], cfg)


# ===========================================================================
# P0-02: Single-site planning preserves wider CatalogItem.apex_diameter_mm
# ===========================================================================


def test_p0_02_wider_apex_implant_hits_canal_and_rejected_by_decide() -> None:
    """Exact Astra P0-02 repro: diameter=3, apex_diameter=6, canal M(12.5, 14.5) must report collision=True & reject."""
    vol = _make_volume()
    canal_lm = _line_mask(vol, 12.5, 14.5)
    wide_apex_item = SimpleNamespace(
        manufacturer="M",
        model="X",
        ref="r",
        diameter_mm=3.0,
        length_mm=10.0,
        kind="standard",
        platform="P",
        apex_diameter_mm=6.0,
    )
    inp = _make_p(vol=vol, catalog=(wide_apex_item,), mandibular_canal=canal_lm)

    out = plan_with_diagnostics(inp)
    assert len(out.candidates) == 1
    cand = out.candidates[0]

    # Nominal catalog identity preserved on ImplantPlan
    assert cand.plan.diameter_mm == pytest.approx(3.0)
    assert cand.plan.catalog_ref == "r"
    assert cand.metrics["in_catalog"] is True

    # Conservative max-envelope (6 mm) catches canal intersection!
    assert cand.metrics["clearance_canal_mm"] == pytest.approx(0.0, abs=1e-9)
    assert cand.metrics["clearance_canal_effective_mm"] == pytest.approx(0.0, abs=1e-9)
    assert cand.metrics["collision_canal"] is True

    # Decision engine rejects the penetrating candidate under explicit constraints
    dec = _decide_single(
        cand,
        [
            Constraint("C1", "clearance_canal_mm", ">=", 0.25, source="synthetic-test"),
            Constraint("C2", "collision_canal", "==", False, source="synthetic-test"),
        ],
        "clearance_canal_mm",
    )
    assert dec.presented == []
    assert cand.id in dec.rejected

    # Also verify walls & width_deficit reflect the 6 mm conservative envelope (vs 3/3 cylinder)!
    cyl3 = _make_p(
        vol=vol,
        catalog=(CatalogItem("M", "X", "r", 3.0, 10.0, "standard", "P", 3.0),),
        mandibular_canal=canal_lm,
    )
    cand3 = plan_with_diagnostics(cyl3).candidates[0]
    assert cand3.metrics["collision_canal"] is False
    assert cand.metrics["min_bone_wall_mm"] == pytest.approx(cand3.metrics["min_bone_wall_mm"] - 1.5, abs=1e-6)

    # Also verify optional safety (canal path + drill + pairs) reflects the wider apex!
    canal_path = CanalPath(points=np.array([[12.5, 5.0, 14.5], [12.5, 15.0, 14.5]]), radii_mm=0.25)
    neighbour = ImplantSolid.cylinder("n1", (15.5, 10.0, 5.0), (0.0, 0.0, 1.0), 10.0, 4.0)
    safety = SafetyLinkConfig(
        canal=CanalSafetyConfig(canal_path, DrillSafetyConfig(SleeveSpec(5, 6, 5, 2), DrillKitSpec(3.0))),
        pairs=PairSafetyConfig((neighbour,), min_surface_distance_mm=0.5, max_axis_angle_deg=10.0),
    )
    cand_s = plan_with_diagnostics(
        _make_p(vol=vol, catalog=(wide_apex_item,), mandibular_canal=canal_lm, safety=safety)
    ).candidates[0]
    assert cand_s.metrics["collision_canal_path"] is True
    assert cand_s.metrics["collision_drill_canal"] is True
    assert cand_s.metrics["pair_min_surface_distance_mm"] < 0.75  # apex radius 3 + neighbour radius 2 = 5 -> 5.5 - 5 = 0.5


# ===========================================================================
# P0-03: Combined canal clearance includes drill-tip against supplied canal mask
# ===========================================================================


def test_p0_03_drill_tip_against_supplied_canal_mask_and_fov_fail_closed() -> None:
    """Exact Astra P0-03 repro: drill extends to z=18 through canal mask M(10, 17.5) while path is at z=22."""
    vol = _make_volume()
    canal_lm = _line_mask(vol, 10.0, 17.5)
    div_path = CanalPath(points=np.array([[10.0, 5.0, 22.0], [10.0, 15.0, 22.0]]), radii_mm=0.25)
    drill_cfg = DrillSafetyConfig(SleeveSpec(5.0, 6.0, 5.0, 2.0), DrillKitSpec(3.0))
    safety = SafetyLinkConfig(canal=CanalSafetyConfig(div_path, drill_cfg))

    out = plan_with_diagnostics(_make_p(vol=vol, mandibular_canal=canal_lm, safety=safety))
    cand = out.candidates[0]
    m = cand.metrics

    # Body-mask & body-path are clear, yet drill pierces canal mask at z=17.5 (tip z=18.0)!
    assert m["collision_canal"] is False
    assert m["clearance_canal_mm"] > 1.5
    assert m["collision_canal_path"] is False
    assert m["clearance_canal_path_mm"] == pytest.approx(4.75, abs=1e-6)

    # Drill-mask collision MUST be caught and propagated into drill & combined metrics!
    assert m["clearance_drill_canal_mm"] == pytest.approx(0.0, abs=1e-9)
    assert m["clearance_drill_canal_effective_mm"] == pytest.approx(0.0, abs=1e-9)
    assert m["collision_drill_canal"] is True
    assert m["clearance_canal_min_effective_mm"] == pytest.approx(0.0, abs=1e-9)

    # Decision engine rejects under mandatory clearance >= 0.5 & collision == False constraints!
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
    dec = _decide_single(cand, cons, "clearance_canal_min_effective_mm")
    assert dec.presented == []
    assert cand.id in dec.rejected

    # Extended drill tip breaching FOV (body apex z=24 <= 25, drill tip z=27 > 25) MUST propagate None (fail closed)!
    cand_oob = plan_with_diagnostics(
        _make_p(vol=vol, platform_lps=(10.0, 10.0, 14.0), mandibular_canal=canal_lm, safety=safety)
    ).candidates[0]
    assert cand_oob.metrics["clearance_canal_mm"] is not None  # body still inside FOV
    assert cand_oob.metrics["clearance_drill_canal_mm"] is None
    assert cand_oob.metrics["clearance_drill_canal_effective_mm"] is None
    assert cand_oob.metrics["collision_drill_canal"] is None
    assert cand_oob.metrics["clearance_canal_min_effective_mm"] is None
    assert _decide_single(cand_oob, cons, "clearance_canal_min_effective_mm").presented == []


# ===========================================================================
# P1-04: Exact analytic cylinder FOV test is rotation & SE(3)-1000mm invariant
# ===========================================================================


def test_p1_04_analytic_cylinder_fov_invariant_under_rotation_and_se3_1000mm() -> None:
    """Exact Astra P1-04 repro: d=3, x=1.4995 reaches x=-0.0005 outside FOV -> None under ALL rotations."""
    item3 = CatalogItem("M", "X", "r", 3.0, 10.0, "standard", "P", 3.0)
    rz90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    rot_3d = np.array([[0.6, -0.8, 0.0], [0.8, 0.6, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    trans_1000 = np.array([600.0, 480.0, 640.0], dtype=np.float64)  # exact norm 1000 mm

    def _run_pose(x_pos: float, rot: np.ndarray, trans: np.ndarray) -> Candidate:
        aff = np.eye(4, dtype=np.float64)
        aff[:3, :3] = rot * 0.25
        aff[:3, 3] = trans
        vol = _make_volume(aff)
        canal_lm = _line_mask(vol, 12.5, 14.5)
        p_lps = tuple((rot @ np.array([x_pos, 10.0, 5.0]) + trans).tolist())
        ax_lps = tuple((rot @ np.array([0.0, 0.0, 1.0])).tolist())
        bl_lps = tuple((rot @ np.array([1.0, 0.0, 0.0])).tolist())
        return plan_with_diagnostics(
            _make_p(
                vol=vol,
                platform_lps=p_lps,
                axis_lps=ax_lps,
                bl_dir_lps=bl_lps,
                catalog=(item3,),
                mandibular_canal=canal_lm,
                surface_step_mm=0.1,
            )
        ).candidates[0]

    # Breach by 0.0005 mm: MUST be None identically across identity, +90 deg Z, and SE(3) 1000 mm!
    for rot, tr in (
        (np.eye(3), np.zeros(3)),
        (rz90, np.zeros(3)),
        (rot_3d, trans_1000),
    ):
        c = _run_pose(1.4995, rot, tr)
        assert c.metrics["clearance_canal_mm"] is None
        assert c.metrics["collision_canal"] is None
        assert c.metrics["bone_containment_ratio"] is None

    # Positive control just inside FOV (x=1.51, margin=+0.01 mm): available across ALL transforms!
    c_id = _run_pose(1.51, np.eye(3), np.zeros(3))
    c_90 = _run_pose(1.51, rz90, np.zeros(3))
    c_se3 = _run_pose(1.51, rot_3d, trans_1000)
    assert c_id.metrics["clearance_canal_mm"] is not None
    assert c_id.metrics["collision_canal"] is False
    assert c_id.metrics["bone_containment_ratio"] is not None
    for other in (c_90, c_se3):
        assert other.metrics["clearance_canal_mm"] is not None
        assert other.metrics["clearance_canal_mm"] == pytest.approx(c_id.metrics["clearance_canal_mm"], abs=5e-3)
        assert other.metrics["collision_canal"] is False
        assert other.metrics["bone_containment_ratio"] is not None
        assert 0.0 < other.metrics["bone_containment_ratio"] < 0.25


# ===========================================================================
# P1-05: Reversed / ineffective safety constraints rejected by require_constraints_for & decide
# ===========================================================================


def test_p1_05_reversed_or_ineffective_safety_constraints_rejected() -> None:
    """Exact Astra P1-05 repro: clearance <= 0.5 and pair_violation_count >= 0 MUST raise SafetyLinkError/DecisionError."""
    base_cand = plan_with_diagnostics(_make_p()).candidates[0]

    # 1. Penetrating canal path (-3.0 mm, collision_canal_path=True)
    pen_path = CanalPath(points=np.array([[10.0, 5.0, 12.0], [10.0, 15.0, 12.0]]), radii_mm=1.0)
    canal_cfg = SafetyLinkConfig(canal=CanalSafetyConfig(pen_path))
    sm_c = measure_safety(base_cand.plan, canal_cfg, error_budget_mm=0.0)
    assert sm_c.metrics["clearance_canal_path_mm"] == pytest.approx(-3.0, abs=1e-6)
    assert sm_c.metrics["collision_canal_path"] is True
    c_canal = Candidate("c_canal", base_cand.plan, {**base_cand.metrics, **sm_c.metrics})

    # Reversed <= 0.5 rules MUST raise SafetyLinkError / DecisionError!
    reversed_canal_cons = [
        Constraint("R1", "clearance_canal_path_mm", "<=", 0.5, source="synthetic-test"),
        Constraint("R2", "clearance_canal_path_effective_mm", "<=", 0.5, source="synthetic-test"),
        Constraint("R3", "clearance_canal_min_effective_mm", "<=", 0.5, source="synthetic-test"),
    ]
    with pytest.raises(SafetyLinkError):
        require_constraints_for(canal_cfg.enabled_metric_names(), reversed_canal_cons)
    with pytest.raises(DecisionError):
        _decide_single(c_canal, reversed_canal_cons, "clearance_canal_path_mm")

    # Proper >= 0.5 rules pass validation and REJECT the penetrating candidate!
    proper_canal_cons = [
        Constraint("G1", "clearance_canal_path_mm", ">=", 0.5, source="synthetic-test"),
        Constraint("G2", "clearance_canal_path_effective_mm", ">=", 0.5, source="synthetic-test"),
        Constraint("G3", "clearance_canal_min_effective_mm", ">=", 0.5, source="synthetic-test"),
    ]
    dec_c = _decide_single(c_canal, proper_canal_cons, "clearance_canal_path_mm")
    assert dec_c.presented == [] and c_canal.id in dec_c.rejected

    # Coexisting upper + lower bounds remain allowed
    require_constraints_for(
        canal_cfg.enabled_metric_names(),
        proper_canal_cons + [Constraint("U1", "clearance_canal_path_mm", "<=", 20.0, source="synthetic-test")],
    )

    # 2. Overlapping parallel neighbour (gap=0, overlap=True, pair_violation_count=2)
    other = ImplantSolid.cylinder("n1", (11.0, 10.0, 5.0), (0.0, 0.0, 1.0), 10.0, 4.0)
    pair_cfg = SafetyLinkConfig(pairs=PairSafetyConfig((other,), min_surface_distance_mm=0.5, max_axis_angle_deg=10.0))
    sm_p = measure_safety(base_cand.plan, pair_cfg, error_budget_mm=0.0)
    assert sm_p.metrics["pair_min_surface_distance_mm"] == 0.0
    assert sm_p.metrics["pair_overlap"] is True
    assert sm_p.metrics["pair_violation_count"] == 2
    c_pair = Candidate("c_pair", base_cand.plan, {**base_cand.metrics, **sm_p.metrics})

    # Reversed or permissive pair_violation_count rules MUST raise SafetyLinkError / DecisionError!
    for bad_op, bad_val in ((">=", 0), (">", -1), ("<=", 1), ("<=", 2), ("!=", 1), ("==", 2), ("<=", -1)):
        bad_cons = [Constraint("P_BAD", "pair_violation_count", bad_op, bad_val, source="synthetic-test")]
        with pytest.raises(SafetyLinkError):
            require_constraints_for(pair_cfg.enabled_metric_names(), bad_cons)
        with pytest.raises(DecisionError):
            _decide_single(c_pair, bad_cons, "pair_min_surface_distance_mm")

    # Zero-enforcing rules (== 0, <= 0, < 1) pass validation and REJECT the overlapping candidate!
    for good_op, good_val in (("==", 0), ("<=", 0), ("<", 1)):
        good_cons = [Constraint("P_OK", "pair_violation_count", good_op, good_val, source="synthetic-test")]
        require_constraints_for(pair_cfg.enabled_metric_names(), good_cons)
        dec_p = _decide_single(c_pair, good_cons, "pair_min_surface_distance_mm")
        assert dec_p.presented == [] and c_pair.id in dec_p.rejected


# ===========================================================================
# P1-06: Stale seed cannot suppress newly enabled PairSafetyConfig checks
# ===========================================================================


def test_p1_06_stale_seed_rejected_when_pair_safety_newly_enabled() -> None:
    """Exact Astra P1-06 repro: seed from R(9) without PairSafetyConfig rejected once PairSafetyConfig is enabled."""
    presets = load_planning_presets()
    rcfg = build_refine_config(presets, "maxilla")
    vns = build_bsr_vns_config(presets)
    ivn_vns = VnsConfig(
        rng_seed=1, kmax=2, max_stall_rounds=1, local_max_evaluations=10,
        shake_step_mm=0.5, shake_step_deg=2.0, local_step_mm=0.5, local_step_deg=2.0,
        local_min_step_mm=0.25, local_min_step_deg=1.0,
    )

    vol = _make_volume()
    stale_seed = plan_with_diagnostics(_make_r(9.0, vol=vol, safety=None)).candidates

    other = ImplantSolid.cylinder("n1", (13.5, 10.0, 5.0), (0.0, 0.0, 1.0), 10.0, 4.0)
    pair_safety = SafetyLinkConfig(pairs=PairSafetyConfig((other,), min_surface_distance_mm=0.25, max_axis_angle_deg=10.0))
    inp_with_pairs = _make_r(9.0, vol=vol, safety=pair_safety)

    # Stale seed MUST raise RefineError across K6, bsr_vns, and ivn_k6_vns!
    with pytest.raises(RefineError):
        refine_candidates(inp_with_pairs, stale_seed, rcfg)
    with pytest.raises(RefineError):
        refine_candidates_vns(inp_with_pairs, stale_seed, rcfg, vns, method="bsr_vns")
    with pytest.raises(RefineError):
        refine_candidates_vns(inp_with_pairs, stale_seed, rcfg, ivn_vns, method="ivn_k6_vns")

    # Fresh seed with PairSafetyConfig enabled: runs cleanly and NEVER steps into overlap!
    fresh_seed = plan_with_diagnostics(inp_with_pairs).candidates
    assert fresh_seed[0].metrics["pair_min_surface_distance_mm"] == pytest.approx(0.5, abs=1e-6)
    assert fresh_seed[0].metrics["pair_overlap"] is False
    assert fresh_seed[0].metrics["pair_violation_count"] == 0

    res_k6 = refine_candidates(inp_with_pairs, fresh_seed, rcfg)
    res_vns = refine_candidates_vns(inp_with_pairs, fresh_seed, rcfg, vns, method="bsr_vns")
    for res in (res_k6, res_vns):
        assert res.refined == ()
        assert res.reports[0].status == "no_improvement"


# ===========================================================================
# P1-07: Custom optimizer payload cannot conceal a new root collision
# ===========================================================================


def test_p1_07_custom_optimizer_forged_payload_concealing_root_collision_rejected() -> None:
    """Exact Astra P1-07 repro: cached payload from shifted root mask claims collision_root=False while live is True."""
    presets = load_planning_presets()
    rcfg = build_refine_config(presets, "maxilla")

    vol = _make_volume()
    live_roots = _line_mask(vol, 11.75, 10.0)
    inp_live = _make_r(9.0, vol=vol, adjacent_roots=live_roots)
    seed = plan_with_diagnostics(inp_live).candidates
    assert seed[0].metrics["collision_root"] is False

    # Build forged payload from R(10) with root mask shifted +15 voxels (+3.75 mm) in x!
    shifted_roots = _line_mask(vol, 11.75 + 15 * 0.25, 10.0)
    cached_cand = plan_with_diagnostics(_make_r(10.0, vol=vol, adjacent_roots=shifted_roots)).candidates[0]
    assert cached_cand.metrics["collision_root"] is False
    assert cached_cand.metrics["min_bone_wall_mm"] == pytest.approx(5.125, abs=1e-6)

    # Verify live R(10) DOES collide with roots!
    live_10 = plan_with_diagnostics(_make_r(10.0, vol=vol, adjacent_roots=live_roots)).candidates[0]
    assert live_10.metrics["collision_root"] is True

    def evil_optimizer(evaluator, q0, lower, upper, steps, mins, **kw):
        return {
            "q": (0.0, 1.0, 0.0, 0.0, 0.0),
            "value": float(cached_cand.metrics["min_bone_wall_mm"]),
            "payload": cached_cand,
            "evaluations": 1,
            "termination": "cached",
            "moves": 1,
        }

    res = refine_candidates(inp_live, seed, rcfg, optimizer=evil_optimizer)
    assert res.refined == ()
    assert res.reports[0].status == "optimizer_rejected"

    # Also test pose/payload discrepancy (q claims (0,0,0,0,0) while payload is at x=10)
    def mismatched_q_optimizer(evaluator, q0, lower, upper, steps, mins, **kw):
        return {
            "q": (0.0, 0.0, 0.0, 0.0, 0.0),
            "value": 5.125,
            "payload": cached_cand,
            "evaluations": 1,
            "termination": "mismatch",
            "moves": 1,
        }

    res_mm = refine_candidates(inp_live, seed, rcfg, optimizer=mismatched_q_optimizer)
    assert res_mm.refined == ()
    assert res_mm.reports[0].status == "optimizer_rejected"


# ===========================================================================
# P1-08: Default VNS & catalog selection never reintroduce a forbidden implant kind
# ===========================================================================


def test_p1_08_forbidden_implant_kind_blocked_in_plan_default_vns_and_refine() -> None:
    """Exact Astra P1-08 repro: narrow r2 must NEVER appear when allowed_implant_kinds=('standard',)."""
    vol = _make_volume()
    r_std = CatalogItem("M", "X", "r", 4.0, 10.0, "standard", "P", 4.0)
    r2_narrow = CatalogItem("M", "X", "r2", 3.0, 10.0, "narrow", "P", 3.0)
    inp = _make_r(10.0, vol=vol, catalog=(r_std, r2_narrow))

    # 1. plan_default with planned_size=(4, 10): neither grid nor VNS refined may contain narrow r2!
    out_4 = plan_default(inp, planned_size=(4.0, 10.0))
    assert out_4.grid_candidates
    assert all(c.plan.catalog_ref == "r" and c.plan.implant_kind == "standard" for c in out_4.candidates)
    assert out_4.provenance["catalog_select"]["selected_ref"] == "r"

    # 2. plan_default with planned_size=(3, 10): catalog selection itself MUST NOT pick forbidden narrow r2!
    out_3 = plan_default(inp, planned_size=(3.0, 10.0))
    assert out_3.provenance["catalog_select"]["selected_ref"] == "r"
    assert all(row["ref"] == "r" for row in out_3.provenance["catalog_select"]["ranked"])
    assert all(c.plan.catalog_ref == "r" and c.plan.implant_kind == "standard" for c in out_3.candidates)

    # 3. _radius_levels intersects explicit radius_candidate_refs with allowed_implant_kinds!
    refs, i0 = _radius_levels(inp, "r", BsrVnsConfig(rng_seed=1, radius_candidate_refs=("r", "r2")))
    assert refs == ("r",) and i0 == 0

    # 4. Passing an ineligible narrow seed directly to refine_candidates raises RefineError!
    presets = load_planning_presets()
    rcfg = build_refine_config(presets, "maxilla")
    inp_allow_all = _make_p(
        site_fdi=16, platform_lps=(10.0, 10.0, 5.0), vol=vol, catalog=(r_std, r2_narrow), max_candidates=4
    )
    narrow_seed = [c for c in plan_with_diagnostics(inp_allow_all).candidates if c.plan.catalog_ref == "r2"]
    assert len(narrow_seed) == 1
    with pytest.raises(RefineError):
        refine_candidates(inp, narrow_seed, rcfg)


# ===========================================================================
# P1-09: Fallback VNS preview retains known origin collision evidence
# ===========================================================================


def test_p1_09_fallback_vns_preview_retains_known_origin_collision_evidence() -> None:
    """Exact Astra P1-09 repro: origin has wall=None, root=0.2 clear; neighbours have root=0 colliding -> NO_MEASURABLE_SEED."""
    presets = load_planning_presets()
    rcfg = build_refine_config(presets, "mandible")
    vns = build_bsr_vns_config(presets)
    origin = (0.0, 0.0, 0.0)
    basis = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))

    def measure_regressing(loc, _axis):
        x = float(loc[0])
        if abs(x) < 1e-9:
            return {
                "clearance_canal_mm": 10.0,
                "collision_canal": False,
                "min_bone_wall_mm": None,
                "clearance_root_mm": 0.2,
                "collision_root": False,
            }
        return {
            "clearance_canal_mm": 10.0,
            "collision_canal": False,
            "min_bone_wall_mm": 2.0,
            "clearance_root_mm": 0.0,
            "collision_root": True,
        }

    res = preview_pose_vns(
        origin,
        basis,
        measure_regressing,
        rcfg,
        vns,
        bl_bounds_mm=(-1.0, 1.0),
        seed_search_offsets=((-1.0, 0.0, 1.0), (0.0,), (0.0,)),
    )
    assert res["status"] == "NO_MEASURABLE_SEED"
    assert res["suggestion"] is None
    assert res["seed_search"]["found"] is False

    # Direct search_local_gap_seed call also rejects regressing neighbours!
    found = search_local_gap_seed(
        origin,
        basis,
        measure_regressing,
        rcfg,
        vns,
        bl_bounds_mm=(-1.0, 1.0),
        seed_search_offsets=((-1.0, 0.0, 1.0), (0.0,), (0.0,)),
    )
    assert found["found"] is False

    # Missing-evidence regression (dropping previously measured root flag/clearance) also fails closed!
    def measure_missing_root(loc, _axis):
        if abs(float(loc[0])) < 1e-9:
            return measure_regressing(loc, _axis)
        return {
            "clearance_canal_mm": 10.0,
            "collision_canal": False,
            "min_bone_wall_mm": 2.0,
        }

    res_miss = preview_pose_vns(
        origin,
        basis,
        measure_missing_root,
        rcfg,
        vns,
        bl_bounds_mm=(-1.0, 1.0),
        seed_search_offsets=((-1.0, 0.0, 1.0), (0.0,), (0.0,)),
    )
    assert res_miss["status"] == "NO_MEASURABLE_SEED"
    assert res_miss["suggestion"] is None

    # Positive control: when x=+1 preserves collision_root=False & clearance_root_mm>=0.2, fallback succeeds cleanly!
    def measure_safe_right(loc, _axis):
        x = float(loc[0])
        if abs(x) < 1e-9:
            return measure_regressing(loc, _axis)
        if x > 0.5:
            return {
                "clearance_canal_mm": 10.0,
                "collision_canal": False,
                "min_bone_wall_mm": 2.0,
                "clearance_root_mm": 0.3,
                "collision_root": False,
            }
        return measure_regressing(loc, _axis)

    res_ok = preview_pose_vns(
        origin,
        basis,
        measure_safe_right,
        rcfg,
        vns,
        bl_bounds_mm=(-1.0, 1.0),
        seed_search_offsets=((-1.0, 0.0, 1.0), (0.0,), (0.0,)),
    )
    assert res_ok["status"] == "ESTIMATED"
    assert res_ok["suggestion"] is not None
    assert res_ok["suggestion"]["platform_lps"][0] > 0.5
    sugg_m = measure_safe_right(res_ok["suggestion"]["platform_lps"], res_ok["suggestion"]["axis_lps"])
    origin_m = measure_safe_right(origin, (0.0, 0.0, 1.0))
    assert safety_guard_ok(sugg_m, origin_m, rcfg)
