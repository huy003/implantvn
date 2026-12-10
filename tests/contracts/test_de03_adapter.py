"""Contract DE-03 / WP A7-03 (I019): planner -> Decision Engine adapter contracts.

100% SYNTHETIC — NOT patient data.

Contract tests for ``ivn.decision.adapter.build_candidate`` are marked
``@pytest.mark.xfail(strict=True)`` until WP A7-03b implements
``ivn/decision/adapter.py``. When A7-03b is complete, remove the ``xfail``
markers (``strict=True`` converts XPASS into a reminder failure).

All thresholds, dimensions, and tolerances marked ``THAM_SO_MO`` are SYNTHETIC
test parameters ONLY — NOT clinical thresholds. Final clinical constraints and
parameters must be reviewed and approved by Technical Lead / clinician.
"""
from __future__ import annotations

import ast
import dataclasses
import inspect
import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage

from ivn.cost import CostError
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
from ivn.geom.dicom_io import load_series
from ivn.geom.geometry import (
    CroppedOccupancy,
    Implant,
    clearance_to_structure,
    conservative_clearance_bound_mm,
    planned_augmentation,
    rasterize_occupancy,
    width_deficit,
    width_profile,
)
from ivn.geom.grid import LabelMap
from ivn.knowledge import KnowledgeBase
from ivn.knowledge.corrections import angle_deg
from ivn.sinus import residual_bone_height, segment_sinus_roi
from tests.k11h_util import assert_unknown_not_auto_pass, rbh_safe_or_unknown

# THAM_SO_MO: synthetic test parameters ONLY (NOT clinical thresholds).
THAM_SO_MO_ERROR_BUDGET_MM = 1.0
THAM_SO_MO_MIN_WALL_MM = 1.5
THAM_SO_MO_BL_DIR_LPS = (1.0, 0.0, 0.0)
THAM_SO_MO_DEPTHS_MM = (0.0, 1.5, 3.0, 4.5, 6.0, 8.0, 10.0)
THAM_SO_MO_CLEARANCE_TOL_MM = 0.40
THAM_SO_MO_WIDTH_TOL_MM = 0.35
THAM_SO_MO_RBH_TOL_MM = 0.40
THAM_SO_MO_FLIP_CLEARANCE_TOL_MM = 0.20
THAM_SO_MO_SYNTH_BONE_THRESHOLD = 600.0
THAM_SO_MO_SYNTH_AIR_THRESHOLD = -400.0
THAM_SO_MO_TODAY_ISO = "2026-12-05"

REVIEWER = "SYNTHETIC-REVIEWER-1"

SYNTH_PRICE_CATALOG_RAW = {
    "version": "SYNTHETIC-2026-12",
    "currency": "VND",
    "valid_from": "2026-12-01",
    "valid_to": "2026-12-31",
    "items": {
        "implant_fixture": 12_000_000,
        "abutment": 3_000_000,
        "crown_zirconia": 5_000_000,
        "bone_graft_per_0_5cc": 2_500_000,
        "membrane": 3_500_000,
        "sinus_lift_closed": 6_000_000,
    },
}

SYNTH_COST_INPUTS = {
    "price_catalog": SYNTH_PRICE_CATALOG_RAW,
    "today_iso": THAM_SO_MO_TODAY_ISO,
    "base_items": ("implant_fixture", "abutment", "crown_zirconia"),
    "graft_items_by_type": {
        "gbr": ("membrane",),
        "sinus_lift_crestal": ("sinus_lift_closed",),
    },
}

# K11b: analytic bound of the RBH lower-bound shortfall (2*||spacing||) / lift overshoot (4*rho = 2*||spacing||) of the default synthetic grid
_K11B_SPN = (0.30 ** 2 + 0.25 ** 2 + 0.40 ** 2) ** 0.5


def _make_config(depths_mm: tuple[float, ...] = THAM_SO_MO_DEPTHS_MM) -> AdapterMeasurementConfig:
    return AdapterMeasurementConfig(
        error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
        min_wall_mm=THAM_SO_MO_MIN_WALL_MM,
        bl_dir_lps=THAM_SO_MO_BL_DIR_LPS,
        depths_mm=depths_mm,
    )


def _segment_r46_case(vol):
    """Deterministic threshold stand-in on synthetic R46 phantom (same as ivn.geom.pipeline)."""
    bone = vol.data > 800
    canal = ((vol.data > 150) & (vol.data < 450)) & ~bone
    lab, n = ndimage.label(canal)
    if n > 1:
        sizes = ndimage.sum(canal, lab, range(1, n + 1))
        canal = lab == (1 + int(np.argmax(sizes)))

    x, y, z = P.voxel_world(vol.affine, vol.data.shape)
    roots = ((x ** 2 + (np.abs(y) - 7.0) ** 2) <= 2.0 ** 2) & (z >= -35.0) & (z <= -21.0)
    asym_roots = (
        (((x ** 2 + (y - 6.5) ** 2) <= 1.5 ** 2) | ((x ** 2 + (y + 8.0) ** 2) <= 1.5 ** 2))
        & (z >= -35.0)
        & (z <= -21.0)
    )

    bone_lm = LabelMap.from_volume(bone, vol)
    canal_lm = LabelMap.from_volume(canal, vol)
    roots_lm = LabelMap.from_volume(roots, vol)
    asym_roots_lm = LabelMap.from_volume(asym_roots, vol)
    occ = rasterize_occupancy(P.graft_region_fn, vol, P.GRAFT_BBOX, supersample=5)
    target_occ = occ.union_with(bone_lm)
    return {
        "bone": bone_lm,
        "canal": canal_lm,
        "roots": roots_lm,
        "asym_roots": asym_roots_lm,
        "target_occ": target_occ,
        "occ": occ,
        "bone_raw": bone,
        "canal_raw": canal,
        "roots_raw": roots,
    }


def _r46_decision_config(constraints: tuple[Constraint, ...] | None = None) -> DecisionConfig:
    if constraints is None:
        constraints = (
            Constraint("C-CANAL", "clearance_canal_mm", ">=", 2.0, source="synthetic-test"),
            Constraint("C-CANAL-EFF", "clearance_canal_effective_mm", ">=", 1.0, source="synthetic-test"),
            Constraint("C-COL", "collision_canal", "==", False, source="synthetic-test"),
            Constraint("C-CAT", "in_catalog", "==", True, source="synthetic-test"),
        )
    return DecisionConfig(
        version="SYNTH-R46-1",
        approved_by=REVIEWER,
        constraints=constraints,
        objectives=(
            Objective("estimated_cost_vnd", "min"),
            Objective("intervention_level", "min"),
            Objective("prosthetic_angle_deg", "min"),
        ),
    )


@pytest.fixture(scope="module")
def r46_std(tmp_path_factory):
    d = tmp_path_factory.mktemp("adapter_r46_std")
    P.write_phantom(d)
    vol = load_series(d)
    return vol, _segment_r46_case(vol)


@pytest.fixture(scope="module")
def r46_flipped(tmp_path_factory):
    d = tmp_path_factory.mktemp("adapter_r46_flip")
    P.write_phantom(d, row_dir=(-1, 0, 0), col_dir=(0, 1, 0))
    vol = load_series(d)
    return vol, _segment_r46_case(vol)


@pytest.fixture(scope="module")
def r16_thick_mucosa(tmp_path_factory):
    d = tmp_path_factory.mktemp("adapter_r16_mucosa4")
    gt = PS.write_sinus_phantom(d, mucosa_thickness_mm=4.0, seed=1)
    vol = load_series(d)
    seg = segment_sinus_roi(
        vol,
        gt["roi_lps"],
        bone_threshold=THAM_SO_MO_SYNTH_BONE_THRESHOLD,
        air_threshold=THAM_SO_MO_SYNTH_AIR_THRESHOLD,
    )
    return {
        "gt": gt,
        "vol": vol,
        "seg": seg,
        "bone_lm": LabelMap.from_volume(seg.bone_mask, vol),
        "air_lm": LabelMap.from_volume(seg.air_mask, vol),
        "cavity_lm": LabelMap.from_volume(gt["sinus_cavity_mask"], vol),
    }


@pytest.fixture(scope="module")
def r16_flipped(tmp_path_factory):
    d = tmp_path_factory.mktemp("adapter_r16_flip")
    gt = PS.write_sinus_phantom(
        d,
        mucosa_thickness_mm=4.0,
        row_dir=(-1, 0, 0),
        col_dir=(0, 1, 0),
        seed=2,
    )
    vol = load_series(d)
    seg = segment_sinus_roi(
        vol,
        gt["roi_lps"],
        bone_threshold=THAM_SO_MO_SYNTH_BONE_THRESHOLD,
        air_threshold=THAM_SO_MO_SYNTH_AIR_THRESHOLD,
    )
    return {
        "gt": gt,
        "vol": vol,
        "seg": seg,
        "bone_lm": LabelMap.from_volume(seg.bone_mask, vol),
        "air_lm": LabelMap.from_volume(seg.air_mask, vol),
    }


# ===========================================================================
# Part 1: Non-xfail unit tests for stub contract, zero defaults, & fixtures
# ===========================================================================


def test_adapter_stub_has_zero_default_clinical_thresholds_and_py39_compat() -> None:
    import ivn.decision.adapter as adapter_mod

    assert issubclass(AdapterError, Exception)
    assert dataclasses.is_dataclass(AdapterMeasurementConfig)

    # Zero default values on every AdapterMeasurementConfig field
    field_names = [f.name for f in dataclasses.fields(AdapterMeasurementConfig)]
    assert field_names == ["error_budget_mm", "min_wall_mm", "bl_dir_lps", "depths_mm"]
    for f in dataclasses.fields(AdapterMeasurementConfig):
        assert f.default is dataclasses.MISSING
        assert f.default_factory is dataclasses.MISSING

    with pytest.raises(TypeError):
        AdapterMeasurementConfig()  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        AdapterMeasurementConfig(error_budget_mm=1.0, min_wall_mm=1.5, bl_dir_lps=(1.0, 0.0, 0.0))  # type: ignore[call-arg]

    cfg = _make_config()
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.error_budget_mm = 2.0  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.min_wall_mm = 2.0  # type: ignore[misc]

    # Zero public module-level numeric constants (no hidden clinical thresholds)
    numeric_consts = [
        name
        for name, val in vars(adapter_mod).items()
        if not name.startswith("_") and isinstance(val, (int, float))
    ]
    assert numeric_consts == []

    # Canonical metric names unified with WP09_planner_SPEC.md
    expected_canonical = {
        "clearance_canal_mm",
        "clearance_canal_effective_mm",
        "collision_canal",
        "clearance_sinus_mm",
        "clearance_sinus_effective_mm",
        "collision_sinus",
        "clearance_root_mm",
        "clearance_root_effective_mm",
        "collision_root",
        "residual_bone_height_mm",
        "min_ridge_width_mm",
        "max_width_deficit_mm",
        "planned_graft_volume_mm3",
        "prosthetic_angle_deg",
        "estimated_cost_vnd",
        "in_catalog",
    }
    assert expected_canonical <= CANONICAL_METRIC_NAMES
    assert "clearance_ian_mm" not in CANONICAL_METRIC_NAMES

    # Signature check for build_candidate
    sig = inspect.signature(build_candidate)
    assert list(sig.parameters)[:4] == ["candidate_id", "plan", "volume", "masks"]
    for req_kw in ("metric_names", "config"):
        p = sig.parameters[req_kw]
        assert p.kind is inspect.Parameter.KEYWORD_ONLY
        assert p.default is inspect.Parameter.empty
    for opt_kw in ("cost_inputs", "ideal_axis_lps", "ideal_entry_lps", "site_fdi"):
        p = sig.parameters[opt_kw]
        assert p.kind is inspect.Parameter.KEYWORD_ONLY
        assert p.default is None

    # Python 3.9 AST & no dataclass(slots=True/kw_only=True) or inline * -1 sign flips
    adapter_path = Path(adapter_mod.__file__)
    src = adapter_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(adapter_path), feature_version=(3, 9))
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            for dec in node.decorator_list:
                if isinstance(dec, ast.Call):
                    kw_names = {kw.arg for kw in dec.keywords if kw.arg is not None}
                    assert "slots" not in kw_names
                    assert "kw_only" not in kw_names
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            for operand in (node.left, node.right):
                is_neg_one = (
                    isinstance(operand, ast.UnaryOp)
                    and isinstance(operand.op, ast.USub)
                    and isinstance(operand.operand, ast.Constant)
                    and operand.operand.value in (1, 1.0)
                )
                assert not is_neg_one, "Inline * -1 coordinate sign flip is forbidden outside ivn.frames"


def test_build_candidate_stub_signature_errors_and_not_implemented(r46_std) -> None:
    vol, m = r46_std
    plan = ImplantPlan("standard", 4.0, 10.0, (0.0, 0.0, -21.0), (0.0, 0.0, -1.0), "none", None, catalog_ref="SYNTH-4.0x10")
    cfg = _make_config()
    masks = {"bone": m["bone"], "mandibular_canal": m["canal"]}

    with pytest.raises(TypeError):
        build_candidate("C0", plan, vol, masks)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        build_candidate("C0", plan, vol, masks, metric_names=("clearance_canal_mm",))  # type: ignore[call-arg]
    cand = build_candidate(
        "C0",
        plan,
        vol,
        masks,
        metric_names=("clearance_canal_mm",),
        config=cfg,
    )
    assert isinstance(cand, Candidate)
    assert cand.id == "C0"


def test_analytic_fixtures_baseline_before_adapter(r46_std, r16_thick_mucosa) -> None:
    """Verify R46 and R16 synthetic fixtures match analytic GT via canonical core functions."""
    vol46, m46 = r46_std
    imp46 = Implant(**P.IMPLANT, catalog_ref="SYNTH-4.0x10")
    clr = clearance_to_structure(
        imp46, m46["canal"], vol46, error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM, structure_name="mandibular_canal"
    )
    # Lead duyệt K7_ASK phương án A (2026-12-09): value_mm là cận dưới bảo thủ đã chứng minh
    # (EDT nội suy − ‖spacing‖ − cận lấy mẫu) => một chiều: GT − (‖spacing‖+s_c) − tol ≤ v ≤ GT + 1e-9.
    _k7_b46 = conservative_clearance_bound_mm(imp46, vol46.spacing, 0.1)
    assert (
        P.GT_CLEARANCE_MM - _k7_b46 - THAM_SO_MO_CLEARANCE_TOL_MM
        <= clr["value_mm"]
        <= P.GT_CLEARANCE_MM + 1e-9
    )
    root_clr = clearance_to_structure(
        imp46, m46["roots"], vol46, error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM, structure_name="adjacent_roots"
    )
    assert root_clr["value_mm"] == pytest.approx(3.0, abs=THAM_SO_MO_CLEARANCE_TOL_MM)
    prof = width_profile(m46["bone"], vol46, imp46, THAM_SO_MO_BL_DIR_LPS, THAM_SO_MO_DEPTHS_MM)
    defs = width_deficit(prof, imp46.diameter_mm, THAM_SO_MO_MIN_WALL_MM)
    assert min(r["width_mm"] for r in prof) == pytest.approx(4.0, abs=THAM_SO_MO_WIDTH_TOL_MM)
    assert max(r["deficit_mm"] for r in defs) == pytest.approx(3.0, abs=THAM_SO_MO_WIDTH_TOL_MM)
    _, aug = planned_augmentation(m46["target_occ"], m46["bone"], vol46)
    assert aug["planned_volume_mm3"] == pytest.approx(P.GT_AUG_MM3, rel=0.05)

    r16 = r16_thick_mucosa
    rbh = residual_bone_height(
        r16["bone_lm"],
        r16["air_lm"],
        r16["vol"],
        site_lps=PS.SITE_LPS,
        axis_lps=PS.AXIS_LPS,
        error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
    )
    assert rbh.rbh_mm == pytest.approx(PS.GT_RBH_MM, abs=THAM_SO_MO_RBH_TOL_MM)
    assert abs(rbh.rbh_mm - (PS.GT_RBH_MM + 4.0)) > 3.0


# ===========================================================================
# Part 2: Contract tests (XFAIL STRICT) for ivn.decision.adapter (WP A7-03b)
# ===========================================================================


def test_r46_analytic_and_direct_geometry_equivalence(r46_std, tmp_path: Path) -> None:
    """Contract 1: R46 metrics match analytic GT AND direct core calls within +-1e-6."""
    vol, m = r46_std
    cfg = _make_config()
    metric_names = (
        "clearance_canal_mm",
        "clearance_canal_effective_mm",
        "collision_canal",
        "clearance_root_mm",
        "clearance_root_effective_mm",
        "collision_root",
        "min_ridge_width_mm",
        "max_width_deficit_mm",
        "planned_graft_volume_mm3",
        "prosthetic_angle_deg",
        "platform_offset_mm",
        "intervention_level",
        "estimated_cost_vnd",
        "cost_has_uncertain_components",
        "in_catalog",
        "discretization_uncertainty_mm",
    )

    plan_none = ImplantPlan(
        implant_kind="standard",
        diameter_mm=4.0,
        length_mm=10.0,
        platform_lps=(0.0, 0.0, -21.0),
        axis_lps=(0.0, 0.0, -1.0),
        graft_type="none",
        graft_volume_mm3=None,
        catalog_ref="SYNTH-4.0x10",
    )
    masks_none = {
        "bone": m["bone"],
        "mandibular_canal": m["canal"],
        "adjacent_roots": m["roots"],
    }

    cand_none = build_candidate(
        "R46-NONE",
        plan_none,
        vol,
        masks_none,
        metric_names=metric_names,
        config=cfg,
        cost_inputs=SYNTH_COST_INPUTS,
        ideal_axis_lps=(0.0, 0.0, -1.0),
        ideal_entry_lps=(0.0, 0.0, -21.0),
        site_fdi=46,
    )
    assert isinstance(cand_none, Candidate)
    assert cand_none.plan.graft_volume_mm3 is None

    # Direct canonical core calls for +/- 1e-6 single-source-of-truth equivalence
    imp = Implant(
        entry_lps=plan_none.platform_lps,
        apex_lps=plan_none.apex_lps,
        diameter_mm=plan_none.diameter_mm,
        catalog_ref=plan_none.catalog_ref,
    )
    gt_canal = clearance_to_structure(
        imp, m["canal"], vol, error_budget_mm=cfg.error_budget_mm, structure_name="mandibular_canal"
    )
    gt_root = clearance_to_structure(
        imp, m["roots"], vol, error_budget_mm=cfg.error_budget_mm, structure_name="adjacent_roots"
    )
    gt_prof = width_profile(m["bone"], vol, imp, cfg.bl_dir_lps, cfg.depths_mm)
    gt_def = width_deficit(gt_prof, imp.diameter_mm, cfg.min_wall_mm)
    gt_min_w = min(float(r["width_mm"]) for r in gt_prof)
    gt_max_def = max(float(r["deficit_mm"]) for r in gt_def)

    # Lead duyệt K7_ASK phương án A (2026-12-09): một chiều (cận dưới bảo thủ đã chứng minh).
    _k7_b = conservative_clearance_bound_mm(imp, vol.spacing, 0.1)
    assert (
        P.GT_CLEARANCE_MM - _k7_b - THAM_SO_MO_CLEARANCE_TOL_MM
        <= cand_none.metrics["clearance_canal_mm"]
        <= P.GT_CLEARANCE_MM + 1e-9
    )
    assert cand_none.metrics["clearance_canal_mm"] == pytest.approx(gt_canal["value_mm"], abs=1e-6)
    assert cand_none.metrics["clearance_canal_effective_mm"] == pytest.approx(
        gt_canal["value_after_budget_mm"], abs=1e-6
    )
    assert cand_none.metrics["collision_canal"] is False

    assert cand_none.metrics["clearance_root_mm"] == pytest.approx(3.0, abs=THAM_SO_MO_CLEARANCE_TOL_MM)
    assert cand_none.metrics["clearance_root_mm"] == pytest.approx(gt_root["value_mm"], abs=1e-6)
    assert cand_none.metrics["clearance_root_effective_mm"] == pytest.approx(
        gt_root["value_after_budget_mm"], abs=1e-6
    )
    assert cand_none.metrics["collision_root"] is False

    assert cand_none.metrics["min_ridge_width_mm"] == pytest.approx(4.0, abs=THAM_SO_MO_WIDTH_TOL_MM)
    assert cand_none.metrics["min_ridge_width_mm"] == pytest.approx(gt_min_w, abs=1e-6)
    assert cand_none.metrics["max_width_deficit_mm"] == pytest.approx(3.0, abs=THAM_SO_MO_WIDTH_TOL_MM)
    assert cand_none.metrics["max_width_deficit_mm"] == pytest.approx(gt_max_def, abs=1e-6)

    assert cand_none.metrics["planned_graft_volume_mm3"] == pytest.approx(0.0, abs=1e-6)
    assert cand_none.metrics["prosthetic_angle_deg"] == pytest.approx(0.0, abs=1e-6)
    assert cand_none.metrics["platform_offset_mm"] == pytest.approx(0.0, abs=1e-6)
    assert cand_none.metrics["intervention_level"] == 0
    assert cand_none.metrics["estimated_cost_vnd"] == 20_000_000
    assert cand_none.metrics["cost_has_uncertain_components"] is False
    assert cand_none.metrics["in_catalog"] is True
    assert cand_none.metrics["discretization_uncertainty_mm"] == pytest.approx(0.5 * max(vol.spacing), abs=1e-6)

    # GBR scenario using CroppedOccupancy target_bone
    plan_gbr = ImplantPlan(
        implant_kind="standard",
        diameter_mm=4.0,
        length_mm=10.0,
        platform_lps=(0.0, 0.0, -21.0),
        axis_lps=(0.0, 0.0, -1.0),
        graft_type="gbr",
        graft_volume_mm3=None,
        catalog_ref="SYNTH-4.0x10",
    )
    masks_gbr = {**masks_none, "target_bone": m["target_occ"]}
    cand_gbr = build_candidate(
        "R46-GBR",
        plan_gbr,
        vol,
        masks_gbr,
        metric_names=metric_names,
        config=cfg,
        cost_inputs=SYNTH_COST_INPUTS,
        ideal_axis_lps=(0.0, 0.0, -1.0),
        ideal_entry_lps=(0.0, 0.0, -21.0),
        site_fdi=46,
    )
    _, gt_aug = planned_augmentation(m["target_occ"], m["bone"], vol)
    assert cand_gbr.metrics["planned_graft_volume_mm3"] == pytest.approx(P.GT_AUG_MM3, rel=0.05)
    assert cand_gbr.metrics["planned_graft_volume_mm3"] == pytest.approx(gt_aug["planned_volume_mm3"], abs=1e-6)
    assert cand_gbr.plan.graft_volume_mm3 == pytest.approx(gt_aug["planned_volume_mm3"], abs=1e-6)
    assert cand_gbr.metrics["intervention_level"] == 1
    assert cand_gbr.metrics["estimated_cost_vnd"] == 26_000_000
    assert cand_gbr.metrics["cost_has_uncertain_components"] is True

    # 15-degree tilted axis check against canonical ivn.knowledge.corrections.angle_deg
    th = math.radians(15.0)
    plan_tilt = ImplantPlan(
        implant_kind="standard",
        diameter_mm=4.0,
        length_mm=10.0,
        platform_lps=(0.0, 0.0, -21.0),
        axis_lps=(math.sin(th), 0.0, -math.cos(th)),
        graft_type="none",
        graft_volume_mm3=None,
        catalog_ref="SYNTH-4.0x10",
    )
    cand_tilt = build_candidate(
        "R46-TILT15",
        plan_tilt,
        vol,
        masks_none,
        metric_names=("prosthetic_angle_deg", "platform_offset_mm"),
        config=cfg,
        ideal_axis_lps=(0.0, 0.0, -1.0),
        ideal_entry_lps=(0.0, 0.0, -21.0),
        site_fdi=46,
    )
    assert cand_tilt.metrics["prosthetic_angle_deg"] == pytest.approx(
        angle_deg(plan_tilt.axis_lps, (0.0, 0.0, -1.0)), abs=1e-6
    )
    assert cand_tilt.metrics["prosthetic_angle_deg"] == pytest.approx(15.0, abs=1e-6)
    assert cand_tilt.metrics["platform_offset_mm"] == pytest.approx(0.0, abs=1e-6)

    # Decision Engine + KnowledgeBase JSON roundtrip
    dec_cfg = _r46_decision_config()
    res = decide([cand_none, cand_gbr], dec_cfg)
    assert res.rejected == {}
    assert res.fronts == [["R46-NONE"], ["R46-GBR"]]
    assert res.dominated_by["R46-GBR"] == ["R46-NONE"]
    assert res.presented == ["R46-NONE", "R46-GBR"]
    kb = KnowledgeBase(tmp_path / "ekb.jsonl")
    rid = kb.record_proposal(
        case_ref="SYNTH-R46-CASE",
        site_fdi=46,
        candidates=[cand_none, cand_gbr],
        result=res,
        config=dec_cfg,
    )
    assert rid
    json.dumps([cand_none.to_dict(), cand_gbr.to_dict()], allow_nan=False)


def test_r16_thick_mucosa_rbh_matches_sinus_module_not_air(r16_thick_mucosa) -> None:
    """Contract 2: R16 with mucosa_thickness_mm=4.0 gives RBH ≈ 5.00 mm (NOT 9.00 mm)."""
    r16 = r16_thick_mucosa
    vol = r16["vol"]
    cfg = _make_config(depths_mm=(0.0, 1.0, 2.0, 3.0, 4.0))
    metric_names = (
        "residual_bone_height_mm",
        "residual_bone_height_effective_mm",
        "clearance_sinus_mm",
        "clearance_sinus_effective_mm",
        "collision_sinus",
        "in_catalog",
    )

    plan_short = ImplantPlan(
        implant_kind="short",
        diameter_mm=4.0,
        length_mm=4.0,
        platform_lps=PS.SITE_LPS,
        axis_lps=PS.AXIS_LPS,
        graft_type="none",
        graft_volume_mm3=None,
        catalog_ref="SYNTH-4.0x4",
    )
    masks_seg = {
        "bone": r16["bone_lm"],
        "maxillary_sinus": r16["air_lm"],
    }
    cand_short = build_candidate(
        "R16-SHORT",
        plan_short,
        vol,
        masks_seg,
        metric_names=metric_names,
        config=cfg,
        site_fdi=16,
    )
    gt_rbh = residual_bone_height(
        r16["bone_lm"],
        r16["air_lm"],
        vol,
        site_lps=plan_short.platform_lps,
        axis_lps=plan_short.axis_lps,
        error_budget_mm=cfg.error_budget_mm,
    )
    # K11h (Owner A): certified number <= GT with the exact lower-bound/after-budget relations,
    # otherwise labelled UNKNOWN (None) that is NOT auto-passed by the hard RBH constraint.
    if rbh_safe_or_unknown(cand_short.metrics["residual_bone_height_mm"], PS.GT_RBH_MM):
        assert cand_short.metrics["residual_bone_height_mm"] == pytest.approx(gt_rbh.rbh_lower_bound_mm, abs=1e-6)
        assert cand_short.metrics["residual_bone_height_mm"] <= gt_rbh.rbh_mm + 1e-9
        assert cand_short.metrics["residual_bone_height_effective_mm"] == pytest.approx(
            gt_rbh.rbh_lower_bound_after_budget_mm, abs=1e-6
        )
    else:
        assert gt_rbh.rbh_lower_bound_mm is None
        assert gt_rbh.provenance["rbh_status"] == "UNKNOWN"
        assert cand_short.metrics["residual_bone_height_effective_mm"] is None
        assert_unknown_not_auto_pass(cand_short)

    # Clearance against bony sinus cavity boundary (L=4.0 -> ~1.0 mm safe; L=6.0 -> collision)
    masks_cav = {
        "bone": r16["bone_lm"],
        "maxillary_sinus": r16["cavity_lm"],
    }
    sinus_metrics = (
        "clearance_sinus_mm",
        "clearance_sinus_effective_mm",
        "collision_sinus",
        "residual_bone_height_mm",
        "sinus_lift_mm",
        "in_catalog",
    )
    cand_cav_safe = build_candidate(
        "R16-CAV-SAFE",
        plan_short,
        vol,
        masks_cav,
        metric_names=sinus_metrics,
        config=cfg,
        site_fdi=16,
    )
    gt_sinus_safe = clearance_to_structure(
        Implant(
            entry_lps=plan_short.platform_lps,
            apex_lps=plan_short.apex_lps,
            diameter_mm=plan_short.diameter_mm,
            catalog_ref=plan_short.catalog_ref,
        ),
        r16["cavity_lm"],
        vol,
        error_budget_mm=cfg.error_budget_mm,
        structure_name="maxillary_sinus",
    )
    # Lead duyệt K7_ASK phương án A (2026-12-09): một chiều (cận dưới bảo thủ đã chứng minh).
    _k7_bs = conservative_clearance_bound_mm(
        Implant(
            entry_lps=plan_short.platform_lps,
            apex_lps=plan_short.apex_lps,
            diameter_mm=plan_short.diameter_mm,
            catalog_ref=plan_short.catalog_ref,
        ),
        vol.spacing,
        0.1,
    )
    assert (
        1.0 - _k7_bs - THAM_SO_MO_RBH_TOL_MM
        <= cand_cav_safe.metrics["clearance_sinus_mm"]
        <= 1.0 + 1e-9
    )
    assert cand_cav_safe.metrics["clearance_sinus_mm"] == pytest.approx(gt_sinus_safe["value_mm"], abs=1e-6)
    assert cand_cav_safe.metrics["collision_sinus"] is False
    assert cand_cav_safe.metrics["sinus_lift_mm"] == pytest.approx(0.0, abs=1e-6)

    plan_perf = ImplantPlan(
        implant_kind="standard",
        diameter_mm=4.0,
        length_mm=6.0,
        platform_lps=PS.SITE_LPS,
        axis_lps=PS.AXIS_LPS,
        graft_type="none",
        graft_volume_mm3=None,
        catalog_ref="SYNTH-4.0x6",
    )
    cand_perf = build_candidate(
        "R16-PERF",
        plan_perf,
        vol,
        masks_cav,
        metric_names=sinus_metrics,
        config=cfg,
        site_fdi=16,
    )
    assert cand_perf.metrics["clearance_sinus_mm"] == 0.0
    assert cand_perf.metrics["collision_sinus"] is True
    assert cand_perf.metrics["clearance_sinus_effective_mm"] == pytest.approx(-cfg.error_budget_mm, abs=1e-6)
    assert cand_perf.metrics["sinus_lift_mm"] == pytest.approx(0.0, abs=1e-6)

    # Pass R16-PERF and R16-CAV-SAFE through decide() and verify sinus collision rejection
    sinus_col_cfg = DecisionConfig(
        version="SYNTH-R16-COL",
        approved_by=REVIEWER,
        constraints=(
            Constraint("C-SINUS", "clearance_sinus_mm", ">=", 0.4, source="synthetic-test"),  # Lead K7 2026-12-09: 0.5->0.4, clearance bảo thủ (cận dưới), ngưỡng synthetic
            Constraint("C-SINUS-EFF", "clearance_sinus_effective_mm", ">=", -0.6, source="synthetic-test"),  # Lead K7 2026-12-09: -0.5->-0.6 (effective = cận dưới − error_budget 1.0)
            Constraint("C-SINUS-COL", "collision_sinus", "==", False, source="synthetic-test"),
            Constraint("C-CAT", "in_catalog", "==", True, source="synthetic-test"),
        ),
        objectives=(Objective("clearance_sinus_mm", "max"),),
    )
    res_sinus = decide([cand_perf, cand_cav_safe], sinus_col_cfg)
    assert res_sinus.pareto == ["R16-CAV-SAFE"]
    assert "R16-PERF" in res_sinus.rejected
    assert any("C-SINUS-COL" in r for r in res_sinus.rejected["R16-PERF"])
    assert any("C-SINUS" in r for r in res_sinus.rejected["R16-PERF"])
    assert not any("thiếu hoặc sai chỉ số mục tiêu" in r for r in res_sinus.rejected["R16-PERF"])

    # sinus_lift_mm: crestal vs subcrestal placement (must measure relative to sinus_floor_point_lps, NOT L - rbh)
    plan_lift_crest = ImplantPlan(
        implant_kind="standard",
        diameter_mm=4.0,
        length_mm=8.0,
        platform_lps=PS.SITE_LPS,
        axis_lps=PS.AXIS_LPS,
        graft_type="sinus_lift_crestal",
        graft_volume_mm3=None,
        catalog_ref="SYNTH-4.0x8",
    )
    cand_lift_crest = build_candidate(
        "R16-LIFT-CREST",
        plan_lift_crest,
        vol,
        masks_seg,
        metric_names=("residual_bone_height_mm", "sinus_lift_mm", "intervention_level"),
        config=cfg,
        site_fdi=16,
    )
    t_floor_crest = float(
        np.dot(np.subtract(gt_rbh.sinus_floor_point_lps, plan_lift_crest.platform_lps), plan_lift_crest.axis_lps)
    )
    # K11h: proven upper bound: >= truth (3.0), <= L (fail closed to L on mixed crest cells)
    assert 3.0 - THAM_SO_MO_RBH_TOL_MM <= cand_lift_crest.metrics["sinus_lift_mm"] <= plan_lift_crest.length_mm + 1e-9
    assert (
        max(0.0, plan_lift_crest.length_mm - t_floor_crest) - 1e-6
        <= cand_lift_crest.metrics["sinus_lift_mm"]
        <= plan_lift_crest.length_mm + 1e-9
    )  # Lead K11b 2026-12-10: một chiều, cận bảo thủ
    assert cand_lift_crest.metrics["intervention_level"] == 1

    # Subcrestal placement: platform 1.0 mm deeper (z=6.0), L=7.0 -> apex at z=13.0 -> 3.0 mm past floor (NOT L-rbh=2.0!)
    sub_platform = (0.0, 0.0, PS.CREST_Z + 1.0)
    plan_lift_sub = ImplantPlan(
        implant_kind="standard",
        diameter_mm=4.0,
        length_mm=7.0,
        platform_lps=sub_platform,
        axis_lps=PS.AXIS_LPS,
        graft_type="sinus_lift_crestal",
        graft_volume_mm3=None,
        catalog_ref="SYNTH-4.0x7",
    )
    cand_lift_sub = build_candidate(
        "R16-LIFT-SUB",
        plan_lift_sub,
        vol,
        masks_seg,
        metric_names=("residual_bone_height_mm", "sinus_lift_mm"),
        config=cfg,
        site_fdi=16,
    )
    gt_rbh_sub = residual_bone_height(
        r16["bone_lm"],
        r16["air_lm"],
        vol,
        site_lps=plan_lift_sub.platform_lps,
        axis_lps=plan_lift_sub.axis_lps,
        error_budget_mm=cfg.error_budget_mm,
    )
    t_floor_sub = float(
        np.dot(np.subtract(gt_rbh_sub.sinus_floor_point_lps, plan_lift_sub.platform_lps), plan_lift_sub.axis_lps)
    )
    # K11h: proven upper bound: >= truth (3.0), <= L (fail closed to L on mixed crest cells)
    assert 3.0 - THAM_SO_MO_RBH_TOL_MM <= cand_lift_sub.metrics["sinus_lift_mm"] <= plan_lift_sub.length_mm + 1e-9
    assert (
        max(0.0, plan_lift_sub.length_mm - t_floor_sub) - 1e-6
        <= cand_lift_sub.metrics["sinus_lift_mm"]
        <= plan_lift_sub.length_mm + 1e-9
    )  # Lead K11b 2026-12-10: một chiều, cận bảo thủ
    assert abs(cand_lift_sub.metrics["sinus_lift_mm"] - (plan_lift_sub.length_mm - gt_rbh_sub.rbh_mm)) > 0.5

    # Sinus lift without maxillary_sinus mask -> fail closed None
    cand_lift_missing = build_candidate(
        "R16-LIFT-NO-SINUS",
        plan_lift_crest,
        vol,
        {"bone": r16["bone_lm"]},
        metric_names=("residual_bone_height_mm", "sinus_lift_mm"),
        config=cfg,
        site_fdi=16,
    )
    assert cand_lift_missing.metrics["residual_bone_height_mm"] is None
    assert cand_lift_missing.metrics["sinus_lift_mm"] is None

    # Verify DecisionConfig RBH constraint rejects 5.0 mm (would not fail if falsely 9.0 mm!)
    rbh_cfg = DecisionConfig(
        version="SYNTH-R16-RBH",
        approved_by=REVIEWER,
        constraints=(
            Constraint("C-RBH", "residual_bone_height_mm", ">=", 8.0, source="synthetic-test"),
            Constraint("C-CAT", "in_catalog", "==", True, source="synthetic-test"),
        ),
        objectives=(Objective("residual_bone_height_mm", "max"),),
    )
    res = decide([cand_short], rbh_cfg)
    assert res.no_feasible and "R16-SHORT" in res.rejected
    assert "C-RBH" in res.rejected["R16-SHORT"][0]


def test_fail_closed_none_on_empty_out_of_fov_mismatched_affine_and_bare_ndarray(
    r46_std, r16_thick_mucosa
) -> None:
    """Contract 3: empty mask, out-of-FOV, half-voxel affine shift, bare ndarray -> None + decide() rejects."""
    vol, m = r46_std
    cfg = _make_config()
    std_plan = ImplantPlan(
        "standard", 4.0, 10.0, (0.0, 0.0, -21.0), (0.0, 0.0, -1.0), "none", None, catalog_ref="SYNTH-4.0x10"
    )
    canal_metrics = ("clearance_canal_mm", "clearance_canal_effective_mm", "collision_canal", "in_catalog")
    width_metrics = ("min_ridge_width_mm", "max_width_deficit_mm", "in_catalog")

    canal_dec_cfg = DecisionConfig(
        version="SYNTH-FC-CANAL",
        approved_by=REVIEWER,
        constraints=(Constraint("C-CANAL", "clearance_canal_mm", ">=", 2.0, source="synthetic-test"),),
        objectives=(Objective("clearance_canal_mm", "max"),),
    )
    width_dec_cfg = DecisionConfig(
        version="SYNTH-FC-WIDTH",
        approved_by=REVIEWER,
        constraints=(Constraint("C-WIDTH", "min_ridge_width_mm", ">=", 4.0, source="synthetic-test"),),
        objectives=(Objective("max_width_deficit_mm", "min"),),
    )

    # 3a. Empty canal mask -> None (NEVER 0.0!) -> rejected by decide()
    empty_canal_lm = LabelMap.from_volume(np.zeros_like(m["canal_raw"]), vol)
    c_empty = build_candidate(
        "FC-EMPTY-CANAL",
        std_plan,
        vol,
        {"bone": m["bone"], "mandibular_canal": empty_canal_lm},
        metric_names=canal_metrics,
        config=cfg,
    )
    assert c_empty.metrics["clearance_canal_mm"] is None
    assert c_empty.metrics["clearance_canal_effective_mm"] is None
    assert c_empty.metrics["collision_canal"] is None
    res_empty = decide([c_empty], canal_dec_cfg)
    assert res_empty.no_feasible and "FC-EMPTY-CANAL" in res_empty.rejected
    assert "không tính được" in res_empty.rejected["FC-EMPTY-CANAL"][0]

    # 3b. Missing optional canal mask -> None -> rejected by decide()
    c_missing = build_candidate(
        "FC-MISSING-CANAL",
        std_plan,
        vol,
        {"bone": m["bone"]},
        metric_names=canal_metrics,
        config=cfg,
    )
    assert c_missing.metrics["clearance_canal_mm"] is None
    res_missing = decide([c_missing], canal_dec_cfg)
    assert res_missing.no_feasible and "FC-MISSING-CANAL" in res_missing.rejected

    # 3c. Out-of-FOV implant -> None -> rejected by decide()
    oof_plan = ImplantPlan(
        "standard", 4.0, 10.0, (0.0, 0.0, -10.0), (0.0, 0.0, -1.0), "none", None, catalog_ref="SYNTH-4.0x10"
    )
    c_oof = build_candidate(
        "FC-OOF",
        oof_plan,
        vol,
        {"bone": m["bone"], "mandibular_canal": m["canal"]},
        metric_names=tuple(dict.fromkeys(canal_metrics + width_metrics)),
        config=cfg,
    )
    assert c_oof.metrics["clearance_canal_mm"] is None
    assert c_oof.metrics["clearance_canal_effective_mm"] is None
    assert c_oof.metrics["collision_canal"] is None
    assert c_oof.metrics["min_ridge_width_mm"] is None
    assert c_oof.metrics["max_width_deficit_mm"] is None
    res_oof = decide([c_oof], canal_dec_cfg)
    assert res_oof.no_feasible and "FC-OOF" in res_oof.rejected

    # 3d. Mismatched LabelMap affine (half-voxel shift!) -> None -> rejected by decide()
    shifted_aff = vol.affine.copy()
    shifted_aff[0, 3] += 0.5 * vol.spacing[0]
    shifted_canal_lm = LabelMap(m["canal_raw"], shifted_aff)
    shifted_bone_lm = LabelMap(m["bone_raw"], shifted_aff)
    c_shifted_canal = build_candidate(
        "FC-SHIFT-CANAL",
        std_plan,
        vol,
        {"bone": m["bone"], "mandibular_canal": shifted_canal_lm},
        metric_names=canal_metrics,
        config=cfg,
    )
    assert c_shifted_canal.metrics["clearance_canal_mm"] is None
    assert c_shifted_canal.metrics["clearance_canal_effective_mm"] is None
    assert c_shifted_canal.metrics["collision_canal"] is None
    assert decide([c_shifted_canal], canal_dec_cfg).no_feasible

    c_shifted_bone = build_candidate(
        "FC-SHIFT-BONE",
        std_plan,
        vol,
        {"bone": shifted_bone_lm, "mandibular_canal": m["canal"]},
        metric_names=width_metrics,
        config=cfg,
    )
    assert c_shifted_bone.metrics["min_ridge_width_mm"] is None
    assert c_shifted_bone.metrics["max_width_deficit_mm"] is None
    assert decide([c_shifted_bone], width_dec_cfg).no_feasible

    # 3e. Bare ndarray without affine -> None (NEVER 0.0!) -> rejected by decide()
    c_bare_canal = build_candidate(
        "FC-BARE-CANAL",
        std_plan,
        vol,
        {"bone": m["bone"], "mandibular_canal": m["canal_raw"]},
        metric_names=canal_metrics,
        config=cfg,
    )
    assert c_bare_canal.metrics["clearance_canal_mm"] is None
    assert c_bare_canal.metrics["clearance_canal_effective_mm"] is None
    assert c_bare_canal.metrics["collision_canal"] is None
    assert decide([c_bare_canal], canal_dec_cfg).no_feasible

    c_bare_bone = build_candidate(
        "FC-BARE-BONE",
        std_plan,
        vol,
        {"bone": m["bone_raw"], "mandibular_canal": m["canal"]},
        metric_names=width_metrics,
        config=cfg,
    )
    assert c_bare_bone.metrics["min_ridge_width_mm"] is None
    assert c_bare_bone.metrics["max_width_deficit_mm"] is None
    assert decide([c_bare_bone], width_dec_cfg).no_feasible

    # 3f. R16 mismatched affine & bare ndarray for maxillary_sinus -> RBH & clearance None
    r16 = r16_thick_mucosa
    r16_shifted_aff = r16["vol"].affine.copy()
    r16_shifted_aff[2, 3] += 0.5 * r16["vol"].spacing[2]
    r16_plan = ImplantPlan(
        "short", 4.0, 4.0, PS.SITE_LPS, PS.AXIS_LPS, "none", None, catalog_ref="SYNTH-4.0x4"
    )
    r16_cfg = _make_config(depths_mm=(0.0, 2.0, 4.0))
    rbh_dec_cfg = DecisionConfig(
        version="SYNTH-FC-RBH",
        approved_by=REVIEWER,
        constraints=(Constraint("C-RBH", "residual_bone_height_mm", ">=", 4.0, source="synthetic-test"),),
        objectives=(Objective("residual_bone_height_mm", "max"),),
    )

    c_r16_shift = build_candidate(
        "FC-R16-SHIFT",
        r16_plan,
        r16["vol"],
        {"bone": r16["bone_lm"], "maxillary_sinus": LabelMap(r16["seg"].air_mask, r16_shifted_aff)},
        metric_names=("residual_bone_height_mm", "clearance_sinus_mm"),
        config=r16_cfg,
    )
    assert c_r16_shift.metrics["residual_bone_height_mm"] is None
    assert c_r16_shift.metrics["clearance_sinus_mm"] is None
    assert decide([c_r16_shift], rbh_dec_cfg).no_feasible

    c_r16_bare = build_candidate(
        "FC-R16-BARE",
        r16_plan,
        r16["vol"],
        {"bone": r16["seg"].bone_mask, "maxillary_sinus": r16["seg"].air_mask},
        metric_names=("residual_bone_height_mm", "clearance_sinus_mm"),
        config=r16_cfg,
    )
    assert c_r16_bare.metrics["residual_bone_height_mm"] is None
    assert c_r16_bare.metrics["clearance_sinus_mm"] is None
    assert decide([c_r16_bare], rbh_dec_cfg).no_feasible

    # 3g. Axis outside bone (in FOV but outside bone mask) -> width/deficit None
    off_bone_plan = ImplantPlan(
        "standard", 4.0, 10.0, (10.0, 0.0, -21.0), (0.0, 0.0, -1.0), "none", None, catalog_ref="SYNTH-4.0x10"
    )
    c_off_bone = build_candidate(
        "FC-OFF-BONE",
        off_bone_plan,
        vol,
        {"bone": m["bone"], "mandibular_canal": m["canal"]},
        metric_names=width_metrics,
        config=cfg,
    )
    assert c_off_bone.metrics["min_ridge_width_mm"] is None
    assert c_off_bone.metrics["max_width_deficit_mm"] is None
    assert decide([c_off_bone], width_dec_cfg).no_feasible

    # 3h. cost_inputs=None -> estimated_cost_vnd=None -> rejected by decide() when cost is an objective
    cost_dec_cfg = DecisionConfig(
        version="SYNTH-FC-COST",
        approved_by=REVIEWER,
        constraints=(),
        objectives=(Objective("estimated_cost_vnd", "min"),),
    )
    c_no_cost = build_candidate(
        "FC-NO-COST",
        std_plan,
        vol,
        {"bone": m["bone"], "mandibular_canal": m["canal"]},
        metric_names=("estimated_cost_vnd", "cost_has_uncertain_components"),
        config=cfg,
        cost_inputs=None,
    )
    assert c_no_cost.metrics["estimated_cost_vnd"] is None
    assert c_no_cost.metrics["cost_has_uncertain_components"] is None
    assert decide([c_no_cost], cost_dec_cfg).no_feasible

    # 3i. graft_type="gbr" without target_bone -> planned_graft_volume_mm3=None -> rejected by decide()
    gbr_no_tgt_plan = ImplantPlan(
        "standard", 4.0, 10.0, (0.0, 0.0, -21.0), (0.0, 0.0, -1.0), "gbr", None, catalog_ref="SYNTH-4.0x10"
    )
    graft_dec_cfg = DecisionConfig(
        version="SYNTH-FC-GRAFT",
        approved_by=REVIEWER,
        constraints=(Constraint("C-GV", "planned_graft_volume_mm3", "<=", 200.0, source="synthetic-test"),),
        objectives=(Objective("planned_graft_volume_mm3", "min"),),
    )
    c_no_tgt = build_candidate(
        "FC-NO-TARGET-BONE",
        gbr_no_tgt_plan,
        vol,
        {"bone": m["bone"], "mandibular_canal": m["canal"]},
        metric_names=("planned_graft_volume_mm3",),
        config=cfg,
    )
    assert c_no_tgt.metrics["planned_graft_volume_mm3"] is None
    assert c_no_tgt.plan.graft_volume_mm3 is None
    assert decide([c_no_tgt], graft_dec_cfg).no_feasible

    # 3j. Shifted affine & bare ndarray for target_bone -> planned_graft_volume_mm3=None -> rejected
    shifted_occ = CroppedOccupancy(
        data=m["occ"].data,
        offset_kji=m["occ"].offset_kji,
        full_shape=m["occ"].full_shape,
        affine=shifted_aff,
    )
    c_shift_tgt = build_candidate(
        "FC-SHIFT-TARGET",
        gbr_no_tgt_plan,
        vol,
        {"bone": m["bone"], "target_bone": shifted_occ},
        metric_names=("planned_graft_volume_mm3",),
        config=cfg,
    )
    assert c_shift_tgt.metrics["planned_graft_volume_mm3"] is None
    assert c_shift_tgt.plan.graft_volume_mm3 is None
    assert decide([c_shift_tgt], graft_dec_cfg).no_feasible

    bare_target = m["bone_raw"] | m["occ"].to_dense().astype(bool)
    c_bare_tgt = build_candidate(
        "FC-BARE-TARGET",
        gbr_no_tgt_plan,
        vol,
        {"bone": m["bone"], "target_bone": bare_target},
        metric_names=("planned_graft_volume_mm3",),
        config=cfg,
    )
    assert c_bare_tgt.metrics["planned_graft_volume_mm3"] is None
    assert c_bare_tgt.plan.graft_volume_mm3 is None
    assert decide([c_bare_tgt], graft_dec_cfg).no_feasible

    # 3k. Empty bone mask -> bone/width/graft/RBH metrics are None -> rejected
    empty_bone_lm = LabelMap.from_volume(np.zeros_like(m["bone_raw"]), vol)
    c_empty_bone = build_candidate(
        "FC-EMPTY-BONE",
        std_plan,
        vol,
        {"bone": empty_bone_lm, "mandibular_canal": m["canal"]},
        metric_names=("min_ridge_width_mm", "max_width_deficit_mm", "planned_graft_volume_mm3"),
        config=cfg,
    )
    assert c_empty_bone.metrics["min_ridge_width_mm"] is None
    assert c_empty_bone.metrics["max_width_deficit_mm"] is None
    assert c_empty_bone.metrics["planned_graft_volume_mm3"] is None
    assert decide([c_empty_bone], width_dec_cfg).no_feasible

    r16_empty_bone_lm = LabelMap.from_volume(np.zeros_like(r16["seg"].bone_mask), r16["vol"])
    c_r16_empty_bone = build_candidate(
        "FC-R16-EMPTY-BONE",
        ImplantPlan(
            "standard", 4.0, 8.0, PS.SITE_LPS, PS.AXIS_LPS, "sinus_lift_crestal", None, catalog_ref="SYNTH-4.0x8"
        ),
        r16["vol"],
        {"bone": r16_empty_bone_lm, "maxillary_sinus": r16["air_lm"]},
        metric_names=("residual_bone_height_mm", "sinus_lift_mm"),
        config=r16_cfg,
    )
    assert c_r16_empty_bone.metrics["residual_bone_height_mm"] is None
    assert c_r16_empty_bone.metrics["sinus_lift_mm"] is None
    assert decide([c_r16_empty_bone], rbh_dec_cfg).no_feasible

    # 3l. Missing catalog item key in cost_inputs -> estimated_cost_vnd=None -> rejected
    missing_item_cost = {**SYNTH_COST_INPUTS, "base_items": ("nonexistent_fixture_item",)}
    c_missing_item = build_candidate(
        "FC-MISSING-COST-KEY",
        std_plan,
        vol,
        {"bone": m["bone"], "mandibular_canal": m["canal"]},
        metric_names=("estimated_cost_vnd", "cost_has_uncertain_components"),
        config=cfg,
        cost_inputs=missing_item_cost,
    )
    assert c_missing_item.metrics["estimated_cost_vnd"] is None
    assert c_missing_item.metrics["cost_has_uncertain_components"] is None
    assert decide([c_missing_item], cost_dec_cfg).no_feasible

    # 3m. ideal_axis_lps=None / ideal_entry_lps=None -> prosthetic metrics are None (NEVER 0.0!)
    c_no_ideal = build_candidate(
        "FC-NO-IDEAL-POSE",
        std_plan,
        vol,
        {"bone": m["bone"], "mandibular_canal": m["canal"]},
        metric_names=("prosthetic_angle_deg", "platform_offset_mm"),
        config=cfg,
        ideal_axis_lps=None,
        ideal_entry_lps=None,
    )
    assert c_no_ideal.metrics["prosthetic_angle_deg"] is None
    assert c_no_ideal.metrics["platform_offset_mm"] is None
    ideal_dec_cfg = DecisionConfig(
        version="SYNTH-FC-IDEAL",
        approved_by=REVIEWER,
        constraints=(Constraint("C-ANG", "prosthetic_angle_deg", "<=", 20.0, source="synthetic-test"),),
        objectives=(Objective("platform_offset_mm", "min"),),
    )
    assert decide([c_no_ideal], ideal_dec_cfg).no_feasible


def test_collision_and_interior_overlap_flagged_and_rejected(r46_std) -> None:
    """Contract 4: collision or enclosed structure -> clearance=0.0, effective<0, collision=True, rejected by C-COL/C-CANAL."""
    vol, m = r46_std
    cfg = _make_config()
    metrics = ("clearance_canal_mm", "clearance_canal_effective_mm", "collision_canal", "in_catalog")
    col_dec_cfg = DecisionConfig(
        version="SYNTH-COL-1",
        approved_by=REVIEWER,
        constraints=(
            Constraint("C-CANAL", "clearance_canal_mm", ">=", 2.0, source="synthetic-test"),
            Constraint("C-CANAL-EFF", "clearance_canal_effective_mm", ">=", 1.0, source="synthetic-test"),
            Constraint("C-COL", "collision_canal", "==", False, source="synthetic-test"),
            Constraint("C-CAT", "in_catalog", "==", True, source="synthetic-test"),
        ),
        objectives=(Objective("clearance_canal_mm", "max"),),
    )

    std_plan = ImplantPlan(
        "standard", 4.0, 10.0, (0.0, 0.0, -21.0), (0.0, 0.0, -1.0), "none", None, catalog_ref="SYNTH-4.0x10"
    )
    c_safe = build_candidate(
        "COL-SAFE",
        std_plan,
        vol,
        {"bone": m["bone"], "mandibular_canal": m["canal"]},
        metric_names=metrics,
        config=cfg,
    )

    # 4a. Direct collision: apex reaches z = -37.0 (center of canal)
    deep_plan = ImplantPlan(
        "standard", 4.0, 16.0, (0.0, 0.0, -21.0), (0.0, 0.0, -1.0), "none", None, catalog_ref="SYNTH-4.0x16"
    )
    c_hit = build_candidate(
        "COL-HIT",
        deep_plan,
        vol,
        {"bone": m["bone"], "mandibular_canal": m["canal"]},
        metric_names=metrics,
        config=cfg,
    )
    assert c_hit.metrics["clearance_canal_mm"] == 0.0
    assert c_hit.metrics["collision_canal"] is True
    assert c_hit.metrics["clearance_canal_effective_mm"] == pytest.approx(-cfg.error_budget_mm, abs=1e-6)
    assert c_hit.metrics["clearance_canal_effective_mm"] < 0.0

    # 4b. Small structure enclosed strictly inside implant body (regression against false-safe)
    inner = np.zeros_like(m["canal_raw"])
    ijk_c = vol.lps_to_index([[0.0, 0.0, -26.0]])[0].round().astype(int)
    inner[ijk_c[2] - 1 : ijk_c[2] + 2, ijk_c[1] - 1 : ijk_c[1] + 2, ijk_c[0] - 1 : ijk_c[0] + 2] = True
    inner_lm = LabelMap.from_volume(inner, vol)
    c_inner = build_candidate(
        "COL-INTERIOR",
        std_plan,
        vol,
        {"bone": m["bone"], "mandibular_canal": inner_lm},
        metric_names=metrics,
        config=cfg,
    )
    assert c_inner.metrics["clearance_canal_mm"] == 0.0
    assert c_inner.metrics["collision_canal"] is True
    assert c_inner.metrics["clearance_canal_effective_mm"] == pytest.approx(-cfg.error_budget_mm, abs=1e-6)
    assert c_inner.metrics["clearance_canal_effective_mm"] < 0.0

    res = decide([c_hit, c_inner, c_safe], col_dec_cfg)
    assert res.pareto == ["COL-SAFE"]
    assert res.presented == ["COL-SAFE"]
    for bad_id in ("COL-HIT", "COL-INTERIOR"):
        assert bad_id in res.rejected
        reasons = res.rejected[bad_id]
        assert any("C-COL" in r for r in reasons)
        assert any("C-CANAL" in r for r in reasons)
        assert not any("thiếu hoặc sai chỉ số mục tiêu" in r for r in reasons)


def test_r46_asymmetric_shifted_tilted_pose_std_and_flipped(r46_std, r46_flipped) -> None:
    """Contract 5a: asymmetric off-center + 10° tilted pose detects (-x,-y,z) sign flips & tilt/offset shortcuts."""
    vol_std, m_std = r46_std
    vol_flip, m_flip = r46_flipped
    cfg = _make_config()

    th = math.radians(10.0)
    s = math.sin(th) / math.sqrt(2.0)
    plan_asym = ImplantPlan(
        implant_kind="standard",
        diameter_mm=3.0,
        length_mm=10.0,
        platform_lps=(0.5, 1.0, -21.0),
        axis_lps=(s, s, -math.cos(th)),
        graft_type="none",
        graft_volume_mm3=None,
        catalog_ref="SYNTH-3.0x10",
    )
    asym_metrics = (
        "clearance_canal_mm",
        "clearance_root_mm",
        "min_ridge_width_mm",
        "max_width_deficit_mm",
        "prosthetic_angle_deg",
        "platform_offset_mm",
    )

    c_std = build_candidate(
        "R46-ASYM-STD",
        plan_asym,
        vol_std,
        {"bone": m_std["bone"], "mandibular_canal": m_std["canal"], "adjacent_roots": m_std["asym_roots"]},
        metric_names=asym_metrics,
        config=cfg,
        ideal_axis_lps=(0.0, 0.0, -1.0),
        ideal_entry_lps=(0.0, 0.0, -21.0),
        site_fdi=46,
    )
    c_flip = build_candidate(
        "R46-ASYM-FLIP",
        plan_asym,
        vol_flip,
        {"bone": m_flip["bone"], "mandibular_canal": m_flip["canal"], "adjacent_roots": m_flip["asym_roots"]},
        metric_names=asym_metrics,
        config=cfg,
        ideal_axis_lps=(0.0, 0.0, -1.0),
        ideal_entry_lps=(0.0, 0.0, -21.0),
        site_fdi=46,
    )

    expected_offset = math.hypot(0.5, 1.0)
    for vol, m, cand in ((vol_std, m_std, c_std), (vol_flip, m_flip, c_flip)):
        imp = Implant(
            entry_lps=plan_asym.platform_lps,
            apex_lps=plan_asym.apex_lps,
            diameter_mm=plan_asym.diameter_mm,
            catalog_ref=plan_asym.catalog_ref,
        )
        gt_can = clearance_to_structure(
            imp, m["canal"], vol, error_budget_mm=cfg.error_budget_mm, structure_name="mandibular_canal"
        )
        gt_root = clearance_to_structure(
            imp, m["asym_roots"], vol, error_budget_mm=cfg.error_budget_mm, structure_name="adjacent_roots"
        )
        gt_prof = width_profile(m["bone"], vol, imp, cfg.bl_dir_lps, cfg.depths_mm)
        gt_def = width_deficit(gt_prof, imp.diameter_mm, cfg.min_wall_mm)
        assert cand.metrics["clearance_canal_mm"] == pytest.approx(gt_can["value_mm"], abs=1e-6)
        assert cand.metrics["clearance_root_mm"] == pytest.approx(gt_root["value_mm"], abs=1e-6)
        assert cand.metrics["min_ridge_width_mm"] == pytest.approx(
            min(float(r["width_mm"]) for r in gt_prof), abs=1e-6
        )
        assert cand.metrics["max_width_deficit_mm"] == pytest.approx(
            max(float(r["deficit_mm"]) for r in gt_def), abs=1e-6
        )
        assert cand.metrics["prosthetic_angle_deg"] == pytest.approx(10.0, abs=1e-6)
        assert cand.metrics["platform_offset_mm"] == pytest.approx(expected_offset, abs=1e-6)
        # An (-x,-y,z) sign-flip bug (~2.925 mm) or vertical-only bug (~2.550 mm) violates < 2.0 mm!
        assert cand.metrics["clearance_root_mm"] < 2.0

    assert c_flip.metrics["clearance_root_mm"] == pytest.approx(
        c_std.metrics["clearance_root_mm"], abs=THAM_SO_MO_FLIP_CLEARANCE_TOL_MM
    )
    assert c_flip.metrics["clearance_canal_mm"] == pytest.approx(
        c_std.metrics["clearance_canal_mm"], abs=THAM_SO_MO_FLIP_CLEARANCE_TOL_MM
    )
    assert c_flip.metrics["min_ridge_width_mm"] == pytest.approx(
        c_std.metrics["min_ridge_width_mm"], abs=THAM_SO_MO_WIDTH_TOL_MM
    )


def test_flipped_lps_orientation_invariance_r46_and_r16(
    r46_std, r46_flipped, r16_thick_mucosa, r16_flipped
) -> None:
    """Contract 5: Flipped CBCT acquisition (row_dir=(-1,0,0)) gives identical LPS metrics within tol."""
    vol_std, m_std = r46_std
    vol_flip, m_flip = r46_flipped
    cfg = _make_config()
    plan_r46 = ImplantPlan(
        "standard", 4.0, 10.0, (0.0, 0.0, -21.0), (0.0, 0.0, -1.0), "gbr", None, catalog_ref="SYNTH-4.0x10"
    )
    r46_metrics = (
        "clearance_canal_mm",
        "min_ridge_width_mm",
        "max_width_deficit_mm",
        "planned_graft_volume_mm3",
    )

    c_std = build_candidate(
        "R46-STD",
        plan_r46,
        vol_std,
        {"bone": m_std["bone"], "mandibular_canal": m_std["canal"], "target_bone": m_std["target_occ"]},
        metric_names=r46_metrics,
        config=cfg,
    )
    c_flip = build_candidate(
        "R46-FLIP",
        plan_r46,
        vol_flip,
        {"bone": m_flip["bone"], "mandibular_canal": m_flip["canal"], "target_bone": m_flip["target_occ"]},
        metric_names=r46_metrics,
        config=cfg,
    )
    assert c_flip.metrics["clearance_canal_mm"] == pytest.approx(
        c_std.metrics["clearance_canal_mm"], abs=THAM_SO_MO_FLIP_CLEARANCE_TOL_MM
    )
    assert c_flip.metrics["min_ridge_width_mm"] == pytest.approx(
        c_std.metrics["min_ridge_width_mm"], abs=THAM_SO_MO_WIDTH_TOL_MM
    )
    assert c_flip.metrics["max_width_deficit_mm"] == pytest.approx(
        c_std.metrics["max_width_deficit_mm"], abs=THAM_SO_MO_WIDTH_TOL_MM
    )
    assert c_flip.metrics["planned_graft_volume_mm3"] == pytest.approx(
        c_std.metrics["planned_graft_volume_mm3"], rel=0.05
    )

    # Flipped R16 sinus RBH invariance (center + off-center curved floor)
    r16_s, r16_f = r16_thick_mucosa, r16_flipped
    r16_cfg = _make_config(depths_mm=(0.0, 2.0, 4.0))
    plan_r16 = ImplantPlan(
        "short", 4.0, 4.0, PS.SITE_LPS, PS.AXIS_LPS, "none", None, catalog_ref="SYNTH-4.0x4"
    )
    c_r16_s = build_candidate(
        "R16-STD",
        plan_r16,
        r16_s["vol"],
        {"bone": r16_s["bone_lm"], "maxillary_sinus": r16_s["air_lm"]},
        metric_names=("residual_bone_height_mm",),
        config=r16_cfg,
    )
    c_r16_f = build_candidate(
        "R16-FLIP",
        plan_r16,
        r16_f["vol"],
        {"bone": r16_f["bone_lm"], "maxillary_sinus": r16_f["air_lm"]},
        metric_names=("residual_bone_height_mm",),
        config=r16_cfg,
    )
    assert c_r16_f.metrics["residual_bone_height_mm"] == pytest.approx(
        c_r16_s.metrics["residual_bone_height_mm"], abs=THAM_SO_MO_RBH_TOL_MM
    )

    plan_r16_off = ImplantPlan(
        "short", 4.0, 4.0, (4.0, 0.0, PS.CREST_Z), PS.AXIS_LPS, "none", None, catalog_ref="SYNTH-4.0x4"
    )
    c_r16_off_s = build_candidate(
        "R16-OFF-STD",
        plan_r16_off,
        r16_s["vol"],
        {"bone": r16_s["bone_lm"], "maxillary_sinus": r16_s["air_lm"]},
        metric_names=("residual_bone_height_mm", "platform_offset_mm"),
        config=r16_cfg,
        ideal_entry_lps=PS.SITE_LPS,
    )
    c_r16_off_f = build_candidate(
        "R16-OFF-FLIP",
        plan_r16_off,
        r16_f["vol"],
        {"bone": r16_f["bone_lm"], "maxillary_sinus": r16_f["air_lm"]},
        metric_names=("residual_bone_height_mm", "platform_offset_mm"),
        config=r16_cfg,
        ideal_entry_lps=PS.SITE_LPS,
    )
    # K11h: certified number <= GT, or UNKNOWN (None) that never auto-passes; flip-invariant either way.
    if rbh_safe_or_unknown(c_r16_off_s.metrics["residual_bone_height_mm"], PS.analytic_rbh_mm(4.0, 0.0)):
        assert c_r16_off_f.metrics["residual_bone_height_mm"] == pytest.approx(
            c_r16_off_s.metrics["residual_bone_height_mm"], abs=THAM_SO_MO_RBH_TOL_MM
        )
    else:
        assert c_r16_off_f.metrics["residual_bone_height_mm"] is None
        assert_unknown_not_auto_pass(c_r16_off_s)
        assert_unknown_not_auto_pass(c_r16_off_f)
    assert c_r16_off_s.metrics["platform_offset_mm"] == pytest.approx(4.0, abs=1e-6)
    assert c_r16_off_f.metrics["platform_offset_mm"] == pytest.approx(4.0, abs=1e-6)


def test_missing_catalog_ref_sets_in_catalog_false_and_rejected(r46_std) -> None:
    """Contract 6: plan.catalog_ref=None -> in_catalog=False -> rejected by DecisionConfig C-CAT."""
    vol, m = r46_std
    cfg = _make_config()
    metrics = ("clearance_canal_mm", "clearance_canal_effective_mm", "collision_canal", "in_catalog")
    plan_no_cat = ImplantPlan(
        "standard", 4.0, 10.0, (0.0, 0.0, -21.0), (0.0, 0.0, -1.0), "none", None, catalog_ref=None
    )
    plan_with_cat = ImplantPlan(
        "standard", 4.0, 10.0, (0.0, 0.0, -21.0), (0.0, 0.0, -1.0), "none", None, catalog_ref="SYNTH-4.0x10"
    )
    cand_no_cat = build_candidate(
        "NO-CAT",
        plan_no_cat,
        vol,
        {"bone": m["bone"], "mandibular_canal": m["canal"]},
        metric_names=metrics,
        config=cfg,
    )
    cand_with_cat = build_candidate(
        "WITH-CAT",
        plan_with_cat,
        vol,
        {"bone": m["bone"], "mandibular_canal": m["canal"]},
        metric_names=metrics,
        config=cfg,
    )
    assert cand_no_cat.metrics["in_catalog"] is False
    assert cand_with_cat.metrics["in_catalog"] is True

    cat_dec_cfg = DecisionConfig(
        version="SYNTH-CAT-1",
        approved_by=REVIEWER,
        constraints=(
            Constraint("C-CANAL", "clearance_canal_mm", ">=", 2.0, source="synthetic-test"),
            Constraint("C-CAT", "in_catalog", "==", True, source="synthetic-test"),
        ),
        objectives=(Objective("clearance_canal_mm", "max"),),
    )
    res = decide([cand_no_cat, cand_with_cat], cat_dec_cfg)
    assert res.pareto == ["WITH-CAT"]
    assert "NO-CAT" in res.rejected
    assert any("C-CAT" in reason for reason in res.rejected["NO-CAT"])
    assert not any("thiếu hoặc sai chỉ số mục tiêu" in reason for reason in res.rejected["NO-CAT"])


def test_structural_invalid_inputs_and_expired_catalog_raise(r46_std) -> None:
    """Structural invalid config/inputs raise AdapterError; expired price catalog raises CostError."""
    vol, m = r46_std
    plan = ImplantPlan(
        "standard", 4.0, 10.0, (0.0, 0.0, -21.0), (0.0, 0.0, -1.0), "none", None, catalog_ref="SYNTH-4.0x10"
    )
    masks = {"bone": m["bone"], "mandibular_canal": m["canal"]}
    cfg = _make_config()

    # Unknown metric name -> AdapterError
    with pytest.raises(AdapterError):
        build_candidate(
            "BAD-METRIC",
            plan,
            vol,
            masks,
            metric_names=("clearance_ian_mm",),
            config=cfg,
        )

    # Empty metric_names -> AdapterError
    with pytest.raises(AdapterError):
        build_candidate(
            "EMPTY-METRICS",
            plan,
            vol,
            masks,
            metric_names=(),
            config=cfg,
        )

    # Empty candidate_id -> AdapterError
    with pytest.raises(AdapterError):
        build_candidate(
            "",
            plan,
            vol,
            masks,
            metric_names=("clearance_canal_mm",),
            config=cfg,
        )

    # Negative error_budget_mm -> AdapterError
    bad_budget_cfg = AdapterMeasurementConfig(
        error_budget_mm=-0.5,
        min_wall_mm=THAM_SO_MO_MIN_WALL_MM,
        bl_dir_lps=THAM_SO_MO_BL_DIR_LPS,
        depths_mm=THAM_SO_MO_DEPTHS_MM,
    )
    with pytest.raises(AdapterError):
        build_candidate(
            "BAD-BUDGET",
            plan,
            vol,
            masks,
            metric_names=("clearance_canal_mm",),
            config=bad_budget_cfg,
        )

    # Non-positive min_wall_mm -> AdapterError
    for bad_wall in (0.0, -1.0):
        bad_wall_cfg = AdapterMeasurementConfig(
            error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
            min_wall_mm=bad_wall,
            bl_dir_lps=THAM_SO_MO_BL_DIR_LPS,
            depths_mm=THAM_SO_MO_DEPTHS_MM,
        )
        with pytest.raises(AdapterError):
            build_candidate(
                "BAD-WALL",
                plan,
                vol,
                masks,
                metric_names=("min_ridge_width_mm",),
                config=bad_wall_cfg,
            )

    # Zero bl_dir_lps or empty depths_mm -> AdapterError
    bad_dir_cfg = AdapterMeasurementConfig(
        error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
        min_wall_mm=THAM_SO_MO_MIN_WALL_MM,
        bl_dir_lps=(0.0, 0.0, 0.0),
        depths_mm=THAM_SO_MO_DEPTHS_MM,
    )
    with pytest.raises(AdapterError):
        build_candidate(
            "BAD-DIR",
            plan,
            vol,
            masks,
            metric_names=("min_ridge_width_mm",),
            config=bad_dir_cfg,
        )
    bad_depths_cfg = AdapterMeasurementConfig(
        error_budget_mm=THAM_SO_MO_ERROR_BUDGET_MM,
        min_wall_mm=THAM_SO_MO_MIN_WALL_MM,
        bl_dir_lps=THAM_SO_MO_BL_DIR_LPS,
        depths_mm=(),
    )
    with pytest.raises(AdapterError):
        build_candidate(
            "BAD-DEPTHS",
            plan,
            vol,
            masks,
            metric_names=("min_ridge_width_mm",),
            config=bad_depths_cfg,
        )

    # Invalid site_fdi (non-permanent, out-of-range, bool) or mandibular+sinus_lift -> AdapterError
    for bad_fdi in (0, 99, 51, True):
        with pytest.raises(AdapterError):
            build_candidate(
                "BAD-FDI",
                plan,
                vol,
                masks,
                metric_names=("clearance_canal_mm",),
                config=cfg,
                site_fdi=bad_fdi,  # type: ignore[arg-type]
            )
    plan_mand_sinus = ImplantPlan(
        "standard", 4.0, 10.0, (0.0, 0.0, -21.0), (0.0, 0.0, -1.0), "sinus_lift_crestal", None, catalog_ref="SYNTH-4.0x10"
    )
    with pytest.raises(AdapterError):
        build_candidate(
            "BAD-MAND-SINUS",
            plan_mand_sinus,
            vol,
            masks,
            metric_names=("in_catalog",),
            config=cfg,
            site_fdi=46,
        )

    # Expired price catalog -> CostError (or AdapterError)
    expired_cost = {**SYNTH_COST_INPUTS, "today_iso": "2027-01-10"}
    with pytest.raises((CostError, AdapterError)):
        build_candidate(
            "EXPIRED-COST",
            plan,
            vol,
            masks,
            metric_names=("estimated_cost_vnd", "cost_has_uncertain_components"),
            config=cfg,
            cost_inputs=expired_cost,
        )
