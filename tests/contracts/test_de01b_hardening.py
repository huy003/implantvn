"""Contract DE-01b hardening tests (Step 1 of A7-01F, Carbon).

Reproduces blocking bugs reported in I014R and I014N for Decision Engine.
Every test is marked ``@pytest.mark.xfail(strict=True)`` until Step 2 (Neon)
implements the fixes on ``wp/A7-01F``. All data is 100% SYNTHETIC.
"""
from __future__ import annotations

import itertools

import numpy as np
import pytest

from ivn.decision import (
    Candidate,
    Constraint,
    DecisionConfig,
    DecisionError,
    ImplantPlan,
    Objective,
    decide,
)
from ivn.decision.pareto import dominates, non_dominated_sort
from ivn.knowledge import PlanTolerance

XFAIL_STEP2 = pytest.mark.xfail(
    strict=True,
    reason="A7-01F step 2 not implemented yet",
)

AX = (0.0, 0.0, -1.0)
REVIEWER = "SYNTHETIC-REVIEWER-1"


def _plan(kind="standard", d=4.0, L=10.0, p=(0.0, 0.0, 0.0), ax=AX, graft="none", gv=None, catalog_ref=None):
    return ImplantPlan(kind, d, L, p, ax, graft, gv, catalog_ref=catalog_ref)


def _cfg(approved_by=REVIEWER, constraints=None, objectives=None):
    if constraints is None:
        constraints = (
            Constraint("C-IAN", "clearance_ian_mm", ">=", 2.0, source="synthetic-test"),
            Constraint("C-CAT", "in_catalog", "==", True, source="synthetic-test"),
        )
    if objectives is None:
        objectives = (
            Objective("cost_mvnd", "min"),
            Objective("invasiveness", "min"),
            Objective("prosthetic_axis_dev_deg", "min"),
        )
    return DecisionConfig(
        version="SYNTH-1",
        approved_by=approved_by,
        constraints=tuple(constraints),
        objectives=tuple(objectives),
    )


def _cand(cid, cost=20.0, inv=2.0, axis_dev=5.0, clr=3.0, cat=True, **extra):
    metrics = {
        "cost_mvnd": cost,
        "invasiveness": inv,
        "prosthetic_axis_dev_deg": axis_dev,
        "clearance_ian_mm": clr,
        "in_catalog": cat,
    }
    metrics.update(extra)
    return Candidate(cid, _plan(), metrics)


@XFAIL_STEP2
def test_nonfinite_constraint_metrics_rejected_fail_closed():
    cfg = _cfg(
        constraints=(
            Constraint("C-IAN", "clearance_ian_mm", ">=", 2.0, source="synthetic-test"),
            Constraint("C-DEF", "bone_deficit_mm", "<=", 5.0, source="synthetic-test"),
        )
    )
    bad_pos_inf = _cand("BAD-PINF", clr=float("inf"), bone_deficit_mm=1.0)
    bad_neg_inf = _cand("BAD-NINF", clr=3.0, bone_deficit_mm=float("-inf"))
    bad_np_pinf = _cand("BAD-NPPINF", clr=np.float32("inf"), bone_deficit_mm=1.0)
    bad_np_ninf = _cand("BAD-NPNINF", clr=3.0, bone_deficit_mm=np.float32("-inf"))
    bad_np_nan = _cand("BAD-NPNAN", clr=np.float32("nan"), bone_deficit_mm=1.0)
    good = _cand("GOOD", clr=3.0, bone_deficit_mm=1.0)

    r = decide([bad_pos_inf, bad_neg_inf, bad_np_pinf, bad_np_ninf, bad_np_nan, good], cfg)
    for bad_id in ("BAD-PINF", "BAD-NINF", "BAD-NPPINF", "BAD-NPNINF", "BAD-NPNAN"):
        assert bad_id in r.rejected and r.rejected[bad_id]
        assert bad_id not in r.pareto and bad_id not in r.presented
    assert r.pareto == ["GOOD"]
    assert r.presented == ["GOOD"]


@XFAIL_STEP2
def test_bool_constraint_metrics_reject_candidate_without_crashing():
    cfg = _cfg(
        constraints=(
            Constraint("C-IAN", "clearance_ian_mm", ">=", 1.0, source="synthetic-test"),
        )
    )
    bad_true = _cand("BAD-TRUE", clr=True)
    bad_false = _cand("BAD-FALSE", clr=False)
    good = _cand("GOOD", clr=3.0)

    r = decide([bad_true, bad_false, good], cfg)
    assert "BAD-TRUE" in r.rejected and r.rejected["BAD-TRUE"]
    assert "BAD-FALSE" in r.rejected and r.rejected["BAD-FALSE"]
    assert r.pareto == ["GOOD"]


@XFAIL_STEP2
@pytest.mark.parametrize("bad_val", [float("-inf"), float("inf")])
def test_inf_in_objective_metrics_rejected_and_never_enters_front_1(bad_val):
    cfg_min = _cfg()
    bad = _cand("BAD", cost=bad_val, inv=0.0, axis_dev=0.0)
    good = _cand("GOOD", cost=20.0, inv=2.0, axis_dev=5.0)
    r_min = decide([bad, good], cfg_min)
    assert "BAD" in r_min.rejected and r_min.rejected["BAD"]
    assert "BAD" not in r_min.pareto and "BAD" not in r_min.presented
    assert r_min.pareto == ["GOOD"]

    cfg_max = _cfg(
        constraints=(),
        objectives=(
            Objective("bone_contact", "max"),
            Objective("cost_mvnd", "min"),
        ),
    )
    bad_max = Candidate("BAD", _plan(), {"bone_contact": bad_val, "cost_mvnd": 10.0})
    good_max = Candidate("GOOD", _plan(), {"bone_contact": 0.8, "cost_mvnd": 20.0})
    r_max = decide([bad_max, good_max], cfg_max)
    assert "BAD" in r_max.rejected and r_max.rejected["BAD"]
    assert "BAD" not in r_max.pareto and "BAD" not in r_max.presented
    assert r_max.pareto == ["GOOD"]


@XFAIL_STEP2
def test_pareto_helpers_reject_length_mismatch_and_nonfinite():
    with pytest.raises((DecisionError, ValueError)):
        dominates((1.0, 2.0), (1.0,))
    with pytest.raises((DecisionError, ValueError)):
        non_dominated_sort({"a": (float("nan"), 1.0), "b": (1.0, 1.0)})
    with pytest.raises((DecisionError, ValueError)):
        non_dominated_sort({"a": (float("-inf"), 1.0), "b": (1.0, 1.0)})


@XFAIL_STEP2
def test_numpy_finite_scalars_accepted_in_constraints_and_objectives():
    cfg = _cfg(
        constraints=(
            Constraint("C-IAN", "clearance_ian_mm", ">=", 2.0, source="synthetic-test"),
            Constraint("C-SITE", "region_code", "==", 46, source="synthetic-test"),
            Constraint("C-CAT", "in_catalog", "==", True, source="synthetic-test"),
        )
    )
    a = _cand(
        "A",
        cost=np.float32(15.5),
        inv=np.int64(1),
        axis_dev=np.float32(5.0),
        clr=np.float32(3.5),
        region_code=np.int64(46),
        cat=True,
    )
    b = _cand(
        "B",
        cost=25.0,
        inv=2,
        axis_dev=10.0,
        clr=np.int64(3),
        region_code=46,
        cat=True,
    )
    r = decide([a, b], cfg)
    assert r.rejected == {}
    assert r.pareto == ["A"]
    assert r.dominated_by["B"] == ["A"]


@XFAIL_STEP2
def test_constraint_value_rejects_nonfinite_and_bool():
    for op in ("<=", ">=", "<", ">"):
        for bad in (float("inf"), float("-inf"), float("nan"), np.float32("nan"), np.float32("inf"), True, False):
            with pytest.raises(DecisionError):
                Constraint("C1", "m", op, bad, source="synthetic-test")
    for op in ("==", "!="):
        for bad in (float("inf"), float("-inf"), float("nan"), np.float32("nan"), np.float32("inf")):
            with pytest.raises(DecisionError):
                Constraint("C2", "m", op, bad, source="synthetic-test")
    # Boolean thresholds for == / != must remain valid
    c_bool = Constraint("C-CAT", "in_catalog", "==", True, source="synthetic-test")
    assert c_bool.value is True


@XFAIL_STEP2
def test_implant_plan_rejects_nonfinite_bool_and_negative_graft():
    for bad in (float("inf"), float("-inf"), float("nan"), True, False):
        with pytest.raises(DecisionError):
            _plan(d=bad)
        with pytest.raises(DecisionError):
            _plan(L=bad)
        with pytest.raises(DecisionError):
            _plan(p=(bad, 0.0, 0.0))
        with pytest.raises(DecisionError):
            _plan(graft="gbr", gv=bad)
    with pytest.raises(DecisionError):
        _plan(ax=(True, 0.0, 0.0))
    with pytest.raises(DecisionError):
        _plan(graft="gbr", gv=-10.0)
    with pytest.raises(DecisionError):
        _plan(graft="none", gv=False)


@XFAIL_STEP2
def test_eq_ne_strict_typing_and_wrong_type_metric_isolation():
    cfg = _cfg(
        constraints=(
            Constraint("C-CAT", "in_catalog", "==", True, source="synthetic-test"),
            Constraint("C-NOT-FALSE", "verified", "!=", False, source="synthetic-test"),
            Constraint("C-ONE", "tier", "==", 1, source="synthetic-test"),
            Constraint("C-ZERO", "penalty", "==", 0, source="synthetic-test"),
            Constraint("C-IAN", "clearance_ian_mm", ">=", 2.0, source="synthetic-test"),
        )
    )
    good = _cand("GOOD", cat=True, verified=True, tier=1, penalty=0, clr=3.0)
    bad_cat_int = _cand("BAD-CAT-1", cat=1, verified=True, tier=1, penalty=0, clr=3.0)
    bad_cat_flt = _cand("BAD-CAT-1F", cat=1.0, verified=True, tier=1, penalty=0, clr=3.0)
    bad_ver_str = _cand("BAD-VER-STR", cat=True, verified="no", tier=1, penalty=0, clr=3.0)
    bad_ver_int = _cand("BAD-VER-INT", cat=True, verified=1, tier=1, penalty=0, clr=3.0)
    bad_tier_bool = _cand("BAD-TIER-BOOL", cat=True, verified=True, tier=True, penalty=0, clr=3.0)
    bad_pen_bool = _cand("BAD-PEN-BOOL", cat=True, verified=True, tier=1, penalty=False, clr=3.0)
    bad_clr_str = _cand("BAD-CLR-STR", cat=True, verified=True, tier=1, penalty=0, clr="3.0")

    r = decide(
        [bad_cat_int, bad_cat_flt, bad_ver_str, bad_ver_int, bad_tier_bool, bad_pen_bool, bad_clr_str, good],
        cfg,
    )
    for bad_id in (
        "BAD-CAT-1",
        "BAD-CAT-1F",
        "BAD-VER-STR",
        "BAD-VER-INT",
        "BAD-TIER-BOOL",
        "BAD-PEN-BOOL",
        "BAD-CLR-STR",
    ):
        assert bad_id in r.rejected and r.rejected[bad_id]
    assert r.pareto == ["GOOD"]
    assert r.presented == ["GOOD"]


@XFAIL_STEP2
def test_approved_by_allowlist_accepts_synthetic_reviewer_and_rejects_unlisted():
    cfg = _cfg(approved_by=REVIEWER)
    assert cfg.approved_by == REVIEWER
    cfg2 = DecisionConfig.from_dict(cfg.to_dict())
    assert cfg2.approved_by == REVIEWER
    tol = PlanTolerance(0.5, 3.0, 0.0, 0.0, approved_by=REVIEWER)
    assert tol.approved_by == REVIEWER

    for unlisted in ("unknown-person", "SYNTHETIC-REVIEWER-999", "random-clinician"):
        with pytest.raises(DecisionError):
            _cfg(approved_by=unlisted)
        with pytest.raises(DecisionError):
            DecisionConfig.from_dict({
                "version": "SYNTH-1",
                "approved_by": unlisted,
                "constraints": [],
                "objectives": [{"metric": "cost_mvnd", "sense": "min"}],
            })
        with pytest.raises(DecisionError):
            PlanTolerance(0.5, 3.0, 0.0, 0.0, approved_by=unlisted)


@XFAIL_STEP2
def test_approved_by_rejects_none_and_string_none():
    for bad in (None, "", "   ", "None", "none", "null"):
        with pytest.raises(DecisionError):
            _cfg(approved_by=bad)
        with pytest.raises(DecisionError):
            DecisionConfig.from_dict({
                "version": "SYNTH-1",
                "approved_by": bad,
                "constraints": [],
                "objectives": [{"metric": "cost_mvnd", "sense": "min"}],
            })
        with pytest.raises(DecisionError):
            PlanTolerance(0.5, 3.0, 0.0, 0.0, approved_by=bad)


@XFAIL_STEP2
@pytest.mark.parametrize(
    "ai_name",
    [
        "claude-3",
        "gemini-pro",
        "gpt-4",
        "ai-agent",
        "subagent",
        "llm",
        "system-2",
        "bot",
        "Claude-Opus",
        "LLM",
    ],
)
def test_approved_by_rejects_ai_denylist_names(ai_name):
    with pytest.raises(DecisionError):
        _cfg(approved_by=ai_name)
    with pytest.raises(DecisionError):
        DecisionConfig.from_dict({
            "version": "SYNTH-1",
            "approved_by": ai_name,
            "constraints": [],
            "objectives": [{"metric": "cost_mvnd", "sense": "min"}],
        })
    with pytest.raises(DecisionError):
        PlanTolerance(0.5, 3.0, 0.0, 0.0, approved_by=ai_name)


@XFAIL_STEP2
def test_presented_tie_break_by_candidate_id_regardless_of_input_order():
    cfg = _cfg()
    a = _cand("A", 15, 1, 15)
    c = _cand("C", 22, 2, 5)
    r_ca = decide([c, a], cfg)
    r_ac = decide([a, c], cfg)
    assert r_ca.fronts == [["A", "C"]]
    assert r_ca.presented == ["A", "C"]
    assert r_ac.fronts == [["A", "C"]]
    assert r_ac.presented == ["A", "C"]

    x = _cand("X", 20, 2, 5)
    y = _cand("Y", 20, 2, 5)
    r_yx = decide([y, x], cfg)
    assert r_yx.fronts == [["X", "Y"]]
    assert r_yx.presented == ["X", "Y"]


@XFAIL_STEP2
def test_presented_and_fronts_permutation_invariant():
    cfg = _cfg()
    # Front 1: C and A (neither dominates the other; each dominates both D and B -> n_dominates=2)
    # Front 2: B and D (B cheaper 25<30, D better axis 16<18 -> incomparable, both n_dominates=0)
    cands = [
        _cand("D", 30, 3, 16),
        _cand("C", 22, 2, 5),
        _cand("B", 25, 3, 18),
        _cand("A", 15, 1, 15),
    ]
    baseline = decide(cands, cfg)
    assert set(baseline.pareto) == {"A", "C"}
    assert baseline.fronts == [["A", "C"], ["B", "D"]]
    assert baseline.presented == ["A", "C", "B", "D"]

    for perm in itertools.permutations(cands):
        res = decide(list(perm), cfg)
        assert set(res.pareto) == set(baseline.pareto)
        assert res.fronts == baseline.fronts
        assert res.presented == baseline.presented
