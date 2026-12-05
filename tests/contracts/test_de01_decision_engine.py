"""Contract DE-01 (Technical Lead viết; implementation agent KHÔNG sửa). Decision Engine: ràng buộc cứng -> Pareto. Đáp án tính tay; dữ liệu SYNTHETIC, không phải kết quả lâm sàng."""
import math
import random

import pytest

from ivn.decision import Candidate, Constraint, DecisionConfig, DecisionError, ImplantPlan, Objective, decide
from ivn.decision.pareto import dominates, non_dominated_sort

AX = (0.0, 0.0, -1.0)


def plan(kind="standard", d=4.0, L=10.0, p=(0.0, 0.0, 0.0), ax=AX, graft="none", gv=None):
    return ImplantPlan(kind, d, L, p, ax, graft, gv)


# Ngưỡng dưới đây CHỈ cho test (synthetic), không phải ngưỡng lâm sàng.
CFG = DecisionConfig.from_dict({
    "version": "SYNTH-1", "approved_by": "SYNTHETIC-REVIEWER-1",
    "constraints": [{"id": "C-IAN", "metric": "clearance_ian_mm", "op": ">=", "value": 2.0, "source": "test"},
                    {"id": "C-CAT", "metric": "in_catalog", "op": "==", "value": True, "source": "test"}],
    "objectives": [{"metric": "cost_mvnd", "sense": "min"},
                   {"metric": "invasiveness", "sense": "min"},
                   {"metric": "prosthetic_axis_dev_deg", "sense": "min"}],
})


def cand(cid, cost, inv, axis_dev, clr=3.0, cat=True, **pk):
    return Candidate(cid, plan(**pk), {"cost_mvnd": cost, "invasiveness": inv,
                                       "prosthetic_axis_dev_deg": axis_dev,
                                       "clearance_ian_mm": clr, "in_catalog": cat})


def example():
    """Bảng minh họa của Owner: A ngắn/không ghép, B tiêu chuẩn/ghép/can thiệp cao, C cân bằng."""
    return [cand("A", 15, 1, 15, kind="short", L=6.0),
            cand("B", 25, 3, 5, graft="gbr", gv=300.0),
            cand("C", 22, 2, 5, graft="gbr", gv=200.0)]


def test_owner_example_pareto_has_two_options_and_no_single_best():
    r = decide(example(), CFG)
    # C trội hơn B (rẻ hơn, ít can thiệp hơn, trục bằng nhau). A và C không ai trội ai.
    assert set(r.pareto) == {"A", "C"}
    assert r.dominated_by["B"] == ["C"]
    assert r.fronts == [["C", "A"], ["B"]]   # C trội 1 phương án nên đứng trước A; không dùng trọng số
    assert r.presented == ["C", "A", "B"]
    assert r.rejected == {}


def test_hard_constraints_remove_before_pareto_even_if_better_everywhere():
    cs = example() + [cand("D", 10, 0, 0, clr=1.0),      # tốt nhất mọi tiêu chí nhưng sát ống thần kinh
                      cand("E", 10, 0, 0, cat=False)]    # không có trong catalog
    r = decide(cs, CFG)
    assert set(r.pareto) == {"A", "C"}
    assert "C-IAN" in r.rejected["D"][0] and "1.0" in r.rejected["D"][0]
    assert "C-CAT" in r.rejected["E"][0]


@pytest.mark.parametrize("bad", [None, float("nan")])
def test_missing_constraint_metric_fails_closed(bad):
    r = decide([cand("A", 15, 1, 15, clr=bad)], CFG)
    assert r.no_feasible and r.pareto == []
    assert "không tính được" in r.rejected["A"][0]


def test_missing_objective_metric_is_not_presented():
    c = cand("A", 15, 1, 15)
    del c.metrics["cost_mvnd"]
    r = decide([c, cand("C", 22, 2, 5)], CFG)
    assert r.presented == ["C"] and "cost_mvnd" in r.rejected["A"][0]


def test_identical_vectors_are_both_kept():
    r = decide([cand("X", 20, 2, 5), cand("Y", 20, 2, 5)], CFG)
    assert r.pareto == ["X", "Y"]


def test_max_sense():
    cfg = DecisionConfig("v", "SYNTHETIC-REVIEWER-1", (), (Objective("bone_contact", "max"), Objective("cost", "min")))
    cs = [Candidate("P", plan(), {"bone_contact": 0.9, "cost": 20}),
          Candidate("Q", plan(), {"bone_contact": 0.8, "cost": 20}),
          Candidate("R", plan(), {"bone_contact": 0.7, "cost": 10})]
    r = decide(cs, cfg)
    assert set(r.pareto) == {"P", "R"} and r.dominated_by["Q"] == ["P"]


def test_pareto_matches_bruteforce_definition():
    rng = random.Random(7)
    vecs = {f"c{i}": tuple(rng.randint(0, 6) for _ in range(3)) for i in range(40)}
    fronts, dom = non_dominated_sort(vecs)
    f0 = set(fronts[0])
    for i, v in vecs.items():
        beaten = any(dominates(w, v) for j, w in vecs.items() if j != i)
        assert (i in f0) == (not beaten)
    # mỗi phương án ở front k bị ít nhất một phương án ở front k-1 trội hơn
    for k in range(1, len(fronts)):
        for i in fronts[k]:
            assert any(dominates(vecs[j], vecs[i]) for j in fronts[k - 1])
    assert sorted(x for f in fronts for x in f) == sorted(vecs)


def test_duplicate_ids_rejected():
    with pytest.raises(DecisionError, match="trùng"):
        decide([cand("A", 1, 1, 1), cand("A", 2, 2, 2)], CFG)


@pytest.mark.parametrize("who", ["ai", "agent-carbon", "Claude", ""])
def test_config_must_be_approved_by_human(who):
    with pytest.raises(DecisionError):
        DecisionConfig("v", who, (), (Objective("x", "min"),))


def test_config_requires_threshold_source_and_numeric_value():
    with pytest.raises(DecisionError, match="nguồn"):
        Constraint("C1", "clearance_ian_mm", ">=", 2.0, source="")
    with pytest.raises(DecisionError, match="ngưỡng số"):
        Constraint("C1", "clearance_ian_mm", ">=", "2", source="x")
    with pytest.raises(DecisionError, match="mục tiêu"):
        DecisionConfig("v", "SYNTHETIC-REVIEWER-1", (), ())


def test_plan_geometry_analytic():
    p = plan(L=10.0, p=(1.0, 2.0, 3.0), ax=(0.0, 0.0, -2.0))
    assert p.axis_lps == (0.0, 0.0, -1.0)
    assert p.apex_lps == pytest.approx((1.0, 2.0, -7.0))
    with pytest.raises(DecisionError, match="suy biến"):
        plan(ax=(0.0, 0.0, 0.0))
    with pytest.raises(DecisionError, match="ghép"):
        plan(graft="none", gv=50.0)


def test_result_roundtrips_json():
    import json
    r = decide(example(), CFG)
    d = json.loads(json.dumps(r.to_dict(), allow_nan=False))
    assert d["fronts"][0] == ["C", "A"] and d["ordering_rule"]
    assert not math.isnan(json.loads(json.dumps(example()[0].to_dict()))["metrics"]["cost_mvnd"])
