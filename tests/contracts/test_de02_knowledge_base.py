"""Contract DE-02 (Technical Lead viết; implementation agent KHÔNG sửa). Expert Knowledge Base + chỉ số đánh giá. Dữ liệu SYNTHETIC."""
import json
import math

import pytest

from ivn.decision import ImplantPlan, decide
from ivn.knowledge import KnowledgeBase, KnowledgeError, PlanTolerance, plan_deltas, same_plan
from ivn.knowledge.evaluation import evaluation_report

from .test_de01_decision_engine import CFG, example, plan

TOL = PlanTolerance(position_mm=0.5, angle_deg=3.0, diameter_mm=0.0, length_mm=0.0, approved_by="SYNTHETIC-REVIEWER-1")


def _proposal(kb, case="SYN-001"):
    cs = example()
    return kb.record_proposal(case_ref=case, site_fdi=46, candidates=cs, result=decide(cs, CFG), config=CFG), cs


# --- độ lệch hiệu chỉnh: đáp án giải tích ------------------------------------
def test_deltas_analytic():
    a = plan(L=10.0, p=(0, 0, 0), ax=(0, 0, -1))
    th = math.radians(30)
    b = plan(d=4.5, L=10.0, p=(3, 4, 0), ax=(math.sin(th), 0, -math.cos(th)))
    d = plan_deltas(a, b)
    assert d["platform_shift_mm"] == pytest.approx(5.0)
    assert d["axis_angle_deg"] == pytest.approx(30.0)
    # apex a = (0,0,-10); apex b = (3+10 sin30, 4, -10 cos30)
    exp = math.dist((0, 0, -10), (3 + 10 * math.sin(th), 4, -10 * math.cos(th)))
    assert d["apex_shift_mm"] == pytest.approx(exp)
    assert d["diameter_mm"] == pytest.approx(0.5) and d["length_mm"] == 0
    assert d["graft_volume_mm3"] is None          # không bịa 0 khi chưa tính


def test_same_plan_uses_approved_tolerance():
    a = plan()
    assert same_plan(a, plan(p=(0.3, 0.4, 0)), TOL)        # dời 0.5 mm = đúng ngưỡng
    assert not same_plan(a, plan(p=(0.6, 0.8, 0)), TOL)    # 1.0 mm
    assert not same_plan(a, plan(graft="gbr"), TOL)
    with pytest.raises(Exception):
        PlanTolerance(0.5, 3, 0, 0, approved_by="agent-neon")


# --- ghi kho ---------------------------------------------------------------
def test_full_flow_proposal_review_followup(tmp_path):
    kb = KnowledgeBase(tmp_path / "ekb.jsonl")
    rid, cs = _proposal(kb)
    base = cs[2].plan   # C
    moved = ImplantPlan(base.implant_kind, base.diameter_mm, base.length_mm, (0.0, 1.0, 0.0),
                        base.axis_lps, base.graft_type, base.graft_volume_mm3)
    why = {"code": "prosthetic_axis", "text": "dời về giữa khoảng mất răng"}
    with pytest.raises(KnowledgeError, match="apex_shift_mm"):   # tịnh tiến cũng dời apex -> cần lý do
        kb.record_review(rid, reviewer="SYNTHETIC-REVIEWER-1", verdict="edited", base_candidate_id="C",
                         approved_plan=moved, reasons={"platform_shift_mm": why})
    out = kb.record_review(rid, reviewer="SYNTHETIC-REVIEWER-1", verdict="edited", base_candidate_id="C", approved_plan=moved,
                           reasons={"platform_shift_mm": why, "apex_shift_mm": why},
                           planning_minutes=12, baseline_minutes=30)
    assert set(out["changed"]) == {"platform_shift_mm", "apex_shift_mm"}
    assert out["deltas"]["platform_shift_mm"] == pytest.approx(1.0)
    kb.record_followup(rid, by="SYNTHETIC-REVIEWER-1", date="2027-03-01", outcome={"osseointegration": "ok_synthetic"})
    [r] = kb.records()
    assert r["review"]["verdict"] == "edited" and len(r["followups"]) == 1
    kb.verify()


def test_every_change_needs_a_reason(tmp_path):
    kb = KnowledgeBase(tmp_path / "ekb.jsonl")
    rid, cs = _proposal(kb)
    b = cs[0].plan
    longer = ImplantPlan(b.implant_kind, b.diameter_mm, 8.0, b.platform_lps, b.axis_lps, b.graft_type)
    with pytest.raises(KnowledgeError, match="thiếu lý do"):
        kb.record_review(rid, reviewer="SYNTHETIC-REVIEWER-1", verdict="edited", base_candidate_id="A", approved_plan=longer,
                         reasons={})
    with pytest.raises(KnowledgeError, match="accepted"):
        kb.record_review(rid, reviewer="SYNTHETIC-REVIEWER-1", verdict="accepted", base_candidate_id="A", approved_plan=longer,
                         reasons={})
    with pytest.raises(KnowledgeError, match="REASON_CODES"):
        kb.record_review(rid, reviewer="SYNTHETIC-REVIEWER-1", verdict="edited", base_candidate_id="A", approved_plan=longer,
                         reasons={"length_mm": {"code": "vì thích", "text": "x"}})
    # thất bại không được ghi gì
    assert kb.records()[0]["review"] is None


def test_ai_cannot_review_and_review_is_append_only(tmp_path):
    kb = KnowledgeBase(tmp_path / "ekb.jsonl")
    rid, cs = _proposal(kb)
    with pytest.raises(KnowledgeError, match="AI"):
        kb.record_review(rid, reviewer="agent-carbon", verdict="accepted", base_candidate_id="C",
                         approved_plan=cs[2].plan, reasons={})
    kb.record_review(rid, reviewer="SYNTHETIC-REVIEWER-1", verdict="accepted", base_candidate_id="C", approved_plan=cs[2].plan, reasons={})
    with pytest.raises(KnowledgeError, match="append-only"):
        kb.record_review(rid, reviewer="SYNTHETIC-REVIEWER-1", verdict="accepted", base_candidate_id="A", approved_plan=cs[0].plan, reasons={})


def test_override_of_rejected_candidate_needs_reason(tmp_path):
    from .test_de01_decision_engine import cand
    kb = KnowledgeBase(tmp_path / "ekb.jsonl")
    cs = example() + [cand("D", 10, 0, 0, clr=1.0)]
    rid = kb.record_proposal(case_ref="SYN-002", site_fdi=46, candidates=cs, result=decide(cs, CFG), config=CFG)
    with pytest.raises(KnowledgeError, match="_override"):
        kb.record_review(rid, reviewer="SYNTHETIC-REVIEWER-1", verdict="accepted", base_candidate_id="D", approved_plan=cs[3].plan, reasons={})
    out = kb.record_review(rid, reviewer="SYNTHETIC-REVIEWER-1", verdict="accepted", base_candidate_id="D", approved_plan=cs[3].plan,
                           reasons={"_override": {"code": "measurement_error", "text": "canal đo lại, ngưỡng đạt"}})
    assert out["override_of_rejected"] is True


def test_rejected_all_needs_overall_reason(tmp_path):
    kb = KnowledgeBase(tmp_path / "ekb.jsonl")
    rid, _ = _proposal(kb)
    with pytest.raises(KnowledgeError, match="_overall"):
        kb.record_review(rid, reviewer="SYNTHETIC-REVIEWER-1", verdict="rejected_all", base_candidate_id=None, approved_plan=None, reasons={})
    kb.record_review(rid, reviewer="SYNTHETIC-REVIEWER-1", verdict="rejected_all", base_candidate_id=None, approved_plan=None,
                     reasons={"_overall": {"code": "bone_volume", "text": "cần ghép trước, kế hoạch 2 thì"}})


@pytest.mark.parametrize("case_ref", ["Nguyen Van A", "", "a/b"])
def test_case_ref_must_be_pseudonymous(tmp_path, case_ref):
    with pytest.raises(KnowledgeError, match="giả danh"):
        _proposal(KnowledgeBase(tmp_path / "ekb.jsonl"), case=case_ref)


def test_pii_keys_rejected(tmp_path):
    kb = KnowledgeBase(tmp_path / "ekb.jsonl")
    rid, cs = _proposal(kb)
    kb.record_review(rid, reviewer="SYNTHETIC-REVIEWER-1", verdict="accepted", base_candidate_id="C", approved_plan=cs[2].plan, reasons={})
    with pytest.raises(KnowledgeError, match="định danh"):
        kb.record_followup(rid, by="SYNTHETIC-REVIEWER-1", date="2027-01-01", outcome={"note": "ok", "patient": {"Phone": "09"}})


def test_tampering_detected(tmp_path):
    p = tmp_path / "ekb.jsonl"
    kb = KnowledgeBase(p)
    _proposal(kb)
    _proposal(kb, "SYN-002")
    lines = p.read_text(encoding="utf-8").splitlines()
    ev = json.loads(lines[0]); ev["data"]["site_fdi"] = 36
    p.write_text("\n".join([json.dumps(ev, ensure_ascii=False, sort_keys=True), lines[1]]) + "\n", encoding="utf-8")
    with pytest.raises(KnowledgeError, match="dòng 1"):
        kb.verify()
    with pytest.raises(KnowledgeError):
        _proposal(kb, "SYN-003")          # không ghi tiếp lên kho đã hỏng


# --- chỉ số đánh giá ---------------------------------------------------------
def _three_cases(tmp_path):
    """Ca 1: chọn C nguyên (top1). Ca 2: chọn A (top2) dời 0.3 mm. Ca 3: sửa C dời 2 mm (ngoài ngưỡng)."""
    kb = KnowledgeBase(tmp_path / "ekb.jsonl")
    r1, cs = _proposal(kb, "SYN-1")
    kb.record_review(r1, reviewer="SYNTHETIC-REVIEWER-1", verdict="accepted", base_candidate_id="C", approved_plan=cs[2].plan,
                     reasons={}, flagged_violation_ids=["A"], planning_minutes=10, baseline_minutes=40)
    r2, cs = _proposal(kb, "SYN-2")
    a = cs[0].plan
    kb.record_review(r2, reviewer="SYNTHETIC-REVIEWER-1", verdict="edited", base_candidate_id="A",
                     approved_plan=ImplantPlan(a.implant_kind, a.diameter_mm, a.length_mm, (0.3, 0, 0), a.axis_lps, a.graft_type),
                     reasons={k: {"code": "soft_tissue", "text": "x"} for k in ("platform_shift_mm", "apex_shift_mm")},
                     planning_minutes=20, baseline_minutes=40)
    r3, cs = _proposal(kb, "SYN-3")
    c = cs[2].plan
    kb.record_review(r3, reviewer="SYNTHETIC-REVIEWER-1", verdict="edited", base_candidate_id="C",
                     approved_plan=ImplantPlan(c.implant_kind, c.diameter_mm, c.length_mm, (2.0, 0, 0), c.axis_lps,
                                               c.graft_type, c.graft_volume_mm3),
                     reasons={k: {"code": "bone_volume", "text": "x"} for k in ("platform_shift_mm", "apex_shift_mm")})
    return kb.records()


def test_evaluation_metrics_analytic(tmp_path):
    rep = evaluation_report(_three_cases(tmp_path), TOL)
    assert rep["agreement"]["top1"]["rate"] == pytest.approx(1 / 3)   # chỉ ca 1
    assert rep["agreement"]["top3"]["rate"] == pytest.approx(2 / 3)   # ca 1 + ca 2
    assert rep["constraint_violation"]["count"] == 1 and rep["constraint_violation"]["n"] == 9
    assert rep["acceptance"]["accepted"]["rate"] == pytest.approx(1 / 3)
    assert rep["acceptance"]["edited"]["count"] == 2
    assert rep["correction"]["platform_shift_mm"]["median"] == pytest.approx(0.3)   # {0, 0.3, 2.0}
    assert rep["planning_time"] == {"n": 2, "median_engine_min": 15.0, "median_baseline_min": 40.0,
                                    "median_ratio": pytest.approx(0.375)}


def test_empty_kb_reports_none_not_zero(tmp_path):
    rep = evaluation_report([], TOL)
    assert rep["agreement"]["top1"]["rate"] is None
    assert rep["constraint_violation"]["rate"] is None


def test_inter_expert_agreement_is_reference_not_ceiling(tmp_path):
    a = plan()
    pairs = [(a, a), (a, plan(p=(3, 0, 0)))]                  # hai chuyên gia khớp 50%
    rep = evaluation_report(_three_cases(tmp_path), TOL, ks=(3,), expert_pairs=pairs)
    assert rep["inter_expert_reference"]["rate"] == pytest.approx(0.5)
    assert rep["inter_expert_reference"]["role"] == "reference_not_ceiling"
    assert rep["agreement"]["top3"]["rate"] == pytest.approx(2 / 3)   # vượt mốc tham chiếu, không bị cắt
