"""Contract DE-02b hardening tests (Step 1 of A7-01F, Carbon).

Reproduces blocking bugs reported in I014R and I014N for Expert Knowledge Base
and evaluation metrics. Every test is marked ``@pytest.mark.xfail(strict=True)``
until Step 2 (Neon) implements the fixes on ``wp/A7-01F``.
All data is 100% SYNTHETIC.
"""
from __future__ import annotations

import builtins
import io
import json
import os
import random
from pathlib import Path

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
from ivn.knowledge import KnowledgeBase, KnowledgeError, PlanTolerance, plan_deltas
from ivn.knowledge.corrections import angle_deg, changed_fields
from ivn.knowledge.evaluation import agreement_at_k, constraint_violation_rate, evaluation_report

XFAIL_STEP2 = pytest.mark.xfail(
    strict=True,
    reason="A7-01F step 2 not implemented yet",
)

AX = (0.0, 0.0, -1.0)
REVIEWER = "SYNTHETIC-REVIEWER-1"


def _plan(kind="standard", d=4.0, L=10.0, p=(0.0, 0.0, 0.0), ax=AX, graft="none", gv=None, catalog_ref=None):
    return ImplantPlan(kind, d, L, p, ax, graft, gv, catalog_ref=catalog_ref)


def _cfg(approved_by=REVIEWER):
    return DecisionConfig(
        version="SYNTH-1",
        approved_by=approved_by,
        constraints=(
            Constraint("C-IAN", "clearance_ian_mm", ">=", 2.0, source="synthetic-test"),
            Constraint("C-CAT", "in_catalog", "==", True, source="synthetic-test"),
        ),
        objectives=(
            Objective("cost_mvnd", "min"),
            Objective("invasiveness", "min"),
            Objective("prosthetic_axis_dev_deg", "min"),
        ),
    )


def _tol(approved_by=REVIEWER):
    return PlanTolerance(position_mm=0.5, angle_deg=3.0, diameter_mm=0.0, length_mm=0.0, approved_by=approved_by)


def _cand(cid, cost=20.0, inv=2.0, axis_dev=5.0, clr=3.0, cat=True, **pk):
    return Candidate(
        cid,
        _plan(**pk),
        {
            "cost_mvnd": cost,
            "invasiveness": inv,
            "prosthetic_axis_dev_deg": axis_dev,
            "clearance_ian_mm": clr,
            "in_catalog": cat,
        },
    )


def _example():
    return [
        _cand("A", 15, 1, 15, kind="short", L=6.0),
        _cand("B", 25, 3, 5, graft="gbr", gv=300.0),
        _cand("C", 22, 2, 5, graft="gbr", gv=200.0),
    ]


def _proposal(kb, case="SYN-001", cands=None, cfg=None):
    cs = _example() if cands is None else cands
    c = _cfg() if cfg is None else cfg
    rid = kb.record_proposal(case_ref=case, site_fdi=46, candidates=cs, result=decide(cs, c), config=c)
    return rid, cs


@XFAIL_STEP2
def test_angle_deg_1000_oblique_axes_json_roundtrip_accepted(tmp_path):
    rng = random.Random(42)
    axes = []
    while len(axes) < 1000:
        v = (rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0))
        if sum(x * x for x in v) > 1e-6:
            axes.append(v)

    cfg = _cfg()
    # Batch 25 cases per KB file to keep O(N^2) hash verification fast across all 1000 axes.
    batch_size = 25
    for idx, ax in enumerate(axes):
        if idx % batch_size == 0:
            kb = KnowledgeBase(tmp_path / f"ekb_{idx // batch_size}.jsonl")
        p1 = _plan(ax=ax)
        p2 = ImplantPlan.from_dict(json.loads(json.dumps(p1.to_dict(), allow_nan=False)))
        ang = angle_deg(p1.axis_lps, p2.axis_lps)
        assert ang < 1e-9, f"axis {idx}: angle_deg={ang}"
        assert changed_fields(plan_deltas(p1, p2)) == []

        cands = [Candidate("A", p1, {"cost_mvnd": 15, "invasiveness": 1, "prosthetic_axis_dev_deg": 5,
                                     "clearance_ian_mm": 3.0, "in_catalog": True})]
        rid = kb.record_proposal(
            case_ref=f"SYN-AX-{idx:04d}",
            site_fdi=46,
            candidates=cands,
            result=decide(cands, cfg),
            config=cfg,
        )
        out = kb.record_review(
            rid,
            reviewer=REVIEWER,
            verdict="accepted",
            base_candidate_id="A",
            approved_plan=p2,
            reasons={},
        )
        assert out["changed"] == []


@XFAIL_STEP2
def test_angle_deg_rejects_zero_and_nonfinite_vectors():
    for bad in (
        (0.0, 0.0, 0.0),
        (float("nan"), 0.0, -1.0),
        (float("inf"), 0.0, -1.0),
        (float("-inf"), 0.0, -1.0),
    ):
        with pytest.raises((KnowledgeError, ValueError)):
            angle_deg(bad, (0.0, 0.0, -1.0))
        with pytest.raises((KnowledgeError, ValueError)):
            angle_deg((0.0, 0.0, -1.0), bad)


@XFAIL_STEP2
def test_plan_tolerance_rejects_nonfinite_and_bool():
    for bad in (float("nan"), float("inf"), float("-inf"), True, False):
        with pytest.raises((DecisionError, KnowledgeError, ValueError)):
            PlanTolerance(bad, 3.0, 0.0, 0.0, approved_by=REVIEWER)
        with pytest.raises((DecisionError, KnowledgeError, ValueError)):
            PlanTolerance(0.5, bad, 0.0, 0.0, approved_by=REVIEWER)
        with pytest.raises((DecisionError, KnowledgeError, ValueError)):
            PlanTolerance(0.5, 3.0, bad, 0.0, approved_by=REVIEWER)
        with pytest.raises((DecisionError, KnowledgeError, ValueError)):
            PlanTolerance(0.5, 3.0, 0.0, bad, approved_by=REVIEWER)


@XFAIL_STEP2
def test_reasons_text_none_and_blank_rejected(tmp_path):
    kb = KnowledgeBase(tmp_path / "ekb.jsonl")
    rid, cs = _proposal(kb)
    base = cs[2].plan
    moved = ImplantPlan(
        base.implant_kind,
        base.diameter_mm,
        base.length_mm,
        (0.0, 1.0, 0.0),
        base.axis_lps,
        base.graft_type,
        base.graft_volume_mm3,
    )
    for bad_text in (None, "", "   ", 123):
        with pytest.raises(KnowledgeError):
            kb.record_review(
                rid,
                reviewer=REVIEWER,
                verdict="edited",
                base_candidate_id="C",
                approved_plan=moved,
                reasons={
                    "platform_shift_mm": {"code": "prosthetic_axis", "text": bad_text},
                    "apex_shift_mm": {"code": "prosthetic_axis", "text": "valid note"},
                },
            )


@XFAIL_STEP2
def test_graft_volume_none_to_float_and_back_detected_and_requires_reason(tmp_path):
    for gv_ai, gv_app, tag in ((None, 200.0, "NONE-TO-NUM"), (200.0, None, "NUM-TO-NONE")):
        kb = KnowledgeBase(tmp_path / f"ekb_{tag}.jsonl")
        cands = [_cand("G", graft="gbr", gv=gv_ai)]
        rid, _ = _proposal(kb, case=f"SYN-{tag}", cands=cands)
        ai_plan = cands[0].plan
        approved = _plan(graft="gbr", gv=gv_app)

        d = plan_deltas(ai_plan, approved)
        assert d["graft_volume_mm3"] is None
        cf = changed_fields(d)
        assert any("graft_volume" in f for f in cf)

        with pytest.raises(KnowledgeError):
            kb.record_review(
                rid,
                reviewer=REVIEWER,
                verdict="accepted",
                base_candidate_id="G",
                approved_plan=approved,
                reasons={},
            )
        with pytest.raises(KnowledgeError):
            kb.record_review(
                rid,
                reviewer=REVIEWER,
                verdict="edited",
                base_candidate_id="G",
                approved_plan=approved,
                reasons={},
            )
        out = kb.record_review(
            rid,
            reviewer=REVIEWER,
            verdict="edited",
            base_candidate_id="G",
            approved_plan=approved,
            reasons={f: {"code": "bone_volume", "text": "bo sung do luong the tich ghep"} for f in cf},
        )
        assert any("graft_volume" in f for f in out["changed"])


@XFAIL_STEP2
def test_catalog_ref_change_detected_and_requires_reason(tmp_path):
    for ref_ai, ref_app, tag in ((None, "CAT-001", "NONE-TO-REF"), ("CAT-001", "CAT-002", "REF-TO-REF")):
        kb = KnowledgeBase(tmp_path / f"ekb_{tag}.jsonl")
        cands = [_cand("CAT", catalog_ref=ref_ai)]
        rid, _ = _proposal(kb, case=f"SYN-{tag}", cands=cands)
        ai_plan = cands[0].plan
        approved = _plan(catalog_ref=ref_app)

        cf = changed_fields(plan_deltas(ai_plan, approved))
        assert any("catalog_ref" in f for f in cf)

        with pytest.raises(KnowledgeError):
            kb.record_review(
                rid,
                reviewer=REVIEWER,
                verdict="accepted",
                base_candidate_id="CAT",
                approved_plan=approved,
                reasons={},
            )
        with pytest.raises(KnowledgeError):
            kb.record_review(
                rid,
                reviewer=REVIEWER,
                verdict="edited",
                base_candidate_id="CAT",
                approved_plan=approved,
                reasons={},
            )
        out = kb.record_review(
            rid,
            reviewer=REVIEWER,
            verdict="edited",
            base_candidate_id="CAT",
            approved_plan=approved,
            reasons={f: {"code": "implant_stock", "text": "doi ma catalog theo kho"} for f in cf},
        )
        assert any("catalog_ref" in f for f in out["changed"])


@XFAIL_STEP2
@pytest.mark.parametrize(
    "pii_key",
    [
        "PatientName",
        "PatientID",
        "PatientBirthDate",
        "mrn",
        "bhyt",
        "so_ho_so",
        "so_dien_thoai",
        "ma_bn",
        "sđt",
        "họ_tên",
        "địa_chỉ",
        "ho-ten",
        "patientName",
        "ngaySinh",
        "họ tên",
        "ten_benh_nhan",
        "ho_va_ten",
        "diaChi",
    ],
)
def test_pii_keys_blocked_vietnamese_dicom_and_nested_lists(tmp_path, pii_key):
    kb = KnowledgeBase(tmp_path / "ekb.jsonl")
    rid, cs = _proposal(kb)
    kb.record_review(
        rid,
        reviewer=REVIEWER,
        verdict="accepted",
        base_candidate_id="C",
        approved_plan=cs[2].plan,
        reasons={},
    )
    with pytest.raises(KnowledgeError):
        kb.record_followup(rid, by=REVIEWER, date="2027-01-01", outcome={pii_key: "SYNTH-VAL"})
    with pytest.raises(KnowledgeError):
        kb.record_followup(
            rid,
            by=REVIEWER,
            date="2027-01-01",
            outcome={"notes": [{"meta": {pii_key: "SYNTH-VAL"}}]},
        )


@XFAIL_STEP2
def test_pii_keys_blocked_in_proposal_nested_list_metrics(tmp_path):
    kb = KnowledgeBase(tmp_path / "ekb.jsonl")
    c = Candidate(
        "A",
        _plan(),
        {
            "cost_mvnd": 15,
            "invasiveness": 1,
            "prosthetic_axis_dev_deg": 5,
            "clearance_ian_mm": 3.0,
            "in_catalog": True,
            "audit_tags": [{"ho-ten": "SYNTH-VAL"}],
        },
    )
    cfg = _cfg()
    with pytest.raises(KnowledgeError):
        kb.record_proposal(case_ref="SYN-PII-PROP", site_fdi=46, candidates=[c], result=decide([c], cfg), config=cfg)


@XFAIL_STEP2
def test_int_dict_key_in_outcome_rejected_before_writing(tmp_path):
    p = tmp_path / "ekb.jsonl"
    kb = KnowledgeBase(p)
    rid, cs = _proposal(kb)
    kb.record_review(
        rid,
        reviewer=REVIEWER,
        verdict="accepted",
        base_candidate_id="C",
        approved_plan=cs[2].plan,
        reasons={},
    )
    before_bytes = p.read_bytes()

    with pytest.raises(KnowledgeError):
        kb.record_followup(rid, by=REVIEWER, date="2027-03-01", outcome={"scores": {2: "a", 10: "b"}})
    with pytest.raises(KnowledgeError):
        kb.record_followup(rid, by=REVIEWER, date="2027-03-01", outcome={1: "x"})

    assert p.read_bytes() == before_bytes
    assert kb.records()[0]["followups"] == []
    kb.verify()


@XFAIL_STEP2
def test_verify_returns_count_and_last_hash_tuple(tmp_path):
    p = tmp_path / "ekb.jsonl"
    kb = KnowledgeBase(p)
    assert kb.verify() == (0, None)

    _proposal(kb, case="SYN-001")
    res1 = kb.verify()
    assert isinstance(res1, tuple) and len(res1) == 2
    n1, h1 = res1
    assert n1 == 1 and isinstance(h1, str) and len(h1) == 64

    _proposal(kb, case="SYN-002")
    res2 = kb.verify()
    assert isinstance(res2, tuple) and len(res2) == 2
    n2, h2 = res2
    assert n2 == 2 and isinstance(h2, str) and len(h2) == 64 and h2 != h1
    last_ev = json.loads(p.read_text(encoding="utf-8").splitlines()[-1])
    assert h2 == last_ev["hash"]


@XFAIL_STEP2
@pytest.mark.parametrize(
    "tamper_mode",
    [
        "edited_line",
        "deleted_first_line",
        "deleted_middle_line",
        "reordered_lines",
        "truncated_line",
        "broken_json",
        "non_dict_json",
        "missing_fields_dict",
        "non_utf8_bytes",
    ],
)
def test_records_and_verify_raise_knowledge_error_on_tampered_file(tmp_path, tamper_mode):
    p = tmp_path / "ekb.jsonl"
    kb = KnowledgeBase(p)
    _proposal(kb, case="SYN-001")
    _proposal(kb, case="SYN-002")
    _proposal(kb, case="SYN-003")

    lines = p.read_text(encoding="utf-8").splitlines()
    if tamper_mode == "edited_line":
        ev0 = json.loads(lines[0])
        ev0["data"]["site_fdi"] = 36
        lines[0] = json.dumps(ev0, ensure_ascii=False, sort_keys=True)
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    elif tamper_mode == "deleted_first_line":
        p.write_text("\n".join(lines[1:]) + "\n", encoding="utf-8")
    elif tamper_mode == "deleted_middle_line":
        p.write_text("\n".join([lines[0], lines[2]]) + "\n", encoding="utf-8")
    elif tamper_mode == "reordered_lines":
        p.write_text("\n".join([lines[1], lines[0], lines[2]]) + "\n", encoding="utf-8")
    elif tamper_mode == "truncated_line":
        p.write_text("\n".join([lines[0], lines[1], lines[2][:20]]), encoding="utf-8")
    elif tamper_mode == "broken_json":
        p.write_text("\n".join(lines + ["{broken json"]), encoding="utf-8")
    elif tamper_mode == "non_dict_json":
        p.write_text("[1, 2, 3]\n", encoding="utf-8")
    elif tamper_mode == "missing_fields_dict":
        p.write_text("{}\n", encoding="utf-8")
    elif tamper_mode == "non_utf8_bytes":
        p.write_bytes(b"\xff\xfe\x00\x80\n")

    with pytest.raises(KnowledgeError):
        kb.records()
    with pytest.raises(KnowledgeError):
        kb.verify()


@XFAIL_STEP2
def test_kb_writes_lf_only_under_simulated_windows_crlf(tmp_path, monkeypatch):
    p = tmp_path / "ekb.jsonl"
    kb = KnowledgeBase(p)
    root_resolved = tmp_path.resolve()
    orig_open = builtins.open
    orig_path_open = Path.open

    def _is_under_tmp(target) -> bool:
        try:
            Path(target).resolve().relative_to(root_resolved)
            return True
        except Exception:
            return False

    def _maybe_crlf_open(file_arg, mode="r", buffering=-1, encoding=None, errors=None, newline=None, *args, **kwargs):
        if (
            _is_under_tmp(file_arg)
            and isinstance(mode, str)
            and "b" not in mode
            and any(ch in mode for ch in ("a", "w", "x"))
            and newline is None
        ):
            raw_mode = mode + "b"
            raw = orig_open(file_arg, raw_mode)
            return io.TextIOWrapper(raw, encoding=encoding or "utf-8", errors=errors or "strict", newline="\r\n")
        return orig_open(file_arg, mode, buffering, encoding, errors, newline, *args, **kwargs)

    def _path_open(self, mode="r", buffering=-1, encoding=None, errors=None, newline=None):
        return _maybe_crlf_open(self, mode, buffering, encoding, errors, newline)

    monkeypatch.setattr(os, "linesep", "\r\n")
    monkeypatch.setattr(builtins, "open", _maybe_crlf_open)
    monkeypatch.setattr(Path, "open", _path_open)

    rid, cs = _proposal(kb)
    kb.record_review(
        rid,
        reviewer=REVIEWER,
        verdict="accepted",
        base_candidate_id="C",
        approved_plan=cs[2].plan,
        reasons={},
    )
    kb.record_followup(rid, by=REVIEWER, date="2027-03-01", outcome={"osseointegration": "ok_synthetic"})

    raw = p.read_bytes()
    assert b"\r\n" not in raw
    assert b"\r" not in raw
    assert raw.endswith(b"\n")
    assert raw.count(b"\n") == 3


@XFAIL_STEP2
def test_record_review_and_followup_enforce_reviewer_allowlist_and_ai_denylist(tmp_path):
    kb = KnowledgeBase(tmp_path / "ekb.jsonl")
    rid, cs = _proposal(kb, case="SYN-REV-1")
    for bad in (
        None,
        "",
        "None",
        "unknown-person",
        "claude-3",
        "gemini-pro",
        "gpt-4",
        "ai-agent",
        "subagent",
        "llm",
        "system-2",
        "bot",
    ):
        with pytest.raises(KnowledgeError):
            kb.record_review(
                rid,
                reviewer=bad,
                verdict="accepted",
                base_candidate_id="C",
                approved_plan=cs[2].plan,
                reasons={},
            )

    kb.record_review(
        rid,
        reviewer=REVIEWER,
        verdict="accepted",
        base_candidate_id="C",
        approved_plan=cs[2].plan,
        reasons={},
    )
    for bad in (
        None,
        "",
        "None",
        "unknown-person",
        "claude-3",
        "gemini-pro",
        "gpt-4",
        "ai-agent",
        "subagent",
        "llm",
        "system-2",
        "bot",
    ):
        with pytest.raises(KnowledgeError):
            kb.record_followup(rid, by=bad, date="2027-03-01", outcome={"ok": True})


@XFAIL_STEP2
def test_case_ref_trailing_newline_and_bool_minutes_rejected(tmp_path):
    kb = KnowledgeBase(tmp_path / "ekb.jsonl")
    with pytest.raises(KnowledgeError):
        _proposal(kb, case="SYN-001\n")

    rid, cs = _proposal(kb, case="SYN-001")
    with pytest.raises(KnowledgeError):
        kb.record_review(
            rid,
            reviewer=REVIEWER,
            verdict="accepted",
            base_candidate_id="C",
            approved_plan=cs[2].plan,
            reasons={},
            planning_minutes=True,
        )
    with pytest.raises(KnowledgeError):
        kb.record_review(
            rid,
            reviewer=REVIEWER,
            verdict="accepted",
            base_candidate_id="C",
            approved_plan=cs[2].plan,
            reasons={},
            baseline_minutes=True,
        )


@XFAIL_STEP2
def test_duplicate_flagged_violation_ids_rejected_and_rate_bounded(tmp_path):
    kb = KnowledgeBase(tmp_path / "ekb.jsonl")
    cands = [_cand("C-1", cost=15, inv=1, axis_dev=5)]
    rid, cs = _proposal(kb, case="SYN-FLAG-1", cands=cands)

    with pytest.raises(KnowledgeError):
        kb.record_review(
            rid,
            reviewer=REVIEWER,
            verdict="accepted",
            base_candidate_id="C-1",
            approved_plan=cs[0].plan,
            reasons={},
            flagged_violation_ids=["C-1", "C-1"],
        )

    # Also ensure constraint_violation_rate remains in [0.0, 1.0] even on duplicate entries.
    synthetic_rec = {
        "record_id": "rec-1",
        "proposal": {
            "candidates": [cands[0].to_dict()],
            "result": {"presented": ["C-1"]},
        },
        "review": {
            "verdict": "accepted",
            "approved_plan": cs[0].plan.to_dict(),
            "flagged_violation_ids": ["C-1", "C-1"],
            "override_of_rejected": False,
            "deltas": None,
            "planning_minutes": None,
            "baseline_minutes": None,
        },
    }
    cv = constraint_violation_rate([synthetic_rec])
    assert cv["rate"] is not None
    assert 0.0 <= cv["rate"] <= 1.0


@XFAIL_STEP2
def test_agreement_at_k_counts_rejected_all_none_in_denominator(tmp_path):
    kb = KnowledgeBase(tmp_path / "ekb.jsonl")
    r0, cs = _proposal(kb, case="SYN-ACC-0")
    kb.record_review(
        r0,
        reviewer=REVIEWER,
        verdict="accepted",
        base_candidate_id="C",
        approved_plan=cs[2].plan,
        reasons={},
    )
    for i in range(1, 5):
        ri, _ = _proposal(kb, case=f"SYN-REJ-{i}")
        kb.record_review(
            ri,
            reviewer=REVIEWER,
            verdict="rejected_all",
            base_candidate_id=None,
            approved_plan=None,
            reasons={"_overall": {"code": "bone_volume", "text": "can ghep xuong truoc"}},
        )

    recs = kb.records()
    tol = _tol()
    a1 = agreement_at_k(recs, 1, tol)
    a3 = agreement_at_k(recs, 3, tol)
    assert a1["n"] == 5 and a1["count"] == 1 and a1["rate"] == pytest.approx(0.2)
    assert a3["n"] == 5 and a3["count"] == 1 and a3["rate"] == pytest.approx(0.2)

    rep = evaluation_report(recs, tol)
    assert rep["agreement"]["top1"]["n"] == 5
    assert rep["agreement"]["top1"]["rate"] == pytest.approx(0.2)


@XFAIL_STEP2
def test_evaluation_report_accepts_single_pass_generator(tmp_path):
    kb = KnowledgeBase(tmp_path / "ekb.jsonl")
    r1, cs = _proposal(kb, case="SYN-GEN-1")
    kb.record_review(
        r1,
        reviewer=REVIEWER,
        verdict="accepted",
        base_candidate_id="C",
        approved_plan=cs[2].plan,
        reasons={},
        flagged_violation_ids=["A"],
        planning_minutes=10.0,
        baseline_minutes=40.0,
    )
    r2, cs = _proposal(kb, case="SYN-GEN-2")
    a = cs[0].plan
    kb.record_review(
        r2,
        reviewer=REVIEWER,
        verdict="edited",
        base_candidate_id="A",
        approved_plan=_plan(kind=a.implant_kind, d=a.diameter_mm, L=a.length_mm, p=(0.3, 0.0, 0.0), ax=a.axis_lps),
        reasons={k: {"code": "soft_tissue", "text": "doi nhe"} for k in ("platform_shift_mm", "apex_shift_mm")},
        planning_minutes=20.0,
        baseline_minutes=40.0,
    )
    r3, _ = _proposal(kb, case="SYN-GEN-3")
    kb.record_review(
        r3,
        reviewer=REVIEWER,
        verdict="rejected_all",
        base_candidate_id=None,
        approved_plan=None,
        reasons={"_overall": {"code": "bone_volume", "text": "can ghep"}},
    )

    recs = kb.records()
    tol = _tol()
    pairs = [(_plan(), _plan()), (_plan(), _plan(p=(3.0, 0.0, 0.0)))]
    rep_list = evaluation_report(recs, tol, expert_pairs=pairs)
    rep_gen = evaluation_report((r for r in recs), tol, expert_pairs=pairs)
    assert rep_gen == rep_list


@XFAIL_STEP2
def test_agreement_at_k_rejects_invalid_k(tmp_path):
    kb = KnowledgeBase(tmp_path / "ekb.jsonl")
    rid, cs = _proposal(kb)
    kb.record_review(
        rid,
        reviewer=REVIEWER,
        verdict="accepted",
        base_candidate_id="C",
        approved_plan=cs[2].plan,
        reasons={},
    )
    recs = kb.records()
    tol = _tol()
    for bad_k in (True, False, 1.5, 0, -1):
        with pytest.raises((ValueError, TypeError)):
            agreement_at_k(recs, bad_k, tol)
        with pytest.raises((ValueError, TypeError)):
            agreement_at_k([], bad_k, tol)
        with pytest.raises((ValueError, TypeError)):
            evaluation_report(recs, tol, ks=(bad_k,))
