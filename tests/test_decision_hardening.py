"""Unit tests for ivn.decision.model._validate_reviewer(..., reviewers_path=...) and KnowledgeBase.record_review."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ivn.decision import engine as decision_engine
from ivn.decision import model as decision_model
from ivn.decision.model import (
    Candidate,
    Constraint,
    DecisionConfig,
    DecisionError,
    ImplantPlan,
    Objective,
    _validate_reviewer,
)
from ivn.knowledge.store import KnowledgeBase, KnowledgeError

_DEFAULT_REVIEWER = "SYNTHETIC-REVIEWER-1"


def _write_reviewers(path: Path, reviewers: list[object]) -> Path:
    path.write_text(
        json.dumps({"schema_version": "1.0", "reviewers": reviewers}, ensure_ascii=False),
        encoding="utf-8",
    )
    return path


def _make_kb_proposal(tmp_path: Path) -> tuple[KnowledgeBase, str, list[Candidate]]:
    cfg = DecisionConfig(
        version="cfg-a908c-test",
        approved_by=_DEFAULT_REVIEWER,
        constraints=(Constraint("C-IAN", "clearance_canal_mm", ">=", 2.0, "SYNTHETIC-TEST"),),
        objectives=(Objective("clearance_canal_mm", "max"),),
    )
    plan = ImplantPlan(
        implant_kind="standard",
        diameter_mm=4.0,
        length_mm=10.0,
        platform_lps=(0.0, 0.0, 0.0),
        axis_lps=(0.0, 0.0, -1.0),
        graft_type="none",
        graft_volume_mm3=None,
        catalog_ref="SYN-4010",
    )
    cands = [Candidate("P1", plan, {"clearance_canal_mm": 3.2})]
    res = decision_engine.decide(cands, cfg)
    kb = KnowledgeBase(tmp_path / "ekb.jsonl")
    rid = kb.record_proposal(
        case_ref="IVN-A908C-1",
        site_fdi=46,
        candidates=cands,
        result=res,
        config=cfg,
    )
    return kb, rid, cands


def test_validate_reviewer_with_custom_path_accepts_and_preserves_module_global(tmp_path: Path) -> None:
    orig_global = decision_model._REVIEWERS_PATH
    custom = _write_reviewers(
        tmp_path / "custom_reviewers.json",
        ["BS. Nguyễn Văn Minh", "TS. BS. Trần Thị Ái Hương"],
    )

    # Accepts Path and str without mutating _REVIEWERS_PATH
    assert _validate_reviewer("BS. Nguyễn Văn Minh", reviewers_path=custom) == "BS. Nguyễn Văn Minh"
    assert _validate_reviewer("TS. BS. Trần Thị Ái Hương", reviewers_path=str(custom)) == "TS. BS. Trần Thị Ái Hương"
    assert decision_model._REVIEWERS_PATH == orig_global

    # Rejects default-only reviewer when custom path omits it
    with pytest.raises(DecisionError):
        _validate_reviewer(_DEFAULT_REVIEWER, reviewers_path=custom)
    assert decision_model._REVIEWERS_PATH == orig_global

    # Default reviewers_path=None still uses _REVIEWERS_PATH
    assert _validate_reviewer(_DEFAULT_REVIEWER) == _DEFAULT_REVIEWER
    assert decision_model._REVIEWERS_PATH == orig_global


def test_validate_reviewer_custom_path_rejects_ai_and_fails_closed_on_bad_files(tmp_path: Path) -> None:
    orig_global = decision_model._REVIEWERS_PATH
    custom = _write_reviewers(tmp_path / "custom_reviewers.json", ["BS. Lê Đức Hải"])

    for ai_actor in ("claude-3", "gemini-pro", "gpt-4o", "ai", "agent-01", "subagent", "llm", "bot"):
        with pytest.raises(DecisionError):
            _validate_reviewer(ai_actor, reviewers_path=custom)

    # Missing file
    with pytest.raises(DecisionError):
        _validate_reviewer("BS. Lê Đức Hải", reviewers_path=tmp_path / "missing.json")

    # Invalid path types and blank string
    for bad_path in ("", "   ", 123, ["a"]):
        with pytest.raises(DecisionError):
            _validate_reviewer("BS. Lê Đức Hải", reviewers_path=bad_path)  # type: ignore[arg-type]

    # Corrupt JSON, invalid schema, and list containing even a single bad/AI entry
    bad_payloads = [
        "{corrupt json",
        json.dumps(["BS. Lê Đức Hải"]),
        json.dumps({"schema_version": "1.0"}),
        json.dumps({"schema_version": "1.0", "reviewers": "not-a-list"}),
        json.dumps({"schema_version": "1.0", "reviewers": []}),
        json.dumps({"schema_version": "1.0", "reviewers": ["BS. Lê Đức Hải", "claude-3"]}),
        json.dumps({"schema_version": "1.0", "reviewers": ["BS. Lê Đức Hải", ""]}),
        json.dumps({"schema_version": "1.0", "reviewers": ["BS. Lê Đức Hải", " BS. Lê Đức Hải "]}),
        json.dumps({"schema_version": "1.0", "reviewers": ["BS. Lê Đức Hải", 42]}),
    ]
    for idx, content in enumerate(bad_payloads):
        bad_file = tmp_path / f"bad_{idx}.json"
        bad_file.write_text(content, encoding="utf-8")
        with pytest.raises(DecisionError):
            _validate_reviewer("BS. Lê Đức Hải", reviewers_path=bad_file)

    assert decision_model._REVIEWERS_PATH == orig_global


def test_validate_reviewer_none_respects_monkeypatched_module_global(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    custom = _write_reviewers(tmp_path / "monkey_reviewers.json", ["TEMP-CLINICIAN-99"])
    monkeypatch.setattr(decision_model, "_REVIEWERS_PATH", custom)

    assert _validate_reviewer("TEMP-CLINICIAN-99") == "TEMP-CLINICIAN-99"
    with pytest.raises(DecisionError):
        _validate_reviewer(_DEFAULT_REVIEWER)


def test_knowledge_base_record_review_with_custom_reviewers_path_does_not_mutate_global(
    tmp_path: Path,
) -> None:
    orig_global = decision_model._REVIEWERS_PATH
    custom = _write_reviewers(tmp_path / "kb_reviewers.json", ["BS. Võ Hoàng Nam"])

    kb, rid, cands = _make_kb_proposal(tmp_path / "kb_ok")
    with pytest.raises(KnowledgeError):
        kb.record_review(
            rid,
            reviewer="claude-3",
            verdict="accepted",
            base_candidate_id="P1",
            approved_plan=cands[0].plan,
            reasons={},
            reviewers_path=custom,
        )
    with pytest.raises(KnowledgeError):
        kb.record_review(
            rid,
            reviewer=_DEFAULT_REVIEWER,
            verdict="accepted",
            base_candidate_id="P1",
            approved_plan=cands[0].plan,
            reasons={},
            reviewers_path=custom,
        )
    with pytest.raises(KnowledgeError):
        kb.record_review(
            rid,
            reviewer="BS. Võ Hoàng Nam",
            verdict="accepted",
            base_candidate_id="P1",
            approved_plan=cands[0].plan,
            reasons={},
            reviewers_path=tmp_path / "missing_kb_reviewers.json",
        )

    out = kb.record_review(
        rid,
        reviewer="BS. Võ Hoàng Nam",
        verdict="accepted",
        base_candidate_id="P1",
        approved_plan=cands[0].plan,
        reasons={},
        reviewers_path=custom,
    )
    assert out["changed"] == []
    assert decision_model._REVIEWERS_PATH == orig_global
    kb.verify()
