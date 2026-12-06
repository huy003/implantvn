"""Unit tests for ivn.decision.model._validate_reviewer(..., reviewers_path=...) and KnowledgeBase.record_review."""
from __future__ import annotations

import hashlib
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
from ivn.knowledge.store import KnowledgeBase, KnowledgeError, _hash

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


def test_record_review_records_allowlist_path_and_sha256_for_relative_and_contained_paths(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    cfg_dir = tmp_path / "clinic_cfg"
    cfg_dir.mkdir()
    custom = _write_reviewers(cfg_dir / "reviewers.json", ["BS. Trần Minh Quân"])
    expected_sha = hashlib.sha256(custom.read_bytes()).hexdigest()

    # 1. Relative path passed explicitly (with ./ prefix normalized to POSIX)
    monkeypatch.chdir(tmp_path)
    kb_rel, rid_rel, cands_rel = _make_kb_proposal(tmp_path / "kb_rel")
    kb_rel.record_review(
        rid_rel,
        reviewer="BS. Trần Minh Quân",
        verdict="accepted",
        base_candidate_id="P1",
        approved_plan=cands_rel[0].plan,
        reasons={},
        reviewers_path="./clinic_cfg/reviewers.json",
    )
    assert kb_rel.verify()[0] == 2
    rev_rel = kb_rel.records()[0]["review"]
    assert rev_rel["reviewers_allowlist_path"] == "clinic_cfg/reviewers.json"
    assert rev_rel["reviewers_allowlist_sha256"] == expected_sha

    # 2. Absolute path inside cwd -> stored relative to cwd with POSIX slashes
    kb_cwd, rid_cwd, cands_cwd = _make_kb_proposal(tmp_path / "kb_cwd")
    kb_cwd.record_review(
        rid_cwd,
        reviewer="BS. Trần Minh Quân",
        verdict="accepted",
        base_candidate_id="P1",
        approved_plan=cands_cwd[0].plan,
        reasons={},
        reviewers_path=custom.resolve(),
    )
    assert kb_cwd.verify()[0] == 2
    rev_cwd = kb_cwd.records()[0]["review"]
    assert rev_cwd["reviewers_allowlist_path"] == "clinic_cfg/reviewers.json"
    assert rev_cwd["reviewers_allowlist_sha256"] == expected_sha

    # 3. Absolute path outside cwd but inside KB root -> stored relative to KB parent
    other_cwd = tmp_path / "other_cwd"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)
    kb_root_dir = tmp_path / "case_kb"
    kb_inside, rid_inside, cands_inside = _make_kb_proposal(kb_root_dir)
    inside_cfg_dir = kb_root_dir / "nested"
    inside_cfg_dir.mkdir()
    inside_custom = _write_reviewers(inside_cfg_dir / "site_reviewers.json", ["BS. Phạm Lan Anh"])
    inside_sha = hashlib.sha256(inside_custom.read_bytes()).hexdigest()
    kb_inside.record_review(
        rid_inside,
        reviewer="BS. Phạm Lan Anh",
        verdict="accepted",
        base_candidate_id="P1",
        approved_plan=cands_inside[0].plan,
        reasons={},
        reviewers_path=inside_custom.resolve(),
    )
    assert kb_inside.verify()[0] == 2
    rev_inside = kb_inside.records()[0]["review"]
    assert rev_inside["reviewers_allowlist_path"] == "nested/site_reviewers.json"
    assert rev_inside["reviewers_allowlist_sha256"] == inside_sha


def test_record_review_allowlist_outside_cwd_and_kb_root_and_tamper_detection(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    isolated_cwd = tmp_path / "cwd_dir"
    isolated_cwd.mkdir()
    monkeypatch.chdir(isolated_cwd)

    ext_custom = _write_reviewers(tmp_path / "external_reviewers.json", ["BS. Đỗ Hải Yến"])
    expected_sha = hashlib.sha256(ext_custom.read_bytes()).hexdigest()

    kb, rid, cands = _make_kb_proposal(tmp_path / "kb_dir")
    kb.record_review(
        rid,
        reviewer="BS. Đỗ Hải Yến",
        verdict="accepted",
        base_candidate_id="P1",
        approved_plan=cands[0].plan,
        reasons={},
        reviewers_path=ext_custom,
    )
    assert kb.verify()[0] == 2
    rev = kb.records()[0]["review"]
    assert rev["reviewers_allowlist_path"] == ext_custom.name
    assert "/" not in rev["reviewers_allowlist_path"]
    assert "\\" not in rev["reviewers_allowlist_path"]
    assert str(tmp_path) not in rev["reviewers_allowlist_path"]
    assert rev["reviewers_allowlist_sha256"] == expected_sha

    # Tampering with stored allowlist sha256 on disk must fail kb.verify()
    lines = kb.path.read_text(encoding="utf-8").splitlines()
    tampered_ev = json.loads(lines[1])
    tampered_ev["data"]["reviewers_allowlist_sha256"] = "0" * 64
    lines[1] = json.dumps(tampered_ev, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    kb.path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(KnowledgeError, match="dòng 2"):
        kb.verify()


def test_record_review_default_none_and_legacy_compatibility(tmp_path: Path) -> None:
    # Default reviewers_path=None omits custom allowlist fields
    kb_def, rid_def, cands_def = _make_kb_proposal(tmp_path / "kb_default")
    kb_def.record_review(
        rid_def,
        reviewer=_DEFAULT_REVIEWER,
        verdict="accepted",
        base_candidate_id="P1",
        approved_plan=cands_def[0].plan,
        reasons={},
    )
    assert kb_def.verify()[0] == 2
    rev_def = kb_def.records()[0]["review"]
    assert "reviewers_allowlist_path" not in rev_def
    assert "reviewers_allowlist_sha256" not in rev_def

    # Legacy KB with pre-A9-08d review record + new custom-allowlist review record
    kb_legacy = KnowledgeBase(tmp_path / "legacy" / "ekb.jsonl")
    prop_data = {
        "case_ref": "IVN-LEGACY-1",
        "site_fdi": 46,
        "candidates": [c.to_dict() for c in cands_def],
        "result": decision_engine.decide(
            cands_def,
            DecisionConfig(
                version="cfg-legacy",
                approved_by=_DEFAULT_REVIEWER,
                constraints=(Constraint("C-IAN", "clearance_canal_mm", ">=", 2.0, "SYNTHETIC-TEST"),),
                objectives=(Objective("clearance_canal_mm", "max"),),
            ),
        ).to_dict(),
        "config": DecisionConfig(
            version="cfg-legacy",
            approved_by=_DEFAULT_REVIEWER,
            constraints=(Constraint("C-IAN", "clearance_canal_mm", ">=", 2.0, "SYNTHETIC-TEST"),),
            objectives=(Objective("clearance_canal_mm", "max"),),
        ).to_dict(),
    }
    ev1 = {
        "schema": 1,
        "seq": 1,
        "type": "proposal",
        "record_id": "legacy0000000001",
        "t": "2026-12-01T00:00:00+00:00",
        "data": prop_data,
        "prev": None,
    }
    ev1["hash"] = _hash(ev1)
    ev2 = {
        "schema": 1,
        "seq": 2,
        "type": "review",
        "record_id": "legacy0000000001",
        "t": "2026-12-01T00:05:00+00:00",
        "data": {
            "reviewer": _DEFAULT_REVIEWER,
            "verdict": "accepted",
            "base_candidate_id": "P1",
            "approved_plan": cands_def[0].plan.to_dict(),
            "deltas": {
                "platform_shift_mm": 0.0,
                "apex_shift_mm": 0.0,
                "axis_angle_deg": 0.0,
                "diameter_mm": 0.0,
                "length_mm": 0.0,
                "graft_volume_mm3": None,
                "implant_kind_changed": False,
                "graft_type_changed": False,
                "catalog_ref_changed": False,
            },
            "changed": [],
            "override_of_rejected": False,
            "reasons": {},
            "flagged_violation_ids": [],
            "planning_minutes": None,
            "baseline_minutes": None,
        },
        "prev": ev1["hash"],
    }
    ev2["hash"] = _hash(ev2)
    legacy_lines = [
        json.dumps(ev1, sort_keys=True, ensure_ascii=False, separators=(",", ":")),
        json.dumps(ev2, sort_keys=True, ensure_ascii=False, separators=(",", ":")),
    ]
    kb_legacy.path.write_text("\n".join(legacy_lines) + "\n", encoding="utf-8")
    assert kb_legacy.verify() == (2, ev2["hash"])

    # Append a new review with custom reviewers_path after legacy events
    custom = _write_reviewers(tmp_path / "legacy" / "clinic.json", ["BS. Nguyễn Hoàng Sơn"])
    expected_sha = hashlib.sha256(custom.read_bytes()).hexdigest()
    rid_new = kb_legacy.record_proposal(
        case_ref="IVN-NEW-2",
        site_fdi=46,
        candidates=cands_def,
        result=decision_engine.decide(
            cands_def,
            DecisionConfig(
                version="cfg-new",
                approved_by=_DEFAULT_REVIEWER,
                constraints=(Constraint("C-IAN", "clearance_canal_mm", ">=", 2.0, "SYNTHETIC-TEST"),),
                objectives=(Objective("clearance_canal_mm", "max"),),
            ),
        ),
        config=DecisionConfig(
            version="cfg-new",
            approved_by=_DEFAULT_REVIEWER,
            constraints=(Constraint("C-IAN", "clearance_canal_mm", ">=", 2.0, "SYNTHETIC-TEST"),),
            objectives=(Objective("clearance_canal_mm", "max"),),
        ),
    )
    kb_legacy.record_review(
        rid_new,
        reviewer="BS. Nguyễn Hoàng Sơn",
        verdict="accepted",
        base_candidate_id="P1",
        approved_plan=cands_def[0].plan,
        reasons={},
        reviewers_path=custom,
    )
    n_events, last_hash = kb_legacy.verify()
    assert n_events == 4
    assert isinstance(last_hash, str) and len(last_hash) == 64
    recs = kb_legacy.records()
    assert len(recs) == 2
    assert "reviewers_allowlist_path" not in recs[0]["review"]
    assert recs[1]["review"]["reviewers_allowlist_path"] == "clinic.json"
    assert recs[1]["review"]["reviewers_allowlist_sha256"] == expected_sha


def test_record_review_external_user_dir_never_leaks_parent_dirs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    isolated_cwd = tmp_path / "work" / "app"
    isolated_cwd.mkdir(parents=True)
    monkeypatch.chdir(isolated_cwd)

    user_dir = tmp_path / "Users" / "dr_nguyen" / "secret_clinic"
    user_dir.mkdir(parents=True)
    ext_file = _write_reviewers(user_dir / "clinic_reviewers.json", ["BS. Nguyễn Minh Tâm"])
    expected_sha = hashlib.sha256(ext_file.read_bytes()).hexdigest()

    # 1. External absolute path inside user-named directory -> basename only
    kb_abs, rid_abs, cands_abs = _make_kb_proposal(tmp_path / "kb_abs")
    kb_abs.record_review(
        rid_abs,
        reviewer="BS. Nguyễn Minh Tâm",
        verdict="accepted",
        base_candidate_id="P1",
        approved_plan=cands_abs[0].plan,
        reasons={},
        reviewers_path=ext_file.resolve(),
    )
    assert kb_abs.verify()[0] == 2
    rev_abs = kb_abs.records()[0]["review"]
    assert rev_abs["reviewers_allowlist_path"] == "clinic_reviewers.json"
    assert rev_abs["reviewers_allowlist_sha256"] == expected_sha
    assert "/" not in rev_abs["reviewers_allowlist_path"]
    assert "\\" not in rev_abs["reviewers_allowlist_path"]
    review_line_abs = kb_abs.path.read_text(encoding="utf-8").splitlines()[1]
    for leaked in ("dr_nguyen", "secret_clinic", "Users"):
        assert leaked not in rev_abs["reviewers_allowlist_path"]
        assert leaked not in review_line_abs

    # 2. Relative path with '..' escaping cwd & KB parent -> basename only (no '../Users/...')
    kb_dotdot, rid_dotdot, cands_dotdot = _make_kb_proposal(tmp_path / "kb_dotdot")
    kb_dotdot.record_review(
        rid_dotdot,
        reviewer="BS. Nguyễn Minh Tâm",
        verdict="accepted",
        base_candidate_id="P1",
        approved_plan=cands_dotdot[0].plan,
        reasons={},
        reviewers_path="../../Users/dr_nguyen/secret_clinic/clinic_reviewers.json",
    )
    assert kb_dotdot.verify()[0] == 2
    rev_dotdot = kb_dotdot.records()[0]["review"]
    assert rev_dotdot["reviewers_allowlist_path"] == "clinic_reviewers.json"
    assert rev_dotdot["reviewers_allowlist_sha256"] == expected_sha
    assert "/" not in rev_dotdot["reviewers_allowlist_path"]
    assert "\\" not in rev_dotdot["reviewers_allowlist_path"]
    review_line_dotdot = kb_dotdot.path.read_text(encoding="utf-8").splitlines()[1]
    for leaked in ("dr_nguyen", "secret_clinic", "Users", ".."):
        assert leaked not in rev_dotdot["reviewers_allowlist_path"]
        assert leaked not in review_line_dotdot
