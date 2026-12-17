"""Unit and CLI tests for scripts/ekb_report.py (WP A8-01 / I015).

All test data is 100% SYNTHETIC (uses SYNTHETIC-REVIEWER-1 from config/reviewers.json).
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ivn.decision import (
    Candidate,
    Constraint,
    DecisionConfig,
    ImplantPlan,
    Objective,
    decide,
)
from ivn.knowledge import KnowledgeBase, PlanTolerance
from ivn.knowledge.evaluation import evaluation_report
from scripts import ekb_report

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "ekb_report.py"
REVIEWER = "SYNTHETIC-REVIEWER-1"
AX = (0.0, 0.0, -1.0)


def _plan(
    kind: str = "standard",
    d: float = 4.0,
    L: float = 10.0,
    p: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ax: tuple[float, float, float] = AX,
    graft: str = "none",
    gv: float | None = None,
    catalog_ref: str | None = None,
) -> ImplantPlan:
    return ImplantPlan(kind, d, L, p, ax, graft, gv, catalog_ref=catalog_ref)


def _cfg() -> DecisionConfig:
    return DecisionConfig(
        version="SYNTH-1",
        approved_by=REVIEWER,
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


def _cand(
    cid: str,
    cost: float,
    inv: float,
    axis_dev: float,
    clr: float = 3.0,
    cat: bool = True,
    **plan_kwargs: Any,
) -> Candidate:
    return Candidate(
        cid,
        _plan(**plan_kwargs),
        {
            "cost_mvnd": cost,
            "invasiveness": inv,
            "prosthetic_axis_dev_deg": axis_dev,
            "clearance_ian_mm": clr,
            "in_catalog": cat,
        },
    )


def _base_candidates() -> list[Candidate]:
    # decide() presents ["C", "A", "B"] because C dominates B and {A, C} are Pareto front 0.
    return [
        _cand("A", 15, 1, 15, kind="short", L=6.0),
        _cand("B", 25, 3, 5, graft="gbr", gv=300.0),
        _cand("C", 22, 2, 5, graft="gbr", gv=200.0),
    ]


def _write_json(path: Path, data: Any) -> Path:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def _write_tolerance(path: Path, **overrides: Any) -> Path:
    payload: dict[str, Any] = {
        "position_mm": 0.5,
        "angle_deg": 3.0,
        "diameter_mm": 0.0,
        "length_mm": 0.0,
        "approved_by": REVIEWER,
    }
    payload.update(overrides)
    return _write_json(path, payload)


def _build_synthetic_kb(kb_path: Path) -> tuple[KnowledgeBase, dict[str, str]]:
    """Dựng kho tri thức synthetic gồm 6 ca đa dạng (accepted, edited, rejected_all, override, unreviewed)."""
    kb = KnowledgeBase(kb_path)
    cfg = _cfg()
    ids: dict[str, str] = {}

    # Ca 1: accepted Top-1 (C), đánh dấu vi phạm A, có đủ thời gian.
    cs1 = _base_candidates()
    r1 = kb.record_proposal(case_ref="SYN-001", site_fdi=46, candidates=cs1, result=decide(cs1, cfg), config=cfg)
    kb.record_review(
        r1,
        reviewer=REVIEWER,
        verdict="accepted",
        base_candidate_id="C",
        approved_plan=cs1[2].plan,
        reasons={},
        flagged_violation_ids=["A"],
        planning_minutes=10.0,
        baseline_minutes=40.0,
    )
    ids["c1"] = r1

    # Ca 2: edited Top-2 (A, graft_volume_mm3=None), dời 0.3 mm (trong ngưỡng 0.5 -> khớp Top-3, trượt Top-1).
    cs2 = _base_candidates()
    r2 = kb.record_proposal(case_ref="SYN-002", site_fdi=46, candidates=cs2, result=decide(cs2, cfg), config=cfg)
    a2 = cs2[0].plan
    edited_a2 = _plan(
        kind=a2.implant_kind,
        d=a2.diameter_mm,
        L=a2.length_mm,
        p=(0.3, 0.0, 0.0),
        ax=a2.axis_lps,
        graft=a2.graft_type,
        gv=a2.graft_volume_mm3,
    )
    kb.record_review(
        r2,
        reviewer=REVIEWER,
        verdict="edited",
        base_candidate_id="A",
        approved_plan=edited_a2,
        reasons={
            "platform_shift_mm": {"code": "soft_tissue", "text": "FREE_TEXT_SENTINEL_MUST_NOT_LEAK_TO_REPORT"},
            "apex_shift_mm": {"code": "soft_tissue", "text": "PHI_SENTINEL_SECOND_FREE_TEXT"},
        },
        planning_minutes=20.0,
        baseline_minutes=40.0,
    )
    ids["c2"] = r2

    # Ca 3: edited Top-1 (C) vượt ngưỡng (dời 2.0 mm, tăng Ø +0.5, tăng L +2.0, ghép +50, đổi catalog_ref).
    cs3 = _base_candidates()
    r3 = kb.record_proposal(case_ref="SYN-003", site_fdi=36, candidates=cs3, result=decide(cs3, cfg), config=cfg)
    c3 = cs3[2].plan
    edited_c3 = _plan(
        kind=c3.implant_kind,
        d=4.5,
        L=12.0,
        p=(2.0, 0.0, 0.0),
        ax=c3.axis_lps,
        graft=c3.graft_type,
        gv=250.0,
        catalog_ref="SYN-CAT-01",
    )
    kb.record_review(
        r3,
        reviewer=REVIEWER,
        verdict="edited",
        base_candidate_id="C",
        approved_plan=edited_c3,
        reasons={
            "platform_shift_mm": {"code": "prosthetic_axis", "text": "PHI_SENTINEL_C3_PLAT"},
            "apex_shift_mm": {"code": "prosthetic_axis", "text": "PHI_SENTINEL_C3_APEX"},
            "diameter_mm": {"code": "bone_volume", "text": "PHI_SENTINEL_C3_DIA"},
            "length_mm": {"code": "bone_volume", "text": "PHI_SENTINEL_C3_LEN"},
            "graft_volume_mm3": {"code": "bone_volume", "text": "PHI_SENTINEL_C3_GRAFT_VOL"},
            "catalog_ref_changed": {"code": "implant_stock", "text": "PHI_SENTINEL_C3_CAT"},
        },
        planning_minutes=None,
        baseline_minutes=None,
    )
    ids["c3"] = r3

    # Ca 4: rejected_all, không có phương án duyệt, chỉ có planning_minutes (baseline=None).
    cs4 = _base_candidates()
    r4 = kb.record_proposal(case_ref="SYN-004", site_fdi=16, candidates=cs4, result=decide(cs4, cfg), config=cfg)
    kb.record_review(
        r4,
        reviewer=REVIEWER,
        verdict="rejected_all",
        base_candidate_id=None,
        approved_plan=None,
        reasons={"_overall": {"code": "anatomy_clearance", "text": "PHI_SENTINEL_REJECT_ALL_NOTE"}},
        planning_minutes=15.0,
        baseline_minutes=None,
    )
    ids["c4"] = r4

    # Ca 5: accepted phương án bị engine loại (D có clearance=1.0 -> override_of_rejected=True).
    cs5 = _base_candidates() + [_cand("D", 10, 0, 0, clr=1.0)]
    r5 = kb.record_proposal(case_ref="SYN-005", site_fdi=26, candidates=cs5, result=decide(cs5, cfg), config=cfg)
    kb.record_review(
        r5,
        reviewer=REVIEWER,
        verdict="accepted",
        base_candidate_id="D",
        approved_plan=cs5[3].plan,
        reasons={"_override": {"code": "measurement_error", "text": "PHI_SENTINEL_OVERRIDE_NOTE"}},
        planning_minutes=30.0,
        baseline_minutes=60.0,
    )
    ids["c5"] = r5

    # Ca 6: proposal chưa được duyệt (review=None).
    cs6 = _base_candidates()
    r6 = kb.record_proposal(case_ref="SYN-006", site_fdi=47, candidates=cs6, result=decide(cs6, cfg), config=cfg)
    ids["c6"] = r6

    return kb, ids


def _write_expert_pairs(path: Path) -> tuple[Path, list[tuple[ImplantPlan, ImplantPlan]]]:
    p_a = _plan()
    p_near = _plan(p=(0.3, 0.4, 0.0))  # shift = 0.5 mm == tol.position_mm -> same_plan True
    p_far = _plan(p=(3.0, 0.0, 0.0))   # shift = 3.0 mm > tol.position_mm -> same_plan False
    pairs = [(p_a, p_near), (p_a, p_far)]
    _write_json(path, [[a.to_dict(), b.to_dict()] for a, b in pairs])
    return path, pairs


def test_report_json_and_csv_match_hand_calculations_and_zero_phi(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    kb_path = tmp_path / "ekb.jsonl"
    kb, ids = _build_synthetic_kb(kb_path)
    expected_n_events, expected_last_hash = kb.verify()

    tol_path = _write_tolerance(tmp_path / "tolerance.json")
    pairs_path, pairs_obj = _write_expert_pairs(tmp_path / "expert_pairs.json")
    out_dir = tmp_path / "out_report"

    rc = ekb_report.main([
        "--kb", str(kb_path),
        "--tolerance", str(tol_path),
        "--expert-pairs", str(pairs_path),
        "--out", str(out_dir),
    ])
    captured = capsys.readouterr()
    assert rc == 0
    assert captured.err == ""

    report_path = out_dir / "report.json"
    csv_path = out_dir / "corrections.csv"
    assert report_path.is_file()
    assert csv_path.is_file()

    # Kiểm tra mã hóa UTF-8 và kết thúc dòng LF trên cả 2 file (cross-platform Windows/Mac).
    raw_json_bytes = report_path.read_bytes()
    raw_csv_bytes = csv_path.read_bytes()
    assert b"\r\n" not in raw_json_bytes
    assert b"\r\n" not in raw_csv_bytes
    assert raw_json_bytes.endswith(b"\n")
    assert raw_csv_bytes.endswith(b"\n")

    report = json.loads(raw_json_bytes.decode("utf-8"))

    # 1) Khớp trực tiếp với evaluation_report() của ivn.knowledge.evaluation.
    tol_obj = PlanTolerance(0.5, 3.0, 0.0, 0.0, approved_by=REVIEWER)
    expected_eval = evaluation_report(kb.records(), tol_obj, expert_pairs=pairs_obj)
    for key, val in expected_eval.items():
        assert report[key] == val

    # 2) Khớp tính tay từng chỉ số.
    assert report["n_proposals"] == 6
    assert report["n_reviewed"] == 5
    assert report["kb_records_verified"] == expected_n_events == 11
    assert report["last_hash"] == expected_last_hash
    assert report["tolerance_approved_by"] == REVIEWER

    assert report["agreement"]["top1"] == {"k": 1, "n": 5, "count": 1, "rate": pytest.approx(1 / 5)}
    assert report["agreement"]["top3"] == {"k": 3, "n": 5, "count": 2, "rate": pytest.approx(2 / 5)}
    assert report["constraint_violation"] == {"n": 15, "count": 1, "rate": pytest.approx(1 / 15)}

    assert report["acceptance"]["accepted"] == {"n": 5, "count": 2, "rate": pytest.approx(2 / 5)}
    assert report["acceptance"]["edited"] == {"n": 5, "count": 2, "rate": pytest.approx(2 / 5)}
    assert report["acceptance"]["rejected_all"] == {"n": 5, "count": 1, "rate": pytest.approx(1 / 5)}
    assert report["acceptance"]["override_of_rejected"] == {"n": 5, "count": 1, "rate": pytest.approx(1 / 5)}

    # Deltas ở 4 ca có deltas (c1, c2, c3, c5):
    # platform_shift_mm = [0.0, 0.3, 2.0, 0.0] -> median=0.15, p90=1.49
    # apex_shift_mm: c1=0, c2=0.3, c3=dist((0,0,-10), (2,0,-12))=sqrt(8), c5=0
    expected_apex_c3 = float(np.hypot(2.0, 2.0))
    assert report["correction"]["platform_shift_mm"]["n"] == 4
    assert report["correction"]["platform_shift_mm"]["median"] == pytest.approx(0.15)
    assert report["correction"]["platform_shift_mm"]["p90"] == pytest.approx(float(np.percentile([0.0, 0.3, 2.0, 0.0], 90)))
    assert report["correction"]["apex_shift_mm"]["median"] == pytest.approx(0.15)
    assert report["correction"]["apex_shift_mm"]["p90"] == pytest.approx(
        float(np.percentile([0.0, 0.3, expected_apex_c3, 0.0], 90))
    )
    assert report["correction"]["diameter_mm"]["median"] == pytest.approx(0.0)
    assert report["correction"]["diameter_mm"]["p90"] == pytest.approx(float(np.percentile([0.0, 0.0, 0.5, 0.0], 90)))
    assert report["correction"]["length_mm"]["median"] == pytest.approx(0.0)
    assert report["correction"]["length_mm"]["p90"] == pytest.approx(float(np.percentile([0.0, 0.0, 2.0, 0.0], 90)))

    # Thời gian: 3 cặp đủ (10,40), (20,40), (30,60) -> ratios [0.25, 0.5, 0.5]
    assert report["planning_time"] == {
        "n": 3,
        "median_engine_min": pytest.approx(20.0),
        "median_baseline_min": pytest.approx(40.0),
        "median_ratio": pytest.approx(0.5),
    }
    assert report["inter_expert_reference"] == {
        "n": 2,
        "count": 1,
        "rate": pytest.approx(0.5),
        "role": "reference_not_ceiling",
    }

    # 3) Kiểm tra corrections.csv đủ 18 cột, đúng 6 dòng, None -> "—", 0 rò rỉ PHI / reasons.text.
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert tuple(reader.fieldnames or ()) == ekb_report.CSV_COLUMNS
        rows = list(reader)

    assert len(rows) == 6
    by_case = {row["case_ref"]: row for row in rows}

    # Ca 1: accepted, không lý do -> "—"
    r1 = by_case["SYN-001"]
    assert r1["record_id"] == ids["c1"]
    assert r1["site_fdi"] == "46"
    assert r1["verdict"] == "accepted"
    assert r1["base_candidate_id"] == "C"
    assert r1["override_of_rejected"] == "false"
    assert r1["platform_shift_mm"] == "0.0"
    assert r1["graft_volume_mm3"] == "0.0"
    assert r1["reason_codes"] == "—"
    assert r1["planning_minutes"] == "10.0"
    assert r1["baseline_minutes"] == "40.0"

    # Ca 2: edited, graft_volume_mm3=None -> "—", reason_codes dedup "soft_tissue"
    r2 = by_case["SYN-002"]
    assert r2["verdict"] == "edited"
    assert r2["base_candidate_id"] == "A"
    assert r2["platform_shift_mm"] == "0.3"
    assert r2["apex_shift_mm"] == "0.3"
    assert r2["graft_volume_mm3"] == "—"
    assert r2["reason_codes"] == "soft_tissue"

    # Ca 3: edited nhiều trường, nhiều mã lý do nối bằng ';', thời gian None -> "—"
    r3 = by_case["SYN-003"]
    assert r3["site_fdi"] == "36"
    assert r3["platform_shift_mm"] == "2.0"
    assert float(r3["apex_shift_mm"]) == pytest.approx(expected_apex_c3, abs=1e-5)
    assert r3["diameter_mm"] == "0.5"
    assert r3["length_mm"] == "2.0"
    assert r3["graft_volume_mm3"] == "50.0"
    assert r3["implant_kind_changed"] == "false"
    assert r3["graft_type_changed"] == "false"
    assert r3["catalog_ref_changed"] == "true"
    assert r3["reason_codes"] == "bone_volume;implant_stock;prosthetic_axis"
    assert r3["planning_minutes"] == "—"
    assert r3["baseline_minutes"] == "—"

    # Ca 4: rejected_all -> base_candidate_id và toàn bộ delta là "—"
    r4 = by_case["SYN-004"]
    assert r4["verdict"] == "rejected_all"
    assert r4["base_candidate_id"] == "—"
    assert r4["override_of_rejected"] == "false"
    for col in (
        "platform_shift_mm",
        "apex_shift_mm",
        "axis_angle_deg",
        "diameter_mm",
        "length_mm",
        "graft_volume_mm3",
        "implant_kind_changed",
        "graft_type_changed",
        "catalog_ref_changed",
    ):
        assert r4[col] == "—"
    assert r4["reason_codes"] == "anatomy_clearance"
    assert r4["planning_minutes"] == "15.0"
    assert r4["baseline_minutes"] == "—"

    # Ca 5: override_of_rejected=True
    r5 = by_case["SYN-005"]
    assert r5["verdict"] == "accepted"
    assert r5["base_candidate_id"] == "D"
    assert r5["override_of_rejected"] == "true"
    assert r5["reason_codes"] == "measurement_error"
    assert r5["planning_minutes"] == "30.0"
    assert r5["baseline_minutes"] == "60.0"

    # Ca 6: chưa review -> toàn bộ cột review và delta đều "—"
    r6 = by_case["SYN-006"]
    assert r6["record_id"] == ids["c6"]
    assert r6["site_fdi"] == "47"
    for col in ekb_report.CSV_COLUMNS[3:]:
        assert r6[col] == "—"

    # 4) Không rò rỉ ghi chú tự do (reasons.text) hay tên người duyệt vào CSV/report/stdout.
    csv_text = raw_csv_bytes.decode("utf-8")
    json_text = raw_json_bytes.decode("utf-8")
    assert "PHI_SENTINEL" not in csv_text
    assert "PHI_SENTINEL" not in json_text
    assert "PHI_SENTINEL" not in captured.out
    assert "FREE_TEXT_SENTINEL_MUST_NOT_LEAK_TO_REPORT" not in csv_text
    assert "FREE_TEXT_SENTINEL_MUST_NOT_LEAK_TO_REPORT" not in json_text
    assert "FREE_TEXT_SENTINEL_MUST_NOT_LEAK_TO_REPORT" not in captured.out
    assert "NGUYEN_VAN_A" not in csv_text
    assert "0912345678" not in csv_text
    assert REVIEWER not in csv_text

    # 5) Kiểm tra bảng tóm tắt tiếng Việt in ra stdout.
    out = captured.out
    assert "Top-1 agreement" in out and "20.0% (1/5)" in out
    assert "Top-3 agreement" in out and "40.0% (2/5)" in out
    assert "Tỷ lệ vi phạm ràng buộc" in out and "6.7% (1/15)" in out
    assert "50.0% (1/2)" in out
    assert "mốc tham chiếu, không phải trần" in out
    assert "50.0% (chênh trung vị: +20.0 phút)" in out


def test_empty_kb_exits_zero_and_prints_emdash_never_zero(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    empty_kb = tmp_path / "empty.jsonl"
    empty_kb.write_bytes(b"")
    tol_path = _write_tolerance(tmp_path / "tolerance.json")
    out_dir = tmp_path / "empty_out"

    rc = ekb_report.main([
        "--kb", str(empty_kb),
        "--tolerance", str(tol_path),
        "--out", str(out_dir),
    ])
    captured = capsys.readouterr()
    assert rc == 0
    assert captured.err == ""

    stdout = captured.out
    assert "—" in stdout
    assert "mốc tham chiếu, không phải trần" in stdout
    # Giá trị None tuyệt đối không được hiển thị thành 0% hay 0.0 mm / 0.0° / 0.0 phút.
    for forbidden in ("0%", "0.0%", "0.0 mm", "0.00 mm", "0.0°", "0.00°", "0.0 phút", "None"):
        assert forbidden not in stdout, f"Không được in {forbidden!r} trên kho rỗng:\n{stdout}"

    report = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    assert report["n_proposals"] == 0
    assert report["n_reviewed"] == 0
    assert report["kb_records_verified"] == 0
    assert report["last_hash"] is None
    assert report["agreement"]["top1"]["rate"] is None
    assert report["agreement"]["top3"]["rate"] is None
    assert report["constraint_violation"]["rate"] is None
    assert report["acceptance"]["accepted"]["rate"] is None
    assert report["correction"]["platform_shift_mm"]["median"] is None
    assert report["correction"]["platform_shift_mm"]["p90"] is None
    assert report["planning_time"]["median_ratio"] is None
    assert "inter_expert_reference" not in report

    with (out_dir / "corrections.csv").open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    assert len(rows) == 1
    assert tuple(rows[0]) == ekb_report.CSV_COLUMNS


def test_empty_kb_with_empty_expert_pairs_prints_emdash(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    empty_kb = tmp_path / "empty.jsonl"
    empty_kb.write_bytes(b"")
    tol_path = _write_tolerance(tmp_path / "tolerance.json")
    pairs_path = _write_json(tmp_path / "empty_pairs.json", [])

    rc = ekb_report.main([
        "--kb", str(empty_kb),
        "--tolerance", str(tol_path),
        "--expert-pairs", str(pairs_path),
    ])
    captured = capsys.readouterr()
    assert rc == 0
    assert "—" in captured.out
    assert "0%" not in captured.out
    assert "0.0%" not in captured.out
    assert "0.0 mm" not in captured.out
    assert "mốc tham chiếu, không phải trần" in captured.out


def test_without_out_prints_summary_and_writes_no_files(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    kb_path = tmp_path / "ekb.jsonl"
    _build_synthetic_kb(kb_path)
    tol_path = _write_tolerance(tmp_path / "tolerance.json")
    before_entries = set(p.name for p in tmp_path.iterdir())

    rc = ekb_report.main(["--kb", str(kb_path), "--tolerance", str(tol_path)])
    captured = capsys.readouterr()
    assert rc == 0
    assert captured.err == ""
    assert "BÁO CÁO ĐÁNH GIÁ DECISION ENGINE" in captured.out
    assert set(p.name for p in tmp_path.iterdir()) == before_entries


@pytest.mark.parametrize(
    "corrupt_mode",
    [
        "missing_file",
        "is_directory",
        "edited_line",
        "deleted_first_line",
        "truncated_line",
        "broken_json",
        "non_utf8",
        "blank_line",
    ],
)
def test_tampered_or_missing_kb_fails_closed_with_no_output(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    corrupt_mode: str,
) -> None:
    tol_path = _write_tolerance(tmp_path / "tolerance.json")
    out_dir = tmp_path / "should_not_exist"

    if corrupt_mode == "missing_file":
        kb_path = tmp_path / "nonexistent_parent" / "missing.jsonl"
    elif corrupt_mode == "is_directory":
        kb_path = tmp_path / "kb_dir"
        kb_path.mkdir()
    else:
        kb_path = tmp_path / "ekb.jsonl"
        _build_synthetic_kb(kb_path)
        lines = kb_path.read_text(encoding="utf-8").splitlines()
        if corrupt_mode == "edited_line":
            ev0 = json.loads(lines[0])
            ev0["data"]["site_fdi"] = 11
            lines[0] = json.dumps(ev0, ensure_ascii=False, sort_keys=True)
            kb_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        elif corrupt_mode == "deleted_first_line":
            kb_path.write_text("\n".join(lines[1:]) + "\n", encoding="utf-8")
        elif corrupt_mode == "truncated_line":
            kb_path.write_text("\n".join(lines[:-1]) + "\n" + lines[-1][:25], encoding="utf-8")
        elif corrupt_mode == "broken_json":
            kb_path.write_text("\n".join(lines) + "\n{broken\n", encoding="utf-8")
        elif corrupt_mode == "non_utf8":
            kb_path.write_bytes(b"\xff\xfe\x80\x00\n")
        elif corrupt_mode == "blank_line":
            kb_path.write_text("\n", encoding="utf-8")

    rc = ekb_report.main([
        "--kb", str(kb_path),
        "--tolerance", str(tol_path),
        "--out", str(out_dir),
    ])
    captured = capsys.readouterr()
    assert rc != 0
    assert captured.out == ""
    assert captured.err.strip() != ""
    assert not out_dir.exists()
    if corrupt_mode == "missing_file":
        assert not kb_path.parent.exists()


@pytest.mark.parametrize(
    "bad_tol_kind",
    [
        "missing_file",
        "is_directory",
        "non_utf8",
        "broken_json",
        "not_object",
        "missing_position",
        "missing_approved_by",
        "bool_value",
        "negative_value",
        "string_value",
        "nan_value",
        "inf_value",
        "ai_approved_by",
        "unknown_approved_by",
        "blank_approved_by",
        "null_approved_by",
        "duplicate_key",
    ],
)
def test_invalid_tolerance_fails_closed_with_no_output(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    bad_tol_kind: str,
) -> None:
    kb_path = tmp_path / "ekb.jsonl"
    _build_synthetic_kb(kb_path)
    out_dir = tmp_path / "should_not_exist"
    tol_path = tmp_path / "bad_tol.json"

    if bad_tol_kind == "missing_file":
        tol_path = tmp_path / "does_not_exist.json"
    elif bad_tol_kind == "is_directory":
        tol_path.mkdir()
    elif bad_tol_kind == "non_utf8":
        tol_path.write_bytes(b"\xff\xfe{}")
    elif bad_tol_kind == "broken_json":
        tol_path.write_text("{not json", encoding="utf-8")
    elif bad_tol_kind == "not_object":
        _write_json(tol_path, [0.5, 3.0, 0.0, 0.0, REVIEWER])
    elif bad_tol_kind == "missing_position":
        _write_json(tol_path, {"angle_deg": 3.0, "diameter_mm": 0.0, "length_mm": 0.0, "approved_by": REVIEWER})
    elif bad_tol_kind == "missing_approved_by":
        _write_json(tol_path, {"position_mm": 0.5, "angle_deg": 3.0, "diameter_mm": 0.0, "length_mm": 0.0})
    elif bad_tol_kind == "bool_value":
        _write_tolerance(tol_path, position_mm=True)
    elif bad_tol_kind == "negative_value":
        _write_tolerance(tol_path, angle_deg=-1.0)
    elif bad_tol_kind == "string_value":
        _write_tolerance(tol_path, diameter_mm="0.5")
    elif bad_tol_kind == "nan_value":
        tol_path.write_text(
            '{"position_mm": NaN, "angle_deg": 3.0, "diameter_mm": 0.0, "length_mm": 0.0, "approved_by": "SYNTHETIC-REVIEWER-1"}\n',
            encoding="utf-8",
        )
    elif bad_tol_kind == "inf_value":
        tol_path.write_text(
            '{"position_mm": Infinity, "angle_deg": 3.0, "diameter_mm": 0.0, "length_mm": 0.0, "approved_by": "SYNTHETIC-REVIEWER-1"}\n',
            encoding="utf-8",
        )
    elif bad_tol_kind == "ai_approved_by":
        _write_tolerance(tol_path, approved_by="agent-neon")
    elif bad_tol_kind == "unknown_approved_by":
        _write_tolerance(tol_path, approved_by="unregistered-clinician")
    elif bad_tol_kind == "blank_approved_by":
        _write_tolerance(tol_path, approved_by="   ")
    elif bad_tol_kind == "null_approved_by":
        _write_tolerance(tol_path, approved_by=None)
    elif bad_tol_kind == "duplicate_key":
        tol_path.write_text(
            '{"position_mm": 0.5, "angle_deg": 3.0, "diameter_mm": 0.0, "length_mm": 0.0, '
            '"approved_by": "claude", "approved_by": "SYNTHETIC-REVIEWER-1"}\n',
            encoding="utf-8",
        )

    rc = ekb_report.main([
        "--kb", str(kb_path),
        "--tolerance", str(tol_path),
        "--out", str(out_dir),
    ])
    captured = capsys.readouterr()
    assert rc != 0
    assert captured.out == ""
    assert captured.err.strip() != ""
    assert not out_dir.exists()


@pytest.mark.parametrize("bad_pairs_kind", ["missing", "not_list", "wrong_tuple_len", "bad_plan"])
def test_invalid_expert_pairs_fails_closed_with_no_output(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    bad_pairs_kind: str,
) -> None:
    kb_path = tmp_path / "ekb.jsonl"
    _build_synthetic_kb(kb_path)
    tol_path = _write_tolerance(tmp_path / "tolerance.json")
    out_dir = tmp_path / "should_not_exist"
    pairs_path = tmp_path / "bad_pairs.json"

    if bad_pairs_kind == "missing":
        pairs_path = tmp_path / "missing_pairs.json"
    elif bad_pairs_kind == "not_list":
        _write_json(pairs_path, {"pairs": []})
    elif bad_pairs_kind == "wrong_tuple_len":
        _write_json(pairs_path, [[_plan().to_dict()]])
    elif bad_pairs_kind == "bad_plan":
        bad_dict = _plan().to_dict()
        bad_dict["diameter_mm"] = -4.0
        _write_json(pairs_path, [[_plan().to_dict(), bad_dict]])

    rc = ekb_report.main([
        "--kb", str(kb_path),
        "--tolerance", str(tol_path),
        "--expert-pairs", str(pairs_path),
        "--out", str(out_dir),
    ])
    captured = capsys.readouterr()
    assert rc != 0
    assert captured.out == ""
    assert captured.err.strip() != ""
    assert not out_dir.exists()


def test_out_path_is_existing_file_fails_closed(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    kb_path = tmp_path / "ekb.jsonl"
    _build_synthetic_kb(kb_path)
    tol_path = _write_tolerance(tmp_path / "tolerance.json")
    existing_file = tmp_path / "not_a_dir.txt"
    existing_file.write_text("keep-me\n", encoding="utf-8")

    rc = ekb_report.main([
        "--kb", str(kb_path),
        "--tolerance", str(tol_path),
        "--out", str(existing_file),
    ])
    captured = capsys.readouterr()
    assert rc != 0
    assert captured.err.strip() != ""
    assert existing_file.read_text(encoding="utf-8") == "keep-me\n"


def test_cli_subprocess_success_and_missing_required_flags(tmp_path: Path) -> None:
    kb_path = tmp_path / "ekb.jsonl"
    _build_synthetic_kb(kb_path)
    tol_path = _write_tolerance(tmp_path / "tolerance.json")
    pairs_path, _ = _write_expert_pairs(tmp_path / "expert_pairs.json")
    out_dir = tmp_path / "cli_out"

    # Chạy subprocess KHÔNG cài PYTHONPATH để xác nhận script tự tìm ivn từ repo root.
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONUTF8"] = "1"

    ok = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--kb",
            str(kb_path),
            "--tolerance",
            str(tol_path),
            "--expert-pairs",
            str(pairs_path),
            "--out",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        check=False,
    )
    assert ok.returncode == 0, ok.stderr
    assert "BÁO CÁO ĐÁNH GIÁ DECISION ENGINE" in ok.stdout
    assert "mốc tham chiếu, không phải trần" in ok.stdout
    assert (out_dir / "report.json").is_file()
    assert (out_dir / "corrections.csv").is_file()

    # Thiếu --tolerance -> thoát mã khác 0.
    missing_tol = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--kb", str(kb_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        check=False,
    )
    assert missing_tol.returncode != 0
    assert "--tolerance" in missing_tol.stderr

    # Thiếu --kb -> thoát mã khác 0.
    missing_kb = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--tolerance", str(tol_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        check=False,
    )
    assert missing_kb.returncode != 0
    assert "--kb" in missing_kb.stderr

    # Kho bị sửa tay qua CLI subprocess -> thoát mã khác 0, không tạo thư mục output.
    tampered_kb = tmp_path / "tampered.jsonl"
    raw_lines = kb_path.read_text(encoding="utf-8").splitlines()
    tampered_kb.write_text("\n".join(raw_lines[1:]) + "\n", encoding="utf-8")
    bad_out = tmp_path / "tampered_out"
    tampered = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--kb",
            str(tampered_kb),
            "--tolerance",
            str(tol_path),
            "--out",
            str(bad_out),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        check=False,
    )
    assert tampered.returncode != 0
    assert tampered.stderr.strip() != ""
    assert not bad_out.exists()
