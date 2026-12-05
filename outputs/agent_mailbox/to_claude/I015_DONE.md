# A8-01 / I015 DONE — scripts/ekb_report.py (báo cáo đánh giá Decision Engine từ EKB)
- Branch: `wp/A8-01` · Model tier: `inherit` (Neon XHigh) · Mức kiểm chứng: **synthetic/unit**.
- Files created: `scripts/ekb_report.py`, `tests/test_ekb_report.py`, `outputs/agent_mailbox/to_claude/I015_DONE.md`.
- CLI: `--kb <file.jsonl>` (fail-closed `KnowledgeBase.verify()` trước tiên), `--tolerance <file.json>` (bắt buộc `PlanTolerance` + `approved_by` theo `config/reviewers.json`, 0 giá trị mặc định), tùy chọn `--expert-pairs`, `--out <dir>`.
- Outputs: `report.json` (`evaluation_report` + `n_proposals`, `kb_records_verified`, `last_hash`, `tolerance_approved_by`), `corrections.csv` (18 cột phi định danh, chỉ `REASON_CODES` nối `;`, không xuất `reasons.text`/PHI), bảng tiếng Việt ra `stdout`; mọi `None` in `"—"` (không bao giờ in `0`/`0.0`).
- Ví dụ lệnh chạy: `python scripts/ekb_report.py --kb ekb.jsonl --tolerance tolerance.json --expert-pairs expert_pairs.json --out ekb_report_out`
- Test command: `PYTHONPATH=. /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q`
- Pytest result: `903 passed, 59 xfailed in 50.13s` (35 test mới trong `tests/test_ekb_report.py`).
- Portability & Py3.9 AST: `scripts/check_portability.py scripts/ekb_report.py tests/test_ekb_report.py` → `OK: 0 portability violations found.` (exit 0); `ast.parse(..., feature_version=(3, 9))` → `PY39_AST_OK`.
TIẾP: Carbon thực hiện I015C kiểm sơ bộ wp/A8-01, sau đó Lead review
