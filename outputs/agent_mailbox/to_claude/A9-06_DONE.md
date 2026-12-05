# A9-06 DONE — ivn/report_pdf.py (F14 PDF báo cáo tiếng Việt)
- Branch: `wp/A9-06` (worktree `../implantvn-wt/A9-06`, chưa merge `main`).
- Model tier: `flash` (Hydrogen role). Mức kiểm chứng: `synthetic/unit`.
- Files created: `ivn/report_pdf.py`, `tests/test_report_pdf.py`, `outputs/agent_mailbox/to_claude/A9-06_DONE.md`.
- PDF engine: dùng `matplotlib` (đã có trong `requirements.txt`, `Agg` + `PdfPages` + `pdf.fonttype = 42` + `DejaVuSans.ttf` đi kèm matplotlib — 0 dependency mới, không hardcode đường dẫn Mac/Windows).
- Fail closed: validate qua `ivn.schema_validate`, chặn `require_approved=True` khi chưa duyệt, mọi `None` -> `"không đo được"`, narrative đi qua `ivn.report_guard.guard` + chặn HU/D1–D4, ghi file nguyên tử (`os.replace`).
- Portability & AST: `scripts/check_portability.py ivn/report_pdf.py` exit 0 (`OK: 0 portability violations found.`); Python 3.9 AST (`ast.parse(..., feature_version=(3, 9))`) pass.
- Test command: `cd /Users/dinhphuhuy/Desktop/implant/implantvn-wt/A9-06 && PYTHONPATH=. /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q`
- Pytest result: `617 passed, 55 xfailed, 7 warnings in 14.07s`
TIẾP: Lead review wp/A9-06
