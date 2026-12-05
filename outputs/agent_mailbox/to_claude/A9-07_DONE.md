# A9-07 DONE — ivn/explain.py (LLM explanation gated by report_guard)
- Branch: `wp/A9-07` · Model tier: `inherit` (Neon XHigh) · Mức kiểm chứng: **synthetic/mock-unit** (0 gọi mạng).
- Files created: `ivn/explain.py`, `tests/test_explain.py`, `outputs/agent_mailbox/to_claude/A9-07_DONE.md`.
- Public API: `ExplainError`, `ExplanationResult`, `render_template_explanation`, `build_explanation_prompt`, `explain_case`.
- Safety gates: `validate_case` (schema + PHI/HU/`null!=0`) + patient `review_status=="approved"` gate TRƯỚC KHI gọi `llm_fn`; chặn HU/D1–D4 (`bone_quality.reject_quantitative_density`); lọc số qua `report_guard.check_text` + `report_guard.guard` + chống false-pass (`%`, FDI sai, đơn vị ngoài schema, `null->0`, dấu âm bịa); hậu điều kiện `check_text(result.text, case_data) == []`.
- Template fallback: tiếng Việt tất định cho `clinician`/`patient`, `None` → `"không đo được"`, không HU/D1–D4, không ngưỡng lâm sàng mặc định, không "phương án tốt nhất duy nhất", luôn có cảnh báo hỗ trợ quyết định nội bộ.
- Test command: `PYTHONPATH=. /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q`
- Pytest result: `652 passed, 55 xfailed, 7 warnings in 8.20s` (610 cũ + 42 test mới trong `tests/test_explain.py`).
- Portability & Py3.9 AST: `scripts/check_portability.py ivn/explain.py` → `OK: 0 portability violations found.` (exit 0); `ast.parse(..., feature_version=(3, 9))` OK cho cả 2 file.
TIẾP: Lead review wp/A9-07
