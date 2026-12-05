# A7-04 DONE — ivn/options.py (DecisionResult -> OptionPresentationBundle via ivn.review)
- Branch: `wp/A7-04` · Model tier: `inherit` (Neon XHigh) · Mức kiểm chứng: **synthetic/unit**.
- Files created: `ivn/options.py`, `tests/test_options.py`, `outputs/agent_mailbox/to_claude/A7-04_DONE.md`.
- Public API: `OptionsError`, `PresentedOption`, `OptionPresentationBundle`, `build_option_presentation`, `export_approved_options_for_cost`, `NO_BEST_DISCLAIMER`.
- Invariants: không trọng số, không điểm tổng hợp, không khóa/nhãn `"best"`/`"recommended"`/`"top_pick"`; bảo toàn nguyên `ordering_rule`, `fronts`, `pareto`, `dominated_by`, `rejected`, `presented`; giữ nguyên `None` (không bao giờ thành `0.0`); JSON-safe (`allow_nan=False`).
- Review gate: `mode="patient"` và `export_approved_options_for_cost` fail closed (`OptionsError`) nếu `review_graph.can_render(artifact_id)` là `False` (`draft_ai`/`edited_by_clinician`/`under_review`/`rejected`/`superseded`/upstream `new_version`) hoặc người duyệt là AI/agent; tương thích trực tiếp `ivn.cost.price_option` & `ivn.cost.present_options` (quy đổi `mm³ -> cm³` bằng `Decimal`).
- Test command: `cd /Users/dinhphuhuy/Desktop/implant/implantvn-wt/A7-04 && PYTHONPATH=. /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q`
- Pytest result: `887 passed, 59 xfailed in 43.87s` (868 cũ + 19 test mới trong `tests/test_options.py`).
- Portability & Py3.9: `scripts/check_portability.py ivn/options.py` -> `OK: 0 portability violations found.` (exit 0); `ast.parse(..., feature_version=(3, 9))` + kiểm cú pháp runtime Py3.9 PASS cho cả 2 file.
TIẾP: Lead review wp/A7-04
