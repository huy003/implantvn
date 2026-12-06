# A10-09 DONE — Shared `/Length`-aware PDF stream extraction in E2E & report_pdf
- Branch: `wp/A10-09` · Model tier: `Hydrogen / flash` · Verification: `synthetic/unit + real Py3.9 on Mac`
- Files: `tests/test_report_pdf.py`, `tests/e2e/test_e2e_r46_r16.py`, `outputs/agent_mailbox/to_claude/A10-09_DONE.md`.
- `tests/test_report_pdf.py`: extracted shared `parse_pdf_objects` & `/Length`-aware `extract_pdf_stream` (direct `/Length N`, indirect `/Length n g R`, `\r\n` & `\n` after `stream`, `FlateDecode` without `stream...endstream` regex truncation).
- `tests/e2e/test_e2e_r46_r16.py`: ensured `REPO_ROOT` on `sys.path` and replaced `stream\r?\n(.*?)\r?\nendstream` regex in `_extract_pdf_text_lines_from_bytes` with shared `parse_pdf_objects` & `extract_pdf_stream`.
- Regression test `test_extract_pdf_stream_preserves_trailing_0x0d_with_direct_and_indirect_length`: verifies `zlib.compress(payload)` ending with `0x0d` fails old regex with `zlib.error` and decompresses cleanly via `extract_pdf_stream` (direct & indirect `/Length`).
- Targeted: `PYTHONPATH=. .../python -m pytest -v tests/test_report_pdf.py tests/e2e/test_e2e_r46_r16.py` -> `13 passed in 37.57s`; direct `pytest --collect-only tests/e2e/test_e2e_r46_r16.py` -> `3 tests collected`.
- Full main venv (Py 3.14.6): `PYTHONPATH=. .../python -m pytest -q` -> `1236 passed, 58 xfailed in 320.85s (0:05:20)` (0 failed, 0 error).
- Py3.9 (`python=3.9.6, numpy=1.26.4, pydicom=2.4.4`): `PYTHONPATH=. .../python scripts/test_py39.py` -> `1301 passed, 58 xfailed, 14 warnings in 843.43s (0:14:03)` (0 failed, 0 error).
- AST & portability: `ast.parse(..., feature_version=(3, 9))` OK + `scripts/check_portability.py`: `OK: 0 portability violations found.`
TIẾP: Claude review & merge wp/A10-09.
