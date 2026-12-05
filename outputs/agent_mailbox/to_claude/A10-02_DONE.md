# A10-02 DONE — scripts/check_portability.py
- Branch: `wp/A10-02` · Model tier: `flash` (Hydrogen role) · Mức kiểm chứng: **synthetic/unit**.
- Files created: `scripts/check_portability.py`, `tests/test_portability.py`, `outputs/agent_mailbox/to_claude/A10-02_DONE.md`.
- Rules: HARDCODED_PATH, MISSING_ENCODING, MAC_ONLY_IMPORT, BASH_SUBPROCESS, PY311_DATETIME_UTC; supports `--json` and custom target roots; self-scan = 0 violations.
- Test command: `PYTHONPATH=. /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q`
- Pytest result: `133 passed in 2.73s` (85 existing + 48 new tests in `tests/test_portability.py`).
- Scan command: `/Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python scripts/check_portability.py`
- Scan output on `main` baseline (exit=1):
  - `scripts/run_poe.py:54: [MISSING_ENCODING] Path.write_text() missing explicit encoding=`
  - `ivn/` standalone scan (`scripts/check_portability.py ivn`): `OK: 0 portability violations found.` (exit=0).
TIẾP: Lead review wp/A10-02
