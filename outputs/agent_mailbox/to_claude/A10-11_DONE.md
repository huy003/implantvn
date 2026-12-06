# A10-11 DONE — Single-Command Verification Runner & Windows Runbook (`wp/A10-11`)
- Model tier: `Hydrogen / flash` · Verification level: `synthetic/unit + real Py3.9 on Mac; Windows execution pending`
- Files added (zero existing files modified): `scripts/run_all_checks.py`, `docs/RUNBOOK_WINDOWS.md`, `tests/test_run_all_checks.py`, `outputs/agent_mailbox/to_claude/A10-11_DONE.md`.
- Implemented `scripts/run_all_checks.py`: Python 3.9+ (`pathlib.Path`, UTF-8, `ensure_ascii=False`), collects sanitized OS/Python/git commit + `numpy`/`scipy`/`pydicom`/`matplotlib`/`pytest` versions (`not_installed` if absent), runs `pytest -q tests slicer/ImplantVN/tests` + `check_portability.py ivn scripts slicer`, strips host home paths (`<USER_HOME>`/`<REPO_ROOT>`, zero PHI), prints PASS/FAIL table, writes `check_report.json`.
- Implemented `docs/RUNBOOK_WINDOWS.md`: 8-step Vietnamese Windows x64 guide for Huy (Git/Python/Slicer prerequisites, `git clone`, clean `.venv` via `setup_windows.ps1`/manual, `workstation_check.py`, `run_all_checks.py`, `collect_logs.py` zero-PHI bundle, `inbox/windows_logs/`, troubleshooting table).
- Targeted tests (`PYTHONPATH=. .../python -m pytest -v tests/test_run_all_checks.py`, Py 3.14.6): `9 passed in 1.79s` (incl. mocked Pytest/Portability fail, simulated `PureWindowsPath` `C:\Users\dr_huy\...`, real CLI run on `test_portability.py`, Py 3.9 AST check).
- Real Py3.9 (`scripts/test_py39.py -- -v tests/test_run_all_checks.py`, `python=3.9.6, numpy=1.26.4, scipy=1.13.1, pydicom=2.4.4`): `9 passed in 2.58s` (0 failed, 0 error).
- Portability (`scripts/check_portability.py scripts/run_all_checks.py` and `ivn scripts slicer`): `OK: 0 portability violations found.`
- Full pytest (`PYTHONPATH=. .../python -m pytest -q`, Py 3.14.6): `1367 passed in 690.80s (0:11:30)` (plus earlier `slicer/ImplantVN/tests`: `75 passed in 4.51s`).
- TIẾP: Claude review & merge wp/A10-11.
