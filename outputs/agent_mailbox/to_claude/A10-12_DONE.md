# A10-12 DONE (0.1.0-demo — Demo V1 Packaging)

- **Files added/modified:** `scripts/run_demo.py` (new), `tests/test_run_demo.py` (new), `docs/DEMO_V1.md` (new), `CHANGELOG.md` (new), `pyproject.toml` (only `version = "0.1.0-demo"`), `.gitignore` (only `demo_out/`), `outputs/agent_mailbox/to_claude/A10-12_DONE.md` (new). Zero edits in `ivn/`, `slicer/`, `tests/e2e/`.
- **Runtime `run_demo.py`:** `30.05 s` (< 120 s; R46 `18.14 s`, R16 `11.91 s`), offline, zero PHI, zero host home paths.
- **Portability:** `scripts/check_portability.py` (target & full repo) → `OK: 0 portability violations found.`
- **Pytest (`tests/test_run_demo.py`):** `5 passed in 14.54s` (Py 3.14.6).
- **Real Python 3.9 (`scripts/test_py39.py -- -v tests/test_run_demo.py`):** Python 3.9.6 + numpy 1.26.4 + scipy 1.13.1 + pydicom 2.4.4 + matplotlib 3.9.4 → `5 passed in 29.01s`.
- **Full pytest (`python -m pytest -q`):** `1363 passed in 820.76s (0:13:40)`.
- **Version & `.gitignore`:** `pyproject.toml` `version = "0.1.0-demo"`, `.gitignore` has `demo_out/` (`git check-ignore` verified), `git status` clean (zero `demo_out/`).
- **Verification level:** `synthetic/unit + real Py3.9 on Mac` (chưa chạy máy trạm Windows/Slicer thật hay ca bệnh nhân thật).
- **Model tier:** `Hydrogen / flash`.
- **TIẾP:** Claude review & merge wp/A10-12.
