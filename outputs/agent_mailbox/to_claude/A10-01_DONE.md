# A10-01 DONE — Windows & QA Scripts (`wp/A10-01`)
- Branch: `wp/A10-01` (merged `main` at `1a56680`) · Role: Hydrogen · Dependencies added: none.
- Verification level: `synthetic/unit` (macOS unit tests + portability/Py3.9 AST checks; not yet run on Windows workstation).
- Fix (A10-01_FIX): Switched `scripts/collect_logs.py` from fail-open `read_bytes()` to strict `TEXT_EXTENSIONS` allowlist (`not_allowlisted` for non-allowlisted/extensionless/`.bin`), removed raw binary copy, and added defense-in-depth DICOM magic check (`b"DICM"` at bytes 128..131 -> `dicom_magic` across `_collect_extra_files`, `--pytest-log`, `--traceback`, `--workstation-report`, and final archive check).
- Tests (`tests/test_collect_logs.py`): Added strict allowlist + `dicom_magic` tests for extensionless `IM0001` / `1.2.840.10008.1.2`, `RAWDATA`, `dump.bin`, `disguised.txt`, DICOM-headered `--pytest-log`/`--traceback`/`--workstation-report`, and `--dry-run` skip reporting.
- Portability check: `cd /Users/dinhphuhuy/Desktop/implant/implantvn-wt/A10-01 && /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python scripts/check_portability.py scripts/collect_logs.py scripts/make_snapshot.py` -> `OK: 0 portability violations found.`
- Test command: `cd /Users/dinhphuhuy/Desktop/implant/implantvn-wt/A10-01 && PYTHONPATH=. /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q`
- Pytest output (last line): `616 passed, 55 xfailed, 7 warnings in 11.26s`
- TIẾP: Lead review A10-01
