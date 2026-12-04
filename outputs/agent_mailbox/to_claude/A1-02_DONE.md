# A1-02_DONE — Safe file ingestion (canonical rename + no raw filename in manifest/audit + DICOM filename check)

- Files edited: `ivn/case_store.py`, `tests/test_case_store_extra.py`, `outputs/agent_mailbox/to_claude/A1-02_DONE.md`
- Contract file `tests/contracts/test_wp01c_case_store.py`: untouched, passes.
- Role / model tier: Hydrogen (`flash` subagent).
- Verification level: `synthetic/unit`.
- Test command: `cd /Users/dinhphuhuy/Desktop/implant/implantvn-wt/A1-02 && PYTHONPATH=. /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q`
- Pytest result: `90 passed in 2.87s`
- Summary: File sources stored as `<kind><ext>` / `<kind>_<n><ext>`; directory slices renamed to `slice_0001<ext>`, ...; `original_name_sha256` & `filename_warnings` recorded without raw filenames in `raw/manifest.json` or `audit.log`.
- TIẾP: Lead review wp/A1-02
