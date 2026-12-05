# A8-02_DONE — Per-case secret salt & KnowledgeBase case-directory linking

- Files edited: `ivn/case_store.py`, `ivn/knowledge/store.py`, `tests/test_case_kb_link.py` (new), `tests/test_case_store_extra.py` (3 pre-A8-02 unsalted-hash assertions updated), `outputs/agent_mailbox/to_claude/A8-02_DONE.md`.
- Contracts (`tests/contracts/test_wp01c_case_store.py`, `test_de02_knowledge_base.py`, `test_de02b_hardening.py`): untouched, all pass.
- Per-case salt: `create_case` writes 32-byte random hex to `<case_dir>/.case_salt` (`0o600` POSIX, UTF-8 LF), never stored in `raw/manifest.json` or `audit.log`. `register_source` computes `original_name_sha256` (files, dirs, DICOM slices) via HMAC-SHA256 (`compute_original_name_hash`); fails closed (`CaseError`) on missing/symlink/corrupt `.case_salt`.
- Note on `tests/test_case_store_extra.py` (non-contract): updated only 3 pre-A8-02 assertions (lines 160, 194, 238) that asserted unsalted `hashlib.sha256(name)` to use `compute_original_name_hash(d, name)` and assert `!=` unsalted SHA-256.
- KB link: `case_knowledge_base_path(case_dir)` & `KnowledgeBase.for_case(case_dir)` validate `IVN-...` ID (<=64 chars), `plan/` subdir, non-symlink & traversal-safe filename inside `plan/` (default `ekb.jsonl`), failing closed (`CaseError` / `KnowledgeError`).
- Test command: `cd /Users/dinhphuhuy/Desktop/implant/implantvn-wt/A8-02 && PYTHONPATH=. /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q`
- Pytest result: `908 passed, 59 xfailed in 47.01s`
- Portability & Py3.9 AST: `scripts/check_portability.py ivn/case_store.py ivn/knowledge/store.py tests/test_case_kb_link.py tests/test_case_store_extra.py` -> `OK: 0 portability violations found.`; `ast.parse(..., feature_version=(3, 9))` OK.
- Model tier: `inherit` (Neon XHigh) | Verification level: `synthetic/unit`.
- TIẾP: Lead review wp/A8-02
