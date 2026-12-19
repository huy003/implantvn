# Independent audit — HOTFIX-LIVE-GUI-RUN2-FIX

**Audited revision:** `903d55017e50ca6d3f972279198ab41c34f34338`  
**Baseline:** `59e2f005`  
**VERDICT: PASS at R2 — 0 P0, 0 P1**

## Scope and static checks

- `HEAD` matches the requested SHA `903d5501`.
- Baseline diff contains exactly the nine expected files: `scripts/doctor_qa_e2e.py`, the six named UI panels, and the two hotfix test files. No other paths are changed.
- No diff in `tests/contracts/*`, `ivn/phi_f06_guard.py`, or `tests/test_v2_222_doctor_qa_e2e.py`.
- Python 3.9 AST parse: PASS for all 9 changed Python files. Bare `except:` count: 0. `git diff --check`: PASS.
- PythonQt property/method review of the changed UI logic: PASS. New status reads handle both values and zero-argument getters; scroll and widget methods are checked as callable; no new direct property/method ambiguity found in the changed hunks.
- Safety review: no weakening found. Protected PHI/F06 guard and contract files are untouched. The new registration check requires a completed `ESTIMATED` proposal and an applied transform before `_drag_pose`; export/approval code is unchanged.

## Checks run

- Focused pytest selection, with the unmatched `test_s2_6*.py` pattern omitted so pytest could collect existing files: **1 failed, 60 passed, 3 skipped** in 44.91 s.
- The failing test is `tests/test_v2_222_doctor_qa_e2e.py::test_phi_f06_auditor_benign_no_false_positives_and_no_qt_import` (line 226): it asserts that no `ImplantVNLib.ui` module is in `sys.modules`. It passes alone (**1 passed**) but fails after the preceding hotfix UI tests import those modules. This is the sole P1 finding and blocks a passing prescribed selection.
- The exact requested pytest command could not collect because this checkout has no `tests/test_s2_6*.py` match; pytest exits 4 with “file or directory not found”. The remaining existing requested patterns were run in the focused selection above.
- `scripts/check_portability.py`: PASS, 0 violations.
- `scripts/check_windows_readiness.py --strict`: PASS, 348 files, 0 findings.

## Finding

**P1 — test suite order contamination.** The prescribed combined run fails because earlier tests import `ImplantVNLib.ui`, invalidating the later test’s clean-import assertion. The assertion passes when run in isolation, so this is an aggregate test-isolation failure rather than evidence of a PHI/F06 guard regression. Fix the test setup/cleanup or run the clean-import assertion in an isolated interpreter, then rerun the full requested selection (including when the missing `s2_6` test file is available).

## Verification level

Source/static audit and host-Python tests only. No real PythonSlicer session or `real_lower`/`real_upper` GUI run was performed in this audit. No clinical acceptance is claimed.

## R2 delta re-audit — `903d5501..6e690f62`

**R2 VERDICT: PASS — 0 P0, 0 P1.** Audited exact `HEAD` `6e690f62aa21a7b59cf932ac4753843623ee82ae`.

- Delta is limited to `tests/test_hotfix_live_gui_doctor_qa.py`, `tests/test_hotfix_live_gui_run2.py`, and `tests/test_v2_222_doctor_qa_e2e.py`. No production files, `tests/contracts/*`, or `ivn/phi_f06_guard.py` changed.
- No assertion weakening found. The clean-import assertions in `test_phi_f06_auditor_benign_no_false_positives_and_no_qt_import` are checked in a fresh subprocess both before and after importing the auditor; the parent test asserts subprocess success. The two hotfix modules restore newly imported UI/Slicer modules at module teardown.
- Focused requested pytest command: **61 passed, 3 skipped, 0 failed** in 50.48 s (no `-n auto`).
- `scripts/check_portability.py`: **0 violations**. `scripts/check_windows_readiness.py --strict`: **348 files, 0 findings**.
- R2 verifies the source/test delta and host-Python checks only; it does not add a PythonSlicer or real-case run. No clinical acceptance is claimed.
