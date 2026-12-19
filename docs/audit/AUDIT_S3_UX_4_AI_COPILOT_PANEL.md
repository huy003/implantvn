# Independent Audit — S3-UX-4 AI Clinical Copilot Panel

**Current R2 VERDICT: PASS (0 P0 & 0 P1).**

- **Target:** `994f5d44b09f5d506a9cab166b7f5ea2b1de86ed`
- **Parent:** `d808d2dc5d03b1d44df2075f6fa48f7b321ed695`
- **Compared with:** `fc394179`
- **Scope:** `slicer/ImplantVN/ImplantVNLib/ui/copilot_panel.py` (modified) and `tests/test_s3_ux_4_copilot_panel.py` (added). No other paths changed; `tests/contracts/*` has zero diff. The checkout was clean before writing this report.

## Findings

### P1 — Missing or invalid engine status can become PASS

At `copilot_panel.py:1721-1723`, `passed=True` promotes an item to `PASS` when `saw_status` is false. That is the initial state when `status` is absent or unrecognized, so incomplete/invalid evidence is treated as a pass. A direct probe reproduced both cases:

- `{"mesh_qc": {"passed": true}}` → `mesh_qc.status == PASS`
- `{"mesh_qc": {"status": "INVALID_STATUS", "passed": true}}` → `mesh_qc.status == PASS`

An explicit `{"status": "UNKNOWN", "passed": true}` remains `UNKNOWN`, but the missing/invalid-status variants still violate the required fail-closed UNKNOWN behavior. Only a recognized, explicit PASS result should qualify for PASS.

### P2 — Strict Windows-readiness check reports unrelated baseline findings

`check_windows_readiness.py --strict` exits 1 with three `[SUBPROCESS_UTF8]` findings in unchanged `scripts/verify_win_rtx_ai_seg.py` lines 605, 1187, and 1858. This file is outside the target diff; the panel commit does not introduce these findings.

## Safety and scope review

- **Commit/scope:** HEAD matches the exact target SHA. Diff from `fc394179` is limited to the panel and its new focused test file. No contract tests were touched.
- **Python compatibility:** Python 3.9 AST parsing passed for both changed Python files; no bare `except` clauses found.
- **CS-2:** `LOCKED` normalizes to `BLOCKED`; `CS2_APPROVAL_LOCKED` is an allowlisted block reason and escalates to `BLOCKED`. No approval or export execution path is present in the panel.
- **F06 / PHI:** Raw F06 metadata is checked before sanitization, F06 blocker reason codes escalate to `BLOCKED`, display strings are scrubbed, and result extraction is allowlisted. PHI-bearing fields such as patient names are not extracted for display.
- **Read-only / approval:** The panel exposes navigation, refresh, filters and clipboard actions. It contains no `ReviewGraph` or `session_state` mutation and does not transition artifacts to `approved`.
- **UNKNOWN handling:** Missing engines default to `UNKNOWN`; explicit UNKNOWN remains UNKNOWN. The P1 finding above is the exception for missing or invalid status paired with `passed=True`.
- **PythonQt / layout:** Widget accessors inspected use callable/property-aware reads where needed (`text`, `currentData`, `currentIndex`, `count`); setter/signal APIs are guarded as methods. Widgets use wrapped labels, zero minimum widths, a vertical layout, and disable horizontal scrolling where supported. No `QFormLayout` or bare-except pattern found. Runtime verification here used the requested Python tests, not an interactive Slicer 5.8 session.
- **Cross-ecosystem context:** Reviewed BSR `x/kb/RESEARCH_STANDARD.md`, K3 guide and K5 F06 dossiers, `x/tools/output` inventory, and the `functions.sqlite` schema; reviewed the OSS `INDEX.md` and the actual Slicer-FSP UI sources `Modules/DentImplImaging/DentImplImaging.py` and `Modules/OralSurgModuleHome/OralSurgModuleHome.py`; these confirm PythonQt accessors can appear as properties. The BSR archive could not be listed because `7z` is unavailable in this environment; no BSR algorithm transfer is needed for this UI-only audit.

## Verification

- Requested pytest command: **74 passed in 89.08s**.
- `python scripts/check_portability.py`: **PASS**, 0 portability violations.
- `python scripts/check_windows_readiness.py --strict`: **FAIL**, 3 findings described above.
- Python 3.9 AST + bare-except check: **PASS**, 2 changed Python files checked.
- `git diff --check`: PASS (no tracked diff whitespace errors); the new report has no trailing whitespace.

## Verdict

**VERDICT: FAIL — P0=0, P1=1, P2=1, P3=0.**

The P1 requires the missing/invalid-status promotion to PASS to be corrected and independently re-audited. The P2 strict-readiness findings are outside this commit's scope.


## R2 Delta Re-Audit — `994f5d44..5db9a6ff`

- **Exact HEAD:** `5db9a6fffc77490c96fad54893ed12d4826d8824` (parent `994f5d44b09f5d506a9cab166b7f5ea2b1de86ed`).
- **Delta scope:** exactly the two owned paths: `slicer/ImplantVN/ImplantVNLib/ui/copilot_panel.py` and `tests/test_s3_ux_4_copilot_panel.py`. No `tests/contracts/*` changes and no other delta paths.
- **R1 P1 closure:** PASS. The `passed=True` promotion branch is removed. Direct probe results: missing, empty, whitespace, invalid, and explicit UNKNOWN statuses stay UNKNOWN; explicit PASS stays PASS. `passed=False` yields FAIL for missing/invalid status, preserves UNKNOWN for explicit UNKNOWN, and F06/block and known fail reason codes continue to escalate to BLOCKED/FAIL. The added regression test covers these cases.
- **Python 3.9 AST / bare-except scan:** PASS; both changed Python files checked, no errors.
- **Portability:** `scripts/check_portability.py` PASS, 0 violations.
- **Requested pytest command:** PASS, 75 passed in 137.73s.

**R2 VERDICT: PASS (0 P0 & 0 P1).** The sole R1 P1 is closed on this exact delta. No source or test files were modified during this audit; only this report was updated, and no commit was created.
