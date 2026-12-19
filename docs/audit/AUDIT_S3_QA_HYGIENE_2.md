# AUDIT — S3-QA-HYGIENE-2 (Independent Step 5, Opus 5.5 High)

- Branch/worktree: `AUDIT-S3-QA-HYGIENE-2 @ 646f01f0`, base `main @ cd031e90`
- Auditor: Claude Opus 5.5 (independent session, not the author)
- Date: 2026-12-20

## VERDICT: PASS — P0 = 0 / P1 = 0 / P2 = 0 / P3 = 2

## 1. Scope
`git diff cd031e90..HEAD --name-only` returns only:
- `slicer/ImplantVN/tests/test_guide_window_step.py` (+11 / -2)
- `slicer/ImplantVN/tests/test_session_state.py` (+41 / -1)

The diff has 0 production-code edits and 0 edits under `tests/contracts/*`.

## 2. Did the change weaken any safety or fail-closed assertion? No.
- **session_state:** the removed mutation `version=2` was stale. `SESSION_VERSION = 2` and `_SUPPORTED_SESSION_VERSIONS = (1, 2)` (`session_state.py:35-36`), so a v2 payload is now valid and that case could never fail closed. It was replaced by a stricter set:
  - `version ∈ {0, 3, 99, "2"}`, rejected by the type and membership check at `session_state.py:859-860`.
  - `version=1` on a v2 payload, rejected because the v1 schema does not allow `workflow_mode` (`_V1_SESSION_KEYS`, lines 862-863).
  - `pop("workflow_mode")` on v2, rejected because the v2 schema requires that key.

  None of the other 15 mutations changed. The new test `test_supported_v1_and_v2_sessions_keep_fail_closed_guards` adds checks that were missing:
  - A legacy v1 session loads, with `workflow_mode` defaulting to `"audit"`.
  - A v1 session still fails closed on a frame change, an injected `workflow_mode`, a forged `by="agent-fake"` in the gate log, or a self-approved `report_bundle`.
- **guide_window_step:** the bottom-plane checks are unchanged (`mid - ext == 4.4` and `apical_end_h == 4.4` for both cases). Only the expected top for the extended arch moved, from 12.3 to 11.7, to match S3-UX-9's production change. Two assertions were added: direct `footprint_with_levels` checks on `ext_levels`, and `w_half_height_mm`. Coverage went up.

## 3. Closed-form check (`ivn/guide_pipeline.py:2552-2567`, `apical_margin_mm = 1.0` by default at line 1574)
Inputs: `shell = 3.2`, `crop_cap_h = 4.0`.

| | base (h_occ = 6.0) | extended (h_occ = 7.5) |
|---|---|---|
| initial h_apical = cap + shell + margin | 8.2 | 8.2 |
| shallow branch? (8.2 > h_occ − 0.8) | yes (8.2 > 5.2) | yes (8.2 > 6.7) |
| h_apical = min(h_occ − 1.6, cap + 1.0) | min(4.4, 5.0) = **4.4** | min(5.9, 5.0) = **5.0** |
| floor max(·, cap − 0.64 = 3.36) | 4.4 | 5.0 |
| h_mouth = max(h_occ + 4.2, h_apical + 6.4) | max(10.2, 10.8) = **10.8** | max(11.7, 11.4) = **11.7** |
| ext = max((mouth − apical)/2, shell) | 3.2 | 3.35 |

In `GuideWindowStep.inspection_support` (`guide_window_step.py:373-386`), the extended case keeps the original support plane. `delta = 5.0 − 4.4 = 0.6`, so the midpoint moves down by 0.3 and `extent = 3.35 + 0.3 = 3.65`. That gives a bottom of 4.4, a top of 11.7 and `w_half_height_mm = (11.7 − 4.4)/2 = 3.65`. Every asserted value matches this derivation.

Under the old pre-S3-UX-9 formula (`h_apical = h_occ − shell/2`), the extended case gives `h_apical = 5.9` and `h_mouth = 12.3`. The new `ext_levels` assertions would fail on that, so the test now pins the S3-UX-9 behaviour.

## 4. Commands run (macOS, `implantvn/.venv/bin/python -X utf8`)
- `pytest -o addopts="" slicer/ImplantVN/tests/test_guide_window_step.py slicer/ImplantVN/tests/test_session_state.py -q`: **43 passed**
- Full `pytest -o addopts="" slicer/ImplantVN/tests -q`: **561 passed, 4 skipped, 0 failed** (163.7 s)
- `scripts/check_windows_readiness.py --strict`: 371 files, 0 findings
- `scripts/check_portability.py`: 0 violations
- `scripts/check_wp_gate.py --wp S3-QA-HYGIENE-2`: OK

Verification level: synthetic/offline pytest only. Neither changed file touches `real_lower`/`real_upper` or Slicer UI behaviour, so a PythonSlicer real-case run is not required for this test-only WP.

## 5. Findings
- **P3-1:** the commit message says "556/556 green", but this audit counted 561 passed and 4 skipped. The suite is green either way. The count is cosmetic, but the merge note should use the counts that were actually measured.
- **P3-2:** in the new v1 test, the payload is downgraded by popping 4 hard-coded `cad` keys. If `_V2_CAD_KEYS` grows, this test fails loudly, which is acceptable. Deriving the list from `set(_V2_CAD_KEYS) - set(_V1_CAD_KEYS)` would be more maintainable. This is optional.

No files other than this report were modified, and nothing was committed.
