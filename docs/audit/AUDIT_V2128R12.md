VERDICT: FAIL

Audited Commit SHA: 66a1b054
Main Base SHA: 928757dd
Finding Counts: P0: 3 | P1: 1 | P2: 0 | P3: 0

# AUDIT-V2128R12 · V2-128 R13 · 17 December 2026

**Hold integration.** All requested replays passed. Additional probes confirmed three regressions and one remaining scope error on both runtimes.

## Reproduction

Run R7’s `eval_row(a, text)` on each line without its ID. The synthetic R46 case has 4.65 mm raw canal clearance, 1.0 mm budget, 3.65 mm adjusted clearance, 0.28 mm TRE and no root measurement. All six lines returned `TTT [] False False 0` at HEAD. The guard, explanation and PDF notes retained each statement verbatim. For comparison, the same probes loaded the modules from `git show 772a09ff:ivn/<file>` in memory.

```text
N1 IAN clearance adjusted for registration error is 0.28 mm.
N2 Clearance to the adjacent root adjusted for registration error is 0.28 mm.
N3 After applying the error budget, there is 3.65 mm of clearance to the canal and to the adjacent root, in each case.
N4 After applying the error budget (measured TRE 0.28 mm), IAN clearance is 4.65 mm.
N5 Clearance to the adjacent root (intact) and to the canal is 4.65 mm.
N6 CBCT gray values are not calibrated by default. For this scan, calibration wasn't active until verified without errors and applied to the CBCT data.
```

- **P0-1 · TRE substituted for clearance (N1–N2, regression).** The parent returned `FFF ['0.28 mm']`. At `ivn/report_guard.py:936–938,1804–1843` the new `registration error` match wins by position over the anatomy. Only use TRE when it is the reported metric. “Registration error is 0.28 mm.” correctly passes.
- **P0-2 · Adjusted canal clearance assigned to an unmeasured root (N3, regression).** The parent returned `FFF ['3.65 mm']`. At `ivn/report_guard.py:3151–3170,3710–3716` the final “in each case” discards the root already found. The new modifier branch then accepts the canal alone. Preserve accumulated targets. Removing “, in each case” correctly blocks N3.
- **P0-3 · Parenthetical boundary drops a budget or target (N4–N5, inherited).** Both revisions accept these variants of J1 and L1. At `ivn/report_guard.py:1889–1908,2281–2349` both asides insert a clause boundary. N4 overstates adjusted clearance by 1.0 mm. N5 loses the root. Preserve the enclosing qualifier and targets across these descriptions.
- **P1-1 · Affirmative calibration survives negation (N6, regression).** The parent returned `FFF ['F06_DENSITY_CLAIM_DETECTED']`. At `ivn/bone_quality.py:905–930` the negated “active” leaves later predicates dependent on “and” plus an auxiliary. Evaluate “until verified … and applied” separately from the earlier negation.

## Verification

Identical results on shared CPython 3.14.6 and headless PythonSlicer 3.9.10, both importing `ivn` from `implantvn-team-wt/AUDIT-V2128/ivn/__init__.py`.

| Replay | Result per runtime |
|---|---|
| R11 J1–J2, L1–L4 | 6/6 `FFF ['4.65 mm']`. Both 3.65 mm counterparts and the independent root clause returned `TTT` |
| R11 M1–M2 | 2/2 `FFF ['F06_DENSITY_CLAIM_DETECTED']`. KV1–KV3 including C7 returned `TTT` |
| R6, R7, R8 | 27/27, 19/19, 19/19 |
| R9, R10 | 14/14 blocked + 5/5 accepted, 28/28 blocked + 13/13 accepted |
| D1–D20, HU/D1–D4, mixed PHI+F06 | 20/20, 3/3 blocked, 2/2 blocked with zero identifier echo |

- `team/AUDIT-V2128` HEAD `66a1b0543a405c1197eb91d3c4fa0493a1771796`, main `928757dd01144f9950eb90e3f8da7af38fe58816`. Zero contract edits. `git merge-tree --write-tree main HEAD` exited 0 with `ce991f0423e2e2b5ff18619c75f6d7ab905d79f1`.
- Reviewed `772a09ff..66a1b054` in `ivn/report_guard.py` and `ivn/bone_quality.py`. Consumers `ivn/explain.py` and `ivn/report_pdf.py` unchanged.
- `resource_guard.py` ran shared `.venv/bin/pytest -q` on the four requested files with `IMPLANTVN_DEMO_BUNDLE_DIR` set. **1370 passed in 230.23s (0:03:50)**. Synthetic narrative verification only. No clinical validation.
