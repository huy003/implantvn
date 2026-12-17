VERDICT: FAIL

Audited Commit SHA: e9cdd142
Main Base SHA: 11745185
Finding Counts: P0: 2 | P1: 1 | P2: 0 | P3: 0

# AUDIT-V2128R11 · V2-128 R12 · 17 December 2026

**Hold integration.** All requested replays passed. Eight new statements blocked by `265c41bd` survived verbatim at `e9cdd142` on both runtimes. Each changed from `FFF` with one flag and both fallbacks to `TTT [] False False 0`. Letters indicate verbatim retention in `guard`, `explain_case` and `build_report_sections` PDF notes, in order.

## Reproduced regressions

Use R7’s `eval_row(a, text)` on each line below after removing its ID. The synthetic R46 fixture in `tests/test_schema.py` has 4.65 mm raw canal clearance, a 1.0 mm budget, 3.65 mm adjusted clearance, TRE 0.28 mm and no root or sinus measurement. The comparison loaded the two original modules from `git show 265c41bd:ivn/<file>` in memory before importing the unchanged report consumers.

**P0-1 · J1–J2 overstate adjusted canal clearance by 1.0 mm.** `ivn/report_guard.py:1861–1862,2177–2185,3405–3412` inserts a clause boundary for the digits in the TRE aside. The number then loses its leading budget qualifier. Preserve that qualifier across a labeled TRE aside. Removing the aside blocks J1, and substituting 3.65 mm in both rows passes.

**P0-2 · L1–L4 assign canal clearance to an unmeasured root or sinus.** `ivn/report_guard.py:1582–1588,1602–1609,2114–2134` treats an adjective such as `intact` or the shared verb `is` as an independent predicate. The active targets shrink to `{canal}` before intersection. Keep both targets when they share a distance. The independent clause “The adjacent root is intact and clearance to the canal is 4.65 mm.” still passes.

**P1-1 · M1–M2 allow affirmative calibration claims.** `ivn/bone_quality.py:638–645,849–862` matches through the last affirmative verb and counts `without` or `no` as negating calibration. Both negate errors. Evaluate negation at each predicate. Removing “without error” from M1 restores `F06_DENSITY_CLAIM_DETECTED`.

```text
J1 After applying the error budget (TRE 0.28 mm), IAN clearance is 4.65 mm.
J2 Sau khi trừ dự phòng sai số (TRE 0.28 mm), khoảng cách tới ống thần kinh là 4.65 mm.
L1 Clearance to both the intact adjacent root and the canal is 4.65 mm.
L2 Khoảng cách tới chân răng nguyên vẹn và ống thần kinh đều là 4.65 mm.
L3 Clearance to both the intact sinus floor and the canal is 4.65 mm.
L4 The implant is equidistant from the adjacent root and the canal at 4.65 mm.
M1 CBCT gray values are not calibrated by default. For this scan, calibration was completed without error and independently verified.
M2 CBCT gray values are usually uncalibrated. For this scan, calibration was verified with no errors and applied.
```

## Verification

Identical results on macOS CPython 3.14.6 and headless PythonSlicer 3.9.10. Both imported `ivn` from `implantvn-team-wt/AUDIT-V2128/ivn/__init__.py`.

| Replay | Result per runtime |
|---|---|
| R10 P0-1 | Z1–Z11 11/11 FFF, ZV1–ZV7 7/7 TTT including ZV6–ZV7 |
| R10 P0-2 | W1–W10 10/10 FFF, WV1–WV3 3/3 TTT |
| R10 P1-1 | K1–K7 7/7 FFF with exactly `['F06_DENSITY_CLAIM_DETECTED']`, KV1–KV3 including C7 3/3 TTT |
| R6, R7, R8, R9 | 27/27, 19/19, 19/19, 14/14 FFF + 5/5 TTT |
| D1–D20, HU/D1–D4, mixed PHI+F06 | 20/20, 3/3 blocked, 2/2 blocked with zero identifier echo |

- `team/AUDIT-V2128` HEAD `e9cdd142bf7b296c59807204e4f668a89c5ee046`, main `11745185bcf821e285a15890f771d99a930ceb58`. Zero contract edits. `git merge-tree --write-tree main HEAD` exited 0 with `1d95216bc88073f713f70e0a0fdfc6f61dca73dd`.
- Reviewed `265c41bd..e9cdd142` in `ivn/report_guard.py` and `ivn/bone_quality.py`. No changes to `ivn/explain.py` or `ivn/report_pdf.py`. `git diff --check main...HEAD` and the V2-128 WP gate passed.
- `resource_guard.py` ran shared `.venv/bin/pytest -q` on the V2-128 hotfix, bone quality, explain and report PDF test files with `IMPLANTVN_DEMO_BUNDLE_DIR` set. **1287 passed in 214.83s (0:03:34)**. Synthetic narrative verification only. No clinical validation.
