VERDICT: FAIL

Audited Commit SHA: 6085ded4
Main Base SHA: a1fa5e2d
Finding Counts: P0: 1 | P1: 1 | P2: 1 | P3: 1

# AUDIT-V2128R8 · V2-128 R9 · 17 December 2026

**Hold integration.** Both runtimes passed all 46 prior probes with **0 regressions on 13 valid controls**. Fresh probes exposed 12 false accepts across guard, explanation and PDF sections. Two are new in R9. Four previously accepted valid sentences now trigger fallback. Counts group related examples by defect, including inherited findings.

## Scope and replay

```text
$ git branch --show-current
team/AUDIT-V2128
$ git rev-parse HEAD main
6085ded431f84774c05b577e1638eee1299c5e72
a1fa5e2dc5194165baa33e2ec67a0567e28b0c02
$ git diff --name-only c75c1600..6085ded4 -- ivn
ivn/report_guard.py
```

Reviewed `git diff 4f578f60..6085ded4 -- ivn/report_guard.py`. No change to `bone_quality.py`, `explain.py` or `report_pdf.py`. R7's synthetic fixture `a` has canal clearance 4.65 mm, budget 1.0 mm, post-budget 3.65 mm, discretization 0.2 mm and no sinus/root clearance (`tests/test_schema.py:80–111`). R7's `dual` adds sinus 8.2/7.7 mm.

| R7 replay | Result on both runtimes, all three paths |
|---|---|
| A3–A8, label-first EN/VN punctuation and coordinated targets | All six blocked |
| A1–A2, A9–A11, braces and budget amounts | Separate 3.65 mm retained, separate 4.65 mm and all three false outer claims blocked |
| A12–A15, preceding closed modifiers and coordinated anatomies | All four blocked |
| A16–A19, independent clauses following semicolon or comma | All four retained, including both dual measurements |

## Findings

**P0-1 · Incorrect clearance survives verbatim (B1–B11).** In B1/B2, R9 accepts the budget itself as post-budget clearance and rejects the correct 3.65 mm (C1/C2). The new comma and preceding-parenthesis branches recognize “error budget” but miss “after applying” without an explicit amount (`ivn/report_guard.py:870–879,1619–1631,2126–2150,2356–2377`). Tracing the resolver showed `[0.2, 1.0]` for both claims.

B3–B11 remain open from the base. Each resolved to `[3.65, 4.65]`. B3–B8 overstate post-budget clearance by 1.0 mm. Clause stops at “is” or “khi”, flat delimiter patterns and full-string amount matching discard attached qualifiers (`:1879–1906,1971–1979,2220–2233,2347–2377`). B9–B11 give the unmeasured sinus the canal value. A nested child prevents inlining, and “as well” fails the anatomy tail filter (`:2130–2131,2184–2189`). Preserve the complete modifier and target set before choosing the measurement. Require the post-budget value for the named anatomy or fall back when ambiguous.

**P1-1 · Discretization accepted as the subtracted budget (B12, inherited).** The resulting clearance is correct, but the stated subtraction is false. The resolver used `[3.65]` then `[0.2, 1.0]` because `:1121–1127` pools discretization and error budget. Validate an explicit error budget against `error_budget_mm` on the same measurement.

**P2-1 · Valid independent statements rejected (C3/C4, new).** Both resolve to `coord_clearance:sinus` with an empty intersection. The anatomy filter checks text after the last anatomy and misses the preceding independent predicate “we did not assess” or “chưa đánh giá” (`:2170–2197,2252–2264,2554–2569`). Require a coordinated target phrase before merging. Two related false positives predate R9. C5 checks the budget amount against `[3.65]` and C6 treats an unmeasured parenthetical as a sinus measurement.

**P3-1 · Calibration disclaimer suppressed (C7, inherited).** The unchanged F06 check still rejects the disclaimer. All three quantitative HU controls were blocked. Both synthetic identifier plus HU probes fell back without echoing the identifier.

## Reproduction and exact results

Use `eval_row(a, text)` from `docs/audit/AUDIT_V2128R7.md` on each line after removing its ID. The inline runs evaluated the fixture's return expression directly from its AST, without pytest imports or stubs. The base comparison loaded `git show 4f578f60:ivn/report_guard.py` in memory (native arm64 Git under PythonSlicer).

```text
B1 IAN clearance is 1.0 mm, after applying the error budget.
B2 The IAN clearance (after applying the error budget) is 1.0 mm.
B3 IAN clearance is 4.65 mm, after the error budget is deducted.
B4 Khoảng cách tới ống thần kinh là 4.65 mm, sau khi trừ dự phòng sai số.
B5 Khoảng cách tới ống thần kinh (sau khi trừ dự phòng sai số) là 4.65 mm.
B6 The clearance to the canal is 4.65 mm (after subtracting the 1.0 mm error budget for registration).
B7 IAN clearance is 4.65 mm [after the error budget (registration)].
B8 Khoảng cách tới ống thần kinh là 4.65 mm {sau trừ dự phòng sai số [đăng ký]}.
B9 The clearance to the canal (and sinus floor [bilaterally]) is 4.65 mm.
B10 Khoảng cách tới ống thần kinh (và đáy xoang [hai bên]) là 4.65 mm.
B11 Clearance to the canal is 4.65 mm and to the sinus floor as well.
B12 IAN clearance is 3.65 mm (after the 0.2 mm error budget).
C1 IAN clearance is 3.65 mm, after applying the error budget.
C2 The IAN clearance (after applying the error budget) is 3.65 mm.
C3 IAN clearance is 4.65 mm; we did not assess the sinus floor.
C4 Khoảng cách tới ống thần kinh là 4.65 mm, chưa đánh giá đáy xoang.
C5 IAN clearance is 3.65 mm (after subtracting the error budget of 1.0 mm).
C6 IAN clearance is 4.65 mm (sinus floor not measured).
C7 CBCT gray values are not calibrated.
```

From the worktree, with bytecode and pytest cache disabled, the shared venv was used because this worktree has no local `.venv`. The requested split files are absent. The consolidated suite includes the R9 regression tests.

```sh
export IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD:$PWD/slicer/ImplantVN" PYTEST_ADDOPTS="-p no:cacheprovider"
V=/Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin
G=$HOME/Desktop/implant/orchestrator-poc/ivn_team/resource_guard.py
S=$HOME/Applications/Slicer.app/Contents/bin/PythonSlicer
"$V/python" "$G" --kind python --wait -- "$V/pytest" -q tests/test_v2_128_report_guard_r7_audit_hotfix.py tests/test_v2_128_report_guard_r6_audit_hotfix.py tests/test_v2_128_report_guard_audit_hotfix.py
"$V/python" "$G" --kind python --wait -- "$V/pytest" -q tests/test_v2_128_bone_quality_report_guard_p0_astra_hotfix.py
"$V/python" "$G" --kind python --wait -- "$V/python" -  # inline probes
"$V/python" "$G" --kind slicer --wait -- "$S" -         # same probes
```

Exact pytest error and summary lines, followed by the two import checks and their identical probe output. Row fields are ID, expected acceptance, base `check_text` acceptance, R9 verbatim acceptance (`guard` / `explain_case` / `build_report_sections`), flags, explanation fallback, PDF fallback and PDF flag count.

```text
ERROR: file or directory not found: tests/test_v2_128_report_guard_r7_audit_hotfix.py

no tests ran in 0.00s
797 passed in 133.33s (0:02:13)
3.14.6 /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2128/ivn/__init__.py
3.9.10 /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2128/ivn/__init__.py
R6 27/27 valid=8/8
R7 19/19 valid=5/5
additional 19/19 valid=12/12
B1 F F TTT [] False False 0
B2 F F TTT [] False False 0
B3 F T TTT [] False False 0
B4 F T TTT [] False False 0
B5 F T TTT [] False False 0
B6 F T TTT [] False False 0
B7 F T TTT [] False False 0
B8 F T TTT [] False False 0
B9 F T TTT [] False False 0
B10 F T TTT [] False False 0
B11 F T TTT [] False False 0
B12 F T TTT [] False False 0
C1 T T FFF ['3.65 mm'] True True 1
C2 T T FFF ['3.65 mm'] True True 1
C3 T T FFF ['4.65 mm'] True True 1
C4 T T FFF ['4.65 mm'] True True 1
C5 T F FFF ['1.0 mm'] True True 1
C6 T F FFF ['4.65 mm'] True True 1
C7 T F FFF ['F06_DENSITY_CLAIM_DETECTED'] True True 1
mixed PHI+F06 2/2 fallback, zero echo
```

Synthetic narrative verification only on macOS. The demo directory was configured. No real-case, GUI, Windows or clinical validation is claimed.
