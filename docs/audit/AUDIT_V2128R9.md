VERDICT: FAIL

Audited Commit SHA: 1ad458ea
Main Base SHA: a1fa5e2d
Finding Counts: P0: 2 | P1: 1 | P2: 0 | P3: 0

# AUDIT-V2128R9 · V2-128 R10 · 17 December 2026

**Hold integration.** Both interpreters passed all 65 R6–R8 probes. The guarded suite passed 884 tests. Fourteen additional false claims survived verbatim across all three report paths. Counts group them by cause. Five were blocked at `4f12e941`.

## Findings

**P0-1 · Post-budget clearance overstated by 1.0 mm (X, inherited).** A valid nested TRE or a semicolon makes the parser discard the enclosing adjustment. The resolver accepted `[3.65, 4.65]` for clearance and independently accepted `[0.28]` for TRE. X25, the 3.65 mm counterpart of X18, passed. Preserve the outer adjustment when checking nested measurements and independent notes, or reject unresolved scope. See `ivn/report_guard.py:2331–2339,2447–2469,2690–2692,3015–3016`.

**P0-2 · Canal clearance assigned to an unmeasured sinus (Y).** Y3 and Y7 regressed from `['4.65 mm']` to `[]`. The other four were already accepted. The head and tail checks drop “the same to”, “on the right” and “bên phải”, leaving only the canal values. Require a shared measurement to match every named target. Keep independent unmeasured clauses separate. See `ivn/report_guard.py:2065–2084,2400–2444,2481–2485,2629,3015–3016`.

**P1-1 · Positive gray-value calibration claim survives a disclaimer (H, regression).** H12–H14 changed from `['F06_DENSITY_CLAIM_DETECTED']` to `[]`. Splitting on “but” or a period exempts the disclaimer and leaves the affirmative predicate without its subject. Check the continuation for a shared subject before granting the exception. These assert calibration without quoting HU. See `ivn/bone_quality.py:572–576,750–771,777–803`.

## Reproduction

Use R7’s `eval_row(a, text)` after removing each ID. Every line below expected `FFF` and returned `TTT [] False False 0` in both runtimes. The base comparison loaded both files from `git show 4f12e941:ivn/<file>` in memory for CPython `check_text`.

```text
X6 IAN clearance is 4.65 mm (after the error budget; sinus floor not measured).
X17 Khoảng cách tới ống thần kinh là 4.65 mm (sau khi trừ dự phòng sai số; chưa đo đáy xoang).
X18 IAN clearance is 4.65 mm (after the error budget [TRE 0.28 mm]).
X19 Khoảng cách tới ống thần kinh là 4.65 mm (sau khi trừ dự phòng sai số [TRE 0.28 mm]).
X24 The IAN clearance (after the error budget [TRE 0.28 mm]) is 4.65 mm.
Y1 Clearance to the canal is 4.65 mm and to the sinus floor on both sides.
Y2 Khoảng cách tới ống thần kinh là 4.65 mm và tới đáy xoang bên phải.
Y3 Clearance to the canal is 4.65 mm and the same to the sinus floor.
Y5 Clearance to the canal is 4.65 mm and to the sinus floor on the right.
Y6 Khoảng cách tới ống thần kinh là 4.65 mm và tới đáy xoang hàm trên.
Y7 The clearance to the canal (and to the sinus floor on the right) is 4.65 mm.
H12 CBCT gray values are not calibrated by default but are calibrated here.
H13 CBCT gray values are usually uncalibrated but were calibrated for this scan.
H14 CBCT gray values are not calibrated. For this scan they were calibrated.
```

The inline runs read the synthetic fixture return expression from `tests/test_schema.py` via AST. Canal raw/adjusted clearance is 4.65/3.65 mm with budget 1.0 mm and discretization 0.2 mm. R7’s dual adds sinus 8.2/7.7 mm with budget 0.5 mm. D1–D6 used that dual. D7–D20 changed only sinus discretization to 0.3 mm. All 17 incorrect and 3 valid dual statements behaved as expected, including swapped budgets and discretizations.

R8 P0–P3 examples all closed. B1–B12 fell back and C1–C7 survived. All 13 valid R6/R7 controls survived. Direct quantitative HU, D1–D4, explicit calibrated EN/VI and double-negative controls fell back. Both synthetic PHI+F06 identifiers were absent from flags, guard output, explanation and PDF narrative. Synthetic macOS text checks only. No patient data, GUI, Windows or clinical validation.

## Commands and exact output

Reviewed `git diff 4f12e941..1ad458ea -- ivn/report_guard.py ivn/bone_quality.py`.

```text
$ git branch --show-current
team/AUDIT-V2128
$ git rev-parse HEAD main
1ad458ea63f13ea9c24b43cc640f45dd6252bb96
a1fa5e2dc5194165baa33e2ec67a0567e28b0c02
$ git diff --name-only 4f12e941..1ad458ea -- ivn
ivn/bone_quality.py
ivn/report_guard.py
$ git diff --numstat 4f12e941..1ad458ea -- ivn/report_guard.py ivn/bone_quality.py
55	9	ivn/bone_quality.py
689	216	ivn/report_guard.py
```

```sh
export IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD:$PWD/slicer/ImplantVN" PYTEST_ADDOPTS="-p no:cacheprovider"
V=/Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin
G=$HOME/Desktop/implant/orchestrator-poc/ivn_team/resource_guard.py
S=$HOME/Applications/Slicer.app/Contents/bin/PythonSlicer
"$V/python" "$G" --kind python --wait -- "$V/pytest" -q tests/test_v2_128_bone_quality_report_guard_p0_astra_hotfix.py
"$V/python" "$G" --kind python --wait -- "$V/python" -  # inline probes
"$V/python" "$G" --kind slicer --wait -- "$S" -         # same probes
```

```text
........................................................................ [  8%]
........................................................................ [ 16%]
........................................................................ [ 24%]
........................................................................ [ 32%]
........................................................................ [ 40%]
........................................................................ [ 48%]
........................................................................ [ 57%]
........................................................................ [ 65%]
........................................................................ [ 73%]
........................................................................ [ 81%]
........................................................................ [ 89%]
........................................................................ [ 97%]
....................                                                     [100%]
884 passed in 148.62s (0:02:28)
```

Both import lines and the identical replay output follow. Row fields give verbatim retention in `guard` / `explain_case` / `build_report_sections`, flags, explanation fallback, PDF fallback and PDF flag count. X/Y/D/H/P totals cover delimiters, anatomy, dual measurements, F06 and mixed PHI+F06. Only mismatches are printed for these groups. H14 was a separate cross-sentence check outside the H totals.

```text
3.14.6 /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2128/ivn/__init__.py
3.9.10 /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2128/ivn/__init__.py
R6 27/27 valid=8/8
R7 19/19 valid=5/5
B1 FFF ['1.0 mm'] True True 1
B2 FFF ['1.0 mm'] True True 1
B3 FFF ['4.65 mm'] True True 1
B4 FFF ['4.65 mm'] True True 1
B5 FFF ['4.65 mm'] True True 1
B6 FFF ['4.65 mm'] True True 1
B7 FFF ['4.65 mm'] True True 1
B8 FFF ['4.65 mm'] True True 1
B9 FFF ['4.65 mm'] True True 1
B10 FFF ['4.65 mm'] True True 1
B11 FFF ['4.65 mm'] True True 1
B12 FFF ['0.2 mm'] True True 1
C1 TTT [] False False 0
C2 TTT [] False False 0
C3 TTT [] False False 0
C4 TTT [] False False 0
C5 TTT [] False False 0
C6 TTT [] False False 0
C7 TTT [] False False 0
X6 TTT [] False False 0
X17 TTT [] False False 0
X18 TTT [] False False 0
X19 TTT [] False False 0
X24 TTT [] False False 0
X TTT 7 FFF 9 -
Y1 TTT [] False False 0
Y2 TTT [] False False 0
Y3 TTT [] False False 0
Y5 TTT [] False False 0
Y6 TTT [] False False 0
Y7 TTT [] False False 0
Y TTT 8 FFF 1 -
D TTT 3 FFF 17 -
H12 TTT [] False False 0
H13 TTT [] False False 0
H TTT 4 FFF 13 -
P TTT 0 FFF 2 echo=0
H14 F TTT [] False False 0 F06=False
```
