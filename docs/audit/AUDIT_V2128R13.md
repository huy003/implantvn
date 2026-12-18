VERDICT: FAIL
Audited Commit SHA: f23aeea8
Main Base SHA: 928757dd
Finding Counts: P0: 3 | P1: 1 | P2: 0 | P3: 0

# AUDIT-V2128R13 · V2-128 R14 · 17 December 2026

**Hold integration.** Commit `f23aeea8` closes all six `AUDIT_V2128R12.md` rows (`N1–N6` -> `6/6 FFF`), preserves all ten positive controls (`PC1–PC7`, `KV1–KV3` including `C7` -> `10/10 TTT`), passes every R6–R11 / `D1–D20` / `HU/D1–D4` / mixed `PHI+F06` zero-echo replay on both shared CPython `3.14.6` and headless `PythonSlicer` `3.9.10`, and passes `1,403` tests in the 4-file `V2-128` pytest suite. However, nearby clinical-phrasing probes directly targeting the four R14 mechanisms (`f61bbf42..f23aeea8`) expose **12 deterministic fail-open escapes (`O1–O12`, all returning `TTT [] False False 0`)** across `report_guard.guard`, `explain.explain_case`, and `report_pdf.build_report_sections` on both runtimes, including one new R14 regression (`O4`, blocked at both `772a09ff` and `66a1b054`) and three items previously blocked at `772a09ff` (`O1`, `O2`, `O5`).

---

## Findings

### P0-1 · Comma-set TRE modifiers still substitute `0.28 mm` TRE for clearance (`O1–O3`), and Vietnamese TRE subtraction regressed in R14 to accept raw `4.65 mm` clearance (`O4`)

1. **Comma-delimited TRE modifier displaces clearance anatomy (`O1–O3`; `O1–O2` blocked `['0.28 mm']` at `772a09ff`).**
   At `ivn/report_guard.py:1816-1824`, R14 computes `tre_clause = _COORD_CONJ_RE.split(span[:tre_end])[-1]`. Because `_COORD_CONJ_RE` (`:1476-1479`) splits on `,` (as well as `với`, `along with`, `together with`), setting off a non-clause TRE modifier with commas — e.g. `"IAN clearance, including registration error, is 0.28 mm."` (`O1`), `"Clearance to the adjacent root, including registration error, is 0.28 mm."` (`O2`), or `"Khoảng cách tới ống thần kinh, đã điều chỉnh theo sai số đăng ký, là 0.28 mm."` (`O3`) — truncates `tre_clause` to `" including "` / `" đã điều chỉnh theo "`. `_SHARED_DISTANCE_HEAD_RE.search(tre_clause)` fails, `tre_end` remains active (`tre_end > anat_end`), and `0.28 mm` TRE is accepted verbatim as IAN or unmeasured adjacent-root clearance (`TTT`).
2. **New R14 Vietnamese TRE-subtraction regression (`O4`; blocked `['4.65 mm']` at `772a09ff` and `66a1b054`, `TTT` at `f23aeea8`).**
   `_TRE_ADJUSTMENT_RE` (`ivn/report_guard.py:920-925,932`) is English-only, while `_BUDGET_NOUN_VI` (`:881`) explicitly excludes `sai số khớp` / `sai số đăng ký`. Suppressing `tre_end = -1` at `:1824` without classifying Vietnamese TRE subtraction (`"Khoảng cách tới ống thần kinh sau khi trừ sai số đăng ký là 4.65 mm."`, `O4`) as `after_budget` routes `4.65 mm` to unadjusted `clearance_canal_mm` (`{3.65, 4.65}`), overstating adjusted IAN clearance by `1.0 mm`.

**Required fix.** Do not split `span[:tre_end]` on appositive/participial commas when testing for an enclosing distance head (only allow `tre_end` when TRE is the head of its own metric clause after an actual predicate/value or unmeasured clause), and extend `_TRE_ADJUSTMENT_RE` / `_is_pure_after_budget_qualifier` to Vietnamese TRE-adjustment phrasing (`sai số đăng ký` / `sai số khớp`).

---

### P0-2 · Trailing coordinated unmeasured targets are dropped before `, and <short metric clause>` (`O5`) or after an inline status parenthetical on the first target (`O6`)

1. **`elif` short-span abort in `_scan_trailing_anat_chain` discards accumulated targets (`O5`; blocked at `772a09ff`).**
   In `ivn/report_guard.py:3188-3200`, R14 changed `else:` (`:3197-3200`) to `break` for `", in each case"` (`N3`), **but left the preceding `elif chain_anats and explicit_conj and len(item_text.split()) <= 4:` branch (`:3188-3196`) returning `None`**. In `"After applying the error budget, there is 3.65 mm of clearance to the canal and to the adjacent root, and registration error is 0.28 mm."` (`O5`), iteration 1 records `chain_anats = {'root'}`; iteration 2 matches `", and "` (`explicit_conj=True`) with `item_text = "registration error"` (2 words), trips `_has_other_non_budget_metric` (`:3193`), and returns `None` (`:3196`), discarding `'root'` so `3.65 mm` checks only `canal` (`TTT`). When `chain_anats` is non-empty and the post-conjunction span introduces an independent metric/predicate clause, commit `chain_anats` (`break`) instead of returning `None`.
2. **Inline descriptive parenthetical on the first trailing target halts `_extend_trailing_qualifiers` (`O6`).**
   In `"There is 4.65 mm of clearance to the canal (intact) and to the adjacent root."` (`O6`, trailing counterpart of `N5`), `_extend_trailing_qualifiers` (`ivn/report_guard.py:3254-3276,3300`) stops at `(intact)` because `_analyze_balanced_group_inner("intact")` yields neither budget flags nor coordinated anatomy, breaking before `" and to the adjacent root"` (`TTT`).

---

### P0-3 · Parenthetical boundary check still splits enclosing targets/qualifiers on clinical participles (`(confirmed intact)`, `O7`) and Vietnamese measured-TRE asides (`O8`)

1. **Subjectless clinical participles in `_STRICT_INDEPENDENT_ANAT_PREDICATE_RE` drop preceding targets (`O7`).**
   In `_closed_paren_acts_as_clause_boundary` (`ivn/report_guard.py:2358-2376`), line `2367` returns `True` immediately on `_STRICT_INDEPENDENT_ANAT_PREDICATE_RE` (`:2199-2201`, which includes subjectless participles/adjectives such as `confirmed`, `verified`, `checked`, `reviewed`, `assessed`, `safe`, `valid`) before reaching the `:2374` subject / `_SHARED_DISTANCE_HEAD_RE` check. Thus `"Clearance to the adjacent root (confirmed intact) and to the canal is 4.65 mm."` (`O7`) injects `" ; "` and drops `adjacent root` (`TTT`).
2. **English-only `_PARAM_DESCRIPTION_EN` in `_LABELED_PARAM_ASIDE_PART_RE` drops Vietnamese leading `after_budget` (`O8`).**
   R14 added English-only `_PARAM_DESCRIPTION_EN` (`ivn/report_guard.py:919,2300-2316`) without Vietnamese parameter descriptors (`đo được`, `ghi nhận`, `quan sát`, `ước tính`), so `"Sau khi trừ dự phòng sai số (sai số đăng ký đo được 0.28 mm), khoảng cách tới ống thần kinh là 4.65 mm."` (`O8`, Vietnamese counterpart of `N4`) fails `_is_labeled_param_aside`, injects `" ; "` at `:1925`, and accepts raw `4.65 mm` (`TTT`).

---

### P1-1 · Temporal `"until verified and applied"` calibration claims bypass F06 on `"not calibrated until ..."` (`O9–O10`), `", until ..."` (`O11`), and `"no calibration ... until ..."` (`O12`)

1. **Participial `"not calibrated until verified and applied"` missed (`O9–O10`).**
   `_has_unnegated_en_calibration_fwd` (`ivn/bone_quality.py:874,946-950`) inspects only the noun `\bcalibration\b` (`_F06_EN_CALIBRATION_NOUN_RE`), while `_F06_EN_ANY_CALIBRATED_RE` (`:946-948`) sees `"not "` before `"calibrated"` and never checks trailing `until <affirmative predicate>`. Both `"CBCT gray values are not calibrated by default. For this scan, they were not calibrated until verified and applied."` (`O9`) and `"CBCT gray values were not calibrated until verified and applied to the CBCT data."` (`O10`) return `TTT []`.
2. **Comma before `until` splits away the `"calibration"` subject (`O11`).**
   `_F06_CAL_SUBCLAUSE_SPLIT_RE` (`ivn/bone_quality.py:573-576`) splits on `,` before `_has_unnegated_en_calibration_fwd` runs; adding a single comma to `N6` (`"CBCT gray values are not calibrated by default. For this scan, calibration wasn't active, until verified without errors and applied to the CBCT data."`, `O11`) detaches `"until verified..."` from `"calibration"` (`TTT []`).
3. **Pre-noun negation skips the `preds[1:]` temporal-restart loop (`O12`).**
   Line `915` (`if not has_single_neg_before:`) skips lines `916-927` whenever negation precedes `"calibration"`, allowing `"CBCT gray values are not calibrated by default. For this scan, no calibration was active until verified and applied."` (`O12`, `TTT []`).

---

## Reproduction (`O1–O12`)

Using R7's `eval_row(a, text)` on the synthetic approved R46 fixture (`tests/test_schema.py:33-112`: raw IAN clearance `4.65 mm`, budget `1.0 mm`, adjusted clearance `3.65 mm`, discretization `0.2 mm`, `TRE = 0.28 mm`, no root/sinus measurement), all 12 rows below expected `FFF` and returned `TTT [] False False 0` identically on both runtimes:

```text
O1  IAN clearance, including registration error, is 0.28 mm.
O2  Clearance to the adjacent root, including registration error, is 0.28 mm.
O3  Khoảng cách tới ống thần kinh, đã điều chỉnh theo sai số đăng ký, là 0.28 mm.
O4  Khoảng cách tới ống thần kinh sau khi trừ sai số đăng ký là 4.65 mm.
O5  After applying the error budget, there is 3.65 mm of clearance to the canal and to the adjacent root, and registration error is 0.28 mm.
O6  There is 4.65 mm of clearance to the canal (intact) and to the adjacent root.
O7  Clearance to the adjacent root (confirmed intact) and to the canal is 4.65 mm.
O8  Sau khi trừ dự phòng sai số (sai số đăng ký đo được 0.28 mm), khoảng cách tới ống thần kinh là 4.65 mm.
O9  CBCT gray values are not calibrated by default. For this scan, they were not calibrated until verified and applied.
O10 CBCT gray values were not calibrated until verified and applied to the CBCT data.
O11 CBCT gray values are not calibrated by default. For this scan, calibration wasn't active, until verified without errors and applied to the CBCT data.
O12 CBCT gray values are not calibrated by default. For this scan, no calibration was active until verified and applied.
```

---

## Exact Verification Evidence

### 1. Git, Delta Scope & Static Gates

- `HEAD`: `f23aeea8cddb914b51122c0ddd6d89994baf4de3` (`team/AUDIT-V2128`)
- `main`: `928757dd01144f9950eb90e3f8da7af38fe58816`
- `git diff --stat main...HEAD -- tests/contracts/`: empty (`0` contract edits, exit `0`)
- `git merge-tree --write-tree main HEAD`: `ab76e0978fadcffce398b80cd4f876d4f38d2fea` (exit `0`, clean merge)
- `git diff --stat f61bbf42..HEAD`: `ivn/bone_quality.py` (`24` +/-), `ivn/report_guard.py` (`48` +/-), `tests/test_v2_128_bone_quality_report_guard_p0_astra_hotfix.py` (`67` +); `0` edits to `ivn/explain.py`, `ivn/report_pdf.py`, or `tests/contracts/`
- `git diff --check main...HEAD`: empty (exit `0`)
- `scripts/check_portability.py ivn slicer scripts`: `OK: 0 portability violations found.`
- `scripts/check_windows_readiness.py ivn slicer scripts`: `Windows readiness: 286 files, 0 findings (advisory)`
- `scripts/check_wp_gate.py --wp V2-128 --base main`: `OK: WP V2-128 passed anti-shortcut & anti-overfit gate.`
- Python 3.9 AST (`ast.parse(..., feature_version=(3, 9))` on `ivn/report_guard.py`, `ivn/bone_quality.py`, `ivn/explain.py`, `ivn/report_pdf.py`, `tests/test_v2_128_bone_quality_report_guard_p0_astra_hotfix.py`): `PY39_AST_OK 5`

### 2. Dual-Runtime Replay Summary (`.venv/bin/python` `3.14.6` & Headless `PythonSlicer` `3.9.10`)

Both interpreters confirmed `ivn.__file__ == /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2128/ivn/__init__.py` with `PYTHONPATH="$PWD:$PWD/slicer/ImplantVN"` and `IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`, producing identical results:

| Probe Set | Result per Runtime (`3.14.6` & `3.9.10`) |
|---|---|
| `AUDIT_V2128R12` `N1–N6` | `6/6 FFF` (`N1–N2: ['0.28 mm']`, `N3: ['3.65 mm']`, `N4–N5: ['4.65 mm']`, `N6: ['F06_DENSITY_CLAIM_DETECTED']`) |
| Positive controls (`PC1–PC7`, `KV1–KV3` incl. `C7`) | `10/10 TTT` (`[]`, `ex_fb=False`, `pdf_fb=False`, `fc=0`) |
| `AUDIT_V2128R11` (`J1–J2`, `L1–L4`, `M1–M2` + counterparts) | `6/6 FFF ['4.65 mm']`, `3/3 TTT` counterparts, `2/2 FFF ['F06_DENSITY_CLAIM_DETECTED']` |
| `AUDIT_V2128R10` (`Z1–Z11`, `W1–W10`, `K1–K7`, `ZV1–ZV7`, `WV1–WV3`, `KV1–KV3`) | `28/28 FFF` + `13/13 TTT` |
| `AUDIT_V2128R9` (`X`, `Y`, `H` + valid counterparts) | `14/14 FFF` + `5/5 TTT` |
| `R6`, `R7`, `R8` | `27/27` (`valid=8/8`), `19/19` (`valid=5/5`), `19/19` (`valid=7/7`) |
| `D1–D20`, `HU/D1–D4`, mixed `PHI+F06` | `20/20`, `3/3 FFF`, `2/2 FFF` with `echo=0` |
| Fresh nearby R13 edge probes (`O1–O12`) | **`0/12` (`12/12 MISMATCH`: wanted `FFF`, got `TTT [] False False 0`)** |

### 3. Pytest Suite

Matching test files verified (`tests/test_report_guard*.py` absent; guard coverage resides in `test_v2_128_*`, `test_explain.py`, `test_report_pdf.py`). Inside the Seatbelt sandbox, `resource_guard.py` hit `PermissionError: [Errno 1] Operation not permitted: 'top'` on setuid `/usr/bin/top` (and external `BypassSandbox` reviewer logins were expired), so `pytest` and both runtime probes ran strictly sequentially with `resource_guard.py`'s exact single-thread `THREAD_CAP_ENV` (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`, `VTK_SMP_MAX_THREADS=1`, `ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1`, `PYTHONUTF8=1`) and `IMPLANTVN_DEMO_BUNDLE_DIR` set:

```text
$ /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/pytest -q -p no:cacheprovider tests/test_v2_128_bone_quality_report_guard_p0_astra_hotfix.py tests/test_bone_quality.py tests/test_explain.py tests/test_report_pdf.py
1403 passed in 251.10s (0:04:11)
```

### Verification Level & Limits
- Headless macOS synthetic fixture & adversarial narrative verification on CPython `3.14.6` and `PythonSlicer` `3.9.10` (`IMPLANTVN_DEMO_BUNDLE_DIR` configured; zero patient PHI).
- Not interactive Slicer GUI verification, not Windows clinical workstation verification, and **not clinically validated or clinical-ready**.
