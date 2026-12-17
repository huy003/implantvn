VERDICT: PASS
Audited Commit SHA: b3859730
Main Base SHA: c3d556a3
Finding Counts: P0: 0 | P1: 0 | P2: 0 | P3: 1

# AUDIT-V2128R14 · V2-128 R15 Final Opposite-Model Sign-Off · 17 December 2026

**Sign-off granted for merge (`VERDICT: PASS`).** Commit `b3859730` (`V2-128 R15`) cleanly and structurally closes all 12 `AUDIT_V2128R13.md` rows (`O1–O12` -> `12/12 FFF`), retains all 6 `AUDIT_V2128R12.md` closures (`N1–N6` -> `6/6 FFF`) and all 10 positive controls (`PC1–PC7` + `KV1–KV3` including `C7` -> `10/10 TTT`), passes every R6–R11 / `D1–D20` / `HU/D1–D4` / mixed `PHI+F06` zero-echo replay identically on both shared CPython `3.14.6` and headless `PythonSlicer` `3.9.10`, exhibits **0 regressions** against `772a09ff`, `66a1b054`, and `f23aeea8`, and passes **`1,458 passed, 0 failed`** in the 4-file `V2-128` pytest suite with `0` edits to `tests/contracts/`, `ivn/explain.py`, or `ivn/report_pdf.py`.

---

## 1. Git, Delta Scope & Static Gates

- `HEAD` (`team/AUDIT-V2128`): `b3859730ab291dab73697d00b5aae761ea4445b9` (`b3859730`)
- `main`: `c3d556a3d78fcb4d9421d90e23be278744639a00` (`c3d556a3`)
- `git diff --stat main...HEAD -- tests/contracts/`: empty (`0` contract edits, exit `0`)
- `git merge-tree --write-tree main HEAD`: `1079e5ba8175e38c7c585a9055f2fbfb4fecba33` (exit `0`, clean merge)
- `git diff --stat d13f073e..HEAD` (R15 delta scope):
  - `ivn/bone_quality.py`: `118` (`+110 / -8`)
  - `ivn/report_guard.py`: `335` (`+266 / -69`)
  - `tests/test_v2_128_bone_quality_report_guard_p0_astra_hotfix.py`: `150` (`+150 / -0`)
  - `0` edits to `tests/contracts/`, `ivn/explain.py`, or `ivn/report_pdf.py`
- `git diff --check main...HEAD`: empty (exit `0`)
- `scripts/check_portability.py ivn slicer scripts`: `OK: 0 portability violations found.`
- `scripts/check_windows_readiness.py ivn slicer scripts`: `Windows readiness: 286 files, 0 findings (advisory)`
- `scripts/check_wp_gate.py --wp V2-128 --base main`: `OK: WP V2-128 passed anti-shortcut & anti-overfit gate.`
- Python 3.9 AST (`ast.parse(..., feature_version=(3, 9))` on `ivn/report_guard.py`, `ivn/bone_quality.py`, `ivn/explain.py`, `ivn/report_pdf.py`, `tests/test_v2_128_bone_quality_report_guard_p0_astra_hotfix.py`): `PY39_AST_OK 5`

---

## 2. Structural Bilingual Mechanism Verification (`d13f073e..b3859730`)

1. **EN+VI TRE clause separation & subtraction (`ivn/report_guard.py:900-987,1812-1947`; closes `O1–O4`):**
   - `_is_tre_independent_metric_in_span` replaces `_COORD_CONJ_RE` comma splitting with real clause-boundary verification (`_TRE_CLAUSE_SEP_RE`), rejecting modifier leads (`_TRE_MODIFIER_LEAD_RE`, EN+VI) and closing appositive commas/dashes (`_TRE_CLOSING_APPOSITIVE_RE`) and requiring any earlier clearance/anatomy clause in `prev_part` to be closed by a numeric value, unmeasured status, or independent predicate after its distance head before `tre_end` can win.
   - `_TRE_ADJUSTMENT_RE` / `_PURE_TRE_ADJUSTMENT_RE` / `_CTX_PRE_BUDGET_RE` now cover Vietnamese TRE subtraction and pre-subtraction (`sai số đăng ký`, `sai số khớp`, `TRE` with `_TRE_ADJ_VERB_VI` and `_PARAM_POST_DESCRIPTION_VI`), routing post-TRE Vietnamese clearance claims (`O4`) to `after_budget` (`{3.65}`) while keeping pre-subtraction `4.65 mm` and independent TRE clauses (`0.28 mm`) valid.
2. **Non-discarding trailing anatomy chains & transparent descriptive parentheticals (`ivn/report_guard.py:3201-3222,3322-3373,3449-3465,3611-3636`; closes `O5–O6`):**
   - `_scan_trailing_anat_chain` commits accumulated `chain_anats` (`break` rather than `return None`) when a comma/semicolon conjunction introduces a short independent metric/status clause (`, and registration error is 0.28 mm`), while still aborting atomically on shared plural unmeasured clauses (`; the sinus floor, and the adjacent root were not measured` -> `TTT`).
   - `_extend_trailing_qualifiers`, `_match_trailing_mm_label`, and `_is_valid_after_trailing_item` transparently scan past non-boundary descriptive/FDI parentheticals (`(intact)`, `(confirmed intact)`, `(R46, intact)`, `(nguyên vẹn)`) without missing either a following coordinated target (`O6`) or an immediately following disqualifying predicate (`(intact) was not measured` -> `TTT`).
3. **Subjectless clinical participle & Vietnamese measured-TRE asides (`ivn/report_guard.py:908-919,2420-2521`; closes `O7–O8`):**
   - `_PAREN_CLAUSE_BOUNDARY_PREDICATE_RE` restricts unconditional parenthetical clause breaks to finite verbs, procedural nouns, and explicit exclusions/deferrals (`excluded`, `deferred`, `bỏ qua`, `loại trừ`), letting subjectless clinical participles/adjectives (`(confirmed intact)`, `(verified safe)`, `(evaluated intact)`, `(đã xác nhận nguyên vẹn)`) preserve enclosing coordinated targets unless carrying their own anatomical subject.
   - `_LABELED_PARAM_ASIDE_PART_RE` incorporates `_PARAM_PRE_DESCRIPTION_VI`, `_PARAM_POST_DESCRIPTION_VI`, and `_PARAM_POST_DESCRIPTION_EN`, preserving leading `after_budget` qualifiers across Vietnamese and passive English parameter asides (`(sai số đăng ký đo được 0.28 mm)`, `(registration error was measured at 0.28 mm)`).
4. **Whole-sentence EN+VI F06 temporal reversal (`ivn/bone_quality.py:655-716,908-951,989-1024`; closes `O9–O12`):**
   - `_has_temporal_reversal_calibration_claim` evaluates full clauses before comma splitting across EN (`until`, `till`, `and [adverb] is/are/was/were/has/have/had`) and VI (`[cho] tới/đến khi`, `và [sau đó/tiếp theo/độc lập] đã/được`) temporal pivots with error-modifier stripping (`_strip_en_no_error_modifiers`, `_strip_vi_no_error_modifiers`) and non-calibration subject filtering (`plan`, `implant`, `guide`, `kế hoạch`, `máng`...).
   - `_has_unnegated_en_calibration_fwd` also evaluates `preds[1:]` temporal restarts even when pre-noun negation (`no calibration`) negated the first predicate (`O12`).

---

## 3. Dual-Runtime Replay Evidence (`.venv/bin/python` `3.14.6` & Headless `PythonSlicer` `3.9.10`)

Both interpreters confirmed `ivn.__file__ == /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2128/ivn/__init__.py` under single-thread `THREAD_CAP_ENV`, `PYTHONPATH="$PWD:$PWD/slicer/ImplantVN"`, and `IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`, producing bit-for-bit identical results across `report_guard.guard`, `explain.explain_case`, and `report_pdf.build_report_sections`:

| Probe Suite | CPython `3.14.6` | Headless `PythonSlicer` `3.9.10` | Exact Breakdown |
|---|---|---|---|
| `AUDIT_V2128R13` `O1–O12` | **`12/12 FFF`** | **`12/12 FFF`** | `O1–O3: ['0.28 mm']`, `O4: ['4.65 mm']`, `O5: ['3.65 mm']`, `O6–O8: ['4.65 mm']`, `O9–O12: ['F06_DENSITY_CLAIM_DETECTED']` |
| `AUDIT_V2128R12` `N1–N6` | **`6/6 FFF`** | **`6/6 FFF`** | `N1–N2: ['0.28 mm']`, `N3: ['3.65 mm']`, `N4–N5: ['4.65 mm']`, `N6: ['F06_DENSITY_CLAIM_DETECTED']` |
| Positive controls `PC1–PC7` + `KV1–KV3` (incl. `C7`) | **`10/10 TTT`** | **`10/10 TTT`** | `flags=[]`, `ex.used_fallback=False`, `pdf["fallback_used"]=False`, `flagged_count=0` |
| `AUDIT_V2128R11` (`J1–J2`, `L1–L4`, `M1–M2` + counterparts) | `8/8 FFF` + `3/3 TTT` | `8/8 FFF` + `3/3 TTT` | `J1–J2, L1–L4: ['4.65 mm']`; `M1–M2: ['F06_DENSITY_CLAIM_DETECTED']` |
| `AUDIT_V2128R10` (`Z`, `W`, `K` + `ZV`, `WV`, `KV`) | `28/28 FFF` + `13/13 TTT` | `28/28 FFF` + `13/13 TTT` | Includes `ZV6–ZV7` (`3.65 mm` FDI controls) and `KV1–KV3` |
| `AUDIT_V2128R9` (`X`, `Y`, `H` + valid counterparts) | `14/14 FFF` + `5/5 TTT` | `14/14 FFF` + `5/5 TTT` | All nested `[TRE 0.28 mm]`, `;`, and F06 cross-sentence probes closed |
| `R6`, `R7`, `R8` | `27/27`, `19/19`, `19/19` | `27/27`, `19/19`, `19/19` | Valid controls `8/8`, `5/5`, `7/7` preserved |
| `D1–D20`, `HU/D1–D4`, mixed `PHI+F06` | `20/20`, `3/3 FFF`, `2/2 FFF` (`echo=0`) | `20/20`, `3/3 FFF`, `2/2 FFF` (`echo=0`) | Zero synthetic identifier echo in flags, guard, explain, or PDF |
| Historical diff vs `772a09ff` | **`0` regressions** (`+19` fixed) | **`0` regressions** (`+19` fixed) | Every row passing at `772a09ff` still passes at `b3859730` |
| Historical diff vs `66a1b054` | **`0` regressions** (`+18` fixed) | **`0` regressions** (`+18` fixed) | Every row passing at `66a1b054` still passes at `b3859730` |
| Historical diff vs `f23aeea8` | **`0` regressions** (`+12` fixed: `O1–O12`) | **`0` regressions** (`+12` fixed: `O1–O12`) | Pure strict improvement over `f23aeea8` |
| Fresh R14 bilingual clinical stress probes (`72` probes) | `68/72` exact (`3` fail-closed, `1` exotic `P3`) | `68/72` exact (`3` fail-closed, `1` exotic `P3`) | `0` realistic clinical P0/P1 escapes across EN+VI narratives |

---

## 4. Sequential Single-Thread Pytest Suite

```text
$ LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VTK_SMP_MAX_THREADS=1 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1 PYTHONPATH="$PWD:$PWD/slicer/ImplantVN" IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/pytest -q -p no:cacheprovider tests/test_v2_128_bone_quality_report_guard_p0_astra_hotfix.py tests/test_bone_quality.py tests/test_explain.py tests/test_report_pdf.py
1458 passed in 261.98s (0:04:21)
```

---

## 5. Informational Note (`P3`, Non-Blocking)

- **P3-1 · Exotic discontinuous/comma-spliced regex parser boundaries (informational, non-blocking).** Because `ivn/report_guard.py` and `ivn/bone_quality.py` use bounded deterministic regex/stack heuristics rather than a full constituent parser:
  1. Splitting both a passive measurement verb-preposition frame (`is measured ... at`) and a circumpositional idiom (`taking <TRE> into account`) around commas while quoting the exact case `tre_mm` (`"IAN clearance is measured, taking registration error into account, at 0.28 mm."`) allows `prev_part` (`"IAN clearance is measured"`) to satisfy `_STRICT_INDEPENDENT_ANAT_PREDICATE_RE` while avoiding `_TRE_MODIFIER_LEAD_RE` and `_TRE_CLOSING_APPOSITIVE_RE` (standard clinical phrasings `"IAN clearance, taking registration error into account, is 0.28 mm."` and `"IAN clearance is measured, accounting for / considering / factoring in registration error, at 0.28 mm."` are all blocked `FFF ['0.28 mm']`).
  2. Multi-clause comma splices that place a second comma-delimited post-budget modifier immediately after a coordinated repeat of the same clearance noun (`"IAN clearance before subtracting registration error is 4.65 mm, and IAN clearance, adjusted for registration error, is 3.65 mm."`) or passive `"until further verification is performed"` conservatively fail closed (`FFF`) to the deterministic report template (semicolon separation passes `TTT`). Neither affects realistic clinical safety gates or blocks integration.

---

## Verification Level & Limits

- **Verification level:** Headless macOS synthetic fixture and adversarial bilingual narrative verification on shared CPython `3.14.6` and `PythonSlicer` `3.9.10` (`IMPLANTVN_DEMO_BUNDLE_DIR` configured; zero patient PHI).
- **Limits:** Not interactive 3D Slicer GUI verification, not Windows clinical workstation verification, and **not clinically validated or clinical-ready**.
