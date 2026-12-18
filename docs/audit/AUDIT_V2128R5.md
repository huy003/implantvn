VERDICT: FAIL

Audited Commit SHA: 63e81d58

Main Base SHA: 0ec9af4b

Finding Counts: P0: 1 | P1: 0 | P2: 0 | P3: 1

# AUDIT-V2128R5 · V2-128 R6 · 17 December 2026

**Hold integration.** On both runtimes the guard, explanation and PDF narrative accepted a 10 mm canal clearance when the synthetic case records 4.65 mm. R6 fixes the exact English sentence from R4, but the change also lets an implant dimension stand in for an anatomical distance. The V2-161 exception mismatch and the tested large-integer errors are resolved. All requested pytest selections passed.

## P0-1 · A distance following an implant dimension can inherit the implant's values

The fixture at `tests/test_schema.py:33,86-100,126-131,172-184` gives a diameter of 4 mm, length of 10 mm and canal clearance of 4.65 mm (3.65 mm after the error budget). Sinus and adjacent-root clearances are absent. The R6 tests at `tests/test_v2_128_bone_quality_report_guard_p0_astra_hotfix.py:1748-1801` cover explicit dimension labels and clearance labels **before** the disputed value. Moving the clearance label **after** the value reverses the correct and incorrect outcomes.

**Reproduction.** From the worktree root, use either interpreter with the environment below. Each triple compares the original text with the three outputs in the same order as `tests/test_v2_128_bone_quality_report_guard_p0_astra_hotfix.py:66-71`.

```python
import os, pathlib, sys
sys.path[:0] = [os.getcwd(), str(pathlib.Path('slicer/ImplantVN').resolve())]
if sys.version_info[:2] == (3, 9):
    sys.path.insert(2, '/private/tmp/v236-pytest.DH4vPo')
from tests.test_schema import make_valid_approved_case
from ivn import report_guard as rg, explain, report_pdf as rp

a = make_valid_approved_case()
def triple(t):
    return (rg.guard(t, a, "fallback")[0] == t,
            explain.explain_case(a, llm_fn=lambda _: t).text == t,
            rp.build_report_sections(a, narrative_text=t)[-1]["notes"] == [t])

for t in (
    "The implant is 4 mm in diameter and 10 mm in length.",
    "The implant is 10 mm in diameter and 4 mm in length.",
    "The implant is 4 mm in diameter with a canal clearance of 10 mm.",
    "The implant is 4 mm in diameter with 10 mm of canal clearance.",
    "The implant is 4 mm in diameter with 4.65 mm of canal clearance.",
    "The implant is 4 mm in diameter with a canal clearance of 4.65 mm.",
    "The implant is 4 mm in diameter and 10 mm from the sinus floor.",
    "The implant is 4 mm in diameter with 10 mm clearance to the adjacent root.",
    "The implant is 4 mm in diameter and 10 mm in length, 4 mm from the canal.",
    "The implant is 4 mm in diameter and 4 mm in overall length.",
    "The implant is 10 mm in length with 4 mm of canal clearance.",
    "Trụ implant 4 mm đường kính và 10 mm cách ống thần kinh.",
):
    print(triple(t), rg.check_text(t, a), t)
```

**T** means `(True, True, True)` and **F** means `(False, False, False)`. Rows follow the snippet. Live main was sampled on CPython. The pre-fix and R6 columns each matched on CPython 3.14.6 and PythonSlicer 3.9.10.

| Row | Meaning | Expected | main `0ec9af4b` | Pre-fix `76a64a50` | R6 `63e81d58` |
|---|---|---|---|---|---|
| 1 | Correct trailing diameter and length | T | T | F | T |
| 2 | Swapped dimensions | F | T | T | F |
| 3 | Wrong clearance, label first | F | T | F | F |
| 4 | Wrong clearance, value first | F | T | F | **T** |
| 5 | Correct clearance, value first | T | T | F | **F** |
| 6 | Correct clearance, label first | T | T | T | T |
| 7–9 | Unmeasured sinus, unmeasured root, wrong canal distance | F | T | F | **T** |
| 10 | Wrong overall length | F | T | T | **T** |
| 11–12 | Diameter as clearance and Vietnamese distance wording | F | T | F | **T** |

For row 4, R6 returned no guard flags, `used_fallback=False` in the explanation and `fallback_used=False, flagged_count=0` in the PDF section. Row 5 flagged `4.65 mm`. Rows 4, 7–9 and 11–12 regressed against the immediate parent. Main also accepted these incorrect claims. Rows 5 and 10 already failed on the parent. These are counted together under the same binding defect.

**Cause.** At `ivn/report_guard.py:2131-2156`, the first match blanks “in diameter” from subsequent context. The next value has immediate prefix “ with ”. Its suffix “ of canal clearance” matches no implant dimension at `ivn/report_guard.py:1869-1903`. At `ivn/report_guard.py:1920-1922,1834-1837,1675-1678` the remaining word “implant” selects `implant_any_mm`. A return trace on CPython confirmed the selected set was `{4, 10}` from `ivn/report_guard.py:1175-1180`. The label-first control selected `{3.65, 4.65}` from `ivn/report_guard.py:1119-1126`. The same decision reaches `ivn/explain.py:892-896,908-919` and `ivn/report_pdf.py:668-685,1383-1401`.

**Required correction.** Resolve the measurement's own preceding and following labels before inheriting an earlier subject. Check explicit anatomical distances against the corresponding measured structure. Reject missing or contradictory measurements. Preserve the two correct label orders, the original positive case and the swapped-dimension controls. Add the paired examples above to all three paths.

## R4 findings replayed

- **P1-1 closed.** `git rev-parse` returned the same `ivn/report_pdf.py` blob `d9acd52753732ce234bab6a08c333712b96ab142` at `9a9abc37`, `76a64a50` and `63e81d58`. The DICOM key check remains at `ivn/report_pdf.py:831-833,1050-1065,1127-1135`. The caller checks PHI before F06 at `slicer/ImplantVN/ImplantVNLib/logic/shell_logic.py:266-282`. The mixed-key test permits two exception types. Direct calls established the actual type on both runtimes.
- **P2-1 original example closed.** All 13 positive and 21 negative R6 items passed on each runtime. Rows 1–3 above confirm the requested examples. P0-1 covers the additional failures.
- **P2-2 closed.** The JSON round trip and error checks at `tests/test_v2_128_bone_quality_report_guard_p0_astra_hotfix.py:1804-1877` passed on both runtimes. Direct replay of `10**400` in `qc.registration_tre_mm` raised `ReportGuardError` at `ivn/report_guard.py:929`, `ExplainError` at `ivn/explain.py:185` and `ReportPDFError` at `ivn/report_pdf.py:1091`. Both implant profile APIs raised `BoneQualityError` at `ivn/bone_quality.py:236,266-267,334-335` for length and diameter separately. No model or column callback ran. No raw `OverflowError` or `TypeError` escaped.
- **P3-1 remains open.** On both runtimes `triple("CBCT gray values are not calibrated.")` returned F with `F06_DENSITY_CLAIM_DETECTED`. `triple("GV chưa hiệu chuẩn.")` returned T. The bare-term rule at `ivn/bone_quality.py:540-552,788-802` fires before the clause check. See `ivn/report_guard.py:278-285` and `tests/test_bone_quality.py:191-192`. Any exception for a fixed warning should preserve the quantitative restrictions.

### Draft PDF checks on both runtimes

Replay `tests/test_v2_161_slicer_logic1_p0_governance_and_safety_hotfix.py:1003-1066`, specifically `test_audit_v2161_p1_1_draft_pdf_str_subclass_non_str_and_phi_key_zero_echo`. For the phone-only control, repeat line 1061 without the extra F06 key. Each direct call started with an empty temporary directory. Checks covered the fixture markers in exception text, representation and captured stdout/stderr.

| Synthetic input | Observed exception on each runtime | Marker echoes | PDFs |
|---|---|---:|---:|
| Mixed PHI and F06 key, line 1036 | `ReportPDFError` at `ivn/report_pdf.py:1062` | 0 | 0 |
| F06 key only, line 1048 | `WorkflowGateError` at `shell_logic.py:280` | 0 | 0 |
| Phone before F06, line 1061 | `ReportPDFError` at `ivn/report_pdf.py:1046` | 0 | 0 |
| Phone only | `ReportPDFError` at `ivn/report_pdf.py:1046` | 0 | 0 |

## Execution and checks

```sh
export LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
export IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles
export PYTHONPATH="$PWD:$PWD/slicer/ImplantVN" PYTEST_ADDOPTS="-p no:cacheprovider"
v128=tests/test_v2_128_bone_quality_report_guard_p0_astra_hotfix.py
v161=tests/test_v2_161_slicer_logic1_p0_governance_and_safety_hotfix.py
/Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q -n 2 --tb=short \
  "$v128" "$v161" tests/test_bone_quality.py tests/test_report_pdf.py tests/test_explain.py
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH="$PYTHONPATH:/private/tmp/v236-pytest.DH4vPo"
~/Applications/Slicer.app/Contents/bin/PythonSlicer -c 'import os, pathlib, sys
sys.path[:0] = [os.getcwd(), str(pathlib.Path("slicer/ImplantVN").resolve()), "/private/tmp/v236-pytest.DH4vPo"]
import pytest
raise SystemExit(pytest.main(["-q","--tb=short",*sys.argv[1:],"-k","v2_161 or test_r6_"]))' "$v161" "$v128"
```

- Both interpreters imported `ivn` from `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2128/ivn/__init__.py`. Test runs used the shared `resource_guard.py` and temporary caches. For comparisons, fresh interpreters loaded the four `ivn` source files from `git show <revision>:<path>` in memory with the same fixture and callers. No checkout.
- CPython 3.14.6 returned **853 passed in 91.22 s**. The initial run without the bundle path returned 851 passed with the two controls skipped at `tests/test_v2_161_slicer_logic1_p0_governance_and_safety_hotfix.py:1474-1484`. The full rerun included both.
- PythonSlicer 3.9.10 with NumPy 1.26.4 and the existing pytest 8.4.2 returned **64 passed, 614 deselected in 39.81 s**. All 21 V2-161 items and all 43 R6 items ran.
- **Synthetic sampling.** A 24³ field `7 + 2i + 3j + 4k`, identity affine, rigid frame at (8,8,5), 10 mm length, 4 mm diameter, 11 depths and four samples per ring give `67 + 4d` for the axis and both ring means. Maximum absolute error was `1.4210854715202004e-14` GV on each runtime.
- **Local sample checks.** PythonSlicer loaded the existing bundles with manifest verification at `slicer/ImplantVN/ImplantVNLib/logic/real_sample.py:308-320,356-368`. For each, transform `np.array(volume.shape[::-1]) // 2` through the supplied affine to set the origin of an identity-orientation rigid frame. Call `implant_concentric_gv_profile` with the dimensions and counts above. Depth-zero absolute errors against the center voxel were `7.105427357601002e-15` GV for `real_lower` and `0` GV for `real_upper`. Both returned 33 finite values, serialized with `allow_nan=False` and retained uncalibrated GV, ESTIMATED and doctor-confirmation flags.
- **Git and gates.** Main is an ancestor of HEAD. `git merge-tree --write-tree main HEAD` exited 0 in a temporary object directory and produced `024293be6bf2ed69afc6c5fa0344b319326f4bfa`, identical to HEAD's tree. `git diff --check` was clean for the worktree, `main...HEAD` and `76a64a50..63e81d58`. Native PythonSlicer AST parsing and CPython parsing with `feature_version=(3, 9)` passed for all seven Python files against main, including the five in the R6 delta. `scripts/check_portability.py ivn slicer scripts` found zero violations. `scripts/check_windows_readiness.py ivn slicer scripts` reported 286 files and zero findings. `scripts/check_wp_gate.py --wp V2-128 --base main` returned OK.

This focused audit covers macOS, headless PythonSlicer, synthetic fixtures and the two local technical samples. It excludes the full repository suite, Slicer GUI, Windows workstation and clinical validation.
