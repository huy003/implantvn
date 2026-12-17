VERDICT: FAIL

Audited Commit SHA: f94461eb

Main Base SHA: 98bf9230

Finding Counts: P0: 1 | P1: 0 | P2: 0 | P3: 1

# AUDIT-V2128R6 · V2-128 R7 · 17 December 2026

All 12 R5 examples now pass. **Three of 15 additional probes still let unsupported claims through all three report paths on both runtimes.** They share one R7 parsing defect. The P3 count carries forward the unchanged warning issue from R5.

## P0-1 · Punctuation cuts off targets and budget qualifiers after a measurement

The synthetic case at `tests/test_schema.py:33,63,80-112,126-131,172-184` has a 4 × 10 mm implant, 4.65 mm canal clearance and 3.65 mm after the 1 mm error budget. It has no sinus or adjacent-root clearance. In rows 17 and 19 below, the guard allows the canal value to describe all three structures. In row 21, it allows the raw value as the adjusted clearance, overstating it by 1 mm.

| Row | Expected | R7 guard / explanation / PDF on each runtime | Reason |
|---|---|---|---|
| 17, 19 | F | TTT | EN and VI lists lose the sinus and root after the comma |
| 18, 23 | F | FFF | The preceding list and the trailing pair joined by “and” reject the unsupported claim |
| 20 | T | TTT | Correct adjusted IAN distance |
| 21 | F | TTT | Parenthesized budget qualifier ignored |

On each false accept, `check_text` returned `[]`, the explanation had `used_fallback=False` and the PDF narrative had `fallback_used=False, flagged_count=0`. In a separate CPython comparison using the same fixture and loading only `ivn/report_guard.py` from `git show <rev>:ivn/report_guard.py` in memory, rows 17, 19 and 21 each passed through on live main `98bf9230`, were rejected at `f706de6a` and passed through again at `f94461eb`. The R7 regression is relative to the immediate parent.

**Cause.** `ivn/report_guard.py:1890,2039-2067` stops at the first comma or opening parenthesis before looking for coordinated structures. The parenthesis branch at `ivn/report_guard.py:2078-2084` only handles a parenthesis immediately after the unit. At `ivn/report_guard.py:2106-2124,2013-2018`, all three truncated phrases resolve to `clearance:canal`. Direct calls to `_match_trailing_mm_label` returned allowed values `{3.65, 4.65}` with consumed lengths 26, 19 and 17 respectively. The ordinary canal set includes both values at `ivn/report_guard.py:1121-1124`. The omitted structures never reach the intersection at `ivn/report_guard.py:1528-1545`, and row 21 misses the adjusted-only branch at `ivn/report_guard.py:2014-2015`. The result propagates through `ivn/report_guard.py:2251-2252,2450-2466,2558-2560`, `ivn/explain.py:892-896,908-919` and `ivn/report_pdf.py:668-685,1383-1401`.

**Required correction.** Keep coordinated anatomy lists and same-value parenthetical qualifiers attached to their measurement. Intersect all named targets and require the adjusted value when the qualifier applies. Preserve boundaries before a new independent measurement, including the separate parenthesized number at `tests/test_v2_128_bone_quality_report_guard_p0_astra_hotfix.py:1910,1933`. Add the failing rows and controls to all three paths.

## Deterministic replay

Run from the worktree root with each interpreter below. Use the following Python block as the `-c` argument. Rows 1–12 come directly from `docs/audit/AUDIT_V2128R5.md:33-63`. A 1 means the original text should survive. Each output letter compares the original with the guard, explanation and PDF notes in that order.

```python
import ast, os, pathlib, sys
sys.path[:0] = [os.getcwd(), str(pathlib.Path("slicer/ImplantVN").resolve())]
if sys.version_info[:2] == (3, 9):
    sys.path.insert(2, "/private/tmp/v236-pytest.DH4vPo")  # existing local pytest support
from tests.test_schema import make_valid_approved_case
from ivn import report_guard as rg, explain, report_pdf as rp

a = make_valid_approved_case()
lines = pathlib.Path("docs/audit/AUDIT_V2128R5.md").read_text(encoding="utf8").splitlines()
base = ast.literal_eval("(" + " ".join(lines[33:45]) + ")")
assert len(base) == 12
cases = list(zip([1,0,0,0,1,1,0,0,0,0,0,0], base)) + [
    (1, "Implant length is 10 mm, diameter is 4 mm and IAN clearance is 4.65 mm."),  # 13
    (0, "Implant length is 10 mm, diameter is 4 mm and IAN clearance is 10 mm."),  # 14
    (1, "Trụ implant dài 10 mm, đường kính 4 mm và cách ống thần kinh 4.65 mm."),  # 15
    (0, "Trụ implant dài 10 mm, đường kính 4 mm và cách chân răng kế cận 4.65 mm."),  # 16
    (0, "The implant is 4 mm in diameter with 4.65 mm of clearance to the canal, sinus floor and adjacent root."),  # 17
    (0, "Trụ implant 4 mm đường kính, cách ống thần kinh, đáy xoang và chân răng kế cận 4.65 mm."),  # 18
    (0, "Trụ implant 4 mm đường kính và 4.65 mm cách ống thần kinh, đáy xoang và chân răng kế cận."),  # 19
    (1, "The implant is 10 mm in length with 3.65 mm of IAN clearance (after error budget)."),  # 20
    (0, "The implant is 10 mm in length with 4.65 mm of IAN clearance (after error budget)."),  # 21
    (1, "Trụ implant đường kính 4 mm, khoảng cách tới ống thần kinh sau trừ dự phòng sai số là 3.65 mm."),  # 22
    (0, "The implant is 4 mm in diameter with 4.65 mm of clearance to the canal and the sinus floor."),  # 23
    (1, "Implant diameter is 4 mm, ridge width is 4.1 mm and TRE is 0.28 mm."),  # 24
    (0, "Trụ implant 10 mm chiều dài, 4.1 mm bề rộng sống hàm và 4 mm thành xương."),  # 25
    (0, "The implant is 10 mm long with 1.5 mm of buccal wall and 4.1 mm of TRE."),  # 26
    (0, "Trụ implant đường kính 4 mm, chiều dài 10 mm và bề rộng sống hàm 10 mm."),  # 27
]
for i, (want, t) in enumerate(cases, 1):
    g = rg.guard(t, a, "fallback")
    ex = explain.explain_case(a, llm_fn=lambda _: t)
    pdf = rp.build_report_sections(a, narrative_text=t)[-1]
    got = (g[0] == t, ex.text == t, pdf["notes"] == [t])
    print(i, want, "".join("T" if x else "F" for x in got), rg.check_text(t, a),
          ex.used_fallback, pdf["fallback_used"], pdf["flagged_count"])
    if i in (17, 19, 20, 21, 23):
        print(rg._match_trailing_mm_label(t.rsplit(" mm", 1)[1], rg._extract_case_buckets(a)))
```

Both interpreters returned TTT for rows **1, 5, 6, 13, 15, 17, 19, 20, 21, 22, 24** and FFF for every other row. Only **17, 19, 21** differed from expectation. Each runtime passed 24/27 rows.

## Verification and limits

- `git diff f706de6a..f94461eb` touched only the guard, its V2-128 test file and the DONE note. The focused replay used macOS CPython 3.14.6 and headless PythonSlicer 3.9.10. Both imported `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2128/ivn/__init__.py` and parsed `ivn/report_guard.py` with `ast.parse(..., feature_version=(3, 9))`.
- The following targeted run returned **764 passed in 75.15s**. The same resource guard and environment wrapped the two probe runs.

```sh
export LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD:$PWD/slicer/ImplantVN" PYTEST_ADDOPTS="-p no:cacheprovider"
py=/Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python
slicerpy="$HOME/Applications/Slicer.app/Contents/bin/PythonSlicer"
python3 ~/Desktop/implant/orchestrator-poc/ivn_team/resource_guard.py --kind python --wait -- \
  "$py" -m pytest -q -n 2 --tb=short \
  tests/test_v2_128_bone_quality_report_guard_p0_astra_hotfix.py tests/test_report_pdf.py tests/test_explain.py
```

- `git merge-tree --write-tree main HEAD` exited 0 with tree `807db935a85d4faecb8e50396c9cad089edb0cf3` in a temporary object directory. Merge base was `0ec9af4b`. `git diff --check` was clean for the worktree, `main..HEAD`, `main...HEAD` and `f706de6a..HEAD`.
- `scripts/check_portability.py ivn slicer scripts` found 0 violations. `scripts/check_windows_readiness.py ivn slicer scripts` reported 286 files and 0 findings. `scripts/check_wp_gate.py --wp V2-128 --base main` returned OK.
- **P3-1 carried forward only.** The English uncalibrated-GV warning issue at `docs/audit/AUDIT_V2128R5.md:75` remains outside the delta. Its rule at `ivn/bone_quality.py:540-552,788-802` is unchanged. This audit used synthetic text and did not repeat the R5 sample checks, broader suites or clinical validation.
