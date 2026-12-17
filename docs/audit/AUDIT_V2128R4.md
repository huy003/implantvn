VERDICT: FAIL

Audited Commit SHA: 9a9abc37

Main Base SHA: 0ec9af4b

Finding Counts: P0: 0 | P1: 1 | P2: 2 | P3: 1

# AUDIT-V2128R4 · V2-128 R5 · 17 December 2026

**Hold integration.** All 178 regression tests for the six R3 findings passed on both runtimes. The simulated merge is conflict-free, but one existing V2-161 test on live `main` fails with R5 loaded. The failure is a change in the exception raised by draft PDF export. Both versions rejected the input and wrote zero PDFs. The blocker is the failing integration test under AGENTS.md §2.3.

## Revisions and scope

- `team/AUDIT-V2128` at `9a9abc37720e065f9b22875f110efefd86922994`. Live `main` at `0ec9af4bcec5743b552663f9aef3db1730059606`. The common ancestor for the three-dot diff is `bcc5efe2e7a643a41a9d611b21b47b09343ca625`.
- `git diff main...HEAD -- ivn/ slicer/ scripts/` SHA-256 `c924849eef75b23ab54935f4e6b31473bac29dcee70a53d9bc1f24c6aa872b97`. The four changed runtime files are `ivn/bone_quality.py`, `ivn/explain.py`, `ivn/report_guard.py` and `ivn/report_pdf.py`. No change to Slicer, scripts, dependency manifests or `ivn/phi_f06_guard.py`. The latter calls into bone quality at `ivn/phi_f06_guard.py:379-388`, so its behavior still requires testing.
- `git merge-tree --write-tree main HEAD` exited 0 and produced `87c5f36188c28e596bbf93174e469cded5e962bf`. Used a temporary object directory with the repository object store as an alternate. The simulated tree differs from main in precisely those four runtime files under the requested paths. No checkout or merge.
- Reviewed `docs/audit/AUDIT_V2128R3.md` and `outputs/agent_mailbox/to_claude/V2-128_DONE.md`. The latter records the implementation's earlier baseline. All results below were measured afresh.

## Findings

### P1-1 · Live V2-161 draft export raises a different exception

**Locations.** On main, `tests/test_v2_161_slicer_logic1_p0_governance_and_safety_hotfix.py:1003,1034-1042,1044-1053` and `slicer/ImplantVN/ImplantVNLib/logic/shell_logic.py:266-282`. On R5, `ivn/report_pdf.py:831-833,1050-1065,1127-1135`.

The main caller checks sections at line 270 before its translation of a bone-quality error to `WorkflowGateError`. R5 checks DICOM identifiers in section keys at that earlier step. The synthetic key fixture now raises `ReportPDFError` at line 1062. The test expects `WorkflowGateError` at line 1034 and separately expects `ReportPDFError` at line 1046. The new exception text was generic. No patient data or draft was emitted in the reproducer.

| Isolated test, fresh processes | Main alone | Main with four R5 modules |
|---|---|---|
| CPython 3.14.6 | 1 passed, 0 PDFs | 1 failed at line 1035, 0 PDFs |
| PythonSlicer 3.9.10 | 1 passed, 0 PDFs | 1 failed at line 1035, 0 PDFs |

**Deterministic replay.** Run the following from the audit worktree in two fresh interpreters, once with `MODE=main` and once with `MODE=r5`. Use the runtime setup below. The main worktree must be at the pinned SHA. This uses the existing test unchanged.

```python
import importlib.util, os, pathlib, subprocess, sys, tempfile, pytest

root = pathlib.Path.cwd()
base = root.parents[1] / "implantvn"
assert subprocess.check_output(["git", "-C", str(base), "rev-parse", "HEAD"],
                               text=True).strip() == "0ec9af4bcec5743b552663f9aef3db1730059606"
sys.path[:0] = [str(base), str(base / "slicer" / "ImplantVN")]

class R5:
    def find_spec(self, fullname, path=None, target=None):
        if fullname in {"ivn.bone_quality", "ivn.explain", "ivn.report_guard", "ivn.report_pdf"}:
            source = root.joinpath(*fullname.split(".")).with_suffix(".py")
            return importlib.util.spec_from_file_location(fullname, source)

if os.environ["MODE"] == "r5":
    sys.meta_path.insert(0, R5())
import ivn.report_pdf, ImplantVNLib.logic.shell_logic
print(ivn.report_pdf.__file__, ImplantVNLib.logic.shell_logic.__file__)
test = next((base / "tests").glob("test_v2_161_*.py"))
node = str(test) + "::test_audit_v2161_p1_1_draft_pdf_str_subclass_non_str_and_phi_key_zero_echo"
with tempfile.TemporaryDirectory() as td:
    rc = pytest.main(["-q", "--tb=short", "-p", "no:cacheprovider", "--basetemp",
                      str(pathlib.Path(td) / "tests"), node])
    print("PDF count", len(list(pathlib.Path(td).rglob("*.pdf"))))
raise SystemExit(rc)
```

**Resolution.** Agree on the exception contract for the mixed key case with the V2-161 owner. Preserve early rejection, generic messages and zero output. Keep the separate assertion for ordinary PHI rejection. Re-run the isolated test and the combined caller tests before lifting the hold.

### P2-1 · Correct implant dimensions in English trigger fallback

**Locations.** `ivn/report_guard.py:1316-1341,1606-1609,1782-1787,1947-1948,2002-2005`. The approved synthetic fixture has diameter 4 mm and length 10 mm. On both runtimes the prefix before the second value is `" in diameter and "`. The selected values are `{4.0}`, so the valid `10 mm` is flagged. The following length label belongs to that second value.

**Replay.** In the snippet below, `triple` compares verbatim acceptance in the guard, explanation and PDF narrative section. The first row returned `(True, True, True)` on main with CPython. Both R4 and R5 returned `(False, False, False)`. R5 accepted the equivalent label-first wording. This is a branch regression already present at `92174be7`.

```python
from tests.test_schema import make_valid_approved_case
from ivn import report_guard as rg, report_pdf as rp, explain

a = make_valid_approved_case()
def triple(t):
    return (rg.guard(t, a, "fallback")[0] == t,
            explain.explain_case(a, llm_fn=lambda _: t).text == t,
            rp.build_report_sections(a, narrative_text=t)[-1]["notes"] == [t])

for t in ("The implant is 4 mm in diameter and 10 mm in length.",
          "Implant diameter is 4 mm and length is 10 mm.",
          "CBCT gray values are not calibrated.",
          "GV chưa hiệu chuẩn."):
    print(rg.check_text(t, a), triple(t))
```

Bind an explicit trailing dimension label to its own value. Retain the tests that keep diameter, length and anatomical clearances separate.

### P2-2 · A schema-accepted large integer escapes the reporting error contract

**Locations.** `ivn/schema_validate.py:234-241,1100-1111`, `ivn/report_guard.py:251,919,935,1036-1046,2086`, `ivn/explain.py:505,826` and `ivn/report_pdf.py:1091,1276`. Both interpreters accept the integer during JSON validation and raise a raw `OverflowError` in the guard and template. An explanation cannot be built. The R5 PDF builder rejects the case with `ReportPDFError`. No measurement was fabricated. Main already raised `OverflowError` in guard and explanation.

```python
import json
from ivn.schema_validate import loads_case
c = make_valid_approved_case()
c["qc"]["registration_tre_mm"] = 10**400
c = loads_case(json.dumps(c, ensure_ascii=False))
for call in (lambda: rg.guard("TRE 1 mm", c, "fallback"),
             lambda: explain.explain_case(c),
             lambda: rp.build_report_sections(c)):
    try:
        call()
    except Exception as exc:
        print(type(exc).__name__)
```

Reject out-of-range numeric fields at validation or translate conversion failures at the reporting boundary. Use the same domain error handling for implant length at `ivn/bone_quality.py:251-254`, where the same integer raises `TypeError` during the NumPy finiteness check. The calibration slope and intercept already produce `BoneQualityError` at `ivn/bone_quality.py:1338-1343`.

### P3-1 · A plain English calibration warning is suppressed

**Locations.** `ivn/bone_quality.py:528-537,775-789` and `ivn/report_guard.py:274-281`. In the last two rows of the P2-1 snippet, both R5 runtimes flag the English warning with `F06_DENSITY_CLAIM_DETECTED` and accept the Vietnamese warning. The unconditional match on “gray values” executes before the calibration negation check. The English sentence has no number or classification. Main already replaces this sentence in explanation and PDF, and R5 now also replaces it in the standalone guard. The bare-term restriction is intentional in `tests/test_bone_quality.py:191-192`. Consider a narrowly specified approved warning text while retaining the quantitative restrictions.

## All six R3 findings replayed

The IDs below follow the R3 document's **R4** suffix. The source is `tests/test_v2_128_bone_quality_report_guard_p0_astra_hotfix.py`. The acceptance comparison is defined at lines 60–65. Counts are pytest items, including controls. The dual-anatomy test and the error-path test each contain multiple assertions. R3 listed no P3 item.

| R3 ID | R5 test lines | Evidence | 3.14.6 | 3.9.10 |
|---|---|---|---:|---:|
| P0-1R4 | 1326–1392 | Compound subjects, heading continuations, budgets, dual anatomy and true measurements | 26/26 | 26/26 |
| P0-2R4 | 1395–1461 | Units, punctuation, currency, time, list markers and unmeasured case | 57/57 | 57/57 |
| P1-1R4 | 1464–1514 | Local negation, reversed Vietnamese, quantitative synonyms, assessment and three reporting paths | 30/30 | 30/30 |
| P1-2R4 | 1516–1620 | Existing synthetic identifier, path, string/byte, error and file fixtures. No sentinel echo or blocked PDF observed | 17/17 | 17/17 |
| P1-3R4 | 1623–1693 | 41 unsupported approval/execution cases and six valid named-clinician disclaimers | 47/47 | 47/47 |
| P2-1R4 | 1696–1734 | Technical labels preserved in extracted PDF text, 20,000 deterministic token checks | 1/1 | 1/1 |
| **Total** | | `-k test_r5_` | **178/178** | **178/178** |

## Runtime and compatibility evidence

- Both interpreters imported `ivn` from `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2128/ivn/__init__.py` for branch tests. For the integration comparison only, the main package and callers were loaded from the adjacent clean main worktree, with imports for the four changed modules redirected to R5.
- Used `LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1`, `PYTHONPATH="$PWD:$PWD/slicer/ImplantVN"` and `PYTEST_ADDOPTS="-p no:cacheprovider"`. For Slicer, used the existing `resource_guard.py --kind slicer` and `IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`.
- **CPython 3.14.6** returned **789 passed in 80.46 s** for the requested command below. `tests/test_report_guard.py` is absent. The separate V2-97 selection `-k 'ct_hu or dicom_geometry_qc or load or calibration or f06'` returned 28 passed, 21 deselected. The changed positive CT fixture is at `tests/test_v2_97_astra_w12_cross_review_fixes.py:484-487`.

```sh
/Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q -n 2 --tb=short \
  tests/test_v2_128_bone_quality_report_guard_p0_astra_hotfix.py \
  tests/test_bone_quality.py tests/test_report_pdf.py tests/test_explain.py
```

- **Headless PythonSlicer 3.9.10** at `~/Applications/Slicer.app/Contents/bin/PythonSlicer` with NumPy 1.26.4 returned **1,126 passed, 1 deselected in 241.44 s**. Used pytest 8.4.2 from the existing local directory `/private/tmp/v236-pytest.DH4vPo` on the process import path with plugin autoload disabled. No installation. The selection comprised V2-128 (613), V2-105 (342), bone quality (123), explanation (42) and core (6). Slicer lacks Matplotlib. The one deselection was `test_r2_p1_2r_clean_vietnamese_control_preserved` at line 595, which calls the default renderer. Its assessment, acceptance triple, Vietnamese PDF and text recovery were checked separately with `allow_fallback=True`. All R5 tests ran unchanged.
- **Main compatibility** on 3.14.6 returned **1 failed, 1,346 passed, 876 deselected** in 50.12 s across 26 files. The isolated A/B replay above reproduced the single failure on both interpreters. The selection covered core, schema, K14, reslice measurements, V2-86, V2-105, shell delegation and relevant calibration, identifier, F06 and reporting checks from V2-73, 74, 93, 96, 100, 103, 104, 112, 115, 116, 117, 123, 133, 139, 142, 148, 153, 154 and 161. Counts overlap the branch runs. This was a targeted integration check.

## Scientific checks and scope limits

| Check on both runtimes | Expected | Observed |
|---|---|---|
| Synthetic 24³ field `7 + 2i + 3j + 4k`, identity affine, rigid frame origin (8,8,5), length 10, diameter 4, four samples/ring | Axis and both ring means `67 + 4d` for d = 0…10 mm | Maximum absolute error `1.4210854715202004e-14` GV on each runtime |
| Four uniform fields at ±1e308 and ±maximum float64 | Exact finite axis and ring values, strict JSON | 4/4 each |
| Unknown CT, CBCT, named dental scanner and conventional CT controls | Five GV-only outcomes and two tagged CT controls | 7/7 each. Existing V2-128 lines 130–217 also passed all 24 dental, five unknown and nine conventional fixtures |
| Nested JSON `summary → list → note` and three narrative paths | Reject HU, Misch, Lekholm-Zarb, D1–D4 and two VI/EN numerical density statements | 9/9 each, including both `reject_quantitative_density` and `validate_clean_nested_payload` |
| Boolean, NaN, ±infinity and huge integer as rescale slope or intercept | Domain rejection | 10/10 each. The separate report conversion issue is P2-2 |
| Synthetic approved and unstarted case JSON round trips, render and extract | Both reports readable | 2/2 each. Truncated JSON raised `ReportPDFError` without output. An identical repeated FDI key decoded to the original value at `ivn/schema_validate.py:1105`. An empty section list produced a header/footer PDF on both backends |

**Local sample verification.** Headless PythonSlicer loaded `real_lower` and `real_upper` through `ImplantVNLib.logic.real_sample.get_real_bundle` with manifest verification. For each volume, use the integer center of its reversed shape, map through the supplied affine and place an identity-orientation rigid sampling frame there. Call `implant_concentric_gv_profile` with 10 mm length, 4 mm diameter, 11 depths and four samples per ring. Both cases agreed with the center voxel at depth zero within 1e-6 GV, produced 33 finite values, serialized with `allow_nan=False`, and retained uncalibrated GV, ESTIMATED and doctor-confirmation flags. This is a local technical sampling check. No source data or images are included.

**Limits.** Security evidence is confined to existing regression tests, including synthetic PHI, Unicode and changing-object checks. No new adversarial filesystem symlink or race testing, conflicting duplicate-key trials or malformed HTML attack testing was performed. No HTML renderer changed in the audited diff. The results cannot certify universal zero disclosure or absence of unsupported claims. No full-repository run, Slicer GUI, Windows workstation or clinical validation was performed.

**Static checks.** Python 3.9 AST parsing succeeded for all six changed Python files, including both tests. `scripts/check_portability.py ivn slicer scripts` found zero violations. `scripts/check_windows_readiness.py ivn slicer scripts` reported 270 files and zero advisory findings. `scripts/check_wp_gate.py --wp V2-128 --base main` returned OK. Both `git diff --check` and `git diff --check main...HEAD` were clean.
