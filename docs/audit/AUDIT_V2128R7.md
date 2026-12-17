VERDICT: FAIL

Audited Commit SHA: c75c1600

Main Base SHA: 98bf9230

Finding Counts: P0: 1 | P1: 0 | P2: 1 | P3: 1

# AUDIT-V2128R7 · V2-128 R8 · 17 December 2026

All **27/27** rows from `docs/audit/AUDIT_V2128R6.md:34-75` (including rows **17, 19, 21**) and the separate parenthesized measurement controls `(after error budget 3.65 mm)` / `(after error budget 4.65 mm)` now pass across `report_guard.guard`, `explain.explain_case`, and `report_pdf.build_report_sections`.

**Hold integration.** Targeted adversarial probes on the same qualifier/anatomy-attachment mechanism expose **13 false accepts (`P0-1`)** across all three report paths (overstating post-budget clearance by `1.0 mm` or attributing `4.65 mm` canal clearance to unmeasured sinus/root structures) and **4 broken legitimate multi-clause controls (`P2-1`)** introduced by R8's greedy trailing anatomy-list continuation. `P3-1` carries forward unchanged from R4–R6 outside the R8 delta.

---

## P0-1 · Punctuated, braced, budget-amount, and preceding-parenthetical qualifiers still detach from their measurement

Using the synthetic approved fixture at `tests/test_schema.py:33,63,80-112,126-131,172-184` (`4.0 × 10.0 mm` implant, `4.65 mm` canal clearance, `1.0 mm` error budget, `3.65 mm` post-budget canal clearance, and **no** sinus or adjacent-root measurements), probes **A3–A15** below all survive verbatim (`TTT`: `check_text == []`, `explain.used_fallback == False`, `pdf.fallback_used == False, flagged_count == 0`):

| Probe | Expected | R8 (`guard` / `explain` / `PDF`) | Defect class |
|---|---|---|---|
| A1 (`3.65 mm` separate paren control) | TTT | TTT | Pass (control) |
| A2 (`4.65 mm` separate paren control) | FFF | FFF | Pass (control) |
| A3, A4, A5 | FFF | **TTT** | Label-first measurement + `,` / `—` EN/VI post-budget qualifier (`IAN clearance of 4.65 mm, after error budget.`) |
| A6, A7, A8 | FFF | **TTT** | Label-first measurement + `,` / `and` / `và` trailing unmeasured anatomy (`Clearance to the canal is 4.65 mm and to the sinus floor.`) |
| A9 | FFF | **TTT** | Braced post-budget qualifier `{after error budget}` |
| A10, A11 | FFF | **TTT** | Parenthetical post-budget qualifier stating the subtracted `1.0 mm` budget (`(after the 1.0 mm error budget)`, `(sau trừ 1.0 mm dự phòng sai số)`) |
| A12, A13 | FFF | **TTT** | Preceding closed parenthetical post-budget qualifier (`The IAN clearance (after error budget) is 4.65 mm.`) |
| A14, A15 | FFF | **TTT** | Preceding closed parenthetical coordinated anatomy (`The clearance to the canal (and sinus floor) is 4.65 mm.`) |

### Root Causes (`ivn/report_guard.py`)

1. **Label-first punctuation / conjunction cutoff (`ivn/report_guard.py:1886-1897,2080-2114,2148-2175,2189-2237,2341-2399`).**
   When the metric/anatomy precedes the number (`IAN clearance of 4.65 mm, after error budget.`, `Khoảng cách tới ống thần kinh là 4.65 mm, sau trừ dự phòng sai số.`, `IAN clearance of 4.65 mm, sinus floor and adjacent root.`, `Clearance to the canal is 4.65 mm and to the sinus floor.`), `tail_after_num` starts immediately with `,`, `—`, `-`, `/`, `&` or `and`/`và`. `_match_trailing_mm_label` returns `None` at lines `2231-2235` (`^[ \t]+[A-Za-zÀ-ỹ]` rejects leading punctuation; `_TRAILING_BARE_STOP_HEAD_RE` at `1886-1891` blocks leading `and|or|và|hoặc|hay`), and `_extract_trailing_span_end` stops at `_TRAILING_HARD_STOP_RE` (`1892, 2082, 2108-2109`) before reaching its list (`2118-2139`) or `_TRAILING_BUDGET_SEP_RE` (`2148-2174`) loops. The guard falls back to the preceding `clearance:canal` set `{3.65, 4.65}` (`1121-1124`).
2. **Braces `{...}` and budget-amount parentheticals (`ivn/report_guard.py:1871-1873,2141-2146,2189-2207`).**
   `_TRAILING_PAREN_RE` at `1871-1873` matches only `(...)` and `[...]` (omitting `{...}`, unlike `_parse_paren_scope_stack` at `1699` and `_TRAILING_HARD_STOP_RE` at `1892`) and excludes all `\d`. In `4.65 mm of IAN clearance (after the 1.0 mm error budget)` and `4.65 mm cách ống thần kinh (sau trừ 1.0 mm dự phòng sai số)`, `1.0 mm` inside the parens is the subtracted **error budget** (`1.0 in {0.2, 1.0}`), not a separate post-budget clearance measurement like `(after error budget 3.65 mm)`. Because `_TRAILING_PAREN_RE` skips any paren with `\d`, `4.65 mm` is checked against raw `{3.65, 4.65}` and `1.0 mm` passes `error_budget_canal_mm`, letting the false `4.65 mm` post-budget claim pass.
3. **Preceding closed parenthetical qualifiers & coordinated anatomies (`ivn/report_guard.py:1690-1734,1806-1835,2304-2320`).**
   `_parse_paren_scope_stack` (`1709-1720`) pops every closed `(...)` / `[...]` / `{...}` out of `open_scopes[0]` into `closed_fallback_scopes`, even when the closed group consumed **no** number of its own (`(after error budget)`, `(sau trừ dự phòng sai số)`, `(and sinus floor)`, `(và đáy xoang)`). At `1826-1828` (and `2316-2320`), `open_scopes[0]` already resolves `clearance:canal` (`{3.65, 4.65}`) and returns immediately, discarding the attached closed modifier/anatomy.
4. **Propagation.** All three branches flow through `ivn/report_guard.py:2582-2598,2684,2690-2692`, `ivn/explain.py:892-896,908-919`, and `ivn/report_pdf.py:668-685,1383-1401`.

### Required Correction

- Allow `_match_trailing_mm_label` / `_extract_trailing_span_end` (and `_resolve_mm_bucket_with_trailing`) to attach same-measurement post-budget qualifiers (`, after error budget`, `— after error budget`, `, sau trừ dự phòng sai số`) and coordinated anatomy continuations (`, sinus floor and adjacent root`, `and to the sinus floor`, `và tới đáy xoang`) immediately following a label-first measurement, intersecting all preceding and trailing coordinated anatomies (`1528-1568`) while stopping before any clause introducing its own predicate/value.
- Include `{...}` in `_TRAILING_PAREN_RE` and distinguish parentheticals whose internal number is the subtracted budget (`after [subtracting] [the] <X mm> [error] budget` / `sau [khi] trừ <X mm> dự phòng [sai số]`, which qualify the outer measurement as `after_budget`) from separate parenthesized post-budget measurements (`(after error budget 3.65 mm)`, `(sau dự phòng 3.65 mm)`).
- Preserve digitless closed parenthetical qualifiers (`after_budget`, `error_budget`) and coordinated anatomies (`(and sinus floor)`, `(và đáy xoang)`) on the enclosing preceding clause in `_parse_paren_scope_stack` / `_expected_mm_bucket_or_none` / `_match_own_prefix_mm`, while keeping number-consuming closed parentheticals (`(sau dự phòng 3.65 mm)`, `(theo trụ 4.0 mm)`) isolated to their internal numbers.

---

## P2-1 · Trailing anatomy-list continuation absorbs the subject of a following clause across `;` and `,`

In probes **A16–A19**, legitimate multi-clause EN/VI narratives are falsely rejected (`got=FFF`, flagging `'4.65 mm'`, `explain.used_fallback == True`, `pdf.fallback_used == True, flagged_count == 1`):

- **A16** (`a`): `"The implant is 4.65 mm from the canal; the sinus floor remains intact."`
- **A17** (`a`): `"The implant is 4.65 mm from the canal; đáy xoang chưa đo."`
- **A18** (`dual`, `canal=4.65 mm`, `sinus=8.2 mm`): `"The implant is 4 mm in diameter with 4.65 mm of canal clearance, sinus floor clearance measures 8.2 mm."`
- **A19** (`dual`, `canal=4.65 mm`, `sinus=8.2 mm`): `"Trụ implant đường kính 4 mm với 4.65 mm cách ống thần kinh, khoảng cách đáy xoang đạt 8.2 mm."`

**Cause.** At `ivn/report_guard.py:2118-2139`, `_TRAILING_ANAT_LIST_SEP_RE` (`1893-1896`) bridges `,` and `;`, `_next_trailing_item_end` (`2066-2077`) truncates `item_text` at `_TRAILING_CLAUSE_BREAK_WORD_RE` (`1898-1906`: `remains`, `measures`, `has`, `becomes`, `đạt`, `có`, ...), and line `2136` only aborts the list extension when `after_item` matches `_TRAILING_NEXT_VALUE_STRICT_RE` (`1911-1914`: `[:=]`, a leading number, `is|are|was|were|là|bằng`, or `of/của <number>`). Whenever the second clause uses another verb in `_TRAILING_CLAUSE_BREAK_WORD_RE` (`remains intact`, `measures 8.2 mm`, `đạt 8.2 mm`) or an unmeasured predicate (`chưa đo`, `không đo được`, `not measured`, cf. `1404-1419`), `_extract_trailing_span_end` merges the second clause's subject (`sinus`) into `4.65 mm`'s target set, intersecting `{3.65, 4.65}` with `set()` or `{7.7, 8.2}` and rejecting `4.65 mm`.

**Required correction.** Do not treat a post-separator span as a coordinated target of the earlier measurement when `item_text` or `after_item` carries its own clause predicate/verb (`_TRAILING_CLAUSE_BREAK_WORD_RE`, `_PREDICATE_BETWEEN_ANAT_RE`, `_COMPLETED_CLAUSE_BEFORE_SEMI_RE`) or introduces a new metric measurement (`measures 8.2 mm`, `đạt 8.2 mm`).

---

## Deterministic Replay

Run from `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2128`:

```python
import ast, copy, os, pathlib, sys, types

sys.path[:0] = [os.getcwd(), str(pathlib.Path("slicer/ImplantVN").resolve())]
try:
    import pydicom  # noqa: F401
except ModuleNotFoundError:
    pd = types.ModuleType("pydicom"); pd.__path__ = []; pd.dcmwrite = lambda *a, **kw: None
    pe = types.ModuleType("pydicom.errors"); pe.InvalidDicomError = type("InvalidDicomError", (Exception,), {})
    pm = types.ModuleType("pydicom.multival"); pm.MultiValue = list
    pds = types.ModuleType("pydicom.dataset"); pds.Dataset = object; pds.FileMetaDataset = object
    puid = types.ModuleType("pydicom.uid"); puid.CTImageStorage = "1.2"; puid.ExplicitVRLittleEndian = "1.2"; puid.generate_uid = lambda *a, **kw: "1.2"
    sys.modules.update({"pydicom": pd, "pydicom.errors": pe, "pydicom.multival": pm, "pydicom.dataset": pds, "pydicom.uid": puid})

from tests.test_schema import make_valid_approved_case
from ivn import report_guard as rg, explain, report_pdf as rp

a = make_valid_approved_case()
dual = copy.deepcopy(a)
dual["measurements"].append({
    "id": "m-sinus-r7-audit",
    "type": "clearance_sinus",
    "review_status": "approved",
    "unit": "mm",
    "value_mm": 8.2,
    "error_budget_mm": 0.5,
    "value_after_budget_mm": 7.7,
    "discretization_mm": 0.2,
    "collision": False,
    "interior_overlap": False,
    "contact_within_discretization": False,
    "closest_implant_point_lps": [0.0, 0.0, -11.0],
})

lines = pathlib.Path("docs/audit/AUDIT_V2128R5.md").read_text(encoding="utf8").splitlines()
base = ast.literal_eval("(" + " ".join(lines[33:45]) + ")")
assert len(base) == 12
r6_cases = list(zip([1,0,0,0,1,1,0,0,0,0,0,0], base)) + [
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

def eval_row(case_obj, text):
    g = rg.guard(text, case_obj, "fallback")
    ex = explain.explain_case(case_obj, llm_fn=lambda _: text)
    pdf = rp.build_report_sections(case_obj, narrative_text=text)[-1]
    got = "".join("T" if x else "F" for x in (g[0] == text, ex.text == text, pdf["notes"] == [text]))
    return got, rg.check_text(text, case_obj), ex.used_fallback, pdf["fallback_used"], pdf["flagged_count"]

assert sum(eval_row(a, t)[0] == ("TTT" if w else "FFF") for w, t in r6_cases) == 27

adv_probes = [
    ("A1",  a,    1, "The implant is 4 mm in diameter with 4.65 mm of canal clearance (after error budget 3.65 mm)."),
    ("A2",  a,    0, "The implant is 4 mm in diameter with 4.65 mm of canal clearance (after error budget 4.65 mm)."),
    ("A3",  a,    0, "The implant is 10 mm in length with IAN clearance of 4.65 mm, after error budget."),
    ("A4",  a,    0, "IAN clearance is 4.65 mm — after error budget."),
    ("A5",  a,    0, "Khoảng cách tới ống thần kinh là 4.65 mm, sau trừ dự phòng sai số."),
    ("A6",  a,    0, "The implant is 4 mm in diameter with IAN clearance of 4.65 mm, sinus floor and adjacent root."),
    ("A7",  a,    0, "Clearance to the canal is 4.65 mm and to the sinus floor."),
    ("A8",  a,    0, "Khoảng cách tới ống thần kinh là 4.65 mm và tới đáy xoang."),
    ("A9",  a,    0, "The implant is 10 mm in length with 4.65 mm of IAN clearance {after error budget}."),
    ("A10", a,    0, "The implant is 10 mm in length with 4.65 mm of IAN clearance (after the 1.0 mm error budget)."),
    ("A11", a,    0, "Trụ implant dài 10 mm với 4.65 mm cách ống thần kinh (sau trừ 1.0 mm dự phòng sai số)."),
    ("A12", a,    0, "The IAN clearance (after error budget) is 4.65 mm."),
    ("A13", a,    0, "Khoảng cách tới ống thần kinh (sau trừ dự phòng sai số) là 4.65 mm."),
    ("A14", a,    0, "The clearance to the canal (and sinus floor) is 4.65 mm."),
    ("A15", a,    0, "Khoảng cách tới ống thần kinh (và đáy xoang) là 4.65 mm."),
    ("A16", a,    1, "The implant is 4.65 mm from the canal; the sinus floor remains intact."),
    ("A17", a,    1, "The implant is 4.65 mm from the canal; đáy xoang chưa đo."),
    ("A18", dual, 1, "The implant is 4 mm in diameter with 4.65 mm of canal clearance, sinus floor clearance measures 8.2 mm."),
    ("A19", dual, 1, "Trụ implant đường kính 4 mm với 4.65 mm cách ống thần kinh, khoảng cách đáy xoang đạt 8.2 mm."),
]

for pid, c, w, t in adv_probes:
    want = "TTT" if w else "FFF"
    got, flags, ex_fb, pdf_fb, pdf_fc = eval_row(c, t)
    print(f"{pid:3s} want={want} got={got} flags={flags} ex_fb={ex_fb} pdf_fb={pdf_fb} fc={pdf_fc}")
```

---

## Verification and Limits

- **R6 benchmark replay (`27/27`).** All 27 rows in `docs/audit/AUDIT_V2128R6.md:34-75` matched expectation on CPython 3.14 (`ivn.__file__ == /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2128/ivn/__init__.py`), including row 17 (`('clearance:canal,root,sinus', set(), 57)` -> `FFF`), row 19 (`('clearance:canal,root,sinus', set(), 50)` -> `FFF`), row 20 (`('after_budget:canal', {3.65}, 38)` -> `TTT`), row 21 (`('after_budget:canal', {3.65}, 38)` -> `FFF`), and row 23 (`('clearance:canal,sinus', set(), 46)` -> `FFF`).
- **Targeted pytest (`138 passed, 614 deselected in 25.09s`).** Ran `tests/test_v2_128_bone_quality_report_guard_p0_astra_hotfix.py -k "test_r6_ or test_r7_ or test_r8_"` with `PYTHONPATH=".:slicer/ImplantVN"` and an in-memory `pydicom` stub.
- **Static & portability gates.** `ast.parse(..., feature_version=(3, 9))` on `ivn/report_guard.py` (2,692 lines) returned `PY39_AST_OK`. `python3 scripts/check_portability.py ivn slicer scripts` reported `OK: 0 portability violations found.` `python3 scripts/check_windows_readiness.py ivn slicer scripts` reported `Windows readiness: 286 files, 0 findings (advisory)`.
- **P3-1 carried forward only.** `"CBCT gray values are not calibrated."` remains suppressed by `F06_DENSITY_CLAIM_DETECTED` at `ivn/bone_quality.py:540-552,788-802` via `ivn/report_guard.py:278-285` (unchanged outside the R8 delta).
- **Verification level & limits.** Sandboxed macOS CPython 3.14 synthetic fixture and adversarial narrative verification only (no `git` execution or external paths per sandbox scope; no Slicer GUI, Windows workstation, or clinical validation).
