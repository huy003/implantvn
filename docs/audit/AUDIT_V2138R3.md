VERDICT: FAIL
Audited Commit SHA: 94cc3a52
Main Base SHA: f3cdd988
Finding Counts: P0: 4 | P1: 3 | P2: 5 | P3: 0

# AUDIT-V2138R3 · V2-138 R4

**Hold merge.** All eight literal R2 reproductions now fail closed. New probes still reach patient presentation and approved cost export with missing measurements, weakened constraints, a different plan or an incomplete review chain. The counts above cover open findings only. Every finding below reproduced on both Python 3.14.6 and PythonSlicer 3.9.10 using synthetic fixtures.

## Round 2 replay

| R2 ID | Observed at `94cc3a52` |
|---|---|
| P0-1 | Both routes raised `OptionsError` after deleting IAN from every candidate, with one or two candidates, wall only, median only or both, with and without null root fields. |
| P0-2 | `anatomy_canal` and `implant_catalog` failed as patient sources. Catalog-bound clinician export failed before and after decision version changes. Export targeting `implant_candidates` failed with a draft `approved_plan` or a separate `decision_approved` step. |
| P0-3 | Stale v1, `replace(b, source_artifact_version=2, upstream_versions=(("anatomy_canal", 2), ("implant_candidates", 2)))` on an `approved_plan` v1 bundle, a fresh unrelated graph and changes to plan, metrics, mode, disclaimer, config version, digest or seal all failed export. Dropping C-IAN or lowering its bound to 0.5 failed with IAN 1.0. |
| P1-1 | All six specified metric keys and all 20 combinations of four alternate claims with five paths raised `SchemaValidationError`. The six F06 keys still appear in error paths. |
| P1-2 | The exact email, phone and three compact tags were redacted as keys, including top-level and duplicate JSON keys. All 64 placements of four separator variants, three tags and the dotted phone were rejected without echo. Valid UID controls passed. |
| P1-3 | The wall config with unsegmented roots and `clearance_median_mm=3.0` failed with or without an explicit config. |
| P2-1 | Unlisted or rejected `opt-99`, a mismatched summary ID, a draft option with approved price and the empty-options draft replay failed. Matching approved `opt-1` passed. |
| P2-2 | Editing the first timestamp to `TAMPERED` or a different valid ISO time, deleting `from` or adding a field made `_logs_match_events()` and `can_render()` false and blocked export. |

## Reproduction setup

Run from the worktree root in the shared venv. Use a fresh setup for each example. Expected failures are `OptionsError` for patient and export calls and `SchemaValidationError` for invalid cases unless a different outcome is specified. The helpers at `tests/test_v2_138_review_options_schema_p0_astra_hotfix.py:39-107` and `tests/test_schema.py:33-256` construct synthetic data only. All numbers below are test inputs.

```python
from copy import deepcopy
from dataclasses import replace
from tests import test_v2_138_review_options_schema_p0_astra_hotfix as t
from ivn.options import build_option_presentation as build, export_approved_options_for_cost as export
from ivn.schema_validate import validate_case

def fresh():
    g, cfg = t._chain(), t._cfg()
    t._approve(g, *g.a)
    a = t._cand("A", 10, 1, 5, extra={"min_bone_wall_mm": 2.0})
    return g, cfg, a, t.decide([a], cfg)

def both(g, r, x, **kw):
    pat = build(r, [x], g, mode="patient", **kw)
    row = export(build(r, [x], g, mode="clinician", **kw), g, **kw)[0]
    return pat.pareto_options[0].review_status, row["approved"]

g, cfg, a, r = fresh()
d = t.make_valid_approved_case()
```

## P0 · Approval and measurement integrity

### P0-1 · A threshold or a pixel count satisfies the measurement requirement

`ivn/options.py:64-70,194-209,312-325,427-438,1369-1387,1663-1674`

Delete `a.metrics["clearance_ian_mm"]` after deciding. Set `a.metrics["clearance_ian_threshold_mm"] = 3.0`. Repeat from fresh with `"clearance_sinus_px"` instead. In both cases `t.decide([a], cfg).no_feasible` is true, yet `both(g, r, a)` returns `("approved", True)`. This also succeeds without the wall entry. The token test accepts arbitrary qualifiers and units. Require a known measured distance in mm for the anatomy used in the decision. Neither example should qualify.

### P0-2 · The original hard constraints are lost before the config digest is computed

`ivn/options.py:212-258,1027-1067,1174-1199,1226-1228,1250,1633-1644,1675-1690` · `ivn/decision/engine.py:19-27,75-78`

The synthetic R46 path constrains effective clearance at `tests/e2e/test_e2e_r46_r16.py:136-137,1328-1338` and omits config at `tests/e2e/test_e2e_r46_r16.py:376-382,406-408`. Use that metric and error budget in this reduced case.

```python
eff = replace(cfg.constraints[0], id="C-CANAL-CLR", metric="clearance_canal_effective_mm")
orig = replace(cfg, constraints=(eff, cfg.constraints[1]))
weak = replace(orig, constraints=(replace(eff, value=1.5), cfg.constraints[1]))
x = t._cand("A", 10, 1, 5, extra={"clearance_canal_mm": 2.3, "clearance_canal_effective_mm": 2.1})
del x.metrics["clearance_ian_mm"]
rr = t.decide([x], orig)
x.metrics.update(clearance_canal_mm=2.1, clearance_canal_effective_mm=1.9)
assert t.decide([x], orig).no_feasible
assert both(g, rr, x) == both(g, rr, x, config=weak) == ("approved", True)
```

Passing `orig` blocks. Omitting config also accepts deletion of the effective measurement, or deletion of `in_catalog` from the original fixture. A bundle built with the original config rejects a changed digest at export. Rebuilding with a same-version weaker config gives it a new digest whenever IDs, ordering and rejection lists still match. Bind the exact constraints and required measurements at decision time and require them at both gates.

### P0-3 · A valid seal can describe a different plan or review history

`ivn/options.py:1100-1118,1153-1171,1230-1257,1417-1433,1576-1580,1656,1691-1703,1713-1747` · `ivn/review.py:313-340,435-445,505-517,550-563`

- Build and export `build(r, [a], g, mode="patient", config=cfg)`. Set `x = replace(a, plan=replace(a.plan, platform_lps=(12., 0., 0.)))`. With the same result, config and graph, `both(g, r, x, config=cfg)` returns `("approved", True)`. Rebuilding and exporting the patient bundle now emits platform `[12,0,0]` with the original IAN 3.0. The event list is unchanged. Call `g.new_version(aid, by=t.REVIEWER)` for each `aid` in `g.a` in insertion order, then `t._approve(g, *g.a)`. Rebuilding the old inputs also succeeds on v2.
- Start with `g = t._chain()` and `b = build(r, [a], g, config=cfg)` before review. Call `g.transition("implant_candidates", "edited_by_clinician", by=t.REVIEWER)` then `t._approve(g, *g.a)`. The source reports an edit. Export of `b` returns the old platform, `approved=True` and `clinician_edited=False`.
- Start with `g = t._chain()` and `h = deepcopy(g)` before any review. Approve `g` as in `fresh()`. Apply the preceding edit to `h` and approve it with `by="SYNTH-REVIEWER-2"`. Exporting `build(r, [a], g, mode="patient", config=cfg)` on `h` succeeds and hides the edit. The two histories share creation timestamps. Independently created graphs correctly reject replay.

The HMAC authenticates what the builder received. Creation timestamps identify neither the reviewed payload nor subsequent edits. Record a canonical digest of the plans, measurements, config and scope in the reviewed version. Invalidate it on edits and verify against that record before signing or exporting.

### P0-4 · Removing a live dependency skips review and invalidation

`ivn/review.py:174-180,302-310,325-331,360-395,536-563` · `ivn/options.py:1084-1097,1233-1244,1607-1624`

On `g = t._chain()`, call `g.a["implant_candidates"].depends_on.clear()` and `t._approve(g, "implant_candidates", "approved_plan")`. Anatomy remains `draft_ai`, yet both log parity and `g.can_render("approved_plan")` return true and `both(g, r, a, config=cfg)` returns `("approved", True)`. Alternatively clear the same edge after full approval, then call `g.new_version("anatomy_canal", by=t.REVIEWER)`. It returns `[]`. The prior bundle is blocked, but rebuilding succeeds while anatomy is edited. In a fresh draft chain, add `t.Artifact("implant_catalog", "catalog")` and approve only that node. Assign `g.a["implant_catalog"].kind = "plan"`. The previously blocked `build(r, [a], g, mode="patient", artifact_id="implant_catalog")` succeeds while both decision artifacts are drafts. Store and verify immutable kinds and edges with the creation event. Reject changed topology before review or export.

## P1 · Patient data and review controls

### P1-1 · F06 misses equivalent quantitative claims

`ivn/schema_validate.py:539-561,636-651,776-797,1042-1046,1174-1199`

Each of `"boneClass: 2"`, `"boneDensity=850"`, `"Giá trị xám: 850"`, `"D(05)"` and `"850 H+U"` passes `validate_case(d)` in each of `options[0].metrics.label`, `options[0].note`, `bone_quality.note`, `volume.gray_values` and `decision.rejected["opt-99"] = [text]`. All 25 combinations should fail. Setting one metric key to `"D05"`, `"boneclass_score"` or `"G.V._mean"` with numeric value 850 also passes. Normalize compound labels and class numerals consistently across key and text paths. The six original blocked F06 keys are still interpolated into the error path at `ivn/schema_validate.py:1053-1065` despite the zero-echo label.

### P1-2 · Punctuation changes PHI detection and leaks keys into errors

`ivn/schema_validate.py:306-345,664-724,955-969,1035-1060,1133-1137,1964-1973,1998-2004` · `ivn/phi_f06_guard.py:171-174`

Use `k = "verify@example.invalid."` including the trailing period. `d["options"][0]["metrics"][k] = "SYNTH"` passes. On a fresh case, `d[k] = "SYNTH"` raises with the raw key. Changing the metric value to `"PatientName: SYNTH_SECRET"` produces a PHI error containing `$.options[0].metrics.verify@example.invalid.`. Duplicate JSON keys in `loads_case` also echo this key. Removing the period restores redaction.

The same acceptance in metrics and raw echo at the top level occur with `"+65.123.456"`, `"DICOM.00080020"`, `"DICOM.00181000"` and `"DICOM.00200010"`. As values, these and `"patient[id]=SYNTH"`, `"MRN#SYNTH"` and `"InsuranceID=SYNTH"` pass in `source.cbct`, `volume.sorted_by`, option notes and rejection reasons. They echo in invalid `case_id` errors. Reject these forms and keep untrusted keys and values out of diagnostics even when detection misses.

### P1-3 · Dotted machine labels pass the human approval check

`ivn/review.py:36-55,108-120,140-165,332-340,465-470` · `ivn/options.py:550-557` · `ivn/schema_validate.py:800-802,1725-1734`

For each synthetic actor `who` in `("A.I.", "C.O.D.E.X.")`, use `g = t._chain()` and `t._approve(g, *g.a, by=who)`. The tokens split into single letters. `g.can_render("approved_plan")` is true and `both(g, r, a, config=cfg)` returns `("approved", True)`. Assigning the same string to `d["clinician_approval"]["approved_by"]` passes schema validation. Plain `AI` and `Codex` fail, and `BS. Ái` passes. Require an identified reviewer at the approval boundary and cover split machine labels without folding legitimate Vietnamese names into AI tokens.

## P2 · Consistency and typed failures

### P2-1 · Nested prices can disagree about approval or total

`ivn/schema_validate.py:1536-1549,1608-1622,1645-1666,1689-1715,1740-1757,1896-1928`

```python
fields = ("approved", "catalog_version", "currency", "components", "total_vnd", "has_uncertain_components")
p = {k: deepcopy(d["cost"][k]) for k in fields}
p["id"] = "opt-1"
d["cost"]["options"] = [deepcopy(p)]
d["options"][0]["cost_summary"] = deepcopy(p)
```

- From this setup, change case and decision `review_status` to `"draft_ai"`, replace `clinician_approval` with `dict(status="draft_ai", approved_by=None, approved_at=None)` and set `d["cost"].update(review_status="draft_ai", approved=False)`. The listed option remains approved. Each nested price independently passes. With just the summary, even setting decision and cost to `"rejected"` passes. The equivalent `cost.options` entry is correctly blocked for rejected cost.
- From the approved setup, add 1,000,000 to the first price's `components[0].unit_price_vnd`, `components[0].subtotal_vnd` and `total_vnd`. Add 2,000,000 to the same fields of the summary. Each sum is correct. Validation accepts three approved totals of 25, 26 and 27 million VND for the same ID and catalog. Apply the same approval rules and compare repeated prices against one canonical record.

### P2-2 · Timestamp parity can be rewritten during replay

`ivn/review.py:213-231,277-285,397-414` · `slicer/ImplantVN/ImplantVNLib/logic/session_state.py:317-352,381-386`

Add `slicer/ImplantVN` to `sys.path` and import `session_state as ss` from `ImplantVNLib.logic`. Create `gate = ss.WorkflowGate()`, call `t._approve(gate.graph, "case_intake")`, then `doc = ss._encode_gate(gate)`. Set `doc["log"][0]["t"] = "2099-01-01T00:00:00+00:00"`. With `h = ss._decode_gate(doc).graph`, creation is later than approval, yet `h._logs_match_events()` and `h.can_render("case_intake")` are true. The setter copies the supplied times into both histories based on the caller's function name. Validate chronology during explicit replay. This tests the decoded gate in memory, without exercising the session file checksum.

### P2-3 · Malformed provenance escapes the OptionsError contract

`ivn/options.py:946-949,1625-1630,1741-1745`

Set `b = build(r, [a], g, mode="patient")`. Calling `export(replace(b, _provenance_seal="é"*64), g)` raises `TypeError`. With `_downstream_decision_versions=(("approved_plan",),)` it raises `ValueError`. Both block output. Validate the ASCII hex seal and every downstream tuple before unpacking or comparing and raise `OptionsError`.

### P2-4 · Valid candidate IDs fail on the value side of the decision

`ivn/schema_validate.py:502,584-587,792-797,1035-1046` · `tests/test_schema.py:878-883`

For each `f` in `("d1", "d2", "d3", "d4")`, set `d["options"][0]["id"] = d["cost"]["option_id"] = f` and `d["decision"].update(selected_option_id=f, presented=[f], fronts=[[f]], dominated_by={f: []})`. R4 rejects all four as quantitative claims. The map-key exemption works. Main accepts the coherent `d1` case. Apply the exemption only to validated ID positions, keeping the narrative guard intact.

### P2-5 · An alternate ordering label disables deterministic tie checks

`ivn/options.py:441-450,668-675,731-745,1226-1228` · `ivn/decision/engine.py:15-16,37-41`

Set `xs = [a, replace(a, id="B")]`, `rr = t.decide(xs, cfg)`, `rr.fronts[0].reverse()` and `rr.presented = rr.fronts[0][:]`. Both routes block. Now set `rr.ordering_rule = "arbitrary"`. Without config, patient presentation and clinician export both accept B before A. Explicit config still blocks. Reject unknown ordering rules and verify order against the engine's rule unconditionally.

## Verification and scope

- Audited `team/AUDIT-V2138` at `94cc3a52296530cd6b47402428f50e4a5405640d` against `main` at `f3cdd9888a3a3033f3d4f23c026deacca51b04f8`. Merge base `a698c915` isolates six branch Python files. Main has 87 commits outside this branch. The three production modules from main were also loaded in memory on Python 3.14.6 for comparison with shared fixtures. Main accepted the wall/median omissions, wrong artifact, draft-target export, unrelated graph, first-log mutations, six F06 keys, specified PHI keys and rejected nested price. R4 blocked those. Threshold substitution, removed dependencies, the dotted actor and punctuated email also reproduced on main.
- The requested `/Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q -n 2 --tb=short` run over the V2-138 hotfix, core, options, schema and R46/R16 E2E files gave **235 passed in 50.37s**. A separate run on `tests/e2e/test_e2e_full_chain.py` gave **5 passed in 57.51s**. The changed draft fixtures retain both the `require_approved` exception and no-PDF assertions at `tests/e2e/test_e2e_r46_r16.py:1099-1126` and `tests/e2e/test_e2e_full_chain.py:1982-2010`. The five-file scope statement at `outputs/agent_mailbox/to_claude/V2-138_DONE.md:3` omits these two E2E edits.
- The independent probes ran in memory on both runtimes with `LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1`. Both imported `AUDIT-V2138/ivn/__init__.py`. PythonSlicer lacks pytest, so the probes used just the fixture definitions from the test sources. The optional `jsonschema` package was absent in both runtimes. The built-in validator was exercised. These are synthetic software checks only. No workstation, patient or clinical validation was performed.
- All six files passed Python 3.9 AST parsing on both runtimes. `scripts/check_portability.py ivn slicer scripts` reported 0 violations. `scripts/check_windows_readiness.py ivn slicer scripts` reported 0 findings across 272 files. `scripts/check_wp_gate.py --wp V2-138 --base main` returned OK. `git diff --check` passed for the worktree, the two endpoints and the branch since the merge base.
