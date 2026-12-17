VERDICT: FAIL
Audited Commit SHA: ba4103f9
Main Base SHA: 9bbd2f86
Finding Counts: P0: 3 | P1: 3 | P2: 2 | P3: 0

# AUDIT-V2138R2 · V2-138 R3

**Hold merge.** R3 closes the specific R2 examples, but missing measurements, a caller-selected approval target and relabelled stale data can still reach approved cost export.

## Reproduction setup

Use fresh synthetic fixtures from `tests/test_v2_138_review_options_schema_p0_astra_hotfix.py:57-106` as `t`. Each schema probe starts with `d = t.make_valid_approved_case()` and calls `validate_case(d)`. All findings reproduced in both runtimes below.

```python
from dataclasses import replace
from tests import test_v2_138_review_options_schema_p0_astra_hotfix as t
from ivn.options import build_option_presentation as build, export_approved_options_for_cost as export
from ivn.schema_validate import validate_case

g, cfg = t._chain(), t._cfg()
t._approve(g, *g.a)  # synthetic fixture only, omit for partial approval probes
a = t._cand("A", 10, 1, 5, extra={"min_bone_wall_mm": 2.0})
r = t.decide([a], cfg)
```

“Both routes” means `build(r, [a], g, mode="patient")` and `export(build(r, [a], g, mode="clinician"), g)`. Config is omitted unless specified.

## P0

**P0-1 · Deleting a required measurement from every candidate defeats the bundle check.** `ivn/options.py:189-204,252-257,407-411,1135-1149,1358-1383`. After deciding, run `del a.metrics["clearance_ian_mm"]`. Expected both routes to raise `OptionsError`, consistent with `t.decide([a], cfg).no_feasible == True`. Actual patient presentation succeeds and export emits `approved=True` without the clearance. The wall measurement satisfies the count and no sibling remembers the deleted key. The same result holds after deleting it from both A and `t._cand("B", 12, 2, 6, clr=3.5, extra={"min_bone_wall_mm": 2.0})` following a joint decision. Passing the original config blocks both routes.

**P0-2 · Caller-selected artifacts can substitute for the required approval.** `ivn/options.py:1043-1049,1111-1112,1162-1163,1287,1311-1325,1404-1408`. Expected `OptionsError` until the corresponding review step is complete, as in `tests/e2e/test_e2e_r46_r16.py:363-397`.

- Approve only `anatomy_canal` in a fresh chain. `build(r, [a], g, artifact_id="anatomy_canal", mode="patient")` marks A `approved` while both decision artifacts are drafts.
- Now approve only `implant_candidates` in addition. For `b = build(r, [a], g, mode="patient")`, default export blocks, yet `export(b, g, artifact_id="implant_candidates")` returns `approved=True` while `approved_plan` is still `draft_ai`.
- Even the default target accepts an unrelated direct source. Create `implant_catalog` (kind `catalog`), `implant_candidates` (kind `decision_proposal`, depends on the catalog) and `approved_plan` (kind `decision_approved`, depends on both). Approve all and build a clinician bundle with `artifact_id="implant_catalog"`. Advance and reapprove both decision artifacts at v2. Export still approves the catalog-bound v1 bundle because `"plan" in "implant_catalog"` is true.

**P0-3 · Matching version numbers do not establish which content was reviewed.** `ivn/options.py:995-1009,1326-1356,1388-1406`. Expected stale data or substituted constraints to fail closed.

- Save `b = build(r, [a], g, mode="patient", artifact_id="approved_plan")`. Call `g.new_version(aid, by=t.REVIEWER)` for each artifact in insertion order, then `t._approve(g, *g.a)`. The original bundle is blocked. With unchanged v1 options, `export(replace(b, source_artifact_version=2, upstream_versions=(("anatomy_canal", 2), ("implant_candidates", 2))), g, config=cfg)` returns `approved=True`. The graph checks the supplied numbers without binding them to an approved payload.
- Separately set `a.metrics["clearance_ian_mm"] = 1.0` after deciding. Pass `replace(cfg, constraints=(cfg.constraints[1],))` to both build and export. This retains the version and removes C-IAN. Both routes succeed and export approves 1.0. The original config and the no-config checks both reject it.

## P1

**P1-1 · F06 misses quantitative keys and alternate text forms.** `ivn/schema_validate.py:387-404,436-465,529-544,667-681,919-949,1069-1084`. Expected `SchemaValidationError`. Each of the following independently returns normally.

- Add one entry to `d["options"][0]["metrics"]` from `{"D5": True, "Q&B": 2, "GV": 850, "gray_value": 850, "Độ xám": 850, "bone class": 2}`. The key guard stops at D4 and the numeric value never reaches the text guard.
- Set any of `options[0].note`, `bone_quality.note`, `volume.gray_values` or `decision.rejected["opt-99"][0]` (create the list) to `"grayValue: 850"`, `"meanhu=850"`, `"bone class is 2"` or `"D(5)"`.

**P1-2 · PHI can be accepted or echoed in errors.** `ivn/schema_validate.py:297-329,557-615,840-853,920-944,1018-1022,1792-1801`. Expected rejection without any raw identifier in errors.

- With `k = "verify@example.invalid"` or `"+65123456"`, adding `d["options"][0]["metrics"][k] = "SYNTH"` passes. Setting `d[k] = "SYNTH"` instead raises with the raw key. For the email key and value `"PatientName: SYNTH"`, the PHI error itself contains `$.options[0].metrics.verify@example.invalid`.
- Each of `"patient/name: SYNTH"`, `"patient:id=SYNTH"`, `"dob.str=SYNTH"` and `"mrn.code: SYNTH"` passes in `source.cbct`, `volume.sorted_by` and `options[0].note`. The same `"patient:id=SYNTH"` in `case_id` appears in the error. The phone-like `"012.345.6789"` passes in `source.cbct` through the dotted-number exemption.
- Compact DICOM identifiers `00080020`, `00181000` and `00200010` pass as metric keys or as note prefixes followed by `" SYNTH"`. The equivalent parenthesized forms are blocked.

**P1-3 · Unsegmented roots can pass without a primary jaw clearance.** `ivn/options.py:47,281-295,327-334,359-364`. Replace C-IAN in `cfg` with `replace(cfg.constraints[0], id="C-WALL", metric="min_bone_wall_mm")`, keep C-CAT, remove `clearance_ian_mm` and set `clearance_root_mm`, `clearance_root_effective_mm` and `collision_root` to `None`. Recompute `r`. Both routes correctly block. Add only `clearance_median_mm=3.0` and recompute. Expected the same block, since there is still no canal, IAN or sinus measurement. Actual both routes succeed even with the wall config and export returns `approved=True`. The suffix of `median` matches the substring `ian`.

## P2

**P2-1 · Nested prices escape option membership checks.** `ivn/schema_validate.py:1530-1543,1752-1756`. Copy `approved, catalog_version, currency, components, total_vnd, has_uncertain_components` from `d["cost"]` into `p`, set `p["id"]="opt-99"`, `d["cost"]["options"]=[p]` and `d["decision"]["rejected"]={"opt-99":["failed"]}`. Expected rejection of a price marked approved for a rejected ID. Validation succeeds. It also succeeds after setting case and clinician status to `draft_ai`, clinician approver/time to `None`, `options=[]`, `decision=None` and `cost.option_id=None` while retaining that approved price.

**P2-2 · Non-latest log integrity is incomplete.** `ivn/review.py:281-311,416-429`. Build a valid patient bundle, then set `g.log[0]["t"]="TAMPERED"` or delete `g.log[0]["from"]` on a fresh run. Expected malformed audit entries to invalidate approval. Actual `_logs_match_events()`, `can_render("approved_plan")` and exported `approved` all remain true. The timestamp is ignored and a missing field compares equal to `None`. Changing `by` or `note` correctly blocks.

## Verification

- Shared Python 3.14.6, `pytest -q -n 1 --tb=short` with bytecode and pytest cache disabled. The four requested files gave **224 passed in 7.62s**. Both E2E files gave **8 passed in 62.54s**. Their draft fixtures preserve the `require_approved` exception and no-PDF assertions at `tests/e2e/test_e2e_r46_r16.py:1099-1113` and `tests/e2e/test_e2e_full_chain.py:1981-1997`.
- Standalone synthetic probes ran on Python 3.14.6 and headless PythonSlicer 3.9.10. Both imported `ivn` from `AUDIT-V2138/ivn/__init__.py` and used the built-in validator. Optional `jsonschema` was absent. No clinical acceptance or workstation testing is implied.
- Compared the three scoped modules from `9bbd2f86` in memory against R3. Main accepted the sibling omission, null collision/overlap/count samples, ancestor export and changed first reviewer. R3 blocked them. R3 also blocked omissions with Pareto, dominated and rejected siblings, all seven specified hard-null flags with finite IAN, 25 malformed numeric cases, nine malformed upstream tuples, empty-plan export and duplicate objectives. The crestal lift and uniformly unsegmented root control passed. Mixed measured/null roots failed closed.
- R3 rejected 162 F06 string/path combinations, 38 PHI marker/key placements and 84 PHI value placements with no raw PHI echo in those controls. Seven clean hash, disclaimer, UID and geometry controls passed. Empty options with selected or priced IDs and approved options without a decision were rejected.
- Python 3.9 AST passed for all six changed Python files. Portability reported 0 violations, Windows readiness reported 0 findings across 272 files and `check_wp_gate.py --wp V2-138 --base main` returned OK.
