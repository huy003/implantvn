VERDICT: FAIL
Audited Commit SHA: 54903ba7
Main Base SHA: 0ec9af4b
Finding Counts: P0: 3 | P1: 2 | P2: 3 | P3: 0

# AUDIT-V2138R4 · V2-138 R5

**Hold merge.** All 12 literal `AUDIT_V2138R3.md` reproductions now fail closed (`P0-1`, `P0-4`, `P2-2`, `P2-3`, and `P2-5` are fully closed), and `DecisionResult` preserves `to_dict()`, `==`, `repr()`, `deepcopy()`, and all `DE-01` / `DE-01b` contracts. However, deeper opposite-model probes still reach patient presentation (`review_status="approved"`) and approved cost export (`approved=True`) with a **shifted plan under an unchanged approval**, **dropped or vacuous anatomical constraints**, or a **disconnected proposal artifact while the formal decision chain remains `draft_ai`**, alongside residual F06/PHI/zero-echo and nested-cost validation gaps in `ivn/schema_validate.py` and 1-letter punctuated actor acceptance in `ivn/review.py`. All counts above cover open findings only. Every reproduction below uses 100% synthetic fixtures (`0` patient PHI).

## Round 3 replay

| R3 ID | Observed at `54903ba7` |
|---|---|
| P0-1 | **Closed.** Deleting `clearance_ian_mm` after or before `decide()` and substituting `clearance_ian_threshold_mm`, `clearance_sinus_px`, `clearance_ian_px`, `clearance_sinus_limit_mm`, `clearance_canal_estimate_mm`, or `clearance_ian_mm2` (with or without `min_bone_wall_mm`) raised `OptionsError` across both `build(..., mode="patient")` and `export(...)`, with or without explicit `config`. |
| P0-2 | Literal R3 repro (`clearance_canal_effective_mm` lowered `2.1 -> 1.9`, deleted constrained metric / `in_catalog`, or same-version weaker `config` `>= 3.0 -> >= 2.0`) raised `OptionsError` at both gates. Residual bypass when `decide()` itself runs with dropped/vacuous anatomical constraints and `config` is omitted (or vacuous sinus `<=` / `RBH-UNKNOWN` version substring) remains open as **R4 P0-2** below. |
| P0-3 | Literal R3 repros (mutating `[a]` after `decide()`, v1-on-v2 stale `DecisionResult` reuse, pre-edit clinician bundle exported after `edited_by_clinician`, and `deepcopy(g)` replay) all raised `OptionsError`. Residual plan/scope swap across disconnected `patient` vs `export` payload dicts, `seal`-keyed `_bound_decision_seals`, and post-approval `decide()` remains open as **R4 P0-1** below. |
| P0-4 | Literal R3 repros (`depends_on.clear()` before or after approval and mutating `implant_catalog.kind = "plan"`) failed `_topology_ok()`, `_logs_match_events()`, `can_render()`, `transition()`, `new_version()`, `build(mode="patient")`, and `export()`. Adding an unmutated disconnected `decision_proposal` node while the formal chain stays `draft_ai` remains open as **R4 P0-3** below. |
| P1-1 | All 25 literal R3 text×path combinations (`"boneClass: 2"`, `"boneDensity=850"`, `"Giá trị xám: 850"`, `"D(05)"`, `"850 H+U"`) and all 9 metric keys (`"D05"`, `"boneclass_score"`, `"G.V._mean"`, `"D5"`, `"Q&B"`, `"GV"`, `"gray_value"`, `"Độ xám"`, `"bone class"`) raised `SchemaValidationError` with `<redacted_key>`. Multi-qualifier camelCase, underscored Vietnamese density, inequality, and parenthesized numeric forms remain open as **R4 P1-1** below. |
| P1-2 | All 5 literal R3 punctuated keys/values (`"verify@example.invalid."`, `"+65.123.456"`, `"DICOM.00080020"`, `"DICOM.00181000"`, `"DICOM.00200010"`) plus `"patient[id]=SYNTH"`, `"MRN#SYNTH"`, and `"InsuranceID=SYNTH"` raised `SchemaValidationError` with `0` echo across metrics, top-level keys, `loads_case` duplicate keys, and string fields. Single-dot E.164 phones, semicolon DICOM hex tags, and non-`str` / invalid-status value echo remain open as **R4 P1-2** below. |
| P1-3 | `"A.I."`, `"C.O.D.E.X."`, `"G.P.T.4o"`, `"Co.De.X"`, `"12345"`, and `"X"` were rejected across `ReviewGraph`, `options`, and `schema_validate`, while `"BS. Ái"` and `"dr.claudette"` passed. Single-letter + punctuation/digit actors (`"X."`, `"1A"`) remain open as **R4 P2-2** below. |
| P2-1 | Literal R3 draft (`cost.review_status="draft_ai", approved=False`), rejected-cost summary, and 25M/26M/27M divergent totals all raised `SchemaValidationError`. Residual draft case/decision with `cost.review_status="under_review"` and omitted `cost.catalog_version` parity remain open as **R4 P2-1** below. |
| P2-2 | **Closed.** Non-monotonic timestamp replay (`doc["log"][0]["t"] = "2099-01-01T00:00:00+00:00"`) in `session_state._decode_gate` caused `_logs_match_events()` and `can_render("case_intake")` to return `False`, while intact gates round-tripped cleanly. |
| P2-3 | **Closed.** Non-ASCII `_provenance_seal="é"*64` and malformed `_downstream_decision_versions=(("approved_plan",),)` (via both `replace()` and `object.__setattr__()`) raised `OptionsError`. |
| P2-4 | `"d1".."d4"` passed across `options[*].id`, `cost.option_id`, and `decision.{selected_option_id,presented,fronts,dominated_by}` while narrative F06 claims remained blocked. Missing exemption at `$.implant_sites[*].option_id` remains open as **R4 P2-3** below. |
| P2-5 | **Closed.** Unknown `ordering_rule` (`"arbitrary"`) and reversed intra-front tie-break order raised `OptionsError` unconditionally across `clinician` and `patient` modes with or without `config`. |

## Reproduction setup

Use a fresh synthetic setup for each probe below. Expected failures are `OptionsError` for `build` / `export` and `SchemaValidationError` for `validate_case`.

```python
from copy import deepcopy
from dataclasses import replace
from tests import test_v2_138_review_options_schema_p0_astra_hotfix as t
from ivn.options import OptionsError, build_option_presentation as build, export_approved_options_for_cost as export
from ivn.review import Artifact, ReviewGraph, is_ai_actor
from ivn.schema_validate import SchemaValidationError, validate_case

def fresh():
    g, cfg = t._chain(), t._cfg()
    t._approve(g, *g.a)
    a = t._cand("A", 10, 1, 5, extra={"min_bone_wall_mm": 2.0})
    return g, cfg, a, t.decide([a], cfg)

def both(g, r, x, **kw):
    pat = build(r, [x], g, mode="patient", **kw)
    row = export(build(r, [x], g, mode="clinician", **kw), g, **kw)[0]
    return pat.pareto_options[0].review_status, row["approved"]
```

## P0 · Approval, constraint, and topology integrity

### P0-1 · Disconnected patient/export payload stores and seal-keyed bindings still allow a shifted plan or altered option scope under an unchanged approval

`ivn/review.py:243-246,686-710` · `ivn/options.py:1444-1536,1556-1562,1632-1648,2014-2019,2062-2078`

1. **Cross-gate and cross-artifact plan swap on an already-bound approved graph:**
   ```python
   g, cfg, a, r = fresh()
   b_pat = build(r, [a], g, mode="patient", config=cfg)  # binds ("implant_candidates", 1) -> platform [0, 0, 0]
   x = replace(a, plan=replace(a.plan, platform_lps=(12.0, 0.0, 0.0)))
   rx = t.decide([x], cfg)
   row_x = export(build(rx, [x], g, mode="clinician", config=cfg), g, config=cfg)[0]
   pat_x = build(rx, [x], g, mode="patient", artifact_id="approved_plan", config=cfg)
   assert row_x["approved"] is True and row_x["plan"]["platform_lps"] == [12.0, 0.0, 0.0]
   assert pat_x.pareto_options[0].review_status == "approved"
   assert pat_x.pareto_options[0].plan["platform_lps"] == (12.0, 0.0, 0.0)
   ```
   Reversing the call order (`export(build(r, [a], g, mode="clinician", config=cfg), g, config=cfg)` exporting `[0, 0, 0]`, then `build(rx, [x], g, mode="patient", config=cfg)`) likewise emits `review_status="approved"` for `[12, 0, 0]` on the same `ReviewGraph` `g` with zero `new_version()` and unchanged events.
2. **Post-approval plan swap after clinician review:** Start with `g = t._chain()`, inspect `build(r, [a], g, mode="clinician", config=cfg)` (`[0, 0, 0]`), and approve `t._approve(g, *g.a)`. Now compute `rx = t.decide([x], cfg)` (`[12, 0, 0]`) *after* the approval event: `both(g, rx, x, config=cfg)` returns `("approved", True)` for the unreviewed plan `[12, 0, 0]`.
3. **Unbound `approved_option_ids` scope:** With `b = t._cand("B", 12, 2, 6, extra={"min_bone_wall_mm": 2.0})` and `rab = t.decide([a, b], cfg)` on `g, cfg, a, _ = fresh()`, `build(rab, [a, b], g, mode="patient", approved_option_ids=("A",), config=cfg)`, `build(rab, [a, b], g, mode="patient", approved_option_ids=("B",), config=cfg)`, and `export(build(rab, [a, b], g, mode="clinician", config=cfg), g, config=cfg)` all succeed on the same v1 approval with conflicting option scopes `("A",)`, `("B",)`, and `["A", "B"]`.

**Root cause & fix:**
- `ReviewGraph.bind_reviewed_payload` (`ivn/review.py:704`) writes patient builds to `_reviewed_payload_digests[("implant_candidates", 1)]` (`include_cost_metrics=False`) and exports to a separate `_export_payload_digests[("approved_plan", 1)]` (`include_cost_metrics=True`), never reconciling the two dicts or binding one canonical payload digest across the decision chain (`src_aid` and `approved_plan` / `decision_approved`).
- `ReviewGraph.bind_decision_seal` (`ivn/review.py:692-695`) indexes `_bound_decision_seals` by `seal` rather than `(aid, version)`, so a freshly generated `rx._decision_seal` never conflicts with an already-bound `(aid, version)`.
- `mode="clinician"` (`ivn/options.py:1444-1536`) records no candidate/decision digest on `ReviewGraph` prior to approval, freshness only checks `_version_bump_ns` rather than approval monotonic timestamps, and `pat_payload_digest` (`ivn/options.py:1632-1638`) hashes `all_pareto_opts + all_dominated_opts` before filtering by `allowed_ids` (`approved_option_ids`). Bind one canonical plan+metrics+config+scope digest and one decision seal per decision-chain version across `clinician` (pre-approval candidate snapshot), `patient`, and `export`, and reject any conflicting payload/seal or post-approval `decide()` until `new_version()` + re-approval.

### P0-2 · Decision-bound constraints bypass `_verify_config_safety_coverage` when `config` is omitted, and sinus coverage accepts vacuous `<=` / negative bounds or `RBH-UNKNOWN` substrings

`ivn/options.py:390,454,1116-1172,1385-1386,1573-1605,1893-1905,1917,1947-1958`

1. **Omitting `config` skips anatomical constraint coverage on `_bound_constraints`:**
   ```python
   g, cfg, _, _ = fresh()
   cat_only = replace(cfg, constraints=(cfg.constraints[1],))  # drops C-IAN, keeps only C-CAT
   x = t._cand("A", 10, 1, 5, extra={"clearance_canal_mm": 2.1, "clearance_canal_effective_mm": 0.05})
   del x.metrics["clearance_ian_mm"]
   rr = t.decide([x], cat_only)
   # Passing config=cat_only raises OptionsError, yet omitting config approves 0.05 mm effective clearance:
   assert both(g, rr, x) == ("approved", True)
   ```
   The same no-config bypass approves an upper-jaw candidate `s` (`clearance_sinus_mm=0.01, residual_bone_height_mm=0.2`, no nerve keys) decided under `cat_only`, or a mandible candidate decided under `Constraint("C-CANAL-CLR", "clearance_canal_effective_mm", ">=", -1.0, source="s")` or `Constraint("C-IAN", "clearance_ian_mm", "<=", 100.0, source="s")`, even though passing `config=...` blocks every one of those configurations.
2. **Explicit `config` sinus/RBH coverage accepts vacuous operators/values and `RBH-UNKNOWN` version substrings:**
   ```python
   g, cfg, _, _ = fresh()
   s = t._cand("S", 10, 1, 5, extra={"clearance_sinus_mm": 0.01, "residual_bone_height_mm": 0.2})
   del s.metrics["clearance_ian_mm"]
   vacuous = replace(
       cfg,
       constraints=(
           replace(cfg.constraints[0], id="C-SINUS", metric="clearance_sinus_mm", op="<=", value=999.0),
           cfg.constraints[1],
       ),
   )
   rs = t.decide([s], vacuous)
   assert both(g, rs, s, config=vacuous) == ("approved", True)
   ```
   Likewise, `rbh_cfg = replace(cfg, version="SYNTH-RBH-UNKNOWN-1", constraints=(cfg.constraints[1],))` passes `both(g, t.decide([s], rbh_cfg), s, config=rbh_cfg) == ("approved", True)` with `clearance_sinus_mm=0.01` and zero anatomical constraints because `"RBH-UNKNOWN" in str(config.version).upper()` (`ivn/options.py:1159,1164,1168`) disables all coverage checks without requiring `residual_bone_height_mm is None` or `min_bone_wall` / `bone_containment` lower-bound constraints.

**Fix:** Run anatomical constraint coverage validation unconditionally on `bound_cons_objs` + `bundle.config_version` at both `build_option_presentation(..., mode="patient")` and `export_approved_options_for_cost` (even when `config is None`). Require sinus/RBH coverage constraints to enforce a valid safety direction (`op in (">=", ">")` with finite `value >= 0.0` for sinus / `> 0.0` for RBH, or `collision_sinus == False` when accompanied by a distance/height lower bound), and restrict the `RBH-UNKNOWN` exemption to cases where `residual_bone_height_mm` is actually `None` across candidates while positive `min_bone_wall*` and `bone_containment*` lower-bound constraints are present.

### P0-3 · An unmutated disconnected `decision_proposal` artifact bypasses an unapproved `draft_ai` decision chain

`ivn/options.py:1174-1196,1538-1545,1816-1829`

```python
g, cfg = t._chain(), t._cfg()
g.add(Artifact("side_proposal", "decision_proposal"))  # depends_on=[], no post-add mutation
t._approve(g, "side_proposal")
a = t._cand("A", 10, 1, 5, extra={"min_bone_wall_mm": 2.0})
r = t.decide([a], cfg)
pat = build(r, [a], g, mode="patient", artifact_id="side_proposal", config=cfg)
assert pat.pareto_options[0].review_status == "approved"
assert (g.a["anatomy_canal"].state, g.a["implant_candidates"].state, g.a["approved_plan"].state) == (
    "draft_ai", "draft_ai", "draft_ai",
)
```

Furthermore, on a graph containing unapproved `anatomy_canal -> implant_candidates` (`draft_ai`) plus approved `side_proposal` (before `approved_plan` is added), `approved_kind_aids` at `ivn/options.py:1816-1820` is empty, so `both(g_no_ap, r, a, artifact_id="side_proposal", config=cfg)` returns `("approved", True)` while `anatomy_canal` and `implant_candidates` are both `draft_ai`.

**Fix:** In `_is_valid_presentation_artifact` and `export_approved_options_for_cost`, require the target/source decision artifact to depend on at least one upstream anatomical/measurement artifact whenever any `segmentation` / `measurement` / `intake` artifact exists in `review_graph.a`, require `artifact_id` in `mode="patient"` to lie on the formal `approved_plan` / `decision_approved` chain (`{ap} | review_graph.upstream(ap)`) whenever such a terminal node exists, and reject disconnected sibling `decision_proposal` nodes when another unapproved `decision_proposal` exists in `review_graph.a`.

## P1 · Patient data and F06 quantitative density controls

### P1-1 · F06 text guard misses multi-qualifier camelCase class claims, underscored Vietnamese density claims, inequalities, and parenthesized numbers

`ivn/schema_validate.py:581-630,705-721,1304-1330`

- Every one of `"boneDensityClass: 2"`, `"boneQualityGrade=3"`, and `"chatLuongXuongLoai: 2"` passes `validate_case(d)` across **all 5 paths**: `options[0].metrics.label`, `options[0].note`, `bone_quality.note`, `volume.gray_values`, and `decision.rejected["opt-99"] = [text]` (15/15 combinations pass). `_FORBIDDEN_NON_HU_F06_RE` (`ivn/schema_validate.py:613-618`) allows only a single qualifier word before `class|type|grade` and anchors `xuong_loai` with `_NOT_LETTER_BEFORE` without splitting camelCase boundaries (`chatLuong` -> `XuongLoai`).
- Every one of `"matDoXuong=850"`, `"mật_độ_xương: 850"`, `"mật-độ-xương: 850"`, `"boneDensity >= 850"`, `"Giá trị xám >= 850"`, `"GV(850)"`, and `"boneDensity(850)"` passes `validate_case(d)` in `options[0].metrics.label`, `options[0].note`, `bone_quality.note`, and `decision.rejected["opt-99"] = [text]` (28/28 combinations pass). Lines `622, 626` hardcode `\s+` in `mat{_F06_SEP}*do(?:\s+xuong|\s+dinh\s+luong)?` instead of `{_F06_SEP}*`, and lines `619, 624` omit inequality operators (`>=`, `<=`, `>`, `<`) and opening brackets (`(`, `[`) before numeric values.

**Fix:** Insert camelCase token spaces before running `_FORBIDDEN_NON_HU_F06_RE` (or match `(?:(?:bone|density|quality|misch|lekholm|zarb){_F06_SEP}*)+(?:class|type|grade)`), replace `\s+` with `{_F06_SEP}*` in `mat_do_xuong` / `mat_do_dinh_luong`, and include `(?:>=|<=|>|<|[:=~|*\-]|[\(\[\{])` before numeric density/GV values across both narrative and `volume.gray_values` paths.

### P1-2 · Single-dot E.164 phones and semicolon DICOM hex tags pass PHI checks, and non-string / invalid-status errors echo raw untrusted input

`ivn/schema_validate.py:306-322,352-353,766-803,1027-1040,1459-1462,1780-1787,1830-1833,1944-1956,1979-2027,2053-2056,2157-2164`

1. **Missed punctuated phone & DICOM hex forms:**
   - For each `tok` in `("+65.123456", "0008;0020", "0018;1000", "0020;0010", "DICOM;0008;0020")`, setting `d["options"][0]["metrics"][tok] = "SYNTH"` passes `validate_case(d)`, and setting any of `source.cbct`, `volume.sorted_by`, `options[0].note`, or `decision.rejected["opt-99"] = [tok]` to `tok` also passes `validate_case(d)`. `_E164_SEP_PHONE_RE` (`ivn/schema_validate.py:353`) requires `{2,4}` separated groups of `2..6` digits (missing 1-separator `+CC.NNNNNN` numbers under 9 total digits), while `_DICOM_HEX_TAG_RE` (`314-319`) includes `;` inside parentheses (`308-313`) but omits `;` in unparenthesized tags (`[\s_,:\-./]?`).
2. **Raw untrusted value echo in schema/semantic diagnostics:**
   - Setting `d["coordinate_frame"] = ["SYNTH_SECRET_ECHO"]` or `d["site_fdi"] = ["SYNTH_SECRET_ECHO"]` raises `SchemaValidationError` containing `['SYNTH_SECRET_ECHO']` verbatim because `_validate_against_schema` (`ivn/schema_validate.py:1029-1039`) suppresses `"const"` / `"enum"` value echo only `if isinstance(instance, str):`.
   - Setting `d["review_status"] = "SYNTH_SECRET_ECHO"` or `d["options"][0]["review_status"] = "SYNTH_SECRET_ECHO"` raises `SchemaValidationError` containing `review_status='SYNTH_SECRET_ECHO'` because `_check_semantic_rules` (`1461, 1786, 1832, 1946, 1955, 1981, 1985, 1996, 2001, 2007, 2026, 2055`) interpolates `{...status!r}` before verifying membership in `CASE_REVIEW_STATUSES` / `MEASUREMENT_REVIEW_STATUSES`.
   - In `_format_jsonschema_error` (`2157-2164`), optional `Draft202012Validator` errors with `validator="type"` or `"not"` still return `err.message` verbatim (which embeds `f"{instance!r} is not of type ..."`).

**Fix:** Allow `{1,4}` separated groups of `1..12` digits (7–15 total digits) in `_E164_SEP_PHONE_RE`, add `;` to unparenthesized `_DICOM_HEX_TAG_RE` separators, never interpolate non-primitive or unallowlisted `instance!r` / status strings into `_validate_against_schema` or `_check_semantic_rules` messages (log `type(instance).__name__` or `"<redacted>"` unless the value is a bool, finite number, or allowlisted status literal), and redact `err.message` for all `Draft202012Validator` validators in `_format_jsonschema_error`.

## P2 · Consistency, actor hygiene, and candidate ID parity

### P2-1 · Nested prices can still carry `approved=True` on an unapproved draft case/decision or diverge when `cost.catalog_version` is omitted

`ivn/schema_validate.py:1812-1846,1888-1925`

```python
d = t.make_valid_approved_case()
fields = ("approved", "catalog_version", "currency", "components", "total_vnd", "has_uncertain_components")
p = {k: deepcopy(d["cost"][k]) for k in fields}
p["id"] = "opt-1"
d["review_status"] = "draft_ai"
d["decision"]["review_status"] = "draft_ai"
d["clinician_approval"] = {"status": "draft_ai", "approved_by": None, "approved_at": None}
d["cost"].update(review_status="under_review", approved=None, option_id=None, options=[deepcopy(p)])
d["options"][0]["cost_summary"] = deepcopy(p)
validate_case(d)  # unexpectedly passes!
```

`_check_nested_price_approval` (`ivn/schema_validate.py:1830-1845`) checks `cstatus == "draft_ai"` specifically (missing `cstatus in ("under_review", "edited_by_clinician")` when `cost.approved` is `None` or omitted) and allows `top_status`, `decision.review_status`, and `clinician_approval.status` to be `"draft_ai"` while nested `cost.options[0]` and `options[0].cost_summary` assert `approved=True`. Separately, deleting `d["cost"]["catalog_version"]` on an approved case allows `p["catalog_version"] = "DIFFERENT-CATALOG-999"` to pass despite `d["price_catalog_version"] == "SYNTH-PRICE-2026"` because line `1894` checks `if fld in ref_rec and fld in other_rec` and never reconciles `catalog_version` with `price_catalog_version`.

**Fix:** Require `cost.review_status == "approved"` and `cost.approved is True` (plus non-draft/non-rejected `decision` and `clinician_approval` consistency) whenever any nested `cost.options[*]` or `options[*].cost_summary` has `approved is True`, treat missing optional fields on `$.cost` as `None` during canonical price parity comparison, and cross-check `catalog_version` against `price_catalog_version` when set.

### P2-2 · Single-letter plus punctuation or digit labels (`"X."`, `".X"`, `"A-"`, `"1A"`) pass `is_ai_actor()`

`ivn/review.py:174-180` · `ivn/schema_validate.py:886-888`

`is_ai_actor("X")` is `True`, yet for each `who` in `("X.", ".X", "A-", "1A")`, `is_ai_actor(who)` returns `False` because `len(compact_non_ws) < 2` at `ivn/review.py:175-176` counts punctuation and digits rather than alphabetic characters. Approving `g = t._chain()` with `by="X."` yields `g.can_render("approved_plan") == True` and `both(g, r, a, config=cfg) == ("approved", True)`, and `d["clinician_approval"]["approved_by"] = "X."` passes `validate_case(d)`.

**Fix:** Require at least 2 alphabetic letters across `cleaned` (`sum(ch.isalpha() for ch in cleaned) >= 2`, preserving `"BS. Ái"` and `"Mai"` while rejecting `"X."`, `".X"`, `"A-"`, and `"1A"`).

### P2-3 · Valid candidate IDs `"d1".."d4"` fail F06 validation at `$.implant_sites[*].option_id`

`ivn/schema_validate.py:558-568,1168-1175` · `ivn/schema/case.schema.json:125-131,2162-2221`

On the coherent `"d1"` case from R3 `P2-4`, adding `d["implant_sites"] = [{"fdi": 46, "option_id": "d1", "plan": deepcopy(d["options"][0]["plan"])}]` raises `SchemaValidationError` at `$.implant_sites[0].option_id` (`giá trị định lượng mật độ xương bị cấm theo F06`), whereas `"opt-1"` passes. `_CANDIDATE_ID_VALUE_PATH_RE` (`ivn/schema_validate.py:558-568`) omits `\.implant_sites\[[0-9]+\]\.option_id`.

**Fix:** Add `|\.implant_sites\[[0-9]+\]\.option_id` to `_CANDIDATE_ID_VALUE_PATH_RE` (and cross-check `implant_sites[*].option_id` membership against `options[*].id` when `options` is non-empty so arbitrary unreferenced `"d1".."d4"` labels cannot hide there).

## Verification and scope

- **Workspace & branch:** Audited `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2138` (`ivn/__init__.py` resolved inside `AUDIT-V2138`) at `54903ba7` against `main @ 0ec9af4b` in strict read-only mode on production/test code (only `docs/audit/AUDIT_V2138R4.md` written; zero temp scripts left on disk).
- **Automated & static checks inside CLI sandbox (Python 3.14 with in-memory `pydicom` stub):**
  - `tests/test_v2_138_review_options_schema_p0_astra_hotfix.py`, `tests/contracts/test_de01_decision_engine.py`, `tests/contracts/test_de01b_hardening.py`, `tests/test_decision_hardening.py`, `tests/test_core.py`: **107 passed in 43.93s**.
  - `tests/test_options.py`, `tests/test_bone_quality.py`, `tests/test_explain.py`: **184 passed in 18.10s**.
  - Python 3.9 AST (`ast.parse(..., feature_version=(3, 9))`) on all 5 touched `.py` files (`ivn/decision/engine.py`, `ivn/options.py`, `ivn/review.py`, `ivn/schema_validate.py`, `tests/test_v2_138_review_options_schema_p0_astra_hotfix.py`): **OK (5/5)**.
  - `python3 scripts/check_portability.py ivn slicer scripts`: **OK (0 violations)**.
  - `python3 scripts/check_windows_readiness.py ivn slicer scripts`: **OK (272 files, 0 findings)**.
- **Verification level (`AGENTS.md` §4):** All probes executed by this re-audit are **100% synthetic software checks** in sandboxed Python 3.14 (complementing Lead's out-of-sandbox `.venv 3.14.6` `546 passed` run and headless `PythonSlicer 3.9.10` `real_lower`/`real_upper` verification at `54903ba7`). No workstation or clinical sign-off is implied.
