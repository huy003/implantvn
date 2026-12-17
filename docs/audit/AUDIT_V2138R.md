VERDICT: FAIL
Audited Commit SHA: 6a9aab9
Main Base SHA: 983516e
Finding Counts: P0: 1 | P1: 3 | P2: 3 | P3: 0
Auditor: Independent Opposite-Model Adversarial Double-P0 Re-Auditor (Gemini 4 Neon XHigh on `team/AUDIT-V2138`)

### Lock & Merge Recommendation
- **DO NOT MERGE `6a9aab9` (`V2-138 R2`) yet.**
- **`ivn/review.py` P0 Lock (`P0-2`, `P1-4`, `P2-1`, `P2-2`):** **0 P0, 0 P1** — all `AUDIT_V2138.md` review-graph blockers are verified closed (eligible to lift once Lead confirms full `.venv` + `PythonSlicer 3.9.10` run).
- **`ivn/options.py` P0 Lock:** **KEEP ACTIVE** until R3 closes residual `P0-1` export bypasses (`clinician -> export` missing `required_safety_keys`, unmeasured hard collision `None` fail-open, ancestor/empty-`upstream_versions` staleness bypass) AND `P1-3` R16 E2E regression (`clearance_root_mm=None` crashing `test_e2e_r46_r16.py` & `test_e2e_full_chain.py`; missing `"sinus_lift_crestal"`).
- **`ivn/schema_validate.py`:** **BLOCKED on `P1-1` & `P1-2`** — F06 quantitative bypasses, PHI/DICOM bypasses, and 4 zero-echo leaks remain reproducible.

### Runtime & Static Gate Evidence (Sandbox `cwd` only; `ivn.__file__` strictly inside `AUDIT-V2138`)
- **Static gates (all PASS):**
  - `python3 scripts/check_portability.py ivn slicer scripts` -> `OK: 0 portability violations found.`
  - `python3 scripts/check_windows_readiness.py ivn slicer scripts` -> `Windows readiness: 272 files, 0 findings (advisory)`
  - Python 3.9 AST (`ast.parse(..., feature_version=(3, 9))`) -> `AST_39_OK` on `ivn/options.py`, `ivn/review.py`, `ivn/schema_validate.py`, `tests/test_v2_138_review_options_schema_p0_astra_hotfix.py`.
- **Native sandbox `pytest` (`/Library/Frameworks/Python.framework/Versions/3.14/bin/python3`, 3.14.6, lacks optional `pydicom`/`matplotlib`/`jsonschema`):**
  - `tests/test_core.py` + `tests/test_report_k14.py` (excluding 2 PDF tests needing `matplotlib`): **20 passed, 0 failed** (`0.90s`).
  - `tests/test_v2_138_review_options_schema_p0_astra_hotfix.py`, `tests/test_options.py`, `tests/test_schema.py`, `tests/test_explain.py`, `slicer/ImplantVN/tests/test_session_state.py`: skipped/blocked in system Python 3.14 due solely to absent `pydicom` (`ivn/geom/dicom_io.py:33`, `ivn/geom/phantom.py:18`); Lead to run full `.venv` + headless `PythonSlicer 3.9.10` including `tests/e2e/test_e2e_r46_r16.py` & `tests/e2e/test_e2e_full_chain.py`.
- **Adversarial probes:** Executed standalone Python 3.14 probes directly against `ivn.options`, `ivn.review`, `ivn.schema_validate`, and `ImplantVNLib.logic.session_state` (`ivn.__file__ == .../AUDIT-V2138/ivn/__init__.py`); every finding below was reproduced deterministically.

---

### Critical Blockers (`P0`: 1)

- **P0-1 (`ivn/options.py:229-245, 1177-1193, 1204-1216`) — Residual fail-open export bypasses still emit `approved=True` for unmeasured/mutated/stale options:**
  - *Note:* All 4 original `AUDIT_V2138.md` P0-1 repros (`clearance_ian_mm=1.0` no-config, `NaN/±Inf/None/bool` with `min_bone_wall_mm=2.0`, negative distances/`collision_*=True`, unversioned `source_artifact_id=None` & `objectives=[]`) are closed. However, 3 closely related fail-open vectors remain exploitable:
  - *Repro 1 (`clinician -> export` drops `required_safety_keys` parity):* Given `c_a = _cand("A", ..., clr=3.0, extra={"min_bone_wall_mm": 2.0})`, `c_b = _cand("B", ..., clr=3.5, extra={"min_bone_wall_mm": 2.0})`, `res = decide([c_a, c_b], cfg)`, mutate `del mut_a.metrics["clearance_ian_mm"]` (`decide([mut_a, c_b], cfg)` rejects `A` and `build_option_presentation(res, [mut_a, c_b], g, mode="patient")` raises `OptionsError` at `L1008-1020`). Yet `b_clin = build_option_presentation(res, [mut_a, c_b], g, mode="clinician")` -> `export_approved_options_for_cost(b_clin, g)` omits `required_safety_keys` at `L1209-1216` and **exports `A` with `approved=True` and NO `clearance_ian_mm`**.
  - *Repro 2 (unmeasured hard collision / violation flags `None` fail open):* Setting `collision_ian=None`, `collision_canal=None` (even while `clearance_ian_mm=3.0` is finite!), `collision_nerve=None`, `collision_drill=None`, `pair_overlap=None`, or `violation_count=None` passes `L229-238` (`if v is None: continue`) and **exports `approved=True`** in both `mode="patient"` and `export_approved_options_for_cost`.
  - *Repro 3 (ancestor artifact & empty `upstream_versions=()` staleness bypass):*
    1. `b_anat_v1 = build_option_presentation(res_a, [cand_a], g, artifact_id="anatomy_canal", mode="patient")` binds `source_artifact_id="anatomy_canal", source_artifact_version=1`. Advance `implant_candidates` and `approved_plan` to `v2` and re-approve both -> `export_approved_options_for_cost(b_anat_v1, g, artifact_id="approved_plan")` accepts any `src_aid in upstream(artifact_id) | {artifact_id}` (`L1177-1186`), sees `anatomy_canal` still at `v1`, and **exports stale `v1` options on `v2` `approved_plan`**.
    2. Forged `OptionPresentationBundle(..., source_artifact_id="approved_plan", source_artifact_version=2, upstream_versions=())` skips `L1187` completely because `export_approved_options_for_cost` never asserts `{uid for uid, _ in bundle.upstream_versions} == review_graph.upstream(src_aid)`.
  - *Fix:* (1) Compute `all_safety_keys` across `bundle.pareto_options + bundle.dominated_options + bundle.rejected_options` in `export_approved_options_for_cost` and pass `required_safety_keys=all_safety_keys`; (2) fail closed on `None` for `*collision*`/`*overlap*`/`*violation_count*` unless explicitly opposite-jaw/unsegmented (`sinus` when `has_finite_canal` and `clearance_sinus_mm is None`; `canal` without `ian` when `has_finite_sinus` and `clearance_canal_mm is None`; `root` when `clearance_root_mm is None` across the whole bundle); (3) enforce exact unique `upstream_versions` coverage of `review_graph.upstream(src_aid)` and require `src_aid == artifact_id or src_aid in review_graph.a[artifact_id].depends_on`.

---

### High-Severity Blockers (`P1`: 3)

- **P1-1 (`ivn/schema_validate.py:287-315, 702-705, 823-855`) — F06 quantitative bone-density claims STILL bypass `validate_case()`:**
  - *Repro:* The following F06 claims **PASS `validate_case()` with 0 errors**:
    - In `options[0].note`, `bone_quality.note`, and `decision.rejected["opt-99"]`: `"HUraw"`, `"meanHU"`, `"850 H=U"`, `"850 H:U"`, `"D=2"`, `"Độ xám: 850"`, `"độ xám 850"`, `"gray value: 850"`, `"gray value 850"`, `"mật độ là 850"`, `"bone class 2"`, `"xương loại 2"`, `"Q&B"`.
    - In `volume.gray_values`: `"uncalibrated HU ~ 340"`, `"uncalibrated HU is 340"`, `"HUraw"`, `"850 H=U"`, `"Độ xám: 850"`, `"uncalibrated gray value: 850"`, `"uncalibrated xương loại 2"`.
  - *Root cause:* Ad-hoc regexes at `L287-315` omit camelCase/attached HU (`HUraw`, `meanHU`), omit `=`/`:` from `[\s_.\-/]*`, omit Vietnamese/English gray-value & bone-class rules (`Độ xám: 850`, `gray value: 850`, `mật độ là 850`, `xương loại 2`, `bone class 2`, `Q&B`), and `_NUMERIC_HU_RE` (`L302-306`) misses `~`/`is`/`là` between `HU` and digits — diverging from canonical `ivn.bone_quality.reject_quantitative_density` & `ivn.phi_f06_guard`.
  - *Fix:* Cross-check all narrative strings with canonical `ivn.bone_quality.reject_quantitative_density` + `ivn.phi_f06_guard` F06 rules (extending separator class to `[\s_.\-/:=|*]*` and blocking `do\s*xam\s*[:=~-]?\s*[+-]?\d`), and forbid ANY digit paired with `HU`/`Hounsfield`/`GV`/`gray value`/`độ xám`/`mật độ` inside `volume.gray_values` even under negation.

- **P1-2 (`ivn/schema_validate.py:81-235, 354-406, 638, 700-738, 895, 1101, 1134, 1176, 1315, 1567`) — PHI/DICOM identifier bypasses AND 4 zero-echo leaks in `validate_case()`:**
  - *Repro — PHI key bypasses (`options[0].metrics[k] = "SYNTH_VAL"` PASSES):* `"AdmissionID"`, DICOM Patient-group hex tags `"(0010,0010)"`, `"(0010,0020)"`, `"00100010"`, `"00100020"`, separator-injected keys `"dob.str"`, `"mrn.code"`, `"patient/name"`, `"patient:id"`, standard PHI keys `"first_name"`, `"last_name"`, `"surname"`, `"can_cuoc"`, `"chung_minh"`, and Greek sigma homoglyph keys `"acce\u03c3\u03c3ion_number"`, `"addre\u03c3\u03c3"`, `"ngay_\u03c3inh"`.
  - *Repro — PHI string-value bypasses (`options[0].note` PASSES):* `"AdmissionID: ADM-999"`, `"(0010,0010) Nguyen Van A"`, `"00100010 Nguyen Van A"` (8 digits < 9-digit threshold), `"InstitutionName: Benh vien ABC"`, `"ReferringPhysicianName: Dr. Smith"`, `"FirstName: Nguyen, LastName: An"`, `"Address: 123 Le Loi"`, `"Phone: 1234-5678"`, `"CanCuoc: ABC12345"`, `"Passport: B1234567"`, `"StudyDate: 20260101"`, `"a@b.c"`, `"+65123456"`.
  - *Repro — Overbroad path exemption (`_PHI_VALUE_EXEMPT_PATHS` `L226-234`):* `case["source"]["cbct"] = "PatientName: Nguyen Van A patient@clinic.vn 0912345678"` and `case["volume"]["sorted_by"] = "PatientName: Nguyen Van A patient@clinic.vn 0912345678"` both **PASS `validate_case()`**.
  - *Repro — Zero-echo leaks (4 paths):*
    1. `d["options"][0]["metrics"]["patient_name_vi"] = "PatientName: Nguyen Van A, 0912345678"` -> `L716` logs `<redacted_key>`, then `L738` recurses with raw `child_path = "$.options[0].metrics.patient_name_vi"`, leaking **`patient_name_vi`** at `L701`.
    2. `d["options"][0]["note"] = "PatientName: Nguyen Van A, patient@clinic.vn, 340 HU"` -> `L701` emits 0-echo PHI error, then `_check_semantic_rules` `L1176` echoes raw **`('PatientName: Nguyen Van A, patient@clinic.vn, 340 HU')`** in `SchemaValidationError` (same raw echo at `L895`, `L1101`, `L1134`, `L1315`).
    3. `d["options"][0]["metrics"]["patient_name_hu"] = "SYNTH_VAL"` -> `L716` redacts key, then `L720` & schema `propertyNames` echo **`patient_name_hu`**.
    4. Top-level `d["PatientName"] = "Nguyen Van A"` -> `L716` redacts key, then `_validate_against_schema` `L638` (and `Draft202012Validator` `L1567`) echo **`'PatientName'`**.
  - *Fix:* Include `AdmissionID`, DICOM hex tags (`(0010,[0-9a-fA-F]{4})`, `0010[0-9a-fA-F]{4}`, `(0008,0050)`, `00080050`), full `DICOM_FORBIDDEN_IDENTIFIER_TAGS` & `phi_f06_guard` markers (`first_name`/`last_name`/`surname`/`can_cuoc`/`chung_minh`/`passport`/`address`/`phone`), split tokens on all non-alnum separators (`[^A-Za-z0-9]+`), map Greek sigma / reject non-Latin letters in keys; narrow `source.cbct` & `volume.sorted_by` exemptions to strict DICOM UID (`^[0-9]+(?:\.[0-9]+)+$`) / allowlisted geometry tag tokens; propagate `f"{path}.<redacted_key>"` into `L738` recursion, never echo raw note strings in F06 errors, and **short-circuit immediately with zero-echo `SchemaValidationError` whenever `_walk_global_guards` finds any PHI violation** (before semantic/jsonschema validators can echo keys/values).

- **P1-3 (`ivn/options.py:48, 246-258`) — E2E R16 & `sinus_lift_crestal` regression breaks `tests/e2e/test_e2e_r46_r16.py` and `tests/e2e/test_e2e_full_chain.py`:**
  - *Repro 1 (`clearance_root_mm=None` crash on canonical planner outputs):* `ivn/planner.py:1948-1958` always populates `"clearance_root_mm": None` and `"clearance_root_effective_mm": None` whenever `AnatomyMasks.adjacent_roots is None` — which is the exact setup of BOTH `tests/e2e/test_e2e_r46_r16.py:1618-1623` (R16 E2E) and `tests/e2e/test_e2e_full_chain.py:1621-1626` (R16 full-chain E2E), as well as `tests/test_planner.py:293` (R46 without roots mask). Calling `build_option_presentation(res_r16, [r16_cand], g, mode="patient")` raises:
    `OptionsError: Phương án 'SYNTH-3.5x8.5__p0000__sinus_lift_lateral_0' có số đo an toàn 'clearance_root_mm'=None (không được để trống khi xuất duyệt)`.
    (`V2-138_DONE.md` did not run `tests/e2e/`; per `AGENTS.md` Rule 3, failing existing `pytest` suites blocks merge.)
  - *Repro 2 (`sinus_lift_crestal` falsely rejected):* `ivn/options.py:48` sets `_SINUS_LIFT_GRAFT_TYPES = frozenset({"sinus_lift_closed", "sinus_lift_lateral"})`, omitting `"sinus_lift_crestal"` (canonical in `ivn/planner.py:102`, `ivn/decision/adapter.py:146`, `ivn/decision/model.py:221`, `ivn/explain.py:64`, `session_state.py:303`). Valid planned `sinus_lift_crestal` candidates with `collision_sinus=True` / `clearance_sinus_mm=0.0` raise `OptionsError`.
  - *Fix:* Add `"sinus_lift_crestal"` to `_SINUS_LIFT_GRAFT_TYPES`. Allow `clearance_root* = None` ONLY when `adjacent_roots` is unsegmented across the entire candidate set (all candidates in the bundle have `clearance_root_mm is None` and `collision_root is None`, and at least one primary anatomical safety metric is finite), while still rejecting if any sibling candidate has finite `clearance_root_mm` or if `config` constrains it.

---

### Non-Blocking Findings (`P2`: 3)

- **P2-1 (`ivn/options.py:182-192, 558-571`):** (a) Directly constructed `PresentedOption(..., plan={})` (missing `diameter_mm` & `length_mm`) passes `export_approved_options_for_cost(..., config=None)` because `L187` checks `if dim_key in plan:`; (b) `_validate_result_and_candidates` (`L558-571`) allows duplicate objective metrics (`[{"metric": "cost_mvnd", "sense": "min"}, {"metric": "cost_mvnd", "sense": "max"}]`), unlike `DecisionConfig.__post_init__`.
- **P2-2 (`ivn/schema_validate.py:1239, 1249, 1298`):** Residual `P1-3` edge cases: `options=[]` still skips `if option_ids` at `L1239` & `L1298` (accepting `selected_option_id="opt-1"` and `cost.option_id="opt-1"` when `options` is empty); `review_status="approved"` with `decision=None` and `options[0].approved=True` skips `L1249`'s `dec_presented` membership check.
- **P2-3 (`ivn/review.py:298-340`):** `has_valid_human_approval()` verifies `len(_events) == len(log)` and exact `(from, to, by)` match on the *latest* entry per artifact, but does not verify non-latest entries in `log` against `_events` (`g.log[0]["by"] = "TAMPERED"` still yields `can_render == True`; cannot forge approval of unapproved or bumped versions, defense-in-depth).

---

### Verified Closed from `AUDIT_V2138.md`
- **`P0-2` (`ivn/review.py`, `ivn/options.py`):** Closed — `art.version = 2` alone, `_events.clear()`, `_events.pop()`, forged `log` without `_events`, and `log[-1]` `(artifact, from, to, by)` mismatches ALL fail closed (`can_render == False`, export raises `OptionsError`).
- **`P1-4` (`ivn/review.py`, `session_state._decode_gate`):** Closed — direct `transition(..., "superseded")` raises `ReviewError`, and `new_version()` + `_encode_gate` + `_decode_gate` round-trips cleanly (`restored.graph.log == gate.graph.log`, `len(_events) == len(log)`, approved `can_render() == True`).
- **`P2-1` (`ivn/review.py` `is_ai_actor`):** Closed — `'σystem'`, `'ςystem'`, `'Σystem'`, non-Latin letters (`'𝐚𝐢'`), `'o1'`, `'o3'`, `'qwen'`, `'grok'` all blocked; `'BS. Ái'` (NFC & NFD) and `'dr.claudette'` preserved.
- **`P2-2` (`ivn/review.py` `ReviewGraph.add()`):** Closed — post-init mutated `Artifact` (`version=-5/0/True`, `state='approved'/'bogus'`, empty/invisible `id`, self-dep) all rejected inside `add()`.
- **Original `P0-1` sub-vectors 1–4 (`ivn/options.py`):** No-config `clearance_ian_mm=1.0`, multi-safety-key `NaN/±Inf/None/bool` (`corrupt_safety_keys` captured pre-freeze), negative/zero safety distances & `collision_*=True`, unversioned `source_artifact_id=None`, and `DecisionResult(objectives=[])` all verified closed.
- **Original `P1-3` sub-vectors 1–4 (`ivn/schema_validate.py`):** `clinician_approval.status=="approved"` vs `review_status != "approved"`, `options[*].approved=True` with non-approved `opt.review_status` or unlisted in `decision.presented`, `selected_option_id` when `presented==[]`, and NFC/NFD/NFKC duplicate IDs across `measurements`/`options`/`implant_candidates`/`artifacts` all verified closed.
- **Clean Positive Controls (`ivn/schema_validate.py`):** Raw 64-hex SHA-256 hashes (including substrings `d2`/`00100010`/`0123456789`), valid non-numeric EN/VN CBCT gray-value disclaimers, and clean Vietnamese clinical notes (`"Chủ động điều chỉnh hướng đặt trụ 3D, dự phòng 2 mm, BS. Ái đã kiểm tra"`) all pass cleanly.
