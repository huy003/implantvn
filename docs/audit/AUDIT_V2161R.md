VERDICT: FAIL
Audited Commit SHA: 9e4780bb
Main Base SHA: 9bbd2f86
Finding Counts: P0: 0 | P1: 1 | P2: 3 | P3: 2
Auditor: Neon Extra (independent opposite-model adversarial re-audit of `Carbon High` `V2-161 R2` on branch `team/AUDIT-V2161`)

## Executive Verdict
- **Prior `AUDIT_V2161.md` Gate Cleared (`9/9` closed; `0` P0 remaining), BUT `V2-161 R2` Introduced 1 New P1 Runtime Regression (`VERDICT: FAIL`):**
  - Every single one of the 9 prior findings from `docs/audit/AUDIT_V2161.md` (`P0-1`, `P0-2`, `P1-1`, `P1-2`, `P1-3`, `P2-1`, `P2-2`, `P2-3`, `P3-1`) is **verified closed** via live adversarial probes across `implant_edit.py`, `reg_step.py`, `shell_logic.py`, `workflow_gate.py`, `chairside_export.py`, and `chairside_flow.py`.
  - However, the `P1-1` fix in `shell_logic.py` introduced a **deterministic `P1` runtime crash (`NameError: name 'pose' is not defined`)** at `slicer/ImplantVN/ImplantVNLib/logic/shell_logic.py:1031-1034` inside `ShellSession.export_xnav_research` (likely from an unintended multi-match edit on `b = self.demo_bundle`), unconditionally crashing every valid synthetic/demo XNav export and breaking `slicer/ImplantVN/tests/test_demo_scene.py:580` (`test_xnav_research_export_goes_through_review_gate`) and the Slicer UI XNav export action (`slicer/ImplantVN/ImplantVNLib/ui/main_shell.py:1068`).
  - Once `P1-1` (4 stray lines at `shell_logic.py:1031-1034`) is fixed and covered by a positive-path `export_xnav_research` test, the `P0==0 && P1==0` gate is clear.

---

## Closure Matrix for All 9 Prior Findings (`AUDIT_V2161.md`)

| Prior ID | Scope | Status | Verification Evidence on `9e4780bb` |
|---|---|---|---|
| `P0-1` | `implant_edit.py` (`maxillary_sinus` / `adjacent_roots` `UNKNOWN`, parallel/`1e200` `bl_dir_lps` wipeout, mandible air-floating, empty-bone FOV, forged `PASS`/`NaN`/`np.bool_`) | **CLOSED** | Unmeasurable `maxillary_sinus`/`adjacent_roots` (shape mismatch or shifted affine) blocked unconditionally (`:1245-1277`) even with `gating=False`; parallel/`1e200`/bool/`10**400`/zero `bl_dir_lps` isolated via `_perp_dummy` (`:925-966`) preserving `collision_sinus=True` and still blocking non-colliding parallel `bl_dir_lps` (`:1221`); mandible air-floating (`bone_containment_ratio=0.0`, with and without `bl_dir_lps`) blocked (`:1200-1203, 1219-1231`); empty-bone out-of-FOV runs `_implant_inside_volume_fov` first (`:831-834`); forged `PASS`/empty-rows/`np.bool_(True)`/`NaN`/`Inf`/`10**400` blocked (`:1151-1180`). |
| `P0-2` | `reg_step.py` (zero-echo PHI/F06 in `p2v_diagnostics` & `dual_scan_diagnostics`, bool `SE(3)` matrices, uncaught `OverflowError` on `10**400`) | **CLOSED** | `_checked_diag_pose` (`:744-751`) + `_checked_pose` (`:317-345`) + `_reject_bool_input` (`:629-663`) reject string PHI matrices, `np.eye(4, dtype=bool)`, nested bool lists, `__array__`, `__array_interface__`, 2D `memoryview(bool)`, `10**400`, and `1e200` with closed static zero-echo `RegistrationError`. |
| `P1-1` | `shell_logic.py` (`_render_draft_pdf` / `export_draft_report` `LyingF06Str`/`SneakyF06Obj`, `_reject_phi_in_sections` ordering, zero-echo F06) | **CLOSED** *(introduced new `P1-1` regression at `:1031`)* | `_reject_phi_in_sections` runs first (`:270`); exact `type(s) is str` + exact plain `dict`/`list`/`tuple`/`bool`/`int`/finite `float` enforced in `_strip_implant_dims` (`:239-263`) and `export_draft_report:961`; closed zero-echo F06 `WorkflowGateError` (`:280`); verified on both pure-Python fallback and mocked Qt `QPrinter` paths, including simulated drill protocol table (`real_lower` with `lower_teeth`). |
| `P1-2` | `workflow_gate.py`, `chairside_export.py` (combining-mark AI spoofs vs Vietnamese `"BS. Nguyễn Văn Ái"`, `LyingStr`) | **CLOSED** | `_clean_actor_text` + NFD stripping (`:49-116`) blocks `c\u0308laude`, `ch\u0301atgpt`, `g\u0301pt`, `l\u0301lm`, `b\u0301ot`, `a\u0308i`, `a\u0301.i\u0308.`, `o\u03081-preview`, `deskC\u0308odex6`, `c\u200blaude`, `cl\u00adaude`, and `LyingStr` (`type(actor) is not str`, `:77, 121-124`) across `WorkflowGate` and `chairside_export.require_export`, while preserving NFC/NFD `"BS. Nguyễn Văn Ái"`, `"BS. NGUYỄN VĂN ÁI"`, `"BS. Lê Hoàng Hải"`, `"Bác sĩ Trần Đại"`, `"Dr. Claudette"`, `"Dr. A1"`. |
| `P1-3` | `shell_logic.py`, `implant_edit.py` (`patient_consultation` / `intake_blocked` / `preview_mode` locks on `bind_demo_decision_panel` & direct `PlacementEditor`) | **CLOSED** | `bind_demo_decision_panel` (`:825-876`) and `_decision_approval_guard` (`:793-823`) block read-only `patient_consultation`, `intake_blocked` (audit + demo), and real-case `preview_mode` with zero `real_decision_pose`/`ekb_real_panel.jsonl` writes; `PlacementEditor.edit_blocker()` (`implant_edit.py:1529-1530`) enforces `gate.is_preview_mode`. |
| `P2-1` | `implant_edit.py` (`bl_dir_lps` mixed bool, `10**400`, `1e200`, unit normalization) | **CLOSED** | `_parse_valid_bl_dir_lps` (`:716-744`) rejects mixed bool/float, `10**400`, `1e200`, `MaskedArray`, `__array_interface__` bools, and normalizes valid vectors (e.g. `(2,0,0) -> (1,0,0)`). |
| `P2-2` | `reg_step.py` (`_reject_bool_input` `__array__`/2D `memoryview`; `p2v`/`dual_scan` non-emitted fields & `observability_ratio`) | **CLOSED** | Rejects `_FakeBoolArr`, `_FakeBoolInterface`, 2D `memoryview(bool)`; validates 6x6 symmetric PSD `information_matrix` (`:778-791`), `center_lps_mm` (`:794-798`), `observability_ratio in [0, 1]` (`:730-741`), `|t| <= 1e100`, `best_candidate` (`:1428-1429`), and `seconds` (`:1431-1438`). |
| `P2-3` | `shell_logic.py`, `workflow_gate.py` (bool step indices) | **CLOSED** | `ShellSession.step_available(True/False)` (`:741`) and `WorkflowGate.step_spec(True/False)` (`:335`) raise `WorkflowGateError`. |
| `P3-1` | `implant_edit.py` (undefined `Vec3` annotation) | **CLOSED** | Replaced with `Optional[Tuple[float, float, float]]` (`:641`); zero `Vec3` references remain. |

---

## Blocking Findings (`P0`: 0, `P1`: 1)

### `P1-1` — `shell_logic.py`: Unconditional `NameError: name 'pose' is not defined` regression in `ShellSession.export_xnav_research`
- **Location:** `slicer/ImplantVN/ImplantVNLib/logic/shell_logic.py:1031-1036`
- **Root Cause:** During `V2-161 R2`, the `pose.catalog_ref` guard intended for `export_draft_report` (`shell_logic.py:961-965`, right above `b = self.demo_bundle`) was also inserted verbatim right above `b = self.demo_bundle` inside `export_xnav_research` (`shell_logic.py:1031-1035`), including the `"nội dung PDF nháp"` error string:
  ```python
  # slicer/ImplantVN/ImplantVNLib/logic/shell_logic.py:1029-1036
  from ivn.xnav_case_export import export_xnav_research

  if pose.catalog_ref is not None and type(pose.catalog_ref) is not str:
      raise WorkflowGateError(
          "Vi phạm F06 / kiểu dữ liệu trong nội dung PDF nháp: catalog_ref phải là str thuần hoặc None"
      )
  b = self.demo_bundle
  imp = b.selected_implant
  ```
  `pose` is never defined anywhere in `export_xnav_research` (verified via Python `symtable` and `ast`: local/arg bindings are `['_updated', 'actor', 'b', 'blocked', 'dest_dir', 'export_real_xnav', 'export_xnav_research', 'fault', 'imp', 'self', 'sync_clinician_canal_checked']`).
- **Impact:** Every valid call to `ShellSession.export_xnav_research(dest_dir, actor)` on a non-real (synthetic/phantom/demo) bundle that clears Steps 1–9 and safety gates unconditionally crashes with `NameError: name 'pose' is not defined`. Directly breaks:
  - Slicer UI XNav export button (`slicer/ImplantVN/ImplantVNLib/ui/main_shell.py:1068`), and
  - Existing test `slicer/ImplantVN/tests/test_demo_scene.py:580` (`test_xnav_research_export_goes_through_review_gate`, which was skipped where `matplotlib` is absent).
- **Verified Live Repro:**
  ```python
  b = _synth_phantom_bundle(tmp_path / "ph_xnav")
  sess = ShellSession(pathway="mandible", workflow_mode="audit")
  sess.load_demo_bundle(b)
  _approve_all_steps(sess)
  sess.export_xnav_research(tmp_path / "xnav_out", "BAC-SI-TAI-MAY")
  # -> NameError: name 'pose' is not defined (at shell_logic.py:1031)
  ```
- **Required Fix:**
  - Remove lines `1031-1034` from `export_xnav_research` (and optionally validate `imp.catalog_ref` *after* `imp = b.selected_implant` at `:1036` with an XNav-appropriate `WorkflowGateError` message if `imp.catalog_ref is not None and type(imp.catalog_ref) is not str`).
  - Add a positive-path phantom `export_xnav_research` regression test to `tests/test_v2_161_slicer_logic1_p0_governance_and_safety_hotfix.py`.

---

## Non-Blocking Findings (`P2`: 3, `P3`: 2)

- **`P2-1` (`slicer/ImplantVN/ImplantVNLib/logic/implant_edit.py:1175-1182, 1201, 1211, 1233-1277`, `safety_report_blocker` defense-in-depth):**
  1. Forged `SafetyReport` metric type gaps: `clearance_canal_effective_mm` (`:1236`), `clearance_root_effective_mm` (`:1253`), and `clearance_sinus_effective_mm` (`:1270`) only check `is None`, accepting forged `bool` (`True`) or `str` (`"safe"`) values; `bone_containment_ratio` (`:1201, 1211`) skips `bool`/`np.bool_`, so `metrics={"bone_containment_ratio": False}` bypasses both `<= 0.0` and `is None`; `metrics={"collision_canal": 1}` (int `1`) bypasses `_is_true_collision` when `"mandibular_canal"` is absent from `ctx_masks`.
  2. When `ctx.clinician_canal_error` is set on an unconstrained `EditContext` (no gating canal constraint) and `"mandibular_canal"` is absent from `ctx.masks`, `safety_report_blocker` returns `None` (`:1182` requires `r.gating`, `:1233` checks only `"mandibular_canal" in ctx_masks` rather than also checking `ctx.clinician_canal` / `ctx.clinician_canal_error`).
  - *Repro:* `SafetyReport(rows=(CheckRow("min_bone_wall_effective_mm", "Thành xương", 2.0, PASS, ">= 1.0", "", True),), verdict=PASS, metrics={"min_bone_wall_effective_mm": 2.0, "bone_containment_ratio": False, "collision_sinus": False, "clearance_sinus_effective_mm": True, "collision_root": False, "clearance_root_effective_mm": 3.0}, reasons={})` -> `safety_report_blocker(rep, ctx_max)` returns `None`.
- **`P2-2` (`slicer/ImplantVN/ImplantVNLib/logic/reg_step.py:649-650, 695, 1080, 1268`, object-array bool recursion, `manual_parameters` bool, & raw frame/pathway echo):**
  1. `_reject_bool_input` (`:649-650`) checks `isinstance(x, (bool, np.bool_))` on `value.flat` without recursing, so `arr = np.empty(3, dtype=object); arr[:] = [np.array(True), 0.0, 0.0]` is accepted by `manual_transform(np.eye(4), arr, [0,0,0], [0,0,0])` (`t=[1.0, 0.0, 0.0]`).
  2. `manual_parameters(np.eye(4), np.eye(4), [True, 0.0, 0.0])` (`:695`) omits `_reject_bool_input(pivot_lps, "pivot_lps")` and accepts booleans.
  3. `volume_from_bundle` (`:1080`) and `teeth_target_from_bundle` (`:1268`) interpolate raw `{frame_val!r}` / `{pathway!r}` into `RegistrationError`, echoing untrusted string payloads (e.g. `meta={"frame": "PatientName=Nguyen_Van_A_0912-345-678"}`).
- **`P2-3` (`slicer/ImplantVN/ImplantVNLib/logic/workflow_gate.py:92-116`, `is_ai_actor` versioned combining-mark `"ai"` & Cyrillic homoglyphs):**
  - `is_ai_actor("a\u0308i2")` returns `False` because `_AI_STRIPPED_TOKENS` excludes `"ai"`, so `stripped_stem == "ai"` / `stripped == "ai2"` misses both `_AI_STRIPPED_TOKENS` and `_AI_STRIPPED_VERSIONED` (`"a\u0308i"` and `"ai2"` are both blocked). Cyrillic/Greek homoglyph spoofs (`"\u0441laude"`, `"g\u0440t"`, `"\u0430i"`) also return `False` (consider applying `_CONFUSABLE_MAP` from `ivn.phi_f06_guard` on the secondary stripped scan).
- **`P3-1` (`slicer/ImplantVN/ImplantVNLib/logic/workflow_gate.py:24, 99-115`):**
  - Stripping all diacritics against 3-char `_AI_STRIPPED_TOKENS` (`"bot"`, `"nan"`) rejects rare Vietnamese diacriticized given names containing `"Bột"` (`"BS. Nguyễn Thị Bột"`) or `"Nân"`/`"Năn"` (`"BS. Trần Văn Nân"`).
- **`P3-2` (`slicer/ImplantVN/ImplantVNLib/logic/shell_logic.py:689-703`):**
  - `ShellSession.step_lock_reason(True)` accepts `bool` (resolving `locks.get(True)` to `locks[1]`), inconsistent with `step_available`, `step_available_strict`, `select_step`, and `WorkflowGate.step_spec`.

---

## Verified Gate & Test Execution Evidence

| Check | Result | Evidence |
|---|---|---|
| `tests/test_v2_161_slicer_logic1_p0_governance_and_safety_hotfix.py` + `slicer/ImplantVN/tests/{test_implant_edit,test_reg_step,test_slicer_shell}.py` (in-memory fail-closed `pydicom` stub) | **PASS** | `81 passed, 3 skipped, 0 failed` (`3 skipped` = external real demo bundles / optional deps outside sandbox). |
| `slicer/ImplantVN/tests/test_v2_ux_chairside.py` (in-memory fail-closed `pydicom` stub) | **PASS** | `13 passed, 0 failed`. |
| Python 3.9 AST (`ast.parse(..., feature_version=(3, 9))`) on all 6 logic modules + `test_v2_161` | **PASS** | `AST_39_OK` on all 7 files. |
| `symtable` undefined-name scan across all 6 logic modules | **FAIL (`P1-1`)** | Caught `UNDEFINED GLOBAL ... shell_logic.py (export_xnav_research line 1003): pose` (`LOAD pose at shell_logic.py:1031:11, :1031:49`). |
| `scripts/check_portability.py ivn slicer scripts` | **PASS** | `OK: 0 portability violations found.` |
| `scripts/check_windows_readiness.py ivn slicer scripts` | **PASS** | `Windows readiness: 274 files, 0 findings (advisory)`. |
| Adversarial probe suite (suites 1–4: `implant_edit`, `reg_step`, `shell_logic` pure-Python + mocked Qt `QPrinter`, `workflow_gate`, `chairside_export`) | **FAIL (`P1-1`)** | All 9 prior `AUDIT_V2161` repros confirmed closed; live-reproduced `P1-1` (`NameError`), `P2-1..P2-3`, and `P3-1..P3-2`. |
