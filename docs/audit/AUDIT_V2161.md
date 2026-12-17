VERDICT: FAIL
Audited Commit SHA: 7907f1e
Main Base SHA: 0cb110f
Finding Counts: P0: 2 | P1: 3 | P2: 3 | P3: 1
Auditor: Neon Extra (independent opposite-model adversarial audit of `Carbon High` `V2-161` on branch `team/AUDIT-V2161`)

## Executive Verdict
- **P0/P1 Gate NOT Cleared (`VERDICT: FAIL`):** While `V2-161` (`7907f1e`) closes the originally reported counterexamples and makes solid improvements (exact `SE(3)`-invariant analytic `_implant_inside_volume_fov`, removal of pre-gating bone-wall `round(..., 3)`, strict `implant_kind` check in `require_plan_matches_approved`, `WorkflowGate` intake/read-only locks, `reg_step` frame/pathway/bone-mask validation, `guide_export_step.reset()` and UTC cost catalog validation), independent adversarial probing uncovered **2 P0** and **3 P1** live-reproducible bypasses across the modified files:
  1. **`P0-1` (`implant_edit.py`):** Real maxilla `maxillary_sinus` `UNKNOWN` blocker is dead code (`gating=True` never holds for `clearance_sinus_effective_mm` under `constraints_from_approved`), letting BOTH unmeasurable `maxillary_sinus` AND a **directly colliding `maxillary_sinus` wiped out by parallel/huge `bl_dir_lps`** pass `safety_report_blocker` and `real_plan._require_export`; plus mandible implant floating in air (`bone_containment_ratio=0.0`, gating `min_bone_wall_effective_mm=UNKNOWN`), empty-bone out-of-FOV, forged `SafetyReport`, and `np.bool_(True)` collision bypasses.
  2. **`P0-2` (`reg_step.py`):** Both `p2v_diagnostics` and `dual_scan_diagnostics` **echo raw PHI/F06 verbatim** in `RegistrationError` when `T_lps_from_ios`/`transform_denture_to_cbct` contains a string, **accept boolean `SE(3)` matrices** (`np.eye(4, dtype=bool)` and nested Python `bool` lists), and leak **uncaught `OverflowError`** on `10**400` in the transform.
  3. **`P1-1` (`shell_logic.py`):** `_render_draft_pdf` / `_strip_implant_dims` F06 guard is bypassed by a `str` subclass overriding `__str__` (proven end-to-end via `export_draft_report`) or a non-`str` object, writing literal `"850 HU Misch D2"` into the PDF content stream; plus raw PHI dict-key echo when `reject_quantitative_density` executes before `_reject_phi_in_sections`.
  4. **`P1-2` (`workflow_gate.py`):** Uncomposed Unicode combining diacritics split tokens in `_actor_tokens` (`re.findall(r"[^\W_]+", ...)`), so `is_ai_actor` returns `False` for `"c\u0308laude"`, `"ch\u0301atgpt"`, and 3-char diacritic spoofs `"g\u0301pt"`, `"l\u0301lm"`, `"b\u0301ot"` (all accepted by `WorkflowGate.approve_step` and `chairside_export.require_export`); plus `LyingStr` returns `"claude"` from `assert_human_clinician`.
  5. **`P1-3` (`shell_logic.py`, `implant_edit.py`):** `ShellSession.bind_demo_decision_panel` mutates `real_decision_pose` and writes `ekb_real_panel.jsonl` in read-only `patient_consultation` mode (and binds under `demo_mode + intake_blocked`); `PlacementEditor.edit_blocker()` ignores `gate.is_preview_mode`, allowing direct `PlacementEditor(preview_only=False)` to mutate `ReviewGraph`.

---

## Blocking Findings (`P0`: 2, `P1`: 3)

### `P0-1` — `implant_edit.py`: Real-case `maxillary_sinus` `UNKNOWN` & colliding-sinus wipeout export bypass (+ mandible air-floating / forged-report bypasses)
- **Locations:**
  - `slicer/ImplantVN/ImplantVNLib/logic/implant_edit.py:1045-1052` (`safety_report_blocker` `missing_sinus` check requires `r.gating`)
  - `slicer/ImplantVN/ImplantVNLib/logic/implant_edit.py:1106-1117` (`evaluate_pose` emits non-constrained `clearance_sinus_effective_mm` with `gating=False`, matching `slicer/ImplantVN/ImplantVNLib/logic/real_unlock.py:364-369` where `constraints_from_approved` never creates a `clearance_sinus_effective_mm` constraint)
  - `slicer/ImplantVN/ImplantVNLib/logic/implant_edit.py:630-646` (`_from_real_bundle` loads masks without grid/affine check and accepts parallel/`1e200` `bl_dir_lps`)
  - `slicer/ImplantVN/ImplantVNLib/logic/implant_edit.py:740-749, 826-851` (`_walls_and_containment` skips `_implant_inside_volume_fov` when `bone` is empty; `measure_pose` `AdapterError` on bad `bl_dir_lps` wipes `collision_sinus` to `None`)
  - `slicer/ImplantVN/ImplantVNLib/logic/implant_edit.py:1005-1030` (`safety_report_blocker` trusts `report.verdict` without checking `rows` for `FAIL`, checks `collision_* is True` missing `np.bool_(True)`, does not check non-finite metrics)
- **Verified Repros:**
  1. **Unmeasurable `maxillary_sinus` bypasses export gate:** On a real maxilla `RealSampleBundle` with `approved` values and `masks["maxillary_sinus"]` having mismatched shape `(10, 10, 10)` OR a shifted affine (`MaskLayer(..., shifted_aff)`), `EditContext.from_bundle(b, (), approved, preview_only=False)` retains `"maxillary_sinus"` in `ctx.masks`, `evaluate_pose` produces `collision_sinus=None`, `clearance_sinus_effective_mm=None`, `CheckRow(key="clearance_sinus_effective_mm", status="UNKNOWN", gating=False)`, `verdict="UNKNOWN"`. **`safety_report_blocker(rep, ctx)` returns `None` and `real_plan._require_export(sess, DOCTOR, "XNav")` SUCCEEDS.**
  2. **Directly COLLIDING `maxillary_sinus` wiped out by `bl_dir_lps` bypasses export gate:** On a real maxilla bundle where `maxillary_sinus` directly collides with `pose` (`axis_lps=(0, 0, 1)`) and `meta["bl_dir_lps"]` is `(0.0, 0.0, 1.0)` (parallel) OR `(1e200, 0.0, 0.0)` (passes `norm > 1e-9` at line 643 as `inf > 1e-9`), `build_candidate` raises `AdapterError` in `measure_pose:847`, wiping `metrics["collision_sinus"] = None` and `clearance_sinus_effective_mm = None`. **`safety_report_blocker` returns `None` and `real_plan._require_export` SUCCEEDS on an implant embedded inside the maxillary sinus.**
  3. **Mandible implant floating in air outside bone bypasses export gate:** On a real mandible bundle with `approved` values and `bl_dir_lps=(1, 0, 0)`, placing `EditPose((2.5, 2.5, 4.0), (0, 0, 1), 2.0, 8.0)` inside FOV but completely outside mandible bone yields `bone_containment_ratio=0.0`, `CheckRow("min_bone_wall_effective_mm", value=None, status="UNKNOWN", gating=True, reason_vi="không đo được thành xương: trục implant ra ngoài xương...")`, `verdict="UNKNOWN"`. **`safety_report_blocker` returns `None` and `real_plan._require_export` SUCCEEDS.**
  4. **Additional fail-open bypasses in `safety_report_blocker`:**
     - Forged `SafetyReport(rows=(CheckRow(..., status=FAIL, gating=True),), verdict=PASS, ...)` -> returns `None`.
     - `metrics={"collision_canal": np.bool_(True), "collision_root": np.bool_(True), "collision_sinus": np.bool_(True)}` -> `is True` evaluates `False` -> returns `None`.
     - Forged `SafetyReport` with `float("nan")` metric and `verdict=PASS` -> returns `None`.
     - Empty `bone` mask returns early at `implant_edit.py:743` before `_implant_inside_volume_fov` (`:746`), and `measure_pose:846` emits `"ngoài ảnh"` (not matched by `_is_fov_reason:1020-1025`), so out-of-FOV `(500, 500, 500)` returns `None` on unconstrained `EditContext`.
- **Required Fix:**
  - In `safety_report_blocker`: (a) when `"maxillary_sinus" in ctx_masks` (or `"adjacent_roots" in ctx_masks`), block whenever `report.metrics.get("collision_sinus") is None` or `report.metrics.get("clearance_sinus_effective_mm") is None` (and likewise for `adjacent_roots`) **regardless of `r.gating`**; (b) normalize collision checks with `bool(val)` when `isinstance(val, (bool, np.bool_))`; (c) reject any `report.verdict not in {PASS, FAIL, UNKNOWN}`, any row with `r.gating and r.status == FAIL`, and any non-finite numeric metric (`NaN`/`Inf`); (d) block gating `min_bone_wall_effective_mm == UNKNOWN` when caused by axis-out-of-bone/bone-measurement failure (or when `bone_containment_ratio == 0.0`); (e) run `_implant_inside_volume_fov` BEFORE the empty-bone early return in `_walls_and_containment` (`implant_edit.py:740-749`), and avoid letting a parallel `bl_dir_lps` abort clearance/collision computation in `measure_pose` (pass `_perp_dummy(pose.axis_lps)` when `bl_dir_lps` is parallel to `axis_lps` for non-ridge metrics, or fail-closed on parallel `bl_dir_lps`!).

### `P0-2` — `reg_step.py`: Raw PHI/F06 zero-echo violation + boolean `SE(3)` transform acceptance + uncaught `OverflowError` in `p2v_diagnostics` & `dual_scan_diagnostics`
- **Locations:**
  - `slicer/ImplantVN/ImplantVNLib/logic/reg_step.py:317-326` (`_checked_pose`)
  - `slicer/ImplantVN/ImplantVNLib/logic/reg_step.py:756-759` (`p2v_diagnostics`)
  - `slicer/ImplantVN/ImplantVNLib/logic/reg_step.py:1320-1323` (`dual_scan_diagnostics`)
- **Verified Repros:**
  1. **Zero-echo PHI/F06 leak (`P0`):** Passing `phi_mat = [[1, 0, 0, "PatientName=Nguyen_Van_A_0912-345-678_850HU"], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]` as `T_lps_from_ios` to `p2v_diagnostics(...)` OR as `transform_denture_to_cbct` to `dual_scan_diagnostics(...)` raises `RegistrationError` whose message verbatim echoes the raw PHI/F06 payload:
     - `"T_lps_from_ios không phải biến đổi cứng SE(3): could not convert string to float: 'PatientName=Nguyen_Van_A_0912-345-678_850HU'"`
     - `"transform_denture_to_cbct không phải biến đổi cứng SE(3): could not convert string to float: 'PatientName=Nguyen_Van_A_0912-345-678_850HU'"`
  2. **Boolean `SE(3)` matrix accepted:** Passing `np.eye(4, dtype=bool)` OR nested Python `bool` list `[[True, False, False, False], ...]` to BOTH `p2v_diagnostics` and `dual_scan_diagnostics` **PASSES** silently because `_checked_pose` casts `np.asarray(pose, dtype=np.float64)` without rejecting booleans.
  3. **Uncaught `OverflowError`:** Passing `[[1, 0, 0, 10**400], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]` to BOTH `p2v_diagnostics` and `dual_scan_diagnostics` raises uncaught `OverflowError: int too large to convert to float` instead of `reg.RegistrationError` (`OverflowError` omitted from the `except` tuple at `:758` and `:1322`).
- **Required Fix:**
  - Call strict bool rejection (including `__array__` / `memoryview` / nested sequences) before `_checked_pose`, catch `(frames.FrameError, TypeError, ValueError, OverflowError)` in both diagnostics functions, and emit a **closed static error string** (never interpolating `{exc}`) to guarantee zero PHI/F06 echo.

### `P1-1` — `shell_logic.py`: F06 density guard bypass in `_render_draft_pdf` / `export_draft_report` + PHI dict-key echo
- **Locations:**
  - `slicer/ImplantVN/ImplantVNLib/logic/shell_logic.py:238-261` (`_strip_implant_dims`, `_render_draft_pdf`)
- **Verified Repros:**
  1. **End-to-end F06 bypass writing `"850 HU Misch D2"` into exported draft PDF:** Define `class LyingF06Str(str): def __str__(self): return "850 HU Misch D2"` and set `sess.draft_implant_pose = EditPose((12, 12, 4), (0, 0, 1), 4.0, 8.0, catalog_ref=LyingF06Str("CAT-SAFE"))`. `_strip_implant_dims` runs `re.sub` on base `str` storage (`"CAT-SAFE"`), passing `reject_quantitative_density`, while `render_sections_pdf` / QPrinter calls `_coerce_pdf_text` -> `str(val)` -> **`"850 HU Misch D2"`**. Verified by decompressing PDF content streams: `export_draft_report` wrote the literal text `"850 HU Misch D2"` into `report_real_lower_DRAFT.pdf`. The same bypass succeeds directly on `_render_draft_pdf` with any non-`str` object (`class SneakyF06Obj: def __str__(self): return "850 HU Misch D2"`), which `reject_quantitative_density` skips.
  2. **PHI echo via F06 dict key:** Calling `_render_draft_pdf([{"title": "T", "notes": [], "items": [], "PatientName_Nguyen_Van_A_density": 1}], "SYNTH-1", out)` runs `reject_quantitative_density` BEFORE `_reject_phi_in_sections` (`:269`) and interpolates `{exc}` at `:260`, echoing `'PatientName_Nguyen_Van_A_density'` in `WorkflowGateError`.
- **Required Fix:**
  - Run `_reject_phi_in_sections(sections, case_id)` BEFORE F06 scanning, normalize/coerce all leaf text (using `_coerce_pdf_text` / exact `str` conversion) before `_strip_implant_dims` + `reject_quantitative_density` (rejecting `str` subclasses or scanning BOTH base `str` and `str(val)`), and raise a fixed zero-echo `WorkflowGateError` message on F06 violations.

### `P1-2` — `workflow_gate.py`: Uncomposed combining-diacritic token-split bypass in `is_ai_actor` + `LyingStr` return spoofing in `assert_human_clinician`
- **Locations:**
  - `slicer/ImplantVN/ImplantVNLib/logic/workflow_gate.py:44-45, 61-103` (`_actor_tokens`, `is_ai_actor`, `assert_human_clinician`)
- **Verified Repros:**
  1. **Uncomposed combining marks split tokens in `_actor_tokens`:** Because Python `re` treats Unicode combining marks (`Mn`) as `\W`, any combining mark without a precomposed `NFKC` character splits the token in `re.findall(r"[^\W_]+", name)`:
     - `is_ai_actor("c\u0308laude")` -> `["c", "laude"]` -> **`False`**!
     - `is_ai_actor("ch\u0301atgpt")` -> `["ch", "atgpt"]` -> **`False`**!
     - 3-char diacritic spoofs `"g\u0301pt"`, `"l\u0301lm"`, `"b\u0301ot"` fail `len(stripped) >= 4` (`:87`) -> **`False`**!
     - **End-to-end:** `WorkflowGate().approve_step(1, "c\u0308laude")` **SUCCEEDS** (`state='approved'`, `log[-1]['by'] == 'c̈laude'`), and `chairside_export.require_export(sess_demo, "c\u0308laude")` **SUCCEEDS**!
  2. **`LyingStr` spoofing in `assert_human_clinician`:** `class LyingStr(str): def __str__(self): return "claude"`. `is_ai_actor(LyingStr("BAC-SI-TAI-MAY"))` inspects base `str` storage (`False`), then `assert_human_clinician:102` returns `str(actor).strip()` == **`"claude"`**, and `chairside_export.require_export(sess_demo, LyingStr("BAC-SI-TAI-MAY"))` **SUCCEEDS**!
- **Required Fix:**
  - Tokenize on `[^\W_]` **preserving attached combining marks (`(?:[^\W_][\u0300-\u036f\p...])` or strip `Mn` on a secondary scan copy while excluding short Vietnamese tokens like `"ái"`/`"hải"`/`"đại"` only for exact 2-char `"ai"` rather than skipping all `<4`-char tokens like `gpt`/`llm`/`bot`, and check `type(actor) is str` or return `str.__str__(actor).strip()` in `assert_human_clinician`).

### `P1-3` — `shell_logic.py` & `implant_edit.py`: Incomplete read-only `patient_consultation`, `intake_blocked`, and `preview_mode` locks
- **Locations:**
  - `slicer/ImplantVN/ImplantVNLib/logic/shell_logic.py:771-833` (`_decision_approval_guard`, `bind_demo_decision_panel`)
  - `slicer/ImplantVN/ImplantVNLib/logic/implant_edit.py:1297-1314` (`PlacementEditor.edit_blocker`)
  - `slicer/ImplantVN/ImplantVNLib/logic/workflow_gate.py:463, 505, 603, 619` (`allow_preview=True` on 4 mutators)
- **Verified Repros:**
  1. **Read-only `patient_consultation` mutation via `bind_demo_decision_panel`:** After approving Steps 1..9 and calling `sess.switch_mode("patient_consultation")` on a real case, `sess.bind_demo_decision_panel(panel, DOCTOR)` returns `True`, mutates `sess.real_decision_pose` (`None -> pose`), writes `ekb_real_panel.jsonl` on disk (`1` record written), and `_decision_approval_guard` (`:771-790`) returns `None` (never checks `self.layers.mode != "clinician"`).
  2. **`demo_mode + intake_blocked` bypass in `bind_demo_decision_panel`:** At `shell_logic.py:817`, `if not (self.demo_mode or self.gate.can_open_step(8))` evaluates `self.demo_mode` as `True` even when `self.gate.is_intake_blocked` is `True`, bypassing the intake block and binding the phantom decision panel with `upstream_approved=True`.
  3. **Direct `PlacementEditor` ignores `gate.is_preview_mode`:** `PlacementEditor(ctx, gate_with_preview_mode, pose, actor_provider=..., step_available=lambda _: True, delay_ms=0, preview_only=False).set_platform(...)` mutates `ReviewGraph` (`version 1 -> 2, state='edited_by_clinician'`) because `edit_blocker()` (`:1297-1314`) omits `gate.is_preview_mode` while `gate.record_placement_edit` allows `allow_preview=True`. (Note: `build_editor_for_session:1848` blocks this via `session.demo_mode`, and `allow_preview=True` on `WorkflowGate` was retained for legacy `CLINIC_DATA_KIND` CS-2 tests in `test_v2_61`/`test_v2_65`; setting `gate.set_preview_mode(self.demo_mode and not self.is_clinic_case())` and checking `gate.is_preview_mode` in `PlacementEditor.edit_blocker()` closes this cleanly without breaking CS-2 clinic tests.)

---

## Non-Blocking Findings (`P2`: 3, `P3`: 1)

- **`P2-1` (`slicer/ImplantVN/ImplantVNLib/logic/implant_edit.py:638-646`, `_from_real_bundle` `bl_dir_lps` validation):**
  - Mixed bool/float `bl_dir_lps=[True, 0.0, 0.0]` upcasts to `float64` in `np.asarray(bl_raw)`, defeating `raw_bl_arr.dtype != np.dtype(bool)` and accepting `(1.0, 0.0, 0.0)`.
  - `bl_dir_lps=[10**400, 0, 0]` raises uncaught `OverflowError` (not caught by `except (TypeError, ValueError):`).
  - `bl_dir_lps=[1e200, 0, 0]` passes `float(np.linalg.norm(vec_bl)) > 1e-9` because `norm` overflows to `+inf` (should require `math.isfinite(norm)` and unit-normalize).
- **`P2-2` (`slicer/ImplantVN/ImplantVNLib/logic/reg_step.py:610-621, 725-804, 1252-1373`, `_reject_bool_input` & diagnostics non-emitted fields):**
  - `_reject_bool_input` misses custom objects implementing `__array__` returning a `bool` ndarray (`FakeBoolArr` accepted as `base_pose` in `manual_transform`) and raises `NotImplementedError` on 2D `memoryview(np.eye(4, dtype=bool))` instead of `RegistrationError`.
  - `p2v_diagnostics` does not validate non-emitted `information_matrix`/`center_lps_mm` and accepts `observability_ratio=1e200` (despite singular-value ratio $\sigma_{\min}/\sigma_{\max} \le 1.0$) and `1e200` translation; `dual_scan_diagnostics` does not validate non-emitted `best_candidate`/`seconds`.
- **`P2-3` (`slicer/ImplantVN/ImplantVNLib/logic/shell_logic.py:714-722`, `workflow_gate.py:312-315`):**
  - `ShellSession.step_available(True)` returns `True` in `demo_mode` (`1 <= True <= 9`), and `WorkflowGate.step_spec(True)` accepts `bool`, inconsistent with `chairside_flow.py` and `WorkflowGate.approve_step`.
- **`P3-1` (`slicer/ImplantVN/ImplantVNLib/logic/implant_edit.py:637`):**
  - Undefined type annotation `bl_dir: Optional[Vec3] = None` (`Vec3` is not imported or defined in `implant_edit.py`; survives only due to `from __future__ import annotations`).

---

## Verified PASS Checks & Tool Gate Outputs

| Check | Result | Evidence |
|---|---|---|
| `P1-1` analytic `_implant_inside_volume_fov` (`implant_edit.py:698-729`) | **PASS** | Exact match across 24 anisotropic `(0.3, 0.5, 1.2)` `SE(3)` poses (`+90°` Z, `45°` Y + `±5000 mm`, `±1e-5 mm` boundary). |
| `P1-1` zero upward wall rounding (`implant_edit.py:792-800`) | **PASS** | `0.9996 mm` against `>= 1.0` returns `FAIL`; no `round(` calls remain in `implant_edit.py`. |
| `P0-3` `require_plan_matches_approved` (`chairside_export.py:36-75`) | **PASS** | Rejects missing attr, `None`, `""`, whitespace, `bool`, `int`, `EvilStr`, `" standard "`, mismatched kind; accepts exact match. |
| `P0-3` Vietnamese/human clinician preservation (`workflow_gate.py:61-95`) | **PASS** | `0/10` false positives (`BS. Nguyễn Văn Ái`, `BS. Lê Hoàng Hải`, `Bác sĩ Trần Đại`, `Dr. Claudette`, `Dr. A1`, etc.). |
| `P1-3` `reg_step` frame/pathway/bone-mask (`reg_step.py:975-978, 1164-1198`) | **PASS** | Rejects `"RAS"`, `pathway="both"`, non-bool `exposed_crowns_only`, and mismatched bone mask shape with `RegistrationError`. |
| `P1-4` stale `guide_export_step` reset & UTC catalog (`shell_logic.py:450, 646, 1065`) | **PASS** | `guide_export_step.reset()` called on `set_real_implant_seed` & `close_case`; expired catalog rejected when `today=None`. |
| `P2-1` / `P2-2` `chairside_flow` bools & blank `set_intake_blocked` | **PASS** | `chairside_flow` rejects `bool`/`np.bool_`; `set_intake_blocked(["", "   "])` raises `WorkflowGateError`; `[]` clears. |
| Python 3.9 AST (`ast.parse(..., feature_version=(3, 9))`) | **PASS** | `AST_39_OK 7` (all 6 modified logic modules + `test_v2_161`). |
| `scripts/check_portability.py ivn slicer scripts` | **PASS** | `OK: 0 portability violations found.` |
| `scripts/check_windows_readiness.py ivn slicer scripts` | **PASS** | `Windows readiness: 274 files, 0 findings (advisory)`. |
| `pytest -q` (`test_v2_161`, `test_v2_77`, `test_v2_83`) | **PASS (stubbed `pydicom`)** | System Python `3.14` lacks `pydicom` (`ivn/geom/dicom_io.py:33`); with fail-closed `pydicom` import stub (raises `ImportError` if any pydicom API is invoked): **`70 passed, 6 skipped, 0 failed`** (`6 skipped` = external `real_lower`/`real_upper` demo bundles outside sandbox). |
