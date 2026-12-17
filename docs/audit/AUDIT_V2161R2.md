VERDICT: PASS
Audited Commit SHA: feca596b
Main Base SHA: f3cdd988
Finding Counts: P0: 0 | P1: 0 | P2: 0 | P3: 3
Auditor: Neon Extra (independent opposite-model adversarial re-audit of `Carbon High` `V2-161 R3` on branch `team/AUDIT-V2161`)

## Executive Verdict
- **PASS (`P0: 0 | P1: 0 | P2: 0 | P3: 3`) — Ready to Merge:**
  - All **6/6** findings from `docs/audit/AUDIT_V2161R.md` (`P1-1`, `P2-1`, `P2-2`, `P2-3`, `P3-1`, `P3-2`) are **verified closed** via live adversarial probes, `symtable` + bytecode `LOAD_GLOBAL` scans, Python 3.9 AST checks, portability/Windows checks, and `407 passed, 6 skipped, 0 failed` across 9 targeted regression suites.
  - All **9/9** prior findings from `docs/audit/AUDIT_V2161.md` remain closed with zero regressions (verified on both pure-Python fallback and mocked Qt `QPrinter` draft PDF paths, unconstrained real-case safety paths, `reg_step` zero-echo/bool paths, and `chairside_flow`/`chairside_export` gates).
  - Lead independently verified `427 passed, 1 skipped` on `.venv 3.14.6` + headless `PythonSlicer 3.9.10` (`real_lower` / `real_upper`) + `check_wp_gate` at `feca596b`.
  - Only **3 non-blocking `P3` defense-in-depth consistency observations** were identified; none affect clinical safety, governance enforcement, or normal Slicer runtime paths.

---

## Closure Matrix for All 6 `AUDIT_V2161R.md` Findings

| Prior ID | Scope | Status | Verification Evidence on `feca596b` |
|---|---|---|---|
| `P1-1` | `shell_logic.py` (`export_xnav_research` stray `pose.catalog_ref` `NameError` regression) | **CLOSED** | Stray `pose.catalog_ref` lines removed (`:1028-1035`); validates `imp = getattr(b, "selected_implant", None)` and `imp.catalog_ref` (`str`/`None`) with XNav-specific `WorkflowGateError` (no `"PDF nháp"` leak); `plan_safety_blocker` also catches `DecisionError` (`:518, 544`). Live phantom `export_xnav_research` + `verify_xnav_research_package` round-trip passes (`passed=True`, `navident_checked=True`); `symtable` + bytecode `LOAD_GLOBAL` scan confirms `0` undefined globals across all 7 touched files. |
| `P2-1` | `implant_edit.py` (`safety_report_blocker` forged metric types, `bone_containment_ratio > 1.0`, `collision_*` int without canal mask, unconstrained `clinician_canal_error`) | **CLOSED** | `_is_valid_metric_value` / `_is_finite_real_metric` / `_is_bool_metric_key` (`:1120-1154, 1193-1204`) block all 22 probed forged `SafetyReport` metric/row type attacks (`bool`/`np.bool_`/`str`/`10**400`/`NaN`/`Inf`/`EvilStr` on `clearance_*_effective_mm`, `bone_containment_ratio`, `CheckRow`, and `collision_*=1/0/"false"` even when `"mandibular_canal"` is absent or `ctx=None`). `bone_containment_ratio > 1.0 + 1e-6` and `<= 0.0` blocked (`:1254-1257`). `ctx.clinician_canal_error` blocks unconditionally (`:1222-1229`) including empty/non-str error payloads, and `has_canal_source` enforces measured canal metrics whenever `ctx.clinician_canal` or `"mandibular_canal"` is present (`:1287-1311`). |
| `P2-2` | `reg_step.py` (recursive `_reject_bool_input` on `dtype=object`, bool `pivot_lps` in `manual_parameters`, zero-echo `frame_val`/`pathway`/`mode`) | **CLOSED** | `_reject_bool_input` (`:629-666`) recurses into `dtype=object` `ndarray`, `memoryview`, and `__array__`/`__array_interface__` elements with `_depth > 8` cycle guard (rejects `np.array([np.array(True), 0.0, 0.0], dtype=object)`, self-referential object arrays, custom `__array__` object arrays, and `ctypes.c_bool`). `manual_parameters` (`:696-715`) rejects bool/`MaskedArray`/non-numeric `base_pose`, `pose`, and `pivot_lps`. `volume_from_bundle` (`:1091`), `teeth_target_from_bundle` (`:1279`), `evaluate_registration` (`:1008`), `manual_parameters` (`:702-708`), and `manual_transform` (`:684`) emit closed zero-echo `RegistrationError` messages (verified zero leak of `PatientName=Nguyen_Van_A_0912-345-678_850HU`). |
| `P2-3` | `workflow_gate.py` (`is_ai_actor` versioned combining-mark `"ai"` & Cyrillic/Greek homoglyphs) | **CLOSED** | `_ACTOR_CONFUSABLE_MAP` (`:23-26`, extending `ivn.phi_f06_guard._CONFUSABLE_MAP`) + two-pass homoglyph/NFD stripping (`:88-127`) blocks `"a\u0308i2"`, `"a\u0308i4o"`, `"\u0441laude"`, `"g\u0440t"`, `"\u0430i"`, `"\u0430i2"`, `"\u0430\u0301i"`, `"\u03b1i"`, `"\u03aci"`, `"\u0410I"`, `"G\u0420T"`, `"B\u041eT"`, `"N\u0410N"`, `"\u0430.\u0456."`, `"\u043e1-preview"`, fullwidth, math-bold, and zero-width spoofs across `WorkflowGate` and `chairside_export`. |
| `P3-1` | `workflow_gate.py` (Vietnamese human names `"Bột"`, `"Nân"`, `"Ái"` false positives) | **CLOSED** | `_VIETNAMESE_HUMAN_SYLLABLES` (`:27-35, 114-115`) preserves Vietnamese diacritics so `"BS. Nguyễn Thị Bột"`, `"BS. Trần Văn Nân"`, `"BS. Ái"`, `"BS. Nguyễn Văn Ái"`, `"BS. NGUYỄN THỊ BỘT"`, `"BS. TRẦN VĂN NÂN"`, `"BS. Lê Văn Bớt"`, `"BS. Trần Văn Năn"`, `"BS. Phạm Văn Bọt"`, `"BS_Bột_02"`, and `"BS_Ái_01"` in BOTH NFC and NFD pass `is_ai_actor` (`False`), `assert_human_clinician`, AND full `WorkflowGate().approve_step(1, name)` through `ivn.review.ReviewGraph`. |
| `P3-2` | `shell_logic.py` (`ShellSession.step_lock_reason(True/False)` bool step index) | **CLOSED** | `step_lock_reason` (`:692`) validates via `self.gate.step_spec(step_idx)` and raises `WorkflowGateError` for `True`, `False`, `np.bool_(True)`, and `np.bool_(False)` on both `audit` and `demo` modes (and real/phantom bundles), consistent with `step_available`, `step_available_strict`, `select_step`, `blocking_steps`, `locked_message`, and `missing_note`. |

---

## Non-Blocking Findings (`P0: 0 | P1: 0 | P2: 0 | P3: 3`)

- **`P3-1` (`slicer/ImplantVN/ImplantVNLib/logic/reg_step.py:669-687`, `manual_transform` `MaskedArray` parity):**
  - Unlike `manual_parameters` (`reg_step.py:701`) and `_checked_pose` (`reg_step.py:319`), `manual_transform` does not check `np.ma.isMaskedArray` on `translation_mm`, `rotation_deg`, or `pivot_lps`, so masked array entries are silently unmasked by `np.asarray(..., dtype=np.float64)`.
  - *Repro:* `reg_step.manual_transform(np.eye(4), np.ma.masked_array([1.0, 2.0, 3.0], mask=[True, False, False]), [0, 0, 0], [0, 0, 0])` returns a 4x4 transform with translation `[1.0, 2.0, 3.0]` instead of raising `RegistrationError`. (UI callers supply plain numeric 3-vectors; defense-in-depth parity only.)
- **`P3-2` (`slicer/ImplantVN/ImplantVNLib/logic/workflow_gate.py:58-63, 88-115`, mixed-script / stacked-diacritic edge cases on `_VIETNAMESE_HUMAN_SYLLABLES`):**
  - Because `_clean_actor_text` drops uncomposed combining marks after `NFKC` and `_ACTOR_CONFUSABLE_MAP` substitutes Cyrillic letters *before* checking `_VIETNAMESE_HUMAN_SYLLABLES`, contrived hybrids over the 3 allowlisted Vietnamese syllables bypass `is_ai_actor`:
    - *Repro:* `is_ai_actor("a\u0301\u0308i")` -> `False` (`NFKC` composes `a+\u0301` to `á` then `_clean_actor_text` strips `\u0308` -> `"ái"`).
    - *Repro:* `is_ai_actor("\u00e1\u0456")` (Latin `á` + Cyrillic `і`) -> `False`, and `is_ai_actor("b\u1ed9\u0442")` (Latin `bộ` + Cyrillic `т`) -> `False` (`_ACTOR_CONFUSABLE_MAP` maps Cyrillic `і`/`т` to Latin `i`/`t` before matching `_VIETNAMESE_HUMAN_SYLLABLES`).
  - *Suggested future hardening:* Apply the `_VIETNAMESE_HUMAN_SYLLABLES` bypass only when the pre-confusable-mapped token had zero confusable substitutions and zero stripped `Mn`/`Mc`/`Me` marks.
- **`P3-3` (`slicer/ImplantVN/ImplantVNLib/logic/shell_logic.py:913, 951, 1009` & `slicer/ImplantVN/ImplantVNLib/logic/chairside_export.py:79`, direct `gate.is_read_only` flag consistency):**
  - `export_demo_report`, `export_draft_report`, `export_xnav_research`, and `chairside_export.require_export` check `layers.mode != "clinician"` without also checking `gate.is_read_only` (unlike `_decision_approval_guard:802` and `bind_demo_decision_panel:834`).
  - *Repro:* On an approved phantom `ShellSession`, calling `sess.gate.set_read_only_mode(True)` directly without changing `sess.layers.mode` still allows `sess.export_demo_report(...)` and `sess.export_xnav_research(...)`. (Normal UI transitions via `switch_mode("patient_consultation")` always sync both flags.)

---

## Verified Gate & Test Execution Evidence

| Check | Result | Evidence |
|---|---|---|
| Core targeted suites (`test_v2_161`, `test_implant_edit`, `test_reg_step`, `test_slicer_shell`, `test_demo_scene`, `test_v2_ux_chairside`, in-memory fail-closed `pydicom` stub) | **PASS** | `98 passed, 4 skipped, 0 failed` (`4 skipped` = external real demo bundles / optional `matplotlib`/`vtk` deps outside sandbox). |
| Expanded regression suites (`+ test_real_unlock`, `test_v2_44_core_hardening_p2`, `test_v2_50_opus_p1_clinical_gates`, in-memory fail-closed `pydicom` stub) | **PASS** | `407 passed, 6 skipped, 0 failed`. |
| Python 3.9 AST (`ast.parse(..., feature_version=(3, 9))`) on all 6 logic modules + `test_v2_161` | **PASS** | `AST_39_AND_SCAN_OK` on all 7 files. |
| `symtable` + bytecode `LOAD_GLOBAL` undefined-name scan across all 6 logic modules + `test_v2_161` | **PASS** | `SYMTABLE_AND_BYTECODE_OK: 0 undefined globals across 7 files`. |
| `python3 scripts/check_portability.py ivn slicer scripts` | **PASS** | `OK: 0 portability violations found.` |
| `python3 scripts/check_windows_readiness.py ivn slicer scripts` | **PASS** | `Windows readiness: 274 files, 0 findings (advisory)` |
| Adversarial probe suites (Round 1 & Round 2: phantom XNav round-trip + negative paths, bool step indices, mocked Qt `QPrinter` & pure-Python draft PDF F06/PHI/tables, 22 forged `SafetyReport` metric/row attacks, unconstrained `clinician_canal_error` & colliding `CanalPath`, misaligned `sinus_lift_lateral` graft, recursive `dtype=object`/cycle/`ctypes` bool arrays, zero-echo `reg_step`, 26+ AI homoglyph/diacritic spoofs, 26 NFC/NFD Vietnamese human approvals through `ReviewGraph`, `chairside_flow` bool rejections) | **PASS** | All `6/6` `AUDIT_V2161R.md` closures and `9/9` `AUDIT_V2161.md` closures verified intact; only 3 non-blocking `P3` defense-in-depth notes observed. |
| Lead-verified external checks at `feca596b` (outside CLI sandbox) | **PASS** *(per Lead)* | `.venv 3.14.6` (`427 passed, 1 skipped`), headless `PythonSlicer 3.9.10` (`real_lower` / `real_upper`), `check_wp_gate`. |
