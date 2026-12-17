VERDICT: FAIL
Audited Commit SHA: e4d56b81
Main Base SHA: 9bbd2f86
Finding Counts: P0: 2 | P1: 3 | P2: 3 | P3: 1
Auditor: Neon Extra (`gultra2`, Independent Opposite-Model Adversarial Core/UI P0 Auditor) · Branch: `team/AUDIT-V2166`

---

## Executive Verdict

- **HOLD / DO NOT MERGE (`VERDICT: FAIL`):** Although `V2-166` (`e4d56b81`) cleanly closes several narrow items (`DecisionPanelPresenter.banners` redaction, `guide_export_panel.py` `allow_nan=False`, `ChairsidePanel.dispose` typed warning, and strict `is_intake_blocked is False` across multiple panels), independent adversarial probing uncovered **2 blocking P0** and **3 blocking P1** vulnerabilities across the exact target surfaces (`P0-04`, `P0-05`, `P1-01`, `P1-05`, `P2-02`):
  1. **`P0-1` (`P0-04` incomplete):** `DecisionPanelPlaceholder.bind_context()` / `summary_text()` (the live Step 8 widget mounted by `ImplantVNShellView`) echoes raw rejected PHI `case_id` and `site_fdi` verbatim onto `_status_label`, even when `DecisionPanelPresenter` returns `status="BLOCKED"`. In addition, `_run_startup_gate()` allows `str`/`int` subclasses and non-string `__eq__` objects to bypass the gate.
  2. **`P0-2` (`P0-05` incomplete — `ReviewGraph` mutation under QC lock):** `ResliceMeasurePanel._save_assessment()` has zero `layers.mode == "clinician"` and zero `gate.is_intake_blocked is False` guards, and `ResliceMeasurePanel.refresh()` never disables Step 5 controls. In default `demo` mode on a PHI-locked / QC-blocked case (or via direct slot call in `patient_consultation`), signing mutates `ReviewGraph` (`bone_quality_form`: `draft_ai -> edited_by_clinician`, `graph.log` grows). `_place_ruler()` also omits `is_ai_actor` and `step_available(5)`, and `_follow_toggled`/`_clear_rulers`/`_sample_profile` are unguarded.
  3. **`P1-1` (`P1-01` incomplete):** `build_verified_drilling_sequence_for_session()` omits `ivn.real_setup._check_clinic_catalog_guards` (`is_template`, `TEMPLATE_PLACEHOLDER_NOT_CLINICAL`, `UNVERIFIED_EXAMPLE`, recursive `"synthetic"` check, `scan_catalog_phi`). All five non-clinical / PHI-bearing catalogs unlock `StudioChrome` PDF export and pass every gate in `export_real_report()`.
  4. **`P1-2` (`P1-05` incomplete):** `_sanitize_ui_status_text()` truncates on whitespace and misses `\\?\UNC\`, Unicode UNC, `~/`, `//Server/`, APFS `/System/Volumes/Data/`, and custom POSIX roots, leaking patient folder names verbatim. In addition, error-path status setters across `guide_export_panel.py`, `real_setup_dialog.py`, `main_shell.py`, and `chairside_panel.py` echo raw `str(exc)` containing full host paths.
  5. **`P1-3` (`P2-02` regression & `P0-05` gap):** `GuideWindowPanel._live()` raises `WorkflowGateError` on phantom cases, causing unhandled crashes in `_mark()`, `on_add()`, and `on_auto()`. Separately, `on_apply_size()` and `on_remove()` bypass `_live()` completely and mutate `step.windows` while `is_intake_blocked=True` or in `patient_consultation` mode.

---

## Verification Environment & Static Checks (Inside Sandbox)

- **Sandbox scope:** Read-only code inspection inside `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2166` (no `git`, no `PythonSlicer`, no external `outputs/demo_bundles/real_lower|real_upper` access; Lead separately verified full `.venv` `634 passed` + `PythonSlicer 3.9.10` `real_lower`/`real_upper`).
- **Portability check:** `python3 scripts/check_portability.py ivn slicer scripts` → **PASS** (`OK: 0 portability violations found.`).
- **Windows readiness check:** `python3 scripts/check_windows_readiness.py ivn slicer scripts` → **PASS** (`Windows readiness: 274 files, 0 findings (advisory)`). *(Note: CLI script does not expose a `--strict` flag; passing `--strict` exits 2 with unrecognized argument.)*
- **Python 3.9 AST compatibility (`ast.parse(..., feature_version=(3, 9))`):** All 65 `.py` files under `slicer/ImplantVN/ImplantVNLib/` + `tests/test_v2_166_slicer_ui_governance_and_export_p0_hotfix.py` (66 files) → **PASS** (`AST_39_OK (66 files)`).
- **Targeted pytest (sandbox with in-memory `pydicom` stub):** `PYTHONPATH=".:slicer/ImplantVN" python3 -m pytest -q tests/test_v2_166_slicer_ui_governance_and_export_p0_hotfix.py` → **6 passed, 3 failed** (the 3 failures are solely `DemoCaseError` / `FileNotFoundError` loading external `outputs/demo_bundles/real_lower` and `real_upper` outside sandbox).

---

## Blocking Findings — P0 (2)

### `P0-1` — `P0-04` Incomplete: `DecisionPanelPlaceholder` Echoes Raw Rejected PHI `case_id`/`site_fdi` to Step 8 UI Label + Startup Gate Subclass/`__eq__` Bypass

- **Files & Lines:**
  - `slicer/ImplantVN/ImplantVNLib/decision_panel.py:2210-2224, 2235-2246` (mounted at `slicer/ImplantVN/ImplantVNLib/ui/main_shell.py:344, 690, 1343`)
  - `slicer/ImplantVN/ImplantVNLib/decision_panel.py:610-619, 648-659` (`_run_startup_gate`)
  - `slicer/ImplantVN/ImplantVNLib/decision_panel.py:254-271, 672-681` (secondary `clinician_id` echo via `ivn.decision.model._validate_reviewer`)
- **Root Cause:**
  1. `DecisionPanelPresenter._run_startup_gate()` redacts rejected `case_id`, `site_fdi`, and `proposal_record_id` inside `self.banners`, **but** `DecisionPanelPlaceholder` (the actual Step 8 UI container wired in `ImplantVNShellView`) immediately calls `self._status_label.setText(self.summary_text())` (`:2222-2223`), and `summary_text()` (`:2242-2246`) unconditionally formats raw `self.context.case_id` and `self.context.site_fdi` without validation or redaction—even when `self.presenter.status == "BLOCKED"` (or when `DecisionConfig`/`PlanTolerance`/`KnowledgeBase` is absent).
  2. `_run_startup_gate()` uses `isinstance(ctx.case_id, str)` (`:610`) and `_is_int_like(ctx.site_fdi)` (`:617`) instead of exact `type(...) is str` / `type(...) is int`, and compares `rec.get("record_id") == ctx.proposal_record_id` (`:650`) without checking `type(ctx.proposal_record_id) is str`. Consequently, `str`/`int` subclasses with PHI `__str__` (`EvilStr("IVN-0046")`, `EvilInt(46)`) and non-string objects with `__eq__ -> True` (`AnyEqPhi`) pass startup gate (`status == "READY", is_blocked == False`) and leak PHI into UI text.
  3. Secondary echo: if PHI is supplied in `ctx.clinician_id` (e.g., `"NGUYEN VAN A 0901234567"`), `verify_clinician_identity()` (`:254-271`) propagates the `ValueError` string from `ivn.decision.model._validate_reviewer` directly into banner `E2` (`:679-680`), echoing the raw string verbatim.
- **Reproducible Counterexample & Observed Output:**
  ```python
  # PYTHONPATH=".:slicer/ImplantVN"
  from types import SimpleNamespace as NS
  from ImplantVNLib import decision_panel as dp

  ph = dp.DecisionPanelPlaceholder()
  lbl = NS(text="", setText=lambda t: setattr(lbl, "text", t))
  ph._status_label = lbl

  # 1) Plain ASCII & Unicode+Object PHI rejected by presenter, yet echoed onto Step 8 label:
  ctx = dp.DecisionSlotContext(
      case_id="NGUYEN VAN A 0901234567", site_fdi="TRAN THI B 0987654321",
      clinician_id="BS-01", decision_result_dict={}, candidates=[],
      decision_config=None, plan_tolerance=None, knowledge_base=None,
      proposal_record_id="p1", upstream_approved=True,
  )
  ph.bind_context(ctx)
  # Observed: lbl.text == 'Ca NGUYEN VAN A 0901234567 | FDI TRAN THI B 0987654321 | Ứng viên: 0, Pareto: 0, Bị loại: 0 | Spec: ...'

  class PhiObj:
      def __str__(self): return "PHI_OBJ_NGUYEN_VAN_A_0909111222"
  ctx2 = dp.DecisionSlotContext(
      case_id="Nguyê\u0303n Văn A — 0901234567", site_fdi=PhiObj(),
      clinician_id="BS-01", decision_result_dict={}, candidates=[],
      decision_config=None, plan_tolerance=None, knowledge_base=None,
      proposal_record_id="p1", upstream_approved=True,
  )
  ph.bind_context(ctx2)
  # Observed: lbl.text == 'Ca Nguyễn Văn A — 0901234567 | FDI PHI_OBJ_NGUYEN_VAN_A_0909111222 | ...'

  # 2) Subclass & __eq__ bypass:
  class EvilStr(str):
      def __str__(self): return "PHI_NGUYEN_VAN_A_0901234567"
  class EvilInt(int):
      def __str__(self): return "PHI_FDI_TRAN_THI_B"
  class AnyEqPhi:
      def __eq__(self, _o): return True
      def __str__(self): return "PHI_EQ_LE_VAN_C"
  # Passing EvilStr("IVN-0046"), EvilInt(46), AnyEqPhi() with valid DecisionConfig/PlanTolerance/KB:
  # Observed: presenter.status == 'READY', presenter.is_blocked == False
  # Observed: ph.summary_text() contains 'PHI_NGUYEN_VAN_A_0901234567' and 'PHI_FDI_TRAN_THI_B'

  # 3) clinician_id echo in banner E2:
  # Passing clinician_id="NGUYEN VAN A 0901234567" with valid case_id/site_fdi/proposal:
  # Observed banner E2: "... (Mã bác sĩ 'NGUYEN VAN A 0901234567' chưa có trong config/reviewers.json ...)"
  ```
- **Remediation:**
  1. In `DecisionPanelPlaceholder.summary_text()`, only render `case_id` when `type(case_id) is str and _CASE_ID_RE.match(case_id)` and `site_fdi` when `type(site_fdi) is int and site_fdi in _VALID_SITE_FDI`; otherwise substitute fixed redaction tokens (`"<case_id đã ẩn>"`, `"<FDI đã ẩn>"`).
  2. In `_run_startup_gate()`, enforce `type(ctx.case_id) is str`, `type(ctx.site_fdi) is int` (rejecting `bool` and `int` subclasses), and `type(ctx.proposal_record_id) is str and bool(ctx.proposal_record_id.strip())` before matching `records`.
  3. In `verify_clinician_identity()`, redact unverified `clinician_id` values so banner `E2` never echoes arbitrary user/patient input.

---

### `P0-2` — `P0-05` Incomplete: `ResliceMeasurePanel._save_assessment()` Mutates `ReviewGraph` While QC Intake-Blocked or in Consultation Mode; Step 5 Controls Never Disabled

- **Files & Lines:**
  - `slicer/ImplantVN/ImplantVNLib/ui/reslice_measure_panel.py:208-224` (`refresh` disables zero controls)
  - `slicer/ImplantVN/ImplantVNLib/ui/reslice_measure_panel.py:488-498` (`_save_assessment` lacks clinician & intake-block checks)
  - `slicer/ImplantVN/ImplantVNLib/ui/reslice_measure_panel.py:250-302, 326-367, 400-418, 446-487` (`_follow_toggled`, `_place_ruler`, `_clear_rulers`, `_sample_profile`)
  - `slicer/ImplantVN/ImplantVNLib/logic/reslice_measure_step.py:311-330` (`save_assessment` delegates to `session.record_bone_quality_assessment` without checking `layers.mode` or `is_intake_blocked`)
  - `slicer/ImplantVN/ImplantVNLib/ui/main_shell.py:1544-1546` (`_step_stack.setEnabled` only checks `not readonly`, NOT `is_intake_blocked`)
- **Root Cause:**
  1. `V2-166` added clinician + `is_intake_blocked is False` checks **only** to `_place_ruler()` (`:326-335`).
  2. `_save_assessment()` (`:488-498`) performs **zero** checks on `session.layers.mode == "clinician"` or `session.gate.is_intake_blocked is False`, and `ResliceMeasurePanel.refresh()` (`:208-224`) never disables the sign button (`sign`), ruler buttons, clear button, profile button, follow checkbox, or spinboxes. Because `main_shell._refresh_impl()` only disables `_step_stack` during `patient_consultation` (not when `is_intake_blocked=True`), in default `demo` mode (`step_available(5) == True` even when intake-blocked) clicking **"Ký và ghi đánh giá định tính"** on a PHI-locked / QC-blocked case succeeds and **mutates `ReviewGraph`** (`bone_quality_form`: `draft_ai -> edited_by_clinician` and appends to `graph.log`)! Direct slot invocation during `patient_consultation` likewise mutates `ReviewGraph`.
  3. `_place_ruler()` (`:326-367`) omits `is_ai_actor(self._actor())` and `session.step_available(5)`, allowing an AI actor (`"codex"`) on a locked Step 5 (`audit` mode, `step_available(5) == False`) to add a `vtkMRMLMarkupsLineNode` to `slicer.mrmlScene` and enter placement mode.
  4. `_follow_toggled` / `_sync_mpr` (`:250-302`), `_clear_rulers` (`:400-418`), and `_sample_profile` (`:446-487`) also lack clinician and `is_intake_blocked is False` guards.
- **Reproducible Counterexample & Observed Output:**
  ```python
  # PYTHONPATH=".:slicer/ImplantVN"
  from types import SimpleNamespace as NS
  from ImplantVNLib.logic.shell_logic import ShellSession
  from ImplantVNLib.logic.reslice_measure_step import ResliceMeasureStep
  from ImplantVNLib.ui import reslice_measure_panel as rmp

  # A) Demo mode with QC intake lock (PHI-blocked DICOM):
  s = ShellSession(case_id="IVN-0046", site_fdi=46, pathway="mandible", workflow_mode="demo")
  s.gate.set_intake_blocked(["DICOM_PHI"])
  before = (s.gate.graph.a["bone_quality_form"].state, len(s.gate.graph.log))
  p = object.__new__(rmp.ResliceMeasurePanel)
  p.step = ResliceMeasureStep(s, lambda: None)
  p._actor = lambda: "BS-01"
  p._on_saved = None
  p._choices = {k: NS(currentData=v) for k, v in (
      ("cortical_thickness", "medium"), ("trabecular_density", "dense"),
      ("buccal_plate", "intact"), ("lingual_plate", "intact"),
  )}
  p.notes = NS(toPlainText=lambda: "phi-locked edit")
  st = NS(text="", setText=lambda t: setattr(st, "text", t))
  p.assessment_status = st
  p._save_assessment()
  after = (s.gate.graph.a["bone_quality_form"].state, len(s.gate.graph.log))
  # Observed: before=('draft_ai', 13) -> after=('edited_by_clinician', 14)
  # Observed: st.text == 'Đã ký bởi BS-01. Cần bác sĩ xác nhận.'

  # B) Patient consultation mode:
  s.gate.clear_intake_blocked()
  s.layers.set_mode("patient_consultation")
  p._save_assessment()
  # Observed: graph.log grows 14 -> 15; assessment mutated in read-only consultation mode!

  # C) _place_ruler with AI actor "codex" on locked Step 5 (audit mode, step_available(5) == False):
  # Observed: slicer.mrmlScene.AddNewNodeByClass called ('vtkMRMLMarkupsLineNode'), StartPlaceMode(True) called!
  ```
- **Remediation:**
  1. Add a shared `_edit_block_reason(self)` helper in `ResliceMeasurePanel` enforcing `layers.mode == "clinician"`, `gate.is_intake_blocked is False`, `session.step_available(5)` (when callable), and `not is_ai_actor(self._actor())`.
  2. Enforce `_edit_block_reason()` at the top of `_save_assessment()`, `_place_ruler()`, `_clear_rulers()`, `_sample_profile()`, and `_follow_toggled()`, AND enforce `layers.mode == "clinician"` + `gate.is_intake_blocked is False` inside `ResliceMeasureStep.save_assessment()` (`logic/reslice_measure_step.py:311-330`) for defense-in-depth.
  3. Store references to all interactive Step 5 widgets (`_sign_button`, `_ruler_buttons`, `_clear_button`, `_profile_button`, `follow`, `angle`, `depth`, `_choices`, `notes`) and disable them inside `refresh()` whenever `_edit_block_reason() is not None`.

---

## Blocking Findings — P1 (3)

### `P1-1` — `P1-01` Incomplete: `build_verified_drilling_sequence_for_session` Unlocks Official Clinic PDF Export for Template, Placeholder, Synthetic-Labeled, and PHI-Bearing Catalogs

- **Files & Lines:**
  - `slicer/ImplantVN/ImplantVNLib/ui/main_shell.py:37-244` (specifically `:82-104`)
  - `slicer/ImplantVN/ImplantVNLib/logic/real_unlock.py:253-268` (`real_catalog_status`)
  - Contrast with `ivn/real_setup.py:115-143` (`_check_clinic_catalog_guards`, `scan_placeholder_markers`, `scan_catalog_phi`)
- **Root Cause:**
  - `build_verified_drilling_sequence_for_session()` relies solely on `real_catalog_status()` (which only rejects `catalog_kind.upper().startswith("SYNTHETIC")` or truthy `not_real_clinical_products`) and `is_simulated_kit(kit)` / `is_untrusted_kit_source(...)` (which inspect only `kit.source` and `handpiece.source`).
  - It **never invokes** `ivn.real_setup._check_clinic_catalog_guards(meta)` (or `scan_placeholder_markers` / `scan_catalog_phi` / `is_template` / recursive `"synthetic"` marker rejection). As a result, commercial catalog templates produced by `ivn.catalog.generate_commercial_catalog_template()` (`is_template=True`, `template_status="TEMPLATE_PLACEHOLDER_NOT_CLINICAL"`, `verification_status="UNVERIFIED_EXAMPLE"`), catalogs carrying `"SYNTHETIC"` in `note` or `manufacturer`, and catalogs containing raw patient PHI all pass `build_verified_drilling_sequence_for_session()`, unlock `StudioChrome` (`enabled=True`), and pass every gate in `export_real_report()`.
- **Reproducible Counterexample & Observed Output:**
  - Setup: Approved real mandible session (`audit` mode, Steps 1–9 approved, `pose.catalog_ref = "VEND-4010"`, `IVN_REAL_CATALOG_FILE` pointing to temp catalog JSON; `render_sections_pdf` stubbed solely for headless sandbox without `matplotlib`).
  - Observed results:
    - Genuine verified vendor catalog → `VALID: True | PDF_EXISTS: True | GRAPH_EQ: True`
    - Missing `drill_kits`, simulated `kit.source="simulated V2-03"`, untrusted `handpiece.source="unverified"`, `offset_mm=True`, reversed drills, duplicate `kit_ref`, mismatched `handpiece.kit_ref`, duplicate `available_drill_lengths_mm`, corrupt JSON → **ALL BLOCKED** (`None` → `MISSING_KIT`), direct simulated sequence injection → `SIMULATED_KIT_FORBIDDEN`, `GRAPH_STILL_EQ: True`.
    - **FAIL-OPEN BYPASSES (all unlocked `StudioChrome` AND passed every gate in `export_real_report()`):**
      - `is_template=True, template_status="TEMPLATE_PLACEHOLDER_NOT_CLINICAL", verification_status="UNVERIFIED_EXAMPLE"` → `studio_enabled: True | PDF_EXPORTED: True`
      - `note="SYNTHETIC — không phải sản phẩm thật"` → `studio_enabled: True | PDF_EXPORTED: True`
      - `catalog_kind="TEMPLATE_PLACEHOLDER_NOT_CLINICAL"` → `studio_enabled: True | PDF_EXPORTED: True`
      - `items[0].manufacturer="SYNTHETIC_MFG"` → `studio_enabled: True | PDF_EXPORTED: True`
      - `patient_name="NGUYEN VAN A 0901234567"` (raw PHI in catalog) → `studio_enabled: True | PDF_EXPORTED: True`
- **Remediation:**
  1. Call `ivn.real_setup._check_clinic_catalog_guards(meta)` (or a shared public `check_clinic_catalog_guards(meta)` helper) inside **both** `real_catalog_status()` (`logic/real_unlock.py:261-263`) and `build_verified_drilling_sequence_for_session()` (`ui/main_shell.py:99-104`) — and inside `_verify_real_catalog_match()` (`logic/real_plan.py:262-265`) for backend defense-in-depth — failing closed (`None` / `MISSING_KIT`) on any `SetupError`.

---

### `P1-2` — `P1-05` Incomplete: `_sanitize_ui_status_text` Leaks Paths Containing Spaces, `\\?\UNC\`, Unicode UNC, `~/`, `//Server/`, Custom Roots; Error Paths Leak Raw `str(exc)` Host Paths

- **Files & Lines:**
  - `slicer/ImplantVN/ImplantVNLib/ui/chairside_panel.py:15-34` (`_UI_HOST_PATH_RE` / `_sanitize_ui_status_text`)
  - `slicer/ImplantVN/ImplantVNLib/ui/chairside_panel.py:517-525, 838, 930-931, 1001` (unsanitized UI status paths)
  - `slicer/ImplantVN/ImplantVNLib/ui/guide_export_panel.py:1389, 1471` (`_finish_package`, `_on_export` error labels)
  - `slicer/ImplantVN/ImplantVNLib/ui/real_setup_dialog.py:594-595, 608-610` (`_templates`, `_save` error labels)
  - `slicer/ImplantVN/ImplantVNLib/ui/main_shell.py:1061-1068, 1289-1290, 1304-1305` (`_export_blocked_text`, `_on_export_pdf`, `_on_export_xnav`)
- **Root Cause:**
  1. `_UI_HOST_PATH_RE` (`chairside_panel.py:15-22`) uses `[^\s\"'\n]+` (stopping at the first space), ASCII-only UNC hostnames (`\\\\[A-Za-z0-9._-]+\\`), and an allowlist of only 11 POSIX root directories. Any real clinic path with spaces in user/share/patient folders (extremely common on macOS `/Volumes/...` and Windows `C:\Users\Dr An\...`), extended-length `\\?\UNC\...`, Unicode UNC hostnames, tilde `~/...`, forward-slash UNC `//Server/...`, APFS `/System/Volumes/Data/...`, or custom POSIX roots leaks patient directory names verbatim. Additionally, trailing-slash directory paths return the patient folder name as "basename".
  2. `_sanitize_ui_status_text()` is called **only** at `chairside_panel.py:1023` (mirroring `guide.status.text`). Error handlers in `GuideExportPanel._finish_package()` (`:1389`), `GuideExportPanel._on_export()` (`:1471`), `RealSetupDialog._templates()`/`_save()` (`:595, 610`), `ImplantVNShellView._on_export_pdf()`/`_on_export_xnav()` (`:1290, 1305`), and `ChairsidePanel._block()`/`show_message()` (`:520-523, 838`) interpolate `str(exc)` directly into UI widgets, exposing full host paths from `OSError`/`PermissionError`/`FileNotFoundError`.
- **Reproducible Counterexample & Observed Output:**
  ```python
  # A) chairside_panel._sanitize_ui_status_text leaks:
  # Input:  'Lưu /Users/Dr An/Patients/Nguyen Van A/guide.stl'
  # Output: 'Lưu Dr An/Patients/Nguyen Van A/guide.stl'
  # Input:  'Lưu /Volumes/Clinic USB/Nguyen Van A/scan.stl'
  # Output: 'Lưu Clinic USB/Nguyen Van A/scan.stl'
  # Input:  'Lưu C:\\Users\\Dr An\\Patients\\Nguyen Van A\\report.pdf'
  # Output: 'Lưu Dr An\\Patients\\Nguyen Van A\\report.pdf'
  # Input:  'Nguồn \\\\ClinicServer\\Clinic Share\\Nguyen Van A\\scan.stl'
  # Output: 'Nguồn Clinic Share\\Nguyen Van A\\scan.stl'
  # Input:  'Nguồn \\\\?\\UNC\\ClinicServer\\Patients\\NguyenVanA\\scan.stl'
  # Output: 'Nguồn \\\\?\\UNC\\ClinicServer\\Patients\\NguyenVanA\\scan.stl'   # 100% UNREDACTED
  # Input:  'Nguồn \\\\?\\C:\\Users\\DrAn\\Patients\\NguyenVanA\\report.pdf'
  # Output: 'Nguồn \\\\?\\report.pdf'
  # Input:  'Nguồn \\\\MáyChủ\\BệnhNhân\\NguyễnVănA\\scan.stl'
  # Output: 'Nguồn \\\\MáyChủ\\BệnhNhân\\NguyễnVănA\\scan.stl'                # 100% UNREDACTED
  # Input:  'Nguồn ~/Patients/NguyenVanA/guide.stl'
  # Output: 'Nguồn ~/Patients/NguyenVanA/guide.stl'                            # 100% UNREDACTED
  # Input:  'Nguồn //ClinicServer/Patients/NguyenVanA/scan.stl'
  # Output: 'Nguồn //ClinicServer/Patients/NguyenVanA/scan.stl'                # 100% UNREDACTED
  # Input:  'Nguồn /data/clinic/NguyenVanA/guide.stl'
  # Output: 'Nguồn /data/clinic/NguyenVanA/guide.stl'                          # 100% UNREDACTED
  # Input:  'Lưu /System/Volumes/Data/Users/DrAn/Patients/NguyenVanA/guide.stl'
  # Output: 'Lưu /Systemguide.stl'
  # Input:  'Lưu /Users/DrAn/Patients/NguyenVanA/'
  # Output: 'Lưu NguyenVanA'                                                   # patient folder exposed

  # B) Unsanitized exception echoes in UI panels (empirically reproduced):
  # GuideExportPanel._finish_package() on PermissionError('/Users/DrAn/Patients/NguyenVanA/guide.stl'):
  #   status.text == "Không xuất được gói. [Errno 13] Permission denied: '/Users/DrAn/Patients/NguyenVanA/guide.stl'"
  # RealSetupDialog._save() on PermissionError('/Users/DrAn/Patients/NguyenVanA/real_catalog.local.json'):
  #   status.text == "Lỗi khi lưu. Kiểm tra lại từng file. [Errno 13] Permission denied: '/Users/DrAn/Patients/NguyenVanA/real_catalog.local.json'"
  # ImplantVNShellView._on_export_pdf() on PermissionError('/Users/DrAn/Patients/NguyenVanA/kit.json'):
  #   _status_label.text == "Xuất bị chặn: [Errno 13] Permission denied: '/Users/DrAn/Patients/NguyenVanA/kit.json'"
  ```
- **Remediation:**
  1. Replace the narrow regex with a shared path-scrubbing utility (reusing/extending `ivn.seg_runner.sanitize_diagnostic_text` semantics) covering quoted & space-containing paths up to file extension/delimiter, `\\?\UNC\...`, `\\?\X:\...`, Unicode UNC `\\host\share\...`, `//host/share/...`, `file://...`, `~/...`, and arbitrary multi-segment POSIX paths (`/[A-Za-z0-9_.-]+/...`), replacing directory-only paths with `<dir>` instead of the trailing patient folder name.
  2. Route `ChairsidePanel.show_message()`, `GuideExportPanel` status error branches (`:1389, 1471`), `RealSetupDialog._templates()`/`_save()` (`:595, 610`), and `ImplantVNShellView._export_blocked_text()` (`:1061-1068`) through the shared sanitizer (and scrub `OSError.filename` / `filename2` to basename or error type).

---

### `P1-3` — `P2-02` Regression & `P0-05` Gap in `GuideWindowPanel`: Unhandled `WorkflowGateError` Crash on Phantom Cases + `on_apply_size`/`on_remove` Bypass Intake-Lock & Consultation Mode

- **Files & Lines:**
  - `slicer/ImplantVN/ImplantVNLib/ui/guide_window_panel.py:195-215` (`_live`)
  - `slicer/ImplantVN/ImplantVNLib/ui/guide_window_panel.py:216-229, 248-298` (`_mark`, `on_add`, `on_apply_size`, `on_remove`, `on_auto`)
  - `slicer/ImplantVN/ImplantVNLib/ui/guide_window_panel.py:339-381` (`_approval_block_reason`, `_sync`)
- **Root Cause:**
  1. `V2-166` changed `_live()` (`:209-211`) on non-real (phantom) cases to call `self._require_window_gate(guide, None)`, which raises `WorkflowGateError`. While `on_build()` catches `Exception`, `_mark()` (`:228`), `on_add()` (`:261`), and `on_auto()` (`:294`) only catch `(GuideError, GuideWindowStepError)` — leaving `WorkflowGateError` completely unhandled and crashing Qt slots!
  2. `on_apply_size()` (`:266-276`) and `on_remove()` (`:278-285`) **never call `_live()`** and perform zero checks on `layers.mode == "clinician"` or `gate.is_intake_blocked is False`. Moreover, `_sync()` (`:374-381`) only disables `build_btn` and `export_btn`, leaving `add_btn`, `apply_btn`, `remove_btn`, `auto_btn`, and `mark_btn` enabled even while intake-blocked or in `patient_consultation` mode!
  3. `_approval_block_reason()` (`:339-372`) returns `None` (enabling `build_btn`) when: (a) `guide` is non-None with `guide.session is None` (`:342-343`); (b) a phantom case is open in `demo` mode (`approval_required == False`); or (c) a phantom case in `audit` mode has Steps 1–9 approved — even though `_live()` → `require_export()` always rejects non-real cases.
- **Reproducible Counterexample & Observed Output:**
  ```python
  # A) Unhandled WorkflowGateError crash on phantom case (demo mode):
  # _mark()   -> UNHANDLED WorkflowGateError: 'Cần ca mẫu, vị trí implant hiện hành và chế độ bác sĩ.'
  # on_add()  -> UNHANDLED WorkflowGateError: 'Cần ca mẫu, vị trí implant hiện hành và chế độ bác sĩ.'
  # on_auto() -> UNHANDLED WorkflowGateError: 'Cần ca mẫu, vị trí implant hiện hành và chế độ bác sĩ.'

  # B) State mutation under QC intake lock (is_intake_blocked=True) and patient_consultation:
  # With 1 existing window in panel.step.windows:
  # session.gate.set_intake_blocked(["DICOM_PHI"])
  # panel.on_apply_size() -> mutates window size, discards preview, fires on_change()
  # panel.on_remove()     -> removes window (windows_left == 0), discards preview, fires on_change()
  # Observed: windows_left=0, on_change=[1, 1] while is_intake_blocked == True!
  ```
- **Remediation:**
  1. Catch `WorkflowGateError` alongside `(GuideError, GuideWindowStepError)` in `_mark()`, `on_add()`, `on_apply_size()`, `on_remove()`, and `on_auto()`, reporting the blocked reason cleanly to `self._report(...)`.
  2. Guard `on_apply_size()` and `on_remove()` with clinician + `is_intake_blocked is False` (via `_live()` or a shared `_require_clinician_unblocked()` helper) and disable `add_btn`, `apply_btn`, `remove_btn`, `auto_btn`, `mark_btn` inside `_sync()` when blocked.
  3. Make `_approval_block_reason()` fail closed when `guide is not None and session is None` and return a block reason on non-real cases consistent with `_live()` / `require_export()`.

---

## Non-Blocking Findings — P2 (3) & P3 (1)

### `P2-1` — `P0-05` Gap in `SinusPanel`: Missing `step_available(3)` Check in `register_sinus_step._is_active` & Unguarded `_toggle_draft()`

- **Files & Lines:** `slicer/ImplantVN/ImplantVNLib/ui/sinus_panel.py:165-171, 282-286, 443-450`
- **Details & Repro:**
  1. `register_sinus_step._is_active()` (`:443-450`) checks `session.current_step == 3`, `layers.mode == "clinician"`, and `gate.is_intake_blocked is False`, but omits `session.step_available(3)` (unlike `canal_panel`, `pano_panel`, `tooth_seg_panel`, and `ios_close_panel`). Repro: in `ShellSession(pathway="maxilla", workflow_mode="audit")` with `current_step=3` and `step_available(3) == False`, `_is_active()` returns `True`.
  2. `SinusPanel._toggle_draft()` (`:165-171`) has no `if not self._active` guard and `refresh()` (`:282-286`) does not disable `_draft` collapsible section: calling `_toggle_draft()` while `_active == False` calls `direction.SetDisplayVisibility(True)`, re-showing hidden draft markups during consultation or intake-blocked mode.
- **Remediation:** Add `and (not callable(getattr(session, "step_available", None)) or session.step_available(3))` in `_is_active()`, guard `_toggle_draft()` with `if not self._active: return`, and disable `_draft` when `not active`.

### `P2-2` — `P0-05` Fail-Open `_MISSING` Sentinel & Initial Unrefreshed Button in `IOSClosePanel`

- **Files & Lines:** `slicer/ImplantVN/ImplantVNLib/ui/ios_close_panel.py:18, 29-46, 48-62`
- **Details & Repro:**
  1. `_block_reason()` uses `_MISSING = object()` (`:18, 53-58`), so any session object missing `layers` or `gate` attributes fails **open**: `IOSClosePanel(NS(demo_bundle=b)).on_close_clicked()` executes `close_bundle_meshes()` and mutates `b.meta["ios_close"]` and `b.cad_meshes`. *(Legacy unit test `slicer/ImplantVN/tests/test_ios_close_step.py:62` passes a minimal `SimpleNamespace(demo_bundle=...)`.)*
  2. `_build()` (`:32-46`) never calls `self.refresh()`, so `self.button` starts enabled until an external `refresh()` runs.
- **Remediation:** Require explicit `getattr(layers, "mode", None) == "clinician"` and `getattr(gate, "is_intake_blocked", None) is False` (updating the legacy stub in `slicer/ImplantVN/tests/test_ios_close_step.py:62`), and call `self.refresh()` at the end of `_build()`.

### `P2-3` — `P2-03` Consistency Gaps: `gate=None`/`layers=None` Fail-Open Helpers + 17 Pre-Existing Bare `except Exception: pass` Blocks Across Modified UI Files

- **Files & Lines:**
  - `slicer/ImplantVN/ImplantVNLib/ui/chairside_panel.py:132, 135` (`build_case_readiness_summary`)
  - `slicer/ImplantVN/ImplantVNLib/ui/studio_chrome.py:485, 715, 773` (`layers is None` / `layers.mode is None` treated as clinician)
  - Bare `except Exception: pass` (AST-verified in V2-166-modified files): `decision_panel.py:1655, 1665`; `main_shell.py:1516, 1694`; `studio_chrome.py:317, 327, 1490, 1811, 1818, 1823, 1828, 1840`; `guide_window_panel.py:530, 555, 566, 571, 577` (17 total; `chairside_panel.py` itself has `0`).
- **Details:** `build_case_readiness_summary()` returns `intake_blocked=False` when `gate is None` (inconsistent with `studio_chrome.py:494`, which fails closed on `gate is None`), and `chairside_panel.py:132` + `studio_chrome.py:485, 715, 773` allow `layers is None` / `layers.mode is None`. While `ChairsidePanel.dispose()` cleanly eliminated its bare `except Exception: pass`, 17 pre-existing blocks remain in other modified UI files.
- **Remediation:** Fail closed on `gate is None` in `build_case_readiness_summary()`, fail closed on `layers is None` / `layers.mode != "clinician"` when a session is present, and convert remaining bare `except Exception: pass` Qt teardown catches to typed catches with debug/warning logging.

### `P3-1` — `V2-166` Test Fixture Retains `"SYNTHETIC"` Note From `SYNTHETIC.json`

- **Files & Lines:** `tests/test_v2_166_slicer_ui_governance_and_export_p0_hotfix.py:370-373`
- **Details:** `_write_verified_vendor_catalog()` clones `config/catalogs/SYNTHETIC.json` and leaves `"note": "SYNTHETIC — không phải sản phẩm thật..."` intact, which directly masked `P1-1`. Once `P1-1` enforces `_check_clinic_catalog_guards(meta)`, update the fixture to build a clean non-synthetic catalog and add negative tests for `is_template`, `TEMPLATE_PLACEHOLDER_NOT_CLINICAL`, `SYNTHETIC` notes/manufacturers, and catalog PHI.

---

## Verified PASS Items (Confirmed Closed by Adversarial Testing)

- **`DecisionPanelPresenter.banners` zero-echo (`P0-04` partial):** Rejected ASCII, Unicode/homoglyph, combining-mark, newline, and non-string `__str__` PHI values in `case_id`, `site_fdi`, and `proposal_record_id` produce zero echo inside `DecisionPanelPresenter.banners` (only `DecisionPanelPlaceholder` and subclass/`clinician_id` gaps in `P0-1` remain).
- **`P2-01-ui` (`guide_export_panel.py:920`):** `json.dumps(..., allow_nan=False)` verified by AST and runtime probe (`NaN` raises `ValueError: Out of range float values are not JSON compliant: nan`, zero non-compliant JSON emitted).
- **`ChairsidePanel.dispose()` (`chairside_panel.py:942-956`):** Typed `(RuntimeError, TypeError, AttributeError)` catch with `_LOGGER.warning` and `_last_dispose_error` verified; 0 bare `except Exception: pass` in `chairside_panel.py`.
- **`P1-01` core mechanics & `ReviewGraph` immutability:** Verified vendor catalogs unlock `build_verified_drilling_sequence_for_session` + `StudioChrome.compute_pdf_action_state` + `export_real_report`; missing kits, simulated kit/handpiece sources, `bool` geometry fields, reversed drills, duplicate `kit_ref`, duplicate `available_drill_lengths_mm`, mismatched `handpiece.kit_ref`, and corrupt JSON all fail closed (`MISSING_KIT` / `SIMULATED_KIT_FORBIDDEN`) with 100% immutable `ReviewGraph` (only catalog-level template/synthetic/PHI guard gap `P1-1` remains).
- **Strict `is_intake_blocked is False` across sibling panels (`P2-03`):** Verified across `pano_panel.py`, `tooth_seg_panel.py`, `mesh_io_panel.py`, `canal_panel.py`, `multi_implant_panel.py`, `implant_edit.py`, `reg_panel.py`, `main_shell.py`, `studio_chrome.py`, `guide_export_panel.py`, and `session_adapter.py`.
- **Static Gates:** `check_portability.py` (`0` violations), `check_windows_readiness.py` (`274 files, 0 findings`), Python `3.9` AST (`66 files OK`).
