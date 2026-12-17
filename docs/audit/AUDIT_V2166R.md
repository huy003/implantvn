VERDICT: FAIL
Audited Commit SHA: 54ecf064
Main Base SHA: 0ec9af4b
Finding Counts: P0: 0 | P1: 2 | P2: 2 | P3: 1
Auditor: Independent Opposite-Model Slicer UI Governance Re-Auditor · Branch: `team/AUDIT-V2166`

---

## Executive Verdict

- **HOLD / DO NOT MERGE (`VERDICT: FAIL`):** `V2-166 R2` (`54ecf064`) cleanly closes **both original P0s** (`P0-1`, `P0-2`), **`P1-1`** (all 5 template/synthetic/PHI catalogs blocked end-to-end including `real_lower` & `real_upper` on `PythonSlicer 3.9.10`), **`P2-2`**, **`P2-3`** (including `0` bare `except Exception: pass` across all 18 modified UI files), **`P3-1`**, and clean `git merge-tree` compatibility with `main @ 0ec9af4b`.
- However, independent adversarial re-probing uncovered **2 blocking P1** vulnerabilities (plus **2 P2** and **1 P3**):
  1. **`P1-1` (`AUDIT_V2166 P1-2` still open):** `_sanitize_ui_status_text()` (`chairside_panel.py:15-105`) breaks on standard Windows/macOS path characters (`'` apostrophes such as `C:\Users\Dr O'Connor\...` and `/System/Volumes/Data/Users/Dr O'Connor/...`, `()` parentheses such as `C:\Program Files (x86)\...` and `Nguyen Van A (1985)`, `,` commas, dotted directory names such as `Dr.Nguyen.VanA`, and >7-word segments), leaking patient directory names verbatim across `ChairsidePanel`, `MainShell`, `RealSetupDialog`, and `GuideExportPanel`. In addition, missed unsanitized exception handlers in `GuideExportPanel._on_preview()` (`:1230, 1234`), `_finish_suggestion()` (`:776`), `_suggest_gingival()` (`:739`), `SinusPanel.run()` (`:383`) / `run_graft()` (`:403`), `StudioChrome.compute_pdf_action_state()` (`:581, 610`), and `DecisionPanelPresenter._run_startup_gate()` (`:661, 664`) echo even plain POSIX paths verbatim onto UI labels/reasons.
  2. **`P1-2` (`AUDIT_V2166 P1-3` / `P0-05` bypass):** `GuideWindowPanel._live()` (`guide_window_panel.py:198-218`) omits both `session.step_available(7)` and `is_ai_actor(self._actor(guide))` (and `_window_edit_block_reason()` at `:347-371` also omits `is_ai_actor`). On an `audit`-mode real case with Step 7 locked (`step_available(7) == False`) and AI actor `"codex"`, calling `on_apply_size()` / `on_remove()` / `on_add()` / `on_auto()` / `_mark()` succeeds and mutates `step.windows` (`windows_left: 1 -> 0`) or scene markups, bypassing the UI button lock.

---

## Replay Disposition Matrix — All `AUDIT_V2166.md` Findings (`2 P0 · 3 P1 · 3 P2 · 1 P3`)

| Prior ID | Scope | R2 Re-Audit Status | Notes |
| :--- | :--- | :--- | :--- |
| `P0-1` | `DecisionPanelPlaceholder` PHI echo + startup gate subclass/`__eq__` + `clinician_id` E2 | **CLOSED** | Exact `type is str/int` + `\Z` regex + zero-echo `<case_id đã ẩn>`/`<FDI đã ẩn>` + redacted E2 verified on `.venv` & `PythonSlicer 3.9.10`. *(Residual EKB/candidate banners tracked under `P1-1` / `P2-2`.)* |
| `P0-2` | `ResliceMeasurePanel` `ReviewGraph` mutation under QC lock / consultation + disabled controls | **CLOSED** | `_edit_block_reason()` + `_set_controls_enabled()` enforced across all 6 actions (`_follow_toggled`, `_sync_mpr`, `_place_ruler`, `_clear_rulers`, `_sample_profile`, `_save_assessment`) + `refresh()`. `ReviewGraph` 100% immutable. *(Non-bool `step_available(5)` tracked under `P2-1`.)* |
| `P1-1` | `build_verified_drilling_sequence_for_session` catalog template/synthetic/PHI guards | **CLOSED** | `main_shell.py:103-104` enforces `read_json` + `_check_clinic_catalog_guards`. All 5 unsafe catalogs + `bool` numeric fields + VN phone PHI fail closed (`None -> MISSING_KIT`); genuine vendor catalog unlocks `real_lower` & `real_upper` on `PythonSlicer 3.9.10`. |
| `P1-2` | `_sanitize_ui_status_text()` path leaks + unsanitized error-path status setters | **STILL OPEN (`P1-1`)** | Breaks on `'`, `()`, `,`, dotted dirs, >7-word paths; missed unsanitized exception handlers in `GuideExportPanel._on_preview`/`_finish_suggestion`/`_suggest_gingival`, `SinusPanel`, `StudioChrome`, `DecisionPanelPresenter`. |
| `P1-3` | `GuideWindowPanel` phantom crash + locked/consultation mutation bypass | **PARTIAL (`P1-2`)** | Phantom crashes & intake-locked/consultation `on_apply_size`/`on_remove` closed; `_live()` still bypasses `step_available(7)` and `is_ai_actor(actor)`. |
| `P2-1` | `SinusPanel` `step_available(3)` + `_toggle_draft()` + `_draft` disable | **CLOSED (residual `P2-2`)** | `step_available(3)` & `_draft.setEnabled(active)` & visibility `False` verified; `_toggle_draft()` still calls `_invalidate()` when inactive (`P2-2`). |
| `P2-2` | `IOSClosePanel` `_MISSING` sentinel + initial `refresh()` in `_build()` | **CLOSED** | `_MISSING` removed; fails closed on missing `layers`/`gate` & non-False `is_intake_blocked`; `_build()` calls `self.refresh()`. |
| `P2-3` | Fail-closed `gate=None`/`layers=None` + 17 bare `except Exception: pass` | **CLOSED** | `build_case_readiness_summary` & `StudioChrome` fail closed on `gate=None`/`layers=None`; AST verified `0` bare `except Exception: pass` across all 18 modified UI files. |
| `P3-1` | Clean non-synthetic vendor catalog test fixture | **CLOSED** | `_write_verified_vendor_catalog()` builds clean commercial fixture (`note` has zero `"SYNTHETIC"`). |

---

## Dual-Runtime, Static & Merge-Compatibility Verification

- **Required `.venv` pytest (`Python 3.14.6`, via `orchestrator-poc/ivn_team/resource_guard.py --kind python --wait --`):**
  `pytest -q -n 2 tests/test_v2_166_slicer_ui_governance_and_export_p0_hotfix.py slicer/ImplantVN/tests/test_decision_panel.py slicer/ImplantVN/tests/test_slicer_shell.py slicer/ImplantVN/tests/test_v2_ux_chairside.py` → **PASS (`97 passed in 33.17s`)**.
- **Headless `PythonSlicer` (`~/Applications/Slicer.app/Contents/bin/PythonSlicer`, `3.9.10`):**
  - All 18 modified UI modules import cleanly (`PYTHONSLICER_IMPORTS_OK`).
  - `DecisionPanelPlaceholder` zero-echo (with `_HAS_QT=False`; see `P3-1`), `ResliceMeasurePanel` QC-lock `ReviewGraph` immutability, `GuideWindowPanel` phantom slot safety, and `GuideExportPanel` `json.dumps(..., allow_nan=False)` verified (`PASS`).
  - Both real CBCT bundles verified end-to-end on `PythonSlicer 3.9.10`:
    - `real_lower` (`shape=(450, 550, 550)`): verified vendor catalog → `good_seq=True, good_pdf=True`; template catalog → `bad_seq=False, bad_pdf=False, MISSING_KIT=True`.
    - `real_upper` (`shape=(262, 394, 394)`): verified vendor catalog → `good_seq=True, good_pdf=True`; template catalog → `bad_seq=False, bad_pdf=False, MISSING_KIT=True`.
  - `P1-1` sanitizer apostrophe/parens/dotted-dir leaks and `StudioChrome` `real_missing` OSError leak independently reproduced on `PythonSlicer 3.9.10`.
- **Merge compatibility with live `main @ 0ec9af4b`:** `git merge-tree --write-tree main HEAD` → **PASS** (clean merge tree `6b0bb552fb41f2af2c1bd6642faec4087b1be256`, zero conflicts; `main` changes in `logic/workflow_gate.py`, `logic/chairside_export.py`, `logic/real_unlock.py`, `logic/shell_logic.py` are compatible).
- **Static Gates:**
  - `git diff --check e4d56b81~1..HEAD` → **PASS** (0 whitespace/conflict issues).
  - `scripts/check_portability.py ivn slicer scripts tests/test_v2_166_slicer_ui_governance_and_export_p0_hotfix.py` → **PASS** (`OK: 0 portability violations found.`).
  - `scripts/check_windows_readiness.py ivn slicer scripts` → **PASS** (`Windows readiness: 274 files, 0 findings (advisory)`).
  - Python 3.9 AST (`ast.parse(..., feature_version=(3, 9))`) → **PASS** (`AST_39_OK (66 files)`).
  - Undefined globals / circular imports (`importlib` + `symtable` across all 18 modified UI files) → **PASS** (`0` undefined globals, `0` bare `except Exception: pass`).

---

## Blocking Findings — P1 (2)

### `P1-1` — `AUDIT_V2166 P1-2` Still Open: `_sanitize_ui_status_text()` Leaks Clinic Paths Containing `'`, `()`, `,`, Dotted Dirs, or >7 Words + Missed Unsanitized Exception Handlers

- **Files & Lines:**
  - `slicer/ImplantVN/ImplantVNLib/ui/chairside_panel.py:15-105` (`_PATH_SEG_WORD`, `_PATH_SEG_SPACED`, `_FILE_EXT_RE`, `_QUOTED_CANDIDATE_RE`, `_UNQUOTED_HOST_PATH_RE`, `_replacement_for_raw_path`, `_sanitize_ui_status_text`)
  - `slicer/ImplantVN/ImplantVNLib/ui/guide_export_panel.py:459, 540, 739, 776, 1230, 1234` (`_on_check_sleeve_offset`, `_finish_insertion`, `_suggest_gingival`, `_finish_suggestion`, `_on_preview`)
  - `slicer/ImplantVN/ImplantVNLib/ui/sinus_panel.py:383, 403` (`run`, `run_graft`)
  - `slicer/ImplantVN/ImplantVNLib/ui/studio_chrome.py:581, 610` (`compute_pdf_action_state`)
  - `slicer/ImplantVN/ImplantVNLib/decision_panel.py:661, 664` (`_run_startup_gate` EKB error banner `E3`)
- **Root Cause:**
  1. `_PATH_SEG_WORD = r"[^\s/\\:*?\"<>|'\"();,]+"` (`chairside_panel.py:15`) excludes `'`, `(`, `)`, `;`, and `,` — all legal, routine characters in real Windows and macOS paths (`C:\Users\Dr O'Connor\...`, `C:\Program Files (x86)\...`, `/Users/Dr An/Patients/Nguyen Van A (1985)/...`, `/Users/Dr An/Patients/Nguyen, Van A/...`). `_PATH_SEG_SPACED` (`:16`) also caps segments at 6 spaces (`{0,6}`).
  2. `_QUOTED_CANDIDATE_RE = re.compile(r"""(['"])([^'"\r\n]{2,512})\1""")` (`:38`) forbids `'` even inside double quotes and terminates single-quoted Python `OSError` / `PermissionError` strings (`Permission denied: 'C:\Users\Dr O'Connor\...'`) at the apostrophe inside `O'Connor`, leaking the entire trailing path and patient folder verbatim across `ChairsidePanel.show_message()`, `MainShell._on_export_pdf()`, `RealSetupDialog._save()`, `GuideExportPanel._finish_preview()`, and `GuideExportPanel._finish_package()`.
  3. `_FILE_EXT_RE` (`:17-19`) matches arbitrary `.[A-Za-z][A-Za-z0-9]{0,9}` suffixes instead of allowlisted file extensions, causing dotted patient directory names like `/Users/DrAn/Patients/Dr.Nguyen.VanA` to be emitted verbatim as a "basename".
  4. R2 missed multiple UI error-path status setters that still interpolate raw `str(exc)` without calling `_sanitize_ui_status_text()` (so even plain no-space POSIX paths leak 100% raw): `GuideExportPanel._on_preview()` (`:1230, 1234`), `GuideExportPanel._finish_suggestion()` (`:776`), `GuideExportPanel._suggest_gingival()` (`:739`), `GuideExportPanel._on_check_sleeve_offset()` (`:459`), `SinusPanel.run()` (`:383`), `SinusPanel.run_graft()` (`:403`), `StudioChrome.compute_pdf_action_state()` (`:581, 610`), and `DecisionPanelPresenter._run_startup_gate()` (`:661, 664`). Additionally, raw DICOM tags (`(0010,0010) PatientName=NGUYEN^VAN^A`), Vietnamese patient names/phones, and F06 HU strings inside exception text are not scrubbed by `_sanitize_ui_status_text()`.
- **Deterministic Repro & Observed Output (verified on `.venv 3.14.6` & `PythonSlicer 3.9.10`):**
  ```python
  # PYTHONPATH=".:slicer/ImplantVN"
  from ImplantVNLib.ui.chairside_panel import _sanitize_ui_status_text

  # 1) Apostrophe, parentheses, comma, dotted dir, >7-word paths:
  _sanitize_ui_status_text(r"[Errno 13] Permission denied: 'C:\Users\Dr O'Connor\Patients\Nguyen Van A\report.pdf'")
  # Observed: "[Errno 13] Permission denied: '<dir>'Connor\\Patients\\Nguyen Van A\\report.pdf'"

  _sanitize_ui_status_text(r"Lưu /System/Volumes/Data/Users/Dr O'Connor/Patients/Nguyễn Văn A/guide.stl")
  # Observed: "Lưu <dir> O'Connor/Patients/Nguyễn Văn A/guide.stl"

  _sanitize_ui_status_text(r'Failed: "C:\Users\Dr O' + "'Connor" + r'\Patients\Nguyen Van A\report.pdf"')
  # Observed: 'Failed: "<dir> O\'Connor\\Patients\\Nguyen Van A\\report.pdf"'

  _sanitize_ui_status_text(r"Lưu C:\Program Files (x86)\Clinic\Nguyen Van A (1985)\guide.stl")
  # Observed: "Lưu <dir> Files (x86)\\Clinic\\Nguyen Van A (1985)\\guide.stl"

  _sanitize_ui_status_text("Lưu /Users/Dr An/Patients/Nguyen, Van A/guide.stl")
  # Observed: "Lưu <dir>, Van A/guide.stl"

  _sanitize_ui_status_text("Lưu /Users/DrAn/Patients/Dr.Nguyen.VanA")
  # Observed: "Lưu Dr.Nguyen.VanA"

  # 2) Missed unsanitized exception handlers (plain POSIX path leaks 100% raw):
  # GuideExportPanel._on_preview() on OSError("[Errno 13] Permission denied: '/Users/DrAn/Patients/NguyenVanA/guide.stl'"):
  #   status.text == "XEM TRƯỚC NHÁP (0.38mm) — KHÔNG DÙNG IN STL\nKhông dựng được máng: [Errno 13] Permission denied: '/Users/DrAn/Patients/NguyenVanA/guide.stl'"
  # GuideExportPanel._finish_suggestion() on OSError("Denied: '/Users/DrAn/Patients/NguyenVanA/ios.stl'"):
  #   status.text == "Không tạo gợi ý. Denied: '/Users/DrAn/Patients/NguyenVanA/ios.stl'"
  # SinusPanel.run() on RuntimeError("Failed at /Users/DrAn/Patients/NguyenVanA/cbct.nrrd"):
  #   _status.text == "RBH = UNKNOWN (không đủ dữ liệu xác nhận RBH)\nBLOCKED • Failed at /Users/DrAn/Patients/NguyenVanA/cbct.nrrd"
  # StudioChrome.compute_pdf_action_state() on real_missing OSError("Denied: '/Users/DrAn/Patients/NguyenVanA/step9.json'"):
  #   block_reason_vi == "Không kiểm tra được điều kiện Bước 9: Denied: '/Users/DrAn/Patients/NguyenVanA/step9.json'"
  # DecisionPanelPresenter._run_startup_gate() on kb.verify() OSError:
  #   banners[-1]["message"] == "Không kiểm tra được kho tri thức EKB: Permission denied: 'C:\\Users\\Dr O'Connor\\Patients\\Nguyen Van A\\kb.jsonl'"
  ```
- **Remediation:**
  1. Harden `_sanitize_ui_status_text()` to: (a) match double-quoted paths with `"([^"\r\n]+)"` (allowing `'` inside) and single-quoted Python `OSError` paths with greedy match up to the closing `'` at end-of-line/delimiter so internal apostrophes like `O'Connor` are consumed; (b) allow `'`, `(`, `)`, `,` in unquoted path segments (without a 6-space cap) while stripping trailing sentence punctuation; (c) restrict preserved leaves in `_FILE_EXT_RE` to an explicit clinical/artifact file extension allowlist (`stl`, `ply`, `obj`, `vtk`, `vtp`, `pdf`, `json`, `jsonl`, `dcm`, `nii`, `nii.gz`, `nrrd`, `npz`, `png`, `csv`, `txt`, `mrml`) so dotted directories like `Dr.Nguyen.VanA` always collapse to `<dir>`; and (d) scrub DICOM tag tuples/PHI markers (`(0010,xxxx)`, `PatientName=...`, phone/CCCD runs) and F06 HU tokens when formatting arbitrary exception text.
  2. Route ALL remaining error-path status setters through `_sanitize_ui_status_text()` (or closed error codes): `GuideExportPanel._on_preview` (`:1230, 1234`), `_finish_suggestion` (`:776`), `_suggest_gingival` (`:739`), `_on_check_sleeve_offset` (`:459`), `_finish_insertion` (`:540`), `SinusPanel.run` (`:383`) & `run_graft` (`:403`), `StudioChrome.compute_pdf_action_state` (`:581, 610`), and `DecisionPanelPresenter._run_startup_gate` (`:661, 664`).

---

### `P1-2` — `AUDIT_V2166 P1-3` / `P0-05` Governance Bypass: `GuideWindowPanel._live()` Omits `step_available(7)` and `is_ai_actor(actor)` Checks

- **Files & Lines:**
  - `slicer/ImplantVN/ImplantVNLib/ui/guide_window_panel.py:198-218` (`_live`)
  - `slicer/ImplantVN/ImplantVNLib/ui/guide_window_panel.py:219-306` (`_mark`, `on_add`, `on_apply_size`, `on_remove`, `on_auto`)
  - `slicer/ImplantVN/ImplantVNLib/ui/guide_window_panel.py:347-371` (`_window_edit_block_reason`)
- **Root Cause:**
  - R2 added `step_available(7)` inside `_window_edit_block_reason()` (`:365-367`) to disable the edit buttons in `_sync()`, **but `_live()` (`:198-217`) never checks `step_available(7)` and neither `_live()` nor `_window_edit_block_reason()` checks `is_ai_actor(self._actor(guide))`**.
  - Consequently, on a real case in `audit` mode where Step 7 is locked (`step_available(7) == False`) and/or the active actor is an AI agent (`"codex"`), calling `on_apply_size()`, `on_remove()`, `on_add()`, `on_auto()`, or `_mark()` succeeds and mutates `step.windows` (or creates a `vtkMRMLMarkupsLineNode` in `slicer.mrmlScene`), contradicting both `_window_edit_block_reason()` and `ResliceMeasurePanel._edit_block_reason()`. *(STL build/export remains blocked by `_require_window_gate()`, preventing P0 export escalation.)*
- **Deterministic Repro & Observed Output:**
  ```python
  # PYTHONPATH=".:slicer/ImplantVN"
  from types import SimpleNamespace as NS
  from ImplantVNLib.logic.shell_logic import ShellSession
  from ImplantVNLib.ui import guide_window_panel as gwp

  s_aud = ShellSession(case_id="IVN-0046", site_fdi=46, pathway="mandible", workflow_mode="audit")
  s_aud.demo_bundle = NS(pathway="mandible", is_real=True)
  s_aud.is_real_case = lambda: True
  s_aud.current_real_pose = lambda: NS(platform_lps=(0,0,0), axis_lps=(0,0,-1), diameter_mm=4.0, length_mm=10.0)
  assert s_aud.step_available(7) is False

  gw = gwp.GuideWindowPanel(guide_provider=lambda: NS(session=s_aud, actor_provider=lambda: "codex"))
  st = gw._ensure_step()
  st.add_window((0.0, 0.0, 0.0), x_axis_lps=(1.0, 0.0, 0.0), up_axis_lps=(0.0, 0.0, 1.0))
  gw.size_spins = [NS(value=5.0), NS(value=5.0), NS(value=5.0)]

  # Observed:
  # gw._window_edit_block_reason() == "Bước 7 chưa mở khóa — cần duyệt các bước trước."
  # gw.on_apply_size() -> "Đã đổi kích thước cửa sổ #1"   (MUTATED while Step 7 locked + actor='codex'!)
  # gw.on_remove()     -> "Đã xóa cửa sổ #1"              (windows_left == 0!)
  ```
- **Remediation:**
  1. Add `is_ai_actor(self._actor(guide))` to `_window_edit_block_reason()` (`:347-371`).
  2. Enforce both `step_available(7) is True` (when callable) and `not is_ai_actor(self._actor(guide))` inside `_live()` (`:198-218`), raising `WorkflowGateError` when violated so `_mark()`, `on_add()`, `on_apply_size()`, `on_remove()`, `on_auto()`, `on_build()`, and `on_export()` fail closed uniformly.

---

## Non-Blocking Findings — P2 (2) & P3 (1)

### `P2-1` — Non-Boolean Approval / Gate Tokens Fail Open Across UI Governance Gates

- **Files & Lines:**
  - `slicer/ImplantVN/ImplantVNLib/ui/studio_chrome.py:376, 542` (`drilling_sequence_ready is False`; `bool(can_export_fn())`)
  - `slicer/ImplantVN/ImplantVNLib/ui/guide_export_panel.py:1062` (`_clinic_preview_approved` uses `bool(can_export())`)
  - `slicer/ImplantVN/ImplantVNLib/ui/guide_window_panel.py:366, 392, 402, 405` (`not step_avail(7)`, `not can_export()`, `not clinic_approved()`)
  - `slicer/ImplantVN/ImplantVNLib/ui/reslice_measure_panel.py:235` (`not step_avail(5)`)
  - `slicer/ImplantVN/ImplantVNLib/ui/ios_close_panel.py:60` (`not step_avail(4)`)
  - `slicer/ImplantVN/ImplantVNLib/ui/sinus_panel.py:456` (`bool(step_avail(3))`)
- **Details & Repro:** While `is_intake_blocked is False` and `DecisionPanelPresenter` (`upstream_approved is not True`) properly enforce exact booleans, the checks above use Python truthiness or `is False` negation:
  - `StudioChrome.compute_pdf_action_state(sess_ok, actor="BAC-SI-TAI-MAY", drilling_sequence_ready=0)` and `drilling_sequence_ready="no"` both return `enabled=True` (only exact `False` blocks).
  - `GuideExportPanel._clinic_preview_approved()` with `can_export_report=lambda: "not_a_bool_string"` returns `True`.
  - `ResliceMeasurePanel._edit_block_reason()` with `step_available=lambda _: "blocked"` returns `None`; `IOSClosePanel._block_reason()` with `step_available=lambda _: "no"` returns `None`.
- **Remediation:** Enforce exact booleans: `drilling_sequence_ready is not None and drilling_sequence_ready is not True` in `studio_chrome.py:376`, and `... is True` (rejecting non-`bool` truthy strings/ints) for `step_available(...)`, `can_export_report()`, and `_clinic_preview_approved()`.

### `P2-2` — `DecisionPanelPresenter._validate_candidates_and_result()` Echoes Raw Rejected Objects/Keys Into Banner `E4` + `SinusPanel._toggle_draft()` Still Calls `_invalidate()` While Inactive

- **Files & Lines:**
  - `slicer/ImplantVN/ImplantVNLib/decision_panel.py:730, 733, 749, 783, 796, 800, 805`
  - `slicer/ImplantVN/ImplantVNLib/ui/sinus_panel.py:165-172`
- **Details & Repro:**
  1. Passing `candidates=["NGUYEN VAN A 0901234567"]` into `DecisionPanelPresenter` emits banner `E4`: `"Phần tử candidate không hợp lệ: 'NGUYEN VAN A 0901234567'"` (`:730`); similar raw `{cid!r}` / `{d_id!r}` echoes exist at `:733, 749, 783, 796, 800, 805`.
  2. `SinusPanel._toggle_draft()` (`:165-172`) now keeps `direction` hidden (`show_draft = False`) when `not self._active`, closing `AUDIT_V2166 P2-1`'s visibility leak, **but** still executes `self._invalidate()` and mutates `self._status` / `self.result` when invoked while `self._active is False` (instead of early-returning after ensuring visibility is `False`).
- **Remediation:** Redact untrusted candidate/ID values in `_validate_candidates_and_result()` banners (`E4`), and guard `SinusPanel._toggle_draft()` so inactive toggles do not mutate `self.result` / `self._status` (only keeping draft hidden and returning).

### `P3-1` — `decision_panel.py` `_HAS_QT` Check Fails Under Headless `PythonSlicer`

- **Files & Lines:** `slicer/ImplantVN/ImplantVNLib/decision_panel.py:44-48`
- **Details & Repro:** `decision_panel.py` sets `_HAS_QT = True` whenever `import ctk; import qt` succeeds without verifying `hasattr(qt, "QWidget")` (unlike `main_shell.py:20` and `ios_close_panel.py:9`). Under headless `~/Applications/Slicer.app/Contents/bin/PythonSlicer` (`3.9.10`), `import qt` returns a namespace without `QWidget`, so `DecisionPanelPlaceholder()` raises `AttributeError: module 'qt' has no attribute 'QWidget'`.
- **Remediation:** Change `:48` to `_HAS_QT = hasattr(qt, "QWidget") and hasattr(ctk, "ctkCollapsibleButton")`.
