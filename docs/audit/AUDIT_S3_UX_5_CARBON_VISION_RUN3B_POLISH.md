# AUDIT — S3-UX-5-CARBON-VISION-RUN3B-POLISH @ 78547c18

- **Auditor:** Independent Cross-Ecosystem Step 5 Auditor (Claude Opus 5.5 High · max5x), a different session from the implementer
- **Date:** 2026-12-19
- **Target:** `78547c18` (fix(ui): harden S3-UX-5 PythonQt safety, re-entrancy, closing & audit sanitization) on top of `0110b771`; base `37836474`
- **Mode:** read-only on source and tests; this report is the only file written (not committed)
- **Verification level:** pytest with mocked Qt/Slicer plus static and AST probes. **Not** run in `PythonSlicer` on `real_lower`/`real_upper`, **not** run on Windows, **not** clinically accepted.

## VERDICT (R2 @ 94a0301d): **PASS** — P0 = 0 · P1 = 0 · P2 = 0 · P3 = 5

> R1 @ 78547c18 was **FAIL** (P0 = 0 · P1 = 1 · P2 = 0 · P3 = 5). P1-1 is closed by `94a0301d`; see §7 (R2).

### R1 verdict (historical): **FAIL** — P0 = 0 · P1 = 1 · P2 = 0 · P3 = 5

The ticket fixes are coherent and the mandated suite is green. However, commit `78547c18` breaks an existing contract test that guards export-gate hygiene: S3-CAT-4 forbids silent `except …: pass` in `main_shell.py`. Under CLAUDE.md ("Từ chối khi: test fail") this blocks the merge.

---

## 1. Scope and hygiene

| Check | Result |
|---|---|
| `HEAD == 78547c18` | ✅ `78547c18e4d285e8de1326076e652068c4fa5d68` |
| Files changed vs `37836474` | ✅ exactly 7: `ui/case_qc_dashboard.py`, `ui/chairside_panel.py`, `ui/guide_export_panel.py`, `ui/implant_edit.py`, `ui/main_shell.py`, `ui/studio_chrome.py`, `tests/test_s3_ux_5_carbon_vision_run3b_polish.py` (+1329/−69) |
| Forbidden files (`scripts/doctor_qa_e2e.py`, `reslice_measure_panel.py`, `sinus_panel.py`, `canal_panel.py`, `guide_window_panel.py`, `ivn/*`, `tests/contracts/*`) | ✅ untouched |
| Py3.9 AST (`ast.parse(feature_version=(3,9))`) on all 7 files | ✅ clean. The `re.Pattern[str]` annotation in `main_shell.py` is safe: the module has `from __future__ import annotations` |
| Bare `except:` | ✅ 0 in all 7 files |
| **Silent `except …: pass`** | ❌ **5 new in `main_shell.py`** (L2337, 2357, 2365, 2383, 2394); 0 at base. See P1-1 |
| `check_portability.py` | ✅ `OK: 0 portability violations found.` |
| `check_windows_readiness.py --strict` | ✅ `370 files, 0 findings (strict)` |

## 2. Safety and governance regressions

| Area | Result |
|---|---|
| `_on_preview` re-raises `WorkflowGateError` | ✅ `guide_export_panel.py:2581-2584` keeps `except WorkflowGateError: … raise`. The new IOS-registration formatting only applies to the second handler (`DecisionError, GuideError, ValueError, OSError, RuntimeError`) |
| CS-2 multi-sleeve gate | ✅ `_require_multi_sleeve_allowed` and `MULTI_SLEEVE_CS2_BLOCK_MSG` are untouched. The sleeve-offset diagnostic (`:815`) and insertion check (`:846`) now also catch `WorkflowGateError`. Both are diagnostic-only, fail closed (`last_sleeve_check=None` plus a `BLOCKED ·` status), and are not export paths |
| Export gates (PDF / X-Nav / guide package) | ✅ the clinician and `is_intake_blocked is not False` check in `_on_export_pdf` is unchanged and still runs before the new busy/`_loading` guard. Adding an early return when `_loading`/`_closing` only blocks more. `require_export` and `require_plan_matches_approved` are untouched |
| ReviewGraph | ✅ no state mutation added. The audit log is only re-rendered as Vietnamese (`_format_audit_log_entry_vi`); data is unchanged. `ImplantEditPanel._guard` now shows `GuidePipelineError`/`WorkflowGateError` as `BLOCKED` instead of propagating. `fn()` has already aborted, so it fails closed |
| PHI / F06 | ✅ no new patient data in the repo or logs. Audit actor and free-text notes now go through `_sanitize_catalog_path_note` + `_sanitize_ui_status_text` (probe: `/Users/x/config/real_case_unlock.local.json` → `<dir>`). This is stricter than the old raw f-string |
| Tabs 0/1/2 | ✅ `addTab(flow,"Quy trình")` L935 · `addTab(audit_tab,"Kiểm định / Audit")` L972 · `AIStudioPanel` → `addTab(ai_tab,"AI Đề xuất (Nháp)")` L1002. Order and AIStudioPanel Tab 2 are preserved. The QC dashboard in the Audit tab switches to `compact=True,max_height=460`; the drawer in `studio_chrome` uses `max_height=280` |
| PythonQt property-vs-method traps on edited lines | ✅ none. The new calls `scroll.widget()`, `content.layout()`, `layout.activate()`, `verticalScrollBar()`, `setSliderPosition()`, `QProgressBar.setRange/setTextVisible` and `QApplication.setOverrideCursor/restoreOverrideCursor/processEvents(flags)` are all real methods. The existing property reads (`advanced.checked`, `_tabs.currentIndex`, `catalog_combo.count`, `handles_check.checked`) are unchanged |

## 3. Tests

**Mandated suite** (exact command, no `-n`):

```
PYTHONPATH=… .venv/bin/pytest -o addopts='' -q tests/test_s3_ux_5_carbon_vision_run3b_polish.py tests/test_hotfix_live_gui_run2.py tests/test_s2_2*.py tests/test_s2_3*.py tests/test_s3_ux_3*.py tests/test_cluster_f_ai_implant_pipeline.py tests/test_v2_222_doctor_qa_e2e.py
96 passed, 3 skipped in 69.34s
```

Note: the mandated `PYTHONPATH` entries `/Users/dinhphuhuy/Desktop/implant/slicer/ImplantVN` and `…/implant/ivn` do not exist. The tests add the worktree `ROOT` to `sys.path` themselves, so the **worktree code at 78547c18** is what ran (checked by reading the test header `ROOT = Path(__file__).resolve().parents[1]`).

**Extra regression sweep (auditor-initiated):**

```
tests/test_v2_166_slicer_ui_governance_and_export_p0_hotfix.py tests/test_v2_71_guide_catmull_undercut_and_occlusal_p2.py tests/*cs2*/*phi*/*f06*/*export_gate*…
1 failed, 524 passed
FAILED tests/test_s3_cat_4_export_gate_wiring.py::test_s3_cat_4_sources_py39_ast_and_no_bare_except_pass[slicer/ImplantVN/ImplantVNLib/ui/main_shell.py]
E AssertionError: Silent except: pass in slicer/ImplantVN/ImplantVNLib/ui/main_shell.py:2337
```

**Base comparison** (`git archive 37836474` into a temp directory, same tests):
- `test_s3_cat_4_sources_py39_ast_and_no_bare_except_pass[*]`: **all PASS at base** → regression introduced by this WP.
- `tests/test_audit_v214.py::test_gingival_suggestion_fail_closed_counterexamples` and `tests/test_audit_v2ux.py::test_vns_autoplan_cancelled_on_step_change_and_pose_drag`: **FAIL at base too** → pre-existing, not attributed to this WP (see §5).

**Broad sweep** of all 78 other test files that reference the 6 edited modules: see the addendum in §6.

## 4. Findings

### P1-1 — S3-CAT-4 hygiene contract broken: 5 silent `except …: pass` added to `main_shell.py`
- **File:** `slicer/ImplantVN/ImplantVNLib/ui/main_shell.py` L2337 (`_set_busy_indicator`: `bar.setVisible`), L2357 (`set_cursor`), L2365 (`restore_cursor`), L2383 (`_flush_ui_events` aux `repaint`), L2394 (`proc(flags)` TypeError/ValueError fallback; it falls through to `proc()`, but the handler body is still a bare `pass`).
- **Failure:** `tests/test_s3_cat_4_export_gate_wiring.py::test_s3_cat_4_sources_py39_ast_and_no_bare_except_pass[…main_shell.py]` → `AssertionError: Silent except: pass … main_shell.py:2337`. It passes at base `37836474`.
- **Why P1:** an existing merged contract test that guards the export-gate module goes red. Merging would turn `main` red, and CLAUDE.md requires rejection when a test fails. The S3-UX-5 test file checks Py3.9 and bare `except` but not silent `pass`, so the implementer's own suite missed it.
- **Fix:** in each handler, replace `pass` with `_LOGGER.debug("…skipped (%s)", type(exc).__name__)`. `ChairsidePanel.reset_scroll` already uses this pattern. Do not weaken the CAT-4 test.

### P3-1 — `install_clinic_case`: `fit_views` now runs outside any handler
`fit_views` moved from inside `try/except Exception` to after `self.refresh()`. If it raises (for example a slice node removed during `processEvents`), the exception escapes the Qt slot and skips `chairside.reset_scroll()` and `prepare_masks()`. The old behavior was arguably worse: it tore down the loaded scene. Suggest wrapping it in `try/except (RuntimeError, AttributeError, ValueError)` with a debug log. The demo path also catches only `ImportError`.

### P3-2 — `install_clinic_case`: `_set_busy_indicator(True)` is called outside `try` after `_loading = True`
If `_set_status` or `_status_label.repaint()` raises inside `_flush_ui_events` (those calls are unguarded), `_loading` stays `True` and the override cursor may stay set. That would lock out further case loads for the session. `_on_load_demo` and `_on_export_pdf` correctly call it inside `try`, so move it there here too.

### P3-3 — `_on_export_pdf`: `is_draft_pdf` is computed before `try`
`session.is_real_case()` and `is_clinic_case()` used to be covered by `except Exception` → `_export_blocked_text`. They are now outside it. Low probability; it fails loudly, not open.

### P3-4 — Audit-mode step buttons drop the visible provenance badge
`_format_audit_step_button_text` moves `[AI tạo]` / `[Bác sĩ đã sửa]` from the button text into the tooltip. This matches the existing Flow-mode pattern, and the state badge (`Nháp`, `Duyệt`, …) stays visible, so this is not a safety regression. It does reduce at-a-glance provenance in the strict-audit view. Also, `_AUDIT_STATE_BADGE_SHORT_VI` has dead keys (`Bản nháp AI`, `AI tạo`, `Đã chỉnh`, `Bị từ chối`, `Cần rà soát lại`) that never match `workflow_gate._STATE_LABELS_VI`. `Nháp` passes through unmapped, which is harmless.

### P3-5 — Threshold-key sanitizer drops the T-ID
`_THRESHOLD_KEY_PATTERNS` turns `T01 registration.max_heldout_tre_mm (mm) chưa được duyệt (bị từ chối: …)` into `sai số đích kiểm tra đăng ký tối đa (mm) chưa được duyệt (bị từ chối: …)`; the original `(mm)` is consumed, so the unit is not doubled. The probe showed the T-ID removed and the rejection reason kept. All `STEP_KEYS`, `_MANDIBLE_ONLY` and `_MAXILLA_ONLY` keys are mapped (0 unmapped). Clinicians lose the `T01` cross-reference to `real_case_unlock`; consider keeping it in a tooltip or a suffix.

## 5. Pre-existing (not counted against this WP)
- `tests/test_audit_v214.py::test_gingival_suggestion_fail_closed_counterexamples`: `ivn.guide_pipeline` now raises the PCA `UNKNOWN` message before the expected `lỗ` message. Also fails at base.
- `tests/test_audit_v2ux.py::test_vns_autoplan_cancelled_on_step_change_and_pose_drag`: autoplan cancel `Event` is already set. Also fails at base.

## 6. Addendum — broad related-UI sweep (partial, inconclusive)
I ran all 78 other test files that reference the 6 edited modules, serially. The run was **stopped at about 54% progress** (wall-clock limit, and the worktree moved to `94a0301d` mid-run). It showed 8 `F` markers in the progress output. Two are identified and pre-existing (§5). **The other 6 were not identified or compared against base**, so they are an open item, not counted as findings. The Lead should run the full suite (no `-n auto`) on `94a0301d` and compare against `37836474` before merging.

---

## 7. R2 — focused delta re-audit @ `94a0301d`

| Check | Result |
|---|---|
| `HEAD == 94a0301d` | ✅ `94a0301de23918563e94254cfc1e168e9df4eaa0` (`fix(ui): log skipped Qt ops in _set_busy_indicator/_flush_ui_events`) |
| Delta `78547c18..94a0301d` | ✅ only `slicer/ImplantVN/ImplantVNLib/ui/main_shell.py`, +10/−10 |
| Forbidden paths vs `37836474` (`tests/contracts/*`, `ivn/*`, `doctor_qa_e2e.py`, `reslice_measure_panel.py`, `sinus_panel.py`, `canal_panel.py`, `guide_window_panel.py`) | ✅ none touched |
| Content of the delta | ✅ all 5 silent `except …: pass` (L2337/2357/2365/2383/2394) now bind `as exc` and call `_LOGGER.debug("ImplantVNShellView.<fn>: <op> skipped (%s)", type(exc).__name__)`. Only the exception **type name** is logged: no message, path or PHI. Exception tuples are unchanged and control flow is unchanged (the `proc(flags)` fallback still falls through to `proc()`). `_LOGGER` is defined at module level (L39) |
| Py3.9 AST `main_shell.py` | ✅ parses with `feature_version=(3,9)`; bare `except` = 0; silent `except: pass` = 0 |
| `check_portability.py` | ✅ `OK: 0 portability violations found.` |
| `check_windows_readiness.py --strict` | ✅ `370 files, 0 findings (strict)` |
| R2 pytest (`tests/test_s3_cat_4_export_gate_wiring.py tests/test_s3_ux_5_carbon_vision_run3b_polish.py tests/test_hotfix_live_gui_run2.py tests/test_v2_222_doctor_qa_e2e.py`, no `-n`) | ✅ **48 passed, 0 failed** in 27.17 s |

**P1-1:** CLOSED. `test_s3_cat_4_sources_py39_ast_and_no_bare_except_pass[…main_shell.py]` passes.
**P3-1…P3-5:** unchanged and open, non-blocking.
**Open item:** the 6 unidentified failures in the partial broad sweep (§6) still need a full-suite base comparison by the Lead.

### R2 VERDICT: **PASS** — P0 = 0 · P1 = 0 · P2 = 0 · P3 = 5
Verification level: pytest with mocked Qt plus static probes only. Not run in `PythonSlicer` on `real_lower`/`real_upper`, not on Windows, not clinically accepted.
