# AUDIT — S3-UX-7-RUN4-P0-SAFETY-AND-ASYNC (Independent Step 5, cross-ecosystem)

- **Auditor:** Claude Opus 5.5 (High, max5x), separate session from the implementer; worked read-only (the only file written is this report)
- **Worktree / HEAD:** `implantvn-team-wt/AUDIT-S3-UX-7` @ `554ce246` (2 commits: `e6849819`, `554ce246`) vs base `0b9b483a`
- **Date:** 2026-12-19
- **Reference:** `outputs/doctor_qa/live_run4_353d5d11/DOCTOR_QA_REPORT.md` (Run #4, `BLOCKED_P0`)
- **Verification tier:** headless pytest (host `.venv` + PythonSlicer 3.9.10) plus independent auditor probes. **No live Slicer 5.8.1 GUI Doctor-QA Run #5 exists for this HEAD**, so nothing here counts as clinical validation.

## VERDICT: **HOLD** — P0 = 2 · P1 = 3 · P2 = 2 · P3 = 4

The Persona C stale-guide/PASS-badge P0, the `WorkflowGateError` Qt-slot P0, the MPR-reset P1 and the P2 polish items are correctly fixed at code and headless-test level, and no safety gate was weakened.

The Run #4 **async case open / session reopen P0 is not fixed on the paths production users actually take.** The async path is only switched on by a private flag (`_prefer_async_open`) that only `scripts/doctor_qa_e2e.py` sets. The session-reopen async method (`open_session_async`) has no production caller. So the Doctor-QA harness now measures a configuration that clinicians never run.

---

## 1. Scope & governance

| Check | Result |
|---|---|
| Changed files ⊆ owned set (10 files) | PASS: exactly `shell_logic.py`, `guide_export_panel.py`, `implant_edit.py`, `main_shell.py`, `reg_panel.py`, `reslice_measure_panel.py`, `session_adapter.py`, `scripts/doctor_qa_e2e.py`, `tests/test_s3_ux_7_run4_p0_safety_and_async.py`, `tests/test_cluster_f_ai_implant_pipeline.py` |
| `tests/contracts/*` edits | PASS: 0 |
| `FREEZE_THRESHOLD_MS = 3000.0`, `_PROGRESS_HINTS`, `FreezeDetector.record` logic | Unchanged (but see P2-2: the set of labels the detector treats as a progress indicator was widened) |
| Persona A/B/C assertions in `doctor_qa_e2e.py` | No assertion removed. The only additions are `wait_fn=` plumbing, `_prefer_async_open = True` (see P0-1) and direct `open_session_async` (see P0-2) |
| CS-2 / PHI / F06 / ReviewGraph | Not weakened. `_render_draft_pdf` (PHI reject + F06 quantitative-density reject + `case_id` type check) still runs before any write, on the main thread, in `_poll_export_pdf`. `_export_gate_tooltip_and_enabled` is a **stricter** read-only CS-2 pre-check (fails closed on exception) |
| Py3.9 AST (`feature_version=(3,9)`, PythonSlicer) | PASS: all 10 files |
| `scripts/check_windows_readiness.py --strict` | PASS: 371 files, 0 findings |
| `scripts/check_portability.py` | PASS: 0 violations |
| `scripts/check_wp_gate.py --wp S3-UX-7` | **FAIL**: missing `outputs/agent_mailbox/to_claude/S3-UX-7_DONE.md` in both the audit worktree and the implementer worktree (P2-1) |

## 2. Test execution (always `-o addopts=""`, never `-n auto`)

| Runtime | Command scope | Result |
|---|---|---|
| `.venv` pytest | 9 files (S3-UX-7, S3-UX-5, S2-1, S2-2, S2-3, hotfix run2/run3, a1121_22, cluster_f) | **132 passed, 13 skipped, 0 failed** (69.4 s) |
| PythonSlicer 3.9.10 (UTF-8 env) | `test_s3_ux_7_run4_p0_safety_and_async.py`, `test_audit_a1121_22.py`, `test_hotfix_live_gui_run3.py` | **55 passed, 0 failed** (11.5 s) |
| Auditor probes (`/tmp`, not committed) | see §5 | Probe A **confirms P0-1**; Probe B **reproduces P1-1** |
| Worker-side timing (PythonSlicer, real bundles, read-only) | `get_real_bundle()` | `real_lower` **7.28 s** (450×550×550), `real_upper` **5.01 s** (262×394×394) |

## 3. Ticket-by-ticket verification against Run #4

| Run #4 ticket | Status | Evidence |
|---|---|---|
| **P0 Persona C stale guide / PASS badge** | **FIXED** (headless) | `shell_logic.py:695`: `current_real_pose()` returns `draft_implant_pose` only when `plan_edit is None` **and** `demo_mode` **and** `not is_clinic_case()`. Audit mode: `set_workflow_mode` also nulls the draft (`:432`). Clinic: excluded by the condition. `implant_edit._on_editor_change` refuses to write the draft on clinic cases (`:999`). A drag or size edit goes `_on_editor_change` → `_on_pose_change` → guide `refresh()`; the `_export_key` context now differs (its `[2]` is the draft pose), so `_clear_preview()` runs. That removes `preview_node`, `last_preview` and sleeve/print/extended QC. Stability QC is cleared on a pose-key change, and `decision_panel` is cleared on `context is not None`. `_finish_preview` keeps a fresh preview: after publish `_preview_inputs` equals the key, and the new `_preview_inputs is None` clause in `refresh` does not fire. The AI-Studio apply path (`main_shell.py:1844`) is covered by `refresh()`'s `_decision_inputs != decision_inputs()` invalidation (`:3149`). |
| **P0 sync freeze on case open / session reopen / PDF** | **NOT FIXED in production** | See **P0-1, P0-2, P1-1, P1-2**. Code built only for the harness works as designed under mocks (worker thread, generation tokens, `Clear(0)` → `_cancel_shell_async_jobs` resets `_loading`, busy bar and cursor; no Qt/MRML on worker; `prepare_draft_report_payload` is Qt-free). |
| **P0 `WorkflowGateError` out of Qt `clicked` slot** | **FIXED** (headless) | `export_button` / `preview_button` now connect to `_on_export_clicked` / `_on_preview_clicked`, which catch `WorkflowGateError` and set sanitized `"BLOCKED — …"`. The raw `_on_export` / `_on_preview` keep their bare `raise` for programmatic callers. `chairside_panel.py:1173` (`start_package`) is already inside `except Exception`. `export_button` is now disabled proactively when the read-only CS-2 status is blocked; the multi-sleeve and exception paths fail closed. |
| **P1 MPR SliceToRAS persists across cases** | **FIXED** (headless only) | `reset_slice_orientations_to_standard()` (Red→Axial, Green→Coronal, Yellow→Sagittal, `UpdateMatrices`) is called in `_before_case_change`, in `ResliceMeasurePanel.refresh` on `sync_case` (`_restore_views(reset_standard=True)` drops captured oblique views unconditionally), and before `fit_views`. It is functionally equivalent to the OSS pattern in `opensource/SlicerAutomatedDentalTools/GreedyReg/GreedyReg.py:1442-1449` (`SetOrientationToDefault` after an oblique view). **Not verified on a live Slicer 5.8.1 GUI** (P1-3). |
| **P1 `profile` collapses to 1 line** | **FIXED** | `reslice_measure_panel.py:677` `setMinimumHeight(88)` |
| **P1 raw tokens** (scoped part) | **FIXED for owned panels** | `_humanize_guide_ui_text`, `_humanize_primary_stability_text`, `_humanize_mpr_warning`. Provenance meaning is kept (`bsr_observed` → "tham số quan sát từ BSR", `ivn_estimated_no_bsr_formula` → "ước tính nội bộ (chưa có công thức BSR)"); the ESTIMATED/UNVERIFIED tags are not stripped. |
| **P2 empty `report_text` / `history_text`** | **FIXED** | Hidden in `preview_only` when empty; the history label is now a member so it can be hidden. |
| **P2 tab title** | **FIXED** | `"Kiểm định"` + tooltip `"Kiểm định / Audit"` (cluster_f fake-Qt tab stub updated accordingly; not a contract file) |
| **P2 misleading "Đã hủy ghép tự động"** | **FIXED** | `cancel_auto(user_initiated=…)`; fresh load and programmatic cancel show `"Chưa chạy ghép tự động…"` |
| P1 DrillProtocolPanel crush, P1 Sinus/QC drawer, P1 residual tokens in `prosthetic_panel` / `multi_implant_panel` / `studio_chrome`, P2 3D camera/glyphs | **Out of WP scope**: still open from Run #4 (tracking only, not counted) | |

---

## 4. Findings

### P0-1: Production case-open paths are still synchronous; async is enabled only by a harness-set private flag
- `main_shell.py:2142`: `open_case(key)` uses async only if `_prefer_async_open` is true. That flag defaults to `False` (`:692`), and the **only** place it is set to `True` is `scripts/doctor_qa_e2e.py:2547-2548`.
- These production entry points call `open_case(key)` or `_on_load_demo()` with no async and therefore load synchronously on the Qt main thread:
  - the Welcome primary CTAs `"Mở ca mẫu hàm dưới/trên"` (`studio_chrome.py:1520/1528` → `_open_sample` → `shell.open_case`, `:1942-1946`);
  - startup auto-load (`ImplantVN.py:283` `view.open_case(DEFAULT_CASE_KEY)`);
  - chairside post-segmentation reload (`chairside_panel.py:1376` `load_selected_demo()` → `_on_load_demo()`).
- Only the advanced-picker quick buttons (`:843`) and `"Nạp ca đã chọn"` (`:855`) are async.
- **Probe A (passed = confirms bug):** with the fixture defaults, `shell.open_case("real_lower")` runs `get_real_bundle` on the **main thread** and `_load_job is None`.
- **Impact:** the 15.4 s / 8.0 s freezes from Run #4 (`persona_a.*.open_case`, `persona_b.real_lower.reopen_case`) persist for clinicians, including on the most common first click (the Welcome CTA). Because the harness flips the private flag, a future Run #5 would report the freeze as resolved. This is effectively a gate-masking configuration difference, not a fix.
- **Fix:** make async the production default: remove the flag, or set it to `True` in `__init__`, and route the Welcome, auto-load and chairside paths through the async path. Then delete the `_prefer_async_open = True` line from the harness so QA measures production behaviour.

### P0-2: Session reopen (`Mở phiên` / Ctrl+O) is still synchronous; `open_session_async` has zero production callers
- `grep` finds `open_session_async` called only from `doctor_qa_e2e.py:2064-2068`.
- Production reopen goes `studio_chrome.open_session` → `chairside.trigger_session_action("open")` → `SessionPanel._file_dialog` → `self._run(lambda: self.open(path))` (`session_panel.py:1365`). That is the synchronous `load_session` + `load_session_bundle` (SHA-256 verify) + `install` path: Run #4 `dod7_reopen_session` took **16.0 s**.
- The harness DoD#7 step now times a method that no UI control invokes.
- `_poll_open_session` is also a copy of `SessionPanel.open`'s post-install body (`session_adapter.py:735-760` vs `session_panel.py:1129-1159`), so the two will drift (P3-1).
- **Fix:** have `SessionPanel` (file-dialog open) delegate to `ShellSessionAdapter.open_session_async` when Qt is available. Extract a shared `_finish_open(state, bundle, path)` used by both.

### P1-1: TOCTOU: a sync session open during an in-flight async case load is silently overwritten by the stale load
- `ShellSessionAdapter.install()` and `_before_case_change()` never bump `_load_gen` or call `_cancel_shell_async_jobs()`.
- The sidebar `SessionPanel` "Mở phiên" button has no `_loading` / `is_busy` guard. Only the chairside and topbar routes check `_loading`. `_start_async_real_load` also never calls `refresh()`, so the chairside `body.setEnabled(not _loading)` (`chairside_panel.py:1555`) is not re-evaluated either.
- The QFileDialog runs a nested event loop, so the open can complete while `_load_job` is still pending. The 7.3 s worker time measured above makes that window realistic.
- **Probe B (fails = reproduces bug):** start `open_case_async("real_lower")`, then simulate the sync session install (`_before_case_change()` + restored bundle `real_upper`). When the load completes, `_poll_load_demo` passes its generation check and `_install_real_bundle_on_main_thread` **replaces the restored session's bundle with the fresh `real_lower` case**. The SessionPanel `_stack` / `_bound` / autosave case key stay bound to the restored state, so the undo history and autosave target no longer match the loaded case.
- **Fix:** call `_cancel_shell_async_jobs()` (or bump `_load_gen` / `_pdf_gen`) from `install()` / `_before_case_change()`. Refuse `SessionPanel.open` while `shell.is_busy`. Call `refresh()` after starting async jobs so busy-gated controls disable.

### P1-2: Most of the open stall still runs on the main thread inside one QTimer tick, and the harness cannot see it
- Only `get_real_bundle` / `load_session(+bundle)` moved to the worker.
- Everything else still runs synchronously inside `_poll_load_demo` / `_poll_open_session`: `_before_case_change`, `stageBundleScene`/`load_real_sample_scene` (MRML volume and mesh creation), `load_real_bundle`, `syncSceneLayers`, `refresh()`, `fit_views`, `chairside.prepare_masks()`. Draft-PDF rendering also stays on the main thread in `_poll_export_pdf`.
- ESTIMATED remaining main-thread block for `real_lower`: about **8 s**, i.e. 15.4 s (Run #4 total) − 7.28 s (worker time measured here). This is an inference; it has not been measured live.
- The ticket asked for "chunked main-thread MRML node insertion with a … banner that stays active across event-loop ticks". An indeterminate `QProgressBar` does not animate while the main thread is blocked.
- In the harness, this work runs inside `wait_fn` (`wait_async` → `_poll_*`). It is therefore excluded from `main_thread_sync_block_ms`, and the visible `_busy_progress` suppresses the wall-time alert. A multi-second freeze inside the poll is invisible to the detector.
- **Fix:** split the install into staged QTimer ticks (volume → meshes → masks → fit). Instrument the poll callbacks with a per-tick `perf_counter` and have the harness record the longest single main-thread tick as `main_thread_sync_block_ms`.

### P1-3: No live Slicer 5.8.1 GUI evidence on `real_lower` / `real_upper` for a UI/Slicer WP
- CLAUDE.md requires rejecting a UI/Slicer WP that has only Qt-mock or headless evidence.
- All P0/P1 evidence here comes from fake `qt` namespaces (`_FakeTimer`, `NS(QApplication=…)`) and headless PythonSlicer pytest.
- The following are unverified live: MPR reset on real slice nodes, `QTimer` polling inside the real event loop, `setOverrideCursor` / `restoreOverrideCursor` balance across `Clear(0)`, and the Persona C screenshot.
- No `outputs/doctor_qa/live_run5_*` exists. Required before merge: a live Doctor-QA Run #5 at the fixed HEAD, run **without** the `_prefer_async_open` harness flip.

### P2-1: `check_wp_gate.py --wp S3-UX-7` FAILS (missing DONE file)
- `outputs/agent_mailbox/to_claude/S3-UX-7_DONE.md` is absent in both worktrees. Under CLAUDE.md a gate FAIL is a rejection condition.

### P2-2: The freeze detector's "progress indicator" surface was widened, so a stall followed by a pending label now counts as announced
- `_has_progress_indicator` now also accepts `_busy_progress.visible` (legitimate) and `implant_edit_panel.verdict_label`.
- At the same time the verdict text changed from `"Đang kiểm tra an toàn…"` to `"Đang tính toán kiểm tra an toàn…"`, which matches the existing hint `"Đang tính"`. It is also now shown for `preview_only` with `editor.pending`.
- Result: a synchronous drag (Run #4 `drag_pose` 3.09 s) that leaves the debouncer pending is classified as "announced", even though nothing was painted during the block.
- The threshold constant is unchanged and the ticket did suggest a calculating status, so this is P2 rather than gate weakening. Still, `sync_stall` should be judged on `sync_ms` alone, because a label set after the block does not announce the block.

### P3 items
- **P3-1:** `_poll_open_session` duplicates the body of `SessionPanel.open` (drift risk; see P0-2 fix).
- **P3-2:** Orientation reset runs 3–4 times per load: `_before_case_change`, then `reslice._restore_views(reset_standard=True)` inside it, then `_install_real_bundle_on_main_thread`, then `_finalize_loaded_case`. It is harmless but adds redundant `UpdateMatrices` / Modified events on the main thread.
- **P3-3:** `_on_pose_change` no longer refreshes `prosthetic_panel`, `guide_window_panel` or `chairside` synchronously; they are deferred one event-loop tick via `request_refresh()`. Guide and decision are still cleared synchronously. Prosthetic and chairside badges may be stale for ≤1 tick. Acceptable, but should be documented.
- **P3-4:** `_set_busy_indicator` is boolean, not ref-counted. `install()` turns it off in its own `finally` even when it is nested inside another busy owner (`_poll_open_session`, or a sync session open during a PDF job), so another job's busy bar or cursor can disappear early. Use a busy-owner count.

## 5. Independent probes (auditor-authored, run from `/tmp`, not committed)
```python
# Probe A — production default open_case is synchronous (PASSES => bug confirmed)
shell, bundle, *_ = T._make_async_shell_fixture(monkeypatch, tmp_path); shell.session.demo_bundle = None
monkeypatch.setattr(real_sample, "get_real_bundle", lambda k: (tids.append(threading.get_ident()), bundle)[1])
shell.open_case("real_lower")
assert tids == [threading.get_ident()] and shell._load_job is None
# Probe B — sync session install during async load gets overwritten (FAILS => bug reproduced)
shell.open_case_async("real_lower"); restored = NS(case_key="real_upper")
shell._before_case_change(); shell.session.demo_bundle = restored; release.set(); shell.wait_async(5.0)
assert shell.session.demo_bundle is restored   # AssertionError: demo_bundle is the stale real_lower bundle
```

## 6. 4-archive clean-room check
- **BSR `x/kb/K1_dicom_dossier.md:70-79`:** BlueSkyPlan's "Load DICOM Data" orchestrator loads **asynchronously through a function pointer with `CAdvProgress`** (`BSP!0x14059ddb0` → per-slice driver `BSP!0x140efcb70`), with progress reported per slice. That supports the Run #4 expectation of a progress display that keeps updating while slices load. The current fix (one monolithic main-thread install tick) does not reach that floor (P1-2).
- **BSR `docs/research/R-12_bsr_exhaustion_bspcad_worker.md:1-20`:** BSR offloads heavy work to a separate `BSPWorker.exe` process. This is consistent with moving heavy work off the UI thread, though it says nothing UI-specific.
- **OSS `opensource/SlicerAutomatedDentalTools/GreedyReg/GreedyReg.py:1442-1449`:** resets every slice node with `SetOrientationToDefault()` after an oblique view. This confirms the P1 MPR-reset approach.
- **OSS `opensource/SlicerDentalSegmentator/DentalSegmentatorLib/SegmentationWidget.py:250-526`:** keeps the UI responsive with `slicer.app.processEvents()` pumping during long runs. This matches the existing `_flush_ui_events` pattern; it does not provide a chunked-MRML reference.
- **`parity_audit/ALGORITHM_TRANSFER_MATRIX.csv`:** no algorithm row affected. This WP is UI/async only, and no geometry, tolerance or `[CXM]` constants were changed.

## 7. Required to lift HOLD
1. Make async the production default for every case-open entry point, and route `SessionPanel` open through `open_session_async`. Remove the harness-only `_prefer_async_open = True` (P0-1, P0-2).
2. Cancel or bump in-flight async jobs on `install()` / `_before_case_change()`, and guard `SessionPanel.open` on `shell.is_busy`. Add a regression test equivalent to Probe B (P1-1).
3. Stage the main-thread MRML install across ticks, and make the harness record the longest main-thread tick inside the poll callbacks (P1-2).
4. Produce live Doctor-QA Run #5 evidence on `real_lower` / `real_upper` at the fixed HEAD in Slicer 5.8.1 (P1-3). Add `S3-UX-7_DONE.md` so `check_wp_gate --wp S3-UX-7` passes (P2-1).

---

# R2 — Focused delta re-audit `554ce246...c1abfe7a`

- **Auditor:** Claude Opus 5.5 (High, max5x), the same independent session as R1. I worked read-only; the only change is appending this section.
- **Delta:** 1 commit, `c1abfe7a`, 8 files. It touches `main_shell.py`, `session_adapter.py`, `session_panel.py` (new to the WP), `scripts/doctor_qa_e2e.py`, the 3 headless CLI scripts (new to the WP) and the S3-UX-7 test file.
- **Live evidence:** `outputs/doctor_qa/live_run5_staging_c8c65dfb/`. I confirmed that `c1abfe7a` is an ancestor of `c8c65dfb`. `git diff c1abfe7a c8c65dfb` is empty for `main_shell.py`, `session_adapter.py`, `session_panel.py` and `doctor_qa_e2e.py`. `git grep _prefer_async_open c8c65dfb -- slicer scripts` finds nothing.

## R2 VERDICT: **PASS** — P0 = 0 · P1 = 0 · P2 = 2 · P3 = 3

All R1 blocking findings (P0-1, P0-2, P1-1, P1-2, P1-3) and R1 P2-2, P3-1 and P3-4 are closed. I checked this with code reading, auditor probes, dual-runtime pytest and the live Run #5 telemetry.

**Merge precondition (unchanged from R1 P2-1):** `python scripts/check_wp_gate.py --wp S3-UX-7` still **FAILS** because `outputs/agent_mailbox/to_claude/S3-UX-7_DONE.md` is missing. Under CLAUDE.md the Lead must not merge until the DONE file exists and the gate passes.

## R2.1 R1 finding closure

| R1 finding | R2 status | Evidence |
|---|---|---|
| **P0-1:** sync production case-open | **CLOSED** | `_prefer_async_open` is removed from `main_shell.py` and `doctor_qa_e2e.py`, and a test asserts it is absent. `open_case` / `_on_load_demo` now default to `_can_run_shell_async()`, so the Welcome CTAs, `ImplantVN.autoLoadDefaultCase`, chairside `load_selected_demo` and the picker all go async. Only the headless CLI scripts pass `async_load=False` (`launch_implantvn_chairside.py:600`, `slicer_auto_reg_check.py:121`, `slicer_demo_capture.py:94`). **Probe A re-run (now PASSES):** `shell.open_case("real_lower")` with no keyword arguments creates `_load_job`, `get_real_bundle` runs on a worker thread, and the busy indicator returns to depth 0 afterwards. |
| **P0-2 / P3-1:** sync session reopen, duplicated open body | **CLOSED** | `SessionPanel._file_dialog` → `open_path()` → `open_async` (`ShellSessionAdapter.open_session_async`) when Qt is present. Sync `open()` and the async path both commit through the single `SessionPanel._finish_open(..., preinstalled=…)`, and `_abort_open` is shared, so the copy-pasted body is gone. Harness DoD#7 now drives the production `session_panel.open_path`. |
| **P1-1:** TOCTOU overwrite | **CLOSED** | `_before_case_change(cancel_async=True)` (the default) calls `_cancel_shell_async_jobs(include_open=True)`. `install()` cancels in-flight jobs unless it is the staged session-open itself. `SessionPanel.open()` / `open_path()` / `_file_dialog` refuse while `shell.is_busy`, and `open_path` re-checks after the modal dialog returns. `refresh()` disables the session panel, case picker, workflow combo and `_load_btn` while busy. **Probe B re-run with the real `_before_case_change` (now PASSES):** the restored session survives the stale load, and `_loading`, the busy bar and depth all reset. **Probe B2 (PASSES):** `SessionPanel.open` raises `SessionStateError` while busy, and `open_path` returns `None` with a status message. |
| **P1-2:** monolithic main-thread install, harness blind | **CLOSED** (residual, see R2-P2-A) | `_run_staged_real_load` and `_run_staged_open_install` pump the steps with `QTimer.singleShot(0)`: before-change, volume, one tick per mesh, segmentation node, one tick per segment, closed surface, bind, finalize views. Each tick checks generation, `_closing` and mode before and after it runs, and every tick is measured by `_record_main_thread_tick`. `_run_timed` resets `_last_max_main_thread_tick_ms` and records `max(sync_ms, max_tick_ms)` as `main_thread_sync_block_ms`. |
| **P1-3:** no live evidence | **CLOSED** | Run #5 on Slicer 5.8.1, `real_lower` and `real_upper`: `status: complete`, `dry_run: false`, `slicer_gui_real_samples_full`, `overall_passed: true`, 14/14 non-black screenshots, `ui_freeze_alerts: []`, 0 Qt/VTK/traceback/modal errors, PHI/F06 0/259. Persona C: `pose_drag_invalidated_guide_and_qc_badges: true`, `zero_stale_pass_badges: true`. The vision report finds 0 P0 (verdict `NEEDS_UI_FIX`, 4.0/5). |
| **P2-2:** widened progress surface | **CLOSED** | `verdict_label` is removed from `_has_progress_indicator()`. Live `drag_pose` now reports an honest `progress_indicator_visible: false`, with `main_thread_sync_block_ms` 1375 ms / 725 ms, below the threshold. |
| **P3-4:** non-ref-counted busy indicator | **CLOSED** | `_busy_depth` ref count, with per-owner held flags (`_load_busy_held`, `_pdf_busy_held`, `_open_busy_held`) so each owner releases exactly once, and `force_reset=True` on `Clear(0)` / dispose via `_cancel_shell_async_jobs(include_open=True)`. |
| **P2-1:** WP gate DONE file | **OPEN** | Merge precondition above. |

## R2.2 Checks

| Check | Result |
|---|---|
| `.venv` pytest (`-o addopts=""`), the R1 9-file set plus `slicer/ImplantVN/tests/test_session_adapter.py`, `test_session_state.py`, `test_v2_31_session_roundtrip.py` and `test_v2_15_clinic_import.py` | **192 passed, 13 skipped, 1 failed.** The failure is `test_session_state.py::test_invalid_session_fails_closed[<lambda>2]` (`version=2` does not raise). It **fails identically on base `0b9b483a`** (checked with `git archive` into `/tmp`), so it predates this WP and is not counted. `session_state.py` is untouched by this WP. |
| PythonSlicer 3.9.10 (`-o addopts=""`) on the S3-UX-7, a1121_22 and hotfix_run3 test files | **60 passed, 0 failed** |
| Auditor probes A, B, B2, C (`/tmp`, not committed) | **4/4 behave as described** in R2.1 and R2-P3-A |
| Py3.9 AST on all 8 delta `.py` files | PASS |
| `check_windows_readiness.py --strict` / `check_portability.py` | 371 files, 0 findings / 0 violations |
| `tests/contracts/*` | 0 edits (`0b9b483a...HEAD`) |
| Freeze threshold and Persona assertions | `FREEZE_THRESHOLD_MS = 3000.0`, `_PROGRESS_HINTS` and `FreezeDetector.record` are unchanged. No assertion was removed. The instrumentation is now stricter. |
| CS-2 / PHI / F06 / ReviewGraph | Untouched in the delta. Draft-PDF PHI/F06 rejection still runs on the main thread before any write. |

## R2.3 Remaining findings (non-blocking)

### R2-P2-A: Honest instrumentation shows single main-thread ticks of 3.2–3.9 s on `real_lower` (above 3000 ms), passed only because a progress indicator is visible
- Run #5 `action_timings_ms` for the max single tick:
  - `persona_a.real_lower.open_case`: **3919.97 ms**
  - `persona_b.real_lower.reopen_case`: **3302.45 ms**
  - `persona_a.real_lower.dod7_reopen_session`: **3210.32 ms**
  - `real_upper.open_case`: 1503 ms
- None of these alert because `progress_indicator_visible: true` (the busy bar, status text and WaitCursor are all shown), which is the unchanged `FreezeDetector` rule. Run #4's 15.4 s / 22.5 s *unannounced* freezes are therefore cut about 4–6×, and the remaining stall is announced.
- An indeterminate bar still cannot animate during a 3.9 s tick, and macOS may show its busy cursor.
- The Run #5 vision report's rubric line "block main thread only 2–136 ms" does **not** match telemetry for the open/reopen actions. The 5/5 Responsiveness score rests on the progress-visible exemption.
- **Recommendation (follow-up):** profile the heaviest tick. Likely candidates are `array_and_affine_lps_to_volume_node` on 450×550×550 and `CreateClosedSurfaceRepresentation` on all segments at once. Split closed-surface creation per segment, or prepare the uint8 labelmaps and VTK image arrays on the worker. Target max tick < 3000 ms for `real_lower`.

### R2-P2-B (carried R1 P2-1): `check_wp_gate.py --wp S3-UX-7` FAIL, DONE file missing
- This is the merge precondition.

### R2-P3-A: A staging abort on a mode switch leaves the partial new scene in MRML
- `_pump_next` aborts when the generation or mode changes, or `_closing` is set, but only the *exception* path calls `partial.remove_all()`.
- **Probe C:** after the volume tick, switching `layers.mode` to `patient_consultation` aborts the load with `_loading=False` and `_busy_depth=0`. However, the partial refs (volume node) are **not removed**. The old case scene was already removed in `_step_clear_and_volume`, while `session.demo_bundle` / `demo_scene` still point at the old case.
- Reachability is narrow. `_mode_combo` (Audit tab) is not disabled while busy, and entering patient mode needs an approved prior case. `Clear(0)` is unaffected because the scene is wiped anyway.
- **Fix:** call `partial.remove_all()` on every abort branch and disable `_mode_combo` while `is_busy`.

### R2-P3-B: Staged scene steps re-implement `load_real_sample_scene` and `segmentation_node_from_masks_lps`
- `main_shell._build_staged_scene_steps` duplicates the canonical builders (drift risk).
- There is one behavioural divergence already. If a bundle has masks but none are in `REAL_SEGMENT_SPECS`, the canonical builder creates an empty segmentation node and `groups["segmentation"]`, while the staged builder creates neither.
- **Fix:** expose staged step generators from `real_sample_scene` / `mrml_bridge`, and have `load_real_sample_scene` run them all in one go.

### R2-P3-C: Scope expansion outside the original 10 owned files
- `session_panel.py`, `launch_implantvn_chairside.py`, `slicer_auto_reg_check.py` and `slicer_demo_capture.py` were changed. The changes are minimal and are needed to close P0-2 and to keep the headless CLIs deterministic (`async_load=False`). The Lead should acknowledge the expanded file scope at merge.

### Tracked Run #5 visual P1s (outside this delta; to S3-UX-9, not counted)
1. Maxillary oblique follow-implant MPR (Green RI / Yellow AI) is upside-down on `real_upper` (shots 11–12). This is an oblique up-vector problem, not the case-switch reset fixed here. The case-switch reset is visually confirmed upright on shots 13–14.
2. A zombie empty `DrillProtocolPanel` is stacked above the active one (shot 12).
3. The Primary Stability QC badge is clipped (shot 05), and the Step 5 GV `profile` readout sits below the left-panel scroll fold (shot 04). `setMinimumHeight(88)` is present in code, but the panel scroll position hides it.
