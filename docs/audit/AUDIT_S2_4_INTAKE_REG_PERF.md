# AUDIT S2-4 — Clinic `.obj`/Mask Intake + Async Auto-Registration + Hide 2nd IOS & 2D MPR Contour

- **Audited SHA (R2):** `078a480f` (branch `team/S2-4-INTAKE-REG-PERF`; R2 delta `d7ef1ca6..078a480f`, 1 commit, 14 files, +485/−124)
- **Previous audited SHA (R1):** `d7ef1ca6`
- **Base `main` SHA:** `20764374`
- **Auditor:** Claude Opus 5.5 High · gpro2 (independent, cross-vendor, read-only)
- **Date:** 2026-12-19

## VERDICT (R2): PASS

**P0: 0 | P1: 0 | P2: 0 | P3: 4**

---

## R2 delta re-audit (`d7ef1ca6..078a480f`)

### Closure of R1 findings

| R1 ID | Status | Evidence |
|---|---|---|
| **P1-1** async breaks the sync harnesses | ✅ **CLOSED** | Public `RegistrationPanel.wait_auto(timeout_s=180.0) -> Optional[AutoRegProposal]` at `reg_panel.py:655-669`. Each loop iteration: pump `slicer.app.processEvents()` (only if `slicer` is already in `sys.modules`), call `_poll_auto_propose()`, `time.sleep(0.02)` (which releases the GIL), and enforce a monotonic deadline. On timeout it returns `None` and the job keeps running, so caller asserts fail loudly. It is not called anywhere inside `ImplantVNLib` (harness-only). All 11 callers are updated with the same guarded pattern `if getattr(reg,"auto_busy",False) and hasattr(reg,"wait_auto"): reg.wait_auto()`, both before the `last_proposal` check and after `_auto_btn.click()`: `slicer/ImplantVN/tests/test_v2_14_guide_ui_options.py:39-44`, `doctor_qa_e2e.py:1467-1474,1509-1516`, `slicer_auto_reg_check.py:122-124`, `slicer_chairside_check.py:76-77`, `slicer_e2e_real_chain.py:125-130`, `slicer_insertion_and_drill_check.py:121-126`, `slicer_l5_widgets_check.py:39-44`, `slicer_reg_drag_check.py:108-109`, `slicer_reg_fit_bite_check.py:218-219`, `slicer_report_drill_pdf_check.py:176-181`, `slicer_window_check.py:194-195`. The `hasattr` guard keeps the scripts working against branches that do not have `wait_auto` yet. |
| **P2-1** fabricated 0.0/False geometry | ✅ **CLOSED** | New `_inspect_measured_dicom_qc` (`clinic_case_import.py:165-201`). It reads headers with pydicom (`stop_before_pixels`), filtered to the loaded `series_uid`, and runs `dicom_io.inspect_dicom_geometry_and_calibration`. The result is accepted only when `n_slices` matches the volume **and** `np.allclose(qc.affine, affine)` holds; otherwise it returns `None`. The fallback path (`:210-300`) now reports `max_shear_cos`, `max_lateral_drift_mm`, `spacing_rel_jitter`, `was_reordered`, `was_reversed` and an absent `gantry_tilt_deg` as **`None`**. Nothing is fabricated. Probe on the phantom: the measured `was_reordered` is `True`, a real measurement the old code hardcoded to `False`. Shear/drift/jitter came back `0.0` from a genuine measurement on an ideal phantom. Both the measured and fallback summaries pass `_audit_input_tree`. |
| **P2-2** missing DONE/gate file | ⚪ **WAIVED** | The Lead waived this for Stage 2 WPs: evidence is recorded post-merge through dual-runtime `record_evidence.py`, `HANDOFF_CHECKPOINT.md` and `.bundle`. It is not counted. |
| **P3-1** deprecated `SetSliceIntersectionVisibility` | ✅ **CLOSED** | `reg_panel.py:718-721` calls `SetVisibility2D` first and keeps the deprecated call only as a fallback. Covered by `test_r2_p3_1_…`. |
| **P3-3** foreign `seg_meta` stored verbatim | ✅ **CLOSED** | `seg_meta` is rebuilt from an explicit allowlist (`clinic_case_import.py:~990-1031`). Identity comes from `bundle.source_hashes`. `source` is fixed to `SEG_SOURCE_VI`, the `sinus` text is a constant, and `review_status` is fixed to `"draft_ai"`. `device_used` is enum-checked, `cuda_oom_fallback` must be a bool, and `runtime_seconds`/`input_resampled_mm` must be finite and ≥0 or they become `None`. `model_version` must match `^[A-Za-z0-9._@:+-]{1,128}$` and `input_sha256` must match a clean regex. Probe result: injected `patient_name`, `approved_by`, free-text `source`, `device_used="rm -rf"`, `runtime_seconds=-5` and `cuda_oom_fallback="yes"` are all stripped or normalised, both in memory and in the persisted `seg_meta.json`. The key set equals the 15-key allowlist exactly. A dirty `model_version` is rejected without echoing it. |
| **P3-4a** stale "Đang ghép…" status after a context drop | ✅ **CLOSED** | `_clear_stale_auto_status` (`reg_panel.py:1223-1230`) is called on both drop paths in `_poll_auto_propose`. Probe: after a workflow swap mid-run, `wait_auto` returns `None`, `auto_busy=False`, and the status no longer starts with "Đang ghép tự động". |
| **P3-5** summary builder not wrapped | ✅ **CLOSED** | `import_clinic_case` wraps the builder in `try/except Exception -> dicom_qc = None` (`clinic_case_import.py:370-373`). Covered by `test_r2_p3_5_…`. Probe: when `inspect_dicom_geometry_and_calibration` raises `DicomError`, the import still succeeds and the summary falls back to `None` fields. |
| P3-2 reason-code remap | ⏳ open (P3) | Unchanged (`clinic_case_import.py:36-39`). |
| P3-4b/c/d cancel keeps CPU busy, re-run queues behind it, exit join, cancel drops the shown pose | ⏳ open (P3) | Unchanged. Not in R2 scope. |
| P3-6 1.36–1.45 s event-loop gaps | ⏳ open (P3) | Unchanged (informational). |

### New R2 observations
- **P3-7 (new, minor):** `_inspect_measured_dicom_qc` (`clinic_case_import.py:179-188`) does a second header pass, running `rglob("*")` plus `pydicom.dcmread` over every file. It skips headerless files (`force=False`) that `load_series` does accept. For headerless or large series this costs extra I/O and can fall back to `None` metrics. That is safe (fail-closed to UNKNOWN), but the measurement could reuse `load_series`' scan instead.
- **No regressions found in the delta.** The changes are confined to the P1/P2/P3 closures. `wait_auto` is not used by in-app code paths.

### File-disjoint / collision check (R2)
- **Delta files:**
  - `reg_panel.py`, `clinic_case_import.py`, `tests/test_s2_4_intake_reg_perf_ui.py`
  - `slicer/ImplantVN/tests/test_v2_14_guide_ui_options.py`
  - 10 harness scripts: `doctor_qa_e2e`, `slicer_auto_reg_check`, `slicer_chairside_check`, `slicer_e2e_real_chain`, `slicer_insertion_and_drill_check`, `slicer_l5_widgets_check`, `slicer_reg_drag_check`, `slicer_reg_fit_bite_check`, `slicer_report_drill_pdf_check`, `slicer_window_check`
- **Zero edits** to `ivn/*`, `tests/contracts/*`, `ui/main_shell.py` and `ui/chairside_panel.py`.
- **Intersection with the sibling branches is ∅** (checked with `git diff --name-only 20764374...<branch>`):
  - `team/S2-1-MULTI-ALLONX-UI` @ `ec3d9dd1`: 7 files (multi_implant, implant_edit, tests)
  - `team/S2-3-DASHBOARD-SESSION-UI` @ `e382fabd`: 10 files, including `scripts/launch_implantvn_chairside.py`, `session_adapter.py`, `main_shell.py`, `chairside_panel.py` and `case_qc_dashboard.py`. None of them is touched by S2-4.
  - `team/S2-2-GUIDE-EXPORT-UI` and `team/S2-5-MESH-SELFINT-DD`: no changes yet (both at `20764374`).
- Python 3.9 `compile()` is clean on all 14 changed `.py` files (`/usr/bin/python3` 3.9.6).

### R2 runtime verification
1. **Targeted pytest.** Command: `.venv/bin/pytest -o addopts="" -q -rs` with `PYTHONPATH=$PWD:$PWD/slicer/ImplantVN`, the `IMPLANTVN_DEMO_BUNDLE_DIR` demo bundles and the UTF-8 env. Files: `tests/test_s2_4_intake_reg_perf_ui.py`, `slicer/ImplantVN/tests/test_v2_14_guide_ui_options.py`, `tests/test_v2_40_panel_regressions.py`, `tests/test_v2_50_opus_p1_clinical_gates.py`, `tests/test_v2_68_slicer_panel_p2_cleanup.py`. Result: **247 passed in 122.7 s**, 0 failed, 0 skipped. This includes 6 new R2 tests (`test_r2_p1_1…`, `p2_1…`, `p3_5…`, `p3_1…`, `p3_3…`, `p3_4a…`).
2. **Auditor R2 probes** (`scratch/test_s24_r2_probes.py`, outside the repo): **8 passed in 2.4 s**.
   - Allowlist strips injected PHI/approval keys (memory and disk).
   - Dirty `model_version` ×3 rejected without echo.
   - Measured summary is dashboard-safe, metrics are floats/bools, and it contains no tmp path.
   - Failure inside `inspect_dicom_geometry_and_calibration` falls back to `None` fields and still passes `_audit_input_tree`.
   - `wait_auto`: returns immediately when idle; honours a 0.3 s timeout while keeping the job alive; returns the proposal once the worker is released; registration never `approved`.
   - Workflow swap mid-run: dropped, status cleared.
3. **Real Slicer 5.8.1 re-run not repeated for R2.** The R1 real-case probe already showed, on both `real_lower` and `real_upper`, that the async path gives `ESTIMATED`/`draft_ai`, hides the secondary mesh, turns on the contour, runs the worker off the main thread and drops results correctly on cancel/clear_scene. The R2 delta only adds `wait_auto` (it mirrors the existing `slicer_e2e_real_chain._wait_until` pump-and-sleep pattern that R1 exercised) and changes the call to `SetVisibility2D` (already set to 1 in R1). The Lead's post-merge dual-runtime `record_evidence.py` run on both cases remains the official REAL_CASES record.

### R2 pass/fail reasoning
0 P0, 0 P1 (P1-1 closed and verified). The R1 P2-1 is closed and P2-2 is waived by the Lead, so P2 = 0. Four P3s remain: P3-2, P3-4(b–d), P3-6 and the new P3-7. All are non-blocking. Under the rule "PASS if 0 P0 and 0 P1", the verdict is **PASS**.

---

## R1 audit record (`d7ef1ca6`) — historical

**R1 VERDICT: FAIL. P0: 0 | P1: 1 | P2: 2 | P3: 6**

The feature itself is mostly correct: the async worker sees no MRML, stale results are dropped, registration is never auto-approved, the secondary IOS is hidden and the MPR contour shows. I confirmed this on both real cases in Slicer 5.8.1. The WP still fails on one P1 regression. Making `_auto_propose` asynchronous silently breaks the synchronous contract that the existing PythonSlicer harnesses for `real_lower`/`real_upper` depend on, and the WP gives them no replacement (no wait hook, no harness update). Opus §D requires "one pass, zero regressions".

---

## Findings

### P1-1 — Async `_auto_propose` breaks every PythonSlicer real-case harness that expects a synchronous result
- **Where:** `slicer/ImplantVN/ImplantVNLib/ui/reg_panel.py:1235-1294`, which now returns right after `executor.submit`. The demo auto-propose on case open is at `reg_panel.py:594-598`. While busy, `_auto_btn` is disabled (`reg_panel.py:615-625`), so a harness that calls `_auto_btn.click()` does nothing.
- **Broken callers (unchanged at `d7ef1ca6`):**
  - `scripts/slicer_e2e_real_chain.py:125-127`
  - `scripts/doctor_qa_e2e.py:1467-1476, 1504-1513`
  - `scripts/slicer_l5_widgets_check.py:39-43`
  - `scripts/slicer_auto_reg_check.py:121-127`
  - `scripts/slicer_window_check.py:194`
  - `scripts/slicer_chairside_check.py:78`
  - `scripts/slicer_report_drill_pdf_check.py:176-178`
  - `scripts/slicer_insertion_and_drill_check.py:121-123`
  - `scripts/slicer_reg_drag_check.py:110`
  - `scripts/slicer_reg_fit_bite_check.py:220`
  - `slicer/ImplantVN/tests/test_v2_14_guide_ui_options.py:38-41`

  Each one reads `reg.last_proposal` right after `open_case` or `_auto_btn.click()`, then asserts `status == "ESTIMATED"` or dereferences `.status`.
- **Evidence:** I ran a real Slicer 5.8.1 probe on both cases (log below). Right after Step 4 opens: `last_proposal is None`, `auto_busy=True`, `auto_btn_enabled=False`, and `legacy_assert_would_pass=false` on **both** `real_lower` and `real_upper`. The proposal only lands after 48.0 s (lower) and 42.2 s (upper).
- **Why P1:** these scripts are the REAL_CASES gate (AGENTS.md §4, Opus §D "PythonSlicer on both real_lower and real_upper"). After this merge, S2-1/S2-2/S2-3 cannot be verified on real cases with the existing tooling.
- **Fix (pick one, coordinated with the Lead since `scripts/` is outside this WP's file list):**
  - (a) Expose a public `wait_auto(timeout) -> Optional[AutoRegProposal]` that pumps `slicer.app.processEvents()` plus `time.sleep` (the same pattern as `slicer_e2e_real_chain._wait_until`). Then land a follow-up harness WP that calls it.
  - (b) Keep a synchronous path for headless/script callers (e.g. `_auto_propose(sync=True)`), with the async path used only for the button.

### P2-1 — `dicom_qc_summary` fills unmeasured geometry fields with "perfect" values
- **Where:** `slicer/ImplantVN/ImplantVNLib/logic/clinic_case_import.py:254-258`. These lines set `max_shear_cos=0.0`, `max_lateral_drift_mm=0.0`, `spacing_rel_jitter=0.0`, `slice_order=tuple(range(n))` and `was_reordered=False` without measuring any of them.
- **Problem:** the repo already has a real measurement function, `ivn.geom.dicom_io.inspect_dicom_geometry_and_calibration` (`dicom_io.py:1822`, which computes jitter, drift and shear at `:2021-2092`). `load_series` also measures `lat_max`/`gaps` (`dicom_io.py:864-870`). The summary instead publishes zeros that look like measurements. It goes to the S2-3 QC dashboard, which runs `_audit_input_tree` over it, so a clinician would read shear 0, drift 0 and "not reordered" as facts. This goes against hard rule 5: "never return 0 or 'safe' when not computed".
- **Mitigation already in place:** `load_series` fails closed on jitter/shear beyond tolerance, so this is not a safety-gate bypass. That is why it is P2, not P1.
- **Fix:** carry the measured values over from `load_series` provenance, or mark these fields `None`/UNKNOWN.

### P2-2 — Required WP-gate and real-case evidence from the implementer is missing
- No `S2-4_DONE.md` exists, either in `outputs/agent_mailbox/to_claude/` of this worktree or in the implementer worktree `implantvn-team-wt/S2-4-INTAKE-REG-PERF`. That means there is no `REAL_CASES:`, `BSR_READ:`/`OSS_READ:`/`TRACKER_IDS:` and no proof that `check_wp_gate.py --wp S2-4` passed.
- The test `test_real_cases_async_autoreg_hide_secondary_mesh_and_mpr_contour` (`tests/test_s2_4_intake_reg_perf_ui.py:918-966`) runs real bundle data, but against a **fake** MRML panel (`_make_fake_panel`, `:292-407`) in `.venv`, not in PythonSlicer. AGENTS.md §4 explicitly rejects Qt/MRML mocks as REAL_CASES evidence.
- The headline "2.5 ms stall" was measured on that fake panel only (see P3-6).

### P3-1 — `SetSliceIntersectionVisibility` is deprecated in Slicer 5.8
- **Where:** `reg_panel.py:701-702`.
- **Evidence:** the real Slicer log prints `vtkMRMLModelDisplayNode: SetSliceIntersectionVisibility method is deprecated, please use SetVisibility2D instead` on every `_display_pose` call (the warning repeats).
- **Fix:** follow the repo convention and call `SetVisibility2D(True)`, as `implant_edit.py:2055`, `canal_step.py:215` and `mesh_io_step.py:881` already do. `SetSliceIntersectionThickness` is fine as is.

### P3-2 — Reason codes are remapped to non-canonical strings to get past the dashboard filter
- **Where:** `clinic_case_import.py:36-39, 278-281`.
- `MISSING_OR_NON_HU_RESCALE_TYPE` becomes `CBCT_UNCALIBRATED_DEFAULT`, and `CT_HU_TAG_CONFIRMED` becomes `CT_TAG_CONFIRMED`. Neither new code is in `bone_quality.ALLOWED_CALIBRATION_REASON_CODES`, so the published summary can no longer be re-validated by `dicom_geometry_qc_summary` / `validate_dicom_geometry_qc`, and provenance meaning drifts.
- The F06 semantics stay conservative: the dashboard counts `CBCT_UNCALIBRATED_DEFAULT` as uncalibrated evidence (`case_qc_dashboard.py:1335`).
- **Fix:** either add both codes to the shared allowed list, or add the canonical codes to the dashboard's trusted strings.

### P3-3 — `attach_precomputed_segmentation` stores foreign `seg_meta` keys/values verbatim
- **Where:** `clinic_case_import.py:839-939`.
- There is no allowlist of keys, so free-text values such as `source` (shown in the UI at `real_sample.py:415`), `approved_by`, or even a name field would be persisted into `seg_meta.json` and `bundle.seg_meta`.
- `review_status` is still forced to `draft_ai` and all identity hashes are checked, so approval cannot be forged. The behaviour is inherited from `load_segmentation`, but importing from another workstation makes the attack surface larger.
- **Fix:** rebuild `meta` from an explicit allowlist of keys.

### P3-4 — Async lifecycle rough edges
- (a) When the context changes, `_poll_auto_propose` drops the job silently (`reg_panel.py:1212-1214`). The status line keeps saying "Đang ghép tự động… ở nền" forever.
- (b) `cancel_auto` only bumps the generation counter. The worker keeps burning CPU, and because the executor has a single worker, a re-run queues behind the stale job. In the probe flow, a cancel followed by a re-run took up to about 2×.
- (c) `shutdown(wait=False)` does not stop `concurrent.futures`' atexit join, so closing Slicer mid-run can block for up to about 45 s.
- (d) Cancelling also removes the previously displayed ESTIMATED pose. This is inherited from the pre-S2-4 "drop pose at start" behaviour.

### P3-5 — The summary builder runs outside a try block during import
- **Where:** `clinic_case_import.py:311`.
- Any unexpected `TypeError`/`DicomError` raised in `_build_clinic_dicom_qc_summary` escapes `import_clinic_case` as something other than `ClinicImportError`, and it aborts an import that would otherwise succeed.
- **Fix:** wrap the call and fall back to `None`. The summary is informational only.

### P3-6 — The UI responsiveness claim is overstated
- In real Slicer, submitting the job does not block. But while the job ran, the longest gap between event-loop turns I measured was **1.36 s (lower) and 1.45 s (upper)**, caused by GIL contention plus the apply/refit step. The claimed "2.5 ms stall" comes from the fake panel only.
- **Fix:** report the measured number. Optionally yield the GIL in the worker or chunk the work.

---

## Checklist results

| # | Check | Result |
|---|---|---|
| 1 | `git rev-parse --short HEAD` == `d7ef1ca6` | ✅ |
| 1 | Diff `20764374..HEAD` touches only `clinic_case_import.py`, `reg_step.py`, `reg_panel.py`, `tests/test_s2_4_intake_reg_perf_ui.py` (4 files, +1477/−36) | ✅ |
| 1 | Zero edits to `ivn/*`, `tests/contracts/*`, `ui/main_shell.py`, `ui/chairside_panel.py` | ✅ |
| 1 | Python 3.9 compile clean (`/usr/bin/python3` 3.9.6 `compile()` on all 4 files) | ✅ |
| 2 | `CLINIC_IOS_SUFFIXES == (".stl", ".ply", ".obj")` (`clinic_case_import.py:35`) | ✅ |
| 2 | `.obj` goes through `mesh_io.load_mesh(strict=True)`, which supports `.obj` and triangulates polygons (`ivn/mesh_io.py:346,916`). It then passes the **same** `_read_ios` checks (units, `check_mesh`, orientation, non-manifold/pinch, signed volume) as `.stl`/`.ply`, with no relaxation (`clinic_case_import.py:139-159`) | ✅ (by construction: one code path) |
| 2 | Zero host paths in errors: `MeshIOError` messages that contain the path are swallowed with `from None` and replaced by fixed text | ✅ |
| 2 | `dicom_qc_summary` is plain, PHI-free and passes `_audit_input_tree` (tested at `tests/…:423`) | ✅ (but see P2-1, P3-2, P3-5) |
| 3 | `attach_precomputed_segmentation` accepts only `seg.npz` + `seg_meta.json`. It checks `review_status` with `type is str and == "draft_ai"` (`:894`), `mask_sha256` over the raw bytes, `_validate_segmentation` (case_key, case_id, `volume_sha256`, `meta_sha256`, `draft_ai`, required non-empty bool masks of exact shape), and rejects unknown npz keys and `allow_pickle=False` payloads. Symlinks are refused across the whole ancestor chain. NRRD/NIfTI paths are rejected because they are not directories. All errors are fixed text. The input bundle is not mutated (`replace`) | ✅ (P3-3) |
| 3 | `anatomy_*` stays `draft_ai`; Steps 2–9 still need approval (`tests/…:574-581`) | ✅ |
| 4 | Context `(bundle, model, mesh_index, workflow_mode, generation)` and `eval_ios`/`eval_cbct` snapshots (`np.array(copy=True)`) are captured on the UI thread (`reg_panel.py:1268-1278`). The worker gets only `step.propose_auto_registration(bundle, int, preset, ndarray…)` | ✅ (real Slicer: worker thread ≠ main, 0 MRML args) |
| 4 | `cancel_auto() -> None` and `auto_busy: bool` exist (`:643`, `:604`). The 80 ms `QTimer` poll re-checks the context, generation, dispose, scene and approved state (`:1161-1178`). `clear_scene`, `_drop_pose` and `dispose` all invalidate the job. `dispose` calls `shutdown(wait=False)`. `registration` is never approved | ✅ |
| 4 | Secondary IOS is hidden with `SetVisibility(False)`, unless it carries its own parent transform (`:654-689`). The registered model gets the MPR contour at thickness 2 (`:691-704`) | ✅ (real Slicer, both cases; P3-1) |
| — | `reg_step.propose_auto_registration` index guard (bool / out of range rejected, `reg_step.py:1320-1325`) | ✅ |

## Adversarial verification log

1. **Pytest.** Command: `.venv/bin/pytest -o addopts="" -q` with `PYTHONPATH=$PWD:$PWD/slicer/ImplantVN`, `IMPLANTVN_DEMO_BUNDLE_DIR=…/implantvn/outputs/demo_bundles` and the UTF-8 env. Files: `tests/test_s2_4_intake_reg_perf_ui.py`, `test_v2_40_panel_regressions.py`, `test_v2_50_opus_p1_clinical_gates.py`, `test_v2_68_slicer_panel_p2_cleanup.py`. Result: **236 passed in 84.7 s** (Python 3.14.6, with `import ivn`/`ImplantVNLib` resolving to the AUDIT-S2-4 worktree).
2. **Implementer's tamper tests (inspected and run in step 1).** Wrong `volume_sha256`/`meta_sha256`/`case_key`, wrong shape, uint8 dtype, forged `approved`, missing npz/meta, symlinked dir/npz/meta, NRRD, tampered npz hash, injected mask key. All are rejected with no `SECRET_PATIENT_SEG_FOLDER` or tmp path in the message, and nothing is written to `out_dir`.
3. **Real Slicer 5.8.1 probe.** Command: `Slicer --no-main-window --disable-settings --additional-module-paths <wt>/slicer/ImplantVN`, script `scratch/s24_slicer_probe.py`. The module loaded from the audit worktree. Exit code 0.
   - **real_lower:** legacy synchronous assert fails (P1-1). Async completes in 48.0 s with `ESTIMATED`/`draft_ai`. Model has a transform. Mesh visibility `[True, False]`. `Visibility2D=1`, thickness 2. Registration state `draft_ai`. Worker ran off the main thread with 0 MRML arguments. **Cancel race:** not busy afterwards, `last_proposal=None`, `preview_pose=None`, stale result dropped, still `draft_ai`. **clear_scene race:** stale result dropped, `model=None`.
   - **real_upper:** same outcome. 42.2 s, `ESTIMATED`, visibility `[False, True]` (the correct jaw selected), contour on, worker off-main, cancel and clear_scene races both dropped correctly.
   - **Side observation, not attributed to S2-4:** after `clear_scene` in demo mode, `registration` showed `edited_by_clinician`. This comes from the shell CAD-history listener, and that path was not changed by this diff.
4. **Extra auditor probes not run.** `scratch/test_s24_audit_probes.py` covers a symlinked ancestor, forged status variants, cross-bundle masks, bad `seg_dir` types, `.obj`/`.stl`/`.ply` parity, cancel→rerun ordering and poll-after-dispose. It was written but stopped by the server restart before producing results, so none of those outcomes are claimed here. The equivalent paths were checked by code reading (items 2–4 in the checklist) and by the implementer tests in step 1.

## Verification level
Synthetic pytest plus real Slicer 5.8.1 runs on `real_lower` and `real_upper` (macOS, auditor-run). Not run on the Windows workstation. Not clinically accepted.

## Pass/fail reasoning
0 P0. 1 P1 (P1-1): a confirmed regression in the mandatory REAL_CASES harness that was not handled in this pass. Under the rule "VERDICT PASS only if 0 P0 and 0 P1", the verdict is **FAIL**. Once P1-1 is fixed with a coordinated wait hook or sync path plus a harness update, and P2-2's DONE/gate evidence is supplied, S2-4 should be close to merge-ready. P2-1 should be fixed before S2-3 starts reading `dicom_qc_summary`.
