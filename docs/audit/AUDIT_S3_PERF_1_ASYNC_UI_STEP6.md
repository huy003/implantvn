# AUDIT — S3-PERF-1: Step 6 Async Prosthetic UI + Pure Crown Ti-Base Computation

- **Auditor:** Claude Opus 5.5 High (`max5x`). Independent Step 5 cross-ecosystem audit, run in a separate session from the author.
- **Audited SHA:** `c3cf88f3` (`team/S3-PERF-1-ASYNC-UI-STEP6`), base `main @ 0f42418e`. `git rev-parse HEAD` = `c3cf88f3b2bb71a2b3f83b5e0fd3ea723675bccf` ✔
- **Rulings audited against:** Opus Step 2 `s3_perf_freeze_opus_review.md`, S3-PERF-1 items **R1-1 … R1-6**, plus the cross-cutting gates. The original ruling text is the reference. Where the dispatcher checklist labels differ (its "R1-2 `_ValidatedMesh`" is ruling **R1-5**), this report uses the ruling numbering.
- **Mode:** read-only on `ivn/`, `slicer/`, `scripts/`, `tests/`. The only file written is this report.

## VERDICT (R2 @ `26f650a2`): **PASS** — P0 = 0 · P1 = 0 · P2 = 1 open (+1 Lead-waived) · P3 = 5 open (+1 Lead-waived)

> R1 verdict @ `c3cf88f3` was **FAIL** (P0 = 0 · P1 = 1 · P2 = 2 · P3 = 7). See §6 at the end of this report for the R2 delta re-audit.

The core engineering is sound and numerically exact:
- The pure `compute_crown_tibase` is in place.
- The `_ValidatedMesh` dedup is correctly narrowed.
- The generation, job-key and presenter-identity guards work.
- No Qt or MRML access happens in the worker.
- `ReviewGraph` is untouched.
- The independent probe shows old-vs-new output is **bit-identical** in both the NumPy and VTK tiers.

The single P1 is an explicit R1-6 non-conformance: the Doctor-QA E2E harness (DoD#7) was not wired to the new async path. It now silently records `UNKNOWN` for QC #5 and QC #1 on the real cases, and its freeze metrics pass vacuously. The fix is small (a few lines in `scripts/doctor_qa_e2e.py` plus one test assertion). After that fix, and with the P2 evidence item handled per Lead policy, this WP should pass.

---

## 1. Scope & hygiene

| Check | Result |
|---|---|
| `git diff --stat 0f42418e..HEAD` | 7 files, +1833/−168: `ivn/crown.py`, `ivn/crown_eval.py`, `prosthetic_step.py`, `prosthetic_panel.py`, `scripts/slicer_e2e_real_chain.py`, `scripts/slicer_prosthetic_print_check.py`, `tests/test_s3_perf_1_step6_async.py`. All are inside the R1 file allocation. |
| `tests/contracts/*` | **0 edits** ✔ |
| Python 3.9 syntax | `ast.parse(feature_version=(3,9))` OK ×7. **Real `compile()` under PythonSlicer 3.9.10** OK ×7. `ivn.crown`, `ivn.crown_eval`, `prosthetic_step` and `prosthetic_panel` import cleanly under PythonSlicer 3.9.10. ✔ |
| Bare `except:` / `except Exception: pass` in changed files | **0** (AST scan). The new broad `except Exception` handlers (`prosthetic_panel.py:229,245,…`) all either map to fail-closed `QC_UNAVAILABLE` or log at debug level. The two earlier `except Exception: pass` blocks were converted to `_LOGGER.debug`. ✔ |
| `scripts/check_portability.py` | `OK: 0 portability violations` ✔ |
| `scripts/check_windows_readiness.py --strict` | `343 files, 0 findings (strict)`, rc=0 ✔ |
| `scripts/check_wp_gate.py --wp S3-PERF-1` | **FAIL**: missing `outputs/agent_mailbox/to_claude/S3-PERF-1_DONE.md` only. This is the same gate state as S2-6/S2-1, where the Lead waived it (see P3-6). |
| Thresholds, tolerances, presets, `ReviewGraph` paths | No change ✔ |

## 2. Ruling conformance

### R1-1 — pure `compute_crown_tibase`: **CONFORMS**
- `prosthetic_step.py:272-351` is a module-level function. It takes explicit `axis_lps`, `axis_origin_lps`, `tibase_preset_path` and the other inputs, never touches `self`, and returns `(CrownTiBaseResult, messages)`.
- The presenter method (`:491-523`) is now a thin wrapper. It commits `state.crown_tibase` and `state.messages` only on success.
- The worker entry `_compute_tibase_job` (`prosthetic_panel.py:199-232`) calls only the pure function, and the worker job excludes `presenter`, `live_rg`, `job_key` and `gen` (`:1525-1529`).
- The publish step commits presenter state only when `self.presenter is job["presenter"]` and the generation and key still match (`:1422-1437`).
- **Independent bit-identity probe** (auditor script, outside the repo; old tree = `git archive 0f42418e`):
  - Compared `presenter.build_crown_tibase` old vs new on the plain case and the screw-channel case: vertices, faces, volume, backend, iso method, warnings and message head are **IDENTICAL**.
  - The bad-gap and bad-backend error types and Vietnamese messages are **IDENTICAL**.
  - Run in two tiers, with the same result: `.venv` (NumPy/marching_tets) and **PythonSlicer 3.9.10 with VTK** (`sdf/flying_edges`, about 58k faces).
- **Safety gates `:660` and `:587` preserved.** `solve_draft_crown` and `morphology_mesh` are not in the diff. The test spy confirms 12 `self_intersections` calls, including `:587` and `:660`, in `tests/test_s3_perf_1_step6_async.py:766-773`.

### R1-2 — prep (main thread) → compute (pure) → publish (main thread): **CONFORMS**
- `_prep_tibase` (`prosthetic_panel.py:1268-1418`) runs on the main thread and does all of the following:
  - `refresh()`, `_selected`, markups axis extraction, `extract_mesh_from_model_node` and `mesh_from_model_node`, and `current_real_pose`
  - **`_registered_ios_gingival_mesh()` moved into prep** (`:1372-1384`)
  - all spin, check and combo reads
  - the `live_rg` capture
- Every array is copied with `np.array(..., copy=True)`. The pose is frozen into `_PoseSnapshot` (`:97-115`). That snapshot exposes `platform_lps`, `axis_lps`, `diameter_mm` and `length_mm`, which covers every attribute that `draft_tibase_inputs` (`prosthetic_step.py:135-155`), `solve_draft_crown` (`:681-682`) and `evaluate_draft_crown_implant_ratio_qc` (`crown_implant_ratio_step.py:1106-1115`) read.
- Collision follows the same pattern: `_prep_collision` (`:721-751`), then `_compute_collision_job` (`:249-266`), then `_publish_collision` (`:753-829`).
- The sync `_on_tibase` / `_on_collision` (`:1492`, `:831`) are kept as `publish(prep(), compute())` on the main thread.
- The worker passes `review_graph=None` to both QC evaluators. Diagnostics are then rebuilt on the main thread with the captured `live_rg` (`:1438-1449`, `:766-777`). This is stricter than the ruling, which allowed the reference to be passed. `evaluate_*` uses `review_graph` only in diagnostics (`custom_abutment_step.py:1652`, `crown_implant_ratio_step.py:1169`), so the result is equivalent.

### R1-3 — stale key and main-thread safety: **CONFORMS**
- The worker functions (`prosthetic_panel.py:157-266`) contain **no** Qt, MRML, VTK-scene, presenter or `ReviewGraph` access.
- `_tibase_job_key` (`:694-719`) contains:
  - `_input_key()`
  - `(node ID, polydata MTime, node MTime)` for the crown, Ti-base and axis nodes
  - every widget value used
- Publish and poll drop the result on any of: a generation mismatch, `current_step != 6`, `gate.graph is not job_rg`, the presenter having been replaced, or a key mismatch. The user then sees "Đầu vào đã thay đổi — vui lòng chạy lại." (`:1550-1559`, `:1422-1431`, `:868-876`).
- Tests are parametrized over cancel, step switch, IOS refresh, **Ti-base node swap**, poly MTime, widget value and `ReviewGraph` replacement (`test_s3_perf_1_step6_async.py:504-611`).

### R1-4 — exception mapping, failure parity, dispose: **CONFORMS**
- Worker exceptions map to the same strings as `_run`: `ProstheticStepError` gives "Lỗi (fail closed): …", anything else gives "Lỗi không mong đợi (kết quả bị từ chối): …" (`:1561-1566`, `:877-883`).
- On failure, cancel or stale drop:
  - zero MRML writes
  - `_tibase_node` and `CrownContact` are kept
  - `last_*` is unchanged
  - `ReviewGraph` is unchanged
  
  The tests assert all four.
- `dispose()` (`:1613-1625`) calls `_invalidate_*` first, which bumps the generation, stops the timers and cancels the future. It then calls `_fast_worker.shutdown(wait=False, cancel_futures=True)`, which is valid on Python 3.9. The executor is recreated lazily (`_ensure_fast_worker`, `:572`).
- `_start_*` bumps the generation **after** `prep()`, so a `refresh()`→`dispose()` that happens inside prep cannot leak a stale generation (`:1521-1524`).
- `wait_tibase` / `wait_collision` (`:647-675`) are deterministic and pump `slicer.app.processEvents`.

### R1-5 — collision dedup: **CONFORMS**
- `:660` (`prosthetic_step.py`) and `:587` (`morphology_mesh`) are **not** skipped. ✔
- `_ValidatedMesh` (`ivn/crown.py:3558-3584`):
  - It is a private frozen type. Its arrays are copied and set `writeable=False`.
  - The consumer accepts it only when `type(x) is _ValidatedMesh`, `type(accel) is _MeshQueryAccel`, and both arrays are read-only. Anything else goes through full `_mesh_query` validation.
  - It is built only in `analyze_crown_contacts` (`:3826-3832`), after `_load_and_validate_mesh_role` (`:2594-2608`), which runs `_validate_closed_outward_mesh` on all 4 role meshes.
  - The public `resolve_collisions_bsr` **rejects** the token for every role (`:3729-3747`) and always validates.
- **Iteration-0** wall audit only: `_audit_wall_thickness_validated(original)` (`:3651-3654`). At iteration 0, `vertices = original.vertices.copy()`, so this is bit-identical. The **final, deformed** iteration still calls the public `audit_wall_thickness((vertices, faces))`, which fully validates (`:3656-3658`). `_audit_wall_thickness_validated` itself type-checks its input (`crown_eval.py:494-506`). ✔
- The float64 PLY round-trip in `solve_draft_crown` is untouched ✔
- **Independent probe:** a 40-iteration collision fixture (modes 0 and 1, 258 V) gave **IDENTICAL** old-vs-new results for `resolve_collisions_bsr`, `analyze_crown_contacts` and `solve_draft_crown` in `oval`, `square` and `triangle`. This holds in both `.venv` and PythonSlicer+VTK.

### R1-6 — acceptance realism and caller wiring: **NON-CONFORMANT → P1-1, P2-1**
- `slicer_e2e_real_chain.py:84-85` and `slicer_prosthetic_print_check.py` (4 sites) are correctly `hasattr`-guarded ✔
- **`scripts/doctor_qa_e2e.py:1654,1660` is NOT updated**, although the ruling names it explicitly (see P1-1).
- No real-case evidence for the hard gates (see P2-1).

### Demo / Audit security (cross-cutting)
- The diff contains no `ReviewGraph` mutation. Diagnostics carry `review_graph_attached` from the main-thread rebuild.
- `preview_only` (S2-1) code is not touched.
- In Audit mode the same fail-closed QC evaluators run. A QC exception becomes `QC_UNAVAILABLE`/`UNKNOWN`, never a silent PASS.
- The tests assert `ReviewGraph` digest equality and no `approved` state (`test_s3_perf_1_step6_async.py:493-494`). ✔

---

## 3. Findings

### P1-1 — Doctor-QA E2E (DoD#7) not wired to the async path, so QC #5 and #1 are silently recorded as `UNKNOWN` and the freeze metrics pass vacuously
- **Where:** `scripts/doctor_qa_e2e.py:1654-1663` (unchanged by this WP); the busy text comes from `prosthetic_panel.py:1535-1538` and `:856-860`.
- **Ruling:** R1-6 says: "Keep the spec's caller list (`doctor_qa_e2e.py:1654,1660`, …) with `hasattr`-guarded `wait_*`." The WP wired the other two callers but not this one. Its wiring test (`test_s3_perf_1_step6_async.py:826-865`) also does not check `doctor_qa_e2e.py`.
- **Failure scenario** (Persona A on `real_lower` / `real_upper`):
  1. `_run_timed(..., pro.tibase_btn.click)` now returns in under 50 ms. `_pump(cycles=2)` follows, and the harness reads `custom_abutment_qc_label.text`, which is still **"Đang tính..."**. `_record_qc` (`:1236-1248`) finds no PASS/FAIL token and records **`UNKNOWN`** for QC #5.
  2. `collision_btn.click` is queued behind the tibase job on the single-thread `_fast_worker`. `ci_ratio_label` still holds its earlier text, so **`UNKNOWN`** is recorded for QC #1.
  3. The next `_click_step(7)` calls `refresh()`, which sees `leaving_step`, calls `_drop_crown` / `_drop_custom_abutment_qc`, and invalidates both jobs. The real results are **never published**. Screenshot `06_…png` captures the busy state.
  4. `_run_timed` has no `wait_fn`, so `wall_elapsed_ms` equals the sync click time. "Zero `ui_freeze_alert`" is therefore met **vacuously**.
  5. `_has_progress_indicator` (`:1281-1301`) does not scan `prosthetic_panel.status_label`. Once `wait_fn` is added, a multi-second tibase build would give `progress_indicator_visible=False` and a `silent_async_stall` alert (threshold 3000 ms, `:55`, `:332-334`).
  6. Persona C's `pro_cleared` (`:2182`) can also pass vacuously, because nothing was ever published.
- **Required fix (small, in scope):**
  - Pass `wait_fn=getattr(pro, "wait_tibase", None)` and `wait_fn=getattr(pro, "wait_collision", None)` at `:1654` and `:1660`.
  - Add `(prosthetic_panel, "status_label")` (or the QC labels) to the `_has_progress_indicator` scan list. "Đang tính" is already in `_PROGRESS_HINTS`.
  - Extend `test_py39_ast_zero_bare_except_pass_and_caller_wiring` to assert both points.

### P2-1 — R1-6 hard gates have no real-case evidence
- There is no WP report and no PythonSlicer GUI run on `real_lower` / `real_upper` showing `main_thread_sync_block_ms < 500`, `progress_indicator_visible == True`, zero `ui_freeze_alert`, or the requested prep-time breakdown (IOS extraction about 32 ms ×2 plus `refresh()`).
- The `< 50 ms` submit test (`test_s3_perf_1_step6_async.py:430-433`) runs on mocks only.
- Under `CLAUDE.md`, a UI/Slicer WP verified only on mocks is a rejection reason for merge, unless the Lead waives it explicitly as for S2-6.
- Because of P1-1, the current Doctor-QA harness could not produce valid evidence anyway.

### P2-2 — Required R1 tests partly missing in the repo
- The ruling asks for "sync `_on_tibase()`/`_on_collision()` results bit-identical **to pre-change** on a synthetic fixture".
- `test_sync_on_tibase_and_on_collision_remain_synchronous_and_identical` (`:780-818`) only asserts main-thread execution, with the QC evaluators mocked.
- The R1-5 parity test (`:678-778`) compares two **post-change** paths against each other.
- The auditor's out-of-repo old-vs-new probe (§2) closes the numerical question for this SHA, but nothing in the repo guards against regression.
- **Recommendation:** commit frozen golden hashes (V/F sha256) from `0f42418e` for `solve_draft_crown` ×3 shapes, `analyze_crown_contacts`+collision, and `build_crown_tibase` on the synthetic fixture.

### P3 (non-blocking)
1. **Async axis is not normalized again, so async can differ from sync by 1 ULP.**
   - Async publish writes `presenter.state.axis_lps = job["axis_lps"].copy()` (`prosthetic_panel.py:1433-1434`), bypassing `set_axis`. That skips the second normalization and the `margin` / `crown_bottom` reset.
   - The probe found that **32 %** of random two-point axes differ by 1 ULP between `axis_from_points` and `set_axis` (async vs sync input). Clinically negligible.
   - Normalizing in prep (`a / np.linalg.norm(a)`) would make async exactly equal to sync. The skipped margin reset does not matter, because `build_crown_bottom` uses only `st.margin`.
2. **Busy labels stay after failure, cancel or stale drop.** `custom_abutment_qc_label` and `collision_label` keep "Đang tính..." (`:1537`, `:859`) while the old `last_*` and nodes are kept. The label and the state disagree, though this fails closed (no PASS is shown). Restore or clear the label on non-publish paths.
3. **`wait_*` timeouts are silent.**
   - `wait_tibase` / `wait_collision` return on timeout without raising (`:647-675`).
   - After a failed re-run, `wait_tibase` returns the **previous** `presenter.state.crown_tibase`, so a caller asserting `is not None` can pass vacuously on a second click.
   - Raise on timeout or return a status.
4. **`compute_crown_tibase` wrapper behaviour change.** Pre-build validation errors (gap, backend, reach, mesh) now also clear `st.crown_tibase` (`prosthetic_step.py:517-519`). Before, they did not, because those checks ran outside the `try`. This is more conservative, and error types and messages are unchanged.
5. **Orphan worker threads.**
   - `shutdown(wait=False)` leaves a running compute alive. `refresh()`→`dispose()`→new executor can then overlap with the orphan, which costs CPU and memory but gives correct results.
   - Python's `ThreadPoolExecutor` joins worker threads at interpreter exit, so closing Slicer mid-build waits for it to finish. The same policy already applies to the existing `_worker`.
6. **Process.** `check_wp_gate --wp S3-PERF-1` FAILs only on a missing `S3-PERF-1_DONE.md`. This needs an explicit Lead waiver, as for S2-6.
7. **Pre-existing, not caused by this WP: test-isolation failure.**
   - The mandated command `pytest tests/test_s3_perf_1_step6_async.py tests/test_v2_222_doctor_qa_e2e.py` gives **1 failed / 25 passed**. The failure is `test_phi_f06_auditor_benign_no_false_positives_and_no_qt_import`, which asserts that `ImplantVNLib.ui` is absent from the global `sys.modules` while an earlier file in the same process imported `prosthetic_panel`.
   - It reproduces on **`main @ 0f42418e`** with the existing `tests/test_v2_198_wire_custom_abutment_qc.py` + `test_v2_222`.
   - Each file passes on its own: 18/18 and 8/8.
   - Suggested fix: run DQA-09 in a subprocess.

---

## 4. Independent verification (run by the auditor)

| Run | Tier | Result |
|---|---|---|
| `pytest tests/test_s3_perf_1_step6_async.py tests/test_v2_222_doctor_qa_e2e.py` | `.venv` CPython 3.14, headless | **25 passed, 1 failed**: the pre-existing isolation failure P3-7 |
| `pytest tests/test_s3_perf_1_step6_async.py` | same | **18 passed** |
| `pytest tests/test_v2_222_doctor_qa_e2e.py` | same | **8 passed** |
| Regression: `test_v2_197`, `test_v2_198`, `test_v2_02`, `test_v2_129`, `test_v2_130`, `test_crown_eval`, `test_crown_extra`, `test_crown_tibase_prosthetic`, `test_a1132`, `test_v2_37`, `test_v2_88`, `test_v2_113`, `slicer/ImplantVN/tests/test_prosthetic_step.py` | same | **399 passed, 6 skipped** (21 min) |
| Old (`0f42418e`) vs new bit-identity probe: collision core, `analyze_crown_contacts`, `solve_draft_crown` ×3, `build_crown_tibase` ×2 plus 2 error paths | `.venv` (NumPy) **and PythonSlicer 3.9.10 + VTK** (`sdf/flying_edges`) | **All IDENTICAL** |
| Sync presenter vs async `compute_crown_tibase` (tilted manual axis) | `.venv` | IDENTICAL on this axis. The 1-ULP axis divergence applies to 32 % of random axes (P3-1). |
| `compile()` ×7 + module imports | PythonSlicer 3.9.10 | OK |
| `check_portability`, `check_windows_readiness --strict` | `.venv` | 0 / 0 |

**Verification tier:** headless `.venv` pytest + PythonSlicer 3.9.10 **non-GUI** probe (with VTK). **Not run:**
- live 3D Slicer GUI
- `doctor_qa_e2e --live`
- `slicer_e2e_real_chain.py` / `slicer_prosthetic_print_check.py` on `real_lower` / `real_upper`
- Windows
- clinical acceptance

No UI-freeze number in this report is a real-case measurement.

## 5. Required to flip to PASS
1. Fix P1-1: wire `wait_fn` at `doctor_qa_e2e.py:1654,1660`, make the progress-indicator scan see `prosthetic_panel.status_label`, and extend the wiring test.
2. Then either run Doctor-QA / `slicer_e2e_real_chain` in PythonSlicer GUI on `real_lower` and `real_upper` and record the R1-6 hard gates (P2-1), or get an explicit Lead waiver with a run scheduled right after merge, as for S2-6.
3. Recommended: add the P2-2 golden-hash regression test and the P3-1 axis normalization in prep.

---

## 6. R2 delta re-audit — `c3cf88f3` → `26f650a2`

- **HEAD:** `git rev-parse HEAD` = `26f650a2e05cf8397beb9c93b805bd6d49e32e1f` ✔
- **Diff:** `git diff --stat c3cf88f3..26f650a2` = 3 files, +65/−4: `scripts/doctor_qa_e2e.py`, `prosthetic_panel.py`, `tests/test_s3_perf_1_step6_async.py`. No `tests/contracts/*` edits, and no threshold, preset or `ReviewGraph` changes. ✔

### Finding disposition

| ID | R2 status | Evidence |
|---|---|---|
| **P1-1** | **RESOLVED** | `doctor_qa_e2e.py:1660` has `wait_fn=getattr(pro, "wait_tibase", None)` and `:1670` has `wait_fn=getattr(pro, "wait_collision", None)`. The lines shifted by +6 because of the scan-list additions. `_has_progress_indicator` now scans `prosthetic_panel.status_label`, `custom_abutment_qc_label` and `collision_label`. `test_py39_ast_zero_bare_except_pass_and_caller_wiring` now includes `doctor_qa_e2e.py` and asserts all 5 strings. The new `except` exemption for `doctor_qa_e2e.py` covers only typed, pre-existing `except <SpecificError>: pass`; bare and `Exception` handlers are still rejected. |
| **P2-1** | **WAIVED (Lead policy, S2-6 precedent)** | The live GUI measurement `doctor_qa_e2e.py --cases real_lower,real_upper` must run **immediately after merge onto `main`**, together with S2-2 and S2-3, and must record `main_thread_sync_block_ms < 500`, `progress_indicator_visible`, zero `ui_freeze_alert`, and the prep breakdown. This is a binding post-merge obligation, not closed evidence. With P1-1 fixed, the harness can now produce valid numbers. |
| **P2-2** | OPEN (non-blocking) | No golden-hash old-vs-new regression test was added. The R1 out-of-repo probe still covers this SHA numerically, because the R2 diff does not touch `ivn/crown*.py` or `prosthetic_step.py`. |
| **P3-1** | **RESOLVED** | `_prep_tibase` now does `axis_lps = axis_lps / axis_norm` in all 3 axis branches (`prosthetic_panel.py:1327`, `:1345`, `:1382`). Each has a finite and non-zero guard (`< 1e-9`) that raises `ProstheticStepError`, which is fail-closed. Async `state.axis_lps` therefore matches sync `set_axis` normalization. Sync `presenter.set_axis` now receives the pre-normalized vector, and re-normalizing a unit vector is idempotent. |
| **P3-2** | **RESOLVED** (residual, see P3-8) | `_restore_tibase_busy_label` / `_restore_collision_busy_label` (`:593-607`) restore the stored prior text and clear it. They are called from: `_invalidate_*` (cancel, step leave, dispose), the poll empty-job branch, the stale drop, and both exception branches (`:887-918`, `:1587-1615`). Stored text is cleared before a successful publish (`:921`, `:1618`). Ordering is correct: `_start_*` calls `_invalidate_*` **before** capturing the prior text (`:861`/`:877`, `:1557`/`:1573`). `_drop_custom_abutment_qc` restores first and then `clear()`s (`:1021-1026`). |
| P3-3, P3-4, P3-5, P3-7 | OPEN (unchanged, non-blocking) | Not in the R2 scope. |
| **P3-6** | **WAIVED (Lead)** | Create `S3-PERF-1_DONE.md` at merge time, as for S2-6. |
| **P3-8 (new)** | OPEN (non-blocking) | In async `_poll_*`, the stored text is cleared and then `_publish_*` runs outside any `try`. If `publish_mesh` or MRML raises (`:1486`), the exception escapes the timer slot, `custom_abutment_qc_label` stays "Đang tính...", and no error is shown. This still fails closed: no PASS is shown, and `last_*` is not committed for the tibase QC. The same gap existed at R1, so this is not a regression. Suggested fix: wrap publish so it maps to the `_run` error strings and restores the label. |

### Independent verification (R2, auditor-run)

`PYTHONPATH="$PWD:$PWD/slicer/ImplantVN:$PWD/scripts"`, `-o addopts=""`, separate processes (because of P3-7). `import ivn` → `…/AUDIT-S3-PERF-1/ivn/__init__.py` ✔

| Run | Result |
|---|---|
| `pytest tests/test_s3_perf_1_step6_async.py` | **18 passed** (26.2 s) |
| `pytest tests/test_v2_222_doctor_qa_e2e.py` | **8 passed** (0.9 s) |
| `scripts/check_portability.py` | `OK: 0 portability violations found.` |
| `scripts/check_windows_readiness.py --strict` | `343 files, 0 findings (strict)` |

**Verification tier (R2):** headless `.venv` pytest only. Live Slicer GUI, real-case `doctor_qa_e2e`, Windows and clinical acceptance were **not run**. These remain under the P2-1 post-merge obligation.

### R2 verdict
**PASS: P0 = 0 · P1 = 0.** Open items: P2 = 1 (P2-2), plus P2-1 Lead-waived. P3 = 5 (P3-3, P3-4, P3-5, P3-7, P3-8), plus P3-6 Lead-waived. The merge is conditional on the Lead running the waived real-case GUI measurement and creating the mailbox `DONE` right after merge.
