# AUDIT S3-UX-11 — Final chairside polish (independent Step 5, Opus 5.5 High)

- **Target:** `AUDIT-S3-UX-11 @ e4db8f37` (base `2695f6b8`), 2 commits (`110b4a3d`, `e4db8f37`).
- **Auditor:** Claude Opus 5.5 (separate session from the implementer; did not author any of this code).
- **VERDICT: PASS** — **P0 0 · P1 0 · P2 0 · P3 3**
- **Verification tier:** `.venv` pytest (macOS arm64) + Rosetta `PythonSlicer 3.9.10` pytest + independent numpy probe (digest, clinician text) + independent PythonSlicer/VTK probe (`vtkTextProperty` frame API, `vtkBinaryLabelmapToClosedSurfaceConversionRule.Convert(segment)`) + gate scripts. The live Slicer 5.8.1 Run #16 evidence is the **Lead's harvest**: the auditor read and cross-checked it but did **not** re-run it. Nothing was run on Windows, and there is no clinical acceptance.

## 1. Scope and hygiene

| Check | Result |
|---|---|
| `git diff 2695f6b8..HEAD --name-only` | Exactly 8 files: `reg_step.py`, `case_qc_dashboard.py`, `guide_export_panel.py`, `main_shell.py`, `multi_implant_panel.py`, `session_adapter.py`, `sinus_panel.py`, `tests/test_s3_ux_11_final_chairside_polish.py` |
| `tests/contracts/*`, `scripts/doctor_qa_e2e.py`, `ivn/` | **0 edits** |
| New bare `except: pass` / `except Exception: pass` | **0**. The 8 new `except Exception` sites all carry `noqa: BLE001` and log at debug level, using the same pattern as the existing code. |
| Python 3.9 AST (`ast.parse(feature_version=(3,9))` under PythonSlicer 3.9.10) | All 8 files OK |
| Working tree | Only the untracked `outputs/agent_mailbox/to_claude/S3-UX-11_DONE.md`, which is not part of the WP diff |

## 2. Governance, safety and correctness

**P3-1 read-only view digest (`reg_step.py`).** The `meta_ro` fast-path is now gated on `is_immutable and is_owning`. `teeth_target_from_bundle` computes `source_is_view` from `raw_arr` *before* `.astype(bool, copy=False)`, for both teeth and bone, so a `uint8` view copied to a fresh bool array is still classified as a view. Independent probe results:
- An owning frozen bool array goes to `meta_ro`, as intended.
- A read-only `bool` view over a writable base goes to `blake2b`, and base mutation is detected: **True**.
- A read-only `uint8` view (which `astype` copies) goes to `blake2b`, and base mutation is detected: **True**.
- The default-kwarg read-only view and a non-contiguous read-only view both go to `blake2b`, and mutation is detected: **True / True**.

**P2-1 clinician QC text.** `format_clinician_qc_text` is called only at Qt `setText` sites (domain label, meta label, card title, status). The canonical `QC_DOMAIN_TITLES_VI`, `QC_REASON_LABELS_VI`, `reason_codes`, JSON serialisation, `ReviewGraph`, CS-2, `ESTIMATED`/`UNVERIFIED`/`draft_ai` and export gates are untouched. Tooltips keep the raw text plus `Mã kiểm soát: <codes>`. Probe: across all 52 canonical domain titles and reason labels, the output has **0 `F06` leaks**, and `ivn.bone_quality.reject_quantitative_density` raises on **0** of them (no HU/D1–D4/Misch claims introduced).

`_chairside_step_subtitle` drops `Gate A/B/C–D`, `canal` and phantom `(R46)`/`(R16)`. The FDI suffix appears only for a confirmed positive `int` (`session.real_fdi_confirmed` is set from `state.site_fdi` only when `real_fdi_confirmed_by` exists). The Step 4 "≥3 vùng" wording comes from the original `gate_note_vi`, not an invented threshold. `_format_clinician_gate_note` is unchanged and kept as the tooltip.

**P2-2 Step 3 camera.** `GetSegmentBounds` is used only when it is callable. Otherwise the code uses `GetClosedSurfaceInternalRepresentation(sid).GetBounds`, transformed by `_parent_world_matrix_ras`; a `FrameError` on a non-linear parent is caught and logged. After that comes the `bundle.masks` fallback. The mask axis order `[k,j,i]` matches the repo convention (`volume.data.shape[::-1]` is `ijk`, `reg_step.py:726`). Corners go through `volume_affine_lps` and then `ivn.frames.lps_to_ras_points`. The framing distance is `max(half_h, half_w/aspect)/(0.65·tan(va/2)) + half_d`, and `SetParallelScale` is applied only when parallel projection is on. The sinus path is unchanged.

**P2-2 Step 7 bridge envelope.** Opacity, colour, representation, backface culling and name are saved and restored. Gingiva opacity/colour and bone `SegmentOpacity3D` are saved and restored as well. Restore is called from `_clear` (`multi_implant_panel.py:2284`), `dispose` (`:2318`) and on an opposing-node switch (`:1980`), and the legend is hidden in `_clear`. The bridge stays labelled `Cầu ảo · ESTIMATED`, and the `Status`/`Blocked`/`PresetSource` attributes are unchanged. See P3-1 below.

**P2-2 sinus fiducial.** Probe under the Slicer 5.8.1 bundled VTK: `SetFrame`, `SetFrameWidth` and `SetFrameColor` exist, `SetFrameWidth(2)` gives 2, and `SetFrameWidth(2.0)` raises `TypeError`. This confirms that the R2 strict-`int` fix was necessary and is correct. `SINUS_POINT_TEXT_SCALE=1.65` is preserved, as asserted by the test.

**P2-3 per-segment closed surface.** Each segment gets its own `_pump_next` tick. `_pump_next` checks `gen`, `_closing` and mode both before and after every step and clears the queue on cancel. Every step is synchronous on the main thread, so no async job or observer is created and none can be left dangling. If `Joint smoothing` is `1`, if the segment is missing, or if the conversion raises, the code falls through to `_step_closed_surface`. That step calls `CreateClosedSurfaceRepresentation()` unless every expected segment already has a closed surface, in which case it fires `Modified()` on the node and display node.

PythonSlicer probe: `vtkBinaryLabelmapToClosedSurfaceConversionRule().Convert(segment)` returns `True` and creates the closed-surface representation (600 points on a 10³ cube). The `session_adapter` split of `fit_views` and `_finish_open` adds one more cancel window between them. Cancelling there skips `_finish_open`, which is the same behaviour as cancelling before the old combined step. `prepare_masks` re-checks `_closing`/gen in its own tick.

**P2-3 / P3-2 busy indicator.** `on_busy_changed(True)` is set only after a successful callback (`busy_started`), and `(False)` is called in `finally`. `main_shell` wires `_on_child_panel_busy`, which maps to the refcounted `_begin_sync_busy`/`_end_sync_busy`, and sets it to `None` in dispose. The worker thread only writes `_preview_stage_text` under `_preview_stage_lock`. `_finish_preview` on the main-thread timer is the only Qt `setText` consumer. Splitting `_run_preview_with_qc` inline is equivalent (same `_run_preview` → `_compute_sleeve_qc_worker(case_tag="guide_step7_preview")`). `tests/test_v2_195_wire_guide_sleeve_qc.py`, which covers B-6 (ReviewGraph never passed to the worker; diagnostics run on the UI thread), passes: **32 passed**.

## 3. Runtime verification (auditor-run)

| Runtime | Suite | Result |
|---|---|---|
| `.venv` (`-o addopts=""`, no xdist) | the 11 requested files (s3_ux_11/10/9/8, v2_106, hotfix_live_gui, slicer reg_step/real_sample/implant_edit/demo_scene/session_adapter) | **386 passed, 1 skipped**, 0 failed (59.5 s) |
| `.venv` | `tests/test_v2_195_wire_guide_sleeve_qc.py` (extra: preview worker refactor) | **32 passed** |
| Rosetta `PythonSlicer 3.9.10` (`~/Applications/Slicer.app`, `arch -x86_64`, UTF-8, `PY_CACHED`) | s3_ux_11, s3_ux_10, s3_ux_9, hotfix_live_gui | **94 passed**, 0 failed (12.5 s) |
| `scripts/check_windows_readiness.py --strict` | — | 372 files, **0 findings** |
| `scripts/check_portability.py` | — | **0 violations** |
| `scripts/check_wp_gate.py --wp S3-UX-11` | — | **OK** |

## 4. Live Run #16 cross-check (Lead harvest, not re-run)

`outputs/doctor_qa/live_run16_e4db8f37/telemetry.json`:

| Item | Value |
|---|---|
| Run metadata | `git_sha=e4db8f37`, `status=complete`, `dry_run=False`, `fast_mode=False`, tier `slicer_gui_real_samples_full`, Slicer `5.8.1`, `darwin` |
| Screenshots | 14 total, `vtk_viewport_nonblack` 14/14, `emergency` 0/14 |
| Freezes and errors | `ui_freeze_alerts=[]`; max main-thread sync block 1623.17 ms (< 3000); Qt/VTK/traceback/modal counters all 0 |
| `phi_f06_audit` | passed, 259 strings scanned, 0 PHI, 0 F06 violations |
| Personas | A, B and C all `passed=True`; Persona B wrote 0 STL/PDF/XNAV; Persona C `scene_close_zero_dangling_jobs_or_observers=True` |
| Open/reopen sync block | `real_lower.open_case` 1623.17 ms, `dod7_reopen_session` 1156.91 ms, `persona_b.reopen_case` 1220.28 ms. These match the brief. |
| `sleeve_check` sync block | 1042.8 ms (lower), 807.9 ms (upper). Both are below the freeze threshold, and a progress indicator is now visible. |

There is no literal `HARVEST_OK` key in the JSON; the equivalent evidence is `status=complete` plus `overall_passed=True`. The "before" figures (2989/2991/3050 ms) come from earlier runs and were not re-verified by the auditor.

`DOCTOR_QA_REPORT.md` reads `PASS_WITH_P2`, mean 4.6/5.0, with 3 P2s:
1. Step 1 QC card 3-line clipping.
2. 28-char step-button elision in strict mode.
3. A dense DrillProtocol provenance block plus raw `draft_ai` / `vector LPS` tokens.

None of the three falls inside S3-UX-11's 8-file scope as a regression. They are backlog for the next UX WP.

## 5. Findings

- **P3-1 — the opposing MRML node is renamed in place during bridge preview** (`multi_implant_panel.py` `_ghost_opposing_node`). `SetName("Bao giới hạn hàm đối (NHÁP)")` changes a user-owned node. If Step 4 registration is re-run with that node, or the Slicer scene is saved, while the Step 7 preview is active, the draft name can leak into the provenance string `mrml:<id>:<name>` (`reg_panel.py:474/491`) or into the `.mrb`. The node ID stays correct and there is no geometry or gate effect. Separately, the `ImplantVN.LegendVi` attribute is never removed by `_restore_opposing_node`.
  - *Recommendation:* keep the legend label and attribute but drop the rename, or remove the attribute on restore.
- **P3-2 — the `format_clinician_qc_text` regex fallback produces awkward text on hyphenated codes.** `\bF06\b` turns `F06-B` into `giá trị xám CBCT chưa hiệu chuẩn-B`. No current canonical string hits this (52/52 clean), so this is future-proofing only.
- **P3-3 — the preview stage text has no generation token.** A cancelled preview worker can still call `_set_preview_stage` and briefly overwrite the stage label of a newer preview. The effect is cosmetic; the main-thread-only Qt rule still holds. Also, the standalone `_on_check_sleeve_offset` path (no `on_busy_changed`, i.e. not hosted in the main shell) calls `processEvents(ExcludeUserInputEvents)`, which lets timers re-enter during the synchronous check. It is not reachable in the shipped shell, where `on_busy_changed` is wired.

No P0, P1 or P2 issues. None of the P3s blocks merge.
