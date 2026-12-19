# Independent Audit — S3-UX-10 Doctor-QA Polish (Step 5, Opus 5.5 High)

- **Target:** `AUDIT-S3-UX-10 @ 35830428` vs base `main @ 764e36f6`
- **Auditor:** Claude Opus 5.5 (independent session; did not author the code)
- **Date:** 2026-12-20
- **VERDICT: PASS** — **0 P0 · 0 P1 · 0 P2 · 2 P3**
- **Verification tier:** `.venv` pytest (macOS arm64) + Rosetta `PythonSlicer 3.9.10` pytest + independent PythonSlicer/VTK probe + gate scripts. Live Slicer 5.8.1 Run #14 evidence is the **Lead's harvest, read and cross-checked by the auditor, NOT re-run**. Not run on Windows. No clinical acceptance.

## 1. Scope check

| Check | Result |
|---|---|
| `git diff 764e36f6..HEAD --name-only` | exactly the 17 declared files (1321+ / 90−) |
| `tests/contracts/*`, `scripts/doctor_qa_e2e.py` | 0 edits |
| `ivn/guide_pipeline.py` | 2 comment-only lines (`native_bvh` backend order; `giữ tối đa`) — 0 logic change |
| New bare `except Exception: pass` | 0. Every new broad `except` logs `_LOGGER.debug(... type(exc).__name__)`; the old bare `pass` in `publish_undercut_heatmap_node` is removed |
| CS-2 / `ReviewGraph` / `require_export` / `require_plan_matches_approved` / `ESTIMATED` / `UNVERIFIED` / `draft_ai` / `RESEARCH ONLY` tokens in `slicer/` + `ivn/` diff | 0 added/removed lines |
| `tests/test_s3_ux_9_run5_final_pass_polish.py` | only 3 visual constants (`SINUS_POINT_TEXT_SCALE` 2.4→1.65 ×2, `bg_op` 0.65→0.45) |

## 2. Governance, safety and correctness

### 2.1 Preview-to-publish span pinning (`guide_export_panel.py`)
- `_run_from_pose`: when `pinned_site_params` is set, `candidates = (pinned,)` and a `GuidePipelineError/GuideError` is **re-raised immediately** with `"Không dựng được máng đúng Biên độ máng: ±X.X / ±Y.Y mm — không tự thu hẹp phạm vi so với xem trước."`. Other exception types propagate unchanged. **No path narrows the span silently after a valid matching preview.**
- `_pinned_preview_site_params()` returns the span only when `_preview_site_params`, `last_preview` and `_preview_inputs` are all set **and** `_preview_inputs == _preview_key()`. `_export_key()` covers the pose, IOS registration, fields, manual nodes, the ReviewGraph identity and versions, masks, processing flags, the direction and the window drafts. Any change in these makes the key mismatch and drops the pin, even if the clear did not run.
- Clearing: `_clear_preview()` sets `_preview_site_params = None`. It is called at the start of `_on_preview` (before a new submit), on context/key mismatch in `refresh()`, on gate errors and on worker failures. `refresh()` also clears when `_preview_inputs is None` but a stale `_preview_site_params` exists.
- Preview and publish choose candidates the same way (`options` falls back to `bundle.guide_options`), so a manual-rim or multi-plan preview pins `default_arch_site_params()`, the same as the unpinned export path.
- Without a preview (non-demo / advanced), the old widest-first candidate ladder is unchanged. This is not a regression.
- `Biên độ máng: ±X.X / ±Y.Y mm` is shown in the preview, `_export_from_pose` and package status.

### 2.2 `_freeze_mask_array` + `_TEETH_TARGET_CACHE`
- Freeze: owning ndarrays are flagged read-only in place (zero-copy). Views are copied and then frozen, so the caller's base stays writable. Non-ndarray wrappers (LabelMap) are untouched. Probe (PythonSlicer): `own-frozen-same True False`, `view-copied True False True`.
- Callers: every product path that sets `bundle.masks` goes through `attach_segmentation` (`real_sample`, `session_state`, `clinic_case_import`). The consumers I checked (`updateSegmentBinaryLabelmapFromArray(np.asarray(m, dtype=np.uint8))`, `LabelMap(np.asarray(..., dtype=bool))`, `implant_edit` dict copies, `guide_export_panel._snapshot` `.copy()`) never write into mask buffers. Grep found no in-place writes on bundle masks. Run #14 shows 0 Python tracebacks.
- Cache key: `id(bundle), id(mask), shape, pathway, exposed_crowns_only, preset surface JSON (+ match radius when crowns-only), affine bytes, mask digest, bone token`. A writable mask is content-hashed (blake2b-128), and the probe confirms an in-place mutation changes the key. Returned `pts`/`nrm` are fresh float64 copies with `writeable=False`, and `info` is a fresh `dict` on every hit. LRU is bounded to 4 entries under a lock. `clear_teeth_target_cache()` is called in `GuideExportPanel.clear_scene` and `dispose_panels`.
- The pre-warm (`exposed_crowns_only=False`) runs inside `propose_auto_registration`, which `reg_panel.py:1325` submits to an executor (background thread). Its failure is logged at debug level and does not affect the registration result.

### 2.3 Busy progress and Persona C invalidation (`main_shell.py`, `implant_edit.py`)
- `_notify_pending` only drives the progress bar. The stale-verdict branch (`"Đang tính toán kiểm tra an toàn… (kết quả cũ không còn hiệu lực)"`, `_UNKNOWN_STYLE`, cleared report) is unchanged and still runs synchronously. `_on_pose_change` still synchronously clears the decision panel and refreshes the guide export panel. The export key now includes the pose, so the preview, pin and QC are invalidated.
- No stuck bar: the flag is cleared on case switch (`_sync_editor_pending_busy(False)`), on `dispose_panels`, on `_set_busy_indicator(force_reset=True)`, and after debounce completion (editor `on_change` → `_on_pose_change` → `_sync_editor_pending_busy(_editor_is_pending())`). While closing it is never re-armed.
- Drill collar deferred preview: a generation token (`_preview_gen`, bumped in `_clear_all`) plus `self.sequence is sequence` and `widget is None` guards stop a stale or disposed preview from firing.

### 2.4 Other
- `mesh_from_model_node` triangle-only fast path requires polys > 0, 0 strips/lines/verts, `len(conn) == 3·n`, and every offset diff `== 3`. Otherwise it falls back to `vtkTriangleFilter`. Probe on a VTK sphere: connectivity and points are identical to the filter output. The returned arrays are copies (`astype`, `ras_to_lps_points`), so they do not alias MRML buffers.
- The per-mapper `SetRelativeCoincidentTopologyPolygonOffsetParameters(-1,-1)` replaces the global static `vtkMapper` mutation, so other models are no longer affected.
- Label clean-up (`L8`, `I017`, F-codes) only moves codes into tooltips. No gate semantics change.

## 3. Runtime verification (auditor-run)

| Run | Result |
|---|---|
| `.venv` pytest `-o addopts=""` (no xdist): `test_s3_ux_10_*`, `test_s3_ux_9_*`, `test_s3_ux_8_*`, `test_hotfix_live_gui_doctor_qa`, `test_v2_166_*`, `slicer/ImplantVN/tests/test_reg_step.py`, `test_real_sample.py`, `test_implant_edit.py` | **181 passed, 1 skipped, 0 failed** (39.3 s) |
| Rosetta `PythonSlicer 3.9.10` (`arch -x86_64`, UTF-8, `PY_CACHED`): `test_s3_ux_10_*`, `test_s3_ux_9_*`, `test_s3_ux_8_*`, `test_hotfix_live_gui_doctor_qa` | **106 passed, 0 failed** (11.8 s) |
| `scripts/check_windows_readiness.py --strict` | 372 files, 0 findings |
| `scripts/check_portability.py` | 0 violations |
| `scripts/check_wp_gate.py --wp S3-UX-10` | OK |
| Independent probe (`/tmp`, PythonSlicer + VTK) | freeze semantics, mutation-sensitive digest, triangle fast-path equivalence: all as described above |

`tests/test_s3_ux_10_doctor_qa_polish.py` contains 11 `test_` functions, as declared.

## 4. Run #14 evidence cross-check (Lead's harvest, not re-run)
`outputs/doctor_qa/live_run14_35830428/telemetry.json`: `git_sha=35830428`, `status=complete`, `overall_passed=True`, 14/14 screenshots `vtk_viewport_nonblack`, `ui_freeze_alerts=[]`, Qt warning/critical, VTK error, Python traceback and unexpected modal counters all 0, `phi_f06_audit` 0/259 violations, Persona A/B/C `passed=True`. `DOCTOR_QA_REPORT.md`: `PASS_WITH_P2`, mean 4.4/5, `0 P0 · 0 P1 · 3 P2`, with the disclaimer that scores never change ReviewGraph state. These numbers match the claims in the brief.

## 5. Findings

- **P3-1 — `reg_step._mask_cache_digest` "meta_ro" shortcut trusts the read-only flag.** When `writeable=False` and `seg_meta.mask_sha256` is a string, the content hash is skipped. A read-only *view* over a writable base can still change through the base. Probe: `ro-view-of-writable-base-mutation-detected False`. This is **not reachable today**: `attach_segmentation` is the only product entry point, and it copies views before freezing. Suggested hardening (non-blocking): take the shortcut only when `arr.base is None`, or when `arr` is the exact object frozen by `_freeze_mask_array`.
- **P3-2 — Run #14 `persona_a.real_lower.dod7_reopen_session` main-thread sync block of 3050 ms is above `freeze_threshold_ms=3000`.** It is not alerted because, by the unchanged harness rule, a sync stall only alerts when no progress indicator is visible, and here `progress_indicator_visible=True`. `open_case` (2989 ms) and the persona B case open (2991 ms) sit just under the threshold. This is the case-open/session-reopen path, outside S3-UX-10 scope, and Vision already lists it as P2-3. Follow up in a later perf WP.

No P0, P1 or P2. No weakened clinical gate, auto-approval, silent `0`, PHI or F06 regression.

**VERDICT: PASS (0 P0 · 0 P1 · 0 P2 · 2 P3)** — mergeable, subject to the Lead's merge-time pytest. The auditor did not modify product code or commit.
