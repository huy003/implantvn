# Independent Delta Cross-Audit — `AUDIT-WAVE20-CLINICAL-P1`

- **Exact Audited SHA:** `1fd0d512` (`1fd0d512b2b10a45aa4170f9c40a3671f951f7ca`) on branch `team/WAVE20-CLINICAL-P1`
- **Base SHA:** `9f4d6b1d`
- **Author:** Anthropic Claude Opus 5.5 High
- **Auditor:** Google Gemini 4 Neon High (gultra3)
- **Scope:** Delta audit of `git diff 9f4d6b1d..1fd0d512` (9 files changed: 7 production modules + 2 test files)
- **Verification Tier:** Static code audit + independent analytical/adversarial Python probes + dual-runtime synthetic test execution (`.venv` & headless `PythonSlicer 3.9.10`); NOT `real_lower`/`real_upper` live Slicer GUI, NOT Windows, NOT clinically validated.

**VERDICT: FAIL — `(0 P0 / 1 P1 / 2 P2 / 1 P3)`**

- **Fix 1 — Custom Abutment QC (`P1-3`):** **PASS** (0 findings)
- **Fix 2 — Stackable Guide Tilted Platform Rim (`SG-1`):** **PASS** (0 findings)
- **Fix 3 — Maxilla Sinus Gate (`CLINICIAN_SINUS_INPUT` + `safety_report_blocker`):** **FAIL** (1 P1, 2 P2, 1 P3)

---

## 1. Evidence & Verification Summary

| Check / Probe | Runtime / Tool | Result | Key Metrics / Observations |
|---|---|---|---|
| Targeted pytest suite (5 files) | `.venv` (`ivn` + `ImplantVNLib` verified in worktree) | **PASS** | `155 passed in 5.55s` |
| Wave20 regression suite | Headless `PythonSlicer 3.9.10` | **PASS** | `61 passed in 4.75s` |
| Python 3.9 import & annotation check | Headless `PythonSlicer 3.9.10` | **PASS** | All 7 modified production modules import cleanly (`sinus_step.py` & `sinus_panel.py` carry `from __future__ import annotations`; other 5 use `typing.Optional`/`Tuple`) |
| Cross-cutting hygiene (`tests/contracts/`, PHI/F06, `ReviewGraph`) | `git diff 9f4d6b1d..1fd0d512` | **PASS** | 0 `tests/contracts/` edits; 0 PHI/F06 leakage; 0 `ReviewGraph` mutation; `test_v2_137` only appends `"INDEXING_CLEARANCE_UNVERIFIED"` to expected reason tuple |
| **Probe 1:** Custom abutment forgery & `non_engaging` checks | `.venv` independent script | **PASS** | 6/6 forged `CustomAbutmentQC` variants (`PASS`, `FAIL`, clearance echo mismatch, `passed=True` on `UNKNOWN`, `None` metrics on full coverage, dropped unverified reason on incomplete coverage) blocked by `custom_abutment_step` even with `CustomAbutmentQC.validate` monkeypatched to no-op; `non_engaging` passes with `None` or explicit clearance |
| **Probe 2A:** Stackable guide 3D rim geometry, `SE(3)` 1000 mm, scaling | `.venv` independent script (15 trials) | **PASS** | Random tilts `[0°, 89.9°]`, azimuths, radii `[0, 4.5] mm`, axis scales `{±1, ±1e200, ±1e-200, 3.7}`, 1000 mm `SE(3)`: `max_se3_drift = 5.75e-14 mm` vs exact analytical formula, `max_disk_oracle_err = 2.78e-09 mm` vs 36,000-point rim sampling; exact parity between `ivn/stackable_guide_qc.py` and `stackable_guide_step.py` |
| **Probe 2B:** Stackable guide forged rim fields (monkeypatched `validate`) | `.venv` independent script | **PASS** | 4/4 forged `StackableGuideAssemblyQC` variants blocked by `stackable_guide_step.stackable_guide_assembly_diagnostics` |
| **Probe 3A:** `safety_report_blocker` boundary & malformed metric guards | `.venv` independent script | **PASS** | `-1e-6` & `-1e-12` block; `0.0`, `-0.0`, `+1e-6` allow; missing key, `NaN`, `bool`, `None` all fail closed cleanly with zero `KeyError`/crash |
| **Probe 3B:** Live `ShellSession` with existing `plan_edit` + updated/errored `CLINICIAN_SINUS_INPUT` | `.venv` independent script | **FAIL (P1)** | `plan_safety_blocker()`, `approval_blocker(7)`, `approval_blocker(8)`, `approval_blocker(9)` all return `None` when `plan_edit` was built before Step 3 sinus run or before Step 3 seed mutation/removal |
| **Probe 3C:** `SinusPanel.clinician_sinus_mask()` aliasing & `_invalidate()` retention | `.venv` independent script | **FAIL (2 P2)** | `direct_return_aliased=True`, `data_writeable=True`, `survives_invalidate=True` |
| **Probe 3D:** Bundle with AI `maxillary_sinus` + `clinician_sinus_error` | `.venv` + `PythonSlicer 3.9.10` | **NOTE (P3)** | `safety_report_blocker` properly blocks (fail closed), while `evaluate_pose` still leaves numeric AI sinus clearance in `report.metrics` |

---

## 2. Detailed Findings

### [P1] Live `session.plan_edit` Never Syncs `CLINICIAN_SINUS_INPUT` — Step 7/8/9 Approval Gate Bypass

- **Files / Lines:**
  - `slicer/ImplantVN/ImplantVNLib/logic/implant_edit.py:1148-1158` (`edit_context_for_session` reads `clinician_sinus_for(session)` only once at editor construction; no `sync_clinician_sinus` / `set_clinician_sinus` parallel to `sync_clinician_canal` at lines `1084-1099` and `1618-1632`)
  - `slicer/ImplantVN/ImplantVNLib/logic/shell_logic.py:496-533` (`approval_blocker` and `plan_safety_blocker` sync only `clinician_canal` and delegate to `editor.approval_blocker()` on the stale `editor.ctx` / `editor.last_report`)
  - `slicer/ImplantVN/ImplantVNLib/logic/shell_logic.py:795-825` (`_decision_approval_guard` binds/rechecks only `clinician_canal_for`, omitting `clinician_sinus_for`)
  - `slicer/ImplantVN/ImplantVNLib/ui/sinus_panel.py:415-419` (running Step 3 sinus segmentation never notifies or syncs `session.plan_edit`)
- **Failure Mechanism:**
  1. In a maxilla case without an AI `maxillary_sinus` mask (the exact `real_upper` key layout), if Step 7 `PlacementEditor` (`session.plan_edit`) is opened before the clinician runs Step 3 sinus segmentation, `editor.ctx` is built with no `maxillary_sinus` mask. If the clinician then returns to Step 3 and runs sinus segmentation revealing a colliding sinus floor (`clearance_sinus_effective_mm = -0.2 mm`), `session.plan_safety_blocker()` and `session.approval_blocker(7 / 8 / 9)` call `editor.approval_blocker()` on the stale `editor.ctx` and return `None` (**allowing Step 7, 8, and 9 approvals**).
  2. Symmetrically, if Step 3 sinus segmentation was run first, Step 7 was opened at a safe pose, and the clinician later returns to Step 3 and moves or removes the sinus seed (causing `SinusPanel.clinician_sinus_mask()` to raise `SinusError`), `session.plan_safety_blocker()` and `session.approval_blocker(7 / 8 / 9)` STILL return `None` instead of failing closed.
  3. Only `_require_export` (`real_plan.py:111`) later rebuilds `edit_context_for_session`, meaning invalid plans can already be approved into Steps 7, 8, and 9 (`ReviewGraph`) and Step 7 UI displays stale clearances.
- **Confirmed Repro (`Probe 3B`):**
  - `PROBE 3B-1`: `plan_safety=None, step7=None, step8=None, step9=None, seed_moved_err=None`
  - `PROBE 3B-2`: `plan_safety=None` after seed moved while `editor2` held a safe cached report.
- **Recommended Fix:** Mirror the existing `CLINICIAN_CANAL_INPUT` live-sync architecture: add `set_clinician_sinus` / `sync_clinician_sinus_checked` (versioned on `PlacementEditor`, invalidating `report_is_current` on change/error and preserving the original bundle AI sinus mask when reverting to `None`), invoke it in `ShellSession.approval_blocker`, `plan_safety_blocker`, `_decision_approval_guard`, `real_plan.evaluate_current`, and `_require_export`, and trigger sync from `SinusPanel.run()` / `_invalidate()` / `_on_scene_close()`.

---

### [P2] `SinusPanel._accepted_sinus` Retains Stale Mask After Failed Re-Run, In-Place Volume Modification, or Scene Detachment

- **Files / Lines:**
  - `slicer/ImplantVN/ImplantVNLib/ui/sinus_panel.py:208-215` (`_invalidate`)
  - `slicer/ImplantVN/ImplantVNLib/ui/sinus_panel.py:243-258` (`clinician_sinus_mask`)
  - `slicer/ImplantVN/ImplantVNLib/ui/sinus_panel.py:307-310` (`ImageDataModifiedEvent`, `TransformModifiedEvent` wired only to `_invalidate`)
  - `slicer/ImplantVN/ImplantVNLib/ui/sinus_panel.py:388-425` (`run()` error handler calls `_invalidate()` without clearing `_accepted_sinus`)
- **Failure Mechanism:**
  1. If a clinician runs sinus segmentation successfully once (setting `_accepted_sinus`), then edits ROI/air/bone thresholds and re-runs `SinusPanel.run()` which fails with `SinusError` (displaying `UNKNOWN_RBH / BLOCKED`), `_invalidate()` clears `self.result` and previews but leaves `_accepted_sinus` intact. Because the seed did not move, `clinician_sinus_mask()` silently keeps serving the obsolete mask from the previous run.
  2. If the CBCT volume receives `ImageDataModifiedEvent` or `TransformModifiedEvent` in place (same MRML node identity, updated voxels or registration transform), `_invalidate()` fires without clearing `_accepted_sinus`, so `clinician_sinus_mask()` serves a mask with a stale affine/voxel grid.
  3. Unlike `refresh()` (`sinus_panel.py:285`), `clinician_sinus_mask()` (`line 253`) does not check `volume.GetScene() is None` (or `GetScene() is not self._scene`) before returning the cached mask.
- **Recommended Fix:** Clear `self._accepted_sinus = None` on `ImageDataModifiedEvent` / `TransformModifiedEvent` (dedicated volume-modified handler separate from pose-change `_invalidate`), clear `self._accepted_sinus = None` (or record a failure sentinel so downstream fails closed) when `run()` raises, and reject detached volume nodes (`volume.GetScene() is None`) in `clinician_sinus_mask()`.

---

### [P2] `SinusPanel.clinician_sinus_mask()` Returns Aliased Mutable Internal `LabelMap`

- **Files / Lines:**
  - `slicer/ImplantVN/ImplantVNLib/ui/sinus_panel.py:258` (`return mask`)
  - `tests/test_wave20_clinical_p1_abutment_stackable_sinus_gate.py:551` (`assert panel.clinician_sinus_mask() is lm`)
- **Failure Mechanism:** `clinician_sinus_mask()` returns the internal cached `LabelMap` directly rather than a fresh copy. Its backing NumPy arrays are writable (`Probe 3C: direct_return_aliased=True, data_writeable=True`). While `implant_edit.clinician_sinus_for()` defensively copies `data` and `affine` (`implant_edit.py:1120-1122`), any direct consumer of `panel.clinician_sinus_mask()` that mutates the returned mask in place silently corrupts `self._accepted_sinus[0]` for all future calls (including subsequent `clinician_sinus_for` reads).
- **Recommended Fix:** Return `LabelMap(np.array(mask.data, dtype=bool, copy=True), np.array(mask.affine, dtype=float, copy=True))` from `SinusPanel.clinician_sinus_mask()` (and update test line 551 to assert equality + `is not lm` / `not np.shares_memory(...)`).

---

### [P3] `measure_pose` Still Populates Stale AI Sinus Clearance Metrics When `clinician_sinus_error` Is Set

- **Files / Lines:**
  - `slicer/ImplantVN/ImplantVNLib/logic/implant_edit.py:1150-1157` (`edit_context_for_session`)
  - `slicer/ImplantVN/ImplantVNLib/logic/implant_edit.py:919-984` (`measure_pose`)
- **Failure Mechanism:** When a bundle already carries an AI `maxillary_sinus` mask and `clinician_sinus_for(session)` returns `(None, sinus_err)` (e.g., moved sinus seed), `edit_context_for_session` leaves the AI mask in `ctx.masks["maxillary_sinus"]` while setting `ctx.clinician_sinus_error = sinus_err`. `safety_report_blocker` (`implant_edit.py:1375-1382`) checks `clinician_sinus_error` first and blocks approval (so this is **not** a safety bypass), but `evaluate_pose(ctx, pose)` still computes and displays the stale AI sinus clearance value in `report.metrics` / `report.rows` instead of blanking sinus metrics to `None` / `UNKNOWN` as `_apply_clinician_canal` does (`implant_edit.py:1005-1008`).
- **Recommended Fix:** When `ctx.clinician_sinus_error is not None`, clear sinus clearance/collision metrics to `None` with `reasons[k] = ctx.clinician_sinus_error` in `measure_pose` (or drop `"maxillary_sinus"` from `cand_masks`) so UI rows never display a green/numeric AI sinus reading alongside an invalidated clinician sinus segmentation.

---

## 3. Clean-Pass Verification Notes (Fixes 1 & 2)

1. **`ivn/custom_abutment_qc.py` + `slicer/ImplantVN/ImplantVNLib/logic/custom_abutment_step.py` (Wave20 P1-3):**
   - Verified `CustomAbutmentSpec.indexing_radial_clearance_mm` defaults to `None`; engaging geometries fail closed to `UNKNOWN` + `("INDEXING_CLEARANCE_UNVERIFIED",)` (or `("NO_GINGIVAL_SURFACE_OVERLAP", "INDEXING_CLEARANCE_UNVERIFIED")` on incomplete gingival overlap; `"FAIL"` whenever any measured failure reason co-occurs).
   - Verified strict `spec` vs `qc` matching for `None` vs float in both `__post_init__`/`validate` and `_verify_and_serialize_site_qc`, and confirmed full monkeypatch immunity when `CustomAbutmentQC.validate` is bypassed.
2. **`ivn/stackable_guide_qc.py` + `slicer/ImplantVN/ImplantVNLib/logic/stackable_guide_step.py` (Wave20 SG-1):**
   - Verified analytical tilted circular platform highest-rim formula `(plane_point - c) . n - r * min(1.0, |a_hat x n|)` is cancellation-free, `SE(3)` 1000 mm invariant (`5.75e-14 mm`), invariant to `-a` and `±1e200` / `±1e-200` axis scaling, and matches dense 36,000-point disk sampling (`2.78e-09 mm`).
   - Verified strict both-or-neither validation, length matching, non-zero unit axis check, finite non-negative non-bool radius check, independent recomputation parity in `stackable_guide_step.py`, and rejection of forged `platform_rim_clearance_checked` / rim inputs even with `validate()` monkeypatched.
