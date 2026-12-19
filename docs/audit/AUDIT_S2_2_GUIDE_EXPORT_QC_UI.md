# AUDIT — S2-2 Guide Multi-Sleeve/Window, Vendor Drill Kit & Package QC UI

- **Audited SHA:** `a3e93f69b4b64472bbef1de6c460e0b3e7bf9aac` (`team/S2-2-GUIDE-EXPORT-UI`)
- **Base `main`:** `f5403e46`
- **Auditor:** Claude Opus 5.5 High · max5x (independent Step 5 review, separate session)
- **Date:** 2026-12-19
- **Mode:** read-only code audit plus independent runtime probes. No code or tests were modified, and nothing was committed.

## VERDICT: PASS

**P0: 0 | P1: 0 | P2: 1 | P3: 4**

---

## 1. Scope & hygiene

| Check | Result |
|---|---|
| `git rev-parse HEAD` | `a3e93f69…` ✅ |
| `git diff --stat f5403e46..HEAD` | 4 files only: `logic/guide_export_step.py` (+454), `ui/guide_export_panel.py` (+1034), `ui/guide_window_panel.py` (+56), `tests/test_s2_2_guide_export_qc_ui.py` (+973) ✅ |
| Forbidden files (`ui/main_shell.py`, `ui/implant_edit.py`, `ui/multi_implant_panel.py`, `logic/chairside_export.py`, `tests/contracts/*`, `ivn/*`) | 0 edits ✅ |
| Python 3.9 AST (`ast.parse(feature_version=(3,9))` under `/usr/bin/python3` 3.9.6) | 4/4 clean ✅ (`list[...]`/`dict[...]` appear only as local-variable annotations, which are not evaluated, and the files use `from __future__ import annotations`) |
| Bare `except …: pass` | 0 in the diff (grep). The repo-wide AST scanner in `test_v2_166` flags only the pre-existing `reg_panel.py:639` ✅ |

## 2. Opus §C.1 — CS-2 multi-sleeve fail-closed guard ✅

- `guide_export_panel.py:1152` `_require_multi_sleeve_allowed` raises `WorkflowGateError(MULTI_SLEEVE_CS2_BLOCK_MSG)` (= `"BLOCKED: trụ phụ chưa được duyệt Bước 8"`) when `approval_required(session)` is true and `_has_multi_sleeve()` is true.
- `_has_multi_sleeve` (`:1140`) **fails closed**. It returns true when there are more than one raw draft, and also when plan extraction raises on a malformed draft. A single draft that duplicates the primary pose is de-duplicated, so the guide has one sleeve and the build is allowed.
- The guard runs **before** mesh/CAD work, and again after the folder dialog, on every entry point:
  - `_export_from_pose`
  - `start_package` (×3)
  - `_finish_package.check()` (`:2641`, runs inside `Package.publish` before **and** after PDF render)
  - `_on_export` (top, plus the manual path)
  - `_on_preview`, plus `_finish_preview`
  - `GuideWindowPanel._require_window_gate` (`guide_window_panel.py:381`)
- Multi-sleeve output is stamped `secondary_implants_unapproved: True`:
  - In `metadata.json`, via an atomic tmp→replace and a symlink refusal (`guide_export_step.py:985`, `:1157`).
  - In the preview result.
  - `validate_package` still requires `status == "ESTIMATED"`, `approval_implied is False` and `review_status == "draft"`.
- Drafts are read defensively via `getattr(session, "multi_implant_drafts", ())` (`:1127`). `str`/`bytes`/`dict` and non-iterables are rejected.
- Window drafts come from `GuideWindowPanel.active_window_drafts()` as deep copies. `_auto_mode()` is untouched. Both the secondary-draft key and the window key are folded into `_export_key()` (`:2258`), so any change bumps `_revision`.

## 3. Opus §C.2 — Async auto `_on_export` via `start_package` ✅

- In auto mode, `_on_export` calls `self.start_package(actor, require_preview=False)` (`:2716`).
- The worker writes only into `Package.folder`, a private `.ivn-export-*` staging directory. `Package.publish` runs `check()`, which re-runs:
  - the multi-sleeve guard
  - `require_export`
  - `require_plan_matches_approved`
  - the `(_revision, _export_key())` comparison

  It does this on the UI thread **before** the `rename` to the destination. If `check()` fails, the staging directory is discarded.
- Manual (non-auto) `_on_export` stays synchronous. `_executor.submit` is never reached on that path, which the S2-2 test pins with a `Mock(side_effect=AssertionError)`. `test_v2_195` (incl. 928-971) and `test_v2_40` (incl. :116) are green.

## 4. Opus §C.3 — Vendor drill kit in Audit/Clinic ✅

- `_drill_available()` (`:526`): demo mode on a non-clinic case keeps the old sim-K rule. Otherwise availability = `_clinician_allowed() and _verified_vendor_drill_sequence() is not None`.
- `_verified_vendor_drill_sequence` (`:503`) returns `None` when any of these hold:
  - the provider raises
  - the result is not a `DrillingSequence`
  - `is_simulated_kit(kit)` is true
  - `validate()` fails

  So sim-K can **never** count as a vendor kit.
- `_refresh_drill` (`:594`): when `approval_required`, the only outcomes are the vendor read-only table or `MISSING_KIT`. There is no sim-K fallback.
  - The read-only table keeps `panel.sequence`/`_opening` at `None`, so no collar simulation runs (§D trim).
  - The sim-K combo box is hidden, and the warning text switches to the vendor wording.
- `GuideWindowPanel` drill-stop preview is blocked when `approval_required` (`guide_window_panel.py:502`).
- `test_v2_43:138` is green.

## 5. Opus §C.4 — Wave 25/26 QC diagnostics ✅

- The worker helpers (`_compute_*_qc_worker`) are static, always pass `review_graph=None`, and return `(err, bundle)` tuples.
- The `last_*_diagnostics` dicts are assigned **only** inside `_apply_*_qc_outcome`. Those are called only from `_finish_preview` (`:2538`) and `_finish_package` (`:2678`), both of which run on the UI thread from a QTimer.
- The dicts hold only `str`/`bool`/`int`/finite-`float`/`None`/`list[str]` values (`_clean_plain_float`, `_clean_reason_list`). The S2-2 test passes them through `case_qc_dashboard._audit_input_tree`.
- `refresh()` clears all four dicts whenever `_export_key()` changes (`:2304`). They are also cleared by `_reset`, `_clear_preview`, and a failed package.
- `#210`/`#211` banners show only on `FAIL`. `UNKNOWN`, `PASS` and `QC_UNAVAILABLE` clear and hide them.

## 6. Independent runtime verification

Environment: `.venv/bin/pytest -o addopts="" -q -p no:cacheprovider`, `PYTHONPATH=$PWD:$PWD/slicer/ImplantVN:$PWD/scripts`, `IVN_EXTERNAL_SAMPLES_DIR` set, UTF-8 env, serial (no `-n`).

| Run | Result |
|---|---|
| `test_s2_2_guide_export_qc_ui.py` + `test_v2_40` + `test_v2_43` + `test_v2_195` | **76 passed, 3 skipped** (440 s). The 3 skips are the VTK/PythonSlicer cases (`real_lower`, `real_upper`, 0.23 mm package). They are covered by the Lead-reported 8/8 PythonSlicer run, which this audit did not re-run (per brief). |
| `test_v2_42` window drill-stop, `test_v2_61` window CS-2 gate, `test_v2_65`, `test_v2_74`, `test_audit_v217`, `test_audit_v220`, `test_v2_166` | **192 passed, 1 failed**. The failure is the pre-existing `test_v2_166::…zero_bare_except_pass`, which flags `reg_panel.py:639` (untouched; fails on base `f5403e46`; fixed on main in S2-6). |
| `test_v2_33_guide_insertion_drill_ui.py` | Does not exist in this tree. The closest drill/insertion coverage (`test_v2_42`, `test_v2_43`, `test_v2_65`, `test_v2_74`) was run instead. |

**Adversarial probes**: written by the auditor, kept outside the repo in `/tmp/s22probe/test_probe_s22.py`. **8/8 PASS.**

| # | Probe | Result |
|---|---|---|
| A | Audit mode + **one** draft at a different pose (the S2-2 test covers only 2 drafts) → `start_package`, `_on_export` and `_on_preview` each raise the CS-2 message | 0 files in the output dir ✅ |
| B | Audit mode + one draft identical to the primary pose → `_has_multi_sleeve()` is False (de-dup, single sleeve) | ✅ |
| C | Audit mode + malformed draft pose → `_has_multi_sleeve()` is True, and the guard raises (fail closed) | ✅ |
| D | Audit mode, single sleeve at submit. A secondary draft is injected while the worker runs, then `_finish_package` → `last_result is None`, 0 `ImplantVN-research-*` dirs, and the status shows "trụ phụ". `require_export` and `require_plan_matches_approved` were stubbed only to isolate the guard, because the synthetic case lacks the local unlock/price files. | ✅ |
| D2 | Demo mode, same mid-flight draft injection → rejected by the `_export_key` TOCTOU check, 0 published dirs | ✅ |
| E | Audit mode; the provider raises, returns `"sim-K"`, or returns a duck-typed object → `MISSING_KIT` each time, and the warning never mentions sim-K/V2-03. An expanded `_refresh_drill` never sets `sequence`. | ✅ |
| F | `#210`/`#211`: `UNKNOWN`, `PASS` and `QC_UNAVAILABLE` keep the banner silent; `FAIL` shows it. The FAIL dicts pass `json.dumps(allow_nan=False)`. A change to `multi_implant_drafts` (export key) clears all four dicts and hides both banners. | ✅ |
| G | `stamp_secondary_implants_unapproved` writes `secondary_implants_unapproved: true` to disk, keeps `status: ESTIMATED`, and leaves no `.tmp` file | ✅ |

## 7. Findings

### P2-1 — Unsourced nominal stack-up tolerances in the #213 adapter input
`slicer/ImplantVN/ImplantVNLib/logic/guide_export_step.py:1043-1061`

`build_irrigation_site_stackups` hard-codes these values in code, with no `config/presets/` source or `preset_source` label:
- `guide_seating_axial_tol_mm=0.20`
- `sleeve_bonding_axial_tol_mm=0.10`
- `key_and_stop_machining_tol_mm=0.10`
- `sleeve_radial_play_mm=0.02`
- `planned_apical_vital_clearance_mm=2.0`
- bevel `0.5`
- fallback depth `10.0`

`planned_apical_vital_clearance_mm` in particular is a placeholder, not the plan's measured canal or sinus clearance.

**Mitigation, which keeps this out of P1:** the call always passes `kit_stackup_verified=False` (`guide_export_panel.py:1625`). The step module then downgrades any upstream `PASS` to `UNKNOWN`, so these values **cannot produce a false PASS**. The result is advisory only, stamped `ESTIMATED` / `draft_ai`, and is not an export gate. A spurious `FAIL` status line is possible.

**Fix (follow-up WP):** move the values to a labelled preset (`preset_source="bsr_observed"`/`ESTIMATED`). Feed the real per-site vital clearance from the decision/canal report, or pass `None` → `UNKNOWN`.

### P3-1 — Synchronous fallback for auto `_on_export`
`guide_export_panel.py:2721`

When `_executor` or `_package_timer` is missing, auto `_on_export` falls back to the synchronous `_export_from_pose`, which publishes straight to the output dir.

In production `__init__` always creates both, and the sync path runs every gate on the UI thread before writing, so nothing is published from a worker. This is a latent second path only. Consider raising instead of falling back once the legacy test harnesses are updated.

### P3-2 — `require_preview=False` relaxes the demo-mode preview check for auto `_on_export`
`guide_export_panel.py:2716`

Before S2-2, auto `_on_export` (via the sync `_export_from_pose`) also had no "preview first" rule, so this is parity rather than a regression. It applies only in demo mode, where `approval_required` is False.

### P3-3 — Guide panel ignores the drafts' bundle-ownership token
`guide_export_panel.py:1127`

`_raw_multi_implant_drafts` does not check `session._multi_implant_drafts_bundle`/`_multi_implant_drafts_token` against the current bundle. `ImplantEditPanel` clears drafts on a bundle change, and in Audit/Clinic stale drafts only cause a fail-closed block. In demo mode, stale drafts from a previous case could in theory add a wrong secondary sleeve to a RESEARCH-ONLY guide.

**Suggestion:** compare the token, as `implant_edit.py:113-128` does.

### P3-4 — `GuideWindowPanel._changed` fallback has no exception guard
`guide_window_panel.py:218`

The `else` branch calls `provider()` and `guide.refresh()` without the `try/except` used in `_sync_guide_peer`. That path is reached only when `on_change is None`. Cosmetic robustness issue only.

## 8. Pass/fail reasoning

All four Opus §C safety overrides (C.1 CS-2 multi-sleeve block, C.2 staged async publish with UI-thread re-check, C.3 vendor-only kit outside demo, C.4 UI-thread plain diagnostics with FAIL-only banners and key-change clearing) are present in code, pinned by the WP tests, and confirmed by independent adversarial probes. Those probes include the single-distinct-draft and mid-flight-injection cases that the WP's own tests do not cover.

The file scope is exactly the four allowed files. Py3.9 AST is clean, and there are no bare `except: pass`. All targeted regression suites are green except the documented pre-existing `reg_panel.py:639` failure.

No finding creates a false PASS, an unapproved export, or a worker-side publish. **VERDICT: PASS (0/0/1/4).**

The real-case dual-runtime evidence (`PythonSlicer` 3.9.10 on `real_lower`/`real_upper` plus the 0.23 mm package) was **not re-run** by this auditor, per the brief. The Lead records it post-merge via `record_evidence.py`.
