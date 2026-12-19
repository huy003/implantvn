# AUDIT — S2-3 Dashboard Mount + `.ivnsess.json` v2 + Vision QA Chrome/Layout (R2 delta re-audit)

- **Audited SHA:** `548b730916cfa196a027d87a1ac2cf25a242ae07` (`team/S2-3-DASHBOARD-SESSION-UI`, R2; delta `e382fabd..548b7309`)
- **Base `main`:** `20764374`
- **Auditor:** Claude Opus 5.5 High · gpro2 (independent, read-only; no code or test edits, no commit)
- **Date:** 2026-12-19
- **Previous round:** R1 @ `e382fabd`, FAIL (P0 0 | P1 1 | P2 3 | P3 4)

## VERDICT: PASS

**P0: 0 | P1: 0 | P2: 0 | P3: 1**

Every R1 P1, P2 and P3 finding is closed or waived. One new informational P3 is recorded below.

---

## Delta hygiene
- **Files changed `e382fabd..548b7309`:** 5, all inside the 10-file allowlist: `session_state.py`, `case_qc_dashboard.py`, `main_shell.py`, `session_panel.py`, and the S2-3 test file. The cumulative diff against `20764374` is still exactly the 10 allowed files.
- **Protected paths:** no edits to `tests/contracts/`, `ivn/` or `workflow_gate.py`.
- **Python 3.9:** `ast.parse(feature_version=(3,9))` succeeds on all 10 files.
- **`except …: pass`:** none introduced by S2-3. Two remain in the touched files (`case_qc_dashboard.py:717-718`, `session_adapter.py:695-696`), but `git blame` places both in pre-S2-3 commits (`cfec2c72`, `1341e6cc`).

## R1 finding closure

| R1 finding | R2 fix | Verification | Status |
|---|---|---|---|
| **P1-1:** forged `implant_pose` derived on REAL / CLINIC | `session_state.py:806-852`: returns `None` early for any `data_kind != "SYNTHETIC_PHANTOM"`, for `bundle is None`, and when `selected_implant` is missing. Derives only if the gate is clean, `implant_candidates` was never edited, and the pose matches `bundle.selected_implant` (`same_as`) | Auditor probe `probe_r2.py`: 16/16 REAL / CLINIC (mandible + maxilla) × bundle variants (`None`, `{}`, `selected_implant`=forged, `selected_implant`=true) all give `None`. Phantom: forged pose gives `None`, matching pose is derived, demo gives `None`. End-to-end probe on real bundles (`sample:real_lower` / `sample:real_upper` → `load_session_bundle` → `restore_shell_session`) with forged pose and re-hashed SHA: `real_decision_pose=None`, `_decision_inputs=None`. New tests `test_p1_1_forged_pose_never_derived_on_real_bundles[real_lower\|real_upper]` and `..._on_clinic_case` are green | **CLOSED** |
| **P2-1:** unrecognized or missing statuses dropped, giving PASS / `READY_VERIFIED` | `_normalize_live_status` now returns `"UNKNOWN"` instead of `None`. The `continue` is removed. Any UNKNOWN overall result swaps out `READY_VERIFIED` for the domain's unknown code | Probe: `[PASS, NOT_EVALUATED \| ESTIMATED \| WARNING \| {"passed": None} \| {}]` all aggregate to `UNKNOWN` with no `READY_VERIFIED` (5/5). New test `test_p2_1_*` (parametrized) is green | **CLOSED** |
| **P2-2:** collector called `session.plan_safety_blocker()` on every refresh | The `plan_safety_blocker` block is removed from `collect_live_case_qc_inputs`. The domain-4 FAIL signal now comes only from the cached `implant_edit_panel.editor.last_report.verdict == "FAIL"`. When no live diagnostics exist, the collector always sets `implant_bone_qc` (real case with no pose → `UNKNOWN/POSE_MISSING`; otherwise `UNKNOWN/DOCTOR_CONFIRMATION_PENDING`, or the phantom branch, see P3-N1). That means the pre-existing builder fallback at `case_qc_dashboard.py:~1786` (which calls `plan_safety_blocker`) is no longer reached from the live dashboard, except on intake-blocked cases, which take the `BLOCKED` branch before it | Probe with a spy session: `plan_safety_blocker` call count is **0**, both with and without stability diagnostics. The R1 spy probe also shows the session attributes read are only `demo_bundle` and `registration_qc` (no setters). ReviewGraph snapshot is unchanged. New test `test_p2_2_*` is green | **CLOSED** |
| **P2-3:** visible-mesh refit only on the clinic path | `main_shell.py:1420-1430` `_on_load_demo`: after `demo_loader(key)`, calls `fit_views(scene.volume_node, _visible_fit_meshes(scene))`, which overrides the all-mesh `ImplantVN.py:fitViews` on the sample path | Code read plus new test `test_p2_3_demo_load_refits_views_with_visible_registered_meshes_only` green. Visual confirmation in a Slicer GUI is still pending (no Slicer on this host) | **CLOSED** (code level) |
| **P3-1:** 2× `except CaseQcDashboardError: pass` | Both replaced by `_LOGGER.debug(...)` with the exception type only (no path echo) | AST and grep scan | **CLOSED** |
| **P3-2:** off-step bone opacity 0.95 vs `LayerSpec` 0.45 | `_DEFAULT_BONE_OPACITY = 0.45` (`main_shell.py:285`); still 0.40 on Steps 3 and 7 | New test `test_p3_2_bone_opacity_defaults_match_layer_spec_and_p3_4_*` green | **CLOSED** |
| **P3-3:** missing `S2-3_DONE.md` / WP-gate FAIL | — | **WAIVED** by the Lead for Stage 2 WPs (Lead records dual-runtime `record_evidence.py` + `HANDOFF_CHECKPOINT.md` + `.bundle` after merge) | **WAIVED** |
| **P3-4:** `_run` hid `WorkflowGateError` text | `session_panel.py:288-300` adds `except WorkflowGateError` → `_status(_sanitize_ui_status_text(str(exc)))`, placed before the generic `Exception` branch. `SessionStateError(ValueError)` and `WorkflowGateError(ReviewError)` are separate hierarchies, so ordering is not an issue | Same new P3 test green | **CLOSED** |

## New observation (R2)

### P3-N1 — phantom domain-4 can show `PASS/READY_VERIFIED` without a cached safety report (informational)
- **Where:** `case_qc_dashboard.py:~2128-2134`.
- **What:** for non-real (synthetic phantom) bundles with no live implant diagnostics, `implant_bone_qc` is set to `PASS/READY_VERIFIED` purely because Steps 5 and 7 are approved. Nothing is measured on refresh.
- **Why it is only P3:**
  - It affects synthetic data only. Real and clinic cases stay `UNKNOWN`.
  - A Step 7 approval already requires `approval_blocker` / `plan_safety_blocker` to pass at approval time.
  - Pose edits after approval invalidate the gate.
- **Suggested polish:** use a reason code such as `APPROVED_STEP_GATE` instead of `READY_VERIFIED` to make the provenance honest. Does not block merge.

## Runtime verification (R2, `.venv`, `PYTHONPATH=$PWD:$PWD/slicer/ImplantVN`, `IMPLANTVN_DEMO_BUNDLE_DIR` set, UTF-8 env)
- `pytest -o addopts="" -q` on `test_s2_3_dashboard_and_session_roundtrip.py`, `test_v2_31_session_roundtrip.py`, `test_v2_78*`, `test_v2_79*` and `test_v2_153*`: **345 passed, 0 failed, 0 skipped**. The real bundles were present, so the real-bundle tests ran.
- `probe_r2.py` (P1-1 / P2-1 / P2-2 adversarial checks): **28 PASS, 0 FAIL**.
- R1 adversarial probe re-run (C.5 / C.7 / C.8 / C.9 / C.10): **52/52 PASS**. The 3 R1 C.7 failures are now fixed.
- Real-bundle end-to-end forged-pose probe (`real_lower`, `real_upper`): **forged pose not derived** on both.
- **Verification level:** synthetic tests plus local `real_lower` / `real_upper` bundle checks in host Python. **No** PythonSlicer GUI run (Slicer is not installed on this host). **No** clinical acceptance.

## Carried-forward R1 verifications (unchanged by the delta)
- **C.5:** strict v1/v2 key sets.
- **C.6:** approval invalidation for the 4 new fields.
- **C.8:** `workflow_mode` allow-list and restore ordering; a restored demo session never unlocks Audit/Clinic export.
- **C.9:** `sample:` refs only through `real_bundle_dir()` with a manifest SHA match, and no host path in errors.
- **C.10:** dashboard mount and dispose, no MRML observers, no ReviewGraph mutation.
- **Cross-WP hooks:** S2-X1..X4.
- **Vision QA P0:** gate-note and catalog-path text fixes.

All still PASS. Pre-existing and not counted: `test_v2_222` is order-dependent when run in one process after any test that imports `ImplantVNLib.ui`, and it reproduces the same way on base.

## Reasoning
There are 0 P0 and 0 P1, so the verdict is **PASS**. The R1 decision-pose forgery surface is closed fail-closed for REAL and CLINIC data and for `bundle=None`, with real-bundle and clinic regression tests added. The R1 P2 dashboard honesty and performance issues and the camera-fit issue are fixed, and the remaining P3 is informational. Recommended before merge: the Lead's dual-runtime PythonSlicer evidence on `real_lower` and `real_upper`, per the waiver.
