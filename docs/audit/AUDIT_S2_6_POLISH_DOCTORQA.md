# AUDIT S2-6 — Polish: reg_panel bare-except fix, Demo+L8 Primary Stability QC unlock, doctor_qa_e2e DoD #7

- **Audited SHA:** `4b5b29f1` (`4b5b29f177cc4a26b20bea472824c8ed737ec2c9`, branch `team/S2-6-POLISH-DOCTORQA`, author: Gemini Helium XHigh)
- **Base `main` SHA:** `f5403e46`
- **Auditor:** `Claude Opus 5.5 High · max5x` (independent, cross-ecosystem Step 5)
- **Date:** 2026-12-19
- **Mode:** read-only code audit + independent `.venv` pytest + a truth-table probe I wrote myself. No code or tests were modified and nothing was committed.

## VERDICT: PASS

**P0: 0 | P1: 0 | P2: 1 | P3: 3**

---

## 1. SHA and file hygiene: PASS

- `HEAD` is `4b5b29f1`. There are 2 commits on top of `f5403e46` (`3d777da8`, `4b5b29f1`). The worktree was clean before the audit.
- `git diff --stat f5403e46..HEAD` touches **exactly the 4 allowed files**:
  `scripts/doctor_qa_e2e.py` (305 lines changed), `slicer/ImplantVN/ImplantVNLib/ui/implant_edit.py` (11), `slicer/ImplantVN/ImplantVNLib/ui/reg_panel.py` (8), `tests/test_v2_222_doctor_qa_e2e.py` (90). Total: 375 insertions and 39 deletions.
- The diff has **zero** edits to `tests/contracts/*` or `ivn/*`.
- Python 3.9 AST parsing and the rule against a broad `except Exception/BaseException/bare: pass` are now enforced statically on all 4 files (`tests/test_v2_222_doctor_qa_e2e.py::test_static_gates_ast39_rubric_and_gitignore`). That test passes. The only remaining `except ...: pass` in the touched files is the narrow `except (OSError, subprocess.SubprocessError): pass` in `_git_short_sha`. It predates this change and is narrow by design.

## 2. `implant_edit.py:_primary_stability_allowed` safety: PASS

`slicer/ImplantVN/ImplantVNLib/ui/implant_edit.py:727-739`. The new logic checks `mode != "clinician"` → False before it checks `preview_only`. When `preview_only` is set, it returns True only if `demo_mode and real_seed is not None`.

I wrote an independent truth-table probe that calls the real `ImplantEditPanel._primary_stability_allowed` with stub sessions, covering 16 combinations plus `editor=None`:

| layers.mode | editor | workflow | real_seed | allowed |
|---|---|---|---|---|
| any | `None` | any | any | **False** |
| clinician | edit (non-preview) | audit/demo | any | True (same as before) |
| clinician | **preview_only** | **audit** | None / set | **False** |
| clinician | **preview_only** | demo | **None** | **False** |
| clinician | preview_only | **demo** | **set** | **True** (new unlock) |
| patient_consultation | any | any | any | **False** (all 8 combinations) |

- **Audit `preview_only` is never unlocked.** `demo_mode` is a property (`shell_logic.py:416`, `workflow_mode == "demo"`), so audit mode is always `demo_mode=False`.
- **`patient_consultation` is never unlocked.** The mode check runs first.
- **Demo without `real_seed` is never unlocked.**
- **No ReviewGraph mutation.** The unlocked path only calls `evaluate_draft_primary_stability_qc(..., review_graph=live_rg)` (`logic/primary_stability_loading_step.py:1536`). That function's contract says it never mutates `review_graph`. It passes the graph through `primary_stability_loading_diagnostics`, which only calls `_validate_review_graph` (a read) at `:820-821`. The UI handler (`implant_edit.py:801-865`) writes only panel-local fields (`last_primary_stability_qc`, label). It does not touch `session.gate` or `plan_edit`. The editor stays `preview_only=True`, so `PlacementEditor` still refuses any commit (`logic/implant_edit.py:1674/1693/1764`).

## 3. `reg_panel.py` bare-except fixes: PASS

- `reg_panel.py:639-640` (`_invalidate_auto_job`) and `:767-768` (`dispose`) now log `_LOGGER.debug("...skipped (%s)", type(exc).__name__)`.
- Only the exception **class name** is logged. No `str(exc)`, path, case ID, or PHI is echoed, so this has zero PHI or host-path exposure.
- Behaviour is unchanged: the exception is still swallowed at teardown and cancel.
- `test_v2_166`: all tests pass (see §5).

## 4. `scripts/doctor_qa_e2e.py` safety and honesty: PASS (with P2/P3 notes)

- **Git SHA validation:** `_GIT_SHA_RE = r"[0-9a-fA-F]{4,40}"` is used with `fullmatch` after `strip()`, and `type(value) is str` is required (`:40`, `_validate_git_sha`). This rule is applied at all three points:
  - `build_slicer_env(git_sha=)`: an invalid value **pops** any inherited poisoned `IVN_DOCTOR_QA_GIT_SHA`.
  - `_resolve_runner_git_sha`: the env fallback is validated, otherwise the result is `"nogit"`.
  - `reconcile_host_telemetry(host_git_sha=)`: it only fills in `None`, `""` or `"nogit"`, and never overrides a valid child SHA.

  Injection inputs (`;`, `\n`, `$(id)`, 41 characters, 3 characters) are rejected, and the tests cover them. `strip()` only removes surrounding whitespace, so an embedded newline still fails `fullmatch`.
- **DoD #7 (`:1890-1980`):**
  - It uses `self.work_root / "dod7_roundtrip.ivnsess.json"`, where `work_root` comes from `tempfile.TemporaryDirectory` (`:1206-1207`) and is cleaned up in `run()`'s finally block. The suffix matches `SESSION_SUFFIX`, so `save_session` keeps the same path.
  - On any exception it fails closed: `dod7_ok=False`, and the QC record is `FAIL:<ExcClassName>`. The debug log carries the class name only, with no path or PHI.
  - The `finally` block unlinks the temp file and narrowly catches `OSError` with a debug log.
  - It verifies there is no auto-approval: `not gate.can_export_report()` and no step in 1..9 is in state `approved`.
  - Every API it calls exists: `session_panel.save/open`, `current_real_pose`, `PlacementEditor.set_platform/flush`, `gate.step_status/can_export_report`, `ImplantEditPanel.open_multi`.
- **No Qt/Slicer import at module load:** `test_phi_f06_auditor_benign_no_false_positives_and_no_qt_import` passes. `numpy` is imported lazily inside the in-Slicer branch.
- **Persona C undo in preview mode (`:2188-2270`):**
  - It reads the real `PlacementEditor._history` and requires `hist_len_before >= 2`.
  - The undo must actually change the pose relative to `edited_pose`.
  - `session.draft_implant_pose` must be synced to the editor pose.
  - Redo must **not** run. `trigger_session_action` returns True only when a target exists (`chairside_panel.py:724`).
  - The ReviewGraph snapshot (`len(log)` plus a map of `(state, version)` per artifact) must be identical before undo, after undo and after redo.

  These are honest checks on real behaviour, not tautologies. The audit (non-preview) branch keeps the original Undo×2/Redo×2 exact round-trip.
- **Step-7 S2-1 Demo check (`:1568-1590`):** after L8 confirmation it snapshots the ReviewGraph before and after `_click_step(7)`. In Demo it requires `editor.preview_only is True` and an unchanged graph.

## 5. Independent `.venv` verification

Environment: `/Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/pytest -o addopts="" -q -p no:cacheprovider` with `PYTHONPATH="$PWD:$PWD/slicer/ImplantVN:$PWD/scripts"`, `IMPLANTVN_DEMO_BUNDLE_DIR=.../implantvn/outputs/demo_bundles` (`real_lower`, `real_upper`, `r16`, `r46` present), and `LANG/LC_ALL=en_US.UTF-8`, `PYTHONUTF8=1`.

```
tests/test_v2_222_doctor_qa_e2e.py (standalone process)        8 passed in 1.06s
tests/test_v2_166_slicer_ui_governance_and_export_p0_hotfix.py
+ tests/test_v2_201_wire_primary_stability_loading_qc.py        77 passed in 39.11s
```

Probe: the `_primary_stability_allowed` truth table in §2 (17 cases) matches the specification.

**Verification level:** unit and mock tests plus a pure-logic probe. This audit did **not** run live 3D Slicer or `doctor_qa_e2e --live`. The Lead waived `S2-6_DONE.md`, and the live Slicer run on `real_lower`/`real_upper` is scheduled right after merge. The DoD #7 and Persona C in-Slicer branches have therefore been code-reviewed only, not executed.

---

## Findings

| ID | Sev | Location | Finding |
|---|---|---|---|
| F1 | **P2** | `slicer/ImplantVN/ImplantVNLib/ui/implant_edit.py:727-739`; `tests/test_v2_201_wire_primary_stability_loading_qc.py:992` | The new Demo+L8 `preview_only` unlock has **no dedicated unit test**. `test_v2_201` only asserts the old "preview_only → disabled" case, and that test still passes only because its stub session is not `demo_mode` with a `real_seed`. There is no regression test for positive (demo+seed+clinician → enabled) or negative (audit-preview / demo-no-seed / patient_consultation → disabled) cases, and none asserting that ReviewGraph is unchanged after `_on_evaluate_primary_stability` in Demo preview. My probe confirms the logic is correct today, but a later refactor could silently widen the gate. Recommend adding these cases in a follow-up WP. They cannot be added here because `test_v2_201` is outside S2-6's allowed file scope. |
| F2 | P3 | `scripts/doctor_qa_e2e.py:1585-1590` | `l8_seed_unlocked_editor` no longer asserts `not editor.preview_only` in **audit** mode (`demo_preview_ok` is True whenever `demo_mode` is False). This slightly weakens the audit-mode check: an audit run that left the editor in preview after L8 would still pass this key. It has no safety impact because the gate still blocks, but it reduces how much the QA can tell apart. Suggest `demo_preview_ok = editor.preview_only is (shell.session.demo_mode)` with the RG equality check kept. |
| F3 | P3 | `scripts/doctor_qa_e2e.py:1913` | DoD #7 runs `mrmlScene.Clear(0)` and reopens in the middle of Persona A. If the reopen fails, the check correctly fails closed, but the scene is left degraded for the Persona B/C checks that follow, which can cascade into secondary FAILs that hide the root cause. Suggest running DoD #7 last, or recording a `dod7_scene_restored` flag. |
| F4 | P3 | `scripts/doctor_qa_e2e.py:2205-2245` | Persona C preview undo accepts `undo_hits >= 1` out of 2 attempts and requires `not redo_ran`. If a future change adds Redo to `PlacementEditor` in preview mode, this check will flip to FAIL. That is intended, but it should be documented in `DOCTOR_QA_RUBRIC.md` so a later Redo feature does not get misread as a regression. |

## Reasoning summary

The scope is clean: 4 files, no contract or `ivn/` edits. The only change touching safety, `_primary_stability_allowed`, adds a single narrow branch (clinician + Demo + `real_seed` + `preview_only`). That branch reaches a read-only QC evaluator that contractually never mutates ReviewGraph, and the editor stays `preview_only` so commits remain blocked. Audit preview, patient_consultation and Demo without a seed are all still locked, as the probe confirmed. The bare-except fixes log only exception class names. The new SHA propagation strictly validates its input and rejects injection. DoD #7 and the Persona C undo checks verify real behaviour, fail closed, and clean up their temp files. All targeted tests pass. There are no P0 or P1 findings, so the verdict is **PASS**. The live Slicer run on `real_lower`/`real_upper` is still pending (Lead waiver, after merge).
