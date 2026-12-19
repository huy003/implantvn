VERDICT: PASS — 0 P0 · 0 P1 · 0 P2 · 0 P3

# Independent Cross-Ecosystem Audit — Cluster F AI Implant Suite

- Target: `fc394179dd1c5a5f73ca4fdc844ac382e6a606ae` (HEAD matched exactly)
- Scope: seven AI/BSR engines, integrated pipeline, Slicer `AIStudioPanel`, and the nine named Cluster F test files.
- Worktree was clean before this report. No source or test files were changed.

## Gate results

| Check | Result | Evidence |
|---|---|---|
| Exact revision | PASS | `git rev-parse HEAD` = `fc394179dd1c5a5f73ca4fdc844ac382e6a606ae`. |
| Contract tests unchanged | PASS | `git diff fc394179^ fc394179 -- tests/contracts` returned no paths. |
| Clean-room artifact scan | PASS | No tracked executable/model/archive binaries (`.exe`, `.dll`, `.7z`, `.onnx`, `.pt`, etc.); no copied raw pseudocode or GPL code markers in the scoped source/tests. BSR was not executed or imported. Preset provenance references are retained as labeled JSON metadata. |
| Python 3.9 syntax | PASS | `ast.parse(..., feature_version=(3, 9))` succeeded for all nine scoped source files (seven engines, pipeline, UI panel). |
| Bare `except:` | PASS | No bare handlers in the nine scoped source files. |
| Draft/approval safety | PASS for the scoped APIs | Proposal records enforce draft/estimated and doctor-confirmation flags; the panel requires a feasible selected proposal plus explicit confirmation before calling its injected apply callback. The copilot is advisory and has PHI/F06/approval output guards. The pipeline marks outputs draft and does not mutate `ReviewGraph`. See the UI integration blocker below. |
| Preset provenance | PASS | Loaders fail closed on missing/malformed files or invalid provenance/doctor-confirmation metadata. `sinus_bsr_observed.json` is explicitly labeled `ivn_synthetic_check`; loaders preserve that label instead of asserting BSR support. |
| Cluster F pytest suite | PASS | `../V2-08/.venv/bin/python -m pytest -o addopts='' -q` on the nine named files: **255 passed, 6 skipped in 624.75s**. No `-n auto` used. `ivn.__file__` resolved to this audit worktree. The system `python3` attempt could not collect because its environment lacks `pydicom`; rerunning with the shared project venv collected and passed. |
| Portability scanner | PASS | `python3 scripts/check_portability.py`: `OK: 0 portability violations found.` |
| BlueSky sample Slicer workflow | PASS (limited) | With `LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1` and the local demo bundle directory, `scripts/slicer_real_sample_check.py` emitted `[REAL] PASS` for `real_lower` and `real_upper`. This validates loading and workflow locks in actual Slicer. It does not exercise the disconnected AI Studio panel. |

## Findings

### P1-1 — AI Studio panel is not connected to the Slicer extension

`AIStudioPanel` is defined as a standalone widget with injected callbacks in `slicer/ImplantVN/ImplantVNLib/ui/ai_studio_panel.py:680-720`. The extension UI package exports only `ImplantVNShellView` in `slicer/ImplantVN/ImplantVNLib/ui/__init__.py:1-6`, and `main_shell.py` imports other panels but never `AIStudioPanel`. A repository-wide search finds references only in the panel module and its headless test. Consequently, the panel is not constructed in the shipped Slicer shell, none of its proposal/pipeline callbacks are wired, and clinicians cannot reach its guarded proposal flow in the actual application. The mock-Qt tests establish standalone behavior but do not establish an end-to-end Slicer UI path.

This blocks Cluster F’s required AI proposal → mathematical QC → clinician decision flow in the main Slicer path. The real-case Slicer smoke passed for the existing shell workflow, but could not cover this panel because it is absent from that shell. Integrate and wire the panel in the Slicer extension, then run its connected flow on both local sample cases before closing this finding.

## Cross-ecosystem review notes

- BSR evidence was checked read-only across `x/kb/findings/R_I_ai_placement_L3.md`, `R_A_autoplacement_L3.md`, `R_G_prosthetic_L3.md`; metadata rows for the cited functions in `x/tech/functions.sqlite`; `x/tools/output/` inventory; and the model manifest in `01_Original_Archive-004.7z`. The encrypted model weights were not extracted or executed.
- Direct OSS source review included `Dental-CBCT-Viewer/src/core/toothSetup.ts`, `archDetect.ts`, and `guideValidate.ts`; `dentistry-implant-planner/dentistry/plan_safety.py`; `CrownBench/evaluators.py`; and DentCraft mesh topology/fill sources. These provide useful proposal and QC comparisons, while the BSR AI model has no clean-room OSS equivalent; no GPL implementation was copied into the scoped code.
- The reported verification level is synthetic suite coverage plus actual Slicer loading/lock checks on both bundled sample cases. No clinical acceptance or workstation sign-off is claimed.

## R2 Delta Re-Audit (`fc394179..afacac3b`)

R2 VERDICT: PASS — 0 P0 · 0 P1 · 0 P2 · 0 P3. R1 P1-1 is closed by this delta.

- Revision and contracts: `HEAD` = `afacac3ba85660f534f8c64a48c4607c3e1dd45d`; `git diff fc394179..afacac3b -- tests/contracts` is empty.
- Static checks: Python 3.9 AST parse passed for the seven scoped engines, pipeline, `ai_studio_panel.py`, and `main_shell.py` (10 files); no bare `except:` found.
- Shell wiring: `ui/__init__.py` exports `AIStudioPanel`; `main_shell.py` adds `Quy trình` at index 0, `Kiểm định / Audit` at index 1, and `AI Đề xuất (Nháp)` at index 2, wiring all proposal and QC callbacks.
- Case reset: `_before_case_change`, bundle-identity refresh, and scene close call `reset_case_state()`. The reset cancels pending work and clears registration, site, extraction, bone, wax-up, proposal, and cross-section state.
- Governance: applying requires a feasible selected draft and explicit confirmation. The shell callback rejects blocked, non-clinician, clinic-case, or non-demo contexts and writes only `draft_implant_pose`; it does not change `real_seed`, `real_decision_pose`, or `ReviewGraph`. All-on-X remains read-only. Step approval continues through the existing gated clinician workflow; no AI approval or CS-2 bypass was found. The new integration test snapshots `ReviewGraph`, verifies it stays unchanged after apply, and verifies intake blocking disables/fails closed.
- Requested test filenames: the six paths in the R2 command are absent from the `afacac3b` tree, so that exact command returned exit 4 before collection (`file or directory not found`). The current names are `test_s3_ai_4_implant_proposer.py` through `test_s3_ai_9_allonx_optimizer.py`, plus `test_s3_ux_2_ai_studio_panel.py`. Running those seven available suites yielded **228 passed, 6 skipped in 109.22s**. The delta's `tests/test_cluster_f_ai_implant_pipeline.py` integration suite yielded **16 passed in 55.01s**. Both were run serially without `-n auto`; the environment resolved `ivn` from this audit worktree.
- `scripts/check_portability.py`: `OK: 0 portability violations found.`
- `scripts/check_windows_readiness.py --strict`: `359 files, 0 findings`.
- Current-revision Slicer sample workflow: with `LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1`, `scripts/slicer_real_sample_check.py` emitted `[REAL] PASS` for both `real_lower` and `real_upper`. The Slicer shell, including construction of the newly mounted panel, initialized and completed the sample loading/lock workflow. This is technical sample validation, not clinical acceptance.

