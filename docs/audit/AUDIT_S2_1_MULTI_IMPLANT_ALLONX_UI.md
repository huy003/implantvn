# AUDIT S2-1: Multi-Implant & All-on-X Chairside UI + Demo Step 7 Fix + 2D MPR Projection (R2)

- **Audited SHA:** `ec3d9dd1` (`team/S2-1-MULTI-ALLONX-UI`, R2). The R1 audit was at `5be34a3c`; the delta is `5be34a3c..ec3d9dd1`, one commit touching 4 files.
- **Base `main` SHA:** `20764374`
- **Auditor:** `Claude Opus 5.5 High · gpro2` (independent cross-ecosystem Step 5 audit, read-only; no code/test edits, no commit)
- **Date:** 2026-12-19

## VERDICT: PASS

**Severity tally (R2): `P0: 0 | P1: 0 | P2: 0 | P3: 3`**
- R1 was `P0: 0 | P1: 1 | P2: 5 | P3: 4`.
- R2 closes P1-1, P2-1 to P2-4, P3-1 and P3-4.
- P2-5 (DONE file) is **waived by the Lead for Stage 2 WPs**. The Lead records dual-runtime `record_evidence.py`, `HANDOFF_CHECKPOINT.md` and `.bundle` after merge.

Verification tier: **synthetic + 2 local BlueSky sample bundles (`real_lower`, `real_upper`) loaded through `.venv` pytest**. This is not a PythonSlicer GUI run (there is no Slicer.app in the audit sandbox; the Lead's post-merge dual-runtime evidence covers it). It is not a clinical validation.

---

## R2 closure verification

| R1 finding | R2 change | Status |
|---|---|---|
| **P1-1** Drafts leak from one case into the next | `bundle_drafts_token()` (`implant_edit.py:54-62`). `_clear_stale_session_drafts_for_bundle()` (`implant_edit.py:112-128`) runs at the start of both `_ensure_editor` and `_refresh_multi`, and clears on a bundle change, `bundle is None` (close_case), or an owner/token mismatch. The `MultiImplantPanel.__init__` restore now needs `session._multi_implant_drafts_bundle is self.bundle` **and** a matching token, and otherwise fails closed to `()` (`multi_implant_panel.py:441-455`). `_sync_session_drafts` and `restore_multi_implant_drafts` write the binding. `shell_logic.py` is not edited. | ✅ **CLOSED.** My R1 repro (probe I: real `ShellSession.load_demo_bundle` swap) now **passes**. New probe J (close_case → load another case) passes. The WP test `test_p1_1_…` (`tests/test_s2_1_…:1099`) covers A→B→C on a real ShellSession, including a forced stale attribute. |
| **P2-1** Rebind on any editor change | `_refresh_multi` now disposes whenever `panel.editor is not self.editor` (`implant_edit.py:395-398`). The rebind happens only in `_ensure_editor` when `demo_step_return` holds: the flag was set at step leave, plus preview, Demo, same bundle, same `real_seed`, `_preview_mode_ref is True`, and the case still alive (`:544-557`, `:589-592`). `rebind_editor` also rejects non-preview, non-Demo or bundle-mismatch cases (`multi_implant_panel.py:511-518`). | ✅ **CLOSED.** Probe G: an L8 re-seed now **disposes** (`REBIND_AFTER_RESEED False True None`), and a plain Demo step return (7→6→7) still keeps the sites. The WP test `test_p2_1_…` covers the Audit `plan_edit` rebuild → dispose. |
| **P2-2** `except Exception: pass` | Now logs `type(exc).__name__` (no path in the message), and the fallback is tagged `preset_source="ivn_default"` with per-field `ivn_default` (`multi_implant_step.py:276-341`). | ✅ **CLOSED.** AST scan: zero bare except-pass in all 4 changed files. Probe (corrupt JSON) → `ivn_default` plus a `JSONDecodeError` warning. |
| **P2-3** Source mislabelled | `value_sources` per field: 6 × `ivn_bench_v2_21` and 2 × `bsr_observed` (`sleeve`, `budget`). A `source_mapping` documents `guide.tube_gap_g_mm (GuideTubeDistance)` → sleeve and `guide.offset_mm (SurgicalGuideOffset)` → budget. | ✅ **CLOSED** (the mapping is now explicit and honest) |
| **P2-4** No analytic tests | New WP tests: `test_p2_4_analytic_auto_insertion_frame` (`:1250`), `test_p2_4_check_common_path_extended_parity_with_unmodified_core` (`:1283`), `test_p2_4_…_n8_collision_n9_reject_and_cancel` (`:1322`). | ✅ **CLOSED.** My probes E/F/F2 (parity for n=2/3/4/6 × both real bundles, collision at n=8) also pass. |
| **P2-5** DONE/gate evidence | Waived by the Lead for Stage 2. | ⚪ **WAIVED** |
| **P3-1** Deprecated API used first | A single shared `set_mpr_projection_visible()` (`implant_edit.py:65-78`) tries `SetVisibility2D` first and falls back to `SetSliceIntersectionVisibility`. The panel delegates to it (`multi_implant_panel.py:56-57`). | ✅ **CLOSED** |
| **P3-4** Dead code / tuple pose / weak test | `same_case_context` removed. A raw tuple pose → `ValueError("Pose đa-implant phải là EditPose hợp lệ")` (`implant_edit.py:458-463`). | ✅ **CLOSED** (probe J and WP test `:1156`) |

## Remaining findings (non-blocking)
- **P3-2 (carried over, outside S2-1's file scope):** a draft drag in Demo+L8 is stored in `draft_implant_pose`, but `ShellSession.current_real_pose()` (`shell_logic.py:686-694`) returns `real_seed`. The 3D draft and the Step 8/9 CAD can show different poses. The Step 7 info text still says to confirm L8 at Step 5. Hand to S2-3.
- **P3-3 (carried over):** any dispose within the same case (patient-consultation toggle, mode switch) clears `session.multi_implant_drafts` through `_clear_rows → _sync_session_drafts`. Probe H: `RESTORED_FROM_SESSION ()`.
- **P3-5 (new, for S2-3 integration):**
  - `session._multi_implant_drafts_bundle` holds a strong reference to the last bundle (its CBCT arrays) until the next `ImplantEditPanel` refresh.
  - S2-3's session restore must use `ImplantEditPanel.restore_multi_implant_drafts()` (which writes the binding) or set the owner/token. A direct `session.multi_implant_drafts = …` from another bundle context is discarded by design (fail-closed).

## Hygiene (R2)
- `git diff --stat 20764374..HEAD`: still exactly the 7 allowed files. `ivn/`, `tests/contracts/`, `shell_logic.py` and `logic/implant_edit.py` are untouched (`git diff --quiet` → `PROTECTED_UNTOUCHED`).
- Python 3.9 AST (`feature_version=(3,9)`) is clean on all S2-1 files, with zero bare `except …: pass`.

## R2 runtime verification log
Environment: `/Users/dinhphuhuy/Desktop/implant/implantvn/.venv` (Python 3.14.6) with `PYTHONPATH="$PWD:$PWD/slicer/ImplantVN"`, `IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles` and `LANG/LC_ALL=en_US.UTF-8`, `PYTHONUTF8=1`. HEAD is `ec3d9dd1`.

1. **Targeted pytest:** `tests/test_s2_1_multi_implant_allonx_ui.py`, `tests/test_v2_45*`, `slicer/ImplantVN/tests/test_v2_24*`, `test_v2_28*`, `tests/test_v2_68*` (including the dispose-collapsed contract at :486), `test_v2_47*`, `test_v2_161*`, `test_v2_40*` → **`183 passed in 112.55s`** (no skips).
2. **Auditor adversarial probes:** **`23 passed in 56.88s`**.
   - A/A2: Demo+L8 full session, zero `ReviewGraph` mutation, no "ReviewGraph" in visible text
   - B: 9th site rejected at every entry point
   - C ×3: blank limits → UNKNOWN, never 0
   - D: stale generation dropped on step switch, primary drag and dispose; worker gets plain arguments only; PHI/F06/`_audit_input_tree` clean
   - E: analytic auto frame
   - F ×8 / F2 ×2: pairwise parity and n=8 collision
   - G: re-seed now disposes, step return still keeps the sites
   - H: layer change and bundle swap dispose
   - **I: P1-1 repro (now PASS)**
   - **J: close_case → other case, no leak; tuple pose → `ValueError`**
   - R2 preset: corrupt JSON → `ivn_default`; sources split 6/2

## Pass/fail reasoning
0 P0 and 0 P1. Both safety-relevant R1 issues are fixed and verified independently:
- the wrong-patient draft leak is closed on both case-swap and close-case paths
- an editor change disposes the panel except on the narrow Demo step return

The R1 pass items (Demo+L8 zero `ReviewGraph` mutation, cap of 8, generation counter, UNKNOWN for empty limits, hide-not-dispose, MPR projection, PHI/F06) still pass. The 3 remaining P3s are advisory and partly belong to S2-3. **VERDICT: PASS.**
