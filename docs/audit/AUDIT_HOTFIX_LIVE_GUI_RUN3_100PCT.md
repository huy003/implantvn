# Independent Audit — HOTFIX-LIVE-GUI-RUN3-100PCT

**Verdict: PASS — 0 P0, 0 P1, 0 P2, 0 P3.**

Audited exact `HEAD` `75340e365cb9651c0b14756b176647e77a623768` against `999142cb`.

## Scope and integrity

- The diff contains exactly three files: `slicer/ImplantVN/ImplantVNLib/ui/reslice_measure_panel.py`, `scripts/doctor_qa_e2e.py`, and `tests/test_hotfix_live_gui_run3.py`.
- `main_shell.py`, `sinus_panel.py`, `guide_export_panel.py`, `tests/contracts/**`, and `ivn/phi_f06_guard.py` are unchanged.
- All three changed Python files parse with Python 3.9 grammar; no bare `except:` handlers were found.
- The worktree was clean before writing this report. No source or test files were edited during the audit.

## Findings

- **Slice view restore:** `DeepCopy`, `UpdateMatrices`, and background restoration now all occur only when the active slice composite still displays the saved `volume_id`. The new regression test verifies a switched case retains its new matrix and background, while a same-volume restore restores the saved matrix and background.
- **Certified sinus floor:** the real-upper check requires non-PASS/unknown RBH with no numeric lower bound, enabled controls, `lateral_window_qc_error == "MISSING_CERTIFIED_FLOOR"`, and the localized `UNKNOWN` warning. It runs the window QC when controls are enabled; disabled controls or a missing/mismatched error fail the assertion and produce a sanitized diagnostic. This retains strict fail-closed verification.
- **Persona C registration ordering:** before `_drag_pose`, the runner checks for an `ESTIMATED` proposal and an applied transform; if missing or busy, it enters Step 4, starts auto-registration when enabled, waits for completion, and fails before pose dragging if registration is still absent. The new tests cover both success ordering (`Step 4 → auto click → wait → Step 7 → drag`) and fail-closed behavior.
- **Capture framing:** shot 04 switches to Step 5 before capture. The runner scrolls the relevant active widgets into view before captures 04–08 and 11. Tests assert those ordering/framing conditions.
- The source diff changes no PHI/F06 auditor, CS-2 gate, or other safety assertions. The added PHI/F06-related test assertions exercise the existing auditor; the sinus QC assertion is stricter than a display-string-only match.

## Verification

- Targeted pytest command: **21 passed in 3.64s**.
- `scripts/check_portability.py`: **0 portability violations**.
- `scripts/check_windows_readiness.py --strict`: **370 files, 0 findings**.
- Python 3.9 AST and bare-except scan: **PASS**.
- Excluded-file and exact-three-file diff checks: **PASS**.

These checks include unit tests and static checks. They do not constitute a live 3D Slicer run or clinical validation on `real_lower` / `real_upper`.
