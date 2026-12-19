# Independent audit: S3-UX-6 Sinus async and VTK Vietnamese labels

**Commit audited:** `88efb891dab471e1153fbb42cb4efe5feb99c1c2`  
**Base:** `7779b0aa`  
**Scope:** `sinus_panel.py`, `session_adapter.py`, `scripts/doctor_qa_e2e.py`, and `tests/test_s3_ux_6_sinus_async_and_vtk_labels.py` only.

**Current verdict: R2 PASS (0 P0 & 0 P1).**

## Findings

### P1 — Required combined regression suite fails

The requested combined pytest command finishes with **55 passed, 1 failed**. The failure is `tests/test_hotfix_live_gui_run3.py::test_doctor_qa_real_upper_lateral_window_checks_localized_vi_and_error_attr`: the fake `ImplantVNLib.logic.sinus_step` module is bypassed in the combined run, and `volume_from_mrml` receives a plain `object`, raising `AttributeError` at `sinus_step.py:599`. Running this failing test alone passes (`1 passed`), so the failure is order/state dependent. The required combined gate therefore does not pass.

## Checks

- HEAD equals the requested SHA. Diff from `7779b0aa` contains exactly the four scoped files; no changes to `main_shell.py`, `ivn/*`, or `tests/contracts/*`.
- All four scoped Python files parse with Python 3.9 grammar; zero bare `except:` handlers.
- Async worker entry point invokes the pure sinus computation using the prepared volume and pose snapshot. MRML/Qt result application and stale checks run from the panel polling callback. Generation invalidation, explicit cancellation, disposal, changed-input checks, and failed-rerun stale-mask invalidation are present. The timer is retained on the panel, which avoids losing the PythonQt `QTimer` wrapper.
- VTK font lookup checks actual Vietnamese sentinel glyph rendering and falls back to ASCII labels, clearing an unsupported font-file setting. Candidate paths are standard platform font locations; no user-specific host path was found in the scoped code. No patient values are present in the scoped test data; `doctor_qa_e2e.py` sanitizes UI text and error samples before reporting.
- `check_portability.py`: **OK, 0 violations**.
- `check_windows_readiness.py --strict`: **370 files, 0 findings**.
- The combined pytest suite is headless/mock-based. No live Slicer or `real_lower`/`real_upper` execution was performed by this audit; this does not count as real-case verification.

## Verdict

**VERDICT: FAIL (0 P0, 1 P1, 0 P2, 0 P3).** The combined required pytest gate has an order-dependent failure.

## R2 delta re-audit — `014ffae5`

**Audited HEAD:** `014ffae5948d5b6e9eda57d74324e7e89c31282d` (matches requested SHA).  
**Delta:** `88efb891..014ffae5` changes only `tests/test_s3_wire_4_ai_anatomy_canal_sinus_ui.py` (+22/-2 lines). The change extends `_module_sys_modules_cleanup` to remove newly leaked child-module attributes from snapshotted parent packages. No production files or `tests/contracts/*` changed.

- Exact combined five-file pytest command: **56 passed, 0 failed**. No xdist was used.
- Python 3.9 AST parse of the delta test file: **PASS**, zero bare `except:` handlers.
- `scripts/check_portability.py`: **0 violations**.
- `scripts/check_windows_readiness.py --strict`: **370 files, 0 findings**.
- The prior P1 is resolved in this re-audit: the `real_upper` combined-suite regression now passes with the fixture’s parent-package cleanup. Checks remain mock/headless; no live Slicer or `real_lower`/`real_upper` run was performed.

**R2 VERDICT: PASS (0 P0 & 0 P1).**
