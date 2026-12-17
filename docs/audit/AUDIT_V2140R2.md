VERDICT: FAIL

Audited Commit SHA: a256c9a2

P0: 0 | P1: 0 | P2: 1 | P3: 0

# AUDIT-V2140R2 · V2-140 R3 delta sign-off

All three requested residual repros passed on both runtimes. Hold sign-off because two parameterizations of the same test fail against the projected merge. The counts above cover one open integration finding.

## P2 · Projected merge fails two NFKC fixtures

In `tests/test_v2_140_stackable_guide_alignment_and_reduction_qc.py:1760–1777`, run `test_16` with `PIN_1` paired with `ＰＩＮ＿１` or `PIN_１`. Both contain U+FF11. The projected `ivn/phi_f06_guard.py:620–623,1008–1014` rejects non-ASCII decimal digits. At line 1774 the second anchor raises `StackableGuideError: anchor_id: FORBIDDEN_UNICODE_CATEGORY` before the test enters its duplicate-ID assertion. The guard correctly fails closed. These fixtures predate R3.

Keep the guard intact. Test U+FF11 rejection at construction against main and use allowed compatibility characters for the duplicate checks. Calling the unchanged test directly with `PIN_1` paired with `ＰＩＮ＿1` or `ＰIN_1` passed evaluation, validation and diagnostics checks on both projected runtimes.

## Residual repros on each runtime

| Probe | Independent result |
|---|---|
| P1-1 vertical mirror | 40 × 25 mm saddle, carrier z′ = 8 − z, 1 mm mismatch limit. Identity and seeds 1–32 at 1000 mm gave 33/33 FAIL at each of 0.39, 0.40 and 0.41 mm. Proper-fit RMS was 0.78, 0.80 and 0.82 mm respectively. Sole reason `IMPROPER_REFLECTION_DETECTED`, zero verdict flips, core and diagnostics agreed. |
| 1A / 1B / 2A controls | Z-only jitter passed with RMS 0.05000878 mm. Independent seed 777 run with noise capped at 0.14 mm gave 0/1000 false reflections and 0/1000 failures **per grid** (amplitude, σ) in mm for (0.05, 0.06), (0.08, 0.05), (0.15, 0.05), (0.05, 0.04). The 0.02 mm saddle passed 33/33. |
| P2-2 | Exact `UserList` with self-backing or released memoryview in either anchors or platforms raised `StackableGuideError` with `INVALID_SEQUENCE_CONTAINER` in 4/4 calls. No raw recursion or value errors. Valid list-backed controls passed. |
| P3-1 | Identity and seeds 501–520 at 1000 mm, 180° limit. For ε = 2 asin(0.002), 21/21 PASS, area 800 mm², range 3.41 × 10⁻¹² mm². At 0.0019 all passed and at 0.0021 all failed span and area (1.68 mm²). Zero flips or diagnostic disagreements. |

## Scope and verification tier

- HEAD and `team/V2-140` resolved to `a256c9a2de57ce76d5754af359a18a49b381ea6e`. One commit in `9ab3ef52..a256c9a2`, zero contract edits. Only `ivn/stackable_guide_qc.py`, `slicer/ImplantVN/ImplantVNLib/logic/stackable_guide_step.py`, the test module above and `outputs/agent_mailbox/to_claude/V2-140_DONE.md` changed.
- `git merge-tree --write-tree main HEAD` was conflict-free at main `e61d044d`, tree `d6d4cfd89febfed491427ea82bccec5cc0ef5e66`. Loaded projected Python sources directly from Git in memory, including main's review, guard and frames blobs. #134 V2-138 ReviewGraph passed with its eight fields, log property and `_AuditLogList`. Graph immutability, malformed graph rejection and DICOM zero-echo checks passed.
- Full targeted pytest module on macOS, zero skips. **HEAD** with `-n 1` passed 72/72 on .venv 3.14.6 / NumPy 2.5.5 (15.69 s) and 72/72 on headless PythonSlicer 3.9.10 / NumPy 1.26.4 (36.04 s). PythonSlicer used existing external pytest 8.4.2 and an in-memory translation of xdist 3.9.0's unsupported union type alias to `typing.Union` for controller and worker. One plugin assertion-rewrite warning. **Projected merge** in a single process per runtime gave 70 passed, 2 failed on each. No dependencies installed.
- Verified worktree imports for ivn, core and step. Both runtimes passed Python 3.9 AST parsing of all three Python files, portability (0 violations), Windows readiness (274 files, 0 findings) over `ivn slicer scripts`, and `check_wp_gate.py --wp V2-140 --base main`. Working tree and delta `git diff --check` clean.
- **Synthetic analytical and Monte Carlo checks plus local demo-bundle smoke** under en_US.UTF-8, PYTHONUTF8=1 and the requested demo directory. Both `real_lower` and `real_upper` passed on HEAD and projected sources in both runtimes. IOS-derived anchors with simulated platforms passed baseline and rigid transforms. Mirror plus protrusion triggered both expected failures. Diagnostics stayed ESTIMATED / draft_ai. No GUI, Windows workstation run or clinical validation.
