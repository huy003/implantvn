VERDICT: FAIL

Audited Commit SHA: 37784d8f

P0: 0 | P1: 1 | P2: 1 | P3: 1

# AUDIT-V2140R · V2-140 R2 delta sign-off

**Hold sign-off.** Both runtimes passed the original repro cases for all six findings. Three remain reproducible with changed inputs at the R2 checks. Counts above reflect open findings. The blocker is a mirrored carrier that changes from FAIL to PASS under a common rigid transform.

## Remaining findings

### P1-1 · Vertical mirror changes verdict at the new 3D cutoff

`ivn/stackable_guide_qc.py:963–980` and `slicer/ImplantVN/ImplantVNLib/logic/stackable_guide_step.py:540–556` require strict singular-value ratios above 0.02 and 0.0004. Roundoff can suppress the reflection check before RMS separation is considered.

Reuse Repro 2A with corners in order `(-20,-12.5), (20,-12.5), (20,12.5), (-20,12.5)`, heights `4 + a·(-1,+1,-1,+1)` mm and carrier `(x,y,8-z)`. Use +Z axes, `_base_thresholds(max_anchor_position_mismatch_mm=1.0)` to isolate reflection, and the plane, platforms, stack and gap from `test_15`. Apply identity then `_random_se3(1..32, t_norm=1000)` to the whole assembly.

At **a = 0.40 mm**, centered singular values are 40, 25 and 0.8 mm. The proper fit has RMS 0.8 mm and the exact mirror has zero residual. Identity fails solely for `IMPROPER_REFLECTION_DETECTED` and seed 1 passes without reasons in both core and diagnostics on both runtimes.

| a (mm) | .venv PASS / FAIL | PythonSlicer PASS / FAIL |
|---|---:|---:|
| 0.39 | 33 / 0 | 33 / 0 |
| 0.40 | 25 / 8 | 29 / 4 |
| 0.41 | 0 / 33 | 0 / 33 |

Define a roundoff band at both rank cutoffs and handle ambiguous mirrors conservatively in both implementations. Require a stable verdict across these poses and retain the near-planar jitter controls.

### P2-2 · Malformed UserList can still leak raw exceptions

In `ivn/stackable_guide_qc.py:1175–1193`, `len(seq)` delegates to unchecked backing storage. In the public evaluator, substitute `u = UserList()` for either anchors or platforms in an otherwise valid call. Setting `u.data = u` raises raw `RecursionError`. Setting `u.data = memoryview(b"xyz")` then calling `u.data.release()` raises raw `ValueError`. Both escaped `StackableGuideError` on both runtimes. Validate that an exact `UserList` has ordinary list storage before length or iteration, then enforce the size cap.

### P3-1 · Near-antiparallel fallback still changes projected area

At `stackable_guide_qc.py:1024–1028` and `stackable_guide_step.py:376–379`, rerun `test_19` with only `eps = 2 * asin(0.002)` changed. The axis sum has norm 0.004, exactly the new four-pin cutoff. With the test's permissive 180° limit, identity and seeds 501–520 yield **9 PASS / 12 FAIL** on each runtime in core and diagnostics. Area jumps between 1.6 and 800 mm². Identity fails span and area, seed 505 passes. Use a consistent tolerance around cancellation and test both sides.

## Original repro results on each runtime

| Probe | Observed in both runtimes |
|---|---|
| 1A / 1B | Z-only jitter PASS, RMS 0.05000878 mm. Seed 777, 0.14 mm noise cap, 0/1000 false reflections and 0/1000 failures per (Z amplitude, σ) grid in mm including (0.05, 0.06), (0.08, 0.05), (0.15, 0.05), (0.05, 0.04). |
| 2A / 2B | Identity and seeds 1–32 at 1000 mm gave 33/33 PASS for the 0.02 mm saddle and 33/33 reflection FAIL for the flipped carrier. |
| 3A / 3B / vertical | Both triangle heights (0.5 and √3/2 mm) gave 33/33 reflection FAIL each with identity and seeds 201–232. The 6.5 mm Z-range vertical mirror gave 33/33 reflection FAIL with identity and seeds 301–332. |
| P1-2 | All six NFKC pairs raised `DUPLICATE_ANCHOR_ID` during evaluation, validation and step diagnostics with validation bypassed. |
| P2-1 | All 10 forgeries rejected in construction and diagnostics, including with validation bypassed. Covered six negative metrics, 180.0000000001° and three inconsistent aggregates. |
| P2-2 | Missing data, None, range(10⁹), dict and set fixtures raised `StackableGuideError` in both argument positions. Extreme scales 1e-100 / 1e200 gave finite RMS, FAIL and zero RuntimeWarnings. |
| P3-1 / P3-2 | Original 1e-9 rad case passed 21/21 at 800 mm². Exact ReviewGraph type enforced, subclass and malformed graphs rejected. Both DICOM geometry identifiers rejected without echo. NumPy longlong and ulonglong passed. |

## Scope and verification tier

- HEAD and `team/V2-140` both resolved to `37784d8ffb5c45570012fef27cb41f8d0e74f059`. One commit in `b2df7922..37784d8f`, zero edits to `tests/contracts/`. Only the two implementation files cited above, `tests/test_v2_140_stackable_guide_alignment_and_reduction_qc.py` and `outputs/agent_mailbox/to_claude/V2-140_DONE.md` changed.
- macOS synthetic analytical and Monte Carlo probes plus local demo-bundle smoke in both runtimes. Full targeted pytest module, zero skips or failures. **.venv 3.14.6 / NumPy 2.5.5** passed 62 in 13.43 s with `-n 1` after sandbox denial of `top`. **Headless PythonSlicer 3.9.10 / NumPy 1.26.4** passed 62 in 32.65 s under the resource guard using existing external pytest 8.4.2 in one process. Installed xdist was incompatible with Python 3.9. No package installation.
- Verified imports of `ivn`, core and step under `implantvn-team-wt/AUDIT-V2140`. Used the worktree and `slicer/ImplantVN` on PYTHONPATH, en_US.UTF-8 locale, PYTHONUTF8=1 and the requested IMPLANTVN_DEMO_BUNDLE_DIR. Both `real_lower` and `real_upper` ran in each suite. IOS-derived anchors with simulated platforms passed baseline and rigid transforms. Mirrored carrier plus protruding platform failed both expected checks. Diagnostics remained ESTIMATED / draft_ai with unchanged ReviewGraph.
- Both runtimes passed Python 3.9 AST parsing for all three files, `check_portability.py ivn slicer scripts` (0 violations), `check_windows_readiness.py ivn slicer scripts` (274 files, 0 findings) and `check_wp_gate.py --wp V2-140 --base main`. Both working-tree and delta `git diff --check` were clean.
- No Slicer GUI, Windows workstation run or clinical validation. Only this uncommitted report was created.
