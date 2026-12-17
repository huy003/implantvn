VERDICT: PASS
Audited Commit SHA: 81698170
Main Base SHA: 5fbe8a81
Delta Base SHA: e30932a6
Finding Counts: P0: 0 | P1: 0 | P2: 0 | P3: 0
Verification Tier: local macOS synthetic + real_lower/real_upper smoke; NOT clinical validation

## AUDIT-V2137R5 · V2-137 delta sign-off

All three [R4 findings](AUDIT_V2137R4.md) closed on both runtimes. The independent replay produced **0 verdict flips and 0 exceptions in 290 evaluations**. Slicer diagnostics agreed with the engine on every result.

| R4 repro | Input | Analytic expectation | Observed across both runtimes |
|---|---|---|---|
| P1-1 closed papilla | `d_lobe = 8.0e-9 mm` | 5.1999999922 mm, FAIL | 58/58 FAIL at 5.1999999922 mm |
| P1-1 closed papilla | `d_lobe = 9.00002e-9 mm` | 5.1999999912 mm, FAIL | 58/58 FAIL at 5.1999999912 mm |
| P1-2 platform-flush 24-point loop | `flare_thr = 45.0°` | 0.0°, PASS | 58/58 PASS at exactly 0.0° |
| P2-1 open patch | `eps = 9.95e-12 mm` | 0.75000000, UNKNOWN | 58/58 UNKNOWN, coverage 0.74999999999903–0.74999999999912 |
| P2-1 open patch | `eps = 1.00002e-11 mm` | 0.75000000, UNKNOWN | 58/58 UNKNOWN, coverage 0.74999999999902–0.74999999999912 |

Reused R4's geometry, thresholds, `pose_rt` and `rand_se3` independently of the new tests. Each row covers 29 poses per runtime, comprising I, X, Y, X5K, Y5K and rand0–11 at both 1000 and 5000 mm. Seeds were 9900–9911 for P1 and 8800–8811 for P2. All transforms passed `ivn.frames.assert_rigid`.

For P1-1 the maximum absolute error against `5.2 - 4.4*d_lobe/(4.5 + d_lobe)` was below 5.25e-13 mm. Coverage was within 1e-12 of 1.0. Only `CEMENT_MARGIN_TOO_DEEP_SUBGINGIVAL` triggered at the 1.5 mm threshold. P2-1 always returned `passed=False` with `NO_GINGIVAL_SURFACE_OVERLAP`.

## Runtime and static checks

Ran the complete `tests/test_v2_137_custom_abutment_emergence_and_cement_margin_qc.py` with pytest `-n 1 -v -p no:cacheprovider`. Both interpreters imported `ivn` from `AUDIT-V2137/ivn/__init__.py`. Used the worktree root and `slicer/ImplantVN` on PYTHONPATH, UTF-8 locale and the local `IMPLANTVN_DEMO_BUNDLE_DIR`.

| Runtime | Passed | Failed | Skipped | Time | test_12 lower / upper | test_16 |
|---|---:|---:|---:|---:|---|---|
| .venv 3.14.6 | 69 | 0 | 0 | 32.87 s | PASS / PASS | PASS |
| Headless PythonSlicer 3.9.10 | 69 | 0 | 0 | 63.71 s | PASS / PASS | PASS |

PythonSlicer used cached pytest 8.4.2 and execnet 2.1.2 with the SHA-256-verified pytest-xdist 3.8.0 wheel loaded in memory. One pytest warning concerned assertion rewriting of the preloaded `xdist.plugin`. No Slicer installation changes. Both local IOS smoke cases checked finite measurements, coverage ≥ 0.9999 and metric deltas < 1e-11 after a 1000 mm rigid transform. GUI, Windows workstation and clinical validation were outside scope.

- `HEAD` and `team/V2-137` both resolved to `816981706c3c17b568350847a29835101a915be1`. The delta `e30932a6..81698170` contains only `ivn/custom_abutment_qc.py`, `slicer/ImplantVN/ImplantVNLib/logic/custom_abutment_step.py`, the test file above and `outputs/agent_mailbox/to_claude/V2-137_DONE.md`. Zero contract edits against the delta base or main.
- `git merge-tree --write-tree main HEAD` exited 0 with tree `44647b2645156d56fbc8a06837f64845e1c75b75`. `git diff --check` was clean for the delta, `main...HEAD` and the working tree.
- `ast.parse(feature_version=(3, 9))` passed for all three changed Python files on both interpreters. The .venv runs of `scripts/check_portability.py ivn slicer scripts` and `scripts/check_windows_readiness.py ivn slicer scripts` reported 0 violations and 0 findings respectively (274 files for Windows readiness). `scripts/check_wp_gate.py --wp V2-137 --base main` passed.
