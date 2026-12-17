VERDICT: FAIL
Audited Commit SHA: 1b2c0d7e
Findings: P0=0 | P1=1 | P2=0 | P3=0

# AUDIT-V2110R3 — V2-110 R4 delta sign-off

Both AUDIT_V2110R2 findings closed on both runtimes. One integration blocker remains with #134 V2-138 on `main`.

## P1 · Valid ReviewGraph blocks diagnostics on main

- Reproduced on both runtimes using the clean merge tree `097683c3192ce0c6a8603a4b6239d3704fc65735` (main `e61d044d`). Loaded its `ivn` and `ImplantVNLib` Python sources in memory, verifying `ivn/review.py` matched main and both passive-fit files matched HEAD. No checkout or merge.
- With two parallel +Z sites 10 mm apart and thresholds `(25, 15, 2, 30, 4)`, `multi_unit_passive_fit_diagnostics(qc)` returns PASS. Adding `review_graph=build_review_graph("mandible")` raises `PassiveFitStepError` at `passive_fit_step.py:69`. Same result for maxilla and empty `ReviewGraph()`. The merged selection `-k 'test_18 or test_19 or test_28 or test_29'` yielded **3 failed, 2 passed** per runtime. Graph immutability and both bundle tests fail at diagnostics. Both R4 regressions pass.
- `slicer/ImplantVN/ImplantVNLib/logic/passive_fit_step.py:46,141–155,239–242` treats the legitimate `log` property as a forged descriptor, then expects exactly `{a, log}` and a plain list. Main `ivn/review.py:236–245,261–263` stores eight fields and exposes `_log_entries` of type `_AuditLogList` via that property. The wrapper is unchanged in R4. Align its read-only snapshot with the current schema while retaining tamper checks, then rerun tests 18, 19 and 22 against main.

## R2 findings rechecked independently

- **P1-1R closed.** Set each value separately as `MultiUnitSiteSpec.site_id`, evaluator `case_tag` and diagnostics `case_tag` on clean QC. Each runtime rejected **36/36** with zero payload or attached-value echo. Inputs were `300E0008`, `300e:0008`, `300e0008`, `0010:0010DEMO`, `00100010DEMO`, `0020:000D123`, `HUrawvalues850`, `GVrawvalues850`, `HURAWVALUE850`, `GVRAWVALUE500`, `HUrawmean850`, `GVrawmean850`. Test 28 also covered all 47 repository identifiers in six formats.
- **P2 closed.** Per runtime **144/144** independent round trips preserved 48 distinct labels verbatim with `phi_free=True`, including `Chụp thử 1` and `Phục hình thử 2`. Used 18 labels from test 17, 25 from test 29, plus `CAD_2`, `mand_1`, `GUIDED2`, `BND-1` and `mặt_đỏ`. Checked inherited and explicit tags.

## Scope and verification tier

- HEAD and `team/V2-110` matched `1b2c0d7ec75889851891113a562ad7463c8a1b7e`. Delta `6c28f968..1b2c0d7e` changed only `ivn/passive_fit_qc.py`, `outputs/agent_mailbox/to_claude/V2-110_DONE.md` and `tests/test_v2_110_multi_unit_passive_fit_and_mua_qc.py`. Zero contract edits. `git merge-tree --write-tree main HEAD` clean. `git diff --check` clean for delta, branch and working tree.
- Both interpreters imported `AUDIT-V2110/ivn/__init__.py`. Python 3.9 AST passed for all three WP Python files. On both runtimes `check_portability.py ivn slicer scripts` found 0 violations, `check_windows_readiness.py ivn slicer scripts` found 0 issues in 269 files and `check_wp_gate.py --wp V2-110 --base main` returned OK.
- Full HEAD test module on macOS, shared .venv 3.14.6 `-n 1` **115 passed** in 39.27 s. Headless PythonSlicer 3.9.10 with local pytest 8.4.2 **115 passed** serially in 90.64 s. PythonSlicer `-n 1` **115 passed** in 93.09 s, one plugin assertion-rewrite warning. The local xdist 3.9.0 required an in-memory translation of `TestQueue.Item` from `int | Literal[...]` to `typing.Union` for Python 3.9. The adaptation left installed packages, code and tests unchanged. Zero skips in all three runs.
- Synthetic analytic and label probes plus local `real_lower` and `real_upper` headless smoke. Four synthetic sites in each loaded CBCT_LPS frame measured 80° raw FAIL → 20° corrected pairwise and 10° draw PASS with (30°, 0°, 0°, 30°) on HEAD. Maximum 1000 mm rigid-transform drift below 1.8e-14° and 5.6e-14 mm. Graph unchanged, `ESTIMATED`, `draft_ai`, doctor confirmation required. No GUI, Windows workstation, physical fit or clinical validation.
