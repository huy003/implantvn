VERDICT: FAIL
Audited Commit SHA: e9037906
P0: 0 | P1: 2 | P2: 1 | P3: 0

# AUDIT-V2136R · V2-136 R2 delta sign-off

Hold the merge. A reproducible contact changes verdict when the implant order changes. With current main dependencies, valid ReviewGraph instances also fail diagnostics and one regression test fails during setup.

## Open findings

### P1-1 · Residual R1 P1-2 — exact 5° contact passes in reverse order

Use the box and thresholds from `test_17` part (a), changing only the pair minimum to 0 mm and the second platform as below. Both cylinders have length 45 mm, diameter 4 mm and zero overextension. Apply `_random_se3(2690, t_norm=1000.0)` to the box, platforms and axes using the test helpers.

- A starts at (0, 0, 0) along (0, 0, 1). For a = 5°, B starts at (−2 cos a, 2, 45 + 2 sin a) along (sin a, 0, cos a).
- A's apical rim and B's coronal rim share (0, 2, 45). B's radial offset (2 cos a, 0, −2 sin a) is perpendicular to its axis and has length 2. Transformed witnesses differ by 1.17e−13 mm, below the 1e−12 mm contact tolerance. Collision alone requires FAIL even at zero minimum (`ivn/zygomatic_anchorage_qc.py:2794–2798`).

| Order | Expected | Observed on both runtimes, core and diagnostics |
|---|---|---|
| A, B | FAIL, contact | FAIL, 0 mm, collision true |
| B, A | FAIL, contact | **PASS**, 1.0396781724458294e−11 mm, collision false |

Return tracing located the reversed result at `ivn/zygomatic_anchorage_qc.py:2386` and `zygomatic_anchorage_step.py:637`. After polishing stops, both return the best upper bound as separation without certifying it against a lower bound. Require a separation certificate or resolve contact independently. Fail closed on unresolved bounds and regress both orders.

### P1-2 · V2-138 #134 blocks every attached ReviewGraph

With main's `ivn/review.py:236–263` (unchanged since #134), even `_validate_review_graph_strict(ReviewGraph())` raises `INVALID_REVIEW_GRAPH_DESCRIPTOR` at `zygomatic_anchorage_step.py:175`. The guard rejects the canonical `log` property, then expects only `{a, log}` and a plain list at lines 184–187. The current graph stores eight fields including `_log_entries` of type `_AuditLogList`. This breaks `test_14` and both `test_15` cases on both runtimes. Bind the canonical property, field set and log type as in main's `cpr_distortion_step.py`, retaining subclass, replacement-descriptor and key checks.

### P2-1 · NFKC regression fixture conflicts with main's identifier guard

In `test_18` lines 1544 and 1558, constructing the second spec for `ZYG_１` (U+FF11) raises `site_id: FORBIDDEN_UNICODE_CATEGORY` before the duplicate assertion. Both runtimes reject that input earlier under main's `ivn/phi_f06_guard.py:919–924`. Independent checks confirmed the other six pairs still raise duplicate errors. Cover early rejection separately and keep the shared guard strict.

## Replay of AUDIT_V2136.md

| Original | Result on both runtimes |
|---|---|
| P1-1 | Dimensionless slabs and contact witnesses passed 30/30 quad poses, 50/50 box poses at 5 mm, 35 tilted/flat orbital cases at gaps 0.5–20 mm and the piercing control. Error below 1e−11 mm. |
| P1-2 | Double re-orthogonalization, tetrahedron guard and barycentric restart are present. Original 0.020 vs 0.030 mm cases all failed correctly, seeds 2690 and 2065 retained 5 and 2.995 mm. Independent 701-pose sweep per runtime included 200 each at 3.5, 5 and 10 mm and 50 at 45°. Maximum error 1.22e−13 mm or less. Both shallow overlaps returned contact in both orders, including 30 additional poses per angle. New rim case above remains open. |
| P1-3 | All seven NFKC pairs rejected on HEAD in evaluation and pair construction. Forged diagnostics rejected. Main also rejects all seven, with the fixture issue above. |
| P2-1 | Stable quadratic endpoints 0.02, 0.02 and 0.01. All three V-notch slopes reproduced analytical engagement within 1e−11 mm and failed the 31.0001 mm threshold. |
| P2-2 | 1e−200 and 1e−320 length, overextension and projection probes completed without arithmetic exceptions or numerical warnings. |
| P2-3 | Impossible engagement, protrusion and contact combinations rejected. Forging 3−5e−9 to 3−2.5e−9 mm could not force PASS in core or independent diagnostics. |
| P3-1 | EvilList, EvilTuple and UserList rejected. |
| P3-2 | Documentation remedy verified at wrapper lines 713–718. Direct nested validation still raises F06_DENSITY_CLAIM_DETECTED on static cortex keys. Downstream consumers must account for the documented schema projection. |
| P3-3 | The distal drill-only block no longer masks the first exit. Measured 35−26 = 9 mm, FAIL. |

## Verification record

- HEAD and `team/V2-136` both resolved to `e9037906a3a0aae718e88777526b7de9f1e9714f`. Delta `0e652d61..e9037906` contains only core, step, V2-136 test and DONE. The branch also carries the prior audit. Zero contract edits. `git merge-tree --write-tree main HEAD` at main `5fbe8a81` produced conflict-free tree `13b59472850da6c46442c8c8415f94a9b0d38a23`.
- Python 3.9 AST passed all three files. Portability 0 violations, Windows readiness 272 files / 0 findings, WP gate `--wp V2-136 --base main` OK, `git diff --check` clean for delta and branch.
- Full `tests/test_v2_136_zygomatic_and_pterygoid_anchorage_qc.py` on HEAD with `-n 1`, zero skips and worktree imports. macOS .venv 3.14.6 passed 55/55 in 17.91 s. Headless PythonSlicer 3.9.10 passed 55/55 in 42.51 s with one pytest plugin rewrite warning. Slicer used existing pytest 8.4.2 and in-memory xdist 3.6.1 without installation.
- Additional serial replay loaded changed `ivn` and `ImplantVNLib` Python modules from the merge tree in memory. Both runtimes gave **51 passed, 4 failed**. Loading only main's review and identifier guard reproduced the same four failures.
- **Verification tier** — synthetic analytical and adversarial checks plus local `real_lower` and `real_upper` headless module smoke on both runtimes with UTF-8 locale. The smoke uses sampled mask convex hulls, constructed trajectories and an orbital plane. Baseline PASS, +7 mm overextension FAIL and 1000 mm SE(3) checks succeeded before the main graph attachment failure. ESTIMATED / draft_ai only. No GUI, Windows workstation or clinical validation.
