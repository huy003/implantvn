VERDICT: FAIL

# AUDIT-V2132R — V2-132 R2 delta sign-off

Audited Commit SHA: 6138f509

P0: 1 | P1: 1 | P2: 1 | P3: 0

All original fixtures now give the expected decisions. Three findings remain reproducible with small changes to those fixtures on both runtimes, at HEAD and in the projected merge. Hold sign-off.

## Open findings

**P0-1 — Whole-face aperture exclusion still hides perforations and thin walls.** In `ivn/asc_emergence_qc.py:89–90,1605–1676,1831–1842`, the flood fill uses a 17.5° convex crease and a 45° turn limit. It receives no bore radius. The wall calculation discards every visited triangle, even outside the cylinder. Reuse `test_12` with the same 1 mm bore, 1 mm pivot and 0.8 mm wall limit.

| Change only this input | Analytic wall (mm) | Measured wall (mm) |
|---|---:|---|
| 48-sided frustum, top radius 0.5, shoulder height 9.05 → 9.06 | 0 in both | 0 FAIL → **2.492506 PASS** |
| `prof_conc`, final vertex (−3.5, 7.00) → (−3.5, 7.04) | 0.20 in both | 0.20 FAIL → **2.50 PASS** |

The frustum crease changes from 17.607° to 17.433°. Along a ring vertex meridian the cylinder still pierces the taper at z = 10 − (10 − 9.06)/6 = 9.84333 mm. The concave profile retains the point (−1.2, 7.80) inside the slab, only 1.2 − 1 = 0.20 mm from the bore. Compute the actual cylindrical opening and restrict exclusion to the aperture. Retest both sides of the crease boundary.

**P1-2 — The facial crest still jumps to the collar.** In `ivn/asc_emergence_qc.py:1948–1961`, maximizing normalized height plus half the normalized facial coordinate switches vertices at a collar height of 3.84375 mm. Change only the third point of `test_14`’s `prof_bevel` from (4, 3.843) to (4, 3.844). The flat table still ends at y = 0.3 and the rim at y = −1.0. Clearance remains 1.30 mm against the 2.00 mm limit. The result changes from 1.30 FAIL to **5.00 PASS** while the reported wall remains 1.30. Identify the facial boundary of the incisal table before measuring cylinder clearance. Include this collar sweep.

**P2-2 — Translation still permits forged off-axis exits.** Both `ivn/asc_emergence_qc.py:843–853` and `slicer/ImplantVN/ImplantVNLib/logic/asc_emergence_step.py:406–412` scale tolerance with absolute pivot coordinates. On `test_16`’s `qc_ok`, use `dataclasses.replace` with platform (T, 0, 0), pivot (T, 0, 1.5), exit (T + d, 0, 10), all floats. Both validation and diagnostics return **PASS** for (T, d) = (1e10, 0.09) and (1e12, 5). At 1e12 the allowance is 10 mm and one ULP is about 0.000122 mm. An 11 mm offset is rejected. Bound translation error by coordinate ULPs plus local geometric tolerance in both validators.

## Original audit replay

All distances below are in mm. Counts above group variants by original root cause.

| ID | Observed on the original fixtures |
|---|---|
| P0-1 | Virtual crown widths 8/14/20 gave 2.6961/5.4682/8.2403. Bore radii 0.40/0.80/0.95/1.50 gave 3.0189/2.6189/2.4689/1.9189. Tilted molar 2.3285 PASS. Sphere radii of bore 0.5/1/1.5 gave 3.0280/2.5280/2.0280 at 24 latitudes. Both sphere resolutions monotone. Original concavity 0.20 FAIL, perforated frustum 0 FAIL, larger top 0.9957 PASS. Straight dome 1.89907 invariant across five azimuths within 1e−13. 78° exit 0.7502/3.4000. |
| P1-1 | Open fossa 2.80 PASS. 85%, 5%, 1% and below-exit overhangs all FAIL with `CHANNEL_BLIND_OR_NO_EXIT`. |
| P1-2, P2-1, P2-3 | Original bevel 1.30 FAIL. Margin constant at 1.70 for five cosine limits 0.05–0.50. Oblique 20° clearance 1.464103 FAIL, 22° 1.751784 PASS. |
| P1-3, P1-4 | Exact Fraction Taylor tuple sort confirmed. Notch length 8, wall 2.5. Entry box wall 3.640132 through the old cutoff and up to 1e−8 pivot offset. Both 32/32 rigid poses at 1000 mm passed. Entry selection still branches at `raw_s_en >= -entry_tol` (line 2122), with implant-shaft tracing on the other side. Thin control 0.544729 FAIL. |
| P1-5, P2-2, P2-4, P3-1 | Eight normalized duplicate pairs rejected. Seven original ray, pivot and topology forgeries rejected by both layers, including the independent step with validation disabled. Large box wall 3e20 PASS. Canonical reason order and graph subclass rejection passed. |

## Verification tier and scope

- `HEAD` and `team/V2-132` both resolved to `6138f5092dfc6dbce8fd6edf70ff15bcef1853e8`. Delta `6a8a4286..6138f509` changed only the QC module, step, V2-132 test and DONE note. The branch also carries the prior audit. Zero contract changes. Clean `git diff --check` and `git merge-tree --write-tree main HEAD`.
- Full `tests/test_v2_132_asc_emergence_and_ceramic_wall_qc.py` with `-n 1` on macOS, 16 passed and zero skips in each of four runs. HEAD took 14.38 s in .venv 3.14.6 and 29.27 s in headless PythonSlicer 3.9.10. Projected runs took 16.84 s and 36.76 s. Both imported `ivn` from this worktree. Slicer used existing external pytest 8.4.2 and an in-memory Python 3.9 spelling of one xdist 3.9.0 type alias. The custom runner warned about assertion rewriting of the already-loaded xdist plugin.
- Projected imports loaded Python sources directly from Git tree `33f76597` (main `f2c3a69a`). Main advanced to `e61d044d` during review, changing only an unrelated V2-137 test. Recomputed tree `0d890e0a` had identical runtime and V2-132 test files. Both runtimes repeated the probes and smoke on this tree. #134 V2-138 `ReviewGraph` with `_AuditLogList` stayed unchanged. Main’s PHI guard passed the suite and 12 extra checks across site, case and tag, rejecting three synthetic F06 variants without echo and accepting the clean control.
- Python 3.9 AST parsed all three changed Python files. Both runtimes passed portability (0), Windows readiness (272 files, 0 findings) over `ivn slicer scripts` and `check_wp_gate.py --wp V2-132 --base main`. Slicer’s translated process needed native arm64 Git for verified gate discovery of all five branch files.
- Synthetic and adversarial tests plus local `real_lower` and `real_upper` IOS-anchored virtual crowns with `IMPLANTVN_DEMO_BUNDLE_DIR`, UTF-8 en_US locale and `PYTHONUTF8=1`. Both cases on both runtimes gave 0° facial FAIL → 18° PASS, wall 2.423105, facial margin 2.981765, cosine 0.047447, rigid-pose wall and cosine error below 1e−11. `ESTIMATED`, `draft_ai`, doctor confirmation required. This was headless module verification only. No GUI, Windows workstation or clinical validation.
