VERDICT: FAIL
Audited Commit SHA: 01667a14
P0: 0 | P1: 1 | P2: 1 | P3: 0

# AUDIT-V2141R · V2-141 R2

Hold sign-off. A residual cap-selection error can turn a failing platform step into a pass. The proposed integration also fails one test on both runtimes. Counts above cover open findings only.

## P1 — A rounded angular tie still changes the verdict

`ivn/mua_drawpath_qc.py:385–400,561–584` and `slicer/ImplantVN/ImplantVNLib/logic/mua_drawpath_step.py:247–254,424–432` score site axes and their mean before pair midpoints. The objective changes quadratically for a small perpendicular tilt. When scores round equal, `argmin` can select an interior axis. The spatial filter then excludes the true midpoint because it is more than `1e-12` away.

Reproduce with the helpers in `tests/test_v2_141_mua_drawpath_and_screw_clearance_qc.py`. Use the first two sites from lines 657–680 at 30°, replace the third position and axis as below, and leave the preferred direction unset.

| Site | Platform in mm | Axis |
|---|---|---|
| S0 | (−18, −20, 0) | (sin θ, 0, cos θ) |
| S1 | (18, −20, 0) | (−sin θ, 0, cos θ) |
| S2 | (0, 20, −1.0000004) | (0, sin δ, cos δ) |

Use `θ = math.radians(30)`, `δ = 1e-8` rad, site arguments after axis `(0, None, 0, 2, 1, 15)`, and `MuaDrawPathThresholds(30, 60, 1, 1, 1, 10)`. S0 and S1 are 60° apart and their midpoint cap contains S2 strictly. The unique minimax axis is +Z. The exact step **1.0000004 mm** exceeds the 1 mm limit by 400 times the boundary tolerance.

Both core and diagnostics instead return **PASS**, axis `(0, 1e-8, 1)`, step **1.0 mm**. Apply `_transform_sites` to the original sites for each `_random_se3_transforms(32, radius_mm=1000, seed=777)`. The result flips to `PLATFORM_HEIGHT_STEP_EXCEEDED` in **28/32** poses on 3.14 and **24/32** on 3.9, on both HEAD and the proposed integration. Supplying +Z explicitly and rotating it with each pose gives the expected **FAIL in 32/32** on both. With all Z coordinates and the step limit set to zero, the same tilt also produces a spurious 4e−7 mm step at rest.

Check whether the farthest-pair midpoint encloses all axes before breaking rounded ties. For other ties verify the active support of the minimizer in both implementations. Add the interior-axis case with both step limits.

## P2 — Duplicate-ID fixture breaks integration with main

At `tests/test_v2_141_mua_drawpath_and_screw_clearance_qc.py:848`, `dataclasses.replace` constructs `IMP-１` (U+FF11) before the expected exception block. Main's `ivn/phi_f06_guard.py:620–625,1010–1014` rejects raw non-ASCII decimal digits. Construction raises `MuaDrawPathError: site_id: FORBIDDEN_UNICODE_CATEGORY`, aborting the test on both runtimes. This blocks merge under the green-test rule. The guard fails closed. Assert construction-time rejection separately and keep the three duplicate checks for constructible pairs. Independent integration probes rejected the superscript, ligature, fullwidth Latin and all ten mapped dash variants as duplicates.

## Retest of the original findings

| Original | Evidence on both runtimes |
|---|---|
| P1-1 | Original 10°, 15°, 30° boundary cases each had 0/32 flips. Six-site amplification and 16 poses per asymmetric cone passed. Independent seed 2026 sweep of 2,000 rotated acute cones at 1e−10 to 1e−5 rad gave maximum axis/radius error below 4.5e−16. The interior-axis case above remains open. |
| P1-2 | Perpendicular 3e−4 mm shafts gave −1e−4 mm clearance and `DRIVER_ACCESS_CONFLICT`. At 40 mm, expected −2 mm, 32-pose spread ≤5.0e−14 mm. Independent 60-digit Decimal constrained-distance oracle, seed 2026, 5,000 pairs including near-parallel, near-antiparallel, short and 10,000 mm shafts, maximum error ≤1.81e−12 mm. |
| P1-3 | HEAD rejected seven NFKC/dash pairs in evaluation, validation and diagnostics, including patched validators. Integration fixture issue above. |
| P2-1 to P2-3 | NumPy scalar and tuple inputs passed. Subclasses and timedelta rejected, no `EvilArr.item()` call. Derived platform 100002 mm and edge gap 119996 mm passed both layers. |
| P2-4 and P2-5 | Preferred-axis tampering at 9e−8 and 2e−12 and unconstrained tampering at 2e−11 rejected. At 5e−13 diagnostics emitted canonical +Z. Patched helpers could not forge 97.8 mm clearance. The 64-site evaluate + diagnostics check passed its 2 s limit. |
| P3-1 and P3-2 | Graph subclass rejected. Both original ISO-like strings passed consistently with `allow_iso_utc=False`. |

## Verification tier and provenance

- HEAD and `team/V2-141` matched `01667a14be6ee17cbe3dac9b8f79e66142e6a3f9`. Delta from `ff83d7ab` touched only the core, step, test and V2-141 DONE note. Relative to the merge base, only the earlier audit was additional. Zero contract edits. `git diff --check` clean. `git merge-tree --write-tree main HEAD` against `5fbe8a81` succeeded with tree `296672b8702cd4634344903707f0fbf2e0cb19d7`.
- Both runtimes passed Python 3.9 AST parsing of all three files, portability (0 violations), Windows readiness (276 files, 0 findings), and `check_wp_gate.py --wp V2-141 --base main`. Both imported `ivn` from the AUDIT-V2141 worktree.
- Full targeted pytest file, `-n 1`, cache disabled. HEAD passed 16/16 in 11.66 s on .venv 3.14.6 (NumPy 2.5.5) and 24.74 s on headless PythonSlicer 3.9.10 (NumPy 1.26.4). Repeating with changed Python modules loaded in memory from the merge tree gave **15 passed, 1 failed** on each. No checkout or merge. PythonSlicer used existing external pytest 8.4.2 and xdist with one Python 3.9 type-alias adaptation in memory. The custom runner emitted an xdist assertion-rewrite warning. No project sources or tests were altered.
- **#134 V2-138 compatible** on both. The merge-tree `ivn/review.py` blob matched `a1fa5e2d`. Checked a two-artifact graph with `_AuditLogList`, success, QC failure and invalid tag. Artifacts, log, events, history digest and bindings remained unchanged.
- **Synthetic analytical tests plus local headless bundle smoke.** Both runtimes loaded `real_lower` and `real_upper` via `get_real_bundle` (two meshes each). Synthetic sites anchored at the mesh centroid gave PASS, span 36.0 mm and driver clearance 13.8 mm, with transformed differences below 1e−11 mm. Evidence remains `ESTIMATED`, doctor confirmation required. No GUI, Windows workstation or clinical validation.
