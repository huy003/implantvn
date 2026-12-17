VERDICT: FAIL

Audited Commit SHA: 433232bf
Main Base SHA: 928757dd
Finding Counts: P0: 0 | P1: 0 | P2: 3 | P3: 1

# AUDIT-V2174R2 · V2-174 + V2-164 R3

**Withhold sign-off.** Both runtimes passed the seven original reproductions. Additional controls exposed two incomplete fixes and two regressions. The latter were confirmed against the six changed `ivn` modules loaded in memory from `c6a5ac5e`.

## Open findings on both runtimes

**P2-1 · Missing drill diameter still permits stale measurements.** In the prior drill probe, use a plain Ø4 L10 plan, mask line at x=11.75, z=17.5 and an explicit Ø2 drill. Switch to default Ø4 and replay the earlier mask values without a diameter. `ivn/safety_link.py:1008–1025` exempts a default equal to body diameter. Direct `measure_safety` returns combined **0.247 mm, drill collision false** versus **0, true** on remeasurement. Stating Ø2 raises. Both volume callers supply provenance. Require the measured diameter whenever accepting external drill results.

**P2-2 · Truncated sinus loses a witnessed collar hit on replay.** Use the V2-168 truncated sinus fixture, 41³ at 0.5 mm, voxels [0,0,0] and [11,20,26], Ø4 body, Ø8 H2 collar. At depth 0.5 the witness radius 3 is inside the 3.5 mm collar. Planner and prior adapter give **(0, true)**. HEAD adapter gives **(null, null)**. The body raises before the collar check in `ivn/decision/adapter.py:621–635,1000–1018`. Preserve the collision as in `ivn/planner.py:2276–2299`. Body hit and no-hit controls still return (0, true) and (null, null). No false clearance observed.

**P2-3 · The sampling discontinuity moved.** Repeat the prior single-voxel test at step 0.25 with local axis `(sqrt(1−1e−6), 0, 0.001)`. Rounding changes the helper at `ivn/geom/geometry.py:988–989`. Both callers give **0.409 mm, presented 1** in six poses and **0.390 mm, presented 0** in three at the same 0.392 gate. Rejected pose indices are 1/5/8 on 3.14 and 1/3/8 on 3.9. Stabilize basis selection across the new boundary and test both sides.

**P3-1 · Valid catalog dimensions now trigger PHI rejection.** Set the valid commercial fixture's `source_note` to `Lengths 8, 10, 12, 14, 16 mm` or `3.25 3.75 4.25 4.75 mm`. Both changed from READY_FOR_L6 to INVALID_DATA with PHI flagged and unlock blocked. `ivn/catalog.py:965–969,1375–1381` strips separators after masking only certain decimal lists. Recognize bounded, unit-qualified lists while retaining identifier checks.

## Original controls

| Prior ID | Result in each runtime |
|---|---|
| P0-1 | Planner and safety link share `build_profile_pair_solids`. Reviewed Ø4→6 L10 dome 2 vs Ø4 at 4.9 / 5.25 gave (distance, overlap, violations, presented) **(0, true, 2, 0) / (0.25, false, 0, 1)** in both callers, 9/9. Short dome and middle segments enclosed at 0.001001 mm. |
| P0-2 | Adapter binds missing fields before measurement. JSON replay retained Ø8 H2 apex Ø3, mask/path 0/−1.208619 mm, both hits and presented 0 in 9/9. Separate apex Ø6 dome 2 replay also rejected 9/9. |
| P1-1 | Grouped digits, decimal-suffixed ID and parenthesized phone blocked as values and keys. ISO timestamps and comma/slash decimal lists passed. |
| P2-1/2/3 | Ø4→default Ø8 reuse rejected with absent or mismatched diameter. At z=12 both callers gave mask/path 0.496/0.75 mm and presented 1. At local x=0.9 both gave 0.390 mm and presented 0. Both pose checks passed 9/9. |
| P3-1 | Duplicate scan evicted the warm cache, returned None warm and cold, marked UNKNOWN and recovered after duplicate removal, 9/9. |

## Verification

- `team/AUDIT-V2174` HEAD `433232bf5793699be149518a6af64e7f83d785ab`, main `928757dd01144f9950eb90e3f8da7af38fe58816`. Zero contract edits. Clean `git merge-tree --write-tree main HEAD` → `a47d34ae0f10b50c599d6d7f0b7e3b56f0dbc044`.
- Guarded V2-174, V2-164, DE03 and R46/R16 suites **55 passed in 51.54s**. Portability 0 violations, Windows readiness 286 files / 0 findings, unified WP gate OK, `git diff --check main...HEAD` clean, Python 3.9 AST 13/13.
- Guarded UTF-8 probes imported this worktree's `ivn` and `ImplantVNLib` in shared Python 3.14.6 and headless PythonSlicer 3.9.10. Local `real_lower` / `real_upper` gave FDI 47/25, zero affine round-trip error, pair hits and out-of-volume drill nulls in 9/9. At poses 0 and 8 both callers detected Ø8 collar hits on lower canal and upper teeth proxy. Ø4 controls cleared by 1.533/1.273 mm. Synthetic thresholds and local module checks only. GUI, Windows execution and clinical validation remain open.
