VERDICT: PASS
Audited Commit SHA: 447ea165
P0: 0 | P1: 0 | P2: 0 | P3: 0

# AUDIT-V2145R2 — V2-145 R3 delta

Both P1 findings from `ef158700` closed in the requested checks. Independent probes ran on HEAD and the projected merge under both runtimes.

## Revision and test coverage

- `HEAD == team/V2-145 == 447ea16565d27707e9306bc1c4e83811bd661281`. No edits under `tests/contracts/`. Both working-tree and `main...HEAD` diff checks were clean.
- `git merge-tree --write-tree main HEAD` returned `769d0f0b150528d7cd906e899c288f2a190b9a72` against `main@973cdddd` without conflicts. Imported projected `ivn` and `ImplantVNLib` Python sources from Git objects in memory. No checkout or merge.
- On HEAD, `tests/test_v2_145_fixation_pin_trajectory_and_safety_qc.py` with `-n 1` passed 99/99 with zero skips on .venv 3.14.6 (44.64 s) and headless PythonSlicer 3.9.10 (108.81 s). Both resolved `ivn` in the AUDIT-V2145 worktree.
- PythonSlicer used cached pytest 8.3.5 and local xdist 3.9.0 with one type alias expressed as `typing.Union` in memory for Python 3.9. One xdist assertion-rewrite warning. No packages installed.
- Both runtimes passed Python 3.9 AST parsing of all three changed Python files, `check_portability.py` (0 violations), `check_windows_readiness.py` (312 files, 0 findings) and `check_wp_gate.py --wp V2-145 --base main`.

## P1-1 — Bone engagement and peripheral protrusion

| Probe | Measured result on both trees and runtimes |
| --- | --- |
| R=25 mm, 64×64 VTK sphere, 2.81249° skive | PASS, 9.945859 mm engagement. PythonSlicer generated the float32 mesh for both runtimes. |
| R=25 mm, 360-sided cylinder | PASS, 9.987978 mm in float32 and float64. |
| 15° box, seed 7, 50 mm translation | PASS, 6.79903777 mm float32 and 6.79903811 mm float64 against 7 − 0.75 tan(15°). Seeds 33, 42 and 101 also passed. |
| Lingual slope 0.5, 0.25 mm limit | At depths 9.8 and 10.05 mm, engagement stayed 9.5 mm and protrusion rose from 0.30 to 0.55 mm. Both FAIL. No FAIL → PASS across eight depths and three slope directions. |
| P_149 / P_151, connected U-profile | Both FAIL, 5 mm engagement and 9.9 / 10.1 mm protrusion. |
| Lateral z=1.99 mm and buried sleeve (0, 2, −4) | Both FAIL, zero engagement. |
| Converging pins and P_GRAZE | FAIL at 6.324555 mm cortical span vs 20 mm minimum. Grazing failed 20/20 at 3000 mm SE(3) translations with zero engagement. |

## P1-2 — Skew tapered frustum

- Replayed θ=0.018 rad, x=0.733614680019 mm, radii 0.65 → 0.30 mm, signed gap ≈−8.315e−8 mm. Core and diagnostics both returned FAIL, `implant_collision=True`, clearance 0 mm.
- At θ∈{0.005, 0.018, 0.05}, reversed implant endpoints with radii and swapped solid order in both distance functions. All overlaps registered collisions. All +0.01 mm controls passed within 1e−10 mm.
- At 0.005 rad the original taper contacts the coronal rim. Also tested interior contact with radii 0.3175 → 0.30 mm over 35 mm. Both overlap and separation classified correctly.

## Projected integration and verification tier

- Confirmed byte equality to main for `ivn/review.py` and `ivn/phi_f06_guard.py`. #134 V2-138 eight-field graphs with `_AuditLogList` and `log` property passed unchanged for empty, mandible and maxilla graphs.
- Legacy `{a, log}`, plain list backing, deleted/replaced property, missing/extra fields, EvilStr keys and graph subclasses were rejected. All 22 zero-echo cases passed, plus new DICOM keys `RequestedProcedureID` and `ScheduledStationName`.
- Local `get_real_bundle` smoke used convex hulls of sampled mask points. Projected real_lower / real_upper passed with 10.00 mm engagement and spans 36.38 / 47.60 mm. Overextension failed on both. SE(3) metric differences stayed below 1e−11 mm.
- Verification covers macOS synthetic geometry and headless demo bundles only. Slicer GUI, Windows workstation and clinical validation remain untested.
