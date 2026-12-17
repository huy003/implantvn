VERDICT: FAIL

Audited Commit SHA: c97954b1
Main Base SHA: 928757dd
Finding Counts: P0: 0 | P1: 0 | P2: 1 | P3: 0

# AUDIT-V2173R3 · V2-173 R4

**Hold sign-off.** R4 closes P0-1 and passes every specified nine-pose control. P2-1 persists when a rigid translation rounds both the platform center and the edge. Core QC and Slicer diagnostics agree in Python 3.14.6 and headless PythonSlicer 3.9.10.

## P2-1 · Translation changes UNKNOWN to PASS at the coverage floor

Use the [R2 quad](AUDIT_V2173R2.md) with radius 2 mm, axis (0, 0, −1), center (0, b, 0), b = −2.4 mm. Set the two y levels to b + a and b + a + 1, where a = 2 cos(π × 10⁻⁴). Keep x = ±10 and z = 0.5…1.5 mm. Translate both inputs together after constructing them.

| Translation (mm) | Edge distance (mm) | Core and diagnostics | Mean depth (mm) |
|---|---|---|---|
| (0, 0, 0) | 1.9999999013039569 | UNKNOWN | null |
| (0, 300, 0) or (0, 500, 0) | 1.9999999013039087 | PASS | 0.5000000657973942 |

The original coverage acos(a/2)/π is 9.9999999958e−5. After translation the reported coverage exceeds 1e−4 by 2.4368e−11, above the reported uncertainty of 1.8898e−11. The −1 ppm and +1 ppm controls stay UNKNOWN and PASS respectively.

`ivn/crestal_depth_qc.py:1364–1367` takes 1.15 times the largest individual world error. At +300 mm the edge rounds down and the center rounds up. The separation error is 4.82e−14 mm against a 3.72e−14 mm budget including projection. Line 1721 admits the mean and `crestal_depth_step.py:159,376` accepts it. Propagate both projected rounding errors into the separation bound and withhold the mean whenever the interval reaches the floor.

## Verified controls in both runtimes

- **Drill key** — The closed 34-face three-pit box, shifted and rotated variants, bipyramid and thin wedges all produced 9/9 FAIL with overlap at both 0 and 1e−13 mm. Rim and resting-face tangencies produced 9/9 PASS without overlap.
- **Crest** — For the original cap and strip, factors 0.999999, 1 and 1.000001 gave 9/9 UNKNOWN, UNKNOWN and PASS respectively, with null means for UNKNOWN and zero pose flips.
- **Hourglass** — At 45° all 22 oversized upward faces were marked overhung on the 328-face mesh. All 162 combinations of mesh, angle and pose gave FAIL, 2 mm undercut and 160 mm² bearing.
- **Local samples** — `real_lower` and `real_upper` matched prior crest, posterior key and wall controls. Seating passed at +0.2 mm and compression failed at −0.35 mm.

## Verification

Reviewed the three source files in `86efdd62..c97954b1`. Verified HEAD `c97954b125c7ea12b8481b785a1a79635d31e83a`, main `928757dd01144f9950eb90e3f8da7af38fe58816`, zero contract edits and clean merge tree `485045836d546d861ffcb0e1fd99d2c477ff263f`.

Both runtimes imported this worktree. Under `resource_guard.py` the four requested suites gave **168 passed in 54.71s**. Portability, Windows readiness, WP gate, `git diff --check main...HEAD` and Python 3.9 AST on 11 files passed. Local technical checks only. No GUI, Windows runtime or clinical validation.
