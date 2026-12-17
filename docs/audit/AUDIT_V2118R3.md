VERDICT: FAIL
Audited Commit SHA: 1683f073
Finding Counts: P0: 0 | P1: 1 | P2: 2 | P3: 0

# AUDIT-V2118R3 · V2-118 R4

Hold sign-off. A single coplanar split still turns a valid crown into a false failure. PythonSlicer also fails one pose-invariance assertion. The narrow-slot and overhang decisions now work on the R2 fixtures.

## P1-1 · A coplanar split leaks the bottom wall into the cameo

Reproduced in both runtimes at the origin and after SE(3). Use the hotfix test helper `_build_staggered_scalloped_hollow(mode=mode, stagger=0.5)` with its default 48 samples and 0° ellipse. Both `watertight_cup` and `watertight_intaglio` pass at 0°. Keep the same margin and split just triangle 778 (zero-based) into three triangles with the original winding.

```python
a, b, d = f[778]  # [5, 245, 6]
k = len(v)
v2 = np.vstack((v, v[[a, b, d]].mean(axis=0)))
f2 = np.vstack((f[:778], [[a, b, k], [b, d, k], [d, a, k]], f[779:]))
```

The identical surface now gives **FAIL 78.479331°**, gap 0 mm, solely `emergence_angle_exceeds_max` (960 → 962 faces). At `ivn/crown_bottom.py:4872–4929`, the new centroid sits 0.000574243 mm above the projected inner chord. The 0.000100 mm allowance rejects the children. With all 96 annulus triangles split at their centroids, all 288 children pass the flatness and reachability checks, but 84 enter the cameo.

| Cup refinement, 48 samples, stagger 0.5 | Vertical ellipse, expected 0° | Circular cone, expected 20° |
|---|---:|---:|
| Original | PASS 0° | PASS 20° |
| Split each face in `f[768:864]` at its centroid | FAIL 88.935679° | FAIL 88.109945° |
| Bisect each edge joining the two rims, join midpoints inside each triangle and triangulate the remaining quad | FAIL 79.693112° | FAIL 78.803546° |

At stagger 0.25 the centroid split gives 88.991506° and 88.127505°. The two-ring midpoint split raises an ambiguous cervical-base error for the vertical cup and gives 84.546633° for the cone. Classify coplanar patches consistently across interior subdivisions and retain the knife-edge controls.

## P2-1 · PythonSlicer fails the 90° shelf mean-angle assertion

Rerun `-k subdivided_axis_overhangs` on PythonSlicer 3.9.10 with NumPy 1.26.4. The hotfix test fails at lines 1502 and 965 both alone and in the suite. The mean changes from 5.121227115289461° to 5.121227096642047° (Δ 1.86474e−8°, required < 1e−10°). Maximum 90° and the FAIL decision are correct in both poses.

The existing `sqrt(1 − nz²)` at `ivn/crown_bottom.py:4508–4509,5155–5162` amplifies rounding near −1. Transformed faces 6 and 9 give horizontal norms 1.49e−8 and 2.11e−8. Independently recomputing with `norm(cross(fn_unit, u_occ))` and the same weights reduces the mean delta to 3.19e−13°. Preserve the assertion.

## P2-2 · Faster on regular rings, still quadratic work

Single-call wall seconds at the origin, including the evaluator. The regular 2,304-face fixture also passed the test's combined two-pose budget of 6 s in both suites.

| Mesh | .venv | PythonSlicer | QC |
|---|---:|---:|---|
| 480 faces, 85° knife edge | 0.146 | 0.381 | FAIL 85° |
| 480 faces, regular cup | 0.099 | 0.330 | PASS 0° |
| 2,304 faces, regular cup | 0.418 | 0.945 | PASS 0° |
| 2,304 faces, same cup with irregular interior ring heights | 1.418 | 3.050 | PASS 0° |

The angular coverage sort alone does not establish an O(N log N) bound for the solver. Each uncached height scans every face (`ivn/crown_bottom.py:3283–3298,4543–4606`). Each candidate also filters the slice's segments (3525–3553). On the six-level cup in the speed test, set `n_theta = n` and add `np.random.default_rng(118).uniform(-.01, .01, 4*n)` to `v[7*n:11*n, 2]` only. Counting slice inputs for n = 20, 40, 80 gives 200, 400, 800 slices × 480, 960, 1,920 faces = 96,000, 384,000, 1,536,000 face inspections. Even regular rings feed 16,000, 64,000, 256,000 segments to the radial checks. Index the active faces and angular queries or qualify the complexity claim.

## R2 replay and verification tier

Both runtimes used the fixture rotation (axis 0.6, −0.8, 0.4, angle 1.23 rad) and translation (1000, −1000, 1000) mm, plus the origin. Default test limits were 35° and 0.20 mm with collar 0.30 mm and zone 3 mm.

- Both hollow topologies passed at 0° and 20° for staggers 0.25 and 0.5 on single rings and on a second ring sampled from the analytic scallop at half phase. The separate 1.2/1.85/2.5 mm two-ring fixture passed at phases 0, 0.25 and 0.5. The coplanar refinements above expose the remaining defect.
- Knife edges at 80°, 81°, 82°, 85°, 88°, 89°, 89.5° failed strictly monotonically for radial steps 0.08 and 1 mm and the 0.08 mm scalloped variant. All gaps rounded to 0.000000 mm.
- Subdivided axis overhangs returned FAIL at 28°, 35°, 45°, 60° (20° limit) and 90° (35° limit), gap 0 mm. Flat and rounded poles at 0.50 and 0.45 mm both preserved a passing 20° cone.
- The 350° C-crown with a 32°–42° through-slot and circular margin failed on angle alone at 59.977031° (gap 0.130823 mm, test limit 5 mm). Slots of 2° and 0.5° also failed above 59°.

HEAD and `team/V2-118` matched `1683f07392b521b794c17fd36141eacd7a65dbe6`. Delta `a925adf7..1683f073` changed only `ivn/crown_bottom.py`, `tests/test_v2_118_crown_margin_astra_hotfix.py` and `outputs/agent_mailbox/to_claude/V2-118_DONE.md`. Zero contract edits. Margin and tooth-step modules unchanged. Range and working-tree `git diff --check` passed.

Both runtimes resolved `ivn` and `ImplantVNLib` inside `AUDIT-V2118`. Python 3.9 AST passed on all four scoped Python files. Both ran `check_portability.py ivn slicer scripts` (0 violations), `check_windows_readiness.py ivn slicer scripts` (268 files, 0 findings) and `check_wp_gate.py --wp V2-118 --base main` (OK).

| Targeted pytest suites V2-118 hotfix + V2-100 emergence and margin QC | Passed | Failed | Skipped | Seconds |
|---|---:|---:|---:|---:|
| .venv 3.14.6, NumPy 2.5.5 | 97 | 0 | 0 | 45.01 |
| Headless PythonSlicer 3.9.10, NumPy 1.26.4 | 96 | 1 | 0 | 110.59 |

The sandbox denied `top` in the resource guard. Used `-n 1` in .venv and serial pytest 8.3.5 from the existing local `/private/tmp/audit_v201_probe/pt39` on PythonSlicer because xdist 3.9.0 fails to import on Python 3.9. No installations or source edits.

**Verification tier** — synthetic geometry and headless module smoke on both local demo bundles. All four `real_lower` / `real_upper` tests passed in each runtime using the specified demo directory, UTF-8 locale and worktree import paths. No GUI, Windows workstation run or clinical validation. Outputs remain ESTIMATED, draft_ai and subject to doctor confirmation.
