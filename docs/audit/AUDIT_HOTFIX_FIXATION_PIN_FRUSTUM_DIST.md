VERDICT: PASS (R2 @ 4fb2a17b)
P0: 0 | P1: 0 | P2: 0 | P3: 2
R1 @ 0283d0e2 (superseded): FAIL · P0: 0 | P1: 3 | P2: 1 | P3: 0. See the R2 section at the end.

# Step 5 audit of HOTFIX-FIXATION-PIN-FRUSTUM-DIST

OpenAI Codex · codex2 · 2026-12-19 · macOS

Audited `0283d0e268ae79de13898c7d3124f480ccdd511a` against `b65d31dd7bcda7e56951883e4a06d38d881d95c2`.

**Hold merge.** The seven seeded false collisions disappeared. A new parallel-branch regression misses a genuine overlap. Exact cap contact can also be lost, and the skew solver can return an uncertified clearance that changes under rigid motion. All three cases passed through the public QC evaluator with an incorrect `passed=True` on both runtimes. These are adversarial numerical cases. Severity follows the collision-miss precedent in [AUDIT_V2145, P1-2](AUDIT_V2145.md).

## Blocking findings

All lengths below are in mm. Each public probe used one `FixationPinSpec` with radius 1, zero offset and overextension, one `PlannedImplantObstacleSpec`, and the test's `_make_closed_box` helper. Call `evaluate_fixation_pin_qc` with `FixationPinThresholds(1, 0., 100., 90., limit, 0., 0., 0.)` in declaration order. Each result survived `qc.validate()` with empty failure reasons and `implant_collision=False`. The expected reason in each case is `IMPLANT_CLEARANCE_VIOLATION` (lines 1082–1085).

### P1-1 · New false negative on a short parallel taper

`ivn/fixation_pin_qc.py:2038–2050, 2051–2068`

- Pin starts at `(0,0,-4)`, direction `+Z`, depth 10. Implant centers are `(2.499999997,0,0)` and `(2.499999997,0,1e-8)`, radii 0.5 and 1.5. Box bounds are `(-10,10,-10,10,-3,8)`, limit 0. The implant length exceeds the validator's `1e-9` minimum.
- At `z = 1e-8 · (1 − 1e-9)`, the point `(0.999999999,0,z)` is inside both solids. Its implant radial distance is 1.499999998 against radius 1.499999999. Base returned `(0.0, True)`. HEAD returns `(2.999999804131903e-9, False)` on both runtimes. Swapping the solids in the helper restores the hit.
- At the upper endpoint, `((4 + 1e-8) − 4) / 1e-8` rounds to `0.999999993922529`. The new denominator shrinks the tested end radius enough to miss overlap. The subsequent vertex-to-edge distances cannot detect crossing edges. Preserve the exact endpoint radii and use a robust polygon overlap test before measuring separation. Retest both argument orders.

### P1-2 · Exact coincident caps classified as separated

`ivn/fixation_pin_qc.py:2033–2045, 2066–2068`

- Pin starts at the origin with raw direction `(9,40,0)`, depth 9963. Implant centers are `(2187,9720,0)` and `(2196,9760,0)`, radii 1 and 0.5. Box bounds are `(-3000,3000,2,9800,-20,20)`, limit 0.
- The direction has norm 41, and `9963 = 243 × 41`. The pin tip is exactly the first implant center. Both base and HEAD return `(1.8189894035458565e-12, False)` instead of `(0.0, True)`. A second pin with the same raw direction and depth 5 at that center also reproduces the miss.
- After normalization the dot product gives `s0 = 9963.000000000002`. The overlap test is skipped, and one ULP exceeds the fixed contact tolerance. Resolve uncertain axial comparisons using an error bound and a more precise predicate. Keep the physical contact tolerance unchanged.

### P1-3 · A positive lower bound does not certify the reported distance

`ivn/fixation_pin_qc.py:2119–2124, 2339–2352`

Use two cylinders of length 10 and radius 1 with the following float64 starts and directions, in order.

| Solid | Start | Direction |
|---|---|---|
| A | `(-1e-7, 0, -10)` | `(1e-8, 0, 1)` |
| B | `(-1, -1, h)` | `(0, 7e-9, 1)` |

Independent bounds use the highest point of A's top rim and the lowest point of B's bottom rim. For normalized axes `(s,0,c)` and `(0,t,d)`, take `a = pA + 10 uA + (-c,0,s)` and `b = pB + (0,d,-t)`. The Z projection `b.z − a.z` bounds separation below and `‖b − a‖` bounds it above. With 65-digit decimal arithmetic on the binary64 inputs and `h=1.82e-8`, these bounds enclose the exact distance in `[1.200000500000001, 1.200000500000003]e-9`.

| Pose or argument order | Python 3.14.6 | PythonSlicer 3.9.10 |
|---|---:|---:|
| A, B | 3.0942004514e-9 | 8.0116802081e-9 |
| B, A | 1.1999989021e-9 | 2.3263705968e-9 |
| A, B rotated by Q | **0, collision** | 3.2597784028e-9 |
| Same rotation plus `(0,0,2000)` | 2.3233580393e-9 | 9.0786565821e-9 |

`Q = [[0.6,0,0.8],[0,1,0],[-0.8,0,0.6]]` acts on starts and axes. All other rows report separation. On Python 3.14.6 the first call exits at line 2350 with `LB=1.1999983229e-9`, `UB=3.0942004514e-9`, and `gap_tol=2.2737367544e-13`. The restart fallback bypasses the gap check. Rotation alone takes line 2352 with no positive lower bound. Both accuracy and SE(3) requirements fail.

For the public probe set `h=2.7e-8`, use A as the pin and implant endpoints `pB, pB+10 uB`, box `(-10,10,-10,10,-8,8)`, limit `1.2e-8`. The same rim bounds give about `1.00000005e-8`, below the effective cutoff `1.1e-8`. QC reports `1.31627864e-8` and `1.59086433e-8`, respectively. Require a tight bracket on every distance return. Use bounded refinement for nearly parallel rims and surface unresolved cases explicitly if certification fails.

## P2-1 · Test coverage overstates independence and rigid-motion checks

`tests/test_hotfix_fixation_pin_frustum_dist.py:101–110, 948–970` reuses production axis and point projections in the purported independent certificate. The random fallback accepts a distance anywhere inside a potentially wide bracket. The 1,200-pair test selects `cat = i % 6` and transforms only `i % 6 == 0`, so it transforms category 0 exclusively. Its exact zero-gap transformed cases receive no assertion. The separate 600-pair test does exercise other poses. Add independent analytic rim and endpoint regressions, require a narrow bracket and check every category including transformed contact.

## Verification record

- Detached HEAD matched the requested SHA. Both commits in the range touch only `ivn/fixation_pin_qc.py` (+457/−115) and `tests/test_hotfix_fixation_pin_frustum_dist.py` (+970). No changes to `tests/contracts/` or `tests/test_v2_215*`. `git diff --check` clean. Both files passed `ast.parse(feature_version=(3,9))` with zero bare exception handlers.
- Both interpreters imported `ivn` from `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-HOTFIX-FIXATION-PIN/ivn/__init__.py`. Sequential command with cache writing disabled was `python -m pytest -o addopts='' -q tests/test_hotfix_fixation_pin_frustum_dist.py tests/test_v2_215*.py`. Shared venv, Python 3.14.6 and NumPy 2.5.5, **80 passed in 27.40s**. Default and explicit two-file runs of `python scripts/check_portability.py` each reported **0 violations**.
- Headless PythonSlicer 3.9.10 with NumPy 1.26.4 and cached pytest 8.4.2 ran the same selection using `LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1`. **80 passed in 310.46s** including both local #215 demo cases, zero skips. No packages installed. The three independent public probes above also reproduced on this runtime.
- Base loaded in memory from Git. Seed 42 indices 160, 1326, 1720, 4468 and seed 123 indices 4736, 8656, 9447 changed from false zero to positive distances. For 1,000 independent dyadic tetrahedra, exact integer signed minors and the containment result agreed in all cases, including 57 strictly enclosing the origin.
- Python 3.14 controls used seed 118803, 40 rotations per family with 2,000 mm translations and both orders. All 400 overlap, grazing, cap, containment and tapered-side contact calls returned `(0.0, True)`. Maximum errors for 80 skew-cylinder calls at 5.426332338031 and 80 tapered-side calls at 0.125 were `1.22e-13` and `1.01e-13`, respectively. Slowest control took 0.121 s. No hang observed. Static limits per pair are three GJK runs of 256 iterations, at most 14 Brent searches of 80 iterations and five projection runs of 256 iterations.
- Geometry evidence is synthetic. The two local demo cases `real_lower` and `real_upper` exercise the #215 socket adapter. No clinical acceptance or workstation validation is claimed. Source and tests stayed unchanged. No commit.

---

# R2 · Step 5 re-audit @ `4fb2a17b25648950ce9c3e62b761cc437a50ee82`

Claude Opus 5.5 (High, max5x) · independent session, different vendor from codex2 · 2026-12-19 · macOS

**R2 VERDICT: PASS. P0: 0 | P1: 0 | P2: 0 | P3: 2.** All three Codex R1 P1 findings and the R1 P2 are closed. Source and tests were only read, never edited. No commit.

## Gate checks

- `git rev-parse HEAD` = `4fb2a17b…`. `git diff --stat b65d31dd..HEAD` lists exactly 2 files: `ivn/fixation_pin_qc.py` (+1128/−134 cumulative) and `tests/test_hotfix_fixation_pin_frustum_dist.py` (+1605). Commits in range: 9529fad6, 0283d0e2, 9c373b0b, 4fb2a17b.
- No changes to `tests/contracts/*` or `tests/test_v2_215*`. `git diff --check` is clean.
- `ast.parse(feature_version=(3,9))` succeeds on both files, with 0 bare `except:` handlers.
- `python scripts/check_portability.py` reports **0 portability violations**.
- Pytest command: `PYTHONPATH=… .venv/bin/pytest -o addopts='' -q tests/test_hotfix_fixation_pin_frustum_dist.py tests/test_v2_215*.py`, sequential (no `-n`), Python 3.14.6 and NumPy 2.5.5. Result: **90 passed in 26.88 s**.
  - An earlier run of the same command, while host load average was about 58, failed in only one test (`test_1200_…_bounded_latency`): one wall-clock assert at line 1155 measured 1.33 s against its 1.0 s limit. The rerun on a quieter host passed. This is not a correctness failure; see P3-2.

## Independent replay of Codex R1 counterexamples

The replay used my own script, which does not reuse the repo test helpers. It ran on both the venv (Py 3.14.6 / NumPy 2.5.5) and headless PythonSlicer 3.9.10 / NumPy 1.26.4 with `LANG/LC_ALL=en_US.UTF-8 PYTHONUTF8=1`. Both runtimes gave identical results; the largest difference was 1.8e-16 on one row.

| Finding | R1 result | R2 result @ 4fb2a17b | Status |
|---|---|---|---|
| P1-1 short parallel taper (`2.499999997`, L2=1e-8, r 0.5→1.5) | `(2.999999804e-9, False)`, QC pass | `(0.0, True)` in both argument orders. Public QC: `passed=False`, `('IMPLANT_CLEARANCE_VIOLATION',)`, `implant_collision=True`, 0.0. The antiparallel/reversed implant variant behaves the same. | **Closed** |
| P1-2 exact coincident cap, dir (9,40,0), depth 9963 | `(1.819e-12, False)`, QC pass | Public QC: collision, `IMPLANT_CLEARANCE_VIOLATION`, 0.0. Pin-pair variant (depth 5 at the tip): `collision=True`, 0.0. Five extra integer-norm directions — (3,4,0), (20,21,0), (2,3,6), (1,4,8), (12,16,21) — each in both pin orientations: all collision. Separations of 2e-12, 5e-12 and 1e-11 mm still separate, so `_CONTACT_TOL_MM = 1e-12` was **not** inflated. | **Closed** |
| P1-3 near-parallel rims, h=1.82e-8 | 1.2e-9…9.1e-9 spread; rotation gave a false 0/collision | Decimal(65) rim bracket [1.2000005e-9, 1.2000005e-9]. The table below shows A,B / B,A / rotated by Q / Q + (0,0,2000) / Q·B,A / Q + (1500,−1500,1500), all with `col=False`. Max error 2.3e-14 mm, latency ≤ 0.08 s. | **Closed** |
| P1-3 public probe, h=2.7e-8, limit 1.2e-8 | QC pass at 1.316e-8 | Bracket is 1.00000005e-8; reported 9.99999905e-9. QC: `IMPLANT_CLEARANCE_VIOLATION`. All 6 poses agree within 2.2e-14 mm. | **Closed** |
| P2-1 test independence / SE(3) coverage | category 0 only | The SE(3) block now uses stride 5, coprime to 6, and asserts all 6 categories were seen. It asserts transformed contact (gap ≤ −1e-6 must collide; gap 0 must collide or be ≤ `tr_tol`). Added independent Decimal rim/endpoint regressions (`test_codex_p1_3_independent_decimal_rim_and_endpoint_regressions`). A fail-closed `UNCERTIFIED_SEPARATION` test was also added. | **Closed** (residual note in P3-2) |

P1-3 reported distances (×1e-9 mm, exact value 1.2000005). All rows returned `col=False`.

| Row | Reported |
|---|---:|
| AB | 1.199998323 |
| BA | 1.199998902 |
| Q·AB | 1.199997435 |
| Q·AB + 2000 | 1.199977895 |
| Q·BA | 1.199997836 |
| Q·BA + 1500 | 1.199988066 / 1.199988244 (Py3.14 / Py3.9) |

Code-level confirmation:
- Parallel branch (`|u1×u2|·max_dim ≤ 1e-14`, line 2240): it now uses exact rational arithmetic (`_parallel_frustum_distance_exact`), with exact endpoint radii (`_rad_at` returns `ra`/`rb` at interval ends). It brackets `s0` and `d_perp` with 192-bit sqrt bounds. The overlap test checks both ends of the axial overlap interval. That is sufficient: `r1+r2` is linear in t, so its maximum over the interval lies at an end.
- Non-parallel path: every separated return requires `best_lb > TOL + err_lb` **and** `ub − lb ≤ gap_tol`. Otherwise it goes through `_exact_deadzone_cert` (rational dual LB), or contact with `ub ≤ TOL`. The path otherwise ends in `raise FixationPinError("…UNCERTIFIED_SEPARATION")` (line 2870). The R1 restart-fallback bypass of the gap check is gone.

## Fuzz: 500 pairs × 2 argument orders, seed 20261219, independent oracle

The oracle is my own code and shares nothing with production:
- 2D trapezoid projection with alternating projections, Nelder–Mead polish, and a primal upper bound.
- Closed-form support-function dual lower bound `−h_A(n) − h_B(−n)`, refined on the sphere.
- For axis-aligned parallel/antiparallel pairs, a Decimal(60) 2D trapezoid oracle using SAT plus vertex–edge distance.
- For `contact_built` pairs, the exact gap g is constructed from support hyperplanes (g ∈ {−1e-6, −1e-10, 0, 5e-13, 1e-12, 3e-12, 1e-10, 1e-8, 0.2}).

Cases included lengths 1e-8…9963 mm, tapers down to r = 1e-6, translations up to 3000 mm, and tilts from 1e-16 to 1e-5.

| Category | n | Missed collision (truth ≤ 1e-12) | False collision | Exceptions / UNCERTIFIED | Max over-estimate (mm) | Max latency (s) |
|---|---:|---:|---:|---:|---:|---:|
| par_axis (exact Decimal oracle) | 63 | 0 | 0 | 0 | 3.6e-15 | 0.0009 |
| antipar_axis (exact Decimal oracle) | 63 | 0 | 0 | 0 | 3.6e-15 | 0.0009 |
| par_rot | 63 | 0 | 0 | 0 | 8.1e-13 | 0.002 |
| antipar_rot | 63 | 0 | 0 | 0 | 8.0e-13 | 0.002 |
| neartilt (1e-16…1e-5) | 62 | 0 | 0 | 0 | 1.1e-12 | 0.009 |
| skew | 62 | 0 | 0 | 0 | 1.2e-11 | 0.035 |
| taper (extreme) | 62 | 0 | 0 | 0 | 2.8e-12 | 0.012 |
| contact_built | 62 | 0 | 0 | 0 | 1.07e-10 | 0.012 |

**Totals: 0 missed collisions, 0 false collisions, 0 `UNCERTIFIED_SEPARATION` or other exceptions, and 0 reported distances more than 1e-9 mm above the oracle upper bound.**

Distance error (max |reported − truth|) was 5.2e-13 mm on both exact parallel categories and ≤ 1.7e-12 mm on the rotated ones; in the other four categories it equals the max over-estimate above.

The only over-estimates above 1e-11 mm are the three cases with a 9963 mm pin or a 1e4 mm offset; see P3-1.

DoS / bit-length probe: subnormal rel and lengths, |rel| near 1e-300 against 3e3 mm, tilt 1e-300, tilt 1e-17 in the 1.5e-12 dead zone, and subnormal axis components. Every case returned in ≤ 10 ms on both runtimes. `_frustum_dual_lb_exact_lo` with mixed 5e-324 / 1e-300 / 3e3 inputs took 0.8–1.8 ms. All `Fraction` operands come from float64 inputs, so bit length is bounded by the 2^±1074 exponent range. No unbounded loops: GJK ≤ 256 iterations, Brent ≤ 80, projection refinement ≤ 256 × 5 seeds, snap ≤ 32, facing-cap ≤ 12.

## Findings (R2)

### P3-1 · Certificate width scales with model size (informational)

`ivn/fixation_pin_qc.py:2246–2248`

The tolerance is `gap_tol = max(1e-13, 128·ulp(max(L1, L2, r, |rel|)))`. At about 1e4 mm it is about 2.3e-10 mm. Three fuzz pairs with a 9963 mm pin reported up to 1.07e-10 mm above the exact gap:
- 0.2 mm reported as 0.200000000075
- 1e-10 mm reported as 2.07e-10
- one skew pair 1.2e-11 mm above the oracle upper bound

All three are inside the module's own bracket and inside the suite's ≤ 1e-9 mm contract. None is a missed contact. At clinical scale (L, |rel| ≤ 100 mm), `gap_tol` is about 1.8e-12 mm. No action is required. Optionally, document that the reported clearance is within `gap_tol` above the true value.

### P3-2 · Test robustness and independence residue

`tests/test_hotfix_fixation_pin_frustum_dist.py`

- **Flaky timing assert.** Line 1155 asserts `time.perf_counter() - t0 < 1.0`. It failed once at 1.33 s under host load average ~58, then passed in 26.88 s total when the host was quieter. A wall-clock assert in a correctness test is load-sensitive. Suggest a CPU-time or iteration budget, or a looser guard.
- **Mirrored oracles.** Several `_indep_*` helpers still mirror production structure, e.g. `_indep_frustum_support_pt` with the same exact-cross fallback. Their tolerance (`max(1e-9, 256·ulp)`) is loose compared with the achieved ~1e-12.
- **Mitigation.** The new Decimal rim bounds and the exact-gap constructions do give genuinely independent anchors. This does not block merge.

## Verification level

- Synthetic geometry only, on two runtimes: the venv (Py 3.14.6) and headless PythonSlicer 3.9.10.
- The `test_v2_215*` cases (including the local `real_lower` / `real_upper` socket-adapter demos) pass in the venv run. The PythonSlicer run here covered the replay and DoS scripts, not the full pytest selection.
- No clinical acceptance, Windows run, or workstation validation is claimed.
- Scratch scripts are outside the repo in `/tmp/r2audit_4fb2/`: `replay.py`, `fuzz.py`, `dos.py`, `gen_cases.py`, `inspect_cases.py`.
- Only this audit file was modified, and it is uncommitted.
