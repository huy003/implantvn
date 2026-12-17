VERDICT: FAIL
Audited Commit SHA: 6da6fb3d
Finding Counts: P0: 1 | P1: 0 | P2: 2 | P3: 0

# V2-160 R2 independent delta audit

**Hold sign-off.** Both runtimes pass the eight original repros. A new sliver orientation still produces false clearance in both core QC and Slicer diagnostics. The two P2s cover an additional contact geometry and a pre-existing PythonSlicer test failure.

## Open findings

### P0-1 — Interior projection on a sliver can still produce a false PASS

`ivn/frenum_palatal_extension_qc.py:1313–1344,1465–1471`. The three edge checks bound the error for exterior projections. For an interior projection, computing two ill-conditioned barycentric weights and reconstructing the projected point can introduce a large error along the long edge. The closest edge can also be farther away than the required clearance.

Reproduce with the test module's `_random_se3(seed, t_norm=1000.0)`. Use `h = L * 1e-8`, `req = .05*h`, and the following outward tetrahedron and landmark in mm.

```python
V = np.array([[0., 0., 0.], [L, 0., 0.], [.51234567*L, h, 0.], [.39*L, .25*h, .12*L]])
F = np.array([[0,2,1], [0,1,3], [1,2,3], [2,0,3]])
p = np.array([.45*L, .34*h, -.01*h])
R, t = _random_se3(seed, t_norm=1000.0)
vertices, x = V @ R.T + t, R @ p + t
```

Evaluate `vertices, F` with one `mental_nerve_emergence` polyline `(tuple(x), tuple(x))`, clearance `req`, thresholds `(0., req, 0., 1.5, 12.)`, edge thickness 2, depth 5 and no plane. Both runtimes returned the same results below with valid topology. Extending the second endpoint to `R @ (p - [0.,0.,1.]) + t` reproduced both false passes.

| L / seed | Required mm | Independent distance mm | QC distance mm | Expected | Core / diagnostics |
|---|---:|---:|---:|---|---|
| 100 / 21602 | 5e-8 | 9.99998930e-9 | 1.29454370e-7 | FAIL | PASS / PASS |
| 1e9 / 21611 | 0.5 | 0.09999998838 | 2.64156791007 | FAIL | PASS / PASS |

The oracle used exact rational arithmetic on the transformed float inputs before the final square root. The projection onto face 012 had positive weights approximately (0.3842, 0.2758, 0.34), with the query and fourth vertex on opposite sides. Thus the plane distance is the true distance. Both untransformed cases correctly failed. Across seeds 21600–21631, the 100 mm fixture falsely passed 17/32 times on each runtime. The 1e9 mm case is an extreme permitted input and the smaller fixture uses a submicron threshold. Neither establishes clinical incidence.

Use a robust inside-face predicate and perpendicular distance with a higher-precision fallback for ill-conditioned faces. Retain edge checks and cover both endpoint forms above.

### P2-1 — Interior edge-to-edge contact escapes the component check

`ivn/frenum_palatal_extension_qc.py:1199–1245`. Combine two tetrahedra with faces `F` and `F+4` above. Use vertices `[(-3,0,0),(3,0,0),(0,-1,-3),(0,1,-3)]` and `[(0,-2,0),(0,2,0),(-1,0,3),(1,0,3)]`. Their first edges touch at the origin without a vertex on the opposite surface. With no relief structures, both runtimes report valid topology, volume 10 and PASS/PASS. Shifting the second component by +0.001 mm in z passes and −0.001 mm fails. Include edge-interior contact in the component proximity test.

### P2-2 — Full PythonSlicer suite fails the existing volume assertion

`tests/test_v2_160_frenum_and_palatal_extension_qc.py:740`, test_05, seed 16007. PythonSlicer yields 1439.999999999987 versus 1440 mm³, drift 1.29602995e-11 against strict <1e-11. Repeated in isolation and with the base core at `9c9f508a`. Exact signed volume of the rounded transformed vertices already differs by 1.29829982e-11 mm³. QC status stays PASS. Compare volume to the transformed-input oracle and keep decision checks separate.

## Original findings replayed on both runtimes

| ID | Observed result |
|---|---|
| P0-1 | Original zero-length gaps measured 1.00000036e-7, 4.00000143e-7 and 8.00000285e-7 mm, all FAIL/FAIL. The 200-rotation edge sweeps at 1e-8 and 0.01 mm passed. Interior case remains open above. |
| P1-1 | Both validators rejected contradictory flags in both directions, zeroed margins hiding deficits through 0.9 mm, and area 1e-4 with volume 2.9e-6. Additional one-ULP aggregate edits and forged margins for both anatomy groups rejected. At areas 1e-180 to 1e16, 0.95× sphere volume passed and 1.00001× and 30.8× failed. |
| P2-1 | Nested boxes and vertex contact rejected, disjoint control volume 400 mm³. Edge contact remains open above. |
| P2-2 | 150 and 256 cases × six structures passed, 257 rejected. |
| P2-3 | 1500 mm cube volume 3.375e9 mm³ and distant polyline clearance >1.13e9 mm accepted. |
| P2-4 | Both tested DICOM geometry names rejected without echo at spec, open/closed case and diagnostics entry. |
| P3-1 | Masked vertex and face containers and rows rejected. |
| P3-2 | Odd face count rejected by both validators, negative zeros normalized, reason lists independent. |

## Scope and verification tier

- HEAD and `team/V2-160` matched `6da6fb3d2513ef55d008d64396176f4a72c5685a`. Delta `9c9f508a..6da6fb3d` modified only the core, Slicer step, V2-160 test and DONE note. Zero contract edits. The sole tracked test path above omits `relief_` from the requested filename.
- Both runtimes imported the audit worktree. Python 3.9 AST passed on all three files. Portability had 0 violations and Windows readiness had 0 findings over 276 files. WP gate `--wp V2-160 --base main` passed on both, rechecked at main `0e292d08`. Delta and working-tree `git diff --check` were clean.
- macOS full module, no skips. Shared .venv 3.14.6 with NumPy 2.5.5 passed 47/47 in 15.07 s. Headless PythonSlicer 3.9.10 with NumPy 1.26.4 passed 46/47 in 42.78 s. The sandbox denied resource_guard access to `top`. Direct runs used one worker in .venv and serial pytest 8.3.5 from existing local packages in PythonSlicer because installed xdist 3.9.0 fails to import on Python 3.9.
- **Tier: synthetic analytical probes plus local real_lower and real_upper headless module smoke on both runtimes.** Raw open IOS failed closed. Synthetic slabs anchored to each real scan's bounds passed the clearance control and failed the intended lower impingement or upper overextension check. The 1000 mm pose, strict JSON and ReviewGraph immutability checks passed. Diagnostics remained ESTIMATED / draft_ai with doctor confirmation required. No GUI, Windows workstation or clinical validation.
