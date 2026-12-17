VERDICT: FAIL
Audited Commit SHA: 68cc4b1d
Finding Counts: P0: 0 | P1: 1 | P2: 3 | P3: 0

# AUDIT-V2113R2 — V2-113 R3 delta sign-off

Hold merge. Headless PythonSlicer fails three parameterizations of the same Ti-base regression test. The prior angulation error is resolved on the tested meshes. The remaining blocker is the test's assumption that both mesh backends produce walls at least 1 mm thick.

## Open findings

**P1-1 · Ti-base assertion fails on the target runtime.** Run PythonSlicer pytest on `tests/test_v2_113_*.py -k test_22`. Line 1343 expects PASS even at 0° for the 0.7 mm grid. Independent calls using the test's cylinders, parameters and 1 mm channel radius gave the following values in mm.

| Runtime | Grid | Faces | Outer clearance | Minimum wall | QC and summary |
|---|---:|---:|---:|---:|---|
| .venv marching tetrahedra | 0.7 | 8,884 | 3.770376 | 1.536879 | PASS |
| PythonSlicer VTK | 0.7 | 2,528 | 3.809462 | 0.989949 | FAIL |
| .venv marching tetrahedra | 0.4 | 27,860 | 4.378235 | 2.193119 | PASS |
| PythonSlicer VTK | 0.4 | 7,968 | 4.346122 | 2.000000 | PASS |

VTK reproduced each row at 0°, 0.5°, 1° and 5° in identity and SE(3) 1,000 mm seeds 0 and 2. No lateral perforation occurred. At 0° the limiting distance in `_min_non_shared_edge_clearance` is from the clipped inner edge (−2.590280, 1.219911, 0) to the outer surface (−3.290280, 1.919911, −1.20e−8), consistent with √2 × 0.7 mm. `ivn/crown_axis.py:2295–2302` correctly rejects this measurement against the 1 mm requirement. Keep that threshold. Review the coarse VTK rim classification and use a confirmed passing fixture for the angle control. The early assertion also skips the later 0.4 mm and perforation checks, which were run separately here.

**P2-1 · Five-segment fillets still pass as a flat.** In V2-113 test 24 use `_make_chamfered_stepped_collar_v_bevel_scanbody(asymmetry=.75, kink_deg=45., chamfer_width_mm=.010, fillet_segs=5)` with unchanged QC arguments. Closed manifold, Euler 2, zero self-intersections. Both runtimes return PASS with flat area 27.050681 mm² at identity and seeds 0 and 2. The original 1- and 3-segment cases correctly fail. The traversal in `ivn/bite.py:4287–4324` stops at four hops. Bound traversal by physical strip extent so refinement preserves the veto.

**P2-2 · Strict enclosure depends on vertex ordering.** Combine `make_cylinder(5,0,10,64)` with a reversed-winding `make_box((3,3,1),(4.5,4.5,3))`. Use test 25's channel arguments. The box crosses the cylinder (20 intersecting triangle pairs). On both runtimes, starting with (3,3,1) gives PASS with clearance 4.242641 mm in identity and seed 2. Reversing the eight box vertices and remapping indices preserves geometry yet raises `CrownAxisError`. Seed 0 rejects both orders. `ivn/crown_axis.py:525–554` checks unsigned vertex distances and casts rays from only one vertex. Reject intersecting shells before accepting enclosure. The original exterior and touching boxes raise correctly and the sealed 0.8 mm void fails QC.

**P2-3 · Combined hex prefix and pipe separator still accepted.** Substitute `0x0010|0x0020` or `(0x0010|0x0020)` for test 26's tag. Both runtimes accept the identifier, ridge diagnostics report `phi_free=True`, and TRE returns the input as `implant_id` with `phi_free=True`. Plain `0010|0020` and `(0x0010, 0x0020)` are blocked. The prefixed pattern omits the pipe supported by the numeric pattern in `ivn/phi_f06_guard.py:270–286`. Align separator handling and retain SHA-256 boundary tests. All original padded and comma-prefixed cases reject without echo.

## Other rechecks and sync

- **P1-2 closed.** Test 23 reports FAIL for the closed cusp and rod at −0.35 and −0.45 mm with positive area and no summary exception in three poses. A forged zero area still raises.
- **P3-1 closed.** Test 27 raises `SinusError` for both overflow fields. All three truncated-volume input combinations return UNKNOWN, no lower bound, readiness false and `SINUS_FOV_TRUNCATED`.
- **P1-1 controls.** Angulated hollow box, cylinder and scalloped margins pass test 21. The box retains 4.0 mm clearance and 1.5 mm wall. All four 3° lateral-window and bent-slot controls fail with 0.8 mm clearance and perforation on both runtimes.
- **Sync.** HEAD and `team/V2-113` resolve to `68cc4b1de2d4a8b29130ea578d977a352d40efba`. R3 is `374240af` on `d2f6313d`. The merge's second parent and merge base are `9fa5f7b5`. Live `main` had advanced to `e61d044d`. Both `git merge-tree --write-tree main HEAD` and the pinned-base check exit 0 (trees `111c8646` and `6fd8a2f3`). No contract edits in either delta.
- **Main invariants tested.** No failures in #140 V2-171, #147 V2-108, #149 V2-134 or #150 V2-122. `độ_nghiêng_30` survives the Unicode guard and ridge path. `nav_export.py` is byte-identical to the sync base. The only `guide_hug.py` change adds identifier validation. Tripod deduplication, insertion shadow and VTK parity checks pass where available. These checks cover the named suites on HEAD, without executing the prospective merge tree.

## Gates and verification tier

- Python 3.9 AST passed on 219 changed Python files in `d2f6313d..HEAD` and 15 in `main...HEAD`. Portability found zero violations. Windows readiness found zero issues across 300 files (advisory). `check_wp_gate.py --wp V2-113 --base main` passed.
- `git diff --check` and the R3-only and `main...HEAD` checks pass. The full `d2f6313d..HEAD` check exits 2 for six extra EOF blank lines in V2-103/106/108/115/120/133 tests. All six reproduce in `d2f6313d..9fa5f7b5` alone.
- **Synthetic and local demo backend tests on macOS.** Ran `tests/test_v2_{113,134,108,122,171}_*.py` with the worktree and Slicer module on PYTHONPATH. Both interpreters imported this worktree's `ivn`. The sandbox denied `top` in resource_guard. .venv 3.14.6 with one worker gave **440 passed, 1 VTK-only skip** in 93.19 s. Headless PythonSlicer 3.9.10 ran serially with existing external pytest 8.3.5 (no bundled pytest or compatible xdist) and gave **438 passed, 3 failed** in 172.03 s. The VTK-only check passed there.
- Both runtimes exercised `real_lower` and `real_upper` in the V2-108 and V2-134 smokes with the requested local bundle directory, en_US.UTF-8 locale and PYTHONUTF8=1.
- **Headless PythonSlicer demo checks.** `scripts/slicer_prosthetic_print_check.py` passed on lower and upper (130,902 and 133,228 faces, each one component, Euler 2, zero self-intersections). `scripts/slicer_sinus_graft_check.py` passed with graft volumes 19.372 and 19.572 mm³ respectively, plus 12.998 mm³ for the simulated lower bone support. Both seeds per case retained UNKNOWN RBH and blocked lift. No GUI, Windows workstation or clinical validation.
