VERDICT: FAIL
Audited Commit SHA: 2066e470
Finding Counts: P0: 0 | P1: 4 | P2: 3 | P3: 0

# AUDIT-V2147R · V2-147 R2 delta sign-off

**Block sign-off.** The original surface-contact false pass is fixed. Both runtimes passed the full requested test file. Seven independent variations still changed a decision incorrectly, including a missed 1 mm bone obstruction and a rigid-motion verdict flip. Counts cover open findings only.

## Scope and verification tier

- Clean initial worktree `team/AUDIT-V2147`. HEAD and `team/V2-147` both resolved to `2066e4708fbb39c356080f3aff314a5fbc868bf8`. The single commit in `7b3842f1..2066e470` modified exactly `ivn/gbr_tenting_qc.py` (core), `slicer/ImplantVN/ImplantVNLib/logic/gbr_tenting_step.py` (wrapper), `tests/test_v2_147_gbr_tenting_screw_and_membrane_space_qc.py` and `outputs/agent_mailbox/to_claude/V2-147_DONE.md`. Zero contract changes.
- **Synthetic analytical probes plus local headless macOS smoke on both BlueSky samples.** ESTIMATED, draft_ai. No GUI, Windows workstation, full repository suite, clinical validation or threshold approval.
- Both interpreters imported `ivn`, core, wrapper and test from `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2147`. Used `PYTHONPATH="$PWD:$PWD/slicer/ImplantVN"`, `LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1` and `IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`. Bytecode and pytest cache disabled. Sandbox denied `top` in resource_guard, so runs used the requested single-worker fallback.
- Shared `.venv` Python 3.14.6, NumPy 2.5.5, pytest 9.2.0, `-q -n 1` ran **75 passed, 0 skipped in 40.16 s**. Headless PythonSlicer 3.9.10, NumPy 1.26.4, serial `pytest.main` ran **75 passed, 0 skipped in 91.39 s**. Slicer lacks xdist and used existing pytest 8.3.5 from `/private/tmp/audit_v201_probe/pt39` with plugin autoload disabled.
- Both runtimes passed `ast.parse(feature_version=(3, 9))` on all three Python files, `scripts/check_portability.py ivn slicer scripts` (0 violations), `scripts/check_windows_readiness.py ivn slicer scripts` (276 files, 0 findings, advisory), and `scripts/check_wp_gate.py --wp V2-147 --base main` (OK, main at `3062dfac`).

## Replay of all 12 original findings

Results agree across runtimes. Independent synthetic replays used the [original setup and examples](AUDIT_V2147.md#reproduction-setup) in CBCT_LPS mm. Pose numbers use `t._transform_scene_se3(seed, screws, bone, targets, obstacles)` with `assert_rigid` and 1000 mm translation. Main controls included identity and seeds 1, 9 and 313.

| Original | R2 result on the original inputs |
|---|---|
| P0-1 | Both face-grazing axes at Z = 6 have zero purchase and FAIL. Edge grazing at X = ±12 also gives zero. |
| P1-1 | Both validators rejected the 9.5 mm fabrication, forged occlusion, 3V/1F and unknown SHA, including independent wrapper checks with class validation disabled. Matching explicit mesh passed. Mismatched and partial sources were rejected. |
| P1-2 | Nested outward shells failed topology. Reversed inner shell gave 1 mm purchase and 5 mm protrusion. A third outward island with Y in [−6,−2] gave 6 purchase, 2 gap and 0 protrusion at length 11. |
| P1-3 | Two blocks gave 5 purchase, 1 internal gap, 0 protrusion and PASS. |
| P1-4 | Original ±9e7 segment gave −0.06 with and without midpoint at identity. ±90 gave −2 within 1e−13 at seed 9. |
| P1-5 | Renaming A to C kept shaft clearance +0.04. Original 1 mm heads now correctly FAIL on separate head contact (−0.21736 reported). With 0.75 mm heads both orders PASS. |
| P1-6 | Height stayed 4 after adding the lower support. |
| P1-7 | Test 17 remains a phantom. Test 29 ran both segmented mask ROIs and mask-derived obstacle polylines. Both paired plans failed. The conformal lower plan failed obstacle clearance and upper passed. Both overlong plans failed at 1.8 mm protrusion. Pose comparisons passed at 1e−11 and ReviewGraph stayed unchanged. The plans and obstacle radius choices are test fixtures. |
| P2-1 | Z = 4 gave √32 and PASS. Z = 4 + 1e−9 gave 8 and FAIL. Square permutations retained 6. |
| P2-2 | Length 11 + 5e−9 preserved the excess and failed at zero limit. Zero purchase failed at minimum 1e−10. |
| P2-3 | Shaft/head clearances were 2.5/−1 for the pair and 0.45/−0.30 for the obstacle. Both failed with separate diagnostics. |
| P3-1 | `git diff --check`, `git diff --check 7b3842f1..2066e470` and original `git diff --check 9bbd2f86...HEAD` all exited 0. |

## Open findings on both runtimes

Use `run`, `pair`, `B`, `join`, `box`, `D`, `O`, `diag` and `replace` from the linked setup. The wrapper returned the same verdict as the core in every reproduction below.

### P1-R1 · Surface tolerance hides a full bone interval

Core lines 1321–1338, 1480–1481 and 2924–2946. Run `run(b=join(B,box(-1,1e-7,1,2,-1,1)),dt=(D("DT1",(0,0,0),2.),))`. The +Y ray crosses the second solid strictly inside for 1 mm, above the 1e−5 occlusion limit. Actual result is unoccluded, 3 mm thickness and PASS. Changing the X maximum to 4e−7 restores occlusion and FAIL. Both reproduce at seed 9. The surface band maps uncertainty to outside, which clears the obstruction. Distinguish uncertain contact from exterior space before granting coverage.

### P1-R2 · Verified geometry still permits a changed purchase verdict

Core lines 147–148, 3333–3348 and 3397–3418. Wrapper lines 674–675, 756, 851–852 and 895.

```python
q = run(min_intraosseous_purchase_mm=4.5000000047)
rows = tuple(replace(m, intraosseous_purchase_mm=4.5000000003) for m in q.per_screw)
f = replace(q, per_screw=rows, min_intraosseous_purchase_mm=4.5000000003,
            passed=True, status="PASS", failure_reasons=())
f.validate()
print(q.status, diag(f)["status"], diag(f, bone_vertices_lps=B[0], bone_faces=B[1])["status"])
```

Observed `FAIL PASS PASS` with unchanged SHA and no patching. True purchase 4.5 is below the effective cutoff of about 4.5000000002. Both validators tolerate the edit and then use submitted rows to decide. Derive the verdict from recomputed evidence even when a row is numerically close.

### P1-R3 · Oblique tangency changes verdict under rigid motion

Core lines 2038–2042, 2070–2130 and 2236–2256. Use the original P1-5 A and B with both head radii 0.75, B head at `(0.33070999842743454,1.5975644077192455,1.4548290388129783)` and minimum inter-screw clearance 0. This removes the original 0.04 gap along `n=(cos(1.3),0,sin(1.3))`. A's barrel and B's near rim share the supporting point `(0,1.5,0)+0.75*n` within 3e−17 mm. Expected zero within tolerance and PASS.

Both measured −0.014608374 shaft clearance and FAIL at identity. Python 3.14.6 seed 11 gave +6.66e−10 and PASS. PythonSlicer seed 2 gave +1.40e−10 and PASS. Each runtime failed the other's passing pose. GJK can return an unresolved upper bound as separation, while sampled penetration overstates contact. Require a converged bound or report uncertainty.

### P1-R4 · Sloped head disks give too little convex coverage

Core lines 2511–2540. Run `run((pair(8,(-4,4),y=4)[0],pair(6,(-4,4),y=2)[1]),dt=(D("DT1",(0,0,0),3.2),))`. The two +X rims at (−2.5,4,0) and (5.5,2,0) reach X = 0 at weight 5/16 on the lower disk. This is the minimum feasible lower weight, so the upper hull reaches 3.375 and should PASS. Identity and seed 9 give 3 and FAIL. The capsule uses the nearest centerline parameter 1/2. Maximize height over feasible disk weights or explicitly revise the claimed hull model.

### P2-R1 · Long oblique obstacle changes verdict when subdivided

Core lines 1593–1609. Set `o=O("OBS","ian_canal",tuple((x-3.5,-1,.75*x+1.25) for x in (-90000000,22000000)),.05)` and call `run(obs=(o,),min_obstacle_clearance_mm=.2000000015)`. The radial distance is 1.25/1.25 = 1, so clearance 0.2 falls below the tolerance-adjusted 0.2000000005. Measured 0.20000000149011604 and PASS. Inserting x = 0 on the identical line gives 0.2 and FAIL. This is an extreme accepted scale. Bound the residual error when shifting a distant anchor.

### P2-R2 · A positive Dekker result still loses the Gabriel edge

Core lines 2369–2373. Repeat P2-1 at Z = 4 + 3e−11. Dekker and exact rational arithmetic agree on a positive dot of 2.4000001986e−10. The 3.2e−10 tolerance excludes the 8 mm edge. Measured 5.6568542495 and PASS at limit 7 in identity and seed 9. Z = 4 + 5e−11 restores 8 and FAIL. Preserve the resolved sign or flag a decision-sensitive tie.

### P2-R3 · Endpoint snapping still masks excess at longer lengths

Core lines 1451–1466. Run `run(pair(203+1.5e-9),box(-12,12,-200,0,-6,6),max_apical_overpenetration_mm=0.)`. The excess 1.5e−9 exceeds the 1e−9 decision tolerance. The 2.03e−9 merge window yields 200.0000000015 purchase, zero excess and PASS at identity and seed 9. Keep the measured exit separate from endpoint merging. This is a synthetic length stress case.
