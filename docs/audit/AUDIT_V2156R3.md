VERDICT: FAIL

Audited Commit SHA: 29210a87
Finding Counts: P0: 1 | P1: 0 | P2: 1 | P3: 0

# AUDIT-V2156R3 — V2-156 R4 delta sign-off

Withhold sign-off. Both runtimes passed all 54 tests. Independent probes found two false passes in the changed bore checks. Both reproduced in core QC and Slicer Step diagnostics on watertight meshes with zero self-intersections.

## Open findings

Use the builders in `tests/test_v2_156_guide_export_package_and_bom_qc.py`, default label and BOM, and `_default_thresholds(max_mesh_volume_mm3=50000., max_bbox_extent_mm=200.)`. Units are CBCT_LPS mm. The radius error limit is 0.05.

### P0-1 — The exit check stops inside a continuous guide wall

`ivn/guide_export_package_qc.py:2774–2778` limits exterior clearance to `max(seg_len, 2 * exp_r)`, here 6 mm. The unbounded centerline at line 2459 passes through a pinhole. The same shell still encloses the axis when the finite clearance check stops.

```python
d = 6.05
v, f = _make_layered_bore_mesh([-d-.30, -d-.05, -d, 0., 6.], peak=2.5)
inner = (v[:, 2] < -d) & (np.linalg.norm(v[:, :2], axis=1) < 3.)
v[inner, :2] *= .05 / 2.5
```

The last 0.25 mm of the tunnel has only 0.05 mm inner radius. Expect `SLEEVE_BORE_MISSING_OR_OBSTRUCTED`. At `2791520b` the identical mesh fails at identity. R4 returns **PASS**, one matched sleeve, `stl_float32_safe=True`, error 0.01203818 at identity and both transformed poses below. Moving the restriction to `d=5.90` restores FAIL in all three poses. Follow the continuous exit wall until it opens, while retaining the distant, disconnected cross-arch control.

### P2-1 — Float32 rounding brings an unchecked flare inside the sleeve

`ivn/guide_export_package_qc.py:2504–2510, 2608–2634, 3116–3148` trims the quantized rim sweep and supplements it with faces selected on the source wall. A face wholly outside the original interval can enter the trimmed band after rounding.

```python
v, f = _make_tapered_exit_through_bore(2.65)
z = 5000.0003
v[v[:, 2] < 0, 2] *= .0005
v[:, 2] += z
bom = [_default_bom_entry(entry_lps=(0., 0., z+6.), exit_lps=(0., 0., z))]
```

Source QC returns **PASS**, safe=True, error 0.00301136. With the same BOM and `v.astype("<f4").astype(float)`, QC returns **FAIL**, `SLEEVE_BORE_RADIUS_MISMATCH`, error 0.05784006. The junction rounds to 5000.00048828125. The source should flag `STL_FLOAT32_QUANTIZATION_DEGRADATION`. Include newly overlapping quantized wall faces in the full-interval radius check. Keep the rim allowance specific to axial coverage.

## R2 replay on both runtimes

Independent poses used identity and Rodrigues rotation about (2, −3, 1) by 0.813 radians with translation (s, −s, s) for s = 1000 and 5000. Mesh and BOM moved together. Tests 24 and 31–35 also ran in full.

| R2 finding | Observed results |
|---|---|
| P0-1 | `rim_notch` 0.00007 and 0.0007, `short_bore` 5.9999 and 5.9992 all FAIL with zero matches and obstruction in all three poses. All 16 valid 5000 mm controls PASS. |
| P1-1 | `detached_180_collar_r12` FAIL with zero matches in all three poses, all 12 rotations at 30° increments and four additional rotations. The 160° control passes. |
| P1-2 | `single_bore_dyadic_2sites` with ring at z=6 FAIL in all three poses, one match for two sites. Reversed second axis also fails at identity and 1000 mm. |
| P1-3 | `exact_r2.5_32to64_exit` and `through_taper_2.495_exit` PASS with one match, in-sleeve error 0.00301136. Flush, blind (0.10) and near pinhole (−0.25 to −0.10) floors FAIL in all three poses. See P0-1 for the depth regression. |
| P2-1 | `f32_sloped_rim_src` and R4 test 35's `p2_1_clear_src` both FAIL with `STL_FLOAT32_QUANTIZATION_DEGRADATION` and safe=False. Source errors are 0.04850000 and 0.00351076. See P2-1 above for the residual case. |

**Clearance replay limitation.** R2 omits the box coordinates. Test 35 uses x center 5000.00025 and the revised exterior limit. At the documented center (5000, 5000), I also used a 64-sided bore of radius 2.4995 and a 2 × 1 box at z=[−1, −0.2]. With its near corner offset (1.2517, 2.10615046534), distance 2.45002504 rounds to 2.44973861 across the new 2.44997504 limit. Both runtimes flag degradation. At offset (1.2512, 2.16034305140), R3 reproduces the old source PASS / rounded FAIL. R4 passes both because both clear the revised limit. The exact R2 box and reported 0.00315463 error remain unverified.

## Scope, gates and verification tier

- HEAD and `team/V2-156` equal `29210a87ac1b10a5f2b4b46a9c0bd6526c3c4874`. Delta `2791520b..29210a87` changes only the test above, `ivn/guide_export_package_qc.py`, `slicer/ImplantVN/ImplantVNLib/logic/guide_export_package_step.py` and `outputs/agent_mailbox/to_claude/V2-156_DONE.md`. Relative to `main...HEAD` the only additional files are the three prior V2-156 audits. Zero contract edits in either range. Both ranges and the worktree passed `git diff --check`.
- `git merge-tree --write-tree main HEAD` exited 0 against main `5fbe8a81`, tree `1af8058b87db3a744026292c9015033623b40597`. No merge performed.
- Both runtimes passed `ast.parse(feature_version=(3, 9))` for all three Python files, `check_portability.py ivn slicer scripts` (0 violations), `check_windows_readiness.py ivn slicer scripts` (276 files, 0 findings) and `check_wp_gate.py --wp V2-156 --base main`.
- Full named module with `pytest -n 1 -p no:cacheprovider` on macOS. Python 3.14.6 (.venv) **54 passed in 72.33s**. Headless PythonSlicer 3.9.10 **54 passed in 167.98s**, one pytest warning about assertion rewriting of the preloaded xdist plugin. Slicer used local pytest 8.4.2 with an in-memory xdist 3.7.0 controller for Python 3.9 compatibility. No package installation. Both resolved `ivn` to `AUDIT-V2156/ivn/__init__.py` and `ImplantVNLib` to `AUDIT-V2156/slicer/ImplantVN/ImplantVNLib/__init__.py`.
- **Synthetic and local headless module smoke only.** Both runtimes used `LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1` and the local `IMPLANTVN_DEMO_BUNDLE_DIR`. For `real_lower` and `real_upper`, raw open IOS failed with `MESH_TOPOLOGY_INVALID`. Synthetic guides anchored at each real arch centroid passed with 1000 mm pose drift below 1e-11, PHI-free diagnostics and unchanged ReviewGraph. Tier remains `ESTIMATED`, `draft_ai`, doctor confirmation required, printer calibration unverified. No end-to-end segmented guide generation, GUI, Windows workstation, physical print or clinical validation.
