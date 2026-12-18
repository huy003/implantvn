VERDICT: FAIL
Audited Commit SHA: 4dcda7e4
P0: 0 | P1: 1 | P2: 0 | P3: 0

# AUDIT-V2118R5 · V2-118 R6 delta

**Hold sign-off.** R6 repairs the original R4 bisection and uniform subdivision cases. A collinear split near a different inner-rim endpoint still turns a valid crown into a false `FAIL` after rigid motion.

## P1-1 · Pose-dependent annulus classification

Reproduced on HEAD and the in-memory merge projection in both runtimes. Minimal repro using the helpers in `tests/test_v2_118_crown_margin_astra_hotfix.py` follows.

```python
v, f, m = _build_staggered_scalloped_hollow(mode="watertight_cup", stagger=.25, cone_deg=0., b=4.)
v, f = _split_mesh_edge_collinear(v, f, 243, 244, alphas=(2e-4,))  # 960 → 962 faces
kw = _em_defaults(max_margin_gap_mm=.20)
qc = evaluate_crown_emergence_profile_and_margin_fit
q0 = qc(v, f, m, **kw)
kw.update(implant_platform_lps=_RIGID_T, occlusal_axis_lps=_RIGID_R @ _Z_AXIS)
q1 = qc(_pose(v), f, _pose(m), **kw)
```

Expected `PASS 0°` in both poses. Observed `PASS 0°` → `FAIL 76.775304°` (`emergence_angle_exceeds_max`, gap < 1e-12 mm). R4 rotation axis (0.6, −0.8, 0.4), 1.23 rad, translation (1000, −1000, 1000) mm.

| Three splits at (0.0002, 0.37, 0.83), both watertight modes | Stagger | Origin | SE(3) |
|---|---:|---:|---:|
| (265, 266), b=4 | 0.25 | PASS 0° | FAIL 82.248074° |
| (265, 266), b=2 | 0.25 | PASS 20° | FAIL 82.134210° |
| (243, 244), b=2 | 0.50 | PASS 20° | FAIL 74.886874° |

On the same 0° cup, first split face 775 into three triangles at its centroid, then split (243,244) at (0.0002, 0.26, 0.92) across both incident faces. The 968-face mesh also flips to `FAIL 76.775303°`.

**Trace of the 962-face case.** At `ivn/crown_bottom.py:3295`, the norm of the difference between unit normals of faces 776 and 777 rises from 4.37e-13 to 1.15645e-9, exceeding the fixed 1e-9 coplanarity cutoff. Face 776 loses support [4,243,244]. Its normalized radial component rises from 0.000569 to 0.023588, exceeding 0.015 at line 5067. Cameo count rises from 384 to 385 despite 48 correctly recovered rim chords in both poses. Use a scale-aware plane-distance check against a well-conditioned neighbor and retain the knife-edge controls.

## Passing checks

- `HEAD == team/V2-118 == 4dcda7e4de767766da2c8f615551ca1cfeadc089`. Zero contract edits. Clean `git diff --check` and `git merge-tree --write-tree main HEAD` (main `973cdddd`, tree `4ad88b0a65a3ca5c71ca415ab61981a58f0ec123`). Loaded projected Python modules including the changed `tooth_seg_step.py` in memory. Projected summary checks passed.
- On each tree and runtime, all 96 baseline and refinement calls passed across cup/intaglio, stagger 0.25/0.5, 0°/20° and both poses. Edge (240,241) bisection, two and three splits, and mixed centroid splits measured 0°/20°. Uniform 1→4 (3,840 faces) measured 0°/20.062163173°, matching an independent radial secant calculation on the refined outer wall.
- All 144 negative calls per tree and runtime failed for excess angle. Maxima increased strictly across 80°, 81°, 82°, 85°, 88°, 89°, 89.5° (flat dr=0.08/1 mm, scalloped dr=0.08 mm) and across C-slots 0.5°, 2°, 10° (59.975766°, 59.975968°, 59.977031°), unsplit, bisected and uniformly subdivided in both poses.
- Both runtimes passed Python 3.9 AST parsing of all four changed Python files, portability (0 violations), Windows readiness (268 files, 0 findings) and `check_wp_gate.py --wp V2-118 --base main`.
- Targeted V2-118 and V2-100 suites with worktree imports, local demo bundles and pytest `-n 1` passed 120/120 with zero skips on .venv 3.14.6 (142.86 s) and headless PythonSlicer 3.9.10 (386.64 s). PythonSlicer used cached pytest 8.3.5 and an in-memory Python 3.9 type alias adaptation for xdist 3.9.0, with one xdist assertion-rewrite warning. Direct serial rerun also passed 120/120. No packages installed.

**Verification tier.** Synthetic geometry and local UTF-8 headless module smoke only. Both sample ROIs retained `ESTIMATED`, `draft_ai` and required doctor confirmation. QC remained `FAIL` in both poses on real_lower (88.586681°, 1.557261 mm gap) and real_upper (89.693986°, 2.194221 mm gap). No GUI, Windows workstation or clinical validation.
