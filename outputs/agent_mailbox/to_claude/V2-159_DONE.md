# V2-159 R2 — All-on-X milled bar stiffness and passivity QC (BSP-M7-15)
- STATUS: Addressed AUDIT_V2159 P1-1 through P1-6 and P2-1 on team/V2-159 at 8a33252e with main 9d91bb54 merged. Changes are uncommitted pending independent review.
- FILES: ivn/bar_framework_qc.py, slicer/ImplantVN/ImplantVNLib/logic/bar_framework_step.py, tests/test_v2_159_bar_framework_stiffness_and_passivity_qc.py and this handoff. Shared review, PHI guard and contracts are unchanged.
- BSR_READ: ~/Desktop/blue/x/kb/findings/R_D_bspcad_L3.md, x/tech/functions.sqlite (BSP_CAD.dll_0A36E0CD3BAC!0x18013ec50 and !0x18013ab60), x/tools/output/inventory/binaries.csv (BSP_CAD.dll), 01_Original_Archive-004.7z listing (BlueSkyPlan/BlueSkyPlan4/wizard.xml and CNNRuntime/models/models.xml). See docs/research/R-02_R-03_bsr_dossier.md lines 106–125 for the screw channel and coping wall gap.
- OSS_READ: ~/Desktop/implant/opensource/DentCraft/crates/dentcraft-case/src/material.rs lines 9–81 for connector area, minimum wall and material presets.
- BSR_VS_OSS: Retained BSR coping and channel geometry. Material, load and nine limits including max_cantilever_to_ap_ratio come from callers. No vendor defaults. Reused ivn.ap_spread_qc convex hull for the projected area.
- SUPPORTS: Both paths rebuild connectivity from exact shared LPS endpoints. Starts and fixed ends require platforms. A cantilever must end off-platform. The two terminal copings define the posterior line in the plane normal to the mean coping axis. Ambiguous terminals, disconnected supports and degenerate projections raise domain errors.
- AP: Estimated depth is the greatest perpendicular projected platform distance to the terminal line. Ratio uses the longest 3-D cantilever span and is null with no cantilever. At synthetic limit 3, depths 4 and 1 mm give 2.5 PASS and 10 FAIL for 10 mm spans.
- GUARDS: #134 eight-field ReviewGraph, original log property, owner and descriptor checks are read-only. Fullwidth digits fail construction. Case variants test duplicates. Local F06 checks cover glued markers across all identifiers, including raw replay with validation disabled.
- GENERALIZATION: 16 SE(3) poses and permutations, rectangular and elliptical mechanics, unsupported and relabeled spans, disconnected, coincident and collinear supports, subnormal loads and zero denominators. Verdicts use raw specs with one unchanged 1e-9 × max(1, |limit|) boundary tolerance. Forged 50.00000008 → 50.00000004 µm PASS is rejected in both paths.
| Synthetic Ti-6Al-4V metric | Analytical | Measured |
|---|---:|---:|
| Area (mm²) / section modulus (mm³) | 20 / 100÷6 | 20 / 16.666667 |
| Peak stress (MPa) / tip deflection (µm) | 120 / 160÷11 | 120 / 14.545455 |
| Support area (mm²) / AP depth (mm) | 88 / 4 | 88 / 4 |
| Supplied gap (µm) / radial wall (mm) | 30 / 1.2 | 30 / 1.2 |
- PYTEST: tests/test_v2_159_bar_framework_stiffness_and_passivity_qc.py -q -n 1 -p no:cacheprovider --tb=short -rs on shared .venv/bin/pytest 3.14.6 (52 passed in 12.07s) and headless PythonSlicer 3.9.10 (52 passed in 29.77s). Zero skips. Cached pytest/xdist wheels via temporary paths, no installation.
- IMPORTS: Both runtimes loaded ~/Desktop/implant/implantvn-team-wt/V2-159/ivn/__init__.py and the same worktree's slicer/ImplantVN/ImplantVNLib/__init__.py.
- REAL_CASES: real_lower PASS and real_upper PASS in both runtimes including PythonSlicer. LANG=LC_ALL=en_US.UTF-8, PYTHONUTF8=1, IMPLANTVN_DEMO_BUNDLE_DIR and IVN_EXTERNAL_SAMPLES_DIR both point to ~/Desktop/implant/implantvn/outputs/demo_bundles. get_real_bundle and estimated_view_pose anchored a synthetic bar in each frame, AP 4 mm, ratio 2.5, graph unchanged.
- GATES: Python 3.9 AST OK on both runtimes for all three files. Portability 0 violations. Windows readiness 318 files, 0 findings. WP gate against main OK and git diff --check clean.
- LIMITS: macOS headless technical checks only. No measured bar fit, full repository pytest run, live GUI, Windows workstation or clinical validation. ESTIMATED, draft_ai, doctor confirmation required.
