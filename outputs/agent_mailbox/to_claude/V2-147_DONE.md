# V2-147 R4 · GBR tenting screw and membrane space QC
- STATUS: AUDIT_V2147R2 fixes on team/V2-147 after merging main 973cdddd at 28644e0a. Changes await independent review and commit. Contracts, thresholds, review.py and phi_f06_guard.py unchanged by R4.
- BSR_READ: ~/Desktop/blue/x/kb/findings/R_B_registration_safety_L3.md §2.4, x/tech/functions.sqlite BSP!0x140b2e640 and 0x140e18670, x/tools/output/logs/BlueSkyPlan.exe_7427C8405226.log, 01_Original_Archive-004.7z listing BlueSkyPlan/BlueSkyPlan4/BlueSkyPlan.exe.
- OSS_READ: ~/Desktop/implant/opensource/DentCraft/crates/dentcraft-design/src/contacts.rs:62–91 and dentistry-implant-planner/dentistry/plan_safety.py:162–175.
- BSR_VS_OSS: BSR compares capsules. OSS covers closest-face signs and clearance budgets. Flat caps need a finite-cylinder distance. V2-167 supplies a rim-angle minimum and a matching support bound for disks and shafts.
- P1-1: Reproject the support vector twice before radial scaling. Accept positive certified separation from ivn/guide_bridge_strength_qc.py with the existing 1e-12 relative gap criterion. Keep signed contact and penetration paths.
- GENERALIZATION: Tests 37–39 cover identity plus seeds 1–30 at 1000 mm and near-normal support. Additional local probes on both runtimes covered 288 disk/disk and disk/cap cases each, both orders, 1°–120°, gaps 1e-7 to 0.05 mm, maximum absolute error 7.01e-14 mm.
| Analytical gap | .venv max absolute error | PythonSlicer max absolute error | Result per runtime |
|---|---|---|---|
| Shaft 0.050000000000 mm | 8.30e-14 mm | 7.80e-14 mm | 31/31 PASS |
| Head 0.000100000000 mm | 7.44e-14 mm | 7.46e-14 mm | 31/31 PASS, 0 unresolved |
- P1-2: Test 16 verifies normal read-only use. Tests 40–42 reject malformed 2/7/9-field layouts, shadowing, replaced descriptors, attribute interception, wrong containers, missing or foreign owners, and str subclass keys before callbacks.
- ENV: Both imported /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/V2-147/ivn/__init__.py with LANG=LC_ALL=en_US.UTF-8 and PYTHONUTF8=1. PythonSlicer used cached pytest 8.3.5, existing execnet 2.1.2 and a temporary copy of xdist 3.9.0 with one type alias changed to typing.Union for Python 3.9. No packages installed.
- PYTEST_314: Shared .venv 3.14.6, NumPy 2.5.5, python -m pytest -q -n 1 tests/test_v2_147_gbr_tenting_screw_and_membrane_space_qc.py → 171 passed, 0 skipped in 107.70s.
- REAL_CASES: Headless PythonSlicer 3.9.10, NumPy 1.26.4, same file -n 1 → 171 passed, 0 skipped in 226.02s. Both runtimes used IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles. Segmented real_lower flagged the obstacle and real_upper passed. Both 1.80 mm overlong controls failed. Pose drift <1e-11 mm. ESTIMATED / draft_ai.
- GATES: Both runtimes passed AST 3.9 (3 files), portability (0 violations), Windows readiness (316 files, 0 findings, advisory), check_wp_gate.py --wp V2-147 --base main. git diff --check clean.
- LIMITS: No GUI, Windows workstation, full repository suite or clinical validation. Penetration away from the analytical contact cases still uses a sampled directional estimate.
