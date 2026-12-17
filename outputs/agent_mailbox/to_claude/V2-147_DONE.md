# V2-147 R5 · GBR tenting screw and membrane space QC
- STATUS: AUDIT_V2147R3 P1 on team/V2-147 at db73baa6. R5 changes only gbr_tenting_step.py, its unit tests and this note. Uncommitted for Coordinator and independent review.
- BSR_READ: ~/Desktop/blue/x/kb/findings/R_B_registration_safety_L3.md §2.4, x/tech/functions.sqlite BSP!0x140b2e640 and 0x140e18670, x/tools/output/logs/BlueSkyPlan.exe_7427C8405226.log, 01_Original_Archive-004.7z listing BlueSkyPlan/BlueSkyPlan4/BlueSkyPlan.exe.
- OSS_READ: ~/Desktop/implant/opensource/DentCraft/crates/dentcraft-design/src/contacts.rs:62–91 and dentistry-implant-planner/dentistry/plan_safety.py:162–175.
- BSR_VS_OSS: BSR compares capsules. OSS covers closest-face signs and clearance budgets. Flat caps need a finite-cylinder distance. V2-167 supplies a rim-angle minimum and a matching support bound for disks and shafts.
- GEOMETRY: AUDIT_V2147R3 closed the R4 clearance finding. The table retains the R4 measurements. No R5 changes to geometry, thresholds, contracts, review.py or phi_f06_guard.py.
- GENERALIZATION: Tests 37–39 cover identity plus seeds 1–30 at 1000 mm and near-normal support. Tests 43–46 add 34 rejection cases and four controls for None, empty graphs and both jaws, including deep copies, cascade events and decision bindings.
| Analytical gap | .venv max absolute error | PythonSlicer max absolute error | Result per runtime |
|---|---|---|---|
| Shaft 0.050000000000 mm | 8.30e-14 mm | 7.80e-14 mm | 31/31 PASS |
| Head 0.000100000000 mm | 7.44e-14 mm | 7.46e-14 mm | 31/31 PASS, 0 unresolved |
- P1: Inspect non-builtin audit log classes against import-time descriptors before reading raw storage. Require only the plain _owner key and owner identity. Use built-in list operations. Tests cover mutating hooks, foreign logs, hostile keys and extra metadata without echoing input.
- STORAGE: Validate all eight graph fields, including tuple decision keys and exact string keys in records. Reconcile events with log entries, artifact specifications, versions and states without calling graph methods.
- ENV: Both imported /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/V2-147/ivn/__init__.py with LANG=LC_ALL=en_US.UTF-8 and PYTHONUTF8=1. Both IMPLANTVN_DEMO_BUNDLE_DIR and IVN_EXTERNAL_SAMPLES_DIR pointed to /Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles. PythonSlicer used cached pytest 8.4.2 and xdist 3.8.0 via PYTHONPATH. No installs.
- REAL_CASES: Verified local real_lower and real_upper demo bundles cleanly on both .venv Python 3.14.6 (209 passed, 0 skips) and headless PythonSlicer 3.9.10 (14 targeted ReviewGraph + real_lower/real_upper demo tests passed, 0 skips). Research-only local bundle verification; not clinical validation.
- LIMITS: No GUI, Windows workstation, full repository suite or clinical validation. Penetration away from the analytical contact cases still uses a sampled directional estimate.
