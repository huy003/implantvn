# V2-151 R3 · Guided placement deviation and clocking QC · BSP-M8-05
- STATUS: AUDIT_V2151R P1-1 and P2-1 addressed on team/V2-151 at 0a882a2c (includes 9d91bb54). R3 edits uncommitted for coordinator and independent review.
- FILES: slicer/ImplantVN/ImplantVNLib/logic/placement_deviation_step.py, tests/test_v2_151_guided_placement_deviation_and_clocking_qc.py and this handoff. Placement core, contracts, shared review and PHI guard unchanged in R3.
- R3: Pin graph and log descriptors before reading storage. Reject shadowing of all eight #134 fields and log owner. Check exact raw owner identity, then use list.__iter__ and list.__len__ directly. Native PythonSlicer list hooks remain valid.
- REGRESSION: Before the fix, 17 adversarial tests failed on 3.14.6 and the valid control passed. Afterward both runtimes rejected forged and fallback owners, event clearing, hidden corrupt records, field shadowing, extra log state and overridden hooks. None, fresh and two-event graphs remained unchanged.
- BSR_READ: ~/Desktop/blue/x/kb/K4_multi_implant_dossier.md, x/tech/functions.sqlite BlueSkyPlan.exe !0x1405e86f0 and !0x1405eb930 (per-implant angle and validation), !0x1407c15d0 and !0x1407c4190 (see docs/knowledge/K14.md), x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_wizard.xml and 01_Original_Archive-004.7z inventory BlueSkyPlan/BlueSkyPlan4/wizard.xml.
- OSS_READ: ~/Desktop/implant/opensource/dentistry-implant-planner/dentistry/plan_metrics.py:53-110 (axis and roll), ~/Desktop/implant/opensource/DentCraft/crates/dentcraft-design/src/axis.rs:54-95 (unit directions and degeneracy).
- BSR_VS_OSS: Retain per-implant angle and distance checks. The OSS clearance model is rotationally symmetric. Indexed placement also needs periodic roll, computed by Rodrigues rotation around the normalized cross product. All nine limits remain caller supplied.
- GENERALIZATION: Fold 1 and 6 with missing indices, partially measured cohorts, mixed hard failures, exact antiparallel axes, 16 seeded rigid transforms, near-boundary forged PASS, invalid dtypes and containers, NFKC collisions, hex DICOM zero echo, graph schema, log property identity and owner, disabled validators.
- DECISION: Unresolved opposite axes (unit cross norm <= 1e-12) or missing indices give null site roll and UNKNOWN with passed=False unless a measured limit fails. Both layers classify from geometry. Unchanged tolerance 1e-9 × max(1, abs(limit)) can be crossed by rounding at its outer edge.
- R2 synthetic analytic check on both runtimes, fold 6, 5° roll cap, transformed by Rx(7°) and (1000,0,0) mm. Values rounded in degrees.

| h (mm) | Expected | Origin | Transformed | Verdict |
|---|---|---|---|---|
| 0 | undefined | null | null | UNKNOWN |
| 1e-6 | ≈30 | 30.000000000 | 29.999999854 | FAIL |
| 1e-5 | ≈30 | 30.000000000 | 29.999999855 | FAIL |
| 1.00005e-5 | ≈30 | 30.000000000 | 29.999999826 | FAIL |

- PYTEST: Full V2-151 file with -q -n 1 on both runtimes, zero skips. Shared .venv 3.14.6 (82 passed in 11.45s) and headless PythonSlicer 3.9.10 with cached pytest 8.4.2 and xdist 3.8.0 (82 passed in 25.41s). Both resolved ivn and ImplantVNLib under implantvn-team-wt/V2-151.
- REAL_CASES: real_lower and real_upper PASS in both runtimes with LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 and both sample variables set to local demo_bundles. get_real_bundle and estimated_view_pose with simulated 0.3 mm lateral, 0.2 mm shallow, 2° tilt and 5° folded roll matched within 1e-11. Graph state, versions and log unchanged.
- GATES: Python 3.9 AST 3/3 on each runtime, portability 0 violations, Windows readiness 318 files with 0 findings, check_wp_gate.py --wp V2-151 --base main OK, git diff --check clean.
- LIMITS: Targeted tests on macOS. No full repository run, GUI session, Windows workstation or clinical validation.
