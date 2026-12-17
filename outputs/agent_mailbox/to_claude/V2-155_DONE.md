# V2-155 R2 — Primary stability and immediate loading QC
- STATUS: Ready for independent re-audit of all seven findings in `docs/audit/AUDIT_V2155.md`. Worktree `team/V2-155` at `e5f4f28d` includes `main@973cdddd`. R2 edits remain uncommitted.
- FILES: `ivn/primary_stability_loading_qc.py`, `slicer/ImplantVN/ImplantVNLib/logic/primary_stability_loading_step.py`, `tests/test_v2_155_primary_stability_and_immediate_loading_qc.py` and this handoff. No changes to contracts, review.py or phi_f06_guard.py.
- BSR_READ: Under `/Users/dinhphuhuy/Desktop/blue`, checked `x/kb/K4_multi_implant_dossier.md`, `x/tech/functions.sqlite` (BlueSkyPlan.exe_7427C8405226!0x1405eb930), `x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_wizard.xml` and `01_Original_Archive-004.7z` member `BlueSkyPlan/BlueSkyPlan4/wizard.xml`. No torque, ISQ or immediate loading matches in that wizard.
- OSS_READ: `~/Desktop/implant/opensource/dentistry-implant-planner/dentistry/plan_geometry.py` lines 259–296 handle degenerate segment distances. Prior F06 references include Dental-CBCT-Viewer/src/core/measureStats.ts and boneQuality.ts.
- BSR_VS_OSS: BSR multi-implant proximity checks and OSS segment distances do not establish a loading protocol. Use clinician inputs, supplied thresholds, scale-safe platform distances and the 1e-6 mm numerical coincidence tolerance from ivn/ap_spread_qc.py.
- CORE_ENGINE: P1-1/2 and P2-1 enforce local zero-echo identifier filtering, ISQ [1,100] and both modalities at every site. Missing data yields UNKNOWN with INCOMPLETE_PRIMARY_STABILITY_DATA unless a hard failure wins. Partial torque means cannot decide an arch.
- GEOMETRY: P1-3/4 reject coincident positions, fail full arches with degenerate transverse CBCT_LPS support and measure bilateral full-arch span between left and right only. The transverse check uses LPS X/Y. It does not assess clinical A-P or cantilever limits.
- SLICER_WRAPPER: P1-5 checks the original graph type, log descriptor, eight fields, exact keys and field types, and audit list ownership without writing to the graph. P2-2 rejects negative spans before tolerance checks and exports recomputed metrics.
- GENERALIZATION: Tests cover forged identifiers and metrics with validation bypassed, graph corruption, partial modalities, ISQ boundaries, same-side and midline outliers, 24 permutations, 16 rigid poses, 1e200 coordinates and overflow rejection.
| Synthetic probe | Analytic expectation | Core and diagnostics |
| --- | --- | --- |
| Opposing span with 28 mm same-side pair | sqrt(205) mm, below 20 mm | 14.317821063276352 mm, FAIL |
| Coincidence at 0 and 1e-6 mm | reject | rejected |
| Collinear or zero A-P spread | FAIL | FAIL |
| Forged -1e-12 mm single-site span | reject | rejected |
- PYTEST: Full V2-155 module on .venv 3.14.6 with -n 1 gave 104 passed in 11.07s. Headless PythonSlicer 3.9.10 with cached pytest 8.3.5 on PYTHONPATH gave 104 passed in 25.70s. Zero skips. Both imported `V2-155/ivn/__init__.py` and `V2-155/slicer/ImplantVN/ImplantVNLib/__init__.py`.
- REAL_CASES: Both runtimes passed get_real_bundle smoke tests on real_lower and real_upper with local mesh points and synthetic mechanical readings. Bilateral PASS, unilateral FAIL, transformed span error below 1e-11 mm and graph unchanged. LANG and LC_ALL en_US.UTF-8, PYTHONUTF8=1, both bundle variables set.
- GATES: Python 3.9 AST passed on all three files. Portability reported zero violations. Windows readiness checked 316 files with zero findings. `check_wp_gate.py --wp V2-155 --base main` and `git diff --check` passed.
- LIMITS: Advisory ESTIMATED, draft_ai, doctor confirmation required. No interactive UI, Windows workstation or clinical validation.
