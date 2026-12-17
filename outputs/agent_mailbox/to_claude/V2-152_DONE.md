# V2-152 R3 — Irrigation window and drill stack-up QC · BSP-M6-11
- AUDIT_V2152R P1-1, P1-2 and P2-1 addressed on team/V2-152 at b5179c2a, including main 4e77a351. Four files unstaged for independent review. Shared guards, review modules and contracts unchanged.
- P1-1 · Adapted the lateral sinus #134 validator and primary stability record checks. Pin the MRO and every user class key and value identity after initializing the deepcopy slot cache. Read only raw storage, verify sole log owner, record parity, nonce, bindings, specs, versions, seals and artifact IDs.
- P1-2 · Import-bound local checks reject glued HU/GV, D1–D5 bone markers and 13 DICOM groups without echo at intake and export. All 12 clean controls round-trip in site_id, case_id and case_tag.
- P2-1 · Require a bridge from lumen to exterior with nonnegative starting radius. Model adjacency as one wall thickness outside the sleeve. Snap projected axis contact within two coordinate ULPs capped by the existing geometry tolerance. Drill-stop and signed clearance checks unchanged.
- BSR_READ: Under /Users/dinhphuhuy/Desktop/blue read x/kb/K3_guide_dossier.md §2 and x/kb/findings/R_F_bsp_guide_body_L3.md, x/tech/functions.sqlite BlueSkyPlan.exe 0x140b13140, 0x140df7d20, 0x1402567f0 and 0x14026d820, x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_wizard.xml and 01_Original_Archive-004.7z!BlueSkyPlan/BlueSkyPlan4/wizard.xml.
- OSS_READ: Under ~/Desktop/implant/opensource read Dental-CBCT-Viewer/src/core/guideGeom.ts, guideValidate.ts and boneQuality.ts, plus dentistry-implant-planner/dentistry/implants.py and plan_safety.py.
- BSR_VS_OSS: Kept BSR cylindrical sleeve geometry and OSS axis-based seat checks with explicit hardware and tolerances. The bounded vent interval is a local geometric estimate. Neither source establishes an irrigation flow threshold.
- GENERALIZATION: Both runtimes passed an additional 432 exact-limit probes each (6 wall intervals × 24 poses × 1000/3000/5000 mm translation magnitudes, seed 2026152). Maximum absolute scalar drift 5.84e-13 or less. Tests include deleted and replaced methods, hostile keys, forged metrics, mismatched records, copies and disabled validators.
| Synthetic probe | Analytic | Measured |
|---|---|---|
| Radius / span in mm of 1e-6 / 10, 1000 / 2000, 1000 / 1998 | 0 mm² FAIL | 0 mm² FAIL |
| Radius / span in mm of 2.5 / 1, 2.5 / 5, 3.5 / 4 | 9 mm² PASS | 9 mm² PASS |
| Width 10000 mm, radius 3 mm, height 3 mm | 18π mm² | 56.548668 mm² |
| Stop 19.5 / 21.5 / 23.5 mm, key 2 mm | 1.5 / 1.5 / −0.5 mm | 1.5 FAIL / 1.5 PASS / −0.5 FAIL |
| Signed clearance at 0 / −5e-10 / −1e-15 mm | PASS / FAIL / FAIL | PASS / FAIL / FAIL |
- REAL_CASES: Both shared .venv and headless PythonSlicer verified real_lower and real_upper via get_real_bundle with local mesh centroids and synthetic dimensions. Baseline and rigid replay PASS, 1.5 mm residual. Beyond-crest replay FAIL, 0 mm². Synthetic and local headless smoke only. No GUI, workstation, measured flow or clinical validation.
- IMPORTS: Both resolved ivn.__file__ to /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/V2-152/ivn/__init__.py. LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 with both sample variables pointing to implantvn/outputs/demo_bundles.
- PYTEST: tests/test_v2_152_irrigation_and_drill_stackup_qc.py on shared .venv 3.14.6 (-q -n 1) gave 123 passed in 13.69s. Headless PythonSlicer 3.9.10 with cached pytest 8.4.2 (-q -o addopts="") gave 123 passed in 27.73s. Zero skips, zero installs.
- GATES: Both runtimes passed Python 3.9 AST for 3/3 files, check_portability.py (0 violations), check_windows_readiness.py (330 files, 0 findings) and check_wp_gate.py --wp V2-152 --base main. git diff --check clean.
