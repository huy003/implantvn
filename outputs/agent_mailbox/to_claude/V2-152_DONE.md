# V2-152 R2 — Irrigation window and drill stack-up QC · BSP-M6-11
- team/V2-152 at f57690ae includes main 9d91bb54. Four WP files only, uncommitted for Coordinator review. AUDIT_V2152 P0-1, P1-1–6, P2-1–2 and P3-1 have regression coverage.
- API change — supply vent_clear_radial_span_mm (centered unobstructed radial span covering the full opening), drill_key_height_mm and drill_stop_to_tip_mm (includes bevel). Missing path evidence for a present vent raises. A short stop earns no clearance credit.
- Geometry — clip to sleeve exit and crest, bridge both wall radii, cap arc at one circumference, require positive opening. Reject off-axis entry and unsupported guide height. Nominal stop mismatch fails and excess adds to linear and RSS estimates.
- Diagnostics — separate import-bound geometry tolerances, strict signed clearance, raw #134 graph and owned log checks, local glued F06 rejection without echo, one case, NFKC/case/dash site identity. Concrete NumPy reals accepted, bool and custom subclasses rejected.
- BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/K3_guide_dossier.md §2, x/tech/functions.sqlite BlueSkyPlan.exe 0x1402567f0 and 0x14026d820, x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_wizard.xml, 01_Original_Archive-004.7z!BlueSkyPlan/BlueSkyPlan4/wizard.xml, docs/research/R-08_bsr_exhaustion_part1.md:122 (0x140973ae0).
- OSS_READ: ~/Desktop/implant/opensource/Dental-CBCT-Viewer/src/core/guideGeom.ts:198–248 and guideValidate.ts:1–95, ~/Desktop/implant/opensource/dentistry-implant-planner/dentistry/implants.py:11–15,71–74.
- BSR_VS_OSS: Retained BSR sleeve/stop geometry and OSS axis-based sleeve seat and overshoot checks. Explicit nominal hardware and tolerance inputs replace fixed overshoot. The clear-span model estimates opening, without predicting fluid flow.
- GENERALIZATION: 16 oblique rigid poses and 16 exact-boundary poses at 1000 mm, plus 72 exact-limit probes at 1000/3000/5000 mm (max scalar drift 3.25e-13 or less). Forged PASS, descriptor and key traps, disabled validators, aliases and mixed cases rejected.
| Synthetic probe | Analytic | Measured |
|---|---|---|
| Beyond crest / disconnected / 0×0 | 0 mm² FAIL | 0 mm² FAIL |
| Width 10000 mm, radius 3 mm, height 3 mm | 18π mm² | 56.548668 mm² |
| Stop 21.5 / 23.5 mm, key 2 mm | 1.5 / −0.5 mm | 1.5 PASS / −0.5 FAIL |
| Signed limit 0 mm | −5e-10 mm FAIL | ≈−5e-10 mm FAIL |
- REAL_CASES: PythonSlicer and shared .venv headless get_real_bundle real_lower and real_upper. Each uses a local mesh centroid and synthetic geometry. Baseline PASS with 1.5 mm residual, beyond-crest replay FAIL with 0 mm². No workstation UI, measured flow or clinical validation.
- Both interpreters resolved ivn.__file__ to /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/V2-152/ivn/__init__.py. Both bundle variables set to implantvn/outputs/demo_bundles with LANG=LC_ALL=en_US.UTF-8 and PYTHONUTF8=1.
- tests/test_v2_152_irrigation_and_drill_stackup_qc.py -n 1 -q — shared .venv 3.14.6 and PythonSlicer 3.9.10 (cached pytest 8.3.5 and xdist 3.6.1, no installs) each 35 passed, 0 skipped.
- Python 3.9 AST 3/3, portability 0 violations, Windows readiness 318 files 0 findings, check_wp_gate.py --wp V2-152 --base main OK, git diff --check clean. Independent review pending.
