# V2-149 R2 — Surgical guide print support and orientation QC
- team/V2-149 @ 72e8b653 includes main @ 9d91bb54. Four WP files only, uncommitted for independent review. No contract, shared guard or review module edits.
- AUDIT_V2149 covers 2 P0, 9 P1 and 1 P2. Regression coverage includes all 12 findings.
- BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/K3_guide_dossier.md, x/tech/functions.sqlite BlueSkyPlan.exe 0x140b0e960/0x140b13140 and Splint.exe 0x14087bf80/0x14087d400, x/tools/output/inventory/binaries.csv (5.1.1.1), 01_Original_Archive-004.7z BlueSkyPlan/BlueSkyPlan4/wizard.xml surgical guide workflow.
- OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/DentCraft/crates/dentcraft-design/src/margin_overhang.rs and Dental-CBCT-Viewer/src/core/guideValidate.ts.
- BSR_VS_OSS: Retained directional projection and separate bore clearance. Replaced triangle sampling with clipped 3D Voronoi cells to recover the missed edge maximum. Calipers include strut endpoint disks and minimize the occupied plate fraction across yaw.
- GENERALIZATION: 16 rigid transforms each at 1000 and 5000 mm, permuted faces and tips, zero flips. Independent numerical controls on 100 random footprints × 5001 yaws and 100 triangles × 5000 barycentric points found no underestimate of spacing or missed sampled fit.
- G1–G3 boundaries retained. Disconnected supports fail and cannot anchor islands. Both keepouts reject equality and penetration. The column below reports synthetic results.
| Probe | Analytic | Measured |
| --- | --- | --- |
| Overhang edge, interior | 4.85, 5 mm | 4.85, 5 mm |
| 10 × 1 on 8 × 8 | 11/√2 per axis | 7.778175 mm PASS, 7.77 plate FAIL |
| Tip z 4.75, 4.7500000005 | 0, −5e−10 mm | Both keepouts FAIL within 1e−12 mm |
| 6 × 6 × 4 upward recess | Blocked, then drained | FAIL, then PASS |
- Process-local HMAC binds input digest, nested specs, metrics and decisions. Diagnostics independently check aggregates, provenance and #134 graph ownership. Masked arrays, changing generators, hostile strings and glued F06 labels covered.
- REAL_CASES: real_lower and real_upper PASS on both runtimes with ReviewGraph attached and unchanged, 5 mm standoff and co-transform at 1000 mm. Each demo anchors a synthetic slab to local tooth data. No fitted guide, force model, printer calibration or clinical validation.
- Targeted pytest -q -n 1 on tests/test_v2_149_guide_print_support_and_orientation_qc.py with both sample variables set to implantvn/outputs/demo_bundles, LANG=LC_ALL=en_US.UTF-8 and PYTHONUTF8=1. Shared .venv 3.14.6 and headless PythonSlicer 3.9.10 each reported 33 passed, zero skips. Cached wheels only, no installs.
- Both runtimes resolved /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/V2-149/ivn/__init__.py.
- Gates passed on both runtimes. AST 3.9 (3/3), portability (0 violations), Windows readiness (318 files, 0 findings), check_wp_gate.py --wp V2-149 --base main OK, git diff --check clean.
