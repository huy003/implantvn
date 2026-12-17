# V2-156 R5 — Guide STL export and sleeve BOM QC (BSP-M6-12)
- STATUS: Both findings in `docs/audit/AUDIT_V2156R3.md` reproduced on both runtimes before correction. Changes on `team/V2-156` remain uncommitted for Coordinator review.
- FILES: `ivn/guide_export_package_qc.py`, `tests/test_v2_156_guide_export_package_and_bom_qc.py`, `outputs/agent_mailbox/to_claude/V2-156_DONE.md`. Existing Slicer Step diagnostics exercised unchanged. No contract edits.
- BSR_READ: Under `/Users/dinhphuhuy/Desktop/blue`, checked `x/kb/K3_guide_dossier.md`, `x/tech/functions.sqlite` (BlueSkyPlan.exe 0x140df77c0, 0x140b13140, 0x1405e2b80 and BSP_CAD.dll 0x180171850), `x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_wizard.xml` and `01_Original_Archive-004.7z` listing for BlueSkyPlan/BlueSkyPlan4/{wizard.xml,BSP_CAD.dll}. See also `docs/research/R-02_R-03_bsr_dossier.md:54–90`.
- OSS_READ: Under `~/Desktop/implant/opensource/`, `Dental-CBCT-Viewer/src/core/guideValidate.ts:65–82` (channel and seat radii) and `DentCraft/crates/dentcraft-io/src/stl.rs:120–140` (little-endian f32 STL coordinates).
- BSR_VS_OSS: Kept BSR hard-subtraction intent and the configured BOM limits. The STL writer rounds vertices independently, so QC checks clearance and wall radii again on the rounded geometry.
- P0-1: Preserve local exterior clearance on both ends and extend through the enclosing component. Traverse section loops between axial vertex events to find the first opening. Retain unbounded centerline check.
- P2-1: Follow edge-connected inward faces entering either rim after rounding, exclude flat source caps, and clip the wall over the full BOM interval. Only axial coverage allows rim displacement. No threshold changes.
- GENERALIZATION: Tests 36–37 add six cases. The 0.05 mm pinhole over 0.25 mm at d=6.05 fails with zero matches and SLEEVE_BORE_MISSING_OR_OBSTRUCTED at identity and Rodrigues (2,−3,1), 0.813 rad, shifts 1000/5000 mm. Reversed axis at d=14.05 also fails. Open controls with disconnected cross-arch box pass.
- Additional probe on both runtimes found an opening before a distant ring on the same shell at d=14.05. All three poses passed. Core QC and Step agreed.
- Analytic vs measured maximum radial error (mm), with test limit 0.05 mm

| Geometry | Expected | Measured | Verdict |
|---|---:|---:|---|
| Open 32-sided tunnel | 2.5 × (1 − cos(π/32)) | 0.01203818 | PASS |
| 64-sided source at z=5000.0003 | 2.5 × (1 − cos(π/64)) | 0.00301136 | 2.65 flare flags STL_FLOAT32_QUANTIZATION_DEGRADATION, stl_float32_safe=False |
| Rounded 2.65 flare | 0.057840 | 0.05784006 | FAIL, SLEEVE_BORE_RADIUS_MISMATCH |
| Rounded 2.62 control | 0.046272 | 0.04627208 | PASS for source and rounded mesh |

- IMPORT: Both runtimes resolved `ivn` and `ImplantVNLib` inside the V2-156 worktree. Used LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 and IMPLANTVN_DEMO_BUNDLE_DIR.
- PYTEST: `-q -n 1 -p no:cacheprovider tests/test_v2_156_guide_export_package_and_bom_qc.py` on macOS. Python 3.14.6 (.venv) 60 passed in 91.59s. Headless PythonSlicer 3.9.10 60 passed in 193.97s with one assertion-rewrite warning for preloaded xdist.plugin. Local pytest 8.4.2 with xdist 3.9.0 type alias adapted in memory for Python 3.9, no package edits.
- REAL_CASES: Headless PythonSlicer module tests on real_lower and real_upper rejected raw open IOS with MESH_TOPOLOGY_INVALID. Synthetic guides at each arch centroid passed with 1000 mm pose drift <1e-11, PHI-free diagnostics and unchanged ReviewGraph.
- GATES: Both runtimes passed AST 3.9 for all three Python files, check_portability.py (0 violations), check_windows_readiness.py (276 files, 0 findings), check_wp_gate.py --wp V2-156 --base main and git diff --check.
- LIMITS: ESTIMATED / draft_ai, doctor confirmation required, printer calibration unverified. No GUI, end-to-end guide generation, Windows workstation, print or clinical validation. Independent sign-off pending.
