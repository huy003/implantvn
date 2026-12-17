# V2-150 R3 — Occlusal plane cant and arch symmetry

- AUDIT_V2150R fixes on `team/V2-150` at `ebfa0ac4`, including `main` at `4e77a351`. Left uncommitted for Coordinator and independent re-audit. Only the V2-150 core, Slicer logic, unit tests and this note changed.
- P1-1 pins #134 class namespaces and MRO by identity, validates raw graph and log ownership, lowercase nonce, typed metadata and artifact IDs, and checks paired records with built-in list methods. No graph mutations or input echo.
- P1-2 uses bound DICOM and HU/GV compound patterns in core and diagnostics. All nine clean controls passed at landmark_id, case_id and case_tag. Persisted forged labels were rejected even with QC.validate bypassed.
- P2-1 requires a unique normal with `abs(n_S) > 1e-9` in both computations. This also bounds both projected lengths. Caller limits and G1–G3 checks are unchanged.
- Both runtimes loaded `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/V2-150/ivn/__init__.py`. The standalone test adds the worktree Slicer library path. Both demo variables pointed to the local bundles with LANG=LC_ALL=en_US.UTF-8 and PYTHONUTF8=1.
- `tests/test_v2_150_occlusal_plane_cant_and_arch_symmetry_qc.py` passed on shared .venv 3.14.6 (`pytest -q -n 1`, 138 passed in 17.77s) and headless PythonSlicer 3.9.10 (cached pytest 8.4.2, `-q -o addopts=""`, 138 passed in 40.06s). Zero skips and installs.
- Python 3.9 AST 3/3, portability 0 violations, Windows readiness 330 files with 0 findings, WP gate against main OK on both runtimes. Working and main diffs passed whitespace checks.

| Synthetic input | Analytic expectation | Observed on both runtimes |
|---|---|---|
| L + A + t·S = 0, t = 0 or ±5e-10 | Undefined superior sign | FAIL, null normal, RMS and all plane angles |
| Same plane, t = ±2e-9 | Signed cant and pitch ±89.9999998854° | PASS within 1e-10° under 90° limits |
| Scatter diag(32,4,4) or normal on L or A | Undefined orientation | FAIL, null normal and angles |
| FDI 26 displaced 20 mm, five pairs | RMS 20/√5 mm | 8.94427 mm, FAIL |
| Symmetric arches, 1.5 mm depth | Bilateral 1.5 mm | 1.5 mm, PASS |

- BSR_READ: ~/Desktop/blue/x/kb/exhaust/shards/R-15_BlueSkyPlan_remaining_L3.jsonl lines 329,492 and x/tech/functions.sqlite BlueSkyPlan.exe visualizer 0x140dc1720/0x140dc0650, dragger 0x140e356f0. Checked x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_wizard.xml and 01_Original_Archive-004.7z member BlueSkyPlan/BlueSkyPlan4/wizard.xml.
- OSS_READ: ~/Desktop/implant/opensource/SlicerAutomatedDentalTools/ALI_IOS/ALI_IOS_utils/orientation.py lines 82–125, DentCraft/crates/dentcraft-anatomy/src/setup.rs lines 213–242 and dentistry-implant-planner/dentistry/arch.py lines 162–190.
- BSR_VS_OSS: BSR provides occlusion alignment and visualization. The Slicer tools orient the SVD fit using segmented anatomy. V2-150 uses the supplied cranial superior axis and rejects an unresolved sign while retaining the TLS singular gap.
- GENERALIZATION: Five diagonal slopes at identity and three seeded 1000 mm rigid motions, deleted and replaced methods, hostile keys, unequal logs, malformed bindings, reserved notes, separate DICOM hex prefixes and Vietnamese controls. Existing Spee tie, reversal and boundary tests passed.
- REAL_CASES: Verified real_lower and real_upper via get_real_bundle on .venv 3.14.6 and headless PythonSlicer 3.9.10. Smoke passed with eight mesh-derived points, four pairs and a constructed midline per case. Both QC verdicts remained FAIL under fixture limits before and after 1000 mm transforms. Synthetic + local headless smoke only, ESTIMATED draft_ai. No GUI, Windows workstation or clinical acceptance.
