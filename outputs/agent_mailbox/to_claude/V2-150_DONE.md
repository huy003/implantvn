# V2-150 R4 — Occlusal plane cant and arch symmetry

- AUDIT_V2150R2 fixes on `team/V2-150` at `760e115a`, synced with `main` at `d7197844`. Left uncommitted for Coordinator and independent re-audit. Only the V2-150 core, Slicer logic, unit tests and this note changed (0 edits in `tests/contracts/`, `ivn/phi_f06_guard.py`, or `slicer/ImplantVN/ImplantVNLib/logic/review.py`).
- P1-1 primes `copyreg._slotnames(base)` on `ReviewGraph`, `Artifact`, and `_AuditLogList` before capturing pinned class `__dict__` snapshots so `copy.deepcopy` on populated graphs never invalidates `_check_review_layouts()`, while still rejecting post-import class/slotname/container tampering with zero mutation and zero echo.
- P2-1 extends the import-bound `_GLUED_F06` regex to reject TitleCase glued-HU compounds (`Sitehu`, `Sitehu_850`, `Jawhu`, `Jawhu_850`) with zero echo across `case_id`, `landmark_id`, and `case_tag` (even with `OcclusalPlaneSymmetryQC.validate` or `_GLUED_F06` monkeypatched), while preserving clean Vietnamese/clinical controls (`khu_1`, `thu_2`, `phu_1`, `nhu_1`, `chu_vi_1`, `thu_nghiem_1`, `Răng_16_đỉnh_múi`, `ARCH-U1`, `exam_123`).
- Both runtimes loaded `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/V2-150/ivn/__init__.py`. The standalone test adds the worktree Slicer library path. Both demo variables pointed to the local bundles with LANG=LC_ALL=en_US.UTF-8 and PYTHONUTF8=1.
- `tests/test_v2_150_occlusal_plane_cant_and_arch_symmetry_qc.py` passed on shared .venv 3.14.6 (`pytest -q -n 1`, 152 passed, 0 skipped) and headless PythonSlicer 3.9.10 (cached pytest 8.4.2, `-q -o addopts=""`, 152 passed, 0 skipped). Zero installs.
- Python 3.9 AST 3/3, portability 0 violations, Windows readiness 0 findings, WP gate against main OK, `git diff --check` clean.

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
