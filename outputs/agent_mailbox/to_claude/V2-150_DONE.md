# V2-150 R2 — Occlusal plane, directed midline, bilateral Spee and arch symmetry

- `team/V2-150` at `62ee07ad` includes `main` at `9d91bb54`. All eight AUDIT_V2150 findings addressed locally. Uncommitted for Coordinator review and independent re-audit.
- Scope includes the V2-150 core, Slicer logic, unit tests and this note. No changes to contracts, shared review or PHI/F06 code.
- P1-1 and P1-2 require exact #134 graph storage, original log property, descriptor checks, owned audit log and plain keys. Local F06 checks reject glued labels without echo and retain Vietnamese controls.
- P1-3 through P1-5 reject ambiguous TLS normals, vanishing projections, missing or coincident supports, tied endpoints and opposite extrema. Missing evidence blocks PASS using existing failure codes.
- P1-6, P1-7 and P2-1 enforce tooth quadrant and zenith direction. Spee limits must be finite and ordered. The 6° mandibular fixture now uses mandibular teeth.
- Both runtimes imported `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/V2-150/ivn/__init__.py`. Ran `pytest -n 1 -q tests/test_v2_150_occlusal_plane_cant_and_arch_symmetry_qc.py` with both demo directory variables, UTF-8 locale and PYTHONUTF8=1.
- Shared .venv 3.14.6 — 59 passed in 14.78s, zero skipped. Headless PythonSlicer 3.9.10 — 59 passed in 37.53s, zero skipped with zipimport pytest 8.3.5 and xdist 3.6.1, no installation.
- Both runtimes passed Python 3.9 AST (3/3), portability (0 violations), Windows readiness (318 files, 0 findings) and WP gate against main. Working and main diffs passed whitespace checks.

| Synthetic input | Expected | Observed in both runtimes |
|---|---|---|
| Scatter diag(32,4,4) or normal on L or A | Undefined orientation | FAIL, null angles and normal |
| FDI 26 displaced 20 mm, five pairs | RMS 20/√5 mm | 8.94427 mm, FAIL |
| Symmetric arches, 1.5 mm depth | Bilateral 1.5 mm | 1.5 mm, PASS |
| Spee endpoint or opposite-sign tie | Ambiguous | Null depths, FAIL across all poses |

- BSR_READ: ~/Desktop/blue/x/kb/exhaust/shards/R-15_BlueSkyPlan_remaining_L3.jsonl lines 329,492 and x/tech/functions.sqlite BlueSkyPlan.exe visualizer 0x140dc1720/0x140dc0650, dragger 0x140e356f0. Checked x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_wizard.xml and 01_Original_Archive-004.7z member BlueSkyPlan/BlueSkyPlan4/wizard.xml.
- OSS_READ: ~/Desktop/implant/opensource/DentCraft/crates/dentcraft-design/src/orient.rs lines 110–158 (covariance ambiguity), dentistry-implant-planner/dentistry/arch.py and mouthtwin/src/features/pipeline/stages/occlusalPlane.ts (panoramic fit).
- BSR_VS_OSS: Retained the explicit cranial frame and landmark TLS fit. DentCraft checks separation for mesh PCA. Landmark SVD uses a numerical singular gap and projection checks without importing a mesh ratio or panoramic fallback.
- GENERALIZATION: Three Spee tie profiles, reversed order, seeds 0–7 at 1000/3000/5000 mm, both zenith directions, missing/duplicate cusps, spoofed getters and keys, forged persisted labels, ±21 mm and nonfinite bounds. Existing threshold comparison tolerances unchanged.
- REAL_CASES: PythonSlicer get_real_bundle smoke passed for real_lower and real_upper, eight mesh-derived points and four pairs each with constructed midlines. Both QC verdicts were FAIL before and after 1000 mm transforms under fixture limits. ESTIMATED draft_ai only. No GUI, Windows workstation or clinical acceptance.
