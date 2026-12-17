# V2-141 R3 — Multi-Unit Abutment draw-path and screw clearance QC
- R3 changes are uncommitted on `team/V2-141` at `af6c5ced`. Only the four listed files changed. Independent review remains pending.
- Files: `ivn/mua_drawpath_qc.py`, `slicer/ImplantVN/ImplantVNLib/logic/mua_drawpath_step.py`, `tests/test_v2_141_mua_drawpath_and_screw_clearance_qc.py`, `outputs/agent_mailbox/to_claude/V2-141_DONE.md`.
- R3 P1 (`docs/audit/AUDIT_V2141R.md`) — Core and Slicer retain distinct axes, return the farthest-pair midpoint when it encloses all axes, and require all three vertices of each acute candidate on the enclosing boundary before tie resolution. The hemisphere and QC limits are unchanged.
- R3 P2 — `IMP-１` must raise `site_id: FORBIDDEN_UNICODE_CATEGORY` at construction or fail as a duplicate in all three entry points. Explicit duplicate checks cover superscript, ligature, fullwidth Latin and ten dash variants with zero echo.
- R2 checks retained for small cones, segment clearance, strict types, tampering, graph immutability, 64-site speed and guard parity.
- BSR_READ: `/Users/dinhphuhuy/Desktop/blue/x/kb/K4_multi_implant_dossier.md`, `x/tech/functions.sqlite` (BlueSkyPlan 0x140e15290 and 0x140b2b240), `x/tools/output/inventory/unique_binaries.csv`, `01_Original_Archive-004.7z` (catalog/implants/catalog_BlueSkyBio.bsc listing), R-09/R-16 abutment and clearance notes.
- OSS_READ: `~/Desktop/implant/opensource/dentistry-implant-planner/dentistry/implants.py:1-80` describes generic capsule geometry.
- BSR_VS_OSS: Retained BSR abutment rotation and clearance concepts with generic OSS capsule geometry. The spherical cap support test follows the geometric diameter bound and adds no clinical defaults.
- GENERALIZATION: At 30° with a 1e-8 rad interior tilt, both runtimes and layers returned exact +Z at rest. Each scenario also ran 32 × SE(3) at 1000 mm, seed 777. Extra cases cover an endpoint 5e-14 rad from its neighbor and interior triangles using both circumcenter formulas.
- REAL_CASES: Headless .venv and PythonSlicer loaded real_lower and real_upper via get_real_bundle. Synthetic sites anchored at each mesh centroid passed QC and transformed span/clearance checks (<1e-11 mm). ESTIMATED, draft_ai, doctor confirmation required. No GUI, Windows workstation or clinical validation.
| Expected step / limit (mm) | Measured at rest (mm) | Transformed results on each runtime (absolute error ≤1e-12 mm) |
|---|---|---|
| 1.0000004 / 1 | 1.0000004 | 32/32 FAIL with PLATFORM_HEIGHT_STEP_EXCEEDED |
| 0 / 0 | 0 | 32/32 PASS |
- Targeted pytest -q -n 1 on this worktree (`ivn.__file__` under `V2-141/ivn` on both) passed 20/20 on .venv 3.14.6 (11.69 s) and headless PythonSlicer 3.9.10 (28.47 s). Slicer used external pytest 8.4.2 with an in-memory xdist type alias for 3.9. Custom runners emitted one xdist assertion-rewrite warning.
- Both runtimes passed Python 3.9 AST parsing (3 files), portability (0 violations), Windows readiness (276 files, 0 findings) and check_wp_gate.py --wp V2-141 --base main. git diff --check clean.
- With main @ `e61d044d` guard and review modules loaded in memory, 20/20 passed on .venv (17.96 s) and PythonSlicer (28.36 s). The Slicer 64-site check exceeded 2 s once during concurrent scans (2.175 s) and passed in isolation (1.60 s for the whole test). No timing limit changed.
