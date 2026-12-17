# V2-136 R3 — Zygomatic and pterygoid anchorage QC (BSP-M5-08 / BSP-M7-06)
- STATUS: Pending independent re-audit of `docs/audit/AUDIT_V2136R.md` on `team/V2-136`. Uncommitted changes relative to `2612687d`. Contracts unchanged.
- FILES: `ivn/zygomatic_anchorage_qc.py`, `slicer/ImplantVN/ImplantVNLib/logic/zygomatic_anchorage_step.py`, `tests/test_v2_136_zygomatic_and_pterygoid_anchorage_qc.py`, `outputs/agent_mailbox/to_claude/V2-136_DONE.md`.
- P1-1: Core and independent Slicer mirror retain the strongest separating lower bound through GJK and polishing. On stall they check the common normal, both caps on both bodies and projected witnesses. Uncertified separation yields collision. A certified stalled result uses the conservative bound. No change to numeric tolerances or clinical thresholds.
- P1-2: Diagnostics bind the canonical log descriptor, exact graph fields and log types on import. Legacy graphs and #134 audit graphs remain read-only. Tests reject substituted properties, log subclasses, extra fields, string-subclass keys and graph subclasses.
- P2-1: Six constructible NFKC duplicates still exercise evaluation, pair construction and forged diagnostics. A separate U+FF11 test checks the precise early identifier rejection or duplicate rejection on the legacy guard.
- BSR_READ: Under `/Users/dinhphuhuy/Desktop/blue`, `x/kb/K4_multi_implant_dossier.md`, `x/tech/functions.sqlite` (BlueSkyPlan.exe!0x1405e6e80 and !0x1405eb930 drill and collision alerts), `x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_wizard.xml` and `01_Original_Archive-004.7z` inventory (BlueSkyPlan4/wizard.xml and BlueSkyPlan.exe). See also `docs/knowledge/K10.md`.
- OSS_READ: `~/Desktop/implant/opensource/Dental-CBCT-Viewer/src/core/implantGeometry.ts` (implant axis and profile), `~/Desktop/implant/opensource/dentistry-implant-planner/dentistry/implants.py` (capsule envelope).
- BSR_VS_OSS: BSR identifies implant collision warnings. Neither inspected OSS model supplies a frustum separation certificate. R3 retains the full frustum geometry and uses analytical support bounds for separation.
- GENERALIZATION: R2 regression cases retained, including translated poses, tilted slabs, V-notch, shallow skew, subnormals, tampering and drill-only exits. R3 adds both orders at 5° with 1000 mm translation, seed 2690 and zero minimum.
| Analytical gap | Observed core and diagnostics in both orders |
| --- | --- |
| 0 mm | FAIL, 0 mm, collision true. Before R3 the reversed case passed. |
| 1e-10 mm | PASS, absolute error below 1e-12 mm, collision false. |
- IMPORT: Both `ivn` and `ImplantVNLib` resolve under `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/V2-136` on both runtimes.
- PYTEST: `pytest -q -n 1 tests/test_v2_136_zygomatic_and_pterygoid_anchorage_qc.py` with UTF-8 locale and demo bundles. .venv 3.14.6 `61 passed in 18.09s`, headless PythonSlicer 3.9.10 `61 passed in 61.87s`, zero skips. Slicer used existing pytest 8.4.2 and in-memory xdist 3.6.1, no installation.
- MAIN_REPLAY: Serial in-memory overlay of changed ivn and ImplantVNLib modules from main `e61d044d`, including #134 and the stricter identifier guard. Both runtimes passed 61/61 (19.93 s and 61.14 s respectively).
- SWEEP: 20 poses × 7 analytical rim gaps (0 to 10 mm) × 2 orders per runtime, 280/280 core and mirror results identical. Maximum absolute errors 1.17e-13 mm (.venv) and 8.71e-14 mm (PythonSlicer).
- GATES: Python 3.9 AST on all three files, portability 0 violations, Windows readiness 272 files / 0 findings, `check_wp_gate.py --wp V2-136 --base main` OK, `git diff --check` clean.
- REAL_CASES: Headless module tests on local `real_lower` and `real_upper` use sampled CBCT mask convex hulls, constructed trajectories and a reference plane. Baseline PASS, +7 mm overextension FAIL for orbital clearance and protrusion, 1000 mm rigid-transform errors below 1e-11 mm, graph unchanged.
- LIMITS: ESTIMATED / draft_ai on macOS. No GUI, Windows workstation, independent sign-off or clinical validation.
