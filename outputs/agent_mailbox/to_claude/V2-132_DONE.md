# V2-132 R6 — ASC emergence and ceramic wall QC (BSP-M5-06 / BSP-M7-05)
- STATUS: AUDIT_V2132R4 fixes (P0-1 oblique far-lip thin wall above s_out, P1-1 palatal-higher/premolar facial crest walk, P1-2 continuous tilted-roof exit criterion) implemented by Codex R6 (a29baf) and verified on both runtimes on team/V2-132 @ df228bde (synced with main @ 4e77a351). Documented analytic test updates approved by Coordinator: test_15 exact box-edge wall thickness `8*cos(20°)-10*sin(20°)-1 = 3.0973407 mm` (replacing obsolete `s<=s_out` artifact `>3.6`), and test_26 incisor apex `(0,9)` strengthened to require BOTH `FACIAL_ESTHETIC_EXIT_VIOLATION` and `RESTORATIVE_WALL_TOO_THIN` at exact `0.10 mm`.
- FILES: ivn/asc_emergence_qc.py, slicer/ImplantVN/ImplantVNLib/logic/asc_emergence_step.py, tests/test_v2_132_asc_emergence_and_ceramic_wall_qc.py, outputs/agent_mailbox/to_claude/V2-132_DONE.md.
- BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/findings/{R_D_bspcad_L3.md §1.2,R_G2_crown_bottom_L3.md §4}, x/tech/functions.sqlite BSP_CAD.dll_0A36E0CD3BAC CAD!0x18003b320 → 0x18016fd00 and 0x180100f40, x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_wizard.xml, 01_Original_Archive-004.7z BlueSkyPlan/BlueSkyPlan4/{BSP_CAD.dll inventory,wizard.xml}.
- OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/DentCraft/crates/dentcraft-design/src/crown.rs (CrownParams.required_thickness, margin ramp and 3D clearance checks).
- BSR_VS_OSS: Keep the BSR label-frame screw cylinder and distinguish occlusal surfaces from lateral walls as in DentCraft. Project whole edges onto the bore disk so a crossing between vertices cannot escape a vertex check.
- P0-1: Check every exposed forward exit edge including steep walls and radial tangencies beyond the centre exit. A side exit may reach the flat summit above the entire exit disk. Traverse that roof to test the opposite lip, preserving the existing incisor controls.
- P1-1: Start at horizontal at the sagittal summit. Bound roof inclination to 20° and each turn to 6° independently of clinical policy.
- P2-1: Pin V2-138 class layouts and raw methods, inspect exact storage and owner, validate native keys, chain pairs, nonce, artifact specifications and event/log parity via list primitives. Forged hooks are never called. Errors contain only fixed codes.
- ANALYTIC_VS_MEASURED: At 0/1000/5000 mm, absolute tolerance 1e-11 mm, both runtimes.
| Geometry | Expected mm | Measured mm | Result |
|---|---:|---:|---|
| Shoulder (β°, α°, x mm) (44,24,0.95), (46,24,0.95), (46,25,0.98) and (46,24,sec 24°) | 0 | 0 | FAIL wall |
| Incisor / 5.5° roof | 0.10 / 1.00 | 0.10 / 1.00 | FAIL facial margin |
| Adaptive and coarse barrel vaults / 15-point rounded summit | 2.50 wall / 1.50 margin | 2.50 / 1.50 | PASS |

- GENERALIZATION: Rigid rotations and translations, tangency, narrow opposite lip, intact roof, raised frusta, perimeter fans, thin-wall and angle controls retained. Empty, populated, deepcopy and None graphs pass unchanged. No clinical threshold, F06, PHI, contract or review.py edits.
- PYTEST: tests/test_v2_132_asc_emergence_and_ceramic_wall_qc.py, .venv 3.14.6 -q -n auto "109 passed in 14.01s", PythonSlicer 3.9.10 -q -o addopts="" with cached pytest 8.4.2 "109 passed in 54.26s". Zero skips and installs. Both imported /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/V2-132/ivn/__init__.py.
- REAL_CASES: LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1, both demo environment variables set. Local real_lower and real_upper IOS-anchored virtual crowns passed on both .venv and headless PythonSlicer. Straight 0° facial FAIL → 18° PASS, wall ≥0.8 mm, rigid-pose wall and cosine differences <1e-11.
- GATES: PythonSlicer 3.9 AST OK, portability 0 violations, Windows readiness 330 files with 0 findings, check_wp_gate.py --wp V2-132 --base main OK, git diff --check clean.
- LIMITS: Synthetic probes and local headless macOS smoke only. Faceted crest classification remains ESTIMATED, draft_ai, doctor confirmation required. Independent review, Slicer GUI, Windows workstation and clinical validation pending.
