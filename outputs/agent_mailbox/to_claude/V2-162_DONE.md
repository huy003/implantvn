# V2-162 R3 · Lateral sinus window and PSAA clearance QC
- STATUS: Coordinator review pending on `team/V2-162` at `4d7a612c` with main `f55ddeba` merged. R3 changes are unstaged.
- FILES: `ivn/lateral_sinus_window_qc.py`, `slicer/ImplantVN/ImplantVNLib/logic/lateral_sinus_window_step.py`, `tests/test_v2_162_lateral_sinus_window_and_psaa_qc.py` and this handoff.
- BSR_READ: Under `/Users/dinhphuhuy/Desktop/blue/`, `x/kb/findings/R_A_verification.md` §5 and `x/tech/functions.sqlite` (BlueSkyPlan.exe!0x1414859d0) cover segment proximity. Checked `x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_wizard.xml`, `BlueSkyPlan4_CNNRuntime_models_models.xml` and the corresponding archive entries in `01_Original_Archive-004.7z`. See `docs/research/R-08_bsr_exhaustion_part1.md` §1 for sinus coverage.
- OSS_READ: Under `~/Desktop/implant/opensource/`, `Dental-CBCT-Viewer/src/core/safety.ts` and `guideValidate.ts` check distances to traced anatomy. `dentistry-implant-planner/dentistry/plan_safety.py` and `ridge.py` address uncertainty and incomplete anatomy.
- BSR_VS_OSS: Neither reference implements PSAA clearance to a planar rounded window. Both QC paths project shifted endpoints in 50-digit Decimal arithmetic, use cross products to re-orthogonalize the frame, and bisect the monotone derivative of squared distance over the whole segment. Caller thresholds and existing comparison tolerances are unchanged.
- VERDICTS: Missing vessel or obstacle assessments yield UNKNOWN with PSAA_UNASSESSED or OBSTACLES_UNASSESSED. FAIL takes precedence. Infraorbital foramen and adjacent root violations have separate codes.
- INTEGRITY: R3 pins ReviewGraph, Artifact and _AuditLogList MROs and raw descriptors. It checks exact string keys, nested chain IDs, log ownership and record counts without calling overrides. Construction, validate() and to_dict() call _validate_qc_raw directly. AST comparison against HEAD confirmed unchanged validation logic and geometry.
- REGRESSIONS: 17 additional cases cover patched validate() during construction and serialization, descriptor replacement, non-plain keys with equality traps, extra log state, count mismatch and read-only None, empty, populated and deep-copied graphs.
- GENERALIZATION: Synthetic checks include segment reversal and subdivision, near-parallel axes in two orientations at three translations, 16 rigid motions, sharp and circular windows, zero-length segments and ULP boundaries. Prior R2 run of 512 sharp-rectangle probes at ±25 mm against rational piecewise quadratics gave maximum error 3.56e-15 mm.
- PYTEST: V2-162 file only, `-n 1`, both sample variables set, LANG and LC_ALL en_US.UTF-8, PYTHONUTF8=1. Shared .venv 3.14.6 gave 62 passed in 12.24s. Headless PythonSlicer 3.9.10 with cached pytest 8.4.2 gave 62 passed in 30.02s. Zero skips. Both imported `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/V2-162/ivn/__init__.py`.
- REAL_CASES: Both runtimes passed real_lower and real_upper bundle smoke tests with synthetic windows, vessels and septa positioned from local masks and affines. Research only. No anatomical extraction, interactive UI, Windows workstation or clinical validation.
- GATES: Python 3.9 AST on three files, portability (0 violations), Windows readiness (324 files, 0 findings), WP gate against main, `git diff --check` and `git diff --check main` passed.

| Synthetic probe | Analytic mm | Measured mm | Verdict |
|---|---:|---:|---|
| Rounded corner, split or unsplit | −0.121707376524 | −0.121707376524 | FAIL |
| Long segment endpoint | 1.9999999701976776 | 1.9999999701976776 | FAIL |
| Floor, six poses | 1.999999996 | 1.999999996 | FAIL |
