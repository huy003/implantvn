# V2-162 R2 · Lateral sinus window and PSAA clearance QC
- STATUS: Coordinator review pending on `team/V2-162` after merging `main` (`973cdddd`) at `f48bc38b`. R2 edits are unstaged.
- FILES: `ivn/lateral_sinus_window_qc.py`, `slicer/ImplantVN/ImplantVNLib/logic/lateral_sinus_window_step.py`, `tests/test_v2_162_lateral_sinus_window_and_psaa_qc.py` and this handoff.
- BSR_READ: Under `/Users/dinhphuhuy/Desktop/blue/`, `x/kb/findings/R_A_verification.md` §5 and `x/tech/functions.sqlite` (BlueSkyPlan.exe!0x1414859d0) cover segment proximity. Checked `x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_wizard.xml`, `BlueSkyPlan4_CNNRuntime_models_models.xml` and the corresponding archive entries in `01_Original_Archive-004.7z`. See `docs/research/R-08_bsr_exhaustion_part1.md` §1 for sinus coverage.
- OSS_READ: Under `~/Desktop/implant/opensource/`, `Dental-CBCT-Viewer/src/core/safety.ts` and `guideValidate.ts` check distances to traced anatomy. `dentistry-implant-planner/dentistry/plan_safety.py` and `ridge.py` address uncertainty and incomplete anatomy.
- BSR_VS_OSS: Neither reference implements PSAA clearance to a planar rounded window. Both QC paths project shifted endpoints in 50-digit Decimal arithmetic, use cross products to re-orthogonalize the frame, and bisect the monotone derivative of squared distance over the whole segment. Caller thresholds and existing comparison tolerances are unchanged.
- VERDICTS: Missing vessel or obstacle assessments yield UNKNOWN with PSAA_UNASSESSED or OBSTACLES_UNASSESSED. FAIL takes precedence. Infraorbital foramen and adjacent root violations have separate codes.
- INTEGRITY: Slicer verifies exact ReviewGraph type, descriptor, field names and types, and audit log ownership without invoking log. Tests cover forged PASS, descriptor substitution, NFKC duplicates, fullwidth decimal rejection, DICOM canaries and numeric overflow. Shared guard, review implementation and contracts unchanged.
- GENERALIZATION: Synthetic checks include segment reversal and subdivision, near-parallel axes in two orientations at three translations, 16 rigid motions, sharp and circular windows, zero-length segments and ULP boundaries. Extra 512 sharp-rectangle probes at ±25 mm against rational piecewise quadratics gave maximum error 3.56e-15 mm.
- PYTEST: Full V2-162 file on macOS with both sample directory variables set. Shared .venv 3.14.6 `-n 1` gave 45 passed in 13.17s. Headless PythonSlicer 3.9.10 with cached pytest 8.4.2 gave 45 passed in 32.63s. Zero skips. Both imported `V2-162/ivn/__init__.py`.
- REAL_CASES: Both runtimes passed real_lower and real_upper bundle smoke tests with synthetic windows, vessels and septa positioned from local masks and affines. Research only. No anatomical extraction, interactive UI, Windows workstation or clinical validation.
- GATES: Python 3.9 grammar, portability, Windows readiness (316 files, zero findings), WP gate against main and `git diff --check main` passed. Recheck `git diff --check main...HEAD` after coordinator commit because the committed test still has the trailing blank line fixed in the worktree.

| Synthetic probe | Analytic mm | Measured mm | Verdict |
|---|---:|---:|---|
| Rounded corner, split or unsplit | −0.121707376524 | −0.121707376524 | FAIL |
| Long segment endpoint | 1.9999999701976776 | 1.9999999701976776 | FAIL |
| Floor, six poses | 1.999999996 | 1.999999996 | FAIL |
