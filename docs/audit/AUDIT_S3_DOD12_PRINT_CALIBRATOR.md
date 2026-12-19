# Independent Audit — S3-DOD12-PRINT-CALIBRATOR

- Audited commit: `e67f334d6c9e39fa1dcee777ec5be95c78403838` (`team/S3-DOD12-PRINT-CALIBRATOR`), 2026-12-19.
- **VERDICT: PASS (0 P0 & 0 P1)** — finding counts: P0 0 · P1 0 · P2 2 · P3 0.
- Scope: read-only review of source/tests; the only working-tree addition is this report. No commit created.

## Scope and repository checks

- `HEAD` equals the requested SHA. `git diff --name-status main...HEAD` shows exactly two additions: `ivn/guide_fit_calibrator.py` and `tests/test_s3_dod12_guide_fit_calibrator.py`. The tip commit modifies those files relative to its parent; neither existed at the `main` merge base. `git status` was clean before writing this report.
- No `tests/contracts/*` changes. `git diff --check main...HEAD` is clean.
- Parsed `ivn/guide_fit_calibrator.py` with `ast.parse(..., feature_version=(3, 9))`: PASS; bare `except` handlers: none. The module AST has no Qt, VTK, Slicer, or network imports. It uses stdlib, NumPy and the existing `ivn.atomic_io`, `ivn.mesh_selfint`, and `ivn.phi_f06_guard` helpers.

## Requested executions

- `PYTHONPATH="/Users/dinhphuhuy/Desktop/implant:/Users/dinhphuhuy/Desktop/implant/slicer/ImplantVN:/Users/dinhphuhuy/Desktop/implant/scripts" /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/pytest -o addopts='' -q tests/test_s3_dod12_guide_fit_calibrator.py` — **76 passed in 31.66s** (no xdist).
- `/Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python scripts/check_portability.py` — **OK: 0 portability violations found.**
- Additional isolated probes (temporary files only): path `link_dir/../real_dir/probe.stl` rejected before lexical collapse; exporter invoked the self-intersection guard twice, with the second input equal to the float32-quantized vertex set. Both passed.

## Findings

- Topology: generator and exporter call strict closed-manifold/orientation/Euler/genus/positive-volume checks. Export rechecks after float32 welding/quantization, including self-intersection checking, before atomic write. Default sleeve coupon has K=6 holes/genus 6; the test checks analytic Euler characteristic/volume, float64 topology, STL round-trip topology and zero intersections.
- Path safety: path chain is walked before `abspath` collapses `..`, then checked again after normalization. Symlinks and Windows reparse points are rejected; the lexical traversal probe passed.
- Zero-PHI/F06: tests exercise rejection of personal names, email, phone, DICOM tag, identifying paths and HU text; profile/export payloads avoid local paths and never set `approved=True`.
- BSR/OSS alignment: `config/presets/guide_bsr_observed.json` identifies `guide.tube_gap_g_mm=0.20 mm (diameter)` and `guide.offset_mm=0.20 mm`; the test verifies these are represented in the bore and tooth-offset sweeps and exposes radial clearance as half the diametral value. BSR notes reviewed: `/Users/dinhphuhuy/Desktop/blue/x/kb/findings/R_E_splint_guide_L3.md`, `/Users/dinhphuhuy/Desktop/blue/x/kb/findings/R_D_bspcad_L3.md`; analysis files under `/Users/dinhphuhuy/Desktop/blue/x/tools/output/`; SQLite database is present at `x/tech/functions.sqlite`; archive listing contains `BlueSkyPlan/BlueSkyPlan4/BlueSkyPlan.exe`, `BSP_CAD.dll`, and `Launcher/Splint.exe`. OSS source reviewed: `opensource/Dental-CBCT-Viewer/src/core/guideGeom.ts` and `guideValidate.ts` (diametral channel tolerance and radial seat clearance), plus `opensource/DentCraft/crates/dentcraft-design/src/inner.rs` (independent local mesh/CAD implementation; no direct printer-coupon equivalent).
- Verification level: synthetic/local coupon and JSON profile tests only. No Slicer real-case run or clinical acceptance is claimed; this module generates printer coupons and profiles without patient geometry.

### P2 findings

1. The new test file does not directly lock in the two named hardening regressions: symlink-component traversal through `..` and float32-created self-intersection. The implementation passed isolated probes in this audit, but future changes could remove either guard without failing this module's tests.
2. `test_bsr_guide_preset_and_shrinkage_qc_parity` passes `guide.sw_tube_wall_mm` (2.7 mm) as coupon `wall_min_mm`. In the coupon generator, `wall_min_mm` means resin web/edge wall around test bores; BSR `SWGuideTubeWallThickness` is a tube-wall parameter. The geometry remains valid, but this test should avoid implying the two quantities are semantically equivalent.
