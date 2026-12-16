VERDICT: FAIL

# Independent Cross-Model Audit — `AUDIT-V298` (`V2-98 @ 8a7dfd4`)
- **Counts:** `P0: 0 | P1: 2 | P2: 2 | P3: 0` (2 blocking `P1`s require remediation before merge to `main`).
- **Scope & Hygiene:** Exact 9 allowed files, `0` `tests/contracts/` edits, `0` binary files, `0 legacy ortho branding`, `git merge-tree --write-tree main HEAD` clean (`f84ccc1c0195b0498475ada371d3985e2478d2f9`).
- **Static Gates (4/4 PASS):** `AST_39_OK 8`, `check_portability.py` (`0` violations), `check_windows_readiness.py` (`0` findings / 267 files), `check_wp_gate.py --wp V2-98 --base main` (`OK`).
- **Runtimes & Real Cases (in-worktree `ivn` + `ImplantVNLib` verified on both):**
  - `.venv 3.14.6`: `pytest -q -n 1 --tb=short tests/test_v2_98*.py tests/test_v2_95*.py tests/test_v2_94*.py` -> `90 passed` (`0 failed`).
  - Headless `PythonSlicer 3.9.10`: `real_lower` (`UNKNOWN`, `h=4.836 mm`, `phi_free=True`, `nav=PASS`) & `real_upper` (`UNKNOWN`, `h=10.754 mm`, `min_w=4.889 mm`, `phi_free=True`, `nav=PASS`); in-memory commercial `Dess Scanbody.ctm` (`r=2.9948, area=12.293, rms=0.00116`) & `Dess Scanbody-remeshed.ctm` (`r=2.9825, area=9.966, rms=0.00666`) `PASS` identically at identity and `SE(3) 1000 mm`.
- **Original `XA_W11W13_ASTRA.md` Findings (`A–M`):** All 13 original repros pass on both Python 3.14.6 & 3.9.10 (ovals `0/96`, skipped-vertex `0/8`, `bevel_x_cut=1.9` monotonic, opposing jaw `UNKNOWN`, oblique `step_mm` consistent, `rbh_status=None`/`EvilStr` blocked, `AnteriorLoopSafetyQC` exact equality, `guide_window` zero-area & `tol=0` rim), **HOWEVER Fix H introduced `P1-1` and Fixes A/B/J/F left `P1-2`, `P2-1`, `P2-2`:**

## Blocking Findings (`P1`)
1. **[P1-1] `ivn/bite.py:4196-4215` — Fix H re-introduced kinked non-planar V-bevel FALSE-PASS & 60° `SE(3)` normal flip:**
   - When `mean_align < cos(25°)` (`0.9063`), `elif len(fa) > 0:` splits any contiguous recessed component at `edge_dot >= cos(2°)`. Concave V-bevels with kink `>=55°` (`cos(kink/2) <= 0.887`) split into flat half-planes and **FALSE-PASS** with `rms ~ 1e-16` and **`27.5°–45.0°` wrong indexing normal**!
   - **Repro (3.14.6 & 3.9.10):** Cylinder `r=2.1, h=9.0, x_cut=1.65` with concave V-bevel `55°/60°/70°/90°` (`min_flat_facet_area_mm2=5.0`, or `s95._make_kinked_v_bevel_mesh` at `8.0`) -> `4/4` & `5/5` **PASS** (`rms <= 3.1e-16`, `norm_err=27.5°..45.0°`). Symmetric `60°` V-bevel flips normal by `60°` across `SE(3) 1000 mm` (`4/6` seeds on 3.14.6; `5/6` on 3.9.10).
   - **Fix:** Restrict `<=2°` sub-facet splitting strictly to coaxial wrap-around collar components (azimuthal span `>180°` around post axis); never split localized V-bevel wedges (`<150°`).
2. **[P1-2] `ivn/nav_export.py:1333-1367` & `slicer/ImplantVN/ImplantVNLib/logic/reslice_measure_step.py:390-493` — Residual CamelCase PHI, 13-digit/underscore IDs & bidi/ZWSP pass verbatim with `phi_free=True`:**
   - **Repro (3.14.6 & 3.9.10):** Both `verify_nav_fiducial_lever_arm_tre` and `ridge_and_anterior_loop_diagnostics` accept verbatim with `phi_free=True`: CamelCase-prefixed PHI (`myPatientBirthDate=20000101`, `xnavPatientName=NguyenVanA`, `caseDOB=20000101`, `caseMRN=8899`, `casePatientID=PT123`) and `>=13`-digit / underscore-grouped IDs (`1234567890123`, `123_456_789_012`); `reslice_measure_step` also returns raw Unicode `Cf` bidi/ZWSP (`SITE\u202e46`) verbatim (`phi_free=True`).
   - **Fix:** Split CamelCase boundaries before marker scan; reject `>=9` digits after stripping `[\s._-]` (no 12-digit upper cap); reject Unicode `Cf`/`Zl`/`Zp`/`Cs`/`Co` directly in `_validate_diag_plain_str`.

## Non-Blocking Findings (`P2`)
3. **[P2-1] `ivn/pano.py:4496,4683` & `reslice_measure_step.py:626,721` — Sibling of Finding J (`math.isclose(..., 1e-9)` rounded ridge PASS):**
   - **Repro (3.14.6 & 3.9.10):** Forged `RidgeDepthWidthMeasurement(width_mm=6.0, buccal=3.0, lingual=3.0-5e-10)` (`sum=5.9999999995 < req_w=6.0`) passes `RidgeCrossSectionProfile.validate()` & `ridge_and_anterior_loop_diagnostics()` with `overall_status='PASS'`; `min_width_mm=6.0` also accepted when `depth_widths[0].width_mm = 6.0-5e-10`.
   - **Fix:** Enforce exact `min_width_mm == min(...)` and check threshold against `min(width_mm, buccal + lingual)`.
4. **[P2-2] `ivn/nav_export.py:1369-1372`, `reslice_measure_step.py:483-488`, `ivn/sinus.py:397-403` — `850GV` F06 bypass & sinus `rbh_lower_bound_mm > rbh_display_mm`:**
   - **Repro (3.14.6 & 3.9.10):** `850GV` passes both guards with `phi_free=True`; `sinus._compose_readiness_metrics(..., rbh_status='CERTIFIED', rbh_lower_bound_mm=9.0, rbh_display_mm=2.0)` returns `l6_quant_ready=True, blocker_code='NONE'`.
   - **Fix:** Block attached `(?:\d[\d.,]*\s*)?gv` in F06 scan and enforce `rbh_lower_bound_mm <= rbh_display_mm + 1e-9` when both are provided.

*Verification level: headless dual-runtime (`Python 3.14.6` + `PythonSlicer 3.9.10`), real CBCT bundles + in-memory commercial `.ctm`; no Slicer GUI launched.*
