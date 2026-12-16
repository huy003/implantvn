VERDICT: FAIL

# Independent Cross-Model Re-Audit — `AUDIT-V298R` (`V2-98` R2 @ `a0f8e95`)
- **Counts:** `P0: 0 | P1: 2 | P2: 0 | P3: 1` (2 blocking `P1`s remain before merge to `main`).
- **Scope, Gates & Tests (ALL PASS):** Exact 9 allowed files + `docs/audit/AUDIT_V298.md`, `0` `tests/contracts/` edits, `0` binary files, `0 legacy ortho branding`, clean `git merge-tree --write-tree main HEAD` (`31cce6a83a653262b29e348cd0e23e66fdbdd682`); `AST_39_OK 8`, `check_portability.py` (`0`), `check_windows_readiness.py` (`0` / 267 files), `check_wp_gate.py --wp V2-98 --base main` (`OK`).
- **Dual-Runtime Verification (in-worktree `ivn` & `ImplantVNLib` confirmed on both `.venv 3.14.6` & `PythonSlicer 3.9.10`):**
  - `pytest` (with `PYTHONPATH="$PWD:$PWD/slicer/ImplantVN"`): `tests/test_v2_98*.py tests/test_v2_95*.py tests/test_v2_94*.py` -> `94 passed`; `tests/test_v2_80*.py -k sinus` -> `4 passed`.
  - Headless `PythonSlicer 3.9.10`: `real_lower` (`UNKNOWN, h=4.836, nav=PASS`), `real_upper` (`UNKNOWN, h=10.754, min_w=4.889, nav=PASS`); commercial `Dess Scanbody.ctm` (`r=2.9948, area=12.293, rms=0.00116`) & `Dess Scanbody-remeshed.ctm` (`r=2.9825, area=9.966, rms=0.00666`) `PASS` identically on BOTH 3.14.6 & 3.9.10 at identity & `SE(3) 1000 mm`.
- **Prior `AUDIT-V298` Closure:** `P2-1` (ridge `5e-10`/`5e-13` & exact `min_width_mm`) **CLOSED**; `P2-2` (`850GV`, `GV_850`, `H_U`, `D.2`, `D__2` `0`-echo + `sinus` `rbh_lower_bound_mm > rbh_display_mm` incl. `sinus_readiness_metrics`) **CLOSED**; uncollared `P1-1` (`0/112` leaks across `55°–90°` & 6 `SE(3)`) and CamelCase/`>=13`-digit/`Cf` `P1-2` (`Birth_Date`, `Benh_Nhan`, `123:456:7890`, `SITE\u202e46` blocked; `IMP-46`, `site_16`, `XNav_F1` pass) **CLOSED**, **BUT** two blocking adversarial bypasses remain:

## Blocking Findings (`P1`)
1. **`[P1-1R]` `ivn/bite.py:4201-4224` — `comp_az_span_deg > 180.0` STILL bypassed by ANY stepped/chamfered 360°-collared scanbody with a kinked V-bevel (`15°–90°`):**
   - On commercial-style stepped-collar scanbodies (`r_post=3.0, r_collar=2.2, h_collar=3.0, h_post=9.0`, chamfered transition), the 360° recessed collar joins the upper kinked V-bevel into one component with `comp_az_span_deg = 360° > 180°`, triggering the `<=2°` split that slices the V-bevel along its crease!
   - **Dual-runtime repro (`3.14.6` & `3.9.10`):** ALL 5 kink angles `15°/30°/45°/60°/90°` **FALSE-PASS** (`area=17.03..10.10 mm²`, `rms=1.45e-3..1.93e-16 mm`, **`norm_err=7.53°..45.0°`**, with `SE(3) 1000 mm` normal branch flips: `30°/45°` `3/6`, `90°` `2/6`, `15°/60°` `1/6`).
   - **Fix:** Inside the `>180°` sub-facet split, reject any lateral `sub_comp` sharing a sharp crease (`edge_dot < cos(2°)`) with another large coplanar recessed-lateral `sub_comp` (`area >= 0.25 * a_u`), and reject ambiguous multi-flat ties (`area_2 >= 0.70 * area_1` with `dot < cos(5°)`). Commercial `Dess Scanbody*.ctm` has 1 unique flat bordering curved faces only, so it remains `PASS`.
2. **`[P1-2R]` `ivn/nav_export.py:1365-1370,1428-1433` & `reslice_measure_step.py:429-434,470-473` — ALL-CAPS & lowercase concatenated PHI tags pass verbatim (`phi_free=True`):**
   - **Dual-runtime repro (`3.14.6` & `3.9.10`):** `8/8` bypass BOTH `verify_nav_fiducial_lever_arm_tre` AND `ridge_and_anterior_loop_diagnostics` verbatim with `phi_free=True`: `SITEDOB=20000101`, `SITEMRN88991`, `CASEDOB=20000101`, `casedob=20000101`, `casemrn=8899`, `MYFULLNAME=NGUYEN`, `MYNAME=NGUYEN`, `SITECCCD=12345678` (no case transition for `camel_split`; omitted from `UNAMBIGUOUS_SUBSTR_RE`).
   - **Fix:** Add `(?:full|first|last|given|family|sur)[\s_.-]*name|cccd|cmnd|(?:dob|mrn|ssn)(?:\s*['"]?\s*[:=]|\s*\d)|(?:name|phone|tel|address|email)\s*['"]?\s*[:=]` to `UNAMBIGUOUS_SUBSTR_RE` in both modules (preserves `IMP-46`, `site_16`, `XNav_F1` & avoids `"adobe"`).

## Minor Hygiene Finding (`P3`)
3. **`[P3-1]` `tests/test_v2_98_astra_w11w13_cross_review_fixes.py:13`:** Missing `slicer/ImplantVN` `sys.path` bootstrap (unlike `test_v2_94`/`test_v2_95`), so bare `pytest tests/test_v2_98*.py` without explicit `PYTHONPATH` fails collection (`ModuleNotFoundError: ImplantVNLib`).

*Verification level: headless dual-runtime (`Python 3.14.6` + `PythonSlicer 3.9.10`), real CBCT bundles + in-memory commercial `.ctm`; no Slicer GUI launched.*
