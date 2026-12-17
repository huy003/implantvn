VERDICT: FAIL
Audited Commit SHA: f4c926bb (branch `team/AUDIT-V2118`, WP `V2-118 R3`)
Main Base SHA: d9d728b6
Auditor: Neon Extra (independent opposite-model adversarial re-audit of Carbon High `V2-118 R3`)
Finding Counts: P0: 0 | P1: 2 | P2: 1 | P3: 0

## Summary & Verification Matrix
- **Static Gates (4/4 PASS):**
  - Python 3.9 AST (`ast.parse(..., feature_version=(3, 9))`): `4/4` PASS (`ivn/crown_bottom.py`, `ivn/margin_line.py`, `slicer/ImplantVN/ImplantVNLib/logic/tooth_seg_step.py`, `tests/test_v2_118_crown_margin_astra_hotfix.py`).
  - `python3 scripts/check_portability.py ivn slicer scripts` -> `OK: 0 portability violations found.`
  - `python3 scripts/check_windows_readiness.py ivn slicer scripts` -> `Windows readiness: 268 files, 0 findings (advisory)`.
  - Legacy ortho branding hits: `0` across all 4 files.
- **Regression Pytest (sandbox system Python `3.14.6`, in-memory `pydicom` stub, `ivn.__file__` & `ImplantVNLib.__file__` verified inside `AUDIT-V2118`):**
  - `tests/test_v2_118_crown_margin_astra_hotfix.py` + `tests/test_v2_100_crown_emergence_profile_and_margin_fit_qc.py`: **`90 passed, 4 skipped, 0 failed` in `171.66s`** (all 4 skips are solely external `real_lower`/`real_upper` bundles outside the CLI sandbox; Lead independently verified `94 passed` on `.venv 3.14.6` + headless `PythonSlicer 3.9.10` `RAN=3` + `check_wp_gate` at `f4c926bb`).
- **Prior `AUDIT_V2118R.md` P1 Replay Status:**
  - **Prior `P1-1` (4/4 prior repros CLOSED at origin + `SE(3) 1000 mm`, plus aligned `V2-100` `watertight_intaglio`/`watertight_cup`):**
    - `60.0°` scalloped solid crown -> `FAIL 60.000000°`, `gap=0.000000 mm` (`SE(3) d_ang=4.26e-13, d_gap=1.03e-13`).
    - `28.0°` scalloped solid crown -> `FAIL 28.000000°`, `gap=0.000000 mm` (`SE(3) d_ang=4.83e-13, d_gap=1.07e-13`).
    - `15°` tilted solid cylinder -> `PASS`, `n_em=555` (`0/384` deleted cameo faces), `gap=0.000000 mm` (`SE(3) d_ang=1.16e-11, d_gap=1.17e-13`).
    - C-shaped closed solid crown open at `(30°, 60°)` -> `28°` bay flare `FAIL 27.955413°`, `60°` bay overhang `FAIL 59.953377°`, clean vertical C-crown `PASS gap=0.000000 mm` (`SE(3) d_ang<=6.50e-12`).
    - `V2-100` `watertight_intaglio` & `watertight_cup` (polar-aligned grids) -> `vert0 PASS 0.000000°`, `buccal60 FAIL 60.000000°`, `20°` scalloped cone `PASS 20.000000°` (`SE(3) d_ang<=8.47e-12`).
    - **HOWEVER, adversarial subdivision on the exact `P1-1` scalloped solid crown uncovered an unbounded `axis_bottom_fan` False-PASS (`P1-2` below), and the uncached 24-ray BVH loop introduced a severe `Fraction`-fallback performance bottleneck (`P2-1` below).**
  - **Prior `P1-2` (knife-edge hollow cup monotonicity CLOSED at origin + `SE(3) 1000 mm`):**
    - `dr=0.08 mm`, `theta in (80°, 81°, 82°, 85°, 88°, 89°, 89.5°)` -> strict monotonic `FAIL` (`80.000000°`, `81.000000°`, `82.000000°`, `85.000000°`, `87.995712°`, `88.997855°`, `89.498927°`), `gap=0.000000 mm` (`SE(3) d_ang<=8.11e-11`).
    - `dr=1.0 mm`, `theta in (80°..89.5°)` -> exact `FAIL` (`80.000000°..89.500000°`), `gap=0.000000 mm` (`SE(3) d_ang<=7.29e-12`); scalloped knife-edge cups (`80°, 82°, 85°, 88°`) also `FAIL`, `gap=0.000000 mm`.
    - **HOWEVER, the new `V2-118 R3` `intaglio_bottom_annulus` vertex-height guards broke staggered/remeshed and multi-ring scalloped hollow crowns (`P1-1` regression below).**
  - **Prior `P1-3` (100% CLOSED — 0 bypasses across 7,584+ adversarial tokens):**
    - All `10/10` new bypasses (`SIT\u0301Ehú`, `SIT\u0301Ehu\u0301`, `SIT\u0301Ehü`, `CRN\u0302Xhủ`, `SITE\u0300\u0301Ehú`, `BONE\u0301\u0302Ehú`, `SITE1Ehú`, `850Ehú`, `SITE_Hhủ`, `CRN_Hhú`) and all `16/16` prior bypasses (8 NFC + 8 NFD) are BLOCKED with `0` echo in both `crown_bottom.py` and `tooth_seg_step.py`.
    - All `12/12` clean Vietnamese labels (`"Thử_răng_46"`, `"Chủ_hàm_dưới_46"`, `"Hàm dưới: răng 46"`, `"Thử_nghiệm_1"`, `"Chủ_Răng_46"`, `"Phủ_sứ_răng_21"`, both NFC & NFD) PASS with `phi_free=True` and round-trip JSON cleanly.
    - Independent 7,584-token Unicode/combining-mark/delimiter/F06/PHI fuzzing suite confirmed `0` echo leaks, `0` `crown_bottom` vs `tooth_seg_step` mismatches, and `0` bypasses of canonical `ivn.phi_f06_guard`.

## Blocking Findings (2 P1)

### P1-1 — `V2-118 R3` `intaglio_bottom_annulus` Regression Breaks Staggered / Remeshed & Multi-Ring Scalloped Hollow Crowns (`0°` Vertical & `20°` Clinical Cone False-FAIL at `88.5°–90.0°`) (`ivn/crown_bottom.py:4303-4375`)
- **Defect:** Real watertight hollow dental crowns (CAD boolean, Marching Tetrahedra / `build_crown_bottom`, remeshed STL) do NOT align inner-bore and outer-cameo vertices on identical polar azimuth angles `theta_i`, and scalloped bottom walls frequently span `>= 2` radial triangle rings. Three lines in `V2-118 R3`'s tightened `intaglio_bottom_annulus` reject genuine radially-horizontal scalloped bottom walls (`z_in(theta) == z_out(theta) == z_m(theta)`), leaking bottom-wall triangles (`nz ~ -0.92..-1.0`) into `cameo_mask` and causing clean passing crowns to **False-FAIL at `88.5°–90.0°`** (a direct regression from `V2-118 R2`, which passed staggered scalloped hollow crowns cleanly):
  1. **Cross-azimuth height check (`ivn/crown_bottom.py:4348`):** `if float(crown_z[v_out_best]) > float(crown_z[v_in_best]) + 1e-4: continue` directly compares `z` of two vertices at *different* azimuths (`theta_out != theta_in`). Along any sloped scallop `z_m(theta)`, this fails by first-order `O(|z_m'| * d_theta) ~ 0.03 mm >> 1e-4 mm` (rejecting `50/96` bottom faces on `stagger=0.50, n=48`).
  2. **Sub-sagitta fixed tolerance (`ivn/crown_bottom.py:4367`):** `if float(crown_z[vo_k]) > z_ref + 1e-4` uses a fixed `0.1 µm` tolerance that is `20x` smaller than the second-order chord sagitta `|z_m''| * d_theta^2 / 8 = 0.00214 mm` of a smooth concave-down scalloped inner rim (`n=48`), rejecting `46/96` bottom faces (`max dz_ref = 0.002139 mm`) even though **`0/96` faces fail the meridional flatness check at line 4360** (`max nr_sp/nm_len = 0.0066 <= 0.015`, `max dz_ref/dr = 0.0053 <= 0.015`).
  3. **1-ring vertex adjacency cap (`ivn/crown_bottom.py:4304`):** `has_in_and_out_v` only inspects faces directly touching `inner_v_mask`, leaving outer radial rings of a `>= 2`-ring subdivided scalloped bottom wall in `cameo_mask`.
- **Repros (verified at origin + `SE(3) 1000 mm`, `implant_platform_lps=[0,0,0]`, `occlusal_axis_lps=[0,0,1]`, `max_emergence_angle_deg=35.0`, `max_margin_gap_mm=0.20`, `min_cervical_collar_height_mm=0.30`, `emergence_zone_height_mm=3.0`):**
  1. **Staggered `V2-100` `watertight_intaglio` (`0.0°` vertical scalloped ellipse `a=2, b=4, z_m=0.5+0.5*cos^2, wall_t=0.4, n=48`, `ths_in = ths_out + pi/48`):**
     - Aligned (`stagger=0.0`): `PASS, max=0.000000°, mean=0.000000°`
     - Staggered (`stagger=0.5`): **`FAIL, max=89.693810°, mean=4.385739°, gap=0.000000 mm, failure_reasons=('emergence_angle_exceeds_max',)`** (`SE(3) d_ang=7.13e-12`)!
  2. **Staggered `V2-100` `watertight_cup` (`0.0°` vertical scalloped ellipse, `ths_in = ths_out + pi/48`):**
     - Staggered (`stagger=0.5`): **`FAIL, max=89.693810°, mean=4.385739°, gap=0.000000 mm`** (`SE(3) d_ang=7.13e-12`)!
  3. **Staggered clinical `20.0°` conical scalloped `watertight_cup` (`r_m=2.0, z_m=0.5+0.5*cos^2, wall_t=0.4, n=48`):**
     - Aligned (`stagger=0.0`): `PASS, max=20.000000°, mean=19.936633°`
     - Staggered (`stagger=0.5`): **`FAIL, max=89.696246°, mean=23.187794°, failure_reasons=('emergence_angle_exceeds_max',)`** (`SE(3) d_ang=3.60e-12`)!
  4. **Tiny `0.1 mm` physiological scallop (`0.0°` vertical circular hollow `r_out=2.5, r_in=1.2, n=64, z_m=0.5+0.1*cos^2, stagger=0.5`):** -> **`FAIL, max=89.989400°`**! (`stagger=0.25, n=48, amp=0.5` -> **`FAIL, max=88.503048°`**, `SE(3) d_ang=7.80e-12`!)
  5. **2-ring radially subdivided scalloped bottom wall (`0.0°` vertical circular hollow `r_out=2.5, r_mid=1.85, r_in=1.2, n=48, stagger=0.0`):** -> **`FAIL, max=88.504620°`**!
- **Fix:** (1) Remove the cross-azimuth vertex check at `ivn/crown_bottom.py:4348`. (2) In `ivn/crown_bottom.py:4367`, replace the fixed `z_ref + 1e-4` bound with a radial-slope bound aligned with the meridional flatness limit (`0.015`): `crown_z[vo_k] > z_ref + 0.015 * max(float(r_v[vo_k]) - r_ref, 0.0) + 1e-4` (knife-edge flares `<= 89.1°` have `cot(theta) > 0.015` AND `nr_sp/nm_len > 0.015` so all `80°–89°` knife-edge cups stay `100%` preserved, while curved scalloped rim sagitta `dz/dr <= 0.0053` passes cleanly). (3) Flood-fill `intaglio_bottom_annulus` from verified seed faces across edge-adjacent non-inner faces that also satisfy `(nz_merid < -0.90) & (nr_merid <= 0.015)` and `z_v <= z_ref(d_v) + 0.015 * max(r_v - r_ref, 0.0) + 1e-4`, stopping at the outer cameo crease (`nr_merid > 0.015` or `nz_merid >= -0.90`).

### P1-2 — Unbounded `axis_bottom_fan` Silently Deletes `30.1°–90.0°` Overhanging Cameo Faces Touching `r = 0` at Any Height -> Catastrophic False-PASS (`0.000000°`) & `30°` Monotonicity Cliff (`ivn/crown_bottom.py:4294-4299`)
- **Defect:** `axis_bottom_fan = (~inner_mask) & (~intaglio_roof_mask) & (nz_f < -0.5) & (r_min_f <= 1e-4)` (`ivn/crown_bottom.py:4294-4299`) has **zero axial-height bound (`z`)**. It was intended solely for rounded/flat bottom caps anchored at the bottom pole `z_min_crown` (e.g., `test_r2_p1_1d` at `(0, 0, 0.45)`), but in fact deletes **every** overhanging cameo face with `theta > 30°` (`nz_f < -0.5`) at *any* height `z` whenever the triangulation places a vertex within `1e-4 mm` of the implant axis `(0, 0, z)`. Simply refining a coplanar overhang face with one vertex at `(0, 0, z_mid)` silently flips catastrophic `35°–90°` overhangs to `0.000000° PASS` (violating both mesh-subdivision invariance and clinical monotonicity!).
- **Repros (verified at origin + `SE(3) 1000 mm`, exact `P1-1` Repro #1 genus-0 closed solid scalloped crown `y in [-2, 2]`, `[(3.5,0.5), (3.5,4.5), (-0.3,4.5), (-0.3,z_hi), (0.6,1.0), (0.6,0.5)]`, true `gap=0.000 mm`, single coplanar interior vertex inserted on the overhang face at `(0, 0, z_mid)` strictly `0.85–1.63 mm` above `z_min_crown = 0.50 mm`):**
  - `max_emergence_angle_deg=20.0, max_margin_gap_mm=0.10`:
    - `theta = 28.0°` (`z_mid = 2.128 mm`, `nz = -0.469`): `FAIL, max=28.000000°, gap=0.000000 mm`
    - `theta = 35.0°` (`z_mid = 1.857 mm`, `nz = -0.574`): **`PASS, max=0.000000°, mean=0.000000°, gap=0.000000 mm, failure_reasons=()`** (`SE(3) d_ang=9.87e-12`)!
    - `theta = 45.0°` (`z_mid = 1.600 mm`, `nz = -0.707`): **`PASS, max=0.000000°, mean=0.000000°, gap=0.000000 mm, failure_reasons=()`** (`SE(3) d_ang=9.87e-12`)!
    - `theta = 60.0°` (`z_mid = 1.346 mm`, `nz = -0.866`): **`PASS, max=0.000000°, mean=0.000000°, gap=0.000000 mm, failure_reasons=()`** (`SE(3) d_ang=9.87e-12`)!
  - `90.0°` horizontal cantilever shelf at `z = 1.50 mm` (`[(3.5,0.5), (3.5,4.5), (-0.3,4.5), (-0.3,1.5), (0.6,1.5), (0.6,0.5)]`, `margin` at `z_hi=2.0` on side walls, `max_emergence_angle_deg=35.0, max_margin_gap_mm=0.10`):
    - Unsubdivided: `FAIL, max=90.000000°, gap=0.000000 mm, failure_reasons=('emergence_angle_exceeds_max',)`
    - Subdivided at `(0, 0, 1.5)`: **`PASS, max=0.000000°, gap=0.000000 mm, failure_reasons=()`** (`SE(3) d_ang=2.32e-12`)!
- **Fix:** Restrict `axis_bottom_fan` (`ivn/crown_bottom.py:4294-4299`) so that the near-axis vertex (`rf <= 1e-4`) must actually sit at the crown's bottom pole AND the face must not rise above the cervical rim: `np.any((rf <= 1e-4) & (zf <= z_min_crown + 1e-4), axis=1) & (z_hi_f <= margin_z_max + 1e-4)`. This preserves `test_r2_p1_1` (`closed_flat_bot`) and `test_r2_p1_1d` (`rounded_bottom_20deg_cone`) while preventing deletion of upper overhangs crossing `r = 0`.

## Non-Blocking Findings (1 P2)

### P2-1 — Uncached Per-Face 24-Ray BVH Bore Enclosure Causes `177k+` Exact-`Fraction` Fallbacks (`28.6 s` on 2,304-Face Hollow Crown) & `15°` Discrete Ray Blind Gaps (`ivn/crown_bottom.py:4170-4231`)
- **Defect:** For every single `fi_c` in `inner_cand`, lines `4192-4231` cast 24 uncached horizontal BVH rays from `p_axis = zc_f * u_occ` (plus another 24 rays from the constant `p_axis_scallop` whenever the scallop fallback runs!), even when dozens of faces share the exact same `zc_f`. Because horizontal rays from `(0, 0, zc_f)` frequently graze edges/planes of symmetric rings, `TriangleBVH.intersections` falls back to pure-Python `fractions.Fraction` (`ivn/mesh_selfint.py:60(_exact_hit)`). Additionally, the `15°` discrete ray spacing leaves blind sectors narrower than `15°` when `margin_encloses_axis=True` (e.g., on a `350°` C-crown with a `10°` vertical through-slot at `(32°, 42°)` and a circular abutment margin enclosing `r=0`, `96/284` inner faces straddled the `10°` gap and triggered `intaglio_roof_mask` flood-fill across all `142` overhang faces).
- **Measurements:**
  - `480`-face knife-edge hollow cup (`192` inner faces): `5.0–11.4 s` per call (`17.84 s` under `cProfile` with `177,014` calls to `_exact_hit` consuming `14.31 s` in `fractions.Fraction`).
  - `2,304`-face hollow cup (`n_theta=96`, 5 axial rings, `960` inner faces): **`28.63 s`** for a single call (`90` synthetic pytest cases took `171.66 s`).
- **Fix:** Evaluate `p_axis_scallop` at most once per mesh, cache horizontal bore-enclosure results by `zc_f`, or (best) replace the per-face 24-ray BVH loop with a vectorized horizontal plane slice at unique `zc_f` heights checking exact 2D angular enclosure / winding of inward-facing bore loops around `r = 0` (eliminating both `Fraction` overhead for `>100x` speedup and `15°` discrete ray gaps while remaining `SE(3)`-invariant).
