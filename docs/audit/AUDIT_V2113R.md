VERDICT: FAIL
Audited Commit SHA: bc927ac1
Main Base SHA: c4f41d07
Finding Counts: P0: 0 | P1: 2 | P2: 3 | P3: 1

# AUDIT-V2113R — Independent Opposite-Model Adversarial Re-Audit (`Neon Extra` on `V2-113 R2`)

- **Audited Branch / Commit:** `team/AUDIT-V2113` @ `bc927ac1` (`Carbon High` `V2-113 R2` vs `main @ c4f41d07`)
- **P0 Lock & Unlock Decision:**
  - **`ivn/crown_axis.py` P0 Perforation Vectors:** **0 P0 OPEN** (`AUDIT_V2113 P0-1` Repro A, Repro B, basal/tiny-port Z-bent slots, bent slot under roof, hybrid, unwelded, open-shell, bowtie, and inverted closed meshes all fail closed across identity & `SE(3) 1000 mm`). **HOLD `V2-113` merge** until `P1-1` (new angulated/scalloped hollow & Ti-base crown false-FAIL regression) and `P1-2` (`crown_eval.py` + `prosthetic_step.py` closed cusp-tip crash) close.
  - **`ivn/phi_f06_guard.py` (`V2-119` Unlock):** **`AUDIT_V2113 P1-2` CLOSED** (all standard spaced DICOM PS3.15 notations blocked with `0` echo across all 7 gates; `V2-119` unlock is no longer P1-blocked; only `P2-3` 4+ space padding remains).
- **Runtime / Verification Scope:** Standalone sandbox `python3 3.14.6` inside `AUDIT-V2113` (`ivn.__file__` verified strictly under `AUDIT-V2113`, in-memory `pydicom` stub for pytest/probes); Lead separately verified `819 passed, 0 failed` on `.venv 3.14.6`, headless `PythonSlicer 3.9.10` (`real_lower`/`real_upper`), and `check_wp_gate` at `bc927ac1`.

## P0 · Blocking

- **None (`P0: 0`).** All `AUDIT_V2113 P0-1` lateral-window and 3D Z-bent perforation false-PASS vectors are closed.

## P1 · Blocking

### `P1-1` · `V2-113 R2` cavity-topology gate falsely fails valid angulated Ti-base & hollow crowns (`0.0001°` analytic / `0.50°` real `build_crown_on_tibase` / `0.5 mm` scalloped CEJ)
- **Locations:** `ivn/crown_axis.py:692-697, 1274-1330, 1506-1560, 1608-1620` (`_cervical_entry_cap_mask`, `_classify_inner_cavity_walls`).
- **Repro A (Real `build_crown_on_tibase` Ti-base crowns from `test_v2_88::test_45b` & `test_46`, 8,884f & 27,860f):**
  - Build `res_tb = build_crown_on_tibase(*make_cylinder(5.0, 0.0, 10.0, 48), *make_cylinder(1.8, 0.0, 4.5, 32), axis_lps=(0,0,1), axis_origin_lps=(0,0,0), params=...)` at `spacing_mm=0.7` (`4,444v / 8,884f`) and `spacing_mm=0.4` (`13,932v / 27,860f`).
  - Evaluate `evaluate_screw_channel_emergence(res_tb, implant_platform_lps=(0,0,0), implant_axis_lps=(0,0,1), crown_occlusal_axis_lps=(sin(deg), 0, cos(deg)), channel_radius_mm=1.0, max_angulation_deg=20.0, min_wall_thickness_mm=1.0)` at `deg = 0.00°, 0.50°, 1.00°, 5.00°` (both identity and `SE(3) 1000 mm` seeds `0, 2`).
  - **Actual:**
    - `deg = 0.00°`: `PASS` (`clr=3.7704, wall=1.5369` at `0.7 mm`; `clr=4.3782, wall=2.1931` at `0.4 mm`, `2.31s`).
    - **`deg = 0.50°, 1.00°, 5.00°` (ID & `SE(3) 1000 mm` seeds `0, 2`):** **`status="FAIL"`, `prosthetic_contact_and_channel_qc` summary `"FAIL"`, `outer_radial_clearance_mm=0.0000`, `min_wall_thickness_mm=-1.0000`, `lateral_wall_perforation=True`**!
- **Repro B (Analytic `make_hollow_box(4.0, 2.5, 0.0, 6.0, 8.0)`, `make_hollow_cylinder(4.0, 2.5, 0.0, 6.0, 8.0)`, and `0.5 mm` scalloped CEJ margin):**
  - On `make_hollow_box`: at `occ_tilt = 0.0000°`, `n_cerv=8, n_inner=10, PASS (clr=4.0, wall=1.5)`. At **`occ_tilt = 0.0001°`** (`1.75e-6 rad`), `n_cerv=8` still holds yet **`n_inner` collapses from `10` to `0`**, producing `status="FAIL", clr=0.0000, wall=-1.0000, lateral_wall_perforation=True`! At `occ_tilt = 0.01°`, `n_cerv` also drops to `0`.
  - On `make_hollow_cylinder`: at **`occ_tilt = 0.001°`**, `status="FAIL", clr=0.0000, wall=-1.0000, lateral_wall_perforation=True`.
  - On `make_hollow_box` with a mild `0.5 mm` scalloped cervical margin (`z += 0.5` on `y > 0` bottom rim, `manifold=True, euler=2, self_intersections=0`): `status="FAIL", clr=0.0000, wall=-1.0000, lateral_wall_perforation=True`.
- **Root cause (two interacting defects introduced/amplified by `V2-113 R2`):**
  1. `_classify_inner_cavity_walls` (`L1506-1560`) slices at every `w_events` midpoint strictly inside `(w_min[fi], w_max[fi])` down to the lowest rim vertex `w_a` and aborts the entire 3D cavity component (`comp_ok = False; break` at `L1614-1617`) if any single slice returns `False`. On any non-zero tilt (`>= 0.0001°`), the lowest interval lies below the high side of the tilted cervical rim in open air below the crown, so the 2D section contour is open and the entire true intaglio socket (including its roof) is reclassified into `outer_wall_ids`, where the coronal ray hits the cavity roof (`clr=0.0, perf=True`).
  2. `_cervical_entry_cap_mask` (`L692-697`) requires `n_dot_occ <= -0.999` (`2.56°`) AND `np.all((face_v_occ - z_min) <= 1e-4, axis=1)`. Any `>= 0.01°` analytic tilt, `>= 0.50°` Ti-base tilt, or scalloped CEJ margin empties `cerv_cap_mask`, causing `nc_adj` (`L1314-1329`) to bridge the intaglio socket through the cervical rim directly into the exterior walls and `occ_cap_mask` (`comp_has_non_cerv = True` at `L1609`), dumping the entire intaglio socket into `outer_wall_ids`.
- **Fix:** (1) Detect the cervical base/margin ring using the local downward-facing rim plane (or `u_imp`-aligned / PCA-fitted cervical rim plane rather than brittle `face_v_occ - z_min <= 1e-4` along `u_occ`, supporting angulated `u_imp != u_occ` up to `max_angulation_deg` and mildly scalloped margins) without absorbing exterior overhangs above the margin; AND (2) only evaluate `w_events` midpoints strictly above the highest basal rim W-coordinate (`w_mid > w_cerv_rim_max + eps`) when testing 2D section enclosure of a basal-opening component, while keeping all mid-height lateral windows and 3D Z-bent slots strictly exterior (`FAIL`).

### `P1-2` · Genuine closed pointed occlusal cusp (and narrow rod) penetrating deeper than `penetration_tol_mm > 0` crashes `prosthetic_contact_and_channel_qc` with `ProstheticStepError`
- **Locations:** `ivn/crown_eval.py:1600-1611, 1760-1811` (`_measure_context_contact`) and `slicer/ImplantVN/ImplantVNLib/logic/prosthetic_step.py:830-833` (`_qc_verify_contact_context`).
- **Repro (Identity & `SE(3) 1000 mm` seeds `0, 2`):**
  - Closed crown `C = make_box((-5.0, -5.0, -8.0), (5.0, 5.0, 0.0))` (or `[-1, 1]^2 × [-1, 0]`).
  - Closed 16-sided pointed occlusal cusp cone (base radius `0.5 mm` at `z = +0.5`, apex tip at `(0.0, 0.0, -0.35)`, `v=18, f=32, closed=True, vol=0.2169 mm³`) — or closed narrow rod `make_box((-0.05, -0.05, -0.45), (0.05, 0.05, 0.5))` — penetrating `0.35–0.45 mm` into `C`.
  - Call `cmap = compute_prosthetic_contact_map(C, antagonist_mesh=cusp, occlusal_contact_band_mm=(0.0, 0.15), interproximal_contact_band_mm=(0.0, 0.15), penetration_tol_mm=0.20)` followed by `prosthetic_contact_and_channel_qc(cmap, None)`.
  - **Actual (ID & `SE(3) 1000 mm` seeds `0, 2`):**
    - `compute_prosthetic_contact_map` returns `ProstheticContactMap(status="FAIL", occlusal_status="FAIL", min_occlusal_clearance_mm=-0.35, occlusal_interior_min_clearance_mm=-0.35, occlusal_penetration_area_mm2=0.0, occlusal_solid_containment=False)`.
    - `prosthetic_contact_and_channel_qc(cmap, None)` **raises `ProstheticStepError: contact_map.occlusal: xuyên sâu nội mặt < -penetration_tol_mm nhưng pen_area == 0`**! (Note: the open-mesh counterpart `open_cusp_pyramid` / `open_narrow_rod` does NOT crash because `L1899-1909` synthesizes star-split area.)
- **Root cause:** On a narrow/pointed closed cusp penetrating deeper than `penetration_tol_mm`, every point on the crown surface `z = 0` inside the small intersection footprint lies closer than `0.20 mm` to the cone flank (`face_pen == 0.0`), while the antagonist cusp tip inside the crown reaches `-0.35 mm`. `crown_eval.py:1606-1611` already records `rev_min_by_face` and `_record_interior(-0.35)`, setting `cur_depth = 0.35` BEFORE the BnB block (`L1767`). Thus `L1791` (`if bnb_best > cur_depth + _ZERO_DIST_EPS:`) evaluates `0.35 > 0.35 + 1e-7` (`False`) and skips `_star_split_pen_area` (`L1808`), returning `pen_area = 0.0, solid_containment = False`, which violates `prosthetic_step.py:830-833`'s anti-forgery invariant.
- **Fix:** In `ivn/crown_eval.py:1791-1810` (or right after the closed-target BnB block), whenever `target_closed` and `interior_min_clr is not None and interior_min_clr < -penetration_tol_mm and not solid_containment and float(np.sum(face_pen)) <= 0.0`, populate `face_pen[fi]` via `_star_split_pen_area` using the deepest reverse witness `(rev_min_by_face / rev_pt_by_face)` (matching `L1808` and the open-target path `L1899-1909`), preserving `test_09`'s anti-forgery contract on `prosthetic_step.py:830-833`.

## P2 · Non-Blocking

### `P2-1` · Realistic `5–15 µm` chamfer/fillet strip along stepped-collar V-bevel apex bypasses 1-ring axial crease veto (`ivn/bite.py:4174-4245`)
- **Repro (ID & `SE(3) 1000 mm` seeds `0, 2`):** Clean watertight genus-0 stepped-collar V-bevel scanbody (`r_post=3.0, r_collar=2.2, h_collar=3.0, h_post=9.0, asym=0.75, kink=30°/45°/60°`, `manifold=True, euler=2, self_intersections=0`) with a `5–15 µm` (`0.005–0.015 mm`) chamfer strip replacing the zero-radius V-apex edge.
- **Actual:** `fw=0.01, kink=45°` returns **`status="PASS", flat_facet_area_mm2=23.707178, flat_facet_planarity_rms_mm=0.000605`** identically across ID & `SE(3) 1000 mm` (`fw=0.005, kink=60°`: `PASS, area=24.2584, rms=0.000000`).
- **Root cause:** `_is_vetoed_by_sharp_axial_lat_flank` (`L4181-4245`) inspects only 1-ring direct edge neighbors (`bnd_sharp`). A `10 µm` chamfer strip has area `~0.11–0.17 mm² < sustained_area_floor (0.25 mm²)` (`L4222`), so it neither triggers a veto itself nor lets the check see the `~6 mm²` opposing V-flank across the chamfer.
- **Fix:** Walk across narrow `is_crease_lat_face` transition strips (`area < sustained_area_floor`, up to 2–3 hops along shared axial edges) when collecting adjacent axial planar flanks for crease vetoing, while verifying commercial `Dess Scanbody.ctm` & `Dess Scanbody-remeshed.ctm` remain `PASS`.

### `P2-2` · `_validate_channel_mesh` validates only aggregate signed volume, admitting multi-component meshes with unenclosed inverted components (`ivn/crown_axis.py:445-455`)
- **Repro:** Two-component closed oriented mesh combining valid crown `[-5, 5]^2 × [0, 10]` (`vol = +1000`) + external inverted box `[10, 12] × [-1, 1] × [0, 2]` (`vol = -4`, total `vol = +996 > 0`), or internal `z=0`-touching inverted void `[0.8, 3.0] × [-1.5, 1.5] × [0, 8]` (absorbed into `inner_wall_ids` via `ew <= w_base + basal_tol` at `L1314, 1321`).
- **Actual:** Silently accepted with `status="PASS", outer_radial_clearance_mm=5.0`. (Contrast `ivn/crown_eval.py:692-734`, which enforces per-component positive outward volume and rejects unenclosed negative-volume components.)
- **Fix:** Mirror `ivn/crown_eval.py:692-734` per-component signed-volume validation in `_validate_channel_mesh` (reject unenclosed negative-volume components, and keep sealed internal components out of `inner_wall_ids`).

### `P2-3` · `>= 4`-char separator padding and `0x` hex-prefix DICOM tags bypass `_DICOM_HEX_TAG_RE` (`ivn/phi_f06_guard.py:262-264`)
- **Repro:** `"(0010,   0010)"`, `"0010,   0020"`, `"(0040,   1001)"` (4 separator chars `",   "` exceeding `{0,3}`), and `"(0x0010, 0x0010)"` pass `validate_clean_identifier()`, `ridge_and_anterior_loop_diagnostics(site_id=...)`, and `verify_nav_fiducial_lever_arm_tre(..., implant_id=...)` with `phi_free=True`.
- **Fix:** Relax `[\s,._:-]{0,3}` to `[\s,._:-]{0,8}` (or `\s*[,._:-]?\s*(?:0[xX])?`) while preserving 64-hex SHA256 boundary lookarounds.

## P3 · Minor

### `P3-1` · Uncaught `OverflowError` on `10**400` in `ivn/sinus.py:292` + asymmetric `rbh_status` retention under volume-detected `trunc_sinus=True`
- **Locations:** `ivn/sinus.py:287-297` (`_validate_finite_float`), `ivn/sinus.py:2740-2743` vs `2820-2823` (`sinus_readiness_metrics`).
- **Observation:** (1) `out = float(value)` at `L292` does not catch `OverflowError`, so `rbh_mm=10**400` / `rbh_lower_bound_mm=10**400` raises raw `OverflowError` instead of `SinusError`. (2) When volume-level FOV truncation (`trunc_sinus=True`) is detected on the sinus mask (without `rbh_result.provenance["truncated_sinus"]`), `dome_result`-only downgrades `rbh_status="UNKNOWN", rbh_lower_bound_mm=None` (`L2821-2823`), whereas `rbh_result` (alone or paired with `dome_result`) retains `rbh_status="CERTIFIED", rbh_lower_bound_mm=5.0` (note: `l6_quant_ready=False, blocker_code="SINUS_FOV_TRUNCATED"` still blocks readiness fail-closed).

## Verified Closures & Gate Results

- **All 6 Original `AUDIT_V2113.md` Findings Verified CLOSED:**
  - `AUDIT_V2113 P0-1` (`ivn/crown_axis.py`): Repro A (`v=92, f=180 -> FAIL, clr=0.800000, wall=-0.200000, perf=True`, `SE(3) d_clr=6.33e-15`), Repro B (`v=98, f=192 -> FAIL, clr=0.800000, wall=-0.200000, perf=True`, `SE(3) d_clr=4.66e-15`), bent slot under roof, tiny-port basal Z-bent (`[0.02, 0.07]` & `[0.0, 0.08]`), open-shell Repro B, unwelded Repro B, bowtie, closed inverted, `bool`/`NaN`/`Inf`/`10**400` fuzz -> all CLOSED; `50/50` random `SE(3) 1000 mm` poses pass on upright `make_hollow_box` & `make_hollow_cylinder`; 27,860f upright Ti-base passes in `2.31s < 3.0s`.
  - `AUDIT_V2113 P1-1` (`ivn/crown_eval.py`): open buried antagonist (`top_removed`, `bot_removed`, `single_quad`, `flipped`, `tiny_tri`) -> `FAIL` at `tol=0.0/0.2` (`-0.400000 mm, solid_containment=True`), `UNKNOWN` at unbounded `tol=0.5/0.6`; open V-trough & U-channel -> `FAIL`/`UNKNOWN`; `bool`/`NaN`/`Inf`/`10**400` fuzz clean.
  - `AUDIT_V2113 P1-2` (`ivn/phi_f06_guard.py` + all 7 gates): `"(0010, 0010)"`, `"(0040, 1001)"`, `"(0038, 0010)"`, `"0010, 0020"`, `"0040, 1001"`, `"0010  0010"`, `"(0010 , 0020)"`, fullwidth/en-dash/NBSP/homoglyph/combining-mark/F06 attacks, `Evil*` subclasses, and depth/node DoS all blocked with `0` echo; 64-hex SHA256 (tag at start/mid/end) preserved.
  - `AUDIT_V2113 P2-1` (`ivn/bite.py`): sharp stepped-collar V-bevel sweep `asym=0.0..0.97, kink=15°..165°` -> `0` leaks across ID & `SE(3) 1000 mm`; `_compute_occlusal_sanity` closed/open/inverted checks SE(3)-invariant (`<= 4.37e-14`) and fail-closed on inverted closed meshes; scanbody `bool`/`NaN`/`Inf`/`10**400` fuzz clean.
  - `AUDIT_V2113 P2-2` (`ivn/sinus.py`): Option A symmetric `CERTIFIED` vs `UNKNOWN` & display-mismatch `SinusError` enforcement verified across all 14 contradiction/forged-metadata pairs, `EvilStr`, empty/missing masks, and partial-ROI air channel connected to FOV boundary (`ready=False, blocker=SINUS_FOV_TRUNCATED`).
  - `AUDIT_V2113 P3-1` (`reslice_measure_step.py:404`): NFC & NFD `"Hàm dưới: răng 46"`, `"Hàm trên: vùng 16"`, `"Ghi chú: ca 36"`, `"Răng 46: vị trí cắm ghép"` pass with `phi_free=True`; drive letters (`C:`, `D:data`, `dir=C:`) blocked with `0` echo.
  - `ivn/pano.py` (`XA P1-1`): exact cubic trilinear ray crossing `3.480392157 mm` (`err=8.92e-13`, `INSUFFICIENT_BONE`) at `step=0.5/0.25/0.125`.
- **Tests & Static Gates (in-sandbox `python3 3.14.6`):**
  - `tests/test_v2_113_astra_w14b2_p0_crown_contact_scanbody_ridge_fixes.py` + `tests/test_v2_80_wave11_cad_geometry_p2_hardening.py`: **`86 passed, 1 skipped, 0 failed in 217.54s`**.
  - `python3 scripts/check_portability.py ivn slicer scripts`: **`OK: 0 portability violations found.`**
  - `python3 scripts/check_windows_readiness.py ivn slicer scripts`: **`Windows readiness: 268 files, 0 findings (advisory)`**.
  - Python 3.9 AST (`ast.parse(..., feature_version=(3, 9))`) on all 16 touched files: **`AST_39_OK 16`**.
