VERDICT: FAIL
P0 / P1 / P2 / P3 = 1 / 2 / 2 / 1

# AUDIT-V2113 — Independent Opposite-Model Adversarial Audit (`Neon Extra` on `V2-113`)

- **Audited Commit SHA:** `602a6a6` (`team/V2-113`)
- **Main Base SHA:** `34ed388` (also clean `git merge-tree --write-tree` against live `main @ 0cb110f`)
- **P0 Lock & Unlock Decision:** **KEEP `ivn/crown_axis.py` P0 LOCK ACTIVE** (`P0-1` open); **HOLD `V2-119` unlock on `ivn/phi_f06_guard.py`** until `P1-2` closes.
- **Measurement Key:** **A** = `.venv` Python `3.14.6`, **B** = headless `PythonSlicer 3.9.10` (both verified `ivn.__file__` and `ImplantVNLib` strictly under `AUDIT-V2113`, all runs via `resource_guard.py --kind python --wait`). **A=B** indicates identical outcomes on both runtimes.

## P0 · Blocking (`ivn/crown_axis.py` — P0 Lock Remains Active)

### `P0-1` · Screw channel perforates exterior lateral window & 3D Z-bent lateral recess yet Crown QC & summary BOTH return `PASS`
- **Locations:** `ivn/crown_axis.py:767-915, 1423-1484` (`_is_enclosed_in_2d_section_contours`, `_classify_inner_cavity_walls`).
- **Repro A (Straight horizontal mid-height lateral window opposite tall wall `x=0.8`):**
  - Closed genus-0 manifold solid (`v=92, f=180, vol=944.5 mm³, manifold=True, euler=2, self_intersections=0`): block `[-5,5]²×[0,10]` with pocket `[0.8,3.0]×[-1.5,1.5]×[0.5,8.0]` opening straight out the `+X` face through a `3.0×1.0 mm` lateral window `[3.0,5.0]×[-1.5,1.5]×[3.5,4.5]`, where the `x=0.8` pocket wall is a single unsubdivided quad spanning `z∈[0.5,8.0]` (2 triangles, no T-junctions).
  - Run `evaluate_screw_channel_emergence` at origin `(0,0,0)`, both axes `+Z`, `channel_radius_mm=1.0`, `max_angulation_deg=20.0`, `min_wall_thickness_mm=0.5`. The `r=1.0` channel perforates `x=0.8` by `0.2 mm` straight into the open lateral window (expected `outer_radial_clearance_mm=0.8`, `min_wall_thickness_mm=-0.2`, `lateral_wall_perforation=True`, `FAIL`).
  - **Actual (A=B, identity & `SE(3) 1000 mm` pose `P0`):** `status="PASS"`, `prosthetic_contact_and_channel_qc` summary `"PASS"`, `lateral_wall_perforation=False`, `outer_radial_clearance_mm=1.700000`, `min_wall_thickness_mm=+0.700000`.
  - **Root cause:** `_classify_inner_cavity_walls` only tests 2D horizontal section enclosure at 3 discrete barycentric heights per triangle (`centroid`, `0.8/0.1/0.1`, `0.1/0.1/0.8`). For the two triangles of `x=0.8` (`z∈[0.5,8.0]`), all 6 sampled heights (`1.25, 2.00, 3.00, 5.50, 6.50, 7.25`) straddle `z∈[3.5,4.5]`, misclassifying the exposed exterior wall `x=0.8` as an internal cavity.
- **Repro B (3D Z-bent L-shaped lateral exterior slot, closed bottom `z=0`):**
  - Closed genus-0 manifold solid (`v=98, f=192, vol=950.2 mm³, manifold=True, euler=2, self_intersections=0`): block `[-5,5]²×[0,10]` with a 100% solid bottom (`z=0`, NO cervical socket), a buccal/lingual side port `[2.0,5.0]×[-1.5,1.5]×[1.0,2.5]` entering from `+X`, turning upward into `[0.8,3.0]×[-1.5,1.5]×[2.5,8.0]` (`0.2 mm` channel perforation at `x=0.8`).
  - **Actual (A=B, identity & `SE(3) 1000 mm` `P0`):** `status="PASS"`, summary `"PASS"`, `lateral_wall_perforation=False`, `outer_radial_clearance_mm=2.000000`, `min_wall_thickness_mm=+1.000000`.
  - **Root cause:** Purely horizontal 2D section-contour nesting cannot distinguish a bottom-opening cervical Ti-base socket from a 3D Z-bent lateral recess whose upper slices (`z∈[2.5,8.0]`) form closed 2D rings even under arbitrarily fine remeshing.
- **Fix:** (1) Include critical mesh W-event midpoints strictly inside `(w_min[fi], w_max[fi])` for tall candidate faces so no window can be straddled, AND (2) perform 3D face-component / cavity-connectivity propagation: any candidate inner wall connected via non-cervical face adjacency (`w > w_base + eps`) to an unenclosed lateral exterior face — or not opening through the cervical base `w ≈ w_base` — must remain an outer wall (while keeping true bottom-opening cervical Ti-base sockets internal and `<3.0s` on 27,860-face Ti-base).

## P1 · Blocking

### `P1-1` · Open antagonist shell completely buried inside closed crown passes collision detection (`ivn/crown_eval.py:1548-1595`)
- **Repro:** Closed crown `C=[-1,1]²×[-1,0]`, open 5-sided antagonist box `B_open=[-0.95,0.95]²×[-0.6,-0.05]` with only its 2 top triangles removed (`f[:-2]`), sitting 100% strictly inside solid crown `C` (`0.05 mm` below top, `0.05 mm` inside all 4 sides, `0.40 mm` above bottom). Call `compute_prosthetic_contact_map(C, antagonist_mesh=B_open, occlusal_contact_band_mm=(0.0, 0.15), interproximal_contact_band_mm=(0.0, 0.15), penetration_tol_mm=0.0)`.
- **Actual (A=B, identity, `P0`, `P2`):** `min_occlusal_clearance_mm=+0.050000`, `occlusal_penetration_area_mm2=0.0`, `occlusal_solid_containment=False`, `status="PASS"`, and `prosthetic_contact_and_channel_qc` summary `"PASS"`.
- **Root cause:** `crown_accel.signed_distances_with_tri(t_cand_pts)` already proves `np.any(inside_rev) == True` (`rev_deepest = -0.40 mm`), but line 1548 gates containment behind `if target_closed and len(rep_pts) > 0:`. On open antagonist meshes (including real open IOS shells), positive pseudonormal distances from the outer crown shell hide complete interior containment.
- **Fix:** Whenever `crown_closed` and `np.any(inside_rev)` with `sd_rev < -_ZERO_DIST_EPS` for an open target (`not target_closed`), record interior penetration (`solid_containment=True` / `_record_interior(rev_deepest)` -> `FAIL` at `tol=0` or proven depth `< -tol`; `UNKNOWN` when `tol > 0` and unenclosed depth is unbounded).

### `P1-2` · Standard spaced DICOM PS3.15 tag notation bypasses `ivn/phi_f06_guard.py` and leaks with `phi_free=True`
- **Locations:** `ivn/phi_f06_guard.py:262-264` (`_DICOM_HEX_TAG_RE`), affecting `ivn/nav_export.py`, `slicer/ImplantVN/ImplantVNLib/logic/reslice_measure_step.py`, `ivn/multi_implant.py`, `ivn/guide_hug.py`.
- **Repro (A=B):**
  - `"(0010, 0010)"`, `"(0040, 1001)"` (RequestedProcedureID), `"(0038, 0010)"` (AdmissionID), `"0010, 0020"`, `"0040, 1001"` ALL pass `validate_clean_identifier()` and leak with `phi_free=True` into `nav_export.verify_nav_fiducial_lever_arm_tre` and `reslice_measure_step.ridge_and_anterior_loop_diagnostics`.
  - `"0010  0010"` (double space) passes `validate_clean_identifier()` and leaks into `multi_implant.ImplantParallelismInput` and `guide_hug.evaluate_guide_seating_tripod_stability`.
- **Root cause:** `_DICOM_HEX_TAG_RE` uses `[\s,._:-]?` (at most 1 separator char), missing standard 2-char `", "` and multi-space separators.
- **Fix:** Change `[\s,._:-]?` to `[\s,._:-]{0,3}` in `_DICOM_HEX_TAG_RE` (preserving 64-hex boundary lookarounds) and add regression coverage across all 6 delegated modules.

## P2 · Non-Blocking

### `P2-1` · Steep re-entrant V-bevel flank with `h_signed <= 0` excluded from `is_recessed_lat_face` (`ivn/bite.py:4126, 4224-4325`)
- **Observation (A=B):** Astra's `kink <= 90°` stepped-collar V-bevel sweep (`asym <= 0.95`) is 100% closed (`0` leaks), and both commercial `Dess Scanbody.ctm` and `Dess Scanbody-remeshed.ctm` pass identically at identity and `SE(3) 1000 mm`. However, at steeper kinks (`kink >= 105°`, e.g. `asym=0.75, kink=105°/120°`, `h_small = -0.0489..-0.4400 < 0`), the smaller V-flank's plane passes behind the post axis (`h_signed <= 0.0`), so `is_recessed_lat_face` (`bite.py:4126`) drops it before `adj_subs` crease checking and the larger flank passes (`area=27.55..28.92, rms<1e-15, PASS`, ID & `P0`; note our `kink >= 105°` chamfered repro had `si=15` at the non-star-shaped collar fillet).
- **Fix:** Include adjacent non-cap lateral faces with `h_signed <= 0` when detecting sharp axial neighbor creases against recessed-lateral candidate flats.

### `P2-2` · Asymmetric contradictory RBH check in `ivn/sinus.py:2828-2843`
- **Observation (A=B):** Passing `rbh_result=UNKNOWN` + `dome_result=CERTIFIED` raises `SinusError`, whereas passing `rbh_result=CERTIFIED (display=6.0, lb=5.0)` + `dome_result=UNKNOWN (display=12.0, lb=None)` silently returns `rbh_status="CERTIFIED", l6_quant_ready=True, lb=5.0` despite the `6.0 mm` display disagreement and `UNKNOWN` dome status.
- **Fix:** Reject contradictory `rbh_result=CERTIFIED` + `dome_result=UNKNOWN` (or mismatched `rbh_display_mm`) symmetrically with `SinusError`.

## P3 · Minor

### `P3-1` · Legacy ASCII lookbehind in `reslice_measure_step.py:404` false-rejects clean Vietnamese `"Hàm dưới: răng 46"`
- **Observation (A=B):** `phi_f06_guard.validate_clean_identifier("Hàm dưới: răng 46")` passes cleanly (`(?<!\w)[A-Za-z]:`), while `reslice_measure_step.ridge_and_anterior_loop_diagnostics(site_id="Hàm dưới: răng 46")` still rejects it (`path_or_uri`) due to legacy `_DIAG_PHI_PATH_RE` (`(?<![A-Za-z0-9_])[A-Za-z]:` matching `i:` after `ớ`).

## Verified Closures, Gates & Real-Bundle Checks
- **Scoped pytest (A, `.venv 3.14.6`):** `test_v2_{113,102,88,94,95}*.py` -> **`336 passed, 0 failed in 25.52s`** (incl. `test_v2_88::test_47`).
- **Verified CLOSED (A=B):**
  - `ivn/crown_axis.py`: 2D horizontal bent slot (`0.4 mm` & `0.05 mm`, 5 poses), U-bent slot, oblique sheared slot, unwelded STL-soup bent slot -> `FAIL`; 27,860f Ti-base `2.84s` (A) / 7,968f `1.29s` (B) -> `PASS`; true cervical socket control -> `PASS`.
  - `ivn/pano.py` (`P1-1`): exact `3.480392157` (`INSUFFICIENT_BONE`) at `step=0.25` & `0.125`; `0.000e+00` missed air dip across 100 random oblique rays.
  - `ivn/sinus.py` (`P1-2`): `rbh_lower_bound_certified=False` / non-bool / `lb > display` rejected cleanly.
  - `ivn/bite.py` (`P1-3`): commercial `Dess Scanbody.ctm` (`3862v/7724f`: `r=2.9948, area=12.29321123, rms=0.001164, PASS`, `SE(3) d_area <= 5.86e-14`) & `Dess Scanbody-remeshed.ctm` (`35189v/70131f`: `r=2.9825, area=9.96563557, rms=0.006661, PASS`, `SE(3) d_area <= 1.60e-14`).
  - `ivn/crown_eval.py` + `prosthetic_step.py` (`P1-8, P1-9 closed, P2-4..P2-6`): open transverse bar (`tol=0 -> FAIL 0.104 mm²`, `tol=0.5 -> UNKNOWN`), closed containment (`tol=0 & 0.2 -> FAIL`), immutable vertex arrays (`+0.141421` readonly), exact pose-invariant `0.104 mm²` across 4 poses, exact `0.05 mm` positive gap (`1.620907 mm²` `PASS`), `ReviewGraph` immutable.
  - `ivn/phi_f06_guard.py` + 6 modules: `RequestedProcedureID-Q7`, `AdmissionID-Q7`, `00100010`, `(0040,1001)`, `HUvalue850`, `GVscore400`, `XBN=123` blocked with `0` echo; `stub_n1`, `QUAD_1`, `ID_1`, `CAD_2`, `SITE_ID_4` pass.
  - Real bundles (`get_real_bundle`, A=B): `real_lower` (`291,880v / 582,090f`, `z_span=59.694410`) & `real_upper` (`174,239v / 347,801f`, `z_span=19.628735`) run identically (`diag=UNKNOWN, phi_free=True`).
- **Static & Scope Gates:** `16` changed files; `0` edits in `tests/contracts/`; `guide_window_step.py:1-557` (`CS-2`) untouched (only `L742-749`); `0` legacy ortho branding; `AST_39_OK 15`; `check_portability.py` `0 violations`; `check_windows_readiness.py ivn slicer scripts` `268 files, 0 findings`; `check_wp_gate.py --wp V2-113 --base 34ed388` `OK`.
