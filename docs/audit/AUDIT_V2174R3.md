VERDICT: FAIL
Audited Commit SHA: 08859ba6
Main Base SHA: 928757dd
Finding Counts: P0: 0 | P1: 1 | P2: 2 | P3: 1

# AUDIT-V2174R3 · R4 delta

**Withhold sign-off.** All four exact R2 reproductions closed. Additional controls exposed four failures on both runtimes. Scope was `ac2410c3..08859ba6`. R2 names `433232bf`, which has identical contents to `ac2410c3` in the four production files. Baseline comparisons loaded the prior geometry and catalog modules in memory.

## Open findings

**P1-1 · Grouped identifiers bypass the catalog gate.** In the valid commercial fixture, set `source_note` to synthetic `ID 98-12-78-34-56 mm` or `Card 1111 2222 3333 4444 rpm`. Both changed from `INVALID_DATA` to `READY_FOR_L6`, with `phi_detected=False` and `clinic_unlock_allowed=True`. Removing the unit restores rejection. At `ivn/catalog.py:983–987,1290–1332,1436–1442` the matcher hides the final 56 after a hyphen or the entire ascending card sequence before the compact digit check. Protect complete identifier runs and explicit ID/card contexts before masking dimensions.

**P2-1 · Collision and presentation still flip at y²+z² = 0.25.** Use the V2-174 nine poses, 101³ grid, 0.25 mm spacing and step, Ø4 L10, zero budget, local buccolingual +y. Set only mask [50,50,50], axis a = (√0.75,0,0.5), w = (−0.5,0,√0.75), entry = (12.5,12.5,12.5) − 5a − 2.05w. Both planner and JSON replay give 0 mm throughout. With only `collision_canal == False` and maximizing clearance, both reject poses **6/7** on 3.14 and **3/6/7** on 3.9 and present all others. Baseline presented all nine. At `ivn/geom/geometry.py:1606–1643,2169–2208`, even a weight near 10⁻³¹ adds the refined hit test. Zero skips it. Use a consistent intersection test independent of blend weight.

**P2-2 · Direct covariant clearance flips between FOV error and finite clearance.** Same grid, step and poses, entry (10,1.998,5), exact axis (√(1−10⁻¹²),0,10⁻⁶), mask [20,20,40]. Minimum y is −0.002 mm. Direct and cached geometry raise only at poses **0/5** on 3.14 and **0/5/8** on 3.9. Other poses give **0.392 mm, false**. Baseline direct returned 0.411 mm throughout. The helper switches at `geometry.py:990`, FOV checks use coarse samples at 1552–1557 and 2154–2159, and refinement clips at 1196. Check analytic cylinder extents before clipping. This reproduction concerns the geometry APIs. Planner and adapter have separate containment checks.

**P3-1 · Declared micrometre limit rejected.** `Sizes 600, 800, 999 um` passes. Replacing 999 with 1000 flags PHI and blocks unlock despite the inclusive 1000 limit. Both were blocked before R4. Align the three-digit cap at `ivn/catalog.py:1307–1314` with the unit bounds at 966–979.

## Independent controls on both runtimes

- **R2 P2-1** · Ø4 L10, canal line x=11.75, z=17.5. Ø2 drill gave 0.247 mm, false. Default Ø4 gave 0, true. Missing or stale Ø2 provenance raised with and without body mask. Matching diameters succeeded. An empty supplied drill result returned null drill and combined metrics. Planner and adapter pass the diameter. The three Slicer callers supply no external drill measurements.
- **R2 P2-2** · Truncated 41³ sinus at 0.5 mm with [0,0,0], Ø8 H2 collar. Adding [11,20,26] or [20,20,20] gave (0,true). No added voxel gave (null,null). Planner and JSON replay agreed in 9/9 poses per case.
- **R2 P2-3** · Original [20,52,40] witness gave 0.390 mm and zero presented at 0.392 in both callers for 9/9 poses at each y²+z² in {0, 10⁻¹², 10⁻⁶ ± 10⁻¹⁰, 10⁻⁶, 0.05, 0.15, 0.19, 0.25}.
- **R2 P3-1** · Both original mm lists passed without PHI. Eight controls covering card, phone, leading zero, decimal ID, missing unit, over-limit, duplicate and 13-item runs were rejected.

## Verification

- `team/AUDIT-V2174` HEAD `08859ba610f1c9816275d8ad13622522eba69998`, main `928757dd01144f9950eb90e3f8da7af38fe58816`. Empty `main...HEAD` contract diff. Clean merge-tree `4410ffec5aa1045147c9ecfc64d0e33f50a09c61`. Both interpreters checked the V2-164 diff, exactly five additions of `drill_mask_envelope_diameter_mm=4.0,`, zero deletions or assertion changes.
- Guarded V2-174, V2-164, DE03 and R46/R16 pytest **59 passed in 56.61s**. Portability 0 violations, Windows readiness 286 files / 0 findings, V2-174-P0-W16-PLANNER-SLICER gate against main OK, diff check clean, Python 3.9 AST 6/6 delta and 13/13 branch.
- UTF-8 shared Python 3.14.6 and headless PythonSlicer 3.9.10 resolved this worktree’s `ivn` and `ImplantVNLib`. Guarded local `real_lower` / `real_upper` checks gave FDI 47/25, zero affine round-trip error, pair overlap and out-of-volume drill nulls 9/9. Synthetic placements in lower canal and upper teeth proxy crops at poses 0 and 8 gave Ø8 collar hits and Ø4 clearances 0.683/1.224 mm in both callers at step 0.1 mm. Module controls only. GUI, Windows workstation and clinical validation remain open.
