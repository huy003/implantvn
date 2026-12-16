# Independent verification of the nine merged fixes

Audited Main SHA: 83bbea4

**Verdict — FAIL.** Four reproducible paths present a candidate despite an analytic canal intersection. The merged tests also disagree on whether their wider-apex fixture can be constructed. The two adapter failures are unresolved callers of the changed safety interface. They are included because the original GEO2 report explicitly required parity there.

**P0: 4 | P1: 9 | P2: 18 | P3: 7** — 38 distinct findings. IDs below count one failed invariant per independently actionable boundary, once across repeated inputs and runtimes. P0 means a demonstrated missed intersection presented by the decision engine. P1 covers other safety, data-governance or build blockers. P2 covers narrower numerical, validation and integration failures. P3 covers low-impact edge cases or failures with a remaining guard. Levels are engineering triage for this prototype.

## Verification boundary

- Clean initial worktree `team/XA-VERIFY-FIXES`. HEAD and local main both resolved to `83bbea4e43b08dca84798e7d4573264c29dc143a` at intake. Source review and first-parent diffs cover `516efee 5ddaa39 8d2f6fb 34ed388 83bbea4 6dcec70 958de3c f21b651 33b8dde`.
- Compared the six original reports in sibling worktrees `../XA-CORE-GEO{1..5}/docs/audit/XA_CORE_GEO{1..5}_ASTRA.md` and `../XA-W14B1/docs/audit/XA_W14B1_ASTRA.md` with the fixes and follow-up audits. The table covers the requested modules, planning helpers and Slicer changes in those merges. Other findings on unrelated files and W14B1 #100 are outside this count. No claim of whole-repository closure.
- `VERIFIED_CLOSED` means the mapped defect and targeted variants passed. `RESIDUAL_ISSUE` includes newly discovered variants even when the exact original example now passes. Numbers in the last column reference findings below. Slicer file names are relative to `slicer/ImplantVN/ImplantVNLib/logic/`.

## Module verdicts

| Source | Verdict | Original checks and remaining evidence |
|---|---|---|
| ivn/canal.py | RESIDUAL_ISSUE | GEO1 #1–3. Elliptical and coarse-arc coverage, original detached decoy, extreme axes and overlong segment rejection pass. 05, 32 |
| ivn/planner.py | RESIDUAL_ISSUE | GEO2 P0-02/03, P1-04. Explicit apex envelope and extended drill hit in planner. Review-only apex, collar, type and FOV problems remain. 01, 04, 06, 07, 15 |
| ivn/safety_link.py | RESIDUAL_ISSUE | GEO2 P1-05 reversed rules blocked. Combined minimum works with all four consistent sources. 01–03, 14 |
| ivn/decision/adapter.py | RESIDUAL_ISSUE | Read-only caller check. GEO2 P0-02/03 remain reachable. 02, 03 |
| ivn/plan_refine.py | RESIDUAL_ISSUE | GEO2 P1-06/07/08 stale optional keys and forged optimizer output rejected. GEO4 P1-9 exact None flag case blocked. 16, 33 |
| ivn/vns_refine.py | RESIDUAL_ISSUE | GEO2 P1-06/08/09 preview, seed and kind controls pass. 17 |
| ivn/plan_default.py | RESIDUAL_ISSUE | GEO2 P1-08 forbidden kind excluded. GEO4 P2-4 remains. 07, 18 |
| ivn/reg.py | RESIDUAL_ISSUE | GEO2 P0-01, P1-01 RAS, shear, spacing mismatch, duplicate fit/eval and overlap blocked. 19 |
| ivn/reg_auto.py | RESIDUAL_ISSUE | GEO2 P1-02 unit and 1.002 accepted, 1.02, 0.98 and anisotropic stretch rejected. 34 |
| ivn/reg_stability.py | VERIFIED_CLOSED | GEO2 P1-03 micro-scale, reflection, shear and invalid homogeneous row rejected before ICP. |
| ivn/reg_metrics.py | VERIFIED_CLOSED | GEO2 P1-03 invalid poses rejected. Proper rigid control residual 0 mm. |
| ivn/tooth_isolate.py | RESIDUAL_ISSUE | GEO3 #02,15,20. Near-tie selects 185/185 voxels, XOR 0. Sheared partition 312. Mixed bools rejected. 26 |
| ivn/seg_post.py | RESIDUAL_ISSUE | GEO3 #15,19. Sheared dilation 9. Empty mapping rejected. 25, 35 |
| ivn/catalog.py | RESIDUAL_ISSUE | GEO5 P0-3, P1-4/5/6, P2-3, P3-1. Explicit bad kit units/version, kit conflict, missing protocol, invalid component, extreme JSON and wider public apex blocked. 04, 08, 12, 13, 21 |
| ivn/catalog_select.py | RESIDUAL_ISSUE | GEO5 P1-7/8 and P2-4. All six near-tie permutations pass. Direct pin, blank ref and oversized integer rejected. 04, 20–22 |
| ivn/case_store.py | RESIDUAL_ISSUE | GEO3 #07,08,11,13. Original identifying tags, nested PN, trailing private tags, manifest substitution, non-Boolean revocation and filename probes pass. 09, 23, 24 |
| ivn/crown.py | RESIDUAL_ISSUE | GEO3 #14,16–18,22. Folded shell rejected, grazing distance 0, post overlap 4e−6 mm² at tolerance 0. Size and tied witness controls pass. 28, 29 |
| ivn/mesh_selfint.py | VERIFIED_CLOSED | GEO2 P1-10 crossing stays (1,0). Near-coplanar rational-oracle tests pass. |
| ivn/ios_close.py | RESIDUAL_ISSUE | GEO2 P1-11/13 overlapping new wall rejected and translated individual winding corrected. 37 |
| ivn/mesh_offset.py | RESIDUAL_ISSUE | GEO2 P1-12/13 six boundary faces and translated tetrahedra pass. 27, 36, 37 |
| ivn/bridge.py | RESIDUAL_ISSUE | W14B1 P1-01/02/03/09, P2-04/08/09. Ridge −0.5, neck area 4 and disconnected solids fail as required. 11, 30, 31, 38 |
| ivn/crown_tibase.py | RESIDUAL_ISSUE | W14B1 P1-04/09, P2-08/09. Local 1.45 mm cap below 1.47 fails. 11, 30, 31, 38 |
| ivn/graft_region.py | RESIDUAL_ISSUE | W14B1 P1-11 and P2-09 original forbidden IDs blocked. 11, 31 |
| ivn/sinus_lift.py | RESIDUAL_ISSUE | W14B1 P2-01/02/03. Inconsistent budget, conflicting grids and forged single-spike QC rejected. 10 |
| multi_implant_step.py | RESIDUAL_ISSUE | W14B1 P2-04 impossible bending values rejected. Identifier parity incomplete. 11, 31 |
| sinus_step.py | RESIDUAL_ISSUE | W14B1 P2-03 impossible spike rejected. Identifier parity incomplete. 11, 31 |

## Evidence

- Shared venv Python 3.14.6, NumPy 2.5.5, SciPy 1.18.1, pydicom 3.0.2. Nine hotfix test files via resource_guard.py yielded **1 failed, 255 passed, 16 warnings in 73.52s**. All warnings came from pydicom deprecating the test fixture’s write_like_original argument. No skip. This was a targeted run.
- All 34 changed Python paths from the nine merge diffs passed `ast.parse(source, feature_version=(3, 9))` under both Python 3.14.6 and PythonSlicer 3.9.10. The files comprise 23 core modules, two Slicer modules and nine tests. Both resolved `ivn.__file__` to `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/XA-VERIFY-FIXES/ivn/__init__.py`. The 3.9 process used the path list obtained with native git because the x86_64 launcher cannot run the ARM-only Git helper.
- Independent synthetic sweep with NumPy default_rng(83117), 12 SciPy random proper rotations and translations uniform over ±1000 mm per coordinate. At each pose the GEO2 near-coplanar crossing stayed (1,0), point RMS was 0 mm and a central perpendicular crossing of radii 1 and 2 with axis scaled by 1e200 measured −3 mm within 2.26e−12 mm. Dilation at 1.85 mm on a 9³ one-center grid with pitch (0.8,1,1.5) and pre-rotation affine entry A[0,1]=0.00004 had zero XOR against exhaustive transformed center distances. Core mask calculations here are 3-D. The bridge uses 2-D projected overlap. No universal equivalence of different distance transforms is inferred.
- Local headless PythonSlicer 3.9.10, NumPy 1.26.4, SciPy 1.13.1, pydicom 2.4.4. LANG and LC_ALL en_US.UTF-8, PYTHONUTF8=1. Read the two local demo bundles through IMPLANTVN_DEMO_BUNDLE_DIR. Three farthest-center hops on the largest 26-connected canal component followed by centerline_from_mask gave certified coverage with 0/41,448 missed for real_lower and 0/9,579 for real_upper. A synthetic pydicom 2.4.4 scan caught nested PersonName and reproduced finding 24.
- Under the same guarded PythonSlicer runtime, `reg_step.propose_auto_registration` returned `ESTIMATED`, `CBCT_LPS`, `draft_ai` and observable scale for both demos. Rotation determinants were 0.9999999999999999 for real_lower and 0.9999999999999996 for real_upper. In `scripts/bench_v2_22_tooth_isolate.py --real` both pose and stencil comparisons matched. Each Flying Edges mesh had one component, Euler characteristic 2 and zero detected self-intersections. Volumes were 465.442667 and 480.366141 mm³ respectively. Wrong-jaw and background controls were blocked.
- The administrative check `python -B scripts/check_wp_gate.py --wp XA-VERIFY-FIXES --base 83bbea4` failed at `scripts/check_wp_gate.py:144-145` because `outputs/agent_mailbox/to_claude/XA-VERIFY-FIXES_DONE.md` is absent. This audit permits only the report and forbids writes under `outputs/`. This gate result is excluded from product finding counts.
- Technical checks only. No workstation validation, Slicer GUI, patient data, clinical approval or threshold recommendation. All residual tables report the venv run unless stated. The merged regression fixtures are separate from the independent variants.
- Reference checks used the local transfer matrix B10/C01, BlueSkyResearch x/kb/K2_canal_dossier.md, x/tech/functions.sqlite entries 140b2eb30 and 140730e80, x/tools/output/BlueSkyPlan_Anatomy/report.json and the 01_Original_Archive-004.7z catalog inventory. Compared sampling with dentistry-implant-planner/dentistry/metrics.py:94-96 and proper SVD rotation with SlicerAutomatedDentalTools/AREG_IOSCBCT/AREG_IOSCBCT.py:614-618. Analytical geometry and repository contracts determine the verdicts.

## Recommended first fixes

Resolve the reviewed implant geometry, including the collar, before constructing any region of interest or solid. Use the same geometry in the planner and decision adapter and require the extended drill to be tested against an available canal mask. Preserve the public catalog rejection of wider apices and exercise the planner regression through the attribute input used by probe S. Replay S and L, then rerun all nine test files before reconsidering closure.

## Residual findings

All distances are in CBCT_LPS millimetres unless specified. M(x,z) is a line of mask voxels at fixed x and z from y=5 to 15 on the V2-125 grid. Platform (10,10,5), axis +Z, length 10, pitch 0.25. For S, every supplied canal clearance must be at least 0.25 (drill case 0.5) and every supplied canal collision flag must be false. These are synthetic test constraints. See the replay function below.

### P0

| ID and replay | Location | Deterministic input and expected result | Observed result |
|---|---|---|---|
| **01 · Planner measures the mask before resolving the reviewed apex** <br> `xa_verify S` | `ivn/planner.py:813-817,1812-1825,2151-2164`<br>`ivn/safety_link.py:325-328` | GEO2 P0-02 variant. Item Ø3, L10 omits apex, matching review says Ø6. Mask M(12.5,14.5). Radius at depth 9.5 is 2.925 > 2.5. Require collision and rejection or refuse inconsistent geometry. | Planner returns 0.390 mm, collision false and presents r__p0000__none. Supplying the same apex explicitly gives 0, true and rejection. |
| **02 · Decision adapter loses the reviewed apex** <br> `xa_verify S` | `ivn/decision/adapter.py:592-598,784-790`<br>`ivn/safety_link.py:322-328` | GEO2 P0-02, explicit Ø3→6 item and review, same M. Adapter must agree with planner on intersection and reject. | Adapter uses nominal Ø3 for the mask, returns 0.497 mm, false, combined 0.497 and presents qa. Planner rejects. |
| **03 · Decision adapter omits the extended drill against the mask** <br> `xa_verify S` | `ivn/decision/adapter.py:784-790`<br>`ivn/safety_link.py:395-398,426-437` | GEO2 P0-03. Ø4, tip at z=18, M(10,17.5), path at z=22. Axis crosses mask. Expect 0, true and rejection. | Adapter gives 1.75 mm drill and combined, false and presents qa. Planner gives 0, true and rejects. Body values 1.996 vs 1.890 use different sampling. |
| **04 · Validated collar disappears from the solid** <br> `xa_verify L` | `ivn/catalog.py:262-270`<br>`ivn/catalog_select.py:538-547`<br>`ivn/planner.py:1043-1070,1812-1825` | L6 Ø4 body, Ø8 platform, 2 mm collar. M(13,5.5) lies 3 mm off axis where radius is 4−2×0.5/2 = 3.5. Catch the intersection or reject unsupported shape. | READY_FOR_L6. Loaded spec gives radius 1.98 instead of 3.5. Both loaded and original attribute inputs yield clearance 0.394, false, in_catalog true and presentation. |

### P1

| ID and replay | Location | Deterministic input and expected result | Observed result |
|---|---|---|---|
| **05 · Excluded voxels still join a canal** <br> `xa_verify N` | `ivn/canal.py:1094-1117,1140-1146` | GEO1 #2 variant. The z=9 detour is outside the selected tube. Both masks leave identical retained voxels, including a 4 mm transverse jump. Both must reject the 5 mm gap. | Clipped input raises canal_gap. With the detour, component IDs computed before filtering trigger the single-component shortcut. All 17 stations count and require_continuous() returns 0.0. |
| **06 · RAS declaration bypasses planner validation** <br> `xa_verify P` | `ivn/planner.py:863-869`<br>`ivn/reg.py:365-373` | Use MappingProxyType around a frame=RAS mapping on the V2-125 volume. Reject explicit RAS consistently or reject the metadata type. | Planner only inspects dict and produces r__p0000__none. The registration validator checks Mapping. This is an input-type bypass, not evidence that the usual dict path fails. |
| **07 · Direct planner admits a pin** <br> `xa_verify L` | `ivn/planner.py:987-1019,1082-1094,2145`<br>`ivn/plan_default.py:241-255`<br>`ivn/catalog_select.py:187-189` | GEO5 P1-8 variant. Add component=pin to the row. Reject before producing an implant candidate. | Direct selector raises CatalogSelectError. Normalization strips component. Planner reports in_catalog true and plan_default selects FIX-IMP-4010. |
| **08 · Conflicting units survive L6** <br> `xa_verify K` | `ivn/catalog.py:1600-1624,2066-2073,2250-2299` | GEO5 P0-3 variant. Set units=cm only on implant or first drill step under mm parents. Reject the contradiction before unlock. | Both cases return READY_FOR_L6 and clinic_unlock_allowed=True. An external kit without units and catalog_version also passes. The latter may be intentional inheritance. No downstream 10× conversion was assumed. |
| **09 · Duplicate consent keys permit use** <br> `xa_verify D` | `ivn/case_store.py:1231-1248` | GEO3 #11 variant. Consent contains revoked true then false, allowing qa. Reject ambiguous JSON before authorization. | assert_purpose returns None normally. Last-key-wins drops the revocation. |
| **10 · A negligible grid replaces a declared lift** <br> `xa_verify B` | `ivn/sinus_lift.py:1921-1928,2002-2025` | W14B1 P2-02 variant. One 0.001 mm interior peak on a 3×3 grid of pitch 1 contradicts a 3 mm lift and 3±0.1 mm³ plan. Refuse certification or reconcile both inputs. | At the synthetic 50° limit a 3 mm spike fails at 76.737324°. Zero is rejected. The 0.001 mm replacement passes at 0.081028° and 0.001 mm³. |
| **11 · Procedure identifiers survive draft summaries** <br> `xa_verify I` | `ivn/bridge.py:555-563`<br>`ivn/crown_tibase.py:1331-1340`<br>`ivn/graft_region.py:1189-1203`<br>`multi_implant_step.py:569-578,1121`<br>`sinus_step.py:619-623,797` | W14B1 P1-09/11 variants. Block ScheduledProcedureStepID-Q7 and PerformedProcedureStepID-Q7 like RequestedProcedureID. Synthetic markers only. | Both tokens traverse all three evaluators. Each occurs four times in the combined bridge/Ti-base summary and twice in sinus, both marked phi_free=True. |
| **12 · Catalog text accepts numeric DICOM name markers** <br> `xa_verify K` | `ivn/catalog.py:662-672,733-737,776-786,864-876` | GEO5 P1-6 variant. Reject source_note=(0010,0010)=QA as the numeric equivalent of PatientName=QA. | Scanner returns 0 vs 1 findings. The tagged bundle unlocks L6. D.O.B=1990 and P plus U+20DD followed by atientName=QA also return 0. |
| **13 · Two merged contracts disagree on wider apices** <br> `xa_verify F` | `tests/test_v2_125_planner_p0_apex_drill_safety_astra_hotfix.py:201`<br>`ivn/catalog.py:87-94`<br>`tests/test_v2_139_catalog_l6_and_select_p0_astra_hotfix.py:265` | Ø3→6 regression must reach the geometry assertions with an allowed test input. Retain the public catalog rejection control. | CatalogError at construction. One failed test blocks a green build. S exercises planner geometry without weakening the catalog rule. |

### P2

| ID and replay | Location | Deterministic input and expected result | Observed result |
|---|---|---|---|
| **14 · Inconsistent drill inputs can inflate effective clearance** <br> `xa_verify S` | `ivn/safety_link.py:399-425,439-443` | Use the drill case with budget 1, raw mask 0, effective 10 and collision false. Reject contradictions or bound effective by −1. | Direct measure_safety reports raw 0, drill and overall effective +0.75 and collision false. Planner normally supplies consistent values. |
| **15 · Cylinder projection loses precision at tangency** <br> `xa_verify P` | `ivn/planner.py:1330-1351,1827-1834` | GEO2 P1-04 variant. Exact flush end disk has margin 0 at both rotations. Independent cross-product projection for the tilted axis gives 1e−9 − 2e−8 ≈ −1.9e−8 mm. | For xyz (0,31,53) inside is true. At (20,31,53) margin ≈ −2.98e−8 and false. Tilted helper returns +1e−9 and true. The second surface check can still reject it. |
| **16 · Malformed optional pair evidence is skipped** <br> `xa_verify P` | `ivn/plan_refine.py:438-464` | GEO4 P1-9 variant. Hold pair distance at NaN. Vary overlap and count together through None, True, +inf, NaN. Reject malformed evidence even when wall improves from 2 to 4. | Original None case is blocked. For the other three values improves_seed returns True despite new overlap and two violations. This is the standalone helper. Live seed replay adds protection. |
| **17 · No origin check for an offset-only search** <br> `xa_verify P` | `ivn/vns_refine.py:693-712` | GEO2 P1-09 variant. Explicit grid contains only +1 buccal, initial_eval absent. Origin root 0.2, clear. Preserve origin evidence or require it. | Direct search_local_gap_seed returns found=True after one evaluation at root clearance 0 with collision_root=True. The preview wrapper retains its baseline. |
| **18 · Default selection coerces invalid sizes** <br> `xa_verify P` | `ivn/plan_default.py:270-274,458` | GEO4 P2-4. Reject True, numeric strings and nonfinite length at input with PlanningPresetError. | True becomes 1.0 mm, string 3 becomes 3.0 mm, NaN raises raw JSON ValueError. |
| **19 · Registration returns a transform rejected by its consumers** <br> `xa_verify R` | `ivn/reg.py:2374-2380,2619,2799-2806`<br>`ivn/reg_metrics.py:62-64`<br>`ivn/reg_stability.py:276` | GEO2 P1-03 variant. Reject fixed diag(1+4e−6,1−4e−6,1,1) and diag(1,1,1,1+1e−6) at ingress. | Both transforms are returned unchanged. First orthogonality defect is 1.13137e−5. surface_distance_stats raises SurfaceMetricsError for both. fixed_pose_requires_stability keeps the gate closed. |
| **20 · Mesh accepts scale as rigid** <br> `xa_verify K` | `ivn/catalog_select.py:377-382,644-646` | A parametric mesh pose diag(1.00004,1,1,1) must be rejected for scaling. | build_parametric_implant_mesh returns a pose with determinant 1.00004. |
| **21 · Apical alias lost at load** <br> `xa_verify K` | `ivn/catalog.py:270,1680-1719`<br>`ivn/catalog_select.py:538-546,561-566` | Apex null and apical_diameter_mm=3 on Ø4. Preserve taper through validated JSON round trip. | L6 passes. Direct spec apex 3, reloaded 4. This changes shape even without a wider platform. |
| **22 · Reference uniqueness differs across interfaces** <br> `xa_verify K` | `ivn/catalog_select.py:62-71,183-189,392-400` | Reject or normalize distinct raw references A and space-A-space before checking uniqueness. | Selection returns both. Both spec references become A. This is independent of the repaired transitive sort. |
| **23 · A successful append leaves an unverifiable case** <br> `xa_verify D` | `ivn/case_store.py:772-786,802-817,970-977` | Register a directory as ios_upper then its synthetic x.stl as another ios_upper. Reject overlap before writing or keep both records verifiable. | First verification succeeds. Second registration returns successfully, then verify_integrity raises CaseError for an extra file under the registered directory. |
| **24 · Opaque metadata containers escape the scanner** <br> `xa_verify D` | `ivn/case_store.py:155-354,1045-1055,1069-1088,1137-1140` | GEO3 #07 hardening. Flag non-empty encrypted attributes, signature certificate or icon-image envelopes for review when their contents cannot be cleared. | Both pydicom versions return [] for (0400,0500), (FFFA,FFFA) and (0088,0200) with synthetic OB data. This is a coverage gap, not evidence of actual identifiers in those bytes. |
| **25 · QC marks an unchecked label as checked** <br> `xa_verify T` | `ivn/seg_post.py:768-771,805-832` | GEO3 #19 variant. A malformed zero-criterion canal expectation plus one valid bone criterion must be rejected or list canal as unchecked. | After deliberately clearing the frozen object’s max_components field, evaluated=True, passed=True, unchecked_labels=(). Global count hides the empty entry. |
| **26 · Subdivision depends on pose** <br> `xa_verify T` | `ivn/tooth_isolate.py:339-345` | GEO3 #02 variant. Pitch (1.01+1e−12,1,1), same clicks. Identity and xyz (15,30,45) with t=(1000,0,0) should give the same shape. | Both selections have 71 voxels. Marching tetrahedra gives 370 vs 2170 vertices and 67.686735 vs 70.364512 mm³. |
| **27 · Invalid isosurface pitch accepted** <br> `xa_verify M` | `ivn/mesh_offset.py:916-920,940-951` | 5³ ±1 field, single center negative. Reject spacing −1 and True in marching_tets. | Both return is_closed=True. The six-face positivity gate itself still works. |
| **28 · Nested outward shells bias signed distance** <br> `xa_verify M` | `ivn/crown.py:401-438,2531-2533` | Centered cubes with half-widths 2 and 0.5 both outward, query half-width 0.2. Reject double interior or preserve exterior penetration −1.8 mm. | Accepted and −0.3 mm vs −1.8 for exterior alone. Both mark penetration. |
| **29 · A distant roof erases a near contact** <br> `xa_verify M` | `ivn/crown.py:2124-2134,2151-2172` | GEO3 #17 variant. Post 0.002×0.002, gap 0.0005, tolerance 0.001. Roof at 0.005 cannot affect the contact. Expect ≥4e−6 mm². | Gap stays 0.0005. Area goes from 1.322596e−5 to 0 mm² with the roof. Positive-tolerance subdivision drops small patches. |
| **30 · Threshold snapping uses an unrelated coordinate** <br> `xa_verify B` | `ivn/bridge.py:2743-2771,2946-2950`<br>`ivn/crown_tibase.py:3079-3099` | W14B1 P2-08. Bridge height 4−1e−12 and cap 3−1e−12 must remain below 4 and 3. Translate only x for bridge and y for cap. | At 0 both FAIL. At +1000 both PASS with measured 4 and 3. Neither translation changes the represented measurement-axis endpoints. |
| **31 · Vietnamese density label passes ID screening** <br> `xa_verify I` | `ivn/bridge.py:574-587`<br>`ivn/crown_tibase.py:1351-1364`<br>`ivn/graft_region.py:1197-1218`<br>`multi_implant_step.py:589-601`<br>`sinus_step.py:619-623` | W14B1 P2-09. Treat gia_tri_xam_850 as the equivalent of gray_value_850. | Accepted by all three evaluators and repeated 4 and 2 times in the summaries. |

### P3

| ID and replay | Location | Deterministic input and expected result | Observed result |
|---|---|---|---|
| **32 · Empty-mask early return skips path proof** <br> `xa_verify N` | `ivn/canal.py:1081-1086,1106` | Empty mask and explicitly false mask_coverage_certified. Reject the supplied uncertified path consistently. | Returns all-zero sides before checking the flag. require_continuous still raises canal_terminal. |
| **33 · Seed dimension mismatch is not detected** <br> `xa_verify S` | `ivn/plan_refine.py:673-687,700-726` | Change only diameter 4→7 on the live drill candidate. Expect stale seed rejection. | refine_candidates returns improved using the live input. The stale plan does not replace the remeasured geometry. |
| **34 · Inclusive scale limit is numerically unstable** <br> `xa_verify R` | `ivn/reg_auto.py:2261-2275,2792-2795` | Seed 0 arch, scale 1.005, 0.005 limit, t=(1000,1000,1000). For the analytical scale the deviation is 0.005, inside the inclusive limit. | Estimator yields 0.0050000000000001155 vs 0.004999999999999893 across rotations. Public registration returns UNKNOWN in both, citing 0.0050 > 0.0050. No unsafe acceptance demonstrated. |
| **35 · Dilation includes centers outside the radius** <br> `xa_verify T` | `ivn/seg_post.py:574-587` | One center, unit pitch, r=0.9999999999 or nextafter(1,0). Strict Euclidean inclusion gives 1 voxel, rising to 7 at r=1. | All three return 7 because the squared cutoff is padded by 1e−9. Conservative for hazard dilation. |
| **36 · Exact volume conversion raises a raw exception** <br> `xa_verify M` | `ivn/mesh_offset.py:150,198-202,227,239` | Finite [15,17]³ cube scaled by 1e200. Refuse unrepresentable volume with MeshOffsetError. | Raw OverflowError converting the rational result to float. No usable offset is returned. |
| **37 · Opposite winding on disjoint solids is masked** <br> `xa_verify M` | `ivn/mesh_offset.py:239-242`<br>`ivn/ios_close.py:1210-1222` | [0,10]³ outward and [15,17]³ inward. These disjoint exteriors require rejection or correction to 1008 mm³. | Both validators accept aggregate 992. No nested cavity explains subtraction. |
| **38 · Clean Vietnamese mistaken for a drive path** <br> `xa_verify I` | `ivn/bridge.py:522,614`<br>`ivn/crown_tibase.py:1299,1391` | Hàm dưới followed by a colon, space and răng 46 contains no drive prefix. | Both text classifiers return user_path. The ASCII lookbehind treats the final i as the drive letter. |

## Replay

Run from this worktree in zsh. The following function runs one named probe from this document on standard input. It reuses each test module’s synthetic **data builders** and calls the merged code directly. The commands in the finding tables select the relevant group. The inputs are literal unless a seed is specified. Only disposable system temporary directories are used for serialized cases and catalogs. No test files are generated in the repository.

```sh
PY=/Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python
GUARD=/Users/dinhphuhuy/Desktop/implant/orchestrator-poc/ivn_team/resource_guard.py
REPORT=docs/audit/XA_VERIFY_FIXES_ASTRA_83bbea4.md
export PYTHONDONTWRITEBYTECODE=1 LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1
xa_verify() {
  awk -v key="$1" '/^# probe / {emit=($3=="base" || $3==key)}
    /^```/ {emit=0} emit {print}' "$REPORT" |
    python3 -B "$GUARD" --kind python --wait -- "$PY" -B -
}
```

For finding 13 the minimal test command is `xa_verify F`. To rerun all nine regression files use the following command.

```sh
python3 -B "$GUARD" --kind python --wait -- "$PY" -B -m pytest -q -p no:cacheprovider --tb=short -rs \
  tests/test_v2_{103,120,124,125,126,127,129,131,139}_*.py
```

### base · Common imports

```python
# probe base
from pathlib import Path
from types import SimpleNamespace as NS
from dataclasses import replace
import math, runpy, sys, tempfile
import numpy as np
from scipy.spatial.transform import Rotation
import ivn

assert Path(ivn.__file__).resolve().parent.parent == Path.cwd()
sys.path.insert(0, "tests")
def fixture(n):
    return NS(**runpy.run_path(str(next(Path("tests").glob("test_v2_%s_*.py" % n)))))
```

### S · Planner, adapter and reviewed dimensions

```python
# probe S
from ivn.catalog import CatalogReview, ReviewedImplant
from ivn.decision.adapter import build_candidate, AdapterMeasurementConfig
from ivn.planner import plan_with_diagnostics
from ivn.safety_link import measure_safety

p = fixture(125)
v = p._make_volume()
review = CatalogReview("1", (), (ReviewedImplant("r", 3., 6., 10.),), (), None, None)
def check(c, limit):
    keys = [k for k in c.metrics if "canal" in k]
    rules = [p.Constraint("c"+str(i), k, ">=", limit, source="fixture")
             if k.startswith("clearance") else
             p.Constraint("f"+str(i), k, "==", False, source="fixture")
             for i,k in enumerate(keys)]
    print({k:c.metrics[k] for k in keys},
          p._decide_single(c, rules, "clearance_canal_mm").presented)

for mode in ("explicit", "review", "drill"):
    drilling = mode == "drill"
    it = NS(ref="r", manufacturer="M", model="X", kind="standard", platform="P",
            diameter_mm=4. if drilling else 3., length_mm=10.)
    if mode == "explicit":
        it.apex_diameter_mm = 6.
    path = p.CanalPath([[10,5,22],[10,15,22]], .25)
    drill = p.DrillSafetyConfig(p.SleeveSpec(5,6,5,2), p.DrillKitSpec(3)) if drilling else None
    s = p.SafetyLinkConfig(canal=p.CanalSafetyConfig(path,drill),
                           catalog_review=None if drilling else review)
    mask = p._line_mask(v,10,17.5) if drilling else p._line_mask(v,12.5,14.5)
    inp = p._make_p(vol=v, catalog=(it,), mandibular_canal=mask, safety=s)
    c = plan_with_diagnostics(inp).candidates[0]
    names = ("collision_canal","clearance_canal_mm") + tuple(s.enabled_metric_names())
    ad = build_candidate("qa", c.plan, v, {"mandibular_canal":mask}, metric_names=names,
                         config=AdapterMeasurementConfig(0.,1.,(1.,0.,0.),(0.,5.,10.)), safety=s)
    print(mode)
    for candidate in (c,ad):
        check(candidate, .5 if drilling else .25)
print(measure_safety(c.plan,s,error_budget_mm=1.,drill_mask_canal_mm=0.,
                     drill_mask_canal_effective_mm=10.,drill_mask_canal_collision=False).metrics)
r = p.build_refine_config(p.load_planning_presets(),"mandible")
stale = replace(c,plan=replace(c.plan,diameter_mm=7.))
print(p.refine_candidates(inp,[stale],r).reports[0].status)
```

### L · Coronal geometry and component eligibility

```python
# probe L
from ivn.catalog import load_catalog
from ivn.catalog_select import ParametricImplantSpec as Spec,select_catalog_refs
from ivn.planner import plan_with_diagnostics
from ivn.plan_default import plan_default
t=fixture(139)
p=fixture(125)
v=p._make_volume()
cat,kit=t._valid_commercial_bundle()
row=cat['items'][0]
row.update(platform_diameter_mm=8.,collar_height_mm=2.)
with tempfile.TemporaryDirectory() as d:
    print(t._run_bundle(Path(d),cat,kit)['status'])
    it=load_catalog(Path(d)/'case_cat.json')[0]
print('r',Spec.from_entry(row).radius_at_depth(.5),Spec.from_entry(it).radius_at_depth(.5))
for obj in [it,NS(**row),NS(**dict(row,component='pin'))]:
    inp=p._make_p(vol=v,catalog=(obj,),mandibular_canal=p._line_mask(v,13.,5.5))
    c=plan_with_diagnostics(inp).candidates[0]
    rules=[p.Constraint('c','clearance_canal_mm','>=',.25,source='fixture'),
           p.Constraint('f','collision_canal','==',False,source='fixture')]
    print(c.metrics['clearance_canal_mm'],c.metrics['collision_canal'],c.metrics['in_catalog'],
          p._decide_single(c,rules,'clearance_canal_mm').presented)
    print(plan_default(inp,planned_size=(4.,10.),refine_method='none').provenance['catalog_select']['selected_ref'])
    try: select_catalog_refs([obj],4.,10.)
    except Exception as e: print(type(e).__name__)
```

### P · Planning inputs, refinement and FOV

```python
# probe P
from types import MappingProxyType
from ivn.plan_default import plan_default
p=fixture(125)
for size in [(True,10.),("3",10.),(3.,float("nan"))]:
    try:
        result=plan_default(p._make_p(),planned_size=size,refine_method="none")
        print(result.provenance["catalog_select"]["planned_size_mm"])
    except Exception as e:
        print(type(e).__name__,str(e))
v=replace(p._make_volume(),provenance=MappingProxyType({"frame":"RAS"}))
print(p.plan_with_diagnostics(p._make_p(vol=v)).candidates[0].id)
from ivn.plan_refine import improves_seed
pres=p.load_planning_presets()
r=p.build_refine_config(pres,'mandible')
vs=p.build_bsr_vns_config(pres)
def measure(x,a):
    return dict(clearance_canal_mm=10.,collision_canal=False,min_bone_wall_mm=2. if x[0] else None,clearance_root_mm=0. if x[0] else .2,collision_root=bool(x[0]))
print(p.search_local_gap_seed((0,0,0),np.eye(3),measure,r,vs,seed_search_offsets=((1.,),(0.,),(0.,))))
for val in [None,True,np.inf,np.nan]:
    s=dict(min_bone_wall_mm=2.,clearance_canal_mm=10.,collision_canal=False,pair_min_surface_distance_mm=np.nan,pair_overlap=val,pair_violation_count=val)
    a=dict(s,min_bone_wall_mm=4.,pair_overlap=True,pair_violation_count=2,pair_min_surface_distance_mm=0.)
    print(val,improves_seed(a,s,r))
from ivn.planner import _cylinder_fov_gap_mm as gap,_cylinder_in_fov_analytic as ok
from scipy.spatial.transform import Rotation
for angle in (0,20):
    A=np.eye(4)
    A[:3,:3]=Rotation.from_euler('xyz',[angle,31,53],degrees=True).as_matrix()
    args=(A[:3,:3]@[5,5,0], A[:3,:3]@[5,5,10],2.,(20,20,20),np.linalg.inv(A))
    print(angle,gap(*args),ok(*args))
from ivn.planner import _cylinder_fov_gap_mm,_cylinder_in_fov_analytic
args=((1e-9,5.,5.),(10.+1e-9,5.+1e-7,5.),2.,(20,20,20),np.eye(4))
print('fov',_cylinder_fov_gap_mm(*args),_cylinder_in_fov_analytic(*args))
```

### N · Canal connectivity

```python
# probe N
from ivn.canal import CanalPath,canal_continuity_from_mask
from ivn.geom.grid import LabelMap

t=fixture(120)
arch,m=t._astra_p12_arch_and_gap_mask()
path=CanalPath([[2,3,3],[18,3,3]],2.)
m[3,7,8:13]=True
for x in (7,13):
    m[3:10,3,x]=True
    m[3:10,7,x]=True
    m[9,3:8,x]=True
for label,mask,pp in [('detour',m,path),('clipped',m & (np.indices(m.shape)[0]<8),path),('empty',np.zeros_like(m),replace(path,provenance={'mask_coverage_certified':False}))]:
    try:
        cc=canal_continuity_from_mask(LabelMap(mask,np.eye(4)),arch,site_s_mm=10,window_mm=3,max_gap_mm=1,path=pp)
        print(label,"returned",sum(bool(x) for x in cc.sides))
        print(cc.require_continuous())
    except Exception as e: print(label,type(e).__name__,str(e)[:130])
```

### R · Rigid transforms and scale

```python
# probe R
t=fixture(124)
from ivn import reg,reg_metrics
v,f=t._make_ellipsoid_e()
for transform in (np.diag([1+4e-6,1-4e-6,1.,1.]),np.diag([1.,1.,1.,1.+1.e-6]),np.diag([1.,1.,-1.,1.])):
    try:
        r=reg.register_ios_to_cbct(v,f,(v,f),fit_landmarks_ios=v[:4],fit_landmarks_cbct=v[:4],reference_tooth_count=6,config=reg.RegistrationConfig(.5,.5,.5,1.,4,.1,.05,3),fixed_transform_ios_to_cbct=transform)
        print('reg',np.array_equal(transform,r.transform_ios_to_cbct),r.gate.failed_gates,np.linalg.norm(r.transform_ios_to_cbct[:3,:3].T@r.transform_ios_to_cbct[:3,:3]-np.eye(3)))
        reg_metrics.surface_distance_stats(v,r.transform_ios_to_cbct,v,match_radius_mm=.1)
        print('ok')
    except Exception as e:print(type(e).__name__,str(e)[:120])
from ivn import reg_auto,reg
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
v,f,n=t._make_p1_02_arch()
cfg,gt,st=t._p1_02_configs()
center=v.mean(axis=0)
for ang in (0,37):
    R=Rotation.from_euler("xyz",[ang,2*ang,ang/2],degrees=True).as_matrix()
    w=(v-center)@R.T+1000
    src=1.005*(w-1000)+1000
    estimate=reg_auto._estimate_auto_surface_scale(src,n@R.T,w,n@R.T,cKDTree(w),1.,gates=gt)
    print(estimate["scale_deviation"],estimate["scale_deviation"]>gt.max_scale_deviation)
    p=reg_auto.propose_ios_to_cbct(src,f,w,n@R.T,config=cfg,gates=gt,stability=st)
    print(ang,p.status,p.metrics["scale_deviation"],p.reasons)
```

### T · Physical voxel distances and QC

```python
# probe T
from ivn.seg_post import morph,mask_qc_report,LabelExpectation
from ivn.geom.grid import LabelMap
from ivn import frames
from ivn.tooth_isolate import isolate_tooth
t=fixture(131)
m=np.zeros((5,5,5),bool)
m[2,2,2]=True
a=LabelMap(m,np.eye(4))
for d in [1.-1e-10,np.nextafter(1.,0.),1.]:
    print('dilate',d,morph(a,'canal','dilate',d,structure_role='hazard')[0].data.sum())
ex=LabelExpectation(max_components=1)
object.__setattr__(ex,'max_components',None)
r=mask_qc_report({'canal':a,'bone':LabelMap(~m,np.eye(4))},expectations={'canal':ex,'bone':LabelExpectation(max_components=1)})
print('qc',r.evaluated,r.passed,r.unchecked_labels)
for angle in [None,(15,30,45)]:
    R=np.eye(4) if angle is None else t._pose(angle)
    A=R@np.diag([1.01+1e-12,1.,1.,1.])
    q=isolate_tooth(t._astra_02_mask(),A,frames.apply(A,[[3,5,6],[5,3,6]]),46,jaw='lower',occlusal_direction_lps=R[:3,2])
    print(angle,q.mask.data.sum(),len(q.vertices_lps),q.mesh_volume_mm3)
```

### K · Catalog and mesh validation

```python
# probe K
from ivn.catalog import load_catalog,scan_catalog_phi
from ivn.catalog_select import ParametricImplantSpec as Spec,select_catalog_refs,build_parametric_implant_mesh
t=fixture(139)
with tempfile.TemporaryDirectory() as d:
    for which in ['item','step','missing','alias','collar','tag','control']:
        cat,kit=t._valid_commercial_bundle()
        row=cat['items'][0]
        if which=='item': row['units']='cm'
        if which=='step': kit['drill_protocol'][0]['steps'][0]['units']='cm'
        if which=='missing':
            kit.pop('units')
            kit.pop('catalog_version')
        if which=='alias': row.update(apex_diameter_mm=None,apical_diameter_mm=3.)
        if which=='collar':row['platform_diameter_mm']=6.
        if which=='tag':cat['source_note']='(0010,0010)=QA'
        report=t._run_bundle(Path(d),cat,kit)
        print(which,report['status'],report['clinic_unlock_allowed'])
        if which in ('alias','collar'):
            for obj in [row,load_catalog(Path(d)/'case_cat.json')[0]]:
                spec=Spec.from_entry(obj)
                print(spec.apical_diameter_mm,spec.platform_diameter_mm,spec.collar_height_mm)
    for ref in ['A',' A ']:
        print('ref',repr(Spec.from_entry(dict(row,ref=ref)).catalog_ref))
    print([x.ref for x in select_catalog_refs([NS(**dict(row,ref=r)) for r in ('A',' A ')],4,10)])
    m=build_parametric_implant_mesh(row,pose_lps=np.diag([1.00004,1.,1.,1.]))
    print(np.linalg.det(m.pose_lps[:3,:3]))
for s in ['D.O.B=1990','P\u20ddatientName=QA','(0010,0010)=QA','PatientName=QA']:
    print(s,len(scan_catalog_phi({'source_note':s})))
```

### D · DICOM metadata and storage

```python
# probe D
from ivn.case_store import (scan_dicom_identifiers,assert_purpose,create_case,
                            register_source,verify_integrity)
from pydicom.dataset import Dataset
t=fixture(127)
with tempfile.TemporaryDirectory() as d:
    root=Path(d)
    for tag,subtag in [(0x04000500,0x04000520),(0xfffafffa,0x04000115),(0x00880200,0x7fe00010)]:
        ds=t._make_base_dicom_dataset()
        sub=Dataset()
        sub.add_new(subtag,'OB',b'QA')
        ds.add_new(tag,'SQ',[sub])
        (root/'slice_0001.dcm').write_bytes(t._serialize_dicom(ds))
        print(hex(tag),scan_dicom_identifiers(root,"QA"))
    (root/'consent_and_rights.json').write_text('{"purposes_allowed":["qa"],"revoked":true,"revoked":false}',encoding='utf-8')
    print('purpose',assert_purpose(root,'qa'))
    case=create_case(root,'IVN-TEST')
    src=root/'folder'
    src.mkdir()
    raw=src/'x.stl'
    raw.write_bytes(b'synthetic')
    register_source(case,'ios_upper',src)
    print('initial verify',verify_integrity(case))
    try:
        register_source(case,'ios_upper',raw)
        print("second registration succeeded")
        verify_integrity(case)
    except Exception as e: print(type(e).__name__,str(e)[:200])
```

### M · Mesh winding, isosurface and contact

```python
# probe M
from ivn.mesh_offset import validate_closed_mesh,iso_surface,offset_mesh
from ivn.ios_close import close_open_scan,IOSCloseParams
from ivn.crown import signed_distance_mesh_to_mesh as distance
box=fixture(129)._box
def cube(a,b):return box((a,)*3,(b,)*3)
def join(x,y):
    v,f=x
    w,h=y
    return np.vstack([v,w]),np.vstack([f,h+len(v)])
V,F=cube(15,17)
mesh=join(cube(0,10),(V,F[:,::-1]))
print('mixed',validate_closed_mesh(*mesh)[2])
print(close_open_scan(*mesh,params=IOSCloseParams(1,None,0,1,0,"numpy","test"))[2].signed_volume_mm3)
with np.errstate(all='ignore'):
    try: offset_mesh(V*1e200,F,offset_mm=1.,spacing_mm=1.)
    except Exception as e:print(type(e).__name__,str(e)[:85])
phi=np.ones((5,5,5))
phi[2,2,2]=-1.
for s in [-1.,True]:
    try:print(s,iso_surface(phi.copy(),s,(0,0,0),method='marching_tets').is_closed)
    except Exception as e:print(e)
for outer in [cube(-2,2),join(cube(-2,2),cube(-.5,.5))]:
    r=distance(*outer,*cube(-.2,.2),contact_tolerance_mm=0.)
    print('nested',r.min_signed_distance_mm,r.penetrating)
floor=box((-5,-5,-1),(5,5,0))
roof=box((-5,-5,.005),(5,5,2))
pin=box((.00045,1.0004,.0005),(.00245,1.0024,.004))
for other in [pin,join(roof,pin)]:
    r=distance(*floor,*other,contact_tolerance_mm=.001)
    print('hover',r.min_signed_distance_mm,r.contact_area_mm2)
```

### B · Bridge, Ti-base and lift limits

```python
# probe B
t=fixture(103)
for shift in [0,1000]:
    b=t._box_mesh((shift,-2,-2),(shift+12,2-1e-12,2))
    qb=t.evaluate_bridge_connector_and_pontic_qc(*b,span_start_lps=(shift,0,0),span_end_lps=(shift+12,0,0),occlusal_axis_lps=(0,1,0),min_connector_area_mm2=10.,min_section_modulus_mm3=8.,min_occluso_gingival_height_mm=4.)
    c=t._box_mesh((-4,shift-4,0),(4,shift+4,8-1e-12))
    qc=t.verify_tibase_axial_seating_and_chimney_clearance(*c,tibase_platform_lps=(0,shift,0),tibase_axis_lps=(0,0,1),chimney_radius_mm=2.,chimney_height_mm=5.,min_radial_wall_mm=2.,min_occlusal_cap_mm=3.)
    print(shift,qb.overall_status,qb.min_occluso_gingival_height_mm,qc.overall_status,qc.min_occlusal_cap_mm_measured)
for h in [3.,0.,.001,1e-7]:
    source=t._certified_lift_result(t._spike_grid(h))
    try:
        qc=t.evaluate_sinus_membrane_tenting_qc(source,grid_spacing_u_mm=1.,grid_spacing_v_mm=1.,max_lift_height_mm=4.,max_membrane_slope_deg=50.,max_tenting_aspect_ratio=4.)
        print(h,qc.status,qc.max_slope_deg,qc.lifted_volume_mm3)
    except Exception as e:print(h,type(e).__name__,str(e))
```

### I · Technical identifiers

```python
# probe I
from ivn.bridge import _v291_phi_kind
from ivn.crown_tibase import _tb_phi_kind
from ivn.graft_region import _check_augmentation_id
t=fixture(103)
for s in ['gia_tri_xam','gia_tri_xam_850','ScheduledProcedureStepID-Q7','PerformedProcedureStepID-Q7','Hàm dưới: răng 46','H⋅U','PatientName=QA','IMP-46']:
    try:g=_check_augmentation_id(s)
    except Exception as e:g=type(e).__name__
    print(s,_v291_phi_kind(s),_tb_phi_kind(s),g)
def summaries(s):
    b=t._box_mesh((0,-2,-2),(12,2,2))
    c=t._box_mesh((-4,-4,0),(4,4,8))
    qb=t.evaluate_bridge_connector_and_pontic_qc(*b,span_start_lps=(0,0,0),span_end_lps=(12,0,0),occlusal_axis_lps=(0,1,0),min_connector_area_mm2=10.,min_section_modulus_mm3=8.,min_occluso_gingival_height_mm=3.,bridge_id=s)
    qc=t.verify_tibase_axial_seating_and_chimney_clearance(*c,tibase_platform_lps=(0,0,0),tibase_axis_lps=(0,0,1),chimney_radius_mm=2.,chimney_height_mm=5.,min_radial_wall_mm=1.,min_occlusal_cap_mm=1.5,crown_id=s)
    qg=t.estimate_particulate_graft_volume_and_mass(*c,bulk_packing_fraction=.65,overfill_factor=1.15,vial_unit_cc=.5,defect_id=s)
    for r in (t.bridge_and_tibase_biomechanics_summary(bridge_qc=qb,tibase_qc=qc),t.sinus_augmentation_qc_summary(qg,site_id=s)):
        print(s,r.get('phi_free'),str(r).count(s))
for s in ['gia_tri_xam_850','ScheduledProcedureStepID-Q7','PerformedProcedureStepID-Q7']:
    try:summaries(s)
    except Exception as e:print(type(e).__name__,str(e)[:100])
```

### F · Regression conflict

```python
# probe F
fixture(125).test_p0_02_wider_apex_implant_hits_canal_and_rejected_by_decide()
```
