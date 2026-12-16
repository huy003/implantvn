VERDICT: FAIL

Audited Commit SHA: 2132a4b4

Main Base SHA: f3cdd988

Finding Counts: P0: 1 | P1: 3 | P2: 5 | P3: 0

# AUDIT-V2164R2 · Independent re-audit of V2-164 R3

**Block integration.** Both previous pair-overlap defects are closed. A new drill-mask probe still presents an intersecting default drill envelope through the planner. The planner also presents the original out-of-volume drill. The adapter rejects both, but accepts an out-of-volume body when the drill is absent or narrower. Three V2-164 tests fail against the requested main dependencies.

The counts include open behavior at the planner–safety link–adapter boundary and one test compatibility finding. They do not attribute all defects to R3. `2132a4b4^..2132a4b4` changes exactly the four requested files. The common ancestor of the two requested tips is `5ddaa392`. The branch adds two earlier audits as well. Main changed the planner and catalog independently, leaving the two audited production modules unchanged since the common ancestor. References below use HEAD unless marked main.

## Reproduction setup

Use `tests/test_v2_164_decision_adapter_p0_apex_and_drill_mask_hotfix.py:67-125` (abbreviated **T** below) and `tests/test_v2_125_planner_p0_apex_drill_safety_astra_hotfix.py:95-154` for `_make_p`. Use CBCT_LPS mm, an identity-oriented 101³ grid of spacing 0.25 and zero origin, `ImplantPlan("standard",4,10,(10,10,5),(0,0,1),"none",catalog_ref="r")`, zero budget and step 0.1 unless specified. Set the step explicitly on both sides because `_make_p` defaults to 0.25. Use `M(x,z)` for the y=5…15 mask line and `P(x,z)` for the corresponding two-point `CanalPath` of radius 0.25. The default drill uses `SleeveSpec(5,6,5,2)`, `DrillKitSpec(3)` and no diameter override.

For planner comparisons, use `plan_with_diagnostics(_make_p(...)).candidates[0]` and rebuild that plan with `build_candidate`. Request all enabled safety metrics and the body canal clearance, effective clearance and collision when a mask exists. Use `_decide_single` with every requested clearance ≥ the stated synthetic bound and every requested collision flag equal to false. Maximize `clearance_canal_min_effective_mm`. The full planner candidate retains its original ID `r__p0000__none`. The adapter ID is `probe`. A rejection gives `presented=[]`.

## Open findings

### P0-1 · The planner and adapter use different default drill diameters for the same mask

`ivn/safety_link.py:497-528,797-807,833-843`, `ivn/decision/adapter.py:1019-1042,1055-1094`, `ivn/planner.py:1082-1094,1894-1896,2153-2164`. On main see `ivn/planner.py:1632,2594-2596,2853-2874`.

Use body and apex Ø4, platform Ø8, collar height 2, `SleeveSpec(9,10,5,2)`, tip 3, `M(13,17.5)`, `P(10,24)` and a 0.25 gate. On HEAD use a `SimpleNamespace` catalog item with `manufacturer="M", model="X", ref="r", kind="standard", platform="P", diameter_mm=4, length_mm=10, apex_diameter_mm=4, platform_diameter_mm=8, collar_height_mm=2`. Pass the three shape keywords to the adapter. With main dependencies use the native `CatalogItem("M","X","r",4,10,"standard","P",4,8,2)`.

The default envelope has radius 4. The mask centerline is 3 mm from the axis at z=17.5, inside the drill by **1 mm** and 0.5 mm short of its end. Expected drill clearance 0, collision true and rejection. The planner returns **0.496 mm, false, combined 0.496 and presents**. The adapter returns **0, true, combined 0 and rejects**. Explicit Ø4 makes both present. Explicit Ø8 makes both reject.

HEAD drops the collar during catalog normalization. Main passes it into `measure_safety` but omits it from the drill-mask calculation. The link accepts the Ø4 mask result while using Ø8 against the path. Resolve the drill envelope once for the ROI, FOV, path and mask. Reject external measurements whose envelope cannot be reconciled. This is a collision with the configured default envelope. No physical drill size was inferred.

### P1-1 · The original path-only drill still leaves the FOV through the planner

`ivn/safety_link.py:564,794-797,813-820`, `ivn/planner.py:1791-1796,1880,2153-2164`, main `ivn/planner.py:2452-2457,2580,2853-2874`. The adapter fix is at `ivn/decision/adapter.py:1038-1042,1090`.

Entry (10,10,14), no canal mask, `P(20,22)`, threshold 0.5. Body ends at 24, drill at 27, FOV at 25. Planner checks the drill only with a mask and omits `drill_in_fov`, which defaults to true. Raw, effective and combined values are **7.75**, collision false and the candidate is presented. The adapter and direct call with `drill_in_fov=False` return four nulls and reject. At entry z=11 both present. Compute containment independently of mask availability in every volume-aware caller.

### P1-2 · Body containment is lost on the path-only route

`ivn/decision/adapter.py:803-805,829-833,1078-1095`, `ivn/safety_link.py:748-783,857-861`.

Keep `P(20,22)`, no mask and the 0.5 gate. Set entry (10,10,16) and disable the drill. The body ends at z=26. Both APIs that have the volume present **7.75 mm** path and combined clearance. Alternatively, use entry (1.5,10,5) and explicit Ø2 drill. The drill fits but the Ø4 body extends to x=−0.5. The adapter presents with combined **17.530040 mm**. The computed `body_in_fov=False` never reaches the path calculation. Invalidate body path and combined metrics when the body cannot be contained, independently of drill status.

### P1-3 · The requested merge target breaks three branch tests

**T:533-534,1258-1262,1856-1860**, main `ivn/planner.py:1229-1260,1304-1318` and `ivn/catalog.py:442-448`.

Reproduce without a checkout by loading each Python module listed by `git diff --name-only 5ddaa392 f3cdd988 -- ivn` from `git show f3cdd988:<path>` via an in-memory import finder before importing ImplantVN. Leave R3's adapter, safety link and tests on disk and run `pytest.main(["-q","--tb=short",T])` using the full path for T. **16 passed, 3 failed on each runtime.** This is a dependency compatibility simulation. No git merge was performed.

- `test_04` expects an exception. Main resolves the missing apex from the review before measuring and returns 0 with collision true. Assert that protective result for this planner and keep a separate direct-call guard test.
- `test_10` and `test_16` construct invalid `ReviewedImplant` objects outside the exception context. Main raises `CatalogError` during construction. Use a deliberately malformed row fixture to reach link validation and test the constructor separately.

### P2-1 · The K7 fallback silently restores 0.1 mm sampling

`ivn/decision/adapter.py:559-577,1055-1063`, `ivn/geom/batch.py:44-47,301-308,347-354`, `ivn/geom/geometry.py:1149,1171-1172`.

Use an n³ volume at 0.2 mm, bone `[:, :, 15:86]`, canal `[93,25:76,50]` (KJI), entry z=5.13, `P(10,24)`, step 0.25 and gate 0.02. The axial separation is 18.6 − 18.13 = **0.47 mm**. The requested sampling bound is **0.523657**, giving zero conservative clearance. Collision is false throughout.

| n | Planner `width_max_half_mm` and `roi_padding_mm` | Planner drill mm | Adapter drill mm |
|---|---|---|---|
| 125 | 15 | 0, rejects | 0, rejects |
| 126 | 15 | 0.053, presents | 0.053, presents |
| 126 | 4 | 0, rejects | 0.053, presents |

The adapter requests a full-grid cache. 126³ exceeds 2,000,000 voxels and this drill's local crop exceeds 600,000. The fallback resamples at 0.1 and subtracts **0.417309**. Preserve the requested samples and bound on fallback. The original 101³ reproduction passes.

### P2-2 · Planner body clearance still rounds above the budget cap

`ivn/safety_link.py:232-235,674-681,842`, `ivn/decision/adapter.py:849-855,1067-1073`, `ivn/planner.py:1545-1549,2120-2122,2157-2159`, **T:1998-2013**.

Tip 0, budget 0.1234, `M(10,15.25)`, `P(10,24)`. Both cylinders have raw 0 and collision false. The adapter reports **−0.1234** for both. The planner reports **−0.123** for the body and **−0.1234** for the drill. Combined is −0.1234 in both. The regression test only checks the adapter. Disable the drill and move the mask to `M(10,16)`. Raw is 0.496. At 0.373 the planner presents with combined **0.373**, the adapter rejects with **0.3726**. Apply the same cap before publishing planner body metrics and pass raw values through the link.

### P2-3 · Copying the measurement config changes the decision

`ivn/decision/adapter.py:171-173,196-213,716-733`, `tests/contracts/test_de03_adapter.py:242-249`, **T:1940-1978**.

Repeat the 0.25 step test with entry z=5.2, `M(10,18.75)` and `P(10,24)`. Replace `cfg_step` with `dataclasses.replace(cfg_step)` or `AdapterMeasurementConfig(**dataclasses.asdict(cfg_step))`. The constructor stores the step outside the four declared fields. Both copies silently reset it to 0.1. Drill clearance changes from **0 to 0.046** and rejection becomes presentation at 0.02. Preserve the step through supported copying and serialization, or carry it explicitly outside the four-field contract.

### P2-4 · A declared drill collision is ignored when no drill is configured

`ivn/safety_link.py:721-736,786,855-861`. Direct call only. With `CanalSafetyConfig(P(10,22))`, zero budget and `drill_mask_canal_supplied=True, drill_mask_canal_mm=0, drill_mask_canal_effective_mm=0, drill_mask_canal_collision=True`, the link returns combined **4.75 mm** and presents at 0.25. It validates the supplied values but skips the entire drill branch. Reject this inconsistent configuration or return an unknown combined clearance.

### P2-5 · A body collision can yield positive combined clearance without a raw value

`ivn/safety_link.py:663-681,751-754`. Same direct configuration, omit drill inputs and pass `mask_canal_supplied=True, mask_canal_collision=True, mask_canal_effective_mm=0.0005` with no raw clearance. The rounding allowance admits **+0.0005 mm** and the uncapped value passes a 0.0001 gate. A known collision bounds raw clearance at zero. Reject the contradiction or enforce a combined upper bound of minus the budget.

## Replay of AUDIT_V2164R

For the pairs, use a parallel Ø4 × 6 neighbor, minimum distance 0.05, maximum angle 20°, apex Ø2 and all four pair metrics. Require zero violations and no overlap, maximizing pair distance. Each positive overlap below gave **0 mm, overlap true, 2 violations and rejection** through both `measure_safety` and `build_candidate`. Radii follow `ivn/catalog_select.py:478-494`.

| Prior ID | Independent observation on both runtimes | Status |
|---|---|---|
| P0-1 | Ø8 H9.9995 at (13.8,10,14) overlaps by 0.399910 mm. The **T:1583-1592** micro-collar Ø2 H0.0005 at (13.9,10,5.5) overlaps by 0.050048 mm. Ø8 H0.0005 at (15,10,5) overlaps by 1 mm. | Closed, `ivn/safety_link.py:882-919` |
| P0-2 | H2 with platform Ø4, omitted, Ø3.5, Ø4.0000000005 or Ø4.000000002 at (13.9,10,7) gives radius 2 at the junction and 0.1 mm overlap. | Closed, `ivn/safety_link.py:726,867-889` |
| P1-1 | Four nulls and rejection in the adapter across all nine poses. Planner still presents. | Partial, see P1-1 |
| P1-2 | 66 invalid calls rejected with `SafetyLinkError` across resolution, measurement and adapter, including (3,NaN), (3,6), reversed order and conflicting platform/height. Identical Ø3 duplicates give 0.497 and false. Ø6 duplicates give 0 and true at `M(12.5,14.5)` on a Ø3 plan. | Closed on HEAD, `ivn/safety_link.py:331-382` |
| P2-1 | Original 0.25 and 0.1 cases match planner at 0 and 0.046 mm. | Partial, see P2-1 and P2-3 |
| P2-2 | Adapter cap verified. Planner body still differs. | Partial, see P2-2 |
| P2-3 | With the body flag false, passing raw 0, effective −0.5 or collision false individually raises `SafetyLinkError`. | Closed for original inputs, `ivn/safety_link.py:651-654` |

**Geometry clarification.** Keeping Ø8 and the deep neighbor (13.8,10,14) while changing only H to 0.0005 produces a separated control. The radius at depth 9 is 1.100005, so the radial gap is 0.699995. The measured minimum is 0.696521, overlap false and zero violations. The micro-collar overlap tests above place the neighbor coronally.

## Verification record

- Both runtimes resolved `ivn.__file__` to `AUDIT-V2164/ivn/__init__.py` and `ImplantVNLib` inside this worktree. Used `LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1` and `IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`.
- Shared venv Python 3.14.6, requested `-m pytest -q -n 2 --tb=short` on T, `tests/test_safety_link.py`, `tests/contracts/test_de03_adapter.py` and `tests/test_adapter_extra.py` gave **66 passed in 16.97 s**. Headless PythonSlicer 3.9.10 with existing local pytest 8.3.5 ran those four plus V2-125 serially, **74 passed in 53.51 s**. No skips in either HEAD run. The main compatibility results are separate.
- Independent synthetic repetitions used identity plus **T:119-125** seeds 42640…42647 at translation norm 1000 mm, checked with `ivn.frames.assert_rigid`. Per runtime, 144 intersecting pair checks rejected and 54 separated controls presented across the two APIs. No changes to tolerances or contract tests.
- Both local BlueSky bundles `real_lower` and `real_upper` ran on both runtimes. Extra PythonSlicer probes on each used a bone voxel for the synthetic pair and a site 11 mm from the volume end for a 13 mm drill. Both rejected the pair and returned four nulls for the drill. These are technical module checks on local grids. Live GUI, Windows workstation and clinical validation remain untested.
- Python 3.9 AST passed on all three changed Python files in both runtimes. Portability reported 0 violations and Windows readiness 0 findings on 274 files for `ivn slicer scripts`. `git diff --check` passed for the working tree, R3, the two tips and the merge-base comparison. `scripts/check_wp_gate.py --wp V2-164 --base main` returned OK.
