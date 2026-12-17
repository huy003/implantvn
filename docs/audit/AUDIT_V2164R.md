VERDICT: FAIL

Audited Commit SHA: 1e20667e

Main Base SHA: 9bbd2f86

Finding Counts: P0: 2 | P1: 2 | P2: 3 | P3: 0

# AUDIT-V2164R · Independent re-verification of V2-164 R2

**Block merge.** Two distinct branches of the pair calculation report positive gaps for intersecting solids. Both `measure_safety` and `build_candidate` return zero violations, and `decide()` presents both candidates. All seven findings below reproduced on Python 3.14.6 and headless PythonSlicer 3.9.10.

Compared `team/AUDIT-V2164` with the requested `main` tip. Their common ancestor is `5ddaa392`. On `main`, both audited modules are unchanged since that ancestor. The counts cover open behavior at HEAD, including inherited gaps identified below.

## Reproduction conventions

Use the V2-164 test helpers `_make_volume`, `_line_mask`, `_adapter_cfg` and `_decide_single` at `tests/test_v2_164_decision_adapter_p0_apex_and_drill_mask_hotfix.py:65-114`. Unless overridden, use CBCT_LPS mm, a 101³ grid with 0.25 mm spacing and zero origin, `ImplantPlan("standard",4,10,(10,10,5),(0,0,1),"none",catalog_ref="r")`, budget 0, ID `probe` and no masks. `M(x,z)` is the mask line from y=5 to 15. `P(x,z)` is the same segment as a `CanalPath` of radius 0.25. Drill tests use `SleeveSpec(5,6,5,2)`, `DrillKitSpec(3)` and the default diameter. Canal decision probes require every requested canal clearance to meet the specified synthetic lower bound and each collision flag to equal false.

## P0 · Overlaps presented as feasible

For both cases, set `apex_diameter_mm=2`, use a single parallel Ø4 × 6 cylindrical neighbor, `PairSafetyConfig((neighbor,),0.05,20)`, and request all four pair metrics. Require `pair_violation_count == 0` and `pair_overlap == False`, maximizing `pair_min_surface_distance_mm`. The independent radius check follows `ivn/catalog_select.py:394-399,478-494`. Positive radial overlap at a shared axial slice requires distance 0, overlap true, nonzero violations and rejection. If the shape cannot be represented, the metrics must fail closed.

### P0-1 · The short-body fallback cuts through a flared collar

`ivn/safety_link.py:728-729,754-765` and `ivn/decision/adapter.py:941-955`. Set platform Ø8, collar height 9.9995 and neighbor entry `(13.8,10,14)`. The remaining 0.0005 mm body triggers a single Ø8→2 frustum. At depth 9 the actual collar radius is `4 − 2×9/9.9995 = 2.199910`, giving **0.399910 mm overlap**. The fallback radius there is only 1.3. Both APIs returned **0.478913 mm**, `False`, 0 violations and `presented=['probe']`. At height 9.998, the two-frustum branch correctly reports overlap and rejects. The fallback must enclose the intermediate Ø4 section or decline the measurement.

### P0-2 · A positive collar is lost when the platform matches the body

`ivn/safety_link.py:541-546,725,766-769` and `ivn/multi_implant.py:210-218`. Set platform Ø4, collar height 2 and neighbor entry `(13.9,10,7)`. The taper starts at depth 2, where the radius is 2 and the radial overlap is **0.1 mm**. The single frustum starts tapering at depth 0 and has radius 1.8 at depth 2. Both APIs returned **0.099504 mm**, `False`, 0 violations and `presented=['probe']`. The same miss occurs with platform omitted, Ø3.5 or Ø4.0000000005. Ø4.000000002 selects two sections and correctly rejects. Preserve positive collar height independently of the flare comparison.

## P1 · Decision gates

### P1-1 · A path-only drill can leave the volume

`ivn/decision/adapter.py:882-892,922,941-950`, `ivn/safety_link.py:702-713`. Move the entry to `(10,10,14)`, use `P(20,22)` and no mask. The body ends at z=24, the drill at z=27 and the FOV at z=25. Expect all three drill metrics and the combined clearance to be `None` or the candidate rejected. Instead, raw, effective and combined clearances are **7.75 mm**, collision is false and a 0.5 mm gate presents `probe`. Adding `M(20,22)` yields four nulls and rejection. The adapter checks containment only when measuring a mask. This behavior also reproduced on `9bbd2f86` (`ivn/decision/adapter.py:782-791` at that revision).

### P1-2 · Ambiguous catalog matches depend on row order

`ivn/safety_link.py:289-296,302-334`, `ivn/catalog.py:320-323,351-356`, `ivn/decision/adapter.py:658-670`. Use a Ø3 plan, `M(12.5,14.5)`, and directly construct `CatalogReview("1",(),rows,(),None,None)` with two `ReviewedImplant("r",3,apex,10)` rows. Expect `SafetyLinkError` for conflicting or malformed matching dimensions. Apexes `(3,6)` yield **0.497 mm**, no collision and presentation at 0.25 mm. Reversing them yields **0 mm**, collision and rejection. `(3,NaN)` also passes while `(NaN,3)` raises. The inherited lookup selects the first match and R2 validates only that row. This requires a manually constructed inconsistent review. Identical duplicates are unambiguous.

## P2 · Parity and direct-input hardening

| Finding and location | Deterministic input | Expected and observed |
|---|---|---|
| P2-1 · K7 sampling parity, `ivn/decision/adapter.py:924-936`, `ivn/geom/geometry.py:816,1171`, `ivn/planner.py:1912-1923` | Use the V2-125 `_make_p` helper at `tests/test_v2_125_planner_p0_apex_drill_safety_astra_hotfix.py:95-154`, entry z=5.2, `M(10,18.75)`, `P(10,24)`, planner `surface_step_mm=0.25`. Rebuild the returned plan. | Expect the same K7 bound and decision. At 0.55 mm separation, the planner bound is 0.610259 and drill clearance 0. The adapter always uses step 0.1, bound 0.503911 and clearance 0.046. Both collision flags are false. At 0.02 mm the planner rejects and the adapter presents. Both agree at step 0.1. |
| P2-2 · Tip-zero effective parity, `ivn/safety_link.py:699-701`, `ivn/decision/adapter.py:728-730`, `ivn/geom/geometry.py:1180-1185` | Tip 0, `M(10,15.25)`, `P(10,24)`, budget 0.1234. | Identical cylinders should agree. Both report raw 0 and collision false, but body effective is −0.123 and drill effective is −0.1234 mm in both planner and adapter. Only the drill receives the additional unrounded budget cap. Keep the conservative cap when aligning precision. |
| P2-3 · Contradictory mask arguments, `ivn/safety_link.py:518-521,557-562,618-621` | Direct `measure_safety`, `P(10,22)`, budget 0.5, `mask_canal_effective_mm=-0.5`, default `mask_canal_supplied=False`, no drill-mask values. | Reject the contradiction or return an unknown combined value. The inherited flag check silently drops the value, reports **+1.25 mm** combined and presents at 0.25 mm. Setting the flag true gives `None` and rejection. The inconsistent call requires a direct caller. |

## Verification summary

- **Prior P1-1.** The crash is closed. For each R46 tip 2, 3 and 4, `plan_with_diagnostics` returned 7 candidates and `plan_default` returned 6. Each run included a raw K7 zero with collision false and discretization contact true. All 39 matched the adapter exactly per runtime at default sampling and budget 1. Tip-zero parity held at budget 0.5. Negative raw, inflated effective and positive raw with collision true raised `SafetyLinkError`.
- **Prior P1-2, P2-1, P2-2 and P3-1.** Original reproductions closed. Per runtime, 95 invalid single-item cases raised `SafetyLinkError` through resolution, measurement and adapter. These covered NaN, ±Inf, negatives, invalid zeros, booleans, strings, `10**400` and invalid `None`. Four additional Python/NumPy boolean matches against 1.0 also failed closed. Conflicting explicit dimensions and missing, zero or excessive heights on wider collars failed closed. Adapter overflow became `AdapterError`. Explicit drill diameter did not bypass dimension validation. Declared malformed mask inputs were rejected before a broken continuity check.
- **Collar and Astra controls.** Ø8 H2 with Ø4 body and Ø2 apex gave a conservative path bound of −1.208619 mm at `P(13,5.5)`. The x=15 neighbor overlapped at 0° and 12°. A distant 25° neighbor counted one angle violation. Six additional rigid poses translated 1000 mm preserved these results and both P0 misses. Ø3→6 at `M(12.5,14.5)` and drill tip z=18 at `M(10,17.5)` with `P(10,22)` returned 0 and collision true. Five metric subsets retained drill evidence. Missing drill checks with a declared mask, axial FOV breaches with masks and a 30° anisotropic rim breach of 0.0005 mm failed closed.
- **Execution.** The requested four-file pytest command with one worker passed **58/58 in 26.46 s** on the shared 3.14.6 venv. Headless PythonSlicer 3.9.10 with existing local pytest 8.4.2 passed **66/66 in 50.14 s** including V2-125. Both ran `real_lower` and `real_upper` locally with UTF-8 enabled. Both resolved `ivn` to `AUDIT-V2164/ivn/__init__.py` and `ImplantVNLib` inside this worktree.
- **Static checks.** Python 3.9 AST passed for all three changed Python files on both runtimes. Portability reported 0 violations, Windows readiness 0 findings across 274 files, and `check_wp_gate.py --wp V2-164 --base main` returned OK. Verification covers synthetic probes and local demo tests on macOS. Live GUI, Windows workstation and clinical validation remain untested.
