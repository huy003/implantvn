VERDICT: FAIL

Audited Commit SHA: ee23e862

Main Base SHA: 9bbd2f86

Finding Counts: P0: 4 | P1: 5 | P2: 2 | P3: 1

# AUDIT-V2170 · Decision and geometry verification

Hold V2-170 for correction and independent retest. A rejected plan can enter the presented set, and the batch evaluator can report positive clearance after losing alignment with its mask. All findings below were reproduced on both runtimes unless qualified.

The branch forked at `d430d868`. Its eight changes comprise the six requested modules, regression test and DONE note. The decision and geometry trees at the fork match `9bbd2f86`. Counts cover residual failures of the requested checks, including inherited behavior. The batch caller is unchanged in this patch.

## Reproduction inputs

- Use `P = ImplantPlan("standard",4,10,(0,0,0),(0,0,-1),"none")`, `C = Constraint("C","gap",">=",2,"synthetic")`, `O = Objective("cost","min")`, `R = "SYNTHETIC-REVIEWER-1"`. Start each check with a fresh `cfg = DecisionConfig("v",R,[C],[O])`. Candidates `U` and `S` use their letter as ID, plan `P` and metrics `dict(gap=0.4,cost=1)` and `dict(gap=3,cost=9)` respectively. Let `M = "residual_bone_height_display_uncertified_mm"` and `H = 10**400`.
- Use `v = Volume(np.zeros((32,)*3,np.float32),np.diag([.3,.3,.3,1.]),(.3,)*3,"SYN")`. The canal is a boolean `LabelMap` on that affine, true only at `[20,5:27,5:27]` in KJI order. Use `I = Implant((4.8,4.8,1.8),(4.8,4.8,4.2),1.2)` in LPS mm. Construct `BatchClearanceEvaluator(canal,v,roi,structure_name="canal")` with full ROI `((0,0,0),(32,32,32))` or lazy ROI `((0,0,0),(1,1,1))`. Default probe budget is zero.

## P0

1. **Exporting the config exposes live rules.** `ivn/decision/model.py:500-503` returns the actual field dictionaries via `vars`. Set `d = cfg.to_dict()` and `d["constraints"][0]["value"] = 0`. Expected the original threshold to remain 2 and `decide([U],cfg).presented` to stay `[]`. Actual threshold is 0 and the result becomes `["U"]`. Then set `d["objectives"][0]["metric"] = M`. The same config now ranks `Candidate("U",P,{"gap":.4,M:7})` without constructor validation. The threshold alias also reproduced on main.

2. **One pass preserves references to mutable candidate metrics.** `ivn/decision/model.py:329-335`, `ivn/decision/engine.py:51,66-77`, `ivn/decision/constraints.py:38`. In a generator, set `m = dict(gap=.4,cost=1)`, yield `Candidate("U",P,m)`, call `m.update(gap=3,cost=9)`, then yield `Candidate("S",P,m)`. Expected only `S` or explicit rejection of shared state. Actual `presented = ["S","U"]` with no rejections. Main exhausted the generator and presented neither. A custom `dict` containing only `cost=1` with `get(self,k,default=None)` returning `super().get(k,3)` also admits `U` despite missing `gap`. With `dict(gap=3,cost=1,clearance_drill_canal_effective_mm=.1)`, overriding `__iter__` to return `iter(["cost","gap"])` skips the mandatory K10 constraint and presents the candidate. An ordinary dictionary raises `DecisionError`. Snapshot plain metric values before advancing the iterator and use that same snapshot throughout.

3. **Uncertified names can still gate and rank.** `ivn/decision/model.py:79-85,366-375,407-414`. In `M`, replace `uncertified` with any of `un\u034fcertified`, `unce\u0301rtified`, `un_certified`, `un-certified`, `un certified`, `un\u0441ertified` (Cyrillic с) or `uncert\u03b9fied` (Greek ι). For each resulting key `k`, expected `DecisionError` from both `Constraint("C",k,">=",2,"synthetic")` and `Objective(k,"max")`. Both succeed and together present `Candidate("U",P,{k:7})`. These variants require a matching candidate key. A `str` subclass instantiated as `"cost"` with `__hash__` returning `hash(M)` and `__eq__(self,x)` returning `M == x` also passes both constructors and reads the **original** `{M:7}`. Reject noncanonical metric identifiers and custom key semantics.

4. **Cached measurements bypass grid checks after construction.** `ivn/geom/geometry.py:480,711-731,1307-1322`, `ivn/geom/batch.py:91-99,192,219-223,258-265,315-322`. The constructor validates once and retains the mutable volume. With the lazy ROI, set `v.spacing = (1.,)*3` before the first `measure(I,error_budget_mm=0)`. Expected `GeometryError` as in `clearance_to_structure`. Actual `value_mm=4.189` versus 1.202 on the valid grid. The physical gap to the nearest voxel face is only `(19.5-14)*.3 = 1.65` mm. With a fresh full ROI and apex changed to `(4.8,4.8,6.)`, initial contact gives `(collision=True,value_mm=0.0)`. Set `v.affine[2,3]=1.8` without changing the label map. Expected rejection of the grid mismatch. Actual `(False,1.202)`. Revalidate the live grid against the cached grid and mask before either cache path.

## P1

1. **Mutable NumPy selectors pass validation.** `ivn/decision/model.py:368,415`, `ivn/decision/constraints.py:48`. With no constraints and `Objective("cost",s)` where `s=np.array("min")`, assigning `s[()]="max"` after construction reverses `decide([U,S],cfg).presented` from `["U","S"]` to `["S","U"]`. Replacing the operator of `C` at construction with `np.array(">=")` succeeds and then crashes `decide` with an unhashable-array `TypeError`. Expected `DecisionError` at construction for both non-string selectors.

2. **The cached path uses unchecked budgets.** `ivn/geom/batch.py:236-237,278-283` versus `ivn/geom/geometry.py:1223`. On the valid full ROI, call `measure(I,error_budget_mm=b)`. Expected `GeometryError` for `b=-10, True, H, -H`. Actual `value_after_budget_mm` is 11.202 and 0.202 for the first two, then raw `OverflowError` for both large integers. The valid zero-budget value is 1.202.

3. **A false NumPy flag produces a zero deficit.** `ivn/geom/geometry.py:2028-2036`. Call `width_deficit([{"width_mm":8,"axis_in_bone":np.bool_(False)}],4,1)`. Expected `deficit_mm=None` as for Python `False`, or rejection of the contradictory row. Actual `0.0`. The type check accepts both boolean types but the identity test recognizes only Python `False`.

4. **Wrapped boolean affine cells pass as numbers.** `ivn/geom/grid.py:50-55,79-84`. Set `A=np.eye(4,dtype=object)` and `A[0,0]=np.array(True)`. Both `validate_voxel_affine(A)` and `validate_voxel_affine(A.tolist())` return float64 identity. Expected `GeometryError` before coercion. A nested list of sixteen `np.array(r==c)` cells also passes.

5. **Numeric overflow still escapes public geometry operations.** `ivn/geom/geometry.py:41-47,402-446,1685`. For either sign of `H`, reading `.length_mm` or `.axis` on `Implant((±H,0.,0.),(1.,0.,0.),2.)` raises raw `OverflowError` instead of `GeometryError`. For `q=CroppedOccupancy(np.ones((1,1,1),np.float32),(1,1,1),(3,3,3),np.eye(4))`, `q < H`, `q <= H`, `q > -H` and `q >= -H` should each select all 27 voxels or reject cleanly. NumPy 2.5.5 raises raw `OverflowError`, while 1.26.4 selects 27. On both runtimes, `axial_height_to_structure` with the grid above, bone true at `[3:20,:,12:21]`, canal, `I`, name `"canal"`, budget 0 and `step_mm=5e-324` also leaks `OverflowError` when flooring an infinite sample count.

## P2 and P3

1. **P2 · Large iterable length hints leak overflow.** `ivn/decision/model.py:442-446`, `ivn/decision/engine.py:50-53`, `ivn/decision/constraints.py:87`, `ivn/geom/geometry.py:62,686,2018`. Use a finite wrapper whose `__iter__` returns `iter(items)` and `__len__` returns `H`. Wrap `[C]` for config or filtering and `[U]` for `decide`. Expected normal processing or `DecisionError`. Python 3.9.10 raises raw `OverflowError` in all three, while 3.14.6 handles them. On both, wrapping `[1,1,1]` as spacing, `[3,3,3]` as crop shape or `[{"width_mm":1}]` as the profile leaks the same exception instead of normal processing or `GeometryError`.

2. **P2 · Direct filtering accepts malformed constraint containers.** `ivn/decision/constraints.py:85-94`. With `filter_feasible([U],bad)`, expected the same invalid-container rejection as `DecisionConfig`. Actual `bad=""` or `{}` admits `U`, `None` or `False` raises `TypeError`, and `{"x":1}` raises `AttributeError`. This affects direct callers. The config constructor rejects these inputs.

3. **P3 · Patch whitespace.** `tests/test_v2_170_xa_core_geo6_p0_decision_geom_hotfix.py:905`. Expected `git diff --check 9bbd2f86...ee23e862` to exit 0. Actual exit 2 with `new blank line at EOF`.

## Verification summary

- Both runtimes imported `ivn` from `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2170/ivn/__init__.py`. Standalone probes ran on Python 3.14.6 with NumPy 2.5.5 and pydicom 3.0.2, and headless PythonSlicer 3.9.10 with NumPy 1.26.4 and pydicom 2.4.4. The oversized range experiment was stopped before completion. The length-hint results above use bounded iterators.
- Requested `pytest -q -n 1 --tb=short` selection passed **262 tests** with 44 pydicom deprecation warnings in 28.66 s. Separate adapter, K11h and safety-link suites passed **85 tests** in 5.30 s. Python 3.9 AST parsing passed for all seven changed Python files. Portability reported 0 violations, Windows readiness reported 0 findings in 276 files, and `check_wp_gate.py --wp V2-170-P0-DECISION-GEOM --base main` returned OK.
- Ordinary one-shot iterables, list clearing and repeated decisions passed. Both constructors rejected the literal, case, fullwidth, Cf and Turkish-I controls. Ordinary numeric `±H` metrics were rejected individually without losing valid candidates. Plain boolean arrays, nested scalar booleans, mixed object arrays and boolean tolerances were rejected. Integer crop metadata and supersampling rejected booleans and floats. LPS boxes rejected boolean coordinates and retained fractional millimetres.
- Each runtime rejected **208/208** invalid-grid calls at entry across 16 inputs and 13 paths, including both augmentation representations, mask unpacking, axial tracing, containment, batch construction and both clearances. Cases included inflated and KJI-swapped spacing, shear, reflection, the spacing floor, booleans and overflow. At 12 non-integral width settings across two directions the center sample hit the axis exactly. An off-axis slab always returned `False / None`. Diameter and wall checks rejected invalid numeric inputs and allowed a zero wall.

| Synthetic grid in mm | Expected and measured height, mm | Expected and measured 120-voxel volume, mm³ | Single and batch clearance, mm |
|---|---:|---:|---:|
| (0.3, 0.3, 0.3) | 4.05 | 3.24 | 1.202 |
| (0.2, 0.2, 1.0) | 13.5 | 4.8 | 4.882 |
| Rotated and translated (0.25, 0.35, 0.5) | 6.75 | 5.25 | 2.262 |

The table uses the same index-space phantom, entry at k=6 and apex at k=14. Height is `13.5*sz` and volume is `120*sx*sy*sz`. Measured values agree within 1e-9. Both pydicom versions round-tripped synthetic Part-10 pixels, shared and per-frame `US`, blank non-synthetic PatientName and uncalibrated intensity. Both writers rejected symlink targets and parents. Injected staging and replace failures preserved the existing file and left no staging directory.

Both local BlueSky bundles (`real_lower`, `real_upper`) passed read-only metadata versus affine checks with maximum absolute spacing error 0 mm, center coordinate round trips, ROI rasterization and rejection of doubled spacing on both runtimes. These were technical grid checks only. No GUI, Windows workstation or clinical validation was performed.
