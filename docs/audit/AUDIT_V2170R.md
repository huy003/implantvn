VERDICT: FAIL

Audited Commit SHA: 52f39bcb

Main Base SHA: f3cdd988

Finding Counts: P0: 5 | P1: 2 | P2: 6 | P3: 0

# AUDIT-V2170R · Decision and geometry re-audit

Hold V2-170 R2. All 12 original examples now meet their expected outcomes. New probes still admit malformed metrics and miss collisions. The counts above cover distinct residual failures in scope, including inherited behavior. Both runtimes reproduced every finding below. All thresholds and distances used for these tests are synthetic.

The audited branch is `team/AUDIT-V2170`. The merge base is `d430d868`. The decision and geometry trees there match `f3cdd988`. I inspected the nine files in `88d26356..52f39bcb` and the prior report separately. I excluded unrelated differences on main. For attribution, I replayed selected probes in fresh Python 3.14 processes using the seven production modules read in memory with `git show` at main, `ee23e862` and R2. No checkout changes were needed.

## Reproduction setup

Run from the worktree root. Each example starts with fresh inputs. All coordinates are CBCT_LPS mm and mask indices are KJI.

```python
import json
import numpy as np
from ivn.decision import Candidate, Constraint, DecisionConfig, ImplantPlan, Objective, decide
from ivn.decision.constraints import filter_feasible
from ivn.decision.model import _is_uncertified_display_metric as guard
from ivn.geom.batch import BatchClearanceEvaluator as Batch
from ivn.geom.dicom_io import Volume
from ivn.geom.geometry import (CroppedMask, CroppedOccupancy, Implant,
    clearance_to_structure, implant_surface_points, width_deficit)
from ivn.geom.grid import LabelMap, validate_voxel_affine

P = ImplantPlan("standard", 4, 10, (0,0,0), (0,0,-1), "none")
C = Constraint("C", "gap", ">=", 2, "synthetic")
O = Objective("cost", "min")
R = "SYNTHETIC-REVIEWER-1"
cfg = DecisionConfig("v", R, [C], [O])
M = "residual_bone_height_display_uncertified_mm"
K = "clearance_drill_canal_effective_mm"
H = 10**400

def fresh(mode="pre"):
    v = Volume(np.zeros((32,)*3, np.float32), np.diag([.3,.3,.3,1.]), (.3,)*3, "SYN")
    a = np.zeros((32,)*3, bool)
    a[20,5:27,5:27] = True
    m = LabelMap(a, v.affine)
    roi = ((0,)*3, (1,)*3 if mode == "lazy" else (32,)*3)
    e = Batch(m, v, roi, structure_name="canal",
              max_edt_voxels=0 if mode == "fallback" else 2_000_000)
    return v, m, e

def pose(z):
    return Implant((4.8,4.8,1.8), (4.8,4.8,z), 1.2)

I = pose(4.2)
def measure(e, i=I, **kw):
    r = e.measure(i, error_budget_mm=0, **kw)
    return r["collision"], r["value_mm"]

def reference(v, m, i=I):
    r = clearance_to_structure(i, m, v, error_budget_mm=0, structure_name="canal")
    return r["collision"], r["value_mm"]
```

## P0 · Decision and collision failures

### P0-1 · Snapshot conversion makes an invalid metric pass a hard constraint

`ivn/decision/model.py:190-225,466-471,498-508`, `ivn/decision/constraints.py:49-61,137-156`, `ivn/decision/engine.py:74-79,96-106`.

```python
class Nested(dict):
    def __deepcopy__(self, memo):
        return 3.0

class Reading(float):
    def __float__(self):
        return 3.0

for x in (Nested(measured=.4), Reading(.4), np.timedelta64(3, "ns")):
    u = Candidate("U", P, {"gap": x, "cost": 1})
    print(u.metrics["gap"], decide([u], cfg).presented,
          [c.id for c in filter_feasible([u], [C])[0]])
```

Both APIs return `["U"]` for all three values. The stored gap becomes 3.0 or 3. The nested mapping has no scalar gap, the float payload is 0.4, and a duration has no meaning as mm. The mapping and float cases were rejected by both APIs on main and R1. R2 newly calls the conversion hooks while copying. The duration case is inherited. Replacing `"gap"` with `K` in both candidate and constraint also admits the mapping and duration through the K10 check. Validate the original scalar type before conversion, exclude temporal dtypes and keep unsupported values invalid across all snapshots.

### P0-2 · An in-place mask edit invalidates the cached distance field

`ivn/geom/batch.py:130-139,166-169,206-240,305-321,398-419`, `ivn/geom/grid.py:209-230`. Inherited on main.

```python
for mode in ("pre", "lazy", "fallback"):
    v, m, e = fresh(mode)
    measure(e)                         # populate the lazy cache
    m.data[15,16,16] = True
    print(mode, measure(e, pose(4.4)), reference(v, m, pose(4.4)))
```

The new voxel starts at z = 4.35, so the apex overlaps it by 0.05 mm. Precomputed and warm lazy return `(False, 1.002)` while the reference, cold lazy and fallback return `(True, 0.0)`. The same discrepancy occurs with a raw boolean array and explicit affine. In a fresh warmed evaluator, `m.data.fill(False)` still gives `(False, 1.202)` for I while the reference raises `GeometryError`. Identity, shape and dtype all survive an in-place edit. The stale distance can skip the live surface test. Invalidate both caches and the empty flag on mask edits, or enforce immutable mask ownership throughout evaluation.

### P0-3 · Samples from another pose or grid can hide a collision

`ivn/geom/batch.py:351-396,398-419,467-474` and `ivn/geom/batch.py:286-321`. Inherited on main.

```python
v, m, e = fresh()
j = pose(5.9)
p = implant_surface_points(j)
q = v.lps_to_index(p)
q[:, 2] -= 5
print(reference(v, m, j))
print(measure(e, j, surface_pts=implant_surface_points(I)))
print(measure(e, j, surface_pts=p, ijk_pts=q))
```

The face at z = 5.85 intersects the apex. Expected collision or explicit input rejection. The reference and fallback give `(True, 0.0)`. Both caches give `(False, 1.202)` with stale surface points and `(False, 1.002)` with mismatched indices. Passing only `ijk_pts=q` gives the latter result too. Shape and finiteness do not establish that the samples belong to the requested pose, step and affine. Bind these inputs together or regenerate them. This is a direct evaluator failure. The ordinary planner constructs corresponding arrays at `ivn/planner.py:1832-1843`.

### P0-4 · Lookalike ASCII names can still gate and rank display values

`ivn/decision/model.py:76-117,170-187,523-531,574-582`. The digit variant also passed on main and R1.

```python
for k in (M.replace("uncertified", "uncertif1ed"), "rbh_dispIay_mm"):
    c = Constraint("C", k, ">=", 2, "synthetic")
    config = DecisionConfig("v", R, [c], [Objective(k, "max")])
    print(guard(k), decide([Candidate("U", P, {k: 7})], config).presented)
```

Both print `False ["U"]`. The first uses digit one for i, the second uppercase I for lowercase L. As in R1, these examples require a matching renamed candidate key. They cannot read the adapter's original `M` by alias. Reject ambiguous spellings of reserved display names or enforce a registry of certified metrics for these rules.

### P0-5 · A visually identical candidate key bypasses the mandatory K10 rule

`ivn/decision/model.py:216-225`, `ivn/decision/engine.py:84-101`.

```python
def test_key(k):
    u = Candidate("U", P, {"gap": 3, "cost": 1, k: .1})
    return decide([u], cfg).presented
assert test_key(K + "\u200b") == ["U"]
from ivn.decision import DecisionError
try:
    test_key(K)
except DecisionError:
    print("canonical K10 DecisionError")
else:
    raise AssertionError()
```

Uppercase `K.upper()`, Cyrillic с replacing c, and combining acute after e also admit U. A plain dictionary suffices. The key is compared against the optional safety registry by exact spelling only. A renamed input is required here. The standard producer emits the canonical key. Reject noncanonical lookalikes of reserved safety keys on ingestion. Preserve the ability to carry the adapter's canonical display-only metadata without using it to gate or rank.

## P1 · Measurement correctness

### P1-1 · Reusing a profile row silently removes a 5 mm deficit

`ivn/geom/geometry.py:59-77,2097-2115`. Regression relative to main, already present in R1.

```python
def rows():
    row = dict(depth_mm=0, width_mm=1, axis_in_bone=True)
    yield row
    row.update(depth_mm=1, width_mm=8)
    yield row

print([(r["depth_mm"], r["deficit_mm"]) for r in width_deficit(rows(), 4, 1)])
```

The required width is 6 mm. Main returns the expected `[(0, 5), (1, 0)]`. R2 returns `[(1, 0), (1, 0)]`. It collects references before reading the rows. The same code trusts `p.get` for the axis flag. A `dict` subclass whose `get` always returns `True` produces `deficit_mm=0.0` even when the exported row says `axis_in_bone=np.bool_(False)` and `width_mm=8`. Validate and copy each plain row as it is yielded.

### P1-2 · Fallback silently changes a valid sampling step

`ivn/geom/batch.py:58-64,353-366,398-416,467-474`, `ivn/geom/geometry.py:1309-1312,1329-1333`. Inherited on main.

```python
for mode in ("pre", "lazy", "fallback"):
    v, m, e = fresh(mode)
    for step in (.5, .05):
        p = implant_surface_points(I, step)
        print(mode, step, measure(e, surface_pts=p, ijk_pts=v.lps_to_index(p),
                                  surface_step_mm=step))
```

Precomputed and lazy give 0.970 and 1.243 mm respectively for the two steps. Fallback gives 1.202 mm both times, even when omitting the two arrays. The caller's step is validated and then lost when the single evaluator resamples at 0.1 mm. Thus changing only the cache budget can flip a synthetic 1 mm cutoff. These three numbers are below the 1.65 mm physical gap. The defect is inconsistent sampling and the resulting decision, with no overestimate of that physical gap shown here. Use the same sampling and bound on every path.

## P2 · Data integrity and error handling

1. **Object arrays share nested state after yielding.** `ivn/decision/model.py:206-207,498-508`, `ivn/decision/constraints.py:137-156`. Set `a=np.empty((), dtype=object)` and `a[()]={"v":[1]}`. In a generator yield `Candidate("S", P, dict(gap=3, cost=9, extra=a))`, then assign `a.item()["v"][0]=8`. After `ok, _ = filter_feasible(generator(), [C])`, `ok[0].metrics["extra"].item()["v"]` is `[8]` instead of `[1]`. Array copy shares the contained dictionary. Normal list/dict nesting was isolated. The array itself was rejected as a scalar gap. Reject object arrays or snapshot their supported contents recursively.

2. **A rejected string subtype breaks JSON export.** `ivn/decision/model.py:208-213,323-326,345,473-477`. Use `s=Candidate("S", P, dict(gap=3, cost=9, extra=np.str_("ok")))`. The candidate is presented. `json.dumps(s.to_dict())` raises `TypeError` because the second snapshot deep-copies the invalid-value sentinel into a different object, defeating the identity test that should emit null. Preserve its identity or normalize once. An ndarray stored as extra metadata also escapes as an ndarray.

3. **Malformed or recast affines escape the domain error contract.** `ivn/geom/grid.py:90-116`, `ivn/geom/batch.py:185-202,356,376`, `ivn/geom/dicom_io.py:84-87`. With `a=np.eye(4).tolist()`, run `a[3].pop()` then `validate_voxel_affine(a)`. NumPy raises raw `ValueError` during the complex check before row validation. Separately, after `v,m,e=fresh()`, set `v.affine=v.affine.astype(object)`. The equal-valued float64 validation copy passes, but `measure(e)` inverts the original array and leaks `UFuncTypeError` on precomputed, warm lazy and fallback. Normalize consistently or raise `GeometryError`.

4. **A huge actual dimension still leaks overflow.** `ivn/geom/geometry.py:140-149,194-195,310-326,438-443,516-523`. Build `x=CroppedMask(np.ones((1,)*3,bool),(0,)*3,(H,3,3),np.eye(4))`. Construction succeeds and `x[:,0,0]` raises raw `OverflowError`. The equivalent `CroppedOccupancy` with float32 data raises raw `ValueError` on `x < H`. Distinguish an impossible dimension from the harmless large length hints fixed in R2. Reject unrepresentable dimensions before slicing or allocating.

5. **Sample dtype checks permit complex coordinates and leak TypeError.** `ivn/geom/batch.py:366-383,337`. With `v,m,e=fresh()` and `p=implant_surface_points(I)`, `measure(e, surface_pts=p+1j)` gives `(False, 1.202)` with a complex-cast warning. Using `p.astype(object)` or `p.astype("U3")` raises raw `TypeError`. Corresponding object/string index arrays fail the same way. Check real numeric dtypes before calling `np.isfinite` and translate invalid inputs to `GeometryError`.

6. **The synthetic DICOM writer swaps pixel values for big-endian input.** `ivn/geom/dicom_write.py:119-121,140,156-158,188-189`. Inherited, scoped to test/phantom generation. Use `frames=np.arange(24,dtype=">i2").reshape(3,2,4)` and positions `[(0,0,.4*k) for k in range(3)]`. Pass them to `write_multiframe_ct` and read the resulting Part-10 pixels with pydicom. The first four values are `[0,256,512,768]` instead of `[0,1,2,3]`. The same holds for `">u2"`, while `"<i2"` round-trips. The audit captured the dataset at `write_dicom` and used `BytesIO` with the writer's pydicom flags. Contiguity preserves the source byte order despite the little-endian transfer syntax. Convert explicitly or reject this input.

## Round-1 replay

These results describe the original reproducers. The new variants above remain open.

| R1 ID | Observed on both runtimes |
|---|---|
| P0-1 | Recursively replacing and clearing every returned dict and list from Constraint, Objective, DecisionConfig and a generated DecisionResult left the originals and repeated decisions unchanged, including rejection reasons, dominance lists and fronts. This tests export isolation. The result object itself remains mutable. |
| P0-2 | Reused source dictionaries and mutation of a yielded candidate's own metrics produced only S in both APIs. Top-level dict subclasses overriding get, iteration or items raised DecisionError at construction and when injected before either API. |
| P0-3 | Constraint and Objective rejected all original display keys and the hash/equality spoof. Candidate rejected subclass keys and retained plain display-only metadata. Mn, Mc, Me, Cf, Lm, separators, Cyrillic с, Greek ι, fullwidth forms and the fi ligature were blocked at the rule boundary. The private guard alone missed `un\u02b0certified` (Lm), but the ASCII rule check stopped it. |
| P0-4 | The original lazy spacing change and translated affine after contact raised GeometryError. All 80 invalid grid mutations were blocked per runtime. See P0-2 above for unchanged grid metadata with edited voxels. |
| P1-1 | Zero-dimensional NumPy sense and operator arrays, NumPy string scalars and str subclasses raised DecisionError. |
| P1-2 | All 200 invalid budget or step calls per runtime raised GeometryError across the batch modes. |
| P1-3 | Python False and NumPy false both yielded null deficit. Both true controls yielded 0 for width 8, diameter 4, wall 1. |
| P1-4 | A 0-D boolean cell in object arrays and lists, all 16 cells wrapped, and recursively boxed booleans all raised GeometryError. |
| P1-5 | Both signs of H failed cleanly for implant length and axis. For a 3³ occupancy with and without a base mask, the four original comparisons selected all 27 voxels and the opposite inequalities selected none. Steps 5e-324 and 1e-15 raised GeometryError in axial height and profiles. |
| P2-1 | Bounded wrappers advertising H via both length methods worked for config, decision, filtering, spacing, crop shape and width rows. |
| P2-2 | Invalid containers for either argument to filter_feasible raised DecisionError, including empty strings, mappings, None, booleans, scalars and wrong element types. |
| P3-1 | The EOF issue is gone. All whitespace checks below exited 0. |

The grid matrix crossed precomputed, cold lazy, warm lazy and forced fallback with LabelMap and raw mask plus explicit affine. Each combination tested ten changes to translation, spacing, joint scale, shape, rank, empty or missing data, mask translation, both translations and a tiny spacing change. Intensity edits and replacement by a same-shape float32 volume preserved both reference and batch geometry, as expected for these mask-based distances. There were 40 positive controls per runtime. For each of the eight combinations, both budget and step rejected −10, both Python and NumPy booleans, a wrapped boolean, NaN, both infinities and both signs of H. Step also rejected 0, 5e-324 and 1e-15.

| Synthetic spacing in mm | Expected / measured height in mm | Expected / measured 120-voxel volume in mm³ | Single / batch clearance in mm |
|---|---:|---:|---:|
| 0.3, 0.3, 0.3 | 4.05 / 4.05 | 3.24 / 3.24 | 1.202 / 1.202 |
| 0.2, 0.2, 1.0 | 13.5 / 13.5 | 4.8 / 4.8 | 4.882 / 4.882 |
| Rotated 0.25, 0.35, 0.5 | 6.75 / 6.75 | 5.25 / 5.25 | 2.262 / 2.262 |

Entry and apex were at k = 6 and 14. The reference height was `13.5*sz`, volume was `120*sx*sy*sz`, and both agreed within 1e-9. The last grid used a z rotation with cosine 0.8 and sine 0.6. All three had origin (12, −8, 5).

## Verification record

- Python 3.14.6 / NumPy 2.5.5 / pydicom 3.0.2 and headless PythonSlicer 3.9.10 / NumPy 1.26.4 / pydicom 2.4.4 both imported `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2170/ivn/__init__.py`. Both parsed all eight touched Python files with `ast.parse(feature_version=(3,9))`.
- The exact requested pytest invocation exited 4 before collection. Neither `tests/contracts/test_de01_model.py` nor `tests/contracts/test_de02_engine.py` exists here. I substituted all existing DE01 and DE02 contracts, keeping DE03 and the other requested suites. The two commands below passed **189 tests in 5.90 s** and **245 tests in 21.45 s** respectively, with 44 pydicom deprecation warnings in the second run. The first selection includes all 46 hotfix tests. Bytecode writing and the pytest cache provider were disabled.
- `scripts/check_portability.py ivn slicer scripts` reported 0 violations. `scripts/check_windows_readiness.py ivn slicer scripts` reported 0 findings across 276 files. `scripts/check_wp_gate.py --wp V2-170-P0-DECISION-GEOM --base main` returned OK. `git diff --check` passed for the worktree, `f3cdd988 52f39bcb`, `f3cdd988...52f39bcb` and `88d26356..52f39bcb`.
- Both runtimes checked local `real_lower` and `real_upper` via `IMPLANTVN_DEMO_BUNDLE_DIR` under `LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1`. Data dimensions matched metadata, maximum absolute spacing discrepancy was 0 mm, center coordinate round trips and local ROI rasterization passed, and doubled spacing was rejected. These were read-only technical checks. There was no GUI, Windows workstation or clinical validation.

```sh
PY=/Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python
export PYTHONDONTWRITEBYTECODE=1 PYTEST_ADDOPTS="-p no:cacheprovider"
"$PY" -m pytest -q -n 2 --tb=short \
  tests/test_v2_170_xa_core_geo6_p0_decision_geom_hotfix.py \
  tests/contracts/test_de01_decision_engine.py tests/contracts/test_de01b_hardening.py \
  tests/contracts/test_de02_knowledge_base.py tests/contracts/test_de02b_hardening.py \
  tests/contracts/test_de03_adapter.py tests/test_safety_link.py tests/test_decision_hardening.py
"$PY" -m pytest -q -n 2 --tb=short tests/geom tests/test_k11h_closing.py
```
