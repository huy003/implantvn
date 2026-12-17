VERDICT: FAIL
Audited Commit SHA: 266ecc93
Main Base SHA: 9bbd2f86
Finding Counts: P0: 1 | P1: 7 | P2: 3 | P3: 1

# AUDIT-V2147 · Independent verification of V2-147

**Block acceptance.** A screw axis lying entirely on the bone surface receives 4.5 mm of purchase. The same scene fails after a rigid motion. The diagnostics wrapper also accepts consistent but fabricated bone measurements. Both failures reproduce on both runtimes. This is a software audit of an estimated, draft-only prototype. No clinical thresholds were selected or validated.

## Scope and execution

- `team/AUDIT-V2147` was clean at `266ecc93ed93a4344d7471732e4d59034124c507`. The requested comparison is against `9bbd2f86fa40509c8018a7da46295353d63b3095`. Their merge base is `6dcec701`. The three-dot diff adds only the four requested files, with no contract edits. The live `main` advanced during the audit. The WP gate passed with `--base main` at both `c4f41d07` and `f3cdd988`, and with `--base 9bbd2f86`.
- The four files are `ivn/gbr_tenting_qc.py`, `slicer/ImplantVN/ImplantVNLib/logic/gbr_tenting_step.py`, `tests/test_v2_147_gbr_tenting_screw_and_membrane_space_qc.py` and `outputs/agent_mailbox/to_claude/V2-147_DONE.md`. Short filenames below refer to these exact paths. The DONE note at lines 12–15 disclosed its skipped cases and pending Slicer run.
- Both `ivn.__file__` and `ivn.gbr_tenting_qc.__file__` resolved under `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2147/ivn/`. Runs used `LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1`, `IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`, the worktree and `slicer/ImplantVN` on the import path, bytecode and pytest caches disabled.

| Check | Result |
|---|---|
| `/Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q -n 1 --tb=short tests/test_v2_147_gbr_tenting_screw_and_membrane_space_qc.py` | Python 3.14.6, NumPy 2.5.5, pytest 9.2.0. **63 passed in 13.33 s**, 0 skipped. |
| `~/Applications/Slicer.app/Contents/bin/PythonSlicer` with serial `pytest.main` on the same file | Python 3.9.10, NumPy 1.26.4. **63 passed in 29.03 s**, 0 skipped. Loaded existing pytest 8.3.5 via `sys.path` from `/private/tmp/audit_v201_probe/pt39` with plugin autoload disabled. No installation. |
| `ast.parse(..., feature_version=(3, 9))` | All three Python files passed. |
| `scripts/check_portability.py ivn slicer scripts` | 0 violations. |
| `scripts/check_windows_readiness.py ivn slicer scripts` | 276 files, 0 findings, advisory only. |
| `scripts/check_wp_gate.py --wp V2-147` | OK for the bases above. The gate checks evidence fields. The paired mesh control below assesses anatomical fidelity separately. |

The numerical findings below were reproduced on **both** interpreters at HEAD. As a separate comparison, loading just `ivn.mesh_ops` and `ivn.mesh_selfint` from `9bbd2f86` in memory on 3.14.6 preserved the grazing, nested, multi-interval, forged-report, long-segment, oblique-cylinder and canopy discrepancies. No merge or checkout was performed.

## Reproduction setup

Use the test module on `sys.path` via `tests/`. All dimensions below are synthetic CBCT_LPS millimetres unless the demo bundles are explicitly named. Every example starts afresh from this setup.

```python
from dataclasses import replace
import numpy as np
import test_v2_147_gbr_tenting_screw_and_membrane_space_qc as t
from ivn.gbr_tenting_qc import (
    TentingScrewSpec as S, GbrObstaclePolylineSpec as O,
    DefectCoverageTargetSpec as D, evaluate_gbr_tenting_qc,
)
from ImplantVNLib.logic.gbr_tenting_step import gbr_tenting_diagnostics as diag

box = t._closed_box_mesh
B = box(-12, 12, -8, 0, -6, 6)
def join(a, b):
    return np.vstack((a[0], b[0])), np.vstack((a[1], b[1] + len(a[0])))

def pair(L=7.5, xs=(-3.5, 3.5), z=0, y=3, h=1.5):
    return tuple(S("S" + str(i+1), (x,y,z), (0,-1,0), L, .75, h, min(y,L/2))
                 for i,x in enumerate(xs))

def run(s=pair(), b=B, dt=(), obs=(), **kw):
    return evaluate_gbr_tenting_qc(s, bone_vertices_lps=b[0], bone_faces=b[1],
        defect_targets=dt, obstacles=obs, thresholds=t._base_thresholds(**kw))
```

For a pose with seed `k`, use `R,T = t._random_se3(k, t_norm=1000.)`, verify the homogeneous matrix with `ivn.frames.assert_rigid`, transform vertices by `V @ R.T + T`, all points by `t._se3_pt(R,T,p)` and axes by `t._se3_vec(R,u)`. Preserve winding, dimensions and thresholds.

## Blocking findings

### P0-1 · Surface contact becomes positive purchase

`ivn/gbr_tenting_qc.py:1098-1121,1167-1202,1255-1269,2657-2668`

Run `run(pair(z=6))`, then repeat at seed 1. Both axes stay on the box's top plane, with no strictly interior segment. **Expected** zero interior purchase or an indeterminate, failed result in both poses. **Actual** at identity both screws measure 4.5 and the report passes. At seed 1 both measure 0 and the report fails. The 4.5 mm change exceeds the declared `1e-11` limit. The solid-angle formula is singular on a face. Its signed zero and rounding determine which side is counted. The condition at line 1199 also ends in `or True`. Classify on-surface intervals explicitly before the winding test and fail closed on ambiguous contact. The transverse shared-edge hit in test 10 does not exercise this case.

### P1-1 · Fabricated bone evidence passes both validators

`ivn/gbr_tenting_qc.py:2196-2226,2294-2296,2371,2397-2412,2475-2484` and `slicer/ImplantVN/ImplantVNLib/logic/gbr_tenting_step.py:469-471,550,579-610,684-718,775-802`

```python
q = run(pair(12.5))
rows = tuple(replace(m, intraosseous_purchase_mm=9.5, apical_overpenetration_mm=0.)
             for m in q.per_screw)
f = replace(q, per_screw=rows, min_intraosseous_purchase_mm=9.5,
            max_apical_overpenetration_mm=0., passed=True, status="PASS", failure_reasons=())
print(q.status, diag(f)["status"], diag(replace(f,n_bone_vertices=3,n_bone_faces=1))["status"])
```

**Expected** retain the 8 mm purchase and 1.5 mm protrusion failure or reject unverifiable evidence. A single triangle cannot enclose bone. **Actual** `FAIL PASS PASS`. No monkeypatch or subclass is needed. A second repro starts with `run(dt=(D("DT1",(0,-9,0),2.),))`. The correct result is occluded and fails. Replace the row with `occluded_by_bone=False`, thickness 12, margin 10 and `covered=True`. Set the corresponding minima to 12 and 10, `all_defects_covered=True`, and the three passing verdict fields as above. Both validators accept that `PASS` too. The wrapper recomputes bone-independent geometry only. Bind results to trusted source geometry and recompute bone-dependent metrics before presenting a verified verdict. Reject impossible topology counts independently.

### P1-2 · Nested outward shells count the inner region as solid

`ivn/gbr_tenting_qc.py:1065-1090,1118-1121`

Use `run(pair(9), join(B,box(-9,9,-7,-1,-4,4)))`. **Expected** reject inconsistent nested orientation or apply the documented parity model, which gives just 1 mm of bone before the inner region. **Actual** `mesh_topology_valid=True`, 6 mm purchase, 0 protrusion, `PASS`. Reversing only the inner faces gives `MESH_TOPOLOGY_INVALID`. Positive component volume and zero surface crossings cannot establish containment. The winding predicate accepts both 4π and 8π. Reject ambiguous nesting before measurement or define and implement cavity semantics.

### P1-3 · Internal voids are charged to the apical tip

`ivn/gbr_tenting_qc.py:2407-2408,2661-2666` and `gbr_tenting_step.py:606-607`

Use `run(pair(9),join(box(-12,12,-2,0,-6,6),box(-12,12,-8,-3,-6,6)))`. The occupied axial intervals are [3,5] and [6,9]. The tip is inside the second block at Y = −6. **Expected** total purchase 5, internal gap 1 and distal protrusion 0. **Actual** purchase 5, apical protrusion 1, `FAIL / APICAL_CORTEX_OVERPENETRATION`. Subtracting total purchase from the post-entry length counts every gap. Measure protrusion from the last exit and track gaps separately, or reject discontinuous support explicitly. Update both conservation checks together.

### P1-4 · Cylinder-to-polyline cancellation hides a crossing

`ivn/gbr_tenting_qc.py:1331-1349,1361-1367,1378-1386,1439-1442,2072-2085`

Use `o=O("OBS","ian_canal",((-9e7,-1,.74),(9e7,-1,.74)),.05)` and `run(obs=(o,),min_obstacle_clearance_mm=.1)`. **Expected** `.74 − .75 − .05 = −.06`, hence `FAIL`. **Actual** `+.20`, `PASS` including diagnostics. Insert the collinear midpoint `(0,-1,.74)` and clearance becomes `−.06000000000000057`. The extreme endpoints are inside the accepted coordinate range. The expanded squared norm loses the small transverse residual. Compute it from a local perpendicular vector and a stable norm.

At ordinary scale, use endpoints `(±90,-1,0)`, radius 1.25 and seed 9. Expected −2 in both poses. Both runtimes change from −2 to −1.9999990463256836, a drift of about `9.54e-7` mm. The verdict remains `FAIL` in this control.

### P1-5 · A screw ID changes the sign of an oblique clearance

`ivn/gbr_tenting_qc.py:1520-1577,1586-1588,1775-1791`

```python
a = S("A",(0,3,0),(0,-1,0),7.5,.75,1.,3.)
b = S("B",(.34140995157241805,1.5975644077192455,1.493371366229666),
      (.6,-.8,0),7.5,.75,1.,2.)
for x in (a, replace(a,screw_id="C")):
    q = run((x,b), min_inter_screw_clearance_mm=.005)
    print(q.min_inter_screw_clearance_mm, q.status)
```

**Expected** +.04 and `PASS` for both. For `n=(cos(1.3),0,sin(1.3))`, the first barrel supports at `(0,1.5,0)+.75n`. The second near rim supports at that point plus `.04n`, proving the distance by parallel support planes. **Actual** `+.03999999999999981 PASS` then `−.006628633770334069 FAIL`. Lexical sorting changes the search basis. The sampled directional overlap is an upper bound on the minimum, and can override a positive distance. Require a certified intersection before assigning negative clearance.

### P1-6 · Adding a lower support reduces the convex canopy

`ivn/gbr_tenting_qc.py:1981-1997,2017-2031,2744-2747`

Use `s=pair(8,(-4,4),y=4)`, `dt=(D("DT1",(0,0,.8),3.),)` and compare `run(s,dt=dt)` with `run(s+(S("S3",(0,2,.5),(0,-1,0),6,.75,1.5,2),),dt=dt)`. **Expected** 4 mm and `PASS` in both. The segment between the two original disk points `(±4,4,.8)` already contains the point at height 4. Adding a lower disk cannot remove it from the convex hull. **Actual** 4 mm `PASS` becomes 2 mm `FAIL / DEFECT_COVERAGE_INSUFFICIENT`. The peripheral code chooses the closest projected support instead of the highest feasible height. Test elevation monotonicity under added supports.

### P1-7 · The demo smoke test substitutes a block and generated obstacles

`tests/test_v2_147_gbr_tenting_screw_and_membrane_space_qc.py:1390-1405,1433-1460,1488-1535,1559-1566,1588-1620`

Test 17 reads the bundles, clips a width, imposes a minimum width and repeats one rectangle at five stations. It generates implant and root lines. The lower canal samples only gate the creation of a line fixed 9.5 mm apically. **Expected** exercise each segmented surface and retain available obstacle geometry for the real-case check. **Actual** both test meshes have 20 vertices, 36 faces and only two distinct lateral and vertical levels. Both yield the same 4.5 mm purchases by construction. The overlong screw is derived from that same block width.

A paired control changed only the bone mesh. Keep the exact two screws, target, obstacle list and thresholds from test 17. Invert the bundle affine to map the four head/tip points to IJK. Use the inclusive floor/ceil bounding box plus three voxels on each side. For `real_lower` select `mandible`, for `real_upper` select `maxilla_skull`. The following reproduces the local mesh substitution with `bundle` and `screws` from the test.

```python
from ivn.mesh_offset import iso_surface
A = bundle.volume_affine_lps
points = [np.asarray(s.head_center_lps) + d*np.asarray(s.axis_head_to_tip_lps)
          for s in screws for d in (0.,s.total_length_mm)]
ijk = np.array([(np.linalg.inv(A) @ np.r_[p,1])[:3] for p in points])
lo = np.floor(ijk.min(axis=0)).astype(int) - 3
hi = np.ceil(ijk.max(axis=0)).astype(int) + 4
key = "mandible" if case_key == "real_lower" else "maxilla_skull"
roi = bundle.masks[key].T[tuple(slice(a,b) for a,b in zip(lo,hi))]
m = iso_surface(.5-np.pad(roi.astype(float),1),1,lo-1,method="marching_tets")
v_bone = m.vertices @ A[:3,:3].T + A[:3,3]
f_bone = m.faces if np.linalg.det(A[:3,:3]) > 0 else m.faces[:,::-1]
```

| Local bundle | Test 17 block | Closed mask ROI, same plan | Diagnostics |
|---|---|---|---|
| `real_lower` | 4.5, 4.5 · PASS | 59,440 faces, topology valid, 4.688261 and 3.409759 mm | FAIL for purchase, protrusion, standoff and coverage |
| `real_upper` | 4.5, 4.5 · PASS | 6,680 faces, topology valid, 0 and 0.227938 mm | FAIL for purchase and standoff |

Both runtimes agree. This control tests sensitivity to the anatomical surface. ROI closure, segmentation quality and the retained synthetic obstacle list limit interpretation. The resulting failures do not establish a clinical diagnosis. Keep the block as a phantom and run a separate mask-based regression with genuine local obstacles where available.

## Other findings

### P2-1 · Gabriel sphere tolerance removes an 8 mm edge

`ivn/gbr_tenting_qc.py:1844-1861,2179-2182`

Append `S("S3",(0,3,4.000000001),(0,-1,0),7.5,.75,1.5,3)` to `pair(xs=(-4,4))` and set `max_inter_screw_span_mm=7`. **Expected** the third point is outside the diameter-8 sphere, so the Gabriel edge is 8 and exceeds 7. **Actual** `5.656854250199487 PASS`. Z = 4 gives the correct right-angle exclusion, and Z = 4.0000001 restores `8 FAIL`. The squared-distance tolerance expands the closed ball. Near a tie, use a robust sign predicate or report uncertainty if the decision depends on this edge.

### P2-2 · Endpoint snapping and small positive minima weaken boundary checks

`ivn/gbr_tenting_qc.py:131-132,1234-1245,2146-2153,2662-2675` and `gbr_tenting_step.py:229-234`

- `run(pair(11+5e-9),max_apical_overpenetration_mm=0.)` should fail because `5e-9` exceeds the documented `1e-9` tolerance at zero. It reports purchase `8.000000005`, protrusion 0 and `PASS`. Endpoint snapping uses length-scaled `1.1e-8` before the threshold comparison.
- `run(pair(2),min_intraosseous_purchase_mm=1e-10)` stops 1 mm short of bone. Expected failure or rejection of a minimum too small to enforce. Actual purchase 0 and `PASS`. The absolute floor of the tolerance cancels the positive minimum. Preserve the zero-purchase failure independently of numerical tolerance.

### P2-3 · Shaft clearances omit the head envelope

`ivn/gbr_tenting_qc.py:1590-1597,1925,2072-2079,2091-2096` and `gbr_tenting_step.py:794-816`

`run(pair(xs=(-2,2),h=2.5))` returns clearance 2.5 and `PASS` while coplanar head disks overlap by 1 mm. With the default pair, `O("OBS","ian_canal",((-2.2,3,-1),(-2.2,3,1)),.1)` and `min_obstacle_clearance_mm=.4`, diagnostics report .45 and `PASS` although the line cuts the first head disk. The shaft-only answers agree with the cylinder model in test 1. The scope limitation is absent from the output. Label the metrics as shaft-only and distinguish unassessed head collisions, or add separate head checks.

### P3-1 · Whitespace check

`tests/test_v2_147_gbr_tenting_screw_and_membrane_space_qc.py:1779`. `git diff 9bbd2f86...HEAD --check` should exit 0. It exits 2 with `new blank line at EOF`.

## Verified controls and limits

- Both suites passed the two-screw control (purchase 4.5, shaft clearance 5.5, span 7, canal clearance 3.25, thickness 3), sloped triangle (3.96), collinear ridge (6), flat-tip clearance (2.5), six midpoint obstacle crossings, normal occlusion, unwelded STL soup, inverted/open/pinched/self-intersecting meshes and the supplied 16 rigid poses. Independently, all 24 permutations of a 6 mm square gave span 6.
- Axes scaled by `1e200` and `1e-320` both preserved 4.5 mm purchase. Obstacle segment lengths 0, `1e-320` and `1e-9` were rejected. The next representable length above `1e-9` was accepted. A 4.5 mm purchase passed at the next higher float and at `4.5+4e-9`, failed at `4.5+5e-9`. All eight clinical threshold fields are required. No vendor or clinical fallback was found in the production thresholds.
- The supplied subclass, descriptor, `EvilStr`, simple verdict edit, monkeypatch, PHI/DICOM/F06 and clean-label controls passed. Independently, all 47 canonical DICOM identifiers surrounded by synthetic markers were rejected in `case_tag` without echo. `Hàm dưới: răng 46` round-tripped. An injected `Ｓ1` alongside `S1` was rejected even with the class validator, public guard identifier function and `json.dumps` patched. The attached `ReviewGraph` artifacts and log stayed equal to their deep copies. Both modules import the canonical guard. No legacy orthodontic branding was found.
- Evidence is limited to the requested suite, independent probes and local headless demo checks. No GUI, Windows workstation, full repository suite or clinical validation was performed. No source, test, script, mailbox or demo files were changed.
