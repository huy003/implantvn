VERDICT: FAIL
Audited Commit SHA: f3cdd988
Finding Counts: P0: 8 | P1: 6 | P2: 2 | P3: 0

# XA-VERIFY-MAIN-W16 · Independent post-merge verification

**Hold release.** Both interpreters reproduce all three reported false passes. The planner can also present an overlapping implant pair. Rebuilding a rejected plan from the same pose, canal mask and catalog review can turn two witnessed canal collisions into positive clearances. Preserve the original rejection until the complete implant geometry is available throughout the decision path.

## Scope and interpretation

- Verified `git rev-parse --short HEAD` and local `main` at `f3cdd988`, full HEAD `f3cdd9888a3a3033f3d4f23c026deacca51b04f8` on `team/XA-VERIFY-MAIN-W16`. The checkout was clean before this report.
- First-parent merges inspected were V2-112 `983516ea`, V2-115 `db46219b`, V2-116 `9bbd2f86`, V2-133 `d2fff308`, V2-135 `d430d868`, #127 V2-168 `c4f41d07` and #128 V2-154 `f3cdd988`. The wall example concerns **crestal platform depth**. Guide flange undercut is a separate V2-115 defect. Findings apply to this snapshot, including integration boundaries. Some affected lines predate their merges.
- Both `/Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python` (3.14.6, NumPy 2.5.5) and `~/Applications/Slicer.app/Contents/bin/PythonSlicer` (3.9.10, NumPy 1.26.4) resolved `ivn.__file__` to `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/XA-VERIFY-MAIN-W16/ivn/__init__.py`. Verified `ImplantVNLib` under the same root. Used `LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1`, `PYTHONPATH=.:slicer/ImplantVN`, bytecode disabled and `IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`.
- **Both** below means the reported behavior occurred independently on both runtimes. P0 denotes an unsafe positive QC or decision, or a wrong solid supplied to CAD. P1 denotes consequential geometry, identity or evidence failures. P2 denotes bounded or precision-sensitive behavior. Counts group symptoms sharing one fix. All limits are synthetic inputs. No clinical threshold or approval is implied.
- The executable appendix provides the minimal fixtures and calls. Pose 0 is identity. Poses 1–8 rotate by rotation vector `i × (0.19, −0.36, 0.27)` radians and translate by `(600,0,800)` mm. Transform points, axes and voxel affines together, keeping voxel indices fixed. Scalar checks have no pose dependence.

## P0 · Blockers

### P0-01 · V2-116 · Enclosed key reports free space

`ivn/drill_key_qc.py:1281-1335,1408-1430,1444-1457` and `slicer/ImplantVN/ImplantVNLib/logic/drill_key_step.py:276-297,319-335`

The radius-3 key occupies z = 9…11 inside the outward closed box [−4,4]² × [8,12]. A 4 mm stop makes the head start at z = 15. **Expected** collision for the key with non-positive clearance, separate from the clear head. **Both** returned `PASS`, key +1 mm, head +3 mm and passing diagnostics in 9/9 poses. With no stop and box [−6,6]² × [8,45], both envelopes are contained and both reported +1 mm at identity. Moving the latter box 5 mm in x produced `FAIL`.

The minimum cylinder signed distance over the tooth boundary measures the gap to an enclosing surface. It misses overlap of the solid interiors. **Fix** by testing containment for closed components whenever the boundaries are disjoint. Carry the overlap witness into validation and diagnostics. Keep open-surface evidence explicitly scoped.

### P0-02 · V2-133 · Zero arc coverage passes a circumferential test

`ivn/crestal_depth_qc.py:518-556,631-640,652-680,1535-1557,1997-2003,2095-2104` and `slicer/ImplantVN/ImplantVNLib/logic/crestal_depth_step.py:319-344,382-398`

A vertical quad at y = 0, x = ±10, z = 0.5…1.5 intersects the radius-2 perimeter at two azimuths of zero arc length. **Expected** `UNKNOWN` with no circumferential mean, unless a witnessed local violation already requires `FAIL`. **Both** reported two triangles, coverage 0.0, mean 1.0 mm, `PASS` and passing diagnostics in 9/9 poses. Moving it to y = 4 returned `UNKNOWN`.

The fallback averages vertical hits and only zero triangle count blocks a pass. **Fix** by testing arc coverage separately from hits, retaining local failures, and requiring sufficient evidence for the claimed 360° measurement in the evaluator, result validator and Slicer mirror.

### P0-03 · V2-112 · Short sequence certifies an unmeasured apex

`ivn/drill_sequence_qc.py:465-485,661-665,694-718,739-742` and `slicer/ImplantVN/ImplantVNLib/logic/drill_sequence_qc_step.py:570-571,597-625,664-665`

One non-countersink step of diameter 3.8 and depth 0.5 on a 4 × 10 mm plan leaves 9.5 mm unprepared. **Expected** incomplete or unknown depth and no certification of diameter at the intended apical station. **Both** returned `PASS`, `target_depth_passed=True`, `final_diameter_passed=True`, final diameter 3.8, no reasons and passing diagnostics. At zero permitted overdrill the 10.0 control passed and 10.01 failed.

The depth test checks only the ceiling. The apical slab ends at the deepest supplied step. **Fix** by requiring the planned body target or an explicit kit-defined minimum reach, including that station in the slab grid, and checking the non-countersink diameter there. If only overdrill is known, report the upper-bound check separately. Mirror the same rule in Slicer.

### P0-04 · V2-115 · Short flange misses an interior undercut

`ivn/mucosa_guide_qc.py:1885-1911,1923-1952,1976-2015,2427-2441` and `slicer/ImplantVN/ImplantVNLib/logic/mucosa_guide_step.py:398-428`

Use the existing trapezoid and saddle fixtures. The support extends to y = ±20 and tapers from half-width 10 at z = 0 to 8 at z = −5. The flange spans y = ±4 down to z = −4. At y = 0, the lateral overhang is 10 − 8.4 = **1.6 mm**, above the supplied 0.5 mm limit. **Both** reported 0.0 mm, 160 mm² bearing area and `PASS` in core and diagnostics for 9/9 poses. Extending only the guide half-span to 21 yielded 1.6 mm and `FAIL` at identity. With bottom z = −5 and half-span 4, both returned 0 and `PASS` in eight poses but 2 and `FAIL` in pose 7.

The lateral search samples support edges and vertices and can skip the entire portion flanked by the guide. **Fix** by clipping the support domain to the actual flange footprint and height range, including intersections created by guide endpoints, then bounding the maximum over all remaining pieces. Remove the 16-height truncation or fail closed when completeness cannot be established.

### P0-05 · #127 · Straight collar on a tapered implant disappears from pair testing

`ivn/planner.py:2143-2179,2863-2877`, `ivn/safety_link.py:444-464` and `ivn/catalog_select.py:500-516`

The 4 → 2 mm, length-10 implant retains diameter 4 through depth 2. A parallel diameter-4 cylinder starts at that depth, 3.9 mm away. Radius sum 4 implies **0.1 mm overlap** and positive-volume intersection just below the junction. **Expected** overlap, distance zero and rejection. **Both** returned `pair_overlap=False`, 0.099503719 mm separation, zero violations and one presented candidate under the appendix constraints in 9/9 poses.

The extra solids are built only for platforms wider than the body. The full-length taper used instead has radius 1.8 at depth 2. **Fix** by testing the actual collar and offset body for every nonzero collar, including equal or narrower platforms. Use the same profile as the catalog mesh or a proven conservative enclosure.

### P0-06 · #127 · A changed platform passes saved-plan review

`ivn/catalog.py:436-453,489-491,582-601`, `ivn/catalog_select.py:537-546` and `ivn/planner.py:1258-1285`

The saved schema-11 record specifies an 8 mm platform, 2 mm collar, 4 mm body, 3 mm apex and 10 mm length. Change only platform diameter to 4 under the same reference and version. **Expected** a recorded mismatch and blocked review. **Both** gave `differences=()` and `require_match()` succeeded. The reviewed profile radius at z = 0 is 2 instead of 4. With the canal fixture below, the 4 mm replacement reports no path hit and +0.75 mm. The 8 mm geometry witnesses collision. The review accepted the mismatch in all nine poses.

**Fix** by persisting and comparing platform, collar and dome dimensions with normalized aliases, carrying them into `ReviewedImplant` and `from_entry`, and blocking a match when required geometry is missing. A matching reference and body diameter cannot establish identity of the solid.

### P0-07 · #127 · Rebuilding a candidate reverses a canal rejection

`ivn/planner.py:2514-2536,2804-2813,2863-2884`, `ivn/decision/adapter.py:592-623,781-790` and `ivn/safety_link.py:230-236,355-366`

This test uses **matching** 8 mm records. At depth 0.5 the collar radius is 3.5. Both a mask voxel center and a path centerline are at radial distance 3.0. **Expected** both contacts preserved or replay blocked for missing geometry. **Both** gave the results below in pose 0. The decision reversal persisted through 9/9 poses.

| Route | Mask hit / mm | Path hit / mm | Combined effective mm | Presented |
|---|---|---|---|---|
| `plan_with_diagnostics` | true / 0 | true / −1.208619 | −1.208619 | 0 |
| `build_candidate` on the returned plan | false / +0.496 | false / +0.750 | +0.496 | 1 |

The returned plan carries body diameter and reference. Replay constructs a body cylinder and bypasses the planner's supplemental collar measurement. **Fix** by binding the resolved profile to the plan and sharing the same solid, mask and path evaluation on replay. Reject stale or incomplete geometry. Test parity of decisions as well as raw metrics.

### P0-08 · #128 · Same-name IOS replacement returns CAD in the old frame

`slicer/ImplantVN/ImplantVNLib/logic/ios_close_step.py:197-219,226-248`

Close a valid open scan, replace the source with another valid open scan of the same name translated by (600,0,800), and request CAD again. **Expected** a rebuilt closure in the new frame or an unavailable result. **Both** returned the identical cached object with a **1,000 mm** error at the preserved first vertex. The first closure was `ESTIMATED`. Validation checks the new source but retrieves the old closure by name.

**Fix** by binding the cached closure and report to source geometry, case, frame or transform revision and closure settings. Invalidate both on any change and revalidate before reuse. Clear stale entries when closure is no longer needed.

## P1 · Geometry and evidence integrity

### P1-01 · #128 · Midline gap switches quadrants

`slicer/ImplantVN/ImplantVNLib/logic/real_fdi.py:280-291,298-306`

A mirrored horseshoe with a single centered gap has equal evidence on each side. Rotate the affine and anatomical axes together. The gap stays 7.2 mm wide, 0.0 mm from the midline. **Expected** an ambiguous result with no assigned side. Every call instead gave `ok=True` and `ambiguous=False`.

| Yaw at 1,000 mm translation | 3.14.6 | PythonSlicer 3.9.10 |
|---|---|---|
| 0° | 31 | 31 |
| 65° | 41 | 31 |
| 225° | 31 | 41 |

The sign of a near-zero arc difference chooses laterality. **Fix** by marking a gap spanning the midline or unresolved within the bin uncertainty ambiguous. Require a stable side before assigning a quadrant, including with explicit anatomical directions.

### P1-02 · #127 · PHI markers and F06 claims pass the commercial gate

`ivn/catalog.py:746-755,870-906,963-970,1662-1682,1718-1722` and `ivn/phi_f06_guard.py:379-388,391-494`

Change only `source_note` in the valid synthetic commercial fixture. **Expected** reject the prohibited marker or claim without echo. **Both** returned `READY_FOR_L6`, `phi_detected=False` and `clinic_unlock_allowed=True` for each of `PatientID TEST`, `AccessionNumber TEST`, `Bone density 850 HU` and `Misch D2`. The shared guard rejected the first two as PHI markers and the latter two as F06 density claims. `PatientID=TEST` correctly blocked unlock. No real identifiers were used.

The marker pattern requires a colon or equals sign and this gate lacks the shared density check. **Fix** by applying canonical marker and density validation to free text and identifiers before unlock, using separate reason codes and redacting values. Test whitespace and punctuation variants against the public entry point.

### P1-03 · V2-133 · Diagnostics pool unrelated cases

`slicer/ImplantVN/ImplantVNLib/logic/crestal_depth_step.py:400-406,446-448,473-483,513-538`

Pass valid flat-crest results for `CASE-A/R46` and `CASE-B/R47` under `case_tag="CASE-A"`. **Expected** reject the mixture or partition by case. **Both** gave overall `PASS` with two passing sites in 9/9 poses. The code checks duplicate sites but never binds the row case identities to one case. **Fix** by requiring a single canonical case identity before aggregating. Keep display tags separate from that identity.

### P1-04 · #128 · MRML bridge accepts a sheared voxel grid

`slicer/ImplantVN/ImplantVNLib/logic/mrml_bridge.py:41-64,74-87,222-228` versus `ivn/geom/grid.py:54-72`

Use unit spacing matrix with `H[0,1]=0.5` before the rigid pose. The normalized i/j dot product is 0.4472. **Expected** reject the non-orthogonal grid consistently. **Both** accepted it in both IJK conversion directions at 9/9 poses while `validate_voxel_affine` raised `GeometryError` every time. Determinant positivity does not establish orthogonality. **Fix** by reusing canonical voxel-affine validation after strict input-type checks. Preserve legitimate anisotropic spacing.

### P1-05 · #128 · Ambiguous segmentation evidence survives verified hashes

`slicer/ImplantVN/ImplantVNLib/logic/real_segmentation.py:225-235,399-420`

Load a synthetic hash-consistent 2³ mask bundle. Prefix the metadata with `"review_status":"rejected"` before the existing `"review_status":"draft_ai"`. Separately use `"runtime_seconds":1e999`. **Expected** reject both before attaching evidence. **Both** loaded the first as `draft_ai` and the second with infinite runtime. A literal `NaN` was rejected. This demonstrates ambiguous input acceptance, without any artifact approval.

**Fix** by rejecting duplicate keys recursively and using a finite `parse_float` in addition to `parse_constant` for all metadata and manifests. Verify that the returned evidence serializes with `allow_nan=False`.

### P1-06 · V2-135 · Smoothing silently inverts one closed component

`ivn/mesh_ops.py:898-921,925-935`

Smooth the unit tetrahedron next to a fixed, disjoint 2 mm cube for one uniform iteration with λ = 0.8 and μ = −0.85, accepted by the parameter checks. On the tetrahedron the scale about the centroid is `(1−4λ/3)(1−4μ/3) = −0.142222…`. Face normal dot products stay positive because both edge vectors reverse. **Expected** reject the sign change as for the tetrahedron alone. **Both** returned a component volume of −0.000479459 mm³ from +1/6, with total volume still +7.99952054 mm³, in 9/9 poses. The isolated control raised `MeshOpsError`.

**Fix** by tracking each closed component's signed volume independently at each iteration, including when another component is open, and rejecting collapse or sign reversal.

## P2 · Precision and reproducibility

### P2-01 · V2-135 · Strict STL quantization merges disconnected solids

`ivn/mesh_io.py:1105-1126,1153-1182,1332`

Place two 2 mm cubes 0.00002 mm apart along x. **Expected** strict conversion to preserve topology or refuse the conversion. **Both** accepted the conversion. Welding the actual float32 triangle coordinates at identity gives 16 vertices, zero nonmanifold edges and a closed manifold. At translation (600,0,800) the result has 12 vertices and five nonmanifold edges. Individual triangles and component volume signs survive. **Fix** by checking the welded quantized output for new identifications, coincident faces and topology changes. Recommend a higher-precision format when needed. This is a sub-float32-resolution fixture.

### P2-02 · #127 · Rigid motion changes a sampled clearance decision

`ivn/planner.py:2510-2513,2528-2536` and `ivn/geom/geometry.py:794-813,819-839`

Reuse P0-06 with a 4 mm platform, but compare the same current geometry across poses. With synthetic combined minimum 0.392 mm, **both** presented the candidate at identity (0.394) and rejected it at pose 1 (0.389). The path stayed at 0.75 mm. **Expected** invariant decisions when the complete grid and anatomy move together. The ring basis uses a fixed world axis. This measures sampling-dependent variation of a conservative bound, without establishing an actual collision. **Fix** by anchoring the sampling basis to the voxel or prosthetic frame and stabilizing sampling counts at exact multiples, or refining unresolved boundary cases without relaxing the threshold.

## Local bundle checks

Both interpreters loaded the two local BlueSky demos. Results below matched to the precision shown. Sample controls used real anatomy with constructed test placements, offsets and limits. No patient data, meshes, images or raw samples are included.

| Read-only probe | real_lower | real_upper |
|---|---|---|
| Volume shape k,j,i and masks | 450 × 550 × 550, 5 | 262 × 394 × 394, 5 |
| V2-116 posterior IOS patch, clear key / head, colliding key in mm | +5.927153 / +4.024729, −1 | +7.059484 / +5.086255, −1 |
| V2-115 clean IOS patch with 0.20 mm offset, bearing area and undercut | PASS, 100.275766 mm², 0 mm | PASS, 97.788803 mm², 0 mm |
| V2-133 crest projection with constructed mucosa, coverage and depth extrema | FAIL, 0.907878, −1.680313…7.198267 mm | FAIL, 1.000000, −5.488831…7.161964 mm |
| V2-168 extreme mask voxel, 8 mm collar versus 4 mm body | Canal hit 0 vs clear 1.533 mm | Root proxy hit 0 vs clear 1.273 mm |
| V2-154 FDI suggestion at poses 0–3, superior axis transformed | 47 throughout | 25 throughout |
| V2-135 and V2-154 posterior patch, original and pose 1 | Open, 34,669 faces, no nonmanifold edges | Open, 24,102 faces, no nonmanifold edges |
| Strict float32 conversion in memory, original / pose 1 | Accepted / correctly refused one collapsed triangle | Accepted / accepted |

- V2-116 used `run_single_real_case_smoke` in `tests/test_v2_116_guided_mouth_opening_and_drill_key_qc.py:1219-1354`, including diagnostic and ReviewGraph checks. Maximum clearance drift was below 3.1e−14 mm. V2-115 used the extraction and offset in `tests/test_v2_115_mucosa_guide_seating_and_flange_undercut_qc.py:1271-1435` at poses 0 and 1.
- The V2-133 smoke assertions in `tests/test_v2_133_crestal_platform_depth_and_soft_tissue_qc.py:1260-1376` passed, including invariant failure reasons and drift below 1e−11 mm. The two QC verdicts in the table reflect the fixture limits. The collar controls used the construction in `tests/test_v2_168_astra_p0_planner_catalog_hotfix.py:957-1042`. V2-112 has no spatial input. Both 0.5 and 10 mm sequences passed under both bundle tags.
- The affine bridge round trip was exact on both real grids. Maximum point round-trip error was below 3.5e−13 mm. Both runtimes rejected reflection, scale and a cost option missing approval. `graft_units` returned 1 at 0.5 and 2 at the exact rational 0.5 + 10⁻¹⁰⁰.
- Verification level is targeted synthetic and local module testing, including headless PythonSlicer. No full pytest, live GUI/MRML scene, Windows workstation or clinician acceptance run. No approval, export, code changes, commit, merge or push.

## Executable synthetic repros

Run the Python block below with either interpreter from the audited root, using the environment above. The block imports the production APIs and reads only named fixture functions from the checkout so PythonSlicer needs no pytest installation. Catalog and segmentation file reads use in-memory synthetic bytes. All validation, hashing and measurement code runs unchanged. The prints show observed behavior, including failures.

```python
import ast, hashlib, io, json, math, os, sys
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import ivn, ivn.frames as fr, ImplantVNLib
from ivn.drill_key_qc import *
from ivn.drill_sequence_qc import *
from ivn.crestal_depth_qc import *
from ivn.mucosa_guide_qc import *
from ImplantVNLib.logic.drill_key_step import guided_mouth_opening_and_key_diagnostics as DK
from ImplantVNLib.logic.crestal_depth_step import crestal_platform_depth_diagnostics as DC
from ImplantVNLib.logic.drill_sequence_qc_step import guided_osteotomy_sequence_diagnostics as DS
from ImplantVNLib.logic.mucosa_guide_step import mucosa_guide_seating_diagnostics as DG
from ImplantVNLib.logic import real_fdi, ios_close_step as st, mrml_bridge as mb, real_segmentation as rs
from ImplantVNLib.logic.demo_case import MeshData
from ivn.mesh_ops import taubin_smooth, mesh_topology_report
from ivn.mesh_io import _validate_and_quantize_stl_float32
from ivn.geom.grid import validate_voxel_affine, GeometryError
from ivn.catalog import validate_commercial_catalog_bundle
from ivn.phi_f06_guard import validate_clean_identifier, PhiF06GuardError
from ivn.planner import *
from ivn.catalog import CatalogItem, review_catalog
from ivn.catalog_select import ParametricImplantSpec
from ivn.geom.grid import LabelMap
from ivn.geom.dicom_io import Volume
from ivn.decision import Constraint,DecisionConfig,Objective,decide
from ivn.safety_link import SafetyLinkConfig,CanalSafetyConfig,PairSafetyConfig
from ivn.multi_implant import ImplantSolid
from ivn.canal import CanalPath
REVIEWER='SYNTHETIC-REVIEWER-1'
from ivn.decision.adapter import build_candidate, AdapterMeasurementConfig
root=Path('/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/XA-VERIFY-MAIN-W16')
assert Path.cwd()==root
for mod in (ivn,ImplantVNLib):
    assert Path(mod.__file__).resolve().is_relative_to(root)
print(sys.version.split()[0],ivn.__file__)
def helpers(n,*names):
    path=next(Path('tests').glob('test_v2_%s_*.py'%n)) if n else Path('tests/test_ios_close.py')
    src=path.read_text(encoding='utf-8')
    for node in ast.parse(src).body:
        if isinstance(node,ast.FunctionDef) and node.name in names:
            body='\n'.join(src.splitlines()[node.lineno-1:node.end_lineno])
            exec('from __future__ import annotations\n'+body,globals())
helpers(0,'hemisphere')
helpers(115,'_trapezoid_ridge_mesh','_saddle_guide_mesh','_default_thresholds')
helpers(125,'_make_volume','_line_mask','_bone_mask','_make_p','_decide_single')
helpers(135,'_unit_tet')
helpers(139,'_valid_commercial_bundle')
helpers(154,'_make_horseshoe_mask')
def poses():
    for i in range(9):
        A=np.eye(4)
        if i:
            A[:3,:3]=Rotation.from_rotvec(np.array([.19,-.36,.27])*i).as_matrix()
            A[:3,3]=[600,0,800]
        fr.assert_rigid(A)
        yield A[:3,:3],A[:3,3]
F=np.array([[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],[2,3,7],[2,7,6],[0,4,7],[0,7,3],[1,2,6],[1,6,5]])
def box(x,y,l,h):
    return np.array([[a,b,z] for z in (l,h) for a,b in ((-x,-y),(x,-y),(x,y),(-x,y))],float)
Q=np.array([[0,1,2],[0,2,3]])

for depth in (.5,10.,10.01):
    d=evaluate_guided_osteotomy_sequence_qc(
        [OsteotomyDrillStep(1,'FINAL-38',3.8,depth,4.,500.,True,.12)],
        planned_implant_diameter_mm=4.,planned_implant_length_mm=10.,
        max_apical_overdrill_allowance_mm=0.,
        thresholds=OsteotomySequenceThresholds(.8,.5,.2,.05,.25,.1,1200.,True))
    print('112',depth,d.status,d.target_depth_passed,d.final_diameter_passed,DS([d])['passed'])
tv,tf=_unit_tet()
for i,(r,t) in enumerate(poses()):
    move=lambda v:v@r.T+t
    ax=tuple((-r[:,2]).tolist())
    for stop,v in [(4.,box(4,4,8,12)),(0.,box(6,6,8,45)),(0.,box(6,6,8,45)+[5,0,0])]:
        k=GuidedHandpieceStackSpec('R46',tuple(t.tolist()),ax,9,4,2,3,20,13,5,stop)
        q=evaluate_guided_mouth_opening_and_key_qc(k,thresholds=MouthOpeningClearanceThresholds(48,2,.5,15),
            adjacent_teeth_vertices_lps=move(v),adjacent_teeth_faces=F,key_approach_dir_lps=ax)
        print(i,'116',q.status,q.drill_key_min_clearance_mm,q.handpiece_min_clearance_mm,DK([q])['passed'])
    def crest(v,site='R46',case='CASE-A'):
        spec=CrestalPlatformSpec(site,tuple(t.tolist()),ax,2.)
        return evaluate_crestal_platform_depth_qc(spec,move(v),Q,case_id=case,
            thresholds=CrestalDepthThresholds(0,2.5,0,1.5,2.5,1.8))
    w=np.array([[-10,0,.5],[10,0,.5],[10,0,1.5],[-10,0,1.5]])
    c=crest(w)
    flat=box(5,5,1,2)[:4]
    mix=DC([crest(flat),crest(flat,'R47','CASE-B')],case_tag='CASE-A')
    print(i,'133',c.status,c.n_crest_triangles_hit,c.perimeter_coverage_fraction,
          c.mean_subcrestal_depth_mm,DC([c])['passed'],crest(w+[0,4,0]).status,mix['n_passed'])
    v,f=_trapezoid_ridge_mesh(10.,8.,20.,0.,-5.)
    for y,h in [(4.,-4.),(4.,-5.),(21.,-4.)]:
        vg,fg=_saddle_guide_mesh(10.3,11.,y,.2,2.,h,h)
        q=evaluate_mucosa_guide_seating_qc(move(vg),fg,move(v),f,r[:,2],thresholds=_default_thresholds())
        print(i,'115',y,h,q.max_flange_undercut_depth_mm,q.status,DG(q)['passed'])
    v=np.vstack([box(1,1,0,2),tv+[5,0,0]])
    s=taubin_smooth(move(v),np.vstack([F,tf+8]),iterations=1,lam=.8,mu=-.85,fixed_vertices=list(range(8)))
    print(i,'135',s.volume_after,mesh_topology_report(s.vertices[8:],tf).signed_volume)
    H=np.eye(4)
    H[0,1]=.5
    H[:3,:3]=r@H[:3,:3]
    H[:3,3]=t
    assert np.allclose(mb.ijk_ras_to_ijk_lps(mb.ijk_lps_to_ijk_ras(H)),H)
    try: validate_voxel_affine(H)
    except GeometryError: print(i,'bridge accepted shear, grid rejected')

base=dict(units='mm',catalog_version='1')
common=dict(component='implant',diameter_mm=4.,apex_diameter_mm=3.,length_mm=10.,collar_height_mm=2.)
saved=dict(base,schema_version=11,components=[dict(common,catalog_ref='R',platform_diameter_mm=8.)])
def lower(key,minimum):
    return Constraint(key,key,'>=',minimum,source='f')
def clear(key):
    return Constraint(key,key,'==',False,source='f')
for i,(r,t) in enumerate(poses()):
    point=lambda x:tuple((r@np.array(x)+t).tolist())
    aff=np.eye(4)
    aff[:3,:3]=r*.25
    aff[:3,3]=t
    axis,bl=tuple(r[:,2].tolist()),tuple(r[:,0].tolist())
    vol=_make_volume(aff)
    def plan(it,s,lm=None):
        p=_make_p(vol=vol,platform_lps=point([10,10,5]),axis_lps=axis,bl_dir_lps=bl,
                  catalog=(it,),safety=s,mandibular_canal=lm)
        return plan_with_diagnostics(p).candidates[0]
    it=CatalogItem('M','X','R',4.,10.,'standard','P',apex_diameter_mm=2.,
                   platform_diameter_mm=4.,collar_height_mm=2.)
    nb=ImplantSolid.cylinder('N',point([13.9,10,7]),axis,6.,4.)
    c=plan(it,SafetyLinkConfig(pairs=PairSafetyConfig((nb,),min_surface_distance_mm=.05,max_axis_angle_deg=15.)))
    k='pair_min_surface_distance_mm'
    rules=[clear('pair_overlap'),lower(k,.05),Constraint('count','pair_violation_count','==',0,source='f')]
    print(i,'pair',c.metrics['pair_overlap'],c.metrics[k],len(_decide_single(c,rules,k).presented))
    lm=_line_mask(vol,13.,5.5)
    path=CanalPath([point([13.,5.,5.5]),point([13.,15.,5.5])],.25)
    for diam in (4.,8.):
        cat=dict(base,items=[dict(common,ref='R',platform_diameter_mm=diam)])
        rev=review_catalog(saved,cat)
        rev.require_match()
        s=SafetyLinkConfig(canal=CanalSafetyConfig(path,None),catalog_review=rev)
        it=CatalogItem('M','X','R',4.,10.,'standard','P',apex_diameter_mm=3.,
                       platform_diameter_mm=diam,collar_height_mm=2.)
        c=plan(it,s,lm)
        keys=('collision_canal','clearance_canal_mm','collision_canal_path',
              'clearance_canal_path_mm','clearance_canal_path_effective_mm','clearance_canal_min_effective_mm')
        ca=build_candidate('replay',c.plan,vol,{'mandibular_canal':lm},metric_names=keys,
            config=AdapterMeasurementConfig(0.,1.,bl,(0.,5.,10.)),safety=s)
        rules=[clear(keys[0]),clear(keys[2]),lower(keys[3],.25),lower(keys[4],.25),
               lower(keys[5],.392 if diam==4. else .25)]
        print(i,'review',diam,rev.differences,ParametricImplantSpec.from_entry(rev.implants[0]).radius_at_depth(0.))
        for x in (c,ca):
            print(i,'canal',diam,tuple(x.metrics[k] for k in keys),len(_decide_single(x,rules,keys[-1]).presented))
v,f=hemisphere()
b=SimpleNamespace(meshes=[MeshData('ios',v,f)],cad_meshes={},meta={})
c=st.cad_mesh_for(b,'ios')
print('ios',b.meta['ios_close']['ios']['status'])
b.meshes[0]=MeshData('ios',v+[600.,0.,800.],f)
c2=st.cad_mesh_for(b,'ios')
print('stale',c is c2,np.linalg.norm(b.meshes[0].vertices_lps[0]-c2.vertices_lps[0]))
v=np.vstack([box(1.,1.,0.,2.)+[-1,0,0],box(1.,1.,0.,2.)+[1.00002,0,0]])
f=np.vstack([F,F+8])
for t in [np.zeros(3),np.array([600.,0.,800.])]:
    tri,_=_validate_and_quantize_stl_float32(v+t,f,strict=True)
    u,idx=np.unique(tri.reshape(-1,3),axis=0,return_inverse=True)
    rep=mesh_topology_report(u,idx.reshape(-1,3))
    print('135',len(u),rep.n_nonmanifold_edges,rep.is_closed_manifold)

for val in ('fixture','PatientID=TEST','PatientID TEST','AccessionNumber TEST','Bone density 850 HU','Misch D2'):
    cat,kit=_valid_commercial_bundle()
    cat['source_note']=val
    with patch.object(Path,'is_file',return_value=True),patch.object(Path,'read_text',side_effect=[json.dumps(cat),json.dumps(kit)]):
        rep=validate_commercial_catalog_bundle('c.json','k.json')
    try:
        validate_clean_identifier(val,field_name='source_note')
        code='ok'
    except PhiF06GuardError as exc:
        code=str(exc)
    print(val,rep['status'],rep['phi_detected'],rep['clinic_unlock_allowed'],code)
m,a=_make_horseshoe_mask(((-10.,10.),))
m[:,:,61:]=m[:,:,59:0:-1]
for yaw in [0,65,225]:
    A=np.eye(4)
    A[:3,:3]=Rotation.from_euler('z',yaw,degrees=True).as_matrix()
    A[:3,3]=[600.,0.,800.]
    fr.assert_rigid(A)
    z=real_fdi.suggest_edentulous_site(m,A@a,'lower',anterior_axis_lps=-A[:3,1],superior_axis_lps=A[:3,2])
    print(yaw,z['ok'],z['ambiguous'],z['suggested_fdi'],z['gaps'])
buf=io.BytesIO()
np.savez(buf,mask__lower_teeth=np.ones((2,2,2),bool))
data={'arrays.npz':b'test','meta.json':b'{"case_id":"C1","case_key":"real_lower","info":{"dims_kji":[2,2,2]}}','seg.npz':buf.getvalue()}
sha=lambda x:hashlib.sha256(x).hexdigest()
meta=dict(case_id='C1',case_key='real_lower',model_version='v1',review_status='draft_ai',meta_sha256=sha(data['meta.json']),volume_sha256=sha(data['arrays.npz']),mask_sha256=sha(data['seg.npz']),input_sha256='a'*64)
for extra in ('"review_status":"rejected",','"runtime_seconds":1e999,','"runtime_seconds":NaN,'):
    data['seg_meta.json']=('{'+extra+json.dumps(meta)[1:]).encode()
    man=dict(seg_input_sha256='a'*64,sha256={k:sha(v) for k,v in data.items()})
    data['manifest.json']=json.dumps(man).encode()
    with patch.object(Path,'is_file',return_value=True), \
         patch.object(Path,'read_bytes',lambda p:data[p.name]), \
         patch.object(Path,'read_text',lambda p,**kw:data[p.name].decode()), \
         patch('builtins.open',lambda p,*a,**kw:io.BytesIO(data[p.name])):
        try:
            res=rs.load_segmentation(Path('fixture'))
            print('seg',extra,res['meta']['review_status'],res['meta'].get('runtime_seconds'))
        except Exception as e: print('seg',extra,type(e).__name__,str(e))
```
