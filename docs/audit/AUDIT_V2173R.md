VERDICT: FAIL

Audited Commit SHA: ce747bc5
Main Base SHA: 92d3d06d
Finding Counts: P0: 2 | P1: 0 | P2: 1 | P3: 0

# AUDIT-V2173R · Independent QC review

**Hold merge.** Python 3.14.6 and headless PythonSlicer 3.9.10 both reproduced the two false passes below in core QC and Slicer diagnostics. All 302 targeted tests passed. The contract diff and whitespace check were empty, and the merge simulation was clean.

## Findings

**P0-1 · Keyless disk penetrates a closed solid at a horizontal crease.** In `ivn/drill_key_qc.py:1470–1535,1605–1613,1760–1766`, the disk slice has no strictly straddling face. Both intersecting edges have the same closest vertex (1, 0, 9). The radial and face-normal probes all miss the acute interior angle. At z = 9, (2, 0.75, 9) lies strictly between y = 1/3 and 4/3 and has radius √4.5625 < 3. This proves interior penetration of a closed, outward solid of volume 6 mm³. At a 0 mm minimum clearance the result was `PASS`, overlap false, diagnostics true in 9/9 poses at both 0 and 1e−13 mm key height. Moving the solid ±0.01 mm axially or using a 0.5 mm key restored `FAIL`. Classify the interior of the plane section using edge incidence and clipped intervals, preserving exterior tangencies. `drill_key_step.py:323–355` propagates the missed witness.

**P0-2 · Rotation hides the hourglass ledge.** Retriangulate the prior profile into 26 strips with lower walls fanning from y = −20. Shift the saddle to y = 8…16. At y = 12 and z = −2, the wall at x = 8.0125 has 1.9875 mm of overhang to x = 10, well above 0.5 mm. The 328-face closed mesh reports 2 mm and `FAIL` at 0°, then 0 mm and `PASS` after rotating both meshes 45° around z. Bearing stays 160 mm². The 28-face control fails correctly at both angles. In `ivn/mucosa_guide_qc.py:1179–1181,2236–2304`, faces spanning >64 grid cells leave the cell buckets. The separate loop handles them as **covering** faces only. All 22 oversized faces are upward candidates and zero get marked overhung in the failing pose. Query ordinary covers for oversized lower faces too. `mucosa_guide_step.py:402–432` accepts the resulting zero.

**P2-1 · Coverage changes verdict at the exact new floor.** For a radius-2 platform and y = 0…δ, the two arcs cover asin(δ/2)/π. At δ = 2 sin(π × 10⁻⁴) mm, the nine poses of this same wall give `PUUUPPPPU` (P = PASS, U = UNKNOWN) in core and diagnostics. Scaling δ by 0.999999 or 1.000001 gives nine U or nine P respectively. `ivn/crestal_depth_qc.py:1563–1575` compares a rounded arc sum directly to the floor, then discards subfloor coverage. Define a conservative roundoff policy for the equality band and mirror it in validation and `crestal_depth_step.py:146,355`. Only the equality case flipped in this sweep.

## Disposition

| Change | Independent result |
|---|---|
| `ea0bf76e` · W16 P0-01…04 | Enclosed finite key fails. Vertical zero-arc wall is unknown with null mean and local violations still fail. Depth 0.5/10/10.01 mm gives fail/pass/fail. Short flanges measure 1.6/2 mm. No clinical limit was relaxed in these checks. |
| W16 P1-03, P1-06, P2-01 | Mixed cases rejected. Per-iteration component volume catches tetrahedron inversion. Strict STL accepts a 0.00002 mm gap at origin and rejects the translated weld. |
| `0dc8a870` → `ce747bc5` · prior P0-1…3 | Prior bisecting disk, 4 mm outer cusp and 2 mm ledge now fail correctly. Independent support and guide strip bounds fixed the cusp. Disk and ledge remain open as above. |
| Prior P1-1, P1-2, P3-1 | Aligned float32 lookup accepts 20/20 rotated soups, seam and mixed controls. The original near-vertical walls through δ = 1e−5 mm return unknown. Unused flange index removed. Short reach retains the locked diameter reason with separate reach/ceiling flags. |
| Prior P2-1 | Spatial hashing removed quadratic deduplication. The 8 mm patches completed in 10.608/27.514 s (lower) and 6.573/16.407 s (upper), Python/PythonSlicer. On matched lower patches against `ea0bf76e`, observed 1.25×/2.02× at the test’s 85th percentile and 42×/45× at the 75th (radii 1.5/2 mm). Single runs, geometry dependent. Test 15 yielded 1,171/2,140 faces. The prior report omitted the exact crop center for its 1,147/2,073 faces, so the 50× figure remains unverified. |

**Scope.** Synthetic geometry and local BlueSky samples on macOS, including headless PythonSlicer. Both jaws passed the +0.2 mm seating control and failed −0.35 mm compression. Posterior key controls and crest mask checks agreed. Strict STL refused four degenerate faces on the lower arch and accepted the upper. Sequence controls use constructed steps with bundle tags. No full test suite, Slicer GUI, Windows workstation or clinician acceptance run. Only this report was written.

<details>
<summary>Exact commands and output · checkout, gates and tests</summary>

From the audited worktree, keep the following environment for every block. Both git diff commands exited 0 with no output. The third hash is the merge tree.

```sh
export LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 PYTEST_ADDOPTS="-p no:cacheprovider"
export IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles
export PYTHONPATH="/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2173:/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2173/slicer/ImplantVN"
V=/Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin
S=$HOME/Applications/Slicer.app/Contents/bin/PythonSlicer
G=/Users/dinhphuhuy/Desktop/implant/orchestrator-poc/ivn_team/resource_guard.py
T=tests/test_v2_173_xa_main_w16_p0_qc_and_mesh_ops_hotfix.py
"$V/python" "$G" --kind python --wait -- "$V/python" - <<'PY'
import ast, subprocess, sys
for args in ('scripts/check_portability.py ivn slicer scripts','scripts/check_windows_readiness.py ivn slicer scripts','scripts/check_wp_gate.py --wp V2-173-P0-W16-QC-MOPS --base main'):
    subprocess.run([sys.executable,*args.split()],check=True)
for cmd in ('git rev-parse HEAD','git rev-parse main','git diff --stat main...HEAD -- tests/contracts/','git merge-tree --write-tree main HEAD','git diff --check main...HEAD'):
    subprocess.run(cmd.split(),check=True)
files=subprocess.check_output(['git','diff','--name-only','main...HEAD','--','*.py'],text=True).splitlines()
for path in files:
    with open(path, encoding='utf-8') as fh:
        ast.parse(fh.read(),filename=path,feature_version=(3,9))
print('AST_39_OK',len(files))
PY
"$V/python" "$G" --kind python --wait -- "$V/pytest" -q "$T"
"$V/python" "$G" --kind python --wait -- "$V/pytest" -q tests/test_mesh_io.py tests/test_mesh_ops.py tests/test_v2_112_guided_osteotomy_sequence_qc.py tests/test_v2_115_mucosa_guide_seating_and_flange_undercut_qc.py tests/test_v2_116_guided_mouth_opening_and_drill_key_qc.py tests/test_v2_133_crestal_platform_depth_and_soft_tissue_qc.py tests/test_v2_135_mesh_io_ops_cost_frames_astra_hotfix.py
```

```text
OK: 0 portability violations found.
Windows readiness: 286 files, 0 findings (advisory)
OK: WP V2-173-P0-W16-QC-MOPS passed anti-shortcut & anti-overfit gate.
ce747bc5cd16d63c2a861c77977e7768708a4eca
92d3d06daa5e922f10f578b91b4b95f74cd48970
70d96c3c79b2e084ca74cdfdf247272219bdb9fb
AST_39_OK 11
.................                                                        [100%]
17 passed in 8.52s
........................................................................ [ 25%]
........................................................................ [ 50%]
........................................................................ [ 75%]
.....................................................................    [100%]
285 passed in 45.17s
```
</details>

<details>
<summary>Exact dual-runtime repro and output · synthetic and local bundles</summary>

The first five output lines per runtime replay the inspected Python block from the prior audit at this commit. The grid trace observes production locals on return. Disk rows give height, axial shift, (status, overlap, diagnostics passed) and matching poses. Ridge rows give face count, angle, status, depth, bearing area and diagnostics passed. Grid counts are oversized, upward and marked overhung among oversized faces. Wall rows give radius, faces, topology validity, status, diagnostics passed, undercut and seconds. Unfiltered wall probes use the test 15 offset along +z on both bundles.

```sh
for kind in python slicer; do
  exe="$V/python"
  if [ "$kind" = slicer ]; then exe="$S"; fi
  "$V/python" "$G" --kind "$kind" --wait -- "$exe" -u - <<'PY'
import ast,sys,platform,math,os,time
from pathlib import Path
import ivn,ImplantVNLib
exec(Path('docs/audit/AUDIT_V2173.md').read_text(encoding='utf8').split('```python\n')[1].split('```')[0])
from ivn import frames as fr, mucosa_guide_qc as mg
from ivn.mesh_ops import mesh_topology_report as topo, taubin_smooth, MeshOpsError
from ivn.drill_sequence_qc import OsteotomyDrillStep as Step, OsteotomySequenceThresholds as ST, evaluate_guided_osteotomy_sequence_qc as seq
from ImplantVNLib.logic.drill_sequence_qc_step import guided_osteotomy_sequence_diagnostics as sd
from ImplantVNLib.logic.mucosa_guide_step import mucosa_guide_seating_diagnostics as gd
from ImplantVNLib.logic.crestal_depth_step import crestal_platform_depth_diagnostics as cd,CrestalDepthStepError
print(platform.python_version(),np.__version__,ivn.__file__,ImplantVNLib.__file__)
assert all(Path(m.__file__).resolve().is_relative_to(Path.cwd()) for m in (ivn,ImplantVNLib))
def grab(k,*names):
    path,=Path('tests').glob('test_v2_%s_*.py'%k)
    for n in ast.parse(path.read_text(encoding='utf8')).body:
        if isinstance(n,ast.FunctionDef) and n.name in names:
            exec('from __future__ import annotations\n'+ast.unparse(n),globals())
grab(173,'_w16_poses','_unit_tet','_trapezoid_ridge_mesh','_saddle_guide_mesh')
_BOX_FACES=BOX_F
key=evaluate_guided_mouth_opening_and_key_qc
kd=guided_mouth_opening_and_key_diagnostics
seat=evaluate_mucosa_guide_seating_qc
def stack(r,t,h):
    return GuidedHandpieceStackSpec("R46",tuple(t),tuple(-r[:,2]),9.,4.,h,3.,20.,13.,5.,6.)
v=np.array([[1,0,9],[4,1,9],[4,4,9],[3,1.5,11],[3,1.5,7]],float)
f=np.array([[0,1,3],[1,2,3],[2,0,3],[1,0,4],[2,1,4],[0,2,4]])
print("tooth",topo(v,f).is_closed_manifold,round(topo(v,f).signed_volume,6))
for h,dz in [(0,0),(1e-13,0),(0,.01),(0,-.01),(.5,0)]:
    rows=[]
    for i,r,t in _w16_poses():
        q=key(stack(r,t,h),thresholds=MouthOpeningClearanceThresholds(48,2,0,15),
              adjacent_teeth_vertices_lps=(v+[0,0,dz])@r.T+t,adjacent_teeth_faces=f)
        rows.append((q.status,q.drill_key_solid_overlap,kd([q])['passed']))
    print('disk',h,dz,rows[0],rows.count(rows[0]))
def inspect_grid(frame,event,arg):
    if event=='return' and frame.f_code is mg._compute_max_flange_undercut_depth_mm.__code__:
        d=frame.f_locals
        big=d['sup_grid'].oversized
        print('grid',len(big),int(d['up_cand_mask'][big].sum()),int(d['overhung_up'][big].sum()))
for m in (1,26):
    e=8*m
    v=np.array([[x,-20+40*j/m,z] for j in range(m+1) for x,z in prof])
    a=cap+[(e+i,e+k,e+j) for i,j,k in cap]+[(0,e+1,1),(0,e,e+1),(1,e+1,e+2),(0,e+7,e)]
    for j in range(0,e,8):
        a.extend([(1,j+10,j+2),(j+7,j+15,0)])
        for k in range(j+2,j+7):
            a.extend([(k,k+9,k+1),(k,k+8,k+9)])
    ids,b=np.unique(a,return_inverse=True)
    u,a=v[ids],b.reshape(-1,3)
    assert topo(u,a).is_closed_manifold
    for deg in (0,45):
        r=Rotation.from_euler('z',deg,degrees=True).as_matrix()
        sys.setprofile(inspect_grid)
        q=seat((vg_s+[0,12,0])@r.T,fg_s,u@r.T,a,r[:,2],
               thresholds=MucosaGuideSeatingThresholds(.05,.35,.05,50,.5,5))
        print('ridge',len(a),deg,q.status,round(q.max_flange_undercut_depth_mm,6),round(q.bearing_contact_area_mm2,5),gd(q)['passed'])
        sys.setprofile(None)
def wall(y,dy,lo=.5,site="R46",case="CASE-A"):
    w=np.array([[-10,y,lo],[10,y,lo],[10,y+dy,1.5],[-10,y+dy,1.5]])
    return evaluate_crestal_platform_depth_qc(CrestalPlatformSpec(site,tuple(t),tuple(-r[:,2]),2.),w@r.T+t,QUAD_F,thresholds=thr_cd,case_id=case)
for k in (.999999,1.,1.000001):
    flags=[]
    for i,r,t in _w16_poses():
        q=wall(0,2*math.sin(math.pi*1e-4)*k)
        assert cd([q])['status']==q.status
        flags.append(q.status[0])
    print('floor',k,''.join(flags))
def drill(d):
    return seq([Step(1,"FINAL-38",3.8,d,4.,500.,True,.12)],planned_implant_diameter_mm=4.,
          planned_implant_length_mm=10.,max_apical_overdrill_allowance_mm=0.,
          thresholds=ST(.8,.5,.2,.05,.25,.1,1200,True))
for d in (.5,10.,10.01):
    q=drill(d)
    print('reach',d,q.status,q.target_depth_passed,q.final_diameter_mm,sd([q])['passed'])
tv,tf=_unit_tet()
for i,r,t in _w16_poses():
    move=lambda v:v@r.T+t
    q=key(stack(r,t,2.),thresholds=MouthOpeningClearanceThresholds(48,2,.5,15),
          adjacent_teeth_vertices_lps=move(v_bisect-[2,0,0]),adjacent_teeth_faces=BOX_F)
    assert q.drill_key_solid_overlap and not q.handpiece_solid_overlap and not kd([q])['passed']
    for dy in (0,1e-9,1e-8,1e-6,1e-5):
        for lo,status in [(.5,'UNKNOWN'),(-.5,'FAIL')]:
            q=wall(0,dy,lo)
            assert q.mean_subcrestal_depth_mm is None and q.status==cd([q])['status']==status
    try: cd([wall(-5,10,1.5),wall(-5,10,1.5,"R47","CASE-B")])
    except CrestalDepthStepError: pass
    else: raise AssertionError('mixed cases')
    for h,want in [(-4.,1.6),(-5.,2.)]:
        g,b=_saddle_guide_mesh(10.3,11,4,.2,2,h,h)
        u,a=_trapezoid_ridge_mesh(10,8,20,0,-5)
        q=seat(move(g),b,move(u),a,r[:,2],thresholds=MucosaGuideSeatingThresholds(.05,.35,.05,50,.5,5))
        assert abs(q.max_flange_undercut_depth_mm-want)<1e-6 and not gd(q)['passed']
    try: taubin_smooth(move(np.vstack([bv,tv+[5,0,0]])),np.vstack([BOX_F,tf+8]),iterations=2,lam=.8,mu=-.85,fixed_vertices=list(range(8)))
    except MeshOpsError: pass
    else: raise AssertionError('tet')
for deg in np.linspace(.00005,.001,20):
    p=bv@Rotation.from_euler('z',deg,degrees=True).as_matrix().T+t1
    _validate_and_quantize_stl_float32(p[BOX_F.ravel()],fsoup,strict=True)
p=np.vstack([bv-[1,0,0],bv+[1.00002,0,0]])
a=np.vstack([BOX_F,BOX_F+8])
_validate_and_quantize_stl_float32(p,a,strict=True)
try: _validate_and_quantize_stl_float32(p+t1,a,strict=True)
except MeshIOError: print('W16 9 poses OK, soup 20/20, merge refused')
else: raise AssertionError('weld')
import copy,dataclasses,json,gc
from copy import deepcopy
from dataclasses import replace
from ivn.mesh_ops import _build_edge_table,_face_labels
from ivn.review import Artifact,ReviewGraph
from ImplantVNLib.logic.real_sample import load_real_bundle
REPO_ROOT=Path.cwd()
root=Path(os.environ["IMPLANTVN_DEMO_BUNDLE_DIR"])
qc_mod=mg
crestal_platform_depth_diagnostics=cd
grab(133,'_find_demo_bundles_dir','_snapshot_review_graph','_random_so3','_extract_alveolar_crest_open_shell','test_14_real_lower_and_real_upper_crestal_depth_smoke_and_se3')
test_14_real_lower_and_real_upper_crestal_depth_smoke_and_se3()
print('133 both OK')
grab(116,'_extract_clean_posterior_tooth_roi','_make_stack','_make_thresholds','_se3_1000mm','run_single_real_case_smoke')
grab(115,'_extract_clean_real_ios_roi')
def patch(v,f,rad):
    high=v[v[:,2]>=np.percentile(v[:,2],85)]
    sub=f[np.linalg.norm(v[f].mean(1)-high[len(high)//2],axis=1)<=rad]
    ids,j=np.unique(sub,return_inverse=True)
    a=j.reshape(-1,3)
    et=_build_edge_table(a,len(ids))
    a=a[~(et.half_count>2).reshape(-1,3).any(1)]
    _,lab=_face_labels(_build_edge_table(a,len(ids)))
    ids2,k=np.unique(a[lab==np.argmax(np.bincount(lab))],return_inverse=True)
    return v[ids[ids2]],k.reshape(-1,3)
for name,z in [('real_lower',1.),('real_upper',-1.)]:
    d=run_single_real_case_smoke(name,bundle_root=root)
    print(name,'116',d['roi_faces'],*[round(d[k+'_clr_mm'],6) for k in ('safe_key','safe_hp','collide_key')])
    m=max(load_real_bundle(root/name).meshes,key=lambda x:len(x.faces))
    v,f=np.asarray(m.vertices_lps,float),np.asarray(m.faces,np.int64)
    ax=np.array([0.,0.,z])
    rep=topo(v,f)
    try:
        _validate_and_quantize_stl_float32(v,f,strict=True)
        result='accepted'
    except MeshIOError as exc:
        result=str(exc)
    print(name,'135',rep.n_faces,result)
    for dep in (.5,10.):
        qc=drill(dep)
        print(name,'112',dep,qc.status,sd([qc],case_tag=name)['passed'])
    u,a=_extract_clean_real_ios_roi(v,f,ax,radius_mm=8.)
    for off in (.2,-.35):
        q=seat(u+off*ax,a[:,[0,2,1]],u,a,ax,thresholds=MucosaGuideSeatingThresholds(.05,.35,.05,10.,.5,5.))
        print(name,'115',len(a),off,q.status,gd(q)['passed'],round(q.bearing_contact_area_mm2,5),q.max_flange_undercut_depth_mm)
    for rad in (1.5,2.,8.):
        u,a=patch(v,f,rad)
        start=time.perf_counter()
        q=seat(u+[0,0,.2],a[:,[0,2,1]],u,a,(0.,0.,1.),thresholds=MucosaGuideSeatingThresholds(.05,.35,.05,1.,2.,1.))
        print(name,'wall',rad,len(a),q.mesh_topology_valid,q.status,gd(q)['passed'],round(q.max_flange_undercut_depth_mm,6),round(time.perf_counter()-start,3))
    del m,v,f,rep
    gc.collect()
PY
done
```

```text
P0-1: FAIL True False
P0-2: ('FAIL', 4.0) ('FAIL', 4.0)
P0-3: FAIL 2.0
P1-1: ACCEPTED
P1-2: ('UNKNOWN', 0.0) ('UNKNOWN', 0.0)
3.14.6 2.5.5 /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2173/ivn/__init__.py /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2173/slicer/ImplantVN/ImplantVNLib/__init__.py
tooth True 6.0
disk 0 0 ('PASS', False, True) 9
disk 1e-13 0 ('PASS', False, True) 9
disk 0 0.01 ('FAIL', True, False) 9
disk 0 -0.01 ('FAIL', True, False) 9
disk 0.5 0 ('FAIL', True, False) 9
grid 0 0 0
ridge 28 0 FAIL 2.0 160.0 False
grid 0 0 0
ridge 28 45 FAIL 2.0 160.0 False
grid 0 0 0
ridge 328 0 FAIL 2.0 160.0 False
grid 22 22 0
ridge 328 45 PASS 0.0 160.0 True
floor 0.999999 UUUUUUUUU
floor 1.0 PUUUPPPPU
floor 1.000001 PPPPPPPPP
reach 0.5 FAIL False None False
reach 10.0 PASS True 3.8 True
reach 10.01 FAIL False 3.8 False
W16 9 poses OK, soup 20/20, merge refused
133 both OK
real_lower 116 34669 5.927153 4.024729 -1.0
real_lower 135 582090 4 degenerate faces among 582090 triangles
real_lower 112 0.5 FAIL False
real_lower 112 10.0 PASS True
real_lower 115 17741 0.2 PASS True 100.27577 0.0
real_lower 115 17741 -0.35 FAIL False 0.0 0.0
real_lower wall 1.5 1171 True FAIL False 0.002201 0.221
real_lower wall 2.0 2140 True FAIL False 0.041781 0.432
real_lower wall 8.0 45818 True FAIL False 11.830097 10.608
real_upper 116 24102 7.059484 5.086255 -1.0
real_upper 135 347801 accepted
real_upper 112 0.5 FAIL False
real_upper 112 10.0 PASS True
real_upper 115 8554 0.2 PASS True 97.7888 0.0
real_upper 115 8554 -0.35 FAIL False 0.0 0.0
real_upper wall 1.5 801 True FAIL False 0.922055 0.742
real_upper wall 2.0 1368 True FAIL False 2.572507 1.308
real_upper wall 8.0 17296 True FAIL False 13.960722 6.573
P0-1: FAIL True False
P0-2: ('FAIL', 4.0) ('FAIL', 4.0)
P0-3: FAIL 2.0
P1-1: ACCEPTED
P1-2: ('UNKNOWN', 0.0) ('UNKNOWN', 0.0)
3.9.10 1.26.4 /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2173/ivn/__init__.py /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2173/slicer/ImplantVN/ImplantVNLib/__init__.py
tooth True 6.0
disk 0 0 ('PASS', False, True) 9
disk 1e-13 0 ('PASS', False, True) 9
disk 0 0.01 ('FAIL', True, False) 9
disk 0 -0.01 ('FAIL', True, False) 9
disk 0.5 0 ('FAIL', True, False) 9
grid 0 0 0
ridge 28 0 FAIL 2.0 160.0 False
grid 0 0 0
ridge 28 45 FAIL 2.0 160.0 False
grid 0 0 0
ridge 328 0 FAIL 2.0 160.0 False
grid 22 22 0
ridge 328 45 PASS 0.0 160.0 True
floor 0.999999 UUUUUUUUU
floor 1.0 PUUUPPPPU
floor 1.000001 PPPPPPPPP
reach 0.5 FAIL False None False
reach 10.0 PASS True 3.8 True
reach 10.01 FAIL False 3.8 False
W16 9 poses OK, soup 20/20, merge refused
133 both OK
real_lower 116 34669 5.927153 4.024729 -1.0
real_lower 135 582090 4 degenerate faces among 582090 triangles
real_lower 112 0.5 FAIL False
real_lower 112 10.0 PASS True
real_lower 115 17741 0.2 PASS True 100.27577 0.0
real_lower 115 17741 -0.35 FAIL False 0.0 0.0
real_lower wall 1.5 1171 True FAIL False 0.002201 0.579
real_lower wall 2.0 2140 True FAIL False 0.041781 1.097
real_lower wall 8.0 45818 True FAIL False 11.830097 27.514
real_upper 116 24102 7.059484 5.086255 -1.0
real_upper 135 347801 accepted
real_upper 112 0.5 FAIL False
real_upper 112 10.0 PASS True
real_upper 115 8554 0.2 PASS True 97.7888 0.0
real_upper 115 8554 -0.35 FAIL False 0.0 0.0
real_upper wall 1.5 801 True FAIL False 0.922055 1.87
real_upper wall 2.0 1368 True FAIL False 2.572507 3.26
real_upper wall 8.0 17296 True FAIL False 13.960722 16.407
```
</details>

<details>
<summary>Matched performance runs · Python 3.14.6</summary>

Ran this command twice, first as shown, then replacing `[:,2],85` with `[:,2],75`. Loaded the prior module in memory with the same dependencies. Columns give radius, faces, module, status, undercut in mm and seconds. The changed maxima on denser walls mean these timings compare two different measurements.

```sh
"$V/python" "$G" --kind python --wait -- "$V/python" -u - <<'PY'
import sys,os,time,types,subprocess
from pathlib import Path
import numpy as np
from ImplantVNLib.logic.real_sample import load_real_bundle
from ivn import mucosa_guide_qc as head
from ivn.mesh_ops import _build_edge_table,_face_labels
old=types.ModuleType('old_mg')
sys.modules[old.__name__]=old
exec(subprocess.check_output(['git','show','ea0bf76e:ivn/mucosa_guide_qc.py']),vars(old))
m=max(load_real_bundle(Path(os.environ['IMPLANTVN_DEMO_BUNDLE_DIR'])/'real_lower').meshes,key=lambda m:len(m.faces))
v,f=np.asarray(m.vertices_lps,float),np.asarray(m.faces,np.int64)
def patch(v,f,rad):
    high=v[v[:,2]>=np.percentile(v[:,2],85)]
    sub=f[np.linalg.norm(v[f].mean(1)-high[len(high)//2],axis=1)<=rad]
    ids,j=np.unique(sub,return_inverse=True)
    a=j.reshape(-1,3)
    et=_build_edge_table(a,len(ids))
    a=a[~(et.half_count>2).reshape(-1,3).any(1)]
    _,lab=_face_labels(_build_edge_table(a,len(ids)))
    ids2,k=np.unique(a[lab==np.argmax(np.bincount(lab))],return_inverse=True)
    return v[ids[ids2]],k.reshape(-1,3)
for rad in (1.5,2.):
    u,a=patch(v,f,rad)
    for lib in (old,head):
        thr=lib.MucosaGuideSeatingThresholds(.05,.35,.05,1.,2.,1.)
        start=time.perf_counter()
        q=lib.evaluate_mucosa_guide_seating_qc(u+[0,0,.2],a[:,[0,2,1]],u,a,(0.,0.,1.),thresholds=thr)
        print(rad,len(a),lib.__name__,q.status,round(q.max_flange_undercut_depth_mm,6),round(time.perf_counter()-start,3))
PY
```

```text
1.5 1171 old_mg FAIL 0.002201 0.271
1.5 1171 ivn.mucosa_guide_qc FAIL 0.002201 0.216
2.0 2140 old_mg FAIL 0.041781 0.833
2.0 2140 ivn.mucosa_guide_qc FAIL 0.041781 0.413
1.5 1147 old_mg FAIL 0.689692 27.292
1.5 1147 ivn.mucosa_guide_qc FAIL 2.010999 0.65
2.0 1880 old_mg FAIL 0.689692 50.238
2.0 1880 ivn.mucosa_guide_qc FAIL 2.660339 1.115
```
</details>
