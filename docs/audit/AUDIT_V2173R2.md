VERDICT: FAIL

Audited Commit SHA: 67ca425b
Main Base SHA: 11745185
Finding Counts: P0: 1 | P1: 0 | P2: 1 | P3: 0

# AUDIT-V2173R2 · V2-173 R3

**Hold merge.** All three [prior reproductions](AUDIT_V2173R.md) now meet their expected outcomes. Two new geometries still change verdict under rigid motion in both core QC and Slicer diagnostics. All 166 targeted tests passed.

## Open findings

**P0-1 · R3 misses a disk inside a closed solid with three isolated surface contacts.** At zero minimum clearance, place the radius-3 disk at z = 9 inside a closed 34-face box spanning x,y = ±4 and z = 7…9.02 mm. Three inverted pyramidal depressions end at (0, −1.5, 9), (0, 0, 9) and (0, 1.5, 9). Every other disk point is interior. For example, at (2, 0) the roof is at 9.01 mm and the floor is at 7 mm. The prior core at `03987d89` detected the penetration in 9/9 poses at height 0. R3 returns **PASS, overlap false, diagnostics passed** at identity and **FAIL** in the other eight poses at both 0 and 1e−13 mm. Moving the side pits to ±1.4 restores 9/9 FAIL.

In `ivn/drill_key_qc.py:1568–1574,1606–1631` the trace shows 16 segments per section, zero entering the disk. The center and both fixed half-radius probes hit the boundary tolerance, so the function returns false before the slab sweep. Lines 1984–1990 and `drill_key_step.py:351–352` accept this at zero clearance. When both sections enclose the disk, choose an interior witness away from all isolated contacts using the on-plane vertex coordinates. Fail closed if the result cannot be certified.

**P2-1 · A near-tangent arc still crosses the coverage floor after rotation.** Keep the prior radius-2 platform and quad (x = ±10, z = 0.5…1.5 mm), with y from `a = 2 cos(π × 1e−4)` to `a + 1`. Its single arc covers `acos(a/2)/π`, nominally 1e−4 and 9.999999995785713e−5 for the stored input. Poses 0–7 return UNKNOWN. Pose 8 returns PASS at 0.00010000001491880253 in both runtimes. Near tangency, small projected edge errors amplify into angular error. The fixed 1e−11 band at `ivn/crestal_depth_qc.py:87–90,1261–1268,1571–1582` is too narrow here. The mirror at `crestal_depth_step.py:151,358` agrees. Bound uncertainty at the circle intersections and withhold the mean when the coverage interval straddles the floor. The ±1 ppm controls remained deterministic.

## Prior findings and local checks

| Prior ID | Results in Python 3.14.6 and headless PythonSlicer 3.9.10 |
|---|---|
| P0-1 | Original bipyramid, rotated shear and thin wedges through 1e−6 scale all FAIL 9/9 at both heights with overlap true. Rim and resting-face tangencies PASS 9/9 with overlap false. |
| P0-2 | The 26-strip, 328-face hourglass at 45° now marks all 22 oversized upward faces overhung. Across six angles × nine poses each, 28, 328 and 580 faces all give 2.0 mm undercut, 160 mm² bearing and FAIL. |
| P2-1 | For δ = 2 sin(π × 1e−4), the original strip gives 9/9 UNKNOWN at 0.999999δ and δ with null means, then 9/9 PASS at 1.000001δ with the analytic mean. |

Both BlueSky samples `real_lower` and `real_upper` passed the local crest and posterior key controls. Seating at +0.2 mm passed and −0.35 mm compression failed. Matched wall measurements agreed with `03987d89` at all three radii. The 8 mm timings (seconds, old → R3) were 10.660 → 10.734 lower and 6.609 → 6.691 upper in Python, 27.723 → 27.668 lower and 17.120 → 16.829 upper in PythonSlicer. Single pairs show no material slowdown on these patches. No full suite, GUI, Windows runtime or clinical validation was performed.

<details>
<summary>Checkout, gates and targeted pytest · exact commands and output</summary>

Run from the worktree root in zsh. The shared virtual environment was used. The checkout was clean before the report. The full HEAD matched `67ca425bf6a9608f7a2a94a396efefedbdb6ce1a`. The three Git hashes in the output identify HEAD, main and the clean merge tree, in order. There were zero contract edits. Contract status and whitespace checks were empty. All gates exited 0.

```sh
export LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 PYTEST_ADDOPTS="-p no:cacheprovider"
export IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles
export PYTHONPATH="$PWD:$PWD/slicer/ImplantVN"
V=/Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin
S=$HOME/Applications/Slicer.app/Contents/bin/PythonSlicer
G=$HOME/Desktop/implant/orchestrator-poc/ivn_team/resource_guard.py
guard() { "$V/python" "$G" --kind "$1" --wait -- "${@:2}"; }
git status --short --branch
git diff --stat 03987d89..67ca425b
git diff 03987d89..67ca425b -- ivn/drill_key_qc.py ivn/mucosa_guide_qc.py ivn/crestal_depth_qc.py slicer/ImplantVN/ImplantVNLib/logic/crestal_depth_step.py
guard python "$V/python" -u - <<'PY'
import ast, subprocess, sys
for cmd in ('git rev-parse HEAD main','git diff --stat main...HEAD -- tests/contracts/','git status --short -- tests/contracts/','git merge-tree --write-tree main HEAD','git diff --check main...HEAD'):
    subprocess.run(cmd.split(),check=True)
for cmd in ('scripts/check_portability.py ivn slicer scripts','scripts/check_windows_readiness.py ivn slicer scripts','scripts/check_wp_gate.py --wp V2-173-P0-W16-QC-MOPS --base main'):
    subprocess.run([sys.executable,*cmd.split()],check=True)
files=subprocess.check_output(['git','diff','--name-only','main...HEAD','--','*.py'],text=True).splitlines()
for p in files:
    with open(p,encoding='utf8') as f: ast.parse(f.read(),p,feature_version=(3,9))
print("AST_39_OK",len(files))
PY
guard python "$V/pytest" -q tests/test_v2_173_xa_main_w16_p0_qc_and_mesh_ops_hotfix.py tests/test_v2_115_mucosa_guide_seating_and_flange_undercut_qc.py tests/test_v2_116_guided_mouth_opening_and_drill_key_qc.py tests/test_v2_133_crestal_platform_depth_and_soft_tissue_qc.py
```

The source diff was inspected in full and is summarized above. Remaining output follows.

```text
## team/AUDIT-V2173
 ivn/crestal_depth_qc.py                            |  16 +-
 ivn/drill_key_qc.py                                | 424 ++++++++++++++++-----
 ivn/mucosa_guide_qc.py                             |  40 +-
 .../to_claude/V2-173-P0-W16-QC-MOPS_DONE.md        |  23 +-
 .../ImplantVNLib/logic/crestal_depth_step.py       |  10 +-
 ...v2_173_xa_main_w16_p0_qc_and_mesh_ops_hotfix.py | 392 +++++++++++++++++++
 6 files changed, 785 insertions(+), 120 deletions(-)
67ca425bf6a9608f7a2a94a396efefedbdb6ce1a
11745185bcf821e285a15890f771d99a930ceb58
3d11c189bf32496de2600478d74133212f56c6f2
OK: 0 portability violations found.
Windows readiness: 286 files, 0 findings (advisory)
OK: WP V2-173-P0-W16-QC-MOPS passed anti-shortcut & anti-overfit gate.
AST_39_OK 11
........................................................................ [ 43%]
........................................................................ [ 86%]
......................                                                   [100%]
166 passed in 53.37s
```
</details>

<details>
<summary>Dual-runtime inline commands · geometry, regression trace and paired bundle timings</summary>

Use the environment and guard above. The shell variables expand to the identical Python input used for each run. The commands reuse inspected fixture definitions from the two earlier audits at this SHA. PythonSlicer needed native arm64 Git for the in-memory baseline because its default Git invocation failed to load libxcrun.

```sh
common=$(cat <<'PY'
import sys,platform,math,ast,os,time,types,subprocess
from pathlib import Path
import ivn,ImplantVNLib
for m in (ivn,ImplantVNLib):
    assert Path(m.__file__).resolve().is_relative_to(Path.cwd())
print(platform.python_version(),ivn.__file__,ImplantVNLib.__file__)
A=Path('docs/audit/AUDIT_V2173.md').read_text(encoding='utf8')
B=Path('docs/audit/AUDIT_V2173R.md').read_text(encoding='utf8')
def part(s,a,b):
    i=s.index(a)
    return s[i:s.index(b,i)]
exec(part(A,'import numpy as np','# P0-1: Keyless'))
exec(part(B,'from ivn import frames as fr','print(platform.python_version'))
exec(part(B,'def grab(k','v=np.array([[1,0,9]'))
PY
)
pits=$(cat <<'PY'
def pits(d,z):
    v=[(x,y,h) for h in (7,z) for y in (-4,-.75,.75,4) for x in (-4,4)]
    f=[]
    for j in range(3):
        i=2*j
        a,b,c,e=i,i+1,i+3,i+2
        p=len(v)
        v.append((0,(j-1)*d,9))
        f.extend([(a,c,b),(a,e,c)])
        for l,r in ((a,b),(b,c),(c,e),(e,a)):
            f.append((l+8,r+8,p))
            if abs(l-r)==2 or (l,r) in ((0,1),(7,6)):
                f.extend([(l,r,r+8),(l,r+8,l+8)])
    return np.array(v,float),np.array(f)
PY
)
for kind in python slicer; do
  exe="$V/python"
  if [ "$kind" = slicer ]; then exe="$S"; fi
  guard "$kind" "$exe" -u - <<PY
$common
$pits
def disk(v,f,h):
    rep=topo(v,f)
    assert rep.is_closed_manifold and rep.signed_volume>0
    flags=[]
    for i,r,t in _w16_poses():
        q=key(stack(r,t,h),thresholds=MouthOpeningClearanceThresholds(48,2,0,15),
              adjacent_teeth_vertices_lps=v@r.T+t,adjacent_teeth_faces=f)
        diag=kd([q])
        assert q.mesh_topology_valid and not q.handpiece_solid_overlap
        assert q.passed==diag['passed']==(q.status=='PASS')
        assert q.drill_key_solid_overlap==diag['any_drill_key_solid_overlap']==(q.status=='FAIL')
        flags.append(q.status[0])
    return ''.join(flags)
for d,z in [(1.5,9.02),(1.5*(1-1e-10),11),(1.4,9.02)]:
    v,f=pits(d,z)
    print(d,z,len(f),round(topo(v,f).signed_volume,6),disk(v,f,0.),disk(v,f,1e-13))
exec(part(B,'v=np.array([[1,0,9]', 'print("tooth"'))
def turn(deg):
    T=np.eye(4)
    T[:3,:3]=Rotation.from_euler('z',deg,degrees=True).as_matrix()
    fr.assert_rigid(T)
    return T[:3,:3]
for w,deg in ((1,0),(1,31.7),(.001,113.8),(1e-6,277.9)):
    b=v.copy()
    if deg: b[:,1]=w*b[:,1]+.7*(b[:,0]-1)
    b=b@turn(deg).T
    for label,u,a in [('wedge',b,f),('rim',b+turn(deg)[:,0]*2,f),
                      ('cap',b[:4],np.vstack([f[:3],[0,2,1]]))]:
        print(label,w,deg,disk(u,a,0.),disk(u,a,1e-13))
exec(part(A,'prof = [(-8.05','q_p03 ='))
exec(part(B,'def inspect_grid','    for deg in (0,45):').replace('(1,26)','(1,26,47)')+"""
    for deg in (0,17.39,45,68.41,131.5,249.22):
        ds=[]
        for i,r,t in _w16_poses():
            R=r@turn(deg)
            if (m,deg,i)==(26,45,0): sys.setprofile(inspect_grid)
            q=seat((vg_s+[0,12,0])@R.T+t,fg_s,u@R.T+t,a,R[:,2],
                   thresholds=MucosaGuideSeatingThresholds(.05,.35,.05,50,.5,5))
            sys.setprofile(None)
            diag=gd(q)
            assert q.status==diag['status']=='FAIL' and not diag['passed']
            assert 'FLANGE_UNDERCUT_EXCEEDED' in q.failure_reasons
            assert abs(q.bearing_contact_area_mm2-160)<1e-4
            ds.append(q.max_flange_undercut_depth_mm)
        assert max(abs(d-2) for d in ds)<1e-6
    print('ridge',len(a),'54 FAIL 2 mm / 160 mm2')
""")
thr_cd=CrestalDepthThresholds(0.,2.5,0.,1.5,2.5,1.8)
exec(part(B,'def wall(y','for k in (.999999'))
alpha=math.pi*1e-4
for k in (.999999,1.,1.000001):
    for typ,y,dy in [('strip',0,2*math.sin(alpha)*k),('cap',2*math.cos(alpha*k),1.)]:
        flags=[]
        for i,r,t in _w16_poses():
            q=wall(y,dy)
            diag=cd([q])
            assert diag['status']==q.status and diag['passed']==q.passed
            if q.status=='UNKNOWN': assert q.mean_subcrestal_depth_mm is None
            if typ=='strip':
                assert q.status==('PASS' if k>1 else 'UNKNOWN')
                if k>1:
                    a=math.asin(dy/2)
                    assert abs(q.mean_subcrestal_depth_mm-.5-math.tan(a/2)/a)<1e-10
            flags.append(q.status[0])
        print(typ,k,''.join(flags))
PY
done
for kind in python slicer; do
  exe="$V/python"
  if [ "$kind" = slicer ]; then exe="$S"; fi
  guard "$kind" "$exe" -u - <<PY
$common
$pits
from ivn import drill_key_qc as dk
old=types.ModuleType('old_dk')
sys.modules[old.__name__]=old
exec(subprocess.check_output(['/usr/bin/arch','-arm64','/usr/bin/git','show','03987d89:ivn/drill_key_qc.py']),vars(old))
def trace(frame,event,res):
    if event!='return': return
    name=frame.f_code.co_name
    if name=='_disk_interior_penetrates_closed_component_3d':
        d=frame.f_locals
        print('section',len(d['segs_pos']),len(d['segs_neg']),len(d['clipped_in']),res)
    if name=='_point_near_component_boundary_3d':
        print('on boundary',frame.f_locals['p_w'].round(10).tolist(),res)
v,f=pits(1.5,9.02)
for mod in (old,dk):
    out=[]
    for i,r,t in _w16_poses():
        if i==0 and mod is dk: sys.setprofile(trace)
        q=mod.evaluate_guided_mouth_opening_and_key_qc(
          mod.GuidedHandpieceStackSpec("R46",tuple(t),tuple(-r[:,2]),9.,4.,0.,3.,20.,13.,5.,6.),
          thresholds=mod.MouthOpeningClearanceThresholds(48,2,0,15),
          adjacent_teeth_vertices_lps=v@r.T+t,adjacent_teeth_faces=f)
        sys.setprofile(None)
        out.append(q.status[0])
        if i==0: print(mod.__name__,q.drill_key_min_clearance_mm,q.drill_key_solid_overlap,q.status)
    print(''.join(out))
thr_cd=CrestalDepthThresholds(0.,2.5,0.,1.5,2.5,1.8)
exec(part(B,'def wall(y','for k in (.999999'))
y=2*math.cos(math.pi*1e-4)
print('y',y,'analytic',math.acos(y/2)/math.pi)
for i,r,t in _w16_poses():
    q=wall(y,1.)
    if q.passed: print(i,q.perimeter_coverage_fraction,q.mean_subcrestal_depth_mm,cd([q])['status'])
PY
done
for kind in python slicer; do
  exe="$V/python"
  gitcmd="'git'"
  if [ "$kind" = slicer ]; then
    exe="$S"
    gitcmd="'/usr/bin/arch','-arm64','/usr/bin/git'"
  fi
  guard "$kind" "$exe" -u - <<PY
$common
old=types.ModuleType('old_mg')
sys.modules[old.__name__]=old
exec(subprocess.check_output([$gitcmd,'show','03987d89:ivn/mucosa_guide_qc.py']),vars(old))
exec(part(B,'import copy,dataclasses,json,gc','    rep=topo(v,f)')+
     part(B,'    u,a=_extract_clean_real_ios_roi','    for rad in (1.5,2.,8.):')+"""
    for rad in (1.5,2.,8.):
        u,a=patch(v,f,rad)
        rows=[]
        for lib in (old,mg):
            thr=lib.MucosaGuideSeatingThresholds(.05,.35,.05,1.,2.,1.)
            start=time.perf_counter()
            q=lib.evaluate_mucosa_guide_seating_qc(u+[0,0,.2],a[:,[0,2,1]],u,a,(0.,0.,1.),thresholds=thr)
            rows.append((q.status,round(q.max_flange_undercut_depth_mm,6),round(time.perf_counter()-start,3)))
        assert rows[0][:2]==rows[1][:2] and q.mesh_topology_valid and gd(q)['status']==q.status
        print(name,rad,len(a),*rows[1][:2],rows[0][2],rows[1][2])
    del m,v,f
    gc.collect()
""")
PY
done
```
</details>

<details>
<summary>Exact replay output · identical geometry rows shown once</summary>

Each run printed its runtime and module paths first. P, F and U mean PASS, FAIL and UNKNOWN, ordered from pose 0 through 8. The first three rows give pit spacing, roof height, faces, volume and outcomes at heights 0 and 1e−13 mm. The grid trace counts oversized, upward and overhung faces among those oversized.

```text
3.14.6 /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2173/ivn/__init__.py /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2173/slicer/ImplantVN/ImplantVNLib/__init__.py
3.9.10 /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2173/ivn/__init__.py /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2173/slicer/ImplantVN/ImplantVNLib/__init__.py
1.5 9.02 34 128.853333 PFFFFFFFF PFFFFFFFF
1.49999999985 11 34 213.333333 PFFFFFFFF PFFFFFFFF
1.4 9.02 34 128.853333 FFFFFFFFF FFFFFFFFF
wedge 1 0 FFFFFFFFF FFFFFFFFF
rim 1 0 PPPPPPPPP PPPPPPPPP
cap 1 0 PPPPPPPPP PPPPPPPPP
wedge 1 31.7 FFFFFFFFF FFFFFFFFF
rim 1 31.7 PPPPPPPPP PPPPPPPPP
cap 1 31.7 PPPPPPPPP PPPPPPPPP
wedge 0.001 113.8 FFFFFFFFF FFFFFFFFF
rim 0.001 113.8 PPPPPPPPP PPPPPPPPP
cap 0.001 113.8 PPPPPPPPP PPPPPPPPP
wedge 1e-06 277.9 FFFFFFFFF FFFFFFFFF
rim 1e-06 277.9 PPPPPPPPP PPPPPPPPP
cap 1e-06 277.9 PPPPPPPPP PPPPPPPPP
ridge 28 54 FAIL 2 mm / 160 mm2
grid 22 22 22
ridge 328 54 FAIL 2 mm / 160 mm2
ridge 580 54 FAIL 2 mm / 160 mm2
strip 0.999999 UUUUUUUUU
cap 0.999999 UUUUUUUUU
strip 1.0 UUUUUUUUU
cap 1.0 UUUUUUUUP
strip 1.000001 PPPPPPPPP
cap 1.000001 PPPPPPPPP
old_dk 0.0 True FAIL
FFFFFFFFF
on boundary [-0.0, -0.0, 9.0] True
on boundary [0.0, -1.4999999998, 9.0] True
on boundary [0.0, 1.4999999998, 9.0] True
section 16 16 0 False
ivn.drill_key_qc 0.0 False PASS
PFFFFFFFF
y 1.9999999013039569 analytic 9.999999995785713e-05
8 0.00010000001491880253 0.5000000657973755 PASS
```

Bundle rows marked 116 give face count and key, handpiece and collision clearances in mm. Rows marked 115 give faces, offset, status, diagnostics passed, bearing area and undercut. Other rows give radius, faces, status, undercut in mm and elapsed seconds for 03987d89 then R3.

```text
3.14.6 /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2173/ivn/__init__.py /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2173/slicer/ImplantVN/ImplantVNLib/__init__.py
133 both OK
real_lower 116 34669 5.927153 4.024729 -1.0
real_lower 115 17741 0.2 PASS True 100.27577 0.0
real_lower 115 17741 -0.35 FAIL False 0.0 0.0
real_lower 1.5 1171 FAIL 0.002201 0.223 0.225
real_lower 2.0 2140 FAIL 0.041781 0.431 0.433
real_lower 8.0 45818 FAIL 11.830097 10.66 10.734
real_upper 116 24102 7.059484 5.086255 -1.0
real_upper 115 8554 0.2 PASS True 97.7888 0.0
real_upper 115 8554 -0.35 FAIL False 0.0 0.0
real_upper 1.5 801 FAIL 0.922055 0.744 0.745
real_upper 2.0 1368 FAIL 2.572507 1.298 1.298
real_upper 8.0 17296 FAIL 13.960722 6.609 6.691
3.9.10 /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2173/ivn/__init__.py /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2173/slicer/ImplantVN/ImplantVNLib/__init__.py
133 both OK
real_lower 116 34669 5.927153 4.024729 -1.0
real_lower 115 17741 0.2 PASS True 100.27577 0.0
real_lower 115 17741 -0.35 FAIL False 0.0 0.0
real_lower 1.5 1171 FAIL 0.002201 0.586 0.589
real_lower 2.0 2140 FAIL 0.041781 1.147 1.132
real_lower 8.0 45818 FAIL 11.830097 27.723 27.668
real_upper 116 24102 7.059484 5.086255 -1.0
real_upper 115 8554 0.2 PASS True 97.7888 0.0
real_upper 115 8554 -0.35 FAIL False 0.0 0.0
real_upper 1.5 801 FAIL 0.922055 1.918 1.902
real_upper 2.0 1368 FAIL 2.572507 3.334 3.323
real_upper 8.0 17296 FAIL 13.960722 17.12 16.829
```
</details>
