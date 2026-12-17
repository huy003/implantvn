VERDICT: FAIL

Audited Commit SHA: 2f555410
Main Base SHA: 446ec97c
Finding Counts: P0: 2 | P1: 1 | P2: 3 | P3: 1

# AUDIT-V2174R · Independent safety re-audit

**Hold integration.** Both runtimes presented an overlapping pair and reversed a witnessed canal rejection in 9/9 rigid poses. All 49 requested tests passed. The thresholds below are synthetic regression controls.

## Open findings

**P0-1 · Replay misses the start of a wider apical dome.** `ivn/planner.py:2512–2575` uses `ivn/catalog_select.py:420–469`. `ivn/safety_link.py:1000–1060` extends the taper to the tip. A matching schema-11 review supplies Ø4→6, length 10, dome 2. At depth 8 the radius is 3. A parallel Ø4 neighbor ending there at separation 4.9 overlaps by **0.1 mm**. With the same plan and review, planner → adapter gives (distance, overlap, violations, presented) **(0, true, 2, 0) → (0.099504, false, 0, 1)**. At separation 5.25 both present. Share the full segment builder across both callers, including short segments.

**P0-2 · Adapter-only profile disappears from its returned plan.** `ivn/decision/adapter.py:749–801,954–985,1132` measures the keyword dimensions but returns the original bare plan. At depth 0.5 the Ø8 H2 collar radius is 3.5 and both canal witnesses are at radius 3. Replaying the serialized result with unchanged masks, path and config, relying on its plan for geometry, changes mask/path from **0/−1.208619 with both collisions to 0.496/0.75 mm with neither**. Presented changes from 0 to 1. Binding the fields first preserves rejection. Persist resolved dimensions before constructing the candidate or reject incomplete inputs.

**P1-1 · Commercial validation still admits identifiers.** `ivn/catalog.py:976–980,1270–1302` misses the grouped digits, decimal suffix and parenthesized telephone in the probe. Each synthetic source note is blocked by `validate_clean_identifier` yet returns **READY_FOR_L6, phi_detected=False, clinic_unlock_allowed=True**. Apply the shared telephone and digit-run checks to free text and keys while preserving valid timestamps and technical dimensions.

| ID | Reproduction and consequence on both runtimes | Correction |
|---|---|---|
| P2-1 | `ivn/safety_link.py:824–852,972–982` accepts a previous Ø4 drill-mask result after switching to default Ø8 at M(13,17.5) if its diameter is omitted. Combined 0.496, false versus measured 0, true. Explicit mismatch raises. Direct API only, both volume callers pass the diameter. | Require measured envelope provenance on reuse. |
| P2-2 | `ivn/decision/adapter.py:794–849` applies Ø8 over the full 10 mm. At z=12, 5 mm beyond the collar, the path stays 0.75 mm clear. Planner mask 0.496, false, presented 1 becomes 0, true, presented 0. | Use planner body plus local frustum for mask replay. This is conservative over-rejection. |
| P2-3 | `ivn/geom/geometry.py:976–980,1025–1051` changes ring basis at absolute local axis x=0.9. At step 0.25, the same voxel yields 0.414 or 0.390 across poses, flipping the 0.392 gate. Replay rejected 5/9 on 3.14 and 6/9 on 3.9. | Stabilize basis selection at the floating-point tie and share axis input. |
| P3-1 | `ios_close_step.py:407–447` selects the first same-name mesh. Appending a second scan 15 mm away returns the previous closure with a warm cache and None after clearing it. No downstream decision demonstrated. | Reject ambiguous names before cache lookup. |

## Prior findings and controls

- `dede4b31`, `433b71e3`, `2f555410` close the original V2174 reviewed replay, profile equality/copy/serialization and bare-plan mismatch. W16 straight collars, catalog mutations, single-scan replacement, midline ambiguity, shear and strict segmentation JSON pass. The original four catalog bypass classes, ULP lengths, flush FOV and both P3 fixtures pass. Wider coverage exposed the variants above.
- V2164R2 P0-1 and P1-1/2 pass through both volume callers. P1-3 tests 04/10/16 now check protective measurements, constructor rejection and malformed rows separately. P2-1…5 pass for 125³/126³ sampling, raw budget caps, step-preserving copies, unconfigured drill data and positive collision clearance. No contract edits or relaxed decision thresholds observed.
- Both local bundles on both interpreters passed nine transformed FDI, affine, synthetic pair and out-of-volume drill checks. At poses 0 and 8 the actual lower canal and upper teeth proxy both detected the collar, with clear Ø4 controls. Headless module checks only. GUI, Windows and clinical validation remain open.

## Verification record

Final `main` advanced from `92d3d06d` to `446ec97c`. The two diffs were silent and all Git checks exited 0. The paths below are the tracked equivalents of the four requested suites.

```sh
git rev-parse HEAD main &&
git merge-base main HEAD &&
git diff --stat main...HEAD -- tests/contracts/ &&
git diff --check main...HEAD &&
git merge-tree --write-tree main HEAD
```
```text
2f5554107ee1da1059ba222a5596552f437c1248
446ec97c3ee244a45fab6c638d651df704d2570d
98bf92305b116069ba3393cae6cd15fbc82a53c7
5cac8bc41a3e88c012043d12ab0b3bedcdc15701
```

<details><summary>Guarded commands and results, including the in-memory compatibility check</summary>

Run from the audited worktree in zsh. The unified WP gate passes. Running the older V2-164 gate against the entire unified diff additionally requires REAL_CASES in its original mailbox file and exits 1. That bookkeeping result is separate from measured findings.

```sh
export LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
export IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles
export PYTHONPATH="$PWD:$PWD/slicer/ImplantVN"
V=/Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin
S="$HOME/Applications/Slicer.app/Contents/bin/PythonSlicer"
G="$HOME/Desktop/implant/orchestrator-poc/ivn_team/resource_guard.py"
"$V/python" "$G" --kind python --wait -- "$V/pytest" -q tests/test_v2_174_xa_main_w16_p0_planner_catalog_slicer_hotfix.py tests/test_v2_164_decision_adapter_p0_apex_and_drill_mask_hotfix.py tests/contracts/test_de03_adapter.py tests/e2e/test_e2e_r46_r16.py
"$V/python" "$G" --kind python --wait -- /bin/zsh -ec '
V=/Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin
"$V/python" scripts/check_portability.py ivn slicer scripts
"$V/python" scripts/check_windows_readiness.py ivn slicer scripts
git diff --check main...HEAD
"$V/python" scripts/check_wp_gate.py --wp V2-174-P0-W16-PLANNER-SLICER --base main
"$V/python" scripts/check_wp_gate.py --wp V2-164 --base main
'
```
```text
.................................................                        [100%]
49 passed in 46.41s
OK: 0 portability violations found.
Windows readiness: 286 files, 0 findings (advisory)
OK: WP V2-174-P0-W16-PLANNER-SLICER passed anti-shortcut & anti-overfit gate.
FAIL: WP V2-164 blocked by WP gate:
  - REAL_CASES must report verified results on BOTH real_lower and real_upper.
  - REAL_CASES must record real Slicer/PythonSlicer or module bench outcome.
```

Additional in-process import simulation for V2164R2 P1-3. Loading only the changed production modules against HEAD's old E2E draft fixture gave `2 failed, 47 passed in 33.32s` because the draft retained approved child records. The merge tree also updates that fixture. Loading it together with the 12 Python modules gave the following result. Subprocesses still use the checkout.

```sh
"$V/python" "$G" --kind python --wait -- "$V/python" - tests/test_v2_174_xa_main_w16_p0_planner_catalog_slicer_hotfix.py tests/test_v2_164_decision_adapter_p0_apex_and_drill_mask_hotfix.py tests/contracts/test_de03_adapter.py tests/e2e/test_e2e_r46_r16.py <<'PY'
import sys,subprocess,importlib.util,importlib.abc,pathlib,pytest
tree=subprocess.check_output(['git','merge-tree','--write-tree','main','HEAD'],text=True).strip()
paths=subprocess.check_output(['git','diff','--name-only','HEAD',tree,'--','ivn','slicer/ImplantVN/ImplantVNLib'],text=True).splitlines()
mods={p.removesuffix('.py').removeprefix('slicer/ImplantVN/').replace('/','.'):p for p in paths if p.endswith('.py')}
class Overlay(importlib.abc.MetaPathFinder,importlib.abc.Loader):
    def find_spec(self,fullname,path,target=None):
        if fullname in mods: return importlib.util.spec_from_loader(fullname,self)
    def exec_module(self,m):
        f=mods[m.__name__]
        m.__file__=str(pathlib.Path(f).resolve())
        exec(compile(subprocess.check_output(['git','show',tree+':'+f]),m.__file__,'exec'),vars(m))
mods['test_e2e_r46_r16']='tests/e2e/test_e2e_r46_r16.py'
sys.meta_path.insert(0,Overlay())
import test_e2e_r46_r16
print(tree,len(mods),flush=True)
sys.exit(pytest.main(['-q','--tb=short']+sys.argv[1:]))
PY
```
```text
5cac8bc41a3e88c012043d12ab0b3bedcdc15701 13
.................................................                        [100%]
49 passed in 52.42s
```

</details>

<details><summary>Exact inline probe and stdout for both interpreters</summary>

Use the same shell environment. The probe imports fixture helpers in memory. Each counted row gives the number of poses, scenario and two result tuples. The last tuple element is the presented count. Bundle rows end with the pair hit and drill null counts, followed by mask results in planner, adapter order.

```sh
export DIFFPY="$(git diff --name-only main...HEAD -- '*.py')"
probe=$(cat <<'PY'
import sys, ast, os, pathlib, ivn, ImplantVNLib, numpy as np
print(sys.version.split()[0], np.__version__, ivn.__file__, ImplantVNLib.__file__,flush=True)
assert pathlib.Path(ivn.__file__).resolve().parent.parent == pathlib.Path.cwd()
f = os.environ['DIFFPY'].splitlines()
for p in f: ast.parse(pathlib.Path(p).read_text(encoding='utf-8'),p,feature_version=(3,9))
print('PY39_AST_OK',len(f),flush=True)
import json
from pathlib import Path
from unittest.mock import patch
from dataclasses import replace
from scipy.spatial.transform import Rotation
from ivn.catalog import *
from ivn.decision import *
from ivn.decision.adapter import AdapterMeasurementConfig, build_candidate
from ivn.geom.dicom_io import Volume
from ivn.geom.grid import LabelMap
from ivn.multi_implant import ImplantSolid
from ivn.planner import *
from ivn.safety_link import *
from ivn.guide import SleeveSpec, DrillKitSpec
from ivn.canal import CanalPath
import ivn.frames as fr
T=next(Path("tests").glob("test_v2_174*.py"))
m=ast.parse(T.read_text(encoding="utf-8"))
m.body=[x for x in m.body if isinstance(x,ast.FunctionDef) and x.name.startswith("_")]
exec(compile("from __future__ import annotations\n"+ast.unparse(m),str(T),"exec"))
SYNTH_REVIEWER="SYNTHETIC-REVIEWER-1"
from collections import Counter
from ivn.phi_f06_guard import validate_clean_identifier,PhiF06GuardError
from types import SimpleNamespace
from ImplantVNLib.logic.ios_close_step import cad_mesh_for
from ImplantVNLib.logic.demo_case import MeshData
D="pair_min_surface_distance_mm"; K="clearance_canal_mm"
rules=[Constraint("o","pair_overlap","==",False,source="fixture"),Constraint("d",D,">=",.05,source="fixture"),Constraint("v","pair_violation_count","==",0,source="fixture")]
def show(c,keys,r):
    return tuple(round(x,6) if type(x)==float else x for x in (c.metrics[k] for k in keys))+(len(_decide_single(c,r,keys[0]).presented),)
base=dict(units="mm",catalog_version="1")
def rv(**kw):
    g=dict(component="implant",diameter_mm=4,length_mm=10,**kw)
    return review_catalog(dict(base,schema_version=11,components=[dict(g,catalog_ref="R")]),dict(base,items=[dict(g,ref="R")]))
cat=CatalogItem("M","X","R",4,10,"standard","P")
kw=dict(platform_diameter_mm=8,collar_height_mm=2,apex_diameter_mm=3)
counts=Counter()
for n,R,t in _se3_poses_1000mm():
    A=np.eye(4); A[:3,:3]=.25*R; A[:3,3]=t
    v=_make_volume(A); pt=lambda *x: tuple(R@x+t)
    e=pt(10,10,5); ax=tuple(R[:,2]); bl=tuple(R[:,1])
    p=ImplantPlan("standard",4,10,e,ax,"none",None,"R")
    def planner(s,lm=None,axis=ax,step=.1):
        inp=_make_planner_input(vol=v,platform_lps=e,axis_lps=axis,bl_dir_lps=bl,catalog=(cat,),safety=s,mandibular_canal=lm,surface_step_mm=step)
        return plan_with_diagnostics(inp).candidates[0]
    def replay(plan,s,lm=None,step=.1,**w):
        masks={} if lm is None else {"mandibular_canal":lm}
        keys=() if lm is None else (K,"clearance_canal_effective_mm","collision_canal")
        return build_candidate("q",plan,v,masks,metric_names=keys+s.enabled_metric_names(),config=AdapterMeasurementConfig(0,1,bl,(0,5,10),step),safety=s,**w)
    for x in (14.9,15.25):
        adj=ImplantSolid.cylinder("N",pt(x,10,7),ax,6,4)
        s=SafetyLinkConfig(pairs=PairSafetyConfig((adj,),.05,15),catalog_review=rv(apex_diameter_mm=6,apical_dome_height_mm=2))
        a=planner(s); assert (a.plan.apex_diameter_mm,a.plan.apical_dome_height_mm)==(6,2)
        b=replay(a.plan,s)
        ks=(D,"pair_overlap","pair_violation_count")
        counts[x,show(a,ks,rules),show(b,ks,rules)]+=1
    for z in (5.5,12):
        lm=_line_mask(v,13,z)
        s=SafetyLinkConfig(canal=CanalSafetyConfig(CanalPath([pt(13,5,z),pt(13,15,z)],.25)))
        ks=(K,"clearance_canal_effective_mm","collision_canal")+s.enabled_metric_names()
        r=[Constraint("c"+k,k,">=" if k.startswith("clearance") else "==",.25 if k.startswith("clearance") else False,source="fixture") for k in ks]
        f=lambda c:show(c,(K,"collision_canal","clearance_canal_path_mm","collision_canal_path","clearance_canal_min_effective_mm"),r)
        sr=replace(s,catalog_review=rv(**kw))
        a=planner(sr,lm); b=replay(ImplantPlan.from_dict(replace(a.plan).to_dict()),sr,lm)
        assert a.plan!=p and a.plan.platform_diameter_mm==8 and not sr.catalog_review.implants[0].matches(p)
        counts["review",z,f(a),f(b)]+=1
        if z==5.5:
            c=replay(p,s,lm,**kw)
            counts["kwargs",c.plan==p,f(c),f(replay(ImplantPlan.from_dict(c.plan.to_dict()),s,lm))]+=1
    mask=np.zeros(v.data.shape,bool); mask[20,52,40]=1
    lm=LabelMap(mask,A); s=SafetyLinkConfig()
    a=planner(s,lm,tuple(R@[.9,0,np.sqrt(.19)]),.25); b=replay(a.plan,s,lm,.25)
    r=[Constraint("canal",K,">=",.392,source="fixture")]
    counts["axis",show(a,(K,),r),show(b,(K,),r)]+=1
for row,num in counts.items(): print(num,row)
for val in ("fixture","Card 4111222233334444","Card 4111 2222 3333 4444","Tel (212) 555-0100","REF 12345678901234.0","ᴍɪꜱᴄʜ ᴅ2","no patient data: TEST"):
    c,k=_valid_commercial_bundle(); c["source_note"]=val
    with patch.object(Path,"is_file",return_value=True),patch.object(Path,"read_text",side_effect=[json.dumps(c),json.dumps(k)]):
        rep=validate_commercial_catalog_bundle("c.json","k.json")
    try: validate_clean_identifier(val,field_name="source_note"); guard="ok"
    except PhiF06GuardError as ex: guard=str(ex).split()[-1]
    print(val,guard,rep["status"],rep["phi_detected"],rep["clinic_unlock_allowed"])
verts,faces=_open_hemisphere_mesh()
b=SimpleNamespace(meshes=[MeshData("ios",verts,faces)],cad_meshes={},meta={})
old=cad_mesh_for(b,"ios"); assert old is not None
b.meshes.append(MeshData("ios",verts+[15,0,0],faces))
print("duplicate warm returns first",cad_mesh_for(b,"ios") is old)
b.cad_meshes.clear()
print("duplicate cold returns None",cad_mesh_for(b,"ios") is None)
p=ImplantPlan("standard",4,10,(10,10,5),(0,0,1),"none",None,"R",8,2,4,0)
v=_make_volume(); lm=_line_mask(v,13,17.5)
path=CanalPath([(10,5,24),(10,15,24)],.25)
def sc(d):
    return SafetyLinkConfig(canal=CanalSafetyConfig(path,DrillSafetyConfig(SleeveSpec(9,10,5,2),DrillKitSpec(3),d)))
def drill(d):
    return build_candidate("q",p,v,{"mandibular_canal":lm},metric_names=("clearance_canal_mm","clearance_canal_effective_mm","collision_canal")+sc(d).enabled_metric_names(),config=AdapterMeasurementConfig(0,1,(1,0,0),(0,5,10)),safety=sc(d)).metrics
a=drill(4); b=drill(None)
def result(x):
    return tuple(x[k] for k in DRILL_METRICS+COMBINED_METRICS)
args=dict(error_budget_mm=0,mask_canal_supplied=True,mask_canal_mm=a["clearance_canal_mm"],mask_canal_effective_mm=a["clearance_canal_effective_mm"],mask_canal_collision=a["collision_canal"],drill_mask_canal_supplied=True,drill_mask_canal_mm=a["clearance_drill_canal_mm"],drill_mask_canal_effective_mm=a["clearance_drill_canal_effective_mm"],drill_mask_canal_collision=a["collision_drill_canal"])
print("drill 4/default/reused",result(a),result(b),result(measure_safety(p,sc(None),**args).metrics),flush=True)
try: measure_safety(p,sc(None),drill_mask_envelope_diameter_mm=4,**args)
except SafetyLinkError: print("diameter stated: rejected",flush=True)
for fn in ast.parse(T.read_text(encoding="utf-8")).body:
    if isinstance(fn,ast.FunctionDef) and fn.name.startswith("test_audit_v2174_p2_1_"):
        exec(ast.unparse(fn)); globals()[fn.name]()
        print("ULP and flush controls passed",flush=True)
from ImplantVNLib.logic.real_sample import get_real_bundle
from ImplantVNLib.logic.real_fdi import suggest_edentulous_site
from ImplantVNLib.logic.mrml_bridge import ijk_lps_to_ijk_ras as ras, ijk_ras_to_ijk_lps as lps
import gc
def real(key,jaw):
    b=get_real_bundle(key)
    fdis=[]; hits=[]; nulls=[]; errs=[]
    a=b.volume_affine_lps
    sp=np.linalg.norm(a[:3,:3],axis=0)
    k,j,i=b.volume_data.shape
    bone=b.masks['mandible' if jaw=='lower' else 'maxilla_skull']
    kk,jj,ii=np.nonzero(bone)
    h=len(ii)//2
    ijk=np.array([ii[h],jj[h],kk[h],1.])
    del kk,jj,ii
    for n,R,t in _se3_poses_1000mm():
        tf=np.eye(4); tf[:3,:3]=R; tf[:3,3]=t
        A=tf@a
        errs.append(float(np.max(abs(lps(ras(A))-A))))
        f=suggest_edentulous_site(b.masks[jaw+'_teeth'],A,jaw,superior_axis_lps=R[:,2])
        fdis.append(f['suggested_fdi'])
        vol=Volume(b.volume_data,A,tuple(sp),'demo',{})
        e=(A@ijk)[:3]; ax=A[:3,2]/sp[2]; bl=A[:3,0]/sp[0]
        plan=ImplantPlan('standard',4,10,tuple(e),tuple(ax),'none',None,'R',8,2,2,0)
        cfg=AdapterMeasurementConfig(0,1,tuple(bl),(0,5,10),.25)
        adj=ImplantSolid.cylinder('N',tuple(e+3.9*bl+2*ax),tuple(ax),6,4)
        s=SafetyLinkConfig(pairs=PairSafetyConfig((adj,),.05,15))
        q=build_candidate('r',ImplantPlan.from_dict(plan.to_dict()),vol,{},metric_names=s.enabled_metric_names(),config=cfg,safety=s)
        hits.append(q.metrics['pair_overlap'] and q.metrics['pair_min_surface_distance_mm']==0)
        end=(A@np.array([i//2,j//2,k-1,1.]))[:3]
        path=CanalPath([end-10*bl,end-8*bl],.25)
        s=SafetyLinkConfig(canal=CanalSafetyConfig(path,DrillSafetyConfig(SleeveSpec(9,10,5,2),DrillKitSpec(3))))
        d=build_candidate('d',replace(plan,platform_lps=tuple(end-11*ax)),vol,{},metric_names=s.enabled_metric_names(),config=cfg,safety=s)
        nulls.append(d.metrics['clearance_canal_path_mm'] is not None and all(d.metrics[x] is None for x in DRILL_METRICS+COMBINED_METRICS))
    print(key,(k,j,i),len(b.masks),max(errs),fdis,sum(hits),sum(nulls),flush=True)
for key,jaw in [('real_lower','lower'),('real_upper','upper')]:
    real(key,jaw)
    gc.collect()
def check(key,bone,risk,mask,k,site):
    b=get_real_bundle(key); a=b.volume_affine_lps; sp=np.linalg.norm(a[:3,:3],axis=0)
    kk,jj,ii=np.nonzero(b.masks[risk]); nk,_,ni=b.volume_data.shape
    right=(ni-1-ii.max())*sp[0]>=9
    ids=np.flatnonzero(ii==(ii.max() if right else ii.min())); h=ids[len(ids)//2]
    anchor=np.array([ii[h],jj[h],kk[h],1.])
    for n,R,t in list(_se3_poses_1000mm())[::8]:
        tf=np.eye(4); tf[:3,:3]=R; tf[:3,3]=t
        A=tf@a; v=Volume(b.volume_data,A,tuple(sp),'demo',{})
        bl=A[:3,0]/sp[0]; ax=A[:3,2]/sp[2]*(1 if (nk-1-kk[h])*sp[2]>=9.5 else -1)
        pos=(A@anchor)[:3]+(3.95 if right else -3.95)*bl
        cat=tuple(CatalogItem("M","X",str(d),4,8,"standard","P",3,d,2 if d==8 else 0) for d in (8,4))
        m={"bone":LabelMap(b.masks[bone],A),mask:LabelMap(b.masks[risk],A)}
        inp=_make_planner_input(vol=v,platform_lps=tuple(pos),axis_lps=tuple(ax),bl_dir_lps=tuple(bl),catalog=cat,surface_step_mm=.1)
        inp=replace(inp,masks=AnatomyMasks(**m),prosthetic=replace(inp.prosthetic,site_fdi=site))
        ks=("collision_"+k,"clearance_"+k+"_mm")
        results={}
        for c in plan_with_diagnostics(inp).candidates:
            r=build_candidate("r",c.plan,v,m,metric_names=ks,config=AdapterMeasurementConfig(0,1,tuple(bl),(0,4,8)))
            results[c.plan.catalog_ref]=[tuple(q.metrics[x] for x in ks) for q in (c,r)]
        print(key,n,results,flush=True)
check("real_lower","mandible","mandibular_canal","mandibular_canal","canal",46)
gc.collect()
check("real_upper","maxilla_skull","upper_teeth","adjacent_roots","root",16)
PY
)
"$V/python" "$G" --kind python --wait -- "$V/python" - <<<"$probe"
"$V/python" "$G" --kind slicer --wait -- "$S" - <<<"$probe"
```
```text
3.14.6 2.5.5 /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2174/ivn/__init__.py /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2174/slicer/ImplantVN/ImplantVNLib/__init__.py
PY39_AST_OK 13
9 (14.9, (0.0, True, 2, 0), (0.099504, False, 0, 1))
9 (15.25, (0.25, False, 0, 1), (0.447767, False, 0, 1))
9 ('review', 5.5, (0.0, True, -1.208619, True, -1.208619, 0), (0.0, True, -1.208619, True, -1.208619, 0))
9 ('kwargs', True, (0.0, True, -1.208619, True, -1.208619, 0), (0.496, False, 0.75, False, 0.496, 1))
9 ('review', 12, (0.496, False, 0.75, False, 0.496, 1), (0.0, True, 0.75, False, 0.0, 0))
4 ('axis', (0.414, 1), (0.414, 1))
5 ('axis', (0.414, 1), (0.39, 0))
fixture ok READY_FOR_L6 False True
Card 4111222233334444 LONG_DIGIT_RUN_DETECTED INVALID_DATA True False
Card 4111 2222 3333 4444 LONG_DIGIT_RUN_DETECTED READY_FOR_L6 False True
Tel (212) 555-0100 PHI_PHONE_OR_SSN_DETECTED READY_FOR_L6 False True
REF 12345678901234.0 LONG_DIGIT_RUN_DETECTED READY_FOR_L6 False True
ᴍɪꜱᴄʜ ᴅ2 ok INVALID_DATA False False
no patient data: TEST PHI_MARKER_DETECTED INVALID_DATA True False
duplicate warm returns first True
duplicate cold returns None True
drill 4/default/reused (0.496, 0.496, False, 0.496) (0.0, 0.0, True, 0.0) (0.496, 0.496, False, 0.496)
diameter stated: rejected
ULP and flush controls passed
real_lower (450, 550, 550) 5 0.0 [47, 47, 47, 47, 47, 47, 47, 47, 47] 9 9
real_upper (262, 394, 394) 5 0.0 [25, 25, 25, 25, 25, 25, 25, 25, 25] 9 9
real_lower 0 {'8': [(True, 0.0), (True, 0.0)], '4': [(False, 1.533), (False, 1.533)]}
real_lower 8 {'8': [(True, 0.0), (True, 0.0)], '4': [(False, 1.533), (False, 1.533)]}
real_upper 0 {'8': [(True, 0.0), (True, 0.0)], '4': [(False, 1.273), (False, 1.273)]}
real_upper 8 {'8': [(True, 0.0), (True, 0.0)], '4': [(False, 1.273), (False, 1.273)]}
3.9.10 1.26.4 /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2174/ivn/__init__.py /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2174/slicer/ImplantVN/ImplantVNLib/__init__.py
PY39_AST_OK 13
9 (14.9, (0.0, True, 2, 0), (0.099504, False, 0, 1))
9 (15.25, (0.25, False, 0, 1), (0.447767, False, 0, 1))
9 ('review', 5.5, (0.0, True, -1.208619, True, -1.208619, 0), (0.0, True, -1.208619, True, -1.208619, 0))
9 ('kwargs', True, (0.0, True, -1.208619, True, -1.208619, 0), (0.496, False, 0.75, False, 0.496, 1))
9 ('review', 12, (0.496, False, 0.75, False, 0.496, 1), (0.0, True, 0.75, False, 0.0, 0))
3 ('axis', (0.414, 1), (0.414, 1))
3 ('axis', (0.414, 1), (0.39, 0))
3 ('axis', (0.39, 0), (0.39, 0))
fixture ok READY_FOR_L6 False True
Card 4111222233334444 LONG_DIGIT_RUN_DETECTED INVALID_DATA True False
Card 4111 2222 3333 4444 LONG_DIGIT_RUN_DETECTED READY_FOR_L6 False True
Tel (212) 555-0100 PHI_PHONE_OR_SSN_DETECTED READY_FOR_L6 False True
REF 12345678901234.0 LONG_DIGIT_RUN_DETECTED READY_FOR_L6 False True
ᴍɪꜱᴄʜ ᴅ2 ok INVALID_DATA False False
no patient data: TEST PHI_MARKER_DETECTED INVALID_DATA True False
duplicate warm returns first True
duplicate cold returns None True
drill 4/default/reused (0.496, 0.496, False, 0.496) (0.0, 0.0, True, 0.0) (0.496, 0.496, False, 0.496)
diameter stated: rejected
ULP and flush controls passed
real_lower (450, 550, 550) 5 0.0 [47, 47, 47, 47, 47, 47, 47, 47, 47] 9 9
real_upper (262, 394, 394) 5 0.0 [25, 25, 25, 25, 25, 25, 25, 25, 25] 9 9
real_lower 0 {'8': [(True, 0.0), (True, 0.0)], '4': [(False, 1.533), (False, 1.533)]}
real_lower 8 {'8': [(True, 0.0), (True, 0.0)], '4': [(False, 1.533), (False, 1.533)]}
real_upper 0 {'8': [(True, 0.0), (True, 0.0)], '4': [(False, 1.273), (False, 1.273)]}
real_upper 8 {'8': [(True, 0.0), (True, 0.0)], '4': [(False, 1.273), (False, 1.273)]}
```

</details>
