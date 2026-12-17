VERDICT: FAIL

Audited Commit SHA: 812b7398
Main Base SHA: 446ec97c
Finding Counts: P0: 0 | P1: 2 | P2: 1 | P3: 2

# AUDIT-V2169R2 · Independent sign-off

**Hold sign-off.** Both runtimes returned a positive canal clearance across a known gap and emitted synthetic identifying labels with `phi_free=True`. These are residual defects in existing routes. The final patch closes the specific Unicode vectors at the three patched validators. It changes no clinical threshold.

## Findings reproduced on both runtimes

| ID | Evidence, impact and action |
|---|---|
| **P1-1** | **Selected canal path is lost.** `ivn/safety_link.py:136–144,334–369` passes the mask to `ivn/canal.py:1129–1148,1186–1188` without `path`. A 5 mm gap at a 1 mm limit blocks both routes. Add a connected parallel segment 5 mm off the axis, outside the selected 2 mm radius plus 2 mm allowance. The unfiltered single component now supplies every station. Direct `path=P` still blocks and gives `None`, but `CanalSafetyConfig.from_mask` gives `clearance_canal_min_effective_mm=2.499999999998992`, identical to the intact control. This uses the public path measurement without an independent mask distance. Forward the selected path and test through `measure_safety`. |
| **P1-2** | **Identifier checks disagree at serialization.** `ivn/bridge.py:612–627,677–701`, `ivn/crown_tibase.py:1389–1404,1454–1478` and `multi_implant_step.py:627–642,691–716,1223` omit markers and scan email on text retaining nonspacing marks. `FullName: DEMO-Q7`, `Passport-TEST42`, `BN-TEST42`, `demo@123.vn` and `demo@exam\ufe0fple.org` all survive in **both** IDs with `PASS` and `phi_free=True`. The plain email control blocks. Graft/site summaries also echo full-name and passport markers (`ivn/graft_region.py:1153–1213`, `sinus_step.py:613–621,819`). The shared validator blocks these new bridge inputs but still accepts the prior small-cap, digit and ratio probes (`ivn/phi_f06_guard.py:335–350,434–494`). Unify these protections before serialization and keep the Vietnamese controls. |
| **P2-1** | **DICOM free-text blind spot.** After actual pydicom byte round trips, `PatientName: DEMO-Q7` survives in SR `ContentSequence[].TextValue` or CT `StudyDescription`. Both pass the de-identification evidence check and produce `[]` from the file-meta and dataset scans (`ivn/case_store.py:1230–1358,1408–1415`). Nested `PersonName` and a 70 KB encapsulated document are flagged. Check free text for explicit identifiers or require review. This probe tests scanner internals and shows no external disclosure. |
| **P3-1** | **Prior R P3-1 persists.** Without a path, mirrored 10 mm vertical excursions return 1 mm at a 0.5 mm corridor. Full-component centroids also reject an 8 mm slope over 26 mm with a single missing station while a flat control returns 1 mm (`ivn/canal.py:1263–1284`). Evaluate local excursion and slope separately. |
| **P3-2** | **Prior R P3-2 persists.** At XYZ rotation (25°, 40°, 15°), area `16 − 1e-12` mm² fails at the origin and passes after translation (1000,1000,1000) mm. Exact 16 passes and `16 − 5e-12` fails at both poses. This is near float64 resolution (`ivn/bridge.py:2845–2874`). Document the rounding envelope. |

## Prior findings and controls

- `920abf69` and `b8987724` implement the earlier fixes. `31213ac6` and `ccfdaf04` record audits. Original P1-1 staircases block in all five replays. Astra P1-05 holds when the caller passes the path. P1-1 above shows the remaining integration gap.
- Original P2-1 through P2-3 and Astra P1-09, P2-23/24 pass their strict JSON, symlink, overlap, UTF-8 and opaque DICOM cases. P2-4 and Astra P1-10 pass height, volume and uncertainty checks in `ivn/sinus_lift.py`. `ivn/sinus.py` is unchanged. The V2-96 fixture now matches its grid. Astra P2-30 and exact bridge/Ti-base controls pass.
- `812b7398` rejects residual non-ASCII letters after folding, non-ASCII decimal digits and mapped delimiters. The 48 original P1-2/P2-5 and R P1-1/P2-1 examples block at seven entries per runtime. Astra P1-11/P2-31 also pass in pytest. All 134 Vietnamese letters and both clean colon labels round-trip in NFC/NFD. Shared coverage remains partial as shown above. R P3-3 is closed in the targeted run. The pydicom 2.4 replay set explicit little-endian flags on synthetic datasets.
- **Local technical checks only.** On both runtimes, `real_lower` used the actual bilateral masks with constructed right-to-left station axes. Intact gaps were 0 mm and both in-memory 5 mm cuts blocked. Two `real_upper` air seeds returned RBH `UNKNOWN` and blocked lift. A separate synthetic 4 mm cone at upper spacing passed at 5% uncertainty and rejected 4.2 mm, 4.0000001 mm and 10.1% uncertainty. No clinical or workstation acceptance.
- Contract diff empty, merge simulation clean. Tests ran on HEAD. The requested suites passed 160. Additional regressions passed 387 with 16 warnings and one VTK skip. Both VTK comparisons passed separately under PythonSlicer. No source, test or contract edits.

<details>
<summary>Checkout, guarded static gates and pytest · exact zsh commands and output</summary>

Run all sections in the same zsh session using the environment below. The three diff-stat commands and `git diff --check` were silent. All commands exited 0. The third hash is the clean merge tree and the fourth is the common ancestor.

```zsh
cd /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2169
export LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 PYTEST_ADDOPTS="-p no:cacheprovider"
export IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles
export PYTHONPATH="$PWD:$PWD/slicer/ImplantVN"
V=/Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin
S=$HOME/Applications/Slicer.app/Contents/bin/PythonSlicer
G=$HOME/Desktop/implant/orchestrator-poc/ivn_team/resource_guard.py
guard() { "$V/python" "$G" --kind "$1" --wait -- "${@:2}"; }
git rev-parse HEAD
git rev-parse main
git diff --stat main...HEAD -- tests/contracts/
git merge-tree --write-tree main HEAD
git merge-base main HEAD
git log --format='%h' main..HEAD
git diff --stat main...HEAD -- ivn/sinus.py
git diff --stat b8987724..HEAD -- ivn/canal.py ivn/sinus.py ivn/sinus_lift.py ivn/case_store.py ivn/phi_f06_guard.py ivn/safety_link.py
```

```text
812b73983f62342b83426cff3b03ee5e6a38d2c1
446ec97c3ee244a45fab6c638d651df704d2570d
9eb0ae1eaecc9c58f3d7f5a929af7fb9c04403b1
0cb110ff501a52eb0aac3c5f44f4fc6c93c32f95
812b7398
ccfdaf04
b8987724
31213ac6
920abf69
```

```zsh
guard python "$V/python" scripts/check_portability.py ivn slicer scripts &&
guard python "$V/python" scripts/check_windows_readiness.py ivn slicer scripts &&
guard python git diff --check main...HEAD &&
guard python "$V/python" -c 'import ast,pathlib,subprocess
files=subprocess.check_output(["git","diff","--name-only","main...HEAD","--","*.py"],text=True).splitlines()
for f in files: ast.parse(pathlib.Path(f).read_text(encoding="utf-8"),filename=f,feature_version=(3,9))
print("AST_39_OK",len(files))' &&
guard python "$V/python" scripts/check_wp_gate.py --wp V2-169-P1-CANAL-CASESTORE --base main
```

```text
OK: 0 portability violations found.
Windows readiness: 276 files, 0 findings (advisory)
AST_39_OK 10
OK: WP V2-169-P1-CANAL-CASESTORE passed anti-shortcut & anti-overfit gate.
```

```zsh
files=(tests/test_v2_169*.py(N) tests/test_canal*.py(N) tests/test_case_store*.py(N))
printf '%s\n' "${files[@]}"
guard python "$V/pytest" -q "${files[@]}"
```

```text
tests/test_v2_169_astra_p1_canal_casestore_sinus_bridge_hotfix.py
tests/test_canal_bsr.py
tests/test_canal.py
tests/test_case_store_extra.py
........................................................................ [ 45%]
........................................................................ [ 90%]
................                                                         [100%]
160 passed in 5.69s
```

```zsh
guard python "$V/pytest" -q --disable-warnings -rs tests/test_v2_{96,103,120,127}_*.py tests/test_a1132_canal_prosthetic.py tests/test_crown_tibase.py tests/contracts/test_wp{01c_case_store,04b_sinus,11b_sinus_lift}.py
```

```text
........................................................................ [ 18%]
........................................................................ [ 37%]
........................................................................ [ 55%]
........................................................................ [ 74%]
........................................................s............... [ 92%]
............................                                             [100%]
=========================== short test summary info ============================
SKIPPED [1] tests/test_crown_tibase.py:215: cần VTK (runtime Slicer)
387 passed, 1 skipped, 16 warnings in 142.48s (0:02:22)
```

</details>

<details>
<summary>Dual-runtime reproducer and local bundles · exact inline command and output</summary>

The script reads fixture definitions at the audited SHA. All identifiers and documents in the probes are synthetic. Each run printed its own version line followed by the identical output shown once below.

```zsh
for kind in python slicer; do
  runtime=$V/python
  [[ $kind == slicer ]] && runtime=$S
  guard "$kind" "$runtime" - <<'PY' || exit $?
from __future__ import annotations
import ast,sys,unicodedata as ud
from pathlib import Path
sys.path[:0]=[str(Path.cwd()),str(Path.cwd()/"slicer/ImplantVN")]
import ivn
from ivn.safety_link import CanalSafetyConfig,SafetyLinkConfig,measure_safety,ImplantPlan
from ivn.phi_f06_guard import validate_clean_identifier as canonical,PhiF06GuardError
from ImplantVNLib.logic import sinus_step as su
from ivn.frames import assert_rigid
src=next(Path("tests").glob("test_v2_169*.py")).read_text(encoding="utf-8")
# Imports and fixtures only, excluding pytest and the test module's path setup.
lines=src.splitlines()
exec("\n".join(lines[37:52]+lines[53:55]+lines[62:220]+lines[858:955]))
assert Path(ivn.__file__).resolve()==Path.cwd()/"ivn/__init__.py"
F={n.name:n for n in ast.parse(src).body if isinstance(n,ast.FunctionDef)}
print(sys.version.split()[0],ivn.__file__,"pydicom",pydicom.__version__,flush=True)
bridge,crown=evaluate_bridge_connector_and_pontic_qc,verify_tibase_axial_seating_and_chimney_clearance
summary,graft=bridge_and_tibase_biomechanics_summary,estimate_particulate_graft_volume_and_mass
continuity,tent=canal_continuity_from_mask,evaluate_sinus_membrane_tenting_qc
def blocked(fn,exc,secret=None):
    try: fn()
    except exc as e:
        if secret: assert secret not in str(e)+repr(e)
        return True
    return False
A=_straight_lower_arch()
P=CanalPath(np.array([[2.,3.,3.],[18.,3.,3.]]),radii_mm=2.)
K=dict(site_s_mm=10.,window_mm=3.,max_gap_mm=1.)
plan=ImplantPlan("standard",3.,8.,(10.,3.,17.),(0.,0.,-1.),"none")
M=np.zeros((20,20,41),bool)
M[3,3,2:19]=True
for mode in ("intact","gap","detour"):
    if mode=="gap": M[3,3,8:13]=False
    if mode=="detour":
        M[3:9,3,[2,18]]=True
        M[8,3,2:19]=True
    lm=LabelMap(M.copy(),np.eye(4))
    direct=continuity(lm,A,path=P,**K)
    linked=CanalSafetyConfig.from_mask(P,lm,A,**K)
    def score(c):
        return measure_safety(plan,SafetyLinkConfig(canal=c),error_budget_mm=0.).metrics["clearance_canal_min_effective_mm"]
    print(mode,"direct/linked blocked",blocked(direct.require_continuous,GeometryError),
          blocked(linked.canal_continuity.require_continuous,GeometryError),"mm",score(CanalSafetyConfig(P,None,direct)),score(linked))
for opt in ({},{"use_path":True},{"mode":"tilted_zero_hop"},{"mode":"micro_step_default_corridor"},{"sp":.5,"max_gap":0.}):
    assert blocked(_build_staircase_continuity(**opt).require_continuous,GeometryError)
print("staircases blocked 5/5")
B,T=_box_mesh((0,0,-2),(10,4,2))
C,_=_box_mesh((-4,-4,0),(4,4,8))
def b(x): return bridge(B,T,span_start_lps=(0,2,0),span_end_lps=(10,2,0),occlusal_axis_lps=(0,1,0),min_connector_area_mm2=16.,min_section_modulus_mm3=32/3,min_occluso_gingival_height_mm=4.,bridge_id=x)
def c(x): return crown(C,T,tibase_platform_lps=(0,0,0),tibase_axis_lps=(0,0,1),chimney_radius_mm=2.,chimney_height_mm=5.,min_radial_wall_mm=2.,min_occlusal_cap_mm=3.,crown_id=x)
def g(x): return graft(C,T,bulk_packing_fraction=.65,overfill_factor=1.15,vial_unit_cc=.5,defect_id=x)
def echo(x):
    o=summary(bridge_qc=b(x),tibase_qc=c(x))
    assert o["overall_status"]=="PASS" and o["phi_free"] and o["bridge"]["bridge_id"]==o["tibase"]["crown_id"]==x
def sm(obj,k,x):
    o=replace(obj)
    object.__setattr__(o,k,x)
    if k=="defect_id": return su.sinus_and_graft_augmentation_summary(o)
    return summary(**{("bridge_qc" if k=="bridge_id" else "tibase_qc"):o})
bb,cc,gg=b("IMP-46"),c("IMP-46"),g("IMP-46")
cases=[]
for name,node in F.items():
    if name.startswith(("test_audit_r3_p1_1","test_audit_p1_2")):
        cases.extend(x[0] for x in ast.literal_eval(node.decorator_list[0].args[1]))
for x in cases:
    for f,e in [(b,BridgeError),(c,CrownTiBaseError),(g,GraftRegionError),
        (lambda x:sm(bb,"bridge_id",x),(ValueError,BridgeError)),
        (lambda x:sm(cc,"crown_id",x),(ValueError,CrownTiBaseError)),
        (lambda x:sm(gg,"defect_id",x),su.SinusAugmentationQCError),
        (lambda x:su.sinus_and_graft_augmentation_summary(gg,site_id=x),su.SinusAugmentationQCError)]:
        assert blocked(lambda:f(x),e,x)
print("prior blocked",len(cases),"x7")
vi=ast.literal_eval(F["test_audit_r3_all_134_vietnamese_letters_and_clean_labels_preserved_nfc_nfd"].body[3].value)
vi+=vi.upper()
assert len(vi)==134
for form in ("NFC","NFD"):
    for x in ["Hàm dưới: răng 46","Vị trí: răng 36"]+["vị_trí_"+vi[i:i+20] for i in range(0,len(vi),20)]: echo(ud.normalize(form,x))
print("Vietnamese 134 NFC/NFD PASS")
for x in ("PᴀtientName-Q7","xam_٨٥٠","C∶secret","FullName: DEMO-Q7","Passport-TEST42","BN-TEST42","demo@example.org","demo@123.vn","demo@exam\ufe0fple.org"):
    print(ascii(x),"canonical blocked",blocked(lambda:canonical(x),PhiF06GuardError),"echo+phi_free",not blocked(lambda:echo(x),(BridgeError,CrownTiBaseError,ValueError)))
for x in ("FullName-DEMO-Q7","Passport-TEST42"):
    out=su.sinus_and_graft_augmentation_summary(g(x),site_id=x)
    print(x,"site echoed+phi_free",out["site_id"]==x and out["phi_free"])
def status(R,t,delta):
    pose=np.eye(4)
    pose[:3,:3],pose[:3,3]=R,t
    assert_rigid(pose)
    a=math.sqrt(16.-delta)/2
    v,f=_box_mesh((0,-a,-a),(12,a,a))
    return bridge(v@R.T+t,f,span_start_lps=t,span_end_lps=t+12*R[:,0],occlusal_axis_lps=R[:,1],min_connector_area_mm2=16.,min_section_modulus_mm3=8.,min_occluso_gingival_height_mm=3.).overall_status
R=Rotation.from_euler("xyz",[25,40,15],degrees=True).as_matrix()
print("area",[status(R,t,d) for t in (np.zeros(3),np.full(3,1000.)) for d in (0.,1e-12,5e-12)])
for val in ('NaN','Infinity','-Infinity','1e400','-1e400'):
    assert blocked(lambda:cs._strict_json_loads('{"x":'+val+'}'),cs.CaseError)
assert blocked(lambda:cs._strict_json_loads(r'{"revoked":true,"revok\u0065d":false}'),cs.CaseError)
print("strict JSON blocked 6/6")
for key in ("clean","PersonName","EncapsulatedDocument","TextValue","StudyDescription"):
    ds=_make_base_dicom_dataset()
    if pydicom.__version__.startswith("2."):
        ds.is_implicit_VR=False
        ds.is_little_endian=True
    ds.PatientIdentityRemoved="YES"
    ds.DeidentificationMethod="TEST"
    token="PatientName: DEMO-Q7"
    if key=="StudyDescription": ds.StudyDescription=token
    if key=="EncapsulatedDocument": ds.EncapsulatedDocument=token.encode()+bytes(70000)
    if key in ("TextValue","PersonName"):
        ds.SOPClassUID=ds.file_meta.MediaStorageSOPClassUID="1.2.840.10008.5.1.4.1.1.88.11"
        item=Dataset()
        item.ValueType="TEXT" if key=="TextValue" else "PNAME"
        setattr(item,key,token)
        ds.ContentSequence=[item]
    buf=io.BytesIO(_serialize_dicom(ds))
    obj=pydicom.dcmread(buf,defer_size=cs._DICOM_DEFER_SIZE)
    findings=[]
    for part in (obj.file_meta,obj): cs._scan_dataset(part,"file_0001","IVN-Q7",findings)
    assert cs._has_deid_evidence(obj) and token not in repr(findings)
    if key=="TextValue": assert obj.ContentSequence[0].TextValue==token
    if key=="StudyDescription": assert obj.StudyDescription==token
    print(key,[f["tag"] for f in findings])
from ImplantVNLib.logic.real_sample import get_real_bundle
from ImplantVNLib.logic.implant_edit import estimated_view_pose
from ivn.geom.dicom_io import Volume
from scripts.slicer_sinus_graft_check import _air_seeds
def lower():
    r=get_real_bundle("real_lower")
    m=r.masks["mandibular_canal"]
    a=r.volume_affine_lps
    print(r.case_key,m.shape,int(m.sum()),flush=True)
    zyx=np.argwhere(m)
    lo=zyx.min(0)
    lab,n=ndimage.label(m[tuple(slice(l,h+1) for l,h in zip(lo,zyx.max(0)))],np.ones((3,3,3)))
    assert n==2
    for i in (1,2):
        ijk=(np.argwhere(lab==i)+lo)[:,::-1]
        pts=ijk@a[:3,:3].T+a[:3,3]
        ctr=pts.mean(0)
        site=40. if pts[:,0].mean()<(zyx[:,::-1].mean(0)@a[:3,:3].T+a[:3,3])[0] else 120.
        t=np.array([.8,-.6 if site==40 else .6,0.])
        s=np.arange(161.)
        p=ctr+(s-site)[:,None]*t
        arch=ArchCurve(p,s,p,np.tile(t,(161,1)),np.tile(np.cross(t,[0,0,1]),(161,1)),160.,80.,"lower")
        mask=lab==i
        aff=a.copy()
        aff[:3,3]+=a[:3,:3]@lo[::-1]
        def check(): return continuity(LabelMap(mask,aff),arch,site_s_mm=site,window_mm=5.,max_gap_mm=1.).require_continuous()
        ok=check()
        drop=np.abs((pts-ctr)@t)<2.5
        mask[tuple((ijk[drop,::-1]-lo).T)]=False
        print(int(site),len(pts),"gap",ok,"cut5 blocked",blocked(check,GeometryError),flush=True)
def upper():
    r=get_real_bundle("real_upper")
    pose=estimated_view_pose(r)
    a=r.volume_affine_lps
    v=Volume(r.volume_data,a,tuple(np.linalg.norm(a[:3,:3],axis=0)),r.case_key)
    print(r.case_key,v.data.shape,flush=True)
    preset=su.load_sinus_preset()
    draft=su.LiftDraft(su.sinus_lift.SinusLiftPlanSpec(pose.platform_lps,pose.axis_lps,2,2,"crestal"),.5)
    for seed in _air_seeds(v,pose,preset):
        q=su.run_sinus_step(v,preset=preset,seed_lps=seed,implant=pose,lift_spec=draft)
        print("RBH",q.rbh_status,"lift blocked",q.lift is None and bool(q.lift_error),flush=True)
    d=float(v.spacing[0])
    u,w=np.mgrid[-13:14,-13:14]*d
    h=np.maximum(4.-np.hypot(u,w),0.)
    vol=float(h[h>.004].sum()*d*d)
    def qc(z,unc):
        obj=_certified_lift_result(h,elevation_height_mm=z,planned_volume_mm3=vol,planned_volume_cm3=vol/1000.,discretization_uncertainty_mm3=unc)
        return tent(obj,grid_spacing_u_mm=d,grid_spacing_v_mm=d,max_lift_height_mm=4.,max_membrane_slope_deg=60.,max_tenting_aspect_ratio=4.)
    print("cone",su.sinus_and_graft_augmentation_summary(tenting_qc=qc(4.,.05*vol))["overall_status"],"blocked", [blocked(lambda:qc(z,e),SinusLiftError) for z,e in ((4.2,0.),(4.0000001,0.),(4.,.101*vol))])
lower()
upper()
PY
done
```

```text
3.14.6 /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2169/ivn/__init__.py pydicom 3.0.2
3.9.10 /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2169/ivn/__init__.py pydicom 2.4.4
```

```text
intact direct/linked blocked False False mm 2.499999999998992 2.499999999998992
gap direct/linked blocked True True mm None None
detour direct/linked blocked True False mm None 2.499999999998992
staircases blocked 5/5
prior blocked 48 x7
Vietnamese 134 NFC/NFD PASS
'P\u1d00tientName-Q7' canonical blocked False echo+phi_free False
'xam_\u0668\u0665\u0660' canonical blocked False echo+phi_free False
'C\u2236secret' canonical blocked False echo+phi_free False
'FullName: DEMO-Q7' canonical blocked True echo+phi_free True
'Passport-TEST42' canonical blocked True echo+phi_free True
'BN-TEST42' canonical blocked True echo+phi_free True
'demo@example.org' canonical blocked True echo+phi_free False
'demo@123.vn' canonical blocked True echo+phi_free True
'demo@exam\ufe0fple.org' canonical blocked True echo+phi_free True
FullName-DEMO-Q7 site echoed+phi_free True
Passport-TEST42 site echoed+phi_free True
area ['PASS', 'FAIL', 'FAIL', 'PASS', 'PASS', 'FAIL']
strict JSON blocked 6/6
clean []
PersonName ['PersonName']
EncapsulatedDocument ['EncapsulatedDocument']
TextValue []
StudyDescription []
real_lower (450, 550, 550) 80080
40 41448 gap 0.0 cut5 blocked True
120 38632 gap 0.0 cut5 blocked True
real_upper (262, 394, 394)
RBH UNKNOWN lift blocked True
RBH UNKNOWN lift blocked True
cone PASS blocked [True, True, True]
```

</details>

<details>
<summary>Additional canal and VTK controls · exact commands and output</summary>

```zsh
for kind in python slicer; do
  runtime=$V/python
  [[ $kind == slicer ]] && runtime=$S
  guard "$kind" "$runtime" - <<'PY'
import numpy as np
from ivn.canal import canal_continuity_from_mask as qc,ArchCurve,LabelMap,GeometryError
s=np.arange(61.)
p=np.column_stack((s,s*0,s*0))
a=ArchCurve(p,s,p,np.tile([1.,0,0],(61,1)),np.tile([0.,-1,0],(61,1)),60.,30.,"lower")
u=np.zeros((14,3,61),bool)
u[1,0,36:57]=True
u[1,0,46]=False
u[1:12,0,[45,47]]=True
for k in ("U","flat","slope"):
    m=u.copy()
    if k!="U":
        m.fill(False)
        for i in range(33,60):
            if i!=46: m[1+(round(8*(i-33)/26) if k=="slope" else 0),0,i]=True
    c=qc(LabelMap(m,np.eye(4)),a,site_s_mm=46.,window_mm=8.,max_gap_mm=1.,corridor_mm=.5 if k=="U" else None)
    try: print(k,c.require_continuous())
    except GeometryError as e: print(k,str(e))
PY
done
```

```text
U 1.0
flat 1.0
slope canal_terminal: missing side or site outside its measured extent
U 1.0
flat 1.0
slope canal_terminal: missing side or site outside its measured extent
```

```zsh
guard slicer "$S" - <<'PY'
import sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
from ivn.crown_tibase import build_crown_on_tibase,CrownTiBaseError
from ivn.mesh_offset import vtk_available
from tests.crown_tibase_meshes import params,uv_sphere,z_cylinder
assert vtk_available()
def volume(k):
    return build_crown_on_tibase(*uv_sphere(5.,[0,0,2.]),*z_cylinder(2.,0.,4.),axis_lps=[0,0,1],axis_origin_lps=[0,0,0],params=params(backend=k)).volume_mm3
ref=volume("sdf")
for k in ("vtk_boolean","vtk_loop"):
    try: v=volume(k)
    except CrownTiBaseError: print(k,"CrownTiBaseError")
    else:
        print(k,"rel",abs(v/ref-1))
        assert abs(v/ref-1)<=.03
PY
```

```text
vtk_boolean rel 0.00025916110501356115
vtk_loop rel 0.00025916110501356115
```

</details>
