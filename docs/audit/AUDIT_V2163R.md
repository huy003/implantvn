VERDICT: FAIL

Audited Commit SHA: 833f3745
Main Base SHA: 928757dd
Finding Counts: P0: 0 | P1: 1 | P2: 1 | P3: 1

# AUDIT-V2163R · Provisional pick-up cylinder QC

**Withhold technical sign-off.** Both runtimes accepted a cylinder on the prohibited side of the coronal cutoff after a rigid pose change. The original inverted and horizontal examples now reject. The coronal rejection failed only at the numerical boundary in these probes.

## Reproduced findings

Line pairs refer to `ivn/provisional_pickup_qc.py` and `slicer/ImplantVN/ImplantVNLib/logic/provisional_pickup_step.py`. Both implementations agreed on every returned status. The first two probes compare identity with a 1° Y rotation and a (1000, 0, 0) mm translation.

- **P1 · Prior P1-1 remains open at the boundary** (628–631 / 348–353). Axis `(1,0,1e-6)`, normal +Z, height 20 mm, radius 1.8 mm, plane z=9 mm. Exact rational arithmetic on the supplied floats proves `0 < (a·n)² × 10¹² ≤ (a·a)(n·n)` with positive dot in both poses. Identity raises `MUST_POINT_CORONALLY`. Rotation yields computed cosine `1.000000000001e-06` and **PASS** in core and diagnostics. The rounding error is tiny, but it admits an explicitly invalid orientation. Fail closed when the normalized dot cannot be distinguished from the cutoff, or use an exact fallback at the boundary.
- **P2 · Wall decision changes near a degenerate labial direction** (636–650, 670–680 / 370–383, 394–396). For labial `(1.01e-6,0,-1)`, axis `(0.15,0,√0.9775)`, height 8, radius 1.8 and half-width 4.499999998 mm, the horizontal projection is valid. Exact planar arithmetic puts both walls below the tolerance-adjusted limit 1.4999999985 mm. Subtraction followed by normalization yields `1.499999998 FAIL` then `1.4999999994975288 PASS`. Re-orthogonalize the projected vector or reject numerically indeterminate directions. Keep the existing wall tolerance.
- **P3 · Residual near-parallel distance drift** (333–358 / 212–236). At 5.5 mm and `4e-11` rad, the intersecting pair’s clearance error grows from zero to `1.927e-11 mm` after `Rz(9°) Ry(19°)` and 1000 mm translation. This exceeds the claimed `<1e-11` precision. Both poses still fail collision QC. Consider a higher-precision fallback for ill-conditioned pairs.

## Closure and controls

Compared `8ee7dd71..HEAD`. `559e50a4` records the audit. `833f3745` changes both implementations, tests and the handoff. No prior P0. No weakened clinical thresholds, special-case fixtures or contract edits found.

| Prior item | Evidence on 833f3745 |
|---|---|
| P1-2 | Unit-axis triple products, residual refinement and all four segment edges replace the cancelling numerators. Original 1e6 mm intersection now gives −0.500000 mm FAIL. At 1e-5 rad, 32 poses preserve −3.6 mm FAIL, 2.0 mm PASS and 1.99 mm FAIL. See P3 above for a different angle. |
| P2-1 / P2-2 | 60,000 nodes accommodate 32 × 64 cylinders even with six failures per case. Tests reject 33 cases or 65 cylinders. ISO-like IDs round-trip as opaque strings. DICOM geometry keys reject in both paths. |
| P2-3 | Wall, flare and serialized direction use the same horizontal projection. The original slanted 45° flare fails. See the separate conditioning issue above. |
| P3-1…3 | Canonical reason order, research-only flags and tamper checks, conservative wall/capsule descriptions, `np.longlong` support and exact ReviewGraph type are present. |

**Verification.** 21 tests passed. The 64 four-cylinder controls matched the prior core in both runtimes (36 pass, 28 fail, identical reasons). All 32 exact-limit poses passed and tightening all six limits produced six failures each time. Both local bundles passed with synthetic cylinders anchored to mesh centroids, unchanged ReviewGraph and finite JSON. Headless macOS verification only. No GUI, Windows workstation or clinical validation.

<details>
<summary>Exact commands and outputs · Git, pytest and static checks</summary>

All exit codes were zero. Contract diff and whitespace check emitted no output. Merge simulation stayed clean after `main` advanced from `11745185` to `928757dd` with the same merge base. The first three hashes are HEAD, main and their merge base.

```sh
cd /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2163
export LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 PYTEST_ADDOPTS="-p no:cacheprovider"
export IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles
export PYTHONPATH="$PWD:$PWD/slicer/ImplantVN"
V=/Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin
S=~/Applications/Slicer.app/Contents/bin/PythonSlicer
G=~/Desktop/implant/orchestrator-poc/ivn_team/resource_guard.py
guarded() { "$V/python" "$G" --kind "$1" --wait -- "${@:2}"; }
set -e
git rev-parse HEAD
git rev-parse main
git merge-base main HEAD
git diff --stat main...HEAD -- tests/contracts/
git merge-tree --write-tree main HEAD
git log -2 --format='%h %p'
guarded python "$V/pytest" -q tests/test_v2_163*.py
set -e
guarded python "$V/python" scripts/check_portability.py ivn slicer scripts
guarded python "$V/python" scripts/check_windows_readiness.py ivn slicer scripts
guarded python git diff --check main...HEAD
guarded python "$V/python" -c 'import ast,pathlib,subprocess
files=subprocess.check_output(["git","diff","--name-only","main...HEAD","--","*.py"],text=True).splitlines()
for f in files: ast.parse(pathlib.Path(f).read_text(encoding="utf-8"),filename=f,feature_version=(3,9))
print("AST_39_OK",len(files))'
guarded python "$V/python" scripts/check_wp_gate.py --wp V2-163 --base main
```

```text
833f3745989e50b51e671cdb4b45d1ed8f2b7c19
928757dd01144f9950eb90e3f8da7af38fe58816
34ed38875ab3dada90ee68eaa36bb67b52f91376
401a65d3b885db7602764dfff0d3f08690f843c8
833f3745 559e50a4
559e50a4 8ee7dd71
.....................                                                    [100%]
21 passed in 11.67s
OK: 0 portability violations found.
Windows readiness: 276 files, 0 findings (advisory)
AST_39_OK 3
OK: WP V2-163 passed anti-shortcut & anti-overfit gate.
```

</details>

<details>
<summary>Exact inline probe and outputs · Python 3.14.6 and headless PythonSlicer 3.9.10</summary>

Use the shell setup above. Host Git supplies the prior core in memory. Each `pair` row gives length, centerline gap, status, identity clearance and maximum absolute error in mm. The last value of each bundle row is maximum absolute metric drift. Both runs exited zero.

```sh
export OLD_CORE="$(git show 8ee7dd71:ivn/provisional_pickup_qc.py)"
set -e
probe=$(cat <<'PY'
import ivn, ImplantVNLib, math, json, platform, numpy as np
from pathlib import Path
from dataclasses import replace
from fractions import Fraction as F
from ivn import frames, provisional_pickup_qc as p
from ivn.review import ReviewGraph, Artifact
from ImplantVNLib.logic import provisional_pickup_step as s
from ImplantVNLib.logic.real_sample import get_real_bundle
assert all(Path(m.__file__).resolve().is_relative_to(Path.cwd()) for m in (ivn,ImplantVNLib,p,s))
print(platform.python_version(),np.__version__,ivn.__file__)
C,E,T=p.PickupCylinderSpec,p.ConversionProsthesisEnvelopeSpec,p.ProvisionalPickupThresholds
x,y,z=np.eye(3)
o=np.zeros(3)
def pose(R,t):
    m=np.eye(4)
    m[:3,:3],m[:3,3]=R,t
    frames.assert_rigid(m)
    return R,t
def ry(d):
    a=math.radians(d)
    b,c=math.sin(a),math.cos(a)
    return np.array([[c,0,b],[0,1,0],[-b,0,c]])
def check(cs,e,th=T(4,2,2,1.5,2,.35),name="QC"):
    q=p.evaluate_provisional_pickup_qc(cs,envelope=e,thresholds=th,case_id=name)
    d=s.provisional_pickup_diagnostics(q)
    assert q.status==d["status"] and list(q.failure_reasons)==d["blocking_reasons"] and d["not_for_clinical_use"]
    return q
def dot(a,b): return sum(F(i)*F(j) for i,j in zip(a,b))
for deg in (0,1):
    R,t=pose(ry(deg),1000*x if deg else o)
    n,A=R@z,R@(x+1e-6*z)
    assert 0<dot(A,n)**2*10**12<=dot(A,A)*dot(n,n) and dot(A,n)>0
    try:
        q=check([C("A",t,A,1.8,20,3,-y)],E(t+9*n,n,4.5,15))
        print("axis",deg,q.status,p._dot3(p._unit_vec3(tuple(A.tolist()),"A"),p._unit_vec3(tuple(n.tolist()),"n")))
    except p.ProvisionalPickupQCError as err: print("axis",deg,err)
    a=R@(.15*x+math.sqrt(1-.15**2)*z)
    h=np.array([n[2],0.,-n[0]])
    w=4.5-2e-9
    assert 64*dot(a,h)**2 > (F(w)-F(1.8)-F(1.5-1.5e-9))**2*dot(a,a)*dot(h,h)
    q=check([C("B",t,a,1.8,8,3,R@(1.01e-6*x-z))],E(t+12*n,n,w,15))
    print("wall",deg,q.status,q.min_acrylic_wall_mm)
def pair(R,t,L,r,theta,gap):
    u,v=R@z,R@(math.cos(theta)*z+math.sin(theta)*x)
    cs=[C("A",t-.8*L*u,u,r,L,3,-R@y),C("B",t-.2*L*v+gap*(R@y),v,r,L,3,-R@y)]
    return check(cs,E(t+max(L,12)*u,u,100,15),T(4,2,2,1.5,.5 if r==.25 else 2,.35))
for R,t in [(np.eye(3),o),pose(np.roll(ry(9),(1,1),axis=(0,1))@ry(19),1000*x)]:
    q=pair(R,t,5.5,1.8,4e-11,0)
    print("near",q.status,"%.4g"%abs(q.min_inter_cylinder_clearance_mm+3.6))
rng=np.random.default_rng(2163)
poses=[pose(np.linalg.qr(rng.normal(size=(3,3)))[0],np.array([600.,0.,800.])) for _ in range(32)]
for L,r,g in [(1e6,.25,0),(5.5,1.8,0),(100,1.8,5.6),(7,1.8,5.59)]:
    qs=[pair(R,t,L,r,1e-5,g) for R,t in [(np.eye(3),o)]+poses]
    err=max(abs(q.min_inter_cylinder_clearance_mm-(g-2*r)) for q in qs)
    assert all(q.passed==(g==5.6) for q in qs)
    print("pair",L,g,qs[0].status,"%.6f %.3g"%(qs[0].min_inter_cylinder_clearance_mm,err))
for R,t in poses:
    n=R@z
    e=E(t+(6*math.sqrt(.96)+.36+2)*n,n,4.5,math.degrees(math.acos(.2)))
    cs=[C(k,t+u*(R@x),R@(.2*y+math.sqrt(.96)*z),1.8,6,2,R@(y-1.7*z)) for k,u in zip("AB",(0,5.6))]
    assert check(cs,e,T(6,2,2,1.5,2,.2)).passed
    assert len(check(cs[::-1],e,T(6.001,3,2.001,1.501,2.001,.199)).failure_reasons)==6
print("limits 32 PASS / 32 six failures")
e=E(4*z,z,3,15)
cs=[C("S%02d"%i,2*i*x,z+y,1.8,3,0,y) for i in range(64)]
q=check(cs,e)
batch=[replace(q,case_id="Q%02d"%i) for i in range(32)]
d=s.provisional_pickup_diagnostics(batch)
assert d["blocking_reasons"]==list(p.PROVISIONAL_PICKUP_FAILURE_REASONS)
print("batch",d["n_failed"],d["n_cylinders_total"],len(d["blocking_reasons"]))
for tag in ("2026-01-01T00:00:00+07:00","2026-02-30T00:00:00Z","Hàm-46"):
    a=check([replace(cs[0],site_id=tag)],e,name=tag)
    assert s.provisional_pickup_diagnostics(a,case_tag=tag)["cases"][0]["case_id"]==tag
for bad in ("image_position_patient_mm","image_orientation_patient","PatientID","HU_850","mật độ xương"):
    for action,exc in [(lambda:check(cs,e,name=bad),p.ProvisionalPickupQCError),(lambda:s.provisional_pickup_diagnostics(q,case_tag=bad),s.ProvisionalPickupStepError)]:
        try: action()
        except exc as err: assert bad not in str(err)
        else: raise AssertionError
print("IDs 3 round trips / 10 clean rejections")
from copy import deepcopy
rg=ReviewGraph()
rg.add(Artifact("cbct","cbct",version=1))
before=deepcopy((rg.a,rg.log))
for key in ("real_lower","real_upper"):
    b=get_real_bundle(key)
    verts=np.asarray(b.meshes[0].vertices_lps,dtype=float)
    center=verts.mean(axis=0)
    N=z if b.pathway=="mandible" else -z
    def arch(R,t):
        base=R@center+t
        cs=[C("M%d"%i,base+R@(u*x+v*y),R@(N+.15*y),1.8,5.5,3,R@(y-.2*N)) for i,(u,v) in enumerate([(-14,3),(-5,-3),(5,-3),(14,3)])]
        return check(cs,E(base+9.5*(R@N),R@N,4.5,15),name=key)
    q=arch(np.eye(3),o)
    m=lambda a:np.array([a.min_opposing_clearance_mm,a.min_acrylic_wall_mm,a.min_inter_cylinder_clearance_mm,a.max_labial_alignment_cos,a.min_labial_emergence_angle_deg])
    drift=max(np.max(abs(m(arch(R,t))-m(q))) for R,t in poses[:4])
    assert q.passed and drift<1e-11
    json.dumps(s.provisional_pickup_diagnostics(q,review_graph=rg),allow_nan=False)
    assert (rg.a,rg.log)==before
    print(key,b.pathway,len(verts),q.status,"%.3g"%drift)
import os, sys, types
old=sys.modules["baseline2163"]=types.ModuleType("baseline2163")
exec(compile(os.environ["OLD_CORE"],"baseline2163","exec"),old.__dict__)
passed=0
delta=0.
for R,t in poses:
    for n in (z,-z):
        specs=[("M%d"%i,t+R@(u*x+v*y),R@(n+rng.uniform(-.4,.4)*x+rng.uniform(-.25,.25)*y),1.8,rng.uniform(4,7),3,R@y) for i,(u,v) in enumerate([(-14,3),(-5,-3),(5,-3),(14,3)])]
        env=(t+9*(R@n),R@n,4.5,15)
        a=old.evaluate_provisional_pickup_qc([old.PickupCylinderSpec(*c) for c in specs],envelope=old.ConversionProsthesisEnvelopeSpec(*env),thresholds=old.ProvisionalPickupThresholds(4,2,2,1.5,2,.35))
        q=check([C(*c) for c in specs],E(*env))
        assert (a.status,a.failure_reasons)==(q.status,q.failure_reasons)
        passed+=q.passed
        delta=max(delta,max(abs(getattr(a,k)-v) for k,v in vars(q).items() if type(v) is float))
print("old vs new",passed,64-passed,"%.3g"%delta)
PY
)
guarded python "$V/python" -c "$probe"
guarded slicer "$S" -c "$probe"
```

```text
3.14.6 2.5.5 /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2163/ivn/__init__.py
axis 0 axis_apical_to_coronal_lps: MUST_POINT_CORONALLY
wall 0 FAIL 1.499999998
axis 1 PASS 1.000000000001e-06
wall 1 PASS 1.4999999994975288
near FAIL 0
near FAIL 1.927e-11
pair 1000000.0 0 FAIL -0.500000 1.09e-10
pair 5.5 0 FAIL -3.600000 8.7e-14
pair 100 5.6 PASS 2.000000 1.26e-13
pair 7 5.59 FAIL 1.990000 1.2e-13
limits 32 PASS / 32 six failures
batch 32 2048 6
IDs 3 round trips / 10 clean rejections
real_lower mandible 234459 PASS 8.97e-14
real_upper maxilla 146269 PASS 6.39e-14
old vs new 36 28 4.26e-14
3.9.10 1.26.4 /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2163/ivn/__init__.py
axis 0 axis_apical_to_coronal_lps: MUST_POINT_CORONALLY
wall 0 FAIL 1.499999998
axis 1 PASS 1.000000000001e-06
wall 1 PASS 1.4999999994975288
near FAIL 0
near FAIL 1.927e-11
pair 1000000.0 0 FAIL -0.500000 1.47e-10
pair 5.5 0 FAIL -3.600000 8.75e-14
pair 100 5.6 PASS 2.000000 1.23e-13
pair 7 5.59 FAIL 1.990000 1.2e-13
limits 32 PASS / 32 six failures
batch 32 2048 6
IDs 3 round trips / 10 clean rejections
real_lower mandible 234459 PASS 8.97e-14
real_upper maxilla 146269 PASS 6.39e-14
old vs new 36 28 2.84e-14
```

</details>
