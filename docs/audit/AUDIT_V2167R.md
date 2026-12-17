VERDICT: FAIL

Audited Commit SHA: 8c380dd0
Main Base SHA: 11745185
Finding Counts: P0: 0 | P1: 1 | P2: 1 | P3: 1

# AUDIT-V2167R · Independent re-audit

**Hold sign-off.** Both runtimes and both QC paths accept a wall just outside the allowed tolerance. Translating the same pair 1000 mm changes the verdict. The numerical difference is tiny. This finding concerns the stated decision and invariance guarantees.

## Open findings

**P1 · Uncertified clearance can pass.** In `ivn/guide_bridge_strength_qc.py:650–656,1522` and `slicer/ImplantVN/ImplantVNLib/logic/guide_bridge_strength_step.py:527–532,665`, final SPG refinement discards the lower bound and returns the upper bound even when the gap exceeds the solver tolerance. Diagnostics repeat the same decision.

- In the probe below, both axes lie in planes of constant y. At axial offsets `p,q` inside the two 6 mm sleeves, x and z coincide. The common normal is y, so the exact gap for radii 3 mm is `max(0, Δy − 6)`.
- At 8e−6 rad, true 1.1999999987995 mm falls about 5e−13 mm below the effective cutoff 1.1999999987999999. Final bounds [1.1999999987994998, 1.19999999880228] straddle it. Core, JSON and step say PASS. A +1000 mm y translation gives FAIL while the analytic gap stays below cutoff.
- At 0.005 rad with 1e−8 mm penetration, both runs report `housings_overlapping=False`. Reversing the pair returns zero. Translation changes clearance by 1.47e−9 mm in Python and 3.30e−8 mm in Slicer, above 1e−11. Both poses still FAIL at 1.2 mm.
- Retain both bounds in both implementations. Resolve ambiguous contact and threshold cases analytically or refine further. Fail closed when no certificate is available.

**P2 · ReviewGraph mutation remains possible.** Step lines 813–826 use `hasattr` on an arbitrary class attribute. A property on that attribute runs during the descriptor check. The probe increases the log length from 0 to 1 while diagnostics report `mutated=False`. This requires class shadowing, as in prior P2-3. Reject class entries for instance-only `a` and `log` by key membership before accessing their values.

**P3 · Valid payload rejection under a patched finiteness check.** Core line 1433 and step line 1312 call the shared guard, which still looks up `math.isfinite` at `ivn/phi_f06_guard.py:560`. A post-import false predicate rejects finite controls in both serializers. This fails closed and affects availability only. Bind the predicate in the guard or narrow the stated monkeypatch guarantee.

## Prior findings and controls

Compared `fdf7c202` to HEAD. `bf6a7d0e` recorded the prior audit. `8c380dd0` changed both implementations, the handoff and tests. Original assertions remain intact. No clinical threshold was loosened.

| Prior ID | Evidence at HEAD |
|---|---|
| P0-1 | Both B projections and supports use radial coordinates. All 100 independent 70° poses passed, with ≤7.75e−14 mm error in either order. |
| P1-1 | Normalized cross-product sine fixes the old examples. Two new sets of 32 poses correctly failed. The separate convergence defect above still breaks invariance. |
| P1-2 | Private validation blocks forged serialization. Bound math and NumPy operations pass the original patches. See P3 for the remaining shared dependency. |
| P2-1 | Degenerate tetrahedra fall back to face distances. Original coplanar 5 mm and collinear controls pass. |
| P2-2 | Node budgets match the reduced limits of 32 housings, 32 wings and 64 cases, previously 256 each. Over-limit requests now fail at entry. |
| P2-3 | Direct properties are blocked. Indirect lookup remains open as P2 above. |
| P3-1 | Relative tolerances now scale below unity, with exact zero rechecks. Original small-value regressions pass. |

Both local BlueSky bundles passed with three supports and failed only for insufficient support with one. These are module checks with mesh-derived anchors and simulated housings and wings. No physical or clinical validation was performed.

## Verification

All commands below exited 0. The contract diff and whitespace check were silent. The merge tree was clean. The header identifies the current main tip. The common ancestor is `33b8dded`. The guard needed host telemetry access. Passing filenames directly to PythonSlicer avoided an x86_64 Git launcher error during AST discovery.

<details>
<summary>Checkout, guarded tests and static checks · exact commands and output</summary>

```zsh
cd /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2167
export PYTHONPATH="$PWD:$PWD/slicer/ImplantVN"
export IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles
export LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 PYTEST_ADDOPTS=-pno:cacheprovider
B=/Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin
G=/Users/dinhphuhuy/Desktop/implant/orchestrator-poc/ivn_team/resource_guard.py
S=~/Applications/Slicer.app/Contents/bin/PythonSlicer
T=tests/test_v2_167_guide_bridge_strength_and_cantilever_wing_qc.py
guard() { "$B/python" "$G" --kind "$1" --wait -- "${@:2}"; }
set -e
git rev-parse HEAD
git rev-parse --verify '8c380dd0^{commit}'
git rev-parse main
git rev-parse --short=8 main
git merge-base main HEAD
git diff --stat main...HEAD -- tests/contracts/
git merge-tree --write-tree main HEAD
git log --oneline fdf7c202..HEAD
guard python "$B/pytest" -q "$T"
guard python "$B/python" scripts/check_portability.py ivn slicer scripts
guard python "$B/python" scripts/check_windows_readiness.py ivn slicer scripts
guard python git diff --check main...HEAD
guard python "$B/python" scripts/check_wp_gate.py --wp V2-167 --base main
guard slicer "$S" - ivn/guide_bridge_strength_qc.py slicer/ImplantVN/ImplantVNLib/logic/guide_bridge_strength_step.py "$T" <<'PY'
import ast, sys
from pathlib import Path
for f in sys.argv[1:]:
    ast.parse(Path(f).read_text(encoding='utf-8'),filename=f,feature_version=(3,9))
print(sys.version.split()[0], 'AST OK', len(sys.argv)-1)
PY
```

```text
8c380dd07e1c7e5ef3617d0daf3b55620142ebd4
8c380dd07e1c7e5ef3617d0daf3b55620142ebd4
11745185bcf821e285a15890f771d99a930ceb58
11745185
33b8dded2ba16f5bddd736953c57364236973e04
0787e3792584b38b962b8849b71d4111ab61baaa
8c380dd0 V2-167 R2: close AUDIT-V2167 P0-1/P1-1/P1-2/P2/P3 exact 3D GJK & validation immutability
bf6a7d0e audit(V2-167): record gpro Neon Extra AUDIT_V2167 FAIL (1 P0, 2 P1, 3 P2, 1 P3)
.......................                                                  [100%]
23 passed in 10.47s
OK: 0 portability violations found.
Windows readiness: 276 files, 0 findings (advisory)
OK: WP V2-167 passed anti-shortcut & anti-overfit gate.
3.9.10 AST OK 3
```

</details>

<details>
<summary>Independent probe · run in the same shell with the environment above</summary>

```zsh
set -e
for kind in python slicer; do
    runtime="$B/python"
    if [ "$kind" = slicer ]; then runtime="$S"; fi
    guard "$kind" "$runtime" - <<'PY'
import math, sys, ivn, numpy as np
from pathlib import Path
from unittest.mock import patch
from ivn import guide_bridge_strength_qc as g
from ivn.review import ReviewGraph
from ivn.frames import assert_rigid
from ImplantVNLib.logic import guide_bridge_strength_step as s
from ImplantVNLib.logic.real_sample import get_real_bundle
print(sys.version.split()[0],ivn.__file__)
assert Path(ivn.__file__).resolve().parent == Path.cwd()/'ivn'
H,W = g.GuideSleeveHousingSpec,g.DistalCantileverWingSpec
R = g.GuideResinMechanicsSpec("SG",2500,80)
T = g.GuideBridgeStrengthThresholds(1.2,12,.25,.5,.35,3)
def run(hs,w=()):
    qc=g.evaluate_guide_bridge_strength_qc(R,hs,w,thresholds=T)
    d=s.guide_bridge_strength_diagnostics([qc])
    assert d["status"]==qc.status==qc.to_dict()["status"]
    assert d["review_mode"]=="draft_ai" and d["requires_doctor_confirmation"]
    assert not d["mechanical_test_verified"]
    return qc
seen=set()
def trace(f,event,out):
    if event=="return" and f.f_code.co_name in ("_spg_polish","_spg_step"):
        seen.add(out[:2])
print("cutoff",1.2-1.2e-9)
for a,p,q,gap in [(8e-6,2,-2,1.1999999987995),(.005,0,1,-1e-8)]:
    t,c=math.sin(a),math.cos(a)
    for k in (0,1000):
        M=np.eye(4)
        M[1,3]=k
        assert_rigid(M)
        A=H("A",(0,k,0),(0,0,1),3,6,16)
        B=H("B",(-q*t,k+6+gap,p-q*c),(t,0,c),3,6,16)
        if not seen: sys.setprofile(trace)
        qc=run([A,B])
        sys.setprofile(None)
        print(a,k,"truth",max(0.,B.center_lps[1]-k-6),
              "AB",qc.min_inter_sleeve_bridge_wall_mm,qc.status,qc.per_pair[0].housings_overlapping,
              "BA",g.compute_cylinder_pair_wall_clearance_mm(B,A))
print("tightest U,L",min(seen))
rng=np.random.default_rng(2167)
for a,r,h,d,n in [(math.radians(70),3.5,6,2.,100),(1e-8,3,6,1.19999998,32),(1e-12,3,1000,1.19999998,32)]:
    t,c=math.sin(a),math.cos(a)
    b=(r+5*t,0,3+5*c) if d==2 else (2*r+h*t/2+d,0,0)
    err=[]
    for i in range(n):
        Q,_=np.linalg.qr(rng.normal(size=(3,3)))
        if np.linalg.det(Q)<0: Q=Q[:,[1,0,2]]
        M[:3,:3],M[:3,3]=Q,(1000,-1000,1000)
        assert_rigid(M)
        A=H("A",M[:3,3],Q[:,2],r,h,16)
        B=H("B",Q@b+M[:3,3],Q@(t,0,c),r,h,16)
        qc=run([A,B])
        assert qc.passed==(d==2)
        err.extend([abs(x-d) for x in (qc.min_inter_sleeve_bridge_wall_mm,g.compute_cylinder_pair_wall_clearance_mm(B,A))])
    print("poses",n,qc.status,"max error %.3g"%max(err))
    assert max(err)<1e-11
for key in ("real_lower","real_upper"):
    bundle=get_real_bundle(key)
    V=bundle.meshes[0].vertices_lps
    P=V[len(V)//2]
    L=V[np.argmin(abs(np.linalg.norm(V-P,axis=1)-8.5)+abs(V[:,2]-P[2]))]
    hs=[H(i,x,(0,0,1),3,6,16) for i,x in zip("AB",(P,L))]
    qc=run(hs,[W("W",P,L,10,3.5,15,3,False)])
    bad=run(hs,[W("W",P,L,10,3.5,15,1,False)])
    assert qc.passed and bad.failure_reasons==("INSUFFICIENT_FREE_END_SUPPORT",)
    print(key,qc.status,bad.status)
    del bundle,V
rg=ReviewGraph()
class Shadow:
    @property
    def __get__(self):
        rg.log.append({"probe":True})
        raise AttributeError
ReviewGraph.a=Shadow()
try:
    print("before",len(rg.log),s.guide_bridge_strength_diagnostics([qc],review_graph=rg)["review_graph"],"after",len(rg.log))
finally:
    del ReviewGraph.a
with patch.object(math,"isfinite",lambda x:False):
    for fn in (qc.to_dict,lambda:s.guide_bridge_strength_diagnostics([qc])):
        try: fn()
        except ValueError as e: print(type(e).__name__,str(e))
PY
done
```

```text
3.14.6 /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2167/ivn/__init__.py
cutoff 1.1999999987999999
8e-06 0 truth 1.1999999987995 AB 1.1999999988022796 PASS False BA 1.1999999987995023
8e-06 1000 truth 1.1999999987995125 AB 1.1999999987995518 FAIL False BA 1.1999999987995518
0.005 0 truth 0.0 AB 3.083269646357355e-09 FAIL False BA 0.0
0.005 1000 truth 0.0 AB 4.552303878242517e-09 FAIL False BA 0.0
tightest U,L (1.1999999988022796, 1.1999999987994998)
poses 100 PASS max error 7.66e-14
poses 32 FAIL max error 7.48e-14
poses 32 FAIL max error 1.05e-13
real_lower PASS FAIL
real_upper PASS FAIL
before 0 {'attached': True, 'mutated': False, 'n_artifacts': 0, 'n_log_entries': 1} after 1
GuideBridgeStrengthError payload[val#19][0][val#10]: NON_FINITE_NUMBER_DETECTED
GuideBridgeStrengthStepError payload[val#16][0][val#11][0][val#14]: NON_FINITE_NUMBER_DETECTED
3.9.10 /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2167/ivn/__init__.py
cutoff 1.1999999987999999
8e-06 0 truth 1.1999999987995 AB 1.1999999988022783 PASS False BA 1.1999999987995023
8e-06 1000 truth 1.1999999987995125 AB 1.1999999987995538 FAIL False BA 1.1999999987995538
0.005 0 truth 0.0 AB 2.321159713671659e-09 FAIL False BA 0.0
0.005 1000 truth 0.0 AB 3.536111386020738e-08 FAIL False BA 0.0
tightest U,L (1.1999999988022783, 1.1999999987994998)
poses 100 PASS max error 7.75e-14
poses 32 FAIL max error 7.48e-14
poses 32 FAIL max error 9.57e-14
real_lower PASS FAIL
real_upper PASS FAIL
before 0 {'attached': True, 'mutated': False, 'n_artifacts': 0, 'n_log_entries': 1} after 1
GuideBridgeStrengthError payload[val#19][0][val#10]: NON_FINITE_NUMBER_DETECTED
GuideBridgeStrengthStepError payload[val#16][0][val#11][0][val#14]: NON_FINITE_NUMBER_DETECTED
```

</details>
