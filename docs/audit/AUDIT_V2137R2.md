VERDICT: FAIL

Audited Commit SHA: 8b70ae04
Main Base SHA: 928757dd
Finding Counts: P0: 0 | P1: 3 | P2: 1 | P3: 0

## AUDIT-V2137R2 · Independent sign-off withheld

**Changing one diagonal on a planar wall changes the measured intrusion from 0.466216216 mm (FAIL) to 0.050000000 mm (PASS).** Both runtimes reproduced all four findings below through the public QC and Slicer diagnostics APIs. Thresholds are synthetic test inputs. No clinical approval or Windows workstation validation is implied.

### Findings in `ivn/custom_abutment_qc.py`

| ID | Reproduction and consequence | Cause and required change |
|---|---|---|
| P1-1 | **False PASS on an eccentric closed sulcus.** In `collar`, the planar wall at y=0, z=2.5 has x=2.3−0.81×3.5/3.7. Hence B=2−x=0.466216216 mm > 0.20. Changing only diagonal 1–6 to 2–5 on that wall gives `redrawn` and `redrawn-X`, both PASS at 0.05 mm, full coverage. An unobstructed path runs via (0,0.5) to the oral opening. | Lines 2575–2624, 2682–2720, 2888–2910 sample three points per face, five fractions per interval and a bounded climb. A missed opening discards the entire triangle. Establish connected free space independently of triangulation or return UNKNOWN when unresolved. |
| P1-2 | **Phantom blanching on an uncut cast.** The stepped underside lies beneath a continuous z=3.5 roof with no lumen. Its vertical riser x=1.5 gives `base` 0.50 mm FAIL and `base-Y` 0.00 PASS. True blanching is zero. | Lines 2874–2910 invoke the lumen check only for `nz_u < 0`. Rounding across zero switches a vertical face between unconditional inclusion and rejection. Apply the same topology criterion to all candidate closed lateral faces. |
| P1-3 | **Tangent depth jumps 2.50 mm.** With a flat sheet and the exterior triangle exactly tangent at x=2, `0.0` gives 0.70 mm PASS and `0.0-X` 3.200000089 mm FAIL. The original +5e−12 mm control stays 0.70 PASS. | Lines 1501–1514, 1814–1848 treat a tiny positive discriminant as two roots after rotation. The resulting short arc enters the envelope. Resolve near-zero discriminants symmetrically and use a consistent point-contact convention. The three-edge full-circle check itself works. |
| P2-1 | **Steep-step exposure flips at equality.** On the prior 8e−5 mm step, the explicit edge sits halfway down at z=−0.75, so exposure is 2.8+0.75=3.55 mm. `step` passes and `step-X` fails at 3.5500000045. This exceeds both the promised 1e−11 invariance and 3.55e−9 verdict tolerance. The discrepancy is numerical. | Lines 1576–1584, 1641–1647, 1738–1747 amplify projection error by 8.5/(8e−5). Bound conditioning error and handle indeterminate comparisons explicitly. Keep clinical thresholds unchanged. Test exposure and mean as well as coverage and depth. |

### Prior dispositions

- **AUDIT_V2137R at f672e1a.** P1-1 coverage holes closed, exposure precision still open above. P1-2 original collars yield the expected FAIL, but both classification errors above remain. P1-3 closed for the audited cases. Lines 3042–3209 optimize the actual intrusion on edges and roof curves. Test 21 reproduces 0.224615, 0.189909 and 3.448610 mm. Fresh roof controls give exact B=2.8−x at y=0, z=2.5, PASS at 0.20 and FAIL at 0.2001 in all three poses. P1-4 false 360° containment closed at lines 1408–1433 and 1834–1838, with the separate tangent defect above.
- **AUDIT_V2137 at 3840876.** P1-1 clamping and P1-3 axial checks retained. P1-2 sloped/tilted slabs pass, with the stepped-base exception above. P2-1 loop, winding and height validation, P2-2 interior ROI and finite metrics on both bundles, and P2-3 exact ReviewGraph type plus bound JSON encoder remain closed (tests 13–18).
- **Scope and gates.** 8d774741 recorded the audit. 8b70ae04 changed the QC engine, appended tests and updated the completion note. No prior assertions, caller thresholds, verdict tolerances, adapter or contracts changed. All 60 targeted tests passed. Both demo checks ran locally under PythonSlicer with finite metrics and 1000 mm invariance assertions. These are module checks.

<details>
<summary>Exact commands and output · zsh, all exits 0</summary>

The contract diff and whitespace check produced no output. The tree ID follows the common ancestor in the Git output. The sandbox denied `top` on the first attempt. The successful guarded runs used authorized macOS telemetry.

```zsh
cd /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2137
export IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles
export PYTHONPATH="$PWD:$PWD/slicer/ImplantVN" LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 PYTEST_ADDOPTS="-p no:cacheprovider"
V=/Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin
S=~/Applications/Slicer.app/Contents/bin/PythonSlicer
G=~/Desktop/implant/orchestrator-poc/ivn_team/resource_guard.py
guarded_run() { "$V/python" "$G" --wait --kind "$1" -- "${@:2}"; }
set -e
git rev-parse HEAD
git rev-parse main
git rev-parse f672e1a
git merge-base main HEAD
git diff --stat main...HEAD -- tests/contracts/
git merge-tree --write-tree main HEAD
git log --oneline f672e1a..HEAD
git diff --numstat f672e1a..HEAD
guarded_run python "$V/pytest" -q tests/test_v2_137*.py
guarded_run python "$V/python" scripts/check_portability.py ivn slicer scripts
guarded_run python "$V/python" scripts/check_windows_readiness.py ivn slicer scripts
guarded_run python git diff --check main...HEAD
guarded_run python "$V/python" -c 'import ast, pathlib, subprocess
paths=subprocess.check_output(["git","diff","--name-only","main...HEAD","--","*.py"],text=True).splitlines()
for p in paths: ast.parse(pathlib.Path(p).read_text(encoding="utf-8"),filename=p,feature_version=(3,9))
print("AST_39_OK", len(paths))'
guarded_run python "$V/python" scripts/check_wp_gate.py --wp V2-137
```

```text
8b70ae0478467a82f4a735cf452b71b1b7a5634a
928757dd01144f9950eb90e3f8da7af38fe58816
f672e1a92d15721a8797cf28c547d41f1600e495
a698c915fce69d04496550e0a3b2b0ac3c351c5d
1115a532202bbecf748a07fd3aa58dc0af5bb949
8b70ae04 fix(V2-137): close all 4 AUDIT_V2137R P1 findings (steep-step SE3, closed-mesh ray blanching, roof curve, circle containment)
8d774741 audit(V2-137): record gultra2 Carbon High AUDIT_V2137R FAIL (0 P0, 4 P1, 0 P2, 0 P3)
165	0	docs/audit/AUDIT_V2137R.md
940	168	ivn/custom_abutment_qc.py
9	9	outputs/agent_mailbox/to_claude/V2-137_DONE.md
507	0	tests/test_v2_137_custom_abutment_emergence_and_cement_margin_qc.py
............................................................             [100%]
60 passed in 22.24s
OK: 0 portability violations found.
Windows readiness: 274 files, 0 findings (advisory)
AST_39_OK 3
OK: WP V2-137 passed anti-shortcut & anti-overfit gate.
```

</details>

<details>
<summary>Inline reproducer and exact output · both runtimes</summary>

Run after the setup above. X and Y each translate 1000 mm. PythonSlicer also executes the original test_12 body and helpers directly from the pinned file, omitting the pytest decorator.

```zsh
PROBE=$(cat <<'PY'
import sys, os, math, json, dataclasses, numpy as np, ivn
from pathlib import Path
from copy import deepcopy
from ivn.frames import assert_rigid
from ivn.custom_abutment_qc import *
from ivn.review import Artifact, ReviewGraph
from ImplantVNLib.logic.custom_abutment_step import custom_abutment_diagnostics as diag
print(sys.version.split()[0], ivn.__file__)
_REPO_ROOT=Path.cwd()
assert Path(ivn.__file__).resolve().parent == _REPO_ROOT/"ivn"
I,X,Y=(1.,0.,0.),(.8,.6,1000.),(5/13,12/13,1000.)
def show(label,v,f,pose=I,h=2.5,p=(),sup=10.):
    c,s,x=pose
    R=np.array([[c,0,s],[0,1.,0],[-s,0,c]])
    t=np.array([x,0.,0.])
    M=np.eye(4)
    M[:3,:3],M[:3,3]=R,t
    assert_rigid(M)
    a=CustomAbutmentSpec("Audit",tuple(t),tuple(R[:,2]),2.,h,4.5,1.8,margin_curve_lps=tuple(tuple(R@u+t) for u in p))
    th=CustomAbutmentThresholds(1.5,sup,4.,80.,.01,.04,.2)
    q=evaluate_custom_abutment_qc(a,np.array(v)@R.T+t,np.array(f),thresholds=th,is_esthetic_zone=True)
    assert diag([q])["overall_status"] == q.status
    print(label,q.status,"%.8f %.9f %.10f %.9f"%(q.margin_coverage_fraction,q.max_subgingival_cement_depth_mm,q.max_supragingival_margin_exposure_mm,q.max_soft_tissue_blanching_mm),q.failure_reasons)
v=[]
f=[]
for a,b,c,d,z in [(-1.95,2.3,-1.95,1.95,-1),(-1.95,1.49,-1.95,1.95,2.7),(-.65,.65,.1,1.8,3.),(-5,5,-5,5,3.),(-5,5,-5,5,-1)]:
    v.extend([(a,c,z),(b,c,z),(b,d,z),(a,d,z)])
for i in range(20):
    j=i//4*4+(i+1)%4
    u,w=(i+4)%20,(j+4)%20
    f.extend([(i,w,j),(i,u,w)])
show("collar",v,f)
f[2:4]=[(1,5,2),(5,6,2)]
show("redrawn",v,f)
show("redrawn-X",v,f,X)
v=[(x,y,z) for y in (-5,5) for x,z in [(-5,.4),(1.5,.4),(1.5,1.6),(5,1.6),(5,3.5),(-5,3.5)]]
f=[(0,1,2),(0,2,5),(2,3,4),(2,4,5)]
f+=[(a+6,c+6,b+6) for a,b,c in f]
for i in range(6):
    j=(i+1)%6
    f.extend([(i,i+6,j+6),(i,j+6,j)])
show("base",v,f)
show("base-Y",v,f,Y)
d=8e-5
v=[(-6,-6,3.5),(2-d,-6,3.5),(2-d,6,3.5),(-6,6,3.5),(2,-6,-5),(2,6,-5),(6,-6,-5),(6,6,-5)]
f=[(0,1,2),(0,2,3),(1,4,5),(1,5,2),(4,6,7),(4,7,5)]
p=[(-2,-2,2.8),(2-d/2,-2,2.8),(2-d/2,2,2.8),(-2,2,2.8)]
show("step",v,f,I,2.8,p,3.55)
show("step-X",v,f,X,2.8,p,3.55)
for d in (5e-12,0.):
    v=[(-6,-6,3.5),(6,-6,3.5),(6,6,3.5),(-6,6,3.5),(2+d,-4,4),(4,0,6),(2+d,4,8)]
    f=[(0,1,2),(0,2,3),(4,5,6)]
    show(str(d),v,f,I,2.8)
    show(str(d)+"-X",v,f,X,2.8)
p=[(2.8,0,2.5),(0,2.8,2.4),(-2.8,0,2.5),(0,-2.8,2.6)]
for a in (2.6,2.5999):
    v[4:]=[(a,-.5,.25),(a,.5,.25),(a,0,3.2)]
    for pose in (I,X,Y):
        show("roof"+str(a),v,f,pose,2.5,p)
if sys.version_info[:2]==(3,9):
    custom_abutment_diagnostics=diag
    src=next(Path("tests").glob("test_v2_137*.py")).read_text(encoding="utf-8").splitlines(True)
    for lo,hi in [(64,77),(227,260),(1151,1456),(1458,1527)]:
        exec("from __future__ import annotations\n"+"".join(src[lo-1:hi]))
    for case in ["real_lower","real_upper"]:
        assert _find_demo_bundle_dir(case)==Path(os.environ["IMPLANTVN_DEMO_BUNDLE_DIR"])/case
        test_12_real_lower_and_real_upper_smoke_via_get_real_bundle(case)
        print(case,"test_12 assertions OK")
PY
)
guarded_run python "$V/python" -c "$PROBE"
guarded_run slicer "$S" -c "$PROBE"
```

Each run printed its own first line.

```text
3.14.6 /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2137/ivn/__init__.py
3.9.10 /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2137/ivn/__init__.py
```

The following lines were identical in both runs. Numeric columns give coverage, depth, exposure and blanching in that order. Roof poses run in order I, X, Y.

```text
collar FAIL 1.00000000 0.500000000 0.0000000000 0.466216216 ('SOFT_TISSUE_OVERCOMPRESSION',)
redrawn PASS 1.00000000 0.500000000 0.0000000000 0.050000000 ()
redrawn-X PASS 1.00000000 0.500000000 0.0000000000 0.050000000 ()
base FAIL 1.00000000 1.000000000 0.0000000000 0.500000000 ('SOFT_TISSUE_OVERCOMPRESSION',)
base-Y PASS 1.00000000 1.000000000 0.0000000000 0.000000000 ()
step PASS 1.00000000 0.700000000 3.5500000000 0.000047252 ()
step-X FAIL 1.00000000 0.700000000 3.5500000045 0.000047252 ('MARGIN_EXPOSED_SUPRAGINGIVAL',)
5e-12 PASS 1.00000000 0.700000000 0.0000000000 0.000000000 ()
5e-12-X PASS 1.00000000 0.700000000 0.0000000000 0.000000000 ()
0.0 PASS 1.00000000 0.700000000 0.0000000000 0.000000000 ()
0.0-X FAIL 1.00000000 3.200000089 0.0000000000 0.000000000 ('CEMENT_MARGIN_TOO_DEEP_SUBGINGIVAL',)
roof2.6 PASS 1.00000000 1.100000000 0.0000000000 0.200000000 ()
roof2.6 PASS 1.00000000 1.100000000 0.0000000000 0.200000000 ()
roof2.6 PASS 1.00000000 1.100000000 0.0000000000 0.200000000 ()
roof2.5999 FAIL 1.00000000 1.100000000 0.0000000000 0.200100000 ('SOFT_TISSUE_OVERCOMPRESSION',)
roof2.5999 FAIL 1.00000000 1.100000000 0.0000000000 0.200100000 ('SOFT_TISSUE_OVERCOMPRESSION',)
roof2.5999 FAIL 1.00000000 1.100000000 0.0000000000 0.200100000 ('SOFT_TISSUE_OVERCOMPRESSION',)
```

PythonSlicer also printed these two lines.

```text
real_lower test_12 assertions OK
real_upper test_12 assertions OK
```

</details>
