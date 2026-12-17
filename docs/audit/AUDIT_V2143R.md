VERDICT: FAIL

Audited Commit SHA: e8510e48
Main Base SHA: 928757dd
Finding Counts: P0: 0 | P1: 2 | P2: 1 | P3: 0

**Hold merge.** Two valid closed meshes change from FAIL to PASS at a 1000 mm rigid displacement. The evaluator and `bone_reduction_diagnostics` agree on both false passes in Python 3.14.6 and PythonSlicer 3.9.10.

## Findings

1. **P1 · A cut flush with a cavity roof counts bone across air.** In `ivn/bone_reduction_qc.py:1180–1194,1525–1531`, raw signs choose the slice, but the depth ray drops exits within `1e-10` mm of the plane. In `roof`, a tunnel spans `|x| < 5, 4 < z < 12` through the full 8 mm breadth. Cutting at z = 12 leaves 240 mm² and zero contiguous height at x = y = 0. Roundoff can include the roof while skipping that same exit. At seeds 4 and 6 the ray reaches z = 0 and certifies 12 mm against a 10 mm minimum. Use one consistent apical-side convention for near-plane faces and rays. Reject unresolved support instead of crossing a void.
2. **P1 · A scanline collinear with a hole edge misses the wall.** In `ivn/bone_reduction_qc.py:1384–1418,1443–1450`, strict signs of near-zero transverse offsets decide if the hole splits the interval. In `edge`, x = −2 follows the hole side from y = −1 to 1. At y = 2.5 the nearest corner is exactly 1.5 mm away, equal to the implant radius. At seed 2 QC changes from 4 mm width and 0 mm margin to 10 mm width and 1 mm margin, clearing 5.5 and 0.8 mm limits. Handle collinear spans explicitly and conservatively, with the same result in either scan direction.
3. **P2 · Prior P2-3 remains partly open.** `ivn/bone_reduction_qc.py:683,904–916` and `bone_reduction_step.py:417,443–460` allow a 6e−11 mm excess over the geometric maximum (6 − 4)/2 = 1 mm. The probe’s limit 1.00000000103 has an effective cutoff ≈ 1.00000000003 mm. Forging both margins to 1.00000000005 changes FAIL to PASS in both validators. This requires deliberate sub-tolerance manipulation. Cap each classification input at the exact geometric bound or reject impossible margins.

## Prior audit reconciliation

Compared `8dd8f3b` through `37725a92` (audit only) to `e8510e48`. The seven explicit limits and `1e-9 * max(1, |limit|)` boundary rule are unchanged. The only modified existing assertion corrects −0.5 to −1.0 mm for apical penetration plus safety radius at unchanged tolerance.

- **P1-1 and P1-2 closed.** Finite-cylinder segment minimization uses radius, flat caps, and rim extrema before subtracting the vital radius. Solid-angle containment precedes slicing and signed loop checks preserve the 192 and 192.8 mm² hole and island controls.
- **P2-1 and P2-2 closed for their reported defects.** The determinant scales with face-normal magnitude. All 50 original wall poses and 50 additional poses pass. NFKC normalization and case folding catch duplicate site and vital IDs. **P2-3 partial** as above. The original tilt, aggregate, margin and loop-count attacks are blocked. Tilt and extrema are recomputed and loops bounded by face count.
- **P3-1 and P3-2 addressed.** Centroid projection uses an 80-digit dot product. The rotated 1e8 mm check measures the plane encoded by the input floats. Strict graph and artifact key sets reject extra fields.

## Verification

49 tests passed. Both runtimes loaded this worktree and passed 50 synthetic control poses and local smoke tests on `real_lower` and `real_upper` (demo masks, synthetic vital paths). No GUI, Windows workstation or clinical validation. The contract diff and whitespace check were empty. The merge simulation exited 0. `main` advanced from `11745185` during the audit. The final comparison uses `928757dd`.

<details>
<summary>Exact commands and outputs from the worktree root</summary>

```sh
set -e
git rev-parse HEAD
git rev-parse 'e8510e48^{commit}'
git rev-parse main
git merge-base main HEAD
git diff --stat main...HEAD -- tests/contracts/
git merge-tree --write-tree main HEAD
git diff --check main...HEAD
git log --format='%h %s' 8dd8f3b..HEAD
```

```text
e8510e48e0653f69cc1b36ae24668e75017e963c
e8510e48e0653f69cc1b36ae24668e75017e963c
928757dd01144f9950eb90e3f8da7af38fe58816
db46219ba748bf7e87f756cded8ca4e4c5c30ea2
aa877f0b4022fdf04a050a877ecdfacd940b39a1
e8510e48 fix(V2-143): close all 7 AUDIT_V2143 findings (exact cylinder SDF, nested-shell solid angle, SE3 invariance, regressions)
37725a92 audit(V2-143): record gpro3 Neon Extra AUDIT_V2143 FAIL (0 P0, 2 P1, 3 P2, 2 P3)
```

```sh
export LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 PYTEST_ADDOPTS=-pno:cacheprovider
export IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles
export PYTHONPATH="/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2143:/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2143/slicer/ImplantVN"
V=/Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin
S=~/Applications/Slicer.app/Contents/bin/PythonSlicer
G=~/Desktop/implant/orchestrator-poc/ivn_team/resource_guard.py
"$V/python" "$G" --kind python --wait -- "$V/pytest" -q tests/test_v2_143*.py
"$V/python" "$G" --kind python --wait -- /bin/zsh -ec '
"$1/python" scripts/check_portability.py ivn slicer scripts
"$1/python" scripts/check_windows_readiness.py ivn slicer scripts
git diff --check main...HEAD
"$1/python" -c "import ast,pathlib,sys
for p in sys.argv[1:]: ast.parse(pathlib.Path(p).read_text(encoding=\"utf-8\"),feature_version=(3,9))
print(\"AST_39_OK\", len(sys.argv)-1)" ivn/bone_reduction_qc.py slicer/ImplantVN/ImplantVNLib/logic/bone_reduction_step.py tests/test_v2_143*.py
"$1/python" scripts/check_wp_gate.py --wp V2-143 --base main
' audit "$V"
```

```text
.................................................                        [100%]
49 passed in 11.40s
OK: 0 portability violations found.
Windows readiness: 276 files, 0 findings (advisory)
AST_39_OK 3
OK: WP V2-143 passed anti-shortcut & anti-overfit gate.
```

Both inline runs reuse fixture and smoke functions from the pinned test file in memory. Rows show mesh, seed (0 is identity), status, area (mm²), width, margin and residual height (mm). The margin row shows original status, original margin, forged core status and wrapper status.

```sh
for kind in python slicer; do
    exe="$V/python"
    if [ "$kind" = slicer ]; then exe="$S"; fi
    "$V/python" "$G" --kind "$kind" --wait -- "$exe" - <<'PY'
from __future__ import annotations
from pathlib import Path
import platform, ivn, ImplantVNLib, numpy as np
from ivn.frames import assert_rigid
p = next(Path("tests").glob("test_v2_143*.py"))
src = p.read_text(encoding="utf-8").splitlines(True)
for a,b in [(6,16),(25,191),(815,909),(917,991)]:
    exec("".join(src[a-1:b]))
for m in (ivn,ImplantVNLib):
    assert Path(m.__file__).resolve().is_relative_to(Path.cwd())
print(platform.python_version(),ivn.__file__)
P = AlveoloplastyPlaneSpec("CUT",(0,0,12),(0,0,1),(0,0,1))
T = _default_thresholds()
C = _default_ian_canal()
def site(x=0,y=0,d=4):
    return ReductionSiteSpec("S1",(x,y,12),(0,1,0),d,9)
def qc(mesh,s=site(),k=0,t=T,v=C):
    V,F = mesh
    R = _se3_rotation(k) if k else np.eye(3)
    A = np.array([600.,0.,800.]) if k else np.zeros(3)
    assert_rigid(np.vstack((np.c_[R,A],[0,0,0,1])))
    V,p1,ss,vv = _transform_problem(V,P,(s,),v,R,A)
    q = evaluate_bone_reduction_qc(V,F,plane_spec=p1,sites=ss,vital_structures=vv,thresholds=t)
    assert bone_reduction_diagnostics(q)["status"] == q.status
    return q
ridge = _knife_edge_ridge_mesh()
box = _axis_aligned_box_mesh(-20,20,-3,3,0,16)
I,J = _axis_aligned_box_mesh(-12,11,-2,1,1,9)
nested = np.vstack((ridge[0],I)),np.vstack((ridge[1],J+8))
for k in range(1,51):
    q = qc(ridge,k=k)
    assert q.passed and abs(q.plateau_area_mm2-240)<1e-11
    assert abs(qc(box,site(0,3),k).min_residual_bone_height_mm-12)<1e-11
    assert qc(nested,k=k).failure_reasons==("MESH_TOPOLOGY_INVALID",)
    for d in (2,4):
        vs = replace(C[0],points_lps=((0,2,3-d),(0,2+d,3)))
        q = qc(ridge,k=k,v=(vs,))
        assert abs(q.min_vital_structure_clearance_mm-(d/math.sqrt(2)-.5))<1e-11
        assert q.passed==(d==4)
print("50 poses: ridge, wall, off-cut nesting, skew rims OK")
U,F = _genus1_through_hole_block(x_out=20,y_out=8,x_in=5,y_in=4,z_bot=-4,z_top=4)
M = np.array([[1,0,0,0],[0,0,-1,0],[0,1,0,8],[0,0,0,1]])
assert_rigid(M)
tunnel = U @ M[:3,:3].T + M[:3,3],F
hole = _genus1_through_hole_block(x_out=13)
for name,mesh,s in [("roof",tunnel,site()),("edge",hole,site(-2,2.5,3))]:
    for k in (0,2,4,6):
        q=qc(mesh,s,k)
        assert q.mesh_topology_valid
        print(name,k,q.status,*(round(x,4) for x in (q.plateau_area_mm2,q.min_plateau_width_mm,q.min_buccolingual_wall_margin_mm,q.min_residual_bone_height_mm)))
a = qc(_knife_edge_ridge_mesh(),t=replace(T,min_buccolingual_wall_margin_mm=1.00000000103))
m = 1.00000000005
sm = replace(a.site_metrics[0],buccolingual_wall_margin_mm=m)
b = replace(a,site_metrics=(sm,),min_buccolingual_wall_margin_mm=m,status="PASS",passed=True,failure_reasons=())
b.validate()
print("margin",a.status,a.min_buccolingual_wall_margin_mm,b.status,bone_reduction_diagnostics(b)["status"])
for key,mask,sign in [("real_lower","mandible",1.),("real_upper","maxilla_skull",-1.)]:
    test_real_lower_and_real_upper_bone_reduction_smoke(key,mask,sign)
    print(key,"smoke OK")
PY
done
```

```text
3.14.6 /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2143/ivn/__init__.py
50 poses: ridge, wall, off-cut nesting, skew rims OK
roof 0 FAIL 240.0 0.0 -7.0 0.0
roof 2 FAIL 280.0 4.0 -2.0 12.0
roof 4 PASS 320.0 8.0 2.0 12.0
roof 6 PASS 320.0 8.0 2.0 12.0
edge 0 FAIL 252.0 4.0 0.0 12.0
edge 2 PASS 252.0 10.0 1.0 12.0
edge 4 FAIL 252.0 4.0 -0.0 12.0
edge 6 FAIL 252.0 4.0 0.0 12.0
margin FAIL 1.0 PASS PASS
real_lower smoke OK
real_upper smoke OK
3.9.10 /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2143/ivn/__init__.py
50 poses: ridge, wall, off-cut nesting, skew rims OK
roof 0 FAIL 240.0 0.0 -7.0 0.0
roof 2 FAIL 279.8927 0.0 -2.0103 0.0
roof 4 PASS 320.0 8.0 2.0 12.0
roof 6 PASS 320.0 8.0 2.0 12.0
edge 0 FAIL 252.0 4.0 0.0 12.0
edge 2 PASS 252.0 10.0 1.0 12.0
edge 4 FAIL 252.0 4.0 -0.0 12.0
edge 6 FAIL 252.0 4.0 0.0 12.0
margin FAIL 1.0 PASS PASS
real_lower smoke OK
real_upper smoke OK
```

</details>
