VERDICT: FAIL

Audited Commit SHA: fb30d778
Main Base SHA: 446ec97c
Finding Counts: P0: 3 | P1: 3 | P2: 1 | P3: 0

# AUDIT-V2156R independent re-audit

**Withhold sign-off.** All 42 tests pass. Both runtimes nevertheless accept a blind hole, incomplete enclosure and an out-of-tolerance bore. A valid control changes verdict under SE(3). Findings count distinct causes. Both headless samples exercise real open IOS rejection and synthetic guides anchored at arch centroids. No clinical validation, print, GUI or Windows test.

## Findings

Line numbers refer to `ivn/guide_export_package_qc.py`. “Step” means `slicer/ImplantVN/ImplantVNLib/logic/guide_export_package_step.py`. All geometry probes pass both manifold and float32 topology checks. Step agrees with core. Dimensions are mm.

| ID | Reproduction and consequence | Cause and correction |
|---|---|---|
| P0-1 | `blind` is a single closed shell. A solid 0.90 mm floor seals the bore at z = −0.10, just beyond the BOM exit at 0. QC reports an open bore in both poses. Moving the floor flush fails correctly. | 2110–2148 restrict rays and clipping to a 0.05 extension. Verify that the path actually exits the guide on both ends. A fixed extension cannot establish a through-hole. |
| P0-2 | `single` removes 270° of wall from z = 2.32 to 2.94 and passes. Moving the same gap to 2.70–3.32 fails. `slots` removes 270° across 8 × 0.45 = 3.60 of 6 and passes in both poses. | 2171–2202 and 2335–2348 check 11 planes plus global span and azimuth. Prove continuous support over axial intervals between mesh events, including transitions. |
| P0-3 | `oversize` reaches radius 3.50 at z = 2.625. True error 1.00 exceeds 0.05, reported error 0.01203818 passes. `in-band` spans radii 2.5 cos(π/32) to 2.54, true error 0.04. It flips PASS → FAIL after a rigid transform. | 1769, 1903–1905 and 2272–2284 discard steep faces between planes but reject them on a plane. Measure extrema on the visible wall including slopes and use consistent edge predicates. |
| P1-1 | `collar0.18` passes a detached r = 2.5–2.7 tube in an oversized r = 4–9 annulus at z = 0.18–0.68. The full-height outer annulus fails. | 1915–1934, 2204–2226 and 2258–2262 test enclosing components at sampled heights and the midpoint. Check attachment or enclosure throughout component overlap. |
| P1-2 | `sites0` and `sites0.02` count one bore as two matches for FDI-46 and FDI-47, satisfying a minimum of two. `sites13` has two actual bores. | 2401–2410, 2455–2468 and 2486–2489 deduplicate text and count rows. Require distinct physical bore matches across sites. |
| P1-3 | A changed case ID with the digest of `{}` is rejected normally. Both validators accept it when the shared JSON encoder returns `{}`. This requires in-process modification, within Step's explicit monkeypatch claim. | 72–73, 851–859 and Step 55–56, 220–228 bind dumps but still dispatch to mutable encoder methods. Guard the serialization path and scope the integrity claim to a defined trust boundary. |
| P2-1 | `source` passes at 0.049995 error. The same vertices rounded as binary STL give 0.05001402 and fail the 0.05 limit. The excess is 0.00001402. | 1435–1547 and 2427–2465 check float32 topology while measuring the original wall. Recheck the exported geometry near dimensional limits. This is a numerical boundary finding. |

## Disposition of AUDIT_V2156.md

`git log --format='%h %s' 70a27b41..HEAD` and `git diff --numstat 70a27b41..HEAD` identify audit-only `6d866e40` and implementation `fb30d778`. The latter adds 653 test lines with zero deletions. No change to the caller's verdict thresholds or `1e-9 * max(1, abs(thr))` boundary.

| Prior IDs | Evidence at HEAD |
|---|---|
| P0-1, P0-2 | Tests 15–16 reject flush caps, diaphragms, the oblique rod and off-axis pin. The 3D AABB/slab replaces the vertex filter. P0-2 closes. Through-hole verification remains incomplete under new P0-1. |
| P0-3, P0-4 | Supporting-plane separation and centered area fix the flange predicate. Test 17 passes 36 rotations and 8 rigid poses. Test 18 rejects walls, partial collars, pillars, pads and the washer. Broader invariance and enclosure fail under new P0-2/3. |
| P1-1, P1-2 | Tests 19–20 exercise inter-shell winding rejection and the tiny-axis guard. Nested shells and sub-ULP crashes close. Floating collars remain under new P1-1. |
| P1-3, P1-4 | Tests 21–22 cover direct dumps/SHA/validate patches, one ULP, negative zero, referenced vertices, seams and float32 intersections. Those cases close. See new P1-3 and the separate P2-1 dimensional limit. |
| P2-1/2/3, P3-1 | Test 23 and inspection confirm PCA fallback and 512-wide tiling, dash folding and DICOM-key rejection in both paths, and 20,000 nodes for the 450-row case. Closed. |

<details>
<summary>Verification commands and exact output</summary>

All commands below exited 0. Empty output for the contracts diff and whitespace check. Main contains V2-172. The merge simulation was clean. Runtime results are for the requested HEAD, whose BVH predates V2-172. The actual common ancestor differs from the main tip.

```console
$ git rev-parse HEAD
fb30d7783949d3e14d7bfe47b039866654eed452
$ git rev-parse main
446ec97c3ee244a45fab6c638d651df704d2570d
$ git diff --stat main...HEAD -- tests/contracts/
$ git merge-tree --write-tree main HEAD
23461db6b15585f7275f613c582c1c51fe19cd8b
$ git merge-base main HEAD
34ed38875ab3dada90ee68eaa36bb67b52f91376
```

### Guarded zsh commands and output

```zsh
cd /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2156
export LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 PYTEST_ADDOPTS="-p no:cacheprovider"
export IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles
export PYTHONPATH="$PWD:$PWD/slicer/ImplantVN"
P=/Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin
S=~/Applications/Slicer.app/Contents/bin/PythonSlicer
G=~/Desktop/implant/orchestrator-poc/ivn_team/resource_guard.py
guard() { "$P/python" "$G" --kind "$1" --wait -- "${@:2}"; }
guard python "$P/pytest" -q tests/test_v2_156_guide_export_package_and_bom_qc.py
guard python "$P/python" scripts/check_portability.py ivn slicer scripts &&
guard python "$P/python" scripts/check_windows_readiness.py ivn slicer scripts &&
guard python git diff --check main...HEAD &&
guard python "$P/python" -c 'import ast,pathlib,subprocess
paths=subprocess.check_output(["git","diff","--name-only","main...HEAD","--","*.py"],text=True).splitlines()
for p in paths: ast.parse(pathlib.Path(p).read_text(encoding="utf-8"),filename=p,feature_version=(3,9))
print("AST_39_OK",len(paths))' &&
guard python "$P/python" scripts/check_wp_gate.py --wp V2-156 --base main
```

```text
..........................................                               [100%]
42 passed in 42.73s
OK: 0 portability violations found.
Windows readiness: 276 files, 0 findings (advisory)
AST_39_OK 3
OK: WP V2-156 passed anti-shortcut & anti-overfit gate.
```

### Identical inline probe on both runtimes

PythonSlicer lacks pytest. The in-memory loader selects the existing imports, geometry helpers and smoke function, omitting pytest and decorators. No test files changed. The geometry oracle uses the explicit profiles below. The probe prints name, status, matched count, maximum error rounded to eight places and any failure reason.

```zsh
probe=$(cat <<'PY'
import sys, ivn, pathlib, ast
print(sys.version.split()[0], ivn.__file__, flush=True)
assert pathlib.Path(ivn.__file__).resolve().parent == pathlib.Path.cwd() / "ivn"
p = pathlib.Path("tests/test_v2_156_guide_export_package_and_bom_qc.py")
tree = ast.parse(p.read_text(encoding="utf-8"))
tree.body = [n for n in tree.body if isinstance(n, ast.ImportFrom)
    or isinstance(n, ast.Import) and n.names[0].name != "pytest"
    or isinstance(n, ast.FunctionDef) and n.name.startswith(("_","test_14_"))]
for n in tree.body:
    if isinstance(n, ast.FunctionDef): n.decorator_list = []
exec(compile(tree,str(p),"exec"))
from ivn.frames import assert_rigid
from unittest.mock import patch
H,B,D = _make_hollow_cylinder_mesh, _default_bom_entry, guide_export_package_diagnostics
def run(name,m,b=None,count=1):
    q=evaluate_guide_export_package_qc(*m,embossed_label=_default_label(),sleeve_bom=b or [B()],
        thresholds=_default_thresholds(min_bom_sleeve_count=count))
    assert D(q)["status"]==q.status and q.is_watertight_manifold and q.stl_float32_safe
    print(name,q.status,q.n_open_matched_sleeves,round(q.max_bore_radius_error_mm,8) if q.max_bore_radius_error_mm else None,*q.failure_reasons)
    return q
def both(name,m):
    A=np.eye(4)
    A[:3,:3]=R=_rodrigues((2,-3,1),.813)
    A[:3,3]=t=np.array([1000.,-1000.,1000.])
    assert_rigid(A)
    return run(name,m),run(name+"-SE3",(_se3_pts(m[0],R,t),m[1]),
        [B(entry_lps=_se3_vec((0,0,6),R,t),exit_lps=tuple(t))])
ref,q=both("full",H())
assert max(abs(getattr(ref,k)-getattr(q,k)) for k in ("mesh_volume_mm3","max_extent_mm","max_bore_radius_error_mm"))<1e-11
def blind(d):
    v,f=H(z0=-1.)
    v[128:192,2]=-d
    v=np.vstack([v,[0,0,-1],[0,0,-d]])
    i=np.arange(64)
    j=(i+1)%64
    f[np.arange(64)*8+4]=np.c_[i*0+256,j,i]
    f[np.arange(64)*8+5]=np.c_[i*0+257,i+128,j+128]
    return v,f
run("flush",blind(0))
both("blind",blind(.10))
run("through",H(z0=-1.))
def layers(z,peak=None):
    parts=[]
    for j,(a,b) in enumerate(zip(z,z[1:])):
        if peak is None and j%2:
            v,f=_make_annular_arc_mesh(th0_deg=0,th1_deg=90,n_seg=8,z0=a,z1=b)
        else:
            v,f=H(z0=a,z1=b,n_theta=32)
            if peak:
                for r in (64,96):
                    if v[r,2]==z[2]: v[r:r+32,:2]*=peak/2.5
        parts.append((v,f))
    v,f=_merge_meshes(parts)
    v,i=np.unique(v.round(12),axis=0,return_inverse=True)
    f=i.reshape(-1)[f]
    _,ix,c=np.unique(np.sort(f,axis=1),axis=0,return_index=True,return_counts=True)
    return v,f[ix[c==1]]
both("slots",layers([0]+[.75*k+d for k in range(8) for d in (.15,.60)]+[6]))
run("single",layers([0,2.32,2.94,6]))
run("sampled",layers([0,2.7,3.32,6]))
both("oversize",layers([0,2.325,2.625,2.925,6],3.5))
both("in-band",layers([0,3,3.015625,3.03125,6],2.54))
for a,b in [(0,6),(.18,.68)]:
    run("collar"+str(a),_merge_meshes([H(r_out=2.7),H(z0=a,z1=b,r_in=4,r_out=9)]))
for x in (0,.02,13):
    m=H() if x<1 else _merge_meshes([H(),H(center_xy=(x,0))])
    run("sites"+str(x),m,[B(),B(site_id="FDI-47",entry_lps=(x,0,6),exit_lps=(x,0,0))],2)
v,f=H(center_xy=(1000,1000),r_in=2.549995)
bom=[B(entry_lps=(1000,1000,6),exit_lps=(1000,1000,0))]
run("source",(v,f),bom)
run("f32",(v.astype("<f4").astype(float),f),bom)
bad=copy.copy(ref)
object.__setattr__(bad,"case_id","EXP-47")
object.__setattr__(bad,"manifest_sha256",hashlib.sha256(b"{}").hexdigest())
def check(fn):
    try: return fn(bad)["status"]
    except (GuideExportPackageError,GuideExportPackageStepError): return "rejected"
print("normal",check(GuideExportPackageQC.validate),check(D))
with patch.object(json.JSONEncoder,"encode",lambda *a,**kw:"{}"):
    print("encoder",check(GuideExportPackageQC.validate),check(D))
PY
)
guard python "$P/python" - <<< "$probe" &&
guard slicer "$S" - <<< "$probe"
```

First line of each run, in order

```text
3.14.6 /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2156/ivn/__init__.py
3.9.10 /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2156/ivn/__init__.py
```

Exact remaining output of each run

```text
full PASS 1 0.00301136
full-SE3 PASS 1 0.00301136
flush FAIL 0 None SLEEVE_BORE_MISSING_OR_OBSTRUCTED
blind PASS 1 0.00301136
blind-SE3 PASS 1 0.00301136
through PASS 1 0.00301136
slots PASS 1 0.01203818
slots-SE3 PASS 1 0.01203818
single PASS 1 0.01203818
sampled FAIL 0 None SLEEVE_BORE_MISSING_OR_OBSTRUCTED
oversize PASS 1 0.01203818
oversize-SE3 PASS 1 0.01203818
in-band PASS 1 0.01203818
in-band-SE3 FAIL 0 None SLEEVE_BORE_MISSING_OR_OBSTRUCTED
collar0 FAIL 0 None SLEEVE_BORE_MISSING_OR_OBSTRUCTED
collar0.18 PASS 1 0.00301136
sites0 PASS 2 0.00301136
sites0.02 PASS 2 0.02298727
sites13 PASS 2 0.00301136
source PASS 1 0.049995
f32 FAIL 0 0.05001402 SLEEVE_BORE_RADIUS_MISMATCH
normal rejected rejected
encoder PASS PASS
```

To repeat the 3.14.6 trace, omit the block from `def blind` up to `def layers` and replace the probe from `both("slots",` onward with the following. The trace prints the return line, local slice height and inward cosine.

```python
def trace_slice(frame, event,arg):
    if frame.f_code.co_name == "_check_bore_slice_2d":
        if event=="return" and arg is None:
            print(frame.f_lineno,frame.f_locals.get("z_s"),frame.f_locals.get("inw"))
        return trace_slice
sys.settrace(trace_slice)
both("in-band",layers([0,3,3.015625,3.03125,6],2.54))
sys.settrace(None)
```

```text
3.14.6 /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2156/ivn/__init__.py
full PASS 1 0.00301136
full-SE3 PASS 1 0.00301136
in-band PASS 1 0.01203818
1905 3.0000000000000133 0.3653764920981433
in-band-SE3 FAIL 0 None SLEEVE_BORE_MISSING_OR_OBSTRUCTED
```

### Local headless sample smoke

```zsh
guard slicer "$S" - <<'PY'
import sys, ivn, pathlib, ast
print(sys.version.split()[0], ivn.__file__, flush=True)
assert pathlib.Path(ivn.__file__).resolve().parent == pathlib.Path.cwd() / "ivn"
p = pathlib.Path("tests/test_v2_156_guide_export_package_and_bom_qc.py")
tree = ast.parse(p.read_text(encoding="utf-8"))
tree.body = [n for n in tree.body if isinstance(n, ast.ImportFrom)
    or isinstance(n, ast.Import) and n.names[0].name != "pytest"
    or isinstance(n, ast.FunctionDef) and n.name.startswith(("_","test_14_"))]
for n in tree.body:
    if isinstance(n, ast.FunctionDef): n.decorator_list = []
exec(compile(tree,str(p),"exec"))
for key in ("real_lower","real_upper"):
    test_14_real_lower_and_real_upper_export_package_smoke(key,None)
    print(key,"raw FAIL topology; anchored PASS; SE3 <1e-11; graph unchanged")
PY
```

```text
3.9.10 /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2156/ivn/__init__.py
real_lower raw FAIL topology; anchored PASS; SE3 <1e-11; graph unchanged
real_upper raw FAIL topology; anchored PASS; SE3 <1e-11; graph unchanged
```

</details>
