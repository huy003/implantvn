VERDICT: FAIL

Audited Commit SHA: c1d977aa
Main Base SHA: 446ec97c
Finding Counts: P0: 2 | P1: 5 | P2: 2 | P3: 1

# AUDIT-V2171R · Independent cross-model review

**Withhold sign-off.** Both Python 3.14.6 and headless PythonSlicer 3.9.10 reproduced every finding below at `c1d977aa13e7a55973f754545054b8ae68751414`. Counts group related failures by root cause. All identifiers and review events in the probes are synthetic.

## Blocking findings

- **P0-1 · Identifiers persist across all four guards** (prior P0-5). The duplicated patterns in `ivn/knowledge/store.py:178–236`, `real_setup.py:275–322`, `mesh_qc.py:864–912` and `xnav_case_export.py:898–957` miss [DICOM PN](https://dicom.nema.org/medical/dicom/2019a/output/chtml/part05/sect_6.2.html) separators, the [SimpleITK Patient Name tag](https://simpleitk.readthedocs.io/en/v2.3.0/link_DicomSeriesReadModifyWrite_docs.html) and lowercase variants. Each `stored` row confirms literal bytes in EKB, unlock JSON, XNav JSON and tar. EKB verifies, mesh passes, XNav reports `phi_free=True` and the package passes. Centralize normalization and restrict identifiers to pseudonymous forms.
- **P0-2 · XNav accepts identifying tar headers** (prior P0-3). `xnav_case_export.py:478–508` counts and compares regular files but ignores owner metadata. Repacking the same three payloads with the blocked name in USTAR `uname` gives `tar uname True True`. Compare the archive against the deterministic output of `mininavident_style_tar`, including headers.
- **P1-1 · A shifted canal mask enters the cache** (adjacent to prior P2-1). `seg_runner.py:1681–85,1713–22,1917–33` reads bytes 348–351 of a single-file NIfTI as voxels. With only the offset changed, all five IDs survive, yet the 24-voxel canal has **48 differing voxels** against the reference, versus zero at offset 352. The second call hits the cache. Enforce the [NIfTI-1 single-file minimum of 352 bytes, Q21](https://nifti.nimh.nih.gov/nifti-1/documentation/faq/), or reject before reading the payload.
- **P1-2 · Reviewer evidence can reference the wrong allowlist** (prior P0-1/P1-4). `knowledge/store.py:684–711` hashes a guarded read, then `decision/model.py:136–147,177–185` reopens the path. A deterministic link swap between those reads admits reviewer 2, absent from the hashed list. The stored hash still matches the old list and all seven events verify. Both static controls reject. Parse, authorize and hash the same open-file snapshot.
- **P1-3 · A successful EKB append makes the ledger unreadable.** `knowledge/store.py:417,627–635,1029,1104` strips a trailing U+2028 for validation, stores it literally and splits the JSON record at that character. Both `verify()` and a new reader fail after `record_followup` returns. Validate the original text and split JSONL only at LF.
- **P1-4 · Contradictory clinical claims pass XNav** (prior P1-9). `xnav_case_export.py:266–285,365–380,465–513,1594–99` copies the preset source into `assumption`. The exporter writes “APPROVED FOR CLINICAL SURGERY” and both verifiers pass. Separately, falsifying `roundtrip_check.label` or disabling `requires_doctor_confirmation` fails standalone QC but passes the disk verifier. Apply the same research-only rules to all three fields before write and on read. No ReviewGraph transition occurred.
- **P1-5 · Wrong units pass numeric round-trip.** Changing only `navident_research.unit` from `mm` to `cm` and refreshing the tar passes both verifiers. `xnav_case_export.py:509–513,1559–1660` and `nav_export.py:948–991` compare unchanged numbers without enforcing the declared unit. Require `mm` before interpreting collar and apex coordinates.

## Other findings

- **P2-1 · Default preset exempts its own content** (prior P1-9). `xnav_case_export.py:229–241,274–280` uses the mutable default as its own reference. The same synthetic `dossier` is rejected as a custom file and accepted when the probe redirects `PRESET_PATH` to it. Pin trusted boilerplate independently. This field was not exported.
- **P2-2 · Timestamp type check is incomplete** (prior P0-2). `xnav_case_export.py:1009–12,1577–1605,1665–89` checks only strings. Standalone QC passes a boolean, integer and array as `created_utc`. Require a scalar valid UTC string when non-null, preserving the generator’s null value.
- **P3-1 · Append cost remains quadratic** (prior P3-1). `knowledge/store.py:992–1015,1070–75,1095–1100` saves repeated text scans but still reads, hashes and deep-copies the prefix. Instrumentation counted 49 and 225 event copies for 8 and 16 proposals, matching `(N−1)²`. Use a count/hash fast path for append and retain full independent verification.

## Prior audit disposition

Reviewed `e601a293` → prior report `447fbdac` → fix `c1d977aa`. The hotfix test delta is additive. No contract changes or loosened clinical limits found in that fix.

| Prior IDs | Checks and outcome |
|---|---|
| P0-1 through P0-5 | Direct error echo, bad UTC strings, duplicate members, non-JSON unlock values and the original text vectors are blocked. P0-4 closed. Remaining gaps above affect the other four. |
| P1-1, P1-2, P1-3 | Closed. Touching nested shells and shared edges/vertices fail, even with intersection checks disabled for shared topology. Unwelded 10 mm cube passes at 0 and 1000 mm translation with volume 1000 mm³. Extreme coordinates raise MeshError. |
| P1-4, P1-9 | Partial. Final-component dangling append, forged label file and invalid extra preset numbers blocked. See P1-2, P1-4 and P2-1 above. |
| P1-5 through P1-8 | Closed for the reported cases. Finite median at 1e308, mixed booleans rejected, ASCII dates and sinus order enforced, equal-bound crop returns one depth and subminimum steps fail. |
| P2-1 through P2-4 | Original defects closed. Hazard-only parameters and NaN offsets rejected, numeric boolean deltas blocked, negative seed rejected, both triplet filters reject 0.149 and retain 0.151 at scales 1 and 1e80, bad face indices rejected. Separate offset defect above. |
| P3-1, P3-2 | Prefix tampering still detected. Complexity remains open. Float32 overflow clamp rejected and live VTK measured 1.0 mm against 1.0 mm expected. |

**Verification scope.** 66 hotfix tests passed. An additional 888 passed and 9 skipped. The requested `tests/test_v2_171_p0_ekb_xnav_core_hotfix.py` is absent. The sole tracked V2171 test appears below. Both local BlueSky bundles passed the PythonSlicer navigation check with simulated poses, 20 negative controls each and the original 1e-6 mm/degree limits. No full repository suite, Windows, MRML UI, patient data or clinical validation. Only this report was added.

**Git.** `main` advanced during review. The header uses its final checked tip. The common ancestor is `d430d868`. Both contract diff and whitespace checks were silent. Merge-tree returned a clean tree. No merge performed.

## Exact commands and outputs

Run from the audited worktree in zsh. The environment below applies to every guarded command. The host guard needed access to `top` outside the sandbox. All recorded commands exited 0. The probe prints observed failures and asserts the controls.

```zsh
export LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 PYTEST_ADDOPTS="-p no:cacheprovider"
export IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles
export PYTHONPATH="/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2171:/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2171/slicer/ImplantVN"
V=/Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin
S=~/Applications/Slicer.app/Contents/bin/PythonSlicer
G=~/Desktop/implant/orchestrator-poc/ivn_team/resource_guard.py
guard() { "$V/python" "$G" --kind "$1" --wait -- "${@:2}"; }
```

<details>
<summary>Git and static checks at the final main tip</summary>

```zsh
set -e
git rev-parse HEAD
git rev-parse main
git merge-base main HEAD
git diff --stat main...HEAD -- tests/contracts/
git merge-tree --write-tree main HEAD
git diff --check main...HEAD
git ls-files 'tests/test_v2_171*'
guard python "$V/python" scripts/check_portability.py ivn slicer scripts
guard python "$V/python" scripts/check_windows_readiness.py ivn slicer scripts
guard python git diff --check main...HEAD
guard python "$V/python" -c 'import ast, subprocess, pathlib
files = subprocess.check_output(["git","diff","--name-only","main...HEAD","--","*.py"], text=True).splitlines()
for p in files: ast.parse(pathlib.Path(p).read_text(encoding="utf-8"), filename=p, feature_version=(3,9))
print("Python 3.9 AST OK:",len(files),"files")'
guard python "$V/python" scripts/check_wp_gate.py --wp V2-171-P0-EKB-XNAV-CORE --base main
git rev-parse main
```

```text
c1d977aa13e7a55973f754545054b8ae68751414
446ec97c3ee244a45fab6c638d651df704d2570d
d430d868675b34e6fc46faad407b570e7e330880
f7dde5f0b6db85c9d344a62a19f7b4e097695bff
tests/test_v2_171_xa_core_geo6_p0_ekb_xnav_core_hotfix.py
OK: 0 portability violations found.
Windows readiness: 276 files, 0 findings (advisory)
Python 3.9 AST OK: 15 files
OK: WP V2-171-P0-EKB-XNAV-CORE passed anti-shortcut & anti-overfit gate.
446ec97c3ee244a45fab6c638d651df704d2570d
```

</details>

<details>
<summary>Hotfix and related regression runs</summary>

```zsh
guard python "$V/pytest" -q tests/test_v2_171_xa_core_geo6_p0_ekb_xnav_core_hotfix.py
```

```text
..................................................................       [100%]
66 passed in 5.25s
```

```zsh
guard python "$V/pytest" -q tests/contracts/test_de02_knowledge_base.py tests/contracts/test_de02b_hardening.py tests/contracts/test_wp01b_mesh_qc.py tests/test_a1120_opening_crop.py tests/test_ekb_report.py tests/test_fdi_assign.py tests/test_mesh_decimate.py tests/test_mesh_qc_extra.py tests/test_nav_export.py tests/test_reg_init_triplet.py tests/test_reg_init_triplet_bsr.py tests/test_sdf_backends.py tests/test_seg_runner.py tests/test_v2_101_fdi_arch_ordering_and_xnav_export_integrity_qc.py tests/test_v2_13_nav_export_proto.py tests/test_v2_16_real_setup.py tests/test_v2_48_nav_export_frames.py tests/test_v2_66_reg_p2v_p1_and_core_p2.py tests/test_v2_99_mesh_printability_and_decimation_fidelity_qc.py
```

```text
........................................................................ [  8%]
........................................................................ [ 16%]
.................................................................sssssss [ 24%]
ss...................................................................... [ 32%]
........................................................................ [ 40%]
........................................................................ [ 48%]
........................................................................ [ 56%]
........................................................................ [ 64%]
........................................................................ [ 72%]
........................................................................ [ 80%]
........................................................................ [ 88%]
........................................................................ [ 96%]
.................................                                        [100%]
888 passed, 9 skipped in 83.31s (0:01:23)
```

</details>

<details>
<summary>Both local bundles, aggregate output only</summary>

```zsh
guard slicer "$S" -c 'import runpy, tempfile, contextlib, io
with tempfile.TemporaryDirectory() as tmp:
    tempfile.tempdir = tmp
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf): runpy.run_path("scripts/slicer_nav_export_check.py")["main"]()
    for line in buf.getvalue().splitlines():
        if any(s in line for s in ("mode=", "fail-closed", "SUMMARY", "PASS [")): print(line)'
```

```text
[NAV] mode=PythonSlicer python=3.9.10 numpy=1.26.4 ivn=/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2171/ivn/__init__.py
[NAV] real_lower: 20 ca fail-closed (affine det<0/NaN/suy bien/shear, image_position NaN/1e9/thieu, truc 0, det=-1, scale=1.1, goi bi sua) deu bi tu choi, khong ghi thu muc
[NAV] real_upper: 20 ca fail-closed (affine det<0/NaN/suy bien/shear, image_position NaN/1e9/thieu, truc 0, det=-1, scale=1.1, goi bi sua) deu bi tu choi, khong ghi thu muc
[NAV] SUMMARY {"real_lower": {"apex_mm": 2.93e-14, "axis_deg": 0.0, "gpi_mm": 4.974e-14, "navident_apex_mm": 4.766e-14, "navident_axis_deg": 1.527e-13, "navident_platform_mm": 0.0, "platform_mm": 2.93e-14}, "real_upper": {"apex_mm": 2.935e-14, "axis_deg": 1.639e-15, "gpi_mm": 4.263e-14, "navident_apex_mm": 5.635e-15, "navident_axis_deg": 3.206e-14, "navident_platform_mm": 0.0, "platform_mm": 2.93e-14}}
[NAV] PASS [PythonSlicer]
```

</details>

<details>
<summary>Dual-runtime reproduction of all findings and analytical controls</summary>

The inline probe uses five existing fixture builders and temporary synthetic files. In `stored` rows the last four fields are event count, mesh status, standalone PHI-free flag and package pass. For JSON mutations the last two fields are package pass and standalone status. The allowlist hook changes only the temporary path between the two real reads. The NIfTI runner injects the production parser output, without inference.

```zsh
set -e
p=$(cat <<'PY'
from __future__ import annotations
import ast, copy, gzip, hashlib, io, json, struct, sys, tarfile, tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np, ivn
from ivn import real_setup, mesh_qc as M, xnav_case_export as X, seg_runner as S, sdf_vtk as D
from ivn.decision import Candidate, Constraint, DecisionConfig, ImplantPlan, Objective, decide
from ivn.knowledge import store as K
print(sys.version.split()[0], ivn.__file__)
assert Path(ivn.__file__).resolve().parent == Path.cwd()/"ivn"
REVIEWER = "SYNTHETIC-REVIEWER-1"
seg_runner = S
for file in ["test_v2_171_xa_core_geo6_p0_ekb_xnav_core_hotfix.py","test_seg_runner.py"]:
    src = (Path("tests")/file).read_text(encoding="utf8")
    for node in ast.parse(src).body:
        if getattr(node,"name","") in ("_make_unlock_fixture","_sample_decision_bundle","_r2_cube_mesh","_write_label_nifti_gz","_make_five_label_array"):
            exec(ast.get_source_segment(src,node))
v,f = _r2_cube_mesh((0,)*3,(10,)*3)
def mesh(a=v,b=f,**kw):
    return M.evaluate_guide_printability_mesh_qc(a,b,min_edge_length_mm=.5,max_aspect_ratio=10,min_wall_volume_mm3=10,**kw)
bounds = dict(min_implant_length_mm=6,max_implant_length_mm=18,min_implant_diameter_mm=3,max_implant_diameter_mm=6)
def qc(x): return X.verify_xnav_case_export_integrity(x,**bounds)
def blocked(err,fn):
    try: fn()
    except err: return True
    return False
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp).resolve()
    d = root/"pkg"
    def export(i,preset=None):
        return X.export_xnav_research(d,case_id="SYN",site_fdi=46,volume=np.ones((4,4,4),np.int16),
            implant_id=i,platform_lps=(1,2,3),axis_lps=(0,0,-1),diameter_mm=4,length_mm=10,preset_path=preset)
    files = export("IMP")
    j,t,n = (files[k] for k in (X.XNAV_JSON_NAME,X.XNAV_TAR_NAME,X.NAV_PLAN_NAME))
    base = json.loads(j.read_bytes())
    def passed(): return X.verify_xnav_research_package(d)["passed"]
    def pack(x):
        j.write_bytes(json.dumps(x).encode())
        t.write_bytes(X.N.mininavident_style_tar({j.name:j.read_bytes(),n.name:n.read_bytes()}))
    assert passed() and qc(base).status == "PASS" and mesh().status == "PASS"
    c,cfg = _sample_decision_bundle()
    kb = K.KnowledgeBase(root/"kb.jsonl")
    def propose(): return kb.record_proposal(case_ref="SYN",site_fdi=46,candidates=c,result=decide(c,cfg),config=cfg)
    def review(rid,who=REVIEWER,path=None):
        kb.record_review(rid,reviewer=who,reviewers_path=path,verdict="rejected_all",base_candidate_id=None,
            approved_plan=None,reasons={"_overall":{"code":"other","text":"synthetic"}})
    rid = propose()
    review(rid)
    u = _make_unlock_fixture()
    out = root/"test.local.json"
    def save(s): real_setup.save_unlock(dict(u,clinic_note=s),path=out)
    def note(s): kb.record_followup(rid,by=REVIEWER,date="2026-01-02",outcome={"note":s})
    print("baseline",kb.verify()[0],mesh().status,qc(base).status,passed())
    secret = "Nguyen Van A"
    assert blocked(K.KnowledgeError,lambda:note(secret)) and blocked(real_setup.SetupError,lambda:save((secret,)))
    assert blocked(X.N.NavExportError,lambda:export(secret)) and blocked(M.MeshError,lambda:mesh(part_id=secret))
    for s in ["Nguyen^Van^A","0010|0010","nguyen gia a"]:
        note(s)
        save(s)
        export(s)
        x = json.loads(j.read_bytes())
        assert all(s.encode() in a.read_bytes() for a in (kb.path,out,j,t))
        print("stored",s,kb.verify()[0],mesh(part_id=s).status,qc(x).phi_free,passed())
    export("IMP")
    with tarfile.open(t) as src, tarfile.open(root/"alt.tar","w",format=tarfile.USTAR_FORMAT) as dst:
        for m in src:
            m.uname = secret
            dst.addfile(m,src.extractfile(m))
    (root/"alt.tar").replace(t)
    print("tar uname",secret.encode() in t.read_bytes(),passed())
    claim = "APPROVED FOR CLINICAL SURGERY"
    assert base["navident_research"]["unit"]=="mm" and base["image_position_assumption"]["requires_doctor_confirmation"] is True
    for obj,key,val in [("image_position_assumption","requires_doctor_confirmation",False),("roundtrip_check","label",claim),("navident_research","unit","cm")]:
        x = copy.deepcopy(base)
        x[obj][key] = val
        pack(x)
        print(obj,key,passed(),qc(x).status)
    p = root/"preset.json"
    a = json.loads(X.PRESET_PATH.read_bytes())
    a["values"]["xnav.image_position_mm"]["source"] = claim
    p.write_bytes(json.dumps(a).encode())
    export("IMP",p)
    print("source",claim.encode() in j.read_bytes(),passed(),qc(json.loads(j.read_bytes())).status)
    b = dict(json.loads(X.PRESET_PATH.read_bytes()),dossier=secret)
    p.write_bytes(json.dumps(b).encode())
    print("custom preset blocked",blocked(X.N.NavExportError,lambda:X.load_xnav_image_position(p)))
    with patch.object(X,"PRESET_PATH",p):
        print("same file as default",X.load_xnav_image_position()[0])
    def stamp(val): return qc(dict(base,provenance=dict(created_utc=val)))
    assert blocked(X.N.NavExportError,lambda:stamp(secret)) and blocked(X.N.NavExportError,lambda:stamp("2026-02-29T00:00:00Z"))
    print("created_utc",*[stamp(val).status for val in (False,20102010,["2024-02-29T00:00:00Z"])])
    other = "SYNTHETIC-REVIEWER-2"
    old,new = root/"allow.json",root/"new.json"
    original = json.dumps(dict(reviewers=[REVIEWER])).encode()
    old.write_bytes(original)
    new.write_bytes(json.dumps(dict(reviewers=[other])).encode())
    r = propose()
    assert blocked(K.KnowledgeError,lambda:review(r,other,old))
    read = K._allowlist_audit_metadata
    link = root/"rotated.json"
    link.symlink_to(new)
    assert blocked(K.KnowledgeError,lambda:review(r,other,link))
    def rotate(*args):
        result = read(*args)
        link.replace(old)
        return result
    with patch.object(K,"_allowlist_audit_metadata",rotate): review(r,other,old)
    row = kb.records()[-1]["review"]
    print("review",row["reviewer"],"via symlink",old.is_symlink(),"old hash",row["reviewers_allowlist_sha256"]==hashlib.sha256(original).hexdigest(),"events",kb.verify()[0])
    note("check\u2028")
    print("append returned","verify blocked",blocked(K.KnowledgeError,kb.verify),"new reader blocked",blocked(K.KnowledgeError,K.KnowledgeBase(kb.path).records))
    for count in (8,16):
        kb = K.KnowledgeBase(root/str(count))
        sizes = []
        deep = copy.deepcopy
        def track(x):
            if type(x) is list: sizes.append(len(x))
            return deep(x)
        with patch.object(K.copy,"deepcopy",track):
            for _ in range(count): propose()
        print("proposals",count,"event copies",sum(sizes))
    raw = _make_five_label_array()
    vol = S.Volume(np.zeros(raw.shape,np.float32),np.eye(4),(1.,)*3,"SYN")
    path = root/"test.nii"
    _write_label_nifti_gz(raw,vol.affine,root/"test.gz")
    blob = bytearray(gzip.decompress((root/"test.gz").read_bytes()))
    print("reference canal voxels",int(np.count_nonzero(raw==5)))
    for off in (352,348):
        struct.pack_into("<f",blob,108,off)
        path.write_bytes(blob)
        conf = S.SegRunnerConfig("cpu","nnunet_cli",root/("c"+str(off)),"SYN")
        res = S.run_segmentation(vol,conf,runner_fn=lambda *_:S._read_nifti1_labelmap(path))
        canal = res.labels["mandibular_canal"].data
        print("offset",off,"ids",sorted(res.label_ids),"canal ijk changed",int(np.count_nonzero(canal!=(raw==5))),"cached",S.run_segmentation(vol,conf).from_cache)
    struct.pack_into("<f",blob,108,float("nan"))
    path.write_bytes(blob)
    assert blocked(S.SegmentationError,lambda:S._read_nifti1_labelmap(path))
    hazard = S.SegmentationResult({"mandibular_canal":res.labels["mandibular_canal"]},{5:"mandibular_canal"},"SYN","cpu","0"*64,False,.1,{"review_status":S.REVIEW_STATUS_DRAFT_AI})
    assert blocked(S.SegmentationError,lambda:S.apply_island_filter(hazard,min_volume_mm3=True))
    from ivn import reg_init_triplet as R, ios_crop as I
    from ivn.knowledge.corrections import changed_fields
    from ivn.knowledge.evaluation import planning_time
    samples = [dict(proposal={"x":1},review=dict(planning_minutes=1e308,baseline_minutes=1e308))]*2
    assert planning_time(samples)["median_engine_min"]==1e308 and blocked(ValueError,lambda:changed_fields({"axis_angle_deg":True}))
    assert blocked(I.IOSCloseError,lambda:I.rim_up(v,[[0,1,99]],[0,0,1]))
    assert I.depth_sweep(I.CropPreset("ivn_default",True,"ESTIMATED",10.,4.,None,"t.json",10.,10.,.1))==[10.]
    for a in (1.,1e80):
        for h in (.025,.149,.151,.8):
            pts = np.array([[0,0,0],[1,0,0],[.5,h,0]])*a
            assert len(R._valid_combos(pts,.1*a,2*a)) == len(R._triplet_descriptors(pts,.1*a,2*a)[0]) == int(h>.15)
    assert blocked(M.MeshError,lambda:M.check_mesh(v*1e160,f))
    assert blocked(D.SdfBackendError,lambda:D.refine_long_triangles(v,[[0,True,2]],20))
    assert blocked(D.SdfBackendError,lambda:D.ipd_full_distance(v,f,[0,False,0],.5,(1,1,1),1))
    assert blocked(D.SdfBackendError,lambda:D.ipd_full_distance(v,f,[0,0,0],.5,(1,1,1),1e40))
    dist = D.ipd_full_distance(v,f,[1,4,5],.5,(1,1,1),3).item() if D.available() else None
    assert dist is None or abs(dist-1)<1e-5
    for dx in (0,1000):
        good = mesh((v[f].reshape(-1,3)+dx),np.arange(36).reshape(-1,3))
        assert good.status=="PASS" and abs(good.volume_mm3-1000)<1e-9
        for off in ([10,10,0],[10,10,10]):
            z = mesh(np.vstack((v,v+off))+dx,np.vstack((f,f+8)),check_self_intersections=False)
            assert z.status=="FAIL" and z.n_non_manifold_vertices>0
        for p0 in ([0,0,0],[0,2,2],[0,0,1]):
            tri = np.array([p0,[3,1,1],[1,3,1],[1,1,3]])
            ft = np.array([[0,2,1],[0,1,3],[0,3,2],[1,2,3]])
            assert mesh(np.vstack((v,tri))+dx,np.vstack((f,ft+8))).status=="FAIL"
    print("controls OK, VTK distance",dist)
PY
)
guard python "$V/python" -c "$p"
guard slicer "$S" -c "$p"
```

```text
3.14.6 /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2171/ivn/__init__.py
baseline 2 PASS PASS True
stored Nguyen^Van^A 3 PASS True True
stored 0010|0010 4 PASS True True
stored nguyen gia a 5 PASS True True
tar uname True True
image_position_assumption requires_doctor_confirmation True FAIL
roundtrip_check label True FAIL
navident_research unit True PASS
source True True PASS
custom preset blocked True
same file as default (0.0, 0.0, 0.0)
created_utc PASS PASS PASS
review SYNTHETIC-REVIEWER-2 via symlink True old hash True events 7
append returned verify blocked True new reader blocked True
proposals 8 event copies 49
proposals 16 event copies 225
reference canal voxels 24
offset 352 ids [1, 2, 3, 4, 5] canal ijk changed 0 cached True
offset 348 ids [1, 2, 3, 4, 5] canal ijk changed 48 cached True
controls OK, VTK distance None
3.9.10 /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2171/ivn/__init__.py
baseline 2 PASS PASS True
stored Nguyen^Van^A 3 PASS True True
stored 0010|0010 4 PASS True True
stored nguyen gia a 5 PASS True True
tar uname True True
image_position_assumption requires_doctor_confirmation True FAIL
roundtrip_check label True FAIL
navident_research unit True PASS
source True True PASS
custom preset blocked True
same file as default (0.0, 0.0, 0.0)
created_utc PASS PASS PASS
review SYNTHETIC-REVIEWER-2 via symlink True old hash True events 7
append returned verify blocked True new reader blocked True
proposals 8 event copies 49
proposals 16 event copies 225
reference canal voxels 24
offset 352 ids [1, 2, 3, 4, 5] canal ijk changed 0 cached True
offset 348 ids [1, 2, 3, 4, 5] canal ijk changed 48 cached True
controls OK, VTK distance 1.0
```

</details>
