VERDICT: FAIL
Audited Commit SHA: 9a5921e0
P0: 0 | P1: 7 | P2: 1 | P3: 0

**Hold merge.** Both runtimes reproduced false passes, including a non-unique plane reported as level. The projected merge also accepts invalid review graphs and echoes a quantitative F06 identifier.

## Reproduction conventions

Core refers to `ivn/occlusal_plane_symmetry_qc.py`. Step refers to `slicer/ImplantVN/ImplantVNLib/logic/occlusal_plane_symmetry_step.py`. Use the helpers in `tests/test_v2_150_occlusal_plane_cant_and_arch_symmetry_qc.py:44–229` with the following setup in the test module namespace.

```python
from dataclasses import replace
L, M = _build_symmetric_arch(spee_depth_mm=0)
F = _default_lps_cranial_frame()
D = occlusal_plane_symmetry_diagnostics
def run(points=L, mid=M, seed=None, case="OPS", **limits):
    frame = F
    if seed is not None:
        points, frame, mid = _transform_inputs_se3(points, F, mid, *_random_se3(seed, 1000))
    q = evaluate_occlusal_plane_symmetry_qc(points, cranial_frame=frame, dental_midline=mid,
                                           thresholds=_standard_thresholds(**limits), case_id=case)
    q.validate()
    assert D([q])["status"] == q.status
    return q

def profile(rows):
    pts = [(sign*w, y, z) for w, y, z in rows for sign in (-1, 1)]
    return [replace(lm, cusp_point_lps=p) for lm, p in zip(L, pts)]
```

## Findings

1. **P1 · Invalid #134 review graphs are reported as attached.** Step 798–800, 874–875 uses only `isinstance`. On the projection, set `g = ReviewGraph()`, then `g._log_entries = []`. `D([run()], review_graph=g)` returns PASS, attached true, mutated false. Each of these also passed independently with a fresh graph.
   - Replace `vars(g)` contents with legacy `{"a": {}, "log": []}`, use `g._log_entries = ReviewGraph().log`, or pass a subclass.
   - Delete `ReviewGraph.log`, replace it with `property(lambda s: [])`, or set `type(g.log)._owner = property(lambda s: g)` in isolated patches.
   - With `class EvilStr(str): pass`, run `d[EvilStr(k)] = d.pop(k)` on `(vars(g), "a")` or `(g.a, "cbct_input")` after adding the artifact from test line 1001. A non-graph with a `__class__` property returning `ReviewGraph` also passed and executed its getter.
   - Require exact types, eight raw fields, plain string keys, original descriptors and an exact owned audit list before reporting attachment. A genuine graph remained unchanged.

2. **P1 · Lowercase F06 bypass survives main.** Core 141–151, 549 and Step 114–124, 718–719, 796, 756–757 delegate to the shared guard. For `s = "sitehu_850"`, use `q = run([replace(L[0], landmark_id=s)] + L[1:], case=s)`. `json.dumps(D([q], case_tag=s)).count(s)` is **3** with `phi_free=True`. Bare `sitehu` behaves identically. `SITEhu_850` is rejected. Fix the shared case-sensitive suffix handling (main `ivn/phi_f06_guard.py:588–593,1092–1106`). HEAD also accepts `x.a.m_850`, `R46Xam850`, `0x0010|0x0020`. The projected guard rejects all three without echo at landmark, case and tag entry points. No supplied fixture failed construction.

3. **P1 · Undefined plane orientation yields 0° PASS.** Core 898–924 and Step 330–352 check rank but omit the gap between the two smallest singular values and the angle projection lengths.
   - `P = profile([(2,-1,0),(2,0,1),(2,0,-1),(2,1,0)])` gives centered scatter `diag(32,4,4)`. The minimum is repeated. `run(P, min_spee=-3)` reports cant and pitch 0°, PASS. Adding `seed=0` gives pitch 67.62° / 67.34° (venv / Slicer), FAIL.
   - `run(profile([(0,-1,0),(0,0,1),(0,1,0)]), max_cant=90, min_spee=-3)` computes pitch from `atan2(0,0)`, PASS. With `seed=0`, pitch becomes 80.69°, FAIL. Reject indeterminate fits and undefined projections before scoring.

4. **P1 · Missing or coincident cusps satisfy bilateral Spee QC.** Core 784–805, 1024–1037 and Step 217–235, 425–437 skip undefined depths. `run(L[:4], min_spee=1)` passes with both depths null. `run(profile([(4,-20,0),(4,-20,0),(22,0,0)]))` counts coincident cusps under different FDIs and passes with both depths 0. Require distinct supporting points and a usable interior point on each side, otherwise block PASS.

5. **P1 · Rigid motion flips the Spee verdict.** Core 789–796, 823–826 and Step 220–227, 249–251 resolve ties using exact floating-point ordering. Compare `run(profile(rows))` with `run(profile(rows), seed=k)`.
   - `rows=[(5,-10,0),(10,-5,1),(15,0,-1),(20,5,1),(25,10,0)]`, `k=0`. Tied opposite extrema change from +1 mm PASS to −1 mm FAIL on both sides.
   - `rows=[(5,-10,0),(10,-10,1),(15,0,0),(20,5,0),(25,10,0)]`, `k=4`. Tied anterior endpoints change from −1 mm FAIL to +0.998752 mm PASS. Resolve numerical ties consistently or reject ambiguous evidence.

6. **P1 · A molar labeled midline disappears from symmetry QC.** Core 377–388, 938–944, 958–963 and Step 579–601, 360–366, 379–383. Set `a = replace(L[-1], cusp_point_lps=(8,20,0))` (FDI 26). `run(L[:-1]+[a])` gives five pairs, RMS `20/sqrt(5)` mm, FAIL. Changing only `a` to `replace(a, side="midline")` gives four pairs, RMS 0, PASS. Validate tooth side against FDI before grouping and keep genuine midline references separate.

7. **P1 · Reversed directed midline passes at 0°.** Core 566–570, 855–863 and Step 293–303 take the absolute superior component without checking arch direction. `run(mid=replace(M, gingival_zenith_mid_lps=(0,-20,-10)))` reverses the maxillary contact-to-zenith vector and still passes. The mandibular fixture with zenith z changed from −10 to +10 also passes. Reject arch-inconsistent direction before computing unsigned cant.

8. **P2 · Undocumented hardcoded Spee input bounds.** Core 87–88, 439–442 and Step 91–92, 541–544 enforce ±20 mm. `_standard_thresholds(max_spee=20)` succeeds and `max_spee=21` raises `OUT_OF_RANGE`. All eight comparison thresholds require caller input. This extra range restriction has no cited basis. Document its technical justification or remove it.

## Verification

- `HEAD == team/V2-150 == 9a5921e02dd858c4a55479c053b3eea6c2ccfad6`. Base `8d2f6fbb`, four additions, zero contract edits. Working and branch `git diff --check` clean. `git merge-tree --write-tree main HEAD` against `9d91bb54` returned `681a053a4b1c9d493f1a9e3b3921f392895f784c` without conflict. Projected imports loaded changed Python modules in memory from that tree. No checkout or merge. Verified main `ivn/review.py:88–93,237–245,261–263` has eight fields, a log property and owned `_AuditLogList`.
- Both runtimes passed Python 3.9 AST parsing on all three files, `scripts/check_portability.py ivn slicer scripts` (0), `scripts/check_windows_readiness.py ivn slicer scripts` (276 files, 0), and `scripts/check_wp_gate.py --wp V2-150 --base main` (OK). Both resolved `ivn` to `AUDIT-V2150/ivn/__init__.py`. Set `PYTHONPATH` to the worktree and its `slicer/ImplantVN` directory.

| Targeted pytest | HEAD | Projected merge |
|---|---:|---:|
| Shared .venv 3.14.6 (HEAD `-n 1`) | 30 passed | 30 passed |
| Headless PythonSlicer 3.9.10 (cached pytest 8.3.5 via zipimport, no installation) | 30 passed | 30 passed |

- Zero skips. Independent controls matched ±5° cant, ±12° pitch and mirror RMS. Collinear and fully coincident arches returned FAIL with null angles. Antiparallel frame axes were rejected. A nondegenerate asymmetric arch retained its verdict across eight seeds each at 1000, 3000 and 5000 mm, maximum scalar or rotated-normal component drift below 1.16e−12.
- Both validators rejected 11 forged results, including false PASS, altered counts, metrics, pairs, dropped landmarks, NaN and governance flags. Step checks ran with `validate` disabled. Mixed PASS/FAIL aggregation blocked correctly. Confirmed `ESTIMATED`, `draft_ai`, doctor confirmation and `phi_free` true, strict `allow_nan=False` JSON.
- **Synthetic and local headless smoke only.** Both runtimes ran `get_real_bundle` on `real_lower` and `real_upper` with UTF-8 locale, `PYTHONUTF8=1` and both requested bundle variables set to the local demo directory. Each smoke passed with eight mesh-derived points and four pairs. Both QC verdicts were FAIL under test limits. Additional projected 5000 mm transforms preserved both verdicts with scalar drift below 4.18e−12. Test lines 1046–1096 use envelope samples and a constructed midline. No clinical validation or GUI acceptance.
