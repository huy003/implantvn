VERDICT: FAIL
Audited Commit SHA: 66e53862
P0: 0 | P1: 9 | P2: 1 | P3: 0

**Hold merge.** Both runtimes passed all 47 branch cases. The projected merge failed three, including both local demo diagnostics. Independent probes also produced false PASS results on both trees.

## Reproduction setup

Q = `ivn/papilla_platform_qc.py`, S = `slicer/ImplantVN/ImplantVNLib/logic/papilla_platform_step.py`, T = `tests/test_v2_144_papilla_and_crestal_platform_qc.py`. Use T's namespace and helpers (lines 47, 182, 204). Each probe starts fresh. Dimensions are in CBCT_LPS mm.

```python
from dataclasses import replace
from unittest.mock import patch
diag = papilla_platform_diagnostics
A = PlatformFixtureSpec("IMP-1", "bone_level", (0,0,-1), (0,0,1), 2., 1.5)
def tooth(p, z=0.):
    return AdjacentToothRefSpec("T-45", (0,5,z), (0,5,-1), p)
def run(fs=(A,), teeth=(), xmin=-6., bottom=-12., wall=2.):
    v, f = _closed_box_mesh(xmin, 6., -15., 15., bottom, 0.)
    return evaluate_papilla_platform_qc(
        fs, bone_vertices_lps=v, bone_faces=f, buccal_dir_lps=(1,0,0),
        adjacent_teeth=teeth, thresholds=_default_thresholds(min_buccal_collar_wall_mm=wall))
q = run()
```

## Findings

1. **P1 — Valid #134 graphs fail, corrupted graphs pass.** S:238–255,305 and projected `ivn/review.py`:88–93,237–245,261–263. On the projection, `g=ReviewGraph()` followed by `diag(q, review_graph=g)` raises `MALFORMED_CONTAINERS` at S:249. The genuine `log` property returns an owned `_AuditLogList`. Assigning `g._log_entries=[]` makes diagnostics pass, even with a missing `_graph_nonce`, extra field, or `str` subclass keys in `vars(g)` or `g.a`. Validate the eight exact fields, key types, canonical descriptors, exact log type and owner identity before reading counts. T:1110 and both T:1343 calls fail here.
2. **P1 — Read-only inspection executes attacker-controlled code.** S:244–245,250–254,903. Add `g.add(Artifact("abc","volume"))` to a fresh graph. In `with patch.object(ReviewGraph,"log",property(lambda x: x.a.clear() or []),create=True):` call `diag(q,review_graph=g)`. The artifact disappears, yet output says PASS and `review_graph_mutated=False`. Replacing the property with `[]` also passes. A stored `str` subclass key replacing `"a"` with inherited hash and instrumented equality receives an equality callback even before rejection. Inspect raw storage without invoking descriptors or comparing untrusted keys.
3. **P1 — F06 labels survive strict JSON.** Q:160–170, S:110–120,304,887–902,923–929, projected `ivn/phi_f06_guard.py`:585–593,628–632,1092–1106. `diag(q, case_tag="sitehu_850")` echoes the quantitative label with `phi_free=True`. Bare `sitehu` and `sitehu=850` also pass on both trees. The shared guard misses this lowercase prefix. Fix centrally. HEAD also echoes `x.a.m_850`, `R46Xam850` and `0x0010|0x0020`. The projection rejects these three without echo at site, tooth, case and tag entry points, including forged case IDs with QC validation disabled. No supplied fixture failed construction on the projection.
4. **P1 — Incomplete rim passes 360° QC.** Q:1694–1701,1736–1755,1776–1780,2165,2203. `run(xmin=-1.)` leaves the 120° arc where `2*cos(theta) < -1` outside the box. Uncovered intervals are skipped. The reported sink is [1,1], buccal wall 4, overlap true and PASS. Require full angular coverage or return UNKNOWN. T:635–641 only loses a whole fixture.
5. **P1 — Rigid motion changes the verdict at a coplanar wall.** Q:1865–1882,1959–1965,1996–2017. `run(bottom=-1.)` gives wall 4 and PASS. For `R,t=_se3_transform(0,1000.)`, repeat with `v @ R.T + t`, center `R @ [0,0,-1] + t`, axis `R[:,2]` and buccal `R[:,0]`. Wall becomes −2 and FAIL. Seed 3 at 5000 gives 0 and FAIL. Seeds 0–15 flipped 12/16 and 5/16 respectively on both runtimes. The exact half-open comparison at the lower face is sensitive to roundoff. Use a consistent coplanar limit or mark the boundary indeterminate.
6. **P1 — Missing wall becomes a usable zero.** Q:1016–1017,1919–1920,1963–1965. `run(bottom=-0.5, wall=0.)` places the platform 0.5 below the entire solid. No interval exists at platform height, yet QC and diagnostics give wall 0 and PASS. Preserve missing evidence as null and block PASS independently of the supplied minimum.
7. **P1 — Inter-implant papilla height is never evaluated.** Q:580–588,2025–2034,2259–2286,2313–2327,2395–2406. `run((A,replace(A,site_id="IMP-2",platform_center_lps=(0,8,-1))))` returns gap 4, null maximum papilla height and PASS. The pair model accepts no contact point. A pair contact 6 above this flat crest cannot be tested against the supplied maximum 5. Distinguish spacing-only results from completed papilla QC and require pair evidence for the latter.
8. **P1 — Absent, unsupported and inverted tooth contacts pass.** Q:478–485,892–901,2324–2327,2348–2363,2402–2406 and S:794–830. Run `run(teeth=[tooth(p)])` with `p=None`, `(0,16,4)` or `(0,4,-6)`. All pass, with heights null, 4 and −6 respectively. The first skips evaluation, the second substitutes CEJ beyond the mesh at y=15, and the third sets `papilla_height_passed=True` for an inverted contact. Require evidence for a requested assessment and reject invalid ordering before applying the maximum.
9. **P1 — A coordinated edit turns measured FAIL into verified PASS.** Q:619–644,1260–1281 and S:800–824,843–885. Both validators trust a CEJ lower bound without binding the measured mesh height. The following passes even with the original validator enabled. Recompute from trusted inputs or verify an independently protected evaluation record before accepting the verdict.

   ```python
   r = run(teeth=[tooth((0,4,6), 2.)])  # crest 0, measured 6, maximum 5, FAIL
   m = replace(r.implant_to_tooth_measurements[0],
               contact_to_bone_crest_mm=4., papilla_height_passed=True)
   forged = replace(r, implant_to_tooth_measurements=(m,),
                    max_contact_to_bone_crest_papilla_mm=4.,
                    failure_reasons=(), passed=True, status="PASS")
   forged.validate()
   assert diag(forged)["status"] == "PASS"
   with patch.object(PapillaPlatformQC, "validate", lambda self: None):
       assert diag(forged)["status"] == "PASS"
   ```

10. **P2 — Impossible topology counts pass.** Q:1094–1099,1129–1139 and S:504–505,906–910. `diag(replace(q,n_bone_vertices=3,n_bone_faces=1))` reports valid closed topology and PASS. Enforce the evaluator's minimum four used vertices and four faces (Q:1381–1384) when topology is asserted valid.

## Verification record

- `HEAD == team/V2-144 == 66e538629182364ac5e285294b6b357b3e224484`. Four additions from `db46219b`, zero contract edits. `git diff --check` clean for worktree, branch and projection. `git merge-tree --write-tree main HEAD` exited 0 against `9d91bb54bcc015b7169211b017c0452437824fa8`, producing `234d82af9421c272ceab4100c3103c2c607d7722`. Loaded projected `ivn` and `ImplantVNLib` Python sources from Git blobs in memory. No checkout or merge.
- Both runtimes resolved `ivn.__file__` inside `AUDIT-V2144`. All three changed Python files parsed at grammar 3.9. Both ran `scripts/check_portability.py ivn slicer scripts` (0), `scripts/check_windows_readiness.py ivn slicer scripts` (276 files, 0 findings) and `scripts/check_wp_gate.py --wp V2-144 --base main` (OK) on HEAD.

| Targeted T execution | HEAD | Projected |
|---|---:|---:|
| Shared venv 3.14.6, pytest `-q -n 1 --tb=short -p no:cacheprovider` on HEAD, in-process pytest on projection | 47 passed | 44 passed, 3 failed |
| Headless PythonSlicer 3.9.10, all test functions and parameter rows via in-memory raises, numeric comparison and patch adapter (pytest absent, no installs) | 47 passed | 44 passed, 3 failed |

Zero skips. Both demos ran with `LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8`, `PYTHONUTF8=1` and both `IMPLANTVN_DEMO_BUNDLE_DIR` and `IVN_EXTERNAL_SAMPLES_DIR` pointing to `/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`. Lower and upper respectively gave sink [1.664,2.371] and [1.626,2.375], wall 2.423 and 0.588. Both shallow pulls failed as expected. Maximum 1000 mm drift was below 5.2e−14 mm. Projected failures occurred only at graph attachment.

Controls on both runtimes included skew axes (0.1,0.2,1) and (−0.12,0.07,1), oblique tissue collars, 16 poses each at 1000 and 5000 mm (drift below 8e−13 mm away from the coplanar failure), open, non-manifold, inverted and self-intersecting mesh rejection, outward soup welding and inverted soup rejection. Absent required inputs, NaN, infinity and extreme coordinates were rejected. No separate mucosa input exists (Q:2025–2034). All eight thresholds are caller-supplied (Q:508–521). Isolated aggregate and flag tampering was rejected even with QC validation disabled in diagnostics. Normal JSON passed `allow_nan=False` with `ESTIMATED`, `draft_ai`, doctor confirmation and PHI-free flags true.

Projected graph controls rejected legacy `{a,log}`, foreign logs, subclasses, deleted `ReviewGraph.log` and overridden `_AuditLogList._owner` (getter uncalled). The exact-list check also rejects genuine logs, so these results do not establish ownership validation. Deleting the descriptor and supplying legacy storage together passed.

**Tier** — Synthetic analytical probes and local headless smoke using extruded demo IOS surfaces (T:1130–1230,1254–1264). No GUI, Windows workstation, segmented CBCT bone or clinical validation.
