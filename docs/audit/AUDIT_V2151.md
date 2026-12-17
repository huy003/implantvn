VERDICT: FAIL
Audited Commit SHA: 4b4e670f
P0: 0 | P1: 6 | P2: 2 | P3: 1

# AUDIT-V2151 · Guided Placement Deviation & Clocking QC

**Hold merge.** Both runtimes reproduce four integration failures and false passes in clocking QC. The successful branch suite misses these cases.

## Scope and execution

`HEAD == team/V2-151 == 4b4e670f701868b16209c1bcd57b6ea2d8a067cf`. Merge base `958de3c2`, final audited main `1a0cc9da`. Four additions, zero changes in `tests/contracts/`. Working and branch `git diff --check` clean. `git merge-tree --write-tree main HEAD` exited 0 with tree `2e9cfea98de0027bea9e79ce164f032158deff8c`. Tested an isolated archive of that tree without checkout or merge. Verified `ivn` and `ImplantVNLib` import paths under the respective roots.

| Targeted pytest, zero skips | Branch | Projected merge |
|---|---:|---:|
| .venv 3.14.6, pytest 9.2.0, `-n 1` | 34 passed in 10.52 s | 30 passed, 4 failed in 11.65 s |
| PythonSlicer 3.9.10 headless, cached pytest 8.4.2, serial | 34 passed in 24.74 s | 30 passed, 4 failed in 27.20 s |

The first projection on `48b8e7b3` produced the same four failures. The advance to `1a0cc9da` added only V2-136 files. Both runtimes passed Python 3.9 AST parsing on 3/3 changed Python files and `check_wp_gate.py --wp V2-151 --base main` on the branch. `check_portability.py ivn slicer scripts` and `check_windows_readiness.py ivn slicer scripts` returned zero violations/findings on each tree, with 276 and 314 files respectively in the Windows scan. No packages installed.

**Verification tier** — Synthetic probes and local macOS headless smoke only. Both `real_lower` and `real_upper` used `get_real_bundle` and `estimated_view_pose` with simulated displacement. Both runtimes passed the branch smoke and verified 0.3 mm lateral, 0.2 mm shallow, 2° tilt and 5° hex roll. Both projected smokes reached those values and failed at graph inspection. Used `LANG=LC_ALL=en_US.UTF-8`, `PYTHONUTF8=1`, both requested bundle variables pointing at `/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`. No GUI, Windows workstation or clinical validation.

## Reproduction setup

C = `ivn/placement_deviation_qc.py`, S = `slicer/ImplantVN/ImplantVNLib/logic/placement_deviation_step.py`, T = `tests/test_v2_151_guided_placement_deviation_and_clocking_qc.py`. Run T with `-q --tb=short -p no:cacheprovider -rs`. All findings reproduced on both runtimes. Synthetic limits below isolate clocking.

```python
import numpy as np
from dataclasses import replace
from ivn.placement_deviation_qc import (
    ImplantPlacementPairSpec as P, PlacementDeviationThresholds as Limits,
    evaluate_placement_deviation_qc as evaluate)
from ivn.review import ReviewGraph
from ImplantVNLib.logic.placement_deviation_step import placement_deviation_diagnostics as D

O, Z, X = (0,0,0), (0,0,10), (1,0,0)
p = P("S", O, Z, O, Z, X, X, 6)
t = Limits(30,30,30,30,30,30,180,5,30)
def Q(pair=p, limits=t):
    return evaluate([pair], thresholds=limits)
def shift(x):
    return replace(p, actual_coronal_lps=(x,0,0), actual_apical_lps=(x,0,10))
```

## Merge blockers

**P1-1 · Valid graphs rejected, forged graphs accepted.** S:271–302,324 assumes a stored plain `log`. Projected `ivn/review.py:88–93,236–245,261–266` has eight instance fields, an owner-bound `_AuditLogList` in `_log_entries` and a class property. `g=ReviewGraph()` followed by `D(Q(),review_graph=g)` raises “missing required attributes” at S:284, breaking T:571 and T:700 twice. Replacing `g.__dict__` with `{"a":{}, "log":[]}` succeeds even after replacing `ReviewGraph.log` with `property(lambda self: [])` or deleting it in an isolated process. A fresh graph with plain `_log_entries=[]` is rejected until `vars(g)["log"]=[]` is added. Graph subclasses and EvilStr instance keys were rejected. Check the exact eight fields, original descriptor identity, log type and owner without invoking an untrusted getter.

**P1-2 · Fullwidth fixture aborts before its assertion.** T:492–495 constructs the fullwidth ID outside the expected exception block. Reproduce with `replace(p,site_id="SITE\uff11")`. On the projection C:440,135–139 raises `FORBIDDEN_UNICODE_CATEGORY` via `ivn/phi_f06_guard.py:620–623,1009–1014`. Assert rejection at construction and retain a separate valid normalization collision. Keep the stricter guard.

**P1-3 · Near-antiparallel clocking loses up to 30° and changes verdict under SE(3).** C:381–400 and S:223–238 substitute projection for transport when `1+dot <= 1e-12`. Use `a=Q(replace(p,actual_apical_lps=(h,h,-10)))`. At `h=1e-6`, both `a` and `D(a)` report 0° and PASS. For nonzero positive h the shortest rotation axis is `(-1,1,0)/√2`. With `L=√(100+2h²)`, the cosine between transported X and normalized projected X is `h²/(L(L+10)√(1−(h/L)²))`. Folding the resulting angle gives **29.9999999999997°**, exceeding 5°.

- At `h=1.00005e-5`, 29.99936397° FAIL becomes 0° PASS after applying `Rx(7°)` to points and directions and adding `(1000,0,0)` mm to points only. At `h=1e-5` untransformed, 3.14 reports 29.99490637° FAIL and 3.9 reports 0° PASS.
- At `h=0` the shortest path is ambiguous, yet 180° tilt and 0° roll pass these limits. Use a stable rotation about the normalized cross product where resolvable and withhold a clocking verdict when transport is ambiguous.

**P1-4 · Missing hex indices allow PASS.** C:459–466,672–680,958–974 and S:209–216,509–516,545–552. `Q(replace(p,actual_index_dir_lps=(0,1,0)))` fails at 30°. Set both index directions to `None` while retaining fold 6. Core and diagnostics pass with zero evaluated sites and null roll. Adding a measured zero-roll site also passes with only 1/2 evaluated. Even with all four validators disabled, diagnostics accept the corresponding stripped result. Require evidence for indexed sites or explicitly mark the assessment incomplete. C:894–896 calls roll optional but there is no separate indication that an indexed site is exempt.

**P1-5 · DICOM identifier echoed under `phi_free=True`.** C:135–139,440,897 and S:319–322,561–568,614–620. Set `s="DICOM (0x0010,0x0020)=TEST"` and run `D(evaluate([replace(p,site_id=s)],thresholds=t,case_id=s),case_tag=s)`. The synthetic Patient ID tag and value survive in all three fields on both trees. Branch also echoes `0010|0020=TEST` and `Test^Example`. Projected `ivn/phi_f06_guard.py:205–221,948–962` closes the latter two gaps but misses hex-prefixed components. Fix this in the shared guard and test all three entry points.

**P1-6 · Time values silently become numerical limits.** C:158–165,189–196,537. For the 30° failing pair in P1-4, supply `replace(t,max_clocking_roll_deg=np.array(30,dtype="datetime64[ns]"))`. Both layers accept 30.0° and PASS. The zero-dimensional array's `.item()` yields an integer. `timedelta64[ns]`, coordinates and folds exhibit the same coercion. Restrict dtype kinds before unboxing.

## Additional findings

**P2-1 · Core validates a forged boundary PASS.** C:629–632,775–782,820–823,861–874. S:446–454,531,558–559 independently rejects this, including with validators disabled.

```python
b = Q(shift(1.0000000015), replace(t,max_coronal_3d_mm=1))  # FAIL
vars(b.site_results[0])["coronal_3d_mm"] = 1.0000000008
vars(b).update(status="PASS", passed=True, failure_reasons=())
b.validate()  # succeeds even though the unchanged maximum exceeds the limit plus tolerance
```

Classify from recomputed values as S does. The per-field tolerance currently permits stored values on opposite sides of the cutoff.

**P2-2 · Iterable errors bypass zero-echo handling.** C:203–225,244,441–444. Pass `replace(p,actual_coronal_lps=Broken())` with `class Broken: __iter__ = lambda self: (_ for _ in ()).throw(ValueError("PatientID:TEST"))`. Raw `ValueError` propagates with the synthetic marker. Restrict containers or sanitize traversal exceptions. Numeric `UserList(O)` and `deque(O)` also pass despite C:16–18. T:454–463 tests only versions containing booleans.

**P3-1 · Rounding at the outer tolerance boundary.** C:127–128,658 and S:84–85,531. With the 1 mm cap above, `shift(1.000000001)` passes at the origin. Add 5000 mm to all four x coordinates and the measured 1.0000000010004442 fails. The next float above 1.000000001 fails at origin but passes translated by 1000 mm. Exactly 1 and its next float pass at all tested offsets. Document this representation limit separately from the large rotation error in P1-3.

## Independent controls

- For `P("A",O,Z,(3,4,-2),(9,4,6),X,(0,1,0),6)`, expected coronal (3D, lateral) `(√29, 5)`, signed depth +2, apical (3D, lateral) `(√113, √97)` mm, tilt `degrees(acos(4/5))`, roll 30°. Maximum absolute error 7.11e−15. Across 16 seeded QR rotations per translation magnitude (1000, 2500, 5000 mm, seed 151, `frames.assert_rigid`), worst errors were 5.87e−13 mm and 2.28e−12°. All six orders of three sites matched exactly.
- 108 constructed rotations over folds 1, 2, 3, 4, 6, 8 and tilts 0°, 60°, 120°, 160°, 175°, 179° matched independent periodic remainders within 1.09e−12°. Scales 1e−320, 1e200 and 1e305 preserved orthogonal indices. Zero/short axes, parallel or single indices, NaN, infinity and oversized coordinates were rejected.
- All nine limits are required. No hardcoded clinical thresholds found. Both layers rejected 19 individual mutations, including independent S checks with all four `validate` methods disabled. PASS and FAIL payloads round-tripped with `allow_nan=False`, `ESTIMATED`, `draft_ai`, doctor confirmation required and `phi_free=True`. All 21 supplied zero-echo tests passed. P1-5 limits what the flag establishes.
