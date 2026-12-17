VERDICT: FAIL
Audited Commit SHA: 5f1cf4b2
P0: 0 | P1: 6 | P2: 1 | P3: 2

# AUDIT-V2162 · Hold merge

Both runtimes reproduced false PASS results for missing anatomy, a PSAA tube intersection and a rotated floor check. The projected suite also fails on current `main`. All repros use synthetic inputs.

## Reproduction key

- C = `ivn/lateral_sinus_window_qc.py`
- S = `slicer/ImplantVN/ImplantVNLib/logic/lateral_sinus_window_step.py`
- T = `tests/test_v2_162_lateral_sinus_window_and_psaa_qc.py`

Run from the repository root with `tests` and `slicer/ImplantVN` on the Python path. The helpers at T45–115 supply all test thresholds and the 10 × 8 mm window with 2 mm corners.

```python
import test_v2_162_lateral_sinus_window_and_psaa_qc as t
from dataclasses import replace
W, H = t._baseline_window, t._baseline_thresholds
V, R = t.PsaaVesselCanalSpec, t.ReviewGraph
E, D = t.evaluate_lateral_sinus_window_qc, t.lateral_sinus_window_diagnostics
def run(v, h=None):
    return E(W(), thresholds=h or H(), psaa_vessels=[v], obstacles=[t._safe_root()])
q = run(t._safe_psaa())
```

## Merge blockers

1. **P1 · Missing anatomy yields PASS.** C1106–1112, 984–994, 1069–1089 and S487–490, 515–518, 648–650, 783–803. `b = E(W(), thresholds=H())` gives `b.passed == True`, null arterial diameter and clearance, and `D(b)["overall_status"] == "PASS"` with no blocking reasons. Supplying only the safe root or only the safe vessel also passes. T770–775 explicitly expects an unassessed window to pass. Distinguish missing assessments from confirmed absence and block unknowns in both paths.

2. **P1 · The rounded corner solver misses a PSAA tube intersection.** C78, 333–351, 361–369, 387–392, 1005–1014 and S73, 263–280, 290–298, 315–318, 585–595. These extreme coordinates are inside the accepted domain. Both recomputations return **+0.228427125 mm, PASS**. Inserting a collinear point at `p(-20)` into the same segment returns **−0.121707377 mm, FAIL**. Reversing the unsplit segment preserves the erroneous PASS.

   ```python
   def p(x): return (x, x-5, x+6)
   for xs in [(-100000000, 5), (-100000000, -20, 5)]:
       b = run(V("X", tuple(map(p, xs)), 1.2), H(min_psaa_clearance_mm=0.1))
       print(b.min_psaa_clearance_mm, b.status, D(b)["status"])
   ```

   Near the upper right arc, squared distance is `2*(x-3-sqrt(2))**2 + (5-x)**2` outside the footprint. Its minimum gives clearance `(2-sqrt(2))*sqrt(2/3)-0.6`. Cancellation in the arc discriminant misplaces the crossing and the midpoint shortcut skips the minimum. Endpoint reconstruction also loses precision. For `run(V("X", ((-1e9,0,7),(-7.5+2**-25,0,7)),1))`, exact clearance is `67108863/33554432` mm, below the 2 mm limit even with tolerance. Both paths return 2 and PASS. Use stable local coordinates, preserve endpoints and reject unresolved precision.

3. **P1 · A rigid rotation flips the floor verdict.** C229–247, 982, 1059–1067 and S191–207, 573, 627–631. The accepted near-parallel directions amplify projection error. The exact superior axis is +Z in both poses. At translations `d = 0, 1000, 5000` mm, the same floor height of 1.999999996 mm is below the tolerated minimum 1.999999998. A 3–4–5 rotation around Z produces 2.0000000021556916 and PASS in both paths. Re-orthogonalize the frame or reject ill-conditioned inputs.

   ```python
   d = 5000
   for i, j in [(0,-5), (3,-4)]:
       w = W(center_lps=(d,0,7), buccal_normal_lps=(i,j,0),
             superior_dir_lps=(i,j,5.05e-6),
             sinus_floor_plane_point_lps=(d+8*i,8*j,1.000000004))
       b = E(w, thresholds=H(), psaa_vessels=[V("P", ((d,0,18),)*2, 1)],
             obstacles=[replace(t._safe_root(), points_lps=((d,0,25),)*2)])
       print(b.inferior_border_height_above_floor_mm, b.status, D(b)["status"])
   ```

4. **P1 · Diagnostics accept invalid review graphs.** S728–729, 811–812 rely on `isinstance` and constant flags. Projected `ivn/review.py` 88–93, 236–245, 261–266 defines eight fields, an owner-bound `_AuditLogList` and a `log` property. Start each probe with a fresh `g = R()`, then call `D(q, review_graph=g)`. Each returns PASS, attached true and mutated false.

   - Set `g.__dict__ = {"a": {}, "log": []}` or `g._log_entries = []`.
   - Replace a key with `g.__dict__[type("EvilStr",(str,),{})("a")] = g.__dict__.pop("a")`.
   - Use `g = type("Sub",(R,),{})()` or `g = object.__new__(R)`.
   - In separate processes run `del R.log` or `R.log = property(lambda self: [])` after import.
   - Even a foreign object with a `__class__` property returning `R` passes. The property ran and set a test marker during validation. Check exact type, raw field keys, owner, log type and original descriptor before reporting attachment.

5. **P1 · Projected test failure under the stricter identifier guard.** T697 constructs `V("PSAA-\uff11", ((-8,0,18),(8,0,18)), 1)` before the exception context at T698. C565 and 98–108 raise `vessel_id: FORBIDDEN_UNICODE_CATEGORY`. T714 independently fails with `W(window_id="LSW-\uff11")` before T715. Projected `ivn/phi_f06_guard.py` 620–623, 1007–1014 rejects raw non-ASCII decimal digits. Assert construction rejection separately and use accepted equivalents for duplicate tests. Preserve the guard.

6. **P1 · HEAD echoes DICOM identifiers under a PHI-free label.** C98–108, 776–809 and S93–104, 726, 787–820. For each synthetic `s` in `("CANARY^TEST", "(0010,0010)", "0010|0020")`, `D(q, case_tag=s)` returns the original value with `phi_free=True`. `E(W(window_id=s), thresholds=H()).to_dict()` also echoes it. This inherited guard gap **is closed in the projection**. Keep the current main guard and cover these canaries.

## Other findings

- **P2 · Incorrect obstruction label.** C1080–1083, S641–644, T318–332. Replace the safe root with `t.AntralSeptumObstacleSpec("F","infraorbital_foramen",((0,0,12),(2,0,12)),0.5)`. Root clearance is null, foramen clearance is 0.5 mm and the sole reason is `ADJACENT_ROOT_CLEARANCE_VIOLATION`. The gate blocks correctly. Identify the actual structure in diagnostics.
- **P3 · Numeric conversion escapes the domain error handler.** C116–121, 526. `W(lateral_wall_thickness_mm=10**400)` raises bare `OverflowError` at C119. It fails closed but bypasses callers catching `LateralSinusWindowError`.
- **P3 · Branch whitespace failure.** T908 adds a blank line at EOF. `git diff --check main...HEAD` and `git diff --check main 70e52a26` exit 2. Plain `git diff --check` on the working tree is clean.

## Verification

- HEAD and `team/V2-162` both resolve to `5f1cf4b26a8e936860df285c58798a891d23ea26`. Four additions, zero contract edits. `git merge-tree --write-tree main HEAD` against `1a0cc9da7fc281f31423a78045c183f66d69f6a7` exited 0 with tree `70e52a26c597d9deb0b35b276ad6e25153fc94c7`. Projected runs loaded `ivn` and `ImplantVNLib` from those Git blobs in memory. No checkout or merge.
- Both runtimes imported HEAD from `AUDIT-V2162/ivn/__init__.py`. All three files parsed with Python 3.9 grammar. `check_portability.py ivn slicer scripts` returned zero violations, `check_windows_readiness.py ivn slicer scripts` returned 276 files and zero findings, and `check_wp_gate.py --wp V2-162 --base main` passed. Slicer WP gate rerun with native CommandLineTools Git verified branch file discovery.

| Targeted pytest suite T | HEAD | Projected | Local bundle smoke on both trees |
|---|---|---|---|
| Shared .venv 3.14.6, HEAD `-n 1` | 27 passed | 26 passed, 1 failed at T697 | Both passed |
| Headless PythonSlicer 3.9.10, existing pytest 8.3.5 | 27 passed | 26 passed, 1 failed at T697 | Both passed |

Zero skips. Projected runs used one process. No packages installed. Both sample directory variables pointed at `/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles` with `LANG=LC_ALL=en_US.UTF-8` and `PYTHONUTF8=1`.

- **Independent controls.** Across 512 sharp-rectangle segments (seed 2162, 32 zero-length), exact rational piecewise quadratic minima agreed within 5.33e−15 mm. Sixty well-conditioned rotations with 1000/2500/5000 mm translations, reversed polylines and reordered inputs preserved verdicts, with maximum metric drift 3.10e−13. At 2 mm, adjacent floating-point values passed and a 4e−9 mm deficit failed. A crossing 2.5 mm vessel gave −1.25 mm and both arterial warnings.
- **Limits and tampering.** All eleven clinical thresholds are caller-supplied (C607–630). Wall 4.5 mm and corner radius 0.2 mm triggered their respective test limits. The model checks a filled planar patch and a single projected floor height. It has no membrane surface, cutting depth or direct perforation metric (C502–513, 973–982, 1056–1067, 1085–1086). These proxies cannot establish membrane integrity. Missing floor, explicit null vessels, nonfinite values, singleton and oversized polylines were rejected.
- **Serialization.** Eight forged fields covering metrics, verdict, metadata, vessel removal, string subclass and NaN were rejected by core validation and independently by Slicer with QC validation disabled. Tested explicit PHI and F06 errors were zero-echo. Valid diagnostics preserved `ESTIMATED`, `draft_ai`, doctor confirmation, `phi_free=True` and strict JSON. The PHI flag belongs to diagnostics, absent from C776–801. Genuine graphs remained unchanged.
- **Tier.** Synthetic geometry plus local headless `real_lower` and `real_upper` smoke. T809–878 uses bundle masks and affine to position synthetic windows, arteries and septa at bone centroids. No anatomical PSAA extraction, interactive UI, Windows workstation or clinical validation.
