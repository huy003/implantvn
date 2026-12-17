VERDICT: FAIL
Audited Commit SHA: 6bfdf110
P0: 1 | P1: 6 | P2: 2 | P3: 1

# AUDIT-V2152 · Irrigation window and drill stack-up QC

**Hold merge.** Both the core and chairside diagnostics report a fully open window when its entire axial span lies beyond the crest. The projected merge also accepts malformed review graphs and echoes lower-case F06 identifiers.

## Reproduction key

Line numbers refer to `C` = `ivn/irrigation_drill_stackup_qc.py`, `W` = `slicer/ImplantVN/ImplantVNLib/logic/irrigation_drill_stackup_step.py`, and `T` = the targeted test below. Use fresh fixtures for each probe. Results reproduced on both runtimes. Unless qualified, they apply to HEAD and the projected merge.

```python
import copy, runpy, numpy as np
from dataclasses import replace as R
from ivn import irrigation_drill_stackup_qc as C, review
t = runpy.run_path("tests/test_v2_152_irrigation_and_drill_stackup_qc.py")
v, s, h = (t[k]() for k in ("_passing_vent_spec", "_passing_stackup_spec", "_default_thresholds"))
D = t["irrigation_drill_stackup_diagnostics"]
def Q(a=v, b=s, c=h, case="IRR-46"):
    return C.evaluate_irrigation_drill_stackup_qc(a, b, thresholds=c, case_id=case)
q = Q()
```

## Blocking findings

**P0-1 · A blocked or disconnected window passes** — C:5–8, 563–574, 611–639, W:232–242. Run `D(Q(R(v, vent_center_lps=(3.5,0,-2))))`. T:57–72 puts the corridor at z ∈ [0,4] mm and this window at [−3.5,−0.5] mm. Intersection height and area are zero. Both checks return PASS, 3 mm and 9 mm². The upper clip ignores `api_to_crest_axial`. Moving only the center to (1000,0,2) also passes unchanged because the transverse position and connected channel are never checked. With `vent_width_mm=10000`, arc saturates at 360° but area reaches 30,000 mm². Even a 0×0 vent passes with all three vent minima set to zero. Intersect both axial limits, require positive opening and verify radial connectivity and obstruction before reporting flow clearance. Treat missing path evidence as unknown.

**P1-1 · The nominal drill stop is unverified** — C:327–338, 645–664, T:75–85, 131–149. `Q()` returns PASS, reach 19.5 mm, overshoot 1 mm and residual 1.5 mm. The input has a combined machining tolerance but no nominal key height or stop-to-tip length. For a synthetic 2 mm key, 9 mm coronal-to-crest distance and 10.5 mm planned tip depth, the matching stop-to-tip length is 21.5 mm. A 23.5 mm stop-to-tip length adds 2 mm excess and changes the worst residual to −0.5 mm. Both assemblies have identical representable inputs. Bind the nominal key, offset, sleeve, stop and tip geometry to the plan before claiming a worst-case clearance. The bevel and three supplied tolerances alone sum correctly.

**P1-2 · Inconsistent sleeve and entry geometry can reverse QC** — C:264–272, 315–321, 608–612, 642–647, W:153–160, 179–185. Run `Q(b=R(s, sleeve_radial_play_mm=.15, guided_sleeve_height_mm=H))` with the same measured 5 mm sleeve. H=5 fails at 3.43363° and 1.17 mm. H=10 passes at 1.71836° and 0.585 mm, with no evidence of extra guidance. Separately, `Q(R(v, bone_crest_entry_lps=(12,0,0)))` passes with reach 25.5 mm. The axis misses that entry by 12 mm and axial separation remains 9 mm. Validate the supported guide length and collinearity before deriving reach.

**P1-3 · Projected #134 graph checks fail open** — W:339–343, main `ivn/review.py:88–93,236–245,261–266`. Only `isinstance` is checked. Start with `g=review.ReviewGraph()` and call `D(q, review_graph=g)` after each independent change below. All 11 returned PASS. A valid eight-field graph with the original `log` property and owned `_AuditLogList` passed unchanged.

- Replace `g.__dict__` with `{"a":{}, "log":[]}`, delete `g._events`, add `g.extra=True`, set `g._log_entries=[]`, or assign `g._log_entries=review.ReviewGraph().log`.
- Temporarily delete `review.ReviewGraph.log`, replace it with `property(lambda self: [])`, or install `review._AuditLogList._owner=property(lambda self: None)` after constructing the graph.
- Use a graph subclass, or define `EvilStr=type("EvilStr",(str,),{})` and rebuild either `g.__dict__` or populated `g.a` as `{EvilStr(k):x for k,x in mapping.items()}`. For the latter add `review.Artifact("root","case",state="draft_ai")` first.

**P1-4 · F06 values survive the projected guard** — C:77–81, 233, 854, W:60–64, 113, 132, 337, 385–401, main `ivn/phi_f06_guard.py:588–593,605–624,1092–1102`. For each of `sitehu`, `sitehu850`, `sitehu_850`, run `D(Q(R(v,site_id=x),case=x),case_tag=x)`. All three fields echo the string with `phi_free=True`. Mixed-case `SITEhu_850` is rejected. HEAD also echoes `x.a.m_850`, `R46Xam850` and `0x0010|0x0020`. The projected canonical guard rejects those three without echo in each field. This is a shared guard gap. No targeted fixture failed construction on main.

**P1-5 · Unrelated cases combine into one PASS** — W:356–393. `D([Q(case="A1"), Q(R(v,site_id="IMP-36"),case="B2")],case_tag="A1")` reports two sites and PASS under A1. The extrema combine both cases. Enforce one case identity before aggregation.

**P1-6 · Shared tolerance helper defeats both verdict checks** — C:72–74, 580–590, 666–680, 784, 822–840, W:24–26, 233, 280–295. In an isolated process run the following after imports. Both verifiers use the same mutable global through the bound functions.

```python
bad = Q(b=R(s, drill_tip_bevel_mm=2.5))  # FAIL, residual -0.5 mm
f = copy.copy(bad)
vars(f).update(status="PASS", passed=True, failure_reasons=())
C._boundary_tol = lambda x: 100.0
f.validate()
assert D(f)["passed"] and D(f)["min_worst_case_vital_clearance_mm"] == -0.5
```

This requires a post-import helper patch. Disabling the four `validate` methods alone did not bypass diagnostics.

## Other findings

- **P2-1 · The decision tolerance admits negative clearance** — C:72–74, 584–587. `Q(b=R(s,planned_apical_vital_clearance_mm=1-5e-10),c=R(h,min_worst_case_vital_clearance_mm=0))` passes with approximately −5×10⁻¹⁰ mm. The 10⁻⁹ floor exceeds floating-point roundoff in this scalar subtraction. Keep signed safety boundaries strict.
- **P2-2 · Site aliases double-count** — W:356–369. `D([q,Q(R(v,site_id="imp-46"))])` and the same call with `"IMP‐46"` (U+2010) both count two sites against `IMP-46`. NFC/NFKC cover the supplied tests but leave case and dash variants distinct. Define canonical site identity before counting.
- **P3-1 · NumPy scalar handling contradicts the accepted-type message** — C:60–65, 94–101. `R(v,vent_width_mm=np.float64(3))` raises, as do `np.float32(3)` and `np.int64(3)`. A zero-dimensional `np.array(3.)` works. Exact type membership misses concrete subclasses of the two abstract scalar types.

## Verification

- `HEAD == team/V2-152 == 6bfdf110f6c1031b6c98581db0431b2bba1768d5`. Four added files, zero contract edits. Working-tree, branch and projected diff checks clean. `git merge-tree --write-tree main HEAD` against `9d91bb54bcc015b7169211b017c0452437824fa8` returned `ddca343a08d6b9ce71f27de9a22bd86970dfbcec` without conflicts. Loaded projected Python modules from Git objects in memory. Review and F06 files match main byte-for-byte.
- Both runtimes passed Python 3.9 AST parsing (3/3), `check_portability.py ivn slicer scripts` (0 violations), `check_windows_readiness.py ivn slicer scripts` (276 files, 0 findings), and `check_wp_gate.py --wp V2-152 --base main`. HEAD imports resolved to the AUDIT-V2152 worktree.
- T passed 7/7 with zero skips on HEAD and projection in both runtimes. Shared .venv 3.14.6 used `-n 1` on HEAD (10.35 s) and serial pytest on the projection (10.78 s). Headless PythonSlicer 3.9.10 used cached pytest 8.3.5 serially (23.61 s and 24.47 s), without installing packages.
- Each run of the independent probes preserved PASS at exact limits in 24 rigid poses per radius (1000, 3000, 5000 mm, seed 2026152). Maximum absolute scalar drift was 5.29×10⁻¹³ or less. All 154 invalid scalar trials rejected or failed, including NaN, infinity, extreme magnitude and negatives. Zero depth and zero guided height raised. Nine forged objects were rejected by core and diagnostics, including by diagnostics with all four validators disabled. No hardcoded clinical acceptance defaults found. Ordinary payloads round-tripped with `allow_nan=False`, `ESTIMATED`, `draft_ai`, doctor confirmation required, `not_approved` and `phi_free=True`.
- **Verification tier — synthetic and local headless smoke only.** Both bundle variables pointed to the requested local directory with UTF-8 locale and Python mode. `real_lower` and `real_upper` each loaded two meshes. T:497–536 uses the first mesh centroid and synthetic dimensions. Baseline and a replay shifting the window from 2 mm coronal to 2 mm apical of that crest both returned PASS, 9 mm², 0.39 mm lateral play and 1.5 mm residual in both trees and runtimes. No patient-specific flow measurement, workstation UI test or clinical validation.
