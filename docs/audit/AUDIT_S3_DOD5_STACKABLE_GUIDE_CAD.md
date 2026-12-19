VERDICT: PASS (R2 @ 02fc74bc — Opus 5.5 cross-ecosystem re-audit; R1 @ 783ea8dc was FAIL 0/10/0/0)
P0: 0 | P1: 0 | P2: 0 | P3: 1

# S3-DOD5-STACKABLE-GUIDE-CAD · Step 5 independent audit

**Hold sign-off at `783ea8dc`.** The 25 submitted tests pass. Independent probes reproduced ten blocking defects in the draft CAD API, including a reduction window below the base datum, a reversible eight-socket layout and a caller-specified hazard limit that disappears for points. All ten reproduced on both macOS Python 3.14.6 and PythonSlicer 3.9.10. The count groups variants by corrective action. No clinical approval transition or external disclosure was observed.

## Snapshot and checks

| Check | Evidence |
|---|---|
| Exact checkout | Detached `HEAD = 783ea8dc4e8896c8cc0c1b6bd2119901cbd0fe74`. Base `b65d31dd7bcda7e56951883e4a06d38d881d95c2`. Worktree clean before this report. Both files byte-matched their HEAD blobs. |
| Change boundary | `git diff --numstat b65d31dd HEAD` showed only `ivn/stackable_guide_cad.py` (+4031) and `tests/test_s3_dod5_stackable_guide_cad.py` (+1146), both new mode 100644. All three intervening commits touch only these paths. Zero changes under `tests/contracts/`. `git diff --check` clean. |
| Compatibility | Both parsed with `ast.parse(..., feature_version=(3, 9))`. Zero bare handlers, zero handlers containing only `pass`, zero bytes literals. The module also imported and ran under Python 3.9.10 with NumPy 1.26.4 and SciPy 1.13.1. |
| Serial tests | Shared venv, Python 3.14.6, NumPy 2.5.5, SciPy 1.18.1, pytest 9.2.0. `python -m pytest -o addopts='' -q tests/test_s3_dod5_stackable_guide_cad.py` → **25 passed in 43.53s**, exit 0. Bytecode and pytest caching disabled. |
| Portability | `python scripts/check_portability.py` → `OK: 0 portability violations found.` Exit 0. |
| Import origin | Both runtimes resolved `ivn.__file__` to `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-S3-DOD5/ivn/__init__.py`. The PythonSlicer probes loaded fixture functions in memory. The pytest run used the shared venv. |

**Clean-room review.** No BSR binaries, embedded assets, raw pseudocode, GPL source or GPL dependency found in the delta. The imports are standard library, NumPy, SciPy, project modules and test-only pytest. Local comparison used the K3 guide dossier, address metadata for `BlueSkyPlan.exe!0x140b13140` in `x/tech/functions.sqlite`, the `x/tools/output/BlueSkyPlan_Anatomy/report.json` inventory and member names in `01_Original_Archive-004.7z`. The observed 0.20 mm diametral gap in `config/presets/guide_bsr_observed.json` corresponds to 0.10 mm radial play. Reviewed `Dental-CBCT-Viewer@3251032/src/core/{guideValidate,guideGeom,guideBuilder}.ts` and `dentistry-implant-planner@4934dc0/dentistry/plan_safety.py` (MIT), and checked the Apache-2.0 declaration in `Slicer-FSP@e016978/CITATION.cff`. This is a finding about the inspected files. Historical authorship cannot be proved from a diff.

## Reproduction conventions

Line references below are in `ivn/stackable_guide_cad.py` unless marked as tests. All geometric quantities are in CBCT_LPS mm. The following notation uses the supplied synthetic fixtures only for input generation. Expected distances and seating witnesses were derived independently.

```python
import runpy
from dataclasses import replace
import numpy as np
import ivn.stackable_guide_cad as cad

f = runpy.run_path("tests/test_s3_dod5_stackable_guide_cad.py")
A, B, N = f["_make_u_arch"]()
I = f["_make_all_on_4_implants"]()
IT = f["_make_all_on_4_implants"](tilted=True)
D = cad.design_stackable_guide_assembly
C = cad.StackableGuideDesignConfig
P = cad.plan_fixation_anchor_pins
p = P(A, B, N, I)
m = p.pins[1]

def with_plan(plan=p, **options):
    return D(A, B, N, I, fixation_pin_plan=plan, **options)
```

## Blocking findings

### P1-01 · Unchecked plan metadata enters a result marked PHI-free

**Lines 1167–1228, 3058–3105, 3313–3351, 1891–1906.** Passing `replace(p, case_id="PatientName")` or `replace(p, warnings=("HounsfieldUnit",))` to `with_plan` returns `PASS`, `phi_free=True`. These synthetic guard markers survive in the object and its representation. Warnings also reach the top level on the early failure path. `to_dict()` rejects these markers without echo, after the object has escaped.

With `feasible=True` unchanged, a plan carrying `status="INFEASIBLE"`, `failure_reasons=("INFEASIBLE",)`, `frame="RAS"`, `units="cm"`, `min_implant_clearance_mm=999.0`, `review_mode="approved"`, `draft_ai=False` and `not_for_clinical_use=False` actually **serializes** under a passing assembly. The original measured minimum was 2.643211. The parent remains draft and no ReviewGraph action occurred. Validate the entire plan, closed codes, counts, provenance flags and identifiers before either return path. Recompute or discard stale measurements.

### P1-02 · Caller mutation changes geometry after the clearance check

**Lines 289–313, 3089–3105, 3314, 3692, 4027.** Set `entry = list(m.entry_point_lps)`, replace the middle pin's entry with that list and pass the resulting plan with a point hazard at `(3.1,21,-5)`. Clearance is initially 2.1. After return, assign `entry[:] = [3.1,21,-5]`. Both `pin_plan.pins[1]` and Tier 1's fixation pin serialize the entry exactly on the hazard with the original `PASS`. The code checks converted vectors but retains the caller's objects. Build and return an immutable snapshot of the checked values. Verify that changing input lists leaves all serialized coordinates unchanged.

### P1-03 · A detached fixation plan passes for the wrong arch

**Lines 3058–3146, 3315, 3385–3408, 3675–3698.** Add `(100,0,0)` to every pin's entry, bone entry and tip while keeping the arch, axes and station parameters fixed. Span and area survive. The smallest bone-entry X exceeds the largest outer-band X by **42.410383 mm**. The assembly returns `PASS` without warnings. Mesh QC is explicitly unavailable here, but the supplied arch and foundation are available. Verify each trajectory against its station and buccal direction or establish sleeve attachment to the actual foundation before accepting a reused plan.

### P1-04 · Zero minimum clearance permits physical penetration

**Lines 2742–2777, 2854–2859, 3121–3139.** `P(A,B,N,I,[(0,0,-5)], hazard_radii_mm=40., min_hazard_clearance_mm=0., n_arch_samples=9)` returns `FEASIBLE` with three pins and zero clearance. The hazard sphere contains the entire candidate region. Raising only the margin to 0.01 yields `INFEASIBLE`. A point on the middle pin axis at `(0,21,-5)` also passes `with_plan` when the configured minimum is zero. Distances clamp penetration to zero, then a strict lower-bound comparison accepts it. Keep an independent collision veto in both paths, consistent with `ivn/fixation_pin_qc.py:1080–1089`. Preserve equality at valid positive margins.

### P1-05 · Point hazards bypass the stricter caller QC limit

**Lines 3123–3132, 3942–3969, 3986.** Use `IT`, the closed mesh from `_make_closed_arch_bone_mesh()`, `P(A,B,N,IT,buccal_surface_offset_mm=5.)`, and the four-tier config at test lines 508–526. Set `FixationPinThresholds(3,2.,2.,45.,2.,3.,3.,15.)`. For the middle pin let `u` be its inward axis and `h = bone_entry + 2*u + 3.1*N`. The 1 mm pin radius leaves 2.1 mm against a required 3 mm.

| Equivalent closest approach | Measured QC minimum | Result |
|---|---:|---|
| Point at `h` | `None` | Assembly and fixation QC both `PASS` |
| Zero-radius segment from `h` to `h+u` | 2.1 | `FAIL` with `VITAL_STRUCTURE_CLEARANCE_VIOLATION` |

Only polylines reach mesh QC. Points use the 2 mm design minimum alone. Enforce both applicable limits across both representations and report the combined measured minimum.

### P1-06 · Eight sockets can seat after a half-turn declared blocked

**Lines 2253–2292, 2346–2358, 2437.** For `verify_anti_rotation_key`, use these XY pairs at Z=0, axis `N`, 4.2 mm socket bores, 4.0 mm lugs and 0.10 mm tolerance.

```text
(20,0) (-20,0)   (4,16) (-4,-16)   (7,8) (-7,-8)   (12,-7) (-12,7.18)
```

The explicit half-turn placement `(x,y) → (−x, 0.09−y)` swaps each adjacent pair. **All eight residuals are 0.09 mm** within the available play. The reported mismatch is **0.135 mm**, `rotation_180_blocked=True`, `anti_rotation_verified=True` in both tested frames. Line 2272 skips translation refinement for more than seven sockets. The design config permits eight and the public verifier permits 32. Include translation feasibility throughout the supported range or withhold verification when it cannot be proved.

### P1-07 · The final key gate ignores a valid mirror fit

**Lines 2408–2453, 3662–3672.** Centers `(20,0,0), (0,25,0), (−20,0,0)`, lugs `[4,5,4]` and matching sockets 0.2 mm wider give a 0 mm mirror residual. The reflection swaps the two identical end lugs and fixes the large key. Both frames report `mirror_reflection_blocked=False` **and** `anti_rotation_verified=True`.

This also occurs through the assembly API. Copy `B`, let `v = -(0.2*A[12,0]+0.8*A[13,0])/14`, set rows `[12:14]` to `(v,sqrt(1-v*v),0)`, and call `D` with the adjusted normals, `fixation_pin_plan=p` and `config=C(interlock_buccal_offset_mm=14.)`. Result is `PASS`, mirror residual 0, no warning. Require the mirror check for the advertised proof or expose a separate required mirror gate. The keyed pentagon at test lines 991–994 also has a reflection axis through the key.

### P1-08 · An arbitrary point on the cut plane controls datum clearance

**Lines 3822–3834, 3897–3933.** Use the test's 10° seating axis `s=(sin(10°),0,cos(10°))`. Changing only the plane origin's X coordinate leaves the plane and both window edges unchanged. For every point `w` on either edge compute `(w − mating_datum_origin) · s`.

| Origin on Z=4 | Reported offset | Minimum over returned vertices | Result |
|---|---:|---:|---|
| (0,24,4) | +0.300939 | −5.061670 | `PASS` |
| (−30,24,4) | −4.908506 | −5.061670 | `FAIL` |

The first socket center reaches Z=8.313765. Test lines 783–804 assert the first pass and check coplanarity only. Compute the signed minimum over the usable window and relevant Tier 1 footprint, including socket extents. Derive height from its maximum. Tangential origin shifts must leave the verdict unchanged.

### P1-09 · The vertical envelope omits actual cylinder radii

**Lines 3283–3286, 3385–3441, 3769–3772, 3836–3838.** Two independent examples show that the stack and datum omit part of the hardware.

* With `IT`, both optional tiers, `reduction_plane_z=0.` and `C(max_total_stack_height_mm=20.8)`, the assembly reports **20.6 mm and PASS**. The 20° distal sleeve rim reaches **21.004524 mm** from the base bottom. The analytic height is `9.1 − 1.5 + 13 cos(20°) + 3.475 sin(20°)`.
* Change only the middle caller pin diameter to 8 mm. With the default 2 mm design pin and cut at Z=0, the generated sleeve OD is 11.2 mm. Its upper rim is at Z=+0.6, above the reported Z=−0.9 datum and through the cut. The result is `PASS`. The datum uses the configured radius even though actual per-pin radii have been calculated.

For unit axis `u` and seating direction `s`, extend both projected endpoint extrema by `r ‖u × s‖` using each actual radius. Include lips and ports. Reject incompatible caller dimensions or use them consistently.

### P1-10 · A Tier 4 stop intersects a pickup port

**Lines 3754–3817.** Use the default arch and one implant `ImplantSolidSpec("IMP-1",(0,25,-1.5),(0,0,-1),4.,10.)`. Enable pickup and set `reduction_plane_z=0.` with automatic pin planning. The port spans Z=[0.5,8.5], the middle stop spans [−0.9,9.1], and the parallel axes are 3.5 mm apart. Radii sum to 4.5 mm. **1.0 mm radial penetration** returns `PASS` with no warning. The default tilted four-implant fixture also reports zero solid distance for both distal port/stop pairs. Check port and stop occupancy against one another and the mating hardware before accepting Tier 4.

## Independent controls and limits

The rigid pose used the rotation vector `(0.73, −1.26, 0.52)` radians and translation `(900, −960, 720)` mm, norm 1,500 mm. `ivn.frames.assert_rigid` checked the transform. Points received the full transform and directions received only its rotation.

| Probe | Expected | Observed |
|---|---|---|
| Four tiers, `IT`, explicit origin (0,24,0), pickup enabled, automatic pins | Same stations and rigidly transformed geometry | Both `PASS`, three pins, same phase heights within 3e−13 mm. Maximum coordinate difference below 3e−13 mm across sampled pin tip, datum, outer cut edge, sleeve centers and stop tip. |
| Key controls before and after that pose | Rectangle free at 180° and under reflection. Asymmetric keyed triangle blocked | Rectangle 0 mm at both. Asymmetric triangle from test line 453 had 32.154143 mm half-turn and 10.356364 mm mirror mismatch in both frames. |
| Middle pin to point at `(x,21,−5)` for x=2.9999, 3, 3.0001 | Gap 1.9999, 2, 2.0001 against minimum 2 | Fail, pass, pass |
| Parallel pin sleeves, OD 5.2, axis spacing 5.18, 5.20, 5.22 | Overlap, contact, separation | Fail, fail, pass. Both failures identified `PIN_SLEEVE_OVERLAP`. |
| Socket wall 7, buccal offset fixed at 8.5, reused `p` | Block housing interference | Zero gap, `SOCKET_TO_PIN_SLEEVE_COLLISION` and `INTERLOCK_LAYOUT_INFEASIBLE`. Eight 12 mm lugs also triggered `INTERLOCK_SOCKET_OVERLAP`. |
| Direct assembly IDs using synthetic PHI, numeric DICOM, geometry-key and F06 markers | Reject with zero echo | 4/4 rejected without repeating the input. See P1-01 for the separate caller-plan path. |

### Local BlueSky module checks

Ran headless PythonSlicer with `LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1` and the two prebuilt bundles under `IMPLANTVN_DEMO_BUNDLE_DIR`. Used the verified segmentation, `teeth_target_from_bundle` and `occlusal_axis` to estimate each arch from polar median radii over 33 stations. Four simulated implant poses were placed at stations 5, 12, 20 and 27, with a simulated plane and pickup enabled. Only aggregate diagnostics are recorded.

| Local bundle | Assembly / stack QC | Tiers / pins | Minimum socket–pin sleeve gap | Reuse with hazard on pin entry |
|---|---|---|---:|---|
| `real_lower` | PASS / PASS | 4 / 3 | 4.85013 mm | FAIL, `PIN_PLAN_INFEASIBLE` |
| `real_upper` | PASS / PASS | 4 / 3 | 5.86237 mm | FAIL, `PIN_PLAN_INFEASIBLE` |

Both retained draft status and reported `NOT_RUN_NO_BONE_MESH` for fixation QC. The closed-mesh comparison in P1-05 used a synthetic mesh. These are local module checks only. Windows, physical fabrication, the full repository suite and clinical validation were outside this audit. No source, test, contract or sample files were edited. No commit was made.

---

## R2 · Step 5 re-audit at `02fc74bc` (Claude Opus 5.5, cross-ecosystem)

**R2 VERDICT: PASS — P0: 0 | P1: 0 | P2: 0 | P3: 1.** All ten R1 P1 counterexamples were re-run independently against `02fc74bc`. Each now fails closed or measures correctly. One P3 remains (see below). The R1 findings above are retained unchanged as history; the top-of-file verdict now reflects R2.

*Scope note:* the dispatch named `AUDIT_S3_DOD5_GUIDE_DESIGN_COMPLETENESS.md` and modules `guide_window_designer` / `guide_label_emboss` / `guide_support_pins` / `guide_design_completeness`. None of these exist at this SHA. The 10-P1 R1 report and the `fix … all 10 Codex P1` commit both target this file and `ivn/stackable_guide_cad.py`, so R2 was performed here.

### R2 snapshot and gates

| Check | Evidence |
|---|---|
| Exact checkout | Detached `HEAD = 02fc74bc2145b65804027eafaa3474b6c16bc1a7`. Base `b65d31dd7bcda7e56951883e4a06d38d881d95c2`. `ivn/` and `tests/` byte-identical to HEAD (blobs `4ecc2bc8…`, `c46028bf…`). Only untracked file: this report. |
| Owned-file scope | `git diff --numstat b65d31dd HEAD` → only `ivn/stackable_guide_cad.py` (+4821) and `tests/test_s3_dod5_stackable_guide_cad.py` (+1659). R1→R2 delta (`783ea8dc..02fc74bc`) touches the same two files only (+922/−132, +520/−7). Zero files under `tests/contracts/`. `git diff --check` clean. |
| Py3.9 / exceptions | `ast.parse(feature_version=(3,9))` clean on both files. Zero bare `except:`, zero `except …: pass`. |
| Serial pytest | `PYTHONPATH=…implant:…slicer/ImplantVN:…scripts .venv/bin/pytest -o addopts='' -q tests/test_s3_dod5*.py` (no `-n`) → **35 passed in 23.34s**, exit 0 (Py 3.14.6, NumPy 2.5.5, SciPy 1.18.1, pytest 9.2.0). The 10 new tests are `test_p1_01…test_p1_10` (test lines 1199–1574). |
| Portability | `scripts/check_portability.py` → `OK: 0 portability violations found.` exit 0. |
| Windows readiness | `scripts/check_windows_readiness.py --strict` → exit 1, 3 findings, **all in `scripts/verify_win_rtx_ai_seg.py:605/1187/1858` (`SUBPROCESS_UTF8`)**. That file is unchanged between base `b65d31dd` and HEAD (last touched `9bb6e0c7`, S3-AI-3). Pre-existing, outside this WP's scope; zero findings in the DoD5 files. Not counted against this WP. Lead should track it separately. |

### Closure of R1 findings (independent re-runs)

All probes used the R1 conventions (`runpy` fixtures, CBCT_LPS mm). Expected values were derived independently.

| R1 | Re-run at `02fc74bc` | Status |
|---|---|---|
| P1-01 | `case_id="PatientName"`, station label `"DOB"`, pin id `"PatientName"` → `PHI_MARKER_DETECTED`; UID-like `case_id` → `LONG_DIGIT_RUN_DETECTED`; `warnings=("HounsfieldUnit",)` and unknown codes → `INVALID_FAILURE_REASONS`. None of these error messages echo the input. `status`/`failure_reasons`/`feasible` inconsistency, `frame≠CBCT_LPS`, `units≠mm`, `review_mode`, `draft_ai`, `not_for_clinical_use`, `evidence_tier`, `clinician_approval_required`, `requires_doctor_confirmation`, `phi_free=False`, `n_pins` count, duplicate pin ids and out-of-range candidate counts all raise. Stale measurements (`min_implant_clearance_mm=999`, hazard/inter-pin/tripod values, `required_*=0`, per-pin clearances) are discarded. The serialized result equals a clean run (2.643211 retained). | **Closed** |
| P1-02 | Caller list as middle-pin `entry`, hazard at (3.1,21,−5): PASS; then `entry[:]=[3.1,21,−5]` → `to_dict()` byte-identical, stored entry is a fresh tuple. The same holds for `tip`/`bone_entry`/`axis` lists and for in-place mutation of the arch array. | **Closed** |
| P1-03 | +100 mm X shift → FAIL `PIN_PLAN_INFEASIBLE` + `PIN_DETACHED_FROM_ARCH_FOUNDATION`. Also fails for ±5 mm X, +0.5/+2/+5/−3 mm Z, +2 mm Y, 6 mm axial slide, axis rotated ≥30°, `station_u` 0.5→0.99, `apical_offset` 0→50. Small shifts within the sleeve-radius / 3 mm station envelope (0.5 mm X, −2 mm Y, ±3 mm axial, 10° axis) still pass, by design (`stackable_guide_cad.py:3464–3478`). | **Closed** |
| P1-04 | Planner `hazard_radii_mm=40, min_hazard_clearance_mm=0` → INFEASIBLE (`HAZARD_CLEARANCE_BLOCKED`). `with_plan`, `min_pin_hazard_clearance_mm=0`: point on the axis (0,21,−5) FAIL; point on the pin surface (1.0,21,−5) FAIL (contact veto); (1.0001,21,−5) PASS. Zero-radius polyline on the axis FAIL. Positive-margin equality is preserved: x=2.9999/3.0/3.0001 → FAIL/PASS/PASS against 2 mm. `_clearance_passes` (line 235) enforces `raw > 1e-12` independently of the margin. | **Closed** |
| P1-05 | `IT` + closed mesh + 4-tier cfg + `FixationPinThresholds(3,2,2,45,2,3,3,15)`, point `h` → assembly FAIL `FIXATION_PIN_QC_FAILED`, QC `VITAL_STRUCTURE_CLEARANCE_VIOLATION`, min 2.1. Equivalent zero-radius segment gives the identical result. Moving the point to exact 3.0 mm → PASS, min 3.0. Without caller thresholds the 2 mm design minimum governs (2.1 PASS), as intended. | **Closed** |
| P1-06 | The 8-socket set: independent witness residual 0.09 mm ×8. `verify_anti_rotation_key` now reports `rotation_180_blocked=False`, mismatch 0.090000, `anti_rotation_verified=False` in both the identity frame and the R1 rigid pose. A random stress test (300 sets of 3–16 sockets, half-turn symmetric with ≤0.044 mm per-point perturbation and random offset) gave **0 false "blocked"** results. Exactly symmetric n=9/12/16/32 sets → 0.0000 mismatch, not verified, ≤0.71 s. | **Closed** |
| P1-07 | Centers (20,0,0)/(0,25,0)/(−20,0,0), lugs [4,5,4]: mirror 0.0 mm, `mirror_reflection_blocked=False`, `anti_rotation_verified=False` in both frames. Assembly path (adjusted normals rows 12–13, `interlock_buccal_offset_mm=14`) → FAIL `ANTI_ROTATION_KEY_FAILED`. Controls: rectangle not verified; asymmetric triangle verified (180° 19.51 mm, mirror 2.14 mm). | **Closed** |
| P1-08 | 10° seating axis, plane Z∈{4,6,8,9,10,12} with origin X∈{0,−30,+30,+15}: the verdict and window geometry are identical across all origins at every Z. The R1 PASS case (0,24,4) now FAILs. Bisection of the PASS/FAIL transition: Z=9.212480, where the reported `cut_window_offset_from_datum_mm` crosses 0. The independent min over returned window vertices of `(w−datum)·s` there is +0.110 mm, and Tier 1 socket/pin-sleeve extents never rise above the datum. The module is therefore more conservative than the independent bound. | **Closed** |
| P1-09 | `IT`, both optional tiers, cut Z=0: reported stack **21.004524068 mm**, equal to the analytic `9.1−1.5+13cos20°+3.475sin20°` = 21.004524068. Budget 20.8/21.0/21.004 → FAIL `STACK_HEIGHT_BUDGET_EXCEEDED`; 21.0046 → PASS. 8 mm caller pin → sleeve OD 11.2 is used in the datum (moves to Z=2.1); cut Z=0 → FAIL `REDUCTION_PLANE_BELOW_TIER1_DATUM`. | **Closed** |
| P1-10 | Single implant IMP-1 at (0,25,−1.5), pickup, cut Z=0 → PASS, but the middle stop was relocated. Independent port–stop solid gap ≥3.707 mm (was −1.0). `IT` default: minimum port–stop gap 3.345 mm. No stop is within 1 mm of any Tier 3/4 lug, Tier 1 pin sleeve or Tier 3 implant sleeve. A crowded 8-implant arch fails closed. | **Closed** |

**SE(3) invariance (R2 build).** Full 4-tier, `IT`, foramina + IAN polylines, closed mesh, pickup, explicit origin (0,24,0), R1 pose (rotvec (0.73,−1.26,0.52), t=(900,−960,720), `assert_rigid` OK): both PASS, identical failure codes. Max serialized point/direction deviation 2.3e−13 mm. Max scalar deviation 5.3e−12.

### Residual finding

**P3-01 · `requested_pin_count` is not cross-checked when the reduction warning is absent** (`stackable_guide_cad.py:3354–3381`). `replace(p, requested_pin_count=9)` (3 pins, `FEASIBLE`, no `REQUESTED_PIN_COUNT_REDUCED` warning) passes and serializes `requested_pin_count: 9` beside `n_pins: 3`. Line 3379 rejects the warning when it is present without a reduction, but not the converse. There is no geometric or PHI consequence (pins, counts and clearances are recomputed), only an inconsistent audit record. Suggested fix: require `REQUESTED_PIN_COUNT_REDUCED` iff `n_pins < requested_pin_count`. Non-blocking.

### R2 limits

* PythonSlicer is not installed on this host, so the R2 runtime evidence is the shared venv (Py 3.14.6). Py3.9 compatibility rests on the AST gate plus the R1 PythonSlicer 3.9.10 run of the same API surface.
* The `real_lower`/`real_upper` bundle runs were not repeated in R2. The R1 local-bundle evidence (both PASS, draft) stands for the unchanged pipeline seam.
* Windows execution, physical fabrication, the full repository suite and clinical validation are out of scope. The output remains `draft_ai` / `not_for_clinical_use` and requires the `ReviewGraph == approved` gate.
* No source, test, contract or sample file was edited. Only this report was modified (top verdict lines and this appended section). No commit was made.
