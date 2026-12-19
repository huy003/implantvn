# S3-AI-10 · Independent Step 5 audit of IAN and maxillary sinus extractors

## VERDICT (R2 @ `f767460e`): PASS

**R2 · P0: 0 | P1: 0 | P2: 0 | P3: 2** (new nits, non-blocking). All 7 P1, 3 P2 and 2 P3 findings from R1 are **closed**. Each R1 counterexample was re-run in an independent probe. See the R2 section at the end. Level: synthetic geometry plus static review only. This round did not run PythonSlicer on `real_lower`/`real_upper`, did not run on Windows and did not include clinical acceptance.

---

### R1 verdict (historical, @ `270a8c9b`): FAIL

**P0: 0 | P1: 7 | P2: 3 | P3: 2**

The same synthetic station changed from **3.25 mm, lateral** to **9.75 mm, standard** after a rigid change of coordinates. The lateral window QC flag switched off. The submitted tests all pass, but independent probes also reproduced unstable canal paths, a false anterior loop and two routes for echoing forbidden input. Hold this revision for correction and independent retest.

**Audited revision** `270a8c9bd7376a0920b632068d9ab6888a0a6250` · **Base** `b65d31dd7bcda7e56951883e4a06d38d881d95c2` · **Auditor** OpenAI Codex, codex2 · **Level** local synthetic geometry and static review only. No Slicer demo cases, clinical validation or full regression suite were run. The thresholds below are the requested software contract for draft outputs.

## Reproduction conventions

Line numbers refer to `ivn/ai_anatomy_extractors.py` at the audited SHA unless marked as tests. Start with zeroed boolean arrays in `[k,j,i]` order. Set the indicated Python slices to true. Coordinates are in CBCT_LPS mm. Defaults are 0.5 mm isotropic voxels, zero origin and omitted axes. Use the same mask bytes before and after each transform.

```python
import numpy as np
from scipy.spatial.transform import Rotation
from ivn.frames import assert_rigid

def pose(angles):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
    T[:3, 3] = (900., -720., 960.)  # norm = 1500 mm
    assert_rigid(T)
    return T

T1 = pose((22, -18, 35))
T2 = pose((27, -41, 118))
```

For voxel affine `A = np.diag([s,s,s,1.])` and station rows `P`, use `T @ A` and `P @ R.T + t`, where `R = T[:3,:3]` and `t = T[:3,3]`. Rotate explicit axes and tangents with `R` alone. Compare coordinates by maximum Euclidean residual against `points @ R.T + t`, with absolute tolerance 1e-6 mm and no relative tolerance. Compare booleans, labels and counts exactly. The seven blocking findings were reproduced in separate Python processes.

## Blocking findings

### P1-1 · A half-voxel station changes RBH by 6.50 mm under T1

At lines 1605–1610, 1865 and 1926–1937, nearest-voxel rounding and trilinear comparisons make different choices on a shared boundary. Use this single-station case with `extract_sinus_floor_rbh_profile(S, B, A, P)`.

```python
B = np.zeros((50, 16, 16), bool)
S = np.zeros_like(B)
B[4:10, 2:14, 2:8] = True
B[4:24, 2:14, 8:14] = True
S[10:46, 3:13, 3:8] = True
S[24:46, 3:13, 8:13] = True
P = np.array([[3.75, 3., 1.5]])
```

| Pose | Recovered i | RBH (mm) | Hint | Lateral QC | Station warnings |
|---|---:|---:|---|---|---:|
| Original | 7.5 | 3.25 | lateral | true | 1 |
| T1 | 7.500000000000227 | 9.749999999 | standard | false | 0 |

The same change occurs with all three anatomical axes explicitly rotated. The phantom tests consistency at the interface without presuming a unique height there. Define one stable tie rule for interpolation, nearest sampling and segment selection, or return an unresolved measurement when the interface is ambiguous. Test both individual stations and batches.

### P1-2 · Exact 4 mm and 8 mm slabs switch protocol under T1

Use shape `(50,15,15)`, `B[4:4+n,2:13,2:13]`, `S[4+n:48,3:12,3:12]`, and `P = np.array([[5.,5.,3.]]) * s`. The analytic thickness is `n*s`. These rays are well inside flat slabs.

| n | s (mm) | Expected | Original | T1 |
|---:|---:|---|---|---|
| 8 | 0.5 | 4, crestal | 4.000000005960464, crestal | 3.999999998182785, lateral |
| 20 | 0.4 | 8, standard | 8.000000005960464, standard | 7.999999998426678, crestal |

Lines 109, 1613–1637 and 1921–1927 use 24 bisections on a pose-sensitive sampling grid. The residual exceeds the 1e-9 mm offset used at lines 1568–1573. Separately, the scalar classifier promotes both `np.nextafter(4., 0.)` and `np.nextafter(8., 0.)` one tier too early. Keep the public comparisons strict. Resolve numerical uncertainty when obtaining the two crossings before classification. Verify the hint, counts and QC flag as well as the distance.

### P1-3 · The same oblique canal follows a different weighted graph path

Use shape `(23,73,33)` and a flat-ended cylinder of radius 1.4 mm from `(3,33,3)` to `(13,3,8)`. For each voxel center, let `x,y,z` be its displacement from the first endpoint and `u=(10*x-30*y+5*z)/1025`. Include it if `0<=u<=1` and `(x-10*u)**2+(y+30*u)**2+(z-5*u)**2 <= 1.4**2`. This yields 1,573 voxels. Use default `step_mm=1`.

Both runs returned 36 points. T2 changed total length from 33.586304 to 33.728144 mm, with maximum point error **0.376978 mm**, radius error 0.025452 mm and exit unit tangent difference 0.258042 in norm. Explicit axes gave the same errors. Tracing lines 210, 1212–1215 and 1223–1248 showed unchanged endpoint IDs but a different predecessor chain at index 3. The recovered spacings changed from 0.5 to 0.49999999999999994 / 0.4999999999999999 / 0.49999999999999994. Stabilize the intrinsic voxel metric and tie-breaking before path selection. Test the full path, radii and tangent on oblique tubes.

### P1-4 · Superior exit alone creates a false anterior loop

Use shape `(39,39,13)`, origin `(-3,4,-3)`, 0.5 mm spacing and the union of radius 1.25 mm swept segments through `(0,20,13), (0,20,2), (0,18,0), (0,10,0), (0,7,4)`. Use round joints and flat first and last caps, as in the test rasterizer at lines 80–109. Foreground count is 1,137.

The path never travels posteriorly on exit. The maximum anterior overhang of both the analytic path and the returned samples is **0 mm**. Defaults report **3.895732 mm**, `anterior_loop_present=True` and a warning. The reported apex is actually 3.865020 mm **posterior** to the exit along the affine anterior axis. Supplying `anterior_dir_lps=(0,-1,0)` gives 0 mm and false.

At lines 1087–1105, the first 40% of this short path follows the descending ramus. When the horizontal component is small, the fallback uses the unprojected 3D vector. The projection at 1113–1124 then counts vertical displacement. Use a supported in-plane direction or explicitly return uncertainty. Require a positive anterior projection for any reported anterior apex.

### P1-5 · A rejected one-voxel sinus island yields an unwarned standard hint

Use shape `(50,16,32)`, `B[4:24,2:14,2:30]`, `S[24:46,3:13,18:28]`, station `(3,3,1.5)`. Initially the station has no sinus above it and RBH is null. Set only `S[24,6,6]=True`. At default `min_sinus_voxels=20`, floor counts remain 100 left / 0 right, yet the right station now reports 10.000000006 mm, standard, without warnings.

Lines 1730–1738 filter components for the contour. Lines 1930–1937 sample the original mask for RBH. Use the same component eligibility for both, or explicitly withhold the hint when the sole evidence is a rejected island. Preserve the caller's mask.

### P1-6 · Rejected mask metadata is echoed in errors

At lines 251–260 the rejection message interpolates the actual dtype. Supply `np.zeros((3,3,3), dtype=[(marker, "u1")])` with the synthetic field names `PatientName^SYNTHETIC` and `HU=777` in separate trials. Each marker appeared verbatim in `str(AnatomyExtractionError)` for IAN, sinus and maxillary bone inputs. All six errors failed the repository guard. Plain string vector and station rejections did not echo the markers. Emit fixed error text or safe dtype categories and avoid reflecting user-defined type names.

### P1-7 · Public result serializers accept forbidden free text

Ordinary extractor outputs passed `validate_clean_nested_payload`. Public construction remains open. For each of the four returned dataclasses, `dataclasses.replace(result, warnings=(marker,)).to_dict()` returned the synthetic marker unchanged. Both marker classes succeeded on all four types. The canonical guard rejected all eight payloads with `PHI_MARKER_DETECTED` or `F06_DENSITY_CLAIM_DETECTED`. Replacing `side` on a canal also propagated the synthetic marker into `to_canal_path().provenance`.

Lines 382–404 validate flags and JSON serializability. Lines 502–542, 574–593, 623–645 and 682–706 transfer caller-controlled text. Constrain enum fields, validate free text and guard the complete output including nested results and path provenance before returning it. No real patient data was used.

## Other findings

| ID | Evidence and retest requirement |
|---|---|
| P2-1 | Lines 1796–1802 split a merged sinus at exactly zero. Shape `(40,15,15)`, `B[4:12,2:13,2:13]`, `S[12:38,3:12,3:12]`, station `(3,3,1)` give left/right floor counts **45/36 → 36/45** under T2. Assign ties deterministically in the intrinsic frame and compare both ordered point sets. |
| P2-2 | Lines 1024–1031, 1081–1082 and 1305–1311 measure the loop after output decimation. On the 5 mm J control below, accepted `step_mm=45` leaves two points, returns 0 mm and false, and reverses the exit Y component to −0.980581. Measure on the dense curve or reject inadequate sampling. |
| P2-3 | Lines 387–396 treat `source=None` as if this field were absent. `dataclasses.replace(result, source=None).to_dict()` serializes null on the canal, IAN report and sinus profile. Require `from_mask` on those types. The station has no source field. |
| P3-1 | Line 1362 documents a world +Z default. Lines 324–334 actually use the normalized affine k column. Correct the public description for rotated grids. |
| P3-2 | Test lines 397, 467–485, 790–795 and 830–835 use `np.allclose(..., atol=1e-6)` with the default relative tolerance. In this environment 1500.014 and 1500.000 pass that assertion. Use `rtol=0` or absolute residual norms and assert both sides and all discrete outputs. |

## Checks that passed

| Check | Independent evidence |
|---|---|
| Scope | Detached HEAD matched the exact SHA. `git diff --numstat b65d31dd HEAD` gave only new mode 100644 files `ivn/ai_anatomy_extractors.py` (+2,065) and `tests/test_s3_ai_10_anatomy_extractors.py` (+1,098). Both commits touch only these paths. `git diff --check` exited 0. Both contract tree IDs equal `d461d553347727d930d6f003beb4a7582f3b0fac`. |
| Static review | Both files passed `ast.parse(feature_version=(3,9))` with zero bare exception handlers. No runtime world-axis fallback found in lines 311–379. Omitted directions use affine columns, projections and cross products. No BSR binary, raw pseudocode, GPL code or GPL dependency identified in the diff. This is a source review, with no independent proof of authorship. |
| J-loop control | At 0.5 mm spacing use shape `(25,85,17)`, radius 1.4 mm and flat caps. Centerline runs `(4,38,3) → (4,6,3)`, then the semicircle at x=4 centered at (y,z)=(6,6) of radius 3 toward −Y, then `(4,6,9) → (4,8,9)`. Expected overhang 5 mm, posterior exit +Y. Measured 5.002492 mm, tangent Y ≈ +1. Maximum point residual 3.72e-12 mm over T1, T2 and 20 additional xyz rotations from `default_rng(25019).uniform(-180,180,3)` with the same 1,500 mm translation. |
| RBH controls | Interior slabs 2.5, 5 and 10 mm returned lateral, crestal and standard across those poses. Max absolute error 5.97e-9 mm or less. Added 4 mm soft-tissue gap stayed separate from the 5 mm bone measurement. An uncovered station returned null. Direct scalar inputs 3.999, 4, 7.999 and 8 returned lateral, crestal, crestal and standard. |
| Immutability and draft status | Read-only C, Fortran and negative-stride arrays retained bytes, dtype, shape, strides and write flags for IAN, mandible, sinus and bone. Affines and stations stayed unchanged. The IAN speck remained in the input. All four result types retained `draft_ai=True` and `clinician_approval_required=True` and rejected false and non-bool substitutes. CanalPath provenance remained unconfirmed. |

**Local reference checks.** Reviewed BlueSkyResearch `x/kb/K2_canal_dossier.md`, `K5_sinus_graft_bone_dossier.md`, `x/tech/functions.sqlite` metadata for BlueSkyPlan addresses `140730e80`, `14077c100`, `140b2ade0` and `140b2eb30`, `x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_CNNRuntime_models_models.xml` and the `01_Original_Archive-004.7z` member list. Cross-checked MIT `dentistry-implant-planner/dentistry/plan_safety.py`, MIT `Dental-CBCT-Viewer/src/core/guideValidate.ts` and Apache-2.0 `SlicerDentalSegmentator/DentalSegmentator/DentalSegmentatorLib/SegmentationWidget.py`. The local presets distinguish the observed 1.25 mm radius from the synthetic 0.5 mm sinus error budget. No BSR clinical validation of the requested 4/8 mm rules is claimed.

## Execution record

Shared venv on macOS, Python 3.14.6, NumPy 2.5.5, SciPy 1.18.1. The Python 3.9 check covered grammar. `ivn.__file__` resolved to `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-S3-AI-10/ivn/__init__.py`. The module resolved inside the same worktree. Disabled bytecode and pytest cache writes. Tests ran serially.

```text
PYTHONPATH="/Users/dinhphuhuy/Desktop/implant:/Users/dinhphuhuy/Desktop/implant/slicer/ImplantVN:/Users/dinhphuhuy/Desktop/implant/scripts" /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/pytest -o addopts='' -q tests/test_s3_ai_10_anatomy_extractors.py
..............                                                           [100%]
14 passed in 13.23s
/Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python scripts/check_portability.py
OK: 0 portability violations found.
```

Both commands exited 0. An additional explicit portability scan of both changed files also found zero violations. Only this report was written. No source, test or contract edits and no commit.

---

## R2 · Independent retest @ `f767460e`

**Auditor** Claude Opus 5.5 (High, max5x), a different vendor and session from both the author and Codex R1. **Audited revision** `f767460e5d70c1d7a0246e49fcb7d917065665e3`. **Base** `b65d31dd`. **Level** synthetic geometry probes plus static review of the R1→R2 diff (`270a8c9b..f767460e`, +892/−179). No PythonSlicer run on `real_lower`/`real_upper`, no Windows run and no clinical validation. The probe scripts live outside the repo, in `/tmp/s3ai10_r2_probe/`. Each one ran in a fresh Python process with `PYTHONDONTWRITEBYTECODE=1`.

### R2 VERDICT: PASS. P0: 0 | P1: 0 | P2: 0 | P3: 2

### Gate checks

| Check | Result |
|---|---|
| HEAD | `git rev-parse HEAD` = `f767460e5d70c1d7a0246e49fcb7d917065665e3` ✅ |
| Scope | `b65d31dd..HEAD` has 3 commits. All of them touch only `ivn/ai_anatomy_extractors.py` (+2,348) and `tests/test_s3_ai_10_anatomy_extractors.py` (+1,528). Both are new files (`A` in 3411568c) ✅ |
| Contracts | Tree `tests/contracts` = `d461d553347727d930d6f003beb4a7582f3b0fac` at base and at HEAD. Zero edits ✅ |
| `git diff --check b65d31dd HEAD` | exit 0 ✅ |
| Static | Both files pass `ast.parse(feature_version=(3,9))`. Bare `except:` handlers: **0** in each ✅ |
| pytest (serial, no `-n`) | `23 passed in 19.06s`, exit 0 ✅ (R1 had 14. This round adds 9 `test_r2_*` regression tests) |
| `scripts/check_portability.py` | `OK: 0 portability violations found.` exit 0 ✅ |
| Environment | macOS, shared venv Python 3.14.6, NumPy 2.5.5, SciPy 1.18.1 |

### Replay of the R1 counterexamples

All poses use T1 = xyz(22,−18,35) and T2 = xyz(27,−41,118), each with t = (900,−720,960). Where marked, 20 more random poses `default_rng(25019)` were added, for a total of 22 poses. Every pose ran both with intrinsic axes and with all three anatomical axes given explicitly.

| R1 ID | Counterexample re-run | R2 result | Status |
|---|---|---|---|
| **P1-1** | Half-voxel stepped floor, P=(3.75,3,1.5), i=7.5 | orig / T1 / T2 / T1x / T2x all give **3.25 mm, lateral, QC=true, 1 station warning**. One distinct tuple over 44 runs. The batch of 3 stations also matches: 3.25 lateral / 3.0 lateral / 10.0 standard | **CLOSED** |
| **P1-2** | Exact slabs n=8 @0.5 → 4 mm. n=20 @0.4 → 8 mm | 4.0 → `crestal` and 8.0 → `standard` on all 22 poses, explicit or intrinsic. \|err\| = 0, hint/QC/tier counts identical. Scalar `nextafter(4,0)` → lateral and `nextafter(8,0)` → crestal (strict comparison is back). 3.999/4/7.999/8 → lateral/crestal/crestal/standard | **CLOSED** |
| **P1-3** | Oblique tube r=1.4 mm, (3,33,3)→(13,3,8), 1,573 voxels | 36 points on every pose. Length Δ ≤ 1e-12 mm. Worst over 44 runs: **point 2.87e-12 mm, radius 2.79e-12 mm, tangent 2.72e-12** (R1: 0.377 mm / 0.025 mm / 0.258) | **CLOSED** |
| **P1-4** | Ramus descends, superior exit (0,20,13)…(0,7,4), r=1.25 mm, 1,137 voxels | Default axes: **0.0 mm, present=False, apex=None**, no loop warning and no affine-fallback warning. Explicit anterior axis gives the same. T1/T2 give 0.0/False | **CLOSED** |
| **P1-5** | Single-voxel sinus island `S[24,6,6]` above the station | RBH stays **null, `no_sinus_overlying`**, floor counts 100/0 unchanged. A profile warning about the removed island is added. The caller's mask is byte-identical | **CLOSED** |
| **P1-6** | Structured dtype field `PatientName^SYNTHETIC` / `HU=777` | IAN, sinus and bone inputs × 2 markers = 6 errors, all `AnatomyExtractionError` with **no echo**, and each message passes `validate_clean_nested_payload`. Also confirmed: `GeometryError`/`FrameError`/JSON errors now raise fixed text `from None` | **CLOSED** |
| **P1-7** | `dataclasses.replace(..., warnings=(marker,))` on all 4 types | **8/8 rejected** at construction (`__post_init__`), and the message does not echo the marker. `side` (canal/station), `protocol_hint` and `sinus_fov_touched_faces` with a marker are rejected by the enum check. Bypassing `frozen` with `object.__setattr__` is still blocked, because `to_dict()` and `to_canal_path()` re-validate. A canal mutated inside a report is caught by `report.to_dict()`. Valid output passes the canonical guard | **CLOSED** |
| **P2-1** | Merged sinus split exactly at the midline | L/R = **45/36 on all 22 poses**. Ordered point residual 0 (bit-identical after mapping) | **CLOSED** |
| **P2-2** | J control with `step_mm=45` | 2 output points, but the loop is measured on the dense curve: **5.0137 mm, present=True, exit tangent +Y** (≈(0,1,0)), equal to step 1 | **CLOSED** |
| **P2-3** | `replace(source=None).to_dict()` | Canal, IAN report and profile are all **rejected** (`require_source=True`) | **CLOSED** |
| **P3-1** | Docstring for `occlusal_up_lps` | Now reads "normalized affine `+k` column; no world-axis fallback" | **CLOSED** |
| **P3-2** | `np.allclose` without `rtol=0` | The SE(3) comparisons at lines 440/478/499/857/1526 all use `rtol=0.0`, 12 places in total. The one remaining default-`rtol` call, line 224 (`atol=0.05` on arc-length step 1.0), is not a coordinate-equivariance comparison | **CLOSED** |

**J-loop control (no regression):** step 1 → 5.0137 mm (analytic 5, error 0.014 mm), exit tangent +Y. Maximum residual over 22 poses **3.72e-12 mm**.

### Extra R2 probes (beyond R1)

| Probe | Result |
|---|---|
| Anisotropic exact slabs, spacing (0.3,0.4,0.5) and (0.25,0.3,0.4), 4 mm and 8 mm, 5 stations each (including half-voxel ties i/j = x.5), 32 poses | **0 hint/QC flips**, RBH drift = 0 |
| Anisotropic oblique tube, spacing (0.4,0.5,0.3), 3,282 voxels, 32 poses | Same 34 points, max residual **3.97e-12 mm** |

### R1→R2 design notes (verified by reading the diff)

- Dijkstra and EDT now run on `_canonical_metric_spacing`, which quantizes the ratio to max-spacing to 1e-10. Recovered mm distances are multiplied back by `metric_scale`. Endpoint order, midline, centroids and floor ordering are all computed in intrinsic ijk using snapped axes (`_snap_axis_vec3`). Every SE(3) decision is made in the voxel frame, so float64 drift no longer breaks ties.
- Stations: `_lps_to_ijk_from_affine` plus `_snap_ijk_half_int` (eps 1e-9 voxel). Nearest sampling uses `floor(x+0.5)` instead of banker's `rint`. A single trilinear threshold, `0.5 − 1e-12`, applies to bone, sinus and the bisection. `sinus_near` was removed. Ties resolve to the **lower RBH** (more conservative).
- `_BISECT_ITERS` 24 → 64 with early exit. `_resolve_rbh_crossing_value` snaps within ±1e-10 mm of 4/8 onto the boundary **before** classification, while the classifier stays strict.
- Anterior loop: the unprojected-3D fallback is gone. The order is now (a) the 45–70% window projected into the occlusal plane, then (b) the sum of near-horizontal segments, then (c) the affine anterior axis projected into the plane, with a clinician-review warning. An apex is reported only when its projection onto mesial is > 0 and it is not the last point.

### New findings (R2)

| ID | Severity | Description |
|---|---|---|
| R2-P3-1 | P3 | Inconsistent units in the side thresholds. Station side uses `metric_spacing*metric_scale` (mm, ±1e-3 mm). Sinus component side (`signed_c < -1e-3`) and the merged split (`_MIDLINE_TIE_EPS`) use `metric_spacing` without scaling, so the units are "max-spacing", not mm. The effect is ≤ 1e-3 voxel, with no clinical impact. Unify the units or document them. |
| R2-P3-2 | P3 | The ±1e-10 mm snap in `_resolve_rbh_crossing_value` and the 1e-9 voxel snap in `_snap_ijk_half_int` are numerical tie rules. A true value in [4−1e-10, 4) is promoted to crestal. That is clinically negligible, but it should be noted in the WP documentation/presets as a "numerical tie rule, not a clinical threshold". Because thresholding is discontinuous, there is still a measure-zero window around the snap eps (width ≈ float64 drift, ~1e-12 voxel). That is inherent and does not need fixing. |

**Notes for the Lead (out of this WP's scope, not counted):** (1) The module is not yet imported anywhere outside its own test (`grep` finds no caller in `ivn/` or `slicer/`). Under CLAUDE.md principle 2 the WP still needs a hookup into the pipeline and the Slicer UI. (2) Before merge the WP still needs PythonSlicer UTF-8 on `real_lower`/`real_upper` and `python scripts/check_wp_gate.py --wp S3-AI-10` (not run in this round).

### R2 execution record

```text
git rev-parse HEAD → f767460e5d70c1d7a0246e49fcb7d917065665e3
git rev-parse b65d31dd:tests/contracts HEAD:tests/contracts → d461d553… (identical)
PYTHONPATH="/Users/dinhphuhuy/Desktop/implant:/Users/dinhphuhuy/Desktop/implant/slicer/ImplantVN:/Users/dinhphuhuy/Desktop/implant/scripts" /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/pytest -o addopts='' -p no:cacheprovider -q tests/test_s3_ai_10_anatomy_extractors.py
.......................                                                  [100%]
23 passed in 19.06s
/Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python scripts/check_portability.py
OK: 0 portability violations found.
```

R2 wrote only this report. There were no source, test or contract edits and no commit.
