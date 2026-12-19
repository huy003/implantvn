# AUDIT S3-PERF-7 — Bore & Sleeve QC NumPy Vectorization & Stepped-Seat Skip

- **Auditor:** Claude Opus 5.5 High · max5x (independent cross-ecosystem Step 5, separate session from the Helium XHigh pre-audit)
- **R1 audited SHA:** `2e65e6f9166c51b058428663da479ce0db3c49d2` (detached HEAD, off `main @ b65d31dd`)
- **R2 audited SHA:** `e9aa63c4e5b626558b51ef2868943a41578c1686` (delta `2e65e6f9..e9aa63c4`; see §7)
- **Date:** 2026-12-19
- **Scope:** 4 files (`ivn/guide_export_package_qc.py`, `ivn/sleeve_fit_qc.py`, `slicer/ImplantVN/ImplantVNLib/logic/guide_export_package_step.py`, `tests/test_s3_perf_7_bore_qc_speedup.py`)
- **Evidence level:** synthetic only (pytest + differential probes on the Mac venv). No PythonSlicer run and no `real_lower`/`real_upper` run; the Lead waived both for this audit.

## R2 VERDICT (`e9aa63c4`): **PASS**

| P0 | P1 | P2 | P3 |
|---|---|---|---|
| 0 | 0 | 0 | 1 (new nit, non-blocking) |

R1's P1-1, P3-1 and P3-2 are **closed**. On every R1 reproduction mesh, the skip path and the full path now give identical `overall_status` (`FAIL`), `effective_failure_reasons` (including `SLEEVE_BORE_RADIUS_MISMATCH`) and `manifest_sha256`, for both the coronal and apical openings. Details are in §7.

## R1 VERDICT (`2e65e6f9`, superseded): **FAIL**

| P0 | P1 | P2 | P3 |
|---|---|---|---|
| 0 | 1 | 0 | 2 |

The vectorization (`_check_bore_slice_2d`, `sleeve_fit_qc` fast sweep) is clean. No verdict flips appeared in 112 differential cases against `main`, and the new code matches exact analytic geometry to the last bit. The **stepped-seat skip** is the problem: it can turn a real **FAIL** (`SLEEVE_BORE_RADIUS_MISMATCH`) into **UNKNOWN** and change `manifest_sha256`. That breaks checklist item 2 and the adapter's own documented invariant.

---

## 1. SHA, scope & hygiene — PASS

| Check | Result |
|---|---|
| `git rev-parse HEAD` | `2e65e6f9…` ✅ |
| Files changed vs `b65d31dd` | exactly the 4 owned files (+3193/−278) ✅ |
| `tests/contracts/*`, `test_v2_*` edits | none ✅ |
| Py3.9 AST (`ast.parse(feature_version=(3,9))`) on all 4 files | clean ✅ |
| New bare `except:` | 0 ✅ |
| `scripts/check_portability.py` | `OK: 0 portability violations found.` ✅ |
| Public signatures `evaluate_guide_export_package_qc` / `evaluate_guide_sleeve_bore_fit_qc` | unchanged; `_skip_bore_indices` only on private `_evaluate_guide_export_package_qc_impl` ✅ |

## 2. Independent targeted tests — PASS

```
PYTHONPATH="$PWD:$PWD/slicer/ImplantVN:$PWD/scripts" .venv/bin/pytest -o addopts="" -q \
  tests/test_s3_perf_7_bore_qc_speedup.py tests/test_v2_196_fast_sleeve_fit_qc.py tests/test_v2_204_adapter_guide_export_pkg_qc.py
54 passed, 1 warning in 48.93s
```

---

## 3. Findings

### P1-1 — Stepped-seat skip downgrades a real bore defect: FAIL → UNKNOWN, drops `SLEEVE_BORE_RADIUS_MISMATCH`, changes `manifest_sha256` (CONFIRMED, regression vs `main`)

**Where:** `slicer/ImplantVN/ImplantVNLib/logic/guide_export_package_step.py` — `_stepped_channel_confirmed_obstructed` (≈L1615–1735) and the skip at ≈L1873–1884. The skip feeds `_evaluate_guide_export_package_qc_impl(..., _skip_bore_indices=…)` in `ivn/guide_export_package_qc.py` ≈L3309–3313.

**Defect:** The skip guard only proves that the **drill-channel** slice is narrower than `r_env = expected_bore_r − max_bore_radius_error_mm`. It never proves that the **seat slab** is wider than the channel. The full V2-156 evaluator uses a clearance radius of `min(r_min_val, r_env)`, where `r_min_val` is the minimum radius measured over the seat slab. If the seat is undersized down to the channel radius or below, that clearance cylinder passes cleanly through the channel. The full path then reports the bore **open** with `SLEEVE_BORE_RADIUS_MISMATCH`, and the effective result is **FAIL**. The skip path replaces that measurement with `_make_obstructed_sleeve_result`, so the only reason left is `SLEEVE_BORE_MISSING_OR_OBSTRUCTED`. `_compute_effective_export_pkg_verdict` strips that reason, and the effective result becomes **UNKNOWN (STEPPED_SEAT_ENGINE_UNSUPPORTED only)**.

The most realistic case is a **missing seat counterbore**: the seat boolean failed, so the bore is the plain drill channel all the way through and the sleeve cannot physically seat.

**Reproduction** (`_make_annular_cylinder_mesh` / `_make_stepped_bore_cylinder_mesh` from `test_v2_204`; seat metadata 7.1 mm seat / 5.3 mm channel / shoulder 3.5 mm; export profile):

| Mesh | Opening | `main @ b65d31dd` | `2e65e6f9` (skip) | `2e65e6f9` (skip forced off) |
|---|---|---|---|---|
| Straight bore r = 2.65 (no counterbore) | coronal | **FAIL** (`SLEEVE_BORE_RADIUS_MISMATCH`, `STEPPED…`) | **UNKNOWN** (`STEPPED…`) | FAIL (same as main) |
| Straight bore r = 2.65 (no counterbore) | apical | **FAIL** | **UNKNOWN** | FAIL |
| Straight bore r = 2.0 | coronal / apical | **FAIL** | **UNKNOWN** | FAIL |
| Stepped, seat r = 2.0 < channel r = 2.65 | coronal / apical | — | **UNKNOWN** | **FAIL** (`SLEEVE_BORE_RADIUS_MISMATCH`) |

`manifest_sha256` differs between the skip path and the full path in every row above.

The other probes match bit for bit: nominal stepped, undersized seat with r > channel, oversized seat (4.5), and oversized seat with a tiny channel. Each gives UNKNOWN in both paths with an identical manifest.

**Why P1, not P0:** No case reaches PASS. The stepped flag always forces at least UNKNOWN, and `ReviewGraph == approved` stays the final gate. The defect is still real:
- it breaks the checklist requirement ("NEVER mask … defective bore … preserves exact … reason codes and `manifest_sha256`");
- it breaks the adapter's documented invariant (`_compute_effective_export_pkg_verdict`: "bore radius mismatch … ALWAYS keep `overall_status == "FAIL"`");
- it moves a physically unusable guide from "defect" to "engine limitation", which invites a manual override.

A secondary effect follows from the same cause. On the full path, an open stepped bore takes part in the 1-to-1 duplicate-bore assignment. Skipping it can change which plain sleeve gets rejected as a duplicate, which changes `other_bore_obstructed` and therefore FAIL vs UNKNOWN.

**Required fix (suggested):** Before adding `idx` to the skip set, also prove that the full evaluator's clearance cylinder would hit the channel. One cheap, conservative way:
1. Compute the exact minimum triangle-to-axis distance over all faces clipped to the seat slab `[z0, z1]`. This is O(F) vectorized: clip each triangle to the slab, project to the plane, and take the distance from the origin to the convex polygon. It is a lower bound on `r_min_val`.
2. Skip only when that minimum exceeds the channel slice's `r_slice_max` by a margin, and the seat slice's radius band is within tolerance of `expected_bore_r`.
3. Otherwise fall back to the full `_evaluate_sleeve_bore`.

Add regression tests (coronal and apical) for:
- a straight channel-radius bore with stepped metadata (missing counterbore);
- an undersized seat with r ≤ channel r.

Both must assert that the skip and full paths give the same `overall_status`, `effective_failure_reasons` and `manifest_sha256`.

### P3-1 — The `_z_event_prune=False` "oracle" is no longer independent of the new code

`running_wall_ub` / `_maybe_tighten_wall_ub` and `_topo_cache` are passed in **both** prune modes. Only `_try_isolated_bore_fast_sweep` is gated by `_z_event_prune`. The parity tests' "≤ 1e-12 mm vs oracle" therefore partly compares new code against new code.

I compared HEAD against a `main @ b65d31dd` snapshot and against an exact analytic ground truth instead (details in §4.2). Result: HEAD equals the exact triangle-to-axis minimum radius **bit for bit**. Main under-estimated it by up to 2.5e-8 mm, so the change is an accuracy improvement, not a regression. Recommendation: add one test that compares against an independent analytic or legacy reference instead of `_z_event_prune=False`.

### P3-2 — Tests on the "never masks" guarantee only cover oversized bores

`test_stepped_seat_skip_never_masks_defective_or_unstepped_bores` covers an oversized seat (4.5), an un-stepped bore at seat radius, mixed and duplicate sleeves, and the boundary case. It has no undersized or missing-counterbore case, which is why P1-1 got through. This gets fixed together with P1-1.

---

## 4. Verified-OK areas

### 4.1 Fail-open / binding / validation (`guide_export_package_step.py`, `guide_export_package_qc.py`)
- **Plain bores:** the skip applies only inside `if seat_info is not None` **and** `0.5*chan_d < expected_bore_r − max_err`. A sleeve with `seat=None` is never skipped, and the boundary case `==` is never skipped (covered by test (d)).
- **Non-bore checks:** topology, self-intersection, float32 limits, volume, extent and embossed label all still run on the skip path. Skipped sleeves are obstructed, so they are excluded from the float32 bore recheck (`recheck_idxs` keeps only open, in-tolerance sleeves), and non-stepped sleeves are still rechecked (spy shows `SLV-2` evaluated twice).
- **Oversized stepped seats:** they still match the full path (my probe and test (a)).
- **Malformed input:** `_stepped_channel_confirmed_obstructed` returns `False` on malformed dtype/shape, out-of-range indices, non-finite values or `|v| > 1e9`, and on an open or non-inward slice. In those cases the full evaluator runs (fail-closed direction).
- **`_skip_bore_indices` validation:** requires exactly a `frozenset` of `int` (bool rejected via `type(x) is int`) with values in `[0, n_bom)`. Otherwise it raises `GuideExportPackageError`, and test (f) covers this.
- **Module-load binding:** `_EVAL_EXPORT_PKG_QC_IMPL`, `_CHECK_BORE_SLICE_2D` and `_ORTHONORMAL_BASIS` are bound in the step module at import. Core `evaluate_guide_export_package_qc` dispatches through `_EVAL_GUIDE_EXPORT_PACKAGE_QC_IMPL_BOUND`, which is bound at module end. Patching the public or `_impl` names does not hijack either path (tests (e) and §3 of the mixed test).

### 4.2 Numerical & geometric parity
- **`_check_bore_slice_2d` vectorization:** canonical vertex-ordered edge interpolation, greedy cyclic angle dedup (vectorized only when all gaps exceed eps, otherwise the scalar greedy loop runs), chunked visibility, inward-normal test, single-component check, behind-shell angular accumulation and silhouette-jump check all match the scalar reference. The `test_check_bore_slice_2d_*` tests pass.
- **Differential fuzz HEAD vs `main` (`evaluate_guide_sleeve_bore_fit_qc`):**
  - Setup: 112 cases. Six bases (ring, dense arch-merged collar, 0.1 mm slot, dog-leg, thin wall, oversize), each with 4 random single-face drops and 4 random face flips. Each base also got an outer window, an inner window, a duplicated reversed face (non-manifold), an outer dent, an inner bulge and 0.01 mm jitter, plus SE(3) copies (R = zyx 33/−21/17°, t ≈ 1 km scale).
  - Result: **0 status or reason flips, 0 exceptions mismatched**.
  - Float drift: at most 1.8e-8 mm, only on jittered meshes. HEAD's value equals the **exact** analytic minimum triangle-to-axis distance to 0 ulp (thin seed0: 2.518149980115917; arch seed1: 2.5193797698715685). Main's value was lower and inexact.
- **Fast vs oracle within HEAD:** `_evaluate_bore_and_wall_geometry` with `_z_event_prune=True` equals `False` exactly on 12 jittered thin-wall and arch meshes.
- **Adversarial cases in the developer's own test:** outer defects between probe heights (band, window, missing triangle, flipped triangle), the inverted-normal CCW outer loop rejected by `edge_out_ok` (`all_exit_covered` is False, `wall_params` is None), subnormal `dz = 1e-312` with no NaN, and `_topo_cache` mutation and GC-reuse immunity all pass. I reviewed the code too:
  - the cache keys compare `c_ids`, `lone_is_above`, `fc`, `zc`, `qc` and `n2c` via `np.array_equal`;
  - all six are fancy-indexed copies, so there is no stale alias.

## 5. Not verified / left to the Lead
- PythonSlicer 3.9.10 timing (`162.75 s → 13.34 s`, `56.2×` on `pkg_qc_s`) and any `real_lower`/`real_upper` run. The Lead waived these; they belong to post-merge dual-runtime evidence.
- I did not read all ~1000 lines of `_try_isolated_bore_fast_sweep` / `_wall_pairs_for_inner_vs_outer` line by line. Their correctness is covered here by the differential fuzz against `main` and by the exact-geometry cross-check.

## 6. Re-audit criteria
Close P1-1 using the fix above, add the missing-counterbore and undersized-seat regression tests from P3-2, and re-run the three targeted suites and `check_portability.py`. A re-audit only needs to confirm that the skip path and full path match on `overall_status`, `effective_failure_reasons` and `manifest_sha256` for those meshes, plus the existing equivalence matrix.

---

## 7. R2 Delta Verification (`2e65e6f9..e9aa63c4`)

### 7.1 Scope & hygiene — PASS

| Check | Result |
|---|---|
| `git rev-parse HEAD` | `e9aa63c4…` ✅ |
| Files changed in the delta | exactly 2 files: `slicer/ImplantVN/ImplantVNLib/logic/guide_export_package_step.py` (+~270/−57) and `tests/test_s3_perf_7_bore_qc_speedup.py` (+320) ✅ |
| `tests/contracts/*`, `test_v2_*` edits | none ✅ |
| Py3.9 AST (`feature_version=(3,9)`) on both files | clean ✅ |
| Bare `except:` (file-wide and in added lines) | 0 ✅ |
| `scripts/check_portability.py` | `OK: 0 portability violations found.` ✅ |
| Targeted pytest (`-o addopts=""`, serial), all three suites | **64 passed**, 1 warning, 52.69 s ✅ (R1: 54 passed; the 10 new cases are R2 regressions) |

### 7.2 P1-1 closure — `_stepped_channel_confirmed_obstructed` + `_min_dist_origin_to_clipped_tris_2d` — CLOSED

I read the new guard line by line against the frozen V2-156 `_evaluate_sleeve_bore` (`ivn/guide_export_package_qc.py` ≈L3090–3170). The skip now returns `True` only when **all** of the following hold:

- **(a) Channel slice.**
  - `z_ch` is the midpoint of the drill channel. It must lie strictly inside step 5(b)'s unconditional exterior slab: `z0 − ext_margin + z_pad < z_ch < z1 + ext_margin − z_pad`, with `ext_margin = max(seg_len, 2·exp_r)`, which matches V2-156 exactly.
  - The exact 2D slice there must be closed and inward, with `r_slice_max < r_env − margin`.
  - Channel faces must have `fn_len > 1e-10`, so they survive V2-156's `1e-12` normal filter after welding.
- **(b) Seat slice.** The closed, inward mid-seat slice at `0.5·(z0+z1)` must satisfy `max(|r_seat_min − exp_r|, |r_seat_max − exp_r|) ≤ max_bore_err_thr` and `r_seat_min > 1e-6`.
- **(c) Seat-slab lower bound.** `_min_dist_origin_to_clipped_tris_2d` must return a value strictly greater than `r_slice_max + margin`. The function computes the exact minimum axis distance over **all** triangles, not just wall faces, clipped to the padded slab `[z0 − z_pad, z1 + z_pad]`. It does this with three checks:
  - an exact test for the z-axis piercing a triangle;
  - all three edges clipped to the slab;
  - both horizontal cap segments.

  The minimum distance from the origin to a convex polygon is always attained on its boundary unless the polygon contains the origin. These three checks therefore cover every case, so the bound is exact.

**Soundness argument (verified against the V2-156 source).**

1. Every early exit in `_evaluate_sleeve_bore` returns `_obstructed()`. So the full path either agrees directly or reaches step 5.
2. In V2-156, `face_r_min` clips wall faces to `[0, seg_len]`, which is the step's `[z0, z1]`. Primary evaluation uses `rim_tol = 0`. So `r_min_val`, taken over a subset of faces in a sub-slab, is at least the step's lower bound minus the weld drift.
3. Therefore `r_clear_ext = min(r_min_val, r_env) − clear_tol > r_slice_max`.
4. Some channel-wall triangle crosses `z_ch` within `r_slice_max` of the axis, and `z_ch` lies inside `[z2_lo, z2_hi]`. Step 5(b) therefore **must** return obstructed.
5. The full path is thus guaranteed to produce `_make_obstructed_sleeve_result`, which is exactly the skip path's substitute. An obstructed bore never joins the 1-to-1 duplicate-bore assignment, so R1's secondary effect is closed too.

Condition (b) is extra conservatism; nothing beyond (a) and (c) depends on it.

**Re-run of the R1 reproduction probes** (independent script outside the repo; seat 7.1 / channel 5.3 / shoulder 3.5; the spy on `_evaluate_sleeve_bore` detects the skip):

| Mesh | Opening | Skipped? | Skip path | Full path | Status, reasons and manifest identical? |
|---|---|---|---|---|---|
| Straight r = 2.65 (missing counterbore) | coronal / apical | no | **FAIL** (`SLEEVE_BORE_RADIUS_MISMATCH`, `STEPPED…`) | FAIL | ✅ / ✅ |
| Straight r = 2.0 | coronal / apical | no | **FAIL** (same reasons) | FAIL | ✅ / ✅ |
| Stepped, seat 2.0 < channel 2.65 | coronal / apical | no | **FAIL** (same reasons) | FAIL | ✅ / ✅ |
| Stepped, seat 2.65 = channel | coronal / apical | no | FAIL (+`MESH_TOPOLOGY_INVALID`) | FAIL | ✅ / ✅ |
| Stepped, seat 2.70 / 3.0 (undersized, > channel) | coronal / apical | no (fails b) | UNKNOWN | UNKNOWN | ✅ |
| Stepped nominal 3.55 | coronal / apical | **yes** | UNKNOWN (`STEPPED…` only) | UNKNOWN | ✅ |
| Oversized 4.5; oversized 4.5 with channel 1.0 | coronal / apical | no | UNKNOWN | UNKNOWN | ✅ |
| Neck r = 2.50 just outside the trimmed seat slab | coronal / apical | yes | UNKNOWN | UNKNOWN | ✅ |
| **In-slab neck sweep**, r ∈ {2.60, 2.64, 2.6505, 2.66, 2.70, 3.0} | coronal / apical | no for r ≤ 2.6505; yes only for r ≥ 2.66 (coronal) / 3.0 (apical) | FAIL for r ≤ 2.64, UNKNOWN otherwise | same as skip | ✅ (all 12) |

Result: **0 mismatches in 32 cases.** The threshold case r = 2.6505 is a 72-gon neck whose facet radius (2.648) falls below the channel vertex radius. It correctly does **not** skip. The full path still obstructs it, because the channel facets lie at 2.6475 < `r_clear_ext`, so both paths give UNKNOWN. The skip never fires on a bore that the full evaluator would find open.

### 7.3 P3-1 / P3-2 coverage — CLOSED

- **P3-2:** `test_stepped_seat_skip_never_skips_missing_counterbore_or_undersized_seat` runs 3 meshes × {coronal, apical}. It asserts that no skip happened, `FAIL` + `SLEEVE_BORE_RADIUS_MISMATCH`, and bundle identity including `manifest_sha256`.
- **P3-2 (additional coverage):** `test_stepped_seat_skip_catches_off_midplane_neck_and_duplicate_bore_and_se3_valid_skip` covers:
  - an off-midplane neck inside the slab with a nominal midplane, which proves condition (c) blocks the skip;
  - a missing counterbore combined with an overlapping plain sleeve (duplicate-bore assignment);
  - a valid stepped bore under a 1000 mm SE(3) transform, which still skips (`call_count == 0`) with an identical bundle, so the speedup is preserved.
- **P3-1:** `test_sleeve_fit_qc_independent_analytic_ground_truth` compares against:
  - closed-form n-gon values (`r_in·cos(π/n)`, wall `(r_out−r_in)·cos(π/n)`), both at identity and under SE(3), within 1e-12;
  - an independent pure-Python Sutherland–Hodgman triangle-to-axis oracle on a bulged arch collar.

  Neither reference uses `_z_event_prune=False`. `test_min_dist_origin_to_clipped_tris_2d_analytic` adds exact answers for the new helper: pierce → 0, empty → inf, slanted → 3.0, vertical → 2.5.

### 7.4 New finding

**P3-3 (nit, non-blocking): `weld_tol_ub` is not a strict upper bound.** It is computed as `1e-9·max(1, 4·max|v − bottom|_∞)`. V2-156 `_weld_vertices_se3_invariant`, however, uses `1e-9·2·max‖v − centroid‖₂`, which can be as large as `1e-9·4√3·max|v − bottom|_∞`. Transitive union-find clusters can also drift by more than one `weld_tol`.

There is no practical impact: `margin` has a 1e-4 mm floor and `z_pad` uses a 10× multiplier, and both dominate the drift by more than 5× at 1000 mm scale. Suggested follow-up: use `2·√3` (or the L2 norm from the centroid) in the bound, or reword the comment to say "approximate". This does not block merge.

### 7.5 Not verified (unchanged from R1 §5)

- PythonSlicer 3.9.10 timing and any `real_lower`/`real_upper` run (Lead waiver).
- The R2 skip guard adds two extra slices and one O(F) slab pass per stepped sleeve. I did not time this. On the synthetic suite, wall time went from 48.9 s to 52.7 s with 10 extra tests.

### 7.6 R2 summary

`e9aa63c4` closes R1's P1-1 with a sound, conservative proof obligation that mirrors V2-156 step 5(b). It adds the requested regression and analytic tests. The skip path is now provably equivalent to the full path whenever it fires: 0 of 32 probe mismatches, and 64/64 targeted tests passing.

**R2 VERDICT: PASS — P0: 0 | P1: 0 | P2: 0 | P3: 1 (nit).**
