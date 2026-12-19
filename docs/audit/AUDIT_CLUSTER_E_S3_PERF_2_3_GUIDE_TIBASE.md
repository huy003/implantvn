# Unified Cluster E audit: S3-PERF-2 + S3-PERF-3 (Ti-base prism SDF, guide build Phase 1)

- **Auditor:** Claude Opus 5.5 High (`max5x`), independent Step 5 auditor. Different session from the author.
- **Audited SHA:** `adf8999255aab0ac385e7548fb5cc5a87b55c3b7`. Stack: `3afde047` (S3-PERF-2) → `f2f56c3d` (S3-PERF-3) → `adf89992` (pre-audit P2 hardening), on top of `main @ 0f42418e`.
- **Rulings checked against:** Opus Step 2 review `s3_perf_freeze_opus_review.md` (R2-1..R2-6, R3a..R3d).
- **Mode:** read-only on source and tests. The only file written is this report. Probes were run from `/tmp/clusterE_probe/`, outside the repo.

## VERDICT: **PASS**: P0 = 0, P1 = 0, P2 = 2, P3 = 3

Neither P2 finding is a geometry or safety defect. Both are merge conditions for the Lead: wiring of the prism fast path, and the WP gate paperwork.

---

## 1. SHA, scope and hygiene

| Check | Result |
|---|---|
| `git rev-parse HEAD` | `adf89992…` ✅ |
| Files changed vs `0f42418e` | `ivn/crown_tibase.py`, `ivn/mesh_offset.py`, `ivn/insertion.py`, `ivn/guide_body.py`, plus 2 new test files ✅ |
| `tests/contracts/*` | untouched ✅ |
| `ivn/sdf_vtk.py` (R3d: no footprint crop in `near_mask`) | untouched ✅ |
| Python 3.9 AST (`feature_version=(3,9)`), all 6 files | OK ✅ |
| Added bare `except:` or broad `except Exception` | none (the grep hits are string literals inside the tests' own hygiene checks) ✅ |
| `scripts/check_portability.py` | `OK: 0 portability violations` ✅ |
| `scripts/check_windows_readiness.py --strict` | `343 files, 0 findings (strict)` ✅ |
| Pinned `400_000` / `VTK_FULL_MAX_NODES` in tests, scripts or slicer | none outside the new test (R3d-2) ✅ |
| `python scripts/check_wp_gate.py --wp S3-PERF-2` and `--wp S3-PERF-3` | **FAIL**: `Missing DONE file` (see P2-2) |

## 2. S3-PERF-2 (`ivn/crown_tibase.py`)

**R2-1: exact N-gon prism, same phase and frame as `cylinder_mesh`. ✅**
- `_regular_ngon_d2d` folds the angle into the sector of edge `k`, with the edge-midpoint phase at `π/N`. This matches `cylinder_mesh`, whose vertices sit at `ang_k = k·2π/N`.
- The interior branch `du < 0` is the exact convex-polygon interior distance: within the folded sector, `pv ≤ r·sin α` holds whenever `pu < apothem`.
- Frame algebra checked by hand: `q = (p_l − c_l)·Rᵀ·R_p`, with `c_l = (ctr − o)·R`. This matches `_verify_draft_tibase_prism`.
- An axis flipped to `−axis` (the draft case) gives a reflected xy-block. That is harmless because the N-gon is symmetric under `v → −v`.
- `_prism_is_aligned` uses `hypot(R_pl[2,0], R_pl[2,1]) ≤ 1e-9` (the sin-tilt check). The neglected tilt costs ≤ 1e-9·|dz| ≈ 1e-8 mm.

**R2-1: chimney composite.**
- **Aligned case:** the branch runs only when `z_bot < z0 < z_top` and `ztop > z0`. Under those conditions `(prism ∩ z≤z0) ∪ (section × (z0, ztop])` is exactly `polygon × [z_bot, ztop]`. The legacy composite is the unsigned distance to that same boundary set, so the two are the same field.
- **Tilted case:** the analytic sign mask comes from `_prism_inside_below_z0`, evaluated in the prism's own frame. The open-soup distance and the section `d2d/in2d` still come from the exact mesh backends.

**R2-2: provenance gate. ✅**
- `type(token) is DraftTiBasePrism`.
- Token fields are snapshotted through `_strict_*` before regeneration (TOCTOU hardening).
- `cylinder_mesh(*token)` is regenerated and `np.array_equal` is required on both V and F.
- The gate is evaluated only when `params.sdf_backend is None`.
- Provenance `"analytic_prism"` reaches `verification["sdf_backend"]` via `sdf_used`.

**R2-4: hybrid crown SDF. ✅**
- Applies only when `params.sdf_backend is None`.
- Uses named constants (`F ≤ 1024`, `max_edge ≤ 4 mm`, pairs ≤ min(`max_pair_evals`, 8M)) and chooses between two exact A11-08 backends.
- The chimney never switches to numpy.
- `max_voxels` is still enforced upstream by `_grid(lo, hi, s, params.max_voxels)`.
- Wall-thickness, lip, `t_min`, `gap`, `tol` and `w` are unchanged. No threshold, gate or `ReviewGraph` path is touched.

**R2-5:** `max_edge = 0.5` and `block = 8` are per-call (`_vtk_band_abs_distance`). The global `_VTK_MASK_EDGE_MM = 1.0` is unchanged. ✅

**R2-6:** `spacing_mm`, `reach_combo` and presets are unchanged. ✅

### Independent probes (S3-PERF-2)

| Probe | Result |
|---|---|
| P1: `_regular_ngon_d2d` vs brute-force segment distance + half-plane membership, N ∈ {3,4,5,7,100}, 4,000 pts each | max\|err\| = **2.0e-15** |
| P2: `_prism_sdf_f64` vs `signed_distance_grid(numpy)`, axis-aligned **and** flipped | max\|Δφ\| = **4.4e-8** mm, 0 sign mismatches |
| P2/P3: tilted (random manual-axis) prism and chimney vs numpy | \|φ\| identical to **0.0** (magnitudes); 15–35 sign flips, all at \|φ\| ≤ 0.004 mm. Brute-force prism membership confirms the **analytic sign is correct at every flipped node** (16/16, 35/35, 15/15). See P3-1. |
| P3: `_chimney_field` analytic (aligned, cut 0.05 and 1.3 mm) vs numpy composite | max\|Δφ\| = **6.0e-8** mm, 0 sign mismatches, backend `analytic_prism` |
| P4: gate adversarial | genuine → accepted; **subclass → None**; **1-ULP vertex → None**; **face swap → None**; sides 99 → None; duck-typed object → None; NaN radius → None ✅ |
| P7 (PythonSlicer 3.9.10 / VTK 9.2): per-call `vtk_band(0.5, 8)` vs global `vtk_band` / numpy on a tilted 100-gon, grid 77×72×92 | vs global: **0.0**; vs numpy: 6.0e-8 mm; 0 sign diffs; 1.28 s vs 1.43 s (global) vs 4.62 s (numpy) |

## 3. S3-PERF-3 (`mesh_offset.py`, `insertion.py`, `guide_body.py`)

**R3a: exact min-gap evaluator. ✅**
- `min_unsigned_distance_to_mesh` and `unsigned_distance_to_mesh` keep their semantics. The second is refactored to share `_unsigned_distance_prepared`, with the code unchanged.
- `_bisect_big_triangles` now updates `rad` incrementally. Every per-triangle `cent` and `rad` is an elementwise function of that triangle alone, so the result is bitwise identical to the old full recomputation.
- `_min_unsigned_distance_pair`:
  - builds the bisection and the `cKDTree` **once** for `vw ∪ sp_pts`
  - has no VTK and no `mu` re-centring; final values are exact float64 `_point_tri_dist2` on the original coordinates
  - uses a lower bound `|p−cent| − rad ≥ d1 − R_max`, which is a valid triangle inequality, so no triangle closer than the running minimum can be pruned (it can never over-estimate)
  - uses `bisect_factor = 2.0`, with a guard against bool, NaN, Inf, ≤ 0, overflow and non-numeric values
- `min_gap = min(min_gap_vertices, min(sp_pts))` matches the previous definition.

**R3b: `_VerifiedStlSelfInt`. ✅**
- Frozen, with copied read-only arrays.
- Accepted only on `type(x) is _VerifiedStlSelfInt` and `previous_vertices is None`, and only after these checks:
  - `count` is an exact `int` ≥ 0
  - both arrays are exact `np.ndarray`
  - the dtypes are float64 and int64
  - the shapes match
  - `np.array_equal` passes on both `rounded` and `f`
- The float64 `hits` (Call #2) always runs.
- `measure()` raises if a certificate is passed to any stage other than `block_out` or with `previous`.
- The certificate is built from `wl = vv @ R + org`. That is the same expression as `vw`, so it is bitwise equal and reuse is legitimate. It uses the same `_brush_intersection_count` predicate on `float64(float32(·))`.
- On the marching-tets retry, the certificate follows the selected mesh.

**R3c: `_winding_numbers`. ✅**
- `fn = (b−a)×(c−a)` is computed in float64. `la`, `lb`, `lc` and `den` are unchanged.

**R3d: `VTK_FULL_MAX_NODES = 150_000`. ✅**
- `sdf_vtk.near_mask` is untouched, so there is no footprint crop.

### Independent probes (S3-PERF-3)

| Probe | Result |
|---|---|
| P5: `_min_unsigned_distance_pair` vs brute force over all triangles. 30 random cases: 3–60-gon prisms with huge fan caps, injected collinear and zero-area triangles, points on the surface at cap vertices, empty A or B, `bisect_factor` ∈ {0.5, 1, 2, 8} | worst \|err\| = **1.4e-15** (vs brute force and vs the public `min_unsigned_distance_to_mesh`) |
| P5 guards: `bisect_factor` ∈ {0, −1, NaN, Inf, True, "2", None, 1e400}; `points_b` NaN, (2,2) or string | all rejected ✅ |
| P6/P7: `_winding_numbers` vs legacy formula | bore-axis: 2.2e-16; ≥ 0.05 mm offsets: 1.2e-14; 0 verdict flips. Points 1e-6 mm from the surface: 3.2e-11 (P3-2) |
| P8 (PythonSlicer): 216,920-node grid (inside the new 150k–400k window) | auto → `vtk_band`; `vtk_full` vs `vtk_band` max\|ΔD\| = **0.0** |

## 4. Test runs (`-o addopts=""`, no `-n auto`)

- `.venv`, `tests/test_s3_perf_2_tibase_sdf_fast.py` + `tests/test_s3_perf_3_guide_build_phase1.py`: **22 passed, 1 skipped in 262 s**. The skipped test needs VTK and is covered by the PythonSlicer probe P7.
- `.venv` regression on the touched modules (`test_crown_tibase.py`, `test_insertion.py`, `test_mesh_offset.py`, `test_mesh_offset_iso.py`, `test_guide_body.py`, `test_crown_tibase_prosthetic.py`): **140 passed, 6 skipped in 889 s**. The host was shared with other pytest sessions.
- PythonSlicer 3.9.10 pytest could not be reproduced by this auditor because `PythonSlicer -m pytest` gave `No module named pytest` in this invocation. VTK equivalence was instead checked by running probes P7 and P8 directly under PythonSlicer (UTF-8 env). The reported `23 passed in 103.87s` is taken as Lead-supplied evidence and was not re-measured here.
- **Not done by this audit:** full `pytest -q`, end-to-end `real_lower`/`real_upper` builds in Slicer, timing benchmarks, Windows. The evidence tier is synthetic + analytic + VTK-runtime probes.

## 5. Findings

### P2-1: The analytic prism fast path is not yet reachable in production (R2-2 threading incomplete)
- No production code constructs `DraftTiBasePrism`. Grepping `ivn/`, `slicer/` and `scripts/` finds only the definition and the private keyword.
- `prosthetic_step.draft_tibase_inputs`, `compute_crown_tibase` and `_on_tibase` are not modified. That is consistent with the Opus file-disjointness ruling, which put `prosthetic_step.py` edits under S3-PERF-1.
- **Effect:** on real cases today, S3-PERF-2 delivers only the per-call `vtk_band(0.5, 8)` fields and the hybrid crown selector. The analytic chimney (the headline Ti-base speed-up) stays dormant until the token is threaded through.
- This is safe because a missing token falls back to the exact mesh path. But under `CLAUDE.md` §2 ("không để thuật toán bị cô lập") the wiring must be tracked as an explicit follow-up, with a real-case before/after timing.
- **Merge condition:** record the follow-up (S3-PERF-1 or a one-line wiring WP) in `TASK_BOARD.md`. Do not claim the Ti-base speed-up on real cases until it is wired.

### P2-2: `check_wp_gate.py --wp S3-PERF-2/3` FAILs (missing `_DONE.md`)
- Neither `outputs/agent_mailbox/to_claude/S3-PERF-2_DONE.md` nor `S3-PERF-3_DONE.md` exists. So `BSR_READ` / `OSS_READ` / `REAL_CASES` / `GENERALIZATION` are not on record. That includes the R2-3 and R3d-1 real-case A/B (`real_lower` 0.38 and `real_upper` 0.23: `max|ΔD|`, verdict parity, new `mesh_sha256`).
- **Merge condition:** either add the DONE files with the real-case PythonSlicer evidence, or record an explicit Lead waiver in `DECISIONS.md` (as for S2-6) with the dual-runtime evidence logged at merge.

### P3-1: R2-3's literal "identical sign except |φ| ≤ 1e-6" cannot hold on tilted frames against the mesh path
- The mesh path's `_inside_by_winding` uses shifted rays and a 3-axis majority, so it misclassifies nodes within about 0.004 mm (about 0.02·s at s = 0.2) of the surface.
- The analytic sign is correct at every flipped node (verified by brute-force membership). Magnitudes are identical.
- The WP tests already exclude a 0.25·s ambiguity band. The WP report should say so explicitly, so that "sign parity" is not read as a bitwise claim.

### P3-2: `_winding_numbers` parity is above 1e-12 only at points about 1e-6 mm from the surface
- max\|Δwn\| there is 3.2e-11. This is a conditioning artifact. Bore-axis and ring-style points give ≤ 1.2e-14 with zero verdict flips, so R3c-2 is met in substance.
- The required real-case bore-axis log (minimum `|wn − 0.5|` margin) belongs in the DONE file (see P2-2).

### P3-3: Shared helper touched under "public path untouched"
- `_bisect_big_triangles` (used by the public `min_unsigned_distance_to_mesh` and `unsigned_distance_to_mesh`) was edited.
- Every per-triangle quantity is an elementwise function of that triangle alone, so the output is bitwise identical. The public semantics hold.
- Noted only so that future reviewers do not flag it as a scope breach. A one-line bitwise regression test against the old full-recompute version would lock this in.

## 6. Safety summary
- No change to any threshold, `tol`, `bound0`, offset, thickness, lip, wall gate, contract, HMAC or `ReviewGraph` path.
- Every new fast path either is exact (to ≤ 1e-7 mm in float32 output, ≤ 1e-14 in float64) or falls back to the existing exact mesh evaluators.
- `min_gap` cannot be over-estimated: the pruning bound is a valid lower bound and the engine is independent of VTK-IPD.
- Forged, subclassed or mutated tokens and certificates are rejected.
