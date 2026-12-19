# Independent Audit — S3-GEOM-1 (ios_close non-planar 3D min-area DP hole fill)

- **Auditor:** Claude Opus 5.5 (independent session; not the author) — 2026-12-20
- **Target:** `AUDIT-S3-GEOM-1 @ 2bbddd7e`, base `main @ cd031e90`
- **VERDICT: PASS** — **P0 = 0 / P1 = 0 / P2 = 0 / P3 = 4**
- **Verification tier:** synthetic analytic probes + `.venv` (Python 3.14.6) on `real_lower`/`real_upper` + **Rosetta `PythonSlicer` 3.9.10 (VTK 9.2, x86_64, universal native libs) on `real_lower`/`real_upper`**. NOT run on Windows workstation; NOT clinically accepted.

## 1. Scope
`git diff cd031e90..HEAD --name-only` = exactly 4 files: `ENVIRONMENT.md`, `ivn/ios_close.py`, `tests/test_s3_geom_1_ios_close_real_lower.py`, `tests/test_s3_perf_17_insertion_native_bvh.py`. `tests/contracts/*`: **0 edits**. `slicer/*`, `native/*`: 0 edits. (`outputs/agent_mailbox/to_claude/S3-GEOM-1_DONE.md` is untracked, not in the commit.)

## 2. Line-by-line review of `ivn/ios_close.py`
| Check | Result |
|---|---|
| Planar non-crossing loops take the unchanged path | PASS. DP code runs only inside `if _polygon_crossings(xy):`. Fan and ear paths are byte-identical to the base. Probe: a 12-point saddle rim whose projection is simple → 0 DP calls; `test_fast_planar_path_does_not_invoke_dp` (hemisphere, C-tube) passes. |
| Exactly planar self-intersecting loop fails closed | PASS. `max_dev <= 1e-9·extent` → `"vòng vá tự cắt khi chiếu"` at the origin and at +1000 mm after rotation. A symmetric bowtie (zero area normal) still raises `"suy biến hoặc tự cắt"`. |
| Collinear / coincident / NaN / oversized (m>1024) | PASS. Collinear: every triangle gets cost `inf` → `"không tìm được tam giác hóa 3D"`. Coincident → `"tọa độ trùng nhau"`. NaN → `"không hữu hạn"`. m=1100 → `"… 1100 đỉnh > 1024"`. |
| Duplicate / reversed rim, missing opposite edge | PASS. `_loop_forbidden_matrix` raises `đỉnh lặp`, `không ngược chiều`, `thiếu cạnh biên đối hướng`. Orientation logic checked by hand: `boundary_loops` gives patch order `loop[i]→loop[i+1]`, and the mesh has `loop[i+1]→loop[i]`, so `opp: iu == iw+1` is correct. |
| Chord blocking | PASS. Every undirected pair in `f` that touches two rim vertices is marked forbidden, and ear/DP chords placed earlier are added via `extra_edges`. Span-1 pairs (rim edges) and the closing pair (0, n−1) are correctly exempt. Probe: a skew quad with its optimal diagonal forbidden switches to the other diagonal; area matches the analytic value of 4.898979 in both cases. |
| Winding `(i,k,j)` | PASS. Edges are `i→k`, `k→j`, `j→i`. Each rim edge `r→r+1` appears with patch orientation, including `n−1→0` in the root triangle. Each chord appears once in each direction across sibling sub-problems. Probe `winding_rim_ok=True`. |
| Degeneracy | PASS. The scaled check is `|cross| > 64·eps·max_edge²`; a separate unscaled check `norm(cross) > 0` covers the final faces, and `_validate_closed` keeps its `n_zero` check. |
| Centering, SE(3) and scale invariance | PASS. Centering is two-pass and scaling is by max-abs. Overhang cup under 5 random rotations at +(1000, 1000, −1000) mm: same face array, manifold, 0 zero-area faces, 0 self-intersections. Committed tests cover seeds 0/7/42 and scales 1e-3/1e2. |
| `check_self_intersections=True` enforcement | PASS. Patch faces are appended after `start_small`, so the existing local SI gate and the final `_selfint_new_faces` gate both cover the DP faces. Probe: a tetrahedron piercing the DP patch is rejected with SI on. A float32-noised planar bowtie is rejected with SI on. On `real_lower` with SI on, the closure still fails closed (verified on both runtimes). |
| Product callers | `guide_pipeline._close_scan` and `ios_close_step.close_mesh_data` take params from `ios_close_ivn.json`, which leaves `check_self_intersections=True` by default. Only the bench and A/B test paths turn it off, explicitly. |

## 3. Runtime verification
- **`.venv`** (`-o addopts=""`, no `-n`; `ivn` imported from this worktree; `IMPLANTVN_DEMO_BUNDLE_DIR` set): `test_ios_close`, `test_s3_geom_1_ios_close_real_lower`, `test_guide_pipeline_real`, `test_s3_perf_17_insertion_native_bvh`, `test_v2_01_mesh_distance_topology` → **124 passed, 4 skipped** (all 4 skips need VTK; those ran under PythonSlicer), 86 s.
- **Rosetta `PythonSlicer` 3.9.10** (`PY_CACHED` from the brief; `IVN_BVH_LIB` and `IVN_SELFINT_LIB` = universal x86_64+arm64 dylibs built to `/tmp`, deleted afterwards): `test_guide_pipeline_real` + `test_s3_geom_1_ios_close_real_lower` + `test_s3_perf_17_insertion_native_bvh` → **45 passed / 0 failed** (370 s).
  - **`test_real_backend_ab_identical_results_and_faster` PASSED.** Insertion numpy vs VTK: `real_lower` 1.58 s / 1.57 s, fraction 0.001431; `real_upper` 3.55 s / 3.45 s, fraction 0.177051. The self-intersection pair sets match exactly.
  - **Baseline control:** the same test on an extracted `cd031e90` tree under the same Rosetta runtime **FAILS** with `IOSCloseError: vòng vá tự cắt khi chiếu`. This confirms the change is what fixes Opus #120 P2-2.
  - S3-GEOM-1 real test: `real_lower` close 10.25 s, faces 155654, small 1, base 1, vol 3448.35, χ = −4. `real_upper` close 1.13 s, faces 127978, small 0, base 1, vol 9278.73, χ = −10. `real_lower` with SI on fails closed, as asserted.
- `check_windows_readiness.py --strict`: 371 files, 0 findings. `check_portability.py`: 0 violations. `check_wp_gate.py --wp S3-GEOM-1`: **OK**.

## 4. Findings (no P0/P1/P2)
- **P3-1 (fail-closed hardening):** The "planar" gate `_PLANAR_LOOP_REL_TOL = 1e-9` only catches loops that are exactly planar. With real float32 STL coordinates, a coplanar bowtie deviates about 4e-6 relative from its plane, so it goes to the DP. With SI on (the production default) it is still rejected by the SI gate (probed). With `check_self_intersections=False` it now **closes with 2 overlapping patch pairs**; before this change it always raised. Recommendation: when `check_self_intersections` is False, keep raising for crossing loops, or scale the tolerance to float32 ulp.
- **P3-2:** Chords from a DP patch are not passed to ear-clipping patches built later in the same call; only the order ear-then-DP is guarded. A shared chord would still be caught by `_validate_closed` (duplicate directed edge), so the result fails closed. The cost is a spurious failure instead of a different valid triangulation. The same gap already existed between two ear patches.
- **P3-3 (scope note):** On `real_lower` the DP patch is still not a usable closure for the product. With SI on, closure fails closed. The DONE note itself reports 1476 patch-vs-original intersections for the min-area surface. The fix unblocks only the diagnostic/A-B path (`check_si=False`). The product guide for `real_lower` stays `BLOCKED_FAIL_CLOSED`, with the observed reason "mặt vá lỗ nhỏ … tự cắt". A follow-up WP is needed for an SI-aware fill, for example a Liepa dihedral weight or an SI-constrained DP.
- **P3-4 (performance):** The DP runs O(m²) Python iterations on O(m) vectors. At m=635 the whole `real_lower` close took 4.4 s in `.venv` and 10.3 s under Rosetta (DONE measured 3.2 s for the DP step alone). At the m=1024 guard, expect roughly 3–4× that. A C++/vectorised kernel or a lower guard is worth considering.
- *Out of scope, not counted:* the `real_upper` guide is `BLOCKED_FAIL_CLOSED` on thin body (0.0104 mm < 3.0 mm). This behaviour comes from the base, and the test accepts it.

## 5. Other files
- `ENVIRONMENT.md`: a one-line, accurate description of `IVN_DISABLE_NATIVE_BVH` and `IVN_DISABLE_NATIVE_SELFINT` (fixes #119 P3-1).
- `test_bvh_handle_falls_back_to_single_batch_abi_without_ray_create`: real legacy-ABI shim, rejects an incomplete ABI, snapshot ownership after buffer mutation + `gc.collect`, concurrent batches match the reference bit-for-bit, invalid arguments raise (fixes #120 P3-2). Passes on both runtimes.

Cleanup: `/tmp/s3geom1_audit` (probe, universal dylibs, base tree) deleted. No product code edited; nothing committed.
