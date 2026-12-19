# AUDIT — S3-PERF-8-PRINT-HOLLOW-SPEEDUP @ a4ed8302

- **Auditor:** Claude Opus 5.5 (independent cross-ecosystem Step-5 auditor, max5x), 2026-12-19
- **Target:** `a4ed8302ddc8aab27177bdabe21d60731da6fd3d` (base `95853c4b`)
- **Mode:** read-only on source/tests; only this file written; not committed.

## VERDICT: **PASS** — P0 = 0 · P1 = 0 · P2 = 0 · P3 = 3

---

## 1. Scope / hygiene gates

| Check | Result |
|---|---|
| `git rev-parse HEAD` | `a4ed8302ddc8aab27177bdabe21d60731da6fd3d` ✅ |
| Files changed vs `95853c4b` | exactly 2: `ivn/print_model.py` (+1873/−268 net hunks), `tests/test_s3_perf_8_print_hollow_speedup.py` (+608) ✅ |
| `tests/contracts/*` / tracked binaries touched | none ✅ |
| Py3.9 AST (`ast.parse(..., feature_version=(3,9))`) both files | OK ✅ |
| Bare `except:` | none (only `except (_bvh_native.BVHUnavailableError, OSError)`) ✅ |
| Working tree after audit | clean except this report ✅ (native lib built in `/tmp`, base tree archived to `/tmp`) |

## 2. Commands run (exact)

```
PYTHONPATH="/Users/dinhphuhuy/Desktop/implant:/Users/dinhphuhuy/Desktop/implant/slicer/ImplantVN:/Users/dinhphuhuy/Desktop/implant/scripts" \
  .venv/bin/pytest -o addopts='' -q tests/test_s3_perf_8_print_hollow_speedup.py \
  tests/test_v2_37_print_model_prosthetic.py tests/test_v2_190_wire_print_readiness.py
  -> 52 passed in 60.26s (no -n auto, 0 skipped; native-BVH fixture compiled)
.venv/bin/python scripts/check_portability.py            -> OK: 0 portability violations found (exit 0)
.venv/bin/python scripts/check_windows_readiness.py --strict -> 347 files, 0 findings (strict) (exit 0)
```

## 3. Independent probes (auditor-written, outside repo, `/tmp/s3p8_probe/`)

### 3.1 `_self_intersections_fast` vs `ivn.mesh_selfint.self_intersections(check_patch=True)`
Compared `n_hits` **and** canonical pair sets (FN = ref−fast, FP = fast−ref).

| Family | Cases | FN | FP |
|---|---|---|---|
| ≥800-face non-convex sphere + planted defect: piercing sliver, near-coplanar duplicate (normal offset 1e-16…1e-6), exact coplanar overlap, vertex fold-through, grazing tangent sliver, shared-vertex near-coplanar flap, shared-edge near-coplanar fold-back, unwelded coincident duplicate face — each raw **and** random rotation + (1500,−1500,1500) mm | 80 | 0 | 0 |
| 1500-triangle random soups (normal + sliver aspect ≈1e7), raw + SE(3)@1500 mm | 12 | 0 | 0 |
| Crossing slivers in parallel tilted planes @1500 mm, width 1e-9…1e-5, gap 1e-13…1e-7 (exercises `_near_coplanar_shared` ULP-tolerance amplification where 3D gap ≫ broadphase pad) | 30 | 0 | 0 |

Static reasoning confirmed: `_tri_tri` ignores `eps` (exact predicates), so true hits are distance-0 or near-coplanar; the circumsphere broadphase satisfies `|c_a−c_b| ≤ r_a+r_b+d`, and the remaining AABB-eps filter is identical to the reference. Stage-A plane clearance reuses the reference `ob` error bound and a dominating `sens_ub ≥ sens` (`|a×b|₁ ≤ 6·max|a|·max|b|`), so every "safe" skip implies the exact reference verdict. Shared-edge/vertex 2D wedge separations are correct (closed half-plane argument). Degenerate, duplicate-index, uncertain-normal and coincident-coordinate rows fall through to the verbatim reference narrowphase. A targeted 6 000-sample search for tip-to-tip near-collinear sliver pairs (the only geometry where the circumsphere bound is tight) produced no reference hit at all. The monkeypatch guard (`self_intersections is not _DEFAULT_SELF_INTERSECTIONS`) and the `<512`-face / outlier-heavy fallbacks delegate verbatim. The second tuple element (`n_coplanar_overlaps_candidate`) is consumed nowhere (all 10 call sites use `[0]` / pairs only).

### 3.2 `_min_unsigned_distance_fast` vs brute-force exact point-triangle minimum
24 meshes (rotated, ±1500 mm offsets, 30 mm sliver faces, far unused vertices, on-surface queries) × {native BVH, NumPy fallback} × `max_bound_mm` ∈ {None, 0.5·ref, 2·ref} = 144 cases each path.

- **NumPy fallback** (`bvh_available` forced False): 0 deviation (bit-exact vs brute).
- **Native C++ BVH** (`native/ivn_bvh/build_bvh.py` built into `/tmp`): max overestimate +1e-22 mm absolute (near-zero on-surface target, i.e. sub-ULP); max underestimate −1.4e-13 mm at 1500 mm coordinates (≤1 ULP, conservative direction). **Never overestimates the wall distance beyond float noise.**
- Fallback ladder: bad `knn`, empty/malformed/non-finite/out-of-range inputs → legacy `mesh_offset.min_unsigned_distance_to_mesh` (same exceptions, `+inf` on empty). `max_bound_mm` only lowers the result to `min(true, bound)`, and every caller folds it into `min(...)`, so the semantics are unchanged. Legacy `min_unsigned_distance_to_mesh` also matched brute-force on all 24 meshes.

### 3.3 `_RayAndSliceIndex` vs legacy exact helpers
12 closed non-convex meshes (400–1500 faces, perturbation up to 0.45, random tilted `n_hat` plus axis-aligned, ±1500 mm) × 360 queries (random, vertex-adjacent ×0.999, on-surface ×(1+1e-9)):
- `winding_number_point` (`<0.5` verdict) vs `_winding_number_point` (van Oosterom–Strackee)
- `point_in_closed_2d_cavity_loop` vs `_point_in_closed_2d_cavity_loop`
- `ray_hits_axis(±1)` vs `_ray_hits_mesh_all` (t, face id, dot sign)
- `rays_hit_any_neg_n` vs `_rays_hit_mesh_any_bvh` (+ all face centroids)

→ **4 320 queries, 0 mismatches.** A two-shell hollow (outer + inverted inner, tilted, @1500 mm) gave 1 200 slice/winding checks with 0 mismatches.
Static: the XY pad (`≥ max(1e-6, 4e-6·span)`) is a superset of the legacy `max(1e-6, 4·_BARY_EPS·span)`. The Z-bucket bin mapping is monotone, so it covers every straddling triangle, and overflow triangles are always appended. The near-plane fallback (`64·eps·coord_scale`) covers the `v·n − p·n` vs `(v−p)·n` rounding difference. Cycle tracing is order-independent on a verified 2-manifold (each edge key has exactly one outgoing segment). Tiny-list `argsort` (insertion sort, stable) plus ascending `cand.sort()` keep tie order identical. Accel is built only on `f_outer` (verified closed component), and with `f_inner is None` the `f_outer` face set equals `f`.

### 3.4 `_face_components_for_subset` (CSR `connected_components`)
30 random face subsets vs the legacy DFS: identical component partition, identical component order, and identical first face per component (`sub_in[0,0]` representative point is preserved). 0 mismatches.

### 3.5 End-to-end A/B: `evaluate_hollow_print_readiness` base `95853c4b` vs head `a4ed8302`
32 configurations: subdivided boxes with inner cavities (hollow / thin 0.7 mm wall / off-centre cavity), solid, no-drain, drain + mount specs, and SE(3) rotation + (1500,−1500,1499) mm. The outcome mix was 14 PASS and 18 FAIL/exception verdicts. **All 32 result dataclasses are identical (floats rounded to 1e-9), including the FAIL statuses and exception messages.**
Unchanged logic was also reviewed: the `_single_component_min_wall_thickness` restructure (2-level super-boxes, seeded `global_min_t`; the pruning `t_enter < t_cut` is sound because only hits ≥ t_cut are pruned, so the min is order-independent) and the `_opposing_sheet_min_distance` centroid-tree path (small: `best_d + r_cut`; big: precomputed with `upper_bound_mm ≥ best_d`; same downstream filters; Dijkstra `limit = 3·dmax` per batch still ≥ 3·d for every pair).

## 4. Findings

| ID | Sev | Location | Finding |
|---|---|---|---|
| P3-1 | P3 | `ivn/print_model.py` `_self_intersections_broadphase_ckdtree` docstring | The rationale "padding 2·eps covers √3·eps diagonal AABB separation" is not the real safety argument. Circumsphere culling *does* drop some AABB-eps-overlapping pairs that the reference examines. Soundness actually rests on (a) `_tri_tri` being exact (eps unused) and (b) near-coplanar hits at 3D gap > pad requiring crossing slivers, whose circumspheres overlap deeply. No formal bound is written down for (b). Empirically 0 FN, including adversarial crossing slivers up to 1e-7 mm gap. Recommend rewording the docstring and pinning the crossing-sliver family as a regression test. |
| P3-2 | P3 | `_RayAndSliceIndex.winding_number_point` | The 1e-6 barycentric / 1e-5 t margins are fixed, not error-certified. For near-vertical faces with `|det|` just above `1e-10·|e1||e2|` and a query far along the axis, float error in `u` can exceed 1e-6. That corresponds to a sub-ULP lateral position, so it is ULP-level only, the same class as the legacy Möller helpers. No reproduction in 5 520 queries. |
| P3-3 | P3 | `_self_intersections_fast` return tuple `[1]` | `n_coplanar_overlaps_candidate` is now a documented lower bound and no longer equals the reference. There is no consumer today; a future caller must not rely on it. Consider returning the reference semantics or renaming in a later WP. |

No P0/P1/P2. No fail-open path was found. Every uncertain, degenerate, non-finite or outlier-heavy branch delegates verbatim to the exact reference implementation, or keeps the conservative (smaller) distance.

## 5. Not verified by this audit (open items for Lead)
- **Real-case wall clock** (`print_hollow_qc` 78–95 s → claimed speedup) on `real_lower`/`real_upper` via `scripts/doctor_qa_e2e.py` / PythonSlicer was **not** re-measured here. The synthetic A/B on small boxes showed equal results and similar time (23.6 s vs 22.7 s total, dominated by unchanged code). The Lead should record the real-case timing before merge (synthetic ≠ PythonSlicer real ≠ Windows ≠ clinical).
- Windows execution and the native BVH on Windows were not run. Portability and Windows-readiness static gates are clean.
