# AUDIT — Wave 22 Slice A (`#192 REAL-CASE-PRINT-PERF` + `#191 P2-1`)

- Target Commit SHA: 536149b8a5c84e31e9255bc3db33c6aa6745427c
- Base Main SHA: f265d7be
- Auditor: Claude Opus 5.5 High (max5x)
- Implementer under audit: Gemini 4 Neon High (`gultra3`)
- Date: 2026-12-18
- VERDICT: PASS
- Findings Summary: P0=0, P1=0, P2=2, P3=3

**What PASS means here:** the code reproduces the `main` results exactly for A1–A4, and A5 is correct. I found no P0 or P1 defect.

**Merge condition:** the real-case PythonSlicer runtime and old-vs-new equality on `real_lower`/`real_upper` were **not** completed by this audit (see P2-1). Lead must obtain that evidence before merging under the "synthetic ≠ real case" rule.

## 0. Scope and method

`git diff main..HEAD` touches exactly 3 files:
- `ivn/print_model.py` (+463/−37)
- `slicer/ImplantVN/ImplantVNLib/logic/multi_implant_step.py` (1 line)
- `tests/test_v2_192_print_readiness_perf.py` (new)

Nothing changed in `tests/contracts/`, and no QC, PHI, F06 or ReviewGraph gate was touched.

I read every hunk line by line against the Step 2 baseline (`wave22_opus_review.md`, items A-1 to A-6). All probes ran in memory from `/tmp` (since deleted), and the worktree stays clean apart from this file.

## 1. A-1 — A4 outer-mesh `-n_hat` batched BVH (`_rays_hit_mesh_any_bvh`, `print_model.py:1771–1942`)

| Requirement | Evidence | Result |
|---|---|---|
| Leaf pad ≥ 1e-6 mm, not 1e-9 | `:1816` `eff_pad = max(leaf_pad, 4·_BARY_EPS·max_span)`; the call at `:3705` passes `leaf_pad=1e-6`. This is stricter than required: the barycentric overshoot of the region `u,v ≥ −ε, u+v ≤ 1+ε` is ≤ 2ε·span per axis, so 4ε·span covers it and the 1e-6 floor dominates. | OK |
| Loose slab test, no `global_min_t` cull | Super-box `:1862` and leaf `:1887` (and the no-super branch) all use `t_exit >= max(t_enter, 0.0)`. | OK |
| Identical Möller–Trumbore arithmetic | `e1 = v1−v0`, `e2 = v2−v0`; `pvec = cross(d, e2)`; `det` via einsum; `abs(det) > 1e-15`; `inv_det = 1/det`. The u, v and t formulas, the `±_BARY_EPS` bounds and `isfinite(t) & (t > t_min)` (`:1938`) match `_ray_hits_mesh_all` `:1985–2014` operation for operation. Hit = any valid, with no self-skip. `_ray_hits_mesh_all` returns a non-empty list iff some row is valid, because dedup never removes the first hit. | OK |
| BVH built once per `f_outer`; mask only for elevated `raw_cand` | `:3701–3707`: `elev_cand_idx = raw_cand[face_cent_h > h_min_model + 1e-3]`, computed in one call. Both loops iterate `raw_cand` / `comp_global ⊂ raw_cand`, so every lookup lands on a precomputed entry. | OK |
| Only the two boolean calls replaced | `:3716` and `:3782`. `down_hits`/`up_hits` at `:3760/3762` are untouched, and the `kept` order is unchanged. | OK |
| A1 leaf pad stays 1e-9 | `_build_leaf_clusters` default `pad=1e-9` (`:1707`). The A1 and A2 call sites `:2094` and `:2482` pass no pad. | OK |

**Numerical robustness argument.** For grazing rays the MT position error scales as `eps·|tvec| / sinθ` ≈ 1e-14 / sinθ. Over the same span the ray stays inside a ±1e-6 padded slab for a length of ≈ 1e-6 / sinθ. Both scale with 1/sinθ, so the margin is about 1e8 at any angle.

On axes with `|d_i| ≤ 1e-15` (the parallel test), the ray drifts at most `t·1e-15` ≈ 1e-12 mm, far below the pad. NaN origins and NaN directions give "no candidate" in the BVH and "no valid hit" in brute force.

**Adversarial probe** (`.venv`, numpy 2.5.5 / scipy 1.18.1): `_rays_hit_mesh_any_bvh` against the brute `bool(_ray_hits_mesh_all(...))` per ray, **6 289 rays, 0 mismatches**:

| Case | Rays | Mismatches |
|---|---|---|
| 25 mm flat-base 2-triangle quad + 3 200-face clutter (forces `n_super > 1`): edge, diagonal and corner overshoot offsets ±1e-14…1e-7 mm, plus `±0.0` | 410 | 0 |
| Same, with direction `(−0.0, −0.0, −1)` | 410 | 0 |
| Same, with components `±1e-16` | 410 | 0 |
| Same, with components `1e-15` / `1.0000001e-15` (the parallel threshold) | 410 | 0 |
| Grazing rays at θ = 1e-3, 1e-6, 1e-9, 1e-12, 1e-14 rad | 5 × 200 | 0 |
| NaN direction | 20 | 0 |
| NaN in a third of the origins | 20 | 0 |
| Random ellipsoid hull under 6 random SE(3) poses (3 of them translated up to ±1000 mm); origins at centroids + noise, at exact vertices and at exact edge midpoints | 6 × 600 | 0 |
| Flat base translated by (1000, −1000, 1000) mm, rays aimed exactly at vertices and edges | 9 | 0 |

## 2. A-2 — A1 two-level AABB super-box prefilter (`_build_super_boxes` `:1742`; use at `:2142–2200`)

- **Super-box construction.** Super-boxes are the min/max over the **already padded** `leaf_min`/`leaf_max` of 32 consecutive DFS leaves (`:1753–1766`).
- **Identical predicate.** The super-box test (`:2155`) and the leaf test (`:2182`) are both `(t_exit >= max(t_enter, _RAY_HIT_EPS_MM)) & (t_enter < global_min_t + 1e-6)`. The fallback when `n_super ≤ 1` (`:2196`) is the original code verbatim. `batch_size = 256` is preserved.
- **Monotonicity proof.**
  - `super_min ≤ leaf_min` and `super_max ≥ leaf_max` hold exactly, because they are min/max of the same floats.
  - Subtracting `ro` and multiplying by the same `inv_d` are monotone under round-to-nearest. So per axis, `min(st1, st2) ≤ min(lt1, lt2)` and `max(st1, st2) ≥ max(lt1, lt2)` for either sign of `inv_d`.
  - On a parallel axis, `inside_par(leaf) ⇒ inside_par(super)`.
  - For a NaN `rd` component, `inv_d = inf` and the axis is treated as non-parallel. A leaf passes only if `leaf_min < ro < leaf_max` strictly, which forces `super_min < ro < super_max`. The super-box result is then ±inf, not NaN, so the super-box also passes.
  - `|rd| > 1e-15` bounds `|inv_d| ≤ 1e15`, which rules out overflow or `0·inf` on finite axes at ~1000 mm coordinates.
  - Hence leaf passes ⇒ super passes.
- **Pair order is also bitwise identical.** The candidates are expanded in row-major order of `(ray, super)` and then in ascending leaf order. That reproduces `np.nonzero(hit_leaf)` row-major `(ray, leaf)` order exactly, so even the downstream summation order is unchanged.

## 3. A-3 — A2 per-leaf scalar-`r` KD + CSR `sample → leaves` (`:2490–2526`, use at `:2554–2567`)

- **Candidate generation.** For each leaf there is one scalar `query_ball_point(leaf_centers[li], ub + leaf_radii[li] + 1e-6, return_sorted=False)` call (`:2493–2504`). No array-`r` query is used. This was checked on PythonSlicer 3.9.10 / scipy 1.13.1, where a scalar query with `return_sorted=False` returns a `list`.
- **Immediate pruning.** Candidates are pruned right away with the exact box distance `d2_l < ub²` (`:2509`). The `dx_l`/`d2_l` expression is identical to the in-loop one (`:2564–2566`), so the precomputed `d2` equals the loop `d2` bitwise.
- **Superset argument.**
  - Each leaf box lies inside `Ball(center, half-diagonal)`, and the `+1e-6` margin absorbs rounding.
  - `best_d ≤ upper_bound_mm` gives `r2 ≤ ub2`.
  - So the set after the unchanged `ok_l = d2_l < r2` filter equals `{l : boxd2 < best_d²}`, exactly as in `main`.
- **Order.** The old multi-point `query_ball_point` (`return_sorted=None`) returns ascending leaf ids per sample. The new mergesort-stable CSR built from an ascending-`li` loop also gives ascending leaf ids per sample. The order is identical, so the non-stable `argsort(d_arr)` sees the same input.
- **Unchanged code.** The dynamic `best_d` pruning, steps 1–4 and the `vert_to_faces` Python dot products are untouched (not vectorized).
  - `vert_to_faces` is now built lazily only when the batch contains a vertex sample (`:2664`).
  - That is safe because it is read only under `isv_b[pl]` (`:2756–2763`) and persists across batches.

## 4. A-4 — A3 in-batch `csgraph.dijkstra` detour prefilter (`:2652–2783`)

**Source and target sets.** `src_mat = sv_b[p_local]` drops `-1` through `valid_src`:
- vertex samples have 1 vertex;
- edge-midpoint and subdivision samples `[u, w, −1]` have 2;
- centroid samples have 3.

`tgt_mat = f_o[tri_ord]` holds the 3 target vertices. `d_pair` is the min over all slots × 3 targets (`:2712–2741`), which is exactly `_surface_within_detour_cutoff`'s `min_{s∈S, t∈T}`.

**Graph construction.**
- Self-loops are removed (`ue_u != ue_w`, `:2653`).
- Zero-length edges are kept via `np.maximum(ue_len, tiny)` (`:2656`).
- The graph is built symmetrically and only once.

**Duplicate-edge trap (`csr_matrix` sums duplicates).** It cannot trigger here:
- `ue_u`/`ue_w` are taken from `first_idx` of the mergesorted unique `(lo, hi)` key (`:2397–2410`), so each undirected edge appears once with `lo ≤ hi`. Removing `lo == hi` leaves `lo < hi`.
- The `(gu, gw) ∪ (gw, gu)` stacking therefore has no duplicate coordinates.
- Probe: after `sum_duplicates()`, `nnz == 2 × #unique non-self edges` (6480 = 6480) and `max|G − Gᵀ| = 0`.

**Tiny weights survive in both SciPy versions.**
- scipy 1.18.1 (`.venv`) and 1.13.1 (PythonSlicer): a `tiny` edge gives distance `2.2e-308` and the path is connected.
- An explicit `0.0` would also have worked here (sparse explicit zeros are kept as edges), but `tiny` removes any version dependence.
- `limit` semantics are confirmed in both versions: distances beyond the limit come back as `inf`.

**Classification against the A\* routine.**
- `D ≤ 3d − 1e-9` → reject; `D > 3d + 1e-9` → keep; otherwise (the band) the original `_surface_within_detour_cutoff` runs, with `adj` built lazily (`:2744–2779`).
- `min_only` is never used.
- Chunks have `≤ min(256, 16e6 / |V|)` rows, i.e. ≤ 128 MB of float64 per chunk.
- The batch order, the `d_val >= best_d − 1e-9` break (`:2752`) and the `continue` position are unchanged, so no global replay is needed.

**Edge cases.**
- `d_arr` is guaranteed finite, `> 1e-6` and non-empty by `ok_d` (`:2629`) and the `ok_dir` early `continue`. So `dmax` and `d_limit` are finite, and NaN, inf or 0 values of `d_val` cannot reach the prefilter.
- If `S ∩ T ≠ ∅`, then `D = 0 ≤ 3d − 1e-9` (since `3d ≥ 3e-6`) → reject, matching A\*'s shortcut `True`. Such pairs are in any case removed earlier by the step-1 `non_adj` filter.
- A disconnected target gives `inf` → keep (A\* returns `False`).
- NaN weights (non-finite vertices) cannot produce a smaller `D`, and a NaN `D` falls into the tie band and goes to the exact fallback.

**V_reach subgraph** (`|V| > 4096`, `:2690–2738`):
- `vr` is the sorted union of Euclidean balls of radius `3·dmax + 1e-6` around the chunk's sources. Any path of length ≤ `d_limit = 3·dmax + 2e-9` stays inside its source's ball, so distances ≤ limit are exact, and every other distance is ≥ the true distance (hence also beyond the limit, giving "keep").
- Each source lies in its own ball, so the `searchsorted` mapping of sources is exact.
- Targets outside `vr` are masked to `inf`. Out-of-range indices are clamped, so a mismatched index cannot be read.

**Probe:** A\* versus the Dijkstra three-way classification on a V-notch mesh.
- 3 000 random `(S, T)` with |S| = 1–3. Cutoffs at `D`, `D ± 5e-10`, `D ± 1e-9`, `D ± 1e-8`, `D·(1 ± 1e-6)` and `nextafter(D, ±∞)`.
- 33 000 checks: 18 028 fell in the band (exact fallback), and **0 disagreements for any cutoff ≥ 0**.
- The only 14 disagreements were artificial inputs with a negative cutoff (`D = 0`, shared vertex, `cut = −1e-8`), where A\* short-circuits to `True`. These are unreachable in production, because the cutoff is `3·d_val ≥ 3e-6` and shared-vertex pairs are excluded by `non_adj`.

## 5. A-5 — `#191 P2-1` (`multi_implant_step.py:53`)

- The regex is `\A[A-Za-z0-9][A-Za-z0-9_.-]{0,63}\Z`, used with `.match()` at `:140` and `:144`.
- On PythonSlicer 3.9.10:
  - accepted: `bsr_observed`, and 64 characters;
  - rejected: `bsr_observed\n`, `\nbsr`, 65 characters, `_x`, and `bsr observed`.
- Error messages are the fixed strings `"preset_id: expected clean ASCII str"` and `"preset_source: expected clean ASCII str"`, so the raw value is never echoed.
- The test file covers 3 parametrized cases.

## 6. Governance, Py3.9 and test integrity

- **Py3.9.** `ast.parse(feature_version=(3, 9))` and `compile` both succeed on PythonSlicer 3.9.10 for all 3 changed files.
- **Frozen baselines.** These were compared by AST against `git show main:ivn/print_model.py` (f265d7be), normalising the `pm.` prefix and docstrings.
  - `_old_opposing_sheet_min_distance` is **identical** to `main`.
  - `_old_single_component_min_wall_thickness` differs only benignly:
    - it drops the unused `orig_id_o = order` (twice);
    - it adds a keyword `run_sheet_stage=True` that guards a call to the **frozen** sheet function.
  - The algorithm is otherwise identical, so there is no hidden divergence.
  - `_old_a4_downward_hits` wraps the unchanged `pm._ray_hits_mesh_all`, which the diff does not touch.
- **Targeted tests:**
  `/Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/pytest -q -o addopts="" tests/test_v2_192_print_readiness_perf.py tests/test_v2_191_wire_bridge_qc.py tests/test_v2_190_wire_print_readiness.py` → **60 passed in 168.21 s**.
- **Broader regression run.** This covered 12 other test files importing `print_model` / `multi_implant_step`: v2_103, 169, 37, 45, 47, 53, 60, 68, 80, 90, 91 and wave20_p2. It was **cut off by the session timeout at about 37 %: 305 passed, 0 failed, 0 errors** up to that point. **Not a complete run.**

## 7. Findings

**P2-1 — Real-case verification incomplete (evidence gap, not a code defect).**
- My PythonSlicer run of `hollow_print_model` on `real_lower`/`real_upper`, followed by old (`main`) versus new `evaluate_hollow_print_readiness` (full QC record equality plus timing), was killed by the session timeout before printing any result.
- My synthetic old-versus-new probe of A1–A3 across 13 extra meshes (ellipsoid, thin plate, coincident-vertex V-notch, ±1000 mm SE(3) variants) was killed the same way.
- So exactness is established by proof, by the A4 and detour probes above, and by the 5 old-vs-new `==` fixtures in the test file, but **not on the real arches**.
- The 10–15 s per arch target from `#192` is **unverified by this audit**.
- **Required before merge:** run `PythonSlicer scripts/slicer_prosthetic_print_check.py` on `real_lower`/`real_upper` with `LANG/LC_ALL=en_US.UTF-8 PYTHONUTF8=1`, record the timings, and ideally record an old-versus-new QC record diff.

**P2-2 — A1 leaf pad 1e-9 left in place (pre-existing, kept by design).**
- `_single_component_min_wall_thickness` still uses `pad=1e-9` (`:2094`). That is smaller than the `_BARY_EPS` overshoot on long edges, the same defect A-1 fixed for A4.
- It was kept intentionally to stay bit-equal with `main`, as the Step 2 review mandated.
- Log it as a follow-up: tightening it is a behaviour change and needs its own WP.

**P3-1 — A2 precompute memory grows with `upper_bound_mm`.**
- The CSR holds all `(sample, leaf)` pairs within the *initial* `upper_bound_mm`. `main` only built them per 512-sample batch, with a shrinking `best_d`.
- Measured on a solid 20 mm cube (F = 10 800, `ub = 20`): peak RSS **2.91 GiB new versus 2.52 GiB old (+15 %)**, and runtime about equal (164 s vs 156 s, measured under concurrent load).
- This is harmless for hollow shells (ub ≈ wall), but large solid models with big `ub` pay extra memory. Consider capping by chunking leaves.

**P3-2 — Test coverage gaps.**
- `test_se3_1000mm_translation_and_rotation_invariance` checks new-versus-new invariance only, not old versus new.
- The end-to-end `evaluate_hollow_print_readiness` slab check asserts expected values rather than old-versus-new equality.
- The `is_hollow=True` interior-ceiling path (`:3782`) has no old-versus-new fixture. Its exactness rests on the identical-mask argument in §1.

**P3-3 — Stale provenance label.** The test docstrings say the baselines are "verbatim from main @ 4b9836ff", while the audited base is `f265d7be`. AST comparison shows the functions are identical on f265d7be, so this is cosmetic only.

## 8. Scope note

- The real-case `real_lower` bottleneck in `self_intersections` — coplanar `Fraction` exact arithmetic in `ivn/mesh_selfint.py` — is **not part of `#192`**. It is tracked for Wave 23 `#194`.
- This audit makes no claim about its runtime.
- Verification level reached: synthetic plus in-memory probes, on `.venv` and on PythonSlicer 3.9.10 for API semantics only. Not real-case, not Windows, not clinically accepted.
