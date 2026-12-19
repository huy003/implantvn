# AUDIT — S3-PERF-18 (`ad4f0283`): native C++17 `ivn_selfint` + `ivn_bvh` wired into `ivn/print_model.py`

- Auditor: Claude Opus 5.5 (independent Step 5 session, not the author), 2026-12-20
- Scope: worktree `AUDIT-S3-PERF-18` @ `ad4f0283` vs base `main @ e446b6bd`. 2 files: `ivn/print_model.py` (+207/−237) and `tests/test_s3_perf_18_print_model_native_accel.py` (+241). **0** edits to `tests/contracts/*` or `native/*`.
- **VERDICT: PASS — P0 = 0, P1 = 0, P2 = 0, P3 = 4.** Nothing blocks the merge.
- Verification level: `.venv` (arm64, Py 3.14.6, numpy 2.5.5, scipy 1.18.1) + **PythonSlicer 3.9.10 (Rosetta x86_64, numpy 1.26.4, scipy 1.13.1, VTK)**. Both runs used **`real_lower` AND `real_upper`** (`IMPLANTVN_DEMO_BUNDLE_DIR=…/implantvn/outputs/demo_bundles`, UTF-8 env). Not run on Windows. Not accepted clinically.

## 1. Evidence summary

| Check | Result |
|---|---|
| Universal `libivn_bvh.dylib` + `libivn_selfint.dylib` (arm64+x86_64) built into a temp dir | OK |
| `.venv` pytest `tests/test_*print_model*.py` (incl. the S3-PERF-18 file), `-o addopts=""`, no `-n`, `IVN_*_LIB` = universal libs | **100 passed** (111 s) |
| Same suite with native fully off (`IVN_USE_NATIVE_CPP=0`, libs unset) | **100 passed** (954 s) |
| PythonSlicer 3.9.10 pytest `test_s3_perf_18_print_model_native_accel.py` (universal libs, cached pytest archive on `PYTHONPATH`) | **17 passed** |
| `check_wp_gate.py --wp S3-PERF-18` | **OK** |
| `check_windows_readiness.py --strict` | 371 files, 0 findings |
| `check_portability.py` | 0 violations |

## 2. Independent probes (auditor-written; legacy module = `git show e446b6bd:ivn/print_model.py` loaded side by side)

### 2.1 Unit parity, old vs new (`probe_units.py`): **0 failures** on both arm64 `.venv` and PythonSlicer x86_64

| Target | Cases | Result |
|---|---|---|
| `_boundary_edges` (random soups with self-loops, reversed duplicates, repeated faces; compares the raised exception type too) | 400 | bit-identical |
| `_build_leaf_clusters`, `_build_super_boxes` (g ∈ {1,16,32}), `_build_2d_leaf_clusters` (leaf_size ∈ {1,2,16,32,64}, duplicate centroids, scales 1e-3…1e3) | 60 × 5 | bit-identical (`reduceat` relies on right-first DFS leaf order, which holds; see P3-3) |
| `_min_axial_slab_radial_clearance` (vertices exactly on slab planes, polygons of mixed size) | 300 | exactly equal (`==`) |
| `_min_unsigned_distance_fast`: native vs NumPy (`IVN_DISABLE_NATIVE_BVH=1`) vs legacy; `max_bound_mm` clamp; degenerate face; zero distance; untranslated vs +1000 mm translated | 80 | max \|Δ\| = **1.08e-13 mm** (≤ 1e-12) |
| `_self_intersections_fast(check_patch=True, return_pairs=True)`: native vs forced cKDTree fallback vs legacy vs `self_intersections(backend="numpy")` (rounded coordinates giving coplanar/coincident faces, degenerate faces, duplicate faces, +1000 mm offset, 20–900 faces so both the < 512 and the cKDTree paths run) | 40 | `n_hits` and sorted pair lists identical → **0 false negatives** |
| Same with `check_patch=False` | 40 | identical |
| `cKDTree.sparse_distance_matrix(..., output_type="ndarray")` vs `query_ball_point` (includes zero-distance coincident points; r ∈ {0, 0.05, 0.2}) | 3 | identical pair sets on scipy 1.13.1 and 1.18.1 |

### 2.2 Synthetic end-to-end (`probe_qc.py`)
10 bumpy open "IOS-like" height-field scans (25–60² grids, amplitude 0.5–5 mm, 5 under random SO(3) + (1000, −1000, 1000) mm). Each ran `hollow_print_model(prepare_open_ios=True, smooth 0/1, decimate 0/0.05)` + `evaluate_hollow_print_readiness` with new vs legacy. **0 diffs.** Mesh SHA, `min_wall_mm` repr and the full QC dataclass repr were identical. 3 cases raised the identical `MeshError` in both.

### 2.3 Real cases, arm64 `.venv` (no VTK), wall 1.5 mm, smooth 1, decimate 0.05 (the UI `draft_print_model` path) + readiness QC
For each case, every native-environment config gave **byte-identical** vertices, faces, `min_wall_mm` repr, final SI result and QC dataclass. The configs were: new ON, new with `IVN_DISABLE_NATIVE_SELFINT=1`, new with `_native_min_distance` forced to the NumPy fallback, and **legacy `e446b6bd`**.
- `real_lower`: 431,204 faces, χ = 2, closed manifold, SI = 0, `min_wall_mm` 1.4473091805263048, QC `FAIL ['wall_thickness']`.
- `real_upper`: 446,974 faces, SI = 0, `min_wall_mm` 1.4533545514910813, QC `FAIL ['base_planarity','wall_thickness']`.
- All native off (`IVN_USE_NATIVE_CPP=0`): new == legacy byte-for-byte on both cases. So all the pure-Python refactors keep results exact on real meshes.

### 2.4 Real cases, **Rosetta PythonSlicer 3.9.10 x86_64** (VTK present)

| Case | Config | mesh v/f SHA | QC SHA | `min_wall_mm` | QC failed | model + QC time |
|---|---|---|---|---|---|---|
| real_lower | new native ON | 58b847bc / 9bd985ef | 4d816d90 | 1.4551789900019558 | wall_thickness | 7.69 + 4.67 s |
| real_lower | new, WP natives off (SI off + NumPy min-dist) | same | same | 1.4551789900019556 (Δ 2e-16) | same | 15.84 + 5.37 s |
| real_lower | legacy `e446b6bd` | same | same | 1.4551789900019558 | same | 13.12 + 8.57 s |
| real_upper | new native ON | 16c0a2ed / 6a1674fd | 41c75df0 | 1.4478536422739445 | wall_thickness | 7.41 + 5.50 s |
| real_upper | new, WP natives off | same | same | 1.4478536422739465 (Δ 2e-15) | same | 20.12 + 6.36 s |
| real_upper | legacy | same | same | 1.4478536422739445 | same | 10.94 + 14.30 s |

The meshes, faces and full QC dataclass are byte-identical. `min_wall_mm` with native ON equals legacy bit-for-bit, and differs from NumPy by ≤ 2e-15 mm. Measured total time: legacy → native went **21.7 → 12.4 s (lower)** and **25.2 → 12.9 s (upper)**, about 1.75–1.96×. This agrees with the DONE claims (23.5 → 12.5 s, 27.5 → 14.0 s).

## 3. Line-by-line review notes (the requested focus points)
1. **SI zero false negatives and monkeypatch guard.** The `_DEFAULT_SELF_INTERSECTIONS` identity check still comes first, before any env or native probe (`test_monkeypatch_guard_precedes_native_probe`). The native path goes through `self_intersections(backend="auto")`. If the native witness count overflows its cap, it falls back to the exact NumPy path. Every fallback branch now forces `backend="numpy"` when opted out. The removed `if not n_faces` was dead code, because that case is already handled by `< 512`.
2. **`min_wall_mm` parity and SE(3) invariance.** `_native_min_distance` clamps at `min(2·span, bound)`, and the kernel returns `max_dist` for anything farther. This matches the fallback's `min(true, bound)`. The large-coordinate shift only moves axes with |anchor| > md = 2·span. Every coordinate x then satisfies a/2 ≤ x ≤ 2a, so by Sterbenz's lemma the subtraction is exact. Distances that depend only on differences are therefore bit-identical. The linear-time compaction (`cumsum`) equals `unique(return_inverse)`.
3. **Kill switches and fail-closed.** An explicit `IVN_BVH_LIB` is loaded through `load_bvh_library(lib_path=…)` before anything else. A missing, corrupt or symlinked file raises an error and never falls back. Invalid native output with an explicit lib raises `MeshError`. An explicit `IVN_SELFINT_LIB` is checked by `_probe_selfint_backend`, which raises. `RuntimeError` from a kernel propagates. Tests cover missing, corrupt, symlink and runtime-error cases. While running probes, I also accidentally passed a malformed `IVN_BVH_LIB` and confirmed the error. The disable flags override an explicit lib. This is the same precedence `mesh_offset.resolve_sdf_backend` already uses.
4. **No weakening of QC gates.** The only readiness change is how `base_cand` is built. `down_hit_by_face` is only True above `h_min + 1e-3`, so the removed height branch was redundant. Skipping components that are fully occluded has no side effects. The manifold, Euler, drain and wall gates are unchanged. Equivalence is proven by §2.2–2.4: the QC dataclass is identical.
5. **Other refactors are exact.** These were verified by §2.1/§2.3 and by reasoning:
   - The 3-level ray–slab traversal: per-axis slabs, the same `(lo-o)*inv` expression, and the same parallel handling.
   - `n_super2 > 1` implies `n_super > 64`.
   - Vectorized edge subdivision: same order and fractions, with the midpoint excluded.
   - The opposing-sheet filters are commutative masks. The early AABB filter that was dropped duplicates step 3. Pairs at the query radius boundary cannot survive step 4.
   - Fan batching in the axial slab keeps each polygon's own vertex 0.

## 4. Findings

| ID | Sev | Finding |
|---|---|---|
| P3-1 | P3 | `IVN_DISABLE_NATIVE_SELFINT` is a **new** env var that only `print_model._self_intersections_fast` reads. It is not documented in `ENVIRONMENT.md`. `IVN_DISABLE_NATIVE_BVH` is also undocumented, which predates this WP. Other `self_intersections` callers ignore it. Add one line to the "Công tắc runtime" bullet. |
| P3-2 | P3 | With native ON, the 2nd tuple element (`n_coplanar_overlaps_candidate`) is the native full count. The fallback gives a lower bound (Rosetta real_lower 20,952 vs 816). No caller in `ivn/` uses it (`[1]` usage = 0), so gates are unaffected. Worth one sentence in the docstring. |
| P3-3 | P3 | `_build_leaf_clusters` / `_build_2d_leaf_clusters` now rely on the implicit invariant that the right child is visited first in DFS, so leaves come out with strictly decreasing offsets (`reduceat` + `[::-1]`). Reordering the stack would silently produce wrong leaf boxes. Suggest an `assert` or a sorted-starts check. Comments document it today. |
| P3-4 | P3 (pre-existing, out of scope) | On arm64 `.venv`, `IVN_USE_NATIVE_CPP=0` changes the hollow mesh bytes on both real cases (real_lower surface area 13139.773 vs 13139.725 mm²). This happens **identically in legacy `e446b6bd`**. It comes from the other native kernels (e.g. the S3-PERF-15 SDF grid), not this WP. Lead FYI for any "native ON == OFF byte-identical" claims that use the global switch. |

## 5. Reproduction (temp artifacts removed after the audit)
- Libs: `python native/ivn_bvh/build_bvh.py --arch universal --out-dir $T` and `python native/ivn_selfint/build_selfint.py --arch universal --out-dir $T`
- Probes, written by the auditor and not committed:
  - `probe_units.py`: §2.1
  - `probe_qc.py`: §2.2
  - `probe_real.py <case> new|old <out>`: §2.3/2.4. Configs: native ON, `IVN_DISABLE_NATIVE_SELFINT=1`, NumPy min-distance monkeypatch, `IVN_USE_NATIVE_CPP=0`.
