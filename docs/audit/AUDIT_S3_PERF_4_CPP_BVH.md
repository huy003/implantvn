# AUDIT — S3-PERF-4: Zero-Dependency C++17 `ctypes` Exact AABB-BVH Unsigned Distance Kernel

| Field | Value |
|---|---|
| Audited SHA | `0043f9b124725f49c12fc57801d56701db5824cd` (`0043f9b1`, branch `team/S3-PERF-4-CPP-BVH`) |
| Base | `0f42418e` (`main`) |
| Auditor | Claude Opus 5.5 High · max5x (an independent auditor from a different vendor than the implementer, Gemini Helium XHigh) |
| Date | 2026-12-19 |
| Host | macOS arm64, Apple clang 21.0.0, `.venv` Python 3.14.6 + NumPy/SciPy |
| **VERDICT** | **PASS** |
| Counts | **P0: 0 \| P1: 0 \| P2: 1 \| P3: 5** |

Verification level: synthetic/analytic probes, exact-rational probes, and the in-test `real_upper` 500k-query microbenchmark (it ran and was not skipped) on macOS arm64. **Not** run on Windows (MSVC/MinGW): I reviewed Windows compatibility by reading the code only. **Not** wired into any `PythonSlicer` pipeline path. Not clinically accepted.

---

## 1. Exact SHA and scope

- `git rev-parse HEAD` = `0043f9b1…`. The worktree is clean.
- `git diff --name-status 0f42418e..HEAD` shows **exactly 4 added files** and nothing modified:
  `ivn/_bvh_native.py` (325), `native/ivn_bvh/build_bvh.py` (311), `native/ivn_bvh/ivn_bvh.cpp` (1045), `tests/test_s3_perf_4_bvh_native.py` (821).
- **Zero compiled binaries tracked.** `git ls-files | grep -E '\.(dylib|so|dll|o|obj|lib|exe)$'` returns nothing. The builder writes to `tempfile.gettempdir()/ivn_bvh` by default.
- **Python 3.9 AST:** `ast.parse(..., feature_version=(3,9))` passes on all 3 `.py` files. There are 0 bare `except:` handlers and 0 imports of `qt`/`PyQt`/`PySide`/`slicer`/`vtk`. `_bvh_native.py` depends only on the stdlib and NumPy.
- The native library exports exactly one dynamic symbol: `_ivn_bvh_batch_unsigned_distance` (`-fvisibility=hidden`).

## 2. C++17 and ABI safety (line-by-line review of `ivn_bvh.cpp`)

| Check | Result |
|---|---|
| Strict compile: `clang++ -std=c++17 -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow -Wdouble-promotion -Werror` | **Clean.** This is stricter than the flags the builder uses. |
| GCC-only extensions | None. Uses only `<cmath>`/`<thread>`/`<vector>`/`<algorithm>`. `__attribute__((visibility))` appears only on the non-`_WIN32` branch. `_WIN32` (MSVC + MinGW) → `__declspec(dllexport)` on the `extern "C"` entry point. |
| Over-aligned `alignas(64) BvhNode` in `std::vector` | C++17 aligned `new` is required. The builder pins `-mmacosx-version-min=11.0` (≥ 10.13 is needed) and MSVC `/std:c++17` (`/Zc:alignedNew` is on by default). OK. |
| `n_faces*3` / `n_queries*3` / `n_vertices*3` overflow | Guarded: `n_faces ≤ 2^30` (rc 7) and each count `≤ SIZE_MAX/3` before the `size_t` multiply. Indexing uses `size_t`. The node count (`≤ 2n`) is checked against `UINT32_MAX-2` and throws, which is caught and returned as rc 8. |
| Face index OOB | Every index is checked in C (`idx<0 \|\| idx>=n_vertices` → rc 5) **before** `build_bvh` dereferences it. I confirmed this through the raw ABI: OOB → 5, negative → 5. |
| Fixed stack `StackItem[128]` | The split is always a strict median by count (`mid = start + count/2`, `nth_element` with an index tie-break), so the tree is balanced by construction. Depth is ≤ ⌈log2(2^30/4)⌉+1 ≈ 29, so traversal stack use is ≤ depth+1 ≪ 128. There is no data-dependent skew. |
| Coincident centroids / infinite split | Not possible. The split is by count, not by spatial position. Probe: 200 000 identical triangles → rc 0, correct distances (1.0 and √65.5 = 8.0932070281193234). 20 000 coincident triangles take 2 ms. |
| Ericson RTCD 5.1.5 | Vertex/edge regions follow Ericson's d1..d6 / va,vb,vc tests. The face region returns the plane distance `|ap·n|/|n|`, which equals the distance to the projection and avoids barycentric reconstruction cancellation. A sign guard re-evaluates near-zero `va/vb/vc` with an exact cross product. |
| Degenerate triangles never skipped | `n2 ≤ (64ε·max_edge²)²` → `min_edge_dist_sq` (the minimum over the 3 segments). A segment with `len2 = 0` → point distance. Point triangles, collinear triangles and repeated-vertex triangles all return correct distances (see §3). |
| Extreme IEEE range | A `scalbn` power-of-two rescaling fallback (`point_triangle_dist_safe`/`query_range_safe`) is used when coordinates are outside [1e-60, 1e60] or `max_dist` is outside [1e-150, 1e150]. The rescaling is exact, so there is no overflow or underflow. |
| Determinism | `std::thread` partitions only the **independent query index range**. Each query runs the identical sequential code and writes only `out_dist[q]`. There is no cross-thread reduction, so results are bit-identical regardless of `n_threads`. TSan is clean. |
| Thread lifetime / exceptions | `ThreadJoinGuard` is declared after `workers` and inside the `try` that owns `nodes`/`tris`. It joins every thread before the BVH buffers are freed, even if `emplace_back` throws. `catch(...)` → rc 8, so no C++ exception crosses the `extern "C"` boundary. |
| UB sanitizers | My own driver (not the WP's test) linked with `-fsanitize=address,undefined -fno-sanitize-recover=all` ran random meshes at scales {1, 1e-300, 1e300, 1e-170, 4.9e-324 (DBL_TRUE_MIN), 1e-60} with degenerate and coincident blocks, thread counts 1/13/0, and the 200k-identical-face mesh. **No ASan/UBSan reports.** Determinism under memcmp held at 1 vs 13 threads for every scale. (The one `rc=3` in that run is my driver passing `max_dist = 0.5·4.9e-324 = 0`, which was correctly rejected.) |

## 3. Independent verification (`.venv`)

### 3.1 WP test suite
```
PYTHONPATH="$PWD" ../../implantvn/.venv/bin/python -m pytest -o addopts="" -q -rs tests/test_s3_perf_4_bvh_native.py
11 passed in 8.46s   (0 skipped — macOS universal lipo build and real_upper 500k microbench both ran)
```
The suite asserts `≤ 1e-12` against `ivn.mesh_offset.unsigned_distance_to_mesh` for Voronoi regions, a random soup, a box, a sphere, SE(3) transforms, and degenerate cases, plus `uint64` bitwise thread determinism.

### 3.2 Auditor's own probes (separate scripts in `/tmp`; library built independently from `0043f9b1`)

| Probe | Result |
|---|---|
| **Exact-rational reference** (`fractions.Fraction`, exact closest point): 3000 triangles at scales 1e-3 … 1e4 with 1/5 collinear, 1/7 repeated-vertex, 1/11 point triangles, and queries from 1e-6 to 100× the triangle size | max \|native − exact\| / coord-scale = **4.98e-16** (≈ 2 ulp). Max abs = 9.3e-10 on a 6.3e6-mm distance (1 ulp). |
| Native vs `unsigned_distance_to_mesh` on the same 3000 single triangles | max abs **2.8e-14** for all cases with coordinates ≤ 1e2. Differences at larger scales are ulp-level. |
| Analytic 7 Voronoi regions + interior, unit right triangle | **0.0** error (exactly correct). |
| Collinear-only mesh | [√17, 1.0] exact. |
| 60×60 jittered sphere (7080 faces), 20 000 queries vs `unsigned_distance_to_mesh` | max abs **7.1e-15**. |
| Threads 1/2/3/7/16/64/0 | `uint64` views **bit-identical**. |
| Clamp `max_dist = 0.5` | max abs vs `min(ref, 0.5)` = 1.9e-15. All outputs ≤ `max_dist`. |
| Uniform scaling ×{1e-200, 1e-70, 1e70, 1e200, 1e300} | relative error ≤ **2.4e-12** (this includes float rounding of the scaled inputs). |
| Translation by (1e3, −2e3, 5e2), native vs Python on the same inputs | max abs **1.2e-13**. |
| Python fail-closed | Negative/NaN `max_dist`, NaN queries, OOB face index (3, 2^40, uint64 2^63−1) and negative face index all raise `ValueError`. |
| Raw C ABI fail-closed | OOB → 5, neg → 5, `max_dist` 0 / negative → 3, `n_faces > 2^30` → 7 (rejected before reading the buffer), `n_queries < 0` → 2, `n_threads < 0` → 2, NaN query → 6, Inf vertex → 4, NULL buffers → 1, `n_threads = 2^31−1` → 0 (clamped). |

### 3.3 `_bvh_native.py` wrapper review
- `argtypes`/`restype` match the C signature exactly (`double*, int64, int64*, int64, double*, int64, double, double*, int32` → `int32`).
- `_as_aligned_contiguous` (`np.ascontiguousarray` plus a copy if unaligned) produces C-contiguous, aligned `float64`/`int64` buffers. Non-contiguous and unaligned inputs are covered by tests.
- Validation: shape (N≥1,3)/(M≥1,3)/(Q,3); dtype allow-lists (bool, object, complex and float faces are rejected); finiteness; face range (including uint64 > INT64_MAX); `max_dist` finite and > 0 (bool/str/complex rejected); `n_threads` in [0, INT32_MAX].
- Symlink/reparse rejection: `os.lstat` + `S_ISLNK` + Windows `FILE_ATTRIBUTE_REPARSE_POINT` on both explicit `lib_path` and `IVN_BVH_LIB`. An `IVN_BVH_LIB` failure raises with no silent fallback. An explicit `lib_path` never falls back.

## 4. Findings

### P0 — none
### P1 — none

### P2-1 — Kernel not yet wired into the pipeline, and the default build is not on the loader search path
- No module outside the 4 WP files imports `ivn._bvh_native`. `ivn.mesh_offset.unsigned_distance_to_mesh` (KD-tree + Python) remains the only production path.
- `build_bvh.py` writes by default to `$TMPDIR/ivn_bvh/`. `candidate_library_paths()` searches only `IVN_BVH_LIB`, `native/ivn_bvh/`, and `native/ivn_bvh/build/`. So `load_bvh_library()` with no argument will **not** find a default build unless the caller passes `IVN_BVH_LIB`/`lib_path` or builds with `--out-dir native/ivn_bvh/build`.
- Not adding `$TMPDIR` as a search location is the right security choice: it is world-writable. But under CLAUDE.md rule 2 ("transfer into the main pipeline"), a follow-up WP must add the opt-in dispatch inside `mesh_offset` (with a fallback to the Python path and a log of which backend ran) and record the build/deploy location in `ENVIRONMENT.md`. This does not block merging this WP, whose scope is the kernel only.

### P3-1 — `max_threads = std::max<int64_t>(hw_threads, 256)` (`ivn_bvh.cpp:973`)
Using `max` lets an explicit `n_threads` oversubscribe up to 256 threads on any machine. The intent looks like "cap at max(hw, 256)", which is what the code does, so correctness and determinism are unaffected. Worth adding a comment, or capping at `hw_threads` to avoid spawning hundreds of threads on small machines.

### P3-2 — The symlink check covers only the final path component and has a TOCTOU window
`_validate_library_path` checks `lstat` on the leaf, then `resolve()` → `CDLL`. A symlinked parent directory is accepted, which is necessary on macOS because `/tmp` → `/private/tmp`. The time-of-check/time-of-use gap remains open. This is acceptable for a local opt-in library, and it is documented here for the record.

### P3-3 — Windows builds not executed in this audit
There was no `cl.exe`/MinGW on the audit host. Static review found no MSVC/MinGW blockers: `__declspec(dllexport)` is used, the code is standard C++17 only, and `/EHsc /MT /permissive-` is set. The MinGW path combines `-shared` with `-static` (a valid way to get a self-contained DLL with static winpthread/libstdc++). Before claiming Windows support, the build must actually run on a Windows workstation.

### P3-4 — The precision claim "≤ 1e-12 mm" is scale-dependent
The error is ≈ 2 ulp of the **coordinate magnitude**: 4.98e-16 × scale. That is ≤ 1e-12 mm for dental-scale coordinates (|x| ≲ 1e3 mm), but grows linearly beyond that (for example, 9.3e-10 at 6e6). The Python reference has the same property. A one-line docstring note in `batch_unsigned_distance` would make this explicit.

### P3-5 — No runtime guard on `sp < kMaxStackDepth`
The bound is proven by the strict-median construction (§2), and a comment plus `static_assert` document it. A cheap defensive `if (sp + 2 > kMaxStackDepth)` fallback would protect future changes to the split heuristic, for example a SAH split that could skew the tree.

## 5. Conclusion
**VERDICT: PASS — P0: 0 | P1: 0 | P2: 1 | P3: 5.**
The kernel is a correct, deterministic, sanitizer-clean, fail-closed implementation of exact point-to-triangle unsigned distance (Ericson 5.1.5 plus a degenerate edge/point fallback) over a balanced median-split AABB-BVH. Against both an exact-rational reference and `unsigned_distance_to_mesh`, it agrees within ulp-level / ≤ 1e-12 mm at dental scale, and it is bit-identical across thread counts. The scope is the 4 new files only, with no binaries committed. P2-1 (pipeline wiring and loader location) should be scheduled as the follow-up integration WP.
