# AUDIT S3-PERF-17: native C++17 BVH ray handle wired into `ivn/insertion.py`

- **Auditor:** Claude Opus 5.5 (independent Step 5, separate session from the author)
- **Target:** `AUDIT-S3-PERF-17 @ f3f681d1`, base `e446b6bd`. Date: 2026-12-20, macOS arm64 host
- **Diff scope:** `native/ivn_bvh/ivn_bvh.cpp`, `ivn/_bvh_native.py`, `ivn/insertion.py`, `tests/test_guide_pipeline_real.py`, `tests/test_insertion.py`, `tests/test_s3_perf_17_insertion_native_bvh.py`. No `tests/contracts/*` edits (confirmed).

## Verdict: **PASS**: P0 = 0, P1 = 0, P2 = 2, P3 = 3

Correctness, safety and fail-closed behaviour hold. No false negatives were found against NumPy or VTK on synthetic cases or on the real cases. The P2 items concern the speed claims and a real-case test that cannot be reproduced. They do not block the merge, but the Lead should correct the merge note.

## 1. Code review (line by line)

### C++ (`ivn_bvh.cpp`)
- **Refactor.** The single-batch ABI `ivn_bvh_batch_ray_first_hit` now does: `validate_ray_mesh` → `validate_rays` → `RayBvh` → `trace_rays`. The checks, their order (2/7/1/3/5/7…) and the BVH/`RayTri` construction are the same code moved, not new logic. The C signature is unchanged, so the ABI stays backward compatible.
- **New optional ABI.** `ivn_bvh_ray_create` / `ivn_bvh_ray_destroy` / `ivn_bvh_ray_query`:
  - `create` sets `*out_handle = nullptr` before validating, returns 8 on exception, and owns a copy of the triangles and nodes. Inputs can be overwritten after `create`; this is tested.
  - `destroy(nullptr)` is safe (`delete nullptr`).
  - `query` takes a `const` handle, only reads the snapshot, and uses per-call workers and output buffers, so it is thread-safe for concurrent reads. It rejects a null handle (1) and validates `own_vertex`/`own_face` against the snapshot's `vertex_count`/`ray_tris.size()`.
- **Sanitizers.** I wrote my own driver (UV sphere centred at +1000 mm, 4000 random rays): batch ABI, then `create`, then zero out the inputs, then 8 threads × 5 queries with `n_threads` ∈ {0,1,2,3}, then error paths, then `destroy` and `destroy(nullptr)`.
  - **ASan + UBSan** (`-fno-sanitize-recover=undefined`): rc=0, `bad=0`. Handle results are bit-identical to the batch ABI. Error codes: null handle → 1, reach ≤ t_min → 3, own_face out of range → 5, n_rays=0 → 0, null out_handle → 1, bad mesh → 2 with handle = null.
  - **TSan:** rc=0, no data races reported.
  - LSan is not supported on macOS arm64, and `leaks` was blocked by SIP. Ownership is a single `new`/`delete`.
- **Warnings and FMA.**
  - `-Wall -Wextra -Wpedantic -Wshadow -Wconversion -Werror -fsyntax-only`: 0 warnings.
  - `build_windows_native_dlls.py --host-verify --strict-warnings`: OK (toolchain darwin-clang, 3 kernels). This was not compiled with real MSVC `/W4` (no Windows host).
  - Universal dylib (`x86_64 arm64`) exports `ivn_bvh_ray_{create,destroy,query}`.
  - arm64 disassembly shows 20 `fmadd/fnmsub` instructions both at HEAD and at the base build with the same flags (`-ffp-contract=off`). **Delta = 0**: the diff adds no FMA.

### Python (`_bvh_native.py`)
- `_configure_library` binds the new API only if `ivn_bvh_ray_create` exists. A partial API raises `BVHUnavailableError`. The argtypes match the C prototypes.
- `BVHHandle`:
  - With an old dylib it falls back to the single-batch ABI over a copy of the mesh. `ndarray.ctypes.data_as` keeps a reference to the array, so the copy stays alive.
  - With a new dylib, `weakref.finalize(ptr, destroy, ptr.value)` ties the native handle's lifetime to `ptr`, which `self._args` holds through every query. A concurrent query holds `self`, so there is no use-after-free. The finalizer runs once, so there is no double free.

### `insertion.py`
- **Fail-closed backend resolution** (`_resolve_backend`):
  - `IVN_DISABLE_NATIVE_BVH` ∈ {1,true,yes,on} or `IVN_USE_NATIVE_CPP` ∈ {0,false,off}: `auto` never probes the library; `native_bvh` raises.
  - An explicit `IVN_BVH_LIB` is pinned. If it is broken (missing, directory, corrupt, symlink), it raises `InsertionError` and never falls back to another candidate.
  - Without `IVN_BVH_LIB`, `auto` → `bvh_available()` → otherwise `vtk` → otherwise `numpy`.
  - Results that violate the invariants (NaN, t ≤ eps, face out of range, face ≥ 0 with t = inf) raise `InsertionError`.
- **No false negatives by construction:**
  - In `_ShadowMesh2D.point_hit(first_faces=…)`, a BVH exit face is only a candidate. It is confirmed with the same predicate the grid path uses (`_check_point_pairs`: projected edges with `ctol`, height `> pz+eps+tol_z`). Every miss, grazing ray or entry hit goes through the full grid path (`single … & ~out` only skips rays that are already True). After that, `disk_covered` is unchanged.
  - The face index space is correct: `_NativeBvhOccluder` builds over `F[sh.occ_fids]`, so it returns local slots directly. The shared locator in `search_insertion_direction` is built over the full `F` and maps through `fid_to_occ`, where -1 falls back.
  - Centring is consistent: `P - self.origin` with `sh.Vc` and `precomp.Vc` both use the shared `_two_pass_mean` origin, so it stays stable under the +1000 mm SE(3) shift.
- **Area seeding in `_face_undercut_area`:**
  - Seeding calls the original `_eval_nv_pairs` with one candidate per centroid, so it only adds exact full-coverage proofs.
  - Duplicate survivor pairs are removed by the existing `lexsort` + `uniq_m` before polygon union, so area cannot be counted twice.
  - `single_s`/`multi_s` adding `& ~full_cov` only skips subjects already proven fully covered.
- **`_clip_region_to_footprint(batch_filter=True)`** (native_bvh only): it drops a piece only when all of these hold:
  - the triangle is intact through the slab: `fw0 ≥ w_min−tol` and `fw1 ≤ w_max+tol`, which matches the `continue` branch of `_clip_poly3d_slab_w`;
  - the triangle is not vertical: same `det_uv` expression and threshold as the scalar path;
  - all earlier edges have dist ≥ −tol, so `_split_convex_by_line_precomp` returns the polygon unchanged;
  - at the rejecting edge all three vertices have dist < −tol (same IEEE arithmetic as the scalar `s`), so the scalar `inside` is None.

  The extra `sd` condition also guarantees the `whole_in` fast path for that piece would fail. Output order is kept. Conclusion: **the result is identical to the scalar clipper**. This is also tested on a 28-vertex concave star.

## 2. Gates and tools
| Check | Result |
|---|---|
| `scripts/check_wp_gate.py --wp S3-PERF-17` | `OK … passed anti-shortcut & anti-overfit gate` rc=0 |
| `scripts/check_windows_readiness.py --strict` | 371 files, 0 findings, rc=0 |
| `scripts/check_portability.py` | 0 violations, rc=0 |
| `scripts/build_windows_native_dlls.py --host-verify --strict-warnings` | OK, rc=0 |
| ASan+UBSan / TSan driver (handle lifecycle + 8 concurrent threads) | rc=0 / rc=0 |

## 3. Pytest
- **`.venv` (arm64, `-o addopts=""`, no `-n`, `IVN_BVH_LIB`=universal `/tmp` dylib):** `test_s3_perf_4_bvh_native.py`, `test_s3_perf_16_bvh_winding_and_ray.py`, `test_insertion.py`, `test_guide_pipeline_real.py`, `test_s3_perf_17_insertion_native_bvh.py`: **77 passed, 4 skipped** (the skips need VTK or real bundles).
- **Rosetta `PythonSlicer 3.9.10` (x86_64, cached pytest archive):**
  - `test_s3_perf_17_insertion_native_bvh.py` + `test_insertion.py`: **54 passed** (including the VTK differential tests).
  - `test_guide_pipeline_real.py` with `IMPLANTVN_DEMO_BUNDLE_DIR`: **7 passed, 1 failed**. The failure is `test_real_backend_ab_identical_results_and_faster` → `IOSCloseError("vòng vá tự cắt khi chiếu")` in `ios_close._fill_small_loops` while closing the `real_lower` mesh. It happens **before any insertion call**. `ios_close.py` and `bench_a11_18_real_guide.py` are not in the diff and do not import `insertion`/`_bvh_native`, so the failure **comes before this WP** (P2-2).

## 4. Real cases (Rosetta PythonSlicer, universal dylib, 1 run per backend)
| Case / direction | Measure | native_bvh | vtk | numpy | Diff vs vtk / numpy |
|---|---|---|---|---|---|
| real_upper (closed crop, V=63,979 F=127,978) guide pose | `undercut_map` / `insertion_direction_check` (footprint) | 13.33 s / 3.44 s | 13.85 s / 3.38 s | 13.27 s / 3.39 s | **all fields bit-identical**; n_under=17,162; fraction=0.177050927543 PASS |
| real_upper 45° tilt | same | 43.80 s / 3.75 s | 43.86 s / 3.74 s | 43.55 s / 3.74 s | **bit-identical**; n_under=24,800; fraction=0.376535848135 |
| real_lower (cannot be closed → raw IOS V=234,459 F=466,789, `occluded(V[::10])`) guide pose | occluder (center ray + disk) | 7.78 s | 8.14 s | 7.82 s | XOR=0 / 0 (n_occ=3,679) |
| real_lower 45° tilt | same | 11.43 s | 11.81 s | 11.24 s | XOR=0 / 0 (n_occ=8,374) |

**Zero false negatives and zero false positives** against NumPy and VTK in all 4 configurations.

## 5. Findings
- **P2-1: the speed claim does not hold end to end.** The commit and DONE note cite 11.9×/8.5× for the isolated center-ray pass. On the real end-to-end path (`undercut_map`, `insertion_direction_check`, the raw occluder), all three backends run within about ±4% of each other. The `disk_covered` / exact-area / depth stages dominate the time. The merge note must state clearly that the 11.9×/8.5× figure is for the center-ray stage only and that real end-to-end time does not improve meaningfully. Do not record that figure in `docs/metrics.csv` as an insertion speedup.
- **P2-2: the real_lower case cannot be reproduced.** On the current bundle, `real_lower` fails in `ios_close` (this predates the WP). As a result, `test_real_backend_ab_identical_results_and_faster` FAILs under PythonSlicer, and the DONE note's `real_lower` guide-footprint benchmark (0.396 s vs 0.430 s) cannot be reproduced. Recommendation: open a separate WP for `ios_close` on real_lower (outside S3-PERF-17's scope).
- **P3-1:** the comment at `ivn/guide_pipeline.py:70` still lists `"auto" (VTK C++ nếu có) | "vtk" | "numpy"`. It does not mention `native_bvh`, nor that `auto` now prefers `native_bvh` over VTK in Slicer.
- **P3-2:** there is no test for `BVHHandle` falling back to an older dylib that lacks `ivn_bvh_ray_create`. I checked that path by reading the code only.
- **P3-3:** there are 20 FMA instructions in the arm64 code. They predate the WP (identical at the base, delta 0). This is a separate note for S3-QA-HYGIENE: check whether they come from libc++ / explicit `std::fma` before claiming that arm64 and x86_64 are bit-exact for the whole library.

## 6. Verification level
- PythonSlicer (Rosetta x86_64, UTF-8) on real_lower/real_upper: **done** (real_lower only on the raw, unclosed mesh).
- Windows/MSVC: **not run** (host-verify on darwin-clang only).
- Clinical sign-off: **none**.
- All temp files under `/tmp/aud17` were removed after the audit.
