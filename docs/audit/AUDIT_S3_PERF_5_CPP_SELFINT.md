# AUDIT S3-PERF-5: C++17 ctypes exact AABB-BVH self-intersection kernel

- **Auditor:** Claude Opus 5.5 (max5x), independent cross-ecosystem Step-5 audit. Read-only on source and tests.
- **Audited SHA:** `4392b8a3961f6ac4c84f39683a065b90cab08415` (HEAD verified). Parent merge: `c37220ff`.
- **Date:** 2026-12-19. Host: macOS 27.2 arm64, Apple clang 21, Python 3.14, NumPy 2.5.1, pytest 9.2.0.
- **Verification level:** synthetic + real `real_upper`/`real_lower` arrays loaded with plain CPython (not `PythonSlicer`, which isn't installed on this host). No Windows execution.

## VERDICT: **PASS** (P0 = 0 | P1 = 0 | P2 = 1 | P3 = 4)

## 1. Scope and hygiene
| Check | Result |
|---|---|
| HEAD == 4392b8a3 | PASS |
| `git diff --name-status c37220ff..HEAD` | Exactly 4 added files: `native/ivn_selfint/ivn_selfint.cpp` (2833 lines), `native/ivn_selfint/build_selfint.py`, `ivn/_selfint_native.py`, `tests/test_s3_perf_5_selfint_native.py` |
| Tracked binaries (`.so/.dylib/.dll/.o/.a/.pyd/.lib/.obj/.exe`) | 0 |
| Changes to `tests/contracts/*` | 0 |
| Py3.9 AST (`ast.parse(feature_version=(3,9))`) on 3 .py files | Clean |
| Bare `except:` / `except Exception` / `except BaseException` | 0 / 0 / 0 |
| GUI/Qt/Slicer/VTK/SciPy imports in wrapper | None (stdlib + NumPy only) |
| Working tree | Clean apart from this report (not committed) |

## 2. Compilation
- `clang++ -std=c++17 -O2 -ffp-contract=off -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow -Wdouble-promotion -Wold-style-cast -Wcast-align -Werror`: **0 diagnostics**. The `g++` shim (which is Apple clang on this host) is also clean.
- Exported symbols: only `_ivn_selfint_detect` (built with `-fvisibility=hidden`).
- Release build (`-ffp-contract=off`): **0** FMA instructions (`otool`).
- **ASan + UBSan** (`-fno-sanitize-recover=all`, C++ driver): 120 fuzz meshes × {cp 0/1} × {1, 3, 8 threads} × {eps 0, 1e-9, 0.5} × {max_witnesses 0, 1, 7, 1e5} = 8,640 calls, **clean** (rc = 0). The longer 1,500-mesh + real_lower run was stopped by a session timeout before it finished, so it isn't counted.
- **TSan**: the same 8,640 calls are **clean**. Hit totals match the ASan run exactly (206,904).
- **Leaks**: macOS `leaks --atExit` on 300 meshes (21,600 calls, with threads): **0 leaks, 0 bytes**. LSan isn't supported on this platform.

## 3. Exactness and parity with the `ivn.mesh_selfint` oracle
Code review covered the full predicate chain against `ivn/mesh_selfint.py`:
- `_tri_tri` and the Stage A float filter (`ob = 64·eps·um·vm·wm + 16·tiny·max(wm,1)`): bit-identical bounds.
- Stage B double-double: `two_sum`, `two_diff`, `two_prod` (Veltkamp), `dd_minor2`, product gates at 2^±400 and 2^±800.
- Stage C: int64 base-2^16 limbs. Limbs stay below 2^62 and `limbs_sign` carry propagation is free of UB.
- Stage D: dyadic BigInt equivalent to `Fraction(float)`. The checks cover `strip_trailing_zeros`, sub/add magnitudes and `frexp`-based import.
- `_interval_bounds` is ported faithfully; the native version adds an extra `4·denorm_min` of conservatism.
- The A-7 shared-edge theorem, `_coplanar_overlap`, and `_near_coplanar_shared` with exact `_exact_tip_near_plane` all match. `pair_ulp == np.spacing(max|coord|)` holds, including at 0, subnormals and DBL_MAX.
- `check_patch` semantics match: `h &= shared<2`, exact-coplanar overlap, near-coplanar candidates with `shared<3`, `~h`, `~c`, and the fast path for AABB-disjoint double sheets.
- Pairs are canonicalised to ascending face id, matching the oracle's argmax(|n(a)|) projection.
- Each early-reject shortcut reuses an oracle Stage A bound that already certifies a "far/separated" verdict.
- BVH: balanced median, dual-tree DFS, each unordered pair visited once, stack guard returns rc 7 (fail-closed).

### Differential fuzz (independent harness, not the WP tests)
The generator covers:
- integer grids 0..3 (heavy exact coplanarity and touching);
- all-planar meshes and flat sheets offset by 0, 5e-324 or 2.2e-16;
- ±6-ulp perturbations;
- random rotations (rounding lifts coplanarity, so the near-coplanar path is exercised);
- scale and translation from 1e-3 to 1e3 and up to 3e5;
- extreme scales (1e-310 subnormal, 1e-200, 1e150, 1e200 overflow paths);
- Gaussian soups, duplicate and permuted faces, duplicate-coordinate vertices under new indices, degenerate faces.

Each mesh was run with `check_patch ∈ {T, F}` × `eps ∈ {default, 0, random from {1e-12, 1e-3, 0.5}}` × `n_threads ∈ {0,1,2,3,8}`, against the oracle's `backend="bvh"` (complete candidate set).

| Run | Cases | Oracle hits | Coplanar | Near-coplanar (kind 3) | Mismatches (count, n_cop, or pair set) |
|---|---|---|---|---|---|
| 8 seeds × 3000 meshes | **144,000** | ~4.07 M | ~1.09 M | ~316 k | **0** (0 FN, 0 FP) |

### Real clinical meshes, full size, against the oracle (`backend="numpy"`, `max_witnesses=2^20`)
| Mesh | F | Pose | cp | Oracle (hits, cop) | Native | FN/FP | Speedup* |
|---|---|---|---|---|---|---|---|
| real_upper | 347,801 | orig | T | (118, 0) | (118, 0) | 0/0 | 72.7× |
| real_upper | 347,801 | orig | F | (52, 0) | (52, 0) | 0/0 | 54.1× |
| real_upper | 347,801 | SE3 | T | (118, 0) | (118, 0) | 0/0 | 81.9× |
| real_upper | 347,801 | SE3 | F | (52, 0) | (52, 0) | 0/0 | 54.1× |
| real_lower | 582,090 | orig | T | (20, 3) | (20, 3) | 0/0 | 79.4× |
| real_lower | 582,090 | orig | F | (8, 0) | (8, 0) | 0/0 | 49.0× |
| real_lower | 582,090 | SE3 | T | (20, 1) | (20, 1) | 0/0 | 60.1× |
| real_lower | 582,090 | SE3 | F | (8, 0) | (8, 0) | 0/0 | 52.6× |

\*These timings were taken while the fuzz jobs were running concurrently, so they are indicative only.

## 4. ABI and ctypes safety
- `argtypes`/`restype` match the C signature exactly: 13 args, `int32` return.
- Inputs are converted to aligned, C-contiguous, native-endian `float64`/`int64`. Fortran-order, strided, unaligned and big-endian inputs are all copied.
- Rejected inputs: bool and object dtypes, shape errors, NaN/Inf, out-of-range or uint64 > INT64_MAX indices, bool/str/complex/negative/non-finite eps, bool/out-of-range `max_witnesses`/`n_threads`.
- Witness buffers are sized `(mw, 2)`/`(mw,)` and the native side writes at most `min(merged, mw)` entries. The wrapper post-checks `0 ≤ n_wit ≤ min(mw, n_hits)`.
- On the native side, input validation (dims, nulls, eps, finiteness, index range, size_t overflow, 2^30 face cap) runs before any allocation. All exceptions are caught and mapped to rc 7.
- Threads are always joined by `ThreadJoinGuard` before their result storage is destroyed. Thread count is capped at max(hw, 256).
- Output is bit-identical across thread counts. This was verified on full real meshes, in the WP tests, and by the ASan/TSan hit totals matching.
- Symlink/reparse handling: `lstat` rejects a symlink or Windows reparse point as the final path component, both for explicit `lib_path` and for `IVN_SELFINT_LIB` (fail-closed, no fallback). Explicit paths that are missing or not regular files raise an error. The builder also refuses symlinked source, output or out_dir.

## 5. Tests and gates
- `pytest -o addopts='' -q tests/test_s3_perf_5_selfint_native.py`: **9 passed** in 21.4 s. The Windows-flags, ASan driver, lipo universal and real-mesh tests ran and were not skipped.
- WP benchmark (90k ROI): check_patch=True MT is **54.2–58.8×**; check_patch=False MT is 26.1–28.5×; single-thread is 16.1–26.7×.
- `scripts/check_portability.py`: 0 violations repo-wide and 0 on the owned files.
- `scripts/check_windows_readiness.py --strict` on the owned files: **0 findings**. Repo-wide there are 3 findings, all pre-existing in `scripts/verify_win_rtx_ai_seg.py`, which this WP doesn't touch.

## 6. Findings
| ID | Sev | Finding | Recommendation |
|---|---|---|---|
| P2-1 | P2 | `python scripts/check_wp_gate.py --wp S3-PERF-5` **FAILS**: `outputs/agent_mailbox/to_claude/S3-PERF-5_DONE.md` is missing. S3-PERF-4 has the same gap, so this is a process issue rather than a code defect. Under CLAUDE.md the Lead must reject while the gate fails. | Add the DONE mailbox file before the Lead merges, then re-run the gate. |
| P3-1 | P3 | Exactness depends on the build flags. `#pragma clang fp contract(off)` is **ignored under `-ffp-contract=fast`**: a build with that flag emitted 76 FMA instructions. GCC has no equivalent pragma, and GCC's default is `fast` in GNU mode, with FMA baseline on aarch64. A build outside `build_selfint.py` could therefore break the TwoProd/TwoSum error-free transforms. `build_selfint.py` always passes `-ffp-contract=off` / `/fp:precise`, and the release artefact has 0 FMAs. | Add a load-time self-test (for example a TwoProd identity probe exported from C, checked in the wrapper), or a `#error` if `__FP_FAST_FMA` contraction is detected, plus a GCC `optimize("fp-contract=off")` attribute on the EFT helpers. |
| P3-2 | P3 | Symlink/reparse rejection checks only the final path component; symlinked parent directories are allowed (`/tmp` on macOS is one). There is an inherent TOCTOU window between `lstat` and `dlopen`. This is consistent with S3-PERF-4. | Document it, or optionally `os.path.realpath` the path and check it against a trusted root. |
| P3-3 | P3 | The headline "46×–62.5×" applies only to check_patch=True with multiple threads. check_patch=False is ~26–28× MT, and single-thread is 16–27×. | State the mode and thread count with the claim in the WP report and metrics. |
| P3-4 | P3 | The Windows MSVC and MinGW builds are only checked at the flag/command level; no DLL was compiled or run on Windows. The real-mesh checks ran in plain CPython, not `PythonSlicer`. | Run the Windows smoke test (`run_tests_windows.bat`) and the `PythonSlicer` UTF-8 run before claiming Windows or Slicer verification. |

No P0 or P1 issues: no false negatives or false positives against the oracle across 144k fuzz cases and 8 full real-mesh configurations, no memory or UB errors, no races, no leaks, and all failure paths are fail-closed.
