# AUDIT S3-PERF-21: auto-registration speedup and native kernel builder

- **Auditor:** independent Opus 5.5 (high), separate session from the implementer
- **Date:** 2026-12-20
- **Target:** `429f442b` on base `main @ 2695f6b8`
- **VERDICT: PASS** (with 2 × P2 tooling/test follow-ups that do not touch registration math or gates)
- **Counts:** P0 = 0 · P1 = 0 · P2 = 2 · P3 = 2
- **Verification tier:** synthetic plus independent fuzz probes against the SciPy/ndimage reference, run on `.venv` arm64 (Py 3.14.6, SciPy 1.18.1, NumPy 2.5.5) and on Rosetta `PythonSlicer` 3.9.10. This auditor also ran an independent module-level A/B on `real_lower`/`real_upper` (`.venv`, `reg_step.propose_auto_registration`; §4). This is not a Slicer GUI run, a Windows workstation run or clinical acceptance.

## 1. Scope and hygiene: PASS
- `git diff 2695f6b8..HEAD --name-only` lists exactly 6 files: `.gitignore`, `ivn/reg.py`, `ivn/reg_auto.py`, `ivn/reg_init_triplet.py`, `scripts/build_native_kernels.py` and `tests/test_s3_perf_21_autoreg_and_native_build.py`. There are 0 edits under `tests/contracts/` and 0 under `slicer/`.
- `git ls-files native` shows only `.py`/`.cpp` files. No `.dylib`, `.so` or `.dll` is tracked or left in the tree; `git status --ignored` is clean apart from the untracked DONE mail.
- `.gitignore` matches only `native/ivn_*/libivn_*.{dylib,so}`, `native/ivn_*/ivn_*.dll` and `native/ivn_*/build/`. `git check-ignore` confirms that `ivn_bvh.cpp` and `build_bvh.py` are **not** masked.
- All 5 Python files parse with `ast.parse(feature_version=(3, 9))`.

## 2. Algorithm correctness: no defect found
| Check | Method | Result |
|---|---|---|
| `_sample_dilated_mask` vs `ndimage.map_coordinates(binary_dilation(b, struct).astype(float32), order=1, mode="nearest")` | Independent fuzz: 1500 cases covering isotropic, anisotropic, sheared (off-diagonal gram), rotated+sheared, clearance 0.2–2.5 mm, volumes 1–39³, empty/full/sparse bone, integer, half-integer, clamped-boundary and out-of-range coordinates (−3…shape+2), with `IVN_REG_WORKERS` ∈ {1,2,4,8} so multi-slab runs are exercised | **0 mismatches / 1,822,789 points**, bit-identical float32 |
| Reasoning: masked dilation | `mask=` only changes voxels outside `needed`. The 8 clamped corners `{clip(floor), clip(ceil)}` cover every voxel read by `order=1`, and the integer-coordinate upper corner has weight exactly 0. The structure is cropped symmetrically around an odd centre, so the origin is preserved. The slab halo (`radius[0]`) is sufficient and internal slab borders get the true neighbours. The centre voxel is always True (`0 ≤ r_eff²`), so `argwhere` is never empty | Sound |
| `_nearest_within` (bounded `k=2` plus tie retry) vs unbounded `tree.query(k=1)` | Independent fuzz: 1500 trees (integer and half lattices with 2/4/6/8-way ties, duplicated points ×3, random, 1–2-point trees) × 10 radii (0, exact lattice distances, √0.75, ∞), workers {1,2,8}, plus the 3-D batched `(m,n,3)` shape used by triplet scoring | **0 failures / 3,785,244 inlier queries**. For all `d < radius` the distance and index match exactly; every index is gatherable |
| 3-way or larger ties | Any finite `d0 == d1` triggers an unbounded `k=1` retry, so ties of every size are routed back to the original choice. A strict `d0 < d1` means the nearest is unique | Sound |
| Callers ignore misses | `_icp_single_sign`, `_short_icp` and `_rank_one_sign` (coarse, refine, final) all filter with strict `d < rad` before any use. The `np.where(inl, d*d, 0)` sums discard inf. The trimmed quantile runs on `d[valid]` only | No change to normal-agreement filter, IRLS weights, step clamp (`2·max_dist`), `n_in`/`sums` lexsort |
| `_icp_single_sign` `p_cur` carry | `p_next` uses the identical expression from the same `t_next` that becomes `t_icp`. The `break` and `_UnobservableStep` paths leave `t_icp` unchanged | Bit-identical |
| `_yaw_scores` / `_pca_yaw_candidates` | Pose order is the same (fs → ft → yaw). One NN lookup is shared across both signs. Stable sort and dedup are unchanged (`_pose_angle`/`_pose_shift` split preserves the `or` short-circuit semantics) | Identical |
| `_unique_cells` | Uses `ravel_multi_index` on non-negative keys, which orders lexicographically. `return_index` keeps first occurrence. `n_bucket + 1` is a monotone shift. Negative, empty or overflowing input falls back to `np.unique(axis=0)` | Identical |
| `_grid_sample` tie restriction | Only exact per-cell minima can win, and the lexsort over ties keeps index order. NaN/inf falls back to all points | Identical |
| Ordered maps (`_stability`, triplet refine, `refine_pose`, mirror) | The RNG draws stay serial. `_measure`/cache and ranking stay serial. `TripletInitError` can only come from `_triplet_candidates`, outside the map, so the partial-pool semantics are unchanged. `max(..., default=0)` matches the old `best_m = 0` | Identical |
| Thread pools | A thread-local `in_pool` flag makes nested `_reg_workers()` return 1, so there is no nested pool and no deadlock path. Queries on cKDTree are read-only | Sound |
| `IVN_REG_WORKERS` | `-3` and `0` give 1; `" 4 "` gives 4; `99999` gives 8; `abc`, `2.5` and `""` give 8 (cap). Nothing crashes | See P3-1 |
| Clinical gates | The diff contains no change to G1–G3, `ESTIMATED`/`draft_ai`, V2-57 crown retention constants, RMS/TRE/overlap thresholds, trim, convergence or SE(3) handling | PASS |

## 3. Tests and gates
- `.venv` (`-o addopts=""`, no xdist, `import ivn` resolves to this worktree): the new S3-PERF-21 tests, `test_reg_auto`, `test_reg_crown`, `test_reg_extra`, `test_reg_init_triplet{,_bsr}`, `test_reg_stability`, `slicer/ImplantVN/tests/test_reg_step.py` and `tests/contracts/test_wp07{,b,c}*` gave **263 passed, 1 skipped, 0 failed** (212 s).
- Rosetta `PythonSlicer` 3.9.10 + `PY_CACHED`, `tests/test_s3_perf_21_autoreg_and_native_build.py`: **19 passed, 1 FAILED** (`test_isolated_build_and_verify` returned `BVHBuildError`: `clang++` does not run under Rosetta). See P2-2.
- `check_windows_readiness.py --strict`: 0 findings. `check_portability.py`: 0 violations. `check_wp_gate.py --wp S3-PERF-21`: OK.
- Native builder:
  - `--out-dir /tmp/audit_s3_perf_21_native --verify` **fails** with `ValueError`. See P2-1.
  - `--out-dir /private/tmp/audit_s3_perf_21_native --verify --json` on `.venv` succeeded in 8 s and produced 3 × universal2 (x86_64 + arm64). The JSON contains no paths.
  - Rosetta `PythonSlicer --check` on the same directory loaded all 3 (`verified: true`).
  - A symlinked out-dir and a symlinked parent were both rejected before build.
  - The repo stayed clean afterwards; the directory has been removed.

## 4. Real-case A/B: PASS (independently reproduced)
The probe called `reg_step.propose_auto_registration` with the production preset, in `.venv` arm64, under `LANG/LC_ALL=en_US.UTF-8 PYTHONUTF8=1`, with `IMPLANTVN_DEMO_BUNDLE_DIR` pointing at the local demo bundles and segmentation attached. Each configuration ran once, cold, in its own process. The baseline was `git archive 2695f6b8` (ivn, slicer/ImplantVN, config, scripts, native).
| Case | Baseline `2695f6b8` s | HEAD parallel s | HEAD `IVN_REG_WORKERS=1` s | Speedup | 4×4 transform (float64 bytes) | Status / review / reasons | Surface RMS mm |
|---|---|---|---|---|---|---|---|
| real_lower | 34.53 | 5.71 | 16.12 | 6.05× | **bit-identical** across all 3 (sha `82d4eed3…`) | ESTIMATED / draft_ai / [] | 0.3546767515332934 (all 3) |
| real_upper | 28.03 | 5.29 | 14.50 | 5.30× | **bit-identical** across all 3 (sha `9257230b…`) | ESTIMATED / draft_ai / [] | 0.36328720547471266 (all 3) |
The serial HEAD runs are already about 2.1× faster than the baseline (sparse dilation, shared yaw NN). Worker parallelism adds another 2.7–2.8×. No pose, status, gate or reason changed. Rosetta timings were not re-measured by this auditor.

## 5. Findings
- **P2-1:** `scripts/build_native_kernels.py::_validate_target` walks **every** ancestor, so the OS symlinks `/tmp → private/tmp` and `/var → private/var` on macOS make `--out-dir /tmp/...` (the documented and audit-mandated invocation) fail with "Refusing symlink". The test hides this because it uses `tmp_path.resolve()`. The check fails closed, so this is not a safety issue, but it is a usability and documentation defect. Suggested fix: reject symlinks only from the user-supplied out-dir (or `ROOT/native`) downward, or compare against the `resolve()`d system prefix.
- **P2-2:** `test_isolated_build_and_verify` fails under Rosetta `PythonSlicer` because the compile step there is a known limitation (`ENVIRONMENT.md`: libxcrun). It should skip when `platform.machine()=="x86_64"` under translation (`sysctl.proc_translated`), or build with the host arm64 Python. The DONE mail reports "18 passed" on PythonSlicer, a subset that omitted this failure.
- **P3-1:** a non-integer `IVN_REG_WORKERS` (`abc`, `2.5`, empty) silently becomes the maximum cap (8) instead of serial or a warning. Results are deterministic, so this is cosmetic.
- **P3-2:** `_nearest_within` with `radius = NaN` passes NaN as `distance_upper_bound`. No caller can produce NaN today (stage radii are constants), so this is noted for robustness only.

## 6. Recommendation
**PASS.** The registration math is exact: fuzz parity plus bit-identical real-case poses. Track P2-1 and P2-2 (the builder's `/tmp` symlink strictness and the Rosetta build-test skip) as a tooling follow-up; neither touches the registration path. Because this touches `ivn/reg*`, workstation (Windows) confirmation is still required before the work counts as done on real cases.
