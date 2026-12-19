# AUDIT — S3-PERF-15: native C++17 `ivn_bvh` for `signed_distance_grid` / `unsigned_distance_grid`

**Auditor:** Claude Opus 5.5 (independent, different session from the implementer). **Date:** 19/12/2026.
**Target:** `5e4eaaad` (detached worktree `AUDIT-S3-PERF-15`) vs merge-base `20d8c191` (`main`).
**Host:** macOS arm64. `.venv` = Python 3.14.6, no VTK. PythonSlicer = 3.9.10 (x86_64 under Rosetta), VTK 9.2.
**Scope:** `ivn/mesh_offset.py` (+286/−23), new `tests/test_s3_perf_15_bvh_sdf_grid.py` (436 lines), plus 1–7-line env pins in `tests/test_sdf_backends.py` and `tests/test_s3_perf_3_guide_build_phase1.py`. `tests/contracts/`: **0 edits**.

## R1 verdict (superseded — see R2 final verdict PASS below): **HOLD** — P0 = 0, P1 = 0, P2 = 3, P3 = 4

The algorithm is correct. I found no false negatives in the narrow band, no sign mismatches, and `max |Δφ| = 0` (bit-identical to `vtk_band`) on the real `real_upper` pipeline grid. The HOLD is about merge rules, not the math:

1. `check_wp_gate.py --wp S3-PERF-15` **FAILS** because there is no DONE file (P2-3).
2. A full-suite `.venv` run with the dylib enabled hit **1 failure at about 41%** before the auditor's wall-clock limit cut it off. The test was not identified (see "Not done").

It becomes PASS once the gate is OK and a full `pytest` run is green, or once that failure is shown to be pre-existing or unrelated. P2-1 and P2-2 should be fixed, or explicitly accepted by the Lead/Owner, before merge.

## What was verified

| Check | Result |
|---|---|
| Diff read line by line (`_bvh_aabb_band_mask`, `_interleave_chunk_order`, `_bvh_abs_distance`, `_abs_distance_with_backend`, `resolve_sdf_backend`, `_signed_field_ex`, `unsigned_distance_grid`) | Done |
| Dylib `native/ivn_bvh/build_bvh.py --arch universal --out-dir /tmp/audit_perf15_lib` | Built; `lipo`: x86_64 + arm64; sha256 `7f5765fa4c223f3b…`; loads in Rosetta PythonSlicer. Deleted afterwards. |
| `.venv` pytest: `test_sdf_backends.py` + `test_s3_perf_15_bvh_sdf_grid.py` + `test_s3_perf_3_guide_build_phase1.py` | **21 passed, 10 skipped** (VTK-only skips), 164 s; `import ivn` → this worktree |
| PythonSlicer 3.9.10 pytest, same 3 files (pytest 8.4.2 from the uv cache on `PYTHONPATH`, `-o addopts=""`, UTF-8 env) | **31 passed, 0 skipped**, 67.6 s |
| Full `.venv` suite (`-n auto --dist loadfile tests slicer/ImplantVN/tests`, dylib enabled) | **Incomplete**: cut off at about 41% with **1 `F`**, test not identified |
| `check_windows_readiness.py --strict` | 371 files, **0 findings** |
| `check_portability.py` | **0 violations** |
| `check_wp_gate.py --wp S3-PERF-15` | **FAIL — missing `outputs/agent_mailbox/to_claude/S3-PERF-15_DONE.md`** |

## Key questions — answers with evidence

### 1. 3D Imos AABB band mask (`_bvh_aabb_band_mask`)
- **No false negatives, by proof.** If `dist(p, T) ≤ w`, then `p` lies in `AABB(T) ⊕ [−w, w]³`, because Chebyshev distance ≤ Euclidean distance. The code pads by `w + max(1e-6, 1e-12·scale)` and rounds outward (`ceil(x − 1e-9)` / `floor(x + 1e-9)`), so index round-off cannot exclude a node. Clamping is to `[0, n−1]`, and boxes that lie entirely off the grid are dropped (`in_grid`). Indices are cast to int64 only after clamping. Non-finite bounds return an all-true mask, which is a safe superset.
- **Adversarial probe, `.venv`, brute force:** 400 random cases. Origins 0, −37, ±1000, +12346 mm. Spacing 0.05–1 mm. `w` from 1e-9 to 3.3 mm. Shapes 1–21 per axis. Inputs included degenerate (segment), point, and lattice-aligned triangles placed exactly at ±w. Result: **0 false-negative cases**. Other probe results:
  - Off-grid mesh: empty mask.
  - Coordinates near 1e308: all-true mask.
  - 600,001 identical triangles (3 chunks of 250k): mask identical to the single-triangle mask.
- **Real-mesh probe (PythonSlicer, `real_upper` pipeline grid):** 0 true-band nodes missed. The mask is about 30% larger than the true band at both 0.23 and 0.38 mm.
- **int32 overflow:** not possible. After each prefix-sum stage, every box contributes only −1, 0 or +1 to any cell, so every partial sum is bounded by `n_tri`. int32 is chosen only when `n_tri < 2³⁰`.
- **`max_pair_evals`:** checked against the mask node count after `np.nonzero` and **before** the native call. The test `test_max_pair_evals_fails_closed_before_bvh_call` patches the native call to raise and confirms this, for `native_bvh`, `auto` and `None`.
- **`band_mm = 0`:** returns all-`w`, `n_band = 0`, the same as the NumPy path.

### 2. `_interleave_chunk_order` is a bijection
The main block is `arange(n_main).reshape(B, G, C).transpose(1, 0, 2).ravel()`, which is a permutation of `[0, n_main)`. The tail `[n_main, n)` is appended unchanged, and `None` (identity order) is returned for `n < 4096`. The `gi/gj/gk` arrays and the query points are permuted with the same `order`, and the indices from `np.nonzero` are unique, so every write goes to the correct node exactly once. **Verified:** n = 0, 1, 63, 64, 65, 4095, 4096, 4097, 8191, 8192, 10007 (prime), 65537 (prime), 262147, 32767.

### 3. float32 clamp, sign, fallback and env precedence
- The kernel returns `max_dist` for `d ≥ max_dist`. The wrapper applies `np.minimum(d.astype(f32), f32(w))`, and `n_band = count(d < f32(w))`. This is the same contract as `vtk_*`.
- Sign uses the unchanged 3-axis winding (`_inside_by_winding`) shared by all backends.
- Non-finite output raises `MeshOffsetError`.
- On 120 random triangle soups (including degenerate faces and far origins), native vs `numpy`: max |Δd| = **1.19e-7** (float32 ulp), **0/120** `n_band` mismatches.
- On an icosphere under 3 SE(3) poses (up to −5000 mm), native vs `numpy`: max |Δφ| = 1.19e-7, **0** sign mismatches.
- **Fallback and precedence (code plus test):**
  - Explicit `native_bvh`: missing/corrupt library, `IVN_DISABLE_NATIVE_BVH ∈ {1, true, yes, on}`, or `IVN_USE_NATIVE_CPP ∈ {0, false, off}` all raise `MeshOffsetError`.
  - `auto` / `None` falls back to VTK, then `numpy`, only on `BVHUnavailableError` / `OSError`. It never falls back on `MeshOffsetError` or a budget breach.
- Legacy explicit `numpy`, `vtk_band` and `vtk_full` never call the native kernel (`test_legacy_explicit_backends_remain_isolated`).
- The native path is stricter on bad input: negative `band`, negative `spacing` or a zero-size shape raise. The NumPy path silently accepts these (pre-existing, not counted).

### 4. Real cases (PythonSlicer, `LANG/LC_ALL=en_US.UTF-8`, `PYTHONUTF8=1`)
`auto` resolves to `native_bvh`. The exact `signed_distance_grid` arguments were captured from `run_guide` (`bench_a11_18_real_guide`, block undercut) and replayed. Times are the best of 2 runs.

| Case / grid | Nodes | Band | Sign mismatches | max \|Δφ\| vs `vtk_band` | `n_band` vtk / bvh | `vtk_band` | `native_bvh` | Speed-up |
|---|---|---|---|---|---|---|---|---|
| `real_upper` pipeline grid, 0.23 mm (176×133×105) | 2,457,840 | 3.66 | **0** | **0** | 604,383 / 604,383 | 6.99 s | 0.84 s | **8.3×** |
| same box, 0.38 mm | 554,688 | 6.05 | **0** | **0** | 209,510 / 209,510 | 2.74 s | 0.51 s | **5.4×** |
| `real_lower` raw open IOS (234k faces), unsigned, 0.23 mm | 4,461,816 | 3.68 | — | **0** | equal | 22.45 s | 1.46 s | **15.4×** |
| `real_lower` raw open IOS, unsigned, 0.38 mm | 1,003,968 | 6.08 | — | **0** | equal | 8.26 s | 0.78 s | **10.6×** |
| `real_upper` closed mesh, wider ±20 mm box, signed, 0.23 mm | 3,221,088 | 3.68 | **0** | **0** | equal | 13.48 s | 25.31 s | **0.5×** (P2-1) |
| same, signed, 0.38 mm | 728,460 | 6.08 | **0** | **0** | equal | 5.77 s | 7.65 s | **0.8×** (P2-1) |

`real_lower` never reaches the guide SDF stage on either backend. IOS closing fails with `vòng vá tự cắt khi chiếu`, which is pre-existing and also seen in earlier audits. Its native path was therefore exercised through `unsigned_distance_grid` on the raw open scan. Because φ is bit-identical on the `real_upper` pipeline grid, the downstream guide pipeline gets the same input field.

## Findings

**P2-1 — `auto` now always prefers `native_bvh`, and it is slower than `vtk_band` on some real grids.**
- **What happens:** On the closed `real_upper` mesh with a wider box (±20 mm around the arch median), `native_bvh` took 0.5–0.8× the speed of VTK (25.3 s vs 13.5 s signed at 0.23 mm).
- **Profile:** 2.10M masked queries cost 80 µs each single-threaded, and 11 µs with interleaving at 10 threads (17 µs in raster order, so interleaving does help).
- **Most likely cause:** long closing-cap triangles. The mesh has p99 edge 9.9 mm, max edge 26.9 mm, and 4,460 faces longer than 5 mm. Their AABBs overlap heavily in the median-split BVH (the same design as DentCraft's `dentcraft-mesh` BVH, `LEAF_SIZE = 4`), so culling is poor. The VTK path splits long triangles for its mask (`refine_long_triangles`); the BVH does not.
- **Why it matters:** The "~10×" claim holds on the pipeline grid, but not in general. Other `auto` callers (`crown_tibase`, `bridge`, `offset_mesh`) may regress.
- **Fix:** split long triangles before the BVH build (distance is unchanged), or use a cost heuristic, or benchmark these callers before keeping `auto → native_bvh` unconditional.

**P2-2 — explicit `IVN_BVH_LIB` under `auto` SDF breaks the documented fail-closed rule.**
- `ENVIRONMENT.md` says a missing, corrupt or symlinked explicit `IVN_BVH_LIB` must "báo lỗi ngay (không rơi âm thầm về Python)". The pre-existing `_probe_bvh_backend` / `unsigned_distance_to_mesh` path in the same module does raise.
- The new `resolve_sdf_backend("auto")` and `_abs_distance_with_backend` catch the error, log one warning, and fall back to VTK/NumPy. `test_explicit_native_bvh_fails_closed_and_auto_falls_back` encodes this behaviour.
- Results stay exact, since the fallback backends are exact, so this is not a clinical safety issue. It is a policy contradiction.
- **Fix:** either fail closed under `auto` when `IVN_BVH_LIB` is set, or update `ENVIRONMENT.md` with the Lead's sign-off.

**P2-3 — WP gate FAIL.**
- There is no `S3-PERF-15_DONE.md`, so there are no `BSR_READ` / `OSS_READ` / `BSR_VS_OSS` / `GENERALIZATION` / `REAL_CASES` fields. There is also no `TASK_BOARD` entry.
- `CLAUDE.md` lists a gate FAIL as grounds for rejection, so this blocks the merge.
- Auditor cross-check for the DONE author:
  - BSR D01 (`xDistanceMap`, `CAD!0x18016a650`, L3): exact Euclidean distance within radius R. This WP keeps that semantics; only the execution tier changes.
  - D02 sign: the 3-axis winding is unchanged.
  - `K3_guide_dossier.md` and `R-14` contain nothing BVH-specific (R-14 §78: "giữ SDF").
  - OSS: the `ivn_bvh.cpp` header cites `DentCraft/crates/dentcraft-mesh/src/bvh.rs` (median split, `LEAF_SIZE = 4`).

**P3-1 — stale docstrings.** `signed_distance_grid` still says `None/"auto"` = `vtk_band` (lines 1514–1515). `CrownTiBaseParams.sdf_backend` (`crown_tibase.py:262`) has the same stale text.

**P3-2 — `max_pair_evals` budget.** For `native_bvh` the budget counts mask nodes, not (node, triangle) pairs. This matches the VTK precedent, but per-query cost is not bounded by the budget (80 µs per query observed in P2-1).

**P3-3 — mask transient memory.** Peak is about 18 bytes per voxel: 551 MB at 30M voxels (`MAX_VOXELS_DEFAULT`) with 300k triangles. Most of it is two int64 `bincount(minlength = n_diff)` buffers per chunk plus `astype` copies. Accumulating in int32 (or using `np.add.at`) would cut it by about 4×.

**P3-4 — `crown_tibase` changes indirectly.**
- `resolve_sdf_backend(None)` now returns `native_bvh`. `crown_tibase` passes that string back as an explicit backend, so a library failure at call time becomes `CrownTiBaseError` instead of falling back.
- It also bypasses the tuned R2-5 `vtk_band(max_edge = 0.5, block = 8)` path.
- Results are still exact. Behaviour change only; no test failure was observed in the targeted runs.

Test edits: the existing (non-contract) tests now pin `IVN_DISABLE_NATIVE_BVH=1` to keep their legacy `auto` expectations. This is acceptable.

## Not done / limits
- The full suite was not completed. The run was cut off by the auditor's time limit at about 41%, with **1 unidentified failure**. It may be pre-existing or flaky, but **this is unverified**, which is why the verdict is HOLD.
- Not done: Windows/MSVC build and run, a full end-to-end guide STL A/B, and clinical sign-off.
- Verification level:
  - synthetic and analytic tests;
  - direct PythonSlicer probes on `real_upper` (pipeline grid) and `real_lower` (unsigned, raw IOS).
- RESEARCH ONLY; physician review is still required (`ReviewGraph`).
- All `/tmp/audit_perf15_*` artifacts were deleted.

---

## R2 delta re-audit — `5e4eaaad` → `079f52b5` (19/12/2026)

**Scope:** `git diff 5e4eaaad..079f52b5`, which is `ivn/mesh_offset.py` (+7/−3) and `tests/test_s3_perf_15_bvh_sdf_grid.py` (+12/−5), plus the new `S3-PERF-15_DONE.md`. Per the R2 brief, only the HOLD items were re-checked. The slow full `-n auto` run was not repeated.

### Final verdict: **PASS** — P0 = 0, P1 = 0, P2 = 1 (P2-1, accepted by Lead), P3 = 3

| R1 item | R2 status | Evidence |
|---|---|---|
| **P2-2** explicit `IVN_BVH_LIB` under `auto` | **CLOSED** | See the probe matrix below. `resolve_sdf_backend("auto")` now raises `MeshOffsetError` when the probe fails while `IVN_BVH_LIB` is set. `_abs_distance_with_backend` raises on a runtime `BVHUnavailableError`/`OSError` when `not is_auto or env_lib`. |
| **P2-3** WP gate | **CLOSED** (one merge condition) | `check_wp_gate.py --wp S3-PERF-15` → `OK: WP S3-PERF-15 passed anti-shortcut & anti-overfit gate`. The DONE file has `BSR_READ / OSS_READ / BSR_VS_OSS / REAL_CASES / GENERALIZATION`. **Note:** the DONE file is untracked; it is not in commit `079f52b5`. The Lead must commit it with the merge, or the gate will fail on `main`. |
| Unidentified `F` from the R1 partial run | **Attributed: pre-existing, unrelated** | `test_v2_174_…::test_p1_05` fails identically (`TypeError: 'NoneType' object is not subscriptable`, line 1255) in three runs: (a) `IVN_DISABLE_NATIVE_BVH=1` with no dylib; (b) with `IVN_BVH_LIB`; (c) on a `git archive 20d8c191` (`main`) snapshot where `import ivn` resolved to the snapshot. The test mocks `Path.is_file` / `read_text`, but `real_segmentation.load_segmentation` uses `os.path.lexists` (lines 790/798). That returns `None` and the test crashes. The test file was last changed by `07383077`, and this WP does not touch it. |
| **P2-1** perf on wide grids with long cap triangles | **OPEN — accepted by Lead as non-blocking** | Tracked for future BVH cap-triangle splitting. On real pipeline grids: 5.4–15.4×, 0 sign mismatches, max \|Δφ\| = 0. |
| **P3-1** stale docstring | **CLOSED** for `signed_distance_grid` (now documents `auto → native_bvh → vtk_full/vtk_band → numpy` and fail-closed explicit `IVN_BVH_LIB`) | The `crown_tibase.py:262` comment is still stale (cosmetic, not counted separately). |
| P3-2, P3-3, P3-4 | Open (no code change) | As in R1 |

**Independent fail-closed probe (`.venv`, universal dylib in `/tmp/audit_perf15_r2_lib`, no VTK, no default binary under `native/ivn_bvh/`).** Each cell shows `signed_distance_grid` / `unsigned_distance_grid`.

| `IVN_BVH_LIB` / switches | `auto` / `None` | explicit `native_bvh` |
|---|---|---|
| missing path | MeshOffsetError / MeshOffsetError | MeshOffsetError / MeshOffsetError |
| corrupt file | MeshOffsetError / MeshOffsetError | MeshOffsetError / MeshOffsetError |
| symlink to a valid dylib | MeshOffsetError / MeshOffsetError | MeshOffsetError / MeshOffsetError |
| valid dylib | native_bvh / native_bvh | native_bvh / native_bvh |
| unset (no default binary) | numpy / numpy (clean fallback) | MeshOffsetError / MeshOffsetError |
| valid + `IVN_DISABLE_NATIVE_BVH=1` | numpy / numpy | MeshOffsetError / MeshOffsetError |
| valid + `IVN_USE_NATIVE_CPP=0` | numpy / numpy | MeshOffsetError / MeshOffsetError |

This matches `ENVIRONMENT.md`: an explicit override fails closed, an absent default falls back cleanly, and the opt-out switches take precedence.

The new test section (4) covers fallback when `IVN_BVH_LIB` is unset by monkeypatching `_probe_bvh_backend` to `(True, None)`. That is a reasonable stand-in for "default binary discovered, then fails at runtime".

**Runs (`.venv`, Python 3.14.6, `-o addopts=""`, `IVN_BVH_LIB` = universal dylib, x86_64 + arm64):**
- `tests/test_sdf_backends.py` + `tests/test_s3_perf_15_bvh_sdf_grid.py`: **14 passed, 10 skipped** (VTK-only), 2.1 s.
- SDF and `crown_tibase` callers (`test_mesh_offset.py`, `test_mesh_offset_iso.py`, `test_crown_tibase.py`, `test_s3_perf_2_tibase_sdf_fast.py`): **47 passed, 5 skipped, 0 failed**, 37.9 s.
- `check_wp_gate.py --wp S3-PERF-15`: **OK**.

**Not re-done in R2:** the full-repo `pytest`, the PythonSlicer runs (the R2 delta touches no numeric path; R1 PythonSlicer results stand: 31 passed, plus the real-case probes), Windows/MSVC, and clinical sign-off. RESEARCH ONLY; `ReviewGraph` physician approval is still required. `/tmp/audit_perf15_r2_lib` was deleted.
