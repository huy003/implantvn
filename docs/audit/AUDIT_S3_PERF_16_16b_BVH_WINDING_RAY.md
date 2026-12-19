# AUDIT — S3-PERF-16 (`4f4fc85e`) + S3-PERF-16b (`ff881863`): native C++17 winding numbers + BVH first-hit ray wired into `ivn/guide_body.py`

- Auditor: Claude Opus 5.5 (independent session from a different vendor than the author), 2026-12-19
- Scope: detached worktree `AUDIT-S3-PERF-16b` @ `ff881863` vs merge-base `20d8c191` (7 files, +3033/−116)
- **VERDICT: PASS — P0 = 0, P1 = 0, P2 = 1, P3 = 5** (no merge blockers; the P2 is a one-line build-flag follow-up)
- Level of verification: synthetic + adversarial probes + **PythonSlicer 3.9.10 (Rosetta x86_64) on `real_upper` AND `real_lower`**. Not run on Windows. No clinical acceptance.

## 1. Evidence summary

| Check | Result |
|---|---|
| Build: universal `libivn_bvh.dylib` (arm64+x86_64) via `native/ivn_bvh/build_bvh.py --arch universal` | OK. Exports `ivn_bvh_batch_unsigned_distance`, `ivn_bvh_winding_numbers`, `ivn_bvh_batch_ray_first_hit` |
| `.venv` (Py 3.14, `ivn` → this worktree) pytest: `test_s3_perf_4_bvh_native`, `test_s3_perf_4b_5b_cpp_wiring`, `test_s3_pkg_3_win_native_dll_packaging`, `test_s3_perf_16_bvh_winding_and_ray`, `test_s3_perf_16b_guide_winding_ray_wiring`, `test_s3_perf_3_guide_build_phase1` | **62 passed**, 0 failed (197.9 s) |
| PythonSlicer 3.9.10 pytest `test_s3_perf_16b_guide_winding_ray_wiring.py` (`IVN_BVH_LIB` = universal lib) | **16 passed** |
| PythonSlicer pytest `test_s3_perf_16_bvh_winding_and_ray.py` | Fixture/strict-compile tests error because `clang++ -arch x86_64` cannot load `libxcrun` under Rosetta. This is an **environment limit, not a code defect**. The x86_64 kernels were checked under PythonSlicer by the independent probes in §2 instead. |
| `scripts/build_windows_native_dlls.py --host-verify --strict-warnings --json` | **PASS**, `warnings: ""`, all 3 bvh symbols verified (flags include `-ffp-contract=off`) |
| ASan + UBSan harness (`-fsanitize=address,undefined -fno-sanitize-recover`) | **0 findings**. Covered: n_threads ∈ {0,1,2,7,300}; 64 coincident duplicate faces (rescan path with >32 ties); zero, subnormal (4.9e-324) and axis-aligned directions; own_vertex/own_face mixes; ±1e300 and 1e-200 scales; n_faces = 1; all ABI codes 0/1/2/3/4/5/6/7 |
| TSan harness (same driver) | **0 data races** |
| `git diff 20d8c191 HEAD -- tests/contracts` | **0 edits** |
| `check_windows_readiness.py --strict` | 371 files, 0 findings |
| `check_portability.py` | 0 violations |
| `check_wp_gate.py --wp S3-PERF-16b` | **OK** |
| `check_wp_gate.py --wp S3-PERF-16` | FAIL: there is no `S3-PERF-16_DONE.md`. The combined DONE file covers both WPs (see P3-5). |

## 2. Independent probes (written by the auditor, not the author's tests)

### 2.1 Do BVH ray traversals ever miss a hit? (`ivn_bvh_batch_ray_first_hit`)
The probe is a pure-Python scalar mirror of `ray_triangle_hit`. CPython floats do not fuse operations, so it matches the native arithmetic operation for operation. It brute-forces **every** face, with no BVH, then applies the exact `first_hits` selection rule:
- t1 = min tt
- window = tt ≤ min(reach, t1 + t_min)
- keep faces with cos > 0, pick the smallest cos, break ties by the lowest face id.

Meshes: a UV sphere, an axis-aligned grid box with subdivided faces, and a tetrahedron with **40 duplicate coplanar exit faces** (exercises the >32 rescan). Each mesh was tested under identity, a random SE(3) pose, and SE(3) poses with **±1000 mm offsets**.

Ray classes:
- grazing rays along face edges, perturbed by 1e-16..1e-8
- rays from a vertex toward the centroid, with `own_vertex` set
- axis-aligned rays with |d| from 1e-6 to 1e3
- rays aimed exactly through mesh vertices or edges

| Runtime | Rays | Bit-exact mismatches (t1 or face) |
|---|---|---|
| PythonSlicer x86_64 slice (no FMA), `n_threads=3` | 2880 | **0** |
| `.venv` arm64 slice built by `build_bvh.py` (FMA contraction, see P2-1) | 2880 | 1052 (all ULP-level t1 differences and tie flips) |

**Conclusion:** on a non-FMA build the padded AABB-BVH, the `best_t1 + t_min` pruning and the >32-tie rescan reproduce the brute-force answer **bit for bit**, including grazing, axis-aligned, far-origin and through-vertex rays. Zero false negatives were observed.

Analytic check of the padding: the barycentric tolerance (u, w ≥ −1e-9, u + w ≤ 1 + 1e-9) can push an accepted hit at most about 3e-9·max_edge outside its triangle. Since max_edge ≤ diag, that is ≤ 3e-9·diag, which is below the box pad of 4e-9·max(diag, 1). The slab ±16 eps pad covers rounding in the box test.

A second probe compared native output with a vectorised numpy brute force. Its mismatches were confined to rays lying in a face plane (det just above 1e-14), where numpy einsum/BLAS rounding is itself noise. Face mismatches between native and numpy were tie-breaks only (|Δcos| ≤ 3.3e-16).

### 2.2 Winding numbers (`ivn_bvh_winding_numbers` vs `_winding_numbers`, NumPy path)
4000 probe points over the sphere and grid box under 4 poses, including ±1000 mm offsets:

| Point class | max abs(Δw) |
|---|---|
| Random interior/exterior + 1e-7 mm off-surface | **1.5e-14** (x86_64) / 6.3e-14 (arm64) |
| Exactly on a vertex / edge / face (measure-zero set) | 623 points with abs(Δw) > 1e-9 (273 vertex, 327 edge, 23 face). See P3-1. |

### 2.3 W-1..W-4 semantics of `min_wall_thickness` (PythonSlicer, real_upper exported guide, 48,316 triangles)

| Mode | min py | min native | max abs(Δper) | stats equal | Speed |
|---|---|---|---|---|---|
| gate (`fail_below=2.9`, samples, `fail_fast`) | 2.6967980551538147 | 2.6967980551538147 | 3.6e-15 | yes | 6.6× |
| full samples (162,930 values, retry paths active) | same | same | 4.0e-15 | yes | 10.3× |
| `cap = 5`, no fail limit | same | same | 4.4e-15 | yes | 2.3× |
| same guide, 300 faces deleted (open mesh) | 0.8519359610277694 | identical | 4.0e-15 | yes: `n_invalid=5` | |
| same guide, 500 faces flipped | 0.2048492990055713 | 0.20484929900557136 | 4.0e-15 | yes: `n_invalid=1451` (bound path) | |
| 0.005 mm slab at (+1000, −1000, +500) | 0.0049999999999954525 | identical | 0 | yes: `n_sub_eps=56` | |
| `_winding_numbers`, 200 probes | | | abs(Δw) = 3.3e-16 | | 32.1× |

This confirms the rest of the wiring preserves the W-1..W-4 semantics on these cases:
- `sheet_distance` refinement, `inward`, `bound`
- `n_invalid`, `n_sub_eps`, `n_unbounded`
- `fail_fast`
- single-pass `full_reach`, and retry batching via `np.fmax.at`, which is order-independent

### 2.4 Real cases: `bench_a11_21_guide_speed.py --spacing 0.23` (PythonSlicer 3.9.10)
Both runs used `IMPLANTVN_DEMO_BUNDLE_DIR=.../outputs/demo_bundles`. Patient data was read only; nothing was committed.

| Case | `IVN_DISABLE_NATIVE_BVH=1` | Native `IVN_BVH_LIB` | Δ |
|---|---|---|---|
| real_upper | EXPORTED, 48,316 tris, closed manifold, 1 component, 0 self-intersections, `min_thickness_mm=2.645554447684791`; build 13.5 s, sleeve_model 2.5 s, total 17.0 s | EXPORTED, identical topology and checks, `min_thickness_mm=2.6455544476847908`; build 8.2 s, sleeve_model 1.3 s, total 10.5 s | **abs(Δmin) = 4.4e-16 mm**; build 1.65×, total 1.62× |
| real_lower | BLOCKED_FAIL_CLOSED, wall 2.5812 mm < 3.0 − 0.3988; 35.4 s | **identical** BLOCKED_FAIL_CLOSED, 2.5812 mm; 28.0 s | same gate decision; 1.26× |

## 3. Line-level review notes (no defects unless listed in §4)
- **ABI and validation** (`ivn_bvh.cpp:2049-2355`)
  - Null, count, n_threads, scalar, non-finite, index and capacity checks all run before any allocation.
  - own_vertex/own_face are range-checked to [−1, n).
  - `t_min > 0` and `reach > t_min` are enforced, as are `n_rays == 0` and `n_queries == 0`.
  - `try/catch(...)` returns 8. `ThreadJoinGuard` joins already-started workers when thread creation throws.
  - Python's `_raise_native_error` maps 8 → `RuntimeError` and every other code → `ValueError`.
  - `guide_body` catches only `BVHUnavailableError`, which is raised before any native call, so a mid-run fallback cannot double-count `n_sub_eps`. `ValueError` and `RuntimeError` propagate (tested in `test_errors_not_swallowed`).
- **Stack bounds:**
  - Traversal pushes at most +1 net per level, and BVH depth is ≤ 29 for 2^30 faces, against `kMaxStackDepth = 128`.
  - The 32-entry tie buffer never overflows: entry 33 onward sets `need_tie_rescan`, and an exact allocation-free second traversal over [t_min, final_win] then picks the face.
- **Slab test:** zero and subnormal directions use a division path with a finite-inverse guard. A ray with zero direction returns a miss (inf, −1), the same result as Python, where det = 0.
- **Determinism:** each ray or query is computed independently and the thread split is contiguous, so output is bit-identical for any `n_threads`. Tests cover this, and ASan/TSan were clean across thread counts.
- **Lazy Python state:** scipy, `TriIndex` and `_vtk_ray_candidates` are built only on fallback. `IVN_DISABLE_NATIVE_BVH` accepts `1/true/yes/on`, ignores case and whitespace, and is re-read on every call.
- **Single-pass `full_reach`:**
  - Rays found at reach_k in the old multi-pass loop already had their global first hit t1.
  - The only semantic change is that the face window is no longer clipped at reach_k when t1 ∈ (reach_k − t_min, reach_k]. That is a ≤ 1e-9·diag sliver, and native is the self-consistent variant there.
  - The old Python broadphase (VTK pad 2e-9·diag / KD spheres) is at most as complete as the exact BVH.
- **Clean-room and OSS cross-check:**
  - `opensource/DentCraft/crates/dentcraft-mesh/src/bvh.rs` uses `LEAF_SIZE = 4`, median split on the longest axis (l.46-68) and `raycast`/`ray_box` (l.107-202). The C++ is an independent re-implementation with no copied code.
  - `ALGORITHM_TRANSFER_MATRIX.csv` D02 (winding/sign) and E04 (guide body sequence, BSP!0x140b0f150) are consistent with this being a pure performance change of ImplantVN's own measurement.
  - `K3_guide_dossier.md` l.66 (BSP!0x1402567f0 "độ dày tối thiểu"), l.100-102 (`DrillGuideWallThickness`).
  - `R-14_blueskyplan_deep_l3.md` was spot-checked.
  - No clinical threshold or constant was changed: `_RAY_*`, `_OPPOSING_COS`, `_RETRY_MIN_COS` and `_CONE_DEG` are all untouched.

## 4. Findings

### P2-1: the macOS dev build of `ivn_bvh` allows FMA contraction, so arm64 results drift at ULP level from x86_64/Windows and from the Python reference
- **Where:** `native/ivn_bvh/build_bvh.py:95-107` (and the Linux branch at l.214). This gap predates these WPs, but the new kernels' "exact parity / bit-identical" claims depend on it.
- **What:** unlike `native/ivn_selfint/build_selfint.py:148` and `scripts/build_windows_native_dlls.py` (`-ffp-contract=off`, `/fp:precise`), `build_bvh.py` does not pass `-ffp-contract=off`. Apple clang on arm64 therefore emits **268 fused fmadd/fmsub** instructions in the dylib; the x86_64 slice has 0.
- **Effect:**
  - Möller-Trumbore t1, u and w and the VOS winding results differ at ULP level between the dev Mac (arm64, which is what `.venv` tests load) and the Windows workstation or PythonSlicer under Rosetta.
  - Cos ties can flip the chosen exit face.
  - Probe §2.1 shows 1052/2880 bit mismatches on arm64 versus 0 on x86_64.
  - Clinical impact is nil (ULP), but cross-platform reproducibility and the "exact" claim only hold for non-FMA builds.
- **Fix:** add `-ffp-contract=off` to the macOS/Linux flags in `build_bvh.py`, plus `/fp:precise` on the MSVC branch, mirroring `build_selfint.py`.

### P3-1: winding numbers for points exactly on the surface differ between native and the NumPy path
For a query that sits exactly on a vertex, edge or face:
- **NumPy path:** it evaluates `atan2(±0/noise, 0 or <0)`, giving essentially random multiples of 0.25.
- **Native:** the exact-vertex guard returns about 0.5 (0.46–0.48 on the sphere).

Native is the better-defined of the two, but it is not "parity". There is a consequence for the bore-patency gate (`guide_pipeline.py:1456-1457`, abs(wn) > 0.5): a probe lying exactly on material would now read about 0.47, so it passes, where NumPy noise might have failed it. This is a measure-zero event, and the same gate path is independently guarded by the exact `min_rho_clipped` check. Documenting the behaviour is enough.

### P3-2: `_winding_numbers` now raises `ValueError` for non-finite queries instead of returning NaN
`guide_pipeline.py:619-621` expects NaN and turns it into `GuideError("Không xác định được phía trong mô hình")`. With native enabled, a NaN centre raises `ValueError("queries contain NaN or Inf")`. The result is still fail-closed but the exception type changes; this is unreachable with validated placements.

### P3-3: the BVH or WindingTri table is rebuilt on every call
`rays()` rebuilds the BVH on every call (up to 4 times per `min_wall_thickness`: vertex, vertex retry, samples, sample retry), and every `_winding_numbers` call rebuilds its table. That costs milliseconds at 48k faces; caching it is optional.

### P3-4: an explicit `IVN_BVH_LIB` that is missing or corrupt falls back silently
The process falls back to the repo-default candidates or to Python, logging only at DEBUG (`_native_bvh_module`). This is the loader behaviour from S3-PERF-4 and it is safe, because the Python path is exact. However, a workstation could quietly lose the 1.6× speedup. Consider a one-time INFO/WARNING when `IVN_BVH_LIB` is set but not used. Also note that a stale pre-S3-PERF-16 DLL (distance symbol only) now fails `_configure_library` as a whole, so the Windows bundle **must be rebuilt** or `batch_unsigned_distance` acceleration is lost as well. The packaging test is already updated.

### P3-5: process: the DONE file is uncommitted and S3-PERF-16 has no DONE file of its own
`outputs/agent_mailbox/to_claude/S3-PERF-16b_DONE.md` is untracked (`??`), and there is no `S3-PERF-16_DONE.md`, so `check_wp_gate.py --wp S3-PERF-16` FAILs while `--wp S3-PERF-16b` passes. The Lead should commit the combined DONE file and record in DECISIONS.md that the 16b gate covers 16.

The DONE file's speed figures are reproduced in direction and magnitude:
- DONE: total 14.2 → 10.6 s
- this audit: total 17.0 → 10.5 s on real_upper
- real_lower: same fail-closed 2.5812 mm on both backends, 35.4 → 28.0 s

## 5. Hygiene
All `/tmp/audit_perf16b_*` artifacts have been removed: the lib, probes, ASan/TSan harness, bench outputs and logs. No source, test or config file was modified; the only write is this report.
