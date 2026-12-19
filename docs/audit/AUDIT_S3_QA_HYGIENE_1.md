# AUDIT S3-QA-HYGIENE-1: Step 5, independent (Opus 5.5 High)

- **Audited:** `AUDIT-S3-QA-HYGIENE-1 @ 68a40b79`. **Base:** `main @ 65d939b8`.
- **Diff:** 6 files, +71/-11. There are **0 edits under `tests/contracts/*`** (`git diff 65d939b8..HEAD -- tests/contracts` is empty).
- **Auditor:** Claude Opus 5.5 (High), in a separate session from the author. Date: 2026-12-19.
- **Verification level:** macOS arm64 host. Tests ran in `.venv` (Python 3.14.6, NumPy 2.5.5) and in Rosetta `PythonSlicer 3.9.10` x86_64 (NumPy 1.26.4), both with `LANG/LC_ALL=en_US.UTF-8 PYTHONUTF8=1`, `-o addopts=""` and no `-n`. The auditor also wrote and ran independent cross-architecture bit-exactness probes.
- **Not done:** Windows or Linux runs, a full suite, and `real_lower`/`real_upper`. The last was skipped because the change has no algorithmic content: build flags, tests and one docstring. Nothing here is clinical acceptance.

## Verdict: **PASS** (P0 = 0, P1 = 0, P2 = 1, P3 = 4)

The code and tests are sound, and the core claim is proven better than the author claimed (see section 2). **The merge precondition is still open:** `check_wp_gate.py --wp S3-QA-HYGIENE-1` FAILs because the DONE file is missing (P2-1). The Lead must not merge into `main` until the gate passes.

## 1. Commands and results

| Check | Result |
|---|---|
| `.venv` pytest on the 3 touched test files, env cleared of `IVN_*_LIB` (fresh builds) | **50 passed** in 47.9 s |
| Rosetta `PythonSlicer 3.9.10` pytest on the same 3 files, using prebuilt **universal** `IVN_BVH_LIB` / `IVN_GUIDE_VOX_LIB` / `IVN_SELFINT_LIB` (pytest 8.4.2 installed with `--target /tmp/audit_qa_hyg_pt39`; Slicer itself unchanged) | **45 passed, 5 failed.** All 5 need a working `clang++` at test time and fail with `libxcrun` under Rosetta (P3-4) |
| The same Rosetta run on **base `65d939b8`** (`git archive` snapshot) | **6 failed, 16 errors, 28 passed.** The WP fixed 17 failing items under Rosetta and introduced 0 regressions |
| `build_windows_native_dlls.py --host-verify --strict-warnings` | `OK … toolchain=darwin-clang kernels=3` |
| `check_windows_readiness.py --strict` | 371 files, 0 findings |
| `check_portability.py` | 0 violations |
| `check_wp_gate.py --wp S3-QA-HYGIENE-1` | **FAIL**: missing `outputs/agent_mailbox/to_claude/S3-QA-HYGIENE-1_DONE.md` (P2-1) |

The 5 tests that fail under Rosetta are:
- `test_stale_library_missing_new_symbols_fails_closed`
- `test_strict_warning_free_compile`
- `test_builder_cli_default_tmpdir_and_symlink_rejection`
- `test_builder_macos_universal`
- `test_asan_ubsan_clean_driver`

All 5 pass in native `.venv`.

## 2. FP discipline (closes Opus P2-1 from #117)

**Flags are now consistent.** `build_bvh.py` and `build_guide_vox.py` now use the same flags as `build_selfint.py` on every branch:
- macOS, Linux, MinGW and clang-msvc: `-ffp-contract=off`
- MSVC `cl`: `/fp:precise`

They also match `scripts/build_windows_native_dlls.py`.

**FMA scan with `otool -arch arm64 -tV`.** These are freshly built dylibs, counting `fmadd`, `fmsub`, `fnmadd`, `fnmsub`, `fmla` and `fmls`.

| Library | With the flag (arm64) | Control, built without the flag (arm64) |
|---|---|---|
| `ivn_guide_vox` | **0** | 97 |
| `ivn_selfint` | **0** | not built |
| `ivn_bvh` | **20** | 275 |

All 20 in `ivn_bvh` are **intentional**. They are the explicit `std::fma` calls in the error-free `two_prod` transform (`native/ivn_bvh/ivn_bvh.cpp:244,256`). They inline into `add_prod_two<16/32>` and `add_two_mul_exp16`, and they match exactly 20 `call _fma` sites in the x86_64 slice. `std::fma` is correctly rounded on every architecture, so these calls do not break determinism. The x86_64 slices contain 0 `vfmadd*` instructions. **Unintended contractions: 0.**

**Independent bit-exactness probes** (auditor-written; inputs saved once to `.npz` and loaded identically on both runtimes):

| Library and outputs | `-ffp-contract=off` (this WP) | Control without the flag |
|---|---|---|
| `ivn_guide_vox` `marching_tets`: sphere on and off axis, f32 and f64, SHA-256 of verts+faces | arm64 **==** x86_64 on all 4 cases | arm64 ≠ x86_64 on all 4 |
| `ivn_bvh` `winding_numbers_native`, `batch_unsigned_distance`, `batch_ray_first_hit` (t, face): 4000 queries on a closed UV sphere | arm64 **==** x86_64 on all 4 outputs | arm64 ≠ x86_64 on w, u and t |

The flag achieves its purpose: production numerics from the native kernels are now bit-identical between Apple Silicon and the Rosetta/Intel builds. One expected side effect is that arm64 results move by ULPs relative to earlier builds.

**MSVC note (no finding):** with VS2022 17.0 and later, `/fp:precise` does not contract. The builders do not pass `/arch:AVX2`, so x64 code stays on the SSE2 baseline with no FMA.

## 3. Findings

### P2-1: the WP gate FAILs because the DONE file is missing
`python scripts/check_wp_gate.py --wp S3-QA-HYGIENE-1` reports `Missing DONE file`. Under CLAUDE.md this blocks the merge. The fix is process-only: the author or Lead adds `outputs/agent_mailbox/to_claude/S3-QA-HYGIENE-1_DONE.md` and re-runs the gate. No code change is needed.

### P3-1: the comment justifying the `si[1]` relaxation is inaccurate (`tests/test_s3_perf_6_guide_vox_native.py:714-717`)
The comment blames "1 ULP between arm64/x86_64". The probe shows otherwise. With this WP, the C++ output is bit-identical on both architectures and gives `si = (0, 57)` (f64). The Python `marching_tets` reference gives `(0, 56)` on **both** architectures. The mismatch is therefore C++ (no contraction) against the NumPy reference, not one architecture against the other. On arm64 the old `si == py_si` held only because FMA contraction happened to land on 56.

The relaxation itself is acceptable:
- `si[1]` is only the near-coplanar *candidate* count.
- `si[0] == 0` stays strict for both the C++ and Python output.
- The off-axis sphere still asserts exactly `(0, 0)`.
- Volume parity stays below `1e-4`.

Fixing it means rewording the comment. Optionally, add a test that the native output is identical across architectures (verts+faces hash), because that is what this WP actually guarantees.

### P3-2: reusing a prebuilt library in the fixtures has no provenance or staleness check
The `bvh_lib_path` and `vox_lib_path` fixtures (`test_s3_perf_16…py:64-73`, `test_s3_perf_6…py:55-64`) return `IVN_BVH_LIB` / `IVN_GUIDE_VOX_LIB` whenever the environment sets them, **also in native `.venv`**. A developer shell that exports an old dylib therefore silently tests that binary instead of the current source and flags.

For example, a pre-WP arm64 `ivn_guide_vox` built without `-ffp-contract=off` yields a different `si[1]` and different vertex hashes, and it would still pass.

Two more gaps:
- An invalid env value (symlink, wrong suffix, empty file) silently falls back to a fresh build instead of failing.
- The symlink check covers only the leaf, not the parent chain. This is test-only, so the risk is low.

Suggested fix: reuse only behind an explicit opt-in (for example `IVN_TEST_REUSE_PREBUILT=1`) or when the library is newer than the `.cpp` and the build script, and print the reused path in the pytest report header.

### P3-3: the wrong-library fail-closed check is silently skipped in one Rosetta branch (`test_s3_perf_6…py:602-603`)
This happens when `libxcrun` fails **and** `IVN_BVH_LIB` is not set: `bad_lib = None` and the "does not export" assertions are skipped without `pytest.skip`. The test then reports PASS while covering less.

With `IVN_BVH_LIB` set, the fallback works. In the auditor's Rosetta run the test passed via the fallback: a BVH dylib does not export the `guide_vox` symbols, so it is a valid "wrong library". Suggested fix: call `pytest.skip("libxcrun … no fallback dylib")` instead of passing silently.

### P3-4: Rosetta `PythonSlicer` pytest is still not fully green (5 failures, all pre-existing)
These are the 5 compiler-dependent tests listed in section 1. They hard-fail with `libxcrun` under Rosetta, and they already failed at base. They have no Rosetta guard (the `ENVIRONMENT.md:61` recipe only covers prebuilt libraries).

This is not a regression. However, "Rosetta pytest with prebuilt universal dylibs" is only true for the 45 non-compiler tests. Suggested fix: add a shared `_compiler_usable()` probe that runs a 1-line compile and skips on `libxcrun`, or document an explicit deselect list for the Rosetta run.

### Notes (no finding)
- **`test_p1_05` mock fix is correct.** `load_segmentation` now gates on `os.path.lexists` and `_is_symlink_or_junction` (`slicer/ImplantVN/ImplantVNLib/logic/real_segmentation.py:790-802`). Before the fix, base fails this test in both `.venv` and Rosetta; after it, the test passes. `patch.object(rs.os.path, "lexists", …)` patches the shared `os.path` module, but only inside the `with` block. Symlink rejection is covered by other tests.
- **The `crown_tibase.sdf_backend` docstring now matches** `mesh_offset.resolve_sdf_backend` (`ivn/mesh_offset.py:1020-1040`): native_bvh, then vtk_full or vtk_band, then numpy. The change is comment-only with no behavior change (closes Opus P3-1 from #116).

## 4. Reproducibility (auditor artifacts are outside the repo)
- Built dylibs: `/tmp/audit_qa_hyg.ymUz/{bvh,vox,selfint}_{arm64,x86_64,universal}.dylib` and `*_nocontract_off_universal.dylib`.
- Probes: `/tmp/audit_qa_hyg_probe/probe_{si,hash,bvh}.py`. Base snapshot: `/tmp/audit_qa_hyg_base`.
- This report is the only file the audit changed in the worktree.
