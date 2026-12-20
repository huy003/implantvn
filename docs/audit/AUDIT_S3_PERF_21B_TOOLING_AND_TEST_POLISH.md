# AUDIT S3-PERF-21B: Tooling and Test Polish (closes Opus #129 P2-1..P3-2 + stale S2-3 mock)

- **Auditor:** Opus 5.5 High (independent, Step 5). This auditor did not write the code under audit.
- **Target:** `AUDIT-S3-PERF-21B @ 163c7948`, base `main @ 61816d59`
- **Date:** 2026-12-20
- **Verification tier:** `.venv` arm64 pytest, Rosetta `PythonSlicer` 3.9.10 pytest, CLI probes in real `/tmp` and `/private/tmp`, and static gates. Nothing in this WP changes the algorithm or its output, so I did not repeat a `real_lower`/`real_upper` run. This is not a Windows run, a Slicer GUI run or clinical acceptance.

## VERDICT: **PASS**: P0 = 0, P1 = 0, P2 = 0, P3 = 2 (both non-blocking)

## 1. Scope

`git diff 61816d59..HEAD --name-only` lists exactly 4 files:
`ivn/reg.py`, `scripts/build_native_kernels.py`, `tests/test_s2_3_dashboard_and_session_roundtrip.py`, `tests/test_s3_perf_21_autoreg_and_native_build.py` (+215/−10).
- The diff touches **0** files under `slicer/` and **0** under `tests/contracts/*`.
- All 4 files parse with `ast.parse(..., feature_version=(3, 9))`.

## 2. Closure of the #129 findings

| #129 finding | Fix | Independent evidence |
|---|---|---|
| P2-1 build into `/tmp` rejected on macOS | `_is_canonical_darwin_root_symlink` allows only `/tmp`, `/var` and `/etc` as *ancestors* (`path != target`), and only on `darwin`. The `readlink` target must normalise to exactly `/private/<x>`, and `/private` and `/private/<x>` must be real directories (lstat, not links). | `--out-dir /tmp/audit_s3_perf_21b_test --verify --json` gave `ok/built/verified: true`, rc=0 (universal2). Fail-closed (`ValueError`, rc=1) in all of these cases: out-dir is a symlink under `/tmp` and under `/private/tmp`; a symlinked parent (`linkdir/sub`, `linkdir/newsub`) under both; a `$HOME/../../tmp/...` traversal; a target that is itself a symlink. Direct `_validate_target` calls reject `/tmp` as the target, `//tmp/...`, `/TMP/...`, a spoofed `readlink`, and `sys.platform="linux"`. |
| P2-2 Rosetta build test failure | The test skips only when all of these hold: Rosetta (`sysctl.proc_translated == 1`), the error is in `{BVH,SelfInt,GuideVox}BuildError`, and `clang++ --version` fails with libxcrun/rosetta/bad-cpu. If prebuilt libraries exist (in `ROOT/native` or via `IVN_*_LIB`), it runs `--check --json` on them first. | PythonSlicer skips with `(libxcrun)`. When I built universal2 libs into a temporary directory and set `IVN_*_LIB`, the skip message became `...; prebuilt --check passed` (Rosetta x86_64 loaded the universal2 libs). The mock test confirms that a non-Rosetta build error and a Rosetta `ValueError` still fail. |
| P3-1 bad `IVN_REG_WORKERS` | Unset or blank → cap. A value that is not an integer → `_LOGGER.warning` and returns 1. An integer is clamped to `[1, cap]`. | Test covers `""`, `"   "`, `"-3"`, `" 4 "`, `"2.5"`, `"oops"` and the warning record. |
| P3-2 `_nearest_within` radius | Rejects `bool`/`np.bool_`, non-numeric values (including 0-d arrays, `str`, `None`), NaN and negatives (including `-inf`). Keeps `0`/`0.0`/`-0.0`. `+inf` → unbounded query. | My probe: `0`, `np.float32`, `np.int64`, `inf` and `np.inf` are accepted, and `+inf` matches `tree.query`. `np.True_`, `False`, `"1"`, `None`, `np.array(.5)`, `float32 nan` and `-1e-300` all raise `ValueError`. All production call sites (`reg.py:1676`, `reg_auto.py:1085`, `reg_init_triplet.py:416/443/454`) pass Python floats from constants or validated inputs, so none can reach the new error. |
| Stale S2-3 mock | `assert_called_once_with(user_initiated=False)` | Passes on both runtimes. |

Removing `tmp_path.resolve()` in `test_isolated_build_and_verify` means the real build now goes through the allowlist path (`/var/folders` → `/private/var`). That is extra coverage and does not weaken the check.

## 3. Test runs (`-o addopts=""`, no `-n auto`)

- `.venv` (arm64), `PYTHONUTF8=1`: `test_s3_perf_21_autoreg_and_native_build.py`, `test_s2_3_dashboard_and_session_roundtrip.py`, `test_reg_auto.py`, `test_reg_init_triplet.py` → **63 passed**.
- Rosetta `PythonSlicer` 3.9.10 (x86_64, `proc_translated=1`) with `PY_CACHED` and UTF-8 env: `test_s3_perf_21...` + `test_s2_3...` → **42 passed, 1 skipped** (`test_isolated_build_and_verify`: libxcrun, which is the intended P2-2 behaviour).
- Static gates: `check_windows_readiness.py --strict` → 373 files, 0 findings (rc=0). `check_portability.py` → 0 violations (rc=0). `check_wp_gate.py --wp S3-PERF-21B` → passed (rc=0).
- Cleanup: removed `/tmp/audit_s3_perf_21b_test`, `/tmp/audit_s3p21b_neg` and `/tmp/audit_s3_perf_21b_prebuilt`. I did not modify or commit any product code.

## 4. Findings (non-blocking)

- **P3-1 (`ivn/reg.py:1534`):** The warning fires on *every* `_reg_workers()` call, not once per process. A misconfigured `IVN_REG_WORKERS` will therefore print the same warning many times during one auto-registration (ICP stages, short ICP, triplet scoring). The behaviour stays correct (serial). Optional fix: deduplicate with a module flag or `functools.lru_cache` on `raw`.
- **P3-2 (`ivn/reg.py:1568-1572`):** `_nearest_within` raises a bare `ValueError`. Elsewhere this module fails closed with `RegistrationError`, which does not subclass `ValueError`. Today only internal callers use it, so the error cannot be reached from user input. Align the exception type if `_nearest_within` is ever exposed.

Informational: the worktree has no `ROOT/native/*` prebuilt libraries, so the default Rosetta run skips without a `--check`. This is the specified behaviour ("if present"), and I exercised the prebuilt path separately (§2).
