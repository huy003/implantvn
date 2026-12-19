# AUDIT — Cluster B: S3-PKG-1 (Repo Packaging Readiness) + S3-PKG-2 R2 (Path A Windows Installer, DoD #10)

| Field | Value |
|---|---|
| Work Packages | `S3-PKG-1` (`70e849ba`) + `S3-PKG-2` R2 (`e13bef20`), stacked |
| Audited SHA | **`e13bef20`** (`e13bef2073ff9c57fa77b77d026ef527257b25d2`), detached HEAD |
| Stack | `main @ f5403e46` → `4efb6cf4` → `7ed90c5b` → `70e849ba` (S3-PKG-1) → `6dfdfd25` → `355e5658` → `e13bef20` (S3-PKG-2) |
| Prior audit | `AUDIT_S3_PKG_2_WIN_INSTALLER.md` (FAIL on `0fb07f60`, 0 P0 / 1 P1 / 4 P2 / 6 P3) |
| Rulings | Opus Step 2 `R-PKG1-1..5`, `R-PKG2-1..13` |
| Auditor | `Claude Opus 5.5 High · max5x` (independent cross-ecosystem Step 5) |
| Date | 2026-12-19 |
| Mode | Read-only on source and tests. This report is the only file written. |
| Evidence level | Static review, macOS `.venv` (Python 3.14.6) tests and gates, plus a **native compile of the C SHA-256 routine** (clang, macOS). Windows-native MSVC/MinGW compile of `dibix_launcher.c`, the ISCC build and the README §6 VM smoke are **still pending on Windows hardware** (`platform_verified_windows: false`). No `real_lower`/`real_upper` run; that does not apply to an installer WP. |

## VERDICT: PASS

**P0: 0 | P1: 0 | P2: 0 | P3: 5** (plus 3 uncounted nits and 1 process note)

The prior P1 (`--mode clinic` rejected) is closed, and a live cross-contract test now covers it. All 4 prior P2s and the required P3s (P3-1/2/3/6) are closed and verified in code. `R-PKG1-1..5` are all satisfied. The remaining findings are P3 hardening and robustness items; none blocks merge.

---

## 1. SHA and scope (Checklist §1)

| Check | Result |
|---|---|
| `git rev-parse HEAD` | `e13bef2073ff…` ✅ |
| `git diff --stat f5403e46..HEAD` | **Exactly 14 files**, +5895 / −17 ✅ |
| S3-PKG-1 (8) | `pyproject.toml`, `slicer/ImplantVN/CMakeLists.txt`, `ImplantVNLib/logic/app_paths.py` (new), `ImplantVNLib/logic/launcher.py`, `scripts/Launch_ImplantVN.bat`, `scripts/launch_implantvn_chairside.py`, `tests/test_s3_pkg_repo_readiness.py` (new), `tests/test_v2_26_launcher.py` ✅ |
| S3-PKG-2 (6) | `packaging/windows/launcher/dibix_launcher.{c,rc}`, `packaging/windows/dibix_studio.iss`, `packaging/windows/build_installer.ps1`, `packaging/windows/README_PACKAGING.md`, `tests/test_s3_pkg_windows_installer.py` ✅ |
| `tests/contracts/*` | 0 changes ✅ |
| Worktree | Clean apart from the untracked prior audit file and this report |

## 2. Independent verification (Checklist §3)

| Command / probe | Result |
|---|---|
| `pytest -o addopts="" -q tests/test_s3_pkg_windows_installer.py tests/test_s3_pkg_repo_readiness.py tests/test_v2_26_launcher.py tests/test_v2_63_windows_utf8_and_gpu_bootstrap.py` (serial, no `-n auto`) | **57 passed** in 55.2 s |
| `scripts/check_portability.py` | `OK: 0 portability violations found.` |
| `scripts/check_windows_readiness.py --strict` | `344 files, 0 findings (strict)` |
| `scripts/dibix_windows_package_check.py --json` | rc=0, `overall_status: PASS`, `platform_verified_windows: false`, `evidence_tier: ESTIMATED` |
| `scripts/check_wp_gate.py --wp S3-PKG-1` / `--wp S3-PKG-2` | FAIL, only because `outputs/agent_mailbox/to_claude/S3-PKG-{1,2}_DONE.md` is missing. These hand-off files are created at Lead merge time; this is not a code defect (see §5). |
| **Native C SHA-256 KAT** (my own probe) | I extracted lines 138–272 of `dibix_launcher.c` (`dibix_sha256_ctx`, `kSha256K`, `sha256_transform`, `dibix_sha256`) **verbatim**, compiled them with `cc -O2 -Wall` (no warnings), and compared against `hashlib` for `S-1-5-18`, `S-1-5-21-3623811015-3361044348-30300820-1013`, and `b"x"*n` for n ∈ {0, 55, 56, 63, 64, 65, 119, 128}. **All MATCH.** The `u_<12hex>` bucket is therefore `sha256(SID_ascii)[:6].hex()`. |
| Mode contract probe | `launcher.MODES == ('demo','audit','clinic')`. `parse_args(['--','--mode',m,'--headless-smoke'])` succeeds for `demo` and `clinic`. `--mode clinic --case real_lower` → `SystemExit 2`. `--mode bogus` → `SystemExit 2`. `build_command(mode='clinic', case='real_lower')` → `ValueError`. `build_command(mode='clinic')` contains `--ignore-slicerrc` and `--disable-settings`. |
| Crash-log probe (R-PKG1-4) | 13 crashes raised with message `C:\cases\Nguyen Van A\scan.dcm NGUYEN_VAN_A_PATIENT`. Result: **10 files kept**. JSON keys are exactly `{schema, timestamp_utc, exception_type, frames}`, frame `__main__:<module>:7`, **no message text and no locals leaked**. |
| `CMakeLists.txt` coverage | 100/100 `ImplantVNLib/**/*.py` listed, 0 missing, 0 extra ✅ |
| `app_paths.py` imports | `__future__, dataclasses, os, pathlib, sys, typing` only (stdlib) ✅ |

### Encoding / AST

| File | Non-ASCII bytes | Line endings | BOM |
|---|---|---|---|
| `build_installer.ps1` | 0 | **CRLF 1222/1222** | no ✅ |
| `dibix_launcher.c` | 0 (Vietnamese strings are `\uXXXX` escapes) | LF | no ✅ |
| `dibix_launcher.rc` | 0 | LF | no ✅ |
| `dibix_studio.iss` | 0 | LF | no ✅ |

`ast.parse(feature_version=(3,9))` passes for all 6 Python files touched. All have 0 bare `except:`. The 8 `except …: pass` handlers in `launcher.py` already exist in the base (`f5403e46` also has 8), so this branch adds none.

---

## 3. Closure of prior AUDIT_S3_PKG_2 findings

| ID | Status | Evidence |
|---|---|---|
| **P1-1** `--mode clinic` rejected | ✅ **CLOSED** | `launcher.py:18` `MODES = ("demo","audit","clinic")`. `build_command` raises on clinic+case (`:272-273`); `parse_args` calls `parser.error` on clinic+case (`:302-303`). `ChairsideWindow.start` re-checks clinic+case, maps `effective_mode = "audit"` for clinic, and the post-start invariant compares against `effective_mode`. The live test `test_launcher_modes_cross_contract_with_python_launcher` extracts the C default and `wcscmp` modes plus the `.iss` `[Icons]` modes and runs them through the real `parse_args`; it passes. |
| **P2-1** runtime pins / Slicer identity | ✅ CLOSED | `.ps1` fails closed unless `PreInfo.python -like "3.9.*"`, `numpy -eq "1.26.4"`, `pydicom -eq "2.4.4"`. Constraints are hard-pinned (no fallback to the runtime's versions). `Get-SlicerRuntimeVersion` (probe `slicer.app.applicationVersion` → ini → `SlicerApp-real.exe` VersionInfo) must equal `5.8.1` unless `-AllowUnverifiedSlicerVersion` is passed. Both override flags are recorded in `BUILD_MANIFEST.json`. |
| **P2-2** non-atomic ACL / unhardened root / subdirs | ✅ CLOSED (residual hardening in P3-A) | `create_security_attrs_from_sddl` uses `ConvertStringSecurityDescriptorToSecurityDescriptorW`, and `CreateDirectoryW(path, &sa)` applies the DACL atomically to `u_<12hex>` (`D:P(A;OICI;FA;;;<SID>)(SY)(BA)`). `ensure_private_subdir` does the same for `logs, cases, config, reports, seg, tmp, cache`, then runs `verify_private_dacl` (owner ∈ {user, SY, BA}, `SE_DACL_PROTECTED`, allow-only ACEs, user FA with OI+CI), falling back to icacls and re-verifying. `C:\DIBIXData` is created with `D:P(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;;0x001200ad;;;BU)` and checked by `verify_shared_data_root_dacl` (BU: no inherit flags, none of `FILE_ADD_FILE`, `DELETE_CHILD`, `WRITE_DAC`, `WRITE_OWNER`, `GENERIC_*`). `.iss` `PrepareToInstall` pre-creates and icacls-hardens `C:\DIBIXData` in admin mode, failing the install when paths are non-ASCII. |
| **P2-3** shared tmp wipe race | ✅ CLOSED (residual edge in P3-C) | Per-instance `tmp\p_<pid>_<16hex ticks>` is created with `CREATE`-style retry (`ERROR_ALREADY_EXISTS` → next tick, max 16) and the SDDL in shared mode. `reap_stale_instance_tmp_dirs` uses a strict name parser, skips self, skips reparse points, and reaps only when `OpenProcess` fails with `ERROR_INVALID_PARAMETER` or the exit code ≠ `STILL_ACTIVE`; any other uncertainty means "alive". On exit and on every error path after creation, `cleanup_instance_tmp` removes only this instance's directory. The launcher `WaitForSingleObject(pi.hProcess, INFINITE)` before cleanup. |
| **P2-4** tests string-only | ✅ CLOSED | (a) The live mode cross-contract test (above). (b) The SHA-256 KAT test parses `kSha256K` and the initial state from the C file, checks them against FIPS 180-4 constants recomputed from primes, checks padding/length-encoding tokens, and runs a Python mirror against `hashlib` at the boundary lengths. My native-compile probe goes further and confirms the actual C code. |
| **P3-1** runtime `PIP_*` env | ✅ CLOSED | `set_env_required(L"PIP_NO_INDEX", L"1")`, `PIP_DISABLE_PIP_VERSION_CHECK=1`, failing closed with exit 4. |
| **P3-2** optional matplotlib | ✅ CLOSED | A non-DryRun build fails closed without `-MatplotlibWheelDir` unless `-AllowNoMatplotlib` is passed (checked at entry and again at Step 3). `allow_no_matplotlib` and `matplotlib_installed` are written to the manifest. |
| **P3-3** stale `{app}\config` | ✅ CLOSED (see P3-D) | `[InstallDelete] Type: filesandordirs; Name: "{app}\config"`. |
| **P3-4** postinstall `workstation_check.py` bypasses isolation | ⚪ OPEN (P3, carried) | `.iss` `[Run]` still calls `PythonSlicer.exe` directly. It is `unchecked` by default. |
| **P3-5** WP gate DONE file | ⚪ Process note | Created by the Lead at merge time; not counted. |
| **P3-6** env override in shared mode | ✅ CLOSED | In the `is_shared_data_root` branch, `DIBIX_LOG_DIR`, `DIBIX_REPORTS_DIR`, `IVN_CLINIC_CASE_DIR`, `IVN_REAL_{CATALOG,UNLOCK,PRICE}_FILE` and `IVN_SEG_HOME` use `set_env_required` (overwrite; exit 4 on failure). The ASCII branch keeps `set_env_if_unset`. |

## 4. R-PKG1-1..5 (S3-PKG-1)

| Ruling | Status | Evidence |
|---|---|---|
| R-PKG1-1 single source of paths | ✅ | `app_paths.py` is stdlib-only and frozen-dataclass based. It derives `cases/config/seg/logs/reports/tmp/demo_bundles`, rejects NUL and any symlink or reparse point (`st_file_attributes & 0x400`) across the whole chain (macOS `/var`, `/tmp`, `/etc` → `private/*` allowed only when `readlink` matches), and `apply_data_root_env` writes only unset or blank keys. The chairside script loads it by file path, so `ImplantVNLib.logic.__init__` is not imported, and calls it at the top and again with `create_dirs=True` in `main`. The C launcher exports `DIBIX_DATA_ROOT` plus compatibility vars. |
| R-PKG1-2 `--ignore-slicerrc --disable-settings` | ✅ | `launcher.build_command`, all 4 `Launch_ImplantVN.bat` invocations, and `dibix_launcher.c`. `test_v2_26_launcher.py` asserts both. |
| R-PKG1-3 `.bat` portable probe + log | ✅ | `%IMPLANTVN_ROOT%\slicer-runtime\Slicer.exe` is probed first (not a directory, passes `validate_safe_path`), before the env overrides. Output goes to `%DIBIX_LOG_DIR%\launch_%RANDOM%_%RANDOM%.log` when `DIBIX_LOG_DIR` validates; otherwise the old `>nul` path is used. |
| R-PKG1-4 sanitized crash log | ✅ | Probe above: exception class plus `module:function:lineno` only, with identifiers sanitized against host and user tokens, `O_EXCL\|O_NOFOLLOW` and mode 0600, 10 newest kept, and a per-process cap of 50. `sys.excepthook` and `threading.excepthook` are both hooked, with a re-entrancy guard. |
| R-PKG1-5 build metadata | ✅ | `pyproject.toml` `[build-system] setuptools>=61`, `packages.find include ivn*`, `package-data ivn = ["schema/*.json"]`. CMake 100/100 with a test guard. |

## 5. R-PKG2-1..13 spot re-check at `e13bef20`

R-PKG2-1/2/5/6/9/13 are unchanged from my prior audit and still conform. R-PKG2-3/4/7/8 are now fully conforming (P2-1..3 closed). R-PKG2-6, third bullet: see P3-D. R-PKG2-10/11/12 are unchanged; signing and regulatory items stay flagged and non-blocking per the ruling.

---

## 6. Findings (all P3, non-blocking)

### P3-A — `C:\DIBIXData` ownership is never normalized; a user-owned root locks out every other user (fail-closed DoS)
- **Where:** `.iss` `EnsureHardenedSharedDataRoot` (icacls `/inheritance:r /grant:r` but no `/setowner`); `dibix_launcher.c` `verify_shared_data_root_dacl` accepts `owner == current user`.
- **Scenario:** (a) Any standard user pre-creates `C:\DIBIXData` before the admin install. `C:\` grants Authenticated Users create-folder. The installer rewrites the DACL successfully, but the squatter stays owner. At launch, every other non-ASCII user fails the owner check, the icacls fallback fails (no `WRITE_DAC`), and the launcher exits 5. (b) The same happens when the launcher itself creates the root, for example when the admin pre-create failed on an ASCII installer profile and only logged a warning: the first clinician becomes owner and the second clinician is locked out. Confidentiality holds: per-user `u_<hash>` directories carry protected DACLs, and a re-squatted `u_<victim>` fails the owner check. Pre-squatting `u_<victim-hash>` (BU has `AD`) is the same accepted DoS class.
- **Fix:** Have the `.iss` run `icacls "C:\DIBIXData" /setowner *S-1-5-32-544` (and fail the install on error). Have the launcher require owner ∈ {SY, BA} for the shared root, and show a specific "ask admin to re-run Setup" dialog instead of a generic ACL failure.

### P3-B — Module-level `_bootstrap_app_paths()` raises outside `main()`'s error handling
- **Where:** `scripts/launch_implantvn_chairside.py:102`.
- **Probe:** `DIBIX_DATA_ROOT=<symlinked dir>/data python -c "import launch_implantvn_chairside"` → `ValueError: Invalid DIBIX_DATA_ROOT` at import.
- **Scenario:** The C launcher checks only the leaf `data_root` for a reparse point, but `app_paths` rejects a junction anywhere in the chain, for example a relocated profile or a junctioned `AppData`. The exception then fires before `main()`, so no crash summary is written and `slicer.util.exit(1)` is never called. Under `--no-main-window`, Slicer most likely stays alive with no window (PLAUSIBLE; not run on Windows), and the launcher's `WaitForSingleObject(INFINITE)` hangs, so the user sees nothing.
- **Fix:** Remove the import-time call (`main()` already calls it), or wrap it in `try/except ValueError` and defer the failure into `main()`'s handler. Optionally make the C launcher's reparse check cover the whole chain, matching `app_paths`.

### P3-C — Orphaned Slicer's temp can be reaped after the launcher is killed
- **Where:** `reap_stale_instance_tmp_dirs` keys liveness on the **launcher** PID. There is no job object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`) tying `Slicer.exe` to the launcher.
- **Scenario:** The launcher process is killed (Task Manager, or a logoff race) while its `Slicer.exe` child keeps running. The next instance sees the dead launcher PID and wipes `p_<pid>_*` while the orphan still uses it.
- **Fix:** Assign the child to a kill-on-close job object, or record and check the Slicer child PID as well.

### P3-D — R-PKG2-6, third bullet (reviewers/unlock resolvable from the data root) is still unimplemented, and `{app}\config` is now wiped on upgrade
- **Where:** `ivn/decision/model.py:95` reads `reviewers.json` only from `<repo>/config`. The new `[InstallDelete] {app}\config` (the P3-3 fix) means any clinic edit to `{app}\config\reviewers.json` is lost on every upgrade.
- **Impact:** Low. The shipped default `BAC-SI-TAI-MAY` keeps the approval gate usable after `SYNTHETIC-REVIEWER-1` is stripped, and `.local.json` catalogs, unlock and price files are already data-root env-resolved. Closing this needs an `IVN_REVIEWERS_FILE`-style override outside this WP's 14-file scope, so it should go to a follow-up WP.

### P3-4 (carried) — The postinstall `workstation_check.py` runs without launcher isolation
No change since the prior audit. Low impact because the step is `unchecked`.

### Nits (not counted)
- N1: In shared mode, `IMPLANTVN_DEMO_BUNDLE_DIR` is not overridden by the C launcher, so inherited user env can still point demo bundles elsewhere. Demo data only; not PHI.
- N2: `Get-SlicerRuntimeVersion`'s ini fallback matches `applicationVersion=`. Real `SlicerLauncherSettings.ini` files may use a different key, so this fallback may never hit (it fails closed regardless). Confirm on a real 5.8.1 tree.
- N3: `Launch_ImplantVN.bat` `launch_%RANDOM%_%RANDOM%.log` files are never rotated, unlike the C launcher's 20-file rotation.

### Process note (not counted)
`check_wp_gate.py --wp S3-PKG-1` and `--wp S3-PKG-2` FAIL only because the `S3-PKG-{1,2}_DONE.md` mailbox hand-offs are missing. The Lead creates these at merge time; this is not a code defect.

---

## 7. Positive observations
- The atomic SDDL create plus icacls and `GetNamedSecurityInfoW` verification is a defense-in-depth design. It also migrates R1-era subdirectories (inherited, unprotected) to protected DACLs on first R2 launch.
- PID liveness fails safe: `ACCESS_DENIED` and unknown errors are treated as alive, and only `ERROR_INVALID_PARAMETER` or a non-`STILL_ACTIVE` exit code allows a reap.
- Every early-exit path after the per-instance temp directory is created calls `cleanup_instance_tmp`.
- The crash summary is minimal: an identifier allowlist regex, host and user token scrubbing, `O_EXCL|O_NOFOLLOW`, and both thread and main hooks.
- The cross-contract test imports the real `launcher.py` rather than a copy, so a future `MODES` regression would fail CI.

## 8. Outstanding before clinical distribution (non-blocking for merge)
1. **Windows-native evidence is still pending:** MSVC or MinGW compile of `dibix_launcher.c` and `.rc`, an ISCC build, and the README §6 VM checklist on (a) an ASCII per-user account and (b) a Vietnamese-username account with a per-machine install, including the two-user `C:\DIBIXData` check and the concurrent Clinic + Demo temp isolation check. `platform_verified_windows: false`.
2. The Lead creates the `S3-PKG-1_DONE.md` and `S3-PKG-2_DONE.md` hand-offs at merge so `check_wp_gate.py` passes.
3. Optional follow-ups: P3-A, P3-B (a one-line fix), P3-C, and P3-D (a follow-up WP for `reviewers.json` data-root resolution).
