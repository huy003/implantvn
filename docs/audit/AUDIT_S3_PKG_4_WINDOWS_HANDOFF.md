**VERDICT: `PASS`, P0 0 / P1 0 / P2 0 / P3 0.** All 8 R1 findings are closed at `S3-PKG-4 @ a697bab2` (R1 `80a6a896`, base `main @ a9ec9d55`). Two small non-blocking notes are listed at the end.

I changed no tracked files (`git status --short` is clean). The temporary files I made (`/tmp/opus_r2_pkg4_smoke.zip`, the probe script, the pycache folder and the probe's symlink folder) are deleted.

# AUDIT S3-PKG-4 R2: Windows friend handoff (Independent Step 5, Claude Opus 5.5 Medium)

## Verification tier
This audit ran on a macOS host only: an arm64 `.venv` and Rosetta x86_64 `PythonSlicer 3.9.10`. The PowerShell checks are static text checks. Nothing was run on Windows: not PowerShell 5.1, not the `$ErrorActionPreference` behaviour with redirected native stderr, not `Unblock-File` or `Set-ExecutionPolicy`, not the Win32 GDI capture or `SetProcessDPIAware` on 125–150 % zoom, not the MSVC/MinGW DLL build, not RTX/CUDA. All of that still needs a real Windows x64 run. This is not clinical acceptance.

## R1 → R2 closure checklist
| # | Finding | Evidence | Status |
|---|---|---|---|
| 1 | Diff purity | `git diff a9ec9d55..a697bab2 --name-only` lists exactly the 7 owned files. R1→R2 is +228/−46. | CLOSED |
| P1-1 | `setup_windows.ps1` redirected native calls | Every redirected native call (the `2>$null \| Out-Null` Python probe, `--build`, `--verify-dir`, `find_slicer`, `build_demo_bundles`) plus `dibix_windows_package_check` and `windows_smoke_bundle` follows the same pattern: save `$prevEap`, `try { $ErrorActionPreference="Continue"; & …; $xExit=$LASTEXITCODE } finally { restore }`. The exit code is copied before the `finally` block runs. The `Test-PythonCandidate` catch returns `$false`. This matches `setup_windows_nnunet_gpu.ps1:343-356`. Bytes: pure ASCII, 258 CRLF / 258 LF, 0 bare CR, no BOM. The static test `test_setup_redirected_native_calls_restore_error_preference` checks the exact line structure. | CLOSED |
| P2-1 | Runbook MOTW and execution policy | `RUNBOOK_WINDOWS_FRIEND_TEST_VI.md:13-14` runs `Get-ChildItem -Recurse \| Unblock-File` then `Set-ExecutionPolicy -Scope Process RemoteSigned`, right after `--verify-zip` and before `setup_windows.ps1`. The order is checked by `test_runbook_unblocks_only_after_verification`. There is no `ExecutionPolicy` or `Bypass` in `setup_windows.ps1`. | CLOSED |
| P2-2 | `--verify-zip` and the recipient's username | `verify_zip` now calls `_check_data(name, data)` with `root=None`, so the home/repo leak scan is skipped, but the PDF/MZ/DICM and `.ps1`/`.bat` ASCII+CRLF checks still run. `build_zip` still scans every file and now also the manifest with `root`. Probe: content containing `C:\Users\Clinic` and `Dr` passes the verify side, and the builder's own `$HOME` path is still rejected on the build side. | CLOSED |
| P3-1 | Darwin `/tmp`, `/var`, `/etc` symlinks | `_darwin_root_link` accepts only an exact `readlink` to `/private/<name>`, only on darwin, and only as a parent folder. Probes: `/tmp/…/z.zip` resolves to `/private/tmp/…` and passes; a user symlink as parent is rejected with `LINK_OR_REPARSE_POINT`; a symlink as the final file is rejected; `/tmp` itself as the target is rejected. | CLOSED |
| P3-2 | `-InstallGPU` output | `& setup_windows_nnunet_gpu.ps1` no longer has `*> $null`. | CLOSED |
| P3-3 | `_clean_png` allowlist | `PNG_CHUNKS = {IHDR, PLTE, IDAT, IEND, tRNS, gAMA, sRGB, cHRM}`. CRC, IHDR-first and IEND-last checks are kept. Probe: input with `tEXt`, `pHYs`, `iCCP`, `eXIf` and `caNv` comes out as `[IHDR, sRGB, IDAT, IEND]`. | CLOSED |
| P3-4 | `_screen_png` DPI | `user.SetProcessDPIAware()` is called inside `suppress(AttributeError, OSError)` before `GetSystemMetrics`. The mock test checks the call order. | CLOSED |
| P3-5 | `RESERVED` names | The regex includes `conin\$` and `conout\$` and matches case-insensitively on the part before the extension. Probe: `CONIN$`, `conout$.txt`, `con` and `COM1.log` are reserved; `conx` is not. | CLOSED |

## Independent test and probe evidence
- **`.venv` pytest** (`-o addopts=""`, worktree `PYTHONPATH`) on `test_s3_pkg_4_windows_handoff_packager.py`, `test_v2_63_windows_utf8_and_gpu_bootstrap.py`, `test_v2_165_windows_packaging_release_gate_and_security_p0_hotfix.py` and `test_s3_pkg_repo_readiness.py`: **148 passed** in 73.47 s.
- **Rosetta `PythonSlicer 3.9.10 x86_64`** (`~/Applications/Slicer.app`, `arch -x86_64`, `env -i`, `PATH=/Library/Developer/CommandLineTools/usr/bin:/usr/bin:/bin`, UTF-8, `PY_CACHED=/private/tmp/audit_qa_hyg_pt39` with pytest 8.4.2) on `test_s3_pkg_4_windows_handoff_packager.py`: **69 passed** in 10.07 s, no skips.
- **Static gates:**
  - `check_portability.py ivn slicer scripts`: 0 violations.
  - `check_windows_readiness.py --strict ivn slicer scripts`: 375 files, 0 findings.
  - `check_wp_gate.py --wp S3-PKG-4 --base main`: OK.
  - `dibix_windows_package_check.py --json`: exit 0, `overall_status: PASS`.
- **Real ZIP smoke:** `package_windows_handoff.py --out /tmp/opus_r2_pkg4_smoke.zip` reported `OK` (this also proves P3-1 on a real path). `--verify-zip` on it reported `OK`. 898 entries, sha256 `0131db1776ea405e6c6c1ad4165ea3384b2e6e030d3ffffa6a38e630459f511a`. File deleted afterwards.

## Non-blocking notes
1. `scripts/run_tests_windows.bat:17` still prints a hint containing `powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1`. This line existed before the change, is outside the 7 owned files, and is in the ZIP. It goes against the runbook's `RemoteSigned` guidance; worth aligning in a later WP.
2. `verify_zip(path, repo_root=ROOT)` keeps a `repo_root` argument it no longer uses, and the CLI's `--repo-root` is silently ignored with `--verify-zip`. Cosmetic only.