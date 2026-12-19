# DIBIX Studio — Windows Standalone Installer Packaging Guide (Path A, DoD #10)

> **Scope:** Path A standalone Windows x64 installer (`DIBIX-Studio-Setup-<version>-win64.exe`) wrapping a pinned 3D Slicer **5.8.1** runtime, the `DIBIX Studio` Win32 GUI launcher (`DIBIXStudio.exe`), `ivn/`, `slicer/ImplantVN/`, templates/presets, and third-party notices.
> **Disclaimer:** Research prototype for clinician-supervised single-tooth implant planning. Not cleared or registered for clinical treatment (`ESTIMATED`).
> **Ordering Dependency:** `S3-PKG-2` expects `S3-PKG-1` (`ImplantVNLib/logic/app_paths.py`, `--mode clinic` in `launcher.py`, and `collect_logs.py` excluding `Slicer_*.log`) to be merged before real Windows clinic builds.

---

## 1. Layout of `packaging/windows/`

| File | Role |
|---|---|
| `launcher/dibix_launcher.c` | Hardened Win32 Unicode GUI-subsystem launcher (`wWinMain`, `SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_SYSTEM32)`, `CREATE_NO_WINDOW`, `STARTUPINFOEXW` explicit handle list). Accepts ONLY `--mode demo|clinic` (default `clinic`) and `--headless-smoke`. Uses `DIBIXStudio` (ASCII `%LOCALAPPDATA%`) or ACL-locked `C:\DIBIXData\u_<12hex_sha256_user_SID>` (non-ASCII `%LOCALAPPDATA%`, created atomically with `ConvertStringSecurityDescriptorToSecurityDescriptorW` SDDL plus `icacls` and `GetNamedSecurityInfoW` owner + `SE_DACL_PROTECTED` checks on `u_<12hex>` and every data subdir), redirects `TMP`/`TEMP`/`TMPDIR` to per-instance `<data_root>\tmp\p_<pid>_<ticks>` (reaping only dead-PID dirs on start and cleaning only its own dir on exit), unconditionally overrides PHI/data env vars in the shared-machine branch, sets `PIP_NO_INDEX=1` and `PIP_DISABLE_PIP_VERSION_CHECK=1`, passes `--ignore-slicerrc --disable-settings`, rotates `launch_YYYYMMDD_HHMMSS.log`, and displays fixed path-free Vietnamese `MessageBoxW` dialogs on failure. |
| `launcher/dibix_launcher.rc` | Win32 resource script embedding `VERSIONINFO` (`CompanyName=DITHABI`, `ProductName=DIBIX Studio`, `FileDescription=DIBIX Studio - Implant`) and optional `assets\dibix_studio.ico`. |
| `dibix_studio.iss` | Inno Setup 6 installer script (fixed `AppId`, `DIBIXStudio` folder with no space, `PrivilegesRequired=lowest` with `PrivilegesRequiredOverridesAllowed=dialog commandline`, Pascal `IsAsciiPath` checking both `{localappdata}` and `{tmp}` with per-machine `{autopf}\DIBIXStudio` fallback for non-ASCII usernames, pre-creates hardened `C:\DIBIXData` during elevated per-machine installs, `[InstallDelete]` clearing stale `ivn`, `slicer\ImplantVN`, `scripts`, `config`, `native`, and `docs\manual` on upgrade, `[UninstallDelete]` on `{app}` only, `"DIBIX Studio"` clinic default + `"DIBIX Studio (Demo)"` + Vietnamese manual shortcuts, `runasoriginaluser` postinstall actions, and `INSTALL_NOTICE.txt`). |
| `build_installer.ps1` | Reproducible offline staging & build script (ASCII-only, CRLF, PowerShell 5.1 compatible). Verifies Slicer 5.8.1 NSIS installer (`-SlicerInstaller`) or ZIP (`-SlicerZip`) SHA-256 (fail-closed), enforces Python `3.9.*`, `numpy==1.26.4`, `pydicom==2.4.4`, and Slicer runtime version `5.8.1` (unless `-AllowUnverifiedSlicerVersion`), computes `slicer_tree_manifest_sha256`, strips `SYNTHETIC-REVIEWER-1` from staged `config/reviewers.json` by default, requires `-MatplotlibWheelDir` in non-`-DryRun` builds unless `-AllowNoMatplotlib`, installs pinned `matplotlib<3.10` offline (`--no-index --no-deps -c constraints.txt`) with hard pins, pre/post `pip freeze` verification, and wheel SHA-256 recording, stages Vietnamese manuals (`docs\manual\*.md`), optionally builds/verifies the 3 zero-dep C++17 native x64 DLL kernels (`ivn_bvh.dll`, `ivn_selfint.dll`, `ivn_guide_vox.dll` + `NATIVE_DLL_MANIFEST.json` via `scripts\build_windows_native_dlls.py`, strict fail-closed with `-RequireNativeDlls`), copies Slicer/Qt/VTK/ITK/DCMTK/PSF and matplotlib/DejaVu licenses verbatim into `licenses\`, compiles `DIBIXStudio.exe`, writes `BUILD_MANIFEST.json`, invokes `ISCC.exe`, emits `.sha256`, and optionally runs `signtool verify /pa`. |

---

## 2. Build Workstation Prerequisites (Windows 10/11 x64)

1. **Inno Setup 6** (`ISCC.exe` on `PATH` or installed under `Program Files (x86)\Inno Setup 6`).
2. **C/Resource compiler** (either one):
   - **MSVC Build Tools** (`cl.exe` + `rc.exe` from *x64 Native Tools Command Prompt*), links `user32.lib shell32.lib advapi32.lib`, **or**
   - **MinGW-w64** (`x86_64-w64-mingw32-gcc` + `x86_64-w64-mingw32-windres`), links `-lshell32 -luser32 -ladvapi32`.
3. **Pinned 3D Slicer 5.8.1 x64 Official NSIS Installer** (`-SlicerInstaller`, recommended — extracted cleanly with `7z.exe` if installed, or silently via `/S /D=...` on a clean build VM) or portable ZIP (`-SlicerZip`) + verified 64-character SHA-256 digest (`Get-FileHash <file> -Algorithm SHA256`).
4. **Offline `matplotlib<3.10` Wheelhouse (Python 3.9, Windows amd64)** matching Slicer 5.8.1's `numpy 1.26.4` and `pydicom 2.4.4`:
   - Collect the exact chosen `matplotlib<3.10` wheel (selected via `pip download` for `cp39-win_amd64` — never guessed) and its dependencies into a local folder.
   - **Do NOT place `numpy*.whl` or `pydicom*.whl` in this folder** — `build_installer.ps1` fails closed if either wheel is present, pins `numpy==1.26.4` and `pydicom==2.4.4` in `constraints.txt`, installs with `--no-index --no-deps -c constraints.txt`, and fails if `pip freeze` changes either package.
5. *(Optional)* Brand icon placed at `packaging\windows\assets\dibix_studio.ico` (multi-size 16/32/48/64/128/256 px).

---

## 3. Build Commands

### A. Dry-Run Staging & Hygiene Audit (no Slicer package or ISCC required)
```powershell
powershell -ExecutionPolicy Bypass -File packaging\windows\build_installer.ps1 `
    -Version 0.1.0-beta `
    -DryRun
```

### B. Full Offline Unsigned Beta Build (Official Slicer 5.8.1 NSIS Installer)
```powershell
powershell -ExecutionPolicy Bypass -File packaging\windows\build_installer.ps1 `
    -Version 0.1.0-beta `
    -SlicerInstaller C:\BuildInputs\Slicer-5.8.1-win-amd64.exe `
    -SlicerSha256 <64-char-lowercase-sha256> `
    -MatplotlibWheelDir C:\BuildInputs\matplotlib_py39_wheels `
    -BuildNativeDlls `
    -NativeToolchain msvc `
    -RequireNativeDlls
```
*(Alternatively pass `-SlicerZip <zip>` instead of `-SlicerInstaller <exe>`, and `-NativeDllDir C:\BuildInputs\ivn_native_x64` instead of `-BuildNativeDlls` to bundle prebuilt verified DLLs.)*

Outputs under `outputs\installer\`:
- `DIBIX-Studio-Setup-0.1.0-beta-win64.exe`
- `DIBIX-Studio-Setup-0.1.0-beta-win64.exe.sha256`
- `staging\native\ivn_{bvh,selfint,guide_vox}\ivn_{bvh,selfint,guide_vox}.dll` + `staging\native\NATIVE_DLL_MANIFEST.json` *(when `-BuildNativeDlls` or `-NativeDllDir` is supplied)*
- `staging\docs\manual\*.md` *(Vietnamese clinician manual, demo script, and Windows deployment guide)*
- `staging\BUILD_MANIFEST.json` (schema `dibix.windows_build_manifest/2`: includes `slicer_source_kind`, `slicer_sha256`, `slicer_runtime_version`, `slicer_version_source`, `allow_unverified_slicer_version`, `slicer_tree_manifest_sha256`, `slicer_tree_file_count`, `allow_no_matplotlib`, `matplotlib_installed`, `matplotlib_wheels` SHA-256 list, `native_dlls_bundled`, `native_dll_required`, `native_dll_toolchain`, `native_dll_manifest_sha256`, `native_dll_files`, `manuals_bundled`, `manual_files`, and `synthetic_reviewer_included`)

### B2. Native C++17 x64 DLL Kernels & Vietnamese Manuals (`S3-PKG-3`)

Zero compiled `.dll`/`.dylib`/`.so` binaries are committed to git. On a Windows x64 build workstation, build or verify the three zero-dependency C++17 kernels (`ivn_bvh.dll`, `ivn_selfint.dll`, `ivn_guide_vox.dll` — exact `/fp:precise` or `-ffp-contract=off` arithmetic, static CRT `/MT` or `-static`) using `scripts\build_windows_native_dlls.py`:

```powershell
# Inspect deterministic commands for MSVC cl.exe, clang-cl, and MinGW g++
python -X utf8 scripts\build_windows_native_dlls.py --plan --json

# Build all 3 Windows x64 DLLs and emit native\NATIVE_DLL_MANIFEST.json
python -X utf8 scripts\build_windows_native_dlls.py --build --toolchain auto --out-dir C:\BuildInputs\ivn_native_x64 --json

# Verify prebuilt DLLs (PE32+ 0x8664 arch, static CRT imports, non-forwarded C ABI exports, SHA-256, no symlinks)
python -X utf8 scripts\build_windows_native_dlls.py --verify-dir C:\BuildInputs\ivn_native_x64 --require-manifest --json
```

On macOS/Linux dev hosts, `--host-verify --strict-warnings --json` compiles all 3 exact sources into a temp directory and verifies exported symbols and `ivn_guide_vox` ABI struct sizes (`112` and `128` bytes).

If neither `-BuildNativeDlls` nor `-NativeDllDir` is passed (and `-RequireNativeDlls` is omitted), `build_installer.ps1` completes cleanly with `native_dlls_bundled: false` and warns that the runtime will fall back to slower pure-Python geometry kernels. Pass `-RequireNativeDlls` for release builds to fail closed without verified x64 DLLs. All `docs\manual\*.md` files are staged automatically into `{app}\docs\manual\`.

### C. Signed Clinic Release Build (`signtool` + `verify /pa`)
```powershell
powershell -ExecutionPolicy Bypass -File packaging\windows\build_installer.ps1 `
    -Version 0.1.0-beta `
    -SlicerInstaller C:\BuildInputs\Slicer-5.8.1-win-amd64.exe `
    -SlicerSha256 <64-char-lowercase-sha256> `
    -MatplotlibWheelDir C:\BuildInputs\matplotlib_py39_wheels `
    -Signed `
    -CertThumbprint <40-char-cert-sha1-thumbprint>
```

---

## 4. Security, ACL, Offline & Upgrade Guarantees (`R-PKG2-1..13`)

- **No Spaces in Install Directory (`R-PKG2-1`):** Directory leaf name is `DIBIXStudio` (display name remains `DIBIX Studio`).
- **Per-User ACL-Safe Install & Data Path Policy (`R-PKG2-2/3`):**
  - Shared `C:\DIBIXStudio` fallback is **rejected** (inherited `C:\` ACL allows peer users to tamper with binaries or read PHI).
  - If both `{localappdata}` and `{tmp}` are ASCII-only: installs per-user to `{localappdata}\Programs\DIBIXStudio` (`PrivilegesRequired=lowest`), data root `%LOCALAPPDATA%\DIBIXStudio`.
  - If `{localappdata}` or `{tmp}` contains non-ASCII characters (e.g., Vietnamese usernames): Setup requires per-machine admin install into `{autopf}\DIBIXStudio` (`PrivilegesRequiredOverridesAllowed=dialog commandline`) and pre-creates `C:\DIBIXData` with a protected DACL (`SYSTEM`/`Administrators` full `(OI)(CI)F`, `Builtin Users` `(RX,AD)` on this folder only — no inheritance and no `Authenticated Users` Modify). On first launch, `DIBIXStudio.exe` creates or verifies `C:\DIBIXData` and creates `C:\DIBIXData\u_<first 12 hex of SHA-256(user SID)>` plus every data subdir (`logs`, `cases`, `config`, `reports`, `seg`, `tmp`, `cache`) atomically via `ConvertStringSecurityDescriptorToSecurityDescriptorW` (`D:P(A;OICI;FA;;;<SID>)(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)`), keeps `icacls /inheritance:r` and `GetNamedSecurityInfoW` owner + `SE_DACL_PROTECTED` verification as defense-in-depth, unconditionally overrides all data/PHI env vars (`DIBIX_DATA_ROOT`, `DIBIX_LOG_DIR`, `DIBIX_REPORTS_DIR`, `IVN_CLINIC_CASE_DIR`, `IVN_REAL_CATALOG_FILE`, `IVN_REAL_UNLOCK_FILE`, `IVN_REAL_PRICE_FILE`, `IVN_SEG_HOME`), and refuses to start if verification fails.
- **PHI-Safe Per-Instance Temp Isolation (`R-PKG2-4`):** Launcher exports `DIBIX_DATA_ROOT` and redirects `TMP`/`TEMP`/`TMPDIR` to a unique per-instance subdirectory `<data_root>\tmp\p_<pid>_<ticks>`. On startup it reaps only stale `p_<pid>_*` directories whose PID is verified not alive (skipping reparse points and unknown/protected PIDs); on exit it removes only its own instance directory so concurrent Clinic/Demo sessions never wipe each other's temp files. Slicer's `Slicer_*.log` lands inside the ACL-protected data root; `collect_logs.py` must exclude or sanitize it (`R-PKG2-10`).
- **Safe Upgrades & Uninstall (`R-PKG2-5`):** Fixed `AppId` GUID plus `[InstallDelete]` on `{app}\ivn`, `{app}\slicer\ImplantVN`, `{app}\scripts`, `{app}\config`, `{app}\native`, and `{app}\docs\manual` before copy prevents stale modules, presets/catalogs, DLLs, manuals, and `__pycache__`. `[UninstallDelete]` deletes `{app}` only and never touches clinic data under `%LOCALAPPDATA%\DIBIXStudio` or `C:\DIBIXData`.
- **Staging Hygiene & `SYNTHETIC-REVIEWER-1` (`R-PKG2-6`):** Blocks `*.local.json`, `config/catalogs/{local,pdfs,staging}`, `outputs/`, `cases/`, `.venv`, `.git`, `*.dcm`, `*.stl`, `*.npz`, and `seg_tmp`. By default, `build_installer.ps1` strips `SYNTHETIC-REVIEWER-1` from staged `config/reviewers.json` (use `-IncludeSyntheticReviewer` ONLY with written Owner approval).
- **Hardened Win32 Launcher (`R-PKG2-9`):** Calls `SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_SYSTEM32)` first, passes absolute `lpApplicationName` to `CreateProcessW`, uses `CommandLineToArgvW`-compliant quoting, accepts only `--mode demo|clinic` and `--headless-smoke`, restricts inherited handles via `STARTUPINFOEXW` + `PROC_THREAD_ATTRIBUTE_HANDLE_LIST`, passes `--ignore-slicerrc --disable-settings`, uses `CREATE_NO_WINDOW` with rotating `launch_YYYYMMDD_HHMMSS.log`, and displays fixed Vietnamese error dialogs with zero paths.
- **Default Launch Mode (`R-PKG2-13`):** `"DIBIX Studio"` opens in `clinic` mode (empty state + research banner). `demo` mode is only accessible via the `"DIBIX Studio (Demo)"` Start Menu shortcut (`--mode demo`).
- **Strict Offline Clinic Policy:** `DIBIXStudio.exe` and `build_installer.ps1` both set `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `NO_ALBUMENTATIONS_UPDATE=1`, `PIP_NO_INDEX=1`, and `PIP_DISABLE_PIP_VERSION_CHECK=1`. Non-`-DryRun` builds fail closed without `-MatplotlibWheelDir` unless `-AllowNoMatplotlib` is explicitly passed, and fail closed unless Python is `3.9.*`, `numpy==1.26.4`, `pydicom==2.4.4`, and Slicer runtime version is `5.8.1` (unless `-AllowUnverifiedSlicerVersion` is explicitly passed). Keep PyTorch CUDA wheels (~2.5 GB) and DentalSegmentator weights (Zenodo 10829675, ~230 MB) in a separate offline USB/archive (`DIBIX-AI-CUDA-Pack`).
- **Licensing (`R-PKG2-11`):** Verbatim notices for Slicer (BSD-style), Qt (LGPL dynamic-link), VTK, ITK, DCMTK, Python (PSF), matplotlib dependencies, and DejaVu fonts are copied into `{app}\licenses\`. The separate AI pack also requires DentalSegmentator CC BY 4.0 and PyTorch BSD notices.

---

## 5. Open Owner Decisions (Flagged, Not Silently Decided)

1. **`SYNTHETIC-REVIEWER-1` in `config/reviewers.json` (`R-PKG2-6`):** Default build strips it. Provide written approval only if internal test builds need `-IncludeSyntheticReviewer`.
2. **NVIDIA CUDA/cuDNN Redistribution Terms (`R-PKG2-11`):** Verify redistribution terms before distributing `DIBIX-AI-CUDA-Pack` externally.
3. **Code Signing & Regulatory Notice (`R-PKG2-12`):** Unsigned beta installers with `.sha256` verification are for **internal founder/doctor PCs only**. External clinic pilots require Authenticode signing (`-Signed`, `signtool verify /pa`) and an Owner decision on regulatory status (research prototype notice stays in `INSTALL_NOTICE.txt` and persistent `ESTIMATED` badge).

---

## 6. Clean Windows 10/11 VM Smoke Test Checklist

Run offline (network disconnected, non-admin account, no pre-installed Python/Git/Slicer):

1. Verify `Get-FileHash DIBIX-Studio-Setup-<ver>-win64.exe -Algorithm SHA256` matches `.sha256` (and `signtool verify /pa` if signed).
2. Run silent install: `.\DIBIX-Studio-Setup-<ver>-win64.exe /VERYSILENT /NORESTART /LOG=install.log`. On a Vietnamese/non-ASCII username, verify non-admin install fails closed and `/ALLUSERS` elevated install targets `C:\Program Files\DIBIXStudio` while first launch creates ACL-locked `C:\DIBIXData\u_<12hex>` (confirm peer account gets Access Denied).
3. Confirm Start Menu shortcuts `"DIBIX Studio"` (clinic default), `"DIBIX Studio (Demo)"` (`--mode demo`), and optional Desktop shortcut exist; confirm `{app}` contains zero `*.local.json`, `seg_tmp`, `.venv`, `.git`, `cases/`, or `SYNTHETIC-REVIEWER-1`.
4. Run `DIBIXStudio.exe --headless-smoke --mode clinic` and `DIBIXStudio.exe --headless-smoke --mode demo` -> exit code `0`, zero console popup, rotating log written under `<data_root>\logs\`, `<data_root>\tmp` cleaned on exit.
5. Run bundled `workstation_check.py` and `dibix_windows_package_check.py --json` -> `PASS`, zero leaked host paths.
6. Verify Step 9 PDF export (`matplotlib<3.10` pre-installed in `slicer-runtime`) renders Vietnamese diacritics cleanly.
7. Run invalid flag `DIBIXStudio.exe --bad-flag`, `DIBIXStudio.exe --case real_lower`, and `DIBIXStudio.exe "a&b"` -> exit code `2`, fixed Vietnamese dialog with zero paths (when interactive), sanitized log.
8. Place a synthetic sentinel file in `<data_root>\cases\`, install an upgrade over the same `AppId` (confirm stale file dropped in `{app}\scripts\` is removed), then uninstall via `/VERYSILENT` and verify `{app}` is removed while the sentinel file in `cases\` is preserved.
9. *(RTX workstation with AI pack)* Run GPU segmentation verification against `real_lower` and `real_upper` offline.
