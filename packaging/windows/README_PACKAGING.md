# DIBIX Studio — Windows Standalone Installer Packaging Guide (Path A, DoD #10)

> **Scope:** Path A standalone Windows x64 installer (`DIBIX-Studio-Setup-<version>-win64.exe`) wrapping a pinned portable 3D Slicer **5.8.1** runtime, the `DIBIX Studio` Win32 GUI launcher (`DIBIXStudio.exe`), `ivn/`, `slicer/ImplantVN/`, templates/presets, and third-party notices.
> **Disclaimer:** Research prototype for clinician-supervised single-tooth implant planning. Not cleared for clinical treatment.

---

## 1. Layout of `packaging/windows/`

| File | Role |
|---|---|
| `launcher/dibix_launcher.c` | Minimal Win32 Unicode GUI-subsystem launcher (`wWinMain`, `CREATE_NO_WINDOW`, zero console window). Isolates Python env vars, sets `%LOCALAPPDATA%\DIBIX Studio\{logs,cases,config,reports,seg}`, enforces offline flags, rejects shell metacharacters, rotates `launch_YYYYMMDD_HHMMSS.log`, and displays a concise PHI-free Vietnamese error dialog on failure. |
| `launcher/dibix_launcher.rc` | Win32 resource script embedding `VERSIONINFO` (`CompanyName=DITHABI`, `ProductName=DIBIX Studio`, `FileDescription=DIBIX Studio - Implant`) and optional `assets\dibix_studio.ico`. |
| `dibix_studio.iss` | Inno Setup 6 installer script (`PrivilegesRequired=lowest`, LZMA2 solid compression, Pascal `IsAsciiPath` validator with automatic `C:\DIBIXStudio` fallback for Vietnamese usernames, Start Menu + optional Desktop shortcut, optional `workstation_check.py` preflight, and `{app}`-only uninstall that preserves clinic `cases` and `config`). |
| `build_installer.ps1` | Reproducible offline staging & build script (ASCII-only, CRLF, PowerShell 5.1 compatible). Verifies portable Slicer ZIP SHA-256 (fail-closed), installs pinned `matplotlib<3.10` offline (`--no-index --no-deps`), compiles `DIBIXStudio.exe`, writes `BUILD_MANIFEST.json`, invokes `ISCC.exe`, emits `.sha256`, and optionally runs `signtool verify /pa`. |

---

## 2. Build Workstation Prerequisites (Windows 10/11 x64)

1. **Inno Setup 6** (`ISCC.exe` on `PATH` or installed under `Program Files (x86)\Inno Setup 6`).
2. **C/Resource compiler** (either one):
   - **MSVC Build Tools** (`cl.exe` + `rc.exe` from *x64 Native Tools Command Prompt*), **or**
   - **MinGW-w64** (`x86_64-w64-mingw32-gcc` + `x86_64-w64-mingw32-windres`).
3. **Pinned Portable 3D Slicer 5.8.1 x64 ZIP** + verified 64-character SHA-256 digest (`Get-FileHash <zip> -Algorithm SHA256`).
4. **Offline `matplotlib<3.10` Wheelhouse (Python 3.9, Windows amd64)** matching Slicer 5.8.1's `numpy 1.26.4` and `pydicom 2.4.4`:
   - Collect pure/binary wheels for `matplotlib<3.10` and its dependencies (`contourpy`, `cycler`, `fonttools`, `kiwisolver`, `packaging`, `pillow`, `pyparsing`, `python-dateutil`, `six`, `importlib-resources`, `zipp`) into a local folder.
   - **Do NOT place `numpy*.whl` or `pydicom*.whl` in this folder** — `build_installer.ps1` fails closed if either wheel is present and installs with `--no-index --no-deps`.
5. *(Optional)* Brand icon placed at `packaging\windows\assets\dibix_studio.ico` (multi-size 16/32/48/64/128/256 px).

---

## 3. Build Commands

### A. Dry-Run Staging & Hygiene Audit (no Slicer ZIP or ISCC required)
```powershell
powershell -ExecutionPolicy Bypass -File packaging\windows\build_installer.ps1 `
    -Version 0.1.0-beta `
    -DryRun
```

### B. Full Offline Unsigned Beta Build
```powershell
powershell -ExecutionPolicy Bypass -File packaging\windows\build_installer.ps1 `
    -Version 0.1.0-beta `
    -SlicerZip C:\BuildInputs\Slicer-5.8.1-win-amd64.zip `
    -SlicerSha256 <64-char-lowercase-sha256> `
    -MatplotlibWheelDir C:\BuildInputs\matplotlib_py39_wheels
```
Outputs under `outputs\installer\`:
- `DIBIX-Studio-Setup-0.1.0-beta-win64.exe`
- `DIBIX-Studio-Setup-0.1.0-beta-win64.exe.sha256`
- `staging\BUILD_MANIFEST.json`

### C. Signed Clinic Release Build (`signtool` + `verify /pa`)
```powershell
powershell -ExecutionPolicy Bypass -File packaging\windows\build_installer.ps1 `
    -Version 0.1.0-beta `
    -SlicerZip C:\BuildInputs\Slicer-5.8.1-win-amd64.zip `
    -SlicerSha256 <64-char-lowercase-sha256> `
    -MatplotlibWheelDir C:\BuildInputs\matplotlib_py39_wheels `
    -Signed `
    -CertThumbprint <cert-sha1-thumbprint>
```

---

## 4. Key Runtime & Offline Guarantees

- **Zero Console Window & Rotating Logs:** `DIBIXStudio.exe` is compiled for the Windows GUI subsystem and spawns `Slicer.exe` with `CREATE_NO_WINDOW`, redirecting stdout/stderr to rotating `%LOCALAPPDATA%\DIBIX Studio\logs\launch_YYYYMMDD_HHMMSS.log` (never `>nul`).
- **Writable Non-Admin User Data:** Clinic data is stored outside `{app}` under `%LOCALAPPDATA%\DIBIX Studio\{logs,cases,config,reports,seg}` via `DIBIX_LOG_DIR`, `DIBIX_REPORTS_DIR`, `IVN_CLINIC_CASE_DIR`, `IVN_REAL_CATALOG_FILE`, `IVN_REAL_UNLOCK_FILE`, and `IVN_SEG_HOME`.
- **Non-ASCII Windows Username Safety:** 3D Slicer on Windows rejects non-ASCII install paths (e.g., Vietnamese user profile names). Inno Setup's `IsAsciiPath` automatically warns and switches the default install directory to `C:\DIBIXStudio`.
- **Strict Offline Clinic Policy:** `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, and `NO_ALBUMENTATIONS_UPDATE=1` are enforced at launch. The base installer does **not** download anything from the internet.
- **Separate AI GPU Pack (`DIBIX-AI-CUDA-Pack`):** Keep PyTorch CUDA wheels (~2.5 GB) and DentalSegmentator weights (Zenodo 10829675, ~230 MB) in a separate offline USB/archive provisioned into `%LOCALAPPDATA%\DIBIX Studio\seg` via `scripts\setup_windows_nnunet_gpu.ps1`.
- **PHI-Safe Staging & Uninstall:** Staging strictly blocks `*.local.json`, `cases/`, `outputs/`, `.venv/`, `.git/`, `__pycache__/`, `*.dcm`, `*.stl`, `*.npz`, and `config/catalogs/pdfs/`. Uninstalling removes `{app}` only and never touches `%LOCALAPPDATA%\DIBIX Studio\cases` or `config`.
- **SmartScreen / Code Signing:** Unsigned beta installers trigger Microsoft Defender SmartScreen (*More info -> Run anyway*) and should be delivered with `.sha256` verification for internal testing only. Use Azure Trusted Signing or an OV/EV hardware-backed certificate with `-Signed` before external clinic pilots.

---

## 5. Clean Windows 10/11 VM Smoke Test Checklist

Run offline (network disconnected, non-admin account, no pre-installed Python/Git/Slicer):

1. Verify `Get-FileHash DIBIX-Studio-Setup-<ver>-win64.exe -Algorithm SHA256` matches `.sha256` (and `signtool verify /pa` if signed).
2. Run silent install: `.\DIBIX-Studio-Setup-<ver>-win64.exe /VERYSILENT /NORESTART /LOG=install.log` (also test with a Vietnamese/non-ASCII username to confirm automatic fallback to `C:\DIBIXStudio`).
3. Confirm Start Menu + Desktop shortcut `DIBIX Studio` exists and `{app}` contains zero `*.local.json`, `.venv`, `.git`, `cases/`, or patient files.
4. Run `DIBIXStudio.exe --headless-smoke --mode demo` -> exit code `0`, zero console popup, rotating log written under `%LOCALAPPDATA%\DIBIX Studio\logs\`.
5. Run bundled `workstation_check.py` and `dibix_windows_package_check.py --json` -> `PASS`, zero leaked host paths.
6. Verify Step 9 PDF export (`matplotlib<3.10` pre-installed in `slicer-runtime`) renders Vietnamese diacritics cleanly.
7. Run invalid flag `DIBIXStudio.exe --bad-flag` (or shell metachar `DIBIXStudio.exe "a&b"`) -> non-zero exit, sanitized error log, no traceback leaked in dialog.
8. Place a synthetic sentinel file in `%LOCALAPPDATA%\DIBIX Studio\cases\`, uninstall via `/VERYSILENT`, and verify `{app}` is removed while the sentinel file in `cases\` is preserved.
9. *(RTX workstation with AI pack)* Run GPU segmentation verification against `real_lower` and `real_upper` offline.
