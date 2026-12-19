"""S3-PKG-2: Path A Standalone Windows Installer (Inno Setup + Win32 Launcher + PS1) contract tests.

Covers the Step 1 blueprint (spec section 3.2-3.6) and all Step 2 Opus security rulings (R-PKG2-1..13).
Cross-platform (macOS/Linux/Windows), Python 3.9+ AST-compatible, zero bare ``except: pass``.
"""
from __future__ import annotations

import ast
import codecs
import hashlib
import math
from pathlib import Path
import re
import sys
from typing import Dict, List, Set

import pytest

ROOT = Path(__file__).resolve().parents[1]
PKG_WIN = ROOT / "packaging" / "windows"
LAUNCHER_C = PKG_WIN / "launcher" / "dibix_launcher.c"
LAUNCHER_RC = PKG_WIN / "launcher" / "dibix_launcher.rc"
INNO_ISS = PKG_WIN / "dibix_studio.iss"
BUILD_PS1 = PKG_WIN / "build_installer.ps1"
README_PKG = PKG_WIN / "README_PACKAGING.md"
THIS_TEST = Path(__file__).resolve()

_ALL_NEW_FILES = (
    LAUNCHER_C,
    LAUNCHER_RC,
    INNO_ISS,
    BUILD_PS1,
    README_PKG,
    THIS_TEST,
)

_FORBIDDEN_LEGACY_BRAND = "ceph" + "vn"
_MAC_USER_PREFIX = "/" + "Users" + "/"
_REJECTED_SHARED_DIR = "C" + ":\\DIBIXStudio"
_DATA_ROOT_PREFIX = "C" + ":\\DIBIXData"


def _parse_ini_sections(text: str) -> Dict[str, List[str]]:
    """Parse an Inno Setup .iss file into ``{section_name_lower: [non-comment lines]}``."""
    sections: Dict[str, List[str]] = {}
    current = ""
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith(";"):
            continue
        if line.startswith("[") and line.endswith("]"):
            current = line[1:-1].strip().lower()
            sections.setdefault(current, [])
        else:
            sections.setdefault(current, []).append(line)
    return sections


def test_s3_pkg_2_all_required_files_exist_and_clean() -> None:
    """All 6 S3-PKG-2 files exist, are non-empty, and contain no personal paths or legacy brand."""
    for path in _ALL_NEW_FILES:
        assert path.is_file(), f"Missing required S3-PKG-2 file: {path.name}"
        text = path.read_text(encoding="utf-8")
        assert len(text.strip()) > 100, f"File unexpectedly short: {path.name}"
        assert _MAC_USER_PREFIX not in text, f"Personal macOS path leaked in {path.name}"
        assert _FORBIDDEN_LEGACY_BRAND not in text.lower(), f"Legacy brand token leaked in {path.name}"


def test_dibix_launcher_c_security_acl_enum_args_and_logging_contract() -> None:
    """Validate dibix_launcher.c against spec 3.3 and Opus R-PKG2-1/2/3/4/9/13."""
    raw = LAUNCHER_C.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf"), "dibix_launcher.c must not have a UTF-8 BOM"
    text = raw.decode("ascii")

    # GUI subsystem entry point (no console main) and DLL search hardening FIRST.
    assert "int WINAPI wWinMain(" in text
    assert re.search(r"\bint\s+main\s*\(", text) is None
    winmain_body = text.split("int WINAPI wWinMain(", 1)[1]
    assert "SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_SYSTEM32)" in winmain_body
    dll_idx = winmain_body.index("SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_SYSTEM32)")
    cmd_idx = winmain_body.index("CommandLineToArgvW(")
    assert dll_idx < cmd_idx, "SetDefaultDllDirectories must execute before argument/shell calls"
    assert "CREATE_NO_WINDOW" in text
    assert "CreateProcessW(" in text
    assert "LoadLibraryExW(" in text and "LOAD_LIBRARY_SEARCH_SYSTEM32" in text
    assert "LoadLibraryW(" not in text, "Unrestricted LoadLibraryW forbidden"

    # Explicit handle allowlist via STARTUPINFOEXW + PROC_THREAD_ATTRIBUTE_HANDLE_LIST.
    for token in (
        "STARTUPINFOEXW",
        "InitializeProcThreadAttributeList(",
        "UpdateProcThreadAttribute(",
        "PROC_THREAD_ATTRIBUTE_HANDLE_LIST",
        "EXTENDED_STARTUPINFO_PRESENT",
        "DeleteProcThreadAttributeList(",
        "STARTF_USESTDHANDLES",
        "hStdOutput",
        "hStdError",
    ):
        assert token in text, f"Missing handle-isolation token {token!r}"

    # Resolves <AppDir> via GetModuleFileNameW, checks ASCII-safe path and rejects reparse points.
    assert "GetModuleFileNameW(" in text
    assert "is_ascii_safe_path" in text
    assert "FILE_ATTRIBUTE_REPARSE_POINT" in text
    assert "0x7E" in text
    assert "DIBIXStudio" in text
    assert 'L"DIBIX Studio\\\\' not in text, "Data dir name must be DIBIXStudio (no space)"
    assert _REJECTED_SHARED_DIR not in text and "C:\\\\DIBIXStudio" not in text

    # Non-ASCII per-user SID SHA-256 data root + atomic SDDL + icacls + GetNamedSecurityInfoW DACL verification.
    for acl_tok in (
        "C:\\\\DIBIXData",
        "dibix_sha256",
        "u_%02x%02x%02x%02x%02x%02x",
        "ConvertStringSecurityDescriptorToSecurityDescriptorW(",
        "SDDL_REVISION_1",
        "D:P(A;OICI;FA;;;%ls)(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)",
        "kSharedDataRootSddl",
        "D:P(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;;0x001200ad;;;BU)",
        "WinBuiltinUsersSid",
        "verify_shared_data_root_dacl",
        "apply_shared_data_root_dacl_with_icacls",
        "ensure_private_subdir",
        "GetSystemDirectoryW(",
        "icacls.exe",
        "/inheritance:r",
        "/grant:r",
        "*S-1-5-18",
        "*S-1-5-32-544",
        "*S-1-5-32-545",
        "(RX,AD)",
        "GetNamedSecurityInfoW(",
        "SE_DACL_PROTECTED",
        "EqualSid(",
        "AceSize < sizeof(ACCESS_ALLOWED_ACE)",
        "advapi32.lib",
        "-ladvapi32",
    ):
        assert acl_tok in text, f"Missing ACL/SID isolation token {acl_tok!r}"

    # P2-2: Every created data subdir in shared-machine mode is created & verified via ensure_private_subdir.
    for subdir_var in ("logs_dir", "cases_dir", "config_dir", "reports_dir", "seg_dir", "tmp_dir", "cache_dir"):
        assert f"ensure_private_subdir({subdir_var}," in text, (
            f"Missing ensure_private_subdir check for {subdir_var}"
        )

    # CommandLineToArgvW-compliant quoting escapes embedded quotes and doubles backslashes.
    assert "(backslashes * 2) + 1" in text
    assert "append_quoted_arg" in text

    # Strict fixed enum CLI args ONLY (--mode demo|clinic, --headless-smoke), default clinic.
    assert "parse_strict_cli_args" in text
    assert 'L"--mode"' in text
    assert 'L"clinic"' in text
    assert 'L"demo"' in text
    assert 'L"--headless-smoke"' in text
    assert '*mode_out = L"clinic";' in text

    # Strips host Python isolation variables.
    for var in (
        "PYTHONHOME",
        "PYTHONPATH",
        "PYTHONNOUSERSITE",
        "VIRTUAL_ENV",
        "PYTHONOPTIMIZE",
        "PYTHONSTARTUP",
        "PYTHONUSERBASE",
        "PYTHONCASEOK",
    ):
        assert f'L"{var}"' in text, f"Missing stripped Python env var {var}"

    # Sets required runtime, data root, temp redirection, writable subdirs, and offline locks.
    for env_var in (
        "PYTHONUTF8",
        "IMPLANTVN_NO_AUTOLOAD",
        "IMPLANTVN_ROOT",
        "IMPLANTVN_SLICER_EXE",
        "DIBIX_DATA_ROOT",
        "TMP",
        "TEMP",
        "TMPDIR",
        "DIBIX_LOG_DIR",
        "DIBIX_REPORTS_DIR",
        "IVN_CLINIC_CASE_DIR",
        "IVN_REAL_CATALOG_FILE",
        "IVN_REAL_UNLOCK_FILE",
        "IVN_REAL_PRICE_FILE",
        "IVN_SEG_HOME",
        "PIP_NO_INDEX",
        "PIP_DISABLE_PIP_VERSION_CHECK",
        "HF_HUB_OFFLINE",
        "TRANSFORMERS_OFFLINE",
        "NO_ALBUMENTATIONS_UPDATE",
    ):
        assert f'L"{env_var}"' in text, f"Missing required env var {env_var}"

    # P3-1: PIP_NO_INDEX and PIP_DISABLE_PIP_VERSION_CHECK set unconditionally via set_env_required.
    assert 'set_env_required(L"PIP_NO_INDEX", L"1")' in text
    assert 'set_env_required(L"PIP_DISABLE_PIP_VERSION_CHECK", L"1")' in text

    # P3-6: In the non-ASCII shared-machine branch, PHI/data env vars are overridden unconditionally.
    p36_section = text.split("P3-6:", 1)[1]
    shared_env_branch = p36_section.split("if (is_shared_data_root) {", 1)[1].split("} else {", 1)[0]
    assert "set_env_if_unset" not in shared_env_branch
    for locked_var in (
        "DIBIX_LOG_DIR",
        "DIBIX_REPORTS_DIR",
        "IVN_CLINIC_CASE_DIR",
        "IVN_REAL_CATALOG_FILE",
        "IVN_REAL_UNLOCK_FILE",
        "IVN_REAL_PRICE_FILE",
        "IVN_SEG_HOME",
    ):
        assert f'set_env_required(L"{locked_var}"' in shared_env_branch, (
            f"Shared-machine branch must unconditionally override {locked_var}"
        )

    # Writable subdirs including cache and per-instance tmp (P2-3: never wipe shared tmp_dir).
    for subdir in ("logs", "cases", "config", "reports", "seg", "tmp", "cache"):
        assert f'L"{subdir}"' in text, f"Missing data subdir {subdir}"
    assert "clear_dir_contents(tmp_dir, 0)" not in text, "Shared tmp_dir wipe race must be removed (P2-3)"
    for tmp_tok in (
        "parse_tmp_instance_pid",
        "is_process_pid_alive",
        "PROCESS_QUERY_LIMITED_INFORMATION",
        "ERROR_INVALID_PARAMETER",
        "STILL_ACTIVE",
        "reap_stale_instance_tmp_dirs(tmp_dir, GetCurrentProcessId());",
        "create_instance_tmp_dir(",
        'L"p_%lu_%08lx%08lx"',
        'set_env_required(L"TMP", instance_tmp_dir)',
        'set_env_required(L"TEMP", instance_tmp_dir)',
        'set_env_required(L"TMPDIR", instance_tmp_dir)',
        "cleanup_instance_tmp(instance_tmp_created, instance_tmp_dir);",
    ):
        assert tmp_tok in text, f"Missing per-instance tmp isolation token {tmp_tok!r}"

    # Rotating launch logs (dynamic heap allocation, NEVER >nul).
    assert "launch_%04u%02u%02u_%02u%02u%02u.log" in text
    assert "launch_*.log" in text
    assert "rotate_launch_logs" in text
    assert "realloc(" in text
    assert ">nul" not in text.lower(), "dibix_launcher.c must NEVER redirect to >nul"

    # Rejects dangerous shell metacharacters: &|<>^%!"\r\n
    meta_match = re.search(r'kForbiddenMetaChars\[\]\s*=\s*L"((?:\\.|[^"\\])+)"', text)
    assert meta_match is not None, "Missing kForbiddenMetaChars table"
    decoded_meta = codecs.decode(meta_match.group(1), "unicode_escape")
    for ch in ("&", "|", "<", ">", "^", "%", "!", '"', "\r", "\n"):
        assert ch in decoded_meta, f"Shell metacharacter {ch!r} not rejected in dibix_launcher.c"

    # Spawns portable Slicer with exact hardened Chairside flags.
    for flag in (
        "slicer-runtime",
        "Slicer.exe",
        "--no-splash",
        "--no-main-window",
        "--ignore-slicerrc",
        "--disable-settings",
        "--additional-module-paths",
        "ImplantVN",
        "--python-script",
        "launch_implantvn_chairside.py",
    ):
        assert flag in text, f"Missing launch argument {flag!r}"

    # Fixed path-free Vietnamese MessageBoxW error strings (R-PKG2-9).
    err_defs = re.findall(r'static const wchar_t (kErr\w+)\[\]\s*=\s*\n\s*L"((?:\\.|[^"\\])+)";', text)
    assert len(err_defs) >= 5, "Expected fixed Vietnamese error constants"
    for name, raw_lit in err_defs:
        decoded_msg = codecs.decode(raw_lit, "unicode_escape")
        assert "%" not in decoded_msg, f"Format/env token leaked in {name}: {decoded_msg!r}"
        assert "\\" not in decoded_msg, f"Path separator leaked in {name}: {decoded_msg!r}"
        assert "C:" not in decoded_msg and "logs" not in decoded_msg.lower(), f"Path leaked in {name}"
        assert any(ord(c) > 127 for c in decoded_msg), f"Expected Vietnamese text in {name}"


def test_dibix_launcher_rc_versioninfo_contract() -> None:
    """Validate dibix_launcher.rc VERSIONINFO metadata for DITHABI / DIBIX Studio."""
    raw = LAUNCHER_RC.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    text = raw.decode("ascii")

    for required in (
        "VERSIONINFO",
        '"CompanyName"',
        '"DITHABI\\0"',
        '"ProductName"',
        '"DIBIX Studio\\0"',
        '"FileDescription"',
        '"DIBIX Studio - Implant\\0"',
        '"OriginalFilename"',
        '"DIBIXStudio.exe\\0"',
    ):
        assert required in text, f"Missing {required!r} in dibix_launcher.rc"


def test_dibix_studio_iss_policy_installdelete_exclusions_and_uninstall_safety() -> None:
    """Validate dibix_studio.iss against spec 3.3 and Opus R-PKG2-1/2/3/5/6/12/13."""
    raw = INNO_ISS.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    text = raw.decode("ascii")
    sections = _parse_ini_sections(text)

    # Rejected shared fallback C:\DIBIXStudio MUST NOT appear anywhere in .iss!
    assert _REJECTED_SHARED_DIR.lower() not in text.lower()

    setup_text = "\n".join(sections.get("setup", []))
    assert "AppId={{D4A9B7E2-5C31-4F8A-9E12-7B6C8D0F1A23}" in setup_text
    assert "PrivilegesRequired=lowest" in setup_text
    assert "PrivilegesRequiredOverridesAllowed=dialog commandline" in setup_text
    assert "DefaultDirName={code:GetDefaultInstallDir}" in setup_text
    assert re.search(r"Compression=lzma2", setup_text) is not None
    assert "SolidCompression=yes" in setup_text
    assert "INSTALL_NOTICE.txt" in setup_text

    # Pascal [Code]: IsAsciiPath loop checking Ord > 127 over BOTH {localappdata} and {tmp}.
    code_text = "\n".join(sections.get("code", []))
    for code_tok in (
        "function IsAsciiPath(",
        "Ord(",
        "> 127",
        "{localappdata}",
        "{tmp}",
        "{autopf}",
        "DIBIXStudio",
        "IsAdminInstallMode",
        "InitializeSetup",
        "InitializeWizard",
        "NextButtonClick",
        "WizardForm.DirEdit.Text",
        "EnsureHardenedSharedDataRoot",
        "PrepareToInstall",
        "GetFileAttributesW",
        "FILE_ATTRIBUTE_REPARSE_POINT",
        "*S-1-5-32-545",
        "(RX,AD)",
    ):
        assert code_tok in code_text or (code_tok == "DIBIXStudio" and '#define AppDirName "DIBIXStudio"' in text), (
            f"Missing Pascal policy token {code_tok!r}"
        )

    # [InstallDelete] removes stale modules and presets/catalogs before copying upgrades (R-PKG2-5 / P3-3).
    install_del_lines = sections.get("installdelete", [])
    install_del_text = "\n".join(install_del_lines)
    for stale_dir in (r"{app}\ivn", r"{app}\slicer\ImplantVN", r"{app}\scripts", r"{app}\config"):
        assert stale_dir in install_del_text, f"Missing [InstallDelete] target {stale_dir!r}"

    # [Files] bundles required components and explicitly excludes *.local.json, pdfs, local, staging, seg_tmp.
    files_lines = sections.get("files", [])
    files_text = "\n".join(files_lines)
    for expected in (
        "{#AppExeName}",
        "INSTALL_NOTICE.txt",
        "slicer-runtime\\*",
        "ivn\\*",
        "slicer\\ImplantVN\\*",
        "config\\*",
        "scripts\\*",
        "licenses\\*",
        "THIRD_PARTY.md",
        "LICENSE*",
    ):
        assert expected in files_text, f"Missing bundled entry {expected!r} in [Files]"

    config_lines = [ln for ln in files_lines if "config\\*" in ln]
    assert len(config_lines) == 1, "Expected exactly one config\\* rule in [Files]"
    for excl in ("*.local.json", "catalogs\\pdfs\\*", "catalogs\\local\\*", "catalogs\\staging\\*", "seg_tmp", "*.dcm", "*.stl", "*.npz"):
        assert excl in config_lines[0], f"Missing config exclusion {excl!r}"

    # [Icons] clinic default + Demo Start Menu shortcut + optional Desktop shortcut.
    icons_text = "\n".join(sections.get("icons", []))
    assert "{autoprograms}\\{#AppName}" in icons_text
    assert "{autoprograms}\\{#AppName} (Demo)" in icons_text
    assert 'Parameters: "--mode demo"' in icons_text
    assert "{autodesktop}\\{#AppName}" in icons_text
    assert "Tasks: desktopicon" in icons_text

    # [Run] optional clinic preflight check with runasoriginaluser.
    run_lines = sections.get("run", [])
    assert any("workstation_check.py" in ln and "runasoriginaluser" in ln for ln in run_lines)
    assert all("runasoriginaluser" in ln for ln in run_lines)

    # [UninstallDelete] MUST clean ONLY {app} and NEVER touch user clinic data.
    uninstall_lines = sections.get("uninstalldelete", [])
    assert len(uninstall_lines) >= 1, "Expected [UninstallDelete] rules for {app}"
    for line in uninstall_lines:
        name_match = re.search(r'Name:\s*"([^"]+)"', line, flags=re.IGNORECASE)
        assert name_match is not None, f"Malformed [UninstallDelete] line: {line}"
        target = name_match.group(1)
        assert target.startswith("{app}"), f"Unsafe [UninstallDelete] target outside {{app}}: {target}"
        assert "{localappdata}" not in target.lower()
        assert "dibixdata" not in target.lower()
        assert "cases" not in target.lower()


def test_build_installer_ps1_ascii_crlf_ps51_constraints_and_hygiene_contract() -> None:
    """Validate build_installer.ps1 ASCII/CRLF, PS 5.1 safety, NSIS/ZIP SHA-256, constraints, and reviewer strip."""
    raw = BUILD_PS1.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf"), "build_installer.ps1 must not contain UTF-8 BOM"
    text = raw.decode("ascii")

    # Strict CRLF line endings (zero bare LF).
    assert b"\r\n" in raw, "build_installer.ps1 must use CRLF line endings"
    assert b"\n" not in raw.replace(b"\r\n", b""), "build_installer.ps1 contains bare LF line endings"

    # Required CLI parameters (including NSIS installer, ZIP, and explicit synthetic reviewer opt-in).
    for param in (
        "[string]$Version",
        "[string]$SlicerInstaller",
        "[string]$SlicerZip",
        "[string]$SlicerSha256",
        "[string]$MatplotlibWheelDir",
        "[string]$MatplotlibVersion",
        "[string]$OutDir",
        "[switch]$DryRun",
        "[switch]$Signed",
        "[switch]$SkipIscc",
        "[switch]$IncludeSyntheticReviewer",
        "[switch]$AllowNoMatplotlib",
        "[switch]$AllowUnverifiedSlicerVersion",
    ):
        assert param in text, f"Missing parameter {param!r} in build_installer.ps1"

    # Strict allowlist and explicit blocked patterns (including seg_tmp).
    for blocked in (
        "*.local.json",
        '"cases"',
        '"outputs"',
        '".venv"',
        '".git"',
        '"__pycache__"',
        '"seg_tmp"',
        "config\\catalogs\\pdfs",
        "config\\catalogs\\local",
        "config\\catalogs\\staging",
        "*.dcm",
        "*.stl",
        "*.npz",
    ):
        assert blocked in text, f"Missing blocked artifact pattern {blocked!r} in build_installer.ps1"

    # Strips SYNTHETIC reviewer from staged config/reviewers.json by default (R-PKG2-6).
    assert "Sanitize-StagedReviewersJson" in text
    assert "(?i)^SYNTHETIC" in text
    assert "synthetic_reviewer_included" in text

    # Fail-closed Slicer SHA-256 verification + NSIS/7z/ZipSlip + staged tree manifest hash (R-PKG2-8).
    for slicer_tok in (
        "Get-FileHash",
        "-Algorithm SHA256",
        "SHA-256 mismatch",
        "7z.exe",
        "/S /D=$ExtractTmp",
        "Zip Slip",
        "slicer_tree_manifest_sha256",
        "slicer_source_kind",
        "Get-SlicerRuntimeVersion",
        '$ExpectedSlicerVersion = "5.8.1"',
        "slicer_runtime_version",
        "slicer_version_source",
        "allow_unverified_slicer_version",
        "allow_no_matplotlib",
        "matplotlib_installed",
        'PreInfo.python -notlike "3.9.*"',
        'PreInfo.numpy -ne "1.26.4"',
        'PreInfo.pydicom -ne "2.4.4"',
        '$PinNumpy = "1.26.4"',
        '$PinPydicom = "2.4.4"',
    ):
        assert slicer_tok in text, f"Missing Slicer staging token {slicer_tok!r}"

    # P2-1: Must NEVER silently fall back to drifted runtime numpy/pydicom versions.
    assert "else { [string]$PreInfo.numpy }" not in text
    assert "else { [string]$PreInfo.pydicom }" not in text

    # Offline pinned matplotlib<3.10 install with --no-index --no-deps -c constraints.txt + pip freeze diff (R-PKG2-7).
    for pip_tok in (
        "--no-index",
        "--no-deps",
        "--disable-pip-version-check",
        "-c $ConstraintsFile",
        "PIP_DISABLE_PIP_VERSION_CHECK",
        "numpy==$PinNumpy",
        "pydicom==$PinPydicom",
        "1.26.4",
        "2.4.4",
        "Get-PipFreezeMap",
        "matplotlib_wheels",
        "matplotlib<3.10",
        "numpy-",
        "pydicom-",
    ):
        assert pip_tok in text, f"Missing offline pip safety token {pip_tok!r}"

    # Licenses, research notice, launcher advapi32 link, ISCC, .sha256, signtool verify /pa.
    for token in (
        "Copy-BundledLicenses",
        "DejaVu",
        "INSTALL_NOTICE.txt",
        "BUILD_MANIFEST.json",
        "DIBIXStudio.exe",
        "advapi32.lib",
        "-ladvapi32",
        "ISCC.exe",
        ".sha256",
        "signtool.exe",
        "verify /pa",
    ):
        assert token in text, f"Missing build step token {token!r} in build_installer.ps1"

    # Zero PowerShell 7-only operators/parameters.
    for ps7_tok in ("-AsHashtable", " ?? ", "?."):
        assert ps7_tok not in text, f"PowerShell 7-only syntax {ps7_tok!r} found in build_installer.ps1"

    # PowerShell 5.1 safety: ZERO double quotes inside embedded python -c here-strings,
    # AND every embedded Python probe must parse as valid Python 3.9 AST.
    here_strings = re.findall(r"@'\r?\n(.*?)\r?\n'@", text, flags=re.DOTALL)
    assert len(here_strings) >= 3, "Expected pre/version/post Python probe here-strings in build_installer.ps1"
    for idx, snippet in enumerate(here_strings):
        assert '"' not in snippet, f"PowerShell 5.1 hazard: double quote found in python -c snippet #{idx}"
        ast.parse(snippet, filename=f"build_installer_probe_{idx}.py", feature_version=(3, 9))

    # Strict offline policy: zero network download cmdlets/tools.
    for forbidden_dl in (
        "Invoke-WebRequest",
        "Invoke-RestMethod",
        "Start-BitsTransfer",
        "curl ",
        "wget ",
    ):
        assert forbidden_dl not in text, f"Offline violation: {forbidden_dl!r} found in build_installer.ps1"


def test_readme_packaging_documents_r_pkg2_policies_and_owner_decisions() -> None:
    """Validate README_PACKAGING.md reflects all R-PKG2 rulings and flags Owner decisions."""
    text = README_PKG.read_text(encoding="utf-8")
    for required in (
        "DIBIXStudio",
        "DIBIXStudio.exe",
        "dibix_studio.iss",
        "build_installer.ps1",
        "IsAsciiPath",
        _DATA_ROOT_PREFIX,
        "SetDefaultDllDirectories",
        "STARTUPINFOEXW",
        "--ignore-slicerrc",
        "DIBIX Studio (Demo)",
        "SYNTHETIC-REVIEWER-1",
        "SlicerInstaller",
        "slicer_tree_manifest_sha256",
        "--no-index --no-deps -c constraints.txt",
        "signtool verify /pa",
        "workstation_check.py",
        "BUILD_MANIFEST.json",
        "Open Owner Decisions",
        "ConvertStringSecurityDescriptorToSecurityDescriptorW",
        "p_<pid>_<ticks>",
        "PIP_NO_INDEX",
        "-AllowNoMatplotlib",
        "-AllowUnverifiedSlicerVersion",
        r"{app}\config",
    ):
        assert required in text, f"Missing {required!r} in README_PACKAGING.md"


def _first_n_primes(count: int) -> List[int]:
    primes: List[int] = []
    candidate = 2
    while len(primes) < count:
        is_prime = True
        limit = math.isqrt(candidate)
        for p in primes:
            if p > limit:
                break
            if candidate % p == 0:
                is_prime = False
                break
        if is_prime:
            primes.append(candidate)
        candidate += 1
    return primes


def _frac_root_u32(n: int, order: int) -> int:
    """Compute floor(frac(n ** (1 / order)) * 2**32) using exact integer arithmetic."""
    scaled = n << (32 * order)
    lo = 0
    hi = 1 << (32 + n.bit_length())
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if pow(mid, order) <= scaled:
            lo = mid
        else:
            hi = mid
    return lo & 0xFFFFFFFF


def _rotr32(x: int, n: int) -> int:
    x &= 0xFFFFFFFF
    return ((x >> n) | (x << (32 - n))) & 0xFFFFFFFF


def _mirror_dibix_sha256(data: bytes, init_state: List[int], k_consts: List[int]) -> bytes:
    """Exact Python mirror of dibix_sha256() in dibix_launcher.c using its parsed tables."""
    state = list(init_state)
    buf = bytearray()
    bitlen = 0

    def transform(block: bytes) -> None:
        m = [int.from_bytes(block[i * 4 : i * 4 + 4], "big") for i in range(16)]
        for i in range(16, 64):
            s0 = _rotr32(m[i - 15], 7) ^ _rotr32(m[i - 15], 18) ^ (m[i - 15] >> 3)
            s1 = _rotr32(m[i - 2], 17) ^ _rotr32(m[i - 2], 19) ^ (m[i - 2] >> 10)
            m.append((m[i - 16] + s0 + m[i - 7] + s1) & 0xFFFFFFFF)
        a, b, c, d, e, f, g, h = state
        for i in range(64):
            cap_s1 = _rotr32(e, 6) ^ _rotr32(e, 11) ^ _rotr32(e, 25)
            ch = (e & f) ^ ((~e & 0xFFFFFFFF) & g)
            t1 = (h + cap_s1 + ch + k_consts[i] + m[i]) & 0xFFFFFFFF
            cap_s0 = _rotr32(a, 2) ^ _rotr32(a, 13) ^ _rotr32(a, 22)
            maj = (a & b) ^ (a & c) ^ (b & c)
            t2 = (cap_s0 + maj) & 0xFFFFFFFF
            h, g, f, e, d, c, b, a = g, f, e, (d + t1) & 0xFFFFFFFF, c, b, a, (t1 + t2) & 0xFFFFFFFF
        for idx, val in enumerate((a, b, c, d, e, f, g, h)):
            state[idx] = (state[idx] + val) & 0xFFFFFFFF

    for byte in data:
        buf.append(byte)
        if len(buf) == 64:
            transform(bytes(buf))
            bitlen += 512
            buf.clear()

    bitlen += len(buf) * 8
    buf.append(0x80)
    if len(buf) > 56:
        buf.extend(b"\x00" * (64 - len(buf)))
        transform(bytes(buf))
        buf.clear()
    buf.extend(b"\x00" * (56 - len(buf)))
    buf.extend(bitlen.to_bytes(8, "big"))
    transform(bytes(buf))

    return b"".join(word.to_bytes(4, "big") for word in state)


def _mirror_sid_bucket(sid_str: str, init_state: List[int], k_consts: List[int]) -> str:
    digest = _mirror_dibix_sha256(sid_str.encode("ascii"), init_state, k_consts)
    return "u_" + "".join(f"{b:02x}" for b in digest[:6])


def _mirror_quote_win32_arg(arg: str) -> str:
    """Exact Python mirror of append_quoted_arg() CommandLineToArgvW rule."""
    out = ['"']
    backslashes = 0
    for ch in arg:
        if ch == "\\":
            backslashes += 1
        elif ch == '"':
            out.append("\\" * (backslashes * 2 + 1))
            out.append('"')
            backslashes = 0
        else:
            out.append("\\" * backslashes)
            out.append(ch)
            backslashes = 0
    out.append("\\" * (backslashes * 2))
    out.append('"')
    return "".join(out)


def test_dibix_launcher_sha256_sid_bucket_kat_and_c_constants() -> None:
    """P2-4: Verify C SHA-256 constants, padding, hex formatting, and SID->u_<12hex> KAT against hashlib."""
    text = LAUNCHER_C.read_text(encoding="ascii")

    # Parse exact kSha256K[64] and ctx.state[0..7] from dibix_launcher.c.
    k_block = re.search(r"kSha256K\[64\]\s*=\s*\{([^}]+)\}", text)
    assert k_block is not None, "Missing kSha256K[64] table in dibix_launcher.c"
    c_k = [int(tok, 16) for tok in re.findall(r"0x([0-9a-fA-F]+)u?", k_block.group(1))]
    assert len(c_k) == 64

    primes64 = _first_n_primes(64)
    expected_k = [_frac_root_u32(p, 3) for p in primes64]
    assert c_k == expected_k, "kSha256K[64] mismatch against FIPS 180-4 cube-root constants"

    c_state = [
        int(m.group(2), 16)
        for m in sorted(
            re.finditer(r"ctx\.state\[([0-7])\]\s*=\s*0x([0-9a-fA-F]+)u?;", text),
            key=lambda match: int(match.group(1)),
        )
    ]
    assert len(c_state) == 8
    expected_h0 = [_frac_root_u32(p, 2) for p in primes64[:8]]
    assert c_state == expected_h0, "SHA-256 initial state mismatch against FIPS 180-4 square-root constants"

    # Verify C padding, length encoding, big-endian digest, and u_<12hex> formatting.
    for sha_tok in (
        "ctx.bitlen += (uint64_t)ctx.datalen * 8u;",
        "ctx.data[i++] = 0x80u;",
        "if (i > 56)",
        "while (i < 56)",
        "ctx.data[56] = (uint8_t)(ctx.bitlen >> 56);",
        "ctx.data[63] = (uint8_t)(ctx.bitlen);",
        'L"u_%02x%02x%02x%02x%02x%02x"',
        "(unsigned)digest[0], (unsigned)digest[1], (unsigned)digest[2],",
        "(unsigned)digest[3], (unsigned)digest[4], (unsigned)digest[5])",
    ):
        assert sha_tok in text, f"Missing SHA-256 implementation token {sha_tok!r}"

    # Known-answer digest vectors including FIPS 180-4 padding boundary lengths.
    assert _mirror_dibix_sha256(b"", c_state, c_k).hex() == (
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    )
    assert _mirror_dibix_sha256(b"abc", c_state, c_k).hex() == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )
    for payload in (b"", b"a", b"abc", b"x" * 55, b"x" * 56, b"x" * 63, b"x" * 64, b"x" * 65, b"x" * 119, b"x" * 128):
        assert _mirror_dibix_sha256(payload, c_state, c_k) == hashlib.sha256(payload).digest()

    # Known-answer SID -> u_<12hex> bucket mapping against hashlib.
    for sid in (
        "S-1-5-18",
        "S-1-5-32-544",
        "S-1-5-21-3623811015-3361044348-30300820-1013",
        "S-1-5-21-1000000000-2000000000-3000000000-1001",
    ):
        expected_bucket = "u_" + hashlib.sha256(sid.encode("ascii")).hexdigest()[:12]
        actual_bucket = _mirror_sid_bucket(sid, c_state, c_k)
        assert actual_bucket == expected_bucket
        assert re.fullmatch(r"u_[0-9a-f]{12}", actual_bucket) is not None

    # Sanity check CommandLineToArgvW backslash/quote escaping mirror.
    assert _mirror_quote_win32_arg(r"C:\Program Files\DIBIXStudio\\") == r'"C:\Program Files\DIBIXStudio\\\\"'
    assert _mirror_quote_win32_arg(r'a\"b') == r'"a\\\"b"'


def test_launcher_modes_cross_contract_with_python_launcher() -> None:
    """P1-1 / P2-4: Every --mode in dibix_launcher.c and dibix_studio.iss must be accepted by launcher.py."""
    c_text = LAUNCHER_C.read_text(encoding="ascii")
    iss_text = INNO_ISS.read_text(encoding="ascii")

    # Extract default and allowed modes directly from parse_strict_cli_args().
    fn_match = re.search(r"parse_strict_cli_args\([^)]*\)\s*\{(.*?)\n\}", c_text, flags=re.DOTALL)
    assert fn_match is not None, "Missing parse_strict_cli_args() in dibix_launcher.c"
    fn_body = fn_match.group(1)

    default_match = re.search(r'\*mode_out\s*=\s*L"([^"]+)";', fn_body)
    assert default_match is not None, "Missing default *mode_out assignment in parse_strict_cli_args()"
    default_mode = default_match.group(1)
    assert default_mode == "clinic"

    c_modes: Set[str] = set(re.findall(r'wcscmp\(argv\[i\],\s*L"([a-z0-9][a-z0-9_-]*)"\)\s*==\s*0', fn_body))
    c_modes.add(default_mode)
    assert c_modes == {"demo", "clinic"}, f"Unexpected modes in dibix_launcher.c: {sorted(c_modes)}"

    # Extract every --mode literal from [Icons] Parameters: in dibix_studio.iss.
    sections = _parse_ini_sections(iss_text)
    icon_lines = sections.get("icons", [])
    iss_modes: Set[str] = set()
    has_default_shortcut = False
    for line in icon_lines:
        if 'Name: "{autoprograms}\\{#AppName}"' in line:
            has_default_shortcut = True
            assert "--mode" not in line, "Default Start Menu shortcut should use launcher default mode (clinic)"
        iss_modes.update(re.findall(r"--mode\s+([A-Za-z0-9_-]+)", line))
    assert has_default_shortcut, "Missing default Start Menu shortcut in dibix_studio.iss"
    assert iss_modes == {"demo"}, f"Unexpected --mode values in dibix_studio.iss: {sorted(iss_modes)}"
    assert iss_modes.issubset(c_modes)

    # Strict cross-contract check against ImplantVNLib.logic.launcher.MODES and parse_args().
    slicer_mod_root = str(ROOT / "slicer" / "ImplantVN")
    added = slicer_mod_root not in sys.path
    if added:
        sys.path.insert(0, slicer_mod_root)
    try:
        from ImplantVNLib.logic import launcher as py_launcher
    finally:
        if added and slicer_mod_root in sys.path:
            sys.path.remove(slicer_mod_root)

    all_installer_modes = c_modes | iss_modes
    py_modes = set(py_launcher.MODES)
    missing = sorted(all_installer_modes - py_modes)
    assert not missing, (
        f"Installer/launcher modes {missing} missing from ImplantVNLib.logic.launcher.MODES={py_launcher.MODES!r} "
        "(requires S3-PKG-1 rebase adding 'clinic')"
    )
    for mode in sorted(all_installer_modes):
        parsed = py_launcher.parse_args(["--", "--mode", mode, "--headless-smoke"])
        assert parsed.mode == mode
        assert parsed.headless_smoke is True

    with pytest.raises(SystemExit) as exc_info:
        py_launcher.parse_args(["--", "--mode", "unsupported_mode"])
    assert exc_info.value.code == 2


def test_this_test_module_is_py39_ast_valid_and_has_no_bare_except_pass() -> None:
    """Verify this test suite is Python 3.9 AST-valid and contains zero bare ``except: pass``."""
    source = THIS_TEST.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(THIS_TEST), feature_version=(3, 9))
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler) and node.type is None:
            if len(node.body) == 1 and isinstance(node.body[0], ast.Pass):
                pytest.fail(f"Bare 'except: pass' forbidden at line {node.lineno}")
            pytest.fail(f"Bare 'except:' handler forbidden at line {node.lineno}")
