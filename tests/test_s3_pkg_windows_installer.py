"""S3-PKG-2: Path A Standalone Windows Installer (Inno Setup + Win32 Launcher + PS1) contract tests.

Cross-platform (macOS/Linux/Windows), Python 3.9+ AST-compatible, zero bare ``except: pass``.
"""
from __future__ import annotations

import ast
import codecs
from pathlib import Path
import re
from typing import Dict, List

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
_FALLBACK_ASCII_DIR = "C" + ":\\DIBIXStudio"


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


def test_dibix_launcher_c_gui_isolation_env_metachar_and_logging_contract() -> None:
    """Validate dibix_launcher.c Win32 GUI, env isolation, offline locks, metachars, and log rotation."""
    raw = LAUNCHER_C.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf"), "dibix_launcher.c must not have a UTF-8 BOM"
    # Pure ASCII ensures MSVC (without /utf-8) and MinGW produce identical UTF-16LE strings.
    text = raw.decode("ascii")

    # GUI subsystem entry point (no console main) and zero console window flag.
    assert "int WINAPI wWinMain(" in text
    assert re.search(r"\bint\s+main\s*\(", text) is None
    assert "CREATE_NO_WINDOW" in text
    assert "CreateProcessW(" in text

    # Resolves <AppDir> via GetModuleFileNameW and validates ASCII-safe install path.
    assert "GetModuleFileNameW(" in text
    assert "is_ascii_safe_path" in text
    assert "0x7E" in text

    # Strips host Python isolation variables.
    for var in (
        "PYTHONHOME",
        "PYTHONPATH",
        "PYTHONNOUSERSITE",
        "VIRTUAL_ENV",
        "PYTHONOPTIMIZE",
        "PYTHONSTARTUP",
    ):
        assert f'L"{var}"' in text, f"Missing stripped Python env var {var}"

    # Sets required runtime, writable LOCALAPPDATA, and offline clinic env vars.
    for env_var in (
        "PYTHONUTF8",
        "IMPLANTVN_NO_AUTOLOAD",
        "IMPLANTVN_ROOT",
        "IMPLANTVN_SLICER_EXE",
        "DIBIX_LOG_DIR",
        "DIBIX_REPORTS_DIR",
        "IVN_CLINIC_CASE_DIR",
        "IVN_REAL_CATALOG_FILE",
        "IVN_REAL_UNLOCK_FILE",
        "IVN_SEG_HOME",
        "HF_HUB_OFFLINE",
        "TRANSFORMERS_OFFLINE",
        "NO_ALBUMENTATIONS_UPDATE",
    ):
        assert f'L"{env_var}"' in text, f"Missing required env var {env_var}"

    # Writable %LOCALAPPDATA%\DIBIX Studio\{logs,cases,config,reports,seg} directories.
    assert 'L"LOCALAPPDATA"' in text
    assert 'L"DIBIX Studio"' in text
    for subdir in ("logs", "cases", "config", "reports", "seg"):
        assert f'L"{subdir}"' in text, f"Missing LOCALAPPDATA subdir {subdir}"

    # Redirects child stdout/stderr to rotating launch_YYYYMMDD_HHMMSS.log (NEVER >nul).
    assert "STARTF_USESTDHANDLES" in text
    assert "hStdOutput" in text
    assert "hStdError" in text
    assert "launch_%04u%02u%02u_%02u%02u%02u.log" in text
    assert "launch_*.log" in text
    assert "rotate_launch_logs" in text
    assert ">nul" not in text.lower(), "dibix_launcher.c must NEVER redirect to >nul"

    # Rejects dangerous shell metacharacters: &|<>^%!"\r\n
    meta_match = re.search(r'kForbiddenMetaChars\[\]\s*=\s*L"((?:\\.|[^"\\])+)"', text)
    assert meta_match is not None, "Missing kForbiddenMetaChars table"
    decoded_meta = codecs.decode(meta_match.group(1), "unicode_escape")
    for ch in ("&", "|", "<", ">", "^", "%", "!", '"', "\r", "\n"):
        assert ch in decoded_meta, f"Shell metacharacter {ch!r} not rejected in dibix_launcher.c"

    # Spawns portable Slicer with exact Chairside flags.
    for flag in (
        "slicer-runtime\\\\Slicer.exe",
        "--no-splash",
        "--no-main-window",
        "--disable-settings",
        "--additional-module-paths",
        "slicer\\\\ImplantVN",
        "--python-script",
        "scripts\\\\launch_implantvn_chairside.py",
    ):
        assert flag in text, f"Missing launch argument {flag!r}"

    # Non-zero exit displays concise Vietnamese MessageBoxW pointing to logs folder.
    assert "MessageBoxW(" in text
    assert "DIBIX Studio\\\\logs\\\\" in text
    # Verify all \uXXXX escapes in wide strings decode cleanly.
    escapes = re.findall(r"\\u[0-9A-Fa-f]{4}", text)
    assert len(escapes) >= 10, "Expected Vietnamese Unicode escapes in MessageBoxW strings"
    for esc in escapes:
        decoded_char = codecs.decode(esc, "unicode_escape")
        assert len(decoded_char) == 1 and ord(decoded_char) > 127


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


def test_dibix_studio_iss_ascii_fallback_exclusions_and_uninstall_safety() -> None:
    """Validate dibix_studio.iss Inno Setup config, ASCII path fallback, exclusions, and uninstall."""
    raw = INNO_ISS.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    text = raw.decode("ascii")
    sections = _parse_ini_sections(text)

    setup_text = "\n".join(sections.get("setup", []))
    assert "PrivilegesRequired=lowest" in setup_text
    assert "DefaultDirName={localappdata}\\Programs\\DIBIX Studio" in setup_text
    assert re.search(r"Compression=lzma2", setup_text) is not None
    assert "SolidCompression=yes" in setup_text

    # Pascal [Code] IsAsciiPath validator + automatic C:\DIBIXStudio fallback.
    code_text = "\n".join(sections.get("code", []))
    assert "function IsAsciiPath(" in code_text
    assert _FALLBACK_ASCII_DIR in code_text
    assert "InitializeWizard" in code_text
    assert "NextButtonClick" in code_text
    assert "WizardForm.DirEdit.Text" in code_text

    # [Files] bundles required components and explicitly excludes *.local.json and pdfs\*.
    files_lines = sections.get("files", [])
    files_text = "\n".join(files_lines)
    for expected in (
        "{#AppExeName}",
        "slicer-runtime\\*",
        "ivn\\*",
        "slicer\\ImplantVN\\*",
        "config\\*",
        "scripts\\*",
        "THIRD_PARTY.md",
        "LICENSE*",
    ):
        assert expected in files_text, f"Missing bundled entry {expected!r} in [Files]"

    config_lines = [ln for ln in files_lines if "config\\*" in ln]
    assert len(config_lines) == 1, "Expected exactly one config\\* rule in [Files]"
    assert "*.local.json" in config_lines[0]
    assert "pdfs\\*" in config_lines[0]

    # [Icons] Start Menu + optional Desktop shortcut -> DIBIXStudio.exe.
    icons_text = "\n".join(sections.get("icons", []))
    assert "{autoprograms}\\{#AppName}" in icons_text
    assert "{autodesktop}\\{#AppName}" in icons_text
    assert "Tasks: desktopicon" in icons_text
    assert "{app}\\{#AppExeName}" in icons_text

    # [Run] optional clinic preflight check via workstation_check.py.
    run_text = "\n".join(sections.get("run", []))
    assert "workstation_check.py" in run_text
    assert "postinstall" in run_text

    # [UninstallDelete] MUST clean ONLY {app} and NEVER touch clinic cases or config.
    uninstall_lines = sections.get("uninstalldelete", [])
    assert len(uninstall_lines) >= 1, "Expected [UninstallDelete] rules for {app}"
    for line in uninstall_lines:
        name_match = re.search(r'Name:\s*"([^"]+)"', line, flags=re.IGNORECASE)
        assert name_match is not None, f"Malformed [UninstallDelete] line: {line}"
        target = name_match.group(1)
        assert target.startswith("{app}"), f"Unsafe [UninstallDelete] target outside {{app}}: {target}"
        assert "{localappdata}" not in target.lower()
        assert "cases" not in target.lower()


def test_build_installer_ps1_ascii_crlf_ps51_allowlist_and_offline_pip_contract() -> None:
    """Validate build_installer.ps1 ASCII/CRLF, PS 5.1 quote safety, allowlist, SHA-256, and pip."""
    raw = BUILD_PS1.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf"), "build_installer.ps1 must not contain UTF-8 BOM"
    text = raw.decode("ascii")

    # Strict CRLF line endings (zero bare LF).
    assert b"\r\n" in raw, "build_installer.ps1 must use CRLF line endings"
    assert b"\n" not in raw.replace(b"\r\n", b""), "build_installer.ps1 contains bare LF line endings"

    # Required CLI parameters.
    for param in (
        "[string]$Version",
        "[string]$SlicerZip",
        "[string]$SlicerSha256",
        "[string]$MatplotlibWheelDir",
        "[string]$OutDir",
        "[switch]$DryRun",
        "[switch]$Signed",
        "[switch]$SkipIscc",
    ):
        assert param in text, f"Missing parameter {param!r} in build_installer.ps1"

    # Strict allowlist and explicit blocked patterns.
    for blocked in (
        "*.local.json",
        '"cases"',
        '"outputs"',
        '".venv"',
        '".git"',
        '"__pycache__"',
        "*.dcm",
        "*.stl",
        "*.npz",
    ):
        assert blocked in text, f"Missing blocked artifact pattern {blocked!r} in build_installer.ps1"

    # Fail-closed Slicer ZIP SHA-256 verification.
    assert "Get-FileHash" in text
    assert "-Algorithm SHA256" in text
    assert "SHA-256 mismatch" in text

    # Offline pinned matplotlib<3.10 wheel install with --no-index --no-deps protecting numpy/pydicom.
    assert "--no-index" in text
    assert "--no-deps" in text
    assert "matplotlib<3.10" in text
    assert "numpy-" in text
    assert "pydicom-" in text

    # BUILD_MANIFEST.json, launcher compilation, ISCC, .sha256 checksum, signtool verify /pa.
    for token in (
        "BUILD_MANIFEST.json",
        "DIBIXStudio.exe",
        "ISCC.exe",
        ".sha256",
        "signtool.exe",
        "verify /pa",
    ):
        assert token in text, f"Missing build step token {token!r} in build_installer.ps1"

    # PowerShell 5.1 safety: ZERO double quotes inside embedded python -c here-strings,
    # AND every embedded Python probe must parse as valid Python 3.9 AST.
    here_strings = re.findall(r"@'\r?\n(.*?)\r?\n'@", text, flags=re.DOTALL)
    assert len(here_strings) >= 2, "Expected pre/post Python probe here-strings in build_installer.ps1"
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


def test_readme_packaging_documents_required_workflows() -> None:
    """Validate README_PACKAGING.md documents Path A build, ASCII fallback, signing, and smoke checks."""
    text = README_PKG.read_text(encoding="utf-8")
    for required in (
        "DIBIXStudio.exe",
        "dibix_studio.iss",
        "build_installer.ps1",
        "IsAsciiPath",
        _FALLBACK_ASCII_DIR,
        "--no-index --no-deps",
        "signtool verify /pa",
        "workstation_check.py",
        "BUILD_MANIFEST.json",
    ):
        assert required in text, f"Missing {required!r} in README_PACKAGING.md"


def test_this_test_module_is_py39_ast_valid_and_has_no_bare_except_pass() -> None:
    """Verify this test suite is Python 3.9 AST-valid and contains zero bare ``except: pass``."""
    source = THIS_TEST.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(THIS_TEST), feature_version=(3, 9))
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler) and node.type is None:
            if len(node.body) == 1 and isinstance(node.body[0], ast.Pass):
                pytest.fail(f"Bare 'except: pass' forbidden at line {node.lineno}")
            pytest.fail(f"Bare 'except:' handler forbidden at line {node.lineno}")
