"""S3-PKG-1: Cross-platform repo packaging readiness tests (DoD #10)."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace
from typing import Any

import pytest

from scripts import launch_implantvn_chairside as chairside

ROOT = Path(__file__).resolve().parents[1]
MODULE_DIR = ROOT / "slicer" / "ImplantVN"
CMAKE_PATH = MODULE_DIR / "CMakeLists.txt"
PYPROJECT_PATH = ROOT / "pyproject.toml"
BAT_PATH = ROOT / "scripts" / "Launch_ImplantVN.bat"
CHAIRSIDE_PATH = ROOT / "scripts" / "launch_implantvn_chairside.py"


def _parse_cmake_list(text: str, var_name: str) -> list[str]:
    pattern = re.compile(rf"set\(\s*{re.escape(var_name)}\b(.*?)\)", re.DOTALL)
    match = pattern.search(text)
    assert match is not None, f"Missing set({var_name} ...) block in CMakeLists.txt"
    entries: list[str] = []
    for raw_line in match.group(1).splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        entries.extend(line.split())
    return entries


# ---------------------------------------------------------------------------
# 1. slicer/ImplantVN/CMakeLists.txt completeness & deterministic POSIX list
# ---------------------------------------------------------------------------
def test_cmake_lists_every_implantvnlib_py_file_deterministically() -> None:
    text = CMAKE_PATH.read_text(encoding="utf-8")
    scripts = _parse_cmake_list(text, "MODULE_PYTHON_SCRIPTS")

    assert "ImplantVN.py" in scripts
    assert len(scripts) == len(set(scripts)), "Duplicate entries found in MODULE_PYTHON_SCRIPTS"

    for entry in scripts:
        assert "\\" not in entry, f"CMake entry must use POSIX slashes: {entry}"
        assert not entry.startswith("/"), f"CMake entry must be relative: {entry}"
        assert (MODULE_DIR / entry).is_file(), f"Stale non-existent CMake entry: {entry}"

    actual_lib_files = sorted(
        p.relative_to(MODULE_DIR).as_posix()
        for p in (MODULE_DIR / "ImplantVNLib").rglob("*.py")
        if "__pycache__" not in p.parts
    )
    cmake_lib_files = [entry for entry in scripts if entry.startswith("ImplantVNLib/")]

    missing = sorted(set(actual_lib_files) - set(cmake_lib_files))
    extra = sorted(set(cmake_lib_files) - set(actual_lib_files))
    assert not missing, f"Missing ImplantVNLib files in CMakeLists.txt: {missing}"
    assert not extra, f"Unexpected stale ImplantVNLib files in CMakeLists.txt: {extra}"
    assert cmake_lib_files == actual_lib_files, "ImplantVNLib entries must be sorted deterministically"
    assert len(actual_lib_files) >= 90, "Expected full V2 ImplantVNLib module set, not stale 12-file V1 list"

    # Keep Slicer 5.8/5.10 scripted module macro intact.
    assert "slicerMacroBuildScriptedModule(" in text
    assert "SCRIPTS ${MODULE_PYTHON_SCRIPTS}" in text
    assert "RESOURCES ${MODULE_PYTHON_RESOURCES}" in text


# ---------------------------------------------------------------------------
# 2. pyproject.toml [build-system] & ivn* package discovery
# ---------------------------------------------------------------------------
def test_pyproject_has_valid_build_system_and_ivn_discovery() -> None:
    text = PYPROJECT_PATH.read_text(encoding="utf-8")
    try:
        import tomllib  # Python 3.11+

        data = tomllib.loads(text)
    except ImportError:  # pragma: no cover - Python 3.9/3.10 fallback
        data = None

    if data is not None:
        build_sys = data.get("build-system", {})
        assert build_sys.get("build-backend") == "setuptools.build_meta"
        requires = build_sys.get("requires", [])
        assert any(isinstance(req, str) and req.startswith("setuptools>=61") for req in requires)

        find_cfg = data.get("tool", {}).get("setuptools", {}).get("packages", {}).get("find", {})
        assert "ivn*" in find_cfg.get("include", [])

        project = data.get("project", {})
        assert project.get("name") == "implantvn"
        assert project.get("version") == "0.1.0-demo"
        assert project.get("requires-python") == ">=3.9"

        pytest_cfg = data.get("tool", {}).get("pytest", {}).get("ini_options", {})
        assert pytest_cfg.get("testpaths") == ["tests"]
    else:  # pragma: no cover
        assert "[build-system]" in text
        assert 'build-backend = "setuptools.build_meta"' in text
        assert "setuptools>=61" in text
        assert "[tool.setuptools.packages.find]" in text
        assert 'include = ["ivn*"]' in text
        assert 'requires-python = ">=3.9"' in text
        assert 'testpaths = ["tests"]' in text


# ---------------------------------------------------------------------------
# 3. scripts/Launch_ImplantVN.bat portable Slicer probe + ASCII/CRLF
# ---------------------------------------------------------------------------
def test_launch_implantvn_bat_probes_portable_slicer_before_localappdata() -> None:
    raw = BAT_PATH.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf"), "Launch_ImplantVN.bat must not contain UTF-8 BOM"
    stripped = raw.replace(b"\r\n", b"")
    assert b"\r\n" in raw and b"\n" not in stripped and b"\r" not in stripped, "Must be strict CRLF"
    text = raw.decode("ascii")

    override_idx = text.index('if defined IMPLANTVN_SLICER_EXE if exist "%IMPLANTVN_SLICER_EXE%"')
    portable_needle = (
        'if not defined EXE if exist "%IMPLANTVN_ROOT%\\slicer-runtime\\Slicer.exe" '
        'if not exist "%IMPLANTVN_ROOT%\\slicer-runtime\\Slicer.exe\\*" '
        'set "EXE=%IMPLANTVN_ROOT%\\slicer-runtime\\Slicer.exe"'
    )
    portable_idx = text.index(portable_needle)
    scan_idx = text.index('for /d %%D in ("%LOCALAPPDATA%\\slicer.org\\Slicer 5.*"')

    assert override_idx < portable_idx < scan_idx, (
        "Precedence must be: IMPLANTVN_SLICER_EXE/SLICER_EXE -> bundled slicer-runtime\\Slicer.exe -> LOCALAPPDATA scan"
    )
    # Must jump to :prepare_launch once portable Slicer is found, skipping LOCALAPPDATA scan.
    between = text[portable_idx:scan_idx]
    assert "if defined EXE goto prepare_launch" in between


# ---------------------------------------------------------------------------
# 4. scripts/launch_implantvn_chairside.py AST, AppUserModelID, icon & crash hook
# ---------------------------------------------------------------------------
def test_chairside_py39_ast_clean_zero_bare_except_pass_and_identity_invariants() -> None:
    src = CHAIRSIDE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(CHAIRSIDE_PATH), feature_version=(3, 9))

    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler):
            assert node.type is not None, f"Bare except found at line {node.lineno}"
            is_only_pass = len(node.body) == 1 and isinstance(node.body[0], ast.Pass)
            assert not is_only_pass, f"except ...: pass found at line {node.lineno}"

    # Bootstrap identity checks must remain intact.
    assert 'raise RuntimeError("Unexpected ImplantVN module")' in src
    assert 'raise RuntimeError("Unexpected ivn installation")' in src


def test_app_user_model_id_noop_on_non_windows_and_calls_shell32_on_windows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert chairside.APP_USER_MODEL_ID == "DITHABI.DIBIXStudio.Implant"
    assert chairside.set_windows_app_user_model_id(platform_name="darwin") is False
    assert chairside.set_windows_app_user_model_id(platform_name="linux") is False

    seen: list[str] = []

    def fake_setter(app_id: str) -> int:
        seen.append(app_id)
        return 0

    fake_windll = SimpleNamespace(
        shell32=SimpleNamespace(SetCurrentProcessExplicitAppUserModelID=fake_setter)
    )
    monkeypatch.setattr(chairside.ctypes, "windll", fake_windll, raising=False)
    assert chairside.set_windows_app_user_model_id(platform_name="win32") is True
    assert seen == ["DITHABI.DIBIXStudio.Implant"]

    # Non-zero HRESULT returns False cleanly.
    fail_windll = SimpleNamespace(
        shell32=SimpleNamespace(SetCurrentProcessExplicitAppUserModelID=lambda _a: 1)
    )
    monkeypatch.setattr(chairside.ctypes, "windll", fail_windll, raising=False)
    assert chairside.set_windows_app_user_model_id(platform_name="win32") is False


def test_apply_window_icon_noop_when_absent_and_loads_when_present(tmp_path: Path) -> None:
    win_icons: list[Any] = []
    app_icons: list[Any] = []

    class _FakeQIcon:
        def __init__(self, path: str) -> None:
            self.path = path

    fake_app = SimpleNamespace(setWindowIcon=app_icons.append)
    fake_qt = SimpleNamespace(
        QIcon=_FakeQIcon,
        QApplication=SimpleNamespace(instance=lambda: fake_app),
    )
    fake_win = SimpleNamespace(setWindowIcon=win_icons.append)

    # Absent asset -> safe no-op.
    assert chairside.apply_window_icon(fake_win, fake_qt, root=tmp_path) is False
    assert win_icons == [] and app_icons == []

    # Present .png fallback -> loads cleanly.
    assets = tmp_path / "packaging" / "windows" / "assets"
    assets.mkdir(parents=True)
    png = assets / "dibix_studio.png"
    png.write_bytes(b"\x89PNG\r\n\x1a\n")
    assert chairside.apply_window_icon(fake_win, fake_qt, root=tmp_path) is True
    assert len(win_icons) == 1 and win_icons[0].path == str(png)
    assert len(app_icons) == 1 and app_icons[0].path == str(png)

    # Present .ico takes precedence over .png.
    ico = assets / "dibix_studio.ico"
    ico.write_bytes(b"\x00\x00\x01\x00")
    assert chairside.apply_window_icon(fake_win, fake_qt, root=tmp_path) is True
    assert win_icons[-1].path == str(ico)


def test_sanitized_crash_hook_strips_home_paths_and_phi(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Empty / None log_dir is a clean no-op that never mutates sys.excepthook.
    orig_hook = sys.excepthook
    assert chairside.install_sanitized_excepthook(None) is None
    assert chairside.install_sanitized_excepthook("   ") is None
    assert sys.excepthook is orig_hook

    fake_home = tmp_path / "ClinicUserHome"
    fake_home.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
    monkeypatch.setenv("USERNAME", "DrSecretUser")

    log_dir = tmp_path / "crash_logs"
    try:
        installed = chairside.install_sanitized_excepthook(log_dir)
        assert callable(installed)
        assert sys.excepthook is installed

        raw_msg = (
            f"Cannot open '{fake_home}/Patients/ct.dcm' or "
            r"C:\Users\BS\Ca Nguyen, Van A (2026)\scan.nii.gz; "
            "PatientName=NGUYEN^VAN^A, (0010,0010)=Tran Thi Mai, "
            "PatientID=0123456789, email=patient@clinic.vn, phone=+84 912-345-678, "
            "for Nguyễn Văn A (user DrSecretUser)"
        )
        sys.excepthook(RuntimeError, RuntimeError(raw_msg), None)
    finally:
        sys.excepthook = orig_hook

    files = sorted(log_dir.glob("dibix_crash_*.json"))
    assert len(files) == 1
    content = files[0].read_text(encoding="utf-8")
    payload = json.loads(content)
    assert payload["schema"] == "dibix.crash_summary/1"
    assert payload["exception_type"] == "RuntimeError"
    assert payload["timestamp_utc"].endswith("Z")

    stderr = capsys.readouterr().err
    combined = content + "\n" + stderr
    for forbidden in (
        str(fake_home),
        "ClinicUserHome",
        "DrSecretUser",
        "NGUYEN^VAN^A",
        "Nguyen",
        "Van A",
        "Nguyễn",
        "Tran Thi Mai",
        "0010,0010",
        "0123456789",
        "patient@clinic.vn",
        "912-345-678",
        "scan.nii.gz",
        "ct.dcm",
    ):
        assert forbidden not in combined, f"Leaked {forbidden!r} in:\n{combined}"

    assert "<redacted_path>" in payload["message"]
    assert "<redacted_phi>" in payload["message"]

    # Clean technical ASCII message stays legible.
    tech = chairside.sanitize_crash_message("CUDA out of memory (batch=1, shape 128/64, GPU/CPU fallback)")
    assert tech == "CUDA out of memory (batch=1, shape 128/64, GPU/CPU fallback)"

    # Symlinked log_dir must be rejected without mutating sys.excepthook.
    if sys.platform != "win32":
        real_dir = tmp_path / "real_logs"
        real_dir.mkdir()
        link_dir = tmp_path / "link_logs"
        link_dir.symlink_to(real_dir, target_is_directory=True)
        assert chairside.install_sanitized_excepthook(link_dir) is None
        assert sys.excepthook is orig_hook
