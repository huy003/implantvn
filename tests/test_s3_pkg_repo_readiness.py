"""S3-PKG-1: Cross-platform repo packaging readiness tests (DoD #10, R-PKG1-1..5)."""
from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path
import re
import stat
import sys
import threading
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
APP_PATHS_FILE = MODULE_DIR / "ImplantVNLib" / "logic" / "app_paths.py"
LAUNCHER_PATH = MODULE_DIR / "ImplantVNLib" / "logic" / "launcher.py"


def _load_app_paths() -> Any:
    spec = importlib.util.spec_from_file_location("_test_app_paths", str(APP_PATHS_FILE))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_test_app_paths"] = mod
    try:
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.modules.pop("_test_app_paths", None)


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
# 1. R-PKG1-5: slicer/ImplantVN/CMakeLists.txt completeness & deterministic POSIX list
# ---------------------------------------------------------------------------
def test_cmake_lists_every_implantvnlib_py_file_deterministically() -> None:
    text = CMAKE_PATH.read_text(encoding="utf-8")
    scripts = _parse_cmake_list(text, "MODULE_PYTHON_SCRIPTS")

    assert "ImplantVN.py" in scripts
    assert "ImplantVNLib/logic/app_paths.py" in scripts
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

    assert "slicerMacroBuildScriptedModule(" in text
    assert "SCRIPTS ${MODULE_PYTHON_SCRIPTS}" in text
    assert "RESOURCES ${MODULE_PYTHON_RESOURCES}" in text


# ---------------------------------------------------------------------------
# 2. R-PKG1-5: pyproject.toml [build-system], ivn* discovery & schema package-data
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
        pkg_data = data.get("tool", {}).get("setuptools", {}).get("package-data", {})
        assert "schema/*.json" in pkg_data.get("ivn", [])
        assert (ROOT / "ivn" / "schema" / "case.schema.json").is_file()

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
        assert "[tool.setuptools.package-data]" in text
        assert 'ivn = ["schema/*.json"]' in text
        assert (ROOT / "ivn" / "schema" / "case.schema.json").is_file()
        assert 'requires-python = ">=3.9"' in text
        assert 'testpaths = ["tests"]' in text


# ---------------------------------------------------------------------------
# 3. R-PKG1-1: stdlib-only ImplantVNLib/logic/app_paths.py
# ---------------------------------------------------------------------------
def test_app_paths_stdlib_only_derives_layout_and_preserves_existing_env(tmp_path: Path) -> None:
    allowed_stdlib = getattr(
        sys,
        "stdlib_names",
        frozenset({"__future__", "dataclasses", "os", "pathlib", "sys", "typing"}),
    )
    src = APP_PATHS_FILE.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(APP_PATHS_FILE), feature_version=(3, 9))
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler):
            assert node.type is not None, f"Bare except at line {node.lineno}"
            assert not (len(node.body) == 1 and isinstance(node.body[0], ast.Pass))
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] in allowed_stdlib
        if isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] in allowed_stdlib

    app_paths = _load_app_paths()

    # Unset / empty DIBIX_DATA_ROOT -> strict no-op.
    empty_env: dict[str, str] = {}
    assert app_paths.apply_data_root_env(empty_env) is None
    assert empty_env == {}

    # Populated DIBIX_DATA_ROOT derives all 6 dirs + demo_bundles and fills only unset vars.
    data_root = tmp_path / "clinic_data"
    custom_cases = str(tmp_path / "custom_cases")
    env: dict[str, str] = {
        app_paths.DATA_ROOT_ENV: str(data_root),
        app_paths.ENV_CLINIC_CASE_DIR: custom_cases,
        app_paths.ENV_LOG_DIR: "   ",
    }
    paths = app_paths.apply_data_root_env(env, create_dirs=True)
    assert paths is not None
    for subdir in ("cases", "config", "seg", "logs", "reports", "tmp"):
        assert (data_root / subdir).is_dir()

    assert env[app_paths.ENV_CLINIC_CASE_DIR] == custom_cases
    assert env[app_paths.ENV_REAL_CATALOG_FILE] == str(data_root / "config" / "real_catalog.local.json")
    assert env[app_paths.ENV_REAL_UNLOCK_FILE] == str(data_root / "config" / "real_case_unlock.local.json")
    assert env[app_paths.ENV_REAL_PRICE_FILE] == str(data_root / "config" / "real_price_list.local.json")
    assert env[app_paths.ENV_SEG_HOME] == str(data_root / "seg")
    assert env[app_paths.ENV_DEMO_BUNDLE_DIR] == str(data_root / "demo_bundles")
    assert env[app_paths.ENV_LOG_DIR] == str(data_root / "logs")
    assert env[app_paths.ENV_REPORTS_DIR] == str(data_root / "reports")

    # NUL byte and symlinked DIBIX_DATA_ROOT fail closed.
    with pytest.raises(ValueError, match="Invalid DIBIX_DATA_ROOT"):
        app_paths.resolve_app_paths(data_root="bad\x00root", env={})

    if sys.platform != "win32":
        real_dir = tmp_path / "real_root"
        real_dir.mkdir()
        link_dir = tmp_path / "link_root"
        link_dir.symlink_to(real_dir, target_is_directory=True)
        with pytest.raises(ValueError, match="Invalid DIBIX_DATA_ROOT"):
            app_paths.resolve_app_paths(data_root=link_dir, env={})


# ---------------------------------------------------------------------------
# 4. R-PKG1-2 & R-PKG1-3: Launch_ImplantVN.bat portable probe, isolation flags, log redirect & CRLF
# ---------------------------------------------------------------------------
def test_launch_implantvn_bat_probes_portable_slicer_first_with_isolation_and_logging() -> None:
    raw = BAT_PATH.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf"), "Launch_ImplantVN.bat must not contain UTF-8 BOM"
    stripped = raw.replace(b"\r\n", b"")
    assert b"\r\n" in raw and b"\n" not in stripped and b"\r" not in stripped, "Must be strict CRLF"
    text = raw.decode("ascii")

    # R-PKG1-3: Bundled slicer-runtime\Slicer.exe is probed FIRST and validated with :validate_safe_path.
    portable_idx = text.index('if not exist "%IMPLANTVN_ROOT%\\slicer-runtime\\Slicer.exe" goto probe_overrides')
    portable_val_idx = text.index("call :validate_safe_path", portable_idx)
    override_idx = text.index('if defined IMPLANTVN_SLICER_EXE if exist "%IMPLANTVN_SLICER_EXE%"')
    scan_idx = text.index('for /d %%D in ("%LOCALAPPDATA%\\slicer.org\\Slicer 5.*"')
    assert portable_idx < portable_val_idx < override_idx < scan_idx
    assert "goto prepare_launch" in text[portable_val_idx:override_idx]

    # R-PKG1-2: Every launch command includes --ignore-slicerrc and --disable-settings.
    launch_lines = [ln.strip() for ln in text.splitlines() if ln.strip().startswith('"%EXE%" ')]
    assert len(launch_lines) == 4
    for ln in launch_lines:
        assert "--no-splash --no-main-window --ignore-slicerrc --disable-settings" in ln

    # R-PKG1-3: When DIBIX_LOG_DIR is set and validated, output redirects to launch_*.log.
    assert "if not defined DIBIX_LOG_DIR goto dispatch_launch" in text
    assert r'set "LAUNCH_LOG=%SAFE_CHECK%\launch_%RANDOM%_%RANDOM%.log"' in text
    assert any(ln.endswith('>"%LAUNCH_LOG%" 2>&1') for ln in launch_lines)

    # Fail closed if --bundle-dir becomes empty after trimming backslashes (e.g. "\" or "\\").
    for label in (":arg_bundle_dir", ":arg_bundle_dir_eq"):
        block_start = text.index(f"{label}\r\n")
        block = text[block_start : block_start + 360]
        trim_idx = block.index("call :trim_trailing_backslash")
        empty_guard_idx = block.index("if not defined SAFE_CHECK goto invalid_args", trim_idx)
        assign_idx = block.index('set "ARG_BUNDLE_DIR=%SAFE_CHECK%"')
        assert trim_idx < empty_guard_idx < assign_idx, f"{label} must reject empty path after trimming"


# ---------------------------------------------------------------------------
# 5. R-PKG1-1, R-PKG1-4, R-PKG1-5: chairside AST, AppUserModelID, icon & minimal crash hook
# ---------------------------------------------------------------------------
def test_chairside_py39_ast_clean_zero_bare_except_pass_and_identity_invariants() -> None:
    for py_file in (CHAIRSIDE_PATH, APP_PATHS_FILE, LAUNCHER_PATH):
        src = py_file.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(py_file), feature_version=(3, 9))
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler):
                assert node.type is not None, f"Bare except in {py_file.name}:{node.lineno}"
                if py_file in (CHAIRSIDE_PATH, APP_PATHS_FILE):
                    is_only_pass = len(node.body) == 1 and isinstance(node.body[0], ast.Pass)
                    assert not is_only_pass, f"except ...: pass in {py_file.name}:{node.lineno}"

    chair_src = CHAIRSIDE_PATH.read_text(encoding="utf-8")
    assert 'raise RuntimeError("Unexpected ImplantVN module")' in chair_src
    assert 'raise RuntimeError("Unexpected ivn installation")' in chair_src
    assert "_bootstrap_app_paths()" in chair_src
    assert "_bootstrap_app_paths(create_dirs=True)" in chair_src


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

    assert chairside.apply_window_icon(fake_win, fake_qt, root=tmp_path) is False
    assert win_icons == [] and app_icons == []

    assets = tmp_path / "packaging" / "windows" / "assets"
    assets.mkdir(parents=True)
    png = assets / "dibix_studio.png"
    png.write_bytes(b"\x89PNG\r\n\x1a\n")
    assert chairside.apply_window_icon(fake_win, fake_qt, root=tmp_path) is True
    assert len(win_icons) == 1 and win_icons[0].path == str(png)
    assert len(app_icons) == 1 and app_icons[0].path == str(png)

    ico = assets / "dibix_studio.ico"
    ico.write_bytes(b"\x00\x00\x01\x00")
    assert chairside.apply_window_icon(fake_win, fake_qt, root=tmp_path) is True
    assert win_icons[-1].path == str(ico)


def test_minimal_crash_hook_writes_only_type_and_frames_zero_message_or_locals(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    orig_hook = sys.excepthook
    orig_thread_hook = threading.excepthook
    assert chairside.install_sanitized_excepthook(None) is None
    assert chairside.install_sanitized_excepthook("   ") is None
    assert chairside.install_sanitized_excepthook("bad\x00dir") is None
    assert sys.excepthook is orig_hook
    assert threading.excepthook is orig_thread_hook

    fake_home = tmp_path / "ClinicUserHome"
    fake_home.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
    monkeypatch.setenv("USERNAME", "DrSecretUser")
    monkeypatch.setattr(chairside, "_CRASH_FILES_WRITTEN", 0)

    log_dir = tmp_path / "crash_logs"

    def _inner_boom() -> None:
        patient_local_secret = "LOCAL_SECRET_NGUYEN_VAN_A"
        raise RuntimeError(
            f"Cannot open '{fake_home}/Patients/{patient_local_secret}/ct.dcm'; "
            "PatientName=NGUYEN^VAN^A, (0010,0010)=Tran Thi Mai"
        )

    try:
        installed = chairside.install_sanitized_excepthook(log_dir)
        assert callable(installed)
        assert sys.excepthook is installed
        assert threading.excepthook is not orig_thread_hook

        try:
            _inner_boom()
        except RuntimeError as exc:
            sys.excepthook(type(exc), exc, exc.__traceback__)
    finally:
        sys.excepthook = orig_hook
        threading.excepthook = orig_thread_hook

    files = sorted(log_dir.glob("dibix_crash_*.json"))
    assert len(files) == 1
    if sys.platform != "win32":
        assert stat.S_IMODE(files[0].stat().st_mode) == 0o600
    content = files[0].read_text(encoding="utf-8")
    payload = json.loads(content)
    assert set(payload.keys()) == {"schema", "timestamp_utc", "exception_type", "frames"}
    assert "message" not in payload
    assert "locals" not in payload
    assert payload["schema"] == "dibix.crash_summary/1"
    assert payload["exception_type"] == "RuntimeError"
    assert payload["timestamp_utc"].endswith("Z")
    assert len(payload["frames"]) >= 1
    for frame_entry in payload["frames"]:
        assert re.fullmatch(r"[^:]+:[^:]+:\d+", frame_entry), frame_entry
    assert any(":_inner_boom:" in f for f in payload["frames"])

    stderr = capsys.readouterr().err
    assert stderr == "[DIBIX Studio] Unhandled RuntimeError\n"
    combined = content + "\n" + stderr
    for forbidden in (
        str(fake_home),
        "ClinicUserHome",
        "DrSecretUser",
        "LOCAL_SECRET_NGUYEN_VAN_A",
        "NGUYEN",
        "Tran Thi Mai",
        "0010,0010",
        "ct.dcm",
        "Cannot open",
    ):
        assert forbidden not in combined, f"Leaked {forbidden!r} in:\n{combined}"

    if sys.platform != "win32":
        real_dir = tmp_path / "real_logs"
        real_dir.mkdir()
        link_dir = tmp_path / "link_logs"
        link_dir.symlink_to(real_dir, target_is_directory=True)
        assert chairside.install_sanitized_excepthook(link_dir) is None
        assert sys.excepthook is orig_hook
        assert threading.excepthook is orig_thread_hook


def test_crash_hook_retention_10_newest_thread_safety_and_hostile_inputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    orig_hook = sys.excepthook
    orig_thread_hook = threading.excepthook
    log_dir = tmp_path / "retention_logs"
    monkeypatch.setattr(chairside, "_CRASH_FILES_WRITTEN", 0)
    monkeypatch.setattr(chairside, "_MAX_CRASH_FILES_PER_PROCESS", 50)

    class _BadExcType:
        @property
        def __name__(self) -> str:
            raise RuntimeError("/Users/secret/NGUYEN_VAN_A.dcm")

    class _LeakyExcName:
        __name__ = "Leak_/Users/secret/NGUYEN_VAN_A.dcm"

    try:
        h1 = chairside.install_sanitized_excepthook(log_dir)
        h2 = chairside.install_sanitized_excepthook(log_dir)
        assert callable(h1) and callable(h2)
        assert getattr(h2, "_dibix_prev_hook", None) is orig_hook

        # Hostile exc_type / leaky __name__ never raise or leak on stderr.
        sys.excepthook(_BadExcType(), RuntimeError("msg_secret"), None)
        sys.excepthook(_LeakyExcName(), RuntimeError("msg_secret"), None)
        err = capsys.readouterr().err
        assert "NGUYEN" not in err and "secret" not in err and "msg_secret" not in err

        # sys.stderr = None must not break the hook.
        monkeypatch.setattr(sys, "stderr", None)
        sys.excepthook(RuntimeError, RuntimeError("no_stderr_secret"), None)

        # Background thread crash goes through threading.excepthook.
        def _thread_boom() -> None:
            raise RuntimeError("THREAD_SECRET_NGUYEN_VAN_A")

        t = threading.Thread(target=_thread_boom)
        t.start()
        t.join(timeout=5.0)

        # Concurrent burst of 12 more crashes -> total 16 attempts, only 10 newest retained.
        workers = [
            threading.Thread(
                target=lambda idx=i: chairside.sys.excepthook(
                    RuntimeError, RuntimeError(f"STORM_SECRET_{idx}"), None
                )
            )
            for i in range(12)
        ]
        for w in workers:
            w.start()
        for w in workers:
            w.join(timeout=5.0)
    finally:
        sys.excepthook = orig_hook
        threading.excepthook = orig_thread_hook

    files = sorted(log_dir.glob("dibix_crash_*.json"))
    assert len(files) == 10
    for f in files:
        data = json.loads(f.read_text(encoding="utf-8"))
        assert set(data.keys()) == {"schema", "timestamp_utc", "exception_type", "frames"}
        raw_txt = f.read_text(encoding="utf-8")
        assert "SECRET" not in raw_txt and "NGUYEN" not in raw_txt and "secret" not in raw_txt


# ---------------------------------------------------------------------------
# 6. S3-PKG-1 R2 (AUDIT_S3_PKG_2 P1-1): clinic mode CLI & ChairsideWindow mapping
# ---------------------------------------------------------------------------
def _load_launcher_module() -> Any:
    spec = importlib.util.spec_from_file_location("_test_s3_pkg_launcher", str(LAUNCHER_PATH))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_test_s3_pkg_launcher"] = mod
    try:
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.modules.pop("_test_s3_pkg_launcher", None)


def test_clinic_mode_cli_and_chairside_start_fail_closed_mapping(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    launcher = _load_launcher_module()
    assert launcher.MODES == ("demo", "audit", "clinic")
    assert launcher.parse_args([]).mode == "demo"

    # (a) parse_args accepts --mode clinic --headless-smoke with default empty case.
    args = launcher.parse_args(["--", "--mode", "clinic", "--headless-smoke"])
    assert args.mode == "clinic"
    assert args.case is None
    assert args.headless_smoke is True

    # (b) build_command emits isolation flags plus -- --mode clinic --headless-smoke.
    exe = tmp_path / "Slicer"
    cmd = launcher.build_command(exe, tmp_path, mode="clinic", headless_smoke=True)
    assert "--ignore-slicerrc" in cmd and "--disable-settings" in cmd
    sep_idx = cmd.index("--")
    assert cmd[:sep_idx] == [
        str(exe),
        "--no-splash",
        "--no-main-window",
        "--ignore-slicerrc",
        "--disable-settings",
        "--additional-module-paths",
        str(tmp_path / "slicer" / "ImplantVN"),
        "--python-script",
        str(tmp_path / "scripts" / "launch_implantvn_chairside.py"),
    ]
    assert cmd[sep_idx:] == ["--", "--mode", "clinic", "--headless-smoke"]

    # (c) combining --mode clinic with --case fails closed in parse_args and build_command.
    with pytest.raises(SystemExit) as exc_info:
        launcher.parse_args(["--", "--mode", "clinic", "--case", "real_lower"])
    assert exc_info.value.code == 2
    assert capsys.readouterr().err == "Invalid options. Use --help.\n"
    with pytest.raises(ValueError, match="Clinic mode"):
        launcher.build_command(exe, tmp_path, mode="clinic", case="real_lower")

    # (d) ChairsideWindow.start maps args.mode='clinic' -> effective_mode='audit', empty state.
    modes_set: list[str] = []
    opened_cases: list[str] = []
    shown: list[str] = []
    synced: list[str] = []
    session = SimpleNamespace(workflow_mode="demo", demo_bundle=None, demo_scene=None)

    def _set_mode(mode: str) -> None:
        modes_set.append(mode)
        session.workflow_mode = mode

    window = chairside.ChairsideWindow.__new__(chairside.ChairsideWindow)
    window.window = SimpleNamespace(
        show=lambda: shown.append("show"),
        showMaximized=lambda: shown.append("showMaximized"),
        hide=lambda: shown.append("hide"),
    )
    window.manager = SimpleNamespace(threeDWidget=lambda i: i, sliceWidget=lambda name: name)
    window.slicer = SimpleNamespace(app=SimpleNamespace(processEvents=lambda: None))
    window.chrome = SimpleNamespace(sync=lambda: synced.append(session.workflow_mode))
    advanced = SimpleNamespace(setChecked=lambda _checked: None, checked=False)
    window.shell = SimpleNamespace(
        chairside=SimpleNamespace(pages=range(4), advanced=advanced),
        set_workflow_mode=_set_mode,
        session=session,
        open_case=opened_cases.append,
        root_widget=SimpleNamespace(visible=True),
    )

    with pytest.raises(ValueError, match="Clinic mode"):
        window.start(SimpleNamespace(mode="clinic", case="real_lower", headless_smoke=True))
    assert modes_set == [] and opened_cases == [] and shown == []

    window.start(args)
    assert modes_set == ["audit"]
    assert session.workflow_mode == "audit"
    assert opened_cases == []
    assert session.demo_bundle is None and session.demo_scene is None
    assert shown == ["show"]
    assert synced == ["audit", "audit"]
