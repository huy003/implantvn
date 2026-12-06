"""Unit, CLI, and Python 3.9 compatibility tests for scripts/run_all_checks.py."""
from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path, PureWindowsPath
from typing import Dict, List, Sequence

import pytest

from scripts import run_all_checks as rac

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "run_all_checks.py"


def _make_mock_runner(
    *,
    git_rc: int = 0,
    git_stdout: str = "abc1234\n",
    pytest_rc: int = 0,
    pytest_stdout: str = "42 passed in 0.50s\n",
    pytest_stderr: str = "",
    portability_rc: int = 0,
    portability_stdout: str = "OK: 0 portability violations found.\n",
    portability_stderr: str = "",
    recorded_cmds: List[List[str]] | None = None,
    recorded_envs: List[Dict[str, str]] | None = None,
):
    """Build a fast in-memory subprocess runner for unit tests."""

    def _runner(
        cmd: Sequence[str],
        cwd: Path,
        env: Dict[str, str],
    ) -> subprocess.CompletedProcess:
        cmd_list = list(cmd)
        if recorded_cmds is not None:
            recorded_cmds.append(cmd_list)
        if recorded_envs is not None:
            recorded_envs.append(dict(env))

        if cmd_list[:2] == ["git", "rev-parse"]:
            return subprocess.CompletedProcess(cmd_list, git_rc, stdout=git_stdout, stderr="")
        if len(cmd_list) >= 3 and cmd_list[1:3] == ["-m", "pytest"]:
            return subprocess.CompletedProcess(
                cmd_list, pytest_rc, stdout=pytest_stdout, stderr=pytest_stderr
            )
        if len(cmd_list) >= 2 and Path(cmd_list[1]).name == "check_portability.py":
            return subprocess.CompletedProcess(
                cmd_list,
                portability_rc,
                stdout=portability_stdout,
                stderr=portability_stderr,
            )
        raise AssertionError(f"Unexpected command in mock runner: {cmd_list}")

    return _runner


def test_collect_versions_including_missing_matplotlib(monkeypatch: pytest.MonkeyPatch) -> None:
    """Missing matplotlib (e.g. inside 3D Slicer) is reported as 'not_installed'."""
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    versions = rac.collect_versions()
    assert versions["python"] == sys.version.split()[0]
    assert versions["numpy"] != "not_installed"
    assert versions["scipy"] != "not_installed"
    assert versions["pydicom"] != "not_installed"
    assert versions["pytest"] != "not_installed"
    assert versions["matplotlib"] == "not_installed"


def test_collect_versions_custom_importer_missing_package() -> None:
    """Custom importer raising ImportError returns 'not_installed' cleanly."""

    class _FakeMod:
        __version__ = "1.26.4"

    def _fake_import(name: str):
        if name == "matplotlib":
            raise ImportError("No module named 'matplotlib'")
        return _FakeMod()

    versions = rac.collect_versions(importer=_fake_import)
    assert versions["numpy"] == "1.26.4"
    assert versions["matplotlib"] == "not_installed"


def test_run_checks_all_pass_writes_valid_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """All checks passing exits 0, writes valid check_report.json, and prints PASS."""
    report_path = tmp_path / "out" / "check_report.json"
    cmds: List[List[str]] = []
    envs: List[Dict[str, str]] = []
    runner = _make_mock_runner(recorded_cmds=cmds, recorded_envs=envs)

    exit_code = rac.main(
        ["--repo-root", str(tmp_path), "--out", str(report_path)],
        runner=runner,
        versions_collector=lambda: {
            "python": "3.9.10",
            "numpy": "1.26.4",
            "scipy": "1.11.4",
            "pydicom": "2.4.4",
            "matplotlib": "not_installed",
            "pytest": "8.0.0",
        },
    )

    assert exit_code == 0
    assert report_path.is_file()

    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["overall_passed"] is True
    assert payload["exit_code"] == 0
    assert payload["environment"]["git_commit"] == "abc1234"
    assert payload["versions"]["matplotlib"] == "not_installed"
    assert payload["checks"]["pytest"]["passed"] is True
    assert payload["checks"]["portability"]["passed"] is True

    # Verify default pytest and portability commands + PYTHONPATH injection.
    pytest_cmd = [c for c in cmds if len(c) >= 3 and c[1:3] == ["-m", "pytest"]][0]
    assert pytest_cmd[3:] == ["-q", "tests", "slicer/ImplantVN/tests"]
    port_cmd = [c for c in cmds if len(c) >= 2 and Path(c[1]).name == "check_portability.py"][0]
    assert port_cmd[2:] == ["ivn", "scripts", "slicer"]
    assert str(tmp_path.resolve()) in envs[-1]["PYTHONPATH"]

    stdout = capsys.readouterr().out
    assert "[PASS] pytest" in stdout
    assert "[PASS] portability" in stdout
    assert "OVERALL: PASS" in stdout


def test_run_checks_pytest_fail_returns_nonzero(tmp_path: Path) -> None:
    """When pytest fails, main returns 1 and marks overall_passed False."""
    report_path = tmp_path / "check_report.json"
    runner = _make_mock_runner(
        pytest_rc=1,
        pytest_stdout="FAILED tests/test_demo.py::test_x\n1 failed, 5 passed in 0.20s\n",
    )

    exit_code = rac.main(
        ["--repo-root", str(tmp_path), "--out", str(report_path)],
        runner=runner,
        versions_collector=lambda: {"python": "3.9.10", "numpy": "1.26.4"},
    )

    assert exit_code == 1
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["overall_passed"] is False
    assert payload["exit_code"] == 1
    assert payload["checks"]["pytest"]["passed"] is False
    assert payload["checks"]["pytest"]["returncode"] == 1
    assert payload["checks"]["portability"]["passed"] is True


def test_run_checks_portability_fail_returns_nonzero(tmp_path: Path) -> None:
    """When portability check fails, main returns 1 even if pytest passes."""
    report_path = tmp_path / "check_report.json"
    runner = _make_mock_runner(
        portability_rc=1,
        portability_stdout="ivn/demo.py:3: [HARDCODED_PATH] Hardcoded path\n",
    )

    exit_code = rac.main(
        ["--repo-root", str(tmp_path), "--out", str(report_path)],
        runner=runner,
        versions_collector=lambda: {"python": "3.9.10", "numpy": "1.26.4"},
    )

    assert exit_code == 1
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["overall_passed"] is False
    assert payload["checks"]["pytest"]["passed"] is True
    assert payload["checks"]["portability"]["passed"] is False
    assert payload["checks"]["portability"]["returncode"] == 1


def test_skip_slicer_tests_and_missing_git_graceful(tmp_path: Path) -> None:
    """--skip-slicer-tests omits slicer/ImplantVN/tests and missing git yields 'unknown'."""
    report_path = tmp_path / "check_report.json"
    cmds: List[List[str]] = []
    runner = _make_mock_runner(git_rc=128, git_stdout="", recorded_cmds=cmds)

    exit_code = rac.main(
        ["--repo-root", str(tmp_path), "--out", str(report_path), "--skip-slicer-tests"],
        runner=runner,
        versions_collector=lambda: {"python": "3.9.10"},
    )

    assert exit_code == 0
    pytest_cmd = [c for c in cmds if len(c) >= 3 and c[1:3] == ["-m", "pytest"]][0]
    assert pytest_cmd[3:] == ["-q", "tests"]

    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["environment"]["git_commit"] == "unknown"
    assert payload["checks"]["pytest"]["skip_slicer_tests"] is True


def test_simulated_windows_paths_sanitized_zero_phi_and_no_username_leak(
    tmp_path: Path,
) -> None:
    """Simulated Windows user paths and host home paths are stripped from check_report.json."""
    win_repo = PureWindowsPath("C:\\Users\\dr_huy\\Desktop\\implantvn")
    win_test_file = win_repo / "tests" / "test_case.py"
    win_slicer_path = PureWindowsPath("C:/Users/dr_huy/AppData/Local/Slicer/python.exe")
    mac_host_home = str(Path.home())
    mac_username = Path.home().name

    simulated_stdout = (
        f"FAILED {win_test_file}::test_x - FileNotFoundError\n"
        f"Slicer executable: {win_slicer_path}\n"
        f"Host leakage check: {mac_host_home}/secret/path\n"
        "1 failed in 0.10s\n"
    )
    report_path = tmp_path / "check_report.json"
    runner = _make_mock_runner(pytest_rc=1, pytest_stdout=simulated_stdout)

    exit_code = rac.main(
        ["--repo-root", str(tmp_path), "--out", str(report_path)],
        runner=runner,
        versions_collector=lambda: {"python": "3.9.10"},
    )

    assert exit_code == 1
    raw_json = report_path.read_text(encoding="utf-8")
    assert "dr_huy" not in raw_json
    assert str(win_repo) not in raw_json
    assert "C:\\Users\\" not in raw_json
    assert "C:/Users/" not in raw_json
    assert "/Users/" not in raw_json
    assert mac_host_home not in raw_json
    if mac_username:
        assert mac_username not in raw_json
    assert "<USER_HOME>" in raw_json


def test_real_cli_invocation_subset(tmp_path: Path) -> None:
    """Real subprocess run of scripts/run_all_checks.py on tests/test_portability.py passes."""
    report_path = tmp_path / "real_report.json"
    res = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--out",
            str(report_path),
            "--pytest-args",
            "tests/test_portability.py",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )

    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    assert report_path.is_file()
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["overall_passed"] is True
    assert payload["checks"]["pytest"]["passed"] is True
    assert payload["checks"]["portability"]["passed"] is True
    assert "OVERALL: PASS" in res.stdout

    raw_json = report_path.read_text(encoding="utf-8")
    assert str(Path.home()) not in raw_json


def test_run_all_checks_python39_ast_compatible() -> None:
    """scripts/run_all_checks.py must parse cleanly under Python 3.9 grammar."""
    source = SCRIPT_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(SCRIPT_PATH), feature_version=(3, 9))
    assert isinstance(tree, ast.Module)
