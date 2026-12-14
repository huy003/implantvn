"""Offline regression checks for the Slicer probes and Windows readiness report."""
from __future__ import annotations

import ast
import json
from pathlib import Path, PurePosixPath

import pytest

from scripts import check_windows_readiness as readiness


ROOT = Path(__file__).resolve().parents[1]
PROBES = ("slicer_implant_edit_check.py", "slicer_session_check.py", "slicer_real_sample_check.py")


def _strings(tree):
    return {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)}


@pytest.mark.parametrize("name", (*PROBES, "slicer_smoke.py"))
def test_headless_scripts_are_ascii_and_python39(name):
    source = (ROOT / "scripts" / name).read_bytes().decode("ascii")
    tree = ast.parse(source, filename=name, feature_version=(3, 9))
    compile(tree, name, "exec")


@pytest.mark.parametrize("name", PROBES)
def test_current_shell_controls_and_audit_mode(name):
    tree = ast.parse((ROOT / "scripts" / name).read_text(encoding="utf-8"))
    ui_path = ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "ui" / "main_shell.py"
    shell = ast.parse(ui_path.read_text(encoding="utf-8"))
    attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)]
    strings = _strings(tree)
    assert not any("ca demo (phantom" in s for s in strings)
    assert "_clinician_input" not in attrs
    assert {"_demo_case_combo", "_load_btn", "_step_buttons", "_step_stack", "_status_label"} <= attrs
    assert {"_require_actor", "_actor_id"} & attrs
    load_labels = {"Nạp ca đã chọn", "Nạp ca mẫu đã chọn"}
    labels = load_labels | {"Bắt đầu rà soát", "Duyệt bước này", "BAC-SI-TAI-MAY"}
    assert labels <= strings & _strings(shell)
    assert any(isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "LOAD_LABELS"
               and ast.literal_eval(n.value) == load_labels for n in tree.body)
    operator = ast.NotIn if name == "slicer_real_sample_check.py" else ast.In
    assert any(isinstance(n, ast.Compare) and ast.unparse(n.left) == "str(shell._load_btn.text)"
               and isinstance(n.ops[0], operator) and ast.unparse(n.comparators[0]) == "LOAD_LABELS"
               for n in ast.walk(tree))
    assert any(c.func.attr == "set_workflow_mode" and c.args and isinstance(c.args[0], ast.Constant)
               and c.args[0].value == "audit" for c in calls)
    created = next(c.lineno for c in calls if c.func.attr == "createNewWidgetRepresentation")
    settings = {
        n.targets[0].slice.value
        for n in ast.walk(tree)
        if isinstance(n, ast.Assign) and n.lineno < created and isinstance(n.targets[0], ast.Subscript)
        and ast.unparse(n.targets[0].value) == "os.environ" and isinstance(n.targets[0].slice, ast.Constant)
        and isinstance(n.value, ast.Constant) and n.value.value == "1"
    }
    assert "IMPLANTVN_NO_AUTOLOAD" in settings
    if name == "slicer_real_sample_check.py":
        assert {"real_lower", "real_upper"} <= strings
        assert {"_real_fdi_combo", "_real_fdi_label", "_demo_warning_label"} <= attrs
        assert not any("[REAL] SKIP" in s for s in strings)
    else:
        assert "IVN_SHOW_PHANTOM" in settings and "r46" in strings
        assert {"platform_spins", "current_pose", "apex_lps"} <= attrs
    if name == "slicer_implant_edit_check.py":
        assert {"diameter_spin", "theta_spin", "undo_btn", "restore_btn", "report_text", "history_text"} <= attrs
    if name == "slicer_session_check.py":
        assert {"session_panel", "session_bundle_dir_provider", "_buttons", "guide_window_panel", "ledger"} <= attrs
        assert {"save", "open", "undo", "redo"} <= strings


def _scan(tmp_path, code):
    target = tmp_path / "probe.py"
    target.write_text(code, encoding="utf-8")
    return [(f.line, f.rule) for f in readiness.scan_file(target, tmp_path)]


def test_paths_and_posix_apis_ignore_comments_and_docstrings(tmp_path):
    # Generate the macOS paths in the probe, including on a Windows host.
    users = PurePosixPath("/", "Users")
    app = PurePosixPath("/", "Applications", "Slicer.app")
    assert _scan(tmp_path, f'''"""Example {users}/foo and os.fork()."""
# signal.SIGKILL
import os as system, signal as sig
path = f"{users}/{{user}}/demo"
launcher = "{app}/Contents/MacOS/Slicer"
system.fork()
sig.signal(sig.SIGUSR1, handle)
from signal import SIGALRM as alarm_signal
sig.signal(sig.SIGTERM, handle)
''') == [(4, "HARDCODED_PATH"), (5, "HARDCODED_PATH"), (6, "POSIX_FORK"),
         (7, "POSIX_SIGNAL"), (8, "POSIX_SIGNAL")]


@pytest.mark.parametrize("guard", [
    'sys.platform != "win32"', 'not sys.platform.startswith("win")', 'os.name == "posix"',
    'sys.platform in ("linux", "darwin")', 'platform.system() != "Windows" and ready',
])
def test_guard_excludes_only_the_non_windows_branch(tmp_path, guard):
    assert _scan(tmp_path, f"""if {guard}:
    os.fork()
    signal.alarm(30)
else:
    signal.signal(signal.SIGHUP, callback)
""") == [(5, "POSIX_SIGNAL")]


def test_wrong_guard_does_not_hide_posix_calls(tmp_path):
    assert _scan(tmp_path, '''if sys.platform == "win32":
    os.fork()
else:
    os.fork()
if sys.platform == "linux" or enabled:
    signal.pause()
''') == [(2, "POSIX_FORK"), (6, "POSIX_SIGNAL")]


def test_short_circuit_and_conditional_guards(tmp_path):
    assert _scan(tmp_path, '''sys.platform != "win32" and os.fork()
sig = signal.SIGTERM if os.name == "nt" else signal.SIGKILL
sys.platform != "win32" or signal.sigwait(signals)
''') == [(3, "POSIX_SIGNAL")]


def test_subprocess_settings_are_checked_per_call(tmp_path):
    assert _scan(tmp_path, '''import subprocess as sp
from subprocess import Popen as start
sp.run(cmd, encoding="utf-8")
start(cmd, env={**os.environ, "PYTHONUTF8": "1"})
sp.check_call(cmd, env=dict(os.environ, PYTHONUTF8="1"))
env = os.environ.copy()
env["PYTHONUTF8"] = "1"
start(cmd, env=env)
env["PYTHONUTF8"] = "0"
sp.run(cmd, env=env)
sp.run(cmd, env={"PYTHONUTF8": "1", **other})
sp.run(cmd, env=unknown_env)
''') == [(3, "SUBPROCESS_UTF8"), (10, "SUBPROCESS_UTF8"), (11, "SUBPROCESS_UTF8"), (12, "SUBPROCESS_UTF8")]


def test_explicit_and_inherited_environments_are_distinct(tmp_path):
    assert _scan(tmp_path, '''import subprocess
os.environ["PYTHONUTF8"] = "1"
subprocess.run(cmd)
subprocess.run(cmd, env={})
env: dict = {"PYTHONUTF8": "1"}
subprocess.run(cmd, env=env)
env.update(PYTHONUTF8="0")
subprocess.run(cmd, env=env)
env.update({"PYTHONUTF8": "1"})
subprocess.run(cmd, env=env)
def separate_scope():
    subprocess.run(cmd, env=env)
''') == [(4, "SUBPROCESS_UTF8"), (8, "SUBPROCESS_UTF8"), (12, "SUBPROCESS_UTF8")]


def test_default_scan_includes_all_three_trees_and_is_advisory(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(readiness, "ROOT", tmp_path)
    for folder in ("ivn", "slicer/ImplantVN", "scripts", "tests"):
        parent = tmp_path / folder
        parent.mkdir(parents=True)
        (parent / "example.py").write_text("os.fork()\n", encoding="utf-8")
    assert readiness.main(["--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["files"] == 3
    assert report["counts"] == {"POSIX_FORK": 3}
    assert {f["file"] for f in report["findings"]} == {
        "ivn/example.py", "slicer/ImplantVN/example.py", "scripts/example.py",
    }


def test_incomplete_scan_is_reported(tmp_path, capsys):
    target = tmp_path / "invalid.py"
    target.write_bytes(b"\xff")
    assert readiness.main([str(target)]) == 1
    assert "SCAN_ERROR" in capsys.readouterr().out
