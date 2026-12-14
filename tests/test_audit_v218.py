"""AUDIT-V218: independent cross-audit probes for V2-18 (Antigravity / Gemini)."""
from __future__ import annotations

import ast
import importlib.util
import os
import subprocess
import sys
import types
from pathlib import Path, PureWindowsPath

import pytest

from scripts import check_windows_readiness as readiness


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = (
    "slicer_implant_edit_check.py",
    "slicer_session_check.py",
    "slicer_real_sample_check.py",
)


def _load_module(rel_path: str, mod_name: str):
    spec = importlib.util.spec_from_file_location(mod_name, ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _scan(tmp_path: Path, code: str) -> list[tuple[int, str]]:
    target = tmp_path / "probe.py"
    target.write_text(code, encoding="utf-8")
    return [(f.line, f.rule) for f in readiness.scan_file(target, tmp_path)]


def test_real_sample_script_fails_closed_when_missing_either_real_case(monkeypatch):
    """Missing real_lower or real_upper must raise AssertionError, never SKIP."""
    mod = _load_module("scripts/slicer_real_sample_check.py", "_audit_real_sample_check")

    class _FakeBtn:
        def __init__(self, text: str, *, enabled: bool = True):
            self.text = text
            self.enabled = enabled
            self.checked = False

        def click(self):
            pass

        def toggle(self):
            self.checked = not self.checked

    class _FakeCombo:
        def __init__(self, items: list[str]):
            self._items = items
            self.currentIndex = 0

        def findData(self, key: str) -> int:
            return self._items.index(key) if key in self._items else -1

        def setCurrentIndex(self, idx: int) -> None:
            self.currentIndex = idx

    class _FakeLabel:
        def __init__(self, text: str = ""):
            self.text = text

    class _FakeChairside:
        def __init__(self):
            self.advanced = _FakeBtn("Nang cao")

            def _set_checked(v: bool):
                self.advanced.checked = v

            self.advanced.setChecked = _set_checked  # type: ignore[attr-defined]

    class _FakeSession:
        def __init__(self):
            self.workflow_mode = "demo"
            self.demo_bundle = types.SimpleNamespace(case_key="real_lower")
            self.current_step = 1

    class _FakeShell:
        def __init__(self, combo_keys: list[str]):
            self.chairside = _FakeChairside()
            self.session = _FakeSession()
            self._demo_case_combo = _FakeCombo(combo_keys)
            self._load_btn = _FakeBtn("N\u1ea1p ca \u0111\u00e3 ch\u1ecdn", enabled=True)
            self._status_label = _FakeLabel("")
            self._demo_warning_label = _FakeLabel("NG\u01af\u1edcI TH\u1eacT")
            self._step_buttons = {i: _FakeBtn(f"{i}.") for i in range(1, 10)}

        def set_workflow_mode(self, mode: str) -> None:
            self.session.workflow_mode = mode

        def _require_actor(self) -> str:
            return "BAC-SI-TAI-MAY"

    def _run_with_keys(keys: list[str]):
        shell = _FakeShell(keys)
        fake_slicer = types.ModuleType("slicer")
        fake_slicer.app = types.SimpleNamespace(processEvents=lambda: None)
        fake_slicer.modules = types.SimpleNamespace(
            implantvn=types.SimpleNamespace(
                createNewWidgetRepresentation=lambda: types.SimpleNamespace(
                    self=lambda: types.SimpleNamespace(shell_view=shell)
                )
            )
        )
        fake_slicer.util = types.SimpleNamespace(getNodesByClass=lambda _cls: [])
        fake_qt = types.ModuleType("qt")
        fake_qt.QPushButton = _FakeBtn

        monkeypatch.delenv("IVN_EXTERNAL_SAMPLES_DIR", raising=False)
        monkeypatch.delenv("IMPLANTVN_DEMO_BUNDLE_DIR", raising=False)
        monkeypatch.setitem(sys.modules, "slicer", fake_slicer)
        monkeypatch.setitem(sys.modules, "qt", fake_qt)
        mod.main()

    # Neither real case available -> must fail, not SKIP.
    with pytest.raises(AssertionError, match="combo thieu muc real_lower"):
        _run_with_keys(["r46", "r16"])

    # Only real_lower available -> fails on scene/combo check, never skips real_upper.
    with pytest.raises(AssertionError):
        _run_with_keys(["real_lower"])


def test_scripts_never_forge_approval_or_use_clinician_input():
    """Verify V2-18 probes drive real UI/actor without forging Approval or _clinician_input."""
    for name in SCRIPTS:
        source = (ROOT / "scripts" / name).read_bytes().decode("ascii")
        tree = ast.parse(source, filename=name)
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        strings = {
            n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
        }

        assert "Approval" not in names
        assert "_clinician_input" not in attrs
        assert "SYNTHETIC-REVIEWER-1" not in strings
        assert not any("BYPASS" in s or "SKIP_" in s for s in strings)

        # Every gate approval action in these scripts goes through the UI button.
        approve_calls = [
            n for n in ast.walk(tree)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "approve"
        ]
        assert approve_calls == []


def test_windows_pure_path_and_non_ancestor_display_root(tmp_path):
    """Windows backslash paths must not trigger macOS literal rule; non-ancestor root works."""
    win_sample = PureWindowsPath(r"C:\Users\clinician\ImplantVN\bundles\r46")
    assert win_sample.parts[:2] == ("C:\\", "Users")

    code = (
        'from pathlib import PureWindowsPath\n'
        'win_p = PureWindowsPath(r"C:\\Users\\clinician\\ImplantVN")\n'
        'mac_p = "/Users/clinician/ImplantVN"\n'
        'app_p = "/Applications/Slicer.app/Contents/MacOS/Slicer"\n'
    )
    assert _scan(tmp_path, code) == [(3, "HARDCODED_PATH"), (4, "HARDCODED_PATH")]

    # Non-ancestor display_root must fall back cleanly to POSIX path string without crashing.
    target = tmp_path / "other.py"
    target.write_text("os.fork()\n", encoding="utf-8")
    findings = readiness.scan_file(target, tmp_path / "unrelated_root")
    assert len(findings) == 1
    assert findings[0].rule == "POSIX_FORK"
    assert "/" in findings[0].file


def test_subprocess_utf8_and_posix_guard_counterexamples(tmp_path):
    """Verify PYTHONUTF8=1 edge cases and Windows/POSIX guard polarity."""
    code = '''import os, signal, subprocess
from subprocess import run as sp_run

os.environ["PYTHONUTF8"] = "1"
sp_run(["python", "-V"], encoding="utf-8")

def helper():
    # Module-level os.environ mutation is outside helper's block -> advisory finding.
    subprocess.run(["python", "-V"], encoding="utf-8")

subprocess.run(["python", "-V"], env={**os.environ, "PYTHONUTF8": "1"})
subprocess.run(["python", "-V"], env={**os.environ, "PYTHONUTF8": "1", **extra_env})
subprocess.run(["python", "-V"], env={"PYTHONUTF8": "0"})

if sys.platform == "win32":
    signal.signal(signal.SIGINT, lambda *_: None)
else:
    os.fork()
    signal.alarm(1)

if sys.platform.startswith("win"):
    signal.alarm(2)
'''
    assert _scan(tmp_path, code) == [
        (9, "SUBPROCESS_UTF8"),
        (12, "SUBPROCESS_UTF8"),
        (13, "SUBPROCESS_UTF8"),
        (22, "POSIX_SIGNAL"),
    ]


def test_c_locale_pythonutf8_zero_compiles_all_headless_scripts():
    """Subprocess running under LANG=C LC_ALL=C PYTHONUTF8=0 must read and compile all probes."""
    env = os.environ.copy()
    env.update({"LANG": "C", "LC_ALL": "C", "PYTHONUTF8": "0"})
    targets = [*SCRIPTS, "slicer_smoke.py", "slicer_l5_widgets_check.py", "slicer_chairside_check.py"]
    script = (
        "import ast, sys; from pathlib import Path; "
        "root = Path(sys.argv[1]); "
        "[compile(ast.parse(Path(root / 'scripts' / n).read_text(), n, feature_version=(3, 9)), n, 'exec') "
        "for n in sys.argv[2:]]"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script, str(ROOT), *targets],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"LANG=C PYTHONUTF8=0 failed: {proc.stderr}"
