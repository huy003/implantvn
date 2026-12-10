"""Offline unit tests for ``scripts/slicer_smoke.py`` using mocked ``slicer`` / ``qt`` (A9-11).

100% SYNTHETIC — ZERO patient data, all temporary files isolated in ``tmp_path``.
"""
from __future__ import annotations

import ast
import importlib
import sys
import types
from pathlib import Path
from typing import Any, List, Optional

import pytest

_EXT_DIR = Path(__file__).resolve().parents[1]
_REPO_ROOT = _EXT_DIR.parents[1]
_SMOKE_SCRIPT = _REPO_ROOT / "scripts" / "slicer_smoke.py"

if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts import slicer_smoke  # noqa: E402
from scripts.check_portability import scan_file  # noqa: E402


def _make_fake_slicer(
    *,
    version: str = "5.8.1-offline-mock",
    registered_modules: Optional[List[str]] = None,
    with_implantvn_ns: bool = True,
) -> types.ModuleType:
    """Build a lightweight fake ``slicer`` module for offline smoke tests."""
    slicer_mod = types.ModuleType("slicer")
    mods_list = list(registered_modules) if registered_modules is not None else ["Welcome", "ImplantVN"]

    class _FakeModuleManager:
        def modulesNames(self) -> List[str]:  # noqa: N802
            return list(mods_list)

    class _FakeApp:
        applicationVersion = version

        def moduleManager(self) -> _FakeModuleManager:  # noqa: N802
            return _FakeModuleManager()

    class _FakeUtil:
        @staticmethod
        def pip_install(pkg: str) -> None:
            _ = pkg

    modules_ns = types.SimpleNamespace()
    if with_implantvn_ns:
        modules_ns.implantvn = types.SimpleNamespace(path=str(_EXT_DIR / "ImplantVN.py"))

    slicer_mod.app = _FakeApp()
    slicer_mod.modules = modules_ns
    slicer_mod.util = _FakeUtil()
    return slicer_mod


def _make_fake_qt() -> types.ModuleType:
    """Build a minimal fake ``qt`` module so registration check runs offline."""
    return types.ModuleType("qt")


def test_slicer_smoke_offline_full_pass(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_slicer = _make_fake_slicer()
    fake_qt = _make_fake_qt()
    monkeypatch.setitem(sys.modules, "slicer", fake_slicer)
    monkeypatch.setitem(sys.modules, "qt", fake_qt)
    monkeypatch.setenv("TMPDIR", str(tmp_path))

    before_entries = set(p.name for p in tmp_path.iterdir())
    summary = slicer_smoke.run_smoke(repo_root=_REPO_ROOT, verbose=True)
    after_entries = set(p.name for p in tmp_path.iterdir())

    captured = capsys.readouterr().out
    assert summary.exit_code == 0
    assert summary.failed_count == 0
    # 6 bước lõi PASS; 2 bước demo_scene_* cần MRML thật nên SKIP ngoài Slicer.
    assert summary.skipped_count == 2
    assert summary.passed_count == 6 and summary.total_count == 8
    assert all(
        step.status == ("SKIP" if step.name.startswith("demo_scene_") else "PASS")
        for step in summary.steps
    )
    assert {s.name for s in summary.steps if s.status == "SKIP"} == {"demo_scene_r46", "demo_scene_r16"}
    assert "PASS: 6/8 (SKIP: 2)" in captured

    by_name = {step.name: step for step in summary.steps}
    assert by_name["env_info"].details["slicer"] == "5.8.1-offline-mock"
    assert by_name["pano_step_phantom"].details["target_site_fdi"] == 46
    assert by_name["pano_step_phantom"].details["review_status"] == "draft_ai"
    assert by_name["decision_panel_phantom"].details["ai_rejected"] is True
    assert by_name["decision_panel_phantom"].details["reviewer"] == "SYNTHETIC-REVIEWER-1"
    assert by_name["decision_panel_phantom"].details["kb_verified"] is True
    assert by_name["slicer_registration_check"].details["discovered_via_module_manager"] is True

    # Ensure TemporaryDirectory inside decision_panel_phantom left zero artifacts behind
    assert after_entries == before_entries


def test_slicer_smoke_exec_in_console_style(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_slicer = _make_fake_slicer()
    fake_qt = _make_fake_qt()
    monkeypatch.setitem(sys.modules, "slicer", fake_slicer)
    monkeypatch.setitem(sys.modules, "qt", fake_qt)
    monkeypatch.chdir(tmp_path)

    source = _SMOKE_SCRIPT.read_text(encoding="utf-8")
    exec(compile(source, str(_SMOKE_SCRIPT), "exec"), {"__name__": "__main__"})

    out = capsys.readouterr().out
    assert "[PASS] env_info:" in out
    assert "[PASS] pano_step_phantom:" in out
    assert "[PASS] decision_panel_phantom:" in out
    assert "[PASS] slicer_registration_check:" in out
    assert "PASS: 6/8 (SKIP: 2)" in out


def test_slicer_smoke_missing_matplotlib_still_passes_core(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_slicer = _make_fake_slicer()
    fake_qt = _make_fake_qt()
    monkeypatch.setitem(sys.modules, "slicer", fake_slicer)
    monkeypatch.setitem(sys.modules, "qt", fake_qt)

    for key in list(sys.modules):
        if key == "matplotlib" or key.startswith("matplotlib."):
            monkeypatch.delitem(sys.modules, key, raising=False)

    orig_import_module = importlib.import_module

    def _blocked_mpl_import(name: str, package: Optional[str] = None) -> Any:
        if name == "matplotlib" or name.startswith("matplotlib."):
            raise ImportError("Simulated missing matplotlib")
        return orig_import_module(name, package=package)

    monkeypatch.setattr(importlib, "import_module", _blocked_mpl_import)

    summary = slicer_smoke.run_smoke(repo_root=_REPO_ROOT, verbose=True)
    out = capsys.readouterr().out

    assert summary.exit_code == 0
    assert summary.failed_count == 0
    env_step = {s.name: s for s in summary.steps}["env_info"]
    assert env_step.status == "PASS"
    assert env_step.details["matplotlib"] is None
    assert 'slicer.util.pip_install("matplotlib")' in out


def test_slicer_smoke_unregistered_module_prints_remediation_and_fails(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_slicer = _make_fake_slicer(
        registered_modules=["Welcome", "SegmentEditor"],
        with_implantvn_ns=False,
    )
    fake_qt = _make_fake_qt()
    monkeypatch.setitem(sys.modules, "slicer", fake_slicer)
    monkeypatch.setitem(sys.modules, "qt", fake_qt)

    summary = slicer_smoke.run_smoke(repo_root=_REPO_ROOT, verbose=True)
    out = capsys.readouterr().out

    assert summary.exit_code == 1
    reg_step = {s.name: s for s in summary.steps}["slicer_registration_check"]
    assert reg_step.status == "FAIL"
    assert "Additional module paths" in reg_step.message
    assert "Restart 3D Slicer" in reg_step.message
    assert "[FAIL] slicer_registration_check:" in out


def test_slicer_smoke_missing_repo_path_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setitem(sys.modules, "slicer", _make_fake_slicer())
    monkeypatch.setitem(sys.modules, "qt", _make_fake_qt())

    bad_repo = tmp_path / "does_not_exist"
    exit_code = slicer_smoke.main(["--repo", str(bad_repo)])
    out = capsys.readouterr().out

    assert exit_code == 1
    assert "[FAIL] sys_path_setup:" in out
    assert "FAIL:" in out


def test_slicer_smoke_broken_import_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setitem(sys.modules, "slicer", _make_fake_slicer())
    monkeypatch.setitem(sys.modules, "qt", _make_fake_qt())
    monkeypatch.setitem(sys.modules, "ImplantVN", None)

    summary = slicer_smoke.run_smoke(repo_root=_REPO_ROOT, verbose=True)
    out = capsys.readouterr().out

    assert summary.exit_code == 1
    by_name = {s.name: s for s in summary.steps}
    assert by_name["import_module"].status == "FAIL"
    assert by_name["pano_step_phantom"].status == "SKIP"
    assert by_name["decision_panel_phantom"].status == "SKIP"
    assert "[FAIL] import_module:" in out


def test_slicer_smoke_python39_ast_and_portability() -> None:
    src = _SMOKE_SCRIPT.read_text(encoding="utf-8")
    ast.parse(src, filename=str(_SMOKE_SCRIPT), feature_version=(3, 9))
    violations = scan_file(_SMOKE_SCRIPT, display_root=_REPO_ROOT)
    assert violations == []


def test_smoke_script_is_ascii_and_module_layout_slicer_safe() -> None:
    """Slicer 5.8 doc --python-script bang ascii va quet moi .py cap dau nhu scripted module."""
    _SMOKE_SCRIPT.read_bytes().decode("ascii")
    (_REPO_ROOT / "scripts" / "slicer_demo_capture.py").read_bytes().decode("ascii")
    top_py = sorted(p.name for p in _EXT_DIR.glob("*.py"))
    assert top_py == ["ImplantVN.py"]
    assert not (_EXT_DIR / "logic").exists() and not (_EXT_DIR / "ui").exists()
    assert (_EXT_DIR / "ImplantVNLib" / "__init__.py").is_file()
