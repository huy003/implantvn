"""WP V2-165: Mandatory regression tests for XA-UI-SCRIPTS1 P0/P1/P2 hotfixes.

Covers every script/packaging/release-gate finding from XA_UI_SCRIPTS1_CARBON.md:
- P0-01: check_windows_readiness --strict, check_portability DEFAULT_TARGETS including slicer,
         run_release_gate strict Windows-readiness + open exhaustion fail-closed, setup_windows.ps1.
- P0-02: collect_logs PHI scrubbing, symlink rejection & repo containment, untracked git redaction,
         and basename-only skipped path stdout.
- P0-03: check_l6_data_readiness path traversal & symlink containment in volume_file and _find_mesh_in_dir.
- P0-06 & P2-04: windows_smoke_bundle fail-closed on missing test files, 0 passed / skipped tests,
         and strict sys.flags.utf8_mode check (never trusting mutable os.environ["PYTHONUTF8"]).
- P1-02, P1-03, P1-05: UTF-8 console mode on 5 CLI scripts, zero import-time side effects /
         writable default report path / encoding="utf-8" in workstation_check.py, basename-only output
         in ivn_setup_clinic.py & workstation_check.py.
- P1-04 & P3-02: Windows Slicer.exe discovery (ProgramFiles\\slicer.org, ProgramW6432, preview/dated)
         and Launch_ImplantVN.bat (--headless-smoke never hangs on pause, --bundle-dir=<dir> support).
- P1-06: clinic_preflight.py rejects low disk space (0.1 GiB -> ok=False, offline_ready=False).
- P2-01: allow_nan=False on every json.dump(s) across all 8 release/clinic/diagnostic scripts.
"""
from __future__ import annotations

import ast
import importlib
import json
import os
import re
import subprocess
import sys
import time
import unicodedata
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
EXTENSION = ROOT / "slicer" / "ImplantVN"
for _p in (str(ROOT), str(EXTENSION)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts import (  # noqa: E402
    check_l6_data_readiness as l6,
    check_portability as portability,
    check_windows_readiness as readiness,
    clinic_preflight as preflight,
    collect_logs,
    ivn_setup_clinic,
    run_release_gate as release_gate,
    windows_smoke_bundle as smoke_bundle,
    workstation_check,
)

launcher = preflight.launcher


def _flags_with_utf8(utf8_mode: int) -> SimpleNamespace:
    attrs = {
        k: getattr(sys.flags, k)
        for k in dir(sys.flags)
        if not k.startswith("_") and not callable(getattr(sys.flags, k))
    }
    attrs["utf8_mode"] = utf8_mode
    return SimpleNamespace(**attrs)


def _touch_exe(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"MZ")
    if sys.platform != "win32":
        path.chmod(0o755)
    return path


def _symlink_or_skip(link: Path, target: Path) -> None:
    link.parent.mkdir(parents=True, exist_ok=True)
    try:
        link.symlink_to(target, target_is_directory=target.is_dir())
    except OSError as exc:
        if os.name == "nt" and getattr(exc, "winerror", None) == 1314:
            pytest.skip("Windows user lacks symlink privilege")
        raise


# ---------------------------------------------------------------------------
# P0-01: Release Gate, Portability DEFAULT_TARGETS, Windows Readiness --strict
# ---------------------------------------------------------------------------
def test_p0_01_portability_default_targets_include_slicer_and_catch_slicer_violation(tmp_path: Path) -> None:
    assert portability.DEFAULT_TARGETS == ("ivn", "slicer", "scripts")
    slicer_file = tmp_path / "slicer" / "bad_ui.py"
    slicer_file.parent.mkdir(parents=True)
    slicer_file.write_text('P = "/Users/alice/cbct.nii.gz"\n', encoding="utf-8")
    violations = portability.scan_targets([tmp_path / "slicer"], display_root=tmp_path)
    assert any(v.rule == "HARDCODED_PATH" and v.file == "slicer/bad_ui.py" for v in violations)


def test_p0_01_windows_readiness_strict_fails_on_violations_while_advisory_preserved(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad = tmp_path / "bad_win.py"
    bad.write_text(
        'import os, signal, subprocess\nos.fork()\nos.kill(1, signal.SIGKILL)\n'
        'P = "/Users/alice/cbct.nii.gz"\nsubprocess.run(["echo", "hi"])\n',
        encoding="utf-8",
    )
    # Default advisory mode stays exit 0 (preserves existing V2-18 contract)
    assert readiness.main(["--json", str(bad)]) == 0
    adv_payload = json.loads(capsys.readouterr().out)
    assert len(adv_payload["findings"]) == 4

    # Strict mode MUST fail closed with exit 1
    assert readiness.main(["--strict", "--json", str(bad)]) == 1
    strict_payload = json.loads(capsys.readouterr().out)
    assert strict_payload["counts"] == {
        "POSIX_FORK": 1,
        "POSIX_SIGNAL": 1,
        "HARDCODED_PATH": 1,
        "SUBPROCESS_UTF8": 1,
    }


def test_p0_01_run_release_gate_uses_strict_windows_readiness_and_blocks_open_exhaustion(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert ("check_windows_readiness.py", "--strict") in release_gate.QUICK

    # Simulate check_wp_gate.py --exhaustion-status reporting open=2 (exit code 0) -> MUST FAIL CLOSED
    def fake_run(cmd, **_kwargs):
        script = Path(cmd[1]).name
        if script == "check_windows_readiness.py":
            assert "--strict" in cmd
        if script == "check_wp_gate.py":
            return subprocess.CompletedProcess(
                cmd, 0, "BSR+OSS Exhaustion Tracker: total=17, open=2\n  OPEN (2): A, B\n"
            )
        return subprocess.CompletedProcess(cmd, 0, "OK\n")

    monkeypatch.setattr(release_gate.launcher, "run_tree", fake_run)
    rc = release_gate.main(["--quick", "--json"])
    assert rc == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert payload["steps"][-1] == {"step": "check_wp_gate.py", "status": "open_exhaustion_items"}


def test_p0_01_setup_windows_ps1_passes_slicer_and_strict_with_crlf_ascii() -> None:
    raw = (ROOT / "scripts" / "setup_windows.ps1").read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    assert b"\r\n" in raw and b"\n" not in raw.replace(b"\r\n", b"")
    text = raw.decode("ascii")
    assert 'check_portability.py") ivn slicer scripts' in text
    assert 'check_windows_readiness.py") --strict ivn slicer scripts' in text


# ---------------------------------------------------------------------------
# P0-02: collect_logs.py PHI scrubbing, symlink rejection, untracked & stdout redaction
# ---------------------------------------------------------------------------
def test_p0_02_collect_logs_scrubs_phi_blocks_symlinks_and_redacts_stdout_and_git_untracked(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = tmp_path / "repo"
    (repo / "logs").mkdir(parents=True)
    subprocess.run(["git", "init"], cwd=str(repo), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@local"], cwd=str(repo), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=str(repo), check=True, capture_output=True)
    (repo / "README.md").write_text("hi\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=str(repo), check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(repo), check=True, capture_output=True)

    # Untracked patient file in repo root
    (repo / "PATIENT_NGUYEN_VAN_A_notes.txt").write_text("secret", encoding="utf-8")

    # Forbidden cases/ file & symlink inside logs/ escaping outside repo
    case_secret = repo / "cases" / "PATIENT_NGUYEN_VAN_A" / "secret.txt"
    case_secret.parent.mkdir(parents=True)
    case_secret.write_text("CONFIDENTIAL PATIENT RECORD: NGUYEN VAN A", encoding="utf-8")

    outside_phi = tmp_path / "outside_patient_chart.txt"
    outside_phi.write_text("OUTSIDE PHI: TRAN THI B 0987654321", encoding="utf-8")
    _symlink_or_skip(repo / "logs" / "sym_outside.log", outside_phi)
    _symlink_or_skip(repo / "logs" / "sym_case.log", case_secret)

    # Log file containing multi-format PHI & non-home Windows path
    (repo / "logs" / "clinic.log").write_text(
        "PatientName: NGUYEN VAN A\n"
        "Phone: 0901234567\n"
        "Email: nguyenvana@clinic.vn\n"
        "CCCD: 012345678901\n"
        "Folder: C:\\ClinicData\\NGUYEN_VAN_A\\cbct.dcm\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "out"
    rc = collect_logs.main(["--repo-root", str(repo), "--out", str(out_dir), "--extra", str(case_secret)])
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "PATIENT_NGUYEN_VAN_A" not in stdout
    assert str(repo) not in stdout

    zips = list(out_dir.glob("*.zip"))
    assert len(zips) == 1
    with zipfile.ZipFile(zips[0], "r") as zf:
        names = set(zf.namelist())
        assert "extra/logs/sym_outside.log" not in names
        assert "extra/logs/sym_case.log" not in names
        assert "extra/logs/clinic.log" in names

        clinic_txt = zf.read("extra/logs/clinic.log").decode("utf-8")
        for secret in ("NGUYEN VAN A", "NGUYEN_VAN_A", "0901234567", "nguyenvana@clinic.vn", "012345678901", "ClinicData"):
            assert secret not in clinic_txt, (secret, clinic_txt)

        git_txt = zf.read("git_commit.txt").decode("utf-8")
        assert "PATIENT_NGUYEN_VAN_A_notes.txt" not in git_txt
        assert "untracked paths redacted" in git_txt


# ---------------------------------------------------------------------------
# P0-03: check_l6_data_readiness.py path traversal & symlink containment
# ---------------------------------------------------------------------------
def test_p0_03_l6_data_readiness_blocks_traversal_and_symlinks(tmp_path: Path) -> None:
    secret_npz = tmp_path / "outside_secret.npz"
    np.savez(secret_npz, data=np.zeros((4, 4, 4), dtype=np.float32), affine=np.eye(4))
    outside_stl = tmp_path / "outside_secret.stl"
    outside_stl.write_text("solid s\nendsolid s\n", encoding="utf-8")

    case_dir = tmp_path / "sinus_case"
    case_dir.mkdir()
    for bad_rel in ("../outside_secret.npz", str(secret_npz), r"C:\outside_secret.npz", "..\\outside_secret.npz"):
        (case_dir / "sinus_case.json").write_text(json.dumps({"volume_file": bad_rel}), encoding="utf-8")
        res = l6.evaluate_group_b_sinus(case_dir)
        assert res["status"] == "INVALID_DATA"
        assert res["reason_code"] == "SINUS_EVAL_ERROR:ValueError"
        with pytest.raises(ValueError, match="UNSAFE_PATH"):
            l6._safe_child_path(case_dir, bad_rel, label="volume_file")

    # Symlink inside case_dir pointing outside must also be rejected
    sym_npz = case_dir / "linked_vol.npz"
    _symlink_or_skip(sym_npz, secret_npz)
    with pytest.raises(ValueError, match="UNSAFE_SYMLINK"):
        l6._safe_child_path(case_dir, "linked_vol.npz", label="volume_file")

    # _find_mesh_in_dir rejects relative traversal, absolute paths, and symlinked meshes
    with pytest.raises(ValueError, match="UNSAFE_PATH"):
        l6._find_mesh_in_dir(case_dir, "primary", "../outside_secret.stl")
    with pytest.raises(ValueError, match="UNSAFE_PATH"):
        l6._find_mesh_in_dir(case_dir, "primary", str(outside_stl))
    sym_mesh = case_dir / "primary.stl"
    _symlink_or_skip(sym_mesh, outside_stl)
    with pytest.raises(ValueError, match="UNSAFE_SYMLINK"):
        l6._find_mesh_in_dir(case_dir, "primary")


# ---------------------------------------------------------------------------
# P0-06 & P2-04: windows_smoke_bundle.py fail-closed pytest & strict utf8_mode
# ---------------------------------------------------------------------------
def test_p0_06_windows_smoke_bundle_fails_on_missing_tests_or_skipped_or_zero_passed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(smoke_bundle.importlib.util, "find_spec", lambda _n: object())

    # 1. Missing test file -> FAIL immediately without running pytest
    spy = Mock(side_effect=AssertionError("pytest must not run when smoke targets are missing"))
    monkeypatch.setattr(smoke_bundle.subprocess, "run", spy)
    res_miss = smoke_bundle.check_windows_pytest_smoke(
        ROOT, test_files=("tests/DOES_NOT_EXIST_V2165.py", "tests/test_v2_26_launcher.py")
    )
    assert res_miss["status"] == "FAIL"
    assert res_miss["missing_targets"] == 1
    spy.assert_not_called()

    # 2. 0 passed, 5 skipped -> FAIL
    monkeypatch.setattr(
        smoke_bundle.subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(returncode=0, stdout="0 passed, 5 skipped in 0.10s", stderr=""),
    )
    res_all_skip = smoke_bundle.check_windows_pytest_smoke(ROOT, test_files=("tests/test_v2_26_launcher.py",))
    assert res_all_skip["status"] == "FAIL"
    assert res_all_skip["passed"] == 0 and res_all_skip["skipped"] == 5

    # 3. Partial skipped -> FAIL
    monkeypatch.setattr(
        smoke_bundle.subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(returncode=0, stdout="5 passed, 1 skipped in 0.10s", stderr=""),
    )
    res_part_skip = smoke_bundle.check_windows_pytest_smoke(ROOT, test_files=("tests/test_v2_26_launcher.py",))
    assert res_part_skip["status"] == "FAIL"

    # 4. All passed, 0 skipped -> PASS
    monkeypatch.setattr(
        smoke_bundle.subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(returncode=0, stdout="12 passed in 0.25s", stderr=""),
    )
    res_ok = smoke_bundle.check_windows_pytest_smoke(ROOT, test_files=("tests/test_v2_26_launcher.py",))
    assert res_ok["status"] == "PASS" and res_ok["passed"] == 12 and res_ok["missing_targets"] == 0


def test_p2_04_windows_smoke_bundle_environment_requires_real_utf8_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_exe = _touch_exe(tmp_path / "Slicer.exe")
    monkeypatch.setattr(smoke_bundle.launcher, "find_slicer", lambda **_kw: fake_exe)
    monkeypatch.setenv("PYTHONUTF8", "1")
    monkeypatch.setattr(smoke_bundle.sys, "flags", _flags_with_utf8(0))
    res_env_only = smoke_bundle.check_environment(platform="win32")
    assert res_env_only["utf8_mode"] is False
    assert res_env_only["utf8_ok"] is False
    assert res_env_only["status"] == "FAIL"

    monkeypatch.setattr(smoke_bundle.sys, "flags", _flags_with_utf8(1))
    res_real = smoke_bundle.check_environment(platform="win32")
    assert res_real["utf8_mode"] is True
    assert res_real["utf8_ok"] is True
    assert res_real["status"] == "PASS"


# ---------------------------------------------------------------------------
# P1-02, P1-03, P1-05: UTF-8 CLI helpers, workstation_check safety, basename-only output
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "mod",
    [portability, readiness, collect_logs, workstation_check, ivn_setup_clinic],
)
def test_p1_02_cli_scripts_expose_utf8_stream_and_reexec_helpers(
    mod, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert callable(getattr(mod, "_configure_utf8_streams", None))
    assert callable(getattr(mod, "_ensure_utf8_mode", None))

    calls = []
    monkeypatch.setattr(
        mod.subprocess,
        "run",
        lambda cmd, **kw: (calls.append((list(cmd), dict(kw["env"]))), SimpleNamespace(returncode=0))[1],
    )
    monkeypatch.setattr(mod.sys, "flags", _flags_with_utf8(0))
    monkeypatch.setattr(mod.sys, "argv", ["tool.py", "--help"])
    monkeypatch.delenv("_IVN_UTF8_REEXEC", raising=False)
    assert mod._ensure_utf8_mode() == 0
    assert calls[0][0][:3] == [sys.executable, "-X", "utf8"]
    assert calls[0][1]["PYTHONUTF8"] == "1" and calls[0][1]["_IVN_UTF8_REEXEC"] == "1"

    monkeypatch.setenv("_IVN_UTF8_REEXEC", "1")
    assert mod._ensure_utf8_mode() is None


def test_p1_03_p1_05_workstation_check_has_main_guard_writable_default_and_no_path_echo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    src = (ROOT / "scripts" / "workstation_check.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    assert any(
        isinstance(n, ast.If)
        and isinstance(n.test, ast.Compare)
        and isinstance(n.test.left, ast.Name)
        and n.test.left.id == "__name__"
        for n in tree.body
    )
    # Default output path must NOT live inside scripts/
    default_out = workstation_check.default_output_path()
    assert default_out.resolve().parent != (ROOT / "scripts").resolve()

    # Subprocess call in nvidia() must pass encoding="utf-8"
    sub_calls = [
        n for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "run"
    ]
    nvidia_run = [c for c in sub_calls if any(kw.arg == "text" for kw in c.keywords)]
    assert nvidia_run and all(any(kw.arg == "encoding" for kw in c.keywords) for c in nvidia_run)

    # Importing / reloading workstation_check must NEVER write scripts/workstation_report.json
    scripts_report = ROOT / "scripts" / "workstation_report.json"
    existed_before = scripts_report.exists()
    importlib.reload(workstation_check)
    assert scripts_report.exists() == existed_before

    # Running main(--out) writes valid JSON and never echoes parent directory path
    secret_out = tmp_path / "SECRET_CLINIC_WORKSTATION" / "ws_report.json"
    monkeypatch.setattr(workstation_check, "nvidia", lambda: {"present": False})
    monkeypatch.setattr(workstation_check, "torch_info", lambda: {"torch": None})
    monkeypatch.setattr(workstation_check, "slicer_info", lambda: {"slicer_version": None})
    rc = workstation_check.main(["--out", str(secret_out)])
    assert rc == 0
    assert secret_out.is_file()
    out = capsys.readouterr().out
    assert "SECRET_CLINIC_WORKSTATION" not in out
    assert "ws_report.json" in out


def test_p1_05_ivn_setup_clinic_redacts_full_paths(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    secret_dir = tmp_path / "SECRET_CLINIC_PATH_99"
    rc = ivn_setup_clinic.main(["--write-templates", str(secret_dir)])
    assert rc == 0
    captured = capsys.readouterr()
    assert "SECRET_CLINIC_PATH_99" not in captured.out + captured.err
    assert ".json" in captured.out


# ---------------------------------------------------------------------------
# P1-04 & P3-02: Windows Slicer.exe discovery & Launch_ImplantVN.bat hardening
# ---------------------------------------------------------------------------
def test_p1_04_launcher_find_slicer_discovers_programfiles_slicer_org_programw6432_and_preview(
    tmp_path: Path,
) -> None:
    # 1. All-users ProgramFiles\slicer.org\Slicer 5.8.1\Slicer.exe
    pf = tmp_path / "Program Files"
    pf_org_exe = _touch_exe(pf / "slicer.org" / "Slicer 5.8.1" / "Slicer.exe")
    assert launcher.find_slicer({"ProgramFiles": str(pf)}, platform="win32") == pf_org_exe

    # 2. Preview/dated build LOCALAPPDATA\slicer.org\Slicer 5.8.1-2025-05-01\Slicer.exe
    la = tmp_path / "LocalAppData"
    prev_exe = _touch_exe(la / "slicer.org" / "Slicer 5.8.1-2025-05-01" / "Slicer.exe")
    assert launcher.find_slicer({"LOCALAPPDATA": str(la)}, platform="win32") == prev_exe

    # 3. Stable 5.8.1 outranks dated 5.8.1-2025-05-01
    assert launcher.find_slicer({"ProgramFiles": str(pf), "LOCALAPPDATA": str(la)}, platform="win32") == pf_org_exe

    # 4. ProgramW6432 fallback when 32-bit ProgramFiles has no Slicer
    pw64 = tmp_path / "ProgramW6432"
    pw64_exe = _touch_exe(pw64 / "slicer.org" / "Slicer 5.9.0" / "Slicer.exe")
    assert launcher.find_slicer(
        {"ProgramFiles": str(tmp_path / "Program Files (x86)"), "ProgramW6432": str(pw64)},
        platform="win32",
    ) == pw64_exe

    # 5. Non-numeric Slicer 5.preview & Slicer 4.11 remain rejected
    bad_pf = tmp_path / "BadPF"
    _touch_exe(bad_pf / "Slicer 4.11" / "Slicer.exe")
    _touch_exe(bad_pf / "Slicer 5.preview" / "Slicer.exe")
    assert launcher.find_slicer({"ProgramFiles": str(bad_pf)}, platform="win32") is None


def test_p1_04_p3_02_launch_implantvn_bat_no_headless_pause_and_full_discovery() -> None:
    raw = (ROOT / "scripts" / "Launch_ImplantVN.bat").read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    assert b"\r\n" in raw and b"\n" not in raw.replace(b"\r\n", b"")
    text = raw.decode("ascii")

    # Every `pause` line MUST be guarded by `if not defined ARG_SMOKE pause`
    pause_lines = [line.strip() for line in text.splitlines() if re.search(r"\bpause\b", line, re.IGNORECASE)]
    assert len(pause_lines) >= 2
    assert all(line == "if not defined ARG_SMOKE pause" for line in pause_lines), pause_lines

    # Expanded Windows Slicer discovery paths
    assert r'"%ProgramFiles%\slicer.org\Slicer 5.*"' in text
    assert r'"%ProgramW6432%\slicer.org\Slicer 5.*"' in text
    assert r'"%ProgramW6432%\Slicer 5.*"' in text

    # --bundle-dir=<dir> support validated via safe token & path guards
    assert '--bundle-dir=' in text
    assert ':arg_bundle_dir_eq' in text


# ---------------------------------------------------------------------------
# P1-06: clinic_preflight.py enforces minimum free disk threshold
# ---------------------------------------------------------------------------
def test_p1_06_clinic_preflight_rejects_low_free_disk_space(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(preflight.launcher, "find_slicer", lambda: tmp_path / "Slicer")
    monkeypatch.setattr(
        preflight.launcher, "build_environment", lambda _r, bundle_dir=None: {launcher.BUNDLE_ENV: str(tmp_path)}
    )
    monkeypatch.setattr(
        preflight,
        "_query_slicer",
        lambda _exe, _env: {
            "slicer_version": "5.8.1",
            "runtime_ok": True,
            "utf8_ok": True,
            "bundles": {"real_lower": "ready", "real_upper": "ready"},
        },
    )
    monkeypatch.setattr(preflight, "_nvidia_visible", lambda: False)

    # 0.1 GiB free -> MUST FAIL
    monkeypatch.setattr(
        preflight.shutil,
        "disk_usage",
        lambda _p: SimpleNamespace(total=100 * 2**30, used=99.9 * 2**30, free=int(0.1 * 2**30)),
    )
    low = preflight.preflight()
    assert low["disk_free_gib"] == 0.1
    assert low["disk_ok"] is False
    assert low["ok"] is False
    assert low["offline_ready"] is False

    # 20.0 GiB free -> PASS
    monkeypatch.setattr(
        preflight.shutil,
        "disk_usage",
        lambda _p: SimpleNamespace(total=100 * 2**30, used=80 * 2**30, free=20 * 2**30),
    )
    ok_rep = preflight.preflight()
    assert ok_rep["disk_ok"] is True
    assert ok_rep["ok"] is True
    assert ok_rep["offline_ready"] is True


# ---------------------------------------------------------------------------
# P2-01: allow_nan=False on every json.dump(s) across all 8 audited scripts
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "rel_path",
    [
        "scripts/run_release_gate.py",
        "scripts/windows_smoke_bundle.py",
        "scripts/clinic_preflight.py",
        "scripts/workstation_check.py",
        "scripts/collect_logs.py",
        "scripts/check_l6_data_readiness.py",
        "scripts/check_portability.py",
        "scripts/check_windows_readiness.py",
    ],
)
def test_p2_01_all_scripts_enforce_allow_nan_false_on_json_dumps(rel_path: str) -> None:
    tree = ast.parse((ROOT / rel_path).read_text(encoding="utf-8"))
    calls = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr in ("dump", "dumps")
    ]
    assert calls, f"Expected json.dump(s) in {rel_path}"
    for call in calls:
        an_kw = [kw for kw in call.keywords if kw.arg == "allow_nan"]
        assert an_kw and isinstance(an_kw[0].value, ast.Constant) and an_kw[0].value.value is False, (
            f"{rel_path}:{call.lineno} missing allow_nan=False"
        )


# ---------------------------------------------------------------------------
# AUDIT_V2165.md Blocking & P2 Regression Suite (P0-1, P0-2, P1-1, P1-2, P2-1..P2-4)
# ---------------------------------------------------------------------------
def test_audit_p0_1_collect_logs_lexical_symlink_chain_outside_repo_and_dotdot_traversal(
    tmp_path: Path,
) -> None:
    base = tmp_path / "base"
    repo = base / "repo"
    (repo / "logs").mkdir(parents=True)
    (repo / "logs" / "clean.log").write_text("ok\n", encoding="utf-8")

    outside_dir = tmp_path / "outside_dir"
    (outside_dir / "sub").mkdir(parents=True)
    (outside_dir / "sub" / "note.txt").write_text("EXFIL_NESTED_SUB_NOTE", encoding="utf-8")
    (outside_dir / "ws.json").write_text('{"os": "EXFIL_WS"}', encoding="utf-8")
    (outside_dir / "pytest.log").write_text("EXFIL_PYTEST", encoding="utf-8")
    (outside_dir / "tb.txt").write_text("EXFIL_TB", encoding="utf-8")

    # 1. Nested symlink dir inside repo/logs -> outside_dir
    _symlink_or_skip(repo / "logs" / "sym_dir", outside_dir)
    out1 = tmp_path / "out1"
    res_nested_file = collect_logs.build_bundle(
        repo_root=repo,
        out_dir=out1,
        extra=[repo / "logs" / "sym_dir" / "sub" / "note.txt"],
    )
    res_nested_dir = collect_logs.build_bundle(
        repo_root=repo,
        out_dir=tmp_path / "out1b",
        extra=[repo / "logs" / "sym_dir" / "sub"],
    )
    for res in (res_nested_file, res_nested_dir):
        assert "extra/note.txt" not in res["included_files"]
        with zipfile.ZipFile(res["zip_path"], "r") as zf:
            for member in zf.namelist():
                assert "EXFIL_NESTED_SUB_NOTE" not in zf.read(member).decode("utf-8")

    # 2. External symlink directory outside repo (--workstation-report, --pytest-log, --traceback)
    sym_outside = tmp_path / "sym_outside"
    _symlink_or_skip(sym_outside, outside_dir)
    assert collect_logs._has_symlink_in_chain(sym_outside / "ws.json", stop_at=repo) is True

    res_ext = collect_logs.build_bundle(
        repo_root=repo,
        out_dir=tmp_path / "out2",
        workstation_report=sym_outside / "ws.json",
        pytest_log=sym_outside / "pytest.log",
        traceback_path=sym_outside / "tb.txt",
    )
    assert "workstation_report.json" not in res_ext["included_files"]
    assert "pytest_output.txt" not in res_ext["included_files"]
    assert "traceback.txt" not in res_ext["included_files"]
    reasons_ext = dict(res_ext["skipped"])
    assert reasons_ext.get("ws.json") == "symlink_rejected"
    assert reasons_ext.get("pytest.log") == "symlink_rejected"
    assert reasons_ext.get("tb.txt") == "symlink_rejected"

    # 3. Symlinked alias_base -> base + internal repo symlink repo/sym_inner -> repo/real_inner
    (repo / "real_inner").mkdir(parents=True)
    (repo / "real_inner" / "ws.json").write_text('{"os": "EXFIL_INNER"}', encoding="utf-8")
    _symlink_or_skip(repo / "sym_inner", repo / "real_inner")
    alias_base = tmp_path / "alias_base"
    _symlink_or_skip(alias_base, base)

    res_alias = collect_logs.build_bundle(
        repo_root=repo,
        out_dir=tmp_path / "out3",
        workstation_report=alias_base / "repo" / "sym_inner" / "ws.json",
    )
    assert "workstation_report.json" not in res_alias["included_files"]
    assert ("ws.json", "symlink_rejected") in res_alias["skipped"]

    # 4. Dot-dot traversal escaping repo/logs -> outside_dir
    trav = repo / "logs" / ".." / ".." / ".." / "outside_dir" / "sub" / "note.txt"
    res_trav = collect_logs.build_bundle(
        repo_root=repo,
        out_dir=tmp_path / "out4",
        extra=[trav],
    )
    assert "extra/note.txt" not in res_trav["included_files"]
    assert ("note.txt", "outside_allowed_root") in res_trav["skipped"]


def test_audit_p0_2_collect_logs_scrubs_json_quoted_vietnamese_phones_ids_dicom_and_paths() -> None:
    # 1. JSON & quoted key-value PHI + sanitize_json_value dict keys
    raw_json_txt = '{"PatientName": "NGUYEN VAN A", "PatientID": "BN-9991", "dob": "1985-04-12"}'
    scrubbed_json_txt = collect_logs.sanitize_text(raw_json_txt)
    for leak in ("NGUYEN VAN A", "BN-9991", "1985-04-12"):
        assert leak not in scrubbed_json_txt
    assert json.loads(scrubbed_json_txt)["PatientName"] == "<REDACTED_PHI>"

    assert "NGUYEN VAN A" not in collect_logs.sanitize_text('PatientName: "NGUYEN VAN A"')
    assert "TRAN THI B" not in collect_logs.sanitize_text("patient_name='TRAN THI B'")

    san_obj = collect_logs.sanitize_json_value(
        {"patient_name": "NGUYEN VAN A", "dob": "1985-04-12", "nested": {"PatientID": "BN-9991"}}
    )
    assert san_obj == {
        "patient_name": "<REDACTED_PHI>",
        "dob": "<REDACTED_PHI>",
        "nested": {"PatientID": "<REDACTED_PHI>"},
    }

    # 2. Vietnamese diacritics (both NFC and NFD), international +84 phones, prefixed CCCD, DICOM 0010 tags
    vn_nfc = "Bệnh nhân: Nguyễn Văn A\nHọ và tên: Trần Thị B\nNgày sinh: 15/08/1988\nSĐT: +84 90 123 4567"
    vn_nfd = unicodedata.normalize("NFD", vn_nfc)
    for sample in (vn_nfc, vn_nfd):
        out_vn = collect_logs.sanitize_text(sample)
        for leak in ("Nguyễn", "Nguyen", "Văn A", "Trần", "Thị B", "15/08/1988", "123 4567"):
            assert leak not in unicodedata.normalize("NFC", out_vn), (leak, out_vn)

    out_phones = collect_logs.sanitize_text("Contact: +84 90 123 4567 or +84-901-234-567")
    assert "123 4567" not in out_phones and "234-567" not in out_phones and "901" not in out_phones

    out_ids = collect_logs.sanitize_text("CCCD_012345678901 and ID-012345678901")
    assert "012345678901" not in out_ids
    # Ensure DICOM UIDs do not suffer false-positive corruption
    assert collect_logs._safe_skipped_display("1.2.840.10008.1.2") == "1.2.840.10008.1.2"

    out_dicom = collect_logs.sanitize_text("(0010,0010) Patient's Name PN: NGUYEN^VAN^A")
    assert "NGUYEN^VAN^A" not in out_dicom and "NGUYEN" not in out_dicom

    # 3. UNC, Windows home subdirs (with & without spaces), /private/var, space-containing /Volumes, /srv
    out_unc = collect_logs.sanitize_text(r"Path: \\ClinicServer\Patients\NGUYEN_VAN_A\cbct.dcm")
    assert "ClinicServer" not in out_unc and "NGUYEN_VAN_A" not in out_unc

    out_home1 = collect_logs.sanitize_text(r"C:\Users\clinic\Desktop\NGUYEN_VAN_A\scan.txt")
    assert "<USER_HOME>" in out_home1 and "clinic" not in out_home1 and "NGUYEN_VAN_A" not in out_home1

    out_home2 = collect_logs.sanitize_text(r"C:\Users\Dr Nguyen\Desktop\NGUYEN_VAN_A\scan.txt")
    assert "<USER_HOME>" in out_home2 and "Nguyen" not in out_home2 and "NGUYEN_VAN_A" not in out_home2

    out_pvar = collect_logs.sanitize_text("/private/var/folders/ab/cd/T/PATIENT_NGUYEN_VAN_A/scan.log")
    assert "PATIENT_NGUYEN_VAN_A" not in out_pvar

    out_vol = collect_logs.sanitize_text("/Volumes/Clinic Drive/NGUYEN VAN A/cbct.dcm")
    assert "Clinic Drive" not in out_vol and "NGUYEN VAN A" not in out_vol

    out_srv = collect_logs.sanitize_text("/srv/patients/NGUYEN_VAN_A/scan.log")
    assert "NGUYEN_VAN_A" not in out_srv


def test_audit_p0_2_collect_logs_git_quoted_rename_and_phi_filenames_redacted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = tmp_path / "repo"
    (repo / "logs").mkdir(parents=True)
    (repo / "logs" / "PATIENT_NGUYEN_VAN_A.log").write_text(
        "Log for Bệnh nhân: Nguyễn Văn A\n", encoding="utf-8"
    )
    (repo / "logs" / "Bệnh nhân Trần Thị B.log").write_text("ok\n", encoding="utf-8")

    # Simulate git commands including quoted rename with .dcm, staged PHI filename, and C-octal UTF-8 PHI
    octal_phi = '"B\\341\\273\\207nh nh\\303\\242n Nguy\\341\\273\\205n.txt"'
    fake_status = "\n".join(
        [
            'R  "patient scan.dcm" -> "notes.txt"',
            'R  "safe.txt" -> "cases/IVN-001/notes.txt"',
            "A  PATIENT_NGUYEN_VAN_A_notes.txt",
            f"A  {octal_phi}",
            "M  README.md",
            "?? PATIENT_UNTRACKED_SECRET.dcm",
        ]
    )

    def fake_run_cmd(cmd, cwd, timeout=30):
        if cmd[:2] == ["git", "rev-parse"]:
            if "--short" in cmd:
                return subprocess.CompletedProcess(cmd, 0, "abc1234\n", "")
            if "--abbrev-ref" in cmd:
                return subprocess.CompletedProcess(cmd, 0, "team/V2-165\n", "")
            return subprocess.CompletedProcess(cmd, 0, "abc1234567890abcdef\n", "")
        if cmd[:2] == ["git", "status"]:
            return subprocess.CompletedProcess(cmd, 0, fake_status + "\n", "")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(collect_logs, "_run_command", fake_run_cmd)
    out_dir = tmp_path / "out"
    rc = collect_logs.main(["--repo-root", str(repo), "--out", str(out_dir)])
    assert rc == 0
    stdout = capsys.readouterr().out

    for leak in ("PATIENT_NGUYEN_VAN_A", "patient scan.dcm", "Trần Thị B", "Nguyễn"):
        assert leak not in stdout, (leak, stdout)

    zips = list(out_dir.glob("*-abc1234.zip"))
    assert len(zips) == 1
    with zipfile.ZipFile(zips[0], "r") as zf:
        names = zf.namelist()
        for member in names:
            for leak in ("PATIENT_NGUYEN_VAN_A", "Trần Thị B", "Bệnh nhân"):
                assert leak not in member, member

        manifest_txt = zf.read("manifest.json").decode("utf-8")
        git_txt = zf.read("git_commit.txt").decode("utf-8")
        for leak in (
            "PATIENT_NGUYEN_VAN_A",
            "patient scan.dcm",
            "cases/IVN-001",
            "Trần Thị B",
            "Nguyễn",
            "PATIENT_UNTRACKED_SECRET",
        ):
            assert leak not in manifest_txt, (leak, manifest_txt)
            assert leak not in git_txt, (leak, git_txt)
        assert "M  README.md" in git_txt
        assert "redacted_" in git_txt
        assert any(m.startswith("extra/logs/redacted_") and m.endswith(".log") for m in names)


def test_audit_p1_1_and_p2_3_l6_auto_discovered_symlinks_dot_ads_and_utf8_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    outside_json = outside / "secret.json"
    outside_json.write_text('{"points": [[0, 0, 0], [1, 0, 0], [0, 1, 0]]}', encoding="utf-8")

    # P1-1 (1): Group B auto-discovered sinus_case.json symlink rejected
    sinus_dir = tmp_path / "sinus_dir"
    sinus_dir.mkdir()
    _symlink_or_skip(sinus_dir / "sinus_case.json", outside_json)
    res_b = l6.evaluate_group_b_sinus(sinus_dir)
    assert res_b["status"] == "INVALID_DATA"
    assert res_b["reason_code"] == "SINUS_EVAL_ERROR:ValueError"

    # P1-1 (2): Group C auto-discovered meta.json symlink rejected
    bite_dir = tmp_path / "bite_dir"
    bite_dir.mkdir()
    _symlink_or_skip(bite_dir / "meta.json", outside_json)
    res_c = l6.evaluate_group_c_bite_scanbody(bite_dir)
    assert res_c["status"] == "INVALID_DATA"
    assert res_c["reason_code"] == "BITE_SCANBODY_EVAL_ERROR:ValueError"

    # P1-1 (3): Group D auto-discovered margin_points.json / <stem>_margin.json symlink rejected
    prep_dir = tmp_path / "prep_dir"
    prep_dir.mkdir()
    tooth_stl = prep_dir / "tooth.stl"
    tooth_stl.write_text("solid t\nendsolid t\n", encoding="utf-8")
    _symlink_or_skip(prep_dir / "margin_points.json", outside_json)
    with pytest.raises(ValueError, match="UNSAFE_SYMLINK"):
        l6._resolve_margin_points_path(tooth_stl, None)
    res_d = l6.evaluate_group_d_prep_tooth(tooth_stl, None)
    assert res_d["status"] == "INVALID_DATA"
    assert res_d["reason_code"] == "PREP_TOOTH_EVAL_ERROR:ValueError"

    # P2-3 (a) & (b): "." / "./." and NTFS ADS colons ("vol.npz:ads") rejected by _safe_child_path
    for bad_child in (".", "./.", ".\\.", "vol.npz:ads", "vol.npz:$DATA"):
        with pytest.raises(ValueError, match="UNSAFE_PATH"):
            l6._safe_child_path(sinus_dir, bad_child, label="volume_file")

    # P2-3 (c): utf8_mode in run_l6_data_readiness uses sys.flags.utf8_mode strictly (unspoofable by PYTHONUTF8=1)
    monkeypatch.setattr(l6, "inspect_real_cases", lambda _d=None: {"available": False, "layout": "none", "cases": {"real_lower": {"present": False}, "real_upper": {"present": False}}})
    monkeypatch.setenv("PYTHONUTF8", "1")
    monkeypatch.setattr(l6.sys, "flags", _flags_with_utf8(0))
    rep0 = l6.run_l6_data_readiness()
    assert rep0["utf8_mode"] is False

    monkeypatch.setattr(l6.sys, "flags", _flags_with_utf8(1))
    rep1 = l6.run_l6_data_readiness()
    assert rep1["utf8_mode"] is True


def test_audit_p1_2_ivn_setup_clinic_redacts_spaces_unc_and_volumes_paths(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cases = [
        FileNotFoundError(2, "No such file or directory", "/Users/dr nguyen/Clinic Data/NGUYEN_VAN_A/cat.json"),
        FileNotFoundError(2, "No such file or directory", r"C:\Clinic Data\NGUYEN_VAN_A\cat.json"),
        FileNotFoundError(2, "No such file or directory", r"\\ClinicServer\Patients\NGUYEN_VAN_A\cat.json"),
        FileNotFoundError(2, "No such file or directory", "/Volumes/ClinicUSB/NGUYEN_VAN_A/cat.json"),
        FileNotFoundError(2, "No such file or directory", "/Users/Dr O'Connor/Clinic Data/NGUYEN_VAN_A/cat.json"),
        ValueError(r"Invalid file C:\Clinic Data\NGUYEN_VAN_A\cat.json: schema mismatch"),
        ValueError("Invalid file /mnt/clinic share/NGUYEN_VAN_A/cat.json: schema mismatch"),
    ]
    forbidden_tokens = (
        "NGUYEN_VAN_A",
        "dr nguyen",
        "Clinic Data",
        "ClinicServer",
        "Patients",
        "ClinicUSB",
        "O'Connor",
        "clinic share",
    )
    for exc in cases:
        sanitized = ivn_setup_clinic._sanitize_error_text(exc)
        assert "<redacted_path>" in sanitized
        for tok in forbidden_tokens:
            assert tok not in sanitized, (tok, sanitized)

    missing_with_spaces = tmp_path / "Clinic Data" / "NGUYEN_VAN_A" / "cat.json"
    rc = ivn_setup_clinic.main(["--validate-catalog", str(missing_with_spaces)])
    assert rc == 1
    err = capsys.readouterr().err
    assert "Clinic Data" not in err and "NGUYEN_VAN_A" not in err
    assert "<redacted_path>" in err


def test_audit_p2_1_workstation_check_empty_localappdata_fallback_and_collect_logs_discovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home = tmp_path / "FakeHome"
    fake_home.mkdir()
    monkeypatch.setattr(workstation_check.Path, "home", classmethod(lambda _cls: fake_home))
    monkeypatch.setattr(collect_logs.Path, "home", classmethod(lambda _cls: fake_home))

    # Empty / unset LOCALAPPDATA on Windows (via either os.name=="nt" or sys.platform=="win32")
    # must fall back to Path.home(), never relative CWD "."
    monkeypatch.setattr(workstation_check.os, "name", "nt")
    monkeypatch.setenv("LOCALAPPDATA", "")
    fallback_path = workstation_check.default_output_path()
    assert fallback_path.is_absolute()
    assert fallback_path == fake_home / "DIBIX_Studio_logs" / "workstation_report.json"

    # Populated absolute LOCALAPPDATA on Windows is used by workstation_check AND auto-discovered by collect_logs
    fake_local = tmp_path / "LocalAppData"
    monkeypatch.setenv("LOCALAPPDATA", str(fake_local))
    monkeypatch.setattr(collect_logs.os, "name", "nt")
    win_default = workstation_check.default_output_path()
    assert win_default == fake_local / "DIBIX Studio" / "logs" / "workstation_report.json"

    repo = tmp_path / "repo"
    repo.mkdir()
    assert win_default in collect_logs._default_workstation_report_candidates(repo)

    win_default.parent.mkdir(parents=True, exist_ok=True)
    win_default.write_text('{"os": "Windows-11", "ram_gb": 32.0}\n', encoding="utf-8")
    res = collect_logs.build_bundle(repo_root=repo, out_dir=tmp_path / "out")
    assert "workstation_report.json" in res["included_files"]


def test_audit_p2_2_non_finite_floats_and_negative_min_free_gib_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # 1. collect_logs handles workstation_report.json containing NaN / Infinity without crashing allow_nan=False
    repo = tmp_path / "repo"
    repo.mkdir()
    ws_nan = tmp_path / "ws_nan.json"
    ws_nan.write_text('{"os": "Win11", "ram_gb": NaN, "disk_free_gb": Infinity}', encoding="utf-8")
    res = collect_logs.build_bundle(repo_root=repo, out_dir=tmp_path / "out", workstation_report=ws_nan)
    assert "workstation_report.json" in res["included_files"]
    with zipfile.ZipFile(res["zip_path"], "r") as zf:
        parsed_ws = json.loads(zf.read("workstation_report.json").decode("utf-8"))
    assert parsed_ws["ram_gb"] is None and parsed_ws["disk_free_gb"] is None

    # 2. windows_smoke_bundle._sanitize_preflight_payload rejects NaN/Inf disk_free_gib
    for bad_num in (float("nan"), float("inf"), float("-inf")):
        safe_pf = smoke_bundle._sanitize_preflight_payload({"disk_free_gib": bad_num})
        assert safe_pf["disk_free_gib"] is None
        assert json.dumps(safe_pf, allow_nan=False)

    # 3. clinic_preflight CLI & Python API reject NaN/Inf/zero/negative min_free_gib and 4.96 GiB rounding bypass
    for bad_cli in ("nan", "inf", "-inf", "-5", "0"):
        with pytest.raises(SystemExit) as exc_info:
            preflight.main(["--json", "--min-free-gib", bad_cli])
        assert exc_info.value.code == 2
        capsys.readouterr()

    for bad_arg in (-5.0, 0.0, float("nan"), float("inf"), float("-inf"), True):
        with pytest.raises(ValueError, match="positive finite"):
            preflight.preflight(min_free_gib=bad_arg)

    monkeypatch.setattr(preflight.launcher, "find_slicer", lambda: tmp_path / "Slicer")
    monkeypatch.setattr(
        preflight.launcher, "build_environment", lambda _r, bundle_dir=None: {launcher.BUNDLE_ENV: str(tmp_path)}
    )
    monkeypatch.setattr(
        preflight,
        "_query_slicer",
        lambda _exe, _env: {
            "slicer_version": "5.8.1",
            "runtime_ok": True,
            "utf8_ok": True,
            "bundles": {"real_lower": "ready", "real_upper": "ready"},
        },
    )
    monkeypatch.setattr(preflight, "_nvidia_visible", lambda: False)
    monkeypatch.setattr(
        preflight.shutil,
        "disk_usage",
        lambda _p: SimpleNamespace(total=100 * 2**30, used=95.04 * 2**30, free=int(4.96 * 2**30)),
    )
    borderline = preflight.preflight()
    assert borderline["disk_ok"] is False and borderline["ok"] is False


def test_audit_p2_4_launch_implantvn_bat_version_parser_parity_and_binary_invariants() -> None:
    raw = (ROOT / "scripts" / "Launch_ImplantVN.bat").read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    stripped = raw.replace(b"\r\n", b"")
    assert b"\r\n" in raw and b"\n" not in stripped and b"\r" not in stripped
    text = raw.decode("ascii")

    # Structural batch guards matching launcher.py
    assert 'if not "%VER_PART:..=%"=="%VER_PART%" exit /b' in text
    assert 'for /f "delims=0123456789." %%I in ("%VER_PART%") do exit /b' in text
    assert 'if "%SUFFIX%" LEQ "%BEST_SUFFIX%" exit /b' in text
    assert 'if not exist "%IMPLANTVN_SLICER_EXE%\\*"' in text
    assert ":trim_trailing_backslash" in text

    # Behavioral parity check mirroring Launch_ImplantVN.bat :candidate rules vs launcher.find_slicer
    def bat_candidate_key(folder_name: str):
        if not folder_name[:9].lower() == "slicer 5.":
            return None
        rest = folder_name[9:]
        if not rest or rest[0] == "-" or rest[-1] == "-":
            return None
        if "-" in rest:
            ver_part, suffix = rest.split("-", 1)
            if not suffix or ";" in suffix:
                return None
            if not re.fullmatch(r"[0-9A-Za-z]", suffix[0]):
                return None
            if not re.fullmatch(r"[0-9A-Za-z._-]+", suffix):
                return None
            is_stable = 0
        else:
            ver_part, suffix, is_stable = rest, "", 1
        if not ver_part or ver_part[0] == "." or ver_part[-1] == "." or ".." in ver_part:
            return None
        if not re.fullmatch(r"[0-9.]+", ver_part):
            return None
        toks = ver_part.split(".")
        if len(toks) > 3:
            return None
        nums = [int(t) for t in toks] + [0] * (3 - len(toks))
        return (nums[0], nums[1], nums[2], is_stable, suffix)

    for invalid_name in (
        "Slicer 5.8.1.bad",
        "Slicer 5..8",
        "Slicer 5.8..1",
        "Slicer 5.8.",
        "Slicer 5.8.1-",
        "Slicer 5.8.1--2025",
        "Slicer 5.8.1-_bad",
        "Slicer 5.preview",
    ):
        assert bat_candidate_key(invalid_name) is None, invalid_name

    # Newer dated preview beats older dated preview regardless of enumeration order; stable beats both
    k_old = bat_candidate_key("Slicer 5.8.1-2025-05-01")
    k_new = bat_candidate_key("Slicer 5.8.1-2025-06-15")
    k_stable = bat_candidate_key("Slicer 5.8.1")
    assert k_old is not None and k_new is not None and k_stable is not None
    assert k_old < k_new < k_stable


# ---------------------------------------------------------------------------
# AUDIT_V2165R.md Round-3 Closure Suite (P0-1, P0-2, P1-1, P1-2, P2-1..P2-3)
# ---------------------------------------------------------------------------
def test_audit_r3_p0_1_single_line_path_plus_phi_apostrophe_and_file_uri() -> None:
    cases = [
        (
            r"2026-12-16 19:00:00 INFO C:\Users\clinic\ImplantVN\loader.py Loaded PatientName: NGUYEN VAN A",
            ("clinic", "NGUYEN", "VAN A"),
            ("<USER_HOME>", "<REDACTED_PHI>"),
        ),
        (
            "[VTK] Loaded /Users/clinic/cases/cbct.nii.gz for PatientName: NGUYEN VAN A",
            ("clinic", "cbct.nii.gz", "NGUYEN", "VAN A"),
            ("<USER_HOME>", "<REDACTED_PHI>"),
        ),
        (
            r"Error reading C:\Clinic\scan.dcm for Bệnh nhân: Nguyễn Văn A",
            ("Clinic", "scan.dcm", "Nguyễn", "Văn A"),
            ("<REDACTED_PATH>", "<REDACTED_PHI>"),
        ),
        (
            "Failed on /Volumes/USB/scan.dcm (Họ và tên: Trần Thị B)",
            ("USB", "scan.dcm", "Trần", "Thị B"),
            ("<REDACTED_PATH>", "<REDACTED_PHI>)"),
        ),
        (
            "Processing /private/var/tmp/case.json - dob: 1985-04-12",
            ("case.json", "1985-04-12"),
            ("<REDACTED_PATH>", "<REDACTED_PHI>"),
        ),
        (
            "In /Users/alice/x.py (0010,0010) Patient's Name: NGUYEN^VAN^A",
            ("alice", "NGUYEN", "VAN^A"),
            ("<USER_HOME>", "<REDACTED_PHI>"),
        ),
        (
            r"C:\Users\Dr O'Connor\Desktop\NGUYEN_VAN_A\scan.txt",
            ("Connor", "NGUYEN_VAN_A", "scan.txt"),
            ("<USER_HOME>",),
        ),
        (
            r"C:\Users\Doctors' Clinic\Desktop\NGUYEN_VAN_A\scan.txt",
            ("Doctors", "Clinic", "NGUYEN_VAN_A"),
            ("<USER_HOME>",),
        ),
        (
            r"C:\Users\Doctors' Clinic",
            ("Doctors", "Clinic"),
            ("<USER_HOME>",),
        ),
        (
            '{"path": "/Users/Dr O\'Connor/Clinic Data/NGUYEN_VAN_A/scan.log"}',
            ("Connor", "Clinic Data", "NGUYEN_VAN_A"),
            ("<USER_HOME>",),
        ),
        (
            '{"dir": "/Users/Doctors\' Clinic"}',
            ("Doctors", "Clinic"),
            ("<USER_HOME>",),
        ),
        (
            "file://ClinicServer/Patients/NGUYEN_VAN_A/cbct.dcm",
            ("ClinicServer", "Patients", "NGUYEN_VAN_A", "fil<"),
            ("<REDACTED_PATH>",),
        ),
        (
            "file://localhost/Users/alice/NGUYEN_VAN_A/scan.log",
            ("alice", "NGUYEN_VAN_A", "fil<"),
            ("<USER_HOME>",),
        ),
        (
            "file:///Users/alice/NGUYEN_VAN_A/cbct.dcm",
            ("alice", "NGUYEN_VAN_A", "fil<"),
            ("<USER_HOME>",),
        ),
        (
            "file:///C:/Users/Dr O'Connor/NGUYEN_VAN_A/cbct.dcm",
            ("Connor", "NGUYEN_VAN_A", "fil<"),
            ("<USER_HOME>",),
        ),
        (
            "Copied /Users/alice/a.txt to /Users/bob/b.txt",
            ("alice", "bob", "a.txt", "b.txt"),
            ("Copied <USER_HOME> to <USER_HOME>",),
        ),
        (
            "Loaded /Users/clinic/loader.py — speed 10 MB/s",
            ("clinic", "loader.py"),
            ("Loaded <USER_HOME> — speed 10 MB/s",),
        ),
    ]
    for raw, banned, required in cases:
        out = collect_logs.sanitize_text(raw)
        for tok in banned:
            assert tok not in out, (tok, out, raw)
        for req in required:
            assert req in out, (req, out, raw)


def test_audit_r3_p0_2_windows_utf8_bom_json_utf16_powershell_logs_and_nul_guard(
    tmp_path: Path,
) -> None:
    bom_json = '\ufeff{"patient_info": {"first": "NGUYEN", "last": "VAN A"}, "address": "123 Le Loi, Q1"}'
    formatted = collect_logs._format_json_or_text_bytes(bom_json).decode("utf-8")
    assert "\ufeff" not in formatted
    for leak in ("NGUYEN", "VAN A", "123 Le Loi"):
        assert leak not in formatted
    assert json.loads(formatted) == {
        "patient_info": {"first": "<REDACTED_PHI>", "last": "<REDACTED_PHI>"},
        "address": "<REDACTED_PHI>",
    }

    repo = tmp_path / "repo"
    (repo / "logs").mkdir(parents=True)
    log_text = "PatientName: NGUYEN VAN A\nPhone: 090-1234567\nAddress: 123 Le Loi, Q1\n"
    (repo / "logs" / "ps_utf16le.log").write_bytes(log_text.encode("utf-16"))
    (repo / "logs" / "ps_utf16be.log").write_bytes(b"\xfe\xff" + log_text.encode("utf-16-be"))
    (repo / "logs" / "nobom_utf16le.log").write_bytes(log_text.encode("utf-16-le"))
    (repo / "logs" / "utf32le.log").write_bytes(b"\xff\xfe\x00\x00" + log_text.encode("utf-32-le"))
    (repo / "logs" / "ps_bom.json").write_bytes(bom_json.encode("utf-8"))
    (repo / "logs" / "ps_utf16.json").write_bytes(bom_json.lstrip("\ufeff").encode("utf-16"))
    (repo / "logs" / "binary_nul.log").write_bytes(b"\x00\x01\x02PatientName: NGUYEN VAN A\x00\xff")

    ws_utf16 = tmp_path / "ws_utf16.json"
    ws_utf16.write_bytes(
        '{"os": "Windows-11", "patient_name": "NGUYEN VAN A", "home_address": "123 Le Loi"}'.encode("utf-16")
    )
    pytest_utf16 = tmp_path / "pytest_utf16.log"
    pytest_utf16.write_bytes("FAILED C:\\Users\\Dr O'Connor\\NGUYEN_VAN_A\\test.py\n".encode("utf-16"))

    res = collect_logs.build_bundle(
        repo_root=repo,
        out_dir=tmp_path / "out",
        workstation_report=ws_utf16,
        pytest_log=pytest_utf16,
    )
    assert ("binary_nul.log", "binary_or_nul_rejected") in res["skipped"]

    with zipfile.ZipFile(res["zip_path"], "r") as zf:
        names = set(zf.namelist())
        assert "extra/logs/binary_nul.log" not in names
        for expected in (
            "workstation_report.json",
            "pytest_output.txt",
            "extra/logs/ps_utf16le.log",
            "extra/logs/ps_utf16be.log",
            "extra/logs/nobom_utf16le.log",
            "extra/logs/utf32le.log",
            "extra/logs/ps_bom.json",
            "extra/logs/ps_utf16.json",
        ):
            assert expected in names, expected
            content = zf.read(expected).decode("utf-8")
            assert "\x00" not in content
            for leak in ("NGUYEN", "VAN A", "1234567", "123 Le Loi", "Connor"):
                assert leak not in content, (expected, leak, content)


def test_audit_r3_p1_1_dot_separated_and_suffix_phi_filenames_and_git_branch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert collect_logs._safe_skipped_display("/repo/logs/PATIENT.NGUYEN_VAN_A.dcm") == "<REDACTED_FILE>.dcm"
    assert collect_logs._safe_skipped_display("/repo/logs/PATIENT.NGUYEN_VAN_A") == "<REDACTED_FILE>"

    rel_no_ext = collect_logs._sanitize_rel_path_for_bundle("PATIENT.NGUYEN_VAN_A")
    assert rel_no_ext.startswith("redacted_") and "." not in rel_no_ext and "nguyen" not in rel_no_ext.lower()
    rel_with_ext = collect_logs._sanitize_rel_path_for_bundle("PATIENT.NGUYEN_VAN_A.log")
    assert rel_with_ext.startswith("redacted_") and rel_with_ext.endswith(".log")

    for phi_name in (
        "PATIENT.NGUYEN_VAN_A.dcm",
        "PATIENT.NGUYEN_VAN_A",
        "NGUYEN_VAN_A_patient.log",
        "BN_NGUYEN_VAN_A.log",
        "NGUYEN_VAN_A_bn.log",
        "patientNGUYEN.log",
        "NGUYENPATIENT.log",
        "nguyenPatient.log",
    ):
        assert collect_logs._is_phi_filename(phi_name) is True, phi_name

    assert collect_logs.is_forbidden_path(Path("scan.dcm .txt"))[0] is True
    assert collect_logs.is_forbidden_path(Path("scan.dcm."))[0] is True

    repo = tmp_path / "repo"
    (repo / "logs").mkdir(parents=True)
    (repo / "logs" / "NGUYEN_VAN_A_patient.log").write_text("ok\n", encoding="utf-8")
    (repo / "logs" / "BN_TRAN_THI_B.log").write_text("ok\n", encoding="utf-8")
    (repo / "logs" / "patientPHAM_C.log").write_text("ok\n", encoding="utf-8")
    (repo / "logs" / "PATIENT.NGUYEN_VAN_A.dcm").write_bytes(b"FAKE_DCM")

    fake_status = "\n".join(
        [
            "A  PATIENT.NGUYEN_VAN_A",
            "A  NGUYEN_VAN_A_patient.txt",
            "A  BN_TRAN_THI_B.log",
            "M  README.md",
        ]
    )

    def fake_run_cmd(cmd, cwd, timeout=30):
        if cmd[:2] == ["git", "rev-parse"]:
            if "--short" in cmd:
                return subprocess.CompletedProcess(cmd, 0, "def5678\n", "")
            if "--abbrev-ref" in cmd:
                return subprocess.CompletedProcess(cmd, 0, "patient/NGUYEN_VAN_A\n", "")
            return subprocess.CompletedProcess(cmd, 0, "def5678901234567890\n", "")
        if cmd[:2] == ["git", "status"]:
            return subprocess.CompletedProcess(cmd, 0, fake_status + "\n", "")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(collect_logs, "_run_command", fake_run_cmd)
    out_dir = tmp_path / "out"
    assert collect_logs.main(["--repo-root", str(repo), "--out", str(out_dir)]) == 0
    stdout = capsys.readouterr().out
    assert "<REDACTED_FILE>.dcm" in stdout
    for leak in ("NGUYEN_VAN_A", "nguyen_van_a", "TRAN_THI_B", "PHAM_C"):
        assert leak not in stdout, (leak, stdout)

    zips = list(out_dir.glob("*-def5678.zip"))
    assert len(zips) == 1
    with zipfile.ZipFile(zips[0], "r") as zf:
        combined = "\n".join(
            [
                *zf.namelist(),
                zf.read("manifest.json").decode("utf-8"),
                zf.read("git_commit.txt").decode("utf-8"),
            ]
        )
        for leak in ("NGUYEN_VAN_A", "nguyen_van_a", "TRAN_THI_B", "PHAM_C"):
            assert leak not in combined, (leak, combined)
        assert "M  README.md" in zf.read("git_commit.txt").decode("utf-8")


def test_audit_r3_p1_2_clinical_text_escaped_quotes_comma_names_vn_phones_xml_and_json_keys() -> None:
    samples = [
        ('{"PatientName": "NGUYEN \\"DOC\\" VAN A"}', ("NGUYEN", "DOC", "VAN A")),
        ('Truncated: {"PatientName": "NGUYEN \\"DOC\\" VAN A"', ("NGUYEN", "DOC", "VAN A")),
        (r'Escaped: {\"PatientName\": \"NGUYEN \\\"DOC\\\" VAN A\"}', ("NGUYEN", "DOC", "VAN A")),
        ("PatientName: NGUYEN, VAN A", ("NGUYEN", "VAN A")),
        ("PatientName: O'CONNOR", ("CONNOR",)),
        ("PatientName: NGUYEN, VAN A dob: 1985-04-12", ("NGUYEN", "VAN A", "1985-04-12")),
        (
            "PatientName: NGUYEN VAN A dob: 1985-04-12 Phone: 090-1234567",
            ("NGUYEN", "VAN A", "1985-04-12", "1234567"),
        ),
        (
            "Call 090-1234567 or 84-901-234-567 or +84 (0)90 123 4567 or 090 - 123 - 4567",
            ("1234567", "234-567", "123 4567", "4567"),
        ),
        ("Records: BN 999123 and HSBA 2026-9912", ("999123", "2026-9912")),
        ("Address: 123 Nguyen Hue, Q1, HCMC", ("123", "Nguyen Hue", "Q1", "HCMC")),
        ("OtherPatientNames: NGUYEN VAN A", ("NGUYEN", "VAN A")),
        ("(0010,0010) = NGUYEN^VAN^A", ("NGUYEN", "VAN^A")),
        ("<PatientName>NGUYEN VAN A</PatientName>", ("NGUYEN", "VAN A")),
        ("<Record><PatientName>NGUYEN VAN A</PatientName><Status>OK</Status></Record>", ("NGUYEN", "VAN A")),
        (
            '<NativeDicomModel><DicomAttribute tag="00100010" vr="PN"><Value>NGUYEN^VAN^A</Value></DicomAttribute></NativeDicomModel>',
            ("NGUYEN", "VAN^A"),
        ),
    ]
    for raw, banned in samples:
        scrubbed = collect_logs.sanitize_text(raw)
        for leak in banned:
            assert leak not in scrubbed, (leak, scrubbed, raw)

    sanitized_dict = collect_logs.sanitize_json_value(
        {
            "home_address": "123 Le Loi, Q1",
            "mobile_phone": "090-1234567",
            "adobe_version": "1.2.3",
            "ip_address": "127.0.0.1",
            "serialized_event": '{"patient_info": {"first": "NGUYEN", "last": "VAN A"}}',
        }
    )
    assert sanitized_dict["home_address"] == "<REDACTED_PHI>"
    assert sanitized_dict["mobile_phone"] == "<REDACTED_PHI>"
    assert sanitized_dict["adobe_version"] == "1.2.3"
    assert sanitized_dict["ip_address"] == "127.0.0.1"
    assert "NGUYEN" not in sanitized_dict["serialized_event"]
    assert "VAN A" not in sanitized_dict["serialized_event"]


def test_audit_r3_p2_1_p2_2_p2_3_setup_clinic_apostrophe_symlinked_out_dir_and_strict_margin_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # P2-1: ivn_setup_clinic unquoted/quoted apostrophe & file:// URI path redaction
    setup_errors = [
        ivn_setup_clinic.setup.SetupError(r"Đích là thư mục C:\Users\Dr O'Connor\Clinic Data\NGUYEN_VAN_A"),
        ivn_setup_clinic.setup.SetupError("Đích là thư mục /Users/Dr O'Connor/Clinic Data/NGUYEN_VAN_A"),
        ivn_setup_clinic.setup.SetupError(r"Đích là thư mục C:\Users\Doctors' Clinic\NGUYEN_VAN_A"),
        ValueError("Invalid 'C:\\Users\\Dr O'Connor\\Clinic Data\\NGUYEN_VAN_A\\cat.json': bad"),
        ValueError("Failed file:///Users/Dr O'Connor/NGUYEN_VAN_A/cat.json: schema"),
        ValueError("Failed file:///clinic_share/NGUYEN_VAN_A/cat.json: schema"),
        ValueError("Failed file://ClinicServer/Patients/NGUYEN_VAN_A/cat.json: schema"),
    ]
    for exc in setup_errors:
        red = ivn_setup_clinic._sanitize_error_text(exc)
        assert "<redacted_path>" in red
        assert "fil<redacted_path>" not in red
        for leak in ("Connor", "Doctors", "Clinic Data", "NGUYEN_VAN_A", "clinic_share", "ClinicServer"):
            assert leak not in red, (leak, red)

    dir_as_cat = tmp_path / "Dr O'Connor" / "NGUYEN_VAN_A"
    dir_as_cat.mkdir(parents=True)
    assert ivn_setup_clinic.main(["--validate-catalog", str(dir_as_cat)]) == 1
    err_setup = capsys.readouterr().err
    assert "Connor" not in err_setup and "NGUYEN_VAN_A" not in err_setup

    # P2-2: collect_logs rejects symlinked default out_dir (repo/logs -> outside_dir) fail-closed
    repo = tmp_path / "repo_sym_out"
    repo.mkdir()
    outside_secret_dir = tmp_path / "SECRET_OUTSIDE_CLINIC"
    outside_secret_dir.mkdir()
    _symlink_or_skip(repo / "logs", outside_secret_dir)

    with pytest.raises(ValueError, match="Unsafe output directory"):
        collect_logs.build_bundle(repo_root=repo, out_dir=repo / "logs")
    assert list(outside_secret_dir.iterdir()) == []

    assert collect_logs.main(["--repo-root", str(repo)]) == 1
    err_logs = capsys.readouterr().err
    assert "SECRET_OUTSIDE_CLINIC" not in err_logs
    assert list(outside_secret_dir.iterdir()) == []

    # P2-3: check_l6_data_readiness._load_margin_points_and_params enforces _read_strict_json
    for bad_payload, expected_err in (
        ('{"points": [[0,0,0],[1,0,0],[0,1,0]], "points": [[0,0,0],[1,0,0],[0,1,0]]}', "DUPLICATE_JSON_KEY"),
        ('{"points": [[NaN, 0, 0], [1, 0, 0], [0, 1, 0]]}', "NON_FINITE_NUMBER"),
        ('{"points": [[Infinity, 0, 0], [1, 0, 0], [0, 1, 0]]}', "NON_FINITE_NUMBER"),
        ("[[NaN, 0, 0], [1, 0, 0], [0, 1, 0]]", "NON_FINITE_NUMBER"),
        ("[[1e999, 0, 0], [1, 0, 0], [0, 1, 0]]", "NON_FINITE_NUMBER"),
    ):
        bad_margin = tmp_path / "bad_margin.json"
        bad_margin.write_text(bad_payload, encoding="utf-8")
        with pytest.raises(ValueError, match=expected_err):
            l6._load_margin_points_and_params(bad_margin)

    ok_list_margin = tmp_path / "ok_list_margin.json"
    ok_list_margin.write_text("[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]", encoding="utf-8")
    pts, overrides = l6._load_margin_points_and_params(ok_list_margin)
    assert pts.shape == (3, 3) and overrides == {}


# ---------------------------------------------------------------------------
# AUDIT_V2165R2.md Round-4 Closure Suite (P0-1, P0-2, P1-1, P1-2, P1-3, P2-3)
# ---------------------------------------------------------------------------
def test_audit_r4_p0_1_apfs_firmlink_single_quoted_escaped_apostrophe_and_special_paths() -> None:
    cases = [
        (
            "/System/Volumes/Data/Users/alice/My Clinic/NGUYEN_VAN_A/scan.dcm",
            ("alice", "My Clinic", "NGUYEN_VAN_A", "scan.dcm"),
            ("<USER_HOME>",),
        ),
        (
            'File "/System/Volumes/Data/Users/alice/My Clinic/NGUYEN_VAN_A/run.py", line 10',
            ("alice", "My Clinic", "NGUYEN_VAN_A", "run.py"),
            ('File "<USER_HOME>", line 10',),
        ),
        (
            "Error: '/System/Volumes/Data/Users/alice/My Clinic/NGUYEN_VAN_A/run.py'",
            ("alice", "My Clinic", "NGUYEN_VAN_A", "run.py"),
            ("Error: '<USER_HOME>'",),
        ),
        (
            "file:///System/Volumes/Data/Users/alice/NGUYEN_VAN_A/scan.dcm",
            ("alice", "NGUYEN_VAN_A", "scan.dcm"),
            ("<USER_HOME>",),
        ),
        (
            "file://localhost/System/Volumes/Data/Users/alice/NGUYEN_VAN_A/scan.dcm",
            ("alice", "NGUYEN_VAN_A", "scan.dcm"),
            ("<USER_HOME>",),
        ),
        (
            "/System/Volumes/Data/Volumes/ClinicUSB/NGUYEN_VAN_A/scan.dcm",
            ("ClinicUSB", "NGUYEN_VAN_A", "scan.dcm"),
            ("<REDACTED_PATH>",),
        ),
        (
            "/Applications/ImplantVN/NGUYEN_VAN_A/scan.log",
            ("ImplantVN", "NGUYEN_VAN_A", "scan.log"),
            ("<REDACTED_PATH>",),
        ),
        (
            "/Library/Application Support/ImplantVN/NGUYEN_VAN_A/scan.log",
            ("Application Support", "ImplantVN", "NGUYEN_VAN_A"),
            ("<REDACTED_PATH>",),
        ),
        (
            "FileNotFoundError: [Errno 2] No such file or directory: '/Users/Dr O\\'Connor/NGUYEN_VAN_A/scan.dcm'",
            ("Connor", "NGUYEN_VAN_A", "scan.dcm"),
            ("'<USER_HOME>'",),
        ),
        (
            "Err 'C:\\Users\\Doctors' Clinic\\NGUYEN_VAN_A\\scan.log'",
            ("Doctors", "Clinic", "NGUYEN_VAN_A", "scan.log"),
            ("Err '<USER_HOME>'",),
        ),
        (
            "Invalid 'C:\\Users\\Doctors' Clinic': bad",
            ("Doctors", "Clinic"),
            ("Invalid '<USER_HOME>': bad",),
        ),
        (
            "Err 'C:\\Users\\alice\\a.txt' and 'C:\\Users\\bob\\b.txt'",
            ("alice", "bob", "a.txt", "b.txt"),
            ("Err '<USER_HOME>' and '<USER_HOME>'",),
        ),
        (
            'Error "/Users/alice/Case: 2026/NGUYEN_VAN_A/scan.dcm" failed',
            ("alice", "2026", "NGUYEN_VAN_A"),
            ('Error "<USER_HOME>" failed',),
        ),
        (
            r"C:\Users\alice\Cases [2026]\NGUYEN_VAN_A\scan.dcm",
            ("alice", "2026", "NGUYEN_VAN_A", "scan.dcm"),
            ("<USER_HOME>",),
        ),
        (
            r"C:\Users\alice\Cases {A1B2-C3D4}\NGUYEN_VAN_A\scan.dcm",
            ("alice", "A1B2", "NGUYEN_VAN_A"),
            ("<USER_HOME>",),
        ),
        (
            r"C:\Users\alice\backup.old 2026\NGUYEN_VAN_A\scan.log",
            ("alice", "2026", "NGUYEN_VAN_A", "scan.log"),
            ("<USER_HOME>",),
        ),
        (
            "/Users/alice/Slicer 5.8.app 2026/NGUYEN_VAN_A/scan.log",
            ("alice", "2026", "NGUYEN_VAN_A"),
            ("<USER_HOME>",),
        ),
        (
            "/Users/alice/NGUYEN, VAN A",
            ("alice", "NGUYEN", "VAN A"),
            ("<USER_HOME>",),
        ),
        (
            r"C:\Users\alice\Case 1 - NGUYEN VAN A",
            ("alice", "NGUYEN", "VAN A"),
            ("<USER_HOME>",),
        ),
        (
            "/Users/alice/Case #42 NGUYEN VAN A",
            ("alice", "NGUYEN", "VAN A"),
            ("<USER_HOME>",),
        ),
        (
            r"open /Users/alice/My\ Clinic/NGUYEN_VAN_A/scan.dcm",
            ("alice", "Clinic", "NGUYEN_VAN_A"),
            ("open <USER_HOME>",),
        ),
        (
            "~/My Clinic/NGUYEN_VAN_A/scan.dcm",
            ("My Clinic", "NGUYEN_VAN_A"),
            ("<USER_HOME>",),
        ),
        (
            r"%USERPROFILE%\My Clinic\NGUYEN_VAN_A\scan.dcm",
            ("My Clinic", "NGUYEN_VAN_A"),
            ("<USER_HOME>",),
        ),
        (
            "$HOME/My Clinic/NGUYEN_VAN_A/scan.dcm",
            ("My Clinic", "NGUYEN_VAN_A"),
            ("<USER_HOME>",),
        ),
        (
            "Path /Users/alice/backup.old 2026/a.txt to /Users/bob/b.txt",
            ("alice", "2026", "bob"),
            ("Path <USER_HOME> to <USER_HOME>",),
        ),
        (
            "Files /Users/alice/a.txt, /Users/bob/b.txt",
            ("alice", "bob"),
            ("Files <USER_HOME>, <USER_HOME>",),
        ),
    ]
    for raw, banned, required in cases:
        out = collect_logs.sanitize_text(raw)
        for tok in banned:
            assert tok not in out, (tok, out, raw)
        for req in required:
            assert req in out, (req, out, raw)


def test_audit_r4_p0_2_linear_time_xml_redos_guard_and_bounded_file_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. >= 200 KB Python traceback + >= 200 KB Slicer/VTK log MUST sanitize in < 0.5s (linear O(N))
    tb_200kb = ('  File "/Users/alice/app.py", line 10, in <module>\n    x = <class \'dict\'>\n') * 3000
    assert len(tb_200kb) > 200_000
    t0 = time.perf_counter()
    out_tb = collect_logs.sanitize_text(tb_200kb)
    dt_tb = time.perf_counter() - t0
    assert dt_tb < 0.5, f"Python traceback ReDoS regression: {dt_tb:.3f}s"
    assert "alice" not in out_tb and "<USER_HOME>" in out_tb

    vtk_200kb = (
        "[INFO] 2026-12-16 <vtkmodules.vtkCommonDataModel.vtkPolyData at 0x7f8a5678> "
        "in <module> via <lambda>\n"
    ) * 2200 + "</dummy>\n"
    assert len(vtk_200kb) > 200_000
    t0 = time.perf_counter()
    out_vtk = collect_logs.sanitize_text(vtk_200kb)
    dt_vtk = time.perf_counter() - t0
    assert dt_vtk < 0.5, f"VTK log ReDoS regression: {dt_vtk:.3f}s"
    assert "<vtkmodules." in out_vtk

    resan_100kb = ("<USER_HOME> <REDACTED_PHI> <module> <lambda>\n") * 2500 + "</dummy>\n"
    t0 = time.perf_counter()
    collect_logs.sanitize_text(resan_100kb)
    dt_resan = time.perf_counter() - t0
    assert dt_resan < 0.5, f"Re-sanitization ReDoS regression: {dt_resan:.3f}s"

    # 2. Bounded file reading in _read_decoded_text + build_bundle (UTF-8, UTF-16LE-BOM, binary, 1-line)
    repo = tmp_path / "repo"
    (repo / "logs").mkdir(parents=True)
    big_utf8 = repo / "logs" / "big_utf8.log"
    big_utf8.write_text(
        "INFO Bệnh nhân: Nguyễn Văn A path=/Users/alice/scan.dcm\n" * 400,
        encoding="utf-8",
    )
    big_utf16 = repo / "logs" / "big_utf16.log"
    big_utf16.write_bytes(
        ("INFO PatientName: NGUYEN VAN A\n" * 300).encode("utf-16")
    )
    big_bin = repo / "logs" / "big_binary.log"
    big_bin.write_bytes(b"\x01\x02\x03\x04" * 4000)
    big_single = repo / "logs" / "big_single_line.log"
    big_single.write_text("PatientName: " + ("NGUYEN_VAN_A_" * 800), encoding="utf-8")

    monkeypatch.setattr(collect_logs, "MAX_LOG_FILE_BYTES", 4096)
    res = collect_logs.build_bundle(repo_root=repo, out_dir=tmp_path / "out")
    assert ("big_binary.log", "binary_or_nul_rejected") in res["skipped"]
    with zipfile.ZipFile(res["zip_path"], "r") as zf:
        names = set(zf.namelist())
        assert "extra/logs/big_binary.log" not in names
        for member in (
            "extra/logs/big_utf8.log",
            "extra/logs/big_utf16.log",
            "extra/logs/big_single_line.log",
        ):
            assert member in names, member
            raw_member = zf.read(member)
            assert len(raw_member) <= 6000, (member, len(raw_member))
            txt = raw_member.decode("utf-8")
            assert txt.startswith("[truncated:"), (member, txt[:80])
            for leak in ("NGUYEN", "Nguyễn", "Văn A", "VAN A", "alice"):
                assert leak not in txt, (member, leak)


def test_audit_r4_p1_1_rejects_non_nul_binary_utf16_control_garbage_and_invalid_utf8_cp1252(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    (repo / "logs").mkdir(parents=True)
    (repo / "logs" / "bin_nonul.log").write_bytes(bytes(range(1, 256)) * 4)
    (repo / "logs" / "ascii_ctrl.log").write_bytes(b"\x01\x02\x03\x04" * 50)
    (repo / "logs" / "utf16_garbage.log").write_bytes(b"\xff\xfe" + b"\x01\x00\x02\x00\x03\x00" * 50)
    (repo / "logs" / "utf32_garbage.log").write_bytes(b"\xff\xfe\x00\x00" + b"\x01\x00\x00\x00" * 50)
    (repo / "logs" / "utf8bom_ctrl.log").write_bytes(b"\xef\xbb\xbf" + b"\x01\x02\x03" * 50)
    (repo / "logs" / "cp1252_phi.log").write_bytes("B\xeanh nh\xe2n: Nguy\xean Van A\n".encode("latin1"))
    (repo / "logs" / "utf8bom_cp1252_phi.log").write_bytes(
        b"\xef\xbb\xbf" + "B\xeanh nh\xe2n: Nguy\xean Van A\n".encode("latin1")
    )
    (repo / "logs" / "utf8_fffd_corrupt.log").write_bytes(
        "B\ufffdnh nh\ufffdn: Nguy\ufffdn Van A\n".encode("utf-8")
    )
    (repo / "logs" / "valid_vn.log").write_text("Bệnh nhân: Nguyễn Văn A\nStatus: OK\n", encoding="utf-8")

    res = collect_logs.build_bundle(repo_root=repo, out_dir=tmp_path / "out")
    skipped_map = dict(res["skipped"])
    rejected_files = (
        "bin_nonul.log",
        "ascii_ctrl.log",
        "utf16_garbage.log",
        "utf32_garbage.log",
        "utf8bom_ctrl.log",
        "cp1252_phi.log",
        "utf8bom_cp1252_phi.log",
        "utf8_fffd_corrupt.log",
    )
    for fname in rejected_files:
        assert skipped_map.get(fname) == "binary_or_nul_rejected", (fname, skipped_map)

    with zipfile.ZipFile(res["zip_path"], "r") as zf:
        names = set(zf.namelist())
        for fname in rejected_files:
            assert f"extra/logs/{fname}" not in names
        assert "extra/logs/valid_vn.log" in names
        valid_txt = zf.read("extra/logs/valid_vn.log").decode("utf-8")
        assert "Nguyễn" not in valid_txt and "Văn A" not in valid_txt and "Status: OK" in valid_txt
        for member in names:
            body = zf.read(member).decode("utf-8")
            assert "Van A" not in body and "Nguy" not in body


def test_audit_r4_p1_2_and_p2_3_unparen_dicom_lists_multi_json_pydict_type_ann_unicode_yaml_xml() -> None:
    samples = [
        # P1-2: Unparenthesized DICOM tags
        ("0010,0010: NGUYEN^VAN^A", ("NGUYEN", "VAN^A")),
        ('DICOM 0010,0010 = "NGUYEN^VAN^A"', ("NGUYEN", "VAN^A")),
        ("00100010: NGUYEN^VAN^A", ("NGUYEN", "VAN^A")),
        (r"Loaded C:\Clinic\scan.dcm 0010,0010: NGUYEN^VAN^A", ("Clinic", "scan.dcm", "NGUYEN", "VAN^A")),
        ("0010,0010 PN NGUYEN^VAN^A", ("NGUYEN", "VAN^A")),
        ("0010,0010: NGUYEN, VAN A", ("NGUYEN", "VAN A")),
        # P1-2: Bracketed quoted lists, Python dict repr, multi-JSON lines, type-annotated vars
        ('PatientName: ["NGUYEN", "VAN A"]', ("NGUYEN", "VAN A")),
        ("OtherPatientNames: ['NGUYEN VAN A', 'TRAN THI B']", ("NGUYEN", "TRAN")),
        ("{'patient_info': {'first': 'NGUYEN', 'last': 'VAN A'}}", ("NGUYEN", "VAN A")),
        ('INFO {"patient_info": {"first": "NGUYEN"}} {"status": "ok"}', ("NGUYEN",)),
        ("INFO {'patient_info': {'first': 'NGUYEN'}} {'status': 'ok'}", ("NGUYEN",)),
        ('patient_name: str = "NGUYEN VAN A"', ("NGUYEN", "VAN A")),
        ("patient_name: str | None = 'NGUYEN VAN A'", ("NGUYEN", "VAN A")),
        ('patient_names: list[str] = ["NGUYEN", "VAN A"]', ("NGUYEN", "VAN A")),
        ("PatientName: NGUYEN VAN A, status = ok", ("NGUYEN", "VAN A")),
        # P1-2: Unicode NBSP, curly apostrophe, en/em-dash, fullwidth, Cyrillic/Greek homoglyphs, ZWSP
        ("PatientName:\u00a0NGUYEN\u00a0VAN\u00a0A", ("NGUYEN", "VAN")),
        ("Patient\u2019s Name: NGUYEN VAN A", ("NGUYEN", "VAN A")),
        ("Phone 090\u2013123\u20134567", ("090", "123", "4567")),
        ("Phone 090\u2014123\u20144567", ("090", "123", "4567")),
        ("PatientName\uff1aNGUYEN VAN A", ("NGUYEN", "VAN A")),
        ("P\u0430tientName: NGUYEN VAN A", ("NGUYEN", "VAN A")),
        ("P\u03b1tientName: NGUYEN VAN A", ("NGUYEN", "VAN A")),
        ('{"P\u0430tientName": "NGUYEN VAN A", "status": "ok"}', ("NGUYEN", "VAN A")),
        ("<P\u0430tientName>NGUYEN VAN A</P\u0430tientName>", ("NGUYEN", "VAN A")),
        ("Patient\u200bName: NGUYEN VAN A", ("NGUYEN", "VAN A")),
        ("Call 090\u200b123\u200b4567", ("090", "123", "4567")),
        # P2-3: Secondary clinical markers, DICOM VR #value, multi-line YAML, case-mismatch XML, 'O'CONNOR'
        ("ReferringPhysicianName: Dr. Nguyen Van B", ("Nguyen", "Van B")),
        ("InstitutionName: Dental Clinic HCMC", ("Dental Clinic", "HCMC")),
        ("(0010,0020) LO #12345", ("12345",)),
        ("PatientName:\n  NGUYEN VAN A\nStatus: OK\n", ("NGUYEN", "VAN A")),
        ("OtherPatientNames:\n  - NGUYEN VAN A\n  - TRAN THI B\nStatus: OK\n", ("NGUYEN", "TRAN")),
        ("patient_info:\n  first: NGUYEN\n  last: VAN A\nstatus: ok\n", ("NGUYEN", "VAN A")),
        ("<PatientName>NGUYEN VAN A</patientname>", ("NGUYEN", "VAN A")),
        ("PatientName: 'O'CONNOR'", ("CONNOR",)),
    ]
    for raw, banned in samples:
        scrubbed = collect_logs.sanitize_text(raw)
        for leak in banned:
            assert leak not in scrubbed, (leak, scrubbed, raw)

    # Confirm non-PHI siblings stay intact
    assert '"status": "ok"' in collect_logs.sanitize_text(
        'INFO {"patient_info": {"first": "NGUYEN"}} {"status": "ok"}'
    )
    assert "status = ok" in collect_logs.sanitize_text("PatientName: NGUYEN VAN A, status = ok")
    assert "Status: OK" in collect_logs.sanitize_text("PatientName:\n  NGUYEN VAN A\nStatus: OK\n")


def test_audit_r4_p1_3_multilevel_phi_container_windows_safe_zip_members_and_extended_phi_filenames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for phi_name in (
        "FullName_NGUYEN_VAN_A.log",
        "Address_123_Le_Loi.log",
        "Phone_NGUYEN.log",
        "0010_0010_NGUYEN.log",
        "Email_NGUYEN.log",
        "DiaChi_123_Le_Loi.log",
        "DienThoai_0901234567.log",
    ):
        assert collect_logs._is_phi_filename(phi_name) is True, phi_name
    assert collect_logs._is_phi_filename("ip_address.log") is False
    assert collect_logs._safe_skipped_display("/repo/logs/FullName_NGUYEN_VAN_A.dcm") == "<REDACTED_FILE>.dcm"
    assert collect_logs._safe_skipped_display("/repo/logs/0010_0010_NGUYEN.dcm") == "<REDACTED_FILE>.dcm"

    # Direct cross-platform check (including Windows where ':' cannot be created on NTFS)
    san_colon = collect_logs._sanitize_rel_path_for_bundle("logs/Address:NGUYEN/app.log")
    assert "NGUYEN" not in san_colon and not any(ch in san_colon for ch in '<>:"|?*'), san_colon
    assert san_colon.endswith("/app.log")
    san_deep = collect_logs._sanitize_rel_path_for_bundle("logs/patient/2026/NGUYEN_VAN_A/app.log")
    assert "NGUYEN" not in san_deep and "2026" not in san_deep and san_deep.endswith(".log")

    repo = tmp_path / "repo"
    (repo / "logs" / "patient" / "2026" / "NGUYEN_VAN_A").mkdir(parents=True)
    (repo / "logs" / "patient" / "2026" / "NGUYEN_VAN_A" / "app.log").write_text("ok\n", encoding="utf-8")
    (repo / "logs" / "patient" / "2026" / "01" / "TRAN_THI_B" / "sub").mkdir(parents=True)
    (repo / "logs" / "patient" / "2026" / "01" / "TRAN_THI_B" / "sub" / "app.log").write_text(
        "ok\n", encoding="utf-8"
    )
    if os.name != "nt":
        (repo / "logs" / "Address:NGUYEN").mkdir(parents=True)
        (repo / "logs" / "Address:NGUYEN" / "app.log").write_text("ok\n", encoding="utf-8")
    for fname in (
        "FullName_NGUYEN_VAN_A.log",
        "Address_123_Le_Loi.log",
        "Phone_NGUYEN.log",
        "0010_0010_NGUYEN.log",
        "ip_address.log",
    ):
        (repo / "logs" / fname).write_text("ok\n", encoding="utf-8")

    def fake_run_cmd(cmd, cwd, timeout=30):
        if cmd[:2] == ["git", "rev-parse"]:
            if "--short" in cmd:
                return subprocess.CompletedProcess(cmd, 0, "abc9876\n", "")
            if "--abbrev-ref" in cmd:
                return subprocess.CompletedProcess(cmd, 0, "patient/2026/NGUYEN_VAN_A\n", "")
            return subprocess.CompletedProcess(cmd, 0, "abc9876543210abcdef\n", "")
        if cmd[:2] == ["git", "status"]:
            return subprocess.CompletedProcess(cmd, 0, "A  patient/2026/NGUYEN_VAN_A/notes.txt\n", "")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(collect_logs, "_run_command", fake_run_cmd)
    out_dir = tmp_path / "out"
    assert collect_logs.main(["--repo-root", str(repo), "--out", str(out_dir)]) == 0
    stdout = capsys.readouterr().out

    zips = list(out_dir.glob("*-abc9876.zip"))
    assert len(zips) == 1
    with zipfile.ZipFile(zips[0], "r") as zf:
        names = zf.namelist()
        assert "extra/logs/ip_address.log" in names
        for member in names:
            for bad_ch in '<>:"|?*':
                assert bad_ch not in member, (bad_ch, member)
        combined = "\n".join(
            [
                stdout,
                *names,
                zf.read("manifest.json").decode("utf-8"),
                zf.read("git_commit.txt").decode("utf-8"),
            ]
        )
        for leak in ("NGUYEN_VAN_A", "NGUYEN", "TRAN_THI_B", "Le_Loi", "Address:"):
            assert leak not in combined, (leak, combined)
