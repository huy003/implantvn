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

from ImplantVNLib.logic import launcher  # noqa: E402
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

    monkeypatch.setattr(release_gate.subprocess, "run", fake_run)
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
