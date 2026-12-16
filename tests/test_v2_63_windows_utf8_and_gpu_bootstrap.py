"""V2-63: Windows RTX 4070 bootstrap, UTF-8 auto-reexec, DIBIX Studio launchers & Opus 5.5 P2 tests."""
from __future__ import annotations

import errno
import io
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import pytest

from ivn import seg_runner
from scripts import clinic_preflight, run_release_gate, windows_smoke_bundle

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "slicer" / "ImplantVN"
if str(EXT) not in sys.path:
    sys.path.insert(0, str(EXT))

from ImplantVNLib.logic import clinic_case_import, launcher  # noqa: E402

_THREAD_VARS = (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VTK_SMP_MAX_THREADS",
    "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS",
)
_ISOLATED_PY_VARS = (
    "PYTHONHOME",
    "PYTHONPATH",
    "PYTHONNOUSERSITE",
    "VIRTUAL_ENV",
    "PYTHONOPTIMIZE",
    "PYTHONSTARTUP",
)


# ---------------------------------------------------------------------------
# 1. UTF-8 auto-reexec in windows_smoke_bundle, clinic_preflight, run_release_gate
# ---------------------------------------------------------------------------
@pytest.mark.skipif(sys.platform == "win32", reason="Uses POSIX `env -i` to launch with empty shell env")
def test_windows_smoke_bundle_real_env_i_self_reexec_utf8() -> None:
    """Real `env -i PATH=$PATH <python>` without PYTHONUTF8 must self-reexec into UTF-8 mode."""
    cmd = [
        "env",
        "-i",
        f"PATH={os.environ.get('PATH', '')}",
        sys.executable,
        str(ROOT / "scripts" / "windows_smoke_bundle.py"),
        "--json",
        "--skip-preflight",
        "--skip-pytest",
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=90,
        check=False,
    )
    report = json.loads(proc.stdout)
    env_check = report["checks"]["environment"]
    assert env_check["utf8_mode"] is True
    assert env_check["utf8_ok"] is True
    assert env_check["fs_encoding"] == "utf-8"
    assert report["checks"]["static_gates"]["status"] == "PASS"
    if launcher.find_slicer() is not None:
        assert proc.returncode == 0, proc.stderr
        assert env_check["slicer_found"] is True
        assert report["overall_ok"] is True


def test_windows_smoke_bundle_clean_env_no_pythonutf8_reexecs_overall_pass(tmp_path: Path) -> None:
    """Cross-platform clean env (no PYTHONUTF8, with local fake Slicer) passes end-to-end."""
    secret = "PATIENT_PRIVATE_V263"
    fake_slicer = tmp_path / secret / ("Slicer.exe" if sys.platform == "win32" else "Slicer")
    fake_slicer.parent.mkdir(parents=True)
    fake_slicer.write_bytes(b"stub")
    if sys.platform != "win32":
        fake_slicer.chmod(0o755)

    clean_env: dict[str, str] = {
        "PATH": os.environ.get("PATH", ""),
        "IMPLANTVN_SLICER_EXE": str(fake_slicer),
    }
    if sys.platform == "win32":
        for key in ("SYSTEMROOT", "WINDIR", "TEMP", "TMP"):
            if key in os.environ:
                clean_env[key] = os.environ[key]

    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "windows_smoke_bundle.py"),
            "--json",
            "--skip-preflight",
            "--skip-pytest",
        ],
        cwd=str(ROOT),
        env=clean_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=90,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert secret not in proc.stdout + proc.stderr
    report = json.loads(proc.stdout)
    env_check = report["checks"]["environment"]
    assert env_check["utf8_mode"] is True
    assert env_check["utf8_ok"] is True
    assert env_check["slicer_found"] is True
    assert report["checks"]["static_gates"]["status"] == "PASS"
    assert report["overall_ok"] is True


@pytest.mark.parametrize("mod", [windows_smoke_bundle, clinic_preflight, run_release_gate])
def test_ensure_utf8_mode_guard_and_reexec_command(
    mod: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_ensure_utf8_mode re-execs with -X utf8 + PYTHONUTF8=1 and honors _IVN_UTF8_REEXEC guard."""
    calls: list[tuple[list[str], dict[str, str]]] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> SimpleNamespace:
        calls.append((list(cmd), dict(kwargs["env"])))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(mod.subprocess, "run", fake_run)
    monkeypatch.setattr(mod.sys, "flags", SimpleNamespace(utf8_mode=0))
    monkeypatch.setattr(mod.sys, "argv", ["script.py", "--json"])
    monkeypatch.delenv("_IVN_UTF8_REEXEC", raising=False)
    monkeypatch.delenv("PYTHONUTF8", raising=False)

    rc = mod._ensure_utf8_mode()
    assert rc == 0
    assert len(calls) == 1
    cmd, env = calls[0]
    assert cmd == [sys.executable, "-X", "utf8", "script.py", "--json"]
    assert env["PYTHONUTF8"] == "1"
    assert env["_IVN_UTF8_REEXEC"] == "1"

    # Guard env prevents infinite re-exec loop even if utf8_mode remains 0.
    monkeypatch.setenv("_IVN_UTF8_REEXEC", "1")
    assert mod._ensure_utf8_mode() is None
    assert len(calls) == 1

    # Already in UTF-8 mode -> no re-exec even without guard.
    monkeypatch.delenv("_IVN_UTF8_REEXEC", raising=False)
    monkeypatch.setattr(mod.sys, "flags", SimpleNamespace(utf8_mode=1))
    assert mod._ensure_utf8_mode() is None
    assert len(calls) == 1


# ---------------------------------------------------------------------------
# 2. run_release_gate.py --quick --json & DIBIX Studio CLI branding sync
# ---------------------------------------------------------------------------
def test_run_release_gate_quick_json_exits_zero_and_valid_json() -> None:
    clean_env: dict[str, str] = {"PATH": os.environ.get("PATH", "")}
    if sys.platform == "win32":
        for key in ("SYSTEMROOT", "WINDIR", "TEMP", "TMP"):
            if key in os.environ:
                clean_env[key] = os.environ[key]
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "run_release_gate.py"), "--quick", "--json"],
        cwd=str(ROOT),
        env=clean_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=90,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stderr == ""
    payload = json.loads(proc.stdout)
    assert payload["ok"] is True
    step_names = [s["step"] for s in payload["steps"]]
    assert step_names == ["check_portability.py", "check_windows_readiness.py", "check_wp_gate.py"]
    assert all(s["status"] == "passed" for s in payload["steps"])


def test_cli_branding_sync_keeps_technical_env_vars(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exc:
        launcher.parse_args(["--help"])
    assert exc.value.code == 0
    help_text = capsys.readouterr().out
    assert "DIBIX Studio Chairside" in help_text
    assert launcher.BUNDLE_ENV == "IMPLANTVN_DEMO_BUNDLE_DIR"

    monkeypatch.setattr(
        clinic_preflight,
        "preflight",
        lambda _b=None: {
            "platform": "Windows",
            "ok": True,
            "slicer_timed_out": False,
            "slicer_version": "5.8.1",
            "utf8_ok": True,
            "disk_free_gib": 50.0,
            "dental_segmentator": False,
            "local_predictor": True,
            "device": "cpu",
            "seg_device": "cuda",
            "nvidia_visible": True,
            "offline_ready": True,
            "bundles": {"real_lower": "ready", "real_upper": "ready"},
        },
    )
    assert clinic_preflight.main([]) == 0
    out = capsys.readouterr().out
    assert "DIBIX Studio Chairside Windows OK" in out
    assert "ImplantVN Chairside" not in out


# ---------------------------------------------------------------------------
# 3. Opus 5.5 P2-1: sanitize_diagnostic_text redacts commas & parentheses
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "raw",
    [
        "'/Users/bs/Ca Nguyen, Van A/scan.nii.gz'",
        "/Users/bs/Ca Nguyen, Van A/scan.nii.gz",
        "'C:\\Users\\BS\\Ca Nguyen, Van A (2026)\\scan.nii.gz'",
        "C:\\Users\\BS\\Ca Nguyen, Van A (2026)\\scan.nii.gz",
        "OSError: [Errno 13] Permission denied: '/Users/bs/Ca Nguyen, Van A/scan.nii.gz'",
        "OSError: [Errno 13] Permission denied: /Users/bs/Ca Nguyen, Van A/scan.nii.gz",
        "RuntimeError: cannot open C:\\Users\\BS\\Ca Nguyen, Van A (2026)\\scan.nii.gz: access denied",
        "RuntimeError: cannot open C:/Users/BS/Ca Nguyen, Van A (2026)/scan.nii.gz",
        "RuntimeError: cannot open ...\\Ca Nguyen, Van A (2026)\\scan.nii.gz",
        "OSError: failed reading \"C:\\Users\\BS\\Ca O'Brien, Van A (2026)\\scan.nii.gz\"",
    ],
)
def test_sanitize_diagnostic_text_redacts_comma_and_parentheses_paths(raw: str) -> None:
    sanitized = seg_runner.sanitize_diagnostic_text(raw)
    assert "<redacted_path>" in sanitized
    for forbidden in ("Nguyen", "Van A", "O'Brien", "2026", "scan.nii.gz"):
        assert forbidden not in sanitized, (raw, sanitized)


def test_sanitize_diagnostic_text_preserves_technical_non_path_messages() -> None:
    msg = "torch.cuda.OutOfMemoryError: CUDA out of memory (batch=1, shape 128/64, GPU/CPU fallback)"
    assert seg_runner.sanitize_diagnostic_text(msg) == msg


# ---------------------------------------------------------------------------
# 4. Opus 5.5 P2-2: Full System32\taskkill.exe resolution with fallback
# ---------------------------------------------------------------------------
def test_taskkill_prefers_systemroot_system32_exe_and_falls_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. When %SystemRoot%\System32\taskkill.exe exists, both modules resolve to the full path.
    sys32 = tmp_path / "System32"
    sys32.mkdir()
    fake_taskkill = sys32 / "taskkill.exe"
    fake_taskkill.write_bytes(b"PE")
    monkeypatch.setenv("SystemRoot", str(tmp_path))
    monkeypatch.delenv("WINDIR", raising=False)

    expected = os.path.join(str(tmp_path), "System32", "taskkill.exe")
    assert seg_runner._resolve_taskkill_exe() == expected
    assert clinic_preflight._resolve_taskkill_exe() == expected

    # Verify terminate_process_tree and clinic_preflight._kill_process_tree invoke the resolved exe.
    seen_cmds: list[list[str]] = []

    class _FakeProc:
        pid = 51515

        def kill(self) -> None:
            pass

        def wait(self, timeout: float | None = None) -> int:
            return 1

    monkeypatch.setattr(seg_runner.sys, "platform", "win32")
    monkeypatch.setattr(clinic_preflight.sys, "platform", "win32")
    monkeypatch.setattr(
        seg_runner.subprocess,
        "run",
        lambda cmd, **kw: (seen_cmds.append(list(cmd)), subprocess.CompletedProcess(cmd, 0))[1],
    )
    monkeypatch.setattr(
        clinic_preflight.subprocess,
        "run",
        lambda cmd, **kw: (seen_cmds.append(list(cmd)), subprocess.CompletedProcess(cmd, 0))[1],
    )

    seg_runner.terminate_process_tree(_FakeProc())  # type: ignore[arg-type]
    clinic_preflight._kill_process_tree(_FakeProc())
    assert seen_cmds == [
        [expected, "/T", "/F", "/PID", "51515"],
        [expected, "/T", "/F", "/PID", "51515"],
    ]

    # 2. When System32\taskkill.exe does not exist (test/mock), cleanly fall back to "taskkill".
    empty_root = tmp_path / "empty_windows"
    empty_root.mkdir()
    monkeypatch.setenv("SystemRoot", str(empty_root))
    assert seg_runner._resolve_taskkill_exe() == "taskkill"
    assert clinic_preflight._resolve_taskkill_exe() == "taskkill"


# ---------------------------------------------------------------------------
# 5. Opus 5.5 P2-3: clinic_case_import grace wait & retry rmtree cleanup
# ---------------------------------------------------------------------------
def test_clinic_case_import_retry_cleanup_and_isolated_seg_tmp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert clinic_case_import._CANCEL_GRACE_SECONDS >= 1.2
    assert clinic_case_import._TMP_CLEANUP_RETRIES >= 3
    assert clinic_case_import._TMP_CLEANUP_DELAY_SECONDS >= 0.2

    # 1. Transient PermissionError on first 2 rmtree attempts -> 3rd attempt cleans up cleanly.
    victim = tmp_path / "ivn_seg_parent_retry"
    nested = victim / "seg_tmp" / "ivn_seg_cbct_01"
    nested.mkdir(parents=True)
    (nested / "volume_0000.nii.gz").write_bytes(b"cbct")

    real_rmtree = clinic_case_import.shutil.rmtree
    attempts = 0
    sleeps: list[float] = []

    def flaky_rmtree(path: Any, *args: Any, **kwargs: Any) -> None:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise PermissionError(errno.EACCES, "Windows handle still closing")
        real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(clinic_case_import.shutil, "rmtree", flaky_rmtree)
    monkeypatch.setattr(clinic_case_import.time, "sleep", sleeps.append)

    clinic_case_import._cleanup_dir_with_retry(victim)
    assert attempts == 3
    assert sleeps == [clinic_case_import._TMP_CLEANUP_DELAY_SECONDS] * 2
    assert not victim.exists()

    # 2. _run_segmentator isolates child TMP/TEMP/TMPDIR and wipes leftover ivn_seg_* after cancel.
    created_seg_tmp: list[Path] = []
    monkeypatch.setattr(clinic_case_import.shutil, "rmtree", real_rmtree)
    monkeypatch.setenv("SLICER_HOME", str(tmp_path))
    from ImplantVNLib.logic import real_segmentation as rseg

    monkeypatch.setattr(rseg, "_segmentator_paths", lambda _h: {"exe": tmp_path / "e", "results": tmp_path / "r"})

    class _LeakAndCancelProc:
        def __init__(self, cmd: list[str], **kwargs: Any) -> None:
            env = kwargs["env"]
            assert env["TMP"] == env["TEMP"] == env["TMPDIR"]
            seg_tmp = Path(env["TEMP"])
            created_seg_tmp.append(seg_tmp)
            # Simulate a crashed/killed child leaving behind %TEMP%\ivn_seg_* containing a CBCT file.
            orphan = seg_tmp / "ivn_seg_leftover"
            orphan.mkdir(parents=True, exist_ok=True)
            (orphan / "volume_0000.nii.gz").write_bytes(b"cbct-phi")
            self.pid = 0
            self.stderr = io.BytesIO(b"")
            self.returncode = 1

        def __enter__(self) -> _LeakAndCancelProc:
            return self

        def __exit__(self, *_a: Any) -> None:
            pass

        def poll(self) -> int:
            return 1

        def wait(self, timeout: float | None = None) -> int:
            return 1

    monkeypatch.setattr(clinic_case_import.subprocess, "Popen", _LeakAndCancelProc)
    with pytest.raises(seg_runner.SegmentationCancelled):
        clinic_case_import._run_segmentator(
            "clinic_lower_" + "c" * 32, tmp_path, lambda: bool(created_seg_tmp)
        )
    assert len(created_seg_tmp) == 1
    assert not created_seg_tmp[0].exists()
    assert not created_seg_tmp[0].parent.exists()


# ---------------------------------------------------------------------------
# 6. Windows & macOS Launchers + Setup & RTX 4070 nnU-Net GPU Bootstrap Scripts
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("rel_path", ["scripts/Launch_ImplantVN.bat", "scripts/Launch_DIBIX_Studio.bat"])
def test_windows_chairside_bat_launchers_hardening(rel_path: str) -> None:
    path = ROOT / rel_path
    raw = path.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf"), f"{rel_path} must not contain UTF-8 BOM for cmd.exe"
    text = raw.decode("ascii")

    assert "setlocal EnableExtensions DisableDelayedExpansion" in text
    assert "chcp 65001 >nul" in text
    assert text.index("chcp 65001 >nul") < text.index("%~dp0")
    assert 'set "PYTHONUTF8=1"' in text
    for var in _ISOLATED_PY_VARS:
        assert f'set "{var}="' in text, (rel_path, var)
    assert "launch_implantvn_chairside.py" in text
    assert ">nul 2>&1" not in text
    assert "EXIT_CODE" in text
    assert "clinic_preflight.py" in text
    assert "windows_smoke_bundle.py" in text
    assert "/Users/" not in text


def test_macos_dibix_studio_command_launcher() -> None:
    path = ROOT / "scripts" / "Launch_DIBIX_Studio.command"
    assert path.is_file()
    text = path.read_text(encoding="utf-8")
    assert text.startswith("#!/bin/zsh\n")
    assert "PYTHONUTF8=1" in text
    for var in _ISOLATED_PY_VARS:
        assert var in text
    assert "launch_implantvn_chairside.py" in text
    assert "DIBIX Studio" in text
    assert "/Users/" not in text
    if sys.platform != "win32":
        mode = path.stat().st_mode
        assert bool(mode & stat.S_IXUSR), "Launch_DIBIX_Studio.command must be executable (+x)"


def test_setup_windows_ps1_and_run_tests_windows_bat() -> None:
    ps1_raw = (ROOT / "scripts" / "setup_windows.ps1").read_bytes()
    assert not ps1_raw.startswith(b"\xef\xbb\xbf")
    ps1 = ps1_raw.decode("ascii")
    assert "$env:PYTHONUTF8 = \"1\"" in ps1
    for var in _THREAD_VARS:
        assert f'$env:{var} = "1"' in ps1
    assert "[switch]$FullTests" in ps1
    assert "windows_smoke_bundle.py" in ps1
    assert "--skip-preflight" in ps1
    assert "test_v2_63_windows_utf8_and_gpu_bootstrap.py" in ps1
    assert "/Users/" not in ps1

    bat_raw = (ROOT / "scripts" / "run_tests_windows.bat").read_bytes()
    assert not bat_raw.startswith(b"\xef\xbb\xbf")
    bat = bat_raw.decode("ascii")
    assert "chcp 65001 >nul" in bat
    assert bat.index("chcp 65001 >nul") < bat.index("%~dp0")
    assert 'set "PYTHONUTF8=1"' in bat
    for var in _THREAD_VARS:
        assert f'set "{var}=1"' in bat
    assert "/Users/" not in bat


def test_setup_windows_nnunet_gpu_ps1_contract() -> None:
    path = ROOT / "scripts" / "setup_windows_nnunet_gpu.ps1"
    raw = path.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    # Pure ASCII ensures PowerShell 5.1 (default Windows ANSI parser) never hits encoding glitches.
    text = raw.decode("ascii")

    for required in (
        "[switch]$CheckOnly",
        "IVN_SEG_HOME",
        "USERPROFILE",
        "ImplantVN_seg",
        '$env:PYTHONUTF8 = "1"',
        "cu124",
        "cu121",
        "torch.cuda.is_available()",
        "sm_89",
        "nnUNetv2_predict.exe",
        "nnUNetv2_predict.cmd",
        "nnUNetv2_predict.bat",
        "BatBadBut",
        "ReparsePoint",
        "Dataset112_DentalSegmentator_v100",
        "checkpoint_final.pth",
    ):
        assert required in text, f"Missing {required!r} in setup_windows_nnunet_gpu.ps1"

    for var in _THREAD_VARS:
        assert f'$env:{var} = "1"' in text

    # No personal paths and no silent weight/PHI downloads.
    assert "/Users/" not in text
    for forbidden_dl in ("Invoke-WebRequest", "Invoke-RestMethod", "Start-BitsTransfer", "curl ", "wget "):
        assert forbidden_dl not in text
