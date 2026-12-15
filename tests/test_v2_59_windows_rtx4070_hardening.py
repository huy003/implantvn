"""V2-59: Windows RTX 4070 hardening, process-tree cancellation, BOM & PHI-1 tests."""
from __future__ import annotations

import errno
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Event
import time
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest

from ivn import catalog, real_setup, report_pdf, seg_runner
from ivn.atomic_io import atomic_replace_with_retry, is_retryable_replace_error
from ivn.decision import model as decision_model
from ivn.geom.dicom_io import Volume
from scripts import clinic_preflight as preflight_mod
from tests.test_v2_16_real_setup import catalog_data, unlock_data

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXT = _REPO_ROOT / "slicer" / "ImplantVN"
if str(_EXT) not in sys.path:
    sys.path.insert(0, str(_EXT))

from ImplantVNLib.logic import (  # noqa: E402
    clinic_case_import as clinic_mod,
    real_sample as rs,
    real_segmentation as rseg,
    real_unlock as ru,
    session_state as sess_mod,
    workflow_gate as wg,
)
from ImplantVNLib.ui.chairside_panel import ChairsidePanel  # noqa: E402


def _make_volume(series_uid: str = "IVN-V259-SYNTH") -> Volume:
    data = np.zeros((4, 5, 6), dtype=np.float32)
    data[1:3, 1:4, 1:5] = 1200.0
    return Volume(
        data=data,
        affine=np.diag([0.5, 0.5, 0.5, 1.0]),
        spacing=(0.5, 0.5, 0.5),
        series_uid=series_uid,
    )


def _make_bundle(bdir: Path, vol: Volume, case_key: str = "real_lower") -> rs.RealSampleBundle:
    bundle = rs.RealSampleBundle(
        case_key=case_key,
        case_id=vol.series_uid,
        pathway="mandible",
        data_kind=rs.REAL_DATA_KIND,
        disclaimer_vi=rs.REAL_BANNER_VI,
        volume_data=vol.data,
        volume_affine_lps=vol.affine,
        meshes=[],
        meta={"meshes": [], "spacing_mm": list(vol.spacing), "dims_kji": list(vol.data.shape)},
        locks={},
    )
    rs.save_real_bundle(bundle, bdir)
    return bundle


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform == "win32":
        proc = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
            env={**os.environ, "PYTHONUTF8": "1"},
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        return str(pid) in proc.stdout
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    # Treat zombie (Z) as dead on POSIX if ps reports Z.
    ps = subprocess.run(
        ["ps", "-o", "stat=", "-p", str(pid)],
        env={**os.environ, "PYTHONUTF8": "1"},
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    stat_str = ps.stdout.strip()
    return bool(stat_str) and not stat_str.startswith("Z")


def _wait_pid_dead(pid: int, timeout: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _pid_alive(pid):
            return True
        time.sleep(0.05)
    return not _pid_alive(pid)


def _make_winerror(code: int, message: str = "locked") -> OSError:
    err = PermissionError(errno.EACCES, message)
    err.winerror = code  # type: ignore[attr-defined]
    return err


def _make_posix_exec_script(path: Path, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!{sys.executable}\n{body}\n", encoding="utf-8")
    path.chmod(0o755)
    return path


# ---------------------------------------------------------------------------
# WIN-1: Subprocess env strips PYTHONHOME / PYTHONPATH / PYTHONNOUSERSITE
# ---------------------------------------------------------------------------
def test_win1_build_subprocess_env_strips_slicer_python_vars(tmp_path: Path) -> None:
    cfg = seg_runner.SegRunnerConfig(
        device="auto",
        backend="nnunet_cli",
        cache_dir=tmp_path / "cache",
        model_version="v1",
        model_dir=tmp_path / "weights",
    )
    base = {
        "PATH": "/usr/bin",
        "PYTHONHOME": "/Slicer/lib/Python",
        "PYTHONPATH": "/Slicer/lib/Python/site-packages",
        "PYTHONNOUSERSITE": "1",
        "PythonHome": "/mixed/case/home",
        "PythonPath": "/mixed/case/path",
        "KEEP_ME": "yes",
    }
    env = seg_runner.build_subprocess_env(cfg, "cpu", base_env=base)
    for forbidden in ("PYTHONHOME", "PYTHONPATH", "PYTHONNOUSERSITE", "PythonHome", "PythonPath"):
        assert forbidden not in env
    assert env["PATH"] == "/usr/bin"
    assert env["KEEP_ME"] == "yes"
    assert env["PYTHONUTF8"] == "1"
    assert env["nnUNet_results"] == str(tmp_path / "weights")
    # Caller mapping must never be mutated.
    assert base["PYTHONHOME"] == "/Slicer/lib/Python"


def test_win1_real_subprocess_survives_poisoned_slicer_pythonhome(tmp_path: Path) -> None:
    cfg = seg_runner.SegRunnerConfig(
        device="cpu",
        backend="nnunet_cli",
        cache_dir=tmp_path / "cache",
        model_version="v1",
    )
    poisoned = dict(os.environ)
    poisoned["PYTHONHOME"] = str(tmp_path / "nonexistent_slicer_python")
    poisoned["PYTHONPATH"] = str(tmp_path / "nonexistent_slicer_site")
    poisoned["PYTHONNOUSERSITE"] = "1"
    clean_env = seg_runner.build_subprocess_env(cfg, "cpu", base_env=poisoned)
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import json, os; print(json.dumps({"
                "'home': os.environ.get('PYTHONHOME'), "
                "'path': os.environ.get('PYTHONPATH'), "
                "'nousersite': os.environ.get('PYTHONNOUSERSITE')}))"
            ),
        ],
        env={**clean_env, "PYTHONUTF8": "1"},
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout) == {"home": None, "path": None, "nousersite": None}


def test_win1_sample_case_segmentation_isolates_env_without_mutating_parent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vol = _make_volume()
    bdir = tmp_path / "real_lower"
    _make_bundle(bdir, vol)
    monkeypatch.setattr(rseg, "real_bundle_dir", lambda _k: bdir)
    monkeypatch.setenv("PYTHONHOME", str(tmp_path / "slicer_home"))
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "slicer_py"))
    monkeypatch.setenv("PYTHONNOUSERSITE", "1")
    monkeypatch.setenv("IVN_SEG_DEVICE", "cpu")

    seg_home = tmp_path / "seg_home"
    (seg_home / "nnUNet_results" / rseg.SEG_DATASET).mkdir(parents=True)
    exe = seg_home / "venv" / ("Scripts" if sys.platform == "win32" else "bin") / (
        "nnUNetv2_predict.exe" if sys.platform == "win32" else "nnUNetv2_predict"
    )
    exe.parent.mkdir(parents=True)
    exe.write_bytes(b"stub")
    exe.chmod(0o755)

    seen_env: dict[str, str] = {}

    class _SpyPopen:
        def __init__(self, cmd: list[str], **kwargs: Any) -> None:
            seen_env.update(kwargs["env"])
            self.pid = 0
            self.returncode = 1
            self.stdout = io.BytesIO(b"")
            self.stderr = io.BytesIO(b"synthetic stop")

        def poll(self) -> int:
            return 1

        def wait(self, timeout: float | None = None) -> int:
            return 1

    monkeypatch.setattr(seg_runner.subprocess, "Popen", _SpyPopen)
    with pytest.raises(seg_runner.SegmentationError):
        rseg.run_real_segmentation("real_lower", seg_home=seg_home)

    assert "PYTHONHOME" not in seen_env
    assert "PYTHONPATH" not in seen_env
    assert "PYTHONNOUSERSITE" not in seen_env
    assert seen_env["PYTHONUTF8"] == "1"
    # Parent Slicer environment untouched.
    assert os.environ["PYTHONHOME"] == str(tmp_path / "slicer_home")


# ---------------------------------------------------------------------------
# WIN-2: IVN_SEG_DEVICE=auto, venv CUDA probe, CUDA OOM -> CPU fallback
# ---------------------------------------------------------------------------
def test_win2_configured_device_defaults_auto_and_validates() -> None:
    assert seg_runner.get_configured_device(None, environ={}) == "auto"
    assert seg_runner.get_configured_device(None, environ={"IVN_SEG_DEVICE": "  "}) == "auto"
    assert seg_runner.get_configured_device(None, environ={"IVN_SEG_DEVICE": "CUDA"}) == "cuda"
    assert seg_runner.get_configured_device(None, environ={"IVN_SEG_DEVICE": "cpu"}) == "cpu"
    assert seg_runner.get_configured_device("mps", environ={"IVN_SEG_DEVICE": "cpu"}) == "mps"
    with pytest.raises(seg_runner.SegmentationError, match="IVN_SEG_DEVICE"):
        seg_runner.get_configured_device(None, environ={"IVN_SEG_DEVICE": "tpu"})


def test_win2_real_segmentation_default_device_respects_ivn_seg_device(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vol = _make_volume()
    bdir = tmp_path / "real_lower"
    _make_bundle(bdir, vol)
    monkeypatch.setattr(rseg, "real_bundle_dir", lambda _k: bdir)
    monkeypatch.delenv("IVN_SEG_DEVICE", raising=False)

    seen_cfg_devices: list[str] = []

    def fake_runner(in_vol: Volume, dev: str, cfg: seg_runner.SegRunnerConfig) -> np.ndarray:
        seen_cfg_devices.append(cfg.device)
        out = np.zeros(in_vol.data.shape, dtype=np.uint8)
        out[1:3, 1:3, 1:3] = 2
        return out

    rseg.run_real_segmentation("real_lower", seg_home=tmp_path, runner_fn=fake_runner)
    assert seen_cfg_devices == ["auto"]

    # Override via IVN_SEG_DEVICE=cpu
    bdir2 = tmp_path / "real_lower_2"
    _make_bundle(bdir2, vol)
    monkeypatch.setattr(rseg, "real_bundle_dir", lambda _k: bdir2)
    monkeypatch.setenv("IVN_SEG_DEVICE", "cpu")
    rseg.run_real_segmentation("real_lower", seg_home=tmp_path, runner_fn=fake_runner)
    assert seen_cfg_devices == ["auto", "cpu"]


@pytest.mark.skipif(sys.platform == "win32", reason="Uses POSIX shebang test double")
def test_win2_venv_cuda_probe_true_false_timeout_and_clean_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PYTHONHOME", str(tmp_path / "bad_slicer_python"))
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "bad_slicer_path"))

    # 1. Venv python reports CUDA=1 and confirms isolated env.
    venv_cuda = tmp_path / "venv_cuda" / "bin"
    predict_cuda = _make_posix_exec_script(venv_cuda / "nnUNetv2_predict", "print('noop')")
    _make_posix_exec_script(
        venv_cuda / "python",
        (
            "import os, sys\n"
            "assert 'PYTHONHOME' not in os.environ\n"
            "assert 'PYTHONPATH' not in os.environ\n"
            "assert '-c' in sys.argv\n"
            "print('1')\n"
        ),
    )
    assert seg_runner.resolve_device("auto", executable_path=predict_cuda) == "cuda"
    assert seg_runner.resolve_device("cuda", executable_path=predict_cuda) == "cuda"

    # 2. Venv python reports CUDA=0 -> auto resolves cpu, explicit cuda fails closed.
    venv_cpu = tmp_path / "venv_cpu" / "bin"
    predict_cpu = _make_posix_exec_script(venv_cpu / "nnUNetv2_predict", "print('noop')")
    _make_posix_exec_script(venv_cpu / "python", "print('0')")
    assert seg_runner.resolve_device("auto", executable_path=predict_cpu) == "cpu"
    with pytest.raises(seg_runner.SegmentationError, match="cuda"):
        seg_runner.resolve_device("cuda", executable_path=predict_cpu)

    # 3. Venv python times out -> fail closed to cpu quickly and kill hung probe.
    venv_hang = tmp_path / "venv_hang" / "bin"
    predict_hang = _make_posix_exec_script(venv_hang / "nnUNetv2_predict", "print('noop')")
    pid_file = tmp_path / "probe.pid"
    _make_posix_exec_script(
        venv_hang / "python",
        f"import os, time\nopen({str(pid_file)!r}, 'w').write(str(os.getpid()))\ntime.sleep(30)\n",
    )
    t0 = time.monotonic()
    dev = seg_runner.resolve_device("auto", executable_path=predict_hang, cuda_probe_timeout_seconds=0.4)
    elapsed = time.monotonic() - t0
    assert dev == "cpu"
    assert elapsed < 2.5
    if pid_file.is_file():
        assert _wait_pid_dead(int(pid_file.read_text(encoding="utf-8").strip()))

    # 4. Venv python exits non-zero -> fail closed to cpu.
    venv_err = tmp_path / "venv_err" / "bin"
    predict_err = _make_posix_exec_script(venv_err / "nnUNetv2_predict", "print('noop')")
    _make_posix_exec_script(venv_err / "python", "import sys; sys.exit(1)")
    assert seg_runner.resolve_device("auto", executable_path=predict_err) == "cpu"


def test_win2_resolve_venv_python_windows_scripts_layout(tmp_path: Path) -> None:
    scripts = tmp_path / "venv" / "Scripts"
    scripts.mkdir(parents=True)
    predict = scripts / "nnUNetv2_predict.exe"
    py = scripts / "python.exe"
    predict.write_bytes(b"exe")
    py.write_bytes(b"exe")
    found = seg_runner._resolve_venv_python(predict, platform_name="win32")
    assert found == py


def test_win2_cuda_oom_auto_retries_once_on_cpu_and_records_seg_meta(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vol = _make_volume()
    raw = np.zeros(vol.data.shape, dtype=np.uint8)
    raw[1:3, 1:3, 1:3] = 2

    # 1. seg_runner auto + cuda OOM -> single retry on cpu, cuda_oom_fallback=True
    attempts: list[str] = []

    def oom_then_ok(in_vol: Volume, dev: str, cfg: seg_runner.SegRunnerConfig) -> np.ndarray:
        attempts.append(dev)
        if dev == "cuda":
            raise RuntimeError("CUDA out of memory allocating 6.00 GiB")
        return raw.copy()

    cfg = seg_runner.SegRunnerConfig(
        device="auto",
        backend="nnunet_cli",
        cache_dir=tmp_path / "cache1",
        model_version="v1",
    )
    res = seg_runner.run_segmentation(vol, cfg, runner_fn=oom_then_ok, cuda_available=True)
    assert attempts == ["cuda", "cpu"]
    assert res.device_used == "cpu"
    assert res.metadata["device_used"] == "cpu"
    assert res.metadata["cuda_oom_fallback"] is True

    # 2. Double OOM (CUDA OOM then CPU OOM) -> raises after 2 attempts, no loop.
    double_calls: list[str] = []

    def always_oom(in_vol: Volume, dev: str, cfg: seg_runner.SegRunnerConfig) -> np.ndarray:
        double_calls.append(dev)
        raise RuntimeError("CUDA out of memory")

    cfg2 = seg_runner.SegRunnerConfig(
        device="auto",
        backend="nnunet_cli",
        cache_dir=tmp_path / "cache2",
        model_version="v1",
    )
    with pytest.raises(seg_runner.SegmentationOutOfMemory):
        seg_runner.run_segmentation(vol, cfg2, runner_fn=always_oom, cuda_available=True)
    assert double_calls == ["cuda", "cpu"]

    # 3. Explicit device="cuda" OOM -> fail closed (NO silent CPU fallback).
    explicit_calls: list[str] = []

    def explicit_oom(in_vol: Volume, dev: str, cfg: seg_runner.SegRunnerConfig) -> np.ndarray:
        explicit_calls.append(dev)
        raise RuntimeError("CUDA out of memory")

    cfg3 = seg_runner.SegRunnerConfig(
        device="cuda",
        backend="nnunet_cli",
        cache_dir=tmp_path / "cache3",
        model_version="v1",
    )
    with pytest.raises(seg_runner.SegmentationOutOfMemory):
        seg_runner.run_segmentation(vol, cfg3, runner_fn=explicit_oom, cuda_available=True)
    assert explicit_calls == ["cuda"]

    # 4. End-to-end through run_real_segmentation -> seg_meta.json records fallback!
    bdir = tmp_path / "bundle_oom"
    _make_bundle(bdir, vol)
    monkeypatch.setattr(rseg, "real_bundle_dir", lambda _k: bdir)
    monkeypatch.setenv("IVN_SEG_DEVICE", "auto")
    monkeypatch.setattr(seg_runner, "_detect_cuda_available", lambda: True)
    real_attempts: list[str] = []

    def real_oom_then_ok(in_vol: Volume, dev: str, cfg: seg_runner.SegRunnerConfig) -> np.ndarray:
        real_attempts.append(dev)
        if dev == "cuda":
            raise RuntimeError("CUDA out of memory")
        return raw.copy()

    saved_meta = rseg.run_real_segmentation("real_lower", seg_home=tmp_path, runner_fn=real_oom_then_ok)
    assert real_attempts == ["cuda", "cpu"]
    assert saved_meta["device_used"] == "cpu"
    assert saved_meta["cuda_oom_fallback"] is True
    loaded = rseg.load_segmentation(bdir)
    assert loaded is not None
    assert loaded["meta"]["device_used"] == "cpu"
    assert loaded["meta"]["cuda_oom_fallback"] is True


def test_win2_clinic_preflight_surfaces_seg_device_with_phi_whitelist(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    safe_ok = preflight_mod._safe_fields({"device": "cpu", "seg_device": "cuda"})
    assert safe_ok["device"] == "cpu"
    assert safe_ok["seg_device"] == "cuda"

    safe_phi = preflight_mod._safe_fields({"device": "BN Nguyen Van A", "seg_device": "/Users/patient/gpu"})
    assert safe_phi["device"] == "unknown"
    assert safe_phi["seg_device"] == "unknown"

    monkeypatch.setattr(preflight_mod.launcher, "find_slicer", lambda: tmp_path / "Slicer")
    monkeypatch.setattr(preflight_mod, "_nvidia_visible", lambda: True)
    monkeypatch.setattr(
        preflight_mod,
        "_query_slicer",
        lambda exe, env: {
            "runtime_ok": True,
            "utf8_ok": True,
            "slicer_version": "5.10.1",
            "dental_segmentator": True,
            "local_predictor": True,
            "device": "cpu",
            "seg_device": "cuda",
            "bundles": {"real_lower": "ready", "real_upper": "ready"},
        },
    )
    assert preflight_mod.main(["--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["device"] == "cpu"
    assert payload["seg_device"] == "cuda"
    assert payload["probe_status"] == "ok"
    assert payload["slicer_timed_out"] is False


# ---------------------------------------------------------------------------
# WIN-3: Process-tree cancel & timeout kill (ZERO surviving child/grandchild)
# ---------------------------------------------------------------------------
_SPAWN_GRANDCHILD_SCRIPT = """
import os, signal, subprocess, sys, time
from pathlib import Path

child_pid_file = Path(os.environ["IVN_TEST_CHILD_PID"])
grand_pid_file = Path(os.environ["IVN_TEST_GRAND_PID"])
ignore_term = os.environ.get("IVN_TEST_IGNORE_TERM") == "1"

child_pid_file.write_text(str(os.getpid()), encoding="utf-8")
grand_code = (
    "import os, signal, time\\n"
    "from pathlib import Path\\n"
    + ("signal.signal(signal.SIGTERM, signal.SIG_IGN)\\n" if ignore_term else "")
    + f"Path({str(grand_pid_file)!r}).write_text(str(os.getpid()), encoding='utf-8')\\n"
    "time.sleep(60)\\n"
)
p = subprocess.Popen([sys.executable, "-c", grand_code])
p.wait()
"""


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process-tree test with executable wrapper")
def test_win3_cancel_kills_child_and_grandchild_within_2s(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    child_pid_file = tmp_path / "child.pid"
    grand_pid_file = tmp_path / "grand.pid"
    wrapper = _make_posix_exec_script(tmp_path / "fake_nnunet", _SPAWN_GRANDCHILD_SCRIPT)
    monkeypatch.setenv("IVN_TEST_CHILD_PID", str(child_pid_file))
    monkeypatch.setenv("IVN_TEST_GRAND_PID", str(grand_pid_file))
    monkeypatch.setenv("IVN_TEST_IGNORE_TERM", "1")

    cancel_flag = Event()

    def _trigger_after_grandchild() -> bool:
        if grand_pid_file.is_file() and grand_pid_file.read_text(encoding="utf-8").strip():
            cancel_flag.set()
        return cancel_flag.is_set()

    cfg = seg_runner.SegRunnerConfig(
        device="cpu",
        backend="nnunet_cli",
        cache_dir=tmp_path / "cache",
        model_version="v1",
        executable_path=wrapper,
        timeout_seconds=30.0,
    )
    t0 = time.monotonic()
    with pytest.raises(seg_runner.SegmentationCancelled):
        seg_runner.run_segmentation(_make_volume(), cfg, cancel_requested=_trigger_after_grandchild)
    elapsed = time.monotonic() - t0
    assert elapsed < 2.0, f"Cancel took too long: {elapsed:.2f}s"

    child_pid = int(child_pid_file.read_text(encoding="utf-8").strip())
    grand_pid = int(grand_pid_file.read_text(encoding="utf-8").strip())
    assert _wait_pid_dead(child_pid), f"Child PID {child_pid} still alive!"
    assert _wait_pid_dead(grand_pid), f"Grandchild PID {grand_pid} still alive!"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process-tree test with executable wrapper")
def test_win3_timeout_kills_child_and_grandchild_with_zero_survivors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    child_pid_file = tmp_path / "child_to.pid"
    grand_pid_file = tmp_path / "grand_to.pid"
    wrapper = _make_posix_exec_script(tmp_path / "fake_nnunet_to", _SPAWN_GRANDCHILD_SCRIPT)
    monkeypatch.setenv("IVN_TEST_CHILD_PID", str(child_pid_file))
    monkeypatch.setenv("IVN_TEST_GRAND_PID", str(grand_pid_file))
    monkeypatch.setenv("IVN_TEST_IGNORE_TERM", "1")

    cfg = seg_runner.SegRunnerConfig(
        device="cpu",
        backend="nnunet_cli",
        cache_dir=tmp_path / "cache",
        model_version="v1",
        executable_path=wrapper,
        timeout_seconds=0.8,
    )
    t0 = time.monotonic()
    with pytest.raises(seg_runner.SegmentationError, match="timed out"):
        seg_runner.run_segmentation(_make_volume(), cfg)
    elapsed = time.monotonic() - t0
    assert elapsed < 3.0, f"Timeout cleanup took too long: {elapsed:.2f}s"

    child_pid = int(child_pid_file.read_text(encoding="utf-8").strip())
    grand_pid = int(grand_pid_file.read_text(encoding="utf-8").strip())
    assert _wait_pid_dead(child_pid), f"Child PID {child_pid} still alive after timeout!"
    assert _wait_pid_dead(grand_pid), f"Grandchild PID {grand_pid} still alive after timeout!"


def test_win3_large_stdout_stderr_pipes_never_deadlock() -> None:
    cmd = [
        sys.executable,
        "-c",
        (
            "import sys\n"
            "sys.stdout.write('A' * 262144)\n"
            "sys.stdout.flush()\n"
            "sys.stderr.write('B' * 262144)\n"
            "sys.stderr.flush()\n"
        ),
    ]
    rc, out, err = seg_runner._run_managed_subprocess(
        cmd,
        dict(os.environ),
        timeout_seconds=10.0,
        exe_label="python",
    )
    assert rc == 0
    assert out.startswith("A") and err.startswith("B")


def test_win3_windows_taskkill_and_creationflags(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(seg_runner.sys, "platform", "win32")
    captured_popen: dict[str, Any] = {}
    taskkill_calls: list[list[str]] = []

    class _WinProc:
        def __init__(self, cmd: list[str], **kwargs: Any) -> None:
            captured_popen.update(kwargs)
            self.pid = 424242
            self.stdout = io.BytesIO(b"")
            self.stderr = io.BytesIO(b"")
            self.returncode: int | None = None
            self.killed = False

        def poll(self) -> int | None:
            return self.returncode

        def wait(self, timeout: float | None = None) -> int:
            if self.returncode is None:
                raise subprocess.TimeoutExpired(["fake"], timeout or 0.1)
            return self.returncode

        def kill(self) -> None:
            self.killed = True
            self.returncode = 1

    def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        taskkill_calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(seg_runner.subprocess, "Popen", _WinProc)
    monkeypatch.setattr(seg_runner.subprocess, "run", _fake_run)

    polls = 0

    def _cancel_second_poll() -> bool:
        nonlocal polls
        polls += 1
        return polls >= 2

    with pytest.raises(seg_runner.SegmentationCancelled):
        seg_runner._run_managed_subprocess(
            ["nnUNetv2_predict.exe", "-i", "in", "-o", "out"],
            {"PATH": "C:/Windows"},
            timeout_seconds=10.0,
            exe_label="nnUNetv2_predict.exe",
            cancel_requested=_cancel_second_poll,
        )

    assert captured_popen["creationflags"] == seg_runner._WIN_CREATE_NEW_PROCESS_GROUP
    assert taskkill_calls == [["taskkill", "/T", "/F", "/PID", "424242"]]


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process-tree test with executable wrapper")
def test_win3_clinic_case_import_force_kills_stuck_child_on_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    slicer_home = tmp_path / "slicer"
    bin_dir = slicer_home / "bin"
    bin_dir.mkdir(parents=True)
    child_pid_file = tmp_path / "clinic_child.pid"
    grand_pid_file = tmp_path / "clinic_grand.pid"
    _make_posix_exec_script(bin_dir / "python-real", _SPAWN_GRANDCHILD_SCRIPT)

    monkeypatch.setenv("SLICER_HOME", str(slicer_home))
    monkeypatch.setenv("IVN_TEST_CHILD_PID", str(child_pid_file))
    monkeypatch.setenv("IVN_TEST_GRAND_PID", str(grand_pid_file))
    monkeypatch.setenv("IVN_TEST_IGNORE_TERM", "1")
    monkeypatch.setattr(rseg, "_segmentator_paths", lambda _h: {"exe": tmp_path / "e", "results": tmp_path / "r"})

    cancel_flag = Event()

    def _cancel_once_spawned() -> bool:
        if grand_pid_file.is_file() and grand_pid_file.read_text(encoding="utf-8").strip():
            cancel_flag.set()
        return cancel_flag.is_set()

    t0 = time.monotonic()
    with pytest.raises(seg_runner.SegmentationCancelled):
        clinic_mod._run_segmentator("clinic_lower_" + "a" * 32, tmp_path, _cancel_once_spawned)
    elapsed = time.monotonic() - t0
    assert elapsed < 3.5, f"clinic _run_segmentator cancel took {elapsed:.2f}s"

    child_pid = int(child_pid_file.read_text(encoding="utf-8").strip())
    grand_pid = int(grand_pid_file.read_text(encoding="utf-8").strip())
    assert _wait_pid_dead(child_pid), f"Clinic child PID {child_pid} still alive!"
    assert _wait_pid_dead(grand_pid), f"Clinic grandchild PID {grand_pid} still alive!"


def test_win2_subprocess_cuda_oom_retries_once_on_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.test_seg_runner import _write_label_nifti_gz

    vol = _make_volume("IVN-V259-SUBPROC-OOM")
    raw = np.zeros(vol.data.shape, dtype=np.uint8)
    raw[1:3, 1:3, 1:3] = 2
    seen_devices: list[str] = []

    class _OomThenOkProc:
        def __init__(self, cmd: list[str], **kwargs: Any) -> None:
            dev = cmd[cmd.index("-device") + 1]
            seen_devices.append(dev)
            self.pid = 0
            if dev == "cuda":
                self.returncode = 1
                self.stdout = io.BytesIO(b"")
                self.stderr = io.BytesIO(b"torch.cuda.OutOfMemoryError: CUDA out of memory")
            else:
                out_dir = Path(cmd[cmd.index("-o") + 1])
                _write_label_nifti_gz(raw, vol.affine, out_dir / "volume.nii.gz")
                self.returncode = 0
                self.stdout = io.BytesIO(b"ok")
                self.stderr = io.BytesIO(b"")

        def poll(self) -> int:
            return self.returncode

        def wait(self, timeout: float | None = None) -> int:
            return self.returncode

    monkeypatch.setattr(seg_runner.subprocess, "Popen", _OomThenOkProc)
    cfg = seg_runner.SegRunnerConfig(
        device="auto",
        backend="nnunet_cli",
        cache_dir=tmp_path / "cache_subproc_oom",
        model_version="v1",
    )
    res = seg_runner.run_segmentation(vol, cfg, cuda_available=True)
    assert seen_devices == ["cuda", "cpu"]
    assert res.device_used == "cpu"
    assert res.metadata["cuda_oom_fallback"] is True


def test_win3_chairside_panel_daemon_thread_and_about_to_quit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    started = Event()
    saw_cancel = Event()

    def slow_seg(case_key: str, *, seg_home: Path, cancel_requested=None) -> dict[str, Any]:
        started.set()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if cancel_requested and cancel_requested():
                saw_cancel.set()
                raise seg_runner.SegmentationCancelled("Segmentation cancelled")
            time.sleep(0.02)
        return {}

    monkeypatch.setattr(rseg, "run_real_segmentation", slow_seg)

    disconnected: list[Any] = []

    class _FakeSignal:
        def __init__(self) -> None:
            self.cbs: list[Any] = []

        def connect(self, cb: Any) -> None:
            self.cbs.append(cb)

        def disconnect(self, cb: Any) -> None:
            disconnected.append(cb)
            self.cbs.remove(cb)

    fake_app = SimpleNamespace(aboutToQuit=_FakeSignal())

    panel = object.__new__(ChairsidePanel)
    bundle = SimpleNamespace(case_key="real_lower", masks={})
    panel.session = SimpleNamespace(
        demo_bundle=bundle,
        demo_mode=True,
        is_clinic_case=lambda: False,
        is_real_case=lambda: True,
        layers=SimpleNamespace(mode="clinician"),
    )
    panel.shell = SimpleNamespace(
        guide_export_panel=SimpleNamespace(cancel_package=Mock(), _preview_future=None),
        _set_status=Mock(),
    )
    panel._seg_job = None
    panel._seg_thread = None
    panel._seg_timer = Mock()
    panel.refresh = Mock()
    panel._quit_app = fake_app
    panel._quit_cb = panel._on_app_about_to_quit
    fake_app.aboutToQuit.connect(panel._quit_cb)

    panel._segment()
    assert started.wait(timeout=2.0)
    assert panel._seg_thread is not None and panel._seg_thread.daemon is True
    worker_thread = panel._seg_thread

    # Trigger aboutToQuit -> sets cancel flag and waits cleanly without hanging.
    t0 = time.monotonic()
    panel.dispose()
    elapsed = time.monotonic() - t0
    assert saw_cancel.is_set()
    assert not worker_thread.is_alive()
    assert elapsed < 1.5
    assert disconnected == [panel._quit_cb]
    assert panel._quit_app is None


# ---------------------------------------------------------------------------
# WIN-4: UTF-8 BOM tolerance (utf-8-sig read, BOM-free UTF-8 write)
# ---------------------------------------------------------------------------
def test_win4_utf8_bom_json_loaders_and_clean_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bom = "\ufeff"

    # 1. reviewers.json with BOM -> _load_reviewers & _validate_reviewer succeed.
    rev_path = tmp_path / "reviewers.json"
    rev_path.write_text(
        bom + json.dumps({"reviewers": ["BAC-SI-TAI-MAY", "BS-NGUYEN"]}, ensure_ascii=False),
        encoding="utf-8",
    )
    assert rev_path.read_bytes().startswith(b"\xef\xbb\xbf")
    assert "BAC-SI-TAI-MAY" in decision_model._load_reviewers(rev_path)
    assert decision_model._validate_reviewer("BS-NGUYEN", reviewers_path=rev_path) == "BS-NGUYEN"

    # 2. real_case_unlock.local.json with BOM -> load_approved_values loads all 29 thresholds.
    unlock_payload = unlock_data()
    unlock_path = tmp_path / "real_case_unlock.local.json"
    unlock_path.write_text(bom + json.dumps(unlock_payload, ensure_ascii=False), encoding="utf-8")
    approved = ru.load_approved_values(unlock_path, reviewers_path=rev_path)
    assert approved.error == ""
    assert len(approved.values) == 29

    # 3. real_price_list.local.json with BOM -> price_list_status succeeds.
    price_path = tmp_path / "real_price_list.local.json"
    price_payload = {
        "version": "V2-59-TEST",
        "currency": "VND",
        "valid_from": "2026-01-01",
        "valid_to": "2027-12-31",
        "items": {"implant": 15_000_000},
    }
    price_path.write_text(bom + json.dumps(price_payload, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setenv(ru.ENV_PRICE_FILE, str(price_path))
    prices, price_why = ru.price_list_status(today="2026-06-01")
    assert price_why == "" and prices is not None

    # 4. real_setup.read_json & ivn.catalog.load_catalog with BOM -> load cleanly.
    cat_payload = catalog_data()
    cat_path = tmp_path / "real_catalog.local.json"
    cat_path.write_text(bom + json.dumps(cat_payload, ensure_ascii=False), encoding="utf-8")
    assert real_setup.read_json(cat_path)["catalog_version"] == "1"
    assert real_setup.read_json(unlock_path)["preset_source"] == real_setup.APPROVED_SOURCE
    assert catalog.load_catalog_metadata(cat_path)["catalog_version"] == "1"
    assert len(catalog.load_catalog(cat_path)) == 1

    # 5. real_setup.install writes clean UTF-8 WITHOUT BOM.
    out_cat = tmp_path / "out" / "real_catalog.local.json"
    out_unlock = tmp_path / "out" / "real_case_unlock.local.json"
    real_setup.install(catalog=cat_payload, unlock=unlock_payload, catalog_file=out_cat, unlock_file=out_unlock)
    assert not out_cat.read_bytes().startswith(b"\xef\xbb\xbf")
    assert not out_unlock.read_bytes().startswith(b"\xef\xbb\xbf")


# ---------------------------------------------------------------------------
# WIN-5: atomic_replace_with_retry + transactional multi-file rollback
# ---------------------------------------------------------------------------
def test_win5_atomic_replace_retry_winerror_32_and_5_and_fail_fast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert is_retryable_replace_error(_make_winerror(32)) is True
    assert is_retryable_replace_error(_make_winerror(5)) is True
    assert is_retryable_replace_error(OSError(errno.ENOENT, "missing")) is False

    real_replace = os.replace
    attempts = 0
    sleeps: list[float] = []

    def flaky_winerror32(src: Any, dst: Any) -> None:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise _make_winerror(32, "sharing violation")
        real_replace(src, dst)

    src = tmp_path / "new.tmp"
    dst = tmp_path / "target.json"
    src.write_text("v2", encoding="utf-8")
    dst.write_text("v1", encoding="utf-8")
    monkeypatch.setattr(os, "replace", flaky_winerror32)

    atomic_replace_with_retry(src, dst, max_attempts=5, delay_seconds=0.1, sleep_fn=sleeps.append)
    assert attempts == 3
    assert sleeps == [0.1, 0.1]
    assert dst.read_text(encoding="utf-8") == "v2"

    # Non-retryable OSError fails immediately on attempt 1 (zero sleeps).
    non_retry_calls = 0
    sleeps2: list[float] = []

    def fail_enoent(s: Any, d: Any) -> None:
        nonlocal non_retry_calls
        non_retry_calls += 1
        raise OSError(errno.ENOENT, "no such file")

    monkeypatch.setattr(os, "replace", fail_enoent)
    with pytest.raises(OSError):
        atomic_replace_with_retry(tmp_path / "a", tmp_path / "b", sleep_fn=sleeps2.append)
    assert non_retry_calls == 1 and sleeps2 == []


@pytest.mark.parametrize("fail_target", ["seg_meta.json", "manifest.json"])
def test_win5_save_segmentation_rolls_back_existing_valid_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_target: str
) -> None:
    vol = _make_volume()
    bdir = tmp_path / "bundle"
    _make_bundle(bdir, vol)
    monkeypatch.setattr(rseg, "real_bundle_dir", lambda _k: bdir)

    mask_v1 = np.zeros(vol.data.shape, dtype=bool)
    mask_v1[1:3, 1:3, 1:3] = True
    man = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
    ident = rseg._identity(bdir, man)
    meta_v1 = {
        **ident,
        "input_sha256": "1" * 64,
        "source": rseg.SEG_SOURCE_VI,
        "review_status": "draft_ai",
        "model_version": "v1",
        "device_used": "cpu",
    }
    rseg.save_segmentation(bdir, {"mandible": mask_v1}, meta_v1)
    before_loaded = rseg.load_segmentation(bdir)
    assert before_loaded is not None
    assert before_loaded["meta"]["model_version"] == "v1"
    orig_npz_bytes = (bdir / "seg.npz").read_bytes()
    orig_meta_bytes = (bdir / "seg_meta.json").read_bytes()
    orig_man_bytes = (bdir / "manifest.json").read_bytes()

    # Second publish fails permanently with WinError 32 on step 2 or 3.
    real_replace = os.replace
    fail_attempts = 0

    def fail_on_target(src: Any, dst: Any) -> None:
        nonlocal fail_attempts
        if Path(dst).name == fail_target:
            fail_attempts += 1
            raise _make_winerror(32, "sharing violation")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_on_target)
    monkeypatch.setattr("ivn.atomic_io.time.sleep", lambda _s: None)

    mask_v2 = np.zeros(vol.data.shape, dtype=bool)
    mask_v2[0:2, 0:2, 0:2] = True
    meta_v2 = dict(meta_v1, input_sha256="2" * 64, model_version="v2")
    with pytest.raises(PermissionError):
        rseg.save_segmentation(bdir, {"mandible": mask_v2}, meta_v2)

    assert fail_attempts == 5
    # Existing valid v1 bundle must be 100% restored and pass SHA-256 verification!
    assert (bdir / "seg.npz").read_bytes() == orig_npz_bytes
    assert (bdir / "seg_meta.json").read_bytes() == orig_meta_bytes
    assert (bdir / "manifest.json").read_bytes() == orig_man_bytes
    after_loaded = rseg.load_segmentation(bdir)
    assert after_loaded is not None
    assert after_loaded["meta"]["model_version"] == "v1"
    np.testing.assert_array_equal(after_loaded["masks"]["mandible"], mask_v1)


def test_win5_transient_winerror32_succeeds_in_report_pdf_real_setup_and_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_replace = os.replace
    monkeypatch.setattr("ivn.atomic_io.time.sleep", lambda _s: None)

    # 1. report_pdf.render_sections_pdf retries transient WinError 32 -> succeeds!
    pdf_calls = 0

    def flaky_pdf(src: Any, dst: Any) -> None:
        nonlocal pdf_calls
        pdf_calls += 1
        if pdf_calls < 3:
            raise _make_winerror(32, "Acrobat lock")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", flaky_pdf)
    pdf_out = tmp_path / "report.pdf"
    report_pdf.render_sections_pdf([{"title": "T", "items": [{"label": "K", "value": "V"}]}], "IVN-V259", pdf_out)
    assert pdf_calls == 3 and pdf_out.read_bytes().startswith(b"%PDF-")

    # Also verify pure-python PDF writer path retries WinError 32
    pdf_calls_pure = 0

    def flaky_pdf_pure(src: Any, dst: Any) -> None:
        nonlocal pdf_calls_pure
        pdf_calls_pure += 1
        if pdf_calls_pure < 3:
            raise _make_winerror(32, "Edge PDF lock")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", flaky_pdf_pure)
    pdf_out_pure = tmp_path / "report_pure.pdf"
    report_pdf._render_sections_pdf_pure_python(
        [{"title": "T", "items": [{"label": "K", "value": "V"}]}], "IVN-V259", pdf_out_pure
    )
    assert pdf_calls_pure == 3 and pdf_out_pure.read_bytes().startswith(b"%PDF-")

    # 2. real_setup.install retries transient WinError 32 -> succeeds!
    setup_calls = 0

    def flaky_setup(src: Any, dst: Any) -> None:
        nonlocal setup_calls
        setup_calls += 1
        if setup_calls == 1:
            raise _make_winerror(32, "AV scan")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", flaky_setup)
    cat_out = tmp_path / "cfg" / "real_catalog.local.json"
    real_setup.save_catalog(catalog_data(), cat_out)
    assert setup_calls == 2 and cat_out.is_file()

    # 3. session_state.save_session retries transient WinError 32 -> succeeds!
    bdir = tmp_path / "bundle_sess"
    vol = _make_volume("IVN-SESS-V259")
    _make_bundle(bdir, vol)
    sess_file = tmp_path / "case.ivnsess.json"
    state = sess_mod.SessionState(
        case_id=vol.series_uid,
        data_kind=rs.REAL_DATA_KIND,
        bundle_ref="bundle_sess",
        gate=wg.WorkflowGate("mandible"),
        cad=sess_mod.CADState(),
        current_step=1,
    )
    sess_calls = 0

    def flaky_sess(src: Any, dst: Any) -> None:
        nonlocal sess_calls
        sess_calls += 1
        if sess_calls < 3:
            raise _make_winerror(32, "AV lock")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", flaky_sess)
    sess_mod.save_session(sess_file, state)
    assert sess_calls == 3 and sess_file.is_file()
    assert not sess_file.read_bytes().startswith(b"\xef\xbb\xbf")
    # Also verify BOM roundtrip on load_session (WIN-4)
    raw_sess = sess_file.read_text(encoding="utf-8")
    sess_file.write_text("\ufeff" + raw_sess, encoding="utf-8")
    reloaded = sess_mod.load_session(sess_file)
    assert reloaded.case_id == vol.series_uid


# ---------------------------------------------------------------------------
# PHI-1: Error messages redact patient folder paths & stderr paths
# ---------------------------------------------------------------------------
def test_phi1_error_messages_never_leak_patient_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    patient_folder = "BN Nguyễn Thị B - 1985"
    pdir = tmp_path / patient_folder
    pdir.mkdir()

    # 1. real_segmentation.load_segmentation hash mismatch
    vol = _make_volume()
    _make_bundle(pdir, vol)
    man = json.loads((pdir / "manifest.json").read_text(encoding="utf-8"))
    ident = rseg._identity(pdir, man)
    rseg.save_segmentation(
        pdir,
        {"mandible": np.ones(vol.data.shape, dtype=bool)},
        {**ident, "input_sha256": "a" * 64, "source": rseg.SEG_SOURCE_VI, "review_status": "draft_ai", "model_version": "v1"},
    )
    (pdir / "seg.npz").write_bytes(b"corrupted")
    with pytest.raises(rs.RealSampleError, match="sai sha256 ở seg.npz") as err_seg:
        rseg.load_segmentation(pdir)
    assert patient_folder not in str(err_seg.value)
    assert str(tmp_path) not in str(err_seg.value)

    # 2. report_pdf write error redacts parent directory (both matplotlib & pure-python paths)
    monkeypatch.setattr("ivn.atomic_io.time.sleep", lambda _s: None)
    monkeypatch.setattr(os, "replace", Mock(side_effect=_make_winerror(32, f"locked {pdir}/report.pdf")))
    pdf_target = pdir / "report_real_lower_APPROVED_VALUES.pdf"
    for fn in (report_pdf.render_sections_pdf, report_pdf._render_sections_pdf_pure_python):
        with pytest.raises(report_pdf.ReportPDFError) as err_pdf:
            fn([{"title": "T", "items": [{"label": "K", "value": "V"}]}], "IVN-V259", pdf_target)
        msg_pdf = str(err_pdf.value)
        assert "report_real_lower_APPROVED_VALUES.pdf" in msg_pdf
        assert "PermissionError" in msg_pdf
        assert patient_folder not in msg_pdf
        assert str(tmp_path) not in msg_pdf

    # 3. seg_runner subprocess stderr redacts both POSIX and Windows paths
    stderr_payload = (
        f"RuntimeError: cannot read /tmp/{patient_folder}/ivn_seg_xyz/input/volume_0000.nii.gz "
        f"and D:\\Clinic\\{patient_folder}\\Temp\\volume.nii.gz"
    )

    class _ErrProc:
        def __init__(self, cmd: list[str], **kwargs: Any) -> None:
            self.pid = 0
            self.returncode = 1
            self.stdout = io.BytesIO(b"")
            self.stderr = io.BytesIO(stderr_payload.encode("utf-8"))

        def poll(self) -> int:
            return 1

        def wait(self, timeout: float | None = None) -> int:
            return 1

    monkeypatch.setattr(seg_runner.subprocess, "Popen", _ErrProc)
    cfg = seg_runner.SegRunnerConfig(device="cpu", backend="nnunet_cli", cache_dir=tmp_path / "c", model_version="v1")
    with pytest.raises(seg_runner.SegmentationError) as err_run:
        seg_runner.run_segmentation(vol, cfg)
    msg_run = str(err_run.value)
    assert patient_folder not in msg_run
    assert "<redacted_path>" in msg_run


# ---------------------------------------------------------------------------
# WIN-7: clinic_preflight kills Slicer tree on timeout & classifies cleanly
# ---------------------------------------------------------------------------
@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process-tree test with executable wrapper")
def test_win7_clinic_preflight_timeout_kills_tree_and_classifies_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    child_pid_file = tmp_path / "slicer_child.pid"
    grand_pid_file = tmp_path / "slicer_grand.pid"
    fake_slicer = _make_posix_exec_script(tmp_path / "FakeSlicer", _SPAWN_GRANDCHILD_SCRIPT)
    monkeypatch.setenv("IVN_TEST_CHILD_PID", str(child_pid_file))
    monkeypatch.setenv("IVN_TEST_GRAND_PID", str(grand_pid_file))
    monkeypatch.setenv("IVN_TEST_IGNORE_TERM", "1")
    monkeypatch.setattr(preflight_mod, "SLICER_PROBE_TIMEOUT_SECONDS", 0.6)
    monkeypatch.setattr(preflight_mod.launcher, "find_slicer", lambda: fake_slicer)
    monkeypatch.setattr(preflight_mod, "_nvidia_visible", lambda: None)

    rc = preflight_mod.main(["--json"])
    assert rc == 1
    out = capsys.readouterr().out
    report = json.loads(out)
    assert report["ok"] is False
    assert report["probe_status"] == "timeout"
    assert report["slicer_timed_out"] is True
    assert str(tmp_path) not in out

    child_pid = int(child_pid_file.read_text(encoding="utf-8").strip())
    grand_pid = int(grand_pid_file.read_text(encoding="utf-8").strip())
    assert _wait_pid_dead(child_pid), f"Slicer child PID {child_pid} still alive!"
    assert _wait_pid_dead(grand_pid), f"Slicer grandchild PID {grand_pid} still alive!"
