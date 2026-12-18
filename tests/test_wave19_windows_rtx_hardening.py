"""Wave19 Windows RTX 3060/4070 hardening regressions (audit b2fe21b0: P0-1, P1-1, P1-2, P2-1..P2-5).

Tier: synthetic / emulated on POSIX. Windows PowerShell 5.1, cmd.exe, taskkill and NTFS behaviour are
emulated here (documented argv rules, mocked ``os.replace`` WinError 32); the rental-box smoke checklist in
the audit report still has to be run on real Windows hardware.
"""
from __future__ import annotations

import io
import json
import os
import re
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ivn import case_store, mesh_io, seg_runner
from ivn.geom import dicom_write

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
EXT = ROOT / "slicer" / "ImplantVN"
for _p in (str(ROOT), str(EXT), str(SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ImplantVNLib.logic import launcher  # noqa: E402
from ImplantVNLib.logic import mesh_io_step  # noqa: E402
from scripts import run_release_gate as release  # noqa: E402
from scripts import windows_smoke_bundle as smoke  # noqa: E402

PS1 = SCRIPTS / "setup_windows_nnunet_gpu.ps1"
BAT = SCRIPTS / "Launch_ImplantVN.bat"
posix_only = pytest.mark.skipif(sys.platform == "win32", reason="POSIX process-group emulation of taskkill /T")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _ps_text() -> str:
    return PS1.read_bytes().decode("ascii").replace("\r\n", "\n")


def _probe_code() -> str:
    match = re.search(r"\$ProbeCode = @'\n(.*?)\n'@\n", _ps_text(), re.DOTALL)
    assert match, "$ProbeCode must be a literal here-string"
    return match.group(1)


def _msvcrt_argv(cmdline: str) -> list[str]:
    """CommandLineToArgvW / MSVCRT argv rules (what python.exe receives on Windows)."""
    args: list[str] = []
    cur: list[str] = []
    in_q = has = False
    i, n = 0, len(cmdline)
    while i < n:
        c = cmdline[i]
        if c == "\\":
            j = i
            while j < n and cmdline[j] == "\\":
                j += 1
            nb = j - i
            if j < n and cmdline[j] == '"':
                cur.append("\\" * (nb // 2))
                has = True
                if nb % 2:
                    cur.append('"')
                    i = j + 1
                else:
                    i = j
            else:
                cur.append("\\" * nb)
                has = True
                i = j
            continue
        if c == '"':
            in_q = not in_q
            has = True
        elif c in " \t" and not in_q:
            if has:
                args.append("".join(cur))
                cur, has = [], False
        else:
            cur.append(c)
            has = True
        i += 1
    if has:
        args.append("".join(cur))
    return args


def _ps51_native_cmdline(exe: str, *args: str) -> str:
    """Windows PowerShell 5.1: wrap whitespace-containing args in quotes, never escape embedded quotes."""
    parts = [exe]
    for arg in args:
        parts.append('"' + arg + '"' if re.search(r"\s", arg) else arg)
    return " ".join(parts)


def _write_stub_torch(root: Path) -> Path:
    pkg = root / "torch"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text(
        textwrap.dedent(
            """
            import json, os
            __version__ = '2.5.1+cu124'
            _cfg = json.loads(os.environ['IVN_STUB_TORCH'])

            class _Version:
                cuda = '12.4'

            version = _Version()

            class cuda:
                @staticmethod
                def is_available():
                    return bool(_cfg['available'])

                @staticmethod
                def get_arch_list():
                    return list(_cfg['archs'])

                @staticmethod
                def get_device_capability(index=0):
                    return tuple(_cfg['cap'])
            """
        ),
        encoding="utf-8",
    )
    return root


def _run_probe(stub_dir: Path, *, available: bool, cap: tuple[int, int], archs: list[str]) -> dict[str, Any]:
    env = {
        **os.environ,
        "PYTHONPATH": str(stub_dir),
        "IVN_STUB_TORCH": json.dumps({"available": available, "cap": list(cap), "archs": archs}),
        "PYTHONUTF8": "1",
    }
    # Normalise to CRLF-free text exactly like the script does ($ProbeCode.Replace([char]13, '')).
    proc = subprocess.run(
        [sys.executable, "-X", "utf8", "-c", _probe_code()],
        env=env, capture_output=True, text=True, encoding="utf-8", timeout=60, check=False,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


_WIN_ARCHS = ["sm_50", "sm_60", "sm_70", "sm_75", "sm_80", "sm_86", "sm_90"]


# ---------------------------------------------------------------------------
# P0-1 (+P2-5, P2-2): setup_windows_nnunet_gpu.ps1
# ---------------------------------------------------------------------------
def test_p0_1_probe_code_has_zero_double_quotes_and_is_literal_here_string() -> None:
    text = _ps_text()
    assert "$ProbeCode = @'\n" in text and "\n'@\n" in text
    assert '$ProbeCode = @"' not in text
    code = _probe_code()
    assert '"' not in code, "double quotes in $ProbeCode are mangled by Windows PowerShell 5.1 native argv"
    compile(code, "<probe>", "exec")  # still valid Python


def test_p0_1_no_ps1_dash_c_string_contains_embedded_double_quotes() -> None:
    for script in sorted(SCRIPTS.glob("*.ps1")):
        text = script.read_bytes().decode("ascii")
        for match in re.finditer(r'-c\s+"((?:[^"`]|`.)*)"', text):
            payload = match.group(1)
            assert '`"' not in payload and '\\"' not in payload and '""' not in payload, script.name


def test_p0_1_ps51_argv_simulation_old_defect_vs_fix() -> None:
    old_defect = textwrap.dedent(
        """\
        import json
        import torch
        arch_list = list(torch.cuda.get_arch_list()) if hasattr(torch.cuda, "get_arch_list") else []
        print(json.dumps({"a": 1}))
        """
    )
    broken = _msvcrt_argv(_ps51_native_cmdline("python.exe", "-X", "utf8", "-c", old_defect))
    # PS 5.1 never escapes the embedded quotes: python.exe receives a silently corrupted program text.
    assert broken[-1] != old_defect and "get_arch_list)" in broken[-1] and '"' not in broken[-1]
    assert "{a: 1}" in broken[-1], "defect reproduced: json keys lose their quotes (NameError at runtime)"

    payload = _probe_code()  # CR is stripped by the script before the native call
    argv = _msvcrt_argv(_ps51_native_cmdline("python.exe", "-X", "utf8", "-c", payload))
    assert argv == ["python.exe", "-X", "utf8", "-c", payload]


def test_p0_1_probe_failure_is_not_swallowed_and_diagnostic_is_path_free() -> None:
    text = _ps_text()
    invocation = [ln for ln in text.splitlines() if "-c $ProbeCode" in ln]
    assert len(invocation) == 1
    assert "2>$null" not in invocation[0] and "2>&1" in invocation[0]
    assert "$ProbeExit = $LASTEXITCODE" in text
    assert "probe exit=$ProbeExit" in text
    assert "CUDA probe failed (probe exit=" in text
    assert "$ErrorActionPreference = 'Continue'" in text and "finally" in text
    for line in text.splitlines():
        if "probe exit=" in line:
            assert "$VenvPython" not in line and "$SegHome" not in line and "$ProbeOut" not in line


@pytest.mark.parametrize(
    "cap,label",
    [((8, 6), "RTX 3060 sm_86"), ((8, 9), "RTX 4070 sm_89")],
)
def test_p0_1_p2_5_probe_accepts_rtx3060_and_rtx4070(tmp_path: Path, cap: tuple[int, int], label: str) -> None:
    stub = _write_stub_torch(tmp_path / "stub")
    archs = _WIN_ARCHS + (["sm_89"] if cap == (8, 9) else [])
    data = _run_probe(stub, available=True, cap=cap, archs=archs)
    assert data["cuda_available"] is True, label
    assert data["capability"] == list(cap)
    assert data["device_arch"] == f"sm_{cap[0]}{cap[1]}"
    assert data["gpu_arch_supported"] is True, label
    assert data["sm_89_supported"] is (cap == (8, 9)) or "sm_89" in archs  # legacy key preserved
    assert {"torch_version", "cuda_version", "cuda_available", "capability", "sm_89_supported"} <= set(data)


def test_p2_5_probe_fails_closed_on_unsupported_or_missing_arch(tmp_path: Path) -> None:
    stub = _write_stub_torch(tmp_path / "stub")
    # RTX 3060 present but wheel lacks sm_86 -> unsupported (even though sm_89 is in the wheel).
    data = _run_probe(stub, available=True, cap=(8, 6), archs=["sm_75", "sm_80", "sm_89"])
    assert data["gpu_arch_supported"] is False
    # Pascal (sm_61 < 7.5) is rejected even if the wheel carries it.
    data = _run_probe(stub, available=True, cap=(6, 1), archs=["sm_61", "sm_86", "sm_89"])
    assert data["gpu_arch_supported"] is False
    # No CUDA device -> fail closed.
    data = _run_probe(stub, available=False, cap=(8, 9), archs=_WIN_ARCHS + ["sm_89"])
    assert data["cuda_available"] is False and data["gpu_arch_supported"] is False and data["capability"] is None
    text = _ps_text()
    assert "[bool]$Probe.gpu_arch_supported" in text
    assert "CheckSm89Ok" not in text, "gate must no longer hard-code sm_89"
    assert "RTX 3060 sm_86" in text and "sm_89" in text and "torch.cuda.is_available()" in text


def test_p2_2_ps1_walks_seghome_ancestors_for_reparse_points() -> None:
    text = _ps_text()
    assert "function Test-ReparseInChain" in text
    body = text.split("function Test-ReparseInChain", 1)[1].split("function Test-HostPythonCandidate", 1)[0]
    assert "Test-IsReparsePoint $cur" in body and "Split-Path -LiteralPath $cur -Parent" in body
    assert "GetFullPath" in body
    # both the mutating bootstrap and the read-only verification gate on SegHome ancestors
    assert text.count("Test-ReparseInChain $SegHome") == 2
    bootstrap = text.split("if (-not $CheckOnly) {", 1)[1].split("foreach ($dir in", 1)[0]
    assert "Test-ReparseInChain $SegHome" in bootstrap and "exit 1" in bootstrap
    assert "$CheckSegHomeLinkFree -and (Test-Path -LiteralPath $VenvPython" in text
    assert "$CheckSegHomeOk -and $CheckSegHomeLinkFree -and $CheckVenvPythonOk" in text


def test_ps1_and_bat_are_ascii_crlf_without_bom() -> None:
    for path in (PS1, BAT, SCRIPTS / "Launch_DIBIX_Studio.bat", SCRIPTS / "setup_windows.ps1"):
        raw = path.read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf"), path.name
        raw.decode("ascii")
        assert b"\r\n" in raw and raw.replace(b"\r\n", b"").count(b"\n") == 0, path.name
        assert raw.count(b"\r") == raw.count(b"\r\n"), path.name


# ---------------------------------------------------------------------------
# P1-1: process-tree timeouts never hang on a pipe-holding grandchild
# ---------------------------------------------------------------------------
_HUNG_LAUNCHER = r"""#!__PY__ -S
import os, subprocess, sys, time
PID_FILE = __PIDFILE__
child_code = (
    "import os, signal, time\n"
    "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
    "open(PID_FILE, 'a').write('G ' + str(os.getpid()) + '\\n')\n"
    "time.sleep(12)\n"
).replace("PID_FILE", repr(PID_FILE))
subprocess.Popen([sys.executable, '-S', '-c', child_code])  # inherits the stdout pipe
with open(PID_FILE, 'a') as fh:
    fh.write('L ' + str(os.getpid()) + '\n')
print('launcher started', flush=True)
time.sleep(60)
"""


def _make_hung_launcher(tmp_path: Path, name: str = "Slicer") -> tuple[Path, Path]:
    """Launcher that spawns a SIGTERM-ignoring, pipe-holding grandchild sleeping 12 s, then hangs."""
    pid_file = tmp_path / "pids.txt"
    script = tmp_path / name
    script.write_text(
        _HUNG_LAUNCHER.replace("__PY__", sys.executable).replace("__PIDFILE__", repr(str(pid_file))),
        encoding="utf-8",
    )
    script.chmod(0o755)
    return script, pid_file


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    # A zombie still answers kill(0); treat it as dead when `ps` says so.
    state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True, check=False).stdout
    return bool(state.strip()) and not state.strip().startswith("Z")


def _assert_all_dead(pid_file: Path) -> list[int]:
    deadline = time.monotonic() + 5.0
    pids: list[int] = []
    while time.monotonic() < deadline:
        pids = [int(line.split()[1]) for line in pid_file.read_text().splitlines() if line.strip()]
        if len(pids) >= 2 and not any(_alive(p) for p in pids):
            return pids
        time.sleep(0.1)
    survivors = [p for p in pids if _alive(p)]
    for pid in survivors:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
    assert len(pids) >= 2, "launcher and grandchild must both have started"
    assert not survivors, f"surviving PIDs after tree kill: {survivors}"
    return pids


@posix_only
def test_p1_1_run_release_gate_timeout_kills_tree_and_returns_promptly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script, pid_file = _make_hung_launcher(tmp_path)
    monkeypatch.setattr(release, "STEP_TIMEOUT_SECONDS", 3)
    start = time.monotonic()
    try:
        result = release._run("slicer_hung_probe.py", [str(script)], dict(os.environ), ("never",))
    finally:
        elapsed = time.monotonic() - start
    assert result == {"step": "slicer_hung_probe.py", "status": "timeout"}
    assert elapsed < 3 + 3, f"timeout took {elapsed:.1f}s; grandchild (12s) must not hold the gate hostage"
    _assert_all_dead(pid_file)


@posix_only
def test_p1_1_smoke_bundle_slicer_timeout_kills_tree_and_returns_promptly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script, pid_file = _make_hung_launcher(tmp_path)
    monkeypatch.setattr(smoke.launcher, "find_slicer", lambda *a, **k: script)
    monkeypatch.setattr(smoke, "SLICER_SMOKE_TIMEOUT_SECONDS", 3)
    start = time.monotonic()
    report = smoke.check_slicer_studio_smoke(tmp_path, enabled=True, case="real_lower")
    elapsed = time.monotonic() - start
    assert report["status"] == "FAIL" and report["startup_ok"] is False and report["scene_closed_ok"] is False
    assert elapsed < 3 + 3, f"timeout took {elapsed:.1f}s"
    _assert_all_dead(pid_file)


@posix_only
def test_p1_1_smoke_bundle_preflight_timeout_kills_tree_and_returns_promptly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script, pid_file = _make_hung_launcher(tmp_path, name="hung_launcher.py")
    fake_root = tmp_path / "root"
    (fake_root / "scripts").mkdir(parents=True)
    (fake_root / "scripts" / "clinic_preflight.py").write_text(
        f"import os, sys\nos.execv({str(script)!r}, [{str(script)!r}])\n", encoding="utf-8"
    )
    monkeypatch.setattr(smoke, "PREFLIGHT_SUBPROCESS_TIMEOUT_SECONDS", 3)
    start = time.monotonic()
    result = smoke.check_clinic_preflight(fake_root)
    elapsed = time.monotonic() - start
    assert result["status"] == "FAIL"
    assert elapsed < 3 + 3, f"timeout took {elapsed:.1f}s"
    _assert_all_dead(pid_file)


@posix_only
def test_p1_1_run_tree_success_failure_and_stderr_modes(tmp_path: Path) -> None:
    code = "import sys; print('out'); print('err', file=sys.stderr); sys.exit(7)"
    merged = launcher.run_tree([sys.executable, "-c", code], cwd=tmp_path, env=dict(os.environ), timeout=30)
    assert merged.returncode == 7 and "out" in merged.stdout and "err" in merged.stdout
    split = launcher.run_tree([sys.executable, "-c", code], env=dict(os.environ), timeout=30, merge_stderr=False)
    assert split.stdout.strip() == "out"
    big = launcher.run_tree(
        [sys.executable, "-c", "import sys; sys.stdout.write('x' * 3_000_000)"], env=dict(os.environ), timeout=60
    )
    assert big.returncode == 0 and len(big.stdout) == 3_000_000  # pipe drained, no deadlock


def test_p1_1_windows_branch_uses_new_process_group_and_taskkill_tree(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}
    calls: list[list[str]] = []

    class _Proc:
        pid = 31337
        returncode: int | None = None

        def __init__(self, cmd: list[str], **kwargs: Any) -> None:
            captured.update(kwargs)
            self.stdout = io.BytesIO(b"partial")

        def wait(self, timeout: float | None = None) -> int:
            if self.returncode is None and not calls:
                raise subprocess.TimeoutExpired("x", timeout or 0)
            return 1

        def kill(self) -> None:
            self.returncode = 1

    monkeypatch.setattr(launcher.sys, "platform", "win32")
    monkeypatch.setattr(launcher.subprocess, "Popen", _Proc)
    monkeypatch.setattr(
        launcher.subprocess, "run", lambda cmd, **kw: calls.append(list(cmd)) or subprocess.CompletedProcess(cmd, 0)
    )
    with pytest.raises(subprocess.TimeoutExpired):
        launcher.run_tree(["Slicer.exe"], env={}, timeout=0.01)
    assert captured["creationflags"] == launcher._WIN_CREATE_NEW_PROCESS_GROUP
    assert "start_new_session" not in captured
    assert calls and calls[0][1:] == ["/T", "/F", "/PID", "31337"]


def test_p1_1_gate_scripts_no_longer_use_subprocess_run_for_slicer_launches() -> None:
    gate = (SCRIPTS / "run_release_gate.py").read_text(encoding="utf-8")
    body = gate.split("def _run(", 1)[1].split("def _steps(", 1)[0]
    assert "launcher.run_tree(" in body and "subprocess.run(" not in body
    smoke_src = (SCRIPTS / "windows_smoke_bundle.py").read_text(encoding="utf-8")
    for fn in ("def check_clinic_preflight(", "def check_slicer_studio_smoke("):
        seg = smoke_src.split(fn, 1)[1].split("\ndef ", 1)[0]
        assert "launcher.run_tree(" in seg and "subprocess.run(" not in seg, fn


# ---------------------------------------------------------------------------
# P1-2: atomic_replace_with_retry at the core persistence/export sites
# ---------------------------------------------------------------------------
def _flaky_replace(monkeypatch: pytest.MonkeyPatch, failures: int | None) -> list[int]:
    """Fail the first ``failures`` os.replace calls with WinError 32 (None = always fail)."""
    real = os.replace
    calls: list[int] = []

    def flaky(src: Any, dst: Any, *a: Any, **k: Any) -> None:
        calls.append(1)
        if failures is None or len(calls) <= failures:
            exc = PermissionError(13, "The process cannot access the file because it is being used")
            exc.winerror = 32  # type: ignore[attr-defined]
            raise exc
        real(src, dst, *a, **k)

    monkeypatch.setattr(os, "replace", flaky)
    return calls


def _box() -> tuple[np.ndarray, np.ndarray]:
    v = np.array(
        [[0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0], [0, 0, 10], [10, 0, 10], [10, 10, 10], [0, 10, 10]],
        dtype=float,
    )
    f = np.array(
        [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
         [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]],
        dtype=np.int64,
    )
    return v, f


def test_p1_2_case_store_atomic_write_json_retries_and_leaks_no_tmp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "manifest.json"
    calls = _flaky_replace(monkeypatch, 2)
    case_store._atomic_write_json(target, {"ok": 1})
    assert len(calls) == 3 and json.loads(target.read_text(encoding="utf-8")) == {"ok": 1}
    assert [p.name for p in tmp_path.iterdir()] == ["manifest.json"]


def test_p1_2_case_store_unlinks_tmp_when_every_retry_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "manifest.json"
    calls = _flaky_replace(monkeypatch, None)
    with pytest.raises(PermissionError):
        case_store._atomic_write_json(target, {"ok": 1})
    assert len(calls) == 5  # atomic_replace_with_retry default max_attempts
    assert list(tmp_path.iterdir()) == [], "no .manifest.json.tmp.<pid> may leak"


def test_p1_2_case_store_unlinks_tmp_on_write_failure_and_keyboard_interrupt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "manifest.json"

    def boom(src: Any, dst: Any) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(case_store, "atomic_replace_with_retry", boom)
    with pytest.raises(KeyboardInterrupt):
        case_store._atomic_write_json(target, {"ok": 1})
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("ext", [".stl", ".ply", ".obj"])
def test_p1_2_mesh_io_write_mesh_and_stl_retry_transient_winerror_32(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ext: str
) -> None:
    v, f = _box()
    calls = _flaky_replace(monkeypatch, 2)
    out = tmp_path / f"box{ext}"
    assert mesh_io.write_mesh(out, v, f) == 12
    assert len(calls) == 3 and out.is_file() and out.stat().st_size > 0
    assert [p.name for p in tmp_path.iterdir()] == [out.name]


def test_p1_2_mesh_io_write_stl_binary_retry_and_final_failure_is_meshioerror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    v, f = _box()
    calls = _flaky_replace(monkeypatch, 2)
    assert mesh_io.write_stl_binary(tmp_path / "a.stl", v, f) == 12 and len(calls) == 3
    _flaky_replace(monkeypatch, None)
    with pytest.raises(mesh_io.MeshIOError):
        mesh_io.write_stl_binary(tmp_path / "b.stl", v, f)
    assert [p.name for p in tmp_path.iterdir()] == ["a.stl"]


def test_p1_2_dicom_write_retries_transient_winerror_32(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _flaky_replace(monkeypatch, 2)
    path = tmp_path / "ct.dcm"
    frames = np.arange(-8, 8, dtype=np.int16).reshape(1, 4, 4)
    dicom_write.write_multiframe_ct(path, frames, positions=[[0, 0, 0]], pixel_spacing=(0.4, 0.4), slice_thickness=1)
    assert len(calls) == 3 and path.is_file() and path.stat().st_size > 0
    assert [p.name for p in tmp_path.iterdir()] == ["ct.dcm"]


def test_p1_2_mesh_io_step_export_retries_transient_winerror_32(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    v, f = _box()
    publish_calls: list[int] = []
    real_retry = mesh_io_step.atomic_replace_with_retry

    def spy(src: Any, dst: Any, **kw: Any) -> Any:
        publish_calls.append(1)
        return real_retry(src, dst, **kw)

    monkeypatch.setattr(mesh_io_step, "atomic_replace_with_retry", spy)
    for ext in (".stl", ".ply"):
        publish_calls.clear()
        with monkeypatch.context() as m:
            calls = _flaky_replace(m, 2)
            out = tmp_path / f"step{ext}"
            result = mesh_io_step.MeshIOStep().export_mesh(v, f, out, strict=(ext == ".stl"))
        assert result.output_path == out and out.is_file(), ext
        assert len(calls) >= 3 and publish_calls, ext  # transient failures were absorbed by the retry helper
    assert sorted(p.name for p in tmp_path.iterdir()) == ["step.ply", "step.stl"]


def test_p1_2_no_raw_os_replace_left_at_audited_sites() -> None:
    for rel in ("ivn/case_store.py", "ivn/mesh_io.py", "ivn/geom/dicom_write.py",
                "slicer/ImplantVN/ImplantVNLib/logic/mesh_io_step.py"):
        src = (ROOT / rel).read_text(encoding="utf-8")
        code = "\n".join(ln for ln in src.splitlines() if not ln.lstrip().startswith(("#", '"""')) and "``os.replace``" not in ln)
        assert "os.replace(" not in code, rel
        assert "atomic_replace_with_retry" in src, rel


# ---------------------------------------------------------------------------
# P2-1: no console window for external nnU-Net / venv python on Windows
# ---------------------------------------------------------------------------
def test_p2_1_seg_runner_windows_creationflags_include_create_no_window(monkeypatch: pytest.MonkeyPatch) -> None:
    assert seg_runner._WIN_CREATE_NO_WINDOW == 0x08000000
    monkeypatch.setattr(seg_runner.sys, "platform", "win32")
    captured: dict[str, Any] = {}

    class _Proc:
        pid = 4242
        returncode = 0

        def __init__(self, cmd: list[str], **kwargs: Any) -> None:
            captured.update(kwargs)
            self.stdout = io.BytesIO(b"ok")
            self.stderr = io.BytesIO(b"")

        def poll(self) -> int:
            return 0

        def wait(self, timeout: float | None = None) -> int:
            return 0

    monkeypatch.setattr(seg_runner.subprocess, "Popen", _Proc)
    rc, out, _err = seg_runner._run_managed_subprocess(
        ["nnUNetv2_predict.exe"], {"PATH": "C:/Windows"}, timeout_seconds=5.0, exe_label="nnUNetv2_predict.exe"
    )
    assert rc == 0 and out == "ok"
    flags = captured["creationflags"]
    assert flags & 0x08000000, "CREATE_NO_WINDOW missing"
    assert flags & 0x00000200, "CREATE_NEW_PROCESS_GROUP (taskkill /T grouping) missing"
    assert "start_new_session" not in captured


@posix_only
def test_p2_1_posix_path_still_uses_start_new_session_without_creationflags(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}
    real_popen = subprocess.Popen

    def spy(*a: Any, **k: Any) -> Any:
        captured.update(k)
        return real_popen(*a, **k)

    monkeypatch.setattr(seg_runner.subprocess, "Popen", spy)
    monkeypatch.delenv(seg_runner.ENV_IN_ISOLATED_PGROUP, raising=False)
    seg_runner._run_managed_subprocess([sys.executable, "-c", "pass"], dict(os.environ), timeout_seconds=30, exe_label="py")
    assert captured.get("start_new_session") is True and "creationflags" not in captured


# ---------------------------------------------------------------------------
# P2-3: Slicer >= 5.8 only, stable releases outrank previews (launcher.py + .bat)
# ---------------------------------------------------------------------------
def _exe(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    return path


def test_p2_3_find_slicer_rejects_5_6_and_5_7(tmp_path: Path) -> None:
    pf = tmp_path / "PF"
    _exe(pf / "slicer.org" / "Slicer 5.6.2" / "Slicer.exe")
    _exe(pf / "slicer.org" / "Slicer 5.7.0" / "Slicer.exe")
    _exe(pf / "slicer.org" / "Slicer 5.7.1-2024-01-01" / "Slicer.exe")
    assert launcher.find_slicer({"ProgramFiles": str(pf)}, platform="win32") is None
    stable = _exe(pf / "slicer.org" / "Slicer 5.8.1" / "Slicer.exe")
    assert launcher.find_slicer({"ProgramFiles": str(pf)}, platform="win32") == stable


def test_p2_3_find_slicer_prefers_stable_over_newer_preview(tmp_path: Path) -> None:
    la = tmp_path / "LocalAppData"
    pf = tmp_path / "PF"
    preview = _exe(la / "slicer.org" / "Slicer 5.9.0-2026-01-01" / "Slicer.exe")
    stable = _exe(pf / "slicer.org" / "Slicer 5.8.1" / "Slicer.exe")
    env = {"LOCALAPPDATA": str(la), "ProgramFiles": str(pf)}
    assert launcher.find_slicer(env, platform="win32") == stable
    # a preview is still used when no stable >= 5.8 exists
    assert launcher.find_slicer({"LOCALAPPDATA": str(la)}, platform="win32") == preview
    # newer stable beats older stable; older dated preview of the same version loses to the stable build
    newer = _exe(pf / "slicer.org" / "Slicer 5.10.0" / "Slicer.exe")
    assert launcher.find_slicer(env, platform="win32") == newer
    _exe(pf / "slicer.org" / "Slicer 5.10.0-2026-02-02" / "Slicer.exe")
    assert launcher.find_slicer(env, platform="win32") == newer


def test_p2_3_bat_enforces_min_minor_and_stable_first_in_candidate_routine() -> None:
    text = BAT.read_bytes().decode("ascii").replace("\r\n", "\n")
    cand = text.split(":candidate", 1)[1].split(":accept_candidate", 1)[0]
    lines = [ln.strip() for ln in cand.splitlines()]
    i_min = lines.index("if %MINOR% LSS 8 exit /b")
    i_st_lss = lines.index("if %IS_STABLE% LSS %BEST_STABLE% exit /b")
    i_st_gtr = lines.index("if %IS_STABLE% GTR %BEST_STABLE% goto accept_candidate")
    i_minor_cmp = lines.index("if %MINOR% LSS %BEST_MINOR% exit /b")
    assert i_min < i_st_lss < i_st_gtr < i_minor_cmp, "min-version gate, then stable-first, then version compare"
    assert lines.count("if %IS_STABLE% LSS %BEST_STABLE% exit /b") == 1
    assert 'if "%SUFFIX%" LEQ "%BEST_SUFFIX%" exit /b' in lines


def _bat_prefers(names: list[str]) -> str | None:
    """Python model of the batch :candidate ordering (same rules as the .bat, min minor 8, stable first)."""
    best_key, best = None, None
    for name in names:
        m = re.fullmatch(r"Slicer 5\.(\d+)(?:\.(\d+))?(?:\.(\d+))?(?:-([0-9A-Za-z][0-9A-Za-z._-]*))?", name)
        if not m:
            continue
        minor, patch, build = int(m[1]), int(m[2] or 0), int(m[3] or 0)
        suffix = m[4] or ""
        if minor < 8:
            continue
        key = (0 if suffix else 1, minor, patch, build, suffix)
        if best_key is None or key > best_key:
            best_key, best = key, name
    return best


def test_p2_3_bat_model_matches_python_launcher_decisions(tmp_path: Path) -> None:
    scenarios = [
        ["Slicer 5.6.2"],
        ["Slicer 5.6.2", "Slicer 5.8.1", "Slicer 5.9.0-2026-01-01"],
        ["Slicer 5.9.0-2026-01-01"],
        ["Slicer 5.8.1", "Slicer 5.8.1-2025-05-01", "Slicer 5.10.0-2026-01-01"],
        ["Slicer 5.7.9", "Slicer 5.10.1", "Slicer 5.9.9"],
    ]
    for idx, names in enumerate(scenarios):
        pf = tmp_path / f"s{idx}"
        paths = {n: _exe(pf / "slicer.org" / n / "Slicer.exe") for n in names}
        expected = _bat_prefers(names)
        found = launcher.find_slicer({"ProgramFiles": str(pf)}, platform="win32")
        assert found == (paths[expected] if expected else None), names


# ---------------------------------------------------------------------------
# P2-4: --bundle-dir at a drive root must not escape the closing quote
# ---------------------------------------------------------------------------
def test_p2_4_bat_normalizes_drive_root_bundle_dir_to_dot() -> None:
    text = BAT.read_bytes().decode("ascii").replace("\r\n", "\n")
    trim = text.split(":trim_trailing_backslash", 1)[1].split(":validate_safe_token", 1)[0]
    assert 'if "%SAFE_CHECK:~-2%"==":\\" goto drive_root_dot' in trim
    assert ":drive_root_dot" in trim
    assert 'set "SAFE_CHECK=%SAFE_CHECK%."' in trim.split(":drive_root_dot", 1)[1]
    assert trim.split(":drive_root_dot", 1)[1].count("exit /b 0") == 1
    # both --bundle-dir forms trim before assignment, and the launch line keeps its quotes
    assert text.count("call :trim_trailing_backslash") == 2
    assert '--bundle-dir "%ARG_BUNDLE_DIR%" >nul 2>nul' in text


def _model_trim(value: str) -> str:
    """Python model of :trim_trailing_backslash + :drive_root_dot."""
    while value.endswith("\\") and not value.endswith(":\\"):
        value = value[:-1]
    return value + "." if value.endswith(":\\") else value


def test_p2_4_drive_root_argv_defect_and_fix_under_msvcrt_rules() -> None:
    broken = _msvcrt_argv('Slicer.exe --bundle-dir "X:\\" --next')
    assert broken == ["Slicer.exe", "--bundle-dir", 'X:" --next'], "defect: closing quote escaped"
    fixed_value = _model_trim("X:\\")
    assert fixed_value == "X:\\."
    assert _msvcrt_argv(f'Slicer.exe --bundle-dir "{fixed_value}" --next') == [
        "Slicer.exe", "--bundle-dir", "X:\\.", "--next"
    ]
    assert _model_trim("X:\\\\\\") == "X:\\."
    assert _model_trim("D:\\bundles\\") == "D:\\bundles"
    assert str(Path("X:\\.")) in ("X:\\.", "X:\\")  # Path normalisation is harmless for the Python side
