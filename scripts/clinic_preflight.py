"""Read-only Chairside checks. Only fixed status fields leave the Slicer process."""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
from pathlib import Path

ROOT = Path(globals().get("__file__", sys.argv[0])).resolve().parents[1]
EXTENSION = ROOT / "slicer" / "ImplantVN"
sys.path.insert(0, str(EXTENSION / "ImplantVNLib" / "logic"))
import launcher  # noqa: E402
sys.path.pop(0)

_MARKER = "IVN_PREFLIGHT "
_BOOL_FIELDS = ("runtime_ok", "utf8_ok", "dental_segmentator", "local_predictor")
_BUNDLE_STATES = ("missing", "invalid", "no_masks", "ready")
_DEVICES = ("cpu", "cuda", "mps")
_PROBE_STATUSES = ("ok", "timeout", "error", "not_found")
SLICER_PROBE_TIMEOUT_SECONDS = 300
MIN_DISK_FREE_GIB = 5.0
_WIN_CREATE_NEW_PROCESS_GROUP = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)


def _bundle_state(folder):
    """Hash only the fixed demo files. Never parse case metadata or scan the clinic folder."""
    from ImplantVNLib.logic.real_sample import BUNDLE_FORMAT, _sha256
    from ImplantVNLib.logic.real_segmentation import SEG_FILES

    manifest = folder / "manifest.json"
    if not manifest.is_file():
        return "missing"
    try:
        info = json.loads(manifest.read_text(encoding="utf-8"))
        if info["format"] != BUNDLE_FORMAT:
            return "invalid"
        for name in ("arrays.npz", "meta.json", *SEG_FILES):
            if name in SEG_FILES and not (folder / name).is_file():
                return "no_masks"
            if not (folder / name).is_file() or _sha256(folder / name) != info["sha256"][name]:
                return "invalid"
    except (OSError, TypeError, ValueError, KeyError):
        return "invalid"
    return "ready"


def _runtime_probe():
    sys.path[:0] = [str(ROOT), str(EXTENSION)]
    import ivn
    import slicer
    from ImplantVNLib.logic.env_check import run_env_check
    from ImplantVNLib.logic.real_segmentation import SEG_DATASET, SegmentationUnavailable, _segmentator_paths
    from ivn.seg_runner import SegmentationError, get_configured_device, resolve_device

    check = run_env_check(ROOT)
    module = getattr(slicer.modules, "implantvn", None)
    right_build = (module is not None and Path(module.path).resolve().parent == EXTENSION
                   and Path(ivn.__file__).resolve().parents[1] == ROOT)
    exe_path = None
    try:
        home = Path(os.environ.get("IVN_SEG_HOME") or Path.home() / "ImplantVN_seg")
        paths = _segmentator_paths(home)
        exe_path = paths["exe"]
        model = paths["results"] / SEG_DATASET
        predictor = any(model.rglob("checkpoint_final.pth"))
    except (SegmentationUnavailable, OSError):
        predictor = False
    try:
        seg_device = resolve_device(get_configured_device(), executable_path=exe_path)
    except (SegmentationError, OSError):
        seg_device = "unknown"
    folder = launcher.bundle_root(ROOT, os.environ)
    return {
        "runtime_ok": check.ok and check.slicer_present and right_build,
        "slicer_version": check.slicer_version,
        "utf8_ok": check.utf8_ok and sys.getfilesystemencoding().lower() == "utf-8"
                   and os.environ.get("PYTHONUTF8") == "1",
        "dental_segmentator": check.dental_segmentator_available,
        "local_predictor": predictor,
        "device": check.device,
        "seg_device": seg_device,
        "bundles": {key: _bundle_state(folder / key) if folder else "missing" for key in launcher.CASES},
    }


def _safe_fields(data):
    """Discard logs, report paths, exception details, GPU names and unknown fields."""
    version = str(data.get("slicer_version"))
    fields = {name: data.get(name) is True for name in _BOOL_FIELDS}
    fields["slicer_version"] = version if re.fullmatch(r"\d{1,2}\.\d{1,2}\.\d{1,3}", version) else None
    fields["device"] = data.get("device") if data.get("device") in _DEVICES else "unknown"
    fields["seg_device"] = data.get("seg_device") if data.get("seg_device") in _DEVICES else "unknown"
    states = data.get("bundles")
    states = states if isinstance(states, dict) else {}
    fields["bundles"] = {key: states.get(key) if states.get(key) in _BUNDLE_STATES else "unknown"
                         for key in launcher.CASES}
    return fields


def _drain_stream(stream, bucket, *, head_bytes=16384, tail_bytes=65536, marker_lines=None):
    """Drain *stream* to EOF keeping head+tail bytes and capturing _MARKER lines live."""
    if stream is None:
        return
    head = bytearray()
    tail = bytearray()
    dropped = False
    marker_bytes = _MARKER.encode("utf-8") if marker_lines is not None else None
    pending = b""
    try:
        while True:
            chunk = stream.read(4096)
            if not chunk:
                break
            raw = chunk.encode("utf-8", errors="replace") if isinstance(chunk, str) else bytes(chunk)
            if marker_bytes is not None:
                data = pending + raw
                lines = data.splitlines(keepends=True)
                if lines and not lines[-1].endswith((b"\n", b"\r")):
                    pending = lines.pop()
                    if len(pending) > 65536:
                        pending = pending[-65536:]
                else:
                    pending = b""
                for raw_line in lines:
                    stripped = raw_line.rstrip(b"\r\n")
                    if stripped.startswith(marker_bytes):
                        marker_lines.append(stripped.decode("utf-8", errors="replace"))
            if len(head) < head_bytes:
                need = head_bytes - len(head)
                head.extend(raw[:need])
                rest = raw[need:]
            else:
                rest = raw
            if rest and tail_bytes > 0:
                if len(rest) >= tail_bytes:
                    if tail or len(rest) > tail_bytes:
                        dropped = True
                    tail = bytearray(rest[-tail_bytes:])
                else:
                    tail.extend(rest)
                    if len(tail) > tail_bytes:
                        dropped = True
                        del tail[:-tail_bytes]
            elif rest:
                dropped = True
        if marker_bytes is not None and pending:
            stripped = pending.rstrip(b"\r\n")
            if stripped.startswith(marker_bytes):
                marker_lines.append(stripped.decode("utf-8", errors="replace"))
    except (OSError, ValueError):
        pass
    finally:
        if head:
            bucket.append(bytes(head))
        if dropped and tail:
            bucket.append(b"\n")
        if tail:
            bucket.append(bytes(tail))
        try:
            stream.close()
        except OSError:
            pass


_UTF8_REEXEC_ENV = "_IVN_UTF8_REEXEC"


def _resolve_taskkill_exe():
    """Prefer canonical System32\\taskkill.exe on Windows; fall back to 'taskkill' when absent."""
    default_root = "C:" + os.sep + "Windows" if os.sep == "\\" else "C:" + "\\" + "Windows"
    system_root = (os.environ.get("SystemRoot") or os.environ.get("WINDIR") or "").strip() or default_root
    candidate = os.path.join(system_root, "System32", "taskkill.exe")
    if os.path.isfile(candidate):
        return candidate
    return "taskkill"


def _ensure_utf8_mode():
    """Re-exec under ``-X utf8`` with ``PYTHONUTF8=1`` when launched directly without UTF-8 mode."""
    if bool(getattr(sys.flags, "utf8_mode", 0)) or os.environ.get(_UTF8_REEXEC_ENV) == "1":
        return None
    if not sys.executable or not sys.argv:
        return None
    proc = subprocess.run(
        [sys.executable, "-X", "utf8", *sys.argv],
        env={**os.environ, "_IVN_UTF8_REEXEC": "1", "PYTHONUTF8": "1"},
        check=False,
    )
    return int(proc.returncode)


def _kill_process_tree(proc):
    """Terminate Slicer launcher and any child SlicerApp-real process tree cleanly."""
    pid = getattr(proc, "pid", None)
    valid_pid = isinstance(pid, int) and not isinstance(pid, bool) and pid > 0
    if sys.platform == "win32":
        if valid_pid:
            try:
                subprocess.run(
                    [_resolve_taskkill_exe(), "/T", "/F", "/PID", str(pid)],
                    env={**os.environ, "PYTHONUTF8": "1"},
                    shell=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=10,
                    check=False,
                )
            except (OSError, subprocess.SubprocessError):
                pass
        try:
            proc.kill()
        except OSError:
            pass
    else:
        pgid = None
        if valid_pid:
            try:
                pgid = os.getpgid(pid)
            except OSError:
                pgid = None
        own_pgrp = None
        try:
            own_pgrp = os.getpgrp()
        except OSError:
            own_pgrp = None
        if pgid is not None and pgid > 0 and pgid != own_pgrp:
            try:
                os.killpg(pgid, signal.SIGTERM)
            except OSError:
                pass
            try:
                proc.wait(timeout=0.5)
            except (OSError, subprocess.SubprocessError):
                pass
            try:
                os.killpg(pgid, signal.SIGKILL)
            except OSError:
                pass
        else:
            try:
                proc.terminate()
            except OSError:
                pass
            try:
                proc.wait(timeout=0.5)
            except (OSError, subprocess.SubprocessError):
                pass
            try:
                proc.kill()
            except OSError:
                pass
    try:
        proc.wait(timeout=5)
    except (OSError, subprocess.SubprocessError):
        pass


def _query_slicer(exe, env, *, timeout=None):
    limit = SLICER_PROBE_TIMEOUT_SECONDS if timeout is None else timeout
    command = [str(exe), "--no-splash", "--no-main-window", "--additional-module-paths", str(EXTENSION),
               "--python-script", str(ROOT / "scripts" / "clinic_preflight.py"), "--", "--probe"]
    extra_popen = {}
    if sys.platform == "win32":
        extra_popen["creationflags"] = _WIN_CREATE_NEW_PROCESS_GROUP
    else:
        extra_popen["start_new_session"] = True
    proc = subprocess.Popen(
        command,
        env={**env, "PYTHONUTF8": "1"},
        shell=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        **extra_popen,
    )
    out_chunks = []
    err_chunks = []
    marker_lines = []
    t_out = threading.Thread(
        target=_drain_stream,
        args=(getattr(proc, "stdout", None), out_chunks),
        kwargs={"marker_lines": marker_lines},
        daemon=True,
    )
    t_err = threading.Thread(target=_drain_stream, args=(getattr(proc, "stderr", None), err_chunks), daemon=True)
    t_out.start()
    t_err.start()
    try:
        rc = proc.wait(timeout=limit)
    except subprocess.TimeoutExpired:
        _kill_process_tree(proc)
        raise
    except BaseException:
        if proc.poll() is None:
            _kill_process_tree(proc)
        raise
    finally:
        t_out.join(timeout=1.0)
        t_err.join(timeout=1.0)
        for stream in (getattr(proc, "stdout", None), getattr(proc, "stderr", None)):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass
    if rc != 0:
        raise subprocess.CalledProcessError(rc, command)
    for line in marker_lines:
        data = json.loads(line[len(_MARKER):])
        if isinstance(data, dict):
            return data
    stdout_text = b"".join(out_chunks).decode("utf-8", errors="replace")
    for line in stdout_text.splitlines():
        if line.startswith(_MARKER):
            data = json.loads(line[len(_MARKER):])
            if isinstance(data, dict):
                return data
    return {}


def _nvidia_visible():
    """Probe the driver independently of PyTorch. Do not collect device names or identifiers."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        result = subprocess.run([exe, "--query-gpu=index", "--format=csv,noheader"],
                                env={**os.environ, "PYTHONUTF8": "1"}, capture_output=True, timeout=10)
        return result.returncode == 0 and any(line.strip().isdigit() for line in result.stdout.splitlines())
    except (OSError, subprocess.SubprocessError):
        return None


def _validate_min_free_gib(value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("min_free_gib must be a positive finite number")
    threshold = float(value)
    if not math.isfinite(threshold) or threshold <= 0.0:
        raise ValueError("min_free_gib must be a positive finite number")
    return threshold


def _parse_min_free_gib_arg(raw: str) -> float:
    try:
        return _validate_min_free_gib(float(raw))
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError("min-free-gib must be a positive finite number") from exc


def preflight(bundle_dir=None, *, min_free_gib=MIN_DISK_FREE_GIB):
    threshold = _validate_min_free_gib(min_free_gib)
    system = {"darwin": "macOS", "win32": "Windows"}.get(sys.platform, "Other")
    exe, folder, free, free_raw, data = None, None, None, None, {}
    probe_status = "not_found"
    try:
        exe = launcher.find_slicer()
        env = launcher.build_environment(ROOT, bundle_dir=bundle_dir)
        folder = env.get(launcher.BUNDLE_ENV)
        free_raw = shutil.disk_usage(folder or ROOT).free / 2**30
        free = round(free_raw, 1)
        if exe:
            data = _query_slicer(exe, env)
            probe_status = "ok"
    except subprocess.TimeoutExpired:
        probe_status = "timeout"
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError):
        probe_status = "error"
    report = _safe_fields(data)
    version = report["slicer_version"]
    supported = bool(version and tuple(map(int, version.split("."))) >= (5, 8))
    disk_ok = free_raw is not None and math.isfinite(free_raw) and free_raw >= threshold
    ok = supported and report["runtime_ok"] and report["utf8_ok"] and disk_ok
    if not folder:
        report["bundles"] = dict.fromkeys(launcher.CASES, "missing")
    if probe_status not in _PROBE_STATUSES:
        probe_status = "error"
    report.update(platform=system, slicer_found=bool(exe), disk_free_gib=free,
                  disk_ok=disk_ok, min_disk_free_gib=threshold,
                  bundle_dir_found=bool(folder), ok=ok, nvidia_visible=_nvidia_visible(),
                  probe_status=probe_status, slicer_timed_out=(probe_status == "timeout"),
                  offline_ready=ok and all(state == "ready" for state in report["bundles"].values()))
    return report


def main(argv=None):
    parser = launcher.SafeParser(prog="clinic_preflight.py")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--bundle-dir", type=Path)
    parser.add_argument("--min-free-gib", type=_parse_min_free_gib_arg, default=MIN_DISK_FREE_GIB)
    args = parser.parse_args(argv)
    if args.min_free_gib != MIN_DISK_FREE_GIB:
        report = preflight(args.bundle_dir, min_free_gib=args.min_free_gib)
    else:
        report = preflight(args.bundle_dir)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    else:
        status_label = "OK" if report["ok"] else ("BLOCKED (timeout)" if report["slicer_timed_out"] else "BLOCKED")
        print("DIBIX Studio Chairside", report["platform"], status_label)
        print("Slicer", report["slicer_version"] or "unavailable", "| UTF-8", report["utf8_ok"],
              "| Free GiB", report["disk_free_gib"])
        print("DentalSegmentator", report["dental_segmentator"], "| Local predictor", report["local_predictor"])
        print("GPU/CPU (Slicer)", report["device"], "| Seg device", report["seg_device"],
              "| NVIDIA driver sees GPU",
              report["nvidia_visible"] if report["nvidia_visible"] is not None else "unknown")
        print("Offline demos", "OK" if report["offline_ready"] else "INCOMPLETE")
        for key, state in report["bundles"].items():
            print(" ", key, state)
        if report["slicer_timed_out"]:
            print("Slicer probe timed out (cold start or antivirus scan). Retry clinic_preflight.py.")
        elif not report["ok"]:
            print("Check IMPLANTVN_SLICER_EXE (Slicer 5.8+), UTF-8 and disk space.")
        if not report["offline_ready"]:
            print("Check IMPLANTVN_DEMO_BUNDLE_DIR and cached masks.")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    if "--probe" in sys.argv[1:] and hasattr(sys.modules.get("slicer"), "mrmlScene"):
        import slicer

        try:
            print(_MARKER + json.dumps(_safe_fields(_runtime_probe()), ensure_ascii=False, allow_nan=False), flush=True)
        except Exception:
            slicer.util.exit(1)
        else:
            slicer.util.exit(0)
    else:
        reexec_code = _ensure_utf8_mode()
        if reexec_code is not None:
            raise SystemExit(reexec_code)
        raise SystemExit(main())
