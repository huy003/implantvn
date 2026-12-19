"""Chairside bootstrap helpers. This file can run before Slicer or NumPy is loaded."""
from __future__ import annotations

import argparse
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Mapping, Optional

ROOT = Path(__file__).resolve().parents[4]
BUNDLE_ENV = "IMPLANTVN_DEMO_BUNDLE_DIR"
CASES = ("real_lower", "real_upper")
MODES = ("demo", "audit", "clinic")
MIN_SLICER_VERSION = (5, 8)


def find_slicer(env: Optional[Mapping[str, str]] = None, *, platform=None, home=None,
                applications=None) -> Optional[Path]:
    """Prefer explicit overrides, then the latest numbered Windows installation."""
    env = os.environ if env is None else env
    platform = platform or sys.platform

    def usable(path):
        return path.is_file() and (platform == "win32" or os.access(path, os.X_OK))

    for key in ("IMPLANTVN_SLICER_EXE", "SLICER_EXE"):
        value = env.get(key, "").strip().strip('"')
        if value:
            path = Path(value).expanduser()
            if usable(path):
                return path.resolve()

    if platform == "darwin":
        system_apps = Path(applications) if applications else Path(Path.home().anchor) / "Applications"
        for folder in (system_apps, Path(home or Path.home()) / "Applications"):
            path = folder / "Slicer.app" / "Contents" / "MacOS" / "Slicer"
            if usable(path):
                return path
    if platform == "win32":
        installs = []
        seen_folders = set()
        candidate_roots = []
        for key, subdirs in (
            ("LOCALAPPDATA", ("slicer.org",)),
            ("ProgramFiles", ("slicer.org", "")),
            ("ProgramW6432", ("slicer.org", "")),
        ):
            base = env.get(key) or env.get(key.upper())
            if not base:
                continue
            for sub in subdirs:
                folder = Path(base) / sub if sub else Path(base)
                folder_key = str(folder)
                if folder_key in seen_folders:
                    continue
                seen_folders.add(folder_key)
                candidate_roots.append(folder)
        for folder in candidate_roots:
            for path in folder.glob("Slicer 5.*/Slicer.exe"):
                match = re.fullmatch(
                    r"Slicer (5(?:\.\d+)+)(?:-([0-9A-Za-z][0-9A-Za-z._-]*))?",
                    path.parent.name,
                    re.IGNORECASE,
                )
                if match and usable(path):
                    ver_tuple = tuple(map(int, match[1].split(".")))
                    # Slicer >= 5.8 only (5.6.x / 5.7.x are rejected, same as Launch_ImplantVN.bat).
                    if ver_tuple[:2] < MIN_SLICER_VERSION:
                        continue
                    suffix = match[2] or ""
                    # Stable releases (no suffix) always outrank dated/preview builds, even when the
                    # preview carries a higher version number (5.8.1 beats 5.9.0-2026-01-01).
                    installs.append((((0 if suffix else 1), ver_tuple, suffix), path))
        if installs:
            return max(installs, key=lambda item: item[0])[1]
    return None


# ---------------------------------------------------------------------------
# Bounded process-tree runner (shared by run_release_gate.py / windows_smoke_bundle.py)
# ---------------------------------------------------------------------------
_WIN_CREATE_NEW_PROCESS_GROUP = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
_RUN_TREE_CAPTURE_BYTES = 8 * 1024 * 1024
_RUN_TREE_DRAIN_SECONDS = 5.0


class _BoundedCollector:
    """Keep at most ``cap`` head bytes and ``cap`` tail bytes while always draining the pipe."""

    def __init__(self, cap=_RUN_TREE_CAPTURE_BYTES):
        self.cap = int(cap)
        self.head = bytearray()
        self.tail = bytearray()

    def feed(self, chunk):
        room = self.cap - len(self.head)
        if room > 0:
            self.head += chunk[:room]
            chunk = chunk[room:]
        if chunk:
            self.tail += chunk
            if len(self.tail) > self.cap:
                del self.tail[:-self.cap]

    def text(self, encoding, errors):
        return bytes(self.head + self.tail).decode(encoding, errors=errors)


def _drain(stream, collector):
    try:
        while True:
            reader = getattr(stream, "read1", None) or stream.read
            chunk = reader(65536)
            if not chunk:
                break
            collector.feed(chunk)
    except (OSError, ValueError):
        pass


def _posix_descendants(pid):
    """Best-effort descendant PIDs (catches children that left the process group)."""
    try:
        listing = subprocess.run(["ps", "-A", "-o", "pid=,ppid="], stdout=subprocess.PIPE,
                                 stderr=subprocess.DEVNULL, timeout=5, check=False,
                                 env={**os.environ, "PYTHONUTF8": "1"}).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    children = {}
    for line in listing.decode("ascii", errors="ignore").splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            children.setdefault(int(parts[1]), []).append(int(parts[0]))
    found, stack = [], [int(pid)]
    while stack:
        for child in children.get(stack.pop(), ()):
            if child not in found:
                found.append(child)
                stack.append(child)
    return found


def kill_process_tree(proc, grace_seconds=0.5):
    """Terminate ``proc`` and every descendant (taskkill /T /F on Windows, killpg elsewhere)."""
    pid = getattr(proc, "pid", None)
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return
    if sys.platform == "win32":
        root = os.environ.get("SystemRoot") or os.environ.get("WINDIR") or "C:" + chr(92) + "Windows"
        taskkill = os.path.join(root, "System32", "taskkill.exe")
        if not os.path.isfile(taskkill):
            taskkill = "taskkill"
        try:
            subprocess.run([taskkill, "/T", "/F", "/PID", str(pid)], stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, timeout=10, check=False,
                           env={**os.environ, "PYTHONUTF8": "1"})
        except (OSError, subprocess.SubprocessError):
            pass
        try:
            proc.kill()
        except OSError:
            pass
    else:
        descendants = _posix_descendants(pid)

        def signal_all(sig):
            try:
                if pid != os.getpgrp():
                    os.killpg(pid, sig)  # start_new_session=True made pgid == pid
            except OSError:
                pass
            for target in [pid] + descendants:
                try:
                    os.kill(target, sig)
                except OSError:
                    pass

        signal_all(signal.SIGTERM)
        time.sleep(max(0.0, float(grace_seconds)))
        signal_all(signal.SIGKILL)
    try:
        proc.wait(timeout=5.0)
    except (OSError, subprocess.SubprocessError):
        pass


def run_tree(cmd, *, cwd=None, env=None, timeout, encoding="utf-8", errors="replace", merge_stderr=True):
    """``subprocess.run`` replacement whose timeout can never hang on an inherited pipe.

    The child starts in its own process group/session. When ``timeout`` expires the whole tree is
    killed, stdout (merged with stderr unless ``merge_stderr=False``, which discards stderr) is
    drained under a bounded wait, and
    ``subprocess.TimeoutExpired`` is raised. Returns ``subprocess.CompletedProcess`` otherwise.
    """
    options = {}
    if sys.platform == "win32":
        options["creationflags"] = _WIN_CREATE_NEW_PROCESS_GROUP
    else:
        options["start_new_session"] = True
    child_env = {**(os.environ if env is None else env), "PYTHONUTF8": "1"}
    proc = subprocess.Popen(list(cmd), cwd=None if cwd is None else str(cwd), env=child_env,
                            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT if merge_stderr else subprocess.DEVNULL,
                            shell=False, **options)
    collector = _BoundedCollector()
    reader = threading.Thread(target=_drain, args=(proc.stdout, collector), name="ivn-run-tree", daemon=True)
    reader.start()
    timed_out = False
    try:
        returncode = proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        returncode = None
    except BaseException:
        kill_process_tree(proc)
        raise
    if timed_out or reader.is_alive():
        # Either the deadline passed, or a grandchild still holds the pipe after the launcher exited.
        if not timed_out:
            reader.join(timeout=_RUN_TREE_DRAIN_SECONDS)
        if timed_out or reader.is_alive():
            kill_process_tree(proc)
        reader.join(timeout=_RUN_TREE_DRAIN_SECONDS)
    if not reader.is_alive():
        try:
            proc.stdout.close()
        except OSError:
            pass
    output = collector.text(encoding, errors)
    if timed_out:
        raise subprocess.TimeoutExpired(list(cmd), timeout, output=output)
    return subprocess.CompletedProcess(list(cmd), returncode, output, None)


def bundle_root(root, env, bundle_dir=None):
    """Only auto-select a local demo folder. Actual hashes are checked by the sample loader."""
    configured = bundle_dir or env.get(BUNDLE_ENV, "").strip()
    folder = Path(configured).expanduser() if configured else Path(root) / "outputs" / "demo_bundles"
    if any((folder / key / "manifest.json").is_file() for key in CASES):
        return folder.resolve()
    return None


def build_environment(root=ROOT, env=None, *, bundle_dir=None, platform=None):
    child = dict(os.environ if env is None else env)
    # PYTHONOPTIMIZE strips asserts; PYTHONSTARTUP runs arbitrary code (same as run_release_gate.py).
    isolated = frozenset({
        "PYTHONHOME", "PYTHONPATH", "PYTHONNOUSERSITE",
        "VIRTUAL_ENV", "PYTHONOPTIMIZE", "PYTHONSTARTUP",
    })
    for name in list(child):
        if name.upper() in isolated:
            child.pop(name, None)
    child.update(PYTHONUTF8="1", IMPLANTVN_ROOT=str(Path(root).resolve()), IMPLANTVN_NO_AUTOLOAD="1")
    if (platform or sys.platform) != "win32":
        child.update(LANG="en_US.UTF-8", LC_ALL="en_US.UTF-8")
    folder = bundle_root(root, child, bundle_dir)
    child.pop(BUNDLE_ENV, None)
    if folder:
        child[BUNDLE_ENV] = str(folder)
    return child


def build_command(executable, root=ROOT, *, case=None, mode=None, bundle_dir=None, headless_smoke=False):
    if (case is not None and case not in CASES) or (mode is not None and mode not in MODES):
        raise ValueError("Invalid Chairside case or mode")
    if mode == "clinic" and case is not None:
        raise ValueError("Clinic mode cannot auto-load a demo case")
    root = Path(root).resolve()
    command = [str(executable), "--no-splash", "--no-main-window",
               "--ignore-slicerrc", "--disable-settings",
               "--additional-module-paths", str(root / "slicer" / "ImplantVN"),
               "--python-script", str(root / "scripts" / "launch_implantvn_chairside.py")]
    options = []
    for name, value in (("--case", case), ("--mode", mode), ("--bundle-dir", bundle_dir)):
        if value is not None:
            options.extend([name, str(value)])
    if headless_smoke:
        options.append("--headless-smoke")
    return command + (["--"] + options if options else [])


class SafeParser(argparse.ArgumentParser):
    def error(self, message):
        # argparse normally echoes arbitrary input, including local paths.
        self.exit(2, "Invalid options. Use --help.\n")


def parse_args(argv=None):
    parser = SafeParser(prog="DIBIX Studio Chairside", allow_abbrev=False)
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--mode", choices=MODES, default="demo")
    parser.add_argument("--bundle-dir", type=Path)
    parser.add_argument("--headless-smoke", action="store_true")
    args = sys.argv[1:] if argv is None else argv
    parsed = parser.parse_args(args[1:] if args and args[0] == "--" else args)
    if parsed.mode == "clinic" and parsed.case is not None:
        parser.error("Clinic mode cannot be combined with --case")
    return parsed


def main(argv=None):
    args = parse_args(argv)
    try:
        exe = find_slicer()
        if not exe:
            print("Slicer 5.8+ required. Set IMPLANTVN_SLICER_EXE.", file=sys.stderr)
            return 1
        env = build_environment(bundle_dir=args.bundle_dir)
        if args.bundle_dir:
            if BUNDLE_ENV not in env:
                raise ValueError("Invalid demo folder")
            args.bundle_dir = env[BUNDLE_ENV]
        result = subprocess.run(build_command(exe, **vars(args)), env={**env, "PYTHONUTF8": "1"},
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        if result.returncode == 0:
            return 0
    except (OSError, ValueError, RuntimeError):
        pass
    print("Chairside launch failed. Run clinic_preflight.py.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
