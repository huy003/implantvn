"""Chairside bootstrap helpers. This file can run before Slicer or NumPy is loaded."""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Mapping, Optional

ROOT = Path(__file__).resolve().parents[4]
BUNDLE_ENV = "IMPLANTVN_DEMO_BUNDLE_DIR"
CASES = ("real_lower", "real_upper")
MODES = ("demo", "audit")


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
                    suffix = match[2] or ""
                    # Prefer stable releases (no suffix) over dated/preview builds at the same version.
                    installs.append(((ver_tuple, 1 if not suffix else 0, suffix), path))
        if installs:
            return max(installs, key=lambda item: item[0])[1]
    return None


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
    root = Path(root).resolve()
    command = [str(executable), "--no-splash", "--no-main-window",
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
    return parser.parse_args(args[1:] if args and args[0] == "--" else args)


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
