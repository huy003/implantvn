"""Run the ImplantVN test suite in a temporary Python 3.9 + numpy 1.26.4 environment.

Simulates 3D Slicer 5.8's bundled Python (3.9.10 + numpy 1.26.4) on both macOS
and Windows without modifying the workspace or main ``.venv``.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

PY39_PACKAGES: Tuple[str, ...] = (
    "numpy==1.26.4",
    "scipy<1.14",
    "pydicom<3.1",
    "matplotlib<3.10",
    "pytest>=7.4",
)

DEFAULT_TEST_TARGETS: Tuple[str, ...] = (
    "tests",
    str(Path("slicer") / "ImplantVN" / "tests"),
)


def _venv_python(venv_dir: Path) -> Path:
    """Return the Python executable path inside *venv_dir* for the current OS."""
    if sys.platform == "win32" or os.name == "nt":
        return venv_dir / "Scripts" / "python.exe"
    candidate = venv_dir / "bin" / "python"
    if candidate.exists():
        return candidate
    alt = venv_dir / "bin" / "python3"
    return alt if alt.exists() else candidate


def _run(
    cmd: Sequence[str],
    *,
    cwd: Optional[Path] = None,
    env: Optional[Dict[str, str]] = None,
    capture_output: bool = False,
) -> subprocess.CompletedProcess:
    """Run a command with ``shell=False``."""
    return subprocess.run(
        list(cmd),
        cwd=str(cwd) if cwd is not None else None,
        env={**(os.environ if env is None else env), "PYTHONUTF8": "1"},
        shell=False,
        check=False,
        text=True,
        encoding="utf-8" if capture_output else None,
        capture_output=capture_output,
    )


def _find_stdlib_py39() -> Optional[List[str]]:
    """Locate a Python 3.9 interpreter command prefix if installed locally."""
    py39 = shutil.which("python3.9")
    if py39:
        return [py39]

    if sys.platform == "win32":
        py_launcher = shutil.which("py")
        if py_launcher:
            probe = _run([py_launcher, "-3.9", "--version"], capture_output=True)
            if probe.returncode == 0:
                return [py_launcher, "-3.9"]

    if sys.version_info[:2] == (3, 9):
        return [sys.executable]

    return None


def _create_and_populate_venv(venv_dir: Path) -> Tuple[Optional[Path], Optional[str]]:
    """Create a Python 3.9 venv at *venv_dir* and install ``PY39_PACKAGES``.

    Returns ``(venv_python, error_message)``.
    """
    uv_exe = shutil.which("uv")
    if uv_exe:
        print(f"Using uv: {uv_exe}")
        create_res = _run([uv_exe, "venv", "--python", "3.9", str(venv_dir)])
        if create_res.returncode == 0:
            venv_py = _venv_python(venv_dir)
            if not venv_py.exists():
                return None, f"uv created venv at {venv_dir}, but Python executable was not found at {venv_py}"
            install_cmd = [
                uv_exe,
                "pip",
                "install",
                "--python",
                str(venv_py),
                *PY39_PACKAGES,
            ]
            install_res = _run(install_cmd)
            if install_res.returncode != 0:
                return None, f"uv pip install failed with exit code {install_res.returncode}"
            return venv_py, None
        print(
            f"Warning: `uv venv --python 3.9` failed (exit {create_res.returncode}); "
            "falling back to local Python 3.9.",
            file=sys.stderr,
        )

    py39_cmd = _find_stdlib_py39()
    if py39_cmd is not None:
        print(f"Using Python 3.9 interpreter: {' '.join(py39_cmd)}")
        create_res = _run([*py39_cmd, "-m", "venv", str(venv_dir)])
        if create_res.returncode != 0:
            return None, f"Failed to create venv with {' '.join(py39_cmd)} (exit {create_res.returncode})"
        venv_py = _venv_python(venv_dir)
        if not venv_py.exists():
            return None, f"venv created at {venv_dir}, but Python executable was not found at {venv_py}"
        install_res = _run([str(venv_py), "-m", "pip", "install", "--upgrade", "pip"])
        if install_res.returncode != 0:
            print("Warning: pip upgrade failed; continuing with existing pip.", file=sys.stderr)
        pkg_res = _run([str(venv_py), "-m", "pip", "install", *PY39_PACKAGES])
        if pkg_res.returncode != 0:
            return None, f"pip install failed with exit code {pkg_res.returncode}"
        return venv_py, None

    return None, (
        "No Python 3.9 interpreter or working `uv` tool found.\n"
        "Install `uv` (https://docs.astral.sh/uv/) or Python 3.9 (`python3.9` on macOS/Linux, "
        "`py -3.9` on Windows) and re-run this script."
    )


def _print_env_versions(venv_py: Path) -> int:
    """Print exact Python and package versions installed in *venv_py*."""
    ver_res = _run([str(venv_py), "--version"], capture_output=True)
    if ver_res.returncode != 0:
        print(ver_res.stderr, file=sys.stderr)
        return ver_res.returncode
    py_version = (ver_res.stdout or ver_res.stderr).strip()
    print(f"Resolved Python: {py_version}")

    probe_code = (
        "import sys; "
        "import numpy, scipy, pydicom, matplotlib, pytest; "
        "print(f'python={sys.version.split()[0]}'); "
        "print(f'numpy={numpy.__version__}'); "
        "print(f'scipy={scipy.__version__}'); "
        "print(f'pydicom={pydicom.__version__}'); "
        "print(f'matplotlib={matplotlib.__version__}'); "
        "print(f'pytest={pytest.__version__}')"
    )
    pkg_res = _run([str(venv_py), "-c", probe_code])
    return pkg_res.returncode


def _run_in_venv(venv_dir: Path, repo_root: Path, pytest_args: Sequence[str]) -> int:
    """Provision *venv_dir* if needed, print versions, and run pytest."""
    venv_py, err = _create_and_populate_venv(venv_dir)
    if venv_py is None:
        print(f"error: {err}", file=sys.stderr)
        return 2

    if _print_env_versions(venv_py) != 0:
        print("error: failed to verify installed Python 3.9 packages", file=sys.stderr)
        return 2

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root)

    cmd = [str(venv_py), "-m", "pytest", *pytest_args]
    print(f"Running: {' '.join(cmd)} (cwd={repo_root})")
    res = _run(cmd, cwd=repo_root, env=env)
    return res.returncode


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Run ImplantVN pytest suite inside a Python 3.9 + numpy 1.26.4 "
            "virtual environment simulating 3D Slicer 5.8."
        )
    )
    parser.add_argument(
        "--venv-dir",
        type=Path,
        default=None,
        help="Optional directory for the Python 3.9 virtual environment (preserved if specified).",
    )
    parser.add_argument(
        "--keep-venv",
        action="store_true",
        help="Keep the temporary virtual environment after tests finish.",
    )
    parser.add_argument(
        "pytest_args",
        nargs="*",
        help="Optional arguments passed to `pytest` (default: -q tests slicer/ImplantVN/tests).",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    repo_root = Path(__file__).resolve().parent.parent
    pytest_args: Tuple[str, ...] = (
        tuple(args.pytest_args) if args.pytest_args else ("-q", *DEFAULT_TEST_TARGETS)
    )

    if args.venv_dir is not None:
        venv_dir = args.venv_dir.expanduser().resolve()
        venv_dir.parent.mkdir(parents=True, exist_ok=True)
        print(f"Using specified venv directory: {venv_dir}")
        return _run_in_venv(venv_dir, repo_root, pytest_args)

    if args.keep_venv:
        venv_dir = Path(tempfile.mkdtemp(prefix="implantvn_py39_"))
        print(f"Keeping temporary venv directory: {venv_dir}")
        return _run_in_venv(venv_dir, repo_root, pytest_args)

    with tempfile.TemporaryDirectory(prefix="implantvn_py39_") as tmp_dir:
        venv_dir = Path(tmp_dir) / "venv"
        return _run_in_venv(venv_dir, repo_root, pytest_args)


if __name__ == "__main__":
    raise SystemExit(main())
