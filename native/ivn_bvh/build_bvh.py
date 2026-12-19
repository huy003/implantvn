"""Cross-platform builder for the zero-dependency C++17 ivn_bvh shared library.

Builds a standalone shared library with zero external dependencies:
  - macOS (arm64, x86_64, or universal arm64+x86_64 via lipo) using clang++/g++
  - Windows (x64 DLL) using MSVC cl.exe or MinGW g++
  - Linux (.so) using g++/clang++

Compiles with FMA contraction disabled (-ffp-contract=off / /fp:precise) so
floating-point results stay consistent across arm64, x86_64, Windows, and Python.
By default, output is placed in the system temp directory so the git working
tree remains free of compiled binaries.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
from typing import List, Optional, Sequence, Union

__all__ = ["BVHBuildError", "default_library_filename", "build_bvh"]

_SUPPORTED_ARCHES = ("native", "arm64", "x86_64", "universal")


class BVHBuildError(RuntimeError):
    """Raised when no suitable C++17 compiler is available or compilation fails."""


def default_library_filename() -> str:
    if sys.platform == "darwin":
        return "libivn_bvh.dylib"
    if sys.platform == "win32":
        return "ivn_bvh.dll"
    return "libivn_bvh.so"


def _run_cmd(cmd: Sequence[str], *, cwd: Optional[Path] = None) -> None:
    try:
        proc = subprocess.run(
            list(cmd),
            cwd=str(cwd) if cwd is not None else None,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except OSError as exc:
        raise BVHBuildError(f"Failed to invoke command {cmd[0]!r}: {exc}") from exc
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise BVHBuildError(
            f"Build command failed (exit {proc.returncode}): {' '.join(cmd)}\n{detail}"
        )


def _probe_target_machine(cxx: str) -> str:
    try:
        proc = subprocess.run(
            [cxx, "-dumpmachine"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except OSError:
        return ""
    if proc.returncode != 0:
        return ""
    return (proc.stdout or "").strip().lower()


def _macos_arch_flags(arch: str) -> str:
    if arch == "native":
        mach = platform.machine().lower()
        if mach in ("arm64", "aarch64"):
            return "arm64"
        if mach in ("x86_64", "amd64"):
            return "x86_64"
        raise BVHBuildError(f"Unsupported macOS machine architecture: {mach!r}")
    if arch in ("arm64", "x86_64"):
        return arch
    raise BVHBuildError(f"Unsupported macOS arch option: {arch!r}")


def _build_macos(source: Path, output: Path, arch: str) -> Path:
    cxx = shutil.which("clang++") or shutil.which("g++")
    if cxx is None:
        raise BVHBuildError("No C++17 compiler found (expected clang++ or g++ on macOS).")

    base_flags = [
        cxx,
        "-std=c++17",
        "-O3",
        "-DNDEBUG",
        "-ffp-contract=off",
        "-fPIC",
        "-dynamiclib",
        "-fvisibility=hidden",
        "-mmacosx-version-min=11.0",
        "-Wall",
        "-Wextra",
        "-Wpedantic",
    ]
    if arch == "universal":
        lipo = shutil.which("lipo")
        if lipo is None:
            raise BVHBuildError("lipo is required to build a universal macOS dylib.")
        with tempfile.TemporaryDirectory(prefix="ivn_bvh_lipo_") as tmp:
            tmp_dir = Path(tmp)
            arm_out = tmp_dir / "libivn_bvh_arm64.dylib"
            x86_out = tmp_dir / "libivn_bvh_x86_64.dylib"
            _run_cmd(base_flags + ["-arch", "arm64", str(source), "-o", str(arm_out)])
            _run_cmd(base_flags + ["-arch", "x86_64", str(source), "-o", str(x86_out)])
            _run_cmd([lipo, "-create", str(arm_out), str(x86_out), "-output", str(output)])
        return output

    target_arch = _macos_arch_flags(arch)
    _run_cmd(base_flags + ["-arch", target_arch, str(source), "-o", str(output)])
    return output


def _build_windows(source: Path, output: Path, arch: str) -> Path:
    if arch not in ("native", "x86_64"):
        raise BVHBuildError(f"Unsupported Windows arch option: {arch!r}")
    cl = shutil.which("cl") or shutil.which("cl.exe")
    if cl is not None:
        with tempfile.TemporaryDirectory(prefix="ivn_bvh_msvc_") as tmp:
            tmp_dir = Path(tmp)
            obj_path = tmp_dir / "ivn_bvh.obj"
            implib_path = tmp_dir / "ivn_bvh.lib"
            cmd = [
                cl,
                "/nologo",
                "/std:c++17",
                "/permissive-",
                "/O2",
                "/fp:precise",
                "/DNDEBUG",
                "/MT",
                "/EHsc",
                "/W4",
                "/LD",
                str(source),
                f"/Fo:{obj_path}",
                f"/Fe:{output}",
                "/link",
                f"/IMPLIB:{implib_path}",
            ]
            _run_cmd(cmd, cwd=tmp_dir)
        return output

    gxx = shutil.which("g++") or shutil.which("clang++")
    if gxx is not None:
        target = _probe_target_machine(gxx)
        if "msvc" in target:
            with tempfile.TemporaryDirectory(prefix="ivn_bvh_clang_msvc_") as tmp:
                implib_path = Path(tmp) / "ivn_bvh.lib"
                cmd = [
                    gxx,
                    "-std=c++17",
                    "-O3",
                    "-DNDEBUG",
                    "-ffp-contract=off",
                    "-shared",
                    "-Wall",
                    "-Wextra",
                    "-Wpedantic",
                    str(source),
                    "-o",
                    str(output),
                    f"-Wl,/IMPLIB:{implib_path}",
                ]
                _run_cmd(cmd, cwd=Path(tmp))
            return output
        cmd = [
            gxx,
            "-std=c++17",
            "-O3",
            "-DNDEBUG",
            "-ffp-contract=off",
            "-shared",
            "-pthread",
            "-static",
            "-static-libgcc",
            "-static-libstdc++",
            "-Wall",
            "-Wextra",
            "-Wpedantic",
            str(source),
            "-o",
            str(output),
        ]
        _run_cmd(cmd)
        return output

    raise BVHBuildError("No C++17 compiler found (expected MSVC cl.exe or MinGW g++ on Windows).")


def _build_linux(source: Path, output: Path, arch: str) -> Path:
    if arch not in ("native", "x86_64", "arm64"):
        raise BVHBuildError(f"Unsupported Linux arch option: {arch!r}")
    if arch != "native":
        mach = platform.machine().lower()
        host_arch = "arm64" if mach in ("arm64", "aarch64") else ("x86_64" if mach in ("x86_64", "amd64") else mach)
        if host_arch != arch:
            raise BVHBuildError(f"Linux arch {arch!r} does not match host architecture {mach!r}.")
    cxx = shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        raise BVHBuildError("No C++17 compiler found (expected g++ or clang++ on Linux).")
    cmd = [
        cxx,
        "-std=c++17",
        "-O3",
        "-DNDEBUG",
        "-ffp-contract=off",
        "-fPIC",
        "-shared",
        "-fvisibility=hidden",
        "-pthread",
        "-Wall",
        "-Wextra",
        "-Wpedantic",
        str(source),
        "-o",
        str(output),
    ]
    _run_cmd(cmd)
    return output


def build_bvh(
    out_path: Optional[Union[str, os.PathLike]] = None,
    out_dir: Optional[Union[str, os.PathLike]] = None,
    *,
    arch: str = "native",
    source: Optional[Union[str, os.PathLike]] = None,
) -> Path:
    """Compile ivn_bvh.cpp into a standalone shared library and return its Path."""
    if arch not in _SUPPORTED_ARCHES:
        raise BVHBuildError(f"Unsupported arch {arch!r}; choose from {_SUPPORTED_ARCHES}.")
    if out_path is not None and out_dir is not None:
        raise BVHBuildError("Specify either out_path or out_dir, not both.")

    src = Path(source) if source is not None else (Path(__file__).resolve().parent / "ivn_bvh.cpp")
    src = src.resolve()
    if not src.is_file():
        raise BVHBuildError(f"Source file not found: {src}")

    if out_path is not None:
        raw_out = Path(out_path).expanduser()
        if raw_out.is_symlink():
            raise BVHBuildError(f"Refusing to write build output through symlink: {raw_out}")
        output = raw_out.resolve()
    else:
        target_dir = Path(out_dir).expanduser() if out_dir is not None else (Path(tempfile.gettempdir()) / "ivn_bvh")
        raw_out = target_dir / default_library_filename()
        if raw_out.is_symlink():
            raise BVHBuildError(f"Refusing to write build output through symlink: {raw_out}")
        output = raw_out.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    if sys.platform == "darwin":
        _build_macos(src, output, arch)
    elif sys.platform == "win32":
        _build_windows(src, output, arch)
    else:
        _build_linux(src, output, arch)

    if not output.is_file() or output.stat().st_size == 0:
        raise BVHBuildError(f"Compiler succeeded but output binary is missing or empty: {output}")
    return output


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the standalone ivn_bvh C++17 shared library.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--out", type=Path, default=None, help="Exact output shared library path.")
    group.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Directory for output shared library (defaults to system temp dir / ivn_bvh).",
    )
    parser.add_argument(
        "--arch",
        choices=_SUPPORTED_ARCHES,
        default="native",
        help="Target architecture (macOS supports arm64, x86_64, universal via lipo).",
    )
    parser.add_argument("--source", type=Path, default=None, help="Override path to ivn_bvh.cpp.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    try:
        output = build_bvh(
            out_path=args.out,
            out_dir=args.out_dir,
            arch=args.arch,
            source=args.source,
        )
    except BVHBuildError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(str(output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
