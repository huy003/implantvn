"""Cross-platform builder for the zero-dependency C++17 ivn_guide_vox shared library.

Builds a standalone shared library with zero external dependencies:
  - macOS (arm64, x86_64, or universal arm64+x86_64 via lipo) using clang++/g++
  - Windows (x64 DLL) using MSVC cl.exe, clang-msvc, or MinGW g++
  - Linux (.so) using g++/clang++

By default, output is placed in the system temp directory ($TMPDIR/ivn_guide_vox)
so the git working tree remains free of compiled binaries.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import platform
import shutil
import stat
import subprocess
import sys
import tempfile
from typing import Optional, Sequence, Union

__all__ = ["GuideVoxBuildError", "default_library_filename", "build_guide_vox"]

_SUPPORTED_ARCHES = ("native", "arm64", "x86_64", "universal")
_FILE_ATTRIBUTE_REPARSE_POINT = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)
_STRICT_GNU_WARNINGS = [
    "-Wall",
    "-Wextra",
    "-Wpedantic",
    "-Wconversion",
    "-Wsign-conversion",
    "-Wshadow",
    "-Wdouble-promotion",
    "-Werror",
]


class GuideVoxBuildError(RuntimeError):
    """Raised when no suitable C++17 compiler is available or compilation fails."""


def default_library_filename() -> str:
    if sys.platform == "darwin":
        return "libivn_guide_vox.dylib"
    if sys.platform == "win32":
        return "ivn_guide_vox.dll"
    return "libivn_guide_vox.so"


def _is_symlink_or_reparse(path: Path) -> bool:
    try:
        st = os.lstat(path)
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError:
        return True
    if stat.S_ISLNK(st.st_mode):
        return True
    if sys.platform == "win32":
        attrs = int(getattr(st, "st_file_attributes", 0))
        if attrs & _FILE_ATTRIBUTE_REPARSE_POINT:
            return True
    return False


def _run_cmd(cmd: Sequence[str], *, cwd: Optional[Path] = None) -> None:
    try:
        proc = subprocess.run(
            list(cmd),
            cwd=str(cwd) if cwd is not None else None,
            env={**os.environ, "PYTHONUTF8": "1"},
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except OSError as exc:
        raise GuideVoxBuildError(f"Failed to invoke command {cmd[0]!r}: {exc}") from exc
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise GuideVoxBuildError(
            f"Build command failed (exit {proc.returncode}): {' '.join(cmd)}\n{detail}"
        )


def _probe_target_machine(cxx: str) -> str:
    try:
        proc = subprocess.run(
            [cxx, "-dumpmachine"],
            env={**os.environ, "PYTHONUTF8": "1"},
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
        raise GuideVoxBuildError(f"Unsupported macOS machine architecture: {mach!r}")
    if arch in ("arm64", "x86_64"):
        return arch
    raise GuideVoxBuildError(f"Unsupported macOS arch option: {arch!r}")


def _build_macos(source: Path, output: Path, arch: str) -> Path:
    cxx = shutil.which("clang++") or shutil.which("g++")
    if cxx is None:
        raise GuideVoxBuildError("No C++17 compiler found (expected clang++ or g++ on macOS).")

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
    ] + _STRICT_GNU_WARNINGS
    if arch == "universal":
        lipo = shutil.which("lipo")
        if lipo is None:
            raise GuideVoxBuildError("lipo is required to build a universal macOS dylib.")
        with tempfile.TemporaryDirectory(prefix="ivn_guide_vox_lipo_") as tmp:
            tmp_dir = Path(tmp)
            arm_out = tmp_dir / "libivn_guide_vox_arm64.dylib"
            x86_out = tmp_dir / "libivn_guide_vox_x86_64.dylib"
            _run_cmd(base_flags + ["-arch", "arm64", str(source), "-o", str(arm_out)])
            _run_cmd(base_flags + ["-arch", "x86_64", str(source), "-o", str(x86_out)])
            _run_cmd([lipo, "-create", str(arm_out), str(x86_out), "-output", str(output)])
        return output

    target_arch = _macos_arch_flags(arch)
    _run_cmd(base_flags + ["-arch", target_arch, str(source), "-o", str(output)])
    return output


def _build_windows(source: Path, output: Path, arch: str) -> Path:
    if arch not in ("native", "x86_64"):
        raise GuideVoxBuildError(f"Unsupported Windows arch option: {arch!r}")
    cl = shutil.which("cl") or shutil.which("cl.exe")
    if cl is not None:
        with tempfile.TemporaryDirectory(prefix="ivn_guide_vox_msvc_") as tmp:
            tmp_dir = Path(tmp)
            obj_path = tmp_dir / "ivn_guide_vox.obj"
            implib_path = tmp_dir / "ivn_guide_vox.lib"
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
                "/WX",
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
            with tempfile.TemporaryDirectory(prefix="ivn_guide_vox_clang_msvc_") as tmp:
                implib_path = Path(tmp) / "ivn_guide_vox.lib"
                cmd = (
                    [gxx, "-std=c++17", "-O3", "-DNDEBUG", "-ffp-contract=off", "-shared"]
                    + _STRICT_GNU_WARNINGS
                    + [str(source), "-o", str(output), f"-Wl,/IMPLIB:{implib_path}"]
                )
                _run_cmd(cmd, cwd=Path(tmp))
            return output
        cmd = (
            [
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
            ]
            + _STRICT_GNU_WARNINGS
            + [str(source), "-o", str(output)]
        )
        _run_cmd(cmd)
        return output

    raise GuideVoxBuildError(
        "No C++17 compiler found (expected MSVC cl.exe or MinGW g++ on Windows)."
    )


def _build_linux(source: Path, output: Path, arch: str) -> Path:
    if arch not in ("native", "x86_64", "arm64"):
        raise GuideVoxBuildError(f"Unsupported Linux arch option: {arch!r}")
    if arch != "native":
        mach = platform.machine().lower()
        host_arch = (
            "arm64"
            if mach in ("arm64", "aarch64")
            else ("x86_64" if mach in ("x86_64", "amd64") else mach)
        )
        if host_arch != arch:
            raise GuideVoxBuildError(
                f"Linux arch {arch!r} does not match host architecture {mach!r}."
            )
    cxx = shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        raise GuideVoxBuildError("No C++17 compiler found (expected g++ or clang++ on Linux).")
    cmd = (
        [
            cxx,
            "-std=c++17",
            "-O3",
            "-DNDEBUG",
            "-ffp-contract=off",
            "-fPIC",
            "-shared",
            "-fvisibility=hidden",
            "-pthread",
        ]
        + _STRICT_GNU_WARNINGS
        + [str(source), "-o", str(output)]
    )
    _run_cmd(cmd)
    return output


def build_guide_vox(
    out_path: Optional[Union[str, os.PathLike]] = None,
    out_dir: Optional[Union[str, os.PathLike]] = None,
    *,
    arch: str = "native",
    source: Optional[Union[str, os.PathLike]] = None,
) -> Path:
    """Compile ivn_guide_vox.cpp into a standalone shared library and return its Path."""
    if arch not in _SUPPORTED_ARCHES:
        raise GuideVoxBuildError(f"Unsupported arch {arch!r}; choose from {_SUPPORTED_ARCHES}.")
    if out_path is not None and out_dir is not None:
        raise GuideVoxBuildError("Specify either out_path or out_dir, not both.")

    src = (
        Path(source)
        if source is not None
        else (Path(__file__).resolve().parent / "ivn_guide_vox.cpp")
    )
    if _is_symlink_or_reparse(src):
        raise GuideVoxBuildError(f"Refusing to compile symlink/reparse-point source: {src}")
    src = src.resolve()
    if not src.is_file():
        raise GuideVoxBuildError(f"Source file not found: {src}")

    if out_path is not None:
        raw_out = Path(out_path).expanduser()
        if _is_symlink_or_reparse(raw_out):
            raise GuideVoxBuildError(
                f"Refusing to write build output through symlink/reparse-point: {raw_out}"
            )
        output = raw_out.resolve()
    else:
        target_dir = (
            Path(out_dir).expanduser()
            if out_dir is not None
            else (Path(tempfile.gettempdir()) / "ivn_guide_vox")
        )
        raw_out = target_dir / default_library_filename()
        if _is_symlink_or_reparse(raw_out):
            raise GuideVoxBuildError(
                f"Refusing to write build output through symlink/reparse-point: {raw_out}"
            )
        output = raw_out.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    if sys.platform == "darwin":
        _build_macos(src, output, arch)
    elif sys.platform == "win32":
        _build_windows(src, output, arch)
    else:
        _build_linux(src, output, arch)

    if not output.is_file() or output.stat().st_size == 0:
        raise GuideVoxBuildError(
            f"Compiler succeeded but output binary is missing or empty: {output}"
        )
    return output


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the standalone ivn_guide_vox C++17 shared library."
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--out", type=Path, default=None, help="Exact output shared library path.")
    group.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Directory for output shared library (defaults to $TMPDIR/ivn_guide_vox).",
    )
    parser.add_argument(
        "--arch",
        choices=_SUPPORTED_ARCHES,
        default="native",
        help="Target architecture (macOS supports arm64, x86_64, universal via lipo).",
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=None,
        help="Override path to ivn_guide_vox.cpp.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    try:
        output = build_guide_vox(
            out_path=args.out,
            out_dir=args.out_dir,
            arch=args.arch,
            source=args.source,
        )
    except GuideVoxBuildError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(str(output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
