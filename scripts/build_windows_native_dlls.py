"""Deterministic cross-toolchain Windows x64 DLL builder & verifier for ImplantVN.

Builds and verifies the three zero-dependency C++17 native speed kernels:
  - ``ivn_bvh``       (``native/ivn_bvh/ivn_bvh.cpp``       -> ``native/ivn_bvh/ivn_bvh.dll``)
  - ``ivn_selfint``   (``native/ivn_selfint/ivn_selfint.cpp`` -> ``native/ivn_selfint/ivn_selfint.dll``)
  - ``ivn_guide_vox`` (``native/ivn_guide_vox/ivn_guide_vox.cpp`` -> ``native/ivn_guide_vox/ivn_guide_vox.dll``)

Supported Windows toolchains:
  - ``msvc``     (``cl.exe`` with ``/std:c++17 /O2 /fp:precise /MT /Brepro``)
  - ``clang-cl`` (``clang-cl`` with ``/std:c++17 /O2 /fp:precise /clang:-ffp-contract=off /MT /Brepro``)
  - ``mingw``    (``x86_64-w64-mingw32-g++`` / MinGW ``g++`` with ``-std=c++17 -O3 -ffp-contract=off -static``)

Also supports ``--plan`` (deterministic build plan without invoking compilers),
``--verify-dir`` (pure-Python PE32+ x64 export table + SHA-256 manifest audit),
and ``--host-verify`` (compile all 3 exact sources with the host C++17 compiler,
checking exported ABI symbols and ``ivn_guide_vox`` struct sizes without writing
binaries into the git repository).

Cross-platform (Windows / macOS / Linux), Python 3.9+ AST compatible, stdlib-only.
"""
from __future__ import annotations

import argparse
import ctypes
from dataclasses import dataclass
import datetime
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import platform
import re
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

__all__ = [
    "NativeDllBuildError",
    "KernelSpec",
    "NATIVE_KERNELS",
    "MANIFEST_SCHEMA",
    "PLAN_SCHEMA",
    "HOST_VERIFY_SCHEMA",
    "MANIFEST_RELPATH",
    "PE_MACHINE_AMD64",
    "SUPPORTED_TOOLCHAINS",
    "default_repo_root",
    "sha256_file",
    "build_compiler_command",
    "detect_windows_toolchain",
    "read_pe_exports",
    "generate_build_plan",
    "build_windows_native_dlls",
    "verify_windows_native_dir",
    "verify_host_native_build",
]

MANIFEST_SCHEMA = "dibix.windows_native_dll_manifest/1"
PLAN_SCHEMA = "dibix.windows_native_dll_plan/1"
HOST_VERIFY_SCHEMA = "dibix.windows_native_dll_host_verify/1"
MANIFEST_RELPATH = "native/NATIVE_DLL_MANIFEST.json"

PE_MACHINE_AMD64 = 0x8664
PE_MACHINE_I386 = 0x014C
_PE_OPT_MAGIC_PE32 = 0x010B
_PE_OPT_MAGIC_PE32_PLUS = 0x020B
_MAX_PE_BYTES = 64 * 1024 * 1024
_MAX_PE_SECTIONS = 96
_MAX_EXPORT_NAMES = 65536
_MAX_EXPORT_NAME_LEN = 256
_MAX_IMPORT_DLLS = 256
_MAX_MANIFEST_BYTES = 2 * 1024 * 1024
_IMAGE_FILE_DLL = 0x2000
_FORBIDDEN_RUNTIME_IMPORT_PREFIXES: Tuple[str, ...] = (
    "vcruntime",
    "msvcp",
    "vccorlib",
    "concrt",
    "libstdc++",
    "libgcc_s",
    "libwinpthread",
    "cygwin",
    "msys-",
)
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_UTC_ISO_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
_SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_SAFE_EXPORT_TOKEN_RE = re.compile(r"^[A-Za-z0-9_?.@$]+$")
_MANIFEST_TOP_KEYS = frozenset(
    {
        "schema",
        "target_os",
        "target_arch",
        "pe_machine",
        "toolchain",
        "built_utc",
        "kernels",
    }
)
_MANIFEST_KERNEL_KEYS = frozenset(
    {
        "name",
        "source_rel",
        "source_sha256",
        "bundle_rel",
        "dll_filename",
        "env_var",
        "bytes",
        "sha256",
        "pe_machine",
        "exported_symbols_required",
        "exported_symbols_verified",
        "extra_exports",
        "compiler_flags",
    }
)
_FILE_ATTRIBUTE_REPARSE_POINT = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)

SUPPORTED_TOOLCHAINS: Tuple[str, ...] = ("auto", "msvc", "clang-cl", "mingw")
_WINDOWS_EXACT_TOOLCHAINS: Tuple[str, ...] = ("msvc", "clang-cl", "mingw")

_BASE_GNU_WARNINGS: Tuple[str, ...] = ("-Wall", "-Wextra", "-Wpedantic")
_STRICT_GNU_WARNINGS: Tuple[str, ...] = (
    "-Wall",
    "-Wextra",
    "-Wpedantic",
    "-Wconversion",
    "-Wsign-conversion",
    "-Wshadow",
    "-Wdouble-promotion",
    "-Werror",
)

# Expected ABI struct sizes for ivn_guide_vox (static_asserted in ivn_guide_vox.cpp).
_EXPECTED_VOX_SLEEVE_SIZE = 112
_EXPECTED_VOX_WINDOW_SIZE = 128

_DARWIN_SYSTEM_ROOT_LINKS: Dict[str, str] = {
    "var": "private/var",
    "tmp": "private/tmp",
    "etc": "private/etc",
}


class NativeDllBuildError(RuntimeError):
    """Fail-closed error raised during native C++17 DLL build or verification."""


@dataclass(frozen=True)
class KernelSpec:
    """Canonical specification for one zero-dependency C++17 native kernel."""

    name: str
    source_rel: str
    bundle_rel_dir: str
    dll_filename: str
    macos_filename: str
    linux_filename: str
    env_var: str
    exported_symbols: Tuple[str, ...]
    strict_warnings: bool = False

    @property
    def bundle_relpath(self) -> str:
        return f"{self.bundle_rel_dir}/{self.dll_filename}"

    def host_library_filename(self, sys_platform: Optional[str] = None) -> str:
        plat = sys.platform if sys_platform is None else sys_platform
        if plat == "darwin":
            return self.macos_filename
        if plat == "win32":
            return self.dll_filename
        return self.linux_filename


NATIVE_KERNELS: Tuple[KernelSpec, ...] = (
    KernelSpec(
        name="ivn_bvh",
        source_rel="native/ivn_bvh/ivn_bvh.cpp",
        bundle_rel_dir="native/ivn_bvh",
        dll_filename="ivn_bvh.dll",
        macos_filename="libivn_bvh.dylib",
        linux_filename="libivn_bvh.so",
        env_var="IVN_BVH_LIB",
        exported_symbols=(
            "ivn_bvh_batch_unsigned_distance",
            "ivn_bvh_winding_numbers",
            "ivn_bvh_batch_ray_first_hit",
            "ivn_bvh_ray_create",
            "ivn_bvh_ray_destroy",
            "ivn_bvh_ray_query",
        ),
        strict_warnings=False,
    ),
    KernelSpec(
        name="ivn_selfint",
        source_rel="native/ivn_selfint/ivn_selfint.cpp",
        bundle_rel_dir="native/ivn_selfint",
        dll_filename="ivn_selfint.dll",
        macos_filename="libivn_selfint.dylib",
        linux_filename="libivn_selfint.so",
        env_var="IVN_SELFINT_LIB",
        exported_symbols=(
            "ivn_selfint_detect",
            "ivn_selfint_detect_subset",
        ),
        strict_warnings=False,
    ),
    KernelSpec(
        name="ivn_guide_vox",
        source_rel="native/ivn_guide_vox/ivn_guide_vox.cpp",
        bundle_rel_dir="native/ivn_guide_vox",
        dll_filename="ivn_guide_vox.dll",
        macos_filename="libivn_guide_vox.dylib",
        linux_filename="libivn_guide_vox.so",
        env_var="IVN_GUIDE_VOX_LIB",
        exported_symbols=(
            "ivn_vox_sleeve_struct_size",
            "ivn_vox_window_struct_size",
            "ivn_vox_marching_tets",
            "ivn_vox_mt_extract",
            "ivn_vox_mesh_copy",
            "ivn_vox_mesh_free",
            "ivn_vox_eval_sleeve_csg",
        ),
        strict_warnings=True,
    ),
)

_KERNEL_BY_NAME: Dict[str, KernelSpec] = {spec.name: spec for spec in NATIVE_KERNELS}


def default_repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _configure_utf8_streams() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


def _safe_oserror_text(exc: OSError) -> str:
    return exc.strerror or type(exc).__name__


def _is_symlink_or_reparse(path: Path) -> bool:
    try:
        st = os.lstat(path)
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError as exc:
        raise NativeDllBuildError(
            f"Cannot inspect path {path.name!r}: {_safe_oserror_text(exc)}"
        ) from exc
    if stat.S_ISLNK(st.st_mode):
        return True
    if sys.platform == "win32":
        attrs = int(getattr(st, "st_file_attributes", 0))
        if attrs & _FILE_ATTRIBUTE_REPARSE_POINT:
            return True
    return False


def _is_allowed_darwin_root_link(cur: Path) -> bool:
    if sys.platform != "darwin":
        return False
    anchor = cur.anchor
    if not anchor or len(cur.parts) != 2:
        return False
    expected = _DARWIN_SYSTEM_ROOT_LINKS.get(cur.parts[1])
    if expected is None:
        return False
    try:
        return os.readlink(cur) == expected
    except OSError:
        return False


def _assert_no_reparse_in_chain(raw_path: Path, label: str) -> None:
    """Reject symlinks/reparse points on the target and every ancestor directory.

    Inspects un-normalized path components before collapsing ``..`` so inputs like
    ``good/symlink_dir/../sibling`` cannot bypass symlink detection.
    """
    raw_str = os.fspath(raw_path)
    if raw_path.is_absolute():
        parts = Path(raw_str).parts
        if not parts:
            raise NativeDllBuildError(f"Invalid path for {label}")
        stack: List[str] = [parts[0]]
        remaining = parts[1:]
    else:
        cwd_parts = Path(os.getcwd()).parts
        if not cwd_parts:
            raise NativeDllBuildError(f"Cannot determine working directory for {label}")
        stack = [cwd_parts[0]]
        for part in cwd_parts[1:]:
            stack.append(part)
            cur = Path(*stack)
            if _is_symlink_or_reparse(cur) and not _is_allowed_darwin_root_link(cur):
                raise NativeDllBuildError(
                    f"Refusing symlink/reparse point in {label}: {cur.name!r}"
                )
        remaining = Path(raw_str).parts

    if len(stack) + len(remaining) > 128:
        raise NativeDllBuildError(f"Path depth exceeded safety limit for {label}")

    # Check the anchor itself first (no-op for normal drives/root, guards odd mounts).
    cur = Path(*stack)
    if _is_symlink_or_reparse(cur) and not _is_allowed_darwin_root_link(cur):
        raise NativeDllBuildError(
            f"Refusing symlink/reparse point in {label}: {cur.name!r}"
        )

    for part in remaining:
        if not part or part == ".":
            continue
        if part == "..":
            # Current top of stack has already been verified as non-symlink.
            if len(stack) > 1:
                stack.pop()
            continue
        stack.append(part)
        if len(stack) > 128:
            raise NativeDllBuildError(f"Path depth exceeded safety limit for {label}")
        cur = Path(*stack)
        if _is_symlink_or_reparse(cur) and not _is_allowed_darwin_root_link(cur):
            raise NativeDllBuildError(
                f"Refusing symlink/reparse point in {label}: {cur.name!r}"
            )


def _normalize_path_input(raw: Union[str, os.PathLike], label: str) -> Path:
    try:
        raw_str = os.fspath(raw)
    except TypeError as exc:
        raise NativeDllBuildError(f"Invalid {label} path type: {type(raw).__name__}") from exc
    if isinstance(raw_str, bytes):
        raw_str = os.fsdecode(raw_str)
    if not raw_str or not raw_str.strip() or "\x00" in raw_str:
        raise NativeDllBuildError(f"Invalid {label} path value")
    return Path(raw_str).expanduser()


def _validate_safe_relpath(rel_str: str, label: str) -> PurePosixPath:
    """Validate a strict POSIX relative path with zero traversal, drive, or control chars."""
    if not isinstance(rel_str, str) or not rel_str or "\x00" in rel_str:
        raise NativeDllBuildError(f"Invalid relative path for {label}")
    if "\\" in rel_str or rel_str.startswith("/") or ":" in rel_str:
        raise NativeDllBuildError(f"Non-POSIX or absolute path rejected for {label}: {rel_str!r}")
    if any(ord(ch) < 32 or ord(ch) > 126 for ch in rel_str):
        raise NativeDllBuildError(f"Non-ASCII or control character rejected in {label}: {rel_str!r}")
    parts = rel_str.split("/")
    for part in parts:
        if not part or part in (".", "..") or not _SAFE_SEGMENT_RE.fullmatch(part):
            raise NativeDllBuildError(f"Unsafe path segment rejected in {label}: {rel_str!r}")
    return PurePosixPath(*parts)


def _join_contained_path(base_dir: Path, rel_str: str, label: str) -> Path:
    """Join *rel_str* beneath *base_dir* and assert strict containment and no symlinks."""
    rel = _validate_safe_relpath(rel_str, label)
    base_resolved = base_dir.resolve()
    target = base_dir.joinpath(*rel.parts)
    if _is_symlink_or_reparse(target):
        raise NativeDllBuildError(f"Refusing symlink/reparse point for {label}: {rel_str!r}")
    # Inspect every intermediate directory component under base_dir.
    cur = base_dir
    for part in rel.parts[:-1]:
        cur = cur / part
        if _is_symlink_or_reparse(cur):
            raise NativeDllBuildError(
                f"Refusing symlink/reparse point directory in {label}: {part!r}"
            )
    resolved = target.resolve()
    try:
        resolved.relative_to(base_resolved)
    except ValueError as exc:
        raise NativeDllBuildError(
            f"Path traversal blocked for {label}: {rel_str!r}"
        ) from exc
    return target


def _validate_regular_file(path: Path, label: str) -> None:
    try:
        st = os.lstat(path)
    except (FileNotFoundError, NotADirectoryError) as exc:
        raise NativeDllBuildError(f"Missing required {label}: {path.name!r}") from exc
    except OSError as exc:
        raise NativeDllBuildError(
            f"Cannot inspect {label}: {_safe_oserror_text(exc)}"
        ) from exc
    if stat.S_ISLNK(st.st_mode):
        raise NativeDllBuildError(f"Refusing symlink for {label}: {path.name!r}")
    if sys.platform == "win32" and (int(getattr(st, "st_file_attributes", 0)) & _FILE_ATTRIBUTE_REPARSE_POINT):
        raise NativeDllBuildError(f"Refusing reparse point for {label}: {path.name!r}")
    if not stat.S_ISREG(st.st_mode):
        raise NativeDllBuildError(f"Expected regular file for {label}: {path.name!r}")


def _reject_existing_non_regular(path: Path, label: str) -> None:
    try:
        st = os.lstat(path)
    except (FileNotFoundError, NotADirectoryError):
        return
    except OSError as exc:
        raise NativeDllBuildError(
            f"Cannot inspect {label}: {_safe_oserror_text(exc)}"
        ) from exc
    if stat.S_ISLNK(st.st_mode):
        raise NativeDllBuildError(f"Refusing symlink for {label}: {path.name!r}")
    if sys.platform == "win32" and (int(getattr(st, "st_file_attributes", 0)) & _FILE_ATTRIBUTE_REPARSE_POINT):
        raise NativeDllBuildError(f"Refusing reparse point for {label}: {path.name!r}")
    if not stat.S_ISREG(st.st_mode):
        raise NativeDllBuildError(f"Existing path is not a regular file for {label}: {path.name!r}")


def _read_regular_file_bytes(path: Path, label: str, *, max_bytes: int) -> bytes:
    """Safely read a bounded regular non-symlink file into memory in a single pass."""
    try:
        pre_st = os.lstat(path)
    except (FileNotFoundError, NotADirectoryError) as exc:
        raise NativeDllBuildError(f"Missing required {label}: {path.name!r}") from exc
    except OSError as exc:
        raise NativeDllBuildError(
            f"Cannot inspect {label}: {_safe_oserror_text(exc)}"
        ) from exc
    if stat.S_ISLNK(pre_st.st_mode):
        raise NativeDllBuildError(f"Refusing symlink for {label}: {path.name!r}")
    if sys.platform == "win32" and (
        int(getattr(pre_st, "st_file_attributes", 0)) & _FILE_ATTRIBUTE_REPARSE_POINT
    ):
        raise NativeDllBuildError(f"Refusing reparse point for {label}: {path.name!r}")
    if not stat.S_ISREG(pre_st.st_mode):
        raise NativeDllBuildError(f"Expected regular file for {label}: {path.name!r}")

    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(os.fspath(path), flags)
    except OSError as exc:
        raise NativeDllBuildError(
            f"Refused or failed to open {label} {path.name!r}: {_safe_oserror_text(exc)}"
        ) from exc
    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode):
            raise NativeDllBuildError(f"Expected regular file for {label}: {path.name!r}")
        if (pre_st.st_ino and fst.st_ino) and (
            pre_st.st_ino != fst.st_ino or pre_st.st_dev != fst.st_dev
        ):
            raise NativeDllBuildError(f"File changed during read for {label}: {path.name!r}")
        if fst.st_size > max_bytes:
            raise NativeDllBuildError(
                f"{label} exceeds safety size limit ({fst.st_size} > {max_bytes} bytes): {path.name!r}"
            )
    except BaseException:
        os.close(fd)
        raise

    with os.fdopen(fd, "rb") as fh:
        data = fh.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise NativeDllBuildError(
            f"{label} exceeds safety size limit (> {max_bytes} bytes): {path.name!r}"
        )
    return data


def _validate_output_dir(raw_out_dir: Union[str, os.PathLike]) -> Path:
    raw = _normalize_path_input(raw_out_dir, "out_dir")
    _assert_no_reparse_in_chain(raw, "out_dir")
    if raw.exists() and not raw.is_dir():
        raise NativeDllBuildError(f"out_dir exists and is not a directory: {raw.name!r}")
    return Path(os.path.abspath(os.fspath(raw)))


def sha256_file(path: Path) -> str:
    """Compute lowercase hex SHA-256 of a regular non-symlink file."""
    _validate_regular_file(path, "file")
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _run_cmd(
    cmd: Sequence[str],
    *,
    cwd: Optional[Path] = None,
    timeout: int = 300,
) -> subprocess.CompletedProcess[str]:
    try:
        proc = subprocess.run(
            list(cmd),
            cwd=str(cwd) if cwd is not None else None,
            env={**os.environ, "PYTHONUTF8": "1"},
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise NativeDllBuildError(f"Failed to run command {cmd[0]!r}: {exc}") from exc
    return proc


def _probe_dumpmachine(cxx: str) -> str:
    try:
        proc = subprocess.run(
            [cxx, "-dumpmachine"],
            env={**os.environ, "PYTHONUTF8": "1"},
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    if proc.returncode != 0:
        return ""
    return (proc.stdout or "").strip().lower()


def detect_windows_toolchain(preferred: str = "auto") -> Tuple[str, str]:
    """Locate a Windows x64 C++17 compiler (``msvc``, ``clang-cl``, or ``mingw``)."""
    if preferred not in SUPPORTED_TOOLCHAINS:
        raise NativeDllBuildError(
            f"Unsupported toolchain {preferred!r}; choose from {SUPPORTED_TOOLCHAINS}"
        )
    order = _WINDOWS_EXACT_TOOLCHAINS if preferred == "auto" else (preferred,)
    for kind in order:
        if kind == "msvc":
            exe = shutil.which("cl") or shutil.which("cl.exe")
            if exe:
                return "msvc", exe
        elif kind == "clang-cl":
            exe = shutil.which("clang-cl") or shutil.which("clang-cl.exe")
            if exe:
                return "clang-cl", exe
        elif kind == "mingw":
            cross = shutil.which("x86_64-w64-mingw32-g++") or shutil.which(
                "x86_64-w64-mingw32-g++.exe"
            )
            if cross:
                return "mingw", cross
            generic = shutil.which("g++") or shutil.which("g++.exe")
            if generic:
                mach = _probe_dumpmachine(generic)
                if ("x86_64" in mach or "amd64" in mach) and ("mingw" in mach or "w64" in mach):
                    return "mingw", generic
    raise NativeDllBuildError(
        f"No Windows x64 C++17 compiler found for toolchain={preferred!r} "
        "(expected MSVC cl.exe, clang-cl, or MinGW-w64 g++)."
    )


def _macos_arch_flag(arch: str) -> str:
    if arch == "native":
        mach = platform.machine().lower()
        if mach in ("arm64", "aarch64"):
            return "arm64"
        if mach in ("x86_64", "amd64"):
            return "x86_64"
        raise NativeDllBuildError(f"Unsupported macOS architecture: {mach!r}")
    if arch in ("arm64", "x86_64"):
        return arch
    raise NativeDllBuildError(f"Unsupported macOS arch option: {arch!r}")


def _validate_compiler_token(value: str, label: str) -> None:
    if (
        not value
        or "\x00" in value
        or "\r" in value
        or "\n" in value
        or value.startswith("@")
    ):
        raise NativeDllBuildError(f"Unsafe compiler {label} value rejected")


def build_compiler_command(
    spec: KernelSpec,
    *,
    toolchain: str,
    compiler_exe: str,
    source_path: Union[str, os.PathLike],
    output_path: Union[str, os.PathLike],
    obj_dir: Optional[Union[str, os.PathLike]] = None,
    arch: str = "x86_64",
) -> List[str]:
    """Construct the exact deterministic compiler argv list without shell execution."""
    src = os.fspath(source_path)
    out = os.fspath(output_path)
    _validate_compiler_token(compiler_exe, "executable")
    _validate_compiler_token(src, "source_path")
    _validate_compiler_token(out, "output_path")
    if obj_dir is not None:
        _validate_compiler_token(os.fspath(obj_dir), "obj_dir")

    if toolchain in ("msvc", "clang-cl"):
        if arch != "x86_64":
            raise NativeDllBuildError(
                f"Windows DLL toolchain {toolchain!r} requires arch='x86_64', got {arch!r}"
            )
        work = Path(obj_dir) if obj_dir is not None else Path(out).parent
        obj_file = work / f"{spec.name}.obj"
        implib_file = work / f"{spec.name}.lib"
        cmd: List[str] = [compiler_exe, "/nologo"]
        if toolchain == "clang-cl":
            cmd.append("--target=x86_64-pc-windows-msvc")
        cmd.extend(
            [
                "/std:c++17",
                "/permissive-",
                "/O2",
                "/fp:precise",
            ]
        )
        if toolchain == "clang-cl":
            cmd.append("/clang:-ffp-contract=off")
        cmd.extend(
            [
                "/DNDEBUG",
                "/MT",
                "/EHsc",
                "/W4",
            ]
        )
        if spec.strict_warnings:
            cmd.append("/WX")
        cmd.extend(
            [
                "/LD",
                src,
                f"/Fo:{obj_file}",
                f"/Fe:{out}",
                "/link",
                f"/IMPLIB:{implib_file}",
                "/DYNAMICBASE",
                "/NXCOMPAT",
                "/HIGHENTROPYVA",
                "/Brepro",
            ]
        )
        return cmd

    if toolchain == "mingw":
        if arch != "x86_64":
            raise NativeDllBuildError(
                f"Windows DLL toolchain 'mingw' requires arch='x86_64', got {arch!r}"
            )
        warn_flags = list(_STRICT_GNU_WARNINGS if spec.strict_warnings else _BASE_GNU_WARNINGS)
        return [
            compiler_exe,
            "-std=c++17",
            "-O3",
            "-DNDEBUG",
            "-ffp-contract=off",
            "-shared",
            "-pthread",
            "-static",
            "-static-libgcc",
            "-static-libstdc++",
            *warn_flags,
            "-Wl,--dynamicbase",
            "-Wl,--nxcompat",
            "-Wl,--high-entropy-va",
            "-Wl,--no-insert-timestamp",
            src,
            "-o",
            out,
        ]

    if toolchain == "darwin-clang":
        target_arch = _macos_arch_flag(arch)
        warn_flags = list(_STRICT_GNU_WARNINGS if spec.strict_warnings else _BASE_GNU_WARNINGS)
        return [
            compiler_exe,
            "-std=c++17",
            "-O3",
            "-DNDEBUG",
            "-ffp-contract=off",
            "-fPIC",
            "-dynamiclib",
            "-fvisibility=hidden",
            "-mmacosx-version-min=11.0",
            "-arch",
            target_arch,
            *warn_flags,
            src,
            "-o",
            out,
        ]

    if toolchain == "linux-gcc":
        if arch not in ("native", "x86_64", "arm64"):
            raise NativeDllBuildError(f"Unsupported Linux arch option: {arch!r}")
        warn_flags = list(_STRICT_GNU_WARNINGS if spec.strict_warnings else _BASE_GNU_WARNINGS)
        return [
            compiler_exe,
            "-std=c++17",
            "-O3",
            "-DNDEBUG",
            "-ffp-contract=off",
            "-fPIC",
            "-shared",
            "-fvisibility=hidden",
            "-pthread",
            *warn_flags,
            src,
            "-o",
            out,
        ]

    raise NativeDllBuildError(f"Unsupported compiler toolchain: {toolchain!r}")


def _extract_public_flags(cmd: Sequence[str], compiler_exe: str, source_path: Path, output_path: Path) -> List[str]:
    """Return compiler flags stripped of host-specific absolute paths for manifests."""
    public: List[str] = []
    src_str = os.fspath(source_path)
    out_str = os.fspath(output_path)
    skip_next = False
    for idx, tok in enumerate(cmd):
        if skip_next:
            skip_next = False
            continue
        if idx == 0 and tok == compiler_exe:
            continue
        if tok == "-o":
            skip_next = True
            continue
        if tok in (src_str, out_str):
            continue
        if tok.startswith(("/Fo:", "/Fe:", "/IMPLIB:")):
            continue
        public.append(tok)
    return public


def _read_cstring_ascii(data: bytes, offset: int, limit: int = _MAX_EXPORT_NAME_LEN) -> str:
    if offset < 0 or offset >= len(data):
        raise NativeDllBuildError("PE string table offset out of bounds")
    end_bound = min(len(data), offset + limit)
    nul = data.find(b"\x00", offset, end_bound)
    if nul < 0:
        raise NativeDllBuildError("Unterminated or oversized PE symbol/import name")
    raw_name = data[offset:nul]
    if not raw_name:
        raise NativeDllBuildError("Empty PE symbol/import name")
    try:
        return raw_name.decode("ascii")
    except UnicodeDecodeError as exc:
        raise NativeDllBuildError("Non-ASCII PE symbol/import name") from exc


def _check_static_runtime_imports(imports: Sequence[str], label: str) -> None:
    forbidden = [
        dll
        for dll in imports
        if dll.lower().startswith(_FORBIDDEN_RUNTIME_IMPORT_PREFIXES)
    ]
    if forbidden:
        raise NativeDllBuildError(
            f"DLL {label} dynamically imports non-OS runtime DLL(s): {sorted(set(forbidden))} "
            "(expected static CRT /MT or -static)"
        )


def _parse_pe_image(data: bytes, label: str) -> Tuple[int, Tuple[str, ...], Tuple[str, ...]]:
    """Parse a Windows PE32/PE32+ DLL image from in-memory bytes.

    Returns ``(coff_machine_u16, sorted_unique_export_names, sorted_unique_import_dlls)``.
    Enforces ``IMAGE_FILE_DLL``, COFF machine vs optional-header magic consistency,
    non-forwarded export ordinals, and bounded import table parsing.
    """
    if len(data) < 64 or len(data) > _MAX_PE_BYTES:
        raise NativeDllBuildError(f"Invalid PE DLL file size ({len(data)} bytes): {label!r}")
    if data[:2] != b"MZ":
        raise NativeDllBuildError(f"Not a valid PE/COFF DLL (missing MZ header): {label!r}")

    e_lfanew = struct.unpack_from("<I", data, 0x3C)[0]
    if e_lfanew + 24 > len(data):
        raise NativeDllBuildError(f"Truncated PE header offset in {label!r}")
    if data[e_lfanew : e_lfanew + 4] != b"PE\x00\x00":
        raise NativeDllBuildError(f"Missing PE signature in {label!r}")

    coff_off = e_lfanew + 4
    machine, num_sections, _ts, _sym_ptr, _num_syms, size_opt, characteristics = struct.unpack_from(
        "<HHIIIHH", data, coff_off
    )
    if (characteristics & _IMAGE_FILE_DLL) == 0:
        raise NativeDllBuildError(
            f"PE image is not a DLL (missing IMAGE_FILE_DLL flag): {label!r}"
        )
    if num_sections == 0 or num_sections > _MAX_PE_SECTIONS:
        raise NativeDllBuildError(f"Invalid PE section count ({num_sections}) in {label!r}")

    opt_off = coff_off + 20
    if size_opt < 96 or opt_off + size_opt > len(data):
        raise NativeDllBuildError(f"Truncated PE optional header in {label!r}")

    magic = struct.unpack_from("<H", data, opt_off)[0]
    if magic == _PE_OPT_MAGIC_PE32_PLUS:
        if size_opt < 120:
            raise NativeDllBuildError(f"Truncated PE32+ data directories in {label!r}")
        if machine == PE_MACHINE_I386:
            raise NativeDllBuildError(f"PE32+ optional header incompatible with x86 machine in {label!r}")
        num_dirs = struct.unpack_from("<I", data, opt_off + 108)[0]
        dirs_offset = opt_off + 112
    elif magic == _PE_OPT_MAGIC_PE32:
        if size_opt < 104:
            raise NativeDllBuildError(f"Truncated PE32 data directories in {label!r}")
        if machine == PE_MACHINE_AMD64:
            raise NativeDllBuildError(f"PE32 optional header incompatible with x64 machine in {label!r}")
        num_dirs = struct.unpack_from("<I", data, opt_off + 92)[0]
        dirs_offset = opt_off + 96
    else:
        raise NativeDllBuildError(f"Unsupported PE optional header magic 0x{magic:04x}")

    sec_table_off = opt_off + size_opt
    sec_table_end = sec_table_off + num_sections * 40
    if sec_table_end > len(data):
        raise NativeDllBuildError(f"Truncated PE section table in {label!r}")

    sections: List[Tuple[int, int, int, int]] = []
    for i in range(num_sections):
        soff = sec_table_off + i * 40
        vsize, va, raw_size, raw_ptr = struct.unpack_from("<IIII", data, soff + 8)
        sections.append((va, vsize, raw_size, raw_ptr))

    def _rva_to_offset(rva: int, need_bytes: int = 1) -> int:
        for va, vsize, raw_size, raw_ptr in sections:
            span = max(vsize, raw_size)
            if va <= rva < va + span:
                delta = rva - va
                if delta + need_bytes > raw_size:
                    raise NativeDllBuildError("PE RVA maps outside raw section data")
                off = raw_ptr + delta
                if off + need_bytes > len(data):
                    raise NativeDllBuildError("PE raw offset exceeds file bounds")
                return off
        raise NativeDllBuildError(f"PE RVA 0x{rva:x} does not map to any section")

    names: List[str] = []
    if num_dirs >= 1 and dirs_offset + 8 <= opt_off + size_opt:
        export_rva, export_size = struct.unpack_from("<II", data, dirs_offset)
        if export_rva != 0 or export_size != 0:
            if export_rva == 0 or export_size < 40:
                raise NativeDllBuildError(f"Truncated or invalid PE export directory in {label!r}")
            exp_off = _rva_to_offset(export_rva, 40)
            num_functions = struct.unpack_from("<I", data, exp_off + 20)[0]
            num_names = struct.unpack_from("<I", data, exp_off + 24)[0]
            funcs_rva = struct.unpack_from("<I", data, exp_off + 28)[0]
            names_rva = struct.unpack_from("<I", data, exp_off + 32)[0]
            ords_rva = struct.unpack_from("<I", data, exp_off + 36)[0]
            if num_functions > _MAX_EXPORT_NAMES or num_names > _MAX_EXPORT_NAMES:
                raise NativeDllBuildError(
                    f"PE export count ({num_functions}/{num_names}) exceeds safety cap"
                )
            if num_names > 0:
                if num_functions == 0:
                    raise NativeDllBuildError(f"PE export table has names but zero functions in {label!r}")
                names_table_off = _rva_to_offset(names_rva, num_names * 4)
                ords_table_off = _rva_to_offset(ords_rva, num_names * 2)
                funcs_table_off = _rva_to_offset(funcs_rva, num_functions * 4)
                exp_end = export_rva + export_size
                for idx in range(num_names):
                    name_rva = struct.unpack_from("<I", data, names_table_off + idx * 4)[0]
                    ord_val = struct.unpack_from("<H", data, ords_table_off + idx * 2)[0]
                    if ord_val >= num_functions:
                        raise NativeDllBuildError(
                            f"PE export ordinal {ord_val} out of bounds in {label!r}"
                        )
                    func_rva = struct.unpack_from("<I", data, funcs_table_off + ord_val * 4)[0]
                    if export_rva <= func_rva < exp_end:
                        raise NativeDllBuildError(
                            f"Forwarded PE export rejected in {label!r}"
                        )
                    name_off = _rva_to_offset(name_rva, 1)
                    names.append(_read_cstring_ascii(data, name_off))

    imports: List[str] = []
    if num_dirs >= 2 and dirs_offset + 16 <= opt_off + size_opt:
        import_rva, import_size = struct.unpack_from("<II", data, dirs_offset + 8)
        if import_rva != 0 or import_size != 0:
            if import_rva == 0 or import_size < 20:
                raise NativeDllBuildError(f"Truncated or invalid PE import directory in {label!r}")
            terminated = False
            for idx in range(_MAX_IMPORT_DLLS):
                desc_off = _rva_to_offset(import_rva + idx * 20, 20)
                fields = struct.unpack_from("<IIIII", data, desc_off)
                if fields == (0, 0, 0, 0, 0):
                    terminated = True
                    break
                name_rva = fields[3]
                if name_rva == 0:
                    raise NativeDllBuildError(f"PE import descriptor has null DLL name in {label!r}")
                dll_name = _read_cstring_ascii(data, _rva_to_offset(name_rva, 1))
                imports.append(dll_name)
            if not terminated:
                raise NativeDllBuildError(
                    f"PE import table exceeds safety cap ({_MAX_IMPORT_DLLS}) in {label!r}"
                )

    return int(machine), tuple(sorted(set(names))), tuple(sorted(set(imports)))


def read_pe_exports(dll_path: Path) -> Tuple[int, Tuple[str, ...]]:
    """Parse a Windows PE32/PE32+ DLL export directory in pure Python.

    Returns ``(coff_machine_u16, sorted_unique_export_names)``.
    """
    data = _read_regular_file_bytes(dll_path, "DLL", max_bytes=_MAX_PE_BYTES)
    machine, exports, _imports = _parse_pe_image(data, dll_path.name)
    return machine, exports


def _read_posix_exports(lib_path: Path, is_darwin: bool) -> Optional[Tuple[str, ...]]:
    nm_exe = shutil.which("nm")
    if nm_exe is None:
        return None
    args = [nm_exe, "-gU", str(lib_path)] if is_darwin else [nm_exe, "-D", "--defined-only", str(lib_path)]
    proc = _run_cmd(args, timeout=60)
    if proc.returncode != 0:
        raise NativeDllBuildError(f"nm failed inspecting {lib_path.name!r}: {proc.stderr.strip()}")
    found: set[str] = set()
    for line in proc.stdout.splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        sym_type = parts[1]
        sym_name = parts[2]
        if sym_type != "T":
            continue
        if is_darwin and sym_name.startswith("_"):
            sym_name = sym_name[1:]
        found.add(sym_name)
    return tuple(sorted(found))


def _verify_symbols_via_ctypes(lib_path: Path, spec: KernelSpec) -> None:
    try:
        lib = ctypes.CDLL(str(lib_path))
    except OSError as exc:
        raise NativeDllBuildError(
            f"ctypes failed to load {lib_path.name!r} for ABI verification: {exc}"
        ) from exc
    missing = [sym for sym in spec.exported_symbols if getattr(lib, sym, None) is None]
    if missing:
        raise NativeDllBuildError(
            f"Loaded library {lib_path.name!r} missing required C ABI symbols: {missing}"
        )
    if spec.name == "ivn_guide_vox":
        lib.ivn_vox_sleeve_struct_size.argtypes = []
        lib.ivn_vox_sleeve_struct_size.restype = ctypes.c_int32
        lib.ivn_vox_window_struct_size.argtypes = []
        lib.ivn_vox_window_struct_size.restype = ctypes.c_int32
        s_size = int(lib.ivn_vox_sleeve_struct_size())
        w_size = int(lib.ivn_vox_window_struct_size())
        if s_size != _EXPECTED_VOX_SLEEVE_SIZE or w_size != _EXPECTED_VOX_WINDOW_SIZE:
            raise NativeDllBuildError(
                f"ivn_guide_vox ABI struct size mismatch: sleeve={s_size}, window={w_size}"
            )


def _resolve_kernel_source(repo_root: Path, spec: KernelSpec) -> Tuple[Path, str]:
    src = _join_contained_path(repo_root, spec.source_rel, f"source:{spec.name}")
    _validate_regular_file(src, f"source:{spec.name}")
    return src, sha256_file(src)


def generate_build_plan(
    repo_root: Optional[Path] = None,
    *,
    arch: str = "x86_64",
) -> Dict[str, Any]:
    """Return a deterministic, host-path-free build plan for all 3 toolchains."""
    root = default_repo_root() if repo_root is None else Path(repo_root)
    _assert_no_reparse_in_chain(root, "repo_root")
    kernels_plan: List[Dict[str, Any]] = []
    for spec in NATIVE_KERNELS:
        _src_path, src_sha = _resolve_kernel_source(root, spec)
        placeholder_out = Path("<OUT_DIR>") / spec.bundle_rel_dir / spec.dll_filename
        placeholder_obj = Path("<OBJ_DIR>")
        commands: Dict[str, List[str]] = {}
        for tc, exe_name in (
            ("msvc", "cl.exe"),
            ("clang-cl", "clang-cl"),
            ("mingw", "x86_64-w64-mingw32-g++"),
        ):
            commands[tc] = build_compiler_command(
                spec,
                toolchain=tc,
                compiler_exe=exe_name,
                source_path=spec.source_rel,
                output_path=placeholder_out.as_posix(),
                obj_dir=placeholder_obj.as_posix(),
                arch=arch,
            )
        kernels_plan.append(
            {
                "name": spec.name,
                "source_rel": spec.source_rel,
                "source_sha256": src_sha,
                "bundle_rel": spec.bundle_relpath,
                "dll_filename": spec.dll_filename,
                "env_var": spec.env_var,
                "exported_symbols": list(spec.exported_symbols),
                "strict_warnings": spec.strict_warnings,
                "commands": commands,
            }
        )
    return {
        "schema": PLAN_SCHEMA,
        "target_os": "windows",
        "target_arch": arch,
        "pe_machine": f"0x{PE_MACHINE_AMD64:04x}",
        "manifest_relpath": MANIFEST_RELPATH,
        "supported_toolchains": list(_WINDOWS_EXACT_TOOLCHAINS),
        "kernels": kernels_plan,
    }


def _strict_json_loads(raw_text: str) -> Any:
    def _reject_dups(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
        obj: Dict[str, Any] = {}
        for k, v in pairs:
            if k in obj:
                raise NativeDllBuildError(f"Duplicate JSON key in NATIVE_DLL_MANIFEST.json: {k!r}")
            obj[k] = v
        return obj

    def _reject_const(tok: str) -> Any:
        raise NativeDllBuildError(f"Non-standard JSON constant rejected: {tok!r}")

    return json.loads(
        raw_text,
        object_pairs_hook=_reject_dups,
        parse_constant=_reject_const,
    )


def _validate_public_compiler_flag(tok: Any, name: str) -> str:
    if not isinstance(tok, str) or not tok or len(tok) > 128:
        raise NativeDllBuildError(f"Invalid compiler_flags entry in manifest for {name}")
    if any(ord(ch) <= 32 or ord(ch) > 126 for ch in tok):
        raise NativeDllBuildError(f"Unsafe character in manifest compiler_flags for {name}")
    if "\\" in tok or ":\\" in tok or ":/" in tok or (tok.startswith("/") and "/" in tok[1:]):
        raise NativeDllBuildError(f"Host path rejected in manifest compiler_flags for {name}")
    return tok


def _atomic_write_bytes(path: Path, data: bytes, label: str) -> None:
    _assert_no_reparse_in_chain(path.parent, f"{label}_dir")
    _reject_existing_non_regular(path, label)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(path.parent),
            prefix=".ivn_manifest_tmp_",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        _reject_existing_non_regular(path, label)
        os.replace(str(tmp_path), str(path))
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink()
            except OSError:
                pass


def build_windows_native_dlls(
    out_dir: Union[str, os.PathLike],
    *,
    repo_root: Optional[Path] = None,
    toolchain: str = "auto",
    arch: str = "x86_64",
    strict_warnings: bool = False,
) -> Dict[str, Any]:
    """Compile all 3 Windows x64 DLLs into *out_dir* and emit ``NATIVE_DLL_MANIFEST.json``."""
    root = default_repo_root() if repo_root is None else Path(repo_root)
    _assert_no_reparse_in_chain(root, "repo_root")
    out_root = _validate_output_dir(out_dir)
    if arch != "x86_64":
        raise NativeDllBuildError(f"Windows DLL build only supports arch='x86_64', got {arch!r}")

    tc_name, compiler_exe = detect_windows_toolchain(preferred=toolchain)
    out_root.mkdir(parents=True, exist_ok=True)
    kernel_records: List[Dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="ivn_win_native_obj_") as tmp_dir_str:
        obj_dir = Path(tmp_dir_str)
        for spec in NATIVE_KERNELS:
            src_path, src_sha = _resolve_kernel_source(root, spec)
            dll_path = _join_contained_path(out_root, spec.bundle_relpath, f"output:{spec.name}")
            dll_path.parent.mkdir(parents=True, exist_ok=True)
            _assert_no_reparse_in_chain(dll_path.parent, f"output_dir:{spec.name}")
            _reject_existing_non_regular(dll_path, f"output:{spec.name}")

            cmd = build_compiler_command(
                spec,
                toolchain=tc_name,
                compiler_exe=compiler_exe,
                source_path=src_path,
                output_path=dll_path,
                obj_dir=obj_dir,
                arch=arch,
            )
            proc = _run_cmd(cmd, cwd=obj_dir)
            if proc.returncode != 0:
                detail = (proc.stderr or proc.stdout or "").strip()
                raise NativeDllBuildError(
                    f"Compilation failed for {spec.name} ({tc_name}, exit {proc.returncode}):\n{detail}"
                )
            if strict_warnings and (proc.stderr or "").strip():
                raise NativeDllBuildError(
                    f"Compiler emitted warnings for {spec.name} with --strict-warnings:\n{proc.stderr.strip()}"
                )

            dll_bytes = _read_regular_file_bytes(
                dll_path, f"dll:{spec.name}", max_bytes=_MAX_PE_BYTES
            )
            size_bytes = len(dll_bytes)
            if size_bytes <= 0:
                raise NativeDllBuildError(f"Compiled DLL is empty: {spec.bundle_relpath}")

            machine, actual_exports, imports = _parse_pe_image(dll_bytes, spec.bundle_relpath)
            if machine != PE_MACHINE_AMD64:
                raise NativeDllBuildError(
                    f"Unexpected PE machine 0x{machine:04x} for {spec.bundle_relpath} "
                    f"(expected x64 0x{PE_MACHINE_AMD64:04x})"
                )
            _check_static_runtime_imports(imports, spec.bundle_relpath)
            missing = sorted(set(spec.exported_symbols) - set(actual_exports))
            if missing:
                raise NativeDllBuildError(
                    f"DLL {spec.bundle_relpath} missing required C ABI symbols: {missing}"
                )
            if sys.platform == "win32":
                _verify_symbols_via_ctypes(dll_path, spec)

            dll_sha = hashlib.sha256(dll_bytes).hexdigest()
            kernel_records.append(
                {
                    "name": spec.name,
                    "source_rel": spec.source_rel,
                    "source_sha256": src_sha,
                    "bundle_rel": spec.bundle_relpath,
                    "dll_filename": spec.dll_filename,
                    "env_var": spec.env_var,
                    "bytes": int(size_bytes),
                    "sha256": dll_sha,
                    "pe_machine": f"0x{machine:04x}",
                    "exported_symbols_required": list(spec.exported_symbols),
                    "exported_symbols_verified": sorted(
                        set(spec.exported_symbols).intersection(actual_exports)
                    ),
                    "extra_exports": sorted(
                        set(actual_exports) - set(spec.exported_symbols)
                    ),
                    "compiler_flags": _extract_public_flags(cmd, compiler_exe, src_path, dll_path),
                }
            )

    manifest: Dict[str, Any] = {
        "schema": MANIFEST_SCHEMA,
        "target_os": "windows",
        "target_arch": arch,
        "pe_machine": f"0x{PE_MACHINE_AMD64:04x}",
        "toolchain": tc_name,
        "built_utc": _utc_now_iso(),
        "kernels": kernel_records,
    }
    manifest_path = _join_contained_path(out_root, MANIFEST_RELPATH, "manifest")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_bytes = (
        json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    ).encode("utf-8")
    _atomic_write_bytes(manifest_path, manifest_bytes, "manifest")
    manifest["manifest_relpath"] = MANIFEST_RELPATH
    manifest["manifest_sha256"] = hashlib.sha256(manifest_bytes).hexdigest()
    return manifest


def _validate_manifest_payload(
    manifest_obj: Any,
    dll_snapshots: Dict[str, Tuple[int, str]],
    *,
    repo_root: Optional[Path] = None,
) -> Dict[str, Dict[str, Any]]:
    if not isinstance(manifest_obj, dict):
        raise NativeDllBuildError("NATIVE_DLL_MANIFEST.json root must be a JSON object")
    unknown_top = sorted(set(manifest_obj.keys()) - _MANIFEST_TOP_KEYS)
    if unknown_top:
        raise NativeDllBuildError(
            f"Unexpected key(s) in NATIVE_DLL_MANIFEST.json: {unknown_top}"
        )
    if manifest_obj.get("schema") != MANIFEST_SCHEMA:
        raise NativeDllBuildError(
            f"Unsupported manifest schema: {manifest_obj.get('schema')!r}"
        )
    if manifest_obj.get("target_os") != "windows" or manifest_obj.get("target_arch") != "x86_64":
        raise NativeDllBuildError("Manifest target must be windows/x86_64")
    pe_machine = manifest_obj.get("pe_machine")
    if not isinstance(pe_machine, str) or pe_machine != f"0x{PE_MACHINE_AMD64:04x}":
        raise NativeDllBuildError(
            f"Manifest pe_machine must be 0x{PE_MACHINE_AMD64:04x}"
        )
    tc = manifest_obj.get("toolchain")
    if not isinstance(tc, str) or tc not in _WINDOWS_EXACT_TOOLCHAINS:
        raise NativeDllBuildError(f"Unsupported manifest toolchain: {tc!r}")
    built_utc = manifest_obj.get("built_utc")
    if built_utc is not None and (
        not isinstance(built_utc, str) or not _UTC_ISO_RE.fullmatch(built_utc)
    ):
        raise NativeDllBuildError("Invalid built_utc format in manifest")

    entries = manifest_obj.get("kernels")
    if not isinstance(entries, list) or len(entries) != len(NATIVE_KERNELS):
        raise NativeDllBuildError(
            f"Manifest must list exactly {len(NATIVE_KERNELS)} kernels"
        )

    by_name: Dict[str, Dict[str, Any]] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise NativeDllBuildError("Manifest kernel entry must be a JSON object")
        name = entry.get("name")
        if not isinstance(name, str) or name not in _KERNEL_BY_NAME:
            raise NativeDllBuildError(f"Unknown kernel name in manifest: {name!r}")
        if name in by_name:
            raise NativeDllBuildError(f"Duplicate kernel entry in manifest: {name!r}")
        unknown_k = sorted(set(entry.keys()) - _MANIFEST_KERNEL_KEYS)
        if unknown_k:
            raise NativeDllBuildError(
                f"Unexpected key(s) in manifest entry for {name}: {unknown_k}"
            )
        spec = _KERNEL_BY_NAME[name]

        bundle_rel = entry.get("bundle_rel")
        if not isinstance(bundle_rel, str):
            raise NativeDllBuildError(f"Invalid bundle_rel type in manifest for {name}")
        _validate_safe_relpath(bundle_rel, f"manifest.bundle_rel:{name}")
        if bundle_rel != spec.bundle_relpath:
            raise NativeDllBuildError(
                f"Unexpected bundle_rel {bundle_rel!r} for {name} (expected {spec.bundle_relpath!r})"
            )
        source_rel = entry.get("source_rel")
        if not isinstance(source_rel, str):
            raise NativeDllBuildError(f"Invalid source_rel type in manifest for {name}")
        _validate_safe_relpath(source_rel, f"manifest.source_rel:{name}")
        if source_rel != spec.source_rel:
            raise NativeDllBuildError(
                f"Unexpected source_rel {source_rel!r} for {name} (expected {spec.source_rel!r})"
            )
        if entry.get("dll_filename") != spec.dll_filename:
            raise NativeDllBuildError(f"Unexpected dll_filename for {name}")
        if entry.get("env_var") != spec.env_var:
            raise NativeDllBuildError(f"Unexpected env_var for {name}")
        k_machine = entry.get("pe_machine")
        if not isinstance(k_machine, str) or k_machine != f"0x{PE_MACHINE_AMD64:04x}":
            raise NativeDllBuildError(
                f"Unexpected pe_machine for {name}: {k_machine!r}"
            )

        sha_val = entry.get("sha256")
        if not isinstance(sha_val, str) or not _SHA256_HEX_RE.fullmatch(sha_val):
            raise NativeDllBuildError(f"Invalid sha256 in manifest for {name}")
        src_sha_val = entry.get("source_sha256")
        if not isinstance(src_sha_val, str) or not _SHA256_HEX_RE.fullmatch(src_sha_val):
            raise NativeDllBuildError(f"Invalid source_sha256 in manifest for {name}")
        if repo_root is not None:
            _src_path, expected_src_sha = _resolve_kernel_source(repo_root, spec)
            if src_sha_val != expected_src_sha:
                raise NativeDllBuildError(
                    f"Manifest source_sha256 mismatch for {name} (stale DLL vs current repo source)"
                )

        size_val = entry.get("bytes")
        if isinstance(size_val, bool) or not isinstance(size_val, int) or size_val <= 0:
            raise NativeDllBuildError(f"Invalid bytes count in manifest for {name}")

        actual_size, actual_sha = dll_snapshots[name]
        if actual_size != size_val:
            raise NativeDllBuildError(
                f"Byte size mismatch for {spec.bundle_relpath}: "
                f"manifest={size_val}, actual={actual_size}"
            )
        if actual_sha != sha_val:
            raise NativeDllBuildError(
                f"SHA-256 mismatch for {spec.bundle_relpath}: manifest={sha_val}, actual={actual_sha}"
            )

        req_syms = entry.get("exported_symbols_required")
        if req_syms != list(spec.exported_symbols):
            raise NativeDllBuildError(f"Manifest exported_symbols_required mismatch for {name}")
        ver_syms = entry.get("exported_symbols_verified")
        if ver_syms != sorted(spec.exported_symbols):
            raise NativeDllBuildError(f"Manifest exported_symbols_verified mismatch for {name}")
        extra_ex = entry.get("extra_exports")
        if extra_ex is not None:
            if not isinstance(extra_ex, list) or not all(
                isinstance(sym, str) and _SAFE_EXPORT_TOKEN_RE.fullmatch(sym) for sym in extra_ex
            ):
                raise NativeDllBuildError(f"Invalid extra_exports in manifest for {name}")
        flags = entry.get("compiler_flags")
        if flags is not None:
            if not isinstance(flags, list):
                raise NativeDllBuildError(f"Invalid compiler_flags in manifest for {name}")
            for tok in flags:
                _validate_public_compiler_flag(tok, name)
        by_name[name] = entry

    return by_name


def verify_windows_native_dir(
    target_dir: Union[str, os.PathLike],
    *,
    repo_root: Optional[Path] = None,
    manifest_path: Optional[Union[str, os.PathLike]] = None,
    require_manifest: bool = True,
    verify_source_sha: bool = True,
) -> Dict[str, Any]:
    """Verify prebuilt Windows x64 DLLs (symlinks, PE arch, static imports, ABI exports, and SHA-256 manifest)."""
    raw_dir = _normalize_path_input(target_dir, "verify_dir")
    _assert_no_reparse_in_chain(raw_dir, "verify_dir")
    if not raw_dir.exists() or not raw_dir.is_dir():
        raise NativeDllBuildError(f"verify_dir does not exist or is not a directory: {raw_dir.name!r}")
    root_dir = Path(os.path.abspath(os.fspath(raw_dir)))
    src_repo = (default_repo_root() if repo_root is None else Path(repo_root)) if verify_source_sha else None
    if src_repo is not None:
        _assert_no_reparse_in_chain(src_repo, "repo_root")

    if manifest_path is not None:
        raw_manifest = _normalize_path_input(manifest_path, "manifest")
        _assert_no_reparse_in_chain(raw_manifest, "manifest")
        m_path = raw_manifest
    else:
        m_path = _join_contained_path(root_dir, MANIFEST_RELPATH, "manifest")

    manifest_obj: Optional[Any] = None
    manifest_sha: Optional[str] = None
    if m_path.exists() or _is_symlink_or_reparse(m_path):
        raw_bytes = _read_regular_file_bytes(
            m_path, "manifest", max_bytes=_MAX_MANIFEST_BYTES
        )
        manifest_sha = hashlib.sha256(raw_bytes).hexdigest()
        try:
            manifest_obj = _strict_json_loads(raw_bytes.decode("utf-8"))
        except NativeDllBuildError:
            raise
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise NativeDllBuildError(f"Invalid JSON in NATIVE_DLL_MANIFEST.json: {exc}") from exc
    elif require_manifest or manifest_path is not None:
        missing_label = m_path.name if manifest_path is not None else MANIFEST_RELPATH
        raise NativeDllBuildError(f"Missing required manifest: {missing_label}")

    # Single-pass read per DLL eliminates TOCTOU between SHA-256 verification and PE parsing.
    dll_snapshots: Dict[str, Tuple[int, str]] = {}
    parsed_pe: Dict[str, Tuple[int, Tuple[str, ...], Tuple[str, ...]]] = {}
    dll_paths: Dict[str, Path] = {}
    for spec in NATIVE_KERNELS:
        dll_path = _join_contained_path(root_dir, spec.bundle_relpath, f"dll:{spec.name}")
        dll_bytes = _read_regular_file_bytes(
            dll_path, f"dll:{spec.name}", max_bytes=_MAX_PE_BYTES
        )
        dll_paths[spec.name] = dll_path
        dll_snapshots[spec.name] = (len(dll_bytes), hashlib.sha256(dll_bytes).hexdigest())
        parsed_pe[spec.name] = _parse_pe_image(dll_bytes, spec.bundle_relpath)

    manifest_entries: Optional[Dict[str, Dict[str, Any]]] = None
    manifest_toolchain: Optional[str] = None
    if manifest_obj is not None:
        manifest_entries = _validate_manifest_payload(
            manifest_obj,
            dll_snapshots,
            repo_root=src_repo,
        )
        manifest_toolchain = str(manifest_obj["toolchain"])

    verified_kernels: List[Dict[str, Any]] = []
    for spec in NATIVE_KERNELS:
        machine, actual_exports, imports = parsed_pe[spec.name]
        if machine != PE_MACHINE_AMD64:
            raise NativeDllBuildError(
                f"Unexpected PE machine 0x{machine:04x} for {spec.bundle_relpath} "
                f"(expected x64 0x{PE_MACHINE_AMD64:04x})"
            )
        _check_static_runtime_imports(imports, spec.bundle_relpath)
        missing = sorted(set(spec.exported_symbols) - set(actual_exports))
        if missing:
            raise NativeDllBuildError(
                f"DLL {spec.bundle_relpath} missing required C ABI symbols: {missing}"
            )
        if sys.platform == "win32":
            _verify_symbols_via_ctypes(dll_paths[spec.name], spec)
        dll_size, dll_sha = dll_snapshots[spec.name]
        if manifest_entries is not None and manifest_entries[spec.name]["sha256"] != dll_sha:
            raise NativeDllBuildError(f"Manifest SHA-256 mismatch for {spec.bundle_relpath}")
        verified_kernels.append(
            {
                "name": spec.name,
                "bundle_rel": spec.bundle_relpath,
                "dll_filename": spec.dll_filename,
                "bytes": int(dll_size),
                "sha256": dll_sha,
                "pe_machine": f"0x{machine:04x}",
                "exported_symbols_verified": sorted(
                    set(spec.exported_symbols).intersection(actual_exports)
                ),
            }
        )

    return {
        "schema": MANIFEST_SCHEMA,
        "status": "PASS",
        "target_os": "windows",
        "target_arch": "x86_64",
        "pe_machine": f"0x{PE_MACHINE_AMD64:04x}",
        "toolchain": manifest_toolchain,
        "manifest_verified": manifest_entries is not None,
        "manifest_relpath": MANIFEST_RELPATH if manifest_entries is not None else None,
        "manifest_sha256": manifest_sha,
        "kernels": verified_kernels,
    }


def _detect_host_compiler() -> Tuple[str, str]:
    if sys.platform == "darwin":
        exe = shutil.which("clang++") or shutil.which("g++")
        if exe is None:
            raise NativeDllBuildError("No host C++17 compiler found on macOS (expected clang++ or g++).")
        return "darwin-clang", exe
    if sys.platform == "win32":
        return detect_windows_toolchain("auto")
    exe = shutil.which("g++") or shutil.which("clang++")
    if exe is None:
        raise NativeDllBuildError("No host C++17 compiler found on Linux (expected g++ or clang++).")
    return "linux-gcc", exe


def verify_host_native_build(
    *,
    repo_root: Optional[Path] = None,
    out_dir: Optional[Union[str, os.PathLike]] = None,
    arch: str = "native",
    strict_warnings: bool = True,
) -> Dict[str, Any]:
    """Compile all 3 exact C++17 sources with the host compiler and verify C ABI symbols."""
    root = default_repo_root() if repo_root is None else Path(repo_root)
    _assert_no_reparse_in_chain(root, "repo_root")
    tc_name, compiler_exe = _detect_host_compiler()

    def _run_in_dir(work_dir: Path) -> Dict[str, Any]:
        results: List[Dict[str, Any]] = []
        is_darwin = sys.platform == "darwin"
        is_win = sys.platform == "win32"
        eff_arch = "x86_64" if (is_win and arch == "native") else arch
        with tempfile.TemporaryDirectory(prefix="ivn_host_obj_") as obj_tmp_str:
            obj_dir = Path(obj_tmp_str)
            for spec in NATIVE_KERNELS:
                src_path, src_sha = _resolve_kernel_source(root, spec)
                out_name = spec.host_library_filename()
                out_rel = f"{spec.bundle_rel_dir}/{out_name}"
                out_path = _join_contained_path(work_dir, out_rel, f"host_output:{spec.name}")
                out_path.parent.mkdir(parents=True, exist_ok=True)
                _assert_no_reparse_in_chain(out_path.parent, f"host_output_dir:{spec.name}")
                _reject_existing_non_regular(out_path, f"host_output:{spec.name}")
                cmd = build_compiler_command(
                    spec,
                    toolchain=tc_name,
                    compiler_exe=compiler_exe,
                    source_path=src_path,
                    output_path=out_path,
                    obj_dir=obj_dir,
                    arch=eff_arch,
                )
                proc = _run_cmd(cmd, cwd=obj_dir)
                if proc.returncode != 0:
                    detail = (proc.stderr or proc.stdout or "").strip()
                    raise NativeDllBuildError(
                        f"Host compile failed for {spec.name} ({tc_name}, exit {proc.returncode}):\n{detail}"
                    )
                warnings_text = (proc.stderr or "").strip()
                if strict_warnings and warnings_text:
                    raise NativeDllBuildError(
                        f"Host compile emitted warnings for {spec.name}:\n{warnings_text}"
                    )
                _validate_regular_file(out_path, f"host_lib:{spec.name}")
                if is_win:
                    dll_bytes = _read_regular_file_bytes(
                        out_path, f"host_lib:{spec.name}", max_bytes=_MAX_PE_BYTES
                    )
                    machine, exports, imports = _parse_pe_image(dll_bytes, out_name)
                    if machine != PE_MACHINE_AMD64:
                        raise NativeDllBuildError(f"Unexpected PE machine 0x{machine:04x}")
                    _check_static_runtime_imports(imports, out_name)
                else:
                    exports = _read_posix_exports(out_path, is_darwin=is_darwin)
                if exports is not None:
                    missing = sorted(set(spec.exported_symbols) - set(exports))
                    if missing:
                        raise NativeDllBuildError(
                            f"Host library {out_name} missing required C ABI symbols: {missing}"
                        )
                _verify_symbols_via_ctypes(out_path, spec)
                results.append(
                    {
                        "name": spec.name,
                        "source_rel": spec.source_rel,
                        "source_sha256": src_sha,
                        "filename": out_name,
                        "bytes": int(out_path.stat().st_size),
                        "sha256": sha256_file(out_path),
                        "warnings": warnings_text,
                        "exported_symbols_verified": list(spec.exported_symbols),
                        "compiler_flags": _extract_public_flags(cmd, compiler_exe, src_path, out_path),
                    }
                )
        return {
            "schema": HOST_VERIFY_SCHEMA,
            "status": "PASS",
            "host_platform": sys.platform,
            "host_arch": platform.machine(),
            "toolchain": tc_name,
            "strict_warnings": bool(strict_warnings),
            "verified_utc": _utc_now_iso(),
            "kernels": results,
        }

    if out_dir is not None:
        validated_out = _validate_output_dir(out_dir)
        validated_out.mkdir(parents=True, exist_ok=True)
        return _run_in_dir(validated_out)

    with tempfile.TemporaryDirectory(prefix="ivn_host_verify_") as tmp_dir_str:
        return _run_in_dir(Path(tmp_dir_str))


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build and verify zero-dependency C++17 Windows x64 DLL kernels for DIBIX Studio."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--plan",
        "--dry-run",
        dest="plan",
        action="store_true",
        help="Emit deterministic build plan JSON without invoking compilers.",
    )
    mode.add_argument(
        "--build",
        action="store_true",
        help="Compile all 3 Windows x64 DLL kernels into --out-dir and emit NATIVE_DLL_MANIFEST.json.",
    )
    mode.add_argument(
        "--verify-dir",
        type=Path,
        default=None,
        help="Verify prebuilt Windows x64 DLLs (PE32+ arch, C ABI exports, symlinks, SHA-256 manifest).",
    )
    mode.add_argument(
        "--host-verify",
        action="store_true",
        help="Compile all 3 exact C++17 sources on the current host and verify C ABI symbols.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Repository root directory (defaults to parent of scripts/).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output staging root (for --build, or optional retention for --host-verify).",
    )
    parser.add_argument(
        "--toolchain",
        choices=SUPPORTED_TOOLCHAINS,
        default="auto",
        help="Windows C++17 toolchain selection (auto, msvc, clang-cl, mingw).",
    )
    parser.add_argument(
        "--arch",
        default=None,
        help="Target architecture (defaults to x86_64 for Windows DLLs; native for --host-verify).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional explicit manifest path for --verify-dir.",
    )
    parser.add_argument(
        "--require-manifest",
        action="store_true",
        help="Fail closed in --verify-dir if native/NATIVE_DLL_MANIFEST.json is absent.",
    )
    parser.add_argument(
        "--skip-source-sha",
        action="store_true",
        help="Skip comparing manifest source_sha256 against current repo sources during --verify-dir.",
    )
    parser.add_argument(
        "--strict-warnings",
        action="store_true",
        help="Fail closed if the compiler emits any warning output.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output.",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Optional[Sequence[str]] = None) -> int:
    _configure_utf8_streams()
    args = _parse_args(argv)
    try:
        if args.plan:
            result = generate_build_plan(
                repo_root=args.repo_root,
                arch="x86_64" if args.arch is None else args.arch,
            )
        elif args.build:
            if args.out_dir is None:
                raise NativeDllBuildError("--build requires --out-dir")
            result = build_windows_native_dlls(
                args.out_dir,
                repo_root=args.repo_root,
                toolchain=args.toolchain,
                arch="x86_64" if args.arch is None else args.arch,
                strict_warnings=bool(args.strict_warnings),
            )
        elif args.verify_dir is not None:
            result = verify_windows_native_dir(
                args.verify_dir,
                repo_root=args.repo_root,
                manifest_path=args.manifest,
                require_manifest=bool(args.require_manifest),
                verify_source_sha=not bool(args.skip_source_sha),
            )
        else:
            host_arch = "native" if args.arch is None else args.arch
            result = verify_host_native_build(
                repo_root=args.repo_root,
                out_dir=args.out_dir,
                arch=host_arch,
                strict_warnings=bool(args.strict_warnings),
            )
    except NativeDllBuildError as exc:
        if args.json:
            print(
                json.dumps(
                    {
                        "status": "FAIL",
                        "error": str(exc),
                    },
                    indent=2,
                    ensure_ascii=False,
                    allow_nan=False,
                )
            )
        else:
            print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    else:
        schema = result.get("schema", "")
        tc = result.get("toolchain") or "plan"
        count = len(result.get("kernels", []))
        print(f"OK: {schema} | toolchain={tc} | kernels={count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
