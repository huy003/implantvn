"""S3-PKG-3: Windows x64 native C++17 DLL build/verification & clinician manual packaging tests.

Verifies:
  1. Exact C ABI symbol parity between native/ivn_*/ivn_*.cpp, ivn/_*_native.py, and
     scripts/build_windows_native_dlls.py (including CSleeveSpec/CWindowSpec sizes 112/128).
  2. Deterministic compiler argv generation for MSVC cl.exe, clang-cl, and MinGW g++
     (plus /fp:precise or -ffp-contract=off exact FP flags, static CRT, hardening & repro flags).
  3. Pure-Python PE32+ x64 export table parser, manifest SHA-256 verification, and fail-closed
     rejection of wrong arch, missing symbols, stale source hashes, traversal, and symlinks.
  4. Real host compiler verification (clang++ / g++) compiling all 3 exact C++17 sources into
     tmp_path with 0 warnings and loading them through ivn._*_native loaders.
  5. Wiring of native DLL bundling and docs/manual/*.md into build_installer.ps1,
     dibix_studio.iss, and README_PACKAGING.md with zero tracked binaries in git.
  6. Python 3.9 AST cleanliness, check_portability == 0, and check_windows_readiness == 0.
"""
from __future__ import annotations

import ast
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
from typing import Dict, List, Sequence, Set, Tuple

import pytest

from ivn import _bvh_native, _guide_vox_native, _selfint_native
from scripts import (
    build_windows_native_dlls as builder,
    check_portability,
    check_windows_readiness,
)

ROOT = Path(__file__).resolve().parents[1]
PKG_WIN = ROOT / "packaging" / "windows"
BUILD_PS1 = PKG_WIN / "build_installer.ps1"
INNO_ISS = PKG_WIN / "dibix_studio.iss"
README_PKG = PKG_WIN / "README_PACKAGING.md"
BUILDER_PY = ROOT / "scripts" / "build_windows_native_dlls.py"
MANUAL_DIR = ROOT / "docs" / "manual"
THIS_TEST = Path(__file__).resolve()


# ---------------------------------------------------------------------------
# Helpers: synthetic PE32+ DLL generator for pure-Python export parser tests
# ---------------------------------------------------------------------------
def _make_synthetic_pe_dll(
    exports: Sequence[str],
    *,
    machine: int = builder.PE_MACHINE_AMD64,
    magic: int = 0x020B,
    characteristics: int = 0x2022,
    forward_export_index: int | None = None,
    imports: Sequence[str] = (),
) -> bytes:
    """Build a minimal valid PE32/PE32+ DLL containing export (and optional import) directories."""
    sorted_names = list(exports)
    sec_va = 0x1000
    sec_raw_ptr = 0x200

    # Layout inside .rdata section:
    #   [0x000..0x028): IMAGE_EXPORT_DIRECTORY (40 bytes)
    #   [0x028..):      AddressOfFunctions (4 bytes * max(N, 1))
    #   AddressOfNames: 4 bytes * N
    #   AddressOfNameOrdinals: 2 bytes * N
    #   optional import descriptors + NUL-terminated ASCII strings
    n = len(sorted_names)
    dir_size = 40
    funcs_off = dir_size
    names_off = funcs_off + max(n, 1) * 4
    ords_off = names_off + n * 4
    cursor = ords_off + n * 2

    name_rvas: List[int] = []
    str_chunks: List[bytes] = []
    for sym in sorted_names:
        name_rvas.append(sec_va + cursor)
        encoded = sym.encode("ascii") + b"\x00"
        str_chunks.append(encoded)
        cursor += len(encoded)

    import_dir_rva = 0
    import_dir_size = 0
    import_descs_off = 0
    import_name_rvas: List[int] = []
    import_str_chunks: List[bytes] = []
    if imports:
        import_descs_off = cursor
        import_dir_rva = sec_va + import_descs_off
        import_dir_size = (len(imports) + 1) * 20
        cursor += import_dir_size
        for dll_name in imports:
            import_name_rvas.append(sec_va + cursor)
            encoded = dll_name.encode("ascii") + b"\x00"
            import_str_chunks.append(encoded)
            cursor += len(encoded)

    rdata = bytearray(cursor)
    struct.pack_into(
        "<IIIIIIIIIII",
        rdata,
        0,
        0,  # Characteristics
        0,  # TimeDateStamp
        0,  # MajorVersion / MinorVersion
        0,  # Name RVA
        1,  # Base
        n,  # NumberOfFunctions
        n,  # NumberOfNames
        sec_va + funcs_off,  # AddressOfFunctions
        sec_va + names_off if n > 0 else 0,  # AddressOfNames
        sec_va + ords_off if n > 0 else 0,  # AddressOfNameOrdinals
        0,
    )
    export_dir_len = import_descs_off if imports else len(rdata)
    for idx, name_rva in enumerate(name_rvas):
        if forward_export_index == idx:
            struct.pack_into("<I", rdata, funcs_off + idx * 4, sec_va + 0x10)
        struct.pack_into("<I", rdata, names_off + idx * 4, name_rva)
        struct.pack_into("<H", rdata, ords_off + idx * 2, idx)
    pos = ords_off + n * 2
    for chunk in str_chunks:
        rdata[pos : pos + len(chunk)] = chunk
        pos += len(chunk)
    if imports:
        for idx, name_rva in enumerate(import_name_rvas):
            struct.pack_into("<IIIII", rdata, import_descs_off + idx * 20, 0, 0, 0, name_rva, 0)
        pos = import_descs_off + import_dir_size
        for chunk in import_str_chunks:
            rdata[pos : pos + len(chunk)] = chunk
            pos += len(chunk)

    raw_size = max(0x200, ((len(rdata) + 0x1FF) // 0x200) * 0x200)
    rdata.extend(b"\x00" * (raw_size - len(rdata)))

    # DOS header (0x40 bytes) + PE signature + COFF header + Optional header + 1 section
    dos = bytearray(0x40)
    dos[0:2] = b"MZ"
    e_lfanew = 0x40
    struct.pack_into("<I", dos, 0x3C, e_lfanew)

    is_pe32_plus = magic == 0x020B
    opt_size = 112 + 16 * 8 if is_pe32_plus else 96 + 16 * 8
    coff = struct.pack(
        "<4sHHIIIHH",
        b"PE\x00\x00",
        machine,
        1,  # NumberOfSections
        0,  # TimeDateStamp
        0,  # PointerToSymbolTable
        0,  # NumberOfSymbols
        opt_size,
        characteristics,
    )

    opt = bytearray(opt_size)
    struct.pack_into("<H", opt, 0, magic)
    if is_pe32_plus:
        struct.pack_into("<I", opt, 108, 16)
        struct.pack_into("<II", opt, 112, sec_va, export_dir_len)
        if imports:
            struct.pack_into("<II", opt, 120, import_dir_rva, import_dir_size)
    else:
        struct.pack_into("<I", opt, 92, 16)
        struct.pack_into("<II", opt, 96, sec_va, export_dir_len)
        if imports:
            struct.pack_into("<II", opt, 104, import_dir_rva, import_dir_size)

    sec_hdr = struct.pack(
        "<8sIIIIIIHHI",
        b".rdata\x00\x00",
        len(rdata),  # VirtualSize
        sec_va,  # VirtualAddress
        raw_size,  # SizeOfRawData
        sec_raw_ptr,  # PointerToRawData
        0,
        0,
        0,
        0,
        0x40000040,  # CNT_INITIALIZED_DATA | MEM_READ
    )

    headers = bytes(dos) + coff + bytes(opt) + sec_hdr
    assert len(headers) <= sec_raw_ptr
    headers += b"\x00" * (sec_raw_ptr - len(headers))
    return headers + bytes(rdata)


def _write_valid_prebuilt_dir(base_dir: Path, *, toolchain: str = "msvc") -> Dict[str, object]:
    """Populate *base_dir* with 3 synthetic valid PE32+ x64 DLLs and matching manifest."""
    records = []
    for spec in builder.NATIVE_KERNELS:
        dll_path = base_dir / spec.bundle_relpath
        dll_path.parent.mkdir(parents=True, exist_ok=True)
        payload = _make_synthetic_pe_dll(spec.exported_symbols)
        dll_path.write_bytes(payload)
        src_sha = builder.sha256_file(ROOT / spec.source_rel)
        records.append(
            {
                "name": spec.name,
                "source_rel": spec.source_rel,
                "source_sha256": src_sha,
                "bundle_rel": spec.bundle_relpath,
                "dll_filename": spec.dll_filename,
                "env_var": spec.env_var,
                "bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
                "pe_machine": "0x8664",
                "exported_symbols_required": list(spec.exported_symbols),
                "exported_symbols_verified": sorted(spec.exported_symbols),
                "extra_exports": [],
                "compiler_flags": ["/std:c++17", "/O2", "/fp:precise"],
            }
        )
    manifest = {
        "schema": builder.MANIFEST_SCHEMA,
        "target_os": "windows",
        "target_arch": "x86_64",
        "pe_machine": "0x8664",
        "toolchain": toolchain,
        "built_utc": "2026-12-19T00:00:00Z",
        "kernels": records,
    }
    manifest_path = base_dir / builder.MANIFEST_RELPATH
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return manifest


def _extract_cpp_exported_symbols(cpp_path: Path) -> Set[str]:
    """Parse exact extern 'C' exported function names from a C++17 native kernel file."""
    text = cpp_path.read_text(encoding="utf-8")
    symbols: Set[str] = set()
    # Pattern 1: inline extern "C" IVN_*_API <ret> <name>(
    for match in re.finditer(
        r'extern\s+"C"\s+IVN_[A-Z0-9_]+_API\s+[A-Za-z0-9_*&\s]+?\b(ivn_[a-z0-9_]+)\s*\(',
        text,
    ):
        symbols.add(match.group(1))
    # Pattern 2: extern "C" { ... IVN_*_API <ret> <name>( ... }
    for block in re.finditer(r'extern\s+"C"\s*\{(.*?)\}\s*//\s*extern\s+"C"', text, flags=re.DOTALL):
        for match in re.finditer(
            r'IVN_[A-Z0-9_]+_API\s+[A-Za-z0-9_*&\s]+?\b(ivn_[a-z0-9_]+)\s*\(',
            block.group(1),
        ):
            symbols.add(match.group(1))
    return symbols


def _parse_ini_sections(text: str) -> Dict[str, List[str]]:
    sections: Dict[str, List[str]] = {}
    current = ""
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith(";"):
            continue
        if line.startswith("[") and line.endswith("]"):
            current = line[1:-1].strip().lower()
            sections.setdefault(current, [])
        else:
            sections.setdefault(current, []).append(line)
    return sections


# ---------------------------------------------------------------------------
# 1. Exact C ABI symbol, DLL filename, lookup path & struct-size parity
# ---------------------------------------------------------------------------
def test_native_kernel_specs_match_cpp_sources_and_python_wrappers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert [s.name for s in builder.NATIVE_KERNELS] == [
        "ivn_bvh",
        "ivn_selfint",
        "ivn_guide_vox",
    ]

    wrapper_map = {
        "ivn_bvh": _bvh_native,
        "ivn_selfint": _selfint_native,
        "ivn_guide_vox": _guide_vox_native,
    }

    monkeypatch.setattr(sys, "platform", "win32")
    for spec in builder.NATIVE_KERNELS:
        cpp_path = ROOT / spec.source_rel
        assert cpp_path.is_file() and not cpp_path.is_symlink()
        cpp_exports = _extract_cpp_exported_symbols(cpp_path)
        assert cpp_exports == set(spec.exported_symbols), (
            f"{spec.name} ABI mismatch: cpp={sorted(cpp_exports)}, builder={sorted(spec.exported_symbols)}"
        )

        wrapper = wrapper_map[spec.name]
        assert wrapper.default_library_filename() == spec.dll_filename
        wrapper_src = Path(wrapper.__file__).read_text(encoding="utf-8")
        assert spec.env_var in wrapper_src
        for sym in spec.exported_symbols:
            assert sym in wrapper_src, f"Symbol {sym!r} missing from {Path(wrapper.__file__).name}"

        candidates = wrapper.candidate_library_paths()
        expected_rel = Path(spec.bundle_relpath)
        assert any(c.parts[-3:] == expected_rel.parts for c in candidates), (
            f"{spec.name} candidate_library_paths missing {expected_rel}"
        )

    # Confirm ivn_guide_vox ctypes struct sizes match C++ static_asserts (112, 128).
    vox_cpp = (ROOT / "native" / "ivn_guide_vox" / "ivn_guide_vox.cpp").read_text(encoding="utf-8")
    assert "static_assert(sizeof(IvnSleeveSpec) == 112" in vox_cpp
    assert "static_assert(sizeof(IvnWindowSpec) == 128" in vox_cpp
    assert ctypes.sizeof(_guide_vox_native.CSleeveSpec) == 112
    assert ctypes.sizeof(_guide_vox_native.CWindowSpec) == 128


# ---------------------------------------------------------------------------
# 2. Cross-toolchain compiler command generation & deterministic build plan
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("spec", builder.NATIVE_KERNELS, ids=lambda s: s.name)
def test_compiler_commands_for_msvc_clang_cl_and_mingw(spec: builder.KernelSpec) -> None:
    src = Path(spec.source_rel)
    out = Path("out") / spec.bundle_relpath
    obj = Path("obj")

    msvc = builder.build_compiler_command(
        spec, toolchain="msvc", compiler_exe="cl.exe", source_path=src, output_path=out, obj_dir=obj
    )
    for flag in (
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
        "/DYNAMICBASE",
        "/NXCOMPAT",
        "/HIGHENTROPYVA",
        "/Brepro",
    ):
        assert flag in msvc, f"Missing MSVC flag {flag!r} for {spec.name}"
    assert ("/WX" in msvc) is spec.strict_warnings

    clang_cl = builder.build_compiler_command(
        spec,
        toolchain="clang-cl",
        compiler_exe="clang-cl",
        source_path=src,
        output_path=out,
        obj_dir=obj,
    )
    for flag in (
        "--target=x86_64-pc-windows-msvc",
        "/std:c++17",
        "/O2",
        "/fp:precise",
        "/clang:-ffp-contract=off",
        "/MT",
        "/LD",
        "/Brepro",
    ):
        assert flag in clang_cl, f"Missing clang-cl flag {flag!r} for {spec.name}"

    mingw = builder.build_compiler_command(
        spec,
        toolchain="mingw",
        compiler_exe="x86_64-w64-mingw32-g++",
        source_path=src,
        output_path=out,
        obj_dir=obj,
    )
    for flag in (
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
        "-Wl,--dynamicbase",
        "-Wl,--nxcompat",
        "-Wl,--high-entropy-va",
        "-Wl,--no-insert-timestamp",
    ):
        assert flag in mingw, f"Missing MinGW flag {flag!r} for {spec.name}"
    assert ("-Werror" in mingw) is spec.strict_warnings

    with pytest.raises(builder.NativeDllBuildError, match="x86_64"):
        builder.build_compiler_command(
            spec,
            toolchain="msvc",
            compiler_exe="cl.exe",
            source_path=src,
            output_path=out,
            arch="arm64",
        )


def test_detect_windows_toolchain_rejects_posix_gxx_and_respects_preference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _fake_which_posix(name: str) -> str | None:
        return "/usr/bin/g++" if name == "g++" else None

    monkeypatch.setattr(shutil, "which", _fake_which_posix)
    monkeypatch.setattr(builder, "_probe_dumpmachine", lambda _exe: "arm64-apple-darwin27.2.0")
    with pytest.raises(builder.NativeDllBuildError, match="No Windows x64"):
        builder.detect_windows_toolchain("auto")

    monkeypatch.setattr(builder, "_probe_dumpmachine", lambda _exe: "i686-w64-mingw32")
    with pytest.raises(builder.NativeDllBuildError, match="No Windows x64"):
        builder.detect_windows_toolchain("auto")

    monkeypatch.setattr(builder, "_probe_dumpmachine", lambda _exe: "x86_64-w64-mingw32")
    assert builder.detect_windows_toolchain("auto") == ("mingw", "/usr/bin/g++")

    def _fake_which_all(name: str) -> str | None:
        mapping = {"cl": "cl.exe", "clang-cl": "clang-cl.exe", "x86_64-w64-mingw32-g++": "mingw-g++"}
        return mapping.get(name)

    monkeypatch.setattr(shutil, "which", _fake_which_all)
    assert builder.detect_windows_toolchain("auto") == ("msvc", "cl.exe")
    assert builder.detect_windows_toolchain("clang-cl") == ("clang-cl", "clang-cl.exe")
    assert builder.detect_windows_toolchain("mingw") == ("mingw", "mingw-g++")


def test_plan_cli_json_is_deterministic_and_host_path_free(capsys: pytest.CaptureFixture[str]) -> None:
    rc1 = builder.main(["--plan", "--json"])
    out1 = capsys.readouterr().out
    rc2 = builder.main(["--plan", "--json"])
    out2 = capsys.readouterr().out
    assert rc1 == 0 and rc2 == 0
    assert out1 == out2

    plan = json.loads(out1)
    assert plan["schema"] == builder.PLAN_SCHEMA
    assert plan["pe_machine"] == "0x8664"
    assert plan["supported_toolchains"] == ["msvc", "clang-cl", "mingw"]
    assert len(plan["kernels"]) == 3
    expected_bvh_6 = [
        "ivn_bvh_batch_unsigned_distance",
        "ivn_bvh_winding_numbers",
        "ivn_bvh_batch_ray_first_hit",
        "ivn_bvh_ray_create",
        "ivn_bvh_ray_destroy",
        "ivn_bvh_ray_query",
    ]
    bvh_plan = next(k for k in plan["kernels"] if k["name"] == "ivn_bvh")
    assert bvh_plan["exported_symbols"] == expected_bvh_6
    assert str(ROOT) not in out1
    home_str = str(Path.home())
    if len(home_str) >= 4:
        assert home_str not in out1


# ---------------------------------------------------------------------------
# 3. Pure-Python PE32+ verification & fail-closed security rejection
# ---------------------------------------------------------------------------
def test_verify_windows_native_dir_accepts_valid_pe64_and_rejects_tampering(
    tmp_path: Path,
) -> None:
    prebuilt = tmp_path / "prebuilt"
    _write_valid_prebuilt_dir(prebuilt, toolchain="clang-cl")

    report = builder.verify_windows_native_dir(prebuilt, require_manifest=True)
    assert report["status"] == "PASS"
    assert report["toolchain"] == "clang-cl"
    assert report["manifest_verified"] is True
    assert len(report["kernels"]) == 3

    # Also test PE32+ x86 wrong arch rejection (bypassing manifest sha via require_manifest=False).
    bad_arch = tmp_path / "bad_arch"
    _write_valid_prebuilt_dir(bad_arch)
    x86_bytes = _make_synthetic_pe_dll(
        ("ivn_bvh_batch_unsigned_distance",),
        machine=builder.PE_MACHINE_I386,
        magic=0x010B,
    )
    (bad_arch / "native" / "ivn_bvh" / "ivn_bvh.dll").write_bytes(x86_bytes)
    (bad_arch / builder.MANIFEST_RELPATH).unlink()
    with pytest.raises(builder.NativeDllBuildError, match="Unexpected PE machine"):
        builder.verify_windows_native_dir(bad_arch, require_manifest=False)

    # Missing exported ABI symbol fails closed (including old 3-symbol ivn_bvh DLL).
    missing_sym = tmp_path / "missing_sym"
    _write_valid_prebuilt_dir(missing_sym)
    (missing_sym / "native" / "ivn_selfint" / "ivn_selfint.dll").write_bytes(
        _make_synthetic_pe_dll(("ivn_selfint_detect",))
    )
    (missing_sym / builder.MANIFEST_RELPATH).unlink()
    with pytest.raises(builder.NativeDllBuildError, match="missing required C ABI symbols"):
        builder.verify_windows_native_dir(missing_sym, require_manifest=False)

    stale_bvh3 = tmp_path / "stale_bvh3"
    _write_valid_prebuilt_dir(stale_bvh3)
    (stale_bvh3 / "native" / "ivn_bvh" / "ivn_bvh.dll").write_bytes(
        _make_synthetic_pe_dll(
            (
                "ivn_bvh_batch_unsigned_distance",
                "ivn_bvh_winding_numbers",
                "ivn_bvh_batch_ray_first_hit",
            )
        )
    )
    (stale_bvh3 / builder.MANIFEST_RELPATH).unlink()
    with pytest.raises(builder.NativeDllBuildError, match="ivn_bvh_ray_create"):
        builder.verify_windows_native_dir(stale_bvh3, require_manifest=False)

    # Corrupted PE header fails closed.
    corrupt = tmp_path / "corrupt"
    _write_valid_prebuilt_dir(corrupt)
    (corrupt / "native" / "ivn_bvh" / "ivn_bvh.dll").write_bytes(b"NOT_A_PE_DLL" * 16)
    (corrupt / builder.MANIFEST_RELPATH).unlink()
    with pytest.raises(builder.NativeDllBuildError, match="missing MZ header"):
        builder.verify_windows_native_dir(corrupt, require_manifest=False)

    # Missing manifest fails closed when require_manifest=True.
    no_man = tmp_path / "no_man"
    _write_valid_prebuilt_dir(no_man)
    (no_man / builder.MANIFEST_RELPATH).unlink()
    with pytest.raises(builder.NativeDllBuildError, match="Missing required manifest"):
        builder.verify_windows_native_dir(no_man, require_manifest=True)

    # Tampered DLL SHA-256 fails closed.
    tampered = tmp_path / "tampered"
    _write_valid_prebuilt_dir(tampered)
    bvh_dll = tampered / "native" / "ivn_bvh" / "ivn_bvh.dll"
    raw = bytearray(bvh_dll.read_bytes())
    raw[-1] ^= 0xFF
    bvh_dll.write_bytes(bytes(raw))
    with pytest.raises(builder.NativeDllBuildError, match="SHA-256 mismatch"):
        builder.verify_windows_native_dir(tampered, require_manifest=True)

    # Stale source_sha256 fails closed.
    stale = tmp_path / "stale"
    manifest = _write_valid_prebuilt_dir(stale)
    manifest["kernels"][0]["source_sha256"] = "0" * 64  # type: ignore[index]
    (stale / builder.MANIFEST_RELPATH).write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(builder.NativeDllBuildError, match="source_sha256 mismatch"):
        builder.verify_windows_native_dir(stale, require_manifest=True)

    # Path traversal in manifest rejected.
    trav = tmp_path / "trav"
    manifest_t = _write_valid_prebuilt_dir(trav)
    manifest_t["kernels"][0]["bundle_rel"] = "../evil/ivn_bvh.dll"  # type: ignore[index]
    (trav / builder.MANIFEST_RELPATH).write_text(json.dumps(manifest_t), encoding="utf-8")
    with pytest.raises(builder.NativeDllBuildError, match="Unsafe path segment"):
        builder.verify_windows_native_dir(trav, require_manifest=True)

    # Non-POSIX backslash / drive path in manifest rejected.
    for bad_rel in (r"native\ivn_bvh\ivn_bvh.dll", "/abs/ivn_bvh.dll", "C:ivn_bvh.dll"):
        bad_dir = tmp_path / f"bad_rel_{abs(hash(bad_rel))}"
        man = _write_valid_prebuilt_dir(bad_dir)
        man["kernels"][0]["bundle_rel"] = bad_rel  # type: ignore[index]
        (bad_dir / builder.MANIFEST_RELPATH).write_text(json.dumps(man), encoding="utf-8")
        with pytest.raises(builder.NativeDllBuildError, match="Non-POSIX or absolute"):
            builder.verify_windows_native_dir(bad_dir, require_manifest=True)

    # Explicit manifest_path missing fails closed even with require_manifest=False.
    explicit_missing = tmp_path / "explicit_missing"
    _write_valid_prebuilt_dir(explicit_missing)
    with pytest.raises(builder.NativeDllBuildError, match="Missing required manifest"):
        builder.verify_windows_native_dir(
            explicit_missing,
            manifest_path=tmp_path / "nonexistent_manifest.json",
            require_manifest=False,
        )

    # Duplicate JSON keys, NaN constants, unknown keys, invalid built_utc & host paths rejected.
    dup_dir = tmp_path / "dup_json"
    _write_valid_prebuilt_dir(dup_dir)
    (dup_dir / builder.MANIFEST_RELPATH).write_text(
        '{"schema": "dibix.windows_native_dll_manifest/1", "schema": "x"}',
        encoding="utf-8",
    )
    with pytest.raises(builder.NativeDllBuildError, match="Duplicate JSON key"):
        builder.verify_windows_native_dir(dup_dir, require_manifest=True)

    nan_dir = tmp_path / "nan_json"
    _write_valid_prebuilt_dir(nan_dir)
    (nan_dir / builder.MANIFEST_RELPATH).write_text('{"schema": NaN}', encoding="utf-8")
    with pytest.raises(builder.NativeDllBuildError, match="Non-standard JSON constant"):
        builder.verify_windows_native_dir(nan_dir, require_manifest=True)

    leak_dir = tmp_path / "leak_flag"
    man_leak = _write_valid_prebuilt_dir(leak_dir)
    man_leak["kernels"][0]["compiler_flags"] = ["/opt/build/secret"]  # type: ignore[index]
    (leak_dir / builder.MANIFEST_RELPATH).write_text(json.dumps(man_leak), encoding="utf-8")
    with pytest.raises(builder.NativeDllBuildError, match="Host path rejected"):
        builder.verify_windows_native_dir(leak_dir, require_manifest=True)
    man_leak["kernels"][0]["compiler_flags"] = [f"{chr(68)}:" + "\\build\\host"]  # type: ignore[index]
    (leak_dir / builder.MANIFEST_RELPATH).write_text(json.dumps(man_leak), encoding="utf-8")
    with pytest.raises(builder.NativeDllBuildError, match="Host path rejected"):
        builder.verify_windows_native_dir(leak_dir, require_manifest=True)

    extra_key_dir = tmp_path / "extra_key"
    man_extra = _write_valid_prebuilt_dir(extra_key_dir)
    man_extra["patient_name"] = "REDACTED"
    (extra_key_dir / builder.MANIFEST_RELPATH).write_text(json.dumps(man_extra), encoding="utf-8")
    with pytest.raises(builder.NativeDllBuildError, match="Unexpected key"):
        builder.verify_windows_native_dir(extra_key_dir, require_manifest=True)

    bad_utc_dir = tmp_path / "bad_utc"
    man_utc = _write_valid_prebuilt_dir(bad_utc_dir)
    man_utc["built_utc"] = "not-a-utc-timestamp"
    (bad_utc_dir / builder.MANIFEST_RELPATH).write_text(json.dumps(man_utc), encoding="utf-8")
    with pytest.raises(builder.NativeDllBuildError, match="Invalid built_utc"):
        builder.verify_windows_native_dir(bad_utc_dir, require_manifest=True)

    # PE non-DLL (missing IMAGE_FILE_DLL), PE32-on-AMD64 mismatch, export forwarder & dynamic CRT imports rejected.
    non_dll = tmp_path / "non_dll"
    _write_valid_prebuilt_dir(non_dll)
    (non_dll / "native" / "ivn_bvh" / "ivn_bvh.dll").write_bytes(
        _make_synthetic_pe_dll(("ivn_bvh_batch_unsigned_distance",), characteristics=0x0022)
    )
    (non_dll / builder.MANIFEST_RELPATH).unlink()
    with pytest.raises(builder.NativeDllBuildError, match="IMAGE_FILE_DLL"):
        builder.verify_windows_native_dir(non_dll, require_manifest=False)

    bad_magic = tmp_path / "bad_magic"
    _write_valid_prebuilt_dir(bad_magic)
    (bad_magic / "native" / "ivn_bvh" / "ivn_bvh.dll").write_bytes(
        _make_synthetic_pe_dll(
            ("ivn_bvh_batch_unsigned_distance",),
            machine=builder.PE_MACHINE_AMD64,
            magic=0x010B,
        )
    )
    (bad_magic / builder.MANIFEST_RELPATH).unlink()
    with pytest.raises(builder.NativeDllBuildError, match="PE32 optional header incompatible"):
        builder.verify_windows_native_dir(bad_magic, require_manifest=False)

    fwd_dir = tmp_path / "fwd_export"
    _write_valid_prebuilt_dir(fwd_dir)
    (fwd_dir / "native" / "ivn_bvh" / "ivn_bvh.dll").write_bytes(
        _make_synthetic_pe_dll(("ivn_bvh_batch_unsigned_distance",), forward_export_index=0)
    )
    (fwd_dir / builder.MANIFEST_RELPATH).unlink()
    with pytest.raises(builder.NativeDllBuildError, match="Forwarded PE export"):
        builder.verify_windows_native_dir(fwd_dir, require_manifest=False)

    dyn_crt = tmp_path / "dyn_crt"
    _write_valid_prebuilt_dir(dyn_crt)
    (dyn_crt / "native" / "ivn_bvh" / "ivn_bvh.dll").write_bytes(
        _make_synthetic_pe_dll(
            builder.NATIVE_KERNELS[0].exported_symbols,
            imports=("KERNEL32.dll", "libwinpthread-1.dll"),
        )
    )
    (dyn_crt / builder.MANIFEST_RELPATH).unlink()
    with pytest.raises(builder.NativeDllBuildError, match="dynamically imports non-OS runtime"):
        builder.verify_windows_native_dir(dyn_crt, require_manifest=False)

    # Pure OS DLL imports pass cleanly.
    os_imp = tmp_path / "os_imp"
    man_os = _write_valid_prebuilt_dir(os_imp)
    os_dll_bytes = _make_synthetic_pe_dll(
        builder.NATIVE_KERNELS[0].exported_symbols,
        imports=("KERNEL32.dll", "msvcrt.dll"),
    )
    (os_imp / "native" / "ivn_bvh" / "ivn_bvh.dll").write_bytes(os_dll_bytes)
    man_os["kernels"][0]["bytes"] = len(os_dll_bytes)  # type: ignore[index]
    man_os["kernels"][0]["sha256"] = hashlib.sha256(os_dll_bytes).hexdigest()  # type: ignore[index]
    (os_imp / builder.MANIFEST_RELPATH).write_text(json.dumps(man_os), encoding="utf-8")
    assert builder.verify_windows_native_dir(os_imp, require_manifest=True)["status"] == "PASS"

    # Response-file '@' and newline injection rejected in compiler argv builder.
    spec0 = builder.NATIVE_KERNELS[0]
    with pytest.raises(builder.NativeDllBuildError, match="Unsafe compiler"):
        builder.build_compiler_command(
            spec0,
            toolchain="msvc",
            compiler_exe="cl.exe",
            source_path="@evil.rsp",
            output_path="out.dll",
        )
    with pytest.raises(builder.NativeDllBuildError, match="Unsafe compiler"):
        builder.build_compiler_command(
            spec0,
            toolchain="msvc",
            compiler_exe="cl.exe",
            source_path="a.cpp",
            output_path="out.dll",
            obj_dir="bad\ndir",
        )


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX symlink check")
def test_symlink_rejection_in_verify_and_build(tmp_path: Path) -> None:
    real_dir = tmp_path / "real"
    _write_valid_prebuilt_dir(real_dir)

    link_root = tmp_path / "link_root"
    link_root.symlink_to(real_dir, target_is_directory=True)
    with pytest.raises(builder.NativeDllBuildError, match="symlink/reparse point"):
        builder.verify_windows_native_dir(link_root, require_manifest=True)

    sym_dll_dir = tmp_path / "sym_dll"
    _write_valid_prebuilt_dir(sym_dll_dir)
    real_dll = tmp_path / "outside.dll"
    target_dll = sym_dll_dir / "native" / "ivn_bvh" / "ivn_bvh.dll"
    shutil.move(str(target_dll), str(real_dll))
    target_dll.symlink_to(real_dll)
    with pytest.raises(builder.NativeDllBuildError, match="symlink/reparse point"):
        builder.verify_windows_native_dir(sym_dll_dir, require_manifest=True)

    sym_man_dir = tmp_path / "sym_man"
    _write_valid_prebuilt_dir(sym_man_dir)
    outside_man = tmp_path / "outside_manifest.json"
    man_path = sym_man_dir / builder.MANIFEST_RELPATH
    shutil.move(str(man_path), str(outside_man))
    man_path.symlink_to(outside_man)
    with pytest.raises(builder.NativeDllBuildError, match="symlink/reparse point"):
        builder.verify_windows_native_dir(sym_man_dir, require_manifest=True)

    with pytest.raises(builder.NativeDllBuildError, match="symlink/reparse point"):
        builder.build_windows_native_dlls(link_root, toolchain="msvc")

    # Dot-dot traversal through a symlink dir must NOT bypass ancestor reparse checks.
    good_sibling = tmp_path / "good_sibling"
    _write_valid_prebuilt_dir(good_sibling)
    bypass_verify = link_root / ".." / "good_sibling"
    with pytest.raises(builder.NativeDllBuildError, match="symlink/reparse point"):
        builder.verify_windows_native_dir(bypass_verify, require_manifest=True)
    with pytest.raises(builder.NativeDllBuildError, match="symlink/reparse point"):
        builder.build_windows_native_dlls(link_root / ".." / "out_escape", toolchain="msvc")


def test_simulated_windows_build_emits_manifest_and_leaves_no_obj_or_lib(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_dir = tmp_path / "staged_win"
    seen_cmds: List[List[str]] = []

    def _fake_run(
        cmd: Sequence[str],
        *,
        cwd: Path | None = None,
        timeout: int = 300,
    ) -> subprocess.CompletedProcess[str]:
        del cwd, timeout
        argv = list(cmd)
        seen_cmds.append(argv)
        out_arg = argv[argv.index("-o") + 1]
        out_path = Path(out_arg)
        src_name = Path(argv[argv.index("-o") - 1]).stem
        spec = next(s for s in builder.NATIVE_KERNELS if s.name == src_name)
        out_path.write_bytes(_make_synthetic_pe_dll(spec.exported_symbols))
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(builder, "detect_windows_toolchain", lambda preferred="auto": ("mingw", "mock-mingw-g++"))
    monkeypatch.setattr(builder, "_run_cmd", _fake_run)

    manifest = builder.build_windows_native_dlls(out_dir, toolchain="mingw", strict_warnings=True)
    assert manifest["schema"] == builder.MANIFEST_SCHEMA
    assert manifest["toolchain"] == "mingw"
    assert len(seen_cmds) == 3

    manifest_raw = (out_dir / builder.MANIFEST_RELPATH).read_text(encoding="utf-8")
    assert str(tmp_path) not in manifest_raw
    assert str(ROOT) not in manifest_raw

    # Only the 3 DLLs + 1 manifest exist under out_dir/native (zero .obj/.lib/.pdb).
    produced = sorted(p.relative_to(out_dir).as_posix() for p in (out_dir / "native").rglob("*") if p.is_file())
    assert produced == sorted(
        [
            builder.MANIFEST_RELPATH,
            "native/ivn_bvh/ivn_bvh.dll",
            "native/ivn_guide_vox/ivn_guide_vox.dll",
            "native/ivn_selfint/ivn_selfint.dll",
        ]
    )

    verified = builder.verify_windows_native_dir(out_dir, require_manifest=True)
    assert verified["status"] == "PASS"

    # Existing directory at output DLL path fails closed before invoking compiler.
    bad_out = tmp_path / "bad_out_dir"
    (bad_out / "native" / "ivn_bvh" / "ivn_bvh.dll").mkdir(parents=True)
    with pytest.raises(builder.NativeDllBuildError, match="not a regular file"):
        builder.build_windows_native_dlls(bad_out, toolchain="mingw")


# ---------------------------------------------------------------------------
# 4. Real host C++17 compile into tmp_path with 0 warnings + wrapper load
# ---------------------------------------------------------------------------
@pytest.mark.skipif(
    sys.platform != "win32" and shutil.which("clang++") is None and shutil.which("g++") is None,
    reason="No host C++17 compiler available",
)
def test_host_compile_all_three_cpp17_sources_zero_warnings_and_ctypes_load(tmp_path: Path) -> None:
    out_dir = tmp_path / "host_native"
    report = builder.verify_host_native_build(out_dir=out_dir, strict_warnings=True)
    assert report["status"] == "PASS"
    assert len(report["kernels"]) == 3

    for entry in report["kernels"]:
        assert entry["warnings"] == "", f"Unexpected warnings for {entry['name']}: {entry['warnings']}"
        assert entry["bytes"] > 0

    bvh_lib = out_dir / "native" / "ivn_bvh" / _bvh_native.default_library_filename()
    selfint_lib = out_dir / "native" / "ivn_selfint" / _selfint_native.default_library_filename()
    vox_lib = out_dir / "native" / "ivn_guide_vox" / _guide_vox_native.default_library_filename()
    assert bvh_lib.is_file() and selfint_lib.is_file() and vox_lib.is_file()

    assert _bvh_native.bvh_available(lib_path=bvh_lib) is True
    loaded_bvh = ctypes.CDLL(str(bvh_lib))
    for sym in (
        "ivn_bvh_batch_unsigned_distance",
        "ivn_bvh_winding_numbers",
        "ivn_bvh_batch_ray_first_hit",
        "ivn_bvh_ray_create",
        "ivn_bvh_ray_destroy",
        "ivn_bvh_ray_query",
    ):
        assert getattr(loaded_bvh, sym, None) is not None, f"Missing host symbol {sym!r}"
    assert _selfint_native.selfint_available(lib_path=selfint_lib) is True
    assert _selfint_native.selfint_subset_available(lib_path=selfint_lib) is True
    assert _guide_vox_native.guide_vox_available(lib_path=vox_lib) is True


# ---------------------------------------------------------------------------
# 5. Installer pipeline wiring, Vietnamese manuals & zero tracked binaries
# ---------------------------------------------------------------------------
def test_build_installer_ps1_wires_native_dlls_and_manuals_cleanly() -> None:
    raw = BUILD_PS1.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    assert b"\r\n" in raw and b"\n" not in raw.replace(b"\r\n", b"")
    text = raw.decode("ascii")

    for required in (
        '[string]$NativeDllDir = ""',
        "[switch]$BuildNativeDlls",
        '[string]$NativeToolchain = "auto"',
        "[switch]$RequireNativeDlls",
        "Specify either -NativeDllDir or -BuildNativeDlls, not both.",
        "-cnotmatch '^(auto|msvc|clang-cl|mingw)\\z'",
        "GetFullPath($NativeDllDir).TrimEnd('\\')",
        "Test-ReparseInChain $srcNative",
        "Test-IsReparsePoint $StagedNativeManifestPath",
        "Test-IsReparsePoint $fullDll",
        "scripts\\build_windows_native_dlls.py",
        "--build --toolchain $NativeToolchain --out-dir $StagingDir --arch x86_64",
        "--verify-dir $NativeDllDir --require-manifest",
        "--verify-dir $StagingDir --require-manifest",
        "dibix.windows_native_dll_manifest/1",
        "native\\ivn_bvh\\ivn_bvh.dll",
        "native\\ivn_selfint\\ivn_selfint.dll",
        "native\\ivn_guide_vox\\ivn_guide_vox.dll",
        "native\\NATIVE_DLL_MANIFEST.json",
        "docs\\manual",
        "native_dlls_bundled = [bool]$NativeDllsBundled",
        "native_dll_required = [bool]$RequireNativeDlls",
        "native_dll_toolchain = $NativeDllToolchainUsed",
        "native_dll_manifest_sha256 = $NativeDllManifestSha",
        "native_dll_files = $NativeDllFiles",
        "manuals_bundled = [bool]$ManualsBundled",
        "manual_files = $ManualFiles",
        'schema = "dibix.windows_build_manifest/2"',
    ):
        assert required in text, f"Missing {required!r} in build_installer.ps1"

    # Extract and test the docs\manual\*.md allowlist regex directly.
    m = re.search(r"\$relNorm -match '([^']+)'", text)
    assert m is not None
    docs_re = re.compile(m.group(1), re.IGNORECASE)
    assert docs_re.match(r"docs\manual\dibix_implant_clinician_manual_vi.md") is not None
    assert docs_re.match(r"docs\manual\dibix_clinic_deployment_windows_vi.md") is not None
    assert docs_re.match(r"docs\audit\internal.md") is None
    assert docs_re.match(r"docs\manual\sub\extra.md") is None
    assert docs_re.match(r"docs\manual\notes.txt") is None


def test_dibix_studio_iss_and_readme_bundle_native_dlls_and_manuals() -> None:
    iss_raw = INNO_ISS.read_bytes()
    assert not iss_raw.startswith(b"\xef\xbb\xbf")
    iss_text = iss_raw.decode("ascii")
    sections = _parse_ini_sections(iss_text)

    install_del = "\n".join(sections.get("installdelete", []))
    assert r"{app}\native" in install_del
    assert r"{app}\docs\manual" in install_del

    files_lines = sections.get("files", [])
    native_lines = [ln for ln in files_lines if r"{#StagingDir}\native\*" in ln]
    manual_lines = [ln for ln in files_lines if r"{#StagingDir}\docs\manual\*.md" in ln]
    assert len(native_lines) == 1
    assert r'DestDir: "{app}\native"' in native_lines[0]
    assert "skipifsourcedoesntexist" in native_lines[0]
    for excl in ("*.obj", "*.lib", "*.exp", "*.pdb"):
        assert excl in native_lines[0]
    assert len(manual_lines) == 1
    assert r'DestDir: "{app}\docs\manual"' in manual_lines[0]
    assert "skipifsourcedoesntexist" in manual_lines[0]
    assert "recursesubdirs" not in manual_lines[0]

    icons_text = "\n".join(sections.get("icons", []))
    assert "DIBIX_IMPLANT_CLINICIAN_MANUAL_VI.md" in icons_text
    assert "DIBIX_CLINIC_DEPLOYMENT_WINDOWS_VI.md" in icons_text
    assert "FileExists(" in icons_text

    uninstall_text = "\n".join(sections.get("uninstalldelete", []))
    assert r'Name: "{app}\native"' in uninstall_text
    assert r'Name: "{app}\docs"' in uninstall_text

    readme_text = README_PKG.read_text(encoding="utf-8")
    for tok in (
        "build_windows_native_dlls.py",
        "NATIVE_DLL_MANIFEST.json",
        "-BuildNativeDlls",
        "-NativeDllDir",
        "-RequireNativeDlls",
        "docs\\manual\\*.md",
        "--host-verify",
    ):
        assert tok in readme_text, f"Missing {tok!r} in README_PACKAGING.md"


def test_required_vietnamese_manuals_present_and_zero_tracked_binaries() -> None:
    expected_manuals = (
        "DIBIX_IMPLANT_CLINICIAN_MANUAL_VI.md",
        "DIBIX_CLINIC_DEPLOYMENT_WINDOWS_VI.md",
        "DIBIX_DEMO_SCRIPT_VI.md",
    )
    assert MANUAL_DIR.is_dir() and not MANUAL_DIR.is_symlink()
    for name in expected_manuals:
        p = MANUAL_DIR / name
        assert p.is_file() and not p.is_symlink(), f"Missing or symlinked manual: {name}"
        content = p.read_text(encoding="utf-8")
        assert len(content.strip()) > 1000

    # Zero compiled native binaries tracked in git.
    proc = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files"],
        env={**os.environ, "PYTHONUTF8": "1"},
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    tracked_bins = [
        line
        for line in proc.stdout.splitlines()
        if line.lower().endswith((".dll", ".dylib", ".so", ".lib", ".obj", ".pdb"))
    ]
    assert tracked_bins == [], f"Forbidden tracked native binaries in git: {tracked_bins}"


# ---------------------------------------------------------------------------
# 6. Python 3.9 AST, portability & Windows-readiness self-checks
# ---------------------------------------------------------------------------
def test_new_python_files_py39_ast_portability_and_windows_readiness() -> None:
    for py_file in (BUILDER_PY, THIS_TEST):
        src = py_file.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=py_file.name, feature_version=(3, 9))
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler):
                assert node.type is not None, f"Bare except in {py_file.name}:{node.lineno}"
        assert check_portability.scan_file(py_file, ROOT) == []
        assert check_windows_readiness.scan_file(py_file, ROOT) == []
