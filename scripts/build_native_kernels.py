"""Build all three C++17 kernels in their runtime discovery directories.

Compilation uses only the standard library and the host compiler. Verification
imports the project's runtime bindings, so use a Python environment with NumPy.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import stat
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from native.ivn_bvh import build_bvh
from native.ivn_guide_vox import build_guide_vox
from native.ivn_selfint import build_selfint


KERNELS = {
    "ivn_bvh": (build_bvh.build_bvh, build_bvh.default_library_filename()),
    "ivn_selfint": (build_selfint.build_selfint, build_selfint.default_library_filename()),
    "ivn_guide_vox": (build_guide_vox.build_guide_vox, build_guide_vox.default_library_filename()),
}


_DARWIN_SYSTEM_SYMLINKS = {
    Path("/tmp"): Path("/private/tmp"),
    Path("/var"): Path("/private/var"),
    Path("/etc"): Path("/private/etc"),
}


def _is_canonical_darwin_root_symlink(path: Path) -> bool:
    if sys.platform != "darwin":
        return False
    expected = _DARWIN_SYSTEM_SYMLINKS.get(path)
    if expected is None:
        return False
    try:
        link_target = os.readlink(path)
        resolved_link = Path(os.path.normpath(os.path.join(str(path.parent), link_target)))
        parent_info = expected.parent.lstat()
        real_info = expected.lstat()
    except OSError:
        return False
    return (
        resolved_link == expected
        and stat.S_ISDIR(parent_info.st_mode)
        and not stat.S_ISLNK(parent_info.st_mode)
        and stat.S_ISDIR(real_info.st_mode)
        and not stat.S_ISLNK(real_info.st_mode)
    )


def _validate_target(target: Path) -> None:
    # Inspect the original path component by component, before resolving it.
    for path in (*reversed(target.parents), target):
        try:
            info = path.lstat()
        except FileNotFoundError:
            continue
        is_link = bool(
            stat.S_ISLNK(info.st_mode)
            or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        )
        if is_link:
            if path != target and _is_canonical_darwin_root_symlink(path):
                continue
            raise ValueError("Refusing symlink or reparse point in output path")
        expected = stat.S_ISREG if path == target else stat.S_ISDIR
        if not expected(info.st_mode):
            raise ValueError("Invalid output directory or non-regular target")


def _build(targets, arch):
    # Stage on the same filesystem. A compiler failure preserves existing
    # kernels, and an in-use library is never truncated during a rebuild.
    with ExitStack() as stack:
        staged = {}
        for name, target in targets.items():
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = stack.enter_context(TemporaryDirectory(dir=target.parent))
            build, _ = KERNELS[name]
            staged[name] = build(out_dir=Path(tmp), arch=arch)
        for name, target in targets.items():
            _validate_target(target)
            staged[name].replace(target)


def _verify(targets):
    from ivn import _bvh_native, _guide_vox_native, _selfint_native

    # Explicit targets prevent a stale environment override or fallback
    # search path from concealing a missing or incompatible library.
    _bvh_native.load_bvh_library(targets["ivn_bvh"])
    _selfint_native.load_selfint_library(targets["ivn_selfint"])
    _guide_vox_native.load_guide_vox_library(targets["ivn_guide_vox"])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("native", "arm64", "x86_64", "universal"),
                        default="universal" if sys.platform == "darwin" else "native",
                        help="Build target (default universal on macOS, native elsewhere)")
    parser.add_argument("--out-dir", type=Path, help="Use one isolated directory for all three kernels")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Load existing libraries without rebuilding")
    mode.add_argument("--verify", action="store_true", help="Build and then load all three libraries")
    parser.add_argument("--json", action="store_true", help="Print only a path-free JSON summary")
    args = parser.parse_args(argv)
    summary = {"ok": False, "built": False, "verified": False,
               "libraries": {name: item[1] for name, item in KERNELS.items()}}
    try:
        out = args.out_dir.expanduser() if args.out_dir is not None else None
        targets = {name: (out or ROOT / "native" / name) / filename
                   for name, (_, filename) in KERNELS.items()}
        for target in targets.values():
            _validate_target(target)
        if not args.check:
            _build(targets, args.arch)
            summary.update(built=True, arch=args.arch)
        if args.check or args.verify:
            _verify(targets)
            summary["verified"] = True
        summary["ok"] = True
    except (OSError, RuntimeError, ValueError, ImportError, AttributeError) as exc:
        summary["error"] = type(exc).__name__
        if not args.json:
            print(f"Build or verification failed: {exc}", file=sys.stderr)
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
