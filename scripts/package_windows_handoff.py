"""Build a reproducible source handoff, or audit it without Git or extraction."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import subprocess
import sys
import tempfile
from typing import Optional
import zipfile
import zlib

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ivn.atomic_io import atomic_replace_with_retry
from scripts.dibix_windows_package_check import REQUIRED_LAUNCHER_FILES, REQUIRED_PACKAGE_ENTRYPOINTS

PREFIX = "DIBIX_Studio/"
MANIFEST = PREFIX + "HANDOFF_MANIFEST.json"
SCHEMA = "dibix.windows_handoff_manifest/1"
STAMP = (2026, 1, 1, 0, 0, 0)
REQUIRED = set(REQUIRED_LAUNCHER_FILES + REQUIRED_PACKAGE_ENTRYPOINTS)
ROOT_FILES = {"pyproject.toml", "THIRD_PARTY.md", "ENVIRONMENT.md", ".gitignore"}
GUIDES = {
    "docs/RUNBOOK_WINDOWS_FRIEND_TEST_VI.md",
    "docs/qa/WINDOWS_DAY1_SUPERVISOR_PLAYBOOK_VI.md",
}
# These legacy bundle probes embed a developer home directory even on other hosts.
LOCAL_PROBES = {
    "tests/test_v2_167_guide_bridge_strength_and_cantilever_wing_qc.py",
    "tests/test_v2_216_adapter_gbr_tenting_qc.py",
}
RESERVED = re.compile(r"(?:con|conin\$|conout\$|prn|aux|nul|com[1-9¹²³]|lpt[1-9¹²³])", re.I)
FORBIDDEN = re.compile(r'[<>:"\\|?*\x00-\x1f\x7f-\x9f]')
BINARY_SUFFIXES = {
    ".dll", ".dylib", ".so", ".o", ".obj", ".a", ".lib", ".pdb", ".exp", ".exe",
    ".pyd", ".pyc", ".pdf", ".dcm", ".dicom", ".nrrd", ".nii", ".gz", ".bsp",
    ".stl", ".ply", ".npz", ".npy", ".zip", ".7z", ".pth", ".bin", ".sqlite",
}


class HandoffError(ValueError):
    """A stable reason code safe to display to the operator."""


class Parser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, "INVALID_ARGUMENTS\n")


def _allowed(rel: str) -> bool:
    if rel in ROOT_FILES or rel in GUIDES or re.fullmatch(r"requirements[^/]*\.txt", rel):
        return True
    path = PurePosixPath(rel)
    suffix = path.suffix.casefold()
    lower = rel.casefold()
    if (suffix in BINARY_SUFFIXES or ".so." in lower or rel in LOCAL_PROBES
            or lower.endswith(".local.json") or any(
                p in {"demo_bundles", "bundles", "screenshots", ".git", "__pycache__"}
                or p.startswith("real_") for p in lower.split("/")[:-1])):
        return False
    if rel.startswith("native/"):
        return (suffix in {".cpp", ".h", ".hpp"} or path.name == "CMakeLists.txt"
                or path.name.startswith("README")
                or bool(re.fullmatch(r"native/[^/]+/build_[^/]*\.py", rel)))
    if rel.startswith("packaging/windows/"):
        return suffix in {".c", ".rc", ".iss", ".ps1", ".ico", ".png", ".md"}
    if rel.startswith("config/"):
        return (not lower.startswith(("config/catalogs/pdfs/", "config/catalogs/local/",
                                      "config/catalogs/staging/"))
                and (not path.name.casefold().startswith("real_") or path.name.endswith("_TEMPLATE.json"))
                and suffix in {".json", ".csv", ".md", ".txt", ".yaml", ".yml", ".toml"})
    if rel.startswith(("ivn/", "slicer/ImplantVN/", "scripts/", "tests/")):
        return ((not path.name.casefold().startswith("real_") or suffix == ".py")
                and suffix in {".py", ".pyi", ".json", ".md", ".txt", ".csv", ".bat", ".ps1",
                               ".command", ".sh", ".toml", ".yaml", ".yml", ".ui", ".qrc"})
    return False


def _check_name(name: str) -> None:
    if len(name) > 180 or len(name.encode("utf-16-le")) > 360 or not name.startswith(PREFIX):
        raise HandoffError("INVALID_ENTRY_PATH")
    for part in name.split("/"):
        if (not part or part.endswith((" ", ".")) or FORBIDDEN.search(part)
                or RESERVED.fullmatch(part.split(".")[0].rstrip(" "))):
            raise HandoffError("INVALID_ENTRY_PATH")
    if name != MANIFEST and not _allowed(name[len(PREFIX):]):
        raise HandoffError("OUTSIDE_ALLOWLIST")


def _darwin_root_link(path: Path) -> bool:
    if sys.platform != "darwin" or path.as_posix() not in {"/tmp", "/var", "/etc"}:
        return False
    expected = Path("/private") / path.name
    try:
        return (path.parent / os.readlink(path) == expected
                and stat.S_ISDIR(expected.parent.lstat().st_mode)
                and stat.S_ISDIR(expected.lstat().st_mode))
    except OSError:
        return False


def _check_chain(path: Path) -> Path:
    absolute = Path.cwd() / path
    for part in (*reversed(absolute.parents), absolute):
        try:
            info = part.lstat()
        except FileNotFoundError:
            continue
        if getattr(info, "st_file_attributes", 0) & 0x400 or getattr(info, "st_reparse_tag", 0):
            raise HandoffError("LINK_OR_REPARSE_POINT")
        if stat.S_ISLNK(info.st_mode) and (part == absolute or not _darwin_root_link(part)):
            raise HandoffError("LINK_OR_REPARSE_POINT")
    return absolute.resolve()


def _check_data(name: str, data: bytes, root: Optional[Path] = None) -> None:
    if data.startswith((b"%PDF-", b"MZ")) or data[128:132] == b"DICM":
        raise HandoffError("FORBIDDEN_BINARY")
    if name.casefold().endswith((".ps1", ".bat")):
        rest = data.replace(b"\r\n", b"")
        if not data.isascii() or b"\r\n" not in data or b"\n" in rest or b"\r" in rest or b"\0" in data:
            raise HandoffError("WINDOWS_SCRIPT_ENCODING")
    # Only the builder knows which home and repository paths must stay private.
    if root is None:
        return
    # Cover both Windows separators, escaped JSON paths and NUL-padded text.
    text = data.decode("utf-8", "replace").replace("\0", "").replace("\\", "/").casefold()
    text = text.replace("//", "/")
    for directory in (Path.home(), root):
        if directory.as_posix().casefold() in text:
            raise HandoffError("HOST_PATH")


def _git(root: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=root, shell=False, capture_output=True, check=True,
        env={**os.environ, "PYTHONUTF8": "1"},
    )
    return result.stdout.decode("utf-8")


def _clean_head(root: Path) -> str:
    status = _git(root, "status", "--porcelain", "-z", "--untracked-files=all", "--no-renames")
    if any(_allowed(row[3:]) for row in status.split("\0") if row):
        raise HandoffError("DIRTY_ALLOWLIST")
    return _git(root, "rev-parse", "--verify", "HEAD").strip()


def _record(name: str, data: bytes) -> dict:
    return {"path": name, "size_bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def _manifest(head: str, files: list) -> bytes:
    value = {"schema": SCHEMA, "git_head_sha": head, "files": files}
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2) + "\n").encode("utf-8")


def _write(zipped: zipfile.ZipFile, name: str, data: bytes) -> None:
    info = zipfile.ZipInfo(name, STAMP)
    info.create_system = 3
    info.external_attr = (stat.S_IFREG | 0o644) << 16
    zipped.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED)


def verify_zip(path: Path, repo_root: Path = ROOT) -> dict:
    """Verify archive invariants independently of the recipient's home or repo_root."""
    seen = set()
    folders = {}
    files = []
    raw_manifest = None
    with zipfile.ZipFile(path) as archive:
        if archive.comment or sum(i.file_size for i in archive.infolist()) > 512 * 1024**2:
            raise HandoffError("INVALID_ARCHIVE")
        for item in archive.infolist():
            name = item.filename
            _check_name(name)
            if (item.orig_filename != name or item.date_time != STAMP or item.extra or item.comment
                    or item.external_attr & 0x410
                    or stat.S_IFMT(item.external_attr >> 16) not in (0, stat.S_IFREG)):
                raise HandoffError("INVALID_ENTRY_METADATA")
            key = name.casefold()
            if key in seen or key in folders:
                raise HandoffError("PATH_COLLISION")
            seen.add(key)
            for folder in PurePosixPath(name).parents:
                parent = str(folder)
                k = parent.casefold()
                if k in seen or folders.setdefault(k, parent) != parent:
                    raise HandoffError("PATH_COLLISION")
            data = archive.read(item)
            _check_data(name, data)
            if name == MANIFEST:
                raw_manifest = data
            else:
                files.append(_record(name, data))
    if not raw_manifest or REQUIRED - {f["path"][len(PREFIX):] for f in files}:
        raise HandoffError("MISSING_REQUIRED_ENTRY")
    manifest = json.loads(raw_manifest.decode("utf-8"))
    head = manifest.get("git_head_sha") if isinstance(manifest, dict) else None
    # Canonical bytes also reject duplicate fields, unlisted files and unexpected metadata.
    if (not isinstance(head, str) or not re.fullmatch(r"[a-f0-9]{40}(?:[a-f0-9]{24})?", head)
            or raw_manifest != _manifest(head, sorted(files, key=lambda f: f["path"]))):
        raise HandoffError("MANIFEST_MISMATCH")
    return {"ok": True, "git_head_sha": head, "file_count": len(files)}


def build_zip(repo_root: Path, out: Path) -> dict:
    root = _check_chain(repo_root)
    dest = _check_chain(out)
    if _git(root, "rev-parse", "--show-prefix").strip():
        raise HandoffError("NOT_REPO_ROOT")
    head = _clean_head(root)
    tracked = set(_git(root, "ls-files", "-z").split("\0"))
    if dest.is_relative_to(root):
        rel = dest.relative_to(root)
        if rel.as_posix() in tracked or ".git" in rel.parts or _allowed(rel.as_posix()):
            raise HandoffError("INVALID_DESTINATION")
    dest.parent.mkdir(parents=True, exist_ok=True)
    _check_chain(dest)
    files = []
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
        staged = Path(tmp.name)
    try:
        with zipfile.ZipFile(staged, "w") as archive:
            for rel in sorted(tracked):
                if not _allowed(rel):
                    # A tracked directory link is a single Git entry, often without a suffix.
                    if rel.startswith(("ivn/", "slicer/ImplantVN/", "scripts/", "config/",
                                       "native/", "packaging/windows/", "tests/")):
                        _check_chain(root / rel)
                    continue
                name = PREFIX + rel
                _check_name(name)
                source = _check_chain(root / rel)
                if not source.is_file() or not source.is_relative_to(root):
                    raise HandoffError("INVALID_SOURCE")
                data = source.read_bytes()
                _check_data(name, data, root)
                files.append(_record(name, data))
                _write(archive, name, data)
            manifest = _manifest(head, files)
            _check_data(MANIFEST, manifest, root)
            _write(archive, MANIFEST, manifest)
        result = verify_zip(staged)
        if _clean_head(root) != head:
            raise HandoffError("HEAD_CHANGED")
        _check_chain(dest)
        atomic_replace_with_retry(staged, dest)
        return result
    finally:
        staged.unlink(missing_ok=True)


def main(argv=None) -> int:
    parser = Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--repo-root", type=Path, default=ROOT)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--out", type=Path)
    action.add_argument("--verify-zip", type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.verify_zip:
            result = verify_zip(args.verify_zip)
        else:
            result = build_zip(args.repo_root, args.out)
    except HandoffError as exc:
        result = {"ok": False, "error": str(exc)}
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError, zipfile.BadZipFile,
            zipfile.LargeZipFile, EOFError, OverflowError, zlib.error):
        result = {"ok": False, "error": "HANDOFF_FAILED"}
    print(json.dumps(result, allow_nan=False) if args.json else "OK" if result["ok"] else result["error"])
    return 0 if result["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
