"""Collect non-PHI diagnostic logs into a portable zip archive.

Enforces a strict text-extension allowlist (``TEXT_EXTENSIONS``), excludes
anything under ``cases/`` and forbidden clinical/imaging/mesh extensions, and
rejects any file with DICOM ``DICM`` magic bytes at offset 128-131.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

FORBIDDEN_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".dcm",
        ".dicom",
        ".stl",
        ".ply",
        ".obj",
        ".nii",
        ".nrrd",
        ".nhdr",
        ".mha",
        ".mhd",
        ".png",
        ".jpg",
        ".jpeg",
        ".bmp",
        ".tif",
        ".tiff",
    }
)

TEXT_EXTENSIONS: frozenset[str] = frozenset(
    {".txt", ".log", ".json", ".md", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".csv"}
)

DICOM_MAGIC_OFFSET = 128
DICOM_MAGIC = b"DICM"

_UTF8_REEXEC_ENV = "_IVN_UTF8_REEXEC"
_FILE_ATTRIBUTE_REPARSE_POINT = 0x0400

_POSIX_HOME_ROOTS = ("Users", "home")
_HOME_PATH_RE = re.compile(
    r"(?:[A-Za-z]:\\"
    + "Users"
    + r"\\[^\\/\s\"']+|/(?:"
    + "|".join(_POSIX_HOME_ROOTS)
    + r")/[^/\s\"']+)",
    re.IGNORECASE,
)
_WIN_ABS_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_])[A-Za-z]:[\\/][^\r\n\"'<>|]+",
)
_POSIX_PATIENT_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_])/(?:var|tmp|mnt|media|Volumes|data|clinic|patients|cases)/[^\s\"']+",
    re.IGNORECASE,
)
_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+(?![A-Za-z0-9.-])"
)
_PHI_KV_RE = re.compile(
    r"(?i)(?<![A-Za-z])("
    r"patient(?:[\s_.-]*(?:name|id|birth[\s_.-]*date|dob|phone|address|mrn|ssn|comment))?"
    r"|benh[\s_.-]*nhan|ho[\s_.-]*(?:va[\s_.-]*)?ten|ngay[\s_.-]*sinh"
    r"|full[\s_.-]*name|(?:first|last|given|family|sur)[\s_.-]*name"
    r"|cccd|cmnd|mrn|ssn|dob|sdt|phone|tel"
    r")(\s*[:=]\s*)([^\r\n,;}'\"]+)"
)
_PHONE_RE = re.compile(
    r"(?<![\d.])(?:\+\d{8,15}|(?:84|0)[1-9]\d{8,9}|(?:\+\d{1,3}[\s.-]+)?(?:\(0\d{1,4}\)|0\d{1,3})[\s.-]+\d{2,4}(?:[\s.-]+\d{2,4}){1,3})(?!\d)(?!\.\d)"
)
_NATIONAL_ID_RE = re.compile(r"(?<![A-Za-z0-9._-])\d{9,15}(?![A-Za-z0-9._-])")
_PHI_BASENAME_RE = re.compile(r"(?i)(?:patient|benh[_ -]?nhan|cccd|cmnd|mrn|ssn|dob)[_-][A-Za-z0-9_-]+")


def _configure_utf8_streams() -> None:
    """Reconfigure stdout/stderr to UTF-8 so Windows cp1252 consoles never crash."""
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


def _ensure_utf8_mode() -> int | None:
    """Re-exec under ``-X utf8`` with ``PYTHONUTF8=1`` when launched directly without UTF-8 mode."""
    if bool(getattr(sys.flags, "utf8_mode", 0)) or os.environ.get(_UTF8_REEXEC_ENV) == "1":
        return None
    if not sys.executable or not sys.argv:
        return None
    proc = subprocess.run(
        [sys.executable, "-X", "utf8", *sys.argv],
        env={**os.environ, _UTF8_REEXEC_ENV: "1", "PYTHONUTF8": "1"},
        check=False,
    )
    return int(proc.returncode)


def _is_reparse_or_symlink(path: Path) -> bool:
    try:
        if path.is_symlink():
            return True
        st = path.lstat()
        attrs = getattr(st, "st_file_attributes", 0)
        if isinstance(attrs, int) and (attrs & _FILE_ATTRIBUTE_REPARSE_POINT):
            return True
        if getattr(st, "st_reparse_tag", 0):
            return True
    except OSError:
        return False
    return False


def _has_symlink_in_chain(path: Path, *, stop_at: Path | None = None) -> bool:
    """Return True if *path* or any parent inside *stop_at* is a symlink / NTFS reparse point."""
    if _is_reparse_or_symlink(path):
        return True
    if stop_at is None:
        return False
    try:
        rel = path.relative_to(stop_at)
    except ValueError:
        try:
            rel = path.resolve().relative_to(stop_at.resolve())
        except (ValueError, OSError):
            return False
    cur = stop_at
    if _is_reparse_or_symlink(cur):
        return True
    for part in rel.parts:
        cur = cur / part
        if _is_reparse_or_symlink(cur):
            return True
    return False


def is_forbidden_path(path: Path, repo_root: Path | None = None) -> tuple[bool, str | None]:
    """Return (True, reason) if path is inside cases/ or has a forbidden extension."""
    parts_to_check: list[tuple[str, ...]] = []
    if repo_root is not None:
        try:
            rel = path.resolve().relative_to(repo_root.resolve())
            parts_to_check.append(rel.parts)
        except (ValueError, OSError):
            parts_to_check.append(path.parts)
            try:
                parts_to_check.append(path.resolve().parts)
            except OSError:
                pass
    else:
        parts_to_check.append(path.parts)
        try:
            parts_to_check.append(path.resolve().parts)
        except OSError:
            pass

    for parts in parts_to_check:
        if any(part.lower() == "cases" for part in parts):
            return True, "inside cases/ directory"

    name_lower = path.name.lower()
    if name_lower.endswith(".nii.gz"):
        return True, "forbidden extension .nii.gz"

    for suffix in path.suffixes:
        if suffix.lower() in FORBIDDEN_EXTENSIONS:
            return True, f"forbidden extension {suffix.lower()}"

    return False, None


def has_dicom_magic(path: Path) -> bool:
    """Return True if path has DICOM 'DICM' magic bytes at offset 128..131."""
    if not path.is_file():
        return False
    try:
        with path.open("rb") as fh:
            header = fh.read(DICOM_MAGIC_OFFSET + len(DICOM_MAGIC))
    except OSError:
        return False
    return (
        len(header) >= DICOM_MAGIC_OFFSET + len(DICOM_MAGIC)
        and header[DICOM_MAGIC_OFFSET : DICOM_MAGIC_OFFSET + len(DICOM_MAGIC)] == DICOM_MAGIC
    )


def _check_candidate_file(
    path: Path,
    repo_root: Path | None = None,
    *,
    allowed_root: Path | None = None,
) -> tuple[bool, str | None]:
    """Return (True, reason) if candidate file must be skipped, else (False, None)."""
    if _has_symlink_in_chain(path, stop_at=allowed_root or repo_root):
        return True, "symlink_rejected"
    if allowed_root is not None:
        try:
            root_res = allowed_root.resolve()
            path_res = path.resolve()
            if path_res != root_res and root_res not in path_res.parents:
                return True, "outside_allowed_root"
        except OSError:
            return True, "outside_allowed_root"
    forbidden, reason = is_forbidden_path(path, repo_root=repo_root)
    if forbidden:
        return True, reason or "forbidden"
    if path.is_file() and has_dicom_magic(path):
        return True, "dicom_magic"
    if path.suffix.lower() not in TEXT_EXTENSIONS:
        return True, "not_allowlisted"
    return False, None


def sanitize_text(text: str) -> str:
    """Redact home directory paths, non-home paths, emails, phones, national IDs, and PHI markers."""
    result = text
    try:
        home = str(Path.home())
        if home:
            result = result.replace(home, "<USER_HOME>")
            result = result.replace(home.replace("\\", "/"), "<USER_HOME>")
            result = result.replace(home.replace("/", "\\"), "<USER_HOME>")
    except RuntimeError:
        pass
    result = _HOME_PATH_RE.sub("<USER_HOME>", result)
    result = _WIN_ABS_PATH_RE.sub("<REDACTED_PATH>", result)
    result = _POSIX_PATIENT_PATH_RE.sub("<REDACTED_PATH>", result)
    result = _PHI_KV_RE.sub(r"\1\2<REDACTED_PHI>", result)
    result = _EMAIL_RE.sub("<REDACTED_EMAIL>", result)
    result = _PHONE_RE.sub("<REDACTED_PHONE>", result)
    result = _NATIONAL_ID_RE.sub("<REDACTED_ID>", result)
    return result


def _safe_skipped_display(raw_path: str) -> str:
    """Format a skipped file for console output using only its sanitized basename (never directory paths)."""
    p = Path(raw_path)
    name = p.name or "<REDACTED>"
    if _PHI_BASENAME_RE.search(name):
        return f"<REDACTED_FILE>{''.join(p.suffixes)}"
    return sanitize_text(name)


def sanitize_json_value(value: Any) -> Any:
    """Recursively sanitize strings inside parsed JSON structures."""
    if isinstance(value, str):
        return sanitize_text(value)
    if isinstance(value, list):
        return [sanitize_json_value(item) for item in value]
    if isinstance(value, dict):
        return {str(k): sanitize_json_value(v) for k, v in value.items()}
    return value


def _run_command(cmd: list[str], cwd: Path, timeout: int = 30) -> subprocess.CompletedProcess[str] | None:
    try:
        return subprocess.run(
            cmd,
            cwd=str(cwd),
            env={**os.environ, "PYTHONUTF8": "1"},
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None


def collect_git_info(repo_root: Path) -> tuple[str, str]:
    """Return (short_commit, git_commit_txt_content)."""
    head_proc = _run_command(["git", "rev-parse", "HEAD"], cwd=repo_root, timeout=10)
    short_proc = _run_command(["git", "rev-parse", "--short", "HEAD"], cwd=repo_root, timeout=10)

    if head_proc is None or head_proc.returncode != 0 or short_proc is None or short_proc.returncode != 0:
        content = "commit: unknown\nbranch: unknown\nstatus: unavailable (not a git repository)\n"
        return "unknown", content

    full_hash = head_proc.stdout.strip()
    short_hash = short_proc.stdout.strip()

    branch_proc = _run_command(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=repo_root, timeout=10)
    branch = branch_proc.stdout.strip() if branch_proc and branch_proc.returncode == 0 else "unknown"

    status_proc = _run_command(["git", "status", "--short"], cwd=repo_root, timeout=15)
    safe_status_lines: list[str] = []
    untracked_count = 0
    if status_proc and status_proc.returncode == 0:
        for raw_line in status_proc.stdout.splitlines():
            if not raw_line.strip():
                continue
            if raw_line.startswith("?? "):
                untracked_count += 1
                continue
            path_part = raw_line[3:].strip().strip('"')
            if " -> " in path_part:
                parts = [Path(p.strip()) for p in path_part.split(" -> ", 1)]
            else:
                parts = [Path(path_part)]
            if any(is_forbidden_path(p, repo_root=repo_root)[0] for p in parts):
                continue
            safe_status_lines.append(sanitize_text(raw_line))
    if untracked_count:
        safe_status_lines.append(f"?? <{untracked_count} untracked paths redacted>")

    status_block = "\n".join(safe_status_lines) if safe_status_lines else "(clean)"
    content = (
        f"commit: {full_hash}\n"
        f"short_commit: {short_hash}\n"
        f"branch: {branch}\n"
        f"status:\n{status_block}\n"
    )
    return short_hash, content


def collect_pip_freeze(repo_root: Path) -> str:
    """Return current Python version and pip freeze output."""
    header = f"python: {sys.version.splitlines()[0]}\nexecutable: {sanitize_text(sys.executable)}\n"
    proc = _run_command([sys.executable, "-m", "pip", "freeze"], cwd=repo_root, timeout=30)
    if proc is None:
        return header + "\n[pip freeze unavailable]\n"
    if proc.returncode != 0:
        err = sanitize_text((proc.stderr or proc.stdout or "").strip())
        return header + f"\n[pip freeze failed: {err}]\n"
    return header + "\n" + sanitize_text(proc.stdout)


def _load_workstation_report(
    repo_root: Path,
    explicit_path: Path | None,
    skipped: list[tuple[str, str]],
) -> bytes | None:
    candidates: list[Path] = []
    if explicit_path is not None:
        candidates.append(explicit_path)
    else:
        candidates.extend(
            [
                repo_root / "scripts" / "workstation_report.json",
                repo_root / "workstation_report.json",
            ]
        )

    for candidate in candidates:
        if not candidate.is_file():
            forbidden, reason = is_forbidden_path(candidate, repo_root=repo_root)
            if forbidden:
                skipped.append((str(candidate), reason or "forbidden"))
            continue
        skip, reason = _check_candidate_file(candidate, repo_root=repo_root)
        if skip:
            skipped.append((str(candidate), reason or "forbidden"))
            continue
        raw = candidate.read_text(encoding="utf-8", errors="replace")
        try:
            parsed = json.loads(raw)
            sanitized = sanitize_json_value(parsed)
            formatted = json.dumps(sanitized, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        except json.JSONDecodeError:
            formatted = sanitize_text(raw)
        return formatted.encode("utf-8")
    return None


def _load_optional_log(
    path: Path | None,
    repo_root: Path,
    skipped: list[tuple[str, str]],
) -> bytes | None:
    if path is None:
        return None
    if not path.is_file():
        forbidden, reason = is_forbidden_path(path, repo_root=repo_root)
        if forbidden:
            skipped.append((str(path), reason or "forbidden"))
        return None
    skip, reason = _check_candidate_file(path, repo_root=repo_root)
    if skip:
        skipped.append((str(path), reason or "forbidden"))
        return None
    text = path.read_text(encoding="utf-8", errors="replace")
    return sanitize_text(text).encode("utf-8")


def _run_pytest_capture(repo_root: Path) -> bytes:
    proc = _run_command([sys.executable, "-m", "pytest", "-q"], cwd=repo_root, timeout=300)
    if proc is None:
        return b"[pytest execution failed to start]\n"
    combined = (
        f"$ python -m pytest -q\n"
        f"returncode: {proc.returncode}\n\n"
        f"{proc.stdout}"
    )
    if proc.stderr:
        combined += f"\n--- stderr ---\n{proc.stderr}"
    return sanitize_text(combined).encode("utf-8")


def _collect_extra_files(
    extra_inputs: list[Path],
    scanned_dirs: list[Path],
    repo_root: Path,
    already_handled: set[Path],
    skipped: list[tuple[str, str]],
) -> dict[str, bytes]:
    collected: dict[str, bytes] = {}
    used_names: set[str] = set()

    def _add_file(file_path: Path, archive_rel: str, *, allowed_root: Path | None = None) -> None:
        if _is_reparse_or_symlink(file_path):
            skipped.append((_safe_skipped_display(str(file_path)), "symlink_rejected"))
            return
        try:
            resolved = file_path.resolve()
        except OSError:
            resolved = file_path
        if resolved in already_handled:
            return

        skip, reason = _check_candidate_file(file_path, repo_root=repo_root, allowed_root=allowed_root)
        if skip:
            skipped.append((_safe_skipped_display(str(file_path)), reason or "forbidden"))
            return

        already_handled.add(resolved)
        arc_name = f"extra/{archive_rel}".replace("\\", "/")
        if arc_name in used_names:
            stem = Path(arc_name).stem
            suffix = Path(arc_name).suffix
            parent = Path(arc_name).parent
            idx = 2
            while True:
                candidate = (parent / f"{stem}_{idx}{suffix}").as_posix()
                if candidate not in used_names:
                    arc_name = candidate
                    break
                idx += 1
        used_names.add(arc_name)

        text = file_path.read_text(encoding="utf-8", errors="replace")
        collected[arc_name] = sanitize_text(text).encode("utf-8")

    for item in extra_inputs:
        if _is_reparse_or_symlink(item):
            skipped.append((_safe_skipped_display(str(item)), "symlink_rejected"))
            continue
        forbidden, reason = is_forbidden_path(item, repo_root=repo_root)
        if forbidden:
            skipped.append((_safe_skipped_display(str(item)), reason or "forbidden"))
            continue
        if item.is_dir():
            for child in sorted(item.rglob("*")):
                if _is_reparse_or_symlink(child):
                    skipped.append((_safe_skipped_display(str(child)), "symlink_rejected"))
                    continue
                if child.is_file():
                    try:
                        rel = child.relative_to(item).as_posix()
                    except ValueError:
                        rel = child.name
                    _add_file(child, rel, allowed_root=item)
        elif item.is_file():
            _add_file(item, item.name, allowed_root=item.parent)

    for log_dir in scanned_dirs:
        if _is_reparse_or_symlink(log_dir):
            skipped.append((_safe_skipped_display(str(log_dir)), "symlink_rejected"))
            continue
        if not log_dir.is_dir():
            continue
        forbidden_dir, reason = is_forbidden_path(log_dir, repo_root=repo_root)
        if forbidden_dir:
            skipped.append((_safe_skipped_display(str(log_dir)), reason or "forbidden"))
            continue
        for child in sorted(log_dir.rglob("*")):
            if _is_reparse_or_symlink(child):
                skipped.append((_safe_skipped_display(str(child)), "symlink_rejected"))
                continue
            if child.is_file():
                try:
                    rel = child.relative_to(log_dir).as_posix()
                except ValueError:
                    rel = child.name
                _add_file(child, f"logs/{rel}", allowed_root=repo_root)

    return collected


def build_bundle(
    repo_root: Path,
    out_dir: Path,
    workstation_report: Path | None = None,
    pytest_log: Path | None = None,
    traceback_path: Path | None = None,
    run_pytest: bool = False,
    extra: list[Path] | None = None,
    dry_run: bool = False,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Assemble safe log entries and write zip unless dry_run is True."""
    repo_root = repo_root.resolve()
    now = now_utc or datetime.now(timezone.utc)
    timestamp_tag = now.strftime("%Y%m%d-%H%M")

    short_commit, git_commit_txt = collect_git_info(repo_root)
    zip_path = out_dir / f"{timestamp_tag}-{short_commit}.zip"

    entries: dict[str, bytes] = {
        "git_commit.txt": git_commit_txt.encode("utf-8"),
        "pip_freeze.txt": collect_pip_freeze(repo_root).encode("utf-8"),
    }
    skipped: list[tuple[str, str]] = []
    already_handled: set[Path] = set()

    for p in (workstation_report, pytest_log, traceback_path):
        if p is not None and p.exists():
            try:
                already_handled.add(p.resolve())
            except OSError:
                pass

    ws_bytes = _load_workstation_report(repo_root, workstation_report, skipped)
    if ws_bytes is not None:
        entries["workstation_report.json"] = ws_bytes

    pytest_bytes = _load_optional_log(pytest_log, repo_root, skipped)
    if pytest_bytes is not None:
        entries["pytest_output.txt"] = pytest_bytes
    elif run_pytest:
        entries["pytest_output.txt"] = _run_pytest_capture(repo_root)

    tb_bytes = _load_optional_log(traceback_path, repo_root, skipped)
    if tb_bytes is not None:
        entries["traceback.txt"] = tb_bytes

    scanned_dirs = [repo_root / "logs"]
    extra_entries = _collect_extra_files(
        extra_inputs=extra or [],
        scanned_dirs=scanned_dirs,
        repo_root=repo_root,
        already_handled=already_handled,
        skipped=skipped,
    )
    entries.update(extra_entries)

    # Final defense-in-depth allowlist, denylist, and DICOM magic check over every archive member.
    safe_entries: dict[str, bytes] = {}
    for arc_name, payload in entries.items():
        arc_path = Path(arc_name)
        forbidden, reason = is_forbidden_path(arc_path)
        if forbidden:
            skipped.append((arc_name, reason or "forbidden"))
        elif (
            len(payload) >= DICOM_MAGIC_OFFSET + len(DICOM_MAGIC)
            and payload[DICOM_MAGIC_OFFSET : DICOM_MAGIC_OFFSET + len(DICOM_MAGIC)] == DICOM_MAGIC
        ):
            skipped.append((arc_name, "dicom_magic"))
        elif arc_path.suffix.lower() not in TEXT_EXTENSIONS:
            skipped.append((arc_name, "not_allowlisted"))
        else:
            safe_entries[arc_name] = payload

    included_list = sorted([*safe_entries.keys(), "manifest.json"])
    manifest = {
        "created_utc": now.isoformat(),
        "commit": short_commit,
        "included_files": included_list,
        "excluded_count": len(skipped),
        "allowed_extensions": sorted(TEXT_EXTENSIONS),
        "excluded_extensions": sorted([*FORBIDDEN_EXTENSIONS, ".nii.gz"]),
    }
    safe_entries["manifest.json"] = (
        json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    ).encode("utf-8")

    if not dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            for arc_name in sorted(safe_entries.keys()):
                zf.writestr(arc_name, safe_entries[arc_name])
        zip_path.write_bytes(buf.getvalue())

    return {
        "zip_path": zip_path,
        "commit": short_commit,
        "included_files": sorted(safe_entries.keys()),
        "skipped": skipped,
        "dry_run": dry_run,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    default_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Collect non-PHI diagnostic logs into a zip archive."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output directory for the log zip (default: <repo-root>/logs).",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=default_root,
        help="Repository root directory.",
    )
    parser.add_argument(
        "--workstation-report",
        type=Path,
        default=None,
        help="Optional path to workstation_report.json.",
    )
    parser.add_argument(
        "--pytest-log",
        type=Path,
        default=None,
        help="Optional path to an existing pytest output log.",
    )
    parser.add_argument(
        "--traceback",
        type=Path,
        default=None,
        help="Optional path to a traceback text file.",
    )
    parser.add_argument(
        "--run-pytest",
        action="store_true",
        help="Run pytest -q and bundle its output as pytest_output.txt.",
    )
    parser.add_argument(
        "--extra",
        type=Path,
        action="extend",
        nargs="+",
        default=[],
        help="Extra safe non-PHI files or directories to inspect and include if allowed.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print files that would be bundled and skipped without creating a zip.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    _configure_utf8_streams()
    args = parse_args(argv)
    repo_root = args.repo_root.resolve()
    out_dir = args.out if args.out is not None else (repo_root / "logs")

    result = build_bundle(
        repo_root=repo_root,
        out_dir=out_dir,
        workstation_report=args.workstation_report,
        pytest_log=args.pytest_log,
        traceback_path=args.traceback,
        run_pytest=args.run_pytest,
        extra=args.extra,
        dry_run=args.dry_run,
    )

    if args.dry_run:
        print(f"[DRY RUN] Target archive: {result['zip_path'].name}")
    else:
        print(f"Created log archive: {result['zip_path'].name}")

    print("Included files:")
    for name in result["included_files"]:
        print(f"  + {name}")

    print(f"Skipped forbidden files ({len(result['skipped'])}):")
    for skipped_path, reason in result["skipped"]:
        print(f"  - {_safe_skipped_display(str(skipped_path))} ({reason})")

    return 0


if __name__ == "__main__":
    _reexec = _ensure_utf8_mode()
    if _reexec is not None:
        raise SystemExit(_reexec)
    raise SystemExit(main())
