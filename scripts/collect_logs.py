"""Collect non-PHI diagnostic logs into a portable zip archive.

Enforces a strict text-extension allowlist (``TEXT_EXTENSIONS``), excludes
anything under ``cases/`` and forbidden clinical/imaging/mesh extensions, and
rejects any file with DICOM ``DICM`` magic bytes at offset 128-131.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import unicodedata
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePath, PurePosixPath, PureWindowsPath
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
_IS_JUNCTION = getattr(os.path, "isjunction", None)
_ALLOWED_OS_ROOT_SYMLINKS: dict[str, dict[str, str]] = {
    "darwin": {"/var": "private/var", "/tmp": "private/tmp", "/etc": "private/etc"},
    "linux": {"/bin": "usr/bin", "/sbin": "usr/sbin", "/lib": "usr/lib", "/lib64": "usr/lib64"},
}

_POSIX_HOME_ROOTS = ("Users", "home")
_POSIX_SCRUB_ROOTS = (
    "private",
    "var",
    "tmp",
    "mnt",
    "media",
    "Volumes",
    "srv",
    "opt",
    "etc",
    "root",
    "run",
    "nfs",
    "net",
    "share",
    "shares",
    "storage",
    "data",
    "clinic",
    "patients",
    "cases",
)
_PATH_CONT_PAT = r"(?:(?!:\s)[^\r\n\"'<>|;\]}])*"
_HOME_PATH_RE = re.compile(
    r"(?:[A-Za-z]:[\\/]+"
    + "Users"
    + r"(?![A-Za-z0-9_])(?:[\\/]"
    + _PATH_CONT_PAT
    + r")?|(?<![A-Za-z0-9_.\u00C0-\u1EFF:/])/(?:"
    + "|".join(_POSIX_HOME_ROOTS)
    + r")/"
    + r"(?:(?!:\s)[^\r\n\"'<>|;\]}])+)",
    re.IGNORECASE,
)
_UNC_PATH_RE = re.compile(
    r"(?:\\\\+[^\\/\s\r\n\"'<>|;\]}]+[\\/](?:(?!:\s)[^\r\n\"'<>|;\]}])+"
    r"|(?<![A-Za-z0-9_:])//[^/\s\r\n\"'<>|;\]}]+/(?:(?!:\s)[^\r\n\"'<>|;\]}])+)"
)
_WIN_ABS_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_])[A-Za-z]:[\\/](?:(?!:\s)[^\r\n\"'<>|;\]}])+",
)
_POSIX_PATIENT_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_.\u00C0-\u1EFF:/])/(?:"
    + "|".join(_POSIX_SCRUB_ROOTS)
    + r")/(?:(?!:\s)[^\r\n\"'<>|;\]}])+",
    re.IGNORECASE,
)
_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+(?![A-Za-z0-9.-])"
)
_DICOM_PATIENT_TAG_RE = re.compile(
    r"(?i)(\(\s*0010\s*,\s*[0-9a-f]{4}\s*\)[^:\[\r\n]*(?:[:]\s*|\[))([^\r\n\]]+)"
)
_PHI_KEY_CORE_PAT = (
    r"patient(?:'s)?(?:[\s_.-]*(?:name|id|uid|code|birth[\s_.-]*date|dob|phone|tel|mobile|email|address|mrn|ssn|sex|gender|age|comments?|info|notes?))?(?:[\s_.-]+(?:PN|LO|DA|SH|CS|AS|LT|ST|UT))?"
    r"|(?:mã[\s_.-]*|ma[\s_.-]*|tên[\s_.-]*|ten[\s_.-]*)?(?:bệnh[\s_.-]*nhân|benh[\s_.-]*nhan)"
    r"|(?:mã|ma|tên|ten)[\s_.-]*bn"
    r"|họ[\s_.-]*(?:và[\s_.-]*)?tên|ho[\s_.-]*(?:va[\s_.-]*)?ten"
    r"|ngày[\s_.-]*sinh|ngay[\s_.-]*sinh|năm[\s_.-]*sinh|nam[\s_.-]*sinh|birth[\s_.-]*date"
    r"|full[\s_.-]*name|(?:first|last|given|family|middle|sur)[\s_.-]*name"
    r"|căn[\s_.-]*cước(?:[\s_.-]*công[\s_.-]*dân)?|can[\s_.-]*cuoc(?:[\s_.-]*cong[\s_.-]*dan)?"
    r"|(?:số[\s_.-]*)?điện[\s_.-]*thoại|(?:so[\s_.-]*)?dien[\s_.-]*thoai"
    r"|địa[\s_.-]*chỉ|dia[\s_.-]*chi"
    r"|cccd|cmnd|mrn|ssn|dob|sđt|sdt|phone(?:[\s_.-]*number)?|tel(?:ephone)?|mobile"
)
_PHI_KV_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9_\u00C0-\u1EFF])"
    r"(?P<key>(?:" + _PHI_KEY_CORE_PAT + r")[\"']?)"
    r"(?P<sep>\s*[:=]\s*)"
    r"(?:\"(?P<dq>[^\"\r\n]*)\"|'(?P<sq>[^'\r\n]*)'|(?P<uq>[^\s\r\n,;}'\"][^\r\n,;}'\"]*))"
)
_PHI_JSON_KEY_EXACT_RE = re.compile(r"(?i)^(?:" + _PHI_KEY_CORE_PAT + r"|email|address)$")
_PHI_JSON_KEY_TOKEN_RE = re.compile(
    r"(?i)(?:^|[\s_.-]|(?<=[a-z0-9])(?=[A-Z]))(?:"
    r"patient|benh[\s_.-]*nhan|bệnh[\s_.-]*nhân|ho[\s_.-]*(?:va[\s_.-]*)?ten"
    r"|họ[\s_.-]*(?:và[\s_.-]*)?tên|ngay[\s_.-]*sinh|ngày[\s_.-]*sinh"
    r"|birth[\s_.-]*date|full[\s_.-]*name|first[\s_.-]*name|last[\s_.-]*name"
    r"|given[\s_.-]*name|family[\s_.-]*name|surname|cccd|cmnd|mrn|ssn|dob|sđt|sdt|hsba"
    r")(?:$|[\s_.-]|[A-Z0-9])"
)
_PHONE_RE = re.compile(
    r"(?<![\d.])(?:"
    r"\+\d{8,15}"
    r"|(?:84|0)[1-9]\d{8,9}"
    r"|(?:\(\+\d{1,3}\)|\+\d{1,3})[\s.-]*(?:\(0?\d{1,4}\)|0?\d{1,4})[\s.-]+\d{2,4}(?:[\s.-]+\d{2,4}){1,3}"
    r"|(?:\(0\d{1,4}\)|0[1-9]\d{0,3})[\s.-]+\d{2,4}(?:[\s.-]+\d{2,4}){1,3}"
    r")(?!\d)(?!\.\d)"
)
_PREFIXED_PHI_ID_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9])(?:cccd|cmnd|mrn|ssn|hsba|patient[_-]?id|pid|bn|id)[_:-]+\d[\d-]{3,19}(?![A-Za-z0-9])"
)
_NATIONAL_ID_RE = re.compile(r"(?<![A-Za-z0-9.])\d{9,15}(?![A-Za-z0-9.])")
_PHI_BASENAME_RE = re.compile(
    r"(?:(?i:patient|benh[\s_.-]*nhan|bệnh[\s_.-]*nhân"
    r"|ho[\s_.-]*(?:va[\s_.-]*)?ten|họ[\s_.-]*(?:và[\s_.-]*)?tên"
    r"|ngay[\s_.-]*sinh|ngày[\s_.-]*sinh"
    r"|cccd|cmnd|mrn|ssn|dob|hsba)"
    r"(?:[\s_.-]+[A-Za-z0-9\u00C0-\u1EFF]|[0-9])"
    r"|(?:Patient|BenhNhan|BệnhNhân)[A-Z0-9\u00C0-\u1EFF])"
)
_KNOWN_STRIP_EXTS: frozenset[str] = FORBIDDEN_EXTENSIONS | TEXT_EXTENSIONS | frozenset({".gz", ".npz", ".bin"})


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


def _is_allowed_os_root_symlink(path: Path) -> bool:
    """Allow only canonical OS root aliases (e.g. macOS /var -> private/var, /tmp -> private/tmp)."""
    allowed = _ALLOWED_OS_ROOT_SYMLINKS.get(sys.platform)
    if not allowed:
        return False
    expected = allowed.get(path.as_posix())
    if expected is None:
        return False
    try:
        target = os.readlink(path)
    except OSError:
        return False
    return str(target).lstrip("/") == expected


def _is_reparse_or_symlink(path: Path) -> bool:
    try:
        if path.is_symlink():
            return True
        if callable(_IS_JUNCTION) and _IS_JUNCTION(path):
            return True
        st = path.lstat()
        attrs = getattr(st, "st_file_attributes", 0)
        if isinstance(attrs, int) and (attrs & _FILE_ATTRIBUTE_REPARSE_POINT):
            return True
        if getattr(st, "st_reparse_tag", 0):
            return True
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError:
        return True
    return False


def _has_dotdot(path: Path) -> bool:
    return ".." in path.parts or ".." in str(path).replace("\\", "/").split("/")


def _has_symlink_in_chain(path: Path, *, stop_at: Path | None = None) -> bool:
    """Return True if *path* or ANY lexical ancestor from filesystem root is a symlink / reparse point."""
    _ = stop_at
    lex = path if path.is_absolute() else (_HOST_PATH_CLS.cwd() / path)
    if _is_reparse_or_symlink(lex) and not _is_allowed_os_root_symlink(lex):
        return True
    anchor = lex.anchor
    cur = _HOST_PATH_CLS(anchor) if anchor else _HOST_PATH_CLS("/")
    parts = lex.parts[1:] if anchor else lex.parts
    for part in parts:
        if part in ("", "."):
            continue
        if part == "..":
            if _is_reparse_or_symlink(cur) and not _is_allowed_os_root_symlink(cur):
                return True
            cur = cur.parent
            continue
        cur = cur / part
        if _is_reparse_or_symlink(cur) and not _is_allowed_os_root_symlink(cur):
            return True
    return False


def _normalize_os_root_parts(path: Path) -> tuple[str, ...]:
    lex = path if path.is_absolute() else (_HOST_PATH_CLS.cwd() / path)
    parts = list(lex.parts)
    allowed = _ALLOWED_OS_ROOT_SYMLINKS.get(sys.platform)
    if allowed and len(parts) >= 2 and parts[0] == "/":
        root_alias = "/" + parts[1]
        expected = allowed.get(root_alias)
        if expected and _is_allowed_os_root_symlink(_HOST_PATH_CLS(root_alias)):
            parts = ["/", *expected.split("/"), *parts[2:]]
    return tuple(parts)


def _lexically_starts_inside(path: Path, root: Path) -> bool:
    p_parts = _normalize_os_root_parts(path)
    r_parts = _normalize_os_root_parts(root)
    if len(p_parts) < len(r_parts):
        return False
    return tuple(x.lower() for x in p_parts[: len(r_parts)]) == tuple(x.lower() for x in r_parts)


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
    if _has_dotdot(path):
        return True, "outside_allowed_root"
    if _has_symlink_in_chain(path, stop_at=allowed_root or repo_root):
        return True, "symlink_rejected"
    if allowed_root is not None:
        if _has_dotdot(allowed_root) or _has_symlink_in_chain(allowed_root):
            return True, "symlink_rejected"
        try:
            root_res = allowed_root.resolve()
            path_res = path.resolve()
            if root_res not in path_res.parents:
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


def _replace_phi_kv(match: re.Match[str]) -> str:
    prefix = f"{match.group('key')}{match.group('sep')}"
    if match.group("dq") is not None:
        return f'{prefix}"<REDACTED_PHI>"'
    if match.group("sq") is not None:
        return f"{prefix}'<REDACTED_PHI>'"
    return f"{prefix}<REDACTED_PHI>"


def sanitize_text(text: str) -> str:
    """Redact home directory paths, non-home/UNC paths, emails, phones, national IDs, and PHI markers."""
    result = unicodedata.normalize("NFC", text)
    try:
        try:
            home_obj = Path.home()
        except (NotImplementedError, OSError):
            home_obj = _HOST_PATH_CLS.home()
        home = str(home_obj)
        if home and home not in ("/", "\\"):
            for variant in {home, home.replace("\\", "/"), home.replace("/", "\\")}:
                home_re = re.compile(
                    re.escape(variant) + r"(?![A-Za-z0-9_.-])(?:[\\/]" + _PATH_CONT_PAT + r")?"
                )
                result = home_re.sub("<USER_HOME>", result)
    except RuntimeError:
        pass
    result = _HOME_PATH_RE.sub("<USER_HOME>", result)
    result = _UNC_PATH_RE.sub("<REDACTED_PATH>", result)
    result = _WIN_ABS_PATH_RE.sub("<REDACTED_PATH>", result)
    result = _POSIX_PATIENT_PATH_RE.sub("<REDACTED_PATH>", result)
    result = _DICOM_PATIENT_TAG_RE.sub(r"\1<REDACTED_PHI>", result)
    result = _PHI_KV_RE.sub(_replace_phi_kv, result)
    result = _EMAIL_RE.sub("<REDACTED_EMAIL>", result)
    result = _PHONE_RE.sub("<REDACTED_PHONE>", result)
    result = _PREFIXED_PHI_ID_RE.sub("<REDACTED_ID>", result)
    result = _NATIONAL_ID_RE.sub("<REDACTED_ID>", result)
    return result


def _is_phi_filename(name: str) -> bool:
    norm = unicodedata.normalize("NFC", name)
    stem = norm
    while True:
        sfx = PurePosixPath(stem).suffix.lower()
        if sfx and sfx in _KNOWN_STRIP_EXTS and PurePosixPath(stem).stem:
            stem = PurePosixPath(stem).stem
        else:
            break
    return bool(
        _PHI_BASENAME_RE.search(stem)
        or _EMAIL_RE.search(norm)
        or _PHONE_RE.search(stem)
        or _PREFIXED_PHI_ID_RE.search(stem)
        or _NATIONAL_ID_RE.search(stem)
    )


def _sanitize_rel_path_for_bundle(rel_posix: str) -> str:
    """Scrub/hash any PHI filename or directory segment in a relative bundle/git path."""
    raw_parts = [seg for seg in rel_posix.replace("\\", "/").split("/") if seg]
    safe_parts: list[str] = []
    for idx, seg in enumerate(raw_parts):
        if _is_phi_filename(seg):
            digest = hashlib.sha256(
                unicodedata.normalize("NFC", seg).encode("utf-8", errors="replace")
            ).hexdigest()[:8]
            is_leaf = idx == len(raw_parts) - 1
            suffix = PurePosixPath(seg).suffix.lower() if is_leaf else ""
            safe_parts.append(f"redacted_{digest}{suffix}")
        else:
            safe_parts.append(sanitize_text(seg))
    return "/".join(safe_parts) if safe_parts else "redacted"


def _safe_skipped_display(raw_path: str) -> str:
    """Format a skipped file for console output using only its sanitized basename (never directory paths)."""
    p = PurePath(raw_path)
    name = p.name or "<REDACTED>"
    if _is_phi_filename(name):
        return f"<REDACTED_FILE>{''.join(p.suffixes)}"
    return sanitize_text(name)


def _is_phi_json_key(key: str) -> bool:
    norm = unicodedata.normalize("NFC", key.strip())
    if not norm:
        return False
    return bool(_PHI_JSON_KEY_EXACT_RE.match(norm) or _PHI_JSON_KEY_TOKEN_RE.search(norm))


def _redact_phi_json_subtree(value: Any) -> Any:
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {sanitize_text(str(k)): _redact_phi_json_subtree(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_redact_phi_json_subtree(item) for item in value]
    return "<REDACTED_PHI>"


def sanitize_json_value(value: Any) -> Any:
    """Recursively sanitize strings, PHI keys, and non-finite floats inside parsed JSON structures."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, str):
        return sanitize_text(value)
    if isinstance(value, list):
        return [sanitize_json_value(item) for item in value]
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for k, v in value.items():
            k_str = str(k)
            safe_k = sanitize_text(k_str)
            if _is_phi_json_key(k_str):
                out[safe_k] = _redact_phi_json_subtree(v)
            else:
                out[safe_k] = sanitize_json_value(v)
        return out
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


def _unescape_git_quoted_path(token: str) -> str:
    """Unquote and decode C-escaped / octal-UTF-8 git porcelain path tokens."""
    stripped = token.strip()
    if len(stripped) < 2 or stripped[0] != '"' or stripped[-1] != '"':
        return stripped
    inner = stripped[1:-1]
    buf = bytearray()
    idx = 0
    n = len(inner)
    escape_map = {
        "\\": ord("\\"),
        '"': ord('"'),
        "n": ord("\n"),
        "r": ord("\r"),
        "t": ord("\t"),
        "a": 0x07,
        "b": 0x08,
        "f": 0x0C,
        "v": 0x0B,
    }
    while idx < n:
        ch = inner[idx]
        if ch == "\\" and idx + 1 < n:
            nxt = inner[idx + 1]
            if (
                idx + 3 < n
                and nxt in "0123"
                and inner[idx + 2] in "01234567"
                and inner[idx + 3] in "01234567"
            ):
                buf.append(int(inner[idx + 1 : idx + 4], 8))
                idx += 4
                continue
            if nxt in escape_map:
                buf.append(escape_map[nxt])
                idx += 2
                continue
            buf.extend(nxt.encode("utf-8"))
            idx += 2
            continue
        buf.extend(ch.encode("utf-8"))
        idx += 1
    return buf.decode("utf-8", errors="replace")


def _split_git_status_paths(path_expr: str) -> list[str]:
    """Split a git status --short path field into [path] or [old_path, new_path] accurately."""
    s = path_expr.strip()
    if not s:
        return []
    if s.startswith('"'):
        idx = 1
        escaped = False
        end_quote = -1
        while idx < len(s):
            ch = s[idx]
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                end_quote = idx
                break
            idx += 1
        if end_quote != -1:
            first = _unescape_git_quoted_path(s[: end_quote + 1])
            rest = s[end_quote + 1 :]
            if rest.startswith(" -> "):
                return [first, _unescape_git_quoted_path(rest[4:])]
            return [first]
    if " -> " in s:
        left, right = s.split(" -> ", 1)
        return [_unescape_git_quoted_path(left), _unescape_git_quoted_path(right)]
    return [_unescape_git_quoted_path(s)]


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
    branch = sanitize_text(branch_proc.stdout.strip()) if branch_proc and branch_proc.returncode == 0 else "unknown"

    status_proc = _run_command(["git", "status", "--short"], cwd=repo_root, timeout=15)
    safe_status_lines: list[str] = []
    untracked_count = 0
    if status_proc and status_proc.returncode == 0:
        for raw_line in status_proc.stdout.splitlines():
            if not raw_line.strip():
                continue
            if raw_line.startswith(("?? ", "!! ")):
                untracked_count += 1
                continue
            xy = raw_line[:2]
            raw_paths = _split_git_status_paths(raw_line[3:])
            if not raw_paths:
                continue
            if any(is_forbidden_path(_HOST_PATH_CLS(p), repo_root=repo_root)[0] for p in raw_paths):
                continue
            safe_paths = [_sanitize_rel_path_for_bundle(p) for p in raw_paths]
            if len(safe_paths) == 2:
                safe_status_lines.append(f"{xy} {safe_paths[0]} -> {safe_paths[1]}")
            else:
                safe_status_lines.append(f"{xy} {safe_paths[0]}")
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


_HOST_PATH_CLS = type(Path())


def _default_workstation_report_candidates(repo_root: Path) -> list[Path]:
    """Return workstation_report.json discovery locations aligned with workstation_check.py."""
    candidates: list[Path] = [
        repo_root / "scripts" / "workstation_report.json",
        repo_root / "workstation_report.json",
    ]
    is_win = os.name == "nt" or sys.platform == "win32"
    raw_local = (os.environ.get("LOCALAPPDATA") or "").strip() if is_win else ""
    if is_win and raw_local and (
        PureWindowsPath(raw_local).is_absolute() or PurePosixPath(raw_local).is_absolute()
    ):
        if sys.platform != "win32" and PurePosixPath(raw_local).is_absolute():
            base_local: Path = _HOST_PATH_CLS(raw_local)
        else:
            try:
                base_local = Path(raw_local)
            except (NotImplementedError, OSError):
                base_local = _HOST_PATH_CLS(raw_local)
        candidates.append(base_local / "DIBIX Studio" / "logs" / "workstation_report.json")
    try:
        try:
            home_dir = Path.home()
        except (NotImplementedError, OSError):
            home_dir = _HOST_PATH_CLS.home()
        candidates.append(home_dir / "DIBIX_Studio_logs" / "workstation_report.json")
    except RuntimeError:
        candidates.append(_HOST_PATH_CLS(tempfile.gettempdir()) / "DIBIX_Studio_logs" / "workstation_report.json")
    return candidates


def _format_json_or_text_bytes(raw: str) -> bytes:
    try:
        parsed = json.loads(raw)
        sanitized = sanitize_json_value(parsed)
        formatted = json.dumps(sanitized, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    except (json.JSONDecodeError, ValueError, TypeError):
        formatted = sanitize_text(raw)
    return formatted.encode("utf-8")


def _load_workstation_report(
    repo_root: Path,
    explicit_path: Path | None,
    skipped: list[tuple[str, str]],
    already_handled: set[Path] | None = None,
) -> bytes | None:
    candidates: list[Path] = (
        [explicit_path] if explicit_path is not None else _default_workstation_report_candidates(repo_root)
    )

    for candidate in candidates:
        if _has_dotdot(candidate):
            skipped.append((_safe_skipped_display(str(candidate)), "outside_allowed_root"))
            continue
        if _has_symlink_in_chain(candidate, stop_at=repo_root):
            if explicit_path is not None or _is_reparse_or_symlink(candidate):
                skipped.append((_safe_skipped_display(str(candidate)), "symlink_rejected"))
            continue
        if not candidate.is_file():
            forbidden, reason = is_forbidden_path(candidate, repo_root=repo_root)
            if forbidden:
                skipped.append((_safe_skipped_display(str(candidate)), reason or "forbidden"))
            continue
        skip, reason = _check_candidate_file(candidate, repo_root=repo_root)
        if skip:
            skipped.append((_safe_skipped_display(str(candidate)), reason or "forbidden"))
            continue
        if already_handled is not None:
            try:
                already_handled.add(candidate.resolve())
            except OSError:
                pass
        raw = candidate.read_text(encoding="utf-8", errors="replace")
        return _format_json_or_text_bytes(raw)
    return None


def _load_optional_log(
    path: Path | None,
    repo_root: Path,
    skipped: list[tuple[str, str]],
    already_handled: set[Path] | None = None,
) -> bytes | None:
    if path is None:
        return None
    if _has_dotdot(path):
        skipped.append((_safe_skipped_display(str(path)), "outside_allowed_root"))
        return None
    if _has_symlink_in_chain(path, stop_at=repo_root):
        skipped.append((_safe_skipped_display(str(path)), "symlink_rejected"))
        return None
    if not path.is_file():
        forbidden, reason = is_forbidden_path(path, repo_root=repo_root)
        if forbidden:
            skipped.append((_safe_skipped_display(str(path)), reason or "forbidden"))
        return None
    skip, reason = _check_candidate_file(path, repo_root=repo_root)
    if skip:
        skipped.append((_safe_skipped_display(str(path)), reason or "forbidden"))
        return None
    if already_handled is not None:
        try:
            already_handled.add(path.resolve())
        except OSError:
            pass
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


def _walk_safe_dir_files(
    dir_path: Path,
    skipped: list[tuple[str, str]],
) -> list[Path]:
    """Enumerate files under *dir_path* without following symlinked/reparse directories."""
    files: list[Path] = []
    for root_str, dirnames, filenames in os.walk(str(dir_path), topdown=True, followlinks=False):
        root_p = _HOST_PATH_CLS(root_str)
        safe_dirs: list[str] = []
        for dname in sorted(dirnames):
            sub_dir = root_p / dname
            if _is_reparse_or_symlink(sub_dir):
                skipped.append((_safe_skipped_display(str(sub_dir)), "symlink_rejected"))
            else:
                safe_dirs.append(dname)
        dirnames[:] = safe_dirs
        for fname in sorted(filenames):
            fpath = root_p / fname
            if _is_reparse_or_symlink(fpath):
                skipped.append((_safe_skipped_display(str(fpath)), "symlink_rejected"))
            else:
                files.append(fpath)
    return files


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
        if _has_dotdot(file_path):
            skipped.append((_safe_skipped_display(str(file_path)), "outside_allowed_root"))
            return
        if _has_symlink_in_chain(file_path, stop_at=allowed_root or repo_root):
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
        safe_rel = _sanitize_rel_path_for_bundle(archive_rel)
        arc_name = f"extra/{safe_rel}".replace("\\", "/")
        if arc_name in used_names:
            stem = PurePosixPath(arc_name).stem
            suffix = PurePosixPath(arc_name).suffix
            parent = PurePosixPath(arc_name).parent
            idx = 2
            while True:
                candidate = (parent / f"{stem}_{idx}{suffix}").as_posix()
                if candidate not in used_names:
                    arc_name = candidate
                    break
                idx += 1
        used_names.add(arc_name)

        text = file_path.read_text(encoding="utf-8", errors="replace")
        if file_path.suffix.lower() == ".json":
            collected[arc_name] = _format_json_or_text_bytes(text)
        else:
            collected[arc_name] = sanitize_text(text).encode("utf-8")

    for item in extra_inputs:
        if _has_dotdot(item):
            skipped.append((_safe_skipped_display(str(item)), "outside_allowed_root"))
            continue
        if _has_symlink_in_chain(item, stop_at=repo_root):
            skipped.append((_safe_skipped_display(str(item)), "symlink_rejected"))
            continue
        forbidden, reason = is_forbidden_path(item, repo_root=repo_root)
        if forbidden:
            skipped.append((_safe_skipped_display(str(item)), reason or "forbidden"))
            continue
        starts_in_repo = _lexically_starts_inside(item, repo_root)
        if item.is_dir():
            item_root = repo_root if starts_in_repo else item.resolve()
            for child in _walk_safe_dir_files(item, skipped):
                if child.is_file():
                    try:
                        rel = child.relative_to(item).as_posix()
                    except ValueError:
                        rel = child.name
                    _add_file(child, rel, allowed_root=item_root)
        elif item.is_file():
            item_root = repo_root if starts_in_repo else item.resolve().parent
            _add_file(item, item.name, allowed_root=item_root)

    for log_dir in scanned_dirs:
        if _has_dotdot(log_dir):
            skipped.append((_safe_skipped_display(str(log_dir)), "outside_allowed_root"))
            continue
        if _has_symlink_in_chain(log_dir, stop_at=repo_root):
            if _is_reparse_or_symlink(log_dir) or log_dir.exists():
                skipped.append((_safe_skipped_display(str(log_dir)), "symlink_rejected"))
            continue
        if not log_dir.is_dir():
            continue
        forbidden_dir, reason = is_forbidden_path(log_dir, repo_root=repo_root)
        if forbidden_dir:
            skipped.append((_safe_skipped_display(str(log_dir)), reason or "forbidden"))
            continue
        for child in _walk_safe_dir_files(log_dir, skipped):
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

    ws_bytes = _load_workstation_report(repo_root, workstation_report, skipped, already_handled)
    if ws_bytes is not None:
        entries["workstation_report.json"] = ws_bytes

    pytest_bytes = _load_optional_log(pytest_log, repo_root, skipped, already_handled)
    if pytest_bytes is not None:
        entries["pytest_output.txt"] = pytest_bytes
    elif run_pytest:
        entries["pytest_output.txt"] = _run_pytest_capture(repo_root)

    tb_bytes = _load_optional_log(traceback_path, repo_root, skipped, already_handled)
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
        arc_path = _HOST_PATH_CLS(arc_name)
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
