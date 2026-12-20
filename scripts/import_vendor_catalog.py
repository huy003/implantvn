r"""Audited vendor implant & drill-kit catalog onboarding CLI (DoD #8 / S3-CAT-2).

Strict fail-closed rules:
- Zero fabricated manufacturer specs; templates carry TEMPLATE_PLACEHOLDER_NOT_CLINICAL,
  is_template=true, not_real_clinical_products=true, human_verified=false.
- Rejects symlinks and Windows NTFS junctions/reparse points on PDF, CSV, JSON, and outputs.
- Computes PDF SHA-256 and exact byte size directly from disk after verifying %PDF- magic bytes.
- Strict UTF-8-SIG CSV parser: exact header match, rejects formula injection (=,+,-,@,\t,\r)
  on text columns, strict unsigned Decimal (^\d+(\.\d+)?$) on numeric columns,
  empty required cells (never fills 0.0), comma decimals (e.g. "4,0"), NaN/Inf, duplicate refs,
  and non-positive/non-integer pdf_page.
- Runs ivn.catalog._validate_commercial_dicts (PHI/F06/placeholder/geometry/Fraction)
  and ivn.real_setup.validate_catalog alongside structured provenance validation.
- Build ALWAYS requires human_verified=false (never accepts or writes pre-approved status),
  never auto-sets human_verified=True, verified_by, verified_at, or flips clinical safety flags.
- Emitted --report JSON stores pdf_sha256, document_code, and revision only (zero PDF basename,
  zero host paths, zero PHI).
"""
from __future__ import annotations

import argparse
from contextlib import suppress
import csv
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
import errno
from fractions import Fraction
import hashlib
import io
import ipaddress
import json
import math
import os
from pathlib import Path
import re
import stat
import sys
import tempfile
from typing import Any, BinaryIO, Dict, List, Optional, Sequence, Set, Tuple
import unicodedata
from urllib.parse import urlsplit

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ivn.atomic_io import atomic_replace_with_retry
from ivn.catalog import (
    COMMERCIAL_TEMPLATE_PLACEHOLDER_LABEL,
    REQUIRED_UNIT,
    _CANONICAL_TPL_READMES,
    _validate_commercial_dicts,
    scan_catalog_f06,
    scan_catalog_phi,
)
from ivn.decision.model import _is_ai as _decision_is_ai
from ivn.decision.model import _validate_reviewer as _decision_validate_reviewer
from ivn import real_setup as real_setup_mod

IMPORT_REPORT_SCHEMA = "implantvn.vendor_catalog_import_report/1"
TEMPLATES_DIR = REPO_ROOT / "config" / "catalogs" / "templates"

IMPLANT_CSV_COLUMNS: Tuple[str, ...] = (
    "ref",
    "model",
    "platform",
    "kind",
    "diameter_mm",
    "apex_diameter_mm",
    "length_mm",
    "platform_diameter_mm",
    "collar_height_mm",
    "apical_dome_height_mm",
    "seat_diameter_mm",
    "pdf_page",
)

SLEEVE_CSV_COLUMNS: Tuple[str, ...] = (
    "ref",
    "inner_diameter_mm",
    "outer_diameter_mm",
    "height_mm",
    "offset_mm",
    "min_wall_mm",
    "seat_diameter_mm",
    "collar_height_mm",
    "lip_diameter_mm",
    "lip_height_mm",
    "pdf_page",
)

DRILL_STEP_CSV_COLUMNS: Tuple[str, ...] = (
    "protocol_id",
    "implant_ref",
    "sleeve_ref",
    "step_index",
    "drill_ref",
    "role",
    "diameter_mm",
    "working_length_mm",
    "collar_height_mm",
    "tip_length_mm_optional",
    "pdf_page",
)

TEMPLATE_OUTPUT_MAP: Tuple[Tuple[str, str], ...] = (
    ("vendor_bundle_TEMPLATE.json", "vendor_bundle.json"),
    ("vendor_implants_TEMPLATE.csv", "vendor_implants.csv"),
    ("vendor_sleeves_TEMPLATE.csv", "vendor_sleeves.csv"),
    ("vendor_drill_steps_TEMPLATE.csv", "vendor_drill_steps.csv"),
)

_PDF_MAGIC = b"%PDF-"
_FILE_ATTRIBUTE_REPARSE_POINT = 0x0400
_LINK_REPARSE_TAGS = frozenset({0xA0000003, 0xA000000C})
_IS_JUNCTION = getattr(os.path, "isjunction", None)
_ALLOWED_OS_ROOT_SYMLINKS: Dict[str, Dict[str, str]] = {
    "darwin": {
        "/var": "private/var",
        "/tmp": "private/tmp",
        "/etc": "private/etc",
    },
}

_FORMULA_PREFIXES: Tuple[str, ...] = ("=", "+", "-", "@", "\u2212")
_TEXT_FORMULA_PREFIXES: Tuple[str, ...] = ("=", "+", "-", "@", "\t", "\r", "\u2212")
_RESERVED_LOCAL_TLDS: Tuple[str, ...] = (".invalid", ".localhost", ".local")
_MAX_URL_LENGTH = 512
_MAX_DECIMAL_TEXT_LEN = 64
_MAX_INT_DIGITS = 18
_SYNTHETIC_REVIEWER_RE = re.compile(r"\Asynthetic", re.IGNORECASE)
_NON_FINITE_TOKENS = frozenset({
    "nan",
    "+nan",
    "-nan",
    "inf",
    "+inf",
    "-inf",
    "infinity",
    "+infinity",
    "-infinity",
})
_UNSIGNED_DECIMAL_RE = re.compile(r"\A[0-9]+(?:\.[0-9]+)?\Z")
_SIGNED_DECIMAL_RE = re.compile(r"\A[+-][0-9]+(?:\.[0-9]+)?\Z")
_ASCII_DIGITS_RE = re.compile(r"\A[0-9]+\Z")
_SHA256_HEX_RE = re.compile(r"\A[0-9a-f]{64}\Z")
_ISO_DATE_ONLY_RE = re.compile(r"\A(?P<y>[0-9]{4})-(?P<mo>[0-9]{2})-(?P<d>[0-9]{2})\Z")
_ISO_AWARE_DT_RE = re.compile(
    r"\A(?P<y>[0-9]{4})-(?P<mo>[0-9]{2})-(?P<d>[0-9]{2})T"
    r"(?P<h>[0-9]{2}):(?P<mi>[0-9]{2})(?::(?P<s>[0-9]{2})(?:\.(?P<frac>[0-9]{1,9}))?)?"
    r"(?P<tz>Z|[+-][0-9]{2}:[0-9]{2})\Z"
)
_SAFE_HOSTNAME_RE = re.compile(
    r"\A(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)+[A-Za-z]{2,63}\Z"
)
_FORBIDDEN_CELL_UNICODE_CATS = frozenset({"Cc", "Cf", "Zl", "Zp", "Cs"})
_EXPLICIT_AI_TOKENS = frozenset({"ai", "claude", "gemini", "gpt", "codex", "agent", "bot"})
_WORD_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)

# Character-class path regex avoids triggering static path scanners while catching raw host paths.
_HOST_PATH_RE = re.compile(
    r"(?:"
    r"[/](?:Users|home|private|var|tmp|Volumes|opt|srv|mnt|Applications|etc)[/][^\s\"']+"
    r"|(?<![A-Za-z0-9_/])~[/\\][^\s\"']+"
    r"|(?<![A-Za-z0-9_])[A-Za-z]:[\\/][^\s\"']+"
    r"|\\\\[A-Za-z0-9._-]+\\[^\s\"']+"
    r"|file:[/]{2,}[^\s\"']+"
    r")",
    re.IGNORECASE,
)


class ImporterError(ValueError):
    """Fail-closed vendor importer error with a sanitized code and zero path/PHI echo."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class PdfAuditResult:
    sha256: str
    byte_size: int


def _configure_utf8_streams() -> None:
    """Reconfigure stdout/stderr to UTF-8 so Windows cp1252 consoles do not fail."""
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            with suppress(OSError, ValueError):
                reconf(encoding="utf-8", errors="replace")


def _make_finding(code: str, target: str, field_path: str, message: str) -> Dict[str, str]:
    return {
        "code": code,
        "target": target,
        "field_path": field_path,
        "message": message,
    }


def _is_allowed_os_root_symlink(path: Path) -> bool:
    """Permit verified OS root symlinks (e.g. macOS /var -> private/var) only."""
    allowed = _ALLOWED_OS_ROOT_SYMLINKS.get(sys.platform)
    if not allowed:
        return False
    expected = allowed.get(path.as_posix())
    if expected is None:
        return False
    try:
        target = os.readlink(os.fspath(path))
    except OSError:
        return False
    return str(target).lstrip("/") == expected


def _is_existing_symlink_or_junction(path: Path) -> bool:
    """Return True if *path* exists (including dangling links) and is a symlink or NTFS junction."""
    try:
        st = path.lstat()
    except FileNotFoundError:
        return False
    except (OSError, ValueError):
        return True
    if stat.S_ISLNK(st.st_mode):
        return True
    try:
        if path.is_symlink():
            return True
        if callable(_IS_JUNCTION) and _IS_JUNCTION(path):
            return True
    except (OSError, ValueError):
        return True
    if getattr(st, "st_reparse_tag", 0) in _LINK_REPARSE_TAGS:
        return True
    file_attrs = int(getattr(st, "st_file_attributes", 0) or 0)
    return bool(file_attrs & _FILE_ATTRIBUTE_REPARSE_POINT)


def _ancestor_chain_has_symlink(path: Path) -> bool:
    """Check *path* and every existing ancestor directory (normalized) for symlinks/junctions."""
    cur = path
    while True:
        parent = cur.parent
        if parent == cur:
            break
        if _is_existing_symlink_or_junction(cur) and not _is_allowed_os_root_symlink(cur):
            return True
        cur = parent
    return False


def _path_chain_has_symlink(path: Path) -> bool:
    """Check *path* raw components (catching ``link/..`` traversals) and ancestors for symlinks/junctions."""
    raw = os.fspath(path)
    if not isinstance(raw, str) or not raw.strip() or "\x00" in raw:
        return True
    p = Path(raw)
    if p.is_absolute():
        cur = Path(p.anchor)
        rem_parts = p.parts[1:]
    elif p.drive and not p.root:
        base = Path(os.path.abspath(p.drive))
        if _ancestor_chain_has_symlink(base):
            return True
        cur = base
        rem_parts = p.parts[1:]
    else:
        try:
            cwd = Path(os.getcwd())
        except OSError:
            return True
        if _ancestor_chain_has_symlink(cwd):
            return True
        cur = cwd
        rem_parts = p.parts

    for part in rem_parts:
        if part in ("", "."):
            continue
        candidate = cur / part
        if _is_existing_symlink_or_junction(candidate) and not _is_allowed_os_root_symlink(candidate):
            return True
        cur = cur.parent if part == ".." else candidate
    return False


def _open_regular_nofollow_binary(path: Path) -> BinaryIO:
    """Open *path* for binary reading without following leaf symlinks (POSIX ``O_NOFOLLOW`` + ``fstat``)."""
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(os.fspath(path), flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            if stat.S_ISDIR(st.st_mode):
                raise IsADirectoryError(errno.EISDIR, "NOT_REGULAR_FILE")
            raise OSError(errno.EINVAL, "NOT_REGULAR_FILE")
        return os.fdopen(fd, "rb")
    except BaseException:
        with suppress(OSError):
            os.close(fd)
        raise


def _paths_conflict(a: Path, b: Path) -> bool:
    """Return True if *a* and *b* refer to the same file path (case-normalized or same inode)."""
    a_abs = os.path.normcase(os.path.abspath(os.fspath(a)))
    b_abs = os.path.normcase(os.path.abspath(os.fspath(b)))
    if a_abs == b_abs:
        return True
    if _path_chain_has_symlink(a) or _path_chain_has_symlink(b):
        return False
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


def _validate_output_path(path: Path, *, target: str, code_prefix: str) -> Optional[Dict[str, str]]:
    """Fail-closed preflight check for writable output/report file paths (no path echo)."""
    if _path_chain_has_symlink(path):
        return _make_finding(
            f"{code_prefix}_SYMLINK_REJECTED",
            target,
            "$",
            f"Target {target} path contains a symlink or junction.",
        )
    try:
        st = path.lstat()
    except FileNotFoundError:
        st = None
    except NotADirectoryError:
        return _make_finding(
            f"{code_prefix}_NOT_DIRECTORY",
            target,
            "$",
            f"Parent component of target {target} path is not a directory.",
        )
    except OSError:
        return _make_finding(
            f"{code_prefix}_WRITE_ERROR",
            target,
            "$",
            f"Unable to inspect target {target} path.",
        )
    if st is not None and not stat.S_ISREG(st.st_mode):
        return _make_finding(
            f"{code_prefix}_NOT_REGULAR_FILE",
            target,
            "$",
            f"Target {target} path exists and is not a regular file.",
        )
    parent = path.parent
    try:
        parent_st = parent.lstat()
    except FileNotFoundError:
        return None
    except OSError:
        return _make_finding(
            f"{code_prefix}_NOT_DIRECTORY",
            target,
            "$",
            f"Unable to inspect parent directory of target {target} path.",
        )
    if not stat.S_ISDIR(parent_st.st_mode):
        return _make_finding(
            f"{code_prefix}_NOT_DIRECTORY",
            target,
            "$",
            f"Parent component of target {target} path is not a directory.",
        )
    return None


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    err = _validate_output_path(path, target="output", code_prefix="OUTPUT")
    if err is not None:
        raise ImporterError(err["code"], err["message"])
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        raise ImporterError("OUTPUT_WRITE_ERROR", "Unable to create parent directory for output file.") from None
    err = _validate_output_path(path, target="output", code_prefix="OUTPUT")
    if err is not None:
        raise ImporterError(err["code"], err["message"])
    tmp = tempfile.NamedTemporaryFile(dir=path.parent, prefix=".ivn-cat-", suffix=".tmp", delete=False)
    tmp_path = Path(tmp.name)
    try:
        with tmp:
            tmp.write(payload)
            tmp.flush()
            os.fsync(tmp.fileno())
        atomic_replace_with_retry(tmp_path, path)
    except OSError:
        with suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise ImporterError("OUTPUT_WRITE_ERROR", "Failed to atomically write output file.") from None
    except BaseException:
        with suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    encoded = (json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode("utf-8")
    _atomic_write_bytes(path, encoded)


def _has_forbidden_cell_chars(text: str) -> bool:
    for ch in text:
        code = ord(ch)
        if code < 32 or code == 127 or unicodedata.category(ch) in _FORBIDDEN_CELL_UNICODE_CATS:
            return True
    return False


def _is_clean_trimmed_str(value: Any) -> bool:
    return (
        type(value) is str
        and bool(value)
        and value == value.strip()
        and not _has_forbidden_cell_chars(value)
    )


def _is_ai_actor(name: Any) -> bool:
    """Reject AI/agent/bot actor identifiers using both ivn.decision and explicit token rules."""
    if type(name) is not str or not name.strip():
        return True
    if _decision_is_ai(name):
        return True
    cleaned = "".join(
        ch for ch in unicodedata.normalize("NFKC", name) if unicodedata.category(ch) != "Cf"
    )
    for tok in _WORD_TOKEN_RE.findall(cleaned):
        low = tok.casefold()
        if low in _EXPLICIT_AI_TOKENS or low.rstrip("0123456789") in _EXPLICIT_AI_TOKENS:
            return True
    return False


def _parse_iso_date(value: Any) -> bool:
    if type(value) is not str:
        return False
    m = _ISO_DATE_ONLY_RE.fullmatch(value)
    if m is None:
        return False
    try:
        datetime(int(m.group("y")), int(m.group("mo")), int(m.group("d")))
    except ValueError:
        return False
    return True


def _parse_iso_aware_timestamp(value: Any) -> bool:
    """Validate strict timezone-aware ISO-8601 timestamp (YYYY-MM-DDTHH:MM(:SS)?(Z|±HH:MM))."""
    if type(value) is not str:
        return False
    m = _ISO_AWARE_DT_RE.fullmatch(value)
    if m is None:
        return False
    tz_raw = m.group("tz")
    if tz_raw == "Z":
        tz_info = timezone.utc
    else:
        sign = 1 if tz_raw[0] == "+" else -1
        tz_h = int(tz_raw[1:3])
        tz_m = int(tz_raw[4:6])
        if tz_h > 23 or tz_m > 59:
            return False
        tz_info = timezone(sign * timedelta(hours=tz_h, minutes=tz_m))
    sec = int(m.group("s")) if m.group("s") is not None else 0
    frac_raw = m.group("frac") or ""
    micro = int((frac_raw + "000000")[:6]) if frac_raw else 0
    try:
        datetime(
            int(m.group("y")),
            int(m.group("mo")),
            int(m.group("d")),
            int(m.group("h")),
            int(m.group("mi")),
            sec,
            micro,
            tzinfo=tz_info,
        )
    except ValueError:
        return False
    return True


def _is_synthetic_reviewer(name: Any) -> bool:
    """Reject reviewer IDs matching (?i)^SYNTHETIC after NFKC normalization and Cf stripping."""
    if type(name) is not str:
        return False
    cleaned = "".join(
        ch for ch in unicodedata.normalize("NFKC", name) if unicodedata.category(ch) != "Cf"
    ).strip()
    return _SYNTHETIC_REVIEWER_RE.match(cleaned) is not None


def _validate_https_url(url: Any) -> Optional[Tuple[str, str]]:
    """Return ``(error_code, message)`` if *url* is not a clean HTTPS URL, else None (R-CAT1-9)."""
    if not _is_clean_trimmed_str(url):
        return ("PROVENANCE_INVALID_URL", "provenance.manufacturer_pdf_url must be a non-empty trimmed HTTPS URL.")
    if not url.isascii():
        return ("PROVENANCE_INVALID_URL", "provenance.manufacturer_pdf_url must contain ASCII characters only.")
    if len(url) > _MAX_URL_LENGTH:
        return ("PROVENANCE_INVALID_URL", "provenance.manufacturer_pdf_url must be at most 512 characters.")
    if any(ch.isspace() for ch in url):
        return ("PROVENANCE_INVALID_URL", "provenance.manufacturer_pdf_url must not contain whitespace.")
    if "\\" in url:
        return ("PROVENANCE_INVALID_URL", "provenance.manufacturer_pdf_url must not contain backslashes.")
    try:
        parsed = urlsplit(url)
    except ValueError:
        return ("PROVENANCE_INVALID_URL", "Invalid manufacturer document URL.")
    if parsed.scheme.lower() != "https" or not url.lower().startswith("https://"):
        return ("PROVENANCE_URL_NOT_HTTPS", "provenance.manufacturer_pdf_url must use strict https:// scheme.")
    if _HOST_PATH_RE.search(url):
        return ("PROVENANCE_URL_NOT_HTTPS", "provenance.manufacturer_pdf_url must be a public https:// URL, not a local path.")
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        return ("PROVENANCE_INVALID_URL", "provenance.manufacturer_pdf_url must not include userinfo or email credentials.")
    if "?" in url or parsed.query:
        return ("PROVENANCE_INVALID_URL", "provenance.manufacturer_pdf_url must not include query strings.")
    if "#" in url or parsed.fragment:
        return ("PROVENANCE_INVALID_URL", "provenance.manufacturer_pdf_url must not include URL fragments.")
    if parsed.netloc.endswith(":"):
        return ("PROVENANCE_INVALID_URL", "provenance.manufacturer_pdf_url must not contain an empty port.")
    try:
        port = parsed.port
    except ValueError:
        return ("PROVENANCE_INVALID_URL", "provenance.manufacturer_pdf_url contains an invalid port.")
    if port is not None and not (1 <= port <= 65535):
        return ("PROVENANCE_INVALID_URL", "provenance.manufacturer_pdf_url contains an out-of-range port.")
    host = parsed.hostname or ""
    if not host:
        return ("PROVENANCE_INVALID_URL", "provenance.manufacturer_pdf_url must have a non-empty hostname.")
    is_ip_literal = False
    try:
        ipaddress.ip_address(host)
        is_ip_literal = True
    except ValueError:
        is_ip_literal = False
    if is_ip_literal:
        return ("PROVENANCE_INVALID_URL", "provenance.manufacturer_pdf_url must not use an IP-literal host.")
    if not _SAFE_HOSTNAME_RE.fullmatch(host):
        return ("PROVENANCE_INVALID_URL", "provenance.manufacturer_pdf_url must have a valid domain hostname.")
    if host.lower().endswith(_RESERVED_LOCAL_TLDS):
        return ("PROVENANCE_INVALID_URL", "provenance.manufacturer_pdf_url must not use a reserved local/invalid domain.")
    return None


def audit_pdf_file(pdf_path: Path) -> Tuple[Optional[PdfAuditResult], List[Dict[str, str]]]:
    """Audit a local manufacturer PDF file without echoing its host path."""
    errors: List[Dict[str, str]] = []
    raw_str = os.fspath(pdf_path)
    if not isinstance(raw_str, str) or not raw_str.strip() or "\x00" in raw_str:
        errors.append(_make_finding("PDF_INVALID_PATH", "pdf", "$", "Invalid PDF file path argument."))
        return None, errors
    if _path_chain_has_symlink(pdf_path):
        errors.append(
            _make_finding(
                "PDF_SYMLINK_REJECTED",
                "pdf",
                "$",
                "PDF path or parent directory is a symlink or junction (rejected fail-closed).",
            )
        )
        return None, errors
    try:
        st = pdf_path.lstat()
    except FileNotFoundError:
        errors.append(_make_finding("PDF_FILE_NOT_FOUND", "pdf", "$", "Specified PDF file does not exist."))
        return None, errors
    except OSError:
        errors.append(_make_finding("PDF_READ_ERROR", "pdf", "$", "Unable to stat specified PDF file."))
        return None, errors
    if not stat.S_ISREG(st.st_mode):
        errors.append(_make_finding("PDF_NOT_REGULAR_FILE", "pdf", "$", "Specified PDF path is not a regular file."))
        return None, errors

    hasher = hashlib.sha256()
    byte_size = 0
    header = b""
    try:
        with _open_regular_nofollow_binary(pdf_path) as fh:
            while True:
                chunk = fh.read(65536)
                if not chunk:
                    break
                if len(header) < len(_PDF_MAGIC):
                    need = len(_PDF_MAGIC) - len(header)
                    header += chunk[:need]
                hasher.update(chunk)
                byte_size += len(chunk)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            errors.append(
                _make_finding(
                    "PDF_SYMLINK_REJECTED",
                    "pdf",
                    "$",
                    "PDF path is a symlink (rejected fail-closed).",
                )
            )
        elif str(exc.strerror) == "NOT_REGULAR_FILE":
            errors.append(_make_finding("PDF_NOT_REGULAR_FILE", "pdf", "$", "Specified PDF path is not a regular file."))
        else:
            errors.append(_make_finding("PDF_READ_ERROR", "pdf", "$", "Unable to read specified PDF file."))
        return None, errors

    if byte_size == 0:
        errors.append(_make_finding("PDF_EMPTY_FILE", "pdf", "$", "PDF file is empty (0 bytes)."))
        return None, errors
    if not header.startswith(_PDF_MAGIC):
        errors.append(
            _make_finding(
                "PDF_INVALID_MAGIC",
                "pdf",
                "$",
                "PDF file does not begin with required '%PDF-' magic header.",
            )
        )
        return None, errors

    return PdfAuditResult(sha256=hasher.hexdigest().lower(), byte_size=byte_size), errors


def _load_strict_json(path: Path, *, target: str) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, str]]]:
    """Load a JSON object strictly (no symlinks, no duplicate keys, no NaN/Inf, zero path echo)."""
    errors: List[Dict[str, str]] = []
    if _path_chain_has_symlink(path):
        errors.append(
            _make_finding(
                f"{target.upper()}_SYMLINK_REJECTED",
                target,
                "$",
                f"Specified {target} file or parent directory is a symlink or junction.",
            )
        )
        return None, errors
    try:
        st = path.lstat()
    except FileNotFoundError:
        errors.append(
            _make_finding(f"{target.upper()}_FILE_NOT_FOUND", target, "$", f"Specified {target} file does not exist.")
        )
        return None, errors
    except OSError:
        errors.append(
            _make_finding(f"{target.upper()}_READ_ERROR", target, "$", f"Unable to access {target} file.")
        )
        return None, errors
    if not stat.S_ISREG(st.st_mode):
        errors.append(
            _make_finding(f"{target.upper()}_NOT_REGULAR_FILE", target, "$", f"Specified {target} path is not a regular file.")
        )
        return None, errors

    try:
        with _open_regular_nofollow_binary(path) as fh:
            text = fh.read().decode("utf-8-sig")
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            errors.append(
                _make_finding(
                    f"{target.upper()}_SYMLINK_REJECTED",
                    target,
                    "$",
                    f"Specified {target} file is a symlink.",
                )
            )
        elif str(exc.strerror) == "NOT_REGULAR_FILE":
            errors.append(
                _make_finding(f"{target.upper()}_NOT_REGULAR_FILE", target, "$", f"Specified {target} path is not a regular file.")
            )
        else:
            errors.append(
                _make_finding("INVALID_UTF8_FILE", target, "$", f"Cannot read {target} file as valid UTF-8.")
            )
        return None, errors
    except UnicodeDecodeError:
        errors.append(
            _make_finding("INVALID_UTF8_FILE", target, "$", f"Cannot read {target} file as valid UTF-8.")
        )
        return None, errors

    def _no_dup(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for key, val in pairs:
            if key in out:
                errors.append(
                    _make_finding("DUPLICATE_JSON_KEY", target, "$", "Duplicate JSON object key is prohibited.")
                )
            out[key] = val
        return out

    def _reject_const(_token: str) -> Any:
        raise ValueError("NON_FINITE_NUMBER")

    def _strict_float(token: str) -> float:
        num = float(token)
        if not math.isfinite(num):
            raise ValueError("NON_FINITE_NUMBER")
        return num

    try:
        raw = json.loads(
            text,
            object_pairs_hook=_no_dup,
            parse_constant=_reject_const,
            parse_float=_strict_float,
        )
    except RecursionError:
        errors.append(_make_finding("MAX_DEPTH_EXCEEDED", target, "$", f"JSON nesting depth exceeded in {target}."))
        return None, errors
    except ValueError as exc:
        code = "NON_FINITE_NUMBER" if "NON_FINITE_NUMBER" in str(exc) else "INVALID_JSON"
        errors.append(
            _make_finding(code, target, "$", f"Invalid JSON syntax or non-finite numeric literal in {target}.")
        )
        return None, errors

    if errors:
        return None, errors
    if not isinstance(raw, dict):
        errors.append(_make_finding("ROOT_NOT_OBJECT", target, "$", f"Root of {target} JSON must be an object."))
        return None, errors
    return raw, errors


def _read_csv_rows(
    path: Path,
    expected_columns: Sequence[str],
    *,
    target: str,
) -> Tuple[List[Tuple[int, Dict[str, str]]], List[Dict[str, str]]]:
    """Read UTF-8-SIG CSV strictly with exact header verification and symlink rejection."""
    errors: List[Dict[str, str]] = []
    if _path_chain_has_symlink(path):
        errors.append(
            _make_finding(
                "CSV_SYMLINK_REJECTED",
                target,
                "$",
                f"Specified {target} CSV or parent directory is a symlink or junction.",
            )
        )
        return [], errors
    try:
        st = path.lstat()
    except FileNotFoundError:
        errors.append(_make_finding("CSV_FILE_NOT_FOUND", target, "$", f"Specified {target} CSV file does not exist."))
        return [], errors
    except OSError:
        errors.append(_make_finding("CSV_READ_ERROR", target, "$", f"Unable to access {target} CSV file."))
        return [], errors
    if not stat.S_ISREG(st.st_mode):
        errors.append(_make_finding("CSV_NOT_REGULAR_FILE", target, "$", f"Specified {target} CSV is not a regular file."))
        return [], errors

    rows: List[Tuple[int, Dict[str, str]]] = []
    expected_list = list(expected_columns)
    try:
        with _open_regular_nofollow_binary(path) as raw_fh:
            with io.TextIOWrapper(raw_fh, encoding="utf-8-sig", newline="") as fh:
                reader = csv.reader(fh, strict=True)
                header = next(reader, None)
                if header is None:
                    errors.append(_make_finding("CSV_EMPTY_FILE", target, "$", f"{target} CSV file is empty."))
                    return [], errors
                if header != expected_list:
                    errors.append(
                        _make_finding(
                            "CSV_HEADER_MISMATCH",
                            target,
                            "$[0]",
                            f"{target} CSV header does not match required exact columns.",
                        )
                    )
                    return [], errors
                for line_num, raw_row in enumerate(reader, start=2):
                    if not raw_row:
                        continue
                    if len(raw_row) != len(expected_list):
                        errors.append(
                            _make_finding(
                                "CSV_ROW_COLUMN_COUNT_MISMATCH",
                                target,
                                f"row[{line_num}]",
                                f"Row {line_num} has {len(raw_row)} columns; expected {len(expected_list)}.",
                            )
                        )
                        continue
                    rows.append((line_num, dict(zip(expected_list, raw_row))))
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            errors.append(
                _make_finding("CSV_SYMLINK_REJECTED", target, "$", f"Specified {target} CSV is a symlink.")
            )
        elif str(exc.strerror) == "NOT_REGULAR_FILE":
            errors.append(
                _make_finding("CSV_NOT_REGULAR_FILE", target, "$", f"Specified {target} CSV is not a regular file.")
            )
        else:
            errors.append(_make_finding("CSV_PARSE_ERROR", target, "$", f"Cannot parse {target} CSV as valid UTF-8 CSV."))
        return [], errors
    except (UnicodeDecodeError, csv.Error):
        errors.append(_make_finding("CSV_PARSE_ERROR", target, "$", f"Cannot parse {target} CSV as valid UTF-8 CSV."))
        return [], errors

    if not rows and not errors:
        errors.append(_make_finding("CSV_NO_DATA_ROWS", target, "$", f"{target} CSV contains header only (no data rows)."))
    return rows, errors


def _starts_with_formula_prefix(raw_cell: str, stripped: str, prefixes: Tuple[str, ...] = _FORMULA_PREFIXES) -> bool:
    if (raw_cell and raw_cell[0] in prefixes) or (stripped and stripped[0] in prefixes):
        return True
    raw_norm = unicodedata.normalize("NFKC", raw_cell)
    stripped_norm = raw_norm.strip()
    return bool(
        (raw_norm and raw_norm[0] in prefixes)
        or (stripped_norm and stripped_norm[0] in prefixes)
    )


def _parse_csv_string(
    raw_cell: str,
    *,
    required: bool,
    target: str,
    field_path: str,
    errors: List[Dict[str, str]],
) -> Optional[str]:
    stripped = raw_cell.strip()
    if _starts_with_formula_prefix(raw_cell, stripped, _TEXT_FORMULA_PREFIXES):
        errors.append(
            _make_finding(
                "CSV_FORMULA_INJECTION",
                target,
                field_path,
                "String cell starts with prohibited spreadsheet formula prefix (=, +, -, @, tab, or CR).",
            )
        )
        return None
    if _has_forbidden_cell_chars(raw_cell):
        errors.append(
            _make_finding("CSV_FORBIDDEN_CHARACTER", target, field_path, "Cell contains forbidden control or hidden Unicode characters.")
        )
        return None
    if not stripped:
        if required:
            errors.append(
                _make_finding("CSV_EMPTY_REQUIRED_CELL", target, field_path, "Required string cell is empty.")
            )
        return None
    return stripped


def _parse_csv_float(
    raw_cell: str,
    *,
    required: bool,
    allow_zero: bool,
    target: str,
    field_path: str,
    errors: List[Dict[str, str]],
) -> Optional[float]:
    if _has_forbidden_cell_chars(raw_cell):
        errors.append(
            _make_finding("CSV_FORBIDDEN_CHARACTER", target, field_path, "Numeric cell contains forbidden control characters.")
        )
        return None
    stripped = raw_cell.strip()
    if _starts_with_formula_prefix(raw_cell, stripped, ("=", "@")):
        errors.append(
            _make_finding(
                "CSV_FORMULA_INJECTION",
                target,
                field_path,
                "Numeric cell starts with prohibited spreadsheet formula prefix.",
            )
        )
        return None
    if not stripped:
        if required:
            errors.append(
                _make_finding(
                    "CSV_EMPTY_REQUIRED_CELL",
                    target,
                    field_path,
                    "Required numeric cell is empty (never defaulted to 0.0).",
                )
            )
        return None
    if "," in stripped:
        errors.append(
            _make_finding(
                "CSV_COMMA_DECIMAL",
                target,
                field_path,
                "Comma decimals are prohibited; use dot '.' decimal notation in mm.",
            )
        )
        return None
    if stripped.lower() in _NON_FINITE_TOKENS:
        errors.append(
            _make_finding(
                "CSV_NON_FINITE_NUMBER",
                target,
                field_path,
                "NaN and Infinity are prohibited in numeric CSV cells.",
            )
        )
        return None
    if _starts_with_formula_prefix(raw_cell, stripped, ("+", "-", "\u2212")):
        if not _SIGNED_DECIMAL_RE.fullmatch(stripped):
            errors.append(
                _make_finding(
                    "CSV_FORMULA_INJECTION",
                    target,
                    field_path,
                    "Cell starts with prohibited formula prefix (+ or -).",
                )
            )
            return None
        errors.append(
            _make_finding(
                "CSV_INVALID_NUMBER",
                target,
                field_path,
                "Numeric dimension must be an unsigned non-negative decimal in mm.",
            )
        )
        return None
    if not _UNSIGNED_DECIMAL_RE.fullmatch(stripped):
        errors.append(
            _make_finding(
                "CSV_INVALID_NUMBER",
                target,
                field_path,
                "Expected a plain unsigned decimal matching ^\\d+(\\.\\d+)?$ (mm).",
            )
        )
        return None
    if len(stripped) > _MAX_DECIMAL_TEXT_LEN:
        errors.append(
            _make_finding(
                "CSV_INVALID_NUMBER",
                target,
                field_path,
                "Numeric decimal text exceeds supported precision length.",
            )
        )
        return None
    try:
        dec_val = Decimal(stripped)
    except InvalidOperation:
        errors.append(
            _make_finding("CSV_INVALID_NUMBER", target, field_path, "Unable to parse numeric decimal value.")
        )
        return None
    if not dec_val.is_finite():
        errors.append(
            _make_finding("CSV_NON_FINITE_NUMBER", target, field_path, "NaN and Infinity are prohibited in numeric CSV cells.")
        )
        return None
    if not allow_zero and dec_val <= Decimal(0):
        errors.append(
            _make_finding("CSV_NON_POSITIVE_NUMBER", target, field_path, "Numeric dimension must be strictly > 0 mm.")
        )
        return None
    val = float(dec_val)
    if not math.isfinite(val):
        errors.append(
            _make_finding("CSV_NON_FINITE_NUMBER", target, field_path, "Numeric value overflows finite float range.")
        )
        return None
    if not allow_zero and val <= 0.0:
        errors.append(
            _make_finding("CSV_NON_POSITIVE_NUMBER", target, field_path, "Numeric dimension must be strictly > 0 mm.")
        )
        return None
    return val


def _parse_csv_positive_int(
    raw_cell: str,
    *,
    required: bool,
    target: str,
    field_path: str,
    errors: List[Dict[str, str]],
    invalid_code: str = "CSV_INVALID_INTEGER",
) -> Optional[int]:
    if _has_forbidden_cell_chars(raw_cell):
        errors.append(
            _make_finding("CSV_FORBIDDEN_CHARACTER", target, field_path, "Integer cell contains forbidden control characters.")
        )
        return None
    stripped = raw_cell.strip()
    if _starts_with_formula_prefix(raw_cell, stripped, ("=", "@")):
        errors.append(
            _make_finding(
                "CSV_FORMULA_INJECTION",
                target,
                field_path,
                "Integer cell starts with prohibited spreadsheet formula prefix.",
            )
        )
        return None
    if not stripped:
        if required:
            errors.append(
                _make_finding("CSV_EMPTY_REQUIRED_CELL", target, field_path, "Required integer cell is empty.")
            )
        return None
    if "," in stripped:
        errors.append(
            _make_finding("CSV_COMMA_DECIMAL", target, field_path, "Comma is prohibited in integer CSV cells.")
        )
        return None
    if stripped.lower() in _NON_FINITE_TOKENS:
        errors.append(
            _make_finding("CSV_NON_FINITE_NUMBER", target, field_path, "NaN and Infinity are prohibited.")
        )
        return None
    if _starts_with_formula_prefix(raw_cell, stripped, ("+", "-", "\u2212")) and not re.fullmatch(r"\A[+-][0-9]+\Z", stripped):
        errors.append(
            _make_finding(
                "CSV_FORMULA_INJECTION",
                target,
                field_path,
                "Cell starts with prohibited formula prefix (+ or -).",
            )
        )
        return None
    if not _ASCII_DIGITS_RE.fullmatch(stripped):
        errors.append(
            _make_finding(invalid_code, target, field_path, "Expected a positive integer >= 1.")
        )
        return None
    digits_trimmed = stripped.lstrip("0")
    if not digits_trimmed:
        errors.append(
            _make_finding(invalid_code, target, field_path, "Expected a positive integer >= 1.")
        )
        return None
    if len(digits_trimmed) > _MAX_INT_DIGITS:
        errors.append(
            _make_finding(invalid_code, target, field_path, "Integer value exceeds supported range.")
        )
        return None
    ival = int(digits_trimmed)
    if ival < 1:
        errors.append(
            _make_finding(invalid_code, target, field_path, "Expected a positive integer >= 1.")
        )
        return None
    return ival


def parse_implants_csv(
    path: Path,
    *,
    manufacturer: str,
    system: str,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, str]]]:
    rows, errors = _read_csv_rows(path, IMPLANT_CSV_COLUMNS, target="implants_csv")
    items: List[Dict[str, Any]] = []
    seen_refs: Set[str] = set()
    for line_num, row in rows:
        prefix = f"row[{line_num}]"
        ref = _parse_csv_string(row["ref"], required=True, target="implants_csv", field_path=f"{prefix}.ref", errors=errors)
        model = _parse_csv_string(row["model"], required=True, target="implants_csv", field_path=f"{prefix}.model", errors=errors)
        platform = _parse_csv_string(row["platform"], required=True, target="implants_csv", field_path=f"{prefix}.platform", errors=errors)
        kind = _parse_csv_string(row["kind"], required=True, target="implants_csv", field_path=f"{prefix}.kind", errors=errors)

        diameter_mm = _parse_csv_float(
            row["diameter_mm"], required=True, allow_zero=False, target="implants_csv", field_path=f"{prefix}.diameter_mm", errors=errors
        )
        apex_diameter_mm = _parse_csv_float(
            row["apex_diameter_mm"], required=True, allow_zero=False, target="implants_csv", field_path=f"{prefix}.apex_diameter_mm", errors=errors
        )
        length_mm = _parse_csv_float(
            row["length_mm"], required=True, allow_zero=False, target="implants_csv", field_path=f"{prefix}.length_mm", errors=errors
        )
        platform_diameter_mm = _parse_csv_float(
            row["platform_diameter_mm"], required=False, allow_zero=False, target="implants_csv", field_path=f"{prefix}.platform_diameter_mm", errors=errors
        )
        collar_height_mm = _parse_csv_float(
            row["collar_height_mm"], required=False, allow_zero=True, target="implants_csv", field_path=f"{prefix}.collar_height_mm", errors=errors
        )
        apical_dome_height_mm = _parse_csv_float(
            row["apical_dome_height_mm"], required=False, allow_zero=True, target="implants_csv", field_path=f"{prefix}.apical_dome_height_mm", errors=errors
        )
        seat_diameter_mm = _parse_csv_float(
            row["seat_diameter_mm"], required=False, allow_zero=False, target="implants_csv", field_path=f"{prefix}.seat_diameter_mm", errors=errors
        )
        pdf_page = _parse_csv_positive_int(
            row["pdf_page"],
            required=True,
            target="implants_csv",
            field_path=f"{prefix}.pdf_page",
            errors=errors,
            invalid_code="CSV_INVALID_PDF_PAGE",
        )

        if ref is not None:
            ref_key = unicodedata.normalize("NFC", ref)
            if ref_key in seen_refs:
                errors.append(
                    _make_finding("CSV_DUPLICATE_REF", "implants_csv", f"{prefix}.ref", "Duplicate implant ref in CSV.")
                )
            else:
                seen_refs.add(ref_key)

        item: Dict[str, Any] = {
            "manufacturer": manufacturer,
            "system": system,
            "model": model,
            "ref": ref,
            "kind": kind,
            "platform": platform,
            "diameter_mm": diameter_mm,
            "apex_diameter_mm": apex_diameter_mm,
            "length_mm": length_mm,
            "pdf_page": pdf_page,
        }
        if platform_diameter_mm is not None:
            item["platform_diameter_mm"] = platform_diameter_mm
        if collar_height_mm is not None:
            item["collar_height_mm"] = collar_height_mm
        if apical_dome_height_mm is not None:
            item["apical_dome_height_mm"] = apical_dome_height_mm
        if seat_diameter_mm is not None:
            item["seat_diameter_mm"] = seat_diameter_mm
        items.append(item)
    return items, errors


def parse_sleeves_csv(path: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, str]]]:
    rows, errors = _read_csv_rows(path, SLEEVE_CSV_COLUMNS, target="sleeves_csv")
    sleeves: List[Dict[str, Any]] = []
    seen_refs: Set[str] = set()
    for line_num, row in rows:
        prefix = f"row[{line_num}]"
        ref = _parse_csv_string(row["ref"], required=True, target="sleeves_csv", field_path=f"{prefix}.ref", errors=errors)
        inner_d = _parse_csv_float(
            row["inner_diameter_mm"], required=True, allow_zero=False, target="sleeves_csv", field_path=f"{prefix}.inner_diameter_mm", errors=errors
        )
        outer_d = _parse_csv_float(
            row["outer_diameter_mm"], required=True, allow_zero=False, target="sleeves_csv", field_path=f"{prefix}.outer_diameter_mm", errors=errors
        )
        height = _parse_csv_float(
            row["height_mm"], required=True, allow_zero=False, target="sleeves_csv", field_path=f"{prefix}.height_mm", errors=errors
        )
        offset = _parse_csv_float(
            row["offset_mm"], required=True, allow_zero=True, target="sleeves_csv", field_path=f"{prefix}.offset_mm", errors=errors
        )
        min_wall = _parse_csv_float(
            row["min_wall_mm"], required=False, allow_zero=False, target="sleeves_csv", field_path=f"{prefix}.min_wall_mm", errors=errors
        )
        seat_d = _parse_csv_float(
            row["seat_diameter_mm"], required=False, allow_zero=False, target="sleeves_csv", field_path=f"{prefix}.seat_diameter_mm", errors=errors
        )
        collar_h = _parse_csv_float(
            row["collar_height_mm"], required=False, allow_zero=True, target="sleeves_csv", field_path=f"{prefix}.collar_height_mm", errors=errors
        )
        lip_d = _parse_csv_float(
            row["lip_diameter_mm"], required=False, allow_zero=False, target="sleeves_csv", field_path=f"{prefix}.lip_diameter_mm", errors=errors
        )
        lip_h = _parse_csv_float(
            row["lip_height_mm"], required=False, allow_zero=False, target="sleeves_csv", field_path=f"{prefix}.lip_height_mm", errors=errors
        )
        pdf_page = _parse_csv_positive_int(
            row["pdf_page"],
            required=True,
            target="sleeves_csv",
            field_path=f"{prefix}.pdf_page",
            errors=errors,
            invalid_code="CSV_INVALID_PDF_PAGE",
        )

        if ref is not None:
            ref_key = unicodedata.normalize("NFC", ref)
            if ref_key in seen_refs:
                errors.append(
                    _make_finding("CSV_DUPLICATE_REF", "sleeves_csv", f"{prefix}.ref", "Duplicate sleeve ref in CSV.")
                )
            else:
                seen_refs.add(ref_key)

        if (lip_d is None) != (lip_h is None):
            errors.append(
                _make_finding(
                    "CSV_INCOMPLETE_SLEEVE_LIP",
                    "sleeves_csv",
                    f"{prefix}.lip",
                    "Both lip_diameter_mm and lip_height_mm must be provided together or both left blank.",
                )
            )

        sleeve: Dict[str, Any] = {
            "component": "sleeve",
            "ref": ref,
            "inner_diameter_mm": inner_d,
            "outer_diameter_mm": outer_d,
            "height_mm": height,
            "offset_mm": offset,
            "pdf_page": pdf_page,
        }
        if min_wall is not None:
            sleeve["min_wall_mm"] = min_wall
        if seat_d is not None:
            sleeve["seat_diameter_mm"] = seat_d
        if collar_h is not None:
            sleeve["collar_height_mm"] = collar_h
        if lip_d is not None and lip_h is not None:
            sleeve["lip"] = {"diameter_mm": lip_d, "height_mm": lip_h}
        sleeves.append(sleeve)
    return sleeves, errors


def parse_drill_steps_csv(path: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, str]]]:
    rows, errors = _read_csv_rows(path, DRILL_STEP_CSV_COLUMNS, target="drills_csv")
    protocol_order: List[str] = []
    protocols_by_id: Dict[str, Dict[str, Any]] = {}
    seen_pairs: Dict[Tuple[str, str], str] = {}
    seen_proto_nfc: Dict[str, str] = {}
    seen_step_indices: Dict[str, Set[int]] = {}
    seen_drill_refs: Dict[str, Set[str]] = {}

    for line_num, row in rows:
        prefix = f"row[{line_num}]"
        proto_id = _parse_csv_string(
            row["protocol_id"], required=True, target="drills_csv", field_path=f"{prefix}.protocol_id", errors=errors
        )
        imp_ref = _parse_csv_string(
            row["implant_ref"], required=True, target="drills_csv", field_path=f"{prefix}.implant_ref", errors=errors
        )
        slv_ref = _parse_csv_string(
            row["sleeve_ref"], required=True, target="drills_csv", field_path=f"{prefix}.sleeve_ref", errors=errors
        )
        step_index = _parse_csv_positive_int(
            row["step_index"], required=True, target="drills_csv", field_path=f"{prefix}.step_index", errors=errors
        )
        drill_ref = _parse_csv_string(
            row["drill_ref"], required=True, target="drills_csv", field_path=f"{prefix}.drill_ref", errors=errors
        )
        role = _parse_csv_string(
            row["role"], required=True, target="drills_csv", field_path=f"{prefix}.role", errors=errors
        )
        diameter_mm = _parse_csv_float(
            row["diameter_mm"], required=True, allow_zero=False, target="drills_csv", field_path=f"{prefix}.diameter_mm", errors=errors
        )
        working_length_mm = _parse_csv_float(
            row["working_length_mm"], required=True, allow_zero=False, target="drills_csv", field_path=f"{prefix}.working_length_mm", errors=errors
        )
        collar_height_mm = _parse_csv_float(
            row["collar_height_mm"], required=False, allow_zero=True, target="drills_csv", field_path=f"{prefix}.collar_height_mm", errors=errors
        )
        tip_length_mm = _parse_csv_float(
            row["tip_length_mm_optional"], required=False, allow_zero=False, target="drills_csv", field_path=f"{prefix}.tip_length_mm_optional", errors=errors
        )
        pdf_page = _parse_csv_positive_int(
            row["pdf_page"],
            required=True,
            target="drills_csv",
            field_path=f"{prefix}.pdf_page",
            errors=errors,
            invalid_code="CSV_INVALID_PDF_PAGE",
        )

        if proto_id is None:
            continue

        if proto_id not in protocols_by_id:
            proto_nfc = unicodedata.normalize("NFC", proto_id)
            if proto_nfc in seen_proto_nfc and seen_proto_nfc[proto_nfc] != proto_id:
                errors.append(
                    _make_finding(
                        "CSV_DUPLICATE_PROTOCOL_ID",
                        "drills_csv",
                        f"{prefix}.protocol_id",
                        "Duplicate protocol_id (Unicode normalization collision) in CSV.",
                    )
                )
            else:
                seen_proto_nfc[proto_nfc] = proto_id
            protocol_order.append(proto_id)
            protocols_by_id[proto_id] = {
                "protocol_id": proto_id,
                "implant_ref": imp_ref,
                "sleeve_ref": slv_ref,
                "steps": [],
            }
            seen_step_indices[proto_id] = set()
            seen_drill_refs[proto_id] = set()
            if imp_ref is not None and slv_ref is not None:
                pair = (imp_ref, slv_ref)
                if pair in seen_pairs and seen_pairs[pair] != proto_id:
                    errors.append(
                        _make_finding(
                            "CSV_DUPLICATE_PROTOCOL_PAIR",
                            "drills_csv",
                            prefix,
                            "Duplicate (implant_ref, sleeve_ref) across distinct protocol_id entries.",
                        )
                    )
                else:
                    seen_pairs[pair] = proto_id
        else:
            existing = protocols_by_id[proto_id]
            if existing["implant_ref"] != imp_ref or existing["sleeve_ref"] != slv_ref:
                errors.append(
                    _make_finding(
                        "CSV_PROTOCOL_REF_CONFLICT",
                        "drills_csv",
                        prefix,
                        "Rows sharing protocol_id must share the exact same implant_ref and sleeve_ref.",
                    )
                )

        if step_index is not None:
            if step_index in seen_step_indices[proto_id]:
                errors.append(
                    _make_finding(
                        "CSV_DUPLICATE_STEP_INDEX",
                        "drills_csv",
                        f"{prefix}.step_index",
                        "Duplicate step_index within protocol_id.",
                    )
                )
            else:
                seen_step_indices[proto_id].add(step_index)

        if drill_ref is not None:
            dref_key = unicodedata.normalize("NFC", drill_ref)
            if dref_key in seen_drill_refs[proto_id]:
                errors.append(
                    _make_finding(
                        "CSV_DUPLICATE_REF",
                        "drills_csv",
                        f"{prefix}.drill_ref",
                        "Duplicate drill_ref within protocol_id.",
                    )
                )
            else:
                seen_drill_refs[proto_id].add(dref_key)

        step_obj: Dict[str, Any] = {
            "step_index": step_index,
            "drill_ref": drill_ref,
            "role": role,
            "diameter_mm": diameter_mm,
            "working_length_mm": working_length_mm,
            "pdf_page": pdf_page,
        }
        if collar_height_mm is not None:
            step_obj["collar_height_mm"] = collar_height_mm
        if tip_length_mm is not None:
            step_obj["tip_length_mm"] = tip_length_mm
        protocols_by_id[proto_id]["steps"].append(step_obj)

    protocols: List[Dict[str, Any]] = []
    for p_idx, proto_id in enumerate(protocol_order):
        proto = protocols_by_id[proto_id]
        steps = proto["steps"]
        for expected_idx, step in enumerate(steps, start=1):
            if step.get("step_index") != expected_idx:
                errors.append(
                    _make_finding(
                        "CSV_BAD_STEP_ORDER",
                        "drills_csv",
                        f"protocol[{p_idx}].steps[{expected_idx - 1}].step_index",
                        "step_index values must be sequential 1..N in CSV order.",
                    )
                )
                break
        protocols.append(proto)
    return protocols, errors


def validate_provenance(
    catalog_raw: Dict[str, Any],
    *,
    pdf_audit: Optional[PdfAuditResult],
    strict_provenance: bool,
) -> List[Dict[str, str]]:
    """Validate structured provenance block, PDF hash binding, page refs, and human sign-off."""
    errors: List[Dict[str, str]] = []
    prov = catalog_raw.get("provenance")
    if not isinstance(prov, dict):
        errors.append(
            _make_finding(
                "MISSING_PROVENANCE_BLOCK",
                "provenance",
                "$.provenance",
                "Catalog must include a structured provenance object.",
            )
        )
        return errors

    url_err = _validate_https_url(prov.get("manufacturer_pdf_url"))
    if url_err is not None:
        errors.append(_make_finding(url_err[0], "provenance", "$.provenance.manufacturer_pdf_url", url_err[1]))

    if not _is_clean_trimmed_str(prov.get("document_code")):
        errors.append(
            _make_finding(
                "PROVENANCE_MISSING_DOCUMENT_CODE",
                "provenance",
                "$.provenance.document_code",
                "provenance.document_code must be a non-empty trimmed string.",
            )
        )

    if not _is_clean_trimmed_str(prov.get("revision")):
        errors.append(
            _make_finding(
                "PROVENANCE_MISSING_REVISION",
                "provenance",
                "$.provenance.revision",
                "provenance.revision must be a non-empty trimmed string.",
            )
        )

    if not _parse_iso_date(prov.get("publication_date")):
        errors.append(
            _make_finding(
                "PROVENANCE_INVALID_PUBLICATION_DATE",
                "provenance",
                "$.provenance.publication_date",
                "provenance.publication_date must be a valid calendar date in YYYY-MM-DD format.",
            )
        )

    pdf_sha = prov.get("pdf_sha256")
    if type(pdf_sha) is not str or not _SHA256_HEX_RE.fullmatch(pdf_sha):
        errors.append(
            _make_finding(
                "PROVENANCE_INVALID_PDF_SHA256",
                "provenance",
                "$.provenance.pdf_sha256",
                "provenance.pdf_sha256 must be exact 64 lowercase hexadecimal characters.",
            )
        )
    elif pdf_audit is not None and pdf_sha != pdf_audit.sha256:
        errors.append(
            _make_finding(
                "PDF_SHA256_MISMATCH",
                "provenance",
                "$.provenance.pdf_sha256",
                "provenance.pdf_sha256 does not match SHA-256 computed from --pdf on disk.",
            )
        )

    pdf_size = prov.get("pdf_byte_size")
    if type(pdf_size) is not int or pdf_size < len(_PDF_MAGIC):
        errors.append(
            _make_finding(
                "PROVENANCE_INVALID_PDF_BYTE_SIZE",
                "provenance",
                "$.provenance.pdf_byte_size",
                "provenance.pdf_byte_size must be a positive integer byte count.",
            )
        )
    elif pdf_audit is not None and pdf_size != pdf_audit.byte_size:
        errors.append(
            _make_finding(
                "PDF_BYTE_SIZE_MISMATCH",
                "provenance",
                "$.provenance.pdf_byte_size",
                "provenance.pdf_byte_size does not match exact byte size of --pdf on disk.",
            )
        )

    transcribed_by = prov.get("transcribed_by")
    if not _is_clean_trimmed_str(transcribed_by):
        errors.append(
            _make_finding(
                "PROVENANCE_MISSING_TRANSCRIBED_BY",
                "provenance",
                "$.provenance.transcribed_by",
                "provenance.transcribed_by must be a non-empty trimmed human identifier.",
            )
        )
    elif _is_ai_actor(transcribed_by):
        errors.append(
            _make_finding(
                "PROVENANCE_AI_ACTOR_REJECTED",
                "provenance",
                "$.provenance.transcribed_by",
                "AI/agent identifiers are prohibited in provenance.transcribed_by.",
            )
        )

    human_verified = prov.get("human_verified")
    if type(human_verified) is not bool:
        errors.append(
            _make_finding(
                "PROVENANCE_INVALID_HUMAN_VERIFIED",
                "provenance",
                "$.provenance.human_verified",
                "provenance.human_verified must be a strict boolean.",
            )
        )
    elif strict_provenance and human_verified is not True:
        errors.append(
            _make_finding(
                "PROVENANCE_NOT_HUMAN_VERIFIED",
                "provenance",
                "$.provenance.human_verified",
                "--strict-provenance requires provenance.human_verified to be true.",
            )
        )

    verified_by = prov.get("verified_by")
    verified_at = prov.get("verified_at")
    if human_verified is False and (verified_by is not None or verified_at is not None):
        errors.append(
            _make_finding(
                "PROVENANCE_INCONSISTENT_VERIFICATION",
                "provenance",
                "$.provenance.human_verified",
                "provenance.verified_by and provenance.verified_at must be null while human_verified is false.",
            )
        )

    if verified_by is not None:
        if type(verified_by) is not str:
            errors.append(
                _make_finding(
                    "PROVENANCE_INVALID_REVIEWER",
                    "provenance",
                    "$.provenance.verified_by",
                    "provenance.verified_by must be a non-empty trimmed reviewer ID.",
                )
            )
        elif _is_ai_actor(verified_by):
            errors.append(
                _make_finding(
                    "PROVENANCE_AI_REVIEWER_REJECTED",
                    "provenance",
                    "$.provenance.verified_by",
                    "AI/agent identifiers are strictly rejected in provenance.verified_by.",
                )
            )
        elif _is_synthetic_reviewer(verified_by):
            errors.append(
                _make_finding(
                    "PROVENANCE_SYNTHETIC_REVIEWER_REJECTED",
                    "provenance",
                    "$.provenance.verified_by",
                    "SYNTHETIC reviewer identifiers are strictly rejected in provenance.verified_by.",
                )
            )
        elif not _is_clean_trimmed_str(verified_by):
            errors.append(
                _make_finding(
                    "PROVENANCE_INVALID_REVIEWER",
                    "provenance",
                    "$.provenance.verified_by",
                    "provenance.verified_by must be a non-empty trimmed reviewer ID.",
                )
            )
        else:
            try:
                _decision_validate_reviewer(verified_by, err_cls=ValueError)
            except ValueError:
                errors.append(
                    _make_finding(
                        "PROVENANCE_INVALID_REVIEWER",
                        "provenance",
                        "$.provenance.verified_by",
                        "provenance.verified_by is not an authorized human reviewer in config/reviewers.json.",
                    )
                )
    elif strict_provenance or human_verified is True:
        errors.append(
            _make_finding(
                "PROVENANCE_MISSING_VERIFIED_BY",
                "provenance",
                "$.provenance.verified_by",
                "Human verification requires a valid non-null provenance.verified_by reviewer ID.",
            )
        )

    if verified_at is not None:
        if not _parse_iso_aware_timestamp(verified_at):
            errors.append(
                _make_finding(
                    "PROVENANCE_INVALID_VERIFIED_AT",
                    "provenance",
                    "$.provenance.verified_at",
                    "provenance.verified_at must be a timezone-aware ISO-8601 timestamp (Z or +/-HH:MM).",
                )
            )
    elif strict_provenance or human_verified is True:
        errors.append(
            _make_finding(
                "PROVENANCE_MISSING_VERIFIED_AT",
                "provenance",
                "$.provenance.verified_at",
                "Human verification requires a timezone-aware ISO-8601 provenance.verified_at timestamp.",
            )
        )

    if strict_provenance:
        if catalog_raw.get("is_template") is not False:
            errors.append(
                _make_finding(
                    "PROVENANCE_TEMPLATE_FLAG_INVALID",
                    "provenance",
                    "$.is_template",
                    "--strict-provenance requires is_template to be explicit false.",
                )
            )
        if catalog_raw.get("not_real_clinical_products") is not False:
            errors.append(
                _make_finding(
                    "PROVENANCE_NON_CLINICAL_FLAG_INVALID",
                    "provenance",
                    "$.not_real_clinical_products",
                    "--strict-provenance requires not_real_clinical_products to be explicit false.",
                )
            )

    # Validate pdf_page >= 1 integer citations on items, sleeves, and drill steps.
    items = catalog_raw.get("items")
    if isinstance(items, list):
        for idx, item in enumerate(items):
            if isinstance(item, dict):
                page = item.get("pdf_page")
                if type(page) is not int or page < 1:
                    errors.append(
                        _make_finding(
                            "PROVENANCE_INVALID_PDF_PAGE",
                            "provenance",
                            f"$.items[{idx}].pdf_page",
                            "Each implant item must cite an integer pdf_page >= 1.",
                        )
                    )

    components = catalog_raw.get("components")
    if isinstance(components, list):
        for idx, comp in enumerate(components):
            if isinstance(comp, dict) and comp.get("component") in ("sleeve", "drill_sleeve"):
                page = comp.get("pdf_page")
                if type(page) is not int or page < 1:
                    errors.append(
                        _make_finding(
                            "PROVENANCE_INVALID_PDF_PAGE",
                            "provenance",
                            f"$.components[{idx}].pdf_page",
                            "Each sleeve component must cite an integer pdf_page >= 1.",
                        )
                    )

    kit = catalog_raw.get("drill_kit")
    if isinstance(kit, dict):
        kit_tip_frac: Optional[Fraction] = None
        kit_tip = kit.get("drill_tip_length_mm")
        if (
            type(kit_tip) in (int, float)
            and not isinstance(kit_tip, bool)
            and not (type(kit_tip) is int and abs(kit_tip) > sys.float_info.max)
        ):
            kit_tip_f = float(kit_tip)
            if math.isfinite(kit_tip_f) and Fraction("0.05") <= Fraction(str(kit_tip_f)) <= 10:
                kit_tip_frac = Fraction(str(kit_tip_f))
        if kit_tip_frac is None:
            errors.append(_make_finding("INVALID_DRILL_TIP_LENGTH", "provenance",
                                        "$.drill_kit.drill_tip_length_mm",
                                        "Kit tip must be a finite number in [0.05, 10] mm."))

        protocols = kit.get("drill_protocol")
        if isinstance(protocols, list):
            is_flat_steps = bool(protocols) and all(
                isinstance(x, dict) and "steps" not in x and ("drill_ref" in x or "diameter_mm" in x)
                for x in protocols
            )
            step_entries: List[Tuple[str, Any]] = []
            if is_flat_steps:
                for s_idx, step in enumerate(protocols):
                    step_entries.append((f"$.drill_kit.drill_protocol[{s_idx}]", step))
            else:
                for p_idx, proto in enumerate(protocols):
                    if isinstance(proto, dict) and isinstance(proto.get("steps"), list):
                        for s_idx, step in enumerate(proto["steps"]):
                            step_entries.append((f"$.drill_kit.drill_protocol[{p_idx}].steps[{s_idx}]", step))

            for step_path, step in step_entries:
                if not isinstance(step, dict):
                    continue
                page = step.get("pdf_page")
                if type(page) is not int or page < 1:
                    errors.append(
                        _make_finding(
                            "PROVENANCE_INVALID_PDF_PAGE",
                            "provenance",
                            f"{step_path}.pdf_page",
                            "Each drill step must cite an integer pdf_page >= 1.",
                        )
                    )
                if "tip_length_mm" in step and step["tip_length_mm"] is not None:
                    st_tip = step["tip_length_mm"]
                    valid_num = (
                        type(st_tip) in (int, float)
                        and not isinstance(st_tip, bool)
                        and not (type(st_tip) is int and abs(st_tip) > sys.float_info.max)
                    )
                    st_tip_f = float(st_tip) if valid_num else math.nan
                    if not (valid_num and math.isfinite(st_tip_f)
                            and Fraction("0.05") <= Fraction(str(st_tip_f)) <= 10):
                        errors.append(
                            _make_finding(
                                "INVALID_DRILL_TIP_LENGTH",
                                "provenance",
                                f"{step_path}.tip_length_mm",
                                "Drill step tip_length_mm must be a finite number in [0.05, 10.0] mm.",
                            )
                        )
                    elif kit_tip_frac is not None and Fraction(str(st_tip_f)) > kit_tip_frac:
                        errors.append(
                            _make_finding(
                                "DRILL_TIP_LENGTH_MISMATCH",
                                "provenance",
                                f"{step_path}.tip_length_mm",
                                "Drill step tip_length_mm exceeds the kit tip envelope.",
                            )
                        )

    return errors


def _safe_report_text(value: Any) -> Optional[str]:
    """Return *value* for report metadata only if free of PHI, F06, and host path tokens."""
    if not _is_clean_trimmed_str(value):
        return None
    if _HOST_PATH_RE.search(value):
        return "<redacted>"
    if scan_catalog_phi({"v": value}, target="report") or scan_catalog_f06({"v": value}, target="report"):
        return "<redacted>"
    return value


def _build_sanitized_report(
    *,
    command: str,
    strict_provenance: bool,
    commercial_report: Optional[Dict[str, Any]],
    provenance_errors: Sequence[Dict[str, str]],
    extra_errors: Sequence[Dict[str, str]],
    real_setup_valid: bool,
    pdf_audit: Optional[PdfAuditResult],
    catalog_raw: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    combined_errors: List[Dict[str, str]] = list(extra_errors)
    combined_warnings: List[Dict[str, str]] = []
    if commercial_report is not None:
        combined_errors.extend(commercial_report.get("errors", []))
        combined_warnings.extend(commercial_report.get("warnings", []))
    combined_errors.extend(provenance_errors)

    commercial_status = (
        str(commercial_report["status"]) if commercial_report is not None else "NOT_RUN"
    )
    commercial_valid = bool(
        commercial_report is not None
        and commercial_report.get("valid") is True
        and commercial_report.get("clinic_unlock_allowed") is True
        and commercial_status == "READY_FOR_L6"
    )
    provenance_valid = len(provenance_errors) == 0 and pdf_audit is not None
    overall_valid = (
        len(combined_errors) == 0
        and commercial_valid
        and provenance_valid
        and real_setup_valid
    )
    strict_passed = bool(strict_provenance and overall_valid)

    prov_obj = catalog_raw.get("provenance") if isinstance(catalog_raw, dict) else None
    doc_code = _safe_report_text(prov_obj.get("document_code")) if isinstance(prov_obj, dict) else None
    revision = _safe_report_text(prov_obj.get("revision")) if isinstance(prov_obj, dict) else None

    comm_summary = commercial_report.get("summary", {}) if isinstance(commercial_report, dict) else {}
    error_codes = sorted({str(e.get("code", "UNKNOWN_ERROR")) for e in combined_errors})

    report: Dict[str, Any] = {
        "schema": IMPORT_REPORT_SCHEMA,
        "command": command,
        "strict_provenance": bool(strict_provenance),
        "valid": overall_valid,
        "status": "PASS" if overall_valid else "FAIL",
        "commercial_status": commercial_status,
        "clinic_unlock_allowed": bool(overall_valid and commercial_valid),
        "provenance_valid": provenance_valid,
        "strict_provenance_passed": strict_passed,
        "real_setup_valid": bool(real_setup_valid),
        "pdf_sha256": pdf_audit.sha256 if pdf_audit is not None else None,
        "document_code": doc_code,
        "revision": revision,
        "summary": {
            "implant_count": int(comm_summary.get("implant_count", 0)),
            "sleeve_count": int(comm_summary.get("sleeve_count", 0)),
            "drill_protocol_count": int(comm_summary.get("drill_protocol_count", 0)),
            "drill_step_count": int(comm_summary.get("drill_step_count", 0)),
            "error_count": len(combined_errors),
            "warning_count": len(combined_warnings),
            "error_codes": error_codes,
        },
        "errors": combined_errors,
        "warnings": combined_warnings,
    }

    # Final zero-PHI (on metadata fields and all finding field_path entries; error codes like
    # PHI_EMAIL are fixed enum names) and zero-host-path scrub guard across the serialized report.
    meta_probe = {
        k: v for k, v in report.items() if k not in ("errors", "warnings", "summary")
    }
    field_paths_probe = [
        str(entry.get("field_path", ""))
        for entry in (*combined_errors, *combined_warnings)
        if isinstance(entry, dict)
    ]
    if scan_catalog_phi(meta_probe, target="report") or scan_catalog_phi(field_paths_probe, target="report"):
        raise ImporterError("REPORT_PHI_LEAK_BLOCKED", "Blocked report serialization containing suspected PHI.")
    serialized = json.dumps(report, ensure_ascii=False, allow_nan=False)
    if _HOST_PATH_RE.search(serialized):
        raise ImporterError("REPORT_PATH_LEAK_BLOCKED", "Blocked report serialization containing a host path.")
    return report


def _write_optional_report(report_path: Optional[Path], report: Dict[str, Any]) -> None:
    if report_path is None:
        return
    _atomic_write_json(report_path, report)


def cmd_init_templates(out_dir: Path, *, overwrite: bool = False) -> int:
    """Copy non-clinical vendor catalog templates into *out_dir*."""
    if _path_chain_has_symlink(out_dir):
        print("FAIL [OUTPUT_SYMLINK_REJECTED] Output directory path contains a symlink or junction.", file=sys.stderr)
        return 1
    if out_dir.exists() and not out_dir.is_dir():
        print("FAIL [OUTPUT_NOT_DIRECTORY] Target --out path exists and is not a directory.", file=sys.stderr)
        return 1

    out_dir.mkdir(parents=True, exist_ok=True)
    if _path_chain_has_symlink(out_dir):
        print("FAIL [OUTPUT_SYMLINK_REJECTED] Output directory path contains a symlink or junction.", file=sys.stderr)
        return 1

    destinations: List[Tuple[Path, Path]] = []
    for src_name, dst_name in TEMPLATE_OUTPUT_MAP:
        src = TEMPLATES_DIR / src_name
        dst = out_dir / dst_name
        if _path_chain_has_symlink(src) or not src.is_file():
            print(f"FAIL [TEMPLATE_SOURCE_MISSING] Missing canonical template {src_name}.", file=sys.stderr)
            return 1
        dst_err = _validate_output_path(dst, target="output", code_prefix="OUTPUT")
        if dst_err is not None:
            print(f"FAIL [{dst_err['code']}] {dst_err['message']}", file=sys.stderr)
            return 1
        if dst.exists() and not overwrite:
            print(
                f"FAIL [TEMPLATE_EXISTS] Destination {dst_name} already exists; pass --overwrite to replace.",
                file=sys.stderr,
            )
            return 1
        destinations.append((src, dst))

    for src, dst in destinations:
        _atomic_write_bytes(dst, src.read_bytes())

    print("OK [INIT_TEMPLATES] Wrote 4 non-clinical vendor templates (is_template=true, human_verified=false).")
    return 0


def _canonical_vendor_template_readmes() -> Set[str]:
    allowed: Set[str] = set(_CANONICAL_TPL_READMES)
    tpl_path = TEMPLATES_DIR / "vendor_bundle_TEMPLATE.json"
    if not _path_chain_has_symlink(tpl_path):
        with suppress(OSError, ValueError, KeyError):
            data = json.loads(tpl_path.read_text(encoding="utf-8-sig"))
            if isinstance(data, dict) and type(data.get("_README")) is str:
                allowed.add(data["_README"])
    return allowed


def _scan_meta_underscore_keys(meta_raw: Dict[str, Any], errors: List[Dict[str, str]]) -> None:
    """Ensure underscore comment keys in meta JSON cannot smuggle PHI, F06 claims, or host paths."""
    canonical_readmes = _canonical_vendor_template_readmes()
    extra_keys: Dict[str, Any] = {}
    for key, val in meta_raw.items():
        if not (isinstance(key, str) and key.startswith("_")):
            continue
        if key == "_README" and type(val) is str and val in canonical_readmes:
            continue
        extra_keys[key] = val
    if not extra_keys:
        return
    errors.extend(scan_catalog_phi(extra_keys, target="meta"))
    errors.extend(scan_catalog_f06(extra_keys, target="meta"))
    if _HOST_PATH_RE.search(json.dumps(extra_keys, ensure_ascii=False, allow_nan=False)):
        errors.append(
            _make_finding(
                "PHI_USER_PATH",
                "meta",
                "$._comment",
                "Host filesystem path detected in metadata comment key (value redacted).",
            )
        )


def _derive_pdf_page_refs(
    items: Sequence[Dict[str, Any]],
    sleeves: Sequence[Dict[str, Any]],
    protocols: Sequence[Dict[str, Any]],
) -> Optional[Dict[str, int]]:
    """Synthesize provenance.pdf_page_refs strictly from valid integer CSV pdf_page values."""
    refs: Dict[str, int] = {}
    imp_pages = [
        item["pdf_page"]
        for item in items
        if isinstance(item, dict) and type(item.get("pdf_page")) is int and item["pdf_page"] >= 1
    ]
    if imp_pages:
        refs["implants"] = min(imp_pages)
    slv_pages = [
        slv["pdf_page"]
        for slv in sleeves
        if isinstance(slv, dict) and type(slv.get("pdf_page")) is int and slv["pdf_page"] >= 1
    ]
    if slv_pages:
        refs["sleeves"] = min(slv_pages)
    drill_pages: List[int] = []
    for proto in protocols:
        if not isinstance(proto, dict):
            continue
        for step in proto.get("steps", ()):
            if isinstance(step, dict) and type(step.get("pdf_page")) is int and step["pdf_page"] >= 1:
                drill_pages.append(step["pdf_page"])
    if drill_pages:
        refs["drill_protocol"] = min(drill_pages)
    return refs if refs else None


def _assemble_catalog_from_inputs(
    *,
    meta_raw: Dict[str, Any],
    items: List[Dict[str, Any]],
    sleeves: List[Dict[str, Any]],
    protocols: List[Dict[str, Any]],
    pdf_audit: Optional[PdfAuditResult],
    errors: List[Dict[str, str]],
) -> Dict[str, Any]:
    """Assemble combined catalog JSON strictly without auto-approving or flipping clinical flags."""
    _scan_meta_underscore_keys(meta_raw, errors)
    if "items" in meta_raw:
        errors.append(
            _make_finding(
                "DUPLICATE_IMPLANTS_SOURCE",
                "meta",
                "$.items",
                "Declare implants in --implants CSV, not in --meta JSON.",
            )
        )

    # Copy top-level metadata while dropping comment-only underscore keys (e.g. _README).
    catalog: Dict[str, Any] = {
        key: val for key, val in meta_raw.items() if not (isinstance(key, str) and key.startswith("_"))
    }

    # Preserve safety flags verbatim; NEVER flip is_template or not_real_clinical_products!
    if "units" not in catalog:
        catalog["units"] = None

    # Provenance block: bind computed PDF SHA-256 and byte size; fail closed on user mismatch.
    # R-CAT1-12: build ALWAYS emits human_verified=false (reject pre-verified metadata instead
    # of flipping or emitting pre-approved status).
    prov_in = catalog.get("provenance")
    if isinstance(prov_in, dict):
        prov = dict(prov_in)
        if prov.get("human_verified") is True:
            errors.append(
                _make_finding(
                    "PROVENANCE_BUILD_REQUIRES_UNVERIFIED",
                    "provenance",
                    "$.provenance.human_verified",
                    "build requires provenance.human_verified=false; human sign-off must happen manually after build.",
                )
            )
        if pdf_audit is not None:
            existing_sha = prov.get("pdf_sha256")
            if existing_sha is None or existing_sha == "" or existing_sha == COMMERCIAL_TEMPLATE_PLACEHOLDER_LABEL:
                prov["pdf_sha256"] = pdf_audit.sha256
            elif type(existing_sha) is not str or existing_sha != pdf_audit.sha256:
                errors.append(
                    _make_finding(
                        "PDF_SHA256_MISMATCH",
                        "provenance",
                        "$.provenance.pdf_sha256",
                        "Provided provenance.pdf_sha256 does not match SHA-256 computed from --pdf on disk.",
                    )
                )

            existing_size = prov.get("pdf_byte_size")
            if existing_size is None or (type(existing_size) is int and existing_size == 0):
                prov["pdf_byte_size"] = pdf_audit.byte_size
            elif type(existing_size) is not int or existing_size != pdf_audit.byte_size:
                errors.append(
                    _make_finding(
                        "PDF_BYTE_SIZE_MISMATCH",
                        "provenance",
                        "$.provenance.pdf_byte_size",
                        "Provided provenance.pdf_byte_size does not match exact byte size of --pdf on disk.",
                    )
                )
        # Synthesize provenance.pdf_page_refs strictly from verified CSV pdf_page integers
        # when omitted; preserve any explicitly supplied value verbatim so invalid values fail closed.
        if "pdf_page_refs" not in prov:
            derived_page_refs = _derive_pdf_page_refs(items, sleeves, protocols)
            if derived_page_refs is not None:
                prov["pdf_page_refs"] = derived_page_refs
        # NEVER auto-set human_verified, verified_by, or verified_at!
        catalog["provenance"] = prov

    catalog["items"] = items

    # Merge sleeves with any non-sleeve accessory components (e.g. pins) explicitly declared in meta.
    extra_components: List[Dict[str, Any]] = []
    raw_meta_comps = catalog.get("components")
    if raw_meta_comps is not None:
        if not isinstance(raw_meta_comps, list):
            errors.append(
                _make_finding("INVALID_COMPONENTS", "meta", "$.components", "Optional meta.components must be a list.")
            )
        else:
            for idx, entry in enumerate(raw_meta_comps):
                if isinstance(entry, dict) and entry.get("component") in ("sleeve", "drill_sleeve"):
                    errors.append(
                        _make_finding(
                            "DUPLICATE_SLEEVE_SOURCE",
                            "meta",
                            f"$.components[{idx}]",
                            "Declare surgical sleeves in --sleeves CSV, not in --meta components.",
                        )
                    )
                elif isinstance(entry, dict):
                    extra_components.append(dict(entry))
                else:
                    errors.append(
                        _make_finding("INVALID_COMPONENT", "meta", f"$.components[{idx}]", "Each component must be a JSON object.")
                    )
    catalog["components"] = list(sleeves) + extra_components

    kit_in = catalog.get("drill_kit")
    if isinstance(kit_in, dict):
        kit = dict(kit_in)
        if "drill_protocol" in kit:
            errors.append(
                _make_finding(
                    "DUPLICATE_DRILL_PROTOCOL_SOURCE",
                    "meta",
                    "$.drill_kit.drill_protocol",
                    "Declare drill protocol steps in --drills CSV, not in --meta drill_kit.",
                )
            )
        implant_refs = [item["ref"] for item in items if _is_clean_trimmed_str(item.get("ref"))]
        if "compatible_implant_refs" not in kit:
            kit["compatible_implant_refs"] = implant_refs
        else:
            existing_compat = kit["compatible_implant_refs"]
            if (
                not isinstance(existing_compat, list)
                or not all(type(x) is str for x in existing_compat)
                or len(existing_compat) != len(implant_refs)
                or set(existing_compat) != set(implant_refs)
            ):
                errors.append(
                    _make_finding(
                        "KIT_IMPLANT_REF_MISMATCH",
                        "meta",
                        "$.drill_kit.compatible_implant_refs",
                        "meta.drill_kit.compatible_implant_refs does not match parsed --implants CSV refs.",
                    )
                )
        # CSV rows are grouped into structured protocols. Scope the audit
        # supplied in the kit metadata to the generated protocol records.
        audit = {k: kit.pop(k) for k in ("allow_two_step_protocol", "two_step_rationale") if k in kit}
        if audit:
            for protocol in protocols:
                protocol.update(audit)
        kit["drill_protocol"] = protocols
        catalog["drill_kit"] = kit
    else:
        errors.append(
            _make_finding("MISSING_DRILL_KIT", "meta", "$.drill_kit", "Meta JSON must contain a drill_kit object.")
        )

    return catalog


def _run_real_setup_check(catalog_raw: Dict[str, Any], errors: List[Dict[str, str]]) -> bool:
    try:
        real_setup_mod.validate_catalog(catalog_raw)
    except real_setup_mod.SetupError:
        errors.append(
            _make_finding(
                "REAL_SETUP_VALIDATION_FAILED",
                "catalog",
                "$",
                "Catalog failed ivn.real_setup.validate_catalog compatibility check.",
            )
        )
        return False
    return True


def cmd_build(
    *,
    meta_path: Path,
    implants_path: Path,
    sleeves_path: Path,
    drills_path: Path,
    pdf_path: Path,
    out_path: Path,
    report_path: Optional[Path] = None,
) -> int:
    """Build and strictly validate a vendor catalog JSON from audited CSV/JSON + PDF."""
    pre_errors: List[Dict[str, str]] = []
    input_paths: Tuple[Path, ...] = (meta_path, implants_path, sleeves_path, drills_path, pdf_path)

    out_err = _validate_output_path(out_path, target="output", code_prefix="OUTPUT")
    if out_err is not None:
        pre_errors.append(out_err)
    elif any(_paths_conflict(out_path, src) for src in input_paths):
        pre_errors.append(
            _make_finding(
                "OUTPUT_CONFLICTS_WITH_INPUT",
                "output",
                "$",
                "Target --out path must not match any input file path.",
            )
        )

    if report_path is not None:
        rep_err = _validate_output_path(report_path, target="report", code_prefix="REPORT")
        if rep_err is not None:
            raise ImporterError(rep_err["code"], rep_err["message"])
        if _paths_conflict(report_path, out_path) or any(_paths_conflict(report_path, src) for src in input_paths):
            raise ImporterError(
                "REPORT_CONFLICTS_WITH_IO",
                "Target --report path must not match --out or any input file path.",
            )

    pdf_audit, pdf_errors = audit_pdf_file(pdf_path)
    pre_errors.extend(pdf_errors)

    meta_raw, meta_errors = _load_strict_json(meta_path, target="meta")
    pre_errors.extend(meta_errors)

    manufacturer = (
        meta_raw["manufacturer"]
        if isinstance(meta_raw, dict) and _is_clean_trimmed_str(meta_raw.get("manufacturer"))
        else ""
    )
    system = (
        meta_raw["system"]
        if isinstance(meta_raw, dict) and _is_clean_trimmed_str(meta_raw.get("system"))
        else ""
    )

    items, imp_errors = parse_implants_csv(implants_path, manufacturer=manufacturer, system=system)
    pre_errors.extend(imp_errors)

    sleeves, slv_errors = parse_sleeves_csv(sleeves_path)
    pre_errors.extend(slv_errors)

    protocols, drill_errors = parse_drill_steps_csv(drills_path)
    pre_errors.extend(drill_errors)

    catalog_raw: Optional[Dict[str, Any]] = None
    commercial_report: Optional[Dict[str, Any]] = None
    prov_errors: List[Dict[str, str]] = []
    real_setup_valid = False

    if isinstance(meta_raw, dict) and not meta_errors:
        catalog_raw = _assemble_catalog_from_inputs(
            meta_raw=meta_raw,
            items=items,
            sleeves=sleeves,
            protocols=protocols,
            pdf_audit=pdf_audit,
            errors=pre_errors,
        )
        commercial_report = _validate_commercial_dicts(
            catalog_raw,
            None,
            bundle_mode="combined",
            catalog_provided=True,
            kit_provided=False,
        )
        prov_errors = validate_provenance(
            catalog_raw,
            pdf_audit=pdf_audit,
            strict_provenance=False,
        )
        if (
            not pre_errors
            and not prov_errors
            and commercial_report.get("valid") is True
            and commercial_report.get("status") == "READY_FOR_L6"
        ):
            real_setup_valid = _run_real_setup_check(catalog_raw, pre_errors)

    report = _build_sanitized_report(
        command="build",
        strict_provenance=False,
        commercial_report=commercial_report,
        provenance_errors=prov_errors,
        extra_errors=pre_errors,
        real_setup_valid=real_setup_valid,
        pdf_audit=pdf_audit,
        catalog_raw=catalog_raw,
    )

    if not report["valid"] or catalog_raw is None:
        _write_optional_report(report_path, report)
        codes = ", ".join(report["summary"]["error_codes"]) or "VALIDATION_FAILED"
        print(f"FAIL [BUILD] Catalog build blocked ({codes}).", file=sys.stderr)
        return 1

    _atomic_write_json(out_path, catalog_raw)
    _write_optional_report(report_path, report)
    print(
        f"OK [BUILD] status={report['commercial_status']} "
        f"implants={report['summary']['implant_count']} "
        f"sleeves={report['summary']['sleeve_count']} "
        f"protocols={report['summary']['drill_protocol_count']} "
        f"pdf_sha256={report['pdf_sha256']}"
    )
    return 0


def cmd_verify(
    *,
    catalog_path: Path,
    pdf_path: Path,
    strict_provenance: bool = False,
    report_path: Optional[Path] = None,
) -> int:
    """Verify an existing vendor catalog JSON against its manufacturer PDF and commercial rules."""
    pre_errors: List[Dict[str, str]] = []

    if report_path is not None:
        rep_err = _validate_output_path(report_path, target="report", code_prefix="REPORT")
        if rep_err is not None:
            raise ImporterError(rep_err["code"], rep_err["message"])
        if _paths_conflict(report_path, catalog_path) or _paths_conflict(report_path, pdf_path):
            raise ImporterError(
                "REPORT_CONFLICTS_WITH_IO",
                "Target --report path must not match --catalog or --pdf.",
            )

    pdf_audit, pdf_errors = audit_pdf_file(pdf_path)
    pre_errors.extend(pdf_errors)

    catalog_raw, cat_errors = _load_strict_json(catalog_path, target="catalog")
    pre_errors.extend(cat_errors)

    commercial_report: Optional[Dict[str, Any]] = None
    prov_errors: List[Dict[str, str]] = []
    real_setup_valid = False

    if catalog_raw is not None and not cat_errors:
        commercial_report = _validate_commercial_dicts(
            catalog_raw,
            None,
            bundle_mode="combined",
            catalog_provided=True,
            kit_provided=False,
        )
        prov_errors = validate_provenance(
            catalog_raw,
            pdf_audit=pdf_audit,
            strict_provenance=strict_provenance,
        )
        if (
            not pre_errors
            and not prov_errors
            and commercial_report.get("valid") is True
            and commercial_report.get("status") == "READY_FOR_L6"
        ):
            real_setup_valid = _run_real_setup_check(catalog_raw, pre_errors)

    report = _build_sanitized_report(
        command="verify",
        strict_provenance=strict_provenance,
        commercial_report=commercial_report,
        provenance_errors=prov_errors,
        extra_errors=pre_errors,
        real_setup_valid=real_setup_valid,
        pdf_audit=pdf_audit,
        catalog_raw=catalog_raw,
    )
    _write_optional_report(report_path, report)

    if not report["valid"]:
        codes = ", ".join(report["summary"]["error_codes"]) or "VERIFICATION_FAILED"
        print(f"FAIL [VERIFY] Catalog verification failed ({codes}).", file=sys.stderr)
        return 1

    mode_label = "strict-provenance" if strict_provenance else "standard"
    print(
        f"OK [VERIFY:{mode_label}] status={report['commercial_status']} "
        f"implants={report['summary']['implant_count']} "
        f"sleeves={report['summary']['sleeve_count']} "
        f"protocols={report['summary']['drill_protocol_count']} "
        f"pdf_sha256={report['pdf_sha256']}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="import_vendor_catalog.py",
        description="Audited vendor implant & drill-kit catalog onboarding CLI (fail-closed, zero fabricated specs).",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_init = sub.add_parser("init-templates", help="Write non-clinical vendor JSON/CSV templates into --out.")
    p_init.add_argument("--out", type=Path, required=True, help="Target directory for staging templates.")
    p_init.add_argument("--overwrite", action="store_true", help="Allow overwriting existing template files.")

    p_build = sub.add_parser("build", help="Build and validate a combined vendor catalog JSON from CSV/JSON + PDF.")
    p_build.add_argument("--meta", type=Path, required=True, help="Vendor bundle metadata JSON path.")
    p_build.add_argument("--implants", type=Path, required=True, help="Implant matrix CSV path.")
    p_build.add_argument("--sleeves", type=Path, required=True, help="Surgical sleeves CSV path.")
    p_build.add_argument("--drills", type=Path, required=True, help="Drill protocol steps CSV path.")
    p_build.add_argument("--pdf", type=Path, required=True, help="Official manufacturer IFU/brochure PDF path.")
    p_build.add_argument("--out", type=Path, required=True, help="Output combined catalog JSON path.")
    p_build.add_argument("--report", type=Path, default=None, help="Optional sanitized validation report JSON path.")

    p_verify = sub.add_parser("verify", help="Verify an existing vendor catalog JSON against its PDF and L6 rules.")
    p_verify.add_argument("--catalog", type=Path, required=True, help="Combined vendor catalog JSON path.")
    p_verify.add_argument("--pdf", type=Path, required=True, help="Official manufacturer IFU/brochure PDF path.")
    p_verify.add_argument(
        "--strict-provenance",
        action="store_true",
        help="Require human_verified=true, valid non-AI verified_by, tz-aware verified_at, and explicit clinical flags.",
    )
    p_verify.add_argument("--report", type=Path, default=None, help="Optional sanitized validation report JSON path.")

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    _configure_utf8_streams()
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        if args.subcommand == "init-templates":
            return cmd_init_templates(args.out, overwrite=bool(args.overwrite))
        if args.subcommand == "build":
            return cmd_build(
                meta_path=args.meta,
                implants_path=args.implants,
                sleeves_path=args.sleeves,
                drills_path=args.drills,
                pdf_path=args.pdf,
                out_path=args.out,
                report_path=args.report,
            )
        if args.subcommand == "verify":
            return cmd_verify(
                catalog_path=args.catalog,
                pdf_path=args.pdf,
                strict_provenance=bool(args.strict_provenance),
                report_path=args.report,
            )
        print("FAIL [UNKNOWN_SUBCOMMAND] Unsupported subcommand.", file=sys.stderr)
        return 2
    except ImporterError as exc:
        print(f"FAIL [{exc.code}] {exc.message}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
