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

_SAFE_TECH_EXTENSIONS: frozenset[str] = (
    TEXT_EXTENSIONS
    | FORBIDDEN_EXTENSIONS
    | frozenset({".xml", ".py", ".ps1", ".bat", ".npz", ".bin", ".gz"})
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
_APOSTROPHE_IN_PATH = (
    r"(?<=[A-Za-z0-9\u00C0-\u1EFF])'"
    r"(?=[A-Za-z0-9_\u00C0-\u1EFF]|[\\/][A-Za-z0-9_\u00C0-\u1EFF]|[ \t]+[A-Za-z0-9\u00C0-\u1EFF])"
)
_PAREN_IN_PATH = r"\([^()\r\n\"<>|;\]}:\\/]{1,48}\)"
_PATH_SEG_ATOM = (
    r"(?:[^\r\n\"'<>|;\]}:\\/()]|" + _PAREN_IN_PATH + r"|" + _APOSTROPHE_IN_PATH + r")"
)
_PATH_SEG_NONSPACE_ATOM = (
    r"(?:[^\s\r\n\"'<>|;\]}:\\/()]|" + _PAREN_IN_PATH + r"|" + _APOSTROPHE_IN_PATH + r")"
)
_KNOWN_LEAF_EXT_PAT = (
    r"(?i:[.](?:dcm|dicom|nii|gz|bz2|xz|zst|nrrd|nhdr|mha|mhd|stl|ply|obj"
    r"|png|jpg|jpeg|bmp|tif|tiff|webp|svg|pdf"
    r"|txt|log|json|jsonl|ndjson|md|rst|yaml|yml|toml|ini|cfg|conf|csv|tsv|xml|html|htm"
    r"|py|pyc|pyo|pyd|ps1|psm1|bat|cmd|sh|zsh|bash|exe|msi|dll|so|dylib|app"
    r"|npz|npy|pt|pth|onnx|h5|hdf5|pkl|pickle|parquet|sqlite|sqlite3|db"
    r"|zip|7z|tar|rar|whl|egg|bak|tmp|old|lock|pid|out|err))"
)
_INTERM_SEG_ATOM = r"(?:(?!" + _KNOWN_LEAF_EXT_PAT + r"\s)" + _PATH_SEG_ATOM + r")"
_INTERM_DIR_SEG_PAT = (
    _PATH_SEG_NONSPACE_ATOM
    + r"(?:"
    + _INTERM_SEG_ATOM
    + r"*"
    + _PATH_SEG_NONSPACE_ATOM
    + r")?"
)
_LEAF_WITH_EXT_PAT = (
    _INTERM_SEG_ATOM
    + r"+?"
    + _KNOWN_LEAF_EXT_PAT
    + r"(?:[ \t]*"
    + _KNOWN_LEAF_EXT_PAT
    + r")*(?=$|[\s\r\n\"'<>|;\]}),:?#])"
)
_LEAF_PLAIN_NO_SPACE = (
    r"(?:[^\s\r\n\"'<>|;\]}:\\/(),?#-]|"
    + _PAREN_IN_PATH
    + r"|"
    + _APOSTROPHE_IN_PATH
    + r"|-(?!\s)|,(?!\s))"
)
_LEAF_PLAIN_PAT = (
    _LEAF_PLAIN_NO_SPACE + r"(?:" + _LEAF_PLAIN_NO_SPACE + r"|[ \t]+(?!-\s)" + _LEAF_PLAIN_NO_SPACE + r")*"
)
_INTERM_DIRS_PAT = r"(?:" + _INTERM_DIR_SEG_PAT + r"[\\/]+)*"
_PATH_CONT_PAT = _INTERM_DIRS_PAT + r"(?:" + _LEAF_WITH_EXT_PAT + r"|" + _LEAF_PLAIN_PAT + r")?"
_PATH_CONT_REQ_PAT = (
    r"(?:(?:"
    + _INTERM_DIR_SEG_PAT
    + r"[\\/]+)+(?:"
    + _LEAF_WITH_EXT_PAT
    + r"|"
    + _LEAF_PLAIN_PAT
    + r")?|(?:"
    + _LEAF_WITH_EXT_PAT
    + r"|"
    + _LEAF_PLAIN_PAT
    + r"))"
)
_QUOTED_BODY_PAT = r"(?:(?!:\s)(?!\\\")[^\"\r\n])*"
_QUOTED_HOME_PATH_RE = re.compile(
    r"(?i)(?<=\")(?:"
    r"file://(?:localhost)?(?:/+(?:"
    + "|".join(_POSIX_HOME_ROOTS)
    + r")(?=[\\/\"])|/*[A-Za-z][:|](?:\\+|/+)Users(?![A-Za-z0-9_]))"
    r"|[A-Za-z]:(?:\\+|/+)Users(?![A-Za-z0-9_])"
    r"|/(?:"
    + "|".join(_POSIX_HOME_ROOTS)
    + r")(?=[\\/])"
    r")"
    + _QUOTED_BODY_PAT
)
_QUOTED_PATH_RE = re.compile(
    r"(?i)(?<=\")(?:"
    r"file://(?:[\\/]+|[^\\/\s\r\n\"'<>|;\]}:]+[\\/]+)"
    r"|[A-Za-z]:(?:\\+|/+)"
    r"|\\\\+[^\\/\s\r\n\"'<>|;\]}:]+(?:\\+|/+)"
    r"|//[^/\s\r\n\"'<>|;\]}:]+/"
    r"|/(?:"
    + "|".join(_POSIX_SCRUB_ROOTS)
    + r")(?=[\\/])"
    r")"
    + _QUOTED_BODY_PAT
)
_SQUOTED_BODY_PAT = (
    r"(?:(?!:\s)(?:[^'\r\n]|(?<=[A-Za-z0-9\u00C0-\u1EFF])'(?=[A-Za-z0-9_\u00C0-\u1EFF\\/])))*'"
)
_SQUOTED_HOME_PATH_RE = re.compile(
    r"(?i)'(?:"
    r"file://(?:localhost)?(?:/+(?:"
    + "|".join(_POSIX_HOME_ROOTS)
    + r")(?=[\\/'])|/*[A-Za-z][:|](?:\\+|/+)Users(?![A-Za-z0-9_]))"
    r"|[A-Za-z]:(?:\\+|/+)Users(?![A-Za-z0-9_])"
    r"|/(?:"
    + "|".join(_POSIX_HOME_ROOTS)
    + r")(?=[\\/])"
    r")"
    + _SQUOTED_BODY_PAT
)
_SQUOTED_PATH_RE = re.compile(
    r"(?i)'(?:"
    r"file://(?:[\\/]+|[^\\/\s\r\n\"'<>|;\]}:]+[\\/]+)"
    r"|[A-Za-z]:(?:\\+|/+)"
    r"|\\\\+[^\\/\s\r\n\"'<>|;\]}:]+(?:\\+|/+)"
    r"|//[^/\s\r\n\"'<>|;\]}:]+/"
    r"|/(?:"
    + "|".join(_POSIX_SCRUB_ROOTS)
    + r")(?=[\\/])"
    r")"
    + _SQUOTED_BODY_PAT
)
_FILE_URI_HOME_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9])file://(?:localhost)?(?:"
    r"/+(?:"
    + "|".join(_POSIX_HOME_ROOTS)
    + r")(?:[\\/]+"
    + _PATH_CONT_PAT
    + r"|[\\/]*)"
    r"|/*[A-Za-z][:|][\\/]+"
    + "Users"
    + r"(?![A-Za-z0-9_])(?:[\\/]+"
    + _PATH_CONT_PAT
    + r"|[\\/]*)"
    r")"
)
_FILE_URI_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9])file://(?:"
    r"[\\/]*[^\s\r\n\"'<>|;\]}:\\/]+(?:[:|][\\/]+|[\\/]+)"
    + _PATH_CONT_PAT
    + r"|[\\/]+"
    + _PATH_CONT_REQ_PAT
    + r")"
)
_HOME_PATH_RE = re.compile(
    r"(?:(?<![A-Za-z0-9_])[A-Za-z]:[\\/]+"
    + "Users"
    + r"(?![A-Za-z0-9_])(?:[\\/]+"
    + _PATH_CONT_PAT
    + r")?|(?<![A-Za-z0-9_.\u00C0-\u1EFF:/])/(?:"
    + "|".join(_POSIX_HOME_ROOTS)
    + r")/[\\/]*(?:"
    + _PATH_CONT_REQ_PAT
    + r"))",
    re.IGNORECASE,
)
_UNC_PATH_RE = re.compile(
    r"(?:\\\\+[^\\/\s\r\n\"'<>|;\]}:]+[\\/]+"
    + _PATH_CONT_REQ_PAT
    + r"|(?<![A-Za-z0-9_:])//[^/\s\r\n\"'<>|;\]}:]+/[\\/]*"
    + _PATH_CONT_REQ_PAT
    + r")"
)
_WIN_ABS_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_])[A-Za-z]:[\\/]+" + _PATH_CONT_REQ_PAT,
)
_POSIX_PATIENT_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_.\u00C0-\u1EFF:/])/(?:"
    + "|".join(_POSIX_SCRUB_ROOTS)
    + r")/[\\/]*"
    + _PATH_CONT_REQ_PAT,
    re.IGNORECASE,
)
_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+(?![A-Za-z0-9.-])"
)
_DICOM_PATIENT_TAG_RE = re.compile(
    r"(?i)(?:"
    r"(?P<d_hdr>\(\s*0010\s*,\s*[0-9a-f]{4}\s*\)[^:=\[\r\n]*(?:[:=]\s*|\[\s*))"
    r"(?:\"(?P<d_dq>(?:\\.|[^\"\\\r\n])*)\"|'(?P<d_sq>(?:\\.|[^'\\\r\n])*)'"
    r"|\[(?P<d_bq>[^\]\r\n]*)\]|(?P<d_uq>[^\r\n\]]+))"
    r"|(?P<d_vr>\(\s*0010\s*,\s*[0-9a-f]{4}\s*\)\s+[A-Z]{2}\s+)(?!\[|[:=])(?P<d_vruq>[^\r\n#]+)"
    r"|(?P<d_pipe>\b0010\|[0-9a-f]{4}\b[\"']?\s*[:=]\s*)"
    r"(?:\"(?P<p_dq>(?:\\.|[^\"\\\r\n])*)\"|'(?P<p_sq>(?:\\.|[^'\\\r\n])*)'|(?P<p_uq>[^\r\n,;}\]]+))"
    r")"
)
_PHI_KEY_CORE_PAT = (
    r"(?:other[\s_.-]*)?patient(?:'s|s)?(?:[\s_.-]*(?:names?|ids?|uids?|codes?"
    r"|birth[\s_.-]*(?:date|name|time)|mother[\s_.-]*birth[\s_.-]*name|dob"
    r"|phones?|telephone(?:[\s_.-]*numbers?)?|tel|mobile|emails?|address(?:es)?"
    r"|mrn|ssn|sex|gender|age|size|weight|comments?|info|notes?))?"
    r"(?:[\s_.-]+(?:PN|LO|DA|SH|CS|AS|LT|ST|UT))?"
    r"|person[\s_.-]*names?"
    r"|(?:mã[\s_.-]*|ma[\s_.-]*|tên[\s_.-]*|ten[\s_.-]*)?(?:bệnh[\s_.-]*nhân|benh[\s_.-]*nhan)"
    r"|(?:mã|ma|tên|ten)[\s_.-]*bn"
    r"|họ[\s_.-]*(?:và[\s_.-]*)?tên|ho[\s_.-]*(?:va[\s_.-]*)?ten"
    r"|ngày[\s_.-]*sinh|ngay[\s_.-]*sinh|năm[\s_.-]*sinh|nam[\s_.-]*sinh"
    r"|birth[\s_.-]*(?:date|name|time)"
    r"|full[\s_.-]*name|(?:first|last|given|family|middle|sur|maiden|mother[\s_.-]*birth)[\s_.-]*name"
    r"|căn[\s_.-]*cước(?:[\s_.-]*công[\s_.-]*dân)?|can[\s_.-]*cuoc(?:[\s_.-]*cong[\s_.-]*dan)?"
    r"|(?:số[\s_.-]*)?điện[\s_.-]*thoại|(?:so[\s_.-]*)?dien[\s_.-]*thoai"
    r"|địa[\s_.-]*chỉ|dia[\s_.-]*chi"
    r"|(?:(?:home|street|mailing|postal|residential|billing|current|permanent|clinic|contact)[\s_.-]*)?"
    r"address(?:[\s_.-]*line[\s_.-]*\d*)?"
    r"|(?:(?:mobile|cell|home|work|contact|primary|emergency)[\s_.-]*)?"
    r"(?:phone|tel|telephone)(?:[\s_.-]*(?:number|numbers|no|num))?"
    r"|(?:(?:contact|personal|work)[\s_.-]*)?e-?mail(?:[\s_.-]*address)?"
    r"|cccd|cmnd|mrn|ssn|dob|sđt|sdt|mobile|hsba"
)
_NEXT_KV_START_PAT = (
    r"(?:(?:"
    + _PHI_KEY_CORE_PAT
    + r")|(?:\\?[\"'])?[A-Za-z_\u00C0-\u1EFF][A-Za-z0-9_.\u00C0-\u1EFF-]{0,32}(?:\\?[\"'])?"
    + r"|\(\s*0010\s*,\s*[0-9a-f]{4}\s*\))[ \t]*[:=]"
)
_UQ_NEXT_KEY_GUARD = r"(?![ \t]*" + _NEXT_KV_START_PAT + r")"
_UQ_CHAR_NO_SPACE = (
    r"(?:[^\s()\r\n,;}\]|<>\"']"
    r"|\([^()\r\n]*\)"
    r"|'(?=[A-Za-z0-9\u00C0-\u1EFF])"
    r"|,"
    + _UQ_NEXT_KEY_GUARD
    + r")"
)
_UQ_VALUE_PAT = (
    r"(?:[^\s()\r\n,;}\]|<>\"'{[]|\([^()\r\n]*\))"
    r"(?:" + _UQ_CHAR_NO_SPACE + r"|[ \t]+" + _UQ_NEXT_KEY_GUARD + _UQ_CHAR_NO_SPACE + r")*"
)
_PHI_KV_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9_\u00C0-\u1EFF-])"
    r"(?P<key>(?:" + _PHI_KEY_CORE_PAT + r")(?P<kquote>\\*[\"'])?)"
    r"(?P<sep>[ \t]*[:=][ \t]*)"
    r"(?:(?P<vq>\\+\")(?P<edq>(?:(?!(?<!\\)(?P=vq))[^\r\n])*)(?<!\\)(?P=vq)"
    r"|(?P<vsq>\\+')(?P<esq>(?:(?!(?<!\\)(?P=vsq))[^\r\n])*)(?<!\\)(?P=vsq)"
    r"|\"(?P<dq>(?:\\.|[^\"\\\r\n])*)\""
    r"|'(?P<sq>(?:\\.|[^'\\\r\n])*)'"
    r"|\[(?P<bq>[^\"'\[\]\r\n]*)\]"
    r"|(?P<uq>" + _UQ_VALUE_PAT + r"))"
)
_XML_ELEMENT_RE = re.compile(
    r"(?s)<\s*(?P<open>(?:[A-Za-z0-9_.-]+:)?(?P<tag>[A-Za-z0-9_.\u00C0-\u1EFF-]+)(?:\s[^<>]*)?)>"
    r"(?P<body>(?:(?!</\s*(?:[A-Za-z0-9_.-]+:)?(?P=tag)\s*>).)*?)"
    r"(?P<close></\s*(?:[A-Za-z0-9_.-]+:)?(?P=tag)\s*>)"
)
_PHI_JSON_KEY_EXACT_RE = re.compile(
    r"(?i)^(?:"
    + _PHI_KEY_CORE_PAT
    + r"|\(?\s*0010\s*[,|]\s*[0-9a-f]{4}\s*\)?"
    + r"|0010[0-9a-f]{4}"
    + r")$"
)
_KEY_CAMEL_SPLIT_RE = re.compile(
    r"(?<=[a-z0-9\u00E0-\u1EFF])(?=[A-Z\u00C0-\u00DE])"
    r"|(?<=[A-Z\u00C0-\u00DE])(?=[A-Z\u00C0-\u00DE][a-z\u00E0-\u1EFF])"
)
_KEY_SEP_SPLIT_RE = re.compile(r"[\s_./:-]+")
_PHI_SINGLE_TOKENS: frozenset[str] = frozenset(
    {
        "patient",
        "patients",
        "benhnhan",
        "bệnhnhân",
        "hovaten",
        "họvàtên",
        "ngaysinh",
        "ngàysinh",
        "namsinh",
        "nămsinh",
        "birthdate",
        "birthname",
        "fullname",
        "firstname",
        "lastname",
        "givenname",
        "familyname",
        "middlename",
        "surname",
        "personname",
        "otherpatientnames",
        "otherpatientids",
        "cccd",
        "cmnd",
        "mrn",
        "ssn",
        "dob",
        "sđt",
        "sdt",
        "hsba",
        "phone",
        "phones",
        "telephone",
        "telephones",
        "mobile",
        "cellphone",
        "email",
        "emails",
        "diachi",
        "địachỉ",
        "dienthoai",
        "điệnthoại",
    }
)
_PHI_TOKEN_BIGRAMS: frozenset[tuple[str, str]] = frozenset(
    {
        ("benh", "nhan"),
        ("bệnh", "nhân"),
        ("ho", "ten"),
        ("họ", "tên"),
        ("ngay", "sinh"),
        ("ngày", "sinh"),
        ("nam", "sinh"),
        ("năm", "sinh"),
        ("birth", "date"),
        ("birth", "name"),
        ("birth", "time"),
        ("full", "name"),
        ("first", "name"),
        ("last", "name"),
        ("given", "name"),
        ("family", "name"),
        ("middle", "name"),
        ("sur", "name"),
        ("maiden", "name"),
        ("person", "name"),
        ("dia", "chi"),
        ("địa", "chỉ"),
        ("dien", "thoai"),
        ("điện", "thoại"),
        ("can", "cuoc"),
        ("căn", "cước"),
        ("ma", "bn"),
        ("mã", "bn"),
        ("ten", "bn"),
        ("tên", "bn"),
    }
)
_NON_PHI_ADDRESS_PREFIXES: frozenset[str] = frozenset(
    {
        "ip",
        "ipv4",
        "ipv6",
        "mac",
        "memory",
        "mem",
        "gpu",
        "pci",
        "bus",
        "url",
        "uri",
        "server",
        "host",
        "bind",
        "listen",
        "socket",
        "proxy",
        "return",
        "func",
        "function",
        "base",
        "offset",
        "virtual",
        "physical",
        "hw",
        "hardware",
    }
)
_PHONE_SEP = r"(?:[ \t]*[-.])?[ \t]*"
_PHONE_RE = re.compile(
    r"(?<![A-Za-z0-9.])(?:"
    r"(?:(?<!\w)\+\d{1,3}|\(\+\d{1,3}\))(?:[ \t.-]*\(0\))?(?:[ \t.-]*\(0?\d{1,4}\)|" + _PHONE_SEP + r"\d){7,13}"
    r"|84(?:[ \t.-]*\(0\))?" + _PHONE_SEP + r"[1-9](?:" + _PHONE_SEP + r"\d){8,9}"
    r"|\(0[1-9]\d{1,2}\)[ \t]*\d(?:" + _PHONE_SEP + r"\d){6,7}"
    r"|0[1-9]\d(?:" + _PHONE_SEP + r"\d){7,8}"
    r")(?![A-Za-z0-9.])"
)
_PREFIXED_PHI_ID_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9\u00C0-\u1EFF])(?:"
    r"(?:cccd|cmnd|mrn|ssn|hsba|patient[ \t_-]*id|pid|mã[ \t_-]*bn|ma[ \t_-]*bn|bn)"
    r"(?:[ \t_:#-]+|#)?\d[\d/-]{1,19}"
    r"|id[_:-]+\d[\d-]{3,19}"
    r")(?![A-Za-z0-9\u00C0-\u1EFF])"
)
_NATIONAL_ID_RE = re.compile(r"(?<![A-Za-z0-9.])\d{9,15}(?![A-Za-z0-9.])")
_PHI_FILENAME_WORDS_PAT = (
    r"patients?|benh[\s_.-]*nhan|bệnh[\s_.-]*nhân"
    r"|ho[\s_.-]*(?:va[\s_.-]*)?ten|họ[\s_.-]*(?:và[\s_.-]*)?tên"
    r"|ngay[\s_.-]*sinh|ngày[\s_.-]*sinh|birth[\s_.-]*date"
    r"|cccd|cmnd|mrn|ssn|dob|hsba|sđt|sdt"
)
_PHI_BASENAME_RE = re.compile(
    r"(?:"
    r"(?:^|[\s_.-])(?i:" + _PHI_FILENAME_WORDS_PAT + r"|bn)(?:[\s_.-]+[A-Za-z0-9\u00C0-\u1EFF]|[0-9])"
    r"|[A-Za-z0-9\u00C0-\u1EFF][\s_.-]+(?i:" + _PHI_FILENAME_WORDS_PAT + r"|bn)(?:$|[\s_.-])"
    r"|(?:^|[\s_.-])(?:patient|Patient|PATIENT|benhnhan|BenhNhan|BENHNHAN"
    r"|bệnhnhân|BệnhNhân|BỆNHNHÂN|bn|Bn|BN)[A-Z0-9\u00C0-\u1EFF][A-Za-z0-9\u00C0-\u1EFF]+"
    r"|[a-z0-9\u00E0-\u1EFF](?:Patient|BenhNhan|BệnhNhân|HoVaTen|HọVàTên|NgaySinh|NgàySinh|BirthDate)"
    r"|[A-Z0-9\u00C0-\u00DE]{2,}(?i:patient|benhnhan|bệnhnhân|hovaten|họvàtên|ngaysinh|ngàysinh|birthdate)"
    r")"
)
_PHI_PATH_CONTAINER_SEGMENTS: frozenset[str] = frozenset(
    {
        "patient",
        "patients",
        "bn",
        "benh_nhan",
        "benh-nhan",
        "benhnhan",
        "bệnh_nhân",
        "bệnh-nhân",
        "bệnh nhân",
        "benh nhan",
    }
)
_KNOWN_STRIP_EXTS: frozenset[str] = _SAFE_TECH_EXTENSIONS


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

    name_stripped = path.name.strip()
    name_lower = name_stripped.lower()
    if re.search(r"\.nii\s*\.gz(?=$|\s|\.)", name_lower):
        return True, "forbidden extension .nii.gz"

    for tok in name_stripped.split(".")[1:]:
        clean_tok = tok.strip().lower()
        if clean_tok:
            clean_sfx = f".{clean_tok}"
            if clean_sfx in FORBIDDEN_EXTENSIONS:
                return True, f"forbidden extension {clean_sfx}"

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


def _replace_dicom_tag(match: re.Match[str]) -> str:
    if match.group("d_hdr") is not None:
        hdr = match.group("d_hdr")
        if match.group("d_dq") is not None:
            return f'{hdr}"<REDACTED_PHI>"'
        if match.group("d_sq") is not None:
            return f"{hdr}'<REDACTED_PHI>'"
        if match.group("d_bq") is not None:
            return f"{hdr}[<REDACTED_PHI>]"
        return f"{hdr}<REDACTED_PHI>"
    if match.group("d_vr") is not None:
        return f"{match.group('d_vr')}<REDACTED_PHI>"
    pipe_hdr = match.group("d_pipe") or ""
    if match.group("p_dq") is not None:
        return f'{pipe_hdr}"<REDACTED_PHI>"'
    if match.group("p_sq") is not None:
        return f"{pipe_hdr}'<REDACTED_PHI>'"
    return f"{pipe_hdr}<REDACTED_PHI>"


def _replace_phi_kv(match: re.Match[str]) -> str:
    prefix = f"{match.group('key')}{match.group('sep')}"
    if match.group("edq") is not None:
        vq = match.group("vq") or '\\"'
        return f"{prefix}{vq}<REDACTED_PHI>{vq}"
    if match.group("esq") is not None:
        vsq = match.group("vsq") or "\\'"
        return f"{prefix}{vsq}<REDACTED_PHI>{vsq}"
    if match.group("dq") is not None:
        return f'{prefix}"<REDACTED_PHI>"'
    if match.group("sq") is not None:
        return f"{prefix}'<REDACTED_PHI>'"
    if match.group("bq") is not None:
        if match.group("kquote"):
            return f'{prefix}["<REDACTED_PHI>"]'
        return f"{prefix}[<REDACTED_PHI>]"
    if match.group("kquote") in ('"', '\\"'):
        q = match.group("kquote")
        return f"{prefix}{q}<REDACTED_PHI>{q}"
    return f"{prefix}<REDACTED_PHI>"


def _replace_xml_phi(match: re.Match[str]) -> str:
    open_part = match.group("open")
    tag_name = match.group("tag")
    close_part = match.group("close")
    if _is_phi_json_key(tag_name) or re.search(r"(?i)\b0010\s*[,|]?\s*[0-9a-f]{4}\b", open_part):
        return f"<{open_part}><REDACTED_PHI>{close_part}"
    body = match.group("body")
    if "<" in body:
        scrubbed_body = _XML_ELEMENT_RE.sub(_replace_xml_phi, body)
        return f"<{open_part}>{scrubbed_body}{close_part}"
    return match.group(0)


def _try_sanitize_embedded_json(text: str, *, _depth: int = 0) -> str:
    """If *text* (or JSONL lines within *text*) contains valid JSON objects/arrays, scrub PHI keys deeply."""
    if _depth >= 3:
        return text
    stripped = text.strip()
    if stripped and (
        (stripped[0] == "{" and stripped[-1] == "}")
        or (stripped[0] == "[" and stripped[-1] == "]")
    ):
        try:
            parsed = json.loads(stripped)
            sanitized = _sanitize_json_value_inner(parsed, _depth=_depth + 1)
            is_multiline = "\n" in stripped
            dumped = json.dumps(
                sanitized,
                indent=2 if is_multiline else None,
                ensure_ascii=False,
                allow_nan=False,
            )
            leading_ws = text[: len(text) - len(text.lstrip())]
            trailing_ws = text[len(text.rstrip()) :]
            return f"{leading_ws}{dumped}{trailing_ws}"
        except (json.JSONDecodeError, ValueError, TypeError):
            pass

    if "{" not in text:
        return text

    out_lines: list[str] = []
    changed = False
    for line in text.splitlines(keepends=True):
        eol = ""
        core = line
        if core.endswith("\r\n"):
            core, eol = core[:-2], "\r\n"
        elif core.endswith(("\n", "\r")):
            core, eol = core[:-1], core[-1]
        brace_idx = core.find("{")
        rbrace_idx = core.rfind("}")
        if brace_idx != -1 and rbrace_idx > brace_idx:
            candidate_json = core[brace_idx : rbrace_idx + 1]
            try:
                parsed_line = json.loads(candidate_json)
                if isinstance(parsed_line, dict):
                    sanitized_line = _sanitize_json_value_inner(parsed_line, _depth=_depth + 1)
                    dumped_line = json.dumps(sanitized_line, ensure_ascii=False, allow_nan=False)
                    out_lines.append(f"{core[:brace_idx]}{dumped_line}{core[rbrace_idx + 1:]}{eol}")
                    changed = True
                    continue
            except (json.JSONDecodeError, ValueError, TypeError):
                pass
        out_lines.append(line)
    return "".join(out_lines) if changed else text


def _sanitize_text_core(text: str) -> str:
    result = unicodedata.normalize("NFC", text)
    if result.startswith("\ufeff"):
        result = result.lstrip("\ufeff")

    # 1. Scrub XML tags, DICOM (0010,xxxx) tags, and clinical Key: Value pairs FIRST
    #    so greedy/unquoted path patterns on the same line never swallow PHI keys.
    result = _XML_ELEMENT_RE.sub(_replace_xml_phi, result)
    result = _DICOM_PATIENT_TAG_RE.sub(_replace_dicom_tag, result)
    result = _PHI_KV_RE.sub(_replace_phi_kv, result)

    # 2. Scrub quoted paths, file:// URIs, exact user home, generic user homes, UNC, and clinical paths.
    result = _QUOTED_HOME_PATH_RE.sub("<USER_HOME>", result)
    result = _QUOTED_PATH_RE.sub("<REDACTED_PATH>", result)
    result = _SQUOTED_HOME_PATH_RE.sub("'<USER_HOME>'", result)
    result = _SQUOTED_PATH_RE.sub("'<REDACTED_PATH>'", result)
    result = _FILE_URI_HOME_RE.sub("<USER_HOME>", result)
    result = _FILE_URI_RE.sub("<REDACTED_PATH>", result)
    try:
        try:
            home_obj = Path.home()
        except (NotImplementedError, OSError):
            home_obj = _HOST_PATH_CLS.home()
        home = str(home_obj)
        if home and home not in ("/", "\\"):
            variants = {
                home,
                home.replace("\\", "/"),
                home.replace("/", "\\"),
                home.replace("\\", "\\\\"),
                home.replace("/", "\\\\"),
            }
            for variant in sorted(variants, key=len, reverse=True):
                if not variant:
                    continue
                home_re = re.compile(
                    re.escape(variant) + r"(?![A-Za-z0-9_.-])(?:[\\/]+" + _PATH_CONT_PAT + r")?"
                )
                result = home_re.sub("<USER_HOME>", result)
    except RuntimeError:
        pass
    result = _HOME_PATH_RE.sub("<USER_HOME>", result)
    result = _UNC_PATH_RE.sub("<REDACTED_PATH>", result)
    result = _WIN_ABS_PATH_RE.sub("<REDACTED_PATH>", result)
    result = _POSIX_PATIENT_PATH_RE.sub("<REDACTED_PATH>", result)

    # 3. Scrub standalone emails, phone numbers, prefixed clinical IDs, and national IDs.
    result = _EMAIL_RE.sub("<REDACTED_EMAIL>", result)
    result = _PHONE_RE.sub("<REDACTED_PHONE>", result)
    result = _PREFIXED_PHI_ID_RE.sub("<REDACTED_ID>", result)
    result = _NATIONAL_ID_RE.sub("<REDACTED_ID>", result)
    return result


def sanitize_text(text: str) -> str:
    """Redact PHI KV/DICOM/XML markers, home/UNC/file-URI/clinical paths, emails, phones, and IDs."""
    norm = unicodedata.normalize("NFC", text)
    if norm.startswith("\ufeff"):
        norm = norm.lstrip("\ufeff")
    pre_json = _try_sanitize_embedded_json(norm)
    return _sanitize_text_core(pre_json)


def _safe_single_extension(name: str) -> str:
    """Return a single safe lowercase technical extension if allowlisted/known, else ''."""
    sfx = PurePosixPath(name.strip()).suffix.strip().lower()
    return sfx if sfx in _SAFE_TECH_EXTENSIONS else ""


def _is_phi_filename(name: str) -> bool:
    norm = unicodedata.normalize("NFC", name.strip())
    stem = norm
    while True:
        sfx = PurePosixPath(stem).suffix.strip().lower()
        if sfx and sfx in _KNOWN_STRIP_EXTS and PurePosixPath(stem).stem:
            stem = PurePosixPath(stem).stem.strip()
        else:
            break
    return bool(
        _PHI_BASENAME_RE.search(stem)
        or _EMAIL_RE.search(norm)
        or _PHONE_RE.search(stem)
        or _PREFIXED_PHI_ID_RE.search(stem)
        or _NATIONAL_ID_RE.search(stem)
    )


def _hash_phi_segment(seg: str, *, preserve_leaf_ext: bool = False) -> str:
    digest = hashlib.sha256(
        unicodedata.normalize("NFC", seg).encode("utf-8", errors="replace")
    ).hexdigest()[:8]
    suffix = _safe_single_extension(seg) if preserve_leaf_ext else ""
    return f"redacted_{digest}{suffix}"


def _sanitize_rel_path_for_bundle(rel_posix: str) -> str:
    """Scrub/hash any PHI filename or directory segment in a relative bundle/git path."""
    raw_parts = [seg for seg in rel_posix.replace("\\", "/").split("/") if seg]
    safe_parts: list[str] = []
    redact_next_under_phi_container = False
    for idx, seg in enumerate(raw_parts):
        is_leaf = idx == len(raw_parts) - 1
        seg_norm_low = unicodedata.normalize("NFC", seg.strip()).lower()
        if redact_next_under_phi_container or _is_phi_filename(seg):
            safe_parts.append(_hash_phi_segment(seg, preserve_leaf_ext=is_leaf))
        else:
            safe_parts.append(_sanitize_text_core(seg))
        redact_next_under_phi_container = seg_norm_low in _PHI_PATH_CONTAINER_SEGMENTS
    return "/".join(safe_parts) if safe_parts else "redacted"


def _safe_skipped_display(raw_path: str) -> str:
    """Format a skipped file for console output using only its sanitized basename (never directory paths)."""
    cleaned = raw_path.replace("\\", "/")
    p = PurePosixPath(cleaned)
    name = p.name or PurePath(raw_path).name or "<REDACTED>"
    if name.startswith("<REDACTED_FILE>"):
        return name
    if _is_phi_filename(name):
        return f"<REDACTED_FILE>{_safe_single_extension(name)}"
    return _sanitize_text_core(name)


def _is_phi_json_key(key: str) -> bool:
    norm = unicodedata.normalize("NFC", key.strip())
    if not norm:
        return False
    if _PHI_JSON_KEY_EXACT_RE.match(norm):
        return True
    camel_split = _KEY_CAMEL_SPLIT_RE.sub(" ", norm)
    tokens = [tok.lower() for tok in _KEY_SEP_SPLIT_RE.split(camel_split) if tok]
    if not tokens:
        return False
    for idx, tok in enumerate(tokens):
        if tok in _PHI_SINGLE_TOKENS:
            return True
        if tok in ("address", "addresses"):
            prev = tokens[idx - 1] if idx > 0 else ""
            if prev not in _NON_PHI_ADDRESS_PREFIXES:
                return True
    for idx in range(len(tokens) - 1):
        if (tokens[idx], tokens[idx + 1]) in _PHI_TOKEN_BIGRAMS:
            return True
    return False


def _redact_phi_json_subtree(value: Any) -> Any:
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {_sanitize_text_core(str(k)): _redact_phi_json_subtree(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_redact_phi_json_subtree(item) for item in value]
    return "<REDACTED_PHI>"


def _sanitize_json_value_inner(value: Any, *, _depth: int = 0) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, str):
        norm = unicodedata.normalize("NFC", value)
        if norm.startswith("\ufeff"):
            norm = norm.lstrip("\ufeff")
        if "{" in norm and _depth < 3:
            norm = _try_sanitize_embedded_json(norm, _depth=_depth)
        return _sanitize_text_core(norm)
    if isinstance(value, list):
        return [_sanitize_json_value_inner(item, _depth=_depth) for item in value]
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for k, v in value.items():
            k_str = str(k)
            safe_k = _sanitize_text_core(k_str)
            if _is_phi_json_key(k_str):
                out[safe_k] = _redact_phi_json_subtree(v)
            else:
                out[safe_k] = _sanitize_json_value_inner(v, _depth=_depth)
        return out
    return value


def sanitize_json_value(value: Any) -> Any:
    """Recursively sanitize strings, PHI keys, and non-finite floats inside parsed JSON structures."""
    return _sanitize_json_value_inner(value)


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
    if branch_proc and branch_proc.returncode == 0:
        raw_branch = branch_proc.stdout.strip()
        branch = _sanitize_rel_path_for_bundle(raw_branch) if raw_branch else "unknown"
    else:
        branch = "unknown"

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
        tmp_dir = _HOST_PATH_CLS(tempfile.gettempdir())
        candidates.append(tmp_dir / "DIBIX_Studio_logs" / "workstation_report.json")
        candidates.append(tmp_dir / "workstation_report.json")
    return candidates


def _is_mostly_text_chars(text: str) -> bool:
    if not text:
        return True
    if "\x00" in text:
        return False
    ctrl = sum(
        1
        for ch in text
        if not ch.isprintable() and ch not in ("\n", "\r", "\t", "\f", "\v", "\ufeff")
    )
    return ctrl * 20 <= len(text)


def _decode_text_bytes(raw_bytes: bytes) -> str | None:
    """Decode UTF-8 / UTF-8-BOM / UTF-16LE / UTF-16BE / UTF-32 text; return None on binary/NUL data."""
    if not raw_bytes:
        return ""
    text: str | None = None
    if raw_bytes.startswith(b"\xff\xfe\x00\x00"):
        text = raw_bytes[4:].decode("utf-32-le", errors="replace")
    elif raw_bytes.startswith(b"\x00\x00\xfe\xff"):
        text = raw_bytes[4:].decode("utf-32-be", errors="replace")
    elif raw_bytes.startswith(b"\xff\xfe"):
        text = raw_bytes[2:].decode("utf-16-le", errors="replace")
    elif raw_bytes.startswith(b"\xfe\xff"):
        text = raw_bytes[2:].decode("utf-16-be", errors="replace")
    elif raw_bytes.startswith(b"\xef\xbb\xbf"):
        text = raw_bytes[3:].decode("utf-8", errors="replace")
    elif b"\x00" in raw_bytes:
        n = len(raw_bytes)
        if n >= 4 and n % 4 == 0:
            z0 = sum(1 for b in raw_bytes[0::4] if b == 0)
            z1 = sum(1 for b in raw_bytes[1::4] if b == 0)
            z2 = sum(1 for b in raw_bytes[2::4] if b == 0)
            z3 = sum(1 for b in raw_bytes[3::4] if b == 0)
            words = n // 4
            if z2 == words and z3 == words and z0 < words:
                try:
                    cand = raw_bytes.decode("utf-32-le")
                    if _is_mostly_text_chars(cand):
                        text = cand
                except UnicodeDecodeError:
                    pass
            elif z0 == words and z1 == words and z3 < words:
                try:
                    cand = raw_bytes.decode("utf-32-be")
                    if _is_mostly_text_chars(cand):
                        text = cand
                except UnicodeDecodeError:
                    pass
        if text is None and n >= 2 and n % 2 == 0:
            even_zeros = sum(1 for b in raw_bytes[0::2] if b == 0)
            odd_zeros = sum(1 for b in raw_bytes[1::2] if b == 0)
            pairs = n // 2
            has_nul_code_unit = any(
                raw_bytes[i] == 0 and raw_bytes[i + 1] == 0 for i in range(0, n, 2)
            )
            if not has_nul_code_unit:
                if odd_zeros >= max(1, pairs // 4) and odd_zeros > even_zeros * 2:
                    try:
                        cand = raw_bytes.decode("utf-16-le")
                        if _is_mostly_text_chars(cand):
                            text = cand
                    except UnicodeDecodeError:
                        pass
                elif even_zeros >= max(1, pairs // 4) and even_zeros > odd_zeros * 2:
                    try:
                        cand = raw_bytes.decode("utf-16-be")
                        if _is_mostly_text_chars(cand):
                            text = cand
                    except UnicodeDecodeError:
                        pass
        if text is None:
            return None
    else:
        text = raw_bytes.decode("utf-8", errors="replace")

    if text.startswith("\ufeff"):
        text = text.lstrip("\ufeff")
    if "\x00" in text:
        return None
    return text


def _read_decoded_text(path: Path) -> str | None:
    try:
        raw_bytes = path.read_bytes()
    except OSError:
        return None
    return _decode_text_bytes(raw_bytes)


def _format_json_or_text_bytes(raw: str) -> bytes:
    clean = raw.lstrip("\ufeff") if raw.startswith("\ufeff") else raw
    try:
        parsed = json.loads(clean)
        sanitized = sanitize_json_value(parsed)
        formatted = json.dumps(sanitized, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    except (json.JSONDecodeError, ValueError, TypeError):
        formatted = sanitize_text(clean)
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
        raw = _read_decoded_text(candidate)
        if raw is None:
            skipped.append((_safe_skipped_display(str(candidate)), "binary_or_nul_rejected"))
            continue
        if already_handled is not None:
            try:
                already_handled.add(candidate.resolve())
            except OSError:
                pass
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
    text = _read_decoded_text(path)
    if text is None:
        skipped.append((_safe_skipped_display(str(path)), "binary_or_nul_rejected"))
        return None
    if already_handled is not None:
        try:
            already_handled.add(path.resolve())
        except OSError:
            pass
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

        text = _read_decoded_text(file_path)
        if text is None:
            skipped.append((_safe_skipped_display(str(file_path)), "binary_or_nul_rejected"))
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
        if (
            _has_dotdot(out_dir)
            or _has_symlink_in_chain(out_dir)
            or _is_reparse_or_symlink(zip_path)
        ):
            raise ValueError("Unsafe output directory: symlink or path traversal rejected")
        out_dir.mkdir(parents=True, exist_ok=True)
        if _has_symlink_in_chain(out_dir) or _is_reparse_or_symlink(zip_path):
            raise ValueError("Unsafe output directory: symlink or path traversal rejected")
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
    raw_repo_root = args.repo_root
    if not args.dry_run and args.out is None and (
        _has_dotdot(raw_repo_root) or _has_symlink_in_chain(raw_repo_root)
    ):
        print("Error: unsafe output directory rejected.", file=sys.stderr)
        return 1
    repo_root = raw_repo_root.resolve()
    out_dir = args.out if args.out is not None else (repo_root / "logs")

    try:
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
    except ValueError:
        print("Error: unsafe output directory rejected.", file=sys.stderr)
        return 1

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
