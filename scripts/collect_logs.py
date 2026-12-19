"""Collect non-PHI diagnostic logs into a portable zip archive.

Enforces a strict text-extension allowlist (``TEXT_EXTENSIONS``), excludes
anything under ``cases/`` or ``seg_tmp/``, excludes raw 3D Slicer session logs
(``Slicer_*.log``, ``SlicerQT*.log``) and forbidden clinical/imaging/mesh/array
extensions (including ``*.npz``, ``*.nii*``, ``*.dcm``, ``*.stl``), scrubs any
collected launcher/crash log lines of host paths and PHI, and rejects any file
with DICOM ``DICM`` magic bytes at offset 128-131.
"""

from __future__ import annotations

import argparse
import ast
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
from bisect import bisect_left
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
        ".npz",
        ".npy",
        ".mrml",
        ".mrb",
        ".png",
        ".jpg",
        ".jpeg",
        ".bmp",
        ".tif",
        ".tiff",
    }
)

FORBIDDEN_DIR_NAMES: frozenset[str] = frozenset({"cases", "seg_tmp"})

_RAW_SLICER_LOG_EXTS: frozenset[str] = frozenset(
    {
        ".log",
        ".txt",
        ".json",
        ".md",
        ".yaml",
        ".yml",
        ".toml",
        ".ini",
        ".cfg",
        ".csv",
        ".out",
        ".err",
        ".bak",
        ".old",
        ".tmp",
    }
)
_RAW_SLICER_LOG_PREFIX_RE: re.Pattern[str] = re.compile(
    r"(?i)^slicer(?:[_\s.-]|(?=\d)|qt|app)"
)
_RAW_SLICER_LOG_TOKEN_RE: re.Pattern[str] = re.compile(
    r"(?i)(?:^|[\s_.-])slicer(?:$|[\s_.-]|\d|qt|app)"
)
_RAW_SLICER_LOG_EMBED_RE: re.Pattern[str] = re.compile(
    r"(?i)(?:^|[\s_.-])slicer(?:"
    r"qt|app"
    r"|[_\s.-]+(?:\d|session|stdout|stderr|console|debug|log)"
    r")"
)
_MATCH_EXTRA_NORM_TABLE: dict[int, int] = {
    0x0130: ord("I"),  # Latin capital I with dot above
    0x034F: None,  # Combining grapheme joiner (not Cf)
    0x051A: ord("Q"),  # Cyrillic Qa
    0x051B: ord("q"),  # Cyrillic qa
    0x115F: None,  # Hangul choseong filler
    0x1160: None,  # Hangul jungseong filler
    0x17B4: None,  # Khmer vowel inherent aq
    0x17B5: None,  # Khmer vowel inherent aa
    0x180E: None,  # Mongolian vowel separator
    0x2113: ord("l"),  # Script small l (also folded by NFKC)
    0x3164: None,  # Hangul filler
    0xFFA0: None,  # Halfwidth Hangul filler
}  # type: ignore[dict-item]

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
MAX_LOG_FILE_BYTES = 2 * 1024 * 1024  # 2 MiB bounded read per diagnostic log file

_ZERO_WIDTH_STRIP_TABLE: dict[int, None] = {
    cp: None
    for cp in (
        0x00AD,
        0x200B,
        0x200C,
        0x200D,
        0x200E,
        0x200F,
        0x202A,
        0x202B,
        0x202C,
        0x202D,
        0x202E,
        0x2060,
        0x2061,
        0x2062,
        0x2063,
        0x2064,
        0x2066,
        0x2067,
        0x2068,
        0x2069,
        0xFEFF,
    )
}

# Strictly 1-to-1 character translation mirror (Cyrillic/Greek/IPA homoglyphs aligned with
# ivn/phi_f06_guard.py, fullwidth ASCII, Unicode horizontal spaces, curly quotes, and dashes).
_SCRUB_NORM_TABLE: dict[int, int] = {
    **{
        # Cyrillic uppercase
        0x0410: ord("A"), 0x0412: ord("B"), 0x0421: ord("C"), 0x0415: ord("E"),
        0x041D: ord("H"), 0x0406: ord("I"), 0x0419: ord("I"), 0x041A: ord("K"),
        0x041C: ord("M"), 0x041E: ord("O"), 0x0420: ord("P"), 0x0405: ord("S"),
        0x0422: ord("T"), 0x0423: ord("Y"), 0x0425: ord("X"), 0x0408: ord("J"),
        0x0500: ord("D"), 0x04C0: ord("I"),
        # Cyrillic lowercase
        0x0430: ord("a"), 0x0432: ord("b"), 0x0441: ord("c"), 0x0435: ord("e"),
        0x043D: ord("h"), 0x04BB: ord("h"), 0x0456: ord("i"), 0x0439: ord("i"),
        0x043A: ord("k"), 0x043C: ord("m"), 0x043E: ord("o"), 0x0440: ord("p"),
        0x0455: ord("s"), 0x0442: ord("t"), 0x0443: ord("y"), 0x0445: ord("x"),
        0x0458: ord("j"), 0x0501: ord("d"), 0x04CF: ord("l"), 0x0454: ord("e"),
        # Greek uppercase
        0x0391: ord("A"), 0x0392: ord("B"), 0x0395: ord("E"), 0x0396: ord("Z"),
        0x0397: ord("H"), 0x0399: ord("I"), 0x039A: ord("K"), 0x039C: ord("M"),
        0x039D: ord("N"), 0x039F: ord("O"), 0x03A1: ord("P"), 0x03A4: ord("T"),
        0x03A5: ord("Y"), 0x03A7: ord("X"),
        # Greek lowercase
        0x03B1: ord("a"), 0x03B2: ord("b"), 0x03B5: ord("e"), 0x03B7: ord("n"),
        0x03B9: ord("i"), 0x03BA: ord("k"), 0x03BD: ord("v"), 0x03BF: ord("o"),
        0x03C1: ord("p"), 0x03C4: ord("t"), 0x03C5: ord("u"), 0x03C7: ord("x"),
        # IPA / Latin-extended lookalikes
        0x0261: ord("g"), 0x0260: ord("g"), 0x0131: ord("i"), 0x026A: ord("I"),
        0x0280: ord("R"), 0x0299: ord("B"), 0x029C: ord("H"), 0x0251: ord("a"),
        0x025B: ord("e"), 0x027E: ord("r"), 0x028B: ord("v"), 0x028C: ord("v"),
    },
    # Fullwidth ASCII U+FF01..U+FF5E -> ASCII 0x21..0x7E
    **{0xFF01 + offset: 0x21 + offset for offset in range(0x5E)},
    # Unicode horizontal spaces -> ASCII space
    **{
        cp: ord(" ")
        for cp in (
            0x00A0, 0x1680, 0x2000, 0x2001, 0x2002, 0x2003, 0x2004,
            0x2005, 0x2006, 0x2007, 0x2008, 0x2009, 0x200A, 0x202F, 0x205F, 0x3000,
        )
    },
    # Curly single/double quotes -> ASCII quotes
    **{cp: ord("'") for cp in (0x2018, 0x2019, 0x201A, 0x201B, 0x02BC, 0x2032)},
    **{cp: ord('"') for cp in (0x201C, 0x201D, 0x201E, 0x201F, 0x2033)},
    # Unicode hyphens/en-dash/minus -> ASCII '-' (em-dash U+2014 kept distinct for path boundaries)
    **{
        cp: ord("-")
        for cp in (0x2010, 0x2011, 0x2012, 0x2013, 0x2015, 0x2212, 0xFE58, 0xFE63, 0xFF0D)
    },
}
_PHONE_NORM_TABLE: dict[int, int] = {**_SCRUB_NORM_TABLE, 0x2014: ord("-")}
_WINDOWS_ILLEGAL_ZIP_CHAR_RE = re.compile(r'[<>:"|?*\x00-\x1f]')
_HOME_RE_CACHE: dict[str, tuple[re.Pattern[str], ...]] = {}

_UTF8_REEXEC_ENV = "_IVN_UTF8_REEXEC"
_FILE_ATTRIBUTE_REPARSE_POINT = 0x0400
_IS_JUNCTION = getattr(os.path, "isjunction", None)
_ALLOWED_OS_ROOT_SYMLINKS: dict[str, dict[str, str]] = {
    "darwin": {"/var": "private/var", "/tmp": "private/tmp", "/etc": "private/etc"},
    "linux": {"/bin": "usr/bin", "/sbin": "usr/sbin", "/lib": "usr/lib", "/lib64": "usr/lib64"},
}

_POSIX_HOME_ROOTS = ("Users", "home")
_APFS_DATA_SEGMENTS = ("System", "Volumes", "Data")
_APFS_DATA_PREFIX_PAT = r"(?:/" + "/".join(_APFS_DATA_SEGMENTS) + r")?"
_APFS_URI_PREFIX_PAT = r"(?:" + "/+".join(_APFS_DATA_SEGMENTS) + r"/+)?"
_ENV_HOME_ROOT_PAT = (
    r"%(?:USERPROFILE|HOMEPATH|LOCALAPPDATA|APPDATA|TEMP|TMP|TMPDIR)%"
    r"|\$(?:HOME|TMPDIR|TEMP|TMP|\{(?:HOME|TMPDIR|TEMP|TMP)\})"
)
_ENV_ANY_ROOT_PAT = (
    r"%[A-Za-z_][A-Za-z0-9_]{1,63}%"
    r"|\$(?:[A-Za-z_][A-Za-z0-9_]{1,63}|\{[A-Za-z_][A-Za-z0-9_]{1,63}\})"
)
_WIN_DEVICE_PREFIX_PAT = r"(?:(?:\\\\+|//)[?.][\\/]+)"
_POSIX_SCRUB_ROOTS = (
    "System",
    "Applications",
    "Library",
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
_BRACKET_IN_PATH = r"\[[^\[\]\r\n\"<>|;}:\\/]{1,48}\]"
_BRACE_IN_PATH = r"\{[^{}\r\n\"<>|;\]:\\/]{1,48}\}"
_GROUPED_IN_PATH = r"(?:" + _PAREN_IN_PATH + r"|" + _BRACKET_IN_PATH + r"|" + _BRACE_IN_PATH + r")"
_PATH_SEG_ATOM = (
    r"(?:[^\r\n\"'<>|;\[\]{}():\\/]|\\ |" + _GROUPED_IN_PATH + r"|" + _APOSTROPHE_IN_PATH + r")"
)
_PATH_SEG_NONSPACE_ATOM = (
    r"(?:[^\s\r\n\"'<>|;\[\]{}():\\/]|\\ |" + _GROUPED_IN_PATH + r"|" + _APOSTROPHE_IN_PATH + r")"
)
_KNOWN_LEAF_EXT_PAT = (
    r"(?i:[.](?:dcm|dicom|nii|gz|bz2|xz|zst|nrrd|nhdr|mha|mhd|stl|ply|obj"
    r"|png|jpg|jpeg|bmp|tif|tiff|webp|svg|pdf"
    r"|txt|log|json|jsonl|ndjson|md|rst|yaml|yml|toml|ini|cfg|conf|csv|tsv|xml|html|htm"
    r"|py|pyc|pyo|pyd|ps1|psm1|bat|cmd|sh|zsh|bash|exe|msi|dll|so|dylib|app"
    r"|npz|npy|pt|pth|onnx|h5|hdf5|pkl|pickle|parquet|sqlite|sqlite3|db"
    r"|zip|7z|tar|rar|whl|egg|bak|tmp|old|lock|pid|out|err))"
)
_DIR_CONT_AFTER_EXT = (
    r"(?!(?:to|in|at|on|for|from|and|or|with|of|as|by|into|via|vs)[ \t])"
    r"[A-Za-z0-9_\u00C0-\u1EFF(\[{][A-Za-z0-9_\u00C0-\u1EFF._()\[\]{}-]{0,24}"
    r"(?:[ \t]+[A-Za-z0-9_\u00C0-\u1EFF(\[{][A-Za-z0-9_\u00C0-\u1EFF._()\[\]{}-]{0,24})?[\\/]"
)
_INTERM_SEG_ATOM = (
    r"(?:(?!"
    + _KNOWN_LEAF_EXT_PAT
    + r"(?:$|[\r\n,;:]|[ \t]+(?!"
    + _DIR_CONT_AFTER_EXT
    + r")))"
    + _PATH_SEG_ATOM
    + r")"
)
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
    r"(?:[^\s\r\n\"'<>|;\[\]{}():\\/,?#-]|\\ |"
    + _GROUPED_IN_PATH
    + r"|"
    + _APOSTROPHE_IN_PATH
    + r"|#(?=[A-Za-z0-9_\u00C0-\u1EFF])"
    + r"|-(?![ \t]*(?:$|[\r\n\"'<>|;\]}):\\/]|[A-Za-z_][A-Za-z0-9_.-]*[ \t]*[:=]))"
    + r"|,(?![ \t]*(?:$|[\r\n\"'<>|;\]}):\\/]|line[ \t]+\d+|[A-Za-z_][A-Za-z0-9_.-]*[ \t]*[:=])))"
)
_LEAF_PLAIN_PAT = (
    _LEAF_PLAIN_NO_SPACE
    + r"(?:"
    + _LEAF_PLAIN_NO_SPACE
    + r"|[ \t]+(?:-[ \t]+(?![A-Za-z_][A-Za-z0-9_.-]*[ \t]*[:=]|[\r\n\"'<>|;\]}):\\/]))?"
    + _LEAF_PLAIN_NO_SPACE
    + r")*"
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
_QUOTED_BODY_PAT = r"(?:[^\"\\\r\n]|\\[^\"\r\n])*"
_QUOTED_HOME_PATH_RE = re.compile(
    r"(?i)(?<=\")(?:"
    r"file://(?:localhost)?(?:/+"
    + _APFS_URI_PREFIX_PAT
    + r"(?:"
    + "|".join(_POSIX_HOME_ROOTS)
    + r")(?=[\\/\"])|/*[A-Za-z][:|](?:\\+|/+)Users(?![A-Za-z0-9_]))"
    r"|(?:"
    + _WIN_DEVICE_PREFIX_PAT
    + r")?[A-Za-z]:(?:\\+|/+)Users(?![A-Za-z0-9_])"
    r"|"
    + _APFS_DATA_PREFIX_PAT
    + r"/(?:"
    + "|".join(_POSIX_HOME_ROOTS)
    + r")(?=[\\/])"
    r"|[~][\\/]"
    r"|(?:"
    + _ENV_HOME_ROOT_PAT
    + r")[\\/]"
    r")"
    + _QUOTED_BODY_PAT
)
_QUOTED_PATH_RE = re.compile(
    r"(?i)(?<=\")(?:"
    r"file://(?:[\\/]+|[^\\/\s\r\n\"'<>|;\]}:]+[\\/]+)"
    r"|"
    + _WIN_DEVICE_PREFIX_PAT
    + r"(?:UNC(?:\\+|/+)|Volume\{[0-9A-Fa-f-]+\}(?:\\+|/+)|[A-Za-z]:(?:\\+|/+))"
    r"|[A-Za-z]:(?:\\+|/+)"
    r"|\\\\+(?![?.][\\/])[^\\/\s\r\n\"'<>|;\]}:?]+(?:\\+|/+)"
    r"|//(?![?.]/)[^/\s\r\n\"'<>|;\]}:?]+/"
    r"|(?:"
    + _ENV_ANY_ROOT_PAT
    + r")[\\/]"
    r"|/(?:"
    + "|".join(_POSIX_SCRUB_ROOTS)
    + r")(?=[\\/])"
    r"|/[A-Za-z_.][A-Za-z0-9_.-]{0,63}/(?=[A-Za-z0-9_.\u00C0-\u1EFF~-])"
    r"|(?:cases|patients?|benh[_-]?nhan|bệnh[_-]?nhân|seg_tmp|ivn_seg_[A-Za-z0-9_.-]{0,64})[\\/]"
    r")"
    + _QUOTED_BODY_PAT
)
_SQUOTED_APOS_AFTER = (
    r"(?=[A-Za-z0-9_\u00C0-\u1EFF\\/]"
    r"|[ \t]+[A-Za-z0-9\u00C0-\u1EFF](?:[^'\\/\r\n]*[\\/][^'\r\n]*'"
    r"|[^'\r\n\\/:]*'(?=$|[\s\r\n,.;:)\]}])))"
)
_SQUOTED_BODY_PAT = (
    r"(?:[^'\\\r\n]"
    r"|\\\\"
    r"|\\[^'\\\r\n]"
    r"|(?<=[A-Za-z0-9\u00C0-\u1EFF])\\?'"
    + _SQUOTED_APOS_AFTER
    + r")*\\?'"
)
_SQUOTED_HOME_PATH_RE = re.compile(
    r"(?i)'(?:"
    r"file://(?:localhost)?(?:/+"
    + _APFS_URI_PREFIX_PAT
    + r"(?:"
    + "|".join(_POSIX_HOME_ROOTS)
    + r")(?=[\\/'])|/*[A-Za-z][:|](?:\\+|/+)Users(?![A-Za-z0-9_]))"
    r"|(?:"
    + _WIN_DEVICE_PREFIX_PAT
    + r")?[A-Za-z]:(?:\\+|/+)Users(?![A-Za-z0-9_])"
    r"|"
    + _APFS_DATA_PREFIX_PAT
    + r"/(?:"
    + "|".join(_POSIX_HOME_ROOTS)
    + r")(?=[\\/])"
    r"|[~][\\/]"
    r"|(?:"
    + _ENV_HOME_ROOT_PAT
    + r")[\\/]"
    r")"
    + _SQUOTED_BODY_PAT
)
_SQUOTED_PATH_RE = re.compile(
    r"(?i)'(?:"
    r"file://(?:[\\/]+|[^\\/\s\r\n\"'<>|;\]}:]+[\\/]+)"
    r"|"
    + _WIN_DEVICE_PREFIX_PAT
    + r"(?:UNC(?:\\+|/+)|Volume\{[0-9A-Fa-f-]+\}(?:\\+|/+)|[A-Za-z]:(?:\\+|/+))"
    r"|[A-Za-z]:(?:\\+|/+)"
    r"|\\\\+(?![?.][\\/])[^\\/\s\r\n\"'<>|;\]}:?]+(?:\\+|/+)"
    r"|//(?![?.]/)[^/\s\r\n\"'<>|;\]}:?]+/"
    r"|(?:"
    + _ENV_ANY_ROOT_PAT
    + r")[\\/]"
    r"|/(?:"
    + "|".join(_POSIX_SCRUB_ROOTS)
    + r")(?=[\\/])"
    r"|/[A-Za-z_.][A-Za-z0-9_.-]{0,63}/(?=[A-Za-z0-9_.\u00C0-\u1EFF~-])"
    r"|(?:cases|patients?|benh[_-]?nhan|bệnh[_-]?nhân|seg_tmp|ivn_seg_[A-Za-z0-9_.-]{0,64})[\\/]"
    r")"
    + _SQUOTED_BODY_PAT
)
_FILE_URI_HOME_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9])file://(?:localhost)?(?:"
    r"/+"
    + _APFS_URI_PREFIX_PAT
    + r"(?:"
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
    r"(?:(?:"
    + _WIN_DEVICE_PREFIX_PAT
    + r"|(?<![A-Za-z0-9_]))[A-Za-z]:[\\/]+"
    + "Users"
    + r"(?![A-Za-z0-9_])(?:[\\/]+"
    + _PATH_CONT_PAT
    + r")?|(?<![A-Za-z0-9_.\u00C0-\u1EFF:/])"
    + _APFS_DATA_PREFIX_PAT
    + r"/(?:"
    + "|".join(_POSIX_HOME_ROOTS)
    + r")/[\\/]*(?:"
    + _PATH_CONT_REQ_PAT
    + r")|(?<![A-Za-z0-9_.\u00C0-\u1EFF:/~])[~][\\/]+"
    + _PATH_CONT_REQ_PAT
    + r"|(?<![A-Za-z0-9_])(?:"
    + _ENV_HOME_ROOT_PAT
    + r")[\\/]+"
    + _PATH_CONT_REQ_PAT
    + r")",
    re.IGNORECASE,
)
_UNC_PATH_RE = re.compile(
    r"(?:"
    + _WIN_DEVICE_PREFIX_PAT
    + r"UNC[\\/]+[^\\/\s\r\n\"'<>|;\]}:?]+[\\/]+"
    + _PATH_CONT_REQ_PAT
    + r"|\\\\+(?![?.][\\/])[^\\/\s\r\n\"'<>|;\]}:?]+[\\/]+"
    + _PATH_CONT_REQ_PAT
    + r"|(?<![A-Za-z0-9_:])//(?![?.]/)[^/\s\r\n\"'<>|;\]}:?]+/[\\/]*"
    + _PATH_CONT_REQ_PAT
    + r")",
    re.IGNORECASE,
)
_WIN_ABS_PATH_RE = re.compile(
    r"(?:"
    + _WIN_DEVICE_PREFIX_PAT
    + r"(?:Volume\{[0-9A-Fa-f-]+\}[\\/]+|[A-Za-z]:[\\/]+)"
    + r"|(?<![A-Za-z0-9_])[A-Za-z]:[\\/]+"
    + r")"
    + _PATH_CONT_REQ_PAT,
)
_ENV_ANY_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:" + _ENV_ANY_ROOT_PAT + r")[\\/]+" + _PATH_CONT_REQ_PAT,
)
_POSIX_PATIENT_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_.\u00C0-\u1EFF:/<\\-])/(?:"
    + "|".join(_POSIX_SCRUB_ROOTS)
    + r")/[\\/]*"
    + _PATH_CONT_REQ_PAT,
    re.IGNORECASE,
)
_POSIX_ABS_MULTI_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_.\u00C0-\u1EFF:/<\\-])/[A-Za-z_][A-Za-z0-9_.-]{0,63}/[\\/]*"
    + _PATH_CONT_REQ_PAT,
)
_REL_FORBIDDEN_CONTAINER_PATH_RE = re.compile(
    r"(?i)(?:"
    r"(?<![A-Za-z0-9_.\u00C0-\u1EFF:/\\-])"
    r"(?:[A-Za-z0-9_.\u00C0-\u1EFF-]{1,64}[\\/]+){0,8}"
    r"|(?<=[\\/])"
    r")"
    r"(?:cases|patients?|benh[_-]?nhan|bệnh[_-]?nhân|seg_tmp|ivn_seg_[A-Za-z0-9_.-]{0,64})"
    r"[\\/]+"
    + _PATH_CONT_REQ_PAT,
)
_CLINICAL_EXT_PAT = (
    r"(?i:[.](?:nii[.]gz|dcm|dicom|nii|nrrd|nhdr|mha|mhd|stl|ply|obj|mrml|mrb|npz|npy))"
)
_QUOTED_CLINICAL_FILE_RE = re.compile(
    r"(?:\"(?:[^\"\\\r\n]|\\[^\"\r\n]){1,240}"
    + _CLINICAL_EXT_PAT
    + r"\"|'(?:[^'\\\r\n]|\\[^'\r\n]){1,240}"
    + _CLINICAL_EXT_PAT
    + r"')"
)
_BARE_CLINICAL_FILE_RE = re.compile(
    r"(?<![A-Za-z0-9_<\u00C0-\u1EFF])"
    r"(?:[A-Za-z0-9_\u00C0-\u1EFF][A-Za-z0-9_.\u00C0-\u1EFF-]{0,120}[\\/]+)*"
    r"[A-Za-z0-9_\u00C0-\u1EFF][A-Za-z0-9_.\u00C0-\u1EFF-]{0,120}"
    + _CLINICAL_EXT_PAT
    + r"(?=$|[\s\r\n\"'<>|;\]}),:?#])"
)
_CLINICAL_EXT_FAST_NEEDLES: tuple[str, ...] = (
    ".dcm",
    ".dicom",
    ".nii",
    ".nrrd",
    ".nhdr",
    ".mha",
    ".mhd",
    ".stl",
    ".ply",
    ".obj",
    ".mrml",
    ".mrb",
    ".npz",
    ".npy",
)
_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+(?![A-Za-z0-9.-])"
)
_SQ_VAL_BODY = r"(?:[^'\\\r\n]|\\[^\r\n]|(?<=[A-Za-z0-9\u00C0-\u1EFF])'(?=[A-Za-z0-9\u00C0-\u1EFF]))*"
_DICOM_PATIENT_TAG_RE = re.compile(
    r"(?i)(?:"
    r"(?P<d_hdr>\([ \t]*0010[ \t]*,[ \t]*[0-9a-f]{4}[ \t]*\)[^:=\[\r\n]*(?:[:=][ \t]*|\[[ \t]*))"
    r"(?:\"(?P<d_dq>(?:\\.|[^\"\\\r\n])*)\"|'(?P<d_sq>" + _SQ_VAL_BODY + r")'"
    r"|\[(?P<d_bq>[^\]\r\n]*)\]|(?P<d_uq>[^\r\n\]]+))"
    r"|(?P<d_vr>(?:\([ \t]*0010[ \t]*,[ \t]*[0-9a-f]{4}[ \t]*\)"
    r"|(?<![0-9A-Za-z])0010(?:[ \t]*[,|][ \t]*)?[0-9a-f]{4}(?![0-9A-Za-z]))"
    r"[ \t]+(?:PN|LO|DA|SH|CS|AS|LT|ST|UT|TM|DS|IS)[ \t]+)(?!\[|[:=])"
    r"(?P<d_vruq>(?:[^\r\n#]|#(?!\s*\d+\s*,))+)"
    r"|(?P<d_pipe>(?<![0-9A-Za-z])0010(?:[ \t]*[,|][ \t]*)?[0-9a-f]{4}(?![0-9A-Za-z])"
    r"(?:[ \t]+(?:PN|LO|DA|SH|CS|AS|LT|ST|UT|TM|DS|IS))?[\"']?[ \t]*[:=][ \t]*)"
    r"(?:\"(?P<p_dq>(?:\\.|[^\"\\\r\n])*)\"|'(?P<p_sq>" + _SQ_VAL_BODY + r")'"
    r"|\[(?P<p_bq>[^\[\]\r\n]*)\]"
    r"|(?P<p_uq>(?:[^\r\n,;}\]]|,(?![ \t]*(?:$|[\r\n\"'}\]|]|[A-Za-z0-9_.-]+[ \t]*[:=])))+))"
    r")"
)
_PHI_KEY_CORE_PAT = (
    r"(?:other[\s_.-]*)?patient(?:'s|s)?(?:[\s_.-]*(?:names?|ids?|uids?|codes?"
    r"|birth[\s_.-]*(?:date|name|time)|mother[\s_.-]*birth[\s_.-]*name|dob"
    r"|phones?|telephone(?:[\s_.-]*numbers?)?|tel|mobile|emails?|address(?:es)?"
    r"|mrn|ssn|sex|gender|age|size|weight|comments?|info|notes?|institution[\s_.-]*residence"
    r"|folders?|dirs?|director(?:y|ies)|paths?|files?|cases?|records?|charts?|studies|study|series))?"
    r"(?:[\s_.-]+(?:PN|LO|DA|SH|CS|AS|LT|ST|UT))?"
    r"|(?:referring|performing|requesting)[\s_.-]*physician"
    r"(?:[\s_.-]*(?:names?|address(?:es)?|telephone(?:[\s_.-]*numbers?)?))?"
    r"|physicians?[\s_.-]*of[\s_.-]*record"
    r"|name[\s_.-]*of[\s_.-]*physicians?[\s_.-]*reading[\s_.-]*study"
    r"|operators?[\s_.-]*name|reviewer[\s_.-]*name"
    r"|user(?:[\s_.-]*name)?|(?:computer|host)[\s_.-]*name|user[\s_.-]*domain|log[\s_.-]*name"
    r"|institution(?:al)?[\s_.-]*(?:department[\s_.-]*)?(?:name|address)"
    r"|issuer[\s_.-]*of[\s_.-]*patient[\s_.-]*id|medical[\s_.-]*record[\s_.-]*locator"
    r"|current[\s_.-]*patient[\s_.-]*location|accession[\s_.-]*number"
    r"|person[\s_.-]*names?"
    r"|(?:mã[\s_.-]*|ma[\s_.-]*|tên[\s_.-]*|ten[\s_.-]*)?(?:bệnh[\s_.-]*nhân|benh[\s_.-]*nhan)"
    r"|(?:(?:mã|ma|tên|ten)[\s_.-]*)?bn"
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
    + r"|\([ \t]*0010[ \t]*,[ \t]*[0-9a-f]{4}[ \t]*\)"
    + r"|0010(?:[ \t]*[,|][ \t]*)?[0-9a-f]{4})[ \t]*[:=]"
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
_SIMPLE_TYPE_PAT = (
    r"(?:[A-Za-z_][A-Za-z0-9_]*\.)?"
    r"(?:str|int|float|bool|bytes|object|Any|None|NoneType|Optional|Union|Final|ClassVar"
    r"|Literal|Annotated|List|list|Tuple|tuple|Set|set|FrozenSet|frozenset|Dict|dict"
    r"|Sequence|MutableSequence|Iterable|Collection|Mapping|MutableMapping)"
    r"(?:\[[A-Za-z0-9_.\[\]|, \t'\"]{1,64}\])?"
)
_TYPE_ANN_SEP_PAT = (
    r":[ \t]*"
    + _SIMPLE_TYPE_PAT
    + r"(?:[ \t]*\|[ \t]*"
    + _SIMPLE_TYPE_PAT
    + r"){0,4}[ \t]*=[ \t]*"
)
_PHI_KV_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9_\u00C0-\u1EFF-])"
    r"(?P<key>(?:" + _PHI_KEY_CORE_PAT + r")(?P<kquote>\\*[\"'])?)"
    r"(?P<sep>" + _TYPE_ANN_SEP_PAT + r"|[ \t]*[:=][ \t]*)"
    r"(?:(?P<vq>\\+\")(?P<edq>(?:(?!(?<!\\)(?P=vq))[^\r\n])*)(?<!\\)(?P=vq)"
    r"|(?P<vsq>\\+')(?P<esq>(?:(?!(?<!\\)(?P=vsq))[^\r\n])*)(?<!\\)(?P=vsq)"
    r"|\"(?P<dq>(?:\\.|[^\"\\\r\n])*)\""
    r"|\"(?P<dq_eol>(?:\\.|[^\"\\\r\n])+)(?=$|[\r\n])"
    r"|'(?P<sq>" + _SQ_VAL_BODY + r")'"
    r"|\[(?P<bq>(?:[^\[\]\r\n]|\[[^\[\]\r\n]*\])*)\]"
    r"|\{(?P<brq>(?:[^{}\r\n]|\{[^{}\r\n]*\})*)\}"
    r"|(?P<uq>" + _UQ_VALUE_PAT + r"))"
)
_XML_OPEN_TAG_RE = re.compile(
    r"<\s*(?P<open>(?:[A-Za-z0-9_.-]+:)?(?P<tag>[A-Za-z0-9_.\u00C0-\u1EFF-]+)(?:\s[^<>]{0,512})?)>"
)
_XML_CLOSE_TAG_RE = re.compile(
    r"</\s*(?:[A-Za-z0-9_.-]+:)?(?P<tag>[A-Za-z0-9_.\u00C0-\u1EFF-]+)\s*>"
)
_XML_DICOM_ATTR_RE = re.compile(r"(?i)\b0010\s*[,|]?\s*[0-9a-f]{4}\b")
_XML_KEY_ATTR_RE = re.compile(r"(?i)\b(?:keyword|name|key|field)\s*=\s*[\"']([^\"']{1,64})[\"']")
_YAML_PHI_HEADER_RE = re.compile(
    r"^(?P<indent>[ \t]*)(?:-[ \t]+)?(?P<key>[^:\r\n]+?)[ \t]*:[ \t]*(?:[|>][+-]?\d*)?[ \t]*$"
)
_YAML_SUB_KV_RE = re.compile(
    r"^(?P<prefix>[ \t]*(?:-[ \t]+)?[^:\r\n]+?[ \t]*:[ \t]*)(?P<val>\S.*)$"
)
_YAML_LIST_ITEM_RE = re.compile(r"^(?P<prefix>[ \t]*-[ \t]+)(?P<val>\S.*)$")
_YAML_COLON_EOL_RE = re.compile(r":[ \t]*(?:[|>][+-]?\d*)?[ \t]*(?:\r?\n|\r)")
_PHI_KV_STEMS: tuple[str, ...] = (
    "patient", "physician", "institution", "operator", "reviewer", "accession",
    "medical", "person", "bệnh", "benh", "bn", "tên", "ten", "sinh", "birth",
    "name", "cước", "cuoc", "thoại", "thoai", "chỉ", "chi", "address", "phone",
    "tel", "mail", "cccd", "cmnd", "mrn", "ssn", "dob", "sđt", "sdt", "mobile",
    "hsba", "user", "computer", "host", "domain", "logname",
)
_PREFIXED_ID_STEMS: tuple[str, ...] = (
    "cccd", "cmnd", "mrn", "ssn", "hsba", "patient", "pid", "bn", "id",
)
_HOME_FAST_NEEDLES: tuple[str, ...] = (
    "/" + "users",
    "\\" + "users",
    "/" + "home/",
    "\\" + "home",
    "/" + "home\\",
    "~" + "/",
    "~" + "\\",
    "%",
    "$home",
    "${home}",
    "$tmp",
    "${tmp",
)
_POSIX_SCRUB_NEEDLES: tuple[str, ...] = tuple(
    "/" + root.lower() + "/" for root in _POSIX_SCRUB_ROOTS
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
        "referringphysician",
        "referringphysicianname",
        "performingphysician",
        "performingphysicianname",
        "requestingphysician",
        "institutionname",
        "institutionaddress",
        "institutionaldepartmentname",
        "operatorname",
        "operatorsname",
        "reviewername",
        "username",
        "user",
        "computername",
        "hostname",
        "userdomain",
        "logname",
        "accessionnumber",
        "medicalrecordlocator",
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
        ("referring", "physician"),
        ("performing", "physician"),
        ("requesting", "physician"),
        ("institution", "name"),
        ("institution", "address"),
        ("department", "name"),
        ("operator", "name"),
        ("operators", "name"),
        ("reviewer", "name"),
        ("user", "name"),
        ("computer", "name"),
        ("host", "name"),
        ("user", "domain"),
        ("log", "name"),
        ("accession", "number"),
        ("medical", "record"),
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
    r"|full[\s_.-]*name|first[\s_.-]*name|last[\s_.-]*name|person[\s_.-]*name"
    r"|address(?:es)?|dia[\s_.-]*chi|địa[\s_.-]*chỉ"
    r"|phones?|telephone|dien[\s_.-]*thoai|điện[\s_.-]*thoại"
    r"|e-?mails?"
    r"|0010[\s_.:-]?[0-9a-f]{4}"
    r"|cccd|cmnd|mrn|ssn|dob|hsba|sđt|sdt"
)
_PHI_BASENAME_RE = re.compile(
    r"(?:"
    r"(?:^|[\s_.:-])(?i:" + _PHI_FILENAME_WORDS_PAT + r"|bn)(?:[\s_.:-]+[A-Za-z0-9\u00C0-\u1EFF]|[0-9])"
    r"|[A-Za-z0-9\u00C0-\u1EFF][\s_.:-]+(?i:" + _PHI_FILENAME_WORDS_PAT + r"|bn)(?:$|[\s_.:-])"
    r"|(?:^|[\s_.:-])(?:patient|Patient|PATIENT|benhnhan|BenhNhan|BENHNHAN"
    r"|bệnhnhân|BệnhNhân|BỆNHNHÂN|bn|Bn|BN|fullname|FullName|FULLNAME"
    r"|address|Address|ADDRESS|phone|Phone|PHONE|email|Email|EMAIL"
    r"|diachi|DiaChi|DIACHI|dienthoai|DienThoai|DIENTHOAI)[A-Z0-9\u00C0-\u1EFF][A-Za-z0-9\u00C0-\u1EFF]+"
    r"|[a-z0-9\u00E0-\u1EFF](?:Patient|BenhNhan|BệnhNhân|HoVaTen|HọVàTên|NgaySinh|NgàySinh|BirthDate"
    r"|FullName|Address|Phone|Email|DiaChi|DienThoai)"
    r"|[A-Z0-9\u00C0-\u00DE]{2,}(?i:patient|benhnhan|bệnhnhân|hovaten|họvàtên|ngaysinh|ngàysinh|birthdate"
    r"|fullname|address|phone|email|diachi|dienthoai)"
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


def _split_cross_platform_parts(raw: str) -> tuple[str, ...]:
    """Split a path string on both POSIX '/' and Windows '\\' separators."""
    return tuple(seg for seg in raw.replace("\\", "/").split("/") if seg and seg != ".")


def _strip_ads_and_trailing(name: str) -> str:
    """Strip Windows trailing dots/spaces and NTFS alternate data stream suffixes from a basename."""
    cleaned = name.strip()
    if ":" in cleaned:
        colon_idx = cleaned.find(":")
        if colon_idx > 1:
            cleaned = cleaned[:colon_idx]
    return cleaned.rstrip(" .")


def is_raw_slicer_log_name(name: str) -> bool:
    """Return True if *name* is a raw 3D Slicer or SlicerQT session log (R-PKG2-10)."""
    norm = _strip_ads_and_trailing(_normalize_for_match(name))
    if not norm:
        return False
    low = norm.lower()
    if low == "slicer.log" or low == "slicer.txt":
        return True
    tokens = [tok.strip() for tok in low.split(".") if tok.strip()]
    has_log_token = re.search(r"\.log(?:$|[\s._()\[\]-])", low) is not None
    if has_log_token and _RAW_SLICER_LOG_TOKEN_RE.search(low) is not None:
        return True
    if len(tokens) < 2:
        return False
    last_ext = f".{tokens[-1]}"
    is_text_or_backup = (
        last_ext in _RAW_SLICER_LOG_EXTS
        or last_ext in TEXT_EXTENSIONS
        or tokens[-1].isdigit()
    )
    if not is_text_or_backup:
        return False
    if _RAW_SLICER_LOG_PREFIX_RE.match(low) is not None:
        return True
    if _RAW_SLICER_LOG_EMBED_RE.search(low) is not None:
        return True
    return False


def _is_forbidden_dir_segment(segment: str) -> tuple[bool, str | None]:
    """Return (True, reason) if a directory component is a forbidden clinical/temp tree."""
    low = _strip_ads_and_trailing(_normalize_for_match(segment)).lower()
    if low == "cases":
        return True, "inside cases/ directory"
    if low == "seg_tmp" or low.startswith(("seg_tmp_", "ivn_seg_")):
        return True, "inside seg_tmp/ directory"
    return False, None


def is_forbidden_path(path: Path, repo_root: Path | None = None) -> tuple[bool, str | None]:
    """Return (True, reason) if path is inside cases//seg_tmp/, a raw Slicer log, or forbidden ext."""
    parts_to_check: list[tuple[str, ...]] = []
    names_to_check: list[str] = []
    raw_parts = _split_cross_platform_parts(str(path))
    if raw_parts:
        names_to_check.append(raw_parts[-1])
    else:
        names_to_check.append(path.name)

    resolved_path: Path | None = None
    try:
        resolved_path = path.resolve()
        res_parts = _split_cross_platform_parts(str(resolved_path))
        if res_parts:
            names_to_check.append(res_parts[-1])
    except OSError:
        resolved_path = None

    if repo_root is not None and resolved_path is not None:
        try:
            rel = resolved_path.relative_to(repo_root.resolve())
            parts_to_check.append(_split_cross_platform_parts(str(rel)))
        except (ValueError, OSError):
            parts_to_check.append(raw_parts)
            parts_to_check.append(_split_cross_platform_parts(str(resolved_path)))
    else:
        parts_to_check.append(raw_parts)
        if resolved_path is not None:
            parts_to_check.append(_split_cross_platform_parts(str(resolved_path)))

    for parts in parts_to_check:
        for part in parts:
            bad_dir, dir_reason = _is_forbidden_dir_segment(part)
            if bad_dir:
                return True, dir_reason

    seen_names: set[str] = set()
    for raw_name in names_to_check:
        if raw_name in seen_names:
            continue
        seen_names.add(raw_name)
        norm_name = _strip_ads_and_trailing(_normalize_for_match(raw_name))
        name_lower = norm_name.lower()
        if is_raw_slicer_log_name(norm_name):
            return True, "forbidden raw Slicer log"
        if re.search(r"\.nii\s*\.gz(?=$|\s|\.)", name_lower):
            return True, "forbidden extension .nii.gz"

        for tok in norm_name.split(".")[1:]:
            clean_tok = tok.strip().lower()
            if clean_tok:
                clean_sfx = f".{clean_tok}"
                if clean_sfx in FORBIDDEN_EXTENSIONS:
                    return True, f"forbidden extension {clean_sfx}"
                if clean_tok.startswith("nii"):
                    return True, "forbidden extension .nii*"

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


def _normalize_for_match(text: str) -> str:
    """Apply NFKC, strip all Unicode Cf/invisible filler chars, and fold homoglyphs for matching."""
    norm = unicodedata.normalize("NFKC", text).translate(_ZERO_WIDTH_STRIP_TABLE)
    if not norm.isascii():
        norm = "".join(ch for ch in norm if unicodedata.category(ch) != "Cf")
        norm = norm.translate(_SCRUB_NORM_TABLE).translate(_MATCH_EXTRA_NORM_TABLE)
    return norm


def _sub_via_mirror(
    pattern: re.Pattern[str],
    repl: Any,
    text: str,
    *,
    table: dict[int, int] = _SCRUB_NORM_TABLE,
) -> str:
    """Run regex replacement via a strictly 1-to-1 normalized mirror so original non-PHI chars survive."""
    if not text or text.isascii():
        return pattern.sub(repl, text)
    mirror = text.translate(table)
    if mirror == text:
        return pattern.sub(repl, text)
    parts: list[str] = []
    last = 0
    for m in pattern.finditer(mirror):
        start, end = m.span()
        parts.append(text[last:start])
        if callable(repl):
            parts.append(repl(m, text))
        else:
            parts.append(repl)
        last = end
    if last == 0:
        return text
    parts.append(text[last:])
    return "".join(parts)


def _replace_dicom_tag(match: re.Match[str], src: str | None = None) -> str:
    def _grp(name: str) -> str:
        return src[match.start(name) : match.end(name)] if src is not None else match.group(name)

    if match.group("d_hdr") is not None:
        hdr = _grp("d_hdr")
        if match.group("d_dq") is not None:
            return f'{hdr}"<REDACTED_PHI>"'
        if match.group("d_sq") is not None:
            return f"{hdr}'<REDACTED_PHI>'"
        if match.group("d_bq") is not None:
            return f"{hdr}[<REDACTED_PHI>]"
        return f"{hdr}<REDACTED_PHI>"
    if match.group("d_vr") is not None:
        return f"{_grp('d_vr')}<REDACTED_PHI>"
    pipe_hdr = _grp("d_pipe") if match.group("d_pipe") is not None else ""
    if match.group("p_dq") is not None:
        return f'{pipe_hdr}"<REDACTED_PHI>"'
    if match.group("p_sq") is not None:
        return f"{pipe_hdr}'<REDACTED_PHI>'"
    if match.group("p_bq") is not None:
        return f"{pipe_hdr}[<REDACTED_PHI>]"
    return f"{pipe_hdr}<REDACTED_PHI>"


_ALREADY_REDACTED_DICT_RE = re.compile(
    r"^\s*(?:[\"'][A-Za-z0-9_.-]+[\"']\s*:\s*"
    r"(?:[\"']<REDACTED_PHI>[\"']|null|true|false|None|True|False)\s*,?\s*)+$"
)
_ALREADY_REDACTED_LIST_RE = re.compile(
    r"^\s*(?:(?:[\"']<REDACTED_PHI>[\"']|<REDACTED_PHI>|null|true|false|None|True|False)\s*,?\s*)+$"
)


def _replace_phi_kv(match: re.Match[str], src: str | None = None) -> str:
    if src is not None:
        prefix = src[match.start("key") : match.end("sep")]
    else:
        prefix = f"{match.group('key')}{match.group('sep')}"
    if match.group("edq") is not None:
        vq = match.group("vq") or '\\"'
        return f"{prefix}{vq}<REDACTED_PHI>{vq}"
    if match.group("esq") is not None:
        vsq = match.group("vsq") or "\\'"
        return f"{prefix}{vsq}<REDACTED_PHI>{vsq}"
    if match.group("dq") is not None:
        return f'{prefix}"<REDACTED_PHI>"'
    if match.group("dq_eol") is not None:
        return f'{prefix}"<REDACTED_PHI>"'
    if match.group("sq") is not None:
        return f"{prefix}'<REDACTED_PHI>'"
    if match.group("bq") is not None:
        if _ALREADY_REDACTED_LIST_RE.match(match.group("bq")):
            return src[match.start() : match.end()] if src is not None else match.group(0)
        if match.group("kquote") or '"' in match.group("bq"):
            return f'{prefix}["<REDACTED_PHI>"]'
        return f"{prefix}[<REDACTED_PHI>]"
    if match.group("brq") is not None:
        if _ALREADY_REDACTED_DICT_RE.match(match.group("brq")):
            return src[match.start() : match.end()] if src is not None else match.group(0)
        if match.group("kquote") == '"':
            return f'{prefix}{{"<REDACTED_PHI>": "<REDACTED_PHI>"}}'
        return f"{prefix}{{<REDACTED_PHI>}}"
    if match.group("kquote") in ('"', '\\"'):
        q = match.group("kquote")
        return f"{prefix}{q}<REDACTED_PHI>{q}"
    return f"{prefix}<REDACTED_PHI>"


def _scrub_xml_phi(text: str) -> str:
    """Linear-time O(N) XML/HTML PHI element scrubber (case-insensitive close tag match)."""
    if "</" not in text:
        return text
    mirror = text if text.isascii() else text.translate(_SCRUB_NORM_TABLE)
    close_starts: dict[str, list[int]] = {}
    close_ends: dict[str, list[int]] = {}
    for cm in _XML_CLOSE_TAG_RE.finditer(mirror):
        tkey = cm.group("tag").lower()
        close_starts.setdefault(tkey, []).append(cm.start())
        close_ends.setdefault(tkey, []).append(cm.end())
    if not close_starts:
        return text

    parts: list[str] = []
    pos = 0
    changed = False
    for om in _XML_OPEN_TAG_RE.finditer(mirror):
        if om.start() < pos:
            continue
        open_part = om.group("open")
        if open_part.rstrip().endswith("/"):
            continue
        tkey = om.group("tag").lower()
        starts = close_starts.get(tkey)
        if not starts:
            continue
        is_phi_tag = _is_phi_json_key(tkey) or bool(_XML_DICOM_ATTR_RE.search(open_part))
        if not is_phi_tag:
            for attr_m in _XML_KEY_ATTR_RE.finditer(open_part):
                if _is_phi_json_key(attr_m.group(1)):
                    is_phi_tag = True
                    break
        if not is_phi_tag:
            continue
        idx = bisect_left(starts, om.end())
        if idx >= len(starts):
            continue
        c_start = starts[idx]
        c_end = close_ends[tkey][idx]
        parts.append(text[pos : om.end()])
        parts.append("<REDACTED_PHI>")
        parts.append(text[c_start:c_end])
        pos = c_end
        changed = True
    if not changed:
        return text
    parts.append(text[pos:])
    return "".join(parts)


def _scrub_yaml_multiline_phi(text: str) -> str:
    """Linear-time O(N) scrubber for indented multi-line YAML scalars/lists/maps under PHI keys."""
    if "\n" not in text and "\r" not in text:
        return text
    mirror_all = text if text.isascii() else text.translate(_SCRUB_NORM_TABLE)
    if ":" not in mirror_all or _YAML_COLON_EOL_RE.search(mirror_all) is None:
        return text
    lines = text.splitlines(keepends=True)
    out: list[str] = []
    changed = False
    active_indent: int | None = None
    for line in lines:
        eol = ""
        core = line
        if core.endswith("\r\n"):
            core, eol = core[:-2], "\r\n"
        elif core.endswith(("\n", "\r")):
            core, eol = core[:-1], core[-1]

        if active_indent is not None:
            stripped = core.strip()
            if not stripped:
                out.append(line)
                continue
            lead_len = len(core) - len(core.lstrip(" \t"))
            is_seq_at_base = lead_len == active_indent and stripped.startswith("- ")
            if lead_len > active_indent or is_seq_at_base:
                mirror_core = core if core.isascii() else core.translate(_SCRUB_NORM_TABLE)
                m_kv = _YAML_SUB_KV_RE.match(mirror_core)
                if m_kv is not None:
                    prefix = core[: m_kv.end("prefix")]
                    out.append(f"{prefix}<REDACTED_PHI>{eol}")
                    changed = True
                    continue
                m_li = _YAML_LIST_ITEM_RE.match(mirror_core)
                if m_li is not None:
                    prefix = core[: m_li.end("prefix")]
                    out.append(f"{prefix}<REDACTED_PHI>{eol}")
                    changed = True
                    continue
                out.append(f"{core[:lead_len]}<REDACTED_PHI>{eol}")
                changed = True
                continue
            active_indent = None

        mirror_core = core if core.isascii() else core.translate(_SCRUB_NORM_TABLE)
        m_hdr = _YAML_PHI_HEADER_RE.match(mirror_core)
        if m_hdr is not None:
            key_candidate = m_hdr.group("key").strip(" \"'")
            if _is_phi_json_key(key_candidate):
                active_indent = len(m_hdr.group("indent"))
        out.append(line)
    return "".join(out) if changed else text


def _match_single_line_braces(core: str) -> dict[int, int]:
    """Return opening '{' -> matching closing '}' indices on a single line in one O(L) pass."""
    pairs: dict[int, int] = {}
    stack: list[int] = []
    in_quote: str | None = None
    escaped = False
    for idx, ch in enumerate(core):
        if in_quote is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == in_quote:
                in_quote = None
            continue
        if ch == "{":
            stack.append(idx)
        elif ch == "}":
            if stack:
                pairs[stack.pop()] = idx
        elif stack and ch in ('"', "'"):
            in_quote = ch
    return pairs


def _try_sanitize_embedded_json(text: str, *, _depth: int = 0) -> str:
    """Scrub PHI keys deeply in full JSON, multi-JSON log lines, and Python dict reprs."""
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
            if stripped[0] == "{" and "'" in stripped and len(stripped) <= 256 * 1024:
                try:
                    py_parsed = ast.literal_eval(stripped)
                    if isinstance(py_parsed, dict):
                        sanitized_py = _sanitize_json_value_inner(py_parsed, _depth=_depth + 1)
                        leading_ws = text[: len(text) - len(text.lstrip())]
                        trailing_ws = text[len(text.rstrip()) :]
                        return f"{leading_ws}{repr(sanitized_py)}{trailing_ws}"
                except (SyntaxError, ValueError, TypeError, RecursionError):
                    pass

    if "{" not in text or "}" not in text:
        return text

    decoder = json.JSONDecoder()
    out_lines: list[str] = []
    changed = False
    for line in text.splitlines(keepends=True):
        eol = ""
        core = line
        if core.endswith("\r\n"):
            core, eol = core[:-2], "\r\n"
        elif core.endswith(("\n", "\r")):
            core, eol = core[:-1], core[-1]
        if "{" not in core or "}" not in core:
            out_lines.append(line)
            continue

        pairs = _match_single_line_braces(core)
        line_parts: list[str] = []
        scan_pos = 0
        line_changed = False
        failed_attempts = 0
        while scan_pos < len(core):
            brace_idx = core.find("{", scan_pos)
            if brace_idx == -1:
                break
            if failed_attempts >= 256:
                break
            parsed_line: Any = None
            end_idx = -1
            try:
                parsed_line, end_idx = decoder.raw_decode(core, brace_idx)
            except (json.JSONDecodeError, ValueError):
                parsed_line = None
            if isinstance(parsed_line, dict) and end_idx > brace_idx:
                sanitized_line = _sanitize_json_value_inner(parsed_line, _depth=_depth + 1)
                dumped_line = json.dumps(sanitized_line, ensure_ascii=False, allow_nan=False)
                line_parts.append(core[scan_pos:brace_idx])
                line_parts.append(dumped_line)
                scan_pos = end_idx
                line_changed = True
                continue
            close_idx = pairs.get(brace_idx)
            if (
                close_idx is not None
                and close_idx > brace_idx
                and (close_idx - brace_idx) <= 65536
                and "'" in core[brace_idx : close_idx + 1]
            ):
                snippet = core[brace_idx : close_idx + 1]
                try:
                    py_obj = ast.literal_eval(snippet)
                except (SyntaxError, ValueError, TypeError, RecursionError):
                    py_obj = None
                if isinstance(py_obj, dict):
                    sanitized_py = _sanitize_json_value_inner(py_obj, _depth=_depth + 1)
                    line_parts.append(core[scan_pos:brace_idx])
                    line_parts.append(repr(sanitized_py))
                    scan_pos = close_idx + 1
                    line_changed = True
                    continue
            failed_attempts += 1
            scan_pos = brace_idx + 1

        if line_changed:
            line_parts.append(core[scan_pos:])
            out_lines.append(f"{''.join(line_parts)}{eol}")
            changed = True
        else:
            out_lines.append(line)
    return "".join(out_lines) if changed else text


def _get_home_path_regexes(home: str) -> tuple[re.Pattern[str], ...]:
    cached = _HOME_RE_CACHE.get(home)
    if cached is not None:
        return cached
    variants = {
        home,
        home.replace("\\", "/"),
        home.replace("/", "\\"),
        home.replace("\\", "\\\\"),
        home.replace("/", "\\\\"),
    }
    compiled = tuple(
        re.compile(re.escape(variant) + r"(?![A-Za-z0-9_.-])(?:[\\/]+" + _PATH_CONT_PAT + r")?")
        for variant in sorted(variants, key=len, reverse=True)
        if variant
    )
    if len(_HOME_RE_CACHE) > 32:
        _HOME_RE_CACHE.clear()
    _HOME_RE_CACHE[home] = compiled
    return compiled


def _scrub_phi_kv_fast(text: str) -> str:
    """Run _PHI_KV_RE with sound O(N) C-level substring guards so 1 MB logs stay < 0.1s."""
    mirror = text if text.isascii() else text.translate(_SCRUB_NORM_TABLE)
    if ":" not in mirror and "=" not in mirror:
        return text
    low = mirror.lower()
    if not any(stem in low for stem in _PHI_KV_STEMS):
        return text
    if len(text) <= 16384:
        return _sub_via_mirror(_PHI_KV_RE, _replace_phi_kv, text)
    # Line-local prefilter on large files: _PHI_KV_RE never spans newlines.
    out_lines: list[str] = []
    changed = False
    for line in text.splitlines(keepends=True):
        m_line = line if line.isascii() else line.translate(_SCRUB_NORM_TABLE)
        if (":" in m_line or "=" in m_line) and any(stem in m_line.lower() for stem in _PHI_KV_STEMS):
            scrubbed = _sub_via_mirror(_PHI_KV_RE, _replace_phi_kv, line)
            if scrubbed != line:
                changed = True
            out_lines.append(scrubbed)
        else:
            out_lines.append(line)
    return "".join(out_lines) if changed else text


def _sanitize_text_core(text: str) -> str:
    result = unicodedata.normalize("NFC", text).translate(_ZERO_WIDTH_STRIP_TABLE)
    if not result:
        return result

    # 1. Scrub XML tags, DICOM (0010,xxxx) tags, clinical KV pairs, and multi-line YAML FIRST
    #    so greedy/unquoted path patterns on the same line never swallow PHI keys.
    result = _scrub_xml_phi(result)
    mirror = result if result.isascii() else result.translate(_SCRUB_NORM_TABLE)
    if "0010" in mirror:
        result = _sub_via_mirror(_DICOM_PATIENT_TAG_RE, _replace_dicom_tag, result)
    result = _scrub_phi_kv_fast(result)
    result = _scrub_yaml_multiline_phi(result)

    # 2. Scrub quoted paths, file:// URIs, exact user home, generic user homes, UNC, and clinical paths.
    mirror = result if result.isascii() else result.translate(_SCRUB_NORM_TABLE)
    if '"' in mirror:
        result = _sub_via_mirror(_QUOTED_HOME_PATH_RE, "<USER_HOME>", result)
        result = _sub_via_mirror(_QUOTED_PATH_RE, "<REDACTED_PATH>", result)
        mirror = result if result.isascii() else result.translate(_SCRUB_NORM_TABLE)
    if "'" in mirror:
        result = _sub_via_mirror(_SQUOTED_HOME_PATH_RE, "'<USER_HOME>'", result)
        result = _sub_via_mirror(_SQUOTED_PATH_RE, "'<REDACTED_PATH>'", result)
        mirror = result if result.isascii() else result.translate(_SCRUB_NORM_TABLE)
    if "://" in mirror:
        result = _sub_via_mirror(_FILE_URI_HOME_RE, "<USER_HOME>", result)
        result = _sub_via_mirror(_FILE_URI_RE, "<REDACTED_PATH>", result)
        mirror = result if result.isascii() else result.translate(_SCRUB_NORM_TABLE)
    try:
        try:
            home_obj = Path.home()
        except (NotImplementedError, OSError):
            home_obj = _HOST_PATH_CLS.home()
        home = str(home_obj)
        if home and home not in ("/", "\\"):
            home_slash = home.replace("\\", "/")
            home_bslash = home.replace("/", "\\")
            home_dbl_bslash = home_bslash.replace("\\", "\\\\")
            if (
                home in mirror
                or home_slash in mirror
                or home_bslash in mirror
                or home_dbl_bslash in mirror
            ):
                for home_re in _get_home_path_regexes(home):
                    result = _sub_via_mirror(home_re, "<USER_HOME>", result)
                mirror = result if result.isascii() else result.translate(_SCRUB_NORM_TABLE)
    except RuntimeError:
        pass
    low_mirror = mirror.lower()
    if any(tok in low_mirror for tok in _HOME_FAST_NEEDLES):
        result = _sub_via_mirror(_HOME_PATH_RE, "<USER_HOME>", result)
        mirror = result if result.isascii() else result.translate(_SCRUB_NORM_TABLE)
        low_mirror = mirror.lower()
    if "\\\\" in mirror or "//" in mirror:
        result = _sub_via_mirror(_UNC_PATH_RE, "<REDACTED_PATH>", result)
        mirror = result if result.isascii() else result.translate(_SCRUB_NORM_TABLE)
        low_mirror = mirror.lower()
    if (":" in mirror or "volume{" in low_mirror) and ("\\" in mirror or "/" in mirror):
        result = _sub_via_mirror(_WIN_ABS_PATH_RE, "<REDACTED_PATH>", result)
        mirror = result if result.isascii() else result.translate(_SCRUB_NORM_TABLE)
        low_mirror = mirror.lower()
    if ("%" in mirror or "$" in mirror) and ("\\" in mirror or "/" in mirror):
        result = _sub_via_mirror(_ENV_ANY_PATH_RE, "<REDACTED_PATH>", result)
        mirror = result if result.isascii() else result.translate(_SCRUB_NORM_TABLE)
        low_mirror = mirror.lower()
    if "/" in low_mirror:
        if any(tok in low_mirror for tok in _POSIX_SCRUB_NEEDLES):
            result = _sub_via_mirror(_POSIX_PATIENT_PATH_RE, "<REDACTED_PATH>", result)
            mirror = result if result.isascii() else result.translate(_SCRUB_NORM_TABLE)
            low_mirror = mirror.lower()
        result = _sub_via_mirror(_POSIX_ABS_MULTI_PATH_RE, "<REDACTED_PATH>", result)
        mirror = result if result.isascii() else result.translate(_SCRUB_NORM_TABLE)
        low_mirror = mirror.lower()
    if ("\\" in mirror or "/" in mirror) and any(
        tok in low_mirror for tok in ("cases", "patient", "benh", "bệnh", "seg_tmp", "ivn_seg_")
    ):
        result = _sub_via_mirror(_REL_FORBIDDEN_CONTAINER_PATH_RE, "<REDACTED_PATH>", result)
        mirror = result if result.isascii() else result.translate(_SCRUB_NORM_TABLE)
        low_mirror = mirror.lower()

    # 3. Scrub standalone emails, phone numbers, prefixed clinical IDs, and national IDs.
    if "@" in mirror:
        result = _sub_via_mirror(_EMAIL_RE, "<REDACTED_EMAIL>", result)
    result = _sub_via_mirror(_PHONE_RE, "<REDACTED_PHONE>", result, table=_PHONE_NORM_TABLE)
    if any(tok in low_mirror for tok in _PREFIXED_ID_STEMS):
        result = _sub_via_mirror(_PREFIXED_PHI_ID_RE, "<REDACTED_ID>", result, table=_PHONE_NORM_TABLE)
    result = _sub_via_mirror(_NATIONAL_ID_RE, "<REDACTED_ID>", result)
    return result


def _scrub_clinical_file_refs(text: str) -> str:
    """Scrub relative or bare clinical media/mesh/scene/array filenames inside log content."""
    if not text or "." not in text:
        return text
    mirror = text if text.isascii() else text.translate(_SCRUB_NORM_TABLE)
    low = mirror.lower()
    if not any(ext in low for ext in _CLINICAL_EXT_FAST_NEEDLES):
        return text
    out = text
    if '"' in mirror or "'" in mirror:
        out = _sub_via_mirror(
            _QUOTED_CLINICAL_FILE_RE,
            lambda m, src=None: (
                f'{(src[m.start()] if src is not None else m.group(0)[0])}'
                f'<REDACTED_CLINICAL_FILE>'
                f'{(src[m.end() - 1] if src is not None else m.group(0)[-1])}'
            ),
            out,
        )
    return _sub_via_mirror(_BARE_CLINICAL_FILE_RE, "<REDACTED_CLINICAL_FILE>", out)


def sanitize_text(text: str) -> str:
    """Redact PHI KV/DICOM/XML/YAML markers, home/UNC/file-URI/clinical paths, emails, phones, and IDs."""
    norm = unicodedata.normalize("NFC", text).translate(_ZERO_WIDTH_STRIP_TABLE)
    pre_json = _try_sanitize_embedded_json(norm)
    return _scrub_clinical_file_refs(_sanitize_text_core(pre_json))


def _safe_single_extension(name: str) -> str:
    """Return a single safe lowercase technical extension if allowlisted/known, else ''."""
    sfx = PurePosixPath(name.strip()).suffix.strip().lower()
    return sfx if sfx in _SAFE_TECH_EXTENSIONS else ""


def _is_phi_filename(name: str) -> bool:
    norm = _normalize_for_match(name.strip())
    stem = norm
    while True:
        sfx = PurePosixPath(stem).suffix.strip().lower()
        if sfx and sfx in _KNOWN_STRIP_EXTS and PurePosixPath(stem).stem:
            stem = PurePosixPath(stem).stem.strip()
        else:
            break
    if (
        _EMAIL_RE.search(norm)
        or _PHONE_RE.search(stem)
        or _PREFIXED_PHI_ID_RE.search(stem)
        or _NATIONAL_ID_RE.search(stem)
    ):
        return True
    if not _PHI_BASENAME_RE.search(stem):
        return False
    # Avoid false positives on purely technical filenames like ip_address.log or mac_address.txt.
    tokens = [tok.lower() for tok in _KEY_SEP_SPLIT_RE.split(_KEY_CAMEL_SPLIT_RE.sub(" ", stem)) if tok]
    if len(tokens) == 2 and tokens[1] in ("address", "addresses") and tokens[0] in _NON_PHI_ADDRESS_PREFIXES:
        return False
    return True


def _hash_phi_segment(seg: str, *, preserve_leaf_ext: bool = False) -> str:
    digest = hashlib.sha256(
        unicodedata.normalize("NFC", seg).encode("utf-8", errors="replace")
    ).hexdigest()[:8]
    suffix = _safe_single_extension(seg) if preserve_leaf_ext else ""
    return f"redacted_{digest}{suffix}"


def _sanitize_rel_path_for_bundle(rel_posix: str) -> str:
    """Scrub/hash any PHI filename, PHI container descendant, or Windows-illegal zip segment."""
    raw_parts = [seg for seg in rel_posix.replace("\\", "/").split("/") if seg]
    safe_parts: list[str] = []
    in_phi_container = False
    for idx, seg in enumerate(raw_parts):
        is_leaf = idx == len(raw_parts) - 1
        seg_nfc = unicodedata.normalize("NFC", seg)
        seg_match_low = _normalize_for_match(seg.strip()).lower()
        if in_phi_container or _is_phi_filename(seg):
            safe_parts.append(_hash_phi_segment(seg, preserve_leaf_ext=is_leaf))
        else:
            sanitized = _sanitize_text_core(seg)
            if (
                sanitized != seg_nfc
                or _WINDOWS_ILLEGAL_ZIP_CHAR_RE.search(sanitized)
                or seg_match_low != seg_nfc.strip().lower()
            ):
                safe_parts.append(_hash_phi_segment(seg, preserve_leaf_ext=is_leaf))
            else:
                safe_parts.append(sanitized)
        if seg_match_low in _PHI_PATH_CONTAINER_SEGMENTS:
            in_phi_container = True
    return "/".join(safe_parts) if safe_parts else "redacted"


def _safe_skipped_display(raw_path: str) -> str:
    """Format a skipped file for console output using only its sanitized basename (never directory paths)."""
    cleaned = raw_path.replace("\\", "/")
    p = PurePosixPath(cleaned)
    name = p.name or PurePath(raw_path).name or "<REDACTED>"
    if name.startswith("<REDACTED_FILE>"):
        return name
    if is_raw_slicer_log_name(name):
        return "<REDACTED_SLICER_LOG>"
    if _is_phi_filename(name):
        return f"<REDACTED_FILE>{_safe_single_extension(name)}"
    return _sanitize_text_core(name)


def _is_phi_json_key(key: str) -> bool:
    norm = _normalize_for_match(key.strip())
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
    if isinstance(value, tuple):
        return tuple(_redact_phi_json_subtree(item) for item in value)
    if isinstance(value, set):
        return {"<REDACTED_PHI>"} if value else set()
    return "<REDACTED_PHI>"


def _sanitize_json_value_inner(value: Any, *, _depth: int = 0) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, str):
        norm = unicodedata.normalize("NFC", value).translate(_ZERO_WIDTH_STRIP_TABLE)
        if "{" in norm and _depth < 3:
            norm = _try_sanitize_embedded_json(norm, _depth=_depth)
        return _scrub_clinical_file_refs(_sanitize_text_core(norm))
    if isinstance(value, list):
        return [_sanitize_json_value_inner(item, _depth=_depth) for item in value]
    if isinstance(value, tuple):
        return tuple(_sanitize_json_value_inner(item, _depth=_depth) for item in value)
    if isinstance(value, set):
        return {_sanitize_json_value_inner(item, _depth=_depth) for item in value}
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
        candidates.append(base_local / "DIBIXStudio" / "logs" / "workstation_report.json")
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
    if "\x00" in text or "\ufffd" in text:
        return False
    ctrl = sum(
        1
        for ch in text
        if not ch.isprintable() and ch not in ("\n", "\r", "\t", "\f", "\v", "\ufeff")
    )
    return ctrl * 20 <= len(text)


def _detect_bom_encoding(raw_bytes: bytes) -> tuple[str | None, int, int]:
    """Return (encoding, bom_len, unit_bytes) if a known Unicode BOM is present."""
    if raw_bytes.startswith(b"\xff\xfe\x00\x00"):
        return "utf-32-le", 4, 4
    if raw_bytes.startswith(b"\x00\x00\xfe\xff"):
        return "utf-32-be", 4, 4
    if raw_bytes.startswith(b"\xff\xfe"):
        return "utf-16-le", 2, 2
    if raw_bytes.startswith(b"\xfe\xff"):
        return "utf-16-be", 2, 2
    if raw_bytes.startswith(b"\xef\xbb\xbf"):
        return "utf-8", 3, 1
    return None, 0, 1


def _detect_bomless_wide_encoding(raw_bytes: bytes) -> tuple[str | None, int]:
    """Detect BOM-less UTF-32/UTF-16 encoding from NUL-byte distribution."""
    n = len(raw_bytes)
    if n >= 4 and n % 4 == 0:
        words = n // 4
        z0 = sum(1 for b in raw_bytes[0::4] if b == 0)
        z1 = sum(1 for b in raw_bytes[1::4] if b == 0)
        z2 = sum(1 for b in raw_bytes[2::4] if b == 0)
        z3 = sum(1 for b in raw_bytes[3::4] if b == 0)
        if z2 == words and z3 == words and z0 < words:
            return "utf-32-le", 4
        if z0 == words and z1 == words and z3 < words:
            return "utf-32-be", 4
    if n >= 2 and n % 2 == 0:
        pairs = n // 2
        has_nul_code_unit = any(
            raw_bytes[i] == 0 and raw_bytes[i + 1] == 0 for i in range(0, n, 2)
        )
        if not has_nul_code_unit:
            even_zeros = sum(1 for b in raw_bytes[0::2] if b == 0)
            odd_zeros = sum(1 for b in raw_bytes[1::2] if b == 0)
            if odd_zeros >= max(1, pairs // 4) and odd_zeros > even_zeros * 2:
                return "utf-16-le", 2
            if even_zeros >= max(1, pairs // 4) and even_zeros > odd_zeros * 2:
                return "utf-16-be", 2
    return None, 1


def _decode_text_bytes(raw_bytes: bytes, *, encoding_hint: str | None = None) -> str | None:
    """Strictly decode UTF-8/UTF-16/UTF-32 text and enforce text-char ratio; fail closed to None."""
    if not raw_bytes:
        return ""
    bom_enc, bom_len, _ = _detect_bom_encoding(raw_bytes)
    if bom_enc is not None:
        try:
            text = raw_bytes[bom_len:].decode(bom_enc)
        except UnicodeDecodeError:
            return None
    elif encoding_hint is not None:
        try:
            text = raw_bytes.decode(encoding_hint)
        except UnicodeDecodeError:
            return None
    elif b"\x00" in raw_bytes:
        wide_enc, _ = _detect_bomless_wide_encoding(raw_bytes)
        if wide_enc is None:
            return None
        try:
            text = raw_bytes.decode(wide_enc)
        except UnicodeDecodeError:
            return None
    else:
        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            return None

    if text.startswith("\ufeff"):
        text = text.lstrip("\ufeff")
    if not _is_mostly_text_chars(text):
        return None
    return text


def _trim_incomplete_end(chunk: bytes, encoding: str, unit: int) -> bytes:
    """Trim trailing incomplete multi-byte code unit/sequence at an arbitrary slice boundary."""
    if unit > 1:
        rem = len(chunk) % unit
        if rem:
            chunk = chunk[:-rem]
        if encoding in ("utf-16-le", "utf-16-be") and len(chunk) >= 2:
            last_unit = int.from_bytes(
                chunk[-2:], "little" if encoding == "utf-16-le" else "big"
            )
            if 0xD800 <= last_unit <= 0xDBFF:
                chunk = chunk[:-2]
        return chunk
    n = len(chunk)
    for trim in range(1, min(4, n) + 1):
        lead = chunk[n - trim]
        if (
            (0xC2 <= lead <= 0xDF and trim == 1)
            or (0xE0 <= lead <= 0xEF and trim <= 2)
            or (0xF0 <= lead <= 0xF4 and trim <= 3)
        ) and all((b & 0xC0) == 0x80 for b in chunk[n - trim + 1 :]):
            return chunk[: n - trim]
    return chunk


def _trim_incomplete_start(chunk: bytes, encoding: str) -> bytes:
    """Skip leading partial UTF-8 continuation bytes or dangling UTF-16 low surrogate."""
    if encoding == "utf-8":
        idx = 0
        limit = min(4, len(chunk))
        while idx < limit and (chunk[idx] & 0xC0) == 0x80:
            idx += 1
        return chunk[idx:]
    if encoding in ("utf-16-le", "utf-16-be") and len(chunk) >= 2:
        first_unit = int.from_bytes(
            chunk[:2], "little" if encoding == "utf-16-le" else "big"
        )
        if 0xDC00 <= first_unit <= 0xDFFF:
            return chunk[2:]
    return chunk


def _read_decoded_text(path: Path, *, max_bytes: int | None = None) -> str | None:
    cap = MAX_LOG_FILE_BYTES if max_bytes is None else max(256, int(max_bytes))
    try:
        with path.open("rb") as fh:
            try:
                st_size = os.fstat(fh.fileno()).st_size
            except OSError:
                st_size = -1
            if 0 <= st_size <= cap:
                raw_bytes = fh.read(cap + 1)
                if len(raw_bytes) <= cap:
                    return _decode_text_bytes(raw_bytes)
                probe = raw_bytes[: min(4096, cap)]
                st_size = max(st_size, len(raw_bytes))
            else:
                probe = fh.read(min(4096, cap))
            if not probe:
                return ""
            bom_enc, bom_len, unit = _detect_bom_encoding(probe)
            if bom_enc is not None:
                enc = bom_enc
                probe_body = _trim_incomplete_end(probe[bom_len:], enc, unit)
                if _decode_text_bytes(probe_body, encoding_hint=enc) is None:
                    return None
            elif b"\x00" in probe:
                aligned_probe = probe[: len(probe) - (len(probe) % 4)] if len(probe) >= 4 else probe
                wide_enc, unit = _detect_bomless_wide_encoding(aligned_probe)
                if wide_enc is None:
                    return None
                enc = wide_enc
                probe_body = _trim_incomplete_end(aligned_probe, enc, unit)
                if _decode_text_bytes(probe_body, encoding_hint=enc) is None:
                    return None
            else:
                enc = "utf-8"
                unit = 1
                probe_body = _trim_incomplete_end(probe, enc, unit)
                if _decode_text_bytes(probe_body, encoding_hint=enc) is None:
                    return None

            if st_size > cap:
                raw_start = max(bom_len, st_size - cap)
                offset_from_bom = raw_start - bom_len
                if unit > 1 and offset_from_bom % unit:
                    raw_start += unit - (offset_from_bom % unit)
                fh.seek(raw_start)
                tail_bytes = fh.read(cap)
            else:
                tail_bytes = probe[bom_len:]
            if unit > 1 and len(tail_bytes) % unit:
                tail_bytes = tail_bytes[: len(tail_bytes) - (len(tail_bytes) % unit)]
            tail_bytes = _trim_incomplete_start(tail_bytes, enc)
            tail_text = _decode_text_bytes(tail_bytes, encoding_hint=enc)
            if tail_text is None:
                return None
            if "\n" in tail_text:
                tail_text = tail_text.split("\n", 1)[1]
                return f"[truncated: retained tail within {cap} byte cap]\n{tail_text}"
            return f"[truncated: single line exceeded {cap} byte cap]\n"
    except OSError:
        return None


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
    *,
    allow_repo_local: bool = True,
) -> bytes | None:
    if explicit_path is not None:
        candidates: list[Path] = [explicit_path]
    else:
        candidates = _default_workstation_report_candidates(repo_root)
        if not allow_repo_local:
            candidates = candidates[2:]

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
                continue
            bad_dir, dir_reason = _is_forbidden_dir_segment(dname)
            if bad_dir:
                skipped.append((_safe_skipped_display(str(sub_dir)), dir_reason or "forbidden"))
                continue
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
    raw_repo_root = repo_root
    repo_root_has_dotdot = _has_dotdot(raw_repo_root)
    repo_root_has_symlink = _has_symlink_in_chain(raw_repo_root)
    repo_root_unsafe = repo_root_has_dotdot or repo_root_has_symlink
    repo_root = raw_repo_root.resolve()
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

    ws_bytes = _load_workstation_report(
        repo_root,
        workstation_report,
        skipped,
        already_handled,
        allow_repo_local=not repo_root_unsafe,
    )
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

    if repo_root_unsafe:
        skipped.append(
            (
                _safe_skipped_display(str(raw_repo_root / "logs")),
                "outside_allowed_root" if repo_root_has_dotdot else "symlink_rejected",
            )
        )
        scanned_dirs: list[Path] = []
    else:
        scanned_dirs = [raw_repo_root / "logs"]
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
        "excluded_extensions": sorted([*FORBIDDEN_EXTENSIONS, ".nii.gz", ".nii*"]),
        "excluded_directories": sorted(FORBIDDEN_DIR_NAMES),
        "excluded_log_patterns": ["Slicer_*.log", "SlicerQT*.log"],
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
    out_dir = args.out if args.out is not None else (raw_repo_root.resolve() / "logs")

    try:
        result = build_bundle(
            repo_root=raw_repo_root,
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
