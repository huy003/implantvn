"""Kiểm tra tài liệu hãng và bộ ngưỡng bác sĩ đã duyệt trên máy cục bộ."""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Optional

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ivn import real_setup as setup

_UTF8_REEXEC_ENV = "_IVN_UTF8_REEXEC"
_POSIX_ROOTS = (
    "Users",
    "home",
    "var",
    "tmp",
    "private",
    "Applications",
    "opt",
    "Volumes",
    "mnt",
    "media",
    "srv",
    "data",
    "etc",
    "root",
    "run",
    "nfs",
    "net",
    "share",
    "shares",
    "storage",
    "clinic",
    "patients",
    "cases",
)
_APOSTROPHE_IN_PATH = (
    r"(?<=[A-Za-z0-9\u00C0-\u1EFF])'"
    r"(?=[A-Za-z0-9_\u00C0-\u1EFF]|[\\/][A-Za-z0-9_\u00C0-\u1EFF]|[ \t]+[A-Za-z0-9\u00C0-\u1EFF])"
)
_PATH_PREFIX_PAT = (
    r"(?:"
    r"(?i:(?<![A-Za-z0-9])file://(?:/+[A-Za-z][:|][\\/]+|/+|[^/\s\r\n\"'<>|]+/))"
    r"|(?<![A-Za-z0-9_])[A-Za-z]:[\\/]+"
    r"|\\\\+[^\\/\s\r\n\"'<>|]+[\\/]+"
    r"|(?<![A-Za-z0-9_:])//[^/\s\r\n\"'<>|]+/"
    r"|/(?:" + "|".join(_POSIX_ROOTS) + r")(?=/)"
    r"|(?<![A-Za-z0-9_.\u00C0-\u1EFF:/])/[A-Za-z0-9_.\u00C0-\u1EFF-]+(?=/)"
    r")"
)
_QUOTED_PATH_TOKEN_RE = re.compile(
    r"(?:\""
    + _PATH_PREFIX_PAT
    + r"[^\"\r\n]*\"|'"
    + _PATH_PREFIX_PAT
    + r"(?:[^'\r\n]|(?<=[A-Za-z0-9\u00C0-\u1EFF])'"
    r"(?=[A-Za-z0-9_\u00C0-\u1EFF\\/]|[ \t]+[A-Za-z0-9\u00C0-\u1EFF][^'\r\n]*[\\/]))*')"
)
_PATH_TOKEN_RE = re.compile(
    _PATH_PREFIX_PAT + r"(?:(?!:\s)(?:[^\r\n\"'<>|;\]}]|" + _APOSTROPHE_IN_PATH + r"))*"
)


def _configure_utf8_streams() -> None:
    """Reconfigure stdout/stderr to UTF-8 so Windows cp1252 consoles never crash."""
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


def _ensure_utf8_mode() -> Optional[int]:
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


def _sanitize_error_text(exc: BaseException) -> str:
    text = str(exc)
    if isinstance(exc, OSError):
        for raw_fn in (getattr(exc, "filename", None), getattr(exc, "filename2", None)):
            if isinstance(raw_fn, (str, os.PathLike)):
                fn_str = os.fspath(raw_fn)
                if isinstance(fn_str, str) and fn_str:
                    text = text.replace(repr(fn_str), "'<redacted_path>'")
                    text = text.replace(fn_str, "<redacted_path>")
    text = _QUOTED_PATH_TOKEN_RE.sub(
        lambda m: f"{m.group(0)[0]}<redacted_path>{m.group(0)[0]}",
        text,
    )
    return _PATH_TOKEN_RE.sub("<redacted_path>", text)


def main(argv=None) -> int:
    _configure_utf8_streams()
    parser = argparse.ArgumentParser(description=__doc__, epilog=setup.WARNING)
    parser.add_argument("--write-templates", type=Path, metavar="DIR",
                        help="tạo hai mẫu chưa duyệt trong thư mục, không ghi đè")
    parser.add_argument("--validate-catalog", type=Path, metavar="FILE", help="kiểm catalog và kit hãng")
    parser.add_argument("--validate-unlock", type=Path, metavar="FILE", help="kiểm 29 mục đã duyệt")
    parser.add_argument("--install", action="store_true",
                        help="sau khi kiểm tra, ghi file đã chọn vào IVN_REAL_CATALOG_FILE / IVN_REAL_UNLOCK_FILE")
    args = parser.parse_args(argv)
    if not args.validate_catalog and not args.validate_unlock and (args.install or not args.write_templates):
        parser.error("Cần --validate-catalog hoặc --validate-unlock để kiểm tra / cài đặt")
    print(setup.WARNING)
    try:
        if args.write_templates:
            for path in setup.write_templates(args.write_templates):
                print(f"Đã tạo mẫu {path.name}")
            print("Bác sĩ điền approved_value và approved_at ISO riêng cho từng mục. "
                  f"Sau khi duyệt, đặt preset_source = {setup.APPROVED_SOURCE} trên bản sao.")
        catalog = unlock = None
        if args.validate_catalog:
            catalog = setup.validate_catalog(setup.read_json(args.validate_catalog))
            print(f"Catalog hợp lệ · {len(catalog['items'])} implant · kit {catalog['drill_kit']['kit_ref']}")
        if args.validate_unlock:
            unlock = setup.validate_unlock(setup.read_json(args.validate_unlock))
            print("Mở khóa hợp lệ · 29/29 mục")
        if args.install:
            for path in setup.install(catalog=catalog, unlock=unlock):
                print(f"Đã lưu {path.name}")
            print("Mở lại ca để nạp cấu hình. Các bước vẫn cần bác sĩ rà soát.")
        elif catalog and unlock:
            setup.check_pair(catalog, unlock)
    except (ValueError, OSError) as exc:
        print(f"Lỗi — {_sanitize_error_text(exc)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    _reexec = _ensure_utf8_mode()
    if _reexec is not None:
        raise SystemExit(_reexec)
    raise SystemExit(main())
