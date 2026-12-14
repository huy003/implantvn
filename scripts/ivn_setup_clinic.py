"""Kiểm tra tài liệu hãng và bộ ngưỡng bác sĩ đã duyệt trên máy cục bộ."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ivn import real_setup as setup


def main(argv=None) -> int:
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
                print(f"Đã tạo mẫu {path}")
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
                print(f"Đã lưu {path}")
            print("Mở lại ca để nạp cấu hình. Các bước vẫn cần bác sĩ rà soát.")
        elif catalog and unlock:
            setup.check_pair(catalog, unlock)
    except (ValueError, OSError) as exc:
        print(f"Lỗi — {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
