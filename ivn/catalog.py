"""Catalog implant (A5-02): schema fail-closed và nạp danh mục kích thước implant (đơn vị mm).

Nguyên tắc:
- Fail closed: thiếu trường, sai kiểu, đơn vị không phải ``mm``, giá trị ``<= 0`` / ``bool`` / ``NaN`` / ``Inf``,
  hoặc trùng ``ref`` đều raise ``CatalogError``.
- Không đặt ngưỡng phân loại lâm sàng mặc định trong code (``kind`` chỉ kiểm là chuỗi sạch khác rỗng,
  ví dụ ``standard``, ``short``, ``narrow``, ``wide``, ``tapered``, ``cylindrical`` tùy hãng/phòng khám).
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REQUIRED_UNIT = "mm"
REQUIRED_ITEM_FIELDS: tuple[str, ...] = (
    "manufacturer",
    "model",
    "ref",
    "diameter_mm",
    "length_mm",
    "kind",
    "platform",
)


class CatalogError(Exception):
    """Lỗi khi cấu trúc hoặc dữ liệu catalog implant không hợp lệ."""


@dataclass(frozen=True)
class CatalogItem:
    """Một mục implant trong catalog (kích thước tính theo mm)."""

    manufacturer: str
    model: str
    ref: str
    diameter_mm: float
    length_mm: float
    kind: str
    platform: str

    def __post_init__(self) -> None:
        for field_name in ("manufacturer", "model", "ref", "kind", "platform"):
            value = getattr(self, field_name)
            if not isinstance(value, str):
                raise CatalogError(f"Trường '{field_name}' phải là chuỗi, nhận {value!r}")
            stripped = value.strip()
            if not stripped:
                raise CatalogError(f"Trường '{field_name}' không được rỗng")
            if stripped != value:
                object.__setattr__(self, field_name, stripped)

        for field_name in ("diameter_mm", "length_mm"):
            value = getattr(self, field_name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
            ):
                raise CatalogError(
                    f"Trường '{field_name}' phải là số thực hữu hạn > 0 (mm), nhận {value!r}"
                )
            object.__setattr__(self, field_name, float(value))


def _reject_non_finite_constant(token: str) -> Any:
    raise ValueError(f"Giá trị số không hữu hạn trong JSON: {token!r}")


def _read_and_validate_raw_catalog(path: str | os.PathLike[str]) -> tuple[dict[str, Any], list[CatalogItem]]:
    if isinstance(path, str) and not path.strip():
        raise CatalogError("Đường dẫn catalog không được rỗng")
    if not isinstance(path, (str, os.PathLike)):
        raise CatalogError(f"Đường dẫn catalog phải là str hoặc PathLike, nhận {path!r}")

    catalog_path = Path(path)
    try:
        with catalog_path.open("r", encoding="utf-8") as fh:
            raw = json.load(fh, parse_constant=_reject_non_finite_constant)
    except FileNotFoundError as exc:
        raise CatalogError(f"Không tìm thấy file catalog: {catalog_path}") from exc
    except OSError as exc:
        raise CatalogError(f"Không đọc được file catalog '{catalog_path}': {exc}") from exc
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise CatalogError(f"File catalog '{catalog_path}' không phải JSON UTF-8 hợp lệ: {exc}") from exc

    if not isinstance(raw, dict):
        raise CatalogError("Root của catalog JSON phải là object")

    if "units" not in raw:
        raise CatalogError("Catalog thiếu trường bắt buộc 'units' (phải là 'mm')")
    units = raw["units"]
    if units != REQUIRED_UNIT:
        raise CatalogError(f"Catalog chỉ hỗ trợ đơn vị '{REQUIRED_UNIT}', nhận {units!r}")

    items_raw = raw.get("items")
    if not isinstance(items_raw, list) or len(items_raw) == 0:
        raise CatalogError("Catalog phải có danh sách 'items' không rỗng")

    items: list[CatalogItem] = []
    seen_refs: dict[str, int] = {}

    for idx, entry in enumerate(items_raw):
        if not isinstance(entry, dict):
            raise CatalogError(f"Item #{idx} trong catalog phải là JSON object")

        missing = [field for field in REQUIRED_ITEM_FIELDS if field not in entry]
        if missing:
            raise CatalogError(f"Item #{idx} thiếu trường bắt buộc: {', '.join(missing)}")

        try:
            item = CatalogItem(
                manufacturer=entry["manufacturer"],
                model=entry["model"],
                ref=entry["ref"],
                diameter_mm=entry["diameter_mm"],
                length_mm=entry["length_mm"],
                kind=entry["kind"],
                platform=entry["platform"],
            )
        except CatalogError as exc:
            raise CatalogError(f"Item #{idx} không hợp lệ: {exc}") from exc

        if item.ref in seen_refs:
            raise CatalogError(
                f"Trùng mã 'ref' trong catalog: {item.ref!r} (item #{seen_refs[item.ref]} và #{idx})"
            )
        seen_refs[item.ref] = idx
        items.append(item)

    metadata = {k: v for k, v in raw.items() if k != "items"}
    return metadata, items


def load_catalog(path: str | os.PathLike[str]) -> list[CatalogItem]:
    """Nạp và kiểm tra nghiêm ngặt catalog implant từ file JSON (đơn vị mm)."""
    _, items = _read_and_validate_raw_catalog(path)
    return items


def load_catalog_metadata(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Nạp phần metadata của catalog sau khi đã xác thực toàn bộ file fail-closed."""
    metadata, _ = _read_and_validate_raw_catalog(path)
    return metadata
