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
import re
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


def _positive_finite(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value) and value > 0
    except OverflowError:  # JSON integers can exceed the range of a float.
        return False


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
            if not _positive_finite(value):
                raise CatalogError(
                    f"Trường '{field_name}' phải là số thực hữu hạn > 0 (mm), nhận {value!r}"
                )
            object.__setattr__(self, field_name, float(value))


def _reject_non_finite_constant(token: str) -> Any:
    raise ValueError(f"Giá trị số không hữu hạn trong JSON: {token!r}")


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise CatalogError(f"Trùng khóa JSON {key!r}")
        result[key] = value
    return result


def _read_json(path: str | os.PathLike[str]) -> dict[str, Any]:
    if isinstance(path, str) and not path.strip():
        raise CatalogError("Đường dẫn catalog không được rỗng")
    if not isinstance(path, (str, os.PathLike)):
        raise CatalogError(f"Đường dẫn catalog phải là str hoặc PathLike, nhận {path!r}")

    catalog_path = Path(path)
    try:
        with catalog_path.open("r", encoding="utf-8") as fh:
            raw = json.load(fh, parse_constant=_reject_non_finite_constant, object_pairs_hook=_unique_keys)
    except FileNotFoundError as exc:
        raise CatalogError(f"Không tìm thấy file catalog: {catalog_path}") from exc
    except OSError as exc:
        raise CatalogError(f"Không đọc được file catalog '{catalog_path}': {exc}") from exc
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise CatalogError(f"File catalog '{catalog_path}' không phải JSON UTF-8 hợp lệ: {exc}") from exc

    if not isinstance(raw, dict):
        raise CatalogError("Root của catalog JSON phải là object")
    return raw


@dataclass(frozen=True)
class FspRing:
    outer_diameter_mm: float
    inner_diameter_mm: float
    height_mm: float


@dataclass(frozen=True)
class FspSize:
    """Slicer-FSP geometry only. No assumed platform, drill kit or compatibility."""

    brand: str
    system: str
    component: str
    size: str
    d_top_mm: float
    d_base_mm: float
    length_mm: float
    offset_mm: float
    offset_reference: str
    ring: FspRing
    source_license: str

    @property
    def ref(self) -> str:
        return json.dumps([self.brand, self.system, self.component, self.size],
                          ensure_ascii=False, separators=(",", ":"))

    @property
    def diameter_mm(self) -> float:
        """Occlusal diameter for A12 ranking only."""
        if self.component != "implant":
            raise CatalogError("Không dùng pin cố định làm implant")
        return self.d_top_mm

    def to_catalog_item(self, *, kind: str, platform: str) -> CatalogItem:
        """Explicit projection for a licensed implant with externally supplied metadata."""
        return CatalogItem(self.brand, self.system, self.ref, self.diameter_mm,
                           self.length_mm, kind, platform)


def load_fsp_catalog(
    path: str | os.PathLike[str], *, component: str, units: str,
    offset_reference: str, source_license: str,
) -> list[FspSize]:
    """Read authorized GenericImplCreator JSON. Missing metadata must come from the caller.

    The caller verifies licensing and component type. Even sleeveless pins have ring fields.
    """
    raw = _read_json(path)
    if units != REQUIRED_UNIT or raw.get("units", units) != units:
        raise CatalogError("Catalog FSP yêu cầu đơn vị mm")
    if component not in ("implant", "fixation_pin"):
        raise CatalogError("Cần xác định implant hoặc fixation_pin")
    if raw.get("component", component) != component or raw.get("offset_reference", offset_reference) != offset_reference:
        raise CatalogError("Loại linh kiện hoặc mốc Offset không khớp nguồn")
    brand, system = raw.get("Brand"), raw.get("System")
    for value in (brand, system, offset_reference, source_license):
        if not isinstance(value, str) or not value.strip() or value != value.strip():
            raise CatalogError("Thiếu hoặc sai Brand, System, mốc Offset hoặc nguồn giấy phép")
    sizes = raw.get("Sizes")
    if not isinstance(sizes, dict) or not sizes:
        raise CatalogError("Sizes phải là object khác rỗng")
    results = []
    for size, row in sizes.items():
        if not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?/[0-9]+(?:\.[0-9]+)?", size) or not isinstance(row, dict):
            raise CatalogError(f"Cỡ FSP không hợp lệ {size!r}")
        for field in ("D_top", "D_base", "L", "Offset", "Ring_OD", "Ring_ID", "Ring_H"):
            value = row.get(field)
            if not _positive_finite(value):
                raise CatalogError(f"{size} cần {field} hữu hạn, dương")
        if tuple(map(float, size.split("/"))) != (row["D_top"], row["L"]):
            raise CatalogError(f"{size} không khớp D_top/L")
        if row["Ring_OD"] <= row["Ring_ID"]:
            raise CatalogError("Cần Ring_OD > Ring_ID")
        ring = FspRing(row["Ring_OD"], row["Ring_ID"], row["Ring_H"])
        results.append(FspSize(brand, system, component, size, row["D_top"], row["D_base"],
                               row["L"], row["Offset"], offset_reference, ring, source_license))
    return results


def _read_and_validate_raw_catalog(path: str | os.PathLike[str]) -> tuple[dict[str, Any], list[CatalogItem]]:
    raw = _read_json(path)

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
