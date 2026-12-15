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
from sys import float_info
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
    apex_diameter_mm: float | None = None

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

        if self.apex_diameter_mm is not None:
            _dimension(self.apex_diameter_mm, "apex_diameter_mm")
        for field_name in ("diameter_mm", "length_mm"):
            value = getattr(self, field_name)
            if not _positive_finite(value):
                raise CatalogError(
                    f"Trường '{field_name}' phải là số thực hữu hạn > 0 (mm)"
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
        with catalog_path.open("r", encoding="utf-8-sig") as fh:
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
                apex_diameter_mm=entry.get("apex_diameter_mm"),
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


def _identifier(value: Any) -> bool:
    return isinstance(value, str) and bool(value) and value == value.strip()


class _DimensionOverflow(CatalogError):
    """Reject unreadable numbers even where ordinary mismatches are reportable."""


def _dimension(value: Any, field: str) -> None:
    # Compare before conversion, even for integers that would round down to max.
    if type(value) is int and abs(value) > float_info.max:
        raise _DimensionOverflow(f"{field}: số vượt phạm vi float")
    if type(value) not in (int, float) or not math.isfinite(value):
        raise CatalogError(f"{field}: cần số hữu hạn")
    if field in ("angle_deg", "offset_mm"):
        return
    if value < 0 or (value == 0 and field != "handle_length_mm"):
        raise CatalogError(f"{field}: kích thước không hợp lệ")


@dataclass(frozen=True)
class HandpiecePreset:
    """Sourced short/long settings, never the working lengths or depth of a drill."""

    ref: str
    kit_ref: str
    short_mm: float
    long_mm: float
    source: str

    def __post_init__(self) -> None:
        if not all(_identifier(v) for v in (self.ref, self.kit_ref, self.source)):
            raise CatalogError("Thiếu mã tay khoan, kit hoặc nguồn")
        _dimension(self.short_mm, "short_mm")
        _dimension(self.long_mm, "long_mm")
        if self.short_mm >= self.long_mm:
            raise CatalogError("Tay khoan cần short_mm < long_mm")


@dataclass(frozen=True)
class CatalogDifference:
    index: int | None
    component: str
    catalog_ref: str | None
    field: str
    saved: Any
    current: Any


@dataclass(frozen=True)
class ReviewedImplant:
    ref: str
    diameter_mm: float  # platform / occlusal
    apex_diameter_mm: float
    length_mm: float

    def matches(self, plan: Any) -> bool:
        return (self.ref, self.diameter_mm, self.length_mm) == (
            plan.catalog_ref, plan.diameter_mm, plan.length_mm
        )


@dataclass(frozen=True)
class ReviewedSleeve:
    ref: str
    dimensions: tuple[float, ...]
    lip: tuple[float, float] | None


@dataclass(frozen=True)
class CatalogReview:
    """Immutable values from the saved plan, usable only after exact comparison."""

    catalog_version: str
    differences: tuple[CatalogDifference, ...]
    implants: tuple[ReviewedImplant, ...]
    sleeves: tuple[ReviewedSleeve, ...]
    kit_ref: str | None
    handpiece: HandpiecePreset | None

    def require_match(self) -> None:
        if self.differences:
            fields = ", ".join(f"{d.component}[{d.index}].{d.field}" for d in self.differences)
            raise CatalogError(f"Không xác minh được catalog: {fields}")
        if not self.implants:
            raise CatalogError("Thiếu implant trong plan")

    def implant_for(self, plan: Any) -> ReviewedImplant:
        self.require_match()
        for item in self.implants:
            if item.matches(plan):
                return item
        raise CatalogError("Implant không khớp catalog_ref hoặc kích thước đã lưu")


_COMPONENT_FIELDS = {
    "implant": ("diameter_mm", "apex_diameter_mm", "length_mm"),
    "scanbody": ("diameter_mm", "length_mm", "offset_mm"),
    "sleeve": ("inner_diameter_mm", "outer_diameter_mm", "height_mm", "offset_mm"),
    "abutment": ("diameter_mm", "length_mm", "angle_deg"),
    "pin": ("diameter_mm", "length_mm", "handle_length_mm"),
}


def _index_catalog(catalog: dict) -> dict:
    lookup = {}
    for group in ("items", "components"):
        entries = catalog.get(group, [])
        if not isinstance(entries, list):
            raise CatalogError(f"catalog.{group} phải là danh sách")
        for item in entries:
            if not isinstance(item, dict):
                raise CatalogError("Mục catalog không hợp lệ")
            kind = item.get("component", "implant" if group == "items" else None)
            if group == "items" and kind != "implant":
                raise CatalogError("catalog.items chỉ chứa implant")
            ref = item.get("ref")
            if not _identifier(kind) or kind not in _COMPONENT_FIELDS or not _identifier(ref) or (kind, ref) in lookup:
                raise CatalogError("Loại hoặc ref catalog không hợp lệ hoặc trùng")
            lookup[kind, ref] = item
    return lookup


def _equal_dimension(old: Any, new: Any, field: str) -> bool:
    try:
        _dimension(old, field)
        _dimension(new, field)
    except _DimensionOverflow:
        raise
    except CatalogError:
        return False
    return old == new


def _compare_flange(saved: dict, current: dict, index: int, problems: list) -> tuple[float, float] | None:
    """Compare the physical flange independently from the display setting."""
    ref = saved["catalog_ref"]
    old, new = saved.get("lip"), current.get("lip")
    if old is None and new is None:
        return None
    if not isinstance(old, dict) or not isinstance(new, dict):
        problems.append(CatalogDifference(index, "sleeve", ref, "lip", old, new))
        return None
    before = len(problems)
    for name in ("diameter_mm", "height_mm"):
        a, b = old.get(name), new.get(name)
        if not _equal_dimension(a, b, name):
            problems.append(CatalogDifference(index, "sleeve", ref, "lip." + name, a, b))
    if before == len(problems):
        return old["diameter_mm"], old["height_mm"]
    return None


def review_catalog(plan: dict, catalog: dict) -> CatalogReview:
    """Compare saved components in plan order, without editing either document.

    The mm catalog has implant 'items' and optional accessory 'components' keyed
    by (component, ref). The plan uses 'components' with catalog_ref instead.
    Project schema <=10 did not persist the neck. Never infer it from a new
    catalog for downstream geometry.
    """
    if not isinstance(plan, dict) or not isinstance(catalog, dict):
        raise CatalogError("Plan và catalog phải là object")
    problems = []
    version = plan.get("catalog_version")
    if not _identifier(version) or version != catalog.get("catalog_version"):
        problems.append(CatalogDifference(None, "plan", None, "catalog_version",
                                          version, catalog.get("catalog_version")))
    if catalog.get("units") != "mm" or plan.get("units") != "mm":
        problems.append(CatalogDifference(None, "plan", None, "units", plan.get("units"), catalog.get("units")))
    schema = plan.get("schema_version")
    if type(schema) is not int or schema < 1:
        raise CatalogError("Thiếu schema_version của plan")
    lookup = _index_catalog(catalog)
    components = plan.get("components")
    if not isinstance(components, list) or not components:
        raise CatalogError("Thiếu components trong plan")
    implants, sleeves = [], []
    for i, saved in enumerate(components):
        if not isinstance(saved, dict):
            raise CatalogError(f"components[{i}] không hợp lệ")
        kind, ref = saved.get("component"), saved.get("catalog_ref")
        if not _identifier(kind) or kind not in _COMPONENT_FIELDS:
            raise CatalogError(f"components[{i}].component không hợp lệ")
        if not _identifier(ref) or (kind, ref) not in lookup:
            field = "catalog_ref" if not _identifier(ref) else "catalog_item"
            problems.append(CatalogDifference(i, kind, ref, field, ref, None))
            continue
        current = lookup[kind, ref]
        before = len(problems)
        for field in _COMPONENT_FIELDS[kind]:
            old, new = saved.get(field), current.get(field)
            if kind == "implant" and field == "diameter_mm" and schema <= 10 and field not in saved:
                # Missing neck in legacy projects is not evidence of a changed size.
                problems.append(CatalogDifference(i, kind, ref, "unverified_neck", None, new))
                continue
            if not _equal_dimension(old, new, field):
                problems.append(CatalogDifference(i, kind, ref, field, old, new))
        if kind == "sleeve":
            lip = _compare_flange(saved, current, i, problems)
        if before != len(problems):
            continue
        values = tuple(saved[f] for f in _COMPONENT_FIELDS[kind])
        if kind == "implant":
            implants.append(ReviewedImplant(ref, *values))
        elif kind == "sleeve":
            inner, outer, _, offset = values
            if inner >= outer or offset < 0 or (lip is not None and lip[0] <= outer):
                problems.append(CatalogDifference(i, kind, ref, "sleeve_geometry", values, None))
            sleeves.append(ReviewedSleeve(ref, values, lip))

    handpiece = None
    if "handpiece" in plan or "kit_ref" in plan:
        try:
            handpiece = HandpiecePreset(**plan.get("handpiece", {}))
            if handpiece.kit_ref != plan.get("kit_ref"):
                raise CatalogError("Sai kit")
        except _DimensionOverflow:
            raise
        except (TypeError, CatalogError):
            problems.append(CatalogDifference(None, "plan", None, "handpiece", plan.get("handpiece"), None))
    return CatalogReview(version, tuple(problems), tuple(implants), tuple(sleeves), plan.get("kit_ref"), handpiece)
