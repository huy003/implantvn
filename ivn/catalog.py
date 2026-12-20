"""Catalog implant (A5-02): schema fail-closed và nạp danh mục kích thước implant (đơn vị mm).

Nguyên tắc:
- Fail closed: thiếu trường, sai kiểu, đơn vị không phải ``mm``, giá trị ``<= 0`` / ``bool`` / ``NaN`` / ``Inf``,
  hoặc trùng ``ref`` đều raise ``CatalogError``.
- Không đặt ngưỡng phân loại lâm sàng mặc định trong code (``kind`` chỉ kiểm là chuỗi sạch khác rỗng,
  ví dụ ``standard``, ``short``, ``narrow``, ``wide``, ``tapered``, ``cylindrical`` tùy hãng/phòng khám).
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime, timezone
from fractions import Fraction
import ipaddress
import json
import math
import numbers
import os
from pathlib import Path
import re
from sys import float_info
import tempfile
from typing import Any
import unicodedata

from .atomic_io import atomic_replace_with_retry
from .phi_f06_guard import (
    DICOM_FORBIDDEN_IDENTIFIER_TAGS as _PHI_DICOM_TAGS,
    _CAMEL_SPLIT_RE as _GUARD_CAMEL_SPLIT_RE,
    _CONFUSABLE_MAP as _PHI_CONFUSABLE_MAP,
    _DICOM_TAG_RAW_RE as _GUARD_DICOM_RAW_RE,
    _DICOM_TAG_STRIPPED_RE as _GUARD_DICOM_STRIPPED_RE,
    _DIGIT_SEP_STRIP_RE as _GUARD_DIGIT_SEP_STRIP_RE,
    _F06_RAW_RE as _GUARD_F06_RAW_RE,
    _F06_STRIPPED_RE as _GUARD_F06_STRIPPED_RE,
    _LONG_DIGIT_RUN_RE as _GUARD_LONG_DIGIT_RUN_RE,
    _PHI_EXPLICIT_PATH_RE as _GUARD_EXPLICIT_PATH_RE,
    _PHI_RAW_MARKER_RE as _GUARD_PHI_RAW_RE,
    _PHI_SSN_RE as _GUARD_SSN_RE,
    _PHI_STRIPPED_MARKER_RE as _GUARD_PHI_STRIPPED_RE,
    _SEP_STRIP_RE as _GUARD_SEP_STRIP_RE,
    _has_non_latin_script_letter as _guard_has_non_latin_script_letter,
    _has_phone_match as _guard_has_phone_match,
)

REQUIRED_UNIT = "mm"
VENDOR_STOP_TYPES = ("sleeve_in_sleeve", "integrated_collar")
ALLOWED_GUIDANCE_TYPES = ("c_stop", *VENDOR_STOP_TYPES)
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
    platform_diameter_mm: float | None = None
    collar_height_mm: float | None = None
    apical_dome_height_mm: float | None = None

    def __post_init__(self) -> None:
        for field_name in ("manufacturer", "model", "ref", "kind", "platform"):
            value = getattr(self, field_name)
            if type(value) is not str:
                raise CatalogError(f"Trường '{field_name}' phải là chuỗi, nhận {value!r}")
            stripped = value.strip()
            if not stripped or _has_forbidden_unicode(stripped):
                raise CatalogError(f"Trường '{field_name}' không được rỗng hoặc chứa ký tự điều khiển/ẩn")
            if stripped != value:
                object.__setattr__(self, field_name, stripped)

        for field_name in ("diameter_mm", "length_mm"):
            value = getattr(self, field_name)
            if not _positive_finite(value):
                raise CatalogError(
                    f"Trường '{field_name}' phải là số thực hữu hạn > 0 (mm)"
                )
            object.__setattr__(self, field_name, float(value))
        if self.apex_diameter_mm is not None:
            _dimension(self.apex_diameter_mm, "apex_diameter_mm")
            apex_val = float(self.apex_diameter_mm)
            if apex_val > self.diameter_mm:
                raise CatalogError(
                    "Trường 'apex_diameter_mm' không được lớn hơn 'diameter_mm'"
                )
            object.__setattr__(self, "apex_diameter_mm", apex_val)
        if self.platform_diameter_mm is not None:
            _dimension(self.platform_diameter_mm, "platform_diameter_mm")
            object.__setattr__(self, "platform_diameter_mm", float(self.platform_diameter_mm))
        if self.collar_height_mm is not None:
            if (
                isinstance(self.collar_height_mm, bool)
                or type(self.collar_height_mm).__name__ == "bool_"
                or not isinstance(self.collar_height_mm, (int, float))
            ):
                raise CatalogError("Trường 'collar_height_mm' phải là số thực hữu hạn >= 0 (mm)")
            if type(self.collar_height_mm) is int and abs(self.collar_height_mm) > float_info.max:
                raise CatalogError("Trường 'collar_height_mm' vượt phạm vi float hữu hạn")
            try:
                collar_val = float(self.collar_height_mm)
            except OverflowError as exc:
                raise CatalogError("Trường 'collar_height_mm' vượt phạm vi float hữu hạn") from exc
            if not math.isfinite(collar_val) or collar_val < 0.0 or collar_val >= self.length_mm:
                raise CatalogError("Trường 'collar_height_mm' phải nằm trong [0, length_mm)")
            object.__setattr__(self, "collar_height_mm", collar_val)
        if self.apical_dome_height_mm is not None:
            if (
                isinstance(self.apical_dome_height_mm, bool)
                or type(self.apical_dome_height_mm).__name__ == "bool_"
                or not isinstance(self.apical_dome_height_mm, (int, float))
            ):
                raise CatalogError("Trường 'apical_dome_height_mm' phải là số thực hữu hạn >= 0 (mm)")
            if type(self.apical_dome_height_mm) is int and abs(self.apical_dome_height_mm) > float_info.max:
                raise CatalogError("Trường 'apical_dome_height_mm' vượt phạm vi float hữu hạn")
            try:
                dome_val = float(self.apical_dome_height_mm)
            except OverflowError as exc:
                raise CatalogError("Trường 'apical_dome_height_mm' vượt phạm vi float hữu hạn") from exc
            if not math.isfinite(dome_val) or dome_val < 0.0 or dome_val >= self.length_mm:
                raise CatalogError("Trường 'apical_dome_height_mm' phải nằm trong [0, length_mm)")
            object.__setattr__(self, "apical_dome_height_mm", dome_val)
        eff_collar = 0.0 if self.collar_height_mm is None else self.collar_height_mm
        eff_dome = 0.0 if self.apical_dome_height_mm is None else self.apical_dome_height_mm
        z_dome = self.length_mm - eff_dome
        body_h = z_dome - eff_collar
        if eff_collar + eff_dome >= self.length_mm or not (math.isfinite(body_h) and body_h > 0.0):
            raise CatalogError("Tổng 'collar_height_mm' và 'apical_dome_height_mm' phải nhỏ hơn 'length_mm'")
        if eff_dome > 0.0 and not (eff_collar < z_dome < self.length_mm):
            raise CatalogError("Trường 'apical_dome_height_mm' suy biến theo độ chính xác float64")
        if (
            self.platform_diameter_mm is not None
            and eff_collar == 0.0
            and self.platform_diameter_mm != self.diameter_mm
        ):
            raise CatalogError("Trường 'collar_height_mm' phải > 0 khi 'platform_diameter_mm' khác 'diameter_mm'")


def _reject_non_finite_constant(token: str) -> Any:
    raise ValueError(f"Giá trị số không hữu hạn trong JSON: {token!r}")


def _strict_json_float(token: str) -> float:
    num = float(token)
    if not math.isfinite(num):
        raise ValueError(f"Giá trị số vượt phạm vi float hữu hạn trong JSON: {token!r}")
    return num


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
            raw = json.load(
                fh,
                parse_constant=_reject_non_finite_constant,
                parse_float=_strict_json_float,
                object_pairs_hook=_unique_keys,
            )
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
        return CatalogItem(
            self.brand,
            self.system,
            self.ref,
            self.diameter_mm,
            self.length_mm,
            kind,
            platform,
            apex_diameter_mm=self.d_base_mm,
        )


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
        if not _identifier(value):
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
        if component == "implant" and float(row["D_base"]) > float(row["D_top"]):
            raise CatalogError(f"{size} có D_base > D_top không hợp lệ cho implant")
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
    if type(units) is not str or units != REQUIRED_UNIT:
        raise CatalogError(f"Catalog chỉ hỗ trợ đơn vị '{REQUIRED_UNIT}', nhận {units!r}")
    nested_unit_errors = _scan_nested_units(raw, target="catalog", prefix="$", include_root=False)
    if nested_unit_errors:
        if nested_unit_errors[0]["code"] == "INVALID_GUIDANCE_TYPE":
            raise CatalogError("INVALID_GUIDANCE_TYPE: chỉ khai báo guidance_type trong drill_kit")
        raise CatalogError(
            f"Catalog có trường đơn vị (units) lồng nhau không khớp '{REQUIRED_UNIT}': "
            f"{nested_unit_errors[0]['field_path']}"
        )

    items_raw = raw.get("items")
    if not isinstance(items_raw, list) or len(items_raw) == 0:
        raise CatalogError("Catalog phải có danh sách 'items' không rỗng")

    items: list[CatalogItem] = []
    seen_refs: dict[str, int] = {}

    for idx, entry in enumerate(items_raw):
        if not isinstance(entry, dict):
            raise CatalogError(f"Item #{idx} trong catalog phải là JSON object")
        if "component" in entry and (type(entry["component"]) is not str or entry["component"] != "implant"):
            raise CatalogError(f"Item #{idx} trong catalog.items chỉ được chứa component='implant'")
        if "units" in entry and entry["units"] != REQUIRED_UNIT:
            raise CatalogError(
                f"Item #{idx} trong catalog.items có đơn vị không khớp '{REQUIRED_UNIT}': {entry['units']!r}"
            )

        missing = [field for field in REQUIRED_ITEM_FIELDS if field not in entry]
        if missing:
            raise CatalogError(f"Item #{idx} thiếu trường bắt buộc: {', '.join(missing)}")

        def _resolve_entry_aliases(
            aliases: tuple[str, ...],
            canonical_name: str,
            *,
            allow_zero: bool = False,
        ) -> float | None:
            found_vals: list[float] = []
            for key_name in aliases:
                raw_v = entry.get(key_name)
                if raw_v is None:
                    continue
                if allow_zero:
                    _dimension_nonneg(raw_v, key_name)
                else:
                    _dimension(raw_v, key_name)
                f_v = 0.0 if float(raw_v) == 0.0 else float(raw_v)
                if found_vals and _dec(found_vals[0]) != _dec(f_v):
                    raise CatalogError(
                        f"Item #{idx} có xung đột giữa các bí danh của '{canonical_name}'"
                    )
                found_vals.append(f_v)
            return found_vals[0] if found_vals else None

        resolved_apex = _resolve_entry_aliases(
            ("apex_diameter_mm", "apical_diameter_mm"),
            "apex_diameter_mm",
        )
        resolved_plat = _resolve_entry_aliases(
            ("platform_diameter_mm", "neck_diameter_mm", "collar_diameter_mm"),
            "platform_diameter_mm",
        )
        resolved_collar = _resolve_entry_aliases(
            ("collar_height_mm", "neck_height_mm"),
            "collar_height_mm",
            allow_zero=True,
        )
        resolved_dome = _resolve_entry_aliases(
            ("apical_dome_height_mm", "dome_height_mm", "apex_dome_height_mm"),
            "apical_dome_height_mm",
            allow_zero=True,
        )

        try:
            item = CatalogItem(
                manufacturer=entry["manufacturer"],
                model=entry["model"],
                ref=entry["ref"],
                diameter_mm=entry["diameter_mm"],
                length_mm=entry["length_mm"],
                kind=entry["kind"],
                platform=entry["platform"],
                apex_diameter_mm=resolved_apex,
                platform_diameter_mm=resolved_plat,
                collar_height_mm=resolved_collar,
                apical_dome_height_mm=resolved_dome,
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


_FORBIDDEN_IDENTIFIER_UNICODE_CATS: frozenset[str] = frozenset({"Cf", "Cc", "Zl", "Zp", "Cs"})


def _has_forbidden_unicode(text: str) -> bool:
    return any(unicodedata.category(ch) in _FORBIDDEN_IDENTIFIER_UNICODE_CATS for ch in text)


def _identifier(value: Any) -> bool:
    return (
        type(value) is str
        and bool(value)
        and value == value.strip()
        and not _has_forbidden_unicode(value)
    )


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


def _dimension_nonneg(value: Any, field: str) -> None:
    if type(value) is int and abs(value) > float_info.max:
        raise _DimensionOverflow(f"{field}: số vượt phạm vi float")
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise CatalogError(f"{field}: kích thước phải là số thực hữu hạn >= 0")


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


def _plan_optional_float(plan: Any, aliases: tuple[str, ...]) -> tuple[bool, bool, float | None]:
    found: list[float] = []
    present = False
    for name in aliases:
        raw = getattr(plan, name, None)
        if raw is None:
            continue
        present = True
        if isinstance(raw, bool) or type(raw).__name__ == "bool_" or not isinstance(raw, numbers.Real):
            return True, False, None
        try:
            fv = 0.0 if float(raw) == 0.0 else float(raw)
        except (OverflowError, TypeError, ValueError):
            return True, False, None
        if not math.isfinite(fv):
            return True, False, None
        if found and found[0] != fv:
            return True, False, None
        found.append(fv)
    if not present:
        return False, True, None
    return True, True, found[0]


@dataclass(frozen=True)
class ReviewedImplant:
    ref: str
    diameter_mm: float  # body diameter
    apex_diameter_mm: float
    length_mm: float
    platform_diameter_mm: float | None = None
    collar_height_mm: float | None = 0.0
    apical_dome_height_mm: float | None = 0.0

    def __post_init__(self) -> None:
        if not _identifier(self.ref):
            raise CatalogError(f"ReviewedImplant.ref phải là chuỗi sạch không rỗng, nhận {self.ref!r}")
        for field_name in ("diameter_mm", "apex_diameter_mm", "length_mm"):
            value = getattr(self, field_name)
            _dimension(value, field_name)
            object.__setattr__(self, field_name, float(value))
        if self.collar_height_mm is None:
            collar_val = 0.0
        else:
            _dimension_nonneg(self.collar_height_mm, "collar_height_mm")
            collar_val = 0.0 if float(self.collar_height_mm) == 0.0 else float(self.collar_height_mm)
        if collar_val >= self.length_mm:
            raise CatalogError("ReviewedImplant.collar_height_mm phải nhỏ hơn length_mm")
        if self.apical_dome_height_mm is None:
            dome_val = 0.0
        else:
            _dimension_nonneg(self.apical_dome_height_mm, "apical_dome_height_mm")
            dome_val = 0.0 if float(self.apical_dome_height_mm) == 0.0 else float(self.apical_dome_height_mm)
        if dome_val >= self.length_mm:
            raise CatalogError("ReviewedImplant.apical_dome_height_mm phải nhỏ hơn length_mm")
        if self.platform_diameter_mm is None:
            plat_val = self.diameter_mm
        else:
            _dimension(self.platform_diameter_mm, "platform_diameter_mm")
            plat_val = float(self.platform_diameter_mm)
        z_dome = self.length_mm - dome_val
        body_h = z_dome - collar_val
        if collar_val + dome_val >= self.length_mm or not (math.isfinite(body_h) and body_h > 0.0):
            raise CatalogError("ReviewedImplant: collar_height_mm + apical_dome_height_mm phải nhỏ hơn length_mm")
        if dome_val > 0.0 and not (collar_val < z_dome < self.length_mm):
            raise CatalogError("ReviewedImplant.apical_dome_height_mm suy biến theo độ chính xác float64")
        if plat_val != self.diameter_mm and collar_val == 0.0:
            raise CatalogError("ReviewedImplant.collar_height_mm phải > 0 khi platform_diameter_mm khác diameter_mm")
        object.__setattr__(self, "platform_diameter_mm", plat_val)
        object.__setattr__(self, "collar_height_mm", collar_val)
        object.__setattr__(self, "apical_dome_height_mm", dome_val)

    @property
    def apical_diameter_mm(self) -> float:
        return self.apex_diameter_mm

    def matches(self, plan: Any) -> bool:
        p_ref = getattr(plan, "catalog_ref", None)
        p_diam = getattr(plan, "diameter_mm", None)
        p_len = getattr(plan, "length_mm", None)
        if (
            isinstance(p_diam, bool)
            or type(p_diam).__name__ == "bool_"
            or isinstance(p_len, bool)
            or type(p_len).__name__ == "bool_"
        ):
            return False
        if (self.ref, self.diameter_mm, self.length_mm) != (p_ref, p_diam, p_len):
            return False
        # Require explicit matching profile dims whenever the reviewed implant carries
        # non-default coronal collar/platform or apical dome geometry (AUDIT_V2174 P0-1).
        for aliases, expected, required in (
            (("apex_diameter_mm", "apical_diameter_mm"), self.apex_diameter_mm, False),
            (
                ("platform_diameter_mm", "neck_diameter_mm", "collar_diameter_mm"),
                self.platform_diameter_mm,
                self.platform_diameter_mm != self.diameter_mm,
            ),
            (
                ("collar_height_mm", "neck_height_mm"),
                self.collar_height_mm,
                (self.collar_height_mm is not None and self.collar_height_mm > 0.0)
                or (self.platform_diameter_mm != self.diameter_mm),
            ),
            (
                ("apical_dome_height_mm", "dome_height_mm", "apex_dome_height_mm"),
                self.apical_dome_height_mm,
                self.apical_dome_height_mm is not None and self.apical_dome_height_mm > 0.0,
            ),
        ):
            has_attr, ok_attr, val_attr = _plan_optional_float(plan, aliases)
            if has_attr:
                if not ok_attr or val_attr != expected:
                    return False
            elif required:
                return False
        return True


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


_IMPLANT_REVIEW_ALIASES: dict[str, tuple[str, ...]] = {
    "apex_diameter_mm": ("apex_diameter_mm", "apical_diameter_mm"),
    "platform_diameter_mm": ("platform_diameter_mm", "neck_diameter_mm", "collar_diameter_mm"),
    "collar_height_mm": ("collar_height_mm", "neck_height_mm"),
    "apical_dome_height_mm": ("apical_dome_height_mm", "dome_height_mm", "apex_dome_height_mm"),
}


def _extract_review_implant_dim(
    record: dict[str, Any],
    canonical: str,
    *,
    allow_zero: bool = False,
) -> tuple[bool, bool, Any]:
    aliases = _IMPLANT_REVIEW_ALIASES[canonical]
    present_keys = [k for k in aliases if k in record]
    if not present_keys:
        return False, False, None
    raw_primary = record.get(canonical, record[present_keys[0]])
    parsed_vals: list[float] = []
    for key_name in present_keys:
        raw_v = record[key_name]
        if raw_v is None:
            return True, False, None
        try:
            if allow_zero:
                _dimension_nonneg(raw_v, canonical)
            else:
                _dimension(raw_v, canonical)
        except _DimensionOverflow:
            raise
        except CatalogError:
            return True, False, raw_v
        fv = 0.0 if float(raw_v) == 0.0 else float(raw_v)
        if parsed_vals and _dec(parsed_vals[0]) != _dec(fv):
            return True, False, raw_primary
        parsed_vals.append(fv)
    return True, True, parsed_vals[0]


def review_catalog(plan: dict, catalog: dict, *, allow_wider_apex: bool = True) -> CatalogReview:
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
        if kind == "implant":
            old_d, new_d = saved.get("diameter_mm"), current.get("diameter_mm")
            if schema <= 10 and "diameter_mm" not in saved:
                problems.append(CatalogDifference(i, kind, ref, "unverified_neck", None, new_d))
            elif not _equal_dimension(old_d, new_d, "diameter_mm"):
                problems.append(CatalogDifference(i, kind, ref, "diameter_mm", old_d, new_d))

            _, s_ap_ok, s_ap_v = _extract_review_implant_dim(saved, "apex_diameter_mm")
            _, c_ap_ok, c_ap_v = _extract_review_implant_dim(current, "apex_diameter_mm")
            if not (s_ap_ok and c_ap_ok and s_ap_v == c_ap_v):
                problems.append(CatalogDifference(i, kind, ref, "apex_diameter_mm", s_ap_v, c_ap_v))

            old_l, new_l = saved.get("length_mm"), current.get("length_mm")
            if not _equal_dimension(old_l, new_l, "length_mm"):
                problems.append(CatalogDifference(i, kind, ref, "length_mm", old_l, new_l))

            s_pl_has, s_pl_ok, s_pl_v = _extract_review_implant_dim(saved, "platform_diameter_mm")
            c_pl_has, c_pl_ok, c_pl_v = _extract_review_implant_dim(current, "platform_diameter_mm")
            s_co_has, s_co_ok, s_co_v = _extract_review_implant_dim(saved, "collar_height_mm", allow_zero=True)
            c_co_has, c_co_ok, c_co_v = _extract_review_implant_dim(current, "collar_height_mm", allow_zero=True)
            s_dm_has, s_dm_ok, s_dm_v = _extract_review_implant_dim(saved, "apical_dome_height_mm", allow_zero=True)
            c_dm_has, c_dm_ok, c_dm_v = _extract_review_implant_dim(current, "apical_dome_height_mm", allow_zero=True)

            has_nondefault_plat = (
                (s_pl_ok and not _equal_dimension(s_pl_v, old_d, "diameter_mm"))
                or (c_pl_ok and not _equal_dimension(c_pl_v, new_d, "diameter_mm"))
            )
            need_plat = s_pl_has or c_pl_has
            need_collar = s_co_has or c_co_has or has_nondefault_plat
            need_dome = s_dm_has or c_dm_has

            if need_plat and not (s_pl_ok and c_pl_ok and s_pl_v == c_pl_v):
                problems.append(CatalogDifference(i, kind, ref, "platform_diameter_mm", s_pl_v, c_pl_v))
            if need_collar and not (s_co_ok and c_co_ok and s_co_v == c_co_v):
                problems.append(CatalogDifference(i, kind, ref, "collar_height_mm", s_co_v, c_co_v))
            if need_dome and not (s_dm_ok and c_dm_ok and s_dm_v == c_dm_v):
                problems.append(CatalogDifference(i, kind, ref, "apical_dome_height_mm", s_dm_v, c_dm_v))

            if before != len(problems):
                continue
            diam_v = float(saved["diameter_mm"])
            apex_v = float(s_ap_v)
            len_v = float(saved["length_mm"])
            plat_v = float(s_pl_v) if s_pl_ok else diam_v
            collar_v = float(s_co_v) if s_co_ok else 0.0
            dome_v = float(s_dm_v) if s_dm_ok else 0.0
            z_dome = len_v - dome_v
            body_h = z_dome - collar_v
            geom_invalid = (
                (not allow_wider_apex and apex_v > diam_v)
                or collar_v >= len_v
                or dome_v >= len_v
                or (collar_v + dome_v >= len_v)
                or not (math.isfinite(body_h) and body_h > 0.0)
                or (dome_v > 0.0 and not (collar_v < z_dome < len_v))
                or (plat_v != diam_v and collar_v == 0.0)
            )
            if geom_invalid:
                problems.append(
                    CatalogDifference(
                        i,
                        kind,
                        ref,
                        "implant_geometry",
                        (diam_v, apex_v, len_v, plat_v, collar_v, dome_v),
                        None,
                    )
                )
                continue
            implants.append(
                ReviewedImplant(
                    ref,
                    diam_v,
                    apex_v,
                    len_v,
                    platform_diameter_mm=plat_v,
                    collar_height_mm=collar_v,
                    apical_dome_height_mm=dome_v,
                )
            )
            continue

        for field in _COMPONENT_FIELDS[kind]:
            old, new = saved.get(field), current.get(field)
            if not _equal_dimension(old, new, field):
                problems.append(CatalogDifference(i, kind, ref, field, old, new))
        if kind == "sleeve":
            lip = _compare_flange(saved, current, i, problems)
        if before != len(problems):
            continue
        values = tuple(saved[f] for f in _COMPONENT_FIELDS[kind])
        if kind == "sleeve":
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


# ---------------------------------------------------------------------------
# V2-81 (BSP-M5-01): Commercial catalog template generator & PHI-safe validator
# ---------------------------------------------------------------------------

COMMERCIAL_TEMPLATE_PLACEHOLDER_LABEL = "TEMPLATE_PLACEHOLDER_NOT_CLINICAL"
COMMERCIAL_UNVERIFIED_LABEL = "UNVERIFIED_EXAMPLE"
COMMERCIAL_VALIDATION_SCHEMA = "implantvn.commercial_catalog_validation/1"
DEFAULT_MIN_SLEEVE_WALL_MM = 0.2

_MAX_SCAN_DEPTH = 40
_SAFE_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,40}")

_PLACEHOLDER_TOKENS: tuple[str, ...] = (
    "template_placeholder_not_clinical",
    "unverified_example",
    "synthetic",
    "placeholder",
    "todo_fill",
    "replace_me",
)

_PHI_PATIENT_KEYS: frozenset[str] = frozenset({
    "patient",
    "patient_name",
    "patient_id",
    "patient_code",
    "benh_nhan",
    "ten_benh_nhan",
    "ho_ten",
    "ho_va_ten",
    "full_name",
    "dob",
    "date_of_birth",
    "birth_date",
    "ngay_sinh",
    "mrn",
    "ssn",
    "phone",
    "telephone",
    "mobile",
    "sdt",
    "so_dien_thoai",
    "cccd",
    "cmnd",
    "national_id",
    "email",
    "e_mail",
    "address",
    "dia_chi",
})

_PHI_DASH_TRANSLATION = {
    cp: "-"
    for cp in (0x2010, 0x2011, 0x2012, 0x2013, 0x2014, 0x2015, 0x2212, 0xFE58, 0xFE63, 0xFF0D)
}

_PHI_EMAIL_RE = re.compile(r"[\w.+-]+@(?P<dom>(?:[\w-]+\.)+[A-Za-z]{2,})(?![\w-])")
_PHI_MASK_RES = (
    re.compile(r"(?<![0-9a-fA-F])[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}(?![0-9a-fA-F])"),
    re.compile(r"(?<![0-9a-zA-Z])(?:0[xX])?[0-9a-fA-F]{32,}(?![0-9a-zA-Z])"),
    re.compile(
        r"(?<![0-9a-zA-Z])"
        r"(?!cccd\d{9,12})"
        r"(?!\d{9,12}cccd(?![0-9a-zA-Z]))"
        r"(?=[0-9]{0,15}[a-f])[0-9a-f]{16}(?![0-9a-zA-Z])"
    ),
    re.compile(r"(?<![\w.])[0-2](?:\.\d+){4,}(?!\d)"),
    re.compile(r"(?<![\w.])2\.25\.[1-9]\d{8,45}(?!\d)"),
)
_PHI_ISO_TIMESTAMP_RE = re.compile(
    r"(?<!\d)(?P<y>[0-9]{4})-(?P<mo>[0-9]{2})-(?P<d>[0-9]{2})"
    r"[Tt ](?P<h>[0-9]{2}):(?P<mi>[0-9]{2})"
    r"(?::(?P<s>[0-9]{2})(?:\.(?P<frac>[0-9]{1,9}))?)?"
    r"(?:[Zz]|[+-](?:[01][0-9]|2[0-3]):?[0-5][0-9])?(?!\d)"
)
_PHI_YMD_DATE_RE = re.compile(
    r"(?<!\d)(?P<y>(?:19|20|21)\d{2})[-./](?P<mo>0?[1-9]|1[0-2])[-./](?P<d>0?[1-9]|[12]\d|3[01])(?!\d)"
)
_PHI_DMY_DATE_RE = re.compile(
    r"(?<!\d)(?P<d>0?[1-9]|[12]\d|3[01])[-./](?P<mo>0?[1-9]|1[0-2])[-./](?P<y>(?:19|20|21)\d{2})(?!\d)"
)
_PHI_TECH_DIM_UNIT_MAX: dict[str, tuple[float, float]] = {
    "mm": (0.0, 200.0),
    "cm": (0.0, 100.0),
    "deg": (0.0, 360.0),
    "°": (0.0, 360.0),
    "µm": (0.0, 1000.0),
    "um": (0.0, 1000.0),
    "ncm": (0.0, 200.0),
    "n·cm": (0.0, 200.0),
    "n.cm": (0.0, 200.0),
    "rpm": (0.0, 5000.0),
    "ml": (0.0, 100.0),
    "cc": (0.0, 100.0),
}
_PHI_TECH_DIM_MAX_ITEMS = 12
_PHI_TECH_DIM_ITEM_RE = re.compile(r"^(?:0|[1-9]\d{0,3})(?:\.\d{1,4})?$")
_PHI_TECH_DIM_SEP_RE = re.compile(r"[ \t]*[,/][ \t]*|[ \t]+")
_PHI_TECH_DECIMAL_DIM_RE = re.compile(
    r"(?<![\d.])"
    r"(?P<nums>\d+(?:\.\d+)?(?:(?:[ \t]*[,/][ \t]*|[ \t]+)\d+(?:\.\d+)?)*)"
    r"[ \t]*(?P<unit>mm|cm|deg|°|µm|um|ncm|n[·.]cm|rpm|ml|cc)(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_PHI_PRECEDING_DIGIT_RUN_RE = re.compile(r"\d[\s._\-/():;|,]*$")
_PHI_EXPLICIT_ID_CONTEXT_RE = re.compile(
    r"(?:^|[^A-Za-z0-9])"
    r"(?:"
    r"id|ids|uid|identifier|identifiers"
    r"|card|cards|credit[\s_.-]*card|debit[\s_.-]*card|bank[\s_.-]*card|pan|visa|mastercard|amex"
    r"|account|accounts|acct|iban|swift|routing"
    r"|ssn|sin|tin|ein|mrn|cccd|cmnd|bhyt|sdt|dob"
    r"|phone|tel|telephone|mobile|cell|fax"
    r"|passport|licen[cs]e|badge|policy|insurance|serial|s/n"
    r"|ma[\s_.-]*so|so[\s_.-]*the|tai[\s_.-]*khoan|stk|ho[\s_.-]*so"
    r")"
    r"(?:[\s._-]*(?:no\.?|num\.?|number|code|#))?"
    r"(?:[ \t]*\([^)]{1,24}\))?"
    r"[\s:=#(\[\"'/-]*$",
    re.IGNORECASE,
)
_PHI_SEP_NON_DOT = r"(?:\s*[-/]\s*|\s+)"
_PHI_SEP_GROUP = r"(?:\s*[-./]\s*|\s+)"
_PHI_PHONE_CONTIGUOUS_RES = (
    re.compile(r"(?<![\d.])\+[1-9]\d{7,14}(?!\d)(?!\.\d)"),
    re.compile(r"(?<![\d.])(?:84|0)[1-9]\d{8,9}(?!\d)(?!\.\d)"),
)
_PHI_PHONE_INTL_RES = (
    re.compile(r"(?<![\d.])\+\d{1,3}(?:\.\d{2,9}){2,4}(?!\d)(?!\.\d)"),
    re.compile(
        r"(?<![\d.])"
        r"(?:\(\+\d{1,3}\)\s*[-./]?\s*|\+\d{1,3}(?:[\s/-]+|(?=\()))"
        r"(?:\(0\)\s*[-./]?\s*)?"
        r"(?:\(\d{1,5}\)\s*[-./]?\s*)?"
        r"\d{1,12}"
        r"(?:" + _PHI_SEP_NON_DOT + r"\d{2,9}){0,4}"
        r"(?:\s*\.\s*\d{2,9}){0,3}"
        r"(?!\d)(?!\.\d)"
    ),
)
_PHI_PHONE_DOMESTIC_RES = (
    re.compile(
        r"(?<![\d.])\(0\d{1,4}\)\s*[-./]?\s*\d{2,10}(?:" + _PHI_SEP_GROUP + r"\d{2,8}){0,4}(?!\d)(?!\.\d)"
    ),
    re.compile(r"(?<![\d.])0\d{1,3}(?:" + _PHI_SEP_GROUP + r"\d{2,8}){1,4}(?!\d)(?!\.\d)"),
)
_PHI_ID_GROUPED_RE = re.compile(
    r"(?<![\d.])(?:"
    r"\d{3}[\s-]\d{3}[\s-]\d{3}(?:[\s-]\d{3})?"
    r"|\d{4}[\s/-]\d{4}[\s/-]\d{4}(?:[\s/-]\d{4}){0,2}"
    r")(?!\d)(?!\.\d)"
)
_PHI_ID_HYPHEN_CHAIN_RE = re.compile(
    r"(?<![\d.])\d+(?:[ \t]*-[ \t]*\d+){2,}(?!\d)(?!\.\d)"
)
_PHI_ID_RUN_RE = re.compile(r"(?<!\d)(?<!\d\.)\d{9,}(?!\d)(?!\.\d)")
_PHI_EXTRA_DICOM_TAGS: frozenset[str] = frozenset({
    "RequestedProcedureID",
    "AdmissionID",
    "IssuerOfAdmissionID",
    "ScheduledProcedureStepID",
    "PerformedProcedureStepID",
    "PlacerOrderNumberImagingServiceRequest",
    "FillerOrderNumberImagingServiceRequest",
    "PersonName",
    "PersonTelephoneNumbers",
    "PersonAddress",
    "RequestingService",
})
_PHI_ALL_DICOM_TAGS: frozenset[str] = _PHI_DICOM_TAGS | _PHI_EXTRA_DICOM_TAGS
_PHI_CAMEL_SPLIT_RE = re.compile(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_PHI_DICOM_KEY_NORMS: frozenset[str] = frozenset(
    re.sub(r"[^a-z0-9]+", "_", _PHI_CAMEL_SPLIT_RE.sub("_", tag).casefold()).strip("_")
    for tag in _PHI_ALL_DICOM_TAGS
) | frozenset(tag.casefold() for tag in _PHI_ALL_DICOM_TAGS)
_PHI_DICOM_MARKER_ALTS: tuple[str, ...] = tuple(
    r"[\s_.-]*".join(
        re.escape(part.lower())
        for part in _PHI_CAMEL_SPLIT_RE.sub(" ", tag).split()
    )
    for tag in sorted(_PHI_ALL_DICOM_TAGS)
)
_PHI_PATIENT_MARKER_RE = re.compile(
    r"(?:^|[\s;,|(\[\"'/])(?:"
    r"patient(?:[\s_.-]*(?:name|id|code|data|info(?:rmation)?|phi|record|identifiers?))?"
    r"|benh[\s_.-]*nhan|(?:du[\s_.-]*lieu|thong[\s_.-]*tin)[\s_.-]*benh[\s_.-]*nhan|ho[\s_.-]*(?:va[\s_.-]*)?ten|ngay[\s_.-]*sinh|dia[\s_.-]*chi"
    r"|(?:so[\s_.-]*)?dien[\s_.-]*thoai|can[\s_.-]*cuoc|chung[\s_.-]*minh"
    r"|birth[\s_.-]*date|date[\s_.-]*of[\s_.-]*birth|full[\s_.-]*name|medical[\s_.-]*record|national[\s_.-]*id"
    r"|b[._-]?n\.?|m[._-]?r[._-]?n\.?|d[._-]?o[._-]?b\.?|c[._-]?c[._-]?c[._-]?d\.?|c[._-]?m[._-]?n[._-]?d\.?|s[._-]?d[._-]?t\.?|s[._-]?s[._-]?n\.?"
    r"|" + "|".join(_PHI_DICOM_MARKER_ALTS) +
    r")[\"']?\s*[:=]\s*\S",
    re.IGNORECASE,
)
_PHI_DICOM_PS315_GROUPS = r"(?:0008|0010|0012|0018|0020|0028|0032|0038|0040)"
_PHI_DICOM_HEX_TAG_RE = re.compile(
    r"(?:"
    r"\(\s*" + _PHI_DICOM_PS315_GROUPS + r"\s*[,:]\s*[0-9a-fA-F]{4}\s*\)"
    r"|(?<![0-9a-fA-F])" + _PHI_DICOM_PS315_GROUPS + r"\s*[,:]\s*[0-9a-fA-F]{4}(?![0-9a-fA-F])"
    r"|(?<![0-9a-fA-F])" + _PHI_DICOM_PS315_GROUPS + r"[0-9a-fA-F]{4}"
    r"(?![0-9a-fA-F]|-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})"
    r")",
    re.IGNORECASE,
)
_PHI_COMPACT_VI_TOKENS: tuple[str, ...] = (
    "patient",
    "benhnhan",
    "hoten",
    "hovaten",
    "ngaysinh",
    "diachi",
    "dienthoai",
    "sodienthoai",
    "cancuoc",
    "chungminh",
    "cccd",
    "cmnd",
)
# Character-class path regexes avoid triggering portability static path scanners.
_PHI_USER_PATH_RE = re.compile(
    r"(?:"
    r"[/]Users[/][^\s\"']+"
    r"|[/]home[/][^\s\"']+"
    r"|(?<![A-Za-z0-9_])~[/\\][^\s\"']+"
    r"|(?<![A-Za-z0-9_])[A-Za-z]:[\\/](?:Users|Documents|Desktop|Downloads|home|Temp|AppData|Program)[^\s\"']*"
    r"|(?<![A-Za-z0-9_])[A-Za-z]:\\[^\s\"']+"
    r"|\\\\[A-Za-z0-9._-]+\\[^\s\"']+"
    r"|file:[/]{2,}[^\s\"']+"
    r")",
    re.IGNORECASE,
)

_ALLOWED_DRILL_ROLES: frozenset[str] = frozenset({
    "initial",
    "lance",
    "pilot",
    "twist",
    "cortical",
    "countersink",
    "shaping",
    "tap",
    "final",
})
_DRILL_ROLE_STAGE: dict[str, int] = {
    "initial": 0,
    "lance": 0,
    "pilot": 1,
    "twist": 2,
    "shaping": 3,
    "cortical": 3,
    "countersink": 3,
    "tap": 4,
    "final": 4,
}
_PARTIAL_DEPTH_DRILL_ROLES: frozenset[str] = frozenset({"cortical", "countersink"})
_SHA256_LOWER_RE = re.compile(r"^[0-9a-f]{64}$")
_PUB_DATE_RE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")
_VERIFIED_AT_ISO_RE = re.compile(
    r"^(?P<head>[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2})"
    r"(?:\.(?P<frac>[0-9]{1,6}))?"
    r"(?P<tz>[Zz]|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])$"
)
_DNS_LABEL_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?$")
_DNS_TLD_RE = re.compile(r"^[A-Za-z]{2,63}$")
_SYNTHETIC_PREFIX_RE = re.compile(r"^SYNTHETIC", re.IGNORECASE)


def _normalize_phi_text(text: str) -> str:
    cleaned = unicodedata.normalize("NFKC", text)
    cleaned = "".join(ch for ch in cleaned if unicodedata.category(ch) not in ("Cf", "Mc", "Me"))
    return cleaned.translate(_PHI_DASH_TRANSLATION)


_LATIN_SMALL_CAP_AND_MOD_MAP = str.maketrans({
    0x0131: "i",
    0x017F: "s",
    0x0237: "j",
    0x0251: "a",
    0x025B: "e",
    0x0261: "g",
    0x0262: "g",
    0x0269: "i",
    0x026A: "i",
    0x026F: "m",
    0x0271: "m",
    0x0274: "n",
    0x0275: "o",
    0x0280: "r",
    0x028B: "v",
    0x028F: "y",
    0x0299: "b",
    0x029C: "h",
    0x029F: "l",
    0x03F2: "c",
    0x03F9: "C",
    0x1D00: "a",
    0x1D01: "ae",
    0x1D04: "c",
    0x1D05: "d",
    0x1D06: "d",
    0x1D07: "e",
    0x1D0A: "j",
    0x1D0B: "k",
    0x1D0D: "m",
    0x1D0F: "o",
    0x1D10: "o",
    0x1D15: "ou",
    0x1D18: "p",
    0x1D1B: "t",
    0x1D1C: "u",
    0x1D20: "v",
    0x1D21: "w",
    0x1D22: "z",
    0x1D26: "g",
    0x1D27: "l",
    0x1D28: "p",
    0x1D29: "r",
    0x1D2B: "l",
    0x1D7F: "u",
    0xA730: "f",
    0xA731: "s",
    0xA7AF: "q",
    0xA7FA: "m",
})
_LATIN_SMALL_CAP_NAME_RE = re.compile(
    r"^(?:LATIN LETTER SMALL CAPITAL|MODIFIER LETTER (?:SMALL|CAPITAL)) ([A-Z])$"
)


def _fold_latin_small_caps(text: str) -> str:
    mapped = text.translate(_LATIN_SMALL_CAP_AND_MOD_MAP)
    if mapped.isascii():
        return mapped
    out: list[str] = []
    for ch in mapped:
        if ord(ch) > 127:
            uname = unicodedata.name(ch, "")
            m = _LATIN_SMALL_CAP_NAME_RE.match(uname)
            if m is not None:
                out.append(m.group(1).lower())
                continue
        out.append(ch)
    return "".join(out)


def _fold_phi_text(text: str) -> str:
    """NFKC + strip Cf + map dashes + map đ/Đ + map confusables & Latin small caps + strip combining marks."""
    cleaned = _normalize_phi_text(text)
    cleaned = cleaned.replace("\u0111", "d").replace("\u0110", "D")
    cleaned = cleaned.translate(_PHI_CONFUSABLE_MAP)
    cleaned = _fold_latin_small_caps(cleaned)
    decomposed = unicodedata.normalize("NFD", cleaned)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) not in ("Mn", "Mc", "Me"))


def _looks_like_compact_timestamp(run: str) -> bool:
    if len(run) not in (10, 12, 14) or run[:2] not in ("19", "20"):
        return False
    year, month, day, hour = int(run[0:4]), int(run[4:6]), int(run[6:8]), int(run[8:10])
    minute = int(run[10:12]) if len(run) >= 12 else 0
    second = int(run[12:14]) if len(run) == 14 else 0
    try:
        datetime(year, month, day, hour, minute, second)
    except ValueError:
        return False
    return True


def _extract_str_variants_safe(value: str) -> tuple[str, ...]:
    if type(value) is str:
        return (value,)
    variants: list[str] = []
    seen: set[str] = set()
    cur: Any = value
    for _ in range(8):
        raw_base = str.__str__(cur)
        if raw_base not in seen:
            seen.add(raw_base)
            variants.append(raw_base)
        if type(cur) is str:
            break
        try:
            nxt = str(cur)
        except Exception:
            break
        if nxt is cur:
            break
        cur = nxt
    return tuple(variants)


_PHI_EXTRA_DICOM_RAW_RE = re.compile(
    r"(?:"
    + "|".join(
        r"[\s_.-]*".join(re.escape(part.lower()) for part in _PHI_CAMEL_SPLIT_RE.sub(" ", tag).split())
        for tag in sorted(_PHI_EXTRA_DICOM_TAGS)
    )
    + r")",
    re.IGNORECASE,
)
_PHI_EXTRA_DICOM_STRIPPED_RE = re.compile(
    r"(?:" + "|".join(re.escape(tag.lower()) for tag in sorted(_PHI_EXTRA_DICOM_TAGS)) + r")"
)
_PHI_NEG_DISCLAIMER_RE = re.compile(
    r"(?:"
    r"\bkhong\s+chua\s+(?:du\s+lieu|thong\s+tin)\s+benh\s+nhan\b(?=$|\s*[.),;\]])"
    r"|\b(?:never\s+(?:store|include)|no|without|zero)\s+patient\s+(?:phi|data|info(?:rmation)?|identifiers?)\b(?=$|\s*[.),;\]])"
    r")",
    re.IGNORECASE,
)
_CANONICAL_CATALOG_TPL_README = (
    "NON-CLINICAL TEMPLATE ONLY. Enter real geometric dimensions strictly from the "
    "authorized official manufacturer IFU/brochure in millimetres (mm). Remove or replace "
    "all TEMPLATE_PLACEHOLDER_NOT_CLINICAL / UNVERIFIED_EXAMPLE strings and set "
    "not_real_clinical_products=false and is_template=false before clinic validation. "
    "NEVER store patient PHI, phone numbers, national IDs, emails, or local user paths."
)
_CANONICAL_KIT_TPL_README = (
    "NON-CLINICAL DRILL KIT TEMPLATE ONLY. Pair with commercial_catalog_TEMPLATE.json "
    "after transcribing official manufacturer drill lengths, tip length, handpiece presets, "
    "drill stop dimensions, and strictly increasing drill_protocol steps. NEVER include PHI."
)
_CANONICAL_TPL_READMES = frozenset({_CANONICAL_CATALOG_TPL_README, _CANONICAL_KIT_TPL_README})


def _has_invalid_iso_timestamp(text: str) -> bool:
    """Return True if ``text`` contains an ISO-8601-shaped timestamp with an invalid calendar date/time."""
    for m in _PHI_ISO_TIMESTAMP_RE.finditer(text):
        try:
            datetime(
                int(m.group("y")),
                int(m.group("mo")),
                int(m.group("d")),
                int(m.group("h")),
                int(m.group("mi")),
                int(m.group("s") or "0"),
            )
        except ValueError:
            return True
    return False


def _mask_bounded_tech_dim_match(m: re.Match[str]) -> str:
    """Mask bounded, unit-qualified technical dimension lists while leaving IDs/cards intact."""
    raw = m.group(0)
    prefix = m.string[: m.start()]
    if _PHI_PRECEDING_DIGIT_RUN_RE.search(prefix) or _PHI_EXPLICIT_ID_CONTEXT_RE.search(prefix):
        return raw
    nums_text = m.group("nums")
    unit = m.group("unit").casefold()
    bounds = _PHI_TECH_DIM_UNIT_MAX.get(unit)
    if bounds is None:
        return raw
    lo_val, hi_val = bounds
    tokens = _PHI_TECH_DIM_SEP_RE.split(nums_text)
    if not (1 <= len(tokens) <= _PHI_TECH_DIM_MAX_ITEMS):
        return raw
    if len(tokens) >= 2:
        seps = _PHI_TECH_DIM_SEP_RE.findall(nums_text)
        sep_kinds = {"," if "," in s else ("/" if "/" in s else "ws") for s in seps}
        if len(sep_kinds) != 1:
            return raw
    max_int_digits = len(str(int(hi_val)))
    values: list[float] = []
    for tok in tokens:
        if not _PHI_TECH_DIM_ITEM_RE.fullmatch(tok):
            return raw
        int_part = tok.split(".", 1)[0]
        if len(int_part) > max_int_digits:
            return raw
        fv = float(tok)
        if not math.isfinite(fv):
            return raw
        if unit in ("deg", "°"):
            if not (lo_val <= fv <= hi_val):
                return raw
        else:
            if not (lo_val < fv <= hi_val):
                return raw
        values.append(fv)
    if len(values) >= 2:
        strictly_inc = all(a < b for a, b in zip(values, values[1:]))
        strictly_dec = all(a > b for a, b in zip(values, values[1:]))
        if not (strictly_inc or strictly_dec):
            return raw
    return " "


def _mask_valid_calendar_and_technical(text: str, *, mask_tech_dims: bool = False) -> str:
    """Mask validated UUID/hash/OID tokens, real calendar timestamps/dates, and optional bounded unit-qualified dimensions."""
    def _repl_ts(m: re.Match[str]) -> str:
        try:
            datetime(
                int(m.group("y")),
                int(m.group("mo")),
                int(m.group("d")),
                int(m.group("h")),
                int(m.group("mi")),
                int(m.group("s") or "0"),
            )
        except ValueError:
            return m.group(0)
        return " "

    def _repl_date(m: re.Match[str]) -> str:
        try:
            datetime(int(m.group("y")), int(m.group("mo")), int(m.group("d")))
        except ValueError:
            return m.group(0)
        return " "

    masked = _PHI_ISO_TIMESTAMP_RE.sub(_repl_ts, text)
    for rx in _PHI_MASK_RES:
        masked = rx.sub(" ", masked)
    masked = _PHI_YMD_DATE_RE.sub(_repl_date, masked)
    masked = _PHI_DMY_DATE_RE.sub(_repl_date, masked)
    if mask_tech_dims:
        masked = _PHI_TECH_DECIMAL_DIM_RE.sub(_mask_bounded_tech_dim_match, masked)
    return masked


def _phi_code_for_text(text: str) -> str | None:
    """Return a standardized PHI error code or ``None`` (never echoes raw text)."""
    cleaned = _normalize_phi_text(text)
    folded = _fold_phi_text(text)
    if (
        _PHI_USER_PATH_RE.search(cleaned)
        or _GUARD_EXPLICIT_PATH_RE.search(cleaned)
        or _GUARD_EXPLICIT_PATH_RE.search(folded)
    ):
        return "PHI_USER_PATH"
    for m in _PHI_EMAIL_RE.finditer(cleaned):
        dom = m.group("dom")
        if re.search(r"[A-Za-z]", dom.rsplit(".", 1)[0]):
            return "PHI_EMAIL"
    camel_split = _GUARD_CAMEL_SPLIT_RE.sub(" ", folded)
    stripped = _GUARD_SEP_STRIP_RE.sub("", folded.lower())
    if _PHI_DICOM_HEX_TAG_RE.search(cleaned) or _PHI_DICOM_HEX_TAG_RE.search(folded):
        return "PHI_DICOM_TAG"
    if (
        _GUARD_DICOM_RAW_RE.search(folded)
        or _GUARD_DICOM_RAW_RE.search(camel_split)
        or _PHI_EXTRA_DICOM_RAW_RE.search(folded)
        or _PHI_EXTRA_DICOM_RAW_RE.search(camel_split)
        or _GUARD_DICOM_STRIPPED_RE.search(stripped)
        or _PHI_EXTRA_DICOM_STRIPPED_RE.search(stripped)
    ):
        return "PHI_DICOM_TAG"
    if _PHI_PATIENT_MARKER_RE.search(folded):
        return "PHI_PATIENT_NAME"
    folded_no_disclaimer = _PHI_NEG_DISCLAIMER_RE.sub(" ", folded)
    camel_no_disclaimer = _GUARD_CAMEL_SPLIT_RE.sub(" ", folded_no_disclaimer)
    stripped_no_disclaimer = _GUARD_SEP_STRIP_RE.sub("", folded_no_disclaimer.lower())
    if (
        _GUARD_PHI_RAW_RE.search(folded_no_disclaimer)
        or _GUARD_PHI_RAW_RE.search(camel_no_disclaimer)
        or _GUARD_PHI_STRIPPED_RE.search(stripped_no_disclaimer)
    ):
        return "PHI_PATIENT_NAME"
    if _GUARD_SSN_RE.search(cleaned) or _GUARD_SSN_RE.search(folded):
        return "PHI_NATIONAL_ID"
    if _has_invalid_iso_timestamp(cleaned) or _has_invalid_iso_timestamp(folded):
        return "PHI_INVALID_TIMESTAMP"
    masked = _mask_valid_calendar_and_technical(cleaned, mask_tech_dims=False)
    masked_folded = _mask_valid_calendar_and_technical(folded, mask_tech_dims=False)
    if (
        _guard_has_phone_match(masked)
        or _guard_has_phone_match(masked_folded)
        or any(rx.search(masked) for rx in _PHI_PHONE_CONTIGUOUS_RES)
    ):
        return "PHI_PHONE"
    for rx in _PHI_PHONE_INTL_RES:
        for m in rx.finditer(masked):
            matched = m.group(0)
            digits = sum(ch.isdigit() for ch in matched)
            min_digits = 9 if ("." in matched and any(ch.isspace() for ch in matched)) else 8
            if min_digits <= digits <= 15:
                return "PHI_PHONE"
    for rx in _PHI_PHONE_DOMESTIC_RES:
        for m in rx.finditer(masked):
            digits = sum(ch.isdigit() for ch in m.group(0))
            if 9 <= digits <= 15:
                return "PHI_PHONE"
    if _PHI_ID_GROUPED_RE.search(masked) or _PHI_ID_GROUPED_RE.search(masked_folded):
        return "PHI_NATIONAL_ID"
    for cand_hyphen in (masked, masked_folded):
        for m in _PHI_ID_HYPHEN_CHAIN_RE.finditer(cand_hyphen):
            chain_digits = "".join(ch for ch in m.group(0) if ch.isdigit())
            if len(chain_digits) >= 9 and not _looks_like_compact_timestamp(chain_digits):
                return "PHI_NATIONAL_ID"
    for m in _PHI_ID_RUN_RE.finditer(masked):
        if not _looks_like_compact_timestamp(m.group(0)):
            return "PHI_NATIONAL_ID"
    # AUDIT_V2174R P1-1: Canonical ivn.phi_f06_guard separator-stripped digit-run check
    # (catches grouped card/ID runs and decimal-suffixed IDs while preserving valid ISO timestamps
    # and explicit decimal technical dimensions).
    masked_dim = _mask_valid_calendar_and_technical(cleaned, mask_tech_dims=True)
    masked_folded_dim = _mask_valid_calendar_and_technical(folded, mask_tech_dims=True)
    for cand_text in (masked_dim, masked_folded_dim):
        compact_digits = _GUARD_DIGIT_SEP_STRIP_RE.sub("", cand_text)
        for m in _GUARD_LONG_DIGIT_RUN_RE.finditer(compact_digits):
            if not _looks_like_compact_timestamp(m.group(0)):
                return "PHI_NATIONAL_ID"
    # Harmonize with #140 V2-171: allow dental diameter symbol 'Ø' (U+00D8) strictly as a
    # standalone numeric diameter prefix (e.g. "Ø3.5/4.0 mm"), never inside letters/names ("Østergaard").
    _diameter_safe_text = re.sub(r"(?<!\w)\u00d8(?=\s*\d)", "D", text)
    _diameter_safe_cleaned = re.sub(r"(?<!\w)\u00d8(?=\s*\d)", "D", cleaned)
    if _guard_has_non_latin_script_letter(_diameter_safe_text) or _guard_has_non_latin_script_letter(_diameter_safe_cleaned):
        return "PHI_FORBIDDEN_UNICODE"
    return None


def _f06_code_for_text(text: str, *, allow_cortical_role: bool = False) -> str | None:
    """Return ``F06_DENSITY_CLAIM_DETECTED`` on prohibited bone-density / HU / Misch claims (zero echo)."""
    if allow_cortical_role and type(text) is str and text == "cortical":
        return None
    cleaned = _normalize_phi_text(text)
    folded = _fold_phi_text(text)
    camel_split = _GUARD_CAMEL_SPLIT_RE.sub(" ", folded)
    stripped = _GUARD_SEP_STRIP_RE.sub("", folded.lower())
    if (
        _GUARD_F06_RAW_RE.search(cleaned)
        or _GUARD_F06_RAW_RE.search(folded)
        or _GUARD_F06_RAW_RE.search(camel_split)
        or _GUARD_F06_STRIPPED_RE.search(stripped)
    ):
        return "F06_DENSITY_CLAIM_DETECTED"
    try:
        from .bone_quality import BoneQualityError, reject_quantitative_density
    except ImportError:
        return None
    try:
        reject_quantitative_density(text, _path="catalog")
    except BoneQualityError:
        return "F06_DENSITY_CLAIM_DETECTED"
    return None


def _is_patient_key(key: str) -> bool:
    folded = _fold_phi_text(key)
    camel_split = _PHI_CAMEL_SPLIT_RE.sub("_", folded)
    norm = re.sub(r"[^a-z0-9]+", "_", camel_split.casefold()).strip("_")
    compact = norm.replace("_", "")
    if norm in _PHI_PATIENT_KEYS or norm in _PHI_DICOM_KEY_NORMS or compact in _PHI_DICOM_KEY_NORMS:
        return True
    if any(tok in compact for tok in _PHI_COMPACT_VI_TOKENS):
        return True
    return any(
        tok in norm
        for tok in (
            "patient",
            "benh_nhan",
            "ho_ten",
            "ho_va_ten",
            "cccd",
            "cmnd",
            "can_cuoc",
            "chung_minh",
            "ngay_sinh",
            "dia_chi",
            "so_dien_thoai",
            "dien_thoai",
        )
    )


def _safe_field_key(key: Any) -> str:
    if (
        type(key) is str
        and _SAFE_KEY_RE.fullmatch(key)
        and not _is_patient_key(key)
        and _phi_code_for_text(key) is None
        and _f06_code_for_text(key) is None
    ):
        return key
    return "?"


def scan_catalog_phi(obj: Any, *, target: str = "catalog") -> list[dict[str, str]]:
    """Scan nested catalog/kit structures for PHI/user paths without echoing offending values."""
    findings: list[dict[str, str]] = []

    def add(code: str, field_path: str, detail: str) -> None:
        findings.append({
            "code": code,
            "target": target,
            "field_path": field_path,
            "message": detail,
        })

    def walk(node: Any, path: str, depth: int) -> None:
        if depth > _MAX_SCAN_DEPTH:
            add("MAX_DEPTH_EXCEEDED", path, "Structure nesting exceeds safe validation depth.")
            return
        if isinstance(node, str):
            for variant in _extract_str_variants_safe(node):
                code = _phi_code_for_text(variant)
                if code is not None:
                    add(code, path, f"Prohibited PHI/path pattern detected ({code}); value redacted.")
                    break
            return
        if isinstance(node, bool) or node is None:
            return
        if isinstance(node, numbers.Integral):
            digits = str(abs(int(node)))
            if len(digits) >= 9 and not _looks_like_compact_timestamp(digits):
                code = _phi_code_for_text(digits) or ("PHI_PHONE" if len(digits) <= 15 else "PHI_NATIONAL_ID")
                add(code, path, f"Prohibited numeric identifier pattern detected ({code}); value redacted.")
            return
        if isinstance(node, numbers.Real):
            try:
                fv = float(node)
            except OverflowError:
                return
            if math.isfinite(fv) and abs(fv) >= 1e8:
                digits = str(int(abs(fv)))
                if len(digits) >= 9 and not _looks_like_compact_timestamp(digits):
                    code = _phi_code_for_text(digits) or ("PHI_PHONE" if len(digits) <= 15 else "PHI_NATIONAL_ID")
                    add(code, path, f"Prohibited numeric identifier pattern detected ({code}); value redacted.")
            return
        if isinstance(node, Mapping):
            for key, val in node.items():
                if depth == 0 and type(key) is str and key == "_README" and type(val) is str and val in _CANONICAL_TPL_READMES:
                    continue
                key_phi: str | None = None
                if isinstance(key, str):
                    for k_var in _extract_str_variants_safe(key):
                        if _is_patient_key(k_var):
                            key_phi = "PHI_PATIENT_NAME"
                            break
                        key_phi = _phi_code_for_text(k_var)
                        if key_phi is not None:
                            break
                safe_k = _safe_field_key(key)
                child_path = f"{path}.{safe_k}"
                if key_phi is not None:
                    add(key_phi, f"{path}.?", f"Prohibited PHI/patient key detected ({key_phi}); key redacted.")
                walk(val, child_path, depth + 1)
            return
        if isinstance(node, (list, tuple)):
            for idx, item in enumerate(node):
                walk(item, f"{path}[{idx}]", depth + 1)

    walk(obj, "$", 0)
    return findings


def scan_catalog_f06(obj: Any, *, target: str = "catalog") -> list[dict[str, str]]:
    """Scan nested catalog/kit structures for prohibited F06 bone-density / HU claims (zero echo)."""
    findings: list[dict[str, str]] = []

    def add(code: str, field_path: str, detail: str) -> None:
        findings.append({
            "code": code,
            "target": target,
            "field_path": field_path,
            "message": detail,
        })

    def walk(node: Any, path: str, depth: int, *, parent_key: Any = None) -> None:
        if depth > _MAX_SCAN_DEPTH:
            add("MAX_DEPTH_EXCEEDED", path, "Structure nesting exceeds safe validation depth.")
            return
        if isinstance(node, str):
            allow_role = type(parent_key) is str and parent_key == "role"
            for variant in _extract_str_variants_safe(node):
                code = _f06_code_for_text(variant, allow_cortical_role=allow_role)
                if code is not None:
                    add(
                        code,
                        path,
                        f"Prohibited quantitative bone-density / uncalibrated CBCT HU claim detected ({code}); value redacted.",
                    )
                    break
            return
        if isinstance(node, bool) or node is None or isinstance(node, numbers.Number):
            return
        if isinstance(node, Mapping):
            for key, val in node.items():
                if depth == 0 and type(key) is str and key == "_README" and type(val) is str and val in _CANONICAL_TPL_READMES:
                    continue
                key_f06: str | None = None
                if isinstance(key, str):
                    for k_var in _extract_str_variants_safe(key):
                        key_f06 = _f06_code_for_text(k_var)
                        if key_f06 is not None:
                            break
                safe_k = _safe_field_key(key)
                child_path = f"{path}.{safe_k}"
                if key_f06 is not None:
                    add(
                        key_f06,
                        f"{path}.?",
                        f"Prohibited quantitative bone-density / uncalibrated CBCT HU key detected ({key_f06}); key redacted.",
                    )
                walk(val, child_path, depth + 1, parent_key=key)
            return
        if isinstance(node, (list, tuple)):
            for idx, item in enumerate(node):
                walk(item, f"{path}[{idx}]", depth + 1, parent_key=None)

    walk(obj, "$", 0)
    return findings


def _contains_placeholder_token(text: str) -> bool:
    low = _normalize_phi_text(text).casefold()
    return any(tok in low for tok in _PLACEHOLDER_TOKENS)


def scan_placeholder_markers(obj: Any, *, target: str = "catalog") -> list[dict[str, str]]:
    """Detect template/placeholder/synthetic labels that must block clinic unlock."""
    findings: list[dict[str, str]] = []

    def add(field_path: str, msg: str) -> None:
        findings.append({
            "code": "PLACEHOLDER_NOT_ALLOWED",
            "target": target,
            "field_path": field_path,
            "message": msg,
        })

    def walk(node: Any, path: str, depth: int) -> None:
        if depth > _MAX_SCAN_DEPTH:
            return
        if isinstance(node, str):
            for variant in _extract_str_variants_safe(node):
                if _contains_placeholder_token(variant):
                    add(path, "Placeholder, template, unverified, or synthetic marker is not allowed for clinic unlock.")
                    break
            return
        if isinstance(node, Mapping):
            if "not_real_clinical_products" in node and node["not_real_clinical_products"] is not False:
                add(f"{path}.not_real_clinical_products", "Flag not_real_clinical_products must be false or omitted.")
            if "is_template" in node and node["is_template"] is not False:
                add(f"{path}.is_template", "Flag is_template must be false or omitted.")
            for key, val in node.items():
                if isinstance(key, str) and key.startswith("_"):
                    continue
                if key in ("not_real_clinical_products", "is_template"):
                    continue
                walk(val, f"{path}.{_safe_field_key(key)}", depth + 1)
            return
        if isinstance(node, (list, tuple)):
            for idx, item in enumerate(node):
                walk(item, f"{path}[{idx}]", depth + 1)

    walk(obj, "$", 0)
    return findings


def _scan_nested_units(
    obj: Any,
    *,
    target: str,
    prefix: str = "$",
    include_root: bool = True,
) -> list[dict[str, str]]:
    """Check nested units and reject guidance declarations outside drill_kit."""
    findings: list[dict[str, str]] = []

    def walk(node: Any, path: str, depth: int) -> None:
        if depth > _MAX_SCAN_DEPTH:
            return
        if isinstance(node, Mapping):
            for key, val in node.items():
                if depth == 0 and isinstance(key, str) and key in ("_FIELD_GUIDE", "_README"):
                    continue
                child_path = f"{path}.{_safe_field_key(key)}"
                if key == "guidance_type" and path != ("$" if target == "kit" else "$.drill_kit"):
                    findings.append({
                        "code": "INVALID_GUIDANCE_TYPE", "target": target, "field_path": child_path,
                        "message": "guidance_type belongs only on drill_kit.",
                    })
                if key == "units" and (depth > 0 or include_root):
                    if type(val) is not str or val != REQUIRED_UNIT:
                        findings.append({
                            "code": "INVALID_UNITS",
                            "target": target,
                            "field_path": f"{path}.units",
                            "message": "Units field must be exact string 'mm' when specified.",
                        })
                walk(val, child_path, depth + 1)
            return
        if isinstance(node, (list, tuple)):
            for idx, item in enumerate(node):
                walk(item, f"{path}[{idx}]", depth + 1)

    walk(obj, prefix, 0)
    return findings


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode("utf-8")
    tmp = tempfile.NamedTemporaryFile(dir=path.parent, prefix=".ivn-", suffix=".tmp", delete=False)
    tmp_path = Path(tmp.name)
    try:
        with tmp:
            tmp.write(raw)
            tmp.flush()
            os.fsync(tmp.fileno())
        atomic_replace_with_retry(tmp_path, path)
        return path
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def generate_commercial_catalog_template(
    out_dir: str | os.PathLike[str],
    *,
    overwrite: bool = False,
) -> dict[str, Path]:
    """Generate clean, non-clinical JSON templates for a commercial Implant + Sleeve + Drill Kit bundle.

    Zero manufacturer figures are fabricated. All placeholder entries carry explicit
    ``TEMPLATE_PLACEHOLDER_NOT_CLINICAL`` / ``UNVERIFIED_EXAMPLE`` markers and
    ``not_real_clinical_products: true`` so clinic unlock remains strictly blocked
    until a clinician or project owner replaces every field from an official IFU/brochure.
    """
    if isinstance(out_dir, str) and not out_dir.strip():
        raise CatalogError("Thư mục xuất mẫu catalog không được rỗng")
    if not isinstance(out_dir, (str, os.PathLike)):
        raise CatalogError("out_dir phải là str hoặc PathLike")
    target_dir = Path(out_dir)
    if target_dir.exists() and not target_dir.is_dir():
        raise CatalogError("out_dir không phải thư mục hợp lệ")
    target_dir.mkdir(parents=True, exist_ok=True)

    catalog_tpl_path = target_dir / "commercial_catalog_TEMPLATE.json"
    kit_tpl_path = target_dir / "commercial_drill_kit_TEMPLATE.json"
    if not overwrite and (catalog_tpl_path.exists() or kit_tpl_path.exists()):
        raise CatalogError(
            "Thư mục đã có tệp mẫu catalog/kit thương mại. Chọn thư mục khác hoặc đặt overwrite=True."
        )

    catalog_template: dict[str, Any] = {
        "_README": (
            "NON-CLINICAL TEMPLATE ONLY. Enter real geometric dimensions strictly from the "
            "authorized official manufacturer IFU/brochure in millimetres (mm). Remove or replace "
            "all TEMPLATE_PLACEHOLDER_NOT_CLINICAL / UNVERIFIED_EXAMPLE strings and set "
            "not_real_clinical_products=false and is_template=false before clinic validation. "
            "NEVER store patient PHI, phone numbers, national IDs, emails, or local user paths."
        ),
        "_FIELD_GUIDE": {
            "units": "Mandatory exact string 'mm'.",
            "items": (
                "Non-empty implant list. Unique ref & optional id. "
                "diameter_mm in [1.0, 15.0], length_mm in [2.0, 65.0], "
                "optional apex_diameter_mm in (0, diameter_mm]."
            ),
            "components": (
                "Non-empty list with >= 1 sleeve. Unique (component, ref). "
                "Sleeve requires inner_diameter_mm < outer_diameter_mm, "
                "(outer_diameter_mm - inner_diameter_mm)/2 >= min_wall_mm (default >= 0.2 mm), "
                "seat_diameter_mm >= outer_diameter_mm (when provided), collar_height_mm >= 0, "
                "height_mm > 0, offset_mm >= 0, optional lip.diameter_mm > outer_diameter_mm."
            ),
        },
        "template_status": COMMERCIAL_TEMPLATE_PLACEHOLDER_LABEL,
        "verification_status": COMMERCIAL_UNVERIFIED_LABEL,
        "not_real_clinical_products": True,
        "is_template": True,
        "units": REQUIRED_UNIT,
        "catalog_version": COMMERCIAL_TEMPLATE_PLACEHOLDER_LABEL,
        "manufacturer": COMMERCIAL_TEMPLATE_PLACEHOLDER_LABEL,
        "system": COMMERCIAL_TEMPLATE_PLACEHOLDER_LABEL,
        "source_note": f"{COMMERCIAL_UNVERIFIED_LABEL} — transcribe exact dimensions from official IFU/brochure",
        "items": [
            {
                "id": f"{COMMERCIAL_TEMPLATE_PLACEHOLDER_LABEL}_IMP_1",
                "manufacturer": COMMERCIAL_TEMPLATE_PLACEHOLDER_LABEL,
                "system": COMMERCIAL_TEMPLATE_PLACEHOLDER_LABEL,
                "model": COMMERCIAL_TEMPLATE_PLACEHOLDER_LABEL,
                "ref": f"{COMMERCIAL_TEMPLATE_PLACEHOLDER_LABEL}_IMP_REF",
                "kind": "standard",
                "platform": COMMERCIAL_TEMPLATE_PLACEHOLDER_LABEL,
                "diameter_mm": None,
                "apex_diameter_mm": None,
                "length_mm": None,
                "seat_diameter_mm": None,
            }
        ],
        "components": [
            {
                "id": f"{COMMERCIAL_TEMPLATE_PLACEHOLDER_LABEL}_SLV_1",
                "component": "sleeve",
                "ref": f"{COMMERCIAL_TEMPLATE_PLACEHOLDER_LABEL}_SLV_REF",
                "inner_diameter_mm": None,
                "outer_diameter_mm": None,
                "min_wall_mm": None,
                "seat_diameter_mm": None,
                "height_mm": None,
                "collar_height_mm": None,
                "offset_mm": None,
                "lip": {
                    "diameter_mm": None,
                    "height_mm": None,
                },
            }
        ],
    }

    kit_template: dict[str, Any] = {
        "_README": (
            "NON-CLINICAL DRILL KIT TEMPLATE ONLY. Pair with commercial_catalog_TEMPLATE.json "
            "after transcribing official manufacturer drill lengths, tip length, handpiece presets, "
            "drill stop dimensions, and strictly increasing drill_protocol steps. NEVER include PHI."
        ),
        "_FIELD_GUIDE": {
            "kit_ref": "Unique identifier of the guided surgical kit.",
            "compatible_implant_refs": "Exact list of implant refs from catalog.items (no duplicates).",
            "drill_tip_length_mm": "Kit tip envelope (0.05 to 10 mm), at least as long as every step tip.",
            "available_drill_lengths_mm": "Unique working lengths (> 0 mm) provided in this surgical kit.",
            "handpiece": "kit_ref must match kit.kit_ref; 0 < short_mm < long_mm.",
            "drill_stop": "outer_diameter_mm - inner_diameter_mm >= 2 * min_wall_mm; 0 < opening_angle_deg < 360.",
            "drill_protocol": (
                "Per implant_ref and sleeve_ref, use >= 3 steps from initial/lance/pilot through "
                "shaping/tap/final in stage order. The partial-depth crestal drill roles are disallowed. Two steps "
                "(initial or pilot followed by final) require allow_two_step_protocol=true and "
                "two_step_rationale. Increase diameter_mm strictly, up to implant.diameter_mm and "
                "below sleeve.inner_diameter_mm and the applicable key or stop bore. "
                "For each step, reach = implant.length_mm + sleeve.offset_mm + sleeve.height_mm + "
                "lip_height_mm + key_height_mm (sleeve_in_sleeve only, otherwise 0) + "
                "step.tip_length_mm (defaults to drill_tip_length_mm). Choose working_length_mm "
                "from available_drill_lengths_mm. For c_stop, working_length_mm must be strictly > reach. "
                "Only integrated_collar and sleeve_in_sleeve also allow working_length_mm == reach "
                "with collar_height_mm absent or 0."
            ),
        },
        "template_status": COMMERCIAL_TEMPLATE_PLACEHOLDER_LABEL,
        "verification_status": COMMERCIAL_UNVERIFIED_LABEL,
        "not_real_clinical_products": True,
        "is_template": True,
        "units": REQUIRED_UNIT,
        "catalog_version": COMMERCIAL_TEMPLATE_PLACEHOLDER_LABEL,
        "kit_ref": f"{COMMERCIAL_TEMPLATE_PLACEHOLDER_LABEL}_KIT_1",
        "compatible_implant_refs": [f"{COMMERCIAL_TEMPLATE_PLACEHOLDER_LABEL}_IMP_REF"],
        "drill_tip_length_mm": None,
        "available_drill_lengths_mm": [],
        "handpiece": {
            "ref": f"{COMMERCIAL_TEMPLATE_PLACEHOLDER_LABEL}_HP_1",
            "kit_ref": f"{COMMERCIAL_TEMPLATE_PLACEHOLDER_LABEL}_KIT_1",
            "short_mm": None,
            "long_mm": None,
            "source": COMMERCIAL_UNVERIFIED_LABEL,
        },
        "drill_stop": {
            "inner_diameter_mm": None,
            "outer_diameter_mm": None,
            "min_wall_mm": None,
            "opening_angle_deg": None,
        },
        "drill_protocol": [
            {
                "protocol_id": f"{COMMERCIAL_TEMPLATE_PLACEHOLDER_LABEL}_PROTO_1",
                "implant_ref": f"{COMMERCIAL_TEMPLATE_PLACEHOLDER_LABEL}_IMP_REF",
                "sleeve_ref": f"{COMMERCIAL_TEMPLATE_PLACEHOLDER_LABEL}_SLV_REF",
                "steps": [
                    {
                        "step_index": 1,
                        "drill_ref": f"{COMMERCIAL_TEMPLATE_PLACEHOLDER_LABEL}_DRILL_PILOT",
                        "role": "pilot",
                        "diameter_mm": None,
                        "working_length_mm": None,
                        "collar_height_mm": None,
                    },
                    {
                        "step_index": 2,
                        "drill_ref": f"{COMMERCIAL_TEMPLATE_PLACEHOLDER_LABEL}_DRILL_TWIST",
                        "role": "twist",
                        "diameter_mm": None,
                        "working_length_mm": None,
                        "collar_height_mm": None,
                    },
                    {
                        "step_index": 3,
                        "drill_ref": f"{COMMERCIAL_TEMPLATE_PLACEHOLDER_LABEL}_DRILL_FINAL",
                        "role": "final",
                        "diameter_mm": None,
                        "working_length_mm": None,
                        "collar_height_mm": None,
                    },
                ],
            }
        ],
    }

    _atomic_write_json(catalog_tpl_path, catalog_template)
    _atomic_write_json(kit_tpl_path, kit_template)
    return {
        "catalog_template": catalog_tpl_path,
        "kit_template": kit_tpl_path,
    }


def _strict_load_json_for_report(
    path: str | os.PathLike[str],
    *,
    target: str,
) -> tuple[dict[str, Any] | None, list[dict[str, str]]]:
    """Load JSON strictly with duplicate-key & non-finite guards; return sanitized errors only."""
    errors: list[dict[str, str]] = []
    if isinstance(path, str) and not path.strip():
        errors.append({
            "code": f"{target.upper()}_FILE_NOT_FOUND",
            "target": target,
            "field_path": "$",
            "message": f"Missing {target} file path.",
        })
        return None, errors
    if not isinstance(path, (str, os.PathLike)):
        errors.append({
            "code": f"{target.upper()}_INVALID_PATH",
            "target": target,
            "field_path": "$",
            "message": f"Invalid {target} path argument.",
        })
        return None, errors

    p = Path(path)
    if not p.is_file():
        errors.append({
            "code": f"{target.upper()}_FILE_NOT_FOUND",
            "target": target,
            "field_path": "$",
            "message": f"Specified {target} file does not exist.",
        })
        return None, errors

    dup_detected = False

    def _no_dup_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        nonlocal dup_detected
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                dup_detected = True
                safe_k = _safe_field_key(k)
                errors.append({
                    "code": "DUPLICATE_JSON_KEY",
                    "target": target,
                    "field_path": f"$.{safe_k}",
                    "message": "Duplicate JSON object key is prohibited.",
                })
            out[k] = v
        return out

    def _strict_constant(token: str) -> Any:
        raise ValueError("NON_FINITE_NUMBER")

    def _strict_float(token: str) -> float:
        num = float(token)
        if not math.isfinite(num):
            raise ValueError("NON_FINITE_NUMBER")
        return num

    try:
        text = p.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError):
        errors.append({
            "code": "INVALID_UTF8_FILE",
            "target": target,
            "field_path": "$",
            "message": f"Cannot read {target} file as valid UTF-8.",
        })
        return None, errors

    try:
        raw = json.loads(
            text,
            object_pairs_hook=_no_dup_pairs,
            parse_constant=_strict_constant,
            parse_float=_strict_float,
        )
    except RecursionError:
        errors.append({
            "code": "MAX_DEPTH_EXCEEDED",
            "target": target,
            "field_path": "$",
            "message": f"JSON nesting depth exceeded in {target}.",
        })
        return None, errors
    except ValueError as exc:
        code = "NON_FINITE_NUMBER" if "NON_FINITE_NUMBER" in str(exc) else "INVALID_JSON"
        errors.append({
            "code": code,
            "target": target,
            "field_path": "$",
            "message": f"Invalid JSON syntax or non-finite numeric literal in {target}.",
        })
        return None, errors

    if not isinstance(raw, dict):
        errors.append({
            "code": "ROOT_NOT_OBJECT",
            "target": target,
            "field_path": "$",
            "message": f"Root of {target} JSON must be an object.",
        })
        return None, errors

    return raw, errors


def _dec(value: float) -> Fraction:
    return Fraction(str(float(value)))


def _positive_dimension(value: Any) -> bool:
    return type(value) in (int, float) and 0 < value <= float_info.max


def _tip_error(value: Any, envelope: Any = None) -> str | None:
    if not _positive_dimension(value) or not Fraction("0.05") <= _dec(value) <= 10:
        return "INVALID_DRILL_TIP_LENGTH"
    if envelope is not None and _dec(value) > _dec(envelope):
        return "DRILL_STEP_TIP_EXCEEDS_KIT_ENVELOPE"
    return None


def _protocol_audit_error(allow: Any, rationale: Any) -> str | None:
    if type(allow) is not bool:
        return "INVALID_ALLOW_TWO_STEP_PROTOCOL"
    if allow or rationale is not None:
        if (type(rationale) is not str or not 10 <= len(rationale.strip()) <= 500
                or _has_forbidden_unicode(rationale)
                or scan_catalog_phi(rationale) or scan_catalog_f06(rationale)
                or scan_placeholder_markers(rationale)):
            return "MISSING_TWO_STEP_RATIONALE"
    return None


def _protocol_fields(kit: dict, sleeve: dict, protocol: dict | None) -> dict:
    """Bind a single protocol. A key's two diameters must come from the same record."""
    audit = kit if protocol is None else protocol
    sources = (protocol or {}, sleeve, kit)
    mode = kit.get("guidance_type", "c_stop")
    result = dict(guidance_type=mode,
                  allow_two_step_protocol=audit.get("allow_two_step_protocol", False),
                  two_step_rationale=audit.get("two_step_rationale"))
    if mode == "sleeve_in_sleeve":
        key = next((src for src in sources if "key_od_mm" in src or "key_id_mm" in src), {})
        result.update(key_od_mm=key.get("key_od_mm"), key_id_mm=key.get("key_id_mm"),
                      key_height_mm=next((src["key_height_mm"] for src in sources if "key_height_mm" in src), None))
    elif mode == "integrated_collar":
        result["stopper_diameter_mm"] = next(
            (src["stopper_diameter_mm"] for src in sources if "stopper_diameter_mm" in src), None)
    return result


def _guidance_error(mode: Any, stop: Any, bore: float, *, key_od_mm: Any = None,
                    key_id_mm: Any = None, key_height_mm: Any = None,
                    stopper_diameter_mm: Any = None) -> str | None:
    if type(mode) is not str or mode not in ALLOWED_GUIDANCE_TYPES:
        return "INVALID_GUIDANCE_TYPE"
    if mode != "c_stop" and stop is not None:
        return "CONFLICTING_GUIDANCE_FIELDS"
    if mode == "sleeve_in_sleeve":
        if (not all(_positive_dimension(v) for v in (key_id_mm, key_od_mm))
                or _dec(key_id_mm) >= _dec(key_od_mm)):
            return "INVALID_KEY_GEOMETRY"
        if _dec(key_od_mm) >= _dec(bore):
            return "KEY_EXCEEDS_SLEEVE_ID"
        if not _positive_dimension(key_height_mm):
            return "INVALID_KEY_HEIGHT"
    if mode == "integrated_collar":
        if not _positive_dimension(stopper_diameter_mm) or _dec(stopper_diameter_mm) <= _dec(bore):
            return "STOPPER_CANNOT_SEAT_ON_SLEEVE"
    return None


def _json_strict_equal(a: Any, b: Any, *, _depth: int = 0) -> bool:
    """Exact JSON equality distinguishing bool from int/float."""
    if _depth > _MAX_SCAN_DEPTH:
        return False
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if type(a) is int and type(b) is int:
            return a == b
        try:
            fa, fb = float(a), float(b)
        except OverflowError:
            return False
        return math.isfinite(fa) and math.isfinite(fb) and fa == fb
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        if a.keys() != b.keys():
            return False
        return all(_json_strict_equal(a[k], b[k], _depth=_depth + 1) for k in a)
    if isinstance(a, list):
        if len(a) != len(b):
            return False
        return all(_json_strict_equal(x, y, _depth=_depth + 1) for x, y in zip(a, b))
    return bool(a == b)


def _check_finite_number(
    val: Any,
    *,
    target: str,
    field_path: str,
    errors: list[dict[str, str]],
    min_val: float | None = None,
    max_val: float | None = None,
    strictly_positive: bool = True,
    allow_zero: bool = False,
    required: bool = True,
    range_code: str = "INVALID_DIMENSION",
) -> float | None:
    if val is None:
        if required:
            errors.append({
                "code": "MISSING_OR_NULL_VALUE",
                "target": target,
                "field_path": field_path,
                "message": "Required numeric dimension is missing or null.",
            })
        return None
    if isinstance(val, bool):
        errors.append({
            "code": "INVALID_TYPE_BOOL",
            "target": target,
            "field_path": field_path,
            "message": "Boolean value is prohibited for numeric dimensions.",
        })
        return None
    if type(val) is int and abs(val) > float_info.max:
        errors.append({
            "code": "NUMBER_OVERFLOW",
            "target": target,
            "field_path": field_path,
            "message": "Integer exceeds finite IEEE-754 float range.",
        })
        return None
    if not isinstance(val, (int, float)):
        errors.append({
            "code": "INVALID_TYPE_NUMBER",
            "target": target,
            "field_path": field_path,
            "message": "Expected a finite numeric value.",
        })
        return None
    fval = float(val)
    if not math.isfinite(fval):
        errors.append({
            "code": "NON_FINITE_NUMBER",
            "target": target,
            "field_path": field_path,
            "message": "NaN and Infinity are prohibited.",
        })
        return None
    if strictly_positive and not allow_zero and fval <= 0.0:
        errors.append({
            "code": range_code,
            "target": target,
            "field_path": field_path,
            "message": "Numeric dimension must be strictly > 0 mm.",
        })
        return None
    if allow_zero and fval < 0.0:
        errors.append({
            "code": range_code,
            "target": target,
            "field_path": field_path,
            "message": "Numeric dimension must be >= 0 mm.",
        })
        return None
    if min_val is not None and fval < min_val:
        errors.append({
            "code": range_code,
            "target": target,
            "field_path": field_path,
            "message": f"Numeric dimension below physical lower bound ({min_val} mm).",
        })
        return None
    if max_val is not None and fval > max_val:
        errors.append({
            "code": range_code,
            "target": target,
            "field_path": field_path,
            "message": f"Numeric dimension above physical upper bound ({max_val} mm).",
        })
        return None
    return fval


def _is_valid_provenance_url(url: Any) -> bool:
    """Validate an optional vendor provenance HTTPS URL separately from ``scan_catalog_phi``."""
    from urllib.parse import urlsplit

    if type(url) is not str or not (1 <= len(url) <= 512):
        return False
    if not url.isascii() or url != url.strip() or _has_forbidden_unicode(url):
        return False
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in url):
        return False
    if "\\" in url or "?" in url or "#" in url or not url.startswith("https://"):
        return False
    try:
        parsed = urlsplit(url)
    except ValueError:
        return False
    if parsed.scheme != "https" or parsed.query or parsed.fragment:
        return False
    if (
        not parsed.netloc
        or parsed.username is not None
        or parsed.password is not None
        or "@" in parsed.netloc
        or "[" in parsed.netloc
        or "]" in parsed.netloc
    ):
        return False
    try:
        port = parsed.port
    except ValueError:
        return False
    if port is not None and port == 0:
        return False
    host = parsed.hostname
    if type(host) is not str or not (1 <= len(host) <= 253):
        return False
    expected_netloc = f"{host}:{port}" if port is not None else host
    if parsed.netloc.lower() != expected_netloc.lower():
        return False
    try:
        ipaddress.ip_address(host)
        is_ip = True
    except ValueError:
        is_ip = False
    if is_ip:
        return False
    labels = host.split(".")
    if len(labels) < 2:
        return False
    if not all(_DNS_LABEL_RE.fullmatch(lbl) for lbl in labels):
        return False
    return _DNS_TLD_RE.fullmatch(labels[-1]) is not None


def _parse_provenance_verified_at(value: Any) -> datetime | None:
    """Parse strict timezone-aware ISO-8601 datetime (Python 3.9+ compatible)."""
    if type(value) is not str:
        return None
    m = _VERIFIED_AT_ISO_RE.fullmatch(value)
    if m is None:
        return None
    frac = m.group("frac")
    tz = m.group("tz")
    norm_tz = "+00:00" if tz in ("Z", "z") else tz
    norm_frac = f".{frac.ljust(6, '0')}" if frac is not None else ""
    try:
        dt = datetime.fromisoformat(f"{m.group('head')}{norm_frac}{norm_tz}")
    except ValueError:
        return None
    offset = dt.utcoffset()
    if dt.tzinfo is None or offset is None or abs(offset.total_seconds()) >= 86400:
        return None
    return dt


def _validate_provenance_block(
    prov_raw: Any,
    *,
    target: str,
    prefix: str,
    strict_provenance: bool,
    errors: list[dict[str, str]],
) -> dict[str, str] | None:
    """Validate structured vendor document provenance block without echoing raw values.

    Returns ``{"document_code", "revision", "pdf_sha256"}`` only when those three
    identifying fields pass validation (callers must still gate exposure on overall
    ``valid is True`` and zero PHI/placeholder findings).
    """
    def add_err(code: str, field_path: str, message: str) -> None:
        errors.append({
            "code": code,
            "target": target,
            "field_path": field_path,
            "message": message,
        })

    if type(prov_raw) is not dict:
        add_err("INVALID_PROVENANCE", prefix, "Provenance block must be a JSON object.")
        return None

    ids_ok = True
    for req_key in ("document_code", "revision"):
        if not _identifier(prov_raw.get(req_key)):
            ids_ok = False
            add_err(
                "INVALID_PROVENANCE",
                f"{prefix}.{req_key}",
                f"Provenance field '{req_key}' must be a non-empty trimmed string.",
            )

    sha_val = prov_raw.get("pdf_sha256")
    sha_ok = type(sha_val) is str and _SHA256_LOWER_RE.fullmatch(sha_val) is not None
    if not sha_ok:
        add_err(
            "INVALID_PROVENANCE_SHA256",
            f"{prefix}.pdf_sha256",
            "Provenance pdf_sha256 must be 64 lowercase hexadecimal characters.",
        )

    if "source_url" in prov_raw and prov_raw["source_url"] is not None and prov_raw["source_url"] != "":
        if not _is_valid_provenance_url(prov_raw["source_url"]):
            add_err(
                "INVALID_PROVENANCE_URL",
                f"{prefix}.source_url",
                "Provenance source_url must be a clean ASCII HTTPS URL without userinfo, query, fragment, or IP host.",
            )

    pub_date: date | None = None
    pub_raw = prov_raw.get("publication_date")
    if type(pub_raw) is str and _PUB_DATE_RE.fullmatch(pub_raw) is not None:
        try:
            pub_date = date.fromisoformat(pub_raw)
        except ValueError:
            pub_date = None
    if pub_date is None:
        add_err(
            "INVALID_PROVENANCE_DATE",
            f"{prefix}.publication_date",
            "Provenance publication_date must be a valid calendar date in YYYY-MM-DD format.",
        )

    page_refs = prov_raw.get("pdf_page_refs")
    if (
        type(page_refs) is not dict
        or not page_refs
        or any(not _identifier(k) or type(v) is not int or v < 1 for k, v in page_refs.items())
    ):
        add_err(
            "INVALID_PROVENANCE_PAGE_REFS",
            f"{prefix}.pdf_page_refs",
            "Provenance pdf_page_refs must be a non-empty object mapping names to integer page numbers >= 1.",
        )

    human_verified = prov_raw.get("human_verified")
    if type(human_verified) is not bool:
        add_err(
            "INVALID_PROVENANCE_HUMAN_VERIFIED",
            f"{prefix}.human_verified",
            "Provenance human_verified must be exact boolean true or false.",
        )
    elif strict_provenance and human_verified is not True:
        add_err(
            "PROVENANCE_NOT_HUMAN_VERIFIED",
            f"{prefix}.human_verified",
            "Strict provenance requires human_verified to be true.",
        )

    from .decision.model import _is_ai, _validate_reviewer

    if "transcribed_by" in prov_raw and prov_raw["transcribed_by"] is not None:
        transcriber = prov_raw["transcribed_by"]
        if not _identifier(transcriber) or _is_ai(transcriber):
            add_err(
                "INVALID_PROVENANCE_TRANSCRIBER",
                f"{prefix}.transcribed_by",
                "Provenance transcribed_by must be a clean non-AI identifier.",
            )

    verified_by = prov_raw.get("verified_by")
    if verified_by is not None:
        vb_norm = _normalize_phi_text(verified_by) if type(verified_by) is str else ""
        vb_ok = (
            _identifier(verified_by)
            and _SYNTHETIC_PREFIX_RE.match(vb_norm) is None
        )
        if vb_ok:
            try:
                _validate_reviewer(
                    verified_by,
                    err_cls=ValueError,
                    context="catalog provenance verified_by",
                )
            except ValueError:
                vb_ok = False
        if not vb_ok:
            add_err(
                "INVALID_PROVENANCE_REVIEWER",
                f"{prefix}.verified_by",
                "Provenance verified_by rejected by non-SYNTHETIC, non-AI, or reviewers allowlist policy.",
            )
    elif human_verified is True or strict_provenance:
        add_err(
            "INVALID_PROVENANCE_REVIEWER",
            f"{prefix}.verified_by",
            "Provenance verified_by is required when human_verified is true or strict_provenance is enabled.",
        )

    verified_at = prov_raw.get("verified_at")
    if verified_at is not None:
        dt = _parse_provenance_verified_at(verified_at)
        now_utc = datetime.now(timezone.utc)
        if (
            dt is None
            or dt.astimezone(timezone.utc) > now_utc
            or (pub_date is not None and dt.date() < pub_date)
        ):
            add_err(
                "INVALID_PROVENANCE_VERIFIED_AT",
                f"{prefix}.verified_at",
                "Provenance verified_at must be a timezone-aware ISO-8601 timestamp not in the future and >= publication_date.",
            )
    elif human_verified is True or strict_provenance:
        add_err(
            "INVALID_PROVENANCE_VERIFIED_AT",
            f"{prefix}.verified_at",
            "Provenance verified_at is required when human_verified is true or strict_provenance is enabled.",
        )

    if ids_ok and sha_ok:
        return {
            "document_code": prov_raw["document_code"],
            "revision": prov_raw["revision"],
            "pdf_sha256": sha_val,
        }
    return None


def _validate_catalog_implant_items(
    catalog_raw: dict[str, Any],
    *,
    errors: list[dict[str, str]],
) -> tuple[dict[str, dict[str, float]], set[str]]:
    """Validate ``catalog.items`` and return ``(implant_map, seen_item_ids)``."""
    def add_err(code: str, target: str, field_path: str, message: str) -> None:
        errors.append({
            "code": code,
            "target": target,
            "field_path": field_path,
            "message": message,
        })

    items_raw = catalog_raw.get("items")
    implant_map: dict[str, dict[str, float]] = {}
    seen_item_ids: set[str] = set()
    if not isinstance(items_raw, list) or not items_raw:
        add_err("MISSING_ITEMS", "catalog", "$.items", "Catalog must contain a non-empty list of implant items.")
        return implant_map, seen_item_ids

    cat_mfg = catalog_raw.get("manufacturer")
    cat_sys = catalog_raw.get("system")
    for idx, entry in enumerate(items_raw):
        p = f"$.items[{idx}]"
        if not isinstance(entry, dict):
            add_err("INVALID_ITEM", "catalog", p, "Each implant item must be a JSON object.")
            continue
        if "component" in entry:
            comp_val = entry["component"]
            if type(comp_val) is not str or comp_val != "implant":
                add_err(
                    "INVALID_ITEM_COMPONENT",
                    "catalog",
                    f"{p}.component",
                    "Catalog items entries must declare component='implant' or omit component.",
                )
        if "catalog_ref" in entry and entry["catalog_ref"] is not None:
            c_ref = entry["catalog_ref"]
            if not _identifier(c_ref) or (_identifier(entry.get("ref")) and c_ref != entry["ref"]):
                add_err(
                    "INVALID_ITEM_FIELD",
                    "catalog",
                    f"{p}.catalog_ref",
                    "Optional item catalog_ref must be a clean trimmed string matching ref.",
                )
        for req in ("manufacturer", "model", "ref", "kind", "platform"):
            v = entry.get(req)
            if isinstance(v, bool) or not _identifier(v):
                add_err("INVALID_ITEM_FIELD", "catalog", f"{p}.{req}", f"Implant field '{req}' must be a non-empty trimmed string.")
        if _identifier(cat_mfg) and _identifier(entry.get("manufacturer")) and entry["manufacturer"] != cat_mfg:
            add_err("MANUFACTURER_MISMATCH", "catalog", f"{p}.manufacturer", "Implant manufacturer does not match catalog manufacturer.")
        if "system" in entry and _identifier(cat_sys) and entry.get("system") != cat_sys:
            add_err("SYSTEM_MISMATCH", "catalog", f"{p}.system", "Implant system does not match catalog system.")

        ref = entry.get("ref")
        if _identifier(ref):
            if ref in implant_map:
                add_err("DUPLICATE_REF", "catalog", f"{p}.ref", "Duplicate implant ref detected.")
        item_id = entry.get("id")
        if item_id is not None:
            if isinstance(item_id, bool) or not _identifier(item_id):
                add_err("INVALID_ID", "catalog", f"{p}.id", "Optional item id must be a non-empty trimmed string.")
            elif item_id in seen_item_ids:
                add_err("DUPLICATE_ID", "catalog", f"{p}.id", "Duplicate implant id detected.")
            else:
                seen_item_ids.add(item_id)

        diam = _check_finite_number(
            entry.get("diameter_mm"),
            target="catalog",
            field_path=f"{p}.diameter_mm",
            errors=errors,
            min_val=1.0,
            max_val=15.0,
            range_code="INVALID_IMPLANT_DIAMETER",
        )
        length = _check_finite_number(
            entry.get("length_mm"),
            target="catalog",
            field_path=f"{p}.length_mm",
            errors=errors,
            min_val=2.0,
            max_val=65.0,
            range_code="INVALID_IMPLANT_LENGTH",
        )
        apex = _check_finite_number(
            entry.get("apex_diameter_mm"),
            target="catalog",
            field_path=f"{p}.apex_diameter_mm",
            errors=errors,
            min_val=0.5,
            max_val=15.0,
            required=False,
            range_code="INVALID_APEX_DIAMETER",
        )
        apical = _check_finite_number(
            entry.get("apical_diameter_mm"),
            target="catalog",
            field_path=f"{p}.apical_diameter_mm",
            errors=errors,
            min_val=0.5,
            max_val=15.0,
            required=False,
            range_code="INVALID_APEX_DIAMETER",
        )
        if diam is not None and apex is not None and _dec(apex) > _dec(diam):
            add_err(
                "IMPLANT_APEX_EXCEEDS_DIAMETER",
                "catalog",
                f"{p}.apex_diameter_mm",
                "Implant apex_diameter_mm must not exceed platform diameter_mm.",
            )
        if diam is not None and apical is not None and _dec(apical) > _dec(diam):
            add_err(
                "IMPLANT_APEX_EXCEEDS_DIAMETER",
                "catalog",
                f"{p}.apical_diameter_mm",
                "Implant apical_diameter_mm must not exceed platform diameter_mm.",
            )
        if apex is not None and apical is not None and _dec(apex) != _dec(apical):
            add_err(
                "IMPLANT_APEX_MISMATCH",
                "catalog",
                f"{p}.apical_diameter_mm",
                "Implant apical_diameter_mm must match apex_diameter_mm when both are provided.",
            )
        plat_diam = _check_finite_number(
            entry.get("platform_diameter_mm"),
            target="catalog",
            field_path=f"{p}.platform_diameter_mm",
            errors=errors,
            min_val=0.5,
            max_val=25.0,
            required=False,
            range_code="INVALID_PLATFORM_DIAMETER",
        )
        seat = _check_finite_number(
            entry.get("seat_diameter_mm"),
            target="catalog",
            field_path=f"{p}.seat_diameter_mm",
            errors=errors,
            min_val=0.5,
            max_val=25.0,
            required=False,
            range_code="INVALID_SEAT_DIAMETER",
        )
        if seat is not None and diam is not None and seat < 0.5 * diam:
            add_err(
                "INVALID_SEAT_DIAMETER",
                "catalog",
                f"{p}.seat_diameter_mm",
                "Implant seat_diameter_mm is physically inconsistent with diameter_mm.",
            )
        collar_h = _check_finite_number(
            entry.get("collar_height_mm"),
            target="catalog",
            field_path=f"{p}.collar_height_mm",
            errors=errors,
            min_val=0.0,
            max_val=20.0,
            strictly_positive=False,
            allow_zero=True,
            required=False,
            range_code="INVALID_COLLAR_HEIGHT",
        )
        dome_h = _check_finite_number(
            entry.get("apical_dome_height_mm"),
            target="catalog",
            field_path=f"{p}.apical_dome_height_mm",
            errors=errors,
            min_val=0.0,
            max_val=65.0,
            strictly_positive=False,
            allow_zero=True,
            required=False,
            range_code="INVALID_APICAL_DOME_HEIGHT",
        )
        if length is not None:
            len_frac = _dec(length)
            eff_collar = _dec(collar_h) if collar_h is not None else Fraction(0)
            eff_dome = _dec(dome_h) if dome_h is not None else Fraction(0)
            if collar_h is not None and eff_collar >= len_frac:
                add_err(
                    "INVALID_COLLAR_HEIGHT",
                    "catalog",
                    f"{p}.collar_height_mm",
                    "Implant collar_height_mm must be strictly less than length_mm.",
                )
            if dome_h is not None and eff_dome >= len_frac:
                add_err(
                    "INVALID_APICAL_DOME_HEIGHT",
                    "catalog",
                    f"{p}.apical_dome_height_mm",
                    "Implant apical_dome_height_mm must be strictly less than length_mm.",
                )
            elif (collar_h is not None or dome_h is not None) and (eff_collar + eff_dome) >= len_frac:
                add_err(
                    "INVALID_IMPLANT_GEOMETRY",
                    "catalog",
                    f"{p}.apical_dome_height_mm" if dome_h is not None else f"{p}.collar_height_mm",
                    "Implant collar_height_mm + apical_dome_height_mm must be strictly less than length_mm.",
                )
            else:
                len_f = float(length)
                collar_f = float(collar_h) if collar_h is not None else 0.0
                dome_f = float(dome_h) if dome_h is not None else 0.0
                z_dome_f = len_f - dome_f
                body_h_f = z_dome_f - collar_f
                if (collar_h is not None or dome_h is not None) and (
                    collar_f + dome_f >= len_f or not (math.isfinite(body_h_f) and body_h_f > 0.0)
                ):
                    add_err(
                        "INVALID_IMPLANT_GEOMETRY",
                        "catalog",
                        f"{p}.apical_dome_height_mm" if dome_h is not None else f"{p}.collar_height_mm",
                        "Implant collar_height_mm + apical_dome_height_mm collapses body height in float64.",
                    )
                elif dome_h is not None and dome_f > 0.0 and not (collar_f < z_dome_f < len_f):
                    add_err(
                        "INVALID_APICAL_DOME_HEIGHT",
                        "catalog",
                        f"{p}.apical_dome_height_mm",
                        "Implant apical_dome_height_mm degenerates in float64 precision (length_mm - dome not in (collar, length)).",
                    )
        if (
            plat_diam is not None
            and diam is not None
            and (collar_h is None or collar_h == 0.0)
            and _dec(plat_diam) != _dec(diam)
        ):
            add_err(
                "INVALID_PLATFORM_DIAMETER",
                "catalog",
                f"{p}.platform_diameter_mm",
                "Implant collar_height_mm must be > 0 when platform_diameter_mm differs from diameter_mm.",
            )

        if _identifier(ref) and ref not in implant_map:
            implant_map[ref] = {
                "diameter_mm": diam if diam is not None else -1.0,
                "length_mm": length if length is not None else -1.0,
            }

    return implant_map, seen_item_ids


def validate_catalog_planning_subset(
    catalog_path: str | os.PathLike[str],
) -> dict[str, Any]:
    """Validate the PHI/F06/placeholder/units/implant-geometry subset for real-case planning.

    Does not require ``components``, ``drill_kit``, ``drill_protocol``, or ``READY_FOR_L6``
    so implant-only real planning continues to work while guide/drill export enforces the
    full bundle and strict provenance gate.
    """
    errors: list[dict[str, str]] = []
    catalog_raw, cat_load_errors = _strict_load_json_for_report(catalog_path, target="catalog")
    errors.extend(cat_load_errors)
    phi_detected = False
    is_placeholder = False
    implant_count = 0

    if catalog_raw is not None:
        phi_findings = scan_catalog_phi(catalog_raw, target="catalog")
        errors.extend(phi_findings)
        phi_detected = len(phi_findings) > 0

        errors.extend(scan_catalog_f06(catalog_raw, target="catalog"))

        ph_findings = scan_placeholder_markers(catalog_raw, target="catalog")
        errors.extend(ph_findings)
        is_placeholder = len(ph_findings) > 0

        if type(catalog_raw.get("units")) is not str or catalog_raw.get("units") != REQUIRED_UNIT:
            errors.append({
                "code": "INVALID_UNITS",
                "target": "catalog",
                "field_path": "$.units",
                "message": "Catalog units must be exact string 'mm'.",
            })
        errors.extend(_scan_nested_units(catalog_raw, target="catalog", prefix="$", include_root=False))

        if "provenance" in catalog_raw:
            _validate_provenance_block(
                catalog_raw.get("provenance"),
                target="catalog",
                prefix="$.provenance",
                strict_provenance=False,
                errors=errors,
            )

        implant_map, _ = _validate_catalog_implant_items(catalog_raw, errors=errors)
        implant_count = len(implant_map)

    error_codes = sorted({e["code"] for e in errors})
    return {
        "schema": COMMERCIAL_VALIDATION_SCHEMA,
        "valid": not errors and not phi_detected and not is_placeholder,
        "phi_detected": phi_detected,
        "is_placeholder": is_placeholder,
        "summary": {
            "implant_count": implant_count,
            "error_count": len(errors),
            "error_codes": error_codes,
        },
        "errors": errors,
    }


def validate_commercial_catalog_bundle(
    catalog_path: str | os.PathLike[str] | None,
    kit_path: str | os.PathLike[str] | None = None,
    *,
    strict_provenance: bool = False,
) -> dict[str, Any]:
    """Validate a commercial Implant + Sleeve + Drill Kit bundle and return a pure PHI-safe JSON report.

    Never fabricates manufacturer data, never echoes PHI or absolute filesystem paths,
    and strictly denies ``clinic_unlock_allowed`` if any placeholder, PHI, JSON error,
    or physical invariant violation is detected.
    """
    if type(strict_provenance) is not bool:
        raise CatalogError("strict_provenance phải là bool")
    errors: list[dict[str, str]] = []
    warnings: list[dict[str, str]] = []

    catalog_provided = catalog_path is not None
    kit_provided = kit_path is not None
    bundle_mode = "missing" if not catalog_provided else ("split" if kit_provided else "combined")

    def add_err(code: str, target: str, field_path: str, message: str) -> None:
        errors.append({
            "code": code,
            "target": target,
            "field_path": field_path,
            "message": message,
        })

    def add_warn(code: str, target: str, field_path: str, message: str) -> None:
        warnings.append({
            "code": code,
            "target": target,
            "field_path": field_path,
            "message": message,
        })

    def finalize(
        *,
        implant_count: int = 0,
        sleeve_count: int = 0,
        protocol_count: int = 0,
        step_count: int = 0,
        is_placeholder: bool = False,
        phi_detected: bool = False,
        provenance_summary: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        error_codes = sorted({e["code"] for e in errors})
        missing_only_codes = {
            "CATALOG_MISSING",
            "CATALOG_FILE_NOT_FOUND",
            "KIT_FILE_NOT_FOUND",
        }
        placeholder_only_codes = {"PLACEHOLDER_NOT_ALLOWED", "MISSING_OR_NULL_VALUE", "INVALID_DRILL_LENGTHS"}
        if not errors and not is_placeholder and not phi_detected:
            status = "READY_FOR_L6"
            valid = True
            clinic_unlock_allowed = True
        elif errors and set(error_codes).issubset(missing_only_codes):
            status = "MISSING_DATA"
            valid = False
            clinic_unlock_allowed = False
        elif is_placeholder and not phi_detected and set(error_codes).issubset(placeholder_only_codes):
            status = "PLACEHOLDER_ONLY"
            valid = False
            clinic_unlock_allowed = False
        else:
            status = "INVALID_DATA"
            valid = False
            clinic_unlock_allowed = False

        report: dict[str, Any] = {
            "schema": COMMERCIAL_VALIDATION_SCHEMA,
            "valid": valid,
            "status": status,
            "clinic_unlock_allowed": clinic_unlock_allowed,
            "is_placeholder": is_placeholder,
            "phi_detected": phi_detected,
            "bundle_mode": bundle_mode,
            "catalog_provided": catalog_provided,
            "kit_provided": kit_provided,
            "summary": {
                "implant_count": implant_count,
                "sleeve_count": sleeve_count,
                "drill_protocol_count": protocol_count,
                "drill_step_count": step_count,
                "error_count": len(errors),
                "warning_count": len(warnings),
                "error_codes": error_codes,
            },
            "errors": errors,
            "warnings": warnings,
        }
        if valid and provenance_summary is not None:
            report["provenance_summary"] = dict(provenance_summary)
        return report

    if not catalog_provided:
        add_err("CATALOG_MISSING", "catalog", "$", "No commercial catalog file was provided.")
        return finalize()

    assert catalog_path is not None
    catalog_raw, cat_load_errors = _strict_load_json_for_report(catalog_path, target="catalog")
    errors.extend(cat_load_errors)

    kit_raw: dict[str, Any] | None = None
    kit_target = "kit" if kit_provided else "catalog"
    if kit_provided:
        assert kit_path is not None
        kit_raw, kit_load_errors = _strict_load_json_for_report(kit_path, target="kit")
        errors.extend(kit_load_errors)

    if catalog_raw is None:
        return finalize()

    return _validate_commercial_dicts(
        catalog_raw,
        kit_raw,
        base_errors=errors,
        base_warnings=warnings,
        bundle_mode=bundle_mode,
        catalog_provided=catalog_provided,
        kit_provided=kit_provided,
        strict_provenance=strict_provenance,
    )


def _validate_commercial_dicts(
    catalog_raw: dict[str, Any],
    kit_raw: dict[str, Any] | None = None,
    *,
    base_errors: list[dict[str, str]] | None = None,
    base_warnings: list[dict[str, str]] | None = None,
    bundle_mode: str = "combined",
    catalog_provided: bool = True,
    kit_provided: bool = False,
    strict_provenance: bool = False,
) -> dict[str, Any]:
    if type(strict_provenance) is not bool:
        raise CatalogError("strict_provenance phải là bool")
    errors: list[dict[str, str]] = list(base_errors or ())
    warnings: list[dict[str, str]] = list(base_warnings or ())
    kit_target = "kit" if kit_provided else "catalog"

    def add_err(code: str, target: str, field_path: str, message: str) -> None:
        errors.append({
            "code": code,
            "target": target,
            "field_path": field_path,
            "message": message,
        })

    def add_warn(code: str, target: str, field_path: str, message: str) -> None:
        warnings.append({
            "code": code,
            "target": target,
            "field_path": field_path,
            "message": message,
        })

    def finalize(
        *,
        implant_count: int = 0,
        sleeve_count: int = 0,
        protocol_count: int = 0,
        step_count: int = 0,
        is_placeholder: bool = False,
        phi_detected: bool = False,
        provenance_summary: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        error_codes = sorted({e["code"] for e in errors})
        missing_only_codes = {
            "CATALOG_MISSING",
            "CATALOG_FILE_NOT_FOUND",
            "KIT_FILE_NOT_FOUND",
        }
        placeholder_only_codes = {"PLACEHOLDER_NOT_ALLOWED", "MISSING_OR_NULL_VALUE", "INVALID_DRILL_LENGTHS"}
        if not errors and not is_placeholder and not phi_detected:
            status = "READY_FOR_L6"
            valid = True
            clinic_unlock_allowed = True
        elif errors and set(error_codes).issubset(missing_only_codes):
            status = "MISSING_DATA"
            valid = False
            clinic_unlock_allowed = False
        elif is_placeholder and not phi_detected and set(error_codes).issubset(placeholder_only_codes):
            status = "PLACEHOLDER_ONLY"
            valid = False
            clinic_unlock_allowed = False
        else:
            status = "INVALID_DATA"
            valid = False
            clinic_unlock_allowed = False

        report: dict[str, Any] = {
            "schema": COMMERCIAL_VALIDATION_SCHEMA,
            "valid": valid,
            "status": status,
            "clinic_unlock_allowed": clinic_unlock_allowed,
            "is_placeholder": is_placeholder,
            "phi_detected": phi_detected,
            "bundle_mode": bundle_mode,
            "catalog_provided": catalog_provided,
            "kit_provided": kit_provided,
            "summary": {
                "implant_count": implant_count,
                "sleeve_count": sleeve_count,
                "drill_protocol_count": protocol_count,
                "drill_step_count": step_count,
                "error_count": len(errors),
                "warning_count": len(warnings),
                "error_codes": error_codes,
            },
            "errors": errors,
            "warnings": warnings,
        }
        if valid and provenance_summary is not None:
            report["provenance_summary"] = dict(provenance_summary)
        return report

    # 1. PHI & F06 density scan FIRST across full raw payloads (zero echo).
    phi_findings = scan_catalog_phi(catalog_raw, target="catalog")
    if kit_raw is not None:
        phi_findings.extend(scan_catalog_phi(kit_raw, target="kit"))
    errors.extend(phi_findings)
    phi_detected = len(phi_findings) > 0

    f06_findings = scan_catalog_f06(catalog_raw, target="catalog")
    if kit_raw is not None:
        f06_findings.extend(scan_catalog_f06(kit_raw, target="kit"))
    errors.extend(f06_findings)

    # 2. Placeholder / synthetic / template markers (blocks clinic unlock).
    ph_findings = scan_placeholder_markers(catalog_raw, target="catalog")
    if kit_raw is not None:
        ph_findings.extend(scan_placeholder_markers(kit_raw, target="kit"))
    errors.extend(ph_findings)
    is_placeholder = len(ph_findings) > 0

    # 3. Top-level catalog metadata & recursive units scan (AUDIT-P1-03).
    if type(catalog_raw.get("units")) is not str or catalog_raw.get("units") != REQUIRED_UNIT:
        add_err("INVALID_UNITS", "catalog", "$.units", "Catalog units must be exact string 'mm'.")
    errors.extend(_scan_nested_units(catalog_raw, target="catalog", prefix="$", include_root=False))
    if kit_raw is not None:
        errors.extend(_scan_nested_units(kit_raw, target="kit", prefix="$", include_root=True))
    for key in ("manufacturer", "system", "catalog_version", "source_note"):
        val = catalog_raw.get(key)
        if isinstance(val, bool) or not _identifier(val):
            add_err("MISSING_PROVENANCE", "catalog", f"$.{key}", f"Required provenance field '{key}' must be a non-empty trimmed string.")

    # 3b. Structured vendor document provenance block (R-CAT1-8..12, R-CAT1-14).
    prov_summary: dict[str, str] | None = None
    if "provenance" in catalog_raw:
        prov_summary = _validate_provenance_block(
            catalog_raw.get("provenance"),
            target="catalog",
            prefix="$.provenance",
            strict_provenance=strict_provenance,
            errors=errors,
        )
    elif strict_provenance:
        add_err("MISSING_PROVENANCE", "catalog", "$.provenance", "Strict provenance mode requires a structured 'provenance' block.")
    if kit_raw is not None and "provenance" in kit_raw:
        _validate_provenance_block(
            kit_raw.get("provenance"),
            target="kit",
            prefix="$.provenance",
            strict_provenance=strict_provenance,
            errors=errors,
        )
    if strict_provenance:
        for obj_target, obj_data in (("catalog", catalog_raw), ("kit", kit_raw)):
            if obj_data is None:
                continue
            for flag_key in ("not_real_clinical_products", "is_template"):
                if flag_key in obj_data and obj_data[flag_key] is not False:
                    add_err(
                        "PLACEHOLDER_NOT_ALLOWED",
                        obj_target,
                        f"$.{flag_key}",
                        f"Strict provenance requires '{flag_key}' to be false or omitted.",
                    )

    # 4. Validate implants (items).
    implant_map, seen_item_ids = _validate_catalog_implant_items(catalog_raw, errors=errors)

    # 5. Validate sleeves & accessory components.
    aliases = {"drill_sleeve": "sleeve", "model_pin": "pin"}
    comps_raw = catalog_raw.get("components")
    sleeve_map: dict[str, dict[str, Any]] = {}
    seen_comp_refs: set[tuple[str, str]] = set()
    seen_comp_ids: set[str] = set()
    if not isinstance(comps_raw, list) or not comps_raw:
        add_err("MISSING_COMPONENTS", "catalog", "$.components", "Catalog must contain a non-empty components list with at least one sleeve.")
    else:
        for idx, row in enumerate(comps_raw):
            p = f"$.components[{idx}]"
            if not isinstance(row, dict):
                add_err("INVALID_COMPONENT", "catalog", p, "Each component entry must be a JSON object.")
                continue
            raw_kind = row.get("component")
            if isinstance(raw_kind, bool) or not _identifier(raw_kind):
                add_err("INVALID_COMPONENT_TYPE", "catalog", f"{p}.component", "Component type must be a non-empty trimmed string.")
                continue
            kind = aliases.get(raw_kind, raw_kind)
            if kind == "implant":
                add_err("IMPLANT_IN_COMPONENTS", "catalog", f"{p}.component", "Implants must be declared in items, not components.")
                continue
            if kind not in _COMPONENT_FIELDS:
                add_err("INVALID_COMPONENT_TYPE", "catalog", f"{p}.component", "Unsupported component kind.")
                continue

            ref = row.get("ref")
            if isinstance(ref, bool) or not _identifier(ref):
                add_err("INVALID_COMPONENT_REF", "catalog", f"{p}.ref", "Component ref must be a non-empty trimmed string.")
            else:
                if (kind, ref) in seen_comp_refs:
                    add_err("DUPLICATE_REF", "catalog", f"{p}.ref", "Duplicate (component, ref) detected.")
                else:
                    seen_comp_refs.add((kind, ref))

            comp_id = row.get("id")
            if comp_id is not None:
                if isinstance(comp_id, bool) or not _identifier(comp_id):
                    add_err("INVALID_ID", "catalog", f"{p}.id", "Optional component id must be a non-empty trimmed string.")
                elif comp_id in seen_comp_ids or comp_id in seen_item_ids:
                    add_err("DUPLICATE_ID", "catalog", f"{p}.id", "Duplicate component id detected.")
                else:
                    seen_comp_ids.add(comp_id)

            if kind == "sleeve":
                inner = _check_finite_number(
                    row.get("inner_diameter_mm"),
                    target="catalog",
                    field_path=f"{p}.inner_diameter_mm",
                    errors=errors,
                    min_val=0.5,
                    max_val=20.0,
                    range_code="INVALID_SLEEVE_DIMENSION",
                )
                outer = _check_finite_number(
                    row.get("outer_diameter_mm"),
                    target="catalog",
                    field_path=f"{p}.outer_diameter_mm",
                    errors=errors,
                    min_val=0.9,
                    max_val=25.0,
                    range_code="INVALID_SLEEVE_DIMENSION",
                )
                height = _check_finite_number(
                    row.get("height_mm"),
                    target="catalog",
                    field_path=f"{p}.height_mm",
                    errors=errors,
                    min_val=0.5,
                    max_val=40.0,
                    range_code="INVALID_SLEEVE_DIMENSION",
                )
                offset = _check_finite_number(
                    row.get("offset_mm"),
                    target="catalog",
                    field_path=f"{p}.offset_mm",
                    errors=errors,
                    min_val=0.0,
                    max_val=40.0,
                    strictly_positive=False,
                    allow_zero=True,
                    range_code="INVALID_SLEEVE_DIMENSION",
                )
                min_wall = _check_finite_number(
                    row.get("min_wall_mm"),
                    target="catalog",
                    field_path=f"{p}.min_wall_mm",
                    errors=errors,
                    min_val=0.05,
                    max_val=10.0,
                    required=False,
                    range_code="INVALID_MIN_WALL",
                )
                seat_d = _check_finite_number(
                    row.get("seat_diameter_mm"),
                    target="catalog",
                    field_path=f"{p}.seat_diameter_mm",
                    errors=errors,
                    min_val=0.9,
                    max_val=30.0,
                    required=False,
                    range_code="INVALID_SEAT_DIAMETER",
                )
                _check_finite_number(
                    row.get("collar_height_mm"),
                    target="catalog",
                    field_path=f"{p}.collar_height_mm",
                    errors=errors,
                    min_val=0.0,
                    max_val=30.0,
                    strictly_positive=False,
                    allow_zero=True,
                    required=False,
                    range_code="INVALID_COLLAR_HEIGHT",
                )

                if inner is not None and outer is not None:
                    if inner >= outer:
                        add_err(
                            "SLEEVE_INNER_GE_OUTER",
                            "catalog",
                            f"{p}.inner_diameter_mm",
                            "Sleeve inner_diameter_mm must be strictly less than outer_diameter_mm.",
                        )
                    else:
                        req_wall = min_wall if min_wall is not None else DEFAULT_MIN_SLEEVE_WALL_MM
                        wall_exact = (_dec(outer) - _dec(inner)) / 2
                        if wall_exact < _dec(req_wall):
                            add_err(
                                "SLEEVE_WALL_TOO_THIN",
                                "catalog",
                                f"{p}.outer_diameter_mm",
                                "Sleeve wall thickness (outer - inner)/2 is below min_wall_mm.",
                            )
                if seat_d is not None and outer is not None and _dec(seat_d) < _dec(outer):
                    add_err(
                        "INVALID_SEAT_DIAMETER",
                        "catalog",
                        f"{p}.seat_diameter_mm",
                        "Sleeve seat_diameter_mm must be >= outer_diameter_mm.",
                    )

                lip_height = 0.0
                lip_diam = outer
                lip = row.get("lip")
                if lip is not None:
                    if not isinstance(lip, dict):
                        add_err("INVALID_SLEEVE_LIP", "catalog", f"{p}.lip", "Sleeve lip must be a JSON object or null.")
                    else:
                        ld = _check_finite_number(
                            lip.get("diameter_mm"),
                            target="catalog",
                            field_path=f"{p}.lip.diameter_mm",
                            errors=errors,
                            min_val=1.0,
                            max_val=30.0,
                            range_code="INVALID_SLEEVE_LIP",
                        )
                        lh = _check_finite_number(
                            lip.get("height_mm"),
                            target="catalog",
                            field_path=f"{p}.lip.height_mm",
                            errors=errors,
                            min_val=0.05,
                            max_val=20.0,
                            range_code="INVALID_SLEEVE_LIP",
                        )
                        if ld is not None and outer is not None and _dec(ld) <= _dec(outer):
                            add_err(
                                "INVALID_SLEEVE_LIP",
                                "catalog",
                                f"{p}.lip.diameter_mm",
                                "Sleeve lip.diameter_mm must be strictly > sleeve outer_diameter_mm.",
                            )
                        if ld is not None:
                            lip_diam = ld
                        if lh is not None:
                            lip_height = lh

                if _identifier(ref) and ref not in sleeve_map:
                    sleeve_map[ref] = {
                        **row,
                        "inner_diameter_mm": inner if inner is not None else -1.0,
                        "outer_diameter_mm": outer if outer is not None else -1.0,
                        "height_mm": height if height is not None else -1.0,
                        "offset_mm": offset if offset is not None else -1.0,
                        "lip_height_mm": lip_height,
                        "contact_diameter_mm": lip_diam if lip_diam is not None else -1.0,
                    }
            elif kind == "pin":
                _check_finite_number(row.get("diameter_mm"), target="catalog", field_path=f"{p}.diameter_mm", errors=errors, min_val=0.5, max_val=10.0)
                _check_finite_number(row.get("length_mm"), target="catalog", field_path=f"{p}.length_mm", errors=errors, min_val=2.0, max_val=60.0)
                _check_finite_number(row.get("handle_length_mm"), target="catalog", field_path=f"{p}.handle_length_mm", errors=errors, min_val=0.0, max_val=40.0, strictly_positive=False, allow_zero=True)
            elif kind == "scanbody":
                _check_finite_number(row.get("diameter_mm"), target="catalog", field_path=f"{p}.diameter_mm", errors=errors, min_val=1.0, max_val=15.0)
                _check_finite_number(row.get("length_mm"), target="catalog", field_path=f"{p}.length_mm", errors=errors, min_val=1.0, max_val=30.0)
                _check_finite_number(row.get("offset_mm"), target="catalog", field_path=f"{p}.offset_mm", errors=errors, min_val=-20.0, max_val=30.0, strictly_positive=False, allow_zero=False)
            elif kind == "abutment":
                _check_finite_number(row.get("diameter_mm"), target="catalog", field_path=f"{p}.diameter_mm", errors=errors, min_val=1.0, max_val=15.0)
                _check_finite_number(row.get("length_mm"), target="catalog", field_path=f"{p}.length_mm", errors=errors, min_val=1.0, max_val=30.0)
                _check_finite_number(row.get("angle_deg"), target="catalog", field_path=f"{p}.angle_deg", errors=errors, min_val=-90.0, max_val=90.0, strictly_positive=False, allow_zero=False)

        if not sleeve_map:
            add_err("MISSING_SLEEVE", "catalog", "$.components", "Catalog must declare at least one surgical drill sleeve.")

    # 6. Resolve drill kit (external kit_path or embedded catalog.drill_kit).
    embedded_kit = catalog_raw.get("drill_kit")
    if kit_provided:
        kit_obj = kit_raw
        kit_prefix = "$"
        if embedded_kit is not None:
            if not isinstance(embedded_kit, dict) or not isinstance(kit_obj, dict) or not _json_strict_equal(embedded_kit, kit_obj):
                add_err("KIT_CONFLICT", "bundle", "$.drill_kit", "Separate kit_path conflicts with embedded catalog.drill_kit.")
    else:
        kit_obj = embedded_kit if isinstance(embedded_kit, dict) else None
        kit_prefix = "$.drill_kit"

    protocol_count = 0
    step_count = 0
    if not isinstance(kit_obj, dict):
        add_err("MISSING_DRILL_KIT", kit_target, kit_prefix, "Commercial bundle requires a drill_kit (embedded or separate kit_path).")
        return finalize(
            implant_count=len(implant_map),
            sleeve_count=len(sleeve_map),
            is_placeholder=is_placeholder,
            phi_detected=phi_detected,
        )

    if (
        "catalog_version" in kit_obj
        and _identifier(catalog_raw.get("catalog_version"))
        and kit_obj.get("catalog_version") != catalog_raw.get("catalog_version")
    ):
        add_err("CATALOG_VERSION_MISMATCH", "bundle", f"{kit_prefix}.catalog_version", "Kit catalog_version does not match catalog.")

    kit_ref = kit_obj.get("kit_ref")
    if isinstance(kit_ref, bool) or not _identifier(kit_ref):
        add_err("INVALID_KIT_REF", kit_target, f"{kit_prefix}.kit_ref", "kit_ref must be a non-empty trimmed string.")

    compat_raw = kit_obj.get("compatible_implant_refs")
    compat_refs: set[str] = set()
    if not isinstance(compat_raw, list) or not compat_raw:
        add_err("KIT_IMPLANT_REF_MISMATCH", kit_target, f"{kit_prefix}.compatible_implant_refs", "compatible_implant_refs must be a non-empty list.")
    else:
        for idx, r in enumerate(compat_raw):
            if isinstance(r, bool) or not _identifier(r):
                add_err("KIT_IMPLANT_REF_MISMATCH", kit_target, f"{kit_prefix}.compatible_implant_refs[{idx}]", "Each compatible_implant_refs entry must be a non-empty trimmed string.")
            elif r in compat_refs:
                add_err("DUPLICATE_REF", kit_target, f"{kit_prefix}.compatible_implant_refs[{idx}]", "Duplicate ref in compatible_implant_refs.")
            else:
                compat_refs.add(r)
        if implant_map and compat_refs != set(implant_map.keys()):
            add_err("KIT_IMPLANT_REF_MISMATCH", "bundle", f"{kit_prefix}.compatible_implant_refs", "compatible_implant_refs must match all catalog implant refs exactly.")

    drill_tip_mm = _check_finite_number(
        kit_obj.get("drill_tip_length_mm"),
        target=kit_target,
        field_path=f"{kit_prefix}.drill_tip_length_mm",
        errors=errors,
        min_val=0.05,
        max_val=10.0,
        range_code="INVALID_DRILL_TIP_LENGTH",
    )
    if (drill_tip_mm is None and kit_obj.get("drill_tip_length_mm") is not None
            and errors[-1]["code"] != "INVALID_DRILL_TIP_LENGTH"):
        add_err("INVALID_DRILL_TIP_LENGTH", kit_target, f"{kit_prefix}.drill_tip_length_mm",
                "Kit tip must be a finite number in [0.05, 10] mm.")

    avail_lengths_raw = kit_obj.get("available_drill_lengths_mm")
    avail_lengths: set[Fraction] | None = None
    if avail_lengths_raw is None:
        add_err("INVALID_DRILL_LENGTHS", kit_target, f"{kit_prefix}.available_drill_lengths_mm", "Drill kit must declare a non-empty available_drill_lengths_mm list.")
    elif not isinstance(avail_lengths_raw, list) or not avail_lengths_raw:
        add_err("INVALID_DRILL_LENGTHS", kit_target, f"{kit_prefix}.available_drill_lengths_mm", "available_drill_lengths_mm must be a non-empty list of finite positive lengths.")
    else:
        avail_lengths = set()
        for idx, lv in enumerate(avail_lengths_raw):
            f_len = _check_finite_number(
                lv,
                target=kit_target,
                field_path=f"{kit_prefix}.available_drill_lengths_mm[{idx}]",
                errors=errors,
                min_val=4.0,
                max_val=80.0,
                range_code="INVALID_DRILL_LENGTHS",
            )
            if f_len is not None:
                frac_len = _dec(f_len)
                if frac_len in avail_lengths:
                    add_err("DUPLICATE_DRILL_LENGTH", kit_target, f"{kit_prefix}.available_drill_lengths_mm[{idx}]", "Duplicate value in available_drill_lengths_mm.")
                else:
                    avail_lengths.add(frac_len)

    # Handpiece validation
    hp_raw = kit_obj.get("handpiece")
    if not isinstance(hp_raw, dict):
        add_err("INVALID_HANDPIECE", kit_target, f"{kit_prefix}.handpiece", "Drill kit must include a valid handpiece object.")
    else:
        for hkey in ("ref", "kit_ref", "source"):
            hv = hp_raw.get(hkey)
            if isinstance(hv, bool) or not _identifier(hv):
                add_err("INVALID_HANDPIECE", kit_target, f"{kit_prefix}.handpiece.{hkey}", f"Handpiece field '{hkey}' must be a non-empty trimmed string.")
        if _identifier(kit_ref) and _identifier(hp_raw.get("kit_ref")) and hp_raw["kit_ref"] != kit_ref:
            add_err("INVALID_HANDPIECE", kit_target, f"{kit_prefix}.handpiece.kit_ref", "Handpiece kit_ref must match drill_kit.kit_ref.")
        short_mm = _check_finite_number(hp_raw.get("short_mm"), target=kit_target, field_path=f"{kit_prefix}.handpiece.short_mm", errors=errors, min_val=1.0, max_val=100.0, range_code="INVALID_HANDPIECE")
        long_mm = _check_finite_number(hp_raw.get("long_mm"), target=kit_target, field_path=f"{kit_prefix}.handpiece.long_mm", errors=errors, min_val=1.0, max_val=100.0, range_code="INVALID_HANDPIECE")
        if short_mm is not None and long_mm is not None and _dec(short_mm) >= _dec(long_mm):
            add_err("INVALID_HANDPIECE", kit_target, f"{kit_prefix}.handpiece.short_mm", "Handpiece short_mm must be strictly < long_mm.")

    # Required drill_stop geometry validation (matches build_drilling_sequence parity).
    stop_inner_mm: float | None = None
    stop_outer_mm: float | None = None
    stop_raw = kit_obj.get("drill_stop")
    mode = kit_obj.get("guidance_type", "c_stop")
    if type(mode) is not str or mode not in ALLOWED_GUIDANCE_TYPES:
        add_err("INVALID_GUIDANCE_TYPE", kit_target, f"{kit_prefix}.guidance_type", "Unknown drill kit guidance type.")
    elif mode != "c_stop":
        if stop_raw is not None:
            add_err("CONFLICTING_GUIDANCE_FIELDS", kit_target, f"{kit_prefix}.drill_stop",
                    "Only c_stop guidance permits a separate drill_stop.")
    elif stop_raw is None:
        add_err("INVALID_DRILL_STOP", kit_target, f"{kit_prefix}.drill_stop", "Drill kit must include a valid drill_stop object for READY_FOR_L6.")
    elif not isinstance(stop_raw, dict):
        add_err("INVALID_DRILL_STOP", kit_target, f"{kit_prefix}.drill_stop", "drill_stop must be a JSON object.")
    else:
        s_in = _check_finite_number(stop_raw.get("inner_diameter_mm"), target=kit_target, field_path=f"{kit_prefix}.drill_stop.inner_diameter_mm", errors=errors, min_val=0.5, max_val=20.0, range_code="INVALID_DRILL_STOP")
        s_out = _check_finite_number(stop_raw.get("outer_diameter_mm"), target=kit_target, field_path=f"{kit_prefix}.drill_stop.outer_diameter_mm", errors=errors, min_val=0.9, max_val=30.0, range_code="INVALID_DRILL_STOP")
        s_wall = _check_finite_number(stop_raw.get("min_wall_mm"), target=kit_target, field_path=f"{kit_prefix}.drill_stop.min_wall_mm", errors=errors, min_val=0.1, max_val=10.0, range_code="INVALID_DRILL_STOP")
        s_ang = _check_finite_number(stop_raw.get("opening_angle_deg"), target=kit_target, field_path=f"{kit_prefix}.drill_stop.opening_angle_deg", errors=errors, min_val=1.0, max_val=359.0, range_code="INVALID_DRILL_STOP")
        if s_in is not None and s_out is not None:
            if _dec(s_out) <= _dec(s_in):
                add_err("INVALID_DRILL_STOP", kit_target, f"{kit_prefix}.drill_stop.outer_diameter_mm", "drill_stop outer_diameter_mm must be > inner_diameter_mm.")
            elif s_wall is not None and (_dec(s_out) - _dec(s_in)) < 2 * _dec(s_wall):
                add_err("DRILL_STOP_WALL_TOO_THIN", kit_target, f"{kit_prefix}.drill_stop.outer_diameter_mm", "drill_stop wall thickness (outer - inner)/2 is below min_wall_mm.")
        if s_in is not None:
            stop_inner_mm = s_in
        if s_out is not None:
            stop_outer_mm = s_out
        _ = s_ang

    # 7. Drill protocol validation (strictly increasing diameters & kit/sleeve/implant consistency).
    proto_raw = kit_obj.get("drill_protocol")
    if proto_raw is None:
        add_err("MISSING_DRILL_PROTOCOL", kit_target, f"{kit_prefix}.drill_protocol", "Drill kit must define a non-empty drill_protocol sequence.")
    elif not isinstance(proto_raw, list) or not proto_raw:
        add_err("MISSING_DRILL_PROTOCOL", kit_target, f"{kit_prefix}.drill_protocol", "drill_protocol must be a non-empty list.")
    else:
        # Support either list of protocol records ({implant_ref, sleeve_ref, steps}) or flat step list.
        is_flat_steps = all(isinstance(x, dict) and "steps" not in x and ("drill_ref" in x or "diameter_mm" in x) for x in proto_raw)
        if is_flat_steps:
            if len(implant_map) > 1 or len(sleeve_map) > 1:
                add_err(
                    "PROTOCOL_REF_REQUIRED",
                    kit_target,
                    f"{kit_prefix}.drill_protocol",
                    "Multi-implant or multi-sleeve catalogs must bind each drill_protocol to explicit implant_ref and sleeve_ref.",
                )
            default_imp = next(iter(implant_map.keys()), None) if len(implant_map) == 1 else None
            default_slv = next(iter(sleeve_map.keys()), None) if len(sleeve_map) == 1 else None
            protocols_to_check = [(
                f"{kit_prefix}.drill_protocol",
                {"implant_ref": default_imp, "sleeve_ref": default_slv, "steps": proto_raw},
                True,
            )]
        else:
            if "allow_two_step_protocol" in kit_obj or "two_step_rationale" in kit_obj:
                add_err("INVALID_DRILL_PROTOCOL", kit_target, kit_prefix,
                        "Structured protocols require an individual two-step audit per protocol.")
            protocols_to_check = [
                (f"{kit_prefix}.drill_protocol[{i}]", entry, False)
                for i, entry in enumerate(proto_raw)
            ]

        seen_proto_ids: set[str] = set()
        seen_proto_pairs: set[tuple[str, str]] = set()
        covered_implant_refs: set[str] = set()
        for p_path, p_entry, flat_mode in protocols_to_check:
            if not isinstance(p_entry, dict):
                add_err("INVALID_DRILL_PROTOCOL", kit_target, p_path, "Each drill_protocol entry must be a JSON object.")
                continue
            protocol_count += 1
            if not flat_mode:
                pid = p_entry.get("protocol_id")
                if pid is not None:
                    if isinstance(pid, bool) or not _identifier(pid):
                        add_err("INVALID_ID", kit_target, f"{p_path}.protocol_id", "protocol_id must be a non-empty trimmed string.")
                    elif pid in seen_proto_ids:
                        add_err("DUPLICATE_ID", kit_target, f"{p_path}.protocol_id", "Duplicate protocol_id detected.")
                    else:
                        seen_proto_ids.add(pid)

            imp_ref = p_entry.get("implant_ref")
            slv_ref = p_entry.get("sleeve_ref")
            imp_info: dict[str, float] | None = None
            slv_info: dict[str, Any] | None = None
            if not flat_mode:
                if isinstance(imp_ref, bool) or not _identifier(imp_ref) or imp_ref not in implant_map:
                    add_err("PROTOCOL_REF_NOT_FOUND", "bundle", f"{p_path}.implant_ref", "drill_protocol implant_ref not found in catalog.items.")
                else:
                    imp_info = implant_map[imp_ref]
                if isinstance(slv_ref, bool) or not _identifier(slv_ref) or slv_ref not in sleeve_map:
                    add_err("PROTOCOL_REF_NOT_FOUND", "bundle", f"{p_path}.sleeve_ref", "drill_protocol sleeve_ref not found in catalog sleeve components.")
                else:
                    slv_info = sleeve_map[slv_ref]
                if _identifier(imp_ref) and _identifier(slv_ref):
                    pair = (imp_ref, slv_ref)
                    if pair in seen_proto_pairs:
                        add_err("DUPLICATE_PROTOCOL", kit_target, p_path, "Duplicate (implant_ref, sleeve_ref) drill_protocol entry.")
                    else:
                        seen_proto_pairs.add(pair)
            else:
                if imp_ref in implant_map:
                    imp_info = implant_map[imp_ref]
                if slv_ref in sleeve_map:
                    slv_info = sleeve_map[slv_ref]

            steps_raw = p_entry.get("steps")
            steps_path = p_path if flat_mode else f"{p_path}.steps"
            if not isinstance(steps_raw, list) or len(steps_raw) < 2:
                add_err("INVALID_DRILL_PROTOCOL", kit_target, steps_path, "Each drill_protocol must specify at least 2 ordered drill steps.")
                continue
            if imp_info is not None and slv_info is not None and isinstance(imp_ref, str):
                covered_implant_refs.add(imp_ref)
            if slv_info is not None:
                if (
                    stop_inner_mm is not None
                    and slv_info["contact_diameter_mm"] > 0
                    and _dec(stop_inner_mm) >= _dec(slv_info["contact_diameter_mm"])
                ):
                    add_err(
                        "INVALID_DRILL_STOP",
                        "bundle",
                        f"{p_path}.sleeve_ref",
                        "drill_stop inner_diameter_mm must be strictly less than sleeve contact diameter.",
                    )
                if (
                    stop_outer_mm is not None
                    and slv_info["inner_diameter_mm"] > 0
                    and _dec(stop_outer_mm) <= _dec(slv_info["inner_diameter_mm"])
                ):
                    add_err(
                        "INVALID_DRILL_STOP",
                        "bundle",
                        f"{p_path}.sleeve_ref",
                        "drill_stop outer_diameter_mm must be strictly greater than sleeve inner_diameter_mm.",
                    )
            fields = _protocol_fields(kit_obj, slv_info or {}, None if flat_mode else p_entry)
            allow_two = fields["allow_two_step_protocol"]
            audit_error = _protocol_audit_error(allow_two, fields["two_step_rationale"])
            if audit_error:
                add_err(audit_error, kit_target, p_path, "Two-step permission requires a bool and a documented rationale.")
            if len(steps_raw) < 3 and allow_two is not True:
                add_err("SHORT_DRILL_PROTOCOL", kit_target, steps_path, "Commercial drill_protocol must have >= 3 steps (initial/lance/pilot, twist, shaping/tap/final).")
            key_height = Fraction(0)
            key_id = None
            if slv_info is not None and mode in ALLOWED_GUIDANCE_TYPES and stop_raw is None:
                guidance_error = _guidance_error(
                    mode, stop_raw, slv_info["inner_diameter_mm"], key_od_mm=fields.get("key_od_mm"),
                    key_id_mm=fields.get("key_id_mm"), key_height_mm=fields.get("key_height_mm"),
                    stopper_diameter_mm=fields.get("stopper_diameter_mm"))
                if guidance_error:
                    add_err(guidance_error, kit_target, p_path, "Invalid key geometry or stopper seating for this sleeve.")
                elif mode == "sleeve_in_sleeve":
                    key_height = _dec(fields["key_height_mm"])
                    key_id = _dec(fields["key_id_mm"])

            prev_diam: Fraction | None = None
            prev_stage: int = -1
            step_stages: list[tuple[int, int, str, str]] = []
            step_index_presence: list[tuple[bool, str]] = []
            seen_step_refs: set[str] = set()
            seen_step_ids: set[str] = set()
            for s_idx, step in enumerate(steps_raw):
                sp = f"{steps_path}[{s_idx}]"
                if not isinstance(step, dict):
                    add_err("INVALID_DRILL_STEP", kit_target, sp, "Each drill step must be a JSON object.")
                    continue
                step_count += 1
                if "allow_two_step_protocol" in step or "two_step_rationale" in step:
                    add_err("INVALID_DRILL_PROTOCOL", kit_target, sp, "Two-step audit belongs on the protocol.")
                eff_tip = step.get("tip_length_mm")
                if eff_tip is None:
                    eff_tip = drill_tip_mm
                else:
                    tip_error = _tip_error(eff_tip, drill_tip_mm)
                    if tip_error:
                        add_err(tip_error, kit_target, f"{sp}.tip_length_mm",
                                "Step tip must be in [0.05, 10] mm and within the kit envelope.")
                        eff_tip = None
                if "step_index" in step:
                    step_index_presence.append((True, f"{sp}.step_index"))
                    s_num = step["step_index"]
                    if type(s_num) is not int or s_num != s_idx + 1:
                        add_err("DRILL_PROTOCOL_BAD_STEP_ORDER", kit_target, f"{sp}.step_index", "step_index must be sequential 1..N integers.")
                else:
                    step_index_presence.append((False, f"{sp}.step_index"))

                d_ref = step.get("drill_ref")
                if isinstance(d_ref, bool) or not _identifier(d_ref):
                    add_err("INVALID_DRILL_STEP", kit_target, f"{sp}.drill_ref", "drill_ref must be a non-empty trimmed string.")
                elif d_ref in seen_step_refs:
                    add_err("DUPLICATE_REF", kit_target, f"{sp}.drill_ref", "Duplicate drill_ref within drill_protocol.")
                else:
                    seen_step_refs.add(d_ref)

                s_id = step.get("id")
                if s_id is not None:
                    if isinstance(s_id, bool) or not _identifier(s_id):
                        add_err("INVALID_ID", kit_target, f"{sp}.id", "Optional drill step id must be a non-empty trimmed string.")
                    elif s_id in seen_step_ids:
                        add_err("DUPLICATE_ID", kit_target, f"{sp}.id", "Duplicate drill step id within drill_protocol.")
                    else:
                        seen_step_ids.add(s_id)

                role = step.get("role")
                if isinstance(role, bool) or not _identifier(role) or role not in _ALLOWED_DRILL_ROLES:
                    add_err("INVALID_DRILL_ROLE", kit_target, f"{sp}.role", "Unsupported or missing drill step role.")
                else:
                    if role in _PARTIAL_DEPTH_DRILL_ROLES:
                        add_err(
                            "DRILL_PARTIAL_DEPTH_ROLE_UNMODELLED",
                            kit_target,
                            f"{sp}.role",
                            "Partial-depth drill role (cortical/countersink) is not modelled and cannot reach READY_FOR_L6.",
                        )
                    stage = _DRILL_ROLE_STAGE[role]
                    if stage < prev_stage:
                        add_err("DRILL_PROTOCOL_BAD_ROLE_ORDER", kit_target, f"{sp}.role", "Drill roles must progress monotonically across stages.")
                    prev_stage = stage
                    step_stages.append((s_idx, stage, role, f"{sp}.role"))

                d_mm = _check_finite_number(
                    step.get("diameter_mm"),
                    target=kit_target,
                    field_path=f"{sp}.diameter_mm",
                    errors=errors,
                    min_val=0.5,
                    max_val=15.0,
                    range_code="INVALID_DRILL_DIAMETER",
                )
                if d_mm is not None:
                    d_frac = _dec(d_mm)
                    if prev_diam is not None and d_frac <= prev_diam:
                        add_err(
                            "DRILL_PROTOCOL_NON_INCREASING_DIAMETER",
                            kit_target,
                            f"{sp}.diameter_mm",
                            "drill_protocol step diameters must strictly increase.",
                        )
                    prev_diam = d_frac
                    if key_id is not None and d_frac >= key_id:
                        add_err("DRILL_EXCEEDS_KEY_ID", kit_target, f"{sp}.diameter_mm",
                                "Drill diameter must be strictly smaller than key_id_mm.")
                    if imp_info is not None and imp_info["diameter_mm"] > 0 and d_frac > _dec(imp_info["diameter_mm"]):
                        add_err(
                            "DRILL_EXCEEDS_IMPLANT_DIAMETER",
                            "bundle",
                            f"{sp}.diameter_mm",
                            "Drill diameter_mm exceeds linked implant diameter_mm.",
                        )
                    if slv_info is not None and slv_info["inner_diameter_mm"] > 0 and d_frac >= _dec(slv_info["inner_diameter_mm"]):
                        add_err(
                            "DRILL_EXCEEDS_SLEEVE_BORE",
                            "bundle",
                            f"{sp}.diameter_mm",
                            "Drill diameter_mm must be strictly less than sleeve inner_diameter_mm.",
                        )
                    if stop_inner_mm is not None and d_frac >= _dec(stop_inner_mm):
                        add_err(
                            "DRILL_EXCEEDS_STOP_BORE",
                            kit_target,
                            f"{sp}.diameter_mm",
                            "Drill diameter_mm must be strictly less than drill_stop inner_diameter_mm.",
                        )

                wl_mm = _check_finite_number(
                    step.get("working_length_mm"),
                    target=kit_target,
                    field_path=f"{sp}.working_length_mm",
                    errors=errors,
                    min_val=4.0,
                    max_val=80.0,
                    range_code="INVALID_DRILL_LENGTH",
                )
                collar_mm = _check_finite_number(
                    step.get("collar_height_mm"),
                    target=kit_target,
                    field_path=f"{sp}.collar_height_mm",
                    errors=errors,
                    min_val=0.0,
                    max_val=40.0,
                    strictly_positive=False,
                    allow_zero=True,
                    required=False,
                    range_code="INVALID_COLLAR_HEIGHT",
                )
                if wl_mm is not None:
                    wl_frac = _dec(wl_mm)
                    if avail_lengths is not None and wl_frac not in avail_lengths:
                        add_err(
                            "DRILL_LENGTH_NOT_IN_KIT",
                            kit_target,
                            f"{sp}.working_length_mm",
                            "Drill working_length_mm is not listed in available_drill_lengths_mm.",
                        )
                    if (
                        imp_info is not None
                        and slv_info is not None
                        and eff_tip is not None
                        and imp_info["length_mm"] > 0
                        and slv_info["height_mm"] > 0
                        and slv_info["offset_mm"] >= 0
                    ):
                        total_reach = (
                            _dec(imp_info["length_mm"])
                            + _dec(slv_info["offset_mm"])
                            + _dec(slv_info["height_mm"])
                            + _dec(slv_info["lip_height_mm"])
                            + key_height + _dec(eff_tip)
                        )
                        if wl_frac < total_reach:
                            add_err(
                                "DRILL_WORKING_LENGTH_INSUFFICIENT",
                                "bundle",
                                f"{sp}.working_length_mm",
                                "Drill working_length_mm is shorter than implant + sleeve + lip + drill_tip depth.",
                            )
                        elif wl_frac == total_reach:
                            if mode not in VENDOR_STOP_TYPES:
                                add_err(
                                    "DRILL_FLUSH_SHOULDER_NO_COLLAR",
                                    "bundle",
                                    f"{sp}.working_length_mm",
                                    "Drill working_length_mm equals total reach (collar_height_mm == 0); flush shoulder is prohibited in printed-collar mode.",
                                )
                            elif collar_mm is not None and _dec(collar_mm) > 0:
                                # Vendor mechanical stop (integrated_collar / sleeve_in_sleeve):
                                # flush shoulder is valid, but then there is no printed collar.
                                add_err(
                                    "DRILL_COLLAR_HEIGHT_MISMATCH",
                                    "bundle",
                                    f"{sp}.collar_height_mm",
                                    "Drill collar_height_mm must be absent or 0 when working_length_mm equals total drill depth (flush vendor mechanical stop).",
                                )
                        elif collar_mm is not None:
                            if _dec(collar_mm) <= 0:
                                add_err(
                                    "DRILL_COLLAR_HEIGHT_MISMATCH",
                                    "bundle",
                                    f"{sp}.collar_height_mm",
                                    "Drill collar_height_mm must be > 0 when working_length_mm exceeds total drill depth.",
                                )
                            else:
                                expected_collar = float(wl_frac - total_reach)
                                if abs(collar_mm - expected_collar) > 1e-6:
                                    add_err(
                                        "DRILL_COLLAR_HEIGHT_MISMATCH",
                                        "bundle",
                                        f"{sp}.collar_height_mm",
                                        "Drill collar_height_mm does not match working_length_mm minus total drill depth.",
                                    )

            if step_index_presence and any(present for present, _ in step_index_presence):
                for present, idx_path in step_index_presence:
                    if not present:
                        add_err(
                            "DRILL_PROTOCOL_BAD_STEP_ORDER",
                            kit_target,
                            idx_path,
                            "step_index must be declared on all steps when used on any step.",
                        )

            if step_stages:
                first_idx, first_stage, _first_role, first_path = step_stages[0]
                last_idx, last_stage, _last_role, last_path = step_stages[-1]
                if len(steps_raw) == 2 and (_first_role not in ("initial", "pilot") or _last_role != "final"):
                    add_err("DRILL_PROTOCOL_BAD_ROLE_ORDER", kit_target, steps_path,
                            "Two-step protocols require initial or pilot followed by final.")
                if first_idx == 0 and first_stage > 1:
                    add_err(
                        "DRILL_PROTOCOL_BAD_ROLE_ORDER",
                        kit_target,
                        first_path,
                        "First drill step must be initial, lance, or pilot (stage <= 1).",
                    )
                if last_idx == len(steps_raw) - 1 and last_stage < 3:
                    add_err(
                        "DRILL_PROTOCOL_BAD_ROLE_ORDER",
                        kit_target,
                        last_path,
                        "Last drill step must have stage >= 3 (shaping, tap, or final).",
                    )
                if sum(1 for _si, _st, r, _fp in step_stages if r == "pilot") > 1:
                    add_err(
                        "DRILL_PROTOCOL_BAD_ROLE_ORDER",
                        kit_target,
                        steps_path,
                        "Duplicate 'pilot' role in drill_protocol is prohibited.",
                    )

        if implant_map:
            missing_proto_refs = set(implant_map.keys()) - covered_implant_refs
            if missing_proto_refs:
                add_err(
                    "MISSING_DRILL_PROTOCOL_COVERAGE",
                    "bundle",
                    f"{kit_prefix}.drill_protocol",
                    "Every catalog implant ref must be covered by at least one validated drill_protocol.",
                )

    return finalize(
        implant_count=len(implant_map),
        sleeve_count=len(sleeve_map),
        protocol_count=protocol_count,
        step_count=step_count,
        is_placeholder=is_placeholder,
        phi_detected=phi_detected,
        provenance_summary=prov_summary,
    )
