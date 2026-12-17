"""F13 — chi phí. WP-13 (giao implementation agent). Deterministic: LLM KHÔNG tính tiền.

Hợp đồng: xem tests/contracts/test_wp13_cost.py. Ngân sách bệnh nhân chỉ dùng để SẮP XẾP cách trình bày,
không bao giờ loại phương án bác sĩ đã duyệt.
"""
from __future__ import annotations

import copy
import math
import numbers
from datetime import date
from decimal import Decimal, ROUND_CEILING, localcontext
from fractions import Fraction

GRAFT_ITEM_KEY = "bone_graft_per_0_5cc"
GRAFT_UNIT_CM3 = Decimal("0.5")
SUPPORTED_CURRENCY = "VND"

__all__ = [
    "CostError",
    "GRAFT_ITEM_KEY",
    "GRAFT_UNIT_CM3",
    "SUPPORTED_CURRENCY",
    "graft_units",
    "load_price_catalog",
    "present_options",
    "price_option",
]


class CostError(Exception):
    pass


def graft_units(volume_cm3: float) -> int:
    """Tính số đơn vị vật liệu ghép (làm tròn lên theo bội số 0.5 cm³) một cách tất định.

    Nguồn sự thật duy nhất (Single Source of Truth) cho quy đổi thể tích ghép
    ``cm³`` sang số đơn vị ``bone_graft_per_0_5cc`` (dùng chung cho ``price_option``,
    ``ivn.planner``, và ``ivn.decision.adapter``).

    Fail closed với ``CostError`` nếu ``volume_cm3`` là ``None``, ``bool`` / ``np.bool_``,
    không phải số thực, không hữu hạn (``NaN`` / ``Inf``), hoặc âm (``< 0``).
    Trả ``0`` khi ``volume_cm3 == 0.0``.
    """
    if isinstance(volume_cm3, bool) or not isinstance(volume_cm3, numbers.Real):
        raise CostError(
            f"volume_cm3 phải là số thực không âm hữu hạn (không phải bool), nhận {volume_cm3!r}"
        )
    if isinstance(volume_cm3, numbers.Rational):
        if volume_cm3 < 0:
            raise CostError(f"volume_cm3 không được âm, nhận {volume_cm3!r}")
        if volume_cm3 == 0:
            return 0
        num = int(volume_cm3.numerator)
        den = int(volume_cm3.denominator)
        if den < 0:
            num, den = -num, -den
        return (2 * num + den - 1) // den
    try:
        vol = float(volume_cm3)
    except (TypeError, ValueError, OverflowError) as exc:
        raise CostError(
            f"volume_cm3 không chuyển được sang số thực hữu hạn: {volume_cm3!r}"
        ) from exc
    if not math.isfinite(vol):
        raise CostError(f"volume_cm3 phải hữu hạn (không NaN/Inf), nhận {volume_cm3!r}")
    if vol < 0.0:
        raise CostError(f"volume_cm3 không được âm, nhận {volume_cm3!r}")
    if vol == 0.0:
        return 0
    with localcontext() as ctx:
        ctx.prec = 64
        return int((Decimal(str(vol)) / GRAFT_UNIT_CM3).to_integral_value(rounding=ROUND_CEILING))


def _is_strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _parse_iso_date(value: object, field: str) -> date:
    if not isinstance(value, str) or len(value) != 10:
        raise CostError(f"{field}: phải là ngày ISO YYYY-MM-DD, nhận {value!r}")
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise CostError(f"{field}: ngày không hợp lệ ({value!r})") from exc


def _validate_items_map(items: object) -> dict[str, int]:
    if not isinstance(items, dict) or not items:
        raise CostError("Bảng giá phải có 'items' là dict không rỗng")
    cleaned: dict[str, int] = {}
    for key, price in items.items():
        if not isinstance(key, str) or not key.strip():
            raise CostError(f"Tên hạng mục không hợp lệ: {key!r}")
        if not _is_strict_int(price) or price <= 0:
            raise CostError(f"Đơn giá của '{key}' phải là số nguyên dương (VND), nhận {price!r}")
        cleaned[key] = price
    return cleaned


def load_price_catalog(raw: dict, today: str) -> dict:
    """Kiểm tra bảng giá theo ngày hiệu lực và cấu trúc; fail closed nếu hết hạn hoặc thiếu trường."""
    if not isinstance(raw, dict):
        raise CostError("Bảng giá đầu vào phải là dict")

    version = raw.get("version")
    if not isinstance(version, str) or not version.strip():
        raise CostError("Bảng giá thiếu 'version' hợp lệ")

    currency = raw.get("currency")
    if currency != SUPPORTED_CURRENCY:
        raise CostError(f"Chỉ hỗ trợ tiền tệ '{SUPPORTED_CURRENCY}', nhận {currency!r}")

    today_d = _parse_iso_date(today, "today")
    valid_from_d = _parse_iso_date(raw.get("valid_from"), "valid_from")
    valid_to_d = _parse_iso_date(raw.get("valid_to"), "valid_to")
    if valid_from_d > valid_to_d:
        raise CostError(f"Khoảng hiệu lực không hợp lệ: valid_from ({valid_from_d}) > valid_to ({valid_to_d})")
    if today_d < valid_from_d:
        raise CostError(f"Bảng giá {version} chưa có hiệu lực (today={today_d} < valid_from={valid_from_d})")
    if today_d > valid_to_d:
        raise CostError(f"Bảng giá {version} đã hết hạn (today={today_d} > valid_to={valid_to_d})")

    items = _validate_items_map(raw.get("items"))
    return {
        "version": version.strip(),
        "currency": currency,
        "valid_from": valid_from_d.isoformat(),
        "valid_to": valid_to_d.isoformat(),
        "checked_on": today_d.isoformat(),
        "items": items,
    }


def price_option(option: dict, catalog: dict) -> dict:
    """Tính tổng chi phí tất định (VND) cho một phương án đã được bác sĩ duyệt."""
    if not isinstance(catalog, dict):
        raise CostError("catalog phải là dict")
    version = catalog.get("version")
    if not isinstance(version, str) or not version.strip():
        raise CostError("catalog thiếu 'version' hợp lệ")
    currency = catalog.get("currency")
    if currency != SUPPORTED_CURRENCY:
        raise CostError(f"catalog phải có currency='{SUPPORTED_CURRENCY}', nhận {currency!r}")
    catalog_items = _validate_items_map(catalog.get("items"))

    if not isinstance(option, dict):
        raise CostError("option phải là dict")
    option_id = option.get("id")
    if not isinstance(option_id, str) or not option_id.strip():
        raise CostError("option thiếu 'id' hợp lệ")
    if option.get("approved") is not True:
        raise CostError(f"Phương án '{option_id}' chưa được bác sĩ duyệt (approved phải là True)")

    raw_items = option.get("items")
    if not isinstance(raw_items, (list, tuple)) or len(raw_items) == 0:
        raise CostError(f"Phương án '{option_id}' phải có danh sách 'items' không rỗng")

    components: list[dict] = []
    for item in raw_items:
        if not isinstance(item, str) or item not in catalog_items:
            raise CostError(f"Hạng mục không có trong bảng giá {version}: {item!r}")
        unit_price = catalog_items[item]
        components.append({
            "item": item,
            "quantity": 1,
            "unit_price_vnd": unit_price,
            "subtotal_vnd": unit_price,
            "is_estimate": item == GRAFT_ITEM_KEY,
        })

    graft_vol = option.get("graft_volume_cm3")
    if graft_vol is not None:
        if GRAFT_ITEM_KEY in raw_items:
            raise CostError(
                f"Phương án '{option_id}' vừa có '{GRAFT_ITEM_KEY}' trong items vừa có 'graft_volume_cm3' — tránh tính trùng"
            )
        units = graft_units(graft_vol)
        if units == 0:
            raise CostError(
                f"graft_volume_cm3 phải > 0 khi được cung cấp (nhận {graft_vol}); nếu không ghép xương hãy để None"
            )
        if GRAFT_ITEM_KEY not in catalog_items:
            raise CostError(f"Bảng giá {version} thiếu hạng mục '{GRAFT_ITEM_KEY}'")

        unit_price = catalog_items[GRAFT_ITEM_KEY]
        components.append({
            "item": GRAFT_ITEM_KEY,
            "quantity": units,
            "unit_price_vnd": unit_price,
            "subtotal_vnd": units * unit_price,
            "is_estimate": True,
            "planned_graft_volume_cm3": float(graft_vol),
            "unit_size_cm3": float(GRAFT_UNIT_CM3),
        })

    total_vnd = sum(c["subtotal_vnd"] for c in components)
    has_uncertain = any(c["is_estimate"] for c in components)
    return {
        "id": option_id,
        "approved": True,
        "catalog_version": version.strip(),
        "currency": currency,
        "components": components,
        "total_vnd": total_vnd,
        "has_uncertain_components": has_uncertain,
    }


def present_options(priced: list[dict], budget_vnd: int | None) -> list[dict]:
    """Sắp xếp các phương án đã tính giá theo ngân sách tham chiếu. KHÔNG BAO GIỜ lọc bỏ phương án."""
    if not isinstance(priced, (list, tuple)):
        raise CostError("priced phải là danh sách phương án đã tính giá")
    if budget_vnd is not None and (not _is_strict_int(budget_vnd) or budget_vnd <= 0):
        raise CostError(f"budget_vnd phải là số nguyên dương hoặc None, nhận {budget_vnd!r}")

    prepared: list[dict] = []
    for entry in priced:
        if not isinstance(entry, dict):
            raise CostError("Mỗi phần tử trong priced phải là dict")
        oid = entry.get("id")
        if not isinstance(oid, str) or not oid.strip():
            raise CostError("Phương án thiếu 'id' hợp lệ")
        if entry.get("approved") is not True:
            raise CostError(f"Không trình bày phương án chưa duyệt: '{oid}'")
        total = entry.get("total_vnd")
        if not _is_strict_int(total) or total <= 0:
            raise CostError(f"Phương án '{oid}' có total_vnd không hợp lệ: {total!r}")

        cloned = copy.deepcopy(entry)
        cloned["within_budget"] = None if budget_vnd is None else (total <= budget_vnd)
        prepared.append(cloned)

    if budget_vnd is not None:
        prepared.sort(key=lambda o: (not o["within_budget"], o["total_vnd"], o["id"]))
    else:
        prepared.sort(key=lambda o: (o["total_vnd"], o["id"]))
    return prepared
