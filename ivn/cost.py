"""F13 — chi phí. WP-13 (giao implementation agent). Deterministic: LLM KHÔNG tính tiền.

Hợp đồng: xem tests/contracts/test_wp13_cost.py. Ngân sách bệnh nhân chỉ dùng để SẮP XẾP cách trình bày,
không bao giờ loại phương án bác sĩ đã duyệt.
"""
from __future__ import annotations


class CostError(Exception):
    pass


def load_price_catalog(raw: dict, today: str) -> dict:
    raise NotImplementedError("WP-13")


def price_option(option: dict, catalog: dict) -> dict:
    raise NotImplementedError("WP-13")


def present_options(priced: list[dict], budget_vnd: int | None) -> list[dict]:
    raise NotImplementedError("WP-13")
