"""K24 (I1) - chọn tập con catalog implant theo sai số tương đối (D, L) so với kích thước mục tiêu.

NGHIÊN CỨU, KHÔNG DÙNG ĐIỀU TRỊ. Mức kiểm chứng: SYNTHETIC.

Công thức (độc lập; đối chiếu BSR chỉ bằng lời trong ``docs/knowledge/K24.md``):
``eD = |D - D*| / D*``, ``eL = |L - L*| / L*``, ``score = max(eD / tolD, eL / tolL)``.
Đạt khi ``score <= 1`` (giá trị đúng bằng biên tính là đạt). Xếp hạng tất định theo
``(score, eD, eL, ref)``. Ràng buộc một phía: ``allow_wider=False`` loại ``D > D*``,
``allow_longer=False`` loại ``L > L*``. Không có ứng viên đạt -> ``CatalogSelectError`` (KHÔNG lùi về
mục gần nhất). ``D*``, ``L*`` và mọi dung sai là tham số bắt buộc, không mặc định.

Đầu ra chỉ dành cho ``SearchGridConfig.catalog_subset_refs``; planner vẫn đo lại mọi mục.
So sánh dùng số học float thuần (không epsilon ẩn); điểm đúng biên chỉ chính xác khi phép chia
biểu diễn được, người gọi nên chọn tol có thể so sánh được.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

from .catalog import CatalogItem


class CatalogSelectError(Exception):
    """Đầu vào không hợp lệ hoặc không có mục nào đạt - fail closed."""


def _pos(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CatalogSelectError(f"{name}: phải là số thực, nhận {value!r}")
    v = float(value)
    if not math.isfinite(v) or v <= 0.0:
        raise CatalogSelectError(f"{name}: phải là số hữu hạn > 0, nhận {value!r}")
    return v


def _flag(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise CatalogSelectError(f"{name}: phải là bool, nhận {value!r}")
    return value


@dataclass(frozen=True)
class SizeMatch:
    ref: str
    diameter_mm: float
    length_mm: float
    eps_d: float
    eps_l: float
    score: float


def select_catalog_refs(
    items: Iterable[CatalogItem],
    target_diameter_mm: float,
    target_length_mm: float,
    *,
    rel_tol_d: float,
    rel_tol_l: float,
    allow_wider: bool,
    allow_longer: bool,
) -> tuple[SizeMatch, ...]:
    """Trả các mục đạt, đã xếp hạng tất định. Raise nếu không có mục nào đạt."""
    d_star = _pos(target_diameter_mm, "target_diameter_mm")
    l_star = _pos(target_length_mm, "target_length_mm")
    tol_d = _pos(rel_tol_d, "rel_tol_d")
    tol_l = _pos(rel_tol_l, "rel_tol_l")
    wider = _flag(allow_wider, "allow_wider")
    longer = _flag(allow_longer, "allow_longer")

    seen: set[str] = set()
    matches: list[SizeMatch] = []
    for it in items:
        ref = getattr(it, "ref", None)
        if not isinstance(ref, str) or not ref:
            raise CatalogSelectError(f"mục catalog thiếu ref hợp lệ: {it!r}")
        if ref in seen:
            raise CatalogSelectError(f"trùng ref trong catalog: {ref!r}")
        seen.add(ref)
        d = _pos(it.diameter_mm, f"{ref}.diameter_mm")
        length = _pos(it.length_mm, f"{ref}.length_mm")
        if d > d_star and not wider:
            continue
        if length > l_star and not longer:
            continue
        e_d = abs(d - d_star) / d_star
        e_l = abs(length - l_star) / l_star
        score = max(e_d / tol_d, e_l / tol_l)
        if score <= 1.0:
            matches.append(SizeMatch(ref, d, length, e_d, e_l, score))
    if not seen:
        raise CatalogSelectError("catalog rỗng")
    if not matches:
        raise CatalogSelectError(
            f"không có mục catalog nào đạt (D*={d_star}, L*={l_star}, tolD={tol_d}, tolL={tol_l}, "
            f"allow_wider={wider}, allow_longer={longer}); không lùi về mục gần nhất"
        )
    matches.sort(key=lambda m: (m.score, m.eps_d, m.eps_l, m.ref))
    return tuple(matches)


def catalog_subset_refs(matches: Iterable[SizeMatch]) -> tuple[str, ...]:
    """Giá trị gán vào ``SearchGridConfig.catalog_subset_refs`` (thứ tự xếp hạng)."""
    return tuple(m.ref for m in matches)


__all__ = ["CatalogSelectError", "SizeMatch", "select_catalog_refs", "catalog_subset_refs"]
