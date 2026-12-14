"""K24 (I1) - chọn tập con catalog implant theo sai số tương đối (D, L) so với kích thước mục tiêu.

NGHIÊN CỨU, KHÔNG DÙNG ĐIỀU TRỊ. Mức kiểm chứng: SYNTHETIC.

Hai phương pháp (chọn bằng ``method``; đối chiếu BSR chỉ bằng lời trong ``docs/knowledge/K24.md`` §3, §8):

* ``"bsr_euclid"`` (MẶC ĐỊNH, tái hiện lời giải BSR đã giải mã): khoảng cách Euclid theo sai số tương đối
  ``dist = sqrt(eL^2 + eD^2)`` với ``eD = (D - D*)/D*``, ``eL = (L - L*)/L*`` (D* = đường kính yêu cầu,
  L* = chiều dài yêu cầu). Ứng viên được sắp trước theo (D tăng, L tăng) rồi duyệt tuần tự, giữ mục có
  ``dist`` nhỏ nhất theo so sánh ``<`` NGHIÊM NGẶT bắt đầu từ FLT_MAX => hòa thì mục đứng trước (D nhỏ, rồi L ngắn) thắng.
  Hàm trả TOÀN BỘ catalog đã xếp hạng (mục đầu = lựa chọn). Dung sai/ràng buộc một phía (nếu người gọi đưa vào)
  chỉ là kiểm tra SAU: gắn cờ ``within_tolerance`` + ``violations`` cho từng mục, KHÔNG lọc, KHÔNG đổi thứ hạng.
* ``"ivn_maxscore"`` (biến thể ImplantVN cũ, giữ để benchmark đối chiếu): công thức dưới đây, dung sai là bộ lọc cứng.

Biến thể ``ivn_maxscore``:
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
from functools import cmp_to_key
from typing import Iterable, Optional, Tuple, Union

from .catalog import CatalogItem, FspSize

Rankable = Union[CatalogItem, FspSize]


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


METHOD_BSR = "bsr_euclid"
METHOD_IVN = "ivn_maxscore"
METHODS = (METHOD_BSR, METHOD_IVN)

# Hằng số thuật toán (không lâm sàng): dung sai so sánh khi sắp (D, L) trước khi duyệt; K24 §2 (mức L3).
_SORT_EPS_MM = 1e-4
# Giá trị khởi tạo của "khoảng cách nhỏ nhất" (float32 lớn nhất); mục có dist >= giá trị này không bao giờ thắng.
_FLT_MAX = 3.4028234663852886e38


@dataclass(frozen=True)
class SizeMatch:
    """``score`` là khóa xếp hạng của ``method`` (bsr_euclid: khoảng cách Euclid; ivn_maxscore: max-score).

    ``within_tolerance`` (chỉ bsr_euclid): ``None`` nếu người gọi không đưa dung sai (không kiểm), ngược lại
    ``True``/``False``; ``violations`` liệt kê lý do khi ``False``. Đây là báo cáo, không phải bộ lọc.
    """
    ref: str
    diameter_mm: float
    length_mm: float
    eps_d: float
    eps_l: float
    score: float
    method: str = METHOD_IVN
    within_tolerance: Optional[bool] = None
    violations: Tuple[str, ...] = ()


def _select_ivn_maxscore(
    items: Iterable[Rankable],
    target_diameter_mm: float,
    target_length_mm: float,
    *,
    rel_tol_d: float,
    rel_tol_l: float,
    allow_wider: bool,
    allow_longer: bool,
) -> tuple[SizeMatch, ...]:
    """Biến thể ImplantVN cũ: trả các mục đạt, đã xếp hạng tất định. Raise nếu không có mục nào đạt."""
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
            matches.append(SizeMatch(ref, d, length, e_d, e_l, score, METHOD_IVN))
    if not seen:
        raise CatalogSelectError("catalog rỗng")
    if not matches:
        raise CatalogSelectError(
            f"không có mục catalog nào đạt (D*={d_star}, L*={l_star}, tolD={tol_d}, tolL={tol_l}, "
            f"allow_wider={wider}, allow_longer={longer}); không lùi về mục gần nhất"
        )
    matches.sort(key=lambda m: (m.score, m.eps_d, m.eps_l, m.ref))
    return tuple(matches)


def _cmp_dl(a: Rankable, b: Rankable) -> int:
    """So sánh (D tăng, L tăng) với dung sai ``_SORT_EPS_MM`` trên từng thành phần."""
    if abs(a.diameter_mm - b.diameter_mm) > _SORT_EPS_MM:
        return -1 if a.diameter_mm < b.diameter_mm else 1
    if abs(a.length_mm - b.length_mm) > _SORT_EPS_MM:
        return -1 if a.length_mm < b.length_mm else 1
    return 0


def _select_bsr_euclid(
    items: Iterable[Rankable],
    target_diameter_mm: float,
    target_length_mm: float,
    *,
    rel_tol_d: Optional[float],
    rel_tol_l: Optional[float],
    allow_wider: Optional[bool],
    allow_longer: Optional[bool],
) -> tuple[SizeMatch, ...]:
    d_star = _pos(target_diameter_mm, "target_diameter_mm")
    l_star = _pos(target_length_mm, "target_length_mm")
    tol_d = None if rel_tol_d is None else _pos(rel_tol_d, "rel_tol_d")
    tol_l = None if rel_tol_l is None else _pos(rel_tol_l, "rel_tol_l")
    if (tol_d is None) != (tol_l is None):
        raise CatalogSelectError("rel_tol_d và rel_tol_l phải cùng được đưa vào hoặc cùng bỏ trống")
    wider = None if allow_wider is None else _flag(allow_wider, "allow_wider")
    longer = None if allow_longer is None else _flag(allow_longer, "allow_longer")

    seen: set[str] = set()
    pool: list[Rankable] = []
    for it in items:
        ref = getattr(it, "ref", None)
        if not isinstance(ref, str) or not ref:
            raise CatalogSelectError(f"mục catalog thiếu ref hợp lệ: {it!r}")
        if ref in seen:
            raise CatalogSelectError(f"trùng ref trong catalog: {ref!r}")
        seen.add(ref)
        _pos(it.diameter_mm, f"{ref}.diameter_mm")
        _pos(it.length_mm, f"{ref}.length_mm")
        pool.append(it)
    if not pool:
        raise CatalogSelectError("catalog rỗng")

    # Bước 1: sắp (D tăng, L tăng) - sort ổn định nên mục trùng (D, L) giữ thứ tự đầu vào.
    pool.sort(key=cmp_to_key(_cmp_dl))
    # Bước 2: duyệt tuần tự; ứng viên tốt hơn chỉ khi dist < best (nghiêm ngặt), best khởi tạo FLT_MAX.
    scored = []
    for it in pool:
        d, length = float(it.diameter_mm), float(it.length_mm)
        e_d = (d - d_star) / d_star
        e_l = (length - l_star) / l_star
        scored.append((math.sqrt(e_l * e_l + e_d * e_d), it, e_d, e_l))
    if not all(math.isfinite(x[0]) and x[0] < _FLT_MAX for x in scored):
        raise CatalogSelectError("khoảng cách không hữu hạn/quá lớn: không chọn được mục catalog")
    # Duyệt tuần tự với '<' nghiêm ngặt tương đương sắp ổn định theo dist trên danh sách đã sắp (D, L).
    order = sorted(range(len(scored)), key=lambda i: scored[i][0])

    out = []
    for i in order:
        dist, it, e_d, e_l = scored[i]
        viol: list[str] = []
        checked = tol_d is not None or wider is not None or longer is not None
        if tol_d is not None and tol_l is not None:
            if abs(e_d) > tol_d:
                viol.append(f"|eD|={abs(e_d):.6g} > tol_d={tol_d:.6g}")
            if abs(e_l) > tol_l:
                viol.append(f"|eL|={abs(e_l):.6g} > tol_l={tol_l:.6g}")
        if wider is False and e_d > 0.0:
            viol.append("D > D* nhưng allow_wider=False")
        if longer is False and e_l > 0.0:
            viol.append("L > L* nhưng allow_longer=False")
        within: Optional[bool] = (not viol) if checked else None
        out.append(SizeMatch(it.ref, float(it.diameter_mm), float(it.length_mm), abs(e_d), abs(e_l), dist,
                             METHOD_BSR, within, tuple(viol)))
    return tuple(out)


def select_catalog_refs(
    items: Iterable[Rankable],
    target_diameter_mm: float,
    target_length_mm: float,
    *,
    method: str = METHOD_BSR,
    rel_tol_d: Optional[float] = None,
    rel_tol_l: Optional[float] = None,
    allow_wider: Optional[bool] = None,
    allow_longer: Optional[bool] = None,
) -> tuple[SizeMatch, ...]:
    """Xếp hạng catalog theo kích thước yêu cầu (D*, L*). Catalog rỗng -> ``CatalogSelectError``.

    ``method="bsr_euclid"`` (mặc định): trả TOÀN BỘ catalog xếp theo khoảng cách Euclid tương đối; ``[0]`` là mục
    được chọn. Bốn tham số dung sai là tùy chọn và chỉ sinh cờ báo cáo (``within_tolerance``/``violations``),
    không lọc. ``method="ivn_maxscore"``: biến thể cũ, BẮT BUỘC đủ bốn tham số, lọc cứng, rỗng sau lọc -> raise.
    """
    if method not in METHODS:
        raise CatalogSelectError(f"method: phải là một trong {METHODS}, nhận {method!r}")
    if method == METHOD_IVN:
        missing = [n for n, v in (("rel_tol_d", rel_tol_d), ("rel_tol_l", rel_tol_l),
                                  ("allow_wider", allow_wider), ("allow_longer", allow_longer)) if v is None]
        if missing:
            raise CatalogSelectError(f"method=ivn_maxscore: thiếu tham số bắt buộc {missing}")
        return _select_ivn_maxscore(items, target_diameter_mm, target_length_mm, rel_tol_d=rel_tol_d,
                                    rel_tol_l=rel_tol_l, allow_wider=allow_wider, allow_longer=allow_longer)
    return _select_bsr_euclid(items, target_diameter_mm, target_length_mm, rel_tol_d=rel_tol_d,
                              rel_tol_l=rel_tol_l, allow_wider=allow_wider, allow_longer=allow_longer)


@dataclass(frozen=True)
class RankingComparison:
    bsr: tuple[SizeMatch, ...]
    max_score: tuple[SizeMatch, ...]

    @property
    def same_first(self) -> bool:
        return self.bsr[0].ref == self.max_score[0].ref


def compare_catalog_rankings(
    items: Iterable[Rankable], target_diameter_mm: float, target_length_mm: float, *,
    rel_tol_d: float, rel_tol_l: float, allow_wider: bool, allow_longer: bool,
) -> RankingComparison:
    """A12 comparison on one snapshot. Keep BSR violations and max-score refusal."""
    pool = tuple(items)
    options = dict(rel_tol_d=rel_tol_d, rel_tol_l=rel_tol_l,
                   allow_wider=allow_wider, allow_longer=allow_longer)
    return RankingComparison(
        select_catalog_refs(pool, target_diameter_mm, target_length_mm, method=METHOD_BSR, **options),
        select_catalog_refs(pool, target_diameter_mm, target_length_mm, method=METHOD_IVN, **options),
    )


def catalog_subset_refs(matches: Iterable[SizeMatch], *, top_n: Optional[int] = None) -> tuple[str, ...]:
    """Giá trị gán vào ``SearchGridConfig.catalog_subset_refs`` (thứ tự xếp hạng); ``top_n`` cắt n mục đầu."""
    refs = tuple(m.ref for m in matches)
    if top_n is None:
        return refs
    if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 1:
        raise CatalogSelectError(f"top_n: phải là số nguyên >= 1, nhận {top_n!r}")
    return refs[:top_n]


__all__ = ["CatalogSelectError", "SizeMatch", "METHOD_BSR", "METHOD_IVN", "select_catalog_refs",
           "catalog_subset_refs", "RankingComparison", "compare_catalog_rankings"]
