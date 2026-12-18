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
import numbers
from collections.abc import Iterable as AbcIterable, Mapping, Sequence as AbcSequence
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional, Tuple, Union
import unicodedata

import numpy as np

from .catalog import CatalogError, CatalogItem, FspSize, ReviewedImplant
from .frames import FrameError, assert_rigid
from .mesh_ops import MeshOpsError, mesh_topology_report

Rankable = Union[CatalogItem, FspSize]


class CatalogSelectError(CatalogError, ValueError):
    """Đầu vào không hợp lệ hoặc không có mục nào đạt - fail closed."""


_FORBIDDEN_REF_UNICODE_CATS = frozenset({"Cf", "Cc", "Zl", "Zp", "Cs"})


def _pos(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float)):
        raise CatalogSelectError(f"{name}: phải là số thực, nhận {value!r}")
    try:
        v = float(value)
    except (OverflowError, ValueError) as exc:
        raise CatalogSelectError(f"{name}: số vượt phạm vi float hữu hạn") from exc
    if not math.isfinite(v) or v <= 0.0:
        raise CatalogSelectError(f"{name}: phải là số hữu hạn > 0, nhận {value!r}")
    return v


def _validate_item_ref(it: Any) -> str:
    ref = getattr(it, "ref", None)
    if type(ref) is not str:
        raise CatalogSelectError(f"mục catalog thiếu ref hợp lệ: {it!r}")
    cleaned = ref.strip()
    if (
        not cleaned
        or any(unicodedata.category(ch) in _FORBIDDEN_REF_UNICODE_CATS for ch in ref)
    ):
        raise CatalogSelectError(f"mục catalog thiếu ref hợp lệ: {it!r}")
    return cleaned


def _flag(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise CatalogSelectError(f"{name}: phải là bool, nhận {value!r}")
    return value


METHOD_BSR = "bsr_euclid"
METHOD_IVN = "ivn_maxscore"
METHODS = (METHOD_BSR, METHOD_IVN)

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
        ref = _validate_item_ref(it)
        if ref in seen:
            raise CatalogSelectError(f"trùng ref trong catalog: {ref!r}")
        seen.add(ref)
        comp = getattr(it, "component", None)
        if comp is not None and (type(comp) is not str or comp != "implant"):
            raise CatalogSelectError("Không dùng linh kiện không phải implant (pin/phụ kiện) để chọn implant")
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


def _dl_sort_key(it: Rankable) -> tuple[float, float]:
    """Khóa thứ tự yếu nghiêm ngặt (strict weak ordering, bắc cầu) theo (D tăng, L tăng)."""
    return (float(it.diameter_mm), float(it.length_mm))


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
        ref = _validate_item_ref(it)
        if ref in seen:
            raise CatalogSelectError(f"trùng ref trong catalog: {ref!r}")
        seen.add(ref)
        comp = getattr(it, "component", None)
        if comp is not None and (type(comp) is not str or comp != "implant"):
            raise CatalogSelectError("Không dùng linh kiện không phải implant (pin/phụ kiện) để chọn implant")
        _pos(it.diameter_mm, f"{ref}.diameter_mm")
        _pos(it.length_mm, f"{ref}.length_mm")
        pool.append(it)
    if not pool:
        raise CatalogSelectError("catalog rỗng")

    # Bước 1: sắp (D tăng, L tăng) theo khóa bắc cầu chặt - sort ổn định nên mục trùng (D, L) giữ thứ tự đầu vào.
    pool.sort(key=_dl_sort_key)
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
        out.append(SizeMatch(_validate_item_ref(it), float(it.diameter_mm), float(it.length_mm), abs(e_d), abs(e_l), dist,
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


# ---------------------------------------------------------------------------
# V2-87 (BSP-M5): Parametric watertight implant surface mesh (CBCT_LPS, mm)
# ---------------------------------------------------------------------------

MIN_PARAMETRIC_SEGMENTS = 8
MAX_PARAMETRIC_SEGMENTS = 512


def _strict_real(value: Any, name: str, *, allow_zero: bool = False) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise CatalogSelectError(f"{name}: phải là số thực hữu hạn, nhận {type(value).__name__}")
    try:
        v = float(value)
    except (OverflowError, ValueError) as exc:
        raise CatalogSelectError(f"{name}: số vượt phạm vi float") from exc
    if not math.isfinite(v):
        raise CatalogSelectError(f"{name}: phải là số hữu hạn, nhận {value!r}")
    if allow_zero:
        if v < 0.0:
            raise CatalogSelectError(f"{name}: phải >= 0, nhận {v!r}")
    elif v <= 0.0:
        raise CatalogSelectError(f"{name}: phải > 0, nhận {v!r}")
    return 0.0 if v == 0.0 else v


def _strict_int_bounds(value: Any, name: str, *, minimum: int, maximum: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise CatalogSelectError(
            f"{name}: phải là số nguyên trong [{minimum}, {maximum}], nhận {type(value).__name__}"
        )
    iv = int(value)
    if iv < minimum or iv > maximum:
        raise CatalogSelectError(f"{name}: phải nằm trong [{minimum}, {maximum}], nhận {iv}")
    return iv


def _sanitize_matrix_input(obj: Any, name: str, *, _depth: int = 0) -> Any:
    if _depth > 4:
        raise CatalogSelectError(f"{name}: độ sâu lồng nhau vượt giới hạn ma trận 4x4")
    if isinstance(obj, (bool, np.bool_, str, bytes, bytearray, Mapping, set, frozenset)):
        raise CatalogSelectError(f"{name}: không chấp nhận kiểu {type(obj).__name__}")
    if isinstance(obj, np.ndarray):
        if obj.dtype == np.dtype(bool) or np.iscomplexobj(obj) or obj.dtype.kind not in "fiu":
            raise CatalogSelectError(f"{name}: mảng phải có dtype số thực, nhận {obj.dtype}")
        return obj
    if np.iscomplexobj(obj):
        raise CatalogSelectError(f"{name}: không chấp nhận số phức")
    if isinstance(obj, numbers.Real):
        try:
            fv = float(obj)
        except (OverflowError, ValueError) as exc:
            raise CatalogSelectError(f"{name}: phần tử vượt phạm vi float") from exc
        if not math.isfinite(fv):
            raise CatalogSelectError(f"{name}: phần tử phải hữu hạn")
        return fv
    if isinstance(obj, (AbcSequence, AbcIterable)):
        items: list[Any] = []
        for idx, item in enumerate(obj):
            if idx >= 16:
                raise CatalogSelectError(f"{name}: kích thước vượt quá ma trận 4x4")
            items.append(_sanitize_matrix_input(item, name, _depth=_depth + 1))
        return items
    return obj


def _validate_pose_lps(pose_lps: Any, name: str = "pose_lps") -> np.ndarray:
    if pose_lps is None:
        out = np.eye(4, dtype=np.float64)
        out.setflags(write=False)
        return out
    cleaned = _sanitize_matrix_input(pose_lps, name)
    try:
        raw = np.asarray(cleaned)
    except (TypeError, ValueError, OverflowError) as exc:
        raise CatalogSelectError(f"{name}: không chuyển được thành mảng 4x4") from exc
    if raw.dtype == np.dtype(bool) or np.iscomplexobj(raw) or raw.dtype.kind not in "fiu":
        raise CatalogSelectError(f"{name}: mảng phải có dtype số thực, nhận {raw.dtype}")
    try:
        arr = np.array(raw, dtype=np.float64, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise CatalogSelectError(f"{name}: không chuyển được sang float64") from exc
    if arr.shape != (4, 4) or not np.all(np.isfinite(arr)):
        raise CatalogSelectError(f"{name}: phải là ma trận 4x4 hữu hạn")
    try:
        assert_rigid(arr, tol=1e-8, name=name)
    except FrameError as exc:
        raise CatalogSelectError(f"{name}: không phải biến đổi cứng thuận tay phải SE(3): {exc}") from exc
    r_mat = arr[:3, :3]
    if (
        not np.allclose(arr[3], [0.0, 0.0, 0.0, 1.0], rtol=0.0, atol=1e-12)
        or float(np.max(np.abs(r_mat @ r_mat.T - np.eye(3)))) > 1e-6
        or abs(float(np.linalg.det(r_mat)) - 1.0) > 1e-6
    ):
        raise CatalogSelectError(f"{name}: không phải biến đổi cứng thuận tay phải SE(3) (có scale/shear)")
    arr.setflags(write=False)
    return arr


def _analytical_volume(rp: float, rb: float, ra: float, hc: float, hb: float, hd: float) -> float:
    v_collar = (math.pi * hc / 3.0) * (rp * rp + rp * rb + rb * rb) if hc > 0.0 else 0.0
    v_body = (math.pi * hb / 3.0) * (rb * rb + rb * ra + ra * ra)
    v_dome = (2.0 / 3.0) * math.pi * (ra * ra) * hd if hd > 0.0 else 0.0
    return float(v_collar + v_body + v_dome)


def _resolve_alias_attr(
    getter: Any,
    aliases: tuple[str, ...],
    canonical_name: str,
    *,
    allow_zero: bool = False,
) -> Optional[float]:
    found: list[float] = []
    for key_name in aliases:
        raw_v = getter(key_name)
        if raw_v is None:
            continue
        fv = _strict_real(raw_v, key_name, allow_zero=allow_zero)
        if found and found[0] != fv:
            raise CatalogSelectError(f"Xung đột giá trị giữa các bí danh của {canonical_name}")
        found.append(fv)
    return found[0] if found else None


def implant_profile_frustum_segments(
    *,
    diameter_mm: float,
    length_mm: float,
    apex_diameter_mm: Optional[float] = None,
    platform_diameter_mm: Optional[float] = None,
    collar_height_mm: float = 0.0,
    apical_dome_height_mm: float = 0.0,
    allow_wider_apex: bool = False,
) -> tuple[tuple[float, float, float, float], ...]:
    """Return exact piecewise frustum segments ``(z_start_mm, seg_len_mm, d0_mm, d1_mm)`` along ``[0, length_mm]``.

    Models EVERY nonzero ``collar_height_mm > 0`` (including wider, equal ``platform == body``,
    or narrower ``platform < body`` collars) plus the offset body frustum and conservative
    semi-ellipsoid dome cylinder enclosure.
    """
    d = _strict_real(diameter_mm, "diameter_mm", allow_zero=False)
    length = _strict_real(length_mm, "length_mm", allow_zero=False)
    da = d if apex_diameter_mm is None else _strict_real(apex_diameter_mm, "apex_diameter_mm", allow_zero=False)
    if not allow_wider_apex and da > d:
        raise CatalogSelectError(f"apical_diameter_mm ({da}) không được lớn hơn diameter_mm ({d})")
    hc = 0.0 if collar_height_mm is None else _strict_real(collar_height_mm, "collar_height_mm", allow_zero=True)
    hd = (
        0.0
        if apical_dome_height_mm is None
        else _strict_real(apical_dome_height_mm, "apical_dome_height_mm", allow_zero=True)
    )
    plat = d if platform_diameter_mm is None else _strict_real(platform_diameter_mm, "platform_diameter_mm", allow_zero=False)
    if hc >= length:
        raise CatalogSelectError(f"collar_height_mm ({hc}) phải nhỏ hơn length_mm ({length})")
    z_dome = length - hd
    body_h = z_dome - hc
    if hc + hd >= length or not (math.isfinite(body_h) and body_h > 0.0):
        raise CatalogSelectError(
            f"collar_height_mm + apical_dome_height_mm ({hc + hd}) phải < length_mm ({length})"
        )
    if hd > 0.0 and not (hc < z_dome < length):
        raise CatalogSelectError(
            "apical_dome_height_mm suy biến theo độ chính xác float64 (length_mm - dome không nằm trong (collar, length))"
        )
    if hc == 0.0 and plat != d:
        raise CatalogSelectError("collar_height_mm phải > 0 khi platform_diameter_mm khác diameter_mm")

    segs: list[tuple[float, float, float, float]] = []
    if hc > 0.0:
        segs.append((0.0, hc, plat, d))
    segs.append((hc, body_h, d, da))
    if hd > 0.0:
        segs.append((z_dome, hd, da, da))
    return tuple(segs)


def implant_profile_solid_segments(
    *,
    diameter_mm: float,
    length_mm: float,
    apex_diameter_mm: Optional[float] = None,
    platform_diameter_mm: Optional[float] = None,
    collar_height_mm: float = 0.0,
    apical_dome_height_mm: float = 0.0,
    allow_wider_apex: bool = False,
    min_segment_length_mm: float = 1e-3,
    safe_segment_length_mm: float = 1.001e-3,
) -> tuple[tuple[float, float, float, float], ...]:
    """Return GJK-safe piecewise frustum segments ``(z_start_mm, seg_len_mm, d0_mm, d1_mm)`` along ``[0, length_mm]``.

    Shares exact collar/body/dome segmentation with ``implant_profile_frustum_segments`` and
    conservatively encloses any short segment ``seg_len <= min_segment_length_mm`` inside a
    valid cylinder of diameter ``max(d0, d1)`` within ``[0, length_mm]`` without under-cutting
    adjacent sections. When total ``length_mm <= min_segment_length_mm``, returns the raw full
    enclosure so downstream ``ImplantSolid`` construction fails closed cleanly.
    """
    segs = implant_profile_frustum_segments(
        diameter_mm=diameter_mm,
        length_mm=length_mm,
        apex_diameter_mm=apex_diameter_mm,
        platform_diameter_mm=platform_diameter_mm,
        collar_height_mm=collar_height_mm,
        apical_dome_height_mm=apical_dome_height_mm,
        allow_wider_apex=allow_wider_apex,
    )
    min_len = _strict_real(min_segment_length_mm, "min_segment_length_mm", allow_zero=False)
    safe_len = _strict_real(safe_segment_length_mm, "safe_segment_length_mm", allow_zero=False)
    if safe_len <= min_len:
        raise CatalogSelectError("safe_segment_length_mm phải lớn hơn min_segment_length_mm")
    total_len = _strict_real(length_mm, "length_mm", allow_zero=False)
    if total_len <= min_len:
        max_d = max(max(d0, d1) for _, _, d0, d1 in segs)
        return ((0.0, total_len, max_d, max_d),)

    out: list[tuple[float, float, float, float]] = []
    pad_len = total_len if total_len <= safe_len else safe_len
    for z0, seg_len, d0, d1 in segs:
        if seg_len > min_len:
            out.append((z0, seg_len, d0, d1))
        else:
            z_pad = min(max(0.0, z0 + 0.5 * (seg_len - pad_len)), total_len - pad_len)
            d_pad = max(d0, d1)
            out.append((z_pad, pad_len, d_pad, d_pad))
    return tuple(out)


def _validate_optional_ref(value: Any, name: str = "catalog_ref") -> Optional[str]:
    if value is None:
        return None
    if type(value) is not str:
        raise CatalogSelectError(f"{name}: phải là str thuần khi cung cấp")
    cleaned = value.strip()
    if not cleaned or any(unicodedata.category(ch) in _FORBIDDEN_REF_UNICODE_CATS for ch in cleaned):
        raise CatalogSelectError(f"{name}: không được là chuỗi rỗng hoặc chứa ký tự điều khiển/ẩn")
    return cleaned


@dataclass(frozen=True)
class ParametricImplantSpec:
    """Thông số hình học implant tham số hóa (mm), không tự bịa thông số hãng.

    Trục cục bộ ``+Z`` đi từ mặt platform (``z = 0``) tới đỉnh chóp (``z = length_mm``):
    - Vùng cổ (nếu ``collar_height_mm > 0``): nón cụt từ ``platform_diameter_mm`` tới ``diameter_mm``.
    - Thân implant: nón cụt từ ``diameter_mm`` tại ``z = collar_height_mm`` tới
      ``apical_diameter_mm`` tại ``z = length_mm - apical_dome_height_mm``.
    - Vòm chóp (nếu ``apical_dome_height_mm > 0``): bán ellipsoid chiều cao
      ``apical_dome_height_mm`` và bán kính đáy ``apical_diameter_mm / 2``; bằng 0 thì đáy phẳng.
    """

    diameter_mm: float
    apical_diameter_mm: float
    length_mm: float
    collar_height_mm: float = 0.0
    platform_diameter_mm: Optional[float] = None
    apical_dome_height_mm: Optional[float] = None
    catalog_ref: Optional[str] = None

    def __post_init__(self) -> None:
        d = _strict_real(self.diameter_mm, "diameter_mm", allow_zero=False)
        da = _strict_real(self.apical_diameter_mm, "apical_diameter_mm", allow_zero=False)
        length = _strict_real(self.length_mm, "length_mm", allow_zero=False)
        collar = _strict_real(self.collar_height_mm, "collar_height_mm", allow_zero=True)
        dome = (
            0.0
            if self.apical_dome_height_mm is None
            else _strict_real(self.apical_dome_height_mm, "apical_dome_height_mm", allow_zero=True)
        )
        plat = (
            d
            if self.platform_diameter_mm is None
            else _strict_real(self.platform_diameter_mm, "platform_diameter_mm", allow_zero=False)
        )
        ref = _validate_optional_ref(self.catalog_ref, "catalog_ref")

        if da > d:
            raise CatalogSelectError(
                f"apical_diameter_mm ({da}) không được lớn hơn diameter_mm ({d})"
            )
        if collar >= length:
            raise CatalogSelectError(
                f"collar_height_mm ({collar}) phải nhỏ hơn length_mm ({length})"
            )
        z_dome = length - dome
        body_h = z_dome - collar
        if collar + dome >= length or not (math.isfinite(body_h) and body_h > 0.0):
            raise CatalogSelectError(
                f"collar_height_mm + apical_dome_height_mm ({collar + dome}) phải < length_mm ({length})"
            )
        if dome > 0.0 and not (collar < z_dome < length):
            raise CatalogSelectError(
                "apical_dome_height_mm suy biến theo độ chính xác float64 (length_mm - dome không nằm trong (collar, length))"
            )
        if collar == 0.0 and plat != d:
            raise CatalogSelectError(
                "collar_height_mm phải > 0 khi platform_diameter_mm khác diameter_mm"
            )
        vol = _analytical_volume(0.5 * plat, 0.5 * d, 0.5 * da, collar, body_h, dome)
        if not math.isfinite(vol) or vol <= 0.0:
            raise CatalogSelectError(
                "Thể tích giải tích implant tràn phạm vi số thực hữu hạn hoặc không dương"
            )

        object.__setattr__(self, "diameter_mm", d)
        object.__setattr__(self, "apical_diameter_mm", da)
        object.__setattr__(self, "length_mm", length)
        object.__setattr__(self, "collar_height_mm", collar)
        object.__setattr__(self, "platform_diameter_mm", plat)
        object.__setattr__(self, "apical_dome_height_mm", dome)
        object.__setattr__(self, "catalog_ref", ref)

    @property
    def body_height_mm(self) -> float:
        dome = 0.0 if self.apical_dome_height_mm is None else float(self.apical_dome_height_mm)
        return float((self.length_mm - dome) - self.collar_height_mm)

    @property
    def analytical_volume_mm3(self) -> float:
        """Thể tích giải tích chính xác (mm³) = cổ + thân nón cụt + vòm bán ellipsoid."""
        rp = 0.5 * float(self.platform_diameter_mm if self.platform_diameter_mm is not None else self.diameter_mm)
        rb = 0.5 * float(self.diameter_mm)
        ra = 0.5 * float(self.apical_diameter_mm)
        hc = float(self.collar_height_mm)
        hd = 0.0 if self.apical_dome_height_mm is None else float(self.apical_dome_height_mm)
        return _analytical_volume(rp, rb, ra, hc, self.body_height_mm, hd)

    def radius_at_depth(self, z_mm: float) -> float:
        """Bán kính ngoài giải tích (mm) tại độ sâu ``z_mm`` trong ``[0, length_mm]``."""
        z = _strict_real(z_mm, "z_mm", allow_zero=True)
        if z > self.length_mm:
            raise CatalogSelectError(f"z_mm ({z}) vượt ngoài [0, {self.length_mm}]")
        rp = 0.5 * float(self.platform_diameter_mm if self.platform_diameter_mm is not None else self.diameter_mm)
        rb = 0.5 * float(self.diameter_mm)
        ra = 0.5 * float(self.apical_diameter_mm)
        hc = float(self.collar_height_mm)
        hd = 0.0 if self.apical_dome_height_mm is None else float(self.apical_dome_height_mm)
        z_dome = self.length_mm - hd
        if hc > 0.0 and z <= hc:
            t = min(1.0, max(0.0, z / hc))
            return float(rp + (rb - rp) * t)
        if z <= z_dome or hd == 0.0:
            t = min(1.0, max(0.0, (z - hc) / self.body_height_mm))
            return float(rb + (ra - rb) * t)
        u = min(1.0, max(0.0, (z - z_dome) / hd))
        return float(ra * math.sqrt(max(0.0, 1.0 - u * u)))

    def frustum_segments(self) -> tuple[tuple[float, float, float, float], ...]:
        """Exact piecewise frustum segments ``(z_start_mm, seg_len_mm, d0_mm, d1_mm)`` for pair testing."""
        return implant_profile_frustum_segments(
            diameter_mm=self.diameter_mm,
            length_mm=self.length_mm,
            apex_diameter_mm=self.apical_diameter_mm,
            platform_diameter_mm=self.platform_diameter_mm,
            collar_height_mm=self.collar_height_mm,
            apical_dome_height_mm=0.0 if self.apical_dome_height_mm is None else self.apical_dome_height_mm,
        )

    @classmethod
    def from_entry(cls, entry: Any) -> "ParametricImplantSpec":
        """Dựng ``ParametricImplantSpec`` trực tiếp từ mục catalog đã xác thực, không tự bịa kích thước."""
        if isinstance(entry, cls):
            return entry
        if isinstance(entry, FspSize):
            if entry.component != "implant":
                raise CatalogSelectError("Không dựng mesh implant từ linh kiện không phải implant")
            return cls(
                diameter_mm=entry.d_top_mm,
                apical_diameter_mm=entry.d_base_mm,
                length_mm=entry.length_mm,
                collar_height_mm=0.0,
                platform_diameter_mm=entry.d_top_mm,
                apical_dome_height_mm=0.0,
                catalog_ref=entry.ref,
            )
        if isinstance(entry, ReviewedImplant):
            collar = 0.0 if entry.collar_height_mm is None else entry.collar_height_mm
            plat = entry.diameter_mm if entry.platform_diameter_mm is None else entry.platform_diameter_mm
            dome = 0.0 if entry.apical_dome_height_mm is None else entry.apical_dome_height_mm
            return cls(
                diameter_mm=entry.diameter_mm,
                apical_diameter_mm=entry.apex_diameter_mm,
                length_mm=entry.length_mm,
                collar_height_mm=collar,
                platform_diameter_mm=plat,
                apical_dome_height_mm=dome,
                catalog_ref=entry.ref,
            )
        if isinstance(entry, CatalogItem):
            apical = entry.diameter_mm if entry.apex_diameter_mm is None else entry.apex_diameter_mm
            collar = 0.0 if entry.collar_height_mm is None else entry.collar_height_mm
            plat = entry.diameter_mm if entry.platform_diameter_mm is None else entry.platform_diameter_mm
            dome = 0.0 if entry.apical_dome_height_mm is None else entry.apical_dome_height_mm
            return cls(
                diameter_mm=entry.diameter_mm,
                apical_diameter_mm=apical,
                length_mm=entry.length_mm,
                collar_height_mm=collar,
                platform_diameter_mm=plat,
                apical_dome_height_mm=dome,
                catalog_ref=entry.ref,
            )
        if isinstance(entry, Mapping):
            def _get(key: str, default: Any = None) -> Any:
                return entry.get(key, default)

            if "component" in entry:
                comp = entry["component"]
                if comp is not None and (type(comp) is not str or comp != "implant"):
                    raise CatalogSelectError("Không dựng mesh implant từ linh kiện không phải implant")
            if "diameter_mm" not in entry or "length_mm" not in entry:
                raise CatalogSelectError("CatalogEntry phải có diameter_mm và length_mm")
            d = _get("diameter_mm")
            length = _get("length_mm")
            apical_opt = _resolve_alias_attr(_get, ("apical_diameter_mm", "apex_diameter_mm"), "apical_diameter_mm")
            apical = d if apical_opt is None else apical_opt
            collar_opt = _resolve_alias_attr(_get, ("collar_height_mm", "neck_height_mm"), "collar_height_mm", allow_zero=True)
            collar = 0.0 if collar_opt is None else collar_opt
            plat = _resolve_alias_attr(
                _get,
                ("platform_diameter_mm", "neck_diameter_mm", "collar_diameter_mm"),
                "platform_diameter_mm",
            )
            dome = _resolve_alias_attr(
                _get,
                ("apical_dome_height_mm", "dome_height_mm", "apex_dome_height_mm"),
                "apical_dome_height_mm",
                allow_zero=True,
            )
            ref = _get("catalog_ref") if _get("catalog_ref") is not None else _get("ref")
            return cls(
                diameter_mm=d,
                apical_diameter_mm=apical,
                length_mm=length,
                collar_height_mm=collar,
                platform_diameter_mm=plat,
                apical_dome_height_mm=dome,
                catalog_ref=ref,
            )
        if entry is None or isinstance(entry, (bool, np.bool_, int, float, str, bytes)):
            raise CatalogSelectError(f"spec_or_entry không hợp lệ: {type(entry).__name__}")
        comp = getattr(entry, "component", None)
        if comp is not None and (type(comp) is not str or comp != "implant"):
            raise CatalogSelectError("Không dựng mesh implant từ linh kiện không phải implant")
        if not hasattr(entry, "diameter_mm") or not hasattr(entry, "length_mm"):
            raise CatalogSelectError("spec_or_entry phải cung cấp diameter_mm và length_mm")
        d = getattr(entry, "diameter_mm")
        length = getattr(entry, "length_mm")
        _attr = lambda k: getattr(entry, k, None)
        apical_opt = _resolve_alias_attr(_attr, ("apical_diameter_mm", "apex_diameter_mm"), "apical_diameter_mm")
        apical = d if apical_opt is None else apical_opt
        collar_opt = _resolve_alias_attr(_attr, ("collar_height_mm", "neck_height_mm"), "collar_height_mm", allow_zero=True)
        collar = 0.0 if collar_opt is None else collar_opt
        plat = _resolve_alias_attr(
            _attr,
            ("platform_diameter_mm", "neck_diameter_mm", "collar_diameter_mm"),
            "platform_diameter_mm",
        )
        dome = _resolve_alias_attr(
            _attr,
            ("apical_dome_height_mm", "dome_height_mm", "apex_dome_height_mm"),
            "apical_dome_height_mm",
            allow_zero=True,
        )
        ref = getattr(entry, "catalog_ref", None)
        if ref is None:
            ref = getattr(entry, "ref", None)
        return cls(
            diameter_mm=d,
            apical_diameter_mm=apical,
            length_mm=length,
            collar_height_mm=collar,
            platform_diameter_mm=plat,
            apical_dome_height_mm=dome,
            catalog_ref=ref,
        )


@dataclass(frozen=True)
class ParametricImplantMesh:
    """Lưới tam giác kín, hướng ngoài của implant tham số hóa trong ``CBCT_LPS``."""

    spec: ParametricImplantSpec
    vertices_lps: np.ndarray
    faces: np.ndarray
    pose_lps: np.ndarray
    n_segments: int
    euler_characteristic: int
    signed_volume_mm3: float
    analytical_volume_mm3: float
    surface_area_mm2: float
    n_boundary_edges: int
    n_nonmanifold_edges: int
    n_zero_area_faces: int
    is_watertight: bool
    frame: str = field(default="CBCT_LPS", init=False)
    status: str = field(default="ESTIMATED", init=False)
    requires_doctor_confirmation: bool = field(default=True, init=False)


def build_parametric_implant_mesh(
    spec_or_entry: Any,
    *,
    pose_lps: Any = None,
    n_segments: int = 36,
) -> ParametricImplantMesh:
    """Dựng lưới tam giác kín (Euler=2, hướng ngoài, bất biến SE(3)) từ ``ParametricImplantSpec``/``CatalogEntry``.

    Không tự bịa thông số hãng; fail closed (``CatalogSelectError``) khi kích thước không dương,
    ``NaN``/``Inf``/``bool``/``np.bool_``, ``apical_diameter_mm > diameter_mm``,
    ``collar_height_mm >= length_mm``, ``pose_lps`` không cứng/phản chiếu (``det < 0``), hoặc ``n_segments < 8``.
    """
    spec = ParametricImplantSpec.from_entry(spec_or_entry)
    pose = _validate_pose_lps(pose_lps, name="pose_lps")
    n_seg = _strict_int_bounds(
        n_segments,
        "n_segments",
        minimum=MIN_PARAMETRIC_SEGMENTS,
        maximum=MAX_PARAMETRIC_SEGMENTS,
    )

    rp = 0.5 * float(spec.platform_diameter_mm if spec.platform_diameter_mm is not None else spec.diameter_mm)
    rb = 0.5 * float(spec.diameter_mm)
    ra = 0.5 * float(spec.apical_diameter_mm)
    hc = float(spec.collar_height_mm)
    hd = 0.0 if spec.apical_dome_height_mm is None else float(spec.apical_dome_height_mm)
    length = float(spec.length_mm)
    z_dome_start = length - hd

    # Axial profile rings (z, r) strictly ordered from platform z=0 toward apex z=length.
    profile: list[tuple[float, float]] = []
    if hc > 0.0:
        profile.append((0.0, rp))
        profile.append((hc, rb))
    else:
        profile.append((0.0, rb))
    profile.append((z_dome_start, ra))
    if hd > 0.0:
        n_dome_steps = max(6, n_seg // 3)
        for step_idx in range(1, n_dome_steps):
            phi = (step_idx / float(n_dome_steps)) * (0.5 * math.pi)
            z_ring = z_dome_start + hd * math.sin(phi)
            r_ring = ra * math.cos(phi)
            profile.append((z_ring, r_ring))
    for k_ring in range(len(profile) - 1):
        if not (profile[k_ring][0] < profile[k_ring + 1][0]):
            raise CatalogSelectError("Các vòng tiết diện trục bị trùng z do suy biến độ chính xác float64")
    if hd > 0.0 and not (profile[-1][0] < length):
        raise CatalogSelectError("Vòng vòm chóp trùng đỉnh length_mm do suy biến độ chính xác float64")

    angles = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False, dtype=np.float64)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    ring_blocks: list[np.ndarray] = []
    for z_val, r_val in profile:
        ring = np.empty((n_seg, 3), dtype=np.float64)
        ring[:, 0] = r_val * cos_a
        ring[:, 1] = r_val * sin_a
        ring[:, 2] = z_val
        ring_blocks.append(ring)

    n_rings = len(profile)
    top_pole = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
    bot_pole = np.array([[0.0, 0.0, length]], dtype=np.float64)
    verts_local = np.vstack(ring_blocks + [top_pole, bot_pole])
    top_idx = n_rings * n_seg
    bot_idx = top_idx + 1

    # Outward-oriented triangulation (CCW when viewed from outside):
    # - Top cap at z=0 has outward normal -Z: (top_idx, j, i)
    # - Lateral strip between ring k and k+1 (z_{k+1} > z_k): (a, b, c) & (a, c, d)
    # - Bottom cap / dome apex pole at z=length has outward normal +Z: (last_i, last_j, bot_idx)
    idx_i = np.arange(n_seg, dtype=np.int64)
    idx_j = (idx_i + 1) % n_seg
    face_blocks: list[np.ndarray] = []

    top_faces = np.column_stack([np.full(n_seg, top_idx, dtype=np.int64), idx_j, idx_i])
    face_blocks.append(top_faces)

    for ring_idx in range(n_rings - 1):
        off0 = ring_idx * n_seg
        off1 = (ring_idx + 1) * n_seg
        a = off0 + idx_i
        b = off0 + idx_j
        c = off1 + idx_j
        d = off1 + idx_i
        face_blocks.append(np.column_stack([a, b, c]))
        face_blocks.append(np.column_stack([a, c, d]))

    last_off = (n_rings - 1) * n_seg
    bot_faces = np.column_stack([last_off + idx_i, last_off + idx_j, np.full(n_seg, bot_idx, dtype=np.int64)])
    face_blocks.append(bot_faces)
    faces = np.vstack(face_blocks).astype(np.int64, copy=False)

    verts_lps = (verts_local @ pose[:3, :3].T) + pose[:3, 3]
    if not np.all(np.isfinite(verts_lps)):
        raise CatalogSelectError("Tọa độ đỉnh sau biến đổi pose_lps không hữu hạn")

    try:
        topo = mesh_topology_report(verts_lps, faces)
    except MeshOpsError as exc:
        raise CatalogSelectError(f"Lưới implant không hợp lệ về topology: {exc}") from exc

    if (
        topo.euler_characteristic != 2
        or not topo.is_closed_manifold
        or topo.n_boundary_edges != 0
        or topo.n_nonmanifold_edges != 0
        or topo.n_zero_area_faces != 0
        or topo.n_index_degenerate_faces != 0
        or topo.n_unreferenced_vertices != 0
        or topo.n_duplicate_vertices != 0
        or topo.signed_volume is None
        or not math.isfinite(topo.signed_volume)
        or topo.signed_volume <= 0.0
    ):
        raise CatalogSelectError(
            "Lưới implant không đạt tiêu chuẩn kín/hướng ngoài "
            f"(Euler={topo.euler_characteristic}, boundary={topo.n_boundary_edges}, "
            f"nonmanifold={topo.n_nonmanifold_edges}, zero_area={topo.n_zero_area_faces}, "
            f"signed_volume={topo.signed_volume})"
        )

    verts_lps.setflags(write=False)
    faces.setflags(write=False)
    return ParametricImplantMesh(
        spec=spec,
        vertices_lps=verts_lps,
        faces=faces,
        pose_lps=pose,
        n_segments=n_seg,
        euler_characteristic=int(topo.euler_characteristic),
        signed_volume_mm3=float(topo.signed_volume),
        analytical_volume_mm3=spec.analytical_volume_mm3,
        surface_area_mm2=float(topo.surface_area),
        n_boundary_edges=int(topo.n_boundary_edges),
        n_nonmanifold_edges=int(topo.n_nonmanifold_edges),
        n_zero_area_faces=int(topo.n_zero_area_faces),
        is_watertight=bool(topo.is_watertight and topo.is_closed_manifold),
    )


__all__ = [
    "CatalogSelectError",
    "SizeMatch",
    "METHOD_BSR",
    "METHOD_IVN",
    "select_catalog_refs",
    "catalog_subset_refs",
    "RankingComparison",
    "compare_catalog_rankings",
    "implant_profile_frustum_segments",
    "implant_profile_solid_segments",
    "ParametricImplantSpec",
    "ParametricImplantMesh",
    "build_parametric_implant_mesh",
]
