"""P-01 / A12: chọn catalog theo khoảng cách Euclid tương đối (tái hiện BSR, K24 §3/§8). Đáp án tính tay, 100% synthetic."""
from __future__ import annotations

import math

import pytest

from ivn.catalog import CatalogItem
from ivn.catalog_select import CatalogSelectError, catalog_subset_refs, select_catalog_refs


def item(ref, d, length):
    return CatalogItem("M", "mod", ref, d, length, "standard", "P")


# Mục tiêu D*=4.0, L*=10.0. Khoảng cách tính tay: A=0; B=C=0.125 (eD=-/+0.125); D=0.15 (eL); E=0.2 (eL=-0.2);
# F=sqrt(0.25^2+0.3^2)=sqrt(0.1525).
CAT = [item("C", 4.5, 10.0), item("F", 5.0, 13.0), item("E", 4.0, 8.0), item("D", 4.0, 11.5),
       item("A", 4.0, 10.0), item("B", 3.5, 10.0)]


def test_default_method_is_bsr_and_ranks_all_by_hand_computed_distance():
    r = select_catalog_refs(CAT, 4.0, 10.0)
    assert [m.ref for m in r] == ["A", "B", "C", "D", "E", "F"]   # B, C hòa 0.125: D nhỏ hơn (B 3.5) thắng
    dist = {m.ref: m.score for m in r}
    assert dist["A"] == 0.0
    assert dist["B"] == pytest.approx(0.125) and dist["C"] == pytest.approx(0.125)
    assert dist["D"] == pytest.approx(0.15) and dist["E"] == pytest.approx(0.2)
    assert dist["F"] == pytest.approx(math.sqrt(0.1525))
    assert all(m.method == "bsr_euclid" for m in r)
    assert all(m.within_tolerance is None and m.violations == () for m in r)  # không đưa dung sai -> không kiểm


def test_tie_keeps_first_after_d_then_l_sort_not_catalog_order():
    # Hòa chính xác: dist(B)=dist(C)=0.125. Dù C đứng đầu danh sách, B (D nhỏ hơn) thắng.
    assert select_catalog_refs([item("C", 4.5, 10.0), item("B", 3.5, 10.0)], 4.0, 10.0)[0].ref == "B"
    # Hòa chính xác với cùng D: eL = +/-0.1 -> L=9 và L=11 cùng khoảng cách 0.1; L ngắn thắng.
    r = select_catalog_refs([item("Long", 4.0, 11.0), item("Short", 4.0, 9.0)], 4.0, 10.0)
    assert [m.ref for m in r] == ["Short", "Long"]
    # Trùng hẳn (D, L): sort ổn định -> giữ thứ tự đầu vào (strict '<' không thay thế mục trước).
    r = select_catalog_refs([item("X2", 4.0, 10.0), item("X1", 4.0, 10.0)], 4.0, 10.0)
    assert [m.ref for m in r] == ["X2", "X1"]


def test_permutation_invariant_except_exact_duplicates():
    base = [m.ref for m in select_catalog_refs(CAT, 4.0, 10.0)]
    for perm in (CAT[::-1], CAT[2:] + CAT[:2]):
        assert [m.ref for m in select_catalog_refs(perm, 4.0, 10.0)] == base


def test_dl_labels_are_length_over_p6_diameter_over_p7():
    # Mục D=4.0, L=10.0; yêu cầu D*=3.0, L*=12.0: eD=(4-3)/3, eL=(10-12)/12 -> sqrt(1/9 + 1/36)=sqrt(5/36).
    m = select_catalog_refs([item("X", 4.0, 10.0)], 3.0, 12.0)[0]
    assert m.score == pytest.approx(math.sqrt(5.0 / 36.0))
    assert m.eps_d == pytest.approx(1.0 / 3.0) and m.eps_l == pytest.approx(2.0 / 12.0)
    # Nhãn nếu nhầm D<->L cho giá trị khác hẳn: sqrt(((4-12)/12)^2 + ((10-3)/3)^2)
    assert abs(m.score - math.sqrt((8 / 12) ** 2 + (7 / 3) ** 2)) > 1.0
    # Xếp hạng phụ thuộc đúng trục: lệch 10% đường kính (4.4x10) tốt hơn lệch 15% chiều dài (4.0x11.5).
    r = select_catalog_refs([item("L15", 4.0, 11.5), item("D10", 4.4, 10.0)], 4.0, 10.0)
    assert [x.ref for x in r] == ["D10", "L15"]


def test_tolerance_is_post_check_report_not_filter():
    r = select_catalog_refs(CAT, 4.0, 10.0, rel_tol_d=0.125, rel_tol_l=0.15, allow_wider=False, allow_longer=True)
    assert [m.ref for m in r] == ["A", "B", "C", "D", "E", "F"]   # xếp hạng và số mục KHÔNG đổi
    flag = {m.ref: m for m in r}
    assert flag["A"].within_tolerance is True
    assert flag["B"].within_tolerance is True                       # |eD| = 0.125 đúng biên -> đạt
    assert flag["C"].within_tolerance is False and any("allow_wider" in v for v in flag["C"].violations)
    assert flag["D"].within_tolerance is True                       # |eL| = 0.15 đúng biên
    assert flag["E"].within_tolerance is False and any("tol_l" in v for v in flag["E"].violations)
    assert flag["F"].within_tolerance is False and len(flag["F"].violations) >= 2


def test_empty_catalog_and_invalid_inputs_raise():
    with pytest.raises(CatalogSelectError):
        select_catalog_refs([], 4.0, 10.0)
    for d, length in ((float("nan"), 10.0), (0.0, 10.0), (4.0, -1.0), (True, 10.0), (4.0, float("inf"))):
        with pytest.raises(CatalogSelectError):
            select_catalog_refs(CAT, d, length)
    with pytest.raises(CatalogSelectError):
        select_catalog_refs(CAT, 4.0, 10.0, rel_tol_d=0.1)           # chỉ một dung sai
    with pytest.raises(CatalogSelectError):
        select_catalog_refs(CAT, 4.0, 10.0, method="khong_co")
    with pytest.raises(CatalogSelectError):
        select_catalog_refs([item("A", 4.0, 10.0), item("A", 5.0, 10.0)], 4.0, 10.0)
    bad = type("I", (), {"ref": "N", "diameter_mm": float("nan"), "length_mm": 10.0})()
    with pytest.raises(CatalogSelectError):
        select_catalog_refs([bad], 4.0, 10.0)


def test_never_falls_back_silently_far_item_still_ranked_and_flagged():
    r = select_catalog_refs([item("F", 5.0, 13.0)], 4.0, 10.0, rel_tol_d=0.1, rel_tol_l=0.1,
                            allow_wider=True, allow_longer=True)
    assert r[0].ref == "F" and r[0].within_tolerance is False      # báo cáo, người gọi quyết định


def test_ivn_maxscore_variant_still_callable_and_differs_from_bsr():
    kw = dict(rel_tol_d=0.125, rel_tol_l=0.2, allow_wider=True, allow_longer=True)
    old = select_catalog_refs(CAT, 4.0, 10.0, method="ivn_maxscore", **kw)
    assert [m.ref for m in old] == ["A", "D", "E", "B", "C"]       # lọc cứng (F loại), xếp theo max-score
    assert all(m.method == "ivn_maxscore" for m in old)
    # Hai công thức xếp hạng khác nhau ở cặp (D, E): Euclid D 0.15 < E 0.2; max-score D 0.75 < E 1.0 (cùng thứ tự)
    # nhưng B/C (0.125) đứng trước D/E ở Euclid, sau D/E ở max-score.
    assert [m.ref for m in select_catalog_refs(CAT, 4.0, 10.0)][:3] == ["A", "B", "C"]
    assert catalog_subset_refs(select_catalog_refs(CAT, 4.0, 10.0), top_n=2) == ("A", "B")
    with pytest.raises(CatalogSelectError):
        catalog_subset_refs([], top_n=0)
