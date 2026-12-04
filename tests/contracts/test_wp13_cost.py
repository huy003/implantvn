"""Contract WP-13. Viết bởi Technical Lead; implementation agent KHÔNG được sửa file này.
Khi WP xong: xóa marker xfail (strict=True sẽ báo XPASS -> fail để nhắc)."""
import pytest

from ivn.cost import CostError, load_price_catalog, present_options, price_option

pytestmark = pytest.mark.xfail(strict=True, reason="WP-13 chưa implement")

RAW = {"version": "SYNTHETIC-2026-12", "currency": "VND", "valid_from": "2026-12-01", "valid_to": "2026-12-31",
       "items": {"implant_fixture": 12000000, "abutment": 3000000, "crown_zirconia": 5000000,
                 "bone_graft_per_0_5cc": 2500000, "membrane": 3500000, "sinus_lift_closed": 6000000}}
OPT_A = {"id": "A", "approved": True, "items": ["implant_fixture", "abutment", "crown_zirconia"]}
OPT_B = {"id": "B", "approved": True, "items": ["implant_fixture", "abutment", "crown_zirconia", "membrane"],
         "graft_volume_cm3": 0.074}


def test_expired_catalog_refused():
    with pytest.raises(CostError):
        load_price_catalog(RAW, today="2027-01-05")


def test_deterministic_component_sum():
    cat = load_price_catalog(RAW, today="2026-12-04")
    p = price_option(OPT_A, cat)
    assert p["total_vnd"] == 20000000
    assert p["catalog_version"] == "SYNTHETIC-2026-12"
    assert {c["item"] for c in p["components"]} == set(OPT_A["items"])


def test_graft_units_rounded_up_and_flagged_as_estimate():
    cat = load_price_catalog(RAW, today="2026-12-04")
    p = price_option(OPT_B, cat)
    assert p["total_vnd"] == 20000000 + 3500000 + 2500000   # 0.074 cc -> 1 đơn vị 0.5 cc
    assert p["has_uncertain_components"] is True


def test_unknown_item_or_unapproved_option_refused():
    cat = load_price_catalog(RAW, today="2026-12-04")
    with pytest.raises(CostError):
        price_option({"id": "X", "approved": True, "items": ["laser_magic"]}, cat)
    with pytest.raises(CostError):
        price_option({**OPT_A, "approved": False}, cat)


def test_budget_sorts_never_filters():
    cat = load_price_catalog(RAW, today="2026-12-04")
    priced = [price_option(OPT_B, cat), price_option(OPT_A, cat)]
    out = present_options(priced, budget_vnd=15000000)
    assert [o["id"] for o in out] == ["A", "B"]
    assert len(out) == 2 and all("within_budget" in o for o in out)
