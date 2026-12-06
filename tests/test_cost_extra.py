"""Unit tests độc lập cho WP-13 (ivn/cost.py). Không thay thế contract test."""
import ast
from decimal import Decimal
import math
from pathlib import Path

import numpy as np
import pytest

import ivn.cost as cost_mod
from ivn.cost import (
    GRAFT_ITEM_KEY,
    GRAFT_UNIT_CM3,
    CostError,
    graft_units,
    load_price_catalog,
    present_options,
    price_option,
)
from ivn.report_guard import check_text

RAW = {
    "version": "SYNTHETIC-2026-12",
    "currency": "VND",
    "valid_from": "2026-12-01",
    "valid_to": "2026-12-31",
    "items": {
        "implant_fixture": 12000000,
        "abutment": 3000000,
        "crown_zirconia": 5000000,
        "bone_graft_per_0_5cc": 2500000,
        "membrane": 3500000,
        "sinus_lift_closed": 6000000,
    },
}


def test_catalog_boundary_dates_and_not_yet_valid():
    assert load_price_catalog(RAW, today="2026-12-01")["version"] == "SYNTHETIC-2026-12"
    assert load_price_catalog(RAW, today="2026-12-31")["version"] == "SYNTHETIC-2026-12"
    with pytest.raises(CostError, match="chưa có hiệu lực"):
        load_price_catalog(RAW, today="2026-11-30")
    with pytest.raises(CostError, match="hết hạn"):
        load_price_catalog(RAW, today="2027-01-01")


def test_catalog_rejects_bad_schema_prices_and_currency():
    with pytest.raises(CostError):
        load_price_catalog({**RAW, "currency": "USD"}, today="2026-12-04")
    with pytest.raises(CostError):
        load_price_catalog({**RAW, "valid_from": "2026-12-31", "valid_to": "2026-12-01"}, today="2026-12-15")
    with pytest.raises(CostError):
        load_price_catalog({**RAW, "items": {"implant_fixture": 0}}, today="2026-12-04")
    with pytest.raises(CostError):
        load_price_catalog({**RAW, "items": {"implant_fixture": -100}}, today="2026-12-04")
    with pytest.raises(CostError):
        load_price_catalog({**RAW, "items": {"implant_fixture": True}}, today="2026-12-04")
    with pytest.raises(CostError):
        load_price_catalog({**RAW, "items": {"implant_fixture": 12000000.5}}, today="2026-12-04")
    with pytest.raises(CostError):
        load_price_catalog(RAW, today="20261204")


def test_catalog_defensive_copy():
    raw_copy = {**RAW, "items": dict(RAW["items"])}
    cat = load_price_catalog(raw_copy, today="2026-12-04")
    raw_copy["items"]["implant_fixture"] = 1
    assert cat["items"]["implant_fixture"] == 12000000


def test_graft_rounding_boundaries_and_invalid_volumes():
    cat = load_price_catalog(RAW, today="2026-12-04")
    base = {"id": "G", "approved": True, "items": ["implant_fixture"]}

    # Đúng 0.5 cc -> 1 đơn vị; 0.501 cc -> 2 đơn vị; 1.0 cc -> 2 đơn vị; 1.01 cc -> 3 đơn vị
    assert price_option({**base, "graft_volume_cm3": 0.5}, cat)["total_vnd"] == 12000000 + 2500000
    assert price_option({**base, "graft_volume_cm3": 0.501}, cat)["total_vnd"] == 12000000 + 5000000
    assert price_option({**base, "graft_volume_cm3": 1.0}, cat)["total_vnd"] == 12000000 + 5000000
    assert price_option({**base, "graft_volume_cm3": 1.01}, cat)["total_vnd"] == 12000000 + 7500000

    # Không có graft -> has_uncertain_components False
    p_no_graft = price_option(base, cat)
    assert p_no_graft["has_uncertain_components"] is False

    # Fail-closed cho giá trị âm, 0, NaN, inf, bool, và tính trùng
    for bad_vol in (0, 0.0, -0.1, float("nan"), float("inf"), True):
        with pytest.raises(CostError):
            price_option({**base, "graft_volume_cm3": bad_vol}, cat)
    with pytest.raises(CostError, match="trùng"):
        price_option(
            {"id": "DUP", "approved": True, "items": ["implant_fixture", "bone_graft_per_0_5cc"], "graft_volume_cm3": 0.2},
            cat,
        )


def test_option_approval_must_be_strict_true_and_non_empty_items():
    cat = load_price_catalog(RAW, today="2026-12-04")
    for bad_approved in (False, None, 1, "yes"):
        with pytest.raises(CostError):
            price_option({"id": "A", "approved": bad_approved, "items": ["implant_fixture"]}, cat)
    with pytest.raises(CostError):
        price_option({"id": "A", "approved": True, "items": []}, cat)


def test_present_options_budget_none_and_immutability_and_within_budget():
    cat = load_price_catalog(RAW, today="2026-12-04")
    p_low = price_option({"id": "A", "approved": True, "items": ["implant_fixture", "abutment", "crown_zirconia"]}, cat)
    p_mid = price_option({"id": "B", "approved": True, "items": ["implant_fixture", "abutment", "crown_zirconia", "membrane"]}, cat)
    p_high = price_option(
        {"id": "C", "approved": True, "items": ["implant_fixture", "abutment", "crown_zirconia", "sinus_lift_closed"]},
        cat,
    )

    # budget_vnd = None -> within_budget là None (không dùng False/0 cho "chưa biết")
    out_none = present_options([p_high, p_low, p_mid], budget_vnd=None)
    assert [o["id"] for o in out_none] == ["A", "B", "C"]
    assert all(o["within_budget"] is None for o in out_none)
    assert "within_budget" not in p_low  # không mutate đầu vào

    # budget = 24_000_000 -> A (20M) và B (23.5M) trong ngân sách, C (26M) vượt nhưng vẫn giữ lại
    out_24m = present_options([p_high, p_mid, p_low], budget_vnd=24000000)
    assert [o["id"] for o in out_24m] == ["A", "B", "C"]
    assert [o["within_budget"] for o in out_24m] == [True, True, False]

    # budget không hợp lệ -> fail closed
    for bad_budget in (0, -1, True, 15000000.5):
        with pytest.raises(CostError):
            present_options([p_low], budget_vnd=bad_budget)


def test_priced_output_passes_report_guard():
    cat = load_price_catalog(RAW, today="2026-12-04")
    p = price_option(
        {"id": "B", "approved": True, "items": ["implant_fixture", "abutment", "crown_zirconia", "membrane"], "graft_volume_cm3": 0.074},
        cat,
    )
    txt = "Phương án 1: tổng chi phí dự kiến 26.000.000 VND (vật liệu ghép 2.500.000 VND cho 0,074 cm³)."
    assert check_text(txt, {"cost": p}) == []


def test_graft_units_exact_boundaries_and_fail_closed():
    """A7-03c: single-source-of-truth graft_units(volume_cm3) boundaries and fail-closed validation."""
    assert "graft_units" in getattr(cost_mod, "__all__", ())
    assert GRAFT_UNIT_CM3 == Decimal("0.5")

    expected_cases = [
        (0, 0),
        (0.0, 0),
        (-0.0, 0),
        (1e-9, 1),
        (math.nextafter(0.0, 1.0), 1),
        (0.074, 1),
        (0.499999, 1),
        (math.nextafter(0.5, 0.0), 1),
        (0.5, 1),
        (math.nextafter(0.5, 1.0), 2),
        (0.500001, 2),
        (1.0, 2),
        (1.000001, 3),
        (1.5, 3),
        (1.500001, 4),
        (np.float64(0.5), 1),
        (np.float32(0.5), 1),
        (np.float64(0.500001), 2),
        (np.int64(1), 2),
    ]
    for vol, exp_units in expected_cases:
        got = graft_units(vol)  # type: ignore[arg-type]
        assert type(got) is int, f"graft_units({vol!r}) returned {type(got).__name__}"
        assert got == exp_units, f"graft_units({vol!r}) == {got}, expected {exp_units}"

    bad_inputs = [
        None,
        True,
        False,
        np.bool_(True),
        np.bool_(False),
        np.array(True),
        np.array(0.5),
        "0.5",
        b"0.5",
        complex(0.5, 0.0),
        Decimal("0.5"),
        float("nan"),
        float("inf"),
        float("-inf"),
        -1e-9,
        -0.1,
        -1.0,
        np.float64("nan"),
        np.float64("-0.5"),
    ]
    for bad in bad_inputs:
        with pytest.raises(CostError):
            graft_units(bad)  # type: ignore[arg-type]


def test_graft_units_parity_with_price_option_and_single_definition_ast():
    """A7-03c: price_option delegates to graft_units and ROUND_CEILING exists only in graft_units."""
    cat = load_price_catalog(RAW, today="2026-12-04")
    base = {"id": "PARITY", "approved": True, "items": ["implant_fixture"]}
    fixture_price = RAW["items"]["implant_fixture"]
    unit_price = RAW["items"][GRAFT_ITEM_KEY]

    for vol in (1e-9, 0.074, 0.5, 0.500001, 1.0, 1.5, 2.0001):
        units = graft_units(vol)
        priced = price_option({**base, "graft_volume_cm3": vol}, cat)
        graft_comp = next(c for c in priced["components"] if c["item"] == GRAFT_ITEM_KEY)
        assert graft_comp["quantity"] == units
        assert graft_comp["subtotal_vnd"] == units * unit_price
        assert priced["total_vnd"] == fixture_price + units * unit_price
        assert priced["has_uncertain_components"] is True

    # AST check: price_option calls graft_units, and ROUND_CEILING is only referenced in graft_units
    cost_path = Path(cost_mod.__file__)
    tree = ast.parse(cost_path.read_text(encoding="utf-8"), filename=str(cost_path), feature_version=(3, 9))
    fn_by_name = {
        node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)
    }
    price_calls = {
        n.func.id
        for n in ast.walk(fn_by_name["price_option"])
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    }
    assert "graft_units" in price_calls

    for fn_name, fn_node in fn_by_name.items():
        uses_round_ceiling = any(
            isinstance(n, ast.Name) and n.id == "ROUND_CEILING" for n in ast.walk(fn_node)
        )
        if fn_name == "graft_units":
            assert uses_round_ceiling is True
        else:
            assert uses_round_ceiling is False, f"Unexpected ROUND_CEILING in ivn.cost.{fn_name}"
