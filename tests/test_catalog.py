"""Unit tests cho ivn/catalog.py và config/catalogs/SYNTHETIC.json (A5-02)."""
from __future__ import annotations

import json
from dataclasses import FrozenInstanceError
from pathlib import Path, PureWindowsPath

import pytest

from ivn.catalog import (
    REQUIRED_ITEM_FIELDS,
    CatalogError,
    CatalogItem,
    load_catalog,
    load_catalog_metadata,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SYNTHETIC_CATALOG_PATH = REPO_ROOT / "config" / "catalogs" / "SYNTHETIC.json"


def _valid_item_dict(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "manufacturer": "SYNTHETIC_MFG",
        "model": "SYNTH-Line",
        "ref": "SYNTH-4.0x10.0",
        "diameter_mm": 4.0,
        "length_mm": 10.0,
        "kind": "standard",
        "platform": "SYNTH-RP-4.0",
    }
    base.update(overrides)
    return base


def _write_catalog(tmp_path: Path, payload: object, name: str = "catalog.json") -> Path:
    target = tmp_path / name
    target.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return target


def test_huge_json_integer_is_rejected_as_catalog_error(tmp_path):
    item = _valid_item_dict(length_mm=10 ** 400)
    with pytest.raises(CatalogError, match="length_mm"):
        load_catalog(_write_catalog(tmp_path, {"units": "mm", "items": [item]}))


def test_load_synthetic_catalog_valid():
    items = load_catalog(SYNTHETIC_CATALOG_PATH)
    assert len(items) == 8
    assert all(isinstance(item, CatalogItem) for item in items)
    assert all(item.manufacturer == "SYNTHETIC_MFG" for item in items)

    refs = {item.ref for item in items}
    assert {
        "SYNTH-3.5x8.5",
        "SYNTH-4.0x8.5",
        "SYNTH-4.0x10.0",
        "SYNTH-4.0x11.5",
        "SYNTH-4.5x10.0",
        "SYNTH-5.0x10.0",
    }.issubset(refs)

    kinds = {item.kind for item in items}
    assert {"narrow", "short", "standard", "wide"}.issubset(kinds)

    meta = load_catalog_metadata(SYNTHETIC_CATALOG_PATH)
    assert meta["catalog_kind"] == "SYNTHETIC_DEMO"
    assert meta["not_real_clinical_products"] is True
    assert meta["units"] == "mm"
    assert "SYNTHETIC" in meta["note"]


def test_windows_style_path_handling(tmp_path: Path):
    win_rel = PureWindowsPath(r"config\catalogs\SYNTHETIC.json")
    resolved = REPO_ROOT.joinpath(*win_rel.parts)
    items_from_path = load_catalog(resolved)
    items_from_str = load_catalog(str(resolved))
    assert items_from_path == items_from_str

    nested = tmp_path / "clinic_a" / "catalogs"
    nested.mkdir(parents=True)
    cat_file = _write_catalog(nested, {"units": "mm", "items": [_valid_item_dict()]})
    assert len(load_catalog(cat_file)) == 1
    assert len(load_catalog(str(cat_file))) == 1


def test_missing_file_and_malformed_json(tmp_path: Path):
    with pytest.raises(CatalogError, match="Không tìm thấy"):
        load_catalog(tmp_path / "does_not_exist.json")

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(CatalogError, match="JSON"):
        load_catalog(bad_json)

    bad_utf8 = tmp_path / "bad_utf8.json"
    bad_utf8.write_bytes(b"\xff\xfe\x00\x00")
    with pytest.raises(CatalogError):
        load_catalog(bad_utf8)

    list_root = _write_catalog(tmp_path, [_valid_item_dict()])
    with pytest.raises(CatalogError, match="object"):
        load_catalog(list_root)


def test_missing_or_invalid_units(tmp_path: Path):
    no_units = _write_catalog(tmp_path, {"items": [_valid_item_dict()]})
    with pytest.raises(CatalogError, match="units"):
        load_catalog(no_units)

    for bad_unit in ("cm", "in", "inch", "MM", "", None, 1):
        path = _write_catalog(tmp_path, {"units": bad_unit, "items": [_valid_item_dict()]})
        with pytest.raises(CatalogError, match="mm"):
            load_catalog(path)

    unit_singular = _write_catalog(tmp_path, {"unit": "mm", "items": [_valid_item_dict()]})
    with pytest.raises(CatalogError, match="units"):
        load_catalog(unit_singular)


def test_empty_or_invalid_items_container(tmp_path: Path):
    for payload in (
        {"units": "mm"},
        {"units": "mm", "items": []},
        {"units": "mm", "items": {}},
        {"units": "mm", "items": ["not-an-object"]},
    ):
        path = _write_catalog(tmp_path, payload)
        with pytest.raises(CatalogError):
            load_catalog(path)


def test_duplicate_ref_rejected(tmp_path: Path):
    dup_exact = _write_catalog(
        tmp_path,
        {
            "units": "mm",
            "items": [
                _valid_item_dict(ref="SYNTH-4.0x10.0"),
                _valid_item_dict(ref="SYNTH-4.0x10.0", length_mm=11.5),
            ],
        },
        name="dup_exact.json",
    )
    with pytest.raises(CatalogError, match="SYNTH-4.0x10.0"):
        load_catalog(dup_exact)

    dup_whitespace = _write_catalog(
        tmp_path,
        {
            "units": "mm",
            "items": [
                _valid_item_dict(ref="SYNTH-4.0x10.0"),
                _valid_item_dict(ref="  SYNTH-4.0x10.0  "),
            ],
        },
        name="dup_ws.json",
    )
    with pytest.raises(CatalogError, match="SYNTH-4.0x10.0"):
        load_catalog(dup_whitespace)


@pytest.mark.parametrize("missing_field", REQUIRED_ITEM_FIELDS)
def test_missing_required_field_rejected(tmp_path: Path, missing_field: str):
    item = _valid_item_dict()
    del item[missing_field]
    path = _write_catalog(tmp_path, {"units": "mm", "items": [item]})
    with pytest.raises(CatalogError, match=missing_field):
        load_catalog(path)


@pytest.mark.parametrize("field", ("manufacturer", "model", "ref", "kind", "platform"))
@pytest.mark.parametrize("bad_value", ("", "   ", "\t\n", None, 123, True, []))
def test_empty_or_non_string_fields_rejected(tmp_path: Path, field: str, bad_value: object):
    item = _valid_item_dict(**{field: bad_value})
    path = _write_catalog(tmp_path, {"units": "mm", "items": [item]})
    with pytest.raises(CatalogError, match=field):
        load_catalog(path)


@pytest.mark.parametrize("field", ("diameter_mm", "length_mm"))
@pytest.mark.parametrize("bad_value", (0, 0.0, -1, -4.5, True, False, "4.0", None))
def test_invalid_numeric_dimensions_rejected(tmp_path: Path, field: str, bad_value: object):
    item = _valid_item_dict(**{field: bad_value})
    path = _write_catalog(tmp_path, {"units": "mm", "items": [item]})
    with pytest.raises(CatalogError, match=field):
        load_catalog(path)


@pytest.mark.parametrize("field", ("diameter_mm", "length_mm"))
@pytest.mark.parametrize("non_finite", (float("nan"), float("inf"), float("-inf")))
def test_nan_and_inf_rejected_in_dataclass_and_json(tmp_path: Path, field: str, non_finite: float):
    kwargs = _valid_item_dict(**{field: non_finite})
    with pytest.raises(CatalogError):
        CatalogItem(**kwargs)  # type: ignore[arg-type]

    json_token = "NaN" if non_finite != non_finite else ("Infinity" if non_finite > 0 else "-Infinity")
    raw_text = (
        '{"units": "mm", "items": [{"manufacturer": "SYNTHETIC_MFG", "model": "SYNTH-Line", '
        '"ref": "SYNTH-X", "diameter_mm": '
        + (json_token if field == "diameter_mm" else "4.0")
        + ', "length_mm": '
        + (json_token if field == "length_mm" else "10.0")
        + ', "kind": "standard", "platform": "SYNTH-RP"}]}'
    )
    bad_file = tmp_path / f"nonfinite_{field}.json"
    bad_file.write_text(raw_text, encoding="utf-8")
    with pytest.raises(CatalogError):
        load_catalog(bad_file)


def test_catalog_item_frozen_and_normalizes_int_and_whitespace():
    item = CatalogItem(
        manufacturer="  SYNTHETIC_MFG ",
        model=" SYNTH-Line ",
        ref=" SYNTH-4.0x10 ",
        diameter_mm=4,
        length_mm=10,
        kind=" standard ",
        platform=" SYNTH-RP ",
    )
    assert item.manufacturer == "SYNTHETIC_MFG"
    assert item.model == "SYNTH-Line"
    assert item.ref == "SYNTH-4.0x10"
    assert item.kind == "standard"
    assert item.platform == "SYNTH-RP"
    assert isinstance(item.diameter_mm, float) and item.diameter_mm == 4.0
    assert isinstance(item.length_mm, float) and item.length_mm == 10.0

    with pytest.raises(FrozenInstanceError):
        item.ref = "MUTATED"  # type: ignore[misc]
