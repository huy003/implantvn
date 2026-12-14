"""V2-16 unit probes. All numbers and identifiers are disposable fixtures."""
from __future__ import annotations

import json
import sys
from copy import deepcopy
from pathlib import Path

import pytest

from ivn import real_setup as setup
from ivn.catalog import load_catalog
from scripts.ivn_setup_clinic import main

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "slicer" / "ImplantVN"))
from ImplantVNLib.logic import real_unlock
from ImplantVNLib.logic.real_unlock_editor import RealUnlockEditor


@pytest.fixture(autouse=True)
def local_paths(tmp_path, monkeypatch):
    monkeypatch.setenv("IVN_REAL_CATALOG_FILE", str(tmp_path / "local" / "catalog.json"))
    monkeypatch.setenv("IVN_REAL_UNLOCK_FILE", str(tmp_path / "local" / "unlock.json"))


def catalog_data():
    return dict(
        manufacturer="Fixture", system="A", source_note="Tài liệu thử", units="mm", catalog_version="1",
        items=[dict(manufacturer="Fixture", model="M", ref="I", kind="standard", platform="P",
                    diameter_mm=4, length_mm=10, apex_diameter_mm=3)],
        components=[
            dict(component="drill_sleeve", ref="S", inner_diameter_mm=4, outer_diameter_mm=5,
                 height_mm=3, offset_mm=0),
            dict(component="model_pin", ref="P", diameter_mm=2, length_mm=8, handle_length_mm=0),
        ],
        drill_kit=dict(kit_ref="K", compatible_implant_refs=["I"], drill_tip_length_mm=1,
                       available_drill_lengths_mm=[18, 26],
                       handpiece=dict(kit_ref="K", ref="H", short_mm=10, long_mm=12, source="Fixture")),
    )


def unlock_data():
    # Standalone test values, keyed by name rather than the template's display order.
    special = {"registration.min_landmark_pairs": 3, "sinus.bone_threshold": 2}
    return dict(preset_source=setup.APPROVED_SOURCE, thresholds=[
        dict(key=key, approved_value=special.get(key, 1), approved_at="2026-12-13T10:10:10Z")
        for key in reversed(real_unlock.KNOWN_KEYS)
    ])


def _file(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def test_catalog_round_trip_v203_and_real_reader():
    data = catalog_data()
    original = deepcopy(data)
    path = setup.save_catalog(data)
    assert path == setup.catalog_path() and data == original
    assert [c["component"] for c in setup.read_json(path)["components"]] == ["sleeve", "pin"]
    assert load_catalog(path)[0].ref == "I"
    items, reason = real_unlock.real_catalog_status()
    assert items and not reason


@pytest.mark.parametrize("key", ["manufacturer", "system", "source_note", "catalog_version", "units"])
def test_missing_provenance(key):
    data = catalog_data()
    del data[key]
    with pytest.raises(setup.SetupError, match=key):
        setup.validate_catalog(data)


@pytest.mark.parametrize("field,value", [
    ("catalog_kind", " synthetic_DEMO "), ("not_real_clinical_products", True),
    ("system", "SYNTHETIC"), ("source_note", "SYNTHETIC-CLINIC"),
])
def test_demo_cannot_be_relabelled(field, value):
    data = catalog_data()
    data[field] = value
    with pytest.raises(setup.SetupError, match="SYNTHETIC"):
        setup.save_catalog(data)
    with pytest.raises(setup.SetupError, match="SYNTHETIC"):
        setup.validate_catalog(setup.read_json(setup.CONFIG / "catalogs" / "SYNTHETIC.json"))
    assert not setup.catalog_path().exists()


@pytest.mark.parametrize("value", [True, False, "1", None, 0, -1, float("nan"), float("inf"), 10**400])
@pytest.mark.parametrize("group,index,key", [
    ("items", 0, "diameter_mm"), ("items", 0, "length_mm"), ("items", 0, "apex_diameter_mm"),
    ("components", 0, "inner_diameter_mm"), ("components", 0, "outer_diameter_mm"),
    ("components", 0, "height_mm"), ("components", 1, "diameter_mm"),
])
def test_dimensions_are_finite_positive_numbers(group, index, key, value):
    data = catalog_data()
    data[group][index][key] = value
    with pytest.raises(setup.SetupError):
        setup.validate_catalog(data)


@pytest.mark.parametrize("group", ["items", "components"])
def test_duplicate_ref(group):
    data = catalog_data()
    data[group].append(dict(data[group][0]))
    with pytest.raises(setup.SetupError, match="trùng"):
        setup.validate_catalog(data)


@pytest.mark.parametrize("mutation", [
    lambda d: d["components"][0].update(inner_diameter_mm=5),
    lambda d: d["components"][0].update(offset_mm=-1),
    lambda d: d["components"][0].update(lip=dict(diameter_mm=5, height_mm=1)),
    lambda d: d["components"].pop(0),
    lambda d: d["components"][1].update(handle_length_mm=-1),
    lambda d: d["drill_kit"].update(compatible_implant_refs=["unknown"]),
    lambda d: d["items"].append(dict(d["items"][0], ref="II")),
    lambda d: d["drill_kit"]["handpiece"].update(short_mm=12),
    lambda d: d["drill_kit"]["handpiece"].update(kit_ref="other"),
    lambda d: d["drill_kit"].update(available_drill_lengths_mm=[True]),
    lambda d: d["items"][0].update(model="Synthetic"),
])
def test_kit_gate(mutation):
    data = catalog_data()
    mutation(data)
    with pytest.raises(setup.SetupError):
        setup.save_catalog(data)
    assert not setup.catalog_path().exists()


def test_templates_remain_blank_and_cannot_be_installed(tmp_path):
    assert main(["--write-templates", str(tmp_path)]) == 0
    template = tmp_path / setup.TEMPLATE.name
    data = setup.read_json(template)
    assert data["preset_source"] != setup.APPROVED_SOURCE
    assert len(data["thresholds"]) == 29
    assert all(row["approved_value"] is None and row["approved_at"] is None for row in data["thresholds"])
    assert main(["--validate-unlock", str(template), "--install"]) == 1
    assert not setup.unlock_path().exists()
    with pytest.raises(setup.SetupError):
        setup.write_templates(tmp_path)


@pytest.mark.parametrize("key", real_unlock.KNOWN_KEYS)
def test_proposed_alone_never_unlocks_even_one_row(key):
    data = unlock_data()
    row = next(item for item in data["thresholds"] if item["key"] == key)
    row["proposed"] = {"value": row.pop("approved_value")}
    with pytest.raises(setup.SetupError, match="approved_value"):
        setup.save_unlock(data)
    assert not setup.unlock_path().exists()


@pytest.mark.parametrize("change", [
    {"approved_value": False}, {"approved_value": "0.01"}, {"approved_value": 0},
    {"approved_value": -1}, {"approved_value": float("nan")}, {"approved_value": float("inf")},
    {"approved_value": 10**400}, {"approved_at": None}, {"approved_at": True},
    {"approved_at": "2026-02-29"}, {"approved_at": "not-ISO"}, {"approved_by": "ai"}, {"unit": "cm"},
])
def test_row_validation(change):
    data = unlock_data()
    data["thresholds"][0].update(change)
    with pytest.raises(setup.SetupError):
        setup.validate_unlock(data)


@pytest.mark.parametrize("mutation", [
    lambda d: d.update(preset_source="TEMPLATE_NOT_FOR_LOADING"),
    lambda d: d["thresholds"].pop(),
    lambda d: d["thresholds"].append(d["thresholds"][0]),
    lambda d: d["thresholds"].append(dict(key="unknown")),
    lambda d: d["thresholds"].append(None),
    lambda d: d["thresholds"][0].pop("approved_at"),
])
def test_shape_and_provenance(mutation):
    data = unlock_data()
    data["approved_at"] = "2026-12-11"
    mutation(data)
    with pytest.raises(setup.SetupError):
        setup.validate_unlock(data)


@pytest.mark.parametrize("value", [-1, 0, 0.5, 1, 1.001, 2, 3, 181, True, None, float("inf"), float("nan")])
def test_threshold_domains_match_slicer_for_every_key(value):
    data = unlock_data()
    for row in data["thresholds"]:
        row["approved_value"] = value
    actual = {check.key for check in setup.unlock_checks(data) if check.status == "Hợp lệ"}
    expected = {k for k in real_unlock.KNOWN_KEYS if real_unlock._check_value(k, value)[0] is not None}
    assert actual == expected


def test_signed_grey_levels_survive_loading():
    data = unlock_data()
    rows = {row["key"]: row for row in data["thresholds"]}
    rows["sinus.air_threshold"]["approved_value"] = -400
    rows["sinus.bone_threshold"]["approved_value"] = 0
    setup.save_unlock(data)
    approved = real_unlock.load_approved_values()
    assert approved.get("sinus.air_threshold") == -400
    assert approved.get("sinus.bone_threshold") == 0


@pytest.mark.parametrize("raw", ['{"a":1,"a":2}', '{"a":NaN}', '{"a":1e999}', '[]'])
def test_strict_json(tmp_path, raw):
    path = tmp_path / "broken.json"
    path.write_text(raw, encoding="utf-8")
    with pytest.raises(setup.SetupError):
        setup.read_json(path)


@pytest.mark.parametrize("save,fixture", [(setup.save_unlock, unlock_data), (setup.save_catalog, catalog_data)])
def test_atomic_replace_failure_keeps_existing_file_and_cleans_tmp(save, fixture, monkeypatch):
    path = save(fixture())
    original = path.read_bytes()

    def fail_replace(src, dest):
        assert Path(src).parent == dest.parent and Path(src).is_file()
        raise OSError("locked")

    monkeypatch.setattr(setup.os, "replace", fail_replace)
    with pytest.raises(OSError, match="locked"):
        save(fixture())
    assert path.read_bytes() == original and list(path.parent.iterdir()) == [path]


def test_editor_rechecks_imports_and_round_trips_all_values(tmp_path):
    editor = RealUnlockEditor()
    assert not editor.can_save()
    editor.load("catalog", _file(tmp_path / "c.json", catalog_data()))
    source = _file(tmp_path / "u.json", unlock_data())
    editor.load("unlock", source)
    assert editor.can_save()
    editor.load("unlock", _file(source, {}))
    assert not editor.can_save()
    with pytest.raises(setup.SetupError):
        editor.save()
    editor.load("unlock", _file(source, unlock_data()))
    editor.save()
    assert not editor.pending and not editor.can_save()
    loaded = real_unlock.load_approved_values()
    assert not loaded.error and not loaded.rejected
    assert loaded.values == {row["key"]: row["approved_value"] for row in unlock_data()["thresholds"]}
    assert setup.read_json(setup.unlock_path()) == unlock_data()


def test_cli_validation_is_read_only_and_mismatched_pair_never_installed(tmp_path):
    catalog = catalog_data()
    catalog["drill_kit"]["drill_tip_length_mm"] = 2
    c = _file(tmp_path / "c.json", catalog)
    u = _file(tmp_path / "u.json", unlock_data())
    args = ["--validate-catalog", str(c), "--validate-unlock", str(u)]
    assert main(args + ["--install"]) == 1
    assert not setup.catalog_path().exists() and not setup.unlock_path().exists()
    _file(c, catalog_data())
    assert main(args) == 0 and not setup.unlock_path().exists()
    assert main(args + ["--install"]) == 0
    assert len(real_unlock.load_approved_values().values) == 29


def test_single_file_update_rechecks_installed_kit():
    setup.install(catalog=catalog_data(), unlock=unlock_data())
    before = setup.catalog_path().read_bytes()
    revised = catalog_data()
    revised["drill_kit"]["drill_tip_length_mm"] = 2
    with pytest.raises(setup.SetupError, match="T24"):
        setup.save_catalog(revised)
    assert setup.catalog_path().read_bytes() == before


@pytest.mark.parametrize("name", ["catalog.json", "bad_TEMPLATE.json"])
def test_invalid_destinations_block_both_writes(name, monkeypatch):
    monkeypatch.setenv("IVN_REAL_UNLOCK_FILE", str(setup.catalog_path().with_name(name)))
    with pytest.raises(setup.SetupError):
        setup.install(catalog=catalog_data(), unlock=unlock_data())
    assert not setup.catalog_path().exists()


def test_catalog_rejects_synthetic_label_in_list():
    data = dict(catalog_data(), labels=["SYNTHETIC"])
    with pytest.raises(setup.SetupError, match="SYNTHETIC"):
        setup.validate_catalog(data)
