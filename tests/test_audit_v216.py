"""Independent counterexample audit probes for WP V2-16 (real catalog & unlock setup)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest

from ivn import real_setup as setup
from ivn.catalog import load_catalog
from scripts.ivn_setup_clinic import main as cli_main

SLICER_ROOT = Path(__file__).resolve().parents[1] / "slicer" / "ImplantVN"
if str(SLICER_ROOT) not in sys.path:
    sys.path.insert(0, str(SLICER_ROOT))

from ImplantVNLib.logic import real_unlock  # noqa: E402
from ImplantVNLib.logic.real_unlock_editor import RealUnlockEditor  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def isolated_local_targets(tmp_path, monkeypatch):
    monkeypatch.setenv("IVN_REAL_CATALOG_FILE", str(tmp_path / "targets" / "real_catalog.local.json"))
    monkeypatch.setenv("IVN_REAL_UNLOCK_FILE", str(tmp_path / "targets" / "real_case_unlock.local.json"))


def _valid_catalog() -> dict:
    return {
        "manufacturer": "AuditMfg",
        "system": "AuditSys",
        "source_note": "Audit catalog spec v2",
        "catalog_version": "2026.12",
        "units": "mm",
        "items": [
            {
                "manufacturer": "AuditMfg",
                "system": "AuditSys",
                "model": "AM-Taper",
                "ref": "IMP-4010",
                "kind": "standard",
                "platform": "RP",
                "diameter_mm": 4.0,
                "apex_diameter_mm": 3.1,
                "length_mm": 10.0,
            },
            {
                "manufacturer": "AuditMfg",
                "system": "AuditSys",
                "model": "AM-Short",
                "ref": "IMP-4506",
                "kind": "short",
                "platform": "WP",
                "diameter_mm": 4.5,
                "apex_diameter_mm": 3.8,
                "length_mm": 6.0,
            },
        ],
        "components": [
            {
                "component": "drill_sleeve",
                "ref": "SLV-50",
                "inner_diameter_mm": 4.95,
                "outer_diameter_mm": 6.0,
                "height_mm": 4.0,
                "offset_mm": 9.0,
                "lip": {"diameter_mm": 6.8, "height_mm": 0.8},
            },
            {
                "component": "model_pin",
                "ref": "PIN-20",
                "diameter_mm": 2.0,
                "length_mm": 14.0,
                "handle_length_mm": 0.0,
            },
        ],
        "drill_kit": {
            "kit_ref": "KIT-AUDIT",
            "compatible_implant_refs": ["IMP-4010", "IMP-4506"],
            "drill_tip_length_mm": 1.25,
            "available_drill_lengths_mm": [18.0, 22.0, 26.0],
            "handpiece": {
                "ref": "HP-01",
                "kit_ref": "KIT-AUDIT",
                "short_mm": 9.5,
                "long_mm": 13.0,
                "source": "AuditMfg IFU p.4",
            },
        },
    }


def _valid_unlock(tip_mm: float = 1.25) -> dict:
    overrides = {
        "registration.min_icp_fitness": 0.55,
        "registration.min_landmark_pairs": 4,
        "registration.min_landmark_spread_ratio": 0.12,
        "registration.max_scale_deviation": 0.05,
        "registration.min_reference_teeth": 3,
        "sinus.air_threshold": -450.0,
        "sinus.bone_threshold": 0.0,
        "safety.drill_tip_length_mm": tip_mm,
        "decision.bone_containment_ratio_min": 0.9,
    }
    return {
        "preset_source": setup.APPROVED_SOURCE,
        "thresholds": [
            {
                "key": key,
                "approved_value": overrides.get(key, 1.5),
                "approved_at": "2026-12-14T08:15:00Z",
                "approved_by": "BAC-SI-TAI-MAY",
            }
            for key in real_unlock.KNOWN_KEYS
        ],
    }


def _write_json_file(path: Path, payload: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


# ------------------------------------------------------------------ 1. Catalog probes


@pytest.mark.parametrize(
    "mutator",
    [
        lambda c: c.update({"catalog_kind": "SYNTHETIC"}),
        lambda c: c.update({"catalog_kind": "dev_synthetic_test"}),
        lambda c: c.update({"not_real_clinical_products": True}),
        lambda c: c.update({"not_real_clinical_products": "false"}),
        lambda c: c["items"][0].update({"model": "SyNtHeTiC-Pro"}),
        lambda c: c["components"][0].update({"ref": "SYNTHETIC-SLV"}),
        lambda c: c["drill_kit"]["handpiece"].update({"source": "Synthetic manual"}),
        lambda c: c.update({"tags": ["ok", "synthetic"]}),
    ],
)
def test_probe_catalog_blocks_synthetic_everywhere(mutator):
    cat = _valid_catalog()
    mutator(cat)
    with pytest.raises(setup.SetupError):
        setup.validate_catalog(cat)


@pytest.mark.parametrize("bad_bool", [True, False])
@pytest.mark.parametrize(
    "target_fn",
    [
        lambda c, v: c["items"][0].update({"diameter_mm": v}),
        lambda c, v: c["items"][0].update({"length_mm": v}),
        lambda c, v: c["items"][0].update({"apex_diameter_mm": v}),
        lambda c, v: c["components"][0].update({"inner_diameter_mm": v}),
        lambda c, v: c["components"][0].update({"outer_diameter_mm": v}),
        lambda c, v: c["components"][0].update({"height_mm": v}),
        lambda c, v: c["components"][0].update({"offset_mm": v}),
        lambda c, v: c["components"][0]["lip"].update({"diameter_mm": v}),
        lambda c, v: c["components"][1].update({"diameter_mm": v}),
        lambda c, v: c["components"][1].update({"handle_length_mm": v}),
        lambda c, v: c["drill_kit"].update({"drill_tip_length_mm": v}),
        lambda c, v: c["drill_kit"]["available_drill_lengths_mm"].__setitem__(0, v),
        lambda c, v: c["drill_kit"]["handpiece"].update({"short_mm": v}),
        lambda c, v: c["drill_kit"]["handpiece"].update({"long_mm": v}),
    ],
)
def test_probe_catalog_blocks_bool_dimensions(target_fn, bad_bool):
    cat = _valid_catalog()
    target_fn(cat, bad_bool)
    with pytest.raises(setup.SetupError):
        setup.validate_catalog(cat)


@pytest.mark.parametrize("bad_num", [float("nan"), float("inf"), float("-inf"), 10**400])
@pytest.mark.parametrize(
    "target_fn",
    [
        lambda c, v: c["items"][0].update({"diameter_mm": v}),
        lambda c, v: c["items"][0].update({"length_mm": v}),
        lambda c, v: c["components"][0].update({"outer_diameter_mm": v}),
        lambda c, v: c["components"][1].update({"length_mm": v}),
        lambda c, v: c["drill_kit"].update({"drill_tip_length_mm": v}),
        lambda c, v: c["drill_kit"]["handpiece"].update({"long_mm": v}),
    ],
)
def test_probe_catalog_blocks_non_finite_numbers(target_fn, bad_num):
    cat = _valid_catalog()
    target_fn(cat, bad_num)
    with pytest.raises(setup.SetupError):
        setup.validate_catalog(cat)


@pytest.mark.parametrize("bad_dim", [0, 0.0, -0.001, -5])
@pytest.mark.parametrize(
    "target_fn",
    [
        lambda c, v: c["items"][0].update({"diameter_mm": v}),
        lambda c, v: c["items"][0].update({"length_mm": v}),
        lambda c, v: c["items"][0].update({"apex_diameter_mm": v}),
        lambda c, v: c["components"][0].update({"inner_diameter_mm": v}),
        lambda c, v: c["components"][0].update({"outer_diameter_mm": v}),
        lambda c, v: c["components"][0].update({"height_mm": v}),
        lambda c, v: c["components"][1].update({"diameter_mm": v}),
        lambda c, v: c["components"][1].update({"length_mm": v}),
        lambda c, v: c["drill_kit"].update({"drill_tip_length_mm": v}),
        lambda c, v: c["drill_kit"]["available_drill_lengths_mm"].__setitem__(0, v),
        lambda c, v: c["drill_kit"]["handpiece"].update({"short_mm": v}),
    ],
)
def test_probe_catalog_blocks_non_positive_dimensions(target_fn, bad_dim):
    cat = _valid_catalog()
    target_fn(cat, bad_dim)
    with pytest.raises(setup.SetupError):
        setup.validate_catalog(cat)


@pytest.mark.parametrize("outer_mm", [4.95, 4.5, 3.0])
def test_probe_catalog_blocks_sleeve_od_le_id(outer_mm):
    cat = _valid_catalog()
    cat["components"][0]["outer_diameter_mm"] = outer_mm
    cat["components"][0]["lip"]["diameter_mm"] = outer_mm + 2.0
    with pytest.raises(setup.SetupError):
        setup.validate_catalog(cat)


def test_probe_catalog_blocks_sleeve_lip_le_od():
    cat = _valid_catalog()
    cat["components"][0]["lip"]["diameter_mm"] = cat["components"][0]["outer_diameter_mm"]
    with pytest.raises(setup.SetupError):
        setup.validate_catalog(cat)


@pytest.mark.parametrize("field", ["manufacturer", "system", "source_note", "catalog_version"])
@pytest.mark.parametrize("bad_val", [None, "", "   ", " AuditMfg", "AuditMfg "])
def test_probe_catalog_blocks_missing_or_dirty_provenance(field, bad_val):
    cat = _valid_catalog()
    if bad_val is None:
        cat.pop(field)
    else:
        cat[field] = bad_val
    with pytest.raises(setup.SetupError):
        setup.validate_catalog(cat)


def test_probe_catalog_blocks_item_manufacturer_and_system_mismatch():
    cat = _valid_catalog()
    cat["items"][1]["manufacturer"] = "OtherMfg"
    with pytest.raises(setup.SetupError):
        setup.validate_catalog(cat)

    cat2 = _valid_catalog()
    cat2["items"][1]["system"] = "OtherSys"
    with pytest.raises(setup.SetupError):
        setup.validate_catalog(cat2)


@pytest.mark.parametrize(
    "mutator",
    [
        lambda c: c["drill_kit"].update({"compatible_implant_refs": ["IMP-4010"]}),
        lambda c: c["drill_kit"].update({"compatible_implant_refs": ["IMP-4010", "IMP-4506", "IMP-4010"]}),
        lambda c: c["drill_kit"].update({"compatible_implant_refs": ["IMP-4010", "SLV-50"]}),
        lambda c: c["drill_kit"].update({"compatible_implant_refs": ["IMP-4010", "PIN-20"]}),
        lambda c: c["drill_kit"].update({"kit_ref": "KIT-OTHER"}),
        lambda c: c["drill_kit"]["handpiece"].update({"kit_ref": "KIT-OTHER"}),
        lambda c: c["drill_kit"].update({"available_drill_lengths_mm": []}),
        lambda c: c["components"].append(
            {"component": "sleeve", "ref": "SLV-50", "inner_diameter_mm": 4.95,
             "outer_diameter_mm": 6.0, "height_mm": 4.0, "offset_mm": 9.0}
        ),
        lambda c: c["components"].append(
            {"component": "pin", "ref": "PIN-20", "diameter_mm": 2.0, "length_mm": 14.0, "handle_length_mm": 0.0}
        ),
        lambda c: c["components"][1].update({"ref": " PIN-20 "}),
        lambda c: c["components"][1].update({"handle_length_mm": -0.5}),
    ],
)
def test_probe_catalog_blocks_kit_and_sleeve_pin_ref_errors(mutator):
    cat = _valid_catalog()
    mutator(cat)
    with pytest.raises(setup.SetupError):
        setup.validate_catalog(cat)


def test_probe_t24_mismatch_blocks_pair_and_install():
    cat = _valid_catalog()  # drill_tip_length_mm == 1.25
    unlock = _valid_unlock(tip_mm=1.5)
    with pytest.raises(setup.SetupError, match="T24"):
        setup.check_pair(cat, unlock)
    with pytest.raises(setup.SetupError, match="T24"):
        setup.install(catalog=cat, unlock=unlock)
    assert not setup.catalog_path().exists()
    assert not setup.unlock_path().exists()


# ------------------------------------------------------------------ 2. Unlock 29-threshold & atomic probes


@pytest.mark.parametrize(
    "probe_val",
    [-1000, -400.5, -1, 0, 0.0, 0.0001, 0.5, 1, 1.0, 1.0001, 2, 2.5, 3, 3.0, 4, 180, True, False, None,
     float("nan"), float("inf"), float("-inf"), "1.0"],
)
def test_probe_29_thresholds_strict_1_to_1_alignment_with_real_unlock(probe_val):
    unlock = _valid_unlock()
    for row in unlock["thresholds"]:
        row["approved_value"] = probe_val

    setup_valid_keys = {c.key for c in setup.unlock_checks(unlock) if c.status == "Hợp lệ"}
    logic_valid_keys = {
        key for key in real_unlock.KNOWN_KEYS if real_unlock._check_value(key, probe_val)[0] is not None
    }
    assert setup_valid_keys == logic_valid_keys


@pytest.mark.parametrize("key,expected_kind", [(k, real_unlock._KIND[k]) for k in real_unlock.KNOWN_KEYS])
def test_probe_each_key_kind_boundaries(key, expected_kind):
    def run_single(val):
        u = _valid_unlock()
        for row in u["thresholds"]:
            if row["key"] == key:
                row["approved_value"] = val
        return {c.key: c.status for c in setup.unlock_checks(u)}[key]

    if expected_kind == "any":
        assert run_single(-500) == "Hợp lệ"
        assert run_single(0) == "Hợp lệ"
        assert run_single(600) == "Hợp lệ"
    elif expected_kind == "ratio":
        assert run_single(0) == "Lỗi"
        assert run_single(-0.1) == "Lỗi"
        assert run_single(0.5) == "Hợp lệ"
        assert run_single(1.0) == "Hợp lệ"
        assert run_single(1.01) == "Lỗi"
    elif expected_kind == "int3":
        assert run_single(2) == "Lỗi"
        assert run_single(3.5) == "Lỗi"
        assert run_single(3) == "Hợp lệ"
    elif expected_kind == "int1":
        assert run_single(0) == "Lỗi"
        assert run_single(1.5) == "Lỗi"
        assert run_single(1) == "Hợp lệ"
    elif expected_kind == "pos":
        assert run_single(0) == "Lỗi"
        assert run_single(-1) == "Lỗi"
        assert run_single(0.05) == "Hợp lệ"
    else:
        pytest.fail(f"Unexpected kind {expected_kind!r}")


def test_probe_blocks_proposed_masquerading_as_approved_value():
    for idx, key in enumerate(real_unlock.KNOWN_KEYS):
        u = _valid_unlock()
        row = u["thresholds"][idx]
        assert row["key"] == key
        val = row.pop("approved_value")
        row["approved_value"] = None
        row["proposed"] = {"value": val, "status": "APPROVED"}
        checks = {c.key: c for c in setup.unlock_checks(u)}
        assert checks[key].status == "Thiếu"
        with pytest.raises(setup.SetupError):
            setup.validate_unlock(u)

        # Also verify real_unlock.py never reads proposed
        tmp_unlock = setup.unlock_path().with_name(f"probe_{idx}.local.json")
        _write_json_file(tmp_unlock, u)
        loaded = real_unlock.load_approved_values(tmp_unlock)
        assert not loaded.has(key)


@pytest.mark.parametrize(
    "bad_at",
    [
        None, "", "   ", "14-12-2026", "2026/12/14", "20261214", "2026-02-29",
        "2026-13-01", "2026-12-14 ", " 2026-12-14", "not-iso", 20261214, True,
    ],
)
def test_probe_blocks_non_iso_approved_at(bad_at):
    u = _valid_unlock()
    u["thresholds"][0]["approved_at"] = bad_at
    with pytest.raises(setup.SetupError):
        setup.validate_unlock(u)


@pytest.mark.parametrize(
    "bad_actor",
    [
        "ai", "AI", "agent", "codex", "codex8", "claude", "gemini", "gpt-4",
        "bot", "llm", "copilot", "assistant", "BAC-SI-LA", " BAC-SI-TAI-MAY ", 123, False,
    ],
)
def test_probe_blocks_ai_and_unknown_actors(bad_actor):
    u = _valid_unlock()
    u["thresholds"][0]["approved_by"] = bad_actor
    with pytest.raises(setup.SetupError):
        setup.validate_unlock(u)


def test_probe_atomic_save_failure_preserves_old_file_and_cleans_tmp(monkeypatch):
    old_cat = _valid_catalog()
    old_unlock = _valid_unlock(tip_mm=1.25)
    cat_p, unlock_p = setup.install(catalog=old_cat, unlock=old_unlock)
    old_cat_bytes = cat_p.read_bytes()
    old_unlock_bytes = unlock_p.read_bytes()

    new_unlock = deepcopy(old_unlock)
    new_unlock["thresholds"][0]["approved_value"] = 0.25

    def broken_replace(src, dst):
        assert Path(src).is_file()
        raise OSError("simulated disk replace failure")

    monkeypatch.setattr(setup.os, "replace", broken_replace)
    with pytest.raises(OSError, match="simulated disk replace failure"):
        setup.save_unlock(new_unlock)

    assert unlock_p.read_bytes() == old_unlock_bytes
    assert cat_p.read_bytes() == old_cat_bytes
    assert sorted(p.name for p in unlock_p.parent.iterdir()) == ["real_case_unlock.local.json", "real_catalog.local.json"]


def test_probe_saved_files_reload_cleanly_in_real_unlock():
    cat = _valid_catalog()
    unlock = _valid_unlock(tip_mm=1.25)
    setup.install(catalog=cat, unlock=unlock)

    loaded = real_unlock.load_approved_values()
    assert loaded.error == ""
    assert loaded.rejected == {}
    assert len(loaded.values) == 29
    assert loaded.get("sinus.air_threshold") == -450.0
    assert loaded.get("sinus.bone_threshold") == 0.0
    assert loaded.get("safety.drill_tip_length_mm") == 1.25

    items, reason = real_unlock.real_catalog_status()
    assert reason == ""
    assert [i.ref for i in items] == ["IMP-4010", "IMP-4506"]
    assert len(load_catalog(setup.catalog_path())) == 2


def test_probe_editor_prevents_stale_selection_save(tmp_path):
    cat_file = _write_json_file(tmp_path / "c.json", _valid_catalog())
    unlock_file = _write_json_file(tmp_path / "u.json", _valid_unlock(tip_mm=1.25))
    bad_unlock = _write_json_file(tmp_path / "bad_u.json", {"preset_source": "TEMPLATE_NOT_FOR_LOADING", "thresholds": []})

    editor = RealUnlockEditor()
    assert not editor.can_save()
    editor.load("catalog", cat_file)
    editor.load("unlock", unlock_file)
    assert editor.can_save()

    # Loading an invalid unlock file discards previous valid selection.
    editor.load("unlock", bad_unlock)
    assert not editor.can_save()
    with pytest.raises(setup.SetupError):
        editor.save()
    assert not setup.unlock_path().exists()


# ------------------------------------------------------------------ 3. CLI probes


def test_probe_cli_write_templates_validate_and_install_via_subprocess(tmp_path):
    tpl_dir = tmp_path / "templates"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    env["IVN_REAL_CATALOG_FILE"] = str(tmp_path / "installed" / "real_catalog.local.json")
    env["IVN_REAL_UNLOCK_FILE"] = str(tmp_path / "installed" / "real_case_unlock.local.json")

    def run_cli(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, "scripts/ivn_setup_clinic.py", *args],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )

    # --write-templates succeeds once, fails on overwrite
    r1 = run_cli("--write-templates", str(tpl_dir))
    assert r1.returncode == 0, r1.stderr
    cat_tpl = tpl_dir / "real_catalog_TEMPLATE.json"
    unlock_tpl = tpl_dir / "real_case_unlock_TEMPLATE.json"
    assert cat_tpl.is_file() and unlock_tpl.is_file()
    assert run_cli("--write-templates", str(tpl_dir)).returncode != 0

    # Blank templates fail validation
    assert run_cli("--validate-catalog", str(cat_tpl)).returncode != 0
    assert run_cli("--validate-unlock", str(unlock_tpl)).returncode != 0

    # Mismatched T24 fails even without --install
    cat_ok = _write_json_file(tmp_path / "cat_ok.json", _valid_catalog())
    unlock_bad_t24 = _write_json_file(tmp_path / "unlock_bad_t24.json", _valid_unlock(tip_mm=2.0))
    assert run_cli("--validate-catalog", str(cat_ok), "--validate-unlock", str(unlock_bad_t24)).returncode != 0

    # Valid pair passes read-only check without installing, then installs with --install
    unlock_ok = _write_json_file(tmp_path / "unlock_ok.json", _valid_unlock(tip_mm=1.25))
    assert run_cli("--validate-catalog", str(cat_ok), "--validate-unlock", str(unlock_ok)).returncode == 0
    assert not Path(env["IVN_REAL_CATALOG_FILE"]).exists()
    assert not Path(env["IVN_REAL_UNLOCK_FILE"]).exists()

    r_inst = run_cli("--validate-catalog", str(cat_ok), "--validate-unlock", str(unlock_ok), "--install")
    assert r_inst.returncode == 0, r_inst.stderr
    assert Path(env["IVN_REAL_CATALOG_FILE"]).is_file()
    assert Path(env["IVN_REAL_UNLOCK_FILE"]).is_file()

    # In-process main smoke on missing args / bad json
    bad_json = tmp_path / "broken.json"
    bad_json.write_text("{broken", encoding="utf-8")
    assert cli_main(["--validate-catalog", str(bad_json)]) != 0
    assert cli_main(["--validate-unlock", str(bad_json)]) != 0
