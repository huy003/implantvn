"""S3-CAT-3 (DoD #8): Multi-vendor catalog registry & per-kit T24 double-entry enforcement.

Verifies Opus Step 2 rulings R-CAT3-1, R-CAT3-2, R-CAT3-3, RealSetupDialog multi-catalog
inspection view, symlink/junction & SHA-256 guards, Python 3.9 AST compatibility, and zero
bare ``except:`` handlers across all 4 owned files.
"""
from __future__ import annotations

import ast
import hashlib
import json
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any, Dict, List

import numpy as np
import pytest

from ivn import real_setup as setup
from ivn.canal import CanalPath

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SLICER_MOD = _REPO_ROOT / "slicer" / "ImplantVN"
if str(_SLICER_MOD) not in sys.path:
    sys.path.insert(0, str(_SLICER_MOD))

from ImplantVNLib.logic import multi_implant_step as multi  # noqa: E402
from ImplantVNLib.logic import real_unlock  # noqa: E402
from ImplantVNLib.logic.implant_edit import EditPose  # noqa: E402
from ImplantVNLib.logic.real_unlock_editor import RealUnlockEditor  # noqa: E402
from ImplantVNLib.ui import real_setup_dialog  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers & clean vendor fixtures (zero PHI, zero SYNTHETIC markers)
# ---------------------------------------------------------------------------

def _make_vendor_catalog(
    *,
    manufacturer: str,
    system: str,
    kit_ref: str,
    tip_mm: float,
    implant_ref: str = "IMP-4010",
    sleeve_ref: str = "SLV-50",
    catalog_version: str = "2026.1",
    revision: str = "Rev A",
    pdf_seed: bytes = b"vendor-manual-a",
) -> Dict[str, Any]:
    return {
        "manufacturer": manufacturer,
        "system": system,
        "source_note": f"Official {manufacturer} {system} surgical manual",
        "units": "mm",
        "catalog_version": catalog_version,
        "provenance": {
            "document_code": f"{kit_ref}-MAN",
            "revision": revision,
            "pdf_sha256": hashlib.sha256(pdf_seed).hexdigest(),
            "publication_date": "2026-01-10",
            "verified_at": "2026-12-19T08:00:00Z",
            "verified_by": "BAC-SI-TAI-MAY",
            "human_verified": True,
        },
        "items": [
            {
                "manufacturer": manufacturer,
                "system": system,
                "model": f"{system} Standard",
                "ref": implant_ref,
                "kind": "standard",
                "platform": "RP",
                "diameter_mm": 4.0,
                "apex_diameter_mm": 3.5,
                "length_mm": 10.0,
            }
        ],
        "components": [
            {
                "component": "drill_sleeve",
                "ref": sleeve_ref,
                "inner_diameter_mm": 4.2,
                "outer_diameter_mm": 5.2,
                "height_mm": 4.0,
                "offset_mm": 4.0,
            },
            {
                "component": "model_pin",
                "ref": f"{kit_ref}-PIN",
                "diameter_mm": 2.0,
                "length_mm": 8.0,
                "handle_length_mm": 0.0,
            },
        ],
        "drill_kit": {
            "kit_ref": kit_ref,
            "compatible_implant_refs": [implant_ref],
            "drill_tip_length_mm": tip_mm,
            "available_drill_lengths_mm": [20.0, 25.0],
            "handpiece": {
                "kit_ref": kit_ref,
                "ref": f"{kit_ref}-HP",
                "short_mm": 18.0,
                "long_mm": 31.0,
                "source": f"{manufacturer} manual",
            },
        },
    }


def _make_base_unlock_rows(
    *,
    approved_by: str = "BAC-SI-TAI-MAY",
    approved_at: str = "2026-12-19T09:00:00Z",
) -> List[Dict[str, Any]]:
    tpl = setup.read_json(setup.TEMPLATE)
    special = {
        "registration.min_landmark_pairs": 3,
        "registration.min_icp_fitness": 0.6,
        "registration.min_landmark_spread_ratio": 0.2,
        "registration.max_scale_deviation": 0.05,
        "registration.min_reference_teeth": 2,
        "sinus.air_threshold": -400.0,
        "sinus.bone_threshold": 300.0,
        "decision.bone_containment_ratio_min": 0.9,
    }
    rows: List[Dict[str, Any]] = []
    for spec in tpl["thresholds"]:
        key = spec["key"]
        if key == setup.T24_KEY:
            continue
        rows.append(
            {
                "key": key,
                "unit": spec["unit"],
                "approved_value": special.get(key, 1.5),
                "approved_at": approved_at,
                "approved_by": approved_by,
            }
        )
    return rows


def _make_scoped_unlock(
    kit_tips: Dict[str, Any],
    *,
    approved_by: str = "BAC-SI-TAI-MAY",
    approved_at: str = "2026-12-19T09:00:00Z",
) -> Dict[str, Any]:
    rows = _make_base_unlock_rows(approved_by=approved_by, approved_at=approved_at)
    for kit_ref, tip_val in kit_tips.items():
        rows.append(
            {
                "key": setup.T24_KEY,
                "unit": "mm",
                "scope": {"kit_ref": kit_ref},
                "approved_value": tip_val,
                "approved_at": approved_at,
                "approved_by": approved_by,
            }
        )
    return {"preset_source": setup.APPROVED_SOURCE, "thresholds": rows}


def _make_legacy_unscoped_unlock(
    tip_val: Any = 0.5,
    *,
    approved_by: str = "BAC-SI-TAI-MAY",
    approved_at: str = "2026-12-19T09:00:00Z",
) -> Dict[str, Any]:
    rows = _make_base_unlock_rows(approved_by=approved_by, approved_at=approved_at)
    rows.append(
        {
            "key": setup.T24_KEY,
            "unit": "mm",
            "approved_value": tip_val,
            "approved_at": approved_at,
            "approved_by": approved_by,
        }
    )
    return {"preset_source": setup.APPROVED_SOURCE, "thresholds": rows}


def _symlink_or_skip(link: Path, target: Path, *, target_is_directory: bool = False) -> None:
    try:
        link.symlink_to(target, target_is_directory=target_is_directory)
    except OSError as exc:
        pytest.skip(f"Symlinks unavailable on this OS/filesystem: {exc}")


# ---------------------------------------------------------------------------
# 1. Multi-vendor catalog registry & SHA-256 / symlink security
# ---------------------------------------------------------------------------

def test_multi_catalog_registry_loads_three_vendors_and_verifies_sha256(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reg_dir = tmp_path / "catalogs_local"
    monkeypatch.setenv("IVN_REAL_CATALOG_DIR", str(reg_dir))
    monkeypatch.delenv("IVN_REAL_CATALOG_FILE", raising=False)

    cat_a = _make_vendor_catalog(
        manufacturer="AlphaMed", system="SystemA", kit_ref="KIT-ALPHA",
        tip_mm=0.5, revision="Rev 1.0", pdf_seed=b"alpha-pdf",
    )
    cat_b = _make_vendor_catalog(
        manufacturer="BetaDental", system="SystemB", kit_ref="KIT-BETA",
        tip_mm=0.8, revision="Rev 2.3", pdf_seed=b"beta-pdf",
    )
    cat_c = _make_vendor_catalog(
        manufacturer="GammaImplants", system="SystemC", kit_ref="KIT-GAMMA",
        tip_mm=1.1, revision="Rev 3.0", pdf_seed=b"gamma-pdf",
    )

    e_a = setup.register_catalog(cat_a, set_active=True)
    e_b = setup.register_catalog(cat_b)
    e_c = setup.register_catalog(cat_c)

    reg = setup.load_catalog_registry()
    assert reg.source_kind == "registry"
    assert reg.count == 3
    assert reg.active_kit_ref == "KIT-ALPHA"
    assert set(reg.by_kit_ref.keys()) == {"KIT-ALPHA", "KIT-BETA", "KIT-GAMMA"}
    assert reg.get("KIT-ALPHA").sha256 == e_a.sha256
    assert reg.get("KIT-BETA").sha256 == e_b.sha256
    assert reg.get("KIT-GAMMA").sha256 == e_c.sha256
    assert reg.get("KIT-BETA").provenance_revision == "Rev 2.3"
    assert reg.get("KIT-BETA").provenance_pdf_sha256 == hashlib.sha256(b"beta-pdf").hexdigest()

    # Tamper 1 byte in KIT-BETA file on disk -> SHA-256 verification MUST fail closed!
    tampered = deepcopy(cat_b)
    tampered["source_note"] = "Tampered note after registration"
    e_b.path.write_text(json.dumps(tampered, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(setup.SetupError, match="SHA-256"):
        setup.load_catalog_registry()


def test_single_file_backward_compatibility(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    single = tmp_path / "real_catalog.local.json"
    unl_file = tmp_path / "real_case_unlock.local.json"
    monkeypatch.delenv("IVN_REAL_CATALOG_DIR", raising=False)
    monkeypatch.setenv("IVN_REAL_CATALOG_FILE", str(single))
    monkeypatch.setenv("IVN_REAL_UNLOCK_FILE", str(unl_file))

    cat_a = _make_vendor_catalog(
        manufacturer="AlphaMed", system="SystemA", kit_ref="KIT-SINGLE", tip_mm=0.5
    )
    setup.save_catalog(cat_a)

    reg = setup.load_catalog_registry()
    assert reg.source_kind == "single_file"
    assert reg.count == 1
    assert reg.active_kit_ref == "KIT-SINGLE"
    assert reg.get("KIT-SINGLE").catalog["drill_kit"]["drill_tip_length_mm"] == 0.5
    assert multi.local_catalog()["drill_kit"]["kit_ref"] == "KIT-SINGLE"


def test_registry_rejects_symlinks_dangling_links_and_path_traversal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cat_a = _make_vendor_catalog(
        manufacturer="AlphaMed", system="SystemA", kit_ref="KIT-ALPHA", tip_mm=0.5
    )

    # 1. Symlinked registry file
    real_dir = tmp_path / "real_reg"
    real_dir.mkdir()
    setup.register_catalog(cat_a, registry_file=real_dir / setup.CATALOG_REGISTRY_FILENAME)
    sym_dir_case = tmp_path / "sym_reg_file_dir"
    sym_dir_case.mkdir()
    sym_reg = sym_dir_case / setup.CATALOG_REGISTRY_FILENAME
    _symlink_or_skip(sym_reg, real_dir / setup.CATALOG_REGISTRY_FILENAME)
    monkeypatch.setenv("IVN_REAL_CATALOG_DIR", str(sym_dir_case))
    with pytest.raises(setup.SetupError, match="symlink"):
        setup.load_catalog_registry()

    # 2. Dangling symlink for registry file
    dangling_dir = tmp_path / "dangling_dir"
    dangling_dir.mkdir()
    _symlink_or_skip(
        dangling_dir / setup.CATALOG_REGISTRY_FILENAME,
        tmp_path / "does_not_exist.local.json",
    )
    monkeypatch.setenv("IVN_REAL_CATALOG_DIR", str(dangling_dir))
    with pytest.raises(setup.SetupError, match="symlink"):
        setup.load_catalog_registry()

    # 3. Symlinked IVN_REAL_CATALOG_DIR parent directory
    sym_parent = tmp_path / "sym_parent_dir"
    _symlink_or_skip(sym_parent, real_dir, target_is_directory=True)
    monkeypatch.setenv("IVN_REAL_CATALOG_DIR", str(sym_parent))
    with pytest.raises(setup.SetupError, match="symlink"):
        setup.load_catalog_registry()

    # 4. Symlinked individual catalog JSON inside a clean registry directory
    cat_sym_dir = tmp_path / "cat_sym_dir"
    cat_sym_dir.mkdir()
    real_cat_file = tmp_path / "outside_cat.local.json"
    real_cat_bytes = (json.dumps(setup.validate_catalog(cat_a), indent=2) + "\n").encode("utf-8")
    real_cat_file.write_bytes(real_cat_bytes)
    linked_cat = cat_sym_dir / "linked.local.json"
    _symlink_or_skip(linked_cat, real_cat_file)
    reg_payload = {
        "schema_version": 1,
        "catalogs": [
            {
                "kit_ref": "KIT-ALPHA",
                "path": "linked.local.json",
                "sha256": hashlib.sha256(real_cat_bytes).hexdigest(),
            }
        ],
    }
    (cat_sym_dir / setup.CATALOG_REGISTRY_FILENAME).write_text(
        json.dumps(reg_payload), encoding="utf-8"
    )
    monkeypatch.setenv("IVN_REAL_CATALOG_DIR", str(cat_sym_dir))
    with pytest.raises(setup.SetupError, match="symlink"):
        setup.load_catalog_registry()

    # 5. Relative '..' path traversal rejected
    trav_dir = tmp_path / "trav_dir"
    trav_dir.mkdir()
    trav_payload = {
        "schema_version": 1,
        "catalogs": [
            {
                "kit_ref": "KIT-ALPHA",
                "path": "../outside_cat.local.json",
                "sha256": hashlib.sha256(real_cat_bytes).hexdigest(),
            }
        ],
    }
    (trav_dir / setup.CATALOG_REGISTRY_FILENAME).write_text(
        json.dumps(trav_payload), encoding="utf-8"
    )
    monkeypatch.setenv("IVN_REAL_CATALOG_DIR", str(trav_dir))
    with pytest.raises(setup.SetupError, match=r"\.\."):
        setup.load_catalog_registry()

    # 6. Uncollapsed symdir/../real_cat traversal MUST be caught before abspath collapses it
    sneaky_dir = tmp_path / "sneaky_dir"
    sneaky_dir.mkdir()
    local_ok = sneaky_dir / "ok.local.json"
    local_ok.write_bytes(real_cat_bytes)
    _symlink_or_skip(sneaky_dir / "symdir", real_dir, target_is_directory=True)
    with pytest.raises(setup.SetupError, match="symlink"):
        setup._reject_symlink_or_junction(sneaky_dir / "symdir" / ".." / "ok.local.json")

    # 7. Absolute traversal, backslash traversal, drive-relative, UNC, file://, and out-of-dir absolute path
    bad_paths = [
        str(trav_dir / ".." / "outside_cat.local.json"),
        "..\\outside_cat.local.json",
        "sub\\..\\outside_cat.local.json",
        "C:outside_cat.local.json",
        "\\\\server\\share\\outside_cat.local.json",
        "file:///tmp/outside_cat.local.json",
        str(real_cat_file),  # clean absolute path, still escapes trav_dir!
    ]
    for bad_path in bad_paths:
        trav_payload["catalogs"][0]["path"] = bad_path
        (trav_dir / setup.CATALOG_REGISTRY_FILENAME).write_text(
            json.dumps(trav_payload), encoding="utf-8"
        )
        with pytest.raises(setup.SetupError):
            setup.load_catalog_registry()

    # 8. Unknown top-level and entry keys in catalog_registry.local.json rejected
    for bad_doc in (
        {
            "schema_version": 1,
            "fallback_kit_ref": "KIT-ALPHA",
            "catalogs": [],
        },
        {
            "schema_version": 1,
            "catalogs": [
                {
                    "kit_ref": "KIT-ALPHA",
                    "path": "ok.local.json",
                    "sha256": hashlib.sha256(real_cat_bytes).hexdigest(),
                    "default_t24": 0.5,
                }
            ],
        },
    ):
        (sneaky_dir / setup.CATALOG_REGISTRY_FILENAME).write_text(
            json.dumps(bad_doc), encoding="utf-8"
        )
        monkeypatch.setenv("IVN_REAL_CATALOG_DIR", str(sneaky_dir))
        with pytest.raises(setup.SetupError):
            setup.load_catalog_registry()


def test_register_catalog_slug_collision_cross_kit_overwrite_and_atomic_rollback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reg_dir = tmp_path / "reg_collision"
    monkeypatch.setenv("IVN_REAL_CATALOG_DIR", str(reg_dir))
    monkeypatch.delenv("IVN_REAL_CATALOG_FILE", raising=False)

    cat_slash = _make_vendor_catalog(
        manufacturer="AlphaMed", system="SystemA", kit_ref="KIT/1", tip_mm=0.5,
    )
    cat_under = _make_vendor_catalog(
        manufacturer="BetaDental", system="SystemB", kit_ref="KIT_1", tip_mm=0.8,
    )
    cat_lower = _make_vendor_catalog(
        manufacturer="GammaImplants", system="SystemC", kit_ref="kit_1", tip_mm=1.1,
    )
    e1 = setup.register_catalog(cat_slash, set_active=True)
    e2 = setup.register_catalog(cat_under)
    e3 = setup.register_catalog(cat_lower)
    assert len({e1.path.name, e2.path.name, e3.path.name}) == 3
    reg = setup.load_catalog_registry()
    assert reg.count == 3
    assert reg.get("KIT/1").catalog["drill_kit"]["drill_tip_length_mm"] == 0.5
    assert reg.get("KIT_1").catalog["drill_kit"]["drill_tip_length_mm"] == 0.8
    assert reg.get("kit_1").catalog["drill_kit"]["drill_tip_length_mm"] == 1.1

    # Explicit catalog_file targeting another registered kit's path MUST fail closed
    cat_other = _make_vendor_catalog(
        manufacturer="DeltaDent", system="SystemD", kit_ref="KIT-DELTA", tip_mm=1.4,
    )
    with pytest.raises(setup.SetupError, match="trùng đường dẫn"):
        setup.register_catalog(cat_other, catalog_file=e2.path)

    # Atomic rollback: failing registry replace preserves prior catalog & registry files with zero leftovers
    reg_path = setup.catalog_registry_path()
    before_reg = reg_path.read_bytes()
    before_e1 = e1.path.read_bytes()
    before_names = sorted(p.name for p in reg_dir.iterdir())
    real_replace = setup.os.replace

    def fail_on_registry(src: Any, dst: Any) -> None:
        if Path(dst) == reg_path:
            raise OSError("simulated registry replace failure")
        real_replace(src, dst)

    monkeypatch.setattr(setup.os, "replace", fail_on_registry)
    with pytest.raises(OSError, match="simulated registry replace failure"):
        setup.register_catalog(cat_other)
    monkeypatch.setattr(setup.os, "replace", real_replace)
    assert reg_path.read_bytes() == before_reg
    assert e1.path.read_bytes() == before_e1
    assert sorted(p.name for p in reg_dir.iterdir()) == before_names

    # Explicit catalog_file outside registry directory MUST fail closed
    outside_target = tmp_path / "outside_dir" / "delta.local.json"
    with pytest.raises(setup.SetupError, match="nằm trong thư mục"):
        setup.register_catalog(cat_other, catalog_file=outside_target)
    assert not outside_target.exists()

    # save_catalog_registry rejects SHA-256 mismatch, uppercase hex, unknown keys, and traversal
    with pytest.raises(setup.SetupError, match="SHA-256"):
        setup.save_catalog_registry(
            [{"kit_ref": "KIT/1", "path": e1.path.name, "sha256": "0" * 64}]
        )
    with pytest.raises(setup.SetupError, match="hex"):
        setup.save_catalog_registry(
            [{"kit_ref": "KIT/1", "path": e1.path.name, "sha256": e1.sha256.upper()}]
        )
    with pytest.raises(setup.SetupError):
        setup.save_catalog_registry(
            [{"kit_ref": "KIT/1", "path": e1.path.name, "sha256": e1.sha256, "extra": 1}]
        )
    # Normalizes "./<name>" cleanly on save
    setup.save_catalog_registry(
        [{"kit_ref": "KIT/1", "path": f"./{e1.path.name}", "sha256": e1.sha256}],
        active_kit_ref="KIT/1",
    )
    saved_doc = json.loads(reg_path.read_text(encoding="utf-8"))
    assert saved_doc["catalogs"][0]["path"] == e1.path.name


def test_validate_catalog_rejects_forbidden_sentinel_kit_refs() -> None:
    for sentinel in ("per_catalog", "PER_CATALOG", "all", "*", "default", "global", "auto", "any"):
        bad_cat = _make_vendor_catalog(
            manufacturer="AlphaMed", system="SystemA", kit_ref=sentinel, tip_mm=0.5,
        )
        with pytest.raises(setup.SetupError):
            setup.validate_catalog(bad_cat)


def test_auto_detect_multi_catalog_registry_in_install_unlock_and_t24_sibling_poisoning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Simulate default config/catalogs/local/ registry with NO IVN_REAL_CATALOG_DIR set
    fake_cfg = tmp_path / "cfg"
    default_reg_dir = fake_cfg / "catalogs" / "local"
    default_reg_dir.mkdir(parents=True)
    monkeypatch.setattr(setup, "CONFIG", fake_cfg)
    monkeypatch.delenv("IVN_REAL_CATALOG_DIR", raising=False)
    monkeypatch.delenv("IVN_REAL_CATALOG_FILE", raising=False)
    unl_file = tmp_path / "real_case_unlock.local.json"
    monkeypatch.setenv("IVN_REAL_UNLOCK_FILE", str(unl_file))

    cat_a = _make_vendor_catalog(
        manufacturer="AlphaMed", system="SystemA", kit_ref="KIT-ALPHA", tip_mm=0.5,
    )
    cat_b = _make_vendor_catalog(
        manufacturer="BetaDental", system="SystemB", kit_ref="KIT-BETA", tip_mm=0.8,
    )
    reg_file = default_reg_dir / setup.CATALOG_REGISTRY_FILENAME
    setup.register_catalog(cat_a, registry_file=reg_file, set_active=True)
    setup.register_catalog(cat_b, registry_file=reg_file)

    unscoped = _make_legacy_unscoped_unlock(0.5)
    # Omitting registered_catalog_count MUST auto-detect the 2-catalog default registry!
    with pytest.raises(setup.SetupError, match="scope.kit_ref"):
        setup.validate_unlock(unscoped)
    with pytest.raises(setup.SetupError, match="scope.kit_ref"):
        setup.check_pair(setup.validate_catalog(cat_a), unscoped)
    with pytest.raises(setup.SetupError, match="scope.kit_ref"):
        setup.resolve_t24_for_kit(unscoped, "KIT-ALPHA")
    with pytest.raises(setup.SetupError, match="scope.kit_ref"):
        setup.save_unlock(unscoped)
    # Passing catalog alongside unscoped unlock without explicit catalog_file MUST also fail closed
    with pytest.raises(setup.SetupError, match="scope.kit_ref"):
        setup.install(catalog=cat_a, unlock=unscoped)
    # Missing KIT-BETA T24 row MUST fail closed even if catalog=cat_a is passed
    only_alpha = _make_scoped_unlock({"KIT-ALPHA": 0.5})
    with pytest.raises(setup.SetupError, match="T24"):
        setup.install(catalog=cat_a, unlock=only_alpha)
    assert not unl_file.exists()

    # Poisoned sibling T24 row ("per_catalog" or SYNTHETIC reviewer) blocks resolve_t24_for_kit
    poisoned_sentinel = _make_scoped_unlock({"KIT-ALPHA": 0.5, "KIT-BETA": "per_catalog"})
    with pytest.raises(setup.SetupError):
        setup.resolve_t24_for_kit(poisoned_sentinel, "KIT-ALPHA")
    poisoned_syn = _make_scoped_unlock({"KIT-ALPHA": 0.5, "KIT-BETA": 0.8})
    for row in poisoned_syn["thresholds"]:
        if row["key"] == setup.T24_KEY and row["scope"]["kit_ref"] == "KIT-BETA":
            row["approved_by"] = "SYNTHETIC-REVIEWER-1"
    with pytest.raises(setup.SetupError, match="SYNTHETIC"):
        setup.resolve_t24_for_kit(poisoned_syn, "KIT-ALPHA")

    # Full valid scoped unlock succeeds cleanly
    unlock_ab = _make_scoped_unlock({"KIT-ALPHA": 0.5, "KIT-BETA": 0.8})
    setup.save_unlock(unlock_ab)
    assert unl_file.is_file()


# ---------------------------------------------------------------------------
# 2. R-CAT3-1 & R-CAT3-2: Per-kit T24 double-entry enforcement
# ---------------------------------------------------------------------------

def test_r_cat3_1_and_2_per_kit_t24_double_entry_and_unscoped_rejection() -> None:
    cat_a = setup.validate_catalog(
        _make_vendor_catalog(manufacturer="AlphaMed", system="SystemA", kit_ref="KIT-ALPHA", tip_mm=0.5)
    )
    cat_b = setup.validate_catalog(
        _make_vendor_catalog(manufacturer="BetaDental", system="SystemB", kit_ref="KIT-BETA", tip_mm=0.8)
    )
    cat_c = setup.validate_catalog(
        _make_vendor_catalog(manufacturer="GammaImplants", system="SystemC", kit_ref="KIT-GAMMA", tip_mm=1.0)
    )

    # Scoped per-kit unlock with 2 independently approved rows
    unlock_ab = _make_scoped_unlock({"KIT-ALPHA": 0.5, "KIT-BETA": 0.8})
    setup.validate_unlock(unlock_ab, registered_catalog_count=2)
    setup.check_pair(cat_a, unlock_ab, registered_catalog_count=2)
    setup.check_pair(cat_b, unlock_ab, registered_catalog_count=2)
    assert setup.resolve_t24_for_kit(unlock_ab, "KIT-ALPHA", registered_catalog_count=2) == 0.5
    assert setup.resolve_t24_for_kit(unlock_ab, "KIT-BETA", registered_catalog_count=2) == 0.8

    # Missing kit row -> hard SetupError (never fall back to KIT-ALPHA/KIT-BETA or catalog value)
    with pytest.raises(setup.SetupError, match="T24"):
        setup.check_pair(cat_c, unlock_ab, registered_catalog_count=3)
    with pytest.raises(setup.SetupError, match="T24"):
        setup.resolve_t24_for_kit(unlock_ab, "KIT-GAMMA", registered_catalog_count=3)

    # Value mismatch on KIT-ALPHA (catalog 0.8 vs approved T24 0.5) -> hard SetupError
    cat_a_wrong = deepcopy(cat_a)
    cat_a_wrong["drill_kit"]["drill_tip_length_mm"] = 0.8
    with pytest.raises(setup.SetupError, match="T24"):
        setup.check_pair(cat_a_wrong, unlock_ab, registered_catalog_count=2)

    # Legacy unscoped T24 stays valid ONLY when registered_catalog_count <= 1
    unlock_legacy = _make_legacy_unscoped_unlock(0.5)
    setup.validate_unlock(unlock_legacy, registered_catalog_count=1)
    setup.check_pair(cat_a, unlock_legacy, registered_catalog_count=1)

    # When >= 2 catalogs are registered, unscoped T24 MUST fail closed!
    with pytest.raises(setup.SetupError, match="scope.kit_ref"):
        setup.validate_unlock(unlock_legacy, registered_catalog_count=2)
    with pytest.raises(setup.SetupError, match="scope.kit_ref"):
        setup.check_pair(cat_a, unlock_legacy, registered_catalog_count=2)
    with pytest.raises(setup.SetupError, match="scope.kit_ref"):
        setup.resolve_t24_for_kit(unlock_legacy, "KIT-ALPHA", registered_catalog_count=2)


@pytest.mark.parametrize("bad_sentinel", ["per_catalog", "PER_CATALOG", "all", "*", "default", "global"])
def test_r_cat3_1_rejects_per_catalog_and_wildcard_sentinels(bad_sentinel: str) -> None:
    cat_a = setup.validate_catalog(
        _make_vendor_catalog(manufacturer="AlphaMed", system="SystemA", kit_ref="KIT-ALPHA", tip_mm=0.5)
    )

    # Sentinel as approved_value
    u_val = _make_legacy_unscoped_unlock(bad_sentinel)
    with pytest.raises(setup.SetupError):
        setup.validate_unlock(u_val, registered_catalog_count=1)
    with pytest.raises(setup.SetupError):
        setup.check_pair(cat_a, u_val, registered_catalog_count=1)

    # Sentinel as scope.kit_ref
    u_scope = _make_scoped_unlock({bad_sentinel: 0.5})
    with pytest.raises(setup.SetupError):
        setup.validate_unlock(u_scope, registered_catalog_count=2)
    with pytest.raises(setup.SetupError):
        setup.check_pair(cat_a, u_scope, registered_catalog_count=2)


@pytest.mark.parametrize(
    "bad_reviewer",
    ["SYNTHETIC-REVIEWER-1", "SYNTHETIC-DOC", "claude", "ai", "gpt-4", "gemini", "UNLISTED-DOC"],
)
def test_r_cat3_1_rejects_synthetic_ai_and_unlisted_reviewers_on_t24(bad_reviewer: str) -> None:
    cat_a = setup.validate_catalog(
        _make_vendor_catalog(manufacturer="AlphaMed", system="SystemA", kit_ref="KIT-ALPHA", tip_mm=0.5)
    )
    unlock = _make_scoped_unlock({"KIT-ALPHA": 0.5, "KIT-BETA": 0.8})
    for row in unlock["thresholds"]:
        if row["key"] == setup.T24_KEY and row["scope"]["kit_ref"] == "KIT-ALPHA":
            row["approved_by"] = bad_reviewer

    with pytest.raises(setup.SetupError):
        setup.validate_unlock(unlock, registered_catalog_count=2)
    with pytest.raises(setup.SetupError):
        setup.check_pair(cat_a, unlock, registered_catalog_count=2)


def test_r_cat3_1_rejects_mixed_duplicate_and_malformed_scopes() -> None:
    # Mixed unscoped + scoped T24 rows
    u_mixed = _make_scoped_unlock({"KIT-ALPHA": 0.5})
    u_mixed["thresholds"].append(
        {
            "key": setup.T24_KEY,
            "unit": "mm",
            "approved_value": 0.5,
            "approved_at": "2026-12-19T09:00:00Z",
            "approved_by": "BAC-SI-TAI-MAY",
        }
    )
    with pytest.raises(setup.SetupError, match="trộn"):
        setup.validate_unlock(u_mixed, registered_catalog_count=2)

    # Duplicate scope.kit_ref
    u_dup = _make_scoped_unlock({"KIT-ALPHA": 0.5})
    u_dup["thresholds"].append(
        {
            "key": setup.T24_KEY,
            "unit": "mm",
            "scope": {"kit_ref": "KIT-ALPHA"},
            "approved_value": 0.5,
            "approved_at": "2026-12-19T09:05:00Z",
            "approved_by": "BAC-SI-TAI-MAY",
        }
    )
    with pytest.raises(setup.SetupError, match="Trùng"):
        setup.validate_unlock(u_dup, registered_catalog_count=2)

    # Non-T24 row with scope rejected
    u_non_t24 = _make_scoped_unlock({"KIT-ALPHA": 0.5, "KIT-BETA": 0.8})
    u_non_t24["thresholds"][0]["scope"] = {"kit_ref": "KIT-ALPHA"}
    with pytest.raises(setup.SetupError, match="T24"):
        setup.validate_unlock(u_non_t24, registered_catalog_count=2)

    # Malformed scope payloads (None, empty dict, extra key, non-dict)
    for bad_scope in (None, {}, {"kit_ref": ""}, {"kit_ref": "KIT-ALPHA", "extra": "x"}, "KIT-ALPHA"):
        u_bad = _make_scoped_unlock({"KIT-ALPHA": 0.5})
        for row in u_bad["thresholds"]:
            if row["key"] == setup.T24_KEY:
                row["scope"] = bad_scope
        with pytest.raises(setup.SetupError):
            setup.validate_unlock(u_bad, registered_catalog_count=2)

    # bool registered_catalog_count rejected
    u_ok = _make_scoped_unlock({"KIT-ALPHA": 0.5})
    with pytest.raises(setup.SetupError):
        setup.validate_unlock(u_ok, registered_catalog_count=True)  # type: ignore[arg-type]


def test_real_unlock_editor_accepts_scoped_t24_unlock_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cat_path = tmp_path / "real_catalog.local.json"
    unl_path = tmp_path / "real_case_unlock.local.json"
    monkeypatch.delenv("IVN_REAL_CATALOG_DIR", raising=False)
    monkeypatch.setenv("IVN_REAL_CATALOG_FILE", str(cat_path))
    monkeypatch.setenv("IVN_REAL_UNLOCK_FILE", str(unl_path))

    cat_a = _make_vendor_catalog(manufacturer="AlphaMed", system="SystemA", kit_ref="KIT-ALPHA", tip_mm=0.5)
    unlock_ab = _make_scoped_unlock({"KIT-ALPHA": 0.5, "KIT-BETA": 0.8})
    src_cat = tmp_path / "src_cat.json"
    src_unl = tmp_path / "src_unl.json"
    src_cat.write_text(json.dumps(cat_a), encoding="utf-8")
    src_unl.write_text(json.dumps(unlock_ab), encoding="utf-8")

    ed = RealUnlockEditor()
    ed.load("catalog", src_cat)
    ed.load("unlock", src_unl)
    assert ed.can_save() is True
    assert all(c.status == "Hợp lệ" for c in ed.checks())


# ---------------------------------------------------------------------------
# 3. R-CAT3-3: Active kit resolution & canal margin depth shift in multi_implant_step
# ---------------------------------------------------------------------------

def test_r_cat3_3_switching_kit_changes_t24_and_canal_margin_and_unbound_fails_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reg_dir = tmp_path / "local_catalogs"
    unl_file = tmp_path / "real_case_unlock.local.json"
    monkeypatch.setenv("IVN_REAL_CATALOG_DIR", str(reg_dir))
    monkeypatch.delenv("IVN_REAL_CATALOG_FILE", raising=False)
    monkeypatch.setenv("IVN_REAL_UNLOCK_FILE", str(unl_file))

    cat_a = _make_vendor_catalog(
        manufacturer="AlphaMed", system="SystemA", kit_ref="KIT-ALPHA",
        tip_mm=0.5, implant_ref="IMP-4010", sleeve_ref="SLV-50",
    )
    cat_b = _make_vendor_catalog(
        manufacturer="BetaDental", system="SystemB", kit_ref="KIT-BETA",
        tip_mm=0.8, implant_ref="IMP-4010", sleeve_ref="SLV-50",
    )
    setup.register_catalog(cat_a, set_active=True)
    setup.register_catalog(cat_b)

    unlock_ab = _make_scoped_unlock({"KIT-ALPHA": 0.5, "KIT-BETA": 0.8})
    setup.save_unlock(unlock_ab)

    # Confirm registry-level cross-check passes
    registry = multi.local_catalog_registry()
    assert registry.count == 2
    setup.check_registry_unlock(registry, unlock_ab)

    # Pose: vertical implant along +Z from z=0 to z=10, diameter=4.0 mm
    pose = EditPose((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0, 10.0, "IMP-4010", "standard")
    row_a = multi.Draft(fdi=46, pose=pose, kit_ref="KIT-ALPHA", sleeve_ref="SLV-50")
    row_b = multi.Draft(fdi=46, pose=pose, kit_ref="KIT-BETA", sleeve_ref="SLV-50")

    # Canal running horizontally directly beneath the apex at z = 14.0 mm, radius = 1.0 mm
    canal = CanalPath(
        points=np.array([[-20.0, 0.0, 14.0], [0.0, 0.0, 14.0], [20.0, 0.0, 14.0]], dtype=float),
        radii_mm=np.array([1.0, 1.0, 1.0], dtype=float),
    )

    # Direct T24 lookup via row's bound kit_ref
    _cat_a_res, kit_a, tip_a = multi.resolve_row_kit_and_t24(row_a)
    _cat_b_res, kit_b, tip_b = multi.resolve_row_kit_and_t24(row_b)
    assert tip_a == 0.5 and kit_a.drill_tip_length_mm == 0.5
    assert tip_b == 0.8 and kit_b.drill_tip_length_mm == 0.8

    # Switching kit_ref from KIT-ALPHA (0.5 mm) to KIT-BETA (0.8 mm) shifts drill depth & canal margin by exact 0.3 mm!
    res_a = multi.resolve_site_drill_canal_margin(
        row_a, registry, unlock=unlock_ab, canal_path=canal, error_budget_mm=0.2
    )
    res_b = multi.resolve_site_drill_canal_margin(
        row_b, registry, unlock=unlock_ab, canal_path=canal, error_budget_mm=0.2
    )
    assert res_a.drill_tip_length_mm == pytest.approx(0.5, abs=1e-9)
    assert res_b.drill_tip_length_mm == pytest.approx(0.8, abs=1e-9)
    assert res_a.osteotomy_tip_depth_mm == pytest.approx(10.5, abs=1e-9)
    assert res_b.osteotomy_tip_depth_mm == pytest.approx(10.8, abs=1e-9)
    assert res_a.drill_depth.total_mm == pytest.approx(18.5, abs=1e-9)
    assert res_b.drill_depth.total_mm == pytest.approx(18.8, abs=1e-9)
    assert res_a.drill_depth.tip_point_lps == pytest.approx((0.0, 0.0, 10.5), abs=1e-9)
    assert res_b.drill_depth.tip_point_lps == pytest.approx((0.0, 0.0, 10.8), abs=1e-9)
    assert res_a.tip_canal_clearance_mm is not None and res_b.tip_canal_clearance_mm is not None
    assert res_a.tip_canal_effective_mm is not None and res_b.tip_canal_effective_mm is not None
    assert res_a.tip_canal_clearance_mm - res_b.tip_canal_clearance_mm == pytest.approx(0.3, abs=1e-5)
    assert res_a.tip_canal_effective_mm - res_b.tip_canal_effective_mm == pytest.approx(0.3, abs=1e-5)

    # checked_sites with CatalogRegistry resolves active kit_ref and switches kit cleanly
    _sites_a, _rev_a, checked_kit_a = multi.checked_sites((row_a,), registry, 8.0, unlock=unlock_ab)
    _sites_b, _rev_b, checked_kit_b = multi.checked_sites((row_b,), registry, 8.0, unlock=unlock_ab)
    assert checked_kit_a.drill_tip_length_mm == 0.5
    assert checked_kit_b.drill_tip_length_mm == 0.8

    # Unbound kit_ref or empty kit_ref MUST fail closed!
    for bad_kit_ref in ("KIT-UNBOUND", "", "   "):
        row_bad = multi.Draft(fdi=46, pose=pose, kit_ref=bad_kit_ref, sleeve_ref="SLV-50")
        with pytest.raises(ValueError):
            multi.resolve_row_kit_and_t24(row_bad)
        with pytest.raises(ValueError):
            multi.checked_sites((row_bad,), registry, 8.0, unlock=unlock_ab)
        with pytest.raises(ValueError):
            multi.resolve_site_drill_canal_margin(
                row_bad, registry, unlock=unlock_ab, canal_path=canal, error_budget_mm=0.2
            )

    # Mixed kit_refs in a single checked_sites call fail closed
    row_b_47 = multi.Draft(fdi=47, pose=pose, kit_ref="KIT-BETA", sleeve_ref="SLV-50")
    with pytest.raises(ValueError, match="kit_ref"):
        multi.checked_sites((row_a, row_b_47), registry, 8.0, unlock=unlock_ab)

    # Unscoped unlock rejected when 2 catalogs are registered
    unscoped_unlock = _make_legacy_unscoped_unlock(0.5)
    with pytest.raises(setup.SetupError, match="scope.kit_ref"):
        multi.checked_sites((row_a,), registry, 8.0, unlock=unscoped_unlock)

    # Single catalog dict + unscoped unlock MUST still fail closed when 2 catalogs exist in env registry
    with pytest.raises(setup.SetupError, match="scope.kit_ref"):
        multi.checked_sites((row_a,), setup.validate_catalog(cat_a), 8.0, unlock=unscoped_unlock)

    # Raw unvalidated dict containing SYNTHETIC + unlock MUST fail closed
    cat_syn = deepcopy(cat_a)
    cat_syn["source_note"] = "SYNTHETIC test"
    with pytest.raises(setup.SetupError, match="SYNTHETIC"):
        multi.checked_sites((row_a,), cat_syn, 8.0, unlock=unlock_ab)

    # resolve_site_drill_canal_margin with unlock=None MUST load unlock_path() and fail closed if missing/mismatched
    res_auto = multi.resolve_site_drill_canal_margin(
        row_a, registry, canal_path=canal, error_budget_mm=0.2
    )
    assert res_auto.drill_tip_length_mm == pytest.approx(0.5, abs=1e-9)
    unl_file.unlink()
    with pytest.raises(setup.SetupError):
        multi.resolve_site_drill_canal_margin(
            row_a, registry, canal_path=canal, error_budget_mm=0.2
        )
    with pytest.raises(setup.SetupError):
        multi.checked_sites((row_a,), registry, 8.0)

    # Mismatched T24 on disk blocks resolve_site_drill_canal_margin and checked_sites
    wrong_unlock = _make_scoped_unlock({"KIT-ALPHA": 0.9, "KIT-BETA": 0.8})
    unl_file.write_text(json.dumps(wrong_unlock), encoding="utf-8")
    with pytest.raises(setup.SetupError, match="T24"):
        multi.resolve_site_drill_canal_margin(
            row_a, registry, canal_path=canal, error_budget_mm=0.2
        )
    with pytest.raises(setup.SetupError, match="T24"):
        multi.checked_sites((row_a,), registry, 8.0)


def test_p1_1_dict_catalog_with_unlock_none_enforces_per_kit_t24(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cluster D P1-1: local_catalog() dict + unlock=None MUST enforce per-kit T24."""
    from threading import Event

    from ivn.geom.dicom_io import Volume
    from ivn.geom.grid import LabelMap
    from ivn.planner import AnatomyMasks

    reg_dir = tmp_path / "p1_1_local_catalogs"
    unl_file = tmp_path / "real_case_unlock.local.json"
    monkeypatch.setenv("IVN_REAL_CATALOG_DIR", str(reg_dir))
    monkeypatch.delenv("IVN_REAL_CATALOG_FILE", raising=False)
    monkeypatch.setenv("IVN_REAL_UNLOCK_FILE", str(unl_file))

    cat_a = _make_vendor_catalog(
        manufacturer="AlphaMed", system="SystemA", kit_ref="KIT-ALPHA",
        tip_mm=0.5, implant_ref="IMP-4010", sleeve_ref="SLV-50",
    )
    cat_b = _make_vendor_catalog(
        manufacturer="BetaDental", system="SystemB", kit_ref="KIT-BETA",
        tip_mm=0.8, implant_ref="IMP-4010", sleeve_ref="SLV-50",
    )
    setup.register_catalog(cat_a, set_active=True)
    setup.register_catalog(cat_b)

    # Exact production call shape from multi_implant_panel.py: plain dict from local_catalog()
    active_dict = multi.local_catalog()
    assert type(active_dict) is dict
    assert active_dict["drill_kit"]["kit_ref"] == "KIT-ALPHA"
    mapping_dict = multi.local_catalogs_by_kit()

    pose_46 = EditPose((-5.0, 0.0, 4.0), (0.0, 0.0, 1.0), 4.0, 10.0, "IMP-4010", "standard")
    pose_44 = EditPose((5.0, 0.0, 4.0), (0.0, 0.0, 1.0), 4.0, 10.0, "IMP-4010", "standard")
    row_a_46 = multi.Draft(fdi=46, pose=pose_46, kit_ref="KIT-ALPHA", sleeve_ref="SLV-50")
    row_a_44 = multi.Draft(fdi=44, pose=pose_44, kit_ref="KIT-ALPHA", sleeve_ref="SLV-50")

    affine = np.eye(4)
    affine[:3, 3] = (-25.0, -25.0, -20.0)
    volume = Volume(np.zeros((51, 51, 51), np.float32), affine, (1.0, 1.0, 1.0), "phantom")
    _, y, _ = np.indices(volume.data.shape)
    masks = AnatomyMasks(LabelMap(np.abs(y - 25) < 12, affine), mandibular_canal=LabelMap(y == 10, affine))
    values = {
        "surface": 2.0,
        "angle": 15.0,
        "sleeve": 0.2,
        "canal": 1.0,
        "sinus": 1.0,
        "bone": 1.0,
        "budget": 0.2,
        "correction": 8.0,
    }
    req_dict = multi.AssessmentRequest(
        "mandible", (row_a_46, row_a_44), active_dict, np.eye(4), volume, masks, values
    )
    req_map = multi.AssessmentRequest(
        "mandible", (row_a_46, row_a_44), mapping_dict, np.eye(4), volume, masks, values
    )

    # (a) Missing unlock file on disk -> MUST raise SetupError
    assert not unl_file.exists()
    with pytest.raises(setup.SetupError):
        multi.checked_sites((row_a_46,), active_dict, 8.0)
    with pytest.raises(setup.SetupError):
        multi.checked_sites((row_a_46,), mapping_dict, 8.0)
    with pytest.raises(setup.SetupError):
        req_dict.evaluate(Event())
    with pytest.raises(setup.SetupError):
        req_map.evaluate(Event())

    # Canonical simulation kit stays explicit and usable even with >= 2 real kits & missing unlock
    sim_cat = multi.simulation_catalog()
    sim_pose_46 = EditPose((-5.0, 0.0, 4.0), (0.0, 0.0, 1.0), 4.0, 10.0, "sim-I", "standard")
    sim_pose_44 = EditPose((5.0, 0.0, 4.0), (0.0, 0.0, 1.0), 4.0, 10.0, "sim-I", "standard")
    sim_rows = (
        multi.Draft(fdi=46, pose=sim_pose_46, kit_ref="sim-kit", sleeve_ref="sim-S"),
        multi.Draft(fdi=44, pose=sim_pose_44, kit_ref="sim-kit", sleeve_ref="sim-S"),
    )
    _sim_sites, _sim_rev, sim_kit = multi.checked_sites(sim_rows, sim_cat, 8.0)
    assert sim_kit.kit_ref == "sim-kit"
    sim_res = multi.AssessmentRequest(
        "mandible", sim_rows, sim_cat, np.eye(4), volume, masks, values
    ).evaluate(Event())
    assert sim_res.path.compatible is True

    # Mutated simulation copy or spoofed "simulated": True on a real dict MUST fail closed
    sim_mutated = deepcopy(sim_cat)
    sim_mutated["drill_kit"]["drill_tip_length_mm"] = 0.9
    with pytest.raises(setup.SetupError):
        multi.checked_sites(sim_rows, sim_mutated, 8.0)
    spoofed_real = deepcopy(active_dict)
    spoofed_real["simulated"] = True
    with pytest.raises(setup.SetupError):
        multi.checked_sites((row_a_46,), spoofed_real, 8.0)

    # (b) Wrong per-kit T24 on disk (0.9 vs catalog 0.5) -> MUST raise SetupError
    wrong_unlock = _make_scoped_unlock({"KIT-ALPHA": 0.9, "KIT-BETA": 0.8})
    unl_file.write_text(json.dumps(wrong_unlock), encoding="utf-8")
    with pytest.raises(setup.SetupError, match="T24"):
        multi.checked_sites((row_a_46,), active_dict, 8.0)
    with pytest.raises(setup.SetupError, match="T24"):
        multi.checked_sites((row_a_46,), mapping_dict, 8.0)
    with pytest.raises(setup.SetupError, match="T24"):
        req_dict.evaluate(Event())
    with pytest.raises(setup.SetupError, match="T24"):
        req_map.evaluate(Event())

    # (c) Unscoped legacy T24 on disk with >= 2 registered kits -> MUST raise SetupError
    unscoped_unlock = _make_legacy_unscoped_unlock(0.5)
    unl_file.write_text(json.dumps(unscoped_unlock), encoding="utf-8")
    with pytest.raises(setup.SetupError, match="scope.kit_ref"):
        multi.checked_sites((row_a_46,), active_dict, 8.0)
    with pytest.raises(setup.SetupError, match="scope.kit_ref"):
        multi.checked_sites((row_a_46,), mapping_dict, 8.0)
    with pytest.raises(setup.SetupError, match="scope.kit_ref"):
        req_dict.evaluate(Event())
    with pytest.raises(setup.SetupError, match="scope.kit_ref"):
        req_map.evaluate(Event())

    # Positive control: matching scoped per-kit T24 on disk succeeds
    valid_unlock = _make_scoped_unlock({"KIT-ALPHA": 0.5, "KIT-BETA": 0.8})
    unl_file.write_text(json.dumps(valid_unlock), encoding="utf-8")
    _sites, _rev, kit_ok = multi.checked_sites((row_a_46,), active_dict, 8.0)
    assert kit_ok.kit_ref == "KIT-ALPHA"
    assert kit_ok.drill_tip_length_mm == pytest.approx(0.5, abs=1e-9)
    _sites_m, _rev_m, kit_map_ok = multi.checked_sites((row_a_46,), mapping_dict, 8.0)
    assert kit_map_ok.kit_ref == "KIT-ALPHA"
    assert kit_map_ok.drill_tip_length_mm == pytest.approx(0.5, abs=1e-9)
    eval_ok = req_dict.evaluate(Event())
    assert eval_ok.path.compatible is True
    assert eval_ok.path.drill_depths[0].tip_point_lps == pytest.approx((-5.0, 0.0, 14.5), abs=1e-9)
    eval_map_ok = req_map.evaluate(Event())
    assert eval_map_ok.path.compatible is True
    assert eval_map_ok.path.drill_depths[0].tip_point_lps == pytest.approx((-5.0, 0.0, 14.5), abs=1e-9)


def test_local_catalog_does_not_fall_back_past_empty_registry_or_follow_symlink(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reg_dir = tmp_path / "empty_reg"
    reg_dir.mkdir()
    (reg_dir / setup.CATALOG_REGISTRY_FILENAME).write_text(
        json.dumps({"schema_version": 1, "catalogs": []}), encoding="utf-8"
    )
    single = tmp_path / "stale_single.local.json"
    cat_a = _make_vendor_catalog(
        manufacturer="AlphaMed", system="SystemA", kit_ref="KIT-STALE", tip_mm=0.5,
    )
    single.write_text(json.dumps(cat_a), encoding="utf-8")
    monkeypatch.setenv("IVN_REAL_CATALOG_DIR", str(reg_dir))
    monkeypatch.setenv("IVN_REAL_CATALOG_FILE", str(single))
    with pytest.raises(setup.SetupError, match="rỗng"):
        multi.local_catalog()

    # Symlinked legacy single file rejected when no registry is present
    monkeypatch.delenv("IVN_REAL_CATALOG_DIR", raising=False)
    sym_single = tmp_path / "sym_single.local.json"
    _symlink_or_skip(sym_single, single)
    monkeypatch.setenv("IVN_REAL_CATALOG_FILE", str(sym_single))
    with pytest.raises(setup.SetupError, match="symlink"):
        multi.local_catalog()


# ---------------------------------------------------------------------------
# 4. RealSetupDialog multi-catalog selector & summary view (non-breaking)
# ---------------------------------------------------------------------------

class _FakeSignal:
    def __init__(self) -> None:
        self._cbs: List[Any] = []

    def connect(self, fn: Any) -> None:
        self._cbs.append(fn)

    def emit(self, *args: Any) -> None:
        for fn in list(self._cbs):
            fn(*args)


class _FakeWidget:
    def __init__(self, text: Any = "") -> None:
        self.text = str(text) if isinstance(text, str) else ""
        self.tooltip = ""
        self.visible = True
        self.enabled = True
        self.object_name = ""
        self.clicked = _FakeSignal()

    def setText(self, text: str) -> None:
        self.text = str(text)

    def setTextFormat(self, _fmt: Any) -> None:
        pass

    def setObjectName(self, name: str) -> None:
        self.object_name = str(name)

    def setToolTip(self, tip: str) -> None:
        self.tooltip = str(tip)

    def setStyleSheet(self, _qss: str) -> None:
        pass

    def setWindowTitle(self, _t: str) -> None:
        pass

    def setModal(self, _flag: bool) -> None:
        pass

    def resize(self, _w: int, _h: int) -> None:
        pass

    def setVisible(self, vis: bool) -> None:
        self.visible = bool(vis)

    def setEnabled(self, en: bool) -> None:
        self.enabled = bool(en)

    def setWordWrap(self, _flag: bool) -> None:
        pass

    def reject(self) -> None:
        pass


class _FakeComboBox(_FakeWidget):
    def __init__(self) -> None:
        super().__init__()
        self._items: List[tuple[str, Any]] = []
        self._index: int = -1
        self._blocked: bool = False
        self.currentIndexChanged = _FakeSignal()

    def blockSignals(self, flag: bool) -> None:
        self._blocked = bool(flag)

    def clear(self) -> None:
        self._items.clear()
        self._index = -1

    def addItem(self, label: str, data: Any = None) -> None:
        self._items.append((str(label), data))
        if self._index < 0:
            self._index = 0

    def setCurrentIndex(self, idx: int) -> None:
        if 0 <= idx < len(self._items):
            self._index = idx
            if not self._blocked:
                self.currentIndexChanged.emit(idx)

    @property
    def currentData(self) -> Any:
        if 0 <= self._index < len(self._items):
            return self._items[self._index][1]
        return None


class _FakeTable(_FakeWidget):
    def setColumnCount(self, _n: int) -> None:
        pass

    def setHorizontalHeaderLabels(self, _labels: Any) -> None:
        pass

    def setEditTriggers(self, _v: Any) -> None:
        pass

    def setSelectionBehavior(self, _v: Any) -> None:
        pass

    def setAlternatingRowColors(self, _v: bool) -> None:
        pass

    def verticalHeader(self) -> Any:
        return NS(hide=lambda: None)

    def horizontalHeader(self) -> Any:
        return NS(setStretchLastSection=lambda _f: None)

    def setColumnWidth(self, _c: int, _w: int) -> None:
        pass

    def setRowCount(self, _n: int) -> None:
        pass

    def setItem(self, _r: int, _c: int, _item: Any) -> None:
        pass

    def resizeRowsToContents(self) -> None:
        pass


class _FakeLayout:
    def __init__(self, _parent: Any = None) -> None:
        pass

    def addWidget(self, _w: Any, *_args: Any) -> None:
        pass

    def addLayout(self, _l: Any) -> None:
        pass

    def addStretch(self, _s: int = 1) -> None:
        pass


def test_real_setup_dialog_multi_catalog_selector_and_zero_path_leak(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret_dir = tmp_path / "SECRET_CLINIC_HOST_DIR" / "local_catalogs"
    monkeypatch.setenv("IVN_REAL_CATALOG_DIR", str(secret_dir))
    monkeypatch.setenv("IVN_REAL_CATALOG_FILE", str(tmp_path / "missing_single.local.json"))
    monkeypatch.setenv("IVN_REAL_UNLOCK_FILE", str(tmp_path / "missing_unlock.local.json"))

    cat_a = _make_vendor_catalog(
        manufacturer="AlphaMed", system="SystemA", kit_ref="KIT-ALPHA",
        tip_mm=0.5, revision="Rev 1.0", pdf_seed=b"alpha-manual",
    )
    cat_b = _make_vendor_catalog(
        manufacturer="BetaDental", system="SystemB", kit_ref="KIT-BETA",
        tip_mm=0.8, revision="Rev 2.5", pdf_seed=b"beta-manual",
    )
    setup.register_catalog(cat_a, set_active=True)
    setup.register_catalog(cat_b)

    fake_qt = NS(
        QDialog=_FakeWidget,
        QLabel=_FakeWidget,
        QPushButton=_FakeWidget,
        QComboBox=_FakeComboBox,
        QTableWidget=_FakeTable,
        QTableWidgetItem=_FakeWidget,
        QHBoxLayout=_FakeLayout,
        QVBoxLayout=_FakeLayout,
        QAbstractItemView=NS(NoEditTriggers=0, SelectRows=1),
        Qt=NS(PlainText=0),
    )
    monkeypatch.setitem(sys.modules, "qt", fake_qt)

    dlg = real_setup_dialog.RealSetupDialog()
    assert dlg.last_registry_summary is not None
    assert len(dlg.last_registry_summary.entries) == 2
    assert dlg.registry_selector is not None
    assert len(dlg.registry_selector._items) == 2

    reg_text = dlg.registry_summary.text
    assert "AlphaMed" in reg_text and "SystemA" in reg_text and "KIT-ALPHA" in reg_text
    assert "BetaDental" in reg_text and "SystemB" in reg_text and "KIT-BETA" in reg_text
    assert "Rev 1.0" in reg_text and "Rev 2.5" in reg_text
    assert hashlib.sha256(b"alpha-manual").hexdigest()[:12] in reg_text
    assert hashlib.sha256(b"beta-manual").hexdigest()[:12] in reg_text
    assert "scope.kit_ref" in reg_text
    assert "SECRET_CLINIC_HOST_DIR" not in reg_text

    # Switching selection to KIT-BETA updates read-only spec summary without unlocking save!
    assert dlg.select_registered_kit("KIT-BETA") is True
    assert dlg.selected_registry_kit_ref == "KIT-BETA"
    assert dlg.last_catalog_summary is not None
    assert dlg.last_catalog_summary.drill_tip_length_range_mm == (0.8, 0.8)
    assert dlg.save_button.enabled is False
    assert dlg.catalog_warning_badge.visible is True

    # Unknown kit_ref selection returns False
    assert dlg.select_registered_kit("KIT-NONEXISTENT") is False

    # Loading an unscoped unlock while 2 catalogs are registered MUST disable save and keep locked!
    src_cat = tmp_path / "src_cat_a.json"
    src_unl = tmp_path / "src_unl_unscoped.json"
    src_cat.write_text(json.dumps(cat_a), encoding="utf-8")
    src_unl.write_text(json.dumps(_make_legacy_unscoped_unlock(0.5)), encoding="utf-8")
    dlg.editor.load("catalog", src_cat)
    dlg.editor.load("unlock", src_unl)
    dlg.refresh()
    assert dlg.save_button.enabled is False
    assert dlg.last_catalog_summary is not None
    assert dlg.last_catalog_summary.clinic_unlocked is False

    # Tampered catalog in registry -> dialog MUST disable save and stay locked!
    src_unl_scoped = tmp_path / "src_unl_scoped.json"
    src_unl_scoped.write_text(json.dumps(_make_scoped_unlock({"KIT-ALPHA": 0.5, "KIT-BETA": 0.8})), encoding="utf-8")
    dlg.editor.load("unlock", src_unl_scoped)
    dlg.refresh()
    assert dlg.save_button.enabled is True
    alpha_entry = setup.load_catalog_registry().get("KIT-ALPHA")
    tampered = deepcopy(cat_a)
    tampered["source_note"] = "Tampered after load"
    alpha_entry.path.write_text(json.dumps(tampered), encoding="utf-8")
    dlg.refresh()
    assert dlg.last_registry_summary is not None
    assert dlg.last_registry_summary.source_kind == "error"
    assert dlg.save_button.enabled is False
    assert dlg.last_catalog_summary is not None
    assert dlg.last_catalog_summary.clinic_unlocked is False


def test_summarize_catalog_registry_redacts_non_hex_pdf_sha256() -> None:
    fake_entry = setup.RegisteredCatalog(
        kit_ref="KIT-ALPHA",
        path=Path("alpha.local.json"),
        sha256="a" * 64,
        catalog={"drill_kit": {"drill_tip_length_mm": 0.5}},
        manufacturer="AlphaMed",
        system="SystemA",
        catalog_version="1.0",
        provenance_revision="Rev 1",
        provenance_pdf_sha256="NGUYEN_VAN_A_0912345678",
    )
    fake_reg = setup.CatalogRegistry(
        entries=(fake_entry,), active_kit_ref="KIT-ALPHA", source_kind="registry"
    )
    summary = real_setup_dialog.summarize_catalog_registry(fake_reg)
    text = summary.format_summary_vi()
    assert "NGUYEN" not in text
    assert "0912345678" not in text
    assert "PDF " not in text
    assert "SHA aaaaaaaaaaaa" in text


# ---------------------------------------------------------------------------
# 5. Python 3.9 AST & zero bare `except:` governance check on all 4 owned files
# ---------------------------------------------------------------------------

_OWNED_FILES = (
    _REPO_ROOT / "ivn" / "real_setup.py",
    _REPO_ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "ui" / "real_setup_dialog.py",
    _REPO_ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "logic" / "multi_implant_step.py",
    _REPO_ROOT / "tests" / "test_s3_cat_3_multi_catalog_t24.py",
)


@pytest.mark.parametrize("path", _OWNED_FILES, ids=lambda p: p.name)
def test_owned_files_parse_python_39_and_have_zero_bare_except(path: Path) -> None:
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path), feature_version=(3, 9))
    bare_handlers = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.ExceptHandler) and node.type is None
    ]
    assert bare_handlers == [], f"Bare except handler(s) found in {path.name}: lines {bare_handlers}"
