"""WP V2-139: P0/P1/P2/P3 catalog L6 integrity & catalog_select hotfix regression suite.

Reproduces and verifies closure of all 9 catalog/catalog_select findings from
``XA_CORE_GEO5_ASTRA.md`` (``P0-3``, ``P1-4``, ``P1-5``, ``P1-6``, ``P1-7``,
``P1-8``, ``P2-3``, ``P2-4``, ``P3-1``) with 100% synthetic/disposable fixtures.
"""
from __future__ import annotations

from copy import deepcopy
import itertools
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from ivn import catalog as cat_mod
from ivn import catalog_select as sel_mod
from ivn.catalog import (
    CatalogError,
    CatalogItem,
    FspRing,
    FspSize,
    load_catalog,
    load_catalog_metadata,
    load_fsp_catalog,
    review_catalog,
    scan_catalog_phi,
    validate_commercial_catalog_bundle,
)
from ivn.catalog_select import (
    CatalogSelectError,
    ParametricImplantSpec,
    build_parametric_implant_mesh,
    select_catalog_refs,
)


def _valid_commercial_bundle() -> tuple[dict, dict]:
    cat = {
        "units": "mm",
        "catalog_version": "2026.12-v2139-1",
        "manufacturer": "FixtureDentalCorp",
        "system": "FixtureGuidedSys",
        "source_note": "Verified disposable test brochure rev 1",
        "not_real_clinical_products": False,
        "is_template": False,
        "items": [
            {
                "id": "IMP-ID-4010",
                "manufacturer": "FixtureDentalCorp",
                "system": "FixtureGuidedSys",
                "model": "FixtureTaper",
                "ref": "FIX-IMP-4010",
                "kind": "standard",
                "platform": "FIX-RP",
                "diameter_mm": 4.0,
                "apex_diameter_mm": 3.2,
                "length_mm": 10.0,
                "seat_diameter_mm": 4.2,
                "collar_height_mm": 0.5,
            }
        ],
        "components": [
            {
                "id": "SLV-ID-50",
                "component": "sleeve",
                "ref": "FIX-SLV-50",
                "inner_diameter_mm": 5.0,
                "outer_diameter_mm": 6.0,
                "min_wall_mm": 0.4,
                "seat_diameter_mm": 6.2,
                "height_mm": 4.0,
                "collar_height_mm": 0.8,
                "offset_mm": 5.0,
                "lip": {"diameter_mm": 6.8, "height_mm": 0.8},
            }
        ],
    }
    kit = {
        "units": "mm",
        "catalog_version": "2026.12-v2139-1",
        "not_real_clinical_products": False,
        "is_template": False,
        "kit_ref": "FIX-KIT-01",
        "compatible_implant_refs": ["FIX-IMP-4010"],
        "drill_tip_length_mm": 0.7,
        "available_drill_lengths_mm": [22.0, 26.0],
        "handpiece": {
            "ref": "FIX-HP-01",
            "kit_ref": "FIX-KIT-01",
            "short_mm": 12.0,
            "long_mm": 21.0,
            "source": "FixtureDentalCorp IFU p.7",
        },
        "guidance_type": "c_stop",
        "drill_stop": {
            "inner_diameter_mm": 4.6,
            "outer_diameter_mm": 6.2,
            "min_wall_mm": 0.5,
            "opening_angle_deg": 150.0,
        },
        "drill_protocol": [
            {
                "protocol_id": "PROTO-4010-SLV50",
                "implant_ref": "FIX-IMP-4010",
                "sleeve_ref": "FIX-SLV-50",
                "steps": [
                    {
                        "step_index": 1,
                        "id": "DRILL-ID-1",
                        "drill_ref": "FIX-DRL-20",
                        "role": "pilot",
                        "diameter_mm": 2.0,
                        "working_length_mm": 22.0,
                        "collar_height_mm": 1.5,
                    },
                    {
                        "step_index": 2,
                        "id": "DRILL-ID-2",
                        "drill_ref": "FIX-DRL-30",
                        "role": "twist",
                        "diameter_mm": 3.0,
                        "working_length_mm": 22.0,
                        "collar_height_mm": 1.5,
                    },
                    {
                        "step_index": 3,
                        "id": "DRILL-ID-3",
                        "drill_ref": "FIX-DRL-38",
                        "role": "final",
                        "diameter_mm": 3.8,
                        "working_length_mm": 22.0,
                        "collar_height_mm": 1.5,
                    },
                ],
            }
        ],
    }
    return cat, kit


def _write_json(path: Path, payload: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _run_bundle(tmp_path: Path, cat: dict, kit: dict | None = None, *, tag: str = "case") -> dict:
    c_path = _write_json(tmp_path / f"{tag}_cat.json", cat)
    k_path = _write_json(tmp_path / f"{tag}_kit.json", kit) if kit is not None else None
    return validate_commercial_catalog_bundle(c_path, k_path)


# ===========================================================================
# P0-3: Embedded kit units/version, split-mode kit conflict, protocol coverage
# ===========================================================================

def test_p0_3_embedded_kit_units_and_catalog_version_always_validated(tmp_path: Path) -> None:
    cat, kit = _valid_commercial_bundle()

    # Positive control: valid combined mode passes READY_FOR_L6.
    rep_ok = _run_bundle(tmp_path, dict(cat, drill_kit=deepcopy(kit)), tag="ok_comb")
    assert rep_ok["status"] == "READY_FOR_L6"
    assert rep_ok["clinic_unlock_allowed"] is True

    # Combined mode with wrong units="cm" MUST block READY_FOR_L6!
    rep_cm = _run_bundle(tmp_path, dict(cat, drill_kit=dict(kit, units="cm")), tag="bad_units")
    assert rep_cm["status"] == "INVALID_DATA"
    assert rep_cm["clinic_unlock_allowed"] is False
    assert "INVALID_UNITS" in rep_cm["summary"]["error_codes"]

    # Combined mode with mismatched catalog_version MUST block READY_FOR_L6!
    rep_ver = _run_bundle(
        tmp_path,
        dict(cat, drill_kit=dict(kit, catalog_version="different")),
        tag="bad_ver",
    )
    assert rep_ver["status"] == "INVALID_DATA"
    assert rep_ver["clinic_unlock_allowed"] is False
    assert "CATALOG_VERSION_MISMATCH" in rep_ver["summary"]["error_codes"]


def test_p0_3_split_mode_rejects_corrupt_embedded_kit_with_same_ref(tmp_path: Path) -> None:
    cat, kit = _valid_commercial_bundle()
    k_bad = deepcopy(kit)
    k_bad["drill_protocol"][0]["steps"][0]["working_length_mm"] = 4.0

    # Combined mode rejects K_bad as before.
    rep_comb = _run_bundle(tmp_path, dict(cat, drill_kit=k_bad), tag="kbad_comb")
    assert rep_comb["status"] == "INVALID_DATA"
    assert rep_comb["clinic_unlock_allowed"] is False

    # Split mode with conflicting embedded K_bad (sharing kit_ref!) MUST also reject!
    rep_split = _run_bundle(tmp_path, dict(cat, drill_kit=k_bad), kit, tag="kbad_split")
    assert rep_split["status"] == "INVALID_DATA"
    assert rep_split["clinic_unlock_allowed"] is False
    assert "KIT_CONFLICT" in rep_split["summary"]["error_codes"]

    # Non-dict embedded drill_kit in split mode also triggers KIT_CONFLICT.
    rep_nondict = _run_bundle(tmp_path, dict(cat, drill_kit="broken"), kit, tag="kbad_str")
    assert rep_nondict["status"] == "INVALID_DATA"
    assert "KIT_CONFLICT" in rep_nondict["summary"]["error_codes"]

    # Identical embedded + split kit passes cleanly (no false conflict).
    rep_same = _run_bundle(tmp_path, dict(cat, drill_kit=deepcopy(kit)), kit, tag="ksame_split")
    assert rep_same["status"] == "READY_FOR_L6"
    assert rep_same["clinic_unlock_allowed"] is True


def test_p0_3_uncovered_implant_lacking_drill_protocol_blocked_from_l6(tmp_path: Path) -> None:
    cat, kit = _valid_commercial_bundle()
    cat["items"].append(dict(cat["items"][0], ref="I2", id="II2", length_mm=50.0))
    kit["compatible_implant_refs"].append("I2")

    # Without drill_protocol entry for I2 -> MUST fail with MISSING_DRILL_PROTOCOL_COVERAGE!
    rep_uncov = _run_bundle(tmp_path, cat, kit, tag="uncov_50mm")
    assert rep_uncov["status"] == "INVALID_DATA"
    assert rep_uncov["clinic_unlock_allowed"] is False
    assert "MISSING_DRILL_PROTOCOL_COVERAGE" in rep_uncov["summary"]["error_codes"]

    # Once linked to a protocol with 22 mm drills -> fails DRILL_WORKING_LENGTH_INSUFFICIENT!
    kit_linked = deepcopy(kit)
    proto_i2 = deepcopy(kit_linked["drill_protocol"][0])
    proto_i2["protocol_id"] = "PROTO-I2-SLV50"
    proto_i2["implant_ref"] = "I2"
    kit_linked["drill_protocol"].append(proto_i2)
    rep_linked = _run_bundle(tmp_path, cat, kit_linked, tag="linked_50mm")
    assert rep_linked["status"] == "INVALID_DATA"
    assert rep_linked["clinic_unlock_allowed"] is False
    assert "DRILL_WORKING_LENGTH_INSUFFICIENT" in rep_linked["summary"]["error_codes"]


# ===========================================================================
# P1-4 & P3-1: FspSize.to_catalog_item taper preservation, wider-apex guard, int->float apex
# ===========================================================================

def test_p1_4_fsp_to_catalog_item_preserves_apex_diameter_and_mesh_volume() -> None:
    fsp = FspSize(
        brand="FixtureBrand",
        system="FixtureSys",
        component="implant",
        size="4/10",
        d_top_mm=4.0,
        d_base_mm=3.0,
        length_mm=10.0,
        offset_mm=9.0,
        offset_reference="fixture origin",
        ring=FspRing(7.0, 5.0, 3.0),
        source_license="synthetic-test",
    )
    spec_fsp = ParametricImplantSpec.from_entry(fsp)
    item = fsp.to_catalog_item(kind="standard", platform="P")
    assert item.apex_diameter_mm == 3.0
    assert type(item.apex_diameter_mm) is float

    spec_item = ParametricImplantSpec.from_entry(item)
    assert spec_item.apical_diameter_mm == 3.0
    assert spec_item.radius_at_depth(10.0) == pytest.approx(1.5)
    assert spec_item.analytical_volume_mm3 == pytest.approx(spec_fsp.analytical_volume_mm3, rel=1e-12)


def test_p1_4_wider_apex_rejected_in_catalog_item_load_fsp_and_strict_review(tmp_path: Path) -> None:
    with pytest.raises(CatalogError, match="apex_diameter_mm"):
        CatalogItem("M", "S", "R", 4.0, 10.0, "standard", "P", apex_diameter_mm=5.0)

    bad_cat_path = _write_json(
        tmp_path / "wider_apex.json",
        {
            "units": "mm",
            "items": [
                {
                    "manufacturer": "M",
                    "model": "S",
                    "ref": "R-WIDE",
                    "diameter_mm": 4.0,
                    "apex_diameter_mm": 5.0,
                    "length_mm": 10.0,
                    "kind": "standard",
                    "platform": "P",
                }
            ],
        },
    )
    with pytest.raises(CatalogError, match="apex_diameter_mm"):
        load_catalog(bad_cat_path)

    bad_fsp_path = _write_json(
        tmp_path / "wider_fsp.json",
        {
            "Brand": "SYNTH",
            "System": "SYS",
            "Sizes": {
                "4/10": {
                    "D_top": 4.0,
                    "D_base": 5.0,
                    "L": 10.0,
                    "Offset": 9.0,
                    "Ring_OD": 7.0,
                    "Ring_ID": 5.0,
                    "Ring_H": 3.0,
                }
            },
        },
    )
    with pytest.raises(CatalogError, match="D_base"):
        load_fsp_catalog(
            bad_fsp_path,
            component="implant",
            units="mm",
            offset_reference="fixture origin",
            source_license="synthetic-test",
        )

    # Explicit strict review_catalog(..., allow_wider_apex=False) flags wider apex.
    saved = {
        "schema_version": 11,
        "units": "mm",
        "catalog_version": "1",
        "components": [
            {"component": "implant", "catalog_ref": "I", "diameter_mm": 4.0, "apex_diameter_mm": 5.0, "length_mm": 10.0},
        ],
    }
    catalog = {
        "units": "mm",
        "catalog_version": "1",
        "items": [
            {"component": "implant", "ref": "I", "diameter_mm": 4.0, "apex_diameter_mm": 5.0, "length_mm": 10.0},
        ],
    }
    rev_strict = review_catalog(saved, catalog, allow_wider_apex=False)
    assert any(d.field == "implant_geometry" for d in rev_strict.differences)
    with pytest.raises(CatalogError):
        rev_strict.require_match()


def test_p3_1_catalog_item_coerces_int_apex_diameter_to_float() -> None:
    item = CatalogItem("M", "S", "R", 4, 10, "standard", "P", apex_diameter_mm=3)
    assert type(item.diameter_mm) is float and item.diameter_mm == 4.0
    assert type(item.length_mm) is float and item.length_mm == 10.0
    assert type(item.apex_diameter_mm) is float and item.apex_diameter_mm == 3.0


# ===========================================================================
# P1-5: Corrupt implant item fields blocked from READY_FOR_L6
# ===========================================================================

@pytest.mark.parametrize(
    "delta,expected_code",
    [
        ({"component": "pin"}, "INVALID_ITEM_COMPONENT"),
        ({"collar_height_mm": 10.0}, "INVALID_COLLAR_HEIGHT"),
        ({"apical_diameter_mm": 6.0}, "IMPLANT_APEX_EXCEEDS_DIAMETER"),
        ({"apical_diameter_mm": 3.5}, "IMPLANT_APEX_MISMATCH"),
        ({"platform_diameter_mm": False}, "INVALID_TYPE_BOOL"),
        ({"apical_dome_height_mm": 20.0}, "INVALID_APICAL_DOME_HEIGHT"),
        ({"collar_height_mm": 5.0, "apical_dome_height_mm": 5.0}, "INVALID_IMPLANT_GEOMETRY"),
        ({"collar_height_mm": 0.0, "platform_diameter_mm": 4.5}, "INVALID_PLATFORM_DIAMETER"),
    ],
)
def test_p1_5_corrupt_implant_item_fields_blocked_from_l6(
    tmp_path: Path, delta: dict, expected_code: str
) -> None:
    cat, kit = _valid_commercial_bundle()
    cat["items"][0].update(delta)
    rep = _run_bundle(tmp_path, cat, kit, tag=f"p15_{expected_code}")
    assert rep["status"] == "INVALID_DATA"
    assert rep["clinic_unlock_allowed"] is False
    assert expected_code in rep["summary"]["error_codes"]

    # Also verify load_catalog rejects component="pin" inside catalog.items.
    if delta.get("component") == "pin":
        with pytest.raises(CatalogError):
            load_catalog(_write_json(tmp_path / "pin_in_items.json", cat))


# ===========================================================================
# P1-6: Vietnamese diacritic PHI keys & invisible Cf/Cc identifiers
# ===========================================================================

def test_p1_6_vietnamese_diacritic_phi_keys_and_invisible_identifiers_rejected(tmp_path: Path) -> None:
    payload = {
        "họ_tên": "Nguyen Van Secret",
        "ngày_sinh": "1990-01-01",
        "địa_chỉ": "123 Le Loi",
        "bệnh_nhân": "Tran B",
        "số_điện_thoại": "HiddenPhone",
        "AccessionNumber": "ACC-999",
    }
    findings = scan_catalog_phi(payload)
    assert len(findings) >= 6
    encoded = json.dumps(findings, ensure_ascii=False)
    for secret in ("họ_tên", "ngày_sinh", "địa_chỉ", "Nguyen Van Secret", "123 Le Loi", "Tran B", "ACC-999"):
        assert secret not in encoded

    # Commercial bundle with Vietnamese diacritic PHI keys MUST fail with phi_detected=True & zero echo.
    cat, kit = _valid_commercial_bundle()
    cat["họ_tên"] = "Nguyen Van Secret"
    cat["địa_chỉ"] = "123 Le Loi"
    rep_phi = _run_bundle(tmp_path, cat, kit, tag="vn_phi")
    assert rep_phi["status"] == "INVALID_DATA"
    assert rep_phi["clinic_unlock_allowed"] is False
    assert rep_phi["phi_detected"] is True
    rep_json = json.dumps(rep_phi, ensure_ascii=False)
    assert "Nguyen Van Secret" not in rep_json
    assert "123 Le Loi" not in rep_json
    assert "họ_tên" not in rep_json

    # Invisible zero-width U+200B in source_note or ref MUST block READY_FOR_L6 and CatalogItem.
    assert cat_mod._identifier("\u200b") is False
    assert cat_mod._identifier("REF\u200b1") is False

    cat_zw, kit_zw = _valid_commercial_bundle()
    cat_zw["source_note"] = "\u200b"
    rep_zw_note = _run_bundle(tmp_path, cat_zw, kit_zw, tag="zw_note")
    assert rep_zw_note["status"] == "INVALID_DATA"
    assert rep_zw_note["clinic_unlock_allowed"] is False
    assert "MISSING_PROVENANCE" in rep_zw_note["summary"]["error_codes"]

    cat_zw_ref, kit_zw_ref = _valid_commercial_bundle()
    cat_zw_ref["items"][0]["ref"] = "\u200b"
    kit_zw_ref["compatible_implant_refs"] = ["\u200b"]
    kit_zw_ref["drill_protocol"][0]["implant_ref"] = "\u200b"
    rep_zw_ref = _run_bundle(tmp_path, cat_zw_ref, kit_zw_ref, tag="zw_ref")
    assert rep_zw_ref["status"] == "INVALID_DATA"
    assert rep_zw_ref["clinic_unlock_allowed"] is False

    with pytest.raises(CatalogError):
        CatalogItem("M", "S", "\u200b", 4.0, 10.0, "standard", "P")


# ===========================================================================
# P1-7: Transitive strict weak ordering in catalog_select (no permutation flip)
# ===========================================================================

def test_p1_7_bsr_euclid_strict_weak_ordering_permutation_invariant() -> None:
    h = 2.0 ** -14  # 6.1035e-5 < old _SORT_EPS_MM (1e-4), 2*h > 1e-4
    left = CatalogItem("M", "S", "L", 6.0 - h, 6.0, "standard", "P")
    mid = CatalogItem("M", "S", "M", 6.0, 6.0 + 1.5 * h, "standard", "P")
    right = CatalogItem("M", "S", "R", 6.0 + h, 6.0, "standard", "P")

    expected = ["L", "R", "M"]
    for perm in itertools.permutations([left, mid, right]):
        ranked = select_catalog_refs(perm, 6.0, 6.0)
        assert [m.ref for m in ranked] == expected
        assert ranked[0].score == pytest.approx(h / 6.0)
        assert ranked[1].score == pytest.approx(h / 6.0)


# ===========================================================================
# P1-8: Reject non-implant components in ParametricImplantSpec.from_entry & mesh
# ===========================================================================

@pytest.mark.parametrize("bad_comp", ["fixation_pin", "pin", "sleeve", "scanbody", "", True, 123])
def test_p1_8_reject_non_implant_components_in_from_entry_and_mesh(bad_comp: object) -> None:
    bad_dict = {"component": bad_comp, "diameter_mm": 4.0, "length_mm": 10.0}
    bad_ns = SimpleNamespace(component=bad_comp, diameter_mm=4.0, length_mm=10.0)
    for bad_entry in (bad_dict, bad_ns):
        with pytest.raises(CatalogSelectError):
            ParametricImplantSpec.from_entry(bad_entry)
        with pytest.raises(CatalogSelectError):
            build_parametric_implant_mesh(bad_entry)

    # Valid explicit component="implant" succeeds cleanly.
    ok_mesh = build_parametric_implant_mesh({"component": "implant", "diameter_mm": 4.0, "length_mm": 10.0})
    assert ok_mesh.is_watertight is True
    assert ok_mesh.euler_characteristic == 2


# ===========================================================================
# P2-3 & P2-4: 1e999 in _read_json, OverflowError on 10**310, blank/invisible refs
# ===========================================================================

def test_p2_3_read_json_rejects_overflowing_float_literal_1e999(tmp_path: Path) -> None:
    raw_json = (
        '{"units": "mm", "scale": 1e999, "items": [{'
        '"manufacturer": "M", "model": "S", "ref": "R1", '
        '"diameter_mm": 4.0, "length_mm": 10.0, "kind": "standard", "platform": "P"}]}'
    )
    path = tmp_path / "overflow_meta.json"
    path.write_text(raw_json, encoding="utf-8")
    with pytest.raises(CatalogError):
        load_catalog_metadata(path)
    with pytest.raises(CatalogError):
        load_catalog(path)


def test_p2_4_overflow_int_and_blank_invisible_refs_raise_catalog_select_error() -> None:
    item = CatalogItem("M", "S", "R1", 4.0, 10.0, "standard", "P")

    # Huge integer target or tolerance raises CatalogSelectError (never raw OverflowError).
    with pytest.raises(CatalogSelectError):
        select_catalog_refs([item], 10 ** 310, 10.0)
    with pytest.raises(CatalogSelectError):
        select_catalog_refs([item], 4.0, 10 ** 310)
    with pytest.raises(CatalogSelectError):
        select_catalog_refs(
            [item],
            4.0,
            10.0,
            method="ivn_maxscore",
            rel_tol_d=10 ** 310,
            rel_tol_l=0.1,
            allow_wider=True,
            allow_longer=True,
        )

    # Blank / invisible refs rejected in select_catalog_refs (both methods) & ParametricImplantSpec.
    for bad_ref in ("", "   ", "\t\n", "\u200b", "REF\u200b1", "REF\x001"):
        fake = SimpleNamespace(ref=bad_ref, diameter_mm=4.0, length_mm=10.0)
        with pytest.raises(CatalogSelectError):
            select_catalog_refs([fake], 4.0, 10.0)
        with pytest.raises(CatalogSelectError):
            select_catalog_refs(
                [fake],
                4.0,
                10.0,
                method="ivn_maxscore",
                rel_tol_d=0.1,
                rel_tol_l=0.1,
                allow_wider=True,
                allow_longer=True,
            )
        with pytest.raises(CatalogSelectError):
            ParametricImplantSpec(4.0, 3.2, 10.0, catalog_ref=bad_ref)


def test_worktree_import_isolation_for_v2_139() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    assert Path(cat_mod.__file__).resolve().is_relative_to(repo_root)
    assert Path(sel_mod.__file__).resolve().is_relative_to(repo_root)


# ===========================================================================
# R2 (AUDIT-V2139): P1-1R compact/ZWSP Vietnamese + DICOM workflow PHI &
#                   P3-1R sub-ULP float64 apical_dome_height_mm parity
# ===========================================================================

@pytest.mark.parametrize(
    "bad_key",
    [
        "họ\u200btên",
        "ngày\u200bsinh",
        "địa\u200bchỉ",
        "bệnh\u200bnhân",
        "số\u200bđiện\u200bthoại",
        "họtên",
        "ngàysinh",
        "địachỉ",
        "bệnhnhân",
        "sốđiệnthoại",
        "RequestedProcedureID",
        "AdmissionID",
    ],
)
def test_r2_p1_1r_compact_zwsp_vietnamese_and_dicom_workflow_phi_keys_block_l6(
    tmp_path: Path, bad_key: str
) -> None:
    secret_val = "Nguyen Van A"
    findings = scan_catalog_phi({bad_key: secret_val})
    assert findings, f"scan_catalog_phi missed key {bad_key!r}"
    encoded_f = json.dumps(findings, ensure_ascii=False)
    assert bad_key not in encoded_f
    assert secret_val not in encoded_f

    cat, kit = _valid_commercial_bundle()
    cat[bad_key] = secret_val
    rep = _run_bundle(tmp_path, cat, kit, tag="r2_phi_key")
    assert rep["status"] == "INVALID_DATA"
    assert rep["clinic_unlock_allowed"] is False
    assert rep["phi_detected"] is True
    encoded_rep = json.dumps(rep, ensure_ascii=False)
    assert bad_key not in encoded_rep
    assert secret_val not in encoded_rep


@pytest.mark.parametrize(
    "bad_note,secrets",
    [
        ("họ_tên: Nguyen Van A", ("họ_tên", "Nguyen Van A")),
        ("PatientBirthDate=19900101", ("PatientBirthDate", "19900101")),
        ("AccessionNumber=ACC-1", ("AccessionNumber", "ACC-1")),
        ("RequestedProcedureID=RP-99", ("RequestedProcedureID", "RP-99")),
        ("AdmissionID=ADM-77", ("AdmissionID", "ADM-77")),
        ("họ\u200btên: Tran Thi B", ("Tran Thi B",)),
    ],
)
def test_r2_p1_1r_underscored_vn_and_dicom_tag_values_block_l6_zero_echo(
    tmp_path: Path, bad_note: str, secrets: tuple[str, ...]
) -> None:
    findings = scan_catalog_phi({"source_note": bad_note})
    assert findings, f"scan_catalog_phi missed value {bad_note!r}"
    encoded_f = json.dumps(findings, ensure_ascii=False)
    for secret in secrets:
        assert secret not in encoded_f

    cat, kit = _valid_commercial_bundle()
    cat["source_note"] = bad_note
    rep = _run_bundle(tmp_path, cat, kit, tag="r2_phi_val")
    assert rep["status"] == "INVALID_DATA"
    assert rep["clinic_unlock_allowed"] is False
    assert rep["phi_detected"] is True
    encoded_rep = json.dumps(rep, ensure_ascii=False)
    for secret in secrets:
        assert secret not in encoded_rep


def test_r2_p1_1r_clean_vietnamese_dental_labels_stay_phi_free(tmp_path: Path) -> None:
    clean_payload = {
        "ghi_chu": "Tài liệu kỹ thuật hãng trụ implant vùng răng hàm dưới, không chứa thông tin cá nhân.",
        "mo_ta_hinh_hoc": "Trụ thuôn ren ngoài, đường kính 4.0 mm, chiều dài 10.0 mm, bề mặt xử lý nhám.",
        "tham_chieu_nguon": "IFU-2026-REV3; mã kiểm tra REF-4010; lô LOT-2026A",
        "duong_kinh_mm": 4.0,
        "chieu_dai_mm": 10.0,
        "vi_tri_rang": "R46",
    }
    assert scan_catalog_phi(clean_payload) == []

    cat, kit = _valid_commercial_bundle()
    cat["source_note"] = "Tài liệu kỹ thuật hãng trụ răng hàm dưới IFU-2026 (không chứa dữ liệu bệnh nhân)."
    rep = _run_bundle(tmp_path, cat, kit, tag="r2_clean_vn")
    assert rep["status"] == "READY_FOR_L6"
    assert rep["clinic_unlock_allowed"] is True
    assert rep["phi_detected"] is False


def test_r2_p3_1r_sub_ulp_apical_dome_height_blocked_in_l6_and_matches_from_entry(
    tmp_path: Path,
) -> None:
    cat, kit = _valid_commercial_bundle()
    cat["items"][0]["apical_dome_height_mm"] = 1e-18
    with pytest.raises(CatalogSelectError):
        ParametricImplantSpec.from_entry(cat["items"][0])

    rep = _run_bundle(tmp_path, cat, kit, tag="r2_sub_ulp_dome")
    assert rep["status"] == "INVALID_DATA"
    assert rep["clinic_unlock_allowed"] is False
    assert "INVALID_APICAL_DOME_HEIGHT" in rep["summary"]["error_codes"]

    # Control: flat apex (0.0) and normal positive dome (0.5) both unlock L6 and build ParametricImplantSpec.
    for ok_dome in (0.0, 0.5):
        cat_ok, kit_ok = _valid_commercial_bundle()
        cat_ok["items"][0]["apical_dome_height_mm"] = ok_dome
        spec = ParametricImplantSpec.from_entry(cat_ok["items"][0])
        assert spec.apical_dome_height_mm == ok_dome
        rep_ok = _run_bundle(tmp_path, cat_ok, kit_ok, tag=f"r2_ok_dome_{ok_dome}")
        assert rep_ok["status"] == "READY_FOR_L6"
        assert rep_ok["clinic_unlock_allowed"] is True
