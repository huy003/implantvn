"""WP V2-81: Commercial catalog template/validator (BSP-M5-01), AUDIT-V216 P2-1 atomic dual-file
rollback hardening, and 1-command 35/35 L6 Data Readiness Harness tests.

All fixture values are 100% synthetic/disposable — zero real manufacturer specifications and
zero patient PHI.
"""
from __future__ import annotations

from copy import deepcopy
import errno
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SLICER_PKG = REPO_ROOT / "slicer" / "ImplantVN"
for _p in (str(SLICER_PKG), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ImplantVNLib  # noqa: E402
from ImplantVNLib.logic import real_unlock  # noqa: E402
import ivn  # noqa: E402
from ivn import catalog as cat_mod  # noqa: E402
from ivn import real_setup as setup  # noqa: E402
from ivn.geom import phantom_bite, phantom_sinus  # noqa: E402
from ivn.geom.phantom import voxel_world  # noqa: E402
from scripts import check_l6_data_readiness as harness  # noqa: E402
from tests.margin_line_meshes import revolve  # noqa: E402


# ---------------------------------------------------------------------------
# Disposable synthetic fixtures (zero real vendor data, zero PHI)
# ---------------------------------------------------------------------------

def _valid_commercial_catalog_and_kit() -> tuple[dict, dict]:
    cat = {
        "units": "mm",
        "catalog_version": "2026.12-test-1",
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
            },
            {
                "id": "PIN-ID-20",
                "component": "pin",
                "ref": "FIX-PIN-20",
                "diameter_mm": 2.0,
                "length_mm": 14.0,
                "handle_length_mm": 2.0,
            },
        ],
    }
    # Total nominal + tip = length(10) + offset(5) + height(4) + lip(0.8) + tip(0.7) = 20.5 mm.
    # Working length = 22.0 mm -> collar_height_mm = 1.5 mm.
    kit = {
        "units": "mm",
        "catalog_version": "2026.12-test-1",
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


def _valid_unlock_payload(tip_mm: float = 0.7) -> dict:
    overrides = {
        "registration.min_icp_fitness": 0.5,
        "registration.min_landmark_pairs": 4,
        "registration.min_landmark_spread_ratio": 0.12,
        "registration.max_scale_deviation": 0.05,
        "registration.min_reference_teeth": 3,
        "sinus.air_threshold": -450.0,
        "sinus.bone_threshold": 50.0,
        "safety.drill_tip_length_mm": tip_mm,
        "decision.bone_containment_ratio_min": 0.85,
    }
    return {
        "preset_source": setup.APPROVED_SOURCE,
        "thresholds": [
            {
                "key": key,
                "approved_value": overrides.get(key, 1.0),
                "approved_at": "2026-12-16T09:00:00Z",
                "approved_by": "BAC-SI-TAI-MAY",
            }
            for key in real_unlock.KNOWN_KEYS
        ],
    }


def _write_json(path: Path, payload: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _make_scanbody_mesh(order_k: int = 3) -> tuple[np.ndarray, np.ndarray]:
    n_seg = 6 * order_k
    n_rings = 8
    zs = np.linspace(0.0, 9.5, n_rings)
    verts = []
    for iz, z in enumerate(zs):
        taper = 4.3 - 1.8 * (z / 9.5)
        z_mod = 1.0 + (0.19 if iz % 2 == 1 else -0.11)
        for it in range(n_seg):
            ang = 2.0 * math.pi * it / float(n_seg)
            lobe = (
                1.0
                + 0.33 * math.cos(order_k * ang)
                + 0.13 * math.sin(order_k * ang)
                + 0.34 * math.cos(ang)
                - 0.11 * math.sin(2.0 * ang)
            )
            r = taper * z_mod * lobe
            verts.append([r * math.cos(ang), r * math.sin(ang), z])
    c_bot = len(verts)
    verts.append([0.0, 0.0, 0.0])
    c_top = len(verts)
    verts.append([0.0, 0.0, 9.5])
    faces = []
    for it in range(n_seg):
        it2 = (it + 1) % n_seg
        faces.append([c_bot, it2, it])
        top_off = (n_rings - 1) * n_seg
        faces.append([c_top, top_off + it, top_off + it2])
    for iz in range(n_rings - 1):
        r0 = iz * n_seg
        r1 = (iz + 1) * n_seg
        for it in range(n_seg):
            it2 = (it + 1) % n_seg
            faces.append([r0 + it, r0 + it2, r1 + it2])
            faces.append([r0 + it, r1 + it2, r1 + it])
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def _make_prepared_tooth_mesh_and_margin() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smooth closed prepared-tooth ovoid die mesh + 12 closed margin control points."""
    u = np.linspace(-math.pi / 2.0, math.pi / 2.0, 41)
    prof = [(3.0 * math.cos(t), 3.0 + 3.0 * math.sin(t)) for t in u]
    prof[0] = (0.0, 0.0)
    prof[-1] = (0.0, 6.0)
    verts, faces = revolve(np.array(prof, dtype=np.float64), 48)
    ring_ids = np.nonzero(np.abs(verts[:, 2] - 3.0) < 1e-6)[0]
    ring_ids = ring_ids[np.argsort(np.arctan2(verts[ring_ids, 1], verts[ring_ids, 0]))]
    ctrl_ids = ring_ids[::4]  # 12 evenly spaced closed margin control points
    return verts, faces, verts[ctrl_ids]


def _make_synthetic_sinus_case(
    out_dir: Path,
    *,
    touch_fov: bool = False,
    with_manual_rbh: bool = True,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    spacing = (0.5, 0.5, 0.5)
    aff, shape = phantom_sinus.make_grid((1, 0, 0), (0, 1, 0), spacing)
    x, y, z = voxel_world(aff, shape)
    bone_mask = phantom_sinus.bone_fn(x, y, z)
    air_mask = phantom_sinus.air_fn(x, y, z, mucosa_thickness_mm=1.0)
    if touch_fov:
        # Force sinus cavity to touch the superior FOV face -> must trigger fail-closed rejection.
        air_mask = air_mask.copy()
        air_mask[-1, :, :] = True
    vol_data = np.full(shape, phantom_sinus.BACKGROUND_VALUE, dtype=np.float32)
    vol_data[bone_mask] = phantom_sinus.BONE_VALUE
    vol_data[phantom_sinus.mucosa_fn(x, y, z, 1.0)] = phantom_sinus.MUCOSA_VALUE
    vol_data[air_mask] = phantom_sinus.AIR_VALUE
    np.savez_compressed(
        str(out_dir / "volume.npz"),
        data=vol_data,
        affine=aff,
        bone_mask=bone_mask,
        sinus_mask=air_mask,
    )
    manifest: dict = {
        "volume_file": "volume.npz",
        "site_lps": list(phantom_sinus.SITE_LPS),
        "axis_lps": list(phantom_sinus.AXIS_LPS),
        "elevation_height_mm": 4.0,
        "lift_radius_mm": 3.5,
        "approach": "crestal",
        "shape": "dome",
        "error_budget_mm": 0.5,
        "supersample": 3,
        "ridge_graft": {
            "implant_diameter_mm": 4.0,
            "implant_length_mm": 8.0,
            "platform_lps": [5.5, 0.0, 5.0],
            "axis_lps": [0.0, 0.0, 1.0],
            "direction_lps": [12.0, 0.0, 5.0],
            "height_mm": 3.0,
            "thickness_mm": 3.0,
            "angle_deg": 90.0,
        },
    }
    if with_manual_rbh:
        manifest["manual_rbh_mm"] = 5.0
        manifest["rbh_confirmed_by"] = "BAC-SI-TAI-MAY"
    _write_json(out_dir / "sinus_case.json", manifest)
    return out_dir


# ===========================================================================
# 1. Worktree import isolation
# ===========================================================================

def test_worktree_import_isolation() -> None:
    assert Path(ivn.__file__).resolve().parents[1] == REPO_ROOT
    assert Path(ImplantVNLib.__file__).resolve().parents[3] == REPO_ROOT
    assert setup.validate_commercial_catalog_bundle is cat_mod.validate_commercial_catalog_bundle
    assert setup.generate_commercial_catalog_template is cat_mod.generate_commercial_catalog_template


# ===========================================================================
# 2. Commercial template generation & roundtrip validation (BSP-M5-01)
# ===========================================================================

def test_generate_template_no_real_brands_and_blocks_clinic_unlock(tmp_path: Path) -> None:
    created = cat_mod.generate_commercial_catalog_template(tmp_path)
    cat_tpl = created["catalog_template"]
    kit_tpl = created["kit_template"]
    assert cat_tpl.is_file() and kit_tpl.is_file()

    # Refuses overwrite by default; succeeds when overwrite=True.
    with pytest.raises(cat_mod.CatalogError):
        cat_mod.generate_commercial_catalog_template(tmp_path)
    cat_mod.generate_commercial_catalog_template(tmp_path, overwrite=True)

    # Zero fabricated real manufacturer names; explicit placeholder/unverified labels present.
    combined_text = (cat_tpl.read_text(encoding="utf-8") + kit_tpl.read_text(encoding="utf-8")).casefold()
    for real_brand in ("osstem", "dentium", "straumann", "nobel", "neodent", "megagen", "camlog"):
        assert real_brand not in combined_text
    assert cat_mod.COMMERCIAL_TEMPLATE_PLACEHOLDER_LABEL.casefold() in combined_text
    assert cat_mod.COMMERCIAL_UNVERIFIED_LABEL.casefold() in combined_text

    # Unmodified template is strictly blocked from clinic unlock and L6 readiness.
    report = cat_mod.validate_commercial_catalog_bundle(cat_tpl, kit_tpl)
    assert report["valid"] is False
    assert report["clinic_unlock_allowed"] is False
    assert report["is_placeholder"] is True
    assert report["phi_detected"] is False
    assert report["status"] == "PLACEHOLDER_ONLY"
    assert "PLACEHOLDER_NOT_ALLOWED" in report["summary"]["error_codes"]

    # Roundtrip JSON serializability check.
    encoded = json.dumps(report, ensure_ascii=False)
    assert str(tmp_path) not in encoded


def test_commercial_catalog_roundtrip_split_and_combined(tmp_path: Path) -> None:
    cat, kit = _valid_commercial_catalog_and_kit()

    # Split mode (catalog + separate kit)
    cat_file = _write_json(tmp_path / "dr_secret_folder" / "catalog.json", cat)
    kit_file = _write_json(tmp_path / "dr_secret_folder" / "kit.json", kit)
    rep_split = cat_mod.validate_commercial_catalog_bundle(cat_file, kit_file)
    assert rep_split["valid"] is True
    assert rep_split["status"] == "READY_FOR_L6"
    assert rep_split["clinic_unlock_allowed"] is True
    assert rep_split["is_placeholder"] is False
    assert rep_split["phi_detected"] is False
    assert rep_split["bundle_mode"] == "split"
    assert rep_split["summary"]["implant_count"] == 1
    assert rep_split["summary"]["sleeve_count"] == 1
    assert rep_split["summary"]["drill_protocol_count"] == 1
    assert rep_split["summary"]["drill_step_count"] == 3
    assert "dr_secret_folder" not in json.dumps(rep_split, ensure_ascii=False)

    # Combined mode (kit embedded inside catalog.drill_kit) + real_setup.validate_catalog compatibility
    combined = deepcopy(cat)
    combined["drill_kit"] = deepcopy(kit)
    comb_file = _write_json(tmp_path / "combined.json", combined)
    rep_comb = cat_mod.validate_commercial_catalog_bundle(comb_file)
    assert rep_comb["valid"] is True
    assert rep_comb["status"] == "READY_FOR_L6"
    assert rep_comb["bundle_mode"] == "combined"

    # Also accepted by real_setup.validate_catalog!
    validated = setup.validate_catalog(combined)
    assert validated["catalog_version"] == cat["catalog_version"]


@pytest.mark.parametrize(
    "mutator",
    [
        lambda c, k: c.update({"template_status": cat_mod.COMMERCIAL_TEMPLATE_PLACEHOLDER_LABEL}),
        lambda c, k: c.update({"verification_status": cat_mod.COMMERCIAL_UNVERIFIED_LABEL}),
        lambda c, k: c.update({"not_real_clinical_products": True}),
        lambda c, k: c.update({"is_template": True}),
        lambda c, k: c.update({"source_note": "PLACEHOLDER brochure"}),
        lambda c, k: k.update({"source_note": "SYNTHETIC_KIT"}),
    ],
)
def test_filled_bundle_still_blocked_if_placeholder_marker_remains(tmp_path: Path, mutator) -> None:
    cat, kit = _valid_commercial_catalog_and_kit()
    mutator(cat, kit)
    rep = cat_mod.validate_commercial_catalog_bundle(
        _write_json(tmp_path / "c.json", cat),
        _write_json(tmp_path / "k.json", kit),
    )
    assert rep["valid"] is False
    assert rep["clinic_unlock_allowed"] is False
    assert rep["is_placeholder"] is True
    assert "PLACEHOLDER_NOT_ALLOWED" in rep["summary"]["error_codes"]

    combined = deepcopy(cat)
    combined["drill_kit"] = deepcopy(kit)
    with pytest.raises(setup.SetupError):
        setup.validate_catalog(combined)


def test_missing_files_report_missing_data_without_path_echo(tmp_path: Path) -> None:
    rep_none = cat_mod.validate_commercial_catalog_bundle(None)
    assert rep_none["status"] == "MISSING_DATA" and rep_none["valid"] is False

    secret_missing = tmp_path / "patient_secret_dir" / "absent.json"
    rep_absent = cat_mod.validate_commercial_catalog_bundle(secret_missing)
    assert rep_absent["status"] == "MISSING_DATA"
    assert "CATALOG_FILE_NOT_FOUND" in rep_absent["summary"]["error_codes"]
    assert "patient_secret_dir" not in json.dumps(rep_absent, ensure_ascii=False)


# ===========================================================================
# 3. Physical, JSON strictness, and 0-echo PHI adversarial rejections
# ===========================================================================

def test_duplicate_json_key_and_non_finite_json_rejected(tmp_path: Path) -> None:
    dup_path = tmp_path / "dup.json"
    dup_path.write_text('{"units": "mm", "units": "mm", "items": []}', encoding="utf-8")
    rep_dup = cat_mod.validate_commercial_catalog_bundle(dup_path)
    assert rep_dup["valid"] is False
    assert "DUPLICATE_JSON_KEY" in rep_dup["summary"]["error_codes"]

    for raw_tok in ("NaN", "Infinity", "-Infinity", "1e999"):
        nf_path = tmp_path / f"nf_{raw_tok.replace('-', 'neg')}.json"
        nf_path.write_text('{"units": "mm", "diameter_mm": ' + raw_tok + "}", encoding="utf-8")
        rep_nf = cat_mod.validate_commercial_catalog_bundle(nf_path)
        assert rep_nf["valid"] is False
        assert "NON_FINITE_NUMBER" in rep_nf["summary"]["error_codes"]


@pytest.mark.parametrize(
    "mutator,expected_code",
    [
        # bool / overflow / negative / inverted dimensions
        (lambda c, k: c["items"][0].update({"diameter_mm": True}), "INVALID_TYPE_BOOL"),
        (lambda c, k: c["items"][0].update({"length_mm": False}), "INVALID_TYPE_BOOL"),
        (lambda c, k: c["items"][0].update({"diameter_mm": 10**400}), "NUMBER_OVERFLOW"),
        (lambda c, k: c["items"][0].update({"diameter_mm": -4.0}), "INVALID_IMPLANT_DIAMETER"),
        (lambda c, k: c["items"][0].update({"length_mm": 0.0}), "INVALID_IMPLANT_LENGTH"),
        (lambda c, k: c["items"][0].update({"apex_diameter_mm": 4.5}), "IMPLANT_APEX_EXCEEDS_DIAMETER"),
        # Sleeve inner >= outer, thin wall, seat < outer, negative collar
        (lambda c, k: c["components"][0].update({"inner_diameter_mm": 6.0, "outer_diameter_mm": 6.0}), "SLEEVE_INNER_GE_OUTER"),
        (lambda c, k: c["components"][0].update({"inner_diameter_mm": 6.2, "outer_diameter_mm": 6.0}), "SLEEVE_INNER_GE_OUTER"),
        (lambda c, k: c["components"][0].update({"inner_diameter_mm": 5.4, "outer_diameter_mm": 6.0, "min_wall_mm": 0.4}), "SLEEVE_WALL_TOO_THIN"),
        (lambda c, k: c["components"][0].update({"inner_diameter_mm": 5.7, "outer_diameter_mm": 6.0, "min_wall_mm": None}), "SLEEVE_WALL_TOO_THIN"),
        (lambda c, k: c["components"][0].update({"seat_diameter_mm": 5.5}), "INVALID_SEAT_DIAMETER"),
        (lambda c, k: c["components"][0].update({"collar_height_mm": -0.2}), "INVALID_COLLAR_HEIGHT"),
        # Duplicate ref / id / sleeve alias collision
        (lambda c, k: c["items"].append(dict(c["items"][0], id="IMP-ID-2")), "DUPLICATE_REF"),
        (lambda c, k: c["items"].append(dict(c["items"][0], ref="FIX-IMP-4012")), "DUPLICATE_ID"),
        (lambda c, k: c["components"].append(dict(c["components"][0], id="SLV-ID-2", component="drill_sleeve")), "DUPLICATE_REF"),
        # Drill stop thin wall
        (lambda c, k: k["drill_stop"].update({"inner_diameter_mm": 5.4, "outer_diameter_mm": 6.2, "min_wall_mm": 0.5}), "DRILL_STOP_WALL_TOO_THIN"),
        # Drill protocol violations
        (lambda c, k: k["drill_protocol"][0]["steps"][1].update({"diameter_mm": 2.0}), "DRILL_PROTOCOL_NON_INCREASING_DIAMETER"),
        (lambda c, k: k["drill_protocol"][0]["steps"][2].update({"diameter_mm": 2.5}), "DRILL_PROTOCOL_NON_INCREASING_DIAMETER"),
        (lambda c, k: k["drill_protocol"][0]["steps"][2].update({"diameter_mm": 4.2}), "DRILL_EXCEEDS_IMPLANT_DIAMETER"),
        (lambda c, k: k["drill_protocol"][0]["steps"][2].update({"diameter_mm": 5.0}), "DRILL_EXCEEDS_SLEEVE_BORE"),
        (lambda c, k: k["drill_protocol"][0]["steps"][0].update({"step_index": 2}), "DRILL_PROTOCOL_BAD_STEP_ORDER"),
        (lambda c, k: k["drill_protocol"][0]["steps"][0].update({"role": "final"}), "DRILL_PROTOCOL_BAD_ROLE_ORDER"),
        (lambda c, k: k["drill_protocol"][0]["steps"][0].update({"working_length_mm": 24.0}), "DRILL_LENGTH_NOT_IN_KIT"),
        (lambda c, k: (k.update({"available_drill_lengths_mm": [18.0, 22.0]}), k["drill_protocol"][0]["steps"][0].update({"working_length_mm": 18.0})), "DRILL_WORKING_LENGTH_INSUFFICIENT"),
        (lambda c, k: k["drill_protocol"][0]["steps"][0].update({"collar_height_mm": 3.0}), "DRILL_COLLAR_HEIGHT_MISMATCH"),
        (lambda c, k: k["drill_protocol"][0].update({"sleeve_ref": "UNKNOWN-SLV"}), "PROTOCOL_REF_NOT_FOUND"),
    ],
)
def test_physical_and_protocol_invariants_fail_closed(tmp_path: Path, mutator, expected_code: str) -> None:
    cat, kit = _valid_commercial_catalog_and_kit()
    mutator(cat, kit)
    rep = cat_mod.validate_commercial_catalog_bundle(
        _write_json(tmp_path / "c.json", cat),
        _write_json(tmp_path / "k.json", kit),
    )
    assert rep["valid"] is False
    assert rep["clinic_unlock_allowed"] is False
    assert expected_code in rep["summary"]["error_codes"]


def test_exact_decimal_sleeve_wall_boundary(tmp_path: Path) -> None:
    cat, kit = _valid_commercial_catalog_and_kit()
    # Exact boundary: (5.8 - 5.0) / 2 = 0.4 == min_wall_mm -> MUST pass without float rounding FP!
    cat["components"][0].update({"inner_diameter_mm": 5.0, "outer_diameter_mm": 5.8, "min_wall_mm": 0.4})
    rep_ok = cat_mod.validate_commercial_catalog_bundle(
        _write_json(tmp_path / "c_ok.json", cat),
        _write_json(tmp_path / "k_ok.json", kit),
    )
    assert rep_ok["valid"] is True

    # Just below boundary -> MUST fail!
    cat["components"][0]["min_wall_mm"] = 0.4001
    rep_bad = cat_mod.validate_commercial_catalog_bundle(
        _write_json(tmp_path / "c_bad.json", cat),
        _write_json(tmp_path / "k_bad.json", kit),
    )
    assert rep_bad["valid"] is False
    assert "SLEEVE_WALL_TOO_THIN" in rep_bad["summary"]["error_codes"]


@pytest.mark.parametrize(
    "mutator,expected_code,secret_token",
    [
        (lambda c, k: c.update({"patient_name": "Nguyen Van Secret"}), "PHI_PATIENT_NAME", "Nguyen Van Secret"),
        (lambda c, k: c.update({"source_note": "Bệnh nhân: Tran Thi Hidden"}), "PHI_PATIENT_NAME", "Tran Thi Hidden"),
        (lambda c, k: c.update({"source_note": "Call 0912 345 678 for kit"}), "PHI_PHONE", "0912 345 678"),
        (lambda c, k: k["handpiece"].update({"source": "+84909888777"}), "PHI_PHONE", "+84909888777"),
        (lambda c, k: c.update({"source_note": "ID 079099123456"}), "PHI_NATIONAL_ID", "079099123456"),
        (lambda c, k: c.update({"extra_num": 79099123456}), "PHI_NATIONAL_ID", "79099123456"),
        (lambda c, k: c.update({"source_note": "Contact clinic.secret@hospital.vn"}), "PHI_EMAIL", "clinic.secret@hospital.vn"),
        (lambda c, k: c.update({"source_note": "/" + "Users" + "/dr_hidden/Desktop/kit.pdf"}), "PHI_USER_PATH", "dr_hidden"),
        (lambda c, k: k.update({"_note": "C:" + "\\Users\\DrWinHidden\\brochure.pdf"}), "PHI_USER_PATH", "DrWinHidden"),
        (lambda c, k: c.update({"_note": "~" + "/private_clinic/ifu.pdf"}), "PHI_USER_PATH", "private_clinic"),
    ],
)
def test_phi_and_user_paths_blocked_with_zero_echo(
    tmp_path: Path, mutator, expected_code: str, secret_token: str
) -> None:
    cat, kit = _valid_commercial_catalog_and_kit()
    mutator(cat, kit)
    rep = cat_mod.validate_commercial_catalog_bundle(
        _write_json(tmp_path / "c.json", cat),
        _write_json(tmp_path / "k.json", kit),
    )
    assert rep["valid"] is False
    assert rep["clinic_unlock_allowed"] is False
    assert rep["phi_detected"] is True
    assert expected_code in rep["summary"]["error_codes"]
    raw_json = json.dumps(rep, ensure_ascii=False)
    assert secret_token not in raw_json
    assert "patient_name" not in raw_json

    # real_setup.validate_catalog also blocks PHI without echoing it!
    combined = deepcopy(cat)
    combined["drill_kit"] = deepcopy(kit)
    with pytest.raises(setup.SetupError) as exc_info:
        setup.validate_catalog(combined)
    assert secret_token not in str(exc_info.value)


# ===========================================================================
# 4. AUDIT-V216 P2-1: real_setup.install() atomic dual-file rollback
# ===========================================================================

@pytest.mark.parametrize("error_kind", ["permission", "enospc", "stage_fail"])
def test_real_setup_install_atomic_rollback_preserves_old_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error_kind: str
) -> None:
    cat_v1, kit_v1 = _valid_commercial_catalog_and_kit()
    cat_v1["drill_kit"] = kit_v1
    unlock_v1 = _valid_unlock_payload(tip_mm=0.7)

    cat_file = tmp_path / "local" / "real_catalog.local.json"
    unlock_file = tmp_path / "local" / "real_case_unlock.local.json"
    setup.install(catalog=cat_v1, unlock=unlock_v1, catalog_file=cat_file, unlock_file=unlock_file)

    orig_cat_bytes = cat_file.read_bytes()
    orig_unlock_bytes = unlock_file.read_bytes()

    cat_v2 = deepcopy(cat_v1)
    cat_v2["catalog_version"] = "2026.12-test-2"
    cat_v2["drill_kit"]["catalog_version"] = "2026.12-test-2"
    cat_v2["drill_kit"]["drill_tip_length_mm"] = 0.8
    # Keep working length & collar consistent for v2
    for st in cat_v2["drill_kit"]["drill_protocol"][0]["steps"]:
        st["collar_height_mm"] = 1.4
    unlock_v2 = _valid_unlock_payload(tip_mm=0.8)

    if error_kind == "stage_fail":
        orig_stage = setup._stage
        stage_count = 0

        def fail_second_stage(path: Path, payload: bytes, suffix: str = ".tmp") -> Path:
            nonlocal stage_count
            stage_count += 1
            if stage_count == 2:
                raise OSError(errno.ENOSPC, "No space left on device")
            return orig_stage(path, payload, suffix)

        monkeypatch.setattr(setup, "_stage", fail_second_stage)
    else:
        orig_replace = setup.atomic_replace_with_retry

        def fail_second_replace(src, dst, **kwargs):
            if Path(dst) == unlock_file:
                if error_kind == "permission":
                    raise PermissionError("access denied on unlock")
                raise OSError(errno.ENOSPC, "disk full on unlock")
            return orig_replace(src, dst, **kwargs)

        monkeypatch.setattr(setup, "atomic_replace_with_retry", fail_second_replace)

    with pytest.raises(OSError):
        setup.install(catalog=cat_v2, unlock=unlock_v2, catalog_file=cat_file, unlock_file=unlock_file)

    # 100% original bytes preserved on BOTH files and 0 leftover temp/backup files!
    assert cat_file.read_bytes() == orig_cat_bytes
    assert unlock_file.read_bytes() == orig_unlock_bytes
    assert sorted(p.name for p in cat_file.parent.iterdir()) == [
        "real_case_unlock.local.json",
        "real_catalog.local.json",
    ]


def test_real_setup_install_rollback_deletes_new_first_file_on_second_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cat, kit = _valid_commercial_catalog_and_kit()
    cat["drill_kit"] = kit
    unlock = _valid_unlock_payload(tip_mm=0.7)
    cat_file = tmp_path / "fresh" / "real_catalog.local.json"
    unlock_file = tmp_path / "fresh" / "real_case_unlock.local.json"

    orig_replace = setup.atomic_replace_with_retry

    def fail_unlock(src, dst, **kwargs):
        if Path(dst) == unlock_file:
            raise OSError("unlock write failed")
        return orig_replace(src, dst, **kwargs)

    monkeypatch.setattr(setup, "atomic_replace_with_retry", fail_unlock)
    with pytest.raises(OSError, match="unlock write failed"):
        setup.install(catalog=cat, unlock=unlock, catalog_file=cat_file, unlock_file=unlock_file)

    assert not cat_file.exists()
    assert not unlock_file.exists()
    assert list(cat_file.parent.iterdir()) == []


def test_write_files_rollback_continues_earlier_files_when_one_restore_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    f1 = tmp_path / "f1.json"
    f2 = tmp_path / "f2.json"
    f3 = tmp_path / "f3.json"
    f1.write_text('{"v": 1}\n', encoding="utf-8")
    f2.write_text('{"v": 2}\n', encoding="utf-8")
    f3.write_text('{"v": 3}\n', encoding="utf-8")

    orig_replace = setup.atomic_replace_with_retry

    def fail_f3_and_f2_restore(src, dst, **kwargs):
        src_p, dst_p = Path(src), Path(dst)
        if dst_p == f3 and src_p.suffix == ".tmp":
            raise OSError("f3 failed")
        if dst_p == f2 and src_p.suffix == ".bak":
            raise PermissionError("f2 restore locked")
        return orig_replace(src, dst, **kwargs)

    monkeypatch.setattr(setup, "atomic_replace_with_retry", fail_f3_and_f2_restore)
    with pytest.raises(PermissionError, match="f2 restore locked"):
        setup._write_files([(f1, {"v": 10}), (f2, {"v": 20}), (f3, {"v": 30})])

    # f1 MUST still be restored even though f2's restore failed, and f2's .bak MUST be retained!
    assert json.loads(f1.read_text(encoding="utf-8")) == {"v": 1}
    assert json.loads(f3.read_text(encoding="utf-8")) == {"v": 3}
    leftover_baks = [p for p in tmp_path.iterdir() if p.suffix == ".bak"]
    assert len(leftover_baks) == 1
    assert json.loads(leftover_baks[0].read_text(encoding="utf-8")) == {"v": 2}


# ===========================================================================
# 5. 1-command 35/35 L6 Data Readiness Harness (scripts/check_l6_data_readiness.py)
# ===========================================================================

def test_harness_cli_default_under_clean_env_reports_27_of_35_honestly() -> None:
    script = REPO_ROOT / "scripts" / "check_l6_data_readiness.py"
    clean_env = {"PATH": os.environ.get("PATH", ""), "PYTHONUTF8": "1"}
    proc = subprocess.run(
        [sys.executable, str(script), "--json"],
        cwd=str(REPO_ROOT),
        env=clean_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert data["schema"] == harness.SCHEMA_VERSION
    assert data["current_l6"] == 27
    assert data["total_features"] == 35
    assert data["current_l6_ratio"] == "27/35"
    assert data["l7_count"] == 0
    assert data["unlockable_data_groups_ready"] == 0
    assert data["unlockable_data_groups_total"] == 4
    assert data["all_data_groups_ready"] is False
    assert data["gpu_workstation_pending_ids"] == ["BSP-M3-01", "BSP-M3-03"]
    assert len(data["missing_data_items"]) == 4
    for grp in data["groups"].values():
        assert grp["status"] == "MISSING_DATA"

    # --strict returns exit 2 when data is missing.
    proc_strict = subprocess.run(
        [sys.executable, str(script), "--strict", "--json"],
        cwd=str(REPO_ROOT),
        env=clean_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )
    assert proc_strict.returncode == 2


def test_harness_cli_utf8_self_reexec_without_pythonutf8_env() -> None:
    script = REPO_ROOT / "scripts" / "check_l6_data_readiness.py"
    # Launch with env -i PATH=... (NO PYTHONUTF8 set!) to verify self-reexec sets UTF-8 mode.
    clean_env = {"PATH": os.environ.get("PATH", "")}
    proc = subprocess.run(
        [sys.executable, str(script), "--json"],
        cwd=str(REPO_ROOT),
        env=clean_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert data["utf8_mode"] is True
    assert data["current_l6_ratio"] == "27/35"


def test_harness_cli_generate_template_and_reject_placeholder_under_strict(tmp_path: Path) -> None:
    script = REPO_ROOT / "scripts" / "check_l6_data_readiness.py"
    tpl_dir = tmp_path / "sensitive_clinic_user"
    proc_gen = subprocess.run(
        [sys.executable, str(script), "--generate-catalog-template", str(tpl_dir), "--json"],
        cwd=str(REPO_ROOT),
        env={"PATH": os.environ.get("PATH", ""), "PYTHONUTF8": "1"},
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )
    assert proc_gen.returncode == 0, proc_gen.stderr
    gen_data = json.loads(proc_gen.stdout)
    assert gen_data["template_generated"] is True
    assert gen_data["clinic_unlock_allowed"] is False
    assert "sensitive_clinic_user" not in proc_gen.stdout

    # Passing unmodified placeholder templates into --catalog/--kit must be INVALID_DATA & exit 2 under --strict.
    proc_val = subprocess.run(
        [
            sys.executable,
            str(script),
            "--catalog",
            str(tpl_dir / "commercial_catalog_TEMPLATE.json"),
            "--kit",
            str(tpl_dir / "commercial_drill_kit_TEMPLATE.json"),
            "--strict",
            "--json",
        ],
        cwd=str(REPO_ROOT),
        env={"PATH": os.environ.get("PATH", ""), "PYTHONUTF8": "1"},
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )
    assert proc_val.returncode == 2
    val_data = json.loads(proc_val.stdout)
    grp_a = val_data["groups"]["A_commercial_catalog"]
    assert grp_a["status"] == "INVALID_DATA"
    assert grp_a["metrics"]["is_placeholder"] is True
    assert grp_a["metrics"]["clinic_unlock_allowed"] is False
    assert "sensitive_clinic_user" not in proc_val.stdout


def test_harness_full_4_group_synthetic_benchmark_pass_and_sinus_fov_block(tmp_path: Path) -> None:
    # Group A: valid commercial catalog + kit
    cat, kit = _valid_commercial_catalog_and_kit()
    cat_path = _write_json(tmp_path / "secret_dir_a" / "catalog.json", cat)
    kit_path = _write_json(tmp_path / "secret_dir_a" / "kit.json", kit)

    # Group B: synthetic maxillary sinus phantom + ridge graft (certified RBH, Euler=2, SI=0)
    sinus_dir = _make_synthetic_sinus_case(tmp_path / "secret_dir_b")

    # Group C: synthetic scanbody + buccal bite phantom
    bite_dir = tmp_path / "secret_dir_c"
    bite_dir.mkdir(parents=True)
    bp = phantom_bite.make_clean_bite_phantom(out_dir=None, seed=0)
    sb_v, sb_f = _make_scanbody_mesh(3)
    # Place scanbody cleanly on primary mesh as a second test fixture (bite + scanbody modes!)
    # Save bite mode (primary=lower, antagonist=upper, bite=bite_scan) cleanly!
    np.savez_compressed(
        str(bite_dir / "primary.npz"),
        vertices_lps=bp["lower_ios_vertices"],
        faces=bp["lower_ios_faces"],
    )
    np.savez_compressed(
        str(bite_dir / "antagonist.npz"),
        vertices_lps=bp["upper_ios_vertices"],
        faces=bp["upper_ios_faces"],
    )
    np.savez_compressed(
        str(bite_dir / "bite.npz"),
        vertices_lps=bp["bite_ios_vertices"],
        faces=bp["bite_ios_faces"],
    )
    _write_json(
        bite_dir / "meta.json",
        {
            "pathway": "mandible",
            "pose_ios_to_cbct": bp["gt_T_lower_to_cbct"].tolist(),
        },
    )

    # Group D: closed prepared tooth mesh + closed margin control points
    prep_dir = tmp_path / "secret_dir_d"
    prep_dir.mkdir(parents=True)
    prep_v, prep_f, margin_pts = _make_prepared_tooth_mesh_and_margin()
    prep_mesh_path = prep_dir / "prep_die.npz"
    np.savez_compressed(str(prep_mesh_path), vertices_lps=prep_v, faces=prep_f)
    margin_path = _write_json(
        prep_dir / "prep_die_margin.json",
        {"control_points_lps": margin_pts.tolist()},
    )

    # Run full 4-group CLI under env -i + --strict!
    script = REPO_ROOT / "scripts" / "check_l6_data_readiness.py"
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--catalog", str(cat_path),
            "--kit", str(kit_path),
            "--sinus-case", str(sinus_dir),
            "--bite-scanbody-dir", str(bite_dir),
            "--prep-tooth-mesh", str(prep_mesh_path),
            "--margin-points", str(margin_path),
            "--strict",
            "--json",
        ],
        cwd=str(REPO_ROOT),
        env={"PATH": os.environ.get("PATH", ""), "PYTHONUTF8": "1"},
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    report = json.loads(proc.stdout)

    # Zero sensitive directory names leaked anywhere in output.
    for secret in ("secret_dir_a", "secret_dir_b", "secret_dir_c", "secret_dir_d"):
        assert secret not in proc.stdout

    # Honest parity accounting (never fabricates L7 or overrides baseline L6).
    assert report["current_l6"] == 27
    assert report["l7_count"] == 0
    assert report["unlockable_data_groups_ready"] == 4
    assert report["all_data_groups_ready"] is True
    assert report["potential_l6_after_verified_data"] == 33
    assert report["missing_data_items"] == []

    # Group A quantitative metrics
    ga = report["groups"]["A_commercial_catalog"]
    assert ga["status"] == "READY_FOR_L6"
    assert ga["metrics"]["clinic_unlock_allowed"] is True
    assert ga["metrics"]["implant_count"] == 1
    assert ga["metrics"]["drill_step_count"] == 3

    # Group B quantitative metrics (non-UNKNOWN RBH, Euler=2, SI=0, ridge graft Euler=2, SI=0)
    gb = report["groups"]["B_sinus_lift_graft"]
    assert gb["status"] == "READY_FOR_L6"
    assert gb["metrics"]["rbh_status"] in ("CERTIFIED", "CLINICIAN_CONFIRMED")
    assert gb["metrics"]["rbh_mm"] > 4.0
    assert gb["metrics"]["ray_has_certified_bone_cell"] is True
    assert gb["metrics"]["ray_certified_bone_span_mm"] > 3.0
    assert gb["metrics"]["volume_mm3"] > 20.0
    assert gb["metrics"]["euler"] == 2
    assert gb["metrics"]["si"] == 0
    assert gb["metrics"]["ridge_graft_checked"] is True
    assert gb["metrics"]["ridge_graft_volume_mm3"] > 0.0
    assert gb["metrics"]["ridge_graft_euler"] == 2
    assert gb["metrics"]["ridge_graft_si"] == 0

    # Group C quantitative metrics (SHOT352 SE(3) + external_bite_scan_qc SE(3) & RMS)
    gc = report["groups"]["C_bite_scanbody"]
    assert gc["status"] == "READY_FOR_L6"
    assert gc["metrics"]["se3_rigid_ok"] is True
    assert gc["metrics"]["shot352_se3_max_err"] <= 1e-6
    assert gc["metrics"]["rms_mm"] is not None and gc["metrics"]["rms_mm"] < 0.25

    # Group D quantitative metrics (geodesic margin + steep surface + crown_bottom Euler=2, SI=0)
    gd = report["groups"]["D_prep_tooth_margin"]
    assert gd["status"] == "READY_FOR_L6"
    assert gd["metrics"]["margin_length_mm"] > 10.0
    assert gd["metrics"]["steep_deg"] is not None
    assert gd["metrics"]["euler"] == 2
    assert gd["metrics"]["si"] == 0
    assert gd["metrics"]["closed_manifold"] is True

    # Bonus: Scanbody-only mode for Group C also passes cleanly!
    sb_dir = tmp_path / "secret_sb"
    sb_dir.mkdir(parents=True)
    np.savez_compressed(str(sb_dir / "primary.npz"), vertices_lps=sb_v, faces=sb_f)
    np.savez_compressed(str(sb_dir / "scanbody.npz"), vertices_lps=sb_v, faces=sb_f)
    _write_json(sb_dir / "meta.json", {"pathway": "mandible", "pose_ios_to_cbct": np.eye(4).tolist()})
    gc_sb = harness.evaluate_group_c_bite_scanbody(sb_dir)
    assert gc_sb["status"] == "READY_FOR_L6"
    assert gc_sb["metrics"]["mode"] == "scanbody"
    assert gc_sb["metrics"]["se3_rigid_ok"] is True
    assert gc_sb["metrics"]["scanbody_rms_mm"] is not None and gc_sb["metrics"]["scanbody_rms_mm"] < 0.05

    # Negative Group B probes:
    # 1. Truncated sinus touching FOV border -> MUST fail closed as INVALID_DATA!
    bad_sinus = _make_synthetic_sinus_case(tmp_path / "bad_sinus", touch_fov=True)
    gb_bad = harness.evaluate_group_b_sinus(bad_sinus)
    assert gb_bad["status"] == "INVALID_DATA"
    # 2. K11h mixed-crest RBH=UNKNOWN without clinician confirmation -> MUST fail closed as INVALID_DATA!
    unconfirmed_sinus = _make_synthetic_sinus_case(tmp_path / "unconfirmed_sinus", with_manual_rbh=False)
    gb_unconf = harness.evaluate_group_b_sinus(unconfirmed_sinus)
    assert gb_unconf["status"] == "INVALID_DATA"
    assert gb_unconf["reason_code"] == "RBH_UNKNOWN"
