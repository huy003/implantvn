"""Comprehensive tests for S3-DOD8-KIT-COMPAT-MATRIX (DoD #8).

Uses strictly fictional vendor names and test dimensions — zero real manufacturer
catalog numbers and zero PHI.
"""
from __future__ import annotations

import ast
import copy
from dataclasses import FrozenInstanceError
from fractions import Fraction
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict, List, Optional

import pytest

from ivn.kit_compatibility_matrix import (
    COMPATIBILITY_REASON_CODES,
    COMPATIBILITY_REASON_VI,
    MATRIX_SCHEMA,
    CompatibilityCombo,
    KitCompatibilityError,
    KitCompatibilityMatrix,
    build_kit_compatibility_matrix,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "ivn" / "kit_compatibility_matrix.py"
VENDOR_TEMPLATE_PATH = REPO_ROOT / "config" / "catalogs" / "templates" / "vendor_bundle_TEMPLATE.json"


_C_STOP = {"inner_diameter_mm": 4.2, "outer_diameter_mm": 7.2, "min_wall_mm": 1.5, "opening_angle_deg": 120.0}


def _kit_steps(kit: Dict[str, Any]) -> List[Dict[str, Any]]:
    protocol = kit.get("drill_protocol") or []
    if protocol and "steps" in protocol[0]:
        return [step for entry in protocol for step in entry["steps"]]
    return protocol


def _declared(kit: Dict[str, Any], *, working: float, stop: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Complete a kit so its depth can be cleared (S3-CAT-8).

    Explicit c_stop, a drill_stop, a real tip and W on every step. A kit that
    only names its final drill diameter gets a three-step flat protocol.
    """
    kit["guidance_type"] = "c_stop"
    kit.setdefault("drill_stop", dict(stop or _C_STOP))
    if not kit.get("drill_tip_length_mm"):
        kit["drill_tip_length_mm"] = 0.5
    if "drill_protocol" not in kit:
        kit["drill_protocol"] = [
            {"drill_ref": "F-DRL-1", "role": "pilot", "diameter_mm": 2.0},
            {"drill_ref": "F-DRL-2", "role": "twist", "diameter_mm": 3.0},
            {"drill_ref": "F-DRL-3", "role": "final", "diameter_mm": kit["final_drill_diameter_mm"]},
        ]
    for step in _kit_steps(kit):
        step.setdefault("working_length_mm", working)
    return kit


def _set_final_drill(bundle: Dict[str, Any], diameter: float) -> None:
    bundle["drill_kit"]["final_drill_diameter_mm"] = diameter
    _kit_steps(bundle["drill_kit"])[-1]["diameter_mm"] = diameter


def _set_lengths(bundle: Dict[str, Any], working: float) -> None:
    bundle["drill_kit"]["available_drill_lengths_mm"] = [working]
    for step in _kit_steps(bundle["drill_kit"]):
        step["working_length_mm"] = working


def _make_verified_bundle(
    *,
    manufacturer: str = "TestVendorAlpha",
    system: str = "AlphaGuide",
    catalog_version: str = "2026.1",
    implants: Optional[List[Dict[str, Any]]] = None,
    sleeves: Optional[List[Dict[str, Any]]] = None,
    drill_kit: Optional[Dict[str, Any]] = None,
    drill_kits: Optional[List[Dict[str, Any]]] = None,
    provenance: Optional[Dict[str, Any]] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if implants is None:
        implants = [
            {
                "component": "implant",
                "ref": "ALPHA-IMP-4010",
                "diameter_mm": 4.0,
                "length_mm": 10.0,
            }
        ]
    if sleeves is None:
        sleeves = [
            {
                "component": "sleeve",
                "ref": "ALPHA-SLV-50",
                "inner_diameter_mm": 5.0,
                "outer_diameter_mm": 6.0,
                "height_mm": 4.0,
                "offset_mm": 5.0,
            }
        ]
    if drill_kit is None and drill_kits is None:
        drill_kit = {
            "kit_ref": "ALPHA-KIT-1",
            "compatible_implant_refs": ["ALPHA-IMP-4010"],
            "compatible_sleeve_refs": ["ALPHA-SLV-50"],
            "available_drill_lengths_mm": [19.0, 19.5, 20.0],
            "handpiece_head_height_mm": 15.0,
            "key_od_mm": 4.8,
            "key_id_mm": 4.2,
            "drill_protocol": [
                {
                    "implant_ref": "ALPHA-IMP-4010",
                    "sleeve_ref": "ALPHA-SLV-50",
                    "steps": [
                        {"drill_ref": "A-DRL-1", "role": "pilot", "diameter_mm": 2.0},
                        {"drill_ref": "A-DRL-2", "role": "twist", "diameter_mm": 3.2},
                        {"drill_ref": "A-DRL-3", "role": "final", "diameter_mm": 4.0},
                    ],
                }
            ],
        }
        # R = 10 + 5 + 4 + tip 0.5 = 19.5; W = 20.0; collar = 0.5.
        _declared(drill_kit, working=20.0)
    if provenance is None:
        provenance = {
            "human_verified": True,
            "verified_by": "DR-TEST-AUDITOR",
            "verified_at": "2026-12-19T00:00:00Z",
        }
    bundle: Dict[str, Any] = {
        "units": "mm",
        "manufacturer": manufacturer,
        "system": system,
        "catalog_version": catalog_version,
        "source_note": "Test fixture only, verified fictional spec",
        "provenance": provenance,
        "items": implants,
        "components": sleeves,
    }
    if drill_kit is not None:
        bundle["drill_kit"] = drill_kit
    if drill_kits is not None:
        bundle["drill_kits"] = drill_kits
    if extra:
        bundle.update(extra)
    return bundle


def _make_beta_bundle() -> Dict[str, Any]:
    return _make_verified_bundle(
        manufacturer="TestVendorBeta",
        system="BetaSystem",
        catalog_version="2026.2",
        implants=[
            {
                "component": "implant",
                "ref": "BETA-IMP-3812",
                "diameter_mm": 3.8,
                "length_mm": 12.0,
            }
        ],
        sleeves=[
            {
                "component": "sleeve",
                "ref": "BETA-SLV-48",
                "inner_diameter_mm": 4.8,
                "outer_diameter_mm": 5.8,
                "height_mm": 4.0,
                "offset_mm": 4.0,
            }
        ],
        drill_kit=_declared({
            "kit_ref": "BETA-KIT-1",
            "compatible_implant_refs": ["BETA-IMP-3812"],
            "compatible_sleeve_refs": ["BETA-SLV-48"],
            "available_drill_lengths_mm": [21.0],
            "handpiece_head_height_mm": 14.0,
            "key_od_mm": 4.6,
            "key_id_mm": 4.0,
            "drill_protocol": [
                {
                    "implant_ref": "BETA-IMP-3812",
                    "sleeve_ref": "BETA-SLV-48",
                    "steps": [
                        {"drill_ref": "B-DRL-1", "role": "pilot", "diameter_mm": 2.0},
                        {"drill_ref": "B-DRL-2", "role": "twist", "diameter_mm": 3.0},
                        {"drill_ref": "B-DRL-3", "role": "final", "diameter_mm": 3.8},
                    ],
                }
            ],
        }, working=21.0),
    )


def _find_combo(
    matrix: KitCompatibilityMatrix,
    implant_ref: str,
    sleeve_ref: str,
    kit_ref: str,
) -> CompatibilityCombo:
    for combo in matrix.compatible_combos + matrix.blocked_combos:
        if (combo.implant_ref, combo.sleeve_ref, combo.kit_ref) == (implant_ref, sleeve_ref, kit_ref):
            return combo
    raise AssertionError(f"Combo not found: {(implant_ref, sleeve_ref, kit_ref)}")


# ---------------------------------------------------------------------------
# 1. Hygiene: Py3.9 AST, pure stdlib, zero Qt/VTK/numpy/network, no bare except
# ---------------------------------------------------------------------------

def test_module_ast_py39_clean_and_no_bare_except_pass() -> None:
    source = MODULE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=MODULE_PATH.name, feature_version=(3, 9))
    forbidden_roots = {
        "PyQt5", "PyQt6", "PySide2", "PySide6", "qt", "vtk", "slicer",
        "numpy", "scipy", "requests", "urllib", "http", "socket", "ssl", "subprocess",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden_roots
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in forbidden_roots
        elif isinstance(node, ast.ExceptHandler):
            assert node.type is not None, "bare except is forbidden"
            assert not (len(node.body) == 1 and isinstance(node.body[0], ast.Pass)), "except: pass is forbidden"


def test_import_loads_zero_gui_vtk_numpy_network_modules() -> None:
    code = (
        "import sys, ivn.kit_compatibility_matrix; "
        "bad = [m for m in sys.modules if m.split('.')[0] in "
        "{'PyQt5','PyQt6','PySide2','PySide6','qt','vtk','slicer','numpy','scipy','urllib','socket','requests'}]; "
        "assert not bad, bad"
    )
    env = {**os.environ, "PYTHONUTF8": "1"}
    proc = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), env=env, check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_no_real_manufacturer_names_shipped_in_module() -> None:
    source_lower = MODULE_PATH.read_text(encoding="utf-8").casefold()
    for vendor in ("straumann", "nobel", "osstem", "dentium", "zimmer", "neodent", "biohorizons", "hiossen", "camlog"):
        assert vendor not in source_lower


# ---------------------------------------------------------------------------
# 2. Synthetic / placeholder / unverified rejection & demo_only stamping
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "mutator",
    [
        lambda b: b.update({"manufacturer": "SYNTHETIC_VENDOR"}),
        lambda b: b.update({"manufacturer": "S\u200bYNTHETIC_VENDOR"}),
        lambda b: b.update({"manufacturer": "\uff33\uff39\uff2e\uff34\uff28\uff25\uff34\uff29\uff23_VENDOR"}),
        lambda b: b.update({"source_note": "TEMPLATE_PLACEHOLDER_NOT_CLINICAL"}),
        lambda b: b.update({"source_note": "UNVERIFIED_EXAMPLE draft"}),
        lambda b: b.update({"source_note": "todo_fill from booklet"}),
        lambda b: b.update({"is_template": True}),
        lambda b: b.update({"not_real_clinical_products": True}),
        lambda b: b.update({"is_synthetic": True}),
        lambda b: b.update({"demo_only": True}),
        lambda b: b.update({"verification_status": "UNVERIFIED"}),
        lambda b: b.update({"verification_status": "DRAFT"}),
        lambda b: b["provenance"].update({"human_verified": False}),
        lambda b: b.pop("provenance"),
        lambda b: b["provenance"].update({"verified_by": None}),
        lambda b: b["provenance"].update({"verified_at": None}),
        lambda b: b["provenance"].update({"verified_by": "SYNTHETIC-REVIEWER-1"}),
        lambda b: b["provenance"].update({"verified_by": "Claude-Reviewer"}),
        lambda b: b["provenance"].update({"verified_by": "DR-AI-1"}),
    ],
)
def test_synthetic_and_unverified_bundles_blocked_fail_closed(mutator: Any) -> None:
    bundle = _make_verified_bundle()
    mutator(bundle)
    with pytest.raises(KitCompatibilityError) as exc_info:
        build_kit_compatibility_matrix([bundle])
    assert exc_info.value.code == "SYNTHETIC_CATALOG_BLOCKED"
    assert "SYNTHETIC_CATALOG_BLOCKED" in str(exc_info.value)


def test_repo_vendor_template_bundle_is_blocked_when_require_verified_true() -> None:
    tpl = json.loads(VENDOR_TEMPLATE_PATH.read_text(encoding="utf-8"))
    with pytest.raises(KitCompatibilityError) as exc_info:
        build_kit_compatibility_matrix([tpl])
    assert exc_info.value.code == "SYNTHETIC_CATALOG_BLOCKED"


def test_cyrillic_homoglyph_synthetic_reviewer_rejected() -> None:
    bundle = _make_verified_bundle()
    bundle["provenance"]["verified_by"] = "\u0405YNTHETIC-REVIEWER-1"  # Cyrillic Dze
    with pytest.raises(KitCompatibilityError) as exc_info:
        build_kit_compatibility_matrix([bundle])
    assert exc_info.value.code in {"PHI_DETECTED", "SYNTHETIC_CATALOG_BLOCKED"}


def test_demo_only_mode_allows_synthetic_with_explicit_stamp_and_keeps_safety_checks() -> None:
    bundle = _make_verified_bundle(manufacturer="SYNTHETIC_DEMO_VENDOR")
    bundle["provenance"]["human_verified"] = False
    bundle["is_template"] = True
    # Also include an unsafe cortical drill to prove demo mode never disables safety rules.
    bundle["items"].append({"component": "implant", "ref": "SYN-IMP-2", "diameter_mm": 4.0, "length_mm": 10.0})
    bundle["drill_kit"]["compatible_implant_refs"].append("SYN-IMP-2")
    bundle["drill_kit"]["drill_protocol"].append(
        {
            "implant_ref": "SYN-IMP-2",
            "sleeve_ref": "ALPHA-SLV-50",
            "steps": [
                {"drill_ref": "S-DRL-1", "role": "pilot", "diameter_mm": 2.0, "working_length_mm": 20.0},
                {"drill_ref": "S-DRL-2", "role": "cortical", "diameter_mm": 3.5, "working_length_mm": 20.0},
                {"drill_ref": "S-DRL-3", "role": "final", "diameter_mm": 4.0, "working_length_mm": 20.0},
            ],
        }
    )

    matrix = build_kit_compatibility_matrix([bundle], require_verified_vendor=False)
    assert matrix.demo_only is True
    assert matrix.verified_vendor_required is False
    assert matrix.evidence_tier == "DEMO_ONLY_UNVERIFIED"
    assert matrix.review_status == "draft_ai"
    assert matrix.requires_doctor_confirmation is True

    ok = _find_combo(matrix, "ALPHA-IMP-4010", "ALPHA-SLV-50", "ALPHA-KIT-1")
    assert ok.compatible is True
    assert "DEMO_ONLY_UNVERIFIED_CATALOG" in ok.warning_codes

    bad = _find_combo(matrix, "SYN-IMP-2", "ALPHA-SLV-50", "ALPHA-KIT-1")
    assert bad.compatible is False
    assert "UNMODELLED_PARTIAL_DEPTH_ROLE" in bad.reason_codes

    # Even in demo mode, verified bundles passed under require_verified_vendor=False stay stamped demo_only.
    clean = _make_verified_bundle()
    m_clean_demo = build_kit_compatibility_matrix([clean], require_verified_vendor=False)
    assert m_clean_demo.demo_only is True
    assert m_clean_demo.to_dict()["demo_only"] is True


# ---------------------------------------------------------------------------
# 3. Multi-vendor & cross-kit membership rejection / explicit universal kits
# ---------------------------------------------------------------------------

def test_multi_vendor_matrix_blocks_all_undeclared_cross_vendor_mixes() -> None:
    alpha = _make_verified_bundle()
    beta = _make_beta_bundle()
    matrix = build_kit_compatibility_matrix([alpha, beta])

    assert matrix.demo_only is False
    assert matrix.bundle_count == 2
    assert matrix.implant_count == 2
    assert matrix.sleeve_count == 2
    assert matrix.kit_count == 2
    assert len(matrix.compatible_combos) == 2
    assert len(matrix.blocked_combos) == 6

    assert _find_combo(matrix, "ALPHA-IMP-4010", "ALPHA-SLV-50", "ALPHA-KIT-1").compatible is True
    assert _find_combo(matrix, "BETA-IMP-3812", "BETA-SLV-48", "BETA-KIT-1").compatible is True

    for imp, slv, kit in [
        ("ALPHA-IMP-4010", "BETA-SLV-48", "ALPHA-KIT-1"),
        ("ALPHA-IMP-4010", "ALPHA-SLV-50", "BETA-KIT-1"),
        ("BETA-IMP-3812", "ALPHA-SLV-50", "BETA-KIT-1"),
        ("BETA-IMP-3812", "BETA-SLV-48", "ALPHA-KIT-1"),
        ("ALPHA-IMP-4010", "BETA-SLV-48", "BETA-KIT-1"),
        ("BETA-IMP-3812", "ALPHA-SLV-50", "ALPHA-KIT-1"),
    ]:
        combo = _find_combo(matrix, imp, slv, kit)
        assert combo.compatible is False
        assert "CROSS_KIT_MISMATCH" in combo.reason_codes
        assert combo.reason_vi

    # Shuffling input bundle order produces identical deterministic output.
    rev_matrix = build_kit_compatibility_matrix([beta, alpha])
    assert rev_matrix.to_dict() == matrix.to_dict()


def test_explicit_universal_kit_allows_declared_cross_vendor_with_warning() -> None:
    alpha = _make_verified_bundle()
    beta = _make_beta_bundle()
    universal = _make_verified_bundle(
        manufacturer="TestUniversalKit",
        system="UniGuide",
        catalog_version="2026.1",
        implants=[],
        sleeves=[],
        drill_kit=_declared({
            "kit_ref": "UNI-KIT-1",
            "compatible_implant_refs": ["ALPHA-IMP-4010"],
            "compatible_sleeve_refs": ["BETA-SLV-48"],
            "available_drill_lengths_mm": [19.0],
            "handpiece_head_height_mm": 13.0,
            "key_od_mm": 4.6,
            "key_id_mm": 4.0,
            "drill_protocol": [
                {
                    "implant_ref": "ALPHA-IMP-4010",
                    "sleeve_ref": "BETA-SLV-48",
                    "steps": [
                        {"drill_ref": "U-DRL-1", "role": "pilot", "diameter_mm": 2.0},
                        {"drill_ref": "U-DRL-2", "role": "twist", "diameter_mm": 3.0},
                        {"drill_ref": "U-DRL-3", "role": "final", "diameter_mm": 3.8},
                    ],
                }
            ],
        }, working=19.0),
    )
    matrix = build_kit_compatibility_matrix([alpha, beta, universal])
    combo = _find_combo(matrix, "ALPHA-IMP-4010", "BETA-SLV-48", "UNI-KIT-1")
    assert combo.compatible is True
    assert combo.cross_vendor_explicit is True
    assert "CROSS_VENDOR_EXPLICIT_DECLARATION" in combo.warning_codes


def test_unlisted_same_vendor_and_version_mismatch_and_implicit_cross_vendor_blocked() -> None:
    alpha = _make_verified_bundle()
    alpha["items"].append({"component": "implant", "ref": "ALPHA-IMP-UNLISTED", "diameter_mm": 4.0, "length_mm": 10.0})
    alpha["components"].append(
        {
            "component": "sleeve",
            "ref": "ALPHA-SLV-UNLISTED",
            "inner_diameter_mm": 5.0,
            "outer_diameter_mm": 6.0,
            "height_mm": 4.0,
            "offset_mm": 5.0,
        }
    )
    alpha["drill_kit"]["catalog_version"] = "2025.0"  # mismatches bundle 2026.1

    matrix = build_kit_compatibility_matrix([alpha])
    for combo in matrix.blocked_combos:
        assert "CROSS_KIT_MISMATCH" in combo.reason_codes
    assert len(matrix.compatible_combos) == 0

    # Cross-vendor sleeve only in drill_protocol (no explicit compatible_sleeve_refs) stays blocked.
    beta = _make_beta_bundle()
    imp_kit = _make_verified_bundle(
        manufacturer="TestImplicitKit",
        system="ImpGuide",
        implants=[],
        sleeves=[],
        drill_kit=_declared({
            "kit_ref": "IMP-KIT-1",
            "compatible_implant_refs": ["BETA-IMP-3812"],
            "available_drill_lengths_mm": [21.0],
            "handpiece_head_height_mm": 12.0,
            "key_od_mm": 4.6,
            "drill_protocol": [
                {
                    "implant_ref": "BETA-IMP-3812",
                    "sleeve_ref": "BETA-SLV-48",
                    "steps": [
                        {"drill_ref": "I-DRL-1", "role": "pilot", "diameter_mm": 2.0},
                        {"drill_ref": "I-DRL-2", "role": "twist", "diameter_mm": 3.0},
                        {"drill_ref": "I-DRL-3", "role": "final", "diameter_mm": 3.8},
                    ],
                }
            ],
        }, working=21.0),
    )
    m2 = build_kit_compatibility_matrix([beta, imp_kit])
    assert "CROSS_KIT_MISMATCH" in _find_combo(m2, "BETA-IMP-3812", "BETA-SLV-48", "IMP-KIT-1").reason_codes


def test_duplicate_component_ref_and_duplicate_protocol_fail_closed() -> None:
    a = _make_verified_bundle()
    b = _make_verified_bundle(manufacturer="TestVendorBeta", system="Beta")
    with pytest.raises(KitCompatibilityError) as exc_info:
        build_kit_compatibility_matrix([a, b])
    assert exc_info.value.code == "DUPLICATE_COMPONENT_REF"

    dup_proto = _make_verified_bundle()
    dup_proto["drill_kit"]["drill_protocol"].append(copy.deepcopy(dup_proto["drill_kit"]["drill_protocol"][0]))
    with pytest.raises(KitCompatibilityError) as exc_info2:
        build_kit_compatibility_matrix([dup_proto])
    assert exc_info2.value.code == "DUPLICATE_PROTOCOL"


# ---------------------------------------------------------------------------
# 4. Exact rational radial bore clearance (direct drill, drill-key, drill stop)
# ---------------------------------------------------------------------------

def test_exact_rational_radial_clearance_beats_float_rounding_traps() -> None:
    # Trap 1: in float, (5.0 - 4.9) / 2 == 0.04999999999999982 < 0.05! Exact Fraction == 1/20 == 0.05 -> PASS.
    b_lo = _make_verified_bundle(
        implants=[{"component": "implant", "ref": "IMP-LO", "diameter_mm": 5.0, "length_mm": 10.0}],
        drill_kit=_declared({
            "kit_ref": "KIT-LO",
            "compatible_implant_refs": ["IMP-LO"],
            "compatible_sleeve_refs": ["ALPHA-SLV-50"],
            "available_drill_lengths_mm": [20.0],
            "handpiece_head_height_mm": 12.0,
            "final_drill_diameter_mm": 4.9,
        }, working=20.0, stop={"inner_diameter_mm": 5.2, "outer_diameter_mm": 8.2,
                               "min_wall_mm": 1.5, "opening_angle_deg": 120.0}),
    )
    m_lo = build_kit_compatibility_matrix([b_lo])
    c_lo = _find_combo(m_lo, "IMP-LO", "ALPHA-SLV-50", "KIT-LO")
    assert c_lo.compatible is True
    assert c_lo.clearance_mode == "direct_drill"
    assert c_lo.radial_clearance_exact == "1/20"
    assert Fraction(c_lo.radial_clearance_exact) == Fraction(5, 100)
    # Analytic apical lateral deviation: r + free_dist * (2r / h) = 0.05 + (5 + 10) * (0.10 / 4) = 0.425 mm
    assert c_lo.free_drilling_distance_mm == pytest.approx(15.0)
    assert c_lo.max_apical_lateral_deviation_mm == pytest.approx(0.425, abs=1e-12)

    # Just below 0.05 mm radial clearance -> RADIAL_CLEARANCE_TOO_TIGHT.
    b_tight = copy.deepcopy(b_lo)
    _set_final_drill(b_tight, 4.9002)
    c_tight = _find_combo(build_kit_compatibility_matrix([b_tight]), "IMP-LO", "ALPHA-SLV-50", "KIT-LO")
    assert c_tight.compatible is False
    assert "RADIAL_CLEARANCE_TOO_TIGHT" in c_tight.reason_codes

    # Trap 2: exact upper bound (5.0 - 4.4) / 2 == 3/10 == 0.30 mm -> PASS.
    b_hi = copy.deepcopy(b_lo)
    _set_final_drill(b_hi, 4.4)
    c_hi = _find_combo(build_kit_compatibility_matrix([b_hi]), "IMP-LO", "ALPHA-SLV-50", "KIT-LO")
    assert c_hi.compatible is True
    assert c_hi.radial_clearance_exact == "3/10"

    # Just above 0.30 mm radial clearance -> RADIAL_CLEARANCE_TOO_LOOSE.
    b_loose = copy.deepcopy(b_lo)
    _set_final_drill(b_loose, 4.3998)
    c_loose = _find_combo(build_kit_compatibility_matrix([b_loose]), "IMP-LO", "ALPHA-SLV-50", "KIT-LO")
    assert c_loose.compatible is False
    assert "RADIAL_CLEARANCE_TOO_LOOSE" in c_loose.reason_codes


@pytest.mark.parametrize("drill_diam", [5.0, 5.2])
def test_drill_equal_or_wider_than_sleeve_id_is_blocked(drill_diam: float) -> None:
    bundle = _make_verified_bundle(
        implants=[{"component": "implant", "ref": "IMP-BIG", "diameter_mm": 6.0, "length_mm": 10.0}],
        drill_kit={
            "kit_ref": "KIT-BIG",
            "compatible_implant_refs": ["IMP-BIG"],
            "compatible_sleeve_refs": ["ALPHA-SLV-50"],
            "available_drill_lengths_mm": [19.0],
            "handpiece_head_height_mm": 12.0,
            "final_drill_diameter_mm": drill_diam,
        },
    )
    combo = _find_combo(build_kit_compatibility_matrix([bundle]), "IMP-BIG", "ALPHA-SLV-50", "KIT-BIG")
    assert combo.compatible is False
    assert "DRILL_EXCEEDS_SLEEVE_ID" in combo.reason_codes


def test_drill_key_and_stop_bore_clearance_checks() -> None:
    # Valid key_od without key_id allows narrower drill (3.5 mm) because key fills sleeve gap.
    b_key = _make_verified_bundle()
    b_key["drill_kit"].pop("key_id_mm")
    b_key["drill_kit"]["drill_protocol"][0]["steps"][-1]["diameter_mm"] = 3.5
    c_key = _find_combo(build_kit_compatibility_matrix([b_key]), "ALPHA-IMP-4010", "ALPHA-SLV-50", "ALPHA-KIT-1")
    assert c_key.compatible is True
    assert c_key.clearance_mode == "drill_key"
    assert c_key.radial_clearance_exact == "1/10"
    assert c_key.drill_to_key_radial_clearance_mm is None

    # key_od >= sleeve_id -> KEY_EXCEEDS_SLEEVE_ID
    b_bad_kod = _make_verified_bundle()
    b_bad_kod["drill_kit"]["key_od_mm"] = 5.0
    c_bad_kod = _find_combo(build_kit_compatibility_matrix([b_bad_kod]), "ALPHA-IMP-4010", "ALPHA-SLV-50", "ALPHA-KIT-1")
    assert "KEY_EXCEEDS_SLEEVE_ID" in c_bad_kod.reason_codes

    # final_drill >= key_id -> DRILL_EXCEEDS_KEY_ID
    b_bad_kid = _make_verified_bundle()
    b_bad_kid["drill_kit"]["key_id_mm"] = 4.0
    c_bad_kid = _find_combo(build_kit_compatibility_matrix([b_bad_kid]), "ALPHA-IMP-4010", "ALPHA-SLV-50", "ALPHA-KIT-1")
    assert "DRILL_EXCEEDS_KEY_ID" in c_bad_kid.reason_codes

    # orphan key_id_mm without key_od_mm -> DRILL_PROTOCOL_INVALID
    b_orphan = _make_verified_bundle()
    b_orphan["drill_kit"].pop("key_od_mm")
    c_orphan = _find_combo(build_kit_compatibility_matrix([b_orphan]), "ALPHA-IMP-4010", "ALPHA-SLV-50", "ALPHA-KIT-1")
    assert "DRILL_PROTOCOL_INVALID" in c_orphan.reason_codes

    # final_drill >= drill_stop.inner_diameter_mm -> DRILL_EXCEEDS_STOP_BORE
    b_stop = _make_verified_bundle()
    b_stop["drill_kit"]["drill_stop"] = {
        "inner_diameter_mm": 4.0,
        "outer_diameter_mm": 7.0,
        "min_wall_mm": 1.0,
        "opening_angle_deg": 90.0,
    }
    c_stop = _find_combo(build_kit_compatibility_matrix([b_stop]), "ALPHA-IMP-4010", "ALPHA-SLV-50", "ALPHA-KIT-1")
    assert "DRILL_EXCEEDS_STOP_BORE" in c_stop.reason_codes

    # BSR BP 140970a70 exact D == A + 2m wall boundary & sleeve seating checks
    b_stop_ok = _make_verified_bundle()
    b_stop_ok["drill_kit"]["drill_stop"] = {
        "inner_diameter_mm": 4.2,
        "outer_diameter_mm": 7.2,
        "min_wall_mm": 1.5,  # exact: 4.2 + 2 * 1.5 == 7.2
        "opening_angle_deg": 120.0,
    }
    assert _find_combo(build_kit_compatibility_matrix([b_stop_ok]), "ALPHA-IMP-4010", "ALPHA-SLV-50", "ALPHA-KIT-1").compatible is True

    b_stop_thin = copy.deepcopy(b_stop_ok)
    b_stop_thin["drill_kit"]["drill_stop"]["outer_diameter_mm"] = 7.1999
    with pytest.raises(KitCompatibilityError) as exc_thin:
        build_kit_compatibility_matrix([b_stop_thin])
    assert exc_thin.value.code == "INVALID_DRILL_STOP"

    b_stop_seat = _make_verified_bundle()
    b_stop_seat["drill_kit"]["drill_stop"] = {
        "inner_diameter_mm": 6.0,  # == sleeve outer_diameter_mm -> falls past sleeve top
        "outer_diameter_mm": 8.0,
        "min_wall_mm": 1.0,
        "opening_angle_deg": 120.0,
    }
    c_seat = _find_combo(build_kit_compatibility_matrix([b_stop_seat]), "ALPHA-IMP-4010", "ALPHA-SLV-50", "ALPHA-KIT-1")
    assert c_seat.compatible is False
    assert "DRILL_STOP_SEAT_MISMATCH" in c_seat.reason_codes

    b_stop_fall = _make_verified_bundle()
    b_stop_fall["drill_kit"]["drill_stop"] = {
        "inner_diameter_mm": 4.2,
        "outer_diameter_mm": 5.0,  # == sleeve inner_diameter_mm -> drops inside lumen
        "min_wall_mm": 0.4,
        "opening_angle_deg": 120.0,
    }
    c_fall = _find_combo(build_kit_compatibility_matrix([b_stop_fall]), "ALPHA-IMP-4010", "ALPHA-SLV-50", "ALPHA-KIT-1")
    assert c_fall.compatible is False
    assert "DRILL_STOP_SEAT_MISMATCH" in c_fall.reason_codes


# ---------------------------------------------------------------------------
# 5. Vertical stack-up, stop tolerance, lip, tip & mouth-opening feasibility
# ---------------------------------------------------------------------------

def test_vertical_stackup_exact_fraction_tip_lip_and_stop_tolerance() -> None:
    # 10.1 + 4.1 + 5.1 = 19.3 exact ("193/10"), lip 0.2 -> 19.5, tip 0.3 -> 19.8, tol 0.2 -> max 20.0.
    bundle = _make_verified_bundle(
        implants=[{"component": "implant", "ref": "IMP-DEC", "diameter_mm": 4.0, "length_mm": 10.1}],
        sleeves=[
            {
                "component": "sleeve",
                "ref": "SLV-DEC",
                "inner_diameter_mm": 5.0,
                "outer_diameter_mm": 6.0,
                "height_mm": 4.1,
                "offset_mm": 5.1,
                "lip": {"diameter_mm": 6.6, "height_mm": 0.2},
            }
        ],
        drill_kit=_declared({
            "kit_ref": "KIT-DEC",
            "compatible_implant_refs": ["IMP-DEC"],
            "compatible_sleeve_refs": ["SLV-DEC"],
            "available_drill_lengths_mm": [20.0],
            "drill_tip_length_mm": 0.3,
            "handpiece_head_height_mm": 15.0,
            "key_od_mm": 4.8,
            "key_id_mm": 4.2,
            "final_drill_diameter_mm": 4.0,
        }, working=20.0),
    )
    m = build_kit_compatibility_matrix([bundle], stop_tolerance_mm=0.2)
    c = _find_combo(m, "IMP-DEC", "SLV-DEC", "KIT-DEC")
    assert c.compatible is True
    assert c.required_drill_length_exact == "39/2"  # 19.5 exact
    assert c.required_reach_with_tip_exact == "99/5"  # 19.8 exact
    assert c.matched_drill_length_exact == "20"
    assert c.stop_collar_height_exact == "1/5"  # 0.2 exact
    assert c.total_vertical_clearance_exact == "174/5"  # 19.8 (incl. 0.3 tip) + 15.0 = 34.8 exact
    assert c.actual_vertical_clearance_exact == "35"
    assert c.mouth_opening_feasibility == "CLEAR"

    # Zero under-drilling: 19.79 < 19.8 -> DRILL_LENGTH_INSUFFICIENT even with positive stop tolerance.
    b_short = copy.deepcopy(bundle)
    _set_lengths(b_short, 19.79)
    c_short = _find_combo(build_kit_compatibility_matrix([b_short], stop_tolerance_mm=0.5), "IMP-DEC", "SLV-DEC", "KIT-DEC")
    assert "DRILL_LENGTH_INSUFFICIENT" in c_short.reason_codes

    # Over stop tolerance: 20.0001 > 19.8 + 0.2 -> DRILL_LENGTH_OUT_OF_STOP_TOLERANCE.
    b_long = copy.deepcopy(bundle)
    _set_lengths(b_long, 20.0001)
    c_long = _find_combo(build_kit_compatibility_matrix([b_long], stop_tolerance_mm=0.2), "IMP-DEC", "SLV-DEC", "KIT-DEC")
    assert "DRILL_LENGTH_OUT_OF_STOP_TOLERANCE" in c_long.reason_codes

    # Missing available_drill_lengths_mm & missing handpiece_head_height_mm fail closed.
    b_missing = copy.deepcopy(bundle)
    b_missing["drill_kit"].pop("available_drill_lengths_mm")
    b_missing["drill_kit"].pop("handpiece_head_height_mm")
    c_missing = _find_combo(build_kit_compatibility_matrix([b_missing]), "IMP-DEC", "SLV-DEC", "KIT-DEC")
    assert "MISSING_DRILL_LENGTHS" in c_missing.reason_codes
    assert "HANDPIECE_HEAD_HEIGHT_MISSING" in c_missing.reason_codes
    assert c_missing.mouth_opening_feasibility == "UNKNOWN"


def test_mouth_opening_classification_and_lookup_filtering() -> None:
    # Reach = 10 + 5 + 4 + tip 0.5 = 19.5 mm and the declared drill is W = 20.0 mm across all
    # 4 kits; vary handpiece_head_height_mm. The selected drill (W + head) sets the boundary.
    def _kit(ref: str, hp_h: float) -> Dict[str, Any]:
        return _declared({
            "kit_ref": ref,
            "compatible_implant_refs": ["ALPHA-IMP-4010"],
            "compatible_sleeve_refs": ["ALPHA-SLV-50"],
            "available_drill_lengths_mm": [20.0],
            "handpiece_head_height_mm": hp_h,
            "key_od_mm": 4.8,
            "final_drill_diameter_mm": 4.0,
        }, working=20.0)

    bundle = _make_verified_bundle(
        drill_kits=[
            _kit("KIT-CLEAR", 15.0),     # actual = 35.0 == 40.0 - 5.0 -> CLEAR
            _kit("KIT-WARN-LO", 15.1),   # actual = 35.1 > 35.0 -> POSTERIOR_MOLAR_ACCESS_WARNING
            _kit("KIT-WARN-HI", 20.0),   # actual = 40.0 == 40.0 -> POSTERIOR_MOLAR_ACCESS_WARNING
            _kit("KIT-BLOCK", 20.1),     # actual = 40.1 > 40.0 -> INSUFFICIENT_OPENING (blocked)
        ]
    )
    matrix = build_kit_compatibility_matrix([bundle])

    c_clear = _find_combo(matrix, "ALPHA-IMP-4010", "ALPHA-SLV-50", "KIT-CLEAR")
    assert c_clear.compatible is True
    assert c_clear.mouth_opening_feasibility == "CLEAR"
    assert c_clear.posterior_access_warning is False

    c_warn_lo = _find_combo(matrix, "ALPHA-IMP-4010", "ALPHA-SLV-50", "KIT-WARN-LO")
    assert c_warn_lo.compatible is True
    assert c_warn_lo.mouth_opening_feasibility == "POSTERIOR_MOLAR_ACCESS_WARNING"
    assert c_warn_lo.posterior_access_warning is True
    assert "POSTERIOR_MOLAR_ACCESS_WARNING" in c_warn_lo.warning_codes

    c_warn_hi = _find_combo(matrix, "ALPHA-IMP-4010", "ALPHA-SLV-50", "KIT-WARN-HI")
    assert c_warn_hi.compatible is True
    assert c_warn_hi.mouth_opening_feasibility == "POSTERIOR_MOLAR_ACCESS_WARNING"

    c_block = _find_combo(matrix, "ALPHA-IMP-4010", "ALPHA-SLV-50", "KIT-BLOCK")
    assert c_block.compatible is False
    assert c_block.mouth_opening_feasibility == "INSUFFICIENT_OPENING"
    assert "MOUTH_OPENING_INSUFFICIENT" in c_block.reason_codes

    # lookup_compatible_kits sorts ascending by total vertical clearance and applies exact cap.
    all_ok = matrix.lookup_compatible_kits("ALPHA-IMP-4010")
    assert [c.kit_ref for c in all_ok] == ["KIT-CLEAR", "KIT-WARN-LO", "KIT-WARN-HI"]
    capped = matrix.lookup_compatible_kits("ALPHA-IMP-4010", max_opening_mm=35.1)
    assert [c.kit_ref for c in capped] == ["KIT-CLEAR", "KIT-WARN-LO"]
    tight_cap = matrix.lookup_compatible_kits("ALPHA-IMP-4010", max_opening_mm=Fraction(3509, 100))
    assert [c.kit_ref for c in tight_cap] == ["KIT-CLEAR"]
    assert matrix.lookup_compatible_kits("NONEXISTENT-IMP") == ()


def test_step_working_length_and_collar_validation() -> None:
    bundle = _make_verified_bundle()
    bundle["drill_kit"]["drill_protocol"][0]["steps"][-1]["working_length_mm"] = 18.0
    c1 = _find_combo(build_kit_compatibility_matrix([bundle]), "ALPHA-IMP-4010", "ALPHA-SLV-50", "ALPHA-KIT-1")
    assert "DRILL_LENGTH_INSUFFICIENT" in c1.reason_codes
    assert "DRILL_LENGTH_OUT_OF_STOP_TOLERANCE" in c1.reason_codes

    b2 = _make_verified_bundle()
    b2["drill_kit"]["drill_protocol"][0]["steps"][-1]["working_length_mm"] = 20.0
    b2["drill_kit"]["drill_protocol"][0]["steps"][-1]["collar_height_mm"] = 0.2  # expected 0.5
    c2 = _find_combo(build_kit_compatibility_matrix([b2]), "ALPHA-IMP-4010", "ALPHA-SLV-50", "ALPHA-KIT-1")
    assert "DRILL_PROTOCOL_INVALID" in c2.reason_codes


# ---------------------------------------------------------------------------
# 6. Partial-depth role guard (R-CAT1-1) & protocol ordering
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad_role", ["cortical", "countersink", "CORTICAL", "C\u200bortical", "Countersink"])
def test_partial_depth_roles_blocked(bad_role: str) -> None:
    bundle = _make_verified_bundle()
    bundle["drill_kit"]["drill_protocol"][0]["steps"].insert(
        2,
        {"drill_ref": "A-CSK", "role": bad_role, "diameter_mm": 3.6},
    )
    combo = _find_combo(build_kit_compatibility_matrix([bundle]), "ALPHA-IMP-4010", "ALPHA-SLV-50", "ALPHA-KIT-1")
    assert combo.compatible is False
    assert "UNMODELLED_PARTIAL_DEPTH_ROLE" in combo.reason_codes
    assert "R-CAT1-1" in combo.reason_vi


def test_is_countersink_flag_and_extra_roles_and_bad_role_blocked() -> None:
    b_flag = _make_verified_bundle()
    b_flag["drill_kit"]["drill_protocol"][0]["steps"][1]["is_countersink"] = True
    c_flag = _find_combo(build_kit_compatibility_matrix([b_flag]), "ALPHA-IMP-4010", "ALPHA-SLV-50", "ALPHA-KIT-1")
    assert "UNMODELLED_PARTIAL_DEPTH_ROLE" in c_flag.reason_codes

    b_roles = _make_verified_bundle()
    b_roles["drill_kit"]["drill_roles"] = ["pilot", "cortical", "final"]
    c_roles = _find_combo(build_kit_compatibility_matrix([b_roles]), "ALPHA-IMP-4010", "ALPHA-SLV-50", "ALPHA-KIT-1")
    assert "UNMODELLED_PARTIAL_DEPTH_ROLE" in c_roles.reason_codes

    b_unk = _make_verified_bundle()
    b_unk["drill_kit"]["drill_protocol"][0]["steps"][1]["role"] = "mystery_bur"
    c_unk = _find_combo(build_kit_compatibility_matrix([b_unk]), "ALPHA-IMP-4010", "ALPHA-SLV-50", "ALPHA-KIT-1")
    assert "INVALID_DRILL_ROLE" in c_unk.reason_codes

    # Non-increasing diameter in protocol -> DRILL_PROTOCOL_INVALID.
    b_order = _make_verified_bundle()
    b_order["drill_kit"]["drill_protocol"][0]["steps"][1]["diameter_mm"] = 2.0
    c_order = _find_combo(build_kit_compatibility_matrix([b_order]), "ALPHA-IMP-4010", "ALPHA-SLV-50", "ALPHA-KIT-1")
    assert "DRILL_PROTOCOL_INVALID" in c_order.reason_codes


# ---------------------------------------------------------------------------
# 7. Zero-PHI, zero-echo, malformed input, immutability & JSON serialization
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "secret_mutator,secret_token",
    [
        (lambda b: b.update({"patient_name": "Redacted Person"}), "Redacted Person"),
        (lambda b: b.update({"source_note": "contact test@example.invalid"}), "test@example.invalid"),
        (lambda b: b.update({"source_note": "call 0912345678"}), "0912345678"),
        (lambda b: b.update({"source_note": "tag (0010,0010)"}), "(0010,0010)"),
        (lambda b: b.update({"source_note": "\\".join(("C:", "temp", "secret_file.pdf"))}), "secret_file.pdf"),
        (lambda b: b.update({"source_note": "/".join(("", "Users", "someone", "ifu.pdf"))}), "someone"),
        (lambda b: b["items"][0].update({"ref": "ID-1234567890"}), "1234567890"),
    ],
)
def test_zero_phi_and_zero_echo_rejection(secret_mutator: Any, secret_token: str) -> None:
    bundle = _make_verified_bundle()
    secret_mutator(bundle)
    with pytest.raises(KitCompatibilityError) as exc_info:
        build_kit_compatibility_matrix([bundle])
    assert exc_info.value.code == "PHI_DETECTED"
    assert secret_token not in str(exc_info.value)


def test_malformed_inputs_and_subclasses_rejected() -> None:
    class EvilStr(str):
        pass

    class EvilDict(dict):
        pass

    bad_units = _make_verified_bundle()
    bad_units["units"] = "cm"
    with pytest.raises(KitCompatibilityError) as e1:
        build_kit_compatibility_matrix([bad_units])
    assert e1.value.code == "INVALID_UNITS"

    nested_units = _make_verified_bundle()
    nested_units["items"][0]["units"] = "in"
    with pytest.raises(KitCompatibilityError) as e2:
        build_kit_compatibility_matrix([nested_units])
    assert e2.value.code == "INVALID_UNITS"

    bool_dim = _make_verified_bundle()
    bool_dim["items"][0]["length_mm"] = True
    with pytest.raises(KitCompatibilityError) as e3:
        build_kit_compatibility_matrix([bool_dim])
    assert e3.value.code == "INVALID_NUMERIC_TYPE"

    nan_dim = _make_verified_bundle()
    nan_dim["items"][0]["diameter_mm"] = float("nan")
    with pytest.raises(KitCompatibilityError) as e4:
        build_kit_compatibility_matrix([nan_dim])
    assert e4.value.code == "NON_FINITE_NUMBER"

    evil_sub = _make_verified_bundle()
    evil_sub["manufacturer"] = EvilStr("TestVendorAlpha")
    with pytest.raises(KitCompatibilityError) as e5:
        build_kit_compatibility_matrix([evil_sub])
    assert e5.value.code == "INVALID_FIELD_TYPE"

    with pytest.raises(KitCompatibilityError):
        build_kit_compatibility_matrix([EvilDict(_make_verified_bundle())])

    with pytest.raises(KitCompatibilityError):
        build_kit_compatibility_matrix([])

    with pytest.raises(KitCompatibilityError):
        build_kit_compatibility_matrix([_make_verified_bundle()], require_verified_vendor=0)  # type: ignore[arg-type]


def test_frozen_matrix_and_strict_json_serialization() -> None:
    matrix = build_kit_compatibility_matrix([_make_verified_bundle(), _make_beta_bundle()])
    assert matrix.schema == MATRIX_SCHEMA
    assert set(COMPATIBILITY_REASON_CODES) == set(COMPATIBILITY_REASON_VI.keys())

    with pytest.raises(FrozenInstanceError):
        matrix.demo_only = True  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        matrix.compatible_combos[0].compatible = False  # type: ignore[misc]

    payload = matrix.to_dict()
    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    decoded = json.loads(encoded)
    assert decoded["schema"] == MATRIX_SCHEMA
    assert decoded["demo_only"] is False
    assert decoded["requires_doctor_confirmation"] is True
    assert decoded["review_status"] == "draft_ai"
    assert decoded["summary"]["compatible_count"] == 2
    assert decoded["summary"]["blocked_count"] == 6
    assert decoded["summary"]["total_combos"] == 8
    assert decoded["thresholds"]["max_interincisal_opening_mm"] == 40.0
    assert decoded["thresholds"]["posterior_warning_margin_mm"] == 5.0
    assert decoded["thresholds"]["min_radial_clearance_mm"] == 0.05
    assert decoded["thresholds"]["max_radial_clearance_mm"] == 0.3


def test_dental_diameter_symbol_and_step_code_refs_and_lookup_validation() -> None:
    bundle = _make_verified_bundle(
        implants=[{"component": "implant", "ref": "\u00d83.8-10", "diameter_mm": 3.8, "length_mm": 10.0}],
        drill_kit=_declared({
            "kit_ref": "ALPHA-KIT-DIA",
            "compatible_implant_refs": ["\u00d83.8-10"],
            "compatible_sleeve_refs": ["ALPHA-SLV-50"],
            "available_drill_lengths_mm": [20.0],
            "handpiece_head_height_mm": 15.0,
            "key_od_mm": 4.8,
            "key_id_mm": 4.0,
            "drill_protocol": [
                {
                    "implant_ref": "\u00d83.8-10",
                    "sleeve_ref": "ALPHA-SLV-50",
                    "steps": [
                        {"drill_ref": "A-DRL-1", "role": "pilot", "diameter_mm": 2.0},
                        {"drill_ref": "A-DRL-2", "role": "twist", "diameter_mm": 3.0},
                        {"drill_ref": "A-DRL-3", "role": "final", "diameter_mm": 3.8},
                    ],
                }
            ],
        }, working=20.0),
    )
    matrix = build_kit_compatibility_matrix([bundle])
    hits = matrix.lookup_compatible_kits("\u00d83.8-10")
    assert len(hits) == 1
    assert hits[0].compatible is True
    with pytest.raises(KitCompatibilityError) as exc_info:
        matrix.lookup_compatible_kits("\u00d83.8-10", max_opening_mm=True)  # type: ignore[arg-type]
    assert exc_info.value.code == "INVALID_NUMERIC_TYPE"
    with pytest.raises(KitCompatibilityError) as exc_info2:
        matrix.lookup_compatible_kits("0912345678")
    assert exc_info2.value.code == "PHI_DETECTED"
    assert "0912345678" not in str(exc_info2.value)


def test_bsr_r20_r31_and_slicer_fsp_pin_separation() -> None:
    # R-20 / R-31: handpiece short_mm/long_mm are driver settings, never head height.
    b_hp = _make_verified_bundle()
    b_hp["drill_kit"].pop("handpiece_head_height_mm")
    b_hp["drill_kit"]["handpiece"] = {
        "ref": "ALPHA-HP-1",
        "kit_ref": "ALPHA-KIT-1",
        "short_mm": 20.0,
        "long_mm": 28.0,
        "source": "TEST-IFU",
    }
    combo = _find_combo(build_kit_compatibility_matrix([b_hp]), "ALPHA-IMP-4010", "ALPHA-SLV-50", "ALPHA-KIT-1")
    assert combo.compatible is False
    assert "HANDPIECE_HEAD_HEIGHT_MISSING" in combo.reason_codes
    assert combo.handpiece_head_height_mm is None
    assert combo.total_vertical_clearance_mm is None

    # Slicer-FSP parity (R-10 §3): fixation_pin must never enter catalog.items as an implant.
    b_pin = _make_verified_bundle()
    b_pin["items"].append(
        {
            "component": "fixation_pin",
            "ref": "ALPHA-PIN-2010",
            "diameter_mm": 2.0,
            "length_mm": 10.0,
        }
    )
    with pytest.raises(KitCompatibilityError) as exc_pin:
        build_kit_compatibility_matrix([b_pin])
    assert exc_pin.value.code == "INVALID_ITEM"


# ---------------------------------------------------------------------------
# 8. Adversarial pre-audit regressions (F06, bypasses, tip/actual opening, key/stop)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "mutator,secret_token",
    [
        (lambda b: b.update({"source_note": "Target 850 HU dense bone"}), "850 HU"),
        (lambda b: b.update({"source_note": "Misch D2 site"}), "Misch D2"),
        (lambda b: b.update({"bone_density_hu": 950}), "950"),
        (lambda b: b["drill_kit"]["drill_protocol"][0]["steps"][0].update({"drill_ref": "A-D1"}), "A-D1"),
        (lambda b: b["drill_kit"]["drill_protocol"][0]["steps"][1].update({"role": "cortical bone"}), "cortical bone"),
        (lambda b: b["drill_kit"].update({"drill_roles": ["cortical bone"]}), "cortical bone"),
        (lambda b: b.update({"source_note": "cortical density"}), "cortical density"),
    ],
)
def test_f06_density_claims_blocked_zero_echo_even_in_demo_mode(mutator: Any, secret_token: str) -> None:
    for req_verified in (True, False):
        bundle = _make_verified_bundle()
        mutator(bundle)
        with pytest.raises(KitCompatibilityError) as exc_info:
            build_kit_compatibility_matrix([bundle], require_verified_vendor=req_verified)
        assert exc_info.value.code == "F06_DENSITY_CLAIM_DETECTED"
        assert secret_token not in str(exc_info.value)

    matrix = build_kit_compatibility_matrix([_make_verified_bundle()])
    with pytest.raises(KitCompatibilityError) as exc_lookup:
        matrix.lookup_compatible_kits("850 HU")
    assert exc_lookup.value.code == "F06_DENSITY_CLAIM_DETECTED"
    assert "850 HU" not in str(exc_lookup.value)


@pytest.mark.parametrize(
    "mutator",
    [
        lambda b: b["items"][0].update({"_note": "SYNTHETIC_BYPASS"}),
        lambda b: b["drill_kit"].update({"_synthetic": True}),
        lambda b: b["drill_kit"].update({"is_synthetic": True}),
        lambda b: b["drill_kit"].update({"demo_only": True}),
        lambda b: b["items"][0].update({"verification_status": "UNVERIFIED"}),
        lambda b: b.update({"template_status": "TEMPLATE"}),
        lambda b: b.update({"source_note": "MY_UNVERIFIED_CATALOG"}),
        lambda b: b["provenance"].pop("verified_by"),
        lambda b: b["provenance"].pop("verified_at"),
        lambda b: (b.pop("provenance"), b.update({"human_verified": True})),
        lambda b: b["provenance"].update({"verified_by": "DR-GPT4"}),
        lambda b: b["provenance"].update({"verified_by": "DeepSeek-Bot"}),
        lambda b: b["provenance"].update({"verified_by": "DR-AUDITOR\u200b"}),
        lambda b: b["provenance"].update({"verified_at": "2026-12-19\u200b"}),
    ],
)
def test_synthetic_catalog_bypass_vectors_blocked(mutator: Any) -> None:
    bundle = _make_verified_bundle()
    mutator(bundle)
    with pytest.raises(KitCompatibilityError) as exc_info:
        build_kit_compatibility_matrix([bundle])
    assert exc_info.value.code == "SYNTHETIC_CATALOG_BLOCKED"


def test_root_readme_dict_units_bypass_blocked() -> None:
    bundle = _make_verified_bundle()
    bundle["_README"] = {"units": "cm"}
    with pytest.raises(KitCompatibilityError) as exc_info:
        build_kit_compatibility_matrix([bundle])
    assert exc_info.value.code == "INVALID_UNITS"


def test_tip_length_and_actual_drill_length_enforce_mouth_opening() -> None:
    # implant 10 + offset 5 + height 4 + lip 0.5 = 19.5; + tip 1.0 = 20.5; + hp 20.0 = 40.5 > 40.0
    b_tip = _make_verified_bundle(
        sleeves=[
            {
                "component": "sleeve",
                "ref": "ALPHA-SLV-50",
                "inner_diameter_mm": 5.0,
                "outer_diameter_mm": 6.0,
                "height_mm": 4.0,
                "offset_mm": 5.0,
                "lip": {"diameter_mm": 6.6, "height_mm": 0.5},
            }
        ],
        drill_kit=_declared({
            "kit_ref": "ALPHA-KIT-1",
            "compatible_implant_refs": ["ALPHA-IMP-4010"],
            "compatible_sleeve_refs": ["ALPHA-SLV-50"],
            "available_drill_lengths_mm": [21.0],
            "drill_tip_length_mm": 1.0,
            "handpiece_head_height_mm": 20.0,
            "key_od_mm": 4.8,
            "final_drill_diameter_mm": 4.0,
        }, working=21.0),
    )
    c_tip = _find_combo(build_kit_compatibility_matrix([b_tip]), "ALPHA-IMP-4010", "ALPHA-SLV-50", "ALPHA-KIT-1")
    assert c_tip.compatible is False
    assert c_tip.total_vertical_clearance_exact == "81/2"  # 40.5 exact
    assert c_tip.mouth_opening_feasibility == "INSUFFICIENT_OPENING"
    assert "MOUTH_OPENING_INSUFFICIENT" in c_tip.reason_codes

    # Nominal fits (19.5 + 20.0 = 39.5 <= 40.0), but shortest available drill 20.2 -> 40.2 > 40.0 blocks!
    b_act = _make_verified_bundle(
        drill_kit=_declared({
            "kit_ref": "ALPHA-KIT-1",
            "compatible_implant_refs": ["ALPHA-IMP-4010"],
            "compatible_sleeve_refs": ["ALPHA-SLV-50"],
            "available_drill_lengths_mm": [20.2],
            "drill_tip_length_mm": 0.5,
            "handpiece_head_height_mm": 20.0,
            "key_od_mm": 4.8,
            "final_drill_diameter_mm": 4.0,
        }, working=20.2)
    )
    c_act = _find_combo(
        build_kit_compatibility_matrix([b_act], stop_tolerance_mm=1.0),
        "ALPHA-IMP-4010",
        "ALPHA-SLV-50",
        "ALPHA-KIT-1",
    )
    assert c_act.compatible is False
    assert c_act.total_vertical_clearance_exact == "79/2"  # 39.5
    assert c_act.actual_vertical_clearance_exact == "201/5"  # 40.2
    assert "SELECTED_DRILL_EXCEEDS_OPENING" in c_act.warning_codes
    assert "MOUTH_OPENING_INSUFFICIENT" in c_act.reason_codes

    # lookup_compatible_kits enforces actual_vertical_clearance_exact too.
    m_cap = build_kit_compatibility_matrix([b_act], max_interincisal_opening_mm=42.0, stop_tolerance_mm=1.0)
    assert m_cap.lookup_compatible_kits("ALPHA-IMP-4010", max_opening_mm=Fraction(401, 10)) == ()
    assert len(m_cap.lookup_compatible_kits("ALPHA-IMP-4010", max_opening_mm=Fraction(201, 5))) == 1


def test_drill_key_deviation_sum_keyless_od_guard_and_jam_returns_none() -> None:
    # key-to-sleeve radial = (5.0 - 4.8)/2 = 0.1; drill-to-key radial = (4.2 - 4.0)/2 = 0.1.
    # Total radial play = 0.2; free_dist = 15.0; sleeve_h = 4.0 -> 0.2 + 15.0 * (0.4 / 4.0) = 1.7 mm.
    bundle = _make_verified_bundle()
    c_key = _find_combo(build_kit_compatibility_matrix([bundle]), "ALPHA-IMP-4010", "ALPHA-SLV-50", "ALPHA-KIT-1")
    assert c_key.compatible is True
    assert c_key.max_apical_lateral_deviation_mm == pytest.approx(1.7, abs=1e-12)

    # Without key_id_mm, drill >= key_od_mm is physically impossible -> DRILL_EXCEEDS_KEY_ID & deviation None.
    b_keyless = _make_verified_bundle()
    b_keyless["items"][0]["diameter_mm"] = 5.0
    b_keyless["drill_kit"].pop("key_id_mm")
    b_keyless["drill_kit"]["drill_protocol"][0]["steps"][-1]["diameter_mm"] = 4.8
    c_keyless = _find_combo(build_kit_compatibility_matrix([b_keyless]), "ALPHA-IMP-4010", "ALPHA-SLV-50", "ALPHA-KIT-1")
    assert c_keyless.compatible is False
    assert "DRILL_EXCEEDS_KEY_ID" in c_keyless.reason_codes
    assert c_keyless.max_apical_lateral_deviation_mm is None

    # Direct drill line-to-line jam (5.0 == sleeve_id) -> deviation must be None, never 0.0.
    b_jam = _make_verified_bundle(
        implants=[{"component": "implant", "ref": "IMP-JAM", "diameter_mm": 5.5, "length_mm": 10.0}],
        drill_kit={
            "kit_ref": "KIT-JAM",
            "compatible_implant_refs": ["IMP-JAM"],
            "compatible_sleeve_refs": ["ALPHA-SLV-50"],
            "available_drill_lengths_mm": [19.0],
            "handpiece_head_height_mm": 12.0,
            "final_drill_diameter_mm": 5.0,
        },
    )
    c_jam = _find_combo(build_kit_compatibility_matrix([b_jam]), "IMP-JAM", "ALPHA-SLV-50", "KIT-JAM")
    assert c_jam.compatible is False
    assert "DRILL_EXCEEDS_SLEEVE_ID" in c_jam.reason_codes
    assert c_jam.max_apical_lateral_deviation_mm is None


def test_step_overlength_orphan_collar_handpiece_mismatch_and_catalog_ref_guards() -> None:
    # Step working_length 25.0 is listed in available_drill_lengths_mm, yet exceeds required+stop_tolerance.
    b_step = _make_verified_bundle()
    b_step["drill_kit"]["available_drill_lengths_mm"] = [19.0, 25.0]
    b_step["drill_kit"]["drill_protocol"][0]["steps"][-1]["working_length_mm"] = 25.0
    c_step = _find_combo(build_kit_compatibility_matrix([b_step]), "ALPHA-IMP-4010", "ALPHA-SLV-50", "ALPHA-KIT-1")
    assert "DRILL_LENGTH_OUT_OF_STOP_TOLERANCE" in c_step.reason_codes
    assert c_step.actual_vertical_clearance_exact == "40"  # 25.0 + 15.0

    # Orphan collar_height_mm without working_length_mm disagrees with matched stop_collar_h (0.0).
    b_collar = _make_verified_bundle()
    b_collar["drill_kit"]["drill_protocol"][0]["steps"][-1]["collar_height_mm"] = 0.4
    c_collar = _find_combo(build_kit_compatibility_matrix([b_collar]), "ALPHA-IMP-4010", "ALPHA-SLV-50", "ALPHA-KIT-1")
    assert "DRILL_PROTOCOL_INVALID" in c_collar.reason_codes

    # Kit final_drill_diameter_mm smaller than protocol final drill -> DRILL_PROTOCOL_INVALID.
    b_conflict_d = _make_verified_bundle()
    b_conflict_d["drill_kit"]["final_drill_diameter_mm"] = 3.5
    c_conflict_d = _find_combo(build_kit_compatibility_matrix([b_conflict_d]), "ALPHA-IMP-4010", "ALPHA-SLV-50", "ALPHA-KIT-1")
    assert "DRILL_PROTOCOL_INVALID" in c_conflict_d.reason_codes

    # Handpiece kit_ref mismatch -> INVALID_HANDPIECE.
    b_hp_kit = _make_verified_bundle()
    b_hp_kit["drill_kit"]["handpiece"] = {"kit_ref": "OTHER-KIT", "head_height_mm": 15.0}
    with pytest.raises(KitCompatibilityError) as e_hpk:
        build_kit_compatibility_matrix([b_hp_kit])
    assert e_hpk.value.code == "INVALID_HANDPIECE"

    # Conflicting handpiece head height declarations -> INVALID_HANDPIECE.
    b_hp_diff = _make_verified_bundle()
    b_hp_diff["drill_kit"]["handpiece"] = {"kit_ref": "ALPHA-KIT-1", "head_height_mm": 16.0}
    with pytest.raises(KitCompatibilityError) as e_hpd:
        build_kit_compatibility_matrix([b_hp_diff])
    assert e_hpd.value.code == "INVALID_HANDPIECE"

    # Item / component catalog_ref mismatch -> INVALID_ITEM / INVALID_COMPONENT.
    b_icr = _make_verified_bundle()
    b_icr["items"][0]["catalog_ref"] = "WRONG-REF"
    with pytest.raises(KitCompatibilityError) as e_icr:
        build_kit_compatibility_matrix([b_icr])
    assert e_icr.value.code == "INVALID_ITEM"

    b_ccr = _make_verified_bundle()
    b_ccr["components"][0]["catalog_ref"] = "WRONG-SLV"
    with pytest.raises(KitCompatibilityError) as e_ccr:
        build_kit_compatibility_matrix([b_ccr])
    assert e_ccr.value.code == "INVALID_COMPONENT"

    # Same-vendor cross-bundle catalog_version mismatch -> CROSS_KIT_MISMATCH.
    b_old = _make_verified_bundle(catalog_version="2025.0", drill_kits=[])
    b_old.pop("drill_kit", None)
    b_old["components"] = []
    b_new = _make_verified_bundle(catalog_version="2026.1", implants=[])
    m_ver = build_kit_compatibility_matrix([b_old, b_new])
    c_ver = _find_combo(m_ver, "ALPHA-IMP-4010", "ALPHA-SLV-50", "ALPHA-KIT-1")
    assert "CROSS_KIT_MISMATCH" in c_ver.reason_codes

    # Overlong numeric string in lookup_compatible_kits fails closed.
    with pytest.raises(KitCompatibilityError) as e_str:
        m_ver.lookup_compatible_kits("ALPHA-IMP-4010", max_opening_mm="1/" + "9" * 80)
    assert e_str.value.code == "NUMERIC_OUT_OF_RANGE"


