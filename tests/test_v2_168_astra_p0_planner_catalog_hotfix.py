"""V2-168-P0-PLANNER-CATALOG: Regression suite closing all 10 Astra XA-VERIFY-FIXES (@ 83bbea4)
findings across ivn/planner.py, ivn/catalog.py, ivn/catalog_select.py, and ivn/plan_default.py.

Covers:
  - Astra P0-01: Planner resolves CatalogReview / ReviewedImplant geometry BEFORE ROI/solid & mask clearance (Probe S).
  - Astra P0-04 + P2-21: Preserve platform_diameter_mm, collar_height_mm, apical_diameter_mm alias across
    load_catalog / ParametricImplantSpec.from_entry AND construct true tapered + wider-collar solid in planner (Probe L/K).
  - Astra P1-06: Reject MappingProxyType({"frame": "RAS"}) in planner volume validation (Probe P).
  - Astra P1-07: Preserve component & reject non-implant components (component="pin") in planner & plan_default (Probe L).
  - Astra P1-08: Reject conflicting nested units (e.g. units="cm" on item or drill step) before L6 unlock (Probe K).
  - Astra P1-12: Harden scan_catalog_phi for numeric DICOM tags ((0010,0010)=QA, 00100010, 0010:0010),
    dotted abbreviations (D.O.B=1990), and combining enclosing marks (P\\u20ddatientName=QA) (Probe K).
  - Astra P1-13: Public CatalogItem still rejects wider apex while test_v2_125 Ø3->6 regression runs & passes.
  - Astra P2-15: Exact cross-product _cylinder_fov_gap_mm / _cylinder_in_fov_analytic precision at tangency & tilt (Probe P).
  - Astra P2-18: plan_default rejects bool, numeric string, and non-finite planned_size with PlanningPresetError (Probe P).
  - Astra P2-20 & P2-22: build_parametric_implant_mesh rejects scaled pose diag(1.00004,1,1,1) AND
    select_catalog_refs normalizes/strips ref ("A" vs " A ") before uniqueness checks (Probe K).
"""
from __future__ import annotations

import ast
from dataclasses import replace
import math
import os
from pathlib import Path
import sys
from types import MappingProxyType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ivn.canal import CanalPath
from ivn.catalog import (
    CatalogError,
    CatalogItem,
    CatalogReview,
    ReviewedImplant,
    generate_commercial_catalog_template,
    load_catalog,
    scan_catalog_phi,
    scan_placeholder_markers,
    validate_commercial_catalog_bundle,
)
from ivn.catalog_select import (
    CatalogSelectError,
    ParametricImplantSpec,
    build_parametric_implant_mesh,
    select_catalog_refs,
)
from ivn.decision import Constraint
from ivn.geom.dicom_io import Volume
from ivn.geom.grid import LabelMap
from ivn.multi_implant import ImplantSolid
from ivn.plan_default import PlanningPresetError, PlanningPresets, plan_default, planned_size_for_fdi
from ivn.planner import (
    AnatomyMasks,
    CatalogMetadata,
    MeasurementConfig,
    PlannerConfig,
    PlannerError,
    PlannerInput,
    ProstheticTarget,
    SearchGridConfig,
    _cylinder_fov_gap_mm,
    _cylinder_in_fov_analytic,
    plan_with_diagnostics,
)
from ivn.safety_link import CanalSafetyConfig, PairSafetyConfig, SafetyLinkConfig, SafetyLinkError, measure_safety
from scripts.check_portability import scan_file
from tests import test_v2_125_planner_p0_apex_drill_safety_astra_hotfix as p125
from tests import test_v2_139_catalog_l6_and_select_p0_astra_hotfix as t139


# =============================================================================
# 1. Astra P0-01 — Probe S: Review-only wider apex resolved BEFORE mask clearance
# =============================================================================


def test_p0_01_probe_s_review_apex_resolved_before_mask_clearance_and_rejected() -> None:
    vol = p125._make_volume()
    mask = p125._line_mask(vol, 12.5, 14.5)
    review = CatalogReview("1", (), (ReviewedImplant("r", 3.0, 6.0, 10.0),), (), None, None)
    path = CanalPath([[10.0, 5.0, 22.0], [10.0, 15.0, 22.0]], 0.25)
    safety = SafetyLinkConfig(canal=CanalSafetyConfig(path, None), catalog_review=review)

    # Mode "explicit": item declares apex_diameter_mm=6.0 explicitly
    it_explicit = SimpleNamespace(
        ref="r",
        manufacturer="M",
        model="X",
        kind="standard",
        platform="P",
        diameter_mm=3.0,
        length_mm=10.0,
        apex_diameter_mm=6.0,
    )
    # Mode "review": item omits apex_diameter_mm; matching review says Ø3 -> Ø6
    it_review = SimpleNamespace(
        ref="r",
        manufacturer="M",
        model="X",
        kind="standard",
        platform="P",
        diameter_mm=3.0,
        length_mm=10.0,
    )

    c_exp = plan_with_diagnostics(
        p125._make_p(vol=vol, catalog=(it_explicit,), mandibular_canal=mask, safety=safety)
    ).candidates[0]
    c_rev = plan_with_diagnostics(
        p125._make_p(vol=vol, catalog=(it_review,), mandibular_canal=mask, safety=safety)
    ).candidates[0]

    for cand in (c_exp, c_rev):
        assert cand.metrics["clearance_canal_mm"] == pytest.approx(0.0, abs=1e-9)
        assert cand.metrics["clearance_canal_effective_mm"] == pytest.approx(0.0, abs=1e-9)
        assert cand.metrics["collision_canal"] is True
        canal_keys = [k for k in cand.metrics if "canal" in k]
        rules = [
            Constraint(f"c{i}", k, ">=", 0.25, source="fixture")
            if k.startswith("clearance")
            else Constraint(f"f{i}", k, "==", False, source="fixture")
            for i, k in enumerate(canal_keys)
        ]
        dec = p125._decide_single(cand, rules, "clearance_canal_mm")
        assert dec.presented == []
        assert cand.id in dec.rejected

    # Conflicting explicit apex vs review MUST fail closed with SafetyLinkError
    it_conflict = SimpleNamespace(
        ref="r",
        manufacturer="M",
        model="X",
        kind="standard",
        platform="P",
        diameter_mm=3.0,
        length_mm=10.0,
        apex_diameter_mm=3.0,
    )
    with pytest.raises(SafetyLinkError, match="apex_diameter_mm"):
        plan_with_diagnostics(
            p125._make_p(vol=vol, catalog=(it_conflict,), mandibular_canal=mask, safety=safety)
        )


# =============================================================================
# 2. Astra P0-04 + P2-21 — Probe L & K: Collar & apical_diameter_mm preserved
# =============================================================================


def test_p0_04_probe_l_wider_coronal_collar_preserved_and_catches_canal_collision(
    tmp_path: Path,
) -> None:
    vol = p125._make_volume()
    cat, kit = t139._valid_commercial_bundle()
    row = cat["items"][0]
    row.update(platform_diameter_mm=8.0, collar_height_mm=2.0)

    rep = t139._run_bundle(tmp_path, cat, kit, tag="probe_l_collar")
    assert rep["status"] == "READY_FOR_L6" and rep["clinic_unlock_allowed"] is True

    loaded_item = load_catalog(tmp_path / "probe_l_collar_cat.json")[0]
    assert loaded_item.platform_diameter_mm == pytest.approx(8.0)
    assert loaded_item.collar_height_mm == pytest.approx(2.0)
    assert ParametricImplantSpec.from_entry(row).radius_at_depth(0.5) == pytest.approx(3.5, abs=1e-12)
    assert ParametricImplantSpec.from_entry(loaded_item).radius_at_depth(0.5) == pytest.approx(3.5, abs=1e-12)

    # M(13.0, 5.5) sits 3.0 mm off axis at depth 0.5 mm where collar radius is 3.5 mm -> collision!
    canal_collar_hit = p125._line_mask(vol, 13.0, 5.5)
    rules = [
        Constraint("c", "clearance_canal_mm", ">=", 0.25, source="fixture"),
        Constraint("f", "collision_canal", "==", False, source="fixture"),
    ]
    for obj in (loaded_item, SimpleNamespace(**row)):
        inp = p125._make_p(vol=vol, catalog=(obj,), mandibular_canal=canal_collar_hit)
        cand = plan_with_diagnostics(inp).candidates[0]
        assert cand.metrics["in_catalog"] is True
        assert cand.metrics["clearance_canal_mm"] == pytest.approx(0.0, abs=1e-9)
        assert cand.metrics["collision_canal"] is True
        dec = p125._decide_single(cand, rules, "clearance_canal_mm")
        assert dec.presented == []
        assert cand.id in dec.rejected

    # Control: mask at M(13.8, 12.0) (depth 7 mm, well below 2 mm collar where body radius is 2.0 mm) is clear!
    canal_body_clear = p125._line_mask(vol, 13.8, 12.0)
    cand_clear = plan_with_diagnostics(
        p125._make_p(vol=vol, catalog=(loaded_item,), mandibular_canal=canal_body_clear)
    ).candidates[0]
    assert cand_clear.metrics["collision_canal"] is False
    assert cand_clear.metrics["clearance_canal_mm"] is not None and cand_clear.metrics["clearance_canal_mm"] > 0.5


def test_p2_21_probe_k_apical_diameter_alias_and_platform_preserved_on_load(tmp_path: Path) -> None:
    cat, kit = t139._valid_commercial_bundle()
    row = cat["items"][0]
    row.update(apex_diameter_mm=None, apical_diameter_mm=3.0, platform_diameter_mm=6.0)
    rep = t139._run_bundle(tmp_path, cat, kit, tag="probe_k_alias")
    assert rep["status"] == "READY_FOR_L6" and rep["clinic_unlock_allowed"] is True

    loaded = load_catalog(tmp_path / "probe_k_alias_cat.json")[0]
    spec_raw = ParametricImplantSpec.from_entry(row)
    spec_loaded = ParametricImplantSpec.from_entry(loaded)
    assert spec_raw.apical_diameter_mm == pytest.approx(3.0)
    assert spec_loaded.apical_diameter_mm == pytest.approx(3.0)
    assert spec_loaded.platform_diameter_mm == pytest.approx(6.0)
    assert spec_loaded.collar_height_mm == pytest.approx(0.5)


# =============================================================================
# 3. Astra P1-06 — Probe P: MappingProxyType({"frame": "RAS"}) rejected
# =============================================================================


def test_p1_06_probe_p_mapping_proxy_ras_rejected_by_planner() -> None:
    vol_ras = replace(p125._make_volume(), provenance=MappingProxyType({"frame": "RAS"}))
    with pytest.raises(PlannerError, match="CBCT_LPS|frame|RAS"):
        plan_with_diagnostics(p125._make_p(vol=vol_ras))

    vol_lps = replace(p125._make_volume(), provenance=MappingProxyType({"frame": "CBCT_LPS"}))
    out = plan_with_diagnostics(p125._make_p(vol=vol_lps))
    assert len(out.candidates) == 1


# =============================================================================
# 4. Astra P1-07 — Probe L: Non-implant component ("pin") rejected everywhere
# =============================================================================


@pytest.mark.parametrize("bad_component", ["pin", "sleeve", "abutment", 123, False])
def test_p1_07_probe_l_non_implant_component_rejected_in_planner_and_plan_default(
    bad_component: Any,
) -> None:
    vol = p125._make_volume()
    cat, _kit = t139._valid_commercial_bundle()
    row = dict(cat["items"][0], component=bad_component)
    pin_obj = SimpleNamespace(**row)
    inp = p125._make_p(vol=vol, catalog=(pin_obj,))

    with pytest.raises(PlannerError, match="component"):
        plan_with_diagnostics(inp)

    with pytest.raises((PlannerError, CatalogSelectError)):
        plan_default(inp, planned_size=(4.0, 10.0), refine_method="none")

    with pytest.raises(CatalogSelectError):
        select_catalog_refs([pin_obj], 4.0, 10.0)


# =============================================================================
# 5. Astra P1-08 — Probe K: Conflicting nested units ("cm") block L6 unlock
# =============================================================================


@pytest.mark.parametrize("where", ["item", "step", "protocol", "component", "handpiece", "drill_stop"])
def test_p1_08_probe_k_conflicting_nested_units_block_l6_and_load(
    tmp_path: Path, where: str
) -> None:
    cat, kit = t139._valid_commercial_bundle()
    if where == "item":
        cat["items"][0]["units"] = "cm"
    elif where == "step":
        kit["drill_protocol"][0]["steps"][0]["units"] = "cm"
    elif where == "protocol":
        kit["drill_protocol"][0]["units"] = "cm"
    elif where == "component":
        cat["components"][0]["units"] = "cm"
    elif where == "handpiece":
        kit["handpiece"]["units"] = "cm"
    elif where == "drill_stop":
        kit["drill_stop"]["units"] = "cm"

    rep = t139._run_bundle(tmp_path, cat, kit, tag=f"units_{where}")
    assert rep["status"] != "READY_FOR_L6"
    assert rep["clinic_unlock_allowed"] is False
    assert any(e["code"] == "INVALID_UNITS" for e in rep["errors"])

    if where == "item":
        with pytest.raises(CatalogError, match="đơn vị|units"):
            load_catalog(tmp_path / f"units_{where}_cat.json")


# =============================================================================
# 6. Astra P1-12 — Probe K: Hardened scan_catalog_phi (zero-FP Vietnamese)
# =============================================================================


@pytest.mark.parametrize(
    "bad_text",
    [
        "(0010,0010)=QA",
        "00100010",
        "0010:0010",
        "D.O.B=1990",
        "P\u20ddatientName=QA",
        "PatientName=QA",
        "M.R.N=9911",
    ],
)
def test_p1_12_probe_k_catalog_phi_blocks_numeric_dicom_dotted_and_enclosing_marks(
    tmp_path: Path, bad_text: str
) -> None:
    findings = scan_catalog_phi({"source_note": bad_text})
    assert len(findings) >= 1
    assert bad_text not in str(findings)

    cat, kit = t139._valid_commercial_bundle()
    cat["source_note"] = bad_text
    rep = t139._run_bundle(tmp_path, cat, kit, tag="phi_probe")
    assert rep["status"] != "READY_FOR_L6"
    assert rep["clinic_unlock_allowed"] is False


@pytest.mark.parametrize(
    "clean_text",
    [
        "Hàm dưới: răng 46",
        "Verified disposable test brochure rev 1",
        "Tài liệu kỹ thuật trụ cấy ghép CBCT_LPS (mm) phiên bản 2026.12",
    ],
)
def test_p1_12_clean_vietnamese_and_technical_catalog_notes_still_pass(clean_text: str) -> None:
    assert scan_catalog_phi({"source_note": clean_text}) == []


# =============================================================================
# 7. Astra P1-13 — Public CatalogItem still rejects wider apex
# =============================================================================


def test_p1_13_public_catalog_item_still_rejects_wider_apex() -> None:
    with pytest.raises(CatalogError, match="apex_diameter_mm"):
        CatalogItem("M", "X", "r", 3.0, 10.0, "standard", "P", 6.0)


# =============================================================================
# 8. Astra P2-15 — Probe P: Exact cross-product cylinder FOV gap precision
# =============================================================================


def test_p2_15_probe_p_cylinder_fov_tangency_and_tilted_precision() -> None:
    # Exact flush end disk has margin 0 and inside=True at BOTH angle=0 and angle=20!
    for angle in (0, 20, 37, 73):
        aff = np.eye(4, dtype=np.float64)
        aff[:3, :3] = Rotation.from_euler("xyz", [angle, 31, 53], degrees=True).as_matrix()
        inv_aff = np.linalg.inv(aff)
        p0 = tuple(float(v) for v in (aff[:3, :3] @ np.array([5.0, 5.0, 0.0])))
        p1 = tuple(float(v) for v in (aff[:3, :3] @ np.array([5.0, 5.0, 10.0])))
        gap = _cylinder_fov_gap_mm(p0, p1, 2.0, (20, 20, 20), inv_aff)
        assert abs(gap) < 1e-12, (angle, gap)
        assert _cylinder_in_fov_analytic(p0, p1, 2.0, (20, 20, 20), inv_aff) is True

    # Small tilt: exact cross-product projection gives 1e-9 - 2e-8 = -1.9e-8 mm -> outside (False)!
    args = ((1e-9, 5.0, 5.0), (10.0 + 1e-9, 5.0 + 1e-7, 5.0), 2.0, (20, 20, 20), np.eye(4))
    gap_tilt = _cylinder_fov_gap_mm(*args)
    assert gap_tilt == pytest.approx(-1.9e-8, abs=1e-12)
    assert _cylinder_in_fov_analytic(*args) is False


# =============================================================================
# 9. Astra P2-18 — Probe P: plan_default rejects invalid planned_size types
# =============================================================================


@pytest.mark.parametrize(
    "bad_size",
    [
        (True, 10.0),
        (4.0, False),
        ("3", 10.0),
        (4.0, "10"),
        (3.0, float("nan")),
        (float("inf"), 10.0),
        (-3.0, 10.0),
        (0.0, 10.0),
        "4x10",
    ],
)
def test_p2_18_probe_p_plan_default_rejects_invalid_planned_size(bad_size: Any) -> None:
    with pytest.raises(PlanningPresetError):
        plan_default(p125._make_p(), planned_size=bad_size, refine_method="none")


# =============================================================================
# 10. Astra P2-20 & P2-22 — Probe K: Scaled mesh pose & ref whitespace uniqueness
# =============================================================================


def test_p2_20_and_p2_22_probe_k_scaled_pose_and_stripped_ref_uniqueness() -> None:
    cat, _kit = t139._valid_commercial_bundle()
    row = cat["items"][0]

    # P2-20: Non-rigid scaled pose diag(1.00004, 1, 1, 1) MUST be rejected!
    with pytest.raises(CatalogSelectError):
        build_parametric_implant_mesh(row, pose_lps=np.diag([1.00004, 1.0, 1.0, 1.0]))

    # Proper rigid rotation control still succeeds!
    pose_ok = np.eye(4, dtype=np.float64)
    pose_ok[:3, :3] = Rotation.from_euler("xyz", [20, 31, 53], degrees=True).as_matrix()
    mesh = build_parametric_implant_mesh(row, pose_lps=pose_ok)
    assert mesh.is_watertight is True and mesh.euler_characteristic == 2

    # P2-22: Raw refs "A" and " A " normalize to identical ref "A" and MUST raise duplicate error!
    dup_items = [SimpleNamespace(**dict(row, ref="A")), SimpleNamespace(**dict(row, ref=" A "))]
    for method in ("bsr_euclid", "ivn_maxscore"):
        kw = (
            dict(rel_tol_d=0.5, rel_tol_l=0.5, allow_wider=True, allow_longer=True)
            if method == "ivn_maxscore"
            else {}
        )
        with pytest.raises(CatalogSelectError, match="trùng ref"):
            select_catalog_refs(dup_items, 4.0, 10.0, method=method, **kw)

    # Single trimmed ref returns normalized "A" matching ParametricImplantSpec.from_entry
    single = select_catalog_refs([SimpleNamespace(**dict(row, ref=" A "))], 4.0, 10.0)
    assert single[0].ref == "A"
    assert ParametricImplantSpec.from_entry(dict(row, ref=" A ")).catalog_ref == "A"


# =============================================================================
# 11. R2 Audit Closures (AUDIT-P0-01, AUDIT-P0-02, AUDIT-P1-01..04, P2-01..03, P3)
# =============================================================================


def test_audit_p0_01_clinical_02mm_160cube_collar_rim_hit_and_near_collar_fallback_proof() -> None:
    """AUDIT-P0-01: On 0.2 mm 160^3 CBCT (default MeasurementConfig), fallback must NEVER drop collar c_pts."""
    vol = Volume(
        np.zeros((160, 160, 160), dtype=np.int16),
        np.diag([0.2, 0.2, 0.2, 1.0]),
        (0.2, 0.2, 0.2),
        "FINE_HIT",
        {"frame": "CBCT_LPS"},
    )
    bone = LabelMap(np.ones(vol.data.shape, dtype=bool), vol.affine)
    it = CatalogItem(
        "M",
        "X",
        "COL1",
        4.0,
        10.0,
        "standard",
        "P",
        apex_diameter_mm=3.0,
        platform_diameter_mm=8.0,
        collar_height_mm=2.0,
    )

    def _run_at(platform_x: float, canal_i: int) -> Any:
        canal = np.zeros(vol.data.shape, dtype=bool)
        canal[50, 80, canal_i] = True
        inp = PlannerInput(
            case_ref="FINE_HIT",
            volume=vol,
            masks=AnatomyMasks(bone=bone, mandibular_canal=LabelMap(canal, vol.affine)),
            prosthetic=ProstheticTarget(46, (platform_x, 16.0, 10.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)),
            catalog=(it,),
            catalog_meta=CatalogMetadata("T", "1", p125.REVIEWER, "synth"),
            config=PlannerConfig(
                SearchGridConfig((0.0,), (0.0,), (0.0,), (0.0,), (), 4),
                MeasurementConfig("1", p125.REVIEWER, 1.0, 0.0),
            ),
        )
        return plan_with_diagnostics(inp).candidates[0]

    # Case 1: Surface-hit collision (x_rim=19.95 intersects canal voxel [19.90, 20.10] centered at x=20.00)
    cand_hit = _run_at(15.95, 100)
    assert cand_hit.metrics["collision_canal"] is True
    assert cand_hit.metrics["clearance_canal_mm"] == pytest.approx(0.0, abs=1e-9)
    assert cand_hit.metrics["clearance_canal_effective_mm"] == pytest.approx(0.0, abs=1e-9)
    dec = p125._decide_single(
        cand_hit,
        [
            Constraint("c", "clearance_canal_mm", ">=", 1.5, source="f"),
            Constraint("f", "collision_canal", "==", False, source="f"),
        ],
        "clearance_canal_mm",
    )
    assert dec.presented == []
    assert cand_hit.id in dec.rejected

    # Case 2: Near-collar gap 0.2 mm (x_rim=20.00 vs voxel center x=20.20, index i=101) -> conservative bound <= 0.2
    cand_near = _run_at(16.00, 101)
    assert cand_near.metrics["clearance_canal_mm"] is not None
    assert cand_near.metrics["clearance_canal_mm"] <= 0.2

    # Case 3: Collar gap 1.0 mm (x_rim=20.00 vs voxel center x=21.00, index i=105) -> conservative bound <= 1.0
    cand_1mm = _run_at(16.00, 105)
    assert cand_1mm.metrics["collision_canal"] is False
    assert cand_1mm.metrics["clearance_canal_mm"] is not None
    assert 0.3 <= cand_1mm.metrics["clearance_canal_mm"] <= 1.0


def test_audit_p0_02_safety_link_canal_path_and_pairs_catch_wider_collar(monkeypatch: pytest.MonkeyPatch) -> None:
    """AUDIT-P0-02: SafetyLinkConfig CanalPath & PairSafetyConfig catch wider coronal collar & forward kwargs when supported."""
    vol = p125._make_volume()
    it = CatalogItem(
        "M",
        "X",
        "COL1",
        4.0,
        10.0,
        "standard",
        "P",
        apex_diameter_mm=3.0,
        platform_diameter_mm=8.0,
        collar_height_mm=2.0,
    )
    # CanalPath at (13.0, y, 5.5) sits 0.5 mm INSIDE the Ø8 collar (collar radius=3.5 at depth 0.5)
    path_hit = CanalPath([[13.0, 5.0, 5.5], [13.0, 15.0, 5.5]], 0.25)
    # Neighbour at x=15.0 (Ø4, spans x in [13.0, 17.0]) OVERLAPS the Ø8 collar (x in [6.0, 14.0]) by 1.0 mm
    neighbour = ImplantSolid.cylinder("n_collar", (15.0, 10.0, 5.0), (0.0, 0.0, 1.0), 10.0, 4.0)
    safety = SafetyLinkConfig(
        canal=CanalSafetyConfig(path_hit, None),
        pairs=PairSafetyConfig((neighbour,), min_surface_distance_mm=0.5, max_axis_angle_deg=15.0),
    )
    cand = plan_with_diagnostics(
        p125._make_p(vol=vol, catalog=(it,), mandibular_canal=None, safety=safety)
    ).candidates[0]

    assert cand.metrics["collision_canal_path"] is True
    assert cand.metrics["clearance_canal_path_mm"] is not None
    assert cand.metrics["clearance_canal_path_mm"] <= 0.0
    assert cand.metrics["clearance_canal_path_effective_mm"] <= 0.0
    assert cand.metrics["clearance_canal_min_effective_mm"] <= 0.0
    assert cand.metrics["pair_overlap"] is True
    assert cand.metrics["pair_min_surface_distance_mm"] == pytest.approx(0.0, abs=1e-9)
    assert cand.metrics["pair_violation_count"] >= 1

    dec = p125._decide_single(
        cand,
        [
            Constraint("c1", "clearance_canal_path_mm", ">=", 0.5, source="f"),
            Constraint("c1e", "clearance_canal_path_effective_mm", ">=", 0.5, source="f"),
            Constraint("c2", "collision_canal_path", "==", False, source="f"),
            Constraint("c3", "clearance_canal_min_effective_mm", ">=", 0.5, source="f"),
            Constraint("c4", "pair_min_surface_distance_mm", ">=", 0.5, source="f"),
            Constraint("c5", "pair_overlap", "==", False, source="f"),
            Constraint("c6", "pair_violation_count", "==", 0, source="f"),
        ],
        "clearance_canal_path_mm",
    )
    assert dec.presented == []
    assert cand.id in dec.rejected

    # Control: clear path and clear neighbor (> 0.5 mm away from Ø8 collar) pass cleanly
    path_clear = CanalPath([[16.0, 5.0, 5.5], [16.0, 15.0, 5.5]], 0.25)
    neighbour_clear = ImplantSolid.cylinder("n_clear", (18.0, 10.0, 5.0), (0.0, 0.0, 1.0), 10.0, 4.0)
    safety_clear = SafetyLinkConfig(
        canal=CanalSafetyConfig(path_clear, None),
        pairs=PairSafetyConfig((neighbour_clear,), min_surface_distance_mm=0.5, max_axis_angle_deg=15.0),
    )
    cand_clear = plan_with_diagnostics(
        p125._make_p(vol=vol, catalog=(it,), mandibular_canal=None, safety=safety_clear)
    ).candidates[0]
    assert cand_clear.metrics["collision_canal_path"] is False
    assert cand_clear.metrics["clearance_canal_path_mm"] > 0.5
    assert cand_clear.metrics["pair_overlap"] is False
    assert cand_clear.metrics["pair_min_surface_distance_mm"] >= 1.99
    assert cand_clear.metrics["pair_violation_count"] == 0

    # Verify forwarding when measure_safety supports platform_diameter_mm & collar_height_mm (post-V2-164)
    seen_kwargs: dict[str, Any] = {}

    def _wrapped_measure_safety(
        plan: Any,
        cfg: Any,
        *,
        error_budget_mm: float,
        mask_canal_effective_mm: Any = None,
        mask_canal_supplied: bool = False,
        drill_mask_canal_mm: Any = None,
        drill_mask_canal_effective_mm: Any = None,
        drill_mask_canal_collision: Any = None,
        drill_mask_canal_supplied: bool = False,
        apex_diameter_mm: Any = None,
        platform_diameter_mm: Any = None,
        collar_height_mm: Any = None,
    ) -> Any:
        seen_kwargs["platform_diameter_mm"] = platform_diameter_mm
        seen_kwargs["collar_height_mm"] = collar_height_mm
        return measure_safety(
            plan,
            cfg,
            error_budget_mm=error_budget_mm,
            mask_canal_effective_mm=mask_canal_effective_mm,
            mask_canal_supplied=mask_canal_supplied,
            drill_mask_canal_mm=drill_mask_canal_mm,
            drill_mask_canal_effective_mm=drill_mask_canal_effective_mm,
            drill_mask_canal_collision=drill_mask_canal_collision,
            drill_mask_canal_supplied=drill_mask_canal_supplied,
            apex_diameter_mm=apex_diameter_mm,
        )

    import ivn.planner as planner_mod

    monkeypatch.setattr(planner_mod, "measure_safety", _wrapped_measure_safety)
    plan_with_diagnostics(p125._make_p(vol=vol, catalog=(it,), mandibular_canal=None, safety=safety_clear))
    assert seen_kwargs == {"platform_diameter_mm": 8.0, "collar_height_mm": 2.0}


def test_audit_p1_01_flared_collar_slant_step_and_k7_lower_bound() -> None:
    """AUDIT-P1-01: Flared collar slant-length stepping + exact frustum sampling bound preserves K7 lower bound."""
    vol = Volume(
        np.zeros((110, 110, 110), dtype=np.int16),
        np.diag([0.1, 0.1, 0.1, 1.0]),
        (0.1, 0.1, 0.1),
        "SLANT_DEF",
        {"frame": "CBCT_LPS"},
    )
    bone = LabelMap(np.ones(vol.data.shape, dtype=bool), vol.affine)
    canal = np.zeros(vol.data.shape, dtype=bool)
    canal[24, 50, 73] = True  # (7.30, 5.00, 2.40): perp_dist=0.0062 mm, voxel box physically intersects frustum
    it = CatalogItem("M", "X", "D01", 2.0, 5.0, "standard", "P", platform_diameter_mm=10.0, collar_height_mm=0.5)
    inp = PlannerInput(
        case_ref="SLANT_DEF",
        volume=vol,
        masks=AnatomyMasks(bone=bone, mandibular_canal=LabelMap(canal, vol.affine)),
        prosthetic=ProstheticTarget(46, (5.05, 5.0, 2.05), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)),
        catalog=(it,),
        catalog_meta=CatalogMetadata("T", "1", p125.REVIEWER, "synth"),
        config=PlannerConfig(
            SearchGridConfig((0.0,), (0.0,), (0.0,), (0.0,), (), 4),
            MeasurementConfig("1", p125.REVIEWER, 1.0, 0.0),
        ),
    )
    cand = plan_with_diagnostics(inp).candidates[0]
    assert cand.metrics["collision_canal"] is True
    assert cand.metrics["clearance_canal_mm"] == pytest.approx(0.0, abs=1e-9)

    # Coarse step_mm=0.5 on 0.25 mm spacing: strict K7 lower bound reported <= true (0.0)
    vol2 = Volume(
        np.zeros((60, 60, 60), dtype=np.int16),
        np.diag([0.25, 0.25, 0.25, 1.0]),
        (0.25, 0.25, 0.25),
        "SLANT_COARSE",
        {"frame": "CBCT_LPS"},
    )
    bone2 = LabelMap(np.ones(vol2.data.shape, dtype=bool), vol2.affine)
    canal2 = np.zeros(vol2.data.shape, dtype=bool)
    # Platform at (7.0, 7.0, 2.0), D=2, P=10, hc=1.0 -> at z=2.5 (t=0.5), r_at_t=3.0 -> x=10.0.
    # Voxel at i=40, j=28, k=10 -> (10.0, 7.0, 2.5) lies directly on frustum; i=41 (10.25, 7.0, 2.5) is 0.0606 mm perpendicular.
    canal2[10, 28, 41] = True
    it2 = CatalogItem("M", "X", "D02", 2.0, 5.0, "standard", "P", platform_diameter_mm=10.0, collar_height_mm=1.0)
    inp2 = PlannerInput(
        case_ref="SLANT_COARSE",
        volume=vol2,
        masks=AnatomyMasks(bone=bone2, mandibular_canal=LabelMap(canal2, vol2.affine)),
        prosthetic=ProstheticTarget(46, (7.0, 7.0, 2.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)),
        catalog=(it2,),
        catalog_meta=CatalogMetadata("T", "1", p125.REVIEWER, "synth"),
        config=PlannerConfig(
            SearchGridConfig((0.0,), (0.0,), (0.0,), (0.0,), (), 4),
            MeasurementConfig("1", p125.REVIEWER, 1.0, 0.0, surface_step_mm=0.5),
        ),
    )
    cand2 = plan_with_diagnostics(inp2).candidates[0]
    assert cand2.metrics["clearance_canal_mm"] is not None
    assert cand2.metrics["clearance_canal_mm"] <= 0.0606


def test_audit_p1_02_reviewed_implant_and_resolve_reviewed_catalog_strict_validation() -> None:
    """AUDIT-P1-02: ReviewedImplant.__post_init__ and _resolve_reviewed_catalog_items fail closed."""
    # ReviewedImplant.__post_init__ rejects invalid dimensions & refs
    for bad_args in (
        ("r", 3.0, True, 10.0),
        ("r", 3.0, np.bool_(True), 10.0),
        ("r", 3.0, "6.0", 10.0),
        ("r", 3.0, float("nan"), 10.0),
        ("r", 3.0, float("inf"), 10.0),
        ("r", 3.0, -3.0, 10.0),
        ("r", 3.0, 0.0, 10.0),
        ("r", 3.0, 10**400, 10.0),
        ("r", True, 3.0, 10.0),
        ("r", 3.0, 3.0, -10.0),
        ("", 3.0, 3.0, 10.0),
    ):
        with pytest.raises(CatalogError):
            ReviewedImplant(*bad_args)  # type: ignore[arg-type]

    # Valid wider apex ReviewedImplant remains allowed
    ok_rev = ReviewedImplant("r", 3.0, 6.0, 10.0)
    assert ok_rev.apex_diameter_mm == 6.0

    # Duck-typed review items bypassing ReviewedImplant.__post_init__ MUST still be rejected in planner!
    vol = p125._make_volume()
    mask = p125._line_mask(vol, 13.0, 5.5)
    path = CanalPath([[10.0, 5.0, 22.0], [10.0, 15.0, 22.0]], 0.25)
    base_it = SimpleNamespace(
        ref="r",
        manufacturer="M",
        model="X",
        kind="standard",
        platform="P",
        diameter_mm=4.0,
        length_mm=10.0,
    )

    class _DuckReviewItem:
        def __init__(self, **kw: Any) -> None:
            self.ref = "r"
            self.diameter_mm = 4.0
            self.length_mm = 10.0
            self.apex_diameter_mm = kw.get("apex_diameter_mm", 3.0)
            if "platform_diameter_mm" in kw:
                self.platform_diameter_mm = kw["platform_diameter_mm"]
            if "collar_height_mm" in kw:
                self.collar_height_mm = kw["collar_height_mm"]

        def matches(self, plan: Any) -> bool:
            return (self.ref, self.diameter_mm, self.length_mm) == (
                plan.catalog_ref,
                plan.diameter_mm,
                plan.length_mm,
            )

    bad_duck_kwargs = [
        {"apex_diameter_mm": True},
        {"apex_diameter_mm": np.bool_(True)},
        {"apex_diameter_mm": "6.0"},
        {"apex_diameter_mm": float("nan")},
        {"apex_diameter_mm": 10**400},
        {"platform_diameter_mm": 8.0, "collar_height_mm": None},
        {"platform_diameter_mm": 8.0, "collar_height_mm": 0.0},
        {"platform_diameter_mm": 8.0, "collar_height_mm": float("nan")},
        {"platform_diameter_mm": 8.0, "collar_height_mm": -2.0},
        {"platform_diameter_mm": 8.0, "collar_height_mm": 15.0},
        {"platform_diameter_mm": 8.0, "collar_height_mm": True},
        {"platform_diameter_mm": 8.0, "collar_height_mm": 10**400},
        {"platform_diameter_mm": float("nan"), "collar_height_mm": 2.0},
        {"platform_diameter_mm": -8.0, "collar_height_mm": 2.0},
        {"platform_diameter_mm": True, "collar_height_mm": 2.0},
        {"platform_diameter_mm": 10**400, "collar_height_mm": 2.0},
    ]
    for kw in bad_duck_kwargs:
        review = CatalogReview("1", (), (_DuckReviewItem(**kw),), (), None, None)  # type: ignore[arg-type]
        safety = SafetyLinkConfig(canal=CanalSafetyConfig(path, None), catalog_review=review)
        with pytest.raises(SafetyLinkError):
            plan_with_diagnostics(p125._make_p(vol=vol, catalog=(base_it,), mandibular_canal=mask, safety=safety))

    # Collar + dome >= length_mm from review also rejected
    dome_it = SimpleNamespace(
        ref="r",
        manufacturer="M",
        model="X",
        kind="standard",
        platform="P",
        diameter_mm=4.0,
        length_mm=10.0,
        apical_dome_height_mm=3.0,
    )
    rev_too_tall = CatalogReview(
        "1", (), (_DuckReviewItem(platform_diameter_mm=8.0, collar_height_mm=7.0),), (), None, None
    )  # type: ignore[arg-type]
    with pytest.raises(SafetyLinkError):
        plan_with_diagnostics(
            p125._make_p(
                vol=vol,
                catalog=(dome_it,),
                mandibular_canal=mask,
                safety=SafetyLinkConfig(canal=CanalSafetyConfig(path, None), catalog_review=rev_too_tall),
            )
        )


def test_audit_p1_03_recursive_nested_units_rejects_lip_and_deep_units(tmp_path: Path) -> None:
    """AUDIT-P1-03: Recursive _scan_nested_units blocks lip.units='cm' and arbitrary nested units while preserving template PLACEHOLDER_ONLY."""
    for tag, mutator in (
        ("lip_cm", lambda c, k: c["components"][0]["lip"].__setitem__("units", "cm")),
        ("lip_none", lambda c, k: c["components"][0]["lip"].__setitem__("units", None)),
        ("deep_item", lambda c, k: c["items"][0].__setitem__("collar_meta", {"units": "in"})),
        ("deep_kit", lambda c, k: k["handpiece"].__setitem__("nested", {"units": "cm"})),
    ):
        cat, kit = t139._valid_commercial_bundle()
        mutator(cat, kit)
        rep = t139._run_bundle(tmp_path, cat, kit, tag=f"rec_units_{tag}")
        assert rep["status"] != "READY_FOR_L6", tag
        assert rep["clinic_unlock_allowed"] is False, tag
        assert any(e["code"] == "INVALID_UNITS" for e in rep["errors"]), (tag, rep["errors"])

    # load_catalog also rejects lip.units='cm'
    cat_lip, kit_lip = t139._valid_commercial_bundle()
    cat_lip["components"][0]["lip"]["units"] = "cm"
    t139._run_bundle(tmp_path, cat_lip, kit_lip, tag="load_lip_cm")
    with pytest.raises(CatalogError, match="units|đơn vị"):
        load_catalog(tmp_path / "load_lip_cm_cat.json")

    # Official commercial template still produces PLACEHOLDER_ONLY (not broken by _FIELD_GUIDE.units)
    tpl_dir = tmp_path / "tpl"
    tpl_paths = generate_commercial_catalog_template(tpl_dir)
    tpl_rep = validate_commercial_catalog_bundle(
        tpl_paths["catalog_template"], tpl_paths["kit_template"]
    )
    assert tpl_rep["status"] == "PLACEHOLDER_ONLY"


@pytest.mark.parametrize(
    "bad_text",
    [
        "0010,0010=QA",
        "[0010,0010]=QA",
        "0010, 0010=QA",
        "D.O.B.=1990",
        "D.O.B.: 1990",
        "M.R.N.=9911",
        "B.N.=01",
        "/U\u20ddsers/alice/case",
        "09\u20dd12345678",
        "alice\u20dd@clinic.vn",
    ],
)
def test_audit_p1_04_phi_blocks_comma_dicom_trailing_dot_and_enclosing_marks_in_paths_phones_emails(
    tmp_path: Path, bad_text: str
) -> None:
    """AUDIT-P1-04: Comma-separated/bracketed DICOM tags, D.O.B./M.R.N., and Me/Mc marks in paths/phones/emails."""
    findings = scan_catalog_phi({"source_note": bad_text})
    assert len(findings) >= 1
    assert bad_text not in str(findings)

    cat, kit = t139._valid_commercial_bundle()
    cat["source_note"] = bad_text
    rep = t139._run_bundle(tmp_path, cat, kit, tag="phi_r2")
    assert rep["status"] != "READY_FOR_L6"
    assert rep["clinic_unlock_allowed"] is False
    assert rep["phi_detected"] is True
    assert bad_text not in str(rep)


def test_audit_p1_04_placeholder_blocks_enclosing_marks_and_vietnamese_clean() -> None:
    assert len(scan_placeholder_markers({"source_note": "TEMP\u20ddLATE_PLACEHOLDER_NOT_CLINICAL"})) >= 1
    assert scan_catalog_phi({"source_note": "Hàm dưới: răng 46"}) == []


def test_audit_p2_01_cylinder_fov_gap_rejects_bool_radius_and_coords() -> None:
    """AUDIT-P2-01: _cylinder_fov_gap_mm / _cylinder_in_fov_analytic reject bool / np.bool_."""
    for bad_r in (True, False, np.bool_(True), "2.0", 10**400):
        gap = _cylinder_fov_gap_mm((5.0, 5.0, 2.0), (5.0, 5.0, 12.0), bad_r, (20, 20, 20), np.eye(4))  # type: ignore[arg-type]
        assert gap == -math.inf
        assert _cylinder_in_fov_analytic((5.0, 5.0, 2.0), (5.0, 5.0, 12.0), bad_r, (20, 20, 20), np.eye(4)) is False  # type: ignore[arg-type]
    assert _cylinder_fov_gap_mm((True, 5.0, 2.0), (5.0, 5.0, 12.0), 2.0, (20, 20, 20), np.eye(4)) == -math.inf  # type: ignore[arg-type]


def test_audit_p2_02_truncated_sinus_preserves_witnessed_body_and_collar_collisions() -> None:
    """AUDIT-P2-02: _TruncatedSinusMask + wider collar preserves witnessed body AND collar collisions."""
    vol = Volume(
        np.zeros((41, 41, 41), dtype=np.int16),
        np.diag([0.5, 0.5, 0.5, 1.0]),
        (0.5, 0.5, 0.5),
        "TRUNC_SINUS",
        {"frame": "CBCT_LPS"},
    )
    bone = LabelMap(np.ones(vol.data.shape, dtype=bool), vol.affine)
    it = CatalogItem(
        "M",
        "X",
        "COL_SIN",
        4.0,
        10.0,
        "standard",
        "P",
        apex_diameter_mm=3.0,
        platform_diameter_mm=8.0,
        collar_height_mm=2.0,
    )

    def _run_sinus(sinus_arr: np.ndarray) -> Any:
        inp = PlannerInput(
            case_ref="TRUNC_SINUS",
            volume=vol,
            masks=AnatomyMasks(bone=bone, maxillary_sinus=LabelMap(sinus_arr, vol.affine)),
            prosthetic=ProstheticTarget(16, (10.0, 10.0, 5.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)),
            catalog=(it,),
            catalog_meta=CatalogMetadata("T", "1", p125.REVIEWER, "synth"),
            config=PlannerConfig(
                SearchGridConfig((0.0,), (0.0,), (0.0,), (0.0,), (0.0,), 4),
                MeasurementConfig("1", p125.REVIEWER, 1.0, 0.0),
            ),
        )
        return plan_with_diagnostics(inp).candidates[0]

    # 1. Body collides at [20, 20, 20] = (10, 10, 10), collar does NOT touch sinus; [0,0,0] triggers truncation
    sinus_body_hit = np.zeros(vol.data.shape, dtype=bool)
    sinus_body_hit[0, 0, 0] = True
    sinus_body_hit[20, 20, 20] = True
    cand_body = _run_sinus(sinus_body_hit)
    assert cand_body.metrics["collision_sinus"] is True
    assert cand_body.metrics["clearance_sinus_mm"] == pytest.approx(0.0, abs=1e-9)

    # 2. Collar collides at (13.0, 10.0, 5.5) -> [11, 20, 26], body does NOT touch sinus; [0,0,0] triggers truncation
    sinus_collar_hit = np.zeros(vol.data.shape, dtype=bool)
    sinus_collar_hit[0, 0, 0] = True
    sinus_collar_hit[11, 20, 26] = True
    cand_collar = _run_sinus(sinus_collar_hit)
    assert cand_collar.metrics["collision_sinus"] is True
    assert cand_collar.metrics["clearance_sinus_mm"] == pytest.approx(0.0, abs=1e-9)

    # 3. Truncated sinus with NO hit on body or collar -> fail closed None
    sinus_no_hit = np.zeros(vol.data.shape, dtype=bool)
    sinus_no_hit[0, 0, 0] = True
    cand_none = _run_sinus(sinus_no_hit)
    assert cand_none.metrics["collision_sinus"] is None
    assert cand_none.metrics["clearance_sinus_mm"] is None


def test_audit_p2_03_and_p3_domain_error_boundaries_and_float64_consistency() -> None:
    """AUDIT-P2-03 & AUDIT-P3-01/04: Catch OverflowError/TypeError into domain errors and align float64 geometry rules."""
    with pytest.raises(CatalogError):
        CatalogItem("M", "X", "r1", 4.0, 10.0, "standard", "P", collar_height_mm=10**400)
    with pytest.raises(CatalogError):
        CatalogItem("M", "X", "r2", 4.0, 10.0, "standard", "P", apical_dome_height_mm=10**400)
    with pytest.raises(CatalogError):
        CatalogItem("M", "X", "r3", 4.0, 10.0, "standard", "P", platform_diameter_mm=4.0 + 1e-10, collar_height_mm=0.0)
    with pytest.raises(CatalogError):
        CatalogItem("M", "X", "r4", 4.0, 10.0, "standard", "P", apical_dome_height_mm=1e-20)

    with pytest.raises(PlanningPresetError):
        plan_default(p125._make_p(), planned_size=(10**400, 10.0), refine_method="none")

    bad_presets = PlanningPresets(
        vns={},
        refine={},
        demo={"planned_size.fdi46": {"diameter_mm": True, "length_mm": 10.0}},
        meta={},
    )
    with pytest.raises(PlanningPresetError):
        planned_size_for_fdi(bad_presets, 46)

    vol_unhashable = replace(p125._make_volume(), provenance=MappingProxyType({"frame": ["RAS"]}))
    with pytest.raises(PlannerError):
        plan_with_diagnostics(p125._make_p(vol=vol_unhashable))


def test_audit_p0_01_real_lower_and_real_upper_clinical_cbct_collar_collision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AUDIT-P0-01 on real clinical CBCT bundles (real_lower 450x550x550 & real_upper 262x394x394)."""
    repo_root = Path(__file__).resolve().parents[1]
    bundle_root = os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR", "").strip()
    if not bundle_root:
        for cand_dir in (
            repo_root / "outputs" / "demo_bundles",
            repo_root.parent.parent / "implantvn" / "outputs" / "demo_bundles",
        ):
            if (cand_dir / "real_lower" / "manifest.json").is_file():
                bundle_root = str(cand_dir)
                break
    if not bundle_root or not (Path(bundle_root) / "real_lower" / "manifest.json").is_file():
        pytest.skip("IMPLANTVN_DEMO_BUNDLE_DIR not available on this machine")

    slicer_dir = str(repo_root / "slicer" / "ImplantVN")
    if slicer_dir not in sys.path:
        sys.path.insert(0, slicer_dir)
    from ImplantVNLib.logic.real_sample import get_real_bundle

    monkeypatch.setenv("IMPLANTVN_DEMO_BUNDLE_DIR", bundle_root)
    it_collar = CatalogItem(
        "M",
        "X",
        "REAL_COL8",
        4.0,
        8.0,
        "standard",
        "P",
        apex_diameter_mm=3.0,
        platform_diameter_mm=8.0,
        collar_height_mm=2.0,
    )
    it_body = CatalogItem("M", "X", "REAL_BODY4", 4.0, 8.0, "standard", "P", apex_diameter_mm=3.0)

    for case_id, fdi, bone_key, risk_key, metric_suffix in (
        ("real_lower", 46, "mandible", "mandibular_canal", "canal"),
        ("real_upper", 16, "maxilla_skull", "upper_teeth", "root"),
    ):
        bundle = get_real_bundle(case_id)
        aff = np.asarray(bundle.volume_affine_lps, dtype=np.float64)
        sp = tuple(float(v) for v in bundle.meta["spacing_mm"])
        cbct_vol = Volume(
            data=bundle.volume_data,
            affine=aff,
            spacing=(sp[0], sp[1], sp[2]),
            series_uid=bundle.case_id,
            provenance={"frame": "CBCT_LPS"},
        )
        bone_arr = bundle.masks[bone_key]
        risk_arr = bundle.masks[risk_key]
        nk, nj, ni = risk_arr.shape
        kk, jj, ii = np.nonzero(risk_arr)
        assert kk.size > 0

        # Pick an extreme-i voxel so moving outward places the Ø4 body ~1.95 mm clear while Ø8 collar rim hits!
        i_max = int(ii.max())
        i_min = int(ii.min())
        dir_i = aff[:3, 0] / float(np.linalg.norm(aff[:3, 0]))
        dir_k = aff[:3, 2] / float(np.linalg.norm(aff[:3, 2]))
        if (ni - 1 - i_max) * sp[0] >= 9.0:
            sel = np.flatnonzero(ii == i_max)
            idx = int(sel[len(sel) // 2])
            offset_sign = 1.0
        else:
            sel = np.flatnonzero(ii == i_min)
            idx = int(sel[len(sel) // 2])
            offset_sign = -1.0
        k0, j0, i0 = int(kk[idx]), int(jj[idx]), int(ii[idx])
        axis_sign = 1.0 if (nk - 1 - k0) * sp[2] >= 9.5 else -1.0
        v_lps = cbct_vol.index_to_lps(np.array([[float(i0), float(j0), float(k0)]], dtype=np.float64))[0]
        platform_lps = tuple(float(x) for x in (v_lps + offset_sign * 3.95 * dir_i))
        axis_lps = tuple(float(x) for x in (axis_sign * dir_k))
        bl_lps = tuple(float(x) for x in dir_i)

        mask_kw: dict[str, Any] = {"bone": LabelMap(bone_arr, aff)}
        if metric_suffix == "canal":
            mask_kw["mandibular_canal"] = LabelMap(risk_arr, aff)
        else:
            mask_kw["adjacent_roots"] = LabelMap(risk_arr, aff)

        inp = PlannerInput(
            case_ref=case_id,
            volume=cbct_vol,
            masks=AnatomyMasks(**mask_kw),
            prosthetic=ProstheticTarget(fdi, platform_lps, axis_lps, bl_lps),
            catalog=(it_collar, it_body),
            catalog_meta=CatalogMetadata("T", "1", p125.REVIEWER, "real_bundle"),
            config=PlannerConfig(
                SearchGridConfig((0.0,), (0.0,), (0.0,), (0.0,), (0.0,), 4),
                MeasurementConfig("1", p125.REVIEWER, 1.0, 0.0),
            ),
        )
        out = plan_with_diagnostics(inp)
        by_ref = {c.plan.catalog_ref: c for c in out.candidates}
        c_col = by_ref["REAL_COL8"]
        c_body = by_ref["REAL_BODY4"]
        assert c_col.metrics[f"collision_{metric_suffix}"] is True, (case_id, c_col.metrics)
        assert c_col.metrics[f"clearance_{metric_suffix}_mm"] == pytest.approx(0.0, abs=1e-9)
        assert c_body.metrics[f"collision_{metric_suffix}"] is False, (case_id, c_body.metrics)
        assert c_body.metrics[f"clearance_{metric_suffix}_mm"] is not None
        assert c_body.metrics[f"clearance_{metric_suffix}_mm"] > 0.8


# =============================================================================
# 12. Hygiene: Python 3.9 AST & Portability on All Touched Modules
# =============================================================================


def test_v2_168_touched_modules_python39_ast_and_portability_clean() -> None:
    root = Path(__file__).resolve().parents[1]
    targets = (
        root / "ivn" / "planner.py",
        root / "ivn" / "catalog.py",
        root / "ivn" / "catalog_select.py",
        root / "ivn" / "plan_default.py",
        Path(__file__).resolve(),
    )
    for path in targets:
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path), feature_version=(3, 9))
        if path.parent.name == "ivn":
            violations = scan_file(path, display_root=root)
            assert violations == [], [v.format() for v in violations]
