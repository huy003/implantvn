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
from pathlib import Path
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
    load_catalog,
    scan_catalog_phi,
)
from ivn.catalog_select import (
    CatalogSelectError,
    ParametricImplantSpec,
    build_parametric_implant_mesh,
    select_catalog_refs,
)
from ivn.decision import Constraint
from ivn.plan_default import PlanningPresetError, plan_default
from ivn.planner import (
    PlannerError,
    _cylinder_fov_gap_mm,
    _cylinder_in_fov_analytic,
    plan_with_diagnostics,
)
from ivn.safety_link import CanalSafetyConfig, SafetyLinkConfig, SafetyLinkError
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
# 11. Hygiene: Python 3.9 AST & Portability on All Touched Modules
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
