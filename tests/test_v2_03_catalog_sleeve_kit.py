"""Synthetic, versioned catalog and guide regression probes. No manufacturer records."""
from __future__ import annotations

import json
import math
from dataclasses import asdict, replace

import pytest

from ivn.case_store import create_case, load_case_plan
from ivn.catalog import CatalogError, HandpiecePreset, review_catalog
from ivn.decision.model import ImplantPlan
from ivn.guide import (
    DrillKitSpec, GuideError, LipHeight, SleeveSpec, check_catalog_guide,
    check_kit_compatibility, drill_depth_mm,
)
from ivn.guide_body import bore_diameter_mm, seat_spec_bsr
from ivn.guide_pipeline import GuidePipelineError, SleeveInput, run_guide_pipeline
from ivn.multi_implant import ImplantSolid, MultiImplantError
from ivn.safety_link import PairSafetyConfig, SafetyLinkConfig, SafetyLinkError, measure_safety

HP = HandpiecePreset("H", "K", 19, 31, "synthetic fixture")
KIT = DrillKitSpec(0.5, (18, 26), "K", ("I", "J"), HP)
PLAN = ImplantPlan("standard", 4, 10, (0, 0, 0), (0, 0, 1), "none", catalog_ref="I")
SLEEVE = SleeveSpec(4.95, 6.95, 4, 3)


def documents():
    parts = [
        dict(component="implant", catalog_ref="I", diameter_mm=4, length_mm=10, apex_diameter_mm=3),
        dict(component="scanbody", catalog_ref="B", diameter_mm=4, length_mm=7, offset_mm=-1),
        dict(component="sleeve", catalog_ref="S", inner_diameter_mm=4.95, outer_diameter_mm=6.95,
             height_mm=4, offset_mm=3),
        dict(component="abutment", catalog_ref="A", diameter_mm=3, length_mm=6, angle_deg=0),
        dict(component="pin", catalog_ref="P", diameter_mm=2, length_mm=10, handle_length_mm=3),
    ]
    saved = dict(schema_version=11, units="mm", catalog_version="1", components=parts,
                 kit_ref="K", handpiece=asdict(HP))
    current = [dict(p, ref=p["catalog_ref"]) for p in parts]
    return saved, dict(units="mm", catalog_version="1", items=current[:1], components=current[1:])


@pytest.mark.parametrize("field,value", [
    ("short_mm", 32), ("long_mm", 19), ("short_mm", False), ("short_mm", 0),
    ("long_mm", math.inf), ("short_mm", math.nan), ("ref", ""), ("source", " "),
])
def test_handpiece_pair_is_ordered_and_sourced(field, value):
    with pytest.raises(CatalogError):
        replace(HP, **{field: value})


def test_handpiece_is_never_working_depth():
    for hp in (HP, replace(HP, short_mm=1, long_mm=2)):
        depth = drill_depth_mm(PLAN, SLEEVE, replace(KIT, handpiece=hp))
        assert depth.total_mm == 17.5
        assert depth.selected_drill_length_mm == 18
        assert depth.tip_point_lps == (0, 0, 10.5)
    with pytest.raises(GuideError):
        replace(KIT, kit_ref="other")
    with pytest.raises(GuideError):
        replace(KIT, handpiece=None)
    with pytest.raises(GuideError):
        drill_depth_mm(PLAN, SLEEVE, replace(KIT, compatible_implant_refs=("J",)))


def test_reopen_reports_exact_fields_and_never_edits_plan(tmp_path):
    doc, catalog = documents()
    root = create_case(tmp_path, "IVN-TEST")
    path = root / "plan" / "plan.json"
    original = json.dumps(doc, indent=1)
    path.write_text(original, encoding="utf-8")
    catalog["catalog_version"] = "2"
    expected = {"catalog_version"}
    for item in catalog["items"] + catalog["components"]:
        for field, value in item.items():
            if field.endswith(("_deg", "_mm")):
                item[field] = math.nextafter(value, math.inf)
                expected.add((item["component"], field))
    raw, result = load_case_plan(root, catalog)
    assert raw == doc and path.read_text(encoding="utf-8") == original
    assert len(result.differences) == len(expected)
    for diff in result.differences:
        assert diff.saved != diff.current
        assert (diff.field if diff.index is None else (diff.component, diff.field)) in expected
    with pytest.raises(SafetyLinkError, match="catalog_version"):
        measure_safety(PLAN, SafetyLinkConfig(catalog_review=result), error_budget_mm=0)


def test_missing_refs_items_and_legacy_neck_are_not_invented():
    saved, catalog = documents()
    del saved["components"][1]["catalog_ref"]
    catalog["components"].pop(1)
    saved["schema_version"] = 10
    del saved["components"][0]["diameter_mm"]
    review = review_catalog(saved, catalog)
    assert [d.field for d in review.differences] == ["unverified_neck", "catalog_ref", "catalog_item"]
    with pytest.raises(CatalogError):
        review.require_match()
    saved["schema_version"] = 11
    assert review_catalog(saved, catalog).differences[0].field == "diameter_mm"


def test_taper_and_safety_use_verified_item():
    review = review_catalog(*documents())
    item = review.implant_for(PLAN)
    assert ImplantSolid.from_plan(PLAN, "one", catalog_item=item).apex_diameter_mm == 3
    with pytest.raises(MultiImplantError):
        ImplantSolid.from_plan(PLAN, "one")
    with pytest.raises(MultiImplantError):
        ImplantSolid.from_plan(PLAN, "one", catalog_item=item, apex_diameter_mm=4)
    with pytest.raises(MultiImplantError):
        ImplantSolid.from_plan(PLAN, "one", catalog_item=replace(item, length_mm=math.nextafter(10, 11)))
    other = ImplantSolid.cylinder("two", (10, 0, 0), (0, 0, 1), 10, 4)
    cfg = SafetyLinkConfig(pairs=PairSafetyConfig((other,), 1, 20), catalog_review=review)
    assert measure_safety(PLAN, cfg, error_budget_mm=0).metrics["pair_min_surface_distance_mm"] == pytest.approx(6)
    with pytest.raises(SafetyLinkError):
        measure_safety(replace(PLAN, catalog_ref="J"), cfg, error_budget_mm=0)


@pytest.mark.parametrize("local", [None, -1, 0, 1.5])
@pytest.mark.parametrize("flag", [True, False])
def test_lip_round_trip_does_not_change_radial_geometry(local, flag):
    lip = LipHeight(local, 2, flag)
    saved = json.loads(json.dumps(lip.to_dict()))
    assert LipHeight.from_dict(saved) == lip
    shared = flag or local is None or local < 0
    assert saved["source"] == ("shared" if shared else "local")
    assert saved["value_mm"] == (2 if shared else local)
    seat = seat_spec_bsr(5, 4, 0.2, 0.5, opening_side="coronal", shoulder_from_bottom_mm=2)
    assert seat.seat_diameter_mm == 6.2 and seat.channel_diameter_mm == 4.2
    assert SleeveInput(PLAN, SLEEVE, seat, lip).sleeve.lip is None


@pytest.mark.parametrize("args", [(None, None, False), (0, -1, True), (math.nan, 1, False), (0, 0, 1)])
def test_invalid_lip(args):
    with pytest.raises(GuideError):
        LipHeight(*args)


@pytest.mark.parametrize("wall,expected", [(1, 6.95), (2.7, 10.35)])
def test_sleeve_load_precedence_and_diametral_gap(wall, expected):
    def load(slot, saved=None, catalog=None):
        return SleeveInput.from_records(PLAN, saved=saved, catalog=catalog, per_implant=slot, wall_mm=wall)
    assert load(False).sleeve == SleeveSpec(4.95, 6.95, 4, 9)
    slot = load(True)
    assert slot.sleeve.outer_diameter_mm == pytest.approx(expected)
    assert bore_diameter_mm(slot.sleeve.inner_diameter_mm, 0.2) == pytest.approx(5.15)
    assert load(True, catalog=SLEEVE).source == "catalog"
    assert load(True, SLEEVE, slot.sleeve).sleeve is SLEEVE
    assert load(True, SLEEVE, slot.sleeve).source == "saved"


def test_kit_checks_every_implant_and_saved_selection_before_cad(tmp_path):
    plans = (PLAN, replace(PLAN, catalog_ref="J", platform_lps=(10, 0, 0)))
    saved, catalog = documents()
    saved["components"].extend([dict(saved["components"][0], catalog_ref="J"), saved["components"][2]])
    catalog["items"].append(dict(catalog["items"][0], ref="J"))
    review = review_catalog(saved, catalog)
    check_catalog_guide(review, plans, (SLEEVE, SLEEVE), KIT)
    with pytest.raises(GuideError):
        check_catalog_guide(review, plans[:1], (SLEEVE,), KIT)
    with pytest.raises(GuideError):
        check_kit_compatibility(plans, KIT, saved_kit_ref="K", saved_handpiece=replace(HP, short_mm=18))
    for kit, reason in [(None, "kit"), (replace(KIT, compatible_implant_refs=("I",)), r"implant\[1\]"),
                        (replace(KIT, kit_ref="new", handpiece=replace(HP, kit_ref="new")), "kit")]:
        with pytest.raises(GuidePipelineError, match=reason):
            run_guide_pipeline(None, None, footprint_points_lps=[(0, 0, 0), (0, 1, 0), (1, 0, 0)],
                               sleeves=tuple(SleeveInput(p, SLEEVE) for p in plans),
                               settings=None, output_dir=tmp_path / "bad", kit=kit, catalog_review=review)
        assert not (tmp_path / "bad").exists()


def test_drill_checks_selected_sleeve_and_all_saved_kit_slots():
    import numpy as np

    from ivn.canal import CanalPath
    from ivn.safety_link import CanalSafetyConfig, DrillSafetyConfig

    saved, catalog = documents()
    second = replace(PLAN, catalog_ref="J", platform_lps=(12, 0, 0))
    sleeve = replace(SLEEVE, offset_mm=4)
    saved["components"].extend([dict(saved["components"][0], catalog_ref="J"),
                                dict(saved["components"][2], catalog_ref="T", offset_mm=4)])
    catalog["items"].append(dict(catalog["items"][0], ref="J"))
    catalog["components"].append(dict(saved["components"][-1], ref="T"))
    path = CanalPath(np.array([[-20, 0, 14], [20, 0, 14]], float), 1.0)

    def measure(plan, spec, kit=KIT):
        cfg = SafetyLinkConfig(canal=CanalSafetyConfig(path, DrillSafetyConfig(spec, kit)),
                               catalog_review=review_catalog(saved, catalog))
        return measure_safety(plan, cfg, error_budget_mm=0).metrics

    assert measure(PLAN, SLEEVE)["collision_drill_canal"] is True
    # Working length 26 minus 8 reaches past z=14, so the axes intersect.
    assert measure(second, sleeve)["clearance_drill_canal_mm"] == pytest.approx(0 - 2 - 1)
    with pytest.raises(SafetyLinkError, match="Sleeve T"):
        measure(second, SLEEVE)
    with pytest.raises(SafetyLinkError, match=r"implant\[1\]"):
        measure(PLAN, SLEEVE, replace(KIT, compatible_implant_refs=("I",)))
    saved["components"][-2]["length_mm"] = math.nextafter(10, 11)
    with pytest.raises(SafetyLinkError, match="length_mm"):
        measure(PLAN, SLEEVE)
    saved["components"][-2]["length_mm"] = 10
    saved["components"].pop()
    with pytest.raises(SafetyLinkError, match="sleeve"):
        measure(PLAN, SLEEVE)


def test_physical_flange_and_display_metadata_are_independent():
    from ivn.guide import LipSpec

    saved, catalog = documents()
    saved["components"][2]["lip"] = dict(diameter_mm=8, height_mm=1)
    catalog["components"][1]["lip"] = dict(diameter_mm=8, height_mm=1)
    review = review_catalog(saved, catalog)
    with pytest.raises(GuideError, match="Sleeve S"):
        check_catalog_guide(review, (PLAN,), (SLEEVE,), KIT)
    check_catalog_guide(review, (PLAN,), (replace(SLEEVE, lip=LipSpec(8, 1)),), KIT)
    catalog["components"][1].update(offset_mm=4, lip=dict(diameter_mm=9, height_mm=2))
    assert [d.field for d in review_catalog(saved, catalog).differences] == [
        "offset_mm", "lip.diameter_mm", "lip.height_mm",
    ]
    with pytest.raises(GuideError):
        LipHeight.from_dict(dict(LipHeight(0, 1, False).to_dict(), value_mm=False))


def test_catalog_canal_envelope_and_kit_gate():
    import numpy as np

    from ivn.canal import CanalPath
    from ivn.safety_link import CanalSafetyConfig, DrillSafetyConfig

    doc, catalog = documents()
    doc["components"][0]["apex_diameter_mm"] = catalog["items"][0]["apex_diameter_mm"] = 5
    review = review_catalog(doc, catalog)
    path = CanalPath(points=np.array([[-20, 0, 14], [20, 0, 14]], float), radii_mm=1.0)
    cfg = SafetyLinkConfig(canal=CanalSafetyConfig(path, DrillSafetyConfig(SLEEVE, KIT)))
    with pytest.raises(SafetyLinkError, match="catalog"):
        measure_safety(PLAN, cfg, error_budget_mm=0)
    result = measure_safety(PLAN, replace(cfg, catalog_review=review), error_budget_mm=0)
    assert result.metrics["clearance_canal_path_mm"] == pytest.approx(14 - 10 - 2.5 - 1)
    # Exact conservative drill envelope (V2-125): max(plan.diameter_mm=4, apex_diameter_mm=5) -> r=2.5 mm.
    # The conservative canal bound may round only downward.
    tangent = 14 - (18 - 7) - 2.5 - 1
    assert tangent - 1e-9 <= result.metrics["clearance_drill_canal_mm"] <= tangent
    assert result.metrics["collision_drill_canal"] is True


def test_saved_pose_and_kit_are_checked_before_ios(tmp_path):
    from ivn.guide_pipeline import run_guide_from_pose

    opts = dict(platform_lps=PLAN.platform_lps, axis_lps=PLAN.axis_lps, diameter_mm=4, length_mm=10,
                teeth_points_lps=None, jaw="lower", output_dir=tmp_path / "bad",
                saved_input=SleeveInput(PLAN, SLEEVE), catalog_review=review_catalog(*documents()))
    with pytest.raises(GuidePipelineError, match="kit"):
        run_guide_from_pose([], [], **opts)
    with pytest.raises(GuidePipelineError, match="Pose"):
        run_guide_from_pose([], [], kit=KIT, **dict(opts, length_mm=11))
    assert not opts["output_dir"].exists()
