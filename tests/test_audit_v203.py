"""AUDIT-V203: independent counterexample probes for team/V2-03 (a190c6d).

Normal tests assert properties that MUST hold.
``@pytest.mark.xfail(strict=True, ...)`` marks confirmed P1/P2 bugs found during audit.
100% synthetic data; cross-platform Python 3.9+.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest

from ivn.canal import CanalPath
from ivn.case_store import CaseError, create_case, load_case_plan
from ivn.catalog import CatalogError, CatalogItem, HandpiecePreset, review_catalog
from ivn.decision.model import ImplantPlan
from ivn.guide import (
    DrillKitSpec,
    GuideError,
    LipHeight,
    LipSpec,
    SleeveSpec,
    check_catalog_guide,
    check_kit_compatibility,
    drill_depth_mm,
    resolve_sleeve,
)
from ivn.guide_body import GuideBodyError, bore_diameter_mm, seat_spec_bsr
from ivn.guide_pipeline import (
    GuidePipelineError,
    GuidePipelineSettings,
    SleeveInput,
    run_guide_from_pose,
    run_guide_pipeline,
)
from ivn.multi_implant import ImplantSolid, MultiImplantError
from ivn.safety_link import (
    CanalSafetyConfig,
    DrillSafetyConfig,
    PairSafetyConfig,
    SafetyLinkConfig,
    SafetyLinkError,
    measure_safety,
)

HP = HandpiecePreset("SYNTH-HP", "SYNTH-KIT", 19.0, 31.0, "audit synthetic fixture")
KIT = DrillKitSpec(0.5, (18.0, 26.0), "SYNTH-KIT", ("I", "J"), HP)
PLAN_I = ImplantPlan("standard", 4.0, 10.0, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), "none", catalog_ref="I")
PLAN_J = ImplantPlan("standard", 4.0, 10.0, (12.0, 0.0, 0.0), (0.0, 0.0, 1.0), "none", catalog_ref="J")
SLEEVE = SleeveSpec(4.95, 6.95, 4.0, 3.0)
SLEEVE_LIP = SleeveSpec(4.95, 6.95, 4.0, 3.0, LipSpec(8.0, 1.0))


def _docs(include_lip: bool = False):
    sleeve = dict(
        component="sleeve",
        catalog_ref="S",
        inner_diameter_mm=4.95,
        outer_diameter_mm=6.95,
        height_mm=4.0,
        offset_mm=3.0,
    )
    if include_lip:
        sleeve["lip"] = dict(diameter_mm=8.0, height_mm=1.0)
    parts = [
        dict(component="implant", catalog_ref="I", diameter_mm=4.0, apex_diameter_mm=3.0, length_mm=10.0),
        dict(component="scanbody", catalog_ref="B", diameter_mm=4.0, length_mm=7.0, offset_mm=-1.0),
        sleeve,
        dict(component="abutment", catalog_ref="A", diameter_mm=3.0, length_mm=6.0, angle_deg=0.0),
        dict(component="pin", catalog_ref="P", diameter_mm=2.0, length_mm=10.0, handle_length_mm=3.0),
    ]
    saved = dict(
        schema_version=11,
        units="mm",
        catalog_version="1",
        components=parts,
        kit_ref="SYNTH-KIT",
        handpiece=asdict(HP),
    )
    current = [dict(p, ref=p["catalog_ref"]) for p in parts]
    catalog = dict(units="mm", catalog_version="1", items=current[:1], components=current[1:])
    return saved, catalog


# ---------------------------------------------------------------------------
# 1. Dimension tampering: +/- 1 ULP, NaN/Inf/negative/wrong types, OverflowError
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("direction", [math.inf, -math.inf])
def test_1ulp_tamper_every_component_field_blocked_end_to_end(tmp_path: Path, direction: float):
    saved, catalog = _docs(include_lip=True)
    case_dir = create_case(tmp_path, "IVN-ULP-1")
    plan_path = case_dir / "plan" / "plan.json"

    for comp in saved["components"]:
        kind = comp["component"]
        for field, val in list(comp.items()):
            if field.endswith(("_mm", "_deg")):
                tampered_doc = json.loads(json.dumps(saved))
                idx = saved["components"].index(comp)
                tampered_doc["components"][idx][field] = float(np.nextafter(float(val), direction))
                raw_text = json.dumps(tampered_doc, indent=2)
                plan_path.write_text(raw_text, encoding="utf-8")

                raw, review = load_case_plan(case_dir, catalog)
                assert raw == tampered_doc
                assert plan_path.read_text(encoding="utf-8") == raw_text
                assert any(d.component == kind and d.field == field for d in review.differences)

                with pytest.raises(SafetyLinkError):
                    measure_safety(
                        PLAN_I,
                        SafetyLinkConfig(
                            canal=CanalSafetyConfig(
                                CanalPath(np.array([[-20.0, 0.0, 14.0], [20.0, 0.0, 14.0]]), 1.0),
                                DrillSafetyConfig(SLEEVE_LIP, KIT),
                            ),
                            catalog_review=review,
                        ),
                        error_budget_mm=0.0,
                    )
                with pytest.raises(GuidePipelineError):
                    run_guide_pipeline(
                        None,
                        None,
                        footprint_points_lps=[(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)],
                        sleeves=(SleeveInput(PLAN_I, SLEEVE_LIP),),
                        catalog_review=review,
                        kit=KIT,
                        settings=GuidePipelineSettings("lower", 0.5, 0.05, 0.25, 1e-6, 1.0),
                        output_dir=tmp_path / f"out_{kind}_{field}_{direction > 0}",
                    )

    # Lip subfields +/- 1 ULP
    for lip_field in ("diameter_mm", "height_mm"):
        tampered_doc = json.loads(json.dumps(saved))
        tampered_doc["components"][2]["lip"][lip_field] = float(
            np.nextafter(float(tampered_doc["components"][2]["lip"][lip_field]), direction)
        )
        plan_path.write_text(json.dumps(tampered_doc), encoding="utf-8")
        _, review = load_case_plan(case_dir, catalog)
        assert any(d.field == f"lip.{lip_field}" for d in review.differences)
        with pytest.raises(CatalogError):
            check_catalog_guide(review, (PLAN_I,), (SLEEVE_LIP,), KIT)


@pytest.mark.parametrize("direction", [math.inf, -math.inf])
def test_1ulp_tamper_runtime_specs_and_pose_blocked(tmp_path: Path, direction: float):
    saved, catalog = _docs(include_lip=True)
    review = review_catalog(saved, catalog)

    # ImplantPlan diameter/length +/- 1 ULP
    for field in ("diameter_mm", "length_mm"):
        bad_plan = replace(PLAN_I, **{field: float(np.nextafter(getattr(PLAN_I, field), direction))})
        with pytest.raises(CatalogError):
            review.implant_for(bad_plan)
        with pytest.raises(GuideError):
            check_catalog_guide(review, (bad_plan,), (SLEEVE_LIP,), KIT)
        with pytest.raises(SafetyLinkError):
            measure_safety(bad_plan, SafetyLinkConfig(catalog_review=review), error_budget_mm=0.0)
        with pytest.raises(GuidePipelineError):
            run_guide_from_pose(
                [],
                [],
                platform_lps=PLAN_I.platform_lps,
                axis_lps=PLAN_I.axis_lps,
                diameter_mm=getattr(bad_plan, "diameter_mm"),
                length_mm=getattr(bad_plan, "length_mm"),
                teeth_points_lps=None,
                jaw="lower",
                output_dir=tmp_path / f"pose_{field}",
                saved_input=SleeveInput(PLAN_I, SLEEVE_LIP),
                catalog_review=review,
                kit=KIT,
            )

    # SleeveSpec & LipSpec +/- 1 ULP
    for field in ("inner_diameter_mm", "outer_diameter_mm", "height_mm", "offset_mm"):
        bad_sleeve = replace(SLEEVE_LIP, **{field: float(np.nextafter(getattr(SLEEVE_LIP, field), direction))})
        with pytest.raises(GuideError):
            check_catalog_guide(review, (PLAN_I,), (bad_sleeve,), KIT)
    for lip_field in ("diameter_mm", "height_mm"):
        bad_lip = replace(SLEEVE_LIP.lip, **{lip_field: float(np.nextafter(getattr(SLEEVE_LIP.lip, lip_field), direction))})
        with pytest.raises(GuideError):
            check_catalog_guide(review, (PLAN_I,), (replace(SLEEVE_LIP, lip=bad_lip),), KIT)

    # HandpiecePreset +/- 1 ULP
    for hp_field in ("short_mm", "long_mm"):
        bad_hp = replace(HP, **{hp_field: float(np.nextafter(getattr(HP, hp_field), direction))})
        bad_kit = replace(KIT, handpiece=bad_hp)
        with pytest.raises(GuideError):
            check_catalog_guide(review, (PLAN_I,), (SLEEVE_LIP,), bad_kit)


def test_stepped_seat_and_drill_depth_precision_and_tol():
    d1_ulp = float(np.nextafter(5.0, math.inf))
    seat_exact = seat_spec_bsr(5.0, 4.0, 0.2, 0.5, opening_side="coronal", shoulder_from_bottom_mm=2.0)
    seat_ulp = seat_spec_bsr(d1_ulp, 4.0, 0.2, 0.5, opening_side="coronal", shoulder_from_bottom_mm=2.0)
    assert seat_ulp.seat_diameter_mm != seat_exact.seat_diameter_mm
    assert bore_diameter_mm(float(np.nextafter(4.95, math.inf)), 0.2) != bore_diameter_mm(4.95, 0.2)

    with pytest.raises(GuideBodyError):
        seat_spec_bsr(4.0, 4.0, 0.2, 0.0, opening_side="coronal", shoulder_from_bottom_mm=2.0)
    with pytest.raises(GuideBodyError):
        bore_diameter_mm(4.95, -0.01)

    # Documented K3 _FIT_TOL_MM = 1e-9: 1 ULP short is accepted with negative tiny spare; 2e-9 short is no_fit.
    total = 10.0 + 3.0 + 4.0 + 0.5  # 17.5
    dd_1ulp_short = drill_depth_mm(PLAN_I, SLEEVE, replace(KIT, available_drill_lengths_mm=(float(np.nextafter(total, -math.inf)),)))
    assert dd_1ulp_short.status == "selected" and dd_1ulp_short.spare_mm < 0.0
    dd_2nm_short = drill_depth_mm(PLAN_I, SLEEVE, replace(KIT, available_drill_lengths_mm=(total - 2e-9,)))
    assert dd_2nm_short.status == "no_fit"


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, True, False, "4.0", None, -1.0, 0.0])
def test_non_finite_negative_zero_and_bad_types_rejected(bad):
    with pytest.raises(CatalogError):
        CatalogItem("M", "m", "R", bad, 10.0, "standard", "P")  # type: ignore[arg-type]
    with pytest.raises(CatalogError):
        HandpiecePreset("H", "K", bad, 31.0, "src")  # type: ignore[arg-type]
    with pytest.raises(GuideError):
        SleeveSpec(bad, 6.95, 4.0, 3.0)  # type: ignore[arg-type]
    with pytest.raises(MultiImplantError):
        ImplantSolid.cylinder("id", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 10.0, bad)  # type: ignore[arg-type]


def test_huge_int_overflow_handled_as_domain_error(tmp_path: Path):
    huge = 10**400
    saved, catalog = _docs()
    saved["components"][0]["diameter_mm"] = huge
    case_dir = create_case(tmp_path, "IVN-HUGE-1")
    (case_dir / "plan" / "plan.json").write_text(json.dumps(saved), encoding="utf-8")

    with pytest.raises(CaseError):
        load_case_plan(case_dir, catalog)
    with pytest.raises(CatalogError):
        CatalogItem("M", "m", "R", huge, 10.0, "standard", "P")
    with pytest.raises(GuideError):
        LipHeight(huge, 2.0, False)
    with pytest.raises(GuideError):
        SleeveSpec(huge, 6.95, 4.0, 3.0)
    with pytest.raises(MultiImplantError):
        ImplantSolid.cylinder("id", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 10.0, huge)
    with pytest.raises(SafetyLinkError):
        measure_safety(PLAN_I, SafetyLinkConfig(), error_budget_mm=huge)


# ---------------------------------------------------------------------------
# 2. Sleeve provenance priority, schema <= 10 collar & lip edge cases
# ---------------------------------------------------------------------------


def test_sleeve_provenance_priority_and_tampered_saved():
    cat_slv = SleeveSpec(4.95, 7.5, 4.0, 3.5)
    saved_slv = SleeveSpec(4.95, 6.95, 4.0, 3.0)

    s1, src1 = resolve_sleeve(saved=saved_slv, catalog=cat_slv, wall_mm=2.7, per_implant=True)
    assert s1 is saved_slv and src1 == "saved"

    s2, src2 = resolve_sleeve(saved=None, catalog=cat_slv, wall_mm=2.7, per_implant=True)
    assert s2 is cat_slv and src2 == "catalog"

    s3, src3 = resolve_sleeve(saved=None, catalog=None, wall_mm=2.7, per_implant=False)
    assert s3 == SleeveSpec(4.95, 6.95, 4.0, 9.0) and src3 == "bsr_observed_common"

    s4, src4 = resolve_sleeve(saved=None, catalog=None, wall_mm=2.7, per_implant=True)
    assert s4.inner_diameter_mm == 4.95
    assert s4.outer_diameter_mm == pytest.approx(10.35)
    assert (s4.height_mm, s4.offset_mm, src4) == (4.0, 9.0, "bsr_observed_slot")

    # Tampered saved must NOT be silently overwritten by catalog, and must be caught at check_catalog_guide
    tampered_saved = replace(saved_slv, outer_diameter_mm=float(np.nextafter(saved_slv.outer_diameter_mm, math.inf)))
    si = SleeveInput.from_records(PLAN_I, saved=tampered_saved, catalog=cat_slv, per_implant=True, wall_mm=2.7)
    assert si.sleeve is tampered_saved and si.source == "saved"
    review = review_catalog(*_docs())
    with pytest.raises(GuideError, match="Sleeve S"):
        check_catalog_guide(review, (PLAN_I,), (si.sleeve,), KIT)

    # Corrupt saved type fails immediately instead of falling back to catalog
    with pytest.raises(GuideError):
        resolve_sleeve(saved="bad", catalog=cat_slv, wall_mm=2.7, per_implant=True)  # type: ignore[arg-type]


@pytest.mark.parametrize("schema", [1, 9, 10, 11, 12])
def test_schema_10_vs_11_missing_or_present_collar(schema: int):
    saved, catalog = _docs()
    saved["schema_version"] = schema
    del saved["components"][0]["diameter_mm"]

    rev = review_catalog(saved, catalog)
    expected_field = "unverified_neck" if schema <= 10 else "diameter_mm"
    assert [d.field for d in rev.differences] == [expected_field]
    assert rev.implants == ()
    with pytest.raises(CatalogError):
        rev.require_match()
    with pytest.raises(CatalogError):
        rev.implant_for(PLAN_I)

    # If legacy schema <= 10 actually persisted diameter_mm, exact match passes and 1 ULP fails
    saved_with_neck, _ = _docs()
    saved_with_neck["schema_version"] = schema
    assert review_catalog(saved_with_neck, catalog).differences == ()
    saved_with_neck["components"][0]["diameter_mm"] = float(np.nextafter(4.0, math.inf))
    assert [d.field for d in review_catalog(saved_with_neck, catalog).differences] == ["diameter_mm"]


@pytest.mark.parametrize("local", [-5.0, -1e-16, 0.0, 1e-16, 1.5, None])
@pytest.mark.parametrize("for_all", [False, True])
def test_lip_height_sentinel_zero_negative_and_flags(local, for_all: bool):
    lip = LipHeight(local, 2.0, for_all)
    expected_shared = for_all or local is None or local < 0.0
    assert lip.source == ("shared" if expected_shared else "local")
    assert lip.value_mm == (2.0 if expected_shared else local)
    round_tripped = LipHeight.from_dict(json.loads(json.dumps(lip.to_dict())))
    assert round_tripped == lip


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(local_mm=None, shared_mm=None, for_all=False),
        dict(local_mm=-1.0, shared_mm=None, for_all=False),
        dict(local_mm=1.0, shared_mm=None, for_all=True),
        dict(local_mm=math.nan, shared_mm=1.0, for_all=False),
        dict(local_mm=1.0, shared_mm=math.nan, for_all=False),
        dict(local_mm=1.0, shared_mm=math.inf, for_all=True),
        dict(local_mm=1.0, shared_mm=-0.1, for_all=True),
        dict(local_mm=True, shared_mm=1.0, for_all=False),
        dict(local_mm=1.0, shared_mm=1.0, for_all=1),
    ],
)
def test_lip_height_invalid_cases_rejected(kwargs):
    with pytest.raises(GuideError):
        LipHeight(**kwargs)


# ---------------------------------------------------------------------------
# 3. Whole-plan drill kit compatibility (1..34 slots, partial, swapped, missing)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_slots", [1, 2, 32, 34])
def test_whole_plan_kit_compatibility_blocks_on_any_slot(tmp_path: Path, n_slots: int):
    saved, catalog = _docs()
    refs = tuple(f"IMP-{k}" for k in range(n_slots))
    saved["components"] = []
    catalog["items"] = []
    plans = []
    sleeves = []
    for k, ref in enumerate(refs):
        imp = dict(component="implant", catalog_ref=ref, diameter_mm=4.0, apex_diameter_mm=3.0, length_mm=10.0)
        slv = dict(
            component="sleeve",
            catalog_ref=f"SLV-{k}",
            inner_diameter_mm=4.95,
            outer_diameter_mm=6.95,
            height_mm=4.0,
            offset_mm=3.0,
        )
        saved["components"].extend([imp, slv])
        catalog["items"].append(dict(imp, ref=ref))
        catalog["components"].append(dict(slv, ref=f"SLV-{k}"))
        plans.append(ImplantPlan("standard", 4.0, 10.0, (float(k * 10), 0.0, 0.0), (0.0, 0.0, 1.0), "none", catalog_ref=ref))
        sleeves.append(SleeveInput(plans[-1], SLEEVE))

    review = review_catalog(saved, catalog)
    full_kit = DrillKitSpec(0.5, (18.0, 26.0), "SYNTH-KIT", refs, HP)
    check_catalog_guide(review, plans, tuple(s.sleeve for s in sleeves), full_kit)

    # Drop ONLY the last slot from compatible_implant_refs (including index 33 > 32)
    partial_kit = replace(full_kit, compatible_implant_refs=refs[:-1] if n_slots > 1 else ("OTHER",))
    expected_idx = n_slots - 1
    with pytest.raises(GuideError, match=rf"implant\[{expected_idx}\]"):
        check_kit_compatibility(plans, partial_kit, saved_kit_ref="SYNTH-KIT", saved_handpiece=HP)
    with pytest.raises(GuidePipelineError, match=rf"implant\[{expected_idx}\]"):
        run_guide_pipeline(
            None,
            None,
            footprint_points_lps=[(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)],
            sleeves=sleeves,
            catalog_review=review,
            kit=partial_kit,
            settings=GuidePipelineSettings("lower", 0.5, 0.05, 0.25, 1e-6, 1.0),
            output_dir=tmp_path / f"blocked_{n_slots}",
        )
    assert not (tmp_path / f"blocked_{n_slots}").exists()


def test_swapped_handpiece_missing_ref_item_and_reversed_order():
    with pytest.raises(CatalogError):
        HandpiecePreset("H", "SYNTH-KIT", 31.0, 19.0, "swapped")
    with pytest.raises(CatalogError):
        HandpiecePreset("H", "SYNTH-KIT", 25.0, 25.0, "equal")

    saved, catalog = _docs()
    saved["components"].append(dict(saved["components"][0], catalog_ref="J"))
    saved["components"].append(dict(saved["components"][2]))
    catalog["items"].append(dict(catalog["items"][0], ref="J"))
    review = review_catalog(saved, catalog)

    # Reversed implant order rejected
    with pytest.raises(GuideError):
        check_catalog_guide(review, (PLAN_J, PLAN_I), (SLEEVE, SLEEVE), KIT)

    # Missing catalog_ref on second implant
    bad_plan = replace(PLAN_J, catalog_ref=None)
    with pytest.raises(GuideError):
        check_catalog_guide(review, (PLAN_I, bad_plan), (SLEEVE, SLEEVE), KIT)


def test_measure_safety_with_drill_on_valid_multi_implant_plan():
    saved, catalog = _docs()
    saved["components"].extend([dict(saved["components"][0], catalog_ref="J"), dict(saved["components"][2])])
    catalog["items"].append(dict(catalog["items"][0], ref="J"))
    review = review_catalog(saved, catalog)
    assert not review.differences and len(review.implants) == 2

    canal = CanalPath(np.array([[-20.0, 0.0, 14.0], [20.0, 0.0, 14.0]]), 1.0)
    other = ImplantSolid.from_plan(PLAN_J, "neighbor", catalog_item=review.implant_for(PLAN_J))
    # Pairs-only works with multi-implant CatalogReview:
    pairs_res = measure_safety(
        PLAN_I,
        SafetyLinkConfig(pairs=PairSafetyConfig((other,), 1.0, 20.0), catalog_review=review),
        error_budget_mm=0.0,
    )
    assert pairs_res.metrics["pair_min_surface_distance_mm"] == pytest.approx(8.0)

    # Enabling canal.drill with the SAME valid multi-implant CatalogReview currently fails!
    drill_res = measure_safety(
        PLAN_I,
        SafetyLinkConfig(canal=CanalSafetyConfig(canal, DrillSafetyConfig(SLEEVE, KIT)), catalog_review=review),
        error_budget_mm=0.0,
    )
    assert drill_res.metrics["clearance_drill_canal_mm"] is not None


# ---------------------------------------------------------------------------
# 4. Keep-safeguards & geometry: G1-G3, canal lower-bound <= 0 & collisions
# ---------------------------------------------------------------------------


def test_keep_safeguards_canal_collision_taper_and_pipeline_g1_g3(tmp_path: Path):
    saved, catalog = _docs()
    saved["components"][0]["apex_diameter_mm"] = catalog["items"][0]["apex_diameter_mm"] = 5.0
    review = review_catalog(saved, catalog)
    path = CanalPath(np.array([[-20.0, 0.0, 12.0], [20.0, 0.0, 12.0]]), 1.0)

    cfg = SafetyLinkConfig(
        canal=CanalSafetyConfig(path, DrillSafetyConfig(SLEEVE, KIT)),
        pairs=PairSafetyConfig((ImplantSolid.cylinder("n", (4.4, 0.0, 0.0), (0.0, 0.0, 1.0), 10.0, 4.0),), 1.0, 20.0),
        catalog_review=review,
    )
    res = measure_safety(PLAN_I, cfg, error_budget_mm=0.0)
    # Tapered apex 5.0 (r=2.5) at z=10 vs canal at z=12 (r=1.0) => clearance = 2 - 2.5 - 1 = -1.5 <= 0
    assert res.metrics["clearance_canal_path_mm"] <= 0.0
    assert res.metrics["collision_canal_path"] is True
    assert res.metrics["collision_drill_canal"] is True
    # Neighbor at x=4.4 (r=2.0) overlaps tapered apex (r=2.5 at z=10): 2.0 + 2.5 = 4.5 > 4.4
    assert res.metrics["pair_overlap"] is True
    assert res.metrics["pair_min_surface_distance_mm"] == 0.0

    # Valid pipeline export on closed box produces watertight 1-component STL satisfying G1-G3
    from ivn.guide_body import SleeveSeatSpec
    from ivn.guide_window import PRESET_PATH
    from tests.test_mesh_offset import box

    v, f = box((3.0, 3.0, 4.0))
    v[:, 2] += 4.0
    preset = json.loads(PRESET_PATH.read_text(encoding="utf-8"))
    for key, val in (("guide.thickness_mm", 1.5), ("guide.offset_mm", 0.4)):
        preset["values"][key].update(value=val, source="synthetic audit preset")
    gp_path = tmp_path / "audit_guide_preset.json"
    gp_path.write_text(json.dumps(preset), encoding="utf-8")

    footprint = np.array([[-6.5, -6.5, 0.0], [6.5, -6.5, 0.0], [6.5, 6.5, 0.0], [-6.5, 6.5, 0.0]])
    plan = ImplantPlan("standard", 4.0, 10.0, (7.0, 0.0, 2.0), (0.0, 0.0, 1.0), "none", catalog_ref="I")
    slv = SleeveSpec(2.0, 6.6, 4.0, 1.0)
    seat = SleeveSeatSpec(3.6, 2.0, "coronal", 2.0)
    saved["components"][2].update(inner_diameter_mm=2.0, outer_diameter_mm=6.6, height_mm=4.0, offset_mm=1.0)
    catalog["components"][1].update(inner_diameter_mm=2.0, outer_diameter_mm=6.6, height_mm=4.0, offset_mm=1.0)
    rev_g = review_catalog(saved, catalog)

    # G1 thin-wall safeguard still blocks when sleeve outer is too thin for default 3.0 mm thickness
    thin_dir = tmp_path / "thin_blocked"
    with pytest.raises(GuidePipelineError, match="thân mỏng"):
        run_guide_pipeline(
            v,
            f,
            footprint_points_lps=footprint,
            sleeves=(SleeveInput(plan, slv, seat, source="saved"),),
            catalog_review=rev_g,
            kit=KIT,
            settings=GuidePipelineSettings("upper", 0.0, 0.001, 0.23, 1e-6, 1.0),
            insertion_direction=(0.0, 0.0, 1.0),
            output_dir=thin_dir,
        )
    assert not thin_dir.exists()

    out_dir = tmp_path / "valid_guide"
    result = run_guide_pipeline(
        v,
        f,
        footprint_points_lps=footprint,
        sleeves=(SleeveInput(plan, slv, seat, source="saved"),),
        catalog_review=rev_g,
        kit=KIT,
        settings=GuidePipelineSettings("upper", 0.0, 0.001, 0.35, 1e-6, 1.0),
        insertion_direction=(0.0, 0.0, 1.0),
        guide_preset_path=gp_path,
        output_dir=out_dir,
    )
    assert result.stl_path.is_file() and result.metadata_path.is_file()
    assert result.guide.body.checks["closed_manifold"] is True
    assert result.guide.body.checks["n_components"] == 1
    assert result.metadata["kit_ref"] == "SYNTH-KIT"
    assert result.metadata["catalog_version"] == "1"
    assert result.metadata["sleeve_sources"][0]["source"] == "saved"
