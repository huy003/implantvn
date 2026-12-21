"""Exact stop boundaries through catalog, runtime, QC, reporting and compatibility."""
from dataclasses import replace
from fractions import Fraction
import json
import math

import pytest

from tests.test_s3_cat_4_export_gate_wiring import _make_ready_bundle
from tests.test_s3_cat_5_vendor_mechanics_and_vision_ocr import _bundle, _codes, _fake_session, _install
from ImplantVNLib.logic import real_plan
from ImplantVNLib.ui.drill_protocol_panel import format_compatibility_combo_rationale
from ImplantVNLib.logic.drill_sequence_qc_step import (
    DrillSequenceQCStepError, evaluate_drilling_sequence_with_preset,
)
from ivn import catalog, report_data
from ivn.drill_protocol import build_drilling_sequence
from ivn.guide import GuideError
from ivn.kit_compatibility_matrix import (
    ALLOWED_GUIDANCE_TYPES, KitCompatibilityError, _stop_decision, build_kit_compatibility_matrix,
)


def _three_steps(mode, flat, tips=("0.3", "0.5", "0.7")):
    data = _make_ready_bundle(flat_protocol=flat)
    kit = data["drill_kit"]
    kit.update(guidance_type=mode, handpiece_head_height_mm=12,
               compatible_sleeve_refs=["ALP-SLV-50"])
    if mode != "c_stop":
        del kit["drill_stop"]
    if mode == "sleeve_in_sleeve":
        kit.update(key_id_mm=4.1, key_od_mm=4.8, key_height_mm=1)
    else:
        data["components"][0]["inner_diameter_mm"] = 4.2
        if mode == "integrated_collar":
            kit["stopper_diameter_mm"] = 5.1
    steps = kit["drill_protocol"] if flat else kit["drill_protocol"][0]["steps"]
    base = Fraction("19.8") + int(mode == "sleeve_in_sleeve")
    reaches = [base + Fraction(tip) for tip in tips]
    for step, tip, reach in zip(steps, tips, reaches):
        step.update(tip_length_mm=float(tip), working_length_mm=float(reach + Fraction("0.1")),
                    collar_height_mm=0.1)
    kit["available_drill_lengths_mm"] = sorted({s["working_length_mm"] for s in steps})
    return data, kit, steps, reaches


@pytest.mark.parametrize("mode", ["integrated_collar", "sleeve_in_sleeve", "c_stop"])
@pytest.mark.parametrize("flat", [True, False])
@pytest.mark.parametrize("tips", [("0.7",) * 3, ("0.7", "0.5", "0.3")])
def test_panel_and_report_use_final_step_not_spare(tmp_path, monkeypatch, mode, flat, tips):
    data, kit, steps, reaches = _three_steps(mode, flat, tips)
    kit["available_drill_lengths_mm"].insert(0, float(reaches[-1]))
    assert not _codes(data)
    _install(tmp_path, monkeypatch, data)
    seq = real_plan.build_verified_drilling_sequence_for_session_impl(_fake_session())
    seq.validate()
    evaluate_drilling_sequence_with_preset(seq)
    table = report_data.build_drill_protocol_section(seq)["tables"][0]
    combo = build_kit_compatibility_matrix([data]).compatible_combos[0]
    assert Fraction(combo.required_reach_with_tip_exact) == reaches[-1]
    assert Fraction(combo.matched_drill_length_exact) == reaches[-1] + Fraction("0.1")
    assert Fraction(combo.stop_collar_height_exact) == Fraction("0.1")
    assert combo.stop_collar_height_mm == seq.steps[-1].collar_height_mm == 0.1
    assert Fraction(combo.total_vertical_clearance_exact) == max(reaches) + 12
    assert Fraction(combo.actual_vertical_clearance_exact) == max(reaches) + Fraction("12.1")
    panel = format_compatibility_combo_rationale(combo)
    assert "PASS" in panel and f"Cao cữ dừng: {table['rows'][-1][-1]} mm" in panel
    steps[-1]["collar_height_mm"] = 0
    assert "DRILL_COLLAR_HEIGHT_MISMATCH" in _codes(data)
    assert "DRILL_PROTOCOL_INVALID" in build_kit_compatibility_matrix([data]).blocked_combos[0].reason_codes


@pytest.mark.parametrize("mode", ["integrated_collar", "sleeve_in_sleeve"])
@pytest.mark.parametrize("flat", [True, False])
@pytest.mark.parametrize("collar", [None, 0])
def test_missing_final_length_cannot_use_flush_spare(mode, flat, collar):
    data, kit, steps, reaches = _three_steps(mode, flat)
    kit["available_drill_lengths_mm"].append(float(reaches[-1]))
    del steps[-1]["working_length_mm"]
    if collar is None:
        del steps[-1]["collar_height_mm"]
    else:
        steps[-1]["collar_height_mm"] = collar
    combo = build_kit_compatibility_matrix([data]).blocked_combos[0]
    assert "DRILL_PROTOCOL_INVALID" in combo.reason_codes
    assert combo.matched_drill_length_exact is combo.stop_collar_height_exact is None
    assert "FAIL" in format_compatibility_combo_rationale(combo)


@pytest.mark.parametrize("flat", [True, False])
@pytest.mark.parametrize("declared", [True, False])
def test_implicit_c_stop_cannot_infer_flush_collar(flat, declared):
    data, kit, steps, reaches = _three_steps("c_stop", flat)
    if not declared:
        del kit["guidance_type"]
    kit["available_drill_lengths_mm"] = [float(reaches[-1])]
    for step in steps:
        del step["tip_length_mm"], step["working_length_mm"]
        step["collar_height_mm"] = 0
    combo = build_kit_compatibility_matrix([data]).blocked_combos[0]
    assert ("DRILL_PROTOCOL_INVALID" if declared else "MISSING_GUIDANCE_TYPE") in combo.reason_codes
    assert combo.stop_collar_height_mm is combo.matched_drill_length_mm is None


@pytest.fixture(scope="module")
def three_step_sequences(tmp_path_factory):
    originals = {}
    for mode in ("c_stop", "integrated_collar", "sleeve_in_sleeve"):
        for flat in (True, False):
            data, _, _, _ = _three_steps(mode, flat)
            with pytest.MonkeyPatch.context() as patch:
                _install(tmp_path_factory.mktemp("kit"), patch, data)
                seq = real_plan.build_verified_drilling_sequence_for_session_impl(_fake_session())
                assert seq is not None
                originals[mode, flat] = seq
    return originals


@pytest.mark.parametrize("flat", [True, False])
@pytest.mark.parametrize("mode", ["c_stop", "integrated_collar", "sleeve_in_sleeve", "unknown"])
@pytest.mark.parametrize("index", [0, 1, 2])
@pytest.mark.parametrize("direction", [-1, 0, 1])
def test_per_step_exact_boundary_with_spares(three_step_sequences, mode, flat, index, direction):
    original = three_step_sequences["integrated_collar" if mode == "unknown" else mode, flat]
    data, kit, steps, reaches = _three_steps(mode, flat)
    reach = reaches[index]
    w = float(reach) if not direction else math.nextafter(float(reach), direction * math.inf)
    gap = Fraction(str(w)) - reach
    steps[index].update(working_length_mm=w, collar_height_mm=float(max(0, gap)))
    valid = mode != "unknown" and (gap > 0 or (gap == 0 and mode != "c_stop"))
    lengths = {step["working_length_mm"] for step in steps}
    for extra in (set(), {float(reach), float(reach + Fraction("0.2"))}):
        kit["available_drill_lengths_mm"] = sorted(lengths | extra)
        assert bool(_codes(data)) == (not valid)
        drills = list(original.kit.drills)
        drills[index] = replace(drills[index], working_length_mm=w)
        runtime = replace(original.kit, guidance_type=mode, drills=tuple(drills),
                          available_drill_lengths_mm=tuple(kit["available_drill_lengths_mm"]))
        args = (original.plan, original.sleeve, runtime, original.catalog_review)
        if not valid:
            with pytest.raises(GuideError):
                build_drilling_sequence(*args)
            _assert_detached_rejected(replace(original, kit=runtime))
        if mode == "unknown":
            with pytest.raises(KitCompatibilityError, match="INVALID_GUIDANCE_TYPE"):
                build_kit_compatibility_matrix([data])
            continue
        matrix = build_kit_compatibility_matrix([data])
        if valid:
            seq = build_drilling_sequence(*args)
            seq.validate()
            evaluate_drilling_sequence_with_preset(seq)
            report = report_data.build_drill_protocol_table(seq)["drilling_sequence"]
            assert report[index]["collar_height_mm"] == float(gap)
            combo = matrix.compatible_combos[0]
            assert combo.stop_collar_height_mm == report[-1]["collar_height_mm"]
            assert Fraction(combo.matched_drill_length_exact) == Fraction(str(steps[-1]["working_length_mm"]))
            assert Fraction(combo.stop_collar_height_exact) == (gap if index == 2 else Fraction("0.1"))
        else:
            assert "DRILL_LENGTH_INSUFFICIENT" in matrix.blocked_combos[0].reason_codes


def _assert_detached_rejected(detached):
    with pytest.raises(GuideError):
        detached.validate()
    with pytest.raises(DrillSequenceQCStepError):
        evaluate_drilling_sequence_with_preset(detached)
    with pytest.raises(GuideError):
        report_data.build_drill_protocol_section(detached)


@pytest.mark.parametrize("mode", ["c_stop", "integrated_collar", "sleeve_in_sleeve", "unknown"])
@pytest.mark.parametrize("direction", [-1, 0, 1])
def test_exact_reach_chain(tmp_path, monkeypatch, mode, direction):
    data = _bundle("integrated_collar" if mode == "unknown" else mode)
    kit = data["drill_kit"]
    kit["handpiece_head_height_mm"] = 12
    if mode != "sleeve_in_sleeve":
        data["components"][0]["inner_diameter_mm"] = 4.2  # 0.2 mm radial clearance
    _install(tmp_path, monkeypatch, data)
    original = real_plan.build_verified_drilling_sequence_for_session_impl(_fake_session())
    assert original is not None

    nominal = 10 + 5 + 4 + Fraction("0.8") + int(mode == "sleeve_in_sleeve")
    reach = nominal + Fraction("0.7")
    w = float(reach) if direction == 0 else math.nextafter(float(reach), direction * math.inf)
    gap = Fraction(str(w)) - reach
    first, last = kit["drill_protocol"][0]["steps"]
    first.update(working_length_mm=float(nominal + Fraction("0.4")), collar_height_mm=0.1)
    last.update(working_length_mm=w, collar_height_mm=float(max(0, gap)))
    kit.update(guidance_type=mode, available_drill_lengths_mm=[first["working_length_mm"], w])
    runtime = replace(original.kit, guidance_type=mode,
                      available_drill_lengths_mm=kit["available_drill_lengths_mm"],
                      drills=tuple(replace(d, working_length_mm=s["working_length_mm"])
                                   for d, s in zip(original.kit.drills, (first, last))))
    valid = mode != "unknown" and (gap > 0 or (gap == 0 and mode != "c_stop"))
    if not valid:
        expected = ("INVALID_GUIDANCE_TYPE" if mode == "unknown" else
                    "DRILL_WORKING_LENGTH_INSUFFICIENT" if gap < 0 else "DRILL_FLUSH_SHOULDER_NO_COLLAR")
        assert expected in _codes(data)
        with pytest.raises(GuideError):
            build_drilling_sequence(original.plan, original.sleeve, runtime, original.catalog_review)
        _assert_detached_rejected(replace(original, kit=runtime))
        if mode == "unknown":
            with pytest.raises(KitCompatibilityError, match="INVALID_GUIDANCE_TYPE"):
                build_kit_compatibility_matrix([data])
        else:
            # Even another usable length must not rescue an invalid step.
            for extra in ([], [22]):
                kit["available_drill_lengths_mm"] = [first["working_length_mm"], w] + extra
                blocked = build_kit_compatibility_matrix([data]).blocked_combos
                assert "DRILL_LENGTH_INSUFFICIENT" in blocked[0].reason_codes
        return

    assert not _codes(data)
    seq = build_drilling_sequence(original.plan, original.sleeve, runtime, original.catalog_review)
    seq.validate()
    assert seq.steps[-1].tip_depth_mm == float(reach)
    assert seq.steps[-1].collar_height_mm == float(gap)
    qc, _, _ = evaluate_drilling_sequence_with_preset(seq)
    assert [step.target_depth_mm for step in qc.steps] == [10.3, 10.7]
    assert report_data.build_drill_protocol_section(seq)["tables"]
    combo = build_kit_compatibility_matrix([data]).compatible_combos[0]
    assert Fraction(combo.required_reach_with_tip_exact) == reach
    assert Fraction(combo.stop_collar_height_exact) == gap

    for value in (False, -0.1, 0.1 if gap == 0 else 0):
        forged = replace(seq.steps[-1], collar_height_mm=value)
        _assert_detached_rejected(replace(seq, steps=(seq.steps[0], forged)))
    if gap == 0:
        for invalid in (False, -0.1):
            last["collar_height_mm"] = invalid
            assert _codes(data)
            with pytest.raises(KitCompatibilityError):
                build_kit_compatibility_matrix([data])
        del last["collar_height_mm"]
        assert build_kit_compatibility_matrix([data]).compatible_combos
        _install(tmp_path, monkeypatch, data)
        assert real_plan.build_verified_drilling_sequence_for_session_impl(_fake_session()) == seq
        last["collar_height_mm"] = 0.1
        assert "DRILL_PROTOCOL_INVALID" in build_kit_compatibility_matrix([data]).blocked_combos[0].reason_codes


def test_drill_template_describes_step_reach(tmp_path):
    path = catalog.generate_commercial_catalog_template(tmp_path)["kit_template"]
    guide = json.loads(path.read_text(encoding="utf-8"))["_FIELD_GUIDE"]["drill_protocol"]
    for term in ("key_height_mm", "step.tip_length_mm", "drill_tip_length_mm", "allow_two_step_protocol",
                 "two_step_rationale", "c_stop", "sleeve_in_sleeve", "integrated_collar"):
        assert term in guide


# ---------------------------------------------------------------------------
# S3-CAT-8-FIX3: one depth rule for every data source
# ---------------------------------------------------------------------------

MODES = ("c_stop", "integrated_collar", "sleeve_in_sleeve")
VENDOR = ("integrated_collar", "sleeve_in_sleeve")
TOL = Fraction(1, 2)


def _only_combo(data, **kwargs):
    matrix = build_kit_compatibility_matrix([data], **kwargs)
    combos = matrix.compatible_combos + matrix.blocked_combos
    assert len(combos) == 1
    _assert_combo_invariants(combos[0])
    return combos[0]


def _assert_combo_invariants(combo, mode=None):
    """compatible <=> no reason; a collar is always W - R of the matched drill."""
    assert combo.compatible is (not combo.reason_codes)
    if combo.stop_collar_height_exact is None:
        assert not combo.compatible
        assert combo.matched_drill_length_exact is None and combo.stop_collar_height_mm is None
    else:
        collar = Fraction(combo.stop_collar_height_exact)
        assert collar == (Fraction(combo.matched_drill_length_exact)
                          - Fraction(combo.required_reach_with_tip_exact))
        assert collar >= 0 and (collar > 0 or mode is None or mode in VENDOR)
    text = format_compatibility_combo_rationale(combo)
    assert ("PASS" in text) is combo.compatible and ("FAIL" in text) is (not combo.compatible)
    if not combo.compatible and combo.stop_collar_height_exact is None:
        assert "Cao cữ dừng: — mm" in text


def _boundary(reach, direction):
    w = float(reach) if not direction else math.nextafter(float(reach), direction * math.inf)
    return w, Fraction(str(w)) - reach


@pytest.mark.parametrize("mode", [*MODES, None, "unknown", "", True, 1])
@pytest.mark.parametrize("gap", [Fraction(-1), -Fraction(1, 10**30), Fraction(0), Fraction(1, 10**30),
                                 Fraction(1, 10), TOL, TOL + Fraction(1, 10**30)])
def test_stop_decision_table(mode, gap):
    reach = Fraction(41, 2)
    known = type(mode) is str and mode in ALLOWED_GUIDANCE_TYPES
    # Rule 3 and rule 4 hold whatever the lengths are.
    assert _stop_decision(mode, None, reach, TOL) == (
        ("DRILL_PROTOCOL_INVALID",) if known else ("MISSING_GUIDANCE_TYPE",), None)
    reasons, collar = _stop_decision(mode, reach + gap, reach, TOL)
    if not known:
        assert (reasons, collar) == (("MISSING_GUIDANCE_TYPE",), None)
    elif gap < 0 or (gap == 0 and mode == "c_stop"):
        assert (reasons, collar) == (("DRILL_LENGTH_INSUFFICIENT",), None)
    elif gap > TOL:
        assert (reasons, collar) == (("DRILL_LENGTH_OUT_OF_STOP_TOLERANCE",), None)
    else:
        assert (reasons, collar) == ((), gap)
        assert _stop_decision(mode, reach + gap, reach, TOL, gap) == ((), gap)
        # Rule 5: a declared collar is W - R, so 0 is valid only when W == R.
        for wrong in {Fraction(0), gap + Fraction(1, 10**30), Fraction(1, 5)} - {gap}:
            assert _stop_decision(mode, reach + gap, reach, TOL, wrong) == (("DRILL_PROTOCOL_INVALID",), None)


def _strip(data, kit, steps, source, w):
    """Reduce a complete bundle to one of the weaker data sources."""
    if source == "no_final_w":
        del steps[-1]["working_length_mm"]
        steps[-1].pop("collar_height_mm", None)
    elif source == "geometry_only":
        for step in steps:
            for field in ("working_length_mm", "tip_length_mm", "collar_height_mm"):
                step.pop(field, None)
    elif source == "nominal_only":
        kit["final_drill_diameter_mm"] = max(step["diameter_mm"] for step in steps)
        del kit["drill_protocol"]
    if source != "steps":
        kit["available_drill_lengths_mm"] = [w]


@pytest.mark.parametrize("flat", [True, False])
@pytest.mark.parametrize("mode", [*MODES, None])
@pytest.mark.parametrize("direction", [-1, 0, 1])
@pytest.mark.parametrize("source", ["steps", "no_final_w", "geometry_only", "nominal_only"])
def test_mode_boundary_source_table(three_step_sequences, mode, direction, source, flat):
    data, kit, steps, reaches = _three_steps(mode or "c_stop", flat)
    w, gap = _boundary(reaches[-1], direction)
    steps[-1].update(working_length_mm=w, collar_height_mm=float(max(0, gap)))
    kit["available_drill_lengths_mm"] = sorted({step["working_length_mm"] for step in steps})
    if mode is None:
        del kit["guidance_type"]
    _strip(data, kit, steps, source, w)
    for legacy_tip in ([False, True] if mode is None and source != "steps" else [False]):
        if legacy_tip:  # the round-3 probe: no mode, no tip at all
            del kit["drill_tip_length_mm"]
            for step in steps:
                step.pop("tip_length_mm", None)
        combo = _only_combo(data)
        _assert_combo_invariants(combo, mode)
        valid = mode is not None and source == "steps" and (gap > 0 or (gap == 0 and mode in VENDOR))
        assert combo.compatible is valid
        if valid:
            break
        expected = ("MISSING_GUIDANCE_TYPE" if mode is None else
                    "DRILL_PROTOCOL_INVALID" if source != "steps" else "DRILL_LENGTH_INSUFFICIENT")
        assert expected in combo.reason_codes
        assert combo.stop_collar_height_exact is combo.matched_drill_length_exact is None
        assert _codes(data)
        if mode is None:
            assert "MISSING_GUIDANCE_TYPE" in _codes(data)
    if not valid:
        return

    # Same collar in the matrix, the panel, the builder, validate, QC and the report.
    assert not _codes(data)
    original = three_step_sequences[mode, flat]
    drills = list(original.kit.drills)
    drills[-1] = replace(drills[-1], working_length_mm=w)
    runtime = replace(original.kit, drills=tuple(drills),
                      available_drill_lengths_mm=tuple(kit["available_drill_lengths_mm"]))
    seq = build_drilling_sequence(original.plan, original.sleeve, runtime, original.catalog_review)
    seq.validate()
    evaluate_drilling_sequence_with_preset(seq)
    report = report_data.build_drill_protocol_table(seq)["drilling_sequence"][-1]["collar_height_mm"]
    assert Fraction(combo.stop_collar_height_exact) == gap
    assert Fraction(combo.matched_drill_length_exact) == Fraction(str(w))
    assert combo.stop_collar_height_mm == seq.steps[-1].collar_height_mm == report == float(gap)
    collar_text = str(seq.steps[-1].collar_height_mm).removesuffix(".0")
    assert f"Cao cữ dừng: {collar_text} mm" in format_compatibility_combo_rationale(combo)
    if gap > 0:  # rule 5: collar 0 with W > R is invalid in every layer
        steps[-1]["collar_height_mm"] = 0
        assert "DRILL_COLLAR_HEIGHT_MISMATCH" in _codes(data)
        blocked = _only_combo(data)
        assert "DRILL_PROTOCOL_INVALID" in blocked.reason_codes and blocked.stop_collar_height_exact is None
        forged = replace(seq.steps[-1], collar_height_mm=0.0)
        _assert_detached_rejected(replace(seq, steps=seq.steps[:-1] + (forged,)))


@pytest.mark.parametrize("flat", [True, False])
@pytest.mark.parametrize("mode", ["unknown", "", None, True, 1, "C_STOP"])
@pytest.mark.parametrize("source", ["steps", "no_final_w", "geometry_only", "nominal_only"])
def test_unknown_mode_blocks_every_source(mode, source, flat):
    data, kit, steps, reaches = _three_steps("integrated_collar", flat)
    kit["guidance_type"] = mode
    _strip(data, kit, steps, source, float(reaches[-1] + Fraction("0.1")))
    with pytest.raises(KitCompatibilityError, match="INVALID_GUIDANCE_TYPE"):
        build_kit_compatibility_matrix([data])


# Round-3 audit probes (AUDIT-CAT8-R3), each against verified and demo matrices.

def _r3_bundle(**kit_fields):
    data, kit, steps, reaches = _three_steps("c_stop", True)
    for field in ("guidance_type", "drill_stop", "drill_tip_length_mm", "drill_protocol"):
        del kit[field]
    for step in steps:
        for field in ("working_length_mm", "tip_length_mm", "collar_height_mm"):
            del step[field]
    kit.update(kit_fields)
    return data, steps


@pytest.mark.parametrize("verified", [True, False])
@pytest.mark.parametrize("lengths", [[19.8], [19.8, 20.0], [20.0], [math.nextafter(19.8, 0)]])
@pytest.mark.parametrize("tip", [None, 0])
@pytest.mark.parametrize("stop", [True, False])
def test_r3_geometry_only_rows_are_never_compatible(verified, lengths, tip, stop):
    reference = _three_steps("c_stop", True)[1]
    data, steps = _r3_bundle(available_drill_lengths_mm=lengths)
    kit = data["drill_kit"]
    kit["drill_protocol"] = steps
    if tip is not None:
        kit["drill_tip_length_mm"] = tip
    if stop:
        kit["drill_stop"] = reference["drill_stop"]
    combo = _only_combo(data, require_verified_vendor=verified)
    assert Fraction(combo.required_reach_with_tip_exact) == Fraction("19.8")
    assert not combo.compatible and combo.reason_codes == ("MISSING_GUIDANCE_TYPE",)
    assert combo.matched_drill_length_exact is combo.stop_collar_height_exact is None
    # Declaring the mode cannot rescue it either: W of the final step is still unknown.
    kit.update(guidance_type="c_stop", drill_tip_length_mm=0.7, drill_stop=reference["drill_stop"])
    declared = _only_combo(data, require_verified_vendor=verified)
    assert "DRILL_PROTOCOL_INVALID" in declared.reason_codes
    assert declared.matched_drill_length_exact is declared.stop_collar_height_exact is None


@pytest.mark.parametrize("verified", [True, False])
@pytest.mark.parametrize("length", [20.5, 20.6])
@pytest.mark.parametrize("mode", [None, *MODES])
def test_r3_kit_without_protocol_never_infers_working_length(verified, length, mode):
    data, steps = _r3_bundle(final_drill_diameter_mm=3.8, drill_tip_length_mm=0.7,
                             available_drill_lengths_mm=[length])
    kit = data["drill_kit"]
    if mode is not None:
        kit["guidance_type"] = mode
        kit.update({"sleeve_in_sleeve": dict(key_id_mm=4.1, key_od_mm=4.8, key_height_mm=1),
                    "integrated_collar": dict(stopper_diameter_mm=5.1)}.get(mode, {}))
    combo = _only_combo(data, require_verified_vendor=verified)
    assert ("MISSING_GUIDANCE_TYPE" if mode is None else "DRILL_PROTOCOL_INVALID") in combo.reason_codes
    assert combo.matched_drill_length_exact is combo.stop_collar_height_exact is None


@pytest.mark.parametrize("flat", [True, False])
@pytest.mark.parametrize("declared", [True, False])
@pytest.mark.parametrize("direction", [0, 1])
def test_r3_c_stop_needs_drill_stop_and_declared_mode(flat, declared, direction):
    data, kit, steps, reaches = _three_steps("c_stop", flat)
    w, gap = _boundary(reaches[-1], direction)
    steps[-1].update(working_length_mm=w, collar_height_mm=float(gap))
    kit["available_drill_lengths_mm"] = sorted({step["working_length_mm"] for step in steps})
    if direction:
        assert _only_combo(data).compatible
    del kit["drill_stop"]
    assert "INVALID_DRILL_STOP" in _codes(data)
    if not declared:
        del kit["guidance_type"]
    combo = _only_combo(data)
    assert ("MISSING_DRILL_STOP" if declared else "MISSING_GUIDANCE_TYPE") in combo.reason_codes
    assert combo.matched_drill_length_mm is combo.stop_collar_height_mm is None
    if not direction and declared:
        assert "DRILL_LENGTH_INSUFFICIENT" in combo.reason_codes


@pytest.mark.parametrize("declared", [True, False])
@pytest.mark.parametrize("complete", [True, False])
def test_r3_two_step_protocol_needs_authorization(declared, complete):
    data, kit, steps, reaches = _three_steps("c_stop", True)
    del steps[1]
    if not declared:
        del kit["guidance_type"]
    if not complete:  # the legacy geometry-only shape that used to skip this check
        if not declared:
            del kit["drill_tip_length_mm"]
        for step in steps:
            for field in ("working_length_mm", "tip_length_mm", "collar_height_mm"):
                del step[field]
    with pytest.raises(KitCompatibilityError, match="SHORT_DRILL_PROTOCOL"):
        build_kit_compatibility_matrix([data])


@pytest.mark.parametrize("flat", [True, False])
def test_missing_mode_blocks_complete_kit(tmp_path, monkeypatch, three_step_sequences, flat):
    original = three_step_sequences["c_stop", flat]
    data, kit, _, _ = _three_steps("c_stop", flat)
    del kit["guidance_type"]
    assert "MISSING_GUIDANCE_TYPE" in _codes(data)
    assert "MISSING_GUIDANCE_TYPE" in _only_combo(data).reason_codes
    _install(tmp_path, monkeypatch, data)
    session = _fake_session()
    assert real_plan.build_verified_drilling_sequence_for_session_impl(session) is None
    assert real_plan._verify_real_catalog_match(session.current_real_pose(), original) == "MISSING_GUIDANCE_TYPE"
    fields = vars(original.kit).copy()
    del fields["guidance_type"]
    missing = type(original.kit)(**fields)
    with pytest.raises(GuideError, match="MISSING_GUIDANCE_TYPE"):
        build_drilling_sequence(original.plan, original.sleeve, missing, original.catalog_review)
    _assert_detached_rejected(replace(original, kit=missing))


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("collar", [0.1000009, math.nextafter(0.1, 0), math.nextafter(0.1, 1)])
def test_exact_collar_required_even_within_one_micron(mode, collar):
    data, _, steps, _ = _three_steps(mode, False)
    steps[-1]["collar_height_mm"] = collar
    assert "DRILL_COLLAR_HEIGHT_MISMATCH" in _codes(data)
    assert "DRILL_PROTOCOL_INVALID" in _only_combo(data).reason_codes


def test_missing_key_never_displays_stop():
    data, kit, steps, _ = _three_steps("sleeve_in_sleeve", False)
    del kit["key_height_mm"]
    for step in steps:
        del step["collar_height_mm"]
    combo = _only_combo(data, stop_tolerance_mm=2)
    assert "INVALID_KEY_HEIGHT" in combo.reason_codes
    assert combo.matched_drill_length_mm is combo.stop_collar_height_mm is None
    assert combo.matched_drill_length_exact is combo.stop_collar_height_exact is None


@pytest.mark.parametrize("flat", [True, False])
def test_sleeve_key_depth_on_panel_card_and_report(monkeypatch, three_step_sequences, flat):
    from ImplantVNLib.ui import drill_protocol_panel as ui
    from ivn.surgical_card_export import _collect_drill_safety_warnings
    from tests.test_s3_wire_5_drill_kit_compat_card_ui import _install_panel_env, _make_pythonqt_fake

    _install_panel_env(monkeypatch, ui, _make_pythonqt_fake())
    panel = ui.DrillProtocolPanel()
    data, _, _, _ = _three_steps("sleeve_in_sleeve", flat)
    seq = three_step_sequences["sleeve_in_sleeve", flat]
    panel.vendor_sequence = seq
    combo = panel.check_kit_compatibility([data], require_verified_vendor=True).compatible_combos[0]
    card = panel.build_surgical_card_input(case_code="CASE-VER-036", site_fdi=36)
    row = card.implants[0]
    assert card.catalog_provenance_status == ui.CATALOG_PROVENANCE_VERIFIED
    assert row.key_height_mm == combo.key_height_mm == 1
    assert row.total_drilling_depth_mm == seq.steps[-1].drill_stop_depth_mm == combo.required_drill_length_mm == 20.8
    assert not _collect_drill_safety_warnings(card)
    section = report_data.build_drill_protocol_section(seq)
    assert any("key_height_mm" in item["label"] and item["value"] == "1 mm" for item in section["items"])
    panel.vendor_sequence = replace(seq, kit=replace(seq.kit, key_height_mm=math.nextafter(1.0, 2)))
    stale = panel.build_surgical_card_input(case_code="CASE-VER-036", site_fdi=36)
    assert stale.catalog_provenance_status == ui.CATALOG_PROVENANCE_SYNTHETIC
    for mode, reason in ((None, "MISSING_GUIDANCE_TYPE"), ("unknown", "INVALID_GUIDANCE_TYPE")):
        panel.vendor_sequence = replace(seq, kit=replace(seq.kit, guidance_type=mode))
        with pytest.raises(ui.SurgicalCardError, match=reason):
            panel.build_surgical_card_input(case_code="CASE-VER-036", site_fdi=36)
