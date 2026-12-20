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
from ivn.kit_compatibility_matrix import KitCompatibilityError, build_kit_compatibility_matrix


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
def test_implicit_c_stop_cannot_infer_flush_collar(flat):
    data, kit, steps, reaches = _three_steps("c_stop", flat)
    del kit["guidance_type"]
    kit["available_drill_lengths_mm"] = [float(reaches[-1])]
    for step in steps:
        del step["tip_length_mm"], step["working_length_mm"]
        step["collar_height_mm"] = 0
    combo = build_kit_compatibility_matrix([data]).blocked_combos[0]
    assert "DRILL_PROTOCOL_INVALID" in combo.reason_codes
    assert combo.stop_collar_height_mm is None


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
