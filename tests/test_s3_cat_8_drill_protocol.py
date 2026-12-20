"""Exact stop boundaries through catalog, runtime, QC, reporting and compatibility."""
from dataclasses import replace
from fractions import Fraction
import json
import math

import pytest

from tests.test_s3_cat_5_vendor_mechanics_and_vision_ocr import _bundle, _codes, _fake_session, _install
from ImplantVNLib.logic import real_plan
from ImplantVNLib.logic.drill_sequence_qc_step import (
    DrillSequenceQCStepError, evaluate_drilling_sequence_with_preset,
)
from ivn import catalog, report_data
from ivn.drill_protocol import build_drilling_sequence
from ivn.guide import GuideError
from ivn.kit_compatibility_matrix import KitCompatibilityError, build_kit_compatibility_matrix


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
        detached = replace(original, kit=runtime)
        with pytest.raises(GuideError):
            detached.validate()
        with pytest.raises(DrillSequenceQCStepError):
            evaluate_drilling_sequence_with_preset(detached)
        with pytest.raises(GuideError):
            report_data.build_drill_protocol_section(detached)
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

    for value in (False, 0.1 if gap == 0 else 0):
        forged = replace(seq.steps[-1], collar_height_mm=value)
        with pytest.raises(GuideError):
            replace(seq, steps=(seq.steps[0], forged)).validate()
    if gap == 0:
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
