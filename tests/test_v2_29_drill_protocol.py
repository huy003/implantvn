"""Analytic synthetic probes for the research-only drill protocol."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, replace
import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ivn import frames
from ivn.catalog import HandpiecePreset, review_catalog
from ivn.decision.model import ImplantPlan
from ivn.drill_protocol import (
    DrillSpec, DrillStopSpec, ProtocolKitSpec, build_drill_stop_mesh, build_drilling_sequence,
)
from ivn.guide import DrillKitSpec, GuideError, LipSpec, SleeveSpec, drill_depth_mm, place_sleeve
from ivn.mesh_ops import mesh_topology_report
from ivn.mesh_selfint import self_intersections
from ivn.report_data import build_drill_protocol_table, build_k14_sections


PLAN = ImplantPlan("standard", 4, 10, (10., 20., 30.), (0., 0., 1.), "none", catalog_ref="I")
SLEEVE = SleeveSpec(5, 7, 4, 3, LipSpec(9, 1.5))
HANDPIECE = HandpiecePreset("H", "K", 19, 31, "synthetic")
PILOT = DrillSpec("P", "pilot", 2., 20.)
TWIST = DrillSpec("T", "twist", 2.5, 22.)
FINAL = DrillSpec("F", "final", 3., 22.)
STOP = DrillStopSpec(5., 9., 2., 90.)
KIT = ProtocolKitSpec(.5, (18., 20., 22.), "K", ("I",), HANDPIECE, implant_ref="I",
                      sleeve_ref="S", source="analytic fixture", catalog_version="synthetic",
                      drills=(FINAL, PILOT, TWIST), guidance_type="c_stop", drill_stop=STOP)


def _review(sleeve=SLEEVE):
    saved = dict(schema_version=11, catalog_version="synthetic", units="mm", kit_ref="K",
                 handpiece=asdict(HANDPIECE), components=[
                     dict(catalog_ref="I", component="implant", diameter_mm=4., length_mm=10., apex_diameter_mm=3.),
                     dict(catalog_ref="S", component="sleeve", **asdict(sleeve)),
                 ])
    current = dict(units="mm", catalog_version="synthetic",
                   items=[dict(saved["components"][0], ref="I")],
                   components=[dict(saved["components"][1], ref="S")])
    return review_catalog(saved, current)


def _sequence(plan=PLAN, sleeve=SLEEVE, kit=KIT):
    return build_drilling_sequence(plan, sleeve, kit, _review(sleeve))


def test_nominal_depth_tip_reach_and_explicit_roles():
    seq = _sequence()
    assert seq.requires_doctor_confirmation is True and seq.status == "ESTIMATED"
    assert [s.step_index for s in seq.steps] == [1, 2, 3]
    assert [s.role for s in seq.steps] == ["pilot", "twist", "final"]
    assert [s.drill_diameter_mm for s in seq.steps] == [2, 2.5, 3]
    assert [s.working_length_mm for s in seq.steps] == [20, 22, 22]
    assert [s.collar_height_mm for s in seq.steps] == [1, 3, 3]
    depth = drill_depth_mm(PLAN, SLEEVE, KIT)
    assert depth.selected_drill_length_mm == 20
    for row in seq.steps:
        assert row.status == "ESTIMATED" and row.requires_doctor_confirmation is True
        assert row.drill_stop_depth_mm == 18.5
        assert row.tip_depth_mm == depth.total_mm == 19
    plain = replace(SLEEVE, lip=None)
    assert _sequence(sleeve=plain).steps[0].drill_stop_depth_mm == 17
    kit = replace(KIT, drills=(PILOT, TWIST, DrillSpec("T2", "twist", 3, 20),
                               replace(FINAL, diameter_mm=4, role="shaping")))
    assert [s.drill_ref for s in _sequence(kit=kit).steps] == ["P", "T", "T2", "F"]


def test_both_shaping_and_final_if_sourced_and_ordered():
    drills = [PILOT, TWIST, DrillSpec("S", "shaping", 3., 20.), replace(FINAL, diameter_mm=4.)]
    kit = replace(KIT, drills=drills)
    drills.clear()
    assert [s.role for s in _sequence(kit=kit).steps] == ["pilot", "twist", "shaping", "final"]
    with pytest.raises(GuideError):
        _sequence(kit=replace(KIT, drills=(PILOT, TWIST, FINAL, DrillSpec("S", "shaping", 4., 20.))))


@pytest.mark.parametrize("kit", [
    None, DrillKitSpec(.5, (20,)), replace(KIT, source=None), replace(KIT, implant_ref="other"),
    replace(KIT, sleeve_ref="other"), replace(KIT, catalog_version="other"),
    replace(KIT, compatible_implant_refs=("J",)), replace(KIT, handpiece=replace(HANDPIECE, short_mm=18)),
    replace(KIT, available_drill_lengths_mm=None), replace(KIT, available_drill_lengths_mm=(18,)),
    replace(KIT, available_drill_lengths_mm=(20,)), replace(KIT, drill_stop=None),
    replace(KIT, drills=()), replace(KIT, drills=(PILOT, FINAL)),
])
def test_missing_and_mismatched_kit(kit):
    with pytest.raises(GuideError):
        _sequence(kit=kit)


@pytest.mark.parametrize("change", [
    dict(working_length_mm=18), dict(working_length_mm=21), dict(working_length_mm=math.inf),
    dict(diameter_mm=math.nan), dict(diameter_mm=True), dict(diameter_mm=0),
    dict(diameter_mm=3), dict(diameter_mm=1.9), dict(ref="P"), dict(role="pilot"), dict(ref=""),
])
def test_bad_intermediate_drill_never_skipped(change):
    with pytest.raises(GuideError):
        _sequence(kit=replace(KIT, drills=(PILOT, replace(TWIST, **change), FINAL)))


@pytest.mark.parametrize("length", [19., np.nextafter(19., 0.)])
def test_flush_or_short_shoulder_has_no_space_for_stop(length):
    kit = replace(KIT, available_drill_lengths_mm=(length, 22.),
                  drills=(replace(PILOT, working_length_mm=length), TWIST, FINAL))
    assert drill_depth_mm(PLAN, SLEEVE, kit).status == "selected"
    with pytest.raises(GuideError):
        _sequence(kit=kit)


def test_strict_wall_and_implant_boundaries():
    for bore in (3., np.nextafter(3., 0.)):
        with pytest.raises(GuideError):
            _sequence(sleeve=replace(SLEEVE, inner_diameter_mm=bore))
    _sequence(sleeve=replace(SLEEVE, inner_diameter_mm=np.nextafter(3., 4.)))
    with pytest.raises(GuideError):
        _sequence(kit=replace(KIT, drills=(PILOT, TWIST, replace(FINAL, diameter_mm=np.nextafter(4., 5.)))))
    with pytest.raises(GuideError):
        _sequence(kit=replace(KIT, drill_stop=replace(STOP, inner_diameter_mm=3.)))
    close = _sequence(kit=replace(KIT, drill_stop=replace(STOP, inner_diameter_mm=3.01)))
    with pytest.raises(GuideError, match="segments"):
        build_drill_stop_mesh(close, step_index=3, opening_direction_lps=(1, 0, 0), segments=4)


@pytest.mark.parametrize("change", [
    dict(inner_diameter_mm=0), dict(inner_diameter_mm=9, outer_diameter_mm=14),
    dict(outer_diameter_mm=np.nextafter(9., 0.)), dict(min_wall_mm=None),
    dict(opening_angle_deg=0), dict(opening_angle_deg=360), dict(opening_angle_deg=math.nan),
])
def test_invalid_stop(change):
    with pytest.raises(GuideError):
        _sequence(kit=replace(KIT, drill_stop=replace(STOP, **change)))


def test_catalog_pose_and_dimensions_required():
    for plan, sleeve, review in [
        (None, SLEEVE, _review()), (PLAN, None, _review()), (PLAN, SLEEVE, None),
        (replace(PLAN, diameter_mm=4.1), SLEEVE, _review()),
        (replace(PLAN, length_mm=9.9), SLEEVE, _review()),
        (PLAN, replace(SLEEVE, lip=None), _review()), (PLAN, replace(SLEEVE, offset_mm=0), _review()),
    ]:
        with pytest.raises(GuideError):
            build_drilling_sequence(plan, sleeve, KIT, review)


def test_sector_volume_axis_and_so3_equivariance():
    n = 32
    opening = np.array([1., 0., 0.])
    base = build_drill_stop_mesh(_sequence(), step_index=2, opening_direction_lps=opening, segments=n)
    assert base.status == "ESTIMATED" and base.requires_doctor_confirmation is True
    assert (base.n_components, base.euler_characteristic, base.self_intersections) == (1, 2, 0)
    assert not base.faces.flags.writeable and not base.vertices_lps.flags.writeable
    angle = math.radians(270) / n
    expected_volume = n * math.sin(angle) * (4.5**2 - 2.5**2) * 3 / 2
    for rotation in Rotation.random(5, random_state=29).as_matrix():
        transform = np.eye(4)
        transform[:3, :3] = rotation
        transform[:3, 3] = (47, -17, 5)
        frames.assert_rigid(transform)
        plan = replace(PLAN, platform_lps=frames.apply(transform, PLAN.platform_lps)[0],
                       axis_lps=rotation @ PLAN.axis_lps)
        mesh = build_drill_stop_mesh(_sequence(plan), step_index=2,
                                     opening_direction_lps=rotation @ opening, segments=n)
        v, f = mesh.vertices_lps, mesh.faces
        np.testing.assert_allclose(v, frames.apply(transform, base.vertices_lps), atol=1e-12, rtol=0)
        np.testing.assert_array_equal(f, base.faces)
        report = mesh_topology_report(v, f)
        assert report.is_closed_manifold and report.n_components == 1 and report.euler_characteristic == 2
        assert report.signed_volume == pytest.approx(expected_volume, abs=1e-10)
        assert self_intersections(v, f, check_patch=True)[0] == 0
        delta = v - place_sleeve(plan, SLEEVE).reference_point_lps
        z = delta @ -np.asarray(plan.axis_lps)
        radii = np.linalg.norm(delta + z[:, None]*plan.axis_lps, axis=1)
        np.testing.assert_allclose(z, np.tile([0, 0, 3, 3], n + 1), atol=1e-12)
        np.testing.assert_allclose(radii, np.tile([2.5, 4.5, 4.5, 2.5], n + 1), atol=1e-12)


@pytest.mark.parametrize("step,direction,n", [
    (0, (1, 0, 0), 32), (4, (1, 0, 0), 32), (True, (1, 0, 0), 32),
    (1, None, 32), (1, (0, 0, 1), 32), (1, (0, math.nan, 1), 32), (1, (1, 0, 0), 2),
])
def test_invalid_mesh_request(step, direction, n):
    with pytest.raises(GuideError):
        build_drill_stop_mesh(_sequence(), step_index=step, opening_direction_lps=direction, segments=n)


def test_optional_report_detached_and_bound_to_saved_pose():
    seq = _sequence()
    case = {"coordinate_frame": "CBCT_LPS", "implant": dict(PLAN.to_dict(), review_status="draft_ai",
            sleeve_ref="S", drill_depth_mm=19., longest_drill_length_mm=22.)}
    original = deepcopy(case)
    old = build_k14_sections(case)
    enriched = build_k14_sections(case, drilling_sequence=seq)
    table = enriched[0]["tables"].pop()
    assert case == original and enriched == old
    assert table["status"] == "ESTIMATED" and table["requires_doctor_confirmation"] is True
    assert table["drilling_sequence"] == [asdict(s) for s in seq.steps]
    table["drilling_sequence"][0]["tip_depth_mm"] = 0
    assert seq.steps[0].tip_depth_mm == 19
    for key, value in (("platform_lps", [0, 0, 0]), ("axis_lps", [1, 0, 0]), ("length_mm", 9),
                       ("catalog_ref", "J"), ("sleeve_ref", "X"), ("drill_depth_mm", 18.5)):
        stale = dict(case, implant=dict(case["implant"], **{key: value}))
        with pytest.raises(GuideError):
            build_k14_sections(stale, drilling_sequence=seq)
    with pytest.raises(GuideError):
        build_k14_sections(dict(case, coordinate_frame="RAS"), drilling_sequence=seq)


def test_report_and_mesh_reject_changed_or_unlabelled_rows():
    seq = _sequence()
    for bad in (replace(seq, status="approved"), replace(seq, requires_doctor_confirmation=False),
                replace(seq, steps=seq.steps[::-1]),
                replace(seq, steps=(replace(seq.steps[0], collar_height_mm=True), *seq.steps[1:])),
                replace(seq, steps=(replace(seq.steps[0], step_index=True), *seq.steps[1:])),
                replace(seq, steps=(replace(seq.steps[0], requires_doctor_confirmation=1), *seq.steps[1:])),
                replace(seq, steps=(replace(seq.steps[0], drill_stop_depth_mm=0), *seq.steps[1:]))):
        with pytest.raises(GuideError):
            build_drill_protocol_table(bad)
        with pytest.raises(GuideError):
            build_drill_stop_mesh(bad, step_index=1, opening_direction_lps=(1, 0, 0))
