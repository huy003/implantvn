"""Technical phantoms for the V2-42 window branch (CBCT_LPS, mm)."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ivn import frames
from ivn.decision.model import ImplantPlan
from ivn.guide import place_sleeve
from ivn.guide_body import WindowSpec, write_guide_body_stl
from ivn.guide_pipeline import GuidePipelineSettings
from ivn.guide_window import (GuideWindowError, _opening_profile, build_guide_with_windows, check_drill_stop,
                              check_window_clearance, drill_stop_pocket, measure_window_stl)
from ivn.mesh_io import load_mesh
from ivn.mesh_ops import mesh_topology_report
from tests.test_guide_body import _fp, _tooth

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "slicer" / "ImplantVN"))
from ImplantVNLib.logic.guide_window_step import (GuideWindowStep, GuideWindowStepError, simulated_window_stop,
                                                 synthetic_demo_context)
from ImplantVNLib.ui.guide_window_panel import GuideWindowPanel


def _stop():
    # Flat surface z=0, bottom of sleeve 0.5 above tissue.
    plan = ImplantPlan("standard", 4., 10., (4., 0., 10.), (0., 0., 1.), "none")
    return simulated_window_stop(plan, np.array([[4., 0., 0.]]), np.array([[0., 0., 0.]]), .3)


def test_stepped_housing_on_stl_and_rejection_of_thin_unreinforced_wall(tmp_path):
    request = _stop()
    tube, seat, info = drill_stop_pocket(request, .2, .3)
    assert seat.seat_diameter_mm == pytest.approx(7.7 + 2 * np.sqrt(6.) * .3)
    assert seat.channel_diameter_mm == pytest.approx(3.2)
    assert seat.shoulder_from_bottom_mm + info["axial_relief_mm"] == pytest.approx(3.)
    assert info["step"]["collar_height_mm"] == pytest.approx(30 - (10 + 10.5 + 3 + .7))
    assert tube.reference_point_lps[2] == pytest.approx(10 - (30 - 10 - .7))
    assert info["nominal_wall_mm"] == pytest.approx(2.7)
    matrix = np.eye(4)
    matrix[:3, 3] = (-7., 0., -1.9)
    window = WindowSpec(matrix, (4., 3., 10.))
    vertices, faces = _tooth()
    vertices[:, :2] *= 4
    result = build_guide_with_windows(
        vertices, faces, footprint=_fp(half=12.5), windows=(window,), seats=None, drill_stop=request,
        sleeves=(place_sleeve(request.sequence.plan, request.sequence.sleeve),), thickness_mm=3.,
        spacing_mm=.3, offset_mm=.4, bore_gap_mm=.2, undercut="none", axis_unit_tol=1e-6,
        max_grid_bound_fraction=1., iso_method="marching_tets")
    assert result.review_status == "draft"
    path = tmp_path / "guide.stl"
    write_guide_body_stl(path, result.body)
    v, f = load_mesh(path, strict=True)
    topo = mesh_topology_report(v, f)
    assert topo.is_closed_manifold and topo.euler_characteristic == -2 and topo.n_boundary_edges == 0
    measured = check_drill_stop(request, result.body, (tube,), v, f)
    assert 0 < measured["radial_clearance_mm"] <= .11 + np.sqrt(6.) * .3
    assert measured["collar_euler"] == 2 and measured["collar_self_intersections"] == 0
    assert measured["shoulder_measured_mm"] == pytest.approx(3., abs=.01)
    # This plate has no 1.1-cell housing reinforcement. Its 2.599 mm
    # measured wall must block publication even though the pocket fits.
    with pytest.raises(GuideWindowError, match="Thành STL mỏng"):
        measure_window_stl(path, result.body, result.windows, (tube,), minimum_clearance_mm=1.,
                           minimum_wall_mm=2.60, drill_stop=request)


@pytest.mark.parametrize("field,value", [
    ("outer_diameter_mm", np.nan), ("min_wall_mm", -1.), ("opening_angle_deg", 360.),
    ("inner_diameter_mm", 2.), ("outer_diameter_mm", 10.), ("min_wall_mm", 2.251),
])
def test_kit_and_pocket_rejected(field, value):
    request = _stop()
    seq = request.sequence
    kit = replace(seq.kit, drill_stop=replace(seq.kit.drill_stop, **{field: value}))
    with pytest.raises(GuideWindowError, match="drill-stop"):
        drill_stop_pocket(replace(request, sequence=replace(seq, kit=kit)), .2, .23)


def test_missing_or_changed_kit_and_window_in_housing():
    request = _stop()
    seq = request.sequence
    for invalid in (True, {}, replace(request, step_index=0), replace(request, opening_direction_lps=(0, 0, 1)),
                    replace(request, sequence=replace(seq, kit=replace(seq.kit, sleeve_ref="wrong")))):
        with pytest.raises(GuideWindowError, match="drill-stop"):
            drill_stop_pocket(invalid, .2, .23)
    tube, _, _ = drill_stop_pocket(request, .2, .3)
    matrix = np.eye(4)
    matrix[:3, 3] = tube.reference_point_lps
    with pytest.raises(GuideWindowError, match="sleeve"):
        check_window_clearance(WindowSpec(matrix, (18., 18., 2.)), (tube,), 0.)


@pytest.mark.parametrize("angle", [0, 38, -75])
@pytest.mark.parametrize("sign", [1, -1])
def test_full_arch_opposing_wall_and_oblique_bridges(angle, sign):
    frame = np.eye(4)
    frame[:3, :3] = Rotation.from_euler("xy", [angle, angle / 2], degrees=True).as_matrix()
    frame[:3, 3] = [18., -23., 6.]
    window = WindowSpec(frame, (4., 3., 4.))
    # Rectangular aperture in the outer wall. The opposite side of the
    # arch spans its entire XY projection 40 mm away. A long oblique face
    # crosses the Z slab, but enters the opening only beyond the slab.
    corners = np.array([[-2., -1.5], [2., -1.5], [2., 1.5], [-2., 1.5]])
    rim = np.vstack([np.column_stack((corners, np.full(4, z))) for z in (-1., 1.)])
    faces = []
    for i in range(4):
        j = (i + 1) % 4
        faces.extend(((i, j, i+4), (i+4, j, j+4)))
    opposite = np.column_stack((corners * 4, np.full(4, 40 * sign)))
    oblique = [[3, -1, 0], [3, 1, 0], [0, 0, 25 * sign]]
    points = np.vstack((rim, opposite, oblique))
    faces.extend(((8, 9, 10), (8, 10, 11), (12, 13, 14)))
    profile = _opening_profile(frames.apply(frame, points), np.asarray(faces), window, .1)
    assert (profile["width_mm"], profile["height_mm"]) == pytest.approx((4., 3.))
    for z in (0., 1.999, 3.):
        points[-1, 2] = z * sign
        with pytest.raises(GuideWindowError, match="bít"):
            _opening_profile(frames.apply(frame, points), np.asarray(faces), window, .1)


@pytest.mark.parametrize("direction", [(0., 0., 0.), (0., np.nan, 1.), (0., 0., -1.), (1., 0., 0.)])
def test_manual_direction_is_checked_before_cad(direction):
    settings = GuidePipelineSettings("upper", .5, .001, .23, 1e-6, 1.)
    ctx = replace(synthetic_demo_context(), insertion_axis_lps=direction, insertion_settings=settings)
    with pytest.raises(GuideWindowStepError):
        GuideWindowStep().build(ctx)


def test_manual_insertion_reaches_the_footprint_and_rechecks_undercut(monkeypatch):
    from ImplantVNLib.logic import guide_window_step as module

    direction = (np.sin(np.deg2rad(5)), 0., np.cos(np.deg2rad(5)))
    settings = GuidePipelineSettings("upper", 1., .001, .23, 1e-6, 1.)
    ctx = replace(synthetic_demo_context(), insertion_axis_lps=direction, insertion_settings=settings)
    cad = Mock()
    monkeypatch.setattr(module, "build_guide_with_windows", cad)
    GuideWindowStep().build(ctx)
    np.testing.assert_allclose(cad.call_args.kwargs["footprint"].insertion_axis_lps, direction)
    with pytest.raises(GuideWindowStepError, match="Undercut"):
        GuideWindowStep().build(replace(ctx, insertion_settings=replace(settings, max_undercut_fraction=0.)))
    assert cad.call_count == 1


def test_refresh_invalidates_pose_without_poll_or_export():
    guide = SimpleNamespace(_export_key=lambda: ("pose2",))
    panel = GuideWindowPanel(step=GuideWindowStep(), guide_provider=lambda: guide)
    panel._live = lambda: guide
    panel._implant = lambda _guide: 46
    panel.clearance_spin = panel.wall_spin = panel.arch_margin_spin = SimpleNamespace(value=1.)
    panel._preview_key = (("pose1",),) + panel._key(guide)[1:]
    panel._draft = object()
    node = panel.step.preview_node = Mock()
    panel.refresh()
    assert panel._draft is panel._preview_key is panel.step.preview_node is None
    node.GetScene().RemoveNode.assert_called_once_with(node)


@pytest.mark.parametrize("relief", [np.nan, -1., True, 10.])
def test_no_relief_override_can_remove_the_wall(relief):
    with pytest.raises(GuideWindowError, match="drill-stop"):
        drill_stop_pocket(replace(_stop(), radial_relief_mm=relief), .2, .3)


@pytest.mark.parametrize("change", ["transform", "vector", "line", "spacing"])
def test_live_edit_disconnects_observers_before_worker_returns(change):
    guide = Mock()
    guide.fields = {"spacing": (Mock(), "step")}
    guide.direction_spins, guide.margins = [Mock()], []
    guide.ios_provider = None
    transform = Mock()
    editor = SimpleNamespace(scene=SimpleNamespace(transform_node=transform))
    panel = GuideWindowPanel(step=GuideWindowStep())
    panel._host = SimpleNamespace(implant_edit_panel=SimpleNamespace(editor=editor))
    panel.reference_line = Mock()
    panel.widget, panel.export_btn, panel._timer = Mock(), Mock(), Mock()
    panel._preview_key = panel._draft = panel._job = object()
    node = panel.step.preview_node = Mock()
    panel._watch_inputs(guide)
    callbacks = dict(transform=transform.AddObserver.call_args.args[1],
                     vector=guide.direction_spins[0].connect.call_args.args[1],
                     line=guide.direction.currentNode().AddObserver.call_args.args[1],
                     spacing=guide.fields["spacing"][0].connect.call_args.args[1])
    callbacks[change](None)
    assert panel._draft is panel._preview_key is panel.step.preview_node is None
    panel.export_btn.setEnabled.assert_called_once_with(False)
    node.GetScene().RemoveNode.assert_called_once_with(node)
    transform.RemoveObserver.assert_called_once()
    guide.direction_spins[0].disconnect.assert_called_once()
    panel._timer.stop.assert_not_called()
    assert not panel._signals and not panel._observers


def test_drill_stop_lip_coarse_grid_and_window_collision_blocked():
    from ivn.guide import LipSpec

    request = _stop()
    seq = request.sequence
    with pytest.raises(GuideWindowError, match="drill-stop"):
        drill_stop_pocket(request, .2, 3.5)
    lipped = replace(seq.sleeve, lip=LipSpec(diameter_mm=16., height_mm=1.))
    with pytest.raises(GuideWindowError, match="drill-stop"):
        drill_stop_pocket(replace(request, sequence=replace(seq, sleeve=lipped)), .2, .23)
    v, f = _tooth()
    # Window intersecting the drill-stop housing must fail closed before CAD build.
    tube, _, _ = drill_stop_pocket(request, .2, .3)
    hit = WindowSpec(np.block([[np.eye(3), np.asarray(tube.bottom_center_lps).reshape(3, 1)],
                               [np.zeros((1, 3)), np.ones((1, 1))]]), (4., 4., 10.))
    with pytest.raises(GuideWindowError, match="sleeve"):
        build_guide_with_windows(
            v, f, footprint=_fp(half=12.5), sleeves=(place_sleeve(seq.plan, seq.sleeve),), seats=None,
            windows=(hit,), thickness_mm=3., offset_mm=.4, spacing_mm=.3, bore_gap_mm=.2,
            undercut="none", axis_unit_tol=1e-6, max_grid_bound_fraction=1., drill_stop=request)


def test_prepare_inspection_rejects_bad_manual_direction():
    from ImplantVNLib.logic.guide_window_step import WindowDraft
    from ivn.guide import GuideError

    v, f = _tooth()
    plan = ImplantPlan("standard", 4., 10., (4., 0., 10.), (0., 0., 1.), "none")
    settings = GuidePipelineSettings("upper", .5, .001, .23, 1e-6, 1.)
    win = WindowDraft(1, (0., 0., -1.4), (1., 0., 0.), (0., 1., 0.), (2., 2., 6.), "manual", "user", fdi=15)
    for bad in ((0., 0., 0.), (np.nan, 0., 1.), (0., 0., -1.), (1., 0., 0.)):
        opts = SimpleNamespace(insertion_direction=bad, postprocess=lambda _s, _p, direction_applied=False: {})
        with pytest.raises((GuideWindowStepError, GuideError)):
            GuideWindowStep.prepare_inspection((v, f), plan, v, settings, opts, [win], 16, 1., 2.6)


def test_panel_missing_kit_and_mode_switch_clear_synchronously():
    panel = GuideWindowPanel(step=GuideWindowStep())
    panel.drill_stop_check = SimpleNamespace(checked=True)
    msg = panel.on_build()
    assert "Thiếu kit cữ" in msg and panel.step.last_error
    guide = Mock()
    guide.fields = {"spacing": (Mock(), "step")}
    guide.direction_spins, guide.margins = [Mock()], []
    guide.ios_provider = None
    mode_combo, workflow_combo = Mock(), Mock()
    panel._host = SimpleNamespace(implant_edit_panel=None, _mode_combo=mode_combo, _workflow_combo=workflow_combo)
    panel.reference_line = Mock()
    panel.widget, panel.export_btn, panel._timer = Mock(), Mock(), Mock()
    panel._preview_key = panel._draft = object()
    node = panel.step.preview_node = Mock()
    panel._watch_inputs(guide)
    cb = mode_combo.connect.call_args.args[1]
    cb(1)
    assert panel._draft is panel._preview_key is panel.step.preview_node is None
    panel.export_btn.setEnabled.assert_called_once_with(False)
    node.GetScene().RemoveNode.assert_called_once_with(node)
    mode_combo.disconnect.assert_called_once()
    workflow_combo.disconnect.assert_called_once()
    assert not panel._signals and not panel._observers
