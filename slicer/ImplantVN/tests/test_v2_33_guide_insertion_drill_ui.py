"""V2-33 unit probes. The companion script drives the actual Qt/MRML workflow."""
from __future__ import annotations

from concurrent.futures import Future
from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ImplantVNLib.logic import guide_export_step as step
from ImplantVNLib.ui.guide_export_panel import GuideExportPanel
from ivn import frames
from ivn.decision.model import ImplantPlan
from ivn.drill_protocol import build_drilling_sequence, build_drill_stop_mesh
from ivn.guide import GuideError
from tests.test_mesh_offset import box


def _plan(z=1):
    return ImplantPlan("standard", 4, 10, (5., 2., 0.), (0., 0., z), "none")


@pytest.mark.parametrize("z,jaw", [(1, "upper"), (-1, "lower")])
def test_footprint_area_threshold_and_direction(monkeypatch, z, jaw):
    # box((3,3,1)) has half-extents 3 mm, so each end face is 6x6 = 36 mm^2. Since V2-122 R2
    # (c74c3929, exact FootprintSpec clip) triangles are clipped exactly to the 4x4 rim, so each
    # end face contributes 4x4 = 16 mm^2: region = top + bottom = 32, undercut = occluded far end
    # = 16, fraction = 0.5. Side faces (|x| or |y| = 3) lie outside the rim and contribute 0.
    v, f = box((3., 3., 1.))
    rim = np.array([[-2., -2., 0.], [2., -2., 0.], [2., 2., 0.], [-2., 2., 0.]])
    def close(_factory, up, *_args):
        return NS(vertices=v, faces=f, site=NS(up_lps=np.asarray(up)), footprint_points_lps=rim,
                  extension_mm=2., report={"crop": {"plane_normal_source": "occlusal"}})

    monkeypatch.setattr(step.gp, "close_research_scan", close)
    monkeypatch.setattr(step.gp, "axis_point_at_surface", lambda *a: np.array([10., 2., 0.]))
    monkeypatch.setattr(step, "_close_fixed_direction", lambda v, f, site, *a: close(None, site.up_lps))
    x, y = np.meshgrid(np.arange(-20, 21), np.arange(-15, 16))
    teeth = np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])
    for limit, expected in ((.5, "ESTIMATED"), (np.nextafter(.5, 0.), "BLOCKED")):
        result = step.measure_pose_insertion((v, f), _plan(z), teeth, jaw, step.GuideOptions(), limit, .001)
        assert result.status == expected and result.requires_doctor_confirmation
        assert result.check.region_area_mm2 == 32 and result.check.undercut_area_mm2 == 16
        assert result.check.fraction == .5 and result.check.direction == (0., 0., z)
    options = step.GuideOptions(insertion_direction=(.1, 0., z))
    assert options.active and not step.GuideOptions().active
    with pytest.raises(GuideError, match="cửa sổ"):
        options.postprocess(.38, step.load_guide_preset())
    tilted = step.measure_pose_insertion((v, f), _plan(z), teeth, jaw, options, .5, .001)
    np.testing.assert_allclose(tilted.check.direction, np.array([.1, 0., z]) / np.sqrt(1.01))


def test_depth_search_keeps_the_selected_normal_and_strict_cut(monkeypatch):
    v, f = box((3., 3., 1.))
    up = np.array([.6, 0., .8])
    site = NS(up_lps=up, footprint_points_lps=v, center_lps=np.zeros(3),
              radial_of=lambda points: np.zeros(len(points)))
    attempts = []

    def fail(_v, _f, _params, roi, *, strict_cut):
        assert strict_cut
        np.testing.assert_array_equal(roi.up_lps, up)
        attempts.append(roi.depth_mm)
        raise step.ios_close.IOSCloseError("open boundary")

    monkeypatch.setattr(step.gp, "_close_scan", fail)
    with pytest.raises(GuideError, match="IOS"):
        step._close_fixed_direction(v, f, site, 2., step.gp.default_arch_site_params())
    assert attempts == step.ios_crop.depth_sweep(step.ios_crop.load_crop_preset())


@pytest.mark.parametrize("vector,jaw", [
    ((0, 0, 0), "upper"), ((np.nan, 0, 1), "upper"), ((0, np.inf, 1), "upper"),
    ((1, 0, 0), "upper"), ((0, 0, -1), "maxilla"), ((0, 0, 1), "mandible"),
    ((0, 0, 1), None), ((-1, 0, 1), "upper"), ((-2, 0, 1), "upper"),
])
def test_invalid_direction_never_falls_back_to_auto(vector, jaw):
    with pytest.raises((GuideError, ValueError)):
        step.checked_direction(vector, jaw, (1., 0., 1.))


def test_reference_world_points_lps_and_incomplete_line():
    panel = object.__new__(GuideExportPanel)
    panel.session = NS(demo_bundle=NS(pathway="maxilla"))
    panel._implant_plan = _plan
    panel.insertion_mode = NS(currentIndex=1)
    ras = frames.lps_to_ras_points([[7., 2., 1.], [10., 2., 5.]])

    def world(index, target):
        target[:] = ras[index]
        return True

    line = NS(PositionDefined=2, GetParentTransformNode=lambda: None, GetNumberOfControlPoints=lambda: 2,
              GetNthControlPointPositionWorld=world, GetNthControlPointPositionStatus=lambda i: 2)
    panel.direction = NS(currentNode=lambda: line)
    np.testing.assert_allclose(panel._direction_override(), [.6, 0., .8])
    line.GetNthControlPointPositionStatus = lambda i: 2 if i == 0 else 0
    with pytest.raises(GuideError):
        panel._direction_override()


def test_vector_edit_cancels_worker_preview_and_package_even_if_undone():
    panel = object.__new__(GuideExportPanel)
    panel.session = NS(demo_bundle=NS(pathway="maxilla"), demo_mode=True, is_real_case=lambda: True,
                       current_real_pose=_plan, layers=NS(mode="clinician"), gate=NS(is_intake_blocked=False),
                       current_step=7)
    panel.step = step.GuideExportStep()
    panel.ios_provider = None
    panel.ios = NS(currentNode=lambda: None)
    panel.implant_axis = NS(currentNode=lambda: None)
    panel._implant_plan = _plan
    panel.direction = panel.insertion_box = panel.drill_box = Mock()
    panel.insertion_mode = NS(currentIndex=2)
    panel.direction_spins = [Mock(value=value) for value in (0., 0., 1.)]
    panel.preview_button, panel.export_button, panel.insertion_button = Mock(), Mock(), Mock()
    panel._preview_timer, panel._package_timer, panel._insertion_timer = Mock(), Mock(), Mock()
    panel.insertion_status, panel.status = Mock(), Mock()
    panel._preview_inputs = panel._preview_future = None
    panel.refresh()
    key, revision = panel._context, panel._revision
    node = panel.preview_node = Mock()
    scene = node.GetScene()
    panel.last_result = panel.last_preview = panel.last_insertion = object()
    panel._preview_inputs = key
    job, export = Future(), Future()
    panel._insertion_job = job, revision, key
    panel._package_job = export, Mock(), key, "tester"
    panel.direction_spins[2].value = 0.
    panel._input_changed()
    scene.RemoveNode.assert_called_once_with(node)
    assert job.cancelled() and export.cancelled() and panel._insertion_error
    assert panel.last_insertion is panel.last_result is panel.preview_node is panel.last_preview is None
    panel.preview_button.setEnabled.assert_called_with(False)
    panel.export_button.setEnabled.assert_called_with(False)
    panel.direction_spins[2].value = 1.
    panel._input_changed()
    assert panel._context == key and panel._revision == revision + 2 and not panel._insertion_error
    assert panel.last_insertion is None
    for value in (float("nan"), -1000., 1000.):
        panel.direction_spins[0].value = value
        panel._input_changed()
        assert panel._insertion_error
        panel.preview_button.setEnabled.assert_called_with(False)


def test_no_simulated_kit_in_clinic_or_without_demo():
    from ImplantVNLib.logic.real_sample import CLINIC_DATA_KIND, REAL_DATA_KIND

    panel = object.__new__(GuideExportPanel)
    bundle = NS(case_key="real_lower", data_kind=REAL_DATA_KIND)
    panel.session = NS(demo_mode=True, demo_bundle=bundle, is_real_case=lambda: True,
                       layers=NS(mode="clinician"), gate=NS(is_intake_blocked=False))
    assert panel._drill_available()
    bundle.data_kind = CLINIC_DATA_KIND
    assert not panel._drill_available()
    bundle.data_kind = REAL_DATA_KIND
    panel.session.demo_mode = False
    assert not panel._drill_available()


@pytest.mark.parametrize("z,jaw", [(1, "upper"), (-1, "lower")])
def test_simulation_preserves_pose_and_refuses_catalog_substitution(z, jaw):
    x, y = np.meshgrid(np.arange(-20, 21), np.arange(-15, 16))
    teeth = np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])
    plan = _plan(z)
    demo, sleeve, kit, review, opening = step.simulated_drill_inputs(plan, teeth, jaw)
    seq = build_drilling_sequence(demo, sleeve, kit, review)
    assert demo == replace(plan, catalog_ref="sim-I") and plan.catalog_ref is None
    assert seq.requires_doctor_confirmation and len(seq.steps) == 3
    assert [s.tip_depth_mm for s in seq.steps] == [17.5] * 3
    mesh = build_drill_stop_mesh(seq, step_index=1, opening_direction_lps=opening)
    assert mesh.euler_characteristic == 2 and mesh.self_intersections == 0
    for bad in (replace(plan, catalog_ref="saved"), replace(plan, length_mm=11), replace(plan, diameter_mm=3)):
        with pytest.raises(GuideError):
            step.simulated_drill_inputs(bad, teeth, jaw)
    with pytest.raises(GuideError):
        step.simulated_drill_inputs(plan, None, jaw)
