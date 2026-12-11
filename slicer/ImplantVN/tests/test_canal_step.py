"""Analytic synthetic tests for the canal draft, VTK tube and native MRML edits."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

_EXT = Path(__file__).resolve().parents[1]
_REPO = Path(__file__).resolve().parents[3]
for _path in (_EXT, _REPO):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from ImplantVNLib.logic.canal_step import (
    CanalStepError,
    SlicerCanalScene,
    build_canal_draft,
    load_canal_radius_mm,
    tube_polydata_ras,
)
from ImplantVNLib.logic.mrml_bridge import ijk_lps_to_ijk_ras
from ImplantVNLib.ui.canal_panel import attach_canal_panel, register_canal_step
from ivn.geom.grid import GeometryError


def test_canal_spline_matches_equal_chord_catmull_rom():
    points = [[0, 0, 3], [2, 0, 3], [2, 2, 3], [4, 2, 3]]
    draft = build_canal_draft(points, load_canal_radius_mm(), input_frame="CBCT_LPS")
    # Equal chords give uniform basis weights. On segment 1, x = 2+u−3u²+2u³, y = u+3u²−2u³.
    np.testing.assert_allclose(draft.path.evaluate(1, 0.25), [2.09375, 0.40625, 3.0])
    assert all(np.any(np.all(draft.centerline_lps == point, axis=1)) for point in points)
    assert draft.user_edited and draft.requires_doctor_confirmation
    assert draft.path.provenance["requires_doctor_confirmation"]


def test_canal_drag_and_radius_update_analytic_clearance():
    points_ras = [[-3.0, -7.0, 4.0], [-13.0, -7.0, 4.0]]
    implant = SimpleNamespace(platform_lps=(5.0, 13.0, 4.0), axis_lps=(1, 0, 0), length_mm=6.0, diameter_mm=4.0)
    first = build_canal_draft(points_ras, 1.25, input_frame="SLICER_RAS")
    # Parallel overlapping axes, separated by 6 mm. Surface gap = 6 − 2 − 1.25 mm.
    assert first.clearance_for_implant(implant).clearance_mm == pytest.approx(2.75, abs=1e-8)
    assert first.clearance_for_implant(None) is None
    points_ras[1][1] = -13.0
    dragged = build_canal_draft(points_ras, 1.25, input_frame="SLICER_RAS")
    np.testing.assert_array_equal(dragged.path.points[1], (13.0, 13.0, 4.0))
    # The nearest implant-axis endpoint is (11, 13, 4); distance to the tilted axis is 12/sqrt(136).
    assert dragged.clearance_for_implant(implant).clearance_mm == pytest.approx(12 / np.sqrt(136) - 3.25, abs=1e-8)
    wider = build_canal_draft(points_ras, 2.25, input_frame="SLICER_RAS")
    assert wider.clearance_for_implant(implant).clearance_mm == pytest.approx(
        dragged.clearance_for_implant(implant).clearance_mm - 1.0, abs=1e-8
    )
    np.testing.assert_array_equal(first.path.points[1], (13.0, 7.0, 4.0))


@pytest.mark.parametrize("points,radius,frame", [
    ([], 1.0, "CBCT_LPS"),
    ([[3, 7, 4]], 1.0, "CBCT_LPS"),
    ([[3, 7, 4], [3, 7, 4]], 1.0, "CBCT_LPS"),
    ([[3, 7, 4], [6, 7, 4], [3, 7, 4]], 1.0, "CBCT_LPS"),
    ([[3, 7, 4], [6, 7, 4]], 0.0, "CBCT_LPS"),
    ([[3, 7, 4], [6, 7, 4]], -0.5, "CBCT_LPS"),
    ([[3, 7, 4], [6, 7, 4]], np.nan, "CBCT_LPS"),
    ([[3, np.inf, 4], [6, 7, 4]], 1.0, "CBCT_LPS"),
    ([[3, 7, 4], [6, 7, 4]], 1.0, None),
    ([[3, 7, 4], [6, 7, 4]], 1.0, "IJK"),
])
def test_invalid_draft_raises(points, radius, frame):
    with pytest.raises((CanalStepError, GeometryError)):
        build_canal_draft(points, radius, input_frame=frame)


def test_tube_closed_cylinder_matches_analytic_radius_and_ras_bounds():
    vtk = pytest.importorskip("vtk")
    draft = build_canal_draft([[3, 7, 4], [13, 7, 4]], 1.25, input_frame="CBCT_LPS")
    tube = tube_polydata_ras(draft)
    assert tube.GetBounds() == pytest.approx((-13, -3, -8.25, -5.75, 2.75, 5.25))
    vertices = np.array([tube.GetPoint(i) for i in range(tube.GetNumberOfPoints())])
    np.testing.assert_allclose(np.hypot(vertices[:, 1] + 7, vertices[:, 2] - 4), 1.25)
    edges = vtk.vtkFeatureEdges()
    edges.SetInputData(tube)
    edges.FeatureEdgesOff()
    edges.ManifoldEdgesOff()
    edges.Update()
    assert edges.GetOutput().GetNumberOfCells() == 0


def test_mrml_add_drag_delete_and_clear_invalid_tube():
    vtk = pytest.importorskip("vtk")
    mrml = pytest.importorskip("MRMLCorePython")
    markups = pytest.importorskip("vtkSlicerMarkupsModuleMRMLPython")
    scene = mrml.vtkMRMLScene()
    scene.RegisterNodeClass(markups.vtkMRMLMarkupsFiducialNode())
    scene.RegisterNodeClass(markups.vtkMRMLMarkupsFiducialDisplayNode())
    volume = scene.AddNewNodeByClass("vtkMRMLScalarVolumeNode")
    affine = np.diag([0.4, 0.4, 0.6, 1.0])
    matrix = vtk.vtkMatrix4x4()
    matrix.DeepCopy(ijk_lps_to_ijk_ras(affine).ravel())
    volume.SetIJKToRASMatrix(matrix)
    volume.SetAndObserveImageData(vtk.vtkImageData())

    events = []
    adapter = SlicerCanalScene(volume, affine, 1.25, lambda _node, event: events.append(event))
    node = adapter.markups
    try:
        assert adapter.read_points_ras().shape == (0, 3)
        assert not adapter.update(1.25)
        node.AddControlPoint(vtk.vtkVector3d(-3, -7, 4))
        assert adapter.update(1.25)
        assert adapter.draft is None and adapter.error
        node.AddControlPoint(vtk.vtkVector3d(-13, -7, 4))
        assert adapter.update(1.25)
        assert adapter.draft is not None and adapter.error is None
        assert adapter.model.GetPolyData().GetBounds() == pytest.approx((-13, -3, -8.25, -5.75, 2.75, 5.25))
        assert node.GetAttribute("ImplantVN.user_edited") == "true"
        assert adapter.model.GetAttribute("ImplantVN.requires_doctor_confirmation") == "true"

        events.clear()
        node.SetNthControlPointPositionWorld(1, -15, -7, 4)
        assert events
        assert adapter.update(1.75)
        assert adapter.model.GetPolyData().GetBounds() == pytest.approx((-15, -3, -8.75, -5.25, 2.25, 5.75))
        assert adapter.update(0.0)
        assert adapter.draft is None and adapter.model.GetPolyData() is None
        assert adapter.update(1.75) and adapter.draft is not None

        transform = scene.AddNewNodeByClass("vtkMRMLLinearTransformNode")
        matrix.Identity()
        matrix.SetElement(0, 3, 2)
        transform.SetMatrixTransformToParent(matrix)
        node.SetAndObserveTransformNodeID(transform.GetID())
        assert adapter.update(1.75)
        np.testing.assert_allclose(adapter.draft.path.points, [[1, 7, 4], [13, 7, 4]])
        matrix.SetElement(0, 0, 2)
        transform.SetMatrixTransformToParent(matrix)
        assert adapter.update(1.75)
        assert adapter.draft is None and "scale" in adapter.error
        assert adapter.model.GetPolyData() is None
        node.SetAndObserveTransformNodeID(None)
        assert adapter.update(1.75) and adapter.draft is not None

        node.RemoveNthControlPoint(0)
        np.testing.assert_array_equal(adapter.read_points_ras(), [[-15, -7, 4]])
        assert adapter.update(1.75)
        assert adapter.draft is None and adapter.error
        assert adapter.model.GetPolyData() is None
        assert not adapter.model.GetDisplayNode().GetVisibility()

        volume.SetOrigin(10, 20, 30)
        with pytest.raises(GeometryError, match="affine"):
            adapter.read_points_ras()
    finally:
        adapter.dispose()
    assert node.GetScene() is None and adapter.model.GetScene() is None


def test_offline_panel_and_step_hooks():
    registry = {}
    register_canal_step(registry)
    assert registry[3]["artifact_id"] == "anatomy_canal"
    if "qt" in sys.modules:
        return
    panel = attach_canal_panel(None, SimpleNamespace(), lambda: "")
    assert panel.widget is None
    assert panel.approval_blocker() is None
