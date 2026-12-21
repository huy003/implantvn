"""Unit probes for XF-11 curve edits and the labeled gingiva deformation."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ivn import frames
from ivn.gingiva_inflate import GingivaInflateError, _sphere_step, inflate_labeled_gingiva
from ivn.guide_window import (
    GuideWindowError,
    insert_point_on_subdivided_curve,
    pick_curve_point,
    pick_curve_segment,
    try_close_open_curve,
)
from ivn.mesh_selfint import self_intersections


@pytest.fixture
def guide_step(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "slicer" / "ImplantVN"))
    from ImplantVNLib.logic import guide_export_step

    return guide_export_step


@pytest.mark.parametrize("n,distance,closed", [(3, .999, False), (4, .999, True), (4, 1., True), (4, 1.001, False)])
@pytest.mark.parametrize("endpoint", [0, -1])
def test_close_endpoint_threshold(n, distance, closed, endpoint):
    points = np.array([(0, 0, 0), (4, 0, 0), (4, 4, 0), (0, 0, 0)], dtype=float)[:n].copy()
    points[-1] = (0, distance, 0)
    index = endpoint % n
    output, state = try_close_open_curve(points, index)
    assert state is closed
    np.testing.assert_array_equal(output, points[:-1] if closed else points)
    assert try_close_open_curve(points, 1)[1] is False


def test_segment_projection_and_subdivision_index():
    controls = np.array([(0, 0, 0), (6, 0, 0), (6, 6, 0)])
    assert pick_curve_segment([(0, 0, 0)] * 2, (0, 0, 0)) is None
    assert pick_curve_segment(controls[:2], (-.01, 0, 0)) is None
    assert pick_curve_segment(controls[:2], (6.01, 0, 0)) is None
    assert pick_curve_segment(controls[:2], (3, 1.001, 0)) is None
    assert pick_curve_point(controls, (0, 1, 0)) == 0
    assert insert_point_on_subdivided_curve(controls, (0, 1, 0)) is None
    index, projected = insert_point_on_subdivided_curve(controls, (6.5, 3, 0))
    assert index == 2
    np.testing.assert_allclose(projected, (6, 3, 0))
    index, projected = insert_point_on_subdivided_curve(controls, (3.1, 3, 0), closed=True)
    assert index == 3
    np.testing.assert_allclose(projected, (3.05, 3.05, 0))


def test_irregular_sample_starts_map_to_open_and_closing_spans():
    controls = [(0, 0, 0), (6, 0, 0), (6, 6, 0)]
    samples = [controls[0], (4, 0, 0), controls[1], (6, 2, 0), (6, 4, 0), controls[2], (2, 2, 0)]
    starts = [0, 2, 5]
    for position, closed, index, projected in (
        ((6.5, 3, 0), False, 2, (6, 3, 0)),
        ((3.1, 3, 0), True, 3, (3.05, 3.05, 0)),
    ):
        hit = insert_point_on_subdivided_curve(
            controls, position, closed=closed, sampled_points=samples if closed else samples[:-1],
            control_starts=starts,
        )
        assert hit[0] == index
        np.testing.assert_allclose(hit[1], projected)


def test_curve_edit_rejects_boolean_and_overflow_inputs():
    with pytest.raises(GuideWindowError):
        pick_curve_point([(False, 1, 2)], (0, 0, 0))
    with pytest.raises(GuideWindowError):
        pick_curve_segment([(0, 0, 0), (1e155, 0, 0)], (1e155, 0, 0))
    with pytest.raises(GuideWindowError):
        try_close_open_curve(np.zeros((4, 3)), np.bool_(False))


def test_sphere_projection_inside_and_outside():
    points = np.array([(0, 0, 0.03), (.21, 0, 0), (.2, 0, 0)])
    step = _sphere_step(points, np.zeros_like(points), np.tile((0, 0, 1), (3, 1)), .2)
    np.testing.assert_allclose(step, [(0, 0, .17), (-.01, 0, 0), (0, 0, 0)], atol=1e-15)
    np.testing.assert_allclose(np.linalg.norm(points + step, axis=1), .2)


def _hemisphere():
    # Analytic sphere cap radius 2 mm. A sector at the rim is labeled as tooth.
    steps, rings, radius = 32, 16, 2
    phi = np.arange(steps) * 2 * np.pi / steps
    vertices = [(0., 0., radius)]
    faces, labels = [], []
    for ring in range(rings):
        theta = (ring + 1) * (np.pi / 2) / rings
        vertices.extend(zip(radius * np.sin(theta) * np.cos(phi), radius * np.sin(theta) * np.sin(phi),
                            np.full(steps, radius * np.cos(theta))))
        for i in range(steps):
            j = (i + 1) % steps
            a, b = 1 + ring * steps + i, 1 + ring * steps + j
            if ring == 0:
                faces.append((0, a, b))
                labels.append(-1)
            else:
                faces.extend(((a - steps, a, b), (a - steps, b, b - steps)))
                labels.extend([1 if ring >= rings - 2 and i < steps // 3 else -1] * 2)
    return np.array(vertices), np.array(faces), np.array(labels)


def test_hemisphere_keeps_seam_and_open_boundary_and_has_no_crossings():
    vertices, faces, labels = _hemisphere()
    output = inflate_labeled_gingiva(vertices, faces, labels, amount_mm=.2, jaw="lower")
    np.testing.assert_array_equal(output[faces[labels == 1]], vertices[faces[labels == 1]])
    np.testing.assert_array_equal(output[-32:], vertices[-32:])
    np.testing.assert_allclose(output[0] - vertices[0], [0, 0, .2], atol=.018)
    assert self_intersections(output, faces, check_patch=True) == (0, 0)
    pose = np.diag([-1., 1., -1., 1.])
    pose[:3, 3] = [2, -4, 7]
    frames.assert_rigid(pose)
    turned = frames.apply(pose, vertices)
    upper = inflate_labeled_gingiva(turned, faces, labels, amount_mm=.2, jaw="upper")
    np.testing.assert_allclose(upper, frames.apply(pose, output), atol=1e-12)


def test_coplanar_fan_and_jaw_clamp_zero_the_entire_step():
    vertices = np.array([(0., 0., 0.), (-1., -1., 0.), (2., -1., 0.), (2., 1., 0.), (-1., 1., 0.)])
    faces = np.array([(0, 1, 2), (0, 2, 3), (0, 3, 4), (0, 4, 1)])
    labels = np.full(len(faces), -1)
    hits, coplanar = self_intersections(vertices, faces, check_patch=True)
    assert hits == 0 and coplanar > 0
    upper = inflate_labeled_gingiva(vertices, faces, labels, amount_mm=.2, jaw="upper", n_iters=1)
    np.testing.assert_array_equal(upper, vertices)
    lower = inflate_labeled_gingiva(vertices, faces, labels, amount_mm=.2, jaw="lower", n_iters=1)
    np.testing.assert_allclose(lower[0], [2 / 5 * np.exp(-(1 / 1.25)**2), 0, .2 * np.exp(-.25)])
    np.testing.assert_array_equal(lower[1:], vertices[1:])


def test_inflation_rejects_same_direction_edge_and_pinched_vertex():
    vertices = np.array([(0., 0., 0.), (1., 0., 0.), (0., 1., 0.), (1., 1., 0.), (-1., 0., 0.)])
    for faces, match in (([(0, 1, 2), (0, 1, 3)], "chiều"),
                         ([(0, 1, 2), (0, 3, 4)], "đỉnh phi đa tạp")):
        with pytest.raises(GingivaInflateError, match=match):
            inflate_labeled_gingiva(vertices, np.array(faces), np.full(2, -1), amount_mm=.2, jaw="lower")


def test_rim_reader_and_drag_require_placed_closed_geometry(guide_step):
    vertices = np.array([(0., 0., 0.), (3., 0., 0.), (3., 3., 0.), (0., 0.5, 0.)])
    world = frames.lps_to_ras_points(vertices).tolist()

    def get_world(index, result):
        result[:] = world[index]
        return True

    node = SimpleNamespace(
        GetParentTransformNode=lambda: None, GetCurveClosed=lambda: False, PositionDefined=1,
        GetNumberOfControlPoints=lambda: len(world), GetNthControlPointPositionStatus=lambda _: 1,
        GetNthControlPointPositionWorld=get_world,
    )
    with pytest.raises(guide_step.GuidePipelineError, match="Khép"):
        guide_step.GuideExportStep().export(None, None, footprint_node=node)
    before = vertices.copy()
    before[-1] = (0, 2, 0)
    np.testing.assert_array_equal(guide_step.closed_rim_after_drag(node, before), vertices[:3])
    before[1] = (4, 0, 0)
    assert guide_step.closed_rim_after_drag(node, before) is None
    node.GetCurveClosed = lambda: True
    np.testing.assert_array_equal(guide_step.guide_rim_from_markups_node(node), vertices)
    node.GetNthControlPointPositionStatus = lambda i: int(i < 3)
    with pytest.raises(guide_step.GuidePipelineError, match="chưa đặt"):
        guide_step.GuideExportStep().export(None, None, footprint_node=node)


def test_ios_face_labels_are_an_independent_signed_snapshot(guide_step, monkeypatch):
    monkeypatch.setitem(sys.modules, "vtkmodules.util.numpy_support", SimpleNamespace(vtk_to_numpy=lambda a: a.values))
    labels = SimpleNamespace(GetNumberOfComponents=lambda: 1, values=np.array([-1, 2], dtype=np.int32))
    poly = SimpleNamespace(
        GetCellData=lambda: SimpleNamespace(GetArray=lambda key: labels if key == "teethRegionsProp" else None),
        GetNumberOfPolys=lambda: 2, GetNumberOfCells=lambda: 2,
        GetPolys=lambda: SimpleNamespace(IsHomogeneous=lambda: 3),
    )
    node = SimpleNamespace(GetPolyData=lambda: poly)
    read = guide_step.ios_gingiva_face_labels(node)
    labels.values[0] = 0
    np.testing.assert_array_equal(read, [-1, 2])
    assert guide_step.ios_gingiva_face_labels(node) is None
    labels.values = np.array([255, 2], dtype=np.uint8)
    assert guide_step.ios_gingiva_face_labels(node) is None


@pytest.mark.parametrize("publish", [False, True])
@pytest.mark.parametrize("labels, message", [(None, "Thiếu nhãn"), (np.array([-1, 2]), "chưa được tích hợp")])
def test_nonzero_gingiva_never_builds_zero_offset_guide(guide_step, tmp_path, publish, labels, message):
    from ImplantVNLib.logic.chairside_export import validate_package
    from ImplantVNLib.ui.guide_export_panel import GuideExportPanel

    options = guide_step.GuideOptions(gingiva_amount_mm=.2, gingiva_labels=labels)
    assert options.active
    out = tmp_path / "build"
    bundle = SimpleNamespace(guide_options=options)
    with pytest.raises(guide_step.GuidePipelineError, match=message):
        GuideExportPanel._run_from_pose(bundle, None, (), out, .5, .05, .23, publish=publish)
    assert not out.exists()
    with pytest.raises(guide_step.GuidePipelineError, match=message):
        options.postprocess(.23, None)
    with pytest.raises(guide_step.GuidePipelineError, match=message):
        validate_package(out, out / "probe.pdf", .23, options=options)


def test_package_verifies_the_selected_rim_on_the_roi_midplane(guide_step, tmp_path):
    from ImplantVNLib.logic.chairside_export import validate_package
    from ivn.mesh_io import STL_RESEARCH_LABEL, write_stl_binary

    rim = np.array([(0., 0., 0.), (3., 0., 1.), (3., 3., 2.), (0., 3., 1.)])
    projected = [(x, y, -1.) for x, y, _ in rim]
    metadata = {
        "label": STL_RESEARCH_LABEL, "status": "ESTIMATED", "review_status": "draft",
        "approval_implied": False, "requires_doctor_confirmation": True,
        "insertion": {"passed": True}, "frame": "CBCT_LPS", "units": "mm",
        "guide_parameters": {"spacing_mm": .23}, "triangles_written": 1,
        "guide_curve": {"source": "explicit"}, "footprint_points_lps": projected,
        "ios_close": {"crop": {"trigger": "custom_edited_rim"}},
        "arch_site": {"up_lps": [0., 0., 1.], "levels": {"mid_w_mm": 2.}},
    }
    write_stl_binary(tmp_path / "guide.stl", rim[:3], np.array([[0, 1, 2]]), note="ESTIMATED")
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    pdf = tmp_path / "probe.pdf"
    pdf.write_bytes(b"%PDF-1.4\n%%EOF\n")
    options = guide_step.GuideOptions(edited_rim=rim)
    validate_package(tmp_path, pdf, .23, options=options)
    metadata["footprint_points_lps"] = [[x + .2, y, z] for x, y, z in projected]
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="không khớp"):
        validate_package(tmp_path, pdf, .23, options=options)


@pytest.mark.parametrize("amount", [0., .2])
def test_missing_labels_fail_closed(amount):
    vertices, faces, _ = _hemisphere()
    with pytest.raises(GingivaInflateError, match="UNKNOWN"):
        inflate_labeled_gingiva(vertices, faces, None, amount_mm=amount, jaw="lower")
