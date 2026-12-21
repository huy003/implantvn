"""Unit probes for XF-11 curve edits and the labeled gingiva deformation."""

import numpy as np
import pytest

from ivn.gingiva_inflate import GingivaInflateError, _sphere_step, inflate_labeled_gingiva
from ivn.guide_window import (
    insert_point_on_subdivided_curve,
    pick_curve_point,
    pick_curve_segment,
    try_close_open_curve,
)
from ivn.mesh_selfint import self_intersections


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
    turned = vertices * [-1, 1, -1] + [2, -4, 7]
    upper = inflate_labeled_gingiva(turned, faces, labels, amount_mm=.2, jaw="upper")
    np.testing.assert_allclose(upper, output * [-1, 1, -1] + [2, -4, 7], atol=1e-12)


@pytest.mark.parametrize("amount", [0., .2])
def test_missing_labels_fail_closed(amount):
    vertices, faces, _ = _hemisphere()
    with pytest.raises(GingivaInflateError, match="UNKNOWN"):
        inflate_labeled_gingiva(vertices, faces, None, amount_mm=amount, jaw="lower")
