import numpy as np
import pytest

from ivn.crown_eval import (
    CrownEvalConfig,
    CrownEvalError,
    _cluster,
    audit_wall_thickness,
    evaluate_crown_contacts,
    margin_seal_gap_mm,
    occlusal_contact_ratio,
)
from scripts.bench_a11_06_tibase import uv_sphere


def config(**changes):
    settings = dict(
        occlusal_band_mm=(-0.10, 0.25), proximal_band_mm=(-0.10, 0.25),
        occlusal_region_max_gap_mm=0.6, cluster_radius_mm=0.25, cluster_min_samples=3,
        max_penetration_mm=0.4, max_margin_gap_mm=0.35, min_wall_mm=0.7,
        surface_sample_count=512,
    )
    return CrownEvalConfig(**(settings | changes))


def box(low, high):
    x, y, z = low
    a, b, c = high
    vertices = np.array([[x, y, z], [a, y, z], [a, b, z], [x, b, z],
                         [x, y, c], [a, y, c], [a, b, c], [x, b, c]], dtype=float)
    faces = np.array([[0, 2, 1], [0, 3, 2], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
                      [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7], [4, 5, 6], [4, 6, 7]])
    return vertices, faces


def test_occlusal_band_includes_endpoints_and_excludes_deep_overlap():
    distances = [-0.4, -0.1, 0.0, 0.25, 0.6, 0.7]
    assert occlusal_contact_ratio(distances, config()) == 3 / 5
    assert occlusal_contact_ratio([0.5], config()) == 0


@pytest.mark.parametrize("distances", [[], [np.nan], [np.inf], [0.7], [True], [1j]])
def test_invalid_or_unobserved_ratio_refused(distances):
    with pytest.raises(CrownEvalError):
        occlusal_contact_ratio(distances, config())


def test_density_clusters_and_isolated_noise():
    points = np.array([[0, 0, 0], [0.1, 0, 0], [0.15, 0, 0], [0.35, 0, 0],
                       [3, 0, 0], [3.1, 0, 0], [3.2, 0, 0], [7, 0, 0]])
    clusters, noise = _cluster(points, config())
    assert [c.sample_count for c in clusters] == [4, 3]
    assert clusters[0].center_lps == pytest.approx((0.15, 0, 0))
    assert noise == 1


def test_box_occlusal_contact_and_proximal_deep_penetration():
    crown = box((0, 0, 0), (2, 2, 2))
    opposing = box((0, 0, 2.2), (2, 2, 3.2))
    # Contained in crown: no crown sample can be inside the neighbour. The reverse
    # surface query finds the far x face 0.5 mm inside the crown.
    inner = box((0.3, 0.6, 0.6), (0.5, 1.4, 1.4))
    adjacent = box((2.15, 0, 0), (3, 2, 2))
    result = evaluate_crown_contacts(crown, opposing, {"mesial": inner, "distal": adjacent},
                                     config=config(), seed=22)
    # The top is 4 mm². The four side strips add 0.4 mm² in contact and 3.2 mm² nearby.
    assert result.occlusal_contact_ratio == pytest.approx(4.4 / 7.2, abs=0.08)
    assert result.opposing.max_penetration_mm == 0
    assert result.adjacent["mesial"].max_penetration_mm == pytest.approx(0.5)
    assert result.adjacent["mesial"].deep_penetration
    assert result.adjacent["distal"].contact_samples > 0
    assert result.adjacent["distal"].clusters


def test_finish_line_gap_to_box_face_interiors():
    vertices, faces = box((0, 0, 0), (2, 2, 2))
    # Only the cervical plane at z=0. The closest locations are inside triangles.
    points = [[0.25, 1, -0.2], [1.5, 0.5, -0.4]]
    result = margin_seal_gap_mm(points, (vertices, faces[:2]), config=config())
    assert result.margin_seal_gap_mm == pytest.approx(0.3)
    assert result.max_gap_mm == pytest.approx(0.4)
    assert result.exceeds_max_gap


def test_wall_thickness_of_concentric_spheres():
    envelope = uv_sphere(3.0, [0, 0, 0], 24, 48)
    points = np.array([[2.4, 0, 0], [0, 2.4, 0], [0, 0, 2.4]])
    result = audit_wall_thickness(points, envelope, config=config())
    assert result.min_sampled_wall_mm == pytest.approx(0.6, abs=0.006)
    assert result.below_minimum
    with pytest.raises(CrownEvalError, match="leave"):
        audit_wall_thickness([[3.1, 0, 0]], envelope, config=config())


def test_signed_contact_refuses_open_mesh_and_invalid_config():
    v, f = box((0, 0, 0), (2, 2, 2))
    with pytest.raises(CrownEvalError, match="closed"):
        evaluate_crown_contacts((v, f), (v, f[:2]), {"neighbor": (v, f)}, config=config(), seed=22)
    with pytest.raises(CrownEvalError):
        config(max_penetration_mm=True)
    with pytest.raises(CrownEvalError):
        config(occlusal_band_mm=(0.1, -0.1))
