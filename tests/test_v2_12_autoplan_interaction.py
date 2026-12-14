"""V2-12. Analytic comparisons only, never clinical parameter defaults."""
from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path
import sys
from unittest.mock import Mock, call

import numpy as np
import pytest

from ivn.fdi_assign import estimate_missing_teeth, FdiAssignError
from ivn.geom.dicom_io import Volume, density_window
from ivn.geom.grid import LabelMap, GeometryError
from ivn.guide_hug import preview_guide_brush, HuggingError
from ivn.mesh_ops import brush_region, local_brush_deform, mesh_topology_report, MeshOpsError
from ivn.pano import compare_arch_control, FdiToothDetection, scan_arch_median, PanoError, PanoConfig
from ivn.plan_default import plan_default
from ivn.planner import ProstheticTarget, suggest_ct_site, suggest_ridge_center
from ivn.vns_refine import inclination_profile, compare_inclinations
from tests.test_plan_refine import env  # noqa: F401

_EXT = Path(__file__).resolve().parents[1] / "slicer" / "ImplantVN"
if str(_EXT) not in sys.path:
    sys.path.insert(0, str(_EXT))
from ImplantVNLib.logic.layers import apply_density_window
from ImplantVNLib.logic.pano_step import PanoStepPresenter


def _ridge(lo=8, hi=17, angle=0):
    c, s = math.cos(angle), math.sin(angle)
    affine = np.array([[c, -s, 0, 3], [s, c, 0, 4], [0, 0, 0.5, 1], [0, 0, 0, 1]])
    data = np.zeros((32, 16, 25), np.int16)
    data[:, :, lo:hi] = 100
    vol = Volume(data, affine, (1, 1, 0.5), "test")
    target = ProstheticTarget(16, tuple(vol.index_to_lps([12, 8, 4])[0]), (0, 0, 1), (c, s, 0))
    return vol, LabelMap.from_volume(data > 0, vol), target


@pytest.mark.parametrize("angle", [0, 0.8, 2.2])
@pytest.mark.parametrize("lo,hi,answer", [(8, 17, 0), (10, 19, 2), (6, 15, -2), (8, 25, None)])
def test_ridge_signed_midpoint(angle, lo, hi, answer):
    result = suggest_ridge_center(*_ridge(lo, hi, angle))
    assert result["label"] == "ESTIMATED" and result["requires_doctor_confirmation"]
    if answer is None:
        assert result["center_lps"] is None and result["pair_count"] == 0
    else:
        assert result["offset_mm"] == pytest.approx(answer)
        assert result["pair_count"] == 11


def test_ridge_two_limits_and_affine():
    vol, bone, target = _ridge(12, 22)
    assert suggest_ridge_center(vol, bone, target)["offset_mm"] == 4.5
    # One exit exactly at 10 mm, then one below 0.5 mm.
    for lo, x in ((8, 11.5), (12, 11.75)):
        vol, bone, target = _ridge(lo, 22)
        shifted = replace(target, ideal_platform_lps=tuple(vol.index_to_lps([x, 8, 4])[0]))
        assert suggest_ridge_center(vol, bone, shifted)["center_lps"] is None
    vol, bone, target = _ridge(8, 22)
    shifted = replace(target, ideal_platform_lps=tuple(vol.index_to_lps([11.501, 8, 4])[0]))
    assert suggest_ridge_center(vol, bone, shifted)["offset_mm"] == pytest.approx(2.999)
    with pytest.raises(GeometryError):
        suggest_ridge_center(vol, LabelMap(bone.data, np.eye(4)), target)


@pytest.mark.parametrize("gain", [0.5, 1, 2.6])
@pytest.mark.parametrize("slope", [-5, 5])
def test_profile_window_gradient_and_gain(gain, slope):
    x = np.arange(10)
    signal = gain * (100 + slope*x)
    weights = np.exp(-np.abs(x[:, None] - x))
    smooth = (weights @ signal) / weights.sum(axis=1) / 100
    expected = np.polyfit(x, smooth, 1)[0]
    profile = inclination_profile([0, -1, *signal, 9999], 1)
    assert profile["first_depth_mm"] == 2 and profile["samples"] == 10
    assert profile["slope"] == pytest.approx(expected)
    assert profile["cost"] == pytest.approx(abs(expected) + 0.5 * max(0, smooth[0] - smooth[-1]))
    assert inclination_profile([0] * 10, 1) is None
    assert inclination_profile([0, *signal[:-1]], 1) is None
    assert inclination_profile([1] + [0]*9, 1)["first_depth_mm"] == 0


def test_inclination_grid_and_vns_isolation(env):
    pi = env["inp"]
    vol, _, target = _ridge()
    vol.data[:] = 100 + 10 * np.arange(25)
    grid = replace(pi.config.search_grid, tilt_angles_deg=(0, 35), tilt_azimuths_deg=(0, 180))
    tilt = compare_inclinations(vol, target, grid, target.ideal_platform_lps)
    assert len(tilt["profiles"]) == 3 and tilt["angle_deg"] == 0
    assert tilt["profiles"][1]["slope"] > 0 > tilt["profiles"][2]["slope"]
    vol.data[:] = 100
    assert compare_inclinations(vol, target, grid, target.ideal_platform_lps)["angle_deg"] is None
    a = plan_default(pi, planned_size=(3, 10))
    b = plan_default(replace(pi, volume=replace(pi.volume, data=pi.volume.data * 2)), planned_size=(3, 10))
    assert a.candidates == b.candidates == a.grid_candidates + a.refined
    assert a.provenance["refine"]["method"] == "bsr_vns"
    assert a.provenance["r11_comparison"]["applied"] is False


@pytest.mark.parametrize("fdi", [16, 26, 36, 46])
def test_count_boundary_and_unverified_source(fdi):
    kwargs = dict(width_mm=10, width_source="test")
    assert estimate_missing_teeth(fdi, 14, **kwargs)["count"] == 1
    assert estimate_missing_teeth(fdi, np.nextafter(14., 15.), **kwargs)["count"] == 2
    unresolved = estimate_missing_teeth(fdi, 14)
    assert unresolved["count"] is None and unresolved["warning"] == "unverified_table_jaw"
    assert estimate_missing_teeth(fdi, 9, width_mm=8)["count"] is None
    assert estimate_missing_teeth(fdi, 9, width_mm=8, width_source="unknown")["count"] is None
    with pytest.raises(FdiAssignError):
        estimate_missing_teeth(fdi, np.nan)


def _tooth(fdi, s):
    return FdiToothDetection(fdi, fdi // 10, (s, 1, 2), s, 1, mesiodistal_width_mm=8)


@pytest.mark.parametrize("fdi,labels", [(16, (17, 15)), (46, (47, 45)), (36, (35, 37))])
def test_ct_suggestion_only(fdi, labels):
    a, b = _tooth(labels[0], 0), _tooth(labels[1], 18)
    result = suggest_ct_site(fdi, (a, b))
    assert result["center_lps"] == (9, 1, 2) and result["review_status"] == "draft_ai"
    assert result["estimate"]["warning"] and result["requires_doctor_confirmation"]
    for invalid in ((), (a,), (a, a), (b, a), (a, replace(b, s_mm=-1)), (a, _tooth(31, 18)),
                    (a, replace(b, centroid_lps=None)), (a, replace(b, s_mm=32)), (a, _tooth(fdi, 10), b)):
        assert suggest_ct_site(fdi, invalid)["center_lps"] is None


def test_presenter_reversed_ct_does_not_preselect_even_if_pano_sorts():
    cfg = PanoConfig(5, 512, .4, .4, 16, .5, -24, 24, "mip", 25, .6, 1.55, 2, 8)
    order = (48, 47, 46, 45, 44, 43, 42, 41, 31, 32, 33, 34, 35, 36, 37, 38)
    teeth = [_tooth(fdi, 10 + 9*i + (4 if fdi < 40 else 0)) for i, fdi in enumerate(order) if fdi != 46]
    presenter = PanoStepPresenter()
    for values, expected in ((teeth, 46), (teeth[::-1], None)):
        state = presenter.run_from_detections(values, config=cfg, pano_source="cbct_reconstruction", arch_jaw="lower")
        assert state.suggested_target_fdi == state.selected_target_fdi == expected
        assert state.requires_manual_selection == (expected is None)
        assert state.confirmed_target_fdi is None and not state.can_proceed
        assert (state.pano_metadata["ct_site"]["center_lps"] is None) == (expected is None)


def _sheets():
    sheet = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]], float)
    faces = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1]])
    return np.vstack([sheet, sheet + [0, 0, 0.1]]), np.vstack([faces, faces[:, ::-1] + 5])


_PICK = dict(face_id=0, center_lps=(0, 0, 0), radius_mm=2, view_direction_lps=(0, 0, -1))


def test_front_connected_bfs_locks_and_squared_falloff():
    v, f = _sheets()
    assert mesh_topology_report(v, f).n_components == 2
    selection = brush_region(v, f, **_PICK)
    assert selection.vertex_ids.tolist() == list(range(5))
    assert selection.boundary_ids.tolist() == [1, 2, 3, 4]
    assert not brush_region(v, f, **dict(_PICK, face_id=4)).vertex_ids.size
    trial, _ = local_brush_deform(v, f, displacement_mm=-1, locked_ids=[1], **_PICK)
    assert trial[0, 2] == -1 and trial[2, 2] == pytest.approx(-math.cos(math.pi / 8)**2)
    assert np.array_equal(trial[[1, 5, 6, 7, 8, 9]], v[[1, 5, 6, 7, 8, 9]])
    only, _ = local_brush_deform(v, f, displacement_mm=-1, **dict(_PICK, radius_mm=1))
    assert np.array_equal(only[1:], v[1:])
    with pytest.raises(MeshOpsError, match="self-intersects"):
        local_brush_deform(v, f, displacement_mm=0.2, **dict(_PICK, radius_mm=1))
    for bad in (-1, len(f), True, 1.2):
        with pytest.raises(MeshOpsError):
            brush_region(v, f, **dict(_PICK, face_id=bad))
    for bad in (-1, len(v), True, 1.2):
        with pytest.raises(MeshOpsError):
            local_brush_deform(v, f, displacement_mm=1, locked_ids=[bad], **_PICK)


def test_folded_sheet_and_remote_nonmanifold_component():
    v = np.array([[0,0,0], [1,0,0], [0,1,0], [0,1,.01]], float)
    f = np.array([[0,1,2], [1,0,3]])
    assert mesh_topology_report(v, f).n_components == 1
    assert brush_region(v, f, **_PICK).vertex_ids.tolist() == [0,1,2]
    assert brush_region(v, f, **dict(_PICK, view_direction_lps=(1,0,0))).vertex_ids.tolist() == [0,1,2,3]
    invalid = np.vstack([f, f[:1]])
    with pytest.raises(MeshOpsError):
        brush_region(v, invalid, **_PICK)
    remote = brush_region(np.vstack([v, v + 20]), np.vstack([f, invalid + 4]), **_PICK)
    assert remote.vertex_ids.tolist() == [0,1,2]


def test_pinch_cannot_edit_another_sheet_and_mixed_bool_is_not_an_id():
    v, f = _sheets()
    f[f == 5] = 0
    with pytest.raises(MeshOpsError, match="non-manifold"):
        local_brush_deform(v, f, displacement_mm=1, **_PICK)
    with pytest.raises(MeshOpsError, match="vertex IDs"):
        local_brush_deform(*_sheets(), displacement_mm=1, locked_ids=[0, True], **_PICK)


@pytest.mark.parametrize("z1,z2,hits", [(1e-12, 1e-12, 0), (-1e-12, -1e-12, 0),
                                      (-1e-12, 1e-12, 1), (0., 0., 1)])
def test_brush_shared_vertex_separation_vs_crossing_and_overlap(z1, z2, hits):
    from ivn.mesh_ops import _brush_intersection_count

    # The projected smaller triangle lies inside the larger one in all cases.
    v = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [.25, .25, z1], [.5, .25, z2]])
    f = np.array([[0, 1, 2], [0, 3, 4]])
    for faces in (f, f[::-1, ::-1]):
        assert _brush_intersection_count(v, faces) == hits
        assert _brush_intersection_count(v, faces, query=np.array([0])) == hits


def test_guide_preview_remeasures_plate_without_mutation():
    v = np.array([(x,y,z) for z in (0,2) for y in (-4,4) for x in (-4,4)] + [(0,0,2)], float)
    sides = [(0,2,3,1), (0,1,5,4), (2,6,7,3), (0,4,6,2), (1,3,7,5)]
    f = np.array([(8,4,5), (8,5,7), (8,7,6), (8,6,4)] +
                 [face for a,b,c,d in sides for face in ((a,b,c), (a,c,d))])
    params = dict(_PICK, center_lps=v[8], min_wall_mm=1.5, spacing_mm=0.5)
    trial, info = preview_guide_brush(v, f, displacement_mm=-0.25, **params)
    assert trial[8, 2] == 1.75 and info["self_intersections"] == 0
    # W-1 projects the vertical ray onto the opposite sloping face.
    assert info["min_wall_mm"] == pytest.approx(1.75 / math.hypot(1, 0.25 / 4))
    with pytest.raises(HuggingError):
        preview_guide_brush(v, f, displacement_mm=-1, **params)
    assert v[8, 2] == 2


@pytest.mark.parametrize("values,direction,expected", [
    ([528,588], (2,0), (1,0)), ([528,588], (2,2), None),
    ([750,808], (0,2), None), ([750,810], (0,2), (0,1)),
    ([750,750,810,810], (0,4), (0,2.5)), ([], (0,0), None),
    ([527,588], (2,0), None), ([749,810], (0,2), None),
    ([528,588], (2,1), (1,0)), ([1056,1176], (2,2), (1,1)),
])
def test_direction_threshold_gain_sigma(values, direction, expected):
    plane = np.zeros((5, 5), np.int16)
    for i, val in enumerate(values):
        plane[i * direction[1] // len(values), i * direction[0] // len(values)] = val
    assert scan_arch_median(plane, (0, 0), direction) == expected


def test_reverse_half_open_scan_with_off_image_endpoints_and_secondary_truncation():
    plane = np.zeros((4, 8), dtype=np.int16)
    plane[0, 6], plane[0, 5], plane[1, 4], plane[1, 3] = 528, 528, 588, 588
    assert scan_arch_median(plane, (6, 0), (0, 3)) == (3.5, 1.0)
    assert scan_arch_median(plane, (-20, 0), (5, 0)) is None
    assert scan_arch_median(plane, (-20, 1), (20, 1)) is None


def test_median_includes_exact_mu_plus_tenth_sigma_and_excludes_last_pixel():
    # Mean 1000, variance 900. The retained indices are 0, 4, 6 and 8.
    values = 1000 + np.array([[3, -3, 1, -1, 8, -8, 45, -45, 49, -49, 500]], dtype=np.int16)
    assert scan_arch_median(values, (0, 0), (10, 0)) == (5, 0)
    # After flipping -1 to +1 the mean is 1000.2. Truncation keeps sigma
    # exactly 30, whereas centering on the real mean gives sqrt(899.96).
    values[0, 3] += 2
    assert scan_arch_median(values, (0, 0), (10, 0)) == (5, 0)


def test_manual_mip_and_median_are_separate():
    data = np.full((5, 11, 11), 500, np.int16)
    data[2, 2:6, 5] = [750,750,810,810]
    vol = Volume(data, np.eye(4), (1,1,1), "test")
    pts = [[1,8,2], [5,3,2], [9,8,2]]
    comparison = compare_arch_control(vol, pts)
    assert comparison["median_lps"] == [5,4.5,2] and comparison["median_to_manual_mm"] == 1.5
    assert comparison["mip_lps"] == [5,5,2] and comparison["manual_lps"] == pts[1]
    assert comparison["calibration_source"] == "native_int16"
    with pytest.raises(PanoError):
        scan_arch_median(data[2].astype(float), (0,0), (1,1))
    unknown = compare_arch_control(replace(vol, data=data + 0.25), pts)
    assert unknown["median_lps"] is None and unknown["reason"] == "not_exact_int16"


@pytest.mark.parametrize("c,w,expected", [(-2000,500,(-1500,0)), (-1499,100,(-1499,2)),
                                          (0,4096,(0,3000)), (0,0,(0,0)), (2,-1,(2,0)),
                                          (6999,100,(6999,2)), (7001,500,(7000,0)), (0,7,(0,7))])
def test_window_shrink_both_sides_display_only(c, w, expected):
    display = Mock()
    window = apply_density_window(display, center=c, width=w)
    assert (window.center, window.width) == expected
    assert window == density_window(c, w)
    if expected[1]:
        assert display.method_calls == [
            call.IsA("vtkMRMLScalarVolumeDisplayNode"), call.StartModify(), call.AutoWindowLevelOff(),
            call.SetWindowLevel(2*(expected[1] // 2), expected[0]), call.EndModify(display.StartModify.return_value),
        ]
    else:
        assert not display.method_calls
