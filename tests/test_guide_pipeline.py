"""Synthetic guide pipeline probes with an analytic box and stepped sleeve."""
from __future__ import annotations

import json

import numpy as np
import pytest

from ivn.decision.model import ImplantPlan
from ivn.guide import SleeveSpec
from ivn.guide_body import SleeveSeatSpec, WindowSpec
from ivn.guide_pipeline import GuidePipelineError, GuidePipelineSettings, SleeveInput, run_guide_pipeline
from ivn.guide_window import PRESET_PATH
from ivn.ios_close import default_preset_path
from ivn.mesh_io import STL_RESEARCH_LABEL, load_mesh
from tests.test_guide_body import winding
from tests.test_mesh_offset import box


@pytest.fixture
def guide_inputs(tmp_path):
    vertices, faces = box((3.0, 3.0, 4.0))
    vertices[:, 2] += 4.0
    cap = np.all(vertices[faces, 2] == 8.0, axis=1)
    close_preset = tmp_path / "synthetic_ios_close.json"
    source = json.loads(default_preset_path().read_text(encoding="utf-8"))
    # The analytic box is deliberately smaller than the scan fragment filter.
    source["min_component_faces"] = 0
    close_preset.write_text(json.dumps(source), encoding="utf-8")
    guide_preset = tmp_path / "synthetic_guide.json"
    geometry = json.loads(PRESET_PATH.read_text(encoding="utf-8"))
    for key, value in (("guide.thickness_mm", 1.5), ("guide.offset_mm", 0.4)):
        geometry["values"][key].update(value=value, source="synthetic box test override")
    guide_preset.write_text(json.dumps(geometry), encoding="utf-8")

    rim = np.array([[-6.5, -6.5, 0.0], [6.5, -6.5, 0.0], [6.5, 6.5, 0.0], [-6.5, 6.5, 0.0]])
    implant = ImplantPlan("standard", 4.0, 10.0, (7.0, 0.0, 2.0), (0.0, 0.0, 1.0), "none")
    sleeve = SleeveInput(implant, SleeveSpec(2.0, 6.6, 4.0, 1.0), SleeveSeatSpec(3.6, 2.0, "coronal", 2.0))
    window_matrix = np.eye(4)
    window_matrix[:3, 3] = (0.0, 0.0, -1.5)
    params = dict(
        footprint_points_lps=rim, sleeves=(sleeve,), windows=(WindowSpec(window_matrix, (2.0, 2.0, 8.0)),),
        settings=GuidePipelineSettings("upper", 0.0, 0.001, 0.35, 1e-6, 1.0),
        insertion_direction=(0.0, 0.0, 1.0), guide_preset_path=guide_preset,
        ios_close_preset_path=close_preset, output_dir=tmp_path / "guide",
    )
    return vertices, faces, cap, params


def test_open_ios_undercut_window_seat_and_stl_round_trip(guide_inputs):
    vertices, faces, cap, params = guide_inputs
    result = run_guide_pipeline(vertices, faces[~cap], **params)
    metadata = json.loads(result.metadata_path.read_text(encoding="utf-8"))
    assert metadata["label"] == STL_RESEARCH_LABEL
    assert metadata["status"] == "ESTIMATED" and metadata["review_status"] == "draft"
    assert metadata["preset_source"] == "bsr_observed" and metadata["requires_doctor_confirmation"] is True
    assert metadata["frame"] == "CBCT_LPS" and metadata["units"] == "mm"
    closure = metadata["ios_close"]
    assert closure["preset_source"] == "ivn_estimated_no_bsr_formula"
    assert closure["requires_doctor_confirmation"] is True and closure["is_closed"] is True
    assert closure["n_boundary_loops"] == 1
    assert closure["filled_area_mm2"] == pytest.approx(36.0)
    assert closure["signed_volume_mm3"] == pytest.approx(288.0)
    assert metadata["insertion"]["fraction"] == 0.0
    assert metadata["insertion"]["status"] == "PASS"

    body = result.guide.body
    # Window center, adjacent roof, drill axis, upper seat and lower shoulder.
    probes = [[0.0, 0.0, -1.1], [2.0, 0.0, -1.1], [7.0, 0.0, 0.0],
              [8.45, 0.0, -2.0], [8.45, 0.0, 0.0]]
    assert np.round(winding(probes, body.vertices, body.faces)).tolist() == [0, 1, 0, 0, 1]
    stl_vertices, stl_faces = load_mesh(result.stl_path)
    assert result.stl_path.read_bytes()[:80].startswith(STL_RESEARCH_LABEL.encode("ascii"))
    assert len(stl_vertices) == len(body.vertices)
    assert len(stl_faces) == len(body.faces) == metadata["triangles_written"]
    np.testing.assert_array_equal(stl_vertices[stl_faces], body.vertices.astype(np.float32)[body.faces])
    assert metadata["timings_s"]["total"] >= metadata["timings_s"]["build"] > 0


@pytest.mark.parametrize("override, reason", [
    ({"footprint_points_lps": [(0, 0, 0), (1, 0, 0)]}, "ít nhất 3 điểm"),
    ({"sleeves": ()}, "Thiếu thông số sleeve"),
    ({"footprint_points_lps": [(-2, -2, 8), (2, -2, 8), (2, 2, 8), (-2, 2, 8)]}, "Undercut 1 vượt ngưỡng 0"),
])
def test_invalid_inputs_do_not_export(guide_inputs, override, reason):
    vertices, faces, _, params = guide_inputs
    with pytest.raises(GuidePipelineError, match=reason):
        run_guide_pipeline(vertices, faces, **{**params, **override})
    assert not params["output_dir"].exists()


def test_unclosable_ios_does_not_export(guide_inputs):
    vertices, faces, cap, params = guide_inputs
    # A duplicated face makes the open IOS non-manifold.
    open_faces = faces[~cap]
    with pytest.raises(GuidePipelineError, match="lưới IOS.*không đa tạp"):
        run_guide_pipeline(vertices, np.vstack((open_faces, open_faces[:1])), **params)
    assert not params["output_dir"].exists()
